"""RTX calibration job: case list, source frames, numpy analysis, exposure and tone fits and the draft calibration.

Nothing here starts Isaac. The native flow runs once against a real pxr stage with Kit, Replicator and the RTX
renderer replaced by a small linear stand-in, so only RTX's own behaviour is left to the workstation run.
"""
import asyncio
import hashlib
import json
from pathlib import Path
import re
import sys
from types import ModuleType, SimpleNamespace

import numpy as np
import pytest
from PIL import Image

from G2_benchmark.capture.pose_restore import MATRIX_CONVENTION, QUATERNION_ORDER
from G2_benchmark.capture.source_index import SOURCE_SCHEMA, archive_files, file_sha256, value_sha256
from G2_benchmark.raster import rtx_calibration as rtx
from G2_benchmark.raster.render_flight import DEFAULT_EXPOSURE_GAIN, load_calibration, tone_map


ENVIRONMENT = "/World/envs/env_0/Environment"
INSPECTOR = "/World/envs/env_0/Inspector"
LAMP = INSPECTOR + "/Visual/{side}ArmPivot/Arm/Floodlights/{level}/Pan/Tilt/Light"
FILLS = [f"{ENVIRONMENT}/InspectionFill{sign}{axis}" for sign in ("Positive", "Negative") for axis in "XYZ"]
LAMPS = [LAMP.format(side=side, level=level) for side in ("Left", "Right") for level in ("Top", "Bottom")]
LIGHT_PATHS = [f"{ENVIRONMENT}/Sun", f"{ENVIRONMENT}/StarDome", *FILLS, *LAMPS]
# Original records name the retired raw tree of whichever account captured them.
OLD_RAW = "/data/scratch/<user>/group2_model/datasets/raw/"
TONES = {"/rtx/post/tonemap/op": 6, "/rtx/post/tonemap/exposureTime": 0.02, "/rtx/post/tonemap/filmIso": 100.0,
         "/rtx/post/tonemap/fNumber": 5.0, "/rtx/post/tonemap/whitepoint": [1, 1, 1],
         "/rtx/post/histogram/enabled": False}
EXPOSURE = {"exposure": -1.0, "exposure:time": 0.005, "exposure:iso": 100.0, "exposure:fStop": 8.0,
            "exposure:responsivity": 1.0}
CAMERA = "/Group2CaptureCamera_test"
CALIBRATION = {"focal_length": 0.16, "horizontal_aperture": 0.085008, "vertical_aperture": 0.070932,
               "clipping_range": [0.01, 1e6]}
TONEMAP_GAIN = 0.02 / 25 * rtx.GROUP1_REFERENCE_RATIO


def _manifest(paths=LIGHT_PATHS):
    return {"lights": [{"path": path} for path in paths], "tone_settings": dict(TONES),
            "camera_exposure": dict(EXPOSURE), "camera_calibration": dict(CALIBRATION), "capture_run_id": "capture_x"}


def _setup(*, effective=True):
    """The run's own setup record as RtxSession.setup_record returns it; responsivity was never set."""
    return {"light_toggle": {"method": "visibility", "checked": True, "effective": effective},
            "tone_readback": {**TONES, rtx.TONEMAP_RESPONSIVITY_KEY: None},
            "render_product": {"copied_attributes": ["omni:rtx:rt:ambientLight:color"]}}


def _frame(frame_id=5, step=500, flight="scripted_seed1001_L0", episode="episode_1"):
    return {"frame_id": frame_id, "source_flight_id": flight, "episode_key": episode, "control_step": step,
            "image_storage": {"archive_selected": True, "save_interval_steps": 100,
                              "archive_record": f"{OLD_RAW}{flight}/captures/cadence_100/{episode}/"
                                                f"step_{step:08d}/frame.json"},
            "realtime_rgb": f"{OLD_RAW}{flight}/captures/mode_0/pair_{frame_id:032x}/rgb_rt.png",
            "pathtraced_rgb": f"{OLD_RAW}{flight}/captures/mode_0/pair_{frame_id:032x}/rgb_pt.png",
            "component_gt": f"{OLD_RAW}{flight}/captures/mode_0/pair_{frame_id:032x}/component_ids.png"}


# ========================================================================================================
# CASES AND SOURCES
# ========================================================================================================
def test_build_cases_lists_20_cases_with_their_lights_and_overrides():
    cases = rtx.build_cases(_manifest())
    names = [case.name for case in cases]
    assert names == ["all", "none", *rtx.SINGLE_LIGHT_CASES, "all__tonemap_time_x2", "all__camera_time_x2",
                     "all__camera_ev_plus1", "all__op1", "all__op1_srgb_off", "all_repeat"]
    assert len(names) == len(set(names)) == 20
    case = {case.name: case for case in cases}
    every = frozenset(LIGHT_PATHS)
    assert case["all"].enabled == case["all_repeat"].enabled == every
    assert case["none"].enabled == frozenset()
    assert case["sun"].enabled == {f"{ENVIRONMENT}/Sun"}
    assert case["dome"].enabled == {f"{ENVIRONMENT}/StarDome"}
    assert case["fill_neg_y"].enabled == {f"{ENVIRONMENT}/InspectionFillNegativeY"}
    assert case["lamp_right_bottom"].enabled == {LAMP.format(side="Right", level="Bottom")}
    singles = [case[name].enabled for name in rtx.SINGLE_LIGHT_CASES]
    assert all(len(lights) == 1 for lights in singles) and frozenset().union(*singles) == every
    assert all(case[name].enabled == every for name in rtx.PROBE_BASELINES)
    assert case["all__tonemap_time_x2"].tone_overrides == {rtx.TONEMAP_EXPOSURE_TIME_KEY: pytest.approx(0.04)}
    assert case["all__camera_time_x2"].camera_overrides == {"exposure:time": pytest.approx(0.01)}
    assert case["all__camera_ev_plus1"].camera_overrides == {"exposure": pytest.approx(0.0)}
    assert case["all__op1"].tone_overrides == {rtx.TONEMAP_OP_KEY: 1}
    assert case["all__op1_srgb_off"].tone_overrides == {rtx.TONEMAP_OP_KEY: 1, rtx.TONEMAP_SRGB_KEY: False}
    assert not any(case[name].tone_overrides or case[name].camera_overrides
                   for name in ("all", "none", "all_repeat", *rtx.SINGLE_LIGHT_CASES))
    assert case["sun"].record()["enabled_lights"] == [f"{ENVIRONMENT}/Sun"]


def test_case_groups_select_subsets_and_the_live_state_always_renders():
    assert [case.name for case in rtx.build_cases(_manifest(), ("repeat",))] == ["all", "all_repeat"]
    assert len(rtx.build_cases(_manifest(), ("singles",))) == 14
    assert len(rtx.build_cases(_manifest(), ("probes",))) == 6
    args = rtx.parse_args(["--source", "s", "--output", "o"])
    assert args.frames == [5, 24, 52] and args.cases == rtx.CASE_GROUPS
    assert args.rt_subframes == 4 and args.abort_ldr_mad is None
    assert rtx.parse_args(["--source", "s", "--output", "o", "--cases", "probes,repeat"]).cases == ("probes", "repeat")
    with pytest.raises(SystemExit):
        rtx.parse_args(["--source", "s", "--output", "o", "--cases", "all"])
    with pytest.raises(SystemExit):
        rtx.parse_args(["--source", "s", "--output", "o", "--frames", "5", "5"])


def test_light_roles_refuse_unknown_and_missing_lights():
    with pytest.raises(ValueError, match="Unexpected"):
        rtx.build_cases(_manifest([*LIGHT_PATHS, f"{ENVIRONMENT}/ExtraLight"]))
    with pytest.raises(ValueError, match="missing"):
        rtx.build_cases(_manifest(LIGHT_PATHS[:-1]))


def _translate(x, y, z):
    """Row-vector translation matrix in USD layout."""
    return [[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0], [x, y, z, 1]]


def _write_source(captures, frame_ids=(5,), resolution=(8, 6), *, scene=None, original=None, mask=None,
                  moved_lamp_frame=None):
    """Write a verified capture source and each frame's archived rgb_rt.png (blank images unless given).

    In moved_lamp_frame the Inspector lamps sit 0.5 m off the mount the other frames share.
    """
    source = captures / "sources" / "capture_x"
    source.mkdir(parents=True)
    if scene is None:
        (source / "source_scene.usdc").write_bytes(b"flattened scene")
    else:
        scene(source / "source_scene.usdc")
    manifest = {"schema": SOURCE_SCHEMA, "scene_file": "source_scene.usdc",
                "scene_sha256": file_sha256(source / "source_scene.usdc"), "lighting_condition": "L0_formal_fixed",
                "lighting_state_sha256": "4" * 64, "source_flight_id": "scripted_seed1001_L0",
                "resolution": list(resolution), **_manifest()}
    (source / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    lines = []
    for frame_id in frame_ids:
        frame = {**_frame(frame_id, step=100 * frame_id), "capture_run_id": "capture_x", "camera_prim": CAMERA,
                 "scene": {"inspector_prim": INSPECTOR}, "body_world_pose_xyzw_gt": [1.0, 2.0, 3.0, 0, 0, 0, 1.0],
                 "camera_in_body_transform": _translate(0.1, 0, 0), "camera_world_transform_gt": _translate(1.1, 2, 3),
                 "camera_calibration": dict(CALIBRATION), "quaternion_order": QUATERNION_ORDER,
                 "matrix_convention": MATRIX_CONVENTION}
        mask_path = source / "source_frames" / f"{frame_id:06d}" / "component_ids.png"
        mask_path.parent.mkdir(parents=True)
        Image.fromarray(np.zeros(resolution[::-1], dtype=np.uint8) if mask is None else mask).save(mask_path)
        archived = archive_files(frame, captures / "raw")["rt_rgb"]
        archived.parent.mkdir(parents=True)
        Image.fromarray(np.zeros((*resolution[::-1], 4), dtype=np.uint8) if original is None else original).save(
            archived)
        shift = 0.5 if frame_id == moved_lamp_frame else 0.0
        row = {"frame": frame, "source_component_gt": mask_path.relative_to(source).as_posix(),
               "source_component_gt_sha256": hashlib.sha256(mask_path.read_bytes()).hexdigest(),
               "scene_sha256": manifest["scene_sha256"], "lighting_state_sha256": manifest["lighting_state_sha256"],
               "light_world_transforms": {path: _translate(index + (shift if path in LAMPS else 0.0), 0, 0)
                                          for index, path in enumerate(LIGHT_PATHS)},
               "source_frame_sha256": value_sha256(frame)}
        row["source_record_sha256"] = value_sha256(row)
        lines.append(json.dumps(row))
    (source / "frames.jsonl").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return source


def test_load_frames_verifies_the_source_and_finds_each_original_in_the_captures_raw_tree(tmp_path):
    source = _write_source(tmp_path / "captures", frame_ids=(5, 24))
    manifest, frames = rtx.load_frames(source, [24, 5])
    assert manifest["capture_run_id"] == "capture_x" and [frame["frame_id"] for frame in frames] == [24, 5]
    # The retired raw prefix of the frame record is replaced by <captures>/raw.
    assert frames[0]["original_rt"] == (tmp_path / "captures" / "raw" / "scripted_seed1001_L0" / "captures"
                                        / "cadence_100" / "episode_1" / "step_00002400" / "rgb_rt.png")
    assert frames[0]["component_ids"] == source / "source_frames" / "000024" / "component_ids.png"
    assert frames[0]["pose"]["camera_prim"] == CAMERA
    np.testing.assert_allclose(frames[0]["pose"]["body_world"][3], [1, 2, 3, 1])
    with pytest.raises(ValueError, match="not in"):
        rtx.load_frames(source, [7])
    with pytest.raises(ValueError, match="sources"):
        rtx.load_frames(tmp_path / "captures", [5])


def test_load_frames_holds_every_lamp_to_the_first_frames_mount(tmp_path):
    source = _write_source(tmp_path / "captures", frame_ids=(5, 24), moved_lamp_frame=24)
    assert len(rtx.load_frames(source, [24])[1]) == 1
    with pytest.raises(ValueError, match="moved"):
        rtx.load_frames(source, [5, 24])


def test_load_frames_refuses_a_missing_or_wrong_size_original(tmp_path):
    source = _write_source(tmp_path / "captures")
    frame = json.loads((source / "frames.jsonl").read_text())["frame"]
    original = archive_files(frame, tmp_path / "captures" / "raw")["rt_rgb"]
    Image.fromarray(np.zeros((3, 3, 4), dtype=np.uint8)).save(original)
    with pytest.raises(ValueError, match="resolution"):
        rtx.load_frames(source, [5])
    original.unlink()
    with pytest.raises(FileNotFoundError):
        rtx.load_frames(source, [5])


# ========================================================================================================
# ANALYSIS ON SYNTHETIC ARRAYS
# ========================================================================================================
def test_class_means_ignore_255_and_non_finite_pixels():
    mask = np.array([[0, 1, 1], [255, 3, 1]], dtype=np.uint8)
    image = np.array([[[1, 1, 1], [2, 4, 6], [4, 8, 12]],
                      [[100, 100, 100], [5, 5, 5], [np.inf, 0, 0]]], dtype=np.float32)
    means = rtx.class_means(image, mask)
    assert set(means) == {"background", "mirror", "sunshield", "labelled"}
    assert means["mirror"] == {"pixels": 2, "nonfinite_pixels": 1, "mean": [3.0, 6.0, 9.0]}
    assert means["background"]["mean"] == [1.0, 1.0, 1.0] and means["sunshield"]["pixels"] == 1
    assert means["labelled"] == {"pixels": 4, "nonfinite_pixels": 1, "mean": [3.0, 4.5, 6.0]}
    with pytest.raises(ValueError):
        rtx.class_means(image, mask[:, :2])


def test_ldr_comparison_reports_offsets_on_rgb_only():
    rng = np.random.default_rng(1)
    original = rng.integers(0, 250, size=(6, 8, 4), dtype=np.uint8)
    mask = np.zeros((6, 8), dtype=np.uint8)
    mask[:, 4:] = 3
    same = rtx.ldr_comparison(original, original, mask)
    assert same["mad"] == 0 and same["psnr_db"] is None
    brighter = original.copy()
    brighter[..., :3] += 3
    brighter[..., 3] = 0
    result = rtx.ldr_comparison(brighter, original, mask)
    assert result["mad"] == result["mean_signed"] == 3 and result["max_abs"] == 3
    assert result["psnr_db"] == pytest.approx(10 * np.log10(255 ** 2 / 9))
    assert result["per_class"]["sunshield"] == {"pixels": 24, "mad": 3.0, "mean_signed": 3.0}


def test_level_residual_reports_median_and_p95_per_family_without_ignored_or_invalid_pixels():
    mask = np.array([[0, 0, 3, 3], [3, 3, 255, 255]], dtype=np.uint8)
    rendered = np.zeros((2, 4, 3), dtype=np.uint8)
    predicted = rendered.copy()
    predicted[0, 2:] = 4
    predicted[1, 2:] = 200
    valid = np.ones((2, 4), dtype=bool)
    valid[1, 0] = False
    result = rtx.level_residual(predicted, rendered, mask, valid)
    assert result["pixels"] == 5 and result["median_abs_dn"] == 0.0
    assert result["per_class"]["sunshield"] == {"pixels": 3, "median_abs_dn": 4.0, "p95_abs_dn": 4.0}
    assert result["per_class"]["background"]["median_abs_dn"] == 0.0


def _lights(rng, shape=(6, 8, 3)):
    return [rng.uniform(0.0, 0.5, size=shape) for _ in rtx.SINGLE_LIGHT_CASES]


def test_additivity_residual_is_zero_for_additive_lights_with_an_ambient_term():
    rng = np.random.default_rng(2)
    mask = np.zeros((6, 8), dtype=np.uint8)
    mask[:3] = 1
    none = np.full((6, 8, 3), 0.1)
    lights = _lights(rng)
    live = none + sum(lights)
    singles_sum = sum(none + light for light in lights)
    result = rtx.additivity(live, singles_sum, none, len(lights), mask)
    assert result["single_count"] == 12
    assert all(abs(entry["relative_residual"]) < 1e-12 for entry in result["per_class"].values())
    perturbed = live.copy()
    perturbed[:3] += 1.0
    mirror = rtx.additivity(perturbed, singles_sum, none, len(lights), mask)["per_class"]["mirror"]
    np.testing.assert_allclose(mirror["residual_mean"], [1, 1, 1])
    np.testing.assert_allclose(mirror["abs_residual_mean"], [1, 1, 1])


def test_probe_ratios_classify_the_hdr_semantics():
    rng = np.random.default_rng(3)
    base = rng.uniform(0.01, 0.4, size=(6, 8, 3))
    base[0, 0] = 0.0  # below PROBE_MIN_HDR: left out

    def levels(hdr):
        return np.clip(np.rint(255 * hdr), 0, 255).astype(np.uint8)

    probes = {
        "all__tonemap_time_x2": rtx.probe_ratios(base, 2 * base, levels(base), levels(2 * base)),
        "all__camera_time_x2": rtx.probe_ratios(base, base, levels(base), levels(base)),
        "all__camera_ev_plus1": rtx.probe_ratios(base, 2 * base, levels(base), levels(2 * base)),
        "all__op1": rtx.probe_ratios(base, 1.5 * base, levels(base), levels(1.5 * base)),
        "all__op1_srgb_off": rtx.probe_ratios(1.5 * base, 1.5 * base, levels(1.5 * base), levels(0.6 * base)),
    }
    assert probes["all__tonemap_time_x2"]["hdr_median_ratio"] == pytest.approx(2.0)
    assert probes["all__tonemap_time_x2"]["hdr_elements"] == base.size - 3
    assert probes["all__tonemap_time_x2"]["ldr_median_ratio"] == pytest.approx(2.0, rel=0.05)
    assert rtx.hdr_semantics(probes) == {"hdr_scales_with_tonemap_exposure": True,
                                         "hdr_scales_with_camera_exposure": False, "hdr_scales_with_camera_ev": True,
                                         "hdr_changes_with_op": True, "ldr_srgb_applied": True}
    ambiguous = {"all__tonemap_time_x2": {"hdr_median_ratio": 1.5, "ldr_median_ratio": None}}
    assert set(rtx.hdr_semantics(ambiguous).values()) == {None}


def _aces_like(hdr):
    return 255 * (hdr / (1 + hdr)) ** (1 / 2.2)


def test_tone_curve_recovers_a_monotone_curve_and_inverse_lut():
    rng = np.random.default_rng(4)
    hdr = 10 ** rng.uniform(-4, 1, size=(200, 300, 3))
    ldr = np.clip(np.rint(_aces_like(hdr) + rng.normal(0, 2, hdr.shape)), 0, 255).astype(np.uint8)
    mask = np.zeros((200, 300), dtype=np.uint8)
    mask[:10] = 255
    curve = rtx.tone_curve(hdr.astype(np.float32), ldr, mask)
    for channel in rtx.CHANNELS:
        forward, inverse = curve["channels"][channel], curve["inverse"][channel]
        assert np.all(np.diff(forward["hdr"]) > 0) and np.all(np.diff(forward["ldr_isotonic"]) >= 0)
        assert sum(forward["count"]) <= 190 * 300 and forward["below_hdr_min"] == {"count": 0, "ldr_median": None}
        assert np.max(np.abs(np.asarray(forward["ldr_isotonic"]) - _aces_like(np.asarray(forward["hdr"])))) < 3
        assert np.all(np.diff(inverse["ldr"]) > 0) and np.all(np.diff(inverse["hdr_isotonic"]) >= 0)
    empty = rtx.tone_curve(np.zeros((4, 4, 3)), np.zeros((4, 4, 3), dtype=np.uint8))
    assert empty["channels"]["r"]["hdr"] == [] and empty["channels"]["r"]["below_hdr_min"]["count"] == 16
    assert rtx.fit_tone_lut([empty]) is None


def test_tone_table_starts_at_hdr_zero_with_the_level_of_unlit_pixels():
    rng = np.random.default_rng(8)
    hdr = 10 ** rng.uniform(-3, 1, size=(100, 100, 3))
    hdr[:20] = 0.0
    ldr = np.clip(np.rint(_aces_like(hdr)), 0, 255).astype(np.uint8)
    ldr[:20] = 3
    curve = rtx.tone_curve(hdr, ldr)
    assert curve["channels"]["g"]["below_hdr_min"] == {"count": 2000, "ldr_median": 3.0}
    fit = rtx.fit_tone_lut([curve])
    assert fit["per_channel"] is False and len(fit["lut"]) == rtx.DRAFT_LUT_POINTS
    assert fit["lut"][0] == [0.0, 3.0] and fit["zero_point"] == {"ldr": 3.0, "count": 6000, "measured": True}
    assert tone_map(np.zeros((1, 1, 3)), {"type": "lut", "lut": fit["lut"]}).tolist() == [[[3, 3, 3]]]


def test_tone_table_is_per_channel_only_when_the_channels_differ():
    rng = np.random.default_rng(7)
    hdr = 10 ** rng.uniform(-3, 1, size=(200, 300, 3))
    same = np.clip(np.rint(_aces_like(hdr)), 0, 255).astype(np.uint8)
    shared = rtx.fit_tone_lut([rtx.tone_curve(hdr, same)])
    assert shared["per_channel"] is False and shared["channel_median_spread_dn"] < rtx.TONE_CHANNEL_TOLERANCE_DN
    tinted = same.copy()
    tinted[..., 2] = np.clip(np.rint(0.8 * _aces_like(hdr[..., 2])), 0, 255)
    split = rtx.fit_tone_lut([rtx.tone_curve(hdr, tinted)])
    assert split["per_channel"] is True and split["channel_median_spread_dn"] > rtx.TONE_CHANNEL_TOLERANCE_DN
    assert len(split["lut"]) == 3 and set(split["zero_point"]) == set(rtx.CHANNELS)
    tone = {"type": "lut", "lut": split["lut"]}
    load_calibration({"schema": rtx.CALIBRATION_SCHEMA, "source": "test", "tone": tone})
    assert np.median(np.abs(tone_map(hdr, tone).astype(np.int16) - tinted.astype(np.int16))) <= 1


def test_isotonic_fit_pools_adjacent_violators_by_weight():
    np.testing.assert_allclose(rtx.isotonic_increasing([1, 3, 2, 4]), [1, 2.5, 2.5, 4])
    np.testing.assert_allclose(rtx.isotonic_increasing([1, 3, 2, 4], [1, 1, 3, 1]), [1, 2.25, 2.25, 4])
    assert rtx.isotonic_increasing([]).size == 0
    medians, counts = rtx.group_medians([2, 0, 2, 2, 0], [5.0, 1.0, 3.0, 4.0, 2.0], 4)
    np.testing.assert_allclose(medians, [1.5, np.nan, 4.0, np.nan])
    assert counts.tolist() == [2, 0, 3, 0]


def test_stability_compares_two_renders_of_the_same_state():
    rng = np.random.default_rng(5)
    hdr = rng.uniform(0.1, 1.0, size=(6, 8, 3))
    ldr = rng.integers(0, 250, size=(6, 8, 4), dtype=np.uint8)
    same = rtx.stability(hdr, hdr, ldr, ldr)
    assert same["hdr_mad"] == 0 and same["ldr_mad"] == 0 and same["hdr_relative_mad"] == 0
    shifted = ldr.copy()
    shifted[..., :3] += 2
    changed = rtx.stability(hdr, hdr * 1.1, ldr, shifted)
    assert changed["hdr_relative_mad"] == pytest.approx(0.1) and changed["ldr_mad"] == 2


def test_light_toggle_prefers_hiding_and_is_judged_by_how_dark_none_gets():
    kept = rtx.choose_light_toggle(1.0, 0.0105, 0.010)
    assert kept["method"] == "visibility" and kept["effective"] is True
    fallback = rtx.choose_light_toggle(1.0, 0.2, 0.01)
    assert fallback["method"] == "visibility_and_intensity" and fallback["relative_gap"] == pytest.approx(0.19)
    assert fallback["dark_fraction"] == pytest.approx(0.01) and fallback["effective"] is True
    # Zeroing intensity as well never replaces a hiding that already darkens more.
    assert rtx.choose_light_toggle(1.0, 0.01, 0.2)["method"] == "visibility"
    stuck = rtx.choose_light_toggle(1.0, 0.95, 0.95)
    assert stuck["method"] == "visibility" and stuck["effective"] is False
    with pytest.raises(RuntimeError):
        rtx.choose_light_toggle(0.0, 0.0, 0.0)


# ========================================================================================================
# WHOLE-FRAME ANALYSIS, EVIDENCE, EXPOSURE AND TONE GATES, AND THE DRAFT LIGHT CALIBRATION
# ========================================================================================================
# HDR of each probe relative to 'all' for HdrColor that follows the tonemap exposure and precedes the operator.
PRE_TONE_PROBES = {"all__tonemap_time_x2": 2.0, "all__camera_time_x2": 1.0, "all__camera_ev_plus1": 1.0,
                   "all__op1": 1.0, "all__op1_srgb_off": 1.0}


def _write_frame_cases(directory, rng, shape=(64, 80), probes=None):
    """Write 20 synthetic cases and the frame's mask: additive lights over a constant ambient, probe HDR scaled by
    probes, an op 6-like LDR and a halved sRGB-off LDR. Return the mask and the 'all' LDR."""
    directory.mkdir(parents=True)
    none = np.full((*shape, 3), 0.01)
    lights = dict(zip(rtx.SINGLE_LIGHT_CASES, _lights(rng, (*shape, 3))))
    live = none + sum(lights.values())
    hdr = {"all": live, "all_repeat": live, "none": none, **{name: none + light for name, light in lights.items()},
           **{name: scale * live for name, scale in {**PRE_TONE_PROBES, **(probes or {})}.items()}}
    ldr = {name: _aces_like(values) for name, values in hdr.items()}
    ldr["all__op1_srgb_off"] = 0.5 * ldr["all__op1"]
    for name in hdr:
        rgba = np.concatenate([np.clip(np.rint(ldr[name]), 0, 255), np.full((*shape, 1), 255)], axis=-1)
        rtx.write_png(directory / f"{name}__ldr.png", rgba.astype(np.uint8))
        rtx.write_npy(directory / f"{name}__hdr.npy", hdr[name].astype(np.float32))
    mask = np.zeros(shape, dtype=np.uint8)
    mask[: shape[0] // 2] = 3
    mask[0, 0] = 255
    Image.fromarray(mask).save(directory / "component_ids.png")
    return mask, rtx.read_png(directory / "all__ldr.png")


def _summaries(root, probes=None):
    """Two analysed synthetic frames under root/frames/, keyed by frame ID, as calibrate_frame returns them."""
    rng = np.random.default_rng(6)
    names = [case.name for case in rtx.build_cases(_manifest())]
    summaries = {}
    for frame_id in (5, 24):
        directory = root / "frames" / f"{frame_id:06d}"
        mask, original = _write_frame_cases(directory, rng, probes=probes)
        summaries[frame_id] = {"component_ids": str(directory / "component_ids.png"),
                               **rtx.analyze_frame(directory, names, mask, original)}
    return summaries


def test_analyze_frame_runs_every_check_on_saved_cases(tmp_path):
    summary = _summaries(tmp_path)[5]
    assert set(summary) == {"component_ids", "cases", "per_class", "live_check", "additivity", "probes",
                            "hdr_semantics", "tone_curve", "stability"}
    assert len(summary["per_class"]) == 20 and set(summary["per_class"]["sun"]) == {"hdr", "ldr"}
    assert summary["live_check"]["mad"] == 0
    assert summary["additivity"]["per_class"]["labelled"]["relative_residual"] < 1e-6
    assert summary["hdr_semantics"] == {"hdr_scales_with_tonemap_exposure": True,
                                        "hdr_scales_with_camera_exposure": False, "hdr_scales_with_camera_ev": False,
                                        "hdr_changes_with_op": False, "ldr_srgb_applied": True}
    assert set(summary["tone_curve"]) == {"all", "all__op1"}
    assert summary["stability"]["hdr_mad"] == 0 and summary["stability"]["ldr_mad"] == 0
    json.dumps(summary, allow_nan=False)
    frame_dir = tmp_path / "frames" / "000005"
    partial = rtx.analyze_frame(frame_dir, ["all", "all__op1"], np.zeros((64, 80), dtype=np.uint8),
                                rtx.read_png(frame_dir / "all__ldr.png"))
    assert set(partial["probes"]) == {"all__op1"} and partial["hdr_semantics"]["hdr_changes_with_op"] is False
    assert partial["hdr_semantics"]["hdr_scales_with_tonemap_exposure"] is None
    assert "additivity" not in partial and "stability" not in partial


def test_calibration_evidence_holds_the_measured_values_and_what_is_left_to_fit(tmp_path):
    evidence = rtx.calibration_evidence(_summaries(tmp_path), _manifest(), _setup())
    # HDR doubled with the tonemap exposure only and kept with the camera EV: exposureTime * ISO/100 / fNumber^2.
    assert evidence["exposure_basis"] == "tonemap" and evidence["camera_ev_applied"] is False
    assert evidence["exposure_gain"] == pytest.approx(TONEMAP_GAIN)
    assert evidence["tonemap_responsivity"] is None
    assert set(evidence["unfitted"]) == set(rtx.RASTER_FITTED_KEYS)
    assert "single_light_net_class_hdr_mean" in evidence["unfitted"]["ambient_rgb"]
    lut = evidence["tone_lut"]
    assert len(lut) == rtx.DRAFT_LUT_POINTS and lut[0] == [0.0, 0.0]
    assert evidence["tone_fit"]["per_channel"] is False
    assert evidence["tone_fit"]["zero_point"] == {"ldr": 0.0, "count": 0, "measured": False}
    assert np.all(np.diff([hdr for hdr, _ in lut]) > 0) and np.all(np.diff([ldr for _, ldr in lut]) >= 0)
    assert set(evidence["tone_curve_all"]) == {"5", "24"}
    assert set(evidence["single_light_net_class_hdr_mean"]["5"]) == set(rtx.SINGLE_LIGHT_CASES)
    assert evidence["none_class_hdr_mean"]["24"]["sunshield"] == pytest.approx([0.01, 0.01, 0.01])
    assert evidence["additivity_relative_residual"]["5"]["labelled"] < 1e-6
    assert evidence["live_check_mad"] == {"5": 0.0, "24": 0.0}
    assert evidence["render_product"] == _setup()["render_product"]
    json.dumps(evidence, allow_nan=False)


def test_tone_stays_out_of_the_draft_for_display_encoded_or_pre_exposure_hdr(tmp_path):
    # Display-encoded HdrColor (Group 1's RT2 finding): switching to op 1 changes it.
    encoded = rtx.calibration_evidence(_summaries(tmp_path / "encoded", {"all__op1": 1.3, "all__op1_srgb_off": 1.3}),
                                       _manifest(), _setup())
    assert encoded["hdr_semantics"]["hdr_changes_with_op"] is True
    assert encoded["tone_lut"] is None and encoded["tone_fit"] is None
    assert "display-encoded" in encoded["unfitted"]["tone"]
    assert encoded["tone_curve_all"]["24"]["channels"]["r"]["hdr"]
    draft = rtx.draft_light_calibration(encoded, source="test")
    assert "tone" not in draft and draft["exposure_gain"] == pytest.approx(TONEMAP_GAIN)
    # Pre-exposure HdrColor: neither exposure time changes it, so neither the gain nor the tone scale is known.
    raw = rtx.calibration_evidence(_summaries(tmp_path / "raw", {"all__tonemap_time_x2": 1.0}), _manifest(), _setup())
    assert raw["exposure_basis"] is None and raw["exposure_gain"] is None and raw["tone_lut"] is None
    assert "exactly one exposure" in raw["unfitted"]["exposure_gain"]
    assert "exposure gain unfitted" in raw["unfitted"]["tone"]
    assert set(rtx.draft_light_calibration(raw, source="test")) == {"schema", "source"}
    # An undecided camera EV leaves the gain, and with it the tone, unfitted.
    ev = rtx.calibration_evidence(_summaries(tmp_path / "ev", {"all__camera_ev_plus1": 1.5}), _manifest(), _setup())
    assert ev["exposure_basis"] == "tonemap" and ev["camera_ev_applied"] is None
    assert ev["exposure_gain"] is None and set(ev["unfitted"]) >= {"exposure_gain", "tone"}


def test_exposure_gain_needs_one_doubled_time_and_a_decided_camera_ev():
    readback = {**TONES, rtx.TONEMAP_RESPONSIVITY_KEY: None}

    def fit(tonemap, camera, ev, tones=readback):
        semantics = {"hdr_scales_with_tonemap_exposure": tonemap, "hdr_scales_with_camera_exposure": camera,
                     "hdr_scales_with_camera_ev": ev}
        return rtx.fit_exposure(semantics, dict(EXPOSURE), tones)

    # The Raster's default gain is the camera basis with EV -1 applied.
    assert fit(False, True, True)["exposure_gain"] == pytest.approx(DEFAULT_EXPOSURE_GAIN)
    assert fit(False, True, False)["exposure_gain"] == pytest.approx(2 * DEFAULT_EXPOSURE_GAIN)
    assert fit(True, False, False)["exposure_gain"] == pytest.approx(TONEMAP_GAIN)
    assert fit(True, False, True)["exposure_gain"] == pytest.approx(TONEMAP_GAIN / 2)
    responsive = fit(True, False, False, {**readback, rtx.TONEMAP_RESPONSIVITY_KEY: 2.0})
    assert responsive["exposure_gain"] == pytest.approx(2 * TONEMAP_GAIN) and responsive["tonemap_responsivity"] == 2.0
    for unfitted in (fit(False, True, None), fit(True, True, True), fit(None, False, False)):
        assert unfitted["exposure_gain"] is None and unfitted["linear_exposure"] is None and unfitted["reason"]


def test_single_light_means_are_left_out_when_the_toggles_did_not_work(tmp_path):
    evidence = rtx.calibration_evidence(_summaries(tmp_path), _manifest(), _setup(effective=False))
    assert "single_light_net_class_hdr_mean" not in evidence and "none_class_hdr_mean" not in evidence
    assert "did not turn the lights off" in evidence["unfitted"]["ambient_rgb"]
    assert evidence["additivity_relative_residual"]["24"]["labelled"] < 1e-6
    assert evidence["tone_lut"] is not None


def test_draft_light_calibration_loads_in_the_raster_with_defaults_for_unfitted_keys(tmp_path):
    evidence = rtx.calibration_evidence(_summaries(tmp_path), _manifest(), _setup())
    draft = rtx.draft_light_calibration(evidence, source="test run")
    assert draft["schema"] == "g3-raster-light-calibration-v1"
    assert set(draft) == {"schema", "source", "exposure_gain", "tone"}
    assert draft["tone"] == {"type": "lut", "lut": evidence["tone_lut"]}
    resolved = load_calibration(draft)
    assert resolved["defaults_used"] == ["ambient_rgb", "distant_unnormalized_factor", "lamp_intensity_mode"]
    assert resolved["distant_unnormalized_factor"] == "usdlux"
    unmeasured = rtx.draft_light_calibration({**evidence, "exposure_gain": None, "tone_lut": None}, source="test")
    assert set(unmeasured) == {"schema", "source"}
    assert load_calibration(unmeasured)["exposure_gain"] == DEFAULT_EXPOSURE_GAIN


def test_write_results_writes_the_draft_and_checks_its_tone_against_the_rtx_ldr(tmp_path):
    results = rtx.write_results(tmp_path, _summaries(tmp_path), _manifest(), _setup())
    assert results == {"light_calibration_draft": rtx.LIGHT_CALIBRATION_DRAFT, "draft_error": None,
                       "tone_residual_passes": True}
    evidence = json.loads((tmp_path / rtx.LIGHT_CALIBRATION_EVIDENCE).read_text())
    residual = evidence["tone_residual"]
    assert residual["median_limit_dn"] == rtx.TONE_ACCEPT_MEDIAN_DN and set(residual["frames"]) == {"5", "24"}
    frame = residual["frames"]["5"]
    assert frame["median_abs_dn"] <= 1 and frame["pixels"] == 64 * 80 - 1
    assert set(frame["per_class"]) == {"background", "sunshield"}
    draft = json.loads((tmp_path / rtx.LIGHT_CALIBRATION_DRAFT).read_text())
    assert set(draft) == {"schema", "source", "exposure_gain", "tone"} and "capture_x" in draft["source"]
    assert json.loads((tmp_path / "stats.json").read_text())["hdr_semantics"]["hdr_changes_with_op"] is False


def test_write_results_records_a_refused_draft_instead_of_failing(tmp_path, monkeypatch):
    def refuse(draft):
        raise ValueError("A tone curve needs two or more [hdr, ldr] points")

    monkeypatch.setattr(rtx, "load_calibration", refuse)
    results = rtx.write_results(tmp_path, _summaries(tmp_path), _manifest(), _setup())
    assert results["light_calibration_draft"] is None and "tone curve" in results["draft_error"]
    assert results["tone_residual_passes"] is None
    assert not (tmp_path / rtx.LIGHT_CALIBRATION_DRAFT).exists()
    evidence = json.loads((tmp_path / rtx.LIGHT_CALIBRATION_EVIDENCE).read_text())
    assert evidence["draft_error"] == results["draft_error"] and "tone_residual" not in evidence


# ========================================================================================================
# SETTINGS HELPERS AND FILE HYGIENE
# ========================================================================================================
class _Settings:
    def __init__(self):
        self.calls = []

    def __getattr__(self, name):
        return lambda key, value: self.calls.append((name, key, value))


def test_typed_settings_mirror_the_rtx_defaults_branch():
    settings = _Settings()
    for key, value in TONES.items():
        rtx.set_typed(settings, rtx.defaults_key(key), value)
    assert [call[0] for call in settings.calls] == [
        "set_int", "set_float", "set_float", "set_float", "set_float_array", "set_bool"]
    assert settings.calls[0][1] == "/rtx-defaults/post/tonemap/op"
    assert settings.calls[4][2] == [1.0, 1.0, 1.0]
    with pytest.raises(ValueError):
        rtx.defaults_key("/renderer/multiGpu/enabled")
    assert rtx.setting_equal(0.0199999995, 0.02) and rtx.setting_equal([1, 1, 1], [1.0, 1.0, 1.0])
    assert not rtx.setting_equal(False, None) and not rtx.setting_equal(6, 1)


def test_settings_diff_reports_changed_added_and_removed_paths():
    before = {"/rtx/post": {"tonemap": {"op": 6, "fNumber": 5.0}}, "/renderer": {"a": 1}}
    after = {"/rtx/post": {"tonemap": {"op": 1, "fNumber": 5.0, "new": True}}, "/renderer": {}}
    assert rtx.settings_diff(before, after) == {"/renderer/a": [1, None], "/rtx/post/tonemap/new": [None, True],
                                                "/rtx/post/tonemap/op": [6, 1]}


def test_job_files_name_no_account_paths_and_use_lf_line_ends():
    package = Path(rtx.__file__).resolve().parents[2]
    module = package / "G2_benchmark" / "raster" / "rtx_calibration.py"
    sbatch = package / "G2_benchmark" / "sbatch" / "rtx_calibration.sbatch"
    for path in (module, sbatch, Path(__file__).resolve()):
        assert b"\r" not in path.read_bytes(), f"{path.name} has CR line ends"
    for path in (module, sbatch):
        text = path.read_text(encoding="utf-8")
        # Account folders are always written as $USER, %u or <user>, never as a literal name.
        assert not re.search(r"/home/\w", text) and not re.search(r"/data/scratch/(?![$%<])", text)
    script = sbatch.read_text(encoding="utf-8")
    assert "#SBATCH --gres=shard:6" in script and "#SBATCH --partition=interactive" in script
    assert "-m G2_benchmark.raster.rtx_calibration" in script and "${JWST_OUTPUT_ROOT:-" in script
    # The live flights' Kit cache (prepare_isaac_runtime's default) is reused unless KIT_PORTABLE_ROOT is given.
    assert "export KIT_PORTABLE_ROOT" not in script


# ========================================================================================================
# NATIVE FLOW WITH A STAND-IN KIT: REAL PXR STAGE, LINEAR LIGHTS, TONE-MAPPED LDR
# ========================================================================================================
RESOLUTION = (64, 48)
AMBIENT = 0.002
LIGHT_WEIGHTS = [0.005 * (index + 1) for index in range(len(LIGHT_PATHS))]
PATTERN = (np.linspace(0.5, 1.5, RESOLUTION[0] * RESOLUTION[1]).reshape(RESOLUTION[1], RESOLUTION[0], 1)
           * np.array([1.0, 0.9, 0.8]))
AMBIENT_ATTRIBUTE = "omni:rtx:rt:ambientLight:color"


def _stand_in_images(level, *, op=6, srgb=True):
    """LDR uint8 RGBA and HdrColor float16 RGBA: HDR = level * pattern, LDR = op 6 curve or clipped op 1."""
    hdr = level * PATTERN
    display = (hdr / (1 + hdr)) ** (1 / 2.2) if op == 6 else np.clip(hdr, 0, 1) ** (1 / 2.2 if srgb else 1.0)
    ldr = np.clip(np.rint(255 * display), 0, 255).astype(np.uint8)
    opaque = np.ones((*hdr.shape[:2], 1))
    return (np.concatenate([ldr, np.full_like(ldr[..., :1], 255)], axis=-1),
            np.concatenate([hdr, opaque], axis=-1).astype(np.float16))


def _write_scene(path):
    """The 12 L0 lights, the Inspector, the sensor camera and one exported live render product."""
    from pxr import Gf, Sdf, Usd, UsdGeom, UsdLux

    stage = Usd.Stage.CreateNew(str(path))
    for light in LIGHT_PATHS:
        if light.endswith("/StarDome"):
            prim = UsdLux.DomeLight.Define(stage, light).GetPrim()
        elif light.endswith("/Light"):
            prim = UsdLux.SphereLight.Define(stage, light).GetPrim()
            prim.CreateAttribute("photometric:power", Sdf.ValueTypeNames.Float).Set(87951.39)
        else:
            prim = UsdLux.DistantLight.Define(stage, light).GetPrim()
        UsdLux.LightAPI(prim).CreateIntensityAttr(1.0)
    UsdGeom.Xform.Define(stage, INSPECTOR)
    camera = UsdGeom.Camera.Define(stage, CAMERA)
    camera.CreateFocalLengthAttr(CALIBRATION["focal_length"])
    camera.CreateHorizontalApertureAttr(CALIBRATION["horizontal_aperture"])
    camera.CreateVerticalApertureAttr(CALIBRATION["vertical_aperture"])
    camera.CreateClippingRangeAttr(Gf.Vec2f(*CALIBRATION["clipping_range"]))
    for name, value in EXPOSURE.items():
        camera.GetPrim().CreateAttribute(name, Sdf.ValueTypeNames.Float).Set(value)
    product = stage.DefinePrim("/Render/OmniverseKit/HydraTextures/ViewportTexture_1", "RenderProduct")
    product.CreateRelationship("camera").SetTargets([CAMERA])
    product.CreateAttribute(AMBIENT_ATTRIBUTE, Sdf.ValueTypeNames.Float3).Set(Gf.Vec3f(.1, .1, .1))
    product.CreateAttribute("omni:rtx:rendermode", Sdf.ValueTypeNames.Token).Set("PathTracing")
    product.CreateAttribute("omni:rtx:rt:ecoMode:enabled", Sdf.ValueTypeNames.Bool).Set(True)
    stage.GetRootLayer().Save()


class _CarbSettings:
    """carb.settings stand-in: flat keys; a parent key returns its children."""

    def __init__(self):
        self.values = {}

    def get(self, key):
        if key in self.values:
            return self.values[key]
        return {name[len(key) + 1:]: value for name, value in self.values.items() if name.startswith(key + "/")} or None

    def _set(self, key, value):
        self.values[key] = value

    set_bool = set_int = set_float = set_string = set_float_array = _set

    def destroy_item(self, key):
        self.values.pop(key, None)


class _StandInKit:
    """Kit, Replicator and RTX for the native flow: visible, lit lights add linearly; tonemap exposure scales HDR.

    HdrColor precedes the tone operator and ignores the camera exposure, so the tonemap basis is measurable.
    """

    def __init__(self, monkeypatch, *, lamps_ignore_visibility=False):
        self.settings, self.stage, self.buffers, self.exit_code = _CarbSettings(), None, {}, None
        self.lamps_ignore_visibility = lamps_ignore_visibility
        self.loop = asyncio.new_event_loop()
        asyncio.set_event_loop(self.loop)
        timeline = SimpleNamespace(stop=lambda: None, set_auto_update=lambda value: None, commit_silently=lambda: None,
                                   get_current_time=lambda: 0.0, is_playing=lambda: False)
        core = {"orchestrator": SimpleNamespace(set_capture_on_play=lambda value: None, step_async=self.step_async),
                "create": SimpleNamespace(render_product=self.render_product),
                "AnnotatorRegistry": SimpleNamespace(get_annotator=self.annotator)}
        modules = {"omni": {}, "omni.replicator": {}, "omni.kit": {}, "omni.kit.viewport": {},
                   "carb": {"settings": SimpleNamespace(get_settings=lambda: self.settings)},
                   "omni.usd": {"get_context": lambda: self},
                   "omni.timeline": {"get_timeline_interface": lambda: timeline},
                   "omni.replicator.core": core,
                   "omni.kit.app": {"get_app": lambda: SimpleNamespace(get_kit_version=lambda: "stand-in")},
                   "omni.kit.viewport.utility": {"get_active_viewport": lambda: None}}
        for name, attributes in modules.items():
            module = ModuleType(name)
            module.__dict__.update(attributes)
            monkeypatch.setitem(sys.modules, name, module)
        for name in modules:
            parent, _, child = name.rpartition(".")
            if parent:
                setattr(sys.modules[parent], child, sys.modules[name])
        monkeypatch.setattr(rtx, "start_app", lambda: (self, {"isaac_sim_version": "stand-in"}))
        monkeypatch.setattr(rtx, "peak_host_rss_mib", lambda: None)
        monkeypatch.setenv("SLURM_JOB_ID", "1")

    def open_stage(self, path):
        from pxr import Usd

        self.stage = Usd.Stage.Open(path)
        return bool(self.stage)

    def get_stage(self):
        return self.stage

    def update(self):
        self.loop.run_until_complete(asyncio.sleep(0))

    def close(self, exit_code):
        self.exit_code = exit_code

    def render_product(self, camera, resolution, name):
        path = f"/Render/{name}"
        self.stage.DefinePrim(path, "RenderProduct")
        return SimpleNamespace(path=path, destroy=lambda: None)

    def annotator(self, name):
        return SimpleNamespace(attach=lambda products: None, detach=lambda products: None,
                               get_data=lambda: self.buffers.get(name, np.zeros(0, dtype=np.uint8)))

    async def step_async(self, rt_subframes, delta_time, pause_timeline, wait_for_render):
        await asyncio.sleep(0)
        self.buffers["rgb"], self.buffers["HdrColor"] = self.render()

    def render(self):
        from pxr import UsdGeom

        level = AMBIENT
        for weight, path in zip(LIGHT_WEIGHTS, LIGHT_PATHS):
            prim = self.stage.GetPrimAtPath(path)
            hidden = UsdGeom.Imageable(prim).ComputeVisibility() == UsdGeom.Tokens.invisible
            if hidden and not (self.lamps_ignore_visibility and prim.GetTypeName() == "SphereLight"):
                continue
            if any(prim.GetAttribute(name).Get() == 0 for name in rtx.LIGHT_INTENSITY_ATTRIBUTES
                   if prim.GetAttribute(name)):
                continue
            level += weight
        exposure = self.settings.get(rtx.TONEMAP_EXPOSURE_TIME_KEY) / TONES[rtx.TONEMAP_EXPOSURE_TIME_KEY]
        return _stand_in_images(level * exposure, op=self.settings.get(rtx.TONEMAP_OP_KEY),
                                srgb=self.settings.get(rtx.TONEMAP_SRGB_KEY) is not False)


@pytest.fixture
def stand_in_run(tmp_path, monkeypatch):
    """Return run(...) -> (kit, output, exit code or raised error) over a two-frame source with a real USD scene."""
    pytest.importorskip("pxr")
    kits = []

    def run(*, lamps_ignore_visibility=False, original_offset=0, abort_ldr_mad=None):
        kit = _StandInKit(monkeypatch, lamps_ignore_visibility=lamps_ignore_visibility)
        kits.append(kit)
        mask = np.full(RESOLUTION[::-1], 3, dtype=np.uint8)
        mask[RESOLUTION[1] // 2:] = 1
        mask[0, 0] = 255
        live = _stand_in_images(AMBIENT + sum(LIGHT_WEIGHTS))[0].astype(np.int16)
        live[..., :3] += original_offset
        source = _write_source(tmp_path / "captures", (5, 24), RESOLUTION, scene=_write_scene,
                               original=np.clip(live, 0, 255).astype(np.uint8), mask=mask)
        output = tmp_path / "run"
        arguments = ["--source", str(source), "--output", str(output), "--frames", "5", "24", "--rt-subframes", "1",
                     "--warmup-steps", "1", "--settle-updates", "1", "--open-updates", "1"]
        if abort_ldr_mad is not None:
            arguments += ["--abort-ldr-mad", str(abort_ldr_mad)]
        try:
            return kit, output, rtx.main(arguments)
        except Exception as error:
            return kit, output, error

    yield run
    for kit in kits:
        kit.loop.close()
    asyncio.set_event_loop(None)


def test_native_flow_renders_analyses_and_restores_the_live_state(stand_in_run):
    kit, output, result = stand_in_run()
    assert result == 0 and kit.exit_code == 0
    assert {"settings.json", "light_toggle.json", "stats.json", "completed.json", rtx.LIGHT_CALIBRATION_DRAFT,
            rtx.LIGHT_CALIBRATION_EVIDENCE, "calibration_scene.usdc", "native_state.json"} <= {
        path.name for path in output.iterdir()}
    completed = json.loads((output / "completed.json").read_text())
    assert completed["frames"] == [5, 24] and len(completed["cases"]) == 20
    assert completed["light_toggle_method"] == "visibility" and completed["light_toggle_effective"] is True
    assert completed["light_calibration_draft"] == rtx.LIGHT_CALIBRATION_DRAFT and completed["draft_error"] is None
    assert completed["tone_residual_passes"] is True
    for frame_id in (5, 24):
        frame_dir = output / "frames" / f"{frame_id:06d}"
        assert len(list(frame_dir.glob("*__hdr.npy"))) == len(list(frame_dir.glob("*__ldr.png"))) == 20
        summary = json.loads((frame_dir / "summary.json").read_text())
        assert summary["live_check"]["mad"] == 0
        assert summary["additivity"]["per_class"]["labelled"]["relative_residual"] < 1e-2
        assert summary["hdr_semantics"] == {"hdr_scales_with_tonemap_exposure": True,
                                            "hdr_scales_with_camera_exposure": False,
                                            "hdr_scales_with_camera_ev": False, "hdr_changes_with_op": False,
                                            "ldr_srgb_applied": True}
        assert summary["stability"]["ldr_mad"] == 0
    sun = json.loads((output / "frames" / "000005" / "sun.json").read_text())
    assert len(sun["hidden_lights"]) == 11 and sun["toggle_method"] == "visibility"
    settings = json.loads((output / "settings.json").read_text())
    assert settings["camera_exposure_match_source"] is True and settings["scene"]["removed_roots"] == ["/Render"]
    # The live sensor product's ambient term is copied; ecoMode stays Replicator's and the mode is real-time.
    product = settings["render_product"]
    assert product["copied_attributes"] == [AMBIENT_ATTRIBUTE] and product["live_rendermode"] == "PathTracing"
    assert product["record"]["omni:rtx:rendermode"] == rtx.RT_RENDER_MODE
    assert product["diff_vs_live_sensor"] == {"omni:rtx:rendermode": ["PathTracing", rtx.RT_RENDER_MODE],
                                              "omni:rtx:rt:ecoMode:enabled": [True, None]}
    evidence = json.loads((output / rtx.LIGHT_CALIBRATION_EVIDENCE).read_text())
    draft = json.loads((output / rtx.LIGHT_CALIBRATION_DRAFT).read_text())
    assert evidence["render_product"] == product and evidence["light_toggle"]["effective"] is True
    assert evidence["exposure_basis"] == "tonemap" and draft["exposure_gain"] == pytest.approx(TONEMAP_GAIN)
    assert draft["tone"]["type"] == "lut" and evidence["tone_residual"]["frames"]["5"]["median_abs_dn"] == 0
    assert rtx.LIGHT_CALIBRATION_EVIDENCE in draft["source"]
    # Every case restored the recorded scene, tone settings and camera exposure.
    from pxr import UsdGeom

    assert not any(UsdGeom.Imageable(kit.stage.GetPrimAtPath(path)).GetVisibilityAttr().HasAuthoredValue()
                   for path in LIGHT_PATHS)
    camera = kit.stage.GetPrimAtPath(CAMERA)
    assert camera.GetAttribute("exposure:time").Get() == pytest.approx(0.005)
    assert camera.GetAttribute("exposure").Get() == pytest.approx(-1.0)
    for key, value in TONES.items():
        assert kit.settings.get(key) == kit.settings.get(rtx.defaults_key(key)) == value
    assert kit.settings.get(rtx.TONEMAP_SRGB_KEY) is None


def test_native_flow_zeroes_intensity_when_hiding_a_light_does_not_turn_it_off(stand_in_run):
    kit, output, result = stand_in_run(lamps_ignore_visibility=True)
    assert result == 0
    toggle = json.loads((output / "light_toggle.json").read_text())
    assert toggle["method"] == "visibility_and_intensity" and toggle["relative_gap"] > 0.1
    assert toggle["effective"] is True
    summary = json.loads((output / "frames" / "000024" / "summary.json").read_text())
    assert summary["additivity"]["per_class"]["labelled"]["relative_residual"] < 1e-2
    lamp = kit.stage.GetPrimAtPath(LAMPS[0])
    assert lamp.GetAttribute("photometric:power").Get() == pytest.approx(87951.39)
    assert lamp.GetAttribute("inputs:intensity").Get() == 1.0


def test_native_flow_stops_when_the_live_render_does_not_match_the_original(stand_in_run):
    kit, output, error = stand_in_run(original_offset=60, abort_ldr_mad=20)
    assert isinstance(error, rtx.LiveImageMismatch) and kit.exit_code == 1
    failed = json.loads((output / "failed.json").read_text())
    assert failed["details"]["frame_id"] == 5 and failed["details"]["live_check"]["mad"] > 20
    assert not (output / "completed.json").exists()
    assert sorted(path.name for path in (output / "frames" / "000005").iterdir()) == [
        "all.json", "all__hdr.npy", "all__ldr.png"]


def test_native_flow_records_a_live_mismatch_without_stopping_by_default(stand_in_run):
    kit, output, result = stand_in_run(original_offset=60)
    assert result == 0
    summary = json.loads((output / "frames" / "000005" / "summary.json").read_text())
    assert summary["live_check"]["mad"] > 20 and not (output / "failed.json").exists()
