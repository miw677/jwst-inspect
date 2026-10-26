"""Raster light fit: interior matte pixels, pixel ratios, pooling and the fitted constants (share rule and named sun
frames) on synthetic arrays, RTX run reading, and the whole flow with a fake renderer (no GPU, no nvdiffrast): the
emission baseline, frame alignment, the light-set check, refusals and the calibration that loads in render_flight."""
from __future__ import annotations

import json
import math
from pathlib import Path
import re

import numpy as np
import pytest
from PIL import Image

from G2_benchmark.capture import material_stage as material
from G2_benchmark.capture.pose_restore import MATRIX_CONVENTION, QUATERNION_ORDER, body_matrix
from G2_benchmark.raster import fit_light_calibration as fit
from G2_benchmark.raster import rtx_calibration as rtx
from G2_benchmark.raster.families import FAMILY_IDS
from G2_benchmark.raster.light_keys import FILL_KEYS, LAMP_KEYS
from G2_benchmark.raster.render_flight import CALIBRATION_SCHEMA, load_calibration


WIDTH, HEIGHT = 32, 24
ENVIRONMENT = "/World/envs/env_0/Environment"
INSPECTOR = "/World/envs/env_0/Inspector"
SUN, DOME = f"{ENVIRONMENT}/Sun", f"{ENVIRONMENT}/StarDome"
FILL_X, FILL_NZ = f"{ENVIRONMENT}/InspectionFillPositiveX", f"{ENVIRONMENT}/InspectionFillNegativeZ"
LAMP = f"{INSPECTOR}/Visual/LeftArmPivot/Arm/Floodlights/Top/Pan/Tilt/Light"
PRIMS = {"sun": SUN, "fill_pos_x": FILL_X, "fill_neg_z": FILL_NZ, "lamp_left_top": LAMP}
CAMERA_IN_BODY = np.array([[0, 1, 0, 0], [0, 0, 1, 0], [1, 0, 0, 0], [-0.2745, -0.312, 0.025, 1]], dtype=np.float64)
STAGE_INSPECTOR = np.eye(4)
OPTICS = {"focal_length": 0.16, "horizontal_aperture": 0.085008, "vertical_aperture": 0.085008 * HEIGHT / WIDTH,
          "projection": "perspective", "horizontal_aperture_offset": 0.0, "vertical_aperture_offset": 0.0,
          "clipping_range": [0.01, 1e6]}
MANIFEST = {"scene_sha256": "scene-fit", "capture_run_id": "capture_fit", "resolution": [WIDTH, HEIGHT]}
SUNSHIELD, BUS, MIRROR = FAMILY_IDS["sunshield"], FAMILY_IDS["bus"], FAMILY_IDS["mirror"]


# ========================================================================================================
# PIXEL STATISTICS AND THE FIT ON SYNTHETIC ARRAYS
# ========================================================================================================
def _labels():
    """Top half sunshield, bottom-left bus, bottom-right background, one ignored row and a mirror corner."""
    labels = np.zeros((HEIGHT, WIDTH), dtype=np.uint8)
    labels[: HEIGHT // 2] = SUNSHIELD
    labels[HEIGHT // 2:, : WIDTH // 2] = BUS
    labels[HEIGHT // 2] = 255
    labels[:2, :2] = MIRROR
    return labels


def _pattern(scale=1.0):
    return scale * np.linspace(0.5, 1.5, HEIGHT * WIDTH).reshape(HEIGHT, WIDTH)


def _interior(labels, mask):
    """Brute-force 3 x 3 same-label test in both masks with clamped borders, independent of the module's version."""
    height, width = labels.shape
    keep = np.zeros(labels.shape, dtype=bool)
    for y in range(height):
        for x in range(width):
            near = [(min(max(y + dy, 0), height - 1), min(max(x + dx, 0), width - 1))
                    for dy in (-1, 0, 1) for dx in (-1, 0, 1)]
            keep[y, x] = all(labels[p] == labels[y, x] and mask[p] == mask[y, x] for p in near)
    return keep


def test_light_ratio_recovers_a_known_factor_on_interior_aligned_matte_pixels_only():
    labels = _labels()
    raster = _pattern(1000.0)
    rtx_luma = 2.5e-4 * raster
    rtx_luma[labels == 0] = 50.0          # background, never compared
    rtx_luma[labels == MIRROR] = 9.0      # not a matte class
    rtx_luma[HEIGHT // 2 - 1, 4:20] *= 100.0   # next to the ignored row: an edge pixel, never compared
    raster_mask = labels.copy()
    raster_mask[:, -1] = 0                # the Raster disagrees in the last column: left out
    raster[3, 5] = 1e-6                   # below min_signal x the median: left out
    matte = fit.matte_pixels(labels, fit.matte_class_ids(fit.MATTE_CLASSES), raster_mask)
    gt_matte = int(np.isin(labels, (SUNSHIELD, BUS)).sum())
    interior = np.isin(labels, (SUNSHIELD, BUS)) & (raster_mask == labels) & _interior(labels, raster_mask)
    assert matte["counts"]["gt_matte_pixels"] == gt_matte
    assert matte["counts"]["aligned_pixels"] == gt_matte - (HEIGHT // 2)
    assert matte["counts"]["aligned_fraction"] == pytest.approx((gt_matte - HEIGHT // 2) / gt_matte)
    assert np.array_equal(matte["pixels"], interior) and matte["counts"]["interior_pixels"] == int(interior.sum())
    assert not matte["pixels"][HEIGHT // 2 - 1].any() and not matte["pixels"][:, -2].any()
    stats = fit.light_ratio(rtx_luma, raster, labels, matte["pixels"], max_samples=50)
    assert stats["k"] == pytest.approx(2.5e-4) and stats["p25"] == pytest.approx(2.5e-4)
    assert stats["p75"] == pytest.approx(2.5e-4)
    assert stats["matte_pixels"] == int(interior.sum()) and stats["pixels"] == stats["matte_pixels"] - 1
    assert stats["raster_lit_pixels"] == stats["pixels"]
    assert set(stats["per_class"]) == {"sunshield", "bus"}
    assert stats["per_class"]["bus"]["k"] == pytest.approx(2.5e-4)
    assert stats["samples"].size <= 50 and stats["samples"].size == stats["sample_classes"].size
    # The light's weight in its frame sums every matte pixel, kept or not.
    assert stats["rtx_signal"] == pytest.approx(float(rtx_luma[matte["pixels"]].sum()))
    dark = fit.light_ratio(np.zeros_like(raster), raster, labels, matte["pixels"])
    assert dark["k"] is None and dark["pixels"] == 0 and dark["rtx_reference"] is None
    with pytest.raises(ValueError, match="differ in size"):
        fit.light_ratio(rtx_luma[:, :4], raster, labels, matte["pixels"])
    for refused in (["background"], ["mirror"], ["inspector"], ["paint"], []):
        with pytest.raises(ValueError, match="Matte classes"):
            fit.matte_class_ids(refused)


def test_the_rtx_threshold_follows_the_pixels_the_raster_lights():
    """A light reaching a small patch: RTX residue elsewhere must not set the RTX threshold, so the patch's pixels that
    RTX shadows and the Raster lights are dropped instead of pulling k down."""
    labels = np.full((HEIGHT, WIDTH), SUNSHIELD, dtype=np.uint8)
    raster = np.zeros((HEIGHT, WIDTH))
    raster[:8, :8] = 100.0
    rtx_luma = np.full((HEIGHT, WIDTH), 1e-4)       # denoiser residue everywhere
    rtx_luma[:8, :8] = 0.02 * raster[:8, :8]
    rtx_luma[:4, :6] = 1e-4                         # an RTX shadow the Raster does not model
    stats = fit.light_ratio(rtx_luma, raster, labels, np.ones_like(labels, dtype=bool))
    assert stats["raster_lit_pixels"] == 64 and stats["pixels"] == 64 - 24
    assert stats["k"] == pytest.approx(0.02) and stats["p25"] == pytest.approx(0.02)


def _measure(run, frame_id, key, k, scale, *, rng=None, pixels=None):
    """One measurement of a light whose RTX luma is k x its Raster luma (with 1 % noise given rng)."""
    labels = _labels()
    raster = _pattern(scale)
    rtx_luma = k * raster * (1.0 if rng is None else rng.normal(1.0, 0.01, raster.shape))
    matte = fit.matte_pixels(labels, [SUNSHIELD, BUS])["pixels"]
    if pixels is not None:
        matte = matte & (np.cumsum(matte.ravel()).reshape(matte.shape) <= pixels)
    return {"run": run, "frame_id": frame_id, "key": key, **fit.light_ratio(rtx_luma, raster, labels, matte)}


TRUE_K = {"sun": 1e-4, "fill_pos_x": 1.5e-4, "fill_neg_x": 1.4e-4, "fill_pos_y": 1.6e-4, "fill_neg_y": 1.55e-4,
          "fill_pos_z": 1.45e-4, "fill_neg_z": 1.8e-4, "lamp_left_top": 2e-5, "lamp_left_bottom": 2.2e-5,
          "lamp_right_top": 1.8e-5, "lamp_right_bottom": 2e-5}


def _measurements(*, sun_scale=3000.0, lamp_pixels=None, weak_sun_k=5e-4):
    """Two frames: frame 38 with a strong sun and frame 24 where the sun is weak and measures a wrong factor."""
    rng = np.random.default_rng(1)
    rows = []
    for frame_id, scale in ((38, sun_scale), (24, 10.0)):
        for key, k in TRUE_K.items():
            sun_k = weak_sun_k if (key == "sun" and frame_id == 24) else k
            light_scale = scale if key == "sun" else 1000.0
            rows.append(_measure("run_a", frame_id, key, sun_k, light_scale, rng=rng,
                                 pixels=lamp_pixels if key in LAMP_KEYS else None))
    return rows


def test_fit_takes_the_gain_from_strong_sun_frames_and_the_rest_relative_to_it():
    result = fit.fit_lights(_measurements(), min_pixels=100, min_lamp_pixels=10)
    frames = {(row["run"], row["frame_id"]): row for row in result["frames"]}
    assert frames[("run_a", 38)]["sun_strong"] is True and frames[("run_a", 24)]["sun_strong"] is False
    assert frames[("run_a", 38)]["sun_selected"] is True and frames[("run_a", 24)]["sun_selected"] is False
    assert result["sun_selection"] == {"mode": "share", "frames": ["run_a:38"], "min_sun_share": fit.MIN_SUN_SHARE}
    assert result["fit"]["sun"]["selection"] == "share"
    assert frames[("run_a", 38)]["shares"]["sun"] > 0.05 > frames[("run_a", 24)]["shares"]["sun"]
    assert result["exposure_gain"] == pytest.approx(1e-4, rel=2e-3)
    assert [entry["frame_id"] for entry in result["lights"]["sun"]["frames"]] == [38]
    ratios = [TRUE_K[key] / 1e-4 for key in FILL_KEYS]
    assert result["distant_unnormalized_factor"] == pytest.approx(float(np.median(ratios)), rel=3e-3)
    fills = result["fit"]["fills"]
    assert set(fills["per_light"]) == set(FILL_KEYS) and fills["unmeasured"] == []
    assert fills["spread"]["min"] == pytest.approx(1.4, rel=3e-3) and fills["spread"]["max"] == pytest.approx(1.8,
                                                                                                             rel=3e-3)
    assert fills["spread"]["relative_range"] == pytest.approx(0.4 / np.median(ratios), rel=1e-2)
    assert fills["per_light"]["fill_neg_z"]["frames"] == 2
    assert result["lamp_candela"] == pytest.approx(0.2, rel=3e-3) and result["lamps_weak"] is False
    assert result["fit"]["unfitted"] == {}
    per_class = result["lights"]["fill_pos_x"]["per_class"]
    assert set(per_class) == {"sunshield", "bus"} and per_class["bus"]["k"] == pytest.approx(1.5e-4, rel=3e-3)


def test_fit_refuses_without_a_strong_sun_frame():
    with pytest.raises(fit.NoStrongSunError, match="strong sun"):
        fit.fit_lights(_measurements(sun_scale=10.0), min_pixels=100)
    # A strong share with too few kept pixels does not count either.
    with pytest.raises(fit.NoStrongSunError, match="kept pixels"):
        fit.fit_lights(_measurements(), min_pixels=10 ** 6)
    assert issubclass(fit.NoStrongSunError, fit.FitRefused)


def test_named_sun_frames_override_the_share_rule():
    # Frame 24's sun share is far below the threshold and measures 5e-4: named, it alone sets the gain.
    result = fit.fit_lights(_measurements(), sun_frames=[("run_a", 24)], min_pixels=100, min_lamp_pixels=10)
    assert result["sun_selection"] == {"mode": "explicit", "frames": ["run_a:24"], "min_sun_share": None}
    assert result["exposure_gain"] == pytest.approx(5e-4, rel=2e-3)
    frames = {(row["run"], row["frame_id"]): row for row in result["frames"]}
    assert frames[("run_a", 24)]["sun_selected"] is True and frames[("run_a", 24)]["sun_strong"] is False
    assert frames[("run_a", 38)]["sun_selected"] is False and frames[("run_a", 38)]["sun_strong"] is True
    with pytest.raises(fit.NoStrongSunError, match="run_a:99 has no sun measurement"):
        fit.fit_lights(_measurements(), sun_frames=[("run_a", 38), ("run_a", 99)], min_pixels=100)
    with pytest.raises(fit.NoStrongSunError, match="run_a:38 kept .* fewer than"):
        fit.fit_lights(_measurements(), sun_frames=[("run_a", 38)], min_pixels=10 ** 6)


def test_sun_frame_names_are_parsed_and_checked_against_the_runs():
    assert fit.parse_sun_frame("20261023T084835Z_25477:38") == ("20261023T084835Z_25477", 38)
    for bad in ("run", "run:", ":5", "run:x", "run:-1"):
        with pytest.raises(ValueError, match="sun frame"):
            fit.parse_sun_frame(bad)
    records = [{"run_id": "r1", "frames": {5: {"cases": ["all", "none", "sun"]}, 6: {"cases": ["all", "none"]}}}]
    assert fit.named_sun_frames(["r1:5"], records) == [("r1", 5)]
    assert fit.named_sun_frames([("r1", 5)], records) == [("r1", 5)]
    for names, match in ((["r2:5"], "names no run"), (["r1:7"], "not a finished frame"), (["r1:6"], "no sun case"),
                         (["r1:5", "r1:5"], "distinct"), ([], "distinct")):
        with pytest.raises(ValueError, match=match):
            fit.named_sun_frames(names, records)


def test_lamps_with_few_pixels_are_marked_weak_and_missing_lights_stay_unfitted():
    # Frames with fewer than min_lamp_frame_pixels kept lamp pixels are not pooled at all.
    dropped = fit.fit_lights(_measurements(lamp_pixels=20), min_pixels=100, min_lamp_pixels=1000)
    assert dropped["lamp_candela"] is None and "200 kept pixels" in dropped["fit"]["unfitted"]["lamp_intensity_mode"]
    weak = fit.fit_lights(_measurements(lamp_pixels=20), min_pixels=100, min_lamp_pixels=1000,
                          min_lamp_frame_pixels=10)
    assert weak["lamps_weak"] is True and weak["lamp_candela"] == pytest.approx(0.2, rel=3e-3)
    assert all(weak["lights"][key]["weak"] for key in LAMP_KEYS)
    assert weak["lights"]["lamp_left_top"]["pixels"] == 40
    partial = [row for row in _measurements() if row["key"] not in ("lamp_right_top", "fill_pos_y")]
    result = fit.fit_lights(partial, min_pixels=100, min_lamp_pixels=10)
    assert result["fit"]["fills"]["unmeasured"] == ["fill_pos_y"] and result["lamps_weak"] is True
    no_lamps = fit.fit_lights([row for row in _measurements() if row["key"] not in LAMP_KEYS], min_pixels=100)
    assert no_lamps["lamp_candela"] is None and "lamp_intensity_mode" in no_lamps["fit"]["unfitted"]
    calibration = fit.calibration_from_fit(no_lamps, source="unit test", normal_maps=False, material_name="material")
    assert "lamp_intensity_mode" not in calibration
    assert "lamp_intensity_mode" in load_calibration(calibration)["defaults_used"]


def test_calibration_from_a_fit_loads_in_render_flight():
    result = fit.fit_lights(_measurements(), min_pixels=100, min_lamp_pixels=10)
    calibration = fit.calibration_from_fit(result, source="unit test fit", normal_maps=True,
                                           material_name="material_nm")
    assert calibration == {"schema": CALIBRATION_SCHEMA, "source": "unit test fit",
                           "exposure_gain": result["exposure_gain"], "ambient_rgb": [0.0, 0.0, 0.0],
                           "tone": {"type": "linear_clip"}, "material_normal_maps": True,
                           "material_name": "material_nm",
                           "distant_unnormalized_factor": result["distant_unnormalized_factor"],
                           "lamp_intensity_mode": {"candela": result["lamp_candela"]}}
    resolved = load_calibration(calibration)
    assert resolved["defaults_used"] == [] and resolved["tone"] == {"type": "linear_clip"}
    assert resolved["lamp_intensity_mode"] == {"candela": pytest.approx(0.2, rel=3e-3)}
    # The stage record reaches render_flight, which compares it with the render stage's receipt.
    assert (resolved["material_normal_maps"], resolved["material_name"]) == (True, "material_nm")


# ========================================================================================================
# RTX RUNS ON DISK
# ========================================================================================================
LIVE_CHECK = {"mad": 11.2, "mean_signed": -3.5, "psnr_db": 24.0}


def _write_run(root, name, source, frames, *, unfinished=(), completed=True, effective=True):
    """An RTX calibration run: frames maps frame_id -> {case: HDR RGB array}; unfinished frames hold only 'all'."""
    run = root / name
    (run / "frames").mkdir(parents=True)
    scene = {"source_scene": str(source / "source_scene.usdc"), "source_scene_sha256": MANIFEST["scene_sha256"]}
    (run / "settings.json").write_text(json.dumps({"schema": rtx.SCHEMA, "scene": scene}), encoding="utf-8")
    (run / "light_toggle.json").write_text(json.dumps({"method": "visibility", "effective": effective}))
    for frame_id, cases in {**frames, **{frame_id: {"all": None} for frame_id in unfinished}}.items():
        directory = run / "frames" / f"{frame_id:06d}"
        directory.mkdir()
        for case, hdr in cases.items():
            if hdr is not None:
                np.save(directory / f"{case}__hdr.npy", hdr.astype(np.float32))
            if case in PRIMS or case in ("dome", "none"):
                enabled = [] if case == "none" else [PRIMS.get(case, DOME)]
                (directory / f"{case}.json").write_text(json.dumps({"name": case, "enabled_lights": enabled}))
        if frame_id not in unfinished:
            live_check = {**LIVE_CHECK, "max_abs": 90, "per_class": {}}
            (directory / "summary.json").write_text(json.dumps({"frame_id": frame_id, "cases": ["all", *cases],
                                                                "live_check": live_check}))
    if completed:
        (run / "completed.json").write_text(json.dumps({"schema": rtx.SCHEMA, "source": str(source),
                                                        "frames": sorted(frames)}))
    return run


def test_read_rtx_run_takes_the_source_and_finished_frames_from_the_run(tmp_path):
    assert fit.RTX_SCHEMA == rtx.SCHEMA
    source = tmp_path / "captures" / "sources" / "capture_fit"
    hdr = np.zeros((2, 2, 3))
    run = _write_run(tmp_path, "run_done", source, {5: {"none": hdr, "sun": hdr}, 24: {"none": hdr}})
    record = fit.read_rtx_run(run)
    assert record["source"] == source and record["run_id"] == "run_done" and record["completed"] is True
    assert sorted(record["frames"]) == [5, 24] and record["frames"][5]["cases"] == ["all", "none", "sun"]
    assert record["source_scene_sha256"] == MANIFEST["scene_sha256"] and record["frames"][5]["live_check"] == LIVE_CHECK
    # A run that stopped: no completed.json, the source comes from settings.json, frame 52 is not finished.
    stopped = fit.read_rtx_run(_write_run(tmp_path, "run_stopped", source, {5: {"none": hdr}}, unfinished=(52,),
                                          completed=False))
    assert sorted(stopped["frames"]) == [5] and stopped["unfinished_frames"] == [52]
    assert sorted(stopped["frame_dirs"]) == [5, 52] and stopped["source"] == source
    other = _write_run(tmp_path, "run_other", source, {5: {"none": hdr}})
    (other / "completed.json").write_text(json.dumps({"source": str(tmp_path / "elsewhere"), "frames": [5]}))
    with pytest.raises(ValueError, match="differs"):
        fit.read_rtx_run(other)
    dark = _write_run(tmp_path, "run_dark", source, {5: {"none": hdr}}, effective=False)
    with pytest.raises(ValueError, match="not judged effective"):
        fit.read_rtx_run(dark)
    assert sorted(fit.read_rtx_run(dark, require_toggle=False)["frames"]) == [5]   # a reader of 'all' alone
    (run / "settings.json").write_text(json.dumps({"schema": "other"}))
    with pytest.raises(ValueError, match="g3-rtx-calibration-v1"):
        fit.read_rtx_run(run)
    with pytest.raises(FileNotFoundError):
        fit.read_rtx_run(tmp_path / "missing")


def test_a_single_light_case_must_have_rendered_exactly_its_light(tmp_path):
    source = tmp_path / "sources" / "capture_fit"
    run = _write_run(tmp_path, "run", source, {5: {"sun": np.ones((2, 2, 3))}})
    frame = fit.read_rtx_run(run)["frames"][5]
    assert fit.rtx_case_hdr(frame, "sun").shape == (2, 2, 3)
    (frame["dir"] / "sun.json").write_text(json.dumps({"enabled_lights": [SUN, FILL_X]}))
    with pytest.raises(ValueError, match="rendered the lights"):
        fit.rtx_case_hdr(frame, "sun")
    # 'none' is the baseline only when it rendered no light, and its record must say so.
    np.save(frame["dir"] / "none__hdr.npy", np.zeros((2, 2, 3), dtype=np.float32))
    (frame["dir"] / "none.json").write_text(json.dumps({"enabled_lights": []}))
    assert fit.rtx_case_hdr(frame, "none").shape == (2, 2, 3)
    (frame["dir"] / "none.json").write_text(json.dumps({"enabled_lights": [SUN]}))
    with pytest.raises(ValueError, match="case none rendered the lights"):
        fit.rtx_case_hdr(frame, "none")
    (frame["dir"] / "none.json").unlink()
    with pytest.raises(FileNotFoundError, match="none.json"):
        fit.rtx_case_hdr(frame, "none")


# ========================================================================================================
# THE WHOLE FIT WITH A FAKE RENDERER
# ========================================================================================================
LIGHT_SCALE = {"sun": 1000.0, "fill_pos_x": 1000.0, "fill_neg_z": 800.0, "lamp_left_top": 300.0}
FIT_K = {"sun": 1e-4, "fill_pos_x": 1.5e-4, "fill_neg_z": 1.8e-4, "lamp_left_top": 2e-5}
NONE_LEVEL = 1e-3
EMISSION = 200.0   # the fake Raster's emission in every render: only the no-light baseline removes it


def _raster_image(frame_id, key):
    """The fake Raster's linear RGB for one light: a ramp, with the sun 100x dimmer in frame 24."""
    scale = LIGHT_SCALE[key] * (0.01 if (key == "sun" and frame_id == 24) else 1.0)
    return np.repeat(_pattern(scale)[..., None], 3, axis=-1) * np.array([1.0, 0.9, 1.1])


def _rtx_cases(frame_id):
    cases = {"none": np.full((HEIGHT, WIDTH, 3), NONE_LEVEL), "dome": np.full((HEIGHT, WIDTH, 3), NONE_LEVEL)}
    for key, k in FIT_K.items():
        cases[key] = k * _raster_image(frame_id, key) + NONE_LEVEL
    return cases


class FakeRenderer:
    """Returns the active lights' ramps plus EMISSION, and the GT labels (or a frame's entry in masks) as its mask;
    records what it is asked."""

    def __init__(self):
        self.frames, self.renders, self.active, self.masks = [], [], None, {}

    def model(self):
        return {"schema": "fake"}

    def set_frame(self, delta, lights):
        self.frames.append((np.asarray(delta), set(lights)))
        return {}

    def set_light_subset(self, prims=None):
        self.active = None if prims is None else list(prims)

    def render(self, view, width, height, near, far):
        frame_id = int(view["name"].split("_")[1])
        keys = [key for key, prim in PRIMS.items() if prim in self.active]
        assert len(keys) <= 1, "the fit renders one light, or none for the baseline"
        self.renders.append((frame_id, keys[0] if keys else None))
        color = (_raster_image(frame_id, keys[0]) if keys else np.zeros((HEIGHT, WIDTH, 3))) + EMISSION
        return {"color": color, "mask": self.masks.get(frame_id, _labels())}


def _scene_light(key, prim):
    """An extracted light as nvdiffrast_capture.extract writes it: the sun normalized, fills not, lamps photometric."""
    if key.startswith("lamp_"):
        return {"prim": prim, "type": "sphere", "normalize": False, "intensity": 1.0, "exposure": 0.0,
                "color": [1.0, 0.9, 0.8], "photometric_power": 87951.0, "cone_angle_deg": 22.0, "cone_softness": 0.3}
    return {"prim": prim, "type": "distant", "normalize": key == "sun", "intensity": 1361.0 if key == "sun" else 3e4,
            "exposure": 0.0, "color": [1.0, 1.0, 1.0]}


def _row(frame_id, source):
    half = math.radians(10.0 * frame_id) / 2
    pose = [30.0 + frame_id, 4.0, -0.5, 0.0, 0.0, math.sin(half), math.cos(half)]
    body = body_matrix(pose)
    lamp_in_body = np.eye(4)
    lamp_in_body[3, :3] = (-0.14, -0.7, 1.17)
    frame = {"frame_id": frame_id, "capture_run_id": "capture_fit", "source_flight_id": "flight_fit",
             "camera_prim": "/Group2CaptureCamera_fit", "scene": {"inspector_prim": INSPECTOR},
             "body_world_pose_xyzw_gt": pose, "camera_in_body_transform": CAMERA_IN_BODY.tolist(),
             "camera_world_transform_gt": (CAMERA_IN_BODY @ body).tolist(), "camera_calibration": dict(OPTICS),
             "quaternion_order": QUATERNION_ORDER, "matrix_convention": MATRIX_CONVENTION}
    gt = source / "source_frames" / f"{frame_id:06d}" / "component_ids.png"
    gt.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(_labels()).save(gt)
    lights = {path: np.eye(4).tolist() for path in (SUN, DOME, FILL_X, FILL_NZ)}
    lights[LAMP] = (lamp_in_body @ body).tolist()
    return {"frame": frame, "source_component_gt": gt.relative_to(source).as_posix(), "light_world_transforms": lights,
            "lighting_state_sha256": "L0"}


@pytest.fixture
def fit_flow(tmp_path, monkeypatch):
    source = tmp_path / "captures" / "sources" / "capture_fit"
    rows = [_row(frame_id, source) for frame_id in (5, 24, 38)]
    renderer, opened = FakeRenderer(), []
    scene = {"lights": [_scene_light(key, prim) for key, prim in PRIMS.items()], "meters_per_unit": 1.0,
             "skipped_lights": {DOME: "dome light: lights only the background in RTX"},
             "inspector_world": STAGE_INSPECTOR.tolist()}

    def open_renderer(stage, inspector_prim, *, ssaa, lighting, normal_maps):
        opened.append({"stage": stage, "inspector_prim": inspector_prim, "ssaa": ssaa, "lighting": lighting,
                       "normal_maps": normal_maps})
        return scene, renderer, {"extract_s": 0.1, "upload_s": 0.2, "device": {"name": "cpu"}}

    monkeypatch.setattr(fit, "load_source", lambda source_dir, verify=True: (MANIFEST, rows))
    monkeypatch.setattr(fit, "material_stage", lambda *args, **kwargs: tmp_path / "material" / material.STAGE_FILE)
    monkeypatch.setattr(fit, "material_receipt", lambda stage, manifest: {"schema": material.SCHEMA,
                                                                          "normal_maps": False})
    monkeypatch.setattr(fit, "open_renderer", open_renderer)
    runs = tmp_path / "rtx_calibration"
    run_a = _write_run(runs, "run_a", source, {5: _rtx_cases(5), 24: _rtx_cases(24)}, unfinished=(52,),
                       completed=False)
    run_b = _write_run(runs, "run_b", source, {24: _rtx_cases(24), 38: _rtx_cases(38)})
    return {"runs": [run_a, run_b], "renderer": renderer, "opened": opened, "out": tmp_path / "light_fit" / "1",
            "source": source, "scene": scene}


FLOW = {"min_pixels": 50, "min_lamp_frame_pixels": 10, "min_lamp_pixels": 10}


def test_fit_renders_each_frame_and_light_once_per_source_and_writes_a_loadable_calibration(fit_flow):
    report = fit.fit_light_calibration(fit_flow["runs"], fit_flow["out"], raster_root=fit_flow["out"].parent, **FLOW)
    out = fit_flow["out"]
    assert sorted(path.name for path in out.iterdir()) == sorted([fit.CALIBRATION_FILE, fit.REPORT_FILE])
    calibration = json.loads((out / fit.CALIBRATION_FILE).read_text(encoding="utf-8"))
    assert calibration["schema"] == CALIBRATION_SCHEMA and calibration["tone"] == {"type": "linear_clip"}
    assert calibration["ambient_rgb"] == [0.0, 0.0, 0.0]
    assert calibration["exposure_gain"] == pytest.approx(1e-4, rel=1e-4)
    assert calibration["distant_unnormalized_factor"] == pytest.approx(1.65, rel=1e-4)
    assert calibration["lamp_intensity_mode"] == {"candela": pytest.approx(0.2, rel=1e-4)}
    assert "run_a" in calibration["source"] and "run_b" in calibration["source"]
    assert calibration["material_normal_maps"] is False and calibration["material_name"] == fit.MATERIAL_NAME
    resolved = load_calibration(out / fit.CALIBRATION_FILE)
    assert resolved["defaults_used"] == [] and resolved["file"] == str(out / fit.CALIBRATION_FILE)

    # One renderer for the source, built with the neutral constants; each frame posed once, rendered once with no
    # light (the emission baseline) and once per light although frame 24 is in both runs; the dome is not shaded.
    renderer = fit_flow["renderer"]
    assert len(fit_flow["opened"]) == 1 and fit_flow["opened"][0]["lighting"] == fit.NEUTRAL_LIGHTING
    assert fit_flow["opened"][0]["inspector_prim"] == INSPECTOR and renderer.active is None
    assert len(renderer.frames) == 3 and len(renderer.renders) == 3 * (len(PRIMS) + 1)
    assert set(renderer.renders) == {(frame_id, key) for frame_id in (5, 24, 38) for key in (*PRIMS, None)}
    stored = json.loads((out / fit.REPORT_FILE).read_text(encoding="utf-8"))
    assert stored["status"] == "complete" and stored["schema"] == fit.FIT_SCHEMA
    assert stored["sources"][0]["lights_not_shaded"].keys() == {"dome"}
    assert stored["sources"][0]["lights"]["sun"]["normalize"] is True
    assert stored["sources"][0]["lights"]["lamp_left_top"]["color_luma"] == pytest.approx(
        0.2126 + 0.9 * 0.7152 + 0.8 * 0.0722)
    assert [run["unfinished_frames"] for run in stored["runs"]] == [[52], []]
    assert len(stored["measurements"]) == 4 * 4 and all("samples" not in row for row in stored["measurements"])
    assert all(row["none_subtracted"] for row in stored["measurements"])
    # Frame 24's sun is 100x dimmer, so only frames 5 and 38 set the gain.
    assert stored["sun_selection"] == {"mode": "share", "frames": ["run_a:5", "run_b:38"],
                                       "min_sun_share": fit.MIN_SUN_SHARE}
    assert sorted(entry["frame_id"] for entry in stored["lights"]["sun"]["frames"]) == [5, 38]
    assert all(entry["live_check"] == LIVE_CHECK for entry in stored["lights"]["sun"]["frames"])
    assert "strong-sun frames (sun share >= 0.1) run_a:5, run_b:38 (sun_selection share)" in calibration["source"]
    assert stored["fit"]["lamps"]["weak"] is True    # one of the four lamps measured
    assert stored["frames"][0]["aligned_fraction"] == 1.0 and stored["frames"][0]["skipped"] is None
    assert stored["frames"][0]["interior_pixels"] > 0 and stored["frames"][0]["live_check"] == LIVE_CHECK
    assert stored["frames"][0]["raster_baseline_luma_max"] == pytest.approx(EMISSION)
    assert report["calibration"] == calibration
    with pytest.raises(FileExistsError):
        fit.fit_light_calibration(fit_flow["runs"], out, raster_root=out.parent)


def test_named_sun_frames_set_the_gain_in_the_whole_flow(fit_flow):
    # run_a:24 has a weak sun share, run_a:5 a strong one: the named list, not the share, decides.
    report = fit.fit_light_calibration(fit_flow["runs"], fit_flow["out"], raster_root=fit_flow["out"].parent,
                                       sun_frames=["run_a:24", ("run_b", 38)], **FLOW)
    assert report["sun_selection"] == {"mode": "explicit", "frames": ["run_a:24", "run_b:38"], "min_sun_share": None}
    assert report["settings"]["sun_frames"] == ["run_a:24", "run_b:38"]
    shares = {(row["run"], row["frame_id"]): row for row in report["frame_shares"]}
    assert shares[("run_a", 24)]["sun_selected"] and not shares[("run_a", 24)]["sun_strong"]
    assert shares[("run_a", 5)]["sun_strong"] and not shares[("run_a", 5)]["sun_selected"]
    assert report["calibration"]["exposure_gain"] == pytest.approx(1e-4, rel=1e-4)
    assert "named sun frames run_a:24, run_b:38 (sun_selection explicit)" in report["calibration"]["source"]


def test_named_sun_frames_are_checked_before_anything_renders(fit_flow):
    for names, match in ((["run_x:5"], "names no run"), (["run_a:52"], "not a finished frame"),
                         (["run_a:5", "run_a:5"], "distinct")):
        with pytest.raises(ValueError, match=match):
            fit.fit_light_calibration(fit_flow["runs"], fit_flow["out"], raster_root=fit_flow["out"].parent,
                                      sun_frames=names)
    assert not fit_flow["out"].exists() and not fit_flow["opened"]
    with pytest.raises(SystemExit):
        fit.main(["--runs", str(fit_flow["runs"][0]), "--output", "o", "--sun-frames", "run_a"])


def test_frames_the_raster_mask_does_not_line_up_with_are_skipped(fit_flow, capsys):
    misaligned = _labels()
    misaligned[misaligned == BUS] = FAMILY_IDS["structure"]
    renderer = fit_flow["renderer"]
    renderer.masks[5] = misaligned
    report = fit.fit_light_calibration(fit_flow["runs"], fit_flow["out"], raster_root=fit_flow["out"].parent, **FLOW)
    rows = {(row["run"], row["frame_id"]): row for row in report["frames"]}
    sunshield, bus = 12 * WIDTH - 4, 11 * (WIDTH // 2)
    assert rows[("run_a", 5)]["aligned_fraction"] == pytest.approx(sunshield / (sunshield + bus))
    assert "below min_aligned_fraction 0.8" in rows[("run_a", 5)]["skipped"]
    assert rows[("run_b", 38)]["skipped"] is None
    assert {m["frame_id"] for m in report["measurements"]} == {24, 38}
    assert report["sun_selection"]["frames"] == ["run_b:38"]
    assert (5, "sun") not in renderer.renders and (5, None) in renderer.renders

    # Every frame skipped: a refused report, and exit code 2 from the command line.
    renderer.masks.update({24: misaligned, 38: misaligned})
    out = fit_flow["out"].parent / "2"
    with pytest.raises(fit.FitRefused, match="No light was measured"):
        fit.fit_light_calibration(fit_flow["runs"], out, raster_root=out.parent, **FLOW)
    stored = json.loads((out / fit.REPORT_FILE).read_text(encoding="utf-8"))
    assert stored["status"] == "refused" and len(stored["frames"]) == 4
    assert all(row["skipped"] for row in stored["frames"])
    out = fit_flow["out"].parent / "3"
    assert fit.main(["--runs", *map(str, fit_flow["runs"]), "--output", str(out), "--raster-root",
                     str(out.parent)]) == 2
    error = capsys.readouterr().err
    assert "refused: No light was measured" in error and str(out / fit.REPORT_FILE) in error


def test_a_light_set_the_fitted_constants_cannot_describe_is_refused(fit_flow):
    lights = {light["prim"]: light for light in fit_flow["scene"]["lights"]}
    for prim, field, value, match in ((SUN, "normalize", False, "sun is normalize=false"),
                                      (FILL_X, "normalize", True, "fill_pos_x is normalize=true")):
        lights[prim][field] = value
        with pytest.raises(ValueError, match=match):
            fit.fit_light_calibration(fit_flow["runs"], fit_flow["out"], raster_root=fit_flow["out"].parent)
        lights[prim][field] = not value
    other_lamp = LAMP.replace("LeftArmPivot", "RightArmPivot").replace("/Top/", "/Bottom/")
    fit_flow["scene"]["lights"].append({**lights[LAMP], "prim": other_lamp, "photometric_power": 5e4})
    with pytest.raises(ValueError, match=r"lamps differ in \['photometric_power'\]"):
        fit.fit_light_calibration(fit_flow["runs"], fit_flow["out"], raster_root=fit_flow["out"].parent)
    # Lamp colour may differ: the Raster applies each lamp's own.
    fit_flow["scene"]["lights"][-1] = {**lights[LAMP], "prim": other_lamp, "color": [0.5, 0.5, 1.0]}
    assert fit.light_model(fit_flow["scene"])["lamp_right_bottom"]["color_luma"] == pytest.approx(
        0.5 * (0.2126 + 0.7152) + 0.0722)
    assert not fit_flow["out"].exists()


def test_a_fit_without_a_strong_sun_frame_writes_only_a_refused_report(fit_flow, monkeypatch, capsys):
    monkeypatch.setitem(LIGHT_SCALE, "sun", 5.0)
    out = fit_flow["out"]
    runs = fit_flow["runs"]
    for run in runs:
        for frame_dir in (run / "frames").iterdir():
            if (frame_dir / "sun__hdr.npy").is_file():
                np.save(frame_dir / "sun__hdr.npy", (FIT_K["sun"] * _raster_image(int(frame_dir.name), "sun")
                                                     + NONE_LEVEL).astype(np.float32))
    with pytest.raises(fit.NoStrongSunError, match="face the sun"):
        fit.fit_light_calibration(runs, out, raster_root=out.parent, min_pixels=50)
    assert sorted(path.name for path in out.iterdir()) == [fit.REPORT_FILE]
    stored = json.loads((out / fit.REPORT_FILE).read_text(encoding="utf-8"))
    assert stored["status"] == "refused" and "strong sun" in stored["error"] and stored["measurements"]
    other = out.parent / "cli"
    assert fit.main(["--runs", *map(str, runs), "--output", str(other), "--raster-root", str(out.parent),
                     "--min-pixels", "50"]) == 2
    assert "refused: No frame has a strong sun signal" in capsys.readouterr().err
    assert sorted(path.name for path in other.iterdir()) == [fit.REPORT_FILE]


def test_the_material_stage_folder_and_normal_maps_must_match_the_stage_receipt(fit_flow, monkeypatch, tmp_path):
    calls = []

    def stage(source_dir, manifest, raster_root, **kwargs):
        calls.append(kwargs)
        return tmp_path / kwargs["name"] / material.STAGE_FILE

    monkeypatch.setattr(fit, "material_stage", stage)
    # The fixture's receipt holds no normal maps: asking for them is refused before anything renders.
    with pytest.raises(ValueError, match="holds normal_maps=False, not the requested True"):
        fit.fit_light_calibration(fit_flow["runs"], fit_flow["out"], raster_root=fit_flow["out"].parent,
                                  normal_maps=True, **FLOW)
    assert calls == [{"build": False, "name": fit.NORMAL_MAP_MATERIAL_NAME, "normal_maps": True}]
    assert not fit_flow["out"].exists() and not fit_flow["renderer"].frames
    monkeypatch.setattr(fit, "material_receipt", lambda stage, manifest: {"schema": material.SCHEMA,
                                                                          "normal_maps": True})
    report = fit.fit_light_calibration(fit_flow["runs"], fit_flow["out"], raster_root=fit_flow["out"].parent,
                                       normal_maps=True, material_name="material_nm_v2", build_materials=True,
                                       **FLOW)
    assert calls[-1] == {"build": True, "name": "material_nm_v2", "normal_maps": True}
    assert report["settings"]["material_name"] == "material_nm_v2" and report["settings"]["normal_maps"] is True
    assert report["calibration"]["material_normal_maps"] is True
    assert report["calibration"]["material_name"] == "material_nm_v2"
    assert fit_flow["opened"][-1]["normal_maps"] is True
    assert report["sources"][0]["material_stage"] == str(tmp_path / "material_nm_v2" / material.STAGE_FILE)


def test_material_stage_names_and_folders(tmp_path):
    assert fit.material_stage_name(None, False) == "material" and fit.material_stage_name(None, True) == "material_nm"
    assert fit.material_stage_name("material_nm.v2", False) == "material_nm.v2"
    for bad in ("../material", "a/b", ".hidden", "with space"):
        with pytest.raises(ValueError, match="plain folder name"):
            fit.material_stage_name(bad, True)
        with pytest.raises(SystemExit):
            fit.main(["--runs", str(tmp_path), "--output", str(tmp_path / "o"), "--material-name", bad])
    directory = tmp_path / "raster" / "capture_fit" / "material_nm"
    with pytest.raises(FileNotFoundError, match="capture_fit"):
        fit.material_stage(tmp_path, {"capture_run_id": "capture_fit"}, tmp_path / "raster", name="material_nm")
    directory.mkdir(parents=True)
    (directory / material.RECEIPT_FILE).write_text("{}", encoding="utf-8")
    assert fit.material_stage(tmp_path, {"capture_run_id": "capture_fit"}, tmp_path / "raster",
                              name="material_nm", normal_maps=True) == directory / material.STAGE_FILE


def test_cli_lists_each_runs_source_and_needs_an_output_to_fit(fit_flow, capsys):
    assert fit.main(["--runs", *map(str, fit_flow["runs"]), "--list-sources"]) == 0
    assert capsys.readouterr().out.splitlines() == [f"capture_fit\t{fit_flow['source']}"]
    with pytest.raises(SystemExit):
        fit.main(["--runs", str(fit_flow["runs"][0])])
    for option, value in (("--min-signal", "0"), ("--min-pixels", "0"), ("--min-lamp-pixels", "-5"),
                          ("--min-lamp-frame-pixels", "0"), ("--min-aligned-fraction", "1.5"), ("--near-m", "-1"),
                          ("--ssaa", "0")):
        with pytest.raises(SystemExit):
            fit.main(["--runs", str(fit_flow["runs"][0]), "--output", "o", option, value])
    with pytest.raises(ValueError, match="distinct"):
        fit.fit_light_calibration([fit_flow["runs"][0]] * 2, fit_flow["out"])
    assert not fit_flow["out"].exists() and not fit_flow["opened"]


# ========================================================================================================
# FILE HYGIENE
# ========================================================================================================
def test_new_raster_files_name_no_account_paths_and_use_lf_line_ends():
    package = Path(fit.__file__).resolve().parents[2]
    files = [package / "G2_benchmark" / "raster" / name for name in
             ("fit_light_calibration.py", "compare_renders.py", "light_keys.py", "render_flight.py",
              "nvdiffrast_capture.py", "rtx_calibration.py")]
    sbatch = package / "G2_benchmark" / "sbatch" / "fit_light_calibration.sbatch"
    for path in (*files, sbatch, Path(__file__).resolve()):
        assert b"\r" not in path.read_bytes(), f"{path.name} has CR line ends"
    accounts = ("y" + "liu", "h" + "zhang")
    for path in (*files, sbatch):
        text = path.read_text(encoding="utf-8")
        # Account folders are always written as $USER, %u or <user>, never as a literal name.
        assert not re.search(r"/home/\w", text) and not re.search(r"/data/scratch/(?![$%<])", text)
        assert not any(account in text for account in accounts), path.name
    script = sbatch.read_text(encoding="utf-8")
    for line in ("#SBATCH --partition=interactive", "#SBATCH --gres=shard:6", "#SBATCH --cpus-per-task=8",
                 "#SBATCH --mem=32G", "#SBATCH --time=00:30:00",
                 "#SBATCH --output=/data/scratch/%u/jwst_output/G2_model_output/raster/logs/%x_%j.log"):
        assert line in script
    assert "-m G2_benchmark.raster.fit_light_calibration" in script and "--list-sources" in script
    assert f'"${{material_dir}}/{material.RECEIPT_FILE}"' in script and "flock 9" in script
    assert "${JWST_OUTPUT_ROOT:-" in script and "light_fit/${SLURM_JOB_ID}" in script
    assert "${RASTER_PYTHON}" in script and "${RUNS" in script
    assert '--sun-frames "${sun_frames[@]}"' in script and "${SUN_FRAMES:-}" in script
    for option in ("--min-pixels", "--min-lamp-frame-pixels", "--min-lamp-pixels", "--min-aligned-fraction"):
        assert option in script
    assert '--output "${material_dir}" < /dev/null' in script and "^capture_" in script
    assert '"${RASTER_ROOT}/${capture_run_id}/${MATERIAL_NAME}"' in script and "--material-name" in script
    assert 'NORMAL_MAPS="${NORMAL_MAPS:-0}"' in script and "material_args+=(--normal-maps)" in script


# ========================================================================================================
# FRAME CONSISTENCY AND THE LIVE-PHOTO TONE CURVE
# ========================================================================================================
def _all_light_paths():
    """All 12 L0 light paths, built from the light-key suffixes below the scene and Inspector roots."""
    from G2_benchmark.raster.light_keys import LIGHT_ROLES
    return {key: ("/World/envs/env_0/Inspector/Visual" if key.startswith("lamp_") else "/World/envs/env_0") + suffix
            for key, suffix in LIGHT_ROLES}


def _consistency_frame(tmp_path, single_scale, *, reference=True):
    """A frame directory with 'none', every single light and (optionally) 'all_repeat' = the sum of the lights."""
    directory = tmp_path / f"frame_{single_scale}"
    directory.mkdir()
    paths, base = _all_light_paths(), np.full((4, 4, 3), 0.5, dtype=np.float32)
    total = np.zeros_like(base)
    for index, (key, path) in enumerate(paths.items()):
        light = base * (index + 1) / 10.0
        total += light
        np.save(directory / f"{key}__hdr.npy", light * single_scale)
        (directory / f"{key}.json").write_text(json.dumps({"enabled_lights": [path]}))
    np.save(directory / "none__hdr.npy", np.zeros_like(base))
    (directory / "none.json").write_text(json.dumps({"enabled_lights": []}))
    cases = ["none", *paths]
    if reference:
        np.save(directory / "all_repeat__hdr.npy", total)
        cases.append("all_repeat")
    return {"dir": directory, "frame_id": 5, "cases": cases}


def test_frame_consistency_keeps_a_frame_whose_lights_add_up_and_flags_a_dark_first_frame(tmp_path):
    matte = np.ones((4, 4), dtype=bool)
    good = fit.frame_consistency(_consistency_frame(tmp_path, 1.0), matte)
    assert good["checked"] and good["passes"] and good["ratio"] == pytest.approx(1.0)
    assert fit._inconsistent(good) is None
    dark = fit.frame_consistency(_consistency_frame(tmp_path, 0.125), matte)
    assert dark["checked"] and not dark["passes"] and dark["ratio"] == pytest.approx(0.125)
    assert "outside" in fit._inconsistent(dark)
    unchecked = fit.frame_consistency(_consistency_frame(tmp_path, 0.5, reference=False), matte)
    assert unchecked["checked"] is False and fit._inconsistent(unchecked) is None


def test_fit_live_tone_recovers_a_known_compressive_curve(tmp_path):
    def curve(x):
        return np.clip(np.rint(255.0 * x / (x + 0.6)), 0, 255)
    directory = tmp_path / "frame_tone"
    directory.mkdir()
    hdr = np.geomspace(1e-4, 30.0, 300 * 300, dtype=np.float32).reshape(300, 300)
    hdr = np.stack([hdr, hdr * 0.9, hdr * 1.1], axis=-1)
    np.save(directory / "all_repeat__hdr.npy", hdr)
    Image.fromarray(curve(hdr).astype(np.uint8)).save(directory / "rgb_rt.png")
    Image.fromarray(np.full((300, 300), BUS, dtype=np.uint8)).save(directory / "component_ids.png")
    record = {"run_id": "run_tone", "frames": {5: {"dir": directory, "frame_id": 5, "cases": ["all_repeat"],
                                                    "original_rt": str(directory / "rgb_rt.png"),
                                                    "component_ids": str(directory / "component_ids.png")}}}
    result = fit.fit_live_tone([record], [("run_tone", 5)], [BUS])
    assert result["report"]["fitted"] and result["report"]["frames"] == ["run_tone:5"]
    tone = result["tone"]
    load_calibration({"schema": CALIBRATION_SCHEMA, "source": "test", "tone": tone})
    probe = np.array([[[0.01, 0.01, 0.01], [0.3, 0.3, 0.3], [2.0, 2.0, 2.0], [10.0, 10.0, 10.0]]], dtype=np.float32)
    from G2_benchmark.raster.render_flight import tone_map
    assert np.abs(tone_map(probe, tone).astype(int) - curve(probe)).max() <= 2
    assert result["report"]["residual"][0]["median_abs_levels"] <= 1.0
    for channel in tone["lut"]:
        levels = [level for _, level in channel]
        assert levels == sorted(levels) and channel[0][0] == 0.0


def test_tone_curve_points_are_non_decreasing_even_for_noisy_levels():
    rng = np.random.default_rng(0)
    hdr = np.geomspace(2e-3, 5.0, 20000)
    levels = np.clip(255 * hdr / (hdr + 1) + rng.normal(0, 8, hdr.size), 0, 255)
    points = fit.tone_curve_points(hdr, levels)
    values = [value for value, _ in points]
    assert values == sorted(set(values)) and [level for _, level in points] == sorted(level for _, level in points)


def test_no_consistent_frame_leaves_the_tone_unfitted():
    result = fit.fit_live_tone([{"run_id": "r", "frames": {}}], [], [BUS])
    assert result["tone"] is None and result["report"]["fitted"] is False
