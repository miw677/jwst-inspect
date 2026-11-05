"""Tests for the render-side pure parts: image statistics, id packing, ladder choice, exposure settings, the contract, views v2, device memory, intrinsics."""

from __future__ import annotations

import inspect
import json
import os
from pathlib import Path

import numpy as np
import pytest
import yaml

from dtlib import kitcontract, renders, renderstage
from programs import capture_suite, devicemem, exposure, imagestats, lod_sweep
import readable  # missing and untraversable paths both read as not mounted


def _newest_real_sidecar(runs_root: Path) -> Path | None:
    """The most recent render sidecar in the run tree, so the test follows the runs instead of pinning one."""
    if not readable.is_dir(runs_root):
        return None
    found = sorted(runs_root.glob("*_week_*/renders/**/*.sidecar.json"), key=lambda path: path.stat().st_mtime, reverse=True)
    return found[0] if found else None


RUNS_ROOT = Path(os.environ.get("DT_RUNS_ROOT", "/data/groups/digital_twin/records/milestones/m2_weeks_01_06/execution/runs"))
REAL_SIDECAR = _newest_real_sidecar(RUNS_ROOT)


class TestLuminance:
    def test_rec709_weights_on_pure_channels(self) -> None:
        rgb = np.zeros((1, 3, 3), dtype=np.uint8)
        rgb[0, 0, 0] = 255
        rgb[0, 1, 1] = 255
        rgb[0, 2, 2] = 255
        luma = imagestats.luminance(rgb)
        assert luma[0].tolist() == pytest.approx([0.2126, 0.7152, 0.0722])

    def test_alpha_is_premultiplied_onto_black(self) -> None:
        rgba = np.full((2, 2, 4), 255, dtype=np.uint8)
        rgba[..., 3] = 0
        assert imagestats.luminance(rgba).max() == 0.0
        rgba[..., 3] = 255
        assert imagestats.luminance(rgba).min() == pytest.approx(1.0)
        flat = imagestats.flatten_alpha(rgba)
        assert flat.shape == (2, 2, 3) and flat.dtype == np.uint8

    def test_flatten_alpha_refuses_bad_shapes(self) -> None:
        with pytest.raises(ValueError, match="HxWx3 or HxWx4"):
            imagestats.flatten_alpha(np.zeros((4, 4), dtype=np.uint8))


class TestExposureMetrics:
    def build(self, value: int, depth_value: float) -> tuple[np.ndarray, np.ndarray]:
        rgb = np.full((8, 8, 4), value, dtype=np.uint8)
        rgb[..., 3] = 255
        depth = np.full((8, 8), depth_value, dtype=np.float32)
        depth[:4] = np.inf
        return rgb, depth

    def test_subject_statistics_follow_the_depth_cut(self) -> None:
        rgb, depth = self.build(128, 10.0)
        metrics = imagestats.exposure_metrics(rgb, depth, background_cut_m=30.0)
        assert metrics["subject_fraction"] == pytest.approx(0.5)
        assert metrics["median"] == pytest.approx(128 / 255)
        assert metrics["mean"] == pytest.approx(128 / 255)
        assert metrics["clipped_fraction"] == 0.0
        assert metrics["black_fraction"] == 0.0

    def test_clipped_and_black_fractions(self) -> None:
        rgb, depth = self.build(255, 10.0)
        assert imagestats.exposure_metrics(rgb, depth, 30.0)["clipped_fraction"] == 1.0
        rgb[...] = 0
        rgb[..., 3] = 255
        assert imagestats.exposure_metrics(rgb, depth, 30.0)["black_fraction"] == 1.0

    def test_empty_subject_reports_zeros_not_nan(self) -> None:
        rgb, depth = self.build(128, 100.0)
        metrics = imagestats.exposure_metrics(rgb, depth, background_cut_m=30.0)
        assert metrics["subject_fraction"] == 0.0 and metrics["median"] == 0.0

    def test_matches_the_week_05_definition(self) -> None:
        rng = np.random.default_rng(50)
        rgb = rng.integers(0, 256, size=(16, 16, 4), dtype=np.uint8)
        rgb[..., 3] = 255
        depth = rng.uniform(1.0, 50.0, size=(16, 16)).astype(np.float32)
        cut = 25.0
        rgb_f = rgb.astype(np.float64)[..., :3] / 255.0
        luminance = rgb_f[..., 0] * 0.2126 + rgb_f[..., 1] * 0.7152 + rgb_f[..., 2] * 0.0722
        subject = np.isfinite(depth) & (depth > 0) & (depth < cut)
        values = luminance[subject]
        metrics = imagestats.exposure_metrics(rgb, depth, cut)
        assert metrics["subject_fraction"] == pytest.approx(float(subject.mean()))
        assert metrics["median"] == pytest.approx(float(np.median(values)))
        assert metrics["clipped_fraction"] == pytest.approx(float((values >= 1.0 - 1.0 / 255.0).mean()))
        assert metrics["p01"] == pytest.approx(float(np.percentile(values, 1)))
        assert metrics["p99"] == pytest.approx(float(np.percentile(values, 99)))


class TestSemanticSummary:
    def test_classes_exclude_background_and_unlabelled(self) -> None:
        ids = np.array([[0, 1], [2, 3]], dtype=np.uint32)
        labels = {"0": {"class": "BACKGROUND"}, "1": {"class": "UNLABELLED"}, "2": {"class": "a"}, "3": {"class": "b"}}
        summary = imagestats.semantic_summary(ids, labels, "class")
        assert summary["classes_present"] == ["a", "b"]
        assert summary["ids_present"] == [0, 1, 2, 3]
        assert summary["pixels_per_id"] == {0: 1, 1: 1, 2: 1, 3: 1}
        assert summary["unlabelled_fraction"] == pytest.approx(0.25)
        assert summary["background_fraction"] == pytest.approx(0.25)

    def test_ids_missing_from_the_map_count_as_unlabelled(self) -> None:
        ids = np.array([[5, 5], [5, 2]], dtype=np.uint32)
        summary = imagestats.semantic_summary(ids, {2: {"class": "a"}}, "class")
        assert summary["unlabelled_fraction"] == pytest.approx(0.75)
        assert summary["classes_present"] == ["a"]

    def test_string_labels_and_other_types_are_handled(self) -> None:
        ids = np.array([[0, 1, 2]], dtype=np.uint32)
        summary = imagestats.semantic_summary(ids, {0: "BACKGROUND", 1: {"prim": "x"}, 2: {"class": "a,b"}}, "class")
        assert summary["classes_present"] == ["a", "b"]
        assert summary["background_fraction"] == pytest.approx(1 / 3)


class TestIdPacking:
    def test_small_ids_pack_to_gray16_and_round_trip(self) -> None:
        ids = np.array([[0, 1], [65535, 7]], dtype=np.uint32)
        packed, encoding = imagestats.encode_ids_png(ids)
        assert encoding == imagestats.ID_PNG_GRAY16
        assert packed.dtype == np.uint16
        assert np.array_equal(imagestats.decode_ids_png(packed, encoding), ids)

    def test_large_ids_pack_to_rgba8_and_round_trip(self) -> None:
        ids = np.array([[0, 65536], [4294967295, 123456789]], dtype=np.uint32)
        packed, encoding = imagestats.encode_ids_png(ids)
        assert encoding == imagestats.ID_PNG_RGBA8_LE
        assert packed.shape == (2, 2, 4) and packed.dtype == np.uint8
        assert np.array_equal(imagestats.decode_ids_png(packed, encoding), ids)

    def test_png_round_trip_through_pil(self, tmp_path: Path) -> None:
        from PIL import Image

        for ids in (np.array([[0, 300]], dtype=np.uint32), np.array([[0, 70000]], dtype=np.uint32)):
            packed, encoding = imagestats.encode_ids_png(ids)
            path = tmp_path / f"{encoding}.png"
            Image.fromarray(packed).save(path)
            back = np.asarray(Image.open(path))
            assert np.array_equal(imagestats.decode_ids_png(back, encoding), ids)

    def test_unknown_encoding_is_refused(self) -> None:
        with pytest.raises(ValueError, match="unknown id png encoding"):
            imagestats.decode_ids_png(np.zeros((1, 1), dtype=np.uint16), "nope")


class TestLadder:
    def test_points_descend_geometrically(self) -> None:
        points = imagestats.ladder_points(2.0, 2e-9, 1.0)
        assert points[0] == 2.0
        assert all(a / b == pytest.approx(2.0) for a, b in zip(points, points[1:], strict=False))
        assert points[-1] >= 2e-9 and points[-1] / 2 < 2e-9
        assert len(imagestats.ladder_points(2.0, 2e-9, 4.0)) < len(points)

    def test_bad_ladder_is_refused(self) -> None:
        with pytest.raises(ValueError, match="ladder needs"):
            imagestats.ladder_points(1e-9, 2.0, 1.0)
        with pytest.raises(ValueError, match="stops_step"):
            imagestats.ladder_points(2.0, 1e-9, 0.0)

    def point(self, t: float, median: float, clipped: float = 0.0, subject: float = 0.5) -> dict[str, float]:
        return {"exposure_time_s": t, "median": median, "clipped_fraction": clipped, "subject_fraction": subject}

    def test_choice_is_closest_in_log_space_inside_the_band(self) -> None:
        points = [self.point(1.0, 0.95, clipped=0.8), self.point(0.5, 0.6), self.point(0.25, 0.3), self.point(0.125, 0.15), self.point(0.0625, 0.04)]
        choice = imagestats.band_choice(points, (0.05, 0.90), 0.2121, 0.25, 0.02)
        assert choice["reached_band"] is True
        assert choice["chosen"]["exposure_time_s"] == 0.125
        assert "admissible" in choice["reason"]

    def test_clipped_and_subject_floors_exclude_points(self) -> None:
        points = [self.point(1.0, 0.5, clipped=0.5), self.point(0.5, 0.2, subject=0.001)]
        choice = imagestats.band_choice(points, (0.05, 0.90), 0.2121, 0.25, 0.02)
        assert choice["reached_band"] is False and choice["chosen"] is None
        assert "no point inside band" in choice["reason"]

    def test_empty_points_and_bad_band(self) -> None:
        assert imagestats.band_choice([], (0.05, 0.9), 0.2, 0.25, 0.02)["reached_band"] is False
        with pytest.raises(ValueError, match="band must satisfy"):
            imagestats.band_choice([self.point(1.0, 0.5)], (0.9, 0.05), 0.2, 0.25, 0.02)


class TestExposureSettings:
    def test_tonemap_ops_order_matches_the_rtx_widget(self) -> None:
        assert exposure.TONEMAP_OPS == ("Clamp", "Linear (Off)", "Reinhard", "Modified Reinhard", "HejlHableAlu", "HableUc2", "Aces", "Iray")
        assert exposure.ExposureSettings().tonemap_op_name == "Linear (Off)"

    def test_carb_items_are_typed_and_extra_args_cover_both_branches(self) -> None:
        settings = exposure.ExposureSettings(exposure_time_s=2e-9)
        items = dict(settings.carb_items())
        assert isinstance(items["/rtx/post/tonemap/op"], int)
        assert isinstance(items["/rtx/post/tonemap/filmIso"], float)
        assert isinstance(items["/rtx/post/tonemap/enableSrgbToGamma"], bool)
        args = settings.extra_args()
        assert "--/rtx/post/tonemap/op=1" in args
        assert "--/rtx-defaults/post/tonemap/op=1" in args
        assert "--/rtx/post/tonemap/enableSrgbToGamma=true" in args
        assert any(a.startswith("--/rtx/post/tonemap/exposureTime=") for a in args)
        assert len(args) == 12

    def test_with_time_and_ev_rel(self) -> None:
        base = exposure.ExposureSettings(exposure_time_s=0.02)
        brighter = base.with_time(0.08)
        assert brighter.ev_rel(base) == pytest.approx(2.0)
        assert base.ev_rel(base) == 0.0
        assert exposure.ExposureSettings(f_number=10.0).ev_rel(base) == pytest.approx(-2.0)

    def test_invalid_values_are_refused(self) -> None:
        with pytest.raises(ValueError, match="tonemap_op"):
            exposure.ExposureSettings(tonemap_op=8)
        with pytest.raises(ValueError, match="exposure_time_s"):
            exposure.ExposureSettings(exposure_time_s=0.0)

    def test_readback_matches_compares_by_kind(self) -> None:
        settings = exposure.ExposureSettings()
        held = dict(settings.carb_items())
        held[exposure.HISTOGRAM_ENABLED_PATH] = False
        assert exposure.readback_matches(settings, held)
        held["/rtx/post/tonemap/op"] = 6
        assert not exposure.readback_matches(settings, held)
        held["/rtx/post/tonemap/op"] = 1
        held[exposure.HISTOGRAM_ENABLED_PATH] = True
        assert not exposure.readback_matches(settings, held)


class TestStageExposure:
    def stage(self, *, with_attrs: bool, render_settings: dict | None = None):
        from pxr import Sdf, Usd, UsdGeom

        stage = Usd.Stage.CreateInMemory()
        environment = UsdGeom.Xform.Define(stage, "/World/Environment").GetPrim()
        if with_attrs:
            environment.CreateAttribute("dt:exposure:time", Sdf.ValueTypeNames.Double).Set(0.004)
            environment.CreateAttribute("dt:exposure:iso", Sdf.ValueTypeNames.Double).Set(100.0)
            environment.CreateAttribute("dt:exposure:fNumber", Sdf.ValueTypeNames.Double).Set(5.0)
            environment.CreateAttribute("dt:exposure:tonemapOp", Sdf.ValueTypeNames.Int).Set(1)
            environment.CreateAttribute("dt:exposure:responsivity", Sdf.ValueTypeNames.Double).Set(1.0)
            environment.CreateAttribute("dt:exposure:srgbToGamma", Sdf.ValueTypeNames.Bool).Set(True)
        if render_settings is not None:
            stage.GetRootLayer().customLayerData = {"renderSettings": render_settings}
        return stage

    def test_all_six_attributes_are_read(self) -> None:
        settings = exposure.stage_exposure(self.stage(with_attrs=True))
        assert settings.exposure_time_s == pytest.approx(0.004)
        assert settings.tonemap_op == 1 and settings.srgb_to_gamma is True

    def test_partial_attributes_fail(self) -> None:
        stage = self.stage(with_attrs=True)
        stage.GetPrimAtPath("/World/Environment").RemoveProperty("dt:exposure:iso")
        with pytest.raises(exposure.ExposureError, match="missing dt:exposure:iso"):
            exposure.stage_exposure(stage)
        with pytest.raises(exposure.ExposureError, match="no prim"):
            exposure.stage_exposure(self.stage(with_attrs=False), "/World/Nowhere")

    def test_conflicting_render_settings_are_listed(self) -> None:
        conflicts = exposure.check_stage_render_settings(self.stage(with_attrs=False, render_settings={"rtx:post:tonemap:op": 6, "rtx:post:histogram:enabled": True, "rtx:pathtracing:spp": 64}))
        assert conflicts == ["rtx:post:histogram:enabled", "rtx:post:tonemap:op"]
        assert exposure.check_stage_render_settings(self.stage(with_attrs=False)) == []


class TestKitContract:
    def test_contract_declares_what_it_launches(self) -> None:
        settings = exposure.ExposureSettings(exposure_time_s=0.001)
        contract = kitcontract.build(exposure=settings, denoiser=False, experience="/isaac-sim/apps/isaacsim.exp.base.kit")
        assert contract["launch"]["renderer"] == "PathTracing"
        assert contract["launch"]["denoiser"] is False
        assert contract["launch"]["extra_args"] == [*settings.extra_args(), "--/rtx/post/histogram/enabled=false", "--/rtx-defaults/post/histogram/enabled=false", "--/rtx/rendermode=PathTracing", "--/rtx-defaults/rendermode=PathTracing"]
        expected = {e["path"]: e["value"] for e in contract["settings_expected"]}
        assert expected["/rtx/rendermode"] == "PathTracing"
        assert expected["/renderer/multiGpu/enabled"] is False
        assert expected["/rtx/post/tonemap/op"] == 1 and isinstance(expected["/rtx/post/tonemap/op"], int)
        assert expected["/rtx/post/histogram/enabled"] is False
        assert expected["/rtx/pathtracing/optixDenoiser/enabled"] is False
        assert contract["required_extensions"] == ["omni.replicator.core"]
        assert contract["exposure"]["exposure_time_s"] == 0.001

    def test_the_lane_is_a_parameter_and_the_reference_is_the_default(self) -> None:
        """A capture declares the lane it renders in, and the reference lane is what a caller gets without asking."""
        settings = exposure.ExposureSettings(exposure_time_s=0.001)
        fast = kitcontract.build(exposure=settings, denoiser=False, experience="/x.kit", renderer="RaytracedLighting", fast_render_mode="RaytracedLighting")
        reference = kitcontract.build(exposure=settings, denoiser=False, experience="/x.kit")
        assert fast["launch"]["renderer"] == "RaytracedLighting"
        assert {e["path"]: e["value"] for e in fast["settings_expected"]}["/rtx/rendermode"] == "RaytracedLighting"
        assert fast["fast_render_mode"] == "RaytracedLighting"
        # Both carb branches carry the lane at launch; the defaults branch is re-applied when a stage opens.
        assert "--/rtx/rendermode=RaytracedLighting" in fast["launch"]["extra_args"]
        assert "--/rtx-defaults/rendermode=RaytracedLighting" in fast["launch"]["extra_args"]
        assert reference["launch"]["renderer"] == kitcontract.REFERENCE_RENDERER == "PathTracing"
        assert reference["reference_renderer"] == "PathTracing"

    def test_the_stage_lane_reaches_its_capture_and_probe_contracts(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """The fast lane a stage declares is what every contract it builds records, and no environment variable relabels it."""
        monkeypatch.setenv("DT_FAST_RENDER_MODE", "PathTracing")
        config_root = Path(__file__).resolve().parents[1] / "config"
        knobs: dict = {}
        for layer in (config_root / "common" / "pipeline.yaml", config_root / "experiments" / "paired_render_v1.yaml"):
            knobs.update({name: entry["value"] for name, entry in (yaml.safe_load(layer.read_text()) or {}).get("knobs", {}).items()})
        lane = knobs["PAIRED_FAST_RENDER_MODE"]
        for renderer in ("RealTimePathTracing", kitcontract.REFERENCE_RENDERER):
            contract = renderstage.lane_contract(knobs, exposure_time_s=0.001, renderer=renderer, fast_render_mode=lane)
            assert contract["fast_render_mode"] == lane == "RaytracedLighting"
            assert contract["launch"]["renderer"] == renderer
        for function in (renderstage.capture, renderstage.probe_rendermode):
            assert "fast_render_mode" in inspect.signature(function).parameters
        assert kitcontract.FAST_RENDER_MODE == "RaytracedLighting"

    def test_the_real_time_lane_declares_the_flag_that_offers_it(self) -> None:
        """RTX Real-Time is held only when the build is told to offer it, so the contract declares that flag with the lane."""
        contract = kitcontract.build(exposure=exposure.ExposureSettings(), denoiser=True, experience="/x.kit", renderer="RaytracedLighting")
        declared = {entry["path"]: entry["value"] for entry in contract["settings_expected"]}
        assert declared["/rtx/rendermode"] == "RaytracedLighting"
        assert declared["/persistent/rtx/modes/rt/enabled"] is True
        assert "--/persistent/rtx/modes/rt/enabled=true" in contract["launch"]["extra_args"]

    def test_the_reference_lane_declares_no_mode_flag(self) -> None:
        """The reference needs no flag, so nothing extra is declared for it."""
        contract = kitcontract.build(exposure=exposure.ExposureSettings(), denoiser=True, experience="/x.kit")
        assert "/persistent/rtx/modes/rt/enabled" not in {entry["path"] for entry in contract["settings_expected"]}

    def test_a_setting_outside_the_live_branch_is_written_once(self) -> None:
        """A /persistent setting has no /rtx-defaults twin, so declaring one must not ask for a path that cannot exist."""
        contract = kitcontract.build(
            exposure=exposure.ExposureSettings(), denoiser=True, experience="/x.kit",
            launch_settings={"/persistent/rtx/modes/rt/enabled": False},
        )
        args = contract["launch"]["extra_args"]
        assert "--/persistent/rtx/modes/rt/enabled=false" in args
        assert not [a for a in args if a.startswith("--/rtx-defaults/persistent")]
        assert {"path": "/persistent/rtx/modes/rt/enabled", "value": False} in contract["settings_expected"]

    def test_a_contract_without_a_lane_is_refused(self) -> None:
        """A frame whose lane is unnamed cannot be attributed to either side of the comparison."""
        with pytest.raises(ValueError, match="renderer"):
            kitcontract.build(exposure=exposure.ExposureSettings(), denoiser=True, experience="/x.kit", renderer="")

    def test_denoiser_must_be_bool(self) -> None:
        with pytest.raises(TypeError, match="denoiser"):
            kitcontract.build(exposure=exposure.ExposureSettings(), denoiser="on", experience="/x.kit")  # type: ignore[arg-type]

    def test_contract_round_trips_through_json(self, tmp_path: Path) -> None:
        contract = kitcontract.build(exposure=exposure.ExposureSettings(), denoiser=True, experience="/x.kit", settings_expected_extra=({"path": "/rtx/pathtracing/spp", "value": 128},))
        path = tmp_path / "contract.json"
        path.write_text(json.dumps(contract), encoding="utf-8")
        # the declared lane is appended after the caller's extras, so membership is what the round trip must preserve
        assert {"path": "/rtx/pathtracing/spp", "value": 128} in json.loads(path.read_text(encoding="utf-8"))["settings_expected"]


class TestViewsV2:
    def test_valid_views_are_normalised(self) -> None:
        views = capture_suite.validate_views([{"name": "a", "position": [1, 2, 3], "look_at": [0, 0, 0], "ev": -1, "tag": "hero"}, {"name": "b", "position": [0, 5, 0], "look_at": [0, 0, 0], "exposure_time_s": 0.01, "focal_length_mm": 35.0}])
        assert views[0]["position"] == [1.0, 2.0, 3.0] and views[0]["ev"] == -1.0 and views[0]["tag"] == "hero"
        assert views[1]["exposure_time_s"] == 0.01 and views[1]["focal_length_mm"] == 35.0

    def test_a_time_code_is_kept_as_a_number(self) -> None:
        views = capture_suite.validate_views([{"name": "t00012", "position": [1, 2, 3], "look_at": [0, 0, 0], "time_code": 12}])
        assert views[0]["time_code"] == 12.0

    @pytest.mark.parametrize(
        ("raw", "match"),
        [
            ([], "non-empty"),
            ([{"position": [0, 0, 1], "look_at": [0, 0, 0]}], "name"),
            ([{"name": "a", "position": [0, 0, 1], "look_at": [0, 0, 0], "extra": 1}], "unknown keys"),
            ([{"name": "a", "position": [0, 0, 1]}], "missing keys"),
            ([{"name": "a", "position": [0, 0, 1], "look_at": [0, 0, 0]}, {"name": "a", "position": [0, 1, 1], "look_at": [0, 0, 0]}], "duplicate"),
            ([{"name": "a", "position": [0, 0, 1], "look_at": [0, 0, 0], "ev": 1, "exposure_time_s": 0.1}], "mutually exclusive"),
            ([{"name": "a", "position": [0, 0], "look_at": [0, 0, 0]}], "three"),
            ([{"name": "a", "position": [0, 0, 1], "look_at": [0, 0, 0], "exposure_time_s": -1}], "positive"),
            ([{"name": "a", "position": [0, 0, 1], "look_at": [0, 0, 0], "time_code": "12"}], "time_code"),
            ([{"name": "a", "position": [0, 0, 1], "look_at": [0, 0, 0], "time_code": float("nan")}], "time_code"),
        ],
    )
    def test_bad_views_fail(self, raw: list, match: str) -> None:
        with pytest.raises(capture_suite.ViewsError, match=match):
            capture_suite.validate_views(raw)


class TestIntrinsics:
    def test_derivation_from_the_projection_matrix(self) -> None:
        width, height = 1920, 1080
        focal, aperture_w, aperture_h = 50.0, 20.955, 15.2908
        projection = [0.0] * 16
        projection[0] = 2 * focal / aperture_w
        projection[5] = 2 * focal / aperture_h
        projection[11] = -1.0
        params = {"cameraProjection": projection, "cameraFocalLength": focal, "cameraAperture": [aperture_w, aperture_h]}
        intrinsics = capture_suite.camera_intrinsics(params, width, height)
        assert intrinsics["fx"] == pytest.approx(width * focal / aperture_w)
        assert intrinsics["fy"] == pytest.approx(height * focal / aperture_h)
        assert (intrinsics["cx"], intrinsics["cy"]) == (width / 2, height / 2)
        assert intrinsics["crosscheck"]["agrees"] is True

    @pytest.mark.skipif(REAL_SIDECAR is None, reason="the run tree holds no render sidecar to check against")
    def test_against_a_real_sidecar(self) -> None:
        sidecar = json.loads(REAL_SIDECAR.read_text(encoding="utf-8"))
        intrinsics = capture_suite.camera_intrinsics(sidecar["camera_params"], sidecar["width"], sidecar["height"])
        assert intrinsics["crosscheck"]["agrees"] is True
        assert intrinsics["fx"] == pytest.approx(intrinsics["fy"], rel=1e-3)

    def test_malformed_projection_fails(self) -> None:
        with pytest.raises(RuntimeError, match="cameraProjection"):
            capture_suite.camera_intrinsics({"cameraProjection": [1.0, 2.0]}, 4, 4)


class TestAnnotatorParams:
    def test_segmentation_and_boxes_carry_the_semantic_types(self) -> None:
        assert capture_suite.annotator_init_params("semantic_segmentation", ("class",)) == {"colorize": False, "semanticTypes": ["class"]}
        assert capture_suite.annotator_init_params("instance_segmentation", ("class", "prim")) == {"colorize": False, "semanticTypes": ["class", "prim"]}
        assert capture_suite.annotator_init_params("bounding_box_2d_tight", ("class",)) == {"semanticTypes": ["class"]}
        assert capture_suite.annotator_init_params("rgb", ("class",)) is None

    def test_jsonable_handles_numpy_and_bytes(self) -> None:
        payload = capture_suite.jsonable({"a": np.arange(3), "b": np.float32(1.5), "c": b"x", "d": [np.int64(2)]})
        assert json.dumps(payload) == '{"a": [0, 1, 2], "b": 1.5, "c": "x", "d": [2]}'


class TestDeviceMemory:
    def test_disabled_probe_is_unmeasured_not_zero(self) -> None:
        reading = devicemem.read_device_memory("none")
        assert reading["measured"] is False
        assert reading["device_used_mib"] is None and reading["process_mib"] is None
        assert reading["attribution"] == "unmeasured"

    def test_tracker_peak_reports_unmeasured_when_nothing_read(self) -> None:
        tracker = devicemem.MemoryTracker("none")
        tracker.baseline()
        tracker.sample("x")
        peak = tracker.peak()
        assert peak["measured"] is False and peak["peak_device_used_mib"] is None and peak["samples"] == 2

    def test_unknown_backend_is_refused(self) -> None:
        with pytest.raises(ValueError, match="unknown memory probe"):
            devicemem.read_device_memory("magic")

    def test_auto_reading_is_measured_or_explains_itself(self) -> None:
        reading = devicemem.read_device_memory("auto")
        if reading["measured"]:
            assert reading["device_total_mib"] > 0 and reading["source"] in ("pynvml", "nvidia-smi")
        else:
            assert reading["error"]


class TestLodSweepHelpers:
    def test_arm_parsing_and_frame_names(self) -> None:
        assert lod_sweep.parse_arm("ref=/tmp/a.usda") == ("ref", Path("/tmp/a.usda"))
        with pytest.raises(ValueError, match="NAME=STAGE"):
            lod_sweep.parse_arm("nope")
        with pytest.raises(ValueError, match="must not contain"):
            lod_sweep.parse_arm("a__b=/x")
        assert lod_sweep.frame_stem("ref", "cam0", 64, 1) == "ref__cam0__spp00064__r01"

    def test_pairwise_luma_mad(self) -> None:
        a = np.zeros((4, 4, 4), dtype=np.uint8)
        a[..., 3] = 255
        b = a.copy()
        b[..., :3] = 255
        assert lod_sweep.pairwise_luma_mad([a]) is None
        assert lod_sweep.pairwise_luma_mad([a, a]) == 0.0
        assert lod_sweep.pairwise_luma_mad([a, b]) == pytest.approx(1.0)


class TestRendersHostPath:
    def test_write_pngs_matches_the_container_encodings(self, tmp_path: Path) -> None:
        from PIL import Image

        rgb = np.zeros((4, 4, 4), dtype=np.uint8)
        rgb[..., 0] = 200
        rgb[..., 3] = 255
        ids = np.array([[0, 70000, 0, 0]] * 4, dtype=np.uint32)
        np.save(tmp_path / "v__rgb.npy", rgb)
        np.save(tmp_path / "v__semantic_segmentation.npy", ids)
        sidecar = {"schema": "capture_sidecar_v2", "view": "v", "buffers": {"rgb": {"path": "v__rgb.npy", "png": None, "png_writer": "host"}, "semantic_segmentation": {"path": "v__semantic_segmentation.npy", "png": None, "png_writer": "host"}}}
        (tmp_path / "v.sidecar.json").write_text(json.dumps(sidecar), encoding="utf-8")
        written = renders.write_pngs(tmp_path)
        assert {p.name for p in written} == {"v__rgb.png", "v__semantic_segmentation.png"}
        updated = json.loads((tmp_path / "v.sidecar.json").read_text(encoding="utf-8"))
        assert updated["buffers"]["semantic_segmentation"]["png_encoding"] == imagestats.ID_PNG_RGBA8_LE
        back = np.asarray(Image.open(tmp_path / "v__semantic_segmentation.png"))
        assert np.array_equal(imagestats.decode_ids_png(back, imagestats.ID_PNG_RGBA8_LE), ids)
        loaded = renders.load_view(tmp_path, "v")
        assert set(loaded["arrays"]) == {"rgb", "semantic_segmentation"}
