"""Control-flow tests for the container programs against a fake Kit: capture_suite, lod_sweep and kit_probe run end to end on the host."""

from __future__ import annotations

import json
from collections.abc import Iterator
from pathlib import Path

import numpy as np
import pytest
from fake_kit import FakeKit, FakeScene
from pxr import Usd, UsdGeom, UsdLux
from render_smoke import author_stage

from dtlib import kitcontract
from programs import capture_suite, kit_probe, lod_sweep
from programs.exposure import ExposureSettings

EXPERIENCE = "/isaac-sim/apps/isaacsim.exp.base.kit"


@pytest.fixture
def fake_kit_factory() -> Iterator:
    installed: list[tuple[FakeKit, dict]] = []

    def make(scene: FakeScene, **kwargs) -> FakeKit:
        kit = FakeKit(scene, **kwargs)
        previous = kit.install()
        installed.append((kit, previous))
        return kit

    yield make
    for kit, previous in reversed(installed):
        kit.restore(previous)


def views_for(names: tuple[str, ...] = ("front", "side"), **extra) -> list[dict]:
    base = [{"name": "front", "position": [0.0, -6.0, 2.0], "look_at": [0.0, 0.0, 0.0]}, {"name": "side", "position": [5.0, -3.0, 2.5], "look_at": [0.0, 0.0, 0.0]}]
    views = [v for v in base if v["name"] in names]
    for view in views:
        view.update(extra.get(view["name"], {}))
    return capture_suite.validate_views(views)


def contract_for(exposure: ExposureSettings, denoiser: bool = False) -> dict:
    return kitcontract.build(exposure=exposure, denoiser=denoiser, experience=EXPERIENCE, stage_settle_updates=1)


def run_capture(tmp_path: Path, **overrides) -> dict:
    stage = author_stage(tmp_path / "scene.usda")
    base = overrides.pop("base_exposure", ExposureSettings())
    options = {
        "views": views_for(),
        "width": 64,
        "height": 48,
        "total_spp": 128,
        "contract": contract_for(base),
        "annotators": capture_suite.DEFAULT_ANNOTATORS,
        "report_path": tmp_path / "capture_report.json",
        "base_exposure": base,
        "memory_probe": "none",
        "warmup_steps": 2,
    }
    options.update(overrides)
    return capture_suite.capture(stage, tmp_path / "renders", **options)


class TestCaptureFlow:
    def test_a_total_above_one_iteration_is_reported_frozen_unless_accumulation_is_raised(self, tmp_path: Path, fake_kit_factory) -> None:
        kit = fake_kit_factory(FakeScene(64, 48, radiance=40.0))
        frozen = run_capture(tmp_path / "frozen", total_spp=512)
        acc = frozen["accumulation"]
        assert acc["raised"] is False and acc["per_iteration_spp"] == 128
        assert acc["total_spp_limit"] == 128 and acc["effective_spp"] == 128
        sidecar = json.loads((tmp_path / "frozen" / "renders" / "front.sidecar.json").read_text(encoding="utf-8"))
        assert sidecar["render_category"] == "presentation"
        assert sidecar["gallery_fill_intensity"] == 0.0 and sidecar["view_exposure_override"] is None
        assert sidecar["accumulation"]["effective_spp"] == 128 and sidecar["iterations"] == 4
        raised = run_capture(tmp_path / "raised", total_spp=512, accumulate_total=True)
        acc = raised["accumulation"]
        assert acc["raised"] is True and acc["total_spp_limit_before"] == 128
        assert acc["total_spp_limit"] == 512 and acc["clamp_spp_limit"] == 512 and acc["effective_spp"] == 512
        assert kit.settings.get("/rtx/pathtracing/totalSpp") == 512
        sidecar = json.loads((tmp_path / "raised" / "renders" / "side.sidecar.json").read_text(encoding="utf-8"))
        assert sidecar["accumulation"]["effective_spp"] == 512

    def test_gallery_fill_is_a_layer_over_the_stage_the_renderer_opens(self, tmp_path: Path) -> None:
        stage_path = author_stage(tmp_path / "scene.usda")
        layer = capture_suite.gallery_fill_layer(stage_path, tmp_path / "renders", 0.25)
        assert layer.parent == tmp_path / "renders" and not list(layer.parent.glob("*.tmp.usda"))
        composed, source = Usd.Stage.Open(str(layer)), Usd.Stage.Open(str(stage_path))
        light = UsdLux.DomeLight(composed.GetPrimAtPath("/World/PresentationGalleryFill"))
        assert light.GetIntensityAttr().Get() == 0.25
        assert light.GetPrim().GetAttribute("visibleInPrimaryRay").Get() is False
        assert {str(p.GetPath()) for p in source.Traverse()} < {str(p.GetPath()) for p in composed.Traverse()}
        assert UsdGeom.GetStageUpAxis(composed) == UsdGeom.GetStageUpAxis(source)
        assert UsdGeom.GetStageMetersPerUnit(composed) == UsdGeom.GetStageMetersPerUnit(source)
        assert composed.GetDefaultPrim().GetPath() == source.GetDefaultPrim().GetPath()
        capture_suite._check_gallery_fill(composed, 0.25)
        with pytest.raises(RuntimeError, match="composed at intensity 0.25, asked 0.5"):
            capture_suite._check_gallery_fill(composed, 0.5)
        with pytest.raises(ValueError, match="reserved gallery-fill prim"):
            capture_suite._check_gallery_fill(composed, 0.0)
        with pytest.raises(ValueError, match="already contains reserved gallery-fill prim"):
            capture_suite.gallery_fill_layer(layer, tmp_path / "again", 0.25)

    def test_a_filled_capture_opens_the_fill_layer(self, tmp_path: Path, fake_kit_factory) -> None:
        kit = fake_kit_factory(FakeScene(64, 48, radiance=40.0))
        report = run_capture(tmp_path, views=views_for(("front",)), render_category="presentation", gallery_fill_intensity=0.25)
        assert report["gallery_fill_layer"] == str(tmp_path / "renders" / "presentation_fill.usda")
        assert kit.stage.GetPrimAtPath("/World/PresentationGalleryFill").IsValid()
        assert kit.stage.GetRootLayer().realPath == str(tmp_path / "renders" / "presentation_fill.usda")
        sidecar = json.loads((tmp_path / "renders" / "front.sidecar.json").read_text(encoding="utf-8"))
        assert sidecar["render_category"] == "presentation" and sidecar["gallery_fill_intensity"] == 0.25

    def test_gallery_fill_is_presentation_only(self, tmp_path: Path) -> None:
        stage = author_stage(tmp_path / "scene.usda")
        with pytest.raises(ValueError, match="gallery fill is presentation-only"):
            capture_suite.capture(
                stage, tmp_path / "renders", views=views_for(("front",)), width=64, height=48, total_spp=128,
                contract=contract_for(ExposureSettings()), annotators=capture_suite.DEFAULT_ANNOTATORS,
                report_path=tmp_path / "capture_report.json", render_category="mission_physics", gallery_fill_intensity=0.1,
            )

    def test_fixed_mode_writes_every_artifact(self, tmp_path: Path, fake_kit_factory) -> None:
        kit = fake_kit_factory(FakeScene(64, 48, radiance=40.0))
        result = run_capture(tmp_path, render_category="mission_physics")
        assert result["status"] == "MEASURED" and result["views"] == 2 and kit.closed
        assert result["schema"] == "capture_report_v2"
        probe = result["exposure"]["probe"]
        assert probe["responded"] is True and probe["inconclusive"] is False
        report = json.loads((tmp_path / "capture_report.json").read_text(encoding="utf-8"))
        assert report["views"] == 2 and report["memory_peak"]["measured"] is False
        renders = tmp_path / "renders"
        for name in ("front", "side"):
            sidecar = json.loads((renders / f"{name}.sidecar.json").read_text(encoding="utf-8"))
            assert sidecar["schema"] == "capture_sidecar_v2"
            assert sidecar["render_category"] == "mission_physics"
            assert sidecar["gallery_fill_intensity"] == 0.0 and sidecar["view_exposure_override"] is None and sidecar["variant"] is None
            assert set(sidecar["buffers"]) == set(capture_suite.DEFAULT_ANNOTATORS)
            for entry in sidecar["buffers"].values():
                assert (renders / entry["path"]).is_file()
                if entry["png"]:
                    assert (renders / entry["png"]).is_file()
            assert sidecar["buffers"]["rgb"]["png"] == f"{name}__rgb.png"
            assert sidecar["buffers"]["semantic_segmentation"]["png_encoding"] == "gray16"
            assert sidecar["exposure"]["mode"] == "fixed" and sidecar["exposure"]["readback_matches"] is True
            assert sidecar["exposure"]["tonemap_op_name"] == "Linear (Off)" and sidecar["exposure"]["auto_exposure_enabled"] is False
            assert sidecar["semantic"]["classes_present"] == ["a", "b"]
            assert 0.05 <= sidecar["rgb_stats"]["median"] <= 0.95
            assert sidecar["camera_intrinsics"]["crosscheck"]["agrees"] is True
            assert sidecar["timing"]["iterations"] == 1 and sidecar["timing"]["render_s"] >= 0
            assert sidecar["device_memory"]["measured"] is False
            labels = json.loads((renders / sidecar["labels_json"]).read_text(encoding="utf-8"))
            assert labels["annotators"]["semantic_segmentation"]["idToLabels"]["2"] == {"class": "a"}
            assert labels["annotators"]["instance_segmentation"]["png_encoding"] == "gray16"
        # the renderer saw the declared exposure on both branches
        assert kit.settings.get("/rtx-defaults/post/tonemap/op") == 1
        assert kit.settings.get("/rtx/post/tonemap/exposureTime") == pytest.approx(0.02)

    def test_view_ev_override_changes_the_time_and_is_recorded(self, tmp_path: Path, fake_kit_factory) -> None:
        fake_kit_factory(FakeScene(64, 48, radiance=40.0))
        result = run_capture(tmp_path, views=views_for(side={"ev": -1.0}))
        side = next(c for c in result["captures"] if c["view"] == "side")
        assert side["exposure"]["exposure_time_s"] == pytest.approx(0.01)
        assert side["exposure"]["ev_rel_base"] == pytest.approx(-1.0)
        front = next(c for c in result["captures"] if c["view"] == "front")
        assert front["rgb_stats"]["median"] > side["rgb_stats"]["median"]

    def test_ladder_mode_finds_the_band_and_records_the_curve(self, tmp_path: Path, fake_kit_factory) -> None:
        fake_kit_factory(FakeScene(64, 48, radiance=4000.0))
        result = run_capture(tmp_path, exposure_mode="ladder", ladder=(2.0, 2e-9, 1.0), ladder_spp=32)
        ladder = result["exposure"]["ladders"]["front"]
        assert ladder["reached_band"] is True
        chosen_t = ladder["chosen"]["exposure_time_s"]
        assert 0.05 <= ladder["chosen"]["median"] <= 0.90
        assert result["exposure"]["base"]["exposure_time_s"] == pytest.approx(chosen_t)
        assert len(ladder["points"]) == len(capture_suite.ladder_points(2.0, 2e-9, 1.0))
        for record in result["captures"]:
            assert record["exposure"]["ladder"]["chosen"]["exposure_time_s"] == pytest.approx(chosen_t)
            assert record["exposure"]["base_exposure_time_s"] == pytest.approx(chosen_t)
            assert record["rgb_stats"]["clipped_fraction"] <= 0.25
        assert result["exposure"]["probe"]["responded"] is True

    def test_ladder_that_never_reaches_the_band_fails_after_writing_the_report(self, tmp_path: Path, fake_kit_factory) -> None:
        fake_kit_factory(FakeScene(64, 48, radiance=0.0))
        with pytest.raises(RuntimeError, match="never reached the band"):
            run_capture(tmp_path, exposure_mode="ladder", ladder=(2.0, 2e-6, 2.0))
        report = json.loads((tmp_path / "capture_report.json").read_text(encoding="utf-8"))
        assert report["status"] == "FAILED" and "never reached the band" in report["failure"]
        assert report["exposure"]["ladders"]["front"]["reached_band"] is False
        assert len(report["exposure"]["ladders"]["front"]["points"]) > 3

    def test_saturated_fixed_exposure_fails_the_probe(self, tmp_path: Path, fake_kit_factory) -> None:
        fake_kit_factory(FakeScene(64, 48, radiance=1e6))
        with pytest.raises(RuntimeError, match="probe inconclusive"):
            run_capture(tmp_path)
        report = json.loads((tmp_path / "capture_report.json").read_text(encoding="utf-8"))
        assert report["status"] == "FAILED" and report["exposure"]["probe"]["inconclusive"] is True

    def test_missing_classes_fail_the_view(self, tmp_path: Path, fake_kit_factory) -> None:
        fake_kit_factory(FakeScene(64, 48, radiance=40.0, labelled=False))
        with pytest.raises(RuntimeError, match="carries 0 classes"):
            run_capture(tmp_path)
        report = json.loads((tmp_path / "capture_report.json").read_text(encoding="utf-8"))
        assert report["status"] == "FAILED" and report["views"] == 0

    def test_classes_requirement_can_be_disabled_but_unlabelled_fraction_still_guards(self, tmp_path: Path, fake_kit_factory) -> None:
        fake_kit_factory(FakeScene(64, 48, radiance=40.0, labelled=False))
        with pytest.raises(RuntimeError, match="unlabelled against the ceiling"):
            run_capture(tmp_path, require_semantic_classes=0)
        fake_kit_factory(FakeScene(64, 48, radiance=40.0, labelled=False))
        second = tmp_path / "second"
        second.mkdir()
        result = run_capture(second, require_semantic_classes=0, max_unlabelled_fraction=1.0)
        assert result["status"] == "MEASURED" and result["captures"][0]["semantic"]["classes_present"] == []

    def test_stage_render_settings_conflict_fails_before_rendering(self, tmp_path: Path, fake_kit_factory) -> None:
        from pxr import Usd

        fake_kit_factory(FakeScene(64, 48, radiance=40.0))
        stage_path = author_stage(tmp_path / "scene.usda")
        stage = Usd.Stage.Open(str(stage_path))
        stage.GetRootLayer().customLayerData = {"renderSettings": {"rtx:post:tonemap:op": 6}}
        stage.GetRootLayer().Save()
        with pytest.raises(RuntimeError, match="rtx:post:tonemap:op"):
            capture_suite.capture(stage_path, tmp_path / "renders", views=views_for(), width=64, height=48, total_spp=128, contract=contract_for(ExposureSettings()), annotators=capture_suite.DEFAULT_ANNOTATORS, report_path=tmp_path / "r.json", memory_probe="none")

    def test_large_instance_ids_pack_to_rgba8(self, tmp_path: Path, fake_kit_factory) -> None:
        from PIL import Image

        from programs.imagestats import decode_ids_png

        fake_kit_factory(FakeScene(64, 48, radiance=40.0, large_ids=True))
        result = run_capture(tmp_path, views=views_for(("front",)))
        entry = result["captures"][0]["buffers"]["instance_segmentation"]
        assert entry["png_encoding"] == "rgba8_le_uint32"
        png = np.asarray(Image.open(tmp_path / "renders" / entry["png"]))
        npy = np.load(tmp_path / "renders" / entry["path"])
        assert np.array_equal(decode_ids_png(png, entry["png_encoding"]), npy)

    def test_png_host_defers_and_records_the_intent(self, tmp_path: Path, fake_kit_factory) -> None:
        fake_kit_factory(FakeScene(64, 48, radiance=40.0))
        result = run_capture(tmp_path, png_writer="host", views=views_for(("front",)))
        entry = result["captures"][0]["buffers"]["rgb"]
        assert entry["png"] == "front__rgb.png" and entry["png_writer"] == "host"
        assert not (tmp_path / "renders" / "front__rgb.png").exists()

    def test_stage_exposure_mode_reads_the_attributes(self, tmp_path: Path, fake_kit_factory) -> None:
        from pxr import Sdf, Usd

        kit = fake_kit_factory(FakeScene(64, 48, radiance=40.0))
        stage_path = author_stage(tmp_path / "scene.usda")
        stage = Usd.Stage.Open(str(stage_path))
        environment = stage.GetPrimAtPath("/World/Environment")
        for name, kind, value in (("time", Sdf.ValueTypeNames.Double, 0.005), ("iso", Sdf.ValueTypeNames.Double, 200.0), ("fNumber", Sdf.ValueTypeNames.Double, 5.0), ("tonemapOp", Sdf.ValueTypeNames.Int, 1), ("responsivity", Sdf.ValueTypeNames.Double, 1.0), ("srgbToGamma", Sdf.ValueTypeNames.Bool, True)):
            environment.CreateAttribute(f"dt:exposure:{name}", kind).Set(value)
        stage.GetRootLayer().Save()
        result = capture_suite.capture(stage_path, tmp_path / "renders", views=views_for(("front",)), width=64, height=48, total_spp=128, contract=contract_for(ExposureSettings()), annotators=capture_suite.DEFAULT_ANNOTATORS, report_path=tmp_path / "r.json", memory_probe="none", exposure_mode="stage")
        assert result["exposure"]["base"]["exposure_time_s"] == pytest.approx(0.005)
        assert result["exposure"]["base"]["film_iso"] == 200.0
        assert kit.settings.get("/rtx/post/tonemap/filmIso") == 200.0

    def test_per_view_variant_switching_is_applied_and_recorded(self, tmp_path: Path, fake_kit_factory) -> None:
        from pxr import Usd

        kit = fake_kit_factory(FakeScene(64, 48, radiance=40.0))
        stage_path = author_stage(tmp_path / "scene.usda")
        stage = Usd.Stage.Open(str(stage_path))
        vset = stage.GetPrimAtPath("/World").GetVariantSets().AddVariantSet("assemblyFrame")
        for name in ("step_a", "step_b"):
            vset.AddVariant(name)
        vset.SetVariantSelection("step_a")
        stage.GetRootLayer().Save()
        views = views_for(front={"variant": {"set": "assemblyFrame", "selection": "step_a"}}, side={"variant": {"set": "assemblyFrame", "selection": "step_b"}})
        result = capture_suite.capture(stage_path, tmp_path / "renders", views=views, width=64, height=48, total_spp=128, contract=contract_for(ExposureSettings()), annotators=capture_suite.DEFAULT_ANNOTATORS, report_path=tmp_path / "r.json", memory_probe="none")
        assert result["status"] == "MEASURED" and result["views"] == 2
        front = next(c for c in result["captures"] if c["view"] == "front")
        side = next(c for c in result["captures"] if c["view"] == "side")
        assert front["variant"] == {"set": "assemblyFrame", "selection": "step_a"}
        assert side["variant"] == {"set": "assemblyFrame", "selection": "step_b"}
        # the last view's selection is the one left on the session stage
        assert kit.stage.GetPrimAtPath("/World").GetVariantSets().GetVariantSet("assemblyFrame").GetVariantSelection() == "step_b"
        # every recorded render restarts accumulation, so a switch at an unchanged pose cannot reuse mid-edit samples
        counters = [c["accumulation_reset"]["external_frame_counter"] for c in (front, side)]
        assert all(c["accumulation_reset"]["enabled"] for c in (front, side)) and counters[0] < counters[1]

    def test_unknown_variant_selection_fails_before_rendering(self, tmp_path: Path, fake_kit_factory) -> None:
        from pxr import Usd

        fake_kit_factory(FakeScene(64, 48, radiance=40.0))
        stage_path = author_stage(tmp_path / "scene.usda")
        stage = Usd.Stage.Open(str(stage_path))
        stage.GetPrimAtPath("/World").GetVariantSets().AddVariantSet("assemblyFrame").AddVariant("step_a")
        stage.GetRootLayer().Save()
        views = views_for(("front",), front={"variant": {"set": "assemblyFrame", "selection": "missing"}})
        with pytest.raises(RuntimeError, match="is absent on"):
            capture_suite.capture(stage_path, tmp_path / "renders", views=views, width=64, height=48, total_spp=128, contract=contract_for(ExposureSettings()), annotators=capture_suite.DEFAULT_ANNOTATORS, report_path=tmp_path / "r.json", memory_probe="none")

    def test_malformed_variant_specs_are_rejected(self) -> None:
        for bad in ({"set": "assemblyFrame"}, {"set": "", "selection": "a"}, {"set": "s", "selection": 1}, "s:a"):
            with pytest.raises(capture_suite.ViewsError, match="variant must be"):
                capture_suite.validate_views([{"name": "v", "position": [0, -6, 2], "look_at": [0, 0, 0], "variant": bad}])


class TestSweepFlow:
    def run_sweep(self, tmp_path: Path, **overrides) -> dict:
        reference = author_stage(tmp_path / "ref.usda")
        candidate = author_stage(tmp_path / "cand.usda", cube_offset_m=0.3)
        base = ExposureSettings()
        options = {
            "reference": "ref",
            "cameras": views_for(("front",)),
            "repeats": 2,
            "spp_ladder": [64, 128],
            "floor_anchor_factor": 4,
            "width": 64,
            "height": 48,
            "denoiser": False,
            "contract": contract_for(base, denoiser=False),
            "out_dir": tmp_path / "sweep",
            "report_path": tmp_path / "lod_sweep.json",
            "fidelity_threshold": 0.02,
            "detect_ratio": 3.0,
            "stop_rule": "all",
            "exposure_mode": "fixed",
            "base_exposure": base,
            "ladder": (2.0, 2e-9, 1.0),
            "ladder_spp": 32,
            "band": (0.05, 0.90),
            "target_median": 0.2121,
            "clipped_max": 0.25,
            "subject_min_fraction": 0.02,
            "depth_background_factor": 3.0,
            "probe_enabled": True,
            "probe_stops": 2.0,
            "settle_steps": 1,
            "png_writer": "container",
            "memory_probe": "none",
            "fail_on_saturated": True,
            "saturated_fraction": 0.99,
            "warmup_steps": 2,
        }
        options.update(overrides)
        return lod_sweep.sweep([("ref", reference), ("cand", candidate)], **options)

    def test_two_arms_render_every_frame_and_release_the_render_product(self, tmp_path: Path, fake_kit_factory) -> None:
        kit = fake_kit_factory(FakeScene(64, 48, radiance=40.0))
        result = self.run_sweep(tmp_path)
        assert result["status"] == "MEASURED" and result["schema"] == "lod_sweep_v1"
        # 2 arms x 1 camera x 2 rungs x 2 repeats, plus the single reference anchor frame at 4 x 128 spp.
        assert len(result["frames"]) == 2 * 1 * 2 * 2 + 1
        assert result["floor_anchor_spp"] == 512
        assert [s["arm"] for s in result["kit_sessions"]] == ["ref", "cand"]
        assert all(s["render_product_destroyed"] for s in result["kit_sessions"])
        assert all(p.destroyed for p in kit.render_products)
        names = {f["rgb"] for f in result["frames"]}
        assert "ref__front__spp00064__r00__rgb.npy" in names and "cand__front__spp00128__r01__rgb.npy" in names
        assert "ref__front__spp00512__r00__rgb.npy" in names
        anchor_frames = [f for f in result["frames"] if f["role"] == "anchor"]
        assert len(anchor_frames) == 1 and anchor_frames[0]["arm"] == "ref"
        for frame in result["frames"]:
            assert (tmp_path / "sweep" / frame["rgb"]).is_file() and (tmp_path / "sweep" / frame["png"]).is_file()
            assert (frame["depth"] is not None) == (frame["repeat"] == 0)
            assert frame["device_memory"]["measured"] is False
        assert result["exposure"]["probe"]["responded"] is True

    def test_ladder_on_the_reference_sets_the_exposure_for_every_arm(self, tmp_path: Path, fake_kit_factory) -> None:
        fake_kit_factory(FakeScene(64, 48, radiance=4000.0))
        result = self.run_sweep(tmp_path, exposure_mode="ladder")
        assert result["exposure"]["ladder"]["reached_band"] is True
        chosen = result["exposure"]["ladder"]["chosen"]["exposure_time_s"]
        assert result["exposure"]["base"]["exposure_time_s"] == pytest.approx(chosen)
        assert all(f["exposure_readback_matches"] for f in result["frames"])

    def test_resolve_stop_rule_trims_candidate_rungs(self, tmp_path: Path, fake_kit_factory) -> None:
        fake_kit_factory(FakeScene(64, 48, radiance=40.0))
        result = self.run_sweep(tmp_path, stop_rule="resolve", fidelity_threshold=0.5)
        assert result["resolved_rung"] == 64
        candidate_rungs = {f["spp"] for f in result["frames"] if f["arm"] == "cand"}
        assert candidate_rungs == {64}

    def test_second_stage_failure_names_the_host_fallback(self, tmp_path: Path, fake_kit_factory) -> None:
        fake_kit_factory(FakeScene(64, 48, radiance=40.0), fail_second_stage=True)
        with pytest.raises(RuntimeError, match=lod_sweep.MULTI_STAGE_MESSAGE):
            self.run_sweep(tmp_path)
        report = json.loads((tmp_path / "lod_sweep.json").read_text(encoding="utf-8"))
        assert report["status"] == "FAILED" and lod_sweep.MULTI_STAGE_MESSAGE in report["failure"]
        # The reference finished before the candidate stage failed: 2 rungs x 2 repeats plus the anchor frame.
        assert len(report["frames"]) == 1 * 2 * 2 + 1
        assert report["kit_sessions"][-1]["arm"] == "cand" and "error" in report["kit_sessions"][-1]

    def test_denoiser_must_match_the_contract(self, tmp_path: Path, fake_kit_factory) -> None:
        fake_kit_factory(FakeScene(64, 48, radiance=40.0))
        with pytest.raises(ValueError, match="disagrees with the contract"):
            self.run_sweep(tmp_path, denoiser=True)


class TestKitProbe:
    def test_probe_reports_settings_and_environment(self, tmp_path: Path, fake_kit_factory) -> None:
        fake_kit_factory(FakeScene(8, 8))
        out = tmp_path / "probe.json"
        verdict = kit_probe.probe(contract_for(ExposureSettings(exposure_time_s=0.001)), memory_probe="none", out_path=out)
        assert verdict["schema"] == kit_probe.VERDICT_SCHEMA
        assert verdict["render_settings"]["/rtx/post/tonemap/op"] == 1
        assert verdict["render_settings"]["/rtx/post/tonemap/exposureTime"] == pytest.approx(0.001)
        assert verdict["tonemap_op_name"] == "Linear (Off)"
        assert verdict["memory"]["measured"] is False
        assert verdict["replicator"]["version"] == "fake"
        capabilities = verdict["capabilities"]
        assert set(capabilities) >= {"extensions", "catalog", "asset_converter", "mdl_modules", "debug_view_settings", "omnipvd_settings", "warp", "pymeshlab"}
        assert set(capabilities["extensions"]) == set(kit_probe.PROBE_EXTENSIONS)
        assert all(entry["enabled"] for entry in capabilities["extensions"].values())
        assert json.loads(out.read_text(encoding="utf-8"))["pil"]["importable"] is True


class TestKitContractAgainstStart:
    def test_start_passes_when_the_fake_renderer_holds_the_declared_settings(self, fake_kit_factory) -> None:
        from programs import kit_app

        fake_kit_factory(FakeScene(8, 8))
        contract = contract_for(ExposureSettings(exposure_time_s=0.004), denoiser=True)
        app, report = kit_app.start(contract, tag="test")
        assert report["settings_drift"] == []
        assert report["render_settings_readback"]["/rtx/pathtracing/optixDenoiser/enabled"] is True
        assert report["launch_denoiser"] is True and len(report["launch_extra_args"]) == 16
        # The render mode travels on both carb branches at launch, because a stage open re-applies the defaults branch.
        assert "--/rtx/rendermode=PathTracing" in report["launch_extra_args"]
        assert "--/rtx-defaults/rendermode=PathTracing" in report["launch_extra_args"]
        app.close()

    def test_start_raises_on_drift(self, fake_kit_factory) -> None:
        from programs import kit_app

        fake_kit_factory(FakeScene(8, 8))
        contract = contract_for(ExposureSettings(exposure_time_s=0.004))
        contract["launch"]["extra_args"] = []
        with pytest.raises(kit_app.KitStartError, match="declared settings"):
            kit_app.start(contract, tag="test")
