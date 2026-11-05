"""Tests for the container programs: conversion fidelity and regeneration, contract verdicts, validator summary, sample-count wrap, capture views."""

from __future__ import annotations

import contextlib
import csv
import json
from pathlib import Path

import numpy as np
import pytest

from programs import capture_suite, contract_rules, convert_textures, kit_app

SOURCE_IMAGES = Path("/data/shared/raw/jwst_geometry/model_a/src/sourceimages")


def make_texture(path: Path, width: int, height: int, channels: int = 3) -> Path:
    """Write a small deterministic image so conversion is testable without the raw corpus."""
    import OpenImageIO as oiio

    spec = oiio.ImageSpec(width, height, channels, "uint8")
    pixels = (np.indices((height, width)).sum(axis=0)[:, :, None] % 251).astype(np.uint8)
    pixels = np.repeat(pixels, channels, axis=2)
    out = oiio.ImageOutput.create(str(path))
    assert out is not None, f"no OpenImageIO writer for {path.suffix}"
    out.open(str(path), spec)
    out.write_image(pixels)
    out.close()
    return path


class TestConvertTextures:
    def test_conversion_preserves_resolution_and_channels(self, tmp_path: Path) -> None:
        source = make_texture(tmp_path / "probe.png", 64, 48, 3)
        destination = tmp_path / "out"
        destination.mkdir()
        row = convert_textures.convert_one(source, destination, ldr_format="png", hdr_format="exr")
        assert (row.width, row.height, row.channels) == (64, 48, 3)
        assert row.native_resolution_preserved
        assert row.channels_preserved

    def test_regeneration_is_byte_identical(self, tmp_path: Path) -> None:
        source = make_texture(tmp_path / "probe.png", 32, 32, 3)
        first = tmp_path / "a"
        second = tmp_path / "b"
        first.mkdir()
        second.mkdir()
        one = convert_textures.convert_one(source, first, ldr_format="png", hdr_format="exr")
        two = convert_textures.convert_one(source, second, ldr_format="png", hdr_format="exr")
        assert one.dst_sha256 == two.dst_sha256

    def test_discovery_is_parameterized_and_ordered(self, tmp_path: Path) -> None:
        for name in ("b.iff", "a.iff", "c.hdr"):
            (tmp_path / name).touch()
        found = convert_textures.discover(tmp_path, ["*.iff"], 0)
        assert [p.name for p in found] == ["a.iff", "b.iff"]
        assert len(convert_textures.discover(tmp_path, ["*.iff", "*.hdr"], 2)) == 2

    def test_empty_selection_fails_loudly(self, tmp_path: Path) -> None:
        with pytest.raises(RuntimeError, match="no textures matched"):
            convert_textures.main(["--src-dir", str(tmp_path), "--dst-dir", str(tmp_path / "o")])

    @pytest.mark.skipif(not SOURCE_IMAGES.is_dir(), reason="raw model A corpus absent on this host")
    def test_the_real_corpus_converts_at_native_resolution(self, tmp_path: Path) -> None:
        assert convert_textures.main(["--src-dir", str(SOURCE_IMAGES), "--dst-dir", str(tmp_path)]) == 0
        rows = list(csv.DictReader((tmp_path / "conversion_manifest.csv").open(encoding="utf-8")))
        assert rows, "the manifest recorded no conversions"
        assert all(row["native_resolution_preserved"] == "True" for row in rows)


class TestContractRules:
    def build_stage(self, tmp_path: Path, *, segments: int, up_axis: str = "Z", label: bool = True) -> Path:
        from pxr import Sdf, Usd, UsdGeom

        path = tmp_path / "probe.usda"
        stage = Usd.Stage.CreateNew(str(path))
        UsdGeom.SetStageUpAxis(stage, up_axis)
        UsdGeom.SetStageMetersPerUnit(stage, 1.0)
        root = UsdGeom.Xform.Define(stage, "/World")
        stage.SetDefaultPrim(root.GetPrim())
        for index in range(segments):
            mesh = UsdGeom.Mesh.Define(stage, f"/World/PrimaryMirror/Segment_{index:02d}")
            if label:
                mesh.GetPrim().CreateAttribute("semantic:class", Sdf.ValueTypeNames.String).Set("primary_mirror_segment")
        UsdGeom.Xform.Define(stage, "/World/Zones/ApproachCorridor")
        stage.GetRootLayer().Save()
        return path

    def contract(self, tmp_path: Path, *, count: int = 18) -> Path:
        path = tmp_path / "contract.yaml"
        path.write_text(
            "stage:\n"
            "  up_axis: Z\n"
            "  meters_per_unit: 1.0\n"
            "  default_prim: World\n"
            "components:\n"
            f"  - name: primary_mirror_segments\n    pattern: '/World/PrimaryMirror/Segment_'\n    count: {count}\n    compare: exactly\n    type: Mesh\n"
            "labels:\n"
            "  attribute: 'semantic:class'\n"
            "  applies_to_types: [Mesh]\n"
            "  min_coverage: 1.0\n"
            "zones:\n"
            "  - name: approach_corridor\n    path: /World/Zones/ApproachCorridor\n"
            "references:\n"
            "  max_unresolved: 0\n",
            encoding="utf-8",
        )
        return path

    def test_a_conforming_stage_is_green(self, tmp_path: Path) -> None:
        stage = self.build_stage(tmp_path, segments=18)
        report = contract_rules.validate(stage, self.contract(tmp_path))
        assert report.green, [v.__dict__ for v in report.failed]

    def test_the_validator_discriminates_rather_than_rubber_stamps(self, tmp_path: Path) -> None:
        stage = self.build_stage(tmp_path, segments=17)
        report = contract_rules.validate(stage, self.contract(tmp_path))
        assert not report.green
        failures = {v.field for v in report.failed}
        assert "component.primary_mirror_segments" in failures

    def test_wrong_up_axis_fails_its_own_field(self, tmp_path: Path) -> None:
        stage = self.build_stage(tmp_path, segments=18, up_axis="Y")
        report = contract_rules.validate(stage, self.contract(tmp_path))
        assert "stage.up_axis" in {v.field for v in report.failed}

    def test_unlabelled_prims_fail_coverage(self, tmp_path: Path) -> None:
        stage = self.build_stage(tmp_path, segments=18, label=False)
        report = contract_rules.validate(stage, self.contract(tmp_path))
        assert "labels.coverage" in {v.field for v in report.failed}

    def test_every_declared_field_produces_a_verdict(self, tmp_path: Path) -> None:
        stage = self.build_stage(tmp_path, segments=18)
        report = contract_rules.validate(stage, self.contract(tmp_path))
        fields = {v.field for v in report.verdicts}
        for expected in ("stage.opens", "stage.up_axis", "stage.meters_per_unit", "stage.default_prim", "labels.coverage", "references.unresolved"):
            assert expected in fields

    def test_cli_writes_the_report_and_exits_nonzero_on_failure(self, tmp_path: Path) -> None:
        stage = self.build_stage(tmp_path, segments=1)
        out = tmp_path / "verdict.json"
        code = contract_rules.main(["--stage", str(stage), "--contract", str(self.contract(tmp_path)), "--out", str(out)])
        assert code == 1
        payload = json.loads(out.read_text(encoding="utf-8"))
        assert payload["green"] is False
        assert payload["failures"] >= 1


class TestKitSampleWrap:
    def test_iterations_never_cross_the_eight_bit_wrap(self) -> None:
        assert kit_app.SPP_PER_ITERATION < kit_app.SPP_WRAP
        for total in (128, 256, 512, 768, 1024):
            iterations = kit_app.render_iterations_for(total)
            assert iterations * kit_app.SPP_PER_ITERATION >= total
            assert kit_app.SPP_PER_ITERATION < kit_app.SPP_WRAP

    def test_a_nonpositive_total_is_refused(self) -> None:
        with pytest.raises(ValueError, match="must be positive"):
            kit_app.render_iterations_for(0)


class TestKitWarmup:
    def test_cold_buffer_is_polled_until_it_exists(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setenv("DT_KIT_WARMUP_MAX_STEPS", "4")
        monkeypatch.setattr(kit_app.nvtxranges, "annotate", lambda _: contextlib.nullcontext())
        frames = [np.asarray([]), np.zeros((2, 2, 4), dtype=np.uint8)]
        result = kit_app.warm_up(lambda: None, lambda: frames.pop(0), minimum_steps=2, tag="TEST")
        assert result["steps"] == 3
        assert result["frame_shape"] == [2, 2, 4]

    def test_cold_buffer_fails_after_the_configured_step_ceiling(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setenv("DT_KIT_WARMUP_MAX_STEPS", "3")
        monkeypatch.setattr(kit_app.nvtxranges, "annotate", lambda _: contextlib.nullcontext())
        with pytest.raises(RuntimeError, match="3/3 warm-up steps"):
            kit_app.warm_up(lambda: None, lambda: np.asarray([]), minimum_steps=2, tag="TEST")


class TestAssetValidator:
    def test_summary_groups_by_severity_and_rule(self) -> None:
        from programs import asset_validate

        class Rule:
            __name__ = "WeldChecker"

        class Severity:
            name = "WARNING"

        class Issue:
            severity = Severity()
            rule = Rule()

        summary = asset_validate.summarise([Issue(), Issue()])
        assert summary["total"] == 2
        assert summary["by_severity"]["WARNING"] == 2
        assert summary["by_rule"]["WeldChecker"] == 2


class TestScoreAllowlist:
    def _records(self) -> list[dict[str, str]]:
        return [
            {"rule": "WeldChecker", "severity": "WARNING", "path": "/World/Seam", "message": "has 3 weldable points"},
            {"rule": "WeldChecker", "severity": "WARNING", "path": "/World/Other", "message": "has 1 weldable point"},
            {"rule": "MaterialPathChecker", "severity": "FAILURE", "path": "", "message": "cannot resolve OmniPBR.mdl"},
            {"rule": "ZeroAreaFaceChecker", "severity": "WARNING", "path": "/World/Seam", "message": "has 2 zero-area faces"},
        ]

    def _allowlist(self) -> dict:
        return {"rules": {
            "WeldChecker": {"severity": "WARNING", "mesh_set": "seam_meshes", "reason": "kept seams"},
            "MaterialPathChecker": {"severity": "FAILURE", "message_patterns": ["OmniPBR.mdl"], "reason": "host lane has no MDL"},
        }}

    def test_findings_match_only_on_rule_severity_and_scope(self) -> None:
        from programs import asset_validate

        score = asset_validate.score_allowlist(self._records(), self._allowlist(), {"seam_meshes": {"/World/Seam"}})
        assert score["allowed"] == 2
        assert score["allowed_by_rule"] == {"MaterialPathChecker": 1, "WeldChecker": 1}
        assert score["unexplained"] == 2
        assert {r["rule"] for r in score["unexplained_records"]} == {"WeldChecker", "ZeroAreaFaceChecker"}

    def test_unexplained_errors_count_failures_outside_the_list(self) -> None:
        from programs import asset_validate

        records = [{"rule": "MissingReferenceChecker", "severity": "FAILURE", "path": "", "message": "cannot resolve custom.mdl"}]
        score = asset_validate.score_allowlist(records, self._allowlist(), {"seam_meshes": set()})
        assert score["unexplained_errors"] == 1

    def test_a_message_pattern_mismatch_is_unexplained(self) -> None:
        from programs import asset_validate

        records = [{"rule": "MaterialPathChecker", "severity": "FAILURE", "path": "", "message": "cannot resolve Bespoke.mdl"}]
        score = asset_validate.score_allowlist(records, self._allowlist(), {"seam_meshes": set()})
        assert score["allowed"] == 0 and score["unexplained"] == 1

    def test_an_allowlist_naming_a_missing_mesh_set_is_refused(self) -> None:
        from programs import asset_validate

        with pytest.raises(KeyError, match="mesh_set"):
            asset_validate.score_allowlist([], self._allowlist(), {})


class TestCaptureViews:
    def test_the_views_file_is_validated_before_kit_starts(self, tmp_path: Path) -> None:
        views = tmp_path / "views.json"
        views.write_text(json.dumps([{"name": "a", "position": [0, 0, 1], "look_at": [0, 0, 0], "bogus": 1}]), encoding="utf-8")
        argv = ["--stage", str(tmp_path / "s.usda"), "--out-dir", str(tmp_path / "o"), "--views", str(views), "--width", "8", "--height", "8", "--total-spp", "8", "--report", str(tmp_path / "r.json")]
        with pytest.raises(capture_suite.ViewsError, match="unknown keys"):
            capture_suite.main(argv)

    def test_unknown_annotators_are_refused_before_kit_starts(self, tmp_path: Path) -> None:
        views = tmp_path / "views.json"
        views.write_text(json.dumps([{"name": "a", "position": [0, 0, 1], "look_at": [0, 0, 0]}]), encoding="utf-8")
        argv = ["--stage", str(tmp_path / "s.usda"), "--out-dir", str(tmp_path / "o"), "--views", str(views), "--width", "8", "--height", "8", "--total-spp", "8", "--report", str(tmp_path / "r.json"), "--annotators", "rgb,pointcloud"]
        with pytest.raises(ValueError, match="not selectable"):
            capture_suite.main(argv)

    def test_the_default_annotator_set_is_the_published_interface(self) -> None:
        assert capture_suite.DEFAULT_ANNOTATORS == ("rgb", "distance_to_camera", "normals", "semantic_segmentation", "instance_segmentation")
        assert set(capture_suite.SELECTABLE_ANNOTATORS) >= {"instance_id_segmentation", "bounding_box_2d_tight", "HdrColor"}
