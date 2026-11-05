"""Tests for assembly_steps: class grouping, step ordering and cumulative deactivation overlays."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from pxr import Gf, Usd, UsdGeom, Vt

from programs import assembly_steps, semantics


def _mesh(stage: Usd.Stage, path: str, label: str | None) -> UsdGeom.Mesh:
    mesh = UsdGeom.Mesh.Define(stage, path)
    mesh.GetPointsAttr().Set(Vt.Vec3fArray([Gf.Vec3f(0, 0, 0), Gf.Vec3f(1, 0, 0), Gf.Vec3f(0, 1, 0)]))
    mesh.GetFaceVertexCountsAttr().Set(Vt.IntArray([3]))
    mesh.GetFaceVertexIndicesAttr().Set(Vt.IntArray([0, 1, 2]))
    if label:
        semantics.author_labels(mesh.GetPrim(), label)
    return mesh


def _labelled_scene(path: Path) -> Path:
    stage = Usd.Stage.CreateNew(str(path))
    world = UsdGeom.Xform.Define(stage, "/World")
    stage.SetDefaultPrim(world.GetPrim())
    _mesh(stage, "/World/MirrorA", "mirror")
    _mesh(stage, "/World/MirrorB", "mirror")
    _mesh(stage, "/World/Shield", "shield")
    _mesh(stage, "/World/Bus", "bus")
    stage.GetRootLayer().Save()
    return path


class TestClassPaths:
    def test_meshes_group_by_label_and_an_unlabelled_mesh_is_an_error(self, tmp_path: Path) -> None:
        grouped = assembly_steps.class_paths(_labelled_scene(tmp_path / "scene.usda"), label_attribute=semantics.LABEL_ATTRIBUTE, label_instance=semantics.LABEL_INSTANCE)
        assert {name: len(paths) for name, paths in grouped.items()} == {"mirror": 2, "shield": 1, "bus": 1}
        bad = tmp_path / "bad.usda"
        stage = Usd.Stage.CreateNew(str(bad))
        stage.SetDefaultPrim(UsdGeom.Xform.Define(stage, "/World").GetPrim())
        _mesh(stage, "/World/Nameless", None)
        stage.GetRootLayer().Save()
        with pytest.raises(ValueError, match="no semantic class"):
            assembly_steps.class_paths(bad, label_attribute=semantics.LABEL_ATTRIBUTE, label_instance=semantics.LABEL_INSTANCE)


class TestStepOrder:
    def test_requested_first_then_remaining_sorted_and_absent_names_refused(self) -> None:
        grouped = {"bus": ["b"], "mirror": ["m"], "shield": ["s"], "antenna": ["a"]}
        assert assembly_steps.step_order(grouped, ["mirror", "shield"]) == ["mirror", "shield", "antenna", "bus"]
        with pytest.raises(ValueError, match="absent from the scene"):
            assembly_steps.step_order(grouped, ["mirror", "boom"])


class TestMain:
    def test_overlays_deactivate_later_classes_cumulatively(self, tmp_path: Path) -> None:
        scene = _labelled_scene(tmp_path / "scene.usda")
        report = tmp_path / "report.json"
        code = assembly_steps.main(["--scene", str(scene), "--order", "mirror,shield", "--out-dir", str(tmp_path / "overlays"), "--report", str(report)])
        assert code == 0
        payload = json.loads(report.read_text(encoding="utf-8"))
        assert payload["order"] == ["mirror", "shield", "bus"]
        assert [row["meshes_enabled"] for row in payload["steps"]] == [2, 3, 4]

        composed = Usd.Stage.CreateInMemory()
        composed.GetRootLayer().subLayerPaths = [str(tmp_path / "overlays" / payload["steps"][0]["overlay"]), str(scene)]
        active = [p.GetPath().pathString for p in composed.Traverse() if p.IsA(UsdGeom.Mesh)]
        assert sorted(active) == ["/World/MirrorA", "/World/MirrorB"]

        final = Usd.Stage.CreateInMemory()
        final.GetRootLayer().subLayerPaths = [str(tmp_path / "overlays" / payload["steps"][-1]["overlay"]), str(scene)]
        assert sum(1 for p in final.Traverse() if p.IsA(UsdGeom.Mesh)) == 4
