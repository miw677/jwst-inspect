"""Tests for the rebuild overlays: exclusions skip export artifacts, labels are authored three ways, no source-path overs remain."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
import yaml
from pxr import Gf, Sdf, Usd, UsdGeom, UsdSemantics, UsdShade, Vt

from programs import segment_extract, subtree_assemble

FLAT_TO_FLAT = 1.32


def _hexagon(stage: Usd.Stage, path: str, centre: tuple[float, float, float], faces: int = 6) -> None:
    """A thin hexagonal plate with the published flat-to-flat span, triangulated into a fixed number of faces."""
    radius = FLAT_TO_FLAT * segment_extract.HEX_POINT_TO_FLAT / 2.0
    ring = [(centre[0] + radius * np.cos(a), centre[1] + radius * np.sin(a), centre[2]) for a in np.linspace(0, 2 * np.pi, faces, endpoint=False)]
    mesh = UsdGeom.Mesh.Define(stage, path)
    mesh.GetPointsAttr().Set(Vt.Vec3fArray([Gf.Vec3f(*centre), *(Gf.Vec3f(*p) for p in ring)]))
    mesh.GetFaceVertexCountsAttr().Set(Vt.IntArray([3] * faces))
    mesh.GetFaceVertexIndicesAttr().Set(Vt.IntArray([i for k in range(faces) for i in (0, 1 + k, 1 + (k + 1) % faces)]))
    mesh.GetPrim().CreateRelationship("material:binding").SetTargets([Sdf.Path("/root/_materials/gold")])


def _box(stage: Usd.Stage, path: str, size: float, centre: tuple[float, float, float]) -> None:
    mesh = UsdGeom.Mesh.Define(stage, path)
    half = size / 2
    corners = [(x, y, z) for x in (-half, half) for y in (-half, half) for z in (-half, half)]
    mesh.GetPointsAttr().Set(Vt.Vec3fArray([Gf.Vec3f(cx + centre[0], cy + centre[1], cz + centre[2]) for cx, cy, cz in corners]))
    mesh.GetFaceVertexCountsAttr().Set(Vt.IntArray([4] * 6))
    mesh.GetFaceVertexIndicesAttr().Set(Vt.IntArray([0, 1, 3, 2, 4, 6, 7, 5, 0, 4, 5, 1, 2, 3, 7, 6, 0, 2, 6, 4, 1, 5, 7, 3]))


@pytest.fixture
def source(tmp_path: Path) -> Path:
    path = tmp_path / "source.usda"
    stage = Usd.Stage.CreateNew(str(path))
    root = UsdGeom.Xform.Define(stage, "/root")
    stage.SetDefaultPrim(root.GetPrim())
    UsdShade.Material.Define(stage, "/root/_materials/gold")
    UsdGeom.Xform.Define(stage, "/root/jwst")
    for index in range(18):
        angle = 2 * np.pi * index / 18
        _hexagon(stage, f"/root/jwst/mirror{index:02d}", (3 * np.cos(angle), 3 * np.sin(angle), 0.0))
    _box(stage, "/root/jwst/bus", 2.0, (0.0, 0.0, -1.0))
    UsdGeom.Xform.Define(stage, "/root/Cube")
    _box(stage, "/root/Cube/Cube", 2.0, (0.0, 0.0, 0.0))
    stage.GetRootLayer().Save()
    return path


class TestSegmentExtract:
    def test_exclusions_skip_artifacts_and_labels_are_authored_three_ways(self, source: Path, tmp_path: Path) -> None:
        overlay = tmp_path / "segments.usda"
        report_path = tmp_path / "segments.json"
        code = segment_extract.main([
            "--stage", str(source), "--out", str(overlay), "--report", str(report_path), "--flat-to-flat-m", str(FLAT_TO_FLAT),
            "--expected", "18", "--exclude-source-paths", "/root/Cube",
        ])
        assert code == 0
        report = json.loads(report_path.read_text(encoding="utf-8"))
        assert report["selected"] == 18 and report["excluded_meshes"] == 1 and report["labels_api"] is True
        assert all(row["source_material"] == "/root/_materials/gold" for row in report["segments"])
        layer = Sdf.Layer.FindOrOpen(str(overlay))
        assert layer.GetPrimAtPath("/root") is None
        stage = Usd.Stage.Open(str(overlay))
        for path in ("/World/PrimaryMirror", "/World/PrimaryMirror/Segment_00", "/World/PrimaryMirror/Segment_00/Geom"):
            prim = stage.GetPrimAtPath(path)
            assert prim.GetAttribute("semantic:class").Get() == "primary_mirror_segment"
            assert list(UsdSemantics.LabelsAPI(prim, "class").GetLabelsAttr().Get()) == ["primary_mirror_segment"]
            assert prim.GetAttribute("semanticClass").Get() == "primary_mirror_segment"

    def test_measure_reports_the_excluded_count(self, source: Path) -> None:
        stage = Usd.Stage.Open(str(source))
        rows, excluded = segment_extract.measure(stage, exclude_source_paths=["/root/Cube"])
        assert excluded == 1 and len(rows) == 19
        rows, excluded = segment_extract.measure(stage)
        assert excluded == 0 and len(rows) == 20


class TestSubtreeAssemble:
    def test_spec_exclusions_apply_by_default_and_the_report_carries_materials(self, source: Path, tmp_path: Path) -> None:
        spec = tmp_path / "spec.yaml"
        spec.write_text(yaml.safe_dump({
            "exclude_source_paths": [{"path": "/root/Cube", "note": "export artifact"}],
            "components": {
                "spacecraft_bus": {"prim": "/World/Bus", "semantic_class": "spacecraft_bus", "member_prefix": "Panel", "required": 1, "max_radius_xy_m": 0.5, "min_longest_m": 1.5},
                "residual_structure": {"prim": "/World/Structure", "semantic_class": "unclassified_structure", "member_prefix": "Part", "required": 1},
            },
        }, sort_keys=False), encoding="utf-8")
        overlay = tmp_path / "subtrees.usda"
        report_path = tmp_path / "subtrees.json"
        assert subtree_assemble.main(["--stage", str(source), "--spec", str(spec), "--out", str(overlay), "--report", str(report_path)]) == 0
        report = json.loads(report_path.read_text(encoding="utf-8"))
        assert report["excluded_meshes"] == 1 and report["exclude_source_paths"] == ["/root/Cube"] and report["labels_api"] is True
        assert report["claimed"] == 19
        bus = next(c for c in report["components"] if c["component"] == "spacecraft_bus")
        assert bus["selected"] == 1 and bus["members"][0]["source_path"] == "/root/jwst/bus"
        assert "source_material" in bus["members"][0]
        stage = Usd.Stage.Open(str(overlay))
        assert Sdf.Layer.FindOrOpen(str(overlay)).GetPrimAtPath("/root") is None
        group = stage.GetPrimAtPath("/World/Bus")
        assert list(UsdSemantics.LabelsAPI(group, "class").GetLabelsAttr().Get()) == ["spacecraft_bus"]
        assert group.GetAttribute("semanticClass").Get() == "spacecraft_bus"
        geom = stage.GetPrimAtPath("/World/Bus/Panel_000/Geom")
        assert geom.HasAPI(UsdSemantics.LabelsAPI, "class")
        assert all("/root/Cube" not in m["source_path"] for c in report["components"] for m in c["members"])

    def test_an_explicit_exclusion_list_overrides_the_spec(self, source: Path, tmp_path: Path) -> None:
        spec = tmp_path / "spec.yaml"
        spec.write_text(yaml.safe_dump({
            "exclude_source_paths": [{"path": "/root/Cube", "note": "export artifact"}],
            "components": {"residual_structure": {"prim": "/World/Structure", "semantic_class": "unclassified_structure", "member_prefix": "Part", "required": 1}},
        }, sort_keys=False), encoding="utf-8")
        report_path = tmp_path / "subtrees.json"
        assert subtree_assemble.main(["--stage", str(source), "--spec", str(spec), "--out", str(tmp_path / "s.usda"), "--report", str(report_path), "--exclude-source-paths", ""]) == 0
        report = json.loads(report_path.read_text(encoding="utf-8"))
        assert report["excluded_meshes"] == 0 and report["claimed"] == 20


class TestSelectorKeys:
    """The modeller-name and network-unbound selectors claim only what they declare."""

    @staticmethod
    def _candidate(name: str, material: str) -> subtree_assemble.Measured:
        return subtree_assemble.Measured(path=f"/root/{name}", name=name, centre=np.zeros(3), span=np.ones(3), radius_xy=0.0, height_z=0.0, longest=1.0, thinness=1.0, faces=10, source_material=f"/root/_materials/{material}")

    def test_name_pattern_is_a_search(self) -> None:
        rule = {"name_pattern": "flap_?hinge"}
        assert subtree_assemble.matches(self._candidate("aft_flaphinge2_nut", "lambert1"), rule, {})
        assert not subtree_assemble.matches(self._candidate("omni_piece1", "lambert1"), rule, {})

    def test_network_unbound_skips_recovered_groups(self) -> None:
        group_of = {"gold_mat": "goldSG"}
        rule = {"network_unbound": True}
        assert subtree_assemble.matches(self._candidate("part", "lambert1"), rule, group_of)
        assert not subtree_assemble.matches(self._candidate("part", "gold_mat"), rule, group_of)

    def test_network_unbound_needs_the_network(self) -> None:
        with pytest.raises(RuntimeError, match="shading network"):
            subtree_assemble.matches(self._candidate("part", "lambert1"), {"network_unbound": True}, None)
