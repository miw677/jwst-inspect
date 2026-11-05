"""Tests for topology_repair: zero-area removal, constrained welding, normal repair, primvar indexing and the overlay it authors."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
from pxr import Gf, Sdf, Usd, UsdGeom, Vt

from programs import topology_repair


def _mesh(stage: Usd.Stage, path: str, points: list[tuple[float, float, float]], counts: list[int], indices: list[int]) -> UsdGeom.Mesh:
    """A mesh from explicit topology, the smallest authoring the repair reads."""
    mesh = UsdGeom.Mesh.Define(stage, path)
    mesh.GetPointsAttr().Set(Vt.Vec3fArray([Gf.Vec3f(*p) for p in points]))
    mesh.GetFaceVertexCountsAttr().Set(Vt.IntArray(counts))
    mesh.GetFaceVertexIndicesAttr().Set(Vt.IntArray(indices))
    return mesh


def _stage(path: Path) -> Usd.Stage:
    stage = Usd.Stage.CreateNew(str(path))
    world = UsdGeom.Xform.Define(stage, "/World")
    stage.SetDefaultPrim(world.GetPrim())
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    return stage


def _run(tmp_path: Path, stage: Usd.Stage) -> tuple[int, dict, Path]:
    stage.GetRootLayer().Save()
    overlay = tmp_path / "repairs.usdc"
    report_path = tmp_path / "repair.json"
    code = topology_repair.main(["--stage", stage.GetRootLayer().realPath, "--out", str(overlay), "--report", str(report_path)])
    return code, json.loads(report_path.read_text(encoding="utf-8")), overlay


def _composed(stage_path: Path, overlay: Path, out: Path) -> Usd.Stage:
    root = Usd.Stage.CreateNew(str(out))
    root.GetRootLayer().subLayerPaths = [str(overlay), str(stage_path)]
    return root


class TestManifoldViolationVertices:
    def test_a_clean_quad_strip_has_no_violations(self) -> None:
        counts = np.array([4, 4])
        indices = np.array([0, 1, 4, 3, 1, 2, 5, 4])
        assert topology_repair.manifold_violation_vertices(6, counts, indices).size == 0

    def test_three_faces_on_one_edge_flag_both_edge_vertices(self) -> None:
        counts = np.array([3, 3, 3])
        indices = np.array([0, 1, 2, 1, 0, 3, 0, 1, 4])
        flagged = topology_repair.manifold_violation_vertices(5, counts, indices)
        assert {0, 1}.issubset(set(flagged.tolist()))

    def test_two_faces_with_the_same_winding_on_a_shared_edge_are_flagged(self) -> None:
        counts = np.array([3, 3])
        indices = np.array([0, 1, 2, 0, 1, 3])
        flagged = topology_repair.manifold_violation_vertices(4, counts, indices)
        assert {0, 1}.issubset(set(flagged.tolist()))

    def test_a_bowtie_vertex_joining_two_fans_is_flagged(self) -> None:
        counts = np.array([3, 3])
        indices = np.array([0, 1, 2, 0, 3, 4])
        flagged = topology_repair.manifold_violation_vertices(5, counts, indices)
        assert flagged.tolist() == [0]


class TestZeroAreaFaces:
    def test_degenerate_faces_are_removed_and_face_attributes_follow(self, tmp_path: Path) -> None:
        stage = _stage(tmp_path / "scene.usda")
        points = [(0, 0, 0), (1, 0, 0), (1, 1, 0), (0, 1, 0), (2, 0, 0)]
        mesh = _mesh(stage, "/World/M", points, [4, 3], [0, 1, 2, 3, 1, 4, 1])
        api = UsdGeom.PrimvarsAPI(mesh.GetPrim())
        api.CreatePrimvar("kind", Sdf.ValueTypeNames.FloatArray, UsdGeom.Tokens.uniform).Set(Vt.FloatArray([10.0, 20.0]))
        code, report, overlay = _run(tmp_path, stage)

        assert code == 0
        assert report["before"]["faces_removed"] == 1
        assert report["post"]["zero_area_faces"] == 0
        composed = _composed(tmp_path / "scene.usda", overlay, tmp_path / "composed.usda")
        repaired = UsdGeom.Mesh(composed.GetPrimAtPath("/World/M"))
        assert list(repaired.GetFaceVertexCountsAttr().Get()) == [4]
        assert list(UsdGeom.PrimvarsAPI(repaired.GetPrim()).GetPrimvar("kind").Get()) == [10.0]

    def test_subset_membership_is_remapped_after_removal(self, tmp_path: Path) -> None:
        stage = _stage(tmp_path / "scene.usda")
        points = [(0, 0, 0), (1, 0, 0), (1, 1, 0), (0, 1, 0), (2, 0, 0), (2, 1, 0)]
        mesh = _mesh(stage, "/World/M", points, [3, 4, 4], [0, 0, 0, 0, 1, 2, 3, 1, 4, 5, 2])
        subset = UsdGeom.Subset.CreateGeomSubset(mesh, "part", UsdGeom.Tokens.face, Vt.IntArray([0, 2]))
        code, report, overlay = _run(tmp_path, stage)

        assert code == 0 and report["before"]["faces_removed"] == 1
        composed = _composed(tmp_path / "scene.usda", overlay, tmp_path / "composed.usda")
        members = list(UsdGeom.Subset(composed.GetPrimAtPath("/World/M/part")).GetIndicesAttr().Get())
        assert members == [1]


class TestWelding:
    def test_identical_duplicate_points_are_welded(self, tmp_path: Path) -> None:
        stage = _stage(tmp_path / "scene.usda")
        points = [(0, 0, 0), (1, 0, 0), (1, 1, 0), (0, 1, 0), (1, 0, 0), (1, 1, 0), (2, 0, 0), (2, 1, 0)]
        _mesh(stage, "/World/M", points, [4, 4], [0, 1, 2, 3, 4, 6, 7, 5])
        code, report, overlay = _run(tmp_path, stage)

        assert code == 0
        assert report["before"]["points_welded"] == 2
        assert report["before"]["seams_kept"] == 0
        composed = _composed(tmp_path / "scene.usda", overlay, tmp_path / "composed.usda")
        assert len(composed.GetPrimAtPath("/World/M").GetAttribute("points").Get()) == 6

    def test_a_weld_that_would_overshare_an_edge_is_kept_as_a_seam(self, tmp_path: Path) -> None:
        stage = _stage(tmp_path / "scene.usda")
        points = [(0, 0, 0), (1, 0, 0), (0, 1, 0), (0, 0, 1), (0, 0, 0), (1, 0, 0), (0, -1, 0)]
        _mesh(stage, "/World/M", points, [3, 3, 3], [0, 1, 2, 1, 0, 3, 4, 5, 6])
        code, report, overlay = _run(tmp_path, stage)

        assert code == 0
        assert report["before"]["seams_kept"] >= 1
        assert report["post"]["manifold_vertices"] == report["manifold_inherent_vertices"]
        assert any(m["path"] == "/World/M" for m in report["seam_meshes"])
        composed = _composed(tmp_path / "scene.usda", overlay, tmp_path / "composed.usda")
        assert len(composed.GetPrimAtPath("/World/M").GetAttribute("points").Get()) == 7

    def test_duplicate_positions_with_different_vertex_primvars_are_not_weldable(self, tmp_path: Path) -> None:
        stage = _stage(tmp_path / "scene.usda")
        points = [(0, 0, 0), (1, 0, 0), (1, 1, 0), (0, 1, 0), (1, 0, 0), (1, 1, 0), (2, 0, 0), (2, 1, 0)]
        mesh = _mesh(stage, "/World/M", points, [4, 4], [0, 1, 2, 3, 4, 6, 7, 5])
        api = UsdGeom.PrimvarsAPI(mesh.GetPrim())
        api.CreatePrimvar("temp", Sdf.ValueTypeNames.FloatArray, UsdGeom.Tokens.vertex).Set(Vt.FloatArray([0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0]))
        code, report, _ = _run(tmp_path, stage)

        assert code == 0
        assert report["before"]["points_welded"] == 0


class TestNormals:
    def test_non_unit_normals_are_renormalised_and_zero_normals_recomputed(self, tmp_path: Path) -> None:
        stage = _stage(tmp_path / "scene.usda")
        mesh = _mesh(stage, "/World/M", [(0, 0, 0), (1, 0, 0), (1, 1, 0), (0, 1, 0)], [4], [0, 1, 2, 3])
        mesh.GetNormalsAttr().Set(Vt.Vec3fArray([Gf.Vec3f(0, 0, 2), Gf.Vec3f(0, 0, 0), Gf.Vec3f(0, 0, 2), Gf.Vec3f(0, 0, 2)]))
        mesh.SetNormalsInterpolation(UsdGeom.Tokens.faceVarying)
        code, report, overlay = _run(tmp_path, stage)

        assert code == 0
        assert report["before"]["normals_renormalised"] + report["before"]["normals_recomputed"] == 4
        assert report["post"]["invalid_normals"] == 0
        composed = _composed(tmp_path / "scene.usda", overlay, tmp_path / "composed.usda")
        repaired = np.asarray(composed.GetPrimAtPath("/World/M").GetAttribute("normals").Get())
        assert np.allclose(np.linalg.norm(repaired, axis=1), 1.0, atol=topology_repair.VALIDATOR_NORMAL_TOLERANCE)


class TestPrimvars:
    def test_repeated_values_are_deduplicated_and_indexed(self, tmp_path: Path) -> None:
        stage = _stage(tmp_path / "scene.usda")
        mesh = _mesh(stage, "/World/M", [(0, 0, 0), (1, 0, 0), (1, 1, 0), (0, 1, 0)], [4], [0, 1, 2, 3])
        api = UsdGeom.PrimvarsAPI(mesh.GetPrim())
        api.CreatePrimvar("st", Sdf.ValueTypeNames.TexCoord2fArray, UsdGeom.Tokens.faceVarying).Set(Vt.Vec2fArray([Gf.Vec2f(0, 0), Gf.Vec2f(1, 0), Gf.Vec2f(0, 0), Gf.Vec2f(1, 0)]))
        code, report, overlay = _run(tmp_path, stage)

        assert code == 0
        assert report["before"]["primvars_indexed"] == 1
        assert report["post"]["unindexed_primvars"] == 0
        composed = _composed(tmp_path / "scene.usda", overlay, tmp_path / "composed.usda")
        primvar = UsdGeom.PrimvarsAPI(composed.GetPrimAtPath("/World/M")).GetPrimvar("st")
        assert len(primvar.Get()) == 2
        assert list(primvar.GetIndices()) == [0, 1, 0, 1]

    def test_values_unreferenced_after_a_face_removal_are_compacted(self, tmp_path: Path) -> None:
        stage = _stage(tmp_path / "scene.usda")
        points = [(0, 0, 0), (1, 0, 0), (1, 1, 0), (0, 1, 0)]
        mesh = _mesh(stage, "/World/M", points, [4, 3], [0, 1, 2, 3, 0, 0, 0])
        api = UsdGeom.PrimvarsAPI(mesh.GetPrim())
        primvar = api.CreatePrimvar("st", Sdf.ValueTypeNames.TexCoord2fArray, UsdGeom.Tokens.faceVarying)
        primvar.Set(Vt.Vec2fArray([Gf.Vec2f(0, 0), Gf.Vec2f(1, 0), Gf.Vec2f(1, 1), Gf.Vec2f(0, 1), Gf.Vec2f(0.5, 0.5)]))
        primvar.SetIndices(Vt.IntArray([0, 1, 2, 3, 4, 4, 4]))
        code, report, overlay = _run(tmp_path, stage)

        assert code == 0
        assert report["post"]["unreferenced_values"] == 0
        composed = _composed(tmp_path / "scene.usda", overlay, tmp_path / "composed.usda")
        repaired = UsdGeom.PrimvarsAPI(composed.GetPrimAtPath("/World/M")).GetPrimvar("st")
        assert len(repaired.Get()) == 4
        assert list(repaired.GetIndices()) == [0, 1, 2, 3]


class TestReportShape:
    def test_a_clean_stage_authors_nothing_and_exits_zero(self, tmp_path: Path) -> None:
        stage = _stage(tmp_path / "scene.usda")
        _mesh(stage, "/World/M", [(0, 0, 0), (1, 0, 0), (1, 1, 0), (0, 1, 0)], [4], [0, 1, 2, 3])
        code, report, _ = _run(tmp_path, stage)
        assert code == 0
        assert report["meshes_repaired"] == 0
        assert report["repaired_meshes"] == []
        assert report["schema"] == topology_repair.SCHEMA

    def test_defect_regions_carry_world_space_centres(self, tmp_path: Path) -> None:
        stage = _stage(tmp_path / "scene.usda")
        moved = UsdGeom.Xform.Define(stage, "/World/Moved")
        moved.AddTranslateOp().Set(Gf.Vec3d(100, 0, 0))
        points = [(0, 0, 0), (1, 0, 0), (1, 1, 0), (0, 1, 0), (2, 0, 0)]
        _mesh(stage, "/World/Moved/M", points, [4, 3], [0, 1, 2, 3, 1, 4, 1])
        code, report, _ = _run(tmp_path, stage)
        assert code == 0
        assert len(report["defect_regions"]) == 1
        assert report["defect_regions"][0]["centre_m"][0] > 99.0
