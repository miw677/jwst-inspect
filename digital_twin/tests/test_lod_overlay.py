"""Tests for lod_decimate in overlay mode: quadric-collapsed overs over a composed scene, primvars remapped, protected meshes proven untouched."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
from pxr import Gf, Sdf, Usd, UsdGeom, UsdShade, Vt

from programs import lod_decimate


def _grid_arrays(n: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Point, count and index arrays of a flat n x n quad grid."""
    xs, ys = np.meshgrid(np.arange(n + 1, dtype=float), np.arange(n + 1, dtype=float))
    points = np.stack([xs.ravel(), ys.ravel(), np.zeros((n + 1) * (n + 1))], axis=1)
    counts, indices = [], []
    for row in range(n):
        for col in range(n):
            base = row * (n + 1) + col
            counts.append(4)
            indices.extend([base, base + 1, base + n + 2, base + n + 1])
    return points, np.array(counts, dtype=np.int64), np.array(indices, dtype=np.int64)


def _grid_mesh(stage: Usd.Stage, path: str, n: int, *, indexed_st: bool, normals_interp: str = "faceVarying") -> UsdGeom.Mesh:
    """A flat n x n quad grid with a faceVarying st primvar, uniform and vertex primvars and normals."""
    mesh = UsdGeom.Mesh.Define(stage, path)
    points, counts, indices = _grid_arrays(n)
    mesh.GetPointsAttr().Set(Vt.Vec3fArray.FromNumpy(points.astype(np.float32)))
    mesh.GetFaceVertexCountsAttr().Set(Vt.IntArray.FromNumpy(counts.astype(np.int32)))
    mesh.GetFaceVertexIndicesAttr().Set(Vt.IntArray.FromNumpy(indices.astype(np.int32)))
    face_vertices = int(counts.sum())
    api = UsdGeom.PrimvarsAPI(mesh.GetPrim())
    st = api.CreatePrimvar("st", Sdf.ValueTypeNames.TexCoord2fArray, UsdGeom.Tokens.faceVarying)
    if indexed_st:
        st.Set(Vt.Vec2fArray([Gf.Vec2f(0, 0), Gf.Vec2f(1, 0), Gf.Vec2f(1, 1), Gf.Vec2f(0, 1)]))
        st.SetIndices(Vt.IntArray([0, 1, 2, 3] * len(counts)))
    else:
        st.Set(Vt.Vec2fArray([Gf.Vec2f(i % 7, i % 5) for i in range(face_vertices)]))
    api.CreatePrimvar("faceId", Sdf.ValueTypeNames.IntArray, UsdGeom.Tokens.uniform).Set(Vt.IntArray(list(range(len(counts)))))
    api.CreatePrimvar("pointId", Sdf.ValueTypeNames.IntArray, UsdGeom.Tokens.vertex).Set(Vt.IntArray(list(range(len(points)))))
    api.CreatePrimvar("displayColor", Sdf.ValueTypeNames.Color3fArray, UsdGeom.Tokens.constant).Set(Vt.Vec3fArray([Gf.Vec3f(1, 0, 0)]))
    mesh.GetNormalsAttr().Set(Vt.Vec3fArray([Gf.Vec3f(0, 0, 1)] * (face_vertices if normals_interp == "faceVarying" else len(points))))
    mesh.SetNormalsInterpolation(normals_interp)
    return mesh


@pytest.fixture
def scene(tmp_path: Path) -> Path:
    source = tmp_path / "source.usda"
    stage = Usd.Stage.CreateNew(str(source))
    root = UsdGeom.Xform.Define(stage, "/root")
    stage.SetDefaultPrim(root.GetPrim())
    material = UsdShade.Material.Define(stage, "/root/_materials/M")
    UsdGeom.Xform.Define(stage, "/root/grp")
    _grid_mesh(stage, "/root/grp/fine", 12, indexed_st=True)
    _grid_mesh(stage, "/root/grp/coarse", 12, indexed_st=False, normals_interp="vertex")
    _grid_mesh(stage, "/root/mirror", 12, indexed_st=True)
    for path in ("/root/grp/fine", "/root/grp/coarse", "/root/mirror"):
        UsdShade.MaterialBindingAPI.Apply(stage.GetPrimAtPath(path)).Bind(material)
    stage.GetRootLayer().Save()

    overlay = tmp_path / "segments.usda"
    out = Usd.Stage.CreateNew(str(overlay))
    UsdGeom.Xform.Define(out, "/World")
    UsdGeom.Xform.Define(out, "/World/PrimaryMirror/Segment_00")
    geom = out.DefinePrim("/World/PrimaryMirror/Segment_00/Geom")
    geom.GetReferences().AddReference(str(source), Sdf.Path("/root/mirror"))
    out.OverridePrim("/World/Target/mirror").SetActive(False)
    out.GetRootLayer().Save()

    composed = tmp_path / "scene.usda"
    scene_stage = Usd.Stage.CreateNew(str(composed))
    scene_stage.GetRootLayer().subLayerPaths = [str(overlay)]
    world = UsdGeom.Xform.Define(scene_stage, "/World")
    scene_stage.SetDefaultPrim(world.GetPrim())
    scene_stage.DefinePrim("/World/Target", "Xform").GetReferences().AddReference(str(source))
    UsdGeom.SetStageUpAxis(scene_stage, "Z")
    UsdGeom.SetStageMetersPerUnit(scene_stage, 1.0)
    scene_stage.GetRootLayer().Save()
    return composed


class TestQuadricDecimate:
    def test_triangulate_fans_polygons_and_maps_triangles_to_faces(self) -> None:
        counts = np.array([4, 3, 5], dtype=np.int64)
        indices = np.array([0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11], dtype=np.int64)
        triangles, tri_face = lod_decimate.triangulate(counts, indices)
        assert triangles.tolist() == [[0, 1, 2], [0, 2, 3], [4, 5, 6], [7, 8, 9], [7, 9, 10], [7, 10, 11]]
        assert tri_face.tolist() == [0, 0, 1, 2, 2, 2]
        with pytest.raises(ValueError, match="fewer than 3"):
            lod_decimate.triangulate(np.array([2]), np.array([0, 1]))

    def test_collapse_hits_the_target_and_carries_the_maps(self) -> None:
        points, counts, indices = _grid_arrays(12)
        result = lod_decimate.quadric_decimate(points, counts, indices, 0.25, min_faces=8)
        assert result is not None
        assert (result.counts == 3).all()
        assert 8 <= len(result.counts) < 2 * 144
        assert result.st is None
        assert len(result.vertex_normals) == len(result.points)
        assert np.allclose(np.linalg.norm(result.vertex_normals, axis=1), 1.0)
        assert result.nearest_vertex.shape == (len(result.points),) and result.nearest_vertex.max() < len(points)
        assert result.nearest_face.shape == (len(result.counts),) and result.nearest_face.max() < len(counts)

    def test_wedge_texcoords_survive_the_texture_aware_collapse(self) -> None:
        points, counts, indices = _grid_arrays(12)
        st = np.column_stack([np.arange(counts.sum()) % 7, np.arange(counts.sum()) % 5]).astype(float)
        result = lod_decimate.quadric_decimate(points, counts, indices, 0.25, st=st, min_faces=8)
        assert result is not None
        assert result.st is not None and len(result.st) == 3 * len(result.counts)

    def test_a_mesh_at_or_below_the_floor_is_left_alone(self) -> None:
        points, counts, indices = _grid_arrays(2)
        assert lod_decimate.quadric_decimate(points, counts, indices, 0.5, min_faces=8) is None

    def test_a_ratio_outside_the_open_interval_is_refused(self) -> None:
        points, counts, indices = _grid_arrays(2)
        with pytest.raises(ValueError, match="target face ratio"):
            lod_decimate.quadric_decimate(points, counts, indices, 1.0, min_faces=8)

    def test_remap_honours_element_size_and_string_arrays(self) -> None:
        values = Vt.FloatArray([0.0, 0.1, 1.0, 1.1, 2.0, 2.1])
        assert list(lod_decimate.remap_values(values, np.array([2, 0]), element_size=2)) == pytest.approx([2.0, 2.1, 0.0, 0.1])
        names = Vt.StringArray(["a", "b", "c"])
        assert list(lod_decimate.remap_values(names, np.array([2, 1]))) == ["c", "b"]
        with pytest.raises(ValueError, match="unknown interpolation"):
            lod_decimate.expected_length("diagonal", 4, 2, 8)


class TestOverlayMode:
    def test_candidates_overlay_the_composed_scene_and_protect_the_mirror(self, scene: Path, tmp_path: Path) -> None:
        out_dir = tmp_path / "lod"
        report_path = tmp_path / "lod.json"
        code = lod_decimate.main([
            "--scene", str(scene), "--out-dir", str(out_dir), "--target-ratios", "0.1,0.5", "--min-faces", "8",
            "--protect", "/World/PrimaryMirror", "--require-protected", "/World/PrimaryMirror", "--report", str(report_path),
        ])
        assert code == 0, report_path.read_text(encoding="utf-8")
        report = json.loads(report_path.read_text(encoding="utf-8"))
        assert report["schema"] == "lod_overlay_v2"
        coarse, fine = report["candidates"]
        assert coarse["level"] == "lod_r0100" and fine["level"] == "lod_r0500"
        assert coarse["target_ratio"] == 0.1 and fine["target_ratio"] == 0.5
        assert coarse["protected_by_prefix"] == {"/World/PrimaryMirror": 1}
        assert coarse["required_protected_counts"] == {"/World/PrimaryMirror": 1}
        assert coarse["protected_touched"] == [] and coarse["required_protected_missing"] == []
        assert coarse["meshes_active"] == 3 and coarse["meshes_decimated"] == 2
        assert coarse["faces_after"] < fine["faces_after"] < coarse["faces_before"]
        assert coarse["uv_failures"] == [] and coarse["other_failures"] == []
        assert coarse["primvars_remapped"] == 6
        assert coarse["bytes"] > 0

        candidate = Usd.Stage.Open(coarse["scene"])
        assert str(candidate.GetDefaultPrim().GetPath()) == "/World"
        assert UsdGeom.GetStageUpAxis(candidate) == "Z"
        root_layer = Sdf.Layer.FindOrOpen(coarse["scene"])
        assert list(root_layer.subLayerPaths) == ["./lod_r0100.usda", str(scene.resolve())]
        overlay_layer = Sdf.Layer.FindOrOpen(coarse["overlay"])
        assert all(spec.specifier == Sdf.SpecifierOver for spec in overlay_layer.rootPrims)

        decimated = UsdGeom.Mesh(candidate.GetPrimAtPath("/World/Target/grp/fine"))
        counts = decimated.GetFaceVertexCountsAttr().Get()
        face_vertices = sum(counts)
        assert 0 < len(counts) < 288 and all(c == 3 for c in counts)
        assert max(decimated.GetFaceVertexIndicesAttr().Get()) < len(decimated.GetPointsAttr().Get())
        st = UsdGeom.PrimvarsAPI(decimated.GetPrim()).GetPrimvar("st")
        assert not st.IsIndexed()
        assert len(st.Get()) == face_vertices
        assert st.GetInterpolation() == UsdGeom.Tokens.faceVarying
        assert len(decimated.GetNormalsAttr().Get()) == len(decimated.GetPointsAttr().Get())
        assert decimated.GetNormalsInterpolation() == UsdGeom.Tokens.vertex
        assert len(UsdGeom.PrimvarsAPI(decimated.GetPrim()).GetPrimvar("faceId").Get()) == len(counts)
        assert len(UsdGeom.PrimvarsAPI(decimated.GetPrim()).GetPrimvar("pointId").Get()) == len(decimated.GetPointsAttr().Get())
        extent = decimated.GetExtentAttr().Get()
        assert extent is not None and len(extent) == 2
        assert UsdShade.MaterialBindingAPI(decimated.GetPrim()).ComputeBoundMaterial()[0]

        mirror = UsdGeom.Mesh(candidate.GetPrimAtPath("/World/PrimaryMirror/Segment_00/Geom"))
        assert len(mirror.GetPointsAttr().Get()) == 169
        assert len(mirror.GetFaceVertexCountsAttr().Get()) == 144

    def test_a_required_prefix_that_protects_nothing_fails(self, scene: Path, tmp_path: Path) -> None:
        report_path = tmp_path / "lod.json"
        code = lod_decimate.main([
            "--scene", str(scene), "--out-dir", str(tmp_path / "lod"), "--target-ratios", "0.1",
            "--protect", "/World/PrimaryMirror,/World/Sunshield", "--require-protected", "/World/Sunshield", "--report", str(report_path),
        ])
        assert code == 1
        report = json.loads(report_path.read_text(encoding="utf-8"))
        assert report["candidates"][0]["required_protected_missing"] == ["/World/Sunshield"]
        assert report["candidates"][0]["required_protected_counts"] == {"/World/Sunshield": 0}
