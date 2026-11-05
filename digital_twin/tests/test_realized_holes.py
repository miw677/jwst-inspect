"""Realized holes: the combined scene removes declared hole faces from the host topology with its primvars and subsets carried, the composed check accepts exactly that realization, and removing any other face is refused."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from pxr import Sdf, Usd, UsdGeom, Vt

from dtlib import combined_scene as cs
from dtlib import damage_layer as dl

HOST = "/World/Film/Geom"


def grid_stage(path: Path, n: int = 4) -> Path:
    """A film of n by n quads with face-varying normals, an indexed face-varying st, a uniform primvar and a face subset."""
    stage = Usd.Stage.CreateNew(str(path))
    UsdGeom.Xform.Define(stage, "/World")
    UsdGeom.Xform.Define(stage, "/World/Film")
    mesh = UsdGeom.Mesh.Define(stage, HOST)
    points = [(x, y, 0.0) for y in range(n + 1) for x in range(n + 1)]
    faces = [[y * (n + 1) + x, y * (n + 1) + x + 1, (y + 1) * (n + 1) + x + 1, (y + 1) * (n + 1) + x] for y in range(n) for x in range(n)]
    mesh.CreatePointsAttr(points)
    mesh.CreateFaceVertexCountsAttr([4] * len(faces))
    mesh.CreateFaceVertexIndicesAttr([i for f in faces for i in f])
    mesh.CreateNormalsAttr([(0.0, 0.0, 1.0 + 0.01 * k) for k in range(4 * len(faces))])
    mesh.SetNormalsInterpolation(UsdGeom.Tokens.faceVarying)
    primvars = UsdGeom.PrimvarsAPI(mesh)
    st = primvars.CreatePrimvar("st", Sdf.ValueTypeNames.TexCoord2fArray, UsdGeom.Tokens.faceVarying)
    st.Set([(0, 0), (1, 0), (1, 1), (0, 1)])
    st.SetIndices(Vt.IntArray([k % 4 for k in range(4 * len(faces))]))
    primvars.CreatePrimvar("faceId", Sdf.ValueTypeNames.IntArray, UsdGeom.Tokens.uniform).Set(list(range(len(faces))))
    UsdGeom.Subset.CreateGeomSubset(UsdGeom.Imageable(mesh), "inner", UsdGeom.Tokens.face, Vt.IntArray([5, 6, 9, 10]))
    stage.SetDefaultPrim(stage.GetPrimAtPath("/World"))
    stage.Save()
    return path


def root(path: Path, sublayers: list[Path]) -> Path:
    layer = Sdf.Layer.CreateNew(str(path))
    layer.subLayerPaths = [str(p) for p in sublayers]
    layer.Save()
    return path


def test_realized_holes_remove_exactly_the_declared_faces(tmp_path: Path) -> None:
    source_path = grid_stage(tmp_path / "source.usda")
    source = Usd.Stage.Open(str(source_path))
    declared = {HOST: [5, 10]}
    cut = Sdf.Layer.CreateNew(str(tmp_path / "cut.usda"))
    over = Sdf.CreatePrimInLayer(cut, Sdf.Path(HOST))
    over.specifier = Sdf.SpecifierOver
    Sdf.AttributeSpec(over, "holeIndices", Sdf.ValueTypeNames.IntArray).default = Vt.IntArray(declared[HOST])
    cut.Save()
    realized = cs.write_realized_holes_layer(tmp_path / "holes_realized.usda", declared, source, {"test": True})
    healthy = root(tmp_path / "healthy.usda", [source_path])
    combined = root(tmp_path / "combined.usda", [realized, tmp_path / "cut.usda", source_path])
    check = cs.realized_holes_check(combined, declared, source)
    assert check["status"] == "PASS", check
    assert check["root"] == "combined.usda"  # the record is written into the scene folder, which may name no private folder
    stage = Usd.Stage.Open(str(combined))
    mesh = UsdGeom.Mesh(stage.GetPrimAtPath(HOST))
    assert len(mesh.GetFaceVertexCountsAttr().Get()) == 14
    assert list(UsdGeom.PrimvarsAPI(mesh).GetPrimvar("faceId").Get()) == [k for k in range(16) if k not in (5, 10)]
    assert len(UsdGeom.PrimvarsAPI(mesh).GetPrimvar("st").GetIndices()) == 4 * 14
    assert len(mesh.GetNormalsAttr().Get()) == 4 * 14
    subset = UsdGeom.Subset(stage.GetPrimAtPath(f"{HOST}/inner"))
    assert list(subset.GetIndicesAttr().Get()) == [5, 8]  # faces 6 and 9 renumbered after removing 5
    diff = dl.composed_diff(healthy, combined, [], declared)
    assert diff["status"] == "PASS", diff["changed_outside_declared"]


def test_removing_an_undeclared_face_is_refused(tmp_path: Path) -> None:
    source_path = grid_stage(tmp_path / "source.usda")
    source = Usd.Stage.Open(str(source_path))
    realized = cs.write_realized_holes_layer(tmp_path / "holes_realized.usda", {HOST: [5, 10, 11]}, source, {"test": True})
    healthy = root(tmp_path / "healthy.usda", [source_path])
    combined = root(tmp_path / "combined.usda", [realized, source_path])
    assert cs.realized_holes_check(combined, {HOST: [5, 10]}, source)["status"] == "FAIL"
    diff = dl.composed_diff(healthy, combined, [], {HOST: [5, 10]})
    assert diff["status"] == "FAIL"
    assert {c["what"] for c in diff["changed_outside_declared"]} >= {"attribute faceVertexCounts"}
    assert np.all([c["path"].startswith(HOST) for c in diff["changed_outside_declared"]])
