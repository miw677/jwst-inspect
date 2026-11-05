"""Appearance-fixes geometry: smoothing keeps creases and removes faceting on curved faces, box UVs are metric, and the face split follows the normal."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from pxr import Gf, Usd, UsdGeom, Vt

from dtlib import appearance_audit
from programs import appearance_fixes as af


def _dome(stage: Usd.Stage, path: str, rings: int = 6, segments: int = 12) -> UsdGeom.Mesh:
    """A shallow spherical cap, flat-shaded as a faceted export would carry it."""
    points = [(0.0, 0.0, 1.0)]
    for r in range(1, rings + 1):
        polar = 0.5 * r / rings
        points += [(np.sin(polar) * np.cos(a), np.sin(polar) * np.sin(a), np.cos(polar)) for a in np.linspace(0, 2 * np.pi, segments, endpoint=False)]
    faces = [(0, 1 + k, 1 + (k + 1) % segments) for k in range(segments)]
    for r in range(1, rings):
        base, nxt = 1 + (r - 1) * segments, 1 + r * segments
        faces += [(base + k, nxt + k, nxt + (k + 1) % segments, base + (k + 1) % segments) for k in range(segments)]
    mesh = UsdGeom.Mesh.Define(stage, path)
    mesh.GetPointsAttr().Set(Vt.Vec3fArray([Gf.Vec3f(*p) for p in points]))
    mesh.GetFaceVertexCountsAttr().Set(Vt.IntArray([len(f) for f in faces]))
    mesh.GetFaceVertexIndicesAttr().Set(Vt.IntArray([i for f in faces for i in f]))
    pts, counts, indices = af.mesh_arrays(mesh)
    flat = af._unit(af.face_normals(pts, counts, indices))[np.repeat(np.arange(len(counts)), counts)]
    mesh.CreateNormalsAttr(Vt.Vec3fArray.FromNumpy(flat.astype(np.float32)))
    mesh.SetNormalsInterpolation(UsdGeom.Tokens.faceVarying)
    return mesh


def test_smoothing_removes_faceting_on_a_curved_face() -> None:
    stage = Usd.Stage.CreateInMemory()
    mesh = _dome(stage, "/dome")
    assert appearance_audit._faceted_fraction(mesh, 1.0, 30.0) > 0.5
    points, counts, indices = af.mesh_arrays(mesh)
    mesh.GetNormalsAttr().Set(Vt.Vec3fArray.FromNumpy(af.smooth_corner_normals(points, counts, indices, 30.0).astype(np.float32)))
    assert appearance_audit._faceted_fraction(mesh, 1.0, 30.0) == 0.0


def test_smoothing_keeps_a_cube_crease() -> None:
    points = np.array([(x, y, z) for x in (0, 1) for y in (0, 1) for z in (0, 1)], dtype=float)
    counts = np.full(6, 4)
    indices = np.array([0, 1, 3, 2, 4, 6, 7, 5, 0, 4, 5, 1, 2, 3, 7, 6, 0, 2, 6, 4, 1, 5, 7, 3])
    normals = af.smooth_corner_normals(points, counts, indices, 30.0)
    faces = af._unit(af.face_normals(points, counts, indices))[np.repeat(np.arange(6), 4)]
    assert np.allclose(normals, faces), "every cube corner sits on a 90 degree crease and keeps its face normal"


def test_box_uvs_are_metric() -> None:
    points = np.array([(0, 0, 0), (2.0, 0, 0), (2.0, 3.0, 0), (0, 3.0, 0)], dtype=float)
    st = af.box_uvs(points, np.array([4]), np.array([0, 1, 2, 3]), tile_m=0.5)
    assert st.max(axis=0) == pytest.approx([4.0, 6.0])


def test_facing_split_follows_the_normal() -> None:
    points = np.array([(0, 0, 0), (1, 0, 0), (1, 1, 0), (0, 1, 0)], dtype=float)
    counts = np.array([3, 3])
    indices = np.array([0, 1, 2, 0, 2, 1])
    facing, other = af.facing_split(points, counts, indices, np.array([0.5, 0.5, 5.0]))
    assert facing.tolist() == [0] and other.tolist() == [1]


def test_rebuilt_coordinates_are_stored_indexed(tmp_path: Path) -> None:
    from pxr import Sdf, Usd, UsdGeom

    from programs import appearance_fixes as fixes

    stage = Usd.Stage.CreateNew(str(tmp_path / "uv.usda"))
    mesh = UsdGeom.Mesh.Define(stage, "/Quad")
    primvar = UsdGeom.PrimvarsAPI(mesh.GetPrim()).CreatePrimvar("st", Sdf.ValueTypeNames.TexCoord2fArray, UsdGeom.Tokens.faceVarying)
    corners = np.array([[0, 0], [1, 0], [1, 1], [0, 0], [1, 1], [0, 1]], dtype=np.float32)
    assert fixes.set_indexed(primvar, corners) == 4
    assert primvar.IsIndexed()
    assert np.allclose(np.asarray(primvar.ComputeFlattened()), corners)


def test_a_plate_flush_with_the_optical_face_recedes_behind_it() -> None:
    import pandas as pd

    boxes = pd.DataFrame([
        {"prim": "/World/PrimaryMirror/Segment_00/Geom", "class": "primary_mirror_segment", "family": "gold_overcoated", "x0": 0.8549, "y0": -1.8, "z0": 4.9, "x1": 1.0402, "y1": -0.5, "z1": 6.3},
        {"prim": "/World/MirrorBackplane/Support_028/Geom", "class": "mirror_backplane_support", "family": "m55j_composite", "x0": 0.9284, "y0": -1.79, "z0": 4.91, "x1": 1.0401, "y1": -0.51, "z1": 6.29},
        {"prim": "/World/Bus/Panel/Geom", "class": "spacecraft_bus", "family": "white_paint", "x0": 2.5, "y0": 0.0, "z0": 0.0, "x1": 2.55, "y1": 1.0, "z1": 1.0},
        {"prim": "/World/Optic/Low/Geom", "class": "primary_mirror_segment", "family": "gold_overcoated", "x0": 2.5, "y0": 0.0, "z0": 0.0, "x1": 2.7, "y1": 1.0, "z1": 1.0},
    ])
    pairs = pd.DataFrame([
        {"a": "/World/PrimaryMirror/Segment_00/Geom", "b": "/World/MirrorBackplane/Support_028/Geom", "axis": "x"},
        {"a": "/World/Optic/Low/Geom", "b": "/World/Bus/Panel/Geom", "axis": "x"},
    ])
    offsets, records = af.separations(boxes, pairs, {"optical_classes": ["primary_mirror_segment"], "recess_m": 0.002})
    assert offsets["/World/MirrorBackplane/Support_028/Geom"].tolist() == [-0.002, 0.0, 0.0], "the plate's centre lies in front of the thick segment's, yet it must recede behind the front face"
    assert offsets["/World/Bus/Panel/Geom"].tolist() == [0.002, 0.0, 0.0], "a plate flush with the optic's low face recedes along +x, out behind that face"
    assert all(r["rule"] == "recess" for r in records)
