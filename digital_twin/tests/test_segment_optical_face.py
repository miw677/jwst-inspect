"""Segment extraction's optical-face resolution: a face over a substrate shell resolves to the face a camera sees."""

from __future__ import annotations

import numpy as np
import pytest
from pxr import Gf, Usd, UsdGeom, UsdShade

from programs import segment_extract

RADIUS_M = 16.0
CENTRE = np.array([16.0, 0.0, 0.0])


def square(stage, path, centre, normal, size, material):
    """A flat square mesh of the given size facing along the normal, bound to a shared material."""
    normal = normal / np.linalg.norm(normal)
    u = np.cross(normal, [0.0, 0.0, 1.0])
    u = u / np.linalg.norm(u)
    v = np.cross(normal, u)
    half = size / 2
    corners = [centre + half * (a * u + b * v) for a, b in ((-1, -1), (1, -1), (1, 1), (-1, 1))]
    mesh = UsdGeom.Mesh.Define(stage, path)
    mesh.CreatePointsAttr([Gf.Vec3f(*map(float, c)) for c in corners])
    wound = [0, 1, 2, 3] if np.dot(np.cross(corners[1] - corners[0], corners[2] - corners[0]), normal) > 0 else [0, 3, 2, 1]
    mesh.CreateFaceVertexCountsAttr([4])
    mesh.CreateFaceVertexIndicesAttr(wound)
    UsdShade.MaterialBindingAPI.Apply(mesh.GetPrim()).Bind(material)


@pytest.fixture()
def stacked_mirror(tmp_path):
    """Five segments on a sphere, each an inward-facing optical face over an outward-facing shell 70 mm behind it."""
    stage = Usd.Stage.CreateNew(str(tmp_path / "mirror.usda"))
    material = UsdShade.Material.Define(stage, "/World/Looks/gold")
    directions = [np.array([-1.0, y, z]) for y, z in ((0.0, 0.0), (0.08, 0.0), (-0.08, 0.0), (0.0, 0.08), (0.0, -0.08))]
    for index, direction in enumerate(directions):
        direction = direction / np.linalg.norm(direction)
        surface = CENTRE + RADIUS_M * direction
        square(stage, f"/World/Face_{index}", surface, -direction, 1.0, material)
        square(stage, f"/World/Shell_{index}", surface + 0.07 * direction, direction, 1.0, material)
    stage.GetRootLayer().Save()
    return stage


def test_each_shell_resolves_to_the_face_looking_at_the_centre(stacked_mirror):
    measured, _ = segment_extract.measure(stacked_mirror)
    shells = [c for c in measured if "Shell" in c.name]
    resolved, evidence = segment_extract.resolve_optical_faces(stacked_mirror, shells, measured, stack_radius_m=0.3, span_tolerance=0.05)
    assert sorted(c.name for c in resolved) == [f"Face_{i}" for i in range(5)]
    assert evidence["replaced"] == 5
    assert evidence["radius_of_curvature_m"] == pytest.approx(RADIUS_M + 0.07, rel=0.01)


def test_faces_already_selected_stay(stacked_mirror):
    measured, _ = segment_extract.measure(stacked_mirror)
    faces = [c for c in measured if "Face" in c.name]
    resolved, evidence = segment_extract.resolve_optical_faces(stacked_mirror, faces, measured, stack_radius_m=0.3, span_tolerance=0.05)
    assert [c.name for c in resolved] == [c.name for c in faces]
    assert evidence["replaced"] == 0


def test_a_flat_array_has_no_centre_to_face(tmp_path):
    points = np.array([[0.0, y, z] for y in (0.0, 1.0, 2.0) for z in (0.0, 1.0)])
    with pytest.raises(ValueError, match="curved surface"):
        segment_extract.centre_of_curvature(points)
