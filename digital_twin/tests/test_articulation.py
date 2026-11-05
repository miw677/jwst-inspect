"""Articulation overlay and suite: declared joints carry their declaration, and body mass properties come from the overlay's per-mesh masses."""

from __future__ import annotations

import numpy as np
import pytest
from pxr import Usd, UsdGeom, UsdPhysics

from programs import articulation_overlay, articulation_suite


def cube(stage, path, centre, size, mass=None):
    mesh = UsdGeom.Mesh.Define(stage, path)
    h = size / 2.0
    corners = [(x, y, z) for x in (-h, h) for y in (-h, h) for z in (-h, h)]
    mesh.CreatePointsAttr([tuple(np.add(c, centre)) for c in corners])
    mesh.CreateFaceVertexCountsAttr([4] * 6)
    mesh.CreateFaceVertexIndicesAttr([0, 1, 3, 2, 4, 6, 7, 5, 0, 4, 5, 1, 2, 3, 7, 6, 0, 2, 6, 4, 1, 5, 7, 3])
    if mass is not None:
        UsdPhysics.MassAPI.Apply(mesh.GetPrim()).CreateMassAttr().Set(mass)
    return mesh


def test_body_mass_is_the_sum_of_mesh_masses_at_their_weighted_centre(tmp_path):
    stage = Usd.Stage.CreateNew(str(tmp_path / "s.usda"))
    UsdGeom.Xform.Define(stage, "/World/Body")
    cube(stage, "/World/Body/A", (0.0, 0.0, 0.0), 1.0, mass=3.0)
    cube(stage, "/World/Body/B", (4.0, 0.0, 0.0), 1.0, mass=1.0)
    props = articulation_suite.body_mass_properties(stage, "/World/Body")
    assert props["mass_kg"] == pytest.approx(4.0)
    assert props["com_world"] == pytest.approx([1.0, 0.0, 0.0])
    # parallel axis: the pair's inertia about y exceeds the two cubes' own
    assert props["inertia_world"][1, 1] > 2 * (4.0 / 12.0) * 2.0


def test_a_body_without_overlay_masses_is_refused(tmp_path):
    stage = Usd.Stage.CreateNew(str(tmp_path / "s.usda"))
    UsdGeom.Xform.Define(stage, "/World/Body")
    cube(stage, "/World/Body/A", (0.0, 0.0, 0.0), 1.0)
    with pytest.raises(RuntimeError, match="overlay mass"):
        articulation_suite.body_mass_properties(stage, "/World/Body")


def test_each_authored_joint_names_its_declaration(tmp_path):
    path = tmp_path / "scene.usda"
    stage = Usd.Stage.CreateNew(str(path))
    UsdGeom.Xform.Define(stage, "/World/Parent")
    cube(stage, "/World/Parent/Geom", (0.0, 0.0, -1.0), 1.0)
    for i, x in enumerate((-1.0, 1.0)):
        UsdGeom.Xform.Define(stage, f"/World/Bodies/Body_{i:02d}")
        cube(stage, f"/World/Bodies/Body_{i:02d}/Geom", (x, 0.0, 0.0), 0.5)
    stage.Save()
    config = {"joints": [{"name": "slide", "type": "prismatic", "bodies": "/World/Bodies/Body_*", "parent": "/World/Parent", "axis": [0.0, 0.0, 1.0], "lower_m": -0.01, "upper_m": 0.02}]}
    result = articulation_overlay.author(path, config, tmp_path / "articulation.usda")
    assert [row["declaration"] for row in result["joints"]] == ["slide", "slide"]
    overlay = Usd.Stage.Open(str(tmp_path / "articulation.usda"))
    joint = UsdPhysics.PrismaticJoint(overlay.GetPrimAtPath(result["joints"][0]["joint"]))
    assert joint.GetJointEnabledAttr().Get() is False
    assert joint.GetUpperLimitAttr().Get() == pytest.approx(0.02)


def test_quaternion_matrix_turns_x_to_y_for_a_quarter_turn_about_z():
    half = np.sqrt(0.5)
    matrix = articulation_suite.quat_matrix(np.array([half, 0.0, 0.0, half]))
    assert matrix @ np.array([1.0, 0.0, 0.0]) == pytest.approx([0.0, 1.0, 0.0])
