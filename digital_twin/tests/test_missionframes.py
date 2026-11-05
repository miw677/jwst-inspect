"""Mission-frame calibration math: fits, signs, mass properties, sampling, occlusion, and the USD gather."""

import numpy as np
import pytest
from pxr import Gf, Sdf, Usd, UsdGeom

from dtlib import flightstate, missionframes


def quad_mesh(path, component_class, mass, center, u_axis, v_axis, half) -> missionframes.ComponentMesh:
    """One square ComponentMesh centered at a point, spanned by two axes."""
    center = np.asarray(center, dtype=np.float64)
    u = np.asarray(u_axis, dtype=np.float64) * half
    v = np.asarray(v_axis, dtype=np.float64) * half
    vertices = np.array([center - u - v, center + u - v, center + u + v, center - u + v])
    return missionframes.ComponentMesh(path=path, component_class=component_class, mass_group="test", mass_kg=mass, vertices=vertices, triangles=np.array([[0, 1, 2], [0, 2, 3]]))


def test_plane_normal_and_signing():
    shield = [quad_mesh(f"/s{i}", "membrane", 1.0, [2.0 + 0.1 * i, 0, 0], [0, 1, 0], [0, 0, 1], 3.0) for i in range(3)]
    mirror = [quad_mesh("/m", "mirror", 1.0, [0, 0, 0], [0, 1, 0], [0, 0, 1], 1.0)]
    normal = missionframes.plane_normal(shield, ("membrane",))
    assert np.isclose(abs(float(normal[0])), 1.0, atol=1e-9)
    sunward = missionframes.signed_toward(normal, missionframes.class_centroid(mirror, ("mirror",)), missionframes.class_centroid(shield, ("membrane",)))
    assert np.allclose(sunward, [1.0, 0.0, 0.0], atol=1e-9)


def test_axis_direction_finds_cylinder_axis():
    # A symmetric grid of tangent quads on a unit cylinder: the distinct covariance eigenvector is the axis exactly.
    meshes = []
    for i, angle in enumerate(np.linspace(0, 2 * np.pi, 24, endpoint=False)):
        for j, height in enumerate(np.linspace(-2.0, 2.0, 10)):
            center = np.array([np.cos(angle), np.sin(angle), height])
            tangent = np.array([-np.sin(angle), np.cos(angle), 0.0])
            meshes.append(quad_mesh(f"/b{i}_{j}", "barrel", 1.0, center, tangent, [0, 0, 1], 0.15))
    axis = missionframes.axis_direction(meshes, ("barrel",))
    assert np.isclose(abs(float(axis[2])), 1.0, atol=1e-9)


def test_orthonormal_frame_projects_and_reports_angle():
    r_ba, raw_angle = missionframes.orthonormal_frame(np.array([1.0, 0.0, 0.2]), np.array([0.0, 0.0, 1.0]))
    assert np.allclose(r_ba @ r_ba.T, np.eye(3), atol=1e-12)
    assert np.isclose(np.linalg.det(r_ba), 1.0, atol=1e-12)
    # Row layout maps asset vectors into body coordinates: the boresight lands on +z, the sunward reference on +x.
    assert np.allclose(r_ba @ np.array([0.0, 0.0, 1.0]), [0, 0, 1], atol=1e-12)
    assert np.allclose(r_ba @ np.array([1.0, 0.0, 0.0]), [1, 0, 0], atol=1e-9)
    assert np.isclose(raw_angle, np.degrees(np.arccos(0.2 / np.linalg.norm([1.0, 0.0, 0.2]))), atol=1e-9)


def test_mass_properties_match_point_configuration():
    left = quad_mesh("/l", "plate", 2.0, [-3.0, 0, 0], [0, 1, 0], [0, 0, 1], 1e-3)
    right = quad_mesh("/r", "plate", 2.0, [3.0, 0, 0], [0, 1, 0], [0, 0, 1], 1e-3)
    props = missionframes.mass_properties([left, right])
    assert np.isclose(props["mass_kg"], 4.0)
    assert np.allclose(props["com_m"], [0, 0, 0], atol=1e-9)
    # Two 2 kg point masses at x = +-3 m: I_yy = I_zz = 2 * 2 * 9, I_xx ~ 0.
    assert np.isclose(props["inertia_kg_m2"][1, 1], 36.0, atol=1e-3)
    assert np.isclose(props["inertia_kg_m2"][2, 2], 36.0, atol=1e-3)
    assert props["inertia_kg_m2"][0, 0] < 1e-3


def test_sample_class_points_is_seeded_and_on_surface():
    plate = quad_mesh("/p", "plate", 1.0, [0, 0, 5.0], [1, 0, 0], [0, 1, 0], 2.0)
    first = missionframes.sample_class_points([plate], ("plate",), 64, seed=50)
    second = missionframes.sample_class_points([plate], ("plate",), 64, seed=50)
    assert np.allclose(first, second)
    assert np.allclose(first[:, 2], 5.0, atol=1e-9)
    assert (np.abs(first[:, :2]) <= 2.0 + 1e-9).all()


def test_occlusion_sweep_shaded_and_unshaded():
    # Cold plate in the y-z plane at the origin; shield plane at x = +2 shading the body +x sun direction at every elongation.
    cold = quad_mesh("/cold", "cold", 1.0, [0, 0, 0], [0, 1, 0], [0, 0, 1], 1.0)
    shield = quad_mesh("/shield", "membrane", 1.0, [2.0, 0, 0], [0, 1, 0], [0, 0, 1], 40.0)
    r_ba = np.eye(3)
    elongations = np.linspace(85.0, 135.0, 5)
    shaded = missionframes.occlusion_sweep(meshes=[cold, shield], r_ba=r_ba, cold_classes=("cold",), elongations_deg=elongations, sun_angular_radius_deg=0.267, limb_samples=4, cold_sample_count=64, seed=50, grid=16)
    assert all(row["unshaded_fraction"] == 0.0 for row in shaded)
    unshaded = missionframes.occlusion_sweep(meshes=[cold], r_ba=r_ba, cold_classes=("cold",), elongations_deg=elongations, sun_angular_radius_deg=0.267, limb_samples=4, cold_sample_count=64, seed=50, grid=16)
    assert all(row["unshaded_fraction"] == 1.0 for row in unshaded)


def test_own_surface_does_not_self_occlude():
    cold = quad_mesh("/cold", "cold", 1.0, [0, 0, 0], [0, 1, 0], [0, 0, 1], 1.0)
    rows = missionframes.occlusion_sweep(meshes=[cold], r_ba=np.eye(3), cold_classes=("cold",), elongations_deg=np.array([90.0]), sun_angular_radius_deg=0.267, limb_samples=4, cold_sample_count=64, seed=50, grid=8)
    assert rows[0]["unshaded_fraction"] == 1.0


def test_gather_component_meshes_reads_world_space(tmp_path):
    stage = Usd.Stage.CreateNew(str(tmp_path / "massed.usda"))
    UsdGeom.SetStageUpAxis(stage, "Z")
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)
    world = UsdGeom.Xform.Define(stage, "/World")
    stage.SetDefaultPrim(world.GetPrim())
    part = UsdGeom.Xform.Define(stage, "/World/Part")
    part.AddTranslateOp().Set(Gf.Vec3d(10.0, 0.0, 0.0))
    mesh = UsdGeom.Mesh.Define(stage, "/World/Part/Geom")
    mesh.CreatePointsAttr([(-1, -1, 0), (1, -1, 0), (1, 1, 0), (-1, 1, 0)])
    mesh.CreateFaceVertexCountsAttr([4])
    mesh.CreateFaceVertexIndicesAttr([0, 1, 2, 3])
    prim = mesh.GetPrim()
    prim.CreateAttribute("physics:mass", Sdf.ValueTypeNames.Float).Set(2.5)
    prim.CreateAttribute("physics:componentClass", Sdf.ValueTypeNames.String).Set("panel")
    prim.CreateAttribute("physics:massGroup", Sdf.ValueTypeNames.String).Set("bus")
    stage.GetRootLayer().Save()

    meshes = missionframes.gather_component_meshes(tmp_path / "massed.usda")
    assert len(meshes) == 1
    assert meshes[0].component_class == "panel"
    assert np.isclose(meshes[0].mass_kg, 2.5)
    assert len(meshes[0].triangles) == 2
    assert np.allclose(meshes[0].vertices.mean(axis=0), [10.0, 0.0, 0.0], atol=1e-9)
    centroid = missionframes.class_centroid(meshes, ("panel",))
    assert np.allclose(centroid, [10.0, 0.0, 0.0], atol=1e-9)


def test_gather_refuses_sceneless_input(tmp_path):
    empty = tmp_path / "empty.usda"
    stage = Usd.Stage.CreateNew(str(empty))
    stage.GetRootLayer().Save()
    with pytest.raises(RuntimeError, match="no massed meshes"):
        missionframes.gather_component_meshes(empty)


def test_frame_derivation_end_to_end_synthetic_observatory():
    # Mirror plane normal +z with the secondary above it; shield membranes with normal +x on the sun side.
    mirror = [quad_mesh(f"/mirror{i}", "primary_mirror_segment", 39.5, [0.5 * np.cos(a), 0.5 * np.sin(a), 0.0], [1, 0, 0], [0, 1, 0], 0.2) for i, a in enumerate(np.linspace(0, 2 * np.pi, 6, endpoint=False))]
    secondary = [quad_mesh("/secondary", "secondary_mirror", 10.0, [0, 0, 4.0], [1, 0, 0], [0, 1, 0], 0.3)]
    shield = [quad_mesh(f"/layer{i}", "sunshield_membrane", 100.0, [1.5 + 0.1 * i, 0, -1.0], [0, 1, 0], [0, 0, 1], 6.0) for i in range(5)]
    meshes = mirror + secondary + shield
    boresight = missionframes.signed_toward(missionframes.plane_normal(meshes, ("primary_mirror_segment",)), missionframes.class_centroid(meshes, ("primary_mirror_segment",)), missionframes.class_centroid(meshes, ("secondary_mirror",)))
    sunward = missionframes.signed_toward(missionframes.plane_normal(meshes, ("sunshield_membrane",)), missionframes.class_centroid(meshes, ("primary_mirror_segment",)), missionframes.class_centroid(meshes, ("sunshield_membrane",)))
    r_ba, raw_angle = missionframes.orthonormal_frame(sunward, boresight)
    assert np.allclose(r_ba @ np.array([0, 0, 1.0]), [0, 0, 1], atol=1e-9)
    assert np.allclose(r_ba @ np.array([1.0, 0, 0]), [1, 0, 0], atol=1e-9)
    assert np.isclose(raw_angle, 90.0, atol=1e-6)
    # The quaternion round trip through flightstate keeps the same mapping.
    quat = flightstate.quat_wxyz_from_matrix(r_ba.T)
    assert np.allclose(flightstate.matrix_from_quat_wxyz(quat) @ np.array([1.0, 0, 0]), r_ba.T @ np.array([1.0, 0, 0]), atol=1e-12)
