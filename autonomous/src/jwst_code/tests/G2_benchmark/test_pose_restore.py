"""Recorded pose conventions: body matrix, camera/lamp rigidity, Inspector delta, Raster near plane, USD parity."""
import math

import numpy as np
import pytest

from G2_benchmark.capture.pose_restore import (
    apply_pose_usd, body_matrix, flight_poses, frame_pose, inspector_delta, raster_calibration,
)


INSPECTOR = "/World/envs/env_0/Inspector"
CAMERA = "/Group2CaptureCamera_c600ff07a1884d1fa7a81b54a07d2170"
LAMPS = [f"{INSPECTOR}/Visual/{side}ArmPivot/Arm/Floodlights/{level}/Pan/Tilt/Light"
         for side in ("Left", "Right") for level in ("Top", "Bottom")]
FIXED_LIGHTS = ["/World/envs/env_0/Environment/Sun", "/World/envs/env_0/Environment/InspectionFillPositiveX"]
# Recorded PortNavigation mount (rows of the row-vector matrix) and sensor optics of the L0 capture sources.
CAMERA_IN_BODY = np.array([[0, 1, 0, 0], [0, 0, 1, 0], [1, 0, 0, 0], [-0.2745, -0.312, 0.025, 1]], dtype=float)
CALIBRATION = {"projection": "perspective", "focal_length": 0.1599999964237213,
               "horizontal_aperture": 0.08500800281763077, "vertical_aperture": 0.07093200087547302,
               "clipping_range": [0.009999999776482582, 1000000.0], "usd_camera_convention": "-Z forward, +Y up"}
# Conventions as every captured frame record states them.
CONVENTIONS = {"quaternion_order": "xyzw",
               "matrix_convention": "USD row vectors; translation in row 3; camera -Z forward, +Y up"}


def _rotation_columns(quaternion_xyzw):
    """Independent oracle: column-vector rotation matrix of a unit XYZW quaternion."""
    x, y, z, w = quaternion_xyzw
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def _row_matrix(rotation_columns, translation):
    matrix = np.eye(4)
    matrix[:3, :3] = np.asarray(rotation_columns).T
    matrix[3, :3] = translation
    return matrix


def _quaternion(rng):
    value = rng.normal(size=4)
    return value / np.linalg.norm(value)


def _flight(rng, count=5):
    """Synthetic flight: random body poses, camera on its mount, lamps rigid on the body, fixed lights constant."""
    mounts = {path: _row_matrix(_rotation_columns(_quaternion(rng)), rng.uniform(-1.5, 1.5, 3)) for path in LAMPS}
    fixed = {path: _row_matrix(_rotation_columns(_quaternion(rng)), np.zeros(3)) for path in FIXED_LIGHTS}
    rows = []
    for frame_id in range(count):
        quaternion, position = _quaternion(rng), rng.uniform(-40, 40, 3)
        body = _row_matrix(_rotation_columns(quaternion), position)
        frame = {"frame_id": frame_id, "camera_prim": CAMERA, "scene": {"inspector_prim": INSPECTOR}, **CONVENTIONS,
                 "body_world_pose_xyzw_gt": [*position, *quaternion],
                 "camera_in_body_transform": CAMERA_IN_BODY.tolist(),
                 "camera_world_transform_gt": (CAMERA_IN_BODY @ body).tolist(), "camera_calibration": CALIBRATION}
        lights = {**{path: matrix.tolist() for path, matrix in fixed.items()},
                  **{path: (mount @ body).tolist() for path, mount in mounts.items()}}
        rows.append({"frame": frame, "light_world_transforms": lights})
    return rows, mounts


def test_body_matrix_is_transposed_rotation_with_translation_row():
    rng = np.random.default_rng(50)
    for _ in range(20):
        quaternion, position = _quaternion(rng), rng.uniform(-40, 40, 3)
        np.testing.assert_allclose(body_matrix([*position, *quaternion]),
                                   _row_matrix(_rotation_columns(quaternion), position), atol=1e-12)
    # A quarter turn about +Z carries the body +X axis to world +Y; row vectors multiply on the left.
    half = math.sqrt(0.5)
    np.testing.assert_allclose(np.array([1, 0, 0, 1]) @ body_matrix([1, 2, 3, 0, 0, half, half]), [1, 3, 3, 1],
                               atol=1e-12)
    with pytest.raises(ValueError):
        body_matrix([0, 0, 0, 0, 0, 0, 2])


def test_recorded_frame_composes_camera_mount_with_body():
    # capture_23efbbaab22f frame 24 (Scripted seed 1002 antenna flight), copied from its source row.
    frame = {"frame_id": 24, "camera_prim": CAMERA, "scene": {"inspector_prim": INSPECTOR}, **CONVENTIONS,
             "camera_calibration": CALIBRATION, "camera_in_body_transform": CAMERA_IN_BODY.tolist(),
             "body_world_pose_xyzw_gt": [17.936256408691406, -0.7867541909217834, -20.735248565673828,
                                         0.13877564668655396, 0.4292299747467041, -0.09693899005651474,
                                         0.8871899247169495],
             "camera_world_transform_gt": [
                 [0.29113987234158933, 0.942688314597586, 0.16302244095242197, 0.0],
                 [0.7347113424371616, -0.3294588917354934, 0.593005971260496, 0.0],
                 [0.6127289923180613, -0.052873246331044205, -0.7885224167994909, 0.0],
                 [17.69559444881906, -1.0745957034626175, -20.554837016839926, 1.0]]}
    pose = frame_pose({"frame": frame, "light_world_transforms": {}}, atol=1e-6)
    np.testing.assert_allclose(CAMERA_IN_BODY @ pose["body_world"], pose["camera_world"], atol=1e-7)


def test_flight_poses_return_recorded_world_matrices_and_lamp_mounts():
    rows, mounts = _flight(np.random.default_rng(51))
    for row, pose in zip(rows, flight_poses(rows), strict=True):
        frame = row["frame"]
        assert (pose["frame_id"], pose["camera_prim"], pose["inspector_prim"]) == (frame["frame_id"], CAMERA, INSPECTOR)
        assert pose["calibration"] == CALIBRATION
        np.testing.assert_allclose(pose["camera_world"], frame["camera_world_transform_gt"], atol=0)
        assert set(pose["lights"]) == set(LAMPS + FIXED_LIGHTS) and set(pose["lamps_in_body"]) == set(LAMPS)
        for path, mount in mounts.items():
            np.testing.assert_allclose(pose["lamps_in_body"][path], mount, atol=1e-9)
            np.testing.assert_allclose(pose["lights"][path], row["light_world_transforms"][path], atol=0)


def test_flight_poses_reject_a_lamp_that_moves_on_the_body():
    rows, mounts = _flight(np.random.default_rng(52))
    shift = np.eye(4)
    shift[3, :3] = (0, 0, 0.01)
    body = body_matrix(rows[3]["frame"]["body_world_pose_xyzw_gt"])
    rows[3]["light_world_transforms"][LAMPS[0]] = (shift @ mounts[LAMPS[0]] @ body).tolist()
    frame_pose(rows[3])  # One frame alone is self-consistent; only the flight reveals the moved lamp.
    with pytest.raises(ValueError, match="lamps moved"):
        flight_poses(rows)
    rows, _ = _flight(np.random.default_rng(52))
    del rows[2]["light_world_transforms"][LAMPS[1]]
    with pytest.raises(ValueError, match="lamp set differs"):
        flight_poses(rows)


def test_frame_pose_rejects_camera_off_its_mount_and_non_rigid_lights():
    rows, _ = _flight(np.random.default_rng(53), count=1)
    rows[0]["frame"]["camera_world_transform_gt"][3][0] += 1e-3
    with pytest.raises(ValueError, match="camera_in_body"):
        frame_pose(rows[0])
    rows, _ = _flight(np.random.default_rng(53), count=1)
    sun = rows[0]["light_world_transforms"][FIXED_LIGHTS[0]]
    rows[0]["light_world_transforms"][FIXED_LIGHTS[0]] = (np.diag([2, 2, 2, 1]) @ np.array(sun)).tolist()
    with pytest.raises(ValueError, match="rigid"):
        frame_pose(rows[0])


def test_frame_pose_refuses_other_recorded_conventions():
    for field, value in (("quaternion_order", "wxyz"), ("matrix_convention", "column vectors"),
                         ("matrix_convention", None)):
        rows, _ = _flight(np.random.default_rng(53), count=1)
        rows[0]["frame"][field] = value
        if value is None:
            del rows[0]["frame"][field]
        with pytest.raises(ValueError, match="expected xyzw quaternions"):
            frame_pose(rows[0])


def test_inspector_delta_moves_stage_geometry_to_the_frame_pose():
    rng = np.random.default_rng(54)
    stage_body = _row_matrix(_rotation_columns(_quaternion(rng)), (37.5, 0, 0))
    frame_body = body_matrix([*rng.uniform(-40, 40, 3), *_quaternion(rng)])
    local = np.c_[rng.uniform(-3, 3, (10, 3)), np.ones(10)]
    np.testing.assert_allclose((local @ stage_body) @ inspector_delta(frame_body, stage_body), local @ frame_body,
                               atol=1e-9)


def test_raster_calibration_overrides_only_the_near_plane():
    optics = raster_calibration(CALIBRATION, 1.0)
    assert optics["clipping_range"] == [0.10000000149011612, 1000000.0]
    assert {key: value for key, value in optics.items() if key not in ("clipping_range", "raster_clipping_override")} \
        == {key: value for key, value in CALIBRATION.items() if key != "clipping_range"}
    assert optics["raster_clipping_override"] == {
        "schema": "g3-raster-clipping-v1", "applies_to": ["Raster"], "requested_near_m": 0.1,
        "far_policy": "preserve_original",
        "stage_meters_per_unit": 1.0, "original_range_stage_units": [0.009999999776482582, 1000000.0],
        "effective_range_stage_units": [0.10000000149011612, 1000000.0]}
    assert CALIBRATION["clipping_range"] == [0.009999999776482582, 1000000.0]
    assert raster_calibration(CALIBRATION, 0.01, near_m=0.25)["clipping_range"] == [25.0, 1000000.0]
    for calibration, meters_per_unit, near_m in ((CALIBRATION, 0.0, 0.1), (CALIBRATION, math.nan, 0.1),
                                                 (CALIBRATION, 1.0, 2e6), (CALIBRATION, 1.0, 0.0),
                                                 ({**CALIBRATION, "clipping_range": [1.0, 0.5]}, 1.0, 0.1)):
        with pytest.raises(ValueError):
            raster_calibration(calibration, meters_per_unit, near_m)


def _usd_stage():
    """In-memory stage with the recorded camera, a stale Inspector root, its lamps and the fixed lights."""
    from pxr import Gf, Usd, UsdGeom, UsdLux

    stage = Usd.Stage.CreateInMemory()
    UsdGeom.Xform.Define(stage, INSPECTOR).AddTranslateOp().Set(Gf.Vec3d(37.5, 0, 0))
    UsdGeom.Camera.Define(stage, CAMERA)
    for path in LAMPS:
        UsdLux.SphereLight.Define(stage, path)
    for path in FIXED_LIGHTS:
        UsdLux.DistantLight.Define(stage, path)
    stage.SetEditTarget(stage.GetSessionLayer())
    return stage


def test_apply_pose_usd_matches_the_numpy_conventions():
    pytest.importorskip("pxr")
    from pxr import UsdGeom

    stage = _usd_stage()
    rows, _ = _flight(np.random.default_rng(55), count=3)
    for row in rows:
        pose = apply_pose_usd(stage, row)
        world = UsdGeom.XformCache().GetLocalToWorldTransform(stage.GetPrimAtPath(INSPECTOR))
        np.testing.assert_allclose(np.array(world), body_matrix(row["frame"]["body_world_pose_xyzw_gt"]), atol=1e-9)
        assert pose["frame_id"] == row["frame"]["frame_id"]
    assert stage.GetRootLayer().GetPropertyAtPath(f"{INSPECTOR}.xformOp:transform") is None


def test_apply_pose_usd_holds_the_composed_world_to_its_tight_tolerance(monkeypatch):
    pytest.importorskip("pxr")
    from pxr import UsdGeom

    # Recorded quaternions carry float32 precision: flight 1015 frame 74 had |q| - 1 = 2.8e-7, which unnormalized
    # moved the composed body by 1.04e-6. Gf now composes the normalized quaternion, as body_matrix does, so any norm
    # error frame_pose's 1e-5 data checks accept composes to the same body.
    for scale in (1 + 2.8e-7, 1 + 2e-6):
        rows, _ = _flight(np.random.default_rng(56), count=1)
        pose = rows[0]["frame"]["body_world_pose_xyzw_gt"]
        pose[3:] = [value * scale for value in pose[3:]]
        frame_pose(rows[0])
        stage = _usd_stage()
        apply_pose_usd(stage, rows[0])
        world = UsdGeom.XformCache().GetLocalToWorldTransform(stage.GetPrimAtPath(INSPECTOR))
        np.testing.assert_allclose(np.array(world), body_matrix(pose), atol=1e-9)
    # A composed mismatch is still refused: an expected body 1 mm off what Gf composes from the quaternion.
    from G2_benchmark.capture import pose_restore

    def shifted(row, **options):
        pose = frame_pose(row, **options)
        pose["body_world"] = pose["body_world"] + np.pad([[1e-3, 0, 0]], ((3, 0), (0, 1)))
        return pose

    monkeypatch.setattr(pose_restore, "frame_pose", shifted)
    rows, _ = _flight(np.random.default_rng(57), count=1)
    with pytest.raises(ValueError, match=f"Composed world matrix .*{INSPECTOR}$"):
        apply_pose_usd(_usd_stage(), rows[0])
