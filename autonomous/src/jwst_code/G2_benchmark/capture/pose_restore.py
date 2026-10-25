"""Recover a captured frame's camera, Inspector body and light poses, and the Raster camera optics.

Matrices follow USD: row vectors, translation in row 3, camera looking down -Z with +Y up. A body pose is
[x, y, z, qx, qy, qz, qw] in stage units. Poses compose as the live capture composed them:
camera_world = camera_in_body @ body_world, and each Inspector lamp is a fixed mount @ body_world.
Light matrices are used as recorded in the source row; nothing here infers a look-at or moves the orbit.
"""
from __future__ import annotations

import math

import numpy as np

from autonomous.environment.flight_math import camera_world_transform


# Conventions every captured frame record states; a frame that states others is refused, not reinterpreted.
QUATERNION_ORDER = "xyzw"
MATRIX_CONVENTION = "USD row vectors; translation in row 3; camera -Z forward, +Y up"
# Matrices authored on a USD stage compose back exactly; only Gf's unnormalized body quaternion (~2e-7) differs.
COMPOSED_ATOL = 1e-6
RASTER_CLIPPING_SCHEMA = "g3-raster-clipping-v1"


# ========================================================================================================
# FRAME POSES: BODY MATRIX, PER-FRAME POSE AND WHOLE-FLIGHT LAMP RIGIDITY
# ========================================================================================================
def body_matrix(pose_xyzw) -> np.ndarray:
    """Return the row-vector body-to-world matrix of one XYZW pose: R(q)^T in [:3, :3], xyz in row 3.

    The rotation comes from the flight core's camera composition, so it is the same math that placed the camera and
    lamps during capture.
    """
    return camera_world_transform(pose_xyzw, np.eye(4)).T


def frame_pose(row: dict, *, atol: float = 1e-5, lamps_in_body: dict | None = None) -> dict:
    """Read one frames.jsonl row into world matrices after checking that camera and lamps ride on the body.

    Returns frame_id, camera_prim, inspector_prim, camera_world, body_world, lights {path: 4x4 world} for every
    recorded light, lamps_in_body {path: 4x4 mount} for lights under the Inspector, and the recorded RT/PT camera
    calibration. With lamps_in_body from an earlier frame, each lamp must still sit on that mount.
    """
    frame = row["frame"]
    where = f"frame {frame['frame_id']}"
    if frame.get("quaternion_order") != QUATERNION_ORDER or frame.get("matrix_convention") != MATRIX_CONVENTION:
        raise ValueError(f"{where}: expected {QUATERNION_ORDER} quaternions and '{MATRIX_CONVENTION}' matrices")
    body_world = body_matrix(frame["body_world_pose_xyzw_gt"])
    camera_world = _rigid(frame["camera_world_transform_gt"], f"{where} camera_world_transform_gt", atol)
    camera_in_body = _rigid(frame["camera_in_body_transform"], f"{where} camera_in_body_transform", atol)
    if not np.allclose(camera_in_body @ body_world, camera_world, atol=atol, rtol=0):
        raise ValueError(f"{where}: camera world matrix is not camera_in_body @ body_world")

    lights = {path: _rigid(matrix, f"{where} light {path}", atol)
              for path, matrix in row["light_world_transforms"].items()}
    inspector = frame["scene"]["inspector_prim"]
    world_to_body = np.linalg.inv(body_world)
    mounts = {path: matrix @ world_to_body for path, matrix in lights.items() if path.startswith(inspector + "/")}
    if lamps_in_body is not None:
        if set(lamps_in_body) != set(mounts):
            raise ValueError(f"{where}: Inspector lamp set differs from the first frame")
        if any(not np.allclose(lamps_in_body[path] @ body_world, lights[path], atol=atol, rtol=0) for path in mounts):
            raise ValueError(f"{where}: Inspector lamps moved relative to the body")
    return {"frame_id": frame["frame_id"], "camera_prim": frame["camera_prim"], "inspector_prim": inspector,
            "camera_world": camera_world, "body_world": body_world, "lights": lights, "lamps_in_body": mounts,
            "calibration": frame["camera_calibration"]}


def flight_poses(rows: list[dict], *, atol: float = 1e-5) -> list[dict]:
    """Return frame_pose for every row of one flight, holding each lamp to the first frame's body mount."""
    first = frame_pose(rows[0], atol=atol)
    return [first, *(frame_pose(row, atol=atol, lamps_in_body=first["lamps_in_body"]) for row in rows[1:])]


def inspector_delta(body_world: np.ndarray, body_world_in_stage: np.ndarray) -> np.ndarray:
    """Return the row-vector transform that moves stage-world Inspector geometry to this frame's body pose.

    body_world_in_stage is the Inspector root's world matrix in the opened stage (stale in a flattened source scene);
    a stage-world point p lands at p @ inv(body_world_in_stage) @ body_world.
    """
    stage_matrix = _rigid(body_world_in_stage, "stage Inspector matrix", 1e-6)
    return np.linalg.inv(stage_matrix) @ _rigid(body_world, "frame body matrix", 1e-6)


# ========================================================================================================
# RASTER CAMERA: NEAR-PLANE OVERRIDE
# ========================================================================================================
def raster_calibration(calibration: dict, meters_per_unit: float, near_m: float = 0.1) -> dict:
    """Return the recorded optics with the Raster near plane, keeping the far plane and every other field.

    The near plane is stored in stage units at float32 precision, as a USD camera stores clipping. RT/PT keep the
    recorded range; 'raster_clipping_override' records what changed and that it applies to Raster only.
    """
    original = [float(value) for value in calibration["clipping_range"]]
    if (not math.isfinite(meters_per_unit) or meters_per_unit <= 0 or not math.isfinite(near_m) or near_m <= 0
            or len(original) != 2 or not all(math.isfinite(value) for value in original)
            or not 0 < original[0] < original[1] or near_m >= original[1] * meters_per_unit):
        raise ValueError("Invalid recorded clipping range, stage metre scale or Raster near plane")
    effective = [float(np.float32(near_m / meters_per_unit)), original[1]]
    return {**calibration, "clipping_range": effective, "raster_clipping_override": {
        "schema": RASTER_CLIPPING_SCHEMA, "applies_to": ["Raster"], "requested_near_m": near_m,
        "far_policy": "preserve_original", "stage_meters_per_unit": meters_per_unit,
        "original_range_stage_units": original, "effective_range_stage_units": effective,
    }}


# ========================================================================================================
# USD PARITY: AUTHOR ONE FRAME'S POSES ON AN OPENED STAGE
# ========================================================================================================
def apply_pose_usd(stage, row: dict, *, atol: float = 1e-5) -> dict:
    """Author one frame's camera, body and light poses on the stage's edit target and check the composed result.

    For single-frame USD debugging and RTX parity checks; open the source scene with an anonymous session layer as
    the edit target so the source file is never changed. atol applies to the recorded-data checks of frame_pose; the
    composed world matrices must match to COMPOSED_ATOL. The body is authored from its quaternion through Gf, so that
    check also proves that body_matrix matches USD's rotation convention. The quaternion is normalized first, as
    body_matrix and PhysX's rendered body are: recorded quaternions carry float32 precision (|q| - 1 up to about 3e-7
    in real flights), which unnormalized would move rotation entries by about 1e-6. Camera clipping is left unchanged.
    """
    from pxr import Gf, UsdGeom

    pose = frame_pose(row, atol=atol)
    camera = UsdGeom.Xformable(stage.GetPrimAtPath(pose["camera_prim"]))
    body = UsdGeom.Xformable(stage.GetPrimAtPath(pose["inspector_prim"]))
    if not camera or not body:
        raise ValueError("Recorded camera or Inspector prim is missing from the stage")
    camera.MakeMatrixXform().Set(Gf.Matrix4d(*pose["camera_world"].flatten().tolist()))
    camera.SetResetXformStack(True)
    x, y, z, qx, qy, qz, qw = (float(value) for value in row["frame"]["body_world_pose_xyzw_gt"])
    transform = Gf.Matrix4d(1)
    transform.SetRotate(Gf.Quatd(qw, Gf.Vec3d(qx, qy, qz)).GetNormalized())
    transform.SetTranslateOnly(Gf.Vec3d(x, y, z))
    body.MakeMatrixXform().Set(transform)
    body.SetResetXformStack(True)
    for path, matrix in pose["lights"].items():
        light = UsdGeom.Xformable(stage.GetPrimAtPath(path))
        if not light:
            raise ValueError(f"Recorded light is missing from the stage: {path}")
        light.MakeMatrixXform().Set(Gf.Matrix4d(*matrix.flatten().tolist()))
        light.SetResetXformStack(True)

    cache = UsdGeom.XformCache()
    expected = {pose["camera_prim"]: pose["camera_world"], pose["inspector_prim"]: pose["body_world"],
                **pose["lights"]}
    for path, matrix in expected.items():
        if not np.allclose(np.array(cache.GetLocalToWorldTransform(stage.GetPrimAtPath(path))), matrix,
                           atol=COMPOSED_ATOL, rtol=0):
            raise ValueError(f"Composed world matrix disagrees with the recorded pose: {path}")
    return pose


# ========================================================================================================
# HELPERS: RIGID-TRANSFORM CHECK
# ========================================================================================================
def _rigid(matrix, name: str, atol: float) -> np.ndarray:
    """Require a finite row-vector rigid transform: orthonormal right-handed rotation, last column (0, 0, 0, 1)."""
    values = np.asarray(matrix, dtype=np.float64)
    if values.shape != (4, 4) or not np.isfinite(values).all():
        raise ValueError(f"{name} must be a finite 4x4 matrix")
    rotation = values[:3, :3]
    if (not np.allclose(values[:, 3], (0, 0, 0, 1), atol=atol, rtol=0)
            or not np.allclose(rotation @ rotation.T, np.eye(3), atol=atol, rtol=0) or np.linalg.det(rotation) <= 0):
        raise ValueError(f"{name} is not a rigid row-vector transform")
    return values
