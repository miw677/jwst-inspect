"""Point the inspector and its floodlights at what its camera looks at: a body attitude whose camera boresight passes through a target point, and the pan and tilt of each lamp gimbal that put its beam axis on that point.

The lamp gimbal pans about the body Z axis and tilts about the panned body X axis, so a beam that rests along body +Y
points along (-sin(pan) cos(tilt), cos(pan) cos(tilt), sin(tilt)). The authored drive op value is the drive sign
recorded on the prim times the body angle, and every aimed lamp is checked against its composed emission direction.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
from pxr import Gf, Sdf, Usd, UsdGeom, UsdLux

BEAM_REST_BODY = np.array([0.0, 1.0, 0.0])


def look_rotation(forward: np.ndarray, up_hint: np.ndarray) -> np.ndarray:
    """The body-to-world rotation (columns are the body axes in world) whose +Y is forward and whose +Z leans toward the up hint."""
    y = np.asarray(forward, dtype=np.float64)
    y = y / np.linalg.norm(y)
    up = np.asarray(up_hint, dtype=np.float64)
    if abs(float(np.dot(up / np.linalg.norm(up), y))) > 0.999:
        up = np.array([1.0, 0.0, 0.0]) if abs(y[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
    x = np.cross(y, up)
    x /= np.linalg.norm(x)
    z = np.cross(x, y)
    return np.stack([x, y, z], axis=1)


def camera_on_target(body_position: np.ndarray, camera_offset_body: np.ndarray, target: np.ndarray, up_hint: np.ndarray, *, iterations: int = 8) -> np.ndarray:
    """The attitude whose camera boresight, from the camera mount rather than the body origin, passes through the target point."""
    rotation = look_rotation(np.asarray(target) - np.asarray(body_position), up_hint)
    for _ in range(iterations):
        eye = np.asarray(body_position) + rotation @ np.asarray(camera_offset_body)
        rotation = look_rotation(np.asarray(target) - eye, up_hint)
    return rotation


def pan_tilt_for(direction_body: np.ndarray) -> tuple[float, float]:
    """Pan and tilt, in radians, that turn the resting beam onto a body-frame direction."""
    d = np.asarray(direction_body, dtype=np.float64)
    d = d / np.linalg.norm(d)
    return math.atan2(-d[0], d[1]), math.asin(max(-1.0, min(1.0, float(d[2]))))


def beam_direction(pan: float, tilt: float) -> np.ndarray:
    """The body-frame beam direction a pan and tilt give."""
    return np.array([-math.sin(pan) * math.cos(tilt), math.cos(pan) * math.cos(tilt), math.sin(tilt)])


def quat_from_rotation(rotation: np.ndarray) -> Gf.Quatd:
    """A USD quaternion for a body-to-world rotation given column-wise (USD rows are the transposed body axes)."""
    matrix = Gf.Matrix3d(*[float(v) for v in np.asarray(rotation).T.reshape(-1)])
    return Gf.Matrix4d(matrix, Gf.Vec3d(0.0, 0.0, 0.0)).ExtractRotationQuat()


def lamp_gimbals(stage: Usd.Stage, inspector_path: str) -> list[dict[str, Any]]:
    """Every floodlight under the inspector with its pan and tilt prims, pivot, drive ops, signs and limits as the asset records them."""
    gimbals = []
    for prim in Usd.PrimRange(stage.GetPrimAtPath(inspector_path)):
        if not prim.HasAPI(UsdLux.LightAPI) or not prim.GetAttribute("inspector:lamp"):
            continue
        tilt = prim.GetParent()
        pan = tilt.GetParent()
        record = {"lamp": str(prim.GetAttribute("inspector:lamp").Get()), "light": str(prim.GetPath()), "pan_prim": str(pan.GetPath()), "tilt_prim": str(tilt.GetPath())}
        for key, joint in (("pan", pan), ("tilt", tilt)):
            if joint.GetAttribute("inspector:articulation").Get() != key:
                raise ValueError(f"{joint.GetPath()} is not the lamp's {key} articulation")
            record[f"{key}_op"] = str(joint.GetAttribute("inspector:driveOp").Get())
            record[f"{key}_sign"] = float(joint.GetAttribute("inspector:driveSign").Get())
            record[f"{key}_limits_rad"] = [float(v) for v in joint.GetAttribute("inspector:driveLimitsRad").Get()]
        record["pivot_body_m"] = [float(v) for v in pan.GetAttribute("inspector:pivotBodyM").Get()]
        gimbals.append(record)
    if not gimbals:
        raise ValueError(f"no floodlight gimbals under {inspector_path}")
    return gimbals


def aim_solution(gimbals: list[dict[str, Any]], body_position: np.ndarray, rotation: np.ndarray, target: np.ndarray) -> list[dict[str, Any]]:
    """Pan and tilt of every lamp that put its beam axis through the target point, refused outside the drive limits."""
    out = []
    for gimbal in gimbals:
        pivot_world = np.asarray(body_position) + rotation @ np.asarray(gimbal["pivot_body_m"])
        direction_body = rotation.T @ (np.asarray(target) - pivot_world)
        pan, tilt = pan_tilt_for(direction_body)
        for key, value in (("pan", pan), ("tilt", tilt)):
            lo, hi = gimbal[f"{key}_limits_rad"]
            if not lo <= value <= hi:
                raise ValueError(f"lamp {gimbal['lamp']} needs {key} {math.degrees(value):.2f} deg outside its limits {math.degrees(lo):.1f} to {math.degrees(hi):.1f}")
        out.append({**gimbal, "pan_rad": pan, "tilt_rad": tilt, "pan_op_value_deg": gimbal["pan_sign"] * math.degrees(pan), "tilt_op_value_deg": gimbal["tilt_sign"] * math.degrees(tilt), "range_m": float(np.linalg.norm(np.asarray(target) - pivot_world))})
    return out


def author_pose(stage: Usd.Stage, inspector_path: str, body_position: np.ndarray, rotation: np.ndarray, aims: list[dict[str, Any]], *, orient_op: str | None = None) -> None:
    """Write the inspector's translate and orient and every lamp's pan and tilt into the current edit target.

    With no orient op named, the op order is rewritten to translate then orient. Naming one writes the values only, for a
    layer whose op order is authored once outside the variants that carry the poses.
    """
    prim = stage.GetPrimAtPath(inspector_path)
    if orient_op is None:
        inspector = UsdGeom.Xformable(prim)
        inspector.ClearXformOpOrder()
        inspector.AddTranslateOp(UsdGeom.XformOp.PrecisionDouble).Set(Gf.Vec3d(*[float(v) for v in body_position]))
        inspector.AddOrientOp(UsdGeom.XformOp.PrecisionDouble).Set(quat_from_rotation(rotation))
    else:
        (prim.GetAttribute("xformOp:translate") or prim.CreateAttribute("xformOp:translate", Sdf.ValueTypeNames.Double3)).Set(Gf.Vec3d(*[float(v) for v in body_position]))
        (prim.GetAttribute(orient_op) or prim.CreateAttribute(orient_op, Sdf.ValueTypeNames.Quatd)).Set(quat_from_rotation(rotation))
    for aim in aims:
        for key in ("pan", "tilt"):
            prim = stage.GetPrimAtPath(aim[f"{key}_prim"])
            attribute = prim.GetAttribute(aim[f"{key}_op"]) or prim.CreateAttribute(aim[f"{key}_op"], Sdf.ValueTypeNames.Double)
            attribute.Set(float(aim[f"{key}_op_value_deg"]))


def verify_aim(stage: Usd.Stage, aims: list[dict[str, Any]], target: np.ndarray, camera_prim: str | None = None, camera_eye: np.ndarray | None = None) -> list[dict[str, Any]]:
    """Each lamp's composed emission direction against the direction to the target, in degrees."""
    cache = UsdGeom.XformCache(Usd.TimeCode.Default())
    rows = []
    for aim in aims:
        matrix = cache.GetLocalToWorldTransform(stage.GetPrimAtPath(aim["light"]))
        emitted = np.asarray(matrix.TransformDir(Gf.Vec3d(0.0, 0.0, -1.0)), dtype=np.float64)
        origin = np.asarray(matrix.ExtractTranslation(), dtype=np.float64)
        toward = np.asarray(target) - origin
        error = math.degrees(math.acos(max(-1.0, min(1.0, float(np.dot(emitted / np.linalg.norm(emitted), toward / np.linalg.norm(toward)))))))
        rows.append({"lamp": aim["lamp"], "error_deg": error, "range_m": float(np.linalg.norm(toward)), "pan_deg": math.degrees(aim["pan_rad"]), "tilt_deg": math.degrees(aim["tilt_rad"])})
    return rows


def verify_camera(stage: Usd.Stage, inspector_path: str, mount: dict[str, Any], target: np.ndarray) -> dict[str, Any]:
    """The composed camera mount position and boresight against the target point: the angle off the boresight in degrees and the eye in world."""
    matrix = UsdGeom.XformCache(Usd.TimeCode.Default()).GetLocalToWorldTransform(stage.GetPrimAtPath(inspector_path))
    eye = np.asarray(matrix.Transform(Gf.Vec3d(*[float(v) for v in mount["position_body_m"]])), dtype=np.float64)
    axis = np.asarray(matrix.TransformDir(Gf.Vec3d(*[float(v) for v in mount["optical_axis_body"]])), dtype=np.float64)
    up = np.asarray(matrix.TransformDir(Gf.Vec3d(*[float(v) for v in mount["up_body"]])), dtype=np.float64)
    toward = np.asarray(target) - eye
    error = math.degrees(math.acos(max(-1.0, min(1.0, float(np.dot(axis / np.linalg.norm(axis), toward / np.linalg.norm(toward)))))))
    return {"mount": mount["name"], "eye": eye.tolist(), "boresight": (axis / np.linalg.norm(axis)).tolist(), "up": (up / np.linalg.norm(up)).tolist(), "boresight_error_deg": error, "range_m": float(np.linalg.norm(toward))}
