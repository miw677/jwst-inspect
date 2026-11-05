"""Lamp and camera aiming, capture modes and the raster lane's spot calibration lookup, on synthetic inputs whose answers are known in closed form."""

from __future__ import annotations

import json
import math

import numpy as np
import pytest
from pxr import Gf, Sdf, Usd, UsdGeom, UsdLux

from observatory import inspector_aim as ia
from observatory import inspector_exposure as ie
from programs import nvdiffrast_capture as nvdr


def _gimbal_stage(pivots: dict[str, tuple[float, float, float]], tilt_sign: float) -> Usd.Stage:
    stage = Usd.Stage.CreateInMemory()
    UsdGeom.Xform.Define(stage, "/World")
    UsdGeom.Xform.Define(stage, "/World/Inspector")
    for name, pivot in pivots.items():
        pan = UsdGeom.Xform.Define(stage, f"/World/Inspector/{name}/Pan")
        pan.AddTranslateOp().Set(Gf.Vec3d(*pivot))
        pan.AddRotateZOp(opSuffix="pan").Set(0.0)
        for key, value in (("inspector:articulation", "pan"), ("inspector:driveOp", "xformOp:rotateZ:pan")):
            pan.GetPrim().CreateAttribute(key, Sdf.ValueTypeNames.Token).Set(value)
        pan.GetPrim().CreateAttribute("inspector:driveSign", Sdf.ValueTypeNames.Double).Set(1.0)
        pan.GetPrim().CreateAttribute("inspector:driveLimitsRad", Sdf.ValueTypeNames.Double2).Set(Gf.Vec2d(-math.radians(170), math.radians(170)))
        pan.GetPrim().CreateAttribute("inspector:pivotBodyM", Sdf.ValueTypeNames.Double3).Set(Gf.Vec3d(*pivot))
        tilt = UsdGeom.Xform.Define(stage, f"/World/Inspector/{name}/Pan/Tilt")
        # a negative drive sign is a joint frame turned half a revolution about Z, so the drive axis is body -X
        if tilt_sign < 0:
            tilt.AddRotateZOp(opSuffix="frame").Set(180.0)
        tilt.AddRotateXOp(opSuffix="tilt").Set(0.0)
        for key, value in (("inspector:articulation", "tilt"), ("inspector:driveOp", "xformOp:rotateX:tilt")):
            tilt.GetPrim().CreateAttribute(key, Sdf.ValueTypeNames.Token).Set(value)
        tilt.GetPrim().CreateAttribute("inspector:driveSign", Sdf.ValueTypeNames.Double).Set(tilt_sign)
        tilt.GetPrim().CreateAttribute("inspector:driveLimitsRad", Sdf.ValueTypeNames.Double2).Set(Gf.Vec2d(-math.radians(90), math.radians(90)))
        light = UsdLux.SphereLight.Define(stage, f"/World/Inspector/{name}/Pan/Tilt/Light")
        # rest the -Z emission along body +Y in either joint frame
        light.AddRotateXOp().Set(90.0 if tilt_sign > 0 else -90.0)
        light.GetPrim().CreateAttribute("inspector:lamp", Sdf.ValueTypeNames.String).Set(name)
    return stage


def test_pan_tilt_round_trip():
    rng = np.random.default_rng(50)
    for _ in range(64):
        d = rng.normal(size=3)
        d[1] = abs(d[1]) + 0.1
        pan, tilt = ia.pan_tilt_for(d)
        assert np.allclose(ia.beam_direction(pan, tilt), d / np.linalg.norm(d), atol=1e-12)


def test_camera_on_target_puts_boresight_through_target():
    position, offset, target = np.array([30.0, -12.0, 8.0]), np.array([-0.312, 0.2745, 0.025]), np.array([-4.0, 1.0, 5.0])
    rotation = ia.camera_on_target(position, offset, target, np.array([0.0, 0.0, 1.0]))
    assert np.allclose(rotation.T @ rotation, np.eye(3), atol=1e-12) and np.linalg.det(rotation) == pytest.approx(1.0)
    eye = position + rotation @ offset
    assert np.dot(rotation[:, 1], (target - eye) / np.linalg.norm(target - eye)) == pytest.approx(1.0, abs=1e-12)


@pytest.mark.parametrize("tilt_sign", [1.0, -1.0])
def test_aim_author_verify_on_composed_stage(tilt_sign):
    stage = _gimbal_stage({"Left": (-0.7, 0.0, 1.1), "Right": (0.7, 0.0, -1.1)}, tilt_sign)
    gimbals = ia.lamp_gimbals(stage, "/World/Inspector")
    position, target = np.array([20.0, -25.0, 10.0]), np.array([0.0, 0.0, 0.0])
    rotation = ia.camera_on_target(position, np.zeros(3), target, np.array([0.0, 0.0, 1.0]))
    aims = ia.aim_solution(gimbals, position, rotation, target)
    ia.author_pose(stage, "/World/Inspector", position, rotation, aims)
    assert max(row["error_deg"] for row in ia.verify_aim(stage, aims, target)) < 1e-5


def test_aim_refuses_outside_limits():
    stage = _gimbal_stage({"Left": (0.0, 0.0, 0.0)}, 1.0)
    gimbals = ia.lamp_gimbals(stage, "/World/Inspector")
    with pytest.raises(ValueError, match="outside its limits"):
        ia.aim_solution(gimbals, np.zeros(3), np.eye(3), np.array([0.0, -10.0, 0.0]))


def test_orient_op_values_only_keep_layer_op_order():
    stage = _gimbal_stage({"Left": (0.0, 0.0, 0.0)}, 1.0)
    prim = stage.GetPrimAtPath("/World/Inspector")
    prim.CreateAttribute("xformOpOrder", Sdf.ValueTypeNames.TokenArray, variability=Sdf.VariabilityUniform).Set(["xformOp:translate", "xformOp:orient:aim"])
    rotation = ia.look_rotation(np.array([1.0, 0.0, 0.0]), np.array([0.0, 0.0, 1.0]))
    ia.author_pose(stage, "/World/Inspector", np.array([1.0, 2.0, 3.0]), rotation, [], orient_op="xformOp:orient:aim")
    matrix = UsdGeom.Xformable(prim).ComputeLocalToWorldTransform(0)
    assert np.allclose(np.asarray(matrix.TransformDir(Gf.Vec3d(0, 1, 0))), [1.0, 0.0, 0.0], atol=1e-9)
    assert np.allclose(np.asarray(matrix.ExtractTranslation()), [1.0, 2.0, 3.0])


def test_equivalent_time_and_hdr_merge():
    assert ie.equivalent_time(0.005, 8.0, 1.6) == pytest.approx(0.005 * (1.6 / 8.0) ** 2)
    assert ie.exposure_value(1.0, 1.0, 100.0) == pytest.approx(0.0)
    radiance = np.array([0.001, 0.01, 0.1, 0.9, 10.0])
    gains = [1.0, 16.0, 256.0]
    frames = [np.clip(radiance * g, 0.0, 1.0) for g in gains]
    merged = ie.hdr_merge(frames, gains, clip=1.0, floor=0.0, xp=np)
    assert np.allclose(merged[:4], radiance[:4], rtol=1e-12)
    assert np.isnan(merged[4])


def test_spot_calibration_match_and_refusal(tmp_path):
    record = {"schema": "rtx-spot-calibration-v1", "entries": [{"cone_deg": 22.0, "softness": 0.3, "color_temperature_k": 4000.0, "authored_color": [1.0, 1.0, 1.0], "rendered_rgb": [1.0, 1.0, 1.0], "cd_per_lm": 0.957, "profile_deg": [0.0, 10.0, 22.0], "profile_rel": [1.0, 1.0, 0.0]}]}
    path = tmp_path / "cal.json"
    path.write_text(json.dumps(record), encoding="utf-8")
    loaded = nvdr.load_spot_calibration(str(path))
    light = {"prim": "/L", "cone_deg": 22.0, "softness": 0.30000001192092896, "color_temperature_k": 4000.0, "color": [1.0, 1.0, 1.0]}
    assert nvdr.match_spot_calibration(loaded, light)["cd_per_lm"] == pytest.approx(0.957)
    with pytest.raises(RuntimeError, match="no RTX calibration"):
        nvdr.match_spot_calibration(loaded, {**light, "cone_deg": 8.0})
    with pytest.raises(RuntimeError, match="no RTX calibration"):
        nvdr.match_spot_calibration(loaded, {**light, "color_temperature_k": 5700.0})
    with pytest.raises(RuntimeError, match="names no calibration"):
        nvdr.load_spot_calibration("")
