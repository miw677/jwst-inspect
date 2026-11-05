#!/usr/bin/env python
"""Attitude gates through PhysX with the calibrated inertia tensor: centred force, force-couple torque, and torque-free momentum.

Three measured phases inside one Kit session on the flight stage:
  force    a constant force through the centre of mass must change velocity by F dt / m and leave the body unrotated.
  couple   an equal-and-opposite force pair must spin the body at the analytic rate about the commanded principal axis
           while the net velocity change stays zero; the couple uses only the force interface the episode program proved.
  freespin a torque-free tumble with gyroscopic forces enabled must conserve the inertial angular momentum built from
           the calibrated principal inertia and the read-back attitude.

The body carries the mission-frame calibration's mass and principal inertia, so these gates exercise the same numbers
the wheel-and-slew study integrates on the host.
"""

from __future__ import annotations

import argparse
import datetime as dt
import getpass
import os
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

from programs import kit_app
from programs.scripted_episode import sha256_file, write_json

REPORT_SCHEMA = "attitude_suite_v1"


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--scene", type=Path, required=True)
    parser.add_argument("--contract", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--steps", type=int, default=int(os.environ.get("DT_AT_STEPS", "600")))
    parser.add_argument("--dt-s", type=float, default=float(os.environ.get("DT_AT_DT_S", str(1.0 / 60.0))))
    parser.add_argument("--body-prim", default="/World/AttitudeBody")
    parser.add_argument("--mass-kg", type=float, required=True, help="calibrated observatory mass")
    parser.add_argument("--diagonal-inertia", required=True, help="comma-separated principal moments in kg m^2")
    parser.add_argument("--principal-quat", required=True, help="comma-separated scalar-first principal-axis quaternion")
    parser.add_argument("--spawn-offset-m", type=float, default=float(os.environ.get("DT_AT_SPAWN_OFFSET_M", "80.0")))
    parser.add_argument("--force-n", type=float, default=float(os.environ.get("DT_AT_FORCE_N", "50.0")))
    parser.add_argument("--couple-force-n", type=float, default=float(os.environ.get("DT_AT_COUPLE_FORCE_N", "25.0")))
    parser.add_argument("--couple-arm-m", type=float, default=float(os.environ.get("DT_AT_COUPLE_ARM_M", "3.0")))
    parser.add_argument("--omega0-deg-s", default=os.environ.get("DT_AT_OMEGA0_DEG_S", "1.0,0.4,-0.7"), help="initial torque-free tumble rate")
    parser.add_argument("--dv-tolerance-fraction", type=float, default=float(os.environ.get("DT_AT_DV_TOL_FRACTION", "1e-3")))
    parser.add_argument("--spin-tolerance-rad-s", type=float, default=float(os.environ.get("DT_AT_SPIN_TOL_RAD_S", "1e-6")))
    parser.add_argument("--alpha-tolerance-fraction", type=float, default=float(os.environ.get("DT_AT_ALPHA_TOL_FRACTION", "5e-3")))
    parser.add_argument("--momentum-tolerance-fraction", type=float, default=float(os.environ.get("DT_AT_MOMENTUM_TOL_FRACTION", "1e-3")))
    parser.add_argument("--trace-every", type=int, default=int(os.environ.get("DT_AT_TRACE_EVERY", "100")))
    parser.add_argument("--scene-steps-per-second", type=int, default=int(os.environ.get("DT_AT_SCENE_STEPS_PER_SECOND", "0")), help="declare this physics rate on the session's physics scenes; 0 leaves the scene as authored")
    parser.add_argument("--executed-by", default=getpass.getuser())
    return parser


def author_attitude_stage(session_path: Path, scene: Path, *, body_prim: str, mass_kg: float, diagonal_inertia: np.ndarray, principal_quat: np.ndarray, spawn: np.ndarray, omega0_deg_s: np.ndarray, steps_per_second: int = 0) -> Any:
    """Session stage with a dynamic body carrying the calibrated mass, principal inertia, and gyroscopic forces enabled; a positive steps_per_second declares that rate on every active physics scene."""
    from pxr import Gf, PhysxSchema, Usd, UsdGeom, UsdPhysics

    source = Usd.Stage.Open(str(scene))
    if source is None:
        raise FileNotFoundError(f"stage did not open: {scene}")
    session_path.parent.mkdir(parents=True, exist_ok=True)
    stage = Usd.Stage.CreateNew(str(session_path))
    stage.GetRootLayer().subLayerPaths.append(str(scene.resolve()))
    UsdGeom.SetStageUpAxis(stage, UsdGeom.GetStageUpAxis(source))
    UsdGeom.SetStageMetersPerUnit(stage, UsdGeom.GetStageMetersPerUnit(source))
    stage.SetDefaultPrim(stage.GetPrimAtPath(source.GetDefaultPrim().GetPath()))
    body = UsdGeom.Xform.Define(stage, body_prim)
    UsdGeom.XformCommonAPI(body.GetPrim()).SetTranslate(tuple(float(v) for v in spawn))
    rigid = UsdPhysics.RigidBodyAPI.Apply(body.GetPrim())
    # USD physics angular velocity is authored in degrees per second.
    rigid.CreateAngularVelocityAttr().Set(Gf.Vec3f(*[float(v) for v in omega0_deg_s]))
    mass_api = UsdPhysics.MassAPI.Apply(body.GetPrim())
    mass_api.CreateMassAttr().Set(float(mass_kg))
    mass_api.CreateDiagonalInertiaAttr().Set(Gf.Vec3f(*[float(v) for v in diagonal_inertia]))
    mass_api.CreatePrincipalAxesAttr().Set(Gf.Quatf(float(principal_quat[0]), Gf.Vec3f(*[float(v) for v in principal_quat[1:]])))
    shape = UsdGeom.Sphere.Define(stage, f"{body_prim}/Collider")
    shape.GetRadiusAttr().Set(0.5)
    UsdPhysics.CollisionAPI.Apply(shape.GetPrim()).CreateCollisionEnabledAttr().Set(True)
    physx_body = PhysxSchema.PhysxRigidBodyAPI.Apply(body.GetPrim())
    physx_body.CreateEnableGyroscopicForcesAttr().Set(True)
    physx_body.CreateAngularDampingAttr().Set(0.0)
    physx_body.CreateLinearDampingAttr().Set(0.0)
    scenes = []
    if steps_per_second > 0:
        for prim in stage.Traverse():
            if prim.IsA(UsdPhysics.Scene):
                PhysxSchema.PhysxSceneAPI.Apply(prim).CreateTimeStepsPerSecondAttr().Set(int(steps_per_second))
                scenes.append(str(prim.GetPath()))
        if not scenes:
            raise RuntimeError(f"no active physics scene in {scene} to declare {steps_per_second} steps per second on")
    stage.GetRootLayer().Save()
    print(f"[AT author] scene_steps_per_second={steps_per_second or 'as authored'} physics_scenes={scenes or 'unchanged'}", flush=True)
    print(f"[AT author] session={session_path.name} body={body_prim} mass_kg={mass_kg} inertia={diagonal_inertia.tolist()} principal_quat={[round(float(v), 5) for v in principal_quat]} omega0_deg_s={omega0_deg_s.tolist()} gyroscopic=True damping=0", flush=True)
    return stage


def read_full_state(physx: Any, stage: Any, body_prim: str) -> dict[str, np.ndarray]:
    """Position and rotation from the PhysX readback, linear and angular velocity from the USD attributes PhysX writes."""
    transform = physx.get_rigidbody_transformation(body_prim)
    if not transform.get("ret_val"):
        raise RuntimeError(f"PhysX holds no rigid body at {body_prim}")
    prim = stage.GetPrimAtPath(body_prim)
    velocity = prim.GetAttribute("physics:velocity").Get()
    angular = prim.GetAttribute("physics:angularVelocity").Get()
    if velocity is None or angular is None:
        raise RuntimeError("velocity attributes not written back to USD; updateVelocitiesToUsd is not effective")
    rotation = transform.get("rotation")
    if rotation is None:
        raise RuntimeError(f"get_rigidbody_transformation returned no rotation field; keys={sorted(transform)}")
    # The readback quaternion arrives x, y, z, w; reorder to scalar-first.
    quat = np.array([float(rotation[3]), float(rotation[0]), float(rotation[1]), float(rotation[2])])
    return {
        "position": np.asarray(transform["position"], float),
        "quat_wxyz": quat / np.linalg.norm(quat),
        "velocity": np.asarray([velocity[0], velocity[1], velocity[2]], float),
        "omega_rad_s": np.radians(np.asarray([angular[0], angular[1], angular[2]], float)),
    }


def rotation_matrix(quat_wxyz: np.ndarray) -> np.ndarray:
    w, x, y, z = quat_wxyz
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
    ])


def angular_momentum(state: dict[str, np.ndarray], inertia_world_fn) -> np.ndarray:
    """Inertial angular momentum L = R I_body R^T omega using the calibrated principal inertia."""
    return inertia_world_fn(state["quat_wxyz"]) @ state["omega_rad_s"]


def run_phase(sim: Any, physx: Any, stage: Any, args: argparse.Namespace, *, label: str, steps: int, forces, stage_id: int, body_path_int: int, t0_s: float) -> dict[str, Any]:
    """Step the simulation applying per-step world-space (force, point) pairs, recording the full state trace."""
    import carb

    trace = []
    state = read_full_state(physx, stage, args.body_prim)
    start = {k: v.copy() for k, v in state.items()}
    started = time.perf_counter()
    print(f"[AT {label}] steps={steps} dt_s={args.dt_s:.5f} start_v={[round(float(v), 5) for v in state['velocity']]} start_omega_rad_s={[round(float(v), 6) for v in state['omega_rad_s']]}", flush=True)
    for step in range(1, steps + 1):
        for force, point in forces(state):
            sim.apply_force_at_pos(stage_id, body_path_int, carb.Float3(*[float(v) for v in force]), carb.Float3(*[float(v) for v in point]), "Force")
        sim.simulate(args.dt_s, t0_s + step * args.dt_s)
        sim.fetch_results()
        state = read_full_state(physx, stage, args.body_prim)
        if step % args.trace_every == 0 or step == steps:
            trace.append({"step": step, "t_s": step * args.dt_s, "position": state["position"].tolist(), "quat_wxyz": state["quat_wxyz"].tolist(), "velocity": state["velocity"].tolist(), "omega_rad_s": state["omega_rad_s"].tolist()})
            print(f"[AT {label}] step={step}/{steps} v={[round(float(v), 5) for v in state['velocity']]} omega_rad_s={[round(float(v), 6) for v in state['omega_rad_s']]} elapsed_s={time.perf_counter() - started:.1f}", flush=True)
    return {"label": label, "steps": steps, "dt_s": args.dt_s, "start": {k: v.tolist() for k, v in start.items()}, "final": {k: v.tolist() for k, v in state.items()}, "trace": trace, "elapsed_s": round(time.perf_counter() - started, 3)}


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    started = time.perf_counter()
    if not args.scene.is_file():
        raise FileNotFoundError(f"scene {args.scene} does not exist")
    args.out_dir.mkdir(parents=True, exist_ok=True)
    session_path = args.out_dir / "attitude_session.usda"
    diagonal = np.array([float(v) for v in args.diagonal_inertia.split(",")])
    principal = np.array([float(v) for v in args.principal_quat.split(",")])
    omega0 = np.array([float(v) for v in args.omega0_deg_s.split(",")])
    print(f"[AT start] scene={args.scene} steps={args.steps} dt_s={args.dt_s:.5f} mass_kg={args.mass_kg} inertia={diagonal.tolist()}", flush=True)

    contract = kit_app.load_contract(args.contract)
    app, startup = kit_app.start(contract, "attitude_suite", require_extra=("omni.physx",))
    report: dict[str, Any] = {
        "schema": REPORT_SCHEMA,
        "executed_by": args.executed_by,
        "executed_at_utc": dt.datetime.now(dt.UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "scene": str(args.scene),
        "scene_sha256": sha256_file(args.scene),
        "startup": {"startup_s": startup["startup_s"], "required": startup["required"]},
        "cli": {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
        "status": "FAILED",
    }
    try:
        import carb.settings
        from omni.physx import get_physx_interface, get_physx_simulation_interface
        from omni.physx.bindings._physx import SETTING_UPDATE_TO_USD, SETTING_UPDATE_VELOCITIES_TO_USD
        from pxr import PhysicsSchemaTools, UsdUtils

        settings = carb.settings.get_settings()
        settings.set(SETTING_UPDATE_TO_USD, True)
        settings.set(SETTING_UPDATE_VELOCITIES_TO_USD, True)

        spawn = np.array([args.spawn_offset_m, 0.0, 0.0])
        principal_rotation = rotation_matrix(principal / np.linalg.norm(principal))
        inertia_body = principal_rotation @ np.diag(diagonal) @ principal_rotation.T

        def inertia_world(quat_wxyz: np.ndarray) -> np.ndarray:
            r = rotation_matrix(quat_wxyz)
            return r @ inertia_body @ r.T

        # Phase 1 and 2 start without tumble; the free-spin phase re-authors the initial rate through detach and re-attach.
        stage = author_attitude_stage(session_path, args.scene, body_prim=args.body_prim, mass_kg=args.mass_kg, diagonal_inertia=diagonal, principal_quat=principal / np.linalg.norm(principal), spawn=spawn, omega0_deg_s=np.zeros(3), steps_per_second=args.scene_steps_per_second)
        stage_id = UsdUtils.StageCache.Get().Insert(stage).ToLongInt()
        physx = get_physx_interface()
        sim = get_physx_simulation_interface()
        if not sim.attach_stage(stage_id):
            raise RuntimeError(f"attach_stage refused stage_id={stage_id}")
        body_path_int = PhysicsSchemaTools.sdfPathToInt(args.body_prim)

        # Phase 1: constant force through the centre of mass.
        force_vector = np.array([0.0, args.force_n, 0.0])
        force = run_phase(sim, physx, stage, args, label="force", steps=args.steps, forces=lambda state: [(force_vector, state["position"])], stage_id=stage_id, body_path_int=body_path_int, t0_s=0.0)
        duration = args.steps * args.dt_s
        dv_expected = force_vector * duration / args.mass_kg
        dv_measured = np.asarray(force["final"]["velocity"]) - np.asarray(force["start"]["velocity"])
        dv_error = float(np.linalg.norm(dv_measured - dv_expected) / np.linalg.norm(dv_expected))
        spin_leak = float(np.linalg.norm(force["final"]["omega_rad_s"]))
        force["gates"] = {"dv_expected_mps": dv_expected.tolist(), "dv_measured_mps": dv_measured.tolist(), "dv_error_fraction": dv_error, "spin_leak_rad_s": spin_leak, "dv_ok": dv_error <= args.dv_tolerance_fraction, "no_spin_ok": spin_leak <= args.spin_tolerance_rad_s}
        report["force"] = force

        # Phase 2: an equal-and-opposite force pair about the world z axis through the body centre.
        arm = np.array([args.couple_arm_m, 0.0, 0.0])
        couple_force = np.array([0.0, args.couple_force_n, 0.0])
        torque = 2.0 * np.cross(arm, couple_force)

        def couple(state):
            return [(couple_force, state["position"] + arm), (-couple_force, state["position"] - arm)]

        couple_phase = run_phase(sim, physx, stage, args, label="couple", steps=args.steps, forces=couple, stage_id=stage_id, body_path_int=body_path_int, t0_s=duration)
        # The commanded torque is fixed in world z; the body rotates about z, so the world-frame inertia about z holds constant.
        omega_start = np.asarray(couple_phase["start"]["omega_rad_s"])
        omega_final = np.asarray(couple_phase["final"]["omega_rad_s"])
        i_zz = float(inertia_world(np.asarray(couple_phase["start"]["quat_wxyz"]))[2, 2])
        alpha_expected = torque[2] / i_zz
        alpha_measured = (omega_final[2] - omega_start[2]) / duration
        alpha_error = float(abs(alpha_measured - alpha_expected) / abs(alpha_expected))
        dv_leak = float(np.linalg.norm(np.asarray(couple_phase["final"]["velocity"]) - np.asarray(couple_phase["start"]["velocity"])))
        couple_phase["gates"] = {"torque_nm": torque.tolist(), "i_zz_kg_m2": i_zz, "alpha_expected_rad_s2": alpha_expected, "alpha_measured_rad_s2": alpha_measured, "alpha_error_fraction": alpha_error, "dv_leak_mps": dv_leak, "alpha_ok": alpha_error <= args.alpha_tolerance_fraction, "no_dv_ok": dv_leak <= args.dv_tolerance_fraction * float(np.linalg.norm(dv_expected))}
        report["couple"] = couple_phase

        # Phase 3: torque-free tumble; re-author the angular rate while detached so the parser accepts the new start.
        sim.detach_stage()
        from pxr import Gf

        prim = stage.GetPrimAtPath(args.body_prim)
        prim.GetAttribute("physics:angularVelocity").Set(Gf.Vec3f(*[float(v) for v in omega0]))
        prim.GetAttribute("physics:velocity").Set(Gf.Vec3f(0.0, 0.0, 0.0))
        if not sim.attach_stage(stage_id):
            raise RuntimeError("attach_stage refused the session stage before the free spin")
        freespin = run_phase(sim, physx, stage, args, label="freespin", steps=args.steps, forces=lambda state: [], stage_id=stage_id, body_path_int=body_path_int, t0_s=2 * duration)
        momenta = []
        for row in freespin["trace"]:
            state_row = {"quat_wxyz": np.asarray(row["quat_wxyz"]), "omega_rad_s": np.asarray(row["omega_rad_s"])}
            momenta.append(angular_momentum(state_row, inertia_world))
        momenta = np.asarray(momenta)
        h0 = angular_momentum({"quat_wxyz": np.asarray(freespin["start"]["quat_wxyz"]), "omega_rad_s": np.asarray(freespin["start"]["omega_rad_s"])}, inertia_world)
        drift = float(np.max(np.linalg.norm(momenta - h0, axis=1)) / np.linalg.norm(h0))
        omega_wander = float(np.std(np.linalg.norm(np.asarray([row["omega_rad_s"] for row in freespin["trace"]]), axis=1)))
        freespin["gates"] = {"h0_nms": h0.tolist(), "momentum_drift_fraction": drift, "omega_magnitude_std_rad_s": omega_wander, "momentum_ok": drift <= args.momentum_tolerance_fraction}
        report["freespin"] = freespin
        sim.detach_stage()

        stage.GetRootLayer().Save()
        report["session_stage"] = {"path": str(session_path), "sha256": sha256_file(session_path)}
        gate = {
            "force_dv_ok": force["gates"]["dv_ok"],
            "force_no_spin_ok": force["gates"]["no_spin_ok"],
            "couple_alpha_ok": couple_phase["gates"]["alpha_ok"],
            "couple_no_dv_ok": couple_phase["gates"]["no_dv_ok"],
            "freespin_momentum_ok": freespin["gates"]["momentum_ok"],
        }
        report["gate"] = gate | {"ok": all(gate.values())}
        report["status"] = "MEASURED"
    except Exception as error:  # noqa: BLE001  the report carries the failure; the exit code carries the verdict
        report["failure"] = f"{type(error).__name__}: {error}"
        print(f"[AT fail] {report['failure']}", flush=True)
    finally:
        report["elapsed_s"] = round(time.perf_counter() - started, 3)
        write_json(args.report, report)
        kit_app.shutdown(app)
    gate_ok = report.get("gate", {}).get("ok", False)
    print(f"[AT done] status={report['status']} gate_ok={gate_ok} report={args.report} elapsed_s={report['elapsed_s']:.1f}", flush=True)
    return 0 if report["status"] == "MEASURED" else 1


if __name__ == "__main__":
    sys.exit(main())
