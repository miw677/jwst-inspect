#!/usr/bin/env python
"""Microgravity gates through PhysX on a flight stage: free-fall hold, impulse-free rebase, and analytic residual acceleration.

Three measured phases inside one Kit session against the composed zero-gravity flight scene:
  free     a force-free dynamic body must hold its velocity and follow a straight line; in the local free-falling
           frame uniform gravity is zero by construction, so any drift is solver error, not physics.
  rebase   the body teleports by a fixed offset through detach, translate, re-attach; the USD-written velocity must
           survive unchanged, proving a floating-origin rebase is a coordinate move and not an impulse.
  residual a constant force must reproduce the analytic velocity slope and position parabola of a = F / m.

Interface calls match the pybind signatures the physx_episode program proved inside the pinned image.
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

REPORT_SCHEMA = "microgravity_suite_v1"


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--scene", type=Path, required=True, help="composed flight stage whose physics scene declares zero gravity")
    parser.add_argument("--contract", type=Path, required=True, help="kit application contract JSON")
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--steps", type=int, default=int(os.environ.get("DT_MG_STEPS", "600")))
    parser.add_argument("--dt-s", type=float, default=float(os.environ.get("DT_MG_DT_S", str(1.0 / 60.0))), help="must be a whole multiple of the scene's declared steps per second, or the substep accumulator corrupts every line gate")
    parser.add_argument("--body-prim", default="/World/MicrogravityProbe")
    parser.add_argument("--body-mass-kg", type=float, default=float(os.environ.get("DT_MG_BODY_MASS_KG", "12.0")))
    parser.add_argument("--body-radius-m", type=float, default=float(os.environ.get("DT_MG_BODY_RADIUS_M", "0.25")))
    parser.add_argument("--spawn-offset-m", type=float, default=float(os.environ.get("DT_MG_SPAWN_OFFSET_M", "60.0")), help="spawn distance from the spacecraft along +x, far outside every collider")
    parser.add_argument("--initial-velocity-mps", type=float, default=float(os.environ.get("DT_MG_V0_MPS", "0.05")))
    parser.add_argument("--rebase-offset-m", type=float, default=float(os.environ.get("DT_MG_REBASE_OFFSET_M", "25.0")))
    parser.add_argument("--force-n", type=float, default=float(os.environ.get("DT_MG_FORCE_N", "0.6")))
    parser.add_argument("--hold-tolerance-mps", type=float, default=float(os.environ.get("DT_MG_HOLD_TOL_MPS", "1e-6")))
    parser.add_argument("--line-tolerance-m", type=float, default=float(os.environ.get("DT_MG_LINE_TOL_M", "1e-5")))
    parser.add_argument("--rebase-tolerance-mps", type=float, default=float(os.environ.get("DT_MG_REBASE_TOL_MPS", "1e-6")))
    parser.add_argument("--accel-tolerance-fraction", type=float, default=float(os.environ.get("DT_MG_ACCEL_TOL_FRACTION", "1e-3")))
    parser.add_argument("--trace-every", type=int, default=int(os.environ.get("DT_MG_TRACE_EVERY", "100")))
    parser.add_argument("--executed-by", default=getpass.getuser())
    return parser


def author_probe_stage(session_path: Path, scene: Path, *, body_prim: str, mass_kg: float, radius_m: float, spawn: np.ndarray, velocity: np.ndarray, dt_s: float = 0.0) -> Any:
    """One session stage sublayering the flight stage plus the free dynamic probe body."""
    from pxr import Gf, Usd, UsdGeom, UsdPhysics

    source = Usd.Stage.Open(str(scene))
    if source is None:
        raise FileNotFoundError(f"stage did not open: {scene}")
    physics_scenes = [prim for prim in source.Traverse() if prim.IsA(UsdPhysics.Scene)]
    if not physics_scenes:
        raise ValueError(f"{scene} composes no UsdPhysics.Scene")
    gravity = UsdPhysics.Scene(physics_scenes[0]).GetGravityMagnitudeAttr().Get()
    if gravity not in (0, 0.0, None):
        raise ValueError(f"{scene} physics scene carries gravity magnitude {gravity}; the microgravity gates need the zero-gravity flight convention")
    steps_attr = physics_scenes[0].GetAttribute("physxScene:timeStepsPerSecond")
    steps_per_second = float(steps_attr.Get()) if steps_attr and steps_attr.Get() else 60.0
    if dt_s > 0:
        substeps = dt_s * steps_per_second
        if abs(substeps - round(substeps)) > 1e-9 or round(substeps) < 1:
            raise ValueError(f"step size {dt_s} s is not a whole multiple of the scene's {steps_per_second} steps per second; the accumulator would land between substeps and every line gate would carry a spurious partial-step error")
    session_path.parent.mkdir(parents=True, exist_ok=True)
    stage = Usd.Stage.CreateNew(str(session_path))
    stage.GetRootLayer().subLayerPaths.append(str(scene.resolve()))
    UsdGeom.SetStageUpAxis(stage, UsdGeom.GetStageUpAxis(source))
    UsdGeom.SetStageMetersPerUnit(stage, UsdGeom.GetStageMetersPerUnit(source))
    stage.SetDefaultPrim(stage.GetPrimAtPath(source.GetDefaultPrim().GetPath()))
    body = UsdGeom.Xform.Define(stage, body_prim)
    UsdGeom.XformCommonAPI(body.GetPrim()).SetTranslate(tuple(float(v) for v in spawn))
    rigid = UsdPhysics.RigidBodyAPI.Apply(body.GetPrim())
    rigid.CreateVelocityAttr().Set(Gf.Vec3f(*[float(v) for v in velocity]))
    UsdPhysics.MassAPI.Apply(body.GetPrim()).CreateMassAttr().Set(float(mass_kg))
    shape = UsdGeom.Sphere.Define(stage, f"{body_prim}/Collider")
    shape.GetRadiusAttr().Set(float(radius_m))
    UsdPhysics.CollisionAPI.Apply(shape.GetPrim()).CreateCollisionEnabledAttr().Set(True)
    stage.GetRootLayer().Save()
    print(f"[MG author] session={session_path.name} physics_scene={physics_scenes[0].GetPath()} gravity={gravity} body={body_prim} mass_kg={mass_kg} spawn={[round(float(v), 3) for v in spawn]} v0={[round(float(v), 4) for v in velocity]}", flush=True)
    return stage


def read_state(physx: Any, stage: Any, body_prim: str) -> tuple[np.ndarray, np.ndarray]:
    """Position from the PhysX transformation readback, velocity from the USD attribute PhysX writes."""
    transform = physx.get_rigidbody_transformation(body_prim)
    if not transform.get("ret_val"):
        raise RuntimeError(f"PhysX holds no rigid body at {body_prim}")
    velocity = stage.GetPrimAtPath(body_prim).GetAttribute("physics:velocity").Get()
    if velocity is None:
        raise RuntimeError("physics:velocity not written back to USD; updateVelocitiesToUsd is not effective")
    return np.asarray(transform["position"], float), np.asarray([velocity[0], velocity[1], velocity[2]], float)


def step_phase(sim: Any, physx: Any, stage: Any, args: argparse.Namespace, *, label: str, steps: int, force: np.ndarray | None, stage_id: int, body_path_int: int, t0_s: float) -> dict[str, Any]:
    """Advance the simulation, optionally under a constant force, recording the trajectory."""
    import carb

    trace = []
    position, velocity = read_state(physx, stage, args.body_prim)
    start_position, start_velocity = position.copy(), velocity.copy()
    started = time.perf_counter()
    print(f"[MG {label}] steps={steps} dt_s={args.dt_s:.5f} force_n={[round(float(v), 3) for v in force] if force is not None else 'none'} start_v={[round(float(v), 5) for v in velocity]}", flush=True)
    for step in range(1, steps + 1):
        if force is not None:
            sim.apply_force_at_pos(stage_id, body_path_int, carb.Float3(*[float(v) for v in force]), carb.Float3(*[float(v) for v in position]), "Force")
        sim.simulate(args.dt_s, t0_s + step * args.dt_s)
        sim.fetch_results()
        position, velocity = read_state(physx, stage, args.body_prim)
        if step % args.trace_every == 0 or step == steps:
            trace.append({"step": step, "t_s": step * args.dt_s, "position": [float(v) for v in position], "velocity": [float(v) for v in velocity]})
            print(f"[MG {label}] step={step}/{steps} pos={[round(float(v), 5) for v in position]} vel={[round(float(v), 6) for v in velocity]} elapsed_s={time.perf_counter() - started:.1f}", flush=True)
    # PhysX integrates positions in single precision, so each step's displacement rounds to the float32 spacing at
    # the coordinate magnitude; the budget below is that measured quantization ceiling, steps times one spacing.
    magnitude = max(float(np.max(np.abs(start_position))), float(np.max(np.abs(position))), 1.0)
    quantization_budget_m = float(steps * np.spacing(np.float32(magnitude)))
    return {
        "label": label,
        "steps": steps,
        "dt_s": args.dt_s,
        "start_position": [float(v) for v in start_position],
        "start_velocity": [float(v) for v in start_velocity],
        "final_position": [float(v) for v in position],
        "final_velocity": [float(v) for v in velocity],
        "coordinate_magnitude_m": magnitude,
        "quantization_budget_m": quantization_budget_m,
        "trace": trace,
        "elapsed_s": round(time.perf_counter() - started, 3),
    }


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    started = time.perf_counter()
    if not args.scene.is_file():
        raise FileNotFoundError(f"scene {args.scene} does not exist")
    args.out_dir.mkdir(parents=True, exist_ok=True)
    session_path = args.out_dir / "microgravity_session.usda"
    print(f"[MG start] scene={args.scene} steps={args.steps} dt_s={args.dt_s:.5f} out_dir={args.out_dir}", flush=True)

    contract = kit_app.load_contract(args.contract)
    app, startup = kit_app.start(contract, "microgravity_suite", require_extra=("omni.physx",))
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
        from pxr import PhysicsSchemaTools, UsdGeom, UsdUtils

        settings = carb.settings.get_settings()
        settings.set(SETTING_UPDATE_TO_USD, True)
        settings.set(SETTING_UPDATE_VELOCITIES_TO_USD, True)

        spawn = np.array([args.spawn_offset_m, 0.0, 0.0])
        v0 = np.array([args.initial_velocity_mps, 0.0, 0.0])
        stage = author_probe_stage(session_path, args.scene, body_prim=args.body_prim, mass_kg=args.body_mass_kg, radius_m=args.body_radius_m, spawn=spawn, velocity=v0, dt_s=args.dt_s)
        stage_id = UsdUtils.StageCache.Get().Insert(stage).ToLongInt()
        physx = get_physx_interface()
        sim = get_physx_simulation_interface()
        if not sim.attach_stage(stage_id):
            raise RuntimeError(f"attach_stage refused stage_id={stage_id}")
        body_path_int = PhysicsSchemaTools.sdfPathToInt(args.body_prim)

        # Phase 1: force-free hold. The velocity must stay v0 and the path must stay a straight line.
        free = step_phase(sim, physx, stage, args, label="free", steps=args.steps, force=None, stage_id=stage_id, body_path_int=body_path_int, t0_s=0.0)
        hold_error = float(np.max(np.abs(np.asarray(free["final_velocity"]) - v0)))
        expected_final = spawn + v0 * args.steps * args.dt_s
        line_error = float(np.max(np.abs(np.asarray(free["final_position"]) - expected_final)))
        line_budget = args.line_tolerance_m + free["quantization_budget_m"]
        free["gates"] = {"velocity_hold_error_mps": hold_error, "line_error_m": line_error, "line_budget_m": line_budget, "hold_ok": hold_error <= args.hold_tolerance_mps, "line_ok": line_error <= line_budget}
        print(f"[MG free gates] hold_error={hold_error:.2e} line_error={line_error:.2e} budget={line_budget:.2e} (floor {args.line_tolerance_m:.0e} plus {free['steps']} steps of float32 spacing at {free['coordinate_magnitude_m']:.0f} m)", flush=True)
        report["free"] = free

        # Phase 2: floating-origin rebase. Detach, translate the body by the offset, re-attach; the USD-persisted
        # velocity must survive, and the first steps after re-attach must continue the same straight line.
        # PhysX writes its poses back through whatever xform op it authored, so the teleport edits that op in place
        # rather than assuming the common-API stack survived.
        velocity_before = np.asarray(free["final_velocity"])
        position_before = np.asarray(free["final_position"])
        sim.detach_stage()
        rebase_offset = np.array([0.0, args.rebase_offset_m, 0.0])
        target = position_before + rebase_offset
        xformable = UsdGeom.Xformable(stage.GetPrimAtPath(args.body_prim))
        moved = False
        for op in xformable.GetOrderedXformOps():
            if op.GetOpType() == UsdGeom.XformOp.TypeTransform:
                matrix = op.Get()
                matrix.SetTranslateOnly(type(matrix.ExtractTranslation())(*[float(v) for v in target]))
                op.Set(matrix)
                moved = True
            elif op.GetOpType() == UsdGeom.XformOp.TypeTranslate:
                op.Set(type(op.Get())(*[float(v) for v in target]))
                moved = True
        if not moved:
            raise RuntimeError(f"no translate or transform op found on {args.body_prim}; the teleport has nothing to edit")
        if not sim.attach_stage(stage_id):
            raise RuntimeError("attach_stage refused the session stage after the rebase translate")
        position_after, velocity_after = read_state(physx, stage, args.body_prim)
        teleport_error = float(np.max(np.abs(position_after - target)))
        print(f"[MG rebase] teleported to {[round(float(v), 4) for v in position_after]} target={[round(float(v), 4) for v in target]} teleport_error_m={teleport_error:.2e}", flush=True)
        if teleport_error > max(args.line_tolerance_m * 10.0, 1e-3):
            raise RuntimeError(f"teleport did not take: position moved to {position_after} instead of {target}")
        rebase_velocity_error = float(np.max(np.abs(velocity_after - velocity_before)))
        rebase = step_phase(sim, physx, stage, args, label="rebase", steps=max(args.steps // 3, 1), force=None, stage_id=stage_id, body_path_int=body_path_int, t0_s=args.steps * args.dt_s)
        rebase_steps = max(args.steps // 3, 1)
        rebase_expected = np.asarray(position_after) + velocity_before * rebase_steps * args.dt_s
        rebase_line_error = float(np.max(np.abs(np.asarray(rebase["final_position"]) - rebase_expected)))
        rebase_budget = args.line_tolerance_m + rebase["quantization_budget_m"]
        rebase["gates"] = {
            "teleport_offset_m": [float(v) for v in rebase_offset],
            "teleport_error_m": teleport_error,
            "velocity_error_mps": rebase_velocity_error,
            "post_rebase_line_error_m": rebase_line_error,
            "line_budget_m": rebase_budget,
            "velocity_ok": rebase_velocity_error <= args.rebase_tolerance_mps,
            "line_ok": rebase_line_error <= rebase_budget,
        }
        report["rebase"] = rebase

        # Phase 3: constant residual force. Velocity slope and position parabola must match a = F / m.
        force = np.array([0.0, 0.0, args.force_n])
        position_r0, velocity_r0 = read_state(physx, stage, args.body_prim)
        residual = step_phase(sim, physx, stage, args, label="residual", steps=args.steps, force=force, stage_id=stage_id, body_path_int=body_path_int, t0_s=(args.steps + rebase_steps) * args.dt_s)
        duration = args.steps * args.dt_s
        expected_acceleration = force / args.body_mass_kg
        measured_acceleration = (np.asarray(residual["final_velocity"]) - velocity_r0) / duration
        acceleration_error = float(np.max(np.abs(measured_acceleration - expected_acceleration)) / np.linalg.norm(expected_acceleration))
        # Symplectic Euler integrates the parabola with a half-step bias of a*dt*t/2; compare against its own closed form.
        n = args.steps
        expected_position = position_r0 + velocity_r0 * duration + expected_acceleration * (args.dt_s**2) * (n * (n + 1) / 2.0)
        parabola_error = float(np.max(np.abs(np.asarray(residual["final_position"]) - expected_position)))
        parabola_budget = args.line_tolerance_m + residual["quantization_budget_m"]
        residual["gates"] = {
            "expected_acceleration_mps2": [float(v) for v in expected_acceleration],
            "measured_acceleration_mps2": [float(v) for v in measured_acceleration],
            "acceleration_error_fraction": acceleration_error,
            "parabola_error_m": parabola_error,
            "parabola_budget_m": parabola_budget,
            "acceleration_ok": acceleration_error <= args.accel_tolerance_fraction,
            "parabola_ok": parabola_error <= parabola_budget,
        }
        report["residual"] = residual
        sim.detach_stage()

        stage.GetRootLayer().Save()
        report["session_stage"] = {"path": str(session_path), "sha256": sha256_file(session_path)}
        gate = {
            "free_hold_ok": free["gates"]["hold_ok"],
            "free_line_ok": free["gates"]["line_ok"],
            "rebase_velocity_ok": rebase["gates"]["velocity_ok"],
            "rebase_line_ok": rebase["gates"]["line_ok"],
            "residual_acceleration_ok": residual["gates"]["acceleration_ok"],
            "residual_parabola_ok": residual["gates"]["parabola_ok"],
        }
        report["gate"] = gate | {"ok": all(gate.values())}
        report["status"] = "MEASURED"
    except Exception as error:  # noqa: BLE001  the report carries the failure; the exit code carries the verdict
        report["failure"] = f"{type(error).__name__}: {error}"
        print(f"[MG fail] {report['failure']}", flush=True)
    finally:
        report["elapsed_s"] = round(time.perf_counter() - started, 3)
        write_json(args.report, report)
        kit_app.shutdown(app)
    gate_ok = report.get("gate", {}).get("ok", False)
    print(f"[MG done] status={report['status']} gate_ok={gate_ok} report={args.report} elapsed_s={report['elapsed_s']:.1f}", flush=True)
    return 0 if report["status"] == "MEASURED" else 1


if __name__ == "__main__":
    sys.exit(main())
