#!/usr/bin/env python
"""Free-base articulation through PhysX: a driven hinge on a floating base must exchange momentum, not create it.

One measured phase inside one Kit session on the flight stage: a free-floating base body carries a panel on a revolute
joint whose angular drive deploys it; with no external force or torque, the base must counter-rotate and the total
angular momentum of the pair about their combined centre of mass must stay bounded by the constraint-solver budget.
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

REPORT_SCHEMA = "deployment_suite_v1"


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--scene", type=Path, required=True)
    parser.add_argument("--contract", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--steps", type=int, default=int(os.environ.get("DT_DM_STEPS", "480")))
    parser.add_argument("--dt-s", type=float, default=float(os.environ.get("DT_DM_DT_S", str(1.0 / 60.0))))
    parser.add_argument("--base-prim", default="/World/DeployBase")
    parser.add_argument("--panel-prim", default="/World/DeployPanel", help="a sibling of the base, never a child: a rigid body nested under another composes its pose and breaks the joint parse")
    parser.add_argument("--spawn-offset-m", type=float, default=float(os.environ.get("DT_DM_SPAWN_OFFSET_M", "120.0")))
    parser.add_argument("--base-mass-kg", type=float, default=float(os.environ.get("DT_DM_BASE_MASS_KG", "400.0")))
    parser.add_argument("--base-half-m", type=float, default=float(os.environ.get("DT_DM_BASE_HALF_M", "1.0")))
    parser.add_argument("--panel-mass-kg", type=float, default=float(os.environ.get("DT_DM_PANEL_MASS_KG", "40.0")))
    parser.add_argument("--panel-length-m", type=float, default=float(os.environ.get("DT_DM_PANEL_LENGTH_M", "3.0")))
    parser.add_argument("--drive-velocity-deg-s", type=float, default=float(os.environ.get("DT_DM_DRIVE_VELOCITY_DEG_S", "10.0")))
    parser.add_argument("--drive-damping", type=float, default=float(os.environ.get("DT_DM_DRIVE_DAMPING", "1.0e4")))
    parser.add_argument("--momentum-tolerance-fraction", type=float, default=float(os.environ.get("DT_DM_MOMENTUM_TOL_FRACTION", "0.05")), help="constraint-solver momentum budget relative to the panel's own momentum scale")
    parser.add_argument("--readback-warmup-steps", type=int, default=int(os.environ.get("DT_DM_READBACK_WARMUP_STEPS", "2")), help="the USD angular-velocity write-back primes one step after the first solve, so the gate starts here and the warm-up skew is recorded separately")
    parser.add_argument("--trace-every", type=int, default=int(os.environ.get("DT_DM_TRACE_EVERY", "60")))
    parser.add_argument("--executed-by", default=getpass.getuser())
    return parser


def author_deployment_stage(session_path: Path, scene: Path, args: argparse.Namespace) -> Any:
    """Session stage with a free base box, a hinged panel, and a velocity-driven revolute joint between them."""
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

    spawn = np.array([args.spawn_offset_m, 0.0, 0.0])
    base = UsdGeom.Xform.Define(stage, args.base_prim)
    UsdGeom.XformCommonAPI(base.GetPrim()).SetTranslate(tuple(float(v) for v in spawn))
    UsdPhysics.RigidBodyAPI.Apply(base.GetPrim())
    UsdPhysics.MassAPI.Apply(base.GetPrim()).CreateMassAttr().Set(float(args.base_mass_kg))
    base_shape = UsdGeom.Cube.Define(stage, f"{args.base_prim}/Collider")
    base_shape.GetSizeAttr().Set(float(args.base_half_m * 2.0))
    UsdPhysics.CollisionAPI.Apply(base_shape.GetPrim()).CreateCollisionEnabledAttr().Set(True)
    for body_prim in (base.GetPrim(),):
        physx_body = PhysxSchema.PhysxRigidBodyAPI.Apply(body_prim)
        physx_body.CreateAngularDampingAttr().Set(0.0)
        physx_body.CreateLinearDampingAttr().Set(0.0)

    # The panel starts folded alongside the base, hinged at the base's +y face, deploying about the world z axis.
    hinge_local = np.array([0.0, args.base_half_m, 0.0])
    panel_center = spawn + hinge_local + np.array([args.panel_length_m / 2.0, 0.0, 0.0])
    panel = UsdGeom.Xform.Define(stage, args.panel_prim)
    UsdGeom.XformCommonAPI(panel.GetPrim()).SetTranslate(tuple(float(v) for v in panel_center))
    UsdPhysics.RigidBodyAPI.Apply(panel.GetPrim())
    UsdPhysics.MassAPI.Apply(panel.GetPrim()).CreateMassAttr().Set(float(args.panel_mass_kg))
    panel_shape = UsdGeom.Cube.Define(stage, f"{args.panel_prim}/Collider")
    panel_shape.GetSizeAttr().Set(1.0)
    UsdGeom.Xformable(panel_shape.GetPrim()).AddScaleOp().Set(Gf.Vec3f(float(args.panel_length_m), 0.05, 0.6))
    UsdPhysics.CollisionAPI.Apply(panel_shape.GetPrim()).CreateCollisionEnabledAttr().Set(True)
    physx_panel = PhysxSchema.PhysxRigidBodyAPI.Apply(panel.GetPrim())
    physx_panel.CreateAngularDampingAttr().Set(0.0)
    physx_panel.CreateLinearDampingAttr().Set(0.0)

    joint = UsdPhysics.RevoluteJoint.Define(stage, "/World/DeployHinge")
    joint.CreateBody0Rel().SetTargets([args.base_prim])
    joint.CreateBody1Rel().SetTargets([args.panel_prim])
    joint.CreateAxisAttr().Set("Z")
    joint.CreateLocalPos0Attr().Set(Gf.Vec3f(*[float(v) for v in hinge_local]))
    joint.CreateLocalPos1Attr().Set(Gf.Vec3f(float(-args.panel_length_m / 2.0), 0.0, 0.0))
    # Contact between the folded panel and the base would fight the hinge, so collision is disabled on the joint.
    joint.CreateCollisionEnabledAttr().Set(False)
    drive = UsdPhysics.DriveAPI.Apply(joint.GetPrim(), "angular")
    drive.CreateTypeAttr().Set("force")
    drive.CreateTargetVelocityAttr().Set(float(args.drive_velocity_deg_s))
    drive.CreateDampingAttr().Set(float(args.drive_damping))
    stage.GetRootLayer().Save()
    print(f"[DM author] session={session_path.name} base={args.base_prim} mass={args.base_mass_kg}kg panel={args.panel_prim} mass={args.panel_mass_kg}kg length={args.panel_length_m}m drive={args.drive_velocity_deg_s}deg/s damping={args.drive_damping}", flush=True)
    return stage


def read_body(physx: Any, stage: Any, prim_path: str) -> dict[str, np.ndarray]:
    """Position, orientation, and both velocities of one rigid body."""
    transform = physx.get_rigidbody_transformation(prim_path)
    if not transform.get("ret_val"):
        raise RuntimeError(f"PhysX holds no rigid body at {prim_path}")
    prim = stage.GetPrimAtPath(prim_path)
    velocity = prim.GetAttribute("physics:velocity").Get()
    angular = prim.GetAttribute("physics:angularVelocity").Get()
    if velocity is None or angular is None:
        raise RuntimeError(f"velocity attributes missing on {prim_path}")
    rotation = transform["rotation"]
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


def box_inertia(mass: float, full_extents: np.ndarray) -> np.ndarray:
    """Solid-box inertia tensor about its own centre."""
    x, y, z = full_extents
    return mass / 12.0 * np.diag([y * y + z * z, x * x + z * z, x * x + y * y])


def system_momentum(base: dict, panel: dict, *, base_inertia: np.ndarray, panel_inertia: np.ndarray, base_mass: float, panel_mass: float) -> np.ndarray:
    """Total angular momentum of the pair about their combined centre of mass."""
    total_mass = base_mass + panel_mass
    com = (base_mass * base["position"] + panel_mass * panel["position"]) / total_mass
    momentum = np.zeros(3)
    for body, inertia, mass in ((base, base_inertia, base_mass), (panel, panel_inertia, panel_mass)):
        r = rotation_matrix(body["quat_wxyz"])
        momentum += np.cross(body["position"] - com, mass * body["velocity"]) + r @ inertia @ r.T @ body["omega_rad_s"]
    return momentum


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    started = time.perf_counter()
    if not args.scene.is_file():
        raise FileNotFoundError(f"scene {args.scene} does not exist")
    args.out_dir.mkdir(parents=True, exist_ok=True)
    session_path = args.out_dir / "deployment_session.usda"
    print(f"[DM start] scene={args.scene} steps={args.steps} dt_s={args.dt_s:.5f}", flush=True)

    contract = kit_app.load_contract(args.contract)
    app, startup = kit_app.start(contract, "deployment_suite", require_extra=("omni.physx",))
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
        from pxr import UsdUtils

        settings = carb.settings.get_settings()
        settings.set(SETTING_UPDATE_TO_USD, True)
        settings.set(SETTING_UPDATE_VELOCITIES_TO_USD, True)

        stage = author_deployment_stage(session_path, args.scene, args)
        stage_id = UsdUtils.StageCache.Get().Insert(stage).ToLongInt()
        physx = get_physx_interface()
        sim = get_physx_simulation_interface()
        if not sim.attach_stage(stage_id):
            raise RuntimeError(f"attach_stage refused stage_id={stage_id}")

        base_inertia = box_inertia(args.base_mass_kg, np.array([2 * args.base_half_m] * 3))
        panel_inertia = box_inertia(args.panel_mass_kg, np.array([args.panel_length_m, 0.05, 0.6]))
        base0 = read_body(physx, stage, args.base_prim)
        panel0 = read_body(physx, stage, args.panel_prim)
        h0 = system_momentum(base0, panel0, base_inertia=base_inertia, panel_inertia=panel_inertia, base_mass=args.base_mass_kg, panel_mass=args.panel_mass_kg)
        # The panel's own momentum at the commanded rate sets the scale the solver budget is measured against.
        momentum_scale = float(abs(np.radians(args.drive_velocity_deg_s)) * panel_inertia[2, 2] * (1.0 + args.panel_mass_kg * (args.panel_length_m / 2.0) ** 2 / panel_inertia[2, 2]))
        trace = []
        worst_drift = 0.0
        worst_step = 0
        warmup_skew = 0.0
        run_started = time.perf_counter()
        for step in range(1, args.steps + 1):
            sim.simulate(args.dt_s, step * args.dt_s)
            sim.fetch_results()
            base_state = read_body(physx, stage, args.base_prim)
            panel_state = read_body(physx, stage, args.panel_prim)
            h_now = system_momentum(base_state, panel_state, base_inertia=base_inertia, panel_inertia=panel_inertia, base_mass=args.base_mass_kg, panel_mass=args.panel_mass_kg)
            drift_now = float(np.linalg.norm(h_now - h0))
            if step < args.readback_warmup_steps:
                warmup_skew = max(warmup_skew, drift_now)
            elif drift_now > worst_drift:
                worst_drift, worst_step = drift_now, step
            if step <= 10:
                print(f"[DM early] step={step} base_wz={base_state['omega_rad_s'][2]:.6f} panel_wz={panel_state['omega_rad_s'][2]:.6f} base_v={[round(float(v), 5) for v in base_state['velocity']]} panel_v={[round(float(v), 5) for v in panel_state['velocity']]} drift_nms={drift_now:.4f}", flush=True)
            if step % args.trace_every == 0 or step == args.steps:
                trace.append({
                    "step": step,
                    "t_s": step * args.dt_s,
                    "base_omega_z_rad_s": float(base_state["omega_rad_s"][2]),
                    "panel_omega_z_rad_s": float(panel_state["omega_rad_s"][2]),
                    "momentum_nms": h_now.tolist(),
                    "drift_nms": float(np.linalg.norm(h_now - h0)),
                })
                print(f"[DM deploy] step={step}/{args.steps} base_wz={base_state['omega_rad_s'][2]:.5f} panel_wz={panel_state['omega_rad_s'][2]:.5f} drift_nms={np.linalg.norm(h_now - h0):.4e} elapsed_s={time.perf_counter() - run_started:.1f}", flush=True)
        sim.detach_stage()

        final_base = trace[-1]["base_omega_z_rad_s"]
        final_panel = trace[-1]["panel_omega_z_rad_s"]
        counter_rotation = final_base * final_panel < 0.0
        drift_fraction = worst_drift / momentum_scale
        stage.GetRootLayer().Save()
        report["session_stage"] = {"path": str(session_path), "sha256": sha256_file(session_path)}
        report["deployment"] = {
            "steps": args.steps,
            "dt_s": args.dt_s,
            "momentum_scale_nms": momentum_scale,
            "worst_drift_nms": worst_drift,
            "worst_drift_step": worst_step,
            "readback_warmup_steps": args.readback_warmup_steps,
            "warmup_readback_skew_nms": warmup_skew,
            "drift_fraction": drift_fraction,
            "final_base_omega_z_rad_s": final_base,
            "final_panel_omega_z_rad_s": final_panel,
            "counter_rotation": counter_rotation,
            "trace": trace,
        }
        gate = {
            "momentum_bounded": drift_fraction <= args.momentum_tolerance_fraction,
            "base_counter_rotates": counter_rotation,
            "panel_moves": abs(final_panel) > 1e-4,
        }
        report["gate"] = gate | {"ok": all(gate.values())}
        report["status"] = "MEASURED"
    except Exception as error:  # noqa: BLE001  the report carries the failure; the exit code carries the verdict
        report["failure"] = f"{type(error).__name__}: {error}"
        print(f"[DM fail] {report['failure']}", flush=True)
    finally:
        report["elapsed_s"] = round(time.perf_counter() - started, 3)
        write_json(args.report, report)
        kit_app.shutdown(app)
    gate_ok = report.get("gate", {}).get("ok", False)
    print(f"[DM done] status={report['status']} gate_ok={gate_ok} report={args.report} elapsed_s={report['elapsed_s']:.1f}", flush=True)
    return 0 if report["status"] == "MEASURED" else 1


if __name__ == "__main__":
    sys.exit(main())
