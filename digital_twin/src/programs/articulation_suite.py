#!/usr/bin/env python
"""A declared mechanism joint, enabled under PhysX on the composed scene, must stop at its travel limits and exchange momentum rather than create it.

One Kit session on the composed physics scene with the articulation layer over it. For each travel direction a fresh
session stage keeps only the joint and the two bodies it connects, makes both free rigid bodies carrying the masses
the physics overlay gave their meshes, enables the joint and drives it past its limit. With no external force, the
pair's linear momentum must stay within the constraint-solver budget and the joint's travel must stop at the limit.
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

REPORT_SCHEMA = "articulation_suite_v1"


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--scene", type=Path, required=True, help="the composed physics scene, carrying the overlay's colliders and masses")
    parser.add_argument("--articulation", type=Path, required=True, help="the articulation layer the joint is declared in")
    parser.add_argument("--joint", required=True, help="prim path of the declared joint to enable")
    parser.add_argument("--contract", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--steps", type=int, default=int(os.environ.get("DT_ART_STEPS", "600")))
    parser.add_argument("--dt-s", type=float, default=float(os.environ.get("DT_ART_DT_S", str(1.0 / 60.0))))
    parser.add_argument("--drive-velocity-m-s", type=float, default=float(os.environ.get("DT_ART_DRIVE_VELOCITY_M_S", "0.004")), help="commanded travel rate, fast enough to reach either limit well inside the steps")
    parser.add_argument("--drive-damping", type=float, default=float(os.environ.get("DT_ART_DRIVE_DAMPING", "1.0e4")))
    parser.add_argument("--limit-tolerance-m", type=float, default=float(os.environ.get("DT_ART_LIMIT_TOLERANCE_M", "0.0005")), help="how far past or short of a limit the travel may settle")
    parser.add_argument("--momentum-tolerance-fraction", type=float, default=float(os.environ.get("DT_ART_MOMENTUM_TOL_FRACTION", "0.05")), help="constraint-solver momentum budget relative to the moving body's commanded momentum")
    parser.add_argument("--readback-warmup-steps", type=int, default=int(os.environ.get("DT_ART_READBACK_WARMUP_STEPS", "2")))
    parser.add_argument("--trace-every", type=int, default=int(os.environ.get("DT_ART_TRACE_EVERY", "30")))
    parser.add_argument("--executed-by", default=getpass.getuser())
    return parser


def body_mass_properties(stage: Any, body_path: str) -> dict[str, Any]:
    """Mass, centre of mass and inertia of a body from the masses the overlay put on its meshes, each mesh a solid box of its world bound."""
    from pxr import Usd, UsdGeom, UsdPhysics

    cache = UsdGeom.BBoxCache(Usd.TimeCode.Default(), [UsdGeom.Tokens.default_, UsdGeom.Tokens.render])
    rows = []
    for prim in Usd.PrimRange(stage.GetPrimAtPath(body_path)):
        if not prim.IsA(UsdGeom.Mesh):
            continue
        mass_attr = UsdPhysics.MassAPI(prim).GetMassAttr() if prim.HasAPI(UsdPhysics.MassAPI) else None
        mass = float(mass_attr.Get()) if mass_attr and mass_attr.HasAuthoredValue() else 0.0
        if mass <= 0.0:
            continue
        box = cache.ComputeWorldBound(prim).ComputeAlignedRange()
        low, high = np.array(box.GetMin(), float), np.array(box.GetMax(), float)
        rows.append((mass, 0.5 * (low + high), high - low))
    if not rows:
        raise RuntimeError(f"no mesh under {body_path} carries an overlay mass; the physics overlay must run before the joint test")
    masses = np.array([r[0] for r in rows])
    centres = np.array([r[1] for r in rows])
    total = float(masses.sum())
    com = (masses[:, None] * centres).sum(axis=0) / total
    inertia = np.zeros((3, 3))
    for mass, centre, extent in rows:
        x, y, z = extent
        inertia += mass / 12.0 * np.diag([y * y + z * z, x * x + z * z, x * x + y * y])
        offset = centre - com
        inertia += mass * (float(offset @ offset) * np.eye(3) - np.outer(offset, offset))
    return {"mass_kg": total, "com_world": com, "inertia_world": inertia, "meshes": len(rows)}


def author_session(session_path: Path, scene: Path, articulation: Path, joint_path: str, drive_velocity: float, args: argparse.Namespace) -> tuple[Any, dict[str, Any]]:
    """Session stage keeping one joint and its two bodies, both free rigid bodies with overlay masses, the joint enabled and driven."""
    from pxr import Gf, PhysxSchema, Sdf, Usd, UsdGeom, UsdPhysics

    session_path.parent.mkdir(parents=True, exist_ok=True)
    if session_path.exists():
        session_path.unlink()
    stage = Usd.Stage.CreateNew(str(session_path))
    stage.GetRootLayer().subLayerPaths.append(str(articulation.resolve()))
    stage.GetRootLayer().subLayerPaths.append(str(scene.resolve()))
    source = Usd.Stage.Open(str(scene))
    UsdGeom.SetStageUpAxis(stage, UsdGeom.GetStageUpAxis(source))
    UsdGeom.SetStageMetersPerUnit(stage, UsdGeom.GetStageMetersPerUnit(source))
    joint = UsdPhysics.PrismaticJoint(stage.GetPrimAtPath(joint_path))
    if not joint:
        raise RuntimeError(f"{joint_path} is not a prismatic joint on the composed session")
    body0, body1 = (str(joint.GetBody0Rel().GetTargets()[0]), str(joint.GetBody1Rel().GetTargets()[0]))
    if body1.startswith(body0 + "/") or body0.startswith(body1 + "/"):
        raise RuntimeError(f"joint bodies {body0} and {body1} are nested; a rigid body under another composes its pose and breaks the joint")
    scenes = [str(p.GetPath()) for p in stage.Traverse() if p.IsA(UsdPhysics.Scene)]
    keep = [body0, body1, joint_path, *scenes]

    # keep only the joint, its bodies and the physics scene: every other branch is deactivated level by level
    def prune(prim: Any) -> None:
        for child in prim.GetChildren():
            path = str(child.GetPath())
            if any(path == k or k.startswith(path + "/") for k in keep):
                if path not in keep:
                    prune(child)
            else:
                stage.OverridePrim(child.GetPath()).SetActive(False)

    prune(stage.GetPseudoRoot())
    if not scenes:
        physics_scene = UsdPhysics.Scene.Define(stage, "/World/ArticulationPhysicsScene")
        physics_scene.CreateGravityMagnitudeAttr().Set(0.0)
        scenes = [str(physics_scene.GetPath())]
    properties = {}
    for body in (body0, body1):
        properties[body] = body_mass_properties(stage, body)
        prim = stage.OverridePrim(body)
        UsdPhysics.RigidBodyAPI.Apply(prim)
        physx_body = PhysxSchema.PhysxRigidBodyAPI.Apply(prim)
        physx_body.CreateLinearDampingAttr().Set(0.0)
        physx_body.CreateAngularDampingAttr().Set(0.0)
        # a millimetre-per-second drive carries less kinetic energy than PhysX's default sleep threshold, so the pair would sleep once its 0.4 s wake counter ran out (job 8065 stopped at 1.56 mm)
        physx_body.CreateSleepThresholdAttr().Set(0.0)
        physx_body.CreateStabilizationThresholdAttr().Set(0.0)
        to_local = np.array(UsdGeom.Xformable(stage.GetPrimAtPath(body)).ComputeLocalToWorldTransform(Usd.TimeCode.Default()), float)
        world_to_local = np.linalg.inv(to_local)
        com_local = (np.r_[properties[body]["com_world"], 1.0] @ world_to_local)[:3]
        rotation = to_local[:3, :3] / np.linalg.norm(to_local[:3, :3], axis=1)[:, None]
        inertia_local = rotation @ properties[body]["inertia_world"] @ rotation.T
        mass_api = UsdPhysics.MassAPI.Apply(prim)
        mass_api.CreateMassAttr().Set(float(properties[body]["mass_kg"]))
        mass_api.CreateCenterOfMassAttr().Set(Gf.Vec3f(*map(float, com_local)))
        mass_api.CreateDiagonalInertiaAttr().Set(Gf.Vec3f(*map(float, np.diag(inertia_local))))
        # the joint alone acts between the pair, so their meshes collide with nothing
        for mesh in Usd.PrimRange(stage.GetPrimAtPath(body)):
            if mesh.HasAPI(UsdPhysics.CollisionAPI):
                stage.OverridePrim(mesh.GetPath()).CreateAttribute("physics:collisionEnabled", Sdf.ValueTypeNames.Bool).Set(False)
                if mesh.HasAPI(UsdPhysics.MassAPI):
                    stage.OverridePrim(mesh.GetPath()).CreateAttribute("physics:mass", Sdf.ValueTypeNames.Float).Set(0.0)
    over = stage.OverridePrim(joint_path)
    over.CreateAttribute("physics:jointEnabled", Sdf.ValueTypeNames.Bool).Set(True)
    drive = UsdPhysics.DriveAPI.Apply(over, "linear")
    drive.CreateTypeAttr().Set("force")
    drive.CreateTargetVelocityAttr().Set(float(drive_velocity))
    drive.CreateDampingAttr().Set(float(args.drive_damping))
    drive.CreateStiffnessAttr().Set(0.0)
    stage.GetRootLayer().Save()
    frames = {
        "body0": body0, "body1": body1,
        "local_pos0": np.array(joint.GetLocalPos0Attr().Get(), float), "local_pos1": np.array(joint.GetLocalPos1Attr().Get(), float),
        "local_rot0": joint.GetLocalRot0Attr().Get(),
        "lower_m": float(joint.GetLowerLimitAttr().Get()), "upper_m": float(joint.GetUpperLimitAttr().Get()),
        "mass": {k: {"mass_kg": v["mass_kg"], "meshes": v["meshes"]} for k, v in properties.items()},
        "scenes": scenes,
    }
    print(f"[ART author] session={session_path.name} joint={joint_path} body0={body0} {properties[body0]['mass_kg']:.1f}kg body1={body1} {properties[body1]['mass_kg']:.1f}kg limits=[{frames['lower_m']}, {frames['upper_m']}] drive={drive_velocity} m/s", flush=True)
    return stage, frames


def quat_matrix(quat_wxyz: np.ndarray) -> np.ndarray:
    w, x, y, z = quat_wxyz
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
    ])


def read_body(physx: Any, stage: Any, prim_path: str) -> dict[str, np.ndarray]:
    """Actor pose and linear velocity of one rigid body."""
    transform = physx.get_rigidbody_transformation(prim_path)
    if not transform.get("ret_val"):
        raise RuntimeError(f"PhysX holds no rigid body at {prim_path}")
    velocity = stage.GetPrimAtPath(prim_path).GetAttribute("physics:velocity").Get()
    if velocity is None:
        raise RuntimeError(f"velocity attribute missing on {prim_path}")
    rotation = transform["rotation"]
    quat = np.array([float(rotation[3]), float(rotation[0]), float(rotation[1]), float(rotation[2])])
    return {"position": np.asarray(transform["position"], float), "rotation": quat_matrix(quat / np.linalg.norm(quat)), "velocity": np.asarray([velocity[0], velocity[1], velocity[2]], float)}


def run_direction(physx: Any, sim: Any, name: str, session_path: Path, args: argparse.Namespace, sign: float) -> dict[str, Any]:
    """Drive the joint one way past its limit and trace its travel and the pair's momentum."""
    from pxr import UsdUtils

    stage, frames = author_session(session_path, args.scene, args.articulation, args.joint, sign * args.drive_velocity_m_s, args)
    stage_id = UsdUtils.StageCache.Get().Insert(stage).ToLongInt()
    if not sim.attach_stage(stage_id):
        raise RuntimeError(f"attach_stage refused stage_id={stage_id}")
    rot0 = frames["local_rot0"]
    frame_rot0 = quat_matrix(np.array([rot0.GetReal(), *rot0.GetImaginary()], float))
    masses = {k: frames["mass"][k]["mass_kg"] for k in (frames["body0"], frames["body1"])}

    def travel(b0: dict, b1: dict) -> tuple[float, np.ndarray]:
        axis = b0["rotation"] @ frame_rot0[:, 0]
        origin0 = b0["position"] + b0["rotation"] @ frames["local_pos0"]
        origin1 = b1["position"] + b1["rotation"] @ frames["local_pos1"]
        return float((origin1 - origin0) @ axis), axis

    b0, b1 = read_body(physx, stage, frames["body0"]), read_body(physx, stage, frames["body1"])
    d0, _ = travel(b0, b1)
    momentum_scale = masses[frames["body1"]] * args.drive_velocity_m_s
    trace, worst_drift, worst_step, extreme = [], 0.0, 0, 0.0
    started = time.perf_counter()
    for step in range(1, args.steps + 1):
        sim.simulate(args.dt_s, step * args.dt_s)
        sim.fetch_results()
        b0, b1 = read_body(physx, stage, frames["body0"]), read_body(physx, stage, frames["body1"])
        d, _ = travel(b0, b1)
        d -= d0
        momentum = masses[frames["body0"]] * b0["velocity"] + masses[frames["body1"]] * b1["velocity"]
        drift = float(np.linalg.norm(momentum))
        if step >= args.readback_warmup_steps and drift > worst_drift:
            worst_drift, worst_step = drift, step
        extreme = max(extreme, d) if sign > 0 else min(extreme, d)
        if step % args.trace_every == 0 or step == args.steps:
            trace.append({"step": step, "t_s": step * args.dt_s, "travel_m": d, "momentum_kg_m_s": momentum.tolist(), "drift_kg_m_s": drift, "body1_speed_m_s": float(np.linalg.norm(b1["velocity"]))})
            print(f"[ART {name}] step={step}/{args.steps} travel_mm={d * 1e3:.4f} drift={drift:.3e} kg m/s elapsed_s={time.perf_counter() - started:.1f}", flush=True)
    sim.detach_stage()
    stage.GetRootLayer().Save()
    limit = frames["upper_m"] if sign > 0 else frames["lower_m"]
    final = trace[-1]["travel_m"]
    held = (extreme <= limit + args.limit_tolerance_m) if sign > 0 else (extreme >= limit - args.limit_tolerance_m)
    reached = abs(final - limit) <= args.limit_tolerance_m
    return {
        "direction": name, "limit_m": limit, "final_travel_m": final, "extreme_travel_m": extreme, "limit_held": bool(held), "limit_reached": bool(reached),
        "momentum_scale_kg_m_s": momentum_scale, "worst_drift_kg_m_s": worst_drift, "worst_drift_step": worst_step, "drift_fraction": worst_drift / momentum_scale,
        "masses_kg": masses, "meshes": {k: frames["mass"][k]["meshes"] for k in masses}, "physics_scenes": frames["scenes"],
        "session_stage": {"path": str(session_path), "sha256": sha256_file(session_path)}, "trace": trace,
    }


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    started = time.perf_counter()
    for path in (args.scene, args.articulation):
        if not path.is_file():
            raise FileNotFoundError(f"{path} does not exist")
    args.out_dir.mkdir(parents=True, exist_ok=True)
    print(f"[ART start] scene={args.scene} articulation={args.articulation} joint={args.joint} steps={args.steps} dt_s={args.dt_s:.5f} drive={args.drive_velocity_m_s} m/s", flush=True)
    contract = kit_app.load_contract(args.contract)
    app, startup = kit_app.start(contract, "articulation_suite", require_extra=("omni.physx",))
    report: dict[str, Any] = {
        "schema": REPORT_SCHEMA,
        "executed_by": args.executed_by,
        "executed_at_utc": dt.datetime.now(dt.UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "scene": str(args.scene), "scene_sha256": sha256_file(args.scene),
        "articulation": str(args.articulation), "articulation_sha256": sha256_file(args.articulation),
        "joint": args.joint,
        "startup": {"startup_s": startup["startup_s"], "required": startup["required"]},
        "cli": {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
        "status": "FAILED",
    }
    try:
        import carb.settings
        from omni.physx import get_physx_interface, get_physx_simulation_interface
        from omni.physx.bindings._physx import SETTING_UPDATE_TO_USD, SETTING_UPDATE_VELOCITIES_TO_USD

        settings = carb.settings.get_settings()
        settings.set(SETTING_UPDATE_TO_USD, True)
        settings.set(SETTING_UPDATE_VELOCITIES_TO_USD, True)
        physx, sim = get_physx_interface(), get_physx_simulation_interface()
        directions = [run_direction(physx, sim, name, args.out_dir / f"articulation_session_{name}.usda", args, sign) for name, sign in (("upper", 1.0), ("lower", -1.0))]
        report["directions"] = directions
        gate = {
            "limits_held": all(d["limit_held"] for d in directions),
            "limits_reached": all(d["limit_reached"] for d in directions),
            "momentum_bounded": all(d["drift_fraction"] <= args.momentum_tolerance_fraction for d in directions),
        }
        report["gate"] = gate | {"ok": all(gate.values())}
        report["status"] = "MEASURED"
    except Exception as error:  # noqa: BLE001  the report carries the failure; the exit code carries the verdict
        report["failure"] = f"{type(error).__name__}: {error}"
        print(f"[ART fail] {report['failure']}", flush=True)
    finally:
        report["elapsed_s"] = round(time.perf_counter() - started, 3)
        write_json(args.report, report)
        kit_app.shutdown(app)
    print(f"[ART done] status={report['status']} gate_ok={report.get('gate', {}).get('ok', False)} report={args.report} elapsed_s={report['elapsed_s']:.1f}", flush=True)
    return 0 if report["status"] == "MEASURED" else 1


if __name__ == "__main__":
    sys.exit(main())
