#!/usr/bin/env python
"""Fly the scripted inspection controller through PhysX against the published scene's authored UsdPhysics overlay.

Three measured phases inside one Kit session, each producing evidence the host episode cannot:
  flight   the ScriptedInspector force commands drive a dynamic rigid body integrated by PhysX (omni.physx),
           positions read back through get_rigidbody_transformation and velocities through the physics:velocity
           attribute PhysX writes to USD, cross-checked against the finite-difference of positions.
  raycast  a closest-hit query from the inspector toward the target centre must land on an authored collider,
           proving the overlay's collision shapes are live in the PhysX scene, not just authored attributes.
  contact  a probe body launched at the hit point must raise CONTACT_FOUND through PhysxContactReportAPI, with
           contact positions, normals, impulses and collider paths recorded per event.

The whole session records an OmniPVD trace (omni.physx.pvd) and the session stage with PhysX-written transforms
is saved as a layer, so the run is replayable. Every interface call below matches the pybind signatures probed
inside the pinned image (runs/*_probe_physx_sig/sig_probe.json). Zone radii and the target centre come from the
scene, the controller and coverage maths are imported from programs.scripted_episode, unchanged.
"""

from __future__ import annotations

import argparse
import datetime as dt
import getpass
import json
import os
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

from programs import kit_app
from programs.scripted_episode import EpisodeConfig, ScriptedInspector, fib_sphere, read_zones, sha256_file, write_json

REPORT_SCHEMA = "physx_episode_v1"


class ControllerView:
    """The attribute surface ScriptedInspector.act reads (pos, vel, t, n), filled from PhysX readbacks each step."""

    def __init__(self, cfg: EpisodeConfig) -> None:
        self.cfg = cfg
        self.n = 1
        self.pos = np.zeros((1, 3))
        self.vel = np.zeros((1, 3))
        self.t = np.zeros(1, int)


def update_coverage(cover: np.ndarray, pos_tc: np.ndarray, patches: np.ndarray, cfg: EpisodeConfig) -> np.ndarray:
    """Same patch-visibility rule as InspectorEnv._update_coverage, applied to one PhysX-integrated position."""
    distance = float(np.linalg.norm(pos_tc)) + 1e-9
    view = -pos_tc / distance
    cosang = -(patches @ view)
    near = abs(distance - cfg.standoff_m) < cfg.standoff_band_m * 1.5
    newly = (cosang > np.cos(np.radians(cfg.cover_fov_deg))) & near
    return cover | newly


def spawn_position(zones: dict[str, Any], cfg: EpisodeConfig, seed: int) -> np.ndarray:
    """Deterministic world-space spawn on the standoff shell, the same draw sequence as InspectorEnv.reset."""
    rng = np.random.default_rng(seed)
    r = cfg.standoff_m + rng.uniform(-cfg.standoff_band_m, cfg.standoff_band_m)
    d = rng.normal(size=3)
    d /= np.linalg.norm(d) + 1e-9
    return np.asarray(zones["target_centre"]) + d * r


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--scene", type=Path, required=True, help="composed root .usd whose sublayers include the UsdPhysics overlay")
    parser.add_argument("--contract", type=Path, required=True, help="kit application contract JSON")
    parser.add_argument("--out-dir", type=Path, required=True, help="directory for the session stage, OmniPVD trace and report")
    parser.add_argument("--report", type=Path, required=True, help="report JSON path")
    parser.add_argument("--steps", type=int, default=int(os.environ.get("DT_PHYSX_STEPS", "600")))
    parser.add_argument("--dt-s", type=float, default=float(os.environ.get("DT_PHYSX_DT_S", str(1.0 / 60.0))), help="PhysX step size; 1/60 s matches the scene's default timeStepsPerSecond")
    parser.add_argument("--seed", type=int, default=int(os.environ.get("DT_SEED", "50")))
    parser.add_argument("--trace-every", type=int, default=int(os.environ.get("DT_PHYSX_TRACE_EVERY", "50")))
    parser.add_argument("--zones-scope", default="/World/Zones")
    parser.add_argument("--keepout-prim", default="KeepOutShell")
    parser.add_argument("--standoff-prim", default="StandoffShell")
    parser.add_argument("--corridor-prim", default="ApproachCorridor")
    parser.add_argument("--world-prim", default="/World")
    parser.add_argument("--centre-exclude", default="Zones,Environment,Looks", help="comma-separated children of the world prim left out of the target bound")
    parser.add_argument("--zone-tolerance", type=float, default=1e-3)
    parser.add_argument("--inspector-prim", default="/World/Inspector")
    parser.add_argument("--inspector-radius-m", type=float, default=float(os.environ.get("DT_PHYSX_INSPECTOR_RADIUS_M", "0.5")))
    parser.add_argument("--mass-kg", type=float, default=EpisodeConfig.mass)
    parser.add_argument("--max-thrust-n", type=float, default=EpisodeConfig.max_thrust)
    parser.add_argument("--vel-limit-mps", type=float, default=EpisodeConfig.vel_limit_mps)
    parser.add_argument("--standoff-band-m", type=float, default=EpisodeConfig.standoff_band_m)
    parser.add_argument("--coverage-patches", type=int, default=EpisodeConfig.n_patches)
    parser.add_argument("--velocity-tolerance-mps", type=float, default=float(os.environ.get("DT_PHYSX_VEL_TOL_MPS", "0.01")), help="max |usd velocity - finite difference| accepted; PhysX symplectic Euler makes them equal in free flight")
    parser.add_argument("--probe-prim", default="/World/ContactProbe")
    parser.add_argument("--probe-offset-m", type=float, default=float(os.environ.get("DT_PHYSX_PROBE_OFFSET_M", "1.0")), help="probe start distance from the hit point along the hit normal")
    parser.add_argument("--probe-speed-mps", type=float, default=float(os.environ.get("DT_PHYSX_PROBE_SPEED_MPS", "2.0")))
    parser.add_argument("--probe-radius-m", type=float, default=float(os.environ.get("DT_PHYSX_PROBE_RADIUS_M", "0.1")))
    parser.add_argument("--probe-mass-kg", type=float, default=float(os.environ.get("DT_PHYSX_PROBE_MASS_KG", "1.0")))
    parser.add_argument("--contact-max-steps", type=int, default=int(os.environ.get("DT_PHYSX_CONTACT_MAX_STEPS", "600")))
    parser.add_argument("--contact-extra-steps", type=int, default=int(os.environ.get("DT_PHYSX_CONTACT_EXTRA_STEPS", "5")), help="steps recorded after the first CONTACT_FOUND so persist/lost events land in the report")
    parser.add_argument("--executed-by", default=getpass.getuser())
    return parser


def author_session_stage(session_path: Path, scene: Path, *, inspector_prim: str, inspector_radius_m: float, mass_kg: float, spawn: np.ndarray) -> Any:
    """One session stage sublayering the published scene, plus the dynamic inspector body; returns the open stage."""
    from pxr import Sdf, Usd, UsdGeom, UsdPhysics

    source = Usd.Stage.Open(str(scene))
    if source is None:
        raise FileNotFoundError(f"stage did not open: {scene}")
    scene_prims = [prim for prim in source.Traverse() if prim.IsA(UsdPhysics.Scene)]
    if not scene_prims:
        raise ValueError(f"{scene} composes no UsdPhysics.Scene; the physics overlay sublayer is missing")
    session_path.parent.mkdir(parents=True, exist_ok=True)
    stage = Usd.Stage.CreateNew(str(session_path))
    stage.GetRootLayer().subLayerPaths.append(str(scene.resolve()))
    UsdGeom.SetStageUpAxis(stage, UsdGeom.GetStageUpAxis(source))
    UsdGeom.SetStageMetersPerUnit(stage, UsdGeom.GetStageMetersPerUnit(source))
    stage.SetDefaultPrim(stage.GetPrimAtPath(source.GetDefaultPrim().GetPath()))
    body = UsdGeom.Xform.Define(stage, inspector_prim)
    UsdGeom.XformCommonAPI(body.GetPrim()).SetTranslate(tuple(float(v) for v in spawn))
    UsdPhysics.RigidBodyAPI.Apply(body.GetPrim())
    UsdPhysics.MassAPI.Apply(body.GetPrim()).CreateMassAttr().Set(float(mass_kg))
    shape = UsdGeom.Sphere.Define(stage, f"{inspector_prim}/Collider")
    shape.GetRadiusAttr().Set(float(inspector_radius_m))
    UsdPhysics.CollisionAPI.Apply(shape.GetPrim()).CreateCollisionEnabledAttr().Set(True)
    stage.GetRootLayer().Save()
    print(f"[PHYSX author] session={session_path.name} physics_scene={scene_prims[0].GetPath()} inspector={inspector_prim} mass_kg={mass_kg} radius_m={inspector_radius_m} spawn={[round(float(v), 3) for v in spawn]}", flush=True)
    return stage


def author_probe(stage: Any, *, probe_prim: str, position: np.ndarray, velocity: np.ndarray, radius_m: float, mass_kg: float) -> None:
    """A contact probe body with an initial velocity toward the surface and contact reporting at zero threshold."""
    from pxr import Gf, Sdf, UsdGeom, UsdPhysics

    body = UsdGeom.Xform.Define(stage, probe_prim)
    UsdGeom.XformCommonAPI(body.GetPrim()).SetTranslate(tuple(float(v) for v in position))
    rigid = UsdPhysics.RigidBodyAPI.Apply(body.GetPrim())
    rigid.CreateVelocityAttr().Set(Gf.Vec3f(*[float(v) for v in velocity]))
    UsdPhysics.MassAPI.Apply(body.GetPrim()).CreateMassAttr().Set(float(mass_kg))
    shape = UsdGeom.Sphere.Define(stage, f"{probe_prim}/Collider")
    shape.GetRadiusAttr().Set(float(radius_m))
    UsdPhysics.CollisionAPI.Apply(shape.GetPrim()).CreateCollisionEnabledAttr().Set(True)
    # PhysxSchema ships only inside the container; the applied-schema name and the attribute it creates were
    # probed there (schema_probe.log), so the identical composition is authored directly and stays host-testable.
    body.GetPrim().AddAppliedSchema("PhysxContactReportAPI")
    body.GetPrim().CreateAttribute("physxContactReport:threshold", Sdf.ValueTypeNames.Float, custom=False).Set(0.0)
    stage.GetRootLayer().Save()
    print(f"[PHYSX author] probe={probe_prim} position={[round(float(v), 3) for v in position]} velocity_mps={[round(float(v), 3) for v in velocity]} radius_m={radius_m} mass_kg={mass_kg} contact_threshold=0.0", flush=True)


def flight_phase(sim: Any, physx: Any, stage: Any, args: argparse.Namespace, cfg: EpisodeConfig, zones: dict[str, Any], stage_id: int, body_path_int: int) -> dict[str, Any]:
    """Force-driven flight through PhysX with per-step readback validation and the coverage/keep-out metrics."""
    import carb

    centre = np.asarray(zones["target_centre"])
    policy = ScriptedInspector(cfg)
    view = ControllerView(cfg)
    patches = fib_sphere(args.coverage_patches)
    cover = np.zeros(args.coverage_patches, bool)
    velocity_attr = stage.GetPrimAtPath(args.inspector_prim).GetAttribute("physics:velocity")
    transform = physx.get_rigidbody_transformation(args.inspector_prim)
    if not transform.get("ret_val"):
        raise RuntimeError(f"PhysX holds no rigid body at {args.inspector_prim} after attach; the parser did not accept the inspector")
    position = np.asarray(transform["position"], float)
    velocity = np.zeros(3)
    keepout_entries = 0
    max_speed = 0.0
    standoff_abs_err = 0.0
    velocity_error_max = 0.0
    velocity_checked = 0
    trace: list[dict[str, Any]] = []
    started = time.perf_counter()
    print(f"[PHYSX flight] steps={args.steps} dt_s={args.dt_s:.5f} thrust_n={cfg.max_thrust} mass_kg={cfg.mass} standoff_m={cfg.standoff_m:.3f} keepout_m={cfg.keepout_m:.3f} start={[round(float(v), 3) for v in position]}", flush=True)
    for step in range(1, args.steps + 1):
        view.pos[0] = position - centre
        view.vel[0] = velocity
        view.t[0] = step - 1
        action = policy.act(view)[0]
        force = np.clip(action[:3], -1, 1) * cfg.max_thrust
        sim.apply_force_at_pos(stage_id, body_path_int, carb.Float3(*[float(v) for v in force]), carb.Float3(*[float(v) for v in position]), "Force")
        sim.simulate(args.dt_s, step * args.dt_s)
        sim.fetch_results()
        transform = physx.get_rigidbody_transformation(args.inspector_prim)
        if not transform.get("ret_val"):
            raise RuntimeError(f"rigid body transformation lost at step {step} for {args.inspector_prim}")
        new_position = np.asarray(transform["position"], float)
        usd_velocity = velocity_attr.Get()
        if usd_velocity is None:
            raise RuntimeError(f"physics:velocity not written back to USD at step {step}; updateVelocitiesToUsd is not effective")
        usd_velocity = np.asarray([usd_velocity[0], usd_velocity[1], usd_velocity[2]], float)
        finite_difference = (new_position - position) / args.dt_s
        velocity_error_max = max(velocity_error_max, float(np.max(np.abs(usd_velocity - finite_difference))))
        velocity_checked += 1
        position, velocity = new_position, usd_velocity
        distance = float(np.linalg.norm(position - centre))
        speed = float(np.linalg.norm(velocity))
        keepout_entries += int(distance < cfg.keepout_m)
        max_speed = max(max_speed, speed)
        standoff_abs_err += abs(distance - cfg.standoff_m)
        cover = update_coverage(cover, position - centre, patches, cfg)
        if step % args.trace_every == 0 or step == args.steps:
            trace.append({"step": step, "position": [float(v) for v in position], "distance_m": distance, "speed_mps": speed, "coverage": float(cover.mean()), "in_keepout": bool(distance < cfg.keepout_m)})
            print(f"[PHYSX flight] step={step}/{args.steps} distance_m={distance:.3f} speed_mps={speed:.4f} coverage={cover.mean():.4f} keepout_entries={keepout_entries} vel_err_max_mps={velocity_error_max:.2e} elapsed_s={time.perf_counter() - started:.1f}", flush=True)
    return {
        "steps": args.steps,
        "dt_s": args.dt_s,
        "keepout_entries": keepout_entries,
        "max_speed_mps": max_speed,
        "vel_limit_mps": cfg.vel_limit_mps,
        "standoff_mae_fraction": standoff_abs_err / args.steps / cfg.standoff_m,
        "coverage_fraction": float(cover.mean()),
        "velocity_readback": {"checked_steps": velocity_checked, "max_abs_error_mps": velocity_error_max, "tolerance_mps": args.velocity_tolerance_mps, "ok": velocity_error_max <= args.velocity_tolerance_mps},
        "final_position": [float(v) for v in position],
        "final_speed_mps": float(np.linalg.norm(velocity)),
        "trace": trace,
        "elapsed_s": round(time.perf_counter() - started, 3),
    }


def raycast_phase(query: Any, position: np.ndarray, centre: np.ndarray, distance: float) -> dict[str, Any]:
    """Closest-hit raycast from the inspector toward the target centre against the live collider set."""
    import carb

    direction = centre - position
    direction = direction / (np.linalg.norm(direction) + 1e-12)
    hit = query.raycast_closest(carb.Float3(*[float(v) for v in position]), carb.Float3(*[float(v) for v in direction]), float(distance))
    record: dict[str, Any] = {"origin": [float(v) for v in position], "direction": [float(v) for v in direction], "max_distance_m": float(distance), "hit": bool(hit.get("hit", bool(hit.get("collision"))))}
    if record["hit"]:
        record.update({
            "position": [float(v) for v in hit["position"]],
            "normal": [float(v) for v in hit["normal"]],
            "distance_m": float(hit["distance"]),
            "collider": str(hit.get("collision", "")),
            "rigid_body": str(hit.get("rigidBody", "")),
            "face_index": int(hit.get("faceIndex", -1)),
            "material": str(hit.get("material", "")),
        })
    print(f"[PHYSX raycast] hit={record['hit']} collider={record.get('collider')} distance_m={record.get('distance_m')} normal={record.get('normal')}", flush=True)
    return record


def contact_phase(sim: Any, args: argparse.Namespace) -> dict[str, Any]:
    """Step until PhysxContactReportAPI raises CONTACT_FOUND on the probe, decoding every event and contact point."""
    from omni.physx.bindings._physx import ContactEventType
    from pxr import PhysicsSchemaTools

    events: list[dict[str, Any]] = []
    first_found_step = None
    steps_run = 0
    started = time.perf_counter()
    print(f"[PHYSX contact] max_steps={args.contact_max_steps} extra_steps={args.contact_extra_steps} dt_s={args.dt_s:.5f}", flush=True)
    for step in range(1, args.contact_max_steps + 1):
        sim.simulate(args.dt_s, step * args.dt_s)
        sim.fetch_results()
        steps_run = step
        headers, data = sim.get_contact_report()[:2]
        for header in headers:
            event = {
                "step": step,
                "type": str(ContactEventType(header.type).name),
                "actor0": str(PhysicsSchemaTools.intToSdfPath(header.actor0)),
                "actor1": str(PhysicsSchemaTools.intToSdfPath(header.actor1)),
                "collider0": str(PhysicsSchemaTools.intToSdfPath(header.collider0)),
                "collider1": str(PhysicsSchemaTools.intToSdfPath(header.collider1)),
                "contacts": [],
            }
            for entry in data[header.contact_data_offset : header.contact_data_offset + header.num_contact_data]:
                event["contacts"].append({
                    "position": [float(entry.position.x), float(entry.position.y), float(entry.position.z)],
                    "normal": [float(entry.normal.x), float(entry.normal.y), float(entry.normal.z)],
                    "impulse": [float(entry.impulse.x), float(entry.impulse.y), float(entry.impulse.z)],
                    "separation_m": float(entry.separation),
                    "face_index1": int(entry.face_index1),
                })
            events.append(event)
            if first_found_step is None and event["type"] == "CONTACT_FOUND":
                first_found_step = step
                print(f"[PHYSX contact] CONTACT_FOUND step={step} collider1={event['collider1']} contacts={len(event['contacts'])}", flush=True)
        if first_found_step is not None and step >= first_found_step + args.contact_extra_steps:
            break
    found = [e for e in events if e["type"] == "CONTACT_FOUND"]
    print(f"[PHYSX contact] events={len(events)} found={len(found)} first_found_step={first_found_step} steps_run={steps_run} elapsed_s={time.perf_counter() - started:.1f}", flush=True)
    return {"events": events, "contact_found_events": len(found), "first_found_step": first_found_step, "steps_run": steps_run, "max_steps": args.contact_max_steps, "elapsed_s": round(time.perf_counter() - started, 3)}


def gather_ovd(ovd_dir: Path) -> list[dict[str, Any]]:
    return [{"name": p.name, "bytes": p.stat().st_size} for p in sorted(ovd_dir.glob("*.ovd"))]


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    started = time.perf_counter()
    if not args.scene.is_file():
        raise FileNotFoundError(f"scene {args.scene} does not exist")
    if args.steps < 1 or args.dt_s <= 0:
        raise ValueError(f"steps must be positive and dt_s > 0, got steps={args.steps} dt_s={args.dt_s}")
    args.out_dir.mkdir(parents=True, exist_ok=True)
    ovd_dir = args.out_dir / "omnipvd"
    ovd_dir.mkdir(parents=True, exist_ok=True)
    session_path = args.out_dir / "physx_session.usda"
    print(f"[PHYSX start] scene={args.scene} steps={args.steps} dt_s={args.dt_s:.5f} seed={args.seed} out_dir={args.out_dir} ovd_dir={ovd_dir}", flush=True)

    contract = kit_app.load_contract(args.contract)
    app, startup = kit_app.start(contract, "physx_episode", require_extra=("omni.physx", "omni.physx.pvd"))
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
        from omni.physx import get_physx_interface, get_physx_scene_query_interface, get_physx_simulation_interface
        from omni.physx.bindings._physx import (
            SETTING_OMNIPVD_ENABLED,
            SETTING_OMNIPVD_IS_RECORDING,
            SETTING_OMNIPVD_OVD_RECORDING_DIRECTORY,
            SETTING_UPDATE_TO_USD,
            SETTING_UPDATE_VELOCITIES_TO_USD,
        )
        from pxr import PhysicsSchemaTools, UsdUtils

        settings = carb.settings.get_settings()
        settings.set(SETTING_UPDATE_TO_USD, True)
        settings.set(SETTING_UPDATE_VELOCITIES_TO_USD, True)
        settings.set(SETTING_OMNIPVD_OVD_RECORDING_DIRECTORY, str(ovd_dir))
        settings.set(SETTING_OMNIPVD_ENABLED, True)
        print(f"[PHYSX settings] update_to_usd={settings.get(SETTING_UPDATE_TO_USD)} update_velocities_to_usd={settings.get(SETTING_UPDATE_VELOCITIES_TO_USD)} omnipvd_enabled={settings.get(SETTING_OMNIPVD_ENABLED)} omnipvd_dir={settings.get(SETTING_OMNIPVD_OVD_RECORDING_DIRECTORY)}", flush=True)

        zones = read_zones(args.scene, zones_scope=args.zones_scope, keepout_prim=args.keepout_prim, standoff_prim=args.standoff_prim, corridor_prim=args.corridor_prim, world_prim=args.world_prim, centre_exclude=tuple(p.strip() for p in args.centre_exclude.split(",") if p.strip()), relative_tolerance=args.zone_tolerance)
        if not (zones["keepout_m"] < zones["standoff_m"] < zones["corridor_m"]):
            raise ValueError(f"zone order violated: keepout={zones['keepout_m']} standoff={zones['standoff_m']} corridor={zones['corridor_m']}")
        cfg = EpisodeConfig(dt=args.dt_s, mass=args.mass_kg, max_thrust=args.max_thrust_n, keepout_m=zones["keepout_m"], standoff_m=zones["standoff_m"], standoff_band_m=args.standoff_band_m, max_range_m=zones["corridor_m"], vel_limit_mps=args.vel_limit_mps, episode_len=args.steps, n_patches=args.coverage_patches)
        report["zones"] = zones
        spawn = spawn_position(zones, cfg, args.seed)

        stage = author_session_stage(session_path, args.scene, inspector_prim=args.inspector_prim, inspector_radius_m=args.inspector_radius_m, mass_kg=args.mass_kg, spawn=spawn)
        stage_id = UsdUtils.StageCache.Get().Insert(stage).ToLongInt()
        physx = get_physx_interface()
        sim = get_physx_simulation_interface()
        query = get_physx_scene_query_interface()
        attach_started = time.perf_counter()
        if not sim.attach_stage(stage_id):
            raise RuntimeError(f"attach_stage refused stage_id={stage_id}; the physics parser rejected the session stage")
        attach_s = time.perf_counter() - attach_started
        recording = bool(settings.get(SETTING_OMNIPVD_IS_RECORDING))
        print(f"[PHYSX attach] stage_id={stage_id} attach_s={attach_s:.1f} omnipvd_recording={recording}", flush=True)
        report["attach"] = {"stage_id": stage_id, "elapsed_s": round(attach_s, 3), "omnipvd_recording": recording}

        body_path_int = PhysicsSchemaTools.sdfPathToInt(args.inspector_prim)
        report["flight"] = flight_phase(sim, physx, stage, args, cfg, zones, stage_id, body_path_int)
        final_position = np.asarray(report["flight"]["final_position"])
        centre = np.asarray(zones["target_centre"])
        report["raycast"] = raycast_phase(query, final_position, centre, zones["corridor_m"] * 2.0)
        if not report["raycast"]["hit"]:
            raise RuntimeError(f"raycast from {report['raycast']['origin']} toward the target centre hit no collider within {report['raycast']['max_distance_m']:.1f} m; the physics overlay colliders are not live")

        # The probe is authored while detached so the parser picks it up whole on re-attach; OmniPVD keeps recording per attach.
        sim.detach_stage()
        hit_position = np.asarray(report["raycast"]["position"])
        hit_normal = np.asarray(report["raycast"]["normal"])
        probe_start = hit_position + hit_normal * args.probe_offset_m
        author_probe(stage, probe_prim=args.probe_prim, position=probe_start, velocity=-hit_normal * args.probe_speed_mps, radius_m=args.probe_radius_m, mass_kg=args.probe_mass_kg)
        if not sim.attach_stage(stage_id):
            raise RuntimeError("attach_stage refused the session stage after probe authoring")
        report["contact"] = contact_phase(sim, args)
        sim.detach_stage()

        stage.GetRootLayer().Save()
        report["session_stage"] = {"path": str(session_path), "sha256": sha256_file(session_path)}
        report["omnipvd"] = {"directory": str(ovd_dir), "files": gather_ovd(ovd_dir)}
        gate = {
            "keepout_entries_zero": report["flight"]["keepout_entries"] == 0,
            "speed_under_limit": report["flight"]["max_speed_mps"] <= cfg.vel_limit_mps,
            "velocity_readback_ok": report["flight"]["velocity_readback"]["ok"],
            "raycast_hit": report["raycast"]["hit"],
            "contact_found": report["contact"]["contact_found_events"] >= 1,
            "omnipvd_written": sum(f["bytes"] for f in report["omnipvd"]["files"]) > 0,
        }
        report["gate"] = gate | {"ok": all(gate.values())}
        report["status"] = "MEASURED"
    except Exception as error:  # noqa: BLE001  the report carries the failure; the exit code carries the verdict
        report["failure"] = f"{type(error).__name__}: {error}"
        print(f"[PHYSX fail] {report['failure']}", flush=True)
    finally:
        report["elapsed_s"] = round(time.perf_counter() - started, 3)
        write_json(args.report, report)
        kit_app.shutdown(app)
    gate_ok = report.get("gate", {}).get("ok", False)
    print(f"[PHYSX done] status={report['status']} gate_ok={gate_ok} keepout_entries={report.get('flight', {}).get('keepout_entries')} contact_found={report.get('contact', {}).get('contact_found_events')} ovd_files={len(report.get('omnipvd', {}).get('files', []))} report={args.report} elapsed_s={report['elapsed_s']:.1f}", flush=True)
    return 0 if report["status"] == "MEASURED" else 1


if __name__ == "__main__":
    sys.exit(main())
