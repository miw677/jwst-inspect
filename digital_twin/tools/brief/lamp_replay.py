#!/usr/bin/env python3
"""Replay a recorded encounter's lights: at every interval receipt, what the tracked sensor and the navigation camera saw in shadow, how much of it the lights the session flew made visible, and what the lamp planner would switch on and make visible from the same poses.

Each receipt places VERITAS H, the Sun and the target; the target's thermal-state mesh, the registered alignment and the
composed adapter's lights place every ray in the mesh frame the live planner uses. The session's own lights are judged
at the exposures it flew (declared sensor exposures); the planner's at the light-matched exposures it switches to. The
planner's battery budget follows the receipt's recorded charge, and its energy is integrated over the receipt times.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np

PACKAGE = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PACKAGE / "src"))

from observatory.common import knob  # noqa: E402
from observatory.inspector_exposure import capture_modes  # noqa: E402
from observatory.lamp_planner import Camera, LampPlanner, Light, plan, power_budget, secondary_weight  # noqa: E402
from observatory.tracking import sensor_mounts  # noqa: E402
from observatory.veritas_actuators import STROBE_PREFIX  # noqa: E402


def gain(f_number: float, iso: float, seconds: float) -> float:
    return float(seconds) * float(iso) / float(f_number) ** 2


def adapter_lights(usd: Path) -> dict:
    """Every floodlight pivot and strobe head of the composed adapter in VERITAS H's body frame, with their photometry and travel."""
    from pxr import Gf, Usd, UsdGeom, UsdLux

    stage = Usd.Stage.Open(str(usd))
    scale = UsdGeom.GetStageMetersPerUnit(stage)
    root = next(p for p in stage.Traverse() if p.GetName() == "VeritasH")
    to_body = UsdGeom.Xformable(root).ComputeLocalToWorldTransform(Usd.TimeCode.Default()).GetInverse()
    lights = {}
    for prim in stage.Traverse():
        if not prim.HasAPI(UsdLux.LightAPI):
            continue
        m = UsdGeom.Xformable(prim).ComputeLocalToWorldTransform(Usd.TimeCode.Default()) * to_body
        shaping = UsdLux.ShapingAPI(prim)
        if prim.GetAttribute("inspector:lamp"):
            pan = prim.GetParent().GetParent()
            pivot = UsdGeom.Xformable(pan).ComputeLocalToWorldTransform(Usd.TimeCode.Default()) * to_body
            cone = math.radians(float(shaping.GetShapingConeAngleAttr().Get()))
            lights[str(prim.GetAttribute("inspector:lamp").Get())] = {
                "kind": "flood", "position_body_m": np.array(pivot.Transform(Gf.Vec3d(0, 0, 0)), dtype=float) * scale, "cone": cone, "softness": float(shaping.GetShapingConeSoftnessAttr().Get()),
                "cd": float(prim.GetAttribute("inspector:luminousFluxLm").Get()) / (2 * math.pi * (1 - math.cos(cone))), "power_w": float(prim.GetAttribute("inspector:electricalPowerW").Get()),
                "pan_limits": tuple(pan.GetAttribute("inspector:driveLimitsRad").Get()), "tilt_limits": tuple(prim.GetParent().GetAttribute("inspector:driveLimitsRad").Get()),
                "pivot_record_m": list(pan.GetAttribute("inspector:pivotBodyM").Get())}
        elif prim.HasAttribute("inspector:spot"):
            axis = np.array(m.TransformDir(Gf.Vec3d(0, 0, -1)), dtype=float)
            lights[str(prim.GetAttribute("inspector:spot").Get())] = {
                "kind": "strobe", "position_body_m": np.array(m.Transform(Gf.Vec3d(0, 0, 0)), dtype=float) * scale, "axis_body": axis / np.linalg.norm(axis),
                "cone": math.radians(float(shaping.GetShapingConeAngleAttr().Get())), "softness": float(shaping.GetShapingConeSoftnessAttr().Get()),
                "cd": float(prim.GetAttribute("inspector:targetOnAxisCd").Get())}
    return lights


def alignment(stage_path: Path, target: str) -> np.ndarray:
    from pxr import Usd, UsdGeom

    stage = Usd.Stage.Open(str(stage_path), load=Usd.Stage.LoadNone)
    prim = stage.GetPrimAtPath(f"/World/Bodies/{target}/MetersToStage/GeometryAlignment")
    if not prim:
        raise SystemExit(f"{stage_path} has no registered alignment for {target}")
    return np.asarray(UsdGeom.Xformable(prim).GetLocalTransformation(), dtype=float)


def solar_reference(stage_path: Path) -> tuple[float, float]:
    from pxr import Usd

    stage = Usd.Stage.Open(str(stage_path), load=Usd.Stage.LoadNone)
    light = stage.GetPrimAtPath("/World/Bodies/Sun/SolarRadiance")
    return float(light.GetAttribute("photometric:illuminance").Get()), float(light.GetAttribute("photometric:illuminance:distance").Get())


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--encounter", type=Path, required=True, help="the encounter's interval receipt directory")
    parser.add_argument("--target", required=True)
    parser.add_argument("--attempt", type=Path, required=True, help="the observatory attempt: its stage, LWIR thermal product and adapter")
    parser.add_argument("--vehicle", type=Path, required=True, help="the composed adapter directory (veritas_h.usdc, engineering.json)")
    parser.add_argument("--encounter-config", type=Path, help="the encounter configuration with the battery capacity; config/observatory/encounter_<target>.json by default")
    parser.add_argument("--out", type=Path, required=True, help="output stem; writes <stem>.csv and <stem>.json")
    args = parser.parse_args()
    started = time.perf_counter()
    import warp as wp

    from dtlib import surface_thermal as st
    from observatory.thermal_view import pointer

    device = "cuda:0" if wp.is_cuda_available() else None
    if device is None:
        raise SystemExit("no CUDA device in this process; run inside a GPU allocation")
    print(f"[REPLAY start] target={args.target} encounter={args.encounter} device={wp.get_device(device).name} warp={wp.__version__}", flush=True)
    product = pointer(args.attempt)
    loaded = st.load_state(Path(product["targets"][args.target]["directory"]))
    tris = np.asarray(loaded["state"]["tris"], dtype=np.float64)
    mpu = float(loaded["record"]["meters_per_unit"])
    mesh = wp.Mesh(points=wp.array(tris.reshape(-1, 3).astype(np.float32), dtype=wp.vec3, device=device), indices=wp.array(np.arange(len(tris) * 3, dtype=np.int32), dtype=wp.int32, device=device))
    planner = LampPlanner(mesh, wp.array(st.normals(tris).astype(np.float32), dtype=wp.vec3, device=device), mpu, device)
    stage_path = args.attempt / "outputs/solar_system_observatory.usdc"
    A = alignment(stage_path, args.target)
    A3inv = np.linalg.inv(A[:3, :3])
    E_ref, d_ref = solar_reference(stage_path)
    engineering = json.loads((args.vehicle / "engineering.json").read_text())
    mounts = sensor_mounts(engineering)
    lights_body = adapter_lights(args.vehicle / "veritas_h.usdc")
    strobe_power = float(engineering["geometry_provenance"]["power"]["strobes"]["average_power_each_w"])
    pulse = float(engineering["geometry_provenance"]["power"]["strobes"]["pulse_s"])
    from observatory.veritas_asset import camera_engineering

    declared = {name: camera_engineering(engineering, f"/World/Inspector/Sensors/{name}")["camera"]["resolved"] for name in ("PortTelephoto", "PortNavigation")}
    design = json.loads((PACKAGE / "config/observatory/inspector_design_v2.json").read_text())
    source = json.loads((PACKAGE / "config/observatory/veritas_engineering.json").read_text())["camera"]
    width, height = (n * source["pixel_pitch_m"] for n in source["resolution_pixels"])
    nav_record = {**{k: source[k] for k in ("pixel_pitch_m", "focal_length_m", "source_f_number_range", "source_exposure_range_s", "mounts")},
                  "resolved": {"f_number": source["f_number"]["value"], "exposure_s": source["exposure_s"]["value"], "iso": source["iso"]["value"]},
                  "horizontal_fov_rad": 2 * math.atan(width / (2 * source["focal_length_m"])), "vertical_fov_rad": 2 * math.atan(height / (2 * source["focal_length_m"]))}
    shadow = capture_modes(nav_record, design, 1.0, hdr_step_stops=1.0)["shadow"]
    tele, nav = declared["PortTelephoto"], declared["PortNavigation"]
    ratio = {"strobe": gain(tele["f_number"], tele["iso"], tele["exposure_s"]) / gain(tele["f_number"], tele["iso"], pulse),
             "flood": gain(nav["f_number"], nav["iso"], nav["exposure_s"]) / gain(shadow["f_number"], shadow["iso"], shadow["exposure_s"])}
    visible = knob("OBS_LAMP_VISIBLE_SHARE", 0.25)
    print(f"[REPLAY setup] triangles={len(tris)} mpu={mpu} lights={sorted(lights_body)} strobe_frame_gain={1 / ratio['strobe']:.1f} flood_frame_gain={1 / ratio['flood']:.1f} shadow={shadow['f_number']}/{shadow['exposure_s']:.4f}s", flush=True)

    receipts = []
    for path in args.encounter.glob("*.json"):
        if path.name.endswith((".checkpoint.json", ".failure.json")):
            continue
        record = json.loads(path.read_text())
        if record.get("schema") != "observatory-encounter-interval-v1" or "created_utc" not in record:
            continue
        receipts.append(record)
    receipts.sort(key=lambda r: r["state"]["et"])
    print(f"[REPLAY receipts] {len(receipts)} interval receipts", flush=True)

    def to_mesh_point(p_t):
        return ((np.asarray(p_t) / mpu) - A[3, :3]) @ A3inv

    def to_mesh_dir(d_t):
        d = np.asarray(d_t) @ A3inv
        return d / np.linalg.norm(d)

    config_path = args.encounter_config or PACKAGE / f"config/observatory/encounter_{args.target.lower()}.json"
    config = json.loads(config_path.read_text())
    capacity_wh = float(config["parameters"]["battery_capacity_wh"])
    # the planner's charge is the recorded charge less the extra lamp energy it has drawn so far, so its budget feels its own load
    extra_wh, previous = 0.0, None
    rows, wants, since = [], {}, {}
    on_t, off_t, min_cover, hold = knob("OBS_LAMP_DARK_ON", 0.35), knob("OBS_LAMP_DARK_OFF", 0.15), knob("OBS_LAMP_MIN_COVER", 0.02), knob("OBS_LAMP_MIN_HOLD_S", 3.0)
    for k, record in enumerate(receipts):
        state, env = record["state"], record["environment"]
        track = ((state.get("tracking") or {}).get("track") or {})
        sensor = str(track.get("sensor") or "PortNavigation")
        Rt = np.asarray(env["target"]["body_to_inertial"], dtype=float)
        Rv = np.asarray(state["body_to_inertial"], dtype=float)
        rel = np.asarray(state["relative_com_state"][:3], dtype=float)
        com = np.asarray(state["center_of_mass_body_m"], dtype=float)
        body_to_target = Rt.T @ Rv
        def place(p_body, Rt=Rt, Rv=Rv, rel=rel, com=com):
            return to_mesh_point(Rt.T @ (rel + Rv @ (np.asarray(p_body) - com)))

        sun_body = next(b for b in env["gravitating_bodies"] if b["name"] == "Sun")
        sun_vec = np.asarray(sun_body["state"][:3]) - np.asarray(env["target"]["state"][:3])
        sun = to_mesh_dir(Rt.T @ (sun_vec - rel))
        solar = E_ref * (d_ref / float(np.linalg.norm(sun_vec))) ** 2
        cams = []
        for name, role, kinds, weight, mode in (("PortTelephoto", "tracked", ("strobe", "flood"), 1.0, "strobe"), ("PortNavigation", "navigation", ("flood",), 0.5, "flood")):
            if name == "PortTelephoto" and "Telephoto" not in sensor:
                continue
            m = mounts[name]
            cams.append(Camera(name=name, role=role if not (name == "PortNavigation" and "Navigation" in sensor) else "tracked", position=place(m["position_body_m"]),
                               forward=to_mesh_dir(body_to_target @ m["axis_body"]), up=to_mesh_dir(body_to_target @ m["up_body"]), tan_half_w=math.tan(m["half_fov_rad"][0]),
                               tan_half_h=math.tan(m["half_fov_rad"][1]), need_lux=visible * solar * ratio[mode], kinds=kinds, weight=weight if not (name == "PortNavigation" and "Navigation" in sensor) else 1.0))
        axes_mesh = np.array([to_mesh_dir(body_to_target @ axis) for axis in np.eye(3)])
        lights = []
        for name, row in sorted(lights_body.items()):
            if row["kind"] == "flood":
                lights.append(Light(name=name, kind="flood", position=place(row["position_body_m"]), on_axis_cd=row["cd"] * knob("OBS_LAMP_FLOOD_PROFILE_FACTOR", 1.0), cone_half_rad=row["cone"], softness=row["softness"],
                                    power_w=row["power_w"], body_axes=axes_mesh, pan_limits=row["pan_limits"], tilt_limits=row["tilt_limits"]))
            else:
                lights.append(Light(name=name, kind="strobe", position=place(row["position_body_m"]), axis=to_mesh_dir(body_to_target @ row["axis_body"]), on_axis_cd=row["cd"], cone_half_rad=row["cone"],
                                    softness=row["softness"], power_w=strobe_power))
        if previous is not None:
            extra_wh += (previous["new_power_w"] - previous["old_power_w"]) * (state["et"] - previous["et"]) / 3600.0
        recorded = float((state.get("resources") or {}).get("battery_fraction", float("nan")))
        battery = float(np.clip(recorded - extra_wh / capacity_wh, 0.0, 1.0))
        for camera in cams:
            if camera.role != "tracked":
                camera.weight *= secondary_weight(battery)
        budget = power_budget(battery, strobe_power * sum(1 for x in lights if x.kind == "strobe"), lights[0].power_w if lights and lights[0].kind == "flood" else 0.0, sum(1 for x in lights if x.kind == "flood"))

        def want(name, cover, dark):
            w = False if cover < min_cover else True if dark >= on_t else False if dark <= off_t else wants.get(name, False)
            wants[name] = w
            return w

        result = plan(planner, cams, lights, sun, budget["budget_w"], want)
        wall = datetime.fromisoformat(record["created_utc"]).timestamp()
        chosen = set(result["on"])
        held = {n for n, t in since.items() if wall - t < hold and budget["budget_w"] > 0} - chosen
        final = chosen | held
        since = {n: since.get(n, wall) for n in final}
        # the session's own lights at the exposures it flew: the sensors at their declared exposure, so the need is the sunlit brightness itself
        flown = set((state.get("operator") or {}).get("lamps_on") or [])
        angles = (state.get("operator") or {}).get("lamp_angles") or {}
        old_lights = []
        for light in lights:
            if light.kind == "strobe" and STROBE_PREFIX + light.name in flown:
                old_lights.append(light)
            elif light.kind == "flood" and light.name in flown and light.name in angles:
                from observatory.inspector_aim import beam_direction

                axis_body = beam_direction(math.radians(angles[light.name]["pan_deg"]), math.radians(angles[light.name]["tilt_deg"]))
                old = Light(**{**light.__dict__, "aim": {}})
                old.axis = to_mesh_dir(body_to_target @ axis_body)
                old_lights.append(old)
        tracked = next((c for c in cams if c.role == "tracked"), cams[0])
        report = result["cameras"][tracked.name]
        old_served = None
        if report["wants_light"]:
            samples = planner.samples(tracked, sun, (int(knob("OBS_LAMP_GRID_X", 48)), int(knob("OBS_LAMP_GRID_Y", 40))))
            dark = (samples["hit"] > 0) & (samples["lit"] == 0)
            w = samples["weight"][dark]
            if old_lights and dark.any():
                lux = planner.lux(samples["points"][dark], samples["normals"][dark], old_lights).sum(axis=1)
                old_served = float((w * np.minimum(lux / (visible * solar), 1.0)).sum() / max(w.sum(), 1e-12))
            else:
                old_served = 0.0
        rows.append({"et": state["et"], "wall_utc": record["created_utc"], "sensor": sensor, "area": track.get("area"), "battery_recorded": recorded, "battery": battery, "tier": budget["tier"],
                     "tracked_cover": report["cover"], "tracked_dark": report["dark_share"], "tracked_wants": report["wants_light"],
                     "nav_dark": result["cameras"].get("PortNavigation", {}).get("dark_share"), "old_lights": " ".join(sorted(flown)), "old_power_w": sum(x.power_w for x in old_lights),
                     "old_served": old_served, "new_full": report.get("full_share"), "new_lights": " ".join(sorted(final)), "new_power_w": sum(x.power_w for x in lights if x.name in final), "new_served": report.get("served_share")})
        previous = rows[-1]
        if k % 500 == 0:
            print(f"[REPLAY progress] {k}/{len(receipts)} sensor={sensor} dark={report['dark_share']:.2f} old={rows[-1]['old_lights'] or '-'} new={rows[-1]['new_lights'] or '-'} elapsed_s={time.perf_counter() - started:.0f}", flush=True)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    csv_path = args.out.with_suffix(".csv")
    with csv_path.with_suffix(".tmp").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    csv_path.with_suffix(".tmp").replace(csv_path)
    et = np.array([r["et"] for r in rows])
    dt = np.diff(et, append=et[-1])
    wanting = np.array([r["tracked_wants"] for r in rows])
    old_any = np.array([bool(r["old_lights"]) for r in rows])
    new_any = np.array([bool(r["new_lights"]) for r in rows])
    old_served = np.array([r["old_served"] if r["old_served"] is not None else np.nan for r in rows])
    new_served = np.array([r["new_served"] if r["new_served"] is not None else np.nan for r in rows])
    serve_mark = knob("OBS_LAMP_SERVE_TARGET", 0.85)
    summary = {
        "schema": "brief-lamp-replay-v1", "target": args.target, "encounter": str(args.encounter), "receipts": len(rows), "csv": str(csv_path), "csv_sha256": hashlib.sha256(csv_path.read_bytes()).hexdigest(),
        "knobs": {k: knob(k, d) for k, d in (("OBS_LAMP_VISIBLE_SHARE", 0.25), ("OBS_LAMP_DARK_ON", 0.35), ("OBS_LAMP_DARK_OFF", 0.15), ("OBS_LAMP_SERVE_TARGET", 0.85), ("OBS_LAMP_MIN_HOLD_S", 3.0))},
        "tracked_dark_receipts": int(wanting.sum()),
        "tracked_dark_share_of_time": float((dt * wanting).sum() / dt.sum()),
        "dark_without_any_light_old": int((wanting & ~old_any).sum()), "dark_without_any_light_new": int((wanting & ~new_any).sum()),
        "dark_made_visible_old": int((wanting & (old_served >= serve_mark)).sum()), "dark_made_visible_new": int((wanting & (new_served >= serve_mark)).sum()),
        "mean_served_old": float(np.nanmean(old_served[wanting])) if wanting.any() else None, "mean_served_new": float(np.nanmean(new_served[wanting])) if wanting.any() else None,
        "lamp_energy_wh_old": float((dt * np.array([r["old_power_w"] for r in rows])).sum() / 3600), "lamp_energy_wh_new": float((dt * np.array([r["new_power_w"] for r in rows])).sum() / 3600),
        "battery_capacity_wh": capacity_wh, "battery_min_recorded": float(np.nanmin([r["battery_recorded"] for r in rows])), "battery_min_planner": float(min(r["battery"] for r in rows)),
        "tiers": {tier: int(sum(1 for r in rows if r["tier"] == tier)) for tier in sorted({r["tier"] for r in rows})},
        "simulated_s": float(et[-1] - et[0]), "elapsed_s": time.perf_counter() - started,
    }
    # the replay is evidence only when the code and every input it read are named
    git = ["git", "-C", str(PACKAGE)]

    def digest(path):
        return hashlib.sha256(Path(path).read_bytes()).hexdigest()

    summary["code"] = {"commit": subprocess.run([*git, "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip(),
                       "modified_tracked_files": len(subprocess.run([*git, "status", "--porcelain", "--untracked-files=no"], capture_output=True, text=True).stdout.splitlines())}
    summary["device"] = wp.get_device(device).name
    summary["inputs"] = {"attempt": str(args.attempt), "stage": {"path": str(stage_path), "bytes": stage_path.stat().st_size},
                         "thermal_state": str(product["targets"][args.target]["directory"]),
                         "vehicle": {name: {"path": str(args.vehicle / name), "sha256": digest(args.vehicle / name)} for name in ("veritas_h.usdc", "engineering.json")},
                         "encounter_config": {"path": str(config_path), "sha256": digest(config_path)}}
    args.out.with_suffix(".json").write_text(json.dumps(summary, indent=1) + "\n")
    print(f"[REPLAY done] {json.dumps({k: v for k, v in summary.items() if k not in ('knobs',)})}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
