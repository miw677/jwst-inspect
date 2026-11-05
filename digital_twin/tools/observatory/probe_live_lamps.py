"""On a live session, set up an encounter paused at its handover, time one solver-owned step chained in one worker exchange against the same interval taken one environment interval at a time, and capture the mounted camera with the inspector's floodlights as composed and switched off, so the lamps' share of a photograph is measured on the real vehicle and target."""

import argparse
import json
import sys
import time
from datetime import UTC, datetime
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from control import SessionClient
from record_film import action, wait_operation

from observatory.common import atomic_json, knob, sha256

SCHEMA = "observatory-live-lamp-probe-v1"


def run(client, name, stall_s, **params):
    """Dispatch one action and wait for it when it is accepted rather than finished; returns the completed result and the wall it took."""
    started = time.perf_counter()
    result = action(client, name, **params)
    if result.get("status") == "accepted":
        operation = wait_operation(client, result["operation"], stall_s, name)
        result = {"status": "success", **(operation.get("result") or {}), "operation": result["operation"]}
    wall = time.perf_counter() - started
    print(f"live lamp probe action={name} params={params} wall_s={wall:.3f} status={result.get('status')}", flush=True)
    return result, wall


def script(client, code, what):
    """Run a session script and return its stdout; a failed script is loud."""
    response = client.command("simulation.execute_script", {"code": code})
    result = response.get("result", {})
    if response.get("status") != "success" or result.get("status") != "success":
        raise RuntimeError(f"{what}: {result.get('message') or response}")
    return result.get("stdout", "")


LIGHTS = """
import json
import omni.usd
from pxr import Usd, UsdGeom, UsdLux
stage = omni.usd.get_context().get_stage()
root = stage.GetPrimAtPath("/World/Inspector")
if not root:
    raise RuntimeError("no inspector composition on the live stage")
rows = []
for prim in Usd.PrimRange(root):
    if prim.GetTypeName().endswith("Light"):
        world = UsdGeom.Xformable(prim).ComputeLocalToWorldTransform(0)
        mode = prim.GetAttribute("observatory:photometricLightMode")
        rows.append({"path": str(prim.GetPath()), "radius": prim.GetAttribute("inputs:radius").Get(), "power": prim.GetAttribute("photometric:power").Get(),
                     "world_scale": world.ExtractRotationMatrix().GetRow(0).GetLength(), "visibility": UsdGeom.Imageable(prim).ComputeVisibility(),
                     "mode": mode.Get() if mode else None})
print(json.dumps(rows), flush=True)
"""

SET_POWER = """
import omni.usd
from pxr import Sdf, Usd
stage = omni.usd.get_context().get_stage()
count = 0
for prim in Usd.PrimRange(stage.GetPrimAtPath("/World/Inspector")):
    if prim.GetTypeName().endswith("Light") and prim.GetAttribute("photometric:power"):
        source = prim.GetAttribute("observatory:photometricPowerSourceLm")
        if not source:
            source = prim.CreateAttribute("observatory:photometricPowerSourceLm", Sdf.ValueTypeNames.Double)
            source.Set(float(prim.GetAttribute("photometric:power").Get()))
        prim.GetAttribute("photometric:power").Set(float(source.Get()) * {scale})
        count += 1
print(count, flush=True)
"""

RESTORE_POWER = """
import json
import omni.usd
stage = omni.usd.get_context().get_stage()
for path, power in json.loads('{powers}').items():
    stage.GetPrimAtPath(path).GetAttribute("photometric:power").Set(float(power))
print("restored", flush=True)
"""

SET_VISIBILITY = """
import omni.usd
from pxr import Usd, UsdGeom
stage = omni.usd.get_context().get_stage()
count = 0
for prim in Usd.PrimRange(stage.GetPrimAtPath("/World/Inspector")):
    if prim.GetTypeName().endswith("Light"):
        UsdGeom.Imageable(prim).GetVisibilityAttr().Set("{value}")
        count += 1
print(count, flush=True)
"""


def photograph_statistics(rgb_path, level_dark, level_low, level_high):
    """Clipped and dark fractions of the frame and the midtone share of its lit pixels, from the capture's own RGB array."""
    path = Path(rgb_path)
    array = np.load(path) if path.suffix == ".npy" else np.asarray(__import__("PIL.Image", fromlist=["Image"]).open(path))
    rgb = array[..., :3].astype(np.float64)
    peak = rgb.max(axis=-1)
    lit = peak > level_dark
    midtone = lit & (peak > level_low) & (peak < level_high)
    return {
        "path": str(path),
        "sha256": sha256(path),
        "shape": list(array.shape),
        "fraction_at_255": float(np.mean(peak >= 255)),
        "fraction_dark": float(np.mean(~lit)),
        "lit_fraction": float(np.mean(lit)),
        "midtone_share_of_lit": float(midtone.sum() / max(1, lit.sum())),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--connection", type=Path, required=True)
    parser.add_argument("--attempt", type=Path, required=True)
    parser.add_argument("--handover-utc", default=str(knob("OBS_LIVE_LAMP_HANDOVER_UTC", "2026-10-06T12:10:50")), help="epoch the encounter hands over at (the Inspect Roman scene's seek)")
    parser.add_argument("--encounter-config", default=str(knob("OBS_LIVE_LAMP_ENCOUNTER", "encounter_roman.json")))
    parser.add_argument("--camera", default=str(knob("OBS_LIVE_LAMP_CAMERA", "/World/Inspector/Sensors/PortNavigation")))
    parser.add_argument("--step-s", type=float, default=float(knob("OBS_LIVE_LAMP_STEP_S", 30.0)), help="solver-owned step timed chained and then as environment intervals")
    parser.add_argument("--stall-s", type=float, default=float(knob("OBS_LIVE_LAMP_STALL_S", 300.0)))
    parser.add_argument("--no-setup", action="store_true", help="the encounter is already running on the session; skip the handover setup and the step timing")
    parser.add_argument("--play-wall-s", type=float, default=float(knob("OBS_LIVE_LAMP_PLAY_WALL_S", 0.0)), help="wall seconds to play before the captures, so the camera reaches the survey ring")
    parser.add_argument("--advance-step-s", type=float, default=float(knob("OBS_LIVE_LAMP_ADVANCE_STEP_S", 30.0)), help="chained step used to reach the survey ring with the target in frame")
    parser.add_argument("--advance-max-steps", type=int, default=int(knob("OBS_LIVE_LAMP_ADVANCE_MAX_STEPS", 40)))
    parser.add_argument("--ladder", default=knob("OBS_LIVE_LAMP_LADDER_S", "5,15,30"), help="chained step lengths timed in the survey phase, the sizing ladder on sub-steps per exchange")
    parser.add_argument("--ladder-repeats", type=int, default=int(knob("OBS_LIVE_LAMP_LADDER_REPEATS", 2)))
    parser.add_argument("--level-dark", type=float, default=float(knob("OBS_PHOTO_LEVEL_DARK", 8.0)))
    parser.add_argument("--level-low", type=float, default=float(knob("OBS_PHOTO_LEVEL_LOW", 40.0)))
    parser.add_argument("--level-high", type=float, default=float(knob("OBS_PHOTO_LEVEL_HIGH", 215.0)))
    args = parser.parse_args()
    client = SessionClient(args.connection)
    identity = client.command("observatory.identity").get("result", {})
    session = identity.get("session")
    out = args.attempt / "outputs/validation/live_lamps" / str(session) / datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    out.mkdir(parents=True, exist_ok=True)
    receipt = {"schema": SCHEMA, "session": session, "pid": identity.get("pid"), "utc": datetime.now(UTC).isoformat(), "arguments": {k: str(v) for k, v in vars(args).items()}, "status": "running"}
    print(f"live lamp probe session={session} out={out}", flush=True)
    setup = []
    # like the Director scene and the survey recorder, whoever owns VERITAS H releases it before the recorded mission is followed
    state = client.command("observatory.state")
    release = (("encounter", {"running": False}),) if state.get("result", state).get("encounter", {}).get("active") else ()
    for name, params in () if args.no_setup else (
        ("pause", {}),
        *release,
        ("rate", {"value": 60.0}),
        ("mission", {"running": True}),
        ("seek", {"utc": args.handover_utc}),
        ("reseed", {}),
        ("encounter", {"running": True, "config": args.encounter_config}),
        ("exposure", {"mode": "daylight"}),
        ("sky", {"enhanced": False}),
        ("focus", {"target": "VERITAS", "preset": "inspector_chase", "transition_s": 4.0}),
    ):
        _, wall = run(client, name, args.stall_s, **params)
        setup.append({"action": name, "params": params, "wall_s": wall})
    receipt["setup"] = setup
    receipt["lights_composed"] = json.loads(script(client, LIGHTS, "read inspector lights").splitlines()[-1])
    atomic_json(out / "receipt.json", receipt)
    if not args.no_setup:
        # the same simulated interval twice: one chained step, then one step per environment interval (the recorder's old path)
        chained, chained_wall = run(client, "step", args.stall_s, seconds=args.step_s)
        interval = float(knob("OBS_LIVE_LAMP_INTERVAL_S", 5.0))
        serial_walls = [run(client, "step", args.stall_s, seconds=interval)[1] for _ in range(int(round(args.step_s / interval)))]
        receipt["step"] = {
            "chained": {"seconds": args.step_s, "wall_s": chained_wall, "result": {k: v for k, v in chained.items() if k in ("epoch", "chained_substeps", "status")}},
            "serial": {"interval_s": interval, "count": len(serial_walls), "wall_s": float(sum(serial_walls)), "walls_s": serial_walls},
            "speedup": float(sum(serial_walls) / chained_wall) if chained_wall > 0 else None,
        }
        atomic_json(out / "receipt.json", receipt)
    if args.play_wall_s > 0:
        run(client, "play", args.stall_s)
        time.sleep(args.play_wall_s)
        run(client, "pause", args.stall_s)
        receipt["played_wall_s"] = args.play_wall_s
    def encounter_view():
        state = client.command("observatory.state")
        state = state.get("result", state)
        state = state.get("state", state)
        packet = state.get("encounter", {}).get("packet", {})
        return {"utc": state.get("clock", {}).get("utc"), "phase": packet.get("phase"), "status": packet.get("status"),
                "clearance_m": packet.get("safety", {}).get("surface_clearance_bound_m"), "in_frame": packet.get("safety", {}).get("camera_target_center_in_frame")}

    advance = []
    view = encounter_view()
    while not (view["phase"] == "survey" and view["in_frame"]) and len(advance) < args.advance_max_steps:
        _, wall = run(client, "step", args.stall_s, seconds=args.advance_step_s)
        view = encounter_view()
        advance.append({"seconds": args.advance_step_s, "wall_s": wall, **view})
        print(f"live lamp probe advance {len(advance)} {view}", flush=True)
    receipt["advance"] = advance
    if not (view["phase"] == "survey" and view["in_frame"]):
        receipt["verdict"] = {"target_in_view": False, "reason": f"no survey frame with the target centred after {len(advance)} steps"}
        atomic_json(out / "receipt.json", receipt)
        raise SystemExit(receipt["verdict"]["reason"])
    ladder = []
    for seconds in [float(value) for value in str(args.ladder).split(",")]:
        for repeat in range(args.ladder_repeats):
            _, wall = run(client, "step", args.stall_s, seconds=seconds)
            ladder.append({"seconds": seconds, "repeat": repeat, "wall_s": wall, "simulated_per_wall": seconds / wall, **encounter_view()})
            print(f"live lamp probe ladder {seconds:g} s wall={wall:.2f}s", flush=True)
    receipt["ladder"] = ladder
    atomic_json(out / "receipt.json", receipt)
    photographs = {}
    # as composed leaves every light as the session authored it; the source state re-applies the asset's own power for comparison; the session ends with the powers it started with
    started = {row["path"]: row["power"] for row in receipt["lights_composed"]}
    states = (("lamps_as_composed", "inherited", None), ("lamps_source_power", "inherited", 1.0), ("lamps_off", "invisible", None))
    for label, visibility, power in states:
        if power is not None:
            script(client, SET_POWER.replace("{scale}", repr(float(power))), f"set floodlight power to source x{power}")
        script(client, SET_VISIBILITY.replace("{value}", visibility), f"set floodlights {visibility}")
        result, wall = run(client, "capture", args.stall_s, camera_path=args.camera)
        rgb = result.get("rgb")
        if not rgb:
            raise RuntimeError(f"capture {label} returned no rgb path: {result}")
        photographs[label] = {"capture_wall_s": wall, "directory": result.get("directory"), **photograph_statistics(rgb, args.level_dark, args.level_low, args.level_high)}
        print(f"live lamp probe photograph={label} {photographs[label]}", flush=True)
        script(client, RESTORE_POWER.replace("{powers}", json.dumps(started)), "restore the starting floodlight power")
    script(client, SET_VISIBILITY.replace("{value}", "inherited"), "restore floodlights")
    restored = {row["path"]: row["power"] for row in json.loads(script(client, LIGHTS, "read inspector lights").splitlines()[-1])}
    if restored != started:
        raise RuntimeError(f"floodlight power not restored: started {started}, now {restored}")
    receipt["photographs"] = photographs
    composed, source, off = photographs["lamps_as_composed"], photographs["lamps_source_power"], photographs["lamps_off"]
    margin = float(knob("OBS_LIVE_LAMP_CLIP_MARGIN", 0.01))
    receipt["verdict"] = {
        "target_in_view": off["lit_fraction"] > 0 or composed["lit_fraction"] > 0,
        "composed_lamps_match_lamps_off_within_margin": abs(composed["fraction_at_255"] - off["fraction_at_255"]) <= margin,
        "source_power_clips_the_photograph": source["fraction_at_255"] > off["fraction_at_255"] + margin,
        "clipped_share_of_lit": {label: row["fraction_at_255"] / max(row["lit_fraction"], 1e-12) for label, row in photographs.items()},
        "midtone_share_of_lit": {label: row["midtone_share_of_lit"] for label, row in photographs.items()},
        "power_restored": True,
    }
    receipt["status"] = "measured"
    atomic_json(out / "receipt.json", receipt)
    print(f"live lamp probe done verdict={receipt['verdict']} receipt={out / 'receipt.json'}", flush=True)


if __name__ == "__main__":
    main()
