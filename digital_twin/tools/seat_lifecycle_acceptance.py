#!/usr/bin/env python3
"""Lifecycle regression for flight stages on a warm seat: open, play, pause, resume, stop, play again, reload, capture, with the physics log audited after every Play."""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from dtlib import seatcontrol  # noqa: E402


def knob(name: str, default: str) -> str:
    """Read one environment knob with a documented default."""
    return os.environ.get(name, default)


DEFAULT_STAGE_ROOT = knob("DT_FLIGHT_STAGE_ROOT", "/data/shared/assets/digital_twin/flight_stages/versions/v6")
DEFAULT_STAGES = knob("DT_LIFECYCLE_STAGES", "flight_stage_jwst.usda,flight_stage_jwst_epoch.usda,flight_stage_roman.usda,flight_stage_roman_epoch.usda")
OBSERVE_S = float(knob("DT_LIFECYCLE_PLAY_OBSERVE_S", "3"))
SETTLE_S = float(knob("DT_LIFECYCLE_SETTLE_S", "1"))


def timeline(client: seatcontrol.SeatClient, action: str) -> dict:
    """Drive the timeline through the project tool so the action is ledgered like every other seat command."""
    return client.call("jwst.seek_epoch", {"action": action})


def playing(client: seatcontrol.SeatClient) -> bool:
    """Timeline state read back from the seat, not assumed from the command we sent."""
    return client.call("simulation.get_state", {}).get("timeline_state") == "playing"


def manager_view(client: seatcontrol.SeatClient) -> dict:
    """SimulationManager registry and tensor-view readback as the extension reports them."""
    return client.call("jwst.get_demo_state", {}).get("physics_manager", {})


def play_and_audit(client: seatcontrol.SeatClient, label: str) -> dict:
    """Play, hold the observation window, read the view and the logs since Play, then report."""
    timeline(client, "play")
    client.wait_until(lambda: playing(client), label=f"{label}: timeline playing")
    time.sleep(OBSERVE_S)
    view = manager_view(client)
    lines = client.logs(since_last_play=True)
    failures = seatcontrol.physics_failures(lines)
    errors = seatcontrol.error_lines(lines)
    state = client.call("simulation.get_state", {})
    row = {"step": label, "playing": state.get("timeline_state"), "time_s": state.get("current_time"),
           "view": view.get("view"), "view_error": view.get("view_error"), "registered_scenes": view.get("registered_scenes"),
           "physics_failures": failures, "other_errors": errors, "ok": not failures and not view.get("view_error")}
    print(f"  {label}: playing={row['playing']} time_s={row['time_s']} view={row['view']} failures={len(failures)} errors={len(errors)}")
    return row


def run_stage(client: seatcontrol.SeatClient, stage: str, capture_dir: str) -> dict:
    """The full lifecycle for one stage; every step is read back from the seat."""
    t0 = time.time()
    print(f"stage {stage}")
    steps = []
    opened = client.call("jwst.open_stage", {"path": stage})
    stage_ok = bool(opened["stage"]["ok"]) and bool(opened["physics"]["ok"])
    steps.append({"step": "open", "ok": stage_ok, "action": opened["action"], "prims": opened["stage"]["prims"],
                  "time_range": opened["stage"]["time_range"], "composed_scenes": opened["physics"]["composed_scenes"],
                  "registered_scenes": opened["physics"]["manager"].get("registered_scenes"), "elapsed_ms": opened["elapsed_ms"]})
    print(f"  open: {opened['action']} prims={opened['stage']['prims']} range={opened['stage']['time_range']} scenes={opened['physics']['composed_scenes']} elapsed_ms={opened['elapsed_ms']}")
    time.sleep(SETTLE_S)
    steps.append(play_and_audit(client, "play"))
    timeline(client, "pause")
    client.wait_until(lambda: not playing(client), label="paused")
    paused_time = client.call("simulation.get_state", {}).get("current_time")
    steps.append({"step": "pause", "ok": True, "time_s": paused_time})
    print(f"  pause: time_s={paused_time}")
    steps.append(play_and_audit(client, "resume"))
    timeline(client, "stop")
    client.wait_until(lambda: not playing(client), label="stopped")
    stopped_time = client.call("simulation.get_state", {}).get("current_time")
    steps.append({"step": "stop", "ok": True, "time_s": stopped_time})
    print(f"  stop: time_s={stopped_time}")
    time.sleep(SETTLE_S)
    steps.append(play_and_audit(client, "play_again"))
    timeline(client, "stop")
    client.wait_until(lambda: not playing(client), label="stopped after play_again")
    reopened = client.call("jwst.open_stage", {"path": stage, "force": True})
    steps.append({"step": "reload", "ok": bool(reopened["stage"]["ok"]) and bool(reopened["physics"]["ok"]),
                  "action": reopened["action"], "elapsed_ms": reopened["elapsed_ms"],
                  "registered_scenes": reopened["physics"]["manager"].get("registered_scenes")})
    print(f"  reload: {reopened['action']} elapsed_ms={reopened['elapsed_ms']} registered={reopened['physics']['manager'].get('registered_scenes')}")
    time.sleep(SETTLE_S)
    steps.append(play_and_audit(client, "play_after_reload"))
    timeline(client, "stop")
    client.wait_until(lambda: not playing(client), label="stopped after reload")
    capture = client.call("jwst.capture_demo_frame", {"out_dir": capture_dir})
    steps.append({"step": "capture", "ok": bool(capture.get("image")), "image": capture.get("image"), "camera": capture.get("camera"),
                  "resolution": capture.get("resolution"), "renderer": capture.get("renderer")})
    print(f"  capture: {capture.get('image')} camera={capture.get('camera')} renderer={capture.get('renderer')}")
    ok = all(s["ok"] for s in steps)
    print(f"stage {Path(stage).name}: {'PASS' if ok else 'FAIL'} in {time.time() - t0:.1f}s")
    return {"stage": stage, "ok": ok, "elapsed_s": round(time.time() - t0, 1), "steps": steps}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seat", default=knob("DT_SEAT", "spare"))
    parser.add_argument("--stage-root", default=DEFAULT_STAGE_ROOT)
    parser.add_argument("--stages", default=DEFAULT_STAGES, help="comma-separated stage file names under --stage-root, or absolute paths")
    parser.add_argument("--out", default=knob("DT_LIFECYCLE_OUT", ""), help="json report path; default under the scratch demo_diag root")
    parser.add_argument("--capture-dir", default=knob("DT_LIFECYCLE_CAPTURE_DIR", ""))
    args = parser.parse_args()
    stamp = time.strftime("%Y%m%dT%H%M%SZ", time.gmtime())
    scratch = Path(knob("DT_SCRATCH_ROOT", f"{os.environ.get('JWST_SCRATCH_ROOT') or '/data/scratch2'}/{os.environ.get('USER', 'apmc5')}/digital_twin")) / "demo_diag"
    out = Path(args.out) if args.out else scratch / f"lifecycle_{args.seat}_{stamp}.json"
    capture_dir = args.capture_dir or str(scratch / f"lifecycle_{args.seat}_{stamp}_frames")
    stages = [s if s.startswith("/") else str(Path(args.stage_root) / s) for s in args.stages.split(",") if s]
    lease = seatcontrol.checkout_seat(args.seat)
    print(f"seat {args.seat}: lease ok={lease.get('ok')} detail={lease.get('detail')} stage={lease.get('stage')}")
    if not lease.get("ok"):
        return 2
    client = seatcontrol.SeatClient.for_seat(args.seat)
    info = client.call("scene.get_info", {})
    print(f"seat {args.seat}: port={client.port} stage={info.get('stage_path')} prims={info.get('prim_count')} observe_s={OBSERVE_S}")
    report = {"seat": args.seat, "port": client.port, "started_utc": stamp, "observe_s": OBSERVE_S, "stages": []}
    for stage in stages:
        report["stages"].append(run_stage(client, stage, capture_dir))
    report["ok"] = all(s["ok"] for s in report["stages"])
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(report, indent=1, default=str))
    tmp.replace(out)
    print(f"report {out} ok={report['ok']} stages={len(report['stages'])} captures={capture_dir}")
    client.close()
    return 0 if report["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
