"""Start a sized VERITAS survey sweep on a named live session from the Director scene's setup and check its first lit photograph before leaving it to run."""

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from control import SessionClient  # noqa: E402
from probe_live_lamps import photograph_statistics  # noqa: E402
from record_film import action, wait_operation  # noqa: E402

from observatory.common import atomic_json, knob, utc  # noqa: E402


def state(client):
    """The session's observable state, without acting on it."""
    response = client.command("observatory.state")
    result = response.get("result", response)
    return result.get("state", result)


def check_sizing(sizing, commit, accepted_decision):
    """The sweep runs only under a sizing record whose verdict and identity match this commit, or a NO_GO with a named bottleneck the owner accepted in a decision entry."""
    answer = subprocess.run(["jwst-gpu-preflight", "check", "--record", str(sizing), "--identity", f"code_sha={commit}"], capture_output=True, text=True)
    print(answer.stdout.strip() or answer.stderr.strip(), flush=True)
    if answer.returncode == 0:
        return {"verdict": "GO"}
    record = json.loads(Path(sizing).read_text())
    verdict = record.get("verdict") or {}
    if not accepted_decision or verdict.get("go") is not False or not record.get("bottleneck") or record.get("identity", {}).get("code_sha") != commit:
        raise SystemExit(f"sizing record {sizing} refused for code_sha={commit}")
    entry = next((line for line in Path(knob("OBS_DECISIONS_PATH", "/data/groups/digital_twin/decisions.md")).read_text().splitlines() if f" {accepted_decision} " in line), None)
    if entry is None:
        raise SystemExit(f"decision {accepted_decision} is not in the decision log; a NO_GO runs only under an entry that accepts it")
    print(f"survey run NO_GO accepted by {accepted_decision}: bottleneck={record['bottleneck']} reason={verdict.get('reason')}", flush=True)
    return {"verdict": "NO_GO", "bottleneck": record["bottleneck"], "reason": verdict.get("reason"), "accepted_by": accepted_decision, "decision": entry}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--connection", type=Path, required=True)
    parser.add_argument("--attempt", type=Path, required=True)
    parser.add_argument("--session", required=True, help="the session the sweep must run on; any other session in the connection file is refused")
    parser.add_argument("--scene", choices=("inspect_roman", "inspect_jwst"), required=True)
    parser.add_argument("--sizing", type=Path, required=True)
    parser.add_argument("--commit", required=True, help="code sha the sizing record was measured for")
    parser.add_argument("--accepted-no-go", help="decision entry (for example D-363) in which the owner accepted a NO_GO record with its named bottleneck")
    parser.add_argument("--cadence-s", type=float, default=float(knob("OBS_SURVEY_CADENCE_S", 30.0)))
    parser.add_argument("--camera", default=str(knob("OBS_SURVEY_CAMERA", "/World/Inspector/Sensors/PortNavigation")))
    parser.add_argument("--capture-phases", default=str(knob("OBS_SURVEY_CAPTURE_PHASES", "survey")), help="encounter phases photographed; other epochs advance without a capture, and a frame whose target is off the boresight is skipped")
    parser.add_argument("--stall-s", type=float, default=float(knob("OBS_SURVEY_STALL_S", 180.0)), help="no new frame or operation event for this long is a stall; sized from the 16.9 s frame in the sizing record")
    parser.add_argument("--poll-s", type=float, default=float(knob("OBS_SURVEY_POLL_S", 5.0)))
    # twice the lamps-off clipped share of lit pixels on the Roman survey ring (R/outputs/validation/live_lamps/1749d8d8db11428487af01022540e90d/20260923T005036Z/receipt.json)
    parser.add_argument("--max-clipped-share", type=float, default=float(knob("OBS_SURVEY_MAX_CLIPPED_SHARE_OF_LIT", 0.15)))
    parser.add_argument("--min-lit-fraction", type=float, default=float(knob("OBS_SURVEY_MIN_LIT_FRACTION", 0.01)), help="a frame with less of the target lit than this is not the first photograph")
    parser.add_argument("--level-dark", type=float, default=float(knob("OBS_PHOTO_LEVEL_DARK", 8)))
    parser.add_argument("--level-low", type=float, default=float(knob("OBS_PHOTO_LEVEL_LOW", 40)))
    parser.add_argument("--level-high", type=float, default=float(knob("OBS_PHOTO_LEVEL_HIGH", 215)))
    args = parser.parse_args()

    named = json.loads(args.connection.read_text()).get("session")
    if named != args.session:
        raise SystemExit(f"connection names session {named}, not {args.session}; refusing to act on another session")
    sizing_verdict = check_sizing(args.sizing, args.commit, args.accepted_no_go)
    client = SessionClient(args.connection)
    out = args.attempt / "outputs/validation/survey_runs" / args.session / time.strftime("%Y%m%dT%H%M%SZ", time.gmtime())
    out.mkdir(parents=True, exist_ok=True)
    receipt = {"schema": "observatory-survey-run-v1", "session": args.session, "scene": args.scene, "commit": args.commit, "sizing": str(args.sizing), "sizing_verdict": sizing_verdict,
               "cadence_s": args.cadence_s, "camera": args.camera, "started_utc": utc(), "gates": {"max_clipped_share_of_lit": args.max_clipped_share, "min_lit_fraction": args.min_lit_fraction}}
    print(f"survey run session={args.session} scene={args.scene} cadence={args.cadence_s}s camera={args.camera} out={out}", flush=True)

    # the Director scene's own setup, without its play: the scene waits on the encounter to complete, the recorder advances it instead
    script = json.loads((Path(__file__).resolve().parents[2] / "config/observatory" / f"scene_{args.scene}_v1.json").read_text())
    # like the Director scene, whoever owns VERITAS H now releases it before the recorded mission is followed
    release = [("encounter", {"running": False})] if state(client).get("encounter", {}).get("active") else []
    setup = [("pause", {}), *release] + [(name, params) for name, params in script["chapters"][0]["actions"] if name != "play"]
    receipt["setup"] = [{"action": name, "params": params} for name, params in setup]
    for name, params in setup:
        started = time.perf_counter()
        result = action(client, name, **params)
        if result.get("status") == "accepted":
            wait_operation(client, result["operation"], args.stall_s, name)
        print(f"survey run action={name} wall_s={time.perf_counter() - started:.2f}", flush=True)
    before = state(client)
    packet = before.get("encounter", {}).get("packet", {})
    receipt["encounter_at_start"] = {"utc": before.get("clock", {}).get("utc"), "phase": packet.get("phase"), "status": packet.get("status"), "target": before.get("encounter", {}).get("target")}
    phases = [phase for phase in str(args.capture_phases).split(",") if phase]
    receipt["capture_window"] = {"phases": phases, "require_target_in_frame": True}
    result = action(client, "record_sequence", running=True, frames="survey", step_seconds=args.cadence_s, camera_path=args.camera, sampling="encounter", capture_phases=phases, require_target_in_frame=True)
    if result.get("status") != "accepted":
        raise SystemExit(f"record_sequence was not accepted: {result}")
    details = result["result"]
    receipt["sequence"] = {key: details.get(key) for key in ("sequence", "manifest", "frames", "step_tdb_seconds")}
    receipt["operation"] = result.get("operation")
    atomic_json(out / "receipt.json", receipt)
    print(f"survey run sequence={receipt['sequence']}", flush=True)

    manifest = Path(receipt["sequence"]["manifest"])
    seen, last_change = -1, time.monotonic()
    while True:
        record = json.loads(manifest.read_text()) if manifest.is_file() else {"frames": [], "status": "preparing"}
        frames = record.get("frames", [])
        if len(frames) != seen:
            seen, last_change = len(frames), time.monotonic()
        if record.get("status") in ("failed", "stopped"):
            raise SystemExit(f"sequence {record.get('id')} ended {record.get('status')} after {len(frames)} frames")
        lit = None
        for frame in frames:
            rgb = Path(frame["manifest"]).parent / "rgb.png"
            if rgb.is_file():
                stats = photograph_statistics(rgb, args.level_dark, args.level_low, args.level_high)
                if stats["lit_fraction"] >= args.min_lit_fraction:
                    lit = {"index": frame["index"], "et": frame["et"], **stats, "clipped_share_of_lit": stats["fraction_at_255"] / max(stats["lit_fraction"], 1e-12)}
                    break
        if lit is not None:
            break
        if time.monotonic() - last_change > args.stall_s:
            raise SystemExit(f"no new frame for {args.stall_s} s at {len(frames)} frames (status {record.get('status')})")
        print(f"survey run frames={len(frames)} of {record.get('count')} status={record.get('status')} waiting for the first lit photograph", flush=True)
        time.sleep(args.poll_s)

    receipt["first_lit_photograph"] = lit
    receipt["verdict"] = {"clipped_share_of_lit": lit["clipped_share_of_lit"], "midtone_share_of_lit": lit["midtone_share_of_lit"], "photographs_accepted": lit["clipped_share_of_lit"] <= args.max_clipped_share}
    atomic_json(out / "receipt.json", receipt)
    print(f"survey run first lit photograph frame={lit['index']} clipped_share_of_lit={lit['clipped_share_of_lit']:.4f} midtone_share_of_lit={lit['midtone_share_of_lit']:.4f} lit={lit['lit_fraction']:.4f} path={lit['path']}", flush=True)
    if not receipt["verdict"]["photographs_accepted"]:
        action(client, "record_sequence", running=False)
        raise SystemExit(f"first lit photograph clips {lit['clipped_share_of_lit']:.3f} of its lit pixels, above {args.max_clipped_share}; the sequence was asked to stop")
    print(f"survey run accepted; the sequence continues on session {args.session}, receipt={out / 'receipt.json'}", flush=True)


if __name__ == "__main__":
    main()
