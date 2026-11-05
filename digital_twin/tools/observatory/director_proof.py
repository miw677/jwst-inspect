"""Director whole-mission proof on one named live session: each step presses a Director button through its widget's click callback (source button), waits for the dispatched operation on a stall window, checks the resulting state, screenshots the native window and drains the Console; result.json lists every step and stops loudly at the first failure."""

import argparse
import json
import shutil
import sys
import time
from datetime import UTC, datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from capture_native_window import ConsoleGate, _capture
from control import SessionClient

from observatory.common import atomic_json, knob, sha256

SCHEMA = "observatory-director-proof-result-v1"
CONFIG = Path(__file__).resolve().parents[2] / "config/observatory/director_proof_v1.json"

PRESS = """
import json
from observatory.calendar_time import coordinate
from observatory.runtime import Runtime
r = Runtime.active_instance
spec = json.loads(__SPEC__)
day = None
if spec.get("et") is not None:
    civil = coordinate(r.ref, spec["et"])
    if civil["year"] != r.year:
        raise RuntimeError(f"segment epoch lies in {civil['year']} while the Director year is {r.year}")
    r.day_model.set_value(civil["day"])
    day = civil["day"]
matches = [(c, w) for c, w in r.director_controls if c.display_label == spec["label"] and r.director_categories.get(c.identifier) == spec["category"]]
# a camera section repeats its action labels, so a step may name the camera whose button it presses
matches = [(c, w) for c, w in matches if "camera" not in spec or str(c.params.get("camera_path", "")).rsplit("/", 1)[-1] == spec["camera"]]
if len(matches) != 1:
    raise RuntimeError(f"expected one Director button {spec['label']!r} in {spec['category']!r} for camera {spec.get('camera')!r}, found {len(matches)}")
control, widget = matches[0]
before = (r.activity.last_action or {}).get("operation")
widget.call_clicked_fn()
last = r.activity.last_action or {}
print(json.dumps({"control": control.identifier, "action": control.action, "operation": last.get("operation"), "previous_operation": before, "source": last.get("source"), "event": last.get("event"), "day": day}), flush=True)
"""

CONTROL = """
import json
from observatory.runtime import Runtime
r = Runtime.active_instance
spec = json.loads(__SPEC__)
matches = [c for c, w in r.director_controls if c.display_label == spec["label"] and r.director_categories.get(c.identifier) == spec["category"]]
matches = [c for c in matches if "camera" not in spec or str(c.params.get("camera_path", "")).rsplit("/", 1)[-1] == spec["camera"]]
if len(matches) != 1:
    raise RuntimeError(f"expected one Director button {spec['label']!r} in {spec['category']!r} for camera {spec.get('camera')!r}, found {len(matches)}")
print(json.dumps({"control": matches[0].identifier, "action": matches[0].action, "params": dict(matches[0].params)}), flush=True)
"""

STATE = """
import json
from observatory.runtime import Runtime
r = Runtime.active_instance
packet = r.encounter.packet or {}
frame = getattr(r, "photograph_frame", None)
shown = getattr(r, "photograph_shown", None) or {}
print(json.dumps({"focus": r.state().get("focus"), "et": r.snapshot["et"], "encounter_active": r.encounter.active, "encounter_target": getattr(r.encounter, "target", None),
                  "packet_status": packet.get("status"), "packet_phase": packet.get("phase"), "state_kind": packet.get("state_kind"), "segment": (packet.get("segment") or {}).get("name"),
                  "photo_visible": bool(frame is not None and frame.visible), "photo_rgb": shown.get("rgb"), "latest_rgb": (getattr(r, "latest_photograph", None) or {}).get("rgb")}), flush=True)
"""


def script(client, code, what):
    response = client.command("simulation.execute_script", {"code": code})
    result = response.get("result", {})
    if response.get("status") != "success" or result.get("status") != "success":
        raise RuntimeError(f"{what}: {result.get('message') or response}")
    return json.loads(result.get("stdout", "").strip().splitlines()[-1])


ARCHIVE = """
import json
from observatory.runtime import Runtime
r = Runtime.active_instance
archive = getattr(r.encounter, "archive", None)
if archive is None:
    raise RuntimeError("no recorded mission archive owns VERITAS H; the protocol presses Reset before the per-segment steps")
print(json.dumps({"archive": str(archive.manifest_path)}), flush=True)
"""


def film_progress(attempt, session):
    """Newest write to a film progress file of this session: a scene's film rewrites its progress.json every OBS_FILM_PROGRESS_S while it runs."""
    stamps = [path.stat().st_mtime_ns for path in (attempt / "outputs/film" / session).glob("*/progress.json")]
    return max(stamps, default=None)


def wait(client, attempt, session, identifier, stall_s, what):
    """Wait for an operation on a stall window fed by its own events and by the session's film progress writes; a stalled or failed operation is loud."""
    last_seen = None
    last_change = time.monotonic()
    while True:
        operation = client.command("observatory.operation", {"identifier": identifier}).get("result", {}).get("operation")
        if operation is None:
            raise RuntimeError(f"{what}: operation {identifier} is not in the live history")
        if operation.get("event") == "action.completed":
            return operation
        if operation.get("event") in ("action.failed", "action.cancelled"):
            raise RuntimeError(f"{what}: {operation.get('event')} {operation.get('message', '')}")
        seen = (operation.get("event"), operation.get("utc"), film_progress(attempt, session))
        if seen != last_seen:
            last_seen, last_change = seen, time.monotonic()
        if time.monotonic() - last_change > stall_s:
            raise RuntimeError(f"{what}: no operation event and no film progress write for {stall_s} s (last {seen})")
        time.sleep(float(knob("OBS_FILM_POLL_S", 1.0)))


def expand(step, client, result):
    """One protocol step, or one step per segment of the session's mission archive at its midpoint epoch, read when the step is reached."""
    if not step.get("each_archive_segment"):
        return [step]
    path = Path(script(client, ARCHIVE, "read mission archive")["archive"])
    archive = json.loads(path.read_text())
    result.setdefault("archives", []).append({"path": str(path), "sha256": sha256(path)})
    return [{**step, "id": f"{step['id']}_{segment['name']}", "segment": segment["name"], "et": 0.5 * (segment["start_et"] + segment["end_et"])} for segment in archive["segments"]]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--connection", type=Path, required=True)
    parser.add_argument("--attempt", type=Path, required=True)
    parser.add_argument("--session", required=True, help="the session the proof must run on; any other session in the connection file is refused")
    parser.add_argument("--config", type=Path, default=CONFIG)
    parser.add_argument("--stall-s", type=float, default=float(knob("OBS_DIRECTOR_PROOF_STALL_S", 300.0)), help="no new operation event for this long is a stall; scenes report progress every OBS_FILM_PROGRESS_S")
    parser.add_argument("--prior", type=Path, help="an interrupted result.json of this session; its passed steps are carried and not pressed again")
    parser.add_argument("--adopt", action="append", default=[], help="STEP=OPERATION: a button press the interrupted run made and did not record; adopted only if the session's history shows that button's action completed")
    args = parser.parse_args()
    adopted = dict(item.split("=", 1) for item in args.adopt)
    protocol = json.loads(args.config.read_text())
    client = SessionClient(args.connection)
    identity = client.command("observatory.identity")["result"]
    if identity.get("session") != args.session:
        raise SystemExit(f"refusing: the connection names session {identity.get('session')}, not {args.session}")
    out = args.attempt / "outputs/validation/director_controls" / args.session / datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    out.mkdir(parents=True)
    gate = ConsoleGate(client, args.session)
    gate.drain()
    baseline = dict(gate.counts)
    result = {"schema": SCHEMA, "session": args.session, "pid": identity.get("pid"), "config": {"path": str(args.config), "sha256": sha256(args.config)}, "started_utc": datetime.now(UTC).isoformat(),
              "console_before": baseline, "steps": [], "status": "running"}
    carried = set()
    if args.prior:
        prior = json.loads(args.prior.read_text())
        if prior.get("session") != args.session or prior.get("config", {}).get("sha256") != result["config"]["sha256"]:
            raise SystemExit(f"refusing: {args.prior} belongs to session {prior.get('session')} or another protocol")
        result["prior"] = {"path": str(args.prior), "sha256": sha256(args.prior), "status": prior.get("status"), "error": prior.get("error")}
        result["steps"] = [dict(row, carried_from=str(args.prior)) for row in prior["steps"] if row["status"] == "passed"]
        carried = {row["id"] for row in result["steps"]}
    print(f"director proof session={args.session} out={out} console_before={baseline} carried={sorted(carried)} adopted={adopted}", flush=True)
    try:
        for step in (item for entry in protocol["steps"] for item in expand(entry, client, result)):
            if step["id"] in carried:
                continue
            started = time.perf_counter()
            row = {"id": step["id"], "press": step["press"]}
            if "seek" in step:
                seek = script(client, PRESS.replace("__SPEC__", repr(json.dumps({**step["seek"], "et": step["et"]}))), f"{step['id']}: press seek")
                wait(client, args.attempt, args.session, seek["operation"], args.stall_s, f"{step['id']} seek")
                row["seek"] = seek
            if step["id"] in adopted:
                operation = client.command("observatory.operation", {"identifier": adopted[step["id"]]}).get("result", {}).get("operation") or {}
                control = script(client, CONTROL.replace("__SPEC__", repr(json.dumps(step["press"]))), f"{step['id']}: read control")
                scene = (operation.get("result") or {}).get("scene")
                if (operation.get("event") != "action.completed" or operation.get("source") != "button" or operation.get("action") != control["action"]
                        or (control["action"] == "scene" and scene != control["params"].get("name"))):
                    raise RuntimeError(f"{step['id']}: operation {adopted[step['id']]} is not a completed button press of {control}: {operation.get('event')} {operation.get('source')} {operation.get('action')} {scene}")
                pressed = {"operation": adopted[step["id"]], "adopted": True, "source": operation.get("source"), "action": operation.get("action"), "result": operation.get("result")}
            else:
                pressed = script(client, PRESS.replace("__SPEC__", repr(json.dumps(step["press"]))), f"{step['id']}: press")
                if not pressed["operation"] or pressed["operation"] == pressed["previous_operation"] or pressed["source"] != "button":
                    raise RuntimeError(f"{step['id']}: the button dispatched no new button operation: {pressed}")
                operation = wait(client, args.attempt, args.session, pressed["operation"], args.stall_s, step["id"])
            state = script(client, STATE, f"{step['id']}: read state")
            expect = step.get("expect", {})
            failures = []
            for key in ("focus", "encounter_status", "encounter_target"):
                actual = state["packet_status"] if key == "encounter_status" else state[key]
                if key in expect and actual != expect[key]:
                    failures.append(f"{key} {actual!r} against {expect[key]!r}")
            if expect.get("segment") and (state["segment"] != step["segment"] or state["state_kind"] != "recorded"):
                failures.append(f"segment {state['segment']!r} ({state['state_kind']}) against recorded {step['segment']!r}")
            if expect.get("photo_panel") and not (state["photo_visible"] and state["photo_rgb"] and state["photo_rgb"] == state["latest_rgb"] == (operation.get("result") or {}).get("rgb", state["latest_rgb"])):
                failures.append(f"photo panel shows {state['photo_rgb']!r} while the newest capture is {state['latest_rgb']!r}")
            time.sleep(float(knob("OBS_DIRECTOR_PROOF_SETTLE_S", 2.0)))
            image = _capture(client, args.attempt, False, False)
            screenshot = out / f"{len(result['steps']):02d}_{step['id']}.png"
            shutil.copy2(image, screenshot)
            new = gate.drain()
            row.update(pressed=pressed, operation={"event": operation.get("event"), "elapsed_s": operation.get("elapsed_s")}, state=state, screenshot={"path": str(screenshot), "sha256": sha256(screenshot), "source": str(image)},
                       console_errors=[entry.get("message", "")[:400] for entry in new["error"]], elapsed_s=time.perf_counter() - started, status="failed" if failures or new["error"] else "passed", failures=failures)
            result["steps"].append(row)
            atomic_json(out / "result.json", result)
            print(f"director proof step={step['id']} status={row['status']} elapsed_s={row['elapsed_s']:.1f} focus={state['focus']} segment={state['segment']} encounter={state['encounter_target']}:{state['packet_status']} "
                  f"console_errors={len(new['error'])} failures={failures} screenshot={screenshot}", flush=True)
            if row["status"] != "passed":
                raise RuntimeError(f"{step['id']} failed: {failures or row['console_errors']}")
        result["status"] = "passed"
    except Exception as exc:
        result["status"] = "failed"
        result["error"] = f"{type(exc).__name__}: {exc}"
        raise
    finally:
        gate.drain()
        result["console_after"] = dict(gate.counts)
        result["finished_utc"] = datetime.now(UTC).isoformat()
        atomic_json(out / "result.json", result)
        print(f"director proof {result['status']} steps={len(result['steps'])} console_after={result['console_after']} result={out / 'result.json'}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
