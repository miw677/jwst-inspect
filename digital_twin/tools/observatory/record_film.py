"""Record a film on a fresh native session: preflight the Console and terrain cache, apply and verify the layout, start the full-display recorder, run the film, stop, review."""

import argparse
import json
import signal
import subprocess
import sys
import time
import uuid
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
from capture_native_window import ConsoleGate, capture
from control import SessionClient
from review_film import review

from observatory.allocation import gpu_cotenants
from observatory.common import atomic_json, knob, sha256, utc
from observatory.film import capture_preflight, load_script
from observatory.film_terrain import preflight as terrain_preflight
from observatory.launching import capture_render_settings
from observatory.native_window import display_environment, maximize_native_window
from observatory.orbit_context import pyramid_preflight

TOOLS = Path(__file__).resolve().parent


def preflight_capture(client, script):
    """Read effective native settings before starting the display recorder or film sampler."""
    code = (
        "import json, os\nimport carb.settings\n"
        f"print(json.dumps(dict(settings={{name: carb.settings.get_settings().get(name) for name in {list(capture_render_settings())!r}}}, "
        "requested_policy=os.environ.get('OBS_CAPTURE_RENDER_POLICY'))), flush=True)"
    )
    response = client.command("simulation.execute_script", {"code": code})
    result = response.get("result", {})
    if response.get("status") != "success" or result.get("status") != "success":
        raise RuntimeError(f"film capture preflight could not read native settings: {response}")
    observed = json.loads(result["stdout"])
    receipt = capture_preflight(script, observed["settings"])
    if receipt["render_policy"]:
        receipt["render_policy"]["requested_policy"] = observed["requested_policy"]
    receipt["observed"] = observed
    return receipt


def action(client, action_name, **params):
    response = client.command("observatory.action", {"action": action_name, **params})
    if response.get("status") != "success":
        raise RuntimeError(f"{action_name}: transport error {response}")
    result = response["result"]
    if result.get("status") == "error":
        raise RuntimeError(f"{action_name} failed: {result.get('message')}")
    return result


def wait_operation(client, identifier, stall_s, what):
    """Wait for an accepted action while it keeps reporting progress; a stalled or failed action is loud."""
    started = time.monotonic()
    last_event = None
    last_change = started
    while True:
        response = client.command("observatory.operation", {"identifier": identifier})
        if response.get("status") != "success":
            raise RuntimeError(f"{what}: operation query failed {response}")
        envelope = response.get("result", response)
        if envelope.get("status") != "success" or "operation" not in envelope:
            raise RuntimeError(f"{what}: operation query refused {envelope}")
        operation = envelope["operation"]
        event = operation.get("event")
        stamp = operation.get("utc")
        if (event, stamp) != last_event:
            last_event = (event, stamp)
            last_change = time.monotonic()
        if event == "action.completed":
            return operation
        if event in ("action.failed", "action.cancelled"):
            raise RuntimeError(f"{what}: {event} {operation.get('message', '')}")
        if time.monotonic() - last_change > stall_s:
            raise RuntimeError(f"{what}: no progress for {stall_s} s (last event {event} at {stamp})")
        time.sleep(knob("OBS_FILM_POLL_S", 1.0))


def wait_recorder_stop(recorder, film_dir, stall_s, poll_s):
    """After SIGTERM the recorder flushes the encoder, counts the frames and hashes the file; wait on that activity, not on a guessed duration."""
    started = time.monotonic()
    last_change = started
    signature = None
    while recorder.poll() is None:
        current = tuple(sorted((path.name, path.stat().st_size, path.stat().st_mtime_ns) for path in Path(film_dir).iterdir() if path.is_file()))
        if current != signature:
            signature = current
            last_change = time.monotonic()
        if time.monotonic() - last_change > stall_s:
            return f"recorder still running with no file change for {stall_s:.0f} s after SIGTERM; left running for inspection"
        time.sleep(poll_s)
    return f"stopped after {time.monotonic() - started:.1f} s"


def wait_terrain(client, stall_s):
    started = time.monotonic()
    last = None
    last_change = started
    while True:
        terrain = action(client, "inspect", tool="terrain")
        result = terrain.get("result", terrain)
        if result.get("failure"):
            raise RuntimeError(f"terrain failed: {result['failure']}")
        signature = (result.get("ready"), result.get("metrics", {}).get("pending"), len(result.get("loaded", [])))
        if signature != last:
            last = signature
            last_change = time.monotonic()
            print(
                f"Film preflight terrain ready={result.get('ready')} pending={result.get('metrics', {}).get('pending')} loaded={len(result.get('loaded', []))} cache={str(result.get('cache_key'))[:12]}",
                flush=True,
            )
        if result.get("ready"):
            return result
        if time.monotonic() - last_change > stall_s:
            raise RuntimeError(f"terrain readiness stalled for {stall_s} s at {signature}")
        time.sleep(knob("OBS_FILM_POLL_S", 1.0))


def wait_idle_card(job_id, quiet_s, wait_s, poll_s):
    """Hold the take until no other job has held the team card for quiet_s seconds; the card's other tenants set the frame rate as much as we do."""
    started = time.monotonic()
    quiet_since = None
    last = None
    while True:
        cotenants = gpu_cotenants(job_id)
        signature = tuple(sorted(row["job_id"] for row in cotenants))
        now = time.monotonic()
        if signature != last:
            last = signature
            names = [f"{row['user']}:{row['name']}({row['job_id']})" for row in cotenants] or "none"
            print(f"Film preflight card tenants={names} waited_s={now - started:.0f}", flush=True)
        if not cotenants:
            quiet_since = quiet_since or now
            if now - quiet_since >= quiet_s:
                return {"status": "idle", "waited_s": now - started, "quiet_s": quiet_s}
        else:
            quiet_since = None
        if now - started >= wait_s:
            return {"status": "occupied", "waited_s": now - started, "cotenants": cotenants}
        time.sleep(poll_s)


def preload_terrain(client, requests, stall_s):
    """Author every tile the film will ask for before recording starts, so no chapter pays the authoring hitch on arrival."""
    receipt = action(client, "terrain_preload", requests=requests)
    result = receipt.get("result", receipt)
    print(f"Film preflight terrain preload requested={result.get('requested')} resident={result.get('resident')} queued={result.get('queued')}", flush=True)
    started = time.monotonic()
    last = None
    last_change = started
    while True:
        terrain = action(client, "inspect", tool="terrain").get("result", {})
        if terrain.get("failure"):
            raise RuntimeError(f"terrain failed during preload: {terrain['failure']}")
        pending = terrain.get("pinned_pending")
        signature = (pending, terrain.get("metrics", {}).get("pending"), len(terrain.get("loaded", [])))
        if signature != last:
            last = signature
            last_change = time.monotonic()
            print(f"Film preflight terrain preload pinned_pending={pending} queue={signature[1]} loaded={signature[2]}", flush=True)
        if pending == 0:
            return {**result, "loaded": signature[2], "elapsed_s": time.monotonic() - started}
        if time.monotonic() - last_change > stall_s:
            raise RuntimeError(f"terrain preload stalled for {stall_s} s at {signature}")
        time.sleep(knob("OBS_FILM_POLL_S", 1.0))


def wait_pyramid(client, stall_s):
    """Annotation curves draw at full resolution until the path importance pyramid is ready; a film never records that slow path."""
    started = time.monotonic()
    last = None
    last_change = started
    while True:
        result = action(client, "inspect", tool="annotations").get("result", {})
        pyramid = result.get("pyramid", {})
        status = pyramid.get("status")
        if status == "disabled":
            raise RuntimeError("the path pyramid is disabled; a film needs it for the rendered frame rate")
        if status == "failed":
            raise RuntimeError(f"path pyramid failed: {pyramid.get('error')}")
        if status != last:
            last = status
            last_change = time.monotonic()
            print(f"Film preflight annotations pyramid status={status} curves={pyramid.get('curves')} elapsed_s={pyramid.get('elapsed_s')}", flush=True)
        if status == "ready":
            return pyramid
        if time.monotonic() - last_change > stall_s:
            raise RuntimeError(f"path pyramid stalled in status {status} for {stall_s} s")
        time.sleep(knob("OBS_FILM_POLL_S", 1.0))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--connection", type=Path, required=True)
    parser.add_argument("--attempt", type=Path, required=True)
    parser.add_argument("--script", required=True, help="film script name under config/observatory")
    parser.add_argument("--layout", default="film_layout_v1")
    parser.add_argument("--prefetch-manifest", type=Path, required=True, help="film terrain prefetch manifest for this script")
    parser.add_argument("--pyramid-manifest", type=Path, required=True, help="path pyramid prefetch manifest covering every year the script declares")
    parser.add_argument("--lead-s", type=float, default=knob("OBS_FILM_LEAD_S", 3.0), help="recorder running before the film starts")
    parser.add_argument("--tail-s", type=float, default=knob("OBS_FILM_TAIL_S", 3.0), help="recorder running after the film completes")
    parser.add_argument("--stall-s", type=float, default=knob("OBS_FILM_ACTION_STALL_S", 120.0))
    parser.add_argument(
        "--rehearsal", action="store_true", help="development only: run on a session whose Console already holds errors; the take is marked unpublishable"
    )
    parser.add_argument(
        "--wait-idle-card-s",
        type=float,
        default=knob("OBS_FILM_COTENANT_WAIT_S", 3600.0),
        help="hold the take until the team card has had no other tenant for OBS_FILM_COTENANT_QUIET_S; 0 records immediately and only records the tenants",
    )
    args = parser.parse_args()
    attempt = args.attempt.resolve()
    take = attempt / "outputs/film_takes" / f"{time.strftime('%Y%m%dT%H%M%SZ', time.gmtime())}_{uuid.uuid4().hex[:8]}"
    take.mkdir(parents=True)
    receipt = {
        "schema": "observatory-film-take-v1",
        "utc": utc(),
        "script": args.script,
        "layout": args.layout,
        "take": str(take),
        "status": "starting",
        "rehearsal": bool(args.rehearsal),
        "publishable": not args.rehearsal,
    }
    atomic_json(take / "take.json", receipt)
    print(f"Film take {take} script={args.script} layout={args.layout}", flush=True)
    with SessionClient(args.connection) as client:
        identity = client.command("observatory.identity")
        if identity.get("status") != "success":
            raise RuntimeError(identity)
        identity = identity["result"]
        session = identity["session"]
        receipt["identity"] = identity
        gate = ConsoleGate(client, session)
        gate.drain()
        receipt["console_before"] = dict(gate.counts)
        if gate.counts["error"] and not args.rehearsal:
            receipt.update(status="refused", reason=f"Console history holds {gate.counts['error']} error(s): {gate.errors[0]['raw'].strip()}")
            atomic_json(take / "take.json", receipt)
            raise SystemExit(receipt["reason"])
        if gate.counts["error"]:
            print(f"Film rehearsal on a session with {gate.counts['error']} prior Console error(s); this take can never be published", flush=True)
        print(f"Film preflight Console errors={gate.counts['error']} warnings={gate.counts['warning']} (history)", flush=True)
        loaded_script = load_script(args.script)
        try:
            receipt["capture_preflight"] = preflight_capture(client, loaded_script["script"])
        except Exception as exc:
            receipt.update(status="refused", reason=str(exc))
            atomic_json(take / "take.json", receipt)
            raise
        print(f"Film preflight scientific_capture_required={receipt['capture_preflight']['scientific_capture_required']} settings={receipt['capture_preflight']['observed']['settings']}", flush=True)
        years = loaded_script["script"]["years"]
        receipt["script"] = {"path": loaded_script["path"], "playback": loaded_script["script"]["playback"], "sky_states": loaded_script["sky_states"]}
        receipt["pyramid_preflight"] = pyramid_preflight(args.pyramid_manifest, years)
        print(f"Film preflight path pyramids prefetched for years={years} manifest={args.pyramid_manifest}", flush=True)
        live = client.command("observatory.state", {})
        clock_year = int(live.get("result", {}).get("calendar", {}).get("year", -1))
        if clock_year not in years:
            raise RuntimeError(f"session clock year {clock_year} is not among the script years {years}; seek before recording")
        receipt["pyramid"] = wait_pyramid(client, args.stall_s)
        terrain = wait_terrain(client, args.stall_s)
        # Kit re-applies its own window size after startup, so the real maximize happens here, right before the layout is measured; the launch record names the mode the session was started for
        launch_record = json.loads((Path(json.loads(args.connection.read_text())["log_directory"]) / "launch.json").read_text())
        sizing = maximize_native_window(
            identity["pid"], environment=display_environment(launch_record), fullscreen=bool(launch_record.get("native_window", {}).get("fullscreen", False))
        )
        receipt["window"] = {key: sizing["after"][key] for key in ("x", "y", "width", "height", "maximized", "fullscreen", "full_display")}
        receipt["window"]["mode"] = sizing["mode"]
        print(f"Film preflight window {sizing['mode']} geometry={receipt['window']}", flush=True)
        terrain_check = terrain_preflight(args.prefetch_manifest, terrain["cache_key"], terrain.get("cache"), script_path=loaded_script["path"])
        receipt["terrain_preflight"] = terrain_check
        print(f"Film preflight terrain prefetch {terrain_check['status']} tiles={terrain_check['tiles']} cache={terrain_check['cache_key'][:12]}", flush=True)
        receipt["terrain_preload"] = preload_terrain(client, json.loads(args.prefetch_manifest.read_text())["requests"], args.stall_s)
        # every heavy spacecraft hierarchy is shown once so the renderer builds it before the take; the LOD rule resumes when the warm frames are spent
        warm = action(client, "warm_assets")
        receipt["asset_warm"] = warm.get("result", warm)
        time.sleep(float(knob("OBS_ASSET_WARM_SETTLE_S", 3.0)))
        print(f"Film preflight heavy assets warmed frames={receipt['asset_warm'].get('frames')} crafts={receipt['asset_warm'].get('crafts')}", flush=True)
        idle = wait_idle_card(identity.get("scheduler_job_id"), knob("OBS_FILM_COTENANT_QUIET_S", 30.0), args.wait_idle_card_s, knob("OBS_FILM_POLL_S", 1.0))
        receipt["card_tenancy"] = idle
        print(f"Film preflight card {idle['status']} after {idle['waited_s']:.0f} s", flush=True)
        if idle["status"] != "idle" and not args.rehearsal:
            receipt["publishable"] = False
            receipt["publishable_reason"] = "another job held the team card when the take started; its frame rates are not this application's"
        layout = action(client, "layout", name=args.layout)
        if layout.get("status") == "accepted":
            layout_result = wait_operation(client, layout["operation"], args.stall_s, "layout")
            receipt["layout"] = layout_result.get("result")
        else:
            receipt["layout"] = layout.get("result")
        layout_receipt = attempt / "logs" / session / "film_layout.json"
        receipt["layout_receipt"] = str(layout_receipt)
        print(f"Film preflight layout applied receipt={layout_receipt}", flush=True)
        time.sleep(knob("OBS_FILM_LAYOUT_SETTLE_S", 2.0))
        screenshot = capture(args.connection, attempt, display=True)
        receipt["layout_screenshot"] = str(screenshot)
        print(f"Film preflight layout screenshot {screenshot}", flush=True)
        recorder = subprocess.Popen(
            [
                sys.executable,
                str(TOOLS / "capture_native_window.py"),
                "--connection",
                str(args.connection),
                "--attempt",
                str(attempt),
                "--record",
                "--display",
                *(["--no-error-gate"] if args.rehearsal else []),
            ],
            stdout=(take / "recorder.log").open("w"),
            stderr=subprocess.STDOUT,
        )
        receipt["recorder_pid"] = recorder.pid
        atomic_json(take / "take.json", receipt)
        film_dir = None
        deadline = time.monotonic() + args.stall_s
        while film_dir is None:
            if recorder.poll() is not None:
                raise RuntimeError(f"recorder exited before recording started; see {take / 'recorder.log'}")
            candidates = sorted((attempt / "outputs/validation/native_film" / session).glob("*/recording.json"), key=lambda p: p.stat().st_mtime)
            for candidate in reversed(candidates):
                data = json.loads(candidate.read_text())
                if data.get("status") == "recording" and data.get("utc", "") >= receipt["utc"]:
                    film_dir = candidate.parent
                    break
            if film_dir is None and time.monotonic() > deadline:
                raise RuntimeError("recorder did not report a recording start")
            time.sleep(0.5)
        receipt["film_dir"] = str(film_dir)
        print(f"Film recorder running dir={film_dir}", flush=True)
        time.sleep(args.lead_s)
        started = action(client, "film", running=True, script=args.script)
        if started.get("status") != "accepted":
            raise RuntimeError(f"film action was not accepted: {started}")
        receipt["film_operation"] = started["operation"]
        receipt["film_run_dir"] = str(attempt / "outputs/film" / session / started["result"]["id"])
        atomic_json(take / "take.json", receipt)
        print(f"Film running operation={started['operation']} run_dir={receipt['film_run_dir']}", flush=True)
        failure = None
        try:
            outcome = wait_operation(client, started["operation"], args.stall_s, "film")
            receipt["film_result"] = outcome.get("result")
        except Exception as exc:
            failure = str(exc)
            receipt["film_failure"] = failure
            print(f"Film failed: {failure}", flush=True)
        time.sleep(args.tail_s)
        if recorder.poll() is None:
            recorder.send_signal(signal.SIGTERM)
            receipt["recorder_stop"] = wait_recorder_stop(recorder, film_dir, knob("OBS_FILM_RECORDER_STALL_S", 120.0), knob("OBS_FILM_POLL_S", 1.0))
        receipt["recorder_returncode"] = recorder.returncode
        recording = json.loads((film_dir / "recording.json").read_text())
        receipt["recording"] = {key: recording.get(key) for key in ("status", "failure", "capture", "sha256", "cadence", "rendered_fps", "console_during")}
        gate.drain()
        receipt["console_after"] = dict(gate.counts)
    if failure or recording.get("status") != "recorded":
        receipt.update(status="failed")
        atomic_json(take / "take.json", receipt)
        raise SystemExit(f"take failed: film={failure} recording={recording.get('status')} {recording.get('failure')}")
    result = review(film_dir, receipt["film_run_dir"], attempt / "logs/activity.jsonl", layout_receipt, take / "review")
    receipt["review"] = {
        "path": str(take / "review/review.json"),
        "status": result["status"],
        "problems": result["problems"],
        "sha256": sha256(take / "review/review.json"),
    }
    receipt["fps_per_chapter"] = result["fps_per_chapter"]
    receipt.update(status="reviewed", review_status=result["status"], finished_utc=utc())
    atomic_json(take / "take.json", receipt)
    print(f"Film take finished review={result['status']} take={take / 'take.json'} film={recording.get('capture')}", flush=True)
    return 0 if result["status"] == "passed" else 1


if __name__ == "__main__":
    sys.exit(main())
