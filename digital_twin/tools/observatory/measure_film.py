"""Per-chapter film measurement: run the script with the recorder detached under an in-session sampler, then compare with a recorded take chapter by chapter and write the sizing record the film's GPU allocation is judged against."""

import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from capture_native_window import ConsoleGate
from control import SessionClient
from record_film import action, preflight_capture, wait_idle_card, wait_operation

from observatory.common import atomic_json, knob, sha256, utc
from observatory.film import load_script
from observatory.film_metrics import SCHEMA, acknowledgement_latencies, aggregate, chapter_windows, compare, read_samples, sampler_source

STOP_SOURCE = """
from observatory.runtime import Runtime
r = Runtime.active_instance
stop = getattr(r, "film_measure_stop", None)
if stop is not None:
    stop()
    del r.film_measure_stop
print("film measure sampler stopped", flush=True)
"""


def execute(client, code, what):
    response = client.command("simulation.execute_script", {"code": code})
    result = response.get("result", {})
    if response.get("status") != "success" or result.get("status") != "success":
        raise RuntimeError(f"{what}: {response}")
    return result.get("stdout", "")


def attached_from_take(take_dir, floor_fps):
    """The recorder-attached half: the take's recorder state samples aggregated by the film run's chapters."""
    take = json.loads((Path(take_dir) / "take.json").read_text())
    film_dir = Path(take["film_dir"])
    run_dir = Path(take["film_run_dir"])
    windows = chapter_windows(read_samples(run_dir / "timeline.jsonl"))
    samples = []
    for row in read_samples(film_dir / "state_samples.jsonl"):
        state = row["state"]
        render = state.get("diagnostics", {}).get("render", {})
        fps = render.get("fps")
        if fps is None:
            continue
        samples.append(
            {
                "utc": row.get("utc") or state.get("utc"),
                "chapter": None,
                "fps": float(fps),
                "playing": bool(state.get("playing", True)),
                "phase_wall_ms": {name: {"median_ms": value * 1e3, "p95_ms": value * 1e3} for name, value in (render.get("phase_wall_s") or {}).items()},
                "device": None,
                "owned_gpu_utilization": None,
                "process_rss_mib": 0.0,
            }
        )
    return {
        "take": str(take_dir),
        "film_dir": str(film_dir),
        "run_dir": str(run_dir),
        "chapters": aggregate(samples, windows, floor_fps),
        "sample_count": len(samples),
    }


def measurement_comparison(detached, attached, floor_fps, errors=()):
    """Keep frame-rate measurements while applying the shared optional acceptance floor."""
    problems = list(errors)
    if not detached:
        problems.append("detached measurement has no chapters")
    if attached is not None:
        result = compare(detached, attached, floor_fps)
        if not attached or set(detached) != set(attached):
            problems.append("attached and detached chapter measurements are incomplete")
    else:
        result = {"chapters_below_floor": [name for name, row in detached.items() if not row["meets_floor"]["median"]], "floor_fps": floor_fps}
    gating = bool(knob("OBS_FILM_FPS_GATING", 0))
    result.update(fps_gating=gating, problems=problems, verdict="NO_GO" if problems or gating and result["chapters_below_floor"] else "GO")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--connection", type=Path, required=True)
    parser.add_argument("--attempt", type=Path, required=True)
    parser.add_argument("--script", required=True, help="film script name under config/observatory")
    parser.add_argument("--take", type=Path, help="a recorded take directory of the same script for the recorder-attached half")
    parser.add_argument("--stall-s", type=float, default=knob("OBS_FILM_ACTION_STALL_S", 120.0))
    parser.add_argument("--floor-fps", type=float, default=knob("OBS_FILM_FPS_FLOOR", 30.0))
    parser.add_argument("--wait-idle-card-s", type=float, default=knob("OBS_FILM_COTENANT_WAIT_S", 900.0))
    parser.add_argument("--skip-detached", action="store_true", help="aggregate an existing detached sample file instead of running the script")
    parser.add_argument("--detached-samples", type=Path, help="existing detached sample file when --skip-detached is set")
    args = parser.parse_args()
    attempt = args.attempt.resolve()
    connection = json.loads(args.connection.read_text())
    session = connection["session"]
    out = (
        attempt
        / "outputs/validation/film_measure"
        / session
        / (time.strftime("%Y%m%dT%H%M%SZ", time.gmtime()) + "_" + sha256(Path(load_script(args.script)["path"]))[:8])
    )
    out.mkdir(parents=True, exist_ok=True)
    record = {"schema": SCHEMA, "utc": utc(), "session": session, "script": args.script, "floor_fps": args.floor_fps, "attempt": str(attempt)}
    launch_record = json.loads((Path(connection["log_directory"]) / "launch.json").read_text())
    gpu_uuid = launch_record["gpu"]["uuid"]
    record["gpu_uuid"] = gpu_uuid
    record["launch_native_window"] = launch_record.get("native_window")
    record["launch_render_policy"] = launch_record.get("render_policy")
    with SessionClient(args.connection) as client:
        identity = client.command("observatory.identity", {})["result"]
        record["identity"] = identity
        if not args.skip_detached:
            record["capture_preflight"] = preflight_capture(client, load_script(args.script)["script"])
            gate = ConsoleGate(client, session)
            gate.drain()
            record["console_before"] = dict(gate.counts)
            idle = wait_idle_card(
                identity.get("scheduler_job_id"), knob("OBS_FILM_COTENANT_QUIET_S", 30.0), args.wait_idle_card_s, knob("OBS_FILM_POLL_S", 1.0)
            )
            record["card_tenancy"] = idle
            print(f"Film measure card {idle['status']} after {idle['waited_s']:.0f} s", flush=True)
            samples_path = out / "detached_samples.jsonl"
            print(execute(client, sampler_source(samples_path, gpu_uuid), "sampler").strip(), flush=True)
            started = action(client, "film", running=True, script=args.script)
            if started.get("status") != "accepted":
                raise RuntimeError(f"film action was not accepted: {started}")
            run_dir = attempt / "outputs/film" / session / started["result"]["id"]
            record["detached_run_dir"] = str(run_dir)
            print(f"Film measure detached run operation={started['operation']} run_dir={run_dir}", flush=True)
            failure = None
            try:
                outcome = wait_operation(client, started["operation"], args.stall_s, "film")
                record["detached_result"] = outcome.get("result")
            except Exception as exc:
                failure = str(exc)
                record["detached_failure"] = failure
            print(execute(client, STOP_SOURCE, "sampler stop").strip(), flush=True)
            gate.drain()
            record["console_after"] = dict(gate.counts)
            if failure:
                atomic_json(out / "measurement.json", {**record, "status": "failed"})
                raise SystemExit(f"detached film run failed: {failure}")
        else:
            samples_path = args.detached_samples
            run_dir = None
    detached_samples = read_samples(samples_path)
    windows = chapter_windows(read_samples(run_dir / "timeline.jsonl")) if run_dir else []
    record["detached"] = {
        "samples_path": str(samples_path),
        "sample_count": len(detached_samples),
        "chapters": aggregate(detached_samples, windows, args.floor_fps),
    }
    activity_rows = []
    activity_path = attempt / "logs/activity.jsonl"
    if activity_path.is_file():
        for line in activity_path.read_text().splitlines()[-200000:]:
            try:
                activity_rows.append(json.loads(line))
            except json.JSONDecodeError:
                continue
    record["acknowledgement_latency"] = acknowledgement_latencies(activity_rows, str(run_dir) if run_dir else "")
    if args.take:
        record["attached"] = attached_from_take(args.take, args.floor_fps)
    console_errors = record.get("console_after", {}).get("error", 0)
    record["comparison"] = measurement_comparison(
        record["detached"]["chapters"], record.get("attached", {}).get("chapters"), args.floor_fps,
        errors=[f"native Console reported {console_errors} errors"] if console_errors else [],
    )
    record["status"] = "measured"
    atomic_json(out / "measurement.json", record)
    for chapter, row in record["detached"]["chapters"].items():
        attached = record.get("attached", {}).get("chapters", {}).get(chapter, {}).get("fps", {})
        print(
            f"Film measure chapter={chapter} detached_fps median={row['fps']['median']:.1f} min={row['fps']['min']:.1f} p95={row['fps']['p95']:.1f} owned_sm_median={row['owned_sm_percent']['median']} device_sm_median={row['device_sm_percent']['median']} vram_peak_mib={row['vram_used_mib']['peak']} attached_fps_median={attached.get('median')} floor={args.floor_fps} meets={row['meets_floor']['median']}",
            flush=True,
        )
    print(
        f"Film measure done verdict={record['comparison']['verdict']} fps_gating={record['comparison']['fps_gating']} below_floor={record['comparison']['chapters_below_floor']} problems={record['comparison']['problems']} ack_p95_s={record['acknowledgement_latency']['p95_s']} path={out / 'measurement.json'}",
        flush=True,
    )
    return 0 if record["comparison"]["verdict"] == "GO" else 1


if __name__ == "__main__":
    sys.exit(main())
