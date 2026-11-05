"""Measure motion on the VERITAS H scenes of a live session: per-frame probe windows with GPU and per-thread CPU samples, scored by observatory.motion_metrics."""

import argparse
import json
import subprocess
import sys
import threading
import time
from pathlib import Path

from control import SessionClient, call
from record_film import action, wait_operation
from run_native import validation_script_source

PACKAGE = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PACKAGE / "src"))

from observatory.common import atomic_json, knob, utc  # noqa: E402
from observatory.motion_metrics import summarize  # noqa: E402

PROBE = PACKAGE / "src/observatory/native/native_frame_probe.py"


SETTLING = ("drain", "settle", "wait for", "pending")


def run_steps(client, steps, stall_s, log):
    for name, params in steps:
        # a pause leaves the in-flight snapshot and solver interval to land; an action refused only for that is retried until they have
        deadline = time.monotonic() + float(knob("OBS_MOTION_SETTLE_WAIT_S", 60.0))
        while True:
            try:
                result = action(client, name, **params)
                break
            except RuntimeError as exc:
                if time.monotonic() > deadline or not any(word in str(exc) for word in SETTLING):
                    raise
                time.sleep(0.5)
        if result.get("status") == "accepted":
            wait_operation(client, result["operation"], stall_s, name)
        log.append({"utc": utc(), "action": name, "params": params, "status": result.get("status")})


def gpu_sampler(uuid, stop, rows):
    command = ["nvidia-smi", "-i", uuid, "--query-gpu=timestamp,utilization.gpu,utilization.memory,memory.used,power.draw", "--format=csv,noheader,nounits", "-lms", str(int(knob("OBS_MOTION_GPU_SAMPLE_MS", 100)))]
    process = subprocess.Popen(command, stdout=subprocess.PIPE, text=True)
    try:
        for line in process.stdout:
            if stop.is_set():
                break
            fields = [field.strip() for field in line.split(",")]
            try:
                rows.append({"t": time.monotonic(), "sm_pct": float(fields[1]), "mem_pct": float(fields[2]), "mem_mib": float(fields[3]), "power_w": float(fields[4])})
            except (ValueError, IndexError):
                continue
    finally:
        process.terminate()


def cotenants(uuid, own_pid):
    """Every other compute process on the card when a window starts: another tenant's load lengthens this application's frames."""
    rows = subprocess.run(["nvidia-smi", "--query-compute-apps=gpu_uuid,pid,used_memory,process_name", "--format=csv,noheader,nounits"], capture_output=True, text=True).stdout.splitlines()
    tenants = []
    for line in rows:
        fields = [field.strip() for field in line.split(",")]
        if len(fields) < 4 or fields[0] != uuid or int(fields[1]) == own_pid:
            continue
        owner = subprocess.run(["ps", "-o", "user=,args=", "-p", fields[1]], capture_output=True, text=True).stdout.strip()
        tenants.append({"pid": int(fields[1]), "mib": float(fields[2]), "process": owner[:160]})
    return tenants


def thread_times(pid):
    """CPU seconds per thread of the Kit process, read from /proc (no ptrace)."""
    ticks = 100.0
    times = {}
    for task in Path(f"/proc/{pid}/task").iterdir():
        try:
            stat = (task / "stat").read_text()
            name = stat[stat.index("(") + 1 : stat.rindex(")")]
            fields = stat[stat.rindex(")") + 2 :].split()
            times[task.name] = {"name": name, "cpu_s": (int(fields[11]) + int(fields[12])) / ticks}
        except (FileNotFoundError, ProcessLookupError, ValueError):
            continue
    return times


def thread_share(before, after, wall_s, pid):
    rows = []
    for tid, row in after.items():
        spent = row["cpu_s"] - before.get(tid, {"cpu_s": 0.0})["cpu_s"]
        if spent > 0:
            rows.append({"tid": tid, "name": row["name"], "main": tid == str(pid), "cpu_share": spent / wall_s})
    rows.sort(key=lambda row: -row["cpu_share"])
    return {"top": rows[:12], "total_cores": sum(row["cpu_share"] for row in rows)}


def mark_operator_cuts(frames, actions):
    """Mark the frames an operator's camera action can land on as cuts: every frame sampled while the request was in flight and the first one after it returned."""
    for entry in actions:
        for row in frames:
            if row.get("wall", 0.0) < entry["wall_sent"]:
                continue
            row["cut"] = True
            if row["wall"] > entry["wall_done"]:
                break


def probe_window(client, connection, window, directory, pid, gpu_uuid, stall_s, log):
    directory.mkdir(parents=True, exist_ok=True)
    output = directory / "frames.json"
    prefix = f"frame_probe = {json.dumps({'seconds': window['seconds'], 'output': str(output), 'label': window['name']})}\n"
    stop, gpu_rows = threading.Event(), []
    sampler = threading.Thread(target=gpu_sampler, args=(gpu_uuid, stop, gpu_rows), daemon=True)
    sampler.start()
    tenants = cotenants(gpu_uuid, pid)
    before, started, probe_wall = thread_times(pid), time.monotonic(), time.time()
    response = call(connection, "simulation.execute_script", {"code": prefix + validation_script_source(PROBE)})
    if response.get("status") != "success" or response.get("result", {}).get("status") == "error":
        stop.set()
        raise RuntimeError(f"frame probe refused: {response}")
    # actions the probe must see happen, such as an existing camera transition, are sent once it is recording and not awaited
    for name, params in window.get("during", []):
        sent = time.time()
        result = action(client, name, **params)
        log.append({"utc": utc(), "during": name, "params": params, "status": result.get("status"), "wall_sent": sent, "wall_done": time.time()})
    operator = window.get("operator")
    next_operator = started + operator["every_s"] if operator else None
    deadline = started + window["seconds"] + float(knob("OBS_MOTION_PROBE_GRACE_S", 30.0))
    while not output.exists():
        if time.monotonic() > deadline:
            stop.set()
            raise RuntimeError(f"frame probe wrote nothing within {window['seconds']} s: {output}")
        if next_operator is not None and time.monotonic() >= next_operator and time.monotonic() < started + window["seconds"]:
            name, params = operator["action"]
            sent = time.time()
            result = action(client, name, **params)
            log.append({"utc": utc(), "operator": name, "params": params, "status": result.get("status"), "wall_sent": sent, "wall_done": time.time()})
            next_operator += operator["every_s"]
        time.sleep(0.1)
    wall_s = time.monotonic() - started
    after = thread_times(pid)
    stop.set()
    probe = json.loads(output.read_text())
    if probe.get("failure"):
        raise RuntimeError(f"frame probe failed: {probe['failure']}")
    mark_operator_cuts(probe["frames"], [entry for entry in log if entry.get("wall_sent", 0.0) >= probe_wall])
    atomic_json(output, probe)
    metrics = summarize(probe["frames"])
    metrics["settings"] = probe.get("settings")
    metrics["cotenants"] = tenants
    window_gpu = [row for row in gpu_rows if started <= row["t"] <= started + window["seconds"]]
    if window_gpu:
        sm = sorted(row["sm_pct"] for row in window_gpu)
        metrics["gpu"] = {"samples": len(window_gpu), "sm_pct_median": sm[len(sm) // 2], "sm_pct_mean": sum(sm) / len(sm), "mem_mib_max": max(row["mem_mib"] for row in window_gpu), "power_w_median": sorted(row["power_w"] for row in window_gpu)[len(window_gpu) // 2]}
    metrics["threads"] = thread_share(before, after, wall_s, pid)
    atomic_json(directory / "gpu.json", window_gpu)
    atomic_json(directory / "metrics.json", metrics)
    return metrics


def headline(metrics):
    frames, cadence, tracks, transitions = metrics.get("frames", {}), metrics.get("cadence", {}), metrics.get("tracks", {}), metrics.get("transitions", {})
    veritas = tracks.get("veritas_px", {})
    return {
        "requested_s_per_s": cadence.get("requested_s_per_s"),
        "achieved_s_per_s": cadence.get("achieved_s_per_s"),
        "states_per_s": cadence.get("epochs_per_s"),
        "new_epoch_fraction": cadence.get("new_epoch_fraction"),
        "first_state_s": cadence.get("first_state_s"),
        "encounter_pending_fraction": cadence.get("encounter_pending_fraction"),
        "frame_ms_p50": frames.get("frame_ms_p50"),
        "frame_ms_p99": frames.get("frame_ms_p99"),
        "hitches": frames.get("hitches"),
        "transition_ms_p99": transitions.get("transition_ms_p99"),
        "transition_ms_max": transitions.get("transition_ms_max"),
        "transition_hitches": transitions.get("transition_hitches"),
        "veritas_rms_px": veritas.get("rms_residual_px"),
        "veritas_jumps": veritas.get("jump_steps"),
        "gpu_sm_pct_median": metrics.get("gpu", {}).get("sm_pct_median"),
        "main_thread_share": next((row["cpu_share"] for row in metrics.get("threads", {}).get("top", []) if row["main"]), None),
        "cotenant_mib": sum(row["mib"] for row in metrics.get("cotenants", [])),
    }


def apply_variant(connection, variant):
    """Set carb settings and knob environment in the live session for a variant, and read the settings back."""
    code = (
        "import os,json,carb.settings\n"
        f"variant=json.loads({json.dumps(json.dumps(variant))})\n"
        "s=carb.settings.get_settings()\n"
        "for key,value in variant.get('settings',{}).items(): s.set(key,value)\n"
        "for key,value in variant.get('environ',{}).items(): os.environ[key]=str(value)\n"
        "print('variant applied', json.dumps({key:s.get(key) for key in variant.get('settings',{})}), json.dumps({key:os.environ.get(key) for key in variant.get('environ',{})}))\n"
    )
    response = call(connection, "simulation.execute_script", {"code": code})
    if response.get("status") != "success" or response.get("result", {}).get("status") == "error":
        raise RuntimeError(f"variant refused: {response}")
    return response.get("result")


def rescore(root):
    """Recompute every window's motion metrics from its retained frames, keeping the GPU, thread, setting and co-tenant samples."""
    summary = json.loads((root / "summary.json").read_text())
    for frames in sorted(root.glob("*/*/frames.json")):
        scenario, window = frames.parent.parent.name, frames.parent.name
        previous = json.loads((frames.parent / "metrics.json").read_text())
        metrics = {**summarize(json.loads(frames.read_text())["frames"]), **{key: previous[key] for key in ("gpu", "threads", "settings", "cotenants") if key in previous}}
        atomic_json(frames.parent / "metrics.json", metrics)
        summary["scenarios"].setdefault(scenario, {"windows": {}})["windows"][window] = headline(metrics)
    summary["rescored_utc"] = utc()
    atomic_json(root / "summary.json", summary)
    return summary


def main():
    if len(sys.argv) == 3 and sys.argv[1] == "--rescore":
        summary = rescore(Path(sys.argv[2]))
        for scenario, entry in summary["scenarios"].items():
            for window, row in entry.get("windows", {}).items():
                print(f"Motion {scenario}/{window} " + " ".join(f"{k}={v:.3g}" if isinstance(v, float) else f"{k}={v}" for k, v in row.items()), flush=True)
        return
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--connection", type=Path, required=True)
    parser.add_argument("--attempt", type=Path, required=True)
    parser.add_argument("--label", required=True, help="what this run measures, e.g. baseline-61ebd05 or frame-budget")
    parser.add_argument("--gpu", required=True, help="UUID of the card the session renders on, for nvidia-smi")
    parser.add_argument("--scenario", action="append", help="scenario names from the benchmark configuration; default all")
    parser.add_argument("--config", type=Path, default=PACKAGE / "config/observatory/motion_benchmark_v1.json")
    parser.add_argument("--stall-s", type=float, default=knob("OBS_FILM_ACTION_STALL_S", 120.0))
    parser.add_argument("--apply", type=json.loads, help='JSON {"settings": {carb path: value}, "environ": {knob: value}} set in the session before the scenarios')
    args = parser.parse_args()
    configuration = json.loads(args.config.read_text())
    client = SessionClient(args.connection)
    identity = client.command("observatory.identity")
    identity = identity.get("result", identity)
    session, pid = identity["session"], int(identity["pid"])
    root = args.attempt / "outputs/validation/motion_benchmark" / session / f"{time.strftime('%Y%m%dT%H%M%SZ', time.gmtime())}_{args.label}"
    summary = {"schema": "observatory-motion-benchmark-run-v1", "utc": utc(), "label": args.label, "session": session, "pid": pid, "gpu": args.gpu, "config": str(args.config), "scenarios": {}}
    if args.apply:
        summary["variant"] = {"requested": args.apply, "applied": apply_variant(args.connection, args.apply)}
    selected = [s for s in configuration["scenarios"] if not args.scenario or s["name"] in args.scenario]
    for scenario in selected:
        log = []
        entry = summary["scenarios"].setdefault(scenario["name"], {"windows": {}, "log": log})
        try:
            archive = scenario.get("requires_archive")
            if archive and not (args.attempt / "outputs/mission/veritas_mission_v1" / archive / "latest.json").is_file():
                entry["skipped"] = f"attempt has no {archive} archive"
                continue
            run_steps(client, scenario["setup"], args.stall_s, log)
            time.sleep(float(knob("OBS_MOTION_SETTLE_S", 2.0)))
            for window in scenario["windows"]:
                run_steps(client, window.get("before", []), args.stall_s, log)
                metrics = probe_window(client, args.connection, window, root / scenario["name"] / window["name"], pid, args.gpu, args.stall_s, log)
                entry["windows"][window["name"]] = headline(metrics)
                print(f"Motion {scenario['name']}/{window['name']} " + " ".join(f"{k}={v:.3g}" if isinstance(v, float) else f"{k}={v}" for k, v in entry["windows"][window["name"]].items()), flush=True)
            run_steps(client, scenario.get("teardown", []), args.stall_s, log)
        except Exception as exc:
            entry["error"] = f"{type(exc).__name__}: {exc}"
            print(f"Motion {scenario['name']} error: {entry['error']}", flush=True)
        atomic_json(root / "summary.json", summary)
    atomic_json(root / "summary.json", summary)
    print(f"Motion benchmark written {root / 'summary.json'}", flush=True)


if __name__ == "__main__":
    main()
