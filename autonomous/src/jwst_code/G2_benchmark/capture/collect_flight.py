"""Fly one segmentation collection flight inside its Slurm GPU job and publish its capture source when it passes.

Run once per job (G2_benchmark/sbatch/capture_flight.sbatch), from the package root:
  python -m G2_benchmark.capture.collect_flight --run-id R --seed S --kit-cache-slot default|N \
      (--regions A [B [C]] | --total) [--max-steps 16000] [--captures-root DIR] [--no-source-export] [--dry-run]

Region mode flies Segment NBV on A; an ordinary region flow (JWST_REGION_FLOW) then sends B, and C, each after the
previous region's completion Hover, and the wrapper stops the flight once the flow is done or failed. --total flies
whole-JWST Total NBV to the fixed --max-steps with no flow and no stop request. With --no-source-export the same
flight runs without the export, the A/B check: two --total runs of one seed, export on and off, must record
byte-identical telemetry.csv and episodes.csv (collection.json lists both hashes).

The wrapper refuses bad input before anything starts, holds the Kit cache slot, leases WebRTC ports, launches
run_autonomous with --exit-after-flight (and the source export), watches it every POLL_SECONDS (flow stop, Slurm
signals, startup, frame and close watchdogs), checks the finished flight and its export, and publishes the export into
captures/sources/ with one rename, so sources/ only ever holds complete sources. raw/R/collection.json records what
happened. The flight, controller and capture are unchanged: the wrapper only starts, stops and reads them.

Signals: until collection.json is final, Slurm's USR1 (180 s before the time limit) and TERM only latch here, and the
wrapper relays them as a Stop once the flight runs. Isaac starts with USR1 ignored; its FlightControl latches USR1 as a
Stop while the flight runs and restores 'ignore' on close, so the warning cannot kill Kit during startup or shutdown.
A TERM during Kit startup or shutdown still ends the Isaac process, and that flight is not published.

  <captures>/raw/R/{flow.json, collection.json, metrics/, captures/, source_export/}
  <captures>/sources/capture_<12 hex>/      the published source (load_source, render_flight, rtx_calibration)
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import csv
import json
import os
from pathlib import Path
import re
import signal
import socket
import subprocess
import sys
import time

# Support both python -m G2_benchmark.capture.collect_flight and running this file directly.
PROJECT_ROOT = Path(__file__).resolve().parents[2]
if __package__ in (None, ""):
    sys.path.insert(0, str(PROJECT_ROOT))

from autonomous.behavior_cloning.p5_region_checks import (
    REGION_COVERAGE_TARGET, REGION_FLOW_RECEIPT, REGION_FLOW_SCHEMA, validate_region_flow,
)
from autonomous.environment.segment_nbv_planner import SEGMENT_REGIONS
from autonomous.evaluation.artifact_io import atomic_json, read_json
from G2_benchmark.capture.check_source import contract_checks
from G2_benchmark.capture.source_index import default_captures_root, file_sha256
from interface.flight_control import FlightControl
from interface.isaac.region_flow_driver import FLOW_ENV, FLOW_FILE


# ========================================================================================================
# COLLECTION CONTRACT: CAPTURE SETTINGS, STEP BUDGET, WATCHDOGS AND RECORDS
# ========================================================================================================
COLLECTION_SCHEMA = "g3-capture-flight-v1"
COLLECTION_FILE = "collection.json"
MAX_REGIONS = 3
DEFAULT_MAX_STEPS = 16000
CAPTURE_EVERY_STEPS = 50
CAPTURE_RESOLUTION = (2464, 2056)
CAPTURE_PT_SPP = 128
# Steps a region takes when flown first: the plan's Scripted figures (seeds 50-52), raised to the most measured on
# the 2026-10-22 capture flights (sensor seed 1010, antenna seed 1011).
PLANNED_REGION_STEPS = {"mirror": 779, "solar_array": 3709, "sensor": 3359, "antenna": 4298, "sunshield": 5238,
                        "bus": 5430, "structure": 6468, "mli": 7870}
MEASURED_REGION_STEPS = {"sensor": 3380, "antenna": 4353}
REGION_STEPS = {region: max(steps, MEASURED_REGION_STEPS.get(region, 0))
                for region, steps in PLANNED_REGION_STEPS.items()}
# Completion Hover before the next region's command (seed 1003: task done 5873, Hover done 5935), and the last one.
HOVER_STEPS = 60
FINAL_HOVER_STEPS = 500
POLL_SECONDS = 2.0
# A cold Kit cache took 454 s to the first capture (Codex sizing.json); a frame takes 8-15 s with others flying.
STARTUP_TIMEOUT_S = 20 * 60
FRAME_TIMEOUT_S = 15 * 60
# After status.json reaches a final state Kit only closes; a hang there would otherwise hold 3 slices to --time.
CLOSE_TIMEOUT_S = 10 * 60
TERMINATE_GRACE_S = 60
FINAL_STATES = ("completed", "stopped", "failed")
STREAM_SETTING_PREFIX = "--/exts/omni.kit.livestream.app/primaryStream/"
# Kit caches live under $HOME/<KIT_CACHE_DIR>: g2_capture_<slot>, or the default cache for slot 'default'.
KIT_CACHE_DIR = Path(".cache") / "jwst_inspect"
# Inherited variables that would attach another hook, redirect the flight or change the Isaac Lab experience
# (run_webrtc.sh never sets the last four); the wrapper sets its own flow file and Kit cache.
CLEARED_ENVIRONMENT = ("JWST_BC_CASE_REQUEST", FLOW_ENV, "GROUP2_MANUAL_STORAGE_ROOT", "KIT_PORTABLE_ROOT",
                       "ENABLE_CAMERAS", "HEADLESS", "LIVESTREAM", "XR")
SAFETY_FIELDS = ("termination_reason", "safety_failed", "keepout_violation_count", "corridor_violation_count",
                 "velocity_violation_count", "angular_velocity_violation_count", "outside_range_count",
                 "collision_count", "collision_steps", "duration_s", "final_coverage")
COMPARED_METRICS = ("telemetry.csv", "episodes.csv")
# The G2_benchmark code that exports, checks and publishes; the flight manifest's source_sha256 covers only
# autonomous/, interface/ and launchers/.
PROVENANCE_FILES = ("G2_benchmark/capture/*.py", "G2_benchmark/raster/light_keys.py",
                    "G2_benchmark/raster/families.py")
RUN_ID_PATTERN = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.-]*")


# ========================================================================================================
# COMMAND LINE
# ========================================================================================================
def main(argv=None) -> int:
    """Validate the request, then print it (--dry-run) or fly, check and publish; 0 means passed (and published)."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--run-id", required=True, help="new flight id; becomes raw/<run id> and the source flight")
    parser.add_argument("--seed", type=_nonnegative_int, required=True)
    flight = parser.add_mutually_exclusive_group(required=True)
    flight.add_argument("--regions", nargs="+", metavar="REGION",
                        help=f"1-{MAX_REGIONS} of {', '.join(SEGMENT_REGIONS)}, in flight order")
    flight.add_argument("--total", action="store_true", help="whole-JWST Total NBV to --max-steps, no region flow")
    parser.add_argument("--max-steps", type=_positive_int, default=DEFAULT_MAX_STEPS)
    parser.add_argument("--kit-cache-slot", type=_cache_slot, required=True,
                        help="'default' (the warm cache) or N for $HOME/.cache/jwst_inspect/g2_capture_N")
    parser.add_argument("--captures-root", type=Path, help="default <output root>/G2_model_output/captures")
    parser.add_argument("--no-source-export", dest="source_export", action="store_false",
                        help="with --total only: fly without the export (A/B check); nothing is published")
    parser.add_argument("--dry-run", action="store_true", help="print the flow and command; create nothing")
    args = parser.parse_args(argv)
    try:
        plan = collection_plan(args)
    except ValueError as exc:
        parser.error(str(exc))
    if args.dry_run:
        print(json.dumps({**_plain(plan), "argv": flight_command(plan, "STREAM_HOST", "SIGNAL_PORT", "MEDIA_PORT")},
                         indent=2), flush=True)
        return 0
    return run_collection(plan)


# ========================================================================================================
# REQUEST: VALIDATION, STEP BUDGET, REGION FLOW AND FLIGHT COMMAND
# ========================================================================================================
def collection_plan(args) -> dict:
    """Return the validated request with its paths, region flow and step estimate; nothing is created.

    Refuses an unusable run id, an existing raw/<run id>, an unknown, repeated or fourth region, a region list whose
    step estimate exceeds --max-steps, and a flight without the export outside --total (only the A/B check flies so).
    """
    if not RUN_ID_PATTERN.fullmatch(args.run_id):
        raise ValueError(f"--run-id must be letters, digits, '_', '.' or '-': {args.run_id!r}")
    if not args.source_export and not args.total:
        raise ValueError("--no-source-export is the A/B check of --total flights; a region flight always exports")
    captures = Path(args.captures_root or default_captures_root()).expanduser().resolve()
    run = captures / "raw" / args.run_id
    if run.exists():
        raise ValueError(f"{run} already exists; every collection flight needs a new run id")
    regions, estimate = None, None
    if not args.total:
        regions = list(args.regions)
        unknown = [region for region in regions if region not in SEGMENT_REGIONS]
        if unknown or len(set(regions)) != len(regions) or len(regions) > MAX_REGIONS:
            raise ValueError(f"--regions needs 1-{MAX_REGIONS} distinct regions of {', '.join(SEGMENT_REGIONS)}")
        estimate = step_estimate(regions)
        if estimate > args.max_steps:
            raise ValueError(f"{' -> '.join(regions)} needs about {estimate} steps, more than --max-steps "
                             f"{args.max_steps}")
    return {"run_id": args.run_id, "seed": args.seed, "regions": regions, "max_steps": args.max_steps,
            "step_estimate": estimate, "kit_cache_slot": args.kit_cache_slot, "source_export": args.source_export,
            "captures_root": captures, "flow": capture_flow(args.run_id, regions) if regions else None,
            "paths": {"run": run, "flow": run / FLOW_FILE, "metrics": run / "metrics", "captures": run / "captures",
                      "export": run / "source_export", "collection": run / COLLECTION_FILE}}


def step_estimate(regions) -> int:
    """Upper estimate of control steps for the regions in order: each region's steps, its Hovers, the last Hover."""
    return sum(REGION_STEPS[region] for region in regions) + HOVER_STEPS * (len(regions) - 1) + FINAL_HOVER_STEPS


def capture_flow(run_id, regions) -> dict:
    """The region flow that sends each next region after the previous one's completion Hover, then ends at done.

    The flight starts on regions[0] (--segment-regions); the flow sends regions[1:] at the checked coverage target.
    """
    completed = {"phase": "hover", "task_completed": True, "event": "hover_completed_event"}
    stages = []
    for previous, region in zip(regions, regions[1:]):
        stages += [{"name": f"{previous}_completed", "when": dict(completed),
                    "send": {"command": "inspection_task", "parameters": {
                        "mode": "segment_total_nbv", "regions": [region], "coverage_target": REGION_COVERAGE_TARGET}}},
                   {"name": f"{region}_started", "when": {"new_task": True}}]
    stages.append({"name": "done", "when": dict(completed)})
    return validate_region_flow({"schema": REGION_FLOW_SCHEMA, "name": f"g2_capture_{run_id}",
                                 "initial_regions": [regions[0]], "stages": stages})


def flight_command(plan, host, signal_port, media_port) -> list[str]:
    """The run_autonomous command of this flight: Scripted JWST, Option B archived every 50 steps, no session.

    No --run-config and no --group2-factory-root: the default runtime-snapshot Factory renders, as for every source.
    """
    paths = plan["paths"]
    kit_args = " ".join(f"{STREAM_SETTING_PREFIX}{name}={value}" for name, value in (
        ("publicIp", host), ("signalPort", signal_port), ("streamPort", media_port)))
    task = (["--inspection-mode", "total_nbv"] if plan["regions"] is None else
            ["--inspection-mode", "segment_total_nbv", "--segment-regions", plan["regions"][0],
             "--segment-coverage-target", str(REGION_COVERAGE_TARGET)])
    command = [
        sys.executable, "-u", "-B", "-m", "launchers.run_autonomous",
        "--controller", "scripted", "--scene-source", "group1", "--group1-scene-mode", "jwst", *task,
        "--region-history", "--episodes", "1", "--seed", str(plan["seed"]), "--max-steps", str(plan["max_steps"]),
        "--continuous", "--device", "cpu", "--viz", "kit", "--livestream", "2", "--kit_args", kit_args,
        "--group2-option", "B", "--capture", "--capture-archive",
        "--group2-capture-every", str(CAPTURE_EVERY_STEPS),
        "--group2-resolution", *(str(value) for value in CAPTURE_RESOLUTION), "--group2-pt-spp", str(CAPTURE_PT_SPP),
        "--out-dir", str(paths["metrics"]), "--run-id", plan["run_id"], "--no-u2-handoff", "--exit-after-flight",
        "--group2-storage-root", str(paths["captures"]),
    ]
    if plan["source_export"]:
        command += ["--group2-source-export", str(paths["export"])]
    return command


def child_environment(base, plan) -> dict:
    """The flight's environment: inherited, without stray hooks, plus this flight's flow file and Kit cache."""
    environment = {key: value for key, value in base.items() if key not in CLEARED_ENVIRONMENT}
    if plan["flow"] is not None:
        environment[FLOW_ENV] = str(plan["paths"]["flow"])
    if plan["kit_cache_slot"] != "default":
        environment["KIT_PORTABLE_ROOT"] = str(Path.home() / KIT_CACHE_DIR / f"g2_capture_{plan['kit_cache_slot']}")
    return environment


# ========================================================================================================
# COLLECTION: LAUNCH, WATCH, CHECK, PUBLISH AND RECORD
# ========================================================================================================
def run_collection(plan, *, lease_factory=None, host_resolver=None, popen=subprocess.Popen) -> int:
    """Fly the planned flight in this Slurm GPU job, check it and publish its export; return 0 when it passed.

    lease_factory and host_resolver default to the Dashboard's StreamLease.acquire and resolve_stream_host. A busy
    Kit cache slot is refused before raw/<run id> exists. Slurm signals only latch until collection.json is final.
    """
    if not os.environ.get("SLURM_JOB_ID") or os.environ.get("SLURM_JOB_PARTITION") == "cpu":
        raise RuntimeError("A collection flight runs inside its GPU Slurm job (capture_flight.sbatch)")
    if lease_factory is None or host_resolver is None:
        from interface.workstation_backend import StreamLease, resolve_stream_host

        lease_factory, host_resolver = lease_factory or StreamLease.acquire, host_resolver or resolve_stream_host
    paths, signals = plan["paths"], {"received": None}
    cache_slot = _hold_kit_cache(plan["kit_cache_slot"])

    def latch_signal(signum, _frame):
        """Slurm's USR1 before the time limit, or TERM: remember it; _watch relays a Stop once the flight runs."""
        signals["received"] = signal.Signals(signum).name

    previous = {sig: signal.signal(sig, latch_signal) for sig in (signal.SIGTERM, getattr(signal, "SIGUSR1", None))
                if sig is not None}
    try:
        paths["run"].mkdir(parents=True, exist_ok=False)
        record = {"schema": COLLECTION_SCHEMA, "state": "starting", **_plain({key: plan[key] for key in (
            "run_id", "seed", "regions", "max_steps", "step_estimate", "kit_cache_slot", "source_export",
            "captures_root")}), "mode": "total" if plan["regions"] is None else "regions",
            "slurm_job_id": os.environ["SLURM_JOB_ID"], "package": _package_revision(), "started_utc": _utc_now()}
        atomic_json(paths["collection"], record)
        if plan["flow"] is not None:
            atomic_json(paths["flow"], plan["flow"])
        _fly(plan, record, signals, lease_factory, host_resolver, popen)
        record.update(finished_utc=_utc_now(), flow=_flow_summary(paths["metrics"] / REGION_FLOW_RECEIPT),
                      metrics_sha256={name: file_sha256(paths["metrics"] / name)
                                      if (paths["metrics"] / name).is_file() else None for name in COMPARED_METRICS},
                      published=None)
        if record["exit_code"] == 0 and record["watchdog"] is None:
            try:
                record["checks"] = flight_checks(plan)
                if record["checks"]["passed"] and plan["source_export"]:
                    record["published"] = str(_publish(
                        paths["export"] / record["checks"]["source"]["capture_run_id"], plan["captures_root"]))
            except (OSError, ValueError) as exc:      # unreadable records, or a source of that name already exists
                record["checks"] = {**record.get("checks", {}), "passed": False,
                                    "error": f"{type(exc).__name__}: {exc}"}
        passed = record.get("checks", {}).get("passed", False)
        record.update(state="published" if record["published"] else "passed" if passed else "failed",
                      signal=signals["received"])
        atomic_json(paths["collection"], record)
    finally:
        for sig, handler in previous.items():
            signal.signal(sig, handler)
        cache_slot.close()
    print(json.dumps({key: record.get(key) for key in ("run_id", "state", "exit_code", "watchdog", "stop",
                                                        "published")}), flush=True)
    return 0 if passed else 1


def _fly(plan, record, signals, lease_factory, host_resolver, popen) -> None:
    """Lease the stream ports, start Isaac and watch it to its exit; record exit code, stop and watchdog.

    On any wrapper failure Isaac is terminated (it must never keep the slices), collection.json says failed and the
    exception propagates.
    """
    paths, lease, process = plan["paths"], None, None
    try:
        lease = lease_factory()
        host = host_resolver()
        command = flight_command(plan, host, lease.signal_port, lease.media_port)
        record.update(state="flying", argv=command, stream={"host": host, "signal_port": lease.signal_port,
                                                            "media_port": lease.media_port})
        atomic_json(paths["collection"], record)
        process = popen(command, cwd=PROJECT_ROOT, env=child_environment(os.environ, plan),
                        preexec_fn=_ignore_slurm_warning)
        record.update(_watch(process, paths, signals))
    except BaseException as exc:
        if process is not None and process.poll() is None:
            _terminate(process)
        atomic_json(paths["collection"], {**record, "state": "failed", "signal": signals["received"],
                                          "error": f"{type(exc).__name__}: {exc}", "finished_utc": _utc_now()})
        raise
    finally:
        if lease is not None:
            lease.close()


def _watch(process, paths, signals) -> dict:
    """Poll the flight until it exits: relay a Stop while it runs, and enforce the startup, frame and close watchdogs.

    A Stop is decided only while status.json says running (the region flow done or failed, or a latched Slurm
    signal), so a flight that ran to its step budget keeps its own end in the record. It is written again whenever
    control.json no longer says stop, because the flow driver rewrites that file without a lock. The flight is
    terminated (killed after TERMINATE_GRACE_S) and the watchdog recorded when it is not running STARTUP_TIMEOUT_S
    after launch, runs with no new frame row for FRAME_TIMEOUT_S, or is still alive CLOSE_TIMEOUT_S after status.json
    reached a final state.
    """
    metrics = paths["metrics"]
    started = time.monotonic()
    running_since = progress_at = closing_since = None
    frame_bytes, stop, watchdog = -1, None, None
    while process.poll() is None:
        now, status = time.monotonic(), _read(metrics / "status.json")
        state = status.get("state")
        if state == "running":
            if stop is None:
                receipt = _read(metrics / REGION_FLOW_RECEIPT)
                reason = (f"signal {signals['received']}" if signals["received"] else
                          "region_flow_done" if receipt.get("done") is True else
                          "region_flow_failed" if receipt.get("failure") else None)
                if reason is not None:
                    stop = {"reason": reason, "step": (status.get("latest") or {}).get("step"),
                            "requested_utc": _utc_now()}
            if stop is not None and _read(metrics / "control.json").get("command") != "stop":
                FlightControl.request(metrics, "stop")
            size = sum(path.stat().st_size for path in metrics.glob("capture_*/frames.jsonl"))
            if running_since is None or size > frame_bytes:
                running_since, progress_at, frame_bytes = running_since or now, now, size
            elif now - progress_at > FRAME_TIMEOUT_S:
                watchdog = f"no new frame for {FRAME_TIMEOUT_S:g} s while running"
        elif state in FINAL_STATES:
            closing_since = now if closing_since is None else closing_since
            if now - closing_since > CLOSE_TIMEOUT_S:
                watchdog = f"Isaac still alive {CLOSE_TIMEOUT_S:g} s after status.json said {state}"
        elif running_since is None and now - started > STARTUP_TIMEOUT_S:
            watchdog = f"status.json not running {STARTUP_TIMEOUT_S:g} s after launch"
        if watchdog is not None:
            _terminate(process)
            break
        time.sleep(POLL_SECONDS)
    return {"exit_code": process.wait(), "stop": stop, "watchdog": watchdog}


def flight_checks(plan) -> dict:
    """Check a finished flight before publishing: final state, no failed frame, one capture run, equal counts.

    The automatic rows of metrics/capture_*/frames.jsonl, the archived step folders, the pairs.csv rows and (with the
    export) the source rows must agree, and the export must pass check_source's contract checks, index included.
    """
    paths, failures = plan["paths"], []
    metrics, captures = paths["metrics"], paths["captures"]
    status = _read(metrics / "status.json")
    if status.get("state") not in ("completed", "stopped"):
        failures.append(f"status.json state is {status.get('state')!r}, not completed or stopped")
    runs = sorted(path for path in metrics.glob("capture_*") if path.is_dir())
    if len(runs) != 1:
        failures.append(f"{len(runs)} capture runs in metrics/, expected 1")
    failed = sorted(path.name for path in metrics.glob("capture_*/failed_*.json"))
    if failed:
        failures.append(f"failed capture frames: {failed}")
    archive = captures / f"cadence_{CAPTURE_EVERY_STEPS}"
    counts = {"automatic_frames": sum(_automatic_rows(run / "frames.jsonl") for run in runs),
              "archived_steps": len([path for path in archive.glob("episode_*/step_*") if path.is_dir()]),
              "pairs_csv_rows": sum(_csv_rows(path) for path in archive.glob("episode_*/pairs.csv"))}
    source = None
    if plan["source_export"]:
        exports = sorted(path for path in paths["export"].glob("*") if path.is_dir())
        if len(exports) != 1 or len(runs) != 1 or exports[0].name != runs[0].name:
            failures.append(f"expected one export named by the capture run, found {[path.name for path in exports]}")
        else:
            source = contract_checks(exports[0], plan["captures_root"])
            counts["source_rows"] = source["frames"]
            if not source["passed"]:
                failures.append("source contract failed: " + ", ".join(
                    name for name, check in source["checks"].items() if check["status"] == "failed"))
    if not counts["automatic_frames"]:
        failures.append("no automatic frame was captured")
    if len(set(counts.values())) != 1:
        failures.append(f"frame counts differ: {counts}")
    summary = (status.get("summaries") or [{}])[-1]
    return {"passed": not failures, "failures": failures, "status": status.get("state"), "counts": counts,
            "flight": {key: summary.get(key) for key in SAFETY_FIELDS}, "source": source}


# ========================================================================================================
# HELPERS: PUBLICATION, CACHE SLOT AND PROCESS CONTROL, RECORDS AND ARGUMENT TYPES
# ========================================================================================================
def _publish(export_dir: Path, captures_root: Path) -> Path:
    """Move a checked export into captures/sources/ with one rename on the same filesystem."""
    target = captures_root / "sources" / export_dir.name
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.exists():
        raise FileExistsError(f"A source named {export_dir.name} is already published")
    os.rename(export_dir, target)
    return target


def _hold_kit_cache(slot) -> socket.socket:
    """Reserve this flight's Kit cache slot until the wrapper closes the returned socket or exits.

    Like the Dashboard's StreamLease, the reservation is a Linux abstract socket (per user and slot), so it vanishes
    with the process. A second collection flight on the same slot is refused before anything exists; a Live session on
    the default cache does not take this reservation.
    """
    lock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    try:
        lock.bind(f"\0jwst-g2-capture-kit-cache-{os.getuid()}-{slot}")
    except OSError:
        lock.close()
        raise RuntimeError(f"Kit cache slot {slot} is held by another collection flight; choose a free "
                           "KIT_CACHE_SLOT") from None
    return lock


def _ignore_slurm_warning() -> None:
    """Isaac's preexec: start with SIGUSR1 ignored (FlightControl latches it while flying, then restores this)."""
    signal.signal(signal.SIGUSR1, signal.SIG_IGN)


def _terminate(process) -> None:
    """Ask the flight to exit, then kill it if it is still alive after TERMINATE_GRACE_S."""
    process.terminate()
    try:
        process.wait(timeout=TERMINATE_GRACE_S)
    except subprocess.TimeoutExpired:
        process.kill()
        process.wait()


def _flow_summary(path: Path) -> dict | None:
    """The flow receipt's outcome and commands, or None for a flight without a flow."""
    receipt = _read(path)
    if not receipt:
        return None
    return {key: receipt.get(key) for key in ("flow", "done", "failure", "stage", "flight_completed")} | {
        "commands": [{key: command.get(key) for key in ("stage", "command", "parameters", "sent_step",
                                                        "acknowledged_step", "accepted")}
                     for command in receipt.get("commands", [])]}


def _automatic_rows(path: Path) -> int:
    """Automatic frame rows of one capture run's frames.jsonl; a manual photo row is not a collection frame."""
    if not path.is_file():
        return 0
    with path.open(encoding="utf-8") as stream:
        return sum(json.loads(line).get("capture_kind") == "automatic" for line in stream if line.strip())


def _csv_rows(path: Path) -> int:
    with path.open(newline="", encoding="utf-8") as stream:
        return sum(1 for _ in csv.DictReader(stream))


def _read(path: Path) -> dict:
    """A JSON object file, or {} when it is missing or being replaced."""
    try:
        value = read_json(path, {})
    except (OSError, ValueError):
        return {}
    return value if isinstance(value, dict) else {}


def _package_revision() -> dict:
    """The package checkout that flies: git HEAD, the number of changed files and the sha256 of PROVENANCE_FILES.

    The file hashes identify the exporter, checks and wrapper as flown even before they are committed.
    """
    def git(*arguments):
        try:
            result = subprocess.run(["git", "-C", str(PROJECT_ROOT), *arguments], capture_output=True, text=True,
                                    timeout=30)
        except (OSError, subprocess.SubprocessError):
            return None
        return result.stdout if result.returncode == 0 else None

    head, changes = git("rev-parse", "HEAD"), git("status", "--porcelain", "--", ".")
    return {"root": str(PROJECT_ROOT), "git_head": head.strip() if head else None,
            "git_changed_files": None if changes is None else len(changes.splitlines()),
            "g2_benchmark_sha256": {path.relative_to(PROJECT_ROOT).as_posix(): file_sha256(path)
                                    for pattern in PROVENANCE_FILES for path in sorted(PROJECT_ROOT.glob(pattern))}}


def _plain(value):
    """Paths as strings, so the plan prints and records as JSON."""
    if isinstance(value, dict):
        return {key: _plain(item) for key, item in value.items()}
    return str(value) if isinstance(value, Path) else value


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _positive_int(text) -> int:
    value = int(text)
    if value < 1:
        raise argparse.ArgumentTypeError("must be positive")
    return value


def _nonnegative_int(text) -> int:
    value = int(text)
    if value < 0:
        raise argparse.ArgumentTypeError("must not be negative")
    return value


def _cache_slot(text):
    """'default' keeps the warm default Kit cache; a slot number gives this flight its own cache."""
    return "default" if text == "default" else _nonnegative_int(text)


if __name__ == "__main__":
    raise SystemExit(main())
