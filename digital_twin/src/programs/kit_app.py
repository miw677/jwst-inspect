#!/usr/bin/env python
"""Start Isaac Sim headless from a declared application contract and prove the start matched the declaration.

Imported by every container program so each one measures through the same verified application. Nothing here
decides anything about the asset; it decides whether the application about to be measured started as declared.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

from programs import nvtxranges

# Samples per iteration is an eight-bit field on this build: a launch at or above the wrap accumulates nothing
# and every annotator returns zeros while the settings readback still reports the count that was asked for.
# Totals above the ceiling are reached by repeating iterations, never by raising this number.
SPP_WRAP = int(os.environ.get("DT_KIT_SPP_WRAP", "256"))
SPP_PER_ITERATION = int(os.environ.get("DT_KIT_SPP_PER_ITERATION", "128"))

CONTRACT_ENV = "DT_KIT_CONTRACT"
# Selects Kit's internal carb profiler backend; nvtx makes material compile and denoise phases visible to Nsight.
PROFILER_BACKEND = os.environ.get("DT_KIT_PROFILER_BACKEND", "")


class KitStartError(RuntimeError):
    """Raised when the application did not start as the contract declared."""


def load_contract(path: Path | None = None) -> dict[str, Any]:
    """Read the application contract this step must start against."""
    resolved = path if path is not None else Path(os.environ[CONTRACT_ENV])
    return json.loads(resolved.read_text(encoding="utf-8"))


def _differs(held: Any, declared: Any) -> bool:
    """Compare a settings readback against its declared value by kind rather than by text."""
    if isinstance(declared, bool) or isinstance(held, bool):
        return bool(held) != bool(declared)
    if isinstance(declared, int | float) and isinstance(held, int | float):
        return abs(float(held) - float(declared)) > 1e-9
    return str(held) != str(declared)


def start(contract: dict[str, Any], tag: str, *, require_extra: tuple[str, ...] = (), optional_extra: tuple[str, ...] = ()) -> tuple[Any, dict[str, Any]]:
    """Start the application for one step and return the app handle with its startup report."""
    from isaacsim import SimulationApp

    folders = list(contract.get("extension_folders", []))
    missing_folders = [folder for folder in folders if not Path(folder).is_dir()]
    if missing_folders:
        raise KitStartError(f"extension folders absent in this container: {', '.join(missing_folders)}; Kit reports this as a missing extension instead")

    spp_requested = int(contract.get("samples_per_pixel_per_frame", SPP_PER_ITERATION))
    if SPP_PER_ITERATION >= SPP_WRAP:
        raise KitStartError(f"samples_per_iteration={SPP_PER_ITERATION} is at or above the wrap at {SPP_WRAP}, which renders black frames while reporting the requested count")

    # The renderer and sample count must arrive through the launch config: opening a stage re-applies the
    # /rtx-defaults branch over /rtx, so a render mode written after startup is discarded without a diagnostic.
    launch: dict[str, Any] = {"headless": True}
    launch.update(contract.get("launch", {}))
    launch["multi_gpu"] = False
    launch["max_gpu_count"] = 1
    launch["samples_per_pixel_per_frame"] = min(spp_requested, SPP_PER_ITERATION)
    if PROFILER_BACKEND:
        launch["extra_args"] = [*launch.get("extra_args", []), f"--/app/profilerBackend={PROFILER_BACKEND}"]
        print(f"[KIT profiler] backend={PROFILER_BACKEND} note=Kit-internal phases become NVTX ranges for an attached profiler", flush=True)

    started = time.perf_counter()
    with nvtxranges.annotate("kit_startup"):
        app = SimulationApp(launch, experience=contract["experience"])
    startup_s = time.perf_counter() - started

    import carb.settings
    import omni.kit.app

    manager = omni.kit.app.get_app().get_extension_manager()

    def enabled(extension: str) -> bool:
        return bool(manager.is_extension_enabled(extension)) or bool(manager.set_extension_enabled_immediate(extension, True))

    required = list(dict.fromkeys([*contract.get("required_extensions", []), *require_extra]))
    optional = [e for e in dict.fromkeys([*contract.get("optional_extensions", []), *optional_extra]) if e not in required]
    required_missing = [e for e in required if not enabled(e)]
    optional_missing = [e for e in optional if not enabled(e)]

    settings = carb.settings.get_settings()
    readback: dict[str, Any] = {}
    drift: list[str] = []
    for expected in contract.get("settings_expected", []):
        held = settings.get(expected["path"])
        readback[expected["path"]] = held
        if _differs(held, expected["value"]):
            drift.append(f"{expected['path']} holds {held!r} against the declared {expected['value']!r}")

    # The tonemap, auto-exposure, denoiser and render mode are read back whether or not the contract declares them,
    # so a report from an older contract still shows what the renderer exposed with.
    from programs.exposure import DENOISER_ENABLED_PATH, HISTOGRAM_ENABLED_PATH, TONEMAP_PREFIX, render_settings_readback

    render_settings = render_settings_readback()

    report = {
        "tag": tag,
        "experience": contract["experience"],
        "startup_s": round(startup_s, 3),
        "samples_per_iteration_requested": spp_requested,
        "samples_per_iteration": launch["samples_per_pixel_per_frame"],
        "spp_wrap": SPP_WRAP,
        "required": required,
        "required_missing": required_missing,
        "optional_missing": optional_missing,
        "settings_readback": readback,
        "settings_drift": drift,
        "render_settings_readback": render_settings,
        "launch_extra_args": list(launch.get("extra_args", [])),
        "launch_denoiser": launch.get("denoiser"),
        "profiler_backend": PROFILER_BACKEND or None,
    }
    print(f"[KIT start] tag={tag} startup_s={startup_s:,.2f} spp_per_iteration={launch['samples_per_pixel_per_frame']} required={len(required)} settings={len(readback)} tonemap_op={render_settings.get(f'{TONEMAP_PREFIX}/op')!r} histogram={render_settings.get(HISTOGRAM_ENABLED_PATH)!r} denoiser={render_settings.get(DENOISER_ENABLED_PATH)!r}", flush=True)

    if required_missing:
        raise KitStartError(f"required extensions not enabled: {', '.join(required_missing)}; this step measures through them")
    if drift:
        raise KitStartError("declared settings are not the settings Kit holds after startup: " + "; ".join(drift))
    if optional_missing:
        print(f"[KIT note] optional extensions unavailable={len(optional_missing)} names={','.join(optional_missing)}", flush=True)
    return app, report


def held_settings(declared: dict[str, Any]) -> tuple[dict[str, Any], list[str]]:
    """Read the declared settings as Kit holds them now and name every one that drifted."""
    import carb.settings

    settings = carb.settings.get_settings()
    held = {path: settings.get(path) for path in declared}
    drift = [f"{path} holds {held[path]!r} against the declared {value!r}" for path, value in declared.items() if _differs(held[path], value)]
    return held, drift


def render_iterations_for(total_spp: int) -> int:
    """Return how many iterations reach a sample total without crossing the eight-bit wrap."""
    if total_spp <= 0:
        raise ValueError(f"total_spp must be positive, got {total_spp}")
    return -(-total_spp // SPP_PER_ITERATION)


def shutdown(app: Any, *, timeout_s: float | None = None, report_path: Path | None = None) -> None:
    """Close Kit after every artifact is on disk; a supervised close is watched by the parent on a stall window, an unsupervised one by a fixed guard, because a hung close holds the GIL and no in-process watchdog can fire."""
    receipt = os.environ.get(CLOSE_RECEIPT_ENV, "")
    if receipt:
        write_close_receipt(Path(receipt), report_path)
        sys.stdout.flush()
        sys.stderr.flush()
        if CLOSE_INJECT_HANG:
            print("[KIT close] inject_hang=1 main thread blocks on a pipe no one writes, the shape of the hung close in job 10537", flush=True)
            os.read(os.pipe()[0], 1)
        app.close()
        print("[KIT close] status=CLOSED supervised=1", flush=True)
        return
    limit = float(os.environ.get("DT_KIT_CLOSE_TIMEOUT_S", "45")) if timeout_s is None else float(timeout_s)
    started = time.perf_counter()
    pid = os.getpid()
    print(f"[KIT close] start pid={pid} limit_s={limit:,.0f} note=artifacts are written before close; a close that outlives the limit is killed and the written report stays the verdict", flush=True)
    sys.stdout.flush()
    sys.stderr.flush()
    guard = subprocess.Popen(
        ["/bin/sh", "-c", f"sleep {limit}; kill -KILL {pid}"],
        stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, start_new_session=True,
    )
    try:
        app.close()
    finally:
        guard.kill()
    print(f"[KIT close] status=CLOSED elapsed_s={time.perf_counter() - started:,.1f} limit_s={limit:,.0f}", flush=True)


CLOSE_RECEIPT_ENV = "DT_KIT_CLOSE_RECEIPT"
# Stall window on main-thread CPU and storage writes, sized above the longest measured complete close (70.0 s, job 10537 step 1), which spends 60 s in Kit's own frame-submission wait.
CLOSE_STALL_S = float(os.environ.get("DT_KIT_CLOSE_STALL_S", "90"))
CLOSE_SAMPLE_S = float(os.environ.get("DT_KIT_CLOSE_SAMPLE_S", "1"))
CLOSE_HEARTBEAT_S = float(os.environ.get("DT_KIT_CLOSE_HEARTBEAT_S", "10"))
# Kit's own hang signals: its not-responding dialog launch and the frame-submission wait expiring.
CLOSE_HANG_MARKERS = os.environ.get("DT_KIT_CLOSE_HANG_MARKERS", r"zenity|not responding|semaphore timed out")
# Retained for backwards-compatibility; under D-sdaingade-007, once a hang marker has been observed during close, CPU progress is permanently disregarded for the remainder of teardown so 90 s without storage writes safely triggers SIGKILL.
CLOSE_MARKER_GRACE_S = float(os.environ.get("DT_KIT_CLOSE_MARKER_GRACE_S", "2"))
# Minimum main-thread CPU ticks in one sample interval required to count as computational progress; polling loops in do_poll creep 0.1-0.2 ticks/s with flat writes and are not progress.
CLOSE_MIN_PROGRESS_TICKS = int(os.environ.get("DT_KIT_CLOSE_MIN_PROGRESS_TICKS", "5"))
# Fault injection for proving the supervisor on a real Kit: the main thread blocks before close while Kit's other threads run.
CLOSE_INJECT_HANG = os.environ.get("DT_KIT_CLOSE_INJECT_HANG", "0") == "1"


def _sha256(path: Path) -> str:
    import hashlib

    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _report_complete(report: dict[str, Any]) -> bool:
    return report.get("status") == "MEASURED" and int(report.get("views", -1)) == int(report.get("views_requested", -2))


def write_close_receipt(receipt: Path, report_path: Path | None) -> dict[str, Any]:
    """Record what is on disk before Kit closes, so a kill during close is judged against the report it would otherwise lose."""
    payload: dict[str, Any] = {"schema": "kit-close-receipt-v1", "pid": os.getpid(), "close_started_unix": time.time(), "report": str(report_path) if report_path else None}
    if report_path is not None and report_path.is_file():
        report = json.loads(report_path.read_text(encoding="utf-8"))
        outputs = [p for p in report_path.parent.iterdir() if p.is_file()]
        payload.update(report_sha256=_sha256(report_path), report_status=report.get("status"), views=report.get("views"), views_requested=report.get("views_requested"), report_complete=_report_complete(report), outputs_written=len(outputs), output_bytes=sum(p.stat().st_size for p in outputs))
    receipt.parent.mkdir(parents=True, exist_ok=True)
    tmp = receipt.with_name(receipt.name + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    tmp.replace(receipt)
    print(f"[KIT close] start pid={payload['pid']} supervised=1 stall_s={CLOSE_STALL_S:,.0f} report_status={payload.get('report_status')} views={payload.get('views')}/{payload.get('views_requested')} outputs_written={payload.get('outputs_written')} output_bytes={payload.get('output_bytes')} receipt={receipt}", flush=True)
    return payload


def _ticks(stat_path: str) -> int:
    fields = Path(stat_path).read_text().rsplit(")", 1)[1].split()
    return int(fields[11]) + int(fields[12])


def _io_fields(pid: int) -> dict[str, int]:
    try:
        return {k: int(v) for k, v in (line.split(":") for line in Path(f"/proc/{pid}/io").read_text().splitlines())}
    except OSError:
        return {}


def _progress_counters(pid: int) -> tuple[int, int]:
    """Return the main thread's CPU ticks and the bytes Kit sent to storage; whole-process ticks and pipe characters kept advancing through the hung closes of job 10537 and are not progress."""
    return _ticks(f"/proc/{pid}/task/{pid}/stat"), _io_fields(pid).get("write_bytes", -1)


def _diagnostics(pid: int) -> str:
    try:
        io = _io_fields(pid)
        return f"all_ticks={_ticks(f'/proc/{pid}/stat')} io_chars={io.get('rchar', 0) + io.get('wchar', 0)} main_wchan={Path(f'/proc/{pid}/task/{pid}/wchan').read_text().strip() or '-'}"
    except OSError:
        return "all_ticks=gone"


def _proc_state(pid: int) -> str:
    try:
        return Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()[0]
    except OSError:
        return "gone"


def supervise(receipt: Path) -> None:
    """Fork before Kit starts; the child runs the program with its output piped through the Kit-free parent, which watches the close on a stall window and owns the exit code."""
    import re
    import select
    import signal

    receipt.unlink(missing_ok=True)
    os.environ[CLOSE_RECEIPT_ENV] = str(receipt)
    sys.stdout.flush()
    sys.stderr.flush()
    read_fd, write_fd = os.pipe()
    child = os.fork()
    if child == 0:
        os.close(read_fd)
        os.dup2(write_fd, 1)
        os.dup2(write_fd, 2)
        os.close(write_fd)
        return
    os.close(write_fd)
    for signum in (signal.SIGTERM, signal.SIGINT):
        signal.signal(signum, lambda s, _f: os.kill(child, s))
    markers = re.compile(CLOSE_HANG_MARKERS)
    out_fd = sys.stdout.fileno()
    print(f"[KIT supervise] parent={os.getpid()} child={child} receipt={receipt} stall_s={CLOSE_STALL_S:,.0f} sample_s={CLOSE_SAMPLE_S:,.1f} progress=main_thread_cpu,write_bytes hang_markers={CLOSE_HANG_MARKERS!r} marker_grace_s={CLOSE_MARKER_GRACE_S:,.1f} min_progress_ticks={CLOSE_MIN_PROGRESS_TICKS}", flush=True)
    carry = b""
    open_pipe = True

    def pump(wait_s: float) -> int:
        """Forward the child's output for up to wait_s and return how many hang-marker lines it carried."""
        nonlocal carry, open_pipe
        hits = 0
        deadline = time.monotonic() + wait_s
        while open_pipe:
            ready, _, _ = select.select([read_fd], [], [], max(0.0, deadline - time.monotonic()))
            if not ready:
                break
            chunk = os.read(read_fd, 1 << 16)
            if not chunk:
                open_pipe = False
                break
            os.write(out_fd, chunk)
            lines = (carry + chunk).split(b"\n")
            carry = lines.pop()[-4096:]
            hits += sum(1 for line in lines if markers.search(line.decode("utf-8", "replace")))
        if not open_pipe and deadline > time.monotonic():
            time.sleep(deadline - time.monotonic())
        return hits

    close_started = last_progress = last_beat = last_marker = None
    counters = (-1, -1)
    killed = False
    max_idle = 0.0
    marker_count = 0
    while True:
        hits = pump(CLOSE_SAMPLE_S)
        done, status = os.waitpid(child, os.WNOHANG)
        if done:
            break
        if close_started is None and receipt.is_file():
            close_started = last_progress = last_beat = time.monotonic()
        if close_started is None:
            continue
        now = time.monotonic()
        if hits:
            marker_count += hits
            last_marker = now
            print(f"[KIT close] hang_marker count={marker_count} elapsed_s={now - close_started:,.1f}; counted as no progress", flush=True)
        try:
            current = counters if _proc_state(child) == "Z" else _progress_counters(child)
        except OSError:
            current = counters
        if counters != (-1, -1):
            delta_ticks = current[0] - counters[0]
            delta_write = current[1] - counters[1]
            has_hang = (marker_count > 0)
            has_write = (delta_write > 0)
            has_cpu_work = (not has_hang and delta_ticks >= CLOSE_MIN_PROGRESS_TICKS)
            if has_write or has_cpu_work:
                max_idle = max(max_idle, now - last_progress)
                last_progress = now
        counters = current
        if now - last_beat >= CLOSE_HEARTBEAT_S:
            last_beat = now
            print(f"[KIT close] elapsed_s={now - close_started:,.1f} main_ticks={counters[0]} write_bytes={counters[1]} idle_s={now - last_progress:,.1f} markers={marker_count} state={_proc_state(child)} {_diagnostics(child)}", flush=True)
        if now - last_progress > CLOSE_STALL_S:
            max_idle = max(max_idle, now - last_progress)
            print(f"[KIT close] stall pid={child} state={_proc_state(child)} elapsed_s={now - close_started:,.1f} idle_s={now - last_progress:,.1f} stall_s={CLOSE_STALL_S:,.0f} main_ticks={counters[0]} write_bytes={counters[1]} markers={marker_count} {_diagnostics(child)}; killing", flush=True)
            os.kill(child, signal.SIGKILL)
            killed = True
            _, status = os.waitpid(child, 0)
            break
    pump(CLOSE_SAMPLE_S)
    os.close(read_fd)
    close_s = round(time.monotonic() - close_started, 1) if close_started is not None else None
    if close_started is not None and not killed:
        max_idle = max(max_idle, time.monotonic() - last_progress)
    code = os.waitstatus_to_exitcode(status)
    outcome = "closed" if code == 0 else ("killed_on_stall" if killed else "exited")
    verdict = code if code >= 0 else 128 - code
    payload = json.loads(receipt.read_text(encoding="utf-8")) if receipt.is_file() else {}
    report = Path(payload["report"]) if payload.get("report") else None
    if killed and payload.get("report_complete") and report is not None and report.is_file() and _sha256(report) == payload.get("report_sha256") and _report_complete(json.loads(report.read_text(encoding="utf-8"))):
        outcome, verdict = "killed_after_complete_report", 0
    if payload:
        payload.update(outcome=outcome, child_exit=code, close_s=close_s, stall_s=CLOSE_STALL_S, max_idle_s=round(max_idle, 1), main_ticks=counters[0], write_bytes=counters[1], hang_markers=marker_count, exit_code=verdict)
        tmp = receipt.with_name(receipt.name + ".tmp")
        tmp.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
        tmp.replace(receipt)
    print(f"[KIT close] outcome={outcome} child_exit={code} close_s={close_s} max_idle_s={max_idle:,.1f} hang_markers={marker_count} exit_code={verdict} receipt={receipt if payload else 'absent'}", flush=True)
    sys.stdout.flush()
    os._exit(verdict)


def warm_up(step_fn: Any, read_rgb: Any, *, minimum_steps: int, tag: str) -> dict[str, Any]:
    """Step until the cold renderer allocates its RGB buffer, then let the first real pose wake the colour pass."""
    started = time.perf_counter()
    steps = 0
    maximum_steps = int(os.environ.get("DT_KIT_WARMUP_MAX_STEPS", "16"))
    if maximum_steps < minimum_steps:
        raise ValueError(f"warm-up maximum {maximum_steps} is below the configured minimum {minimum_steps}")
    frame = None
    with nvtxranges.annotate("shader_warmup"):
        for _ in range(maximum_steps):
            step_fn()
            steps += 1
            if steps >= minimum_steps:
                frame = read_rgb()
                if getattr(frame, "size", 0):
                    break
    if not getattr(frame, "size", 0):
        raise RuntimeError(f"{tag}: the rgb annotator returned an empty buffer after {steps}/{maximum_steps} warm-up steps; the render product is not producing frames")
    result = {"steps": steps, "frame_shape": list(frame.shape), "elapsed_s": round(time.perf_counter() - started, 3)}
    print(f"[{tag} warmup] steps={steps} frame_shape={list(frame.shape)} elapsed_s={result['elapsed_s']:,.1f} note=the camera is posed after warm-up because the colour pass wakes on the first transform change", flush=True)
    return result
