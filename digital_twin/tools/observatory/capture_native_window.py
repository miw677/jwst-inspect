"""Capture the identified native Isaac application: its window as it stands, or the whole display with the window maximized."""

import argparse
import json
import os
import re
import selectors
import signal
import statistics
import subprocess
import sys
import time
import uuid
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
from control import SessionClient

from observatory.allocation import gpu_cotenants
from observatory.common import atomic_json, knob, sha256, utc
from observatory.native_window import display_environment, hold_above, maximize_native_window, native_window, same_window, session_launch_record, stacking_top

IDENTITY_FIELDS = ("session", "pid", "stage", "source_sha256")


def show_console(connection):
    ratio = knob("OBS_NATIVE_CONSOLE_HEIGHT_FRACTION", 0.25)
    if not 0 < ratio < 1:
        raise ValueError("console height fraction must be between zero and one")
    code = (
        "import omni.ui as ui\nfrom observatory.inspectors import enable_console_activity\nconsole=ui.Workspace.get_window('Console')\nviewport=ui.Workspace.get_window('Viewport')\nif console is None or viewport is None:raise RuntimeError('native Console and Viewport windows are required')\nconsole.visible=True\nconsole.dock_in(viewport,ui.DockPosition.BOTTOM,"
        + repr(ratio)
        + ")\nprint({'console_visible':console.visible,'application_window_unchanged':True,**enable_console_activity()})\n"
    )
    with SessionClient(connection) as client:
        result = client.command("simulation.execute_script", {"code": code})
    if result.get("status") != "success" or result.get("result", {}).get("status") == "error":
        raise RuntimeError(result)
    return result


def park_pointer(environment, geometry):
    """Move the pointer off the application so no hover help or cursor highlight is drawn into a display capture."""
    x = knob("OBS_NATIVE_FILM_POINTER_X", geometry["width"] - 1)
    y = knob("OBS_NATIVE_FILM_POINTER_Y", 0)
    # pass over the display center first so the application receives a pointer-leave and drops any hover help before the park
    subprocess.run(["xdotool", "mousemove", str(geometry["width"] // 2), str(geometry["height"] // 2)], env=environment, check=True)
    time.sleep(knob("OBS_NATIVE_FILM_POINTER_SETTLE_S", 0.3))
    subprocess.run(["xdotool", "mousemove", str(int(x)), str(int(y))], env=environment, check=True)
    location = subprocess.check_output(["xdotool", "getmouselocation"], env=environment, text=True).strip()
    return {"requested": [int(x), int(y)], "location": location}


def display_geometry(environment):
    """Measure the X display the identified window lives on, including its active refresh rate."""
    info = subprocess.check_output(["xdpyinfo"], env=environment, text=True)
    match = re.search(r"dimensions:\s+(\d+)x(\d+)", info)
    if match is None:
        raise RuntimeError("xdpyinfo did not report the display dimensions")
    modes = subprocess.check_output(["xrandr"], env=environment, text=True)
    active = re.findall(r"^\s+(\d+)x(\d+)\s+.*?(\d+(?:\.\d+)?)\*", modes, re.MULTILINE)
    if len(active) > 1:
        raise RuntimeError(f"expected one active display mode; found {len(active)}")
    if not active:
        # an X screen without a monitor (a headless server, D-272) has no refresh clock, so the capture rate must be declared; a monitor on either card reports its mode above
        if os.environ.get("OBS_NATIVE_FILM_FPS") is None:
            raise RuntimeError(f"display {environment['DISPLAY']} has no active monitor mode; set OBS_NATIVE_FILM_FPS to declare the capture rate")
        return {
            "display": environment["DISPLAY"],
            "width": int(match.group(1)),
            "height": int(match.group(2)),
            "mode": "virtual screen without a monitor mode",
            "refresh_hz": None,
            "capture_rate_source": "OBS_NATIVE_FILM_FPS",
        }
    return {
        "display": environment["DISPLAY"],
        "width": int(match.group(1)),
        "height": int(match.group(2)),
        "mode": f"{active[0][0]}x{active[0][1]}",
        "refresh_hz": float(active[0][2]),
        "capture_rate_source": "display refresh" if os.environ.get("OBS_NATIVE_FILM_FPS") is None else "OBS_NATIVE_FILM_FPS",
    }


class ConsoleGate:
    """Read the identified session's retained Console errors before and during a film; the log is never cleared."""

    def __init__(self, client, session):
        self.client = client
        self.session = session
        self.cursor = None
        self.counts = {"warning": 0, "error": 0}
        self.errors = []

    def _page(self, cursor):
        response = self.client.command("observatory.alerts", {"cursor": cursor} if cursor is not None else {})
        if response.get("status") != "success":
            raise RuntimeError(f"Console alert query failed: {response}")
        data = response.get("result", response)
        if data.get("session") != self.session:
            raise RuntimeError("Console alert page belongs to another session")
        if data.get("status") != "success":
            raise RuntimeError(f"Console alert page refused: {data.get('code')} {data.get('message')}")
        return data

    def drain(self):
        """Read every retained entry after the cursor and return the new head entries by severity."""
        new = {"warning": [], "error": []}
        while True:
            data = self._page(self.cursor)
            for entry in data["entries"]:
                if not entry.get("continuation"):
                    new[entry["severity"]].append(entry)
                    self.counts[entry["severity"]] += 1
            self.cursor = data["next_cursor"]
            if not data["has_more"]:
                break
        self.errors.extend(new["error"])
        return new


def _sample_fps(states):
    values = [s["state"].get("diagnostics", {}).get("render", {}).get("fps") for s in states]
    values = [float(v) for v in values if v is not None]
    if not values:
        return None
    ordered = sorted(values)
    return {
        "samples": len(values),
        "min": ordered[0],
        "median": statistics.median(values),
        "p95": ordered[min(len(ordered) - 1, int(round(0.95 * (len(ordered) - 1))))],
        "max": ordered[-1],
    }


def capture(connection, attempt, maximize=False, display=False):
    with SessionClient(connection) as client:
        return _capture(client, attempt, maximize or display, display)


def _capture(client, attempt, maximize, display):
    response = client.command("observatory.identity")
    if response.get("status") != "success":
        raise RuntimeError(response)
    identity = response["result"]
    config = client.configuration
    if identity["session"] != config["session"] or identity["stage"] != config["stage"]:
        raise RuntimeError("connector identity differs from the selected stage")
    environment = display_environment(session_launch_record(client.configuration))
    sizing = maximize_native_window(identity["pid"], environment) if maximize else None
    window = native_window(identity["pid"], environment)
    geometry = display_geometry(environment) if display else None
    pointer = park_pointer(environment, geometry) if display else None
    out = attempt / "outputs/validation/native_window" / identity["session"] / uuid.uuid4().hex
    out.mkdir(parents=True)
    image = out / "isaac.png"
    if display:
        subprocess.run(["import", "-window", "root", str(image)], env=environment, check=True)
    else:
        subprocess.run(["import", "-window", window["id"], str(image)], env=environment, check=True)
    after = client.command("observatory.identity")
    if after.get("status") != "success" or any(after["result"][name] != identity[name] for name in IDENTITY_FIELDS):
        raise RuntimeError("native identity changed during capture")
    atomic_json(
        image.with_suffix(".sidecar.json"),
        {
            "utc": utc(),
            "identity": identity,
            "capture_mode": "display" if display else "window",
            "window": window,
            "display": geometry,
            "sizing": sizing,
            "pointer": pointer,
            "window_modified": bool(sizing and sizing["before"] != sizing["after"]),
            "capture": str(image),
            "sha256": sha256(image),
            "scope": "whole display with the identified native window maximized" if display else "identified native application window only",
        },
    )
    print(f"Native {'display' if display else 'window'} captured session={identity['session']} pid={identity['pid']} path={image}", flush=True)
    return image


def _stop_requested(signum, frame):
    raise KeyboardInterrupt(f"stop signal {signum}")


def record(connection, attempt, duration=None, mode="window", error_gate=True):
    """Record the identified application without touching its simulation clock; display mode maximizes its window first."""
    if duration is not None and duration <= 0:
        raise ValueError("recording duration must be positive")
    if mode not in ("window", "display"):
        raise ValueError("capture mode must be window or display")
    # a background shell may hand us SIGINT ignored; both stop signals take the graceful finalize path
    signal.signal(signal.SIGINT, _stop_requested)
    signal.signal(signal.SIGTERM, _stop_requested)
    with SessionClient(connection) as client:
        return _record(client, attempt, duration, mode, error_gate)


def _window_changed(current, window, mode):
    if any(current[name] != window[name] for name in ("id", "width", "height")):
        return "native window identity or resolution changed during recording"
    if mode == "display" and (not current["full_display"] or any(current[name] != window[name] for name in ("x", "y"))):
        return "native window left its maximized display geometry during recording"
    return None


def _record(client, attempt, duration, mode, error_gate):
    response = client.command("observatory.identity")
    if response.get("status") != "success":
        raise RuntimeError(response)
    identity = response["result"]
    config = client.configuration
    if any(identity[name] != config[name] for name in ("session", "stage")):
        raise RuntimeError("connector identity differs from the selected stage")
    gate = ConsoleGate(client, identity["session"]) if error_gate else None
    baseline = gate.drain() if gate else None
    if gate and gate.counts["error"]:
        first = gate.errors[0]["raw"].strip()
        raise RuntimeError(f"Console history holds {gate.counts['error']} error(s); a film is never recorded on this session. First: {first}")
    environment = display_environment(session_launch_record(client.configuration))
    geometry = display_geometry(environment)
    sizing = maximize_native_window(identity["pid"], environment) if mode == "display" else None
    window = native_window(identity["pid"], environment)
    # pin the reference geometry through the same reader the identity ticks use, so client-origin and frame-origin conventions never disagree
    window = native_window(identity["pid"], environment, identifier=window["id"])
    if mode == "display" and not window["full_display"]:
        raise RuntimeError("native window covers neither the display as maximized nor as fullscreen after the display-mode request")
    pointer = park_pointer(environment, geometry) if mode == "display" else None
    # the display is a person's desktop: while the film records, the native window is held above every other client and any client that still lands on top fails the take by name
    above = hold_above(window["id"], environment, True) if mode == "display" and bool(knob("OBS_NATIVE_FILM_HOLD_ABOVE", 1)) else None
    top = stacking_top(environment) if mode == "display" else None
    if top is not None and not same_window(top["id"], window["id"]):
        if above:
            hold_above(window["id"], environment, False)
        raise RuntimeError(f"another window covers the native window before recording: {top['title']!r} ({top['id']})")
    occlusions = []
    last_stack = time.monotonic()
    out = attempt / "outputs/validation/native_film" / identity["session"] / uuid.uuid4().hex
    out.mkdir(parents=True)
    movie = out / "isaac.mp4"
    partial = out / "isaac.partial.mp4"
    rate = float(os.environ["OBS_NATIVE_FILM_FPS"]) if os.environ.get("OBS_NATIVE_FILM_FPS") is not None else geometry["refresh_hz"]
    if rate <= 0:
        raise ValueError("film capture rate must be positive")
    pixel_format = os.environ.get("OBS_NATIVE_FILM_PIXEL_FORMAT", "yuv420p")
    if mode == "display":
        capture_size = (geometry["width"], geometry["height"])
        grab = ["-video_size", f"{capture_size[0]}x{capture_size[1]}", "-i", f"{environment['DISPLAY']}+0,0"]
    else:
        capture_size = (window["width"], window["height"])
        grab = ["-window_id", str(int(window["id"], 16)), "-video_size", f"{capture_size[0]}x{capture_size[1]}", "-i", environment["DISPLAY"]]
    command = [
        "ffmpeg",
        "-hide_banner",
        "-nostats",
        "-f",
        "x11grab",
        "-draw_mouse",
        "0",
        "-thread_queue_size",
        str(knob("OBS_NATIVE_FILM_QUEUE_FRAMES", 1024)),
        "-framerate",
        str(rate),
        *grab,
    ]
    if duration is not None:
        command += ["-t", str(duration)]
    encoder = os.environ.get("OBS_NATIVE_FILM_ENCODER", "h264_nvenc")
    job_id = identity.get("scheduler_job_id")
    if encoder == "h264_nvenc":
        # the hardware encoder lives on the session's card, which only the session's allocation can reach; the grab and encode run inside it
        if not job_id:
            raise RuntimeError("h264_nvenc needs the session's scheduler job id; the identity carries none")
        codec = [
            "-c:v",
            "h264_nvenc",
            "-preset",
            os.environ.get("OBS_NATIVE_FILM_NVENC_PRESET", "p4"),
            "-rc",
            "vbr",
            "-cq",
            str(knob("OBS_NATIVE_FILM_NVENC_CQ", 19)),
            "-b:v",
            "0",
        ]
        launcher = ["srun", "--overlap", f"--jobid={job_id}", "--export=ALL", "--quiet"]
    elif encoder == "libx264":
        codec = ["-c:v", "libx264", "-preset", os.environ.get("OBS_NATIVE_FILM_PRESET", "veryfast"), "-crf", str(knob("OBS_NATIVE_FILM_CRF", 18))]
        launcher = []
    else:
        raise ValueError(f"unsupported film encoder {encoder}; use h264_nvenc or libx264")
    command += ["-an", *codec, "-pix_fmt", pixel_format, "-movflags", "+faststart", "-progress", "pipe:1", str(partial)]
    command = launcher + command
    started = time.monotonic()
    last_progress = started
    last_identity = started
    last_report = started
    failure = None
    stopping = False
    progress = {}
    carry = ""
    samples = []
    cotenant_samples = 0
    console_during = {"warning": 0, "error": 0}
    sidecar = {
        "utc": utc(),
        "identity": identity,
        "capture_mode": mode,
        "window": window,
        "display": geometry,
        "sizing": sizing,
        "pointer": pointer,
        "hold_above": above,
        "stacking_top_at_start": top,
        "window_modified": bool(sizing and sizing["before"] != sizing["after"]),
        "command": command,
        "encoder": encoder,
        "encoder_allocation": {"scheduler_job_id": job_id, "inside_session_allocation": bool(launcher)},
        "gpu_cotenants_at_start": gpu_cotenants(job_id),
        "rate_requested_hz": rate,
        "pixel_format": pixel_format,
        "duration_requested_s": duration,
        "console_gate": {"enabled": bool(gate), "baseline_counts": dict(gate.counts) if gate else None, "cursor_start": gate.cursor if gate else None},
        "scope": (
            "whole display with the identified native window maximized; capture cadence is the display refresh, not rendered-frame throughput"
            if mode == "display"
            else "actual native application window; capture cadence is not rendered-frame throughput"
        ),
        "timeline_modified": False,
        "status": "recording",
    }
    atomic_json(out / "recording.json", sidecar)
    print(
        f"Native film started session={identity['session']} mode={mode} window={window['id']} capture={capture_size[0]}x{capture_size[1]} capture_hz={rate} pix_fmt={pixel_format} encoder={encoder} job={job_id if launcher else 'login session'} console_gate={'on' if gate else 'off'} gpu_cotenants={len(sidecar['gpu_cotenants_at_start'])} output={out}",
        flush=True,
    )
    with (
        (out / "encoder.log").open("w") as errors,
        (out / "progress.jsonl").open("w") as history,
        (out / "state_samples.jsonl").open("w") as states,
        (out / "console_alerts.jsonl").open("w") as alerts,
    ):
        process = subprocess.Popen(command, env=environment, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=errors, start_new_session=True)
        os.set_blocking(process.stdout.fileno(), False)
        selector = selectors.DefaultSelector()
        selector.register(process.stdout, selectors.EVENT_READ)
        try:
            while process.poll() is None:
                try:
                    events = selector.select(knob("OBS_NATIVE_FILM_POLL_S", 0.2))
                    now = time.monotonic()
                    for key, _ in events:
                        block = os.read(key.fd, knob("OBS_NATIVE_FILM_READ_BYTES", 65536)).decode("utf-8", errors="replace")
                        carry += block
                        lines = carry.split("\n")
                        carry = lines.pop()
                        for line in lines:
                            name, separator, value = line.partition("=")
                            if separator:
                                progress[name] = value.strip()
                            if name == "progress":
                                last_progress = now
                                history.write(json.dumps({"utc": utc(), "elapsed_s": now - started, **progress}) + "\n")
                                history.flush()
                    if not stopping and mode == "display" and now - last_stack >= knob("OBS_NATIVE_FILM_STACK_POLL_S", 0.5):
                        last_stack = now
                        current_top = stacking_top(environment)
                        if not same_window(current_top["id"], window["id"]):
                            occlusions.append({"utc": utc(), "recording_elapsed_s": now - started, **current_top})
                            raise RuntimeError(f"display occluded during recording by {current_top['title']!r} ({current_top['id']}) at {now - started:.2f} s")
                    if not stopping and now - last_identity >= knob("OBS_NATIVE_FILM_IDENTITY_S", 2.0):
                        latest = client.command("observatory.identity")
                        current = native_window(identity["pid"], environment, identifier=window["id"])
                        if latest.get("status") != "success" or any(latest["result"][name] != identity[name] for name in IDENTITY_FIELDS):
                            raise RuntimeError("native identity changed during recording")
                        changed = _window_changed(current, window, mode)
                        if changed:
                            raise RuntimeError(changed)
                        state = client.command("observatory.state")
                        if state.get("status") != "success" or state["result"].get("session") != identity["session"]:
                            raise RuntimeError("physical state sample failed during recording")
                        cotenants = gpu_cotenants(identity.get("scheduler_job_id"))
                        sample = {"utc": utc(), "recording_elapsed_s": now - started, "state": state["result"], "gpu_cotenants": cotenants}
                        if cotenants:
                            cotenant_samples += 1
                        samples.append(sample)
                        states.write(json.dumps(sample) + "\n")
                        states.flush()
                        if gate:
                            new = gate.drain()
                            for severity in ("warning", "error"):
                                for entry in new[severity]:
                                    console_during[severity] += 1
                                    alerts.write(json.dumps({"utc": utc(), "recording_elapsed_s": now - started, **entry}) + "\n")
                            alerts.flush()
                            if new["error"]:
                                raise RuntimeError(f"Console error during recording: {new['error'][0]['raw'].strip()}")
                        last_identity = now
                    if now - last_report >= knob("OBS_NATIVE_FILM_REPORT_S", 5.0):
                        fps = samples[-1]["state"].get("diagnostics", {}).get("render", {}).get("fps") if samples else None
                        print(
                            f"Native film progress elapsed_s={now - started:.3f} frame={progress.get('frame', 'pending')} dup={progress.get('dup_frames', '0')} drop={progress.get('drop_frames', '0')} video_time={progress.get('out_time', 'pending')} rendered_fps={fps} console_warnings={console_during['warning']} bytes={partial.stat().st_size if partial.exists() else 0} encoder_pid={process.pid}",
                            flush=True,
                        )
                        last_report = now
                    if now - last_progress > knob("OBS_NATIVE_FILM_STALL_S", 30.0):
                        raise RuntimeError(
                            f"encoder progress stalled; pid={process.pid} state={process.poll()} bytes={partial.stat().st_size if partial.exists() else 0} last_progress_age_s={now - last_progress}"
                        )
                except (KeyboardInterrupt, Exception) as exc:
                    if stopping:
                        failure = f"encoder did not finalize after stop: {type(exc).__name__}: {exc}"
                        print(
                            f"Native film liveness pid={process.pid} state={process.poll()} last_progress_age_s={now - last_progress} bytes={partial.stat().st_size if partial.exists() else 0}; terminating the stalled encoder only",
                            flush=True,
                        )
                        process.terminate()
                        break
                    failure = None if isinstance(exc, KeyboardInterrupt) else f"{type(exc).__name__}: {exc}"
                    stopping = True
                    last_progress = time.monotonic()
                    process.stdin.write(b"q\n")
                    process.stdin.flush()
                    print(f"Native film finalizing pid={process.pid} reason={failure or 'operator stop'}; Isaac remains running", flush=True)
            code = process.wait()
        finally:
            selector.close()
            process.stdin.close()
            process.stdout.close()
            if above:
                try:
                    hold_above(window["id"], environment, False)
                except Exception as exc:
                    print(f"Native film could not lift the above state from {window['id']}: {exc}", flush=True)
    if code != 0:
        failure = f"encoder exited {code}; inspect {out / 'encoder.log'}"
    frames = int(progress.get("frame", "0") or 0)
    dup = int(progress.get("dup_frames", "0") or 0)
    drop = int(progress.get("drop_frames", "0") or 0)
    cadence = {
        "frames": frames,
        "dup_frames": dup,
        "drop_frames": drop,
        "dup_fraction": dup / frames if frames else None,
        "drop_fraction": drop / frames if frames else None,
        "max_dup_fraction": knob("OBS_NATIVE_FILM_MAX_DUP_FRACTION", 0.05),
        "max_drop_fraction": knob("OBS_NATIVE_FILM_MAX_DROP_FRACTION", 0.01),
    }
    try:
        if failure is None:
            latest = client.command("observatory.identity")
            current = native_window(identity["pid"], environment, identifier=window["id"])
            if latest.get("status") != "success" or any(latest["result"][name] != identity[name] for name in IDENTITY_FIELDS):
                failure = "native identity changed before final recording verification"
            elif _window_changed(current, window, mode):
                failure = "native window changed before final recording verification"
        if failure is None and gate:
            new = gate.drain()
            console_during["warning"] += len(new["warning"])
            console_during["error"] += len(new["error"])
            if new["error"]:
                failure = f"Console error before final recording verification: {new['error'][0]['raw'].strip()}"
        if failure is None and frames and (cadence["dup_fraction"] > cadence["max_dup_fraction"] or cadence["drop_fraction"] > cadence["max_drop_fraction"]):
            failure = f"capture cadence outside the declared floors: dup_fraction={cadence['dup_fraction']:.4f} drop_fraction={cadence['drop_fraction']:.4f}"
        if failure is None:
            probe = json.loads(
                subprocess.check_output(["ffprobe", "-v", "error", "-count_frames", "-show_streams", "-show_format", "-of", "json", str(partial)], text=True)
            )
            stream = probe["streams"][0]
            if (stream["width"], stream["height"]) != capture_size or int(stream.get("nb_read_frames", "0")) <= 0:
                failure = "encoder produced frames at the wrong resolution or none at all"
            else:
                partial.replace(movie)
                sidecar.update(probe=probe, capture=str(movie), sha256=sha256(movie))
    except Exception as exc:
        failure = f"final verification failed: {type(exc).__name__}: {exc}"
    sidecar.update(
        status="failed" if failure else "recorded",
        failure=failure,
        elapsed_s=time.monotonic() - started,
        encoder_returncode=code,
        progress=progress,
        cadence=cadence,
        rendered_fps=_sample_fps(samples),
        state_samples=len(samples),
        gpu_cotenant_samples=cotenant_samples,
        occlusions=occlusions,
        gpu_cotenants_at_end=gpu_cotenants(job_id),
        console_during=console_during,
        console_gate_cursor_end=gate.cursor if gate else None,
    )
    atomic_json(out / "recording.json", sidecar)
    print(
        f"Native film finished status={sidecar['status']} frames={frames} dup={dup} drop={drop} rendered_fps={sidecar['rendered_fps']} console_during={console_during} path={partial if failure else movie} evidence={out / 'recording.json'}",
        flush=True,
    )
    if failure:
        raise RuntimeError(failure)
    return movie


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--connection", required=True, type=Path)
    parser.add_argument("--attempt", required=True, type=Path)
    parser.add_argument("--maximize", action="store_true", help="screenshot: maximize the identified window first")
    parser.add_argument("--display", action="store_true", help="capture the whole display with the identified window maximized")
    parser.add_argument("--record", action="store_true")
    parser.add_argument("--duration", type=float)
    parser.add_argument("--show-console", action="store_true")
    parser.add_argument("--no-error-gate", action="store_true", help="diagnostic recordings only; a film for review or publication keeps the gate")
    args = parser.parse_args()
    if args.record and args.maximize:
        parser.error("use --display to record the maximized window on the whole display")
    if args.duration is not None and not args.record:
        parser.error("--duration requires --record")
    if args.no_error_gate and not args.record:
        parser.error("--no-error-gate applies to --record")
    if args.show_console:
        show_console(args.connection)
    if args.record:
        record(args.connection, args.attempt, args.duration, "display" if args.display else "window", not args.no_error_gate)
    else:
        capture(args.connection, args.attempt, args.maximize, args.display)
