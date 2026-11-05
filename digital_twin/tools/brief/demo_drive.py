#!/usr/bin/env python3
"""Drive one continuous live inspection per target on a running native observatory session while its Director window is recorded: handover and approach inside the safety shells, a tracked survey with the Sensor Wall and the automatic lamps, close passes on named areas, and the thermal zoom with snapshots taken only once the tracker holds the thermal sensor in field and settled.

Every wait is a stall window on the session's own state (encounter phase, tracking status), never a guessed duration; the record names each step's wall time so the recording can be cut and captioned from it, and each step's Director window capture joins the brief's Omniverse still set.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import signal
import subprocess
import sys
import time
from datetime import UTC, datetime
from pathlib import Path

PACKAGE = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PACKAGE / "tools/observatory"))

from control import SessionClient, call  # noqa: E402


def knob(name: str, default):
    return type(default)(os.environ.get(name, default))


class Drive:
    def __init__(self, connection: Path, attempt: Path, out: Path):
        self.connection, self.attempt, self.out = connection, attempt, out
        self.session = json.loads(connection.read_text())["session"]
        self.stall_s, self.poll_s = knob("BRIEF_DEMO_STALL_S", 900.0), knob("BRIEF_DEMO_POLL_S", 2.0)
        self.steps: list[dict] = []

    def settle(self, response: dict) -> dict:
        result = response.get("result") or {}
        operation = result.get("operation") if isinstance(result, dict) else None
        if not operation or result.get("status") != "accepted":
            return response
        last, changed = None, time.monotonic()
        while True:
            body = (call(self.connection, "observatory.operation", {"identifier": operation}, self.session).get("result") or {}).get("operation") or {}
            event = str(body.get("event", ""))
            if json.dumps(body, sort_keys=True, default=str) != last:
                last, changed = json.dumps(body, sort_keys=True, default=str), time.monotonic()
            if event.endswith((".completed", ".failed", ".error")):
                return {"status": "success" if event.endswith("completed") else "error", "result": body}
            if time.monotonic() - changed > self.stall_s:
                raise RuntimeError(f"operation {operation} unchanged for {self.stall_s} s: {body}")
            time.sleep(self.poll_s)

    def act(self, name: str, **params):
        with SessionClient(self.connection, self.session) as client:
            response = self.settle(client.action(name, params))
        if response.get("status") == "error":
            raise RuntimeError(f"{name} {params} failed: {json.dumps(response, default=str)[:1500]}")
        body = response.get("result") or {}
        print(f"[DEMO act] {name} {json.dumps(params)} ok", flush=True)
        return body.get("result", body) if isinstance(body, dict) else body

    def packet(self) -> tuple[str | None, dict]:
        result = call(self.connection, "observatory.encounter", {}, self.session).get("result") or {}
        return result.get("target"), result.get("packet") or {}

    def wait(self, label: str, done) -> dict:
        """Poll the encounter until done(target, packet) holds; the stall window restarts whenever the phase, area, sensor or held state changes or the encounter's clock advances, so a slow but moving encounter is never cut off."""
        last, changed, clock = None, time.monotonic(), None
        while True:
            target, current = self.packet()
            status = ((current.get("tracking") or {}).get("status")) or {}
            if done(target, current, status):
                return {"target": target, "phase": current.get("phase"), "status": status}
            now = (target, current.get("phase"), status.get("area"), status.get("sensor"), status.get("held"), status.get("in_field"))
            et = status.get("et", current.get("et"))
            if et is not None and et != clock:
                clock, changed = et, time.monotonic()
            if now != last:
                print(f"[DEMO wait] {label} {now} error_px={status.get('error_px')} et={et}", flush=True)
                last, changed = now, time.monotonic()
            if time.monotonic() - changed > self.stall_s:
                raise RuntimeError(f"{label}: encounter unchanged for {self.stall_s} s at {now}")
            time.sleep(self.poll_s)

    def converged(self, sensor: str | None = None, area: str | None = None):
        """The tracker holds the named sensor on the named area, in field, not held by the Sun or a maneuver, inside the error the knob allows."""
        limit = knob("BRIEF_DEMO_TRACK_ERROR_PX", 60.0)

        def done(_target, _packet, status):
            return (status.get("in_field") and not status.get("held") and status.get("error_px") is not None and float(status["error_px"]) <= limit
                    and (sensor is None or status.get("sensor") == sensor) and (area is None or status.get("area") == area))
        return done

    def capture(self, label: str) -> str:
        p = subprocess.run(["/usr/bin/python3", str(PACKAGE / "tools/observatory/capture_native_window.py"), "--connection", str(self.connection), "--attempt", str(self.attempt)], capture_output=True, text=True)
        path = p.stdout.strip().splitlines()[-1].rsplit("path=", 1)[-1] if p.returncode == 0 and p.stdout.strip() else None
        if not path or not Path(path).is_file():
            raise RuntimeError(f"window capture failed: {p.stdout[-800:]} {p.stderr[-800:]}")
        dest = self.out / "stills" / f"{label}.png"
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(path, dest)
        return str(dest)

    def step(self, target: str, label: str, state: dict | None = None, still: bool = True):
        _, current = self.packet()
        performance = self.act("performance")
        row = {"label": f"{target}_{label}", "wall_utc": datetime.now(UTC).isoformat(timespec="milliseconds"), "wall_epoch": time.time(), "phase": current.get("phase"),
               "tracking": current.get("tracking"), "lamps": ((current.get("operator") or {}).get("lamps_on")), "fps_median": performance.get("fps_median"), "state": state}
        if still:
            row["still"] = self.capture(f"{target}_{label}")
        self.steps.append(row)
        status = ((current.get("tracking") or {}).get("status")) or {}
        print(f"[DEMO step] {target} {label}: phase={row['phase']} area={status.get('area')} sensor={status.get('sensor')} error_px={status.get('error_px')} lamps={row['lamps']} fps={row['fps_median']}", flush=True)
        return row


def record(job: str, out: Path):
    """The Director window on display :1 recorded inside the session's own job with NVENC."""
    command = ["srun", "--overlap", f"--jobid={job}", "-n1", "env", "DISPLAY=:1", "XAUTHORITY=/run/jwst-display-x1/Xauthority", "ffmpeg", "-loglevel", "error", "-y", "-f", "x11grab",
               "-framerate", str(knob("BRIEF_DEMO_CAPTURE_FPS", 30)), "-video_size", knob("BRIEF_DEMO_CAPTURE_SIZE", "2560x1440"), "-i", ":1.0+0,0", "-c:v", "h264_nvenc", "-preset", "p5", "-cq", str(knob("BRIEF_DEMO_CAPTURE_CQ", 18)), "-pix_fmt", "yuv420p", str(out)]
    started = time.time()
    return subprocess.Popen(command, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=out.with_suffix(".ffmpeg.log").open("w")), started


def stop(process: subprocess.Popen, out: Path):
    subprocess.run(["pkill", "-INT", "-f", f"ffmpeg -loglevel error -y -f x11grab .* {out}"], check=False)
    try:
        process.wait(timeout=knob("BRIEF_DEMO_STOP_GRACE_S", 60.0))
    except subprocess.TimeoutExpired:
        process.send_signal(signal.SIGINT)
        process.wait()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--connection", type=Path, required=True)
    parser.add_argument("--attempt", type=Path, required=True)
    parser.add_argument("--job", required=True, help="the session's scheduler job, which the recorder joins")
    parser.add_argument("--config", type=Path, default=PACKAGE / "config/brief/demo_drive_v1.json")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--targets", default="JWST,Roman")
    args = parser.parse_args()
    spec = json.loads(args.config.read_text())
    args.out.mkdir(parents=True, exist_ok=True)
    drive = Drive(args.connection, args.attempt, args.out)
    result = {"schema": "brief-demo-drive-v1", "session": drive.session, "job": args.job, "config": str(args.config), "targets": {}}
    for target in args.targets.split(","):
        plan = spec["targets"][target]
        print(f"[DEMO] {target}: preparing at {plan['utc']}", flush=True)
        drive.act("pause")
        drive.act("encounter", running=False)
        drive.act("rate", value=1.0)
        drive.act("mission", running=True)
        drive.act("seek", utc=plan["utc"])
        drive.act("reseed")
        drive.act("encounter", running=True, config=plan["config"])
        drive.act("sensor_wall", visible=True)
        drive.act("zones", visible=True)
        drive.act("track", mode="auto", view=True)
        drive.act("focus", target="VERITAS", preset="inspector_chase")
        video = args.out / f"{target.lower()}_demo_capture.mp4"
        recorder, started = record(args.job, video)
        drive.steps = []
        try:
            drive.act("rate", value=float(plan["approach_rate"]))
            drive.act("play")
            drive.step(target, "approach", still=True)
            drive.wait(f"{target} approach", lambda t, p, _s, name=target: t == name and p.get("phase") == "survey")
            drive.act("rate", value=float(plan["survey_rate"]))
            drive.wait(f"{target} survey tracking", drive.converged())
            drive.step(target, "survey")
            for area in plan["areas"]:
                drive.act("track", area=area, target=target)
                drive.wait(f"{target} {area}", drive.converged(area=area))
                drive.step(target, f"area_{area}")
            # the thermal zoom tracks on its own boresight; a snapshot waits until the tracker holds it there
            drive.act("sensor_wall", select=plan["thermal_sensor"])
            drive.wait(f"{target} thermal", drive.converged(sensor=plan["thermal_sensor"]))
            snapshot = drive.act("thermal_snapshot", camera_path=f"/World/Inspector/Sensors/{plan['thermal_sensor']}")
            drive.step(target, "thermal_zoom", state={"snapshot": snapshot})
            drive.act("sensor_wall", select=plan["return_sensor"])
            drive.act("track", mode="auto", sensor="default")
            if "orbit_rate" in plan:
                # the rest of the survey rings, every pass, until the encounter leaves the survey phase, so the film holds the complete orbit
                drive.act("rate", value=float(plan["orbit_rate"]))
                drive.wait(f"{target} orbit", lambda t, p, _s, name=target: t == name and p.get("phase") not in (None, "approach", "survey"))
                drive.act("rate", value=float(plan["survey_rate"]))
                drive.step(target, "orbit_complete")
            else:
                drive.act("rate", value=float(plan["tour_rate"]))
                tour_started, tour_s = time.monotonic(), float(plan["tour_s"])
                while time.monotonic() - tour_started < tour_s:
                    time.sleep(drive.poll_s)
                drive.act("rate", value=float(plan["survey_rate"]))
                drive.wait(f"{target} tour end", drive.converged())
                drive.step(target, "tour_end")
        finally:
            stop(recorder, video)
        result["targets"][target] = {"video": str(video), "record_started_epoch": started, "steps": list(drive.steps)}
        (args.out / "demo_drive.json").write_text(json.dumps(result, indent=1, default=str) + "\n")
        print(f"[DEMO] {target} done video={video} steps={len(drive.steps)}", flush=True)
    drive.act("pause")
    print(f"[DEMO] finished {args.out / 'demo_drive.json'}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
