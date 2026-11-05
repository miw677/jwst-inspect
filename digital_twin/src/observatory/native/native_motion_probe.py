"""Measure native navigation with frame identities and unchanged scene fidelity."""

import json
import math
import os
import time
import traceback
import uuid

import numpy as np
import omni.kit.app
from omni.kit.viewport.utility import capture_viewport_to_file

from observatory.common import atomic_json, knob, sha256, utc
from observatory.runtime import Runtime


async def motion_probe():
    r = Runtime.active_instance
    app = omni.kit.app.get_app()
    label = str(knob("OBS_MOTION_CONDITION", "baseline"))
    directory = r.root / "outputs/validation/motion" / r.session / (label + "_" + uuid.uuid4().hex)
    directory.mkdir(parents=True)
    seconds = knob("OBS_MOTION_PHASE_S", 6.0)
    turn_rate = knob("OBS_MOTION_YAW_DEG_S", 12.0)
    zoom_rate = knob("OBS_MOTION_ZOOM_LOG_S", 0.18)
    pan_rate = knob("OBS_MOTION_PAN_S", 0.03)
    targets = [name for i, name in enumerate(r.ref.names) if r.snapshot["active"][i]]
    selection = str(knob("OBS_MOTION_TARGETS", ""))
    if selection:
        requested = selection.split(",")
        if set(requested) - set(targets):
            raise ValueError(f"unknown or inactive targets {set(requested) - set(targets)}")
        targets = requested
    phases = []
    current = {"name": "setup", "target": r.focus}
    samples = []
    started = time.perf_counter()
    settings = __import__("carb").settings.get_settings()
    renderer_keys = (
        "/rtx/rendermode",
        "/rtx/post/aa/op",
        "/rtx/post/dlss/execMode",
        "/rtx-transient/hydra/geometrystreaming/active",
        "/app/player/playSimulations",
        "/app/vsync",
    )
    identity = {
        "session": r.session,
        "source_sha256": os.environ.get("OBS_SOURCE_SHA256"),
        "source_revision": os.environ.get("OBS_SOURCE_REVISION"),
        "stage": str(r.stage_path),
        "stage_sha256": sha256(r.stage_path),
        "resolution": list(r.view.resolution),
        "settings": {key: settings.get(key) for key in renderer_keys},
    }
    last = {"wall": started, "frame": None, "frame_wall": None, "eye": r.eye.copy()}

    def record(event):
        now = time.perf_counter()
        frame = r.view.frame_info.get("frame_number")
        changed = frame != last["frame"]
        interval = None
        if changed and last["frame_wall"] is not None:
            interval = now - last["frame_wall"]
        row = {
            "wall_s": now - started,
            "update_s": now - last["wall"],
            "render_frame": frame,
            "render_changed": changed,
            "render_delivery_interval_s": interval,
            "phase": current["name"],
            "target": current["target"],
            "epoch": float(r.snapshot["et"]),
            "renderer_fps": float(r.view.fps),
            "eye_m": r.eye.tolist(),
            "camera_to_world": r.rotation.ravel().tolist(),
            "origin_m": r.origin.tolist(),
            "phases": getattr(r, "latest_phase_wall_s", {}),
            "body_writes": getattr(r, "body_write_report", {}),
            "presentation": getattr(r, "display_status", None),
        }
        samples.append(row)
        last.update(wall=now, frame=frame, eye=r.eye.copy())
        if changed:
            last["frame_wall"] = now

    sub = app.get_update_event_stream().create_subscription_to_pop(record, name="observatory motion evidence")

    async def phase(name, action=None):
        current.update(name=name, target=r.focus)
        begin = time.perf_counter()
        previous = begin
        while time.perf_counter() - begin < seconds:
            await app.next_update_async()
            now = time.perf_counter()
            delta = now - previous
            previous = now
            if r.sub is None:
                raise RuntimeError(f"runtime halted: {r.runtime_error}")
            if action:
                action(delta, now - begin)
        rows = [x for x in samples if x["wall_s"] >= begin - started and x["phase"] == name and x["target"] == r.focus]
        intervals = np.asarray([x["render_delivery_interval_s"] for x in rows if x["render_delivery_interval_s"] is not None])
        result = {
            "target": r.focus,
            "phase": name,
            "elapsed_s": time.perf_counter() - begin,
            "updates": len(rows),
            "unique_render_frames": sum(x["render_changed"] for x in rows),
            "render_delivery_ms": dict(
                zip(
                    ("p50", "p95", "p99", "max"),
                    ([float(x) for x in np.percentile(intervals * 1000, [50, 95, 99])] + [float(intervals.max() * 1000)]) if len(intervals) else [None] * 4,
                    strict=False,
                )
            ),
        }
        phases.append(result)
        atomic_json(directory / "progress.json", {"status": "running", "identity": identity, "phases": phases})
        print(f"Motion phase complete target={r.focus} phase={name} result={result}", flush=True)

    try:
        r.pause()
        while r.physics.future is not None:
            await app.next_update_async()
        truth = r.snapshot["states"].copy()
        for target in targets:
            current.update(name="focus_transition", target=target)
            result = r.set_focus(target)
            if hasattr(result, "future"):
                await result.future
            await phase("dwell")
            capture = capture_viewport_to_file(r.view, str(directory / (target + "_dwell.png")))
            await capture.wait_for_result()
            await phase("orbit", lambda dt, t: r.orbit(yaw_degrees=turn_rate * dt, pitch_degrees=turn_rate * dt * math.sin(t)))
            await phase("zoom", lambda dt, t: r.zoom(math.exp(zoom_rate * dt * (1 if t < seconds / 2 else -1))))
            await phase("pan", lambda dt, t: r.pan(horizontal=pan_rate * dt * (1 if t < seconds / 2 else -1), vertical=0.0))
            if not np.array_equal(truth, r.snapshot["states"]):
                raise RuntimeError("camera navigation modified authoritative physical states")
        status = "passed"
    except BaseException as exc:
        status = "failed"
        atomic_json(directory / "error.json", {"error": str(exc), "traceback": traceback.format_exc()})
        raise
    finally:
        sub = None
        with (directory / "frames.jsonl").open("w") as stream:
            for row in samples:
                stream.write(json.dumps(row) + "\n")
        result = {
            "status": locals().get("status", "failed"),
            "utc": utc(),
            "identity": identity,
            "phases": phases,
            "samples": len(samples),
            "elapsed_s": time.perf_counter() - started,
            "frames_sha256": sha256(directory / "frames.jsonl"),
            "limitations": "render frame delivery sampled on Kit updates; not physical monitor presentation timestamps; use native-window film for visible pacing",
            "fidelity_changed": False,
        }
        atomic_json(directory / "result.json", result)
        print(f"Motion probe complete result={directory / 'result.json'}", flush=True)


validation_task = Runtime.active_instance.track_task(motion_probe(), "native_motion_probe")
