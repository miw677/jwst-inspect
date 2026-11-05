"""Measure renderer frame rate with idle scientific annotators attached and detached."""

import time
import uuid

import numpy as np
import omni.kit.app

from observatory.common import atomic_json, knob
from observatory.runtime import Runtime


async def check():
    r = Runtime.active_instance
    app = omni.kit.app.get_app()
    out = r.root / "outputs/validation/recorder_overhead" / r.session / uuid.uuid4().hex
    out.mkdir(parents=True)
    if r.recorder.busy or r.transition or r.playing:
        raise RuntimeError("recorder overhead requires a settled paused native view")
    cases = []
    physical = r.snapshot["states"].copy()
    camera = np.asarray(r.camera_op.Get()).copy()
    initial_attached = r.recorder.attached
    try:
        for attached in (True, False, True):
            if attached and not r.recorder.attached:
                r.recorder.writer.attach(r.recorder.product, trigger=None)
            elif not attached and r.recorder.attached:
                r.recorder.writer.detach()
            r.recorder.attached = attached
            start = time.perf_counter()
            samples = []
            while time.perf_counter() - start < knob("OBS_RECORDER_OVERHEAD_WARMUP_S", 2.0):
                await app.next_update_async()
            start = time.perf_counter()
            while time.perf_counter() - start < knob("OBS_RECORDER_OVERHEAD_SAMPLE_S", 6.0):
                await app.next_update_async()
                samples.append(
                    {"elapsed_s": time.perf_counter() - start, "render_fps": float(r.view.fps), "frame_number": r.view.frame_info.get("frame_number")}
                )
            cases.append({"attached": attached, "samples": samples, "median_reported_render_fps": float(np.median([v["render_fps"] for v in samples]))})
            atomic_json(out / "progress.json", {"status": "running", "cases": cases})
    finally:
        if initial_attached and not r.recorder.attached:
            r.recorder.writer.attach(r.recorder.product, trigger=None)
        elif not initial_attached and r.recorder.attached:
            r.recorder.writer.detach()
        r.recorder.attached = initial_attached
    np.testing.assert_array_equal(physical, r.snapshot["states"])
    np.testing.assert_array_equal(camera, np.asarray(r.camera_op.Get()))
    atomic_json(
        out / "result.json",
        {
            "status": "measured",
            "cases": cases,
            "resolution": r.view.resolution,
            "scope": "matched paused native scene, attached-detached-attached idle recorder; no change to source or render fidelity",
        },
    )
    r.activity.emit("validation.recorder_overhead.completed", path=str(out / "result.json"))


Runtime.active_instance.track_task(check(), "native_recorder_overhead")
