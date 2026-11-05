"""Retain a bounded Python profile without changing scene fidelity or renderer settings."""

import cProfile
import io
import pstats
import time

import omni.kit.app

from observatory.common import atomic_json, knob
from observatory.runtime import Runtime


async def profile():
    r = Runtime.active_instance
    directory = r.root / "outputs/validation" / r.session
    directory.mkdir(parents=True, exist_ok=True)
    profiler = cProfile.Profile()
    frames = []
    started = time.perf_counter()
    profiler.enable()
    try:
        for index in range(knob("OBS_PROFILE_UPDATE_FRAMES", 120)):
            await omni.kit.app.get_app().next_update_async()
            frames.append({"wall_s": time.perf_counter() - started, "render_fps": r.view.fps, "frame_number": r.view.frame_info.get("frame_number")})
    finally:
        profiler.disable()
        profiler.dump_stats(str(directory / "python_profile.pstats"))
    stream = io.StringIO()
    pstats.Stats(profiler, stream=stream).strip_dirs().sort_stats("cumulative").print_stats(knob("OBS_PROFILE_REPORT_ROWS", 40))
    (directory / "python_profile.txt").write_text(stream.getvalue())
    atomic_json(
        directory / "python_profile.json",
        {
            "session": r.session,
            "focus": r.focus,
            "physical_epoch": r.snapshot["et"],
            "frames": frames,
            "fidelity_changed": False,
            "limitations": "profiling overhead included; diagnostic attribution only",
        },
    )
    print(f"Native Python profile ready path={directory}", flush=True)


Runtime.active_instance.track_task(profile(), "native_python_profile")
