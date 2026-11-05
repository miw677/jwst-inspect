"""Exercise coherent year changes through native seeks, playback and active dynamics."""

import calendar
import time
import uuid

import numpy as np
import omni.kit.app

from observatory.calendar_time import coordinate
from observatory.common import atomic_json, knob
from observatory.runtime import Runtime


async def checks():
    r = Runtime.active_instance
    app = omni.kit.app.get_app()
    out = r.root / "outputs/validation/native_calendar" / r.session / uuid.uuid4().hex
    initial = r.snapshot["et"]
    initial_states = r.snapshot["states"].copy()
    rows = []
    observations = 0

    def consistent():
        nonlocal observations
        civil = coordinate(r.ref, r.snapshot["et"])
        observations += 1
        if civil["year"] != r.year or r.overlay.path_year != r.year:
            raise RuntimeError("rendered physical epoch and reference path years differ")
        if r.year_model.as_int != r.year or r.day_slider.max != civil["days"]:
            raise RuntimeError("director year or leap-year limit differs from the displayed state")

    async def settle(answer):
        if answer["status"] != "accepted":
            raise RuntimeError(answer)
        previous = None
        changed = time.perf_counter()
        reported = changed
        while True:
            await app.next_update_async()
            consistent()
            operation = r.activity.operation(answer["operation"])
            if operation["event"] in ("action.completed", "action.failed", "action.cancelled"):
                break
            stat = (r.physics.directory / "worker.log").stat()
            signature = (r.snapshot["et"], stat.st_size, stat.st_mtime_ns)
            if signature != previous:
                previous = signature
                changed = time.perf_counter()
            if time.perf_counter() - changed > knob("OBS_CALENDAR_NATIVE_STALL_S", 120.0):
                raise RuntimeError(f"calendar action stalled: {operation}")
            if time.perf_counter() - reported > knob("OBS_CALENDAR_NATIVE_PROGRESS_S", 2.0):
                reported = time.perf_counter()
                atomic_json(out / "progress.json", {"operation": operation, "state": r.state(), "observations": observations})
        if operation["event"] != "action.completed":
            raise RuntimeError(operation)
        rows.append({"operation": operation, "state": r.state(), "paths_year": r.overlay.path_year})
        atomic_json(out / "progress.json", {"checks": rows, "observations": observations})

    async def action(name, **params):
        await settle(r.dispatch(name, source="validation", **params))

    try:
        if r.playing or r.physics.future or r.transition or r.recording.active:
            raise RuntimeError("calendar test requires a settled paused scene")
        await action("mode", mode="reference")
        for year in map(int, knob("OBS_CALENDAR_NATIVE_YEARS", "2024,2026").split(",")):
            await action("year", value=year)
            if r.snapshot["et"] != r.ref.epoch(f"{year}-01-01T00:00:00"):
                raise RuntimeError("Set year did not select January first")
            days = 366 if calendar.isleap(year) else 365
            await action("seek", day=days)
            if r.year != year + 1:
                raise RuntimeError("year-end day did not select the next year")
            epsilon = knob("OBS_CALENDAR_BOUNDARY_TEST_S", 0.000125)
            await action("step", seconds=-epsilon)
            if r.year != year or not r.snapshot["et"] < r.ref.epoch(f"{year + 1}-01-01T00:00:00"):
                raise RuntimeError("fine reverse boundary step rounded into the next year")
            await action("seek", utc=f"{year}-02-29T12:00:00" if calendar.isleap(year) else f"{year}-03-01T12:00:00")
            if not np.isclose(r.day_model.as_float, 59.5):
                raise RuntimeError("selected day did not follow completed date seek")
        year = int(knob("OBS_CALENDAR_DYNAMICS_YEAR", 2024))
        boundary = r.ref.epoch(f"{year}-01-01T00:00:00")
        span = knob("OBS_CALENDAR_DYNAMICS_SPAN_S", 2.0)
        await action("seek", tdb_et=boundary - span)
        await action("reseed")
        await action("mode", mode="dynamics")
        branch = r.snapshot["branch"]
        await action("step", seconds=2 * span)
        if r.year != year or r.snapshot["branch"] != branch:
            raise RuntimeError("forward year crossing reseeded active dynamics")
        await action("seek", tdb_et=boundary - span)
        if r.year != year - 1 or r.snapshot["branch"] != branch:
            raise RuntimeError("recorded reverse navigation changed the branch")
        await action("mode", mode="reference")
        for direction in (1, -1):
            await action("seek", tdb_et=boundary - direction * span)
            r.dispatch("rate", source="validation", value=direction * knob("OBS_CALENDAR_PLAY_RATE", 20.0))
            started = time.perf_counter()
            r.dispatch("play", source="validation")
            while (r.snapshot["et"] - boundary) * direction <= 0:
                await app.next_update_async()
                consistent()
                if not r.playing:
                    raise RuntimeError("reference playback stopped at an unrelated dynamics seed")
                if time.perf_counter() - started > knob("OBS_CALENDAR_NATIVE_STALL_S", 120.0):
                    raise RuntimeError("playback failed to cross the calendar boundary")
            r.dispatch("pause", source="validation")
            while r.physics.future is not None:
                await app.next_update_async()
                consistent()
            rows.append({"play_direction": direction, "state": r.state()})
        await action("seek", tdb_et=initial)
        await action("reseed")
        await action("mode", mode="dynamics")
        np.testing.assert_array_equal(r.snapshot["states"], initial_states)
        r.dispatch("rate", source="validation", value=knob("OBS_TIME_RATE_S_S", 86400.0))
        atomic_json(
            out / "result.json",
            {
                "status": "passed",
                "identity": r.identity(),
                "checks": rows,
                "per_update_calendar_observations": observations,
                "leap_day_and_endpoint": True,
                "active_branch_preserved_across_year": True,
                "forward_and_reverse_reference_playback": True,
                "initial_state_restored": True,
                "scope": "native coherent epoch, calendar, reference paths and slider limits; long-horizon physical accuracy is separate",
            },
        )
        r.activity.emit("validation.calendar.completed", path=str(out / "result.json"))
    except Exception as exc:
        r.playing = False
        atomic_json(out / "result.json", {"status": "failed", "error": f"{type(exc).__name__}: {exc}", "checks": rows, "observations": observations})
        raise


validation_task = Runtime.active_instance.track_task(checks(), "native_calendar_validation")
