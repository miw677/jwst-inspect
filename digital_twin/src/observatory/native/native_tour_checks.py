"""Exercise contextual chapters, operator interruption and native camera ownership."""

import asyncio
import json
import time
import uuid

import numpy as np
import omni.kit.app
from pxr import Gf

from observatory.common import atomic_json, knob
from observatory.runtime import Runtime


def completed_flyovers(history):
    actions = [row.get("result", {}) for row in history]
    return {row["result"]["body"] for row in actions if row.get("action") == "flyover" and row.get("event") == "action.completed"}


async def checks():
    r = Runtime.active_instance
    app = omni.kit.app.get_app()
    out = r.root / "outputs/validation/native_tour" / r.session / uuid.uuid4().hex
    rows = []
    r.dispatch("pause", source="validation")
    physical = r.snapshot["states"].copy()

    async def updates(count):
        for _ in range(count):
            await app.next_update_async()

    async def until_started():
        while r.tour and not r.transition:
            await app.next_update_async()
        if not r.transition:
            raise RuntimeError("tour failed before its first transition")

    try:
        first = r.dispatch("tour", source="validation", running=True)
        if first["status"] != "accepted":
            raise RuntimeError(first)
        await until_started()
        stopped = r.dispatch("tour", source="validation", running=False)
        await updates(knob("OBS_TOUR_TEST_SETTLE_UPDATES", 3))
        if r.tour or r.transition or r.activity.operation(first["operation"])["event"] != "action.cancelled":
            raise RuntimeError("stop did not cancel the tour and camera operation")
        rows.append({"kind": "stop cancels motion", "result": stopped})
        second = r.dispatch("tour", source="validation", running=True)
        await until_started()
        manual = r.dispatch("frame", source="validation", frame="earth")
        await updates(knob("OBS_TOUR_TEST_SETTLE_UPDATES", 3))
        if r.tour or r.transition or r.activity.operation(second["operation"])["event"] != "action.cancelled":
            raise RuntimeError("operator frame action did not cancel tour ownership")
        rows.append({"kind": "operator action takeover", "result": manual})
        third = r.dispatch("tour", source="validation", running=True)
        await until_started()
        matrix = np.asarray(r.camera_op.Get()).copy()
        matrix[3, 0] += knob("OBS_TOUR_TEST_MANUAL_DISPLACEMENT_M", 1000.0) / r.units
        r.camera_op.Set(Gf.Matrix4d(*matrix.ravel().tolist()))
        await updates(knob("OBS_TOUR_TEST_SETTLE_UPDATES", 3))
        if r.tour or r.transition or r.camera_owned or r.activity.operation(third["operation"])["event"] != "action.cancelled":
            raise RuntimeError("native camera mutation did not take ownership")
        rows.append({"kind": "native camera takeover", "operation": third["operation"]})
        full = r.dispatch("tour", source="validation", running=True)
        if full["status"] != "accepted":
            raise RuntimeError(full)
        previous = None
        last_change = time.perf_counter()
        last_progress = last_change
        chapter_rows = []
        while True:
            await app.next_update_async()
            operation = r.activity.operation(full["operation"])
            if operation["event"] in ("action.completed", "action.failed", "action.cancelled"):
                break
            tour = r.tour
            if tour is None:
                continue
            flight = r.flyover.state() if r.flyover else {}
            signature = (
                tour.index,
                tour.phase,
                len(r.terrain.loaded),
                len(r.terrain.descriptors),
                len(r.terrain.queue),
                flight.get("phase"),
                flight.get("fraction"),
                flight.get("uploaded_tiles"),
            )
            if signature != previous:
                last_change = time.perf_counter()
                previous = signature
            if tour.phase == "viewing" and (not chapter_rows or chapter_rows[-1]["chapter"] != tour.index):
                chapter_rows.append(
                    {
                        "chapter": tour.index,
                        "title": tour.state()["title"],
                        "focus": r.focus,
                        "frame": r.frame,
                        "preset": r.preset,
                        "eye_m": r.eye.tolist(),
                        "target_m": r.target.tolist(),
                        "render_fps": float(r.view.fps),
                        "terrain": r.terrain.state(),
                        "physical_state_unchanged": bool(np.array_equal(physical, r.snapshot["states"])),
                    }
                )
            if time.perf_counter() - last_progress >= knob("OBS_TOUR_TEST_PROGRESS_S", 5.0):
                last_progress = time.perf_counter()
                atomic_json(out / "progress.json", {"tour": tour.state(), "chapters": chapter_rows, "terrain": r.terrain.state()})
            if time.perf_counter() - last_change > knob("OBS_TOUR_TEST_PROGRESS_STALL_S", 120.0):
                raise RuntimeError(f"tour stalled: {tour.state()} terrain={r.terrain.state()}")
        if operation["event"] != "action.completed":
            raise RuntimeError(operation)
        if not np.array_equal(physical, r.snapshot["states"]):
            raise RuntimeError("camera-only chapters changed the paused physical snapshot")
        history_path = operation["result"]["path"]
        with open(history_path) as source:
            history = json.load(source)["history"]
        expected = set(r.terrain.factory.models)
        completed = completed_flyovers(history)
        if completed != expected:
            raise RuntimeError(f"tour did not complete every source-backed flyover: completed={completed} expected={expected}")
        if any(not row["physical_state_unchanged"] for row in chapter_rows):
            raise RuntimeError("an intermediate chapter changed the paused physical state")
        atomic_json(
            out / "result.json",
            {
                "status": "passed",
                "controls": rows,
                "chapters": chapter_rows,
                "tour": operation,
                "completed_flyovers": sorted(completed),
                "scope": "native contextual chapters, source-backed Earth/Moon flyovers and interruption; visual, launch-history and extended-sky acceptance remain separate",
            },
        )
        r.activity.emit("validation.tour.completed", path=str(out / "result.json"))
    except asyncio.CancelledError:
        atomic_json(
            out / "result.json", {"status": "cancelled", "controls": rows, "error": "validation task cancelled before acceptance", "runtime_state": r.state()}
        )
        raise
    except Exception as exc:
        r.cancel_tour(f"validation failed: {exc}")
        atomic_json(out / "result.json", {"status": "failed", "controls": rows, "error": str(exc)})
        raise


validation_task = Runtime.active_instance.track_task(checks(), "native_tour_validation")
