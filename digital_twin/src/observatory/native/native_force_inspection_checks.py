"""Exercise the native force-inspection button and preserve its synchronized solver evidence."""

import time
import uuid

import numpy as np
import omni.kit.app

from observatory.common import atomic_json, knob
from observatory.native_ui_validation import NativeDirector
from observatory.runtime import Runtime


async def checks():
    r = Runtime.active_instance
    app = omni.kit.app.get_app()
    out = r.root / "outputs/validation/native_force_inspection" / r.session / uuid.uuid4().hex
    if r.playing or r.transition or r.tour or r.flyover or (r.physics.future and not r.physics.future.done()):
        raise RuntimeError("force inspection validation requires a settled paused scene")
    physical = r.snapshot["states"].copy()
    epoch = r.snapshot["et"]
    branch = r.physics.branch
    navigator = NativeDirector(r)
    try:
        await navigator.prepare()
        result = await navigator.click(navigator.select("forces", "inspect"))
        for _ in range(knob("OBS_FORCE_UI_SETTLE_UPDATES", 3)):
            await app.next_update_async()
        operation = result["operation"]
        budget = operation["result"]
        if budget != r.snapshot["force_budget"] or budget["et"] != epoch or budget["branch"] != branch:
            raise RuntimeError("force inspection returned a different physical snapshot")
        for name, body in budget["bodies"].items():
            total = np.sum([term["acceleration_m_s2"] for term in body["components"].values()], axis=0)
            np.testing.assert_allclose(
                total, body["total_acceleration_m_s2"], rtol=knob("OBS_FORCE_BUDGET_RTOL", 1e-12), atol=knob("OBS_FORCE_BUDGET_ATOL_M_S2", 1e-14)
            )
        np.testing.assert_array_equal(r.snapshot["states"], physical)
        if r.physics.process.pid == r.identity()["pid"]:
            raise RuntimeError("force inspection is not using an external orbital worker")
        panel = r.force_panel
        if not panel.window.visible or panel.budget is not r.snapshot["force_budget"]:
            raise RuntimeError("visible force panel is not synchronized with the authoritative snapshot")
        epochs = []
        for action, params in [("step", {"seconds": knob("OBS_FORCE_UI_ADVANCE_S", 3600.0)}), ("seek", {"utc": r.ref.clock(epoch)["utc"]})]:
            response = r.dispatch(action, source="validation", **params)
            if response["status"] != "accepted":
                raise RuntimeError(response)
            previous = None
            changed = time.perf_counter()
            while True:
                await app.next_update_async()
                current = r.activity.operation(response["operation"])
                if current["event"] in ("action.completed", "action.failed", "action.cancelled"):
                    break
                stat = (r.physics.directory / "worker.log").stat()
                signature = (r.snapshot["et"], stat.st_size, stat.st_mtime_ns)
                if signature != previous:
                    previous = signature
                    changed = time.perf_counter()
                if time.perf_counter() - changed > knob("OBS_FORCE_UI_SOLVER_STALL_S", 120.0):
                    raise RuntimeError("force panel epoch test stalled while waiting for the owning solver")
            if current["event"] != "action.completed":
                raise RuntimeError(current)
            if panel.budget is not r.snapshot["force_budget"] or panel.budget["epoch"]["utc"] not in panel.header.text:
                raise RuntimeError("force panel retained a stale epoch after propagation")
            epochs.append({"action": action, "epoch": panel.budget["epoch"], "branch": panel.budget["branch"], "header": panel.header.text})
        if epochs[0]["epoch"] == epochs[1]["epoch"]:
            raise RuntimeError("force panel did not observe a changed simulation epoch")
        np.testing.assert_array_equal(r.snapshot["states"], physical)
        await navigator.restore()
        atomic_json(
            out / "result.json",
            {
                "status": "passed",
                "identity": r.identity(),
                "operation": operation,
                "input": result,
                "window_restored": navigator.window_state(),
                "budget": budget,
                "physical_state_unchanged_by_inspection": True,
                "initial_state_restored_after_epoch_test": True,
                "panel_epochs": epochs,
                "scope": "native pointer, dispatcher completion, live snapshot-synchronized force panel and external solver identity; PhysX contact statistics and mission truth are separate",
            },
        )
        r.activity.emit("validation.force_inspection.completed", path=str(out / "result.json"))
    except Exception as exc:
        atomic_json(out / "result.json", {"status": "failed", "error": str(exc)})
        raise
    finally:
        await navigator.restore()


validation_task = Runtime.active_instance.track_task(checks(), "native_force_inspection_validation")
