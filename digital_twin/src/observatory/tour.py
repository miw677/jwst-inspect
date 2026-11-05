"""Run contextual camera chapters through the same observable action dispatcher."""

import asyncio
import time
import uuid

from .calibration_state import DarkSkyChapter
from .common import atomic_json, knob


def chapters(runtime, renderer):
    result = []

    def chapter(body, preset, title, frame="heliocentric", dark=False):
        actions = (
            [("frame", {"frame": frame}), ("focus", {"target": body, "preset": preset})]
            if dark
            else [
                ("frame", {"frame": frame}),
                ("sky", {"enhanced": False}),
                ("renderer", {"mode": renderer}),
                ("exposure", {"mode": "daylight"}),
                ("focus", {"target": body, "preset": preset}),
            ]
        )
        result.append({"body": body, "preset": preset, "title": title, "terrain": preset == "surface", "dark_sky": dark, "actions": actions})

    chapter("Sun", "solar_system", "Solar system overview")
    for i, body in enumerate(runtime.ref.names):
        if not runtime.snapshot["active"][i]:
            continue
        chapter(body, "orbit_oblique", f"{body}: orbit around the Sun")
        if body in runtime.ref.crafts:
            from .telescope_views import PRESETS

            for preset in PRESETS:
                chapter(body, preset, f"{body}: {preset.replace('_', ' ')} at physical dimensions")
        else:
            chapter(body, "body", f"{body}: physical dimensions")
            chapter(body, "limb", f"{body}: limb and surrounding references")
        if body in ("Earth", "Moon"):
            chapter(body, "north_pole", f"{body}: polar view")
            chapter(body, "terminator", f"{body}: day and night")
            chapter(body, "surface", f"{body}: measured surface at the retained source resolution")
            result[-1]["actions"].append(("flyover", {"target": body}))
            chapter(body, "sky", f"{body}: geometric dark sky", dark=True)
        if body in runtime.ref.crafts:
            chapter(body, "orbit_oblique", f"{body}: Earth and transfer context", frame="earth")
            if any(record["body"] == body for record in runtime.design_paths.records):
                chapter(body, "orbit_oblique", f"{body}: source-dated L2 design reference, separate from the transfer", frame="sun_earth_rotating")
                result[-1]["actions"].insert(0, ("design_paths", {"visible": True}))
            chapter(body, "sky", f"{body}: registered boresight sky visualization", dark=True)
        chapter(body, "orbit_top", f"{body}: return to solar context")
    chapter("Sun", "solar_system", "Return to the solar system")
    return result


class GuidedTour:
    def __init__(self, runtime, renderer, start_index=0):
        self.runtime = runtime
        self.chapters = chapters(runtime, renderer)
        self.index = int(start_index)
        if not 0 <= self.index < len(self.chapters):
            raise ValueError("tour chapter is outside the available sequence")
        self.future = asyncio.get_event_loop().create_future()
        self.action_index = 0
        self.pending = None
        self.arrived = None
        self.last_progress = 0.0
        self.started = time.perf_counter()
        self.history = []
        self.id = uuid.uuid4().hex
        self.directory = runtime.root / "outputs/tours" / runtime.session / self.id
        self.phase = "actions"
        self.dark = None
        self.seen_operations = set(getattr(runtime.activity, "operations", {}))
        atomic_json(
            self.directory / "chapters.json",
            {
                "chapters": self.chapters,
                "start_index": self.index,
                "epoch_policy": "camera chapters preserve physical epoch; live dynamics continues if already playing",
                "exposure": "physical; calibrated path-tracer settings for dark-sky stops",
                "unavailable": [name for i, name in enumerate(runtime.ref.names) if not runtime.snapshot["active"][i]],
                "limitations": "Launch history and extended survey imagery require their separate validated chapters.",
            },
        )

    def state(self):
        return {
            "id": self.id,
            "chapter": self.index,
            "chapters": len(self.chapters),
            "title": self.chapters[self.index]["title"] if self.index < len(self.chapters) else "Complete",
            "phase": self.phase,
            "elapsed_s": time.perf_counter() - self.started,
            "dark_sky": self.dark.state() if self.dark else None,
        }

    def restore_dark(self):
        if self.dark is None:
            return
        dark = self.dark
        self.dark = None
        try:
            result = dark.restore()
        finally:
            self.history.append(
                {"chapter": self.index, "dark_sky_restoration": getattr(dark, "restoration", {"error": "restoration did not return a receipt"})}
            )
        self.runtime.activity.emit("tour.dark_sky.restored", chapter=self.index, **result)

    def cancel(self, reason):
        if self.future.done():
            return
        self.phase = "cancelled"
        error = None
        try:
            self.restore_dark()
        except BaseException as exc:
            error = exc
        finally:
            self.future.cancel()
        atomic_json(
            self.directory / "result.json",
            {
                "status": "cancelled" if error is None else "restoration failed",
                "reason": reason,
                "restoration_error": str(error) if error else None,
                "state": self.state(),
                "history": self.history,
            },
        )
        self.runtime.activity.emit("tour.cancelled", reason=reason, restoration_error=str(error) if error else None, **self.state())
        if error:
            raise error

    def update(self, now):
        r = self.runtime
        if self.future.done():
            return
        try:
            current = self.chapters[self.index]
            operations = getattr(r.activity, "operations", {})
            manual = [
                row
                for key, row in operations.items()
                if key not in self.seen_operations and row.get("source") != "tour" and row.get("action") in ("renderer", "exposure", "sky")
            ]
            self.seen_operations.update(operations)
            if manual:
                self.cancel(f"operator changed {manual[-1]['action']}")
                r.tour = None
                return
            if current["dark_sky"] and self.dark is None:
                import carb

                self.dark = DarkSkyChapter(r, carb.settings.get_settings())
                self.dark.apply()
                self.history.append({"chapter": self.index, "dark_sky_start": self.dark.state(), "before": self.dark.before})
                r.activity.emit("tour.dark_sky.started", **self.dark.state())
            if self.dark:
                self.dark.verify()
            if now - self.last_progress >= knob("OBS_TOUR_PROGRESS_S", 2.0):
                self.last_progress = now
                r.activity.progress(self.future, **self.state())
                atomic_json(self.directory / "progress.json", self.state())
            if self.pending:
                operation = r.activity.operation(self.pending)
                if operation["event"] in ("action.failed", "action.cancelled"):
                    raise RuntimeError(f"tour action did not complete: {operation}")
                if operation["event"] != "action.completed":
                    return
                self.history.append({"chapter": self.index, "operation": self.pending, "result": operation})
                self.pending = None
                self.action_index += 1
            if self.action_index < len(current["actions"]):
                action, params = current["actions"][self.action_index]
                result = r.dispatch(action, source="tour", **params)
                if result["status"] == "error":
                    raise RuntimeError(result)
                if result["status"] == "accepted":
                    self.pending = result["operation"]
                else:
                    self.history.append({"chapter": self.index, "result": result})
                    self.action_index += 1
                return
            if self.arrived is None:
                self.arrived = now
                self.phase = "waiting for sky accumulation" if self.dark else "waiting for terrain" if current["terrain"] else "viewing"
                if self.dark:
                    self.dark.arrived()
                r.activity.emit("tour.chapter.arrived", **self.state())
            if self.dark:
                if not self.dark.update():
                    self.phase = "waiting for sky accumulation"
                    self.arrived = now
                    return
                if self.phase == "waiting for sky accumulation":
                    self.phase = "viewing"
                    self.arrived = now
                    self.history.append({"chapter": self.index, "dark_sky_ready": self.dark.state()})
                    r.activity.emit("tour.dark_sky.ready", **self.dark.state())
            if self.phase == "waiting for terrain":
                if r.terrain.failure:
                    raise RuntimeError(r.terrain.failure)
                plan = r.terrain.plan
                if not plan or plan["selection_started"] < self.arrived or not plan["desired"].issubset(r.terrain.visible):
                    return
                self.phase = "viewing"
                self.arrived = now
            if now - self.arrived < knob("OBS_TOUR_STOP_S", 8.0):
                return
            self.restore_dark()
            self.index += 1
            self.action_index = 0
            self.arrived = None
            self.phase = "actions"
            if self.index == len(self.chapters):
                self.phase = "complete"
                result = {"status": "completed", "state": self.state(), "history": self.history}
                atomic_json(self.directory / "result.json", result)
                self.future.set_result({"path": str(self.directory / "result.json"), "chapters": len(self.chapters)})
                r.tour = None
        except Exception as exc:
            cleanup = None
            try:
                self.restore_dark()
            except BaseException as error:
                cleanup = str(error)
            self.phase = "failed"
            self.future.set_exception(exc)
            r.tour = None
            atomic_json(
                self.directory / "result.json",
                {"status": "failed", "error": str(exc), "restoration_error": cleanup, "state": self.state(), "history": self.history},
            )
