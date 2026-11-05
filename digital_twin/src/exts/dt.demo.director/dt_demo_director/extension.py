"""Kit extension entry: owns the director, the HUD, the update subscription, and the jwst.director.* command handlers on the seat's control port."""
from __future__ import annotations

import gc
import json
import os

import carb
import omni.ext
import omni.kit.app
import omni.usd

from . import director as director_module
from . import hud as hud_module


def knob(name: str, default: str) -> str:
    return os.environ.get(name, default)


# the live director, for the seat tools' open_stage handler to reclassify a stage it just opened
ACTIVE = None


def _find_mcp_extension():
    for obj in gc.get_objects():
        if type(obj).__name__ == "MCPExtension" and hasattr(obj, "_registry"):
            return obj
    return None


class DemoDirectorExtension(omni.ext.IExt):
    """Start the director, draw the HUD, register the handlers, and reconfigure on every stage open."""

    def on_startup(self, ext_id: str) -> None:
        global ACTIVE
        self.director = director_module.Director()
        ACTIVE = self.director
        self.hud = hud_module.DemoHud(self.director, refresh_s=float(knob("DT_DEMO_HUD_REFRESH_S", "0.25")))
        self._registered = False
        self._tries = 0
        app = omni.kit.app.get_app()
        self._update_sub = app.get_update_event_stream().create_subscription_to_pop(self._on_update, name="dt_demo_director_update")
        self._stage_sub = omni.usd.get_context().get_stage_event_stream().create_subscription_to_pop(self._on_stage_event, name="dt_demo_director_stage")
        try:
            self.director.configure()
        except Exception as exc:
            self.director.last_error = f"{type(exc).__name__}: {exc}"
            carb.log_warn(f"[dt.demo.director] initial configure deferred: {exc}")
        carb.log_warn(f"[dt.demo.director] startup ext={ext_id} data_dir={self.director.data_dir}")

    def _on_stage_event(self, event) -> None:
        if event.type == int(omni.usd.StageEventType.CLOSING):
            # a per-frame bank toggle on a stage RTX is tearing down segfaults the renderer; stop touching it first
            self.director.detach("stage closing")
        if event.type == int(omni.usd.StageEventType.OPENED):
            try:
                self.director.configure()
            except Exception as exc:
                self.director.last_error = f"{type(exc).__name__}: {exc}"
                carb.log_error(f"[dt.demo.director] configure failed after stage open: {exc}")

    def _on_update(self, event) -> None:
        dt = float(event.payload.get("dt", 0.0)) if hasattr(event, "payload") else 0.0
        try:
            self.director.tick(dt)
            self.hud.refresh()
        except Exception as exc:
            self.director.last_error = f"{type(exc).__name__}: {exc}"
        if not self._registered:
            self._tries += 1
            self._register_handlers()

    # ------------------------------------------------------------------ handlers
    def _handlers(self) -> dict:
        d = self.director

        def h_state(params):
            return {**d.state(), "rehearsal": getattr(d, "rehearsal", None), "capture": getattr(d, "capture", None), "recording": {k: v for k, v in (getattr(d, "recording", None) or {}).items() if k != "plan"} or None, "requested": bool(params) or True}

        def h_configure(params):
            if params.get("data_dir"):
                d.data_dir = director_module.Path(str(params["data_dir"]))
                d.settings.set("/jwst/demo/dataDir", str(d.data_dir))
            return d.configure()

        def h_set_preset(params):
            duration = params.get("duration_s")
            return d.set_preset(str(params.get("preset") or ""), None if duration is None else float(duration))

        def h_transport(params):
            return d.transport(str(params.get("action") or "pause"), rate_key=params.get("rate_key"))

        def h_seek(params):
            return d.seek(jd=params.get("jd"), epoch_tdb=params.get("epoch_tdb"), code=params.get("code"), bookmark=params.get("bookmark"))

        def h_focus(params):
            return d.focus_craft(str(params.get("craft") or ""))

        def h_snapshot(params):
            snapshot = d.telemetry_snapshot()
            if params.get("craft"):
                snapshot["crafts"] = {k: v for k, v in snapshot["crafts"].items() if k == params["craft"]}
            return snapshot

        def h_hold(params):
            if d.truescale is None:
                raise ValueError("camera hold applies to true-scale scenes only")
            d.truescale.hold = bool(params.get("hold", True))
            d.truescale.begin_follow()
            return {"hold": d.truescale.hold, **d.state()}

        def h_viewport(params):
            return d.set_viewport_options(grid=params.get("grid"), gizmos=params.get("gizmos"), bank_resync=params.get("bank_resync"))

        def h_exposure(params):
            if not params or params.get("read"):
                return d.read_exposure()
            return d.set_exposure(params.get("preset"), op=params.get("op"), film_iso=params.get("film_iso"), f_number=params.get("f_number"), exposure_time_s=params.get("exposure_time_s"))

        def h_rehearse(params):
            from . import rehearse
            return rehearse.start(d, str(params.get("script") or ""), params)

        def h_record(params):
            from . import record
            return record.start(d, params)

        def h_capture(params):
            from . import capture
            return capture.start(d, params)

        def h_pilot(params):
            from . import pilot
            return pilot.command(d, params)

        def h_dynamics(params):
            return d.dynamics_command(params or {})

        def h_inspect(params):
            return d.inspect_command(params or {})

        def h_renderer(params):
            if not params or params.get("read"):
                return d.read_renderer()
            return d.set_renderer(str(params.get("name") or ""), spp=params.get("spp"), total_spp=params.get("total_spp"), dlss_mode=params.get("dlss_mode"))

        return {
            "jwst.director.state": h_state,
            "jwst.director.configure": h_configure,
            "jwst.director.set_preset": h_set_preset,
            "jwst.director.hold": h_hold,
            "jwst.director.record": h_record,
            "jwst.director.transport": h_transport,
            "jwst.director.seek": h_seek,
            "jwst.director.focus_craft": h_focus,
            "jwst.director.telemetry_snapshot": h_snapshot,
            "jwst.director.viewport": h_viewport,
            "jwst.director.exposure": h_exposure,
            "jwst.director.rehearse": h_rehearse,
            "jwst.director.capture": h_capture,
            "jwst.director.pilot": h_pilot,
            "jwst.director.dynamics": h_dynamics,
            "jwst.director.inspect": h_inspect,
            "jwst.director.renderer": h_renderer,
        }

    def _register_handlers(self) -> None:
        mcp = _find_mcp_extension()
        if mcp is None and gc.get_freeze_count():
            # a frozen heap hides the extension from gc.get_objects; thaw once so a reload can find it again
            gc.unfreeze()
            mcp = _find_mcp_extension()
        if mcp is None:
            if self._tries % 600 == 0:
                carb.log_warn("[dt.demo.director] waiting for isaac.sim.mcp_extension to register director commands")
            return
        for name, fn in self._handlers().items():
            def _wrap(_f):
                def _h(**params):
                    try:
                        payload = _f(params)
                        if not isinstance(payload, dict):
                            payload = {"result": payload}
                        payload["status"] = "success"
                        return payload
                    except Exception as exc:
                        self.director.last_error = f"{type(exc).__name__}: {exc}"
                        return {"status": "error", "message": f"{type(exc).__name__}: {exc}"}
                return _h
            mcp._registry[name] = _wrap(fn)
        self._registered = True
        carb.log_warn(f"[dt.demo.director] registered {len(self._handlers())} director commands")
        if knob("DT_DEMO_GC_FREEZE", "1") == "1":
            # everything Kit allocated so far is moved out of the collector's reach: a generation-2 sweep of the
            # whole process took 490 ms and landed as a hitch in the middle of a camera flight (measured
            # 2026-09-17); frozen objects are never swept, new ones still are. This runs after the handler
            # registration because that discovery walks gc.get_objects, which does not list frozen objects.
            gc.collect()
            gc.freeze()
            carb.log_warn(f"[dt.demo.director] gc.freeze: {gc.get_freeze_count()} objects out of the collector's reach")
        print(f"[dt.demo.director] ready: {sorted(self._handlers())}", flush=True)
        print(json.dumps({"milestone": "DIRECTOR_READY", "ok": True}), flush=True)

    def on_shutdown(self) -> None:
        global ACTIVE
        ACTIVE = None
        self._update_sub = None
        self._stage_sub = None
        try:
            self.director.detach("extension shutdown")
        except Exception:  # noqa: BLE001 - shutdown must finish
            pass
        if getattr(self, "hud", None):
            self.hud.destroy()
        mcp = _find_mcp_extension()
        if mcp is not None:
            for name in list(getattr(mcp, "_registry", {})):
                if name.startswith("jwst.director."):
                    mcp._registry.pop(name, None)
