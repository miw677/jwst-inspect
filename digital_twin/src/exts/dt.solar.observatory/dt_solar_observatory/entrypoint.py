"""Own the connector registry and bind every request to this native stage session."""

import asyncio
import os
import sys
import time
import traceback
from pathlib import Path

import carb
import carb.eventdispatcher
import carb.settings
import omni.kit.app
import omni.usd

from .extension import MCPExtension


class ObservatoryExtension(MCPExtension):
    def on_startup(self, ext_id):
        self.runtime = None
        self.startup_failure = None
        self.root = Path(os.environ["OBS_ATTEMPT"])
        sys.path.insert(0, str(Path(os.environ["OBS_PACKAGE_ROOT"]) / "src"))
        sys.path.insert(0, str(self.root / "runtime_deps"))
        super().on_startup(ext_id)
        if not self._server.running:
            raise RuntimeError("observatory MCP endpoint failed to bind")
        from observatory.common import NativeLogAlerts

        self.native_alerts = NativeLogAlerts(lambda: carb.settings.get_settings().get("/log/file"), os.environ["OBS_SESSION_ID"])
        self._registry["observatory.alerts"] = self.alerts
        self._shutdown_task = None
        self._shutdown_ready = False
        self._shutdown_listener = carb.eventdispatcher.get_eventdispatcher().observe_event(
            event_name=omni.kit.app.GLOBAL_EVENT_POST_QUIT, on_event=self._on_quit, observer_name="observatory recorder shutdown", order=0
        )
        self.boot = asyncio.ensure_future(self.initialize())

    async def await_renderer_settings(self, keys):
        """Yield Kit updates until the renderer has registered every setting the runtime configures, refusing after a configurable wait."""
        from observatory.common import knob

        settings = carb.settings.get_settings()
        limit = float(knob("OBS_RENDERER_SETTINGS_WAIT_S", 600.0))
        report = float(knob("OBS_RENDERER_SETTINGS_REPORT_S", 10.0))
        app = omni.kit.app.get_app()
        start = last = time.monotonic()
        frames = 0
        while missing := [key for key in keys if settings.get(key) is None]:
            elapsed = time.monotonic() - start
            if elapsed > limit:
                raise RuntimeError(f"renderer registered no {missing} within OBS_RENDERER_SETTINGS_WAIT_S={limit} s over {frames} Kit updates")
            if time.monotonic() - last >= report:
                print(f"[observatory] waiting for renderer settings missing={missing} elapsed={elapsed:.1f}s updates={frames}", flush=True)
                last = time.monotonic()
            await app.next_update_async()
            frames += 1
        print(f"[observatory] renderer settings registered keys={len(keys)} after {time.monotonic() - start:.1f}s updates={frames}", flush=True)

    async def initialize(self):
        try:
            self.startup_failure = None
            from observatory.launching import startup_scene

            stage = startup_scene(self.root, os.environ)
            result = await omni.usd.get_context().open_stage_async(str(stage))
            if not result[0]:
                raise RuntimeError(f"cannot open observatory stage: {result}")
            from observatory.runtime import PHOTOMETRIC_SETTINGS, Runtime

            await self.await_renderer_settings(PHOTOMETRIC_SETTINGS)
            self.runtime = Runtime.__new__(Runtime)
            self.runtime.__init__(self.root)
            from observatory import director
            from observatory.common import action_parameters

            self._registry["observatory.state"] = lambda: {"status": "success", **self.runtime.state()}
            self._registry["jwst.get_demo_state"] = self._registry["observatory.state"]
            self._registry["observatory.action"] = lambda action, **params: self.runtime.dispatch(action, **params)
            self._registry["observatory.operation"] = lambda identifier: {"status": "success", "operation": self.runtime.activity.operation(identifier)}
            self._registry["observatory.capabilities"] = lambda: {
                "presentation": director.director_catalog(self.runtime),
                "status": "success",
                "session": self.runtime.session,
                "commands": sorted(self._registry),
                "actions": sorted(self.runtime.actions),
                "action_parameters": action_parameters(self.runtime.actions),
                "targets": self.runtime.ref.names,
                "frames": self.runtime.config["frames"],
                "presets": self.runtime.camera_presets(),
                "prerequisites": {
                    "ready": bool(self.runtime.first_frame),
                    "capture_active": bool(self.runtime.capture_hold),
                    "terrain_ready": self.runtime.terrain.ready,
                    "active_targets": [name for index, name in enumerate(self.runtime.ref.names) if self.runtime.snapshot["active"][index]],
                    "surface_targets": list(self.runtime.terrain.factory.models) if self.runtime.terrain.ready else [],
                },
            }
            self._registry["observatory.identity"] = lambda: {"status": "success", **self.runtime.identity()}
            self._registry["observatory.provider_status"] = lambda: {"status": "success", "session": self.runtime.session, **self.runtime.provider_status()}
            self._registry["observatory.physical_packet"] = lambda: {
                "status": "success",
                "session": self.runtime.session,
                "classification": "truth_label",
                "packet": self.runtime.physics.provider.export_packet(),
            }
            self._registry["observatory.physical_state"] = lambda body, frame="barycentric": {
                "status": "success",
                "session": self.runtime.session,
                **self.runtime.physics.provider.query(body, frame),
            }
            self._registry["observatory.sky"] = lambda: {"status": "success", "session": self.runtime.session, **self.runtime.sky.state()}
            self._registry["observatory.recorder"] = lambda: {"status": "success", "session": self.runtime.session, **self.runtime.recorder.state()}
            self._registry["observatory.terrain"] = lambda: {"status": "success", "session": self.runtime.session, **self.runtime.terrain.state()}
            self._registry["observatory.forces"] = lambda: {"status": "success", "session": self.runtime.session, **self.runtime.forces()}
            self._registry["observatory.trajectories"] = lambda: {"status": "success", "session": self.runtime.session, **self.runtime.inspect("trajectories")}
            self.bind_transport()
            requested_et = self.runtime.et
            while self.runtime.snapshot["et"] != requested_et or not self.runtime.terrain.ready:
                if self.runtime.sub is None:
                    raise RuntimeError("runtime halted before applying the startup epoch")
                if self.runtime.et != requested_et:
                    raise RuntimeError("startup epoch changed before readiness")
                if self.runtime.physics.future and self.runtime.physics.future.done():
                    self.runtime.physics.future.result()
                await omni.kit.app.get_app().next_update_async()
            from observatory.common import atomic_json, knob, sha256
            from observatory.startup_view import StartupView

            path = self.root / "logs" / self.runtime.session / "first_frame.png"
            path.parent.mkdir(parents=True, exist_ok=True)
            await self._capture_startup_frame(path.with_name("startup_frame.png"), requested_et)
            # the application opens on the configured composition, not on the build's default pose: the actions go through the same waited path as the Director's buttons, then the renderer settles before the first frame is captured
            startup = StartupView(self.runtime)
            startup_error = None
            try:
                pending = startup.dispatch_all()
                stall = knob("OBS_STARTUP_VIEW_STALL_S", 60.0)
                began = time.perf_counter()
                while not startup.pending_done(pending):
                    if self.runtime.sub is None:
                        raise RuntimeError("runtime halted while the startup view was arriving")
                    if time.perf_counter() - began > stall:
                        raise RuntimeError(f"startup view actions did not complete within {stall} s: {pending}")
                    await omni.kit.app.get_app().next_update_async()
                for _ in range(int(startup.view.get("settle_frames", 30))):
                    await omni.kit.app.get_app().next_update_async()
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                # a defective startup composition is a Console error the operator reads, not a dead application: the session opens on whatever pose it reached
                startup_error = f"{type(exc).__name__}: {exc}"
                carb.log_error(f"Observatory startup view failed; the session opens on the pose it reached: {traceback.format_exc()}")
            settings = carb.settings.get_settings()
            radiometry = self.runtime.configure_radiometry()
            await self._capture_startup_frame(path, requested_et)
            detected = {key: settings.get(key) for key in radiometry}
            if detected != radiometry:
                raise RuntimeError(f"photometric settings changed during readiness: expected={radiometry} detected={detected}")
            from observatory.render_receipt import render_state

            rendered = {"session": self.runtime.session, "first_frame_et": requested_et, "viewport_resolution": list(map(int, self.runtime.view.resolution)), **render_state(settings)}
            atomic_json(self.root / "logs" / self.runtime.session / "render_settings.json", rendered)
            self.runtime.activity.emit("render.settings", rendermode=rendered["rendermode"], antialiasing=rendered["antialiasing"], dlss_mode=rendered["dlss_mode"], dlss_frame_generation=rendered["dlss_frame_generation"], viewport_resolution=rendered["viewport_resolution"])
            self.runtime.readiness = "native viewport capture completed; acceptance pending"
            self.runtime.first_frame = {
                "first_frame": str(path),
                "first_frame_sha256": sha256(path),
                "first_frame_et": requested_et,
                "radiometry": radiometry,
                "commands": sorted(self._registry),
            }
            receipt = startup.receipt(self.root, self.runtime.session, {"path": str(path), "sha256": self.runtime.first_frame["first_frame_sha256"]})
            if startup_error:
                receipt["status"] = "failed"
                receipt["error"] = startup_error
                atomic_json(Path(receipt["path"]), {key: value for key, value in receipt.items() if key != "path"})
            self.runtime.startup_view = receipt
            self.runtime.activity.emit(
                "startup.view",
                receipt=receipt["path"],
                focus=receipt["camera"]["focus"],
                preset=receipt["camera"]["preset"],
                distance_m=receipt["camera"]["distance_m"],
                playing=receipt["transport"]["playing"],
                rate_s_per_s=receipt["transport"]["rate_s_per_s"],
                exposure_mode=receipt["exposure_mode"],
                enhanced_sky=receipt["enhanced_sky"],
            )
            identity = self.runtime.identity()
            atomic_json(self.root / "session.json", identity)
            self.runtime.activity.emit("native.ready", **identity)
        except Exception:
            self.startup_failure = traceback.format_exc()
            carb.log_error(self.startup_failure)
            from observatory.common import atomic_json

            atomic_json(self.root / "startup_error.json", {"traceback": self.startup_failure, "pid": os.getpid(), "session": os.environ["OBS_SESSION_ID"]})
            if self.runtime:
                try:
                    await asyncio.shield(self.runtime.close())
                except Exception:
                    cleanup_failure = traceback.format_exc()
                    carb.log_error(cleanup_failure)
                    atomic_json(self.root / "startup_cleanup_error.json", {"traceback": cleanup_failure, "session": os.environ["OBS_SESSION_ID"]})
                finally:
                    self.runtime = None

    async def _capture_startup_frame(self, path, requested_et):
        from isaacsim.core.rendering_manager import RenderingManager
        from omni.kit.viewport.utility import capture_viewport_to_file

        from observatory.common import knob

        # Official render-only initialization supplies Fabric time without advancing physics.
        await RenderingManager.render_async()
        capture = capture_viewport_to_file(self.runtime.view, str(path))
        result = await capture.wait_for_result()
        if "LdrColor" not in result:
            raise RuntimeError(f"first capture did not return RGB: {result}")
        progress = time.perf_counter()
        while not path.is_file() or not path.stat().st_size:
            if time.perf_counter() - progress > knob("OBS_CAPTURE_WRITE_STALL_S", 30.0):
                raise RuntimeError("first frame writer did not create the session capture")
            await RenderingManager.render_async()
        if self.runtime.sub is None:
            raise RuntimeError("runtime halted before first-frame readiness")
        if self.runtime.snapshot["et"] != requested_et:
            raise RuntimeError("physical epoch changed during startup capture")

    def alerts(self, cursor=None, limit=None, max_bytes=None):
        result = self.native_alerts.page(cursor=cursor, limit=limit, max_bytes=max_bytes)
        result["startup_state"] = {
            "initializing": bool(getattr(self, "boot", None) and not self.boot.done()),
            "failure": self.startup_failure,
            "runtime_created": self.runtime is not None,
        }
        return result

    def bind_transport(self):
        from observatory.transport import bind_commands

        bind_commands(self._registry, self.runtime)
        self.runtime.connector_extension = self
        self._transport_runtime = self.runtime

    def _execute_command(self, command):
        expected = os.environ["OBS_SESSION_ID"]
        actual = command.get("session")
        if actual != expected:
            return {"status": "error", "message": "stale or missing observatory session identity"}
        if command.get("type") == "observatory.alerts":
            try:
                return self.alerts(**command.get("params", {}))
            except (TypeError, ValueError) as exc:
                return {"status": "error", "session": expected, "message": f"{type(exc).__name__}: {exc}"}
        if command.get("type") == "observatory.bootstrap_status":
            return {
                "status": "success",
                "session": expected,
                "pid": os.getpid(),
                "initializing": not self.boot.done(),
                "failure": self.startup_failure,
                "runtime_created": self.runtime is not None,
            }
        if command.get("type") == "observatory.quit":
            # the deferrable quit the window's close button raises, so capture and writers drain before Kit exits; a scheduler signal cannot be deferred
            omni.kit.app.get_app().post_quit(0)
            return {"status": "accepted", "session": expected, "message": "quit requested; the observatory drains capture and writers before Kit exits"}
        if command.get("type") == "observatory.retry_initialize":
            if not self.boot.done():
                return {"status": "error", "message": "initialization is already running"}
            if self.runtime is not None:
                return {"status": "error", "message": "runtime already exists; preserve or close it before reinitializing"}
            self.boot = asyncio.ensure_future(self.initialize())
            return {"status": "accepted", "session": expected, "message": "retrying initialization after the reported failure"}
        if self.runtime and omni.usd.get_context().get_stage() != self.runtime.stage:
            return {"status": "error", "message": "stage changed; this observatory session is stale"}
        if self.runtime is None:
            return {
                "status": "error",
                "message": "observatory startup failed" if self.startup_failure else "observatory initialization is in progress",
                "traceback": self.startup_failure,
                "session": expected,
            }
        if getattr(self, "_transport_runtime", None) is not self.runtime:
            self.bind_transport()
        if command.get("type") == "observatory.action" and not self.boot.done():
            return {"status": "error", "message": "wait for the requested startup epoch and first rendered frame", "session": expected}
        return MCPExtension._execute_command(self, command)

    def _on_quit(self, event):
        if self._shutdown_ready:
            return
        app = omni.kit.app.get_app()
        if not app.try_cancel_shutdown("Waiting for observatory capture and writer cleanup"):
            carb.log_error("Kit refused shutdown deferral; asynchronous observatory cleanup is not verified")
            return
        if self._shutdown_task is None:
            self._shutdown_task = asyncio.ensure_future(self._drain_before_quit())

    async def _drain_before_quit(self):
        code = 0
        runtime = self.runtime
        try:
            if self.boot and not self.boot.done():
                self.boot.cancel()
            if self.boot:
                await asyncio.gather(self.boot, return_exceptions=True)
            runtime = self.runtime or runtime
            if runtime:
                await asyncio.shield(runtime.close())
        except asyncio.CancelledError:
            carb.log_error("Observatory shutdown drain was interrupted; cleanup is not verified")
            raise
        except Exception:
            code = 1
            carb.log_error(traceback.format_exc())
        # the session never saves the built stage; a pending-edit flag would otherwise raise Kit's save dialog and hold the quit open, a failed cleanup included
        context = omni.usd.get_context()
        if context and context.has_pending_edit():
            context.set_pending_edit(False)
            carb.log_info("Observatory shutdown cleared the stage pending-edit flag; the built stage is never saved from a session")
        self._shutdown_ready = True
        omni.kit.app.get_app().post_quit(code)

    def on_shutdown(self):
        self._shutdown_listener = None
        if getattr(self, "boot", None) and not self.boot.done():
            self.boot.cancel()
        if self.runtime:
            task = self.runtime.close()
            if not task.done():
                carb.log_error("Extension shutdown reached before observatory cleanup finished; awaited pre-quit drainage is required")
        super().on_shutdown()
