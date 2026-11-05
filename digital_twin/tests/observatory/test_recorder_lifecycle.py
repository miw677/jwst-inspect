"""Exercise owned async capture cleanup and native feedback without a renderer."""

import ast
import asyncio
import copy
import json
import os
import sys
import tempfile
import time
import unittest
import uuid
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock, patch

import numpy as np

STUDY = Path(__file__).resolve().parents[2]
from observatory.capture_contract import validate_payload_labels
from observatory.common import Activity, PendingAction, atomic_json, knob, utc
from observatory.label_geometry import validate_payload_label_geometry
from observatory.launching import capture_render_settings, require_capture_render_policy


def load_class(path, name, namespace, methods=None):
    tree = ast.parse(path.read_text())
    node = next(item for item in tree.body if isinstance(item, ast.ClassDef) and item.name == name)
    if methods is not None:
        node.body = [item for item in node.body if isinstance(item, (ast.FunctionDef, ast.AsyncFunctionDef)) and item.name in methods]
    exec(compile(ast.Module(body=[node], type_ignores=[]), str(path), "exec"), namespace)
    return namespace[name]


class RecorderLifecycleTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.environment = patch.dict(os.environ, {"OBS_CAPTURE_PROGRESS_S": ".005"})
        self.environment.start()
        self.addCleanup(self.environment.stop)
        self.settings_values = capture_render_settings()
        self.settings = SimpleNamespace(get=self.settings_values.get, set=Mock(), set_bool=Mock())
        self.carb = SimpleNamespace(log_info=Mock(), log_warn=Mock(), log_error=Mock(), settings=SimpleNamespace(get_settings=lambda: self.settings))
        modules = patch.dict(sys.modules, {"carb": self.carb})
        modules.start()
        self.addCleanup(modules.stop)
        self.activity = Activity(self.temporary.name)
        self.rows = []
        emit = self.activity.emit

        def record(event, **values):
            row = emit(event, **values)
            self.rows.append(row)
            return row

        self.activity.emit = record
        self.timeline = SimpleNamespace(begin_recorder=Mock(), end_recorder=Mock(), drain=Mock(), close=Mock())
        self.orchestrator = SimpleNamespace(get_status=lambda: "rendering", Status=SimpleNamespace(STOPPED="stopped"), stop_async=None, step_async=None)
        self.namespace = {
            "asyncio": asyncio,
            "copy": copy,
            "time": time,
            "uuid": uuid,
            "np": np,
            "carb": self.carb,
            "rep": SimpleNamespace(orchestrator=self.orchestrator),
            "omni": SimpleNamespace(timeline=SimpleNamespace(get_timeline_interface=lambda: self.timeline)),
            "PendingAction": PendingAction,
            "atomic_json": atomic_json,
            "knob": knob,
            "utc": utc,
            # the sensor pixel scale the origin rebase carries; the fixture cameras have no optics
            "sensor_pixels_per_radian": lambda sample: 1000.0,
            "configuration": lambda runtime: {},
            "require_capture_render_policy": require_capture_render_policy,
            "validate_payload_labels": validate_payload_labels,
            "validate_payload_label_geometry": validate_payload_label_geometry,
        }
        recorder_type = load_class(STUDY / "src/observatory/recorder.py", "ScientificRecorder", self.namespace)
        self.runtime = SimpleNamespace(
            root=Path(self.temporary.name),
            session="fixture",
            view=SimpleNamespace(frame_info={"frame_number": 0, "progression": 0}),
            activity=self.activity,
            capture_hold=None,
            sub=object(),
            transition=None,
            tour=None,
            flyover=None,
            physics=SimpleNamespace(future=None),
            calendar_task=None,
            camera_op=SimpleNamespace(Get=lambda: np.eye(4)),
            overlay=None,
            materialize_authoritative_display=Mock(),
        )
        self.runtime.timeline = self.timeline
        self.runtime.acquire_transport_hold = Mock(return_value="capture-token")
        self.runtime.release_transport_hold = Mock()
        self.recorder = recorder_type.__new__(recorder_type)
        self.recorder.runtime = self.runtime
        self.recorder.writer = None
        self.recorder.attached = False
        self.recorder.busy = False
        self.recorder.output_pool = None
        self.recorder.output_workers = 1
        self.recorder.semantic_refresh = {"status": "fixture already refreshed; native schema lifecycle tested separately"}

    async def until(self, predicate):
        started = time.perf_counter()
        while not predicate():
            if time.perf_counter() - started > knob("OBS_RECORDER_TEST_STALL_S", 5.0):
                self.fail("asynchronous fixture stopped progressing")
            await asyncio.sleep(0)

    def owned(self, coroutine):
        task = asyncio.create_task(coroutine)
        task.observatory_operation = "fixture-operation"
        return task

    async def test_unbound_child_progress_is_retained_without_replacing_last_action(self):
        self.activity.emit("action.completed", operation="operator-action", action="focus")

        async def step(**values):
            await asyncio.sleep(0)
            return "captured"

        self.orchestrator.step_async = step
        self.assertEqual(await self.recorder.render_step("diagnostic rendering"), "captured")
        rows = [row for row in self.rows if row["event"] == "capture.progress"]
        self.assertTrue(rows)
        self.assertTrue(all("operation" not in row for row in rows))
        self.assertEqual(self.activity.last_action["operation"], "operator-action")
        self.assertEqual(rows[-1]["phase"], "diagnostic rendering")
        self.assertIn("replicator_status", rows[-1])
        self.assertEqual(self.carb.log_info.call_count, len(self.rows))

    async def test_unsafe_policy_rejects_start_before_scheduling_or_hold(self):
        self.runtime.track_task = Mock()
        for key in capture_render_settings():
            for value in (True, None, 0, "false"):
                with self.subTest(key=key, value=value), patch.dict(self.settings_values, {key: value}), self.assertRaisesRegex(RuntimeError, "synchronous"):
                    self.recorder.start()
        self.runtime.track_task.assert_not_called()
        self.runtime.acquire_transport_hold.assert_not_called()
        self.assertFalse(self.recorder.busy)
        self.assertIsNone(self.runtime.capture_hold)
        self.settings.set.assert_not_called()
        self.settings.set_bool.assert_not_called()

    async def test_direct_capture_policy_failure_retains_failure_without_native_cleanup(self):
        self.settings_values["/app/asyncRendering"] = True
        writer = SimpleNamespace(pending=True, detach=Mock())
        self.recorder.writer = writer
        self.recorder.attached = True
        self.recorder.release = AsyncMock()
        self.recorder.restore_camera = Mock()
        with self.assertRaisesRegex(RuntimeError, "synchronous"):
            await self.recorder.capture()
        self.runtime.acquire_transport_hold.assert_not_called()
        self.recorder.release.assert_not_awaited()
        self.recorder.restore_camera.assert_not_called()
        self.assertTrue(writer.pending)
        self.assertTrue(self.recorder.attached)
        failed = json.loads(next((self.runtime.root / "outputs/scientific/fixture").glob("*.failed.json")).read_text())
        self.assertEqual(failed["status"], "failed")
        self.assertIn("/app/asyncRendering", failed["message"])
        self.settings.set.assert_not_called()
        self.settings.set_bool.assert_not_called()

    async def test_policy_drift_rejects_step_and_release_before_vendor_calls(self):
        self.settings_values["/exts/isaacsim.core.throttling/enable_async"] = True
        self.orchestrator.step_async = Mock()
        self.orchestrator.stop_async = Mock()
        self.recorder.writer = SimpleNamespace(detach=Mock())
        self.recorder.attached = True
        with self.assertRaisesRegex(RuntimeError, "synchronous"):
            await self.recorder.render_step("rendering")
        with self.assertRaisesRegex(RuntimeError, "synchronous"):
            await self.recorder.release()
        self.timeline.begin_recorder.assert_not_called()
        self.orchestrator.step_async.assert_not_called()
        self.orchestrator.stop_async.assert_not_called()
        self.recorder.writer.detach.assert_not_called()
        self.assertTrue(self.recorder.attached)

    async def test_policy_drift_during_stop_refuses_detach_and_preserves_owner_cleanup(self):
        async def stop():
            self.settings_values["/app/asyncRendering"] = True

        self.orchestrator.stop_async = stop
        self.recorder.writer = SimpleNamespace(detach=Mock())
        self.recorder.attached = True
        with self.assertRaisesRegex(RuntimeError, "synchronous"):
            await self.recorder.release()
        self.recorder.writer.detach.assert_not_called()
        self.assertTrue(self.recorder.attached)
        self.timeline.end_recorder.assert_called_once()
        self.recorder.pool = SimpleNamespace(shutdown=Mock())
        with self.assertRaisesRegex(RuntimeError, "synchronous"):
            self.recorder.close()
        self.recorder.writer.detach.assert_not_called()
        self.recorder.pool.shutdown.assert_not_called()

    async def test_setup_logs_precise_boundary_before_initialization_failure(self):
        self.namespace.update(camera_sample=lambda *args: {}, serializable=lambda value: value)
        self.runtime.view.get_render_product_path = lambda: "/fixture/product"
        self.orchestrator.get_status = lambda: "stopped"
        phases = []

        def writer():
            self.assertEqual((self.rows[-1]["phase"], self.rows[-1]["boundary"]), ("preparing persistent writer", "before"))

            def attach(*args, **kwargs):
                self.assertEqual((self.rows[-1]["phase"], self.rows[-1]["boundary"]), ("attaching synchronized annotators", "before"))
                phases.append("attached")

            return SimpleNamespace(attach=attach, pending=False)

        async def initialize(phase):
            self.assertEqual((self.rows[-1]["phase"], self.rows[-1]["boundary"]), ("initializing synchronized annotators", "before"))
            phases.append("initializing")
            raise RuntimeError("fixture initialization failure")

        self.namespace["SnapshotWriter"] = writer
        self.recorder.render_step = initialize
        self.recorder.release = AsyncMock()
        self.recorder.restore_camera = Mock()
        with self.assertRaisesRegex(RuntimeError, "fixture initialization failure"):
            await self.recorder.capture()
        self.assertEqual(phases, ["attached", "initializing"])
        expected = [
            "acquiring transport hold",
            "reading capture configuration and camera",
            "verifying source geometry",
            "preparing persistent writer",
            "attaching synchronized annotators",
        ]
        self.assertEqual(
            [(row["phase"], row["boundary"]) for row in self.rows if row.get("boundary")],
            [(phase, boundary) for phase in expected for boundary in ("before", "after")] + [("initializing synchronized annotators", "before")],
        )
        self.runtime.release_transport_hold.assert_called_once_with("capture-token")
        self.recorder.release.assert_awaited_once()

    async def test_an_idle_writer_built_before_an_encounter_start_or_reseed_is_replaced(self):
        self.namespace.update(camera_sample=lambda *args: {}, serializable=lambda value: value)
        self.runtime.view.get_render_product_path = lambda: "/fixture/product"
        self.orchestrator.get_status = lambda: "stopped"
        built = []

        def writer():
            built.append("writer")
            return SimpleNamespace(attach=lambda *args, **kwargs: None, pending=False)

        async def initialize(phase):
            raise RuntimeError("fixture stops after the writer is prepared")

        self.namespace["SnapshotWriter"] = writer
        self.recorder.render_step = initialize
        self.recorder.release = AsyncMock()
        self.recorder.restore_camera = Mock()
        stale = SimpleNamespace(attach=lambda *args, **kwargs: None, pending=False)
        for generation, expected in ((3, ["writer"]), (3, ["writer"]), (4, ["writer", "writer"])):
            if not built:
                self.recorder.writer, self.recorder.product, self.recorder.writer_generation = stale, "/fixture/product", 2
            self.recorder.attached = False
            self.runtime.scene_generation = generation
            with self.assertRaisesRegex(RuntimeError, "fixture stops"):
                await self.recorder.capture()
            self.assertEqual(built, expected)
            self.assertEqual(self.recorder.writer_generation, generation)
        discarded = [row for row in self.rows if row["event"] == "capture.writer_discarded"]
        self.assertEqual([(row["built_generation"], row["generation"]) for row in discarded], [(2, 3), (3, 4)])

    async def test_cleanup_boundary_reporting_failure_preserves_detach_error(self):
        self.orchestrator.stop_async = AsyncMock()
        self.recorder.writer = SimpleNamespace(detach=Mock(side_effect=RuntimeError("original detach failure")))
        self.recorder.attached = True
        emit = self.activity.emit

        def fail_boundary(event, **values):
            if values.get("boundary"):
                raise OSError("boundary log unavailable")
            return emit(event, **values)

        self.activity.emit = fail_boundary
        self.carb.log_error.side_effect = OSError("console unavailable")
        with self.assertRaisesRegex(RuntimeError, "original detach failure"):
            await self.recorder.release()
        self.assertIn("boundary log unavailable", self.recorder.last_progress["reporting_error"])
        self.timeline.end_recorder.assert_called_once()

    async def test_changed_vehicle_geometry_rejects_capture_before_writer_attachment(self):
        self.runtime.acquire_transport_hold = Mock(return_value="geometry-hold")
        self.runtime.release_transport_hold = Mock()
        self.runtime.encounter = SimpleNamespace(verify_geometry=Mock(side_effect=ValueError("VERITAS geometry differs")))
        self.namespace.update(camera_sample=lambda *args: {}, serializable=lambda value: value)
        self.recorder.release = AsyncMock()
        self.recorder.restore_camera = Mock()
        with self.assertRaisesRegex(ValueError, "VERITAS geometry differs"):
            await self.recorder.capture()
        self.assertIsNone(self.recorder.writer)
        self.runtime.release_transport_hold.assert_called_once_with("geometry-hold")
        failures = list((self.runtime.root / "outputs/scientific" / self.runtime.session).glob("*.failed.json"))
        self.assertEqual(len(failures), 1)
        self.assertEqual(json.loads(failures[0].read_text())["status"], "failed")

    async def test_render_progress_yields_to_event_loop_and_preserves_step_contract(self):
        release = asyncio.Event()
        parameters = {}
        ticks = []

        async def step(**values):
            parameters.update(values)
            await release.wait()
            return "captured"

        self.orchestrator.step_async = step
        task = self.owned(self.recorder.render_step("rendering"))

        async def heartbeat():
            while not task.done():
                ticks.append(time.perf_counter())
                await asyncio.sleep(0)

        pulse = asyncio.create_task(heartbeat())
        await self.until(lambda: len(self.rows) >= 3)
        self.runtime.view.frame_info = {"frame_number": 7, "progression": 8}
        release.set()
        self.assertEqual(await task, "captured")
        await pulse
        self.assertGreater(len(ticks), len(self.rows))
        self.assertFalse(parameters["delta_time"])
        self.assertTrue(parameters["wait_for_render"])
        self.assertTrue(parameters["pause_timeline"])
        self.assertTrue(all(row["operation"] == "fixture-operation" for row in self.rows))
        self.assertEqual(self.rows[-1]["frame_number"], 7)
        self.assertEqual(self.carb.log_info.call_count, len(self.rows))

    async def test_writer_detach_failure_still_releases_native_event_ownership(self):
        async def stop():
            return None

        self.orchestrator.stop_async = stop
        self.recorder.writer = SimpleNamespace(detach=Mock(side_effect=RuntimeError("detach failure")))
        self.recorder.attached = True
        with self.assertRaisesRegex(RuntimeError, "detach failure"):
            await self.recorder.release()
        self.timeline.begin_recorder.assert_called_once()
        self.timeline.end_recorder.assert_called_once()

    async def test_step_failure_propagates_without_unretrieved_child(self):
        children = []

        async def step(**values):
            children.append(asyncio.current_task())
            raise RuntimeError("renderer failure")

        self.orchestrator.step_async = step
        with self.assertRaisesRegex(RuntimeError, "renderer failure"):
            await self.recorder.render_step("rendering")
        self.assertTrue(children[0].done())
        self.assertIsInstance(children[0].exception(), RuntimeError)

    async def test_repeated_cancellation_drains_step_finally_before_returning(self):
        entered = asyncio.Event()
        cleanup = asyncio.Event()
        release = asyncio.Event()
        children = []
        finished = []

        async def step(**values):
            children.append(asyncio.current_task())
            entered.set()
            try:
                await asyncio.Event().wait()
            finally:
                cleanup.set()
                await release.wait()
                finished.append(True)

        self.orchestrator.step_async = step
        task = self.owned(self.recorder.render_step("rendering"))
        await entered.wait()
        task.cancel()
        await cleanup.wait()
        task.cancel()
        await self.until(lambda: any("cleanup" in row["phase"] for row in self.rows))
        self.assertFalse(children[0].done())
        self.assertFalse(task.done())
        release.set()
        with self.assertRaises(asyncio.CancelledError):
            await task
        self.assertTrue(children[0].done())
        self.assertEqual(finished, [True])

    async def test_release_finishes_stop_before_detaching_under_repeated_cancel(self):
        entered = asyncio.Event()
        release = asyncio.Event()
        events = []

        async def stop():
            entered.set()
            await release.wait()
            events.append("stopped")

        self.orchestrator.stop_async = stop
        self.recorder.writer = SimpleNamespace(detach=lambda: events.append("detached"))
        self.recorder.attached = True
        task = self.owned(self.recorder.release())
        await entered.wait()
        task.cancel()
        await asyncio.sleep(0)
        task.cancel()
        await asyncio.sleep(0)
        self.assertFalse(task.done())
        self.assertTrue(self.recorder.attached)
        release.set()
        with self.assertRaises(asyncio.CancelledError):
            await task
        self.assertEqual(events, ["stopped", "detached"])
        self.assertFalse(self.recorder.attached)

    async def test_persistence_like_operation_finishes_without_cancelling_child(self):
        entered = asyncio.Event()
        release = asyncio.Event()
        children = []

        async def write():
            children.append(asyncio.current_task())
            entered.set()
            await release.wait()
            return "persisted"

        task = self.owned(self.recorder.wait_operation(write, "persisting", cancel_child=False))
        await entered.wait()
        task.cancel()
        await asyncio.sleep(0)
        self.assertFalse(children[0].cancelled())
        self.assertFalse(task.done())
        release.set()
        with self.assertRaises(asyncio.CancelledError):
            await task
        self.assertEqual(children[0].result(), "persisted")

    async def test_cleanup_failure_remains_visible_after_parent_cancel(self):
        entered = asyncio.Event()
        release = asyncio.Event()

        async def stop():
            entered.set()
            await release.wait()
            raise RuntimeError("stop failure")

        task = self.owned(self.recorder.wait_operation(stop, "stopping", cancel_child=False))
        await entered.wait()
        task.cancel()
        await asyncio.sleep(0)
        release.set()
        with self.assertRaises(asyncio.CancelledError):
            await task
        self.assertTrue(any(row["event"] == "capture.cleanup.failed" and "stop failure" in row["message"] for row in self.rows))
        self.carb.log_error.assert_called_once()

    async def test_preflight_failure_releases_capture_hold_and_busy(self):
        self.recorder.busy = True
        self.runtime.capture_hold = {"matrix": np.eye(4)}

        def invalid(runtime):
            raise ValueError("configuration unavailable")

        self.namespace["configuration"] = invalid
        with self.assertRaisesRegex(ValueError, "configuration unavailable"):
            await self.recorder.capture()
        self.assertFalse(self.recorder.busy)
        self.assertIsNone(self.runtime.capture_hold)
        self.runtime.release_transport_hold.assert_called_once_with("capture-token")
        failure = json.loads(next((self.runtime.root / "outputs/scientific/fixture").glob("*.failed.json")).read_text())
        self.assertEqual(failure["status"], "failed")
        self.assertIn("configuration unavailable", failure["message"])

    async def test_mounted_bind_failure_restores_view_before_origin_and_releases_hold(self):
        events = []
        self.recorder.busy = True
        self.recorder.settle_physics = Mock(return_value=asyncio.sleep(0))
        self.namespace["camera_sample"] = lambda runtime, path: {"eye_eclipj2000_m": [1.0, 2.0, 3.0]}
        self.namespace["serializable"] = lambda value: value
        self.namespace["configuration"] = lambda runtime, path: {}
        self.runtime.begin_capture_origin = lambda eye, scale=None: events.append(("begin", eye)) or "origin-token"
        self.runtime.end_capture_origin = lambda token: events.append(("end", token))

        def bind(sample):
            events.append(("bind", sample))
            raise ValueError("mounted viewport binding failed")

        self.recorder.bind_camera = bind
        self.recorder.restore_camera = lambda: events.append(("restore", None))
        with self.assertRaisesRegex(ValueError, "viewport binding failed"):
            await self.recorder.capture(camera_path="/fixture")
        self.assertEqual([item[0] for item in events], ["begin", "bind", "restore", "end"])
        self.assertFalse(self.recorder.busy)
        self.assertIsNone(self.runtime.capture_hold)
        self.runtime.release_transport_hold.assert_called_once_with("capture-token")

    async def test_mounted_view_restore_failure_still_restores_origin_and_releases_hold(self):
        self.recorder.busy = True
        self.recorder.settle_physics = Mock(return_value=asyncio.sleep(0))
        restored = []
        self.namespace["camera_sample"] = lambda runtime, path: {"eye_eclipj2000_m": [1.0, 2.0, 3.0]}
        self.namespace["serializable"] = lambda value: value
        self.namespace["configuration"] = lambda runtime, path: {}
        self.runtime.begin_capture_origin = lambda eye, scale=None: "origin-token"
        self.runtime.end_capture_origin = lambda token: restored.append(token)
        self.recorder.bind_camera = Mock(side_effect=ValueError("bind failure"))
        self.recorder.restore_camera = Mock(side_effect=RuntimeError("restore failure"))
        with self.assertRaisesRegex(RuntimeError, "restore failure"):
            await self.recorder.capture(camera_path="/fixture")
        self.assertEqual(restored, ["origin-token"])
        self.assertFalse(self.recorder.busy)
        self.assertIsNone(self.runtime.capture_hold)
        self.runtime.release_transport_hold.assert_called_once_with("capture-token")

    async def test_native_line_hold_unwinds_after_camera_origin_and_transport(self):
        events = []
        self.recorder.busy = True
        self.recorder.settle_physics = AsyncMock()
        self.runtime.overlay = SimpleNamespace(
            suspend_native_lines=lambda: events.append("lines suspended") or 0,
            restore_native_lines=lambda token: events.append(("lines restored", token)),
        )
        self.runtime.materialize_authoritative_display = lambda: events.append("authoritative pose")
        self.namespace["camera_sample"] = lambda runtime, path: {"eye_eclipj2000_m": [1.0, 2.0, 3.0]}
        self.namespace["serializable"] = lambda value: value
        self.namespace["configuration"] = lambda runtime, path: {}
        self.runtime.begin_capture_origin = lambda eye, scale=None: events.append("origin acquired") or "origin-token"
        self.runtime.end_capture_origin = lambda token: events.append("origin restored")
        self.runtime.release_transport_hold = lambda token: events.append("transport released")
        self.recorder.bind_camera = Mock(side_effect=ValueError("bind failure"))
        self.recorder.restore_camera = lambda: events.append("camera restored")
        with self.assertRaisesRegex(ValueError, "bind failure"):
            await self.recorder.capture(camera_path="/fixture")
        self.assertEqual(events, ["lines suspended", "authoritative pose", "origin acquired", "camera restored", "origin restored", "transport released", ("lines restored", 0)])
        self.assertFalse(self.recorder.busy)
        self.assertIsNone(self.runtime.capture_hold)

    async def test_authoritative_start_precedes_capture_hold(self):
        expected = np.eye(4)
        expected[3, 0] = 2.0
        self.runtime.camera_op.Get = lambda: np.eye(4)
        def materialize():
            self.assertIsNone(self.runtime.capture_hold)
            self.runtime.camera_op.Get = lambda: expected
        self.runtime.materialize_authoritative_display = materialize
        coroutines = []
        self.runtime.track_task = lambda coroutine, action: coroutines.append(coroutine) or object()
        self.recorder.start()
        try:
            np.testing.assert_array_equal(self.runtime.capture_hold["matrix"], expected)
        finally:
            coroutines[0].close()

    async def test_scheduling_failure_does_not_leave_hold_or_coroutine(self):
        coroutines = []

        def refuse(coroutine, action):
            coroutines.append(coroutine)
            raise RuntimeError("scheduler unavailable")

        self.runtime.track_task = refuse
        with self.assertRaisesRegex(RuntimeError, "scheduler unavailable"):
            self.recorder.start()
        self.assertFalse(self.recorder.busy)
        self.assertIsNone(self.runtime.capture_hold)
        self.assertIsNone(coroutines[0].cr_frame)

    async def test_invalid_progress_cadence_does_not_start_step(self):
        self.orchestrator.step_async = Mock()
        for value in ("0", "-1", "nan", "inf"):
            with (
                self.subTest(value=value),
                patch.dict(os.environ, {"OBS_CAPTURE_PROGRESS_S": value}),
                self.assertRaisesRegex(ValueError, "finite and positive"),
            ):
                await self.recorder.render_step("rendering")
        self.orchestrator.step_async.assert_not_called()

    async def test_activity_console_uses_info_warning_and_error(self):
        for event in ("action.started", "action.progress", "action.completed"):
            self.activity.emit(event)
        for event in ("action.cancelled", "camera.warning"):
            self.activity.emit(event)
        for event in ("action.failed", "runtime.error"):
            self.activity.emit(event)
        self.assertEqual(self.carb.log_info.call_count, 3)
        self.assertEqual(self.carb.log_warn.call_count, 2)
        self.assertEqual(self.carb.log_error.call_count, 2)

    async def test_runtime_owned_terminal_event_has_one_pollable_operation(self):
        runtime_type = load_class(STUDY / "src/observatory/runtime.py", "Runtime", {"asyncio": asyncio}, methods={"track_task"})
        runtime = runtime_type.__new__(runtime_type)
        runtime.capture_tasks = set()
        runtime.activity = self.activity

        async def fail():
            raise ValueError("fixture failure")

        answer = self.activity.action(
            "capture", "button", {}, lambda: PendingAction(runtime.track_task(fail(), "scientific_capture"), {}), lambda: {"unchanged": True}
        )
        await self.until(lambda: any(row["event"] == "action.failed" for row in self.rows))
        terminals = [row for row in self.rows if row["event"] in ("action.failed", "task.failed")]
        self.assertEqual(len(terminals), 1)
        self.assertEqual(terminals[0]["operation"], answer["operation"])
        self.assertEqual(self.activity.last_action["operation"], answer["operation"])
        self.assertFalse(runtime.capture_tasks)
        self.carb.log_error.assert_called_once()

    async def test_runtime_unowned_failure_preserves_last_button_activity(self):
        runtime_type = load_class(STUDY / "src/observatory/runtime.py", "Runtime", {"asyncio": asyncio}, methods={"track_task"})
        runtime = runtime_type.__new__(runtime_type)
        runtime.capture_tasks = set()
        runtime.activity = self.activity
        self.activity.emit("action.completed", operation="retained", action="focus")

        async def fail():
            raise ValueError("validator failed")

        runtime.track_task(fail(), "internal-validator")
        await self.until(lambda: any(row["event"] == "task.failed" for row in self.rows))
        self.assertEqual(self.activity.last_action["operation"], "retained")
        self.assertFalse(runtime.capture_tasks)

    async def test_capture_hold_updates_director_without_advancing_scene(self):
        current = object()
        changes = []
        omni = SimpleNamespace(usd=SimpleNamespace(get_context=lambda: SimpleNamespace(get_stage=lambda: current)))
        runtime_type = load_class(
            STUDY / "src/observatory/runtime.py",
            "Runtime",
            {"time": time, "np": np, "omni": omni, "knob": knob, "set_changed": lambda op, value: changes.append(value)},
            methods={"update"},
        )
        runtime = runtime_type.__new__(runtime_type)
        runtime.stage = current
        runtime.last_update = time.perf_counter()
        runtime.last_telemetry = time.perf_counter()
        runtime.capture_hold = {"matrix": np.eye(4), "started": time.perf_counter()}
        runtime.camera_op = object()
        runtime.refresh_activity_display = Mock()
        runtime.timeline = self.timeline
        runtime.update(None)
        runtime.refresh_activity_display.assert_called_once()
        np.testing.assert_array_equal(runtime.last_camera, np.eye(4))
        self.assertEqual(len(changes), 1)

    def closing_runtime(self):
        runtime_type = load_class(
            STUDY / "src/observatory/runtime.py", "Runtime", {"asyncio": asyncio, "time": time, "np": np, "knob": knob, "carb": self.carb}, methods={"close"}
        )
        runtime = runtime_type.__new__(runtime_type)
        runtime.capture_tasks = set()
        runtime.activity = self.activity
        runtime.view = self.runtime.view
        runtime.session = "fixture"
        runtime.readiness = "ready"
        runtime.sub = object()
        runtime.timeline = self.timeline
        runtime.recorder = SimpleNamespace(close=Mock())
        runtime.window = SimpleNamespace(destroy=Mock())
        return runtime

    async def test_close_drains_render_and_stop_before_recorder_resources(self):
        runtime = self.closing_runtime()
        entered = asyncio.Event()
        step_cleanup = asyncio.Event()
        release_step = asyncio.Event()
        stop_entered = asyncio.Event()
        release_stop = asyncio.Event()
        events = []

        async def step(**values):
            entered.set()
            try:
                await asyncio.Event().wait()
            finally:
                step_cleanup.set()
                await release_step.wait()
                events.append("step cleaned")

        async def stop():
            stop_entered.set()
            await release_stop.wait()
            events.append("orchestrator stopped")

        self.orchestrator.step_async = step
        self.orchestrator.stop_async = stop
        self.recorder.runtime = runtime
        self.recorder.writer = SimpleNamespace(detach=lambda: events.append("writer detached"))
        self.recorder.attached = True
        self.recorder.pool = SimpleNamespace(shutdown=lambda **kwargs: events.append("pool closed"))
        runtime.recorder = self.recorder

        async def capture():
            try:
                await self.recorder.render_step("rendering")
            finally:
                await self.recorder.release()

        capture_task = self.owned(capture())
        runtime.capture_tasks.add(capture_task)
        await entered.wait()
        close = runtime.close()
        self.assertIs(runtime.close(), close)
        await step_cleanup.wait()
        await self.until(lambda: sum(row["event"] == "runtime.close.progress" for row in self.rows) >= 2)
        self.assertIsNone(runtime.sub)
        self.assertFalse(events)
        self.assertFalse(close.done())
        runtime.window.destroy.assert_not_called()
        release_step.set()
        await stop_entered.wait()
        self.assertEqual(events, ["step cleaned"])
        release_stop.set()
        await close
        self.assertTrue(capture_task.cancelled())
        self.assertEqual(events, ["step cleaned", "orchestrator stopped", "writer detached", "pool closed"])
        runtime.window.destroy.assert_called_once()
        self.assertEqual(runtime.readiness, "runtime closed")

    async def test_close_repeated_cancellation_does_not_interrupt_owned_cleanup(self):
        runtime = self.closing_runtime()
        entered = asyncio.Event()
        cleanup = asyncio.Event()
        release = asyncio.Event()

        async def owned():
            entered.set()
            try:
                await asyncio.Event().wait()
            finally:
                cleanup.set()
                await release.wait()

        task = asyncio.create_task(owned())
        runtime.capture_tasks.add(task)
        await entered.wait()
        close = runtime.close()
        await cleanup.wait()
        close.cancel()
        await asyncio.sleep(0)
        close.cancel()
        await asyncio.sleep(0)
        self.assertFalse(close.done())
        runtime.recorder.close.assert_not_called()
        release.set()
        await close
        self.assertTrue(task.done())
        runtime.recorder.close.assert_called_once()
        self.assertTrue(any(row["event"] == "runtime.close.cancelled" for row in self.rows))

    async def test_close_cancels_tasks_registered_during_cleanup(self):
        runtime = self.closing_runtime()
        entered = asyncio.Event()
        children = []

        async def owned():
            entered.set()
            try:
                await asyncio.Event().wait()
            finally:
                child = asyncio.create_task(asyncio.Event().wait())
                children.append(child)
                runtime.capture_tasks.add(child)

        task = asyncio.create_task(owned())
        runtime.capture_tasks.add(task)
        await entered.wait()
        await runtime.close()
        self.assertEqual(len(children), 1)
        self.assertTrue(children[0].cancelled())
        runtime.recorder.close.assert_called_once()

    async def test_close_cleanup_failures_are_reported_after_all_resources_attempted(self):
        runtime = self.closing_runtime()
        runtime.recorder.close.side_effect = RuntimeError("writer resource failure")
        runtime.physics = SimpleNamespace(close=Mock())
        with self.assertRaisesRegex(RuntimeError, "writer resource failure"):
            await runtime.close()
        runtime.physics.close.assert_called_once()
        runtime.window.destroy.assert_called_once()
        self.assertEqual(runtime.readiness, "runtime cleanup failed")
        self.assertFalse(any(row["event"] == "runtime.closed" for row in self.rows))
        self.assertTrue(any(row["event"] == "runtime.close.failed" for row in self.rows))

    async def test_close_child_cleanup_failure_propagates_after_resource_release(self):
        runtime = self.closing_runtime()
        entered = asyncio.Event()

        async def owned():
            entered.set()
            try:
                await asyncio.Event().wait()
            finally:
                raise ValueError("step cleanup failure")

        task = asyncio.create_task(owned())
        runtime.capture_tasks.add(task)
        await entered.wait()
        with self.assertRaisesRegex(RuntimeError, "step cleanup failure"):
            await runtime.close()
        self.assertIsInstance(task.exception(), ValueError)
        runtime.recorder.close.assert_called_once()
        runtime.window.destroy.assert_called_once()

    async def test_close_progress_display_error_cannot_orphan_cleanup(self):
        runtime = self.closing_runtime()
        entered = asyncio.Event()
        release = asyncio.Event()

        class UnavailableLabel:
            @property
            def text(self):
                return ""

            @text.setter
            def text(self, value):
                raise RuntimeError("director unavailable")

        runtime.activity_label = UnavailableLabel()

        async def owned():
            entered.set()
            try:
                await asyncio.Event().wait()
            finally:
                await release.wait()

        task = asyncio.create_task(owned())
        runtime.capture_tasks.add(task)
        await entered.wait()
        close = runtime.close()
        await self.until(lambda: self.carb.log_error.called)
        self.assertFalse(close.done())
        release.set()
        await close
        self.assertTrue(task.done())
        runtime.recorder.close.assert_called_once()

    async def test_close_rejects_self_wait_without_disabling_runtime(self):
        runtime = self.closing_runtime()
        runtime.capture_tasks.add(asyncio.current_task())
        with self.assertRaisesRegex(RuntimeError, "outside its owned action tasks"):
            runtime.close()
        self.assertEqual(runtime.readiness, "ready")
        self.assertIsNotNone(runtime.sub)
        runtime.recorder.close.assert_not_called()

    async def test_close_partial_initialization_has_idempotent_completion(self):
        runtime = self.closing_runtime()
        del runtime.capture_tasks
        del runtime.recorder
        del runtime.window
        close = runtime.close()
        await close
        self.assertIs(runtime.close(), close)
        self.assertEqual(runtime.readiness, "runtime closed")

    async def test_close_releases_idle_attached_writer_before_pool_shutdown(self):
        runtime = self.closing_runtime()
        entered = asyncio.Event()
        release = asyncio.Event()
        events = []

        async def stop():
            entered.set()
            await release.wait()
            events.append("stopped")

        self.orchestrator.stop_async = stop
        self.recorder.runtime = runtime
        self.recorder.writer = SimpleNamespace(detach=lambda: events.append("detached"))
        self.recorder.attached = True
        self.recorder.pool = SimpleNamespace(shutdown=lambda **kwargs: events.append("pool closed"))
        runtime.recorder = self.recorder
        close = runtime.close()
        await entered.wait()
        self.assertFalse(close.done())
        self.assertFalse(events)
        release.set()
        await close
        self.assertEqual(events, ["stopped", "detached", "pool closed"])

    def shutdown_extension(self, runtime):
        app = SimpleNamespace(try_cancel_shutdown=Mock(return_value=True), post_quit=Mock())
        namespace = {
            "asyncio": asyncio,
            "carb": self.carb,
            "traceback": __import__("traceback"),
            "omni": SimpleNamespace(kit=SimpleNamespace(app=SimpleNamespace(get_app=lambda: app)), usd=SimpleNamespace(get_context=lambda: None)),
            "MCPExtension": type("Base", (), {"on_shutdown": lambda self: None}),
        }
        path = STUDY / "src/exts/dt.solar.observatory/dt_solar_observatory/entrypoint.py"
        extension_type = load_class(path, "ObservatoryExtension", namespace, methods={"_on_quit", "_drain_before_quit", "on_shutdown"})
        extension = extension_type()
        extension.runtime = runtime
        extension.boot = asyncio.get_running_loop().create_future()
        extension.boot.set_result(None)
        extension._shutdown_task = None
        extension._shutdown_ready = False
        extension._shutdown_listener = object()
        return extension, app

    async def test_quit_hook_defers_repeated_quit_until_one_drain_completes(self):
        release = asyncio.get_running_loop().create_future()
        runtime = SimpleNamespace(close=Mock(return_value=release))
        extension, app = self.shutdown_extension(runtime)
        extension._on_quit(None)
        task = extension._shutdown_task
        extension._on_quit(None)
        self.assertIs(extension._shutdown_task, task)
        await self.until(lambda: runtime.close.called)
        app.post_quit.assert_not_called()
        release.set_result(None)
        await task
        app.post_quit.assert_called_once_with(0)
        extension._on_quit(None)
        self.assertEqual(app.try_cancel_shutdown.call_count, 2)
        runtime.close.assert_called_once()

    async def test_quit_refusal_reports_unverified_cleanup_without_scheduling(self):
        runtime = SimpleNamespace(close=Mock())
        extension, app = self.shutdown_extension(runtime)
        app.try_cancel_shutdown.return_value = False
        extension._on_quit(None)
        self.assertIsNone(extension._shutdown_task)
        runtime.close.assert_not_called()
        app.post_quit.assert_not_called()
        self.carb.log_error.assert_called_once()
        self.assertFalse(extension._shutdown_ready)

    async def test_quit_cleanup_failure_uses_nonzero_exit(self):
        failure = asyncio.get_running_loop().create_future()
        failure.set_exception(RuntimeError("cleanup failed"))
        extension, app = self.shutdown_extension(SimpleNamespace(close=Mock(return_value=failure)))
        extension._on_quit(None)
        await extension._shutdown_task
        app.post_quit.assert_called_once_with(1)
        self.carb.log_error.assert_called_once()

    async def test_quit_drains_cancelled_initialization_before_closing_runtime(self):
        entered = asyncio.Event()
        release = asyncio.Event()
        events = []

        async def boot():
            entered.set()
            try:
                await asyncio.Event().wait()
            finally:
                await release.wait()
                events.append("initialization drained")

        closed = asyncio.get_running_loop().create_future()
        closed.set_result(None)
        runtime = SimpleNamespace(close=Mock(side_effect=lambda: events.append("close requested") or closed))
        extension, app = self.shutdown_extension(runtime)
        extension.boot = asyncio.create_task(boot())
        await entered.wait()
        extension._on_quit(None)
        await asyncio.sleep(0)
        runtime.close.assert_not_called()
        app.post_quit.assert_not_called()
        release.set()
        await extension._shutdown_task
        self.assertEqual(events, ["initialization drained", "close requested"])
        self.assertTrue(extension.boot.cancelled())
        app.post_quit.assert_called_once_with(0)

    async def test_quit_retains_runtime_when_initialization_failure_clears_reference(self):
        entered = asyncio.Event()
        release = asyncio.get_running_loop().create_future()
        runtime = SimpleNamespace(close=Mock(return_value=release))
        extension, app = self.shutdown_extension(runtime)

        async def boot():
            entered.set()
            try:
                await asyncio.shield(release)
            finally:
                extension.runtime = None

        extension.boot = asyncio.create_task(boot())
        await entered.wait()
        extension._on_quit(None)
        await self.until(lambda: runtime.close.called)
        self.assertIsNone(extension.runtime)
        app.post_quit.assert_not_called()
        release.set_result(None)
        await extension._shutdown_task
        app.post_quit.assert_called_once_with(0)


if __name__ == "__main__":
    unittest.main()
