"""Verify native event ownership and slow-solver transport without opening Kit."""

import ast
import asyncio
import unittest
from datetime import UTC, datetime
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

STUDY = Path(__file__).resolve().parents[2]
import sys  # noqa: F401  names reached through exec namespaces built from globals()
from datetime import timezone  # noqa: F401  names reached through exec namespaces built from globals()

import numpy as np

from observatory.common import PendingAction, knob, solver_owned
from observatory.transport import KitTimeline, Transport, bind_commands


class TransportTests(unittest.TestCase):
    def setUp(self):
        self.clock = Transport(100.0, 100.0, Mock())

    def test_default_realtime_and_slow_solver_never_accumulate_future_epochs(self):
        c = self.clock
        c.set_playing(True, "test")
        self.assertEqual(c.rate, 1.0)
        target = c.next_target(0.25)
        c.submitted(target)
        for elapsed in (0.1, 1.0, 3600.0):
            self.assertIsNone(c.next_target(elapsed, busy=True))
        self.assertEqual(c.requested_epoch, 100.25)
        self.assertEqual(c.epoch, 100.0)
        c.accepted(target)
        self.assertEqual(c.next_target(0.25), 100.5)

    def test_waited_wall_time_is_carried_up_to_the_cap_and_a_pause_clears_it(self):
        c = self.clock
        c.set_playing(True, "test")
        c.set_rate(60.0)
        target = c.next_target(0.05, carry_s=0.5)
        self.assertAlmostEqual(target, 103.0)
        c.submitted(target)
        # three frames wait on the solver; their wall time reaches the next request instead of being lost
        for _ in range(3):
            self.assertIsNone(c.next_target(0.05, carry_s=0.5))
        c.accepted(target)
        self.assertAlmostEqual(c.next_target(0.05, carry_s=0.5), 103.0 + 0.2 * 60.0)
        c.submitted(115.0)
        # a long stall carries at most the cap
        self.assertIsNone(c.next_target(10.0, busy=True, carry_s=0.5))
        c.accepted(115.0)
        self.assertAlmostEqual(c.next_target(0.05, carry_s=0.5), 115.0 + 0.5 * 60.0)
        c.submitted(145.0)
        self.assertIsNone(c.next_target(0.3, carry_s=0.5))
        c.accepted(145.0)
        c.set_playing(False, "test")
        self.assertIsNone(c.next_target(0.05, carry_s=0.5))
        c.set_playing(True, "test")
        self.assertAlmostEqual(c.next_target(0.05, carry_s=0.5), 145.0 + 0.05 * 60.0)

    def test_mismatched_result_cannot_clear_pending_target(self):
        c = self.clock
        c.submitted(101.0)
        with self.assertRaises(ValueError):
            c.accepted(102.0)
        with self.assertRaises(RuntimeError):
            c.submitted(103.0)
        self.assertTrue(c.pending)
        self.assertEqual(c.epoch, 100.0)

    def test_explicit_rejection_keeps_accepted_epoch_and_pauses(self):
        c = self.clock
        c.set_playing(True, "operator")
        c.submitted(101.0)
        with self.assertRaises(ValueError):
            c.rejected("")
        self.assertTrue(c.pending)
        c.rejected("inspector rejected the unpublished candidate")
        self.assertEqual(c.epoch, 100.0)
        self.assertEqual(c.requested_epoch, 100.0)
        self.assertFalse(c.pending)
        self.assertFalse(c.playing)

    def test_nested_recorder_holds_preserve_later_operator_pause(self):
        c = self.clock
        c.set_playing(True, "operator")
        a = c.hold("sequence", "frame cadence")
        b = c.hold("capture", "one payload")
        self.assertTrue(c.playing)
        self.assertFalse(c.effective_playing)
        c.set_playing(False, "operator")
        c.release(b)
        c.release(a)
        self.assertFalse(c.playing)
        self.assertIsNone(c.next_target(1.0))
        with self.assertRaises(ValueError):
            c.release(a)

    def test_explicit_play_during_hold_resumes_only_after_all_owners_release(self):
        c = self.clock
        a = c.hold("sequence", "cadence")
        b = c.hold("capture", "payload")
        c.set_playing(True, "operator")
        c.release(a)
        self.assertIsNone(c.next_target(1.0))
        c.release(b)
        self.assertEqual(c.next_target(1.0), 101.0)

    def test_invalid_rate_and_epoch_are_rejected_without_mutation(self):
        for value in (float("nan"), float("inf")):
            with self.assertRaises(ValueError):
                self.clock.set_rate(value)
            with self.assertRaises(ValueError):
                self.clock.submitted(value)
        self.assertEqual(self.clock.rate, 1.0)
        self.assertFalse(self.clock.pending)


class TimelineFixture:
    def __init__(self):
        self.playing = False
        self.stopped = True
        self.auto = True
        self.current = 0.0
        self.pending = []
        self.observers = {}

    def is_playing(self):
        return self.playing

    def is_stopped(self):
        return self.stopped

    def is_auto_updating(self):
        return self.auto

    def get_current_time(self):
        return self.current

    def get_time_codes_per_second(self):
        return 24.0

    def get_event_key(self):
        return {"timeline": "fixture"}

    def set_auto_update(self, value):
        self.auto = value

    def play(self, **kwargs):
        self.pending.append(("PLAY", None))

    def pause(self):
        self.pending.append(("PAUSE", None))

    def stop(self):
        self.pending.extend([("STOP", None), ("CURRENT_TIME_TICKED", 0.0)])

    def set_current_time(self, value):
        self.pending.append(("CURRENT_TIME_TICKED", value))

    def observe_event(self, event_name, on_event, **kwargs):
        self.observers[event_name] = on_event
        return SimpleNamespace(reset=lambda: self.observers.pop(event_name, None))

    def commit(self):
        queued = self.pending
        self.pending = []
        for name, value in queued:
            if name == "PLAY":
                self.playing = True
                self.stopped = False
            elif name == "PAUSE":
                self.playing = False
                self.stopped = False
            elif name == "STOP":
                self.playing = False
                self.stopped = True
            else:
                self.current = value
            event = type("Event", (dict,), {})({"currentTime": value})
            event.event_name = name
            if name in self.observers:
                self.observers[name](event)


class NativeTimelineTests(unittest.TestCase):
    def setUp(self):
        self.calls = []
        self.native = TimelineFixture()
        self.events = SimpleNamespace(**{"GLOBAL_EVENT_" + name: name for name in ("PLAY", "PAUSE", "STOP", "CURRENT_TIME_TICKED")})
        self.r = SimpleNamespace(transport=Transport(100.0, 100.0, Mock()), activity=SimpleNamespace(emit=Mock()))

        def dispatch(action, source, **params):
            self.calls.append((action, params))
            if action in ("play", "pause"):
                self.r.transport.set_playing(action == "play", source)
            elif action == "seek":
                self.r.transport.set_playing(False, source)
                self.r.transport.submitted(params["tdb_et"])
            elif action == "reset":
                self.r.transport.set_playing(False, source)
            self.r.timeline.sync()
            return {"status": "success"}

        self.r.dispatch = dispatch
        self.callback_map = {}
        self.commands = SimpleNamespace(
            PRE_DO_CALLBACK="pre_do", register_callback=lambda name, kind, fn: self.callback_map.setdefault(name, fn), unregister_callback=lambda token: None
        )
        self.bridge = KitTimeline(self.r, self.native, self.native, self.events, self.commands)
        self.r.timeline = self.bridge

    def flush(self):
        self.native.commit()
        self.bridge.drain()

    def test_play_pause_echoes_do_not_create_second_operator_action(self):
        self.r.dispatch("play", "test")
        self.flush()
        self.assertEqual([v[0] for v in self.calls], ["play"])
        self.r.dispatch("pause", "test")
        self.flush()
        self.assertEqual([v[0] for v in self.calls], ["play", "pause"])
        self.assertFalse(self.native.auto)

    def test_native_forward_frame_becomes_one_paused_physical_seek(self):
        self.native.pending = [("PLAY", None), ("CURRENT_TIME_TICKED", 1 / 24.0), ("PAUSE", None)]
        self.flush()
        self.assertEqual([v[0] for v in self.calls], ["play", "seek", "pause"])
        self.assertAlmostEqual(self.r.transport.requested_epoch, 100 + 1 / 24.0)
        self.assertFalse(self.r.transport.playing)

    def test_encounter_frame_step_advances_composite_state_without_independent_seek(self):
        self.r.encounter = SimpleNamespace(active=True)
        self.native.pending = [("CURRENT_TIME_TICKED", 1 / 24.0)]
        self.flush()
        self.assertEqual([item[0] for item in self.calls], ["step"])
        self.assertAlmostEqual(self.calls[0][1]["seconds"], 1 / 24.0)

    def test_stop_and_its_time_tick_do_not_issue_duplicate_seek(self):
        self.native.stop()
        self.flush()
        self.assertEqual([v[0] for v in self.calls], ["reset"])

    def test_snapshot_time_mirror_is_not_treated_as_operator_seek(self):
        self.r.transport.accepted(130.0)
        self.bridge.sync()
        self.flush()
        self.assertFalse(self.calls)
        self.assertEqual(self.native.current, 30.0)

    def test_replication_play_pause_and_stop_are_owned_not_operator_requests(self):
        token = self.r.transport.hold("capture", "payload")
        self.bridge.begin_recorder()
        self.native.play()
        self.native.pause()
        self.native.stop()
        self.flush()
        self.bridge.end_recorder()
        self.r.transport.release(token)
        self.assertFalse(self.calls)
        self.assertFalse(self.r.transport.playing)

    def test_explicit_toolbar_pause_during_capture_preserves_operator_intent(self):
        self.r.transport.set_playing(True, "operator")
        token = self.r.transport.hold("capture", "payload")
        self.bridge.begin_recorder()
        self.callback_map["ToolbarPauseButtonClicked"]({})
        self.native.pause()
        self.flush()
        self.bridge.end_recorder()
        self.r.transport.release(token)
        self.assertEqual([v[0] for v in self.calls], ["pause"])
        self.assertFalse(self.r.transport.playing)

    def test_explicit_toolbar_reset_during_recorder_is_not_lost(self):
        self.bridge.begin_recorder()
        self.callback_map["ToolbarStopButtonClicked"]({})
        self.native.stop()
        self.flush()
        self.bridge.end_recorder()
        self.assertEqual([v[0] for v in self.calls], ["reset"])

    def test_toolbar_stop_callback_and_native_tick_are_one_reset(self):
        self.native.playing = True
        self.native.stopped = False
        self.native.current = 30.0
        self.r.transport.accepted(130.0)
        self.callback_map["ToolbarStopButtonClicked"]({})
        self.native.stop()
        self.flush()
        self.assertEqual([v[0] for v in self.calls], ["reset"])

    def test_owned_native_echo_clears_the_pending_command(self):
        self.bridge.pending_native = False
        self.bridge.begin_recorder()
        self.native.pause()
        self.flush()
        self.bridge.end_recorder()
        self.assertIsNone(self.bridge.pending_native)

    def test_recorder_auto_update_is_released_before_operator_play(self):
        self.bridge.begin_recorder()
        self.native.set_auto_update(True)
        self.bridge.sync()
        self.assertTrue(self.native.auto)
        self.bridge.end_recorder()
        self.assertFalse(self.native.auto)
        self.r.dispatch("play", "test")
        self.flush()
        self.assertTrue(self.r.transport.playing)
        self.assertTrue(self.native.is_playing())
        self.assertFalse(self.native.auto)
        self.assertEqual([item[0] for item in self.calls], ["play"])

    def test_late_recorder_settings_restore_cannot_enable_a_second_clock(self):
        self.bridge.begin_recorder()
        self.bridge.end_recorder()
        self.native.set_auto_update(True)
        self.r.dispatch("play", "test")
        self.assertFalse(self.native.auto)
        self.flush()
        self.assertTrue(self.r.transport.playing)
        self.assertTrue(self.native.is_playing())
        self.assertEqual([item[0] for item in self.calls], ["play"])

    def test_rejected_toolbar_command_does_not_reach_native_play_or_leave_echo(self):
        self.r.dispatch = Mock(return_value={"status": "error", "message": "Physics Inspector is authoring"})
        callback = self.callback_map["ToolbarPlayButtonClicked"]
        native_do = Mock(side_effect=self.native.play)
        with self.assertRaisesRegex(RuntimeError, "before timeline mutation"):
            callback({})
            native_do()
        native_do.assert_not_called()
        self.assertFalse(self.native.is_playing())
        self.assertEqual(self.bridge.command_events, set())
        self.assertFalse(self.bridge.draining)
        self.r.dispatch.assert_called_once_with("play", source="isaac_toolbar")

    def test_original_registered_callback_resolves_replaced_class_method(self):
        callback = self.callback_map["ToolbarPlayButtonClicked"]
        subscriptions = tuple(self.bridge.command_subscriptions)
        original = KitTimeline.toolbar_command
        calls = []

        def replacement(instance, action):
            calls.append((instance, action))
            return original(instance, action)

        try:
            KitTimeline.toolbar_command = replacement
            callback({})
        finally:
            KitTimeline.toolbar_command = original
        self.assertEqual(calls, [(self.bridge, "play")])
        self.assertEqual(tuple(self.bridge.command_subscriptions), subscriptions)
        self.assertIs(self.callback_map["ToolbarPlayButtonClicked"], callback)

    def test_close_restores_previous_auto_update_and_unsubscribes(self):
        self.bridge.close()
        self.assertTrue(self.native.auto)
        self.assertFalse(self.native.observers)


class NativeRecordingTransportTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        import copy
        import hashlib
        import tempfile
        import time
        import uuid

        import numpy as np

        from observatory.common import atomic_json, knob, sha256, utc

        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        root = Path(self.temporary.name)
        activity = root / "activity.jsonl"
        activity.write_text("")
        self.calls = []
        self.operations = {}
        self.pending_capture = None
        self.loss_of_play = False
        self.replace_writer = False
        self.native_auto = False
        r = SimpleNamespace(
            root=root,
            session="fixture",
            playing=False,
            physics=SimpleNamespace(future=None, directory=None),
            capture_hold=None,
            transition=None,
            tour=None,
            flyover=None,
            runtime_error=None,
            recording=SimpleNamespace(active=False),
        )
        r.transport = Transport(100.0, 100.0, Mock(), rate=3.0)
        r.snapshot = {"et": 100.0, "branch": "world"}
        r.encounter = SimpleNamespace(
            packet={"et": 100.0, "branch": "inspector", "environment_branch": "world", "step_id": 0, "status": "running"},
            busy=False,
            receipt={"cameras": ["/Inspector/Camera"]},
            service=None,
        )
        r.recorder = SimpleNamespace(writer=None, product=None, busy=False)
        r.view = SimpleNamespace(camera_path="/Operator", frame_info={"frame_number": 0, "progression": 0})
        r.timeline = SimpleNamespace(state=lambda: {"playing": r.playing, "auto_update": self.native_auto, "pending_playback_echo": None})
        r.activity = SimpleNamespace(path=activity, emit=Mock(), operation=lambda identifier: self.operations[identifier])
        r.identity = lambda: {"session": r.session}
        self.runtime = r

        def dispatch(action, source, **parameters):
            self.calls.append((action, source, parameters))
            identifier = str(len(self.calls))
            if action == "rate":
                r.transport.set_rate(parameters["value"])
            elif action in ("play", "pause"):
                r.playing = action == "play"
                r.transport.set_playing(r.playing, source)
            elif action == "capture":
                self.pending_capture = identifier
                r.recorder.busy = True
                self.operations[identifier] = {"event": "action.accepted", "operation": identifier}
                return {"status": "accepted", "operation": identifier}
            else:
                raise ValueError(action)
            return {"status": "success", "operation": identifier}

        r.dispatch = dispatch

        async def update():
            await asyncio.sleep(0)
            r.view.frame_info["frame_number"] += 1
            if self.pending_capture is not None:
                identifier = self.pending_capture
                self.pending_capture = None
                manifest = root / (identifier + ".json")
                atomic_json(manifest, {"captured": identifier})
                if r.recorder.writer is None or self.replace_writer:
                    r.recorder.writer = SimpleNamespace(received=0)
                r.recorder.product = "/Render/Persistent"
                r.recorder.writer.received += 1
                r.recorder.busy = False
                self.operations[identifier] = {"event": "action.completed", "operation": identifier, "result": {"manifest": str(manifest)}}
            elif r.playing:
                if self.loss_of_play:
                    r.playing = False
                    r.transport.set_playing(False, "unexpected native step")
                else:
                    r.snapshot["et"] += 0.25
                    r.transport.accepted(r.snapshot["et"])
                    r.encounter.packet["et"] = r.snapshot["et"]
                    r.encounter.packet["step_id"] += 1

        app = SimpleNamespace(next_update_async=update)
        namespace = {
            "copy": copy,
            "hashlib": hashlib,
            "time": time,
            "uuid": uuid,
            "Path": Path,
            "np": np,
            "atomic_json": atomic_json,
            "knob": knob,
            "solver_owned": solver_owned,
            "sha256": sha256,
            "utc": utc,
            "omni": SimpleNamespace(kit=SimpleNamespace(app=SimpleNamespace(get_app=lambda: app))),
            "Runtime": SimpleNamespace(active_instance=r),
        }
        path = STUDY / "src/observatory/native/native_recording_checks.py"
        tree = ast.parse(path.read_text())
        nodes = [node for node in tree.body if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))]
        exec(compile(ast.Module(body=nodes, type_ignores=[]), str(path), "exec"), namespace)
        self.namespace = namespace

    async def test_native_regression_repeats_real_dispatch_and_leaves_advanced_paused_state(self):
        import json

        result = await self.namespace["post_capture_transport_checks"]({"camera_path": "/Inspector/Camera"})
        receipt = json.loads(Path(result["path"]).read_text())
        r = self.runtime
        self.assertEqual(receipt["status"], "passed")
        self.assertEqual(len(receipt["captures"]), 2)
        self.assertEqual(r.snapshot["et"], 102.0)
        self.assertFalse(r.playing)
        self.assertEqual(r.transport.rate, 3.0)
        self.assertEqual([row[0] for row in self.calls], ["rate", "capture", "play", "pause", "capture", "play", "pause", "pause", "rate"])
        self.assertEqual(len({row["writer_identity"] for row in receipt["captures"]}), 1)
        self.assertTrue(all(row[1] == "validation_recording_transport" for row in self.calls))
        self.assertTrue(all(row["physical_et"] == row["inspector_et"] == row["transport"]["applied_et"] for row in receipt["checkpoints"]))

    async def test_native_regression_reports_lost_play_and_pauses_without_reset(self):
        import json

        self.loss_of_play = True
        with self.assertRaisesRegex(RuntimeError, "Play intent was lost"):
            await self.namespace["post_capture_transport_checks"]({"camera_path": "/Inspector/Camera"})
        receipt = json.loads(next(self.runtime.root.glob("outputs/validation/native_recording/fixture/*/result.json")).read_text())
        self.assertEqual(receipt["status"], "failed")
        self.assertFalse(self.runtime.playing)
        self.assertEqual(self.runtime.transport.rate, 3.0)
        self.assertNotIn("reset", [row[0] for row in self.calls])

    async def test_native_regression_rejects_rebuilt_writer_and_requires_explicit_camera(self):
        self.replace_writer = True
        with self.assertRaisesRegex(RuntimeError, "persistent writer"):
            await self.namespace["post_capture_transport_checks"]({"camera_path": "/Inspector/Camera"})
        self.assertFalse(self.runtime.playing)
        with self.assertRaisesRegex(ValueError, "explicit mounted"):
            self.namespace["transport_parameters"]({})

    async def test_native_regression_default_mode_remains_annotation_validation(self):
        from unittest.mock import AsyncMock

        annotations = AsyncMock(return_value="annotations")
        mounted = AsyncMock()
        self.namespace.update(annotation_checks=annotations, post_capture_transport_checks=mounted)
        self.assertEqual(await self.namespace["checks"](), "annotations")
        annotations.assert_awaited_once()
        mounted.assert_not_awaited()


class RuntimeTransportTests(unittest.IsolatedAsyncioTestCase):
    def runtime(self):
        path = STUDY / "src/observatory/runtime.py"
        tree = ast.parse(path.read_text())
        runtime = next(node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == "Runtime")
        runtime.body = [
            node
            for node in runtime.body
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name in ("reset", "step", "encounter_chain_epochs", "recover_encounter")
        ]

        async def next_update():
            await asyncio.sleep(0)

        app = SimpleNamespace(
            next_update_async=next_update, get_update_event_stream=lambda: SimpleNamespace(create_subscription_to_pop=Mock(return_value=object()))
        )
        namespace = {
            "asyncio": asyncio,
            "time": __import__("time"),
            "np": np,
            "knob": knob,
            "PendingAction": PendingAction,
            "solver_owned": solver_owned,
            "omni": SimpleNamespace(kit=SimpleNamespace(app=SimpleNamespace(get_app=lambda: app))),
        }
        exec(compile(ast.Module(body=[runtime], type_ignores=[]), str(path), "exec"), namespace)
        r = namespace["Runtime"]()
        r.require_builtin_owner = Mock()
        r.pause = Mock()
        r.acquire_transport_hold = Mock(return_value="reset-token")
        r.release_transport_hold = Mock()
        r.recording = SimpleNamespace(active=False)
        r.recorder = SimpleNamespace(busy=False)
        r.physics = SimpleNamespace(future=None)
        r.capture_hold = None
        r.calendar_task = None
        r.sub = object()
        r.transport = Transport(105.0, 100.0, Mock())
        r.ref = SimpleNamespace(clock=lambda epoch: {"et": epoch})
        r.track_task = lambda coro, name: asyncio.create_task(coro)
        return r

    async def test_reset_waits_for_owned_physics_capture_and_applied_reconstruction(self):
        r = self.runtime()
        r.physics.future = object()
        r.capture_hold = {"epoch": 105.0}
        entered = asyncio.Event()
        applied = asyncio.get_running_loop().create_future()

        def seek(**params):
            entered.set()
            return PendingAction(applied, params)

        r.seek = Mock(side_effect=seek)
        request = r.reset()
        await asyncio.sleep(0)
        r.seek.assert_not_called()
        r.release_transport_hold.assert_not_called()
        with self.assertRaisesRegex(RuntimeError, "already waiting"):
            r.reset()
        r.physics.future = None
        await asyncio.sleep(0)
        r.seek.assert_not_called()
        r.capture_hold = None
        await entered.wait()
        r.seek.assert_called_once_with(tdb_et=100.0)
        self.assertFalse(request.future.done())
        r.release_transport_hold.assert_not_called()
        applied.set_result({"state_applied": True})
        self.assertEqual(await request.future, {"state_applied": True})
        r.release_transport_hold.assert_called_once_with("reset-token")

    async def test_reset_with_recorded_mission_seeks_session_start_without_reseeding_a_proximity_encounter(self):
        r = self.runtime()
        r.encounter = SimpleNamespace(active=True, solver_owned=False, selection={"manifest": "m", "config": "c"}, stop=Mock(), initialize=Mock())
        applied = asyncio.get_running_loop().create_future()
        r.seek = Mock(return_value=PendingAction(applied, {}))
        request = r.reset()
        applied.set_result({"state_applied": True})
        self.assertEqual(await request.future, {"state_applied": True})
        r.seek.assert_called_once_with(tdb_et=100.0)
        r.encounter.stop.assert_not_called()
        r.encounter.initialize.assert_not_called()
        r.release_transport_hold.assert_called_once_with("reset-token")

    async def test_reset_without_seed_epoch_refuses_before_taking_the_hold(self):
        r = self.runtime()
        r.encounter = SimpleNamespace(active=True, solver_owned=True, selection={"manifest": "m"}, selection_record=None, seed_epoch=None)
        with self.assertRaisesRegex(RuntimeError, "no seed epoch"):
            r.reset()
        r.acquire_transport_hold.assert_not_called()
        r.release_transport_hold.assert_not_called()

    async def test_reset_falls_back_to_the_saved_selection_seed_epoch(self):
        r = self.runtime()
        stopped = asyncio.get_running_loop().create_future()
        stopped.set_result(None)
        started = asyncio.get_running_loop().create_future()
        started.set_result(None)
        r.encounter = SimpleNamespace(
            active=True,
            solver_owned=True,
            selection={"manifest": "m"},
            selection_record={"seed_epoch_tdb_s": 250.0},
            stop=Mock(return_value=PendingAction(stopped, {})),
            initialize=Mock(return_value=PendingAction(started, {})),
        )
        applied = asyncio.get_running_loop().create_future()
        r.seek = Mock(return_value=PendingAction(applied, {}))
        request = r.reset()
        applied.set_result({"state_applied": True})
        self.assertEqual(await request.future, {"state_applied": True})
        r.seek.assert_called_once_with(tdb_et=250.0)
        r.encounter.initialize.assert_called_once_with(manifest="m")
        r.release_transport_hold.assert_called_once_with("reset-token")

    async def test_reset_task_creation_failure_releases_hold_and_closes_coroutine(self):
        r = self.runtime()
        r.track_task = Mock(side_effect=RuntimeError("scheduler unavailable"))
        with self.assertRaisesRegex(RuntimeError, "scheduler unavailable"):
            r.reset()
        r.release_transport_hold.assert_called_once_with("reset-token")
        self.assertIsNone(r.track_task.call_args.args[0].cr_frame)

    async def test_reset_waits_for_mounted_recorder_before_its_capture_hold_exists(self):
        r = self.runtime()
        r.recorder.busy = True
        entered = asyncio.Event()
        applied = asyncio.get_running_loop().create_future()

        def seek(**params):
            entered.set()
            return PendingAction(applied, params)

        r.seek = Mock(side_effect=seek)
        request = r.reset()
        await asyncio.sleep(0)
        r.seek.assert_not_called()
        r.release_transport_hold.assert_not_called()
        r.recorder.busy = False
        await entered.wait()
        applied.set_result({"state_applied": True})
        self.assertEqual(await request.future, {"state_applied": True})
        r.release_transport_hold.assert_called_once_with("reset-token")

    async def test_rejected_encounter_recovery_drains_before_releasing_world(self):
        r = self.runtime()
        r.sub = None
        r.snapshot = {"et": 105.0}
        r.runtime_error = {"message": "collision rejected"}
        r.update = Mock()
        r.timeline = SimpleNamespace(sync=Mock())
        r.activity = Mock()
        future = __import__("concurrent.futures", fromlist=["Future"]).Future()
        future.set_result({"et": 106.0})
        r.physics = SimpleNamespace(future=future, lease="owned", reject=Mock(return_value={"rejected": True}))
        r.snapshot_applied = {future: object()}
        r.encounter_failure = {"future": future, "lease": "owned"}
        drain = asyncio.Event()

        async def recover(reason):
            await drain.wait()
            return {"closed": True}

        r.encounter = SimpleNamespace(recover_failed_interval=recover)
        r.transport.submitted(106.0)
        operation = r.recover_encounter("retain rejected trial and disable encounter")
        await asyncio.sleep(0)
        r.physics.reject.assert_not_called()
        self.assertIsNone(r.sub)
        drain.set()
        result = await operation.future
        r.physics.reject.assert_called_once_with(future, "owned", "retain rejected trial and disable encounter")
        self.assertEqual(r.snapshot, {"et": 105.0})
        self.assertEqual(r.transport.epoch, 105.0)
        self.assertFalse(r.transport.pending)
        self.assertIsNone(r.runtime_error)
        self.assertIsNotNone(r.sub)
        self.assertTrue(result["world_snapshot_preserved"])
        self.assertNotIn(future, r.snapshot_applied)

    async def test_encounter_recovery_refuses_changed_owner_and_unrelated_halt(self):
        r = self.runtime()
        r.sub = None
        with self.assertRaisesRegex(RuntimeError, "retained rejected"):
            r.recover_encounter("operator recovery")
        r.encounter_failure = {"future": object(), "lease": "original"}
        r.physics = SimpleNamespace(future=object(), lease="original")
        with self.assertRaisesRegex(RuntimeError, "ownership changed"):
            r.recover_encounter("operator recovery")
        r.acquire_transport_hold.assert_not_called()

    async def test_frame_step_uses_stage_cadence_and_rejects_conflicting_observation_contract(self):
        r = self.runtime()
        r.snapshot = {"et": 105.0}
        r.timeline = SimpleNamespace(timeline=SimpleNamespace(get_time_codes_per_second=lambda: 24.0))
        r._seek_epoch = Mock()
        r.step()
        r._seek_epoch.assert_called_once_with(105.0 + 1.0 / 24.0, None)
        for params in ({"seconds": 1.0, "num_steps": 2}, {"num_steps": 0}, {"num_steps": 1.5}, {"observe_prims": ["/World"]}):
            with self.assertRaises(ValueError):
                r.step(**params)
        self.assertEqual(r._seek_epoch.call_count, 1)

    async def test_solver_owned_step_chains_equal_substeps_within_the_environment_interval(self):
        r = self.runtime()
        r.snapshot = {"et": 100.0}
        r._seek_epoch = Mock()
        r.encounter = SimpleNamespace(solver_owned=True, maximum_step_s=5.0, verify_geometry=Mock())
        # one recorded 30 s cadence becomes five intermediate worlds and the final one, every interval exactly the validated 5 s
        r.step(seconds=30.0)
        r._seek_epoch.assert_called_once_with(130.0, [105.0, 110.0, 115.0, 120.0, 125.0])
        r.encounter.verify_geometry.assert_called_once()
        # a cadence that does not divide evenly still keeps every sub-step inside the interval
        r._seek_epoch.reset_mock()
        r.step(seconds=12.0)
        (final, via), _ = r._seek_epoch.call_args
        self.assertEqual(final, 112.0)
        self.assertEqual(len(via), 2)
        self.assertTrue(all(later - earlier <= 5.0 + 1e-9 for earlier, later in zip([100.0, *via], [*via, 112.0], strict=False)))
        # a step within one interval is not chained, a non-positive or oversized step is refused before any request leaves
        r._seek_epoch.reset_mock()
        r.step(seconds=5.0)
        r._seek_epoch.assert_called_once_with(105.0, None)
        for seconds in (0.0, -5.0, 5.0 * 65):
            with self.assertRaises(ValueError):
                r.step(seconds=seconds)
        self.assertEqual(r._seek_epoch.call_count, 1)

    async def test_mcp_rebinding_preserves_native_diagnostics_without_recursive_wrappers(self):
        r = self.runtime()
        r.session = "fixture"
        r.transport_status = lambda: r.transport.state()
        r.actions = {}
        r.dispatch = Mock(return_value={"status": "accepted"})
        original = Mock(return_value={"status": "success", "current_time": 3.0, "physics_dt": 0.125, "engine": "native-fixture"})
        registry = {"simulation.get_state": original}
        for _ in range(3):
            bind_commands(registry, r)
        result = registry["simulation.get_state"]()
        original.assert_called_once()
        self.assertEqual(result["current_time"], 5.0)
        self.assertEqual(result["native_physics_time_s"], 3.0)
        self.assertEqual(result["engine"], "native-fixture")
        registry["simulation.stop"]()
        r.dispatch.assert_called_once_with("reset", source="mcp_simulation")


class TimelineRangeTests(unittest.TestCase):
    def test_native_and_builder_metadata_use_calendar_seconds_times_stage_cadence(self):
        from pxr import Usd

        runtime_path = STUDY / "src/observatory/runtime.py"
        runtime_tree = ast.parse(runtime_path.read_text())
        runtime = next(node for node in runtime_tree.body if isinstance(node, ast.ClassDef) and node.name == "Runtime")
        runtime.body = [node for node in runtime.body if isinstance(node, ast.FunctionDef) and node.name == "configure_timeline_range"]
        builder_path = STUDY / "src/observatory/build.py"
        builder = next(node for node in ast.parse(builder_path.read_text()).body if isinstance(node, ast.FunctionDef) and node.name == "build_stage")
        start = next(
            i
            for i, node in enumerate(builder.body)
            if isinstance(node, ast.Assign) and any(isinstance(target, ast.Name) and target.id == "calendar_start" for target in (node.targets[0].elts if isinstance(node.targets[0], ast.Tuple) else node.targets))
        )
        end = next(
            i
            for i, node in enumerate(builder.body)
            if isinstance(node, ast.Expr)
            and isinstance(node.value, ast.Call)
            and isinstance(node.value.func, ast.Attribute)
            and node.value.func.attr == "SetEndTimeCode"
        )
        block = compile(ast.Module(body=builder.body[start : end + 1], type_ignores=[]), str(builder_path), "exec")
        epoch = lambda text: datetime.fromisoformat(text).replace(tzinfo=UTC).timestamp()
        coverage = (epoch("1994-12-31T23:58:59"), epoch("2049-12-31T23:58:51"))
        for year, days in ((2024, 366), (2026, 365)):
            for cadence in (24.0, 120.0):
                with self.subTest(year=year, cadence=cadence):
                    reference = SimpleNamespace(epoch=epoch, kernel_coverage=lambda: coverage)
                    config = {"year": year, "epoch_utc": f"{year}-07-01T00:00:00"}
                    stage = Usd.Stage.CreateInMemory()
                    stage.SetTimeCodesPerSecond(cadence)
                    namespace = {"coordinate": lambda *args: {"year": year}}
                    exec(compile(ast.Module(body=[runtime], type_ignores=[]), str(runtime_path), "exec"), namespace)
                    r = namespace["Runtime"]()
                    r.ref = reference
                    r.snapshot = {"et": epoch(config["epoch_utc"])}
                    r.transport = SimpleNamespace(reset_epoch=r.snapshot["et"])
                    r.stage = stage
                    r.activity = Mock()
                    r.configure_timeline_range()
                    # the range is the kernels' common coverage, so a jump of years is one seek instead of a stop at every year end
                    expected_start = (coverage[0] - r.transport.reset_epoch) * cadence
                    self.assertEqual(stage.GetStartTimeCode(), expected_start)
                    self.assertEqual(stage.GetEndTimeCode() - stage.GetStartTimeCode(), (coverage[1] - coverage[0]) * cadence)
                    built = Usd.Stage.CreateInMemory()
                    built.SetTimeCodesPerSecond(cadence)
                    exec(block, {"stage": built, "reference": reference, "config": config})
                    self.assertEqual((built.GetStartTimeCode(), built.GetEndTimeCode()), (stage.GetStartTimeCode(), stage.GetEndTimeCode()))


if __name__ == "__main__":
    unittest.main()
