"""Check extension ownership, asynchronous windows, applicability and failure reporting."""

import ast
import asyncio
import difflib
import hashlib
import json
import os
import sys  # noqa: F401  names reached through exec namespaces built from globals()
import tempfile
import time
import unittest
import uuid
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np
from pxr import Sdf, Usd

from observatory.common import Activity, PendingAction, atomic_json, knob, solver_owned
from observatory.inspectors import (
    AUTHORING_PHYSICAL_ACTIONS,
    INSPECTORS,
    PHYSICS_INSPECTOR_ENABLED,
    authoring_action_reason,
    inspection_prerequisites,
    inspector_capabilities,
    open_inspector,
    physics_authoring_status,
    physics_inspector_open_reason,  # noqa: F401  names reached through exec namespaces built from globals()
    stage_inspection,
)
from observatory.readiness import startup_readiness_reason


def native_inspector_definitions():
    path = Path(__file__).resolve().parents[2] / "src/observatory/native/native_checks.py"
    tree = ast.parse(path.read_text())
    selected = [node for node in tree.body if isinstance(node, (ast.ClassDef, ast.FunctionDef)) and node.name in ("NativeInspectorChecks", "check_scope")]
    namespace = {
        "asyncio": asyncio,
        "difflib": difflib,
        "hashlib": hashlib,
        "json": json,
        "np": np,
        "Path": Path,
        "time": time,
        "uuid": uuid,
        "atomic_json": atomic_json,
        "knob": knob,
    }
    exec(compile(ast.Module(body=selected, type_ignores=[]), str(path), "exec"), namespace)
    return SimpleNamespace(**namespace)


class LifecycleWindow:
    def __init__(self, title, app, owner=None):
        self.title = title
        self.app = app
        self._visible = True
        self._inspector = owner
        if title == "Synthetic Data Recorder":
            self._recorder = object()
        if owner is not None:
            self._model_inspector = object()
            owner._inspector_windows.append(self)

    @property
    def visible(self):
        return self._visible

    @visible.setter
    def visible(self, value):
        was = self._visible
        self._visible = value
        if was and not value and self._inspector is not None and self._model_inspector is not None:

            def clean():
                self._model_inspector = None
                self._inspector._inspector_windows.remove(self)
                if not self._inspector._inspector_windows:
                    self.app.pending.append(lambda: setattr(self._inspector, "_inspector_simulation", None))

            self.app.pending.append(clean)


class LifecycleApp:
    def __init__(self):
        self.pending = []
        self.ticks = 0

    async def next_update_async(self):
        self.ticks += 1
        pending, self.pending = self.pending, []
        for callback in pending:
            callback()
        await asyncio.sleep(0)


class NativeInspectorLifecycleTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.module = native_inspector_definitions()
        self.app = LifecycleApp()
        self.windows = []
        self.calls = []
        self.fail_action = None
        self.mutate_camera = False
        self.corrupt_script = False
        self.owner = SimpleNamespace(
            _inspector_windows=[], _inspector_simulation=SimpleNamespace(simulation_dirty=SimpleNamespace(as_bool=False), _sub_async_sim_run=None)
        )
        self.workspace = SimpleNamespace(
            get_windows=lambda: list(self.windows), get_window=lambda title: next((window for window in self.windows if window.title == title), None)
        )
        r = SimpleNamespace(
            root=self.root,
            session="fixture",
            identity=lambda: {"pid": 1},
            playing=False,
            rate=1.0,
            runtime_error=None,
            sub=object(),
            physics=SimpleNamespace(future=None, provider=object()),
            encounter=SimpleNamespace(busy=False, service=object(), pool=object(), packet={"et": 10.0, "mass_kg": 4.0}),
            snapshot={"et": 10.0, "states": np.arange(6).reshape(1, 6)},
            capture_hold=None,
            recorder=SimpleNamespace(busy=False, writer=object(), pool=object(), product=object(), attached=True),
            recording=SimpleNamespace(active=False),
            transition=None,
            tour=None,
            film=None,
            flyover=None,
            timeline=object(),
            transport=object(),
            stage=Usd.Stage.CreateInMemory(),
            eye=np.zeros(3),
            target=np.ones(3),
            rotation=np.eye(3),
            view=SimpleNamespace(camera_path="/Camera"),
            tool_windows={},
        )
        r.camera_op = SimpleNamespace(Get=lambda: np.eye(4))
        r.activity = Activity(self.root)
        r.first_frame = True
        r.focus = "VERITAS"
        r.calendar_task = None
        r.ref = SimpleNamespace(names=[], crafts=[])
        r.snapshot["active"] = []
        r.actions = dict.fromkeys(("play", "capture", "orbit", "inspect", "pause"))
        r.encounter.active = False
        services = SimpleNamespace(workspace=self.workspace, settings=SimpleNamespace(get_as_bool=lambda key: bool(self.owner._inspector_windows)))
        service_patch = patch("observatory.inspectors.NativeInspectionServices", return_value=services)
        service_patch.start()
        self.addCleanup(service_patch.stop)
        r.transport_status = lambda: {"inspection_prerequisites": inspection_prerequisites(r, services)}
        r.dispatch = lambda action, source, **params: r.activity.action(
            action, source, params, lambda **values: PendingAction(asyncio.create_task(self.open(action, values)), values), lambda: {"et": r.snapshot["et"]}
        )
        self.r = r
        self.checks = self.module.NativeInspectorChecks(r, self.app, self.workspace)

    async def open(self, action, params):
        self.calls.append((action, params))
        await self.app.next_update_async()
        if self.fail_action == params.get("tool", action):
            raise RuntimeError("native owner rejected opening")
        if action == "script_editor":
            path = self.root / "diagnostics.py"
            path.write_text('print("retained diagnostic")\n')
            window = LifecycleWindow("Script Editor", self.app)
            window._script_editor_widget = SimpleNamespace(current_editor=SimpleNamespace(text="corrupt" if self.corrupt_script else path.read_text()))
            self.r.tool_windows["script"] = window
            return {"diagnostic_script": str(path), "populated": True}
        tool = params["tool"]
        spec = INSPECTORS[tool]
        window = self.checks.find_window(self.workspace, spec)
        reused = window is not None
        if window is None:
            title = spec.title + str(len(self.windows)) if spec.prefix else spec.title
            if tool == "physics_inspector" and self.owner._inspector_simulation is None:
                self.owner._inspector_simulation = SimpleNamespace(simulation_dirty=SimpleNamespace(as_bool=False), _sub_async_sim_run=None)
            window = LifecycleWindow(title, self.app, self.owner if tool == "physics_inspector" else None)
            self.windows.append(window)
        window.visible = True
        if self.mutate_camera:
            self.r.eye[0] += 1.0
        return {
            "tool": tool,
            "window": window.title,
            "visible": True,
            "reused_window": reused,
            "simulation_controls_invoked": False,
            "orbital_solver_in_physx": False,
            "stage": {"semantic_prim_count": 1},
            "warnings": ["applicability retained"],
        }

    def result(self):
        return json.loads((self.checks.directory / "result.json").read_text())

    async def test_dispatcher_lifecycle_reopens_new_model_and_restores_initial_visibility(self):
        original = LifecycleWindow(INSPECTORS["physics_inspector"].title + "original", self.app, self.owner)
        self.windows.append(original)
        old_model = original._model_inspector
        raw = b'print("source receipt")\r\n'
        self.module.NativeInspectorChecks.run.__globals__["observatory_validation_source"] = {
            "path": "/original/native_checks.py",
            "sha256": hashlib.sha256(raw).hexdigest(),
            "text": raw.decode(),
        }
        result = await self.checks.run()
        self.assertEqual(result["status"], "passed")
        self.assertIsNone(original._model_inspector)
        live = self.checks.find_window(self.workspace, INSPECTORS["physics_inspector"])
        self.assertIsNot(live, original)
        self.assertIsNot(live._model_inspector, old_model)
        self.assertTrue(live.visible)
        self.assertEqual([action for action, params in self.calls], ["inspect"] * 5 + ["script_editor"])
        self.assertEqual(
            [params["tool"] for action, params in self.calls if action == "inspect"],
            ["physics_inspector", "physics_inspector", "semantics", "physics", "recorder"],
        )
        self.assertTrue(all(row["completion"]["event"] == "action.completed" for row in result["checks"]))
        self.assertTrue(result["physics_reopen"]["new_model"])
        self.assertFalse(self.r.tool_windows["script"].visible)
        self.assertTrue(all(not window.visible for window in self.windows if not window.title.startswith(INSPECTORS["physics_inspector"].title)))
        self.assertEqual(Path(result["executed_source"]["path"]).read_bytes(), raw)
        self.assertFalse(result["checks"][-1]["document"]["executed"])
        self.assertEqual(result["visibility_restoration_errors"], [])
        self.assertGreater(self.app.ticks, 0)
        self.assertEqual([row["expected_blocked"] for row in result["prerequisites"]], [True, False, True])
        self.assertTrue(all(not row["physical_actions_invoked"] for row in result["prerequisites"]))

    async def test_initially_absent_inspector_is_closed_without_reviving_dead_models(self):
        result = await self.checks.run()
        self.assertEqual(result["status"], "passed")
        self.assertIsNone(self.checks.find_window(self.workspace, INSPECTORS["physics_inspector"]))
        self.assertEqual(self.owner._inspector_windows, [])
        self.assertEqual(len(result["lifecycle"]), 2)
        self.assertTrue(all(row["model_cleared"] and row["removed_from_owner"] for row in result["lifecycle"]))
        self.assertEqual(result["prerequisites"][-1]["transport"]["physics_authoring"]["phase"], "inactive")

    async def test_native_prerequisite_mismatch_is_retained_without_trying_invalid_play(self):
        original = self.r.transport_status

        def incorrect():
            value = original()
            value["inspection_prerequisites"]["physics_authoring"]["blocked"] = False
            return value

        self.r.transport_status = incorrect
        with self.assertRaisesRegex(RuntimeError, "Director and transport disagree"):
            await self.checks.run()
        self.assertEqual(self.result()["status"], "failed")
        self.assertEqual(self.calls, [("inspect", {"tool": "physics_inspector"})])
        self.assertTrue((self.checks.directory / "prerequisites.json").is_file())

    async def test_dirty_or_running_authoring_is_preserved_before_dispatch(self):
        window = LifecycleWindow(INSPECTORS["physics_inspector"].title + "existing", self.app, self.owner)
        self.windows.append(window)
        self.owner._inspector_simulation.simulation_dirty.as_bool = True
        with self.assertRaisesRegex(RuntimeError, "uncommitted"):
            await self.checks.run()
        self.assertEqual(self.calls, [])
        self.assertTrue(window.visible)
        self.assertIsNotNone(window._model_inspector)
        self.assertEqual(self.result()["status"], "failed")

    async def test_failed_async_action_retains_terminal_operation_and_restores_windows(self):
        self.fail_action = "semantics"
        with self.assertRaisesRegex(RuntimeError, "did not complete successfully"):
            await self.checks.run()
        result = self.result()
        self.assertEqual(result["status"], "failed")
        self.assertEqual(result["checks"][-1]["completion"]["event"], "action.failed")
        self.assertEqual(result["checks"][-1]["completion"]["message"], "RuntimeError: native owner rejected opening")
        self.assertEqual(self.owner._inspector_windows, [])

    async def test_camera_change_fails_without_auto_repair(self):
        self.mutate_camera = True
        with self.assertRaisesRegex(RuntimeError, "changed the camera"):
            await self.checks.run()
        result = self.result()
        self.assertEqual(result["status"], "failed")
        self.assertGreater(self.r.eye[0], 0.0)
        self.assertNotIn("camera_unchanged", result)
        self.assertEqual(self.owner._inspector_windows, [])

    async def test_script_document_mismatch_fails_without_execution(self):
        self.corrupt_script = True
        with self.assertRaisesRegex(RuntimeError, "Script Editor text differs"):
            await self.checks.run()
        self.assertFalse(self.r.tool_windows["script"].visible)
        self.assertEqual(self.result()["status"], "failed")
        self.assertEqual(self.calls[-1], ("script_editor", {}))

    async def test_active_physics_refused_and_default_scope_unchanged(self):
        self.r.playing = True
        with self.assertRaisesRegex(RuntimeError, "paused and settled"):
            await self.checks.run()
        self.assertEqual(self.calls, [])
        self.assertTrue(self.r.playing)
        with patch.dict(os.environ, {}, clear=True):
            self.assertEqual(self.module.check_scope(), "navigation")
        with patch.dict(os.environ, {"OBS_NATIVE_CHECK_SCOPE": "inspectors"}):
            self.assertEqual(self.module.check_scope(), "inspectors")
        with patch.dict(os.environ, {"OBS_NATIVE_CHECK_SCOPE": "unknown"}), self.assertRaisesRegex(ValueError, "unsupported"):
            self.module.check_scope()

    async def test_cancelled_check_drains_accepted_action_and_retains_failure_evidence(self):
        update = self.app.next_update_async
        cancelled = False

        async def interrupt():
            nonlocal cancelled
            await update()
            if not cancelled:
                cancelled = True
                raise asyncio.CancelledError("cancel validation")

        self.app.next_update_async = interrupt
        with self.assertRaises(asyncio.CancelledError):
            await self.checks.run()
        result = self.result()
        self.assertEqual(result["status"], "cancelled")
        self.assertEqual(result["action_drain_errors"], [])
        self.assertEqual(result["checks"][0]["completion"]["event"], "action.completed")
        self.assertEqual(self.owner._inspector_windows, [])

    async def test_scene_change_is_retained_as_failure_without_resetting_scene(self):
        original = self.open

        async def change(action, params):
            result = await original(action, params)
            self.r.stage.DefinePrim("/Unexpected")
            return result

        self.open = change
        with self.assertRaisesRegex(RuntimeError, "changed a scene layer"):
            await self.checks.run()
        self.assertTrue(self.r.stage.GetPrimAtPath("/Unexpected"))
        self.assertEqual(self.result()["status"], "failed")
        self.assertNotIn("stage_layers_unchanged", self.result())
        rows = [row for evidence in self.result()["layer_evidence"] for row in evidence["layers"] if "diff" in row]
        self.assertTrue(rows)
        self.assertIn("Unexpected", Path(rows[0]["diff"]["path"]).read_text())

    async def test_layer_evidence_io_failure_preserves_scene_mutation_error(self):
        original = self.open
        retain = self.checks.retain_layers

        async def change(action, params):
            result = await original(action, params)
            self.r.stage.DefinePrim("/Unexpected")
            return result

        def failing(phase):
            if phase == "strict layer guard failure":
                raise OSError("diagnostic output unavailable")
            return retain(phase)

        self.open = change
        self.checks.retain_layers = failing
        with self.assertRaisesRegex(RuntimeError, "changed a scene layer") as failure:
            await self.checks.run()
        self.assertTrue(any("diagnostic output unavailable" in note for note in failure.exception.__notes__))
        self.assertIn("OSError: diagnostic output unavailable", self.result()["layer_retention_errors"])
        self.assertTrue(self.r.stage.GetPrimAtPath("/Unexpected"))

    async def test_transient_authoring_layer_retains_exact_overlay_contents_before_cleanup(self):
        original = self.open
        self.overlay = Sdf.Layer.CreateAnonymous("articulationsAuthoring")
        spec = Sdf.PrimSpec(self.overlay, "PhysicsInspector_AuthoringScene", Sdf.SpecifierDef, "PhysicsScene")

        async def change(action, params):
            result = await original(action, params)
            self.r.stage.GetSessionLayer().subLayerPaths = [self.overlay.identifier]
            return result

        self.open = change
        with self.assertRaisesRegex(RuntimeError, "changed a scene layer"):
            await self.checks.run()
        result = self.result()
        self.assertEqual(result["status"], "failed")
        evidence = next(item for item in result["layer_evidence"] if item["phase"] == "strict layer guard failure")
        self.assertIn(self.overlay.identifier, evidence["added_identifiers"])
        record = next(row for row in evidence["layers"] if row["identifier"] == self.overlay.identifier)
        self.assertTrue(record["anonymous"])
        self.assertIn("PhysicsInspector_AuthoringScene", Path(record["path"]).read_text())
        self.assertEqual(record["sha256"], hashlib.sha256(Path(record["path"]).read_bytes()).hexdigest())
        self.assertTrue(self.r.stage.GetPrimAtPath("/PhysicsInspector_AuthoringScene"))


class FakeServices:
    def __init__(self):
        self.installed = {spec.extension for spec in INSPECTORS.values()}
        self.enabled = set()
        self.calls = []
        self.windows = {}
        self.pending = None
        self.tick = 0
        self.fail_enable = False
        self.missing_actions = False
        self.placement = False
        self.authoring_enabled = False
        self.manager = SimpleNamespace(
            get_extensions=lambda: [{"name": name} for name in self.installed],
            is_extension_enabled=lambda name: name in self.enabled,
            set_extension_enabled_immediate=self.enable,
            get_enabled_extension_id=lambda name: f"{name}-installed-test-version",
            get_extension_path=lambda identity: f"/installed/{identity}",
        )
        self.workspace = SimpleNamespace(
            get_window=lambda title: self.windows.get(title), get_windows=lambda: list(self.windows.values()), show_window=self.show
        )
        self.registry = SimpleNamespace(get_action=lambda *args: not self.missing_actions, execute_action=self.execute)
        self.settings = SimpleNamespace(get_as_bool=lambda key: self.authoring_enabled if key == PHYSICS_INSPECTOR_ENABLED else self.placement)

    def enable(self, name, enabled):
        self.calls.append(("enable", name, enabled))
        if self.fail_enable:
            return False
        self.enabled.add(name)
        return True

    def show(self, title, visible):
        self.calls.append(("show", title, visible))
        self.pending = title
        return False

    def execute(self, *action):
        self.calls.append(("action", *action))
        self.pending = next(spec.title for spec in INSPECTORS.values() if spec.action == action)

    async def next_update(self):
        self.tick += 1
        if self.pending:
            title = self.pending + "selection###PhysicsInspector1" if self.pending.endswith(": ") else self.pending
            self.windows[title] = SimpleNamespace(title=title, visible=title == "Synthetic Data Recorder")
            if title == "Synthetic Data Recorder":
                self.windows[title]._recorder = object()
            self.pending = None


class AuthoringPrerequisiteTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.services = FakeServices()
        self.runtime = SimpleNamespace(
            root=Path(directory.name),
            stage=None,
            activity=SimpleNamespace(emit=Mock()),
            first_frame=True,
            playing=False,
            physics=SimpleNamespace(future=None),
            encounter=SimpleNamespace(busy=False, packet=None, active=False),
            recorder=SimpleNamespace(busy=False),
            recording=SimpleNamespace(active=False),
            capture_hold=None,
            transition=None,
            tour=None,
            film=None,
            flyover=None,
        )

    def window(self, visible=True):
        simulation = SimpleNamespace(simulation_dirty=SimpleNamespace(as_bool=False), _sub_async_sim_run=None)
        owner = SimpleNamespace(_inspector_simulation=simulation, _inspector_overlays=object())
        window = SimpleNamespace(title="Physics Inspector: lifecycle", visible=visible, _model_inspector=object(), _inspector=owner)
        self.services.windows[window.title] = window
        return window, owner

    def test_live_closing_confirmation_and_inactive_status_use_existing_owner_only(self):
        self.services.authoring_enabled = True
        window, owner = self.window()
        state = physics_authoring_status(self.runtime, self.services)
        self.assertEqual(state["phase"], "open")
        self.assertTrue(state["blocked"])
        window._model_inspector = None
        window.visible = False
        owner._inspector_simulation.simulation_dirty.as_bool = True
        state = physics_authoring_status(self.runtime, self.services)
        self.assertEqual(state["phase"], "confirmation_or_opening")
        self.assertTrue(state["authoring_dirty"])
        self.services.authoring_enabled = False
        state = physics_authoring_status(self.runtime, self.services)
        self.assertEqual(state["phase"], "closing")
        self.assertTrue(state["blocked"])
        owner._inspector_simulation = None
        owner._inspector_overlays = None
        state = physics_authoring_status(self.runtime, self.services)
        self.assertEqual(state["phase"], "inactive")
        self.assertFalse(state["blocked"])
        self.assertEqual(self.services.calls, [])

    async def test_opening_requires_settled_world_capture_and_ownership_without_mutation(self):
        r = self.runtime
        for owner, name, value in (
            (r, "playing", True),
            (r.physics, "future", object()),
            (r.encounter, "busy", True),
            (r, "capture_hold", object()),
            (r.recorder, "busy", True),
            (r.recording, "active", True),
            (r, "transition", object()),
            (r, "provider_transition", SimpleNamespace(done=lambda: False)),
        ):
            old = getattr(owner, name, None)
            setattr(owner, name, value)
            with self.subTest(name=name), self.assertRaisesRegex(RuntimeError, "[Pp]ause|[Ff]inish|[Ss]ettle|[Ww]ait"):
                await open_inspector(r, "physics_inspector", self.services)
            setattr(owner, name, old)
        self.assertEqual(self.services.calls, [])
        r.playing = True
        result = await open_inspector(r, "physics", self.services)
        self.assertTrue(result["visible"])
        self.assertTrue(r.playing)

    def test_status_does_not_disable_readonly_navigation_or_stop_controls(self):
        self.services.authoring_enabled = True
        state = physics_authoring_status(self.runtime, self.services)
        for action in AUTHORING_PHYSICAL_ACTIONS:
            self.assertTrue(authoring_action_reason(action, {}, state))
        for action in ("focus", "preset", "orbit", "pan", "zoom", "frame", "follow", "inspect", "script_editor", "pause", "rate", "provider_offer"):
            self.assertEqual(authoring_action_reason(action, {}, state), "")
        for action in ("tour", "record_sequence"):
            self.assertTrue(authoring_action_reason(action, {}, state))
            self.assertEqual(authoring_action_reason(action, {"running": False}, state), "")
        self.assertEqual(authoring_action_reason("inspector_geometry", {"restore": False}, state), "")
        self.assertTrue(authoring_action_reason("inspector_geometry", {"restore": True}, state))

    def runtime_class(self):
        path = Path(__file__).resolve().parents[2] / "src/observatory/runtime.py"
        tree = ast.parse(path.read_text())
        definition = next(node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == "Runtime")
        definition.body = [node for node in definition.body if isinstance(node, ast.FunctionDef) and node.name in ("dispatch", "inspect", "transport_status")]
        namespace = {
            "__package__": "observatory",
            "PendingAction": PendingAction,
            "asyncio": asyncio,
            "solver_owned": solver_owned,
            "startup_readiness_reason": startup_readiness_reason,
        }
        exec(compile(ast.Module(body=[definition], type_ignores=[]), str(path), "exec"), namespace)
        r = namespace["Runtime"]()
        r.__dict__.update(self.runtime.__dict__)
        r.encounter.active = False
        r.calendar_task = None
        r.sub = object()
        r.state = lambda: {"et": 10.0}
        r.cancel_tour = Mock()
        r.track_task = lambda coroutine, label: asyncio.create_task(coroutine)
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        r.activity = Activity(Path(temporary.name))
        r.actions = {}
        return r

    async def test_dispatch_rejects_physical_actions_before_handlers_and_keeps_camera_actions(self):
        r = self.runtime_class()
        self.services.authoring_enabled = True
        handler = Mock(return_value={"preserved": True})
        r.actions = dict.fromkeys((*AUTHORING_PHYSICAL_ACTIONS, "orbit", "pause", "record_sequence"), handler)
        with patch("observatory.inspectors.NativeInspectionServices", return_value=self.services):
            for action in AUTHORING_PHYSICAL_ACTIONS:
                result = r.dispatch(action, source="mcp")
                self.assertEqual(result["status"], "error")
                self.assertIn("Physics Inspector", result["message"])
            handler.assert_not_called()
            for action, params in (("orbit", {}), ("pause", {}), ("record_sequence", {"running": False})):
                self.assertEqual(r.dispatch(action, source="button", **params)["status"], "success")
        self.assertEqual(handler.call_count, 3)

    async def test_terminal_encounter_blocks_advancement_before_handlers(self):
        r = self.runtime_class()
        r.encounter.active = True
        handler = Mock(return_value={"preserved": True})
        r.actions = dict.fromkeys(("play", "step", "encounter_abort", "record_sequence", "pause", "reset", "capture", "focus"), handler)
        with patch("observatory.inspectors.NativeInspectionServices", return_value=self.services):
            for status in ("complete", "aborted", "failed"):
                r.encounter.packet = {"status": status, "phase": "retreat"}
                for action in ("play", "step", "encounter_abort", "record_sequence"):
                    result = r.dispatch(action, source="mcp")
                    self.assertEqual(result["status"], "error")
                    self.assertIn(status, result["message"])
            handler.assert_not_called()
            for action, params in (("pause", {}), ("reset", {}), ("capture", {}), ("focus", {}), ("record_sequence", {"running": False})):
                self.assertEqual(r.dispatch(action, source="button", **params)["status"], "success")
        self.assertEqual(handler.call_count, 5)

    async def test_accepted_open_blocks_play_before_its_coroutine_starts(self):
        r = self.runtime_class()
        gate = asyncio.Event()
        r.actions = {"inspect": r.inspect, "play": Mock(return_value={})}

        async def opening(runtime, tool):
            await gate.wait()
            return {"visible": True}

        with (
            patch("observatory.inspectors.NativeInspectionServices", return_value=self.services),
            patch("observatory.inspectors.open_inspector", side_effect=opening),
        ):
            accepted = r.dispatch("inspect", source="mcp", tool="physics_inspector")
            self.assertEqual(accepted["status"], "accepted")
            self.assertEqual(physics_authoring_status(r, self.services)["phase"], "opening")
            self.assertEqual(r.dispatch("play")["status"], "error")
            r.actions["play"].assert_not_called()
            gate.set()
            await r.physics_inspector_task
            self.assertFalse(physics_authoring_status(r, self.services)["blocked"])

    def test_registered_transport_exposes_prerequisite_and_rejects_mcp_play(self):
        from observatory.transport import Transport, bind_commands

        r = self.runtime_class()
        r.physics.provider = SimpleNamespace(mode="builtin")
        r.session = "fixture"
        r.transport = Transport(10.0, 10.0, lambda *args, **kwargs: None)
        r.timeline = SimpleNamespace(state=lambda: {"playing": False})
        r.actions = {"play": Mock(return_value={})}
        r.config = {"frames": [], "bodies": []}
        r.ref = SimpleNamespace(names=[], indices={}, crafts={})
        r.targets = lambda: []
        r.snapshot = {"active": []}
        r.terrain = SimpleNamespace(ready=False)
        r.camera_presets = lambda: []
        # observatory.capabilities carries the Director presentation catalog, which reads the same context the buttons do
        r.first_frame = True
        r.focus = "Sun"
        r.playing = False
        r.transition = None
        r.tour = None
        r.flyover = None
        r.physics.future = None
        registry = {"simulation.get_state": lambda: {"status": "success", "current_time": 0.0}}
        bind_commands(registry, r)
        self.services.authoring_enabled = True
        with patch("observatory.inspectors.NativeInspectionServices", return_value=self.services):
            for command in ("observatory.transport", "observatory.capabilities", "simulation.get_state"):
                result = registry[command]()
                status = result if command == "observatory.transport" else result["transport"]
                self.assertTrue(status["inspection_prerequisites"]["physics_authoring"]["blocked"])
            self.assertEqual(registry["simulation.play"]()["status"], "error")
        r.actions["play"].assert_not_called()
        self.assertFalse(r.transport.playing)
        self.assertEqual(r.transport.epoch, 10.0)


class InspectorTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.events = []
        self.runtime = SimpleNamespace(
            root=Path(self.directory.name),
            stage=None,
            first_frame=True,
            playing=False,
            activity=SimpleNamespace(emit=lambda event, **values: self.events.append((event, values))),
        )
        self.services = FakeServices()

    async def test_each_tool_enables_its_owner_and_waits_for_native_creation(self):
        for tool, spec in INSPECTORS.items():
            with self.subTest(tool=tool):
                report = await open_inspector(self.runtime, tool, self.services)
                self.assertTrue(report["visible"])
                self.assertEqual(report["extension"], spec.extension)
                self.assertFalse(report["simulation_controls_invoked"])
                self.assertFalse(report["orbital_solver_in_physx"])
                self.assertTrue(Path(report["path"]).is_file())
                self.assertEqual(json.loads(Path(report["path"]).read_text())["tool"], tool)
        self.assertGreaterEqual(self.services.tick, len(INSPECTORS) * 2)
        self.assertTrue(any(event == "inspector.ready" for event, _ in self.events))

    async def test_reopening_existing_window_does_not_toggle_or_reenable(self):
        tool = "physics"
        first = await open_inspector(self.runtime, tool, self.services)
        self.services.windows[first["window"]].visible = False
        before = list(self.services.calls)
        second = await open_inspector(self.runtime, tool, self.services)
        self.assertEqual(self.services.calls, before)
        self.assertTrue(second["reused_window"])
        self.assertTrue(second["visible"])
        self.assertNotEqual(first["path"], second["path"])

    async def test_missing_extension_fails_before_any_enable_or_action(self):
        self.services.installed.remove(INSPECTORS["semantics"].extension)
        with self.assertRaisesRegex(RuntimeError, "does not contain"):
            await open_inspector(self.runtime, "semantics", self.services)
        self.assertEqual(self.services.calls, [])
        self.assertFalse(inspector_capabilities(self.services)["semantics"]["available"])

    async def test_zero_g_authoring_conflict_does_not_change_scene_settings(self):
        self.services.placement = True
        with self.assertRaisesRegex(RuntimeError, "Zero-G placement"):
            await open_inspector(self.runtime, "physics_inspector", self.services)
        self.assertEqual(self.services.calls, [])
        self.assertTrue(inspector_capabilities(self.services)["physics"]["available"])

    async def test_enable_failure_does_not_claim_visible_window(self):
        self.services.fail_enable = True
        with self.assertRaisesRegex(RuntimeError, "could not be enabled"):
            await open_inspector(self.runtime, "physics", self.services)
        self.assertFalse(any(event == "inspector.ready" for event, _ in self.events))

    async def test_enabled_extension_with_missing_registered_action_fails_explicitly(self):
        self.services.missing_actions = True
        with self.assertRaisesRegex(RuntimeError, "did not register action"):
            await open_inspector(self.runtime, "physics", self.services)
        self.assertFalse(self.services.windows)

    async def test_missing_async_window_reports_stall_without_success(self):
        self.services.show = lambda *args: False
        self.services.workspace.show_window = self.services.show
        times = iter((0.0, 0.0, 2.0))
        with patch.dict(os.environ, {"OBS_INSPECTOR_WINDOW_STALL_S": "1"}):
            with self.assertRaisesRegex(RuntimeError, "window-readiness stall"):
                await open_inspector(self.runtime, "recorder", self.services, clock=lambda: next(times))
        self.assertFalse(any(event == "inspector.ready" for event, _ in self.events))

    async def test_dynamic_inspector_titles_are_found_by_prefix(self):
        title = "Physics Inspector: /World/Test###PhysicsInspector7"
        self.services.windows[title] = SimpleNamespace(title=title, visible=False)
        self.services.enabled.add(INSPECTORS["physics_inspector"].extension)
        report = await open_inspector(self.runtime, "physics_inspector", self.services)
        self.assertEqual(report["window"], title)
        self.assertEqual(self.services.calls, [])

    async def test_enabled_inspector_first_open_executes_owning_action_once(self):
        spec = INSPECTORS["physics_inspector"]
        self.services.enabled.add(spec.extension)
        report = await open_inspector(self.runtime, "physics_inspector", self.services)
        self.assertEqual(self.services.calls, [("action", *spec.action)])
        self.assertTrue(report["enabled_before"])
        self.assertFalse(report["reused_window"])
        self.assertTrue(report["visible"])

    async def test_cleaned_closed_physics_window_is_not_reused(self):
        spec = INSPECTORS["physics_inspector"]
        self.services.enabled.add(spec.extension)
        stale = SimpleNamespace(title="Physics Inspector: ###PhysicsInspector1", visible=False, _model_inspector=None)
        self.services.windows[stale.title] = stale
        report = await open_inspector(self.runtime, "physics_inspector", self.services)
        self.assertEqual(self.services.calls, [("action", *spec.action)])
        self.assertFalse(stale.visible)
        self.assertFalse(report["reused_window"])
        self.assertTrue(report["visible"])

    async def test_hidden_physics_window_with_live_model_is_reused(self):
        spec = INSPECTORS["physics_inspector"]
        self.services.enabled.add(spec.extension)
        self.services.authoring_enabled = True
        window = SimpleNamespace(title="Physics Inspector: /World/Body###PhysicsInspector2", visible=False, _model_inspector=object())
        self.services.windows[window.title] = window
        report = await open_inspector(self.runtime, "physics_inspector", self.services)
        self.assertEqual(self.services.calls, [])
        self.assertTrue(report["reused_window"])
        self.assertTrue(window.visible)

    async def test_extension_startup_window_is_not_opened_twice(self):
        spec = INSPECTORS["physics_inspector"]
        enable = self.services.enable

        def startup(name, enabled):
            result = enable(name, enabled)
            window = SimpleNamespace(title="Physics Inspector: ###PhysicsInspector1", visible=True, _model_inspector=object())
            self.services.windows[window.title] = window
            return result

        self.services.manager.set_extension_enabled_immediate = startup
        report = await open_inspector(self.runtime, "physics_inspector", self.services)
        self.assertEqual(self.services.calls, [("enable", spec.extension, True)])
        self.assertTrue(report["reused_window"])
        self.assertTrue(report["visible"])
        self.assertFalse(report["enabled_before"])

    async def test_dead_recorder_window_uses_owner_recreation_before_reporting_success(self):
        spec = INSPECTORS["recorder"]
        self.services.enabled.add(spec.extension)
        stale = SimpleNamespace(title=spec.title, visible=False, _recorder=None)
        self.services.windows[spec.title] = stale
        report = await open_inspector(self.runtime, "recorder", self.services)
        self.assertEqual(self.services.calls, [("show", spec.title, True)])
        self.assertFalse(report["reused_window"])
        self.assertTrue(report["visibility_verified"])
        self.assertFalse(stale.visible)
        self.assertIsNot(self.services.windows[spec.title], stale)
        self.assertIsNotNone(self.services.windows[spec.title]._recorder)

    async def test_hidden_recorder_owner_finishes_cleanup_before_replacement(self):
        spec = INSPECTORS["recorder"]
        self.services.enabled.add(spec.extension)
        old = SimpleNamespace(title=spec.title, visible=False, _recorder=object())
        self.services.windows[spec.title] = old
        next_update = self.services.next_update
        show = self.services.show

        async def cleanup():
            if old._recorder is not None:
                old._recorder = None
            await next_update()

        def checked_show(title, visible):
            self.assertIsNone(old._recorder)
            return show(title, visible)

        self.services.next_update = cleanup
        self.services.workspace.show_window = checked_show
        report = await open_inspector(self.runtime, "recorder", self.services)
        self.assertFalse(report["reused_window"])
        self.assertTrue(report["visible"])
        self.assertFalse(old.visible)

    async def test_visible_recorder_is_reused_without_replacing_its_model(self):
        spec = INSPECTORS["recorder"]
        self.services.enabled.add(spec.extension)
        model = object()
        window = SimpleNamespace(title=spec.title, visible=True, _recorder=model)
        self.services.windows[spec.title] = window
        report = await open_inspector(self.runtime, "recorder", self.services)
        self.assertEqual(self.services.calls, [])
        self.assertTrue(report["reused_window"])
        self.assertIs(window._recorder, model)

    async def test_recorder_hidden_after_open_cannot_report_success(self):
        spec = INSPECTORS["recorder"]
        self.services.enabled.add(spec.extension)
        next_update = self.services.next_update

        async def hide():
            await next_update()
            if spec.title in self.services.windows:
                self.services.windows[spec.title].visible = False

        self.services.next_update = hide
        with patch.dict(os.environ, {"OBS_INSPECTOR_WINDOW_STALL_S": "3"}), self.assertRaisesRegex(RuntimeError, "stably visible"):
            await open_inspector(self.runtime, "recorder", self.services, clock=lambda: float(self.services.tick))
        self.assertFalse(any(event == "inspector.ready" for event, _ in self.events))

    async def test_recorder_pending_cleanup_stalls_without_creating_a_second_owner(self):
        spec = INSPECTORS["recorder"]
        self.services.enabled.add(spec.extension)
        old = SimpleNamespace(title=spec.title, visible=False, _recorder=object())
        self.services.windows[spec.title] = old
        with patch.dict(os.environ, {"OBS_INSPECTOR_WINDOW_STALL_S": "2"}), self.assertRaisesRegex(RuntimeError, "hidden owner"):
            await open_inspector(self.runtime, "recorder", self.services, clock=lambda: float(self.services.tick))
        self.assertEqual(self.services.calls, [])
        self.assertFalse(old.visible)
        self.assertIsNotNone(old._recorder)

    def test_stage_report_counts_real_schema_and_semantics_names_without_writes(self):
        def prim(schemas, names):
            return SimpleNamespace(GetAppliedSchemas=lambda: schemas, GetAttributes=lambda: [SimpleNamespace(GetName=lambda name=name: name) for name in names])

        stage = SimpleNamespace(
            Traverse=lambda: iter(
                (
                    prim(["PhysicsRigidBodyAPI"], ["semantic:class"]),
                    prim(["PhysicsCollisionAPI", "PhysxCollisionAPI"], ["semantics:group:semanticData"]),
                    prim([], ["visibility"]),
                )
            )
        )
        report = stage_inspection(stage)
        self.assertEqual(report["prim_count"], 3)
        self.assertEqual(report["physics_prim_count"], 2)
        self.assertEqual(report["semantic_prim_count"], 2)
        self.assertEqual(report["physics_schemas"]["PhysicsRigidBodyAPI"], 1)
        self.assertEqual(report["semantic_attributes"]["semantic:class"], 1)


if __name__ == "__main__":
    unittest.main()
