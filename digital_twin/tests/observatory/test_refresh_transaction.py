"""Exercise the generated refresh transaction without a native renderer."""

import ast
import hashlib
import inspect
import io
import json
import os
import runpy
import sys
import tempfile
import threading
import types
import unittest
from concurrent.futures import Future
from pathlib import Path
from types import MappingProxyType, SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np
from pxr import Sdf, Usd

STUDY = Path(__file__).resolve().parents[2]
from run_native import (
    pending_terrain_preparations,
    refresh_annotations_source,
    refresh_controls_source,
    refresh_inspectors_source,
    refresh_integrity_source,
    refresh_navigation_source,
    refresh_ocean_source,
    refresh_route_reporting_source,
    refresh_source,
    refresh_tour_source,
    refresh_visibility_source,
    validation_script_source,
    visibility_method_code,
    visibility_method_sources,
)


class NativeScriptSourceTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.path = Path(self.temporary.name) / "validation.py"

    def test_exact_bytes_survive_source_change_and_future_imports(self):
        raw = (
            '"""Époch check."""\r\nfrom __future__ import annotations\r\ndef sample(value: UnknownType):return value\r\nresult=sample("accepted")\r\n'.encode()
        )
        self.path.write_bytes(raw)
        code = validation_script_source(self.path)
        self.path.write_text('raise RuntimeError("changed after dispatch")\n')
        namespace = {}
        exec(code, namespace)
        source = namespace["observatory_validation_source"]
        self.assertEqual(source, {"path": str(self.path.resolve()), "sha256": hashlib.sha256(raw).hexdigest(), "text": raw.decode("utf-8")})
        self.assertEqual(namespace["result"], "accepted")
        self.assertEqual(namespace["sample"].__annotations__, {"value": "UnknownType"})
        self.assertEqual(namespace["sample"].__code__.co_filename, str(self.path))

    def test_invalid_script_rejected_before_dispatch(self):
        self.path.write_text("def invalid syntax\n")
        with self.assertRaises(SyntaxError):
            validation_script_source(self.path)

    def invoke(self, args):
        control = types.ModuleType("control")
        control.call = Mock(side_effect=[{"runtime_created": True}, {"status": "success"}])
        with (
            patch.dict(sys.modules, {"control": control}),
            patch.object(sys, "argv", ["run_native.py", "--connection", "unused.json", *args]),
            patch("builtins.print"),
        ):
            runpy.run_path(str(STUDY / "tools/observatory/run_native.py"), run_name="__main__")
        return control.call

    def test_main_script_injects_only_original_payload_before_execution(self):
        raw = b"result = observatory_validation_positive_only\n"
        self.path.write_bytes(raw)
        prefix = self.path.with_name("prefix.py")
        prefix.write_text('prefix_value="separate"\n')
        calls = self.invoke(["--positive-only", "--prefix", str(prefix), str(self.path)])
        namespace = {}
        exec(calls.call_args.args[2]["code"], namespace)
        self.assertEqual(namespace["observatory_validation_source"]["text"], raw.decode())
        self.assertTrue(namespace["result"])
        self.assertEqual(namespace["prefix_value"], "separate")

    def test_refresh_excludes_script_provenance_and_conflicts_fail_before_connector(self):
        calls = self.invoke(["--refresh-inspectors"])
        self.assertNotIn("observatory_validation_source=", calls.call_args.args[2]["code"])
        for conflict in ("--refresh-controls", "--prepare-headless", "script.py", "--positive-only"):
            control = types.ModuleType("control")
            control.call = Mock()
            args = ["run_native.py", "--connection", "unused.json", "--refresh-inspectors", conflict]
            if conflict == "--prepare-headless":
                args.append("unused.json")
            with (
                self.subTest(conflict=conflict),
                patch.dict(sys.modules, {"control": control}),
                patch.object(sys, "argv", args),
                patch.object(sys, "stderr", io.StringIO()),
                self.assertRaises(SystemExit) as caught,
            ):
                runpy.run_path(str(STUDY / "tools/observatory/run_native.py"), run_name="__main__")
            self.assertEqual(caught.exception.code, 2)
            control.call.assert_not_called()

    def test_visibility_refresh_is_explicit_and_excludes_other_mutation_modes(self):
        calls = self.invoke(["--refresh-visibility"])
        self.assertIn("observatory-visibility-refresh-v1", calls.call_args.args[2]["code"])
        self.assertNotIn("observatory_validation_source=", calls.call_args.args[2]["code"])
        for conflict in ("--refresh-inspectors", "--refresh-controls", "--refresh", "--positive-only", "script.py"):
            control = types.ModuleType("control")
            control.call = Mock()
            with (
                self.subTest(conflict=conflict),
                patch.dict(sys.modules, {"control": control}),
                patch.object(sys, "argv", ["run_native.py", "--connection", "unused.json", "--refresh-visibility", conflict]),
                patch.object(sys, "stderr", io.StringIO()),
                self.assertRaises(SystemExit) as caught,
            ):
                runpy.run_path(str(STUDY / "tools/observatory/run_native.py"), run_name="__main__")
            self.assertEqual(caught.exception.code, 2)
            control.call.assert_not_called()


class TourRefreshTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        root = Path(self.temporary.name)
        self.before = root / "before"
        self.after = root / "after"
        self.before.mkdir()
        self.after.mkdir()
        baseline = {
            "calibration_state": 'class CalibrationState:\n    def restore(self):return "retained"\n',
            "tour": 'class GuidedTour:\n    def state(self):return "predecessor"\n',
        }
        self.modules = {
            name: types.ModuleType(name)
            for name in ("observatory", "observatory.runtime", "observatory.common", "observatory.calibration_state", "observatory.tour")
        }
        package = self.modules["observatory"]
        package.__path__ = []
        for name, text in baseline.items():
            (self.before / (name + ".py")).write_text(text)
            module = self.modules["observatory." + name]
            module.__package__ = "observatory"
            exec(compile(text, "retained.py", "exec", dont_inherit=True), module.__dict__)
            setattr(package, name, module)
        (self.after / "calibration_state.py").write_text(baseline["calibration_state"] + 'class DarkSkyChapter:\n    def state(self):return "calibrated"\n')
        (self.after / "tour.py").write_text(
            "from .calibration_state import DarkSkyChapter\nclass GuidedTour:\n    def state(self):return DarkSkyChapter().state()\n"
        )

        class Runtime:
            def identity(self):
                return {"pid": 1}

        r = Runtime()
        Runtime.active_instance = r
        self.runtime = r
        self.modules["observatory.runtime"].Runtime = Runtime
        r.root = root
        r.session = "fixture"
        r.stage_path = "fixture.usdc"
        r.runtime_error = None
        r.sub = object()
        r.playing = False
        r.rate = 1.0
        r.physics = SimpleNamespace(future=None, provider=object())
        r.encounter = SimpleNamespace(busy=False, packet=object(), service=object(), pool=object())
        r.snapshot = MappingProxyType({"et": 10.0})
        r.recorder = SimpleNamespace(busy=False)
        r.recording = SimpleNamespace(active=False)
        r.terrain = SimpleNamespace()
        r.camera_adapter = object()
        r.timeline = object()
        r.transport = object()
        r.actions = {"tour": object()}
        r.transition = r.flyover = r.tour = r.capture_hold = None
        r.capture_tasks = set()
        r.activity = SimpleNamespace(emit=Mock())
        r.camera_op = SimpleNamespace(Get=lambda: "retained")
        r.eye = np.zeros(3)
        r.target = np.ones(3)
        r.rotation = np.eye(3)
        r.focus = "Sun"
        r.preset = "body"
        r.frame = "heliocentric"
        r.camera_owned = True
        r.follow_enabled = False
        r.stage = Usd.Stage.CreateInMemory()
        r.stage.DefinePrim("/Retained")
        from observatory.common import atomic_json

        self.modules["observatory.common"].atomic_json = atomic_json
        self.modules["observatory.common"].utc = lambda: "fixture"

    def execute(self):
        code = refresh_tour_source(self.before, self.after, getattr(self, "control_predecessor", None))
        with patch.dict(sys.modules, self.modules), patch("builtins.print"):
            try:
                exec(code, {})
            finally:
                self.observed = {name: sys.modules.get("observatory." + name) for name in ("calibration_state", "tour")}

    def record(self):
        return json.loads(max((self.runtime.root / "logs/fixture/refreshes").glob("*/result.json"), key=lambda path: path.stat().st_mtime_ns).read_text())

    def test_additive_owner_and_tour_adopt_without_scene_or_live_owner_change(self):
        before = dict(self.runtime.__dict__)
        self.execute()
        record = self.record()
        self.assertEqual(record["status"], "adopted")
        for name, value in before.items():
            self.assertIs(getattr(self.runtime, name), value)
        self.assertEqual(record["stage_layer_sha256_before"], record["stage_layer_sha256_after"])
        self.assertFalse(record["ui_rebuilt"])
        self.assertEqual(record["window_actions"], [])
        self.assertEqual(self.observed["tour"].GuidedTour().state(), "calibrated")
        self.assertIsNot(self.observed["calibration_state"], self.modules["observatory.calibration_state"])
        self.assertEqual(self.modules["observatory.calibration_state"].CalibrationState().restore(), "retained")

    def test_pending_or_moving_owners_reject_before_replacement(self):
        for name, value in [("playing", True), ("tour", object()), ("transition", object()), ("capture_tasks", {Future()})]:
            with self.subTest(name=name), patch.object(self.runtime, name, value), self.assertRaisesRegex(RuntimeError, "settled|settle"):
                self.execute()
            self.assertIs(self.observed["tour"], self.modules["observatory.tour"])

    def test_previously_unloaded_helper_can_be_added_and_failure_removes_it(self):
        self.modules.pop("observatory.calibration_state")
        delattr(self.modules["observatory"], "calibration_state")
        with patch.dict(sys.modules, {"observatory.calibration_state": None}):
            self.execute()
            self.assertEqual(self.record()["status"], "adopted")
            self.assertEqual(self.observed["tour"].GuidedTour().state(), "calibrated")
        delattr(self.modules["observatory"], "calibration_state")
        self.modules["observatory"].tour = self.modules["observatory.tour"]
        (self.after / "tour.py").write_text('raise RuntimeError("candidate import failed")\n')
        with patch.dict(sys.modules, {"observatory.calibration_state": None}), self.assertRaisesRegex(RuntimeError, "candidate import failed"):
            self.execute()
        self.assertIsNone(self.observed["calibration_state"])
        self.assertFalse(hasattr(self.modules["observatory"], "calibration_state"))

    def test_unknown_loaded_predecessor_rejected(self):
        exec('def changed(self):return "unreviewed"', self.modules["observatory.tour"].__dict__)
        self.modules["observatory.tour"].GuidedTour.state = self.modules["observatory.tour"].changed
        with self.assertRaisesRegex(RuntimeError, "unknown loaded predecessor"):
            self.execute()

    def test_changed_calibration_owner_rejected_and_modules_restored(self):
        path = self.after / "calibration_state.py"
        path.write_text(path.read_text().replace('"retained"', '"changed"'))
        with self.assertRaisesRegex(RuntimeError, "existing calibration owner changed"):
            self.execute()
        self.assertEqual(self.record()["status"], "rolled_back")
        self.assertIs(self.observed["calibration_state"], self.modules["observatory.calibration_state"])
        self.assertIs(self.observed["tour"], self.modules["observatory.tour"])

    def test_failed_candidate_import_restores_both_module_and_package_bindings(self):
        (self.after / "tour.py").write_text('raise RuntimeError("candidate import failed")\n')
        with self.assertRaisesRegex(RuntimeError, "candidate import failed"):
            self.execute()
        for name in self.observed:
            self.assertIs(self.observed[name], self.modules["observatory." + name])
            self.assertIs(getattr(self.modules["observatory"], name), self.modules["observatory." + name])
        self.assertFalse(hasattr(self.runtime, "live_tour_refresh"))

    def test_receipt_and_emit_failure_restore_previous_identity_and_bindings(self):
        previous = {"receipt": "retained identity"}
        self.runtime.live_tour_refresh = previous
        original = self.modules["observatory.common"].atomic_json
        for failure in ("write", "emit"):

            def write(path, data):
                if failure == "write" and data.get("status") == "adopted":
                    raise OSError("adopted receipt failed")
                return original(path, data)

            with (
                self.subTest(failure=failure),
                patch.object(self.modules["observatory.common"], "atomic_json", write),
                patch.object(self.runtime.activity, "emit", Mock(side_effect=RuntimeError("emit failed")) if failure == "emit" else Mock()),
                self.assertRaises((OSError, RuntimeError)),
            ):
                self.execute()
            self.assertIs(self.runtime.live_tour_refresh, previous)
            self.assertEqual(self.record()["status"], "rolled_back")
            for name in self.observed:
                self.assertIs(self.observed[name], self.modules["observatory." + name])
                self.assertIs(getattr(self.modules["observatory"], name), self.modules["observatory." + name])

    def controls(self):
        self.control_predecessor = self.before
        source = {
            "runtime": 'class Runtime:\n    def dispatch(self,action,source="mcp",**params):return "old dispatch"\n    def set_tour(self,running,start_index=0):return "old tour"\n',
            "director": 'def control_status(runtime,action,params):return "old status"\n',
        }
        for name, text in source.items():
            (self.before / (name + ".py")).write_text(text)
            (self.after / (name + ".py")).write_text(text.replace("old ", "new "))
            namespace = {"__name__": "observatory." + name}
            exec(compile(text, "retained_controls.py", "exec", dont_inherit=True), namespace)
            if name == "runtime":
                for method in ("dispatch", "set_tour"):
                    setattr(type(self.runtime), method, getattr(namespace["Runtime"], method))
            else:
                module = types.ModuleType("observatory.director")
                module.control_status = namespace["control_status"]
                self.modules[module.__name__] = module
        self.runtime.actions["tour"] = self.runtime.set_tour
        self.runtime.director_last_context = {"retained": True}

    def test_verified_controls_replace_only_selected_methods_and_action(self):
        self.controls()
        old_action = self.runtime.actions["tour"]
        self.runtime.actions["retained"] = object()
        retained = self.runtime.actions["retained"]
        self.execute()
        self.assertEqual(self.runtime.dispatch("tour"), "new dispatch")
        self.assertEqual(self.runtime.set_tour(True), "new tour")
        self.assertEqual(self.modules["observatory.director"].control_status(None, None, None), "new status")
        self.assertIs(self.runtime.actions["retained"], retained)
        self.assertIsNot(self.runtime.actions["tour"], old_action)
        self.assertIs(self.runtime.actions["tour"].__func__, self.runtime.set_tour.__func__)
        self.assertIsNone(self.runtime.director_last_context)
        self.assertEqual(set(self.record()["control_predecessor_signatures"]), {"runtime.dispatch", "runtime.set_tour", "director.control_status"})

    def test_control_commit_failure_restores_original_methods_and_action(self):
        self.controls()
        context = self.runtime.director_last_context
        old_action = self.runtime.actions["tour"]
        dispatch = type(self.runtime).dispatch
        status = self.modules["observatory.director"].control_status
        self.runtime.activity.emit.side_effect = RuntimeError("receipt announcement failed")
        with self.assertRaisesRegex(RuntimeError, "announcement"):
            self.execute()
        self.assertIs(self.runtime.director_last_context, context)
        self.assertIs(type(self.runtime).dispatch, dispatch)
        self.assertIs(self.runtime.actions["tour"], old_action)
        self.assertIs(self.modules["observatory.director"].control_status, status)
        self.assertEqual(self.record()["status"], "rolled_back")

    def test_changed_control_defaults_reject_before_module_change(self):
        self.controls()
        type(self.runtime).dispatch.__defaults__ = ("tour",)
        with self.assertRaisesRegex(RuntimeError, "unknown control defaults"):
            self.execute()
        self.assertIs(self.observed["tour"], self.modules["observatory.tour"])
        self.assertEqual(self.runtime.director_last_context, {"retained": True})

    def test_unknown_control_and_action_binding_reject_before_module_change(self):
        self.controls()
        self.runtime.actions["tour"] = Mock()
        with self.assertRaisesRegex(RuntimeError, "tour action binding"):
            self.execute()
        self.runtime.actions["tour"] = self.runtime.set_tour
        type(self.runtime).dispatch = lambda self, action, source="mcp", **params: "unknown"
        with self.assertRaisesRegex(RuntimeError, "unknown loaded control"):
            self.execute()
        self.assertIs(self.observed["tour"], self.modules["observatory.tour"])

    def test_cli_requires_explicit_predecessor_and_rejects_conflicting_modes(self):
        for args in (
            ["--refresh-tour"],
            ["--tour-predecessor", str(self.before)],
            ["--refresh-tour", "--tour-predecessor", str(self.before), "--refresh-controls"],
        ):
            control = types.ModuleType("control")
            control.call = Mock()
            with (
                self.subTest(args=args),
                patch.dict(sys.modules, {"control": control}),
                patch.object(sys, "argv", ["run_native.py", "--connection", "unused.json", *args]),
                patch.object(sys, "stderr", io.StringIO()),
                self.assertRaises(SystemExit) as caught,
            ):
                runpy.run_path(str(STUDY / "tools/observatory/run_native.py"), run_name="__main__")
            self.assertEqual(caught.exception.code, 2)
            control.call.assert_not_called()


class VisibilityRefreshTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)

        class Runtime:
            def identity(self):
                return {"pid": 1}

        r = Runtime()
        Runtime.active_instance = r
        self.runtime = r
        r.root = Path(self.temporary.name)
        r.session = "fixture"
        r.stage_path = "fixture.usdc"
        r.runtime_error = None
        r.sub = object()
        r.playing = False
        r.rate = 1.0
        r.physics = SimpleNamespace(future=None, provider=object())
        r.snapshot = MappingProxyType({"et": 10.0})
        r.capture_hold = None
        r.recorder = SimpleNamespace(busy=False, product=object(), writer=object(), pool=object(), attached=True)
        r.recording = SimpleNamespace(active=False)
        r.transition = None
        r.flyover = None
        r.tour = None
        r.capture_tasks = set()
        r.actions = {"retained": object()}
        r.activity = SimpleNamespace(emit=Mock())
        r.camera_op = SimpleNamespace(Get=lambda: "retained pose")
        r.eye = np.zeros(3)
        r.target = np.ones(3)
        r.rotation = np.eye(3)
        r.camera_owned = True
        r.focus = "VERITAS"
        r.transport = object()
        r.timeline = SimpleNamespace(subscriptions=[object()], command_subscriptions=[object()])
        r.stage = Usd.Stage.CreateInMemory()
        r.stage.DefinePrim("/Retained")
        r.stage.SetEditTarget(r.stage.GetSessionLayer())
        r.stage.OverridePrim("/Retained").CreateAttribute("retained", Sdf.ValueTypeNames.String).Set("material")
        from observatory.common import atomic_json

        self.write = Mock(side_effect=atomic_json)
        self.sources = visibility_method_sources()
        self.modules = {
            name: types.ModuleType(name)
            for name in ("observatory", "observatory.runtime", "observatory.common", "observatory.encounter_runtime", "observatory.terrain_runtime")
        }
        self.modules["observatory"].__path__ = []
        self.modules["observatory.runtime"].Runtime = Runtime
        self.modules["observatory.common"].atomic_json = self.write
        self.modules["observatory.common"].utc = lambda: "fixture"
        self.methods = {}
        self.module_states = {}
        for name, spec in self.sources.items():
            module = self.modules["observatory." + name]
            cls = type(spec["class_name"], (), {})
            setattr(module, spec["class_name"], cls)
            for method, fragments in spec["methods"].items():
                setattr(
                    cls,
                    method,
                    types.FunctionType(
                        visibility_method_code(fragments["predecessor"], "older_source.py", spec["class_name"], method), module.__dict__, method
                    ),
                )
            owner = cls.__new__(cls)
            self.methods[name] = {method: getattr(cls, method) for method in spec["methods"]}
            if name == "encounter_runtime":
                owner.busy = False
                owner.packet = MappingProxyType({"et": 10.0})
                owner.service = object()
                owner.pool = object()
                r.encounter = owner
            else:
                owner.pool = object()
                owner.loaded = {}
                owner.visible = set()
                owner.queue = []
                owner.future = None
                owner.ocean_service = object()
                owner.route_preparation_futures = []
                r.terrain = owner
            self.module_states[name] = dict(module.__dict__)
        self.code = refresh_visibility_source()

    def execute(self):
        with patch.dict(sys.modules, self.modules), patch("builtins.print"):
            exec(self.code, {})

    def record(self):
        return json.loads(max((self.runtime.root / "logs/fixture/refreshes").glob("*/result.json"), key=lambda path: path.stat().st_mtime_ns).read_text())

    def assert_methods_original(self):
        for name, methods in self.methods.items():
            cls = type(self.runtime.encounter if name == "encounter_runtime" else self.runtime.terrain)
            for method, value in methods.items():
                self.assertIs(getattr(cls, method), value)

    def test_adoption_changes_only_three_methods_and_retains_exact_sources(self):
        r = self.runtime
        owners = dict(r.__dict__)
        terrain = dict(r.terrain.__dict__)
        encounter = dict(r.encounter.__dict__)
        self.execute()
        record = self.record()
        self.assertEqual(record["status"], "adopted")
        self.assertEqual(record["stage_layer_sha256_before"], record["stage_layer_sha256_after"])
        for name, owner in owners.items():
            self.assertIs(getattr(r, name), owner)
        self.assertEqual(r.terrain.__dict__, terrain)
        self.assertEqual(r.encounter.__dict__, encounter)
        for name, spec in self.sources.items():
            module = self.modules["observatory." + name]
            self.assertEqual(module.__dict__, self.module_states[name])
            for method in spec["methods"]:
                actual = getattr(getattr(module, spec["class_name"]), method)
                self.assertIs(actual.__globals__, module.__dict__)
                self.assertNotEqual(record["method_fingerprints"][name][method]["predecessor"], record["method_fingerprints"][name][method]["current"])
            retained = record["sources"][name]
            self.assertEqual(Path(retained["path"]).read_text(), spec["source"])
            self.assertEqual(retained["sha256"], hashlib.sha256(spec["source"].encode()).hexdigest())
        self.execute()
        self.assertTrue(all(row["already_current"] for methods in self.record()["method_fingerprints"].values() for row in methods.values()))

    def test_ignores_only_line_and_filename_metadata_in_nested_code(self):
        def relocate(code):
            return code.replace(
                co_filename="elsewhere.py",
                co_firstlineno=400,
                co_linetable=b"",
                co_consts=tuple(relocate(item) if isinstance(item, types.CodeType) else item for item in code.co_consts),
            )

        for methods in self.methods.values():
            for function in methods.values():
                function.__code__ = relocate(function.__code__)
        self.execute()
        self.assertEqual(self.record()["status"], "adopted")

    def test_documented_compiler_feature_flags_are_preserved_and_checked(self):
        import __future__

        flag = __future__.annotations.compiler_flag
        for name, methods in self.methods.items():
            spec = self.sources[name]
            for method, function in methods.items():
                function.__code__ = visibility_method_code(spec["methods"][method]["predecessor"], spec["path"], spec["class_name"], method, flags=flag)
        self.execute()
        record = self.record()
        self.assertTrue(all(row["compiler_feature_flags"] == flag for rows in record["method_fingerprints"].values() for row in rows.values()))
        for name, methods in self.methods.items():
            cls = type(self.runtime.encounter if name == "encounter_runtime" else self.runtime.terrain)
            for method in methods:
                self.assertTrue(getattr(cls, method).__code__.co_flags & flag)

    def test_retained_native_predecessors_match_exact_source_compilation(self):
        path = os.environ.get("OBS_VISIBILITY_PREDECESSOR_INPUTS")
        if not path:
            self.skipTest("retained native structural receipt is not configured")
        record = json.loads(Path(path).read_text())

        def fields(code):
            def convert(value):
                if isinstance(value, types.CodeType):
                    return fields(value)
                if isinstance(value, bytes):
                    return {"bytes": value.hex()}
                if isinstance(value, (tuple, frozenset)):
                    return [convert(part) for part in value]
                if value is None or isinstance(value, (str, int, bool, float)):
                    return value
                return repr(value)

            return {
                name: convert(getattr(code, name))
                for name in (
                    "co_argcount",
                    "co_posonlyargcount",
                    "co_kwonlyargcount",
                    "co_nlocals",
                    "co_stacksize",
                    "co_flags",
                    "co_code",
                    "co_consts",
                    "co_names",
                    "co_varnames",
                    "co_freevars",
                    "co_cellvars",
                    "co_name",
                    "co_qualname",
                    "co_exceptiontable",
                )
            }

        def remove_metadata(value):
            if isinstance(value, dict):
                return {name: remove_metadata(item) for name, item in value.items() if name not in ("co_filename", "co_firstlineno")}
            if isinstance(value, list):
                return [remove_metadata(item) for item in value]
            return value

        import __future__

        mask = 0
        for feature in __future__.all_feature_names:
            mask |= getattr(__future__, feature).compiler_flag
        for name, spec in self.sources.items():
            for method, fragments in spec["methods"].items():
                actual = record["methods"][name + "." + method]["actual"]
                expected = visibility_method_code(fragments["predecessor"], spec["path"], spec["class_name"], method, flags=actual["co_flags"] & mask)
                with self.subTest(method=name + "." + method):
                    self.assertEqual(fields(expected), remove_metadata(actual))

    def test_module_statements_are_compiled_but_never_executed(self):
        original = Path.read_text
        paths = {Path(spec["path"]) for spec in self.sources.values()}

        def source(path, *args, **kwargs):
            text = original(path, *args, **kwargs)
            return text + '\nraise RuntimeError("whole module executed")\n' if path in paths else text

        with patch.object(Path, "read_text", source):
            self.code = refresh_visibility_source()
        self.execute()
        self.assertEqual(self.record()["status"], "adopted")

    def test_unknown_predecessor_rejected_before_any_adoption(self):
        function = self.methods["terrain_runtime"]["author"]
        code = function.__code__
        constants = list(code.co_consts)
        index = next(i for i, value in enumerate(constants) if isinstance(value, str) and value == "/Tile")
        constants[index] = "/Unreviewed"
        function.__code__ = code.replace(co_consts=tuple(constants))
        with self.assertRaisesRegex(RuntimeError, "unknown loaded predecessor"):
            self.execute()
        self.assert_methods_original()
        self.write.assert_not_called()

    def test_nested_code_changes_are_not_ignored(self):
        function = self.methods["terrain_runtime"]["update"]
        code = function.__code__
        constants = list(code.co_consts)
        index = next(i for i, value in enumerate(constants) if isinstance(value, types.CodeType))
        constants[index] = constants[index].replace(co_name="changed_nested_computation")
        function.__code__ = code.replace(co_consts=tuple(constants))
        with self.assertRaisesRegex(RuntimeError, "unknown loaded predecessor"):
            self.execute()
        self.assert_methods_original()
        self.write.assert_not_called()

    def test_rollback_restores_all_methods_and_prior_identity(self):
        r = self.runtime
        previous = {"receipt": "previous"}
        r.live_visibility_refresh = previous
        r.activity.emit.side_effect = RuntimeError("activity failed")
        with self.assertRaisesRegex(RuntimeError, "activity failed"):
            self.execute()
        self.assert_methods_original()
        self.assertIs(r.live_visibility_refresh, previous)
        self.assertEqual(self.record()["status"], "rolled_back")

    def test_receipt_failure_rolls_back_before_claiming_adoption(self):
        original = self.write.side_effect

        def write(path, data):
            if data["status"] == "adopted":
                raise OSError("receipt failed")
            return original(path, data)

        self.write.side_effect = write
        with self.assertRaisesRegex(OSError, "receipt failed"):
            self.execute()
        self.assert_methods_original()
        self.assertNotIn("live_visibility_refresh", self.runtime.__dict__)
        self.assertEqual(self.record()["status"], "rolled_back")

    def test_owned_work_and_instance_overrides_are_rejected(self):
        r = self.runtime
        for owner, name, value in (
            (r, "playing", True),
            (r.physics, "future", Future()),
            (r.encounter, "busy", True),
            (r, "capture_hold", True),
            (r.recorder, "busy", True),
            (r.recording, "active", True),
            (r, "transition", True),
            (r, "capture_tasks", {Future()}),
            (r.terrain, "future", Future()),
            (r.terrain, "coastal_future", Future()),
            (r.terrain, "ocean_init", Future()),
            (r.terrain, "ocean_future", Future()),
            (r.terrain, "ocean_request", {"future": Future()}),
            (r.terrain, "ocean_apply_queue", ["tile"]),
            (r.terrain, "route_preparation_futures", [Future()]),
            (r, "tour", SimpleNamespace(running=True)),
            (r, "flyover", SimpleNamespace(running=True)),
        ):
            missing = object()
            before = getattr(owner, name, missing)
            setattr(owner, name, value)
            with self.subTest(name=name), self.assertRaisesRegex(RuntimeError, "requires"):
                self.execute()
            if before is missing:
                delattr(owner, name)
            else:
                setattr(owner, name, before)
        r.encounter.render = Mock()
        with self.assertRaisesRegex(RuntimeError, "instance-owned override"):
            self.execute()
        self.assert_methods_original()
        self.write.assert_not_called()


class InspectorRefreshTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)

        class Runtime:
            def identity(self):
                return {"pid": 1}

            def dispatch(self, *args, **kwargs):
                return {"status": "old"}

            def inspect(self, *args, **kwargs):
                return "old inspector"

            def transport_status(self):
                return "old transport"

        r = Runtime()
        Runtime.active_instance = r
        self.runtime = r
        r.root = Path(self.temporary.name)
        r.session = "fixture"
        r.stage_path = "fixture.usdc"
        r.runtime_error = None
        r.sub = object()
        r.playing = False
        r.rate = 1.0
        r.physics = SimpleNamespace(future=None, provider=object())
        r.encounter = SimpleNamespace(busy=False, packet=MappingProxyType({"et": 10.0}), service=object(), pool=object())
        r.snapshot = MappingProxyType({"et": 10.0})
        r.capture_hold = None
        r.recorder = SimpleNamespace(busy=False, product=object(), writer=object(), pool=object(), attached=True)
        r.recording = SimpleNamespace(active=False)
        r.terrain = object()
        r.transition = None
        r.flyover = None
        r.tour = None
        r.capture_tasks = set()
        r.camera_op = SimpleNamespace(Get=lambda: "retained pose")
        r.eye = np.zeros(3)
        r.target = np.ones(3)
        r.rotation = np.eye(3)
        r.camera_adapter = object()
        r.camera_owned = True
        r.focus = "VERITAS"
        r.frame = "sun_earth_rotating"
        r.preset = "inspector_overview"
        r.follow_enabled = True
        r.actions = {"inspect": r.inspect}
        r.tool_windows = {"physics_inspector": object()}
        r.transport = SimpleNamespace(effective_playing=False, epoch=10.0, reset_epoch=10.0)
        r.activity = SimpleNamespace(emit=Mock())
        r.make_ui = Mock()
        from test_transport import TimelineFixture

        from observatory.transport import KitTimeline

        class Timeline(KitTimeline):
            def toolbar_command(self, action):
                return "old toolbar"

        native = TimelineFixture()
        events = SimpleNamespace(**{"GLOBAL_EVENT_" + name: name for name in ("PLAY", "PAUSE", "STOP", "CURRENT_TIME_TICKED")})
        self.callbacks = {}
        commands = SimpleNamespace(
            PRE_DO_CALLBACK="pre_do", register_callback=lambda name, kind, fn: self.callbacks.setdefault(name, fn), unregister_callback=Mock()
        )
        r.timeline = Timeline(r, native, native, events, commands)
        self.toolbar_before = Timeline.toolbar_command
        self.runtime_methods_before = {name: getattr(Runtime, name) for name in ("dispatch", "inspect", "transport_status")}
        r.director_last_context = {"old": True}
        self.context_before = r.director_last_context
        r.stage = Usd.Stage.CreateInMemory()
        r.stage.DefinePrim("/Retained")
        r.stage.SetEditTarget(r.stage.GetSessionLayer())
        r.stage.OverridePrim("/Retained").CreateAttribute("retained", Sdf.ValueTypeNames.String).Set("material")
        from observatory.common import atomic_json, knob

        self.write = Mock(side_effect=atomic_json)
        self.modules = {
            name: types.ModuleType(name)
            for name in (
                "observatory",
                "observatory.runtime",
                "observatory.common",
                "observatory.inspectors",
                "observatory.director",
                "observatory.presentation",
                "observatory.transport",
            )
        }
        self.modules["observatory"].__path__ = []
        self.modules["observatory.runtime"].Runtime = Runtime
        self.modules["observatory.director"].sentinel = "old"
        self.modules["observatory.director"].__package__ = "observatory"
        self.director_before = dict(self.modules["observatory.director"].__dict__)
        presentation = self.modules["observatory.presentation"]
        presentation.action_status = lambda value: ""
        presentation.encounter_status = lambda *args: ""
        # the director source imports the whole presentation policy surface; the fixture mirrors that contract
        presentation.control_help = lambda action, params: ""
        presentation.title_label = lambda label: label
        presentation.button_style = lambda *args, **kwargs: {}
        presentation.selected_control = lambda *args, **kwargs: None
        presentation.presentation_palette = lambda *args, **kwargs: {}
        presentation.ui_color = lambda *args, **kwargs: 0
        presentation.actuator_status = lambda *args: ""
        self.modules["observatory.transport"].KitTimeline = Timeline
        self.modules["observatory.common"].atomic_json = self.write
        self.modules["observatory.common"].utc = lambda: "fixture"
        self.modules["observatory.common"].knob = knob
        self.modules["observatory.director"].__package__ = "observatory"
        module = self.modules["observatory.inspectors"]
        module.__file__ = "old.py"
        module.find_window = lambda workspace, spec: workspace.get_windows()[0]
        self.modules["observatory"].inspectors = module
        self.saved = dict(module.__dict__)
        self.source = (STUDY / "src/observatory/inspectors.py").read_text()
        self.make_code()

    def make_code(self):
        read = Path.read_text

        def source(path, *args, **kwargs):
            return self.source if path == STUDY / "src/observatory/inspectors.py" else read(path, *args, **kwargs)

        with patch.object(Path, "read_text", source):
            self.code = refresh_inspectors_source()

    def execute(self):
        with patch.dict(sys.modules, self.modules):
            exec(self.code, {})

    def record(self):
        return json.loads(next((self.runtime.root / "logs/fixture/refreshes").glob("*/result.json")).read_text())

    def test_refresh_loads_stale_window_fix_without_ui_or_owner_actions(self):
        r = self.runtime
        owners = {
            name: getattr(r, name)
            for name in ("physics", "encounter", "snapshot", "recorder", "terrain", "transport", "timeline", "camera_op", "sub", "actions", "tool_windows")
        }
        packet = r.encounter.packet
        layers = [layer.ExportToString() for layer in (r.stage.GetRootLayer(), r.stage.GetSessionLayer())]
        self.execute()
        for name, value in owners.items():
            self.assertIs(getattr(r, name), value)
        self.assertIs(r.encounter.packet, packet)
        r.make_ui.assert_not_called()
        self.assertFalse(r.playing)
        self.assertEqual(r.camera_op.Get(), "retained pose")
        self.assertEqual(layers, [layer.ExportToString() for layer in (r.stage.GetRootLayer(), r.stage.GetSessionLayer())])
        module = self.modules["observatory.inspectors"]
        stale = SimpleNamespace(title="Physics Inspector: dead", _model_inspector=None)
        live = SimpleNamespace(title="Physics Inspector: live", _model_inspector=object())
        workspace = SimpleNamespace(get_windows=lambda: [stale, live])
        self.assertIs(module.find_window(workspace, module.INSPECTORS["physics_inspector"]), live)
        record = self.record()
        self.assertEqual(record["status"], "adopted")
        self.assertEqual(record["stage_layer_sha256_before"], record["stage_layer_sha256_after"])
        self.assertEqual(record["source_sha256"], hashlib.sha256(Path(record["retained_source"]).read_bytes()).hexdigest())
        self.assertEqual(module.__file__, str(STUDY / "src/observatory/inspectors.py"))
        self.assertEqual(r.live_inspectors_refresh["sha256"], hashlib.sha256(Path(r.live_inspectors_refresh["receipt"]).read_bytes()).hexdigest())
        self.assertFalse(record["ui_rebuilt"])
        self.assertFalse(record["inspector_action_invoked"])

    def test_existing_registered_callback_uses_new_guard_without_subscription_replacement(self):
        r = self.runtime
        callback = self.callbacks["ToolbarPlayButtonClicked"]
        subscriptions = r.timeline.command_subscriptions
        self.assertEqual(callback({}), "old toolbar")
        self.execute()
        r.dispatch = Mock(return_value={"status": "error", "message": "Physics Inspector is authoring"})
        with self.assertRaisesRegex(RuntimeError, "before timeline mutation"):
            callback({})
        r.dispatch.assert_called_once_with("play", source="isaac_toolbar")
        self.assertIs(r.timeline.command_subscriptions, subscriptions)
        self.assertIs(self.callbacks["ToolbarPlayButtonClicked"], callback)
        self.assertFalse(r.timeline.timeline.is_playing())
        self.assertIsNone(r.director_last_context)
        self.assertIs(r.actions["inspect"].__func__, type(r).inspect)

    def test_commit_failure_restores_prerequisites_callbacks_and_director_cache(self):
        r = self.runtime
        callback = self.callbacks["ToolbarPlayButtonClicked"]
        r.activity.emit.side_effect = RuntimeError("commit rejected")
        with self.assertRaisesRegex(RuntimeError, "commit rejected"):
            self.execute()
        self.assertEqual(callback({}), "old toolbar")
        self.assertIs(type(r.timeline).toolbar_command, self.toolbar_before)
        for name, value in self.runtime_methods_before.items():
            self.assertIs(getattr(type(r), name), value)
        self.assertIs(r.actions["inspect"].__func__, self.runtime_methods_before["inspect"])
        self.assertIs(r.director_last_context, self.context_before)
        self.assertEqual(self.modules["observatory.director"].__dict__, self.director_before)

    def test_running_or_unhealthy_owners_reject_before_mutation(self):
        r = self.runtime
        cases = (
            (r, "playing", True),
            (r, "runtime_error", "failed"),
            (r, "sub", None),
            (r.physics, "future", Future()),
            (r.encounter, "busy", True),
            (r, "capture_hold", True),
            (r.recorder, "busy", True),
            (r.recording, "active", True),
            (r, "transition", True),
            (r, "capture_tasks", {Future()}),
            (r, "calendar_task", Future()),
            (r, "provider_transition", Future()),
            (r, "reset_task", Future()),
            (r, "encounter_recovery_task", Future()),
            (r, "tour", SimpleNamespace(future=Future())),
            (r, "flyover", SimpleNamespace(running=True)),
        )
        for owner, name, value in cases:
            missing = object()
            before = getattr(owner, name, missing)
            setattr(owner, name, value)
            with self.subTest(name=name), self.assertRaisesRegex(RuntimeError, "requires"):
                self.execute()
            if before is missing:
                delattr(owner, name)
            else:
                setattr(owner, name, before)
        self.assertEqual(self.modules["observatory.inspectors"].__dict__, self.saved)
        self.write.assert_not_called()
        r.make_ui.assert_not_called()

    def test_completed_async_work_does_not_block(self):
        done = Future()
        done.set_result(None)
        r = self.runtime
        r.capture_tasks = {done}
        r.tour = SimpleNamespace(future=done)
        r.flyover = SimpleNamespace(running=False)
        r.calendar_task = done
        self.execute()
        self.assertEqual(self.record()["status"], "adopted")

    def test_module_failure_restores_globals_binding_and_previous_identity(self):
        r = self.runtime
        previous = {"receipt": "retained"}
        r.live_inspectors_refresh = previous
        package = self.modules["observatory"]
        module = package.inspectors
        self.source += '\nraise RuntimeError("candidate import failed")\n'
        self.make_code()
        with self.assertRaisesRegex(RuntimeError, "candidate import failed"):
            self.execute()
        self.assertEqual(module.__dict__, self.saved)
        self.assertIs(package.inspectors, module)
        self.assertIs(r.live_inspectors_refresh, previous)
        self.assertEqual(self.record()["status"], "rolled_back")
        self.assertEqual(self.record()["failure"]["message"], "candidate import failed")

    def test_commit_reporting_failures_restore_source_and_mark_rollback(self):
        for failure in ("write", "emit", "print"):
            with self.subTest(failure=failure):
                self.setUp()
                r = self.runtime
                previous = {"receipt": "retained"}
                r.live_inspectors_refresh = previous
                if failure == "emit":
                    r.activity.emit.side_effect = OSError("completion failed")
                if failure == "write":
                    writer = self.write.side_effect

                    def failed(path, row):
                        if row["status"] == "adopted":
                            raise OSError("completion failed")
                        return writer(path, row)

                    self.write.side_effect = failed
                with (
                    patch("builtins.print", side_effect=OSError("completion failed") if failure == "print" else None),
                    self.assertRaisesRegex(OSError, "completion failed"),
                ):
                    self.execute()
                self.assertEqual(self.modules["observatory.inspectors"].__dict__, self.saved)
                self.assertIs(r.live_inspectors_refresh, previous)
                self.assertEqual(self.record()["status"], "rolled_back")
                self.assertEqual(self.record()["failure"]["message"], "completion failed")

    def test_failed_first_import_removes_module_and_package_binding(self):
        del self.modules["observatory.inspectors"]
        del self.modules["observatory"].inspectors
        self.runtime.activity.emit.side_effect = OSError("completion failed")
        with patch.dict(sys.modules, self.modules):
            sys.modules.pop("observatory.inspectors", None)
            with self.assertRaisesRegex(OSError, "completion failed"):
                exec(self.code, {})
            self.assertNotIn("observatory.inspectors", sys.modules)
            self.assertFalse(hasattr(self.modules["observatory"], "inspectors"))
        self.assertFalse(hasattr(self.runtime, "live_inspectors_refresh"))
        self.assertEqual(self.record()["status"], "rolled_back")

    def test_rollback_persistence_failure_preserves_original_error(self):
        self.runtime.activity.emit.side_effect = OSError("completion failed")
        writer = self.write.side_effect

        def failed(path, row):
            if row["status"] == "rolled_back":
                raise RuntimeError("rollback storage failed")
            return writer(path, row)

        self.write.side_effect = failed
        with self.assertRaisesRegex(OSError, "completion failed") as caught:
            self.execute()
        self.assertEqual(self.modules["observatory.inspectors"].__dict__, self.saved)
        self.assertFalse(hasattr(self.runtime, "live_inspectors_refresh"))
        self.assertIn("inspector rollback receipt: RuntimeError: rollback storage failed", caught.exception.__notes__)


class AnnotationRefreshTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)

        class Runtime:
            def identity(self):
                return {"pid": 1}

        class Overlay:
            def update(self):
                pass

        r = Runtime()
        Runtime.active_instance = r
        self.runtime = r
        r.root = Path(self.temporary.name)
        r.session = "fixture"
        r.stage_path = "fixture.usdc"
        r.playing = False
        r.physics = SimpleNamespace(future=None)
        r.encounter = SimpleNamespace(busy=False, packet=object(), service=object())
        r.capture_hold = None
        r.recorder = SimpleNamespace(busy=False)
        r.transition = None
        r.snapshot = object()
        r.camera_op = SimpleNamespace(Get=lambda: "retained pose")
        r.activity = SimpleNamespace(emit=Mock())
        r.overlay = Overlay()
        r.overlay.labels = []
        r.overlay.leaders = []
        r.overlay.lines = []
        r.overlay.coordinate_cache = {"retained": "projection"}
        self.widgets = []
        self.write = Mock(side_effect=lambda path, row: path.write_text(json.dumps(row)))
        self.modules = {
            name: types.ModuleType(name) for name in ("observatory.runtime", "observatory.common", "observatory.overlay", "observatory.orbit_context")
        }
        self.modules["observatory.runtime"].Runtime = Runtime
        self.modules["observatory.common"].atomic_json = self.write
        self.modules["observatory.common"].utc = lambda: "fixture"
        module = self.modules["observatory.overlay"]
        module.__file__ = "retained.py"
        module._widgets = self.widgets
        module._widget = lambda: SimpleNamespace(visible=True)
        self.original = dict(module.__dict__)
        self.previous_class = Overlay
        self.sources = {
            "orbit_context": 'version="candidate"\n',
            "overlay": 'class Overlay:\n    def initialize_contexts(self):\n        a,b,c=_widget(),_widget(),_widget();_widgets.extend((a,b,c));self.labels.append((a,None));self.leaders.append(b);self.lines.append(c);self.coordinate_cache.clear()\n    def update(self):pass\n    def state(self):return {"marker":True}\n',
        }
        self.make_code()

    def make_code(self):
        read = Path.read_text

        def source(path, *args, **kwargs):
            return self.sources[path.stem] if path.parent == STUDY / "src/observatory" and path.stem in self.sources else read(path, *args, **kwargs)

        with patch.object(Path, "read_text", source):
            self.code = refresh_annotations_source()

    def execute(self):
        with patch.dict(sys.modules, self.modules):
            exec(self.code, {})

    def test_success_preserves_physical_and_camera_owners(self):
        r = self.runtime
        physical = r.snapshot
        packet = r.encounter.packet
        worker = r.physics
        service = r.encounter.service
        self.execute()
        self.assertIs(r.snapshot, physical)
        self.assertIs(r.encounter.packet, packet)
        self.assertIs(r.physics, worker)
        self.assertIs(r.encounter.service, service)
        self.assertEqual(r.camera_op.Get(), "retained pose")
        self.assertTrue(all(item.visible for item in self.widgets))
        self.assertTrue(r.live_annotations_refresh)

    def test_active_work_is_rejected_before_mutation(self):
        r = self.runtime
        for owner, key in ((r, "playing"), (r.physics, "future"), (r.encounter, "busy"), (r, "capture_hold"), (r.recorder, "busy"), (r, "transition")):
            before = getattr(owner, key)
            setattr(owner, key, True)
            with self.subTest(key=key), self.assertRaisesRegex(RuntimeError, "paused and settled"):
                self.execute()
            setattr(owner, key, before)
        self.assertEqual(self.widgets, [])
        self.write.assert_not_called()

    def test_commit_failures_remove_added_widgets_and_restore_lists_cache_and_identity(self):
        for failure in ("write", "emit", "print"):
            with self.subTest(failure=failure):
                self.setUp()
                r = self.runtime
                prior = {"receipt": "retained"}
                r.live_annotations_refresh = prior
                if failure != "print":
                    (self.write if failure == "write" else r.activity.emit).side_effect = OSError("commit failed")
                with (
                    patch("builtins.print", side_effect=OSError("commit failed") if failure == "print" else None),
                    self.assertRaisesRegex(OSError, "commit failed"),
                ):
                    self.execute()
                self.assertIs(type(r.overlay), self.previous_class)
                self.assertIs(r.live_annotations_refresh, prior)
                self.assertEqual(r.overlay.labels, [])
                self.assertEqual(r.overlay.leaders, [])
                self.assertEqual(r.overlay.lines, [])
                self.assertEqual(r.overlay.coordinate_cache, {"retained": "projection"})
                self.assertEqual(len(self.widgets), 3)
                self.assertTrue(all(not item.visible for item in self.widgets))
                self.assertEqual(self.modules["observatory.overlay"].__dict__, self.original)
                if failure != "write":
                    receipt = json.loads(next((r.root / "logs/fixture/refreshes").glob("*/result.json")).read_text())
                    self.assertEqual(receipt["status"], "rolled_back")
                    self.assertEqual(receipt["failure"]["message"], "commit failed")

    def test_failed_first_commit_does_not_publish_new_identity(self):
        self.runtime.activity.emit.side_effect = OSError("activity failed")
        with self.assertRaisesRegex(OSError, "activity failed"):
            self.execute()
        self.assertFalse(hasattr(self.runtime, "live_annotations_refresh"))

    def test_redraw_failure_preserves_original_commit_error(self):
        self.runtime.activity.emit.side_effect = OSError("commit failed")
        with patch.object(self.previous_class, "update", side_effect=RuntimeError("redraw failed")):
            with self.assertRaisesRegex(OSError, "commit failed") as caught:
                self.execute()
        self.assertIn("annotation rollback: RuntimeError: redraw failed", caught.exception.__notes__)


def route_helpers():
    path = STUDY / "src/observatory/flyover.py"
    tree = ast.parse(path.read_text())
    nodes = [node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == "retain_preparation"]
    flyover = next(node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == "SurfaceFlyover")
    flyover.body = [node for node in flyover.body if isinstance(node, ast.FunctionDef) and node.name == "cancel"]
    nodes.append(flyover)
    namespace = {"atomic_json": Mock()}
    exec(compile(ast.Module(body=nodes, type_ignores=[]), str(path), "exec"), namespace)
    return namespace


class TerrainFixture:
    def initialize_ocean(self):
        pass


class AdapterFixture:
    installed = True

    def close(self):
        self.installed = False


class RuntimeFixture:
    def state(self):
        return {"stable_physics": True}

    def identity(self):
        return {"pid": 1}

    def make_ui(self):
        pass

    def ensure_camera_adapter(self):
        self.camera_adapter = AdapterFixture()

    def update(self, *args):
        pass

    def initialize_transport(self):
        self.transport = SimpleNamespace(playing=False)
        self.timeline = SimpleNamespace(close=Mock())
        self.rate = 1.0
        if getattr(self, "change_range", False):
            self.stage.SetStartTimeCode(-500.0)
            self.stage.SetEndTimeCode(1500.0)

    def initialize_encounter(self):
        if not hasattr(self, "encounter"):
            self.encounter = SimpleNamespace(active=False, busy=False, pool=SimpleNamespace(shutdown=Mock()))

    def orbit(self, *args, **kwargs):
        pass

    pan = orbit
    set_follow = orbit
    set_ocean = orbit
    set_targets = orbit
    reset = orbit
    set_encounter = orbit
    abort_encounter = orbit
    recover_encounter = orbit
    repair_camera_calibration = orbit


class RouteReportingRefreshTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)

        class Runtime:
            def identity(self):
                return {"pid": 1}

        r = Runtime()
        Runtime.active_instance = r
        r.root = Path(self.temporary.name)
        r.session = "fixture"
        r.stage_path = "fixture.usdc"
        r.runtime_error = None
        r.sub = object()
        r.playing = True
        r.rate = 10.0
        r.physics = SimpleNamespace(future=Future(), provider=object())
        r.physics.future.set_running_or_notify_cancel()
        r.snapshot = MappingProxyType({"et": 10.0, "branch": "retained"})
        r.encounter = SimpleNamespace(busy=True, packet=MappingProxyType({"et": 10.0, "step": 1}), service=object(), pool=object())
        r.capture_hold = None
        r.recorder = SimpleNamespace(busy=False, product=object(), writer=object(), pool=object(), attached=True)
        r.recording = SimpleNamespace(active=False)
        r.terrain = SimpleNamespace(route_preparation_futures=[], pool=object(), factory=object())
        r.transition = None
        r.flyover = None
        r.tour = None
        r.camera_op = SimpleNamespace(Get=lambda: "retained pose")
        r.eye = np.zeros(3)
        r.target = np.ones(3)
        r.rotation = np.eye(3)
        r.camera_adapter = object()
        r.camera_owned = True
        r.focus = "VERITAS"
        r.frame = "sun_earth_rotating"
        r.preset = "inspector_overview"
        r.follow_enabled = True
        r.actions = {}
        r.transport = object()
        r.timeline = object()
        r.activity = SimpleNamespace(emit=Mock())
        r.stage = Usd.Stage.CreateInMemory()
        r.stage.DefinePrim("/Retained")
        r.stage.SetEditTarget(r.stage.GetSessionLayer())
        r.stage.OverridePrim("/Retained").CreateAttribute("retained", Sdf.ValueTypeNames.String).Set("material")
        r.native_encounter_validation_task = Future()
        r.capture_tasks = {r.native_encounter_validation_task}
        self.runtime = r
        self.modules = {
            name: types.ModuleType(name) for name in ("observatory.runtime", "observatory.surface_route", "observatory.flyover", "observatory.common")
        }
        self.modules["observatory.runtime"].Runtime = Runtime
        route = self.modules["observatory.surface_route"]
        route.__file__ = "old/source.py"
        route.SurfaceRoute = type("OldSurfaceRoute", (), {})
        route.prepare_route = lambda: "old"
        flyover = self.modules["observatory.flyover"]
        flyover.SurfaceRoute = route.SurfaceRoute
        flyover.prepare_route = route.prepare_route
        from observatory.common import atomic_json

        self.modules["observatory.common"].atomic_json = atomic_json
        self.modules["observatory.common"].utc = lambda: "fixture-utc"
        self.source = 'class SurfaceRoute:pass\ndef prepare_route():return "new"\n'
        self.saved = dict(route.__dict__)
        self.aliases = (flyover.SurfaceRoute, flyover.prepare_route)
        self.make_code()

    def make_code(self):
        read = Path.read_text

        def source(path, *args, **kwargs):
            return self.source if path == STUDY / "src/observatory/surface_route.py" else read(path, *args, **kwargs)

        with patch.object(Path, "read_text", source):
            self.code = refresh_route_reporting_source()

    def execute(self):
        with patch.dict(sys.modules, self.modules):
            exec(self.code, {})

    def test_live_physics_and_continuation_are_preserved_without_ui_or_scene_change(self):
        r = self.runtime
        owners = {
            name: getattr(r, name)
            for name in (
                "physics",
                "encounter",
                "snapshot",
                "recorder",
                "terrain",
                "transport",
                "timeline",
                "camera_op",
                "sub",
                "native_encounter_validation_task",
            )
        }
        packet = r.encounter.packet
        layers = [layer.ExportToString() for layer in (r.stage.GetRootLayer(), r.stage.GetSessionLayer())]
        self.execute()
        for name, value in owners.items():
            self.assertIs(getattr(r, name), value)
        self.assertIs(r.encounter.packet, packet)
        self.assertTrue(r.physics.future.running())
        self.assertTrue(r.playing)
        self.assertEqual(r.rate, 10.0)
        self.assertEqual(layers, [layer.ExportToString() for layer in (r.stage.GetRootLayer(), r.stage.GetSessionLayer())])
        route = self.modules["observatory.surface_route"]
        flyover = self.modules["observatory.flyover"]
        self.assertIs(flyover.prepare_route, route.prepare_route)
        self.assertIs(flyover.SurfaceRoute, route.SurfaceRoute)
        self.assertEqual(flyover.prepare_route(), "new")
        record = json.loads(Path(r.live_route_reporting_refresh["receipt"]).read_text())
        self.assertEqual(record["status"], "adopted")
        self.assertFalse(record["ui_rebuilt"])
        self.assertFalse(record["scene_reopened"])
        self.assertEqual(record["stage_layer_sha256_before"], record["stage_layer_sha256_after"])
        self.assertEqual(record["source_sha256"], __import__("hashlib").sha256(Path(record["retained_source"]).read_bytes()).hexdigest())
        self.assertEqual(route.__file__, str(STUDY / "src/observatory/surface_route.py"))

    def test_refuses_running_route_even_after_flyover_cancel(self):
        future = Future()
        future.set_running_or_notify_cancel()
        self.runtime.terrain.route_preparation_futures = [future]
        with self.assertRaisesRegex(RuntimeError, "route preparation workers"):
            self.execute()
        self.assertEqual(self.modules["observatory.surface_route"].__dict__, self.saved)
        self.assertFalse((self.runtime.root / "logs").exists())
        self.assertTrue(future.running())

    def test_refuses_active_navigation_capture_and_ownership_changes(self):
        r = self.runtime
        cases = (
            (r, "transition", {"name": "moving"}),
            (r, "flyover", SimpleNamespace(future=Future())),
            (r, "tour", SimpleNamespace(future=Future())),
            (r, "capture_hold", {"held": True}),
            (r.recorder, "busy", True),
            (r.recording, "active", True),
            (r, "calendar_task", Future()),
            (r, "provider_transition", Future()),
            (r, "reset_task", Future()),
            (r, "encounter_recovery_task", Future()),
        )
        for owner, name, value in cases:
            missing = object()
            before = getattr(owner, name, missing)
            setattr(owner, name, value)
            with self.subTest(name=name), self.assertRaisesRegex(RuntimeError, "requires"):
                self.execute()
            if before is missing:
                delattr(owner, name)
            else:
                setattr(owner, name, before)
        self.assertFalse((r.root / "logs").exists())
        self.assertEqual(self.modules["observatory.surface_route"].__dict__, self.saved)

    def test_completed_navigation_and_route_work_do_not_block_refresh(self):
        done = Future()
        done.set_result(None)
        r = self.runtime
        r.flyover = SimpleNamespace(future=done)
        r.tour = SimpleNamespace(running=False)
        r.terrain.route_preparation_futures = [done]
        self.execute()
        self.assertTrue(r.playing)

    def test_module_failure_restores_aliases_globals_and_prior_identity(self):
        r = self.runtime
        previous = {"retained": "receipt"}
        r.live_route_reporting_refresh = previous
        self.source += 'raise RuntimeError("module import failed")\n'
        self.make_code()
        with self.assertRaisesRegex(RuntimeError, "module import failed"):
            self.execute()
        self.assertEqual(self.modules["observatory.surface_route"].__dict__, self.saved)
        flyover = self.modules["observatory.flyover"]
        self.assertEqual((flyover.SurfaceRoute, flyover.prepare_route), self.aliases)
        self.assertIs(r.live_route_reporting_refresh, previous)
        record = json.loads(next((r.root / "logs/fixture/refreshes").glob("*/result.json")).read_text())
        self.assertEqual(record["status"], "rolled_back")

    def test_activity_failure_restores_loaded_aliases_and_removes_new_identity(self):
        self.runtime.activity.emit.side_effect = OSError("activity write failed")
        with self.assertRaisesRegex(OSError, "activity write failed"):
            self.execute()
        self.assertEqual(self.modules["observatory.surface_route"].__dict__, self.saved)
        flyover = self.modules["observatory.flyover"]
        self.assertEqual((flyover.SurfaceRoute, flyover.prepare_route), self.aliases)
        self.assertFalse(hasattr(self.runtime, "live_route_reporting_refresh"))


class LiveNavigationRefreshTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)

        class Runtime:
            def identity(self):
                return {"pid": 1}

            def set_preset(self):
                return "old"

            def apply_snapshot(self):
                return "old"

            def make_ui(self):
                sys.modules["observatory.director"].build_director(self)

        r = Runtime()
        Runtime.active_instance = r
        self.runtime = r
        r.root = Path(self.temporary.name)
        r.session = "fixture"
        r.stage_path = "fixture.usdc"
        r.runtime_error = None
        r.sub = object()
        r.playing = True
        r.rate = 10.0
        r.physics = SimpleNamespace(future=Future())
        r.physics.future.set_running_or_notify_cancel()
        r.snapshot = MappingProxyType({"et": 10.0})
        r.encounter = SimpleNamespace(packet=object(), service=object(), pool=object())
        r.capture_hold = None
        r.recorder = SimpleNamespace(busy=False)
        r.recording = SimpleNamespace(active=False)
        r.terrain = object()
        r.timeline = object()
        r.transport = object()
        r.transition = None
        r.flyover = None
        r.tour = None
        r.camera_adapter = SimpleNamespace(export_state=Mock(return_value={}))
        r.eye = np.zeros(3)
        r.target = np.ones(3)
        r.rotation = np.eye(3)
        r.camera_op = SimpleNamespace(Get=lambda: "unchanged")
        r.focus = "Earth"
        r.preset = "body"
        r.frame = "heliocentric"
        r.camera_owned = False
        r.follow_enabled = False
        r.actions = {"preset": r.set_preset}
        r.activity = SimpleNamespace(emit=Mock())
        r.stage = Usd.Stage.CreateInMemory()
        r.stage.DefinePrim("/Retained")
        from observatory.common import atomic_json

        self.modules = {
            name: types.ModuleType(name)
            for name in ("observatory.runtime", "observatory.telescope_views", "observatory.director", "observatory.tour", "observatory.common")
        }
        self.modules["observatory.runtime"].Runtime = Runtime
        self.modules["observatory.common"].atomic_json = atomic_json
        self.modules["observatory.common"].utc = lambda: "fixture"
        self.modules["observatory.director"].build_director = lambda r: setattr(r, "ui_version", "old")
        self.original = {name: dict(module.__dict__) for name, module in self.modules.items()}
        self.original_methods = (Runtime.set_preset, Runtime.apply_snapshot)
        self.source = {
            "runtime": 'class Runtime:\n    def set_preset(self):return "new"\n    def apply_snapshot(self):return "new"\n',
            "telescope_views": 'version="new"\n',
            "director": 'def build_director(r):r.ui_version="new"\n',
            "tour": 'version="new"\n',
        }
        self.make_code()

    def make_code(self):
        read = Path.read_text

        def source(path, *args, **kwargs):
            return self.source[path.stem] if path.parent == STUDY / "src/observatory" and path.stem in self.source else read(path, *args, **kwargs)

        with patch.object(Path, "read_text", source):
            self.code = refresh_navigation_source(preserve_playback=True)

    def execute(self):
        with patch.dict(sys.modules, self.modules):
            exec(self.code, {})

    def test_ongoing_solver_and_manual_camera_are_preserved(self):
        r = self.runtime
        owners = {name: getattr(r, name) for name in ("physics", "snapshot", "encounter", "recorder", "camera_adapter", "timeline", "transport", "sub")}
        packet = r.encounter.packet
        actions = r.actions
        self.execute()
        for name, value in owners.items():
            self.assertIs(getattr(r, name), value)
        self.assertIs(r.encounter.packet, packet)
        self.assertIs(r.actions, actions)
        self.assertTrue(r.playing)
        self.assertEqual(r.rate, 10.0)
        self.assertTrue(r.physics.future.running())
        self.assertFalse(r.camera_owned)
        self.assertEqual(r.actions["preset"](), "new")
        self.assertEqual(r.apply_snapshot(), "new")
        self.assertEqual(r.ui_version, "new")
        record = json.loads(Path(r.live_navigation_refresh["receipt"]).read_text())
        self.assertEqual(record["status"], "adopted")
        self.assertEqual(record["stage_layer_sha256_before"], record["stage_layer_sha256_after"])
        self.assertEqual(record["window_actions"], [])

    def test_refuses_active_interaction_capture_or_lifecycle(self):
        r = self.runtime
        for owner, name, value in (
            (r, "transition", object()),
            (r, "flyover", object()),
            (r, "tour", object()),
            (r, "capture_hold", True),
            (r.recorder, "busy", True),
            (r.recording, "active", True),
            (r, "calendar_task", Future()),
            (r, "provider_transition", Future()),
            (r, "reset_task", Future()),
            (r, "encounter_recovery_task", Future()),
        ):
            missing = object()
            before = getattr(owner, name, missing)
            setattr(owner, name, value)
            with self.subTest(name=name), self.assertRaisesRegex(RuntimeError, "requires"):
                self.execute()
            if before is missing:
                delattr(owner, name)
            else:
                setattr(owner, name, before)
        r.camera_adapter.export_state.side_effect = RuntimeError("gesture active")
        with self.assertRaisesRegex(RuntimeError, "gesture active"):
            self.execute()
        self.assertFalse((r.root / "logs").exists())
        self.assertEqual(r.set_preset(), "old")

    def test_unloaded_tour_does_not_require_import_or_instantiation(self):
        del self.modules["observatory.tour"]
        with patch.dict(sys.modules, self.modules):
            old = sys.modules.pop("observatory.tour", None)
            try:
                exec(self.code, {})
                self.assertNotIn("observatory.tour", sys.modules)
                record = json.loads(Path(self.runtime.live_navigation_refresh["receipt"]).read_text())
                self.assertNotIn("tour", record["loaded_modules"])
            finally:
                if old is not None:
                    sys.modules["observatory.tour"] = old

    def test_module_exception_rolls_back_exact_loaded_methods_and_actions(self):
        self.source["telescope_views"] += 'raise RuntimeError("module failure")\n'
        self.make_code()
        r = self.runtime
        actions = r.actions
        previous = {"receipt": "previous"}
        r.live_navigation_refresh = previous
        with self.assertRaisesRegex(RuntimeError, "module failure"):
            self.execute()
        for name in ("telescope_views", "director", "tour"):
            self.assertEqual(self.modules["observatory." + name].__dict__, self.original["observatory." + name])
        self.assertEqual((type(r).set_preset, type(r).apply_snapshot), self.original_methods)
        self.assertIs(r.actions, actions)
        self.assertEqual(r.actions["preset"](), "old")
        self.assertIs(r.live_navigation_refresh, previous)
        record = json.loads(next((r.root / "logs/fixture/refreshes").glob("*/result.json")).read_text())
        self.assertEqual(record["status"], "rolled_back")

    def test_completion_log_failure_rolls_back_adoption(self):
        self.runtime.activity.emit.side_effect = OSError("activity unavailable")
        with self.assertRaisesRegex(OSError, "activity unavailable"):
            self.execute()
        self.assertEqual(self.runtime.set_preset(), "old")
        self.assertFalse(hasattr(self.runtime, "live_navigation_refresh"))
        self.assertTrue(self.runtime.playing)

    def test_ui_construction_failure_rolls_back(self):
        self.source["director"] = 'def build_director(r):raise RuntimeError("UI unavailable")\n'
        self.make_code()
        with self.assertRaisesRegex(RuntimeError, "UI unavailable"):
            self.execute()
        self.assertEqual(self.runtime.set_preset(), "old")
        self.assertEqual(self.runtime.ui_version, "old")
        self.assertTrue(self.runtime.playing)


class ControlRefreshTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)

        class Runtime:
            def identity(self):
                return {"pid": 1}

            def state(self):
                return {"et": 10.0}

            def set_encounter(self, *args, **kwargs):
                return "old"

            def make_ui(self):
                sys.modules["observatory.director"].update_director(self)

        class EncounterRuntime:
            def initialize_missing_fields(self):
                return "old"

            @property
            def busy(self):
                return self.lifecycle is not None

        r = Runtime()
        Runtime.active_instance = r
        r.root = Path(self.temporary.name)
        r.session = "fixture"
        r.stage_path = "fixture.usdc"
        r.capture_hold = None
        r.encounter = EncounterRuntime()
        r.encounter.lifecycle = None
        r.encounter.packet = object()
        r.encounter.service = object()
        r.encounter.pool = object()
        r.encounter.selection = {"manifest": "retained", "config": "retained"}
        r.playing = False
        r.physics = SimpleNamespace(future=None)
        r.snapshot = object()
        r.eye = np.zeros(3)
        r.target = np.ones(3)
        r.activity = SimpleNamespace(emit=Mock())
        r.actions = {"encounter": r.set_encounter}
        self.runtime = r
        self.original = Runtime.set_encounter
        self.original_encounter = EncounterRuntime.initialize_missing_fields
        from observatory.common import atomic_json

        self.modules = {
            name: types.ModuleType(name)
            for name in ("observatory.runtime", "observatory.encounter_runtime", "observatory.director", "observatory.presentation", "observatory.common")
        }
        self.modules["observatory.runtime"].Runtime = Runtime
        self.modules["observatory.encounter_runtime"].EncounterRuntime = EncounterRuntime
        self.modules["observatory.director"].update_director = lambda r: setattr(r, "widget_version", "old")
        self.modules["observatory.common"].atomic_json = atomic_json
        self.modules["observatory.common"].utc = lambda: "fixture-utc"
        self.module_before = dict(self.modules["observatory.director"].__dict__)
        read = Path.read_text

        def source(path, *args, **kwargs):
            if path == STUDY / "src/observatory/runtime.py":
                return "class Runtime:\n    def identity(self):return {'pid':1}\n    def set_encounter(self,*args,**kwargs):return 'reused'\n"
            if path == STUDY / "src/observatory/director.py":
                return "def update_director(r):r.widget_version='new'\n"
            if path == STUDY / "src/observatory/presentation.py":
                return "version='new'\n"
            if path == STUDY / "src/observatory/encounter_runtime.py":
                return "class EncounterRuntime:\n    def initialize_missing_fields(self):self.selection_error='';self.selection_record=None\n    def _restore_selection(self):pass\n    @classmethod\n    def _validated_selection(cls,record):return cls\n    def _save_selection(self,*args):pass\n    def initialize(self,*args):return 'new'\n    def state(self):return {'selection':self.selection}\n"
            return read(path, *args, **kwargs)

        with patch.object(Path, "read_text", source):
            self.code = refresh_controls_source()

    def execute(self):
        with patch.dict(sys.modules, self.modules):
            exec(self.code, {})

    def test_control_refresh_keeps_physical_owners_and_camera(self):
        r = self.runtime
        physical = r.snapshot
        packet = r.encounter.packet
        worker = r.physics
        encounter = r.encounter
        service = encounter.service
        pool = encounter.pool
        selection = encounter.selection
        self.execute()
        self.assertIs(r.snapshot, physical)
        self.assertIs(r.encounter.packet, packet)
        self.assertIs(r.physics, worker)
        np.testing.assert_array_equal(r.eye, np.zeros(3))
        np.testing.assert_array_equal(r.target, np.ones(3))
        self.assertEqual(r.actions["encounter"](), "reused")
        self.assertEqual(r.widget_version, "new")
        self.assertTrue(Path(r.live_controls_refresh["receipt"]).is_file())
        self.assertIs(r.encounter, encounter)
        self.assertIs(encounter.service, service)
        self.assertIs(encounter.pool, pool)
        self.assertIs(encounter.selection, selection)
        self.assertIs(encounter._validated_selection({}), type(encounter))
        self.assertEqual(encounter.initialize(), "new")
        self.assertEqual(self.modules["observatory.presentation"].version, "new")

    def test_control_refresh_rolls_back_dispatch_and_widgets_on_commit_failure(self):
        self.runtime.activity.emit.side_effect = RuntimeError("commit failure")
        with self.assertRaisesRegex(RuntimeError, "commit failure"):
            self.execute()
        self.assertIs(type(self.runtime).set_encounter, self.original)
        self.assertEqual(self.runtime.actions["encounter"](), "old")
        self.assertEqual(self.runtime.widget_version, "old")
        self.assertEqual(self.modules["observatory.director"].__dict__, self.module_before)
        self.assertIs(type(self.runtime.encounter).initialize_missing_fields, self.original_encounter)
        self.assertFalse(hasattr(self.runtime.encounter, "selection_error"))
        self.assertFalse(hasattr(self.runtime.encounter, "_validated_selection"))
        self.assertFalse(hasattr(self.modules["observatory.presentation"], "version"))

    def test_lifecycle_and_capture_block_before_mutation(self):
        for attr, value in (("lifecycle", "initializing"), ("capture_hold", "active")):
            owner = self.runtime.encounter if attr == "lifecycle" else self.runtime
            setattr(owner, attr, value)
            with self.assertRaisesRegex(RuntimeError, "settle"):
                self.execute()
            self.assertIs(type(self.runtime).set_encounter, self.original)
            self.assertEqual(self.modules["observatory.director"].__dict__, self.module_before)
            setattr(owner, attr, None)


class IntegrityRefreshTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)

        class Runtime:
            def identity(self):
                return {"pid": 1}

            def make_ui(self):
                sys.modules["observatory.director"].update_director(self)

            def play(self):
                return "old"

            step = play
            navigation_tool = play
            inspector_geometry = play

            def state(self):
                return "old state"

            def refresh_activity_display(self):
                self.telemetry_version = "old"

            def update(self, event=None):
                self.refresh_activity_display()

        class EncounterRuntime:
            def _compose(self):
                return "old"

            verify_geometry = _compose
            restore_geometry = _compose

        class ScientificRecorder:
            def bind_camera(self, sample):
                return "old"

            def capture(self):
                return "old"

        r = Runtime()
        Runtime.active_instance = r
        r.root = Path(self.temporary.name)
        r.session = "fixture"
        r.stage_path = "fixture.usdc"
        r.playing = False
        r.physics = SimpleNamespace(future=None)
        r.capture_hold = None
        r.recording = SimpleNamespace(active=False)
        r.snapshot = object()
        r.camera_op = SimpleNamespace(Get=lambda: "camera")
        r.sub = SimpleNamespace(callback=r.update)
        r.timeline = object()
        r.transport = object()
        r.encounter = EncounterRuntime()
        r.encounter.busy = False
        r.encounter.packet = object()
        r.encounter.service = object()
        r.recorder = ScientificRecorder()
        r.recorder.runtime = r
        r.recorder.writer = object()
        r.recorder.product = object()
        r.recorder.pool = object()
        r.recorder.output_workers = 4
        r.recorder.output_pool = object()
        r.recorder.semantic_refresh = None
        r.recorder.busy = False
        r.recorder.attached = False
        r.activity = SimpleNamespace(emit=Mock())
        r.actions = {name: getattr(r, name) for name in ("play", "step", "navigation_tool", "inspector_geometry")}
        self.runtime = r
        names = ("runtime", "encounter_runtime", "recorder", "recording_sequence", "capture_contract", "veritas_asset", "director", "common", "transport")
        self.modules = {"observatory." + name: types.ModuleType("observatory." + name) for name in names}
        self.modules["observatory.transport"].KitTimeline = type("KitTimeline", (), {"sync": lambda self: "old"})
        for module in self.modules.values():
            module.__package__ = "observatory"
        package = types.ModuleType("observatory")
        package.__path__ = []
        self.modules["observatory"] = package
        for key, module in self.modules.items():
            if key != "observatory":
                setattr(package, key.split(".")[-1], module)
        self.modules["observatory.runtime"].Runtime = Runtime
        self.modules["observatory.encounter_runtime"].EncounterRuntime = EncounterRuntime
        self.modules["observatory.recorder"].ScientificRecorder = ScientificRecorder
        self.modules["observatory.recorder"].persist = lambda directory, payload, metadata, output_pool=None, output_workers=None: None
        self.modules["observatory.recorder"].refresh_labels = lambda *args: "old labels"
        self.modules["observatory.director"].update_director = lambda runtime: setattr(runtime, "widget_version", "old")
        from observatory.common import atomic_json

        self.modules["observatory.common"].atomic_json = atomic_json
        self.modules["observatory.common"].utc = lambda: "fixture-utc"
        for name in ("camera_sample", "configuration", "require_same", "validate_payload_camera", "validate_payload_labels"):
            setattr(self.modules["observatory.recorder"], name, lambda *args: "old")
        for name in ("accepted_inspector", "camera_sample", "configuration", "require_same"):
            setattr(self.modules["observatory.recording_sequence"], name, lambda *args: "old sequence")
        payload = {
            "runtime": "class Runtime:\n    def identity(self):return {'pid':1}\n"
            + "".join(
                f"    def {name}(self):return 'new'\n"
                for name in (
                    "play",
                    "step",
                    "navigation_tool",
                    "inspector_geometry",
                    "repair_camera_calibration",
                    "operator_model_ready",
                    "write_camera",
                    "state",
                )
            )
            + "    def refresh_activity_display(self):self.telemetry_version='new'\n",
            "encounter_runtime": "class EncounterRuntime:\n"
            + "".join(f"    def {name}(self):return 'new'\n" for name in ("_compose", "verify_geometry", "restore_geometry")),
            "recorder": "class ScientificRecorder:\n    def bind_camera(self,sample):\n        from .capture_contract import pin_mounted_calibration\n        return pin_mounted_calibration(self.runtime,sample)\n    def capture(self):return camera_sample(self.runtime)\n",
            "capture_contract": "".join(
                f"def {name}(*args):return 'new calibration'\n"
                for name in ("accepted_inspector", "pin_mounted_calibration", "camera_sample", "configuration", "require_same", "validate_payload_camera", "validate_payload_labels")
            ),
            "semantic_lifecycle": "def refresh_labels(*args):return 'new labels'\n",
            "director": "def update_director(r):r.widget_version='new'\n",
            "veritas_asset": "version='new'\n",
        }
        read = Path.read_text
        payload["transport"] = "class KitTimeline:\n    def sync(self):return 'new'\n"
        payload["capture_status"] = "def camera_check_status(r):return 'new checks'\n"
        payload["presentation"] = "from .capture_status import camera_check_status\nversion='new presentation'\n"
        payload["director"] = "from .presentation import version\ndef update_director(r):r.widget_version=version\n"

        def source(path, *args, **kwargs):
            if path.parent == STUDY / "src/observatory" and path.stem in payload:
                return payload[path.stem]
            return read(path, *args, **kwargs)

        with patch.object(Path, "read_text", source):
            self.code = refresh_integrity_source()
        self.previous_modules = {name: dict(module.__dict__) for name, module in self.modules.items()}
        self.previous_recorder = dict(r.recorder.__dict__)
        self.previous_bind = ScientificRecorder.bind_camera
        self.previous_capture = ScientificRecorder.capture

    def execute(self):
        with patch.dict(sys.modules, self.modules):
            exec(self.code, {})

    def test_capture_refresh_preserves_persistent_owners_and_rebinds_aliases(self):
        r = self.runtime
        owners = (r.recorder, r.recorder.writer, r.recorder.product, r.recorder.pool, r.physics, r.encounter.service, r.snapshot, r.encounter.packet)
        subscription = r.sub
        callback = r.sub.callback
        self.execute()
        self.assertEqual(
            owners, (r.recorder, r.recorder.writer, r.recorder.product, r.recorder.pool, r.physics, r.encounter.service, r.snapshot, r.encounter.packet)
        )
        self.assertIsNone(r.recorder.camera_calibration_preparation)
        self.assertEqual(r.recorder.capture(), "new calibration")
        self.assertEqual(self.modules["observatory.recording_sequence"].camera_sample(r), "new calibration")
        self.assertEqual(self.modules["observatory.recorder"].validate_payload_labels({}, {}, None), "new calibration")
        self.assertEqual(self.modules["observatory.recorder"].refresh_labels(r.stage_path, None), "new labels")
        self.assertIs(r.recorder.output_pool, self.previous_recorder["output_pool"])
        self.assertIs(r.recorder.semantic_refresh, self.previous_recorder["semantic_refresh"])
        self.assertEqual(self.modules["observatory.transport"].KitTimeline().sync(), "new")
        with patch.dict(sys.modules, self.modules):
            self.assertEqual(r.recorder.bind_camera({}), "new calibration")
        receipt = json.loads(Path(r.live_integrity_refresh["receipt"]).read_text())
        self.assertIn("capture_contract", receipt["sources"])
        self.assertTrue(receipt["render_product_preserved"])
        self.assertFalse(receipt["camera_calibration_repaired"])
        self.assertEqual(receipt["initialized_recorder_fields"], ["camera_calibration_preparation"])
        self.assertIs(r.sub, subscription)
        self.assertIs(r.sub.callback, callback)
        r.telemetry_version = "reset"
        callback()
        self.assertEqual(r.telemetry_version, "new")
        self.assertEqual(r.state(), "new")
        self.assertEqual(r.widget_version, "new presentation")
        self.assertTrue(receipt["update_subscription_preserved"])
        self.assertTrue(receipt["camera_checks_preserved"])

    def test_capture_refresh_rolls_back_imports_methods_and_recorder_fields(self):
        r = self.runtime
        r.activity.emit.side_effect = RuntimeError("commit failure")
        with self.assertRaisesRegex(RuntimeError, "commit failure"):
            self.execute()
        self.assertEqual(r.recorder.__dict__, self.previous_recorder)
        self.assertIs(type(r.recorder).bind_camera, self.previous_bind)
        self.assertIs(type(r.recorder).capture, self.previous_capture)
        for name in ("capture_contract", "veritas_asset", "director"):
            self.assertEqual(self.modules["observatory." + name].__dict__, self.previous_modules["observatory." + name])
        self.assertEqual(self.modules["observatory.recorder"].camera_sample(r), "old")
        self.assertEqual(self.modules["observatory.recorder"].validate_payload_labels({}, {}, None), "old")
        self.assertEqual(self.modules["observatory.recorder"].refresh_labels(r.stage_path, None), "old labels")
        self.assertEqual(r.widget_version, "old")
        self.assertEqual(self.modules["observatory.recording_sequence"].camera_sample(r), "old sequence")
        self.assertEqual(self.modules["observatory.transport"].KitTimeline().sync(), "old")
        receipt = json.loads(next((r.root / "logs/fixture/refreshes").glob("*/result.json")).read_text())
        self.assertEqual(receipt["status"], "rolled_back")
        self.assertEqual(receipt["failure"]["message"], "commit failure")

    def test_print_failure_rewrites_the_adoption_receipt(self):
        with patch("builtins.print", side_effect=OSError("print failed")), self.assertRaisesRegex(OSError, "print failed"):
            self.execute()
        r = self.runtime
        receipt = json.loads(next((r.root / "logs/fixture/refreshes").glob("*/result.json")).read_text())
        self.assertEqual(receipt["status"], "rolled_back")
        self.assertIsNone(r.live_integrity_refresh)
        self.assertFalse(hasattr(r, "operator_model_ready"))
        self.assertFalse(hasattr(r, "write_camera"))

    def test_capture_refresh_keeps_existing_preparation_and_rejects_active_writer(self):
        r = self.runtime
        preparation = {"status": "retained"}
        r.recorder.camera_calibration_preparation = preparation
        r.recorder.busy = True
        with self.assertRaisesRegex(RuntimeError, "paused and settled"):
            self.execute()
        self.assertIs(type(r.recorder).bind_camera, self.previous_bind)
        self.assertIs(r.recorder.camera_calibration_preparation, preparation)
        r.recorder.busy = False
        self.execute()
        self.assertIs(r.recorder.camera_calibration_preparation, preparation)

    def test_missing_status_and_presentation_modules_are_removed_on_rollback(self):
        r = self.runtime
        r.activity.emit.side_effect = RuntimeError("commit failure")
        package = self.modules["observatory"]
        checks = {"camera": {"last_integrity_check": {"outcome": "failed"}}}
        r.mounted_camera_checks = checks
        with patch.dict(sys.modules, self.modules):
            sys.modules.pop("observatory.capture_status", None)
            sys.modules.pop("observatory.presentation", None)
            with self.assertRaisesRegex(RuntimeError, "commit failure"):
                exec(self.code, {})
            self.assertNotIn("observatory.capture_status", sys.modules)
            self.assertNotIn("observatory.presentation", sys.modules)
            self.assertFalse(hasattr(package, "capture_status"))
            self.assertFalse(hasattr(package, "presentation"))
        self.assertIs(r.mounted_camera_checks, checks)
        self.assertEqual(checks, {"camera": {"last_integrity_check": {"outcome": "failed"}}})
        self.assertEqual(r.state(), "old state")
        self.assertEqual(r.telemetry_version, "old")

    def test_reloaded_status_modules_and_retained_checks_restore_after_ui_failure(self):
        r = self.runtime
        status = types.ModuleType("observatory.capture_status")
        status.marker = object()
        presentation = types.ModuleType("observatory.presentation")
        presentation.marker = object()
        self.modules.update({"observatory.capture_status": status, "observatory.presentation": presentation})
        package = self.modules["observatory"]
        package.capture_status = status
        package.presentation = presentation
        before_status = dict(status.__dict__)
        before_presentation = dict(presentation.__dict__)
        checks = {"camera": {"last_integrity_check": {"outcome": "failed"}}}
        r.mounted_camera_checks = checks
        previous_ui = r.make_ui

        def failed_ui():
            if hasattr(status, "camera_check_status"):
                checks["camera"]["last_integrity_check"]["outcome"] = "modified"
                raise RuntimeError("UI build failed")
            previous_ui()

        r.make_ui = failed_ui
        with self.assertRaisesRegex(RuntimeError, "UI build failed"):
            self.execute()
        self.assertEqual(status.__dict__, before_status)
        self.assertEqual(presentation.__dict__, before_presentation)
        self.assertIs(r.mounted_camera_checks, checks)
        self.assertEqual(checks, {"camera": {"last_integrity_check": {"outcome": "failed"}}})

    def test_successful_refresh_preserves_existing_camera_check_identity(self):
        checks = {"camera": {"last_integrity_check": {"outcome": "failed"}}}
        self.runtime.mounted_camera_checks = checks
        self.execute()
        self.assertIs(self.runtime.mounted_camera_checks, checks)
        self.assertEqual(checks, {"camera": {"last_integrity_check": {"outcome": "failed"}}})

    def test_playing_guard_prevents_status_or_subscription_replacement(self):
        r = self.runtime
        r.playing = True
        subscription = r.sub
        callback = r.sub.callback
        with self.assertRaisesRegex(RuntimeError, "paused and settled"):
            self.execute()
        self.assertIs(r.sub, subscription)
        self.assertIs(r.sub.callback, callback)
        self.assertEqual(r.state(), "old state")
        self.assertFalse(hasattr(r, "mounted_camera_checks"))

    def test_old_recorder_lifecycle_is_rejected_before_any_mutation(self):
        for field in ("output_workers", "output_pool", "semantic_refresh"):
            with self.subTest(field=field):
                value = vars(self.runtime.recorder).pop(field)
                before = dict(vars(self.runtime.recorder))
                try:
                    with self.assertRaisesRegex(RuntimeError, "fresh native session"):
                        self.execute()
                    self.assertEqual(vars(self.runtime.recorder), before)
                    self.assertIs(type(self.runtime.recorder).capture, self.previous_capture)
                    self.assertFalse((self.runtime.root / "logs").exists())
                    self.runtime.activity.emit.assert_not_called()
                    for name, original in self.previous_modules.items():
                        self.assertEqual(self.modules[name].__dict__, original)
                finally:
                    setattr(self.runtime.recorder, field, value)

    def test_old_persist_signature_is_rejected_before_source_replacement(self):
        for persist in (lambda directory, payload, metadata: None, lambda directory, payload, metadata, output_pool=None: None):
            with self.subTest(parameters=inspect.signature(persist)):
                self.modules["observatory.recorder"].persist = persist
                with self.assertRaisesRegex(RuntimeError, "fresh native session"):
                    self.execute()
                self.assertIs(type(self.runtime.recorder).capture, self.previous_capture)
                self.assertFalse((self.runtime.root / "logs").exists())
                self.runtime.activity.emit.assert_not_called()


class OceanRefreshTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)

        class Runtime:
            def identity(self):
                return {"pid": 1}

            def make_ui(self):
                sys.modules["observatory.director"].update_director(self)

        class Terrain:
            def initialize_ocean(self):
                pass

        class Material:
            pass

        class Wind:
            pass

        r = Runtime()
        Runtime.active_instance = r
        r.root = Path(self.temporary.name)
        r.session = "fixture"
        r.stage_path = "fixture.usdc"
        r.stage = Usd.Stage.CreateInMemory()
        r.stage.DefinePrim("/Retained")
        r.stage.SetEditTarget(r.stage.GetSessionLayer())
        r.stage.OverridePrim("/Retained").CreateAttribute("retained", Sdf.ValueTypeNames.String).Set("material")
        r.playing = False
        r.physics = SimpleNamespace(future=None)
        r.capture_hold = None
        r.recording = SimpleNamespace(active=False)
        r.snapshot = object()
        r.camera_op = SimpleNamespace(Get=lambda: "camera")
        r.encounter = SimpleNamespace(busy=False, packet=object(), service=object(), pool=object())
        r.transition = None
        r.tour = None
        r.flyover = None
        r.capture_tasks = []
        r.recorder = SimpleNamespace(writer=object(), product=object(), pool=object(), busy=False)
        r.actions = {"retained": object()}
        r.timeline = object()
        r.transport = object()
        r.sub = object()
        r.activity = SimpleNamespace(emit=Mock())
        r.director_last_context = "retained"
        self.runtime = r
        terrain = Terrain()
        r.terrain = terrain
        terrain.runtime = r
        terrain.closed = False
        terrain.ready = True
        terrain.pool = SimpleNamespace(submit=Mock(side_effect=AssertionError("worker must not be submitted")))
        terrain.future = None
        terrain.coastal_future = Future()
        terrain.coastal_future.set_result(None)
        terrain.ocean_init = Future()
        terrain.ocean_init.set_result(None)
        terrain.ocean_request = None
        terrain.ocean_future = None
        terrain.ocean_apply_queue = []
        terrain.pending_key = None
        terrain.ocean_hold = None
        terrain.loaded = {"retained": object()}
        terrain.geometry = {"retained": object()}
        terrain.manifests = {"retained": object()}
        terrain.ocean_bound_manifests = {"retained": object()}
        terrain.ocean_service = Material()
        terrain.ocean_service.wind = Wind()
        terrain.ocean_service.wind.cache = {"retained": np.arange(3)}
        terrain.ocean_service.color_texture = object()
        terrain.ocean_prepared = {"retained": True}
        selection = r.root / "outputs/ocean/material/selection.json"
        selection.parent.mkdir(parents=True)
        selection.write_text('{"retained":true}\n')
        self.selection_bytes = selection.read_bytes()
        names = ("runtime", "ocean_material", "ocean_wind", "terrain_runtime", "director", "common")
        self.modules = {"observatory." + name: types.ModuleType("observatory." + name) for name in names}
        package = types.ModuleType("observatory")
        package.__path__ = []
        self.modules["observatory"] = package
        for key, module in self.modules.items():
            if key != "observatory":
                module.__package__ = "observatory"
                setattr(package, key.split(".")[-1], module)
        self.modules["observatory.runtime"].Runtime = Runtime
        self.modules["observatory.terrain_runtime"].TerrainRuntime = Terrain
        self.modules["observatory.ocean_material"].OceanMaterial = Material
        self.modules["observatory.ocean_wind"].OceanWind = Wind
        self.modules["observatory.director"].update_director = lambda runtime: setattr(runtime, "widget_version", "old")
        from observatory.common import atomic_json

        self.modules["observatory.common"].atomic_json = atomic_json
        self.modules["observatory.common"].utc = lambda: "fixture-utc"
        self.payload = {
            "ocean_material": "from .ocean_wind import OceanWind\nclass OceanMaterial:pass\n",
            "ocean_wind": "class OceanWind:pass\n",
            "ocean_selection": 'from pathlib import Path\nfrom .ocean_material import OceanMaterial\ndef configuration():return {"source_directory":str(Path(__file__).parent),"material_path":str(Path(__file__).parents[2]/"assets/materials/observatory/OceanSurface.mdl")}\n',
            "terrain_runtime": 'from .ocean_material import OceanMaterial\nfrom .ocean_selection import configuration\nclass TerrainRuntime:\n    def initialize_ocean(self):\n        if not hasattr(self,"ocean_selection"):\n            self.ocean_selection=None;self.ocean_selection_error=None;self.ocean_init_resolved=self.ocean_service is not None\n',
            "director": 'def update_director(r):r.widget_version="new"\n',
        }
        self.payload["runtime"] = 'class Runtime:\n    def identity(self):return {"pid":1,"live_ocean_refresh":getattr(self,"live_ocean_refresh",None)}\n'
        self.saved = {name: dict(module.__dict__) for name, module in self.modules.items()}
        self.terrain_state = dict(terrain.__dict__)
        self.classes = (type(terrain), type(terrain.ocean_service), type(terrain.ocean_service.wind))
        self.make_code()

    def make_code(self):
        read = Path.read_text

        def source(path, *args, **kwargs):
            if path.parent == STUDY / "src/observatory" and path.stem in self.payload:
                return self.payload[path.stem]
            return read(path, *args, **kwargs)

        with patch.object(Path, "read_text", source):
            self.code = refresh_ocean_source()

    def execute(self):
        with patch.dict(sys.modules, self.modules):
            sys.modules.pop("observatory.ocean_selection", None)
            try:
                exec(self.code, {})
            finally:
                self.selection_module = sys.modules.get("observatory.ocean_selection")

    def test_refresh_keeps_source_layout_owners_cache_and_scene(self):
        r = self.runtime
        terrain = r.terrain
        service = terrain.ocean_service
        wind = service.wind
        owners = (
            r.physics,
            r.snapshot,
            r.encounter,
            r.encounter.packet,
            r.encounter.service,
            r.recorder,
            r.recorder.writer,
            r.recorder.product,
            r.recorder.pool,
            r.actions,
            r.transport,
            r.timeline,
            r.sub,
        )
        layers = [layer.ExportToString() for layer in (r.stage.GetRootLayer(), r.stage.GetSessionLayer())]
        self.execute()
        self.assertEqual(
            owners,
            (
                r.physics,
                r.snapshot,
                r.encounter,
                r.encounter.packet,
                r.encounter.service,
                r.recorder,
                r.recorder.writer,
                r.recorder.product,
                r.recorder.pool,
                r.actions,
                r.transport,
                r.timeline,
                r.sub,
            ),
        )
        for name, value in self.terrain_state.items():
            self.assertIs(terrain.__dict__[name], value)
        self.assertIs(terrain.ocean_service, service)
        self.assertIs(service.wind, wind)
        self.assertEqual(r.widget_version, "new")
        self.assertTrue(terrain.ocean_init_resolved)
        terrain.pool.submit.assert_not_called()
        self.assertEqual(layers, [layer.ExportToString() for layer in (r.stage.GetRootLayer(), r.stage.GetSessionLayer())])
        self.assertEqual((r.root / "outputs/ocean/material/selection.json").read_bytes(), self.selection_bytes)
        receipt = json.loads(Path(r.live_ocean_refresh["receipt"]).read_text())
        self.assertEqual(receipt["status"], "adopted")
        self.assertEqual(receipt["material_configuration"]["source_directory"], str(STUDY / "src/observatory"))
        self.assertEqual(receipt["material_configuration"]["material_path"], str(STUDY / "assets/materials/observatory/OceanSurface.mdl"))
        self.assertFalse(receipt["material_reapplied"])
        self.assertFalse(receipt["selection_saved"])
        self.assertEqual(receipt["initialized_terrain_fields"], ["ocean_init_resolved", "ocean_selection", "ocean_selection_error"])
        self.assertEqual(r.identity()["live_ocean_refresh"], r.live_ocean_refresh)
        for name, digest in receipt["sources"].items():
            self.assertEqual(__import__("hashlib").sha256(Path(receipt["retained_sources"][name]).read_bytes()).hexdigest(), digest)

    def test_rollback_removes_new_module_and_restores_existing_globals_and_classes(self):
        r = self.runtime
        r.activity.emit.side_effect = OSError("activity write failed")
        with self.assertRaisesRegex(OSError, "activity write failed"):
            self.execute()
        self.assertIsNone(self.selection_module)
        self.assertNotIn("ocean_selection", self.modules["observatory"].__dict__)
        for name in ("ocean_material", "ocean_wind", "terrain_runtime", "director"):
            self.assertEqual(self.modules["observatory." + name].__dict__, self.saved["observatory." + name])
        self.assertEqual((type(r.terrain), type(r.terrain.ocean_service), type(r.terrain.ocean_service.wind)), self.classes)
        self.assertEqual(r.terrain.__dict__, self.terrain_state)
        self.assertEqual(r.widget_version, "old")
        self.assertEqual(r.director_last_context, "retained")
        self.assertFalse(hasattr(r, "live_ocean_refresh"))
        self.assertEqual(r.identity(), {"pid": 1})
        receipt = json.loads(next((r.root / "logs/fixture/refreshes").glob("*/result.json")).read_text())
        self.assertEqual(receipt["status"], "rolled_back")

    def test_initializer_state_replacement_rolls_back_before_ui(self):
        self.payload["terrain_runtime"] += "        self.pool=object()\n"
        self.make_code()
        with self.assertRaisesRegex(RuntimeError, "existing terrain"):
            self.execute()
        self.assertEqual(self.runtime.terrain.__dict__, self.terrain_state)
        self.assertIsNone(self.selection_module)

    def test_refuses_pending_material_and_tile_work_even_if_future_completed(self):
        terrain = self.runtime.terrain
        done = Future()
        done.set_result(None)
        cases = (
            ("ocean_request", {"future": done}),
            ("ocean_future", done),
            ("ocean_apply_queue", ["tile"]),
            ("pending_key", ("Earth", (0, 0, 0))),
            ("ocean_hold", "active"),
            ("future", Future()),
        )
        for name, value in cases:
            before = getattr(terrain, name)
            setattr(terrain, name, value)
            with self.subTest(name=name), self.assertRaisesRegex(RuntimeError, "owned terrain"):
                self.execute()
            self.assertIs(type(terrain), self.classes[0])
            setattr(terrain, name, before)
        self.assertFalse((self.runtime.root / "logs").exists())

    def test_existing_selection_fields_are_preserved(self):
        terrain = self.runtime.terrain
        selection = {"accepted": True}
        terrain.ocean_selection = selection
        terrain.ocean_selection_error = "retained warning"
        terrain.ocean_init_resolved = True
        self.execute()
        self.assertIs(terrain.ocean_selection, selection)
        self.assertEqual(terrain.ocean_selection_error, "retained warning")
        receipt = json.loads(Path(self.runtime.live_ocean_refresh["receipt"]).read_text())
        self.assertEqual(receipt["initialized_terrain_fields"], [])


class RefreshTransactionTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.write = Mock()
        self.emit = Mock()
        self.subscribe = Mock(return_value=object())
        r = RuntimeFixture()
        r.playing = False
        r.rate = 86400.0
        r.capture_hold = None
        r.recording = type("OldRecording", (), {"active": False})()
        r.physics = type("OldPhysics", (), {"future": None})()
        r.physics.provider = type("OldProvider", (), {})()
        r.transition = None
        r.tour = None
        r.flyover = None
        r.capture_tasks = []
        r.runtime_error = None
        r.camera_adapter = None
        r.camera_owned = True
        r.overlay = type("OldOverlay", (), {})()
        r.overlay.labels = []
        r.overlay.leaders = []
        r.overlay.coordinate_cache = {"retained": "value"}
        r.year = 2026
        r.snapshot = {}
        r.stage = Usd.Stage.CreateInMemory()
        r.stage.SetEditTarget(r.stage.GetSessionLayer())
        r.stage.SetStartTimeCode(-20.0)
        r.stage.SetEndTimeCode(40.0)
        r.root = Path(self.temporary.name)
        r.session = "fixture"
        r.stage_path = "/fixture.usdc"
        r.sub = object()
        r.terrain = TerrainFixture()
        r.terrain.closed = False
        r.terrain.future = None
        r.terrain.failure = None
        r.terrain.factory = None
        r.activity = type("OldActivity", (), {"emit": lambda owner, *args, **kwargs: None})()
        r.recorder = type("OldRecorder", (), {})()
        r.recorder.output_workers = 4
        r.recorder.output_pool = object()
        r.recorder.semantic_refresh = None
        r.recorder.last = None
        r.sky = type("OldSky", (), {})()
        r.actions = {"orbit": r.orbit}
        self.runtime = r
        names = (
            "common",
            "veritas_asset",
            "build",
            "frames",
            "camera_guard",
            "camera_adapter",
            "flyover",
            "presentation",
            "inspectors",
            "native_ui_validation",
            "ocean_color",
            "ocean_texture",
            "ocean_material",
            "terrain_tiles",
            "terrain_planner",
            "terrain_runtime",
            "state_provider",
            "provider_runtime",
            "transport",
            "recorder",
            "recording_sequence",
            "telescope_views",
            "tour",
            "director",
            "runtime",
            "orbit_context",
            "paths",
            "overlay",
        )
        self.modules = {f"observatory.{name}": types.ModuleType(f"observatory.{name}") for name in names}
        common = self.modules["observatory.common"]
        common.atomic_json = self.write
        common.sha256 = lambda path: "source-digest"
        common.utc = lambda: "fixture-utc"
        common.PendingAction = type("PendingAction", (), {})
        common.Activity = type(r.activity)
        common._emit = self.emit
        self.modules["observatory.runtime"]._RuntimeBase = RuntimeFixture
        self.modules["observatory.runtime"].Runtime = RuntimeFixture
        RuntimeFixture.active_instance = r
        self.modules["observatory.terrain_runtime"]._TerrainBase = TerrainFixture
        self.modules["observatory.terrain_runtime"].TerrainRuntime = TerrainFixture
        self.modules["observatory.recorder"].ScientificRecorder = type(r.recorder)
        self.modules["observatory.recorder"].persist = lambda directory, payload, metadata, output_pool=None, output_workers=None: None
        app = types.ModuleType("omni.kit.app")
        app.get_app = lambda: SimpleNamespace(get_update_event_stream=lambda: SimpleNamespace(create_subscription_to_pop=self.subscribe))
        kit = types.ModuleType("omni.kit")
        kit.app = app
        omni = types.ModuleType("omni")
        omni.kit = kit
        self.modules.update({"omni": omni, "omni.kit": kit, "omni.kit.app": app})
        names = (*names, "encounter", "encounter_service", "encounter_runtime", "capture_contract", "sky", "force_panel")
        payload = dict.fromkeys(names, "pass\n")
        payload["common"] = "class PendingAction: pass\nclass Activity:\n    def emit(self,*args,**kwargs): return _emit(*args,**kwargs)\n"
        payload["runtime"] = "class Runtime(_RuntimeBase): pass\n"
        payload["terrain_runtime"] = "class TerrainRuntime(_TerrainBase): pass\n"
        payload["recorder"] = "class ScientificRecorder: pass\n"
        payload["sky"] = "class AstronomicalSky: pass\n"
        payload["recording_sequence"] = "class RecordingSequence: pass\n"
        payload["provider_runtime"] = "class NativePhysics: pass\nclass ProviderRuntime: pass\n"
        self.widgets = []
        self.modules["observatory.overlay"]._widgets = self.widgets
        self.modules["observatory.overlay"]._make_widget = lambda: SimpleNamespace(visible=True)
        payload["overlay"] = (
            "class Overlay:\n    def initialize_contexts(self):\n        a=_make_widget();b=_make_widget();_widgets.extend([a,b]);self.labels.append((a,None));self.leaders.append(b);self.coordinate_cache.clear()\n    def load_paths(self,manifest):self.loaded=manifest\n    def observe_snapshot(self,snapshot):self.observed=snapshot\n"
        )
        self.entry_source = None
        original = Path.read_text

        def source(path, *args, **kwargs):
            if path.parent == STUDY / "src/observatory" and path.stem in payload:
                return payload[path.stem]
            if path.name == "entrypoint.py" and self.entry_source is not None:
                return self.entry_source
            return original(path, *args, **kwargs)

        self.source = source
        with patch.object(Path, "read_text", source):
            self.code = refresh_source()

    def execute(self):
        with patch.dict(sys.modules, self.modules):
            exec(self.code, {})

    def test_each_owned_future_blocks_before_any_module_or_subscription_mutation(self):
        r = self.runtime
        for name in ("future", "coastal_future", "ocean_init", "ocean_future", "ocean_request", "route_preparation_futures"):
            with self.subTest(name=name):
                future = Future()
                future.set_running_or_notify_cancel()
                value = {"future": future} if name == "ocean_request" else [future] if name == "route_preparation_futures" else future
                setattr(r.terrain, name, value)
                before = r.sub
                previous_class = self.modules["observatory.common"].Activity
                with self.assertRaisesRegex(RuntimeError, "owned terrain preparation"):
                    self.execute()
                self.assertIs(r.sub, before)
                self.assertIs(self.modules["observatory.common"].Activity, previous_class)
                self.write.assert_not_called()
                self.emit.assert_not_called()
                self.subscribe.assert_not_called()
                setattr(r.terrain, name, None if name != "route_preparation_futures" else [])

    def test_finished_workers_allow_refresh_and_commit_identity(self):
        future = Future()
        future.set_result("completed")
        self.runtime.terrain.ocean_init = future
        previous = self.runtime.physics
        owner = previous.provider
        self.execute()
        self.assertIn("modules", self.runtime.live_source_refresh)
        self.write.assert_called_once()
        self.emit.assert_called_once()
        self.assertIs(self.runtime.physics, previous)
        self.assertIs(self.runtime.physics.provider, owner)
        self.assertEqual(self.runtime.rate, 1.0)

    def test_legacy_recorder_is_rejected_before_refresh_mutation(self):
        r = self.runtime
        before = r.sub
        recorder_class = type(r.recorder)
        previous_modules = {name: dict(module.__dict__) for name, module in self.modules.items()}
        for field in ("output_workers", "output_pool", "semantic_refresh"):
            value = getattr(r.recorder, field)
            delattr(r.recorder, field)
            with self.subTest(field=field), self.assertRaisesRegex(RuntimeError, "fresh native session"):
                self.execute()
            setattr(r.recorder, field, value)
        for persist in (lambda directory, payload, metadata: None, lambda directory, payload, metadata, output_pool=None: None):
            with patch.object(self.modules["observatory.recorder"], "persist", persist):
                with self.subTest(signature=str(inspect.signature(persist))), self.assertRaisesRegex(RuntimeError, "persistence signature"):
                    self.execute()
        self.assertIs(r.sub, before)
        self.assertIs(type(r.recorder), recorder_class)
        for name, previous in previous_modules.items():
            self.assertEqual(self.modules[name].__dict__, previous)
        self.write.assert_not_called()
        self.emit.assert_not_called()
        self.subscribe.assert_not_called()

    def test_historical_capture_without_writer_evidence_is_rejected_before_mutation(self):
        r = self.runtime
        before = r.sub
        previous_class = self.modules["observatory.common"].Activity
        for last in ({"manifest": "historical.json"}, {"manifest": "historical.json", "persistence": {}}):
            r.recorder.last = last
            with self.subTest(last=last), self.assertRaisesRegex(RuntimeError, "capture lacks independent writer evidence"):
                self.execute()
            self.assertIs(r.recorder.last, last)
        self.assertIs(r.sub, before)
        self.assertIs(self.modules["observatory.common"].Activity, previous_class)
        self.write.assert_not_called()
        self.emit.assert_not_called()
        self.subscribe.assert_not_called()

    def test_retained_capture_with_writer_evidence_allows_refresh(self):
        last = {"manifest": "retained.json", "persistence": {"output_workers_effective": 3}}
        self.runtime.recorder.last = last
        self.execute()
        self.assertIs(self.runtime.recorder.last, last)
        self.write.assert_called_once()

    def test_capture_dependencies_precede_recorder_and_sky_owner_is_rebound(self):
        before = type(self.runtime.sky)
        self.execute()
        names = list(self.runtime.live_source_refresh["modules"])
        self.assertLess(names.index("capture_contract"), names.index("recorder"))
        self.assertLess(names.index("sky"), names.index("recorder"))
        self.assertIsNot(type(self.runtime.sky), before)

    def test_failed_refresh_restores_sky_owner_class(self):
        before = type(self.runtime.sky)
        self.write.side_effect = OSError("injected commit failure")
        with self.assertRaisesRegex(OSError, "injected commit failure"):
            self.execute()
        self.assertIs(type(self.runtime.sky), before)

    def test_active_or_draining_encounter_blocks_before_mutation(self):
        for active, busy in ((True, False), (False, True)):
            self.runtime.encounter = SimpleNamespace(active=active, busy=busy)
            previous = self.runtime.sub
            with self.assertRaisesRegex(RuntimeError, "encounter to stop and drain"):
                self.execute()
            self.assertIs(previous, self.runtime.sub)
            self.write.assert_not_called()

    def test_failed_refresh_discards_only_new_idle_encounter_pool(self):
        self.write.side_effect = OSError("injected commit failure")
        pools = []
        original = RuntimeFixture.initialize_encounter

        def initialize(runtime):
            original(runtime)
            pools.append(runtime.encounter.pool)

        with patch.object(RuntimeFixture, "initialize_encounter", initialize):
            with self.assertRaisesRegex(OSError, "injected commit failure"):
                self.execute()
        self.assertNotIn("encounter", self.runtime.__dict__)
        pools[0].shutdown.assert_called_once_with(wait=False)

    def test_failed_refresh_preserves_existing_idle_encounter(self):
        retained = type("IdleEncounter", (), {})()
        retained.active = False
        retained.busy = False
        retained.pool = SimpleNamespace(shutdown=Mock())
        retained.receipt = {"retained": True}
        self.runtime.encounter = retained
        self.write.side_effect = OSError("injected commit failure")
        with self.assertRaisesRegex(OSError, "injected commit failure"):
            self.execute()
        self.assertIs(self.runtime.encounter, retained)
        self.assertEqual(retained.receipt, {"retained": True})
        retained.pool.shutdown.assert_not_called()

    def test_write_and_emit_failure_restore_exact_previous_identity_and_classes(self):
        for present in (False, True):
            for failure in ("write", "emit"):
                with self.subTest(present=present, failure=failure):
                    self.setUp()
                    r = self.runtime
                    prior = {"modules": {"retained": "old-digest"}}
                    if present:
                        r.live_source_refresh = prior
                    old_classes = (type(r), type(r.activity), type(r.recorder), type(r.terrain), type(r.physics), type(r.physics.provider), type(r.recording))
                    getattr(self, failure).side_effect = OSError(f"injected {failure} failure")
                    with self.assertRaisesRegex(OSError, f"injected {failure} failure"):
                        self.execute()
                    self.assertEqual(
                        (type(r), type(r.activity), type(r.recorder), type(r.terrain), type(r.physics), type(r.physics.provider), type(r.recording)),
                        old_classes,
                    )
                    self.assertEqual(r.rate, 86400.0)
                    self.assertNotIn("transport", r.__dict__)
                    self.assertNotIn("timeline", r.__dict__)
                    self.assertEqual("live_source_refresh" in r.__dict__, present)
                    if present:
                        self.assertIs(r.live_source_refresh, prior)
                    self.assertIsNotNone(r.sub)

    def trajectory_code(self):
        manifest = Path(self.temporary.name) / "manifest.json"
        manifest.write_text(json.dumps({"schema": "observatory-reference-paths-v2", "year": self.runtime.year}))
        with patch.object(Path, "read_text", self.source):
            self.code = refresh_source(trajectory_manifest=manifest)

    def test_optional_paths_adopt_once_without_replacing_the_physics_owner(self):
        self.trajectory_code()
        r = self.runtime
        previous = r.physics
        self.execute()
        self.assertIs(r.physics, previous)
        self.assertEqual(r.overlay.loaded["year"], 2026)
        self.assertEqual(len(r.overlay.labels), 1)
        self.assertEqual(len(r.overlay.leaders), 1)
        self.assertFalse(r.calendar_worker_source_verified)

    def test_optional_paths_rollback_hides_new_widgets_and_restores_previous_cache(self):
        self.trajectory_code()
        r = self.runtime
        previous_class = type(r.overlay)
        before = dict(r.overlay.coordinate_cache)
        self.write.side_effect = OSError("injected commit failure")
        with self.assertRaisesRegex(OSError, "injected commit failure"):
            self.execute()
        self.assertIs(type(r.overlay), previous_class)
        self.assertEqual(r.overlay.coordinate_cache, before)
        self.assertEqual(r.overlay.labels, [])
        self.assertEqual(r.overlay.leaders, [])
        self.assertEqual(len(self.widgets), 2)
        self.assertTrue(all(not widget.visible for widget in self.widgets))
        self.assertNotIn("calendar_worker_source_verified", r.__dict__)

    def connector_fixture(self):
        class Extension:
            def _execute_command(self, request):
                return "old handler"

            def bind_transport(self):
                self._registry["binding"] = "old binding"

        connector = Extension()
        connector.runtime = self.runtime
        connector._registry = {"binding": "old binding"}
        connector._server = SimpleNamespace(_command_handler=connector._execute_command)
        module = types.ModuleType("dt_solar_observatory.entrypoint")
        module.__file__ = "fixture_entrypoint.py"
        module.ObservatoryExtension = Extension
        self.modules[module.__name__] = module
        self.runtime.connector_extension = connector
        self.entry_source = "class ObservatoryExtension:\n    def bind_transport(self):self._registry['binding']='new binding'\n    def _execute_command(self,request):return 'new handler'\n"
        with patch.object(Path, "read_text", self.source):
            self.code = refresh_source()
        return connector

    def test_refresh_replaces_the_actual_socket_handler_on_the_existing_connector(self):
        connector = self.connector_fixture()
        previous = connector._server._command_handler
        self.execute()
        self.assertIs(connector._server._command_handler.__self__, connector)
        self.assertIs(connector._server._command_handler.__func__, type(connector)._execute_command)
        self.assertIsNot(connector._server._command_handler.__func__, previous.__func__)
        self.assertEqual(connector._server._command_handler({}), "new handler")
        self.assertEqual(connector._registry["binding"], "new binding")

    def test_failed_refresh_restores_actual_socket_handler_and_registry(self):
        connector = self.connector_fixture()
        handler = connector._server._command_handler
        registry = connector._registry
        self.write.side_effect = OSError("injected commit failure")
        with self.assertRaisesRegex(OSError, "injected commit failure"):
            self.execute()
        self.assertIs(connector._server._command_handler, handler)
        self.assertIs(connector._registry, registry)
        self.assertEqual(connector._server._command_handler({}), "old handler")
        self.assertEqual(registry, {"binding": "old binding"})

    def test_legacy_connector_discovery_matches_only_the_exact_runtime(self):
        connector = self.connector_fixture()
        del self.runtime.connector_extension
        other = type(connector)()
        other.runtime = object()
        uninitialized = type(connector)()
        with patch("gc.get_objects", return_value=[other, uninitialized, connector]):
            self.execute()
        self.assertEqual(connector._server._command_handler({}), "new handler")

    def test_known_connector_cannot_belong_to_another_runtime(self):
        connector = self.connector_fixture()
        connector.runtime = object()
        previous = self.runtime.sub
        with self.assertRaisesRegex(RuntimeError, "runtime"):
            self.execute()
        self.assertIs(self.runtime.sub, previous)
        self.write.assert_not_called()

    def test_failed_refresh_restores_authored_timeline_range(self):
        self.runtime.change_range = True
        before = self.runtime.stage.GetSessionLayer().ExportToString()
        self.write.side_effect = OSError("injected commit failure")
        with self.assertRaisesRegex(OSError, "injected commit failure"):
            self.execute()
        self.assertEqual(self.runtime.stage.GetSessionLayer().ExportToString(), before)

    def test_failed_refresh_preserves_absent_session_range_and_underlying_root_metadata(self):
        stage = self.runtime.stage
        layer = stage.GetSessionLayer()
        layer.ClearStartTimeCode()
        layer.ClearEndTimeCode()
        stage.GetRootLayer().startTimeCode = -100.0
        stage.GetRootLayer().endTimeCode = 200.0
        self.runtime.change_range = True
        before = layer.ExportToString()
        root = stage.GetRootLayer().ExportToString()
        self.write.side_effect = OSError("injected commit failure")
        with self.assertRaisesRegex(OSError, "injected commit failure"):
            self.execute()
        self.assertEqual(layer.ExportToString(), before)
        self.assertEqual(stage.GetRootLayer().ExportToString(), root)
        self.assertFalse(layer.HasStartTimeCode())
        self.assertFalse(layer.HasEndTimeCode())

    def test_cancelled_running_route_remains_owned_until_worker_finishes(self):
        helpers = route_helpers()
        terrain = SimpleNamespace()
        worker = Future()
        worker.set_running_or_notify_cancel()
        helpers["retain_preparation"](terrain, worker)
        flyover = helpers["SurfaceFlyover"].__new__(helpers["SurfaceFlyover"])
        flyover.future = Future()
        flyover.cancel_event = threading.Event()
        flyover.preparing = worker
        flyover.release = Mock()
        flyover.state = lambda: {}
        flyover.directory = Path(self.temporary.name)
        flyover.samples = []
        flyover.runtime = SimpleNamespace(activity=Mock())
        flyover.cancel("manual takeover")
        self.assertTrue(flyover.future.cancelled())
        self.assertTrue(worker.running())
        self.assertEqual(pending_terrain_preparations(terrain), ["route_preparation[0]"])
        worker.set_result("finished")
        self.assertEqual(pending_terrain_preparations(terrain), [])
        following = Future()
        helpers["retain_preparation"](terrain, following)
        self.assertEqual(terrain.route_preparation_futures, [following])


if __name__ == "__main__":
    unittest.main()
