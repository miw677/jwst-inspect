"""Check native preparation-only lifecycle without starting a renderer or camera action."""

import ast
import asyncio  # noqa: F401  names reached through exec namespaces built from globals()
import json
import sys
import tempfile
import threading  # noqa: F401  names reached through exec namespaces built from globals()
import time
import traceback  # noqa: F401  names reached through exec namespaces built from globals()
import types
import unittest
import uuid  # noqa: F401  names reached through exec namespaces built from globals()
from concurrent.futures import CancelledError as WorkerCancelledError
from concurrent.futures import Future
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np

from observatory.common import atomic_json, knob, sha256, utc  # noqa: F401  names reached through exec namespaces built from globals()

STUDY = Path(__file__).resolve().parents[2]


def functions():
    path = STUDY / "src/observatory/native/native_flyover_checks.py"
    tree = ast.parse(path.read_text())
    names = {"route_reporting_parameters", "route_reporting_checks"}
    nodes = [node for node in tree.body if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name in names]
    namespace = dict(globals())
    exec(compile(ast.Module(body=nodes, type_ignores=[]), str(path), "exec"), namespace)
    return namespace


class NativeFlyoverReportingTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.namespace = functions()
        self.parameters = {
            "body": "Earth",
            "longitude_deg": 1.0,
            "latitude_deg": 2.0,
            "heading_deg": 3.0,
            "span_deg": 4.0,
            "altitude_above_source_m": 5.0,
            "look_ahead_altitudes": 0.75,
        }
        request = self.root / "request.json"
        atomic_json(request, {"route": self.parameters, "selection": {"mode": "fixture"}, "duration_s": 20.0})
        source = STUDY / "src/observatory/native/native_flyover_checks.py"
        self.config = {
            "mode": "route_reporting_only",
            "request": {"path": str(request), "sha256": sha256(request)},
            "source": {"path": str(source), "sha256": sha256(source)},
        }
        r = SimpleNamespace(
            root=self.root,
            session="fixture",
            runtime_error=None,
            sub=object(),
            transition=None,
            flyover=None,
            tour=None,
            capture_hold=None,
            recorder=SimpleNamespace(busy=False),
            recording=SimpleNamespace(active=False),
            playing=True,
            rate=10.0,
            focus="VERITAS",
            preset="inspector_overview",
            eye=np.zeros(3),
            rotation=np.eye(3),
            view=SimpleNamespace(resolution=(2464, 2056)),
            snapshot={"et": 10.0, "branch": "world"},
            physics=SimpleNamespace(provider=object()),
            encounter=SimpleNamespace(service=object(), packet={"branch": "inspector"}),
            timeline=object(),
            transport=object(),
            activity=SimpleNamespace(emit=Mock()),
            identity=lambda: {"session": "fixture"},
        )
        r.camera = SimpleNamespace(
            GetHorizontalApertureAttr=lambda: SimpleNamespace(Get=lambda: 16.0),
            GetVerticalApertureAttr=lambda: SimpleNamespace(Get=lambda: 12.0),
            GetFocalLengthAttr=lambda: SimpleNamespace(Get=lambda: 24.0),
        )
        factory = SimpleNamespace(key="fixture-key", directory=self.root)
        r.terrain = SimpleNamespace(
            ready=True, closed=False, factory=factory, route_preparation_futures=[], pool=SimpleNamespace(submit=Mock(side_effect=self.submit))
        )
        self.runtime = r
        self.worker = Future()
        self.updates = 0
        self.cancel = None
        self.progress = None
        self.behavior = "cancel"
        self.modules = {}
        module = types.ModuleType("observatory.flyover")
        module.__file__ = str(STUDY / "src/observatory/flyover.py")
        module.SurfaceRoute = lambda *args: SimpleNamespace(parameters=dict(self.parameters))
        module.prepare_route = Mock()

        def retain(terrain, future):
            terrain.route_preparation_futures.append(future)
            return future

        module.retain_preparation = retain
        self.modules["observatory.flyover"] = module
        for name in ("surface_route", "terrain_planner", "terrain_tiles"):
            module = types.ModuleType("observatory." + name)
            module.__file__ = str(STUDY / "src/observatory" / f"{name}.py")
            self.modules[module.__name__] = module

    def submit(self, function, route, focal_pixels, tangents, progress_path, cancel):
        self.submitted = (function, route, focal_pixels, tangents)
        self.progress = progress_path
        self.cancel = cancel
        self.worker.set_running_or_notify_cancel()
        return self.worker

    async def update(self):
        self.updates += 1
        self.runtime.snapshot["et"] += 1.0
        if self.behavior == "cancel":
            if self.updates == 1:
                atomic_json(self.progress, {"phase": "selecting terrain", "completed": 1, "total": 54})
            elif self.cancel.is_set():
                atomic_json(self.progress, {"phase": "cancelled", "reason": "surface route preparation cancelled"})
                self.worker.set_exception(WorkerCancelledError("surface route preparation cancelled"))
        elif self.behavior == "complete":
            atomic_json(self.progress, {"phase": "terrain prepared", "completed": 54, "total": 54})
            self.worker.set_result({"complete": True})
        elif self.behavior == "failure":
            atomic_json(self.progress, {"phase": "failed", "error": "real worker failure"})
            self.worker.set_exception(OSError("real worker failure"))

    async def execute(self):
        with patch.dict(sys.modules, self.modules):
            return await self.namespace["route_reporting_checks"](self.config, self.runtime, self.update)

    async def test_observes_real_worker_progress_before_requesting_cooperative_cancel(self):
        r = self.runtime
        before = {name: getattr(r, name) for name in ("physics", "encounter", "camera", "terrain", "recorder", "transport", "timeline", "sub")}
        result = await self.execute()
        record = json.loads(Path(result["path"]).read_text())
        self.assertEqual(result["status"], "passed")
        self.assertTrue(self.cancel.is_set())
        self.assertEqual(record["cancel_requested_after_progress"]["preparation"]["completed"], 1)
        self.assertFalse(record["cancel_requested_after_progress"]["cancel_requested"])
        self.assertTrue(record["final"]["worker_done"])
        self.assertEqual(record["physical_actions"], [])
        self.assertEqual(record["camera_actions"], [])
        self.assertEqual(record["window_actions"], [])
        self.assertTrue(record["worker_retained_by_terrain"])
        self.assertTrue(r.playing)
        self.assertEqual(r.rate, 10.0)
        self.assertGreater(r.snapshot["et"], 10.0)
        for name, value in before.items():
            self.assertIs(getattr(r, name), value)
        self.assertEqual(self.submitted[2], 2464 * 24 / 16)
        self.assertEqual(self.submitted[3], (16 / 48, 12 / 48))
        self.assertEqual(self.submitted[1].parameters, self.parameters)

    async def test_changed_source_or_request_refuses_before_submitting_work(self):
        for name in ("source", "request"):
            before = self.config[name]["sha256"]
            self.config[name]["sha256"] = "changed"
            with self.subTest(name=name), self.assertRaisesRegex(ValueError, "source changed"):
                await self.execute()
            self.config[name]["sha256"] = before
        self.runtime.terrain.pool.submit.assert_not_called()

    async def test_active_route_or_capture_refuses_without_cancelling_unrelated_work(self):
        pending = Future()
        self.runtime.terrain.route_preparation_futures = [pending]
        with self.assertRaisesRegex(RuntimeError, "previous route"):
            await self.execute()
        self.assertFalse(pending.cancelled())
        self.runtime.terrain.route_preparation_futures = []
        self.runtime.recorder.busy = True
        with self.assertRaisesRegex(RuntimeError, "scientific capture"):
            await self.execute()
        self.runtime.terrain.pool.submit.assert_not_called()

    async def test_fast_completion_is_inconclusive_not_a_false_cancellation_pass(self):
        self.behavior = "complete"
        result = await self.execute()
        self.assertTrue(result["status"].startswith("inconclusive"))
        self.assertFalse(self.cancel.is_set())

    async def test_real_failure_propagates_with_terminal_evidence(self):
        self.behavior = "failure"
        with self.assertRaisesRegex(OSError, "real worker failure"):
            await self.execute()
        record = json.loads(Path(self.runtime.native_flyover_validation["result"]).read_text())
        self.assertEqual(record["status"], "failed")
        self.assertEqual(record["error"]["type"], "OSError")
        self.assertTrue(record["final"]["worker_done"])
        self.assertTrue(self.cancel.is_set())

    async def test_stall_keeps_future_owned_and_records_liveness_before_returning(self):
        self.behavior = "stall"
        self.config.update(stall_seconds=1.0, progress_seconds=0.25)
        clock = iter(float(value) for value in range(30))
        with patch.object(time, "perf_counter", side_effect=lambda: next(clock)), self.assertRaisesRegex(RuntimeError, "stopped reporting progress"):
            await self.execute()
        directory = Path(self.runtime.native_flyover_validation["directory"])
        self.assertTrue((directory / "stall.json").is_file())
        self.assertTrue(self.worker.running())
        self.assertIn(self.worker, self.runtime.terrain.route_preparation_futures)
        self.assertTrue(self.cancel.is_set())
        self.assertFalse(self.worker.cancelled())


if __name__ == "__main__":
    unittest.main()
