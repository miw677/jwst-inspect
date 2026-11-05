"""Require real startup capture bytes after render-only initialization."""

import ast
import asyncio
import os
import sys
import tempfile
import time
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch


class StartupRenderTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.path = Path(self.directory.name) / "first_frame.png"
        self.events = []
        self.epoch = 844560719.5
        self.runtime = SimpleNamespace(view=object(), sub=object(), snapshot={"et": self.epoch}, first_frame={}, physics=Mock())
        source = Path(__file__).resolve().parents[2] / "src/exts/dt.solar.observatory/dt_solar_observatory/entrypoint.py"
        tree = ast.parse(source.read_text())
        owner = next(node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == "ObservatoryExtension")
        method = next(node for node in owner.body if isinstance(node, ast.AsyncFunctionDef) and node.name == "_capture_startup_frame")
        namespace = {"time": time}
        exec(compile(ast.Module(body=[method], type_ignores=[]), str(source), "exec"), namespace)
        self.capture = namespace["_capture_startup_frame"]
        self.owner = SimpleNamespace(runtime=self.runtime)
        self.write = True
        self.result = ["LdrColor"]

        async def render():
            self.events.append("render without physics")
            await asyncio.sleep(0)

        def capture(view, path):
            self.assertIs(view, self.runtime.view)
            self.assertEqual(self.events[0], "render without physics")
            self.events.append("capture scheduled")

            async def wait():
                self.events.append("capture returned")
                if self.write:
                    Path(path).write_bytes(b"native-capture-fixture")
                return self.result

            return SimpleNamespace(wait_for_result=wait)

        self.render = Mock(side_effect=render)
        self.capture_api = Mock(side_effect=capture)
        modules = patch.dict(
            sys.modules,
            {
                "isaacsim.core.rendering_manager": SimpleNamespace(RenderingManager=SimpleNamespace(render_async=self.render)),
                "omni.kit.viewport.utility": SimpleNamespace(capture_viewport_to_file=self.capture_api),
            },
        )
        modules.start()
        self.addCleanup(modules.stop)

    async def test_render_precedes_capture_and_preserves_physics_epoch(self):
        await self.capture(self.owner, self.path, self.epoch)
        self.assertTrue(self.path.stat().st_size)
        self.assertEqual(self.events, ["render without physics", "capture scheduled", "capture returned"])
        self.assertEqual(self.runtime.snapshot["et"], self.epoch)
        self.assertFalse(self.runtime.physics.mock_calls)
        self.assertFalse(self.runtime.first_frame)

    async def test_aov_name_without_file_is_not_readiness(self):
        self.write = False
        with patch.dict(os.environ, {"OBS_CAPTURE_WRITE_STALL_S": "0"}):
            with self.assertRaisesRegex(RuntimeError, "writer did not create"):
                await self.capture(self.owner, self.path, self.epoch)
        self.assertFalse(self.runtime.first_frame)

    async def test_empty_file_is_not_readiness(self):
        self.path.touch()
        await self.test_aov_name_without_file_is_not_readiness()

    async def test_capture_without_rgb_is_rejected(self):
        self.result = []
        with self.assertRaisesRegex(RuntimeError, "did not return RGB"):
            await self.capture(self.owner, self.path, self.epoch)

    async def test_changed_physical_epoch_is_rejected(self):
        self.runtime.snapshot["et"] += 1
        with self.assertRaisesRegex(RuntimeError, "physical epoch changed"):
            await self.capture(self.owner, self.path, self.epoch)

    async def test_halted_runtime_is_rejected(self):
        self.runtime.sub = None
        with self.assertRaisesRegex(RuntimeError, "runtime halted"):
            await self.capture(self.owner, self.path, self.epoch)

    async def test_async_file_completion_uses_render_only_updates(self):
        self.write = False

        async def complete():
            self.events.append("render without physics")
            if "capture returned" in self.events:
                self.path.write_bytes(b"completed-native-capture-fixture")

        self.render.side_effect = complete
        await self.capture(self.owner, self.path, self.epoch)
        self.assertEqual(self.render.call_count, 2)
        self.assertFalse(self.runtime.physics.mock_calls)
