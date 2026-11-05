"""The native path batch refuses another owner's lines but repaints or releases a batch Kit emptied."""

import importlib
import sys
import unittest
from types import ModuleType, SimpleNamespace
from unittest.mock import patch


class Batch:
    def __init__(self):
        self.lines = 0
        self.released = False

    def get_num_lines(self):
        return self.lines

    def clear_lines(self):
        self.lines = 0

    def draw_lines(self, starts, ends, colors, widths):
        self.lines += len(starts)


class NativePathLinesTests(unittest.TestCase):
    def setUp(self):
        self.batch = Batch()
        debug_draw = ModuleType("isaacsim.util.debug_draw")
        debug_draw._debug_draw = SimpleNamespace(
            acquire_debug_draw_interface=lambda: self.batch, release_debug_draw_interface=lambda draw: setattr(draw, "released", True)
        )
        manager = SimpleNamespace(is_extension_enabled=lambda name: True)
        app = ModuleType("omni.kit.app")
        app.get_app = lambda: SimpleNamespace(get_extension_manager=lambda: manager)
        omni = ModuleType("omni")
        kit = ModuleType("omni.kit")
        omni.kit, kit.app = kit, app
        modules = {"isaacsim.util.debug_draw": debug_draw, "omni": omni, "omni.kit": kit, "omni.kit.app": app}
        patcher = patch.dict(sys.modules, modules)
        patcher.start()
        self.addCleanup(patcher.stop)
        sys.modules.pop("observatory.overlay_native", None)
        self.lines = importlib.import_module("observatory.overlay_native").NativePathLines()
        segment = ([(0.0, 0.0, 0.0)] * 11, [(1.0, 0.0, 0.0)] * 11, [(1.0, 1.0, 1.0, 1.0)] * 11, [2.0] * 11)
        self.lines.update(segment)

    def test_close_releases_a_batch_the_quit_sequence_already_emptied(self):
        self.batch.lines = 0
        self.lines.close()
        self.assertTrue(self.batch.released)
        self.assertEqual(self.lines.metrics["host_clears"], 1)

    def test_a_timeline_stop_that_empties_the_batch_is_repainted(self):
        self.batch.lines = 0
        self.lines.update(self.lines.payload)
        self.assertEqual((self.batch.lines, self.lines.count), (11, 11))
        self.assertEqual(self.lines.metrics["host_clears"], 1)

    def test_close_clears_and_releases_its_own_lines(self):
        self.lines.close()
        self.assertEqual(self.batch.lines, 0)
        self.assertTrue(self.batch.released)
        self.assertNotIn("host_clears", self.lines.metrics)

    def test_foreign_lines_are_still_refused(self):
        self.batch.lines += 3
        with self.assertRaisesRegex(RuntimeError, "ownership changed: expected=11 detected=14"):
            self.lines.close()
        self.assertFalse(self.batch.released)


if __name__ == "__main__":
    unittest.main()
