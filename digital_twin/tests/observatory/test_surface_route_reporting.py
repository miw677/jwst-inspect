"""Keep native route progress separate from cancellation and genuine failures."""

import contextlib
import io
import json
import tempfile
import threading
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from observatory.common import atomic_json
from observatory.surface_route import CancelledError, prepare_route


class SurfaceRouteReportingTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.progress = self.root / "preparation.json"
        self.cancel = threading.Event()
        self.output = io.StringIO()
        self.errors = io.StringIO()
        factory = SimpleNamespace(root=self.root, directory=self.root / "terrain", key="test-only-route", build=self.build)
        self.route = SimpleNamespace(
            factory=factory,
            body="Earth",
            model=SimpleNamespace(a=10.0),
            altitude=10.0,
            span=1.0,
            parameters={"body": "Earth", "qualification": "analytic reporting fixture"},
            pose=lambda value: {"eye": np.array([10.0, 0, 0]), "rotation": np.eye(3), "longitude_deg": float(value), "latitude_deg": 0.0},
        )
        self.selection = {"desired": {("Earth", (0, 0, 0))}, "maximum_bound_px": 1.0, "source_resolution_limited": False}

    def build(self, body, key):
        directory = self.root / "tile"
        atomic_json(directory / "manifest.json", {"qualification": "analytic reporting fixture", "tile": key})
        return {"directory": str(directory)}

    def run_route(self):
        with (
            contextlib.redirect_stdout(self.output),
            contextlib.redirect_stderr(self.errors),
            patch("observatory.surface_route.roots", return_value=[(0, 0, 0)]),
            patch("observatory.surface_route.TerrainPlanner") as planner,
        ):
            planner.return_value.select.return_value = self.selection
            return prepare_route(self.route, 100.0, (0.5, 0.5), self.progress, self.cancel)

    def test_success_and_both_progress_bars_use_stdout(self):
        result = self.run_route()
        self.assertEqual(self.errors.getvalue(), "")
        self.assertIn("Earth route viewpoints", self.output.getvalue())
        self.assertIn("Earth route tiles", self.output.getvalue())
        self.assertEqual(json.loads(self.progress.read_text())["phase"], "terrain prepared")
        self.assertEqual(len(result["tiles"]), 1)

    def test_cancel_preserves_cancelled_error_and_terminal_receipt(self):
        self.cancel.set()
        with self.assertRaises(CancelledError):
            self.run_route()
        self.assertEqual(self.errors.getvalue(), "")
        self.assertIn("Surface route cancelled", self.output.getvalue())
        self.assertEqual(json.loads(self.progress.read_text())["phase"], "cancelled")
        self.assertFalse(list((self.root / "outputs/terrain/routes").glob("*/manifest.json")))

    def test_real_failure_remains_stderr_and_propagates_unchanged(self):
        failure = ValueError("source checksum changed")
        self.route.factory.build = lambda *args: (_ for _ in ()).throw(failure)
        with self.assertRaises(ValueError) as raised:
            self.run_route()
        self.assertIs(raised.exception, failure)
        self.assertIn("Surface route failed", self.errors.getvalue())
        self.assertNotIn("route viewpoints", self.errors.getvalue())
        receipt = json.loads(self.progress.read_text())
        self.assertEqual(receipt["phase"], "failed")
        self.assertIn("source checksum changed", receipt["traceback"])

    def test_receipt_io_failure_does_not_replace_the_original_outcome(self):
        for failure in (CancelledError("navigation interrupted"), ValueError("source unavailable")):
            with (
                self.subTest(type=type(failure).__name__),
                patch("observatory.surface_route._prepare_route", side_effect=failure),
                patch("observatory.surface_route.atomic_json", side_effect=OSError("receipt storage unavailable")),
            ):
                with self.assertRaises(type(failure)) as raised:
                    self.run_route()
                self.assertIs(raised.exception, failure)
                self.assertIn("receipt storage unavailable", self.errors.getvalue())


if __name__ == "__main__":
    unittest.main()
