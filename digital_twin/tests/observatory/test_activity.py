"""Preserve immutable physical metadata as structured action evidence."""

import json
import sys  # noqa: F401  names reached through exec namespaces built from globals()
import tempfile
import unittest
from pathlib import Path  # noqa: F401  names reached through exec namespaces built from globals()
from types import MappingProxyType

from observatory.common import Activity


class ActivityTests(unittest.TestCase):
    def test_immutable_epoch_is_structured_in_log_and_operation_reply(self):
        with tempfile.TemporaryDirectory() as directory:
            activity = Activity(directory)
            epoch = MappingProxyType({"utc": "reference", "nested": MappingProxyType({"et": 1.0})})
            activity.emit("action.completed", operation="capture", result={"physical_epoch": epoch})
            reply = activity.operation("capture")
            self.assertEqual(json.loads(json.dumps(reply))["result"]["physical_epoch"], {"utc": "reference", "nested": {"et": 1.0}})
            self.assertEqual(json.loads(activity.path.read_text()), reply)
            reply["result"]["physical_epoch"]["utc"] = "modified"
            self.assertEqual(activity.operation("capture")["result"]["physical_epoch"]["utc"], "reference")

    def test_sampled_events_reach_the_file_every_time_and_the_console_once_per_interval(self):
        import contextlib
        import io

        with tempfile.TemporaryDirectory() as directory:
            activity = Activity(directory)
            echoed = io.StringIO()
            with contextlib.redirect_stdout(echoed):
                for _ in range(5):
                    activity.emit("physics.snapshot", et=1.0)
                activity.emit("action.started", operation="op", action="focus")
                activity.echo_state["physics.snapshot"]["last"] -= 10.0
                activity.emit("physics.snapshot", et=2.0)
            rows = [json.loads(line) for line in activity.path.read_text().splitlines()]
            self.assertEqual([row["event"] for row in rows].count("physics.snapshot"), 6, "every row is in the file")
            lines = [json.loads(line.split(" ", 1)[1]) for line in echoed.getvalue().splitlines()]
            snapshots = [line for line in lines if line["event"] == "physics.snapshot"]
            self.assertEqual(len(snapshots), 2, "the Console saw the first row and one sample after the interval")
            self.assertEqual(snapshots[1]["echo_suppressed_rows"], 4)
            self.assertNotIn("echo_suppressed_rows", snapshots[0])
            self.assertEqual(sum(line["event"] == "action.started" for line in lines), 1, "action events are never sampled")

    def test_a_refused_action_keeps_its_error_status_and_reaches_the_console_as_a_warning(self):
        from types import SimpleNamespace
        from unittest.mock import Mock, patch

        from observatory.common import ActionRefused

        def early():
            raise ActionRefused("wait for the requested startup epoch and first rendered frame")

        def broken():
            raise RuntimeError("provider crashed")

        carb = SimpleNamespace(log_info=Mock(), log_warn=Mock(), log_error=Mock())
        with tempfile.TemporaryDirectory() as directory, patch.dict(sys.modules, {"carb": carb}):
            activity = Activity(directory)
            refused = activity.action("play", "isaac_toolbar", {}, early, dict)
            self.assertEqual((refused["status"], refused["refused"]), ("error", True))
            self.assertNotIn("traceback", refused)
            self.assertEqual(activity.operation(refused["operation"])["event"], "action.failed")
            carb.log_error.assert_not_called()
            self.assertEqual(carb.log_warn.call_count, 1)
            failed = activity.action("play", "isaac_toolbar", {}, broken, dict)
            self.assertNotIn("refused", failed)
            self.assertEqual(carb.log_error.call_count, 1)

    def test_preexisting_operation_keeps_nested_structure_on_read(self):
        with tempfile.TemporaryDirectory() as directory:
            activity = Activity(directory)
            activity.operations["old"] = {"result": MappingProxyType({"et": 1.0})}
            self.assertEqual(json.loads(json.dumps(activity.operation("old"))), {"result": {"et": 1.0}})


if __name__ == "__main__":
    unittest.main()
