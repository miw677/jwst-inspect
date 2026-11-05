"""Reject stale inspector diagnostics and preserve their scientific qualifications."""

import sys  # noqa: F401  names reached through exec namespaces built from globals()
import unittest
from pathlib import Path  # noqa: F401  names reached through exec namespaces built from globals()

from observatory.force_panel import inspector_diagnostics, inspector_sections


class InspectorDiagnosticsTests(unittest.TestCase):
    def setUp(self):
        self.packet = {
            "et": 1.0,
            "environment_branch": "world",
            "branch": "inspector",
            "solver_owner": "local solver",
            "step_id": 1,
            "phase": "approach",
            "status": "active",
            "actuators": {"allocation_residual": [1.0, 2.0, 3.0, 4.0, 5.0, 6.0]},
            "resources": {},
            "safety": {},
        }

    def test_mismatched_epoch_or_branch_and_absent_packet_are_unavailable(self):
        for packet, epoch, branch in ((None, 1.0, "world"), (self.packet, 2.0, "world"), (self.packet, 1.0, "other")):
            self.assertFalse(inspector_diagnostics(packet, epoch, branch)["available"])

    def test_report_is_detached_partial_truth_with_split_residual_units(self):
        result = inspector_diagnostics(self.packet, 1.0, "world")
        self.assertFalse(result["absolute_total_force_available"])
        self.assertFalse(result["physx_statistics"])
        self.packet["phase"] = "changed"
        self.assertEqual(result["packet"]["phase"], "approach")
        text = "\n".join(text for title, text in inspector_sections(result))
        self.assertIn("(1, 2, 3) N", text)
        self.assertIn("(4, 5, 6) N m", text)
        self.assertIn("not reported", text)
        self.assertIn("privileged simulation truth", text)

    def test_malformed_residual_is_not_mislabeled_as_force(self):
        self.packet["actuators"]["allocation_residual"] = [1.0, 2.0, 3.0]
        with self.assertRaisesRegex(ValueError, "force and torque"):
            inspector_sections(inspector_diagnostics(self.packet, 1.0, "world"))


if __name__ == "__main__":
    unittest.main()
