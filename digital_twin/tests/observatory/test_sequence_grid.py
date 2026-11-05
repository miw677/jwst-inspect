"""Epoch grid of scientific sequences: contiguous frames, capture windows and their closure."""

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

from observatory.sequence_grid import frame_indices, window_closure  # noqa: E402

IDENTITY = {"branch": "inspector", "environment_branch": "world", "solver_owner": "fixture"}


def windowed(**changes):
    record = {
        "initial_et": 100.0,
        "step_tdb_seconds": 30.0,
        "capture_window": {"phases": ["survey"], "require_target_in_frame": True},
        "encounter_identity": dict(IDENTITY),
        "frames": [{"index": 2, "et": 160.0}, {"index": 4, "et": 220.0}],
        "skipped": [{"index": 0}, {"index": 1}, {"index": 3}],
        "next_index": 5,
        "completion": {"reason": "capture_window_closed", "et": 250.0, "phase": "retreat"},
    }
    record.update(changes)
    return record


class FrameGridTest(unittest.TestCase):
    def test_a_sequence_without_a_window_needs_contiguous_frames_from_zero(self):
        self.assertEqual(frame_indices({"frames": [{"index": 0}, {"index": 1}]}), [0, 1])
        with self.assertRaisesRegex(ValueError, "not contiguous"):
            frame_indices({"frames": [{"index": 1}]})

    def test_a_window_partitions_every_epoch_below_next_index_into_photographed_and_skipped(self):
        self.assertEqual(frame_indices(windowed()), [2, 4])
        for changes in ({"next_index": 6}, {"skipped": [{"index": 0}, {"index": 3}]}, {"skipped": [{"index": 0}, {"index": 1}, {"index": 2}, {"index": 3}]}, {"frames": [{"index": 4}, {"index": 2}]}):
            with self.assertRaisesRegex(ValueError, "partition"):
                frame_indices(windowed(**changes))


class WindowClosureTest(unittest.TestCase):
    last = {**IDENTITY, "status": "running", "phase": "survey", "et": 220.0}

    def test_closure_at_the_next_cadence_epoch_after_the_window_is_completion(self):
        self.assertEqual(window_closure(windowed(), self.last), {"reason": "capture_window_closed", "phase": "retreat", "et": 250.0, "closing_packet": False})
        closing = {**IDENTITY, "status": "running", "phase": "retreat", "et": 250.0}
        self.assertTrue(window_closure(windowed(completion={"reason": "capture_window_closed", "et": 250.0, "phase": "retreat", "packet": closing}), self.last)["closing_packet"])

    def test_closure_inside_the_window_by_abort_or_off_cadence_is_refused(self):
        for completion in ({"reason": "capture_window_closed", "et": 250.0, "phase": "survey"}, {"reason": "capture_window_closed", "et": 250.0, "phase": "abort"}):
            with self.assertRaisesRegex(ValueError, "closed in phase"):
                window_closure(windowed(completion=completion), self.last)
        with self.assertRaisesRegex(ValueError, "cadence epoch"):
            window_closure(windowed(completion={"reason": "capture_window_closed", "et": 280.0, "phase": "retreat"}), self.last)
        with self.assertRaisesRegex(ValueError, "did not close"):
            window_closure(windowed(completion={"reason": "encounter_complete"}), self.last)

    def test_the_last_photograph_must_be_the_recorded_encounter_running_inside_the_window(self):
        for packet in ({**self.last, "branch": "other"}, {**self.last, "phase": "approach"}, {**self.last, "status": "aborted"}, {**self.last, "et": 190.0}):
            with self.assertRaisesRegex(ValueError, "last photograph"):
                window_closure(windowed(), packet)
        closing = {**IDENTITY, "status": "running", "phase": "survey", "et": 250.0}
        with self.assertRaisesRegex(ValueError, "closing packet"):
            window_closure(windowed(completion={"reason": "capture_window_closed", "et": 250.0, "phase": "retreat", "packet": closing}), self.last)


if __name__ == "__main__":
    unittest.main()
