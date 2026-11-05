"""Check pure playback lifecycle and pose selection independently of native renderer acceptance."""

import ast
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np

from observatory.common import knob
from observatory.display_pose import DisplayPoseBuffer


def state_at(seconds):
    return {"et": 1000.0 + seconds, "branch": "analytic-lifecycle", "mode": "dynamics",
            "states": np.array([[1e11 + seconds**3, 0, 0, 3 * seconds**2, 0, 0]], dtype=float),
            "orientations": {"tracked_body": np.eye(3)}, "active": np.array([True]), "clock": {"et": 1000.0 + seconds}}


def runtime_controls():
    path = Path(__file__).resolve().parents[2] / "src/observatory/runtime.py"
    tree = ast.parse(path.read_text())
    runtime = next(node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == "Runtime")
    runtime.body = [node for node in runtime.body if isinstance(node, ast.FunctionDef) and node.name in {"play", "pause", "prepare_display_pose", "track_view"}]
    namespace = {"np": np, "knob": knob, "FRAMING_TARGETS": (), "__package__": "observatory"}
    exec(compile(ast.Module(body=[runtime], type_ignores=[]), str(path), "exec"), namespace)
    result = namespace["Runtime"]()
    result.playing = True
    result.transport = SimpleNamespace(effective_playing=True)
    result.transport.set_playing = lambda value, owner: setattr(result.transport, "effective_playing", value)
    result.transport_status = lambda: {"playing": result.playing}
    result.timeline = SimpleNamespace(sync=Mock())
    result.require_builtin_owner = Mock()
    result.encounter = None
    result.physics = SimpleNamespace(future=None)
    result.calendar_task = None
    result.recording = SimpleNamespace(active=False)
    result.transition = None
    result.capture_hold = None
    result.snapshot = state_at(2)
    result.ref = SimpleNamespace(indices={"tracked_body": 0}, clock=lambda et: {"et": et})
    result.focus, result.preset = "tracked_body", "overview"
    result.eye = result.snapshot["states"][0, :3] + [10.0, 20.0, 30.0]
    result.target = result.snapshot["states"][0, :3].copy()
    result.rotation = np.eye(3)
    result.camera_owned = True
    result.follow_enabled = True
    result.display_buffer = DisplayPoseBuffer(headroom=1, quantile=1, clock="arrival")
    for second in range(3):
        result.display_buffer.push(state_at(second), now=second)
    result.display_source = (result.snapshot, None)
    return result


class DisplayLifecycleTests(unittest.TestCase):
    def prepare(self, runtime, now, **kwargs):
        with patch("observatory.display_pose.time.perf_counter", return_value=now):
            runtime.prepare_display_pose(**kwargs)

    def test_pause_drains_to_latest_without_changing_authoritative_state(self):
        r = runtime_controls()
        self.prepare(r, 2.5)
        expected = r.snapshot["states"].copy()
        r.pause()
        self.prepare(r, 2.75)
        self.assertTrue(r.display_draining)
        self.assertEqual(r.display_status["display_et"], 1001.75)
        self.assertFalse(r.playing)
        self.prepare(r, 3.0)
        self.assertFalse(r.display_draining)
        self.assertFalse(r.display_status["presentation_only"])
        self.assertIs(r.display_snapshot, r.snapshot)
        np.testing.assert_array_equal(r.snapshot["states"], expected)

    def test_long_pause_is_not_an_arrival_gap_on_resume(self):
        r = runtime_controls()
        self.prepare(r, 2.5)
        r.pause()
        self.prepare(r, 3.0)
        with patch("observatory.display_pose.time.perf_counter", return_value=100.0):
            r.play()
        self.assertEqual(len(r.display_buffer.samples), 1)
        self.assertEqual(len(r.display_buffer.gaps), 0)
        r.snapshot = state_at(3)
        r.display_buffer.push(r.snapshot, now=101.0)
        r.display_source = (r.snapshot, None)
        self.prepare(r, 101.0)
        self.assertEqual(r.display_status["buffer_delay_s"], 1.0)
        self.assertEqual(r.display_status["epoch_age_s"], 1.0)

    def test_rapid_resume_preserves_unfinished_drain_instead_of_snapping(self):
        r = runtime_controls()
        self.prepare(r, 2.5)
        resets = r.display_buffer.reset_count
        r.pause()
        self.prepare(r, 2.6)
        with patch("observatory.display_pose.time.perf_counter", return_value=2.6):
            r.play()
        self.prepare(r, 2.7)
        self.assertEqual(r.display_buffer.reset_count, resets)
        self.assertEqual(r.display_status["display_et"], 1001.7)
        self.assertFalse(r.display_draining)

    def test_pause_waits_for_pending_accepted_state_before_finishing_drain(self):
        r = runtime_controls()
        self.prepare(r, 2.5)
        r.physics.future = object()
        r.pause()
        self.prepare(r, 3.0)
        self.assertTrue(r.display_draining)
        r.snapshot = state_at(3)
        r.physics.future = None
        r.display_buffer.push(r.snapshot, now=3.1)
        r.display_source = (r.snapshot, None)
        self.prepare(r, 3.1)
        self.assertTrue(r.display_draining)
        self.assertEqual(r.display_status["display_et"], 1002.0)
        self.prepare(r, 4.3)
        self.assertFalse(r.display_draining)
        self.assertIs(r.display_snapshot, r.snapshot)

    def test_transition_keeps_interpolation_and_follow_compensation(self):
        r = runtime_controls()
        r.transition = {"name": "active-route"}
        self.prepare(r, 2.5)
        self.assertTrue(r.display_status["presentation_only"])
        self.assertEqual(r.display_snapshot["et"], 1001.5)
        np.testing.assert_array_equal(r.display_eye - r.display_snapshot["states"][0, :3], [10, 20, 30])
        np.testing.assert_array_equal(r.display_target, r.display_snapshot["states"][0, :3])

    def test_manual_camera_keeps_object_smoothing_without_camera_compensation(self):
        r = runtime_controls()
        r.camera_owned = False
        self.prepare(r, 2.5)
        self.assertEqual(r.display_snapshot["et"], 1001.5)
        np.testing.assert_array_equal(r.display_eye, r.eye)
        np.testing.assert_array_equal(r.display_rotation, r.rotation)

    def test_science_materialization_ends_drain_and_excludes_capture_walltime(self):
        r = runtime_controls()
        self.prepare(r, 2.5)
        r.pause()
        self.prepare(r, 2.6, force_authoritative=True)
        self.assertFalse(r.display_draining)
        self.assertIs(r.display_snapshot, r.snapshot)
        self.assertFalse(r.display_status["presentation_only"])
        r.playing = r.transport.effective_playing = True
        self.prepare(r, 100.0)
        self.assertEqual(len(r.display_buffer.samples), 1)
        self.assertEqual(r.display_status["buffer_delay_s"], 0.0)
        self.assertEqual(r.display_status["display_et"], r.snapshot["et"])


if __name__ == "__main__":
    unittest.main()
