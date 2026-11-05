"""The motion metrics tell a smooth track from a stepped one and count hitches and fresh world states."""

import unittest

import numpy as np

from observatory.motion_metrics import epoch_cadence, frame_stats, jitter, summarize


def rows(times, positions, committed):
    return [
        {
            "t_s": float(t),
            "et": float(i),
            "committed": bool(c),
            "playing": True,
            "transition": False,
            "curtain": False,
            "render_fps": 60.0,
            "physics_pending": False,
            "veritas_px": list(p),
        }
        for i, (t, p, c) in enumerate(zip(times, positions, committed, strict=True))
    ]


class MotionMetricsTests(unittest.TestCase):
    def test_a_smooth_track_has_no_residual_and_a_stepped_one_does(self):
        t = np.arange(0, 4, 1 / 60)
        smooth = np.c_[100 + 50 * t, 200 + 5 * t**2]
        # the same path held for five frames at a time, as a world state that lands at 12 Hz
        stepped = smooth[(np.arange(len(t)) // 5) * 5]
        clean, steps = jitter(t, smooth), jitter(t, stepped)
        self.assertLess(clean["rms_residual_px"], 1e-6)
        self.assertEqual(clean["frozen_step_fraction"], 0.0)
        self.assertGreater(steps["rms_residual_px"], 0.5)
        self.assertGreater(steps["frozen_step_fraction"], 0.7)
        # one cut frame in an otherwise smooth track neither freezes it nor hides a steady motion
        cut = smooth.copy()
        cut[120:] += [800.0, 0.0]
        once = jitter(t, cut)
        self.assertLess(once["frozen_step_fraction"], 0.02)
        self.assertEqual(once["jump_steps"], 1)

    def test_frame_stats_count_hitches_and_cadence_counts_fresh_states(self):
        t = np.r_[np.arange(0, 1, 1 / 60), 1.2 + np.arange(0, 1, 1 / 60)]
        committed = [index % 3 == 0 for index in range(len(t))]
        probe = rows(t, np.zeros((len(t), 2)), committed)
        stats = frame_stats(probe)
        self.assertEqual(stats["hitches"], 1)
        self.assertGreater(stats["frame_ms_max"], 200.0)
        cadence = epoch_cadence(probe)
        self.assertAlmostEqual(cadence["new_epoch_fraction"], sum(committed) / len(t), places=6)
        summary = summarize(probe)
        self.assertIn("veritas_px", summary["tracks"])

    def test_an_operator_cut_is_not_scored_as_a_jump(self):
        t = np.arange(0, 4, 1 / 60)
        path = np.c_[100 + 50 * t, 200 + 5 * t**2]
        path[len(t) // 2 :] += [400.0, 0.0]
        probe = rows(t, path, [True] * len(t))
        uncut = summarize(probe)["tracks"]["veritas_px"]
        probe[len(t) // 2]["cut"] = True
        cut = summarize(probe)["tracks"]["veritas_px"]
        self.assertEqual(uncut["jump_steps"], 1)
        self.assertEqual(cut["jump_steps"], 0)
        self.assertLess(cut["rms_residual_px"], 0.01)

    def test_the_shown_epoch_separates_a_smooth_display_from_stepped_states(self):
        t = np.arange(0, 2, 1 / 60)
        probe = rows(t, np.zeros((len(t), 2)), [index % 4 == 0 for index in range(len(t))])
        for index, row in enumerate(probe):
            row["et"] = float(index // 4 * 4)
            row["shown_et"] = float(index)
        smooth = epoch_cadence(probe)
        self.assertEqual(smooth["shown_new_fraction"], 1.0)
        self.assertAlmostEqual(smooth["shown_advance_cv"], 0.0, places=9)
        for row in probe:
            row["shown_et"] = row["et"]
        stepped = epoch_cadence(probe)
        self.assertLess(stepped["shown_new_fraction"], 0.3)
        self.assertGreater(stepped["shown_advance_cv"], 1.0)


if __name__ == "__main__":
    unittest.main()
