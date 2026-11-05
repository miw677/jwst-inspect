"""Frame flip counting: steady motion under encoder noise is not a flip; a rendered frame that leaves and returns is one."""

import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools/observatory"))

from count_frame_flips import judge, knobs  # noqa: E402

SIZE, SQUARE, REPEAT, FPS = 100, 20, 2, 60.0


def capture(rendered, *, missing=None, seed=50):
    """Capture frames of a square drifting one pixel per rendered frame, each rendered frame repeated as a 60 fps capture repeats a 30 fps render, under encoder noise."""
    noise = np.random.default_rng(seed)
    frames = []
    for index in range(rendered):
        image = np.full((SIZE, SIZE), 8, np.int16)
        if index != missing:
            image[40:40 + SQUARE, 10 + index:10 + index + SQUARE] = 200
        for _ in range(REPEAT):
            frames.append(np.clip(image + noise.integers(-3, 4, image.shape), 0, 255).astype(np.uint8))
    return np.stack(frames)


class FrameFlipTests(unittest.TestCase):
    def test_steady_motion_collapses_repeats_and_has_no_flip(self):
        result = judge(capture(20), FPS, backend="cpu", settings=knobs())
        self.assertEqual(result["rendered_frames"], 20)
        self.assertEqual(result["flips"], 0)

    def test_a_frame_that_vanishes_and_returns_is_one_flip_at_its_time(self):
        result = judge(capture(20, missing=9), FPS, backend="cpu", settings=knobs())
        self.assertEqual(result["flips"], 1)
        self.assertAlmostEqual(result["flip_times_s"][0], 9 * REPEAT / FPS, places=3)

    def test_a_static_view_is_refused_rather_than_reported_calm(self):
        frames = np.repeat(capture(1), 10, axis=0)
        with self.assertRaisesRegex(RuntimeError, "did not change"):
            judge(frames, FPS, backend="cpu", settings=knobs())


if __name__ == "__main__":
    unittest.main()
