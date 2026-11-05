import importlib.util
import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

from observatory.pulse_coherence import modulate

MINIMUM, STEP, CAP = 0.02, 0.01, 3.0
WEIGHTS = np.array([1.0, 1.0, 1.0, 10.0, 10.0, 10.0])
# a translation pair along +x whose torques about z cancel, and one thruster that turns the vehicle about +x
COLUMNS = np.array([
    [0.1, 0.1, 0.0],
    [0.0, 0.0, 0.1],
    [0.0, 0.0, 0.0],
    [0.0, 0.0, 0.02],
    [0.0, 0.0, 0.0],
    [0.02, -0.02, 0.0],
])


def run(duty, steps, columns=COLUMNS):
    error, delivered = np.zeros(6), np.zeros(6)
    remaining = np.zeros(columns.shape[1])
    firings = []
    for _ in range(steps):
        fire = np.zeros(columns.shape[1], dtype=bool)
        modulate(fire, (remaining <= 0) & (duty > 0), error, columns, duty, STEP, MINIMUM, WEIGHTS, CAP)
        remaining[fire] = MINIMUM
        on = np.minimum(STEP, remaining) / STEP
        remaining = np.maximum(0.0, remaining - STEP)
        delivered += columns @ on * STEP
        firings.append(fire.copy())
    return delivered, error, firings


class WrenchModulatorTests(unittest.TestCase):
    def test_the_delivered_wrench_follows_the_command(self):
        duty, steps = np.array([0.07, 0.07, 0.03]), 5000
        delivered, _, _ = run(duty, steps)
        commanded = COLUMNS @ duty * STEP * steps
        largest = max(np.linalg.norm(WEIGHTS * COLUMNS[:, i]) for i in range(COLUMNS.shape[1]))
        self.assertLessEqual(np.linalg.norm(WEIGHTS * (commanded - delivered)), (CAP + 1) * largest * MINIMUM)

    def test_a_cancelling_pair_fires_together(self):
        _, _, firings = run(np.array([0.1, 0.1, 0.0]), 400)
        pair = [fire[:2].tolist() for fire in firings if fire[:2].any()]
        self.assertTrue(pair)
        self.assertTrue(all(row == [True, True] for row in pair), pair[:5])

    def test_the_error_stays_within_its_cap(self):
        error = np.full(6, 50.0)
        modulate(np.zeros(3, dtype=bool), np.zeros(3, dtype=bool), error, COLUMNS, np.zeros(3), STEP, MINIMUM, WEIGHTS, CAP)
        largest = max(np.linalg.norm(WEIGHTS * COLUMNS[:, i]) for i in range(COLUMNS.shape[1]))
        self.assertLessEqual(np.linalg.norm(WEIGHTS * error), CAP * largest * MINIMUM * (1 + 1e-12))

    @unittest.skipUnless(importlib.util.find_spec("numba"), "the compiled modulator needs numba in this interpreter")
    def test_the_compiled_modulator_matches_the_reference(self):
        from observatory.encounter_kernel import modulate as compiled

        generator = np.random.default_rng(50)
        for _ in range(200):
            count = int(generator.integers(2, 12))
            columns = generator.normal(scale=0.05, size=(6, count))
            duty = np.where(generator.random(count) < 0.6, generator.uniform(0.0, 0.3, size=count), 0.0)
            candidates = (duty > 0) & (generator.random(count) < 0.8)
            start = generator.normal(scale=0.002, size=6)
            left_fire, right_fire = np.zeros(count, dtype=bool), np.zeros(count, dtype=bool)
            left_error, right_error = start.copy(), start.copy()
            left = modulate(left_fire, candidates, left_error, columns, duty, STEP, MINIMUM, WEIGHTS, CAP)
            right = compiled(right_fire, candidates, right_error, columns, duty, STEP, MINIMUM, WEIGHTS, CAP)
            self.assertEqual(left, right)
            self.assertEqual(left_fire.tolist(), right_fire.tolist())
            np.testing.assert_array_equal(left_error, right_error)


if __name__ == "__main__":
    unittest.main()
