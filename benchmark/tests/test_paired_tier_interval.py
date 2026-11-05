"""Paired Tier 1 vs Tier 2 interval: the per-frame statistics reproduce the headline, and the paired bootstrap
sees a constant gap as a tight, strictly positive interval."""
import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src/perception"))
import paired_tier_interval as PT  # noqa: E402
import metrics as M  # noqa: E402


class PairedIntervalTests(unittest.TestCase):
    def test_stats_reproduce_the_confusion_iou(self):
        rng = np.random.default_rng(0)
        confs = []
        for _ in range(5):
            c = M.Confusion(4).update(rng.integers(0, 4, 500), rng.integers(0, 4, 500))
            confs.append(c)
        st = PT.confusions_to_stats(confs, 4)
        agg = M.Confusion(4)
        for c in confs:
            agg.merge(c)
        for k in range(4):
            tp, fp, fn = st.sum(0)[k]
            self.assertAlmostEqual(tp / (tp + fp + fn), agg.iou(k))

    def test_constant_gap_gives_a_tight_positive_interval(self):
        rng = np.random.default_rng(1)
        n, nc = 200, 4
        base = rng.integers(50, 150, size=(n, nc, 3))
        better = base.copy()
        better[:, :, 0] += 60          # more true positives everywhere, same FP/FN -> higher IoU on every frame
        stats = {"tier1_seed1": base, "tier2_seed1": better, "tier1_seed2": base + 1, "tier2_seed2": better + 1}
        pairs = [("tier2_seed1", "tier1_seed1", "seed1"), ("tier2_seed2", "tier1_seed2", "seed2")]
        r = PT.paired_bootstrap(stats, pairs, core_ids=[1, 2], obj_ids=[1, 2, 3], n_boot=300, seed=0)
        d = r["differences"]["seed_mean"]["mIoU_core"]
        self.assertGreater(d["point"], 0)
        self.assertGreater(d["interval"]["lo"], 0)
        self.assertLess(d["interval"]["hi"] - d["interval"]["lo"], 0.05)
        self.assertEqual(d["interval"]["share_positive"], 1.0)
        self.assertEqual(r["n_frames"], n)

    def test_identical_models_centre_on_zero(self):
        rng = np.random.default_rng(2)
        s = rng.integers(0, 200, size=(50, 3, 3))
        r = PT.paired_bootstrap({"tier1_seed1": s, "tier2_seed1": s.copy()}, [("tier2_seed1", "tier1_seed1", "seed1")], [1, 2], [1, 2], n_boot=50)
        self.assertEqual(r["differences"]["seed1"]["mIoU_core"]["point"], 0.0)
        self.assertEqual(r["differences"]["seed1"]["mIoU_core"]["interval"]["lo"], 0.0)


if __name__ == "__main__":
    unittest.main()
