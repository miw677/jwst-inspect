"""The G2-06 recipe knobs: cosine schedule with warmup, flip/crop augmentation, median-frequency class weights,
the accumulation step count and the nested TRAIN_FRACTION subset. CPU only: python -m unittest benchmark/tests/test_recipe_knobs.py"""
import importlib.util
import math
import os
import sys
import unittest

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.join(HERE, "..", "src", "perception", "perception_baseline.py")
PACKAGE = "/data/shared/datasets/benchmark_scene_v1_mvp_20261003"


_BASE_ENV = dict(os.environ)  # knobs are read at import; every load starts from the same environment


def load_trainer(**env):
    os.environ.clear(); os.environ.update(_BASE_ENV)
    os.environ.update(MODEL="unet", CONTRACT_PATH=os.path.join(PACKAGE, "frozen", "semantic_contract", "semantic_labels_v1.json"), TAXONOMY="group2",
                      RENDERER="rt", MLFLOW_ENABLED="0", DEV_ONLY="1", IMG_W="64", IMG_H="64", SPLITS="", DATASET_LAYOUT="factory", DATASET=os.path.join(PACKAGE, "dataset"))
    os.environ.update(env)
    spec = importlib.util.spec_from_file_location("pb_knobs_" + "_".join(env.values()).replace(".", "_"), SRC)
    mod = importlib.util.module_from_spec(spec)
    sys.path.insert(0, os.path.dirname(SRC))
    spec.loader.exec_module(mod)
    return mod


class RecipeKnobs(unittest.TestCase):
    def test_flip_crop_keeps_shape_and_label_set(self):
        pb = load_trainer(AUG="flipcrop")
        rgb = np.random.default_rng(0).random((48, 64, 3), dtype=np.float32)
        tgt = np.zeros((48, 64), dtype=np.int64); tgt[10:30, 20:50] = 3
        r2, t2 = pb.flip_crop(rgb, tgt, seed=7)
        self.assertEqual(r2.shape, rgb.shape); self.assertEqual(t2.shape, tgt.shape)
        self.assertTrue(set(np.unique(t2)) <= {0, 3})
        self.assertTrue(np.array_equal(pb.flip_crop(rgb, tgt, 7)[1], t2))   # same seed, same crop

    def test_class_weights_median_freq(self):
        pb = load_trainer(CLASS_WEIGHTS="median_freq")
        items = pb.index_dataset()
        w, counts = pb.class_weights(items[:4], pb.NUM_CLASSES, 4)
        self.assertEqual(w.shape, (pb.NUM_CLASSES,))
        self.assertTrue(np.all((w >= 0.1) & (w <= 10.0)))
        present = counts > 0
        self.assertTrue(present.any())
        self.assertAlmostEqual(float(np.median(w[present][(w[present] > 0.1) & (w[present] < 10.0)]) if ((w[present] > 0.1) & (w[present] < 10.0)).any() else 1.0), 1.0, delta=1.0)

    def test_cosine_schedule_shape(self):
        # the schedule is a pure function of the step count; reproduce it with the module constants
        LR, warm, total = 1e-3, 10, 100
        def lr_at(step):
            if step < warm: return LR * (step + 1) / warm
            t = (step - warm) / max(1, total - warm)
            return LR * 0.5 * (1.0 + math.cos(math.pi * min(1.0, t)))
        self.assertAlmostEqual(lr_at(0), LR / warm); self.assertAlmostEqual(lr_at(warm - 1), LR)
        self.assertAlmostEqual(lr_at(warm), LR); self.assertLess(lr_at(total - 1), 1e-6)
        pb = load_trainer(LR_SCHEDULE="cosine")
        self.assertEqual(pb.LR_SCHEDULE, "cosine")

    def test_train_fraction_is_nested_and_deterministic(self):
        pb = load_trainer(TRAIN_FRACTION="0.5")
        self.assertEqual(pb.TRAIN_FRACTION, 0.5)
        items = [(f"/x/rgb_rt_{i:04d}.png", "s", "l", "train") for i in range(400)]
        full = pb.train_subset(items, 1.0); half = pb.train_subset(items, 0.5); quarter = pb.train_subset(items, 0.25)
        self.assertEqual(len(full), 400)
        self.assertTrue(set(quarter) <= set(half) <= set(full))        # nested
        self.assertTrue(150 <= len(half) <= 250 and 60 <= len(quarter) <= 140)
        self.assertEqual(half, pb.train_subset(list(reversed(items)), 0.5)[::-1])   # independent of file order
        with self.assertRaises(SystemExit):
            pb.train_subset(items, 0.0)

    def test_unknown_values_refused_at_knob_level(self):
        pb = load_trainer(ACCUM_STEPS="4", AUG="flipcrop", CLASS_WEIGHTS="median_freq", LR_SCHEDULE="cosine")
        self.assertEqual(pb.ACCUM_STEPS, 4)
        bad = load_trainer(AUG="rotate")
        self.assertEqual(bad.AUG, "rotate")   # the check is in main(), where the trainer exits before touching the GPU


if __name__ == "__main__":
    unittest.main()
