"""G2-06 Group 3 inference adapter: never raises on bad input, reports status and provenance, and
produces a component observation from a frozen MVP checkpoint on a real frame."""
import glob
import json
import os
import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src/perception"))
import observation_adapter as OA  # noqa: E402

PACKAGE = os.environ.get("JWST_MVP_PACKAGE", OA.DEFAULT_PACKAGE)
HAVE_PACKAGE = os.path.exists(os.path.join(PACKAGE, "frozen", "seed_1_checkpoint", "unet_best.pt"))


@unittest.skipUnless(HAVE_PACKAGE, f"frozen MVP package not present at {PACKAGE}")
class AdapterTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.adapter = OA.PerceptionAdapter(PACKAGE, seed=1, device="cpu")

    def test_provenance_and_class_table(self):
        a = self.adapter
        self.assertEqual(len(a.checkpoint_sha256), 64)
        self.assertTrue(a.model_revision.startswith("scene_v1_mvp_"))
        self.assertEqual(a.classes[0], "background")
        for c in a.core_classes:
            self.assertIn(c, a.classes.values())
        self.assertEqual(a.input_size, (1920, 1080))

    def test_construction_ignores_an_inherited_training_environment(self):
        poisoned = {"SPLITS": "/nonexistent/splits.json", "B3_MANIFEST": "/nonexistent/manifest.json", "DATASET": "/nonexistent/dataset"}
        saved = {k: os.environ.get(k) for k in poisoned}
        os.environ.update(poisoned)
        try:
            a = OA.PerceptionAdapter(PACKAGE, seed=1, device="cpu")
        finally:
            for k, v in saved.items():
                if v is None:
                    os.environ.pop(k, None)
                else:
                    os.environ[k] = v
        self.assertEqual(a.checkpoint_sha256, self.adapter.checkpoint_sha256)

    def test_observation_carries_the_full_checkpoint_sha(self):
        obs = self.adapter.observe(None, image_id="none")
        self.assertEqual(obs["checkpoint_sha256"], self.adapter.checkpoint_sha256)
        self.assertEqual(len(obs["checkpoint_sha256"]), 64)
        self.assertTrue(obs["model_revision"].endswith(obs["checkpoint_sha256"][:12]))

    def test_missing_image_is_not_available(self):
        obs = self.adapter.observe(None, image_id="none")
        self.assertEqual(obs["status"], "not_available")
        self.assertFalse(obs["valid"])
        self.assertEqual(obs["hypotheses"], {})
        self.assertEqual(obs["privilege_profile"], "sensor_conditioned")

    def test_malformed_image_is_invalid(self):
        for bad in (np.zeros((8, 8), np.uint8), np.zeros((8, 8, 4), np.uint8), np.zeros((8, 8, 3), np.float32)):
            obs = self.adapter.observe(bad, image_id="bad")
            self.assertEqual(obs["status"], "invalid", bad.shape)
            self.assertIn("expected HxWx3 uint8", obs["reason"])

    def test_black_frame_fails_the_content_floor(self):
        rgb = np.zeros((64, 96, 3), np.uint8)
        rgb[0, 0] = 255  # one lit pixel of 6,144 is below the 0.5% floor
        obs = self.adapter.observe(rgb, image_id="black")
        self.assertEqual(obs["status"], "invalid")
        self.assertIn("content floor", obs["reason"])
        self.assertEqual(obs["input"]["height"], 64)
        self.assertIsNone(obs["inference_ms"])

    def test_small_synthetic_frame_runs_end_to_end(self):
        rng = np.random.default_rng(0)
        rgb = rng.integers(0, 255, size=(96, 128, 3), dtype=np.uint8)
        obs = self.adapter.observe(rgb, image_id="noise", acquired_at=0.0, include_mask=True)
        self.assertIn(obs["status"], ("valid", "low_confidence"))
        self.assertTrue(obs["valid"])
        self.assertEqual(obs["mask"].shape, (96, 128))
        self.assertEqual(obs["input"]["resized_to"], {"width": 1920, "height": 1080})
        self.assertGreater(obs["inference_ms"], 0)
        self.assertEqual(obs["acquired_at"], "1970-01-01T00:00:00.000+00:00")
        self.assertEqual(obs["confidence_definition"], "uncalibrated_model_score")
        self.assertTrue(obs["scope"]["development_only"])

    def test_real_frame_yields_component_hypotheses(self):
        frames = sorted(glob.glob(os.path.join(PACKAGE, "dataset", "rgb_rt_*.png")))
        if not frames:
            self.skipTest("no rgb_rt frame in the package")
        from PIL import Image
        rgb = np.asarray(Image.open(frames[0]).convert("RGB"))
        obs = self.adapter.observe(rgb, image_id=os.path.basename(frames[0]), include_mask=True)
        self.assertIn(obs["status"], ("valid", "low_confidence"))
        self.assertEqual(obs["mask"].shape, rgb.shape[:2])
        self.assertIsNone(obs["input"]["resized_to"])
        self.assertTrue(obs["hypotheses"], "a real frame should contain at least one component")
        h, w = rgb.shape[:2]
        for name, hyp in obs["hypotheses"].items():
            self.assertIn(name, self.adapter.classes.values())
            x0, y0, x1, y1 = hyp["bbox_xyxy_px"]
            self.assertTrue(0 <= x0 < x1 <= w and 0 <= y0 < y1 <= h, (name, hyp["bbox_xyxy_px"]))
            self.assertTrue(0 < hyp["area_fraction"] <= 1)
            self.assertTrue(0 <= hyp["mean_confidence"] <= 1)
        self.assertAlmostEqual(sum(h["area_px"] for h in obs["hypotheses"].values()), int((obs["mask"] != 0).sum()))


V2_PACKAGE = os.environ.get("JWST_V2_PACKAGE", "/data/groups/benchmark/records/g2_v2_deeplab_package_20261015")
HAVE_V2 = os.path.exists(os.path.join(V2_PACKAGE, "release.json"))
REPO = Path(__file__).resolve().parents[2]


class FakeDeepLabPackageTests(unittest.TestCase):
    """The model switch and the checkpoint pin, exercised on a throwaway DeepLabV3-R50 package with random weights."""

    @classmethod
    def setUpClass(cls):
        import shutil
        import tempfile
        import torch
        cls.tmp = tempfile.mkdtemp(prefix="fake_deeplab_pkg_")
        pkg = cls.tmp
        os.makedirs(os.path.join(pkg, "frozen", "scoring_profile"))
        os.makedirs(os.path.join(pkg, "frozen", "semantic_contract"))
        os.makedirs(os.path.join(pkg, "frozen", "seed_1_checkpoint"))
        scoring = json.load(open(REPO / "benchmark/releases/scene_v2_deeplab/scoring.json"))
        scoring["img"] = "256x144"  # small input keeps the CPU forward pass quick
        json.dump(scoring, open(os.path.join(pkg, "frozen", "scoring_profile", "scoring.json"), "w"))
        shutil.copy(REPO / "digital_twin/interface/v1/semantic_labels_v1.json", os.path.join(pkg, "frozen", "semantic_contract"))
        pb = OA.load_trainer(pkg, scoring["taxonomy"], scoring["renderer"], (256, 144), "deeplabv3_r50")
        torch.manual_seed(0)
        net = pb.DeepLabR50(pb.NUM_CLASSES, weights="random_init")
        ckpt = os.path.join(pkg, "frozen", "seed_1_checkpoint", "unet_best.pt")
        torch.save(net.state_dict(), ckpt)
        cls.sha = OA._sha256(ckpt)
        cls.release = {"release_id": "fake_v2_deeplab", "model": "deeplabv3_r50", "pins": {"seed_1_checkpoint": {"sha256": cls.sha}},
                       "scope_card": {"development_only": True, "fake": True}}
        json.dump(cls.release, open(os.path.join(pkg, "release.json"), "w"))

    @classmethod
    def tearDownClass(cls):
        import shutil
        shutil.rmtree(cls.tmp, ignore_errors=True)

    def test_deeplab_package_loads_and_observes(self):
        a = OA.PerceptionAdapter(self.tmp, seed=1, device="cpu")
        self.assertEqual(a.model, "deeplabv3_r50")
        self.assertEqual(type(a.net).__name__, "DeepLabR50")
        self.assertTrue(a.model_id.startswith("g2-06-deeplabv3-r50-"))
        self.assertEqual(a.checkpoint_sha256, self.sha)
        rgb = np.random.default_rng(0).integers(0, 255, size=(72, 128, 3), dtype=np.uint8)
        obs = a.observe(rgb, image_id="noise", include_mask=True)
        self.assertTrue(obs["valid"])
        self.assertEqual(obs["model"], "deeplabv3_r50")
        self.assertEqual(obs["mask"].shape, (72, 128))
        self.assertEqual(obs["scope"], self.release["scope_card"])

    def test_checkpoint_pin_mismatch_refuses_construction(self):
        bad = dict(self.release, pins={"seed_1_checkpoint": {"sha256": "0" * 64}})
        json.dump(bad, open(os.path.join(self.tmp, "release.json"), "w"))
        try:
            with self.assertRaises(ValueError):
                OA.PerceptionAdapter(self.tmp, seed=1, device="cpu")
        finally:
            json.dump(self.release, open(os.path.join(self.tmp, "release.json"), "w"))

    def test_unknown_model_is_refused(self):
        bad = dict(self.release, model="segformer")
        json.dump(bad, open(os.path.join(self.tmp, "release.json"), "w"))
        try:
            with self.assertRaises(ValueError):
                OA.PerceptionAdapter(self.tmp, seed=1, device="cpu")
        finally:
            json.dump(self.release, open(os.path.join(self.tmp, "release.json"), "w"))


@unittest.skipUnless(HAVE_V2, f"v2 DeepLab package not present at {V2_PACKAGE}")
class V2PackageTests(unittest.TestCase):
    """The sealed v2 DeepLabV3-R50 pilot package: pins hold, every seed loads, a real v2 frame yields components."""

    def test_every_seed_loads_against_its_pin(self):
        release = json.load(open(os.path.join(V2_PACKAGE, "release.json")))
        self.assertEqual(release["model"], "deeplabv3_r50")
        for seed in release["model_seeds"]:
            a = OA.PerceptionAdapter(V2_PACKAGE, seed=seed, device="cpu")
            self.assertEqual(a.checkpoint_sha256, release["pins"][f"seed_{seed}_checkpoint"]["sha256"])
            self.assertTrue(a.model_revision.startswith(release["release_id"]))
            self.assertEqual(a.input_size, (1920, 1080))

    def test_real_v2_frame_yields_component_hypotheses(self):
        frames = sorted(glob.glob(os.path.join(V2_PACKAGE, "dataset", "rgb_rt_*.png")))
        if not frames:
            self.skipTest("no rgb_rt frame reachable through the package's dataset link")
        from PIL import Image
        a = OA.PerceptionAdapter(V2_PACKAGE, seed=1, device="cpu")
        rgb = np.asarray(Image.open(frames[42]).convert("RGB"))
        obs = a.observe(rgb, image_id=os.path.basename(frames[42]), include_mask=True)
        self.assertIn(obs["status"], ("valid", "low_confidence"))
        self.assertTrue(obs["hypotheses"])
        self.assertFalse(obs["scope"].get("v1_mvp", False))
        self.assertEqual(obs["model"], "deeplabv3_r50")
        self.assertAlmostEqual(sum(h["area_px"] for h in obs["hypotheses"].values()), int((obs["mask"] != 0).sum()))


if __name__ == "__main__":
    unittest.main()
