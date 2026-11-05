"""Unit tests for the C4.1 zero-shot scorer helpers (benchmark/src/perception/roman_zero_shot.py).

Run on the cpu partition: python -m unittest benchmark/tests/test_roman_zero_shot.py
No checkpoint, dataset or GPU is touched; the tests cover the label remap, the alpha-aware colour
decode, the masked confusion and the scored-class mean.
"""
import json
import os
import sys
import tempfile
import unittest

import numpy as np
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "src", "perception"))
import roman_zero_shot as Z  # noqa: E402

MAP = json.load(open(os.path.join(HERE, "..", "interface", "roman_jwst_common_classes_v1.json")))
COMMON = MAP["common_classes"]
C2C = MAP["roman_class_to_common"]

SIDECAR = {"colorized": True, "classes": {
    "(0, 0, 0, 0)": {"class": "BACKGROUND", "contract_id": 0, "group2_mask": None},
    "(0, 0, 0, 255)": {"class": "UNLABELLED", "contract_id": None, "group2_mask": None},
    "(193, 14, 109, 255)": {"class": "primary_mirror", "contract_id": 1, "group2_mask": "mirror"},
    "(61, 149, 67, 255)": {"class": "optical_barrel", "contract_id": 2, "group2_mask": "structure"},
    "(254, 208, 230, 255)": {"class": "instrument_module", "contract_id": 6, "group2_mask": "instrument"},
    "(51, 66, 251, 255)": {"class": "unclassified_structure", "contract_id": 7, "group2_mask": "structure"},
}}


def write_frame(tmp):
    """8x8 RGBA label: row 0 transparent black (background), row 1 opaque black (unlabelled), rows 2-3 mirror,
    rows 4-5 barrel, row 6 instrument, row 7 unclassified structure."""
    seg = np.zeros((8, 8, 4), dtype=np.uint8)
    seg[1] = (0, 0, 0, 255)
    seg[2:4] = (193, 14, 109, 255)
    seg[4:6] = (61, 149, 67, 255)
    seg[6] = (254, 208, 230, 255)
    seg[7] = (51, 66, 251, 255)
    sp, lp = os.path.join(tmp, "semantic_segmentation_0000.png"), os.path.join(tmp, "segmentation_classes_0000.json")
    Image.fromarray(seg, "RGBA").save(sp)
    json.dump(SIDECAR, open(lp, "w"))
    return sp, lp


class RomanLabelDecode(unittest.TestCase):
    def test_alpha_separates_background_from_unlabelled(self):
        with tempfile.TemporaryDirectory() as tmp:
            tgt, counts = Z.roman_label(*write_frame(tmp), C2C, COMMON)
        self.assertEqual(counts["BACKGROUND"], 8)
        self.assertEqual(counts["UNLABELLED"], 8)
        self.assertTrue((tgt[0] == 0).all())
        self.assertTrue((tgt[1] == Z.IGNORE).all())

    def test_common_remap_and_unsupported_masking(self):
        with tempfile.TemporaryDirectory() as tmp:
            tgt, counts = Z.roman_label(*write_frame(tmp), C2C, COMMON)
        self.assertTrue((tgt[2:4] == COMMON["mirror"]).all())
        self.assertTrue((tgt[4:6] == COMMON["structure"]).all())
        self.assertTrue((tgt[7] == COMMON["structure"]).all(), "unclassified_structure scores as structure")
        self.assertTrue((tgt[6] == Z.IGNORE).all(), "instrument_module has no JWST counterpart and is masked")
        self.assertEqual(counts["instrument_module"], 8)
        self.assertEqual(counts["unclassified_structure"], 8)


class ConfusionAndMean(unittest.TestCase):
    def test_ignore_pixels_are_excluded(self):
        nc = len(COMMON)
        tgt = np.array([[0, 1, Z.IGNORE, 2]], dtype=np.uint8)
        pred = np.array([[0, 1, 1, 1]], dtype=np.uint8)
        cm = Z.confusion(pred, tgt, nc)
        self.assertEqual(cm.sum(), 3)
        self.assertEqual(cm[0, 0], 1); self.assertEqual(cm[1, 1], 1); self.assertEqual(cm[2, 1], 1)
        iou = Z.ious_from_confusion(cm)
        self.assertEqual(iou[1], 0.5)        # mirror: 1 TP, 1 FP
        self.assertEqual(iou[2], 0.0)        # structure: 1 FN
        self.assertIsNone(iou[3])            # bus absent on both sides

    def test_scored_mean_reports_missing_classes(self):
        iou = {0: 0.9, 1: None, 2: 0.4, 3: 0.2, 4: None, 5: 0.0, 6: None}
        scored = [COMMON[c] for c in MAP["scored_common_classes"]]
        mean, missing = Z.scored_mean(iou, scored)
        self.assertAlmostEqual(mean, (0.4 + 0.2 + 0.0) / 3)
        self.assertEqual(set(missing), {COMMON["mirror"], COMMON["antenna"]})

    def test_bootstrap_and_slices(self):
        nc = len(COMMON)
        cm = np.zeros((nc, nc), dtype=np.int64); cm[1, 1] = 10; cm[2, 2] = 5; cm[2, 1] = 5
        ci = Z.bootstrap_ci([cm] * 25, [1, 2], n_boot=50)
        self.assertAlmostEqual(ci["low"], (10 / 15 + 5 / 10) / 2)   # identical frames: degenerate interval at the point estimate
        self.assertAlmostEqual(ci["high"], ci["low"])
        self.assertIsNone(Z.bootstrap_ci([cm], [1, 2]))
        rows = [{"frame": f"{i:04d}", "cam_azimuth_deg": 190.0 if i < 25 else -100.0, "cam_elevation_deg": 0.0, "cam_distance_scale": 3.2,
                 "miou_common_seed1": 0.1 if i < 25 else 0.5} for i in range(50)]
        overall, slices = Z.slice_table(rows, ["miou_common_seed1"])
        self.assertAlmostEqual(overall, 0.3)
        az = {b["bin"]: b for b in slices if b["knob"] == "cam_azimuth_deg"}
        self.assertIn("(-180, -135]", az, "azimuth 190 wraps to -170")
        self.assertTrue(az["(-180, -135]"]["flag"])
        self.assertFalse(az["(-135, -90]"]["flag"])
        self.assertEqual(Z.wrap_azimuth(195.0), -165.0)

    def test_requirements_check(self):
        rows = [{"frame": f"{1000 + i:04d}"} for i in range(60)] + [{"frame": "0001"}]
        ok = Z.requirements_check({"primary_mirror": 50, "spacecraft_bus": 300}, 400, rows, ["primary_mirror", "spacecraft_bus"], "1")
        self.assertTrue(all(ok.values()))
        bad = Z.requirements_check({"primary_mirror": 49}, 16, rows[:5], ["primary_mirror"], "1")
        self.assertFalse(any(bad.values()))

    def test_jwst_families_all_have_a_common_target(self):
        for fam in ("background", "mirror", "structure", "sunshield", "bus", "solar_array", "antenna", "sensor", "mli", "inspector"):
            self.assertIn(MAP["jwst_family_to_common"][fam], COMMON)


if __name__ == "__main__":
    unittest.main()
