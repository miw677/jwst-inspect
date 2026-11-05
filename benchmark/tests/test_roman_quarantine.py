"""G2-25: Roman frames never enter JWST training. The loader refuses a Roman dataset unless it is
indexed under the quarantine role, and then holds every frame out as test; JWST datasets are untouched;
the common-class map is consistent with both contracts."""
import importlib.util
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
from PIL import Image

REPO = Path(__file__).resolve().parents[2]
TRAINER = REPO / "benchmark/src/perception/perception_baseline.py"
MAP = REPO / "benchmark/interface/roman_jwst_common_classes_v1.json"
JWST_CONTRACT = REPO / "digital_twin/interface/v1/semantic_labels_v1.json"
ROMAN_CONTRACT = Path("/data/shared/assets/digital_twin/roman_inspect_scene_v0_2/semantic_labels_v1.json")


def write_factory(root, class_name, n=6, scene=None):
    """A minimal factory-layout dataset: n noisy 128x128 frames (the loader treats files under 1 KB as
    unfetched LFS pointers), one object colour labelled class_name, and, when scene is given, a
    frame_NNNN.json sidecar carrying that dataset_contract.scene_version."""
    rng = np.random.default_rng(0)
    for i in range(n):
        seg = np.zeros((128, 128, 3), np.uint8)
        seg[rng.random((128, 128)) < 0.3] = (10, 20, 30)
        Image.fromarray(rng.integers(0, 255, size=(128, 128, 3), dtype=np.uint8)).save(root / f"rgb_rt_{i:04d}.png")
        Image.fromarray(seg).save(root / f"semantic_segmentation_{i:04d}.png")
        (root / f"segmentation_classes_{i:04d}.json").write_text(json.dumps({"(10, 20, 30, 255)": {"class": class_name}, "(0, 0, 0, 0)": {"class": "BACKGROUND"}}))
        if scene:
            (root / f"frame_{i:04d}.json").write_text(json.dumps({"dataset_contract": {"scene_version": scene, "source_scene": f"/data/shared/assets/{scene}/{scene}.usda"}}))


def load_trainer(dataset, **env):
    """Import the trainer fresh with the given environment (its knobs are read at import)."""
    for k in ("ROMAN_ROLE", "SPLITS", "B3_MANIFEST"):
        os.environ.pop(k, None)
    os.environ.update(DATASET=str(dataset), TAXONOMY="group2", RENDERER="rt", MLFLOW_ENABLED="0", CONTRACT_PATH=str(JWST_CONTRACT), DATASET_SEED="7", **env)
    sys.path.insert(0, str(TRAINER.parent))
    spec = importlib.util.spec_from_file_location(f"pb_{abs(hash((str(dataset), tuple(sorted(env.items())))))}", TRAINER)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


class RomanQuarantine(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)

    def tearDown(self):
        self.tmp.cleanup()

    def test_roman_dataset_is_refused_without_the_role(self):
        write_factory(self.root, "optical_barrel")
        pb = load_trainer(self.root)
        with self.assertRaisesRegex(SystemExit, "are Roman"):
            pb.index_dataset()
        self.assertFalse(pb.ROMAN_QUARANTINE)

    def test_quarantine_role_holds_every_frame_out_and_refuses_training(self):
        write_factory(self.root, "jwst_like_parent,primary_mirror")
        pb = load_trainer(self.root, ROMAN_ROLE="quarantine", OUT=str(self.root / "out"))
        items = pb.index_dataset()
        self.assertEqual(len(items), 6)
        self.assertEqual({it[3] for it in items}, {"test"})
        self.assertTrue(pb.ROMAN_QUARANTINE)
        self.assertEqual(pb.main(), 1, "main() must refuse to train on a quarantined Roman dataset")
        self.assertFalse((self.root / "out" / "unet_best.pt").exists())

    def test_jwst_dataset_is_untouched(self):
        write_factory(self.root, "sunshield_membrane", n=12)
        pb = load_trainer(self.root)
        items = pb.index_dataset()
        self.assertEqual(len(items), 12)
        self.assertIn("train", {it[3] for it in items})
        self.assertFalse(pb.ROMAN_QUARANTINE)

    def test_roman_provenance_with_only_shared_labels_is_refused(self):
        write_factory(self.root, "spacecraft_bus", scene="roman_inspect_scene_v0_2")
        pb = load_trainer(self.root)
        with self.assertRaisesRegex(SystemExit, "provenance roman_inspect_scene_v0_2"):
            pb.index_dataset()
        pb = load_trainer(self.root, ROMAN_ROLE="quarantine")
        self.assertEqual({it[3] for it in pb.index_dataset()}, {"test"})
        self.assertTrue(pb.ROMAN_QUARANTINE)

    def test_jwst_provenance_with_roman_labels_is_still_refused(self):
        write_factory(self.root, "optical_barrel", scene="jwst_inspect_scene_v1_1")
        pb = load_trainer(self.root)
        with self.assertRaisesRegex(SystemExit, "label optical_barrel"):
            pb.index_dataset()

    def test_mixed_dataset_is_refused_even_under_quarantine(self):
        write_factory(self.root, "sunshield_membrane", n=4, scene="jwst_inspect_scene_v1_1")
        sub = self.root / "roman"; sub.mkdir(); write_factory(sub, "spacecraft_bus", n=2, scene="roman_inspect_scene_v0_2")
        for p in sub.iterdir():
            p.rename(self.root / p.name.replace("_000", "_010"))
        pb = load_trainer(self.root, ROMAN_ROLE="quarantine")
        with self.assertRaisesRegex(SystemExit, "mixed dataset is contamination"):
            pb.index_dataset()
        self.assertFalse(pb.ROMAN_QUARANTINE)

    def test_jwst_provenance_and_labels_are_untouched(self):
        write_factory(self.root, "sunshield_membrane", n=12, scene="jwst_inspect_scene_v1_1")
        pb = load_trainer(self.root)
        self.assertIn("train", {it[3] for it in pb.index_dataset()})
        self.assertFalse(pb.ROMAN_QUARANTINE)

    def test_shared_names_do_not_trigger_the_guard(self):
        write_factory(self.root, "spacecraft_bus")
        pb = load_trainer(self.root)
        self.assertTrue(pb.index_dataset())
        self.assertFalse(pb.ROMAN_QUARANTINE)


class CommonClassMap(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.m = json.loads(MAP.read_text())
        cls.jwst = json.loads(JWST_CONTRACT.read_text())["classes"]

    def test_every_jwst_family_is_mapped_to_a_common_class(self):
        families = {meta["group2_mask"] for meta in self.jwst.values()} | {"background"}
        self.assertEqual(families, set(self.m["jwst_family_to_common"]))
        for fam, common in self.m["jwst_family_to_common"].items():
            self.assertIn(common, self.m["common_classes"], fam)

    def test_roman_only_names_are_absent_from_the_jwst_contract(self):
        for name in self.m["roman_only_label_names"]:
            self.assertNotIn(name, self.jwst, name)
        self.assertNotIn("spacecraft_bus", self.m["roman_only_label_names"])
        self.assertNotIn("unclassified_structure", self.m["roman_only_label_names"])

    def test_scored_classes_are_common_to_both_sides(self):
        jwst_targets = set(self.m["jwst_family_to_common"].values())
        roman_targets = {v for v in self.m["roman_family_to_common"].values() if v}
        for c in self.m["scored_common_classes"]:
            self.assertIn(c, jwst_targets, c)
            self.assertIn(c, roman_targets, c)
        self.assertNotIn("other_jwst_family", roman_targets)

    @unittest.skipUnless(ROMAN_CONTRACT.exists(), "Roman contract not published on this host")
    def test_roman_contract_classes_are_all_mapped(self):
        roman = json.loads(ROMAN_CONTRACT.read_text())["classes"]
        self.assertEqual(set(roman), set(self.m["roman_class_to_common"]))
        for name, meta in roman.items():
            fam_common = self.m["roman_family_to_common"][meta["group2_mask"]]
            self.assertEqual(self.m["roman_class_to_common"][name], fam_common, name)
        roman_only = {n for n in roman if n not in self.jwst}
        self.assertEqual(roman_only, set(self.m["roman_only_label_names"]))


if __name__ == "__main__":
    unittest.main()
