"""Reject missing survey labels before an expensive sequence can continue."""

import copy
import json
import os
import unittest
from pathlib import Path

import numpy as np

from observatory.capture_contract import validate_payload_labels
from observatory.common import atomic_json, sha256, utc


class SurveyLabelTests(unittest.TestCase):
    def setUp(self):
        self.camera = {"inspector_packet": {"phase": "survey", "safety": {"camera_valid": True}}}
        mapping = {"0": {"class": "BACKGROUND"}, "1": {"class": "UNLABELLED"}, "7": {"class": "panel,target"}}
        self.payload = {"annotators": {
            "semantic_segmentation": {"product": {"data": np.array([[0, 1], [7, 7]], dtype=np.uint32), "idToLabels": mapping}},
            "instance_segmentation": {"product": {"data": np.array([[0, 1], [7, 7]], dtype=np.uint32), "idToSemantics": mapping}},
        }}

    def validate(self):
        return validate_payload_labels(self.payload, self.camera, "Target", backend="numpy-test")

    def test_counts_actual_target_pixels_in_both_required_buffers(self):
        result = self.validate()
        self.assertEqual(result["status"], "passed")
        self.assertEqual(result["target_pixels"], {"semantic_segmentation": 2, "instance_segmentation": 2})

    def test_missing_target_or_only_body_label_fails(self):
        for name, key in (("semantic_segmentation", "idToLabels"), ("instance_segmentation", "idToSemantics")):
            for labels in ({"0": {"class": "BACKGROUND"}}, {"7": {"class": "Target"}}, {"7": {"class": "panel,other"}}):
                original = copy.deepcopy(self.payload)
                self.payload["annotators"][name]["product"][key] = labels
                with self.subTest(name=name, labels=labels), self.assertRaisesRegex(ValueError, "no component labels"):
                    self.validate()
                self.payload = original

    def test_stale_mapping_with_no_pixels_fails(self):
        for name in self.payload["annotators"]:
            original = copy.deepcopy(self.payload)
            self.payload["annotators"][name]["product"]["data"].fill(1)
            with self.subTest(name=name), self.assertRaisesRegex(ValueError, "no rendered component pixels"):
                self.validate()
            self.payload = original

    def test_approach_retreat_and_invalid_views_do_not_require_labels(self):
        for packet in ({}, {"phase": "approach", "safety": {"camera_valid": True}}, {"phase": "retreat", "safety": {"camera_valid": True}}, {"phase": "survey", "safety": {"camera_valid": False}}):
            result = validate_payload_labels({}, {"inspector_packet": packet}, "Target")
            self.assertEqual(result["status"], "not_required")

    def test_missing_target_and_ambiguous_product_are_rejected(self):
        with self.assertRaisesRegex(ValueError, "requires its inspection target"):
            validate_payload_labels(self.payload, self.camera, None)
        self.payload["annotators"]["semantic_segmentation"]["second"] = {}
        with self.assertRaisesRegex(ValueError, "requires one"):
            self.validate()

    def test_retained_native_bad_and_repaired_buffers_on_cuda(self):
        inputs = {name: os.getenv(f"OBS_LABELS_TEST_{name.upper()}_MANIFEST") for name in ("bad", "good")}
        if not all(inputs.values()):
            self.skipTest("set OBS_LABELS_TEST_BAD_MANIFEST and OBS_LABELS_TEST_GOOD_MANIFEST for actual CUDA buffer acceptance")
        receipt = {"utc": utc(), "backend": "cuda", "job_id": os.getenv("SLURM_JOB_ID"), "captures": {}}
        for kind, selected in inputs.items():
            manifest_path = Path(selected)
            manifest = json.loads(manifest_path.read_text())
            for row in manifest["files"]:
                path = Path(row["path"])
                self.assertEqual((path.stat().st_size, sha256(path)), (row["bytes"], row["sha256"]))

            def hydrate(value):
                if isinstance(value, dict) and set(value) == {"array_file", "shape", "dtype"}:
                    array = np.load(manifest_path.parent / value["array_file"], allow_pickle=False)
                    self.assertEqual((list(array.shape), str(array.dtype)), (value["shape"], value["dtype"]))
                    return array
                if isinstance(value, dict):
                    return {key: hydrate(item) for key, item in value.items()}
                if isinstance(value, list):
                    return [hydrate(item) for item in value]
                return value

            payload = hydrate(json.loads((manifest_path.parent / "replicator.json").read_text()))
            state = json.loads((manifest_path.parent / "state.json").read_text())
            camera = state["camera"]
            self.assertEqual(camera["inspector_packet"]["phase"], "survey")
            self.assertTrue(camera["inspector_packet"]["safety"]["camera_valid"])
            target = state["state"]["encounter"]["target"]
            evidence = {"manifest": str(manifest_path), "manifest_sha256": sha256(manifest_path), "et": camera["inspector_packet"]["et"], "target": target}
            if kind == "bad":
                with self.assertRaisesRegex(ValueError, "no component labels") as failure:
                    validate_payload_labels(payload, camera, target, backend="cuda")
                evidence.update(status="rejected", error=str(failure.exception))
            else:
                result = validate_payload_labels(payload, camera, target, backend="cuda")
                self.assertEqual(result["status"], "passed")
                self.assertTrue(all(count > 0 for count in result["target_pixels"].values()))
                evidence.update(result)
            receipt["captures"][kind] = evidence
        output = os.getenv("OBS_LABELS_TEST_RECEIPT")
        if output:
            atomic_json(Path(output), receipt)
        print(f"Retained native label acceptance: {json.dumps(receipt, sort_keys=True)}", flush=True)
