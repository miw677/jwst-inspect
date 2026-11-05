"""Provisional handoff checks, using synthetic images only in unit fixtures."""
import importlib.util
import json
from pathlib import Path
import tempfile
import shutil
import jsonschema
import unittest
import sys
from unittest.mock import patch
import yaml

from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location("a3b", ROOT / "src/experiments/a3b_handoff.py")
A3B = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(A3B)


class HandoffTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.attempt = self.root / "source"
        self.bundle = self.root / "handoff"
        source = self.attempt / "fresh30/bundle"
        dataset = self.attempt / "fresh30/run/dataset"
        source.mkdir(parents=True)
        dataset.mkdir(parents=True)
        spec = A3B.read(ROOT / "interface/inspector_sensor_reference_v1.json")["spec"]
        camera = spec["camera"]
        camera["resolution_pixels"] = [2, 2]
        focal_pixels = camera["focal_length_m"] / camera["pixel_pitch_m"]
        camera["intrinsics_pixels"] = [[focal_pixels, 0, 1], [0, focal_pixels, 1], [0, 0, 1]]
        (source / "inspector_spec.yaml").write_text(yaml.safe_dump(spec))
        contract = A3B.load_source(ROOT / "src/generation/inspector_camera_contract.py")
        A3B.write(source / "inspector_camera_mapping.json",
                  contract.load_contract(source / "inspector_spec.yaml", 1.0))
        A3B.write(source / "source_hashes.json", {
            name: A3B.digest(source / name)
            for name in ("inspector_spec.yaml", "inspector_camera_mapping.json")})
        A3B.write(self.attempt / "execution_manifest.json", {"commit": "unit-fixture-only"})
        A3B.write(self.attempt / "fresh30/result.json", {
            "accounting": "fixture|COMPLETED|0:0|", "launch": {"status": "pass"},
            "run": str(dataset.parent), "job_id": "unit-fixture-only"})
        for name in ("nominal_validation.json", "schema_validation.json"):
            A3B.write(dataset.parent / name, {"status": "pass"})
        for index in range(10):
            rgb = dataset / f"rgb_rt_{index:04d}.png"
            Image.new("RGB", (2, 2), color=(index, 20, 30)).save(rgb)
            frame = dataset / f"frame_{index:04d}.json"
            A3B.write(frame, {"frame_id": index, "dataset_contract": {"scene_version": "test"}})
            A3B.write(dataset / f"checkpoint_{index:04d}.json", {
                "frame_id": index, "artifacts": {p.name: A3B.digest(p) for p in (rgb, frame)}})
        A3B.build(ROOT.parent, self.attempt, self.bundle, "rt")

    def update(self, name, data):
        A3B.write(self.bundle / name, data)
        manifest = A3B.read(self.bundle / "manifest.json")
        manifest["files"][name] = A3B.digest(self.bundle / name)
        A3B.write(self.bundle / "manifest.json", manifest)

    def test_ten_real_images_load_without_source_paths(self):
        moved = self.root / "relocated"
        self.bundle.rename(moved)
        shutil.rmtree(self.attempt)
        result = A3B.check(moved, A3B.digest(moved / "manifest.json"))
        self.assertEqual(result["frames_loaded"], 10)
        self.assertEqual(result["sensor_timing"], "not_emitted")
        self.assertFalse(result["operational_ready"])

    def test_repeated_checks_do_not_modify_bundle_with_bytecode_enabled(self):
        before = {str(p.relative_to(self.bundle)): A3B.digest(p)
                  for p in self.bundle.rglob("*") if p.is_file()}
        with patch.object(sys, "dont_write_bytecode", False):
            for _ in range(3):
                self.assertEqual(A3B.check(self.bundle)["status"], "pass")
        after = {str(p.relative_to(self.bundle)): A3B.digest(p)
                 for p in self.bundle.rglob("*") if p.is_file()}
        self.assertEqual(before, after)
        self.assertEqual(list(self.bundle.rglob("__pycache__")), [])

    def test_rehashed_invalid_calibration_rejected(self):
        name = "calibration/inspector_camera_mapping.json"
        original = A3B.read(self.bundle / name)
        mutations = [
            ("usd", "focal_length", -0.16),
            ("usd", "focal_length", 0.32),
            ("usd", "horizontal_aperture", -1),
            ("usd", "clipping_range", [100, 1]),
            ("capture_settings", "/rtx/post/tonemap/exposureTime", -1),
            (None, "intrinsics_pixels", [[-1, 0, 1], [0, -1, 1], [0, 0, 1]]),
            (None, "maximum_rate_hz", 999),
        ]
        for section, key, value in mutations:
            with self.subTest(section=section, key=key):
                mapping = json.loads(json.dumps(original))
                (mapping[section] if section else mapping)[key] = value
                self.update(name, mapping)
                with self.assertRaisesRegex(ValueError, "Calibration disagrees"):
                    A3B.check(self.bundle)
        self.update(name, original)

    def test_payload_corruption_rejected(self):
        with (self.bundle / "images/rgb_rt_0000.png").open("ab") as handle:
            handle.write(b"corrupt")
        with self.assertRaisesRegex(ValueError, "hash mismatch"):
            A3B.check(self.bundle)

    def test_unknown_timestamps_cannot_be_fabricated(self):
        samples = A3B.read(self.bundle / "samples.json")
        samples[0]["temporal"]["channels"]["rgb"]["latency_ns"] = 0
        self.update("samples.json", samples)
        with self.assertRaises(ValueError):
            A3B.check(self.bundle)

    def test_truth_cannot_enter_observation(self):
        samples = A3B.read(self.bundle / "samples.json")
        samples[0]["observation"]["model_inputs"]["true_camera_pose"] = [0, 0, 0]
        self.update("samples.json", samples)
        with self.assertRaises(jsonschema.ValidationError):
            A3B.check(self.bundle)

    def test_source_mapping_must_match_checkpoint(self):
        source = A3B.read(self.bundle / "source_mapping.json")
        source["frames"][0]["frame_index"] = 9
        self.update("source_mapping.json", source)
        with self.assertRaisesRegex(ValueError, "frame index"):
            A3B.check(self.bundle)

    def test_duplicate_sample_identity_rejected(self):
        samples = A3B.read(self.bundle / "samples.json")
        samples[1]["observation"]["routing"]["sample_id"] = samples[0]["observation"]["routing"]["sample_id"]
        self.update("samples.json", samples)
        with self.assertRaisesRegex(ValueError, "identity"):
            A3B.check(self.bundle)

    def test_paths_cannot_escape_and_manifest_pin_is_checked(self):
        with self.assertRaisesRegex(ValueError, "escapes"):
            A3B.within(self.bundle, "../outside")
        with self.assertRaisesRegex(ValueError, "manifest SHA256"):
            A3B.check(self.bundle, "0" * 64)

    def test_existing_output_not_overwritten(self):
        before = A3B.digest(self.bundle / "manifest.json")
        with self.assertRaises(FileExistsError):
            A3B.build(ROOT.parent, self.attempt, self.bundle, "rt")
        self.assertEqual(before, A3B.digest(self.bundle / "manifest.json"))


if __name__ == "__main__":
    unittest.main()
