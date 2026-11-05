"""Verify versioned startup trajectory selection preserves history and rejects stale data."""

import hashlib
import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from observatory.common import sha256
from observatory.paths import select_reference_paths, validate_reference_paths, validate_selected_reference_paths


class ReferenceSelectionTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(dir=os.environ.get("OBS_REFERENCE_TEST_ROOT"))
        self.root = Path(self.tmp.name)
        self.out = self.root / "outputs"
        self.out.mkdir()
        self.config = {"bodies": [{"name": "Sun", "spice_id": 10}, {"name": "Earth", "spice_id": 399}, {"name": "Moon", "spice_id": 301}, {"name": "Craft"}]}
        self.data = {"et": np.array([0.0, 1.0]), "year": np.array(2026)}
        for body in self.config["bodies"]:
            name = body["name"]
            self.data[name] = np.zeros((2, 3))
            key = name + "_cycle" if "spice_id" in body else name
            self.data[key] = np.zeros((3, 3))
            self.data[key + "_et"] = np.array([-1.0, 0.0, 1.0])
            for frame in ("heliocentric", "earth", "moon", "sun_earth_rotating"):
                self.data[key + "__" + frame] = np.zeros((3, 3))
        self.data["Moon_solar"] = np.zeros((3, 3))
        self.data["Moon_solar_et"] = np.array([-1.0, 0.0, 1.0])
        for frame in ("heliocentric", "earth", "moon", "sun_earth_rotating"):
            self.data["Moon_solar__" + frame] = np.zeros((3, 3))
        self.path = self.root / "fixture.npz"
        np.savez(self.path, **self.data)
        source = {"config": self.config}
        self.manifest = {
            "schema": "observatory-reference-paths-v2",
            "source": source,
            "key": hashlib.sha256(json.dumps(source, sort_keys=True).encode()).hexdigest(),
            "path": str(self.path),
            "sha256": sha256(self.path),
            "year": 2026,
            "start_et": 0.0,
            "end_et": 1.0,
            "curves": {b["name"]: {} for b in self.config["bodies"]},
        }

    def tearDown(self):
        self.tmp.cleanup()

    def test_legacy_archive_rejected(self):
        item = dict(self.manifest)
        item.pop("schema")
        with self.assertRaisesRegex(ValueError, "v2"):
            validate_reference_paths(item, 2026)

    def test_all_required_frames_must_have_own_epoch_rows(self):
        self.data.pop("Craft__earth")
        np.savez(self.path, **self.data)
        self.manifest["sha256"] = sha256(self.path)
        with self.assertRaisesRegex(ValueError, "epoch-matched"):
            validate_reference_paths(self.manifest, 2026)

    def test_year_source_and_checksum_mismatch_rejected(self):
        with self.assertRaisesRegex(ValueError, "year"):
            validate_reference_paths(self.manifest, 2025)
        item = {**self.manifest, "key": "wrong"}
        with self.assertRaisesRegex(ValueError, "source key"):
            validate_reference_paths(item, 2026)
        item = {**self.manifest, "sha256": "wrong"}
        with self.assertRaisesRegex(ValueError, "checksum"):
            validate_reference_paths(item, 2026)

    def test_selection_preserves_old_bytes_and_validates_new_pair(self):
        old = {name: (self.out / name) for name in ("reference_paths.npz", "reference_paths.json")}
        for name, path in old.items():
            path.write_bytes(name.encode())
        result = select_reference_paths(self.root, self.manifest, 2026, self.config)
        receipt = json.loads(Path(result["receipt"]).read_text())
        self.assertEqual(receipt["status"], "committed")
        for row in receipt["previous"]:
            self.assertEqual(Path(row["backup"]).read_bytes(), Path(row["path"]).name.encode())
        self.assertEqual(validate_selected_reference_paths(self.root, 2026, self.config), self.manifest)

    def test_selection_rolls_back_both_files_after_commit_verification_failure(self):
        for name in ("reference_paths.npz", "reference_paths.json"):
            (self.out / name).write_bytes(name.encode())
        with patch("observatory.paths.validate_reference_paths", side_effect=[self.manifest, ValueError("injected verification failure")]):
            with self.assertRaisesRegex(ValueError, "injected"):
                select_reference_paths(self.root, self.manifest, 2026)
        for name in ("reference_paths.npz", "reference_paths.json"):
            self.assertEqual((self.out / name).read_bytes(), name.encode())
        receipt = json.loads(next((self.out / "reference_paths/selections").glob("*/result.json")).read_text())
        self.assertEqual(receipt["status"], "rolled_back")

    def test_mixed_selection_pair_rejected(self):
        select_reference_paths(self.root, self.manifest, 2026)
        (self.out / "reference_paths.npz").write_bytes(b"not selected archive")
        with self.assertRaisesRegex(ValueError, "startup trajectory"):
            validate_selected_reference_paths(self.root, 2026)

    def test_selection_cannot_write_outside_attempt_outputs(self):
        with self.assertRaisesRegex(ValueError, "inside the attempt outputs"):
            select_reference_paths(self.root, self.manifest, 2026, output_directory=self.root / "outside")
        self.assertFalse((self.root / "outside").exists())

    def test_nonfinite_or_missing_epoch_coordinates_rejected(self):
        self.data["Earth_cycle__earth"][0, 0] = np.nan
        np.savez(self.path, **self.data)
        self.manifest["sha256"] = sha256(self.path)
        with self.assertRaisesRegex(ValueError, "frame coordinates"):
            validate_reference_paths(self.manifest, 2026)


if __name__ == "__main__":
    unittest.main()
