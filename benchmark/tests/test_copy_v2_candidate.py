"""The v2 candidate copy clones or copies a retained report byte for byte and never replaces an existing file."""
import hashlib
import json
from pathlib import Path
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src/release"))
import copy_v2_candidate as copier

SPEC = json.loads((ROOT / "releases/scene_v2_candidate/shared_copy.json").read_text())
REPORT = Path(SPEC["source"]) / "nominal_validation.json"


@unittest.skipUnless(REPORT.is_file(), "the v2 candidate is not mounted")
class CloneOrCopyTests(unittest.TestCase):
    def test_copy_matches_its_pinned_digest(self):
        with tempfile.TemporaryDirectory() as folder:
            target = Path(folder) / REPORT.name
            method = copier.clone_or_copy(REPORT, target)
            self.assertIn(method, {"copy_file_range", "bytes"})
            self.assertEqual(hashlib.sha256(target.read_bytes()).hexdigest(), SPEC["pins"]["nominal_validation.json"])

    def test_an_existing_target_is_refused(self):
        with tempfile.TemporaryDirectory() as folder:
            target = Path(folder) / REPORT.name
            target.write_text("kept")
            with self.assertRaises(FileExistsError):
                copier.clone_or_copy(REPORT, target)
            self.assertEqual(target.read_text(), "kept")


if __name__ == "__main__":
    unittest.main()
