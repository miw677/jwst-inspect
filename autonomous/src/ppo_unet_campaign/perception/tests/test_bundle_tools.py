"""CPU-only contract tests: no tensor load, actual data, inference or cloud access."""
import hashlib
import json
from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from bundle_tools import REQUIRED_FILES, contained_file, verify_bundle


class BundleIntegrityTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        files = {}
        for name in REQUIRED_FILES:
            path = self.root / (name + ".txt")
            path.write_bytes(name.encode("ascii"))
            files[name] = {"path": path.name, "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}
        self.manifest = {"schema": "unet-portable-inference-v1", "files": files}

    def write_manifest(self):
        data = json.dumps(self.manifest).encode("utf-8")
        (self.root / "manifest.json").write_bytes(data)
        return hashlib.sha256(data).hexdigest()

    def test_complete_eight_file_bundle_and_historical_source_required(self):
        self.assertEqual(len(verify_bundle(self.root, self.write_manifest())["paths"]), 8)
        (self.root / "trainer_source.txt").unlink()
        with self.assertRaises(ValueError):
            verify_bundle(self.root, self.write_manifest())

    def test_tampered_member_and_external_manifest_pin_rejected(self):
        pin = self.write_manifest()
        with self.assertRaises(ValueError):
            verify_bundle(self.root, "0" * 64)
        (self.root / "weights.txt").write_bytes(b"changed")
        with self.assertRaises(ValueError):
            verify_bundle(self.root, pin)

    def test_escape_and_incomplete_inventory_rejected(self):
        for name in ("../outside", "/absolute", "C:/drive", "nested\\file"):
            with self.subTest(name=name), self.assertRaises(ValueError):
                contained_file(self.root, {"path": name, "sha256": "0" * 64})
        del self.manifest["files"]["parity_receipt"]
        with self.assertRaises(ValueError):
            verify_bundle(self.root, self.write_manifest())


if __name__ == "__main__":
    unittest.main()
