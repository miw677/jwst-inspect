"""SPICE kernels resolve to the shared raw dataset the configuration names, are verified there against the raw manifest without writing beside them, and the launcher and publisher read a published tree's commit and leave its files readable to every account."""

import csv
import hashlib
import json
import os
import stat
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from observatory.common import kernel_directory
from observatory.inputs import shared_record
from observatory.layout import package_root, source_revision
from observatory.publication import normalize_modes

SHARED = Path("/data/shared/raw/naif_spice")


class KernelRootTests(unittest.TestCase):
    def test_the_configuration_names_the_shared_dataset(self):
        config = json.loads((package_root() / "config/observatory/observatory.json").read_text())
        self.assertEqual(config["kernel_root"], str(SHARED))
        self.assertNotIn("source_demo", config)
        with patch.dict(os.environ, {"OBS_KERNEL_ROOT": ""}):
            self.assertEqual(kernel_directory("/attempt", config), SHARED)

    def test_an_override_wins_and_no_root_falls_back_to_the_attempt(self):
        with patch.dict(os.environ, {"OBS_KERNEL_ROOT": "/elsewhere"}):
            self.assertEqual(kernel_directory("/attempt", {"kernel_root": str(SHARED)}), Path("/elsewhere"))
        with patch.dict(os.environ, {"OBS_KERNEL_ROOT": ""}):
            self.assertEqual(kernel_directory("/attempt", {"kernel_root": ""}), Path("/attempt/inputs/kernels"))

    def test_a_configuration_written_before_the_kernel_root_defers_to_the_package(self):
        with patch.dict(os.environ, {"OBS_KERNEL_ROOT": ""}):
            self.assertEqual(kernel_directory("/attempt", {"kernel_urls": []}), SHARED)

    @unittest.skipUnless((SHARED / "naif0012.tls").is_file(), "shared NAIF dataset absent")
    def test_every_configured_kernel_verifies_against_the_raw_manifest(self):
        config = json.loads((package_root() / "config/observatory/observatory.json").read_text())
        for url in config["kernel_urls"]:
            record = shared_record(url, SHARED / url.rsplit("/", 1)[-1], {"role": "astrodynamics reference"})
            self.assertEqual(record["url"], url)
            self.assertEqual(len(record["sha256"]), 64)
            self.assertFalse((SHARED / (url.rsplit("/", 1)[-1] + ".source.json")).exists())

    def test_a_changed_or_unlisted_shared_file_is_refused(self):
        with tempfile.TemporaryDirectory() as tmp:
            raw = Path(tmp)
            (raw / "set").mkdir()
            kernel = raw / "set/k.tls"
            kernel.write_bytes(b"leap seconds")
            with (raw / "manifest.csv").open("w", newline="") as handle:
                writer = csv.writer(handle)
                writer.writerow(["dataset", "relpath", "bytes", "sha256", "source_url", "retrieved_at_utc"])
                writer.writerow(["set", "set/k.tls", 12, hashlib.sha256(b"leap seconds").hexdigest(), "https://naif.example/k.tls", "2026-09-18T00:00:00Z"])
            with patch.dict(os.environ, {"OBS_RAW_MANIFEST": str(raw / "manifest.csv")}):
                self.assertEqual(shared_record("https://naif.example/k.tls", kernel)["bytes"], 12)
                with self.assertRaisesRegex(ValueError, "not the configured"):
                    shared_record("https://naif.example/other.tls", kernel)
                kernel.write_bytes(b"leap seconds!")
                with self.assertRaisesRegex(ValueError, "identity mismatch"):
                    shared_record("https://naif.example/k.tls", kernel)
                (raw / "set/unlisted.tls").write_bytes(b"x")
                with self.assertRaisesRegex(ValueError, "has no row"):
                    shared_record("https://naif.example/k.tls", raw / "set/unlisted.tls")


class PublishedTreeTests(unittest.TestCase):
    @unittest.skipUnless((Path("/data/groups/digital_twin/SOURCE_GENERATION.json")).is_file(), "published group root absent")
    def test_a_published_tree_reports_the_materialized_commit(self):
        expected = json.loads(Path("/data/groups/digital_twin/SOURCE_GENERATION.json").read_text())["commit"]
        self.assertEqual(source_revision("/data/groups/digital_twin"), expected)

    def test_a_tree_with_neither_record_is_refused(self):
        with tempfile.TemporaryDirectory() as tmp, self.assertRaisesRegex(RuntimeError, "neither a git checkout"):
            source_revision(tmp)

    def test_every_candidate_file_is_left_readable_to_every_account(self):
        with tempfile.TemporaryDirectory() as tmp:
            frame = Path(tmp) / "session/first_frame.png"
            frame.parent.mkdir()
            frame.write_bytes(b"png")
            frame.chmod(0o400)
            self.assertEqual(normalize_modes(tmp), 1)
            self.assertEqual(stat.S_IMODE(frame.stat().st_mode), 0o444)
            self.assertEqual(normalize_modes(tmp), 0)

    def test_a_candidate_file_linked_from_the_attempt_stays_writable_to_its_owner(self):
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp) / "attempt/outputs/terrain/manifest.json.lock"
            source.parent.mkdir(parents=True)
            source.write_bytes(b"")
            source.chmod(0o660)
            staged = Path(tmp) / "candidate/manifest.json.lock"
            staged.parent.mkdir()
            staged.hardlink_to(source)
            self.assertEqual(normalize_modes(Path(tmp) / "candidate"), 1)
            self.assertEqual(stat.S_IMODE(source.stat().st_mode), 0o644)


if __name__ == "__main__":
    unittest.main()
