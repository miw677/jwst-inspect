"""Verify private copy and partial hydration rules with real filesystem operations."""

import getpass
import os
import stat
import tempfile
import unittest
from pathlib import Path

from observatory.common import atomic_json, sha256
from observatory.layout import package_root
from observatory.publication import check_partial_hydration, copy_private_payload


class PrivateHydrationCopyTests(unittest.TestCase):
    def setUp(self):
        scratch = Path(os.environ.get("OBS_TEST_SCRATCH", f"/data/scratch/{getpass.getuser()}"))
        self.temporary = tempfile.TemporaryDirectory(prefix="observatory-hydration-copy-", dir=scratch)
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.publication = self.root / "publication"
        self.attempt = self.root / "attempt"
        self.source = self.publication / "attempt/inputs/settings.json"
        self.source.parent.mkdir(parents=True)
        self.source.write_bytes((package_root() / "config/observatory/director_palette.json").read_bytes())
        self.source.chmod(stat.S_IRUSR | stat.S_IRGRP | stat.S_IROTH)
        self.destination = self.attempt / "inputs/settings.json"
        self.destination.parent.mkdir(parents=True)
        self.checksum = sha256(self.source)
        self.size = self.source.stat().st_size
        self.manifest = {"files": {"attempt/inputs/settings.json": {"sha256": self.checksum, "bytes": self.size}}}

    def test_read_only_source_produces_independent_writable_private_copy(self):
        copy_private_payload(self.source, self.destination, self.checksum, self.size)
        self.assertNotEqual(self.source.stat().st_ino, self.destination.stat().st_ino)
        self.assertTrue(self.destination.stat().st_mode & stat.S_IWUSR)
        self.assertFalse(self.source.stat().st_mode & stat.S_IWUSR)
        self.assertEqual(sha256(self.destination), self.checksum)
        atomic_json(self.destination, {"private_attempt": str(self.attempt)})
        self.assertEqual(sha256(self.source), self.checksum)

    def test_pristine_partial_copy_is_verified_without_changing_it(self):
        self.destination.write_bytes(self.source.read_bytes())
        self.destination.chmod(stat.S_IRUSR)
        retained = check_partial_hydration(self.attempt, self.publication, self.manifest, "inputs")
        self.assertEqual(retained, {"inputs/settings.json"})
        self.assertFalse(self.destination.stat().st_mode & stat.S_IWUSR)
        self.assertEqual(sha256(self.destination), self.checksum)

    def test_changed_partial_copy_is_refused_and_preserved(self):
        atomic_json(self.destination, {"private_attempt": str(self.attempt)})
        before = sha256(self.destination)
        with self.assertRaisesRegex(ValueError, "relocated or changed bytes"):
            check_partial_hydration(self.attempt, self.publication, self.manifest, "inputs")
        self.assertEqual(sha256(self.destination), before)
        self.assertEqual(sha256(self.source), self.checksum)

    def test_mutable_link_cannot_write_through_to_publication(self):
        self.destination.symlink_to(self.source)
        with self.assertRaisesRegex(ValueError, "symlink"):
            copy_private_payload(self.source, self.destination, self.checksum, self.size)
        with self.assertRaisesRegex(ValueError, "symlink"):
            check_partial_hydration(self.attempt, self.publication, self.manifest, "inputs")
        self.assertEqual(sha256(self.source), self.checksum)
        self.assertFalse(self.source.stat().st_mode & stat.S_IWUSR)

    def test_raw_input_link_is_accepted_only_for_the_verified_publication(self):
        raw_source = self.source.with_suffix(".data")
        raw_source.write_bytes(self.source.read_bytes())
        raw_destination = self.destination.with_suffix(".data")
        raw_destination.symlink_to(raw_source)
        manifest = {"files": {"attempt/inputs/settings.data": {"sha256": self.checksum, "bytes": self.size}}}
        self.assertEqual(check_partial_hydration(self.attempt, self.publication, manifest, "inputs"), {"inputs/settings.data"})
        raw_destination.unlink()
        raw_destination.symlink_to(self.source)
        with self.assertRaisesRegex(ValueError, "expected publication link"):
            check_partial_hydration(self.attempt, self.publication, manifest, "inputs")

    def test_parent_link_and_bad_copy_digest_are_refused_without_publication_changes(self):
        alias = self.root / "linked-inputs"
        alias.symlink_to(self.source.parent, target_is_directory=True)
        with self.assertRaisesRegex(ValueError, "symlink"):
            copy_private_payload(self.source, alias / "private.json", self.checksum, self.size)
        with self.assertRaisesRegex(ValueError, "missing or changed"):
            copy_private_payload(self.source, self.destination, "0" * len(self.checksum), self.size)
        self.assertFalse(self.destination.exists())
        self.assertEqual(list(self.destination.parent.glob("*.hydrating")), [])
        self.assertEqual(sha256(self.source), self.checksum)


if __name__ == "__main__":
    unittest.main()
