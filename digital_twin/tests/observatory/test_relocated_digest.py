"""A text record relocated into a shared raw dataset verifies only through the exact digest pair its provenance record names."""

import hashlib
import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from observatory import ocean_selection
from observatory.inputs import relocated_digest


class RelocatedDigestTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        root = Path(self.directory.name)
        (root / "provenance").mkdir()
        self.record = root / "observatory_inputs/ocean/selection/manifest.json"
        self.record.parent.mkdir(parents=True)
        self.record.write_text('{"path": "/data/shared/raw/observatory_inputs/ocean/selection"}\n')
        self.shared = hashlib.sha256(self.record.read_bytes()).hexdigest()
        self.published = hashlib.sha256(b'{"path": "/data/shared/assets/x/attempt/inputs/ocean/selection"}\n').hexdigest()
        relpath = "observatory_inputs/ocean/selection/manifest.json"
        (root / "provenance/observatory_inputs_record.json").write_text(json.dumps({"relocated": {relpath: {"published_sha256": self.published, "sha256": self.shared}}}))
        (root / "manifest.csv").write_text("dataset,relpath,bytes,sha256,source\n")
        self.environment = patch.dict(os.environ, {"OBS_RAW_MANIFEST": str(root / "manifest.csv")})
        self.environment.start()

    def tearDown(self):
        self.environment.stop()
        self.directory.cleanup()

    def test_the_named_pair_resolves_and_nothing_else_does(self):
        self.assertEqual(relocated_digest(self.record, self.published), self.shared)
        self.assertIsNone(relocated_digest(self.record, "0" * 64))
        self.assertIsNone(relocated_digest(Path("/tmp/elsewhere.json"), self.published))

    def test_ocean_selection_accepts_the_relocated_record_and_refuses_other_bytes(self):
        self.assertEqual(ocean_selection._verified({"path": str(self.record), "sha256": self.published}), self.record)
        self.assertEqual(ocean_selection._verified({"path": str(self.record), "sha256": self.shared}), self.record)
        with self.assertRaises(ValueError):
            ocean_selection._verified({"path": str(self.record), "sha256": "1" * 64})


if __name__ == "__main__":
    unittest.main()
