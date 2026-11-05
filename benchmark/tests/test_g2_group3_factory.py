"""Verify the actual Factory git object and immutable private export."""
import json
from pathlib import Path
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src/temporal'))
from prepare_group3_factory import CONFIG, prepare
from pilot_assets import sha256


class FactoryExportTests(unittest.TestCase):
    def test_real_export_resume_and_changed_bytes(self):
        parent = ROOT / '.native-runtime'
        parent.mkdir(exist_ok=True)
        with tempfile.TemporaryDirectory(dir=parent) as temporary:
            output = Path(temporary) / 'factory'
            prepare(output)
            prepare(output)
            source = output / 'factory/replicator.py'
            self.assertEqual(sha256(source), json.loads(CONFIG.read_text())['sha256'])
            source.write_bytes(source.read_bytes() + b'\n')
            with self.assertRaisesRegex(ValueError, 'source changed'):
                prepare(output)

    def test_frozen_and_external_destination_refused(self):
        with tempfile.TemporaryDirectory() as temporary:
            with self.assertRaises(ValueError):
                prepare(Path(temporary) / 'factory')


if __name__ == '__main__':
    unittest.main()
