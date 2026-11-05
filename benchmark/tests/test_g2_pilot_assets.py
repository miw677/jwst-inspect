"""Exercise real publication identity and private source admission without simulator stand-ins."""
import json
import os
from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src/temporal'))
from pilot_assets import current_assets
from prepare_group3_runtime import prepare


class PilotAssetTests(unittest.TestCase):
    def test_missing_publication_fails_before_native_import(self):
        with self.assertRaisesRegex(ValueError, 'one current'):
            current_assets('/data/shared/assets', ['does-not-exist'])

    def test_dependency_cannot_export_outside_personal_runtime(self):
        with tempfile.TemporaryDirectory() as root:
            with self.assertRaises(ValueError):
                prepare(os.environ.get('G2_GROUP3_SOURCE_ROOT', '/data/groups/autonomous/jwst_inspect'), root)

    def test_current_frame_release_has_complete_inventory(self):
        report = current_assets('/data/shared/assets', ['frame_reference'])
        self.assertFalse(report['runtime_executed'])
        release = report['assets']['frame_reference']
        self.assertTrue(release['admitted'], release['defects'])
        self.assertFalse(release['native_qualified'])


if __name__ == '__main__':
    unittest.main()
