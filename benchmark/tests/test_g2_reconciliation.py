"""Check real historical contract comparison and explicit non-acceptance."""
from pathlib import Path
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src/validation'))
from reconcile_g2_handover import differences, reconcile, register_document


class ReconciliationTests(unittest.TestCase):
    def test_real_historical_register_is_hash_verified(self):
        report = reconcile(ROOT / 'configs/g2_handover.json', ROOT / 'interface/inspector_sensor_reference_v2.json',
                           ROOT / 'interface/measurement_register_v1.yaml', ROOT.parent)
        self.assertEqual(report['historical_register']['sha256'], report['receiving']['expected_register_sha256'])
        self.assertTrue(report['permissions_unchanged'])
        self.assertTrue(report['field_set_unchanged'])
        self.assertFalse(report['upstream_realigned'])
        self.assertFalse(report['operational_ready'])
        self.assertTrue(any(row['path'] == '/protocol/pose_transform' for row in report['register_changes']))

    def test_absence_and_null_differ(self):
        result = differences({}, {'added': None})
        self.assertFalse(result[0]['before_present'])
        self.assertTrue(result[0]['after_present'])

    def test_duplicate_fields_cannot_hide_permission_drift(self):
        with self.assertRaisesRegex(ValueError, 'duplicate'):
            register_document({'fields': [{'field': 'x'}, {'field': 'x'}]})


if __name__ == '__main__':
    unittest.main()
