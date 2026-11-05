"""Check source-backed compatibility classification without simulating a native solver."""
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src/temporal'))
from dynamics_compatibility import audit_compatibility


class CompatibilityTests(unittest.TestCase):
    def test_source_fields_do_not_grant_runtime_acceptance(self):
        report = audit_compatibility()
        rows = {row['field']: row for row in report['rows']}
        self.assertEqual(rows['time.scale']['status'], 'matched_declaration')
        self.assertEqual(rows['frame.origin']['status'], 'conversion_required')
        self.assertEqual(rows['force.srp']['status'], 'different_model')
        self.assertEqual(rows['force.thrust']['status'], 'different_model')
        self.assertEqual(report['unresolved'], [row['field'] for row in report['rows'] if row['status'] != 'matched_declaration'])
        self.assertFalse(report['receiver_dynamics_validated'])
        self.assertFalse(report['native_executed'])
        self.assertTrue(all(row['native_evidence']['sha256'] and row['reference_evidence']['sha256'] for row in rows.values()))


if __name__ == '__main__':
    unittest.main()
