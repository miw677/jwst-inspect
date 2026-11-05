"""Verify receiving checks against published contracts without simulation claims."""
import copy
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location('g2_handover', ROOT / 'src/validation/validate_g2_handover.py')
MOD = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(MOD)


class HandoverTests(unittest.TestCase):
    def test_live_published_contracts(self):
        receipt = MOD.inspect_handover(ROOT / 'configs/g2_handover.json', ROOT / 'interface/inspector_sensor_reference_v2.json', ROOT / 'interface/measurement_register_v1.yaml')
        for name, accepted in receipt['checks'].items():
            if name not in ('frozen_register_digest', 'measurement_extends_inspector'):
                self.assertTrue(accepted, name)
        self.assertEqual(receipt['checks']['frozen_register_digest'], receipt['expected_register_sha256'] == receipt['evidence']['benchmark_register']['sha256'])
        self.assertFalse(receipt['pilot_accepted'])
        self.assertFalse(receipt['operational_ready'])
        self.assertFalse(receipt['checks']['measurement_extends_inspector'])

    def test_historical_sensor_pin_is_not_silently_relabelled(self):
        receipt = MOD.inspect_handover(ROOT / 'configs/g2_handover.json', ROOT / 'interface/inspector_sensor_reference_v1.json', ROOT / 'interface/measurement_register_v1.yaml')
        self.assertFalse(receipt['checks']['inspector_source_digest'])
        self.assertTrue(receipt['checks']['inspector_copied_sections'])

    def test_corrupt_pin_rejected(self):
        config = json.loads((ROOT / 'configs/g2_handover.json').read_text())
        config['sources']['measurement']['sha256'] = '0' * 64
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'config.json'
            path.write_text(json.dumps(config))
            with self.assertRaisesRegex(ValueError, 'checksum mismatch'):
                MOD.inspect_handover(path, ROOT / 'interface/inspector_sensor_reference_v1.json', ROOT / 'interface/measurement_register_v1.yaml')

    def test_privilege_drift_and_receipt_immutability(self):
        register = json.loads((ROOT / 'interface/measurement_register_v1.yaml').read_text())
        register = copy.deepcopy(register)
        row = next(row for row in register['fields'] if row['field'] == 'simulator_truth.perfect_depth')
        row['model_access'] = 'permitted_observation'
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'register.json'
            path.write_text(json.dumps(register))
            receipt = MOD.inspect_handover(ROOT / 'configs/g2_handover.json', ROOT / 'interface/inspector_sensor_reference_v1.json', path)
            self.assertFalse(receipt['checks']['record_privileges'])
            output = Path(directory) / 'receipt.json'
            MOD.write_receipt(output, receipt)
            with self.assertRaises(FileExistsError):
                MOD.write_receipt(output, receipt)
            self.assertEqual(json.loads(output.read_text()), receipt)


if __name__ == '__main__':
    unittest.main()
