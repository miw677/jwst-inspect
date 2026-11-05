"""Exercise native receiving admission using a real published acquisition."""
import copy
import unittest
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'src/temporal'))
from audit_group1 import checked, retained_path
from handoff import load_json
from native_reconciliation import admit_packet
from sensor_configuration import NativeSources


class NativeAdmissionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import csv
        cls.native = NativeSources()
        config = load_json(Path(__file__).resolve().parents[1]/'configs/g2_h05_source.json')
        root = Path(config['publication_root'])
        with checked(root, config['publication_manifest']).open() as stream:
            manifest = {row['path']: row for row in csv.DictReader(stream)}
        sequence = load_json(checked(root, config['sequence']))
        cls.metadata = load_json(retained_path(root, sequence['frames'][0]['state'], manifest))
        cls.target = cls.native.document('encounter')['target']
        cls.sha = cls.native.config['files']['solver']['sha256']

    def test_real_packet_preserves_com_rate(self):
        value = admit_packet(self.metadata, self.target, self.sha)
        packet = self.metadata['truth']['inspector_packet']
        self.assertEqual(value['center_of_mass_rate_body_m_s'], packet['center_of_mass_rate_body_m_s'])
        self.assertNotEqual(value['com_state'], value['body_state'])

    def test_changed_epoch_is_rejected(self):
        value = copy.deepcopy(self.metadata)
        value['truth']['world_packet']['epoch']['tdb_et_s'] += 1
        with self.assertRaisesRegex(ValueError, 'epoch'):
            admit_packet(value, self.target, self.sha)

    def test_changed_origin_or_solver_is_rejected(self):
        for key, replacement in (('origin', 'Sun'), ('units', 'km,km/s'), ('source', {'implementation_sha256': 'changed'})):
            value = copy.deepcopy(self.metadata)
            value['truth']['inspector_packet'][key] = replacement
            with self.assertRaises(ValueError):
                admit_packet(value, self.target, self.sha)

    def test_missing_com_rate_and_alias_drift_are_rejected(self):
        value = copy.deepcopy(self.metadata)
        del value['truth']['inspector_packet']['center_of_mass_rate_body_m_s']
        with self.assertRaises(KeyError):
            admit_packet(value, self.target, self.sha)
        value = copy.deepcopy(self.metadata)
        value['truth']['inspector_packet']['state'][0] += 1
        with self.assertRaisesRegex(ValueError, 'aliases'):
            admit_packet(value, self.target, self.sha)


if __name__ == '__main__':
    unittest.main()
