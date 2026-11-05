"""Check the real reference and labelled contract mutations, never a fake flight."""
import copy
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src/temporal'))
from dynamics_reference import audit_reference, validate_binding, validate_burn_interval


class DynamicsReferenceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.reference = audit_reference()

    def setUp(self):
        source = self.reference['contract']
        self.binding = {'version': 'g2_dynamics_binding_v1',
                        'reference_sha256': self.reference['reference']['sha256'],
                        'inspector_sha256': source['inputs']['inspector_spec.yaml']['sha256'],
                        'conventions': copy.deepcopy(source['conventions']),
                        'force_model': copy.deepcopy(source['force_model']), 'state_frame': 'rot',
                        'velocity_frame_rate_term': True, 'rotating_acceleration_terms': True,
                        'time_conversion': 'utc_tai_tt_tdb', 'thrust_edge_policy': 'step_aligned',
                        'integration_origin_ns': 0}

    def test_reference_is_not_receiver_acceptance(self):
        self.assertTrue(self.reference['reference_verified'])
        self.assertFalse(self.reference['receiver_dynamics_validated'])
        self.assertFalse(self.reference['operational_ready'])
        validate_binding(self.binding, reference=self.reference)

    def test_wrong_inspector_time_or_force_is_rejected(self):
        for key, value in (('inspector_sha256', '0' * 64), ('time_conversion', 'utc_plus_periodic'),
                           ('velocity_frame_rate_term', False), ('rotating_acceleration_terms', False),
                           ('force_model', {}), ('conventions', {})):
            with self.subTest(key=key), self.assertRaises(ValueError):
                validate_binding({**self.binding, key: value}, reference=self.reference)

    def test_misaligned_edges_require_explicit_partial_steps(self):
        command = {'burn_start_ns': 1, 'burn_end_ns': 11, 'native_command': {'contract_mutation': True}}
        with self.assertRaisesRegex(ValueError, 'inside a step'):
            validate_burn_interval(command, self.binding, 10)
        validate_burn_interval(command, {**self.binding, 'thrust_edge_policy': 'split_step'}, 10)
        validate_burn_interval({**command, 'burn_start_ns': 10, 'burn_end_ns': 20}, self.binding, 10)


if __name__ == '__main__':
    unittest.main()
