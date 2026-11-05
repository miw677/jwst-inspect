"""Check sourced sensor-model settings without representing them as physical calibration."""
import copy
from pathlib import Path
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src/temporal'))
from handoff import canonical, digest, install
from sensor_effects import effect_settings


class SensorEffectSettingsTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.values = {'sample_period_ns': 1, 'sample_phase_ns': 0, 'latency_ns': 0, 'latency_jitter_ns': 0,
                       'dropout_probability': 0.0, 'bias': [0.0], 'drift_per_s': [0.0],
                       'noise_std': [0.0], 'quantization_step': [0.0]}
        self.units = {name: 'ns' for name in ('sample_period_ns', 'sample_phase_ns', 'latency_ns', 'latency_jitter_ns')}
        self.units.update(dropout_probability='probability', bias='m', drift_per_s='m/s', noise_std='m', quantization_step='m')

    def settings(self, values=None):
        values = values or self.values
        source = self.root / 'authored-parameter-contract.json'
        source.write_bytes(canonical({'scope': 'Authored parameter contract, not operating settings', 'parameters': values}) + b'\n')
        settings = {'schema': 'g2_resolved_settings_v1', 'settings': {name: {
            'value': value, 'source': 'protocol', 'evidence': {'path': str(source), 'sha256': digest(source)},
            'pointer': f'/parameters/{name}', 'units': self.units[name], 'reason': 'Authored numerical interface case only'}
            for name, value in values.items()}}
        path = self.root / 'settings.json'
        path.write_bytes(canonical(settings) + b'\n')
        return path

    def test_complete_zero_effect_control_remains_explicit(self):
        values, sources = effect_settings(self.settings(), width=1, units='m')
        self.assertEqual(values, self.values)
        self.assertTrue(all(row['source'] == 'protocol' for row in sources.values()))

    def test_missing_effect_is_not_silently_disabled(self):
        values = copy.deepcopy(self.values)
        del values['drift_per_s']
        with self.assertRaisesRegex(ValueError, 'complete, explicit'):
            effect_settings(self.settings(values), width=1, units='m')

    def test_invalid_width_timing_loss_or_noise_is_rejected(self):
        for key, value in (('sample_period_ns', 0), ('sample_phase_ns', 1), ('latency_jitter_ns', 1),
                           ('dropout_probability', 2), ('bias', [0.0, 1.0]), ('noise_std', [-1.0]),
                           ('quantization_step', [-1.0]), ('drift_per_s', [True])):
            values = {**self.values, key: value}
            with self.subTest(key=key), self.assertRaises(ValueError):
                effect_settings(self.settings(values), width=1, units='m')

    def test_changed_units_or_source_cannot_be_accepted(self):
        path = self.settings()
        with self.assertRaisesRegex(ValueError, 'units disagree'):
            effect_settings(path, width=1, units='rad')
        (self.root / 'authored-parameter-contract.json').write_text('{}')
        with self.assertRaisesRegex(ValueError, 'checksum mismatch'):
            effect_settings(path, width=1, units='m')


if __name__ == '__main__':
    unittest.main()
