"""Check source-derived configuration and rejection of unsourced settings."""
import copy
import json
from pathlib import Path
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src/temporal'))
from dataset import digest
from sensor_configuration import NativeSources, optical_axes, read_settings, sensor_plan


class SensorConfigurationTests(unittest.TestCase):
    def test_source_plan_matches_committed_contract(self):
        plan = sensor_plan()
        self.assertEqual(plan, json.loads((ROOT / 'configs/g2_sensor_configuration.json').read_text()))
        self.assertFalse(plan['operational_ready'])
        self.assertIsNone(plan['camera']['settings']['camera.sample_period_ns']['value'])
        self.assertTrue(all(not row['model_input'] for row in plan['channels'].values()))

    def test_repeated_published_knob_defaults_agree(self):
        native = NativeSources()
        self.assertGreater(native.knob_default('capture', 'OBS_CAPTURE_CALIBRATION_RTOL'), 0)
        self.assertGreater(native.knob_default('capture', 'OBS_CAPTURE_MOUNT_POSITION_TOL_M'), 0)

    def test_unknown_optical_axes_are_rejected(self):
        with self.assertRaisesRegex(ValueError, 'native camera axes'):
            optical_axes('unknown', {'right': '+X', 'down': '+Y', 'forward': '+Z'})

    def test_changed_source_pin_is_rejected(self):
        config = json.loads((ROOT / 'configs/g2_native_sources.json').read_text())
        config['files']['scene']['sha256'] = '0' * 64
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'sources.json'
            path.write_text(json.dumps(config))
            with self.assertRaisesRegex(ValueError, 'checksum'):
                NativeSources(path)

    def test_resolution_requires_exact_evidence_value_and_units(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            evidence = root / 'authored_protocol.json'
            evidence.write_text(json.dumps({'scope': 'authored contract case, not measurement', 'period_ns': 1}))
            row = {'value': 1, 'source': 'protocol', 'evidence': {'path': str(evidence), 'sha256': digest(evidence)},
                   'pointer': '/period_ns', 'units': 'ns', 'reason': 'Authored validator rejection case'}
            settings = root / 'settings.json'
            document = {'schema': 'g2_resolved_settings_v1', 'settings': {'camera.sample_period_ns': row}}
            settings.write_text(json.dumps(document))
            self.assertEqual(read_settings(settings)['camera.sample_period_ns']['value'], 1)
            with self.assertRaisesRegex(ValueError, 'maximum rate'):
                sensor_plan(settings=settings)
            changed = copy.deepcopy(document)
            changed['settings']['camera.sample_period_ns']['value'] = 2
            settings.write_text(json.dumps(changed))
            with self.assertRaisesRegex(ValueError, 'differs from its evidence'):
                read_settings(settings)


if __name__ == '__main__':
    unittest.main()
