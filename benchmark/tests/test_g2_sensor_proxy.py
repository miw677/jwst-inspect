"""Check source and observation refusals using retained native proxy evidence."""
import copy
import json
import os
from pathlib import Path
import tempfile
import unittest

from group3_frame_timing import journal
from handoff import load_json
from native_sensor_proxy import read_profile
from validate_sensor_proxy import check_observation


@unittest.skipUnless(os.environ.get('G2_SENSOR_PROXY_TEST_PROFILE'), 'Requires a source-bound native proxy profile')
class ProxyProfileTests(unittest.TestCase):
    def setUp(self):
        self.path = Path(os.environ['G2_SENSOR_PROXY_TEST_PROFILE'])
        self.profile, self.assumptions, self.settings = read_profile(self.path)

    def test_sources_and_independent_effects_are_explicit(self):
        for name, values in self.assumptions['channels'].items():
            self.assertIn(name, self.settings)
            self.assertIn('bias', values)
            self.assertIn('drift_per_s', values)
        self.assertFalse(self.profile['sensor_calibrated'])
        self.assertFalse(self.profile['alignment_budget_frozen'])

    def test_calibration_claim_refused(self):
        for key in ('sensor_calibrated', 'alignment_budget_frozen'):
            with self.subTest(key=key), tempfile.TemporaryDirectory() as directory:
                path = Path(directory)/'profile.json'
                path.write_text(json.dumps({**self.profile, key: True}))
                with self.assertRaisesRegex(ValueError, 'calibration'):
                    read_profile(path)

    def test_changed_effect_evidence_refused(self):
        name = next(iter(self.settings))
        from sensor_effects import effect_settings
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)/'settings.json'
            settings = load_json(self.settings[name])
            settings['settings']['bias']['value'][0] += self.assumptions['quantum']
            path.write_text(json.dumps(settings))
            with self.assertRaisesRegex(ValueError, 'differs'):
                effect_settings(path, width=self.profile['width'], units=self.profile['units'])


@unittest.skipUnless(os.environ.get('G2_SENSOR_PROXY_TEST_NATIVE'), 'Requires actual native proxy decisions')
class ProxyObservationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        root = Path(os.environ['G2_SENSOR_PROXY_TEST_NATIVE'])
        cls.rows = [row for role in load_json(root/'result.json')['arms'] for row in journal(root/role/'sensor_proxy/decisions')]
        cls.row, cls.name = next((row, name) for row in cls.rows for name, selected in row['selection'].items() if selected['valid'])

    def test_every_actual_observation_passes(self):
        for row in self.rows:
            for name, actual in row['observation'].items():
                check_observation(actual, row['selection'][name], actual['units'], row['epoch']['mission_ns'])

    def test_truth_field_refused(self):
        actual = {**self.row['observation'][self.name], 'true_state': {}}
        with self.assertRaisesRegex(ValueError, 'permitted'):
            check_observation(actual, self.row['selection'][self.name], actual['units'], self.row['epoch']['mission_ns'])

    def test_future_delivery_refused(self):
        actual = copy.deepcopy(self.row['observation'][self.name])
        selected = copy.deepcopy(self.row['selection'][self.name])
        actual['arrival_ns'] = selected['sample']['arrival_ns'] = self.row['epoch']['mission_ns']+1
        with self.assertRaisesRegex(ValueError, 'future'):
            check_observation(actual, selected, actual['units'], self.row['epoch']['mission_ns'])

    def test_unavailable_values_refused(self):
        row, name = next((row, name) for row in self.rows for name, selected in row['selection'].items() if not selected['valid'])
        actual = copy.deepcopy(row['observation'][name])
        actual['values'] = self.row['observation'][self.name]['values']
        with self.assertRaisesRegex(ValueError, 'missingness'):
            check_observation(actual, row['selection'][name], actual['units'], row['epoch']['mission_ns'])


if __name__ == '__main__':
    unittest.main()
