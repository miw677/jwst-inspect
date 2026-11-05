"""Check run-register refusals against actual native and temporal records."""
import copy
import os
from pathlib import Path
import tempfile
import unittest

from handoff import install, load_json
from run_measurement_register import build, observed_timing, validate


@unittest.skipUnless(os.environ.get('G2_RUN_REGISTER_ROOT') and os.environ.get('G2_RUN_REGISTER_AUDIT'), 'Needs retained native records and strict boundary audit')
class RunRegisterTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.root = Path(os.environ['G2_RUN_REGISTER_ROOT'])
        cls.audit = Path(os.environ['G2_RUN_REGISTER_AUDIT'])
        cls.document = build(cls.root, cls.audit)

    def test_native_and_exported_registers_reconcile(self):
        report = validate(self.document, self.root, self.audit)
        self.assertGreater(report['recorded_samples'], 0)
        self.assertGreater(report['model_calls'], 0)
        self.assertFalse(report['sensor_calibrated'])
        for row in self.document['roles'].values():
            self.assertFalse(row['target_enabled'])
            self.assertEqual(set(row['channel_scopes']), {'camera', 'inspector', 'environment', 'target'})
            for channel in row['telemetry'].values():
                self.assertIn('other consumers not verified', channel['model_consumption'])
                self.assertGreater(channel['sample_rate']['achieved_rate_hz'], 0)

    def test_observed_cadence_uses_acquisitions_not_declared_period(self):
        for row in self.document['roles'].values():
            camera = row['camera']['observed_timing']
            self.assertGreater(camera['recorded_samples'], row['camera']['recorded_rgb_model_calls'])
            self.assertEqual(sum(camera['delivery_status'].values()), camera['recorded_samples'])
            for channel in row['telemetry'].values():
                timing = channel['observed_timing']
                self.assertEqual(timing['recorded_samples'], channel['recorded_samples'])
                self.assertEqual(timing['observed_arrivals'], channel['delivered_samples'])
                ratio = timing['rate_ratio']
                self.assertEqual(ratio['numerator']*timing['acquisition_span_ns'],
                                 ratio['denominator']*timing['interval_count']*10**9)
                if channel['declaration']['sample_period_ns'] < timing['interval_min_ns']:
                    self.assertLess(timing['achieved_rate_hz'], 10**9/channel['declaration']['sample_period_ns'])

    def test_missing_arrivals_stay_missing_and_latency_is_observed(self):
        missing = 0
        for row in self.document['roles'].values():
            for channel in (row['camera'], *row['telemetry'].values()):
                timing = channel['observed_timing']
                self.assertEqual(timing['observed_arrivals']+timing['unavailable_arrivals'], timing['recorded_samples'])
                for event in timing['events']:
                    if event['arrival_ns'] is None:
                        missing += 1
                        self.assertIsNone(event['delivery_latency_ns'])
                    else:
                        self.assertEqual(event['delivery_latency_ns'], event['arrival_ns']-event['acquisition_ns'])
        self.assertGreater(missing, 0)

    def test_timing_edge_cases_refuse_false_cadence(self):
        row = next(iter(self.document['roles'].values()))
        episode = load_json(self.root/row['episode']['path'])
        samples = episode['telemetry']['samples'][:2]
        for subset in ([], samples[:1]):
            timing = observed_timing(subset, identity='sample_id', arrival='arrival_ns')
            self.assertIsNone(timing['achieved_rate_hz'])
        changed = copy.deepcopy(samples)
        changed[1]['acquisition_ns'] = changed[0]['acquisition_ns']
        self.assertIsNone(observed_timing(changed, identity='sample_id', arrival='arrival_ns')['achieved_rate_hz'])
        for kind in ('duplicate', 'early', 'boolean', 'float'):
            changed = copy.deepcopy(samples)
            if kind == 'duplicate':
                changed[1]['sample_id'] = changed[0]['sample_id']
            elif kind == 'early':
                changed[1]['arrival_ns'] = changed[1]['acquisition_ns']-1
            else:
                changed[0]['acquisition_ns'] = True if kind == 'boolean' else float(changed[0]['acquisition_ns'])
            with self.subTest(kind=kind), self.assertRaises(ValueError):
                observed_timing(changed, identity='sample_id', arrival='arrival_ns')

    def test_invented_observed_timing_refused(self):
        for key, value in (('acquisition_span_ns', 0), ('achieved_rate_hz', None), ('observed_arrivals', 0)):
            changed = copy.deepcopy(self.document)
            row = next(iter(changed['roles'].values()))
            row['camera']['observed_timing'][key] = value
            with self.subTest(key=key), self.assertRaises(ValueError):
                validate(changed, self.root, self.audit)

    def test_invented_privilege_calibration_or_consumption_refused(self):
        for key, value in [('model_input_permitted', False), ('sensor_calibrated', True), ('model_consumption', 'verified')]:
            changed = copy.deepcopy(self.document)
            row = next(iter(next(iter(changed['roles'].values()))['telemetry'].values()))
            row[key] = value
            with self.subTest(key=key), self.assertRaises(ValueError):
                validate(changed, self.root, self.audit)

    def test_missing_scope_channel_and_changed_source_refused(self):
        for kind in ('scope', 'channel', 'source', 'cadence', 'target'):
            changed = copy.deepcopy(self.document)
            row = next(iter(changed['roles'].values()))
            if kind == 'scope':
                del row['channel_scopes']['environment']
            elif kind == 'channel':
                row['telemetry'].pop(next(iter(row['telemetry'])))
            elif kind == 'source':
                changed['sources'][next(iter(changed['sources']))] = ''
            elif kind == 'cadence':
                next(iter(row['telemetry'].values()))['sample_rate']['achieved_rate_hz'] = 1
            else:
                row['target_enabled'] = True
            with self.subTest(kind=kind), self.assertRaises(ValueError):
                validate(changed, self.root, self.audit)

    def test_unverified_or_changed_native_audit_refused(self):
        with tempfile.TemporaryDirectory() as directory:
            for kind in ('unverified', 'source_drift'):
                audit = copy.deepcopy(load_json(self.audit))
                if kind == 'unverified':
                    audit['passed'] = False
                else:
                    audit['input_files']['result.json'] = ''
                path = Path(directory)/f'{kind}.json'
                install(path, audit)
                with self.subTest(kind=kind), self.assertRaises(ValueError):
                    build(self.root, path)


if __name__ == '__main__':
    unittest.main()
