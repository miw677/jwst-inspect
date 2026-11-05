"""Exercise completeness and fail-closed edits using the actual G2-16 contracts."""
import copy
import importlib.util
from pathlib import Path
import unittest

ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location('measurement_register', ROOT/'src/validation/measurement_register.py')
REGISTER = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(REGISTER)


class MeasurementRegisterTests(unittest.TestCase):
    def setUp(self):
        self.document = REGISTER.load(ROOT/'interface/measurement_register_v2.json')

    def test_rebuild_and_complete_packet_coverage(self):
        self.assertEqual(self.document, REGISTER.build(ROOT))
        report = REGISTER.validate(self.document, ROOT)
        packet = REGISTER.schema_fields({name: REGISTER.load(ROOT/REGISTER.SOURCES[name]) for name in ('observation', 'temporal')})
        self.assertTrue(set(packet).issubset({row['field'] for row in self.document['fields']}))
        self.assertTrue(report['specification_coverage_complete'])
        self.assertFalse(report['sensor_calibrated'])
        self.assertFalse(report['operational_ready'])

    def test_missing_duplicate_and_changed_source_refused(self):
        missing, duplicate, changed = (copy.deepcopy(self.document) for _ in range(3))
        missing['fields'].pop()
        duplicate['fields'].append(copy.deepcopy(duplicate['fields'][0]))
        changed['sources']['legacy']['sha256'] = '0'*64
        for document in (missing, duplicate, changed):
            with self.subTest(kind=list(document)), self.assertRaises(ValueError):
                REGISTER.validate(document, ROOT)

    def test_every_required_facet_is_enforced(self):
        for key in REGISTER.FACETS:
            document = copy.deepcopy(self.document)
            del document['fields'][0][key]
            with self.subTest(facet=key), self.assertRaises(ValueError):
                REGISTER.validate(document, ROOT)

    def test_privilege_and_target_changes_refused(self):
        for key in ('privilege', 'target', 'scope'):
            document = copy.deepcopy(self.document)
            if key == 'privilege':
                row = next(r for r in document['fields'] if r['field'].startswith('simulator_truth.'))
                row['model_access'] = 'permitted_observation'
            elif key == 'target':
                document['target_telemetry']['enabled_by_default'] = True
            else:
                del document['channel_scopes']['environment']
            with self.subTest(change=key), self.assertRaises(ValueError):
                REGISTER.validate(document, ROOT)

    def test_units_bounds_and_calibration_cannot_be_invented(self):
        for key in ('units', 'range', 'error_budget', 'sample_rate'):
            document = copy.deepcopy(self.document)
            row = next(r for r in document['fields'] if r['field'] == 'pose_estimate.position_m')
            if key == 'units':
                row[key] = 'kilometre'
            else:
                row[key]['status'] = 'measured'
                row[key]['value'] = 0
            with self.subTest(change=key), self.assertRaises(ValueError):
                REGISTER.validate(document, ROOT)

    def test_camera_rate_is_not_hardware_ceiling(self):
        row = next(r for r in self.document['fields'] if r['field'] == 'camera_observation.image_asset_ref')
        self.assertEqual(row['sample_rate']['status'], 'scenario_required')
        self.assertIsNone(row['sample_rate']['value'])
        self.assertIsNone(row['sample_rate']['period_setting']['value'])
        self.assertEqual(row['sample_rate']['hardware_ceiling']['reason'], 'Hardware reference ceiling only')

    def test_semantic_units_and_timestamp_frames(self):
        rows = {row['field']: row for row in self.document['fields']}
        self.assertEqual(rows['damage_estimates[].location_covariance']['units'], 'metre squared')
        self.assertEqual(rows['damage_estimates[].affected_area_m2']['units'], 'square metre')
        self.assertEqual(rows['temporal.channels.camera_rgb.acquisition_time']['coordinate_frame'], 'simulation clock')
        self.assertEqual(rows['temporal.channels.camera_rgb.max_age_ns']['units'], 'nanosecond')


if __name__ == '__main__':
    unittest.main()
