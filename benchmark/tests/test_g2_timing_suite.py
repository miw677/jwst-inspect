"""Exercise timing-suite refusals with retained native settings and measurements."""
import copy
import json
import os
from pathlib import Path
import shutil
import tempfile
import unittest

from handoff import digest, load_json
from native_timing_suite import read_plan
from validate_timing_suite import check_coverage


@unittest.skipUnless(os.environ.get('G2_TIMING_TEST_CONFIGURATION'), 'Requires the retained source-bound timing plan')
class TimingPlanTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name) / 'configuration'
        shutil.copytree(os.environ['G2_TIMING_TEST_CONFIGURATION'], self.root)
        self.path = self.root / 'suite.json'

    def test_complete_plan(self):
        plan = read_plan(self.path)
        self.assertEqual(set(plan['cases']), set(load_json(self.root / 'assumptions.json')['cases']))

    def test_missing_control_refused(self):
        plan = load_json(self.path)
        plan['cases'].pop(next(iter(plan['cases'])))
        self.path.write_text(json.dumps(plan))
        with self.assertRaisesRegex(ValueError, 'omitted'):
            read_plan(self.path)

    def test_changed_source_refused(self):
        assumptions = load_json(self.root / 'assumptions.json')
        assumptions['source_specification']['sha256'] = '0' * len(assumptions['source_specification']['sha256'])
        (self.root / 'assumptions.json').write_text(json.dumps(assumptions))
        plan = load_json(self.path)
        plan['assumptions']['sha256'] = digest(self.root / 'assumptions.json')
        self.path.write_text(json.dumps(plan))
        with self.assertRaisesRegex(ValueError, 'source changed'):
            read_plan(self.path)

    def test_weakened_budget_refused(self):
        plan = load_json(self.path)
        name = next(iter(plan['cases']))
        spec_path = self.root / plan['cases'][name]['specification']['path']
        spec = load_json(spec_path)
        spec['max_age_ns']['value'] += 1
        spec_path.write_text(json.dumps(spec))
        plan['cases'][name]['specification']['sha256'] = digest(spec_path)
        self.path.write_text(json.dumps(plan))
        with self.assertRaisesRegex(ValueError, 'age budgets'):
            read_plan(self.path)


@unittest.skipUnless(os.environ.get('G2_TIMING_TEST_OUTPUT'), 'Requires the real native suite report')
class TimingCoverageTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.report = load_json(Path(os.environ['G2_TIMING_TEST_OUTPUT']) / 'summary.json')

    def test_every_shared_pose_matches(self):
        self.assertTrue(self.report['passed'])
        self.assertTrue(all(row['identical'] for roles in self.report['matched'].values() for row in roles.values()))

    def test_zero_call_normal_is_not_coverage(self):
        row = copy.deepcopy(next(iter(self.report['cases']['normal']['roles'].values())))
        row['inferences'] = 0
        with self.assertRaisesRegex(ValueError, 'Normal control'):
            check_coverage('normal', row, [])

    def test_loss_cannot_expose_inference(self):
        row = copy.deepcopy(next(iter(self.report['cases']['all_loss']['roles'].values())))
        row['inferences'] += 1
        with self.assertRaisesRegex(ValueError, 'Total-loss'):
            check_coverage('all_loss', row, [])

    def test_missing_reuse_is_not_coverage(self):
        row = copy.deepcopy(next(iter(self.report['cases']['capture_gap']['roles'].values())))
        row['reused'] = 0
        with self.assertRaisesRegex(ValueError, 'fresh-image reuse'):
            check_coverage('capture_gap', row, [])

    def test_no_sensor_calibration_claim(self):
        self.assertFalse(self.report['sensor_calibrated'])
        self.assertFalse(self.report['alignment_budget_frozen'])
        self.assertFalse(self.report['operational_ready'])


if __name__ == '__main__':
    unittest.main()
