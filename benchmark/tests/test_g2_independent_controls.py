"""Exercise control admission using actual source-bound plans and retained native inputs."""
import copy
import os
from pathlib import Path
import tempfile
import unittest

from handoff import install, load_json
from independent_controls import binding, read_plan
from native_temporal import admit, enroll
from sensor_operating_profile import read_operating_profile


@unittest.skipUnless(os.environ.get('G2_CONTROL_TEST_PLAN'), 'Requires a real source-bound control plan')
class IndependentControlsTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.path = Path(os.environ['G2_CONTROL_TEST_PLAN'])
        cls.plan = read_plan(cls.path)
        cls.policy = Path(__file__).resolve().parents[1]/'configs/split_registry.json'

    def changed(self, change):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)/'plan.json'
            plan = copy.deepcopy(self.plan)
            change(plan)
            install(path, plan)
            with self.assertRaises(ValueError):
                read_plan(path)

    def test_missing_counterfactual_rejected(self):
        self.changed(lambda plan: plan['cases'].pop('r1d0'))

    def test_coupled_counterfactual_rejected(self):
        self.changed(lambda plan: plan['cases']['r1d0'].update(damage=True))

    def test_future_event_rejected(self):
        self.changed(lambda plan: plan.update(onset_ns=plan['horizon_ns']))

    def test_partial_event_rejected(self):
        self.changed(lambda plan: plan.update(duration_ns=plan['horizon_ns']))

    def test_nonfinite_rate_rejected(self):
        self.changed(lambda plan: plan['background_cps'].update(value=-1))

    def test_unsourced_rate_rejected(self):
        self.changed(lambda plan: plan['background_cps'].update(value=plan['background_cps']['value']*2))

    def test_unsourced_damage_size_rejected(self):
        self.changed(lambda plan: plan['damage']['band'].update(max_size_m=1))

    def test_source_mutation_rejected(self):
        self.changed(lambda plan: plan['sources']['registry'].update(sha256='0'*64))

    def test_factorial_cases_share_causal_cohort(self):
        values = [binding(self.path, case) for case in self.plan['cases']]
        self.assertEqual(len({row['cohort'] for row in values}), 1)
        self.assertEqual(len({tuple(row['factors'].values()) for row in values}), len(values))

    def test_enrolled_cases_share_native_family_and_partition(self):
        enrollments = [load_json(self.path.parent/case/'enrollment/enrollment.json') for case in self.plan['cases']]
        self.assertEqual(len({row['family_id'] for row in enrollments}), 1)
        self.assertEqual(len({row['registry']['sha256'] for row in enrollments}), 1)
        profile = self.plan['sources']['profile']['path']
        admission = load_json(read_operating_profile(profile)['source_admission']['path'])
        for case, enrollment in zip(self.plan['cases'], enrollments):
            actual = admit(self.path.parent/case/'enrollment/enrollment.json', enrollment['native_root'], profile, admission)
            self.assertEqual(actual['controls'], binding(self.path, case))

    def test_controls_cannot_change_operating_profile(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            profile = self.plan['sources']['profile']['path']
            protocol = root/'protocol.json'
            install(protocol, load_json(self.plan['sources']['protocol']['path']))
            with self.assertRaisesRegex(ValueError, 'changed their native profile or protocol'):
                enroll(profile, protocol, root/'native', root/'enrollment', self.policy, controls=binding(self.path, 'r0d0'))


if __name__ == '__main__':
    unittest.main()
