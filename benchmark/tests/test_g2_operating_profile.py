"""Reject altered operating budgets using source-bound native records."""
import copy
import json
import os
from pathlib import Path
import tempfile
import unittest

from group3_frame_timing import journal
from handoff import load_json, verify_reference
from sensor_operating_profile import motion_budget, read_operating_profile
from validate_operating_profile import delivery_rows, independent_run


@unittest.skipUnless(os.environ.get('G2_OPERATING_TEST_PROFILE'), 'Requires a source-derived native operating profile')
class OperatingProfileTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.path = Path(os.environ['G2_OPERATING_TEST_PROFILE'])
        cls.profile = read_operating_profile(cls.path)
        cls.role = next(iter(cls.profile['roles']))

    def test_budget_uses_tightest_source_limit(self):
        for row in self.profile['roles'].values():
            budget = row['budget']
            self.assertEqual(budget['alignment_budget_ns'], min(budget['candidates_ns'].values()))
            self.assertGreater(budget['camera_speed_bound_mps'], budget['mission_limits']['velocity_limit_mps'])

    def test_same_source_cannot_qualify_itself(self):
        with self.assertRaisesRegex(ValueError, 'separate native run'):
            independent_run(self.profile, self.profile['source_root'])

    def test_changed_budget_rejected(self):
        document = copy.deepcopy(self.profile)
        document['roles'][self.role]['budget']['alignment_budget_ns'] += 1
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)/'profile.json'
            path.write_text(json.dumps(document))
            with self.assertRaisesRegex(ValueError, 'source derivation'):
                read_operating_profile(path)

    def test_calibration_promotion_rejected(self):
        for key in ('sensor_calibrated', 'full_flight_qualified'):
            with self.subTest(key=key), tempfile.TemporaryDirectory() as directory:
                path = Path(directory)/'profile.json'
                path.write_text(json.dumps({**self.profile, key: True}))
                with self.assertRaisesRegex(ValueError, 'source derivation'):
                    read_operating_profile(path)

    def test_nonfinite_motion_limit_rejected(self):
        row = self.profile['roles'][self.role]
        for invalid in (0, -1, float('nan'), float('inf')):
            with self.subTest(invalid=invalid):
                mission = {**row['budget']['mission_limits'], 'velocity_limit_mps': invalid}
                with self.assertRaisesRegex(ValueError, 'finite positive'):
                    motion_budget(mission, row['binding']['camera_in_body_transform'], self.profile['max_age_ns']['value'])


@unittest.skipUnless(os.environ.get('G2_SENSOR_PROXY_TEST_NATIVE'), 'Requires actual native delivery records')
class OperatingDeliveryTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        root = Path(os.environ['G2_SENSOR_PROXY_TEST_NATIVE'])
        role = next(iter(load_json(root/'result.json')['arms']))
        cls.packets = load_json(root/role/'delivery/outcomes.json')['packets']
        cls.epochs = sorted({load_json(verify_reference(row['payload']['callback'], root/role))['mission_ns']
                             for row in journal(root/role/'delivery/queue') if row['operation']=='advance'})
        cls.delivered = next(row for row in cls.packets if row['status']=='delivered')

    def test_actual_delivery_census_preserved(self):
        rows = delivery_rows('native', 'camera', self.packets, self.epochs)
        self.assertEqual(len(rows), len(self.packets))
        self.assertTrue(all(row['callback_rounding_ns'] >= 0 for row in rows if row['callback_rounding_ns'] is not None))

    def test_delayed_callback_cannot_hide_as_transport(self):
        row = {**self.delivered, 'delivery_ns': self.delivered['delivery_ns']+1}
        with self.assertRaisesRegex(ValueError, 'first eligible'):
            delivery_rows('native', 'camera', [row], self.epochs)

    def test_pending_ready_before_shutdown_rejected(self):
        row = {**self.delivered, 'delivery_ns': None, 'status': 'pending'}
        with self.assertRaisesRegex(ValueError, 'eligible for delivery'):
            delivery_rows('native', 'camera', [row], self.epochs)

    def test_dropped_packet_cannot_retain_delivery(self):
        row = {**self.delivered, 'status': 'dropped'}
        with self.assertRaisesRegex(ValueError, 'Undelivered'):
            delivery_rows('native', 'camera', [row], self.epochs)


if __name__ == '__main__':
    unittest.main()
