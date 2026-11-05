"""Check delivery admission against retained real native decisions."""
import copy
import os
from pathlib import Path
import unittest

from group3_frame_timing import journal
from prepare_live_delivery import adapt
from validate_live_delivery import check_selection


@unittest.skipUnless(os.environ.get('G2_LIVE_DELIVERY_TEST_INPUT'), 'Needs the retained native delivery probe')
class LiveDeliveryTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rows = [row for arm in Path(os.environ['G2_LIVE_DELIVERY_TEST_INPUT']).iterdir()
                    if (arm / 'delivery/decisions').is_dir() for row in journal(arm / 'delivery/decisions')]

    def test_recorded_call_census(self):
        seen = set()
        for row in self.rows:
            image_id, called = check_selection(row, row['selection'], seen)
            if called:
                seen.add(image_id)
        self.assertTrue(seen)

    def test_missing_cannot_trigger_model(self):
        row = copy.deepcopy(next(row for row in self.rows if row['selection']['status'] == 'missing'))
        row['model_called'] = True
        with self.assertRaisesRegex(ValueError, 'unavailable'):
            check_selection(row, row['selection'], set())

    def test_stale_cannot_trigger_model(self):
        row = copy.deepcopy(next(row for row in self.rows if row['selection']['status'] == 'stale'))
        row['model_called'] = True
        with self.assertRaisesRegex(ValueError, 'unavailable'):
            check_selection(row, row['selection'], set())

    def test_altered_selection_refused(self):
        row = copy.deepcopy(next(row for row in self.rows if row['model_called']))
        original = copy.deepcopy(row['selection'])
        row['selection']['arrival_ns'] = row['selection']['arrival_ns'] - 1
        with self.assertRaisesRegex(ValueError, 'causal packets'):
            check_selection(row, original, set())

    def test_completed_image_cannot_be_recomputed(self):
        row = next(row for row in self.rows if row['model_called'])
        with self.assertRaisesRegex(ValueError, 'recomputed'):
            check_selection(row, row['selection'], {row['selection']['image_id']})

    def test_drifted_harness_refused(self):
        with self.assertRaisesRegex(ValueError, 'integration point changed'):
            adapt('run_group3_pilot.py', '')


if __name__ == '__main__':
    unittest.main()
