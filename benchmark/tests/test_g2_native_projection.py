"""Check projection evidence admission against retained real renderer captures."""
import copy
import os
from pathlib import Path
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src/temporal'))
from capture_native_projection import verify_capture
from group3_frame_timing import collect
from group3_sensor_profile import build_profile
from handoff import load_json
from native_projection import attach_profile, residuals


@unittest.skipUnless(os.environ.get('G2_NATIVE_PROJECTION_TEST_PROBE'), 'Requires retained real projection evidence')
class ProjectionEvidenceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.root = Path(os.environ['G2_NATIVE_PROJECTION_TEST_PROBE'])
        cls.result = load_json(cls.root / 'result.json')

    def test_complete_buffer_inventory_verifies(self):
        verify_capture(self.root, self.result)

    def test_duplicate_native_frame_is_refused(self):
        changed = copy.deepcopy(self.result)
        changed['frames'].append(changed['frames'][0])
        with self.assertRaisesRegex(ValueError, 'repeats a frame'):
            verify_capture(self.root, changed)

    def test_missing_pair_member_is_refused(self):
        changed = copy.deepcopy(self.result)
        changed['frames'][0]['artifacts'].pop('realtime.png')
        with self.assertRaisesRegex(ValueError, 'omits required buffers'):
            verify_capture(self.root, changed)

    def test_changed_buffer_digest_is_refused(self):
        changed = copy.deepcopy(self.result)
        changed['frames'][0]['artifacts']['world_positions.npy'] = changed['frames'][0]['artifacts']['camera.json']
        with self.assertRaisesRegex(ValueError, 'evidence changed'):
            verify_capture(self.root, changed)

    def test_direct_mask_cannot_be_omitted(self):
        if 'geometry_foreground.npy' not in self.result['frames'][0]['artifacts']:
            self.skipTest('Requires direct foreground capture')
        changed = copy.deepcopy(self.result)
        changed['frames'][0]['artifacts'].pop('geometry_foreground.npy')
        with self.assertRaisesRegex(ValueError, 'omits required foreground mask'):
            verify_capture(self.root, changed)

    def test_direct_mask_digest_is_verified(self):
        if 'geometry_foreground.npy' not in self.result['frames'][0]['artifacts']:
            self.skipTest('Requires direct foreground capture')
        changed = copy.deepcopy(self.result)
        changed['frames'][0]['artifacts']['geometry_foreground.npy'] = changed['frames'][0]['artifacts']['geometry_rgba.npy']
        with self.assertRaisesRegex(ValueError, 'evidence changed'):
            verify_capture(self.root, changed)

    @unittest.skipUnless(os.environ.get('G2_NATIVE_PROJECTION_TEST_LEGACY'), 'Requires retained HDR-only capture')
    def test_legacy_hdr_is_not_a_coverage_authority(self):
        root = Path(os.environ['G2_NATIVE_PROJECTION_TEST_LEGACY'])
        result = load_json(root / 'result.json')
        with self.assertRaisesRegex(ValueError, 'direct native foreground mask'):
            residuals(root / result['frames'][0]['directory'], float(os.environ.get('G2_NATIVE_PROJECTION_PIXEL_TOLERANCE', '1.0')))

    @unittest.skipUnless(os.environ.get('G2_NATIVE_PROJECTION_TEST_FULL'), 'Requires complete replay proof')
    def test_full_profile_keeps_qualification_boundaries(self):
        native = Path(os.environ['G2_NATIVE_CAMERA_TEST_INPUT'])
        source = Path(os.environ.get('G2_GROUP3_SOURCE_ROOT', str(ROOT / '.native-runtime/group3-6655fb1')))
        rows, provenance = collect(native, source)
        original = build_profile(native, rows, provenance)
        full = Path(os.environ['G2_NATIVE_PROJECTION_TEST_FULL'])
        attached = attach_profile(original, full / 'capture', full / 'audit')
        self.assertFalse(attached['sensor_calibrated'])
        self.assertFalse(attached['operational_ready'])
        for role, profile in attached['profiles'].items():
            self.assertEqual(profile['projection_validation']['views'], original['profiles'][role]['captures'])
            self.assertFalse(profile['projection_validation']['live_capture_calibrated'])
        with self.assertRaisesRegex(ValueError, 'complete native profile'):
            attach_profile(original, self.root, Path(os.environ['G2_NATIVE_PROJECTION_TEST_PROBE_AUDIT']))


if __name__ == '__main__':
    unittest.main()
