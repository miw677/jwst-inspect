"""Verify enrollment and source identity against retained native configuration."""
import copy
import json
import os
from pathlib import Path
import tempfile
import unittest

from handoff import load_json
from native_temporal import admit, enroll, export
from sensor_operating_profile import read_operating_profile


@unittest.skipUnless(os.environ.get('G2_OPERATING_TEST_PROFILE'), 'Requires the retained native operating profile')
class NativeTemporalTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.profile_path = Path(os.environ['G2_OPERATING_TEST_PROFILE'])
        cls.profile = read_operating_profile(cls.profile_path)
        cls.admission = load_json(cls.profile['source_admission']['path'])
        cls.policy = Path(__file__).resolve().parents[1]/'configs/split_registry.json'

    def prepare(self, directory):
        root = Path(directory)
        protocol = root/'protocol.json'
        protocol.write_text(json.dumps(self.admission['protocol']))
        result = enroll(self.profile_path, protocol, root/'native', root/'enrollment', self.policy)
        return root, root/'enrollment/enrollment.json', result

    def test_enrollment_matches_actual_native_sources(self):
        with tempfile.TemporaryDirectory() as directory:
            root, path, result = self.prepare(directory)
            self.assertEqual(admit(path, root/'native', self.profile_path, self.admission), result)

    def test_existing_native_capture_cannot_be_pre_enrolled(self):
        with tempfile.TemporaryDirectory() as directory:
            root, path, result = self.prepare(directory)
            (root/'native').mkdir()
            with self.assertRaisesRegex(ValueError, 'precede native'):
                enroll(self.profile_path, root/'protocol.json', root/'native', root/'enrollment', self.policy)

    def test_enrollment_cannot_move_to_another_attempt(self):
        with tempfile.TemporaryDirectory() as directory:
            root, path, result = self.prepare(directory)
            with self.assertRaisesRegex(ValueError, 'another native attempt'):
                admit(path, root/'other-native', self.profile_path, self.admission)

    def test_changed_native_seed_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            root, path, result = self.prepare(directory)
            changed = copy.deepcopy(self.admission)
            changed['settings']['seed'] += 1
            with self.assertRaisesRegex(ValueError, 'differs from its enrolled'):
                admit(path, root/'native', self.profile_path, changed)

    def test_changed_registry_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            root, path, result = self.prepare(directory)
            registry = Path(result['registry']['path'])
            registry.write_text(registry.read_text()+'\n')
            with self.assertRaisesRegex(ValueError, 'source changed'):
                admit(path, root/'native', self.profile_path, self.admission)

    def test_retrospective_run_cannot_be_promoted(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            native = root/'native'
            native.mkdir()
            (native/'operating-admission.json').write_text(json.dumps({'temporal_enrollment': None}))
            with self.assertRaisesRegex(ValueError, 'no prospective temporal enrollment'):
                export(native, root/'temporal')


if __name__ == '__main__':
    unittest.main()
