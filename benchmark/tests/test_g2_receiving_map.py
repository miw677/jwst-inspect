"""Reject mutations of real retained camera metadata without claiming a new capture."""
import copy
import csv
import json
from pathlib import Path
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src/temporal'))
from audit_group1 import checked, retained_path
from receiving import ReceivingMap


class ReceivingMapTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        config = json.loads((ROOT / 'configs/g2_h05_source.json').read_text())
        root = Path(config['publication_root'])
        with checked(root, config['publication_manifest']).open() as stream:
            manifest = {row['path']: row for row in csv.DictReader(stream)}
        cls.sequence = json.loads(checked(root, config['sequence']).read_text())
        cls.metadata = json.loads(retained_path(root, cls.sequence['frames'][0]['state'], manifest).read_text())

    def setUp(self):
        self.receiving = ReceivingMap()
        self.capture = copy.deepcopy(self.metadata)
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.directory = Path(temporary.name)

    def check(self, receiving=None):
        return (receiving or self.receiving).capture(self.capture, camera_path=self.sequence['camera_path'], session=self.sequence['session'])

    def changed_sensor(self, sensor):
        path = self.directory / 'sensor.json'
        path.write_text(json.dumps(sensor))
        return ReceivingMap(sensor=path)

    def test_real_declarations_do_not_grant_measurement_acceptance(self):
        result = self.check()
        self.assertTrue(result['declared_camera_mapping_verified'])
        for key in ('sensor_calibrated', 'pose_estimate_available', 'telemetry_measurements_available'):
            self.assertFalse(result[key])

    def test_camera_or_session_mismatch_is_rejected(self):
        for field in ('camera', 'session'):
            self.capture = copy.deepcopy(self.metadata)
            if field == 'camera':
                self.capture['camera']['path'] += '/unrequested'
            else:
                self.capture['identity']['session'] += '-other'
            with self.subTest(field=field), self.assertRaisesRegex(ValueError, 'camera or session'):
                self.check()

    def test_unmapped_and_ambiguous_mount_are_rejected(self):
        self.capture['camera']['mount']['name'] += '-unmapped'
        with self.assertRaisesRegex(ValueError, 'unique receiving identity'):
            self.check()
        self.capture = copy.deepcopy(self.metadata)
        sensor = copy.deepcopy(self.receiving.sensor)
        binding = next(row for row in sensor['camera_bindings'] if row['mount_name'] == self.capture['camera']['mount']['name'])
        sensor['camera_bindings'].append(copy.deepcopy(binding))
        with self.assertRaisesRegex(ValueError, 'unique receiving identity'):
            self.check(self.changed_sensor(sensor))

    def test_mount_declaration_and_resolution_changes_are_rejected(self):
        self.capture['camera']['mount']['unexpected_field'] = 'authored mutation'
        with self.assertRaisesRegex(ValueError, 'mounted-camera declaration'):
            self.check()
        self.capture = copy.deepcopy(self.metadata)
        self.capture['camera']['resolution'][0] += 1
        with self.assertRaisesRegex(ValueError, 'resolution differs'):
            self.check()

    def test_reference_optics_and_exposure_epoch_changes_are_rejected(self):
        self.capture['camera']['reference_instrument']['resolution_pixels'] = None
        with self.assertRaisesRegex(ValueError, 'reference optics'):
            self.check()
        self.capture = copy.deepcopy(self.metadata)
        self.capture['snapshot']['et'] += 1
        with self.assertRaisesRegex(ValueError, 'epochs differ'):
            self.check()

    def test_source_digest_and_copied_definitions_are_verified(self):
        sensor = copy.deepcopy(self.receiving.sensor)
        sensor['source_sha256'] = '0' * 64
        with self.assertRaisesRegex(ValueError, 'pinned Inspector source'):
            self.changed_sensor(sensor)
        sensor = copy.deepcopy(self.receiving.sensor)
        sensor['spec']['camera']['resolution_pixels'][0] += 1
        with self.assertRaisesRegex(ValueError, 'definitions differ'):
            self.changed_sensor(sensor)

    def test_mapping_output_cannot_mutate_receiving_identity(self):
        result = self.check()
        result['identity']['sensor_sha256'] = '0' * 64
        result['observation_axes'].clear()
        self.assertEqual(self.check()['identity'], self.receiving.identity)
        self.assertEqual(self.check()['observation_axes'], self.receiving.sensor['optical_frame_axes'])


if __name__ == '__main__':
    unittest.main()
