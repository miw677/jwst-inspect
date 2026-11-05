"""Check authored interface cases without substituting them for physical evidence."""
import copy
import json
from pathlib import Path
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src/temporal'))
from handoff import EventJournal, packet_at, validate_contract
from validate_g2_16_contract import validate_sequence


class HandoffTests(unittest.TestCase):
    def setUp(self):
        self.sensor = json.loads((ROOT / 'interface/inspector_sensor_reference_v1.json').read_text())
        self.binding = self.sensor['camera_bindings'][0]
        self.contract = {'clock': {'domain': 'simulation', 'epoch': 'episode_start', 'reset_id': 'authored-case'},
                         'lineage': {'episode_id': 'authored-case', 'scenario_family_id': 'authored-case'},
                         'camera_id': self.binding['camera_id'],
                         'provenance': {'timing_budget': {'max_age_ns': 50_000_000}}}
        self.capture = {'image_id': 'authored-camera-case', 'asset': {'path': 'authored-contract-reference'},
                        'acquisition_ns': 1_000_000_000, 'arrival_ns': 1_010_000_000,
                        'ready_ns': 1_020_000_000, 'valid': True}

    def test_reuse_preserves_capture_and_ready_events(self):
        first = packet_at(self.contract, self.sensor, self.binding, self.capture, 1_020_000_000, 0)
        second = packet_at(self.contract, self.sensor, self.binding, self.capture, 1_040_000_000, 1)
        validate_sequence([first, second], sensor_reference=self.sensor)
        self.assertEqual(first['camera_observation'], second['camera_observation'])
        self.assertEqual(first['temporal']['channels'], second['temporal']['channels'])
        self.assertFalse(first['pose_estimate']['valid'])
        self.assertIsNone(first['temporal']['fault_event_ids'])

    def test_expired_image_is_masked(self):
        packet = packet_at(self.contract, self.sensor, self.binding, self.capture, 1_060_000_000, 0)
        self.assertEqual(packet['temporal']['channels']['camera_rgb']['availability'], 'stale')
        self.assertIsNone(packet['camera_observation']['image_asset_ref'])
        self.assertIsNone(packet['camera_observation']['capture_time'])

    def test_unavailable_and_invalid_remain_distinct(self):
        absent = packet_at(self.contract, self.sensor, self.binding, None, 1_030_000_000, 0)
        self.capture.update(valid=False, asset=None)
        invalid = packet_at(self.contract, self.sensor, self.binding, self.capture, 1_030_000_000, 0)
        self.assertEqual(absent['temporal']['channels']['camera_rgb']['availability'], 'missing')
        self.assertEqual(invalid['temporal']['channels']['camera_rgb']['availability'], 'invalid')

    def test_future_completion_rejected(self):
        with self.assertRaisesRegex(ValueError, 'Causality'):
            packet_at(self.contract, self.sensor, self.binding, self.capture, 1_010_000_000, 0)

    def test_journal_resume_preserves_bytes_and_rejects_rewrites(self):
        event = {'sequence': 0, 'payload': {'authored_contract_case': True}}
        with tempfile.TemporaryDirectory() as directory:
            with EventJournal(directory, {'case': 'resume'}) as journal:
                journal.append(event)
                first = (Path(directory) / 'event_0.json').read_bytes()
                journal.append(copy.deepcopy(event))
                self.assertEqual(first, (Path(directory) / 'event_0.json').read_bytes())
                with self.assertRaisesRegex(ValueError, 'mismatch'):
                    journal.append({'sequence': 0, 'payload': {}})
                with self.assertRaisesRegex(ValueError, 'skip'):
                    journal.append({'sequence': 2, 'payload': {}})
                with self.assertRaises(BlockingIOError):
                    EventJournal(directory, {'case': 'resume'})
            with EventJournal(directory, {'case': 'resume'}) as journal:
                self.assertEqual(list(journal.events()), [event])
            with self.assertRaisesRegex(ValueError, 'mismatch'):
                EventJournal(directory, {'case': 'different-producer'})


if __name__ == '__main__':
    unittest.main()
