"""Exercise authored telemetry event contracts without claiming real sensor execution."""
import copy
import json
from pathlib import Path
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src/temporal'))
from camera_events import reference
from handoff import install, load_json
from mission_events import MissionRecorder
from telemetry_events import TelemetryRecorder, read_telemetry_receipt
from test_g2_18_temporal import telemetry_case


class TelemetryEventsTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        install(self.root / 'source.json', {'scope': 'Authored callback contract; not sensor readings'})
        self.evidence = reference(self.root / 'source.json', self.root)
        self.clock = {'domain': 'simulation', 'epoch': 'episode_start', 'reset_id': 'authored-telemetry'}
        _, self.channels, _ = telemetry_case()
        self.channels['channels']['sensor']['source'] = self.evidence

    def recorder(self):
        return TelemetryRecorder(self.root / 'telemetry', root=self.root, clock=self.clock,
            identity={'scope': 'Authored callback contract'}, channels=self.channels, target_enabled=False)

    def read(self, ref):
        return read_telemetry_receipt(ref, root=self.root, clock=self.clock, channels=self.channels, target_enabled=False)

    def acquire(self, recorder, sample='first', epoch=1, valid=True):
        return recorder.record('acquisition', 'sensor', sample, epoch, self.evidence, values=[1.0] if valid else None, valid=valid)

    def test_pending_sample_cannot_invent_arrival(self):
        with self.recorder() as recorder:
            self.acquire(recorder)
            with self.assertRaisesRegex(ValueError, 'no delivered or dropped'):
                recorder.completed('sensor', 'first')
            with self.assertRaises(ValueError):
                recorder.record('arrival', 'sensor', 'unacquired', 2, self.evidence)
            self.assertFalse(list((self.root / 'telemetry').glob('sample_*.json')))

    def test_delivery_replays_exactly_and_preserves_values(self):
        with self.recorder() as recorder:
            self.acquire(recorder)
            recorder.record('arrival', 'sensor', 'first', 3, self.evidence)
            ref = recorder.completed('sensor', 'first')
            receipt = self.read(ref)
            self.assertEqual(receipt['sample'], {'channel': 'sensor', 'sample_id': 'first', 'acquisition_ns': 1,
                                              'arrival_ns': 3, 'values': [1.0], 'valid': True})
            self.assertFalse(receipt['sensor_calibrated'])
        with self.recorder() as recorder:
            recorder.record('arrival', 'sensor', 'first', 3, self.evidence, sequence=1)
            self.assertEqual(recorder.completed('sensor', 'first'), ref)
            with self.assertRaisesRegex(ValueError, 'changed'):
                recorder.record('arrival', 'sensor', 'first', 4, self.evidence, sequence=1)

    def test_drop_masks_values_and_keeps_arrival_absent(self):
        with self.recorder() as recorder:
            self.acquire(recorder)
            recorder.record('drop', 'sensor', 'first', 4, self.evidence)
            receipt = self.read(recorder.completed('sensor', 'first'))
            self.assertEqual(receipt['recorded_ns'], 4)
            self.assertFalse(receipt['sample']['valid'])
            self.assertIsNone(receipt['sample']['arrival_ns'])
            self.assertIsNone(receipt['sample']['values'])
            with self.assertRaises(ValueError):
                recorder.record('arrival', 'sensor', 'first', 5, self.evidence)

    def test_invalid_measurement_can_be_delivered_without_valid_values(self):
        with self.recorder() as recorder:
            self.acquire(recorder, valid=False)
            recorder.record('arrival', 'sensor', 'first', 2, self.evidence)
            sample = self.read(recorder.completed('sensor', 'first'))['sample']
            self.assertEqual(sample['arrival_ns'], 2)
            self.assertFalse(sample['valid'])
            self.assertIsNone(sample['values'])

    def test_late_old_delivery_and_mission_receipts_keep_source_timestamps(self):
        with self.recorder() as recorder, MissionRecorder(self.root / 'mission', root=self.root, clock=self.clock,
                identity={'scope': 'Authored callback contract'}, channels=self.channels, target_enabled=False) as mission:
            self.acquire(recorder)
            self.acquire(recorder, 'second', 2)
            recorder.record('arrival', 'sensor', 'second', 3, self.evidence)
            mission.telemetry(recorder, 'sensor', 'second')
            recorder.record('arrival', 'sensor', 'first', 4, self.evidence)
            mission.telemetry(recorder, 'sensor', 'first')
            self.assertEqual([event['payload']['acquisition_ns'] for event in mission.events], [2, 1])
            self.assertEqual(load_json(self.root / mission.finish()['path'])['counts'], {'telemetry': 2})

    def test_values_registry_clock_and_evidence_cannot_change(self):
        with self.recorder() as recorder:
            for values in ([float('nan')], [True], [1, 2]):
                with self.subTest(values=values), self.assertRaises(ValueError):
                    recorder.record('acquisition', 'sensor', 'first', 1, self.evidence, values=values, valid=True)
            self.acquire(recorder)
            with self.assertRaises(ValueError):
                recorder.record('arrival', 'sensor', 'first', 2, self.evidence, values=[2], valid=True)
            recorder.record('arrival', 'sensor', 'first', 2, self.evidence)
            ref = recorder.completed('sensor', 'first')
            with self.assertRaisesRegex(ValueError, 'clock'):
                read_telemetry_receipt(ref, root=self.root, clock={**self.clock, 'reset_id': 'other'}, channels=self.channels, target_enabled=False)
            changed = copy.deepcopy(self.channels)
            changed['channels']['sensor']['max_age_ns'] += 1
            with self.assertRaisesRegex(ValueError, 'identity differ'):
                read_telemetry_receipt(ref, root=self.root, clock=self.clock, channels=changed, target_enabled=False)
            receipt = self.read(ref)
            receipt['sample']['arrival_ns'] += 1
            install(self.root / 'changed.json', receipt)
            with self.assertRaisesRegex(ValueError, 'disagrees'):
                self.read(reference(self.root / 'changed.json', self.root))
            (self.root / 'source.json').write_text('{}')
            with self.assertRaisesRegex(ValueError, 'Checksum mismatch'):
                self.read(ref)

    def test_target_switch_and_acquisition_reuse_are_enforced(self):
        with self.recorder() as recorder:
            self.acquire(recorder)
            with self.assertRaisesRegex(ValueError, 'reused'):
                self.acquire(recorder)
            with self.assertRaisesRegex(ValueError, 'strictly increase'):
                self.acquire(recorder, 'same-epoch', 1)
        self.channels['channels']['sensor']['scope'] = 'target'
        with TelemetryRecorder(self.root / 'target', root=self.root, clock=self.clock, identity={},
                               channels=self.channels, target_enabled=False) as recorder:
            with self.assertRaisesRegex(ValueError, 'disabled'):
                self.acquire(recorder)


if __name__ == '__main__':
    unittest.main()
