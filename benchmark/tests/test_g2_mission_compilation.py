"""Verify the real journal-to-compiler path using explicitly authored contract events."""
import copy
from pathlib import Path
import subprocess
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src/temporal'))
from camera_events import reference
from dataset import TemporalDataset
from handoff import canonical, compile_events, install, load_json, mission_events_from_receipt
from mission_events import MissionRecorder
from telemetry_events import TelemetryRecorder
from test_g2_18_temporal import telemetry_case
import test_g2_compiler_actions as compiler_cases


class MissionCompilationTests(unittest.TestCase):
    def setUp(self):
        self.case = compiler_cases.CompilerActionTests()
        self.case.setUp()
        self.addCleanup(self.case.doCleanups)
        self.root = self.case.root
        _, self.channels, _ = telemetry_case()
        self.channels['channels']['sensor']['source'] = self.case.evidence
        self.case.channels = self.channels
        (self.root / 'channels.json').write_bytes(canonical(self.channels) + b'\n')
        self.case.contract['sources']['channels'] = reference(self.root / 'channels.json', self.root)
        self.clock = self.case.contract['clock']

    def record(self, terminal='arrival'):
        with MissionRecorder(self.root / 'mission', root=self.root, clock=self.clock, identity={},
                             channels=self.channels, target_enabled=False) as mission, TelemetryRecorder(
                self.root / 'telemetry', root=self.root, clock=self.clock, identity={},
                channels=self.channels, target_enabled=False) as telemetry:
            telemetry.record('acquisition', 'sensor', 'sample', 1, self.case.evidence, values=[1.0], valid=True)
            mission.record('decision', 2, {'decision_ns': 2}, self.case.evidence)
            telemetry.record(terminal, 'sensor', 'sample', 3, self.case.evidence)
            mission.telemetry(telemetry, 'sensor', 'sample')
            mission.record('decision', 3, {'decision_ns': 3}, self.case.evidence)
            mission.record('truth', 3, {'restricted_marker': 'never a model feature'}, self.case.evidence)
            self.receipt_path = self.root / mission.finish()['path']
        return self.read()

    def read(self):
        return mission_events_from_receipt(self.receipt_path, root=self.root,
                                           contract=self.case.contract, channels=self.channels)

    def test_complete_journal_compiles_to_past_only_measurements(self):
        events = self.record()
        episode, restricted = self.case.compile(events)
        self.assertEqual(restricted['truth'][0]['payload'], {'restricted_marker': 'never a model feature'})
        self.assertNotIn('restricted_marker', canonical(episode).decode())
        splits = {'version': 'g2_18_split_assignments_v1', 'source': self.case.contract['sources']['registry'],
                  'families': {row['family_id']: row['role'] for row in self.case.registry['families']}}
        dataset = TemporalDataset([episode], sensor_reference=self.case.sensor, channels=self.channels, splits=splits, window_steps=1)
        self.assertIsNone(dataset[0]['observations'][-1]['telemetry']['sensor']['values'])
        self.assertEqual(dataset[1]['observations'][-1]['telemetry']['sensor']['values'], [1.0])

    def test_drop_compiles_as_null_values_and_missing_arrival(self):
        episode, _ = self.case.compile(self.record('drop'))
        sample = episode['telemetry']['samples'][0]
        self.assertFalse(sample['valid'])
        self.assertIsNone(sample['arrival_ns'])
        self.assertIsNone(sample['values'])

    def test_compiler_cli_accepts_receipt_and_resumes_identically(self):
        self.record()
        install(self.root / 'contract.json', self.case.contract)
        output = self.root / 'compiled'
        command = [sys.executable, '-B', str(ROOT / 'src/temporal/handoff.py'), '--mission-receipt', str(self.receipt_path),
                   '--contract', str(self.root / 'contract.json'), '--sensor', str(self.root / 'sensor.json'),
                   '--channels', str(self.root / 'channels.json'), '--registry', str(self.root / 'registry.json'),
                   '--input-root', str(self.root), '--output', str(output)]
        subprocess.run(command, check=True, capture_output=True, text=True)
        first = (output / 'episode.json').read_bytes()
        subprocess.run(command, check=True, capture_output=True, text=True)
        self.assertEqual(first, (output / 'episode.json').read_bytes())
        self.assertFalse(load_json(output / 'receipt.json')['pilot_accepted'])

    def test_changed_clock_registry_event_or_stream_is_rejected(self):
        self.record()
        changed = copy.deepcopy(self.case.contract)
        changed['clock']['reset_id'] = 'other'
        with self.assertRaisesRegex(ValueError, 'contract clock'):
            mission_events_from_receipt(self.receipt_path, root=self.root, contract=changed, channels=self.channels)
        (self.root / 'mission/identity.json').write_text('{}')
        with self.assertRaisesRegex(ValueError, 'Checksum mismatch'):
            self.read()

    def test_extra_event_or_modified_receipt_cannot_omit_history(self):
        self.record()
        extra = self.root / 'mission/event_4.json'
        install(extra, {'scope': 'An unlisted journal entry must not be silently omitted'})
        with self.assertRaisesRegex(ValueError, 'omits or invents'):
            self.read()
        extra.unlink()
        receipt = load_json(self.receipt_path)
        receipt['counts']['decision'] += 1
        self.receipt_path.write_bytes(canonical(receipt) + b'\n')
        with self.assertRaisesRegex(ValueError, 'census'):
            self.read()


if __name__ == '__main__':
    unittest.main()
