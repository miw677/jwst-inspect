"""Check metadata journal contracts without claiming native runtime execution."""
import copy
import json
from pathlib import Path
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src/temporal'))
from camera_events import CameraRecorder, reference
from handoff import install
from mission_events import MissionRecorder


class MissionEventsTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.clock = {'domain': 'simulation', 'epoch': 'episode_start', 'reset_id': 'authored-contract'}
        install(self.root / 'source.json', {'scope': 'Authored schema case, not simulator evidence'})
        self.evidence = reference(self.root / 'source.json', self.root)
        self.intent = {'action_id': 'authored-action', 'status': 'intent',
                       'request': {'kind': 'authored-contract'}, 'native_command': {'scope': 'authored-contract'}}

    def recorder(self):
        return MissionRecorder(self.root / 'mission', root=self.root, clock=self.clock,
                               identity={'scope': 'authored metadata check'},
                               channels={'version': 'g2_18_channel_registry_v1', 'channels': {}}, target_enabled=False)

    def test_exact_replay_and_sealed_stream(self):
        with self.recorder() as recorder:
            recorder.record('truth', 0, {'restricted': True}, self.evidence)
            receipt = recorder.finish()
        stream = (self.root / 'mission/events.jsonl').read_bytes()
        with self.recorder() as recorder:
            recorder.record('truth', 0, {'restricted': True}, self.evidence, sequence=0)
            self.assertEqual(receipt, recorder.finish())
            self.assertEqual(stream, (self.root / 'mission/events.jsonl').read_bytes())
            with self.assertRaisesRegex(ValueError, 'changed'):
                recorder.record('truth', 0, {'restricted': False}, self.evidence, sequence=0)
            with self.assertRaisesRegex(ValueError, 'immutable'):
                recorder.record('truth', 1, {}, self.evidence)

    def test_action_outcome_must_resolve_original_intent(self):
        with self.recorder() as recorder:
            outcome = {**self.intent, 'status': 'accepted'}
            with self.assertRaisesRegex(ValueError, 'unresolved intent'):
                recorder.record('action', 0, outcome, self.evidence)
            recorder.record('action', 0, self.intent, self.evidence)
            with self.assertRaisesRegex(ValueError, 'unresolved outcomes'):
                recorder.finish()
            changed = copy.deepcopy(outcome)
            changed['native_command']['extra'] = True
            with self.assertRaisesRegex(ValueError, 'changed'):
                recorder.record('action', 1, changed, self.evidence)
            recorder.record('action', 1, outcome, self.evidence)
            receipt = json.loads((self.root / recorder.finish()['path']).read_text())
            self.assertEqual(receipt['counts'], {'action': 2})

    def test_unknown_action_cannot_be_sealed(self):
        with self.recorder() as recorder:
            recorder.record('action', 0, self.intent, self.evidence)
            recorder.record('action', 1, {**self.intent, 'status': 'unknown'}, self.evidence)
            with self.assertRaisesRegex(ValueError, 'unresolved outcomes'):
                recorder.finish()

    def test_camera_completion_and_undeclared_telemetry(self):
        with self.recorder() as recorder, CameraRecorder(self.root / 'camera', root=self.root,
                clock=self.clock, identity={'scope': 'authored metadata check'}) as camera:
            camera.record('acquisition', 'capture', 0, self.evidence, valid=False)
            with self.assertRaisesRegex(ValueError, 'arrival or readiness'):
                recorder.camera(camera, 'capture')
            camera.record('arrival', 'capture', 1, self.evidence)
            camera.record('ready', 'capture', 2, self.evidence)
            recorder.camera(camera, 'capture')
            with self.assertRaisesRegex(ValueError, 'duplicated'):
                recorder.camera(camera, 'capture')
            with self.assertRaisesRegex(ValueError, 'undeclared'):
                recorder.record('telemetry', 2, {'sample_id': 'absent', 'channel': 'undeclared',
                    'acquisition_ns': 0, 'arrival_ns': None, 'valid': False, 'values': None}, self.evidence)
            self.assertEqual(recorder.events[0]['payload']['ready_ns'], 2)


if __name__ == '__main__':
    unittest.main()
