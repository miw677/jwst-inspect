"""Exercise authored callback contracts without claiming a sensor or simulator run."""
import copy
import json
from pathlib import Path
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src/temporal'))
from camera_events import CameraRecorder, read_camera_receipt, reference
from handoff import install


class CameraEventsTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.clock = {'domain': 'simulation', 'epoch': 'episode_start', 'reset_id': 'authored-check'}
        path = self.root / 'authored_case.json'
        install(path, {'scope': 'Authored callback validation; not runtime evidence'})
        self.evidence = reference(path, self.root)

    def recorder(self):
        return CameraRecorder(self.root / 'journal', root=self.root, clock=self.clock,
                              identity={'scope': 'authored interface check'})

    def phases(self, recorder):
        recorder.record('acquisition', 'capture', 1, self.evidence, valid=False)
        recorder.record('arrival', 'capture', 2, self.evidence)
        recorder.record('ready', 'capture', 3, self.evidence)

    def test_incomplete_capture_stays_unavailable(self):
        with self.recorder() as recorder:
            recorder.record('acquisition', 'capture', 1, self.evidence, valid=False)
            with self.assertRaisesRegex(ValueError, 'arrival'):
                recorder.delivered('capture')
            with self.assertRaisesRegex(ValueError, 'arrival or readiness'):
                recorder.completed('capture')
            recorder.record('arrival', 'capture', 2, self.evidence)
            self.assertFalse(recorder.delivered('capture')['valid'])
            with self.assertRaisesRegex(ValueError, 'readiness'):
                recorder.completed('capture')

    def test_resume_preserves_events_and_compiler_envelope(self):
        with self.recorder() as recorder:
            self.phases(recorder)
            first = recorder.completed('capture')
            event = recorder.camera_event('capture', 0)
            self.assertEqual(event['recorded_ns'], 3)
            self.assertIsNone(event['payload']['asset'])
        with self.recorder() as recorder:
            self.phases(recorder)
            self.assertEqual(recorder.completed('capture'), first)
            self.assertEqual(len(recorder.events), 3)
            changed = copy.deepcopy(self.clock)
            changed['reset_id'] = 'another-reset'
            with self.assertRaisesRegex(ValueError, 'clock'):
                read_camera_receipt(first, root=self.root, clock=changed)

    def test_reordered_callbacks_and_changed_replays_fail(self):
        with self.recorder() as recorder:
            with self.assertRaisesRegex(ValueError, 'prior phase'):
                recorder.record('arrival', 'capture', 1, self.evidence)
            self.phases(recorder)
            with self.assertRaisesRegex(ValueError, 'changed'):
                recorder.record('arrival', 'capture', 4, self.evidence)
            with self.assertRaisesRegex(ValueError, 'regressed'):
                recorder.record('acquisition', 'next', 2, self.evidence, valid=False)
            with self.assertRaisesRegex(ValueError, 'nonnegative integer'):
                recorder.record('acquisition', 'next', True, self.evidence, valid=False)

    def test_tampered_receipt_cannot_change_recorded_timing(self):
        with self.recorder() as recorder:
            self.phases(recorder)
            ref = recorder.completed('capture')
            value = json.loads((self.root / ref['path']).read_text())
            value['arrival_ns'] = 1
            path = self.root / 'changed.json'
            install(path, value)
            with self.assertRaisesRegex(ValueError, 'disagrees'):
                read_camera_receipt(reference(path, self.root), root=self.root, clock=self.clock)

    def test_missing_runtime_evidence_and_escape_fail(self):
        with self.recorder() as recorder:
            with self.assertRaises(FileNotFoundError):
                recorder.record('acquisition', 'capture', 1, {'path': 'absent', 'sha256': '0' * 64}, valid=False)
            with self.assertRaisesRegex(ValueError, 'escapes'):
                recorder.record('acquisition', 'capture', 1, {'path': '../outside', 'sha256': '0' * 64}, valid=False)


if __name__ == '__main__':
    unittest.main()
