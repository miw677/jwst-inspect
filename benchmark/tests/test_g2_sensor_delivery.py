"""Exercise delivery rejection and restart against a supplied real native replay."""
import os
from pathlib import Path
import shutil
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src/temporal'))
from camera_events import reference
from camera_timing import CameraTimingPolicy
from handoff import load_json, install
from sensor_delivery import CameraDeliveryQueue


@unittest.skipUnless(os.environ.get('G2_DELIVERY_TEST_OUTPUT'), 'Requires the completed native delivery replay')
class DeliveryEvidenceTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.audit = Path(os.environ['G2_DELIVERY_TEST_OUTPUT'])
        self.profile = load_json(self.audit/'source_profile.json')
        self.role = next(iter(self.profile['profiles']))
        self.case = self.audit/self.role/'jitter_loss'
        self.identity = load_json(self.case/'queue/identity.json')
        self.policy = CameraTimingPolicy(self.profile['profiles'][self.role]['timing_policy'])
        self.events = sorted((load_json(path) for path in (self.case/'queue').glob('event_*.json')), key=lambda row: row['sequence'])

    def queue(self, *, mode='retained_callback_replay', schedules=None):
        return CameraDeliveryQueue(self.root/'queue', source_root=self.identity['source_root'],
            schedule_root=schedules or self.identity['schedule_root'], clock=self.identity['clock'],
            camera_id=self.identity['camera_id'], mode=mode, identity=self.identity['producer'])

    def apply(self, queue, events):
        for event in events:
            if event['operation'] == 'advance':
                queue.advance(event['payload']['callback'])
            else:
                queue.enqueue(event['payload']['receipt'], event['payload']['schedule'])

    def first_enqueue(self, queue):
        position = next(i for i, row in enumerate(self.events) if row['operation'] == 'enqueue')
        self.apply(queue, self.events[:position])
        return self.events[position]['payload']

    def test_no_clock_cannot_select(self):
        with self.queue() as queue, self.assertRaisesRegex(ValueError, 'clock callback'):
            queue.select(self.policy, require_alignment=False)

    def test_pending_restart_and_complete_replay_are_identical(self):
        split = len(self.events)//2
        with self.queue() as queue:
            self.apply(queue, self.events[:split])
            before = queue.report()
        with self.queue() as queue:
            self.assertEqual(queue.report(), before)
            self.apply(queue, self.events[split:])
            expected = queue.report()
        with self.queue() as queue:
            self.assertEqual(queue.report(), expected)
            queue.restart_replay()
            self.apply(queue, self.events)
            self.assertEqual(queue.report(), expected)
            selection = queue.select(self.policy, require_alignment=False)
            self.assertNotIn('frame', selection)
            self.assertNotIn('truth', selection)
            self.assertFalse(selection['sensor_latency_calibrated'])

    def test_future_readiness_cannot_enqueue(self):
        with self.queue() as queue:
            event = next(row for row in self.events if row['operation'] == 'enqueue')
            queue.advance(self.events[0]['payload']['callback'])
            with self.assertRaisesRegex(ValueError, 'readiness callback'):
                queue.enqueue(event['payload']['receipt'], event['payload']['schedule'])

    def test_duplicate_acquisition_and_clock_regression_are_rejected(self):
        with self.queue() as queue:
            payload = self.first_enqueue(queue)
            queue.enqueue(payload['receipt'], payload['schedule'])
            with self.assertRaisesRegex(ValueError, 'twice'):
                queue.enqueue(payload['receipt'], payload['schedule'])
            with self.assertRaisesRegex(ValueError, 'regressed'):
                queue.advance(self.events[0]['payload']['callback'])

    def test_different_camera_policy_and_unresolved_alignment_are_rejected(self):
        with self.queue() as queue:
            self.first_enqueue(queue)
            changed = self.policy.document
            changed['camera_id'] += '/different'
            with self.assertRaisesRegex(ValueError, 'own camera'):
                queue.select(CameraTimingPolicy(changed), require_alignment=False)
            with self.assertRaisesRegex(ValueError, 'unresolved'):
                queue.select(self.policy)

    def test_changed_source_hash_is_rejected(self):
        with self.queue() as queue:
            payload = self.first_enqueue(queue)
            changed = {**payload['receipt'], 'sha256': '0'*64}
            with self.assertRaisesRegex(ValueError, 'Checksum mismatch'):
                queue.enqueue(changed, payload['schedule'])

    def test_changed_image_schedule_is_rejected(self):
        schedules = self.root/'schedules'
        schedules.mkdir()
        for path in self.case.glob('*.json'):
            shutil.copy2(path, schedules/path.name)
        with self.queue(schedules=schedules) as queue:
            payload = self.first_enqueue(queue)
            path = schedules/payload['schedule']['path']
            schedule = load_json(path)
            schedule['image_id'] += '/changed'
            changed = schedules/'changed.json'
            install(changed, schedule)
            with self.assertRaisesRegex(ValueError, 'acquired image'):
                queue.enqueue(payload['receipt'], reference(changed, schedules))

    def test_native_queue_cannot_rewind(self):
        with self.queue(mode='native_callback') as queue, self.assertRaisesRegex(ValueError, 'cannot rewind'):
            queue.restart_replay()

    def test_schedule_cannot_override_the_sourced_delay(self):
        schedules = self.root/'schedules'
        schedules.mkdir()
        for path in self.case.glob('*.json'):
            shutil.copy2(path, schedules/path.name)
        with self.queue(schedules=schedules) as queue:
            payload = self.first_enqueue(queue)
            schedule = load_json(schedules/payload['schedule']['path'])
            schedule['scheduled_arrival_ns'] += 1
            changed = schedules/'changed.json'
            install(changed, schedule)
            with self.assertRaisesRegex(ValueError, 'sourced timing model'):
                queue.enqueue(payload['receipt'], reference(changed, schedules))


if __name__ == '__main__':
    unittest.main()
