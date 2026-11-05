"""Check native profiles on real records and timing masks on declared interface cases."""
import copy
import json
import os
from pathlib import Path
import shutil
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src/temporal'))
from camera_events import CameraRecorder, read_camera_receipt, reference
from camera_timing import CameraTimingPolicy
from group3_frame_timing import collect
from group3_sensor_profile import build_profile
from handoff import digest, load_json
from test_g2_18_temporal import case, loader


@unittest.skipUnless(os.environ.get('G2_NATIVE_CAMERA_TEST_INPUT'), 'Requires a retained native run')
class NativeSensorProfileTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.root = Path(os.environ['G2_NATIVE_CAMERA_TEST_INPUT'])
        source = Path(os.environ.get('G2_GROUP3_SOURCE_ROOT', str(ROOT / '.native-runtime/group3-6655fb1')))
        cls.rows, cls.provenance = collect(cls.root, source)
        cls.profile = build_profile(cls.root, cls.rows, cls.provenance)

    def test_profile_covers_all_records_and_labels_unknowns(self):
        self.assertEqual(sum(item['captures'] for item in self.profile['profiles'].values()), len(self.rows))
        for item in self.profile['profiles'].values():
            self.assertIsNone(item['sensor_latency_ns'])
            self.assertIsNone(item['timing_policy']['alignment_budget_ns'])
            self.assertFalse(any(item['channels'][name]['model_input'] for name in ('inspector', 'environment', 'target')))
        self.assertFalse(self.profile['sensor_calibrated'])

    def test_changed_mount_is_refused(self):
        rows = copy.deepcopy(self.rows)
        rows[-1]['frame']['camera_in_body_transform'][-1][0] += 1
        with self.assertRaisesRegex(ValueError, 'changes within an arm'):
            build_profile(self.root, rows, self.provenance)

    def test_changed_budget_evidence_is_refused(self):
        document = copy.deepcopy(next(iter(self.profile['profiles'].values()))['timing_policy'])
        document['max_age_ns']['value'] += 1
        with self.assertRaisesRegex(ValueError, 'differs from its evidence'):
            CameraTimingPolicy(document)

    def test_strict_alignment_and_camera_reset_binding(self):
        item = next(iter(self.profile['profiles'].values()))
        policy = CameraTimingPolicy(item['timing_policy'])
        args = {'clock': item['clock'], 'camera_id': item['camera']['source_camera_prim']}
        with self.assertRaisesRegex(ValueError, 'alignment budget is unresolved'):
            policy.select(None, 0, **args)
        with self.assertRaisesRegex(ValueError, 'different camera or clock'):
            policy.select(None, 0, **{**args, 'camera_id': item['camera']['source_camera_prim']+'/changed'}, require_alignment=False)
        clock = {**item['clock'], 'reset_id': item['clock']['reset_id']+'/changed'}
        with self.assertRaisesRegex(ValueError, 'different camera or clock'):
            policy.select(None, 0, **{**args, 'clock': clock}, require_alignment=False)

    def test_recorder_selects_real_replayed_callbacks(self):
        row = self.rows[0]
        source = self.root / row['role']
        item = self.profile['profiles'][row['role']]
        policy = CameraTimingPolicy(item['timing_policy'])
        receipt = read_camera_receipt(reference(source / row['receipt_path'], source), root=source, clock=item['clock'])
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            for directory in ('clock', 'camera', 'group3_captures'):
                shutil.copytree(source / directory, root / directory)
            with CameraRecorder(root / 'replayed', root=root, clock=item['clock'], identity={'scope': 'Real retained callback replay; no new simulator events'}) as recorder:
                for ref in receipt['events']:
                    event = load_json(root / ref['path'])
                    recorder.record(event['phase'], event['image_id'], event['mission_ns'], event['evidence'], asset=event['asset'], valid=event['valid'])
                args = {'policy': policy, 'camera_id': item['camera']['source_camera_prim']}
                with self.assertRaisesRegex(ValueError, 'alignment budget is unresolved'):
                    recorder.at_decision(row['image_id'], row['ready_ns'], **args)
                selected = recorder.at_decision(row['image_id'], row['ready_ns'], require_alignment=False, **args)
                self.assertTrue(selected['valid'])
                changed = policy.document
                changed['camera_id'] += '/changed'
                with self.assertRaisesRegex(ValueError, 'recorded native camera'):
                    recorder.at_decision(row['image_id'], row['ready_ns'], policy=CameraTimingPolicy(changed), camera_id=changed['camera_id'], require_alignment=False)
                stale = row['acquisition_ns'] + policy.document['max_age_ns']['value'] + 1
                self.assertIsNone(recorder.at_decision(row['image_id'], stale, require_alignment=False, **args)['asset'])


class CameraLoaderPolicyTests(unittest.TestCase):
    def test_declared_alignment_masks_rgb_without_leaking_policy(self):
        episode, channels, splits = case()
        packet = episode['packets'][0]
        clock = packet['temporal']['clock']
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / 'declared-interface-policy.json'
            value = {'scope': 'Authored boundary contract; no sensor calibration', 'max_age_ns': episode['provenance']['timing_budget']['max_age_ns'], 'alignment_budget_ns': 0}
            path.write_text(json.dumps(value))
            setting = lambda key: {'value': value[key], 'source': 'protocol', 'evidence': {'path': str(path), 'sha256': digest(path)}, 'pointer': '/'+key, 'units': 'ns', 'reason': value['scope']}
            document = {'schema': 'g2_camera_timing_policy_v1', 'clock': clock, 'camera_id': packet['camera_observation']['camera_id'],
                        'max_age_ns': setting('max_age_ns'), 'alignment_budget_ns': setting('alignment_budget_ns'), 'qualification': 'declared_benchmark_policy'}
            mapping = {episode['lineage']['episode_id']: document}
            dataset = loader(episode, channels, splits, camera_timing_policies=mapping)
            self.assertTrue(loader(episode, channels, splits)[0]['observations'][-1]['rgb_valid'])
            selected = dataset[0]['observations'][-1]
            self.assertFalse(selected['rgb_valid'])
            self.assertIsNone(selected['rgb_asset_ref'])
            self.assertNotIn('timing_policy', json.dumps(dataset[0]))
            with self.assertRaisesRegex(ValueError, 'cover every episode'):
                loader(episode, channels, splits, camera_timing_policies={})


if __name__ == '__main__':
    unittest.main()
