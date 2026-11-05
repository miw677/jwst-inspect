"""Exercise temporal contract logic with explicitly authored interface cases."""
import copy
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest
import sys

ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location('temporal_dataset', ROOT / 'src/temporal/dataset.py')
MOD = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(MOD)
sys.path.insert(0, str(ROOT / 'src/generation'))
from split_registry import build_registry


def case():
    packet = MOD.load_json(ROOT / 'interface/fixtures/g2_16_example_mission_packet.json')
    second = copy.deepcopy(packet)
    second['temporal']['step_index'] += 1
    second['temporal']['decision_time']['nanosec'] += 10_000_000
    reference = {'path': 'authored-interface-case.json', 'sha256': '0' * 64}
    episode = {'version': 'g2_18_episode_v1', 'provenance': {
        'dynamics': {'source_kind': 'synthetic_proxy', 'source': reference, 'fidelity': 'Authored interface case; no physical trajectory'},
        'scene': reference, 'target_frame': {'name': 'jwst_body', 'binding': reference},
        'sensor_reference': reference, 'timing_budget': {'status': 'provisional', 'max_age_ns': 50_000_000, 'evidence': reference},
        'limitations': ['Authored contract test, not a sensor pilot']},
        'lineage': {'episode_id': packet['temporal']['episode_id'], 'scenario_family_id': packet['temporal']['scenario_family_id'],
                    'split': 'development', 'parent_ids': ['authored-parent'], 'renderer': 'rt', 'renderer_pair_id': 'authored-pair'},
        'packets': [packet, second], 'assets': {packet['camera_observation']['image_asset_ref']: '1' * 64},
        'telemetry': {'target_enabled': False, 'samples': []}, 'labels': {'event_status': 'not_emitted', 'events': []}}
    channels = {'version': 'g2_18_channel_registry_v1', 'channels': {}}
    splits = {'version': 'g2_18_split_assignments_v1', 'source': reference, 'families': {episode['lineage']['scenario_family_id']: 'development'}}
    return episode, channels, splits


def loader(episode, channels, splits, **kwargs):
    return MOD.TemporalDataset([episode], sensor_reference=MOD.load_json(ROOT / 'interface/inspector_sensor_reference_v1.json'), channels=channels, splits=splits, **kwargs)


def telemetry_case():
    episode, channels, splits = case()
    channels['channels']['sensor'] = {'scope': 'inspector', 'source_kind': 'synthetic_proxy', 'source': episode['provenance']['scene'],
        'units': 'metre', 'frame': 'jwst_body', 'width': 1, 'sample_period_ns': 10_000_000,
        'max_age_ns': 50_000_000, 'alignment_budget_ns': 50_000_000, 'model_input': True,
        'imperfections': {key: {'status': 'not_modeled', 'evidence': 'Authored interface case'} for key in ('latency', 'dropped_packets', 'bias', 'drift')}}
    episode['telemetry']['samples'] = [{'sample_id': 'a', 'channel': 'sensor', 'acquisition_ns': 1_000_000_000,
                                      'arrival_ns': 1_035_000_000, 'valid': True, 'values': [3.0]}]
    return episode, channels, splits


class TemporalTests(unittest.TestCase):
    def registry_case(self):
        settings = MOD.load_json(ROOT / 'configs/split_registry.json')
        registry = build_registry(settings['catalogue'], settings['policy'])
        family = next(row for row in registry['families'] if row['role'] == 'train')
        episode, channels, _ = case()
        episode['lineage']['scenario_family_id'] = family['family_id']
        episode['lineage']['split'] = family['role']
        episode['lineage']['parent_ids'] = [value for value in family['lineage'].values() if value is not None]
        episode['provenance']['scene']['sha256'] = family['asset_sha256']
        for packet in episode['packets']:
            packet['temporal']['scenario_family_id'] = family['family_id']
        return registry, episode, channels

    def test_registry_adapter_preserves_roles_and_identity(self):
        registry, episode, _ = self.registry_case()
        before = copy.deepcopy(registry)
        assignments = MOD.registry_assignments(registry, {'path': 'registry.json', 'sha256': '0' * 64})
        self.assertEqual(assignments['families'], {row['family_id']: row['role'] for row in registry['families']})
        MOD.validate_registry_episodes([episode], registry)
        self.assertEqual(registry, before)

    def test_registry_refuses_non_development_roles(self):
        registry, episode, _ = self.registry_case()
        for family in registry['families']:
            if family['role'] in ('train', 'validation'):
                continue
            episode['lineage']['scenario_family_id'] = family['family_id']
            with self.subTest(role=family['role']), self.assertRaisesRegex(ValueError, 'forbidden for development'):
                MOD.validate_registry_episodes([episode], registry)

    def test_registry_refuses_scene_parent_and_role_drift(self):
        for mutation in ('scene', 'parent', 'role'):
            registry, episode, _ = self.registry_case()
            if mutation == 'scene':
                episode['provenance']['scene']['sha256'] = '0' * 64
            elif mutation == 'parent':
                episode['lineage']['parent_ids'] = []
            else:
                episode['lineage']['split'] = 'validation'
            with self.subTest(mutation=mutation), self.assertRaises(ValueError):
                MOD.validate_registry_episodes([episode], registry)

    def test_registry_rejects_forged_assignment(self):
        registry, _, _ = self.registry_case()
        registry['families'][0]['role'] = 'validation'
        with self.assertRaisesRegex(ValueError, 'identity or assignment'):
            MOD.registry_assignments(registry, {})

    def test_file_loader_rejects_legacy_remapping_before_assets(self):
        registry, episode, channels = self.registry_case()
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            registry_path = root / 'registry.json'
            registry_path.write_text(json.dumps(registry))
            assignments = MOD.registry_assignments(registry, {'path': registry_path.name, 'sha256': MOD.digest(registry_path)})
            assignments['families'][episode['lineage']['scenario_family_id']] = 'validation'
            for name, value in (('episode', episode), ('channels', channels), ('splits', assignments)):
                (root / f'{name}.json').write_text(json.dumps(value))
            with self.assertRaisesRegex(ValueError, 'differ from the referenced'):
                MOD.load_dataset([root / 'episode.json'], ROOT / 'interface/inspector_sensor_reference_v1.json', root / 'channels.json', root / 'splits.json', root)

    def test_padding_and_no_labels_or_pose_features(self):
        dataset = loader(*case(), window_steps=3)
        window = dataset[0]
        self.assertEqual(window['history_mask'], [False, False, True])
        self.assertEqual(set(window['observations'][-1]), {'rgb_asset_ref', 'rgb_valid', 'telemetry'})
        self.assertNotIn('fault_event_ids', json.dumps(window))
        self.assertNotIn('pose_estimate', json.dumps(window))

    def test_future_arrival_is_not_consumed(self):
        dataset = loader(*telemetry_case(), window_steps=1)
        self.assertFalse(dataset[0]['observations'][0]['telemetry']['sensor']['valid'])
        self.assertEqual(dataset[1]['observations'][0]['telemetry']['sensor']['values'], [3.0])

    def test_stale_and_alignment_budget_mask(self):
        episode, channels, splits = telemetry_case()
        channels['channels']['sensor']['alignment_budget_ns'] = 30_000_000
        sample = loader(episode, channels, splits, window_steps=1)[1]['observations'][0]['telemetry']['sensor']
        self.assertFalse(sample['valid'])
        self.assertIsNone(sample['values'])

    def test_late_old_arrival_does_not_replace_newer_acquisition(self):
        episode, channels, splits = telemetry_case()
        episode['telemetry']['samples'][0]['arrival_ns'] = 1_039_000_000
        episode['telemetry']['samples'].append({'sample_id': 'b', 'channel': 'sensor', 'acquisition_ns': 1_010_000_000,
                                               'arrival_ns': 1_020_000_000, 'valid': True, 'values': [7.0]})
        dataset = loader(episode, channels, splits, window_steps=1)
        self.assertEqual(dataset[1]['observations'][0]['telemetry']['sensor']['values'], [7.0])

    def test_invalid_latest_sample_masks_prior(self):
        episode, channels, splits = telemetry_case()
        episode['telemetry']['samples'].append({'sample_id': 'b', 'channel': 'sensor', 'acquisition_ns': 1_036_000_000,
                                               'arrival_ns': 1_037_000_000, 'valid': False, 'values': None})
        self.assertFalse(loader(episode, channels, splits, window_steps=1)[1]['observations'][0]['telemetry']['sensor']['valid'])

    def test_target_switch_and_forbidden_channel(self):
        episode, channels, splits = telemetry_case()
        channels['channels']['sensor']['scope'] = 'target'
        with self.assertRaisesRegex(ValueError, 'switch'):
            loader(episode, channels, splits)
        episode['telemetry']['target_enabled'] = True
        channels['channels']['sensor']['model_input'] = False
        self.assertEqual(loader(episode, channels, splits)[1]['observations'][-1]['telemetry'], {})

    def test_missing_rgb_remains_null(self):
        episode, channels, splits = case()
        missing = episode['packets'][1]
        timing = missing['temporal']['channels']['camera_rgb']
        timing.update(availability='missing', valid=False)
        for field in ('acquisition_time', 'arrival_time', 'estimate_time', 'delivery_latency_ns', 'inference_latency_ns', 'max_age_ns'):
            timing[field] = None
        missing['camera_observation'].update(image_asset_ref=None, capture_time=None)
        missing['pose_estimate'].update(position_m=None, orientation_xyzw=None, valid=False, status='not_available')
        slot = loader(episode, channels, splits)[1]['observations'][-1]
        self.assertFalse(slot['rgb_valid'])
        self.assertIsNone(slot['rgb_asset_ref'])

    def test_unknown_and_nonfinite_telemetry_rejected(self):
        for mutation in ('channel', 'nonfinite', 'arrival', 'width', 'invalid'):
            episode, channels, splits = telemetry_case()
            sample = episode['telemetry']['samples'][0]
            if mutation == 'channel': sample['channel'] = 'unregistered'
            if mutation == 'nonfinite': sample['values'] = [float('nan')]
            if mutation == 'arrival': sample['arrival_ns'] = 0
            if mutation == 'width': sample['values'] = [1, 2]
            if mutation == 'invalid': sample['valid'] = False
            with self.subTest(mutation=mutation), self.assertRaises(ValueError):
                loader(episode, channels, splits)

    def test_episode_budget_and_split_registry_rejected(self):
        episode, channels, splits = case()
        episode['provenance']['timing_budget']['max_age_ns'] = 0
        with self.assertRaisesRegex(ValueError, 'budget'):
            loader(episode, channels, splits)
        episode, channels, splits = case()
        splits['families'][episode['lineage']['scenario_family_id']] = 'final'
        with self.assertRaisesRegex(ValueError, 'split registry'):
            loader(episode, channels, splits)

    def test_cross_split_family_parent_pair_and_image_rejected(self):
        first, _, _ = case()
        for shared in ('family', 'parent', 'pair', 'image'):
            second = copy.deepcopy(first)
            second['lineage'].update(episode_id='other', scenario_family_id='other', parent_ids=['other'], renderer_pair_id='other', split='final')
            second['assets'] = {'other.png': '2' * 64}
            if shared == 'family': second['lineage']['scenario_family_id'] = first['lineage']['scenario_family_id']
            if shared == 'parent': second['lineage']['parent_ids'] = first['lineage']['parent_ids']
            if shared == 'pair': second['lineage']['renderer_pair_id'] = first['lineage']['renderer_pair_id']
            if shared == 'image': second['assets'] = first['assets']
            with self.subTest(shared=shared), self.assertRaisesRegex(ValueError, 'Cross-split'):
                MOD.audit_splits([first, second])

    def test_event_labels_cannot_precede_onset(self):
        episode, channels, splits = case()
        episode['labels'] = {'event_status': 'available', 'events': [{'event_id': 'fault', 'onset_ns': 2,
                                'observable_ns': 1, 'evidence': episode['provenance']['scene']}]}
        with self.assertRaisesRegex(ValueError, 'precedes'):
            loader(episode, channels, splits)

    def test_immutable_inputs_and_bounds(self):
        episode, channels, splits = case()
        dataset = loader(episode, channels, splits)
        episode['packets'][0]['camera_observation']['image_asset_ref'] = 'changed'
        self.assertNotEqual(dataset[0]['observations'][-1]['rgb_asset_ref'], 'changed')
        for index in (-1, len(dataset), True):
            with self.assertRaises(IndexError): dataset[index]
        with self.assertRaises(ValueError): loader(*case(), window_steps=0)

    def test_wholly_missing_rgb_episode_needs_no_assets(self):
        episode, channels, splits = case()
        episode['assets'] = {}
        for packet in episode['packets']:
            timing = packet['temporal']['channels']['camera_rgb']
            timing.update(availability='not_emitted', valid=False)
            for field in ('acquisition_time', 'arrival_time', 'estimate_time', 'delivery_latency_ns', 'inference_latency_ns', 'max_age_ns'):
                timing[field] = None
            packet['camera_observation'].update(image_asset_ref=None, capture_time=None)
            packet['pose_estimate'].update(position_m=None, orientation_xyzw=None, valid=False, status='not_available')
        self.assertFalse(loader(episode, channels, splits)[1]['observations'][-1]['rgb_valid'])

    def test_schema_rejects_hidden_fields_and_missing_fidelity(self):
        for mutation in ('hidden', 'fidelity'):
            episode, channels, splits = case()
            if mutation == 'hidden':
                episode['packets'][0]['camera_observation']['fault_labels'] = ['truth']
            else:
                del episode['provenance']['dynamics']['fidelity']
            with self.subTest(mutation=mutation), self.assertRaises(MOD.jsonschema.ValidationError):
                loader(episode, channels, splits)

    def test_windows_do_not_cross_episode_boundary(self):
        first, channels, splits = case()
        second = copy.deepcopy(first)
        second['lineage']['episode_id'] = 'second'
        for packet in second['packets']:
            packet['temporal']['episode_id'] = 'second'
        dataset = MOD.TemporalDataset([first, second], sensor_reference=MOD.load_json(ROOT / 'interface/inspector_sensor_reference_v1.json'), channels=channels, splits=splits, window_steps=3)
        self.assertEqual(dataset[2]['history_mask'], [False, False, True])
        self.assertEqual(dataset[2]['routing']['episode_id'], 'second')

    def test_atomic_index_and_path_integrity(self):
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / 'index.csv'
            MOD.write_index(loader(*case()), output)
            self.assertIn('missing_rgb_steps', output.read_text())
            with self.assertRaisesRegex(ValueError, 'replace'): MOD.write_index(loader(*case()), output)
            reference = {'path': 'index.csv', 'sha256': MOD.digest(output)}
            self.assertEqual(MOD.verify_reference(reference, directory), output)
            reference['sha256'] = '0' * 64
            with self.assertRaisesRegex(ValueError, 'Checksum'): MOD.verify_reference(reference, directory)
            reference['path'] = '../outside'
            with self.assertRaisesRegex(ValueError, 'escapes'): MOD.verify_reference(reference, directory)


if __name__ == '__main__':
    unittest.main()
