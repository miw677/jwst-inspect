"""Exercise compiler privilege separation with explicitly authored event contracts."""
import copy
import json
from pathlib import Path
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src/temporal'))
from camera_events import reference
from dataset import TemporalDataset
from dynamics_reference import audit_reference
from handoff import compile_events, install
from split_registry import build_registry


class CompilerActionTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        install(self.root / 'authored.json', {'scope': 'Authored compiler contract only; no simulator, trajectory or measurement evidence'})
        self.evidence = reference(self.root / 'authored.json', self.root)
        self.sensor = json.loads((ROOT / 'interface/inspector_sensor_reference_v2.json').read_text())
        self.channels = {'version': 'g2_18_channel_registry_v1', 'channels': {}}
        settings = json.loads((ROOT / 'configs/split_registry.json').read_text())
        registered = build_registry(settings['catalogue'], settings['policy'])
        family = next(row for row in registered['families'] if row['role'] == 'train')
        authored = {key: value for key, value in family.items() if key not in ('role', 'component_id', 'split_seed')}
        authored.update(asset_sha256=self.evidence['sha256'], evidence='Authored compiler contract; not enrollment of a physical pilot')
        self.registry = build_registry({'schema_version': 'split_catalogue_v1', 'families': [authored]}, settings['policy'])
        for name, value in (('sensor', self.sensor), ('channels', self.channels), ('registry', self.registry)):
            install(self.root / f'{name}.json', value)
        source = audit_reference()
        binding = {'version': 'g2_dynamics_binding_v1', 'reference_sha256': source['reference']['sha256'],
                   'inspector_sha256': source['contract']['inputs']['inspector_spec.yaml']['sha256'],
                   'conventions': source['contract']['conventions'], 'force_model': source['contract']['force_model'],
                   'state_frame': 'rot', 'velocity_frame_rate_term': True, 'rotating_acceleration_terms': True,
                   'time_conversion': 'utc_tai_tt_tdb', 'thrust_edge_policy': 'step_aligned', 'integration_origin_ns': 0}
        self.contract = {'version': 'g2_h05_recording_v2',
            'clock': {'domain': 'simulation', 'epoch': 'episode_start', 'reset_id': 'authored-compiler'},
            'provenance': {'dynamics': {'source_kind': 'synthetic_proxy', 'source': self.evidence, 'fidelity': 'Authored interface check; no physical solver'},
                           'scene': self.evidence, 'target_frame': {'name': 'jwst_body', 'binding': self.evidence},
                           'sensor_reference': reference(self.root / 'sensor.json', self.root),
                           'timing_budget': {'status': 'provisional', 'max_age_ns': 50_000_000, 'evidence': self.evidence},
                           'limitations': ['Authored compiler test, not pilot evidence']},
            'lineage': {'episode_id': 'authored-compiler', 'scenario_family_id': family['family_id'], 'split': family['role'],
                        'parent_ids': sorted({value for value in family['lineage'].values() if value is not None}),
                        'renderer': 'rt', 'renderer_pair_id': 'authored-compiler-pair'},
            'camera_id': self.sensor['camera_bindings'][0]['camera_id'], 'target_enabled': False,
            'mission_assumptions': {'time_warp': 1, 'integration_step_ns': 1, 'control_period_ns': 1,
                                    **{key: self.evidence for key in ('clock_mapping', 'dynamics_validation', 'frame_validation', 'sensor_validation')},
                                    'dynamics_binding': binding},
            'sources': {name: reference(self.root / f'{name}.json', self.root) for name in ('channels', 'registry')}}
        self.intent = {'action_id': 'authored-action', 'status': 'intent',
                       'request': {'kind': 'authored-view-request'}, 'native_command': {'restricted_marker': 'must-not-enter-observations'}}

    def events(self, outcome='accepted'):
        payloads = [('decision', {'decision_ns': 0}), ('decision', {'decision_ns': 1}), ('action', self.intent)]
        if outcome is not None:
            payloads.append(('action', {**self.intent, 'status': outcome}))
        return [{'sequence': index, 'recorded_ns': index, 'kind': kind, 'payload': copy.deepcopy(payload), 'evidence': self.evidence}
                for index, (kind, payload) in enumerate(payloads)]

    def compile(self, events):
        return compile_events(self.contract, events, root=self.root, sensor=self.sensor, channels=self.channels, registry=self.registry)

    def test_accepted_and_refused_actions_stay_outside_episode_and_windows(self):
        baseline, _ = self.compile(self.events()[:2])
        for outcome in ('accepted', 'refused'):
            events = self.events(outcome)
            episode, restricted = self.compile(events)
            self.assertEqual(episode, baseline)
            self.assertEqual(restricted['actions'], events[2:])
            splits = {'version': 'g2_18_split_assignments_v1', 'source': self.contract['sources']['registry'],
                      'families': {row['family_id']: row['role'] for row in self.registry['families']}}
            dataset = TemporalDataset([episode], sensor_reference=self.sensor, channels=self.channels, splits=splits)
            self.assertNotIn('restricted_marker', json.dumps(dataset[0]))
            self.assertFalse(dataset[0]['observations'][-1]['rgb_valid'])

    def test_pending_and_unknown_actions_cannot_compile(self):
        for outcome in (None, 'unknown'):
            with self.subTest(outcome=outcome), self.assertRaisesRegex(ValueError, 'unresolved native actions'):
                self.compile(self.events(outcome))

    def test_orphan_outcome_and_reused_action_identity_are_rejected(self):
        events = self.events()
        orphan = [*events[:2], {**events[-1], 'sequence': 2}]
        with self.assertRaisesRegex(ValueError, 'unresolved intent'):
            self.compile(orphan)
        events[-1]['payload']['status'] = 'intent'
        with self.assertRaisesRegex(ValueError, 'identity was reused'):
            self.compile(events)

    def test_changed_request_or_native_command_is_rejected(self):
        for key in ('request', 'native_command'):
            events = self.events()
            events[-1]['payload'][key]['changed'] = True
            with self.subTest(key=key), self.assertRaisesRegex(ValueError, 'changed its request'):
                self.compile(events)

    def test_action_evidence_hash_is_verified(self):
        events = self.events()
        events[-1]['evidence'] = {**self.evidence, 'sha256': '0' * 64}
        with self.assertRaisesRegex(ValueError, 'Checksum mismatch'):
            self.compile(events)


if __name__ == '__main__':
    unittest.main()
