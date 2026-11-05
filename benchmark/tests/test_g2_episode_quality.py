"""Compare diagnostic metadata with authored loader cases, not measured sensor results."""
import copy
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src/temporal'))
from dataset import TemporalDataset, audit_splits
from episode_quality import decision_rows, run
from handoff import load_json
from split_registry import build_registry
from test_g2_18_temporal import ROOT, MOD, telemetry_case


class EpisodeQualityTests(unittest.TestCase):
    def dataset(self, episode, channels, splits):
        return TemporalDataset([episode], sensor_reference=MOD.load_json(ROOT / 'interface/inspector_sensor_reference_v1.json'),
                               channels=channels, splits=splits, window_steps=1)

    def test_arrival_missingness_matches_loader(self):
        episode, channels, splits = telemetry_case()
        data = self.dataset(episode, channels, splits)
        rows = [row for row in decision_rows(data) if row['channel'] == 'sensor']
        self.assertEqual([row['status'] for row in rows], ['missing', 'available'])
        for index, row in enumerate(rows):
            loaded = data[index]['observations'][-1]['telemetry']['sensor']
            self.assertEqual((row['valid'], row['age_ns']), (loaded['valid'], loaded['age_ns']))
        self.assertFalse(any(row['causal_violation'] for row in rows))

    def test_alignment_and_age_masks_are_separate(self):
        episode, channels, splits = telemetry_case()
        channels['channels']['sensor']['alignment_budget_ns'] = 1
        rows = [row for row in decision_rows(self.dataset(episode, channels, splits)) if row['channel'] == 'sensor']
        self.assertEqual(rows[-1]['status'], 'alignment_exceeded')
        self.assertTrue(rows[-1]['alignment_exceeded'])
        self.assertFalse(rows[-1]['stale'])

    def test_disabled_target_and_camera_alignment_are_unmeasured(self):
        episode, channels, splits = telemetry_case()
        channels['channels']['sensor']['scope'] = 'target'
        episode['telemetry']['samples'] = []
        rows = list(decision_rows(self.dataset(episode, channels, splits)))
        self.assertTrue(all(row['status'] == 'disabled' for row in rows if row['channel'] == 'sensor'))
        self.assertTrue(all(row['alignment_exceeded'] is None for row in rows if row['channel'] == 'camera_rgb'))

    def test_collection_rejects_leakage_even_when_episodes_validate_separately(self):
        episode, channels, splits = telemetry_case()
        other = copy.deepcopy(episode)
        other['lineage']['renderer'] = 'pt'
        other['lineage']['split'] = 'validation'
        other_splits = copy.deepcopy(splits)
        other_splits['families'][other['lineage']['scenario_family_id']] = 'validation'
        self.dataset(episode, channels, splits)
        self.dataset(other, channels, other_splits)
        with self.assertRaisesRegex(ValueError, 'Cross-split overlap'):
            audit_splits([episode, other])


class EpisodeAdmissionReportTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.sensor = ROOT / 'interface/inspector_sensor_reference_v2.json'
        self.channels = self.root / 'channels.json'
        self.channels.write_text(json.dumps({'version': 'g2_18_channel_registry_v1', 'channels': {}}))
        settings = load_json(ROOT / 'configs/split_registry.json')
        self.registry = self.root / 'registry.json'
        self.registry.write_text(json.dumps(build_registry(settings['catalogue'], settings['policy'])))
        self.missing = self.root / 'missing.json'
        self.output = self.root / 'quality'

    def run_report(self, episodes):
        return run(episodes, self.sensor, self.channels, self.registry, self.root, self.output)

    def test_missing_directory_and_malformed_inputs_leave_complete_failure_report(self):
        malformed = self.root / 'malformed.json'
        malformed.write_text('{')
        report = self.run_report([self.missing, self.root, malformed])
        self.assertEqual([row['error_type'] for row in report['inputs']],
                         ['FileNotFoundError', 'IsADirectoryError', 'JSONDecodeError'])
        self.assertTrue(all(not row['admitted'] for row in report['inputs']))
        self.assertFalse(report['data_checks_pass'])
        self.assertIsNone(report['device'])
        self.assertEqual(report['metrics'], [])
        self.assertEqual(load_json(self.output / 'report.json'), report)
        self.assertEqual(load_json(self.output / 'identity.json')['episodes'], report['inputs'])
        self.assertTrue((self.output / 'decisions.csv').is_file())
        self.assertEqual(self.run_report([self.missing, self.root, malformed]), report)

    def test_unreadable_episode_is_retained_as_admission_failure(self):
        unreadable = self.root / 'unreadable.json'
        unreadable.write_text('{}')
        unreadable.chmod(0)
        self.addCleanup(unreadable.chmod, 0o600)
        report = self.run_report([unreadable])
        self.assertEqual(report['inputs'][0]['error_type'], 'PermissionError')
        self.assertFalse(report['data_checks_pass'])

    def test_changed_failure_or_input_collection_cannot_reuse_report(self):
        report = self.run_report([self.missing])
        with self.assertRaisesRegex(ValueError, 'Resume identity mismatch'):
            self.run_report([self.missing, self.missing])
        self.missing.write_text('{')
        with self.assertRaisesRegex(ValueError, 'Resume identity mismatch'):
            self.run_report([self.missing])
        self.assertEqual(load_json(self.output / 'report.json'), report)

    def test_cli_missing_input_exits_nonzero_after_writing_report(self):
        result = subprocess.run([sys.executable, '-B', str(ROOT / 'src/temporal/episode_quality.py'), str(self.missing),
                                 '--sensor-reference', str(self.sensor), '--channels', str(self.channels),
                                 '--registry', str(self.registry), '--input-root', str(self.root), '--output', str(self.output)],
                                env={key: value for key, value in os.environ.items() if key != 'SLURM_JOB_ID'},
                                capture_output=True, text=True, check=False)
        self.assertEqual(result.returncode, 1, result.stderr)
        self.assertIn('data_checks_pass=False', result.stdout)
        self.assertNotIn('Traceback', result.stderr)
        self.assertEqual(load_json(self.output / 'report.json')['inputs'][0]['error_type'], 'FileNotFoundError')


if __name__ == '__main__':
    unittest.main()
