"""Check G2-19 contracts against the real published taxonomy, using authored label cases."""
import copy
import json
from pathlib import Path
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src/anomaly'))
import labels
import ontology
import pilot_review

LOCK = ROOT / 'config/g2_19_sources.json'


def records(registry, sha):
    family_id, family = next((key, value) for key, value in registry['families']['visual'].items() if value['injection']['status'] == 'implemented')
    severity = family['representable_bands'][0]
    band = registry['severity_bands'][severity]
    ref = {'path': 'authored-case', 'sha256': 'a' * 64}
    damaged = {'version': 'g2_19_label_v1', 'identity': {'episode_id': 'damaged', 'realization_id': 'realization', 'pair_id': 'pair', 'split': 'development', 'frame_id': 'frame', 'condition': 'damaged_visible_candidate', 'confounder': None, 'paired_capture_config': ref},
               'provenance': {'registry_sha256': sha, 'scene': ref, 'camera_calibration': ref, 'renderer': 'rt', 'source_kind': 'synthetic_proxy'},
               'observations': {'rgb': ref}, 'labels': {'cause': {'fault_present': True, 'family': family_id, 'severity': severity, 'characteristic_size_m': (band['min_size_m'] + band['max_size_m']) / 2, 'truth_artifact': ref},
               'symptom': {'status': 'visible', 'mask': ref, 'assessment': ref, 'reason': 'Authored structural test; not measured pilot evidence'}}}
    healthy = copy.deepcopy(damaged)
    healthy['identity'].update(episode_id='healthy', condition='intact')
    healthy['labels']['cause'].update(fault_present=False, family=registry['no_fault']['id'], severity=None, characteristic_size_m=None)
    healthy['labels']['symptom'].update(status='healthy', mask=None, assessment=None)
    return [healthy, damaged]


class AnomalyTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.lock, cls.sources = ontology.read_sources(LOCK)
        cls.registry = cls.sources['registry']
        cls.sha = cls.lock['sources']['registry']['sha256']

    def pair(self):
        return records(self.registry, self.sha)

    def test_real_sources_and_complete_coverage(self):
        value = ontology.build_ontology(LOCK)
        rows = list(ontology.severity_rows(value))
        self.assertEqual(len(rows), len(self.registry['families']['visual']) * len(self.registry['severity_bands']))
        self.assertEqual({row['family'] for row in rows}, set(self.registry['families']['visual']))
        self.assertFalse(value['task_complete'])
        self.assertEqual(value['visibility_evidence'], 'geometric_planning_only_not_measured_detection')

    def test_retained_producer_review_preserves_pending_receiver_status(self):
        result = pilot_review.review_pilot(ROOT / self.lock['sources']['pilot_review']['path'], self.sha)
        self.assertFalse(result['pilot_accepted'])
        self.assertFalse(result['image_validation_performed'])
        self.assertFalse(result['registry_alignment']['matches'])
        self.assertTrue(result['registry_alignment']['canonical_matches_producer'])
        handoff_path = Path(result['record_root']) / json.loads((ROOT / self.lock['sources']['pilot_review']['path']).read_text())['metadata']['handoff']['path']
        producer = json.loads(handoff_path.read_text())['samples']
        for sample in result['samples']:
            self.assertEqual(sample['producer_assessment'], producer[sample['sample_id']]['detectability'])
            self.assertIsNone(sample['receiver_label'])
            self.assertEqual(sample['receiver_scoring'], 'excluded_pending_acceptance')

    def test_changed_retained_pin_is_rejected(self):
        config = json.loads((ROOT / self.lock['sources']['pilot_review']['path']).read_text())
        config['metadata']['handoff']['sha256'] = '0' * 64
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'changed_review.json'
            path.write_text(json.dumps(config))
            with self.assertRaisesRegex(ValueError, 'Retained artifact mismatch'):
                pilot_review.review_pilot(path, self.sha)

    def test_owner_taxonomy_reconciles_all_visual_families(self):
        value = ontology.reconcile_taxonomy(self.lock, self.sources)
        self.assertEqual(value['owner'], self.sources['owner_taxonomy']['owner'])
        self.assertEqual(value['interface_mapping'], self.sources['owner_taxonomy']['interface_mapping'])
        self.assertEqual({row['damage_type'] for row in value['anomalies']}, set(self.registry['families']['visual']))
        for row in value['anomalies']:
            family = self.registry['families']['visual'][row['g1_fault_id']]
            semantic = self.sources['semantic_labels']['classes'][family['semantic_class']]
            self.assertEqual(row['group2_mask'], semantic['group2_mask'])
            self.assertEqual(row['severity']['bands'], self.registry['severity_bands'])
            self.assertEqual(row['status'], family['injection']['status'])
        self.assertEqual(value['temporal_families'], self.registry['families']['temporal'])
        self.assertFalse(value['task_complete'])
        self.assertFalse(any(value['pilot_evidence'].values()))
        self.assertEqual(self.sources['owner_taxonomy']['anomalies'], [])

    def test_populated_owner_draft_is_not_silently_overwritten(self):
        sources = copy.deepcopy(self.sources)
        sources['owner_taxonomy']['severity']['levels'] = ['owner-defined']
        with self.assertRaisesRegex(ValueError, 'reconcile its definitions'):
            ontology.reconcile_taxonomy(self.lock, sources)

    def test_unverified_owner_evidence_is_not_adopted(self):
        sources = copy.deepcopy(self.sources)
        sources['owner_taxonomy']['pilot_evidence']['masks'] = ['unverified']
        with self.assertRaisesRegex(ValueError, 'independent validation'):
            ontology.reconcile_taxonomy(self.lock, sources)

    def test_cross_contract_source_drift_is_rejected(self):
        sources = copy.deepcopy(self.sources)
        sources['label_contract']['taxonomy']['source_sha256'] = '0' * 64
        with self.assertRaisesRegex(ValueError, 'identities disagree'):
            ontology.reconcile_taxonomy(self.lock, sources)
        sources = copy.deepcopy(self.sources)
        sources['owner_taxonomy']['interface_mapping']['ground_truth'] = 'camera_observation'
        with self.assertRaisesRegex(ValueError, 'truth mapping'):
            ontology.reconcile_taxonomy(self.lock, sources)

    def test_export_retains_reconciled_taxonomy_and_manifest(self):
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / 'derived'
            ontology.export(LOCK, output)
            value = json.loads((output / 'damage_taxonomy_v1.json').read_text())
            self.assertEqual(value, ontology.reconcile_taxonomy(self.lock, self.sources))
            self.assertIn(ontology.digest(output / 'damage_taxonomy_v1.json'), (output / 'manifest.csv').read_text())

    def test_visibility_and_controls_come_from_sources(self):
        value = ontology.build_ontology(LOCK)
        bands = list(ontology.severity_rows(value))
        visibility = list(ontology.visibility_rows(value))
        self.assertEqual(len(visibility), len(bands) * len(value['footprint']))
        scenarios = list(ontology.scenario_rows(value))
        for family in value['families']['visual']:
            conditions = {row['condition'] for row in scenarios if row['family'] == family}
            self.assertTrue(set(value['controls']) <= conditions)
        self.assertTrue(any(row['readiness'] == 'awaiting_variant' for row in scenarios))

    def test_source_tampering_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            lock = copy.deepcopy(self.lock)
            lock['sources']['registry']['sha256'] = '0' * 64
            path = Path(directory) / 'sources.json'
            path.write_text(json.dumps(lock))
            with self.assertRaisesRegex(ValueError, 'hash mismatch'):
                ontology.read_sources(path)

    def test_valid_pair_and_truth_exclusion(self):
        pair = self.pair()
        self.assertTrue(labels.validate_pairs(pair, self.registry, self.sha)['structurally_valid'])
        view = labels.observation_only(pair[1], self.registry, self.sha)
        self.assertEqual(set(view), {'rgb'})
        self.assertNotIn('family', json.dumps(view))
        view['rgb']['path'] = 'changed'
        self.assertNotEqual(pair[1]['observations']['rgb']['path'], 'changed')

    def test_occluded_damage_is_not_healthy(self):
        record = self.pair()[1]
        record['identity']['condition'] = 'damaged_occluded'
        record['labels']['symptom'].update(status='occluded', mask=None)
        labels.validate(record, self.registry, self.sha)
        record['labels']['symptom']['status'] = 'healthy'
        with self.assertRaisesRegex(ValueError, 'healthy negative'):
            labels.validate(record, self.registry, self.sha)

    def test_unimplemented_variant_cannot_be_visible(self):
        record = self.pair()[1]
        pending = next(key for key, value in self.registry['families']['visual'].items() if value['injection']['status'] != 'implemented')
        record['labels']['cause']['family'] = pending
        with self.assertRaisesRegex(ValueError, 'unimplemented'):
            labels.validate(record, self.registry, self.sha)
        record['labels']['symptom'].update(status='unsupported', mask=None)
        labels.validate(record, self.registry, self.sha)

    def test_unknown_class_stays_unknown(self):
        record = self.pair()[1]
        record['labels']['cause'].update(family='unregistered-test-class', severity=None, characteristic_size_m=None)
        record['labels']['symptom'].update(status='unknown', mask=None)
        labels.validate(record, self.registry, self.sha)
        record['labels']['symptom']['status'] = 'visible'
        with self.assertRaisesRegex(ValueError, 'Unknown'):
            labels.validate(record, self.registry, self.sha)

    def test_nonfinite_and_outside_band_rejected(self):
        for value in (float('nan'), float('inf'), 1e9):
            record = self.pair()[1]
            record['labels']['cause']['characteristic_size_m'] = value
            with self.subTest(value=value), self.assertRaises(ValueError):
                labels.validate(record, self.registry, self.sha)

    def test_positive_requires_mask_and_assessment(self):
        for field in ('mask', 'assessment'):
            record = self.pair()[1]
            record['labels']['symptom'][field] = None
            with self.assertRaisesRegex(ValueError, 'requires'):
                labels.validate(record, self.registry, self.sha)

    def test_severity_upper_bound_is_exclusive(self):
        record = self.pair()[1]
        record['labels']['cause']['characteristic_size_m'] = self.registry['severity_bands'][record['labels']['cause']['severity']]['max_size_m']
        with self.assertRaisesRegex(ValueError, 'outside'):
            labels.validate(record, self.registry, self.sha)

    def test_pair_requires_matching_capture_and_control(self):
        pair = self.pair()
        with self.assertRaisesRegex(ValueError, 'intact control'):
            labels.validate_pairs(pair[1:], self.registry, self.sha)
        pair[1]['identity']['paired_capture_config'] = {'path': 'other', 'sha256': 'b' * 64}
        with self.assertRaisesRegex(ValueError, 'configuration'):
            labels.validate_pairs(pair, self.registry, self.sha)

    def test_split_and_duplicate_rejection(self):
        pair = self.pair()
        pair[1]['identity']['split'] = 'final'
        with self.assertRaisesRegex(ValueError, 'Cross-split'):
            labels.validate_pairs(pair, self.registry, self.sha)
        with self.assertRaisesRegex(ValueError, 'Duplicate'):
            labels.validate_pairs([pair[0], pair[0]], self.registry, self.sha)

    def test_forbidden_extra_fields_rejected(self):
        record = self.pair()[1]
        record['observations']['fault_ground_truth'] = True
        with self.assertRaises(labels.jsonschema.ValidationError):
            labels.validate(record, self.registry, self.sha)

    def test_artifact_hash_and_traversal(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'authored-case'
            path.write_text('Authored metadata test, not an image or pilot.')
            record = self.pair()[1]
            for reference in (record['identity']['paired_capture_config'], record['provenance']['scene'], record['provenance']['camera_calibration'], record['observations']['rgb'], record['labels']['cause']['truth_artifact'], record['labels']['symptom']['mask'], record['labels']['symptom']['assessment']):
                reference['sha256'] = ontology.digest(path)
            labels.verify_artifacts(record, directory)
            record['observations']['rgb'] = {'path': '../outside', 'sha256': '0' * 64}
            with self.assertRaisesRegex(ValueError, 'escapes'):
                labels.verify_artifacts(record, directory)


if __name__ == '__main__':
    unittest.main()
