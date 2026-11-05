"""Registry rejection tests derived from a real pilot inventory."""
import copy
import json
import os
from pathlib import Path
import sys
import unittest
import tempfile
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src/generation'))
import split_registry as splits


class TrackingTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        source = os.environ.get("SPLIT_EVIDENCE_TEST_ROOT")
        if not source:
            raise unittest.SkipTest("Set SPLIT_EVIDENCE_TEST_ROOT to retained real evidence")
        cls.root = Path(source)
        cls.settings = cls.root / "method/configs/split_registry.json"
        cls.job = json.loads((cls.root / "initial/cache-controls/cache_evidence.json").read_text())["job_id"]
        cls.commit = os.environ["SPLIT_EVIDENCE_TEST_COMMIT"]
        sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src/validation"))
        import log_run_to_mlflow
        cls.logger = log_run_to_mlflow

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.receipt = Path(self.tmp.name) / "tracking.json"
        self.env = mock.patch.dict(os.environ, {"HOME": self.tmp.name, "MLFLOW_ENABLED": "1",
                                  "MLFLOW_TRACKING_USERNAME": "test", "MLFLOW_TRACKING_PASSWORD": "test"}, clear=True)
        self.env.start()
        self.addCleanup(self.env.stop)

    def invoke(self):
        return self.logger.log_split_evidence(self.root, self.settings, self.commit, self.job, self.receipt)

    def test_success_and_reuse_preserve_quality_failure(self):
        tracker = mock.Mock(enabled=True, run_id="test-run", reason="tracking_on")
        captured = []
        tracker.artifact.side_effect = lambda p: captured.append(json.loads(p.read_text()))
        with mock.patch.object(self.logger.Tracker, "open", return_value=tracker) as opened:
            result = self.invoke()
            self.assertEqual(result["status"], "logged")
            self.assertEqual(captured[0]["metrics"]["upstream_quality_failures"], 1)
            self.assertEqual(captured[0]["metrics"]["images"], 120)
            self.assertEqual(captured[0]["params"]["acceptance"], "not_claimed")
            self.assertEqual(self.invoke(), result)
            opened.assert_called_once()

    def test_missing_credentials_and_disabled_do_not_contact_service(self):
        with mock.patch.object(self.logger.Tracker, "open") as opened:
            os.environ.pop("MLFLOW_TRACKING_PASSWORD")
            self.assertEqual(self.invoke()["reason"], "credentials_absent")
            os.environ["MLFLOW_ENABLED"] = "0"
            self.assertEqual(self.invoke()["reason"], "disabled")
            opened.assert_not_called()

    def test_partial_upload_failure_is_reported_without_raising(self):
        tracker = mock.Mock(enabled=True, run_id="partial-run")
        tracker.metrics.side_effect = RuntimeError("secret must not enter receipt")
        with mock.patch.object(self.logger.Tracker, "open", return_value=tracker):
            result = self.invoke()
        self.assertEqual(result["status"], "failed")
        self.assertEqual(result["run_id"], "partial-run")
        self.assertNotIn("secret", self.receipt.read_text())
        tracker.close.assert_called_once_with("FAILED")

    def test_unavailable_server_is_not_success(self):
        tracker = self.logger.Tracker("benchmark/split-registry", False, "server_unreachable:ConnectionError")
        with mock.patch.object(self.logger.Tracker, "open", return_value=tracker):
            result = self.invoke()
        self.assertEqual(result["status"], "not_tracked")
        self.assertIsNone(result["run_id"])

    def test_wrong_job_or_settings_cannot_be_logged(self):
        with self.assertRaisesRegex(ValueError, "job identity"):
            self.logger.split_evidence_summary(self.root, self.settings, self.commit, "wrong-job")
        changed = json.loads(self.settings.read_text())
        changed["policy"]["seed"] += 1
        path = Path(self.tmp.name) / "settings.json"
        path.write_text(json.dumps(changed))
        with self.assertRaisesRegex(ValueError, "Settings"):
            self.logger.split_evidence_summary(self.root, path, self.commit, self.job)


class SettingsTests(unittest.TestCase):
    def setUp(self):
        sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src/validation'))
        from validate_split_registry import compile_settings
        self.compile = compile_settings
        self.settings = json.loads((Path(__file__).resolve().parents[1] / 'configs/split_registry.json').read_text())

    def test_evidence_relocation_preserves_assignments(self):
        previous = self.compile(self.settings)
        with tempfile.TemporaryDirectory() as tmp:
            changed = copy.deepcopy(self.settings)
            family = changed['catalogue']['families'][0]
            source, sha = family['evidence'].rsplit(' sha256=', 1)
            destination = Path(tmp) / 'profile.yaml'
            destination.write_bytes(Path(source).read_bytes())
            family['evidence'] = f'{destination} sha256={sha}'
            current = self.compile(changed, previous=previous)
            self.assertNotEqual(current['registry_id'], previous['registry_id'])
            fields = ('family_id', 'role', 'split_seed', 'lineage', 'component_id')
            self.assertEqual([{k: f[k] for k in fields} for f in current['families']],
                             [{k: f[k] for k in fields} for f in previous['families']])
            altered = copy.deepcopy(changed)
            altered['catalogue']['families'][0]['null_reasons']['damage_history'] = 'changed'
            with self.assertRaisesRegex(ValueError, 'published family'):
                self.compile(altered, previous=previous)
            destination.write_bytes(b'corrupt profile')
            with self.assertRaisesRegex(ValueError, 'published family'):
                self.compile(changed, previous=previous)
            destination.unlink()
            with self.assertRaisesRegex(ValueError, 'published family'):
                self.compile(changed, previous=previous)

    def test_evidence_relocation_rejects_changed_or_missing_digest(self):
        previous = self.compile(self.settings)
        for evidence in ('/missing sha256=' + '0' * 64, '/missing'):
            changed = copy.deepcopy(self.settings)
            changed['catalogue']['families'][0]['evidence'] = evidence
            with self.assertRaisesRegex(ValueError, 'published family'):
                self.compile(changed, previous=previous)

    def test_proposals_do_not_enroll_families(self):
        registry = self.compile(self.settings)
        self.assertEqual({f['family_id'] for f in registry['families']},
                         {f['family_id'] for f in self.settings['catalogue']['families']})
        self.settings['proposals']['scenario_placeholders'].reverse()
        self.assertEqual(self.compile(self.settings), registry)

    def test_executable_placeholder_is_rejected(self):
        self.settings['proposals']['scenario_placeholders'][0]['executable'] = True
        with self.assertRaisesRegex(ValueError, 'non-executable'):
            self.compile(self.settings)

    def test_placeholder_cannot_replace_catalogue(self):
        self.settings['catalogue'] = self.settings['proposals']
        with self.assertRaises(ValueError):
            self.compile(self.settings)


    def test_campaign_has_validation_without_enrolling_placeholders(self):
        from validate_split_registry import campaign_plan
        original = self.compile(self.settings)
        preview = campaign_plan(self.settings)
        self.assertEqual(preview['target_valid_frames'], 10000)
        self.assertEqual(len(preview['families']), 20)
        self.assertGreater(preview['counts']['validation']['families'], 0)
        self.assertEqual(sum(r['target_valid_frames'] for r in preview['families']), 10000)
        self.assertFalse(preview['production_ready'])
        self.assertEqual(self.compile(self.settings), original)
        with self.assertRaises(ValueError):
            splits.validate_registry(preview)

    def test_campaign_grouping_keeps_related_families_together(self):
        from validate_split_registry import campaign_plan
        families = self.settings['campaign_proposal']['families']
        for family in families:
            family['planning_group'] = 'shared-causal-experiment'
        preview = campaign_plan(self.settings)
        self.assertEqual(len({f['preview_role'] for f in preview['families']}), 1)
        self.assertEqual(len(preview['missing_partitions']), 2)
        self.assertEqual(preview['planning_coverage'], 'incomplete')

    def test_campaign_rejects_wrong_budget_and_executable_flag(self):
        from validate_split_registry import campaign_plan
        self.settings['campaign_proposal']['target_valid_frames'] += 1
        with self.assertRaisesRegex(ValueError, 'budgets'):
            campaign_plan(self.settings)
        self.settings['campaign_proposal']['target_valid_frames'] -= 1
        self.settings['campaign_proposal']['executable'] = True
        with self.assertRaisesRegex(ValueError, 'non-executable'):
            self.compile(self.settings)

    def test_campaign_refuses_reusing_existing_family(self):
        from validate_split_registry import campaign_plan
        self.settings['campaign_proposal']['families'][0]['family_id'] = self.settings['catalogue']['families'][0]['family_id']
        with self.assertRaisesRegex(ValueError, 'relabel'):
            campaign_plan(self.settings)


class RegistryTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        path = os.environ.get('B3_TEST_INVENTORY')
        if not path:
            raise unittest.SkipTest('Set B3_TEST_INVENTORY to the real pilot inventory')
        cls.source = json.loads(Path(path).read_text())

    def setUp(self):
        self.registry = copy.deepcopy(self.source['registry'])
        self.catalogue = copy.deepcopy(self.source['catalogue'])
        self.records = copy.deepcopy(self.source['records'])
        self.policy = copy.deepcopy(self.registry['policy'])

    def test_interface_schemas_validate_real_records(self):
        import jsonschema
        root = Path(__file__).resolve().parents[1] / 'interface'
        for filename, values in [('split_registry_v1.schema.json', [self.registry]), ('split_lineage_record_v1.schema.json', self.records)]:
            schema = json.loads((root / filename).read_text())
            jsonschema.Draft7Validator.check_schema(schema)
            validator = jsonschema.Draft7Validator(schema)
            for value in values:
                validator.validate(value)

    def test_real_inventory_has_repeated_realizations(self):
        self.assertLess(len({r['realization_id'] for r in self.records}), len(self.records))
        self.assertEqual(splits.audit_lineage(self.registry, self.records)['status'], 'pass')

    def test_deterministic_order_independent_registry(self):
        self.catalogue['families'].reverse()
        self.assertEqual(splits.build_registry(self.catalogue, self.policy), self.registry)

    def test_tampered_registry_rejected(self):
        self.registry['families'][0]['role'] = 'train'
        with self.assertRaises(ValueError):
            splits.validate_registry(self.registry)

    def test_unknown_parent_rejected(self):
        self.records[0]['parents'] = ['not-an-observation']
        with self.assertRaises(ValueError):
            splits.audit_lineage(self.registry, self.records)

    def test_cycle_rejected(self):
        self.records[0]['parents'] = [self.records[0]['record_id']]
        with self.assertRaises(ValueError):
            splits.audit_lineage(self.registry, self.records)

    def test_cross_family_parent_rejected(self):
        foreign = next(r for r in self.records if r['family_id'] != self.records[0]['family_id'])
        self.records[0]['parents'] = [foreign['record_id']]
        with self.assertRaises(ValueError):
            splits.audit_lineage(self.registry, self.records)

    def test_record_role_reassignment_rejected(self):
        self.records[0]['role'] = 'validation'
        with self.assertRaises(ValueError):
            splits.audit_lineage(self.registry, self.records)

    def test_duplicate_record_rejected(self):
        self.records.append(self.records[0])
        with self.assertRaises(ValueError):
            splits.audit_lineage(self.registry, self.records)

    def test_missing_lineage_rejected(self):
        del self.catalogue['families'][0]['lineage']['capture_session']
        with self.assertRaises(ValueError):
            splits.build_registry(self.catalogue, self.policy)

    def test_null_requires_reason(self):
        self.catalogue['families'][0]['null_reasons'] = {}
        with self.assertRaises(ValueError):
            splits.build_registry(self.catalogue, self.policy)

    def test_quarantine_not_training(self):
        with self.assertRaises(ValueError):
            splits.resolve(self.registry, self.records[0]['family_id'])

    def test_retrospective_not_pre_generation(self):
        with self.assertRaises(ValueError):
            splits.resolve(self.registry, self.records[0]['family_id'], 'generation')

    def test_roman_rejected_by_development(self):
        for family in self.catalogue['families']:
            family['target'] = 'roman'
        registry = splits.build_registry(self.catalogue, self.policy)
        self.assertTrue(all(f['role'] == 'roman_quarantine' for f in registry['families']))
        with self.assertRaises(ValueError):
            splits.resolve(registry, registry['families'][0]['family_id'])

    def test_final_evaluation_refused_by_training_api(self):
        with self.assertRaises(ValueError):
            splits.resolve(self.registry, self.records[0]['family_id'], 'final_hidden')

    def test_prior_registry_membership_cannot_change(self):
        self.catalogue['families'][0]['evidence'] += ' changed'
        with self.assertRaises(ValueError):
            splits.build_registry(self.catalogue, self.policy, previous=self.registry)

    def test_bad_policy_rejected(self):
        self.policy['weights']['train'] = float('nan')
        with self.assertRaises(ValueError):
            splits.build_registry(self.catalogue, self.policy)

    def test_production_requires_registry(self):
        with self.assertRaises(ValueError):
            splits.check_binding({'output': {'mode': 'prod'}})

    def test_cross_split_renderer_and_temporal_leaks(self):
        # A real-derived adversarial catalogue declares one side Roman to force a separate partition.
        second = self.catalogue['families'][1]
        second['target'] = 'roman'
        second['lineage'] = {k: (v + ':adversarial' if v else None) for k, v in second['lineage'].items()}
        registry = splits.build_registry(self.catalogue, self.policy)
        families = {f['family_id']: f for f in registry['families']}
        records = [copy.deepcopy(self.records[0]), copy.deepcopy(next(r for r in self.records if r['family_id'] == second['family_id']))]
        for record in records:
            family = families[record['family_id']]
            record.update(registry_id=registry['registry_id'], role=family['role'], split_seed=family['split_seed'])
        with self.assertRaisesRegex(ValueError, 'cross-split'):
            splits.audit_lineage(registry, records)
        records[1]['observation_id'] += ':adversarial'
        records[1]['realization_id'] += ':adversarial'
        for record in records:
            record['temporal_window'] = {'trajectory_id': 'real-derived-negative-window', 'start': 0, 'end': 1}
        with self.assertRaisesRegex(ValueError, 'cross-split temporal'):
            splits.audit_lineage(registry, records)


if __name__ == '__main__':
    unittest.main(verbosity=2)
