"""Exercise receiving and proof refusals using actual published and retained metadata."""
import copy
import json
import os
from pathlib import Path
import shutil
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'src/validation'))
from g2_16_handoff import checked_proof
from g2_receiving_compatibility import verify
from g2_16_native_proof import checked_manifest, checked_native_proof


class CompatibilityTests(unittest.TestCase):
    def test_published_metadata_and_explicit_gaps(self):
        report = verify(ROOT)
        self.assertTrue(report['legacy_copied_sensor_sections_unchanged'])
        self.assertFalse(report['upstream_realigned'])
        self.assertFalse(report['native_geometry_verified'])
        self.assertIsNone(report['gaps']['target_world_binding']['value'])
        self.assertTrue(all(row['numeric_mount_matches'] for row in report['camera_bindings']))

    def test_missing_or_changed_receiving_rule_refused(self):
        original = json.loads((ROOT/'interface/g2_16_receiving_mapping_v1.json').read_text())
        for kind in ('missing', 'changed', 'unexplained'):
            mapping = copy.deepcopy(original)
            if kind == 'missing':
                mapping['changes'].pop()
            elif kind == 'changed':
                mapping['changes'][0]['after'] = None
            else:
                mapping['changes'][0]['receiving_rule'] = ''
            with self.subTest(kind=kind), self.assertRaises(ValueError):
                verify(ROOT, mapping=mapping)

    def test_changed_input_and_frame_graph_pin_refused(self):
        for kind in ('input', 'frame'):
            mapping = json.loads((ROOT/'interface/g2_16_receiving_mapping_v1.json').read_text())
            pin = mapping['inputs']['reference'] if kind == 'input' else mapping['frame_graph']
            pin['sha256'] = ''
            with self.subTest(kind=kind), self.assertRaises(ValueError):
                verify(ROOT, mapping=mapping)

    def test_noncurrent_publication_refused(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)/'current.csv'
            path.write_text(Path('/data/shared/assets/CURRENT.csv').read_text().splitlines()[0]+'\n')
            with self.assertRaisesRegex(ValueError, 'current publication'):
                verify(ROOT, current_index=path)


@unittest.skipUnless(os.environ.get('G2_HANDOFF_RETAINED'), 'Needs actual executed notebook proof')
class HandoffProofTests(unittest.TestCase):
    def test_retained_execution_verified(self):
        manifest, receipt, accounting = checked_proof(Path(os.environ['G2_HANDOFF_RETAINED']), ROOT)
        self.assertIn('evidence.ipynb', manifest)
        self.assertGreater(receipt['model_calls'], 0)
        self.assertIn('COMPLETED', accounting)

    def test_changed_or_missing_proof_refused(self):
        original = Path(os.environ['G2_HANDOFF_RETAINED'])
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)/'proof'
            shutil.copytree(original, root)
            manifest = json.loads((root/'proof_manifest.json').read_text())
            del manifest['evidence.ipynb']
            (root/'proof_manifest.json').write_text(json.dumps(manifest))
            with self.assertRaisesRegex(ValueError, 'required'):
                checked_proof(root, ROOT)
            shutil.copyfile(original/'proof_manifest.json', root/'proof_manifest.json')
            (root/'result/receipt.json').write_text('{}\n')
            with self.assertRaisesRegex(ValueError, 'artifact differs'):
                checked_proof(root, ROOT)


@unittest.skipUnless(os.environ.get('G2_HANDOFF_NATIVE_REPORT'), 'Needs actual native guard report')
class NativeProofTests(unittest.TestCase):
    def test_native_report_and_process_outcomes_preserved(self):
        _, lineage = checked_native_proof(os.environ['G2_HANDOFF_NATIVE_REPORT'], os.environ['G2_HANDOFF_NATIVE_ATTEMPT'], ROOT)
        self.assertEqual(lineage['report_job']['State'], 'COMPLETED')
        self.assertEqual(lineage['native_process_exit'], 0)
        self.assertGreater(lineage['guarded_requests'], 0)
        self.assertFalse(lineage['full_mission_accepted'])
        self.assertFalse(lineage['sealed_custody'])

    def test_unrelated_native_attempt_refused(self):
        with self.assertRaisesRegex(ValueError, 'another attempt'):
            checked_native_proof(os.environ['G2_HANDOFF_NATIVE_REPORT'], os.environ['G2_HANDOFF_RETAINED'], ROOT)

    def test_missing_changed_and_linked_report_refused(self):
        original = Path(os.environ['G2_HANDOFF_NATIVE_REPORT'])
        required = {'evidence.ipynb', 'verification.json'}
        for kind in ('missing', 'changed', 'linked'):
            with self.subTest(kind=kind), tempfile.TemporaryDirectory() as directory:
                root = Path(directory)/'proof'
                shutil.copytree(original, root)
                path = root/'proof_manifest.json'
                manifest = json.loads(path.read_text())
                if kind == 'missing':
                    del manifest['evidence.ipynb']
                    path.write_text(json.dumps(manifest))
                elif kind == 'changed':
                    (root/'verification.json').write_text('{}\n')
                else:
                    (root/'verification.json').unlink()
                    (root/'verification.json').symlink_to(original/'verification.json')
                with self.assertRaises(ValueError):
                    checked_manifest(root, required)
