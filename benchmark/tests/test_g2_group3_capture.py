"""Check the receiving boundary against the actual Group 3 interface source."""
import ast
import json
import os
from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src/temporal'))
from group3_capture import SOURCE_CONFIG, audit_source, retain_file


class Group3SourceTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(os.environ.get('G2_GROUP3_SOURCE_ROOT', '/data/groups/autonomous/jwst_inspect'))
        self.config = json.loads(SOURCE_CONFIG.read_text())

    def test_reviewed_source_matches_and_does_not_claim_runtime(self):
        report = audit_source(self.root)
        self.assertEqual(report['verified_files'], len(self.config['files']))
        self.assertFalse(report['runtime_qualified'])
        self.assertFalse(report['runtime_executed'])

    def test_capture_and_flight_loop_have_the_required_real_entry_points(self):
        base = self.root / 'autonomous/src/jwst_code'
        tree = ast.parse((base / 'interface/group2/group2_capture.py').read_text())
        methods = {node.name: node for node in ast.walk(tree) if isinstance(node, ast.FunctionDef)}
        self.assertEqual({arg.arg for arg in methods['capture'].args.kwonlyargs},
                         {'episode', 'seed', 'step', 'dt_s', 'true_state', 'phase'})
        tree = ast.parse((base / 'autonomous/environment/inspection_environment.py').read_text())
        loop = next(node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == 'run_inspection')
        self.assertTrue({'on_step_start', 'on_step_end'} <= {arg.arg for arg in loop.args.kwonlyargs})

    def test_source_drift_and_escaped_source_are_refused(self):
        with tempfile.TemporaryDirectory() as temporary:
            changed = json.loads(SOURCE_CONFIG.read_text())
            first = next(iter(changed['files']))
            changed['files'][first] = '0' * 64
            path = Path(temporary) / 'config.json'
            path.write_text(json.dumps(changed))
            with self.assertRaisesRegex(ValueError, 'source changed'):
                audit_source(self.root, path)
            changed['files'] = {'../outside': '0' * 64}
            path.write_text(json.dumps(changed))
            with self.assertRaisesRegex(ValueError, 'source changed'):
                audit_source(self.root, path)

    def test_opaque_retention_is_atomic_and_rejects_changed_resume(self):
        with tempfile.TemporaryDirectory() as temporary:
            target = Path(temporary) / 'retained.json'
            retain_file(SOURCE_CONFIG, target)
            retain_file(SOURCE_CONFIG, target)
            self.assertEqual(target.read_bytes(), SOURCE_CONFIG.read_bytes())
            target.write_bytes(target.read_bytes() + b'\n')
            with self.assertRaisesRegex(ValueError, 'bytes changed'):
                retain_file(SOURCE_CONFIG, target)


if __name__ == '__main__':
    unittest.main()
