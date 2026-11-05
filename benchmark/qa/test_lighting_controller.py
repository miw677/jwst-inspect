"""CPU-only routing checks; never prepare a shared bundle or submit a job."""
import ast
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

REPO = Path(__file__).resolve().parents[2]
NOTEBOOK = REPO / 'benchmark/notebooks/lighting_experiment_controller.ipynb'
CELLS = json.loads(NOTEBOOK.read_text())['cells']


class LightingControllerTests(unittest.TestCase):
    def test_setup_selects_existing_canonical_helper_from_repo_override(self):
        setup = next(''.join(c['source']) for c in CELLS
                     if c['cell_type'] == 'code' and 'PREPARE_SCRIPT =' in ''.join(c['source']))
        original_is_file = Path.is_file

        def available(path):
            # Only the workstation container is absent locally. All repository
            # paths must really exist, so routing to the removed helper fails.
            return str(path).startswith('/data/shared/containers/') or original_is_file(path)

        namespace = {}
        with patch.dict(os.environ, {'JWST_REPO': str(REPO)}), patch.object(Path, 'is_file', available):
            exec(compile(setup, str(NOTEBOOK), 'exec'), namespace)
        self.assertEqual(namespace['PREPARE_SCRIPT'],
                         REPO / 'benchmark/src/generation/prepare_group1_shared_run.py')
        self.assertTrue((REPO / 'benchmark/notebooks/archive/legacy/prepare_group1_shared_run.py').is_file())

    def test_result_lookup_matches_bundle_config_without_importing_factory(self):
        source = next(''.join(c['source']) for c in CELLS
                      if c['cell_type'] == 'code' and 'def find_datasets' in ''.join(c['source']))
        function = next(n for n in ast.parse(source).body
                        if isinstance(n, ast.FunctionDef) and n.name == 'find_datasets')
        namespace = {'Path': Path, 'json': json}
        exec(compile(ast.Module(body=[function], type_ignores=[]), str(NOTEBOOK), 'exec'), namespace)
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            config = base / 'bundle/group1_smoke.yaml'
            expected = []
            for name, input_config in [('one', str(config.resolve())),
                                       ('two', str(base / 'other/group1_smoke.yaml'))]:
                run = base / 'experiments' / name / 'runs/run_001'
                (run / 'dataset').mkdir(parents=True)
                (run / 'launch_result.json').write_text(json.dumps({'input_config': input_config, 'status': 'pass'}))
                if name == 'one': expected.append(run / 'dataset')
            lookup = namespace['find_datasets']
            self.assertEqual(lookup({'config': str(config)}, base / 'experiments'), expected)
            self.assertEqual(lookup({'config': str(base / 'unfinished.yaml')}, base / 'experiments'), [])
            private_run = config.parent / 'outputs/experiments/current/runs/run_002'
            (private_run / 'dataset').mkdir(parents=True)
            (private_run / 'launch_result.json').write_text(json.dumps({'input_config': str(config.resolve()), 'status': 'pass'}))
            self.assertEqual(lookup({'config': str(config)}), [private_run / 'dataset'])


if __name__ == '__main__':
    unittest.main()
