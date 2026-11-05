import contextlib
import importlib.util
import io
import json
from pathlib import Path
import tempfile
import unittest
from types import SimpleNamespace
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]

def load(name, path):
    spec = importlib.util.spec_from_file_location(name, ROOT / path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod

experiment = load('experiment_test', 'benchmark/src/generation/factory/experiment.py')
validator = load('sample_test', 'benchmark/src/validation/validate_group1_sample.py')

class SharedOutputTests(unittest.TestCase):
    def test_output_is_independent_and_prod_does_not_overwrite(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp).resolve()
            scene = root / 'scene.usda'; scene.write_text('#usda 1.0')
            cfg = {'project': {'root': str(root / 'source')}, 'scene': {'usd': str(scene)},
                   'randomization': {'seed': 50}, 'output': {'root': str(root / 'shared')}}
            config = SimpleNamespace(data=cfg, get=cfg.get)
            with contextlib.redirect_stdout(io.StringIO()):
                manager = experiment.ExperimentManager(config); manager.create_run()
            self.assertTrue(manager.run_dir.is_relative_to(root / 'shared/experiments'))
            self.assertEqual(Path(cfg['output']['directory']), manager.run_dir)
            cfg['output'].update(mode='prod', release_name='release_v1')
            with contextlib.redirect_stdout(io.StringIO()):
                first = experiment.ExperimentManager(config); first.prepare_experiment()
                with self.assertRaises(FileExistsError):
                    experiment.ExperimentManager(config).prepare_experiment()
            cfg['output']['release_name'] = '../escape'
            with self.assertRaises(ValueError): experiment.ExperimentManager(config)

    def test_validation_pass_and_corrupt_or_missing_artifacts_fail(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp).resolve()
            contract = root / 'contract.json'
            contract.write_text(json.dumps({'background_id': 0, 'classes': {'sunshield_membrane': {'id': 4}}}))
            for mode in ('rt', 'pt'):
                Image.fromarray(np.full((1024,1024,3), 100, np.uint8)).save(root / f'rgb_{mode}_0000.png')
            mask = np.full((1024,1024,4), 255, np.uint8)
            Image.fromarray(mask).save(root / 'semantic_segmentation_0000.png')
            mapping = {'classes': {'(255, 255, 255, 255)': {'class': 'sunshield_membrane'}, '(0, 0, 0, 255)': {'class': 'UNLABELLED'}}}
            sidecar = root / 'segmentation_classes_0000.json'
            sidecar.write_text(json.dumps(mapping))
            np.save(root / 'depth_0000.npy', np.full((1024,1024), 100, np.float32))
            for name in ('frame_0000.json', 'counterfactual_pair_0000.json'): (root / name).write_text('{}')
            (root / 'bbox_0000.json').write_text('{"data": [[1]]}')
            self.assertEqual(validator.validate(root, contract, 1)['status'], 'pass')
            mapping['classes']['(255, 255, 255, 255)']['class'] = 'UNLABELLED'
            sidecar.write_text(json.dumps(mapping))
            self.assertEqual(validator.validate(root, contract, 1)['status'], 'fail')
            mapping['classes']['(255, 255, 255, 255)']['class'] = 'sunshield_membrane'
            sidecar.write_text(json.dumps(mapping))
            np.save(root / 'depth_0000.npy', np.full((1024,1024), np.inf, np.float32))
            self.assertEqual(validator.validate(root, contract, 1)['status'], 'fail')
            (root / 'rgb_rt_0000.png').unlink()
            self.assertEqual(validator.validate(root, contract, 1)['status'], 'fail')
            self.assertEqual(validator.validate(root, contract, 30)['status'], 'fail')

if __name__ == '__main__': unittest.main()
