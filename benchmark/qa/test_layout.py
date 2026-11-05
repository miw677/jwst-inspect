"""Relocation checks; run with python -m unittest discover -s benchmark/qa.

Requires PyYAML; no Isaac Sim, USD, Slurm job or shared filesystem writes.
"""
import importlib.util
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

REPO = Path(__file__).resolve().parents[2]
PREPARE = REPO / 'benchmark/src/generation/prepare_group1_shared_run.py'


class LayoutTests(unittest.TestCase):
    def test_bundle_is_self_contained_in_new_tree(self):
        spec = importlib.util.spec_from_file_location('layout_prepare', PREPARE)
        prepare = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(prepare)
        with tempfile.TemporaryDirectory() as tmp:
            bundle = Path(tmp)
            generation = prepare.snapshot_sources(REPO, bundle)
            source = bundle / 'source/benchmark'
            for relative in ('src/generation/factory/config.py',
                             'src/generation/generate_dataset.py',
                             'src/generation/run_shared_job.py',
                             'src/validation/validate_group1_sample.py',
                             'configs/jwst_advanced_engineering.yaml',
                             'sbatch/group1_review.sbatch'):
                self.assertTrue((source / relative).is_file(), relative)
            self.assertEqual(generation, source / 'src/generation')
            self.assertFalse((bundle / 'source/factory-advanced-engineering-baseline').exists())
            self.assertIn('source/benchmark/src/generation/run_shared_job.py',
                          (source / 'sbatch/group1_review.sbatch').read_text())
            # A bundle can be copied away from the checkout and still import its
            # own Factory without access to the old source directory.
            result = subprocess.run(
                [sys.executable, '-c',
                 'from factory.config import ExperimentConfig; '
                 'from factory.experiment import ExperimentManager; '
                 'import factory; print(factory.__file__)'],
                cwd=generation, text=True, capture_output=True, check=True)
            self.assertEqual(Path(result.stdout.strip()).resolve(),
                             (generation / 'factory/__init__.py').resolve())
            subprocess.run(['bash', '-n', str(source / 'sbatch/group1_review.sbatch')], check=True)

    def test_preparation_help_requires_no_usd_or_scene_access(self):
        result = subprocess.run([sys.executable, str(PREPARE), '--help'],
                                cwd=tempfile.gettempdir(), text=True,
                                capture_output=True, check=True)
        self.assertIn('--attempt', result.stdout)
        self.assertIn('--isaac-image', result.stdout)


if __name__ == '__main__':
    unittest.main()
