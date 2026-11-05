"""Run-root policy: private scratch and the team run tree are writable, published and sealed trees are not."""
import importlib.util
import os
from pathlib import Path
import tempfile
import unittest
from unittest import mock

spec = importlib.util.spec_from_file_location('run_roots_test', Path(__file__).resolve().parent / 'run_roots.py')
run_roots = importlib.util.module_from_spec(spec)
spec.loader.exec_module(run_roots)


class RunRootTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        base = Path(self.tmp.name).resolve()
        self.scratch = base / 'scratch' / 'member'
        self.team = base / 'groups' / 'benchmark'
        self.env = {
            'USER': 'member',
            'BENCHMARK_RUN_ROOTS': f'{base}/scratch/{{user}}:{self.team}/runs',
            'BENCHMARK_PROTECTED_ROOTS': f'{self.team}/source:{self.team}/records:{base}/shared',
        }

    def tearDown(self):
        self.tmp.cleanup()

    def refusal(self, path, **extra):
        with mock.patch.dict(os.environ, {**self.env, **extra}):
            return run_roots.refusal(path)

    def test_private_scratch_is_allowed(self):
        self.assertIsNone(self.refusal(self.scratch / 'benchmark/scene_check/attempt_01'))

    def test_team_run_tree_is_allowed(self):
        self.assertIsNone(self.refusal(self.team / 'runs/scene_check/attempt_01'))

    def test_sealed_records_are_refused(self):
        self.assertIn('protected root', self.refusal(self.team / 'records/b1_pilots/new'))

    def test_published_source_is_refused(self):
        self.assertIn('protected root', self.refusal(self.team / 'source/outputs'))

    def test_path_outside_every_root_is_refused(self):
        self.assertIn('outside the allowed run roots', self.refusal(self.team / 'notes'))

    def test_another_members_scratch_is_refused(self):
        self.assertIn('outside the allowed run roots', self.refusal(self.scratch.parent / 'teammate/run'))

    def test_knob_adds_a_root(self):
        extra = {'BENCHMARK_RUN_ROOTS': f'{self.env["BENCHMARK_RUN_ROOTS"]}:{self.team}/work'}
        self.assertIsNone(self.refusal(self.team / 'work/shared_branch/run_01', **extra))

    def test_protected_root_wins_over_an_allowed_parent(self):
        extra = {'BENCHMARK_RUN_ROOTS': str(self.team)}
        self.assertIn('protected root', self.refusal(self.team / 'records/x', **extra))
        self.assertIsNone(self.refusal(self.team / 'runs/x', **extra))


if __name__ == '__main__':
    unittest.main()
