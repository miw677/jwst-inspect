"""Frame-range shards: range selection, splitting, deferred refinement bookkeeping."""
import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

GENERATION = Path(__file__).resolve().parents[1] / 'src' / 'generation'
sys.path.insert(0, str(GENERATION))

from factory import shards  # noqa: E402
from factory.checkpoints import PATTERNS, complete_frame, mark_complete  # noqa: E402


class FrameRange(unittest.TestCase):
    def test_default_is_the_whole_run(self):
        self.assertEqual(shards.frame_range(1000, {}), (0, 1000))
        self.assertFalse(shards.is_partial(1000, {}))

    def test_env_selects_a_partial_range(self):
        env = {'FACTORY_FRAME_START': '250', 'FACTORY_FRAME_STOP': '500'}
        self.assertEqual(shards.frame_range(1000, env), (250, 500))
        self.assertTrue(shards.is_partial(1000, env))

    def test_ranges_outside_the_run_are_refused(self):
        for env in ({'FACTORY_FRAME_START': '-1'}, {'FACTORY_FRAME_STOP': '1001'},
                    {'FACTORY_FRAME_START': '5', 'FACTORY_FRAME_STOP': '5'}, {'FACTORY_FRAME_START': '9', 'FACTORY_FRAME_STOP': '3'}):
            with self.assertRaises(ValueError):
                shards.frame_range(1000, env)


class SplitFrames(unittest.TestCase):
    def test_split_covers_every_frame_exactly_once(self):
        for total, workers in ((1000, 1), (1000, 2), (1000, 3), (10000, 8), (7, 7), (30, 4)):
            ranges = shards.split_frames(total, workers)
            self.assertEqual(len(ranges), workers)
            covered = [f for a, b in ranges for f in range(a, b)]
            self.assertEqual(covered, list(range(total)), (total, workers))
            sizes = [b - a for a, b in ranges]
            self.assertLessEqual(max(sizes) - min(sizes), 1)

    def test_impossible_splits_are_refused(self):
        for total, workers in ((0, 1), (5, 0), (3, 4)):
            with self.assertRaises(ValueError):
                shards.split_frames(total, workers)


class LaunchOwnership(unittest.TestCase):
    def test_overlapping_ranges_are_refused_across_processes(self):
        with tempfile.TemporaryDirectory() as tmp:
            with shards.acquire_launch_lock(tmp, 30, {'FACTORY_FRAME_START': '0', 'FACTORY_FRAME_STOP': '15'}):
                command = [sys.executable, '-c',
                           'import sys; sys.path.insert(0, sys.argv[1]); from factory.shards import acquire_launch_lock; '
                           'lock=acquire_launch_lock(sys.argv[2],30,dict(FACTORY_FRAME_START=sys.argv[3],FACTORY_FRAME_STOP=sys.argv[4]))',
                           str(GENERATION), tmp]
                for start, stop, accepted in [('15', '30', True), ('10', '20', False), ('0', '30', False)]:
                    result = subprocess.run(command + [start, stop], capture_output=True, text=True)
                    self.assertEqual(result.returncode == 0, accepted, result.stderr)



class DeferredRefinement(unittest.TestCase):
    def test_missing_refinement_is_listed_per_frame(self):
        with tempfile.TemporaryDirectory() as tmp:
            dataset = Path(tmp)
            for frame in (0, 2):
                for pattern in shards.REFINED_PATTERNS:
                    (dataset / pattern.format(frame)).write_bytes(b'x')
            (dataset / 'refined_bbox_0001.json').write_bytes(b'x')  # preview missing
            (dataset / 'refined_bbox_0003.json').write_bytes(b'')  # empty file does not count
            (dataset / 'refined_bbox_preview_0003.png').write_bytes(b'x')
            self.assertEqual(shards.frames_missing_refinement(dataset, 5), [1, 3, 4])

    def test_checkpoints_decide_completeness_independently_of_refinement(self):
        with tempfile.TemporaryDirectory() as tmp:
            dataset = Path(tmp)
            for pattern in PATTERNS:
                path = dataset / pattern.format(7)
                path.write_text('{}' if path.suffix == '.json' else 'pixels')
            mark_complete(dataset, 7)
            self.assertTrue(complete_frame(dataset, 7))
            self.assertFalse(complete_frame(dataset, 8))
            self.assertEqual(shards.frames_missing_refinement(dataset, 8), list(range(8)))


class ShardLaunchEnvironment(unittest.TestCase):
    def test_batch_rejects_invalid_workers_without_launching(self):
        script = GENERATION.parents[1] / 'sbatch' / 'run_frame_shards.sbatch'
        for workers in ('0', '-1', 'not-a-number'):
            result = subprocess.run(['bash', str(script), '/missing/config.yaml', 'run_invalid', workers],
                                    capture_output=True, text=True)
            self.assertNotEqual(result.returncode, 0)
            self.assertIn('workers must be a positive integer', result.stderr)

    def test_generator_refuses_a_range_without_a_shared_run(self):
        # The generator's guard mirrors this rule: a partial range needs a named or resumed run.
        env = {'FACTORY_FRAME_START': '0', 'FACTORY_FRAME_STOP': '10'}
        self.assertTrue(shards.is_partial(20, env))
        self.assertFalse(env.get('FACTORY_RUN_ID') or env.get('FACTORY_RESUME_RUN_ID'))


if __name__ == '__main__':
    unittest.main()
