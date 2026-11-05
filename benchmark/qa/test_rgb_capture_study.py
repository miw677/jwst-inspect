"""Check explicit fatal handling without launching a real scheduler job."""
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

PATH = Path(__file__).resolve().parents[1] / 'src/experiments/rgb_capture_study.py'
SPEC = importlib.util.spec_from_file_location('rgb_capture_study', PATH)
MODULE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(MODULE)


class CaptureStudyTests(unittest.TestCase):
    def test_fatal_renderer_is_recorded_and_cancelled_once(self):
        with tempfile.TemporaryDirectory() as directory:
            log = Path(directory) / 'render.log'
            log.write_text('[Fatal] [omni.rtx] Out of resource descriptors!')
            states = ['RUNNING\n', '', '7|CANCELLED by 1011|0:0|00:03:00\n']
            with patch.object(MODULE.subprocess, 'check_output', side_effect=states), \
                 patch.object(MODULE.subprocess, 'run') as cancel, patch.object(MODULE.time, 'sleep'):
                result = MODULE.wait_job('7', log, 0)
            cancel.assert_called_once_with(['scancel', '7'], check=True)
            self.assertIn('CANCELLED', result)
            self.assertEqual(json.loads((Path(directory) / 'renderer_incident.json').read_text())['job_id'], '7')

    def test_slow_job_without_fatal_is_not_cancelled(self):
        with tempfile.TemporaryDirectory() as directory:
            log = Path(directory) / 'render.log'
            log.write_text('Rendering frame')
            states = ['RUNNING\n', '', '7|COMPLETED|0:0|00:03:00\n']
            with patch.object(MODULE.subprocess, 'check_output', side_effect=states), \
                 patch.object(MODULE.subprocess, 'run') as cancel, patch.object(MODULE.time, 'sleep'):
                MODULE.wait_job('7', log, 0)
            cancel.assert_not_called()


if __name__ == '__main__':
    unittest.main()
