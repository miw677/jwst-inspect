"""CPU coverage for the renderer wedge watchdog in run_shared_job; no GPU or Slurm."""
import importlib.util
import io
import os
import sys
import time
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location('run_shared_job', ROOT / 'src/generation/run_shared_job.py')
run_shared_job = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(run_shared_job)
PY = sys.executable
ENV = dict(os.environ)
FATAL = '[Fatal] [omni.rtx] Out of resource descriptors!'


class WatchdogTests(unittest.TestCase):
    def run_it(self, code, **kw):
        log = io.StringIO()
        started = time.time()
        rc, reason = run_shared_job.run_renderer([PY, '-u', '-c', code], ENV, log=log, **kw)
        return rc, reason, time.time() - started, log.getvalue()

    def test_clean_exit_is_not_a_wedge_and_output_is_forwarded(self):
        rc, reason, _, out = self.run_it('print("frame 1"); print("frame 2")')
        self.assertEqual((rc, reason), (0, None))
        self.assertIn('frame 2', out)

    def test_renderer_error_exit_is_reported_not_relabelled(self):
        rc, reason, _, _ = self.run_it('import sys; print("boom"); sys.exit(3)')
        self.assertEqual((rc, reason), (3, None))

    def test_fatal_line_kills_a_process_that_would_never_exit(self):
        rc, reason, elapsed, out = self.run_it(
            f'import time; print("{FATAL}"); time.sleep(120)', stall_seconds=60)
        self.assertIn('fatal renderer line', reason)
        self.assertNotEqual(rc, 0)
        self.assertLess(elapsed, 30)
        self.assertIn(FATAL, out)

    def test_silence_is_a_wedge(self):
        rc, reason, elapsed, _ = self.run_it('import time; time.sleep(120)', stall_seconds=1)
        self.assertIn('no renderer output', reason)
        self.assertNotEqual(rc, 0)
        self.assertLess(elapsed, 30)

    def test_slow_but_talking_renderer_is_left_alone(self):
        rc, reason, _, out = self.run_it(
            'import time\nfor i in range(3):\n    print("frame", i); time.sleep(0.5)', stall_seconds=2)
        self.assertEqual((rc, reason), (0, None))
        self.assertIn('frame 2', out)

    def test_pattern_is_configurable(self):
        rc, reason, _, _ = self.run_it(
            'import time; print("custom failure marker"); time.sleep(120)',
            fatal_patterns=['custom failure marker'], stall_seconds=60)
        self.assertIn('custom failure marker', reason)

    def test_wedge_exit_code_is_tempfail(self):
        self.assertEqual(run_shared_job.WEDGE_EXIT, 75)

    def test_wedge_temps_are_quarantined_and_payload_left_alone(self):
        import tempfile
        with tempfile.TemporaryDirectory() as tmp:
            run = Path(tmp)
            (run / 'dataset').mkdir()
            (run / 'dataset/rgb_rt_00161_LdrColor.png').write_bytes(b'x')
            (run / 'dataset/rgb_rt_0015.png').write_bytes(b'y')
            moved = run_shared_job.quarantine_wedge_temps(run)
            self.assertEqual([m.name for m in moved], ['rgb_rt_00161_LdrColor.png'])
            self.assertTrue((run / '_stray_wedge_artifacts/rgb_rt_00161_LdrColor.png').is_file())
            self.assertTrue((run / 'dataset/rgb_rt_0015.png').is_file())
            self.assertEqual(run_shared_job.quarantine_wedge_temps(run), [])

    def test_shard_cleanup_preserves_other_shards_capture_files(self):
        import tempfile
        with tempfile.TemporaryDirectory() as tmp:
            run = Path(tmp)
            (run / 'dataset').mkdir()
            for name in ('rgb_rt_00161_LdrColor.png', 'rgb_pt_00041_LdrColor.png'):
                (run / 'dataset' / name).write_bytes(b'capture')
            moved = run_shared_job.quarantine_wedge_temps(run, range(15, 30))
            self.assertEqual([p.name for p in moved], ['rgb_rt_00161_LdrColor.png'])
            self.assertTrue((run / 'dataset/rgb_pt_00041_LdrColor.png').is_file())


if __name__ == '__main__':
    unittest.main()
