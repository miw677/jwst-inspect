"""Exercise observation limits with inert local processes, never capture or scheduler jobs."""
import argparse
import contextlib
import fcntl
import getpass
import io
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import tempfile
import time
import unittest
from unittest.mock import patch
from PIL import Image
from dashboard.capture_cli import run, report
from dashboard.capture_progress import LogProgress, ObservationStopped, limits, scheduler_probe, snapshot
from dashboard.config import ROOT, digest

WORKER = '''import json,time
from pathlib import Path
b=Path(__file__).resolve().parent;c=json.loads((b/'settings.json').read_text())
for tick in range(c['ticks']):
 if c['mode']=='quiet' and tick:
  time.sleep(c['interval']);continue
 row={'state':'running','updated_at':time.time(),'elapsed':time.monotonic()}
 if c['mode']=='progress':row['step']=tick
 (b/'progress.json').write_text(json.dumps(row))
 print(json.dumps(row),flush=True)
 time.sleep(c['interval'])
(b/'worker-done.json').write_text(json.dumps({'complete':True}))
'''

LAUNCHER = '''import json,os,subprocess,sys
from pathlib import Path
b=Path(__file__).resolve().parent
assert sys.argv[1:]==['--submit','--managed']
(b/'submitted.json').write_text(json.dumps({'synthetic':True,'pid':os.getpid()}))
r=subprocess.run([sys.executable,'-u',str(b/'inert_worker.py')])
(b/'exit.json').write_text(json.dumps({'returncode':r.returncode,'synthetic':True}))
raise SystemExit(r.returncode)
'''


class CaptureProgress(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.plans = []
        self.addCleanup(self.tmp.cleanup)
        self.addCleanup(self.finish_launchers)
        self.env = patch.dict(os.environ, {'G2_CAPTURE_POLL_S': '0.02', 'PYTHONDONTWRITEBYTECODE': '1'})
        self.env.start()
        self.addCleanup(self.env.stop)

    def finish_launchers(self):
        for root, manifest in self.plans:
            for entry in manifest['entries']:
                folder = root/entry['folder']
                launcher = folder/'launcher.json'
                if not launcher.exists():
                    continue
                pid = json.loads(launcher.read_text())['process']['pid']
                while not (folder/'exit.json').exists():
                    time.sleep(0.02)
                try:
                    os.waitpid(pid, 0)
                except ChildProcessError:
                    pass

    def plan(self, mode='progress', ticks=12, interval=0.03, seeds=(50,)):
        root = self.root/f'plan-{len(self.plans)}'
        root.mkdir()
        output = root/'output'
        frame = output/'group2/optionB/auto_capture/fixture/episode_0/step_00000000'
        frame.mkdir(parents=True)
        for name in ('rgb_rt.png', 'rgb_pt.png', 'semantic_segmentation.png', 'component_ids.png'):
            Image.new('RGB', (2, 2)).save(frame/name)
        for name in ('class_mapping.json', 'component_labels.json'):
            (frame/name).write_text('{}')
        (frame/'frame.json').write_text(json.dumps({'frame_id': 0, 'control_step': 0, 'resolution': [2, 2],
                                                  'freeze_check': 'passed', 'semantic_gt_verified': True}))
        entries = []
        for seed in seeds:
            folder = root/f'seed-{seed}'
            folder.mkdir()
            prepared = {'python': sys.executable, 'requested_captures': 1, 'controls': {'resolution': [2, 2], 'renderers': ['rt', 'pt']}}
            (folder/'flight.json').write_text(json.dumps(prepared))
            (folder/'settings.json').write_text(json.dumps({'mode': mode, 'ticks': ticks, 'interval': interval, 'synthetic': True}))
            (folder/'submit.py').write_text(LAUNCHER)
            (folder/'inert_worker.py').write_text(WORKER)
            entries.append({'kind': 'flight', 'seed': seed, 'folder': folder.name, 'output': str(output),
                            'pins': {name: digest(folder/name) for name in ('flight.json', 'settings.json', 'submit.py', 'inert_worker.py')}})
        manifest = {'schema': 'g2_agent_campaign_v1', 'owner': getpass.getuser(), 'uid': os.getuid(),
                    'repo': str(ROOT.parent), 'entries': entries,
                    'code_pins': {str(path.relative_to(ROOT.parent)): digest(path) for path in
                                  (ROOT/'src/dashboard/capture_cli.py', ROOT/'src/dashboard/capture_progress.py')}}
        (root/'plan.json').write_text(json.dumps(manifest))
        self.plans.append((root, manifest))
        return root, manifest

    def execute(self, root, manifest, **values):
        options = dict(wait_timeout=0.15, client_deadline=0, deadline_reason='')
        options.update(values)
        with contextlib.redirect_stdout(io.StringIO()):
            return run(argparse.Namespace(**options), root, manifest)

    def test_progress_past_old_limit_and_duplicate_refusal(self):
        root, manifest = self.plan()
        started = time.monotonic()
        self.assertTrue(self.execute(root, manifest)['complete'])
        self.assertGreater(time.monotonic()-started, 0.15)
        self.assertFalse((root/'seed-50/interruption.json').exists())
        before = digest(root/'seed-50/run.log')
        with self.assertRaises(FileExistsError):
            self.execute(root, manifest)
        self.assertEqual(digest(root/'seed-50/run.log'), before)

    def test_fast_completion(self):
        root, manifest = self.plan(ticks=1)
        self.assertTrue(self.execute(root, manifest)['complete'])
        self.assertEqual(json.loads((root/'seed-50/launcher-exit.json').read_text())['returncode'], 0)

    def test_silent_stall_returns_unknown_without_terminating(self):
        root, manifest = self.plan(mode='quiet', ticks=20)
        with self.assertRaisesRegex(ObservationStopped, 'No meaningful progress'):
            self.execute(root, manifest)
        receipt = json.loads((root/'seed-50/interruption.json').read_text())
        self.assertEqual(receipt['outcome'], 'UNKNOWN')
        self.assertIsNone(receipt['probe']['launcher_returncode'])
        self.assertFalse((root/'seed-50/worker-done.json').exists())
        self.finish_launchers()
        self.assertTrue(report(root, manifest)['complete'])

    def test_timestamp_churn_stalls_without_killing_and_reconciles(self):
        root, manifest = self.plan(mode='timestamps', ticks=30, seeds=(50, 51))
        with self.assertRaisesRegex(ObservationStopped, 'No meaningful progress'):
            self.execute(root, manifest)
        folder = root/'seed-50'
        receipt = json.loads((folder/'interruption.json').read_text())
        self.assertEqual(receipt['outcome'], 'UNKNOWN')
        self.assertFalse(receipt['automatic_termination'])
        self.assertIsNone(receipt['probe']['launcher_returncode'])
        self.assertIn('start_ticks', receipt['launcher']['process'])
        self.assertGreater(receipt['probe']['progress_age_s'], 0.14)
        self.assertFalse((root/'seed-51/run.log').exists())
        with (root/'run.lock').open('a') as lock:
            fcntl.flock(lock, fcntl.LOCK_EX|fcntl.LOCK_NB)
        self.assertEqual(report(root, manifest)['runs'][0]['monitoring']['current_outcome'], 'UNKNOWN')
        before = digest(folder/'interruption.json')
        self.finish_launchers()
        later = report(root, manifest)['runs'][0]
        self.assertEqual(later['state'], 'completed')
        self.assertTrue(later['monitoring']['reconciled'])
        self.assertEqual(digest(folder/'interruption.json'), before)

    def test_client_deadline_detaches_progressing_launcher(self):
        root, manifest = self.plan(ticks=30)
        with self.assertRaisesRegex(ObservationStopped, 'Overall client deadline'):
            self.execute(root, manifest, wait_timeout=1, client_deadline=0.15, deadline_reason='inert test client constraint')
        receipt = json.loads((root/'seed-50/interruption.json').read_text())
        self.assertLess(receipt['probe']['progress_age_s'], 0.1)
        self.assertIsNone(receipt['probe']['launcher_returncode'])
        self.finish_launchers()
        self.assertTrue(report(root, manifest)['complete'])

    def test_signal_stops_only_client_and_preserves_receipt(self):
        root, manifest = self.plan(ticks=40)
        env = dict(os.environ, PYTHONPATH=str(ROOT/'src'))
        command = [sys.executable, '-m', 'dashboard.capture_cli', 'run', '--directory', str(root), '--wait-timeout', '1']
        client = subprocess.Popen(command, env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
        while not (root/'seed-50/launcher.json').exists() and client.poll() is None:
            time.sleep(0.02)
        client.send_signal(signal.SIGTERM)
        stdout, stderr = client.communicate()
        self.assertEqual(client.returncode, 1, (stdout, stderr))
        receipt = json.loads((root/'seed-50/interruption.json').read_text())
        self.assertIn('SIGTERM', receipt['reason'])
        self.assertEqual(receipt['outcome'], 'UNKNOWN')
        self.finish_launchers()
        self.assertTrue(report(root, manifest)['complete'])

    def test_probe_failure_keeps_durable_unknown_receipt(self):
        root, manifest = self.plan(mode='timestamps', ticks=15)
        with patch('dashboard.capture_progress.scheduler_probe', side_effect=ValueError('synthetic probe failure')):
            with self.assertRaises(ObservationStopped):
                self.execute(root, manifest)
        receipt = json.loads((root/'seed-50/interruption.json').read_text())
        self.assertEqual(receipt['outcome'], 'UNKNOWN')
        self.assertIn('synthetic probe failure', receipt['probe']['scheduler']['error'])

    def test_supported_native_layouts_and_job_identity(self):
        root, manifest = self.plan()
        for prefix in ('scripted/cli/webrtc', 'bc/flights/cli/webrtc', 'ppo/flights/cli/headless'):
            folder = root/'output'/prefix/'fixture'
            folder.mkdir(parents=True)
            (folder/'comparison.json').write_text(json.dumps({'id': prefix, 'children': [{'job_id': '123', 'state': 'running'}]}))
            (folder/'worker.log').write_text('Native worker started\n')
        value = snapshot(root/'seed-50', manifest['entries'][0], LogProgress())
        self.assertEqual(len(value['tasks']), 3)
        self.assertEqual(sum(name.endswith('worker.log') for name in value['logs']), 3)
        with patch('dashboard.lighting_probe.command', return_value='RUNNING') as query:
            self.assertEqual(scheduler_probe(value['tasks']), {'123': {'state': 'RUNNING'}})
            query.assert_called_once_with(['squeue', '-h', '-j', '123', '-o', '%T'])

    def test_poll_receipt_timestamps_and_large_lines_are_not_progress(self):
        log = self.root/'log'
        with patch.dict(os.environ, {'G2_CAPTURE_LOG_READ_BYTES': '128'}):
            tracker = LogProgress()
        for stamp in (1, 2):
            with log.open('a') as stream:
                stream.write(json.dumps({'state': 'running', 'updated_at': stamp, 'elapsed': stamp})+'\n')
            observed = tracker.observe(log)
            self.assertEqual(observed['changes'], 1)
        with log.open('a') as stream:
            stream.write('x'*500)
        for _ in range(5):
            observed = tracker.observe(log)
        self.assertEqual(observed['changes'], 1)
        self.assertEqual(observed['unparsed_oversize_lines'], 1)
        self.assertLessEqual(len(tracker.files[str(log)]['pending']), 128)

    def test_limits_reject_invalid_or_unexplained_deadlines(self):
        for values in ({'wait_timeout': 0}, {'wait_timeout': float('nan')}, {'client_deadline': 1}):
            args = {'wait_timeout': 1, 'client_deadline': 0, 'deadline_reason': ''}
            args.update(values)
            with self.assertRaises(ValueError):
                limits(argparse.Namespace(**args))
