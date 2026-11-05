"""Exercise real collector pauses inside an explicitly selected diagnostic run."""
import json
import ctypes
import hashlib
import math
import os
from pathlib import Path
import signal
import sys
import threading
import time


class Pidfd:
    """Call named libc pidfd APIs without relying on optional Python bindings."""

    def __init__(self):
        self.library = ctypes.CDLL(None, use_errno=True)
        self.opened, self.sent = self.library.pidfd_open, self.library.pidfd_send_signal
        self.opened.argtypes, self.opened.restype = (ctypes.c_int, ctypes.c_uint), ctypes.c_int
        self.sent.argtypes, self.sent.restype = (ctypes.c_int, ctypes.c_int, ctypes.c_void_p, ctypes.c_uint), ctypes.c_int
        version = self.library.gnu_get_libc_version
        version.argtypes, version.restype = (), ctypes.c_char_p
        self.version = version().decode()

    def call(self, function, *arguments):
        result = function(*arguments)
        if result < 0:
            code = ctypes.get_errno()
            raise OSError(code, os.strerror(code))
        return result

    def open(self, pid):
        return self.call(self.opened, pid, 0)

    def send(self, descriptor, signum):
        return self.call(self.sent, descriptor, signum, None, 0)

    def selfcheck(self):
        """Verify actual descriptor and permission support without delivering a signal."""
        descriptor = self.open(os.getpid())
        try:
            result = self.send(descriptor, 0)
        finally:
            os.close(descriptor)
        return {'libc_version':self.version, 'pid':os.getpid(), 'pidfd_open':True,
                'signal_zero_returncode':result, 'signal_delivered':False, 'descriptor_closed':True}


def process_identity(pid):
    """Read live ownership without retaining unrelated process environment values."""
    root = Path('/proc')/str(pid)
    fields = (root/'stat').read_text().rsplit(')', 1)[1].split()
    environment = dict(item.split(b'=', 1) for item in (root/'environ').read_bytes().split(b'\0') if b'=' in item)
    return {'pid':pid, 'state':fields[0], 'parent_pid':int(fields[1]), 'start_ticks':int(fields[19]), 'uid':root.stat().st_uid,
            'job':os.fsdecode(environment.get(b'SLURM_JOB_ID', b'')),
            'command':[os.fsdecode(item) for item in (root/'cmdline').read_bytes().split(b'\0') if item]}


class Intervention:
    """Pause only the verified collector owned by this diagnostic capture."""

    def __init__(self, native, *, mode='legacy'):
        self.native = Path(native)
        if mode not in ('legacy', 'independent_normal', 'independent_fault'):
            raise ValueError('Unknown native sampler intervention mode')
        self.mode = mode
        self.role = os.environ.get('G2_NATIVE_ARM', 'healthy_control')
        self.stop = threading.Event()
        self.error = None
        self.bound = None
        self.poll = float(os.environ.get('G2_SAMPLER_TEST_POLL_S', '0.2'))
        self.decisions = int(os.environ.get('G2_SAMPLER_TEST_DECISIONS', '5'))
        self.factor = float(os.environ.get('G2_SAMPLER_TEST_PAUSE_FACTOR', '2'))
        if not math.isfinite(self.poll) or not math.isfinite(self.factor) or self.poll <= 0 or self.decisions <= 0 or self.factor <= 1:
            raise ValueError('Invalid native sampler diagnostic settings')
        path = self.native.parent/'sampler-intervention-capability.json'
        if not self.native.parent.is_dir() or path.exists():
            raise ValueError('Diagnostic capability requires an existing fresh output directory')
        capability = {'schema':'g2_sampler_intervention_capability_v1', 'backend':'named_libc_pidfd',
            'python':{'executable':sys.executable, 'version':sys.version}, 'start_ns':time.monotonic_ns(),
            'expected_owner':{'uid':os.getuid(), 'job':os.environ['SLURM_JOB_ID'], 'notebook_pid':os.getpid()},
            'implementation_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(), 'passed':False}
        try:
            self.pidfd = Pidfd()
            capability.update(self.pidfd.selfcheck(), passed=True)
        except BaseException as error:
            capability['failure'] = {'type':type(error).__name__, 'message':str(error)}
            raise
        finally:
            capability['end_ns'] = time.monotonic_ns()
            temporary = path.with_suffix('.tmp')
            with temporary.open('x') as stream:
                stream.write(json.dumps(capability)+'\n')
            temporary.replace(path)
            self.capability = {'path':str(path), 'sha256':hashlib.sha256(path.read_bytes()).hexdigest()}
        self.event('capability_verified')
        print(f'Native sampler intervention capability backend={capability["backend"]} libc={capability["libc_version"]} passed={capability["passed"]} path={path}', flush=True)
        self.thread = threading.Thread(target=self.run, daemon=True)
        self.thread.start()

    def event(self, kind, **details):
        """Retain interventions before signalling and after cleanup."""
        with (self.native.parent/'sampler-intervention-events.jsonl').open('a') as stream:
            stream.write(json.dumps({'event':kind, 'monotonic_ns':time.monotonic_ns(), 'capability':self.capability, **details})+'\n')
            stream.flush()

    def verify(self, live):
        """Bind the live collector to this run, native process and sampler."""
        root = self.native/'process-activity'
        paths = (root/'identity.json', root/'stream-live.json', self.native/'started.json')
        raw = [path.read_bytes() for path in paths]
        identity, current, device = map(json.loads, raw)
        job = os.environ['SLURM_JOB_ID']
        if current != live or live['owner_pid'] != identity['parent_pid'] or identity['job'] != job or device['job_id'] != job or device['gpu_uuid'] != identity['uuid']:
            raise ValueError('Diagnostic collector metadata differs from this native run')
        collector = process_identity(live['pid'])
        sampler = process_identity(collector['parent_pid'])
        native = process_identity(live['owner_pid'])
        expected = ['pmon', '-i', identity['uuid'], '-s', 'um', '-d', str(identity['cadence_s']), '-o', 'T']
        command = collector['command']
        if not command or Path(command[0]).name != 'nvidia-smi' or command[1:] != expected:
            raise ValueError('Diagnostic target is not the bound native pmon collector')
        source = Path(__file__).resolve().parents[1]/'temporal/native_process_activity.py'
        if sampler['command'][1:] != ['-B', str(source), '--uuid', identity['uuid'], '--parent', str(native['pid']), '--output', str(root)]:
            raise ValueError('Diagnostic collector parent is not the bound native sampler')
        owners = (collector, sampler, native)
        if sampler['parent_pid'] != native['pid'] or any(row['uid'] != os.getuid() or row['job'] != job for row in owners):
            raise ValueError('Diagnostic collector process ownership differs from this job')
        bound = [(row['pid'], row['start_ticks']) for row in owners]
        if self.bound is not None and self.bound != bound:
            raise ValueError('Diagnostic collector or native owner changed between interventions')
        self.bound = bound
        return {'processes':list(owners), 'uuid':identity['uuid'], 'job':job,
                'sources':{str(path):hashlib.sha256(data).hexdigest() for path, data in zip(paths, raw, strict=True)}}

    def run(self):
        try:
            if self.mode != 'legacy':
                self.independent_run()
                return
            live = self.native/'process-activity/stream-live.json'
            spans = self.native/'healthy_control/factorial-activity/spans.jsonl'
            completed = 0
            for phase in ('recoverable_pause', 'persistent_stall'):
                while not self.stop.wait(self.poll):
                    if live.exists() and spans.exists():
                        count = sum(json.loads(line)['status'] == 'completed' for line in spans.read_text().splitlines())
                        if count >= completed + self.decisions:
                            break
                else:
                    return
                identity = json.loads(live.read_text())
                pid = identity['pid']
                short = identity['coverage_gap_s']*self.factor
                if not math.isfinite(short) or not math.isfinite(identity['stall_s']) or not identity['coverage_gap_s'] < short < identity['stall_s']:
                    raise ValueError('Recoverable diagnostic pause must exceed coverage gap and remain below the fatal stall')
                duration = short if phase == 'recoverable_pause' else identity['stall_s']+short
                descriptor = self.pidfd.open(pid)
                try:
                    ownership = self.verify(identity)
                    row = {'phase':phase, 'pid':pid, 'command':ownership['processes'][0]['command'], 'start_ns':time.monotonic_ns(), 'pause_s':duration, 'callbacks_before':count, 'ownership':ownership}
                    self.event('pause_requested', **row)
                    print(f'Native sampler intervention phase={phase} pid={pid} pause_s={duration}', flush=True)
                    self.pidfd.send(descriptor, signal.SIGSTOP)
                    try:
                        self.stop.wait(duration)
                    finally:
                        self.pidfd.send(descriptor, signal.SIGCONT)
                        row['end_ns'] = time.monotonic_ns()
                        self.event('collector_resumed', phase=phase, pid=pid)
                finally:
                    os.close(descriptor)
                with (self.native.parent/'sampler-intervention.jsonl').open('a') as stream:
                    stream.write(json.dumps(row)+'\n')
                completed = sum(json.loads(line)['status'] == 'completed' for line in spans.read_text().splitlines())
        except BaseException as error:
            self.error = {'type':type(error).__name__, 'message':str(error)}
            self.event('intervention_failed', failure=self.error)

    def callbacks(self):
        """Read only complete flushed callback records during a live append."""
        path = self.native/self.role/'factorial-activity/spans.jsonl'
        if not path.exists():
            return []
        return [json.loads(line) for line in path.read_text().splitlines(keepends=True) if line.endswith('\n')]

    def pause(self, phase, target, duration, live, policy, count):
        """Suspend a verified process and resume it before closing its bound descriptor."""
        ownership = self.verify(live)
        process = ownership['processes'][0 if target == 'pmon' else 1]
        descriptor = self.pidfd.open(process['pid'])
        row = {'phase':phase, 'target':target, 'pid':process['pid'], 'pause_s':duration,
               'callbacks_before':count, 'ownership':ownership, 'policy':policy,
               'requested_ns':time.monotonic_ns(), 'mode':self.mode, 'stop_confirmed':False}
        self.event('pause_requested', **row)
        stopped = False
        try:
            current = process_identity(process['pid'])
            if (current['pid'], current['start_ticks']) != (process['pid'], process['start_ticks']):
                raise ValueError('Diagnostic process changed before suspension')
            self.pidfd.send(descriptor, signal.SIGSTOP)
            stopped = True
            while True:
                current = process_identity(process['pid'])
                if current['state'] in ('T', 't'):
                    break
                if self.stop.wait(self.poll) or (time.monotonic_ns()-row['requested_ns'])/1e9 > policy['collector_gap_limit_s']:
                    raise RuntimeError('Diagnostic suspension was not confirmed within the collector window')
            row.update(start_ns=time.monotonic_ns(), stop_confirmed=True, stopped_identity=current)
            self.event('process_stopped', **row)
            print(f'Native independent sampler intervention phase={phase} target={target} pid={process["pid"]} pause_s={duration}', flush=True)
            self.stop.wait(duration)
        finally:
            try:
                if stopped:
                    row['end_ns'] = time.monotonic_ns()
                    self.pidfd.send(descriptor, signal.SIGCONT)
                    self.event('collector_resumed', phase=phase, target=target, pid=process['pid'])
            finally:
                os.close(descriptor)
                row['descriptor_closed'] = True
                with (self.native.parent/'sampler-intervention.jsonl').open('a') as stream:
                    stream.write(json.dumps(row)+'\n')
                    stream.flush()

    def independent_run(self):
        """Prove live NVML independence before testing the owner's heartbeat refusal."""
        from native_nvml_policy import recorded
        warmup = float(os.environ.get('GPU_PREFLIGHT_WARMUP_S', '60'))
        if not math.isfinite(warmup) or warmup < 0:
            raise ValueError('Independent sampler warmup must be finite and nonnegative')
        root = self.native/'process-activity'
        live = root/'stream-live.json'
        completed = 0
        phases = ('independent_pmon_pause',) if self.mode == 'independent_normal' else ('independent_pmon_pause', 'sampler_heartbeat_gap')
        for phase in phases:
            while not self.stop.wait(self.poll):
                spans = self.callbacks()
                count = sum(row['status'] == 'completed' for row in spans)
                if live.exists() and spans and count >= completed+self.decisions and time.monotonic_ns() >= spans[0]['start_ns']+warmup*1e9:
                    break
            else:
                return
            identity = json.loads(live.read_text())
            policy = recorded(json.loads((root/'identity.json').read_text()))
            gap, stall = policy['collector_gap_limit_s'], identity['stall_s']
            if not gap < stall:
                raise ValueError('Independent diagnostic needs a pmon liveness window longer than NVML coverage')
            pause = (gap+stall)/2 if phase == 'independent_pmon_pause' else gap*self.factor
            target = 'pmon' if phase == 'independent_pmon_pause' else 'sampler'
            self.pause(phase, target, pause, identity, policy, count)
            completed = sum(row['status'] == 'completed' for row in self.callbacks())

    def close(self):
        self.stop.set()
        self.thread.join()
        if self.error:
            raise RuntimeError(f'Native sampler intervention failed: {self.error}')
