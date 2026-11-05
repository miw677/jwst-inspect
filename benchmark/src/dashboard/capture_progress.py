"""Observe capture progress without terminating launchers or scheduler jobs."""
import contextlib
import json
import math
import os
from pathlib import Path
import signal
import socket
import subprocess
import time

PROGRESS_KEYS = {'state', 'status', 'phase', 'stage', 'step', 'steps', 'tick', 'frame_id',
                 'control_step', 'saved_rows', 'rendered', 'frames', 'records', 'valid',
                 'completed', 'completed_stages', 'progress', 'latest', 'episode',
                 'episode_id', 'count', 'error', 'children', 'slurm_state'}
DETACHED = []


def reap_detached():
    DETACHED[:] = [process for process in DETACHED if process.poll() is None]


def atomic(path, value):
    temporary = path.with_suffix('.tmp')
    with temporary.open('w') as stream:
        json.dump(value, stream, indent=2, allow_nan=False)
        stream.flush()
        os.fsync(stream.fileno())
    temporary.replace(path)


def read(path):
    try:
        value = json.loads(path.read_text())
        return value if isinstance(value, dict) else {}
    except (OSError, ValueError):
        return {}


def meaningful(value):
    if isinstance(value, dict):
        return {key: meaningful(item) for key, item in value.items() if key in PROGRESS_KEYS}
    if isinstance(value, list):
        return [meaningful(item) for item in value]
    return value


def process_identity(pid):
    result = {'pid': pid, 'host': socket.gethostname(), 'state': 'unknown'}
    try:
        fields = Path(f'/proc/{pid}/stat').read_text().rsplit(')', 1)[1].split()
        result.update(state=fields[0], parent_pid=int(fields[1]), process_group=int(fields[2]),
                      start_ticks=int(fields[19]), boot_id=Path('/proc/sys/kernel/random/boot_id').read_text().strip())
    except (OSError, ValueError, IndexError):
        pass
    return result


class LogProgress:
    def __init__(self):
        self.files = {}
        self.limit = int(os.environ.get('G2_CAPTURE_LOG_READ_BYTES', '262144'))
        if self.limit <= 0:
            raise ValueError('G2_CAPTURE_LOG_READ_BYTES must be positive')

    def observe(self, path):
        record = self.files.setdefault(str(path), {'offset': 0, 'pending': b'', 'last': None, 'changes': 0,
                                                   'skipping': False, 'unparsed_oversize_lines': 0})
        try:
            size = path.stat().st_size
            if size < record['offset']:
                record.update(offset=0, pending=b'')
            with path.open('rb') as stream:
                stream.seek(record['offset'])
                content = stream.read(self.limit)
                record['offset'] = stream.tell()
            if record['skipping']:
                boundary = content.find(b'\n')
                if boundary < 0:
                    content = b''
                else:
                    content = content[boundary+1:]
                    record['skipping'] = False
            lines = (record['pending'] + content).split(b'\n')
            record['pending'] = lines.pop()
            if len(record['pending']) > self.limit:
                record.update(pending=b'', skipping=True)
                record['unparsed_oversize_lines'] += 1
            for line in lines:
                if len(line) > self.limit:
                    record['unparsed_oversize_lines'] += 1
                    continue
                text = line.decode(errors='replace').strip()
                if not text:
                    continue
                try:
                    value = meaningful(json.loads(text))
                    token = json.dumps(value, sort_keys=True) if value else None
                except ValueError:
                    # Pretty-printed receipts and their changing timestamps are not work.
                    token = None if text[0] in '{}[]"' else text
                if token and token != record['last']:
                    record['last'] = token
                    record['changes'] += 1
            return {'changes': record['changes'], 'bytes': size, 'mtime': path.stat().st_mtime,
                    'unparsed_oversize_lines': record['unparsed_oversize_lines']}
        except OSError:
            return {'changes': record['changes'], 'bytes': 0, 'mtime': None}


def snapshot(folder, entry, logs):
    progress, tasks, log_state = {}, [], {}
    directories = []
    if entry['kind'] == 'flight':
        output = Path(entry['output'])
        frames = sorted((output/'group2/optionB/auto_capture').glob('*/episode_*/step_*/frame.json'))
        progress['frames'] = {str(path): path.stat().st_size for path in frames if path.is_file()}
        # Match the published TaskStorage flight layouts without importing frozen runtime code.
        patterns = ('scripted/*/*/*/comparison.json', 'bc/flights/*/*/*/comparison.json',
                    'ppo/flights/*/*/*/comparison.json', '*/comparison.json',
                    'headless/*/*/comparison.json', 'webrtc/*/*/comparison.json')
        for path in sorted({path for pattern in patterns for path in output.glob(pattern)}):
            record = read(path)
            for child in record.get('children', []):
                if isinstance(child, dict):
                    tasks.append({'task_id': record.get('id'), 'job_id': child.get('job_id'),
                                  'state': child.get('state'), 'slurm_state': child.get('slurm_state'), 'record': str(path)})
            directories.extend((path.parent, path.parent/'metrics', path.parent/'gpu'))
            progress[str(path)] = meaningful(record)
    else:
        for chunk in read(folder/'submission.json').get('chunks', []):
            for attempt in chunk.get('attempts', []):
                directories.append(Path(attempt['directory']))
                tasks.append({'task_id': attempt.get('id'), 'job_id': attempt.get('job_id'), 'record': str(folder/'submission.json')})
    for directory in [folder, *directories]:
        for name in ('progress.json', 'status.json'):
            path = directory/name
            if path.is_file():
                progress[str(path)] = meaningful(read(path))
        for name in ('telemetry.jsonl', 'telemetry.csv'):
            path = directory/name
            if path.is_file():
                progress[str(path)] = path.stat().st_size
        for name in ('run.log', 'worker.log', 'native.log', 'job.log'):
            path = directory/name
            if path.is_file():
                observed = logs.observe(path)
                log_state[str(path)] = observed
                progress[str(path)] = observed['changes']
    return {'progress': progress, 'tasks': tasks, 'logs': log_state}


def scheduler_probe(tasks):
    from .lighting_probe import command
    states = {}
    for job in sorted({str(row['job_id']) for row in tasks if row.get('job_id') is not None}):
        if not job.isdecimal():
            states[job] = {'state': 'UNKNOWN', 'reason': 'Not a numeric scheduler job ID'}
            continue
        try:
            state = command(['squeue', '-h', '-j', job, '-o', '%T'])
            if not state:
                state = command(['sacct', '-n', '-X', '-j', job, '--format=State', '--parsable2'])
            states[job] = {'state': state or 'UNKNOWN'}
        except (OSError, subprocess.SubprocessError) as error:
            states[job] = {'state': 'UNKNOWN', 'error': str(error)}
    return states


class ObservationStopped(ValueError):
    pass


@contextlib.contextmanager
def signals():
    def stop(number, frame):
        raise ObservationStopped(f'Client received {signal.Signals(number).name}')
    previous = {}
    try:
        for number in (signal.SIGINT, signal.SIGTERM, signal.SIGHUP):
            previous[number] = signal.signal(number, stop)
        yield
    finally:
        for number, handler in previous.items():
            signal.signal(number, handler)


def limits(args):
    stall = float(args.wait_timeout)
    poll = float(os.environ.get('G2_CAPTURE_POLL_S', '20'))
    deadline = float(getattr(args, 'client_deadline', 0))
    reason = str(getattr(args, 'deadline_reason', '') or '').strip()
    if not all(math.isfinite(value) and value > 0 for value in (stall, poll)):
        raise ValueError('Stall window and polling interval must be positive and finite')
    if not math.isfinite(deadline) or deadline < 0 or (deadline and not reason):
        raise ValueError('Client deadline must be nonnegative and needs --deadline-reason when enabled')
    return {'stall_s': stall, 'poll_s': poll, 'client_deadline_s': deadline, 'deadline_reason': reason}


def monitor(command, env, folder, entry, inspect, options, client_started):
    reap_detached()
    logs = LogProgress()
    process = None
    observed = {'progress': {}, 'tasks': [], 'logs': {}}
    last_progress = time.monotonic()
    last_progress_unix = time.time()
    fingerprint = None
    current = None
    with signals():
        try:
            if options['client_deadline_s'] and time.monotonic()-client_started >= options['client_deadline_s']:
                raise ObservationStopped('Overall client deadline reached: '+options['deadline_reason'])
            with (folder/'run.log').open('x') as log:
                process = subprocess.Popen(command, env=env, stdin=subprocess.DEVNULL, stdout=log,
                                           stderr=subprocess.STDOUT, start_new_session=True, close_fds=True)
                launcher = {'schema': 'g2_capture_launcher_v1', 'command': command, 'started': time.time(),
                            'process': process_identity(process.pid), 'limits': options}
                atomic(folder/'launcher.json', launcher)
                while True:
                    observed = snapshot(folder, entry, logs)
                    code = process.poll()
                    if code is not None:
                        if not (folder/'launcher-exit.json').exists():
                            atomic(folder/'launcher-exit.json', {'returncode': code, 'observed': time.time()})
                        if code:
                            raise ValueError(f'Submission/run failed; inspect {folder / "run.log"}. No retry or next seed submitted.')
                        current = inspect()
                        observed['progress']['outputs'] = meaningful(current)
                        if current['state'] == 'completed':
                            return current
                        if current['state'] not in ('running', 'running_or_unknown', 'queued'):
                            raise ValueError('Capture incomplete/uncertain; sequence stopped. Inspect status; do not resubmit.')
                    now = time.monotonic()
                    changed = json.dumps(observed['progress'], sort_keys=True)
                    if changed != fingerprint:
                        fingerprint, last_progress, last_progress_unix = changed, now, time.time()
                    deadline = options['client_deadline_s']
                    if deadline and now-client_started >= deadline:
                        raise ObservationStopped('Overall client deadline reached: '+options['deadline_reason'])
                    if now-last_progress >= options['stall_s']:
                        raise ObservationStopped('No meaningful progress within the configured stall window')
                    delay = min(options['poll_s'], options['stall_s']-(now-last_progress))
                    if deadline:
                        delay = min(delay, max(0, deadline-(now-client_started)))
                    time.sleep(delay)
        except BaseException as error:
            if process is not None and process.poll() is None:
                DETACHED.append(process)
            probe = {'process': process_identity(process.pid) if process else None, 'scheduler': 'not yet observed',
                     'last_progress_unix_s': last_progress_unix, 'progress_age_s': time.monotonic()-last_progress,
                     'observation': observed, 'launcher_returncode': process.poll() if process else None}
            receipt = {'schema': 'g2_capture_interruption_v1', 'outcome': 'UNKNOWN', 'reason': str(error),
                       'observed': time.time(), 'seed': entry['seed'], 'launcher': read(folder/'launcher.json'),
                       'probe': probe, 'automatic_termination': False, 'automatic_retry': False}
            atomic(folder/'interruption.json', receipt)
            try:
                probe['scheduler'] = scheduler_probe(observed['tasks'])
            except Exception as probe_error:
                probe['scheduler'] = {'outcome': 'UNKNOWN', 'error': str(probe_error)}
            atomic(folder/'interruption.json', receipt)
            print(json.dumps({'seed': entry['seed'], 'outcome': 'UNKNOWN', 'reason': str(error),
                              'probe': probe, 'receipt': str(folder/'interruption.json'), 'automatic_termination': False}), flush=True)
            raise


def reconciliation(folder, row):
    reap_detached()
    receipt = read(folder/'interruption.json')
    if not receipt:
        return row
    terminal = row.get('state') in ('completed', 'failed', 'cancelled')
    row['monitoring'] = {'interruption': receipt, 'reconciled': terminal,
                         'current_outcome': row.get('state') if terminal else 'UNKNOWN'}
    if row.get('state') == 'not_submitted' and (folder/'launcher.json').exists():
        row['state'] = 'running_or_unknown'
    return row
