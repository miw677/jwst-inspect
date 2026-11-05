"""Record native-PID activity independently of renderer and model execution."""
import argparse
import csv
import hashlib
import json
import math
import os
from pathlib import Path
import signal
import statistics
import subprocess
import sys
import time

_active = None


def check_active(boundary, *, role=None):
    """Refuse another native callback after the bound sampler exits."""
    if _active is None:
        raise RuntimeError('Native callback has no active process sampler')
    _active.check(boundary, role=role)


def close_active(role):
    """Close an actual native arm's live monitoring interval."""
    if _active is not None:
        _active.close_phase(role)


def digest(path):
    """Hash sampler records without importing the native audit environment."""
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


class ProcessActivity:
    """Start sampling before native startup and preserve partial evidence on failure."""

    def __init__(self, uuid, root):
        self.uuid, self.root = uuid, Path(root)/'process-activity'
        self.windows = []
        self.warmup = float(os.environ.get('GPU_PREFLIGHT_WARMUP_S', '60'))
        if not math.isfinite(self.warmup) or self.warmup < 0:
            raise ValueError('Native live monitoring warmup must be finite and nonnegative')

    def __enter__(self):
        global _active
        if _active is not None:
            raise RuntimeError('Native process sampler already active')
        self.process = subprocess.Popen([sys.executable, '-B', __file__, '--uuid', self.uuid,
            '--parent', str(os.getpid()), '--output', str(self.root)], stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True)
        ready = self.process.stdout.readline()
        if not ready or not json.loads(ready).get('ready'):
            self.process.communicate()
            raise RuntimeError(f'Native process activity did not start: {ready}')
        self.identity = json.loads((self.root/'identity.json').read_text())
        print(f'Native process activity ready pid={os.getpid()} uuid={self.uuid} output={self.root}', flush=True)
        _active = self
        return self

    def publish_phases(self):
        """Bind actual callback boundaries separately from process startup."""
        from native_independent_monitor import atomic
        atomic(self.root/'phase-windows.json', {'schema': 'g2_native_monitor_phases_v1',
               'parent_pid': self.identity['parent_pid'], 'uuid': self.uuid, 'job': self.identity['job'],
               'warmup_s': self.warmup, 'windows': self.windows})

    def close_phase(self, role):
        """End live qualification before teardown or another arm's startup."""
        active = [row for row in self.windows if row['role'] == role and row['end_ns'] is None]
        if active:
            active[0]['end_ns'] = time.monotonic_ns()
            self.publish_phases()

    def check(self, boundary, *, role=None):
        status = self.process.poll()
        row = {'boundary':boundary, 'monotonic_ns':time.monotonic_ns(), 'sampler_pid':self.process.pid, 'returncode':status}
        if status is None and role is not None:
            phases = [phase for phase in self.windows if phase['role'] == role]
            if not phases:
                if any(phase['end_ns'] is None for phase in self.windows):
                    raise RuntimeError('Native live monitoring phase changed before its arm closed')
                self.windows.append({'role': role, 'start_ns': row['monotonic_ns'], 'end_ns': None})
                self.publish_phases()
            phase = next(phase for phase in self.windows if phase['role'] == role)
            if phase['end_ns'] is not None:
                raise RuntimeError('Native live monitoring cannot reopen a closed arm')
            begin = phase['start_ns']+self.warmup*1e9
            path = self.root/'nvml-live.json'
            live = json.loads(path.read_text()) if path.exists() else None
            if live is not None and (any(live[key] != self.identity[key] for key in ('parent_pid', 'uuid', 'job'))
                                     or live['policy'] != self.identity['nvml_retry']
                                     or live['implementation_sha256'] != self.identity['independent_implementation_sha256']):
                raise RuntimeError('Native live monitoring identity changed')
            if live is not None and live['failed']:
                row.update(reason='nvml_qualification_failed', evidence=live['failures'])
            elif row['monotonic_ns'] >= begin:
                anchor = max(begin, live['query_ns'] if live is not None else begin)
                gap = (row['monotonic_ns']-anchor)/1e9
                limit = self.identity['nvml_retry']['collector_gap_limit_s']
                if gap > limit:
                    row.update(reason='nvml_heartbeat_gap', gap_s=gap, limit_s=limit,
                               phase=phase, last_query_ns=live['query_ns'] if live is not None else None)
        if status is None and 'reason' not in row:
            return
        if status is not None:
            row['reason'] = 'sampler_exited'
        with (self.root/'owner-failure.jsonl').open('a') as stream:
            stream.write(json.dumps(row)+'\n')
        print(f'Native sampler failure observed {json.dumps(row)} evidence={self.root}', file=sys.stderr, flush=True)
        raise RuntimeError(f'Native process sampler failed at {boundary}: reason={row["reason"]} status={status} evidence={self.root}')

    def __exit__(self, kind, value, trace):
        global _active
        _active = None
        output, _ = self.process.communicate()
        if output:
            print(output.rstrip(), flush=True)
        if self.process.returncode and kind is None:
            raise RuntimeError(f'Native process activity failed status={self.process.returncode} evidence={self.root}')


def host(pid):
    """Read cumulative native host counters without treating absent counters as zero."""
    root = Path('/proc')/str(pid)
    result = {'cpu_s': None, 'read_bytes': None, 'write_bytes': None, 'errors': {}}
    for name in ('stat', 'io'):
        try:
            text = (root/name).read_text()
        except (FileNotFoundError, ProcessLookupError, PermissionError) as error:
            result['errors'][name] = {'type': type(error).__name__, 'message': str(error)}
            continue
        if name == 'stat':
            fields = text.rsplit(')', 1)[1].split()
            result['cpu_s'] = (int(fields[11])+int(fields[12]))/os.sysconf('SC_CLK_TCK')
        else:
            io = dict(line.split(':', 1) for line in text.splitlines())
            result.update(read_bytes=int(io['read_bytes']), write_bytes=int(io['write_bytes']))
    return result


def sample(uuid, pid, cadence):
    """Retain the exact process-monitor response and bracket its sampling interval."""
    before, initial = time.monotonic_ns(), host(pid)
    command = ['nvidia-smi', 'pmon', '-i', uuid, '-s', 'um', '-d', str(cadence), '-c', '1']
    result = subprocess.run(command, text=True, capture_output=True)
    final, after = host(pid), time.monotonic_ns()
    return parse_sample(uuid, pid, before, initial, result, after, final, command)


def pmon_row(line, names):
    """Preserve the final free-text command field without relaxing counter columns."""
    if not names or names[-1] != 'command' or len(set(names)) != len(names):
        raise ValueError(f'Native pmon requires unique columns ending in command: {names}')
    fields = line.strip().split(maxsplit=len(names)-1)
    if len(fields) != len(names):
        raise ValueError(f'Native pmon row width differs: detected={len(fields)} expected={len(names)}')
    return dict(zip(names, fields, strict=True))


def parse_sample(uuid, pid, before, initial, result, after, final, command):
    """Decode a real monitor cycle while preserving unavailable counters and raw text."""
    rows = [line.split() for line in result.stdout.splitlines() if line.strip() and not line.startswith('#')]
    headers = [line.lstrip('#').split() for line in result.stdout.splitlines() if line.startswith('#') and 'pid' in line.split()]
    empty_device = bool(rows) and all(row[0].isdigit() and len(row) > 1 and all(value == '-' for value in row[1:]) for row in rows)
    if result.returncode or (not headers and not empty_device):
        raise RuntimeError(f'Native pmon failed status={result.returncode} stdout={result.stdout} stderr={result.stderr}')
    names = headers[0] if headers else []
    if headers and not {'gpu', 'pid', 'sm', 'mem', 'fb'} <= set(names):
        raise ValueError(f'Native pmon columns changed: {names}')
    records = [pmon_row(line, names) for line in result.stdout.splitlines() if line.strip() and not line.startswith('#')] if headers else []
    own = [row for row in records if row['pid'] == str(pid)]
    if len(own) > 1:
        raise ValueError('Native pmon returned multiple rows for the bound process')
    values = {key: None if not own or own[0][key] == '-' else float(own[0][key]) for key in ('sm', 'mem', 'fb')}
    if any(value is not None and (not math.isfinite(value) or value < 0) for value in values.values()):
        raise ValueError('Native pmon returned invalid counters')
    elapsed = (after-before)/1e9
    delta = {key: None if initial[key] is None or final[key] is None else final[key]-initial[key]
             for key in ('cpu_s', 'read_bytes', 'write_bytes')}
    return {'start_ns': before, 'end_ns': after, 'parent_pid': pid, 'uuid': uuid, 'command': command,
            'stdout': result.stdout, 'stderr': result.stderr, 'returncode': result.returncode,
            'column_status': 'reported' if headers else 'absent_empty_device',
            'sm_percent': values['sm'], 'memory_activity_percent': values['mem'], 'fb_mib': values['fb'],
            'status': 'process_absent' if not own else 'counter_unavailable' if values['sm'] is None else 'available',
            'other_pids': sorted({row['pid'] for row in records if row['pid'] not in (str(pid), '-')}),
            'host_before': initial, 'host_after': final, 'host_cpu_percent': None if delta['cpu_s'] is None else delta['cpu_s']/elapsed*100,
            'host_read_bytes': delta['read_bytes'], 'host_write_bytes': delta['write_bytes']}


def monitor(uuid, parent, output):
    """Write startup, steady-state and cleanup samples until the owner closes stdin."""
    cadence = int(os.environ.get('G2_NATIVE_PROCESS_SAMPLE_S', '1'))
    if not 1 <= cadence <= 10:
        raise ValueError('Native process sampling must fit the installed pmon interval range')
    output.mkdir()
    from native_nvml_policy import parameters
    from native_independent_monitor import IndependentMonitor
    policy = parameters(cadence)
    sizing_path = os.environ.get('G2_OPERATING_SIZING')
    if sizing_path:
        sizing = json.loads(Path(sizing_path).read_text())
        if sizing.get('nvml_policy') != policy:
            raise ValueError('Native monitoring policy differs from prospective sizing')
    stream_source = Path(__file__).with_name('native_pmon_stream.py')
    identity = {'schema': 'g2_native_process_activity_v1', 'parent_pid': parent, 'uuid': uuid,
                'job': os.environ['SLURM_JOB_ID'], 'start_ns': time.monotonic_ns(), 'cadence_s': cadence,
                'implementation_sha256': digest(__file__), 'stream_implementation_sha256': digest(stream_source),
                'sampling_layout': 'independent_nvml_v1',
                'independent_implementation_sha256': digest(Path(__file__).with_name('native_independent_monitor.py')),
                'nvml_implementation_sha256': digest(Path(__file__).with_name('native_nvml_activity.py')),
                'nvml_collection_schema': 'g2_nvml_bounded_attempts_v2', 'nvml_retry': policy,
                'nvml_policy_implementation_sha256': digest(Path(__file__).with_name('native_nvml_policy.py')),
                'nvml_retry_implementation_sha256': digest(Path(__file__).with_name('native_nvml_retry.py'))}
    temporary = output/'identity.tmp'
    temporary.write_text(json.dumps(identity)+'\n')
    temporary.replace(output/'identity.json')
    print(f'Native NVML policy frozen cadence_s={cadence} collector_gap_limit_s={policy["collector_gap_limit_s"]} driver_age_limit_s={policy["driver_age_limit_s"]} retry_budget_s={policy["retry_budget_s"]} retry_interval_s={policy["retry_interval_s"]}', file=sys.stderr, flush=True)
    completed, failure = False, None
    worker = IndependentMonitor(uuid, parent, cadence, output, identity, host, parse_sample)
    try:
        worker.run()
        owner_failure = output/'owner-failure.jsonl'
        if owner_failure.exists():
            raise RuntimeError('Native owner rejected live sampler qualification; inspect owner-failure.jsonl')
        if worker.failures:
            raise RuntimeError('Native live sampler qualification failed; inspect nvml-live.jsonl')
        completed = True
    except BaseException as error:
        failure = {'type': type(error).__name__, 'message': str(error)}
        raise
    finally:
        receipt = {**identity, 'end_ns': time.monotonic_ns(), 'samples': worker.pmon_samples,
                   'nvml_samples': worker.nvml_samples, 'completed': completed, 'failure': failure,
                   'workers_sha256': digest(output/'sampler-workers.json') if (output/'sampler-workers.json').exists() else None,
                   'stream_sha256': digest(output/'stream.json') if (output/'stream.json').exists() else None,
                   'nvml_sha256': digest(output/'nvml.jsonl') if (output/'nvml.jsonl').exists() else None,
                   'samples_sha256': digest(output/'samples.jsonl') if (output/'samples.jsonl').exists() else None,
                   'nvml_attempts': worker.attempts,
                   'nvml_evidence': {name: digest(output/name) if (output/name).exists() else None
                                     for name in ('nvml-attempts.jsonl', 'nvml-cycles.jsonl')}}
        temporary = output/'receipt.tmp'
        temporary.write_text(json.dumps(receipt)+'\n')
        temporary.replace(output/'receipt.json')
    print(f'Native process activity finished pid={parent} pmon_samples={worker.pmon_samples} nvml_samples={worker.nvml_samples} output={output}', file=sys.stderr, flush=True)


def audit(native, timing, output):
    """Bind the complete sampler to native execution and correlate host stage intervals."""
    from handoff import install, load_json
    from sensor_operating_profile import absolute_reference
    native, output = Path(native), Path(output)
    root = native/'process-activity'
    receipt, identity = load_json(root/'receipt.json'), load_json(root/'identity.json')
    rows = [json.loads(line) for line in (root/'samples.jsonl').read_text().splitlines()]
    stream = json.loads((root/'stream.json').read_text())
    if (not stream['completed'] or stream['returncode'] not in (0, -signal.SIGINT) or stream['stop_reason'] != 'owner_closed_stdin'
            or receipt['stream_sha256'] != digest(root/'stream.json') or stream['events_sha256'] != digest(root/'stream-events.jsonl')
            or stream['implementation_sha256'] != digest(Path(__file__).with_name('native_pmon_stream.py'))
            or stream['implementation_sha256'] != receipt['stream_implementation_sha256']
            or stream['stdout_sha256'] != digest(root/'pmon.stdout') or stream['stderr_sha256'] != digest(root/'pmon.stderr')
            or (root/'pmon.stderr').stat().st_size):
        raise ValueError('Native continuous process monitor failed or changed')
    nvml_path = root/'nvml.jsonl'
    if receipt['nvml_sha256'] != digest(nvml_path) or receipt['nvml_implementation_sha256'] != digest(Path(__file__).with_name('native_nvml_activity.py')):
        raise ValueError('Native NVML sampler source or readings changed')
    device = load_json(native/'started.json')
    native_pids = {json.loads(line)['parent_pid'] for line in (native/'gpu_samples.jsonl').read_text().splitlines()}
    if (not receipt['completed'] or receipt['failure'] or receipt['samples'] != len(rows) or len(rows) < 2
            or receipt['samples_sha256'] != digest(root/'samples.jsonl') or receipt['implementation_sha256'] != digest(__file__)
            or any(receipt[k] != v for k, v in identity.items()) or native_pids != {receipt['parent_pid']}
            or receipt['uuid'] != device['gpu_uuid'] or receipt['job'] != device['job_id']):
        raise ValueError('Native process activity identity or completion differs from the run')
    for row in rows:
        if (row['parent_pid'] != receipt['parent_pid'] or row['uuid'] != receipt['uuid'] or row['returncode']
                or not receipt['start_ns'] <= row['start_ns'] < row['end_ns'] <= receipt['end_ns']):
            raise ValueError('Native process sample is outside its bound process or interval')
    if any(a['end_ns'] > b['start_ns'] for a,b in zip(rows, rows[1:])):
        raise ValueError('Native process samples overlap or are out of order')
    spans = []
    for role, reference in timing['sources'].items():
        path = native/role/'stage-timing/spans.jsonl'
        if digest(path) != reference['trace_sha256']:
            raise ValueError('Activity correlation stage trace changed')
        spans.extend({**json.loads(line), 'role': role} for line in path.read_text().splitlines())
    first, last = min(s['start_ns'] for s in spans), max(s['end_ns'] for s in spans)
    if rows[0]['start_ns'] > first or rows[-1]['end_ns'] < last:
        raise ValueError('Native activity sampling does not cover every recorded callback')
    warmup = float(os.environ.get('GPU_PREFLIGHT_WARMUP_S', '60'))
    if not math.isfinite(warmup) or warmup < 0:
        raise ValueError('Native process warmup must be finite and nonnegative')
    steady = [row for row in rows if row['start_ns'] >= receipt['start_ns']+warmup*1e9]
    if not steady:
        raise ValueError('Native process activity has no post-warmup samples')
    def summary(selected):
        values = [row['sm_percent'] for row in selected if row['sm_percent'] is not None]
        host_values = [row['host_cpu_percent'] for row in selected if row['host_cpu_percent'] is not None]
        return {'samples':len(selected), 'available':len(values), 'unavailable':len(selected)-len(values),
                'sm_median':statistics.median(values) if values else None,
                'sm_mean':statistics.mean(values) if values else None,
                'host_cpu_mean':statistics.mean(host_values) if host_values else None,
                'host_cpu_available':len(host_values), 'host_cpu_unavailable':len(selected)-len(host_values),
                'host_io_unavailable':sum(row['host_read_bytes'] is None or row['host_write_bytes'] is None for row in selected),
                'statuses':{status:sum(row['status']==status for row in selected) for status in sorted({row['status'] for row in selected})}}
    phases = []
    for stage in sorted({span['stage'] for span in spans}):
        selected = [span for span in spans if span['stage']==stage]
        weights = [(row, sum(max(0, min(row['end_ns'],s['end_ns'])-max(row['start_ns'],s['start_ns'])) for s in selected)) for row in rows]
        available = [(row, weight) for row,weight in weights if weight and row['sm_percent'] is not None]
        total = sum(weight for _,weight in available)
        phases.append({'stage':stage, 'wall_s':sum(s['wall_ns'] for s in selected)/1e9,
            'thread_cpu_s':sum(s['thread_cpu_ns'] for s in selected)/1e9, 'process_cpu_s':sum(s['process_cpu_s'] for s in selected),
            'available_overlap_s':total/1e9, 'unavailable_overlap_s':sum(weight for row,weight in weights if row['sm_percent'] is None)/1e9,
            'overlap_weighted_sm':sum(row['sm_percent']*weight for row,weight in available)/total if total else None})
    output.mkdir(parents=True, exist_ok=True)
    with (output/'samples.csv.tmp').open('w') as stream:
        keys = ['start_ns','end_ns','parent_pid','uuid','sm_percent','memory_activity_percent','fb_mib','status','host_cpu_percent','host_read_bytes','host_write_bytes']
        writer = csv.DictWriter(stream, fieldnames=keys, extrasaction='ignore'); writer.writeheader(); writer.writerows(rows)
    (output/'samples.csv.tmp').replace(output/'samples.csv')
    with (output/'stages.csv.tmp').open('w') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(phases[0])); writer.writeheader(); writer.writerows(phases)
    (output/'stages.csv.tmp').replace(output/'stages.csv')
    from native_nvml_activity import verify as verify_nvml, steady_windows
    from native_nvml_policy import recorded
    nvml_result = verify_nvml(root, receipt, max(first, receipt['start_ns']+warmup*1e9), last,
        recorded(receipt)['collector_gap_limit_s'],
        int(os.environ.get('G2_ACTIVITY_MIN_STEADY_SAMPLES', '2')), windows=steady_windows(spans, warmup))
    report = {'schema':'g2_native_activity_audit_v1', 'nvml_measurement': nvml_result,'passed':True,'source':absolute_reference(root/'receipt.json'),
        'nvml':absolute_reference(nvml_path), 'samples':absolute_reference(root/'samples.jsonl'),'identity':absolute_reference(root/'identity.json'),
        'native_result':absolute_reference(native/'result.json'), 'timing_sources':timing['sources'],
        'sample_csv':absolute_reference(output/'samples.csv'),'stage_csv':absolute_reference(output/'stages.csv'),
        'warmup_s':warmup,'all':summary(rows),'steady':summary(steady),'stages':phases,'covers_all_callbacks':True,
        'max_gap_s':max((b['start_ns']-a['end_ns'])/1e9 for a,b in zip(rows,rows[1:])),
        'configured_sm_floor':float(os.environ.get('GPU_PREFLIGHT_MIN_SM_MEDIAN','80')),
        'long_run_preflight_passed':False,
        'qualification':'pmon counters describe process activity, not kernel durations; query intervals only approximately align their counter windows to nested host stages. Missing values are never zero, and overlapping stages are not additive.'}
    install(output/'receipt.json',report)
    print(f'Native activity audit samples={len(rows)} steady={report["steady"]} callbacks_covered={True} output={output}',flush=True)
    return report


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--uuid', required=True)
    parser.add_argument('--parent', type=int, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    monitor(args.uuid, args.parent, args.output)
