"""Retain timestamped driver readings without replacing unavailable counters."""
import ctypes as c
import hashlib
import json
import math
import os
from pathlib import Path
import time


class Sample(c.Structure):
    """Match nvmlProcessUtilizationSample_t in the installed NVIDIA header."""
    _fields_ = [('pid', c.c_uint), ('timeStamp', c.c_ulonglong), ('smUtil', c.c_uint),
                ('memUtil', c.c_uint), ('encUtil', c.c_uint), ('decUtil', c.c_uint)]


class Reader:
    """Query the bound device's latest timestamped native process readings."""

    def __init__(self, uuid, pid):
        self.uuid, self.pid = uuid, pid
        self.lib = c.CDLL('libnvidia-ml.so.1')
        self.check(self.lib.nvmlInit_v2())
        self.handle = c.c_void_p()
        self.check(self.lib.nvmlDeviceGetHandleByUUID(uuid.encode(), c.byref(self.handle)))
        self.versions = {}
        for name in ('nvmlSystemGetDriverVersion', 'nvmlSystemGetNVMLVersion'):
            buffer = c.create_string_buffer(int(os.environ.get('G2_NVML_TEXT_BYTES', '256')))
            self.check(getattr(self.lib, name)(buffer, len(buffer)))
            self.versions[name] = buffer.value.decode()
        buffer = c.create_string_buffer(int(os.environ.get('G2_NVML_TEXT_BYTES', '256')))
        self.check(self.lib.nvmlDeviceGetUUID(self.handle, buffer, len(buffer)))
        if buffer.value.decode() != uuid:
            raise ValueError('NVML handle resolved to another GPU UUID')
        self.query = self.lib.nvmlDeviceGetProcessUtilization
        self.query.argtypes = [c.c_void_p, c.POINTER(Sample), c.POINTER(c.c_uint), c.c_ulonglong]
        self.query.restype = c.c_int

    def check(self, status):
        """Fail on driver errors rather than manufacturing an empty measurement."""
        if status:
            raise RuntimeError(f'Native NVML call failed code={status}')

    def read(self):
        """Preserve status, driver timestamps and every returned process counter."""
        before, wall = time.monotonic_ns(), time.time_ns()
        count = c.c_uint()
        status = self.query(self.handle, None, c.byref(count), 0)
        samples, calls = [], [status]
        retries = int(os.environ.get('G2_NVML_BUFFER_RETRIES', '3'))
        if retries < 1:
            raise ValueError('NVML buffer retries must be positive')
        for _ in range(retries):
            if status != 7:
                break
            buffer = (Sample*count.value)()
            status = self.query(self.handle, buffer, c.byref(count), 0)
            calls.append(status)
            if status == 0:
                samples = [{key: int(getattr(row, key)) for key, _ in Sample._fields_} for row in buffer[:count.value]]
        return {'start_ns': before, 'end_ns': time.monotonic_ns(), 'wall_ns': wall,
                'wall_end_ns': time.time_ns(), 'uuid': self.uuid, 'parent_pid': self.pid,
                'api': 'nvmlDeviceGetProcessUtilization', 'versions': self.versions, 'last_seen_us': 0,
                'returncode': status, 'call_statuses': calls, 'samples': samples}

    def close(self):
        """Release the monitoring handle without changing device settings."""
        self.check(self.lib.nvmlShutdown())


def reading(row, gap_limit):
    """Classify the actual driver response without replacing its timestamp or counter."""
    own = [sample for sample in row['samples'] if sample['pid'] == row['parent_pid']]
    if len(own) > 1:
        raise ValueError('NVML returned multiple latest records for the native PID')
    age = (row['wall_end_ns']/1000-own[0]['timeStamp'])/1e6 if own else None
    value = own[0]['smUtil'] if own else None
    if value is not None and (not math.isfinite(value) or not 0 <= value <= 100):
        raise ValueError('Native NVML SM counter is invalid')
    clock_error = abs((row['wall_end_ns']-row['wall_ns'])-(row['end_ns']-row['start_ns']))/1e9
    status = ('driver_error' if row['returncode'] else 'process_absent' if not own else
              'clock_discontinuity' if clock_error > row['end_ns']/1e9-row['start_ns']/1e9 else
              'stale_or_future' if not 0 <= age <= gap_limit else 'available')
    return {'query_ns': row['end_ns'], 'driver_timestamp_us': own[0]['timeStamp'] if own else None,
                     'age_s': age, 'sm_percent': value, 'status': status, 'returncode': row['returncode']}


def query_count(receipt):
    """Keep independent query counts distinct from legacy paired pmon cycles."""
    layout = receipt.get('sampling_layout')
    if layout not in (None, 'independent_nvml_v1'):
        raise ValueError('Unknown native sampler stream layout')
    key = 'samples' if layout is None else 'nvml_samples'
    count = receipt[key]
    if type(count) is not int or count < 0:
        raise ValueError('Native NVML query count must be a nonnegative integer')
    return count


def verify(root, receipt, begin, end, gap_limit, minimum, *, windows):
    """Qualify actual query results with bounded driver age and sampling gaps."""
    from native_nvml_policy import recorded
    policy = recorded(receipt)
    if gap_limit != policy['collector_gap_limit_s']:
        raise ValueError('NVML requested coverage differs from the frozen collection policy')
    if not math.isfinite(gap_limit) or gap_limit <= 0 or minimum < 2:
        raise ValueError('Invalid NVML sampling coverage limits')
    path = Path(root)/'nvml.jsonl'
    sha = hashlib.sha256(path.read_bytes()).hexdigest()
    if sha != receipt['nvml_sha256'] or receipt['nvml_implementation_sha256'] != hashlib.sha256(Path(__file__).read_bytes()).hexdigest():
        raise ValueError('Native NVML evidence or implementation changed')
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    if len(rows) != query_count(receipt):
        raise ValueError('Native NVML query count differs from sampler lifecycle')
    if receipt.get('sampling_layout') == 'independent_nvml_v1':
        from native_independent_monitor import verify as verify_workers
        verify_workers(root, receipt, rows)
    for row in rows:
        if (row['parent_pid'] != receipt['parent_pid'] or row['uuid'] != receipt['uuid']
                or row['api'] != 'nvmlDeviceGetProcessUtilization' or row['last_seen_us'] != 0
                or not receipt['start_ns'] <= row['start_ns'] < row['end_ns'] <= receipt['end_ns']):
            raise ValueError('Native NVML identity or query interval differs')
    if any(a['end_ns'] > b['start_ns'] for a, b in zip(rows, rows[1:])):
        raise ValueError('Native NVML queries overlap or are unordered')
    from native_nvml_retry import verify as verify_attempts
    retry = verify_attempts(root, receipt, rows, gap_limit)
    result = evaluate(rows, policy, minimum, windows=windows, retry=retry)
    result['source'] = {'path': str(path), 'sha256': sha}
    return result


def evaluate(rows, policy, minimum, *, windows, retry=None):
    """Classify supplied real queries without certifying their source or collection history."""
    from native_nvml_policy import validate
    validate(policy, policy['cadence_s'])
    gap_limit, age_limit = policy['collector_gap_limit_s'], policy['driver_age_limit_s']
    readings = [reading(row, age_limit) for row in rows]
    driver_readings = [dict(value) for value in readings]
    if retry is not None:
        for value, cycle in zip(readings,retry['cycles'],strict=True):
            if cycle['status'] == 'retry_deadline_exceeded':
                value['status'] = cycle['status']
    phases = []
    for window in windows:
        low, high = window['begin_ns'], window['end_ns']
        active = [row for row in readings if low <= row['query_ns'] <= high]
        gap = max([active[0]['query_ns']-low, high-active[-1]['query_ns'],
                   *(b['query_ns']-a['query_ns'] for a, b in zip(active, active[1:]))])/1e9 if active else None
        available = [row for row in active if row['status'] == 'available']
        boundary = [] if retry is None else [c for c in retry['cycles'] if low <= c['first_query_ns'] <= high < c['query_ns']]
        raw_active = active if retry is None else [r for r in retry['attempt_readings'] if low <= r['query_ns'] <= high]
        phases.append({**window, 'queries': len(active), 'available': len(available), 'unavailable': len(active)-len(available),
            'raw_attempts':len(raw_active), 'raw_unavailable':sum(r['status']!='available' for r in raw_active), 'boundary_unresolved':len(boundary),
            'max_gap_s': gap, 'qualified': not boundary and high > low and len(active) >= minimum and len(available) == len(active) and gap <= gap_limit})
    active = [row for row in readings if any(w['begin_ns'] <= row['query_ns'] <= w['end_ns'] for w in windows)]
    available = [row for row in active if row['status'] == 'available']
    gap = max((phase['max_gap_s'] for phase in phases if phase['max_gap_s'] is not None), default=None)
    qualified = bool(phases) and all(phase['qualified'] for phase in phases)
    from native_nvml_verdicts import classify
    verdicts = classify(readings, driver_readings, windows, collector_gap_limit_s=gap_limit,
        driver_age_limit_s=age_limit, minimum=minimum, retry=retry)
    if qualified != (verdicts['collector_coverage']['qualified'] and verdicts['driver_freshness']['qualified']):
        raise ValueError('Independent NVML verdicts differ from unchanged admission')
    for phase, separated in zip(phases, verdicts['phases'], strict=True):
        if phase['qualified'] != (separated['collector_coverage']['qualified'] and separated['driver_freshness']['qualified']):
            raise ValueError('Independent NVML phase verdicts differ from unchanged admission')
        phase.update(collector_coverage=separated['collector_coverage'], driver_freshness=separated['driver_freshness'])
    return {'qualified': qualified, 'policy': policy,
            'retry': retry, 'readings': readings, 'active': active, 'phases': phases, 'values': [row['sm_percent'] for row in available],
            'max_gap_s': gap, 'age_limit_s': age_limit,
            'collector_gap_limit_s':gap_limit, 'driver_age_limit_s':age_limit, 'retry_budget_s':policy['retry_budget_s'],
            'collector_coverage':verdicts['collector_coverage'], 'driver_freshness':verdicts['driver_freshness'],
            'verdict_implementation_sha256':hashlib.sha256(Path(__file__).with_name('native_nvml_verdicts.py').read_bytes()).hexdigest(),
            'scope': 'Direct latest native-PID NVML queries after the same warmup in each independently initialized arm; driver age and leading, trailing and inter-query gaps are bounded independently. Raw pmon gaps remain diagnostic; no missing counter is replaced or carried forward.'}


def steady_windows(spans, warmup):
    """Apply the unchanged startup exclusion separately to each native arm."""
    windows = []
    for role in sorted({span['role'] for span in spans}):
        selected = [span for span in spans if span['role'] == role]
        start, end = min(span['start_ns'] for span in selected), max(span['end_ns'] for span in selected)
        windows.append({'role': role, 'first_callback_ns': start, 'begin_ns': start+warmup*1e9, 'end_ns': end, 'warmup_s': warmup})
    return windows
