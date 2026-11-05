"""Collect actual NVML queries on a clock independent of process-monitor output."""
from contextlib import closing
import hashlib
import json
import math
import os
from pathlib import Path
import select
import sys
import threading
import time


def atomic(path, value):
    """Publish one complete status without exposing a partially written document."""
    path = Path(path)
    temporary = path.with_suffix('.tmp')
    temporary.write_text(json.dumps(value, allow_nan=False)+'\n')
    temporary.replace(path)


def digest(path):
    """Bind raw worker evidence without loading its full contents."""
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


class IndependentMonitor:
    """Keep memory-stream collection separate from the native-PID activity clock."""

    def __init__(self, uuid, parent, cadence, output, identity, host, parse):
        self.uuid, self.parent, self.cadence = uuid, parent, cadence
        self.output, self.identity, self.host, self.parse = Path(output), identity, host, parse
        self.pmon_samples, self.nvml_samples, self.attempts = 0, 0, 0
        self.pmon_error, self.pmon_done = None, threading.Event()
        self.stop_read, self.stop_write = os.pipe()
        self.workers, self.failures, self.phase_queries = {}, [], {}
        self.worker_receipt = None

    def pmon(self):
        """Retain every confirmed pmon cycle and its original host-memory readings."""
        state = {'thread_id': threading.get_native_id(), 'start_ns': time.monotonic_ns(), 'failure': None}
        try:
            from native_pmon_stream import cycles
            with (self.output/'samples.jsonl').open('x') as stream:
                for row in cycles(self.uuid, self.parent, self.cadence, self.output, self.host, self.parse, stop_fd=self.stop_read):
                    stream.write(json.dumps(row, allow_nan=False)+'\n')
                    stream.flush()
                    self.pmon_samples += 1
        except BaseException as error:
            self.pmon_error = error
            state['failure'] = {'type': type(error).__name__, 'message': str(error)}
        finally:
            state.update(end_ns=time.monotonic_ns(), samples=self.pmon_samples)
            self.workers['pmon'] = state
            self.pmon_done.set()

    def live(self, row, cycle, stream):
        """Report real selected-query failures only within explicitly marked steady phases."""
        from native_nvml_activity import reading
        policy = self.identity['nvml_retry']
        selected = reading(row, policy['driver_age_limit_s'])
        path = self.output/'phase-windows.json'
        phases = json.loads(path.read_text()) if path.exists() else None
        active = []
        if phases is not None:
            if (phases['schema'] != 'g2_native_monitor_phases_v1'
                    or not math.isfinite(phases['warmup_s']) or phases['warmup_s'] < 0
                    or any(phases[key] != self.identity[key] for key in ('parent_pid', 'uuid', 'job'))):
                raise ValueError('Native monitoring phases belong to another owner')
            active = [phase for phase in phases['windows'] if phase['start_ns']+phases['warmup_s']*1e9 <= row['end_ns']
                      and (phase['end_ns'] is None or row['end_ns'] <= phase['end_ns'])]
        if len(active) > 1:
            raise ValueError('Native monitoring steady phases overlap')
        current, gap = None, None
        if active:
            phase = active[0]
            current = {'role': phase['role'], 'begin_ns': phase['start_ns']+phases['warmup_s']*1e9, 'end_ns': phase['end_ns']}
            previous = self.phase_queries.get(phase['role'], current['begin_ns'])
            gap = (row['end_ns']-previous)/1e9
            self.phase_queries[phase['role']] = row['end_ns']
            reasons = []
            if gap > policy['collector_gap_limit_s']:
                reasons.append('nvml_query_gap')
            if selected['status'] != 'available':
                reasons.append('nvml_driver_unavailable')
            if cycle['status'] == 'retry_deadline_exceeded':
                reasons.append('nvml_retry_deadline')
            if reasons:
                self.failures.append({'role': phase['role'], 'query_ns': row['end_ns'], 'cycle': cycle['cycle'],
                                      'reasons': reasons, 'gap_s': gap, 'driver': selected, 'cycle_status': cycle['status']})
        status = {'schema': 'g2_nvml_live_v1', 'parent_pid': self.parent, 'uuid': self.uuid,
                  'job': self.identity['job'], 'sampler_pid': os.getpid(), 'query_ns': row['end_ns'],
                  'observed_ns': time.monotonic_ns(), 'cycle': cycle['cycle'], 'driver_status': selected,
                  'cycle_status': cycle['status'], 'phase': current, 'gap_s': gap,
                  'failed': bool(self.failures), 'failures': self.failures,
                  'policy': policy, 'implementation_sha256': self.identity['independent_implementation_sha256'],
                  'scope': 'Live marked-phase diagnostics; complete offline verification remains required.'}
        stream.write(json.dumps(status, allow_nan=False)+'\n')
        stream.flush()
        atomic(self.output/'nvml-live.json', status)

    def run(self):
        """Poll NVML at its configured cadence while pmon independently retains memory evidence."""
        from native_nvml_activity import Reader
        from native_nvml_retry import Collector
        thread = threading.Thread(target=self.pmon, name='g2-pmon-collector')
        state = {'thread_id': threading.get_native_id(), 'start_ns': time.monotonic_ns(), 'failure': None}
        collector, owner_closed, completed = None, False, False
        thread.start()
        try:
            with closing(Reader(self.uuid, self.parent)) as reader, (self.output/'nvml.jsonl').open('x') as nvml, (self.output/'nvml-attempts.jsonl').open('x') as attempts, (self.output/'nvml-cycles.jsonl').open('x+') as logical, (self.output/'nvml-schedule.jsonl').open('x') as schedule, (self.output/'nvml-live.jsonl').open('x') as live:
                collector = Collector(reader, attempts, logical, self.identity['nvml_retry'])
                print(json.dumps({'ready': True, 'sampling_layout': self.identity['sampling_layout']}), flush=True)
                due = time.monotonic_ns()
                cadence_ns = int(self.cadence*1e9)
                while True:
                    if self.pmon_done.is_set():
                        if self.pmon_error is not None:
                            raise self.pmon_error
                        end = json.loads((self.output/'stream.json').read_text())
                        if not end['completed'] or end['stop_reason'] != 'owner_closed_stdin':
                            raise RuntimeError('Independent pmon collector stopped without owner completion')
                        completed = True
                        break
                    delay = max(0, (due-time.monotonic_ns())/1e9)
                    if owner_closed:
                        if self.pmon_done.wait(delay):
                            continue
                    elif select.select([sys.stdin], [], [], delay)[0]:
                        owner_closed = True
                        continue
                    offset = logical.tell()
                    row = collector.sample()
                    logical.seek(offset)
                    cycle = json.loads(logical.readline())
                    logical.seek(0, os.SEEK_END)
                    nvml.write(json.dumps(row, allow_nan=False)+'\n')
                    nvml.flush()
                    self.nvml_samples += 1
                    self.live(row, cycle, live)
                    following = due+cadence_ns
                    missed = max(0, (time.monotonic_ns()-following)//cadence_ns+1)
                    schedule.write(json.dumps({'cycle': cycle['cycle'], 'due_ns': due, 'query_start_ns': row['start_ns'],
                                              'query_end_ns': row['end_ns'], 'missed_cadences': missed,
                                              'next_due_ns': following+missed*cadence_ns})+'\n')
                    schedule.flush()
                    due = following+missed*cadence_ns
        except BaseException as error:
            state['failure'] = {'type': type(error).__name__, 'message': str(error)}
            raise
        finally:
            os.close(self.stop_write)
            thread.join()
            os.close(self.stop_read)
            self.attempts = collector.total if collector is not None else 0
            state.update(end_ns=time.monotonic_ns(), samples=self.nvml_samples, attempts=self.attempts)
            self.workers['nvml'] = state
            names = ('samples.jsonl', 'nvml.jsonl', 'nvml-attempts.jsonl', 'nvml-cycles.jsonl',
                     'nvml-schedule.jsonl', 'nvml-live.jsonl', 'nvml-live.json', 'phase-windows.json',
                     'stream.json', 'owner-failure.jsonl')
            self.worker_receipt = {'schema': 'g2_independent_monitor_workers_v1', 'sampling_layout': self.identity['sampling_layout'],
                                   'sampler_pid': os.getpid(), 'parent_pid': self.parent, 'uuid': self.uuid,
                                   'job': self.identity['job'], 'cadence_s': self.cadence, 'workers': self.workers,
                                   'samples': self.pmon_samples, 'nvml_samples': self.nvml_samples,
                                   'nvml_attempts': self.attempts, 'completed': completed,
                                   'live_phase_tracking': (self.output/'phase-windows.json').exists(),
                                   'live_failures': self.failures,
                                   'files': {name: digest(self.output/name) for name in names if (self.output/name).exists()},
                                   'implementation_sha256': self.identity['independent_implementation_sha256']}
            atomic(self.output/'sampler-workers.json', self.worker_receipt)


def verify(root, receipt, selected):
    """Bind independent worker lifecycles and actual query records without changing their verdicts."""
    root = Path(root)
    path = root/'sampler-workers.json'
    if (receipt.get('sampling_layout') != 'independent_nvml_v1'
            or receipt['independent_implementation_sha256'] != digest(__file__)
            or receipt['workers_sha256'] != digest(path)):
        raise ValueError('Independent native monitoring implementation or workers changed')
    workers = json.loads(path.read_text())
    keys = ('sampling_layout', 'parent_pid', 'uuid', 'job', 'cadence_s', 'samples', 'nvml_samples', 'nvml_attempts')
    if (workers['schema'] != 'g2_independent_monitor_workers_v1'
            or workers['implementation_sha256'] != receipt['independent_implementation_sha256']
            or any(workers[key] != receipt[key] for key in keys)
            or set(workers['workers']) != {'pmon', 'nvml'}
            or workers['workers']['pmon']['thread_id'] == workers['workers']['nvml']['thread_id']):
        raise ValueError('Independent native worker identity or census differs')
    for name, worker in workers['workers'].items():
        count = receipt['samples' if name == 'pmon' else 'nvml_samples']
        if (type(count) is not int or count < 0 or worker['samples'] != count
                or not receipt['start_ns'] <= worker['start_ns'] < worker['end_ns'] <= receipt['end_ns']):
            raise ValueError('Independent native worker count or lifetime differs')
        if receipt['completed'] and worker['failure'] is not None:
            raise ValueError('Completed native sampler contains a failed worker')
    if (workers['workers']['nvml']['attempts'] != receipt['nvml_attempts']
            or receipt['completed'] and (not workers['completed'] or workers['live_failures'])):
        raise ValueError('Independent native completion or attempt census differs')
    required = {'samples.jsonl', 'nvml.jsonl', 'nvml-attempts.jsonl', 'nvml-cycles.jsonl',
                'nvml-schedule.jsonl', 'nvml-live.jsonl', 'nvml-live.json', 'stream.json'}
    optional = {'phase-windows.json', 'owner-failure.jsonl'}
    bound = set(workers['files'])
    if (not required <= bound or bound-required-optional
            or workers['live_phase_tracking'] != ('phase-windows.json' in bound)):
        raise ValueError('Independent native worker evidence inventory differs')
    for name, sha in workers['files'].items():
        if digest(root/name) != sha:
            raise ValueError(f'Independent native worker evidence changed: {name}')
    if workers['files']['nvml.jsonl'] != receipt['nvml_sha256'] or workers['files']['samples.jsonl'] != receipt['samples_sha256']:
        raise ValueError('Independent native raw streams differ from their lifecycle receipt')
    schedules = [json.loads(line) for line in (root/'nvml-schedule.jsonl').read_text().splitlines()]
    live = [json.loads(line) for line in (root/'nvml-live.jsonl').read_text().splitlines()]
    if len(schedules) != receipt['nvml_samples'] or len(live) != len(schedules) or len(selected) != len(live):
        raise ValueError('Independent native schedule or heartbeat census differs')
    for index, (schedule, status, row) in enumerate(zip(schedules, live, selected, strict=True)):
        if (schedule['cycle'] != index or status['cycle'] != index or schedule['query_start_ns'] != row['start_ns']
                or schedule['query_end_ns'] != row['end_ns'] or status['query_ns'] != row['end_ns']
                or status['schema'] != 'g2_nvml_live_v1' or status['sampler_pid'] != workers['sampler_pid']
                or any(status[key] != receipt[key] for key in ('parent_pid', 'uuid', 'job'))
                or status['policy'] != receipt['nvml_retry']
                or status['implementation_sha256'] != receipt['independent_implementation_sha256']
                or type(schedule['missed_cadences']) is not int or schedule['missed_cadences'] < 0
                or schedule['next_due_ns'] != schedule['due_ns']+(1+schedule['missed_cadences'])*int(receipt['cadence_s']*1e9)
                or index and schedule['due_ns'] != schedules[index-1]['next_due_ns']):
            raise ValueError('Independent native schedule or heartbeat does not bind its real query')
    if not live or json.loads((root/'nvml-live.json').read_text()) != live[-1] or live[-1]['failures'] != workers['live_failures']:
        raise ValueError('Independent native final heartbeat differs from its retained history')
    return {'path': str(path), 'sha256': receipt['workers_sha256'], 'completed': workers['completed'],
            'samples': workers['samples'], 'nvml_samples': workers['nvml_samples'], 'live_failures': workers['live_failures']}
