"""Retain bounded NVML query attempts and verify their selected responses."""
import hashlib
import json
from pathlib import Path
import time
import sys
from native_nvml_activity import reading
from native_nvml_policy import parameters, recorded


def retryable(row, limit):
    """Retry only an actually stale response, not driver, clock or identity errors."""
    value = reading(row, limit)
    return value['status'] == 'stale_or_future' and value['age_s'] > limit


def deadline(previous, first_end_ns, policy):
    """Keep the prior fresh-query anchor while applying only the retry budget."""
    return (previous if previous is not None else first_end_ns) + int(policy['retry_budget_s']*1e9)


def cycle_record(index, offset, count, previous, first, row, policy):
    """Record actual selection using independent driver age and retry completion bounds."""
    due = deadline(previous, first['end_ns'], policy)
    value = reading(row, policy['driver_age_limit_s'])
    status = 'retry_deadline_exceeded' if count > 1 and row['end_ns'] > due else value['status']
    return {'cycle': index, 'first_attempt': offset, 'attempt_count': count, 'previous_fresh_ns': previous,
            'deadline_ns': due, 'selected_attempt': offset+count-1, 'first_query_ns': first['end_ns'],
            'query_ns': row['end_ns'], 'status': status}


class Collector:
    """Flush every attempt before writing the completed logical sample."""

    def __init__(self, reader, attempts, cycles, policy):
        self.reader, self.attempts, self.cycles, self.policy = reader, attempts, cycles, policy
        self.total, self.count, self.previous = 0, 0, None

    def query(self, index):
        row = self.reader.read()
        self.attempts.write(json.dumps({'cycle':self.count, 'attempt':index, 'query':row}, allow_nan=False)+'\n')
        self.attempts.flush()
        self.total += 1
        return row

    def sample(self):
        """Select only the final real query and retain its complete attempt ancestry."""
        first_index = self.total
        row = first = self.query(0)
        limit, interval = self.policy['driver_age_limit_s'], self.policy['retry_interval_s']
        due = deadline(self.previous, first['end_ns'], self.policy)
        while retryable(row, limit) and time.monotonic_ns()+int(interval*1e9) < due:
            time.sleep(interval)
            if time.monotonic_ns() >= due:
                break
            row = self.query(self.total-first_index)
        attempts = self.total-first_index
        value = reading(row, limit)
        cycle = cycle_record(self.count, first_index, attempts, self.previous, first, row, self.policy)
        status = cycle['status']
        self.cycles.write(json.dumps(cycle, allow_nan=False)+'\n')
        self.cycles.flush()
        if status == 'available':
            self.previous = row['end_ns']
        self.count += 1
        if attempts > 1:
            print(f'Native NVML retry cycle={cycle["cycle"]} attempts={attempts} status={status} age_s={value["age_s"]}', file=sys.stderr, flush=True)
        return row


def verify(root, receipt, selected, limit):
    """Reject missing attempts, altered selection, invalid retries or deadline claims."""
    root = Path(root)
    policy = recorded(receipt)
    interval = policy['retry_interval_s']
    if policy['collector_gap_limit_s'] != limit:
        raise ValueError('NVML recorded collector coverage differs from qualification')
    age_limit = policy['driver_age_limit_s']
    if receipt['nvml_retry_implementation_sha256'] != hashlib.sha256(Path(__file__).read_bytes()).hexdigest():
        raise ValueError('NVML retry implementation changed')
    paths = {name:root/name for name in ('nvml-attempts.jsonl', 'nvml-cycles.jsonl')}
    for name, path in paths.items():
        if hashlib.sha256(path.read_bytes()).hexdigest() != receipt['nvml_evidence'][name]:
            raise ValueError(f'NVML attempt evidence changed: {name}')
    attempts = [json.loads(line) for line in paths['nvml-attempts.jsonl'].read_text().splitlines()]
    cycles = [json.loads(line) for line in paths['nvml-cycles.jsonl'].read_text().splitlines()]
    if len(attempts) != receipt['nvml_attempts'] or len(cycles) != len(selected):
        raise ValueError('NVML attempt or logical sample census differs')
    raw = [attempt['query'] for attempt in attempts]
    for row in raw:
        if (row['parent_pid'] != receipt['parent_pid'] or row['uuid'] != receipt['uuid'] or row['last_seen_us'] != 0
                or row['api'] != 'nvmlDeviceGetProcessUtilization'
                or not receipt['start_ns'] <= row['start_ns'] < row['end_ns'] <= receipt['end_ns']):
            raise ValueError('NVML raw attempt identity or interval differs')
    if any(a['end_ns'] > b['start_ns'] for a,b in zip(raw,raw[1:])):
        raise ValueError('NVML raw attempts overlap or are unordered')
    offset, previous = 0, None
    for index, (cycle, row) in enumerate(zip(cycles,selected,strict=True)):
        count = cycle['attempt_count']
        if type(count) is not int or count < 1 or offset+count > len(attempts):
            raise ValueError('NVML attempt range is invalid')
        group = attempts[offset:offset+count]
        if any(a['cycle'] != index or a['attempt'] != n for n,a in enumerate(group)):
            raise ValueError('NVML attempts were omitted or assigned to another sample')
        first = group[0]['query']
        due = deadline(previous, first['end_ns'], policy)
        for a,b in zip(group,group[1:]):
            if (not retryable(a['query'],age_limit) or b['query']['start_ns']-a['query']['end_ns'] < int(interval*1e9)
                    or b['query']['start_ns'] >= due):
                raise ValueError('NVML retry was early, late or followed a non-retryable response')
        expected = cycle_record(index, offset, count, previous, first, row, policy)
        status = expected['status']
        if cycle != expected or row != group[-1]['query']:
            raise ValueError('NVML selected response or retry ancestry changed')
        if status == 'available':
            previous = row['end_ns']
        offset += count
    if offset != len(attempts):
        raise ValueError('NVML unbound attempts remain after sampler completion')
    return {'cycles':cycles, 'attempt_readings':[reading(row,age_limit) for row in raw],
            'sources':{name:{'path':str(path),'sha256':receipt['nvml_evidence'][name]} for name,path in paths.items()},
            'attempts':len(attempts), 'extra_queries':len(attempts)-len(cycles)}
