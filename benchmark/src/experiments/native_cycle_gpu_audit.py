"""Correlate retained process GPU execution with NVML queries without inferring occupancy."""
import argparse
from collections import Counter
from pathlib import Path
import sqlite3

from factorial_stage_audit import rows, source_binding, validate_spans, write_csv
from factorial_activity_admission import qualify
from handoff import digest, install, load_json
from verify_native_warmup import bound_file


GPU_TABLES = {'VULKAN_WORKLOAD': ('globalTid', 'gpu'),
              'CUPTI_ACTIVITY_KIND_KERNEL': ('globalPid', 'deviceId'),
              'CUPTI_ACTIVITY_KIND_MEMCPY': ('globalPid', 'deviceId')}
PID_MASK = ~0xFFFFFF


def loop_spans(native, role, identity, config):
    """Bind the complete host cycles and their original delegated method sources."""
    root = native/role/'loop'
    paths = [root/'receipt.json', root/'identity.json', root/'stage-timing/receipt.json', root/'stage-timing/spans.jsonl']
    receipt, binding, stage = [load_json(path) for path in paths[:-1]]
    temporal = Path(identity['repo'])/'benchmark/src/temporal'
    values = rows(paths[-1])
    if (receipt['schema'] != 'g2_native_cycle_timing_v1' or receipt['role'] != role or not receipt['complete']
            or receipt['failure'] is not None or not receipt['end_boundary_reached']
            or receipt['first_step'] != config['step']
            or receipt['requested_cycles'] != config['cycle_count']
            or receipt['completed_cycles'] != config['cycle_count']
            or receipt['trace_sha256'] != digest(paths[-1])
            or receipt['stage_receipt_sha256'] != digest(paths[-2])
            or receipt['implementation_sha256'] != digest(bound_file(temporal/'native_cycle_timing.py', identity))
            or binding['schema'] != 'g2_native_cycle_timing_identity_v1'
            or binding['implementation_sha256'] != receipt['implementation_sha256']
            or binding['role'] != role or binding['first_step'] != config['step']
            or binding['cycles'] != config['cycle_count'] or binding['bindings'] != receipt['bindings']
            or binding['sources'] != receipt['sources'] or stage['bindings'] != receipt['bindings']
            or stage['schema'] != 'g2_native_stage_timing_v1' or not stage['nvtx_enabled']
            or stage['implementation_sha256'] != digest(bound_file(temporal/'native_stage_timing.py', identity))
            or stage['trace_sha256'] != receipt['trace_sha256'] or stage['open_spans'] != 0):
        raise ValueError('Native cycle identity, completion or source binding differs')
    for path, checksum in receipt['sources'].items():
        if digest(path) != checksum:
            raise ValueError(f'Native cycle source changed: {path}')
    for item in receipt['bindings']:
        if digest(item['source']) != item['sha256']:
            raise ValueError(f'Native cycle delegated method changed: {item["source"]}')
    by_id = {row['sequence']: row for row in values}
    if len(values) != stage['spans'] or set(by_id) != set(range(len(values))):
        raise ValueError('Native cycle span identifiers are incomplete')
    selected = range(config['step'], config['step']+config['cycle_count'])
    for row in values:
        if (row['status'] != 'completed' or row['step'] not in selected
                or row['wall_ns'] != row['end_ns']-row['start_ns'] or row['wall_ns'] < 0):
            raise ValueError('Native cycle span is interrupted or outside the selected window')
        if row['parent'] is not None:
            parent = by_id[row['parent']]
            if not (parent['sequence'] < row['sequence'] and parent['step'] == row['step']
                    and parent['start_ns'] <= row['start_ns'] <= row['end_ns'] <= parent['end_ns']):
                raise ValueError('Native cycle child escaped its parent')
    roots = sorted((row for row in values if row['parent'] is None), key=lambda row: row['step'])
    if ([row['step'] for row in roots] != list(selected)
            or any(row['stage'] != 'decision_cycle' for row in roots)
            or any(a['end_ns'] > b['start_ns'] for a, b in zip(roots, roots[1:]))
            or not receipt['start_ns'] <= roots[0]['start_ns'] < roots[-1]['end_ns'] <= receipt['end_ns']):
        raise ValueError('Native cycle boundaries are incomplete or reordered')
    return values, paths


def trace_metadata(path, pid, uuid):
    """Read actual GPU workloads separately from CPU API tables on the allocated device."""
    with sqlite3.connect(f'file:{path}?mode=ro', uri=True) as db:
        db.row_factory = sqlite3.Row
        if db.execute('PRAGMA integrity_check').fetchone()[0] != 'ok':
            raise ValueError('Native cycle profiler database integrity failed')
        tables = {row[0] for row in db.execute("SELECT name FROM sqlite_master WHERE type='table'")}
        processes = list(db.execute('SELECT globalPid FROM PROCESSES WHERE pid=?', (pid,)))
        devices = [row['id'] for row in db.execute('SELECT id,uuid FROM TARGET_INFO_GPU')
                   if row['uuid'].removeprefix('GPU-') == uuid.removeprefix('GPU-')]
        if len(processes) != 1 or len(devices) != 1:
            raise ValueError('Native cycle profiler process or GPU identity is ambiguous')
        global_pid, device = processes[0][0], devices[0]
        cuda_devices = {row[0] for row in db.execute(
            'SELECT cudaId FROM TARGET_INFO_CUDA_DEVICE WHERE pid=? AND gpuId=?', (pid, device))} if 'TARGET_INFO_CUDA_DEVICE' in tables else set()
        markers = [dict(row) for row in db.execute(
            'SELECT n.start,n.end,n.globalTid,COALESCE(s.value,n.text) AS tag FROM NVTX_EVENTS n '
            'LEFT JOIN StringIds s ON n.textId=s.id')
            if row['tag'] and (row['tag'].startswith('g2:') or row['tag'] == 'g2_capture_profile')]
        if any(row['globalTid'] & PID_MASK != global_pid for row in markers):
            raise ValueError('Native cycle markers belong to another process')
        diagnostics = [dict(row) for row in db.execute('SELECT * FROM DIAGNOSTIC_EVENT')]
        relevant = [row for row in diagnostics if row['globalPid'] is None or row['globalPid'] < 0 or row['globalPid'] == global_pid]
        concerns = [row for row in relevant if any(text in row['text'].lower() for text in
            ('not all ', 'not supported', 'not be captured', 'might have not', 'overflow', 'dropped', 'lost'))]
        events, inventory = [], {}
        for table, (process_key, device_key) in GPU_TABLES.items():
            inventory[table] = {'present': table in tables, 'process_device_rows': 0}
            if table not in tables:
                continue
            allowed = {device} if table == 'VULKAN_WORKLOAD' else cuda_devices
            for row in db.execute(f'SELECT start,end,{device_key} AS device FROM {table} WHERE {process_key}=?', (global_pid,)):
                if row['device'] in allowed:
                    events.append({'table': table, 'start_ns': row['start'], 'end_ns': row['end'], 'device': row['device']})
                    inventory[table]['process_device_rows'] += 1
        if any(row['end_ns'] is None or row['end_ns'] < row['start_ns'] for row in events):
            raise ValueError('Native cycle GPU workload interval is invalid')
        cpu = {table: db.execute(f'SELECT COUNT(*) FROM {table} WHERE (globalTid & ?)=?', (PID_MASK, global_pid)).fetchone()[0]
               for table in ('VULKAN_API', 'OSRT_API', 'CUPTI_ACTIVITY_KIND_RUNTIME') if table in tables}
        return {'global_pid': global_pid, 'gpu_id': device, 'cuda_devices': sorted(cuda_devices),
                'markers': markers, 'gpu_events': events, 'inventory': inventory, 'cpu_api_counts': cpu,
                'diagnostics': diagnostics, 'completeness_concerns': concerns,
                'session_start': [dict(row) for row in db.execute('SELECT * FROM TARGET_INFO_SESSION_START_TIME')]}


def align(expected, markers):
    """Intersect monotonic clock bounds from host brackets around each NVTX push and pop."""
    observed = [row for row in markers if row['tag'].startswith('g2:')]
    counts = Counter(row['tag'] for row in observed)
    matched = [row for row in observed if row['tag'] in expected and counts[row['tag']] == 1
               and row['end'] is not None and row['end'] >= row['start']]
    low = max((expected[row['tag']]['start_ns']-row['start'] for row in matched), default=None)
    high = min((expected[row['tag']]['end_ns']-row['end'] for row in matched), default=None)
    return {'expected': len(expected), 'observed': len(observed), 'matched': len(matched),
            'missing': sorted(set(expected)-set(counts)), 'extra': sorted(set(counts)-set(expected)),
            'duplicate': sorted(tag for tag, count in counts.items() if count != 1),
            'complete': set(expected) == set(counts) and len(matched) == len(expected),
            'offset_low_ns': low, 'offset_high_ns': high,
            'clock_consistent': low is not None and high is not None and low <= high}


def correlate(raw, readings, cycles, selected, trace, alignment, limit):
    """Report query-window execution overlap with clock uncertainty and capture censoring."""
    outer = [row for row in trace['markers'] if row['tag'] == 'g2_capture_profile']
    usable = (alignment['clock_consistent'] and len(outer) == 1
              and outer[0]['end'] is not None and outer[0]['start'] < outer[0]['end'])
    low, high = alignment['offset_low_ns'], alignment['offset_high_ns']
    selected_indices = {cycle['selected_attempt']: cycle['cycle'] for cycle in cycles}
    results = []
    for index, (attempt, reading) in enumerate(zip(raw, readings, strict=True)):
        query = attempt['query']
        start, end = query['start_ns'], query['end_ns']
        gap = int(limit*1e9)
        logical = selected_indices.get(index)
        stamp = reading['driver_timestamp_us']
        row = {'attempt_index': index, 'cycle': attempt['cycle'], 'attempt': attempt['attempt'],
               'selected': logical is not None, 'selected_status': selected[logical]['status'] if logical is not None else None,
               'query_start_ns': start, 'query_end_ns': end, **reading,
               'driver_monotonic_low_ns': stamp*1000-query['wall_end_ns']+start if stamp is not None else None,
               'driver_monotonic_high_ns': stamp*1000-query['wall_ns']+end if stamp is not None else None,
               'freshness_limit_s': limit, 'window_possible_start_ns': start-gap, 'window_end_ns': end,
               'clock_alignment_available': usable, 'window_intersects_trace': None, 'boundary_censored': None}
        if usable:
            row['window_intersects_trace'] = outer[0]['start']+low < end and outer[0]['end']+high > start-gap
            row['boundary_censored'] = start-gap < outer[0]['start']+high or end > outer[0]['end']+low
        for table in GPU_TABLES:
            events = [event for event in trace['gpu_events'] if event['table'] == table]
            row[table+'_possible_overlap'] = sum(event['end_ns']+high > start-gap and event['start_ns']+low < end
                for event in events) if usable and row['window_intersects_trace'] else None
            row[table+'_definite_overlap'] = sum(event['end_ns']+low > end-gap and event['start_ns']+high < start
                for event in events) if usable and row['window_intersects_trace'] else None
        results.append(row)
    return results


def run(attempt, output):
    """Retain complete trace diagnostics even when GPU inactivity cannot be established."""
    attempt, output = Path(attempt).resolve(), Path(output).resolve()
    print(f'Native cycle GPU audit starting attempt={attempt} output={output} workload=scalar_metadata', flush=True)
    identity, size = source_binding(attempt)
    bound_file(__file__, identity)
    native, timeline = attempt/'run/native', attempt/'run/timeline'
    role = load_json(native/'arm-result.json')['role']
    config = size['timeline']
    if config['ranges'] != 1 or config['cycle_count'] <= 0:
        raise ValueError('Native cycle audit requires one complete-cycle profiler window')
    launch = load_json(timeline/'launch.json')
    helper = Path(identity['repo'])/'benchmark/src/temporal/native_timeline.py'
    if (launch['configuration'] != config or launch['implementation_sha256'] != digest(bound_file(helper, identity))
            or digest(config['binary']) != config['binary_sha256'] or launch['nvtx_registered_only'] != '0'):
        raise ValueError('Native cycle profiler launch identity changed')
    spans, _, sources = validate_spans(native, role, identity, size)
    loops, loop_paths = loop_spans(native, role, identity, config)
    expected = {f'g2:{label}:{row["step"]}:{row["sequence"]}:{row["stage"]}:{row["detail"]}': row
                for label, values in ((role, spans), ('loop', loops)) for row in values
                if config['step'] <= row['step'] < config['step']+config['cycle_count']}
    databases, reports = sorted(timeline.glob('*.sqlite')), sorted(timeline.glob('*.nsys-rep'))
    if len(databases) != 1 or len(reports) != 1 or databases[0].stem != reports[0].stem:
        raise ValueError('Native cycle profiler omitted or duplicated its report')
    output.mkdir(parents=True, exist_ok=False)
    activity = qualify(attempt, output/'activity.json', role=role)
    if activity['job'] != (attempt/'job_id.txt').read_text().strip() or activity['uuid'] != size['device_uuid']:
        raise ValueError('Native cycle sampler job or allocated GPU differs')
    trace = trace_metadata(databases[0], activity['parent_pid'], activity['uuid'])
    alignment = align(expected, trace['markers'])
    outer = [row for row in trace['markers'] if row['tag'] == 'g2_capture_profile']
    outer_complete = len(outer) == 1 and outer[0]['end'] is not None and outer[0]['start'] < outer[0]['end']
    gpu_tables_present = all(value['present'] for value in trace['inventory'].values())
    retry = activity['nvml']['retry']
    raw_path = native/'process-activity/nvml-attempts.jsonl'
    queries = correlate(rows(raw_path), retry['attempt_readings'], retry['cycles'], activity['nvml']['readings'],
                        trace, alignment, activity['nvml']['age_limit_s'])
    write_csv(output/'queries.csv', queries)
    install(output/'trace.json', trace)
    bound = [*sources.values(), *loop_paths, *databases, *reports, timeline/'launch.json',
             attempt/'probe-identity.json', native/'arm-result.json', native/'process-activity/receipt.json', raw_path,
             native/'process-activity/nvml.jsonl', native/'process-activity/nvml-cycles.jsonl',
             output/'activity.json', output/'trace.json', output/'queries.csv']
    visible = [row for row in queries if row['window_intersects_trace']]
    summary = {'schema': 'g2_native_cycle_gpu_audit_v1', 'metadata_verified': True, 'role': role,
        'job': activity['job'], 'pid': activity['parent_pid'], 'uuid': activity['uuid'], 'configuration': config,
        'marker_alignment': alignment, 'queries': len(queries), 'queries_intersecting_trace': len(visible),
        'intersecting_statuses': dict(Counter(row['status'] for row in visible)),
        'boundary_censored_queries': sum(bool(row['boundary_censored']) for row in visible),
        'activity_qualified': activity['qualified'], 'trace_completeness_concerns': trace['completeness_concerns'],
        'outer_range_complete': outer_complete, 'gpu_tables_present': gpu_tables_present,
        'gpu_timestamp_loss_reported': any('excess events will not be captured' in row['text'] for row in trace['diagnostics']),
        'absence_proves_idle': False, 'nvml_contract_violation_established': False,
        'comparison_inconclusive': (not alignment['complete'] or not alignment['clock_consistent']
            or not outer_complete or not gpu_tables_present or not trace['cuda_devices'] or bool(trace['completeness_concerns'])),
        'sources': {str(path): digest(path) for path in bound}, 'implementation_sha256': digest(__file__),
        'qualification': 'GPU workload intervals are process and device scoped; CPU API duration is separate. Positive overlap records execution, not SM occupancy or a required nonzero NVML sample. Query and driver timestamp clocks retain uncertainty. Missing execution cannot prove idle, and this diagnostic never relaxes freshness or trajectory acceptance.'}
    install(output/'receipt.json', summary)
    print(f'Native cycle GPU audit markers_complete={alignment["complete"]} clock_consistent={alignment["clock_consistent"]} visible_queries={len(visible)} activity_qualified={activity["qualified"]} output={output}', flush=True)
    return summary


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--attempt', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    run(args.attempt, args.output)
