"""Bind factorial host-phase evidence to original NVML queries without GPU attribution."""
import argparse
from collections import Counter, defaultdict
import csv
import json
import math
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'temporal'))
from factorial_activity_admission import qualify
from handoff import digest, install, load_json
from verify_native_warmup import bound_file


def rows(path):
    """Read retained metadata without opening image or tensor payloads."""
    return [json.loads(line) for line in Path(path).read_text().splitlines()]


def write_csv(path, records):
    """Atomically write an explicitly named metadata table to a fresh audit directory."""
    if not records:
        raise ValueError(f'Factorial timing table is empty: {path}')
    temporary = path.with_suffix('.tmp')
    with temporary.open('x', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)
    temporary.replace(path)


def source_binding(attempt):
    """Require the original attempt, harness and actual audit implementation bytes."""
    identity = load_json(attempt/'probe-identity.json')
    repo = Path(identity['repo'])
    if repo.resolve() != Path(__file__).resolve().parents[3]:
        raise ValueError('Factorial phase audit must use the source-bound personal clone')
    bound_file(__file__, identity)
    bound_file(Path(__file__).with_name('factorial_activity_admission.py'), identity)
    size = load_json(bound_file(attempt/'configuration/sizing.json', identity))
    submission = load_json(bound_file(attempt/'submission.json', identity))
    if identity['commit'] != size['code_sha'] or submission['commit'] != identity['commit']:
        raise ValueError('Factorial timing attempt commits differ')
    for name, checksum in size['source_tree'].items():
        path = bound_file(repo/name, identity)
        if digest(path) != checksum:
            raise ValueError(f'Factorial timing source changed: {path}')
    harness_path = bound_file(size['native_harness']['path'], identity)
    if digest(harness_path) != size['native_harness']['sha256']:
        raise ValueError('Factorial timing harness changed')
    harness = load_json(harness_path)
    for name, checksum in harness['files'].items():
        path = bound_file(harness_path.parent/name, identity)
        if digest(path) != checksum:
            raise ValueError(f'Factorial timing exported harness changed: {path}')
    return identity, size


def validate_spans(native, role, identity, size):
    """Require complete nested phases around every original control callback."""
    root = native/role/'stage-timing'
    receipt, stage_identity = load_json(root/'receipt.json'), load_json(root/'identity.json')
    phase = load_json(root/'capture-phases.json')
    temporal = Path(identity['repo'])/'benchmark/src/temporal'
    sources = {'trace':root/'spans.jsonl', 'receipt':root/'receipt.json', 'identity':root/'identity.json',
               'phases':root/'capture-phases.json', 'controls':native/role/'controls/result.json',
               'factorial_spans':native/role/'factorial-activity/spans.jsonl',
               'factorial_receipt':native/role/'factorial-activity/receipt.json',
               'control_identity':native/role/'controls/decisions/identity.json'}
    if (receipt['schema'] != 'g2_native_stage_timing_v1' or receipt['open_spans'] != 0
            or receipt['trace_sha256'] != digest(sources['trace'])
            or receipt['implementation_sha256'] != digest(bound_file(temporal/'native_stage_timing.py', identity))
            or stage_identity['schema'] != 'g2_native_factorial_stage_timing_v1'
            or stage_identity['implementation_sha256'] != digest(bound_file(temporal/'native_factorial_stage_timing.py', identity))
            or stage_identity['role'] != role or receipt['bindings'] != stage_identity['bindings']
            or stage_identity['clock'] != load_json(sources['control_identity'])['clock']):
        raise ValueError('Factorial stage timing identity, completion or source differs')
    for path, checksum in stage_identity['sources'].items():
        if digest(bound_file(path, identity)) != checksum:
            raise ValueError(f'Factorial timing helper changed: {path}')
    if (phase['schema'] != 'g2_capture_phases_v1' or phase['completion_mode'] != 'updates'
            or phase['implementation_sha256'] != digest(bound_file(temporal/'native_capture_phases.py', identity))
            or not phase['original_statements_preserved'] or phase['png_tail_deferred'] or phase['native_api'] is not None):
        raise ValueError('Factorial timing changed the native capture completion path')
    for binding in receipt['bindings']:
        if digest(binding['source']) != binding['sha256']:
            raise ValueError(f'Factorial timed method source changed: {binding["source"]}')
    values, callbacks = rows(sources['trace']), rows(sources['factorial_spans'])
    controls = load_json(sources['controls'])
    count = controls['decisions']
    if type(count) is not int or count <= 0 or count != size['probe_steps']['value'] or not controls['damage_restored']:
        raise ValueError('Factorial timing control completion differs from the planned prefix')
    by_id = {row['sequence']:row for row in values}
    if len(values) != receipt['spans'] or len(by_id) != len(values) or set(by_id) != set(range(len(values))):
        raise ValueError('Factorial timing omitted or duplicated span identifiers')
    children = defaultdict(list)
    for row in values:
        if (type(row['start_ns']) is not int or type(row['end_ns']) is not int
                or row['wall_ns'] != row['end_ns']-row['start_ns'] or row['wall_ns'] < 0
                or row['step'] not in range(count) or row['thread_cpu_ns'] < 0
                or not math.isfinite(row['process_cpu_s']) or row['process_cpu_s'] < 0):
            raise ValueError('Factorial timing contains invalid clocks, counters or steps')
        recovered = row['stage'] == 'png_decode_validation' and row['status'] == 'interrupted'
        if row['status'] != 'completed' and not recovered:
            raise ValueError('Factorial timing contains an interrupted native stage')
        if row['parent'] is not None:
            parent = by_id[row['parent']]
            if (parent['sequence'] >= row['sequence'] or parent['step'] != row['step']
                    or not parent['start_ns'] <= row['start_ns'] <= row['end_ns'] <= parent['end_ns']):
                raise ValueError('Factorial timing child escaped its parent')
            children[row['parent']].append(row)
    roots = sorted((r for r in values if r['parent'] is None), key=lambda r:r['step'])
    if (len(roots) != count or [r['step'] for r in roots] != list(range(count))
            or any(r['stage'] != 'before_step' for r in roots)
            or any(a['end_ns'] > b['start_ns'] for a,b in zip(roots,roots[1:]))):
        raise ValueError('Factorial timing root census or callback order differs')
    if len(callbacks) != count:
        raise ValueError('Factorial activity and stage timing decision counts differ')
    for outer, callback in zip(roots, callbacks, strict=True):
        if (callback['step'] != outer['step'] or callback['role'] != role or callback['status'] != 'completed'
                or not outer['start_ns'] <= callback['start_ns'] < callback['end_ns'] <= outer['end_ns']):
            raise ValueError('Original factorial callback escaped its outer stage')
    for row in values:
        nested = sorted(children[row['sequence']], key=lambda r:r['start_ns'])
        if any(a['end_ns'] > b['start_ns'] for a,b in zip(nested,nested[1:])):
            raise ValueError('Factorial timing siblings overlap')
        row['exclusive_wall_ns'] = row['wall_ns']-sum(child['wall_ns'] for child in nested)
        if row['stage'] == 'renderer_capture':
            expected = ['renderer_settings','viewport_configuration','viewport_wait','render_product_validation','png_readback_write_decode']
            if [child['stage'] for child in nested] != expected:
                raise ValueError('Factorial renderer phases are missing or reordered')
            parts = sorted(children[nested[-1]['sequence']], key=lambda r:r['start_ns'])
            if [child['stage'] for child in parts] != ['capture_request','capture_future_wait','png_persistence_completion']:
                raise ValueError('Factorial PNG completion phases are missing or reordered')
            decode = sorted((r for r in children[parts[-1]['sequence']] if r['stage'] == 'png_decode_validation'), key=lambda r:r['start_ns'])
            if not decode or decode[-1]['status'] != 'completed' or any(r['status'] != 'interrupted' for r in decode[:-1]):
                raise ValueError('Factorial PNG evidence lacks successful final decoding')
    if sum(r['wall_ns'] for r in roots) != sum(r['exclusive_wall_ns'] for r in values):
        raise ValueError('Factorial timing partition does not conserve callback wall time')
    required = {'capture','native_capture','renderer_capture','observation_preparation','decision'}
    for outer in roots:
        if not required <= {r['stage'] for r in values if r['step'] == outer['step']}:
            raise ValueError('Factorial decision omitted required measured phases')
    return values, children, sources


def query_context(query, spans, children):
    """Describe the host phase enclosing a query, never the GPU work behind its counter."""
    start, end = query['start_ns'], query['end_ns']
    contained = [r for r in spans if r['start_ns'] <= start < end <= r['end_ns']]
    if not contained:
        overlap = any(r['start_ns'] < end and start < r['end_ns'] for r in spans)
        return {'context':'phase_boundary' if overlap else 'outside_callbacks', 'stage':None, 'step':None, 'sequence':None}
    selected = min(contained, key=lambda r:(r['wall_ns'], -r['sequence']))
    boundary = any(r['start_ns'] < end and start < r['end_ns'] for r in children[selected['sequence']])
    return {'context':'phase_boundary' if boundary else 'enclosed', 'stage':selected['stage'],
            'step':selected['step'], 'sequence':selected['sequence']}


def run(attempt, output):
    """Audit source-bound scalar metadata and preserve an explicit activity refusal."""
    attempt, output = Path(attempt).resolve(), Path(output).resolve()
    print(f'Factorial host-phase audit starting attempt={attempt} output={output} workload=scalar_metadata', flush=True)
    identity, size = source_binding(attempt)
    native = attempt/'run/native'
    result = load_json(native/'arm-result.json')
    role = result['role']
    if role not in ('challenge','healthy_control') or result['decisions'] != size['probe_steps']['value']:
        raise ValueError('Factorial timing selected arm or decision census differs')
    spans, children, sources = validate_spans(native, role, identity, size)
    output.mkdir(parents=True, exist_ok=False)
    activity = qualify(attempt, output/'activity.json', role=role)
    if activity['job'] != (attempt/'job_id.txt').read_text().strip() or activity['uuid'] != size['device_uuid']:
        raise ValueError('Factorial timing job or allocated device differs')
    queries = rows(native/'process-activity/nvml.jsonl')
    contexts = []
    for index, (query, reading) in enumerate(zip(queries, activity['nvml']['readings'], strict=True)):
        context = query_context(query, spans, children)
        steady = any(w['begin_ns'] <= query['end_ns'] <= w['end_ns'] for w in activity['nvml']['phases'])
        contexts.append({'query_index':index, 'query_start_ns':query['start_ns'], 'query_end_ns':query['end_ns'],
            'steady':steady, **context, 'status':reading['status'], 'age_s':reading['age_s'],
            'driver_timestamp_us':reading['driver_timestamp_us'], 'driver_sm_percent':reading['sm_percent']})
    counts = Counter((r['context'],r['stage'],r['status']) for r in contexts if r['steady'])
    tables = {'stages':output/'stages.csv', 'queries':output/'query-context.csv'}
    stage_rows = [{key:value for key,value in r.items() if key != 'metrics'} for r in spans]
    write_csv(tables['stages'], stage_rows)
    write_csv(tables['queries'], contexts)
    sources.update(probe_identity=attempt/'probe-identity.json', arm_result=native/'arm-result.json',
                   activity=output/'activity.json', sampler=native/'process-activity/receipt.json',
                   nvml=native/'process-activity/nvml.jsonl')
    report = {'schema':'g2_factorial_stage_audit_v1', 'metadata_verified':True, 'role':role,
        'job':activity['job'], 'decisions':result['decisions'], 'spans':len(spans), 'queries':len(contexts),
        'activity_qualified':activity['qualified'], 'full_mission_accepted':False,
        'steady_query_contexts':[{'context':key[0], 'stage':key[1], 'status':key[2], 'count':count} for key,count in counts.items()],
        'sources':{str(path):digest(path) for path in sources.values()},
        'tables':{name:{'path':str(path), 'sha256':digest(path)} for name,path in tables.items()},
        'implementation_sha256':digest(__file__),
        'qualification':'Host phase at query time only; original driver timestamp and SM counter remain separate. Renderer waits and CPU progress are not GPU execution, and phase correlation does not relax NVML freshness or admission.'}
    install(output/'receipt.json', report)
    print(f'Factorial host-phase audit verified={True} role={role} decisions={result["decisions"]} spans={len(spans)} queries={len(contexts)} activity_qualified={activity["qualified"]} output={output}', flush=True)
    return report


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--attempt', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    run(args.attempt, args.output)
