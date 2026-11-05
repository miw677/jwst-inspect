"""Bind prospective monitoring diagnostics to their actual native collection."""
import json
import math
import os
from pathlib import Path

from bind_native_monitoring import binding
from handoff import digest, install, load_json
from native_nvml_activity import reading, verify, query_count
from native_nvml_policy import recorded, validate
from native_nvml_retry import verify as verify_attempts


def lines(path):
    """Read retained JSON records without replacing missing or malformed evidence."""
    return [json.loads(line) for line in Path(path).read_text().splitlines()]


def require(condition, message):
    """Name a failed evidence binding before any verification receipt is installed."""
    if not condition:
        raise ValueError(message)


def reference(path):
    """Bind an existing artifact to its complete bytes."""
    path = Path(path).resolve()
    return {'path': str(path), 'sha256': digest(path), 'bytes': path.stat().st_size}


def override_refusals(receipt):
    """Exercise real receipt guards with changed controls and restore the environment."""
    knobs = {'collector_gap_limit_s': 'G2_NVML_COLLECTOR_MAX_GAP_S',
             'driver_age_limit_s': 'G2_NVML_DRIVER_MAX_AGE_S',
             'retry_budget_s': 'G2_NVML_RETRY_BUDGET_S', 'retry_interval_s': 'G2_NVML_RETRY_INTERVAL_S'}
    results = {}
    for field, knob in knobs.items():
        original = os.environ.get(knob)
        changed = math.nextafter(receipt['nvml_retry'][field], math.inf)
        require(math.isfinite(changed), f'No finite changed control for {knob}')
        try:
            os.environ[knob] = str(changed)
            try:
                recorded(receipt)
            except ValueError as error:
                message = str(error)
                require(message == f'NVML policy override differs from retained collection: {knob}',
                        f'Changed control produced an unrelated refusal: {knob}: {message}')
                results[knob] = {'recorded': receipt['nvml_retry'][field], 'requested': changed,
                                 'refused': True, 'type': type(error).__name__, 'message': message}
            else:
                raise ValueError(f'Changed monitoring control was accepted: {knob}')
        finally:
            if original is None:
                os.environ.pop(knob, None)
            else:
                os.environ[knob] = original
        require(os.environ.get(knob) == original, f'Monitoring environment was not restored: {knob}')
        results[knob]['environment_restored'] = True
    return results


def fault_evidence(native, output, role, harness, receipt, native_files):
    """Require retained partial captures and the actual rejected callback boundary."""
    path = output/'sampler-failure-verification.json'
    result = load_json(path)
    require(result['passed'] is True and result['checks'] and all(v is True for v in result['checks'].values()),
            'Real collector failure verification did not pass')
    require(receipt['completed'] is False and receipt['failure'] == {
        'type': 'RuntimeError', 'message': 'Native continuous pmon stopped emitting samples'},
        'Candidate fault did not produce the expected collector-stall refusal')
    for name, checksum in result['sources'].items():
        require(digest(output/name) == checksum, f'Fault verification source changed: {name}')
    callbacks = lines(native/role/'factorial-activity/spans.jsonl')
    bound = load_json(native/role/'factorial-activity/receipt.json')
    owner = lines(native/'process-activity/owner-failure.jsonl')
    require(callbacks and owner and callbacks[-1]['status'] == 'interrupted'
            and any(row['status'] == 'completed' for row in callbacks)
            and bound['failed'] is True and bound['spans'] == len(callbacks)
            and bound['trace_sha256'] == digest(native/role/'factorial-activity/spans.jsonl')
            and not (native/'arm-result.json').exists(), 'Fault callback or partial capture evidence differs')
    require(all(row['start_ns'] <= owner[0]['monotonic_ns'] for row in callbacks),
            'Native callbacks continued after the sampler refusal')
    require(any(name.startswith(role+'/') and name.endswith('.png') for name in native_files),
            'Fault diagnostic retained no partial rendered captures')
    trace = native/role/'stage-timing'
    timed = bool(harness.get('factorial_stage_timing_sha256'))
    stage = {'required': timed, 'recorded': trace.exists(), 'interrupted': None}
    if timed or trace.exists():
        timing, identity = load_json(trace/'receipt.json'), load_json(trace/'identity.json')
        spans = lines(trace/'spans.jsonl')
        outer = sorted((row for row in spans if row['stage'] == 'before_step'), key=lambda row: row['start_ns'])
        require(timing['open_spans'] == 0 and timing['spans'] == len(spans)
                and timing['trace_sha256'] == digest(trace/'spans.jsonl')
                and timing['bindings'] == identity['bindings'] and identity['role'] == role
                and identity['implementation_sha256'] == harness.get('factorial_stage_timing_sha256')
                and outer and outer[-1]['status'] == 'interrupted'
                and outer[-1]['step'] == callbacks[-1]['step'], 'Interrupted stage trace is absent or inconsistent')
        stage.update(interrupted=True, spans=len(spans), interrupted_step=outer[-1]['step'])
    return {'verification': reference(path), 'checks': result['checks'], 'callback_count': len(callbacks),
            'failure': receipt['failure'], 'stage_trace': stage, 'qualified': False}


def run(attempt, mode):
    """Verify a bounded candidate without admitting a ladder or a complete trajectory."""
    attempt = Path(attempt).resolve()
    output, native = attempt/'run', attempt/'run/native'
    sampler = native/'process-activity'
    repo = Path(__file__).resolve().parents[3]
    candidate = load_json(attempt/'monitoring-candidate.json')
    spec, identity = load_json(attempt/'submission.json'), load_json(attempt/'probe-identity.json')
    size = load_json(attempt/'configuration/sizing.json')
    receipt, collected = load_json(sampler/'receipt.json'), load_json(sampler/'identity.json')
    env = spec['environment']
    print(f'Monitoring candidate verification attempt={attempt} mode={mode} job={receipt["job"]}', flush=True)
    require(mode in ('normal', 'fault') and candidate['mode'] == mode, 'Monitoring candidate mode differs')
    require(Path(env['G2_OPERATING_REPO']).resolve() == repo == Path(identity['repo']).resolve()
            and spec['commit'] == identity['commit'] == size['code_sha'], 'Candidate repository identity differs')
    frozen = binding(env, overrides={})
    policy = recorded(receipt)
    baseline = validate(candidate['baseline_policy'], policy['cadence_s'])
    require(policy == candidate['policy'] == size['nvml_policy'] == identity['nvml_policy'] == frozen['nvml_policy']
            and all(receipt.get(key) == value for key, value in collected.items()), 'Candidate collection policy differs')
    explicit = frozen['nvml_sampler_environment']
    require(explicit == size['nvml_sampler_environment'] == identity['nvml_sampler_environment']
            and all(env.get(key) == value and os.environ.get(key) == value for key, value in explicit.items()),
            'Candidate monitoring environment differs from its explicit binding')
    flatness = candidate['flatness_fraction']
    require(type(flatness) in (int, float) and math.isfinite(flatness) and flatness > 0
            and identity['flatness_fraction'] == flatness
            and float(env['GPU_PREFLIGHT_LADDER_FLAT_FRAC']) == flatness
            and float(os.environ['GPU_PREFLIGHT_LADDER_FLAT_FRAC']) == flatness, 'Candidate flatness binding differs')
    fields = ('cadence_s', 'retry_interval_s', 'retry_budget_s')
    limits = ('collector_gap_limit_s', 'driver_age_limit_s')
    require(all(policy[key] == baseline[key] for key in fields)
            and all(policy[key] >= baseline[key] for key in limits)
            and any(policy[key] > baseline[key] for key in limits),
            'Candidate may change only prospective coverage and driver-age limits')
    skipped = attempt/'evidence.ipynb'
    required = [attempt/'monitoring-candidate.json', attempt/'submission.json', attempt/'configuration/sizing.json',
                attempt/'evidence.py', Path(__file__).resolve(), Path(size['native_harness']['path'])]
    require(all(str(path) in identity['files'] for path in required), 'Candidate input is absent from the prospective identity')
    for name, checksum in identity['files'].items():
        if Path(name).resolve() != skipped:
            require(digest(name) == checksum, f'Prospective candidate input changed: {name}')
    for name, checksum in size['source_tree'].items():
        require(identity['files'].get(str(repo/name)) == checksum and digest(repo/name) == checksum,
                f'Candidate native implementation binding differs: {name}')
    temporal = repo/'benchmark/src/temporal'
    sources = {'implementation_sha256': 'native_process_activity.py', 'stream_implementation_sha256': 'native_pmon_stream.py',
               'nvml_implementation_sha256': 'native_nvml_activity.py', 'nvml_policy_implementation_sha256': 'native_nvml_policy.py',
               'nvml_retry_implementation_sha256': 'native_nvml_retry.py'}
    require(all(receipt[key] == digest(temporal/name) for key, name in sources.items()), 'Collected sampler implementation differs')
    started = load_json(native/'started.json')
    require(receipt['job'] == os.environ['SLURM_JOB_ID'] == started['job_id']
            and receipt['uuid'] == started['gpu_uuid'] == size['device_uuid'], 'Candidate job or device identity differs')
    for name, key in (('nvml.jsonl', 'nvml_sha256'), ('samples.jsonl', 'samples_sha256'), ('stream.json', 'stream_sha256')):
        require(digest(sampler/name) == receipt[key], f'Collected monitor file changed: {name}')
    stream = load_json(sampler/'stream.json')
    for name, key in (('stream-events.jsonl', 'events_sha256'), ('pmon.stdout', 'stdout_sha256'), ('pmon.stderr', 'stderr_sha256')):
        require(digest(sampler/name) == stream[key], f'Collected pmon evidence changed: {name}')
    selected = lines(sampler/'nvml.jsonl')
    require(len(selected) == query_count(receipt) and selected, 'Candidate selected query census differs')
    retry = verify_attempts(sampler, receipt, selected, policy['collector_gap_limit_s'])
    refusals = override_refusals(receipt)
    require(recorded(receipt) == policy, 'Candidate policy differs after override refusals')
    native_files = {str(path.relative_to(native)): digest(path) for path in sorted(native.rglob('*')) if path.is_file()}
    role = env['G2_NATIVE_ARM']
    harness = load_json(size['native_harness']['path'])
    require(digest(size['native_harness']['path']) == size['native_harness']['sha256'], 'Candidate harness changed')
    normal, fault, active_queries = None, None, set()
    if mode == 'normal':
        path = output/'arm-measurement/receipt.json'
        measurement = load_json(path)
        activity = load_json(output/'arm-measurement/activity.json')
        nvml = activity['nvml']
        windows = [{key: phase[key] for key in ('role', 'first_callback_ns', 'begin_ns', 'end_ns', 'warmup_s')}
                   for phase in nvml['phases']]
        current = verify(sampler, receipt, min(w['begin_ns'] for w in windows), max(w['end_ns'] for w in windows),
                         policy['collector_gap_limit_s'], nvml['collector_coverage']['minimum_queries'], windows=windows)
        require(measurement['native_files'] == native_files and measurement['activity'] == activity and current == nvml
                and receipt['completed'] is True and receipt['failure'] is None
                and measurement['role'] == role and measurement['decisions'] == size['probe_steps']['value']
                and measurement['sources'] == size['source_tree']
                and measurement['harness_sha256'] == size['native_harness']['sha256']
                and measurement['qualified'] == all(measurement['checks'].values())
                and measurement['checks']['activity'] == activity['qualified']
                and nvml['qualified'] == (nvml['collector_coverage']['qualified'] and nvml['driver_freshness']['qualified']),
                'Candidate measurement or independent verdict conjunction differs')
        active_queries = {row['query_ns'] for row in nvml['active']}
        normal = {'measurement': reference(path), 'checks': measurement['checks'], 'qualified': measurement['qualified'],
                  'activity_qualified': activity['qualified'], 'unavailable_memory_samples': activity['unavailable_memory_samples'],
                  'collector_coverage': nvml['collector_coverage'], 'driver_freshness': nvml['driver_freshness'],
                  'decisions': measurement['decisions'], 'throughput': measurement['throughput']}
    else:
        fault = fault_evidence(native, output, role, harness, receipt, native_files)
    boundary = []
    for index, (row, cycle) in enumerate(zip(selected, retry['cycles'], strict=True)):
        value = reading(row, policy['driver_age_limit_s'])
        if value['status'] == 'available' and baseline['driver_age_limit_s'] < value['age_s'] <= policy['driver_age_limit_s']:
            boundary.append({'selected_index': index, **value, 'baseline_status': reading(row, baseline['driver_age_limit_s'])['status'],
                             'selected_status': cycle['status'], 'in_qualification_window': value['query_ns'] in active_queries})
    paths = required+[attempt/'probe-identity.json', sampler/'receipt.json', sampler/'identity.json',
                      sampler/'nvml.jsonl', sampler/'nvml-attempts.jsonl', sampler/'nvml-cycles.jsonl',
                      output/('arm-measurement/receipt.json' if mode == 'normal' else 'sampler-failure-verification.json')]
    report = {'schema': 'g2_monitoring_candidate_verification_v1', 'mode': mode, 'job': receipt['job'],
              'parent_pid': receipt['parent_pid'], 'uuid': receipt['uuid'], 'policy': policy, 'baseline_policy': baseline,
              'flatness_fraction': flatness, 'passed': True, 'normal': normal, 'fault': fault,
              'override_refusals': refusals, 'selected_queries': len(selected), 'raw_attempts': retry['attempts'],
              'changed_boundary_readings': boundary, 'changed_boundary_exercised': bool(boundary),
              'changed_boundary_exercised_in_qualification': any(row['in_qualification_window'] for row in boundary),
              'native_files': native_files, 'references': {str(path): reference(path) for path in paths},
              'prospective_input_files_verified': len(identity['files'])-int(str(skipped) in identity['files']),
              'notebook_execution_verification_pending': True, 'ladder_admitted': False, 'full_flight_admitted': False,
              'qualification': 'Bounded prospective monitoring evidence only; changed-boundary observations retain actual retry status. No alternative collection is replayed, and notebook completion, ladder qualification and full trajectories remain separate.'}
    target = output/'monitoring-candidate-verification.json'
    install(target, report)
    print(f'Monitoring candidate verified mode={mode} boundary_readings={len(boundary)} scoped_qualified={normal["qualified"] if normal else False} output={target}', flush=True)
    return report
