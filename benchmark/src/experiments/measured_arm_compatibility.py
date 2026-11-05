"""Bind measured readiness and timing adapters to unchanged scientific dependencies."""
import ast
import csv
import json
import os
from pathlib import Path
import subprocess

from full_flight_launch import digest, load, write
from separate_arm_compatibility import imports


def checked(path, checksum, refs):
    """Retain the exact source or evidence bytes required by this comparison."""
    path = Path(path)
    if digest(path) != checksum:
        raise ValueError(f'Measured compatibility input changed: {path}')
    refs[str(path)] = checksum
    return path


def without_body(path, name):
    """Ignore one offline body while preserving its signature and import-time effects."""
    tree = ast.parse(Path(path).read_text())
    functions = [node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == name]
    if len(functions) != 1:
        raise ValueError(f'Expected one offline function: {name}')
    functions[0].body = [ast.Pass()]
    return tree



def reader_runtime(path, *, independent):
    """Preserve the native reader while excluding separately bound offline evaluation."""
    tree = without_body(path, 'verify')
    if independent:
        helpers = [node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == 'evaluate']
        if len(helpers) != 1:
            raise ValueError('Independent policy requires exactly one offline evaluator')
        tree.body.remove(helpers[0])
    return tree


def retry_runtime(old, new):
    """Require the exact reviewed collector split between driver age and retry budget."""
    from prepare_live_delivery import replace
    before, after = without_body(old, 'verify'), without_body(new, 'verify')
    parameters = [node for node in before.body if isinstance(node, ast.FunctionDef) and node.name == 'parameters']
    if len(parameters) != 1:
        raise ValueError('Expected the original coupled monitoring policy')
    before.body.remove(parameters[0])
    for name in ('math', 'os'):
        imports = [node for node in before.body if isinstance(node, ast.Import) and [item.name for item in node.names] == [name]]
        if len(imports) != 1:
            raise ValueError(f'Original monitoring import differs: {name}')
        before.body.remove(imports[0])
    position = next(index for index, node in enumerate(before.body) if isinstance(node, ast.ImportFrom) and node.module == 'native_nvml_activity')
    before.body.insert(position+1, ast.ImportFrom(module='native_nvml_policy', names=[ast.alias(name='parameters'), ast.alias(name='recorded')], level=0))
    helpers = ast.parse('''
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
''').body
    position = next(index for index, node in enumerate(before.body) if isinstance(node, ast.ClassDef) and node.name == 'Collector')
    before.body[position:position] = helpers
    collector = before.body[position+len(helpers)]
    original = Path(old).read_text()
    methods = [node for node in collector.body if isinstance(node, ast.FunctionDef) and node.name == 'sample']
    if len(methods) != 1:
        raise ValueError('Expected one original collector sampling method')
    source = ast.get_source_segment(original, methods[0])
    source = replace(source, "self.policy['gap_limit_s']", "self.policy['driver_age_limit_s']")
    source = replace(source, "deadline = (self.previous if self.previous is not None else first['end_ns']) + int(limit*1e9)", "due = deadline(self.previous, first['end_ns'], self.policy)")
    source = replace(source, '< deadline:', '< due:')
    source = replace(source, '>= deadline:', '>= due:')
    start = source.index("        status = 'retry_deadline_exceeded'")
    end = source.index('        self.cycles.write', start)
    source = source[:start] + "        cycle = cycle_record(self.count, first_index, attempts, self.previous, first, row, self.policy)\n        status = cycle['status']\n" + source[end:]
    collector.body[collector.body.index(methods[0])] = ast.parse(source).body[0]
    if ast.dump(before) != ast.dump(after):
        raise ValueError('Native retry collector differs beyond the reviewed independent-policy transformation')


def completed(attempt, refs):
    """Require successful scheduler steps and complete executed notebook evidence."""
    job = (attempt/'job_id.txt').read_text().strip()
    accounting = subprocess.check_output(['sacct', '-j', job, '--parsable2', '--format=JobID,State,ExitCode'], text=True)
    rows = list(csv.DictReader(accounting.splitlines(), delimiter='|'))
    if (not {job, job+'.batch', job+'.0'} <= {row['JobID'] for row in rows}
            or any(row['State'] != 'COMPLETED' or row['ExitCode'] != '0:0' for row in rows)):
        raise ValueError(f'Measured compatibility proof did not complete: {job}')
    cells = [cell for cell in load(attempt/'evidence.ipynb')['cells'] if cell['cell_type'] == 'code']
    if not cells or any(cell['execution_count'] is None or not cell['outputs'] or any(row['output_type'] == 'error' for row in cell['outputs']) for cell in cells):
        raise ValueError('Measured compatibility requires the complete executed notebook')
    identity = load(attempt/'probe-identity.json')
    for path in (attempt/'submission.json', attempt/'configuration/sizing.json', attempt/'evidence.py'):
        checked(path, identity['files'][str(path)], refs)
    for path in (attempt/'job_id.txt', attempt/'evidence.ipynb', attempt/'probe-identity.json'):
        refs[str(path)] = digest(path)
    return {'job':job, 'accounting':accounting}


def environment(attempt):
    """Normalize only attempt, repository and harness paths and measured task threads."""
    spec = load(attempt/'submission.json')['environment']
    values = {}
    for key, value in spec.items():
        if key == 'G2_NATIVE_TASK_THREADS':
            continue
        for original, replacement in ((str(attempt), '{attempt}'), (spec['G2_OPERATING_HARNESS'], '{harness}'), (spec['G2_OPERATING_REPO'], '{repo}')):
            value = value.replace(original, replacement)
        values[key] = value
    return values


def transformed(source):
    """Reconstruct only the reviewed readiness, timing and separate-arm edits."""
    from prepare_live_delivery import replace
    from native_separate_arm import adapt
    source = replace(source, 'from native_factorial_activity import ActivityCallbacks as Group3PilotCallbacks',
                     'from native_factorial_stage_timing import TimedActivityCallbacks as Group3PilotCallbacks')
    source = replace(source, '            stack.callback(callbacks.close)',
                     '            stack.callback(callbacks.close)\n            callbacks.bind_loop(recorder, control)')
    source = replace(source, '    from interface.isaac.isaac_simulation_adapter import _warmup_overview',
                     '    from native_viewport_warmup import warmup as _warmup_overview')
    source = replace(source, '_warmup_overview(viewport, environment, recorder, control)',
                     "_warmup_overview(viewport, environment, recorder, control, root/'warmup')")
    return adapt(source)


def exporter(old, new):
    """Preserve imported exporter helpers and recognize its one new optional argument."""
    before, after = without_body(old, 'prepare'), without_body(new, 'prepare')
    definition = next(node for node in before.body if isinstance(node, ast.FunctionDef) and node.name == 'prepare')
    definition.args.kwonlyargs.append(ast.arg(arg='separate_arm'))
    definition.args.kw_defaults.append(ast.Constant(value=False))
    position = next(index for index,node in enumerate(before.body) if isinstance(node, ast.Import) and [item.name for item in node.names] == ['subprocess'])
    before.body.insert(position, ast.Import(names=[ast.alias(name='os')]))
    if ast.dump(before) != ast.dump(after):
        raise ValueError('Measured exporter changes its imported helpers or initialization')


def fault_proof(original, fault, repo, refs):
    """Reuse an actual monitor refusal only for an unchanged native monitor path."""
    old_repo = Path(load(original/'submission.json')['environment']['G2_OPERATING_REPO'])
    fault_repo = Path(load(fault/'submission.json')['environment']['G2_OPERATING_REPO'])
    bound = load(fault/'configuration/sizing.json')['source_tree']
    modules = ('native_process_activity.py', 'native_pmon_stream.py', 'native_factorial_activity.py', 'native_nvml_retry.py',
               'native_nvml_policy.py', 'native_nvml_verdicts.py', 'native_factorial_stage_timing.py', 'native_stage_timing.py')
    for name in modules:
        expected = bound['benchmark/src/temporal/'+name]
        for root in (fault_repo, repo):
            checked(root/'benchmark/src/temporal'/name, expected, refs)
    name = 'native_nvml_activity.py'
    fault_source, current_source = [root/'benchmark/src/temporal'/name for root in (fault_repo, repo)]
    checked(fault_source, bound['benchmark/src/temporal/'+name], refs)
    if ast.dump(without_body(fault_source, 'verify')) != ast.dump(without_body(current_source, 'verify')):
        raise ValueError('Retained sampler refusal uses a different native reader or module initialization')
    source = (old_repo/'benchmark/src/temporal/native_factorial_activity.py').read_text()
    from prepare_live_delivery import replace
    source = replace(source, 'from native_independent_controls import ControlCallbacks',
                     'from native_independent_controls import ControlCallbacks\nfrom native_process_activity import check_active')
    source = replace(source, '            result = super().before_step(**kwargs)',
                     "            check_active('callback_start')\n            result = super().before_step(**kwargs)\n            check_active('callback_end')")
    if ast.dump(ast.parse(source)) != ast.dump(ast.parse((repo/'benchmark/src/temporal/native_factorial_activity.py').read_text())):
        raise ValueError('Measured sampler changes scientific callback work')
    for name in ('digest', 'host', 'sample', 'pmon_row', 'parse_sample'):
        definitions = []
        for root in (old_repo, repo):
            tree = ast.parse((root/'benchmark/src/temporal/native_process_activity.py').read_text())
            definitions.append([node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == name])
        if any(len(value) != 1 for value in definitions) or ast.dump(definitions[0][0]) != ast.dump(definitions[1][0]):
            raise ValueError(f'Measured sampler changed counter decoding: {name}')
    scheduler = completed(fault, refs)
    report = load(fault/'run/sampler-failure-verification.json')
    for name, checksum in report['sources'].items():
        checked(fault/'run'/name, checksum, refs)
    native = fault/'run/native'
    read_rows = lambda path:[json.loads(line) for line in path.read_text().splitlines()]
    events = read_rows(native/'process-activity/stream-events.jsonl')
    pauses = read_rows(fault/'run/sampler-intervention.jsonl')
    spans = read_rows(native/'healthy_control/factorial-activity/spans.jsonl')
    observed = read_rows(native/'process-activity/owner-failure.jsonl')
    capability = load(fault/'run/sampler-intervention-capability.json')
    capability_source = fault_repo/'benchmark/src/experiments/native_sampler_intervention.py'
    checked(capability_source, capability['implementation_sha256'], refs)
    resumed = [row for row in events if row['event'] == 'output_resumed' and pauses[0]['start_ns'] < row['monotonic_ns'] < pauses[1]['start_ns']] if len(pauses) == 2 else []
    later = [row for row in spans if row['start_ns'] > resumed[-1]['monotonic_ns'] and row['status'] == 'completed'] if resumed else []
    checks = {'pidfd_capability':capability['passed'] and capability['signal_zero_returncode'] == 0
              and capability['descriptor_closed'] and not capability['signal_delivered']
              and capability['expected_owner']['job'] == scheduler['job'],
              'both_real_pauses':len(pauses) == 2, 'short_pause_resumed':bool(resumed), 'capture_continued_after_resume':bool(later),
              'persistent_stall_reported':any(row['event'] == 'stall_failure' for row in events),
              'boundary_rejected':bool(spans) and spans[-1]['status'] == 'interrupted',
              'no_callbacks_after_refusal':bool(observed) and all(row['start_ns'] <= observed[0]['monotonic_ns'] for row in spans),
              'no_complete_arm_receipt':not (native/'arm-result.json').exists(),
              'stopped_before_requested_horizon':len(spans) < load(fault/'configuration/sizing.json')['probe_steps']['value']}
    failure = load(native/'process-activity/receipt.json')
    if (report['checks'] != checks or not all(checks.values()) or not report['passed'] or report['long_run_admission']
            or failure['completed'] or failure['failure']['message'] != 'Native continuous pmon stopped emitting samples'):
        raise ValueError('Retained native fault does not prove the unchanged monitor refusal')
    from verify_monitoring_candidate import fault_evidence
    candidate = load(fault/'run/monitoring-candidate-verification.json')
    native_files = {str(path.relative_to(native)):digest(path) for path in native.rglob('*') if path.is_file()}
    if native_files != candidate['native_files']:
        raise ValueError('Retained fault native evidence changed')
    role = load(fault/'submission.json')['environment']['G2_NATIVE_ARM']
    harness = load(load(fault/'configuration/sizing.json')['native_harness']['path'])
    stage_proof = fault_evidence(native, fault/'run', role, harness, failure, native_files)
    if stage_proof != candidate['fault'] or not stage_proof['stage_trace']['required'] or not stage_proof['stage_trace']['interrupted']:
        raise ValueError('Measured fault lacks its closed interrupted timing trace')
    for name, checksum in native_files.items():
        refs[str(native/name)] = checksum
    refs[str(fault/'run/monitoring-candidate-verification.json')] = digest(fault/'run/monitoring-candidate-verification.json')
    refs[str(fault/'run/sampler-failure-verification.json')] = digest(fault/'run/sampler-failure-verification.json')
    return {'attempt':str(fault), **scheduler, 'checks':checks, 'unchanged_monitor_modules':list(modules),
            'reader_unchanged_except_offline_verify_body':True, 'timed_wrapper_fault_exercised':True, 'stage_trace':stage_proof['stage_trace'],
            'scope':'Actual collector stall, rejected callback boundary, retained partial captures and closed interrupted timing trace; no full-arm acceptance.'}


def phase_proof(normal, role, repo, refs):
    """Rebind the executed native phase audit and its actual SDK source bytes."""
    report = load(normal/'run/phase-audit/receipt.json')
    root = normal/'run/native'/role/'stage-timing'
    timing, identity, phases = [load(root/name) for name in ('receipt.json', 'identity.json', 'capture-phases.json')]
    temporal = repo/'benchmark/src/temporal'
    for path, checksum in report['sources'].items():
        checked(path, checksum, refs)
    for value in report['tables'].values():
        checked(value['path'], value['sha256'], refs)
    for path, checksum in identity['sources'].items():
        checked(path, checksum, refs)
    spans = [json.loads(line) for line in (root/'spans.jsonl').read_text().splitlines()]
    if (not report['metadata_verified'] or not report['activity_qualified'] or report['spans'] != len(spans)
            or report['implementation_sha256'] != digest(repo/'benchmark/src/experiments/factorial_stage_audit.py')
            or timing['implementation_sha256'] != digest(temporal/'native_stage_timing.py')
            or timing['open_spans'] or timing['nvtx_enabled'] or timing['spans'] != len(spans)
            or timing['trace_sha256'] != digest(root/'spans.jsonl') or timing['bindings'] != identity['bindings']
            or identity['implementation_sha256'] != digest(temporal/'native_factorial_stage_timing.py')
            or phases['implementation_sha256'] != digest(temporal/'native_capture_phases.py')
            or not phases['original_statements_preserved'] or phases['png_tail_deferred']
            or phases['completion_mode'] != 'updates' or phases['native_api'] is not None):
        raise ValueError('Normal proof lacks the executed unchanged-capture phase audit')
    environment_path = repo/'benchmark/configs/g2_native_projection_environment.json'
    container_root = Path(load(environment_path)['python']).parent
    sdk = Path(os.environ.get('G2_COMPATIBILITY_SDK_ROOT', '/data/shared/env/isaac-sim')).resolve()
    mappings = []
    for binding in timing['bindings']:
        source = Path(binding['source'])
        if source.exists():
            checked(source, binding['sha256'], refs)
        else:
            relative = source.relative_to(container_root)
            host = checked(sdk/relative, binding['sha256'], refs)
            mappings.append({'container_path':str(source), 'retained_sha256':binding['sha256'], 'identical_host_source':str(host)})
    refs[str(environment_path)] = digest(environment_path)
    return {'receipt':str(normal/'run/phase-audit/receipt.json'), 'executed_audit_rebound':True,
            'native_spans':len(spans), 'sdk_source_mappings':mappings,
            'scope':'The original executed phase audit retains nested-order and capture-statement checks; this metadata pass rehashes its complete inputs and identical installed SDK source bytes.'}


def run(original, candidate, output):
    """Accept only a measured adapter composition with unchanged scientific sources."""
    original, candidate, output = map(lambda value:Path(value).resolve(), (original, candidate, output))
    repo = Path(__file__).resolve().parents[3]
    import sys
    sys.path.insert(0, str(repo/'benchmark/src/temporal'))
    normal_value, fault_value = os.environ.get('G2_SEPARATE_SAMPLER_NORMAL'), os.environ.get('G2_SEPARATE_SAMPLER_FAULT')
    if not normal_value or not fault_value:
        raise ValueError('Separate arm changes runtime dependencies without sampler proof: measured readiness and timing')
    normal, fault = Path(normal_value).resolve(), Path(fault_value).resolve()
    refs = {}
    old_env, new_env = [load(root/'submission.json')['environment'] for root in (original, candidate)]
    old_repo = Path(old_env['G2_OPERATING_REPO'])
    old_harness, new_harness = [Path(env['G2_OPERATING_HARNESS']) for env in (old_env, new_env)]
    old, new = [load(root/'harness.json') for root in (old_harness, new_harness)]
    inputs, size = load(original/'run/native-inputs.json'), load(candidate/'configuration/sizing.json')
    before, after = inputs['source'], {Path(name).name:value for name,value in size['source_tree'].items()}
    if set(after) != {path.name for path in (repo/'benchmark/src/temporal').glob('*.py')} or set(before)-set(after):
        raise ValueError('Measured native source census differs')
    for name, checksum in before.items():
        checked(old_repo/'benchmark/src/temporal'/name, checksum, refs)
    for name, checksum in after.items():
        checked(repo/'benchmark/src/temporal'/name, checksum, refs)
    checked(old_harness/'harness.json', inputs['harness_sha256'], refs)
    checked(new_harness/'harness.json', size['native_harness']['sha256'], refs)
    additions = {'native_separate_arm.py', 'native_viewport_warmup.py', 'native_factorial_stage_timing.py',
                 'native_cycle_timing.py', 'native_nvml_verdicts.py', 'native_nvml_policy.py', 'verify_native_warmup.py'}
    if set(after)-set(before) != additions:
        raise ValueError('Measured adapter composition has unexpected module additions')
    if (old['source_commit'] != new['source_commit'] or old['source_files'] != new['source_files']
            or set(old['files']) != set(new['files'])):
        raise ValueError('Measured adapters changed the pinned upstream source')
    changed = []
    for name in old['files']:
        checked(old_harness/name, old['files'][name], refs)
        checked(new_harness/name, new['files'][name], refs)
        if old['files'][name] != new['files'][name]:
            changed.append(name)
    entry = 'src/perception/run_group3_pilot.py'
    if changed != [entry] or transformed((old_harness/entry).read_text()) != (new_harness/entry).read_text():
        raise ValueError('Measured harness differs beyond exact readiness, timing and arm-selection edits')
    required = {'G2_FACTORIAL_STAGE_TIMING':'1', 'G2_NATIVE_TIMELINE':'0', 'G2_TIMELINE_CYCLES':'0'}
    if any(new_env.get(key) != value for key,value in required.items()) or 'timeline' in size or new_env.get('G2_NATIVE_PNG_COMPLETION', 'updates') != 'updates':
        raise ValueError('Measured compatibility requires unprofiled original capture completion')
    if environment(normal) != environment(candidate):
        raise ValueError('Candidate changes settings beyond the measured task-thread choice')
    normal_size = load(normal/'configuration/sizing.json')
    if normal_size['source_tree'] != size['source_tree']:
        raise ValueError('Normal native proof belongs to another source tree')
    closure_value = os.environ.get('G2_SEPARATE_MONITORING_CLOSURE')
    if not closure_value:
        raise ValueError('Independent monitoring compatibility requires its completed prospective closure')
    from full_monitoring_binding import verify as verify_monitoring
    from bind_native_monitoring import binding
    closure_path = Path(closure_value).resolve()
    closure = load(closure_path)
    monitoring = verify_monitoring(closure_path, [Path(row['attempt']) for row in closure['normal']], selected=normal)
    requested = binding(new_env, overrides={})
    if (Path(monitoring['fault_attempt']).resolve() != fault
            or monitoring['policy'] != size.get('nvml_policy')
            or monitoring['policy'] != requested['nvml_policy']
            or monitoring['nvml_sampler_environment'] != size.get('nvml_sampler_environment')
            or monitoring['nvml_sampler_environment'] != requested['nvml_sampler_environment']
            or any(new_env.get(key) != value for key, value in requested['nvml_sampler_environment'].items())
            or float(new_env['GPU_PREFLIGHT_LADDER_FLAT_FRAC']) != monitoring['flatness_fraction']):
        raise ValueError('Candidate changes its verified prospective monitoring policy or flatness')
    refs.update({path:row['sha256'] for path,row in monitoring['references'].items()})
    refs[str(Path(__file__).with_name('full_monitoring_binding.py'))] = digest(Path(__file__).with_name('full_monitoring_binding.py'))
    settings = ('resolution', 'samples_per_pixel', 'cpus', 'ram_gib', 'gres', 'device_uuid')
    if any(normal_size[key] != size[key] for key in settings):
        raise ValueError('Normal native proof uses different scientific settings or allocation')
    if size['probe_steps']['value'] not in (None, normal_size['probe_steps']['value']):
        raise ValueError('Candidate extent differs from the measured prefix or declared full horizon')
    exporter(old_repo/'benchmark/src/temporal/prepare_live_delivery.py', repo/'benchmark/src/temporal/prepare_live_delivery.py')
    if ast.dump(reader_runtime(old_repo/'benchmark/src/temporal/native_nvml_activity.py', independent=False)) != ast.dump(reader_runtime(repo/'benchmark/src/temporal/native_nvml_activity.py', independent=True)):
        raise ValueError('Measured native NVML reader or module initialization changed')
    retry_runtime(old_repo/'benchmark/src/temporal/native_nvml_retry.py', repo/'benchmark/src/temporal/native_nvml_retry.py')
    old_stage = (old_repo/'benchmark/src/temporal/native_stage_timing.py').read_text()
    from prepare_live_delivery import replace
    old_stage = replace(old_stage, "            with self.trace.span('before_step') as metrics:\n                from native_threading import pacing_readback", "            with self.trace.span('before_step') as metrics:\n                from native_process_activity import check_active\n                check_active('callback_start')\n                from native_threading import pacing_readback")
    old_stage = replace(old_stage, "                result = super().before_step(**kwargs)\n                metrics['loop_limits_after']", "                result = super().before_step(**kwargs)\n                check_active('callback_end')\n                metrics['loop_limits_after']")
    if ast.dump(ast.parse(old_stage)) != ast.dump(ast.parse((repo/'benchmark/src/temporal/native_stage_timing.py').read_text())):
        raise ValueError('Measured timing changed beyond the reviewed sampler boundary checks')
    dirs = [new_harness/'src/perception', repo/'benchmark/src/temporal', repo/'benchmark/src/generation']
    pending, seen = ['run_group3_pilot', 'group3_container'], {}
    while pending:
        module = pending.pop()
        if module in seen:
            continue
        paths = [root/(module+'.py') for root in dirs if (root/(module+'.py')).exists()]
        if paths:
            seen[module] = paths[0]
            pending.extend(imports(paths[0], selected_functions={'select', 'record'} if module == 'native_separate_arm' else None))
    changed_modules = [name for name in before if before[name] != after[name]]
    runtime_changes = {name for name in changed_modules if name.removesuffix('.py') in seen}
    verified_changes = {'native_factorial_activity.py', 'native_process_activity.py', 'native_pmon_stream.py',
                        'native_nvml_activity.py', 'native_nvml_retry.py', 'native_stage_timing.py', 'prepare_live_delivery.py'}
    if runtime_changes != verified_changes:
        raise ValueError(f'Unverified scientific or runtime change: {sorted(runtime_changes ^ verified_changes)}')
    for module, path in seen.items():
        if module == 'prepare_live_delivery':
            continue
        for node in ast.walk(ast.parse(path.read_text())):
            if isinstance(node, ast.Import) and any(item.name == 'prepare_live_delivery' for item in node.names):
                raise ValueError('Native dependency imports the whole changed exporter')
            if isinstance(node, ast.ImportFrom) and node.module == 'prepare_live_delivery' and {item.name for item in node.names} != {'replace'}:
                raise ValueError('Native dependency imports changed offline exporter code')
        refs[str(path)] = digest(path)
    for key in ('family_id', 'identity', 'controls'):
        if load(candidate/'enrollment/enrollment.json')[key] != load(original/'enrollment/enrollment.json')[key]:
            raise ValueError('Measured adapters changed the prospective scientific family')
        if load(normal/'enrollment/enrollment.json')[key] != load(candidate/'enrollment/enrollment.json')[key]:
            raise ValueError('Normal native proof belongs to another prospective scientific family')
    if old_env['G2_OPERATING_CONTAINER'] != new_env['G2_OPERATING_CONTAINER']:
        raise ValueError('Measured adapters changed the native container')
    scheduler = completed(normal, refs)
    measurement = load(normal/'run/arm-measurement/receipt.json')
    if (not measurement['qualified'] or not all(measurement['checks'].values()) or measurement['sources'] != size['source_tree']
            or measurement['implementation_sha256'] != digest(repo/'benchmark/src/experiments/separate_arm_measurement.py')
            or measurement['harness_sha256'] != size['native_harness']['sha256']):
        raise ValueError('Normal proof did not qualify the measured adapter composition')
    native = normal/'run/native'
    from tqdm import tqdm
    inventory = {str(path.relative_to(native)):path for path in native.rglob('*') if path.is_file()}
    if set(inventory) != set(measurement['native_files']):
        raise ValueError('Normal native evidence census changed')
    for name in tqdm(inventory, desc='Verify measured native compatibility'):
        checked(inventory[name], measurement['native_files'][name], refs)
    from verify_native_warmup import verify as verify_warmup
    warmup = verify_warmup(normal, measurement['role'])
    if not warmup['required'] or not warmup['qualified']:
        raise ValueError('Normal proof did not establish native frame readiness')
    phase_result = phase_proof(normal, measurement['role'], repo, refs)
    fault_result = fault_proof(original, fault, repo, refs)
    output.mkdir(parents=True, exist_ok=False)
    from factorial_activity_admission import qualify
    activity = qualify(normal, output/'normal-activity.json', role=measurement['role'])
    if not activity['qualified'] or activity != measurement['activity']:
        raise ValueError('Normal activity no longer reproduces its accepted measurement')
    for root in (original, candidate, normal):
        for name in ('submission.json', 'configuration/sizing.json', 'enrollment/enrollment.json'):
            refs[str(root/name)] = digest(root/name)
    for path in (original/'run/native-inputs.json', normal/'run/arm-measurement/receipt.json', normal/'run/phase-audit/receipt.json',
                 output/'normal-activity.json', Path(__file__), Path(__file__).with_name('separate_arm_compatibility.py'),
                 Path(__file__).with_name('factorial_stage_audit.py'), Path(__file__).with_name('factorial_activity_admission.py')):
        refs[str(path)] = digest(path)
    result = {'schema':'g2_separate_arm_compatibility_v1', 'compatible_source':True, 'entry_transformation':changed,
              'changed_offline_modules':[name for name in changed_modules if name not in runtime_changes],
              'verified_runtime_changes':sorted(runtime_changes), 'measured_additions':sorted(additions),
              'runtime_modules':sorted(seen), 'old_harness_sha256':digest(old_harness/'harness.json'), 'new_harness_sha256':digest(new_harness/'harness.json'),
              'normal_proof':{'attempt':str(normal), **scheduler, 'warmup':warmup, 'phase_audit':phase_result},
              'sampler_compatibility':fault_result,
              'monitoring_policy':{'policy':monitoring['policy'], 'environment':monitoring['nvml_sampler_environment'],
                                   'flatness_fraction':monitoring['flatness_fraction'], 'closure':str(closure_path),
                                   'closure_sha256':digest(closure_path), 'closure_job':monitoring['closure_job'],
                                   'scope':'Prospectively measured policy; original collections keep their original policy and verdicts.'},
              'old_native_sources':before, 'new_native_sources':after,
              'dependencies':refs, 'implementation_sha256':digest(Path(__file__).with_name('separate_arm_compatibility.py')),
              'adapter_verifier_sha256':digest(__file__), 'renderer_repeatability_proven':False, 'pair_ready':False,
              'qualification':'Exact measured readiness, timing and arm-selection composition with unchanged scientific runtime sources; successful native operation and unchanged base-monitor refusal are bound separately. The current interrupted timing-wrapper cleanup is bound; full-arm acceptance is not claimed.'}
    write(output/'receipt.json', result)
    print(f'Measured arm source compatible={True} normal_job={scheduler["job"]} fault_job={fault_result["job"]} output={output}', flush=True)
    return result
