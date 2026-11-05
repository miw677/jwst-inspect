"""Recover offline frame-readiness validation through an explicit active-source identity."""
import ast
import json
import math
from pathlib import Path

from handoff import digest, load_json


def bound_file(path, identity):
    """Require bytes retained by the immutable attempt inventory."""
    path = Path(path)
    expected = identity['files'].get(str(path))
    if expected is None or digest(path) != expected:
        raise ValueError(f'Warm-up input differs from the attempt identity: {path}')
    return path


def frame_requirement(identity):
    """Read the native notification floor from its hash-bound function signature."""
    paths = [Path(p) for p in identity['files'] if p.endswith('/interface/isaac/isaac_camera_display.py')]
    if len(paths) != 1:
        raise ValueError('Warm-up requires exactly one bound native camera-display source')
    source = bound_file(paths[0], identity)
    functions = [node for node in ast.parse(source.read_text()).body if isinstance(node, ast.FunctionDef) and node.name == 'wait_for_viewport_frames_steps']
    if len(functions) != 1:
        raise ValueError('Native frame requirement function is absent or ambiguous')
    defaults = dict(zip((arg.arg for arg in functions[0].args.kwonlyargs), functions[0].args.kw_defaults, strict=True))
    floor = ast.literal_eval(defaults['frames'])
    if type(floor) is not int or floor <= 1:
        raise ValueError('Native frame requirement must retain newly delivered frames')
    return {'path':str(source), 'sha256':digest(source), 'notifications':floor}


def integer(value, minimum=0):
    """Refuse booleans and malformed counters rather than coercing them."""
    return type(value) is int and value >= minimum


def projected_identity(attempt, identity_path):
    """Require the exact measured export relocation and preserve every unrelated binding."""
    from full_runtime_localization import active_paths, inventory
    attempt, identity_path = Path(attempt).resolve(), Path(identity_path).resolve()
    original_path = attempt/'probe-identity.json'
    original = load_json(original_path)
    size = load_json(bound_file(attempt/'configuration/sizing.json', original))
    localization_ref = size['runtime_localization']
    localization_path = bound_file(localization_ref['path'], original)
    if digest(localization_path) != localization_ref['sha256']:
        raise ValueError('Retained runtime localization differs from the original sizing')
    localization = load_json(localization_path)
    spec = load_json(bound_file(attempt/'submission.json', original))
    if any(spec['environment'][key] != value for key, value in localization['environment'].items()):
        raise ValueError('Retained runtime localization differs from the actual launch')
    for export in localization['exports'].values():
        if inventory(export['source']) != export['inventory'] or inventory(export['destination']) != export['inventory']:
            raise ValueError('Retained runtime inventories changed before recovery')
    active = active_paths(original['files'], localization)
    if any(str(path) not in original['files'] for path in active):
        raise ValueError('Recovery projection introduces a source absent from the original identity')
    for name, checksum in original['files'].items():
        if Path(name).resolve() != attempt/'evidence.ipynb' and digest(name) != checksum:
            raise ValueError(f'Original runtime proof input changed: {name}')
    expected = {**original, 'files': {str(path): original['files'][str(path)] for path in active},
                'projection': {'schema': 'g2_retained_active_identity_v1',
                               'original': {'path': str(original_path), 'sha256': digest(original_path)},
                               'localization': {'path': str(localization_path), 'sha256': digest(localization_path)}}}
    actual = load_json(identity_path)
    if actual != expected:
        raise ValueError('Recovery identity is not the exact bound active-source projection')
    return actual


def prepare_identity(attempt, output):
    """Write a separate active-source projection without changing any retained input."""
    from full_runtime_localization import active_paths
    from handoff import install
    attempt, output = Path(attempt).resolve(), Path(output).resolve()
    if output == attempt or attempt in output.parents:
        raise ValueError('Recovery identity must be outside the retained attempt')
    original_path = attempt/'probe-identity.json'
    original = load_json(original_path)
    size = load_json(bound_file(attempt/'configuration/sizing.json', original))
    localization_path = bound_file(size['runtime_localization']['path'], original)
    localization = load_json(localization_path)
    active = active_paths(original['files'], localization)
    document = {**original, 'files': {str(path): original['files'][str(path)] for path in active},
                'projection': {'schema': 'g2_retained_active_identity_v1',
                               'original': {'path': str(original_path), 'sha256': digest(original_path)},
                               'localization': {'path': str(localization_path), 'sha256': digest(localization_path)}}}
    install(output, document)
    projected_identity(attempt, output)
    print(f'Retained active identity original={original_path} projection={output} original_files={len(original["files"])} active_files={len(document["files"])}', flush=True)
    return document


def verify(attempt, role, identity_path):
    """Bind recorded frame readiness to the enrolled native process and source."""
    attempt = Path(attempt)
    identity_path = Path(identity_path)
    identity = projected_identity(attempt, identity_path)
    size = load_json(bound_file(attempt/'configuration/sizing.json', identity))
    harness_path = bound_file(size['native_harness']['path'], identity)
    if digest(harness_path) != size['native_harness']['sha256']:
        raise ValueError('Warm-up harness differs from the measured sizing record')
    harness = load_json(harness_path)
    native = attempt/'run/native'
    root = native/role/'warmup'
    if 'warmup_sha256' not in harness:
        if root.exists():
            raise ValueError('Unbound warm-up evidence is present on a legacy harness')
        return {'schema':'g2_native_viewport_verification_v1', 'required':False, 'recorded':False, 'qualified':None,
                'checks':{}, 'limitation':'Legacy harness did not record frame readiness; no retrospective readiness claim.',
                'harness_sha256':digest(harness_path), 'identity_sha256':digest(identity_path)}
    source = bound_file(Path(identity['repo'])/'benchmark/src/temporal/native_viewport_warmup.py', identity)
    receipt_path, events_path = root/'receipt.json', root/'events.jsonl'
    receipt = load_json(receipt_path)
    if receipt['schema'] not in ('g2_native_viewport_warmup_v1', 'g2_native_viewport_warmup_v2'):
        raise ValueError('Unsupported native viewport warm-up receipt')
    if receipt['events_sha256'] != digest(events_path) or receipt['implementation_sha256'] != digest(source) or harness['warmup_sha256'] != digest(source):
        raise ValueError('Warm-up receipt, events or implementation differ from their bound hashes')
    rows = [json.loads(line) for line in events_path.read_text().splitlines()]
    process_path = native/'process-activity/identity.json'
    process = load_json(process_path)
    requirement = frame_requirement(identity)
    frames, stall, cadence = receipt['required_notifications'], receipt['stall_s'], receipt['heartbeat_s']
    if not integer(frames, requirement['notifications']) or not all(type(v) in (int, float) and math.isfinite(v) and v > 0 for v in (stall, cadence)) or cadence >= stall:
        raise ValueError('Warm-up receipt does not preserve the native frame floor or stall parameters')
    started, finished = receipt['started_ns'], receipt['finished_ns']
    if not integer(started, 1) or not integer(finished, started):
        raise ValueError('Warm-up receipt has invalid monotonic boundaries')
    kinds = [row['event'] for row in rows]
    counts = {'notifications':0, 'delivered_frames':0}
    last_frame, previous_time, updates, initial = started, started, 0, 0
    transitions, frame_gaps, times = True, True, True
    for row in rows:
        stamp = row['monotonic_ns']
        if not integer(stamp, previous_time) or stamp > finished:
            raise ValueError('Warm-up event has invalid monotonic ordering')
        times &= stamp > previous_time
        previous_time = stamp
        event = row['event']
        if event == 'initial_notification':
            initial += 1
            transitions &= initial == 1 and counts['delivered_frames'] == 0
            counts['notifications'] += 1
        elif event == 'delivered_frame':
            counts['notifications'] += 1
            counts['delivered_frames'] += 1
            transitions &= integer(row['last_frame_ns'], last_frame+1) and row['last_frame_ns'] <= stamp
            frame_gaps &= (row['last_frame_ns']-last_frame)/1e9 < stall
            last_frame = row['last_frame_ns']
        transitions &= all(integer(row[key]) and row[key] == value for key, value in counts.items())
        transitions &= row['last_frame_ns'] == last_frame and integer(row['updates'], updates)
        update_start = row['update_started_ns']
        transitions &= update_start is None or integer(update_start, started) and update_start <= stamp
        updates = row['updates']
        frame_gaps &= 0 <= (stamp-last_frame)/1e9 < stall
    start = rows[0] if rows else {}
    end = rows[-1] if rows else {}
    traces = native/role/'factorial-activity/spans.jsonl'
    spans = [json.loads(line) for line in traces.read_text().splitlines()]
    cache_recorded = receipt['schema'] == 'g2_native_viewport_warmup_v2'
    cache_binding = None
    if cache_recorded:
        cache_path = receipt['initial_cache']['path']
        cache_binding = receipt['cache_setting'] == '/rtx/shaderDb/driverShaderCachePath' and start.get('cache_setting') == receipt['cache_setting']
        cache_binding &= isinstance(cache_path, str) and Path(cache_path).is_absolute() and '${' not in cache_path
        cache_binding &= receipt['final_cache']['path'] == cache_path and start.get('cache') == receipt['initial_cache']
    checks = {'source':receipt['implementation_sha256'] == digest(source),
              'native_process':receipt['job'] == process['job'] == (attempt/'job_id.txt').read_text().strip() and receipt['pid'] == process['parent_pid'],
              'completion':receipt['ready'] is True and receipt['failure'] is None and kinds.count('ready') == 1,
              'event_order':bool(kinds) and kinds[0] == 'start' and kinds[-1] == 'ready' and kinds.count('start') == 1 and set(kinds) <= {'start','initial_notification','delivered_frame','heartbeat','ready'},
              'event_times':times and process['start_ns'] <= started,
              'counts':transitions and counts['notifications'] >= frames and counts['delivered_frames'] >= frames-1,
              'frame_stall':frame_gaps,
              'final_state':all(receipt[key] == end.get(key) for key in ('notifications','delivered_frames','last_frame_ns','update_started_ns','updates')) and receipt['update_started_ns'] is None,
              'start_parameters':all(start.get(key) == receipt[key] for key in ('required_notifications','stall_s','heartbeat_s')),
              'capture_order':bool(spans) and finished <= min(row['start_ns'] for row in spans),
              'physics_guard':receipt['physics_guard'] == 'Group3 pause_physics_for_rendering'}
    if cache_recorded:
        checks.update(cache_binding=cache_binding, native_requirement=receipt['native_requirement'] == start.get('native_requirement') == requirement)
    evidence = [identity_path, harness_path, receipt_path, events_path, process_path, traces, source, Path(requirement['path'])]
    return {'schema':'g2_native_viewport_verification_v1', 'required':True, 'recorded':True, 'qualified':all(checks.values()),
            'checks':checks, 'native_requirement':requirement, 'notifications':counts['notifications'], 'delivered_frames':counts['delivered_frames'],
            'cache_setting_recorded':cache_recorded, 'cache_binding':cache_binding,
            'limitation':None if cache_recorded else 'Legacy cache inventory was not read from the driver shader-cache setting and cannot establish cache state.',
            'evidence':{str(path):digest(path) for path in evidence}, 'implementation_sha256':digest(__file__)}
