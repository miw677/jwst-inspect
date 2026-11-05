"""Audit retained native camera lineage and physics-clock arithmetic."""
import ast
from decimal import Decimal
import hashlib
import math
from pathlib import Path

from camera_events import PHASES, read_camera_receipt, reference
from group3_capture import audit_source, capture_identity
from handoff import canonical, digest, integer, load_json, verify_reference


def journal(directory):
    """Read every event and refuse gaps or duplicate sequence numbers."""
    paths = sorted(directory.glob('event_*.json'), key=lambda path: int(path.stem.split('_')[-1]))
    rows = []
    for index, path in enumerate(paths):
        row = load_json(path)
        if path.name != f'event_{index}.json' or type(row.get('sequence')) is not int or row['sequence'] != index:
            raise ValueError(f'Noncontiguous native journal: {path}')
        rows.append(row)
    return rows


def native_tolerance(source_root, filename, function):
    """Read the checked native function's explicit arithmetic tolerance."""
    tree = ast.parse((source_root / filename).read_text())
    functions = [node for node in ast.walk(tree) if isinstance(node, ast.FunctionDef) and node.name == function]
    values = {float(keyword.value.value) for node in functions for call in ast.walk(node) if isinstance(call, ast.Call)
              for keyword in call.keywords if keyword.arg == 'atol' and isinstance(keyword.value, ast.Constant)}
    if len(values) != 1:
        raise ValueError(f'Native tolerance is absent or ambiguous: {filename}:{function}')
    return values.pop()


def audit_clock(root):
    """Rebuild mission nanoseconds from every native post-step duration."""
    identity = load_json(root / 'clock/identity.json')
    if identity['schema'] != 'g2_group3_clock_v3' or identity != load_json(root / 'clock/physics/identity.json'):
        raise ValueError('Native clock requires matching physics identity')
    if identity['implementation_sha256'] != digest(Path(__file__).with_name('group3_capture.py')):
        raise ValueError('Native clock implementation differs from the audited version')
    origin = integer(identity['initial_physics_step'], 'initial_physics_step')
    elapsed, epochs = Decimal(0), {origin: 0}
    pulses = journal(root / 'clock/physics')
    for index, pulse in enumerate(pulses):
        dt = float.fromhex(pulse['dt_s_hex'])
        step = origin + index + 1
        if not math.isfinite(dt) or dt <= 0 or pulse['physics_step'] != step:
            raise ValueError('Invalid native physics duration or step')
        elapsed += Decimal.from_float(dt)
        epochs[step] = int(elapsed * Decimal(10**9))
        if integer(pulse['elapsed_ns'], 'elapsed_ns') != epochs[step]:
            raise ValueError('Native pulse elapsed time differs from its durations')
    readings = journal(root / 'clock')
    previous_time = previous_wall = previous_step = -1
    for row in readings:
        step = integer(row['physics_step'], 'physics_step')
        wall = integer(row['wall_monotonic_ns'], 'wall_monotonic_ns')
        stamp = integer(row['mission_ns'], 'mission_ns')
        if row['clock'] != identity['clock'] or stamp != epochs.get(step) or stamp < previous_time or wall < previous_wall or step < previous_step:
            raise ValueError('Clock reading differs from native pulse history')
        expected = None if step == origin else reference(root / f'clock/physics/event_{step-origin-1}.json', root)
        if row['last_physics_pulse'] != expected or row['timing_source'] != 'native_physx_post_step_durations' or row['sensor_latency_calibrated'] is not False:
            raise ValueError('Clock provenance or physical-latency claim differs')
        previous_time, previous_wall, previous_step = stamp, wall, step
    if not pulses or not readings or readings[-1]['physics_step'] != pulses[-1]['physics_step']:
        raise ValueError('Clock evidence is empty or has unread trailing physics steps')
    return identity['clock'], readings, {'physics_pulses': len(pulses), 'clock_readings': len(readings), 'last_mission_ns': readings[-1]['mission_ns']}


def audit_arm(root, source, renderer, expected_steps, capture_every):
    """Connect each retained RGB receipt to native pose and clock evidence."""
    clock, readings, summary = audit_clock(root)
    camera_identity = load_json(root / 'camera/identity.json')
    if camera_identity['clock'] != clock:
        raise ValueError('Camera and native clock use different reset identities')
    events = journal(root / 'camera')
    rows, event_paths, captures, ids, bindings = [], set(), set(), set(), {}
    for path in sorted((root / 'camera').glob('capture_*.json'), key=lambda path: int(path.stem.split('_')[-1])):
        receipt = read_camera_receipt(reference(path, root), root=root, clock=clock)
        callbacks, clocks = [], []
        for phase, event_ref in zip(PHASES, receipt['events']):
            if event_ref['path'] in event_paths:
                raise ValueError('Camera event belongs to multiple receipts')
            event_paths.add(event_ref['path'])
            event = load_json(verify_reference(event_ref, root))
            callback_path = verify_reference(event['evidence'], root)
            if callback_path != root / f'camera/group3_{receipt["image_id"]}_{phase}.json':
                raise ValueError('Camera callback belongs to a different image or phase')
            callback = load_json(callback_path)
            epoch = callback['epoch']
            clock_path = verify_reference(epoch['evidence'], root)
            reading = load_json(clock_path)
            if clock_path != root / f'clock/event_{reading["sequence"]}.json' or reading != readings[reading['sequence']]:
                raise ValueError('Callback references a different clock journal')
            if callback['schema'] != 'g2_group3_callback_v1' or callback['phase'] != phase or epoch['clock'] != clock or epoch['mission_ns'] != event['mission_ns'] or epoch['mission_ns'] != reading['mission_ns']:
                raise ValueError('Camera callback epoch or phase differs from its event')
            callbacks.append(callback)
            clocks.append(reading)
        retained_ref = callbacks[0]['capture']
        if any(callback['capture'] != retained_ref for callback in callbacks) or callbacks[-1]['image_id'] != receipt['image_id']:
            raise ValueError('Camera phases refer to different captures')
        retained_path = verify_reference(retained_ref, root)
        retained = load_json(retained_path)
        frame_path = verify_reference(retained['restricted_frame'], root)
        frame = load_json(frame_path)
        identity = capture_identity(frame)
        binding = {key: frame[key] for key in ('camera_calibration', 'camera_in_body_transform', 'source_camera_prim', 'scene', 'dt_s')}
        episode = (identity['run_id'], identity['episode_id'], identity['seed'])
        if episode in bindings and bindings[episode] != binding:
            raise ValueError('Native camera binding or control period changed inside an episode')
        bindings[episode] = binding
        if retained['schema'] != 'g2_group3_capture_v1' or retained['identity'] != identity or load_json(verify_reference(retained['source'], root)) != source:
            raise ValueError('Native capture identity or source differs')
        for image in retained['images'].values():
            verify_reference(image, root)
        image_identity = {'clock': clock, **identity, 'renderer': renderer}
        image_id = hashlib.sha256(canonical(image_identity)).hexdigest()
        if receipt['image_id'] != image_id or image_id in ids or receipt['asset'] != retained['images'][renderer]:
            raise ValueError('Camera image identity, uniqueness or renderer differs')
        if any(callback['identity'] != image_identity for callback in callbacks[:-1]):
            raise ValueError('Native camera callback identity differs')
        if retained_path in captures or frame['source_camera_prim'] != frame['scene']['inspection_camera_prim']:
            raise ValueError('Native capture duplicated or source camera differs from scene')
        if frame['camera_calibration']['usd_camera_convention'] != '-Z forward, +Y up':
            raise ValueError('Unsupported camera axis convention')
        if any(b['sequence'] <= a['sequence'] or b['wall_monotonic_ns'] < a['wall_monotonic_ns'] for a,b in zip(clocks, clocks[1:])):
            raise ValueError('Camera callbacks violate native clock ordering')
        ids.add(image_id)
        captures.add(retained_path)
        rows.append({'role': root.name, 'receipt_path': str(path.relative_to(root)), 'frame': frame, 'frame_sha256': digest(frame_path), 'image_id': image_id,
                     'acquisition_ns': receipt['acquisition_ns'], 'arrival_ns': receipt['arrival_ns'], 'ready_ns': receipt['ready_ns'],
                     'nominal_minus_physics_ns': int(Decimal(str(frame['sim_time_s'])) * Decimal(10**9)) - receipt['acquisition_ns'],
                     'capture_wall_ns': clocks[1]['wall_monotonic_ns']-clocks[0]['wall_monotonic_ns'],
                     'inference_wall_ns': clocks[2]['wall_monotonic_ns']-clocks[1]['wall_monotonic_ns']})
    if event_paths != {f'camera/event_{i}.json' for i in range(len(events))} or captures != set((root / 'group3_captures').glob('*/receipt.json')):
        raise ValueError('Native camera journal contains unconsumed or missing captures')
    if [row['frame']['control_step'] for row in rows] != list(range(0, expected_steps, capture_every)):
        raise ValueError('Native capture census differs from the completed run')
    summary.update(captures=len(rows), nominal_end_minus_physics_ns=int(Decimal(str(rows[0]['frame']['dt_s']))*expected_steps*Decimal(10**9))-summary['last_mission_ns'])
    return rows, summary


def collect(root, source_root):
    """Admit the completed retained run without upgrading its physical gates."""
    source = audit_source(source_root)
    admission, result, started = (load_json(root / name) for name in ('admission.json', 'result.json', 'started.json'))
    if admission['runtime'] != source or started['admission'] != admission or result['schema'] != 'g2_group3_pilot_run_v1' or result['runtime_executed'] is not True or result['probe_steps'] != started['probe_steps']:
        raise ValueError('Retained run source or completion differs')
    roles = admission['protocol']['arms']
    if set(result['arms']) != set(roles):
        raise ValueError('Completed run omits a declared arm')
    expected_steps = integer(result['probe_steps'] or result['full_episode_steps'], 'expected_steps')
    cadence = integer(admission['settings']['capture_every'], 'capture_every')
    if not expected_steps or not cadence:
        raise ValueError('Native capture cadence and step count must be positive')
    rows, arms = [], {}
    for role in roles:
        if Path(role).name != role or role in ('.', '..'):
            raise ValueError('Arm path must be a single local name')
        arm_rows, arms[role] = audit_arm(root / role, source, admission['protocol']['renderer'], expected_steps, cadence)
        rows.extend(arm_rows)
        print(f'Native lineage role={role} captures={len(arm_rows)} clock={arms[role]}', flush=True)
    return rows, {'source': source, 'arms': arms, 'native_job': started['job_id'], 'probe_steps': result['probe_steps'],
                  'inputs': {str(path.relative_to(root)): digest(path) for path in sorted(root.rglob('*.json')) if path.is_file()}}
