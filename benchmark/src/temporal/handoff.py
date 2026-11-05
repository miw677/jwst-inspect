"""Record H-02/H-05 producer events and compile causal G2-18 episodes."""
import argparse
import copy
import fcntl
import hashlib
import json
import os
from pathlib import Path
import tempfile
import time

from dataset import digest, load_json, validate_episode, validate_registry_episodes, validator, verify_reference
from validate_g2_16_contract import check_finite_numbers, ns, validate_packet
from dynamics_reference import validate_binding, validate_burn_interval


def canonical(value):
    """Encode an identity without accepting nonfinite JSON."""
    check_finite_numbers(value)
    return json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()


def install(path, value):
    """Install an immutable JSON document or verify an identical resume."""
    path = Path(path)
    payload = canonical(value) + b'\n'
    if path.exists():
        if path.read_bytes() != payload:
            raise ValueError(f'Resume identity mismatch: {path}')
        print(f'Cache hit path={path} sha256={digest(path)} age_s={time.time() - path.stat().st_mtime}', flush=True)
        return
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as stream:
            temporary = Path(stream.name)
            stream.write(payload)
            stream.flush()
            os.fsync(stream.fileno())
        os.link(temporary, path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)
    print(f'Cache miss written={path} sha256={digest(path)} bytes={len(payload)}', flush=True)


def keys(value, expected, name):
    if not isinstance(value, dict) or set(value) != set(expected):
        raise ValueError(f'{name} requires exactly {sorted(expected)}')


def integer(value, name):
    if type(value) is not int or value < 0:
        raise ValueError(f'{name} must be a nonnegative integer')
    return value


def stamp(value):
    seconds, nanoseconds = divmod(integer(value, 'timestamp'), 1_000_000_000)
    return {'sec': seconds, 'nanosec': nanoseconds}


def validate_contract(contract, root, sensor, channels, registry):
    """Bind producer assumptions to source bytes before receiving any events."""
    keys(contract, ('version', 'clock', 'provenance', 'lineage', 'camera_id', 'target_enabled',
                    'mission_assumptions', 'sources'), 'H-05 contract')
    if contract['version'] not in ('g2_h05_recording_v1', 'g2_h05_recording_v2'):
        raise ValueError('Unknown recording contract')
    check_finite_numbers(contract)
    episode_schema = validator().schema
    for key in ('provenance', 'lineage'):
        validator_class = type(validator())
        validator_class(episode_schema['properties'][key]).validate(contract[key])
    validator('channel_registry').validate(channels)
    assumptions = contract['mission_assumptions']
    fields = ('time_warp', 'integration_step_ns', 'control_period_ns', 'clock_mapping',
              'dynamics_validation', 'frame_validation', 'sensor_validation')
    if contract['version'] == 'g2_h05_recording_v2':
        fields += ('dynamics_binding',)
    keys(assumptions, fields, 'mission assumptions')
    if contract['version'] == 'g2_h05_recording_v2':
        reference = validate_binding(assumptions['dynamics_binding'])
        if sensor['source_sha256'] != reference['contract']['inputs']['inspector_spec.yaml']['sha256']:
            raise ValueError('Sensor and dynamics reference use different Inspector revisions')
    if type(assumptions['time_warp']) not in (int, float) or assumptions['time_warp'] != 1:
        raise ValueError('Operational producer requires unwarped mission time')
    for name in ('integration_step_ns', 'control_period_ns'):
        if integer(assumptions[name], name) == 0:
            raise ValueError(f'{name} must be positive')
    if assumptions['control_period_ns'] % assumptions['integration_step_ns']:
        raise ValueError('Control period must contain a whole number of integration steps')
    for name in ('clock_mapping', 'dynamics_validation', 'frame_validation', 'sensor_validation'):
        verify_reference(assumptions[name], root)
    if not isinstance(contract['target_enabled'], bool):
        raise ValueError('Target telemetry availability must be explicit')
    if not isinstance(contract['sources'], dict) or not contract['sources']:
        raise ValueError('Producer source manifest is required')
    for reference in contract['sources'].values():
        verify_reference(reference, root)
    for name, value in (('registry', registry), ('channels', channels)):
        if load_json(verify_reference(contract['sources'][name], root)) != value:
            raise ValueError(f'Caller {name} differs from producer source pin')
    provenance = contract['provenance']
    for reference in (provenance['dynamics']['source'], provenance['scene'], provenance['target_frame']['binding'],
                      provenance['sensor_reference'], provenance['timing_budget']['evidence']):
        verify_reference(reference, root)
    if load_json(verify_reference(provenance['sensor_reference'], root)) != sensor:
        raise ValueError('Caller sensor reference differs from producer contract')
    bindings = [item for item in sensor['camera_bindings'] if item['camera_id'] == contract['camera_id']]
    if len(bindings) != 1:
        raise ValueError('Producer camera must resolve to one calibrated binding')
    validate_registry_episodes([{'lineage': contract['lineage'], 'provenance': provenance}], registry)
    for channel in channels['channels'].values():
        verify_reference(channel['source'], root)
    return bindings[0]


def packet_at(contract, sensor, binding, capture, decision_ns, step):
    """Package delivered RGB while leaving unsupported pose and damage unavailable."""
    budget = contract['provenance']['timing_budget']['max_age_ns']
    available = capture is not None and capture['valid'] and decision_ns - capture['acquisition_ns'] <= budget
    reason = 'available' if available else 'missing' if capture is None else 'invalid' if not capture['valid'] else 'stale'
    image_id = capture['image_id'] if capture else f'{contract["lineage"]["episode_id"]}/unavailable/{step}'
    timing = {'availability': reason, 'valid': available, 'reason': reason,
              'acquisition_time': None, 'arrival_time': None, 'estimate_time': None,
              'delivery_latency_ns': None, 'inference_latency_ns': None, 'max_age_ns': None}
    if available:
        timing.update(acquisition_time=stamp(capture['acquisition_ns']), arrival_time=stamp(capture['arrival_ns']),
                      estimate_time=stamp(capture['ready_ns']), delivery_latency_ns=capture['arrival_ns'] - capture['acquisition_ns'],
                      inference_latency_ns=capture['ready_ns'] - capture['arrival_ns'], max_age_ns=budget)
    packet = {'contract_version': 'observation_contract_v1', 'privilege_profile': 'sensor_conditioned',
              'temporal': {'clock': copy.deepcopy(contract['clock']), 'episode_id': contract['lineage']['episode_id'],
                           'scenario_family_id': contract['lineage']['scenario_family_id'], 'step_index': step,
                           'decision_time': stamp(decision_ns), 'fault_status': 'not_emitted', 'fault_event_ids': None,
                           'channels': {'camera_rgb': timing}},
              'camera_observation': {'image_id': image_id, 'camera_id': contract['camera_id'],
                                     'calibration_id': sensor['version'], 'image_asset_ref': capture['asset']['path'] if available else None,
                                     'capture_time': timing['acquisition_time']},
              'pose_estimate': {'estimate_id': f'{image_id}/unavailable', 'source_image_id': image_id,
                                'reference_frame': 'jwst_body', 'camera_frame': binding['camera_frame'],
                                'transform_direction': 'reference_to_camera', 'position_m': None, 'orientation_xyzw': None,
                                'valid': False, 'status': 'not_available', 'confidence': None,
                                'confidence_definition': 'not_available', 'pose_covariance': None,
                                'uncertainty_status': 'not_available', 'model_id': 'no_pose_estimator',
                                'model_revision': 'g2_h05_recording_v1'}, 'damage_estimates': []}
    validate_packet(packet, sensor_reference=sensor)
    return packet


def compile_events(contract, events, *, root, sensor, channels, registry):
    """Keep truth and commands outside the causal observation stream."""
    binding = validate_contract(contract, root, sensor, channels, registry)
    samples, packets, truth, commands, seen = [], [], [], [], {}
    actions, action_states = [], {}
    latest_capture = None
    assets = {}
    last_recorded = last_decision = None
    for index, event in enumerate(events):
        keys(event, ('sequence', 'recorded_ns', 'kind', 'payload', 'evidence'), 'producer event')
        check_finite_numbers(event)
        if type(event['sequence']) is not int or event['sequence'] != index:
            raise ValueError('Producer event sequence must begin at zero and remain contiguous')
        recorded = integer(event['recorded_ns'], 'recorded_ns')
        if last_recorded is not None and recorded < last_recorded:
            raise ValueError('Producer event time regressed')
        verify_reference(event['evidence'], root)
        payload, kind = event['payload'], event['kind']
        if kind == 'camera':
            keys(payload, ('image_id', 'asset', 'acquisition_ns', 'arrival_ns', 'ready_ns', 'valid'), 'camera event')
            times = [integer(payload[name], name) for name in ('acquisition_ns', 'arrival_ns', 'ready_ns')]
            if not times[0] <= times[1] <= times[2] <= recorded:
                raise ValueError('Camera event violates acquisition/arrival/readiness ordering')
            if type(payload['valid']) is not bool or not isinstance(payload['image_id'], str) or not payload['image_id'].strip():
                raise ValueError('Camera identity and validity are required')
            if payload['image_id'] in seen:
                raise ValueError('A capture is recorded once; reuse occurs only at decisions')
            seen[payload['image_id']] = True
            if payload['valid']:
                verify_reference(payload['asset'], root)
                path = payload['asset']['path']
                if path in assets and assets[path] != payload['asset']['sha256']:
                    raise ValueError('Camera asset changed during an episode')
                assets[path] = payload['asset']['sha256']
            elif payload['asset'] is not None:
                raise ValueError('Invalid camera event must not carry an image asset')
            if latest_capture is None or payload['acquisition_ns'] > latest_capture['acquisition_ns']:
                latest_capture = copy.deepcopy(payload)
        elif kind == 'telemetry':
            if integer(payload.get('acquisition_ns'), 'acquisition_ns') > recorded:
                raise ValueError('Telemetry was recorded before acquisition')
            if payload.get('arrival_ns') is not None and payload['arrival_ns'] > recorded:
                raise ValueError('Telemetry was recorded before delivery')
            samples.append(copy.deepcopy(payload))
        elif kind == 'decision':
            keys(payload, ('decision_ns',), 'decision event')
            decision = integer(payload['decision_ns'], 'decision_ns')
            if decision != recorded or last_decision is not None and decision <= last_decision:
                raise ValueError('Decision must be recorded at its strictly increasing mission epoch')
            packets.append(packet_at(contract, sensor, binding, latest_capture, decision, len(packets)))
            last_decision = decision
        elif kind == 'action':
            from mission_events import validate_action
            validate_action(payload)
            prior = action_states.get(payload['action_id'])
            if payload['status'] == 'intent':
                if prior is not None:
                    raise ValueError('Native action identity was reused')
            elif prior is None or prior['status'] != 'intent':
                raise ValueError('Native action outcome lacks an unresolved intent')
            elif any(payload[key] != prior[key] for key in ('request', 'native_command')):
                raise ValueError('Native action outcome changed its request')
            action_states[payload['action_id']] = copy.deepcopy(payload)
            actions.append(copy.deepcopy(event))
        elif kind in ('truth', 'command'):
            if kind == 'command' and contract['version'] == 'g2_h05_recording_v2':
                assumptions = contract['mission_assumptions']
                validate_burn_interval(payload, assumptions['dynamics_binding'], assumptions['integration_step_ns'])
            (truth if kind == 'truth' else commands).append(copy.deepcopy(event))
        else:
            raise ValueError(f'Unknown producer event kind: {kind}')
        last_recorded = recorded
    if any(row['status'] in ('intent', 'unknown') for row in action_states.values()):
        raise ValueError('Cannot compile a completed episode with unresolved native actions')
    episode = {'version': 'g2_18_episode_v1', 'provenance': copy.deepcopy(contract['provenance']),
               'lineage': copy.deepcopy(contract['lineage']), 'packets': packets, 'assets': assets,
               'telemetry': {'target_enabled': contract['target_enabled'], 'samples': sorted(samples, key=lambda item: (item['channel'], item['acquisition_ns']))},
               'labels': {'event_status': 'not_emitted', 'events': []}}
    splits = {'version': 'g2_18_split_assignments_v1', 'source': contract['sources']['registry'],
              'families': {row['family_id']: row['role'] for row in registry['families']}}
    validate_episode(episode, sensor, channels, splits)
    return episode, {'truth': truth, 'commands': commands, 'actions': actions,
                     'mission_assumptions': contract['mission_assumptions']}


class EventJournal:
    """Persist independently hashed events under one writer lease with exact resume."""

    def __init__(self, directory, identity):
        self.directory = Path(directory)
        self.directory.mkdir(parents=True, exist_ok=True)
        self.lock = (self.directory / '.writer.lock').open('a')
        try:
            fcntl.flock(self.lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            install(self.directory / 'identity.json', identity)
        except Exception:
            self.close()
            raise

    def append(self, event):
        index = integer(event['sequence'], 'sequence')
        if index and not (self.directory / f'event_{index - 1}.json').exists():
            raise ValueError('Event journal cannot skip an index')
        install(self.directory / f'event_{index}.json', event)

    def events(self):
        paths = sorted(self.directory.glob('event_*.json'), key=lambda path: int(path.stem.split('_')[1]))
        for index, path in enumerate(paths):
            value = load_json(path)
            if value['sequence'] != index:
                raise ValueError('Event journal has a missing or reordered event')
            yield value

    def close(self):
        self.lock.close()

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()


def mission_events_from_receipt(path, *, root, contract, channels):
    """Verify the complete mission journal and callback chain before compilation."""
    from camera_events import read_camera_receipt
    from telemetry_events import read_telemetry_receipt
    path = Path(path).resolve()
    path.relative_to(Path(root).resolve())
    receipt = load_json(path)
    keys(receipt, ('schema', 'clock', 'identity', 'compiler_events', 'events', 'counts', 'pilot_accepted', 'operational_ready'), 'completed mission receipt')
    if receipt['schema'] != 'g2_mission_receipt_v2' or receipt['clock'] != contract['clock']:
        raise ValueError('Compilation requires an identity-bound mission receipt with the contract clock')
    identity_path = verify_reference(receipt['identity'], root)
    if identity_path != path.parent / 'identity.json':
        raise ValueError('Mission identity belongs to a different journal')
    identity = load_json(identity_path)
    if identity['schema'] != 'g2_mission_recording_v1' or identity['clock'] != contract['clock'] or identity['channels'] != channels or identity['target_enabled'] != contract['target_enabled']:
        raise ValueError('Mission identity differs from the producer contract')
    events = []
    for index, ref in enumerate(receipt['events']):
        event_path = verify_reference(ref, root)
        if event_path != path.parent / f'event_{index}.json':
            raise ValueError('Mission receipt reorders or replaces a journal event')
        event = load_json(event_path)
        if event['sequence'] != index:
            raise ValueError('Mission receipt event indices are not contiguous')
        if event['kind'] == 'camera':
            camera = read_camera_receipt(event['evidence'], root=root, clock=contract['clock'])
            expected = {key: camera[key] for key in ('image_id', 'asset', 'valid', 'acquisition_ns', 'arrival_ns', 'ready_ns')}
            if event['payload'] != expected or event['recorded_ns'] != camera['ready_ns']:
                raise ValueError('Mission camera event differs from its completed callbacks')
        elif event['kind'] == 'telemetry':
            telemetry = read_telemetry_receipt(event['evidence'], root=root, clock=contract['clock'], channels=channels,
                                               target_enabled=contract['target_enabled'])
            if event['payload'] != telemetry['sample'] or event['recorded_ns'] != telemetry['recorded_ns']:
                raise ValueError('Mission telemetry event differs from its completed callbacks')
        events.append(event)
    if set(path.parent.glob('event_*.json')) != {path.parent / f'event_{index}.json' for index in range(len(events))}:
        raise ValueError('Mission receipt omits or invents journal events')
    stream_path = verify_reference(receipt['compiler_events'], root)
    if stream_path != path.parent / 'events.jsonl' or stream_path.read_bytes() != b''.join(canonical(event) + b'\n' for event in events):
        raise ValueError('Mission compiler stream differs from the complete journal')
    counts = {kind: sum(event['kind'] == kind for event in events) for kind in sorted({event['kind'] for event in events})}
    if receipt['counts'] != counts or receipt['pilot_accepted'] is not False or receipt['operational_ready'] is not False:
        raise ValueError('Mission receipt changed its census or acceptance claims')
    return events


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('contract', 'sensor', 'channels', 'registry', 'input-root', 'output'):
        parser.add_argument(f'--{name}', type=Path, required=True)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument('--events', type=Path)
    source.add_argument('--mission-receipt', type=Path)
    args = parser.parse_args()
    source_name = 'mission_receipt' if args.mission_receipt else 'events'
    source_path = getattr(args, source_name)
    identity = {name: digest(getattr(args, name)) for name in ('contract', 'sensor', 'channels', 'registry', source_name)}
    identity['implementation'] = digest(Path(__file__))
    identity['dynamics_implementation'] = digest(Path(__file__).with_name('dynamics_reference.py'))
    if args.mission_receipt:
        identity['callback_implementations'] = {name: digest(Path(__file__).with_name(name))
                                                for name in ('camera_events.py', 'telemetry_events.py', 'mission_events.py')}
    contract, sensor, channels, registry = [load_json(getattr(args, name)) for name in ('contract', 'sensor', 'channels', 'registry')]
    if digest(args.registry) != contract['sources']['registry']['sha256']:
        raise ValueError('Caller registry differs from producer source pin')
    if args.mission_receipt:
        events = mission_events_from_receipt(source_path, root=args.input_root, contract=contract, channels=channels)
    else:
        with source_path.open() as stream:
            events = [json.loads(line) for line in stream]
    print(f'Compiling H-05 input={source_path} output={args.output} identity={hashlib.sha256(canonical(identity)).hexdigest()}', flush=True)
    with EventJournal(args.output, identity) as journal:
        for event in events:
            journal.append(event)
        episode, restricted = compile_events(contract, journal.events(), root=args.input_root, sensor=sensor, channels=channels, registry=registry)
        install(args.output / 'episode.json', episode)
        install(args.output / 'restricted_truth_commands.json', restricted)
        install(args.output / 'receipt.json', {'schema': 'g2_h05_receipt_v1', 'identity': identity,
                                             'episode_sha256': digest(args.output / 'episode.json'),
                                             'restricted_sha256': digest(args.output / 'restricted_truth_commands.json'),
                                             'decisions': len(episode['packets']), 'pilot_accepted': False, 'operational_ready': False})
    print(f'H-05 compilation complete decisions={len(episode["packets"])} output={args.output} operational_ready={False}', flush=True)


if __name__ == '__main__':
    main()
