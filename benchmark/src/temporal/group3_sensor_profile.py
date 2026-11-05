"""Build native camera declarations from complete verified retained acquisitions."""
import argparse
import copy
from pathlib import Path

from camera_timing import CameraTimingPolicy, sourced_value
from camera_events import reference, select_recorded_camera
from group3_frame_timing import collect
from handoff import EventJournal, digest, install, load_json
from sensor_configuration import read_settings, seconds_ns


def build_profile(input_root, rows, provenance, settings_path=None):
    """Retain native camera metadata and sourced policy without inventing calibration."""
    input_root = Path(input_root).resolve()
    admission = load_json(input_root / 'admission.json')
    settings = admission['settings']
    evidence = {name: sourced_value(admission['settings_evidence'][name]) for name in ('capture_every', 'resolution', 'max_age_ns')}
    if any(settings[name] != row['value'] for name,row in evidence.items()):
        raise ValueError('Native launch setting differs from its evidence')
    if evidence['capture_every']['units'] != 'control_steps' or evidence['resolution']['units'] != 'pixels':
        raise ValueError('Native cadence or resolution units differ')
    resolution = settings['resolution']
    if not isinstance(resolution, list) or len(resolution) != 2 or any(type(value) is not int or value <= 0 for value in resolution):
        raise ValueError('Native capture resolution must contain positive pixel dimensions')
    overrides = read_settings(settings_path)
    if set(overrides) - {'camera.max_age_ns', 'camera.alignment_budget_ns'}:
        raise ValueError('Native camera policy accepts only freshness and alignment-age settings')
    profiles = {}
    for role in admission['protocol']['arms']:
        selected = [row for row in rows if row['role'] == role]
        if not selected:
            raise ValueError('Native profile requires every declared arm')
        frame = selected[0]['frame']
        binding = {key: frame[key] for key in ('source_camera_prim', 'camera_calibration', 'camera_in_body_transform', 'coordinate_frame', 'units', 'quaternion_order', 'dt_s')}
        if any({key: row['frame'][key] for key in binding} != binding for row in selected):
            raise ValueError('Native camera profile changes within an arm')
        native = load_json(input_root / 'result.json')['arms'][role]
        if native['mission']['dt_s'] != frame['dt_s'] or native['runtime']['group2_capture']['resolution'] != resolution:
            raise ValueError('Retained camera differs from executed native settings')
        clock = load_json(input_root / role / 'clock/identity.json')['clock']
        policy = {'schema': 'g2_camera_timing_policy_v1', 'camera_id': frame['source_camera_prim'], 'clock': clock,
                  'max_age_ns': overrides.get('camera.max_age_ns', evidence['max_age_ns']),
                  'alignment_budget_ns': overrides.get('camera.alignment_budget_ns'), 'qualification': 'declared_benchmark_policy'}
        CameraTimingPolicy(policy)
        profiles[role] = {'camera': binding, 'resolution_pixels': resolution, 'resolution_evidence': evidence['resolution'],
                          'scene_frame': {'source_contract': frame['scene']['source_contract'], 'physical_calibration_validated': False},
                          'sample_period_ns': seconds_ns(frame['dt_s']) * settings['capture_every'],
                          'sample_period_kind': 'nominal_declared_cadence', 'cadence_evidence': evidence['capture_every'],
                          'clock': clock, 'timing_policy': policy, 'captures': len(selected),
                          'frame_evidence': [row['frame_sha256'] for row in selected],
                          'optics_units': 'native USD camera attribute values; pixel projection calibration unresolved',
                          'mount_convention': 'camera-to-body USD row-vector matrix; translation in native metre scene',
                          'camera_kind': 'rendered_observation_proxy', 'calibration_status': 'declared_native_attributes',
                          'sensor_latency_ns': None, 'dropout_probability': None, 'bias': None, 'drift_per_s': None,
                          'channels': {'camera_rgb': {'model_input': True, 'source_kind': 'rendered_observation_proxy'},
                                       'inspector': {'model_input': False, 'availability': 'unavailable', 'reason': 'Native body state is restricted truth'},
                                       'environment': {'model_input': False, 'availability': 'unavailable', 'reason': 'No measured environmental channel connected'},
                                       'target': {'model_input': False, 'availability': 'disabled', 'reason': 'Target telemetry is disabled; target state remains restricted truth'}}}
    return {'schema': 'g2_group3_sensor_profile_v1', 'source': provenance['source'], 'native_job': provenance['native_job'],
            'input_sha256': provenance['inputs'], 'profiles': profiles, 'sensor_calibrated': False, 'operational_ready': False,
            'unresolved': ['pixel projection calibration', 'measured sensor latency and imperfections', 'complete timed sequence acceptance'] +
                          [f'{role}.camera.alignment_budget_ns' for role,item in profiles.items() if item['timing_policy']['alignment_budget_ns'] is None]}


def run(input_root, source_root, output, settings_path=None, projection_capture=None, projection_audit=None):
    input_root, source_root, output = (Path(path).resolve() for path in (input_root, source_root, output))
    rows, provenance = collect(input_root, source_root)
    profile = build_profile(input_root, rows, provenance, settings_path)
    if (projection_capture is None) != (projection_audit is None):
        raise ValueError('Projection capture and audit must be supplied together')
    if projection_capture is not None:
        from native_projection import attach_profile
        profile = attach_profile(profile, projection_capture, projection_audit)
    identity = {'schema': 'g2_group3_sensor_profile_run_v1', 'profile': profile,
                'implementation': {name: digest(Path(__file__).with_name(name)) for name in ('group3_sensor_profile.py', 'camera_timing.py', 'group3_frame_timing.py', 'group3_capture.py', 'camera_events.py', 'sensor_configuration.py', 'native_projection.py', 'capture_native_projection.py')}}
    with EventJournal(output, identity):
        install(output / 'sensor_profile.json', profile)
        for role, values in profile['profiles'].items():
            install(output / f'{role}_timing_policy.json', values['timing_policy'])
    print(f'Native sensor profile roles={len(profile["profiles"])} captures={len(rows)} output={output} sensor_calibrated={False}', flush=True)
    return copy.deepcopy(profile)


def audit_timing(input_root, rows, profile):
    """Exercise selection and refusal boundaries using complete real camera receipts."""
    policies = {role: CameraTimingPolicy(value['timing_policy']) for role,value in profile['profiles'].items()}
    results = []
    for row in rows:
        policy = policies[row['role']]
        root = Path(input_root) / row['role']
        receipt = reference(root / row['receipt_path'], root)
        arguments = {'root': root, 'policy': policy, 'camera_id': row['frame']['source_camera_prim'], 'require_alignment': False}
        selected = select_recorded_camera(receipt, decision_ns=row['ready_ns'], **arguments)
        stale_epoch = max(row['ready_ns'], row['acquisition_ns'] + policy.document['max_age_ns']['value'] + 1)
        stale = select_recorded_camera(receipt, decision_ns=stale_epoch, **arguments)
        future = select_recorded_camera(receipt, decision_ns=row['ready_ns']-1, **arguments) if row['ready_ns'] else None
        unresolved_refused = None
        if policy.document['alignment_budget_ns'] is None:
            try:
                select_recorded_camera(receipt, decision_ns=row['ready_ns'], **{**arguments, 'require_alignment': True})
            except ValueError as error:
                if 'alignment budget is unresolved' not in str(error):
                    raise
                unresolved_refused = True
            else:
                raise ValueError('Strict camera selection accepted an unresolved alignment budget')
        if stale['valid'] or stale['asset'] is not None or stale['status'] != 'stale' or future is not None and (future['valid'] or future['asset'] is not None or future['status'] != 'future'):
            raise ValueError('Camera selection exposed a stale or future asset')
        results.append({'role': row['role'], 'image_id': row['image_id'], 'decision_ns': row['ready_ns'], 'age_ns': selected['age_ns'],
                        'status': selected['status'], 'valid': selected['valid'], 'stale_refused': not stale['valid'],
                        'future_refused': None if future is None else not future['valid'], 'unresolved_alignment_refused': unresolved_refused})
    return results


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('input-root', 'source-root', 'output'):
        parser.add_argument(f'--{name}', type=Path, required=True)
    parser.add_argument('--settings', type=Path)
    parser.add_argument('--projection-capture', type=Path)
    parser.add_argument('--projection-audit', type=Path)
    args = parser.parse_args()
    run(args.input_root, args.source_root, args.output, args.settings, args.projection_capture, args.projection_audit)
