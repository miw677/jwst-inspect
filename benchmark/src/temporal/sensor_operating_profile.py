"""Bind benchmark sensor effects and a conditional motion-age budget to retained sources."""
import argparse
import math
from pathlib import Path

from camera_events import read_camera_receipt, reference
from camera_timing import sourced_value
from group3_frame_timing import audit_clock
from handoff import digest, install, load_json, verify_reference
from native_sensor_proxy import read_profile
from native_timing_suite import sourced
from sensor_configuration import read_settings


def absolute_reference(path):
    path = Path(path).resolve()
    return {'path': str(path), 'sha256': digest(path)}


def camera_frames(arm):
    """Read source-bound native poses only for the restricted evaluator."""
    arm = Path(arm)
    clock, _, _ = audit_clock(arm)
    rows = []
    for path in (arm/'source_camera').glob('capture_*.json'):
        receipt = read_camera_receipt(reference(path, arm), root=arm, clock=clock)
        event = load_json(verify_reference(receipt['events'][0], arm))
        callback = load_json(verify_reference(event['evidence'], arm))
        pair = load_json(verify_reference(callback['capture'], arm))
        frame_path = verify_reference(pair['restricted_frame'], arm)
        rows.append({'receipt': receipt, 'frame': load_json(frame_path), 'source': absolute_reference(frame_path)})
    rows.sort(key=lambda row: row['receipt']['acquisition_ns'])
    if not rows or len({row['receipt']['acquisition_ns'] for row in rows}) != len(rows):
        raise ValueError('Operating profile needs unique actual camera epochs')
    return rows


def binding(frame):
    return {key: frame[key] for key in ('source_camera_prim', 'camera_calibration', 'camera_in_body_transform',
                                       'coordinate_frame', 'units', 'quaternion_order', 'dt_s', 'scene')}


def motion_budget(mission, mount, max_age_ns):
    """Derive an age ceiling from declared motion limits without fitting observed residuals."""
    names = ('velocity_limit_mps', 'angular_velocity_limit_radps', 'standoff_tolerance_m', 'camera_alignment_tolerance_deg')
    if any(type(mission[name]) not in (int, float) or not math.isfinite(mission[name]) or mission[name] <= 0 for name in names):
        raise ValueError('Motion budget requires finite positive mission limits')
    if type(max_age_ns) is not int or max_age_ns <= 0:
        raise ValueError('Motion budget requires a positive sourced age ceiling')
    lever = math.sqrt(sum(float(value)**2 for value in mount[3][:3]))
    speed = mission['velocity_limit_mps']+mission['angular_velocity_limit_radps']*lever
    angle = math.radians(mission['camera_alignment_tolerance_deg'])
    candidates = {'inherited_freshness': max_age_ns,
                  'camera_translation': math.floor(mission['standoff_tolerance_m']/speed*1e9),
                  'camera_rotation': math.floor(angle/mission['angular_velocity_limit_radps']*1e9)}
    if min(candidates.values()) <= 0:
        raise ValueError('Motion budget has no positive representable interval')
    return {'mission_limits': {name: mission[name] for name in names}, 'mount_lever_m': lever,
            'camera_speed_bound_mps': speed, 'angular_speed_bound_radps': mission['angular_velocity_limit_radps'],
            'translation_allowance_m': mission['standoff_tolerance_m'], 'rotation_allowance_rad': angle,
            'candidates_ns': candidates, 'alignment_budget_ns': min(candidates.values()),
            'limiting_terms': [name for name, value in candidates.items() if value == min(candidates.values())]}


def derive(source_root, proxy_path):
    """Keep benchmark assumptions distinct from measured detector properties."""
    source_root, proxy_path = Path(source_root).resolve(), Path(proxy_path).resolve()
    native = load_json(source_root/'result.json')
    admission = load_json(source_root/'admission.json')
    if native['runtime_executed'] is not True or set(native['arms']) != set(admission['protocol']['arms']):
        raise ValueError('Operating profile requires a completed source run with every arm')
    proxy, assumptions, settings = read_profile(proxy_path)
    maximum = sourced_value(admission['settings_evidence']['max_age_ns'])
    if maximum['units'] != 'ns' or maximum['value'] != admission['settings']['max_age_ns']:
        raise ValueError('Source age setting changed or uses different units')
    spec = load_json(assumptions['source_delivery']['path'])
    if spec['max_age_ns'] != maximum:
        raise ValueError('Proxy and native source use different age policies')
    delivery = read_settings(spec['settings']['path'])
    if digest(spec['settings']['path']) != spec['settings']['sha256']:
        raise ValueError('Source delivery settings changed')
    roles = {}
    for role, arm_result in native['arms'].items():
        frames = camera_frames(source_root/role)
        fixed = binding(frames[0]['frame'])
        if any(binding(row['frame']) != fixed for row in frames):
            raise ValueError('Source camera binding changed within its arm')
        budget = motion_budget(arm_result['mission'], fixed['camera_in_body_transform'], maximum['value'])
        roles[role] = {'binding': fixed, 'budget': budget, 'clock': frames[0]['receipt']['clock'] if 'clock' in frames[0]['receipt'] else load_json(source_root/role/'source_camera/identity.json')['clock'],
                       'source_frames': [row['source'] for row in frames]}
    return {'schema': 'g2_sensor_operating_profile_v1', 'source_root': str(source_root),
            'source_run': absolute_reference(source_root/'result.json'), 'source_admission': absolute_reference(source_root/'admission.json'),
            'proxy_profile': absolute_reference(proxy_path), 'roles': roles, 'max_age_ns': maximum,
            'camera_delivery': delivery, 'proxy_settings': {name: read_settings(path) for name, path in settings.items()},
            'scope': 'Conditional benchmark motion-staleness envelope for this native binding; not detector calibration or total controller error',
            'assumptions': ['Use the mission standoff tolerance as a separate camera translation-staleness allowance.',
                            'Use the mission pointing tolerance as a separate rotation-staleness allowance.',
                            'Bound fixed-mount camera speed by body speed plus angular speed times mount lever arm.',
                            'These full allowances do not reserve margin for existing control or perception errors.',
                            'Finite native samples cannot prove a continuous-time speed bound between samples.',
                            'Bias, drift, latency and loss retain their declared synthetic proxy provenance.'],
            'unresolved': ['detector bias and drift calibration', 'time-integrated exposure', 'continuous dynamics envelope', 'total control error budget'],
            'sensor_calibrated': False, 'full_flight_qualified': False}


def read_operating_profile(path):
    path = Path(path).resolve()
    profile = load_json(path)
    if profile.get('schema') != 'g2_sensor_operating_profile_v1':
        raise ValueError('Unknown sensor operating profile')
    for key in ('source_run', 'source_admission', 'proxy_profile'):
        ref = profile[key]
        if digest(ref['path']) != ref['sha256']:
            raise ValueError('Operating profile source changed')
    if profile != derive(profile['source_root'], profile['proxy_profile']['path']):
        raise ValueError('Operating profile differs from its source derivation')
    return profile


def prepare(source_root, proxy_path, output):
    output = Path(output).resolve()
    output.mkdir(parents=True, exist_ok=True)
    profile = derive(source_root, proxy_path)
    path = output/'profile.json'
    install(path, profile)
    source_spec = load_json(load_json(verify_reference(load_json(proxy_path)['assumptions'], Path(proxy_path).parent))['source_delivery']['path'])
    for role, row in profile['roles'].items():
        budget = sourced(path, f'/roles/{role}/budget/alignment_budget_ns', row['budget']['alignment_budget_ns'], 'ns', profile['scope'])
        install(output/f'{role}_settings.json', {'schema': 'g2_resolved_settings_v1', 'settings': {'camera.alignment_budget_ns': budget}})
        install(output/f'{role}_live_spec.json', {**source_spec, 'alignment_budget_ns': budget, 'require_alignment': True})
    print(f'Operating profile prepared path={path} budgets={ {role: row["budget"]["alignment_budget_ns"] for role, row in profile["roles"].items()} } detector_calibrated={False}', flush=True)
    return profile


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, required=True)
    parser.add_argument('--proxy-profile', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    prepare(args.source, args.proxy_profile, args.output)
