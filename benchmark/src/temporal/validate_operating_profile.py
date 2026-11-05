"""Measure conditional motion staleness and timing on complete retained native callbacks."""
from collections import Counter
import os
from pathlib import Path
import time

from camera_events import read_camera_receipt
from camera_timing import CameraTimingPolicy
from group3_frame_timing import journal
from handoff import digest, install, load_json, verify_reference
from native_timing_suite import sourced
from retained_quality import distribution, write_csv
from sensor_operating_profile import binding, camera_frames, read_operating_profile
from sensor_configuration import read_settings
from validate_sensor_proxy import run as audit_proxy


def independent_run(profile, root):
    """Reject qualification against the run used to derive the profile."""
    if Path(profile['source_root']).resolve() == Path(root).resolve() or digest(Path(root)/'result.json') == profile['source_run']['sha256']:
        raise ValueError('Operating validation requires a separate native run')


def rotation_angle(left, right):
    import torch
    delta = left.transpose(-1, -2) @ right
    sine = torch.linalg.vector_norm(torch.stack((delta[..., 2, 1]-delta[..., 1, 2], delta[..., 0, 2]-delta[..., 2, 0], delta[..., 1, 0]-delta[..., 0, 1]), dim=-1), dim=-1)/2
    cosine = (delta.diagonal(dim1=-2, dim2=-1).sum(-1)-1)/2
    return torch.atan2(sine, cosine.clamp(-1, 1))


def motion_rows(frames, requests, budget):
    """Batch independent restricted pose comparisons without exposing them to inference."""
    import torch
    epochs = [row['receipt']['acquisition_ns'] for row in frames]
    index = {stamp: number for number, stamp in enumerate(epochs)}
    matrices = torch.tensor([row['frame']['camera_world_transform_gt'] for row in frames], device='cuda', dtype=torch.float64)
    if not bool(torch.isfinite(matrices).all()):
        raise ValueError('Native camera pose is nonfinite')
    durations = torch.diff(torch.tensor(epochs, device='cuda', dtype=torch.float64))/1e9
    if not len(durations) or not bool((durations > 0).all()):
        raise ValueError('Motion audit requires increasing retained native epochs')
    speed = torch.linalg.vector_norm(torch.diff(matrices[:, 3, :3], dim=0), dim=-1)/durations
    angular = rotation_angle(matrices[:-1, :3, :3], matrices[1:, :3, :3])/durations
    states = [row['frame']['true_state'] for row in frames]
    body_speed = torch.linalg.vector_norm(torch.tensor([row['linear_velocity_mps'] for row in states], device='cuda', dtype=torch.float64), dim=-1)
    body_angular = torch.linalg.vector_norm(torch.tensor([row['angular_velocity_radps'] for row in states], device='cuda', dtype=torch.float64), dim=-1)
    left, right = [], []
    for row in requests:
        if row['acquisition_ns'] not in index or row['decision_ns'] not in index:
            raise ValueError('No exact native pose at acquisition or decision; interpolation is refused')
        left.append(index[row['acquisition_ns']])
        right.append(index[row['decision_ns']])
    offsets = torch.linalg.vector_norm(matrices[right, 3, :3]-matrices[left, 3, :3], dim=-1)
    angles = rotation_angle(matrices[left, :3, :3], matrices[right, :3, :3])
    for row, distance, angle in zip(requests, offsets.tolist(), angles.tolist(), strict=True):
        row.update(translation_staleness_m=distance, rotation_staleness_rad=angle,
                   motion_allowance_pass=distance <= budget['translation_allowance_m'] and angle <= budget['rotation_allowance_rad'])
    passed = bool((speed <= budget['camera_speed_bound_mps']).all() and (angular <= budget['angular_speed_bound_radps']).all()
                  and (body_speed <= budget['mission_limits']['velocity_limit_mps']).all() and (body_angular <= budget['angular_speed_bound_radps']).all())
    return {'camera_interval_speed_mps': distribution(speed), 'camera_interval_angular_speed_radps': distribution(angular),
            'body_sample_speed_mps': distribution(body_speed), 'body_sample_angular_speed_radps': distribution(body_angular),
            'translation_staleness_m': distribution(offsets), 'rotation_staleness_rad': distribution(angles),
            'sampled_motion_envelope_pass': passed, 'continuous_motion_envelope_proven': False}


def delivery_rows(role, channel, packets, epochs):
    """Separate intended delay, native callback rounding, loss and right-censoring."""
    rows = []
    for packet in packets:
        arrived = packet.get('arrival_ns', packet.get('delivery_ns'))
        acquisition, scheduled = packet['acquisition_ns'], packet['scheduled_arrival_ns']
        status = packet['status']
        if status == 'delivered':
            candidates = [stamp for stamp in epochs if stamp >= scheduled and stamp >= acquisition]
            if arrived is None or not candidates or arrived != min(candidates):
                raise ValueError('Delivery is not the first eligible retained native epoch')
        elif arrived is not None:
            raise ValueError('Undelivered sample has an arrival timestamp')
        if status == 'pending' and scheduled <= epochs[-1]:
            raise ValueError('Pending sample was eligible for delivery before native shutdown')
        rows.append({'role': role, 'channel': channel, 'sample_id': packet.get('sample_id', packet.get('image_id')),
                     'status': status, 'acquisition_ns': acquisition, 'scheduled_arrival_ns': scheduled, 'arrival_ns': arrived,
                     'last_delivery_opportunity_ns': epochs[-1],
                     'modeled_delay_ns': scheduled-acquisition,
                     'actual_delay_ns': arrived-acquisition if arrived is not None else None,
                     'callback_rounding_ns': arrived-scheduled if arrived is not None else None})
    return rows


def run(profile_path, root, output):
    """Qualify a conditional retrospective policy without rewriting original native decisions."""
    import torch
    profile_path, root, output = Path(profile_path).resolve(), Path(root).resolve(), Path(output).resolve()
    if not os.environ.get('SLURM_JOB_ID') or not torch.cuda.is_available() or torch.cuda.device_count() != 1:
        raise ValueError('Operating validation requires one scheduled CUDA device')
    profile = read_operating_profile(profile_path)
    independent_run(profile, root)
    native = load_json(root/'result.json')
    if set(native['arms']) != set(profile['roles']):
        raise ValueError('Operating validation omitted a source role')
    output.mkdir(parents=True, exist_ok=True)
    identity = {'profile_sha256': digest(profile_path), 'source_root': str(root),
                'source_files': {str(p.relative_to(root)): digest(p) for p in root.rglob('*') if p.is_file()},
                'implementation': {p.name: digest(p) for p in Path(__file__).parent.glob('*.py')},
                'quantile': float(os.environ.get('G2_QUALITY_QUANTILE', '0.95')),
                'proxy_ulps': float(os.environ.get('G2_SENSOR_PROXY_ROUNDOFF_ULPS', '16')), 'torch': torch.__version__}
    install(output/'identity.json', identity)
    if (output/'complete.json').exists():
        for name, checksum in load_json(output/'complete.json')['files'].items():
            if digest(output/name) != checksum:
                raise ValueError('Completed operating audit artifact changed')
        print(f'Operating audit cache hit path={output} age_s={time.time()-(output/"complete.json").stat().st_mtime} recomputed={False}', flush=True)
        return load_json(output/'summary.json')
    print(f'Operating audit cache miss path={output} native={root} source={profile["source_root"]}', flush=True)
    proxy_audit = audit_proxy(root, output/'proxy')
    execution = None
    if (root/'operating-admission.json').exists():
        from native_operating_profile import audit_native
        execution = audit_native(root, profile_path)
    reports, decisions, deliveries = {}, [], []
    for role, declared in profile['roles'].items():
        arm = root/role
        frames = camera_frames(arm)
        if any(binding(row['frame']) != declared['binding'] for row in frames):
            raise ValueError('Evaluation camera differs from the operating binding')
        budget = declared['budget']
        if any(native['arms'][role]['mission'][key] != value for key, value in budget['mission_limits'].items()):
            raise ValueError('Evaluation changed the declared motion envelope')
        profile_ref = sourced(profile_path, f'/roles/{role}/budget/alignment_budget_ns', budget['alignment_budget_ns'], 'ns', profile['scope'])
        policy = CameraTimingPolicy({**load_json(arm/'delivery/policy.json'), 'alignment_budget_ns': profile_ref})
        if policy.document['max_age_ns'] != profile['max_age_ns']:
            raise ValueError('Evaluation changed the source freshness policy')
        original_proxy = load_json(arm/'sensor_proxy/profile.json')
        if original_proxy['profile_sha256'] != profile['proxy_profile']['sha256']:
            raise ValueError('Evaluation changed the sourced sensor effects')
        delivery_identity = load_json(arm/'delivery/decisions/identity.json')
        delivery_spec = load_json(delivery_identity['specification'])
        if read_settings(delivery_spec['settings']['path']) != profile['camera_delivery']:
            raise ValueError('Evaluation changed the sourced camera delivery settings')
        current, masks = [], Counter()
        for row in journal(arm/'delivery/decisions'):
            decision = row['decision_epoch']['mission_ns']
            receipt = read_camera_receipt(row['belief_receipt'], root=arm, clock=policy.document['clock']) if row['belief_receipt'] else None
            selected = policy.select(receipt, decision, clock=policy.document['clock'], camera_id=policy.document['camera_id'], require_alignment=True)
            masks['camera/'+row['selection']['status']] += 1
            if receipt:
                current.append({'role': role, 'channel': 'camera_rgb', 'step': row['step'], 'decision_ns': decision,
                                'acquisition_ns': receipt['acquisition_ns'], 'arrival_ns': receipt['arrival_ns'],
                                'age_ns': selected['age_ns'], 'original_valid': True, 'budget_valid': selected['valid']})
        for row in journal(arm/'sensor_proxy/decisions'):
            decision = row['epoch']['mission_ns']
            for name, selected in row['selection'].items():
                masks[name+'/'+selected['status']] += 1
                if selected['valid']:
                    sample = selected['sample']
                    current.append({'role': role, 'channel': name, 'step': row['step'], 'decision_ns': decision,
                                    'acquisition_ns': sample['acquisition_ns'], 'arrival_ns': sample['arrival_ns'],
                                    'age_ns': decision-sample['acquisition_ns'], 'original_valid': True,
                                    'budget_valid': decision-sample['acquisition_ns'] <= budget['alignment_budget_ns']})
        if not current or any(not row['acquisition_ns'] <= row['arrival_ns'] <= row['decision_ns'] for row in current):
            raise ValueError('Operating audit has no causal observations')
        motion = motion_rows(frames, current, budget)
        decisions.extend(current)
        clocks = sorted({row['mission_ns'] for row in journal(arm/'clock')})
        camera_clocks = sorted({load_json(verify_reference(row['payload']['callback'], arm))['mission_ns']
                                for row in journal(arm/'delivery/queue') if row['operation']=='advance'})
        camera_packets = load_json(arm/'delivery/outcomes.json')['packets']
        role_deliveries = delivery_rows(role, 'camera_rgb', camera_packets, camera_clocks)
        proxy = load_json(arm/'sensor_proxy/result.json')
        for name in proxy['channels']['channels']:
            packets = [row for row in proxy['outcomes'] if row['channel']==name]
            role_deliveries.extend(delivery_rows(role, name, packets, clocks))
        deliveries.extend(role_deliveries)
        channels = {}
        for name in {row['channel'] for row in role_deliveries}:
            packets = [row for row in role_deliveries if row['channel']==name]
            counts = Counter(row['status'] for row in packets)
            channels[name] = {'census': dict(counts), 'drop_fraction_of_acquisitions': counts['dropped']/len(packets),
                              'pending_fraction_of_acquisitions': counts['pending']/len(packets),
                              **{key: distribution(torch.tensor([row[key] for row in packets if row[key] is not None], device='cuda', dtype=torch.float64))
                                 for key in ('modeled_delay_ns', 'actual_delay_ns', 'callback_rounding_ns')}}
        reports[role] = {'budget': budget, 'channels': channels, 'original_masks': dict(masks), 'motion': motion,
                         'valid_observation_rows': len(current), 'budget_exclusions': sum(not row['budget_valid'] for row in current),
                         'motion_exclusions': sum(not row['motion_allowance_pass'] for row in current),
                         'acquisition_period_ns': distribution(torch.diff(torch.tensor([row['receipt']['acquisition_ns'] for row in frames], device='cuda', dtype=torch.int64)))}
        print(f'Operating audit role={role} budget_ns={budget["alignment_budget_ns"]} observations={len(current)} exclusions={reports[role]["budget_exclusions"]} motion_pass={motion["sampled_motion_envelope_pass"]}', flush=True)
    passed = all(row['motion']['sampled_motion_envelope_pass'] and not row['budget_exclusions'] and not row['motion_exclusions'] for row in reports.values())
    summary = {'schema': 'g2_sensor_operating_audit_v1', 'roles': reports, 'retrospective_policy_passed': passed,
               'proxy_residuals_passed': proxy_audit['passed'], 'native_policy_executed': execution is not None,
               'native_execution': execution,
               'sensor_calibrated': False, 'continuous_motion_envelope_proven': False, 'full_flight_qualified': False,
               'separate_native_run': True, 'profile_sha256': digest(profile_path), 'identity_sha256': digest(output/'identity.json'),
               'scope': 'Retrospective conditional staleness audit; exact native poses are evaluator-only and no original model input or decision is rewritten'}
    write_csv(output/'decisions.csv', decisions)
    write_csv(output/'delivery.csv', deliveries)
    install(output/'summary.json', summary)
    install(output/'complete.json', {'files': {str(p.relative_to(output)): digest(p) for p in output.rglob('*') if p.is_file()}})
    return summary
