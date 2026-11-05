"""Recompute native safety with operand-propagated standoff roundoff."""
import os
from pathlib import Path

from group3_frame_timing import journal
from handoff import digest, install, load_json, verify_reference
from retained_quality import distribution, write_csv


def run(root, output, *, role=None):
    """Separate sampled state consistency, full horizons and unexercised abort behavior."""
    import torch
    root, output = Path(root).resolve(), Path(output).resolve()
    if not os.environ.get('SLURM_JOB_ID') or torch.cuda.device_count() != 1:
        raise ValueError('Native trajectory reductions require one scheduled CUDA device')
    independent_arm = role is not None
    source_path = root/'result.json'
    if role is None:
        native = load_json(source_path)
    else:
        admission = load_json(root/'admission.json')
        if role not in admission['protocol']['arms']:
            raise ValueError('Safety role is absent from the admitted protocol')
        source_path = root/role/'native/manifest.json'
        native = {'arms':{role:load_json(source_path)}, 'probe_steps':load_json(root/'started.json')['probe_steps']}
    ulps = float(os.environ.get('G2_NATIVE_SAFETY_ROUNDOFF_ULPS', '16'))
    if not torch.isfinite(torch.tensor(ulps)) or ulps <= 0:
        raise ValueError('Native safety roundoff allowance must be finite and positive')
    output.mkdir(parents=True, exist_ok=True)
    records, reports = [], {}
    for role, source in native['arms'].items():
        arm = root/role
        outcomes = [row['payload'] for row in journal(arm/'actions') if row['kind']=='outcome']
        rows = [row['restricted_next_telemetry'] for row in outcomes]
        status = load_json(arm/'native/status.json')
        if not rows or len(rows) != status['saved_rows'] or [row['step'] for row in rows] != list(range(1, len(rows)+1)):
            raise ValueError('Native safety audit omitted or reordered recorded steps')
        for outcome in outcomes:
            verify_reference(outcome['intent'], arm)
            verify_reference(outcome['command'], arm)
            verify_reference(outcome['epoch']['evidence'], arm)
        if any(row['backend'] != 'isaac_physx' for row in rows):
            raise ValueError('Trajectory safety requires the actual native backend')
        mission = source['mission']
        scalar = lambda name: torch.tensor([row[name] for row in rows], device='cuda', dtype=torch.float64)
        vector = lambda prefix, suffix: torch.stack([scalar(f'{prefix}_{axis}_{suffix}') for axis in 'xyz'], -1)
        position = vector('position', 'm')
        speed = torch.linalg.vector_norm(vector('linear_velocity', 'mps'), dim=-1)
        angular = torch.linalg.vector_norm(vector('angular_velocity', 'radps'), dim=-1)
        radius = torch.linalg.vector_norm(position, dim=-1)
        axis = position.new_tensor(mission['approach_axis_xyz'])
        axis /= torch.linalg.vector_norm(axis)
        angle = torch.rad2deg(torch.acos(((position @ axis)/radius).clamp(-1, 1)))
        derived = {'range_m': radius, 'speed_mps': speed, 'angular_speed_radps': angular,
                   'standoff_error_m': (radius-mission['standoff_m']).abs(), 'corridor_angle_deg': angle}
        residuals, consistent = {}, True
        for name, values in derived.items():
            reported = scalar(name)
            residual = (values-reported).abs()
            tolerance = torch.finfo(torch.float32).eps*ulps*torch.maximum(values.abs(), torch.ones_like(values))
            if name == 'standoff_error_m':
                from standoff_roundoff import bound
                tolerance = bound(radius, scalar('range_m'), mission['standoff_m'])
            if name == 'corridor_angle_deg':
                comparison = (torch.cos(torch.deg2rad(values))-torch.cos(torch.deg2rad(reported))).abs()
                tolerance = torch.full_like(values, torch.finfo(torch.float32).eps*ulps)
            else:
                comparison = residual
            consistent = consistent and bool(torch.isfinite(values).all() and torch.isfinite(reported).all() and (comparison <= tolerance).all())
            residuals[name] = distribution(residual)
        approach = torch.tensor([row['phase']=='approach' for row in rows], device='cuda')
        expected = {'keepout_violation': radius < mission['keepout_m'], 'outside_range': radius > mission['max_range_m'],
                    'velocity_violation': speed > mission['velocity_limit_mps'],
                    'angular_velocity_violation': angular > mission['angular_velocity_limit_radps'],
                    'corridor_violation': approach & (angle > mission['corridor_half_angle_deg'])}
        mismatches, violations = {}, {}
        for name, flags in expected.items():
            actual = torch.tensor([row[name] for row in rows], device='cuda', dtype=torch.bool)
            mismatches[name] = int((actual != flags).sum())
            violations[name] = int(flags.sum())
        quaternion = torch.stack([scalar(f'quaternion_{axis}') for axis in 'xyzw'], -1)
        unit_residual = (torch.linalg.vector_norm(quaternion, dim=-1)-1).abs()
        consistent = consistent and bool((unit_residual <= torch.finfo(torch.float32).eps*ulps).all()) and not any(mismatches.values())
        inspected = torch.tensor([row['phase']=='inspect' for row in rows], device='cuda')
        standoff = derived['standoff_error_m']
        full = native['probe_steps'] is None and len(rows) == mission['episode_length_steps']
        reports[role] = {'steps': len(rows), 'declared_horizon': mission['episode_length_steps'],
                        'full_horizon_recorded': full, 'native_state': status['state'],
                        'state_consistency_passed': consistent, 'metric_residuals': residuals,
                        'quaternion_norm_residual': distribution(unit_residual), 'flag_mismatches': mismatches,
                        'sampled_violation_counts': violations, 'sampled_safety_passed': not any(violations.values()),
                        'inspection_steps': int(inspected.sum()), 'inspection_standoff_error_m': distribution(standoff[inspected]) if bool(inspected.any()) else None,
                        'inspection_standoff_exceedances': int((inspected & (standoff > mission['standoff_tolerance_m'])).sum()),
                        'abort_requested_steps': sum(row['abort_requested'] for row in rows),
                        'abort_completed_events': sum(row['abort_completed_event'] for row in rows),
                        'abort_failed_events': sum(row['abort_failed_event'] for row in rows),
                        'maximum_coverage': float(scalar('unique_coverage_fraction').max()),
                        'termination_reason': rows[-1]['termination_reason'], 'force_model_equivalence_proven': False}
        values = {name: tensor.tolist() for name, tensor in derived.items()}
        for index, (row, outcome) in enumerate(zip(rows, outcomes, strict=True)):
            records.append({'role': role, 'step': row['step'], 'mission_ns': outcome['epoch']['mission_ns'], 'phase': row['phase'],
                            **{name: series[index] for name, series in values.items()},
                            **{name: row[name] for name in expected}, 'abort_requested': row['abort_requested'],
                            'coverage': row['unique_coverage_fraction']})
        print(f'Native safety role={role} steps={len(rows)} full_horizon={full} consistent={consistent} violations={violations}', flush=True)
    write_csv(output/'trajectory.csv', records)
    report = {'schema': 'g2_native_safety_audit_v2', 'native_result_sha256': None if independent_arm else digest(source_path),
              'implementation_sha256': digest(__file__), 'roundoff_sha256': digest(Path(__file__).with_name('standoff_roundoff.py')), 'original_audit_sha256': digest(Path(__file__).with_name('native_safety_audit.py')), 'roundoff_ulps': ulps, 'roles': reports,
              'all_state_checks_passed': all(row['state_consistency_passed'] for row in reports.values()),
              'all_full_horizons_recorded': all(row['full_horizon_recorded'] for row in reports.values()),
              'continuous_safety_proven': False, 'full_dynamics_validated': False,
              'qualification': 'Independent checks of recorded native states and flags; abort, convergence and force-model equivalence require their own experiments'}
    if independent_arm:
        report.update(schema='g2_independent_arm_safety_v1', arm_source={'path':str(source_path),'sha256':digest(source_path)}, paired_acceptance=False)
    install(output/'summary.json', report)
    return report
