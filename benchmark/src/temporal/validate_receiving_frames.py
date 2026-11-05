"""Validate Benchmark frame conversions on every sealed Group 1 reference trajectory sample."""
import argparse
import csv
import math
import os
from pathlib import Path
import subprocess
import time

import pyarrow.parquet as pq
import torch
from tqdm import tqdm
import yaml

from dynamics_reference import DEFAULT_CONFIG, audit_reference, checked
from frame_transforms import quaternion_rotation, quaternion_xyzw
from handoff import EventJournal, digest, install, load_json
from receiving_dynamics import frame_rate, from_frame, hermite, rotating_axes, shift_origin, target_axes, to_frame
from retained_quality import write_csv


def sources(config_path):
    """Resolve every fixture and frozen parameter from the sealed manifest."""
    reference = audit_reference(config_path)
    config = load_json(config_path)
    with checked(config['record_manifest']).open() as stream:
        members = {row['path']: row for row in csv.DictReader(stream) if row['type'] == 'file'}
    root = Path(config['record_root'])
    interface = Path(config['contract']['path']).parent
    paths = {name: interface / name for name in ('reference_trajectories.parquet', 'window_states.parquet', 'fixture_cases.csv', 'canonical_test_state.json')}
    paths['resolved_config.yaml'] = Path(config['summary']['path']).with_name('resolved_config.yaml')
    identity = {}
    for name, path in paths.items():
        row = members[path.relative_to(root).as_posix()]
        checked({'path': str(path), 'sha256': row['sha256']})
        if path.stat().st_size != int(row['bytes']):
            raise ValueError(f'Sealed input byte count differs: {name}')
        identity[name] = {'path': str(path), 'sha256': row['sha256']}
    settings = yaml.safe_load(paths['resolved_config.yaml'].read_text())
    if settings['config_hash'] != reference['contract']['config_hash']:
        raise ValueError('Reference trajectory and frozen frame parameters differ')
    return reference, paths, identity, settings['knobs']


def tensor(table, names):
    return torch.stack([torch.as_tensor(table[name].combine_chunks().to_numpy(zero_copy_only=False), device='cuda', dtype=torch.float64) for name in names], dim=-1)


def run(output, config_path=DEFAULT_CONFIG):
    started = time.monotonic()
    if not os.environ.get('SLURM_JOB_ID') or torch.cuda.device_count() != 1 or int(os.environ.get('SLURM_NTASKS', '1')) != 1:
        raise ValueError('Receiving validation needs exactly one task on one Slurm-granted CUDA device')
    reference, paths, inputs, knobs = sources(config_path)
    position_limit = float(os.environ.get('G2_RECEIVING_POSITION_ATOL_M', str(knobs['TRANSFORM_POSITION_TOL_M']['value'])))
    velocity_limit = float(os.environ.get('G2_RECEIVING_VELOCITY_ATOL_M_S', str(knobs['TRANSFORM_VELOCITY_TOL_M_S']['value'])))
    rotation_limit = float(os.environ.get('G2_RECEIVING_ROTATION_ATOL_RAD', str(knobs['ROTATION_TOL_RAD']['value'])))
    if any(not math.isfinite(value) or value <= 0 for value in (position_limit, velocity_limit, rotation_limit)):
        raise ValueError('Receiving error budgets must be finite and positive')
    step = float(knobs['FRAME_RATE_STEP_S']['value'])
    if not math.isfinite(step) or step <= 0:
        raise ValueError('Reference frame-rate interval must be finite and positive')
    revision = os.environ['G2_RECEIVING_REVISION']
    if len(revision) != 40 or any(value not in '0123456789abcdef' for value in revision):
        raise ValueError('Receiving proof requires the full checkout revision')
    identity = {'schema': 'g2_receiving_frame_validation_v1', 'inputs': inputs, 'reference': reference['reference'],
                'revision': revision, 'position_limit_m': position_limit, 'velocity_limit_m_s': velocity_limit,
                'rotation_limit_rad': rotation_limit, 'frame_rate_step_s': step, 'torch': torch.__version__, 'cuda': torch.version.cuda,
                'implementation': {name: digest(Path(__file__).with_name(name)) for name in
                                   ('validate_receiving_frames.py', 'receiving_dynamics.py', 'frame_transforms.py', 'dynamics_reference.py')}}
    output = Path(output)
    with EventJournal(output, identity):
        if (output / 'completion.json').exists():
            completion = load_json(output / 'completion.json')
            for name, checksum in completion['artifacts'].items():
                if digest(output / name) != checksum:
                    raise ValueError(f'Receiving validation cache changed: {name}')
            print(f'Cache hit path={output} age_s={time.time() - (output / "completion.json").stat().st_mtime} saved_s={completion["summary"]["elapsed_s"]}', flush=True)
            return completion['summary']
        props = torch.cuda.get_device_properties(torch.cuda.current_device())
        budget = int(subprocess.check_output(['/data/shared/bin/jwst-gpu-budget', '--mib'], text=True).strip())
        print(f'Receiving validation start device={props.name} uuid={props.uuid} vram_bytes={props.total_memory} budget_mib={budget} inputs={inputs}', flush=True)
        trajectories, windows = pq.read_table(paths['reference_trajectories.parquet']), pq.read_table(paths['window_states.parquet'])
        with paths['fixture_cases.csv'].open() as stream:
            cases = list(csv.DictReader(stream))
        lookup = {row['case_id']: index for index, row in enumerate(cases)}
        if len(lookup) != len(cases) or len(cases) != reference['cases']:
            raise ValueError('Reference case census differs from the declared full collection')
        ids = torch.tensor([lookup[value] for value in trajectories['case_id'].to_pylist()], device='cuda', dtype=torch.int64)
        times = tensor(trajectories, ['t_s']).squeeze(-1)
        state = tensor(trajectories, [f'rho_{axis}_m' for axis in 'xyz'] + [f'v_{axis}_m_s' for axis in 'xyz'])
        expected = {frame: tensor(trajectories, [f'rho_{frame}_{axis}_m' for axis in 'xyz'] + [f'v_{frame}_{axis}_m_s' for axis in 'xyz']) for frame in ('rot', 'body')}
        knobs_rad = {name: torch.tensor(float(knobs[name]['value']), device='cuda', dtype=torch.float64).deg2rad() for name in ('TARGET_RA_DEG', 'TARGET_DEC_DEG', 'OBLIQUITY_J2000_DEG', 'ROLL_DEG')}
        ra, dec, oblique, roll = (knobs_rad[name] for name in ('TARGET_RA_DEG', 'TARGET_DEC_DEG', 'OBLIQUITY_J2000_DEG', 'ROLL_DEG'))
        equatorial = torch.stack((torch.cos(dec)*torch.cos(ra), torch.cos(dec)*torch.sin(ra), torch.sin(dec)))
        boresight = torch.stack((equatorial[0], torch.cos(oblique)*equatorial[1] + torch.sin(oblique)*equatorial[2], -torch.sin(oblique)*equatorial[1] + torch.cos(oblique)*equatorial[2]))
        window_ids = sorted({int(row['window']) for row in cases})
        if len(window_ids) != reference['windows']:
            raise ValueError('Reference window census differs from the declared full collection')
        window_numeric = tensor(windows, ['window', 't_s', 'x_sun_m', 'y_sun_m', 'z_sun_m', 'vx_sun_m_s', 'vy_sun_m_s', 'vz_sun_m_s'])
        bodies = windows['body'].to_pylist()
        window_crafts = windows['craft'].to_pylist()
        window_numbers = windows['window'].to_pylist()
        body_codes = {name: index for index, name in enumerate(sorted(set(bodies)))}
        body_ids = torch.tensor([body_codes[value] for value in bodies], device='cuda')
        case_windows = torch.tensor([int(row['window']) for row in cases], device='cuda')
        residuals = {name: torch.empty_like(times) for name in ('rot_position_m', 'rot_velocity_m_s', 'body_position_m', 'body_velocity_m_s', 'roundtrip_position_m', 'roundtrip_velocity_m_s', 'quaternion_angle_rad', 'without_rate_velocity_m_s')}
        covered = torch.zeros_like(times, dtype=torch.bool)
        for window in tqdm(window_ids, desc='Validate complete reference windows'):
            case_rows = [row for row in cases if int(row['window']) == window]
            craft_names = {row['craft'] for row in case_rows}
            if len(craft_names) != 1:
                raise ValueError('One reference window must identify one target')
            craft = craft_names.pop()
            if {name for name, number in zip(window_crafts, window_numbers, strict=True) if number == window} != {craft}:
                raise ValueError('Ephemeris and trajectory windows identify different targets')
            mask = case_windows[ids] == window
            epochs, inverse = torch.unique(times[mask], sorted=True, return_inverse=True)
            streams = {}
            for body in ('Sun', 'Earth', 'target'):
                rows = window_numeric[(window_numeric[:, 0] == window) & (body_ids == body_codes[body])]
                rows = rows[torch.argsort(rows[:, 1])]
                streams[body] = (rows[:, 1].contiguous(), rows[:, 2:5], rows[:, 5:8])

            def axes(epoch):
                sun, sun_velocity = hermite(*streams['Sun'], epoch)
                earth, earth_velocity = hermite(*streams['Earth'], epoch)
                target, _ = hermite(*streams['target'], epoch)
                relative, speed = shift_origin(earth, earth_velocity, sun, sun_velocity)
                return {'rot': rotating_axes(relative, speed), 'body': target_axes(sun-target, boresight, roll)}

            before, current, after = axes(epochs-step), axes(epochs), axes(epochs+step)
            position, velocity = state[mask, :3], state[mask, 3:]
            roundtrip_p, roundtrip_v, quat_error, omitted = [], [], [], []
            for frame in ('rot', 'body'):
                rotation = current[frame][inverse]
                rate = frame_rate(before[frame], current[frame], after[frame], step)[inverse]
                p, v = to_frame(position, velocity, rotation, rate)
                residuals[f'{frame}_position_m'][mask] = torch.linalg.vector_norm(p - expected[frame][mask, :3], dim=-1)
                residuals[f'{frame}_velocity_m_s'][mask] = torch.linalg.vector_norm(v - expected[frame][mask, 3:], dim=-1)
                p_back, v_back = from_frame(p, v, rotation, rate)
                roundtrip_p.append(torch.linalg.vector_norm(p_back-position, dim=-1))
                roundtrip_v.append(torch.linalg.vector_norm(v_back-velocity, dim=-1))
                quat_error.append(2 * torch.asin((torch.linalg.matrix_norm(quaternion_rotation(quaternion_xyzw(rotation))-rotation) / math.sqrt(8)).clamp(max=1)))
                omitted.append(torch.linalg.vector_norm((rotation.transpose(-1,-2) @ velocity.unsqueeze(-1)).squeeze(-1)-expected[frame][mask, 3:], dim=-1))
            for name, values in (('roundtrip_position_m', roundtrip_p), ('roundtrip_velocity_m_s', roundtrip_v), ('quaternion_angle_rad', quat_error), ('without_rate_velocity_m_s', omitted)):
                residuals[name][mask] = torch.stack(values).amax(0)
            covered |= mask
            print(f'Receiving window={window} target={craft} samples={int(mask.sum())} unique_epochs={len(epochs)} elapsed_s={time.monotonic()-started}', flush=True)
        if not bool(covered.all()) or any(not bool(torch.isfinite(value).all()) for value in residuals.values()):
            raise ValueError('Receiving validation must cover every source sample with finite residuals')
        counts = torch.bincount(ids, minlength=len(cases))
        worst = {name: torch.zeros(len(cases), device='cuda', dtype=torch.float64).scatter_reduce_(0, ids, values, reduce='amax').cpu().tolist() for name, values in residuals.items()}
        if bool((counts == 0).any()):
            raise ValueError('A declared reference case has no trajectory samples')
        counts = counts.cpu().tolist()
        rows = [{'case_id': row['case_id'], 'window': row['window'], 'craft': row['craft'], 'samples': counts[index], **{name: values[index] for name, values in worst.items()}} for index, row in enumerate(cases)]
        write_csv(output / 'case_residuals.csv', rows)
        position_names = [name for name in residuals if name.endswith('_position_m')]
        velocity_names = [name for name in residuals if name.endswith('_velocity_m_s') and name != 'without_rate_velocity_m_s']
        passed = all(bool((residuals[name] <= position_limit).all()) for name in position_names) and all(bool((residuals[name] <= velocity_limit).all()) for name in velocity_names)
        passed = passed and bool((residuals['quaternion_angle_rad'] <= rotation_limit).all())
        torch.cuda.synchronize()
        if budget <= 0 or torch.cuda.max_memory_reserved() > budget*2**20:
            raise ValueError('Measured receiving memory exceeds the allocated GPU budget')
        summary = {'schema': 'g2_receiving_frame_validation_v1', 'passed': passed, 'samples': len(times), 'cases': len(cases), 'windows': len(window_ids),
                   'maxima': {name: value.max().item() for name,value in residuals.items()}, 'position_limit_m': position_limit, 'velocity_limit_m_s': velocity_limit,
                   'rotation_limit_rad': rotation_limit, 'job': os.environ['SLURM_JOB_ID'], 'device': props.name, 'uuid': str(props.uuid), 'budget_mib': budget,
                   'peak_reserved_bytes': torch.cuda.max_memory_reserved(), 'elapsed_s': time.monotonic()-started,
                   'effective_gpu_processes': 1, 'trajectory_samples_per_batch': len(times), 'native_executed': False,
                   'receiver_force_model_validated': False, 'native_target_origin_validated': False, 'sensor_calibrated': False, 'pilot_accepted': False,
                   'qualification': 'Complete sealed reference trajectory frame conversion; no force propagation, native scene pose, sensor calibration or flight claim'}
        install(output / 'summary.json', summary)
        install(output / 'completion.json', {'summary': summary, 'artifacts': {name: digest(output/name) for name in ('identity.json', 'case_residuals.csv', 'summary.json')}})
        print(f'Receiving validation finished passed={passed} samples={len(times)} elapsed_s={summary["elapsed_s"]} output={output}', flush=True)
        return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, default=DEFAULT_CONFIG)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    return 0 if run(args.output, args.config)['passed'] else 1


if __name__ == '__main__':
    raise SystemExit(main())
