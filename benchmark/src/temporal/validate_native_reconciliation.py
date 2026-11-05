"""Reconcile retained native origins and point-mass formulas on complete real inputs."""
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

from audit_group1 import checked, retained_path
from dynamics_reference import DEFAULT_CONFIG
from frame_transforms import quaternion_rotation, quaternion_xyzw
from handoff import EventJournal, digest, install, load_json
from native_reconciliation import admit_packet, body_origin_state, gravity_terms, projected_area
from receiving_dynamics import hermite, shift_origin
from retained_quality import distribution, write_csv
from sensor_configuration import NativeSources
from validate_receiving_frames import sources, tensor

ROOT = Path(__file__).resolve().parents[2]


def native_rows(native, config):
    root = Path(config['publication_root'])
    with checked(root, config['publication_manifest']).open() as stream:
        manifest = {row['path']: row for row in csv.DictReader(stream)}
    sequence = load_json(checked(root, config['sequence']))
    if sequence['schema'] != 'observatory-scientific-sequence-v1' or sequence['status'] != 'completed' or not sequence['frames']:
        raise ValueError('Native reconciliation needs a complete nonempty retained sequence')
    target = native.document('encounter')['target']
    rows, seen = [], set()
    previous = None
    for frame in tqdm(sequence['frames'], desc='Verify native state metadata'):
        path = retained_path(root, frame['state'], manifest)
        metadata = load_json(path)
        capture_path = retained_path(root, frame['manifest'], manifest)
        if digest(capture_path) != frame['manifest_sha256']:
            raise ValueError('Capture manifest differs from the sequence')
        if metadata['sequence']['id'] != sequence['id'] or metadata['sequence']['index'] != frame['index'] or metadata['sequence']['requested_et'] != frame['et']:
            raise ValueError('Native metadata differs from its sequence identity')
        if frame['index'] in seen or previous is not None and frame['et'] <= previous:
            raise ValueError('Native acquisitions must be unique and increasing')
        seen.add(frame['index'])
        previous = frame['et']
        rows.append({'frame_index': frame['index'], 'tdb_et_s': frame['et'], 'state_sha256': digest(path),
                     'values': admit_packet(metadata, target, native.config['files']['solver']['sha256'])})
    return rows


def native_check(rows, output, rounding_ulps, rotation_limit):
    arrays = {key: torch.tensor([row['values'][key] for row in rows], device='cuda', dtype=torch.float64) for key in rows[0]['values']}
    body, com, relative, target, sun = (arrays[key] for key in ('body_state', 'com_state', 'relative_com_state', 'target_state', 'sun_state'))
    rotation, omega, offset, rate = (arrays[key] for key in ('body_to_inertial', 'angular_velocity_body_rad_s', 'center_of_mass_body_m', 'center_of_mass_rate_body_m_s'))
    p, v = body_origin_state(com[:, :3], com[:, 3:], rotation, omega, offset, rate)
    relative_p, relative_v = body_origin_state(relative[:, :3], relative[:, 3:], rotation, omega, offset, rate)
    sun_p, sun_v = shift_origin(com[:, :3], com[:, 3:], sun[:, :3], sun[:, 3:])
    target_p, target_v = shift_origin(target[:, :3], target[:, 3:], sun[:, :3], sun[:, 3:])
    norm = lambda value: torch.linalg.vector_norm(value, dim=-1)
    residuals = {'body_position_m': norm(p-body[:, :3]), 'body_velocity_m_s': norm(v-body[:, 3:]),
                 'relative_com_position_m': norm(com[:, :3]-target[:, :3]-relative[:, :3]),
                 'relative_com_velocity_m_s': norm(com[:, 3:]-target[:, 3:]-relative[:, 3:]),
                 'relative_body_position_m': norm(body[:, :3]-target[:, :3]-relative_p),
                 'relative_body_velocity_m_s': norm(body[:, 3:]-target[:, 3:]-relative_v),
                 'heliocentric_relative_position_m': norm(sun_p-target_p-relative[:, :3]),
                 'heliocentric_relative_velocity_m_s': norm(sun_v-target_v-relative[:, 3:]),
                 'quaternion_matrix': (quaternion_rotation(quaternion_xyzw(rotation))-rotation).abs().amax((-1, -2))}
    # Absolute ephemeris subtraction loses low bits; bound arithmetic roundoff separately from physical calibration.
    scales = torch.stack((body.abs(), com.abs(), target.abs(), sun.abs()), 0).amax(0)
    ulps = torch.nextafter(scales, torch.full_like(scales, float('inf'))) - scales
    bounds = {'position': rounding_ulps*norm(ulps[:, :3]), 'velocity': rounding_ulps*norm(ulps[:, 3:])}
    verdicts = {name: value <= (rotation_limit if name == 'quaternion_matrix' else bounds['velocity' if name.endswith('_m_s') else 'position']) for name, value in residuals.items()}
    area, mean_area = projected_area(rotation, com[:, :3]-sun[:, :3], arrays['body_bounds_m'])
    if not bool((torch.isfinite(arrays['mass_kg']) & (arrays['mass_kg'] > 0)).all()):
        raise ValueError('Recorded native masses must be positive')
    effects = {'omitted_com_position_m': norm(offset), 'omitted_angular_velocity_m_s': norm(torch.linalg.cross(omega, offset)),
               'omitted_com_rate_m_s': norm(rate), 'projected_area_m2': area, 'same_box_mean_area_m2': mean_area,
               'projected_over_same_box_mean_area': area/mean_area}
    all_values = {**residuals, **effects, 'position_roundoff_bound_m': bounds['position'], 'velocity_roundoff_bound_m_s': bounds['velocity']}
    numbers = {name: value.cpu().tolist() for name, value in all_values.items()}
    write_csv(output/'native_residuals.csv', [{**{k: row[k] for k in ('frame_index', 'tdb_et_s', 'state_sha256')}, **{name: values[i] for name,values in numbers.items()}} for i,row in enumerate(rows)])
    return {'frames': len(rows), 'passed': all(bool(value.all()) for value in verdicts.values()),
            'residuals': {name: distribution(value) for name,value in residuals.items()}, 'effects': {name: distribution(value) for name,value in effects.items()},
            'qualification': 'Archived truth-state consistency with floating-point bounds; area ratio holds box geometry, pressure, reflectivity and mass fixed, not a comparison of different Inspector revisions or native midpoint forces'}


def gravity_check(reference, paths, output, relative_tolerance):
    trajectories, windows = pq.read_table(paths['reference_trajectories.parquet']), pq.read_table(paths['window_states.parquet'])
    with paths['fixture_cases.csv'].open() as stream:
        cases = list(csv.DictReader(stream))
    lookup = {row['case_id']: i for i,row in enumerate(cases)}
    if len(lookup) != len(cases) or len(lookup) != reference['cases']:
        raise ValueError('Gravity case census differs from the full reference')
    ids = torch.tensor([lookup[value] for value in trajectories['case_id'].to_pylist()], device='cuda')
    case_windows = torch.tensor([int(row['window']) for row in cases], device='cuda')
    times = tensor(trajectories, ['t_s']).squeeze(-1)
    positions = tensor(trajectories, [f'rho_{axis}_m' for axis in 'xyz'])
    numbers = tensor(windows, ['window', 't_s', 'x_sun_m', 'y_sun_m', 'z_sun_m', 'vx_sun_m_s', 'vy_sun_m_s', 'vz_sun_m_s', 'gm_m3_s2'])
    names = windows['body'].to_pylist()
    body_names = reference['contract']['force_model']['gravity']
    error, scale = torch.zeros_like(times), torch.zeros_like(times)
    covered = torch.zeros_like(times, dtype=torch.bool)
    per_window = []
    inventory_path = next(Path(row['path']) for row in reference['verified_files'] if Path(row['path']).name == 'force_inventory.csv')
    with inventory_path.open() as stream:
        inventory = [row for row in csv.DictReader(stream) if row['term'].startswith('gravity_')]
    for window in tqdm(sorted({int(row['window']) for row in cases}), desc='Reconcile complete gravity windows'):
        mask = case_windows[ids] == window
        epochs, inverse = torch.unique(times[mask], sorted=True, return_inverse=True)
        streams, constants = {}, []
        for body in ['target', *body_names]:
            body_mask = torch.tensor([name == body for name in names], device='cuda')
            samples = numbers[(numbers[:, 0] == window) & body_mask]
            samples = samples[torch.argsort(samples[:, 1])]
            if not len(samples):
                raise ValueError(f'Gravity source absent: window={window} body={body}')
            streams[body] = (samples[:, 1].contiguous(), samples[:, 2:5], samples[:, 5:8])
            if body != 'target':
                if not bool((samples[:, 8] == samples[0, 8]).all()):
                    raise ValueError('Gravity constant changes inside a reference window')
                constants.append(samples[0, 8])
        target, _ = hermite(*streams['target'], epochs)
        d = torch.stack([hermite(*streams[body], epochs)[0]-target for body in body_names], 1)[inverse]
        gm = torch.stack(constants).expand(len(d), -1)
        native = gravity_terms(positions[mask], d, gm, 'native')
        expected = gravity_terms(positions[mask], d, gm, 'reference')
        error[mask] = torch.linalg.vector_norm((native-expected).sum(1), dim=-1)
        scale[mask] = torch.linalg.vector_norm(expected, dim=-1).sum(1)
        zero = epochs.new_zeros(1)
        origin = hermite(*streams['target'], zero)[0]
        d0 = torch.stack([hermite(*streams[body], zero)[0]-origin for body in body_names], 1)
        selected = [row for row in inventory if int(row['window']) == window]
        ranges = torch.tensor([float(row['range_m']) for row in selected], device='cuda', dtype=torch.float64)
        sun = d0[0, body_names.index('Sun')]
        rho = ranges[:, None] * sun/torch.linalg.vector_norm(sun)
        terms = gravity_terms(rho, d0.expand(len(rho), -1, -1), torch.stack(constants).expand(len(rho), -1), 'native')
        indices = torch.tensor([body_names.index(row['term'].removeprefix('gravity_')) for row in selected], device='cuda')
        predicted = torch.linalg.vector_norm(terms[torch.arange(len(rho), device='cuda'), indices], dim=-1)
        retained = torch.tensor([float(row['acceleration_m_s2']) for row in selected], device='cuda', dtype=torch.float64)
        relative = (predicted-retained).abs()/retained
        per_window.append({'window': window, 'samples': int(mask.sum()), 'inventory_terms': len(selected), 'max_inventory_relative_error': relative.max().item(),
                           'max_formula_error_m_s2': error[mask].max().item(), 'max_formula_relative_error': (error[mask]/scale[mask]).max().item()})
        covered |= mask
        print(f'Gravity window={window} samples={int(mask.sum())} inventory_terms={len(selected)} relative_error={per_window[-1]["max_inventory_relative_error"]}', flush=True)
    if not bool(covered.all()) or not bool(torch.isfinite(error/scale).all()) or len(per_window) != reference['windows'] or bool((torch.bincount(ids, minlength=len(cases)) == 0).any()):
        raise ValueError('Gravity validation must cover every reference sample with finite residuals')
    write_csv(output/'gravity_windows.csv', per_window)
    worst = torch.zeros(len(cases), device='cuda', dtype=torch.float64).scatter_reduce_(0, ids, error, reduce='amax').cpu().tolist()
    write_csv(output/'gravity_cases.csv', [{'case_id': row['case_id'], 'window': row['window'], 'maximum_error_m_s2': worst[i]} for i,row in enumerate(cases)])
    return {'samples': len(times), 'cases': len(cases), 'windows': per_window, 'maximum_error_m_s2': error.max().item(),
            'passed': all(row['max_inventory_relative_error'] <= relative_tolerance and row['max_formula_relative_error'] <= relative_tolerance for row in per_window),
            'qualification': 'Native point-mass expression versus sealed independent force inventory and reference expression; identical centers and constants imposed; no native harmonics, target residual, SRP, thruster or trajectory integration acceptance'}


def run(output, config_path=DEFAULT_CONFIG):
    started = time.monotonic()
    if not os.environ.get('SLURM_JOB_ID') or torch.cuda.device_count() != 1 or int(os.environ.get('SLURM_NTASKS', '1')) != 1:
        raise ValueError('Native reconciliation requires one task on one Slurm GPU')
    reference, paths, inputs, knobs = sources(config_path)
    native = NativeSources()
    config = load_json(ROOT/'configs/g2_h05_source.json')
    rounding_ulps = float(os.environ.get('G2_NATIVE_ROUNDOFF_ULPS', '8'))
    gravity_rtol = float(os.environ.get('G2_NATIVE_GRAVITY_RTOL', '1e-10'))
    rotation_limit = float(os.environ.get('G2_NATIVE_ROTATION_ATOL', str(native.knob_default('capture', 'OBS_CAPTURE_CALIBRATION_RTOL'))))
    quantile = float(os.environ.get('G2_QUALITY_QUANTILE', '0.95'))
    if any(not math.isfinite(value) or value <= 0 for value in (rounding_ulps, gravity_rtol, rotation_limit)):
        raise ValueError('Reconciliation arithmetic limits must be finite and positive')
    if not math.isfinite(quantile) or not 0 <= quantile <= 1:
        raise ValueError('Reconciliation quantile must be in the unit interval')
    revision = os.environ['G2_NATIVE_RECONCILIATION_REVISION']
    if len(revision) != 40 or any(c not in '0123456789abcdef' for c in revision):
        raise ValueError('Reconciliation requires the full source revision')
    props = torch.cuda.get_device_properties(torch.cuda.current_device())
    budget = int(subprocess.check_output(['/data/shared/bin/jwst-gpu-budget', '--mib'], text=True).strip())
    torch.cuda.set_per_process_memory_fraction(budget*2**20/props.total_memory)
    rows = native_rows(native, config)
    identity = {'schema': 'g2_native_reconciliation_v1', 'revision': revision, 'reference': reference['reference'], 'inputs': inputs, 'verified_reference_files': reference['verified_files'], 'native': native.identity,
                'sequence': config, 'states': [{k: row[k] for k in ('frame_index', 'tdb_et_s', 'state_sha256')} for row in rows],
                'rounding_ulps': rounding_ulps, 'gravity_rtol': gravity_rtol, 'rotation_atol': rotation_limit, 'quantile': quantile, 'torch': torch.__version__, 'cuda': torch.version.cuda,
                'implementation': {name: digest(Path(__file__).with_name(name)) for name in ('native_reconciliation.py', 'validate_native_reconciliation.py', 'receiving_dynamics.py', 'frame_transforms.py', 'validate_receiving_frames.py', 'dynamics_reference.py', 'audit_group1.py', 'sensor_configuration.py', 'retained_quality.py', 'handoff.py')}}
    output = Path(output)
    with EventJournal(output, identity):
        if (output/'completion.json').exists():
            completed = load_json(output/'completion.json')
            for name, checksum in completed['artifacts'].items():
                if digest(output/name) != checksum:
                    raise ValueError(f'Reconciliation cache changed: {name}')
            print(f'Cache hit path={output} age_s={time.time()-(output/"completion.json").stat().st_mtime} saved_s={completed["summary"]["elapsed_s"]}', flush=True)
            return completed['summary']
        print(f'Reconciliation start frames={len(rows)} device={props.name} uuid={props.uuid} budget_mib={budget} output={output}', flush=True)
        states = native_check(rows, output, rounding_ulps, rotation_limit)
        gravity = gravity_check(reference, paths, output, gravity_rtol)
        torch.cuda.synchronize()
        summary = {'schema': 'g2_native_reconciliation_v1', 'passed': states['passed'] and gravity['passed'], 'native_states': states, 'gravity': gravity,
                   'job': os.environ['SLURM_JOB_ID'], 'device': props.name, 'uuid': str(props.uuid), 'peak_reserved_bytes': torch.cuda.max_memory_reserved(),
                   'elapsed_s': time.monotonic()-started, 'native_executed': False, 'native_target_origin_validated': False, 'receiver_force_model_validated': False,
                   'sensor_calibrated': False, 'pilot_accepted': False, 'effective_gpu_processes': 1, 'native_batch': len(rows),
                   'unresolved': ['canonical target scene origin', 'native force evaluation epochs', 'SRP and finite thrust differences', 'native gravity centers and harmonics', 'target acceleration window identity', 'native convergence and safety', 'sensor timing and calibration']}
        install(output/'summary.json', summary)
        install(output/'completion.json', {'summary': summary, 'artifacts': {name: digest(output/name) for name in ('identity.json', 'native_residuals.csv', 'gravity_cases.csv', 'gravity_windows.csv', 'summary.json')}})
        print(f'Reconciliation complete passed={summary["passed"]} elapsed_s={summary["elapsed_s"]} peak_reserved_bytes={summary["peak_reserved_bytes"]}', flush=True)
        return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--config', type=Path, default=DEFAULT_CONFIG)
    args = parser.parse_args()
    return 0 if run(args.output, args.config)['passed'] else 1


if __name__ == '__main__':
    raise SystemExit(main())
