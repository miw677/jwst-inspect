"""Measure frame consistency and available timing over every retained survey capture."""
import argparse
import csv
from decimal import Decimal
import io
import json
import math
import os
from pathlib import Path
import subprocess
import time

import torch
from tqdm import tqdm

from audit_group1 import checked
from dynamics_compatibility import audit_compatibility
from frame_transforms import camera_in_target, quaternion_xyzw, quaternion_rotation
from handoff import digest, install, load_json
from receiving import ReceivingMap
from sensor_configuration import NativeSources


def distribution(values):
    if not len(values):
        return None
    quantile = float(os.environ.get('G2_QUALITY_QUANTILE', '0.95'))
    if not 0 <= quantile <= 1:
        raise ValueError('G2_QUALITY_QUANTILE must be in the unit interval')
    return {'count': len(values), 'minimum': values.min().item(), 'median': values.median().item(),
            'quantile': quantile, 'quantile_value': torch.quantile(values.to(torch.float64), quantile).item(), 'maximum': values.max().item()}


def temporal_quality(frames):
    elapsed = torch.tensor([row['elapsed_ns'] for row in frames], device='cuda', dtype=torch.int64)
    arrivals = [row['arrival_ns'] - row['elapsed_ns'] for row in frames if row['arrival_ns'] is not None]
    readiness = [row['ready_ns'] - row['arrival_ns'] for row in frames if row['arrival_ns'] is not None and row['ready_ns'] is not None]
    return {'schema': 'g2_retained_temporal_quality_v1', 'frames': len(frames),
            'acquisition_interval_ns': distribution(torch.diff(elapsed)),
            'nonincreasing_acquisition_intervals': int((torch.diff(elapsed) <= 0).sum().item()),
            'delivery_delay_ns': distribution(torch.tensor(arrivals, device='cuda', dtype=torch.int64)),
            'readiness_delay_ns': distribution(torch.tensor(readiness, device='cuda', dtype=torch.int64)),
            'missing_arrivals': sum(row['arrival_ns'] is None for row in frames),
            'missing_readiness': sum(row['ready_ns'] is None for row in frames),
            'alignment_error_ns': None, 'alignment_budget_pass': None, 'measured_telemetry': None,
            'split_leakage_pass': None, 'sensor_calibrated': False,
            'unavailable_reason': 'Retained captures lack delivery events, measured channels, alignment budget and enrolled split lineage; missing evidence is not a passing gate'}


def write_csv(path, rows):
    stream = io.StringIO()
    writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
    writer.writeheader()
    writer.writerows(rows)
    temporary = path.with_suffix('.tmp')
    temporary.write_text(stream.getvalue())
    temporary.replace(path)


def run(audit_path, output):
    started = time.perf_counter()
    if not os.environ.get('SLURM_JOB_ID') or not torch.cuda.is_available() or torch.cuda.device_count() != 1:
        raise ValueError('Retained frame calculations require one Slurm-granted CUDA device')
    props = torch.cuda.get_device_properties(torch.cuda.current_device())
    budget = int(subprocess.check_output([os.environ.get('G2_GPU_BUDGET_HELPER', '/data/shared/bin/jwst-gpu-budget'), '--mib'], text=True).strip())
    native, receiving = NativeSources(), ReceivingMap()
    rotation_limit = float(os.environ.get('G2_FRAME_ROTATION_ATOL', str(native.knob_default('capture', 'OBS_CAPTURE_CALIBRATION_RTOL'))))
    position_limit = float(os.environ.get('G2_FRAME_POSITION_ATOL_M', str(native.knob_default('capture', 'OBS_CAPTURE_MOUNT_POSITION_TOL_M'))))
    if any(not math.isfinite(value) or value <= 0 for value in (rotation_limit, position_limit)):
        raise ValueError('Frame tolerances must be finite and positive')
    audit = load_json(audit_path)
    if audit['source'] != load_json(Path(__file__).resolve().parents[2] / 'configs/g2_h05_source.json'):
        raise ValueError('Retained audit does not describe the current selected source')
    root = Path(audit['source']['publication_root'])
    with checked(root, audit['source']['publication_manifest']).open() as stream:
        members = {row['path']: row for row in csv.DictReader(stream)}
    sequence = load_json(checked(root, audit['source']['sequence']))
    if [row['frame_index'] for row in audit['frames']] != [row['index'] for row in sequence['frames']]:
        raise ValueError('Frame audit must cover the entire sequence in source order')
    revision = os.environ['G2_QUALITY_REVISION']
    if len(revision) != 40 or any(character not in '0123456789abcdef' for character in revision):
        raise ValueError('Supply the full source revision recorded by the submitting checkout')
    output.mkdir(parents=True, exist_ok=True)
    identity = {'audit': {'path': str(audit_path.resolve()), 'sha256': digest(audit_path)}, 'sources': native.identity,
                'receiving': receiving.identity, 'rotation_atol': rotation_limit, 'position_atol_m': position_limit,
                'quantile': float(os.environ.get('G2_QUALITY_QUANTILE', '0.95')), 'torch': torch.__version__,
                'git_commit': os.environ['G2_QUALITY_REVISION'],
                'code': {name: digest(Path(__file__).with_name(name)) for name in ('retained_quality.py', 'frame_transforms.py', 'dynamics_compatibility.py')}}
    install(output / 'identity.json', identity)
    print(f'Frame audit start frames={len(audit["frames"])} device={props.name} uuid={props.uuid} vram_bytes={props.total_memory} budget_mib={budget}', flush=True)
    arrays = {name: [] for name in ('camera', 'eye', 'target', 'origin', 'body', 'body_origin', 'mount', 'offset')}
    validity, identities, status_counts = [], [], {}
    target_name = native.document('encounter')['target']
    for row, frame in tqdm(list(zip(audit['frames'], sequence['frames'])), desc='Verify source metadata'):
        if row['arrival_ns'] is not None or row['ready_ns'] is not None or row['elapsed_ns'] != int((Decimal(str(frame['et'])) - Decimal(str(sequence['initial_et']))) * 10**9):
            raise ValueError('Retained timing differs from native sequence or invents delivery events')
        relative = Path(row['state_path']).relative_to(root).as_posix()
        if relative != (Path('evidence') / Path(frame['state']).relative_to(root)).as_posix() or members[relative]['sha256'] != row['state_sha256']:
            raise ValueError('Capture metadata identity differs from the sequence and publication')
        metadata = load_json(checked(root, {'path': relative, 'sha256': row['state_sha256']}))
        camera, packet, world = metadata['camera'], metadata['truth']['inspector_packet'], metadata['truth']['world_packet']
        receiving.capture(metadata, camera_path=camera['path'], session=metadata['identity']['session'])
        if packet['et'] != world['epoch']['tdb_et_s'] or packet['et'] != frame['et'] or world['frame']['axes'] != packet['frame'] or packet['origin'] != 'SSB' or world['frame']['origin'] != 'solar_system_barycenter':
            raise ValueError('Truth pose origins, axes or epochs differ')
        target = world['bodies'][target_name]
        if not target['active'] or world['units']['position'] != 'm':
            raise ValueError('Target pose is inactive or has unknown units')
        for name, value in {'camera': camera['camera_to_eclipj2000'], 'eye': camera['eye_eclipj2000_m'],
                            'target': target['body_to_inertial'], 'origin': target['position_m'],
                            'body': packet['body_to_inertial'], 'body_origin': packet['body_state'][:3],
                            'mount': camera['mount']['camera_to_body_rotation'], 'offset': camera['mount']['position_body_m']}.items():
            arrays[name].append(value)
        validity.append(packet['safety']['camera_valid'] and packet['safety']['camera_sun_safe'])
        identities.append({'frame_index': row['frame_index'], 'state_sha256': row['state_sha256'], 'acquisition_tdb_et_s': frame['et']})
        status = f'{packet["status"]}/{packet["phase"]}'
        status_counts[status] = status_counts.get(status, 0) + 1
    if (output / 'summary.json').exists():
        summary = load_json(output / 'summary.json')
        for name, checksum in summary['artifacts'].items():
            if digest(output / name) != checksum:
                raise ValueError(f'Completed diagnostic changed: {name}')
        print(f'Cache hit path={output} age_s={time.time() - (output / "summary.json").stat().st_mtime} saved_s={summary["elapsed_s"]}', flush=True)
        return summary
    values = {name: torch.tensor(value, device='cuda', dtype=torch.float64) for name, value in arrays.items()}
    rotation, position = camera_in_target(values['camera'], values['eye'], values['target'], values['origin'])
    quaternion = quaternion_xyzw(rotation)
    eye = torch.eye(3, device='cuda', dtype=torch.float64)
    residuals = {'mount_rotation': (values['body'] @ values['mount'] - values['camera']).abs().amax((-1, -2)),
                 'mount_position_m': torch.linalg.vector_norm(values['body_origin'] + (values['body'] @ values['offset'].unsqueeze(-1)).squeeze(-1) - values['eye'], dim=-1),
                 'rotation_orthogonality': (rotation @ rotation.transpose(-1, -2) - eye).abs().amax((-1, -2)),
                 'rotation_determinant': (torch.linalg.det(rotation) - 1).abs(),
                 'quaternion_roundtrip': (quaternion_rotation(quaternion) - rotation).abs().amax((-1, -2)),
                 'position_roundtrip_m': torch.linalg.vector_norm((values['target'] @ position.unsqueeze(-1)).squeeze(-1) - (values['eye'] - values['origin']), dim=-1)}
    measurements = {name: value.cpu().tolist() for name, value in residuals.items()}
    poses = list(zip(position.cpu().tolist(), quaternion.cpu().tolist()))
    rows = [{**identity_row, **{name: value[index] for name, value in measurements.items()},
             'camera_valid': validity[index], 'position_native_target_m': json.dumps(poses[index][0]),
             'quaternion_optical_from_native_target_xyzw': json.dumps(poses[index][1])} for index, identity_row in enumerate(identities)]
    write_csv(output / 'frame_residuals.csv', rows)
    quality = temporal_quality(audit['frames'])
    quality['invalid_camera_frames'] = sum(not value for value in validity)
    quality['native_status_counts'] = status_counts
    install(output / 'temporal_quality.json', quality)
    install(output / 'compatibility.json', audit_compatibility())
    torch.cuda.synchronize()
    if budget <= 0 or torch.cuda.max_memory_reserved() > budget * 2**20:
        raise ValueError('Measured PyTorch memory exceeds the granted GPU budget')
    summary = {'schema': 'g2_retained_frame_quality_v1', 'frames': len(rows), 'residuals': {name: distribution(value) for name, value in residuals.items()},
               'recorded_frame_consistency_pass': all(bool((value <= (position_limit if name.endswith('_m') else rotation_limit)).all()) for name, value in residuals.items()),
               'canonical_target_frame_validated': False, 'receiver_dynamics_validated': False, 'model_pose_available': False,
               'qualification': 'Restricted native target-body truth and algebraic consistency only; no canonical scene-origin calibration, sensor residual measurement or new flight',
               'device': {'name': props.name, 'uuid': str(props.uuid), 'vram_bytes': props.total_memory, 'budget_mib': budget,
                          'peak_allocated_bytes': torch.cuda.max_memory_allocated(), 'peak_reserved_bytes': torch.cuda.max_memory_reserved()},
               'job': os.environ['SLURM_JOB_ID'], 'effective_device_batches': 1, 'batch_frames': len(rows),
               'elapsed_s': time.perf_counter() - started,
               'artifacts': {name: digest(output / name) for name in ('identity.json', 'frame_residuals.csv', 'temporal_quality.json', 'compatibility.json')}}
    install(output / 'summary.json', summary)
    print(f'Frame audit complete frames={len(rows)} consistency={summary["recorded_frame_consistency_pass"]} elapsed_s={summary["elapsed_s"]} output={output}', flush=True)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--audit', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    return 0 if run(args.audit, args.output)['recorded_frame_consistency_pass'] else 1


if __name__ == '__main__':
    raise SystemExit(main())
