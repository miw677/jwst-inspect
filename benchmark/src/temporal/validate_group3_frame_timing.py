"""Validate all retained native camera transforms and timestamps on the granted GPU."""
import argparse
import math
import os
from pathlib import Path
import subprocess
import time

import torch

from frame_transforms import quaternion_rotation
from group3_frame_timing import collect, native_tolerance
from group3_sensor_profile import audit_timing, build_profile
from handoff import EventJournal, digest, install, load_json
from retained_quality import write_csv


def geometry(rows, limits):
    """Batch complete native records while keeping restricted truth out of model inputs."""
    tensor = lambda values: torch.tensor(values, dtype=torch.float64, device='cuda')
    frames = [row['frame'] for row in rows]
    body = tensor([frame['body_world_pose_xyzw_gt'] for frame in frames])
    truth = tensor([frame['true_state']['position_m'] for frame in frames]).reshape(len(rows), 3)
    truth_q = tensor([frame['true_state']['quaternion_xyzw'] for frame in frames]).reshape(len(rows), 4)
    origin = tensor([frame['scene']['mission_origin_m'] for frame in frames])
    mount = tensor([frame['camera_in_body_transform'] for frame in frames]).transpose(-1, -2)
    camera = tensor([frame['camera_world_transform_gt'] for frame in frames]).transpose(-1, -2)
    calibration = tensor([[frame['camera_calibration'][key] for key in ('focal_length', 'horizontal_aperture', 'vertical_aperture')] + frame['camera_calibration']['clipping_range'] for frame in frames])
    if body.shape != (len(rows), 7) or mount.shape != (len(rows), 4, 4) or camera.shape != mount.shape:
        raise ValueError('Native pose or camera matrix has an invalid shape')
    if not all(bool(torch.isfinite(value).all()) for value in (body, truth, truth_q, origin, mount, camera, calibration)):
        raise ValueError('Native camera/frame values must be finite')
    if not bool((calibration > 0).all()) or not bool((calibration[:, -1] > calibration[:, -2]).all()):
        raise ValueError('Native focal/aperture/clipping values must be positive and ordered')
    q = body[:, 3:]
    norm = torch.linalg.vector_norm(q, dim=-1)
    tq_norm = torch.linalg.vector_norm(truth_q, dim=-1)
    if bool((norm == 0).any()) or bool((tq_norm == 0).any()):
        raise ValueError('Native quaternion must have nonzero norm')
    rotation = quaternion_rotation(q / norm[:, None])
    composed = torch.eye(4, device='cuda', dtype=torch.float64).expand(len(rows), -1, -1).clone()
    composed[:, :3, :3] = rotation
    composed[:, :3, 3] = body[:, :3]
    predicted = composed @ mount
    residuals = {'camera_matrix': (predicted-camera).abs().amax((-1, -2)),
                 'body_position_m': (body[:, :3]-truth-origin).abs().amax(-1),
                 'body_quaternion': ((q/norm[:, None]*truth_q/tq_norm[:, None]).sum(-1).abs()-1).abs(),
                 'body_quaternion_norm': (norm-1).abs(), 'truth_quaternion_norm': (tq_norm-1).abs(),
                 'mount_rotation': (mount[:, :3, :3].transpose(-1, -2) @ mount[:, :3, :3]-torch.eye(3, device='cuda', dtype=torch.float64)).abs().amax((-1, -2)),
                 'mount_determinant': (torch.linalg.det(mount[:, :3, :3])-1).abs(),
                 'mount_homogeneous': (mount[:, -1]-composed[:, -1]).abs().amax(-1)}
    passed = {name: bool((value <= limits['matrix' if name.startswith(('camera_', 'mount_')) else 'pose']).all()) for name,value in residuals.items()}
    numbers = {name: value.cpu().tolist() for name,value in residuals.items()}
    return numbers, {'passed': all(passed.values()), 'checks': passed, 'maxima': {name: value.max().item() for name,value in residuals.items()}}


def run(input_root, source_root, output, settings_path=None):
    """Cache a complete lineage and CUDA geometry audit with explicit qualification boundaries."""
    started = time.monotonic()
    if not os.environ.get('SLURM_JOB_ID') or torch.cuda.device_count() != 1 or int(os.environ.get('SLURM_NTASKS', '1')) != 1:
        raise ValueError('Native frame/timing audit requires one task on one Slurm GPU')
    input_root, source_root, output = (Path(path).resolve() for path in (input_root, source_root, output))
    rows, provenance = collect(input_root, source_root)
    profile = build_profile(input_root, rows, provenance, settings_path)
    defaults = {'matrix': native_tolerance(source_root, 'autonomous/src/jwst_code/interface/isaac/isaac_camera_display.py', 'sync_from_body_pose'),
                'pose': native_tolerance(source_root, 'autonomous/src/jwst_code/autonomous/environment/flight_math.py', 'camera_world_transform')}
    limits = {name: float(os.environ.get(f'G2_NATIVE_CAMERA_{name.upper()}_ATOL', str(value))) for name,value in defaults.items()}
    if any(not math.isfinite(value) or value <= 0 for value in limits.values()):
        raise ValueError('Native arithmetic tolerances must be finite and positive')
    props = torch.cuda.get_device_properties(torch.cuda.current_device())
    budget = int(subprocess.check_output(['/data/shared/bin/jwst-gpu-budget', '--mib'], text=True).strip())
    torch.cuda.set_per_process_memory_fraction(budget*2**20/props.total_memory)
    revision = os.environ['G2_NATIVE_CAMERA_REVISION']
    if len(revision) != 40 or any(value not in '0123456789abcdef' for value in revision):
        raise ValueError('Native frame/timing audit requires the full launch source revision')
    identity = {'schema': 'g2_group3_frame_timing_v1', 'revision': revision, 'input_root': str(input_root), 'provenance': provenance,
                'limits': limits, 'native_defaults': defaults, 'sensor_profile': profile, 'torch': torch.__version__, 'cuda': torch.version.cuda,
                'implementation': {name: digest(Path(__file__).with_name(name)) for name in ('group3_frame_timing.py', 'validate_group3_frame_timing.py', 'group3_capture.py', 'camera_events.py', 'camera_timing.py', 'group3_sensor_profile.py', 'sensor_configuration.py', 'frame_transforms.py', 'handoff.py', 'dataset.py', 'retained_quality.py')}}
    with EventJournal(output, identity):
        if (output/'completion.json').exists():
            completed = load_json(output/'completion.json')
            for name, checksum in completed['artifacts'].items():
                if digest(output/name) != checksum:
                    raise ValueError(f'Native frame/timing cache changed: {name}')
            print(f'Cache hit path={output} age_s={time.time()-(output/"completion.json").stat().st_mtime} saved_s={completed["summary"]["elapsed_s"]}', flush=True)
            return completed['summary']
        print(f'Native frame/timing start captures={len(rows)} device={props.name} uuid={props.uuid} budget_mib={budget} limits={limits}', flush=True)
        residuals, result = geometry(rows, limits)
        timing_rows = audit_timing(input_root, rows, profile)
        install(output/'sensor_profile.json', profile)
        write_csv(output/'camera_timing.csv', timing_rows)
        records = [{**{key: value for key,value in row.items() if key != 'frame'}, 'control_step': row['frame']['control_step'],
                    **{key: value[i] for key,value in residuals.items()}} for i,row in enumerate(rows)]
        write_csv(output/'capture_residuals.csv', records)
        torch.cuda.synchronize()
        summary = {'schema': 'g2_group3_frame_timing_v1', **result, 'captures': len(rows), 'arms': provenance['arms'], 'native_job': provenance['native_job'],
                   'job': os.environ['SLURM_JOB_ID'], 'device': props.name, 'uuid': str(props.uuid), 'elapsed_s': time.monotonic()-started,
                   'peak_reserved_bytes': torch.cuda.max_memory_reserved(), 'effective_gpu_processes': 1, 'effective_batch': len(rows),
                   'timing': {'selection_epoch': 'native_readiness', 'available': sum(row['valid'] for row in timing_rows),
                              'stale_refusals': sum(row['stale_refused'] for row in timing_rows),
                              'future_refusals': sum(row['future_refused'] is True for row in timing_rows),
                              'unresolved_alignment_refusals': sum(row['unresolved_alignment_refused'] is True for row in timing_rows),
                              'qualification': 'Software boundary checks against real receipts; boundary decision epochs are deliberate audit inputs, not new native sensor events'},
                   'sensor_latency_calibrated': False, 'physical_camera_calibrated': False, 'alignment_budget_qualified': False, 'pilot_accepted': False,
                   'qualification': 'All retained captures and clock pulses from the completed diagnostic; transform consistency and causal event lineage only',
                   'unresolved': ['physical camera calibration', 'frozen sensor acquisition and alignment budget', 'latency and sensor imperfections', 'complete timed episodes and controls']}
        install(output/'summary.json', summary)
        install(output/'completion.json', {'summary': summary, 'artifacts': {name: digest(output/name) for name in ('identity.json', 'capture_residuals.csv', 'camera_timing.csv', 'sensor_profile.json', 'summary.json')}})
        print(f'Native frame/timing complete passed={summary["passed"]} captures={len(rows)} elapsed_s={summary["elapsed_s"]} peak_reserved_bytes={summary["peak_reserved_bytes"]}', flush=True)
        return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input-root', type=Path, required=True)
    parser.add_argument('--source-root', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--settings', type=Path)
    args = parser.parse_args()
    return 0 if run(args.input_root, args.source_root, args.output, args.settings)['passed'] else 1


if __name__ == '__main__':
    raise SystemExit(main())
