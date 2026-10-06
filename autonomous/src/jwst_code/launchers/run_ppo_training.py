"""Submit PPO training or a controlled interruption/resume check through shared GPU management."""
from __future__ import annotations

import argparse
from copy import deepcopy
from datetime import datetime
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import time
import uuid

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from autonomous.evaluation.artifact_io import atomic_json, read_json
from autonomous.ppo.training_config import normalize_request
from gpu.slurm_jobs import SlurmJobs, clean_job_environment
from interface.task_storage import default_output_root


def build_parser():
    """Keep training budgets separate from flight episodes and checkpoint paths explicit."""
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument('--mode', choices=('train', 'recovery'))
    parser.add_argument('--config', help='Saved training JSON (training settings or a full request).')
    parser.add_argument('--run-config', help='Shared flight/environment JSON; current frozen assets are used.')
    parser.add_argument('--scene', choices=('simple', 'jwst', 'roman', 'solar'))
    parser.add_argument('--checkpoint', help='Explicit trusted checkpoint to continue; source files stay unchanged.')
    parser.add_argument('--iterations', '--max_iterations', type=int, help='Additional PPO updates, default 400.')
    parser.add_argument('--num-envs', '--num_envs', type=int, help='Simultaneous simulated environments, default 1.')
    parser.add_argument('--steps-per-env', type=int, help='Transitions per environment per PPO update, default 16.')
    parser.add_argument('--save-interval', type=int, help='Checkpoint interval in PPO updates, default 10.')
    parser.add_argument('--seed', type=int)
    parser.add_argument('--learning-rate', type=float)
    parser.add_argument('--interrupt-iteration', type=int, help='Recovery test checkpoint update index, default 8.')
    parser.add_argument('--resume-iterations', type=int, help='Additional updates after recovery, default 4.')
    parser.add_argument('--gpu-slices', type=int, default=4)
    parser.add_argument('--gpu-time-limit', type=int, default=60, metavar='MINUTES')
    parser.add_argument('--gpu-plan', help='Optional existing measured GPU plan.')
    parser.add_argument('--output', help='Unified output root; defaults to /data/scratch/<user>/jwst_output.')
    parser.add_argument('--out', help='Explicit new run directory (must be empty).')
    parser.add_argument('--dry-run', action='store_true', help='Print validated request without writing or submitting.')
    parser.add_argument('--worker', help=argparse.SUPPRESS)
    return parser


def prepare_request(args):
    """Resolve saved settings, then explicit flags, through the single PPO settings contract."""
    raw = json.loads(Path(args.config).read_text(encoding='utf-8')) if args.config else {}
    if not isinstance(raw, dict):
        raise ValueError('PPO config must be a JSON object')
    training = deepcopy(raw.get('training', raw))
    recovery = deepcopy(raw.get('recovery', {})) if 'training' in raw else {}
    if args.run_config:
        training['run_config'] = json.loads(Path(args.run_config).read_text(encoding='utf-8'))
    if args.scene:
        config = deepcopy(training.get('run_config', {}))
        config.update(scene='simple' if args.scene == 'simple' else 'group1',
                      group1_scene_mode='jwst' if args.scene == 'simple' else args.scene)
        training['run_config'] = config
    for key in ('checkpoint', 'iterations', 'num_envs', 'steps_per_env', 'save_interval', 'seed', 'learning_rate'):
        if getattr(args, key) is not None:
            training[key] = getattr(args, key)
    for key in ('interrupt_iteration', 'resume_iterations'):
        if getattr(args, key) is not None:
            recovery[key] = getattr(args, key)
    mode = args.mode or (raw.get('mode', 'train') if 'training' in raw else 'train')
    if mode not in ('train', 'recovery'):
        raise ValueError('PPO mode must be train or recovery')
    request = {'mode': mode, 'training': normalize_request(training), 'recovery': recovery}
    request['training']['run_config']['gpu_slices'] = args.gpu_slices
    if request['training']['checkpoint']:
        from autonomous.controllers.ppo_controller import checkpoint_files
        checkpoint, _ = checkpoint_files(Path(request['training']['checkpoint']).expanduser().resolve(strict=True))
        request['training']['checkpoint'] = str(checkpoint)
    if mode == 'recovery':
        from autonomous.ppo.recovery import validate_recovery_settings
        request['recovery'] = validate_recovery_settings(recovery)
        if request['training']['checkpoint']:
            raise ValueError('Recovery tests start a new run; use --mode train --checkpoint for ordinary continuation')
    if not 1 <= args.gpu_slices <= 32 or args.gpu_time_limit < 1:
        raise ValueError('GPU slices must be 1..32 and GPU time must be positive')
    return request


def create_run_directory(root, mode, explicit=None):
    """Reserve a fresh result directory without overwriting earlier experiments."""
    if explicit:
        folder = Path(explicit).expanduser().resolve()
        folder.mkdir(parents=True, exist_ok=True)
        if any(folder.iterdir()):
            raise ValueError(f'Output directory is not empty: {folder}')
        # Even callers choosing the same empty directory must not launch two jobs into it.
        with (folder / '.ppo_run_claim').open('x', encoding='utf-8') as claim:
            claim.write(uuid.uuid4().hex + '\n')
        return folder
    parent = Path(root) / 'ppo' / ('recovery_tests' if mode == 'recovery' else 'training')
    parent.mkdir(parents=True, exist_ok=True)
    for _ in range(20):
        folder = parent / (datetime.now().strftime('%Y%m%d_%H%M%S') + '_' + uuid.uuid4().hex[:8])
        try:
            folder.mkdir()
            return folder
        except FileExistsError:
            continue
    raise RuntimeError('Could not reserve a unique PPO output directory')


def run_worker(request, output):
    """Dispatch training in an already awarded GPU job; this path never submits another job."""
    mode = request.get('mode')
    if mode not in ('train', 'recovery'):
        raise ValueError('Unknown PPO worker mode')
    output = Path(output).resolve()
    jobs = SlurmJobs(output, PROJECT_ROOT)
    jobs.enable_existing_allocation()
    if not jobs.allocation:
        raise ValueError('PPO workers require a verified running Slurm GPU allocation')
    training = normalize_request(request['training'], environ={})
    if mode == 'train':
        from interface.isaac.isaac_ppo_training import run_training
        return run_training(training, output)
    from autonomous.ppo.recovery import run_recovery
    return run_recovery({**request, 'training': training}, output)


def submit(request, args):
    """Use the same resource checker/cache/coordinator as Scripted and BC."""
    from autonomous.ppo.training_config import check_dependencies
    versions = check_dependencies()
    root = Path(args.output).expanduser().resolve() if args.output else default_output_root(PROJECT_ROOT)
    jobs = SlurmJobs(root, PROJECT_ROOT)
    if not jobs.capabilities()['slurm']:
        raise ValueError('Submit PPO training from the workstation; local --dry-run is available')
    jobs.enable_existing_allocation()
    preparing = jobs.needs_plan() and not jobs.allocation
    jobs.validate_request('batch', args.gpu_slices, 1 if preparing else args.gpu_time_limit)
    folder = create_run_directory(root, request['mode'], args.out)
    task = {**request, 'created_at': time.time(), 'state': 'submitting', 'job_id': None,
            'runtime_versions': versions, 'slices': args.gpu_slices, 'minutes': args.gpu_time_limit,
            'output': str(folder)}
    path = folder / 'request.json'
    atomic_json(path, task)
    payload = {'kind': 'ppo', 'request_path': str(path), 'root': str(root), 'project': str(PROJECT_ROOT),
               'output': str(folder), 'slices': args.gpu_slices, 'minutes': args.gpu_time_limit,
               'wall_time_override': True, 'workers': 1}
    worker_path = folder / 'worker_request.json'
    atomic_json(worker_path, payload)
    command = jobs.job_command('jwst-ppo-' + request['mode'], partition='batch', slices=args.gpu_slices,
        minutes=1 if preparing else args.gpu_time_limit, log_path=folder / 'worker.log',
        script=PROJECT_ROOT / 'sbatch/run_gpu.sh', arguments=('work', worker_path), cpus=32, memory_gib=64)
    environment = {**clean_job_environment(), 'INSPECTION_ROOT': str(PROJECT_ROOT)}
    try:
        result = jobs.submit_gpu(command, env=environment, record=task, log_path=folder / 'worker.log',
            slices=args.gpu_slices, minutes=args.gpu_time_limit,
            persist=lambda: atomic_json(path, task), preparation=payload)
        job_id = result.stdout.strip().split(';')[0]
        if not re.fullmatch(r'\d+', job_id):
            raise RuntimeError('Slurm returned no unambiguous job ID; inspect this task before resubmitting')
        task.update(job_id=job_id, state='completed' if getattr(result, 'inline', False) else 'queued')
    except BaseException as exc:
        state = ('failed' if isinstance(exc, subprocess.CalledProcessError) else
                 'interrupted' if task.get('owns_allocation') is False else 'submission_unknown')
        task.update(state=state, error=f'{type(exc).__name__}: {exc}')
        raise
    finally:
        atomic_json(path, task)
    return task


def main(argv=None):
    """Expose one CLI for new training, explicit continuation and recovery verification."""
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        if args.worker:
            if not args.output:
                parser.error('Internal worker requires --output')
            run_worker(read_json(Path(args.worker)), Path(args.output))
            return 0
        if args.gpu_plan:
            os.environ['JWST_GPU_PLAN'] = str(Path(args.gpu_plan).expanduser().resolve(strict=True))
        request = prepare_request(args)
        result = request if args.dry_run else submit(request, args)
        print(json.dumps(result, indent=2))
        return 0
    except (ValueError, FileNotFoundError, RuntimeError) as exc:
        parser.exit(2, f'PPO: {exc}\n')


if __name__ == '__main__':
    raise SystemExit(main())
