"""Internal resource coordinator and measured worker entry shared by Dashboard and CLI."""
from __future__ import annotations

import argparse
from copy import deepcopy
import math
import hashlib
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

from autonomous.evaluation.artifact_io import atomic_json, read_json
from autonomous.environment.definitions import TERMINATION_NAMES, TerminationCode
from autonomous.behavior_cloning.runtime_dependencies import check_learning_dependencies
from gpu.gpu_plan import measure_workload, prepare_plan
from gpu.gpu_limits import cpu_only_partitions
from gpu.slurm_jobs import SlurmJobs, TERMINAL, clean_job_environment

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def describe_workload(request, *, stage=None, inputs=None):
    """Translate existing task metadata into real independent units and a bounded resource sample."""
    if request['kind'] == 'ppo':
        from autonomous.ppo.training_config import normalize_request
        task = read_json(request['request_path'])
        training = normalize_request(task['training'], environ={})
        updates = training['iterations']
        if task['mode'] == 'recovery':
            from autonomous.ppo.recovery import validate_recovery_settings
            recovery = validate_recovery_settings(task.get('recovery', {}))
            updates = max(training['iterations'], recovery['interrupt_iteration'] + 2) + recovery['resume_iterations']
        identity = {'stage': 'ppo', 'training': training, 'mode': task['mode'], 'updates': updates}
        if training['checkpoint']:
            checkpoint = Path(training['checkpoint'])
            identity['checkpoint_sha256'] = hashlib.sha256(checkpoint.read_bytes()).hexdigest()
            identity['agent_sha256'] = hashlib.sha256((checkpoint.parent / 'params/agent.yaml').read_bytes()).hexdigest()
        # A PPO update depends on the previous model. Vector environments share one learner, not independent trainers.
        return {'kind': 'ppo_training', 'description': 'One sequential PPO learner with vectorized environments',
                'independent_units': 1, 'max_workers': 1, 'training': training,
                'full_updates': updates, 'identity': identity}
    if request['kind'] == 'learning':
        from autonomous.behavior_cloning.workflow import describe_learning_workload
        task = read_json(request['request_path'])
        workload = describe_learning_workload(task, stage=stage, inputs=inputs)
        if 'config' in workload:
            config = workload['config']
            config['u2_handoff'] = task.get('settings', {}).get('u2_handoff', False) and config.get('controller') == 'bc'
        return workload
    config = deepcopy(request['config'])
    units, factor, recording = config['episodes'], 1, False
    identity = {'config': config}
    if config.get('checkpoint'):
        identity['checkpoint_sha256'] = hashlib.sha256(Path(config['checkpoint']).read_bytes()).hexdigest()
    config.update(stream=False, episodes=1)
    config['u2_handoff'] = config.get('u2_handoff', False) and config.get('controller') in {'scripted', 'bc'}
    config['capture']['enabled'] = False
    return {'kind': 'simulation', 'description': 'Independent episode lanes; adaptive stages retain their ordering',
            'independent_units': units, 'max_workers': units, 'config': config, 'recording': recording,
            'full_steps': config['episode_length_steps'], 'unit_factor': factor, 'identity': identity}


def run_measurement_unit(workload, output):
    """Exercise the existing numerical trainer or native flight path; never publish samples as accepted results."""
    started, estimates, index = time.monotonic(), [], 0
    flight_samples = []
    training_data = None
    dagger_training = workload.get('dagger_training')
    training_samples = []
    if workload['kind'] == 'training' or dagger_training:
        from autonomous.behavior_cloning.p3_train import PreparedTrainingData, train_candidate
        from gpu.gpu_limits import awarded_memory_bytes
        import torch

        memory_budget = awarded_memory_bytes(torch.cuda.get_device_properties(0).total_memory,
                                            workers=workload.get('training_memory_workers', 1))
        training_source = dagger_training or workload
        training_data = PreparedTrainingData(training_source['dataset'], training_source['seed'])
    # Keep a real workload active beyond the utilization warm-up, including short MLP candidates.
    while index == 0 or time.monotonic() - started < 65:
        sample = output / f'sample_{index:03d}'
        tick = time.monotonic()
        if workload['kind'] == 'ppo_training':
            sample.mkdir()
            training = {**workload['training'], 'iterations': min(3, workload['full_updates']), 'save_interval': 1}
            sample_request = sample / 'request.json'
            atomic_json(sample_request, {'mode': 'train', 'training': training})
            subprocess.run([sys.executable, '-u', '-B', '-m', 'launchers.run_ppo_training', '--worker',
                            str(sample_request), '--output', str(sample)], check=True, cwd=PROJECT_ROOT)
            progress = read_json(sample / 'progress.json', {})
            if progress.get('state') != 'completed' or progress.get('transitions', 0) <= 0:
                raise ValueError('PPO resource sample did not complete actual training transitions')
            scale = workload['full_updates'] / training['iterations']
        elif workload['kind'] == 'training':
            space = workload['space']
            epochs = min(3, workload['epochs'])
            # Exercise both batch extremes using the largest supported model.
            for batch in sorted({min(space['batch_size']['choices']), max(space['batch_size']['choices'])}):
                train_candidate(workload['dataset'], sample / f'batch_{batch}', device='cuda:0', epochs=epochs,
                    patience=epochs + 1, seed=workload['seed'], split_seed=workload['seed'], evaluate_test=False,
                    batch_size=batch, hidden_sizes=(max(space['hidden_width']['choices']),)
                    * max(space['hidden_layers']['choices']),
                    learning_rate=space['learning_rate']['value'], weight_decay=max(space['weight_decay']['choices']),
                    training_data=training_data, training_data_device=workload.get('training_data_device', 'auto'),
                    checkpoint_every=workload.get('checkpoint_every', 1),
                    memory_budget_bytes=memory_budget)
            scale = workload['epochs'] / epochs
        elif workload.get('bc_search_settings'):
            from interface.isaac.bc_search_runner import measure_search_batch

            scale, samples = measure_search_batch(workload, sample)
            flight_samples.extend(samples)
        elif workload['kind'] == 'bc_flight_batch':
            from interface.isaac.bc_search_runner import measure_flight_batch

            scale, samples = measure_flight_batch(workload, sample)
            flight_samples.extend(samples)
        else:
            config = deepcopy(workload['config'])
            sample.mkdir()
            steps = min(workload['full_steps'], 1000)
            config['episode_length_steps'] = steps
            atomic_json(sample / 'config.json', config)
            # Managed samples must retain this exact metrics path; standalone runs add their own run directory.
            command = [sys.executable, '-u', '-B', '-m', 'launchers.run_autonomous', '--run-config',
                       str(sample / 'config.json'), '--out-dir', str(sample / 'metrics'),
                       '--run-id', f'profile_{output.name}_{sample.name}',
                       '--livestream', '0', '--viz', 'none']
            if config.get('u2_handoff', False):
                command += ['--u2-handoff', '--u2-handoff-root', str(sample / 'u2_handoff'),
                            '--u2-context', 'resource_profile']
            else:
                command += ['--no-u2-handoff']
            if workload['recording']:
                command += ['--bc-dataset-dir', str(sample / 'dataset')]
            if workload.get('dagger_teacher_config'):
                command += ['--bc-dagger-teacher-config', workload['dagger_teacher_config']]
            subprocess.run(command, check=True, cwd=PROJECT_ROOT,
                           env={**os.environ, 'JWST_GPU_WORKERS': '1'})
            status = read_json(sample / 'metrics/status.json', {})
            actual_steps = status.get('saved_rows', 0)
            summaries = status.get('summaries', [])
            summary = summaries[0] if len(summaries) == 1 else {}
            # Resource profiling must also measure a weak policy that safely terminates its episode.
            # Its flight remains a failure for qualification; only real recorded steps count here.
            safety_end = (summary.get('termination_reason') in {
                TERMINATION_NAMES[TerminationCode.KEEPOUT_VIOLATION],
                TERMINATION_NAMES[TerminationCode.OUTSIDE_MAX_RANGE],
            } and summary.get('episode_status') == 'completed' and summary.get('partial') is False
                and summary.get('steps') == actual_steps)
            if (status.get('state') != 'completed' or status.get('error')
                    or type(actual_steps) is not int or actual_steps <= 0
                    or (actual_steps < steps and not safety_end)):
                raise ValueError('Native resource sample did not complete its requested control steps')
            flight_samples.append({'status_path': str(sample / 'metrics/status.json'),
                'requested_steps': steps, 'actual_steps': actual_steps,
                'termination_reason': summary.get('termination_reason')})
            scale = workload['full_steps'] / actual_steps * workload['unit_factor']
        estimated_seconds = (time.monotonic() - tick) * scale
        if dagger_training:
            # DAgger uses the GPU for both inference and numerical retraining. Measure both real paths;
            # the aggregate stays on CPU and GPU batches retain these same model/batch dimensions.
            training_tick = time.monotonic()
            epochs = min(3, dagger_training['epochs'])
            train_candidate(dagger_training['dataset'], sample / 'training', device='cuda:0', epochs=epochs,
                patience=epochs + 1, seed=dagger_training['seed'], split_seed=dagger_training['seed'],
                evaluate_test=False, training_data=training_data,
                training_data_device=dagger_training.get('training_data_device', 'auto'),
                checkpoint_every=dagger_training.get('checkpoint_every', 1),
                memory_budget_bytes=memory_budget, **dagger_training['parameters'])
            duration = time.monotonic() - training_tick
            rows = sum(ep['samples'] for ep in training_data.manifest['episodes'])
            rounds = workload['identity']['dagger_rounds']
            extra_rows = rounds * workload.get('case_count', workload['independent_units']) * workload['full_steps'] * 3
            growth = (rows + extra_rows) / max(1, rows)
            estimated_seconds += duration * dagger_training['epochs'] / epochs * rounds * growth
            training_samples.append({'directory': str(sample / 'training'), 'epochs': epochs,
                'elapsed_seconds': duration, 'original_rows': rows, 'aggregate_row_bound': rows + extra_rows})
        estimates.append(estimated_seconds)
        index += 1
    atomic_json(output / 'unit.json', {'estimated_full_unit_seconds': max(estimates),
        'sample_elapsed_seconds': time.monotonic() - started, 'samples': index,
        'flight_samples': flight_samples,
        'training_samples': training_samples,
        'estimate_method': 'Measured bounded production workload scaled by steps or epochs; includes startup',
        'workload': workload})


def coordinate(request_path):
    """Prepare and submit stages sequentially, retaining one user-facing task and separate child receipts."""
    request_path = Path(request_path)
    request = read_json(request_path)
    folder = request_path.parent
    jobs = SlurmJobs(request['root'], request['project'])
    task_folder = folder.parent
    status = {'state': 'preparing', 'active_job_id': None, 'stages': [], 'created_at': time.time()}
    stopping = False

    def on_stop(signum, frame):
        """Turn coordinator signals into a durable stop, then close only its owned children."""
        nonlocal stopping
        stopping = True

    for name in ('SIGTERM', 'SIGINT', 'SIGUSR1'):
        if hasattr(signal, name):
            signal.signal(getattr(signal, name), on_stop)

    def update(**values):
        """Publish preparation progress independently of flight metrics and BC algorithm progress."""
        status.update(values, updated_at=time.time())
        atomic_json(folder / 'status.json', status)
        print('GPU ' + str(values), flush=True)

    def cancelled():
        """Respect both user cancellation and the coordinator allocation's stopping signal."""
        requested = stopping or (folder / 'cancel.json').is_file()
        if requested and request['kind'] == 'learning' and not (task_folder / 'stop_requested.json').exists():
            atomic_json(task_folder / 'stop_requested.json', {'requested_at': time.time()})
        return requested

    def wait_job(job_id, *, measurement=False):
        """Observe one recorded child; allow cooperative flight stop before cancelling a stuck worker."""
        stop_at = None
        while True:
            state = jobs.query_job(job_id)
            if state in TERMINAL:
                update(active_job_id=None)
                if cancelled():
                    raise InterruptedError('Task cancelled; completed results are retained')
                if state != 'COMPLETED':
                    raise RuntimeError(f'GPU job {job_id} ended with {state}; inspect its worker log')
                return
            if not measurement and not cancelled():
                reported = 'queued' if state in ('PENDING', 'CONFIGURING') else 'running'
                if status['state'] != reported:
                    update(state=reported, active_job_id=job_id)
            if cancelled() and stop_at is None:
                jobs.cancel_job(job_id, signal_name=None if measurement or state == 'PENDING' else 'USR1')
                stop_at = time.monotonic()
            if stop_at is not None and time.monotonic() - stop_at > 60:
                jobs.cancel_job(job_id)
                raise InterruptedError('Task cancelled after its worker stop grace period')
            time.sleep(2)

    update()
    inputs, completed, artifacts, timings, stage_artifacts = {}, [], {}, {}, {}
    task = read_json(request['request_path']) if request['kind'] == 'learning' else None
    stages = task['stages'] if task else ['ppo' if request['kind'] == 'ppo' else 'flight']
    if task:
        inputs = deepcopy(task['inputs'])
    remaining_seconds = request['minutes'] * 60
    try:
        if request['kind'] == 'ppo':
            from autonomous.ppo.training_config import check_dependencies
            atomic_json(folder / 'runtime_dependencies.json', check_dependencies())
        if task:
            update(stage=stages[0], state='preparing', message='Checking BC dependencies')
            runtime = check_learning_dependencies(stages, training_automl=task["settings"].get("training_automl", True))
            atomic_json(folder / 'runtime_dependencies.json', runtime)
        for stage in stages:
            if cancelled():
                raise InterruptedError('Task cancelled before submission')
            if task and task.get('resume'):
                from autonomous.behavior_cloning.workflow import completed_stage
                from interface.learning_requests import validate_learning_settings

                recovered = completed_stage(task_folder, stage, validate_learning_settings(task['settings']),
                    inputs, study_settings=task.get('study_settings'), purpose=task.get('purpose', 'training'))
                if recovered is not None:
                    completed.append(stage)
                    inputs.update(recovered['artifacts'])
                    artifacts.update(recovered['artifacts'])
                    stage_artifacts[stage] = recovered['artifacts']
                    timings[stage] = recovered['timing']
                    atomic_json(task_folder / 'progress.json', {'stage': stage, 'purpose': task.get('purpose', 'training'),
                        'completed_stages': completed, 'artifacts': artifacts, 'stage_timings': timings,
                        'stage_artifacts': stage_artifacts,
                        'state': 'completed' if stage == stages[-1] else 'preparing'})
                    status['stages'].append({'stage': stage, 'recovered': True})
                    update(stage=stage, message='Recovered verified completed stage')
                    continue
            stage_folder = folder / stage
            # Slurm may requeue the coordinator itself (a preemption of its lane, an administrator's requeue). The restarted
            # coordinator runs the same request in the same folder and finds the stage folder of its earlier attempt. It
            # continues there: a stage job that is still running or has completed is re-attached to instead of submitting
            # a second worker (the stage's workflow lock would refuse one anyway); a stage job that ended without success
            # is submitted again as an explicit resume, so the worker reuses the stage's committed checkpoints instead of
            # refusing the existing plan. The earlier attempt's job records stay beside the new ones (jwst-ws, 2026-11-03).
            stage_folder.mkdir(exist_ok=True)
            earlier = read_json(stage_folder / 'production_job.json', {})
            earlier_job = str(earlier.get('job_id') or '')
            earlier_state = jobs.query_job(earlier_job) if earlier_job else None
            if earlier_job and (earlier_state not in TERMINAL or earlier_state == 'COMPLETED'):
                job_id = earlier_job
                update(stage=stage, state='queued', active_job_id=job_id, reattached=True,
                       message='Re-attached to the stage job of an earlier coordinator attempt')
            else:
                if earlier_job:
                    for record in (stage_folder / 'production_job.json', stage_folder / 'measurement_job.json'):
                        if record.is_file():
                            record.rename(record.with_name(f'{record.stem}_{earlier_job}{record.suffix}'))
                update(stage=stage, state='preparing', active_job_id=None, message='Preparing GPU resources')
                workload = describe_workload(request, stage=stage, inputs=inputs)
                # Stage jobs run on `batch` unless the operator names another lane with JWST_BC_STAGE_PARTITION. A lane
                # outside the plan gate accepts GPU jobs only up to a site cap (JWST_BC_STAGE_MAX_MINUTES); a stage that
                # needs longer times out with its receipts and checkpoints kept and continues on the next resume.
                # Stages named in JWST_BC_ADMIN_STAGES instead run as whole-card jobs on a reserved pool the account holds
                # a grant for (the site's admin card: `batch` or `long`, every slice, an explicit time, a plan naming the
                # pool); JWST_BC_ADMIN_PARTITION (default `long`), JWST_BC_ADMIN_POOL (`admin`) and JWST_BC_ADMIN_SLICES
                # (32) shape that job, and no cap applies, so a multi-day stage runs as one job.
                stage_partition = os.environ.get('JWST_BC_STAGE_PARTITION', 'batch')
                stage_cap = os.environ.get('JWST_BC_STAGE_MAX_MINUTES')
                admin_stages = {name.strip() for name in os.environ.get('JWST_BC_ADMIN_STAGES', '').split(',') if name.strip()}
                stage_pool, stage_slices = None, request['slices']
                stage_request = request
                if stage in admin_stages:
                    stage_partition = os.environ.get('JWST_BC_ADMIN_PARTITION', 'long')
                    stage_pool = os.environ.get('JWST_BC_ADMIN_POOL', 'admin')
                    stage_slices = int(os.environ.get('JWST_BC_ADMIN_SLICES', '32'))
                    stage_request = {**request, 'pool': stage_pool, 'pool_slices': stage_slices}
                plan = prepare_plan(workload, stage_request, stage_folder, jobs, update=update, wait_job=wait_job)
                if cancelled():
                    raise InterruptedError('Task cancelled after GPU preparation')
                manual_time = (task['settings']['wall_time_override'] if task else
                               request['wall_time_override'] if request['kind'] == 'ppo' else
                               request['config']['wall_time_override'])
                minutes = (max(1, math.ceil(remaining_seconds / 60)) if manual_time
                           else max(15, math.ceil((plan['expected_seconds'] * 1.75 + 600) / 60)))
                if stage_partition != 'batch' and stage_cap and not stage_pool:
                    minutes = max(15, min(minutes, int(stage_cap)))
                if manual_time and remaining_seconds <= 0:
                    raise TimeoutError('The requested GPU task time budget has been exhausted')
                payload = {**stage_request, 'stage': stage, 'workers': plan['workers'], 'wall_minutes': minutes}
                if task:
                    previous_progress = read_json(task_folder / 'progress.json', {})
                    prior_progress = {key: deepcopy(previous_progress[key])
                        for key in ('completed_stages', 'artifacts', 'stage_timings', 'stage_artifacts')
                        if key in previous_progress}
                    stage_request = {**task, 'stages': [stage], 'inputs': inputs,
                        'prior_workflow_progress': prior_progress,
                        'time_budget': {**task['time_budget'], 'wall_minutes': minutes},
                        # A stage submitted again after an earlier attempt resumes that attempt's committed checkpoints.
                        **({'resume': True} if earlier_job else {})}
                    # Same output root; completed artifacts remain in their independent stage directories.
                    stage_path = task_folder / 'gpu_stage_request.json'
                    atomic_json(stage_path, stage_request)
                    payload['request_path'] = str(stage_path)
                payload_path = stage_folder / 'worker_request.json'
                atomic_json(payload_path, payload)
                command = jobs.job_command('jwst-' + stage, partition=stage_partition, slices=stage_slices, minutes=minutes,
                    log_path=stage_folder / 'worker.log', script=jobs.project / 'sbatch/run_gpu.sh',
                    arguments=('work', payload_path), comment=plan['comment'], cpus=32, memory_gib=64,
                    pool=stage_pool)
                job_id = jobs.submit_recorded(command, {**clean_job_environment(), 'INSPECTION_ROOT': str(jobs.project)},
                                              stage_folder / 'production_job.json')
                update(state='queued', active_job_id=job_id, selected_workers=plan['workers'],
                       requested_slices=stage_slices, requested_pool=stage_pool, wall_minutes=minutes, plan=plan['path'])
            wait_job(job_id)
            receipt = read_json(stage_folder / 'worker_receipt.json', {})
            if receipt.get('state') != 'completed':
                raise RuntimeError('GPU job has no successful worker receipt; partial results are retained')
            elapsed = receipt['elapsed_seconds']
            remaining_seconds -= elapsed
            completed.append(stage)
            timings[stage] = {'elapsed_seconds': elapsed}
            if task:
                progress = read_json(task_folder / 'progress.json', {})
                if progress.get('state') != 'completed':
                    raise ValueError(progress.get('error', 'BC stage did not complete its artifact'))
                inputs.update(progress.get('artifacts', {}))
                artifacts.update(progress.get('artifacts', {}))
                stage_artifacts.update(progress.get('stage_artifacts', {}))
                atomic_json(task_folder / 'progress.json', {**progress, 'completed_stages': completed,
                    'artifacts': artifacts, 'stage_timings': timings, 'stage_artifacts': stage_artifacts,
                    'state': 'completed' if stage == stages[-1] else 'preparing'})
            status['stages'].append({'stage': stage, 'job_id': job_id, 'elapsed_seconds': elapsed})
        update(state='completed', active_job_id=None)
    except BaseException as exc:
        unknown = any(read_json(path, {}).get('state') == 'submission_unknown'
                      for path in folder.glob('*/*_job.json'))
        state = 'submission_unknown' if unknown else 'cancelled' if isinstance(exc, InterruptedError) else 'failed'
        update(state=state, error=f'{type(exc).__name__}: {exc}')
        if task:
            previous = read_json(task_folder / 'progress.json', {})
            atomic_json(task_folder / 'progress.json', {**previous, 'state': state, 'error': status['error'],
                'completed_stages': completed, 'artifacts': artifacts, 'stage_timings': timings,
                'stage_artifacts': {**stage_artifacts, **previous.get('stage_artifacts', {})}})
        raise
    finally:
        if status.get('active_job_id'):
            # A coordinator timeout must not leave a costly child running after its owner disappears.
            try:
                jobs.cancel_job(status['active_job_id'])
            except Exception as exc:
                update(cleanup_error=f'{type(exc).__name__}: {exc}')


def execute_worker(request_path):
    """Execute only inside a verified GPU allocation and publish a separate completion receipt."""
    path = Path(request_path)
    request = read_json(path)
    jobs = SlurmJobs(request['root'], request['project'])
    jobs.enable_existing_allocation()
    if not jobs.allocation:
        raise ValueError('GPU task worker has no verified allocation')
    jobs.validate_allocation(request['slices'], 1)
    os.environ['JWST_GPU_WORKERS'] = str(request['workers'])
    os.environ['KIT_PORTABLE_ROOT'] = str((Path(request['output']) if request['kind'] == 'ppo'
                                        else path.parent.parent) / 'kit_cache')
    os.environ['OMP_NUM_THREADS'] = str(max(1, int(os.environ.get('SLURM_CPUS_PER_TASK', '8')) // request['workers']))
    started = time.monotonic()
    receipt = {'state': 'running'}
    def stop_worker(signum, frame):
        """Preserve normal flight stop semantics; interrupted learning retains its stage artifacts."""
        if request['kind'] == 'flight':
            from interface.flight_control import FlightControl
            FlightControl.request(Path(request['output']), 'stop')
        else:
            raise KeyboardInterrupt('GPU worker stop requested')
    for name in ('SIGTERM', 'SIGINT', 'SIGUSR1'):
        if hasattr(signal, name):
            signal.signal(getattr(signal, name), stop_worker)
    try:
        if request['kind'] == 'ppo':
            # Kit shutdown can terminate its interpreter without unwinding this outer finally.
            # Keep native training in its own process so the allocation worker always records the result.
            subprocess.run([sys.executable, '-u', '-B', '-m', 'launchers.run_ppo_training', '--worker',
                            request['request_path'], '--output', request['output']],
                           check=True, cwd=request['project'])
            native_request = read_json(request['request_path'])
            recovery = native_request.get('mode') == 'recovery'
            evidence_path = Path(request['output']) / (
                'recovery_evidence.json' if recovery else 'training_manifest.json')
            evidence = read_json(evidence_path, {})
            completed = (evidence.get('state') == 'complete' and evidence.get('engineering_gate_green') is True
                         if recovery else evidence.get('state') == 'completed'
                         and evidence.get('completed_iterations') == native_request['training']['iterations']
                         and evidence.get('transitions', 0) > 0)
            if not completed:
                raise RuntimeError(f'PPO worker did not publish successful {evidence_path.name}; '
                                   'inspect the retained native outputs')
        elif request['kind'] == 'learning':
            from launchers.run_bc_workflow import main as run_workflow
            run_workflow(['--request', request['request_path']])
        else:
            from launchers.run_autonomous import run_headless_episodes
            run_headless_episodes(request['config'], Path(request['output']), workers=request['workers'],
                                  run_id=request.get('run_id'), u2_handoff_root=request.get('u2_handoff_root'))
        receipt['state'] = 'completed'
    except BaseException as exc:
        receipt.update(state='interrupted' if isinstance(exc, (InterruptedError, KeyboardInterrupt)) else 'failed',
                       error=f'{type(exc).__name__}: {exc}')
        raise
    finally:
        receipt['elapsed_seconds'] = time.monotonic() - started
        atomic_json(path.parent / 'worker_receipt.json', receipt)


def main(argv=None):
    """Dispatch internal coordination/measurement/worker modes; public options remain in run_cli."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode', choices=('coordinate', 'measure', 'unit', 'work'))
    parser.add_argument('request')
    parser.add_argument('--output')
    args = parser.parse_args(argv)
    if args.mode == 'coordinate':
        if os.environ.get('SLURM_JOB_PARTITION') not in cpu_only_partitions():
            parser.error('Resource coordination must run in its CPU-only Slurm job')
        coordinate(args.request)
    elif args.mode == 'measure':
        def unit_command(workload, output):
            """Save a resource sample description and invoke the same isolated unit entry."""
            atomic_json(output / 'workload.json', workload)
            return [sys.executable, '-u', '-B', '-m', 'launchers.run_gpu_task', 'unit',
                    str(output / 'workload.json'), '--output', str(output)]
        measure_workload(args.request, run_unit=unit_command)
    elif args.mode == 'unit':
        if not os.environ.get('SLURM_JOB_ID') or os.environ.get('SLURM_JOB_PARTITION') == 'cpu':
            parser.error('Resource samples require a GPU Slurm allocation')
        run_measurement_unit(read_json(args.request), Path(args.output))
    else:
        execute_worker(args.request)
    return 0


if __name__ == '__main__':
    sys.exit(main())
