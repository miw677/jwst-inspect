"""Measure bounded real workloads, reuse fresh evidence, and validate plans with the site's checker.

This module handles resource evidence only. The launcher supplies executable workload descriptions;
flight cases, candidate selection and model training remain with their existing owners.
"""
from __future__ import annotations

import hashlib
from importlib.metadata import PackageNotFoundError, version
import json
import math
import os
from pathlib import Path
import shutil
import signal
import statistics
import subprocess
import sys
import time
import uuid

from autonomous.evaluation.artifact_io import atomic_json, read_json
from gpu.gpu_limits import site_plan_rules
from gpu.slurm_jobs import clean_job_environment, current_user
from interface.task_storage import TaskStorage

PROFILE_SCHEMA = 'jwst-gpu-profile-v2'
WORKLOAD_IDENTITY_SCHEMA = 'jwst-gpu-workload-v3'
SCRATCH_ROOT = Path('/data/scratch')


def source_fingerprint(project):
    """Hash the complete application for API reuse; GPU profiles use a separate workload fingerprint."""
    digest = hashlib.sha256()
    project = Path(project)
    requirements = project / 'requirements-learning.txt'
    if requirements.is_file():
        digest.update(requirements.name.encode())
        digest.update(requirements.read_bytes())
    extensions = {'.py', '.sh', '.sbatch', '.js', '.html', '.css', '.json', '.usd', '.usda', '.usdc', '.usdz'}
    for name in ('autonomous', 'interface', 'launchers', 'sbatch', 'gpu'):
        for path in sorted((project / name).rglob('*')):
            if path.suffix in extensions and path.is_file():
                digest.update(path.relative_to(project).as_posix().encode())
                digest.update(path.read_bytes())
    return digest.hexdigest()


def workload_source_fingerprint(project, workload):
    """Hash execution sources/assets only; ignore Dashboard presentation and unrelated learning stages."""
    project = Path(project)
    digest = hashlib.sha256()
    directories = ['autonomous/environment', 'autonomous/controllers', 'autonomous/scenes',
                   'interface/isaac', 'interface/group1', 'gpu']
    files = ['launchers/run_gpu_task.py', 'launchers/run_autonomous.py', 'sbatch/run_gpu.sh',
             'interface/policy_registry.py', 'interface/task_storage.py',
             'interface/runtime_assets.py', 'interface/published_assets.json',
             'interface/run_config.py', 'interface/flight_control.py', 'autonomous/environment/flight_loop.py',
             'autonomous/evaluation/recorder.py', 'autonomous/evaluation/metrics.py',
             'autonomous/evaluation/artifact_io.py']
    stage = workload.get('identity', {}).get('stage')
    config = workload.get('config', {})
    if config.get('controller') in {'scripted', 'bc'} and config.get('u2_handoff', False):
        files += ['interface/group2/' + name for name in
                  ('u2_recording.py', 'u2_validation.py', 'u2_native_validation.py', 'delivery_export.py')]
    # Resource samples run without interactive panels or image capture. Those presentation owners,
    # the independent analytical validator and HTTP/task history cannot alter the sampled workload.
    excluded = {'interface/isaac/isaac_flight_controls.py'}
    if stage != 'ppo':
        excluded.add('interface/isaac/isaac_ppo_training.py')
    if stage not in ('optimize', 'collect', 'dagger', 'validate'):
        excluded.add('interface/isaac/native_flight_runner.py')
    if stage == 'ppo':
        directories += ['autonomous/ppo']
        files += ['launchers/run_ppo_training.py']
    learning = [] if stage == 'ppo' else ['bc_model.py', 'flight_cases.py', 'flight_evaluation.py', 'p2_dataset.py']
    if stage and stage != 'ppo':
        # Every BC worker validates its settings in learning_requests (which also composes Live check flights);
        # learning_results reads the recorded checks. workflow imports p5_region_checks, which imports
        # p5_validate_flight (the capability records).
        files += ['launchers/run_bc_workflow.py', 'interface/learning_requests.py', 'interface/learning_results.py']
        learning += ['workflow.py', 'p5_region_checks.py', 'p5_validate_flight.py', 'runtime_dependencies.py',
                     'workflow_checkpoint.py']
        learning += {
            'optimize': ['p1_automl_search.py', 'batch_flight.py', 'automl_settings.py'],
            'collect': ['p2_collect_demonstrations.py'],
            'train': ['p3_train.py', 'p3_automl_search.py', 'automl_settings.py', 'feedback_probes.py',
                      'expert_relabel.py'],
            'dagger': ['p4_dagger.py', 'p3_train.py', 'feedback_probes.py', 'expert_relabel.py'],
            'validate': ['p3_train.py', 'p3_automl_search.py', 'automl_settings.py',
                         'feedback_probes.py', 'expert_relabel.py'],
        }.get(stage, [])
        if stage in ('optimize', 'collect', 'dagger', 'validate'):
            learning += ['batch_flight.py', 'batch_hooks.py']
        if stage in ('train', 'dagger', 'validate'):
            learning += ['training_checkpoint.py', 'training_data.py']
    files += ['autonomous/behavior_cloning/' + name for name in learning]
    paths = {project / name for name in files}
    extensions = {'.py', '.json', '.usd', '.usda', '.usdc', '.usdz'}
    for directory in directories:
        paths.update(path for path in (project / directory).rglob('*')
                     if path.suffix in extensions and '__pycache__' not in path.parts)
    for path in sorted(paths):
        if path.is_file() and path.relative_to(project).as_posix() not in excluded:
            digest.update(path.relative_to(project).as_posix().encode())
            digest.update(path.read_bytes())
    assets = _runtime_asset_identity(project, workload)
    if assets is not None:
        digest.update(b'interface/runtime_assets.json')
        digest.update(json.dumps(assets, sort_keys=True, separators=(',', ':')).encode())
    return digest.hexdigest()


def _runtime_asset_identity(project, workload):
    """Pin measured scene dependencies without invalidating numerical profiles for capture/model updates."""
    path = project / 'interface/runtime_assets.json'
    training_only = workload.get('kind') == 'training' or workload.get('identity', {}).get('stage') == 'train'
    if not path.is_file() or training_only:
        return None
    config = workload.get('config') or workload.get('training', {}).get('run_config')
    if config is not None and config.get('scene') != 'group1':
        return None
    # Native scene loading verifies the full Group 1 asset closure. Only Solar loads its separate
    # ephemeris/kernel package; none of the resource samples loads Group 2 capture or perception.
    components = {'group1'}
    if config is None or config.get('group1_scene_mode') == 'solar':
        components.add('solar')
    manifest = read_json(path)
    records = sorted(({'path': entry['path'], 'sha256': entry['sha256'], 'component': entry['component']}
                      for entry in manifest['files'] if entry['component'] in components),
                     key=lambda entry: entry['path'])
    paths = {entry['path'] for entry in records}
    entries = {name: relative for name, relative in manifest['entries'].items()
               if relative in paths or any(value.startswith(relative + '/') for value in paths)}
    # Snapshot names, original source locations and unrelated component provenance are not workload.
    return {'schema': manifest['schema'], 'group1_baseline_sha256': manifest['group1_baseline_sha256'],
            'entries': entries, 'files': records}


def workload_identity(project, workload, limits, slices):
    """Bind reusable measurements to code, runtime, account policy and a complete workload description."""
    packages = {}
    package_names = ['torch', 'isaacsim', 'isaaclab', 'numpy']
    stage = workload.get('identity', {}).get('stage')
    if stage == 'ppo':
        package_names += ['rsl-rl-lib', 'isaaclab_rl', 'tensordict', 'PyYAML']
    if stage == 'optimize' or (stage == 'train' and workload.get('identity', {}).get('training_automl', True)):
        package_names += ['optuna', 'sqlalchemy', 'alembic', 'mako', 'colorlog']
    for name in package_names:
        try:
            packages[name] = version(name)
        except PackageNotFoundError:
            packages[name] = None
    checker = shutil.which('jwst-gpu-plan')
    checker_hash = hashlib.sha256(Path(checker).read_bytes()).hexdigest() if checker else None
    execution = {key: value for key, value in workload.items() if key != 'description'}
    identity = {'schema': WORKLOAD_IDENTITY_SCHEMA,
                'source': workload_source_fingerprint(project, workload),
                'python': sys.executable, 'python_version': sys.version, 'packages': packages,
                'policy': {key: limits.get(key) for key in ('available', 'partitions', 'limits')},
                'workload': execution, 'rules': site_plan_rules(),
                'slices': slices, 'checker_sha256': checker_hash}
    return hashlib.sha256(json.dumps(identity, sort_keys=True, allow_nan=False).encode()).hexdigest()


def official_plan_comment(path, *, jobs, slices, units, max_workers):
    """Validate workload agreement and delegate authoritative acceptance to jwst-gpu-plan."""
    checker = shutil.which('jwst-gpu-plan')
    if not checker:
        raise ValueError('The measured GPU plan requires the workstation jwst-gpu-plan checker')
    path = Path(path).expanduser().resolve(strict=True)
    plan = read_json(path)
    workers = plan.get('workers')
    if (plan.get('gres_shards') != slices or plan.get('independent_units') != units
            or type(workers) is not int or not 1 <= workers <= max_workers):
        raise ValueError(f'GPU plan must match {slices} slices, {units} work units and at most {max_workers} workers')
    # The helper reads environment knobs; mirror published site settings, never caller-supplied overrides.
    rules = site_plan_rules()
    environment = clean_job_environment()
    for name, key in {'GPU_PLAN_IDLE_UTIL_PCT': 'idle_util_pct', 'GPU_PLAN_LONG_RUN_S': 'long_seconds',
                      'GPU_PLAN_SMALL_JOB_S': 'small_seconds', 'GPU_PLAN_LADDER_MIN_POINTS': 'ladder_points',
                      'GPU_PLAN_LADDER_BEST_FRAC': 'best_fraction', 'GPU_PLAN_MAX_AGE_S': 'max_age_seconds'}.items():
        environment[name] = str(rules[key])
    try:
        result = jobs._execute_command([checker, 'comment', str(path)], env=environment,
                                       cwd=str(jobs.project))
    except subprocess.CalledProcessError as exc:
        raise ValueError('GPU plan rejected: ' + (exc.stderr or str(exc)).strip()) from exc
    comment = result.stdout.strip()
    if not comment.startswith('gpu_plan:v1 ') or '\n' in comment:
        raise ValueError('GPU plan checker returned an invalid submission comment')
    return comment, workers


def select_plan(profile, workload, slices, rules):
    """Select actual measured concurrency under the requested budget; never inflate slices or measurements."""
    points = profile['points']
    if not points or len({point['workers'] for point in points}) != len(points):
        raise ValueError('GPU profile has no distinct measured worker counts')
    for point in points:
        if (type(point['workers']) is not int or point['workers'] < 1
                or any(not math.isfinite(point[key]) or point[key] <= 0
                       for key in ('per_worker_vram_mib', 'unit_wall_s', 'units_per_hour'))
                or not math.isfinite(point['gpu_util_pct']) or not 0 <= point['gpu_util_pct'] <= 100):
            raise ValueError('GPU profile contains invalid measurements')
    single = next(point for point in points if point['workers'] == 1)
    peak = max(point['per_worker_vram_mib'] for point in points)
    units = workload['independent_units']
    small = units * single['unit_wall_s'] <= rules['small_seconds']
    feasible = min(units, max(1, math.floor(rules['ceiling'] * rules['slice_mib'] / peak)))
    requested_fit = math.floor(slices * rules['slice_mib'] / peak)
    if requested_fit < 1:
        required = math.ceil(peak / rules['slice_mib'])
        raise ValueError(f'Measured worker needs {peak:.0f} MiB: request at least {required} GPU slices')
    available = [point for point in points if point['workers'] <= min(requested_fit, workload['max_workers'])]
    best = max(available, key=lambda point: point['units_per_hour'])
    # Prefer fewer simultaneous processes when they deliver practically the same measured throughput.
    selected = min((point for point in available
                    if point['units_per_hour'] >= rules['best_fraction'] * best['units_per_hour']),
                   key=lambda point: point['workers'])
    expected = units / selected['units_per_hour'] * 3600
    required_workers = (min(feasible, math.floor(rules['idle_util_pct'] / max(single['gpu_util_pct'], 1)))
                        if not small and single['gpu_util_pct'] < rules['idle_util_pct'] else 1)
    saturated = selected['gpu_util_pct'] >= rules['idle_util_pct']
    if selected['workers'] < required_workers and not saturated:
        qualifying = [point for point in available if point['workers'] >= required_workers
                      and point['units_per_hour'] >= rules['best_fraction'] * best['units_per_hour']]
        if not qualifying:
            raise ValueError(f'The measured workload requires at least {required_workers} concurrent workers; '
                             'the requested slices or measured throughput do not support an accepted plan')
        selected = min(qualifying, key=lambda point: point['workers'])
        expected = units / selected['units_per_hour'] * 3600
        saturated = selected['gpu_util_pct'] >= rules['idle_util_pct']
    if not small and expected > rules['long_seconds'] and feasible > 1:
        required_points = min(rules['ladder_points'], feasible)
        if len({point['workers'] for point in points}) < required_points:
            raise ValueError(f'The site requires {required_points} measured worker counts for this workload; '
                             'the requested slices cannot safely measure that ladder')
    source = str(profile['evidence_path'])
    return {'job': workload['description'], 'gres_shards': slices, 'workers': selected['workers'],
            'independent_units': units, 'per_worker_vram_mib': {'value': peak, 'source': source},
            'single_worker_profile': {'unit_wall_s': {'value': single['unit_wall_s'], 'source': source},
                                     'gpu_util_pct': {'value': single['gpu_util_pct'], 'source': source}},
            'ladder': [{'workers': point['workers'], 'units_per_hour': point['units_per_hour'], 'source': source}
                       for point in points],
            'expected_wall_s': {'value': expected, 'source': source + '; units / measured normalized throughput'},
            'bottleneck': 'gpu_saturated' if saturated else 'none',
            'bottleneck_evidence': selected['samples_path'] if saturated else '',
            'measured_at': profile['measured_at'], 'profile_identity': profile['identity']}


def prepare_plan(workload, request, folder, jobs, *, update, wait_job):
    """Reuse matching fresh evidence or schedule a bounded interactive profile, then check the derived plan.

    A request may name a reserved `pool` with its `pool_slices` (the admin card through a published grant). The
    measurement still runs on the shared card with the task's own slices, where one worker fits; the plan is then
    sized for the pool's slices and names the pool, which the site checker verifies against the grant.
    """
    slices = request['slices']
    pool = request.get('pool') or None
    plan_slices = int(request.get('pool_slices') or slices) if pool else slices
    rules = site_plan_rules()
    if pool:
        rules = {**rules, 'ceiling': max(rules['ceiling'], plan_slices)}
    if request.get('manual_plan'):
        comment, workers = official_plan_comment(request['manual_plan'], jobs=jobs, slices=plan_slices,
            units=workload['independent_units'], max_workers=workload['max_workers'])
        plan = read_json(request['manual_plan'])
        return {'path': request['manual_plan'], 'comment': comment, 'workers': workers,
                'expected_seconds': plan['expected_wall_s']['value']}
    identity = workload_identity(jobs.project, workload, jobs.limits(), slices)
    cache = TaskStorage(jobs.root).profile_root / identity
    cache.mkdir(parents=True, exist_ok=True)
    profile = None
    legacy = SCRATCH_ROOT / current_user() / 'gpu/profiles' / identity
    paths = list(cache.glob('*/profile.json')) + list(legacy.glob('*/profile.json'))
    for path in sorted(paths, key=lambda path: path.stat().st_mtime, reverse=True):
        profile = load_fresh_profile(path, identity, rules['max_age_seconds'])
        if profile is not None:
            break
    reused = profile is not None
    if profile is None:
        measurement = cache / (time.strftime('%Y%m%d_%H%M') + '_' + uuid.uuid4().hex[:8])
        measurement.mkdir()
        spec = {'identity': identity, 'workload': workload, 'slices': slices, 'rules': rules,
                'max_seconds': 1800, 'project': str(jobs.project), 'root': str(jobs.root)}
        atomic_json(measurement / 'request.json', spec)
        command = jobs.job_command('jwst-gpu-measure', partition='interactive', slices=slices, minutes=35,
            log_path=measurement / 'worker.log', script=jobs.project / 'sbatch/run_gpu.sh',
            arguments=('measure', measurement / 'request.json'), cpus=32, memory_gib=64)
        job_id = jobs.submit_recorded(command, {**clean_job_environment(), 'INSPECTION_ROOT': str(jobs.project)},
                                      folder / 'measurement_job.json')
        update(state='measuring', active_job_id=job_id, measurement_directory=str(measurement),
               measurement_reused=False, message='Measuring GPU resources')
        wait_job(job_id, measurement=True)
        profile = load_fresh_profile(measurement / 'profile.json', identity, rules['max_age_seconds'])
        if profile is None:
            raise ValueError(f'Measurement did not produce a complete profile; see {measurement / "worker.log"}')
    update(state='preparing', active_job_id=None, measurement_directory=str(Path(profile['evidence_path']).parent),
           measurement_reused=reused, message='Reusing GPU measurements' if reused else 'GPU measurements ready')
    plan = select_plan(profile, workload, plan_slices, rules)
    if pool:
        plan = {'job': plan['job'], 'gres_pool': pool, **{key: value for key, value in plan.items() if key != 'job'}}
    path = folder / 'plan.json'
    atomic_json(path, plan)
    comment, workers = official_plan_comment(path, jobs=jobs, slices=plan_slices,
        units=workload['independent_units'], max_workers=workload['max_workers'])
    return {'path': str(path), 'comment': comment, 'workers': workers,
            'expected_seconds': plan['expected_wall_s']['value']}


def load_fresh_profile(path, identity, max_age_seconds):
    """Reject missing, expired, mismatched or altered evidence without refreshing its measurement time."""
    path = Path(path)
    try:
        profile = read_json(path, {})
        valid = (profile.get('schema') == PROFILE_SCHEMA and profile.get('identity') == identity
                 and 0 <= time.time() - profile.get('measured_at', 0) < max_age_seconds
                 and profile.get('points') and profile.get('evidence_path') == str(path)
                 and all(Path(point['samples_path']).resolve().is_relative_to(path.parent.resolve())
                         and Path(point['samples_path']).is_file()
                         and hashlib.sha256(Path(point['samples_path']).read_bytes()).hexdigest()
                         == point.get('samples_sha256') for point in profile['points']))
    except (OSError, ValueError, TypeError, KeyError):
        return None
    return profile if valid else None


def measure_workload(request_path, *, run_unit):
    """Measure process VRAM and device utilization while executing real, isolated production-code samples."""
    from gpu.slurm_jobs import SlurmJobs

    path = Path(request_path)
    request = read_json(path)
    jobs = SlurmJobs(request['root'], request['project'])
    jobs.enable_existing_allocation()
    if not jobs.allocation:
        raise ValueError('GPU measurement requires a verified Slurm GPU allocation')
    jobs.validate_allocation(request['slices'], 1)
    started = time.monotonic()
    folder, rules, workload = path.parent, request['rules'], request['workload']
    points = []
    next_counts = [1]
    while next_counts:
        count = next_counts.pop(0)
        point = measure_point(folder / f'workers_{count}', count, workload, run_unit=run_unit,
                              deadline=started + request['max_seconds'])
        points.append(point)
        if count == 1:
            fit = math.floor(request['slices'] * rules['slice_mib'] / point['per_worker_vram_mib'])
            maximum = min(fit, workload['max_workers'], workload['independent_units'])
            # Respect the measured host-memory footprint as well as GPU accounting; no CPU oversubscription.
            host_budget = int(os.environ.get('SLURM_MEM_PER_NODE', '0'))
            if host_budget <= 0 or point['per_worker_host_mib'] <= 0:
                raise ValueError('GPU profiling needs the allocated host-memory budget and measured process RSS')
            host_fit = math.floor(host_budget * 0.85 / point['per_worker_host_mib'])
            maximum = min(maximum, host_fit, int(os.environ.get('SLURM_CPUS_PER_TASK', '1')))
            if maximum < 1:
                raise ValueError('Measured worker exceeds the requested GPU or host-memory budget')
            if workload['independent_units'] * point['unit_wall_s'] > rules['small_seconds']:
                # Measure up to three distinct safe counts, including the largest supported concurrency.
                next_counts = sorted({min(2, maximum), maximum} - {1})
    profile = {'schema': PROFILE_SCHEMA, 'identity': request['identity'], 'measured_at': time.time(),
               'evidence_path': str(folder / 'profile.json'), 'job_id': jobs.allocation['job_id'],
               'points': points}
    atomic_json(folder / 'profile.json', profile)
    return profile


def _process_children(pid):
    """Find descendants of this measurement worker without treating other users' GPU processes as ours."""
    parents = {}
    for path in Path('/proc').glob('[0-9]*/stat'):
        try:
            value = path.read_text().rsplit(')', 1)[1].split()
            parents[int(path.parent.name)] = int(value[1])
        except (OSError, ValueError, IndexError):
            continue
    result, changed = {pid}, True
    while changed:
        children = {child for child, parent in parents.items() if parent in result}
        changed = not children <= result
        result.update(children)
    return result


def _gpu_sample():
    """Read only the allocated GPU; keep device utilization separate from per-process memory."""
    visible = os.environ.get('CUDA_VISIBLE_DEVICES', '').split(',')[0].strip()
    if not visible or visible in ('-1', 'NoDevFiles'):
        raise ValueError('No allocated GPU visibility for resource measurement')
    base = ['nvidia-smi', '-i', visible, '--format=csv,noheader,nounits']
    device = subprocess.run([*base, '--query-gpu=uuid,utilization.gpu,driver_version'],
                            check=True, capture_output=True, text=True, timeout=10).stdout.strip().split(',')
    output = subprocess.run([*base, '--query-compute-apps=pid,used_gpu_memory'],
                            check=True, capture_output=True, text=True, timeout=10).stdout
    memory = {}
    for line in output.splitlines():
        fields = [field.strip() for field in line.split(',')]
        if len(fields) == 2 and fields[0].isdigit():
            try:
                memory[int(fields[0])] = float(fields[1])
            except ValueError:
                raise ValueError('Per-process VRAM is unavailable; device-wide memory is not a valid substitute')
    return {'gpu_uuid': device[0].strip(), 'util_pct': float(device[1]), 'driver': device[2].strip(),
            'process_memory_mib': memory}


def _resident_memory_mib(pids):
    """Conservatively sum this worker's process RSS, retaining shared pages in each process's footprint."""
    total = 0
    for pid in pids:
        try:
            for line in Path(f'/proc/{pid}/status').read_text().splitlines():
                if line.startswith('VmRSS:'):
                    total += int(line.split()[1]) / 1024
        except (FileNotFoundError, ProcessLookupError):
            continue
    return total


def measure_point(folder, workers, workload, *, run_unit, deadline):
    """Run one real sample per worker concurrently, retaining raw samples and normalized unit durations."""
    folder.mkdir()
    processes, logs, probes = [], [], []
    probe_tool = shutil.which('jwst-gpu-preflight')
    if probe_tool is None:
        raise ValueError('GPU measurement requires the site jwst-gpu-preflight probe')
    started = time.monotonic()
    samples, peaks = [], [0.0] * workers
    host_peaks = [0.0] * workers
    try:
        for index in range(workers):
            output = folder / f'unit_{index}'
            output.mkdir()
            log = (output / 'worker.log').open('w', encoding='utf-8')
            logs.append(log)
            # Numerical samples share this allocation even though each native sample must keep
            # its own flight-worker count at one. Match production's per-training-worker grant.
            command = run_unit({**workload, 'training_memory_workers': workers}, output)
            environment = {**os.environ, 'JWST_GPU_WORKERS': '1', 'KIT_PORTABLE_ROOT': str(output / 'kit_cache')}
            threads = str(max(1, int(os.environ.get('SLURM_CPUS_PER_TASK', '8')) // workers))
            environment.update(OMP_NUM_THREADS=threads, MKL_NUM_THREADS=threads)
            processes.append(subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT,
                env=environment, start_new_session=True))
        while any(process.poll() is None for process in processes):
            if time.monotonic() >= deadline:
                raise TimeoutError('Bounded GPU measurement timed out; inspect its logs and reduce the workload')
            sample = _gpu_sample()
            if not probes or probes[-1][0].poll() is not None:
                if probes and probes[-1][0].returncode:
                    raise RuntimeError('The official GPU utilization probe failed; inspect probe logs')
                probe_path = folder / f'probe_{len(probes):03d}.json'
                probe_log = probe_path.with_suffix('.log').open('w', encoding='utf-8')
                logs.append(probe_log)
                probe = subprocess.Popen([probe_tool, 'probe', '--uuid', sample['gpu_uuid'], '--seconds', '120',
                    '--warmup-s', '0', '--out', str(probe_path)], stdout=probe_log, stderr=subprocess.STDOUT)
                probes.append((probe, probe_path))
            sample['elapsed_s'] = time.monotonic() - started
            sample['worker_host_mib'] = []
            for index, process in enumerate(processes):
                pids = _process_children(process.pid)
                memory = sum(value for pid, value in sample['process_memory_mib'].items() if pid in pids)
                peaks[index] = max(peaks[index], memory)
                host_memory = _resident_memory_mib(pids)
                host_peaks[index] = max(host_peaks[index], host_memory)
                sample['worker_host_mib'].append(host_memory)
            samples.append(sample)
            time.sleep(1)
        if any(process.returncode for process in processes):
            raise RuntimeError(f'A GPU measurement worker failed; inspect {folder}')
        if not samples or min(peaks) <= 0:
            raise ValueError('No positive per-worker VRAM measurement; cannot generate a truthful GPU plan')
        receipts = [read_json(folder / f'unit_{index}' / 'unit.json') for index in range(workers)]
        if any(not receipt for receipt in receipts):
            raise ValueError('Measurement worker did not report its completed workload')
        unit_seconds = max(receipt['estimated_full_unit_seconds'] for receipt in receipts)
        ended = time.monotonic()
        # Finish the official probe, but exclude samples after the real workload stopped.
        for probe, path in probes:
            probe.wait(timeout=max(1, min(130, deadline - time.monotonic())))
            if probe.returncode:
                raise RuntimeError('The official GPU utilization probe failed')
        rows = [row for _, path in probes for row in read_json(path.with_suffix('.samples.json'), {}).get('rows', [])]
        post_warmup = [row['sm_pct'] for row in rows
                       if started + 60 <= row['mono'] <= ended and row.get('sm_pct') is not None]
        if len(post_warmup) < 3:
            raise ValueError('GPU profile needs at least three utilization samples after 60 seconds of warm-up')
        samples_path = folder / 'samples.json'
        atomic_json(samples_path, {'samples': samples, 'per_worker_peaks_mib': peaks,
                    'per_worker_host_peaks_mib': host_peaks, 'units': receipts,
                    'utilization_sources': [str(path) for _, path in probes], 'official_probe_rows': rows,
                    'utilization_window_monotonic': [started + 60, ended]})
        return {'workers': workers, 'unit_wall_s': unit_seconds, 'units_per_hour': workers * 3600 / unit_seconds,
                'per_worker_vram_mib': max(peaks), 'gpu_util_pct': statistics.median(post_warmup),
                'per_worker_host_mib': max(host_peaks), 'samples_path': str(samples_path),
                'samples_sha256': hashlib.sha256(samples_path.read_bytes()).hexdigest(),
                'elapsed_s': time.monotonic() - started}
    finally:
        for probe, _ in probes:
            if probe.poll() is None:
                probe.terminate()
                try:
                    probe.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    probe.kill()
                    probe.wait()
        for process in processes:
            if process.poll() is None:
                os.killpg(process.pid, signal.SIGTERM)
        for process in processes:
            try:
                process.wait(timeout=10)
            except subprocess.TimeoutExpired:
                os.killpg(process.pid, signal.SIGKILL)
                process.wait()
        for log in logs:
            log.close()
