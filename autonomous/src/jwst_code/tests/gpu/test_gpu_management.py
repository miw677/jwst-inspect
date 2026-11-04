"""Resource orchestration tests use recorded fixtures, never fabricated production measurement files."""
import csv
import hashlib
import json
from pathlib import Path
import subprocess
from types import SimpleNamespace

import pytest

from autonomous.evaluation.artifact_io import atomic_json, read_json
from autonomous.evaluation.recorder import merge_episode_recordings
from gpu.gpu_limits import account_limits, validate_resources, site_plan_rules
from gpu.gpu_plan import official_plan_comment, select_plan, source_fingerprint
from gpu.slurm_jobs import SlurmJobs, current_user


def test_u2_profile_tracks_only_enabled_scripted_recording_sources(tmp_path):
    from gpu.gpu_plan import workload_source_fingerprint
    from launchers.run_gpu_task import describe_workload
    from interface.run_config import defaults

    config = {**defaults(), 'u2_handoff': True}
    enabled = describe_workload({'kind': 'flight', 'config': config})
    disabled = describe_workload({'kind': 'flight', 'config': {**config, 'u2_handoff': False}})
    assert enabled['config']['u2_handoff'] is True
    assert disabled['config']['u2_handoff'] is False
    assert config['capture']['enabled'] is True  # Sampling never mutates the submitted config.
    learning = {**enabled, 'config': {**enabled['config'], 'u2_handoff': False},
                'identity': {'stage': 'optimize'}}
    path = tmp_path / 'interface/group2/u2_recording.py'
    path.parent.mkdir(parents=True)
    path.write_text('before')
    before = {name: workload_source_fingerprint(tmp_path, workload)
              for name, workload in [('enabled', enabled), ('disabled', disabled), ('learning', learning)]}
    path.write_text('recording implementation changed')
    assert workload_source_fingerprint(tmp_path, enabled) != before['enabled']
    assert workload_source_fingerprint(tmp_path, disabled) == before['disabled']
    assert workload_source_fingerprint(tmp_path, learning) == before['learning']


@pytest.mark.parametrize('policy', ['scripted', 'bc'])
@pytest.mark.parametrize('enabled', [None, False, True])
def test_learning_resource_sample_matches_actual_controller_recording(tmp_path, monkeypatch, policy, enabled):
    from launchers.run_gpu_task import describe_workload
    from autonomous.behavior_cloning import workflow

    request = tmp_path / 'request.json'
    atomic_json(request, {'settings': {} if enabled is None else {'u2_handoff': enabled}})
    monkeypatch.setattr(workflow, 'describe_learning_workload',
                        lambda *args, **kwargs: {'config': {'controller': policy, 'u2_handoff': True}})
    actual = describe_workload({'kind': 'learning', 'request_path': str(request)}, stage='optimize')
    assert actual['config']['u2_handoff'] is (policy == 'bc' and enabled is True)


def test_parallel_u2_index_retains_missing_and_failed_packages(tmp_path):
    from launchers.run_autonomous import _headless_handoff_collection

    output = tmp_path / 'flight/metrics'
    paths = [output / 'parallel' / f'episode_{index:05d}' for index in range(1, 4)]
    root = tmp_path / 'group2/u2_handoff/flight'
    with pytest.raises(RuntimeError, match='worker interrupted'):
        with _headless_handoff_collection({'controller': 'scripted', 'u2_handoff': True}, output,
                                          paths, 'flight', root) as packages:
            assert packages == [root / f'episode_{index:05d}' for index in range(1, 4)]
            atomic_json(packages[0] / 'manifest.json', {'status': 'completed', 'finalized': True})
            atomic_json(packages[1] / 'manifest.json', {'status': 'running', 'finalized': False})
            raise RuntimeError('worker interrupted')
    index = read_json(root / 'manifest.json')
    assert index['status'] == 'failed' and index['finalized'] is True
    assert index['members'] == ['episode_00001', 'episode_00002']
    assert index['failed'] == ['episode_00002'] and index['missing'] == ['episode_00003']
    assert index['error'] == 'RuntimeError: worker interrupted'
    with _headless_handoff_collection({'controller': 'scripted', 'u2_handoff': False}, output,
                                      paths, 'disabled', tmp_path / 'disabled') as packages:
        assert packages == [None, None, None]
    assert not (tmp_path / 'disabled').exists()


@pytest.mark.parametrize('workers', [1, 2])
@pytest.mark.parametrize('enabled', [None, False, True])
def test_headless_workers_apply_u2_choice_explicitly(tmp_path, monkeypatch, workers, enabled):
    from interface.run_config import defaults
    from launchers import run_autonomous as launcher
    from tests.helpers import recorder, row

    config = {**defaults(), 'episodes': 2, 'stream': False}
    config.pop('u2_handoff')
    if enabled is not None:
        config['u2_handoff'] = enabled
    output, handoff = tmp_path / 'flight/metrics', tmp_path / 'handoff'
    commands = []

    class Process:
        def __init__(self, command, **kwargs):
            commands.append(command)
            self.command = command

        def wait(self):
            command = self.command
            args, _ = launcher.build_parser().parse_known_args(command[command.index('--run-config'):])
            resolved = launcher.prepare_run_arguments(args)
            assert resolved['u2_handoff'] is (enabled is True)
            rec = recorder(Path(args.out_dir))
            rec.begin_episode()
            rec.append(row(step=1))
            rec.end_episode()
            rec.finish()
            if enabled:
                atomic_json(Path(args.u2_handoff_root) / 'manifest.json', {'status': 'completed', 'finalized': True})
            return 0

    monkeypatch.setattr(launcher.subprocess, 'Popen', Process)
    launcher.run_headless_episodes(config, output, workers=workers, run_id='flight', u2_handoff_root=handoff)
    assert len(commands) == workers
    assert all(('--u2-handoff' in command) is (enabled is True) for command in commands)
    assert all(('--no-u2-handoff' in command) is (enabled is not True) for command in commands)
    assert handoff.exists() is (enabled is True)
    assert not (output.parent / 'u2_handoff').exists()


@pytest.mark.parametrize('failure_mode,worker_fails', [
    ('nonempty', False), ('setup_write', False), ('final_write', False), ('final_write', True),
])
def test_parallel_u2_export_failure_preserves_flight_outcome(tmp_path, monkeypatch, capsys,
                                                            failure_mode, worker_fails):
    from threading import Lock
    from autonomous.evaluation import artifact_io
    from interface.run_config import defaults
    from launchers import run_autonomous as launcher
    from tests.helpers import recorder, row

    config = {**defaults(), 'episodes': 2, 'stream': False, 'u2_handoff': True}
    output = tmp_path / 'flight/metrics'
    root = tmp_path / 'group2/u2_handoff/scripted/flight'
    commands = []
    if failure_mode == 'nonempty':
        atomic_json(root / 'manifest.json', {'retained': 'previous flight'})
        (root / 'previous.csv').write_bytes(b'previous flight evidence\n')
        retained = {path.name: path.read_bytes() for path in root.iterdir()}

    def export_io(path, value, **kwargs):
        if Path(path) == root / 'manifest.json' and (
                failure_mode == 'setup_write' or failure_mode == 'final_write' and value.get('finalized')):
            raise PermissionError('test export index denied')
        return atomic_json(path, value, **kwargs)

    class Process:
        returncode = None

        def __init__(self, command, **kwargs):
            self.command = command
            self.directory = Path(command[command.index('--out-dir') + 1])
            self.wait_lock = Lock()
            commands.append(command)

        def wait(self, **kwargs):
            with self.wait_lock:
                if self.returncode is None:
                    rec = recorder(self.directory)
                    rec.begin_episode()
                    rec.append(row(step=1))
                    rec.end_episode()
                    rec.finish()
                    if '--u2-handoff-root' in self.command:
                        package = Path(self.command[self.command.index('--u2-handoff-root') + 1])
                        atomic_json(package / 'manifest.json', {'status': 'completed', 'finalized': True})
                    self.returncode = 7 if worker_fails else 0
            return self.returncode

        def poll(self):
            return self.returncode

        def terminate(self):
            self.wait()

    monkeypatch.setattr(artifact_io, 'atomic_json', export_io)
    monkeypatch.setattr(launcher.subprocess, 'Popen', Process)
    if worker_fails:
        with pytest.raises(subprocess.CalledProcessError) as caught:
            launcher.run_headless_episodes(config, output, workers=2, run_id='flight', u2_handoff_root=root)
        assert caught.value.returncode == 7  # Final export failure never masks the real worker error.
    else:
        launcher.run_headless_episodes(config, output, workers=2, run_id='flight', u2_handoff_root=root)
        assert len(commands) == 2
        assert read_json(output / 'status.json')['state'] == 'completed'
        assert read_json(output / 'manifest.json')['run_id'] == 'flight'
    assert commands
    log = capsys.readouterr().err
    if failure_mode in {'nonempty', 'setup_write'}:
        assert all('--no-u2-handoff' in command and '--u2-handoff-root' not in command for command in commands)
        assert 'U2 export disabled for this flight:' in log
        assert not (output.parent / 'u2_handoff').exists()
        assert not list(output.rglob('u2_handoff'))
    else:
        assert 'U2 collection index could not be finalized' in log and 'test export index denied' in log
        assert read_json(root / 'manifest.json')['finalized'] is False
    if failure_mode == 'nonempty':
        assert {path.name: path.read_bytes() for path in root.iterdir()} == retained


@pytest.mark.parametrize('stage_count,maximum,expected', [(0, 1440, 80), (4, 1440, 260), (4, 180, 180)])
def test_preparation_budget_fits_short_tasks_without_blanket_extra_day(tmp_path, monkeypatch,
                                                                      stage_count, maximum, expected):
    calls = []
    jobs = SlurmJobs(tmp_path, tmp_path,
                     execute=lambda command, **kwargs: calls.append(command) or SimpleNamespace(stdout='123'))
    monkeypatch.setattr(jobs, 'needs_plan', lambda: True)
    monkeypatch.setattr(jobs, 'validate_request', lambda *args: None)
    monkeypatch.setattr(jobs, 'limits', lambda: {
        'available': True, 'partitions': {'cpu': {'enabled': True, 'max_wall_minutes': maximum}}})
    preparation = {'kind': 'flight'}
    if stage_count:
        request = tmp_path / 'request.json'
        atomic_json(request, {'stages': ['optimize', 'collect', 'train', 'validate'][:stage_count]})
        preparation = {'kind': 'learning', 'request_path': str(request)}
    jobs.submit_gpu(['sbatch', '--partition=batch'], env={}, record={}, log_path=tmp_path/'worker.log',
                    slices=4, minutes=20, preparation=preparation)
    assert f'--time={expected}' in calls[0]


@pytest.mark.parametrize('publish_status', [False, True])
def test_native_startup_timeout_preserves_outputs_but_does_not_limit_started_flight(tmp_path, monkeypatch,
                                                                                 publish_status):
    from interface.isaac import native_flight_runner

    clock = [0.0]
    status = tmp_path / 'status.json'
    retained = tmp_path / 'existing.csv'
    retained.write_text('retained flight evidence')

    class Process:
        terminated = False

        def wait(self, timeout=None):
            if self.terminated or clock[0] >= 8:
                return 0
            clock[0] += timeout
            if publish_status and clock[0] >= 2:
                status.write_text('{"state":"running"}')
            raise subprocess.TimeoutExpired(['native'], timeout)

        def poll(self):
            return 0 if self.terminated else None

        def terminate(self):
            self.terminated = True

    process = Process()
    monkeypatch.setattr(native_flight_runner.subprocess, 'Popen', lambda *args, **kwargs: process)
    monkeypatch.setattr(native_flight_runner.time, 'monotonic', lambda: clock[0])
    runner = native_flight_runner.NativeFlightRunner({'timeout_seconds': 60, 'startup_timeout_seconds': 3})
    if publish_status:
        runner._execute_native(['native'], None, {}, startup_status=status)
        assert clock[0] == 8 and not process.terminated
    else:
        with pytest.raises(TimeoutError, match='Isaac startup did not publish flight status'):
            runner._execute_native(['native'], None, {}, startup_status=status)
        assert clock[0] == 3 and process.terminated
    assert not runner._processes
    assert retained.read_text() == 'retained flight evidence'


def test_effective_account_limits_are_shared_and_not_gpu_card_size(tmp_path):
    path = tmp_path / 'policy.json'
    partitions = {'batch': {'enabled': True, 'max_slices_per_job': 12, 'max_wall_minutes': 4320}}
    atomic_json(path, {'revision': 'fixture', 'accounts': {'autonomous': {'users': {
        'tester': {'policy': {'partitions': partitions, 'limits': {}}}}}}})
    limits = account_limits('tester', path=path)
    validate_resources(limits, partition='batch', slices=12, minutes=4320)
    for slices, minutes in ((13, 60), (4, 4321)):
        with pytest.raises(ValueError, match='allows at most'):
            validate_resources(limits, partition='batch', slices=slices, minutes=minutes)
    with pytest.raises(ValueError, match='tester2'):
        account_limits('tester2', path=path)


def measured_fixture(tmp_path, points, unit_seconds=100):
    """Build explicitly synthetic inputs for planning arithmetic; no scheduler consumes this fixture."""
    return {'identity': 'test-only', 'measured_at': 1, 'evidence_path': str(tmp_path / 'fixture.json'),
            'points': [{'workers': n, 'per_worker_vram_mib': 3000, 'unit_wall_s': unit_seconds,
                        'units_per_hour': rate, 'gpu_util_pct': util, 'samples_path': str(tmp_path / f'{n}.json')}
                       for n, rate, util in points]}


def test_plan_selects_only_measured_concurrency_and_honors_requested_slices(tmp_path):
    rules = site_plan_rules(shard_path=tmp_path / 'none', config_path=tmp_path / 'none')
    workload = {'description': 'fixture', 'independent_units': 12, 'max_workers': 12}
    profile = measured_fixture(tmp_path, [(1, 3.6, 20), (2, 6, 50), (3, 9, 80)], unit_seconds=1000)
    plan = select_plan(profile, workload, 4, rules)
    assert plan['workers'] == 3 and plan['gres_shards'] == 4
    assert plan['bottleneck'] == 'gpu_saturated'
    with pytest.raises(ValueError, match='at least 2 GPU slices'):
        select_plan(profile, workload, 1, rules)
    with pytest.raises(ValueError, match='requires 3 measured worker counts'):
        select_plan(measured_fixture(tmp_path, [(1, 3.6, 80)], unit_seconds=1000), workload, 12, rules)


def test_manual_plan_uses_official_checker_and_real_workload_limits(tmp_path, monkeypatch):
    from gpu import gpu_plan
    path = tmp_path / 'plan.json'
    atomic_json(path, {'gres_shards': 4, 'workers': 2, 'independent_units': 8})
    calls = []
    def execute(command, **kwargs):
        calls.append(command)
        return SimpleNamespace(stdout='gpu_plan:v1 fixture', stderr='')
    jobs = SlurmJobs(tmp_path, tmp_path, execute=execute)
    monkeypatch.setattr(gpu_plan.shutil, 'which', lambda _: 'test-checker')
    assert official_plan_comment(path, jobs=jobs, slices=4, units=8, max_workers=2) == ('gpu_plan:v1 fixture', 2)
    assert calls == [['test-checker', 'comment', str(path.resolve())]]
    with pytest.raises(ValueError, match='must match'):
        official_plan_comment(path, jobs=jobs, slices=4, units=8, max_workers=1)


def test_ambiguous_submit_is_durable_and_never_retried(tmp_path):
    calls = []
    def execute(command, **kwargs):
        calls.append(command)
        raise subprocess.TimeoutExpired(command, 20)
    jobs = SlurmJobs(tmp_path, tmp_path, execute=execute)
    receipt = tmp_path / 'production_job.json'
    with pytest.raises(subprocess.TimeoutExpired):
        jobs.submit_recorded(['sbatch', 'fixture'], {}, receipt)
    assert read_json(receipt)['state'] == 'submission_unknown'
    with pytest.raises(RuntimeError, match='already recorded'):
        jobs.submit_recorded(['sbatch', 'fixture'], {}, receipt)
    assert len(calls) == 1


def test_cancel_rejects_foreign_job(tmp_path):
    calls = []
    def execute(command, **kwargs):
        calls.append(command)
        return SimpleNamespace(stdout='UserId=someone-else(999) JobState=RUNNING')
    jobs = SlurmJobs(tmp_path, tmp_path, execute=execute)
    with pytest.raises(ValueError, match='ownership'):
        jobs.cancel_job('42')
    assert not any(command[0] == 'scancel' for command in calls)


def test_gpu_sources_invalidate_api_and_profile_identity(tmp_path):
    (tmp_path / 'gpu').mkdir()
    path = tmp_path / 'gpu/gpu_plan.py'
    path.write_text('before')
    previous = source_fingerprint(tmp_path)
    path.write_text('after')
    assert source_fingerprint(tmp_path) != previous
    previous = source_fingerprint(tmp_path)
    (tmp_path / 'requirements-learning.txt').write_text('optuna==4.5.0')
    assert source_fingerprint(tmp_path) != previous


def test_profile_fingerprint_ignores_presentation_but_tracks_stage_execution(tmp_path):
    from gpu.gpu_plan import workload_source_fingerprint
    def write(name, value):
        path = tmp_path / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(value)
    optimize = {'identity': {'stage': 'optimize'}}
    train = {'identity': {'stage': 'train'}}
    write('interface/dashboard/dashboard_static/app.js', 'before')
    api_before = source_fingerprint(tmp_path)
    search_before = workload_source_fingerprint(tmp_path, optimize)
    write('interface/dashboard/dashboard_static/app.js', 'after')
    write('HOW_TO_USE.md', 'new instructions')
    assert source_fingerprint(tmp_path) != api_before
    assert workload_source_fingerprint(tmp_path, optimize) == search_before
    train_before = workload_source_fingerprint(tmp_path, train)
    write('autonomous/behavior_cloning/p3_train.py', 'training changed')
    assert workload_source_fingerprint(tmp_path, train) != train_before
    assert workload_source_fingerprint(tmp_path, optimize) == search_before
    search_before = workload_source_fingerprint(tmp_path, optimize)
    train_before = workload_source_fingerprint(tmp_path, train)
    write('autonomous/behavior_cloning/batch_flight.py', 'batch execution changed')
    assert workload_source_fingerprint(tmp_path, optimize) != search_before
    assert workload_source_fingerprint(tmp_path, train) == train_before
    search_before = workload_source_fingerprint(tmp_path, optimize)
    write('autonomous/environment/inspection_environment.py', 'physics changed')
    assert workload_source_fingerprint(tmp_path, optimize) != search_before
    # Region checks and the Live flights they compose: their rules, request composition and recorded checks.
    validate = {'identity': {'stage': 'validate'}}
    for name in ('autonomous/behavior_cloning/p5_region_checks.py', 'interface/learning_requests.py',
                 'interface/learning_results.py'):
        validate_before = workload_source_fingerprint(tmp_path, validate)
        write(name, 'region check execution changed')
        assert workload_source_fingerprint(tmp_path, validate) != validate_before


def test_profile_reuses_measurements_after_independent_checks_and_native_ui_edits(tmp_path):
    from gpu.gpu_plan import workload_source_fingerprint

    optimize = {'identity': {'stage': 'optimize'}}
    ppo = {'identity': {'stage': 'ppo'}}
    for name in ('autonomous/evaluation/coverage_validation.py', 'interface/isaac/isaac_flight_controls.py',
                 'interface/isaac/isaac_ppo_training.py', 'interface/flight_tasks.py'):
        path = tmp_path / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text('before')
    before = workload_source_fingerprint(tmp_path, optimize)
    ppo_before = workload_source_fingerprint(tmp_path, ppo)
    for name in ('autonomous/evaluation/coverage_validation.py', 'interface/isaac/isaac_flight_controls.py',
                 'interface/flight_tasks.py'):
        (tmp_path / name).write_text('presentation or independent validation changed')
    assert workload_source_fingerprint(tmp_path, optimize) == before
    assert workload_source_fingerprint(tmp_path, ppo) == ppo_before
    (tmp_path / 'interface/isaac/isaac_ppo_training.py').write_text('PPO execution changed')
    assert workload_source_fingerprint(tmp_path, optimize) == before
    assert workload_source_fingerprint(tmp_path, ppo) != ppo_before
    for name in ('autonomous/environment/flight_loop.py', 'autonomous/evaluation/recorder.py',
                 'autonomous/evaluation/artifact_io.py'):
        path = tmp_path / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text('execution or output contract changed')
        after = workload_source_fingerprint(tmp_path, optimize)
        assert after != before
        before = after


def test_profile_tracks_only_the_runtime_components_used_by_its_measurement(tmp_path):
    from gpu.gpu_plan import workload_source_fingerprint

    path = tmp_path / 'interface/runtime_assets.json'
    path.parent.mkdir()
    manifest = {'schema': 'jwst-runtime-dependencies-v1', 'snapshot': 'original', 'root': '/old-snapshot',
                'group1_baseline_sha256': 'a' * 64,
                'entries': {'jwst': 'group1/mesh.usd', 'solar': 'solar', 'group2_model': 'group2/model.pt'},
                'files': [{'path': 'group1/mesh.usd', 'component': 'group1', 'sha256': 'b' * 64},
                          {'path': 'solar/kernel.bsp', 'component': 'solar', 'sha256': 'c' * 64},
                          {'path': 'group2/model.pt', 'component': 'group2', 'sha256': 'd' * 64}]}
    config = {'scene': 'group1', 'group1_scene_mode': 'jwst', 'capture': {'enabled': False}}
    workloads = {
        'scripted': {'kind': 'simulation', 'config': config},
        'bc': {'kind': 'simulation', 'config': config, 'identity': {'stage': 'optimize'}},
        'solar': {'kind': 'simulation', 'config': {**config, 'group1_scene_mode': 'solar'}},
        'ppo_solar': {'kind': 'ppo_training', 'identity': {'stage': 'ppo'},
                      'training': {'run_config': {**config, 'group1_scene_mode': 'solar'}}},
        'train': {'kind': 'training', 'identity': {'stage': 'train'}},
        'simple': {'kind': 'simulation', 'config': {'scene': 'simple'}},
    }

    def identities():
        path.write_text(json.dumps(manifest))
        return {name: workload_source_fingerprint(tmp_path, workload) for name, workload in workloads.items()}

    initial = identities()
    # An unrelated perception update can change both the snapshot's name and Group 2 layout/content.
    manifest.update(snapshot='with-new-perception', root='/another-snapshot')
    manifest['files'][2].update(path='group2/model_v2.pt', sha256='e' * 64)
    manifest['entries']['group2_model'] = 'group2/model_v2.pt'
    assert identities() == initial
    manifest['files'][1]['sha256'] = 'f' * 64
    solar_changed = identities()
    assert {name for name in workloads if solar_changed[name] != initial[name]} == {'solar', 'ppo_solar'}
    manifest['files'][0]['sha256'] = '0' * 64
    scene_changed = identities()
    assert {name for name in workloads if scene_changed[name] != solar_changed[name]} == {
        'scripted', 'bc', 'solar', 'ppo_solar'}
    # Resource evidence follows the actual loader implementation as well as declared asset bytes.
    (tmp_path / 'interface/runtime_assets.py').write_text('changed dependency loading')
    loader_changed = identities()
    assert all(loader_changed[name] != scene_changed[name] for name in workloads)


def test_workload_identity_uses_current_stage_settings_and_resources(tmp_path, monkeypatch):
    from copy import deepcopy
    from autonomous.behavior_cloning import workflow
    from interface.learning_requests import validate_learning_settings
    from gpu import gpu_plan
    monkeypatch.setattr(gpu_plan.shutil, 'which', lambda _: None)
    options = validate_learning_settings({'trials': 2, 'steps': 6000})
    def identity(settings, stage='optimize', inputs=None, slices=4):
        workload = workflow.describe_learning_workload({'settings': settings, 'inputs': inputs or {}}, stage=stage)
        return gpu_plan.workload_identity(tmp_path, workload, {'revision': 'fixture'}, slices)
    before = identity(options)
    unrelated = {**options, 'epochs': 150, 'training_trials': 16, 'episodes': 44, 'wall_minutes': 360}
    assert identity(unrelated) == before
    for key, value in [('steps', 8000), ('trials', 3), ('scenarios', ['nominal']), ('seed', 42)]:
        assert identity({**options, key: value}) != before
    assert identity(options, slices=8) != before
    # Direct frozen study identity also protects bounds independently of UI control representation.
    task = {'settings': options, 'inputs': {}}
    workload = workflow.describe_learning_workload(task, stage='optimize')
    changed_workload = deepcopy(workload)
    changed_workload['identity']['study']['space'] = {'fixture': [5, 7]}
    assert gpu_plan.workload_identity(tmp_path, changed_workload, {'revision': 'fixture'}, 4) != before
    workload['description'] = 'New presentation text'
    assert gpu_plan.workload_identity(tmp_path, workload, {'revision': 'fixture'}, 4) == before
    # Another account changing the shared policy document cannot invalidate this user's measurements.
    assert gpu_plan.workload_identity(tmp_path, workload, {'revision': 'other-account-update'}, 4) == before
    effective_limits = {'revision': 'fixture', 'available': True,
                        'partitions': {'batch': {'max_slices_per_job': 12}},
                        'limits': {'max_concurrent_slices': {'user': 12}}}
    policy_before = gpu_plan.workload_identity(tmp_path, workload, effective_limits, 4)
    assert gpu_plan.workload_identity(tmp_path, workload, {**effective_limits, 'revision': 'new'}, 4) == policy_before
    changed_limits = deepcopy(effective_limits)
    changed_limits['partitions']['batch']['max_slices_per_job'] = 8
    assert gpu_plan.workload_identity(tmp_path, workload, changed_limits, 4) != policy_before
    dataset = {'kind': 'dataset', 'path': str(tmp_path), 'metadata_sha256': {'manifest.json': 'fixture'}}
    monkeypatch.setattr(workflow, 'verify_reference', lambda reference: Path(reference['path']))
    training_before = identity(options, 'train', {'dataset': dataset})
    assert identity({**options, 'trials': 50, 'steps': 12000}, 'train', {'dataset': dataset}) == training_before
    assert identity({**options, 'epochs': 150}, 'train', {'dataset': dataset}) != training_before
    changed_dataset = {**dataset, 'metadata_sha256': {'manifest.json': 'changed'}}
    assert identity(options, 'train', {'dataset': changed_dataset}) != training_before


def test_parallel_recording_merge_preserves_csv_and_json_offsets(tmp_path):
    from tests.helpers import recorder, row
    sources = []
    for index in range(2):
        source = tmp_path / str(index)
        source.mkdir()
        rec = recorder(source)
        rec.begin_episode()
        rec.append(row(step=1, seed=index + 7))
        rec.end_episode()
        rec.finish()
        sources.append(source)
    output = tmp_path / 'merged'
    merge_episode_recordings(sources, output)
    status = read_json(output / 'status.json')
    assert status['saved_rows'] == 2
    with (output / 'telemetry.jsonl').open(encoding='utf-8') as file:
        for episode, offset in status['episode_offsets'].items():
            file.seek(offset)
            assert json.loads(file.readline())['episode_id'] == int(episode)
    with (output / 'telemetry.csv').open(newline='') as file:
        rows = list(csv.DictReader(file))
    for index, source in enumerate(sources):
        with (source / 'telemetry.csv').open(newline='') as file:
            original = next(csv.DictReader(file))
        assert {**original, 'episode_id': str(index + 1)} == rows[index]


@pytest.mark.parametrize('fail_second', [False, True])
def test_coordinator_passes_artifacts_between_stages_and_retains_prior_success(tmp_path, monkeypatch, fail_second):
    from launchers import run_gpu_task as launcher
    task = tmp_path / 'task'
    gpu = task / 'gpu'
    gpu.mkdir(parents=True)
    atomic_json(task / 'request.json', {'stages': ['optimize', 'train'], 'settings': {'wall_time_override': False},
                                      'inputs': {}, 'time_budget': {'wall_minutes': 100}})
    atomic_json(gpu / 'request.json', {'kind': 'learning', 'root': str(tmp_path), 'project': str(tmp_path),
        'slices': 4, 'minutes': 100, 'request_path': str(task / 'request.json')})
    described, submitted, stage_requests = [], [], []

    class Scheduler:
        """A deterministic scheduler fixture that publishes a worker receipt only after simulated execution."""
        def __init__(self, root, project):
            self.project = Path(project)
        def job_command(self, name, **kwargs):
            return [name, *map(str, kwargs['arguments'])]
        def submit_recorded(self, command, environment, receipt):
            payload = read_json(command[-1])
            submitted.append(payload)
            stage_requests.append(read_json(payload['request_path']))
            stage = payload['stage']
            atomic_json(Path(command[-1]).parent / 'worker_receipt.json', {'state': 'completed', 'elapsed_seconds': 2})
            atomic_json(task / 'progress.json', {'state': 'completed', 'completed_stages': [stage],
                'artifacts': {'teacher' if stage == 'optimize' else 'model': {'path': stage}},
                'stage_artifacts': {stage: {'teacher' if stage == 'optimize' else 'model': {'path': stage}}}})
            return str(len(submitted))
        def query_job(self, job_id):
            return 'FAILED' if fail_second and job_id == '2' else 'COMPLETED'
        def cancel_job(self, job_id):
            pytest.fail('No active child should remain after terminal accounting')

    def describe(request, *, stage, inputs):
        described.append((stage, dict(inputs)))
        return {}
    monkeypatch.setattr(launcher, 'SlurmJobs', Scheduler)
    monkeypatch.setattr(launcher, 'check_learning_dependencies', lambda stages, **kwargs: {'test_only': True})
    monkeypatch.setattr(launcher, 'describe_workload', describe)
    monkeypatch.setattr(launcher.signal, 'signal', lambda *args: None)
    monkeypatch.setattr(launcher, 'prepare_plan', lambda *args, **kwargs:
                        {'expected_seconds': 100, 'workers': 2, 'comment': 'fixture', 'path': 'fixture'})
    if fail_second:
        with pytest.raises(RuntimeError, match='FAILED'):
            launcher.coordinate(gpu / 'request.json')
    else:
        launcher.coordinate(gpu / 'request.json')
    assert described[1][1]['teacher']['path'] == 'optimize'
    assert stage_requests[0]['prior_workflow_progress'] == {}
    assert stage_requests[1]['prior_workflow_progress'] == {
        'completed_stages': ['optimize'], 'artifacts': {'teacher': {'path': 'optimize'}},
        'stage_timings': {'optimize': {'elapsed_seconds': 2}},
        'stage_artifacts': {'optimize': {'teacher': {'path': 'optimize'}}}}
    assert stage_requests[1]['stages'] == ['train']
    result = read_json(task / 'progress.json')
    assert result['completed_stages'] == (['optimize'] if fail_second else ['optimize', 'train'])
    assert result['artifacts']['teacher']['path'] == 'optimize'
    assert result['stage_artifacts']['optimize']['teacher']['path'] == 'optimize'
    if not fail_second:
        assert result['stage_artifacts']['train']['model']['path'] == 'train'
    assert read_json(gpu / 'status.json')['state'] == ('failed' if fail_second else 'completed')


@pytest.mark.parametrize('earlier', ['running', 'completed', 'cancelled'])
def test_requeued_coordinator_continues_in_its_stage_folder(tmp_path, monkeypatch, earlier):
    """A coordinator restarted by Slurm finds the stage folder of its earlier attempt and continues there.

    A still-running or completed stage job is re-attached to instead of a second worker; a job that ended without
    success is submitted again as an explicit resume of the stage's committed checkpoints (jwst-ws, 2026-11-03).
    """
    from launchers import run_gpu_task as launcher
    task = tmp_path / 'task'
    gpu = task / 'gpu'
    stage_folder = gpu / 'optimize'
    stage_folder.mkdir(parents=True)
    atomic_json(task / 'request.json', {'stages': ['optimize'], 'settings': {'wall_time_override': False},
                                      'inputs': {}, 'time_budget': {'wall_minutes': 100}})
    atomic_json(gpu / 'request.json', {'kind': 'learning', 'root': str(tmp_path), 'project': str(tmp_path),
        'slices': 4, 'minutes': 100, 'request_path': str(task / 'request.json')})
    done = {'state': 'completed', 'completed_stages': ['optimize'], 'artifacts': {'teacher': {'path': 'optimize'}},
            'stage_artifacts': {'optimize': {'teacher': {'path': 'optimize'}}}}
    # The earlier attempt recorded its measurement and stage jobs; a completed one also left its receipt and progress.
    atomic_json(stage_folder / 'measurement_job.json', {'state': 'queued', 'job_id': '40'})
    atomic_json(stage_folder / 'production_job.json', {'state': 'queued', 'job_id': '41', 'command': ['sbatch'], 'created_at': 1.0})
    if earlier == 'completed':
        atomic_json(stage_folder / 'worker_receipt.json', {'state': 'completed', 'elapsed_seconds': 7})
        atomic_json(task / 'progress.json', done)
    submitted, queried, stage_requests = [], [], []

    class Scheduler:
        """A scheduler fixture whose earlier stage job 41 is running, completed or cancelled when the coordinator restarts."""
        def __init__(self, root, project):
            self.project = Path(project)
        def job_command(self, name, **kwargs):
            return [name, *map(str, kwargs['arguments'])]
        def submit_recorded(self, command, environment, receipt):
            assert not Path(receipt).exists(), 'the earlier attempt record must be moved aside before a new submission'
            payload = read_json(command[-1])
            submitted.append(payload)
            stage_requests.append(read_json(payload['request_path']))
            atomic_json(stage_folder / 'worker_receipt.json', {'state': 'completed', 'elapsed_seconds': 3})
            atomic_json(task / 'progress.json', done)
            atomic_json(Path(receipt), {'state': 'queued', 'job_id': '42'})
            return '42'
        def query_job(self, job_id):
            queried.append(job_id)
            if job_id == '41' and earlier == 'running':
                if queried.count('41') < 2:
                    return 'RUNNING'
                # The earlier worker finishes while the restarted coordinator waits for it.
                atomic_json(stage_folder / 'worker_receipt.json', {'state': 'completed', 'elapsed_seconds': 7})
                atomic_json(task / 'progress.json', done)
                return 'COMPLETED'
            if job_id == '41' and earlier == 'cancelled':
                return 'CANCELLED'
            return 'COMPLETED'
        def cancel_job(self, job_id):
            pytest.fail('No active child should remain after terminal accounting')

    monkeypatch.setattr(launcher, 'SlurmJobs', Scheduler)
    monkeypatch.setattr(launcher, 'check_learning_dependencies', lambda stages, **kwargs: {'test_only': True})
    monkeypatch.setattr(launcher, 'describe_workload', lambda request, *, stage, inputs: {})
    monkeypatch.setattr(launcher.signal, 'signal', lambda *args: None)
    monkeypatch.setattr(launcher.time, 'sleep', lambda seconds: None)
    monkeypatch.setattr(launcher, 'prepare_plan', lambda *args, **kwargs:
                        {'expected_seconds': 100, 'workers': 2, 'comment': 'fixture', 'path': 'fixture'})
    launcher.coordinate(gpu / 'request.json')
    status = read_json(gpu / 'status.json')
    assert status['state'] == 'completed'
    if earlier == 'cancelled':
        assert [payload['stage'] for payload in submitted] == ['optimize']
        assert stage_requests[0]['resume'] is True
        assert (stage_folder / 'production_job_41.json').is_file()
        assert (stage_folder / 'measurement_job_41.json').is_file()
        assert read_json(stage_folder / 'production_job.json')['job_id'] == '42'
        assert status['stages'] == [{'stage': 'optimize', 'job_id': '42', 'elapsed_seconds': 3}]
    else:
        assert submitted == []
        assert status['reattached'] is True
        assert status['stages'] == [{'stage': 'optimize', 'job_id': '41', 'elapsed_seconds': 7}]
    assert read_json(task / 'progress.json')['completed_stages'] == ['optimize']


@pytest.mark.parametrize('invalid', [None, 'expired', 'changed_evidence'])
def test_profile_reuse_preserves_measurement_time_and_remeasures_invalid_evidence(tmp_path, monkeypatch, invalid):
    from gpu import gpu_plan as module
    workload = {'description': 'fixture', 'independent_units': 1, 'max_workers': 1}
    rules = site_plan_rules(shard_path=tmp_path / 'none', config_path=tmp_path / 'none')
    cache = tmp_path / 'tester/gpu/profiles/fixture'
    previous = cache / 'old'
    previous.mkdir(parents=True)
    samples = previous / 'samples.json'
    atomic_json(samples, {'test_only': True})
    profile = measured_fixture(previous, [(1, 36, 80)])
    profile.update(schema=module.PROFILE_SCHEMA, identity='fixture', measured_at=1 if invalid == 'expired' else 99990,
                   evidence_path=str(previous / 'profile.json'))
    profile['points'][0].update(samples_path=str(samples), samples_sha256=hashlib.sha256(samples.read_bytes()).hexdigest())
    atomic_json(previous / 'profile.json', profile)
    if invalid == 'changed_evidence':
        atomic_json(samples, {'test_only': 'changed'})
    calls = []
    class Scheduler:
        project, root = tmp_path, tmp_path
        def limits(self):
            return {}
        def job_command(self, *args, **kwargs):
            return kwargs['arguments']
        def submit_recorded(self, command, env, path):
            calls.append(command)
            measured = Path(command[1]).parent
            atomic_json(measured / 'samples.json', {'test_only': True})
            point = {**profile['points'][0], 'samples_path': str(measured / 'samples.json')}
            atomic_json(measured / 'profile.json', {**profile, 'measured_at': 100000,
                        'points': [point],
                        'evidence_path': str(measured / 'profile.json')})
            return '123'
    monkeypatch.setattr(module, 'SCRATCH_ROOT', tmp_path)
    monkeypatch.setattr(module, 'current_user', lambda: 'tester')
    monkeypatch.setattr(module, 'workload_identity', lambda *args: 'fixture')
    monkeypatch.setattr(module, 'site_plan_rules', lambda: rules)
    monkeypatch.setattr(module.time, 'time', lambda: 100000)
    monkeypatch.setattr(module, 'official_plan_comment', lambda *args, **kwargs: ('gpu_plan:v1 fixture', 1))
    updates = []
    result = module.prepare_plan(workload, {'slices': 4}, tmp_path / 'task', Scheduler(),
                                 update=lambda **kwargs: updates.append(kwargs), wait_job=lambda *args, **kwargs: None)
    assert bool(calls) == bool(invalid)
    assert updates[-1]['measurement_reused'] == (invalid is None)
    assert read_json(result['path'])['measured_at'] == (100000 if invalid else 99990)
    assert read_json(previous / 'profile.json')['measured_at'] == profile['measured_at']


@pytest.mark.parametrize('workers', [1, 4])
def test_measurement_uses_official_active_window_utilization_not_device_snapshot_or_idle_tail(
        tmp_path, monkeypatch, workers):
    from gpu import gpu_plan as module
    clock = [0.0]
    monkeypatch.setattr(module.time, 'monotonic', lambda: clock[0])
    monkeypatch.setattr(module.time, 'sleep', lambda seconds: clock.__setitem__(0, clock[0] + seconds))
    monkeypatch.setattr(module.shutil, 'which', lambda _: 'official-probe')
    monkeypatch.setattr(module, '_process_children', lambda pid: {pid})
    monkeypatch.setattr(module, '_resident_memory_mib', lambda pids: 500)
    monkeypatch.setattr(module, '_gpu_sample', lambda: {'gpu_uuid': 'fixture', 'util_pct': 1,
                                                     'process_memory_mib': {123: 3000}})
    class Process:
        pid = 123
        returncode = None
        def __init__(self, command, **kwargs):
            self.probe = command[0] == 'official-probe'
            self.path = Path(command[-1]) if self.probe else None
            if not self.probe:
                assert kwargs['env']['JWST_GPU_WORKERS'] == '1'
        def poll(self):
            if clock[0] >= (120 if self.probe else 66):
                self.returncode = 0
            return self.returncode
        def wait(self, **kwargs):
            if self.probe:
                atomic_json(self.path.with_suffix('.samples.json'), {'rows': [
                    {'mono': tick, 'sm_pct': util} for tick, util in [(59, 0), (61, 70), (62, 80), (64, 90), (100, 0)]]})
                clock[0] = max(clock[0], 120)
            self.returncode = 0
            return 0
    def command(workload, output):
        assert workload['training_memory_workers'] == workers
        atomic_json(output / 'unit.json', {'estimated_full_unit_seconds': 70})
        return ['real-workload-fixture']
    monkeypatch.setattr(module.subprocess, 'Popen', Process)
    result = module.measure_point(tmp_path / 'point', workers, {}, run_unit=command, deadline=300)
    assert result['gpu_util_pct'] == 80
    assert result['per_worker_vram_mib'] == 3000
    assert result['per_worker_host_mib'] == 500
    assert result['samples_sha256'] == hashlib.sha256(Path(result['samples_path']).read_bytes()).hexdigest()


@pytest.mark.parametrize('recording', [False, True])
@pytest.mark.parametrize('state,rows,reason,partial', [
    ('completed', 1000, None, False), ('completed', 999, None, False), ('stopped', 1000, None, False),
    ('completed', 395, 'outside_max_range', False), ('completed', 395, 'keepout_violation', False),
    ('completed', 0, 'outside_max_range', False), ('completed', 395, 'timeout', False),
    ('completed', 395, 'outside_max_range', True),
])
def test_native_resource_sample_uses_launcher_output_contract(tmp_path, monkeypatch, recording, state, rows,
                                                            reason, partial):
    """Use the actual launcher/path resolver so nested output cannot masquerade as an unfinished flight."""
    from launchers import run_gpu_task as launcher
    from launchers.run_autonomous import build_parser
    from interface.run_config import defaults
    from interface.isaac.isaac_simulation_adapter import prepare_run_arguments, _configure_output_paths

    clock, outputs = [0.0], []
    monkeypatch.setattr(launcher.time, 'monotonic', lambda: clock[0])
    config = defaults()
    config.update(stream=False, episodes=1)
    workload = {'kind': 'simulation', 'config': config, 'full_steps': 8000,
                'unit_factor': 1, 'recording': recording}

    def native_flight(command, **kwargs):
        """Stand in for Isaac only; resolve project arguments/output using the real runtime contract."""
        args, native_options = build_parser().parse_known_args(command[command.index('--run-config'):])
        assert native_options == ['--livestream', '0', '--viz', 'none']
        args.livestream, args.viz, args.device = 0, 'none', 'cuda:0'
        prepare_run_arguments(args)
        from launchers.run_autonomous import _resolve_flight_device
        _resolve_flight_device(args)
        assert args.device == 'cpu'
        _configure_output_paths(args)
        metrics = Path(args.out_dir)
        assert args.u2_handoff is False
        assert '--u2-handoff-root' not in command and '--u2-context' not in command
        outputs.append(metrics)
        summaries = [{'steps': rows, 'termination_reason': reason,
                      'episode_status': 'completed', 'partial': partial}] if reason else []
        atomic_json(metrics / 'status.json', {'state': state, 'saved_rows': rows, 'summaries': summaries})
        assert bool(args.bc_dataset_dir) == recording
        assert args.max_steps == 1000 and args.episodes == 1
        clock[0] += 35 if rows == 395 else 70
        return subprocess.CompletedProcess(command, 0)

    monkeypatch.setattr(launcher.subprocess, 'run', native_flight)
    if state == 'completed' and (rows == 1000 or (rows == 395 and not partial
                                               and reason in ('outside_max_range', 'keepout_violation'))):
        launcher.run_measurement_unit(workload, tmp_path)
        samples = 1 if rows == 1000 else 2
        assert outputs == [tmp_path / f'sample_{i:03d}/metrics' for i in range(samples)]
        receipt = read_json(tmp_path / 'unit.json')
        assert receipt['samples'] == samples
        expected = 560 if rows == 1000 else 35 * 8000 / 395
        assert receipt['estimated_full_unit_seconds'] == pytest.approx(expected)
        assert all(s['actual_steps'] == rows and s['requested_steps'] == 1000
                   for s in receipt['flight_samples'])
    else:
        with pytest.raises(ValueError, match='requested control steps'):
            launcher.run_measurement_unit(workload, tmp_path)
        assert not (tmp_path / 'unit.json').exists()
    assert workload['config']['episode_length_steps'] == 8000


def test_parallel_demonstration_merge_remains_loadable_and_rejects_modified_shards(tmp_path):
    import numpy as np
    from autonomous.behavior_cloning.p2_dataset import merge_demonstration_batches, load_demonstrations
    from tests.autonomous.behavior_cloning.fixtures import fixture_dataset
    sources = [tmp_path / 'first', tmp_path / 'second']
    for source in sources:
        fixture_dataset(source, episodes=2)
    merged = tmp_path / 'merged'
    merge_demonstration_batches(sources, merged)
    manifest, episodes = load_demonstrations(merged)
    assert [entry['episode'] for entry in episodes] == [1, 2, 3, 4]
    assert len(manifest['parallel_sources']) == 2
    for index, source in enumerate(sources):
        _, original = load_demonstrations(source)
        np.testing.assert_array_equal(episodes[index * 2]['inputs'], original[0]['inputs'])
    entry = read_json(sources[0] / 'manifest.json')['episodes'][0]
    (sources[0] / entry['file']).write_bytes(b'broken fixture')
    with pytest.raises(ValueError, match='hash changed'):
        merge_demonstration_batches(sources, tmp_path / 'rejected')


@pytest.mark.parametrize('variable_budget', [False, True])
def test_native_parallel_cases_preserve_order_and_use_bounded_cache_slots(tmp_path, monkeypatch, variable_budget):
    from dataclasses import replace
    from autonomous.environment.definitions import FreeFlyerConfig
    from threading import Lock
    from interface.isaac.native_flight_runner import NativeFlightRunner
    from autonomous.behavior_cloning.p1_automl_search import example_settings
    from tests.autonomous.behavior_cloning.fixtures import full_budget_cases
    from tests.helpers import recorder, row
    settings = example_settings(scene='simple')
    cases = full_budget_cases(settings['scenarios'])
    if variable_budget:
        cases = [{**case, 'collection': True, 'episode_steps': 12000 + index * 1000}
                 for index, case in enumerate(cases)]
        for case in cases:
            case.pop('base_steps')  # Exercise historical fixed collection plans.
    caches, lock = set(), Lock()
    def execute(command, **kwargs):
        plan = read_json(command[command.index('--flight-experiment') + 1])
        metrics = Path(command[command.index('--out-dir') + 1])
        metrics.mkdir()
        case = plan['scenarios'][0]
        with lock:
            caches.add(kwargs['env']['KIT_PORTABLE_ROOT'])
        config = read_json(command[command.index('--run-config') + 1])
        if variable_budget:
            assert config['episode_length_steps'] == case['episode_steps']
        rec = recorder(metrics, replace(FreeFlyerConfig(), episode_length_steps=config['episode_length_steps']))
        rec.begin_episode()
        rec.append(row(step=1, seed=case['seed']))
        rec.end_episode()
        rec.finish()
        episode = {'scenario': case['name'], 'seed': case['seed'], 'constraints': {'fixture': 0},
                   'objective': 0, 'feasible': True}
        atomic_json(metrics / 'flight_assessment.json', {'schema': 'jwst-flight-assessment-v1', 'plan': plan,
                    'limits': settings['limits'], 'episodes': [episode], 'scenarios': [case]})
    monkeypatch.setenv('JWST_GPU_WORKERS', '2')
    monkeypatch.setenv('KIT_PORTABLE_ROOT', str(tmp_path / 'cache'))
    result = NativeFlightRunner(settings, execute=execute).run(tmp_path / 'trial', {}, cases)
    assert [episode['scenario'] for episode in result['episodes']] == [case['name'] for case in cases]
    assert len(caches) <= 2
    manifest = read_json(tmp_path / 'trial/metrics/manifest.json')
    assert manifest['run_id'] == 'trial'
    assert manifest['arguments']['episodes'] == len(cases)
    if variable_budget:
        assert list(manifest['per_episode_step_budgets'].values()) == [case['episode_steps'] for case in cases]


def test_stopped_headless_batch_does_not_launch_more_episodes(tmp_path, monkeypatch):
    from launchers import run_autonomous as launcher
    from interface.run_config import defaults
    from tests.helpers import recorder, row
    config = defaults()
    config.update(episodes=4, stream=False)
    output = tmp_path / 'metrics'
    started = []
    class Process:
        returncode = None
        def __init__(self, command, **kwargs):
            self.directory = Path(command[command.index('--out-dir') + 1])
            started.append(self.directory)
            atomic_json(output / 'control.json', {'command': 'stop'})
        def wait(self, **kwargs):
            import time
            for _ in range(200):
                if read_json(self.directory / 'control.json', {}).get('command') == 'stop':
                    break
                time.sleep(.01)
            rec = recorder(self.directory)
            rec.begin_episode()
            rec.append(row(step=1))
            rec.end_episode()
            rec.finish()
            self.returncode = 0
            return 0
        def poll(self):
            return self.returncode
    monkeypatch.setattr(launcher.subprocess, 'Popen', Process)
    launcher.run_headless_episodes(config, output, workers=2, run_id='managed-task')
    assert len(started) <= 2
    assert read_json(output / 'status.json')['state'] == 'stopped'
    assert read_json(output / 'manifest.json')['run_id'] == 'managed-task'


def test_dagger_profile_exercises_learner_teacher_recording_and_numerical_retraining(tmp_path, monkeypatch):
    """Both production paths contribute to the estimate; profiling never changes the configured policy."""
    from launchers import run_gpu_task as launcher
    from autonomous.behavior_cloning import p3_train

    clock, commands, trained = [0.0], [], []
    parameters = {'hidden_sizes': [64, 64], 'batch_size': 32, 'learning_rate': .001, 'weight_decay': .0001}
    dataset = tmp_path / 'source_dataset'
    prepared = SimpleNamespace(manifest={'episodes': [{'samples': 1000}]})
    monkeypatch.setattr(launcher.time, 'monotonic', lambda: clock[0])
    monkeypatch.setattr(p3_train, 'PreparedTrainingData',
                        lambda source, seed: prepared if source == str(dataset) and seed == 7 else None)

    def native(command, **kwargs):
        commands.append(command)
        config = read_json(command[command.index('--run-config') + 1])
        assert config['controller'] == 'bc' and config['checkpoint'] == 'learner.pt'
        assert config['episode_length_steps'] == 1000
        assert '--bc-dataset-dir' in command
        assert command[command.index('--bc-dagger-teacher-config') + 1] == 'teacher.json'
        metrics = Path(command[command.index('--out-dir') + 1])
        assert Path(command[command.index('--u2-handoff-root') + 1]) == metrics.parent / 'u2_handoff'
        assert command[command.index('--u2-context') + 1] == 'resource_profile'
        atomic_json(metrics / 'status.json', {'state': 'completed', 'saved_rows': 1000})
        clock[0] += 70

    def numerical(source, output, **kwargs):
        assert source == str(dataset) and kwargs['training_data'] is prepared
        assert kwargs['evaluate_test'] is False and kwargs['epochs'] == 3
        assert kwargs['memory_budget_bytes'] == 4096
        assert {key: kwargs[key] for key in parameters} == parameters
        trained.append(output)
        clock[0] += 10

    monkeypatch.setattr(launcher.subprocess, 'run', native)
    import torch
    from gpu import gpu_limits
    monkeypatch.setattr(torch.cuda, 'get_device_properties', lambda _: SimpleNamespace(total_memory=16384))
    monkeypatch.setattr(gpu_limits, 'awarded_memory_bytes', lambda total, workers: total // workers)
    monkeypatch.setattr(p3_train, 'train_candidate', numerical)
    workload = {'kind': 'simulation', 'recording': True, 'full_steps': 2000, 'unit_factor': 6,
                'training_memory_workers': 4,
                'independent_units': 4, 'identity': {'dagger_rounds': 2},
                'config': {'controller': 'bc', 'checkpoint': 'learner.pt', 'u2_handoff': True},
                'dagger_teacher_config': 'teacher.json',
                'dagger_training': {'dataset': str(dataset), 'seed': 7, 'epochs': 6, 'parameters': parameters}}
    output = tmp_path / 'measurement'
    output.mkdir()
    launcher.run_measurement_unit(workload, output)
    receipt = read_json(output / 'unit.json')
    assert len(commands) == len(trained) == receipt['samples'] == 1
    assert receipt['flight_samples'][0]['actual_steps'] == 1000
    assert receipt['training_samples'][0]['elapsed_seconds'] == 10
    assert receipt['training_samples'][0]['aggregate_row_bound'] == 49000
    assert receipt['estimated_full_unit_seconds'] == pytest.approx(70 * 2 * 6 + 10 * 2 * 2 * 49)


def test_training_profile_uses_sample_concurrency_for_residency_budget(tmp_path, monkeypatch):
    """Both profiled batch extremes use the same per-process memory grant as actual parallel candidates."""
    from launchers import run_gpu_task as launcher
    from autonomous.behavior_cloning import p3_train

    clock, batches = [0.0], []
    prepared = object()
    monkeypatch.setattr(launcher.time, 'monotonic', lambda: clock[0])
    monkeypatch.setattr(p3_train, 'PreparedTrainingData', lambda *args: prepared)

    def numerical(source, output, **kwargs):
        assert kwargs['training_data'] is prepared and kwargs['memory_budget_bytes'] == 4096
        assert kwargs['training_data_device'] == 'auto'
        batches.append(kwargs['batch_size'])
        clock[0] += 35

    import torch
    from gpu import gpu_limits
    monkeypatch.setattr(torch.cuda, 'get_device_properties', lambda _: SimpleNamespace(total_memory=16384))
    monkeypatch.setattr(gpu_limits, 'awarded_memory_bytes', lambda total, workers: total // workers)
    monkeypatch.setattr(p3_train, 'train_candidate', numerical)
    workload = {'kind': 'training', 'dataset': 'fixture', 'seed': 7, 'epochs': 6,
                'training_memory_workers': 4, 'space': {
                    'batch_size': {'choices': [32, 64]}, 'hidden_width': {'choices': [64]},
                    'hidden_layers': {'choices': [2]},
                    'learning_rate': {'value': .001}, 'weight_decay': {'choices': [.0001]}}}
    launcher.run_measurement_unit(workload, tmp_path)
    assert batches == [32, 64]


@pytest.mark.parametrize('batch_kind', ['search', 'flight'])
def test_bc_profile_has_no_hidden_process_assessment(tmp_path, monkeypatch, batch_kind):
    """A GPU workflow measures GPU batches; an independent CPU check has its own task profile."""
    from launchers import run_gpu_task as launcher
    from interface.isaac import bc_search_runner

    clock, calls = [0.], []
    monkeypatch.setattr(launcher.time, 'monotonic', lambda: clock[0])

    def batch(workload, sample):
        calls.append('gpu_batch')
        clock[0] += 70.
        return 4., [{'backend': 'gpu_batch', 'actual_steps': 1000}]

    def process(command, **kwargs):
        pytest.fail('GPU profile must not launch CPU validation')

    monkeypatch.setattr(bc_search_runner, 'measure_search_batch', batch)
    monkeypatch.setattr(bc_search_runner, 'measure_flight_batch', batch)
    monkeypatch.setattr(launcher.subprocess, 'run', process)
    workload = {'kind': 'simulation' if batch_kind == 'search' else 'bc_flight_batch'}
    if batch_kind == 'search':
        workload['bc_search_settings'] = {'fixture': True}
    launcher.run_measurement_unit(workload, tmp_path)
    receipt = read_json(tmp_path / 'unit.json')
    assert calls == ['gpu_batch']
    assert not (tmp_path / 'cpu_assessment').exists()
    assert receipt['estimated_full_unit_seconds'] == pytest.approx(70 * 4)
    assert len(receipt['flight_samples']) == 1 and receipt['sample_elapsed_seconds'] == 70


def test_zero_slices_only_on_cpu_only_partitions(monkeypatch):
    limits = {'available': False, 'partitions': {}}
    validate_resources(limits, partition='cpu', slices=0, minutes=5)
    with pytest.raises(ValueError, match='GPU slices'):
        validate_resources(limits, partition='interactive', slices=0, minutes=5)
    monkeypatch.setenv('JWST_CPU_ONLY_PARTITIONS', 'interactive')
    validate_resources(limits, partition='interactive', slices=0, minutes=5)


def test_coordinator_lane_follows_environment(tmp_path, monkeypatch):
    calls = []
    jobs = SlurmJobs(tmp_path, tmp_path,
                     execute=lambda command, **kwargs: calls.append(command) or SimpleNamespace(stdout='123'))
    monkeypatch.setattr(jobs, 'needs_plan', lambda: True)
    monkeypatch.setattr(jobs, 'validate_request', lambda *args: None)
    monkeypatch.setattr(jobs, 'limits', lambda: {'available': True, 'partitions': {
        'cpu': {'enabled': True, 'max_wall_minutes': 1440}, 'interactive': {'enabled': True, 'max_wall_minutes': 480}}})
    monkeypatch.setenv('JWST_BC_COORDINATOR_PARTITION', 'interactive')
    monkeypatch.setenv('JWST_CPU_ONLY_PARTITIONS', 'interactive')
    jobs.submit_gpu(['sbatch', '--partition=batch'], env={}, record={}, log_path=tmp_path / 'worker.log',
                    slices=4, minutes=20, preparation={'kind': 'flight'})
    assert '--partition=interactive' in calls[0] and '--time=80' in calls[0]
    assert '--signal=B:USR1@60' in calls[0] and not any(value.startswith('--gres') for value in calls[0])


def test_stage_jobs_follow_lane_environment_and_cap(tmp_path, monkeypatch):
    from launchers import run_gpu_task as launcher
    task = tmp_path / 'task'
    gpu = task / 'gpu'
    gpu.mkdir(parents=True)
    atomic_json(task / 'request.json', {'stages': ['train'], 'settings': {'wall_time_override': False},
                                      'inputs': {}, 'time_budget': {'wall_minutes': 100}})
    atomic_json(gpu / 'request.json', {'kind': 'learning', 'root': str(tmp_path), 'project': str(tmp_path),
        'slices': 4, 'minutes': 100, 'request_path': str(task / 'request.json')})
    commands = []

    class Scheduler:
        def __init__(self, root, project):
            self.project = Path(project)
        def job_command(self, name, **kwargs):
            commands.append(kwargs)
            return [name, *map(str, kwargs['arguments'])]
        def submit_recorded(self, command, environment, receipt):
            atomic_json(Path(command[-1]).parent / 'worker_receipt.json', {'state': 'completed', 'elapsed_seconds': 2})
            atomic_json(task / 'progress.json', {'state': 'completed', 'completed_stages': ['train'],
                'artifacts': {'model': {'path': 'train'}}, 'stage_artifacts': {'train': {'model': {'path': 'train'}}}})
            return '1'
        def query_job(self, job_id):
            return 'COMPLETED'

    monkeypatch.setattr(launcher, 'SlurmJobs', Scheduler)
    monkeypatch.setattr(launcher, 'check_learning_dependencies', lambda stages, **kwargs: {'test_only': True})
    monkeypatch.setattr(launcher, 'describe_workload', lambda request, *, stage, inputs: {})
    monkeypatch.setattr(launcher.signal, 'signal', lambda *args: None)
    monkeypatch.setattr(launcher, 'prepare_plan', lambda *args, **kwargs:
                        {'expected_seconds': 36000, 'workers': 1, 'comment': 'fixture', 'path': 'fixture'})
    monkeypatch.setenv('JWST_BC_STAGE_PARTITION', 'interactive')
    monkeypatch.setenv('JWST_BC_STAGE_MAX_MINUTES', '180')
    launcher.coordinate(gpu / 'request.json')
    assert commands[0]['partition'] == 'interactive' and commands[0]['minutes'] == 180
    assert read_json(task / 'gpu_stage_request.json')['time_budget']['wall_minutes'] == 180


@pytest.mark.parametrize('partition,named,accepted', [('cpu', '', True), ('interactive', '', False),
                                                      ('interactive', 'interactive', True)])
def test_coordination_runs_only_in_a_cpu_only_job(tmp_path, monkeypatch, partition, named, accepted):
    from launchers import run_gpu_task as launcher
    calls = []
    monkeypatch.setattr(launcher, 'coordinate', lambda request: calls.append(request))
    monkeypatch.setenv('SLURM_JOB_PARTITION', partition)
    monkeypatch.setenv('JWST_CPU_ONLY_PARTITIONS', named)
    if accepted:
        launcher.main(['coordinate', str(tmp_path / 'request.json')])
        assert calls == [str(tmp_path / 'request.json')]
    else:
        with pytest.raises(SystemExit):
            launcher.main(['coordinate', str(tmp_path / 'request.json')])
        assert calls == []


def test_account_limits_publish_the_user_grants(tmp_path):
    path = tmp_path / 'policy.json'
    grant = {'id': 'grant-fixture', 'pool': 'admin', 'partitions': ['batch', 'long'], 'slices': 32}
    atomic_json(path, {'revision': 'fixture', 'accounts': {'autonomous': {'users': {
        'tester': {'policy': {'partitions': {'long': {'enabled': True}}, 'limits': {}}, 'grants': [grant, 'junk']},
        'other': {'policy': {'partitions': {'long': {'enabled': True}}, 'limits': {}}}}}}})
    assert account_limits('tester', path=path)['grants'] == [grant]
    assert account_limits('other', path=path)['grants'] == []


def test_granted_pool_requests_follow_the_published_grant():
    limits = {'available': True,
              'partitions': {'long': {'enabled': True, 'max_slices_per_job': 12, 'max_wall_minutes': 40320},
                             'interactive': {'enabled': True, 'max_slices_per_job': 12, 'max_wall_minutes': 480}},
              'limits': {'max_concurrent_slices': {'user': 12}},
              'grants': [{'pool': 'admin', 'partitions': ['batch', 'long'], 'slices': 32}]}
    validate_resources(limits, partition='long', slices=32, minutes=4000, pool='admin')
    validate_resources(limits, partition='long', slices=6, minutes=4000, pool='user')
    with pytest.raises(ValueError, match='admin grant allows at most 32'):
        validate_resources(limits, partition='long', slices=33, minutes=4000, pool='admin')
    with pytest.raises(ValueError, match='No published grant'):
        validate_resources(limits, partition='interactive', slices=32, minutes=400, pool='admin')
    with pytest.raises(ValueError, match='allows at most 12 GPU slices'):
        validate_resources(limits, partition='long', slices=32, minutes=4000)
    with pytest.raises(ValueError, match='allows at most 40320 minutes'):
        validate_resources(limits, partition='long', slices=32, minutes=40321, pool='admin')


def test_job_command_names_the_granted_pool_in_gres(tmp_path, monkeypatch):
    jobs = SlurmJobs(tmp_path, tmp_path, execute=lambda command, **kwargs: SimpleNamespace(stdout='123'))
    monkeypatch.setattr(jobs, 'limits', lambda: {'available': True, 'limits': {},
        'partitions': {'long': {'enabled': True, 'max_slices_per_job': 12, 'max_wall_minutes': 40320}},
        'grants': [{'pool': 'admin', 'partitions': ['batch', 'long'], 'slices': 32}]})
    shared = jobs.job_command('jwst-train', partition='long', slices=6, minutes=100, log_path=tmp_path / 'w.log',
                              script=tmp_path / 'run_gpu.sh')
    assert '--gres=shard:6' in shared and '--signal=USR1@60' in shared
    pooled = jobs.job_command('jwst-dagger', partition='long', slices=32, minutes=7000, log_path=tmp_path / 'w.log',
                              script=tmp_path / 'run_gpu.sh', pool='admin')
    assert '--gres=shard:admin:32' in pooled and '--partition=long' in pooled and '--time=7000' in pooled
    with pytest.raises(ValueError, match='allows at most 12 GPU slices'):
        jobs.job_command('jwst-dagger', partition='long', slices=32, minutes=7000, log_path=tmp_path / 'w.log',
                         script=tmp_path / 'run_gpu.sh')


def test_job_command_carries_the_operator_note_in_extra(tmp_path, monkeypatch):
    """JWST_JOB_NOTE rides along as the job's Extra field for whoever reads the record; unset, nothing is added."""
    jobs = SlurmJobs(tmp_path, tmp_path, execute=lambda command, **kwargs: SimpleNamespace(stdout='123'))
    monkeypatch.setattr(jobs, 'limits', lambda: {'available': True, 'limits': {},
        'partitions': {'long': {'enabled': True, 'max_slices_per_job': 12, 'max_wall_minutes': 40320}}})
    monkeypatch.delenv('JWST_JOB_NOTE', raising=False)
    plain = jobs.job_command('jwst-train', partition='long', slices=6, minutes=100, log_path=tmp_path / 'w.log',
                             script=tmp_path / 'run_gpu.sh')
    assert not any(argument.startswith('--extra=') for argument in plain)
    monkeypatch.setenv('JWST_JOB_NOTE', ' Group 3 production job: read AGENT_LOG.md before acting. ')
    noted = jobs.job_command('jwst-train', partition='long', slices=6, minutes=100, log_path=tmp_path / 'w.log',
                             script=tmp_path / 'run_gpu.sh', comment='plan')
    note = '--extra=Group 3 production job: read AGENT_LOG.md before acting.'
    assert note in noted and noted.index(note) < noted.index(str(tmp_path / 'run_gpu.sh'))
    assert noted[:len(plain)] == plain + ['--comment=plan'] or '--comment=plan' in noted


def test_job_command_carries_the_operator_qos(tmp_path, monkeypatch):
    """JWST_JOB_QOS chooses the QOS a job is submitted under (--qos); unset, the partition's default QOS applies."""
    jobs = SlurmJobs(tmp_path, tmp_path, execute=lambda command, **kwargs: SimpleNamespace(stdout='123'))
    monkeypatch.setattr(jobs, 'limits', lambda: {'available': True, 'limits': {},
        'partitions': {'long': {'enabled': True, 'max_slices_per_job': 12, 'max_wall_minutes': 40320}}})
    monkeypatch.delenv('JWST_JOB_QOS', raising=False)
    plain = jobs.job_command('jwst-train', partition='long', slices=6, minutes=100, log_path=tmp_path / 'w.log',
                             script=tmp_path / 'run_gpu.sh')
    assert not any(argument.startswith('--qos=') for argument in plain)
    monkeypatch.setenv('JWST_JOB_QOS', ' interactive ')
    chosen = jobs.job_command('jwst-train', partition='long', slices=6, minutes=100, log_path=tmp_path / 'w.log',
                              script=tmp_path / 'run_gpu.sh')
    assert chosen.count('--qos=interactive') == 1
    assert chosen.index('--qos=interactive') < chosen.index(str(tmp_path / 'run_gpu.sh')), "an sbatch option, before the script"
    assert [argument for argument in chosen if argument != '--qos=interactive'] == plain, "nothing else changes"


def test_admin_stages_take_the_granted_lane_without_the_cap(tmp_path, monkeypatch):
    from launchers import run_gpu_task as launcher
    task = tmp_path / 'task'
    gpu = task / 'gpu'
    gpu.mkdir(parents=True)
    atomic_json(task / 'request.json', {'stages': ['train'], 'settings': {'wall_time_override': False},
                                      'inputs': {}, 'time_budget': {'wall_minutes': 100}})
    atomic_json(gpu / 'request.json', {'kind': 'learning', 'root': str(tmp_path), 'project': str(tmp_path),
        'slices': 6, 'minutes': 100, 'request_path': str(task / 'request.json')})
    commands, planned = [], []

    class Scheduler:
        def __init__(self, root, project):
            self.project = Path(project)
        def job_command(self, name, **kwargs):
            commands.append(kwargs)
            return [name, *map(str, kwargs['arguments'])]
        def submit_recorded(self, command, environment, receipt):
            atomic_json(Path(command[-1]).parent / 'worker_receipt.json', {'state': 'completed', 'elapsed_seconds': 2})
            atomic_json(task / 'progress.json', {'state': 'completed', 'completed_stages': ['train'],
                'artifacts': {'model': {'path': 'train'}}, 'stage_artifacts': {'train': {'model': {'path': 'train'}}}})
            return '1'
        def query_job(self, job_id):
            return 'COMPLETED'

    def fake_plan(workload, request, folder, jobs, **kwargs):
        planned.append(request)
        return {'expected_seconds': 240000, 'workers': 1, 'comment': 'fixture', 'path': 'fixture'}

    monkeypatch.setattr(launcher, 'SlurmJobs', Scheduler)
    monkeypatch.setattr(launcher, 'check_learning_dependencies', lambda stages, **kwargs: {'test_only': True})
    monkeypatch.setattr(launcher, 'describe_workload', lambda request, *, stage, inputs: {})
    monkeypatch.setattr(launcher.signal, 'signal', lambda *args: None)
    monkeypatch.setattr(launcher, 'prepare_plan', fake_plan)
    monkeypatch.setenv('JWST_BC_STAGE_PARTITION', 'interactive')
    monkeypatch.setenv('JWST_BC_STAGE_MAX_MINUTES', '420')
    monkeypatch.setenv('JWST_BC_ADMIN_STAGES', 'dagger, train')
    launcher.coordinate(gpu / 'request.json')
    assert commands[0]['partition'] == 'long' and commands[0]['pool'] == 'admin' and commands[0]['slices'] == 32
    assert commands[0]['minutes'] == 7010   # 240000 s * 1.75 + 600 s, in minutes; the interactive cap does not apply
    assert planned[0]['pool'] == 'admin' and planned[0]['pool_slices'] == 32 and planned[0]['slices'] == 6
    assert read_json(gpu / 'train/worker_request.json')['pool'] == 'admin'
    assert read_json(task / 'gpu_stage_request.json')['time_budget']['wall_minutes'] == 7010


def test_prepare_plan_measures_on_the_shared_card_and_plans_for_the_granted_pool(tmp_path, monkeypatch):
    from gpu import gpu_plan as module
    workload = {'description': 'fixture', 'independent_units': 1, 'max_workers': 1}
    rules = site_plan_rules(shard_path=tmp_path / 'none', config_path=tmp_path / 'none')
    cache = tmp_path / 'tester/gpu/profiles/fixture'
    previous = cache / 'old'
    previous.mkdir(parents=True)
    samples = previous / 'samples.json'
    atomic_json(samples, {'test_only': True})
    profile = measured_fixture(previous, [(1, 36, 80)])
    profile.update(schema=module.PROFILE_SCHEMA, identity='fixture', measured_at=99990,
                   evidence_path=str(previous / 'profile.json'))
    profile['points'][0].update(samples_path=str(samples), samples_sha256=hashlib.sha256(samples.read_bytes()).hexdigest())
    atomic_json(previous / 'profile.json', profile)
    identities, comments = [], []

    class Scheduler:
        project, root = tmp_path, tmp_path
        def limits(self):
            return {}
        def job_command(self, *args, **kwargs):
            raise AssertionError('a fresh profile needs no measurement')
        def submit_recorded(self, command, env, path):
            raise AssertionError('a fresh profile needs no measurement')

    def fake_comment(path, *, jobs, slices, units, max_workers):
        comments.append(slices)
        return 'gpu_plan:v1 fixture', 1

    monkeypatch.setattr(module, 'SCRATCH_ROOT', tmp_path)
    monkeypatch.setattr(module, 'current_user', lambda: 'tester')
    monkeypatch.setattr(module, 'workload_identity', lambda project, workload, limits, slices: identities.append(slices) or 'fixture')
    monkeypatch.setattr(module, 'site_plan_rules', lambda: rules)
    monkeypatch.setattr(module.time, 'time', lambda: 100000)
    monkeypatch.setattr(module, 'official_plan_comment', fake_comment)
    result = module.prepare_plan(workload, {'slices': 6, 'pool': 'admin', 'pool_slices': 32}, tmp_path / 'task',
                                 Scheduler(), update=lambda **kwargs: None, wait_job=lambda *args, **kwargs: None)
    plan = read_json(result['path'])
    assert identities == [6] and comments == [32]
    assert list(plan)[:3] == ['job', 'gres_pool', 'gres_shards'] and plan['gres_pool'] == 'admin'
    assert plan['gres_shards'] == 32 and plan['workers'] == 1
    shared = module.prepare_plan(workload, {'slices': 6}, tmp_path / 'task2', Scheduler(),
                                 update=lambda **kwargs: None, wait_job=lambda *args, **kwargs: None)
    assert 'gres_pool' not in read_json(shared['path']) and comments[-1] == 6
