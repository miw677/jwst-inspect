"""Recovery is explicit, owned and preserves scientific settings through both public entry points."""
from copy import deepcopy
from pathlib import Path
import subprocess

import pytest

from autonomous.behavior_cloning.p1_automl_search import example_settings
from autonomous.behavior_cloning.workflow_checkpoint import StageCheckpoint
from autonomous.evaluation.artifact_io import atomic_json, read_json
from interface.cli_runtime import build_parser, learning_body
from interface.learning_requests import validate_learning_settings
from interface.learning_tasks import LearningTasks
from launchers.run_bc_workflow import create_flight_runner


def test_batch_factory_preserves_inherited_mission_and_limits():
    stage = example_settings(scene='simple')
    original = deepcopy(stage)
    runner = create_flight_runner(stage, execution_settings={'flight_backend': 'gpu_batch', 'batch_environments': 16,
                                  'base_config': {'scene': 'wrong'}}, resume=True)
    assert runner.settings['base_config'] == original['base_config']
    assert runner.settings['limits'] == original['limits']
    assert runner.settings['batch_environments'] == 16 and runner.settings['resume']
    assert stage == original


def test_cli_and_api_share_batch_and_checkpoint_contract():
    args = vars(build_parser().parse_args(['--stage', 'train', '--flight-backend', 'gpu_batch',
                '--batch-environments', '16', '--training-data-device', 'cpu', '--checkpoint-every', '2']))
    settings = validate_learning_settings(learning_body(args, {})['settings'])
    assert (settings['flight_backend'], settings['batch_environments']) == ('gpu_batch', 16)
    assert (settings['training_data_device'], settings['checkpoint_every']) == ('cpu', 2)
    with pytest.raises(ValueError, match='U2'):
        validate_learning_settings({'flight_backend': 'gpu_batch', 'u2_handoff': True})


def test_backend_selection_cannot_be_overridden_by_parameter_batch_size():
    stage = example_settings(scene='simple')
    stage['search_batch_size'] = 2
    with pytest.raises(ValueError, match='requires the GPU batch'):
        create_flight_runner(stage, execution_settings={'flight_backend': 'process'})
    with pytest.raises(ValueError, match='requires the GPU batch'):
        validate_learning_settings({'search_batch_size': 2, 'flight_backend': 'process'})
    final = create_flight_runner({**stage, 'flight_backend': 'process', 'search_batch_size': 1},
                                execution_settings={'flight_backend': 'gpu_batch'})
    from interface.isaac.native_flight_runner import NativeFlightRunner

    assert type(final) is NativeFlightRunner
    assert final.settings['flight_backend'] == 'process' and final.settings['search_batch_size'] == 1


@pytest.mark.parametrize('unsupported', [
    {'sensor_noise_std': .1}, {'relative_motion_model': 'cw'}, {'command_delay_steps': 1},
    {'observation_delay_steps': 1}, {'thruster_model': {'fixture': True}},
])
def test_api_checks_artifact_flight_capabilities_before_scheduling(monkeypatch, unsupported):
    import interface.learning_requests as requests

    original = requests.learning_base_config
    monkeypatch.setattr(requests, 'learning_base_config', lambda scene: {**original(scene), **unsupported})
    with pytest.raises(ValueError, match='ideal actuation'):
        requests.prepare_learning_request({'stage': 'optimize', 'settings': {'flight_backend': 'gpu_batch'}})


def test_gpu_preflight_uses_entering_model_instead_of_its_teacher(monkeypatch, tmp_path):
    import interface.learning_requests as requests

    teacher, model = tmp_path / 'teacher', tmp_path / 'model'
    base = requests.learning_base_config('simple')
    atomic_json(teacher / 'teacher_run_config.json', base)
    atomic_json(model / 'bc_run_config.json', {**base, 'command_delay_steps': 1})
    monkeypatch.setattr(requests, 'artifact_reference', lambda kind, path: {'kind': kind, 'path': path})
    monkeypatch.setattr(requests, 'verify_reference', lambda ref: Path(ref['path']))
    monkeypatch.setattr(requests, '_learning_lineage', lambda *args: ({}, {'path': str(teacher)}))
    with pytest.raises(ValueError, match='ideal actuation'):
        requests.prepare_learning_request({'stage': 'dagger', 'settings': {'flight_backend': 'gpu_batch'},
                                           'inputs': {'model': str(model)}})


@pytest.mark.parametrize('orphan_archive', [False, True])
def test_resume_keeps_identity_and_refuses_live_allocations(manager, monkeypatch, orphan_archive):
    tasks = LearningTasks(manager)
    item = tasks.start({'stage': 'optimize', 'settings': {'scene': 'simple'}})
    folder = tasks._folder(item['id'])
    original = read_json(folder / 'request.json')
    StageCheckpoint(folder, {'fixture': True}, name='workflow_optimize')
    atomic_json(folder / 'progress.json', {'state': 'interrupted', 'completed_stages': []})
    atomic_json(folder / 'stop_requested.json', {'requested': True})
    monkeypatch.setattr(manager.backend, 'query_job', lambda _: 'RUNNING')
    with pytest.raises(ValueError, match='previous allocation'):
        tasks.resume(item['id'])
    monkeypatch.setattr(manager.backend, 'query_job', lambda _: 'COMPLETED')
    monkeypatch.setattr(tasks, '_submit', lambda directory, request, **kwargs: request)
    if orphan_archive:
        (folder / 'execution_attempts/attempt_0001').mkdir(parents=True)
    resumed = tasks.resume(item['id'])
    assert resumed['id'] == original['id'] and resumed['settings'] == original['settings']
    assert resumed['resume'] is True and len(resumed['execution_attempts']) == 1
    assert not (folder / 'stop_requested.json').exists()
    number = 2 if orphan_archive else 1
    assert (folder / f'execution_attempts/attempt_{number:04d}/stop_requested.json').exists()


def test_recovery_selection_uses_verified_previous_epoch_without_polling_tensors(manager, monkeypatch, tmp_path):
    import torch
    from autonomous.behavior_cloning.p3_train import train_candidate
    from autonomous.behavior_cloning.workflow_checkpoint import CaseCheckpoint
    from tests.autonomous.behavior_cloning.fixtures import fixture_dataset

    tasks = LearningTasks(manager)
    item = tasks.start({'stage': 'optimize', 'run_all': True, 'settings': {'scene': 'simple'}})
    folder = tasks._folder(item['id'])
    StageCheckpoint(folder, {'fixture': True}, name='workflow_optimize_collect_train_dagger_validate')
    fixture_dataset(tmp_path / 'data', episodes=6)
    train_candidate(tmp_path / 'data', folder / 'train', epochs=3, hidden_sizes=(8,), evaluate_test=False)
    index = read_json(folder / 'train/checkpoints/index.json')
    (folder / 'train/checkpoints' / index['latest']['file']).write_bytes(b'damaged latest tensor')
    cases = CaseCheckpoint(folder / 'collect/batch/workers', {'cases': [{'seed': 10}, {'seed': 20}]})
    saved = cases.attempt_directory(0) / 'result.txt'
    saved.write_text('complete flight')
    cases.commit(0, {'completed': True}, artifact_paths=[saved])
    atomic_json(folder / 'progress.json', {'state': 'interrupted', 'stage': 'train', 'completed_stages': ['collect']})
    with monkeypatch.context() as guard:
        guard.setattr(torch, 'load', lambda *args, **kwargs: pytest.fail('history polling loaded tensors'))
        display = tasks.get(item['id'])['recovery']
    assert display['available'] and not display['verified']
    assert display['training'][0]['saved_epoch'] == 3 and display['training'][0]['current_epoch'] == 3
    assert display['cases'] == {'completed': 1, 'total': 2}
    with pytest.warns(RuntimeWarning, match='previous complete epoch'):
        selected = tasks.recovery(item['id'])
    assert selected['available'] and selected['verified']
    assert selected['training'][0]['selected'] == 'previous'
    assert selected['training'][0]['saved_epoch'] == index['previous']['epoch']
    assert selected['training'][0]['saved_at'] > 0
    saved.write_text('changed committed flight')
    rejected = tasks.recovery(item['id'])
    assert not rejected['available'] and 'artifact changed' in rejected['reason']


def test_recovery_has_one_decision_for_selection_resume_source_and_lock(manager, monkeypatch):
    from autonomous.behavior_cloning.workflow_checkpoint import run_lock, scientific_options

    tasks = LearningTasks(manager)
    item = tasks.start({'stage': 'optimize', 'settings': {'scene': 'simple'}})
    folder = tasks._folder(item['id'])
    atomic_json(folder / 'progress.json', {'state': 'interrupted'})
    assert not tasks.get(item['id'])['recovery']['available']
    plan = StageCheckpoint(folder, {'stages': item['stages'], 'options': scientific_options(item['settings'])},
                           name='workflow_optimize')
    assert tasks.recovery(item['id'])['available']
    with run_lock(folder / 'checkpoints'):
        blocked = tasks.recovery(item['id'])
        assert not blocked['available'] and 'Another worker' in blocked['reason']
        with pytest.raises(ValueError, match='Another worker'):
            tasks.resume(item['id'])
    request = read_json(folder / 'request.json')
    atomic_json(folder / 'request.json', {**request, 'settings': {**request['settings'], 'seed': 99}})
    assert 'scientific settings changed' in tasks.recovery(item['id'])['reason']
    atomic_json(folder / 'request.json', request)
    source = read_json(plan.directory / 'plan.json')
    atomic_json(plan.directory / 'plan.json', {**source, 'source': 'edited'})
    assert 'fingerprint changed' in tasks.get(item['id'])['recovery']['reason']


def test_recovery_submits_once_and_preserves_old_backend(manager, monkeypatch):
    tasks = LearningTasks(manager)
    item = tasks.start({'stage': 'optimize', 'settings': {'scene': 'simple'}})
    folder = tasks._folder(item['id'])
    request = read_json(folder / 'request.json')
    request['settings']['flight_backend'] = 'process'
    atomic_json(folder / 'request.json', request)
    StageCheckpoint(folder, {'fixture': True}, name='workflow_optimize')
    atomic_json(folder / 'progress.json', {'state': 'interrupted'})
    monkeypatch.setattr(manager.backend, 'query_job', lambda job: 'COMPLETED' if job == item['job_id'] else 'PENDING')
    resumed = tasks.resume(item['id'])
    assert resumed['settings']['flight_backend'] == 'process' and resumed['state'] == 'queued'
    submissions = len([call for call in manager.calls if call[0][0] == 'sbatch'])
    with pytest.raises(ValueError, match='Only an interrupted'):
        tasks.resume(item['id'])
    assert len([call for call in manager.calls if call[0][0] == 'sbatch']) == submissions


@pytest.mark.parametrize('resume', [False, True])
@pytest.mark.parametrize('unknown', [False, True])
def test_submission_failure_wins_over_retained_progress(manager, monkeypatch, resume, unknown):
    """A rejected resumed sbatch stays retryable; uncertain outcomes remain blocked for reconciliation."""
    tasks = LearningTasks(manager)
    item = None
    if resume:
        item = tasks.start({'stage': 'optimize', 'settings': {'scene': 'simple'}})
        folder = tasks._folder(item['id'])
        StageCheckpoint(folder, {'fixture': True}, name='workflow_optimize')
        atomic_json(folder / 'progress.json', {'state': 'interrupted', 'completed_stages': ['fixture']})
        monkeypatch.setattr(manager.backend, 'query_job', lambda _: 'COMPLETED')

    error = (TimeoutError('submission response was lost') if unknown else
             subprocess.CalledProcessError(1, ['sbatch'], stderr='submission rejected'))

    def fail_submission(*args, **kwargs):
        raise error

    monkeypatch.setattr(manager.backend, 'submit_gpu', fail_submission)
    with pytest.raises(type(error)) as caught:
        if resume:
            tasks.resume(item['id'])
        else:
            tasks.start({'stage': 'optimize', 'settings': {'scene': 'simple'}})
    status = tasks.status(caught.value.run_id)
    assert status['state'] == ('submission_unknown' if unknown else 'failed')
    assert status['error'] == ('submission response was lost' if unknown else 'submission rejected')
    assert tasks.has_active_job() is unknown
    if resume:
        assert status['completed_stages'] == ['fixture']


def test_native_resume_skips_completed_case_and_rejects_changed_inputs(tmp_path, monkeypatch):
    from interface.isaac.native_flight_runner import NativeFlightRunner

    settings = example_settings(scene='simple')
    settings.update(case_checkpoints=True)
    # Teacher-search cases end on task completion and run only in GPU batches; the process runner flies ordinary cases.
    cases = [{key: value for key, value in case.items() if key != 'end_on_completion'} for case in settings['scenarios'][:2]]
    output = tmp_path / 'flights'
    calls, groups = [], []

    def native_group(self, command, log, environment, **kwargs):
        from autonomous.evaluation.artifact_io import read_json
        assert command[1:3] == ['-m', 'launchers.run_autonomous']
        request = read_json(environment['JWST_BC_CASE_REQUEST'])
        groups.append(len(request['cases']))
        plan = read_json(command[command.index('--flight-experiment') + 1])
        for position, case in enumerate(request['cases']):
            calls.append(plan['scenarios'][position]['seed'])
            if len(calls) == 2:
                raise InterruptedError('fixture interruption')
            metrics = Path(case['attempt']) / 'flight/metrics'
            episodes = [{'objective': 1., 'constraints': {'safety': 0.}}]
            atomic_json(metrics / 'flight_assessment.json', {'schema': 'jwst-flight-assessment-v1',
                        'plan': {**plan, 'scenarios': [plan['scenarios'][position]]},
                        'limits': settings['limits'], 'episodes': episodes})
            atomic_json(metrics / 'status.json', {'state': 'completed', 'error': None})
            atomic_json(Path(case['attempt']) / 'case_completed.json',
                        read_json(Path(case['attempt']) / 'case_identity.json'))
        atomic_json(Path(command[command.index('--out-dir') + 1]) / 'flight_assessment.json',
                    {'schema': 'jwst-flight-assessment-v1', 'plan': plan, 'limits': settings['limits'],
                     'episodes': [{'objective': 1., 'constraints': {'safety': 0.}} for _ in request['cases']]})

    monkeypatch.setenv('JWST_GPU_WORKERS', '1')
    monkeypatch.setattr(NativeFlightRunner, '_execute_native', native_group)
    monkeypatch.setattr('autonomous.evaluation.recorder.merge_episode_recordings', lambda *args, **kwargs: None)
    with pytest.raises(InterruptedError):
        NativeFlightRunner(settings).run(output, {}, cases)
    NativeFlightRunner({**settings, 'resume': True}).run(output, {}, cases)
    assert calls == [cases[0]['seed'], cases[1]['seed'], cases[1]['seed']]
    assert groups == [2, 1]  # One Kit start for both first-attempt cases, then only the missing case on resume.
    changed = deepcopy(cases)
    changed[0]['seed'] += 1
    with pytest.raises(ValueError, match='configuration changed'):
        NativeFlightRunner({**settings, 'resume': True}).run(output, {}, changed)


def test_coordinator_recovers_stage_before_gpu_measurement_or_submission(tmp_path, monkeypatch):
    from launchers import run_gpu_task as launcher
    from autonomous.behavior_cloning import workflow
    from autonomous.evaluation.artifact_io import read_json

    task = tmp_path / 'task'
    gpu = task / 'gpu'
    gpu.mkdir(parents=True)
    atomic_json(task / 'request.json', {'stages': ['optimize', 'collect'], 'resume': True,
                'settings': {}, 'inputs': {}, 'time_budget': {'wall_minutes': 100}})
    atomic_json(gpu / 'request.json', {'kind': 'learning', 'root': str(tmp_path), 'project': str(tmp_path),
                'slices': 4, 'minutes': 100, 'request_path': str(task / 'request.json')})
    verified = []

    def recover(folder, stage, options, inputs, **kwargs):
        verified.append((stage, dict(inputs)))
        kind = 'teacher' if stage == 'optimize' else 'dataset'
        return {'artifacts': {kind: {'path': stage}}, 'timing': {'elapsed_seconds': 17}}

    monkeypatch.setattr(workflow, 'completed_stage', recover)
    monkeypatch.setattr(launcher, 'SlurmJobs', lambda *args: None)
    monkeypatch.setattr(launcher, 'check_learning_dependencies', lambda *args, **kwargs: {})
    monkeypatch.setattr(launcher.signal, 'signal', lambda *args: None)
    monkeypatch.setattr(launcher, 'prepare_plan', lambda *args, **kwargs: pytest.fail('GPU should not be requested'))
    launcher.coordinate(gpu / 'request.json')
    assert verified == [('optimize', {}), ('collect', {'teacher': {'path': 'optimize'}})]
    result = read_json(task / 'progress.json')
    assert result['completed_stages'] == ['optimize', 'collect'] and result['state'] == 'completed'
    assert result['stage_timings']['optimize']['elapsed_seconds'] == 17
    assert not (gpu / 'collect').exists()
