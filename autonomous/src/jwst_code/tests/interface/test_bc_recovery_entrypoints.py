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
    cases = settings['scenarios'][:2]
    output = tmp_path / 'flights'
    calls, groups = [], []

    def native_group(self, command, log, environment, **kwargs):
        from autonomous.evaluation.artifact_io import read_json
        request = read_json(command[command.index('--request') + 1])
        groups.append(len(request['cases']))
        for case in request['cases']:
            arguments = case['argv']
            plan = read_json(arguments[arguments.index('--flight-experiment') + 1])
            calls.append(plan['scenarios'][0]['seed'])
            if len(calls) == 2:
                raise InterruptedError('fixture interruption')
            metrics = Path(arguments[arguments.index('--out-dir') + 1])
            episodes = [{'objective': 1., 'constraints': {'safety': 0.}}]
            atomic_json(metrics / 'flight_assessment.json', {'schema': 'jwst-flight-assessment-v1',
                        'plan': plan, 'limits': settings['limits'], 'episodes': episodes})
            atomic_json(metrics / 'status.json', {'state': 'completed', 'error': None})
            atomic_json(Path(case['attempt']) / 'case_completed.json',
                        read_json(Path(case['attempt']) / 'case_identity.json'))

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
