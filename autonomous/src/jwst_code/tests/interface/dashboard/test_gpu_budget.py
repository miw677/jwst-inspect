"""Automatic BC allocations and Scripted GPU requests with scheduler/flight doubles only."""
from types import SimpleNamespace
import subprocess

import pytest

from autonomous.behavior_cloning import workflow, p1_automl_search, p2_collect_demonstrations
from autonomous.evaluation.artifact_io import atomic_json, read_json
from interface.run_config import validate_config
from interface.learning_tasks import LearningTasks
from interface.learning_requests import estimate_learning_time, validate_learning_settings
from tests.helpers import start


def test_work_size_and_stages_drive_time_without_old_eight_hour_clamp():
    settings = validate_learning_settings({'scene': 'simple', 'wall_minutes': 1})
    assert settings['wall_time_override'] is False and settings['wall_minutes'] == 240
    small = estimate_learning_time(settings, ['optimize'], {})
    large = estimate_learning_time({**settings, 'trials': 500}, ['optimize'], {})
    whole = estimate_learning_time(settings, ['optimize', 'collect', 'train', 'validate'], {})
    assert large['wall_minutes'] > 480 and large['wall_minutes'] > small['wall_minutes']
    assert whole['wall_minutes'] > small['wall_minutes']
    assert all(plan['wall_minutes'] % 15 == 0 for plan in [small, large, whole])
    # Allocation covers the frozen maneuver hard limit (3 x base steps), not just inspection time.
    assert small['stages']['optimize']['work_units'] == 36000 * (4 + 2 * 8)


def test_budget_reads_actual_samples_and_model_flight_length(tmp_path, monkeypatch):
    monkeypatch.setattr('interface.learning_requests.verify_reference', lambda ref: tmp_path)
    options = validate_learning_settings({'scene': 'simple'})
    atomic_json(tmp_path / 'manifest.json', {'episodes': [
        {'samples': 120, 'qualified': True, 'completed': True},
        {'samples': 80, 'qualified': True, 'completed': True},
        {'samples': 9000, 'qualified': False, 'completed': True},
    ]})
    budget = estimate_learning_time(options, ['train'], {'dataset': {}})
    assert budget['stages']['train']['work_units'] == 200 * 100 * 12
    config = validate_config({'scene': 'simple', 'controller': 'bc', 'checkpoint': str(tmp_path / 'policy.pt'),
                              'episode_length_steps': 24000})
    atomic_json(tmp_path / 'bc_run_config.json', config)
    budget = estimate_learning_time(options, ['validate'], {'model': {}})
    assert budget['stages']['validate']['work_units'] == 72000 * 8 * 2
    atomic_json(tmp_path / 'automl_search.json', {'shortlist': [{}, {}]})
    budget = estimate_learning_time(options, ['validate'], {'model': {}})
    assert budget['stages']['validate']['work_units'] == 72000 * 8 * 2 * 3


def test_only_matching_completed_timings_calibrate_estimates():
    settings = validate_learning_settings({'scene': 'simple'})
    prior = {'settings': settings, 'completed_stages': ['optimize'],
             'stage_timings': {'optimize': {'elapsed_seconds': 1000}},
             'time_budget': {'scene': 'simple', 'stages': {'optimize': {'work_units': 10000}}}}
    plan = estimate_learning_time(settings, ['optimize'], {}, [prior])['stages']['optimize']
    assert plan['seconds_per_unit'] == .1 and plan['rate_source'] == 'completed_stage_timings'
    for changes in [{'completed_stages': []}, {'settings': {**settings, 'gpu_slices': 8}},
                    {'time_budget': {**prior['time_budget'], 'scene': 'solar'}}]:
        plan = estimate_learning_time(settings, ['optimize'], {}, [{**prior, **changes}])
        assert plan['stages']['optimize']['rate_source'] == 'initial_planning_assumption'


def test_recorded_budget_matches_slurm_request_and_checks_platform_limit(manager, monkeypatch):
    learning = LearningTasks(manager)
    body = {'stage': 'optimize', 'settings': {'scene': 'simple', 'gpu_slices': 16, 'wall_minutes': 1}}
    monkeypatch.setattr(manager.backend, 'partition_time_limit', lambda _: 30)
    with pytest.raises(ValueError, match='batch allows 30'):
        learning.start(body)
    assert not manager.calls and not list(learning.root.glob('*/request.json'))
    monkeypatch.setattr(manager.backend, 'partition_time_limit', lambda _: None)
    task = learning.start(body)
    command = next(call[0] for call in manager.calls if call[0][0] == 'sbatch')
    budget = task['time_budget']
    assert f"--time={budget['wall_minutes']}" in command and '--gres=shard:16' in command
    assert budget['partition_limit_checked'] is False and budget['source'] == 'automatic'
    assert read_json(learning._folder(task['id']) / 'request.json')['time_budget'] == budget


def test_checked_time_override_replaces_allocation_but_retains_automatic_estimate(manager):
    task = LearningTasks(manager).start({'stage': 'optimize', 'settings': {
        'scene': 'simple', 'wall_time_override': True, 'wall_minutes': 900}})
    budget = task['time_budget']
    assert budget['source'] == 'manual' and budget['wall_minutes'] == 900
    assert budget['estimated_wall_minutes'] != 900
    assert '--time=900' in next(call[0] for call in manager.calls if call[0][0] == 'sbatch')
    assert validate_config({'wall_time_override': False, 'wall_time_minutes': 900})['wall_time_minutes'] == 60
    assert validate_config({'wall_time_override': True, 'wall_time_minutes': 900})['wall_time_minutes'] == 900
    assert validate_config({'wall_time_minutes': 90})['wall_time_override'] is True


@pytest.mark.parametrize('changes', [{'wall_time_override': 1},
                                   {'wall_time_override': True, 'wall_minutes': 0},
                                   {'wall_time_override': True, 'wall_minutes': 1.5}])
def test_invalid_manual_bc_limits_do_not_reach_slurm(changes):
    with pytest.raises(ValueError):
        validate_learning_settings(changes)


@pytest.mark.parametrize('text,expected', [('MaxTime=2-01:30:00', 2970), ('MaxTime=00:05:01', 6),
                                        ('MaxTime=UNLIMITED', 0), ('MaxTime=INFINITE', 0), ('invalid', None)])
def test_partition_time_limit_parses_scheduler_results(manager, monkeypatch, text, expected):
    monkeypatch.setattr(manager.backend, 'execute', lambda *args, **kwargs: SimpleNamespace(stdout=text))
    assert manager.backend.partition_time_limit('batch') == expected


def test_unavailable_partition_query_does_not_claim_a_limit(manager, monkeypatch):
    def unavailable(*args, **kwargs):
        raise subprocess.TimeoutExpired('scontrol', 20)
    monkeypatch.setattr(manager.backend, 'execute', unavailable)
    assert manager.backend.partition_time_limit('batch') is None


@pytest.mark.parametrize('stream', [False, True])
def test_scripted_slice_choice_reaches_live_and_headless_workers(manager, stream):
    task = start(manager, scene='simple', stream=stream, gpu_slices=16,
                 wall_time_override=True, wall_time_minutes=900)
    argv, kwargs = next(call for call in manager.calls if call[0][0] == 'sbatch')
    assert '--gres=shard:16' in argv and '--time=900' in argv and 'GPU_SHARDS' not in kwargs['env']
    assert kwargs['env']['TIME_LIMIT'] == '900'
    assert read_json(kwargs['env']['RUN_CONFIG'])['gpu_slices'] == task['config']['gpu_slices'] == 16


@pytest.mark.parametrize('slices', [0, 33, True, 1.5, '4'])
def test_invalid_gpu_requests_are_rejected_before_scheduling(slices):
    with pytest.raises(ValueError, match='gpu_slices'):
        validate_config({'gpu_slices': slices})
    with pytest.raises(ValueError, match='gpu_slices'):
        validate_learning_settings({'gpu_slices': slices})


def test_automatic_budget_reaches_workers_and_records_elapsed_stage_time(tmp_path, monkeypatch):
    captured = []
    monkeypatch.setattr(p2_collect_demonstrations, 'collect_demonstrations',
                        lambda teacher, options, folder, **kwargs: captured.append(options) or {'kind': 'dataset'})
    request = tmp_path / 'request.json'
    atomic_json(request, {'settings': {'wall_minutes': 1}, 'inputs': {'teacher': {}}, 'stages': ['collect'],
                         'time_budget': {'schema': 'jwst-learning-time-budget-v1', 'wall_minutes': 990}})
    services = workflow.WorkflowServices(runner_factory=lambda *args, **kwargs: pytest.fail("Native runner unused"))
    result = workflow.run_workflow(request, validate_settings=validate_learning_settings, services=services)
    assert captured[0]['wall_minutes'] == 990 and result['completed_stages'] == ['collect']
    assert result['stage_timings']['collect']['elapsed_seconds'] >= 0
    assert p1_automl_search.optimization_settings(captured[0])['timeout_seconds'] == 990 * 60
