"""Automatic BC allocations and Scripted GPU requests with scheduler/flight doubles only."""
from types import SimpleNamespace
import subprocess

import pytest

from autonomous.behavior_cloning import workflow, p1_automl_search, p2_collect_demonstrations
from autonomous.evaluation.artifact_io import atomic_json, read_json
from interface.run_config import validate_config
from interface.learning_tasks import LearningTasks
from interface.learning_requests import (
    GPU_BATCH_STEP_SECONDS, STARTUP_SECONDS_PER_LAUNCH, estimate_learning_time, planned_case_steps,
    validate_learning_settings,
)
from tests.helpers import start


def test_work_size_and_stages_drive_time_without_old_eight_hour_clamp():
    settings = validate_learning_settings({'scene': 'simple', 'wall_minutes': 1, 'trials': 1})
    settings['validation_episodes'] = 9
    assert settings['wall_time_override'] is False and settings['wall_minutes'] == 240
    small = estimate_learning_time(settings, ['optimize'], {})
    large = estimate_learning_time({**settings, 'trials': 500}, ['optimize'], {})
    whole = estimate_learning_time(settings, ['optimize', 'collect', 'train', 'validate'], {})
    assert large['wall_minutes'] > 480 and large['wall_minutes'] > small['wall_minutes']
    assert whole['wall_minutes'] > small['wall_minutes']
    assert all(plan['wall_minutes'] % 15 == 0 for plan in [small, large, whole])
    # Simple exports no viewpoint table, so its default study flies the two other families. The baseline set
    # flies its two search cases in one GPU batch; the baseline and the best set each fly the nine validation
    # cases in one more. A batch lasts as long as its longest case: a maneuvers case's planned maneuver time.
    assert settings['scenarios'] == ['nominal', 'maneuvers']
    optimize = small['stages']['optimize']
    longest = planned_case_steps(12000, 'maneuvers')
    assert (optimize['launches'], optimize['work_units']) == (3, 3 * longest)
    assert optimize['planned_seconds'] == round(3 * STARTUP_SECONDS_PER_LAUNCH
                                                + 3 * longest * GPU_BATCH_STEP_SECONDS['optimize'])
    # The search proposes up to eight sets per batch after the baseline: 1 + ceil(499 / 8) search batches.
    assert large['stages']['optimize']['launches'] == 1 + 63 + 6


def test_budget_reads_actual_samples_and_model_flight_length(tmp_path, monkeypatch):
    monkeypatch.setattr('interface.learning_requests.verify_reference', lambda ref: tmp_path)
    options = validate_learning_settings({'scene': 'simple'})
    atomic_json(tmp_path / 'manifest.json', {'episodes': [
        {'samples': 120, 'qualified': True, 'completed': True},
        {'samples': 80, 'qualified': True, 'completed': True},
        {'samples': 9000, 'qualified': False, 'completed': True},
    ]})
    budget = estimate_learning_time(options, ['train'], {'dataset': {}})
    assert budget['stages']['train']['work_units'] == 200 * 100 * options['training_trials']
    assert budget['stages']['train']['launches'] == 0                    # training starts no Isaac launch
    config = validate_config({'scene': 'simple', 'controller': 'bc', 'checkpoint': str(tmp_path / 'policy.pt'),
                              'episode_length_steps': 24000})
    atomic_json(tmp_path / 'bc_run_config.json', config)
    # 48 cases per policy fly in two GPU batches, each as long as a maneuvers case of the model's 24000 steps.
    single = estimate_learning_time(options, ['validate'], {'model': {}})['stages']['validate']
    assert (single['launches'], single['work_units']) == (2 * 2, 2 * 2 * planned_case_steps(24000, 'maneuvers'))
    atomic_json(tmp_path / 'automl_search.json', {'shortlist': [{}, {}]})
    shortlist = estimate_learning_time(options, ['validate'], {'model': {}})['stages']['validate']
    assert (shortlist['launches'], shortlist['work_units']) == (3 * single['launches'], 3 * single['work_units'])


def test_only_matching_completed_timings_calibrate_estimates():
    settings = validate_learning_settings({'scene': 'simple'})
    planned = estimate_learning_time(settings, ['optimize'], {})['stages']['optimize']['planned_seconds']

    def prior(elapsed, **changes):
        return {'settings': settings, 'completed_stages': ['optimize'],
                'stage_timings': {'optimize': {'elapsed_seconds': elapsed}},
                'time_budget': {'scene': 'simple', 'stages': {'optimize': {'planned_seconds': planned}}}, **changes}
    plan = estimate_learning_time(settings, ['optimize'], {}, [prior(2 * planned)])['stages']['optimize']
    assert plan['history_factor'] == 2 and plan['rate_source'] == 'completed_stage_timings'
    assert plan['estimated_seconds'] == pytest.approx(2 * planned, abs=2) and plan['planned_seconds'] == planned
    # The median, not the slowest record: one preempted run moves the estimate only a little.
    runs = [prior(planned), prior(1.2 * planned), prior(5 * planned)]
    assert estimate_learning_time(settings, ['optimize'], {}, runs)['stages']['optimize']['history_factor'] == 1.2
    earlier_units = prior(1000, time_budget={'scene': 'simple', 'stages': {'optimize': {'work_units': 10000}}})
    for record in [prior(1000, completed_stages=[]), prior(1000, settings={**settings, 'gpu_slices': 8}),
                   prior(1000, time_budget={'scene': 'solar', 'stages': {'optimize': {'planned_seconds': planned}}}),
                   earlier_units]:
        plan = estimate_learning_time(settings, ['optimize'], {}, [record])['stages']['optimize']
        assert plan['rate_source'] == 'planning_rates' and plan['estimated_seconds'] == planned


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
                         'time_budget': {'schema': workflow.TIME_BUDGET_SCHEMA, 'wall_minutes': 990}})
    services = workflow.WorkflowServices(runner_factory=lambda *args, **kwargs: pytest.fail("Native runner unused"))
    result = workflow.run_workflow(request, validate_settings=validate_learning_settings, services=services)
    assert captured[0]['wall_minutes'] == 990 and result['completed_stages'] == ['collect']
    assert result['stage_timings']['collect']['elapsed_seconds'] >= 0
    assert p1_automl_search.optimization_settings(captured[0])['timeout_seconds'] == 990 * 60
