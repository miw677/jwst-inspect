"""Owned learning jobs and artifact/qualification boundaries; no native GPU jobs are submitted."""
import json

import pytest

from autonomous.evaluation.artifact_io import atomic_json
from autonomous.behavior_cloning.workflow import artifact_reference, verify_reference
from interface.learning_tasks import LearningTasks, latest_artifact, scenario_episode_previews
from interface.learning_results import (
    feedback_gate_summary, optimization_summary, training_summary, artifact_episode_plans,
    comparison_maneuver_outcomes,
)
from interface.learning_requests import (
    SETTINGS, learning_episode_plan, prepare_learning_request, validate_learning_settings,
)
from autonomous.behavior_cloning import workflow as worker
from interface.isaac import native_flight_runner
from autonomous.behavior_cloning import p1_automl_search as p1, p2_collect_demonstrations as p2
from autonomous.behavior_cloning import p3_automl_search as p3, p5_validate_flight as p4
from autonomous.behavior_cloning.flight_cases import selected_scenarios
from autonomous.behavior_cloning.p1_automl_search import validate_settings
from tests.autonomous.behavior_cloning.fixtures import EVERY_CAPABILITY, exported_teacher, saved_bc_model


@pytest.mark.parametrize('enabled', [None, False, True])
def test_playback_uses_current_u2_choice_instead_of_model_history(manager, tmp_path, enabled):
    from interface.run_config import defaults

    model = tmp_path / 'model'
    atomic_json(model / 'training_report.json', {})
    atomic_json(model / 'bc_run_config.json', {**defaults(), 'controller': 'bc', 'u2_handoff': True})
    (model / 'policy.pt').write_bytes(b'not loaded by submission fixture')
    options = {} if enabled is None else {'u2_handoff': enabled}
    task = LearningTasks(manager).playback(model, **options)
    assert task['config']['u2_handoff'] is (enabled is True)
    assert task['config']['controller'] == 'bc' and task['config']['stream'] is True
    assert not (manager.root / 'group2/optionA/u2_handoff').exists()


@pytest.mark.parametrize('next_task', ['flight', 'learning'])
@pytest.mark.parametrize('slurm_state', ['RUNNING', 'COMPLETED'])
def test_new_submission_reconciles_old_flight_state(manager, monkeypatch, next_task, slurm_state):
    """A CLI process has no browser polling loop; completed jobs must not block its next task."""
    old = manager.start({'scene': 'simple', 'stream': False})
    child = old['children'][0]
    folder = manager.backend.output_folder(manager._run_directory(old['id']), child)
    if slurm_state == 'COMPLETED':
        atomic_json(folder / 'status.json', {'state': 'completed'})
    monkeypatch.setattr(manager.backend, 'query_job',
                        lambda job: slurm_state if job == child['job_id'] else 'PENDING')
    manager._last_poll = 0
    from interface import cli_runtime
    monkeypatch.setattr(cli_runtime, 'FlightTasks', lambda *args, **kwargs: manager)
    monkeypatch.setattr(manager.backend, 'enable_existing_allocation', lambda: None)
    def submit():
        args = ['--stage', 'optimize'] if next_task == 'learning' else ['--mode', 'headless']
        return cli_runtime.execute_cli([*args, '--scene', 'simple'])
    if slurm_state == 'RUNNING':
        with pytest.raises(ValueError, match='active flight|current run'):
            submit()
    else:
        assert submit() == 0
        assert manager.get(old['id'])['children'][0]['state'] == 'completed'


def test_preparation_and_worker_failure_are_visible_before_search(manager, monkeypatch):
    monkeypatch.setattr(manager.backend, 'query_job', lambda _: 'RUNNING')
    learning = LearningTasks(manager)
    task = learning.start({'stage': 'optimize', 'settings': {'scene': 'simple'}})
    folder = learning._folder(task['id'])
    request = json.loads((folder / 'request.json').read_text())
    atomic_json(folder / 'request.json', {**request, 'gpu_request': str(folder / 'gpu/request.json')})
    atomic_json(folder / 'gpu/status.json', {'state': 'measuring', 'stage': 'optimize'})
    item = learning.get(task['id'])
    assert (item['stage'], item['state']) == ('optimize', 'measuring')
    assert item['elapsed_seconds'] >= 0
    atomic_json(folder / 'gpu/status.json', {'state': 'queued', 'stage': 'optimize'})
    atomic_json(folder / 'progress.json', {'state': 'running', 'stage': 'optimize'})
    assert learning.get(task['id'])['state'] == 'running'
    atomic_json(folder / 'gpu/status.json', {'state': 'failed', 'stage': 'optimize', 'error': 'Job failed'})
    atomic_json(folder / 'gpu/optimize/worker_receipt.json', {'error': 'Optuna is missing'})
    (folder / 'worker.log').write_text('Coordinator failed')
    (folder / 'gpu/optimize/worker.log').write_text("ModuleNotFoundError: No module named 'optuna'")
    item = learning.get(task['id'])
    assert item['state'] == 'failed' and item['error'] == 'Optuna is missing'
    assert 'optuna' in learning.log_tail(task['id'])['text']
    elapsed = item['elapsed_seconds']
    monkeypatch.setattr('interface.learning_tasks.time.time', lambda: request['created_at'] + 99999)
    assert learning.get(task['id'])['elapsed_seconds'] == elapsed


def test_cancellation_stays_pending_until_server_confirms(manager, monkeypatch):
    monkeypatch.setattr(manager.backend, 'query_job', lambda _: 'RUNNING')
    learning = LearningTasks(manager)
    task = learning.start({'stage': 'optimize', 'settings': {'scene': 'simple'}})
    assert learning.cancel(task['id'])['state'] == 'cancelling'
    assert json.loads((learning._folder(task['id']) / 'stop_requested.json').read_text())['stop_requested']
    calls = len(manager.calls)
    learning.cancel(task['id'])
    assert len(manager.calls) == calls
    assert learning.get(task['id'])['state'] == 'cancelling'
    monkeypatch.setattr(manager.backend, 'query_job', lambda _: 'CANCELLED')
    assert learning.get(task['id'])['state'] == 'cancelled'


def test_pending_measurement_is_queued_not_reported_as_measuring(manager, monkeypatch):
    monkeypatch.setattr(manager.backend, 'query_job', lambda job: 'PENDING' if job == '900' else 'RUNNING')
    learning = LearningTasks(manager)
    task = learning.start({'stage': 'optimize', 'settings': {'scene': 'simple'}})
    folder = learning._folder(task['id'])
    request = json.loads((folder / 'request.json').read_text())
    atomic_json(folder / 'request.json', {**request, 'gpu_request': str(folder / 'gpu/request.json')})
    atomic_json(folder / 'gpu/status.json', {'state': 'measuring', 'stage': 'optimize', 'active_job_id': '900'})
    assert learning.get(task['id'])['state'] == 'queued'
    monkeypatch.setattr(manager.backend, 'query_job', lambda _: 'RUNNING')
    assert learning.get(task['id'])['state'] == 'measuring'


def test_native_progress_counts_completed_cases_not_partial_rows(tmp_path):
    from interface.learning_results import flight_batch_progress, learning_flight_activity

    directory = tmp_path / 'validate/final/teacher'
    plan = {'scenarios': [{'name': 'nominal_1'}, {'name': 'hover_1'}]}
    atomic_json(directory / 'experiment.json', plan)
    atomic_json(directory / 'command.json', {})
    atomic_json(directory / 'run_config.json', {'episode_length_steps': 6000})
    initial = flight_batch_progress(directory)
    assert [row['state'] for row in initial['cases']] == ['starting', 'waiting']
    atomic_json(directory / 'metrics/status.json', {'state': 'running',
        'latest': {'episode_id': 2, 'step': 3500, 'phase': 'hover'},
        'summaries': [{'episode_id': 1, 'episode_status': 'completed', 'partial': False, 'steps': 6000},
                      {'episode_id': 2, 'episode_status': 'running', 'partial': True, 'steps': 3500}]})
    assert flight_batch_progress(directory)['completed'] == 1
    monitor = learning_flight_activity(tmp_path, {'stage': 'validate'}, tmp_path / 'optimize')
    assert monitor['completed'] == 0 and monitor['total'] == 2
    bc = tmp_path / 'validate/final/bc'
    atomic_json(bc / 'experiment.json', plan)
    atomic_json(bc / 'metrics/status.json', {'summaries': [
        {'episode_id': 1, 'episode_status': 'completed', 'partial': False}]})
    monitor = learning_flight_activity(tmp_path, {'stage': 'validate'}, tmp_path / 'optimize')
    assert monitor['completed'] == 1
    assert monitor['label'] == 'Final assessment'
    assert any(row['policy'] == 'teacher' and row['step'] == 3500 for row in monitor['cases'])


@pytest.mark.parametrize('compensated', [False, True])
def test_parallel_progress_retains_individual_budgets(tmp_path, compensated):
    from interface.learning_results import flight_batch_progress

    cases = [{'name': 'hover_1', 'episode_steps': 14000}, {'name': 'combined_1', 'episode_steps': 17000}]
    if compensated:
        cases = [{'name': case['name'], 'base_steps': 12000} for case in cases]
    atomic_json(tmp_path / 'experiment.json', {'scenarios': cases})
    for index in range(2):
        child = tmp_path / 'workers' / f'case_{index:05d}'
        atomic_json(child / 'metrics/status.json', {'state': 'running',
            'latest': {'episode_id': 1, 'step': 800 + index}, 'summaries': [],
            'flight_budgets': {'1': {'base_steps': 12000, 'base_steps_used': 700,
                                    'maneuver_steps': 100 + index, 'actual_steps': 800 + index}}
                              if compensated else {}})
    value = flight_batch_progress(tmp_path)
    assert value['completed'] == 0 and value['total'] == 2
    assert [row['step'] for row in value['cases']] == [800, 801]
    assert [row['steps'] for row in value['cases']] == ([12000, 12000] if compensated else [14000, 17000])
    if compensated:
        assert [row['budget']['maneuver_steps'] for row in value['cases']] == [100, 101]


def test_collection_counts_parallel_shards_before_batch_merge(manager, monkeypatch):
    monkeypatch.setattr(manager.backend, 'query_job', lambda _: 'RUNNING')
    learning = LearningTasks(manager)
    task = learning.start({'stage': 'optimize', 'run_all': True, 'settings': {'scene': 'simple'}})
    folder = learning._folder(task['id'])
    atomic_json(folder / 'progress.json', {'state': 'running', 'stage': 'collect'})
    atomic_json(folder / 'collect/collection_progress.json', {
        'state': 'running', 'round': 1, 'active_batch': 'batch_01_15000', 'episode_steps': 15000,
        'base_steps': 12000, 'recorded_before_batch': 0,
        'quotas': {'nominal': 1, 'hover': 1}, 'qualified': {'nominal': 0, 'hover': 0}})
    batch = folder / 'collect/batch_01_15000'
    atomic_json(batch / 'experiment.json', {'scenarios': [{'name': 'nominal_1'}, {'name': 'hover_1'}]})
    atomic_json(batch / 'workers/case_00001/dataset/manifest.json', {'episodes': [
        {'episode': 1, 'qualified': True, 'completed': True, 'samples': 15000}]})
    item = learning.get(task['id'])
    assert item['collection_progress']['qualified'] == {'nominal': 0, 'hover': 1}
    assert item['collect_progress']['episodes'][0]['scenario_family'] == 'hover'
    # Repeated polling does not increment the saved quota again.
    assert learning.get(task['id'])['collection_progress']['qualified']['hover'] == 1


def services():
    """Bind the current native/reference doubles to the same explicit workflow service interface."""
    return worker.WorkflowServices(runner_factory=native_flight_runner.NativeFlightRunner,
                                   artifact_reference=worker.artifact_reference, verify_reference=worker.verify_reference)


@pytest.mark.parametrize("change", [
    {"epochs": True}, {"episodes": 0}, {"scene": "both"}, {"scenarios": []},
    {"episodes": 5}, {"episodes": 260}, {"scenarios": ["nominal", "hover"]}, {"scenarios": ["combined"]},
    {"gain_lower": 2}, {"learning_rate": float("nan")}, {"unknown": 1},
    {"sampler": "gp"}, {"training_mode": "manual"},
    {"u2_handoff": None}, {"u2_handoff": 1}, {"u2_handoff": "true"},
    {"parameter_space": {"max_thrust_n": {"mode": "fixed"}}},
    {"training_space": {"batch_size": {"mode": "fixed"}}},
    {"survey_mode": "regions"}, {"steps": 999}, {"steps": 24001}, {"training_trials": 101},
])
def test_invalid_settings_cannot_reach_scheduler(change):
    with pytest.raises(ValueError):
        prepare_learning_request({"stage": "optimize", "run_all": True, "settings": change})


@pytest.mark.parametrize('budget,exploration', [(1, 1), (2, 2), (3, 2), (24, 8), (500, 16)])
def test_initial_exploration_is_automatic_and_fits_total_budget(budget, exploration):
    options = validate_learning_settings({'trials': budget, 'startup_trials': 199})
    assert options['startup_trials'] == exploration
    assert p1.optimization_settings(options)['startup_trials'] == exploration
    assert options['steps'] == 12000


def test_collection_internal_settings_replace_old_manual_preferences():
    options = validate_learning_settings({'episodes': 12, 'collection_rounds': 10})
    assert options['collection_rounds'] == 3 and 'history_steps' not in options
    with pytest.raises(ValueError, match='Unknown learning settings'):
        validate_learning_settings({'history_steps': 16})


def test_hidden_training_patience_is_fixed_at_fifteen():
    assert validate_learning_settings({'patience': 80})['patience'] == 15


@pytest.mark.parametrize("families,count", [(["nominal", "maneuvers", "viewpoint"], 3),
                                          (["nominal", "maneuvers", "viewpoint"], 24),
                                          (["maneuvers", "viewpoint"], 8), (["viewpoint", "nominal"], 6),
                                          (["nominal"], 1)])
def test_assessment_table_counts_match_actual_worker_cases(families, count):
    from collections import Counter
    from autonomous.behavior_cloning.flight_cases import selected_scenarios

    plan = learning_episode_plan(families, "validate")
    cases = selected_scenarios(55, families, count, episode_steps=12000, viewpoint_table="ab" * 32)
    actual = Counter(case["name"].rsplit("_", 1)[0] for case in cases)
    assert plan["allocations"][str(count)] == dict(actual)
    assert sum(plan["allocations"][str(count)].values()) == count


def test_browser_episode_previews_include_only_complete_weighted_counts():
    previews = scenario_episode_previews()
    assert len(previews) == 7 and "nominal,maneuvers,viewpoint" in previews
    triple = previews["nominal,maneuvers,viewpoint"]
    assert (triple["collect"]["min"], triple["collect"]["max"], triple["collect"]["step"]) == (4, 256, 4)
    assert "6" not in triple["collect"]["allocations"]
    assert triple["collect"]["allocations"]["128"] == {"nominal": 32, "maneuvers": 32, "viewpoint": 64}
    for stage in ("dagger", "validate"):
        assert (triple[stage]["min"], triple[stage]["max"], triple[stage]["step"]) == (3, 255, 3)
        assert triple[stage]["allocations"]["24"] == {"nominal": 8, "maneuvers": 8, "viewpoint": 8}
    single = previews["nominal"]
    assert single["collect"]["min"] == 3
    assert single["dagger"]["min"] == single["validate"]["min"] == 1


def test_display_status_uses_matching_scenario_not_coverage_or_other_family_failure():
    from autonomous.behavior_cloning.flight_cases import scenario_suite

    cases = scenario_suite(episode_steps=12000, viewpoint_table="ab" * 32)
    episode = {"scenario": cases[0]["name"], "seed": cases[0]["seed"],
               "summary": {"unique_coverage_fraction": .3}, "constraints": {"coverage": .65}}
    comparison = {"scenarios": cases, "reports": {"bc": {"episodes": [episode]}}, "limits": {}}
    comparison_maneuver_outcomes(comparison)
    assert all(value["status"] == "not_applicable" for value in episode["maneuver_outcomes"].values())
    assert episode["constraints"] == {"coverage": .65}


def test_artifact_episode_plans_use_pinned_teacher_not_current_ui_scenarios(tmp_path):
    settings = p1.optimization_settings(validate_learning_settings({"scene": "simple", "scenarios": ["maneuvers"],
                                                                    "validation_episodes": 8}))
    teacher, model = exported_teacher(tmp_path / "teacher", settings), tmp_path / "model"
    reference = artifact_reference("teacher", teacher)
    atomic_json(model / "learning_context.json", {"teacher": reference})
    plans = artifact_episode_plans(model)
    assert plans["validate"]["allocations"]["8"] == {"maneuvers": 8}
    assert plans["dagger"]["min"] == plans["dagger"]["step"] == 1
    assert plans["collect"]["min"] == 3
    assert plans["teacher_path"] == str(teacher)
    atomic_json(teacher / "teacher_experiment.json", {"parameters": {"velocity_gain_per_s": .9}})
    with pytest.raises(ValueError, match="changed after submission"):
        artifact_episode_plans(model)
    assert artifact_episode_plans(tmp_path / "legacy") is None


def test_training_summary_tracks_provisional_and_final_selection(tmp_path):
    """The recorded flight winner can differ from the lowest action-error candidate."""
    from autonomous.behavior_cloning.automl_settings import training_space

    space = training_space()
    parameters = {name: item['value'] for name, item in space.items()}
    candidates = [dict(index=0, state='completed', parameters=parameters, validation_mse=.01, best_epoch=9),
                  dict(index=1, state='completed', parameters={**parameters, 'hidden_width': 256},
                       validation_mse=.02, best_epoch=12)]
    receipt = {'state': 'running', 'settings': {'space': space}, 'trials': []}
    atomic_json(tmp_path / 'automl_search.json', receipt)
    assert all(row['selected'] is None for row in training_summary(tmp_path)['rows'])
    receipt['trials'] = candidates
    atomic_json(tmp_path / 'automl_search.json', receipt)
    assert training_summary(tmp_path)['status'] == 'best_observed'
    receipt.update(state='completed', selected=0)
    atomic_json(tmp_path / 'automl_search.json', receipt)
    summary = training_summary(tmp_path)
    assert summary['status'] == 'training_selected' and summary['trial'] == 0
    selection = {'state': 'selected', 'selected': 1, 'candidates': [candidates[1]]}
    summary = training_summary(tmp_path, selection=selection)
    assert summary['status'] == 'flight_selected' and summary['trial'] == 1
    rows = {row['name']: row for row in summary['rows']}
    assert rows['hidden_width']['selected'] == 256
    assert rows['weight_decay']['choices'] == [0, .0001, .001]
    assert rows['learning_rate']['step'] == .0001
    assert training_summary(tmp_path, selection=selection, comparison={'qualified': True})['status'] == 'flight_validated'
    assert training_summary(tmp_path, selection=selection, comparison={'qualified': False})['status'] == 'final_validation_failed'
    summary = training_summary(tmp_path, selection={'state': 'rejected'})
    assert summary['status'] == 'flight_selection_failed' and all(row['selected'] is None for row in summary['rows'])


def test_training_summary_follows_the_feedback_gate_and_the_search_receipt(tmp_path):
    """The lowest action error does not win when its feedback gate failed; the receipt's selection is shown."""
    from autonomous.behavior_cloning.automl_settings import training_space

    space = training_space()
    parameters = {name: item['value'] for name, item in space.items()}
    trials = [dict(index=0, state='completed', parameters=parameters, validation_mse=.01, best_epoch=9,
                   feedback_gate='failed'),
              dict(index=1, state='completed', parameters={**parameters, 'hidden_width': 256}, validation_mse=.02,
                   best_epoch=12, feedback_gate='passed')]
    receipt = {'state': 'running', 'settings': {'space': space}, 'trials': trials}
    atomic_json(tmp_path / 'automl_search.json', receipt)
    summary = training_summary(tmp_path)
    assert summary['status'] == 'best_observed' and summary['trial'] == 1
    receipt.update(state='completed', selected=1)
    atomic_json(tmp_path / 'automl_search.json', receipt)
    summary = training_summary(tmp_path)
    assert summary['status'] == 'training_selected' and summary['trial'] == 1
    assert {row['name']: row['selected'] for row in summary['rows']}['hidden_width'] == 256
    trials[1]['feedback_gate'] = 'failed'
    receipt.update(state='failed', selected=None)
    atomic_json(tmp_path / 'automl_search.json', receipt)
    summary = training_summary(tmp_path)
    assert summary['status'] == 'training_gate_failed' and summary['trial'] is None
    atomic_json(tmp_path / 'training_report.json', {'hidden_sizes': [64], 'best_validation_recorded_mse': .004,
        'splits': {'train': {'relabelled': {'kept': 10}}, 'validation': {'relabelled': {'kept': 2}}},
        'feedback_sensitivity': {
        'status': 'failed', 'failures': ['velocity_x_+0.01mps force: gain median 0.0100 outside (0.6, 1.4)'],
        'skipped_probes': ['range_-0.10m force (12 unsaturated rows)']}})
    assert training_summary(tmp_path)['feedback_gate'] == {
        'status': 'failed', 'failed': True,
        'failures': ['velocity_x_+0.01mps force: gain median 0.0100 outside (0.6, 1.4)'],
        'skipped_probes': ['range_-0.10m force (12 unsaturated rows)']}
    summary = training_summary(tmp_path)
    assert summary['relabelled_rows'] == {'train': 10, 'validation': 2} and summary['validation_recorded_mse'] == .004
    assert feedback_gate_summary({'status': 'not_evaluated', 'failures': ['only 12 inspection rows']}) == {
        'status': 'not_evaluated', 'failed': False, 'failures': ['only 12 inspection rows'], 'skipped_probes': []}
    assert feedback_gate_summary(None) is None


def test_legacy_model_summary_does_not_invent_missing_search_ranges(tmp_path):
    atomic_json(tmp_path / 'training_report.json', {'hidden_sizes': [64, 64],
                'learning_rate': .0003, 'batch_size': 128, 'weight_decay': 0, 'best_validation_mse': .2})
    summary = training_summary(tmp_path)
    assert summary['status'] == 'saved_model'
    assert all(row['initial'] is None and row['range'] is None and row['choices'] is None for row in summary['rows'])
    assert {row['name']: row['selected'] for row in summary['rows']}['hidden_width'] == 64
    assert summary['feedback_gate'] is None and summary['relabelled_rows'] is None


def test_collection_progress_includes_live_batch_without_double_counting(manager, monkeypatch):
    monkeypatch.setattr(manager.backend, 'query_job', lambda _: 'RUNNING')
    learning = LearningTasks(manager)
    task = learning.start({'stage': 'optimize', 'run_all': True, 'settings': {'scene': 'simple'}})
    folder = learning._folder(task['id'])
    atomic_json(folder / 'collect/collection_progress.json', {
        'state': 'running', 'round': 1, 'active_batch': 'batch_01_15000', 'episode_steps': 15000,
        'base_steps': 12000, 'recorded_before_batch': 1,
        'quotas': {'nominal': 1, 'hover': 1}, 'qualified': {'nominal': 1, 'hover': 0}})
    saved = {'episode': 1, 'qualified': True, 'completed': True, 'scenario_family': 'nominal'}
    atomic_json(folder / 'collect/dataset/manifest.json', {'episodes': [saved]})
    batch = folder / 'collect/batch_01_15000'
    atomic_json(batch / 'experiment.json', {'scenarios': [{'name': 'hover_1'}]})
    entry = {'episode': 1, 'qualified': True, 'completed': True, 'seed': 51, 'samples': 3}
    atomic_json(batch / 'dataset/manifest.json', {'episodes': [entry]})
    atomic_json(batch / 'metrics/status.json', {'latest': {'episode_id': 1, 'step': 4200, 'phase': 'hover'}})
    item = learning.get(task['id'])
    assert len(item['collect_progress']['episodes']) == 2
    assert item['collection_progress']['current_episode'] == 2
    assert item['collection_progress']['current_step'] == 4200
    assert item['collection_progress']['qualified']['hover'] == 1
    # After merging, the still-visible active receipt must not append the same episode again.
    atomic_json(folder / 'collect/dataset/manifest.json', {'episodes': [saved, entry]})
    assert len(learning.get(task['id'])['collect_progress']['episodes']) == 2


def test_selected_search_scenarios_and_bounds_preserve_fixed_contract():
    options = validate_learning_settings({"scene": "simple", "scenarios": ["nominal", "maneuvers"],
                                          "validation_episodes": 8})
    settings = validate_settings(p1.optimization_settings(options))
    assert len(settings["bounds"]) == 14
    assert "orbit_speed_mps" in settings["bounds"]
    assert {s["name"].rsplit("_", 1)[0] for s in settings["scenarios"]} == {"nominal", "maneuvers"}
    for name in ("max_thrust_n", "max_torque_nm"):
        assert name in settings["bounds"] and name in settings["initial_parameters"]
    collect = selected_scenarios(options["seed"] + 200000, options["scenarios"], 7, episode_steps=options["steps"])
    assert len(collect) == 7 and len({s["seed"] for s in collect}) == 7
    assert not {s["seed"] for s in collect} & {s["seed"] for s in settings["validation_scenarios"]}


def test_submission_freezes_inputs_and_blocks_duplicate_or_live_flight(manager, monkeypatch):
    monkeypatch.setattr(manager.backend, "query_job", lambda _: "PENDING")
    learning = LearningTasks(manager)
    body = {"stage": "optimize", "run_all": True, "settings": {"scene": "simple"}}
    task = learning.start(body)
    body["settings"]["scene"] = "solar"
    assert task["settings"]["scene"] == "simple"
    assert task["stages"] == ["optimize", "collect", "train", "dagger", "validate"]      # DAgger is on by default
    assert task["entrypoint"] == task["storage_layout"] == manager.storage.layout
    assert task["storage_root"] == str(manager.storage.root)
    submit = next(call for call in manager.calls if call[0][0] == "sbatch")
    assert submit[0][:2] == ["sbatch", "--parsable"]
    assert "--gres=shard:6" in submit[0] and "BC_WORKFLOW_REQUEST" in submit[1]["env"]
    assert not any(k.startswith("SLURM_") for k in submit[1]["env"])
    with pytest.raises(ValueError, match="current learning"):
        learning.start(body)
    with pytest.raises(ValueError, match="current learning"):
        manager.start({"scene": "simple", "stream": False})
    learning.cancel(task["id"])
    assert manager.calls[-1][0] == ["scancel", task["job_id"]]


def test_local_preview_and_missing_artifact_do_not_create_job(manager, monkeypatch):
    learning = LearningTasks(manager)
    monkeypatch.setattr(manager.backend, "capabilities", lambda: {"slurm": False})
    with pytest.raises(ValueError, match="Local preview"):
        learning.start({"stage": "optimize"})
    with pytest.raises(ValueError, match="preceding result"):
        learning.start({"stage": "train"})
    assert not manager.calls and not learning.overview()["tasks"]
    with pytest.raises(ValueError, match="Invalid learning job ID"):
        learning.get("../outside")


def test_artifact_hash_and_dataset_qualification(tmp_path):
    folder = tmp_path / "dataset"
    folder.mkdir()
    manifest = {"schema": "jwst-bc-demonstrations-v1", "status": "recording", "episodes": []}
    atomic_json(folder / "manifest.json", manifest)
    with pytest.raises(ValueError, match="completed BC"):
        artifact_reference("dataset", folder)
    manifest.update(status="completed", episodes=[{"qualified": True, "completed": True}] * 3)
    atomic_json(folder / "manifest.json", manifest)
    ref = artifact_reference("dataset", folder)
    assert verify_reference(ref) == folder
    manifest["extra"] = "changed after submission"
    atomic_json(folder / "manifest.json", manifest)
    with pytest.raises(ValueError, match="changed after submission"):
        verify_reference(ref)


def test_model_history_polling_reuses_unchanged_hash_and_keeps_parent_lineage(manager, tmp_path, monkeypatch):
    from interface import learning_tasks

    model = tmp_path / "saved_model"
    parent = {"path": str(tmp_path / "parent/policy.pt"), "sha256": "parent", "optimizer": "reset"}
    atomic_json(model / "training_report.json", {"continuation_parent": parent})
    atomic_json(model / "bc_run_config.json", {"controller": "bc"})
    atomic_json(model / "learning_context.json", {"dataset": {"path": str(tmp_path / "dataset")}})
    (model / "policy.pt").write_bytes(b"fixture weights")
    tasks = LearningTasks(manager)
    reference = tasks.register("model", model)
    actual, calls = learning_tasks.artifact_reference, []

    def counted(kind, directory):
        calls.append((kind, str(directory)))
        return actual(kind, directory)

    monkeypatch.setattr(learning_tasks, "artifact_reference", counted)
    for _ in range(2):
        shown = tasks.overview()["model_summaries"][reference["path"]]
        assert shown["continuation_parent"] == parent and shown["lineage"]["dataset"]["path"].endswith("dataset")
    assert len(calls) == 1
    (model / "policy.pt").write_bytes(b"changed fixture weights")
    shown = tasks.overview()["model_summaries"][reference["path"]]
    assert "changed after submission" in shown["error"] and len(calls) == 2


@pytest.mark.parametrize("purpose", ["cpu_compatibility", "region_static", "region_dynamic"])
def test_model_check_of_old_model_does_not_replace_latest_training_selection(manager, tmp_path, purpose):
    models = []
    for name in ("older_A", "newer_B"):
        folder = tmp_path / name
        atomic_json(folder / "training_report.json", {})
        atomic_json(folder / "bc_run_config.json", {"controller": "bc"})
        (folder / "policy.pt").write_bytes(name.encode())
        models.append(artifact_reference("model", folder))
    for created, (task_purpose, model) in enumerate((("training", models[0]), ("training", models[1]),
                                                    (purpose, models[0])), 1):
        task_id, folder = manager.storage.create("learning", "bc_train")
        atomic_json(folder / "request.json", {"id": task_id, "created_at": created,
            "settings": SETTINGS, "purpose": task_purpose, "inputs": {"model": model} if created == 3 else {},
            "stages": ["validate" if created == 3 else "train"], "state": "completed", "job_id": None,
            "artifacts": {"model": model}, "stage_artifacts": {"validate": {"model": model}} if created == 3 else {}})
    learning = LearningTasks(manager)
    shown = learning.overview()
    assert shown["tasks"][0]["purpose"] == purpose
    assert shown["scenario_families"] == ["nominal", "maneuvers", "viewpoint"]
    assert [ref["path"] for ref in shown["artifacts"] if ref["kind"] == "model"] == [
        models[1]["path"], models[0]["path"]]
    # The CLI's omitted --model resolves through the same order as the Dashboard's "Use latest".
    assert latest_artifact(learning.storages, "model")["path"] == models[1]["path"]
    assert latest_artifact(learning.storages, "teacher") is None


def test_overview_publishes_integer_ranges_and_stage_inputs(manager):
    from interface.learning_requests import INTEGER_RANGES

    shown = LearningTasks(manager).overview()
    assert shown["integer_ranges"] == {name: list(bounds) for name, bounds in INTEGER_RANGES.items()}
    assert (shown["integer_ranges"]["steps"], shown["integer_ranges"]["training_trials"],
            shown["integer_ranges"]["seed"]) == ([1000, 24000], [1, 100], [0, 2000000000])
    assert all(shown["integer_ranges"][field] == [1, 256]
               for field in ("episodes", "validation_episodes", "dagger_episodes"))
    assert shown["stage_inputs"] == {"optimize": [], "collect": ["teacher"], "train": ["dataset"],
                                     "dagger": ["model"], "validate": ["model"]}
    assert shown["settings"]["steps"] % 1000 == 0          # a 1000-step slider over the published range reaches it


def test_overview_sends_workbench_fields_while_get_keeps_full_records(manager):
    """The 4 s overview carries what bc_workbench.js reads (overview_view); get() and the CLI status read all."""
    task_id, folder = manager.storage.create("learning", "bc_pipeline")
    stages = ["optimize", "collect", "dagger", "validate"]
    atomic_json(folder / "request.json", {"id": task_id, "created_at": 1, "settings": SETTINGS, "stages": stages,
                                          "state": "completed", "job_id": None, "inputs": {}})
    atomic_json(folder / "progress.json", {"state": "completed", "stage": "validate", "completed_stages": stages})
    episode = {"scenario": "maneuvers_1", "seed": 7, "feasible": True, "constraints": {"safety": 0.0, "pointing": -.2},
               "translation_impulse_ns": 12.5, "qualification_coverage": .97, "steps": 900, "schedule": [[1, 2]],
               "timings": {"coverage_seconds": 80.0, "hover_seconds": 3.0}, "task_completion": None,
               "peak_limit_fractions": {"speed": .5, "angular_rate": .2},
               "hover_segments": [{"interrupted": False, "settle_s": 2.0, "stable_s": 5.5, "duration_s": 9.0}],
               "summary": {"standoff_mae_m": .1, "p95_pointing_error_deg": 1.2, "episode_return": 3.0}}
    shown_episode = {key: episode[key] for key in ("scenario", "seed", "feasible", "constraints", "task_completion",
                                                  "translation_impulse_ns", "qualification_coverage")}
    shown_episode.update(timings={"coverage_seconds": 80.0}, peak_limit_fractions={"speed": .5, "angular_rate": .2},
                         hover_segments=[{"interrupted": False, "settle_s": 2.0, "stable_s": 5.5}],
                         summary={"standoff_mae_m": .1, "p95_pointing_error_deg": 1.2})
    row = {"scenario": "maneuvers_1", "family": "maneuvers", "metric": "hover_seconds", "seed": 7, "ratio": 1.1,
           "baseline_seconds": 3.0, "candidate_seconds": 3.3, "skipped": None, "quality_pass": True, "coverage": 1.0,
           "schedule_complete": True, "qualified": True, "executed": [{"command": "hover", "step": 5}]}
    shown_row = {key: value for key, value in row.items() if key not in ("qualified", "executed")}
    result = {"feasible": True, "evaluation_value": .9, "objective": 1.0, "policy_reward": 3.0,
              "family_scores": {"maneuvers": {"score": .9}}, "episodes": [episode], "time_comparison": [row]}
    atomic_json(folder / "optimize/search.json", {"settings": {"budget": 2, "experiment": {"cases": list(range(50))}},
        "importance": {"velocity_gain_per_s": .4},
        "trials": [{"index": 0, "parameters": {"velocity_gain_per_s": .8}, "result": result}, {"index": 1}]})
    perturbation = {"enabled": True, "burst_count": 2, "perturbed_steps": 40, "bursts": [[100, 120], [300, 320]]}
    demonstration = {"episode": 1, "scenario_family": "viewpoint", "scenario_variant": "mixed", "samples": 900,
                     "qualified": True, "completed": True, "rejection_reasons": [], "sha256": "0" * 64,
                     "recovery_perturbation": perturbation, "assessment": episode}
    atomic_json(folder / "collect/dataset/manifest.json", {"provenance": {"scene": "x" * 500},
                                                           "episodes": [demonstration]})
    model = {"kind": "model", "path": str(folder / "model")}
    rollout = {"episode_count": 3, "feasible": False, "episodes": [{**episode, "feasible": value}
                                                                   for value in (True, False, True)]}
    rounds = [{"round": 1, "model": model, "rollout": rollout, "scenarios": [{"name": "maneuvers_1", "seed": 7}],
               "new_samples": 10, "training_samples": 30, "validation_mse": .01}]
    progress = {"state": "completed", "round": 1, "rounds": 1, "phase": "completed", "model": model,
                "input_model": model, "round_results": rounds}
    atomic_json(folder / "dagger/dagger_progress.json", progress)
    atomic_json(folder / "dagger/result.json", {"model": model, "selected_round": 1, "rounds": rounds})
    selection = {"state": "selected", "selected": 0, "candidates": [{"index": 0, "qualified": True,
        "directory": str(folder / "validate/candidate_0000"), "scenarios": [{"name": "maneuvers_1", "seed": 7}],
        "flight_comparison": {"evaluation_value": .8, "episodes": [episode]}}]}
    curve = {"step": 1, "standoff_error_m": .1, "speed_mps": .2, "camera_pointing_error_deg": .3, "coverage": .4}
    comparison = {"qualified": True, "limits": {}, "flight_backend": "gpu_batch", "model": model,
                  "episode_budget": {"steps": 900}, "capabilities": {"nominal": True}, "candidate_selection": selection,
                  "scenarios": [{"name": "maneuvers_1", "seed": 7, "base_steps": 900,
                                 "commands": [{"command": "hover", "phase": "inspect", "delay_steps": 5}]}],
                  "reports": {policy: {"plan": {"cases": [1]}, "episodes": [episode], "aggregate": {"mean": 1}}
                              for policy in ("teacher", "bc", "original_bc")},
                  "aggregate": {"bc": {"episodes": [episode]}},
                  "flight_comparison": {"episodes": [episode], "time_comparison": [row]},
                  "dagger_comparison": {side: {"episodes": [episode], "time_comparison": [row]}
                                        for side in ("before", "after")},
                  "curves": {policy: [curve] for policy in ("teacher", "bc", "original_bc")}}
    atomic_json(folder / "validate/comparison.json", comparison)
    atomic_json(folder / "validate/candidate_selection.json", selection)
    atomic_json(folder / "validate/candidate_0000/flight/comparison.json", comparison)
    learning = LearningTasks(manager)

    full = learning.get(task_id)
    assert full["optimize_progress"]["trials"][0]["result"]["episodes"] == [episode]
    assert full["collect_progress"]["episodes"] == [demonstration] and full["dagger_result"]["rounds"] == rounds
    assert full["validate_progress"]["aggregate"] == comparison["aggregate"]
    shown = next(task for task in learning.overview()["tasks"] if task["id"] == task_id)
    assert {key: shown[key] for key in ("state", "stages", "completed_stages", "recovery", "history_id")} == {
        key: full[key] for key in ("state", "stages", "completed_stages", "recovery", "history_id")}
    assert shown["optimize_progress"] == {"settings": {"budget": 2}, "importance": {"velocity_gain_per_s": .4},
        "trials": [{"index": 0, "result": {key: result[key] for key in ("feasible", "evaluation_value", "objective",
                                                                         "family_scores", "policy_reward")}},
                   {"index": 1}]}
    assert shown["collect_progress"] == {"episodes": [{
        **{key: demonstration[key] for key in ("episode", "scenario_family", "scenario_variant", "samples",
                                                "qualified", "completed", "rejection_reasons")},
        "recovery_perturbation": {"enabled": True, "burst_count": 2, "perturbed_steps": 40}}]}
    # A round's 96 BC flights arrive as two counts; result.json repeats the rounds the progress already carries.
    shown_round = {"round": 1, "new_samples": 10, "training_samples": 30, "validation_mse": .01,
                   "rollout": {"episode_count": 3, "qualified": 2}}
    assert shown["dagger_progress"] == {"state": "completed", "round": 1, "rounds": 1, "phase": "completed",
                                        "model": model, "round_results": [shown_round]}
    assert shown["dagger_result"] == {"model": model}
    assessed = shown["validate_progress"]
    recorded = full["validate_progress"]["reports"]["bc"]["episodes"][0]["maneuver_outcomes"]
    outcomes = {group: {key: value for key, value in outcome.items() if key in ("status", "interrupted")}
                for group, outcome in recorded.items()}
    assert set(outcomes) == {"hover_continue", "abort_return", "viewpoint"}
    assert assessed["reports"] == {policy: {"episodes": [{**shown_episode, "maneuver_outcomes": outcomes}]}
                                   for policy in ("teacher", "bc", "original_bc")}
    assert assessed["scenarios"] == [{"name": "maneuvers_1", "seed": 7, "commands": [{"command": "hover"}]}]
    assert assessed["flight_comparison"] == {"time_comparison": [shown_row]}
    assert assessed["dagger_comparison"] == {side: {"time_comparison": [shown_row]} for side in ("before", "after")}
    assert assessed["curves"] == {policy: [{key: curve[key] for key in ("step", "standoff_error_m", "speed_mps",
                                                                        "camera_pointing_error_deg")}]
                                  for policy in ("teacher", "bc")}
    ranking = {"selected": 0, "candidates": [{"index": 0, "qualified": True,
                                              "flight_comparison": {"evaluation_value": .8}}]}
    assert assessed["candidate_selection"] == shown["selection_progress"] == ranking
    assert {key: assessed[key] for key in ("qualified", "limits", "flight_backend", "model", "episode_budget",
                                           "capabilities")} == {key: comparison[key] for key in (
        "qualified", "limits", "flight_backend", "model", "episode_budget", "capabilities")}
    assert shown["development_comparisons"] == [{"index": 0, "comparison": assessed}]
    # Older progress without round results leaves the rounds table to result.json.
    atomic_json(folder / "dagger/dagger_progress.json", {key: value for key, value in progress.items()
                                                         if key != "round_results"})
    shown = next(task for task in learning.overview()["tasks"] if task["id"] == task_id)
    assert shown["dagger_result"] == {"model": model, "rounds": [shown_round]}


def test_parameter_summary_uses_measured_feasible_set_and_frozen_run_settings(tmp_path):
    settings = p1.optimization_settings(validate_learning_settings({"scene": "simple"}))
    atomic_json(tmp_path / "settings.json", settings)
    empty = optimization_summary(tmp_path)
    assert len(empty["rows"]) == 14 and all(row["selected"] is None for row in empty["rows"])
    start = settings["initial_parameters"]
    orbit_row = next(row for row in empty["rows"] if row["name"] == "orbit_speed_mps")
    assert orbit_row["initial"] == .5 and orbit_row["range"] == settings["bounds"]["orbit_speed_mps"]
    good = {**start, "max_thrust_n": start["max_thrust_n"] * 1.1,
            "max_torque_nm": start["max_torque_nm"] * .9}
    trials = [
        {"index": 0, "parameters": start, "result": {"objective": 8, "feasible": True}},
        {"index": 1, "parameters": good, "result": {"objective": 9, "feasible": True}},
        {"index": 2, "parameters": start, "result": {"objective": 999, "feasible": False}},
        {"index": 3, "parameters": start, "result": None},
    ]
    atomic_json(tmp_path / "search.json", {"trials": trials})
    summary = optimization_summary(tmp_path)
    assert summary["best_trial"] == 1 and summary["status"] == "feasible_unvalidated"
    rows = {row["name"]: row for row in summary["rows"]}
    for name in ("max_thrust_n", "max_torque_nm"):
        assert rows[name]["selected"] == good[name]
        assert rows[name]["initial"] == start[name] and rows[name]["range"] == settings["bounds"][name]
    # The finalized choice must win over a different search-history winner, even if validation failed.
    atomic_json(tmp_path / "result.json", {"status": "validation_failed", "teacher_exported": False,
                                           "best_trial": 0, "parameters": start,
                                           "validation": {"candidate": {"feasible": False, "objective": -2}}})
    final = optimization_summary(tmp_path)
    assert final["best_trial"] == 0 and final["search_result"]["objective"] == 8
    assert final["status"] == "validation_failed" and not final["teacher_exported"]
    assert {row["name"]: row["selected"] for row in final["rows"]} == start


def test_registered_teacher_summary_uses_export_and_detects_changed_metadata(manager, tmp_path):
    settings = p1.optimization_settings(validate_learning_settings({"scene": "simple"}))
    # Historical export: only one searched parameter, explicit fixed thrust, no saved search history.
    settings["bounds"] = {"velocity_gain_per_s": [.4, 1.2]}
    settings["initial_parameters"] = {}
    settings["fixed_parameters"] = {"max_thrust_n": .75}
    folder = exported_teacher(tmp_path / "saved_teacher", settings, {"max_thrust_n": .75, "velocity_gain_per_s": .9})
    learning = LearningTasks(manager)
    ref = learning.register("teacher", folder)
    summary = learning.overview()["teacher_summaries"][ref["path"]]
    rows = {row["name"]: row for row in summary["rows"]}
    assert rows["max_thrust_n"]["selected"] == .75 and rows["max_thrust_n"]["range"] is None
    assert rows["velocity_gain_per_s"]["selected"] == .9
    assert rows["max_torque_nm"]["selected"] == settings["base_config"]["mission"]["max_torque_nm"]
    # The overview's teacher card keeps the parameter rows; the full summary (get) keeps the export flags.
    assert len(rows) == 14 and "search_result" not in summary and "teacher_exported" not in summary
    job_id = "4" * 32
    job = learning.root / job_id
    job.mkdir()
    atomic_json(job / "request.json", {"id": job_id, "state": "completed", "created_at": 1,
                                        "stages": ["collect"], "inputs": {"teacher": ref}})
    recorded = learning.get(job_id)["collection_teacher_summary"]
    assert recorded["path"] == ref["path"] and recorded["teacher_exported"]
    assert next(row for row in recorded["rows"] if row["name"] == "max_thrust_n")["selected"] == .75
    atomic_json(folder / "teacher_experiment.json", {"parameters": {"max_thrust_n": .95}})
    assert "changed after submission" in learning.overview()["teacher_summaries"][ref["path"]]["error"]
    assert "changed after submission" in learning.get(job_id)["collection_teacher_summary"]["error"]


def test_worker_always_invokes_automl_with_all_training_dimensions(tmp_path, monkeypatch):
    import torch
    calls = []
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(worker, "verify_reference", lambda _: tmp_path)
    monkeypatch.setattr(p3, "tune_bc", lambda *args, **kwargs: calls.append((args, kwargs)))
    monkeypatch.setattr(worker, "artifact_reference", lambda kind, path: {"kind": kind, "path": str(path)})
    atomic_json(tmp_path / "manifest.json", {"episodes": [{"seed": 31}]})
    reference = {"kind": "dataset", "path": str(tmp_path)}
    atomic_json(tmp_path / "learning_context.json", {"teacher": {"path": "teacher"}, "excluded_seeds": [30, 31]})
    request = tmp_path / "request.json"
    atomic_json(request, {"settings": {}, "stages": ["train"], "inputs": {"dataset": reference}})
    result = worker.run_workflow(request, validate_settings=validate_learning_settings, services=services())
    assert len(calls) == 1 and calls[0][1]["device"] == "cuda:0"
    from autonomous.behavior_cloning.automl_settings import TRAINING_PARAMETERS, training_space
    assert set(training_space(calls[0][1]["space"])) == set(TRAINING_PARAMETERS) == {
        "learning_rate", "hidden_width", "hidden_layers", "batch_size", "weight_decay"}
    assert calls[0][1]["trials"] == SETTINGS["training_trials"]
    assert result["completed_stages"] == ["train"] and result["state"] == "completed"
    assert result["artifacts"]["model"]["path"] == str(tmp_path / "train")
    lineage = json.loads((tmp_path / "train/learning_context.json").read_text())
    assert lineage == {"teacher": {"path": "teacher"}, "dataset": reference, "excluded_seeds": [30, 31]}


def test_pipeline_stops_before_collection_if_teacher_rejected(tmp_path, monkeypatch):
    request = tmp_path / "request.json"
    atomic_json(request, {"settings": SETTINGS, "inputs": {}, "stages": ["optimize", "collect", "train"]})
    monkeypatch.setattr(p1, "run_study", lambda *a, **k: {"teacher_exported": False, "reason": "unsafe"})
    monkeypatch.setattr(p2, "collect_demonstrations", lambda *a, **k: pytest.fail("Collection must not run"))
    with pytest.raises(ValueError, match="unsafe"):
        worker.run_workflow(request, validate_settings=validate_learning_settings, services=services())
    progress = json.loads((tmp_path / "progress.json").read_text())
    assert progress["state"] == "failed" and progress["completed_stages"] == []


def test_later_failure_retains_prior_artifact(tmp_path, monkeypatch):
    request = tmp_path / "request.json"
    atomic_json(request, {"settings": SETTINGS, "inputs": {}, "stages": ["optimize", "collect"]})
    teacher = {"kind": "teacher", "path": "qualified-teacher"}
    monkeypatch.setattr(p1, "run_study", lambda *a, **k: {"teacher_exported": True})
    monkeypatch.setattr(worker, "artifact_reference", lambda *a: teacher)
    def fail_collection(*args, **kwargs):
        raise RuntimeError("capture interrupted")
    monkeypatch.setattr(p2, "collect_demonstrations", fail_collection)
    with pytest.raises(RuntimeError):
        worker.run_workflow(request, validate_settings=validate_learning_settings, services=services())
    progress = json.loads((tmp_path / "progress.json").read_text())
    assert progress["artifacts"]["teacher"] == teacher
    assert progress["completed_stages"] == ["optimize"]


@pytest.mark.parametrize("fail_training", [False, True])
def test_managed_stage_retains_coordinator_progress_while_running(tmp_path, monkeypatch, fail_training):
    teacher = {"kind": "teacher", "path": "qualified-teacher"}
    dataset = {"kind": "dataset", "path": "qualified-dataset"}
    model = {"kind": "model", "path": "trained-model"}
    prior = {"completed_stages": ["optimize", "collect"], "artifacts": {"teacher": teacher, "dataset": dataset},
             "stage_timings": {"optimize": {"elapsed_seconds": 12}, "collect": {"elapsed_seconds": 30}},
             "stage_artifacts": {"optimize": {"teacher": teacher}, "collect": {"dataset": dataset}}}
    request = tmp_path / "gpu_stage_request.json"
    atomic_json(request, {"settings": SETTINGS, "inputs": prior["artifacts"], "stages": ["train"],
                          "prior_workflow_progress": prior})

    def train(*args, **kwargs):
        running = json.loads((tmp_path / "progress.json").read_text())
        assert running["state"] == "running" and running["stage"] == "train"
        assert {key: running[key] for key in prior} == prior
        if fail_training:
            raise RuntimeError("training interrupted")
        return model

    monkeypatch.setattr(p3, "run_training_search", train)
    if fail_training:
        with pytest.raises(RuntimeError, match="training interrupted"):
            worker.run_workflow(request, validate_settings=validate_learning_settings, services=services())
    else:
        worker.run_workflow(request, validate_settings=validate_learning_settings, services=services())
    progress = json.loads((tmp_path / "progress.json").read_text())
    assert progress["state"] == ("failed" if fail_training else "completed")
    assert progress["completed_stages"] == prior["completed_stages"] + ([] if fail_training else ["train"])
    for field in ("artifacts", "stage_timings", "stage_artifacts"):
        assert {key: progress[field][key] for key in prior[field]} == prior[field]
    if not fail_training:
        assert progress["stage_artifacts"]["train"] == {"model": model}


def test_standalone_workflow_does_not_inherit_previous_output_progress(tmp_path, monkeypatch):
    request = tmp_path / "request.json"
    atomic_json(request, {"settings": SETTINGS, "inputs": {}, "stages": ["optimize"]})
    atomic_json(tmp_path / "progress.json", {"state": "completed", "completed_stages": ["optimize", "collect"],
                                           "artifacts": {"dataset": {"path": "old-dataset"}}})
    monkeypatch.setattr(p1, "run_study", lambda *a, **k: {"teacher_exported": False, "reason": "unsafe"})
    with pytest.raises(ValueError, match="unsafe"):
        worker.run_workflow(request, validate_settings=validate_learning_settings, services=services())
    progress = json.loads((tmp_path / "progress.json").read_text())
    assert progress["completed_stages"] == [] and progress["artifacts"] == {}


def test_gpu_training_never_falls_back_to_cpu(tmp_path, monkeypatch):
    import torch
    monkeypatch.setattr(worker, "verify_reference", lambda _: tmp_path)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    with pytest.raises(RuntimeError, match="CUDA is unavailable"):
        p3.run_training_search({}, SETTINGS, tmp_path / "model", services=services())


def test_comparison_trace_is_bounded_and_uses_recorded_field_names(tmp_path):
    path = tmp_path / "telemetry.csv"
    path.write_text("episode_id,step,speed_mps,standoff_error_m,camera_pointing_error_deg\n"
                    + "".join(f"1,{n},0.8,0.1,1.2\n" for n in range(1, 1001)) + "2,1,99,99,99\n")
    curve = p4.comparison_curve(path)
    assert len(curve) <= 400
    assert curve[0]["camera_pointing_error_deg"] == 1.2 and all(r["speed_mps"] == .8 for r in curve)


def test_accounting_failure_does_not_appear_completed(manager, monkeypatch):
    monkeypatch.setattr(manager.backend, "query_job", lambda _: "PENDING")
    learning = LearningTasks(manager)
    task = learning.start({"stage": "optimize"})
    monkeypatch.setattr(manager.backend, "query_job", lambda _: "TIMEOUT")
    assert learning.get(task["id"])["state"] == "interrupted"


def test_learning_http_requires_token_and_rejects_cross_origin(manager, monkeypatch):
    import threading
    import urllib.request
    import urllib.error
    from interface.dashboard.dashboard_web import make_server

    monkeypatch.setattr(manager.backend, "query_job", lambda _: "PENDING")
    server = make_server(manager, port=0)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    url = f"http://127.0.0.1:{server.server_port}"
    try:
        boot = json.load(urllib.request.urlopen(url + "/api/config"))
        assert json.load(urllib.request.urlopen(url + "/api/learning"))["tasks"] == []
        data = json.dumps({"stage": "optimize"}).encode()
        for headers in ({}, {"X-JWST-Token": boot["token"], "Origin": "https://other.example"}):
            with pytest.raises(urllib.error.HTTPError) as exc:
                urllib.request.urlopen(urllib.request.Request(url + "/api/learning", data=data, headers=headers))
            assert exc.value.code == 403
        request = urllib.request.Request(url + "/api/learning", data=data,
                                         headers={"X-JWST-Token": boot["token"]})
        task = json.load(urllib.request.urlopen(request))
        assert task["stages"] == ["optimize"] and task["state"] == "queued"
        log_url = url + f"/api/learning/{task['id']}/log"
        assert "not written a log" in json.load(urllib.request.urlopen(log_url))["text"]
        (manager.storage.directory(task["id"], "learning") / "worker.log").write_text("x" * 100000 + "finished tail")
        log = json.load(urllib.request.urlopen(log_url))["text"]
        assert 30000 <= len(log) <= 65536 and log.endswith("finished tail")
        assert log.startswith('worker.log\n')
    finally:
        server.shutdown()
        server.server_close()
        thread.join(3)


def test_learning_shell_uses_gpu_allocation_and_request_file(launch, tmp_path):
    request = tmp_path / "request with spaces.json"
    request.write_text("{}")
    result, allocation, step, argv = launch(launcher="run_batch.sbatch", allocated="shard:user:4",
                                           BC_WORKFLOW_REQUEST=request.as_posix())
    assert result.returncode == 0, result.stderr
    assert "launchers.run_bc_workflow" in argv
    assert argv[argv.index("--request") + 1] == request.as_posix()
    assert "launchers.run_autonomous" not in argv


def test_paired_validation_uses_same_unseen_scenarios_and_correct_policy(tmp_path, monkeypatch):
    from copy import deepcopy
    from autonomous.environment.parameter_settings import GAIN_NAMES
    from autonomous.behavior_cloning.p1_automl_search import example_settings

    settings = example_settings(scene="simple")
    parameters = {name: settings["base_config"]["scripted"][name] for name in GAIN_NAMES}
    teacher = exported_teacher(tmp_path / "teacher", settings, parameters)
    model = tmp_path / "model"
    model.mkdir()
    config = deepcopy(settings["base_config"])
    config.update(controller="bc", checkpoint=str(model / "policy.pt"))
    report = {"teacher": {"parameters": parameters}, "mission_contract": config["mission"],
              "splits": {"train": {"seeds": [100]}, "validation": {"seeds": [101]}, "test": {"seeds": [102]}}}
    atomic_json(model / "bc_run_config.json", config)
    atomic_json(model / "training_report.json", report)
    (model / "policy.pt").write_bytes(b"fixture: fake runner never loads weights")
    calls = []
    class Runner:
        def __init__(self, settings, **kwargs):
            self.config = settings["base_config"]
        def run(self, directory, overrides, scenarios):
            calls.append((self.config["controller"], overrides, scenarios))
            metrics = directory / "metrics"
            metrics.mkdir(parents=True)
            atomic_json(metrics / "flight_assessment.json", {"episodes": [{"feasible": True}] * len(scenarios)})
            (metrics / "telemetry.csv").write_text(
                "episode_id,step,speed_mps,standoff_error_m,camera_pointing_error_deg\n1,1,0.8,0.1,1.2\n")
            from tests.autonomous.behavior_cloning.fixtures import measured_times
            return measured_times(scenarios)
    monkeypatch.setattr(native_flight_runner, "NativeFlightRunner", Runner)
    result = p4.validate_model(artifact_reference("model", model), artifact_reference("teacher", teacher),
                                   SETTINGS, tmp_path / "validation", services=services())
    assert result["qualified"] and [entry[0] for entry in calls] == ["scripted", "bc"]
    assert calls[0][2] == calls[1][2] and not set(calls[1][1]) & set(GAIN_NAMES)
    assert not {s["seed"] for s in calls[0][2]} & {100, 101, 102}
    report["teacher"]["parameters"]["velocity_gain_per_s"] += .1
    atomic_json(model / "training_report.json", report)
    with pytest.raises(ValueError, match="demonstration teacher"):
        p4.validate_model(artifact_reference("model", model), artifact_reference("teacher", teacher),
                              SETTINGS, tmp_path / "wrong_teacher", services=services())
    report["teacher"]["parameters"]["velocity_gain_per_s"] -= .1
    report["mission_contract"]["velocity_limit_mps"] = .4
    atomic_json(model / "training_report.json", report)
    with pytest.raises(ValueError, match="different control limits"):
        p4.validate_model(artifact_reference("model", model), artifact_reference("teacher", teacher),
                              SETTINGS, tmp_path / "wrong_speed_limit", services=services())


def test_active_job_check_reads_lifecycle_without_historical_stage_results(manager, monkeypatch):
    """Corrupt display-only output must not prevent a new task after a confirmed finished allocation."""
    learning = LearningTasks(manager)
    task = learning.start({"stage": "optimize", "settings": {"scene": "simple"}})
    folder = learning._folder(task["id"])
    request = json.loads((folder / "request.json").read_text())
    atomic_json(folder / "request.json", {**request, "state": "completed"})
    (folder / "optimize").mkdir()
    (folder / "optimize/search.json").write_text("unfinished display JSON")
    monkeypatch.setattr(learning, "overview", lambda: pytest.fail("Lifecycle checks must not build display history"))
    monkeypatch.setattr(learning, "get", lambda *_: pytest.fail("Lifecycle checks must not assemble stage results"))
    assert learning.status(task["id"])["state"] == "completed"
    assert learning.has_active_job() is False
    atomic_json(folder / "request.json", {**request, "state": "submission_unknown", "job_id": None})
    assert learning.has_active_job() is True


def test_active_job_check_keeps_unreadable_lifecycle_blocking(manager):
    """A missing display is harmless; an unreadable ownership/status receipt remains fail-closed."""
    learning = LearningTasks(manager)
    task = learning.start({"stage": "optimize", "settings": {"scene": "simple"}})
    (learning._folder(task["id"]) / "request.json").write_text("broken lifecycle receipt")
    with pytest.raises(ValueError, match="Cannot verify existing learning jobs"):
        learning.has_active_job()


def region_checked_model(directory, *, capabilities=EVERY_CAPABILITY, checks=(), scene="jwst"):
    """A saved model with Stage 5 capability records, the model checks it already passed and its scene."""
    from interface.run_config import validate_config

    saved_bc_model(directory, capabilities, checks)
    atomic_json(directory / "bc_run_config.json", validate_config({
        "controller": "bc", "checkpoint": str(directory / "policy.pt"), "stream": False, "capture": {"enabled": False},
        **({"scene": "simple"} if scene == "simple" else {"group1_scene_mode": scene})}))
    return directory


@pytest.fixture
def fresh_support():
    from interface import learning_results

    learning_results._maneuver_support.cache_clear()
    yield
    learning_results._maneuver_support.cache_clear()


def test_region_check_requests_need_their_prerequisite_capabilities(tmp_path, fresh_support):
    from autonomous.behavior_cloning.p5_region_checks import REGION_CHECK_STEPS, region_check_workload

    def request(purpose, model, **settings):
        return prepare_learning_request({"stage": "validate", "purpose": purpose, "inputs": {"model": str(model)},
                                         "settings": settings})

    unchecked = region_checked_model(tmp_path / "unchecked", capabilities={"nominal": True, "viewpoint": None})
    with pytest.raises(ValueError, match="passed: viewpoint"):
        request("region_static", unchecked)
    with pytest.raises(ValueError, match="JWST or Solar"):
        request("region_static", region_checked_model(tmp_path / "simple", scene="simple"))
    viewpoint = region_checked_model(tmp_path / "viewpoint")
    static = request("region_static", viewpoint)
    assert (static["stages"], static["purpose"], static["episode_plans"]) == (["validate"], "region_static", {})
    assert static["settings"]["flight_backend"] == "process" and static["settings"]["search_batch_size"] == 1
    cases = region_check_workload("region_static")
    assert cases["flights"] == 2 * cases["cases"] == 32 and cases["steps"] == REGION_CHECK_STEPS
    assert region_check_workload("region_dynamic") == {"cases": 8, "flights": 16, "steps": REGION_CHECK_STEPS}
    stage = static["time_budget"]["stages"]["validate"]
    assert (stage["work_units"], stage["launches"]) == (REGION_CHECK_STEPS * 32, 32)    # fixed cases, no maneuver allowance
    with pytest.raises(ValueError, match="passed: region_static"):
        request("region_dynamic", viewpoint)
    dynamic = request("region_dynamic", region_checked_model(tmp_path / "static", checks=("region_static",)))
    assert (dynamic["time_budget"]["stages"]["validate"]["launches"]
            == 2 * region_check_workload("region_dynamic")["cases"])
    for mistake in ({"flight_backend": "gpu_batch"}, {"search_batch_size": 4}, {"continue_from": "x.pt"}):
        with pytest.raises(ValueError, match="Model checks"):
            request("region_static", viewpoint, **mistake)
    with pytest.raises(ValueError, match="one frozen model"):
        prepare_learning_request({"stage": "optimize", "purpose": "region_static", "inputs": {"model": str(viewpoint)}})
    # Region check flights never export U2, so a U2 request is refused instead of silently dropped.
    for purpose in ("region_static", "region_dynamic"):
        with pytest.raises(ValueError, match="only the CPU compatibility check accepts u2_handoff"):
            request(purpose, viewpoint, u2_handoff=True)


def test_region_checks_run_only_for_models_published_in_this_output(manager, tmp_path, fresh_support):
    learning = LearningTasks(manager)
    imported = region_checked_model(tmp_path / "imported")
    with pytest.raises(ValueError, match="published in this output"):
        learning.start({"stage": "validate", "purpose": "region_static", "inputs": {"model": str(imported)}})
    assert not [call for call in manager.calls if call[0][0] == "sbatch"]
    source = region_checked_model(tmp_path / "source")
    published = manager.storage.publish_model(source, stage="validate", task_id="20261020_0900_bc_pipeline_1234")
    task = learning.start({"stage": "validate", "purpose": "region_static", "inputs": {"model": str(published)}})
    assert task["purpose"] == "region_static" and task["stages"] == ["validate"]
    folder = learning._folder(task["id"])
    atomic_json(folder / "validate/region_static_check.json", {"purpose": "region_static", "qualified": True,
                                                                 "cases": []})
    assert learning.get(task["id"])["region_check"]["qualified"] is True


def test_overview_publishes_region_check_prerequisites_and_component_scenes(manager, tmp_path, fresh_support):
    from autonomous.behavior_cloning.p5_validate_flight import REGION_CHECK_PREREQUISITES

    learning = LearningTasks(manager)
    paths = {scene: learning.register("model", region_checked_model(tmp_path / scene, scene=scene))["path"]
             for scene in ("jwst", "solar", "roman", "simple")}
    shown = learning.overview()
    assert shown["region_check_prerequisites"] == {
        "region_static": ["viewpoint"], "region_dynamic": ["viewpoint", "hover", "abort_return", "region_static"]}
    assert shown["region_check_prerequisites"] == {name: list(needs)
                                                   for name, needs in REGION_CHECK_PREREQUISITES.items()}
    # run_config decides which scenes fly Segment NBV; Step 6 reads it for the teacher and the model alike.
    assert {scene: shown["model_summaries"][path]["segment_available"] for scene, path in paths.items()} == {
        "jwst": True, "solar": True, "roman": False, "simple": False}


def test_overview_publishes_default_flight_check_limits_and_capability_labels(manager):
    from dataclasses import asdict
    from autonomous.behavior_cloning.flight_evaluation import AcceptanceLimits
    from autonomous.behavior_cloning.p5_validate_flight import CAPABILITIES, CAPABILITY_LABELS

    shown = LearningTasks(manager).overview()
    limits = shown["acceptance_limits"]
    assert limits == asdict(AcceptanceLimits()) == json.loads(json.dumps(limits))
    assert (limits["maximum_pointing_p95_deg"], limits["minimum_coverage"]) == (2.5, .95)
    assert shown["capability_labels"] == CAPABILITY_LABELS and list(shown["capability_labels"]) == list(CAPABILITIES)
    assert shown["command_family_labels"] == {"hover": "Hover", "abort_return": "Abort / Return",
                                              "region_launch": "Component inspection",
                                              "region_switch": "Component inspection in flight"}
