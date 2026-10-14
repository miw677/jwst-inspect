"""Fault-injection tests for committed BC cases, collection replay and frozen evaluation work."""
from copy import deepcopy
from pathlib import Path

import pytest
import torch

from autonomous.behavior_cloning.p1_automl_search import example_settings
from autonomous.behavior_cloning.p2_collect_demonstrations import collect_demonstrations
from autonomous.behavior_cloning.p2_dataset import DemonstrationWriter, load_demonstrations
from autonomous.behavior_cloning.p5_validate_flight import assess_model
from autonomous.behavior_cloning.workflow import WorkflowServices, artifact_reference
from autonomous.behavior_cloning.workflow_checkpoint import CaseCheckpoint, StageCheckpoint, scientific_options
from autonomous.environment.definitions import FreeFlyerConfig, ScriptedControllerConfig
from autonomous.evaluation.artifact_io import atomic_json, read_json
from interface.learning_requests import validate_learning_settings
from tests.autonomous.behavior_cloning.fixtures import measured_times, policy_inputs


def teacher_fixture(folder):
    settings = example_settings(scene="simple")
    for name, value in {"settings.json": settings, "teacher_run_config.json": settings["base_config"],
                        "teacher_experiment.json": {"parameters": {}}, "acceptance_limits.json": settings["limits"],
                        "result.json": {"teacher_exported": True}}.items():
        atomic_json(folder / name, value)
    return artifact_reference("teacher", folder), settings


def test_case_receipts_ignore_orphan_attempts_keep_order_and_verify_files(tmp_path):
    identity = {"cases": [{"seed": 14}, {"seed": 21}], "config": {"controller": "bc"}}
    first = CaseCheckpoint(tmp_path, identity)
    orphan = first.attempt_directory(0)
    (orphan / "partial.csv").write_text("uncommitted")
    finished = first.attempt_directory(1)
    evidence = finished / "result.json"
    atomic_json(evidence, {"completed": True})
    first.commit(1, {"seed": 21}, artifact_paths=[finished])
    resumed = CaseCheckpoint(tmp_path, identity, resume=True)
    assert resumed.pending() == [0] and resumed.load(1) == {"seed": 21}
    assert resumed.attempt_directory(0) != orphan
    evidence.write_text("edited")
    with pytest.raises(ValueError, match="artifact changed"):
        resumed.pending()


def test_stage_contract_requires_explicit_resume_and_rejects_changed_scientific_inputs(tmp_path):
    options = {"seed": 2, "batch_environments": 8, "checkpoint_every": 1, "flight_backend": "gpu_batch"}
    identity = scientific_options(options)
    StageCheckpoint(tmp_path, identity)
    with pytest.raises(FileExistsError, match="explicit resume"):
        StageCheckpoint(tmp_path, identity)
    StageCheckpoint(tmp_path, scientific_options({**options, "batch_environments": 32}), resume=True)
    with pytest.raises(ValueError, match="configuration changed"):
        StageCheckpoint(tmp_path, scientific_options({**options, "seed": 3}), resume=True)


def test_runtime_change_is_not_silently_resumed(tmp_path, monkeypatch):
    from autonomous.behavior_cloning import workflow_checkpoint

    StageCheckpoint(tmp_path, {"seed": 1})
    original = workflow_checkpoint.runtime_identity()
    monkeypatch.setattr(workflow_checkpoint, "runtime_identity", lambda: {**original, "python": "changed"})
    with pytest.raises(ValueError, match="configuration changed"):
        StageCheckpoint(tmp_path, {"seed": 1}, resume=True)


def test_workflow_recovers_stage_commit_even_if_progress_publication_was_interrupted(tmp_path, monkeypatch):
    from autonomous.behavior_cloning import p2_collect_demonstrations, workflow

    teacher, _ = teacher_fixture(tmp_path / "teacher")
    dataset = tmp_path / "data"
    atomic_json(dataset / "manifest.json", {"schema": "jwst-bc-demonstrations-v2", "status": "completed",
        "episodes": [{"completed": True, "qualified": True}] * 3})
    dataset_reference = artifact_reference("dataset", dataset)
    calls = []
    monkeypatch.setattr(p2_collect_demonstrations, "collect_demonstrations",
                        lambda *args, **kwargs: calls.append(1) or dataset_reference)
    task = tmp_path / "task"
    options = validate_learning_settings({"scene": "simple"})
    request = {"settings": options, "inputs": {"teacher": teacher}, "stages": ["collect"]}
    atomic_json(task / "request.json", request)
    interrupted = False

    def publish(path, value, **kwargs):
        nonlocal interrupted
        if Path(path).name == "progress.json" and value.get("completed_stages") == ["collect"] and not interrupted:
            interrupted = True
            raise InterruptedError("fixture crash after durable stage handoff")
        atomic_json(path, value, **kwargs)

    monkeypatch.setattr(workflow, "atomic_json", publish)
    services = WorkflowServices(runner_factory=lambda *args, **kwargs: None)
    with pytest.raises(InterruptedError):
        workflow.run_workflow(task / "request.json", validate_settings=validate_learning_settings, services=services)
    assert workflow.completed_stage(task, "collect", options, request["inputs"])["artifacts"] == {
        "dataset": dataset_reference}
    atomic_json(task / "request.json", {**request, "resume": True})
    result = workflow.run_workflow(task / "request.json", validate_settings=validate_learning_settings, services=services)
    assert result["state"] == "completed" and calls == [1]


def test_collection_replays_committed_batch_after_crash_without_duplicate_data(tmp_path, monkeypatch):
    reference, settings = teacher_fixture(tmp_path / "teacher")
    calls = []

    class Runner:
        def __init__(self, settings, runtime_args):
            self.dataset = Path(runtime_args[runtime_args.index("--bc-dataset-dir") + 1])

        def run(self, folder, parameters, scenarios):
            calls.append(deepcopy(scenarios))
            writer = DemonstrationWriter(self.dataset, FreeFlyerConfig(), ScriptedControllerConfig(),
                provenance={"run_config": settings["base_config"]}, admission_policy="safe_demonstrations")
            for number, scenario in enumerate(scenarios, 1):
                writer.begin_episode(number, scenario["seed"])
                writer.before_action(number, scenario["seed"], 0, policy_inputs(), torch.zeros(1, 6))
                writer.after_step(1)
                writer.end_episode(completed=True, assessment={"feasible": False,
                    "demonstration": {"accepted": True, "reasons": []}})
            writer.close(status="completed")

    commit = StageCheckpoint.commit
    failed = False

    def crash_after_commit(self, name, result, **kwargs):
        nonlocal failed
        commit(self, name, result, **kwargs)
        if name == "round_01_cases" and not failed:
            failed = True
            raise InterruptedError("fixture interruption after recording commit")

    monkeypatch.setattr(StageCheckpoint, "commit", crash_after_commit)
    options = validate_learning_settings({"scene": "simple", "episodes": 4})
    services = WorkflowServices(runner_factory=Runner)
    with pytest.raises(InterruptedError):
        collect_demonstrations(reference, options, tmp_path / "collect", services=services)
    result = collect_demonstrations(reference, {**options, "resume": True}, tmp_path / "collect", services=services)
    manifest, episodes = load_demonstrations(result["path"])
    assert len(calls) == 1 and len(episodes) == 4
    assert len({entry["seed"] for entry in manifest["episodes"]}) == 4
    assert read_json(tmp_path / "collect/collection_progress.json")["qualified"] == dict.fromkeys(
        ("nominal", "hover", "abort_return", "combined"), 1)


def test_teacher_reuse_requires_same_complete_plan_and_never_crosses_final_scope(tmp_path):
    teacher, settings = teacher_fixture(tmp_path / "teacher")
    models = []
    for number in range(3):
        model = tmp_path / f"model_{number}"
        model.mkdir()
        config = deepcopy(settings["base_config"])
        config.update(controller="bc", checkpoint=str(model / "policy.pt"))
        (model / "policy.pt").write_bytes(f"fixture {number}".encode())
        atomic_json(model / "bc_run_config.json", config)
        atomic_json(model / "training_report.json", {"teacher": {"parameters": config["scripted"]},
            "mission_contract": config["mission"], "splits": {"train": {"seeds": [1]},
            "validation": {"seeds": [2]}, "test": {"seeds": [3]}}})
        atomic_json(model / "learning_context.json", {"teacher": teacher})
        models.append(artifact_reference("model", model))
    calls = []

    class Runner:
        def __init__(self, settings, **kwargs):
            self.config = settings["base_config"]

        def run(self, folder, parameters, scenarios):
            calls.append((self.config["controller"], deepcopy(scenarios)))
            aggregate = measured_times(scenarios)
            atomic_json(folder / "metrics/flight_assessment.json", {"episodes": aggregate["episodes"]})
            (folder / "metrics/telemetry.csv").write_text(
                "episode_id,step,speed_mps,standoff_error_m,camera_pointing_error_deg\n1,1,.1,.2,.3\n")
            return aggregate

    options = {**validate_learning_settings({"scene": "simple", "flight_backend": "gpu_batch"}),
               "_teacher_cache": str(tmp_path / "cache")}
    services = WorkflowServices(runner_factory=Runner)
    for number in range(2):
        assess_model(models[number], teacher, options, tmp_path / f"development_{number}",
                     services=services, seed_offset=400000)
    assert [policy for policy, _ in calls] == ["scripted", "bc", "bc"]
    assess_model(models[0], teacher, {**options, "resume": True}, tmp_path / "development_0",
                 services=services, seed_offset=400000)
    assert len(calls) == 3
    assess_model(models[2], teacher, options, tmp_path / "final", services=services, seed_offset=500000)
    assert [policy for policy, _ in calls] == ["scripted", "bc", "bc", "scripted", "bc"]
    assert calls[0][1] != calls[3][1]
    assess_model(models[0], teacher, {**options, 'purpose': 'cpu_compatibility'},
                 tmp_path / 'different_purpose', services=services, seed_offset=400000)
    assess_model(models[0], teacher, {**options, 'flight_backend': 'process'},
                 tmp_path / 'different_backend', services=services, seed_offset=400000)
    assert [policy for policy, _ in calls][-4:] == ['scripted', 'bc', 'scripted', 'bc']


@pytest.mark.parametrize('model_steps,teacher_steps', [(14000, 12000), (12000, 14000)])
@pytest.mark.parametrize('backend', ['process', 'gpu_batch'])
@pytest.mark.parametrize('stage', ['dagger', 'validate'])
def test_flight_profile_uses_teacher_budget_without_editing_saved_model(
        tmp_path, model_steps, teacher_steps, backend, stage):
    from autonomous.behavior_cloning.workflow import describe_learning_workload

    teacher, settings = teacher_fixture(tmp_path / 'teacher')
    teacher_config = {**settings['base_config'], 'episode_length_steps': teacher_steps}
    atomic_json(tmp_path / 'teacher/teacher_run_config.json', teacher_config)
    teacher = artifact_reference('teacher', tmp_path / 'teacher')
    dataset = tmp_path / 'dataset'
    atomic_json(dataset / 'manifest.json', {'schema': 'jwst-bc-demonstrations-v2', 'status': 'completed',
        'episodes': [{'completed': True, 'qualified': True}] * 3})
    model = tmp_path / 'model'
    atomic_json(model / 'bc_run_config.json', {**teacher_config, 'controller': 'bc',
        'episode_length_steps': model_steps})
    atomic_json(model / 'training_report.json', {'split_seed': 7, 'hidden_sizes': [16], 'batch_size': 16,
        'learning_rate': 0.001, 'history_steps': 1, 'weight_decay': 0.0})
    atomic_json(model / 'learning_context.json', {'teacher': teacher,
        'dataset': artifact_reference('dataset', dataset)})
    (model / 'policy.pt').write_bytes(b'profile-only model fixture')
    model_ref = artifact_reference('model', model)
    saved_files = {path: path.read_bytes() for folder in (model, tmp_path / 'teacher') for path in folder.iterdir()}
    options = validate_learning_settings({'scene': 'simple', 'flight_backend': backend})

    workload = describe_learning_workload({'settings': options, 'inputs': {'model': model_ref, 'teacher': teacher}},
                                          stage=stage)

    assert workload['config']['episode_length_steps'] == workload['full_steps'] == teacher_steps
    assert workload['config']['checkpoint'] == str(model / 'policy.pt')
    if stage == 'dagger':
        assert workload['dagger_training']['full_steps'] == teacher_steps
    if backend == 'gpu_batch':
        assert {case['base_steps'] for case in workload['scenarios']} == {teacher_steps}
    assert all(path.read_bytes() == original for path, original in saved_files.items())


@pytest.mark.parametrize('qualified', [False, True])
@pytest.mark.parametrize('dagger_model', [False, True])
def test_cpu_compatibility_assesses_fixed_model_without_reselection_or_mutation(
        tmp_path, monkeypatch, qualified, dagger_model):
    from autonomous.behavior_cloning import p5_validate_flight, workflow

    teacher, settings = teacher_fixture(tmp_path / 'teacher')
    model = tmp_path / 'frozen_model'
    model.mkdir()
    config = {**settings['base_config'], 'controller': 'bc', 'checkpoint': str(model / 'policy.pt')}
    atomic_json(model / 'bc_run_config.json', config)
    atomic_json(model / 'training_report.json', {'teacher': {'parameters': config['scripted']},
        'mission_contract': config['mission'], 'training_final_qualified': True, 'training_final_backend': 'gpu_batch',
        'splits': {'train': {'seeds': [1]}, 'validation': {'seeds': [2]}, 'test': {'seeds': [3]}}})
    context = {'teacher': teacher, 'excluded_seeds': [500007]}
    if dagger_model:
        context['dagger'] = {'original_model': {'kind': 'model', 'path': str(tmp_path / 'must-not-load-original')}}
    atomic_json(model / 'learning_context.json', context)
    # A saved search receipt must not cause candidate selection in the independent compatibility task.
    atomic_json(model / 'automl_search.json', {'state': 'completed', 'shortlist': [{'directory': 'must-not-read'}]})
    (model / 'policy.pt').write_bytes(b'fixed model fixture')
    original = {path.name: path.read_bytes() for path in model.iterdir()}
    model_ref = artifact_reference('model', model)
    calls, validation_records = [], []

    class Runner:
        def __init__(self, settings, **kwargs):
            assert settings['flight_backend'] == 'process'
            self.config = settings['base_config']

        def run(self, folder, parameters, scenarios):
            calls.append((self.config['controller'], deepcopy(scenarios)))
            measured = measured_times(scenarios, qualified=qualified if self.config['controller'] == 'bc' else True)
            atomic_json(folder / 'metrics/flight_assessment.json', {'episodes': measured['episodes']})
            (folder / 'metrics/telemetry.csv').write_text(
                'episode_id,step,speed_mps,standoff_error_m,camera_pointing_error_deg\n1,1,.1,.2,.3\n')
            return measured

    def forbidden(*args, **kwargs):
        pytest.fail('CPU compatibility must not select, copy or publish a replacement model')

    monkeypatch.setattr(p5_validate_flight, 'validate_model', forbidden)
    services = WorkflowServices(runner_factory=Runner, publish_model=forbidden,
        record_model_validation=lambda *args: validation_records.append(args))
    options = validate_learning_settings({'flight_backend': 'process', 'scene': 'simple', 'seed': 7})
    task = tmp_path / 'cpu_check'
    request = {'purpose': 'cpu_compatibility', 'stages': ['validate'], 'settings': options,
               'inputs': {'model': model_ref, 'teacher': teacher}}
    atomic_json(task / 'request.json', request)
    workload = workflow.describe_learning_workload(request, stage='validate')
    assert workload['identity']['purpose'] == 'cpu_compatibility'
    assert workload['identity']['execution']['flight_backend'] == 'process'
    assert workload['unit_factor'] == 6  # Two strategies, each with the existing maximum maneuver budget.
    gpu_request = {**request, 'purpose': 'training', 'settings': {**options, 'flight_backend': 'gpu_batch'}}
    gpu_workload = workflow.describe_learning_workload(gpu_request, stage='validate')
    assert gpu_workload['kind'] == 'bc_flight_batch' and gpu_workload['unit_factor'] == (6 if dagger_model else 4)
    assert 'cpu_assessment' not in gpu_workload
    progress = workflow.run_workflow(task / 'request.json', validate_settings=validate_learning_settings,
                                     services=services)
    comparison = read_json(task / 'validate/comparison.json')
    assert comparison['purpose'] == 'cpu_compatibility' and comparison['flight_backend'] == 'process'
    assert comparison['qualified'] is qualified and comparison['model'] == model_ref
    assert progress['state'] == 'completed' and progress['artifacts']['model'] == model_ref
    assert [policy for policy, _ in calls] == ['scripted', 'bc']
    assert calls[0][1] == calls[1][1] and 500007 not in {case['seed'] for case in calls[0][1]}
    assert {path.name: path.read_bytes() for path in model.iterdir()} == original
    assert len(validation_records) == 1 and validation_records[0][0] == model
    assert workflow.completed_stage(task, 'validate', options, request['inputs'],
                                    purpose='cpu_compatibility')['artifacts']['model'] == model_ref
    atomic_json(task / 'request.json', {**request, 'resume': True})
    workflow.run_workflow(task / 'request.json', validate_settings=validate_learning_settings, services=services)
    assert len(calls) == 2
