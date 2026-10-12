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

    options = {**validate_learning_settings({"scene": "simple"}), "_teacher_cache": str(tmp_path / "cache")}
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
