"""New-request episode allocation, artifact ownership and independent DAgger training budgets."""
from copy import deepcopy
from itertools import combinations

import pytest

from autonomous.behavior_cloning.workflow import artifact_reference, describe_learning_workload
from autonomous.evaluation.artifact_io import atomic_json
from interface import learning_requests as requests
from interface.learning_requests import (
    SCENARIOS, episode_count_plan, plan_learning_episodes, prepare_learning_request, validate_learning_settings,
)
from interface.run_config import validate_config


def saved_lineage(root, families):
    """Pin real small metadata artifacts without pretending to create a loadable trained checkpoint."""
    teacher, dataset, model = (root / name for name in ("teacher", "dataset", "model"))
    for folder in (teacher, dataset, model):
        folder.mkdir(parents=True)
    cases = [{"name": name + "_1", "seed": index, "commands": []} for index, name in enumerate(families)]
    config = validate_config({"scene": "simple", "controller": "scripted", "stream": False})
    for name, value in {
        "result.json": {"teacher_exported": True}, "settings.json": {"scenarios": cases,
        "validation_scenarios": cases}, "teacher_run_config.json": config,
        "teacher_experiment.json": {"parameters": {}}, "acceptance_limits.json": {},
    }.items():
        atomic_json(teacher / name, value)
    teacher_ref = artifact_reference("teacher", teacher)
    atomic_json(dataset / "manifest.json", {"schema": "jwst-bc-demonstrations-v2", "status": "completed",
        "episodes": [{"qualified": True, "completed": True, "samples": 10, "seed": seed} for seed in range(3)]})
    atomic_json(dataset / "learning_context.json", {"teacher": teacher_ref})
    dataset_ref = artifact_reference("dataset", dataset)
    (model / "policy.pt").write_bytes(b"metadata-only test artifact")
    atomic_json(model / "training_report.json", {"split_seed": 7, "hidden_sizes": [32, 32],
        "batch_size": 32, "learning_rate": .0003, "history_steps": 4, "weight_decay": 0})
    atomic_json(model / "bc_run_config.json", {**config, "controller": "bc", "checkpoint": str(model / "policy.pt")})
    atomic_json(model / "learning_context.json", {"teacher": teacher_ref, "dataset": dataset_ref})
    return {"teacher": teacher_ref, "dataset": dataset_ref, "model": artifact_reference("model", model)}


@pytest.mark.parametrize("families", [list(group) for size in range(1, 5) for group in combinations(SCENARIOS, size)])
def test_every_supported_family_set_has_only_equal_complete_allocations(families):
    count = len(families)
    for stage, multiplier in (("collect", 10), ("dagger", 1), ("validate", 2)):
        plan = episode_count_plan(list(reversed(families)), stage)
        assert plan["families"] == families
        assert plan["scenario_count"] == plan["step"] == count
        assert plan["max"] == 100 // count * count
        assert plan["default"] == multiplier * count
        assert plan["min"] == ((3 + count - 1) // count * count if stage == "collect" else count)
        for total, allocation in plan["allocations"].items():
            assert sum(allocation.values()) == int(total)
            assert len(set(allocation.values())) == 1 and set(allocation) == set(families)


def test_pipeline_defaults_follow_new_selection_and_ignore_unrelated_saved_pickers(tmp_path):
    refs = saved_lineage(tmp_path, list(SCENARIOS))
    prepared = prepare_learning_request({"stage": "optimize", "run_all": True,
        "settings": {"scene": "simple", "scenarios": ["nominal", "hover", "combined"], "dagger_enabled": True},
        "inputs": {kind: ref["path"] for kind, ref in refs.items()}})
    assert {name: prepared["settings"][name] for name in ("episodes", "dagger_episodes", "validation_episodes")} == {
        "episodes": 30, "dagger_episodes": 3, "validation_episodes": 6}
    assert all(plan["scenario_count"] == 3 for plan in prepared["episode_plans"].values())


@pytest.mark.parametrize("stage,field,expected", [("collect", "episodes", 30), ("dagger", "dagger_episodes", 3),
                                                  ("validate", "validation_episodes", 6)])
def test_saved_lineage_owns_defaults_and_invalid_explicit_values_fail(tmp_path, stage, field, expected):
    refs = saved_lineage(tmp_path / "chosen", ["nominal", "hover", "combined"])
    stale = saved_lineage(tmp_path / "stale", ["abort_return"])
    inputs = {"teacher": refs["teacher"]["path"]} if stage == "collect" else {
        "model": refs["model"]["path"], "teacher": stale["teacher"]["path"]}
    body = {"stage": stage, "settings": {"scene": "simple", "scenarios": ["abort_return"]}, "inputs": inputs}
    received = prepare_learning_request(body)
    assert received["settings"][field] == expected
    assert received["episode_plans"][stage]["count"] == expected
    assert received["episode_plans"][stage]["per_scene_count"] == expected // 3
    for invalid in (2, 5, 100, 3.5, True, "3"):
        with pytest.raises(ValueError, match=r"3 scenarios .*3 to 99 in steps of 3"):
            prepare_learning_request({**body, "settings": {**body["settings"], field: invalid}})
    assert field not in body["settings"]


def test_collection_minimum_provides_three_independent_training_seeds(tmp_path):
    refs = saved_lineage(tmp_path, ["nominal"])
    body = {"stage": "collect", "inputs": {"teacher": refs["teacher"]["path"]}}
    with pytest.raises(ValueError, match="3 to 100"):
        prepare_learning_request({**body, "settings": {"episodes": 2}})
    assert prepare_learning_request({**body, "settings": {"episodes": 3}})["settings"]["episodes"] == 3


def test_training_successors_inherit_dataset_teacher_and_ignore_stale_model(tmp_path):
    chosen = saved_lineage(tmp_path / "chosen", ["nominal", "hover", "combined"])
    stale = saved_lineage(tmp_path / "stale", list(SCENARIOS))
    settings = validate_learning_settings({"dagger_enabled": True})
    plans = plan_learning_episodes(settings, ["train", "dagger", "validate"],
        {"dataset": chosen["dataset"], "model": stale["model"], "teacher": stale["teacher"]})
    assert all(plan["scenario_count"] == 3 for plan in plans.values())
    assert settings["validation_episodes"] == 8  # Planning alone never mutates caller settings.


def test_unscheduled_episode_fields_do_not_block_training(tmp_path):
    refs = saved_lineage(tmp_path, ["nominal", "hover", "combined"])
    request = prepare_learning_request({"stage": "train", "inputs": {"dataset": refs["dataset"]["path"]},
        "settings": {"episodes": "unused", "validation_episodes": 5.5, "dagger_episodes": -1}})
    assert request["episode_plans"] == {}


def test_optimize_internal_validation_is_checked_even_without_stage_five():
    with pytest.raises(ValueError, match="3 scenarios"):
        prepare_learning_request({"stage": "optimize", "settings": {
            "scenarios": ["nominal", "hover", "combined"], "validation_episodes": 8}})


@pytest.mark.parametrize("field", ["epochs", "dagger_epochs"])
def test_training_epoch_ranges_are_one_to_five_hundred(field):
    for value in (1, 500):
        assert validate_learning_settings({field: value})[field] == value
    for value in (0, 501, 1.5, True):
        with pytest.raises(ValueError, match=field):
            validate_learning_settings({field: value})


def test_dagger_epochs_drive_only_dagger_workload_and_time(tmp_path):
    refs = saved_lineage(tmp_path, list(SCENARIOS))
    options = validate_learning_settings({"scene": "simple", "epochs": 10, "dagger_epochs": 20})
    task = {"settings": options, "inputs": refs}
    before = describe_learning_workload(task, stage="dagger")
    assert before["dagger_training"]["epochs"] == before["identity"]["dagger_epochs"] == 20
    changed_train = {**task, "settings": {**options, "epochs": 300}}
    assert describe_learning_workload(changed_train, stage="dagger") == before
    changed_dagger = {**task, "settings": {**options, "dagger_epochs": 200}}
    assert describe_learning_workload(changed_dagger, stage="dagger")["identity"] != before["identity"]
    assert describe_learning_workload(changed_dagger, stage="train") == describe_learning_workload(task, stage="train")
    first = requests.estimate_learning_time(options, ["dagger"], refs)
    second = requests.estimate_learning_time(changed_dagger["settings"], ["dagger"], refs)
    assert second["stages"]["dagger"]["estimated_seconds"] > first["stages"]["dagger"]["estimated_seconds"]


def test_authored_study_families_override_ui_preview_without_mutating_history():
    settings = validate_learning_settings({})
    study = {"scenarios": [{"name": "hover_1"}], "validation_scenarios": [{"name": "hover_2"}]}
    original = deepcopy(study)
    plans = plan_learning_episodes(settings, ["optimize", "collect", "train", "validate"], {}, study_settings=study)
    assert all(plan["families"] == ["hover"] for plan in plans.values())
    assert study == original
