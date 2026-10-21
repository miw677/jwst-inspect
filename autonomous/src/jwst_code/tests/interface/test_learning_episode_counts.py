"""New-request episode allocation, artifact ownership and independent DAgger training budgets."""
from copy import deepcopy
from itertools import combinations
import math

import pytest

from autonomous.behavior_cloning import flight_cases
from autonomous.behavior_cloning.workflow import artifact_reference, describe_learning_workload
from autonomous.evaluation.artifact_io import atomic_json
from interface import learning_requests as requests
from interface.learning_requests import (
    EPISODE_COUNT_FIELDS, SCENARIOS, SETTINGS, learning_episode_plan, plan_learning_episodes,
    prepare_learning_request, validate_learning_settings,
)
from interface.run_config import validate_config

WEIGHTS = {"collect": {"viewpoint": 2}}           # every other family and stage counts once
MAXIMUM = 256


def saved_lineage(root, families):
    """Pin real small metadata artifacts without pretending to create a loadable trained checkpoint."""
    teacher, dataset, model = (root / name for name in ("teacher", "dataset", "model"))
    for folder in (teacher, dataset, model):
        folder.mkdir(parents=True)
    cases = [{"name": name + "_1", "seed": index, "commands": []} for index, name in enumerate(families)]
    config = validate_config({"scene": "simple", "controller": "scripted", "stream": False})
    # A study with viewpoint cases records its scene's table identity; later stages generate goals from it.
    table = {"scene_mode": "jwst", "sha256": "ab" * 32} if "viewpoint" in families else None
    for name, value in {
        "result.json": {"teacher_exported": True}, "settings.json": {"scenarios": cases,
        "validation_scenarios": cases, "viewpoint_table": table}, "teacher_run_config.json": config,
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
        "batch_size": 32, "learning_rate": .0003, "weight_decay": 0})
    atomic_json(model / "bc_run_config.json", {**config, "controller": "bc", "checkpoint": str(model / "policy.pt")})
    atomic_json(model / "learning_context.json", {"teacher": teacher_ref, "dataset": dataset_ref})
    return {"teacher": teacher_ref, "dataset": dataset_ref, "model": artifact_reference("model", model)}


@pytest.mark.parametrize("families", [list(group) for size in range(1, 4) for group in combinations(SCENARIOS, size)])
def test_every_family_set_has_complete_weighted_allocations(families):
    for stage in ("collect", "dagger", "validate"):
        plan = learning_episode_plan(list(reversed(families)), stage)
        weights = {name: WEIGHTS.get(stage, {}).get(name, 1) for name in families}
        step = sum(weights.values())
        assert plan["families"] == families and plan["scenario_count"] == len(families)
        assert plan["step"] == step and plan["max"] == MAXIMUM // step * step
        assert plan["min"] == (math.ceil(3 / step) * step if stage == "collect" else step)
        assert str(plan["default"]) in plan["allocations"]
        for total, allocation in plan["allocations"].items():
            assert int(total) % step == 0 and sum(allocation.values()) == int(total)
            assert allocation == {name: int(total) // step * weights[name] for name in families}


def test_settings_defaults_are_the_plan_defaults_of_all_three_families():
    assert SCENARIOS == ("nominal", "maneuvers", "viewpoint") and SETTINGS["scenarios"] == list(SCENARIOS)
    expected = {"collect": (192, {"nominal": 48, "maneuvers": 48, "viewpoint": 96}),
                "dagger": (96, {"nominal": 32, "maneuvers": 32, "viewpoint": 32}),
                "validate": (48, {"nominal": 16, "maneuvers": 16, "viewpoint": 16})}
    for stage, (count, allocation) in expected.items():
        plan = learning_episode_plan(list(SCENARIOS), stage)
        assert SETTINGS[EPISODE_COUNT_FIELDS[stage]] == plan["default"] == count
        assert plan["allocations"][str(count)] == allocation
    assert learning_episode_plan(list(SCENARIOS), "collect")["variants"]["192"] == {"viewpoint_mixed": 24}
    for field in set(EPISODE_COUNT_FIELDS.values()):
        assert requests.INTEGER_RANGES[field] == (1, MAXIMUM)
    assert (SETTINGS["trials"], SETTINGS["search_batch_size"], SETTINGS["gpu_slices"], SETTINGS["training_trials"],
            SETTINGS["shortlist"], SETTINGS["epochs"], SETTINGS["dagger_epochs"], SETTINGS["steps"],
            SETTINGS["dagger_enabled"], SETTINGS["dagger_rounds"]) == (200, 8, 6, 24, 3, 100, 100, 12000, True, 3)
    assert SETTINGS["startup_trials"] == requests.fixed_learning_settings(200)["startup_trials"] == 16


@pytest.mark.parametrize("families,counts", [(["nominal", "maneuvers"], (96, 64, 32)),
                                             (["nominal"], (48, 32, 16))])
def test_fewer_families_scale_the_three_family_defaults(families, counts):
    assert tuple(learning_episode_plan(families, stage)["default"] for stage in ("collect", "dagger", "validate")) \
        == counts


def test_settings_are_the_only_owner_of_default_counts(monkeypatch):
    """The core plan carries no default; another family set scales the SETTINGS count to its weight step."""
    assert all("default" not in flight_cases.episode_count_plan(["nominal"], stage)
               for stage in ("collect", "dagger", "validate"))
    assert learning_episode_plan(["nominal", "viewpoint"], "collect")["default"] == 192 // 4 * 3
    monkeypatch.setitem(SETTINGS, "episodes", 64)
    monkeypatch.setitem(SETTINGS, "validation_episodes", 12)
    assert learning_episode_plan(["nominal", "viewpoint"], "collect")["default"] == 48
    assert learning_episode_plan(["maneuvers"], "validate")["default"] == 4
    prepared = prepare_learning_request({"stage": "optimize", "settings": {"scenarios": ["nominal", "maneuvers"]}})
    assert prepared["settings"]["validation_episodes"] == 8


def test_pipeline_defaults_follow_new_selection_and_ignore_unrelated_saved_pickers(tmp_path):
    refs = saved_lineage(tmp_path, list(SCENARIOS))
    families = ["nominal", "viewpoint"]
    prepared = prepare_learning_request({"stage": "optimize", "run_all": True,
        "settings": {"scene": "jwst", "scenarios": families, "dagger_enabled": True},
        "inputs": {kind: ref["path"] for kind, ref in refs.items()}})
    for stage, field in (("collect", "episodes"), ("dagger", "dagger_episodes"), ("validate", "validation_episodes")):
        plan = prepared["episode_plans"][stage]
        assert prepared["settings"][field] == plan["count"] == learning_episode_plan(families, stage)["default"]
        assert plan["families"] == families and plan["allocation"] == plan["allocations"][str(plan["count"])]
        assert "per_scene_count" not in plan


@pytest.mark.parametrize("stage,field", [("collect", "episodes"), ("dagger", "dagger_episodes"),
                                         ("validate", "validation_episodes")])
def test_saved_lineage_owns_defaults_and_invalid_explicit_values_fail(tmp_path, stage, field):
    refs = saved_lineage(tmp_path / "chosen", list(SCENARIOS))
    stale = saved_lineage(tmp_path / "stale", ["nominal"])
    inputs = {"teacher": refs["teacher"]["path"]} if stage == "collect" else {
        "model": refs["model"]["path"], "teacher": stale["teacher"]["path"]}
    body = {"stage": stage, "settings": {"scene": "simple", "scenarios": ["nominal"]}, "inputs": inputs}
    received = prepare_learning_request(body)
    assert received["settings"][field] == SETTINGS[field]
    assert received["episode_plans"][stage]["count"] == SETTINGS[field]
    assert received["episode_plans"][stage]["families"] == list(SCENARIOS)
    step = learning_episode_plan(list(SCENARIOS), stage)["step"]
    for invalid in (step - 1, step + 1):
        with pytest.raises(ValueError, match=rf"in steps of {step}"):
            prepare_learning_request({**body, "settings": {**body["settings"], field: invalid}})
    for invalid in (MAXIMUM + step, 3.5, True, str(step)):
        with pytest.raises(ValueError, match=rf"{field} must be an integer between 1 and {MAXIMUM}"):
            prepare_learning_request({**body, "settings": {**body["settings"], field: invalid}})
    assert field not in body["settings"]


@pytest.mark.parametrize("stage", ["collect", "dagger", "validate"])
def test_an_older_four_family_teacher_is_readable_but_feeds_no_new_stage(tmp_path, stage):
    refs = saved_lineage(tmp_path, ["nominal", "hover", "combined"])
    inputs = {"teacher": refs["teacher"]["path"]} if stage == "collect" else {"model": refs["model"]["path"]}
    with pytest.raises(ValueError, match="replaced by maneuvers"):
        prepare_learning_request({"stage": stage, "settings": {"scene": "simple"}, "inputs": inputs})
    with pytest.raises(ValueError, match="replaced by maneuvers"):
        validate_learning_settings({"scenarios": ["nominal", "hover"]})


def test_collection_minimum_provides_three_independent_training_seeds(tmp_path):
    refs = saved_lineage(tmp_path, ["nominal"])
    body = {"stage": "collect", "inputs": {"teacher": refs["teacher"]["path"]}}
    with pytest.raises(ValueError, match=f"3 to {MAXIMUM}"):
        prepare_learning_request({**body, "settings": {"episodes": 2}})
    assert prepare_learning_request({**body, "settings": {"episodes": 3}})["settings"]["episodes"] == 3


def test_training_successors_inherit_dataset_teacher_and_ignore_stale_model(tmp_path):
    chosen = saved_lineage(tmp_path / "chosen", ["nominal", "maneuvers"])
    stale = saved_lineage(tmp_path / "stale", list(SCENARIOS))
    settings = validate_learning_settings({"dagger_enabled": True})
    plans = plan_learning_episodes(settings, ["train", "dagger", "validate"],
        {"dataset": chosen["dataset"], "model": stale["model"], "teacher": stale["teacher"]})
    assert all(plan["families"] == ["nominal", "maneuvers"] for plan in plans.values())
    assert settings["validation_episodes"] == SETTINGS["validation_episodes"]  # Planning never mutates settings.


def test_unscheduled_episode_fields_are_bounded_but_not_family_checked(tmp_path):
    refs = saved_lineage(tmp_path, ["nominal", "maneuvers", "viewpoint"])
    body = {"stage": "train", "inputs": {"dataset": refs["dataset"]["path"]}}
    # In range but not a multiple of three families: only a scheduled stage applies the family step.
    request = prepare_learning_request({**body, "settings": {"episodes": 5, "validation_episodes": 7,
                                                             "dagger_episodes": 1}})
    assert request["episode_plans"] == {}
    for field, value in (("episodes", "unused"), ("validation_episodes", 5.5), ("dagger_episodes", -1),
                         ("validation_episodes", 999), ("dagger_episodes", MAXIMUM + 1)):
        with pytest.raises(ValueError, match=f"{field} must be an integer between 1 and {MAXIMUM}"):
            prepare_learning_request({**body, "settings": {field: value}})


def test_optimize_internal_validation_is_checked_even_without_stage_five():
    with pytest.raises(ValueError, match="in steps of 3"):
        prepare_learning_request({"stage": "optimize", "settings": {
            "scenarios": list(SCENARIOS), "validation_episodes": 8}})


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
    study = {"scenarios": [{"name": "maneuvers_1"}], "validation_scenarios": [{"name": "maneuvers_2"}]}
    original = deepcopy(study)
    plans = plan_learning_episodes(settings, ["optimize", "collect", "train", "validate"], {}, study_settings=study)
    assert all(plan["families"] == ["maneuvers"] for plan in plans.values())
    assert study == original
