"""BC time budgets against measured stage runs, the current defaults, short tests and partition limits."""
import math

import pytest

from autonomous.behavior_cloning.workflow import artifact_reference
from autonomous.evaluation.artifact_io import atomic_json, read_json
from interface.learning_requests import (
    PLANNED_MANEUVER_STEPS, SCENARIOS, TIME_SAFETY_FACTOR, planned_case_steps, prepare_learning_request,
)
from interface.learning_tasks import LearningTasks
from interface.run_config import validate_config
from tests.autonomous.behavior_cloning.fixtures import EVERY_CAPABILITY, exported_teacher, saved_bc_model

BATCH_LIMIT_MINUTES = 4320                     # the workstation's batch partition MaxTime (3 days)
# Elapsed seconds of each stage's GPU job in a measured nominal-only pipeline on 6 GPU slices, and of one measured
# Stage 1 smoke run (the smoke request below).
MEASURED = {"optimize": 14294, "collect": 3893, "train": 4123, "dagger": 7882, "validate": 987, "smoke": 947}
# Planned hours of each stage's GPU job at the current defaults (three families, measured speeds).
PLAN_HOURS = {"optimize": (3, 4), "collect": (3, 4), "train": (2.7, 3.5), "dagger": (6, 7.5), "validate": (.7, 1)}


def lineage(root, families=("nominal",), *, steps=12000, samples_per_flight=12000, flights=64):
    """A teacher, its collected dataset and a DAgger-refined model as small metadata artifacts (no weights)."""
    teacher, dataset, model = (root / name for name in ("teacher", "dataset", "model"))
    cases = [{"name": f"{name}_1", "seed": index, "commands": [], "base_steps": steps}
             for index, name in enumerate(families)]
    config = validate_config({"scene": "simple", "controller": "scripted", "stream": False,
                              "episode_length_steps": steps, "capture": {"enabled": False}})
    table = {"scene_mode": "jwst", "sha256": "ab" * 32} if "viewpoint" in families else None
    exported_teacher(teacher, {"scenarios": cases, "validation_scenarios": cases, "viewpoint_table": table},
                     run_config=config, limits={})
    teacher_ref = artifact_reference("teacher", teacher)
    atomic_json(dataset / "manifest.json", {"schema": "jwst-bc-demonstrations-v2", "status": "completed",
        "episodes": [{"qualified": True, "completed": True, "samples": samples_per_flight, "seed": seed}
                     for seed in range(flights)]})
    atomic_json(dataset / "learning_context.json", {"teacher": teacher_ref})
    dataset_ref = artifact_reference("dataset", dataset)
    saved_bc_model(model, None)
    atomic_json(model / "bc_run_config.json", {**config, "controller": "bc", "checkpoint": str(model / "policy.pt")})
    # A DAgger model: Stage 5 compares the teacher, the refined model and the original Stage 3 model.
    atomic_json(model / "learning_context.json", {"teacher": teacher_ref, "dataset": dataset_ref,
                                                  "dagger": {"original_model": {"path": str(model)}}})
    return {"teacher": str(teacher), "dataset": str(dataset), "model": str(model)}


def requested_seconds(body, stage):
    """The GPU time one stage requests through the shared request path, in seconds."""
    return prepare_learning_request(body)["time_budget"]["stages"][stage]["wall_minutes"] * 60


def test_measured_runs_request_between_one_and_two_and_a_half_times_their_actual_time(tmp_path):
    inputs = lineage(tmp_path)
    requests = {
        "optimize": {"stage": "optimize", "settings": {"scenarios": ["nominal"], "trials": 120,
                                                       "validation_episodes": 16}},
        "collect": {"stage": "collect", "settings": {"episodes": 64}, "inputs": {"teacher": inputs["teacher"]}},
        "train": {"stage": "train", "settings": {"training_trials": 24}, "inputs": {"dataset": inputs["dataset"]}},
        "dagger": {"stage": "dagger", "settings": {"dagger_episodes": 32, "dagger_rounds": 3},
                   "inputs": {"model": inputs["model"]}},
        "validate": {"stage": "validate", "settings": {"validation_episodes": 16},
                     "inputs": {"model": inputs["model"]}},
    }
    for stage, body in requests.items():
        ratio = requested_seconds(body, stage) / MEASURED[stage]
        assert 1.0 <= ratio <= 2.5, (stage, ratio)
    # The DAgger plan retrains on 1.152M / 1.536M / 1.920M samples, as the measured run did.
    dagger = prepare_learning_request(requests["dagger"])["time_budget"]["stages"]["dagger"]
    assert dagger["retraining_seconds"] == pytest.approx(3 * 19 * 60 + 11 * 60 * (1.152 + 1.536 + 1.920), abs=1)
    # The measured Stage 1 smoke: one set, three search cases and three validation cases on two slices.
    smoke = {"stage": "optimize", "settings": {"trials": 1, "search_batch_size": 1, "validation_episodes": 3,
                                               "gpu_slices": 2}}
    assert prepare_learning_request(smoke)["settings"]["scenarios"] == list(SCENARIOS)
    assert 1.0 <= requested_seconds(smoke, "optimize") / MEASURED["smoke"] <= 2.5


def test_new_defaults_fit_the_batch_partition_and_the_plan_estimate():
    budget = prepare_learning_request({"stage": "optimize", "run_all": True})["time_budget"]
    assert list(budget["stages"]) == ["optimize", "collect", "train", "dagger", "validate"]
    for stage, (low, high) in PLAN_HOURS.items():
        item = budget["stages"][stage]
        assert item["rate_source"] == "planning_rates" and item["history_factor"] is None
        assert item["wall_minutes"] < BATCH_LIMIT_MINUTES
        assert low * 60 <= item["wall_minutes"] <= 3 * high * 60, (stage, item["wall_minutes"] / 60)
        assert item["wall_minutes"] == math.ceil(item["estimated_seconds"] * TIME_SAFETY_FACTOR / 60)
    # The whole task is the sum of its stages, rounded up to 15 minutes; about 1.4-1.7x the planned 16-20 h.
    total = sum(item["wall_minutes"] for item in budget["stages"].values())
    assert budget["wall_minutes"] == math.ceil(total / 15) * 15 < BATCH_LIMIT_MINUTES
    assert 16 * 60 <= budget["wall_minutes"] <= 2 * 20 * 60


def test_planned_case_steps_add_maneuver_time_within_the_hard_cap():
    assert planned_case_steps(12000, "nominal") == 12000
    assert planned_case_steps(12000, "maneuvers") == 12000 + PLANNED_MANEUVER_STEPS["maneuvers"]
    assert planned_case_steps(12000, "viewpoint") == 12000 + PLANNED_MANEUVER_STEPS["viewpoint"]
    assert planned_case_steps(1000, "maneuvers") == 3000          # MANEUVER_BUDGET_MULTIPLIER x base steps
    assert planned_case_steps(12000, "hover") == planned_case_steps(12000, "maneuvers")   # retired family name


def test_training_samples_follow_planned_flights_not_the_episode_cap():
    budget = prepare_learning_request({"stage": "optimize", "run_all": True})["time_budget"]["stages"]
    flights = {"nominal": 48, "maneuvers": 48, "viewpoint": 96}
    samples = sum(count * planned_case_steps(12000, name) for name, count in flights.items())
    assert budget["train"]["work_units"] == samples * 100 * 24 < 192 * 36000 * 100 * 24


@pytest.mark.parametrize("stage", ["collect", "train", "dagger", "validate"])
def test_single_stage_short_tests_request_sane_times(tmp_path, stage):
    inputs = lineage(tmp_path, SCENARIOS, flights=192)
    kind = {"collect": "teacher", "train": "dataset"}.get(stage, "model")
    request = prepare_learning_request({"stage": stage, "inputs": {kind: inputs[kind]}})
    item = request["time_budget"]["stages"][stage]
    assert 15 <= item["wall_minutes"] <= 12 * 60 and request["time_budget"]["wall_minutes"] <= 12 * 60
    smallest = {"collect": {"episodes": 4}, "train": {"training_automl": False, "epochs": 1},
                "dagger": {"dagger_rounds": 1, "dagger_episodes": 3, "dagger_epochs": 1},
                "validate": {"validation_episodes": 3}}[stage]
    short = prepare_learning_request({"stage": stage, "inputs": {kind: inputs[kind]}, "settings": smallest})
    assert short["time_budget"]["stages"][stage]["wall_minutes"] < item["wall_minutes"]
    assert 30 <= short["time_budget"]["wall_minutes"] <= 2 * 60            # 30 minutes is the shortest task


def test_collection_starts_each_gpu_batch_once_per_round(tmp_path):
    inputs = lineage(tmp_path)
    item = prepare_learning_request({"stage": "collect", "settings": {"episodes": 64},
                                     "inputs": {"teacher": inputs["teacher"]}})["time_budget"]["stages"]["collect"]
    assert (item["launches"], item["work_units"]) == (2 * 3, 2 * 12000)     # two 32-flight batches, three rounds


@pytest.mark.parametrize("purpose,hours", [("region_static", 8), ("region_dynamic", 4)])
def test_region_checks_on_the_process_backend_request_sane_times(tmp_path, purpose, hours):
    from autonomous.behavior_cloning.p5_region_checks import region_check_workload
    from interface import learning_results

    model = saved_bc_model(tmp_path / "model", EVERY_CAPABILITY, ("region_static",))
    atomic_json(model / "bc_run_config.json", validate_config({
        "controller": "bc", "checkpoint": str(model / "policy.pt"), "stream": False, "capture": {"enabled": False}}))
    learning_results._maneuver_support.cache_clear()
    budget = prepare_learning_request({"stage": "validate", "purpose": purpose,
                                       "inputs": {"model": str(model)}})["time_budget"]
    learning_results._maneuver_support.cache_clear()
    item, flights = budget["stages"]["validate"], region_check_workload(purpose)["flights"]
    assert (item["launches"], item["seconds_per_unit"]) == (flights, .02)   # one CPU-physics flight per launch
    assert 30 <= budget["wall_minutes"] <= hours * 60


def test_a_stage_over_the_batch_limit_fails_before_any_task_exists(manager, monkeypatch):
    learning = LearningTasks(manager)
    monkeypatch.setattr(manager.backend, "needs_plan", lambda: True)        # every stage is its own batch job
    monkeypatch.setattr(manager.backend, "partition_time_limit", lambda _: BATCH_LIMIT_MINUTES)
    body = {"stage": "optimize", "settings": {"trials": 500, "search_batch_size": 1}}
    with pytest.raises(ValueError, match=f"Stage optimize is estimated at [0-9]+ minutes, but batch allows "
                                         f"{BATCH_LIMIT_MINUTES}"):
        learning.start(body)
    assert not manager.calls and not list(learning.root.glob("*/request.json"))
    # The whole default pipeline is longer than one stage may be, but each stage fits on its own.
    monkeypatch.setattr(manager.backend, "partition_time_limit", lambda _: 600)
    task = learning.start({"stage": "optimize", "run_all": True})
    assert task["time_budget"]["wall_minutes"] > 600 and task["time_budget"]["partition_max_minutes"] == 600
    request = read_json(learning._folder(task["id"]) / "gpu/request.json")
    assert request["minutes"] == task["time_budget"]["wall_minutes"]


def test_without_automatic_preparation_the_whole_task_must_fit(manager, monkeypatch):
    learning = LearningTasks(manager)
    monkeypatch.setattr(manager.backend, "partition_time_limit", lambda _: 600)
    with pytest.raises(ValueError, match="Job requests [0-9]+ minutes, but batch allows 600"):
        learning.start({"stage": "optimize", "run_all": True})
    assert not manager.calls


def test_the_worker_accepts_the_time_budget_a_new_task_records(manager):
    from autonomous.behavior_cloning.workflow import TIME_BUDGET_SCHEMA, worker_wall_minutes

    learning = LearningTasks(manager)
    task = learning.start({"stage": "optimize", "run_all": True})
    request = read_json(learning._folder(task["id"]) / "request.json")
    assert request["time_budget"]["schema"] == TIME_BUDGET_SCHEMA
    assert worker_wall_minutes(request) == request["time_budget"]["wall_minutes"]
    # run_gpu_task hands each automatic stage job the same budget with that job's own minutes.
    stage_request = {**request, "stages": ["optimize"], "time_budget": {**request["time_budget"], "wall_minutes": 45}}
    assert worker_wall_minutes(stage_request) == 45
    # A request recorded under the earlier schema still resumes; an unknown schema is refused.
    assert worker_wall_minutes({**request, "time_budget": {"schema": "jwst-learning-time-budget-v1",
                                                           "wall_minutes": 990}}) == 990
    with pytest.raises(ValueError, match="Invalid automatic time budget"):
        worker_wall_minutes({**request, "time_budget": {**request["time_budget"], "schema": "unknown"}})
