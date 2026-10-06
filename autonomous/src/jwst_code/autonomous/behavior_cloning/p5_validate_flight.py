"""Select BC candidates with paired native flights, then assess the frozen winner on untouched cases.

The shared evaluator computes physical metrics; this stage owns model selection, final-test order
and Teacher/BC comparison. Model weights are loaded only inside training/test workers.
"""
from __future__ import annotations

from copy import deepcopy
import csv
import hashlib
import math
from pathlib import Path

from autonomous.environment.parameter_settings import (
    CONTROLLER_NAMES,
    DYNAMICS_PARAMETER_NAMES,
    MISSION_PARAMETER_NAMES,
)
from autonomous.behavior_cloning.flight_cases import selected_scenarios, validate_episode_count
from autonomous.behavior_cloning.flight_evaluation import AcceptanceLimits, candidate_rank, compare_flight_times
from autonomous.evaluation.artifact_io import atomic_json, read_json


def validate_model(reference, teacher_reference, options, folder, *, services):
    """Select AutoML candidates on development flights, then assess the winner on untouched final seeds."""
    model = services.verify_reference(reference)
    search = read_json(model / "automl_search.json")
    if search is None:
        from autonomous.behavior_cloning.p3_train import evaluate_final_test
        from autonomous.behavior_cloning.p3_automl_search import publish_candidate

        folder.mkdir()
        final = folder / "model"
        publish_candidate(model, final)
        context = read_json(model / "learning_context.json", {})
        atomic_json(final / "learning_context.json", context)
        report = read_json(final / "training_report.json")
        if "dataset" in context:
            dataset = services.verify_reference(context["dataset"])
            report.update(test=evaluate_final_test(dataset, final / "policy.pt", device="cuda:0"),
                          test_status="evaluated_after_training")
            atomic_json(final / "training_report.json", report)
        comparison = assess_model(services.artifact_reference("model", final), teacher_reference, options,
                                  folder / "final", services=services)
        report["training_final_qualified"] = comparison["qualified"]
        atomic_json(final / "training_report.json", report)
        context["excluded_seeds"] = sorted(set(context.get("excluded_seeds", []))
                                            | {case["seed"] for case in comparison["scenarios"]})
        atomic_json(final / "learning_context.json", context)
        comparison["model"] = services.artifact_reference("model", final)
        atomic_json(folder / "comparison.json", comparison)
        return comparison
    from autonomous.behavior_cloning.p3_train import evaluate_final_test
    from autonomous.behavior_cloning.p3_automl_search import publish_candidate

    if search.get("state") != "completed" or not search.get("shortlist"):
        raise ValueError("Choose a completed BC search with a candidate shortlist")
    context = read_json(model / "learning_context.json", {})
    dataset = services.verify_reference(context["dataset"])
    folder.mkdir()
    candidates = []
    for entry in search["shortlist"]:
        source = Path(entry["directory"]).resolve(strict=True)
        candidate_root = Path(search.get("candidate_root", model / "candidates")).resolve(strict=True)
        if not source.is_relative_to(candidate_root):
            raise ValueError("Candidate directory escapes its model artifact")
        if set(entry["artifact_sha256"]) != {"policy.pt", "training_report.json", "bc_run_config.json"}:
            raise ValueError("Candidate receipt is missing required model hashes")
        for name, digest in entry["artifact_sha256"].items():
            if name not in ("policy.pt", "training_report.json", "bc_run_config.json"):
                raise ValueError("Unexpected candidate artifact")
            if hashlib.sha256((source / name).read_bytes()).hexdigest() != digest:
                raise ValueError("Shortlisted candidate changed after training")
        candidate = folder / f"candidate_{entry['index']:04d}"
        publish_candidate(source, candidate)
        atomic_json(candidate / "learning_context.json", context)
        comparison = assess_model(services.artifact_reference("model", candidate), teacher_reference, options,
                                  candidate / "flight", seed_offset=400000, services=services)
        candidates.append({"index": entry["index"], "validation_mse": entry["validation_mse"],
                           "parameters": entry.get("parameters", {}), "best_epoch": entry.get("best_epoch"),
                           "qualified": comparison["qualified"], "directory": str(candidate),
                           "flight_comparison": comparison["flight_comparison"],
                           "scenarios": comparison["scenarios"]})
        atomic_json(folder / "candidate_selection.json", {"state": "running", "candidates": candidates})
    feasible = [c for c in candidates if c["qualified"]]
    if not feasible:
        atomic_json(folder / "candidate_selection.json", {"state": "rejected", "candidates": candidates})
        raise ValueError("No BC candidate passed development flight qualification; final test was not used")
    selected = max(feasible, key=lambda c: (*candidate_rank(c["flight_comparison"]), -c["validation_mse"]))
    final = folder / "model"
    publish_candidate(selected["directory"], final)
    context["excluded_seeds"] = sorted(set(context.get("excluded_seeds", []))
                                        | {s["seed"] for s in selected["scenarios"]})
    atomic_json(final / "learning_context.json", context)
    # Selection is frozen before either the reserved action test or final native flights are read.
    selection = {"state": "selected", "selected": selected["index"], "candidates": candidates}
    atomic_json(folder / "candidate_selection.json", selection)
    report = read_json(final / "training_report.json")
    report.update(test=evaluate_final_test(dataset, final / "policy.pt", device="cuda:0"),
                  test_status="evaluated_after_candidate_selection",
                  training_search_space=search.get("settings", {}).get("space", {}),
                  training_trial=selected["index"], training_selection="flight_selected")
    atomic_json(final / "training_report.json", report)
    comparison = assess_model(services.artifact_reference("model", final), teacher_reference, options, folder / "final", services=services)
    report["training_final_qualified"] = comparison["qualified"]
    atomic_json(final / "training_report.json", report)
    context["excluded_seeds"] = sorted(set(context.get("excluded_seeds", []))
                                        | {case["seed"] for case in comparison["scenarios"]})
    atomic_json(final / "learning_context.json", context)
    comparison.update(candidate_selection=selection, model=services.artifact_reference("model", final))
    atomic_json(folder / "comparison.json", comparison)
    return comparison


def assess_model(reference, teacher_reference, options, folder, *, services, seed_offset=500000):
    """Compare one BC policy and its teacher on identical initial states and maneuver schedules."""
    model = services.verify_reference(reference)
    context = read_json(model / "learning_context.json", {})
    teacher_reference = context.get("teacher") or teacher_reference
    if teacher_reference is None:
        raise ValueError("This model has no teacher lineage; select its matching teacher before validation")
    teacher = services.verify_reference(teacher_reference)
    report = read_json(model / "training_report.json")
    teacher_config = read_json(teacher / "teacher_run_config.json")
    teacher_settings = read_json(teacher / "settings.json")
    parameters = read_json(teacher / "teacher_experiment.json")["parameters"]
    names = sorted({s["name"].rsplit("_", 1)[0] for s in teacher_settings["scenarios"]})
    validate_episode_count(options["validation_episodes"], names, "validate")
    for name in CONTROLLER_NAMES:
        expected = parameters.get(name, teacher_config["scripted"][name])
        actual = report["teacher"]["parameters"].get(name, teacher_config["scripted"][name])
        if not math.isclose(actual, expected, rel_tol=1e-9):
            raise ValueError("Selected teacher does not match the model's demonstration teacher")
    for name in DYNAMICS_PARAMETER_NAMES:
        expected = parameters.get(name, teacher_config["mission"][name])
        if not math.isclose(report["mission_contract"][name], expected, rel_tol=1e-9):
            raise ValueError("Selected teacher and BC model have different control limits")
    forbidden = set(context.get("excluded_seeds", []))
    forbidden.update(seed for split in report["splits"].values() for seed in split["seeds"])
    forbidden.update(s["seed"] for key in ("scenarios", "validation_scenarios") for s in teacher_settings[key])
    original_reference = context.get("dagger", {}).get("original_model")
    original = services.verify_reference(original_reference) if original_reference else None
    if original is not None:
        original_context = read_json(original / "learning_context.json", {})
        original_report = read_json(original / "training_report.json")
        forbidden.update(original_context.get("excluded_seeds", []))
        forbidden.update(seed for split in original_report["splits"].values() for seed in split["seeds"])
    seed = options["seed"] + seed_offset
    while True:
        scenarios = selected_scenarios(seed, names, options["validation_episodes"],
                                       episode_steps=teacher_config["episode_length_steps"])
        if max(case["seed"] for case in scenarios) > 2147483647:
            raise ValueError("No unused validation seed range remains; choose a smaller experiment seed")
        if not forbidden & {case["seed"] for case in scenarios}:
            break
        seed += 1000
    limits = read_json(teacher / "acceptance_limits.json")
    config = read_json(model / "bc_run_config.json")
    # A comparison changes policy only. Do not silently use another scene/mission/reward contract.
    for key in ("scene", "group1_scene_mode", "mission", "reward", "scripted"):
        if config[key] != teacher_config[key]:
            raise ValueError(f"Teacher and model playback differ in {key}")
    # Collection can extend episodes for extra maneuvers; that is not a different vehicle/controller.
    # Both policies receive the same base budget and independently credit their actual maneuver steps.
    budget = {"steps": teacher_config["episode_length_steps"], "source": "teacher",
              "model_saved_steps": config["episode_length_steps"], "mode": "actual_maneuver_time"}
    config.update(checkpoint=str(model / "policy.pt"), stream=False, episode_length_steps=budget["steps"])
    teacher_config = deepcopy(teacher_config)
    teacher_config.update(stream=False, episode_length_steps=budget["steps"])
    folder.mkdir()
    pairs = {}
    runs = [
        ("teacher", teacher_config, parameters),
        ("bc", config, {key: value for key, value in parameters.items() if key in MISSION_PARAMETER_NAMES}),
    ]
    if original is not None:
        original_config = read_json(original / "bc_run_config.json")
        if any(original_config[key] != config[key] for key in
               ("scene", "group1_scene_mode", "mission", "reward", "scripted")):
            raise ValueError("Original BC and DAgger playback configurations differ")
        original_config.update(checkpoint=str(original / "policy.pt"), stream=False,
                               episode_length_steps=budget["steps"])
        runs.append(("original_bc", original_config, runs[1][2]))
    for policy, base, overrides in runs:
        runner = services.runner_factory({"base_config": base, "limits": limits,
                                     "timeout_seconds": options.get("wall_minutes", 240) * 60},
                                    runtime_args=())
        pairs[policy] = runner.run(folder / policy, overrides, scenarios)
    reports = {name: read_json(folder / name / "metrics/flight_assessment.json") for name in pairs}
    flight_comparison = compare_flight_times(pairs["bc"], pairs["teacher"])
    comparison = {"schema": "jwst-bc-flight-comparison-v1", "scenarios": scenarios, "limits": limits,
                  "episode_budget": budget, "flight_comparison": flight_comparison,
                  "aggregate": pairs, "reports": reports,
                  "curves": {name: comparison_curve(folder / name / "metrics/telemetry.csv") for name in pairs},
                  "qualified": flight_comparison["feasible"]}
    if original is not None:
        comparison["dagger_comparison"] = {"original_model": original_reference,
            "before": compare_flight_times(pairs["original_bc"], pairs["teacher"]),
            "after": flight_comparison}
    atomic_json(folder / "comparison.json", comparison)
    return comparison


def maneuver_outcomes(assessment: dict, scenario: dict | None, limits: AcceptanceLimits) -> dict:
    """Summarize complete requested cycles without changing recorded constraints or flight qualification.

    No requested cycle is N/A. Missing historical evidence stays unknown; requested but uncompleted
    commands fail even when they were never issued. Hover must retain the existing settle/hold checks.
    """
    groups = {"hover_continue": ("hover", "continue_inspection"),
              "abort_return": ("abort", "return_to_inspect")}
    if scenario is None or "commands" not in scenario:
        return {name: {"status": "unknown"} for name in groups}
    expected = {command: sum(item["command"] == command for item in scenario["commands"])
                for commands in groups.values() for command in commands}
    fields = {"hover": ("hover_completed_count", "hover_failed_count"),
              "continue_inspection": ("hover_inspect_completed_count", "hover_inspect_failed_count"),
              "abort": ("abort_completed_count", "abort_failed_count"),
              "return_to_inspect": ("return_to_inspect_count", "return_failed_count")}
    summary, outcomes = assessment.get("summary", {}), {}
    for name, commands in groups.items():
        requested = {command: expected[command] for command in commands}
        if not any(requested.values()):
            outcomes[name] = {"status": "not_applicable", "requested": requested}
            continue
        recorded = [summary.get(field) for command in commands for field in fields[command]]
        if any(type(value) not in (int, float) or not math.isfinite(value) for value in recorded):
            outcomes[name] = {"status": "unknown", "requested": requested}
            continue
        missing = sum(max(0, expected[command] - summary[fields[command][0]]) for command in commands)
        failures = sum(summary[fields[command][1]] for command in commands)
        passed = missing == 0 and failures == 0 and requested[commands[0]] == requested[commands[1]]
        if name == "hover_continue":
            segments = assessment.get("hover_segments")
            if segments is None and passed:
                outcomes[name] = {"status": "unknown", "requested": requested}
                continue
            passed &= len(segments or []) >= expected["hover"]
            passed &= all(segment.get("settle_s") is not None
                          and segment["settle_s"] <= limits.maximum_hover_settle_seconds
                          and segment.get("stable_s", 0) + 1e-8 >= limits.hover_hold_seconds
                          for segment in segments or [])
        else:
            margin = assessment.get("constraints", {}).get("abort_time")
            if margin is None and passed:
                outcomes[name] = {"status": "unknown", "requested": requested}
                continue
            passed &= type(margin) in (int, float) and math.isfinite(margin) and margin <= 0
        outcomes[name] = {"status": "pass" if passed else "fail", "requested": requested,
                          "missing": missing, "failures": failures}
    return outcomes


def comparison_curve(path):
    """Keep a bounded first-episode display trace; CSV remains the source for full-resolution results."""
    rows = []
    with path.open(encoding="utf-8", newline="") as stream:
        for row in csv.DictReader(stream):
            if int(row["episode_id"]) != 1:
                break
            rows.append({key: float(row[key]) if row.get(key) and math.isfinite(float(row[key])) else None
                         for key in ("step", "speed_mps", "standoff_error_m", "camera_pointing_error_deg")})
    stride = max(1, math.ceil(len(rows) / 400))
    return rows[::stride]
