"""Read saved BC artifacts and recorded progress for shared Dashboard and CLI presentation.

It also caches each saved model's command support for the flight gates by its records' file state; the rule itself
is p5_validate_flight.model_command_support.
"""
from __future__ import annotations

import csv
import json
import math
import os
import re
from copy import deepcopy
from functools import lru_cache
from pathlib import Path

from autonomous.behavior_cloning.automl_settings import TRAINING_PARAMETERS
from autonomous.behavior_cloning.flight_evaluation import AcceptanceLimits, candidate_rank
from autonomous.behavior_cloning.p2_collect_demonstrations import COLLECTION_FAMILIES
from autonomous.behavior_cloning.p5_region_checks import REGION_CHECK_RECEIPTS
from autonomous.behavior_cloning.p5_validate_flight import (
    REGION_CHECKS, REGION_DYNAMIC_CHECK_ENV, maneuver_outcomes, model_command_support,
)
from autonomous.behavior_cloning.workflow import FINISHED, verify_reference
from autonomous.behavior_cloning.workflow_checkpoint import case_identifier
from autonomous.environment.definitions import (
    MANEUVER_EVENT_FIELDS, SUPERSEDED_STEP_FIELDS, VIEWPOINT_EVENT_FIELDS,
)
from autonomous.environment.parameter_settings import CONTROL_PARAMETERS
from autonomous.evaluation.artifact_io import read_json
from interface.learning_requests import learning_episode_plan


# ---- Display contracts -------------------------------------------------------------------------

# Stage 5 traces: teacher and BC only. original_bc is still flown and recorded, but no view reads it.
# v2 adds viewpoint-goal curves and event marks from telemetry.jsonl for viewpoint and maneuvers cases only.
TRACE_SCHEMA = "jwst-bc-validation-traces-v2"
TRACE_POLICIES = ("teacher", "bc")
TRACE_COLUMNS = ("unique_coverage_fraction", "standoff_error_m", "speed_mps", "camera_pointing_error_deg")
DIFFERENCE_COLUMNS = TRACE_COLUMNS[1:]
VIEWPOINT_TRACE_FIELDS = ("viewpoint_arc_m", "viewpoint_attitude_error_deg")    # telemetry.jsonl only
TRACE_EVENT_FIELDS = (*MANEUVER_EVENT_FIELDS, *VIEWPOINT_EVENT_FIELDS, SUPERSEDED_STEP_FIELDS[0])
EVENT_TRACE_FAMILIES = ("maneuvers", "viewpoint")   # case families whose traces read the jsonl stream
TRACE_POINTS = 400        # samples per episode, the same bound as the stored first-episode curves
TRACE_CACHE_FILES = 8     # parsed telemetry files kept in memory: four comparisons of teacher and BC

MODEL_CHECK_ROWS = 64                          # receipt rows shown per model check; the task keeps the rest
STEP_PATTERN = re.compile(r'"step": (-?[0-9]+)')     # json.dumps spelling of a row's own control step
EVENT_MARK = '_event": true'                         # some event field is true; the row is then decoded

# Dashboard overview (overview_view): the fields bc_workbench.js reads from each heavy recorded object, because the
# workbench reloads GET /api/learning every 4 s. A spec is True (keep whole), a tuple (keep these keys), a dict
# (project each key by its spec), [spec] (project every item) or a callable (compute a compact value).
TIME_ROW_VIEW = ("scenario", "family", "metric", "seed", "baseline_seconds", "candidate_seconds", "ratio",
                 "skipped", "quality_pass", "coverage", "schedule_complete")   # time tables, ratios and gap charts
RESULT_VIEW = dict.fromkeys(("feasible", "evaluation_value", "objective", "worst_reward", "policy_reward",
                             "family_scores", "category_ratios", "constraints", "attitude_lever_arm_m"), True) | {
    "time_comparison": [TIME_ROW_VIEW],
    "impulse_comparison": [("family", "seed", "baseline_completion_seconds", "candidate_completion_seconds",
                            "baseline_impulse_ns", "candidate_impulse_ns", "ratio")]}     # Stage 1 score cards
SEARCH_SUMMARY_VIEW = dict.fromkeys(("error", "path", "rows", "status", "scene", "scenarios", "best_trial"), True) | {
    "search_result": RESULT_VIEW, "validation": {"candidate": RESULT_VIEW, "baseline": ("objective",)}}
TEACHER_SUMMARY_VIEW = dict.fromkeys(("error", "plans_error", "path", "rows", "status", "scene", "scenarios",
                                      "collection_plan", "dagger_plan", "assessment_plan"), True) | {
    "validation": {"candidate": ("evaluation_value", "objective", "episode_count")}}    # teacher card, plans
EPISODE_VIEW = dict.fromkeys(("scenario", "seed", "feasible", "constraints", "translation_impulse_ns",
                              "qualification_coverage"), True) | {      # Stage 5 tiles, flight checks, DAgger effect
    "timings": ("coverage_seconds",), "task_completion": ("translation_impulse_ns",),
    "peak_limit_fractions": ("speed", "angular_rate"), "hover_segments": [("interrupted", "settle_s", "stable_s")],
    "summary": ("safety", "unique_coverage_fraction", "standoff_mae_m", "p95_pointing_error_deg",
                "abort_response_time_s"),
    "maneuver_outcomes": {group: ("status", "interrupted")
                          for group in ("hover_continue", "abort_return", "viewpoint")}}
SELECTION_VIEW = {"selected": True, "candidates": [{"index": True, "qualified": True, "objective": True,
                                                    "flight_comparison": ("evaluation_value",)}]}   # candidate ranking
COMPARISON_VIEW = dict.fromkeys(("qualified", "capabilities", "limits", "model", "episode_budget",
                                 "flight_backend"), True) | {
    "scenarios": [{"name": True, "seed": True, "coverage_required": True, "commands": [("command",)]}],
    "reports": {policy: {"episodes": [EPISODE_VIEW]} for policy in ("teacher", "bc", "original_bc")},
    "flight_comparison": {"time_comparison": [TIME_ROW_VIEW]},
    "dagger_comparison": {side: {"time_comparison": [TIME_ROW_VIEW]} for side in ("before", "after")},
    "curves": {policy: [("step", *DIFFERENCE_COLUMNS)] for policy in TRACE_POLICIES},   # charts without traces
    "candidate_selection": SELECTION_VIEW}
DAGGER_ROUND_VIEW = dict.fromkeys(("round", "new_samples", "training_samples", "validation_mse"), True) | {
    # The rounds table shows "qualified / flights" of each round's BC rollout, not its episodes.
    "rollout": lambda rollout: {"episode_count": len(rollout.get("episodes") or []),
                                "qualified": sum(bool(episode.get("feasible"))
                                                 for episode in rollout.get("episodes") or [])}}
TASK_VIEWS = {
    "optimize_progress": {"settings": ("budget",), "importance": True,
                          "trials": [{"index": True, "result": ("feasible", "evaluation_value", "objective",
                                                                "family_scores", "policy_reward")}]},
    "optimization_summary": SEARCH_SUMMARY_VIEW,
    "collect_progress": {"episodes": [dict.fromkeys(("episode", "scenario_family", "scenario_variant", "samples",
                                                     "qualified", "completed", "rejection_reasons"), True)
                                      | {"recovery_perturbation": ("enabled", "burst_count", "perturbed_steps")}]},
    "collection_teacher_summary": TEACHER_SUMMARY_VIEW,
    "dagger_progress": dict.fromkeys(("state", "round", "rounds", "phase", "error", "model"), True)
                       | {"round_results": [DAGGER_ROUND_VIEW]},
    "dagger_result": {"model": True, "rounds": [DAGGER_ROUND_VIEW]},
    "validate_progress": COMPARISON_VIEW, "selection_progress": SELECTION_VIEW,
    "development_comparisons": [{"index": True, "comparison": COMPARISON_VIEW}],
}


def read_learning_results(item):
    """Attach recorded stage details to an owned task after its lifecycle state has been resolved."""
    folder = Path(item["directory"])
    for stage, relative in (("optimize", "optimize/search.json"), ("collect", "collect/dataset/manifest.json"),
                            ("train", "train/training_progress.json"), ("dagger", "dagger/dagger_progress.json"),
                            ("validate", "validate/comparison.json")):
        item[stage + "_progress"] = read_json(folder / relative)
    item["dagger_result"] = read_json(folder / "dagger/result.json")
    item["automl_progress"] = read_json(folder / "train/automl_search.json")
    search = item['automl_progress']
    if search and search.get('state') == 'running':
        active = [entry for entry in search.get('trials', []) if entry.get('state') == 'running']
        search['running_trials'] = []
        for entry in active:
            candidate = Path(entry['directory']).resolve()
            if not candidate.is_relative_to((folder / 'train/candidates').resolve()):
                raise ValueError('Training progress path escapes its model task')
            progress = read_json(candidate / 'training_progress.json')
            search['running_trials'].append({'index': entry['index'], 'progress': progress})
        if search['running_trials']:
            current = search['running_trials'][0]
            search.update(current=current['progress'], active_trial=current['index'] + 1)
    item["selection_progress"] = read_json(folder / "validate/candidate_selection.json")
    item["development_comparisons"] = []
    for candidate in (item["selection_progress"] or {}).get("candidates", []):
        directory = (folder / "validate" / f"candidate_{candidate['index']:04d}" / "flight").resolve()
        if not directory.is_relative_to((folder / "validate").resolve()):
            raise ValueError("Candidate comparison escapes its task")
        comparison = read_json(directory / "comparison.json")
        if comparison:
            comparison_maneuver_outcomes(comparison)
            item["development_comparisons"].append({"index": candidate["index"], "comparison": comparison})
    comparison_maneuver_outcomes(item["validate_progress"])
    if item.get("purpose") in REGION_CHECKS:
        # A region check task records its receipt instead of a Stage 5 comparison.
        item["region_check"] = read_json(folder / "validate" / REGION_CHECK_RECEIPTS[item["purpose"]])
    item["collection_progress"] = read_json(folder / "collect/collection_progress.json")
    collection = item["collection_progress"]
    if collection and collection.get("state") == "running" and collection.get("active_batch"):
        batch = (folder / "collect" / collection["active_batch"]).resolve()
        if batch.parent != (folder / "collect").resolve():
            raise ValueError("Invalid active collection batch")
        live = read_json(batch / "dataset/manifest.json")
        plan = read_json(batch / "experiment.json", {}).get("scenarios", [])
        # Parallel native cases publish individual shards before the batch merge is available.
        indexed = list(enumerate(live['episodes'])) if live else []
        checkpoint_cases = _checkpoint_case_paths(batch)
        if not live and checkpoint_cases is not None:
            for index, paths in checkpoint_cases.items():
                if paths.get('dataset'):
                    shard = read_json(paths['dataset'] / 'manifest.json', {})
                    indexed.extend((index, entry) for entry in shard.get('episodes', []))
        elif not live and (batch / 'workers').is_dir():
            for index in range(len(plan)):
                child = batch / 'workers' / f'case_{index:05d}'
                if not child.resolve().is_relative_to(batch):
                    raise ValueError('Demonstration progress path escapes its batch')
                shard = read_json(child / 'dataset/manifest.json', {})
                indexed.extend((index, entry) for entry in shard.get('episodes', []))
        offset = collection["recorded_before_batch"]
        saved = (item["collect_progress"] or {}).get("episodes", [])
        # Completed shards are visible immediately while the native batch is still flying later episodes.
        if indexed and len(saved) == offset:
            entries = [{**entry, "episode": offset + index + 1,
                        "scenario_family": plan[index]["name"].rsplit("_", 1)[0],
                        "episode_steps": collection["episode_steps"]}
                       for index, entry in indexed if index < len(plan)]
            item["collect_progress"] = {**(live or {}), "episodes": saved + entries}
            collection["qualified"] = {**collection["qualified"]}
            for entry in entries:
                collection["qualified"][entry["scenario_family"]] += bool(entry["qualified"] and entry["completed"])
        status = read_json(batch / "metrics/status.json", {})
        latest = status.get("latest") or {}
        if latest.get("episode_id"):
            collection.update(current_episode=offset + latest["episode_id"], current_step=latest["step"],
                              current_phase=latest["phase"])
    if collection and item["state"] in FINISHED and collection.get("state") in ("running", "calibrating"):
        collection.update(state=item["state"], error=item.get("error"))
    study_output = Path(item.get("study_output", folder / "optimize"))
    item["optimization_summary"] = optimization_summary(study_output)
    item["optimize_progress"] = read_json(study_output / "search.json")
    model = (item.get("stage_artifacts", {}).get("train", {}).get("model")
             or item.get("artifacts", {}).get("model") or item.get("inputs", {}).get("model"))
    model_directory = (folder / "train" if item["automl_progress"] or item["train_progress"]
                       else Path(model["path"]) if model else None)
    # Validation after refinement describes the DAgger model, not the earlier training checkpoint.
    refined = "dagger" in item.get("completed_stages", [])
    item["training_summary"] = (training_summary(model_directory, selection=None if refined else item["selection_progress"],
                                                comparison=None if refined else item["validate_progress"])
                                if model_directory is not None else None)
    teacher = item.get("artifacts", {}).get("teacher") or item.get("inputs", {}).get("teacher")
    if teacher and "collect" in item["stages"]:
        try:
            item["collection_teacher_summary"] = optimization_summary(verify_reference(teacher), teacher=True)
        except (OSError, ValueError, KeyError, TypeError) as exc:
            item["collection_teacher_summary"] = {"error": str(exc)}
    item["folder"] = str(folder)
    item['flight_activity'] = learning_flight_activity(folder, item, study_output)
    return item


def optimization_summary(directory, *, teacher=False):
    """Present frozen search receipts or a verified teacher's executable parameters, never live form edits."""
    directory = Path(directory)
    settings = read_json(directory / "settings.json")
    if settings is None:
        return None
    result = read_json(directory / "result.json", {})
    config = (read_json(directory / "teacher_run_config.json", {}) if teacher else settings.get("base_config", {}))
    # A reusable teacher uses pinned export files. Its optional, mutable search history is not a source of truth.
    search = {} if teacher else read_json(directory / "search.json", {})
    feasible = [trial for trial in search.get("trials", []) if (trial.get("result") or {}).get("feasible")]
    best = max(feasible, key=lambda trial: candidate_rank(trial["result"]), default=None)
    if result.get("best_trial") is not None:
        best = next((trial for trial in feasible if trial["index"] == result["best_trial"]), None)
    selected = result.get("parameters", best["parameters"] if best else None)
    if teacher:
        selected = read_json(directory / "teacher_experiment.json", {}).get("parameters", {})
    # Old qualified exports may predate all-parameter search. Unsearched values came from their frozen config.
    fixed = settings.get("fixed_parameters", {})
    rows = []
    for name, (section, label, unit, *_rest) in CONTROL_PARAMETERS.items():
        baseline = config.get(section, {}).get(name)
        rows.append({"name": name, "label": label, "unit": unit,
                     "initial": settings.get("initial_parameters", {}).get(name, fixed.get(name, baseline)),
                     "range": settings.get("bounds", {}).get(name),
                     "selected": selected.get(name, fixed.get(name, baseline)) if selected is not None else None})
    validation = result.get("validation", {} if teacher else read_json(directory / "validation.json", {}))
    tested = {item["name"].rsplit("_", 1)[0] for item in settings.get("scenarios", [])}
    validated = {item["name"].rsplit("_", 1)[0] for item in settings.get("validation_scenarios", [])}
    return {"path": str(directory), "rows": rows,
            "status": result.get("status", "validated_teacher" if teacher else
                                 "feasible_unvalidated" if best else "searching"),
            "teacher_exported": result.get("teacher_exported") is True,
            "best_trial": result.get("best_trial", best["index"] if best else None),
            "search_result": result.get("search_result", best["result"] if best else None),
            "validation": validation,
            "scene": config.get("group1_scene_mode") if config.get("scene") == "group1" else config.get("scene"),
            "scenarios": sorted(tested),
            "collection_families": [name for name in COLLECTION_FAMILIES if name in tested & validated]}


def overview_view(overview):
    """Trim LearningTasks.overview to what the workbench reads; every kept value is the recorded one.

    Lifecycle fields stay. Per task (TASK_VIEWS): Stage 1 keeps each parameter set's index and ranking values,
    the budget and importance; a dataset keeps the per-episode counts and the latest-episode text; DAgger keeps
    its round state, refined model and per round the samples, validation error and BC flight counts (result
    rounds only when progress has none); each comparison keeps its verdict, scope, flight-check, maneuver,
    DAgger-effect and Live-reference fields, the curves drawn without traces and the candidate ranking; search and
    teacher summaries keep their parameter cards and teacher plans. LearningTasks.get, the CLI status and recovery
    checks keep the full records.
    """
    tasks = []
    for task in overview["tasks"]:
        view = {**task, **{key: _view(task[key], spec) for key, spec in TASK_VIEWS.items() if key in task}}
        if (task.get("dagger_progress") or {}).get("round_results") is not None and view.get("dagger_result"):
            view["dagger_result"].pop("rounds", None)          # the page reads the progress rounds first
        tasks.append(view)
    teachers = {path: _view(summary, TEACHER_SUMMARY_VIEW) for path, summary in overview["teacher_summaries"].items()}
    return {**overview, "tasks": tasks, "teacher_summaries": teachers}


def _view(value, spec):
    """Project one recorded value by an overview spec; absent keys stay absent and other shapes pass unchanged."""
    if spec is True or value is None:
        return value
    if callable(spec):
        return spec(value)
    if isinstance(spec, list):
        return [_view(item, spec[0]) for item in value] if isinstance(value, list) else value
    if not isinstance(value, dict):
        return value
    rules = dict.fromkeys(spec, True) if isinstance(spec, tuple) else spec
    return {key: _view(value[key], rule) for key, rule in rules.items() if key in value}


def feedback_gate_summary(result):
    """Reduce a stored feedback-sensitivity result to the status and failures the Dashboard and CLI show."""
    if not isinstance(result, dict):
        return None
    return {"status": result.get("status"), "failed": result.get("status") == "failed",
            "failures": list(result.get("failures", [])),
            "skipped_probes": list(result.get("skipped_probes", []))}


def relabelled_rows(report):
    """Count the expert-relabelled copies a training report learned from, per split; None for older reports."""
    splits = report.get("splits") if isinstance(report, dict) else None
    if not isinstance(splits, dict):
        return None
    counts = {name: splits.get(name, {}).get("relabelled", {}).get("kept") for name in ("train", "validation")}
    return counts if all(isinstance(value, int) for value in counts.values()) else None


def training_summary(directory, *, selection=None, comparison=None):
    """Present recorded model choices and search ranges, distinguishing action-error and flight selection."""
    directory = Path(directory)
    search = read_json(directory / "automl_search.json", {})
    report = read_json(directory / "training_report.json", {})
    if not search and not report:
        return None
    space = search.get("settings", {}).get("space") or report.get("training_search_space", {})
    # The search receipt owns candidate selection; a trial that failed the feedback gate is never published.
    eligible = [trial for trial in search.get("trials", []) if trial.get("state") == "completed"
                and trial.get("feedback_gate") != "failed"
                and type(trial.get("validation_mse")) in (int, float) and math.isfinite(trial["validation_mse"])]
    selected = (next((trial for trial in eligible if trial["index"] == search["selected"]), None)
                if search.get("selected") is not None
                else min(eligible, key=lambda trial: trial["validation_mse"], default=None))
    status = ("training_selected" if search.get("state") == "completed" else
              "training_gate_failed" if search.get("state") == "failed" else
              "best_observed" if selected else "training_pending") if search else "saved_model"
    if selection:
        if selection.get("selected") is not None:
            index = selection["selected"]
            flight = next((entry for entry in selection.get("candidates", []) if entry["index"] == index), {})
            trained = next((entry for entry in search.get("trials", search.get("shortlist", []))
                            if entry["index"] == index), {})
            selected = {**trained, **flight}
            if not selected.get("parameters"):
                selected["parameters"] = trained.get("parameters", {})
            if flight.get("directory"):
                report = read_json(Path(flight["directory"]) / "training_report.json", {})
            status = "flight_selected"
            if comparison is not None:
                status = "flight_validated" if comparison.get("qualified") else "final_validation_failed"
        elif selection.get("state") == "rejected":
            status, selected, report = "flight_selection_failed", None, {}
        else:
            status = "flight_selection_running"
    elif report.get("training_selection") == "flight_selected":
        status = "flight_selected"
        if type(report.get("training_final_qualified")) is bool:
            status = "flight_validated" if report["training_final_qualified"] else "final_validation_failed"
    sizes = report.get("hidden_sizes", [])
    parameters = {key: report.get(key) for key in ("learning_rate", "batch_size", "weight_decay")}
    parameters.update(hidden_width=sizes[0] if sizes and len(set(sizes)) == 1 else None,
                      hidden_layers=len(sizes) if sizes else None)
    parameters.update((selected or {}).get("parameters", {}))
    rows = []
    for name, base in TRAINING_PARAMETERS.items():
        saved = space.get(name, {})
        rows.append({"name": name, "label": base["label"], "initial": saved.get("value"),
                     "range": [saved["low"], saved["high"]] if "low" in saved and "high" in saved else None,
                     "choices": saved.get("choices"), "step": saved.get("step"),
                     "selected": parameters.get(name)})
    return {"path": str(directory), "rows": rows, "status": status,
            "trial": (selected or {}).get("index", report.get("training_trial")),
            "validation_mse": (selected or {}).get("validation_mse", report.get("best_validation_mse")),
            "best_epoch": (selected or {}).get("best_epoch") or report.get("best_epoch"),
            "validation_recorded_mse": report.get("best_validation_recorded_mse"),
            "relabelled_rows": relabelled_rows(report),
            "feedback_gate": feedback_gate_summary(report.get("feedback_sensitivity")),
            "continuation_parent": report.get("continuation_parent"),
            "lineage": read_json(directory / "learning_context.json", {}),
            "maneuver_support": maneuver_support(directory), "model_checks": model_checks(directory)}


def maneuver_support(directory):
    """Which commands a saved BC model may receive (p5_validate_flight.model_command_support), cached per file state.

    The model named by JWST_BC_REGION_DYNAMIC_CHECK runs in check mode, because its own region_dynamic check has to
    send the in-flight component commands.
    """
    directory = Path(directory)
    stamps = tuple(_file_stamp(directory / name) for name in ("training_report.json", "model_info.json"))
    return deepcopy(_maneuver_support(str(directory), stamps, _region_dynamic_check(directory)))


def flight_maneuver_support(config):
    """Maneuver support of the BC model a flight runs; None for Scripted (including teachers) and PPO flights."""
    if not isinstance(config, dict) or config.get("controller") != "bc" or not config.get("checkpoint"):
        return None
    return maneuver_support(_model_directory(config["checkpoint"]))


def bc_region_commands_enabled(checkpoint):
    """Environment gate for a BC flight's component commands: its model passed the component launch checks.

    The client gate (unsupported_commands) still keeps in-flight task changes for models that also passed
    region_dynamic, or for the one model under that check; this gate only lets the environment accept them.
    """
    return bool(checkpoint) and maneuver_support(_model_directory(checkpoint))["families"]["region_launch"]


def model_checks(directory):
    """Recorded post-publication region checks of a model: status, backend and the receipt's bounded rows."""
    info = read_json(Path(directory) / "model_info.json", {})
    validations = info.get("validations") if isinstance(info, dict) else None
    checks = {}
    for name in REGION_CHECKS:
        receipts = validations.get(name) if isinstance(validations, dict) else None
        if not isinstance(receipts, dict) or not receipts:
            continue
        backend = "process" if "process" in receipts else next(iter(receipts))
        saved = receipts[backend] if isinstance(receipts[backend], dict) else {}
        check = {"status": saved.get("status"), "backend": backend, "comparison": saved.get("comparison"),
                 "validated_at": saved.get("validated_at"), "receipt": None}
        try:
            receipt = read_json(Path(saved["comparison"]), {}) if saved.get("comparison") else {}
        except (OSError, ValueError) as exc:
            check["error"] = f"The {name} receipt could not be read ({exc})"
        else:
            check["receipt"] = {key: value[:MODEL_CHECK_ROWS] if isinstance(value, list) else value
                                for key, value in receipt.items()} if isinstance(receipt, dict) else None
        checks[name] = check
    return checks


def _model_directory(checkpoint):
    """A checkpoint's model directory; os.path.isdir is False on any OSError, so an unreadable model is denied."""
    checkpoint = Path(checkpoint).expanduser()
    return checkpoint if os.path.isdir(checkpoint) else checkpoint.parent


def _region_dynamic_check(directory):
    """True only inside the region_dynamic check of exactly this model directory."""
    value = os.environ.get(REGION_DYNAMIC_CHECK_ENV)
    try:
        return bool(value) and Path(value).resolve() == Path(directory).resolve()
    except (OSError, ValueError):
        return False


def _file_stamp(path):
    """Size and modification time key the support cache; None for a missing or unreadable file."""
    try:
        stat = path.stat()
    except OSError:
        return None
    return stat.st_size, stat.st_mtime_ns


@lru_cache(maxsize=64)
def _maneuver_support(directory, _stamps, check_mode):
    """model_command_support once per state of the two records; the stamps only key the cache."""
    return model_command_support(directory, check_mode)


def recovery_summary(item, *, verify=False):
    """Read owned checkpoint metadata; explicit verification uses the original checkpoint owners.

    Ignore captures, data shards, per-case attempts and archived scheduler trees. Routine polling reads
    small JSON records only; it never loads or hashes tensor generations or committed flight artifacts.
    """
    from autonomous.behavior_cloning.training_checkpoint import inspect_training_recovery
    from autonomous.behavior_cloning.p3_automl_search import require_training_study
    from autonomous.behavior_cloning.workflow_checkpoint import StageCheckpoint, scientific_options

    folder = Path(item["directory"]).resolve()
    result = {"available": False, "reason": None, "verified": verify, "stage": item.get("stage"),
              "completed_stages": list(item.get("completed_stages", [])), "training": [],
              "cases": {"completed": 0, "total": 0},
              "restart_scope": "Incomplete epochs and flight cases may run again; committed work is reused."}
    plans = []
    for current, directories, _files in os.walk(folder, followlinks=False):
        parent = Path(current)
        if "checkpoints" in directories:
            plans.extend((parent / "checkpoints").glob("*/plan.json"))
        directories[:] = [name for name in directories if name not in
                          {"checkpoints", "metrics", "dataset", "group2_capture", "execution_attempts", ".git"}
                          and not name.startswith("case_") and not (parent / name).is_symlink()]
    result["has_plan"] = any(path.parent.name.startswith("workflow_") and
                             path.parent.parent.parent == folder for path in plans)
    for path in sorted(plans):
        if not path.resolve().is_relative_to(folder):
            raise ValueError("Checkpoint plan escapes its owned task")
        plan = read_json(path)
        try:
            store = StageCheckpoint.open_saved(path)
        except (OSError, ValueError, KeyError, TypeError) as exc:
            if verify:
                raise
            result["reason"] = result["reason"] or str(exc)
            store = None
        if path.parent.name.startswith("workflow_"):
            identity = plan["identity"]
            if "options" in identity and identity["options"] != scientific_options(item["settings"]):
                result["reason"] = result["reason"] or "Workflow scientific settings changed since the saved plan"
            if identity.get("purpose", "training") != item.get("purpose", "training"):
                result["reason"] = result["reason"] or "Workflow purpose differs from the saved plan"
        if path.parent.name == "cases":
            cases = plan["identity"]["cases"]
            result["cases"]["total"] += len(cases)
            for number, case in enumerate(cases):
                receipt = read_json(path.parent / ("case_" + case_identifier(number, case) + ".json"))
                if receipt is not None:
                    if receipt.get("fingerprint") != plan["fingerprint"]:
                        raise ValueError("Flight receipt differs from its case plan")
                    result["cases"]["completed"] += 1
        if path.parent.name.startswith("workflow_"):
            for stage in plan["identity"].get("stages", []):
                receipt = read_json(path.parent / (stage + ".json"))
                if receipt is not None and receipt.get("fingerprint") == plan["fingerprint"]:
                    if stage not in result["completed_stages"]:
                        result["completed_stages"].append(stage)
        if verify:
            for receipt in path.parent.glob("*.json"):
                if receipt.name != "plan.json":
                    store.load(receipt.stem)
    training = folder / "train"
    search = read_json(training / "automl_search.json", {})
    try:
        require_training_study(training, verify=verify)
    except (OSError, ValueError) as exc:
        if verify:
            raise
        result["reason"] = result["reason"] or str(exc)
    rows = [(Path(entry["directory"]), entry.get("index"), None, entry.get("state"))
            for entry in search.get("trials", []) if entry.get("directory")]
    if not search and training.is_dir():
        rows.append((training, None, None, None))
    rows.extend((path / "round_model", None, int(path.name.split("_")[-1]), None)
                for path in sorted((folder / "dagger").glob("round_*")) if (path / "round_model").is_dir())
    for directory, trial, round_number, state in rows:
        if not directory.resolve().is_relative_to(folder):
            raise ValueError("Training checkpoint path escapes its owned task")
        progress = read_json(directory / "training_progress.json", {})
        saved = inspect_training_recovery(directory, verify=verify)
        result["training"].append({"directory": str(directory), "trial": trial, "round": round_number,
            "state": state or progress.get("state", "not_started"), "current_epoch": progress.get("epoch"), **saved})
    return result


def artifact_episode_plans(directory):
    """Read saved dataset/model lineage once; absent legacy lineage cannot supply inferred scenarios."""
    context = read_json(Path(directory) / "learning_context.json", {})
    reference = context.get("teacher")
    if reference is None:
        return None
    teacher = verify_reference(reference)
    scenarios = read_json(teacher / "settings.json")["scenarios"]
    names = sorted({case["name"].rsplit("_", 1)[0] for case in scenarios})
    return {**{stage: {**learning_episode_plan(names, stage), "teacher_path": str(teacher)}
               for stage in ("collect", "dagger", "validate")}, "teacher_path": str(teacher)}


def comparison_maneuver_outcomes(comparison):
    """Enrich in-memory display episodes from recorded cases without rewriting comparison artifacts."""
    if not comparison:
        return
    limits = AcceptanceLimits(**comparison.get("limits", {}))
    scenarios = {(case["name"], case["seed"]): case for case in comparison.get("scenarios", [])}
    for report in comparison.get("reports", {}).values():
        for episode in report.get("episodes", []):
            case = scenarios.get((episode.get("scenario"), episode.get("seed")))
            episode["maneuver_outcomes"] = maneuver_outcomes(episode, case, limits)


def validation_batch(value):
    """Name one recorded stage 5 comparison: the final assessment or a development candidate index."""
    if value == "final":
        return value
    if isinstance(value, str) and re.fullmatch(r"[0-9]{1,4}", value):
        return int(value)
    raise ValueError("Validation batch must be final or a development candidate index")


def validation_traces(folder, batch="final"):
    """Sample teacher and BC telemetry for every paired seed of one recorded comparison; never writes files."""
    batch = validation_batch(batch)
    root = (Path(folder) / "validate").resolve()
    path = (root / "comparison.json" if batch == "final"
            else root / f"candidate_{batch:04d}" / "flight" / "comparison.json").resolve()
    if not path.is_relative_to(root):
        raise ValueError("Validation comparison escapes its task")
    comparison = read_json(path)
    if comparison is None:
        raise FileNotFoundError("No recorded stage 5 comparison for this batch")
    result = {"schema": TRACE_SCHEMA, "batch": batch, "available": False}
    recorded = comparison.get("flight_directories") or {}
    if set(recorded) - {"teacher", "bc", "original_bc"}:
        raise ValueError("Unknown validation policy directory")
    if not set(TRACE_POLICIES) <= set(recorded):
        return {**result, "reason": "This comparison predates recorded flight directories"}
    cases = comparison.get("scenarios") or []
    seeds = [case["seed"] for case in cases]
    if not seeds or len(set(seeds)) != len(seeds):
        raise ValueError("Comparison cases are missing or repeat a seed")
    longest = max([episode.get("steps") or 0 for policy in TRACE_POLICIES
                   for episode in comparison.get("reports", {}).get(policy, {}).get("episodes", [])]
                  + [comparison.get("episode_budget", {}).get("steps") or 1])
    points = max(100, min(TRACE_POINTS, 6400 // len(seeds)))      # also bounds 100-seed comparisons
    stride = max(1, math.ceil(longest / points))
    # Only viewpoint and maneuvers cases read telemetry.jsonl; older families keep the CSV-only v1 content.
    marked = [index for index, case in enumerate(cases) if case["name"].rsplit("_", 1)[0] in EVENT_TRACE_FAMILIES]
    policies = {}
    for policy in TRACE_POLICIES:
        metrics = Path(recorded[policy]) / "metrics"
        telemetry, stream = (metrics / "telemetry.csv").resolve(), (metrics / "telemetry.jsonl").resolve()
        if not telemetry.is_relative_to(root) or not stream.is_relative_to(root):
            raise ValueError("Validation telemetry escapes its task")
        if not telemetry.is_file():
            return {**result, "reason": f"Recorded {policy} telemetry is missing"}
        stat = telemetry.stat()
        sampled = _telemetry_samples(str(telemetry), stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns, stride)
        if sampled["missing"]:
            return {**result, "reason": "Recorded telemetry lacks " + ", ".join(sampled["missing"])}
        by_seed = {episode["seed"]: episode for episode in sampled["episodes"]}
        if len(by_seed) != len(sampled["episodes"]) or set(by_seed) != set(seeds):
            raise ValueError(f"Recorded {policy} telemetry seeds differ from the comparison cases")
        episodes = [{"scenario": case["name"], **{key: list(value) if isinstance(value, tuple) else value
                                                  for key, value in by_seed[case["seed"]].items()
                                                  if key != "episode_id"}} for case in cases]
        if marked:
            offsets = read_json(metrics / "status.json", {}).get("episode_offsets") or {}
            missing = _attach_jsonl_samples(stream, offsets, [(episodes[index], by_seed[cases[index]["seed"]]
                                                               ["episode_id"]) for index in marked], stride)
            if missing:
                return {**result, "reason": f"Recorded {policy} {missing}"}
        policies[policy] = {"dt_s": sampled["dt_s"], "episodes": episodes}
    return {**result, "available": True, "stride_steps": stride, "seeds": seeds, "policies": policies,
            "bc_minus_teacher": [_paired_differences(teacher, bc) for teacher, bc in
                                 zip(policies["teacher"]["episodes"], policies["bc"]["episodes"])]}


@lru_cache(maxsize=TRACE_CACHE_FILES)
def _telemetry_samples(path, _size, _modified_ns, _changed_ns, stride):
    """Read one recorded telemetry CSV once per file state; the stat values only key the cache."""
    required = ("episode_id", "seed", "step", "dt_s", *TRACE_COLUMNS, "translation_effort_ns")
    with open(path, newline="", encoding="utf-8") as handle:
        reader = csv.reader(handle)
        header = next(reader, [])
        missing = tuple(name for name in required if name not in header)
        if missing:
            return {"missing": missing, "dt_s": None, "episodes": ()}
        column = {name: header.index(name) for name in required}
        episodes, current, seen, dt_s = [], None, set(), None
        for row in reader:
            episode_id, seed, step = (int(row[column["episode_id"]]), int(row[column["seed"]]),
                                      int(row[column["step"]]))
            if current is None or episode_id != current["episode_id"]:
                if episode_id in seen:
                    raise ValueError("Recorded telemetry episodes are not contiguous")
                if current is not None:
                    episodes.append(_close_episode(current))
                seen.add(episode_id)
                current = {"episode_id": episode_id, "seed": seed, "effort": 0.0, "last": None, "last_kept": None,
                           "rows": {name: [] for name in ("step", *TRACE_COLUMNS, "cumulative_translation_effort_ns")}}
                dt_s = dt_s if dt_s is not None else _number(row[column["dt_s"]])
            elif seed != current["seed"]:
                raise ValueError("Recorded telemetry changes seed inside an episode")
            effort = _number(row[column["translation_effort_ns"]])
            current["effort"] += effort if effort is not None else 0.0     # the summary's rule: finite steps only
            values = {"step": step, **{name: _number(row[column[name]]) for name in TRACE_COLUMNS},
                      "cumulative_translation_effort_ns": float(f"{current['effort']:.7g}")}
            current["last"] = values
            if (step - 1) % stride == 0:
                for name, value in values.items():
                    current["rows"][name].append(value)
                current["last_kept"] = step
        if current is not None:
            episodes.append(_close_episode(current))
    return {"missing": (), "dt_s": dt_s, "episodes": tuple(episodes)}


def _close_episode(current):
    """Keep the episode's last row even off the stride, then freeze the arrays shared through the cache."""
    rows = current["rows"]
    if current["last"] is not None and current["last_kept"] != current["last"]["step"]:
        for name, value in current["last"].items():
            rows[name].append(value)
    return {"seed": current["seed"], "episode_id": current["episode_id"],
            **{name: tuple(values) for name, values in rows.items()}}


def _attach_jsonl_samples(path, offsets, episodes, stride):
    """Add jsonl-only viewpoint curves and event marks on the CSV grid; return what is missing, else None."""
    if not path.is_file():
        return "jsonl telemetry is missing"
    missing = next((episode_id for _, episode_id in episodes if type(offsets.get(str(episode_id))) is not int), None)
    if missing is not None:
        return f"jsonl telemetry has no offset for episode {missing}"
    bounds = sorted(value for value in offsets.values() if type(value) is int)
    stat = path.stat()
    for episode, episode_id in episodes:
        offset = offsets[str(episode_id)]
        end = next((value for value in bounds if value > offset), None)    # the next episode starts there
        sampled = _jsonl_samples(str(path), stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns,
                                 stride, offset, end, episode_id)
        episode["events"] = [{"step": step, "name": name} for step, name in sampled["events"]]
        if episode["scenario"].rsplit("_", 1)[0] == "viewpoint":
            empty = (None,) * len(VIEWPOINT_TRACE_FIELDS)
            for column, name in enumerate(VIEWPOINT_TRACE_FIELDS):
                episode[name] = [sampled["rows"].get(step, empty)[column] for step in episode["step"]]
    return None


@lru_cache(maxsize=16 * TRACE_CACHE_FILES)
def _jsonl_samples(path, _size, _modified_ns, _changed_ns, stride, offset, end, episode_id):
    """Read one episode's jsonl rows once per file state: the CSV grid and last row, plus every event row.

    Only those lines are decoded; the step is found by text search because a 12000-step episode is tens of MB.
    """
    rows, events, last = {}, [], None
    with open(path, "rb") as handle:
        handle.seek(offset)
        position = offset
        for line in handle:
            if end is not None and position >= end:
                break
            position += len(line)
            text = line.decode("utf-8")
            found = STEP_PATTERN.search(text)
            if found is None:
                continue
            step = int(found.group(1))
            if (step - 1) % stride == 0 or EVENT_MARK in text:
                _jsonl_row(text, episode_id, step, rows, events, sampled=(step - 1) % stride == 0)
            last = (text, step)
    if last is not None and last[1] not in rows:
        _jsonl_row(last[0], episode_id, last[1], rows, [], sampled=True)     # events were kept above
    return {"rows": rows, "events": tuple(events)}


def _jsonl_row(text, episode_id, step, rows, events, *, sampled):
    """Decode one kept jsonl row into the viewpoint samples and the event marks of its episode."""
    row = json.loads(text)
    if row.get("episode_id") != episode_id or row.get("step") != step:
        raise ValueError("Recorded jsonl telemetry differs from the CSV episodes")
    if sampled:
        rows[step] = tuple(_json_number(row.get(name)) for name in VIEWPOINT_TRACE_FIELDS)
    events.extend((step, name) for name in TRACE_EVENT_FIELDS if row.get(name) is True)


def _json_number(value):
    """Keep finite numbers at the CSV reader's precision; null (no active goal) and NaN become None."""
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"Recorded telemetry value is not numeric: {value!r}")
    return float(f"{value:.7g}") if math.isfinite(value) else None


def _number(text):
    """Parse one recorded value; empty and non-finite values become None, other text is an error."""
    try:
        value = float(text)
    except ValueError:
        if text.strip() == "":
            return None
        raise ValueError(f"Recorded telemetry value is not numeric: {text!r}") from None
    return float(f"{value:.7g}") if math.isfinite(value) else None


def _paired_differences(teacher, bc):
    """BC minus teacher at the steps both flights recorded; the page only draws these values."""
    teacher_rows = {step: index for index, step in enumerate(teacher["step"])}
    common = [(teacher_rows[step], index) for index, step in enumerate(bc["step"]) if step in teacher_rows]
    result = {"seed": bc["seed"], "step": [bc["step"][index] for _, index in common]}
    for name in DIFFERENCE_COLUMNS:
        result[name] = [None if teacher[name][i] is None or bc[name][j] is None
                        else float(f"{bc[name][j] - teacher[name][i]:.7g}") for i, j in common]
    return result


def flight_batch_progress(directory):
    """Read case-level native receipts without loading telemetry or treating a partial flight as complete."""
    directory = Path(directory).resolve()
    plan = read_json(directory / 'experiment.json', {}).get('scenarios', [])
    rows = []
    checkpoint_cases = _checkpoint_case_paths(directory)
    parallel = (directory / 'workers').is_dir()
    shared_status = read_json(directory / 'metrics/status.json', {}) if not parallel else {}
    shared_config = read_json(directory / 'run_config.json', {}) if not parallel else {}
    for index, case in enumerate(plan):
        checkpointed = checkpoint_cases.get(index) if checkpoint_cases is not None else None
        child = (checkpointed['metrics'].parent if checkpointed else
                 directory / 'workers' / f'case_{index:05d}' if parallel else directory)
        if not child.resolve().is_relative_to(directory):
            raise ValueError('Flight progress path escapes its batch')
        isolated = parallel or checkpoint_cases is not None
        status = read_json(child / 'metrics/status.json', {}) if isolated else shared_status
        config = read_json(child / 'run_config.json', {}) if isolated else shared_config
        episode = 1 if isolated else index + 1
        summary = next((s for s in status.get('summaries', []) if s.get('episode_id') == episode), {})
        latest = status.get('latest') or {}
        completed = summary.get('episode_status') == 'completed' and not summary.get('partial', False)
        current = latest.get('episode_id') == episode and not completed
        budget = status.get('flight_budgets', {}).get(str(episode))
        state = 'completed' if completed else status.get('state', 'starting') if current else 'waiting'
        if not status and (isolated or index == 0) and (child / 'command.json').is_file():
            state = 'starting'
        rows.append({'index': index, 'scenario': case['name'].rsplit('_', 1)[0], 'state': state,
                     'step': latest.get('step') if current else summary.get('steps'),
                     'steps': case.get('base_steps', case.get('episode_steps')) or config.get('episode_length_steps'),
                     'budget': budget,
                     'phase': latest.get('phase') if current else None})
    return {'total': len(rows), 'completed': sum(row['state'] == 'completed' for row in rows), 'cases': rows}


def _checkpoint_case_paths(directory):
    """Resolve only an owned case's committed or latest attempt; retain legacy layout readers separately."""
    directory = Path(directory).resolve()
    for root in (directory, directory / 'workers'):
        if not root.resolve().is_relative_to(directory):
            raise ValueError('Checkpoint progress root escapes its batch')
        plan = read_json(root / 'checkpoints/cases/plan.json')
        if plan is None:
            continue
        paths = {}
        for index, case in enumerate(plan['identity']['cases']):
            identifier = 'case_' + case_identifier(index, case)
            owner = (root / identifier).resolve()
            if not owner.is_relative_to(directory):
                raise ValueError('Checkpoint case path escapes its batch')
            receipt = read_json(root / 'checkpoints/cases' / (identifier + '.json'))
            if receipt is not None and receipt.get('fingerprint') != plan['fingerprint']:
                raise ValueError('Flight receipt differs from its case plan')
            result = receipt['result'] if receipt is not None else None
            if result is not None:
                if result.get('directory'):
                    attempt = Path(result['directory'])
                    metrics, dataset = attempt / 'metrics', attempt / 'dataset'
                else:
                    metrics, dataset = Path(result['metrics']), result.get('dataset')
            else:
                attempts = sorted((root / identifier).glob('attempt_*'))
                if not attempts:
                    attempts = [owner / 'pending']
                attempt = attempts[-1]
                metrics = attempt / ('flight/metrics' if (attempt / 'flight').is_dir() else 'metrics')
                dataset = attempt / 'dataset'
            resolved = {'metrics': Path(metrics).resolve(),
                        'dataset': Path(dataset).resolve() if dataset else None}
            if any(path is not None and not path.is_relative_to(owner)
                   for path in resolved.values()):
                raise ValueError('Checkpoint progress path escapes its owned case')
            paths[index] = resolved
        return paths
    return None


def learning_flight_activity(folder, item, study_output):
    """Locate the current known workflow batch and expose serial/parallel progress using existing receipts."""
    stage = item['stage']
    directory, label = None, None
    if stage == 'optimize':
        trials = (item.get('optimize_progress') or {}).get('trials', [])
        active = next((trial for trial in trials if not trial.get('result')), None)
        if active and active.get('attempts'):
            directory = Path(active['attempts'][-1]['directory']).resolve()
            if not directory.is_relative_to(study_output.resolve()):
                raise ValueError('Search progress path escapes its study')
            label = f"Parameter set {active['index'] + 1}"
        else:
            paths = [p for p in study_output.glob('validation_*_*') if p.is_dir()]
            if paths:
                directory = max(paths, key=lambda path: path.stat().st_mtime)
                label = 'Teacher validation' if 'candidate' in directory.name else 'Baseline validation'
    elif stage == 'collect':
        collection = item.get('collection_progress') or {}
        name = 'calibration' if collection.get('state') == 'calibrating' else collection.get('active_batch')
        if name:
            directory = (folder / 'collect' / name).resolve()
            if directory.parent != (folder / 'collect').resolve():
                raise ValueError('Collection progress path escapes its stage')
            label = 'Measuring maneuver duration' if name == 'calibration' else 'Collecting demonstrations'
    elif stage == 'dagger':
        progress = item.get('dagger_progress') or {}
        round_number = progress.get('round')
        if type(round_number) is int and round_number > 0 and progress.get('phase') == 'collecting':
            directory = folder / 'dagger' / f'round_{round_number:02d}' / 'flights'
            label = f'DAgger round {round_number} · collecting teacher labels'
    elif stage == 'validate':
        root = folder / 'validate'
        if (root / 'final').is_dir():
            directory, label = root / 'final', 'Final assessment'
        else:
            candidates = [p for p in root.glob('candidate_*') if (p / 'flight').is_dir()]
            if candidates:
                candidate = max(candidates, key=lambda path: (path / 'flight').stat().st_mtime)
                directory, label = candidate / 'flight', f"Candidate {int(candidate.name.split('_')[-1]) + 1} selection"
            elif (root / 'teacher').is_dir():
                directory, label = root, 'Final assessment'
        if directory:
            comparison = read_json(directory / 'comparison.json', {})
            recorded = comparison.get('flight_directories') or read_json(
                directory / 'flight_progress.json', {}).get('flight_directories', {})
            names = tuple(recorded) if recorded else ('teacher', 'bc', 'original_bc') if (
                directory / 'original_bc').is_dir() else ('teacher', 'bc')
            if any(name not in ('teacher', 'bc', 'original_bc') for name in names):
                raise ValueError('Unknown validation policy progress')
            paths = {name: Path(recorded.get(name, directory / name)).resolve() for name in names}
            if any(not path.is_relative_to(root.resolve()) for path in paths.values()):
                raise ValueError('Validation progress path escapes its task')
            policies = {name: flight_batch_progress(path) for name, path in paths.items()}
            done = [{row['index'] for row in batch['cases'] if row['state'] == 'completed'}
                    for batch in policies.values()]
            rows = [{**row, 'policy': name} for name, batch in policies.items() for row in batch['cases']]
            return {'label': label, 'total': max(batch['total'] for batch in policies.values()),
                    'completed': len(set.intersection(*done)), 'cases': rows}
    return {'label': label, **flight_batch_progress(directory)} if directory else None
