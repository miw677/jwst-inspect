"""Dashboard learning requests, artifact references and Slurm job records; no flight or model logic."""
from __future__ import annotations

from copy import deepcopy
import math
import hashlib
import os
import sys
from pathlib import Path
import re
import subprocess
import time

from autonomous.evaluation.recorder import atomic_json
from autonomous.behavior_cloning.flight_evaluation import AcceptanceLimits, candidate_rank
from autonomous.behavior_cloning.p4_validate_flight import maneuver_outcomes
from autonomous.behavior_cloning.workflow import (
    ARTIFACT_FILES, FINISHED, STAGES, artifact_reference, verify_reference,
)
from autonomous.behavior_cloning.flight_cases import selected_scenarios
from autonomous.behavior_cloning.p2_collect_demonstrations import (
    COLLECTION_FAMILIES, COLLECTION_HISTORY_STEPS, COLLECTION_ROUNDS,
)
from autonomous.environment.parameter_settings import CONTROL_PARAMETERS, control_space
from autonomous.behavior_cloning.automl_settings import TRAINING_PARAMETERS, initial_exploration_sets, training_space
from interface.task_storage import TaskStorage
from interface.dashboard.dashboard_config import validate_config
from gpu.slurm_jobs import TERMINAL, clean_job_environment, read_json, current_user


SCENARIOS = ("nominal", "hover", "abort_return", "combined")
SETTINGS = {
    "scene": "jwst", "scenarios": list(SCENARIOS), "trials": 1, "episodes": 40, "epochs": 100,
    "steps": 12000, "seed": 20260904, "validation_episodes": 8,
    "startup_trials": initial_exploration_sets(1), "history_steps": 4,
    "parameter_space": {}, "training_space": {},
    "training_trials": 12, "shortlist": 3, "collection_rounds": 3, "gpu_slices": 4,
    "patience": 15, "wall_time_override": False, "wall_minutes": 240, "continuous": True,
}
INTEGER_RANGES = {
    "trials": (1, 500), "episodes": (4, 100), "epochs": (1, 2000), "steps": (100, 864000),
    "seed": (0, 2000000000), "validation_episodes": (4, 100),
    "startup_trials": (1, 500), "history_steps": (1, 32),
    "patience": (1, 200), "training_trials": (1, 200),
    "shortlist": (1, 10), "collection_rounds": (1, 10), "gpu_slices": (1, 32),
}


def validate_learning_settings(raw):
    """Bound user-editable workflow options before creating a job or invoking native code."""
    if not isinstance(raw, dict) or set(raw) - set(SETTINGS):
        raise ValueError("Unknown learning settings")
    value = {**deepcopy(SETTINGS), **deepcopy(raw)}
    if type(value["continuous"]) is not bool:
        raise ValueError("continuous must be a boolean")
    if type(value["wall_time_override"]) is not bool:
        raise ValueError("wall_time_override must be a boolean")
    if not value["wall_time_override"]:
        value["wall_minutes"] = SETTINGS["wall_minutes"]
    elif type(value["wall_minutes"]) is not int or not 1 <= value["wall_minutes"] <= 43200:
        raise ValueError("wall_minutes must be an integer between 1 and 43200")
    # Historical settings may contain a manual count; new runs always derive it from the total budget.
    value["startup_trials"] = initial_exploration_sets(value["trials"])
    value.update(history_steps=COLLECTION_HISTORY_STEPS, collection_rounds=COLLECTION_ROUNDS,
                 patience=SETTINGS["patience"])
    for key, (low, high) in INTEGER_RANGES.items():
        if type(value[key]) is not int or not low <= value[key] <= high:
            raise ValueError(f"{key} must be an integer between {low} and {high}")
    if value["episodes"] % 4:
        raise ValueError("Demonstration episodes must be a multiple of four")
    if value["scene"] not in ("simple", "jwst", "solar"):
        raise ValueError("Invalid scene")
    scenarios = value["scenarios"]
    if (not isinstance(scenarios, list) or not scenarios or any(not isinstance(s, str) for s in scenarios)
            or len(scenarios) != len(set(scenarios))
            or any(name not in SCENARIOS for name in scenarios)):
        raise ValueError("Choose at least one supported scenario")
    if value["shortlist"] > value["training_trials"]:
        raise ValueError("Shortlist cannot exceed the training trial budget")
    control_space(learning_base_config(value["scene"]), value["parameter_space"])
    training_space(value["training_space"])
    return value


def learning_base_config(scene):
    """Resolve the same scene defaults used by the worker without loading Torch, Optuna or Isaac."""
    return validate_config({"scene": "simple" if scene == "simple" else "group1", "controller": "scripted",
                            "group1_scene_mode": "jwst" if scene == "jwst" else "solar",
                            "stream": False, "capture": {"enabled": False}})


def estimate_learning_time(settings, stages, refs, history=(), *, study_settings=None):
    """Plan one allocation from bounded work, input metadata and completed same-resource stage timings.

    Initial rates are conservative planning assumptions, not measured GPU speed. Collection includes its
    hard episode cap and replacement rounds; validation includes both policies and the final
    batch. No model weights or dataset arrays are loaded in the CPU API.
    """
    context = {}
    for kind in ("dataset", "model"):
        if kind in refs:
            context.update(read_json(verify_reference(refs[kind]) / "learning_context.json", {}))
    teacher = refs.get("teacher") or context.get("teacher")
    config = learning_base_config(settings["scene"])
    if teacher:
        config = read_json(verify_reference(teacher) / "teacher_run_config.json", config)
    elif "model" in refs:
        config = read_json(verify_reference(refs["model"]) / "bc_run_config.json", config)
    if study_settings is not None:
        config = study_settings["base_config"]
    base_steps = config["episode_length_steps"] if teacher or "model" in refs else settings["steps"]
    scene = config.get("group1_scene_mode") if config.get("scene") == "group1" else config.get("scene")
    max_collection_steps = min(base_steps * 3, 864000)
    samples = settings["episodes"] * max_collection_steps
    if "train" in stages and "dataset" in refs and "collect" not in stages:
        manifest = read_json(verify_reference(refs["dataset"]) / "manifest.json", {})
        counts = [episode.get("samples") for episode in manifest.get("episodes", [])
                  if episode.get("qualified") and episode.get("completed")]
        if any(type(count) is not int or count < 1 for count in counts):
            raise ValueError("Invalid dataset sample counts for automatic time estimation")
        samples = sum(counts)
        if samples < 1:
            raise ValueError("Dataset has no complete training samples for automatic time estimation")
    candidates = settings["shortlist"]
    if "model" in refs and "train" not in stages:
        search = read_json(verify_reference(refs["model"]) / "automl_search.json")
        candidates = len(search.get("shortlist", [])) if search else 0
    work = {
        "optimize": (settings["steps"] * (settings["trials"] * len(settings["scenarios"])
                                           + 2 * settings["validation_episodes"]), settings["trials"] + 2),
        "collect": (max_collection_steps * settings["episodes"] * COLLECTION_ROUNDS,
                    settings["episodes"] * COLLECTION_ROUNDS),
        "train": (samples * settings["epochs"] * settings["training_trials"], settings["training_trials"]),
        "validate": (base_steps * settings["validation_episodes"] * 2 * (candidates + 1),
                     2 * (candidates + 1)),
    }
    if study_settings is not None:
        study = study_settings
        work["optimize"] = (config["episode_length_steps"] * (
            study["budget"] * len(study["scenarios"]) + 2 * len(study["validation_scenarios"])), study["budget"] + 2)
    for stage in ('optimize', 'validate'):
        units, launches = work[stage]
        steps = (config['episode_length_steps'] if study_settings else settings['steps']) if stage == 'optimize' else base_steps
        work[stage] = (math.ceil(units * min(3, 864000 / steps)), launches)
    defaults = {"optimize": .02, "collect": .02, "validate": .02, "train": .00002}
    estimates = {}
    for stage in stages:
        units, launches = work[stage]
        rates = []
        for previous in history:
            options = previous.get("settings", {})
            if (options.get("gpu_slices") != settings["gpu_slices"]
                    or previous.get("time_budget", {}).get("scene") != scene):
                continue
            measurement = previous.get("stage_timings", {}).get(stage, {})
            plan = previous.get("time_budget", {}).get("stages", {}).get(stage, {})
            seconds, previous_units = measurement.get("elapsed_seconds"), plan.get("work_units")
            if (stage in previous.get("completed_stages", []) and isinstance(seconds, (int, float))
                    and math.isfinite(seconds) and seconds > 0 and isinstance(previous_units, (int, float))
                    and math.isfinite(previous_units) and previous_units > 0):
                rates.append(seconds / previous_units)
        rate = max(rates[:10]) if rates else defaults[stage]
        estimates[stage] = {"work_units": units, "unit": "sample_epochs" if stage == "train" else "control_steps",
                           "launches": launches, "seconds_per_unit": rate,
                           "rate_source": "completed_stage_timings" if rates else "initial_planning_assumption",
                           "estimated_seconds": math.ceil(120 * launches + units * rate)}
    # Round up; a long workload is never silently truncated to the former eight-hour UI maximum.
    wall_minutes = max(30, math.ceil((sum(item["estimated_seconds"] for item in estimates.values())
                                     * 1.75 + 600) / 900) * 15)
    return {"schema": "jwst-learning-time-budget-v1",
            "wall_minutes": settings["wall_minutes"] if settings["wall_time_override"] else wall_minutes,
            "estimated_wall_minutes": wall_minutes, "source": "manual" if settings["wall_time_override"] else "automatic",
            "reserve_factor": 1.75, "startup_seconds_per_launch": 120, "stages": estimates,
            "scene": scene, "gpu_slices": settings["gpu_slices"]}


def prepare_learning_request(body, *, history=()):
    """Resolve a browser or CLI request once, including artifact identity and automatic time budgeting."""
    if not isinstance(body, dict) or set(body) - {"stage", "run_all", "settings", "inputs"}:
        raise ValueError("Invalid learning request")
    stage = body.get("stage")
    if stage not in STAGES or type(body.get("run_all", False)) is not bool:
        raise ValueError("Choose a learning stage")
    settings = validate_learning_settings(body.get("settings", {}))
    inputs = body.get("inputs", {})
    if not isinstance(inputs, dict) or set(inputs) - set(ARTIFACT_FILES):
        raise ValueError("Invalid artifact selection")
    refs = {kind: artifact_reference(kind, path) for kind, path in inputs.items() if path}
    required = {"optimize": (), "collect": ("teacher",), "train": ("dataset",), "validate": ("model",)}
    if any(kind not in refs for kind in required[stage]):
        raise ValueError("Select the preceding result or import an existing artifact first")
    stages = list(STAGES[STAGES.index(stage):]) if body.get("run_all") else [stage]
    return {"settings": settings, "inputs": refs, "stages": stages,
            "time_budget": estimate_learning_time(settings, stages, refs, history)}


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


def training_summary(directory, *, selection=None, comparison=None):
    """Present recorded model choices and search ranges, distinguishing action-error and flight selection."""
    directory = Path(directory)
    search = read_json(directory / "automl_search.json", {})
    report = read_json(directory / "training_report.json", {})
    if not search and not report:
        return None
    space = search.get("settings", {}).get("space") or report.get("training_search_space", {})
    completed = [trial for trial in search.get("trials", []) if trial.get("state") == "completed"
                 and type(trial.get("validation_mse")) in (int, float)
                 and math.isfinite(trial["validation_mse"])]
    selected = min(completed, key=lambda trial: trial["validation_mse"], default=None)
    status = ("training_selected" if search.get("state") == "completed" else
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
    parameters = {key: report.get(key) for key in ("learning_rate", "batch_size", "history_steps", "weight_decay")}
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
            "best_epoch": (selected or {}).get("best_epoch") or report.get("best_epoch")}


def assessment_allocations(names):
    """Expose per-policy case counts from the same suite prefix used by actual worker flights."""
    maximum = INTEGER_RANGES["validation_episodes"][1]
    cases = selected_scenarios(0, names, maximum)
    families = list(dict.fromkeys(case["name"].rsplit("_", 1)[0] for case in cases))
    counts = dict.fromkeys(families, 0)
    allocations = {}
    for index, case in enumerate(cases, start=1):
        counts[case["name"].rsplit("_", 1)[0]] += 1
        if index >= INTEGER_RANGES["validation_episodes"][0]:
            allocations[str(index)] = dict(counts)
    return {"families": families, "allocations": allocations}


def model_assessment_plan(directory):
    """Read the model's verified teacher lineage; missing legacy lineage cannot supply a saved plan."""
    context = read_json(Path(directory) / "learning_context.json", {})
    reference = context.get("teacher")
    if reference is None:
        return None
    teacher = verify_reference(reference)
    scenarios = read_json(teacher / "settings.json")["scenarios"]
    names = sorted({case["name"].rsplit("_", 1)[0] for case in scenarios})
    return {**assessment_allocations(names), "teacher_path": str(teacher)}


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


def learning_history_roots():
    """List this account's default and explicitly registered roots without creating directories."""
    scratch = Path("/data/scratch") / current_user()
    roots = [scratch / "jwst_dashboard", scratch / "cli"] if sys.platform == "linux" else []
    roots.extend(Path(value) for value in os.environ.get("JWST_LEARNING_HISTORY_ROOTS", "").split(os.pathsep) if value)
    return roots


class LearningTasks:
    """Persist independent stages or a sequential pipeline, using the flight backend's Slurm transport."""

    def __init__(self, flights, *, history_roots=None):
        """Share the API's ownership lock, root and scheduler rather than creating a second service."""
        self.flights = flights
        self.backend = flights.backend
        self.root = flights.storage.learning_root
        flights.learning = self
        if history_roots is None:
            history_roots = learning_history_roots()
        self.storages = {self._root_key(flights.storage): flights.storage}
        for root in history_roots:
            storage = TaskStorage(root)
            self.storages.setdefault(self._root_key(storage), storage)

    @staticmethod
    def _root_key(storage):
        """Namespace result IDs by registered root, including rare cross-root ID collisions."""
        return hashlib.sha256(str(storage.root).encode()).hexdigest()[:16]

    def _history_records(self):
        """Read managed records only from registered roots and this account's owned request files."""
        for key, storage in self.storages.items():
            for path in storage.records("learning"):
                if hasattr(os, "getuid") and path.stat().st_uid != os.getuid():
                    continue
                yield key, storage, path

    def overview(self):
        """Return actual job history and registered results; no synthetic progress or metrics."""
        tasks, errors = [], []
        try:
            for key, storage, path in self._history_records():
                try:
                    tasks.append(self.get(f"{key}:{path.parent.name}"))
                except (OSError, ValueError, KeyError, TypeError) as exc:
                    errors.append(f"{path.parent}: {exc}")
        except (OSError, ValueError) as exc:
            errors.append(str(exc))
        tasks.sort(key=lambda task: task["created_at"], reverse=True)
        artifacts = []
        for task in tasks:
            for ref in task.get("artifacts", {}).values():
                if ref not in artifacts:
                    artifacts.append(ref)
        for storage in self.storages.values():
            for registry in storage.artifact_registries():
                if registry.exists() and hasattr(os, "getuid") and registry.stat().st_uid != os.getuid():
                    continue
                try:
                    for ref in read_json(registry, []):
                        if ref not in artifacts:
                            artifacts.append(ref)
                except (OSError, ValueError, TypeError) as exc:
                    errors.append(f"{registry}: {exc}")
        teachers, models, plans = {}, {}, {}
        for ref in artifacts:
            if ref["kind"] == "teacher":
                try:
                    teachers[ref["path"]] = optimization_summary(verify_reference(ref), teacher=True)
                    teachers[ref["path"]]["assessment_plan"] = assessment_allocations(
                        teachers[ref["path"]]["scenarios"])
                except (OSError, ValueError, KeyError, TypeError) as exc:
                    teachers[ref["path"]] = {"error": str(exc)}
            elif ref["kind"] == "model":
                try:
                    directory = verify_reference(ref)
                    models[ref["path"]] = training_summary(directory)
                except (OSError, ValueError, KeyError, TypeError) as exc:
                    models[ref["path"]] = {"error": str(exc)}
                    plans[ref["path"]] = {"error": str(exc)}
                    continue
                try:
                    plans[ref["path"]] = model_assessment_plan(directory)
                except (OSError, ValueError, KeyError, TypeError) as exc:
                    plans[ref["path"]] = {"error": str(exc)}
        return {"settings": deepcopy(SETTINGS), "can_launch": self.backend.capabilities()["slurm"],
                "gpu_limits": self.backend.limits(),
                "tasks": tasks, "history_errors": errors, "artifacts": artifacts, "teacher_summaries": teachers, "model_summaries": models,
                "assessment_plans": plans, "assessment_preview": assessment_allocations(SCENARIOS),
                "search_catalog": {"control": {scene: control_space(learning_base_config(scene))
                                                for scene in ("simple", "jwst", "solar")},
                                   "training": training_space()}}

    def has_active_job(self):
        """Check durable learning job state before either learning or live flight claims resources."""
        overview = self.overview()
        if overview["history_errors"]:
            raise ValueError("Cannot verify existing learning jobs: " + "; ".join(overview["history_errors"]))
        return any(task["state"] not in FINISHED for task in overview["tasks"])

    def register(self, kind, path):
        """Register an existing teacher/dataset/model without copying data or loading a model in the API."""
        ref = artifact_reference(kind, path)
        with self.flights.lock:
            refs = read_json(self.root / "artifacts.json", [])
            refs = [item for item in refs if (item["kind"], item["path"]) != (kind, ref["path"])]
            atomic_json(self.root / "artifacts.json", [ref, *refs][:100])
        return ref

    def start(self, body, *, prepared=None):
        """Freeze inputs and submit one managed task; prepare each GPU workload before execution."""
        prepared = prepared or prepare_learning_request(body, history=self.overview()["tasks"])
        settings, refs, stages = (prepared[key] for key in ("settings", "inputs", "stages"))
        stage = stages[0]
        if not self.backend.capabilities()["slurm"]:
            raise ValueError("Local preview: GPU jobs can only start on the workstation through Slurm")
        with self.flights.lock, self.backend.submission_guard():
            if self.has_active_job():
                raise ValueError("Finish or cancel the current learning job first")
            if any(c["state"] not in FINISHED | {"stopped"} for run in self.flights.list() for c in run["children"]):
                raise ValueError("Stop the active flight before starting learning")
            time_budget = prepared["time_budget"]
            self.backend.validate_allocation(settings["gpu_slices"], time_budget["wall_minutes"])
            maximum = None if self.backend.allocation else self.backend.partition_time_limit("batch")
            automatic_preparation = self.backend.needs_plan() and not self.backend.allocation
            time_budget.update(partition_max_minutes=maximum, partition_limit_checked=maximum is not None)
            if maximum and time_budget["wall_minutes"] > maximum and not automatic_preparation:
                raise ValueError(f"Job requests {time_budget['wall_minutes']} minutes, but batch allows "
                                 f"{maximum}. Run stages separately or reduce the trial/episode/epoch count.")
            label = stages[0] if len(stages) == 1 else "pipeline"
            task_id, folder = self.flights.storage.create("learning", f"bc_{label}")
            request = {"id": task_id, "created_at": time.time(), "settings": settings, "inputs": refs,
                       "stages": stages, "state": "submitting", "job_id": None, "time_budget": time_budget}
            for key in ("study_settings", "study_output"):
                if key in prepared:
                    request[key] = prepared[key]
            atomic_json(folder / "request.json", request)
            env = clean_job_environment()
            env.update(INSPECTION_ROOT=str(self.backend.project), BC_WORKFLOW_REQUEST=str(folder / "request.json"),
                       RUN_CONFIG="", POLICY_CHECKPOINT="", PPO_CHECKPOINT="", SCENE_SOURCE="simple",
                       SCENE_USD=str(self.backend.project / "autonomous/scenes/simple_scene.usd"),
                       CONTROLLER="scripted", OBSERVATION_SOURCE="truth", TARGET_USD="", OUT_DIR=str(folder))
            command = self.backend.job_command("jwst-bc-" + stage, partition="batch",
                slices=settings["gpu_slices"], minutes=1 if automatic_preparation else time_budget["wall_minutes"],
                log_path=folder / "worker.log", script=self.backend.project / "sbatch/run_batch.sbatch")
            try:
                result = self.backend.submit_gpu(
                    command, env=env, record=request, log_path=folder / "worker.log",
                    slices=settings["gpu_slices"], minutes=time_budget["wall_minutes"],
                    persist=lambda: atomic_json(folder / "request.json", request),
                    preparation={"kind": "learning", "request_path": str(folder / "request.json")})
                job_id = result.stdout.strip().split(";")[0]
                if not re.fullmatch(r"\d+", job_id):
                    raise RuntimeError("Slurm submission returned no unambiguous job ID")
                state = (read_json(folder / "progress.json", {}).get("state", "interrupted")
                         if getattr(result, "inline", False) else "queued")
                request.update(state=state, job_id=job_id)
            except subprocess.CalledProcessError as exc:
                request.update(state="failed", error=(exc.stderr or str(exc)).strip())
                atomic_json(folder / "request.json", request)
                exc.run_id = task_id
                raise
            except BaseException as exc:
                state = "interrupted" if request.get("owns_allocation") is False else "submission_unknown"
                request.update(state=state, error=str(exc))
                atomic_json(folder / "request.json", request)
                exc.run_id = task_id
                raise
            atomic_json(folder / "request.json", request)
            return self.get(task_id)

    def get(self, task_id):
        """Read worker receipts and reconcile vanished/failed jobs without inventing stage completion."""
        folder = self._folder(task_id)
        request = read_json(folder / "request.json")
        if request is None:
            raise FileNotFoundError("Learning job not found")
        progress = read_json(folder / "progress.json", {})
        item = {**request, **progress}
        item["directory"] = str(folder)
        storage = self.storages[task_id.split(":", 1)[0]] if ":" in task_id else self.flights.storage
        item["history_id"] = f"{self._root_key(storage)}:{request['id']}"
        item["source"] = "CLI" if folder.parent == storage.root / "headless/bc" else "Dashboard"
        gpu = read_json(folder / "gpu/status.json", {})
        if request.get('gpu_request') and gpu:
            item['gpu_preparation'] = gpu
            item['stage'] = gpu.get('stage') or item.get('stage') or request['stages'][0]
            if gpu.get('state') in {'failed', 'cancelled', 'submission_unknown'}:
                item.update(state=gpu['state'], error=gpu.get('error'))
            elif gpu.get('state') != 'completed':
                # A coordinator's queued receipt can outlive the child worker's startup.
                worker_started = progress.get('stage') == item['stage'] and progress.get('state') == 'running'
                item.update(state='running' if gpu['state'] == 'queued' and worker_started else gpu['state'])
            receipt = read_json(folder / 'gpu' / item['stage'] / 'worker_receipt.json', {})
            if item['state'] == 'failed' and receipt.get('error'):
                item['error'] = receipt['error']
        item.setdefault('stage', request['stages'][0])
        if (item["state"] not in FINISHED | {'submission_unknown'} and request.get("job_id")
                and self.backend.capabilities()["slurm"]):
            scheduler = self.backend.query_job(request["job_id"])
            item["scheduler_state"] = scheduler
            if scheduler in TERMINAL:
                item.update(state="cancelled" if scheduler.startswith("CANCELLED") else "interrupted",
                            error="GPU worker ended before a final receipt. Completed artifacts are retained.")
            elif gpu.get('active_job_id'):
                child_state = self.backend.query_job(gpu['active_job_id'])
                item['worker_scheduler_state'] = child_state
                if child_state == 'PENDING':
                    item['state'] = 'queued'
                elif child_state == 'RUNNING' and item['state'] == 'queued':
                    item['state'] = 'starting'
        cancellation = read_json(folder / 'cancellation.json', {})
        if cancellation and item['state'] not in FINISHED:
            item['state'] = 'cancelling'
        stamps = [path.stat().st_mtime for path in (folder / 'progress.json', folder / 'gpu/status.json')
                  if path.is_file()]
        finished_at = max(stamps, default=request['created_at'])
        item['elapsed_seconds'] = max(0, (finished_at if item['state'] in FINISHED else time.time())
                                      - request['created_at'])
        for stage, relative in (("optimize", "optimize/search.json"), ("collect", "collect/dataset/manifest.json"),
                                ("train", "train/training_progress.json"), ("validate", "validate/comparison.json")):
            item[stage + "_progress"] = read_json(folder / relative)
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
            if not live and (batch / 'workers').is_dir():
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
        study_output = Path(request.get("study_output", folder / "optimize"))
        item["optimization_summary"] = optimization_summary(study_output)
        item["optimize_progress"] = read_json(study_output / "search.json")
        model = item.get("inputs", {}).get("model") or item.get("artifacts", {}).get("model")
        model_directory = folder / "train" if item["automl_progress"] else Path(model["path"]) if model else None
        item["training_summary"] = (training_summary(model_directory, selection=item["selection_progress"],
                                                    comparison=item["validate_progress"])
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

    def cancel(self, task_id):
        """Cancel this owned allocation; already completed artifacts remain reusable."""
        with self.flights.lock:
            item = self.get(task_id)
            if item['state'] == 'cancelling':
                return item
            if item["state"] not in FINISHED:
                if item.get("owns_allocation") is False:
                    raise ValueError("This workflow uses an existing allocation; interrupt its foreground CLI, not Slurm")
                if not item.get("job_id"):
                    raise ValueError("Submission outcome is unknown; inspect Slurm before retrying")
                if not self.backend.request_preparation_stop(item):
                    self.backend.cancel_job(item['job_id'])
                atomic_json(self._folder(task_id) / 'cancellation.json', {'requested_at': time.time()})
            return self.get(task_id)

    def log_tail(self, task_id):
        """Include the current stage's actual error, with a bounded coordinator/worker log tail."""
        folder = self._folder(task_id)
        item = self.get(task_id)
        paths = [folder / 'worker.log', folder / 'gpu' / item['stage'] / 'worker.log']
        chunks = []
        for path in paths:
            if path.is_file() and path.resolve().is_relative_to(folder.resolve()):
                with path.open('rb') as handle:
                    handle.seek(max(0, path.stat().st_size - 30000))
                    chunks.append(str(path.relative_to(folder)) + '\n' + handle.read(30000).decode('utf-8', errors='replace'))
        return {'text': '\n\n'.join(chunks) or 'The GPU worker has not written a log yet.'}

    def playback(self, path):
        """Start the chosen BC model in the existing live flight lifecycle, separate from paired assessment."""
        ref = artifact_reference("model", path)
        config = read_json(Path(ref["path"]) / "bc_run_config.json")
        config.update(checkpoint=str(Path(ref["path"]) / "policy.pt"), stream=True, episodes=1)
        config["capture"]["enabled"] = False
        if self.has_active_job():
            raise ValueError("Finish the learning job before opening a live flight")
        return self.flights.start(config)

    def _folder(self, task_id):
        """Resolve only current or explicitly registered history roots, never caller-supplied paths."""
        if ":" in task_id:
            key, task_id = task_id.split(":", 1)
            if key not in self.storages:
                raise ValueError("Unknown learning history root")
            storage = self.storages[key]
        else:
            storage = self.flights.storage
        folder = storage.directory(task_id, "learning")
        request = folder / "request.json"
        if request.exists() and hasattr(os, "getuid") and request.stat().st_uid != os.getuid():
            raise PermissionError("Learning history belongs to another account")
        return folder


def flight_batch_progress(directory):
    """Read case-level native receipts without loading telemetry or treating a partial flight as complete."""
    directory = Path(directory).resolve()
    plan = read_json(directory / 'experiment.json', {}).get('scenarios', [])
    rows = []
    parallel = (directory / 'workers').is_dir()
    shared_status = read_json(directory / 'metrics/status.json', {}) if not parallel else {}
    shared_config = read_json(directory / 'run_config.json', {}) if not parallel else {}
    for index, case in enumerate(plan):
        child = directory / 'workers' / f'case_{index:05d}' if parallel else directory
        if not child.resolve().is_relative_to(directory):
            raise ValueError('Flight progress path escapes its batch')
        status = read_json(child / 'metrics/status.json', {}) if parallel else shared_status
        config = read_json(child / 'run_config.json', {}) if parallel else shared_config
        episode = 1 if parallel else index + 1
        summary = next((s for s in status.get('summaries', []) if s.get('episode_id') == episode), {})
        latest = status.get('latest') or {}
        completed = summary.get('episode_status') == 'completed' and not summary.get('partial', False)
        current = latest.get('episode_id') == episode and not completed
        budget = status.get('flight_budgets', {}).get(str(episode))
        state = 'completed' if completed else status.get('state', 'starting') if current else 'waiting'
        if not status and (parallel or index == 0) and (child / 'command.json').is_file():
            state = 'starting'
        rows.append({'index': index, 'scenario': case['name'].rsplit('_', 1)[0], 'state': state,
                     'step': latest.get('step') if current else summary.get('steps'),
                     'steps': case.get('base_steps', case.get('episode_steps')) or config.get('episode_length_steps'),
                     'budget': budget,
                     'phase': latest.get('phase') if current else None})
    return {'total': len(rows), 'completed': sum(row['state'] == 'completed' for row in rows), 'cases': rows}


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
            policies = {name: flight_batch_progress(directory / name) for name in ('teacher', 'bc')}
            done = [{row['index'] for row in batch['cases'] if row['state'] == 'completed'}
                    for batch in policies.values()]
            rows = [{**row, 'policy': name} for name, batch in policies.items() for row in batch['cases']]
            return {'label': label, 'total': max(batch['total'] for batch in policies.values()),
                    'completed': len(done[0] & done[1]), 'cases': rows}
    return {'label': label, **flight_batch_progress(directory)} if directory else None
