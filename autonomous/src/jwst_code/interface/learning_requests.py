"""Prepare shared BC requests for Dashboard and CLI; preserve settings, inputs and time budgets."""
from __future__ import annotations

from copy import deepcopy
import math

from autonomous.behavior_cloning.automl_settings import initial_exploration_sets, training_space
from autonomous.behavior_cloning.p2_collect_demonstrations import COLLECTION_ROUNDS
from autonomous.behavior_cloning.workflow import ARTIFACT_FILES, STAGES, artifact_reference, verify_reference
from autonomous.behavior_cloning.p1_automl_search import teacher_control_space
from autonomous.behavior_cloning.p1_automl_search import validation_policies as teacher_validation_policies
from autonomous.behavior_cloning.flight_cases import (
    SCENARIO_FAMILIES, episode_count_plan, max_case_steps, validate_episode_count,
)
from autonomous.evaluation.artifact_io import read_json
from autonomous.environment.definitions import MAX_EPISODE_STEPS
from interface.group1.group1_adapter import GROUP1_SCENE_MODES
from interface.run_config import validate_config


SCENARIOS = SCENARIO_FAMILIES
EPISODE_COUNT_FIELDS = {"optimize": "validation_episodes", "collect": "episodes",
                        "dagger": "dagger_episodes", "validate": "validation_episodes"}
SETTINGS = {
    "scene": "jwst", "scenarios": list(SCENARIOS), "trials": 1, "episodes": 40, "epochs": 100,
    "steps": 12000, "seed": 20260904, "validation_episodes": 8,
    "search_batch_size": 1, "startup_trials": initial_exploration_sets(1),
    "parameter_space": {}, "training_space": {},
    "training_trials": 12, "shortlist": 3, "collection_rounds": 3, "gpu_slices": 4,
    "training_automl": True, "dagger_enabled": False, "dagger_rounds": 1, "dagger_episodes": 4,
    "dagger_epochs": 100,
    "patience": 15, "wall_time_override": False, "wall_minutes": 240, "continuous": True,
    "survey_mode": "directional", "solar_dynamics": False, "u2_handoff": False,
    "flight_backend": "gpu_batch", "batch_environments": 32,
    "training_data_device": "auto", "checkpoint_every": 1, "continue_from": "", "continue_from_sha256": "",
}
INTEGER_RANGES = {
    "trials": (1, 500), "episodes": (1, 100), "epochs": (1, 500), "steps": (100, MAX_EPISODE_STEPS),
    "seed": (0, 2000000000), "validation_episodes": (1, 100),
    "search_batch_size": (1, 8), "startup_trials": (1, 500),
    "patience": (1, 200), "training_trials": (1, 200),
    "shortlist": (1, 10), "collection_rounds": (1, 10), "gpu_slices": (1, 32),
    "dagger_rounds": (1, 10), "dagger_episodes": (1, 100), "dagger_epochs": (1, 500),
    "batch_environments": (1, 256), "checkpoint_every": (1, 100),
}


def validate_learning_settings(raw):
    """Bound user-editable workflow options before creating a job or invoking native code."""
    if not isinstance(raw, dict) or set(raw) - set(SETTINGS):
        raise ValueError("Unknown learning settings")
    value = {**deepcopy(SETTINGS), **deepcopy(raw)}
    if value["flight_backend"] not in ("process", "gpu_batch"):
        raise ValueError("flight_backend must be process or gpu_batch")
    if (type(value["search_batch_size"]) is int and value["search_batch_size"] > 1
            and value["flight_backend"] != "gpu_batch"):
        raise ValueError("Parameter batch size greater than one requires the GPU batch flight backend")
    if value["training_data_device"] not in ("auto", "cpu", "cuda"):
        raise ValueError("training_data_device must be auto, cpu or cuda")
    if not isinstance(value["continue_from"], str):
        raise ValueError("continue_from must be a training checkpoint path")
    digest = value["continue_from_sha256"]
    if not isinstance(digest, str) or (digest and (len(digest) != 64 or any(c not in '0123456789abcdef' for c in digest))):
        raise ValueError("continue_from_sha256 must be a SHA-256 digest")
    if digest and not value["continue_from"]:
        raise ValueError("Continuation hash requires a parent checkpoint")
    if value["continue_from"] and value["training_automl"]:
        raise ValueError("Checkpoint continuation requires a single training configuration")
    if value["flight_backend"] == "gpu_batch" and (value["solar_dynamics"] or value["u2_handoff"]):
        raise ValueError("GPU batch flights do not yet support Solar dynamics or U2 export")
    for key in ("training_automl", "dagger_enabled", "u2_handoff"):
        if type(value[key]) is not bool:
            raise ValueError(f"{key} must be a boolean")
    if type(value["continuous"]) is not bool:
        raise ValueError("continuous must be a boolean")
    if value["survey_mode"] not in ("directional", "regions"):
        raise ValueError("survey_mode must be directional or regions")
    if type(value["solar_dynamics"]) is not bool or value["solar_dynamics"] and value["scene"] != "solar":
        raise ValueError("solar_dynamics must be a boolean and is available only in Solar")
    if type(value["wall_time_override"]) is not bool:
        raise ValueError("wall_time_override must be a boolean")
    if not value["wall_time_override"]:
        value["wall_minutes"] = SETTINGS["wall_minutes"]
    elif type(value["wall_minutes"]) is not int or not 1 <= value["wall_minutes"] <= 43200:
        raise ValueError("wall_minutes must be an integer between 1 and 43200")
    # Historical settings may contain a manual count; new runs always derive it from the total budget.
    value["startup_trials"] = initial_exploration_sets(value["trials"])
    value.update(collection_rounds=COLLECTION_ROUNDS, patience=SETTINGS["patience"])
    for key, (low, high) in INTEGER_RANGES.items():
        if key in EPISODE_COUNT_FIELDS.values():
            # Bounds and divisibility depend on the scheduled stage's actual artifact lineage.
            continue
        if type(value[key]) is not int or not low <= value[key] <= high:
            raise ValueError(f"{key} must be an integer between {low} and {high}")
    if value["scene"] not in ("simple", *GROUP1_SCENE_MODES):
        raise ValueError("Invalid scene")
    scenarios = value["scenarios"]
    if (not isinstance(scenarios, list) or not scenarios or any(not isinstance(s, str) for s in scenarios)
            or len(scenarios) != len(set(scenarios))
            or any(name not in SCENARIOS for name in scenarios)):
        raise ValueError("Choose at least one supported scenario")
    if value["training_automl"] and value["shortlist"] > value["training_trials"]:
        raise ValueError("Shortlist cannot exceed the training trial budget")
    teacher_control_space(learning_base_config(value["scene"]), value["parameter_space"])
    training_space(value["training_space"])
    return value


def learning_base_config(scene):
    """Resolve the same scene defaults used by the worker without loading Torch, Optuna or Isaac."""
    return validate_config({"scene": "simple" if scene == "simple" else "group1", "controller": "scripted",
                            "group1_scene_mode": "solar" if scene == "simple" else scene,
                            "stream": False, "capture": {"enabled": False}})


def plan_learning_episodes(settings, stages, refs, *, study_settings=None):
    """Resolve scheduled allocations from the artifact entering the pipeline, then its generated successors."""
    requested = [stage for stage in stages if stage in EPISODE_COUNT_FIELDS]
    if not requested:
        return {}
    if "optimize" in stages:
        searched = list(settings["scenarios"])
        validated = searched
        if study_settings is not None:
            searched = _scenario_names(study_settings["scenarios"])
            validated = _scenario_names(study_settings["validation_scenarios"])
    else:
        _, teacher = _learning_lineage(stages, refs)
        if teacher is None:
            raise ValueError("Episode allocation requires the selected artifact's saved teacher lineage")
        saved = read_json(verify_reference(teacher) / "settings.json")
        if not isinstance(saved, dict) or not saved.get("scenarios"):
            raise ValueError("The saved teacher has no recorded scenario families")
        searched = _scenario_names(saved["scenarios"])
        validated = _scenario_names(saved.get("validation_scenarios", saved["scenarios"]))
    plans = {}
    for stage in requested:
        families = ([name for name in searched if name in validated] if stage == "collect"
                    else validated if stage == "optimize" else searched)
        plans[stage] = episode_count_plan(families, "validate" if stage == "optimize" else stage)
    return plans


def _scenario_names(cases):
    """Read unique known families from recorded scenario names, retaining the shared display order."""
    names = {case["name"].rsplit("_", 1)[0] for case in cases}
    if not names or names - set(SCENARIOS):
        raise ValueError("Saved scenario families are missing or unsupported")
    return [name for name in SCENARIOS if name in names]


def _learning_lineage(stages, refs):
    """Select the entering artifact; irrelevant pickers cannot override a future generated teacher/model."""
    if "optimize" in stages:
        return {}, None
    first = stages[0]
    kind = "dataset" if first == "train" else "model" if first in ("dagger", "validate") else None
    context = read_json(verify_reference(refs[kind]) / "learning_context.json", {}) if kind in refs else {}
    teacher = context.get("teacher") or refs.get("teacher")
    return context, teacher


def estimate_learning_time(settings, stages, refs, history=(), *, study_settings=None, purpose="training"):
    """Plan one allocation from bounded work, input metadata and completed same-resource stage timings.

    Initial rates are conservative planning assumptions, not measured GPU speed. Collection includes its
    hard episode cap and replacement rounds; validation includes both policies and the final
    batch. No model weights or dataset arrays are loaded in the CPU API.
    """
    context, teacher = _learning_lineage(stages, refs)
    config = learning_base_config(settings["scene"])
    if teacher:
        teacher_path = verify_reference(teacher)
        config = read_json(teacher_path / "teacher_run_config.json", config)
    elif stages[0] in ("dagger", "validate") and "model" in refs:
        config = read_json(verify_reference(refs["model"]) / "bc_run_config.json", config)
    if study_settings is not None:
        config = study_settings["base_config"]
    base_steps = (config["episode_length_steps"] if teacher or stages[0] in ("dagger", "validate")
                  or study_settings is not None else settings["steps"])
    scene = config.get("group1_scene_mode") if config.get("scene") == "group1" else config.get("scene")
    max_collection_steps = max_case_steps(base_steps)
    scheduled_counts = {EPISODE_COUNT_FIELDS[name] for name in stages if name in EPISODE_COUNT_FIELDS}
    count_settings = {field: settings[field] if field in scheduled_counts else SETTINGS[field]
                      for field in set(EPISODE_COUNT_FIELDS.values())}
    samples = count_settings["episodes"] * max_collection_steps
    dataset = (refs.get("dataset") if "train" in stages and "collect" not in stages
               else context.get("dataset") if "dagger" in stages and "train" not in stages else None)
    if dataset is not None:
        manifest = read_json(verify_reference(dataset) / "manifest.json", {})
        counts = [episode.get("samples") for episode in manifest.get("episodes", [])
                  if episode.get("qualified") and episode.get("completed") or (
                      manifest.get("admission_policy") == "dagger_aggregate"
                      and episode.get("sample_source") == "bc_rollout_teacher_labels"
                      and episode.get("training_eligible") is True)]
        if any(type(count) is not int or count < 1 for count in counts):
            raise ValueError("Invalid dataset sample counts for automatic time estimation")
        samples = sum(counts)
        if samples < 1:
            raise ValueError("Dataset has no complete training samples for automatic time estimation")
    trials = settings["training_trials"] if settings.get("training_automl", True) else 1
    candidates = settings["shortlist"] if settings.get("training_automl", True) else 0
    if "model" in refs and "train" not in stages:
        search = read_json(verify_reference(refs["model"]) / "automl_search.json")
        candidates = len(search.get("shortlist", [])) if search else 0
    dagger_validation = "dagger" in stages or bool(context.get("dagger", {}).get("original_model"))
    if "dagger" in stages:
        candidates = 0  # One selected model is corrected, never every AutoML candidate.
    validation_policies = 3 if dagger_validation else 2
    if purpose == "cpu_compatibility":
        candidates, validation_policies = 0, 2  # One frozen model and its teacher; no candidate selection.
    teacher_policies = teacher_validation_policies(settings["trials"])  # Baseline plus top search candidates.
    work = {
        "optimize": (settings["steps"] * (settings["trials"] * len(settings["scenarios"])
                                           + teacher_policies * count_settings["validation_episodes"]),
                     settings["trials"] + teacher_policies),
        "collect": (max_collection_steps * count_settings["episodes"] * COLLECTION_ROUNDS,
                    count_settings["episodes"] * COLLECTION_ROUNDS),
        "train": (samples * settings["epochs"] * trials, trials),
        "dagger": (base_steps * count_settings["dagger_episodes"] * settings["dagger_rounds"] * 3,
                   count_settings["dagger_episodes"] * settings["dagger_rounds"]),
        "validate": (base_steps * count_settings["validation_episodes"] * validation_policies * (candidates + 1),
                     validation_policies * (candidates + 1)),
    }
    if study_settings is not None:
        study = study_settings
        work["optimize"] = (config["episode_length_steps"] * (
            study["budget"] * len(study["scenarios"]) + teacher_validation_policies(study["budget"])
            * len(study["validation_scenarios"])), study["budget"] + teacher_validation_policies(study["budget"]))
    for stage in ('optimize', 'validate'):
        units, launches = work[stage]
        steps = (config['episode_length_steps'] if study_settings else settings['steps']) if stage == 'optimize' else base_steps
        work[stage] = (math.ceil(units * max_case_steps(steps) / steps), launches)
    defaults = {"optimize": .02, "collect": .02, "dagger": .02, "validate": .02, "train": .00002}
    estimates = {}
    for stage in stages:
        units, launches = work[stage]
        rates = []
        for previous in history:
            options = previous.get("settings", {})
            if (options.get("gpu_slices") != settings["gpu_slices"]
                    or previous.get("purpose", "training") != purpose
                    or options.get("flight_backend", "process") != settings["flight_backend"]
                    or (settings["flight_backend"] == "gpu_batch"
                        and options.get("batch_environments") != settings["batch_environments"])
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
        # DAgger runs real flights and then numerical retraining on the accumulating dataset.
        training_seconds = (settings["dagger_rounds"] * settings["dagger_epochs"]
                            * (samples + units) * defaults["train"]) if stage == "dagger" else 0
        estimates[stage] = {"work_units": units, "unit": "sample_epochs" if stage == "train" else "control_steps",
                           "launches": launches, "seconds_per_unit": rate,
                           "rate_source": "completed_stage_timings" if rates else "initial_planning_assumption",
                           "estimated_seconds": math.ceil(120 * launches + units * rate + training_seconds)}
    # Round up; a long workload is never silently truncated to the former eight-hour UI maximum.
    wall_minutes = max(30, math.ceil((sum(item["estimated_seconds"] for item in estimates.values())
                                     * 1.75 + 600) / 900) * 15)
    return {"schema": "jwst-learning-time-budget-v1",
            "wall_minutes": settings["wall_minutes"] if settings["wall_time_override"] else wall_minutes,
            "estimated_wall_minutes": wall_minutes, "source": "manual" if settings["wall_time_override"] else "automatic",
            "reserve_factor": 1.75, "startup_seconds_per_launch": 120, "stages": estimates,
            "scene": scene, "gpu_slices": settings["gpu_slices"], "purpose": purpose,
            "flight_backend": settings["flight_backend"], "batch_environments": settings["batch_environments"]}


def prepare_learning_request(body, *, history=()):
    """Resolve a browser or CLI request once, including artifact identity and automatic time budgeting."""
    if not isinstance(body, dict) or set(body) - {"stage", "run_all", "settings", "inputs", "purpose"}:
        raise ValueError("Invalid learning request")
    purpose = body.get("purpose", "training")
    if purpose not in ("training", "cpu_compatibility"):
        raise ValueError("Unknown learning task purpose")
    stage = body.get("stage")
    if stage not in STAGES or type(body.get("run_all", False)) is not bool:
        raise ValueError("Choose a learning stage")
    supplied = body.get("settings", {})
    if not isinstance(supplied, dict):
        raise ValueError("Learning settings must be an object")
    if purpose == "cpu_compatibility":
        if stage != "validate" or body.get("run_all", False):
            raise ValueError("CPU compatibility checks evaluate one frozen model only")
        if supplied.get("flight_backend", "process") != "process":
            raise ValueError("CPU compatibility checks require the process flight backend")
        if supplied.get("search_batch_size", 1) != 1 or supplied.get("continue_from"):
            raise ValueError("CPU compatibility checks do not search or initialize training")
        supplied = {**supplied, "flight_backend": "process", "search_batch_size": 1}
    elif supplied.get("flight_backend", "gpu_batch") != "gpu_batch":
        raise ValueError("New BC training uses GPU batch flights; use the separate CPU compatibility check for a model")
    settings = validate_learning_settings(supplied)
    inputs = body.get("inputs", {})
    if not isinstance(inputs, dict) or set(inputs) - set(ARTIFACT_FILES):
        raise ValueError("Invalid artifact selection")
    refs = {kind: artifact_reference(kind, path) for kind, path in inputs.items() if path}
    required = {"optimize": (), "collect": ("teacher",), "train": ("dataset",),
                "dagger": ("model",), "validate": ("model",)}
    if any(kind not in refs for kind in required[stage]):
        raise ValueError("Select the preceding result or import an existing artifact first")
    stages = list(STAGES[STAGES.index(stage):]) if body.get("run_all") else [stage]
    if not settings["dagger_enabled"] and stage != "dagger":
        stages = [name for name in stages if name != "dagger"]
    continuation = None
    if settings["continue_from"]:
        if stages[0] != "train":
            raise ValueError("Checkpoint continuation must start at Train using an existing dataset")
        from autonomous.behavior_cloning.p3_train import validate_continuation

        manifest = read_json(verify_reference(refs["dataset"]) / "manifest.json")
        parameters = {name: item["value"] for name, item in training_space(settings["training_space"]).items()}
        continuation = validate_continuation(settings["continue_from"],
            (parameters["hidden_width"],) * parameters["hidden_layers"], manifest["contract_hash"])
        settings["continue_from"] = continuation["path"]
        if settings["continue_from_sha256"] and settings["continue_from_sha256"] != continuation["sha256"]:
            raise ValueError("Continuation checkpoint changed since it was selected")
        settings["continue_from_sha256"] = continuation["sha256"]
    if settings["flight_backend"] == "gpu_batch" and any(name != "train" for name in stages):
        from interface.isaac.bc_search_runner import validate_batch_capabilities

        context, teacher = _learning_lineage(stages, refs)
        config = learning_base_config(settings["scene"])
        if stages[0] in ("dagger", "validate") and "model" in refs:
            config = read_json(verify_reference(refs["model"]) / "bc_run_config.json")
        elif teacher:
            config = read_json(verify_reference(teacher) / "teacher_run_config.json")
        config = {**config, "solar_dynamics": settings["solar_dynamics"] or config.get("solar_dynamics", False),
                  "u2_handoff": settings["u2_handoff"]}
        validate_batch_capabilities(config)
    plans = plan_learning_episodes(settings, stages, refs)
    for name, plan in plans.items():
        field = EPISODE_COUNT_FIELDS[name]
        if field not in supplied:
            settings[field] = plan["default"]
        count = validate_episode_count(settings[field], plan["families"], "validate" if name == "optimize" else name)
        plan.update(count=count, per_scene_count=count // plan["scenario_count"])
    return {"settings": settings, "inputs": refs, "stages": stages, "episode_plans": plans, "purpose": purpose,
            "continuation": continuation,
            "time_budget": estimate_learning_time(settings, stages, refs, history, purpose=purpose)}
