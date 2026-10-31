"""Prepare shared BC requests for Dashboard and CLI; preserve settings, inputs and time budgets."""
from __future__ import annotations

from copy import deepcopy
import math
from pathlib import Path
import statistics

from autonomous.behavior_cloning.automl_settings import initial_exploration_sets, training_space
from autonomous.behavior_cloning.p2_collect_demonstrations import COLLECTION_ROUNDS
from autonomous.behavior_cloning.workflow import (
    ARTIFACT_FILES, MODEL_CHECK_PURPOSES, STAGES, TIME_BUDGET_SCHEMA, artifact_reference, verify_reference,
)
from autonomous.behavior_cloning.p1_automl_search import teacher_control_space
from autonomous.behavior_cloning.p1_automl_search import validation_policies as teacher_validation_policies
from autonomous.behavior_cloning.flight_cases import (
    MAX_STAGE_EPISODES, SCENARIO_FAMILIES, episode_count_plan, max_case_steps, validate_episode_count,
)
from autonomous.behavior_cloning.p5_region_checks import FLOW_REGION, component_flight_fields, region_check_workload
from autonomous.behavior_cloning.p5_validate_flight import REGION_CHECKS
from autonomous.evaluation.artifact_io import read_json
from autonomous.environment.parameter_settings import CONTROL_PARAMETERS
from interface.group1.group1_adapter import GROUP1_SCENE_MODES
from interface.run_config import FIXED_SCRIPTED_FIELDS, refuse_stop_on_target, validate_config


SCENARIOS = SCENARIO_FAMILIES
EPISODE_COUNT_FIELDS = {"optimize": "validation_episodes", "collect": "episodes",
                        "dagger": "dagger_episodes", "validate": "validation_episodes"}
# One owner of Dashboard and CLI defaults. Counts are those of all three families: collection 192 flights
# (48 nominal / 48 maneuvers / 96 viewpoint), DAgger 96 per round and validation 48 (16 per family each);
# learning_episode_plan scales them to fewer families.
SETTINGS = {
    "scene": "jwst", "scenarios": list(SCENARIOS), "trials": 200, "episodes": 192, "epochs": 100,
    "steps": 12000, "seed": 20260904, "validation_episodes": 48,
    "search_batch_size": 8, "startup_trials": initial_exploration_sets(200),
    "parameter_space": {}, "training_space": {},
    "training_trials": 24, "shortlist": 3, "collection_rounds": COLLECTION_ROUNDS, "gpu_slices": 6,
    "training_automl": True, "dagger_enabled": True, "dagger_rounds": 3, "dagger_episodes": 96,
    "dagger_epochs": 100,
    "patience": 15, "wall_time_override": False, "wall_minutes": 240, "continuous": True,
    "survey_mode": "directional", "solar_dynamics": False, "u2_handoff": False,
    "flight_backend": "gpu_batch", "batch_environments": 32,
    "training_data_device": "auto", "checkpoint_every": 1, "continue_from": "", "continue_from_sha256": "",
}
# Bounds of every integer setting, published to the Dashboard sliders (LearningTasks.overview); step and family
# rules of the three count fields stay with flight_cases.validate_episode_count. Steps are multiples of 1000 at
# both ends so a 1000-step slider reaches the default.
INTEGER_RANGES = {
    "trials": (1, 500), "episodes": (1, MAX_STAGE_EPISODES), "epochs": (1, 500), "steps": (1000, 24000),
    "seed": (0, 2000000000), "validation_episodes": (1, MAX_STAGE_EPISODES),
    "search_batch_size": (1, 8), "startup_trials": (1, 500),
    "patience": (1, 200), "training_trials": (1, 100),
    "shortlist": (1, 10), "collection_rounds": (1, 10), "gpu_slices": (1, 32),
    "dagger_rounds": (1, 10), "dagger_episodes": (1, MAX_STAGE_EPISODES), "dagger_epochs": (1, 500),
    "batch_environments": (1, 256), "checkpoint_every": (1, 100),
}
# The saved input kind each stage starts from; later stages of the same request use what earlier ones produce.
STAGE_INPUTS = {"optimize": (), "collect": ("teacher",), "train": ("dataset",), "dagger": ("model",),
                "validate": ("model",)}
LIVE_POLICIES = ("bc", "teacher")   # the Live flight view flies a saved BC model or the teacher it learned from
LIVE_INSPECTION_MODES = ("total_nbv", "segment_total_nbv")
RETIRED_SCENARIOS = ("hover", "abort_return", "combined")   # four-family records: display labels only
RETIRED_SCENARIOS_MESSAGE = ("The hover, abort_return and combined scenario families were replaced by maneuvers; "
                             "optimize a new teacher with nominal, maneuvers and viewpoint")

# ---- Time budget (estimate_learning_time; its schema is workflow.TIME_BUDGET_SCHEMA) ----
# The one reserve on every stage estimate, from planning rates or from matching history. History corrects the
# plan by the median measured/planned ratio, so one preempted or contended run moves it only a little. The
# estimate sizes one allocation's job; with automatic GPU preparation launchers/run_gpu_task sizes each stage job
# from that stage's measured GPU plan instead, so there it is only the pre-check estimate.
TIME_SAFETY_FACTOR = 1.5
STARTUP_SECONDS_PER_LAUNCH = 200        # Isaac start of one native launch: a GPU batch, or one process flight
# Planning rates without matching history, measured on 6 GPU slices on 2026-10-18/19 (nominal flights, 32
# environments): seconds per control step of one GPU batch launch, which lasts as long as its longest case
# (collection also records every step), and seconds per sample-epoch of one Stage 3 configuration.
GPU_BATCH_STEP_SECONDS = {"optimize": .021, "collect": .13, "dagger": .021, "validate": .021}
PROCESS_STEP_SECONDS = .02              # one CPU-physics flight per launch (model checks); not yet measured
TRAINING_SAMPLE_EPOCH_SECONDS = 2.3e-6
# DAgger retraining per round: 19 min fixed plus 11 min per million aggregate samples at 100 epochs (2026-10-19).
DAGGER_ROUND_SECONDS, DAGGER_SAMPLE_EPOCH_SECONDS = 19 * 60, 11 * 60 / 1e6 / 100
# Planned maneuver steps per case beyond its base steps (a case stops at max_case_steps): a maneuvers case flies
# 1-2 Hover cycles of about 500 steps and 1-2 Abort/Return cycles of about 1000; a viewpoint case may end with one
# Hover. Estimated from the teacher's phase speeds, not yet measured in BC flights. Retired four-family names
# (authored historical studies) fly maneuver cycles too.
PLANNED_MANEUVER_STEPS = {"nominal": 0, "maneuvers": 2300, "viewpoint": 300}


def available_scenarios(scene):
    """Families a scene can fly, in SCENARIOS order: viewpoint goals need the scene's exported viewpoint table."""
    from interface.group1.viewpoint_table import TABLE_MODES, table_path

    return [name for name in SCENARIOS
            if name != "viewpoint" or (scene in TABLE_MODES and table_path(scene).is_file())]


def validate_learning_settings(raw):
    """Bound user-editable workflow options before creating a job or invoking native code.

    Two defaults follow other settings when they are omitted: the scenario families narrow to those the scene
    can fly, and the parameter batch size is 1 on the process backend (batches need the GPU batch backend).
    """
    if not isinstance(raw, dict) or set(raw) - set(SETTINGS):
        raise ValueError("Unknown learning settings")
    value = {**deepcopy(SETTINGS), **deepcopy(raw)}
    if value["flight_backend"] not in ("process", "gpu_batch"):
        raise ValueError("flight_backend must be process or gpu_batch")
    if "search_batch_size" not in raw and value["flight_backend"] != "gpu_batch":
        value["search_batch_size"] = 1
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
    if value["survey_mode"] != "directional":
        raise ValueError("survey_mode must be directional; the two-region planner is retired")
    if type(value["solar_dynamics"]) is not bool or value["solar_dynamics"] and value["scene"] != "solar":
        raise ValueError("solar_dynamics must be a boolean and is available only in Solar")
    if type(value["wall_time_override"]) is not bool:
        raise ValueError("wall_time_override must be a boolean")
    if not value["wall_time_override"]:
        value["wall_minutes"] = SETTINGS["wall_minutes"]
    elif type(value["wall_minutes"]) is not int or not 1 <= value["wall_minutes"] <= 43200:
        raise ValueError("wall_minutes must be an integer between 1 and 43200")
    # Historical settings may contain other values; new runs always use these.
    value.update(fixed_learning_settings(value["trials"]))
    # Every count is bounded here, scheduled or not; its step and family rules follow the stage's actual
    # artifact lineage (prepare_learning_request -> validate_episode_count).
    for key, (low, high) in INTEGER_RANGES.items():
        if type(value[key]) is not int or not low <= value[key] <= high:
            raise ValueError(f"{key} must be an integer between {low} and {high}")
    if value["scene"] not in ("simple", *GROUP1_SCENE_MODES):
        raise ValueError("Invalid scene")
    if "scenarios" not in raw:
        value["scenarios"] = available_scenarios(value["scene"])
    scenarios = value["scenarios"]
    if (not isinstance(scenarios, list) or not scenarios or any(not isinstance(s, str) for s in scenarios)
            or len(scenarios) != len(set(scenarios))):
        raise ValueError("Choose at least one supported scenario")
    if set(scenarios) & set(RETIRED_SCENARIOS):
        raise ValueError(RETIRED_SCENARIOS_MESSAGE)
    if set(scenarios) - set(SCENARIOS):
        raise ValueError("Choose at least one supported scenario")
    if set(scenarios) - set(available_scenarios(value["scene"])):
        raise ValueError(f"The viewpoint family needs the scene's exported viewpoint table and the {value['scene']} "
                         "scene has none (BC flies JWST; export its table with python -m "
                         "interface.group1.viewpoint_table)")
    if value["training_automl"] and value["shortlist"] > value["training_trials"]:
        raise ValueError("Shortlist cannot exceed the training trial budget")
    teacher_control_space(learning_base_config(value["scene"]), value["parameter_space"])
    training_space(value["training_space"])
    return value


def fixed_learning_settings(trials):
    """Settings the server derives or fixes for every new request, replacing a different supplied value."""
    return {"startup_trials": initial_exploration_sets(trials), "collection_rounds": COLLECTION_ROUNDS,
            "patience": SETTINGS["patience"]}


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
        plans[stage] = learning_episode_plan(families, "validate" if stage == "optimize" else stage)
    return plans


def learning_episode_plan(families, stage):
    """The core episode plan of a new request plus its ``default`` count, as Dashboard and CLI publish it.

    SETTINGS owns the default counts, which are those of all three families; another family set scales them to
    its own weight step (for example collection 192 / 4 * 3 = 144 for nominal and viewpoint).
    """
    plan = episode_count_plan(families, stage)
    every_family = episode_count_plan(list(SCENARIOS), stage)["step"]
    plan["default"] = SETTINGS[EPISODE_COUNT_FIELDS[stage]] // every_family * plan["step"]
    return plan


def _scenario_names(cases):
    """Read unique known families from recorded scenario names, retaining the shared display order."""
    names = {case["name"].rsplit("_", 1)[0] for case in cases}
    if names & set(RETIRED_SCENARIOS):
        raise ValueError(RETIRED_SCENARIOS_MESSAGE)    # an older four-family teacher stays readable, not reusable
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


def estimate_learning_time(settings, stages, refs, history=(), *, study_settings=None, purpose="training",
                           episode_plans=None):
    """Plan each stage's GPU time from its native launches, flights and samples, then add one safety factor.

    A stage's planned seconds use the measured planning rates above; completed same-resource stages planned the
    same way scale them by their median measured/planned ratio. Each stage's estimate is that time times
    TIME_SAFETY_FACTOR and the task's is their sum, which one allocation or the CPU coordinator spends. With
    automatic GPU preparation the stage estimates are only checked against the batch limit
    (check_learning_resources); each stage job is then sized from its measured GPU plan. Collection plans one
    full round of flights and a launch for each replacement round; validation includes every compared policy.
    ``episode_plans`` are the request's resolved allocations (prepare_learning_request); without them a count
    splits evenly over the selected families. No model weights or dataset arrays are loaded in the CPU API.
    """
    context, teacher = _learning_lineage(stages, refs)
    config = learning_base_config(settings["scene"])
    if teacher:
        config = read_json(verify_reference(teacher) / "teacher_run_config.json", config)
    elif stages[0] in ("dagger", "validate") and "model" in refs:
        config = read_json(verify_reference(refs["model"]) / "bc_run_config.json", config)
    if study_settings is not None:
        config = study_settings["base_config"]
    base_steps = (config["episode_length_steps"] if teacher or stages[0] in ("dagger", "validate")
                  or study_settings is not None else settings["steps"])
    scene = config.get("group1_scene_mode") if config.get("scene") == "group1" else config.get("scene")
    plans = episode_plans or {}
    scheduled = {EPISODE_COUNT_FIELDS[name] for name in stages if name in EPISODE_COUNT_FIELDS}
    gpu_batch = settings["flight_backend"] == "gpu_batch"
    capacity = settings["batch_environments"] if gpu_batch else 1

    def case_steps(stage):
        """Planned steps of every case one policy flies in a stage: the resolved allocation, else an even split."""
        if "allocation" in plans.get(stage, {}):
            families = [name for name, count in plans[stage]["allocation"].items() for _ in range(count)]
        else:
            field, names = EPISODE_COUNT_FIELDS[stage], settings["scenarios"]
            count = settings[field] if field in scheduled else SETTINGS[field]
            families = [names[index % len(names)] for index in range(count)]
        return [planned_case_steps(base_steps, name) for name in families]

    def launches(cases):
        """Control steps of each native launch: up to `capacity` comparable cases, as long as the longest."""
        ordered = sorted(cases)
        return [ordered[min(start + capacity, len(ordered)) - 1] for start in range(0, len(ordered), capacity)]

    if study_settings is not None:
        trials, batch = study_settings["budget"], study_settings.get("search_batch_size", 1)
        search_cases, held_out = (
            [planned_case_steps(case.get("base_steps", base_steps), case["name"].rsplit("_", 1)[0])
             for case in study_settings[key]] for key in ("scenarios", "validation_scenarios"))
    else:
        trials, batch = settings["trials"], settings["search_batch_size"]
        search_cases = [planned_case_steps(base_steps, name) for name in settings["scenarios"]]
        held_out = case_steps("optimize")
    # The baseline set flies alone, then the search proposes `batch` sets at a time; the baseline and the top
    # search candidates each fly the held-out validation cases.
    sets = [1, *[batch] * ((trials - 1) // batch), *[(trials - 1) % batch] * bool((trials - 1) % batch)]
    flights = {"optimize": [steps for size in sets for steps in launches(search_cases * size)]
                           + launches(held_out) * teacher_validation_policies(trials)}
    collection = case_steps("collect")
    flights["collect"] = launches(collection)
    samples = sum(collection)                    # one recorded sample per control step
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
    dagger, rounds = case_steps("dagger"), settings["dagger_rounds"]
    flights["dagger"] = launches(dagger) * rounds
    # Each round retrains on the aggregate: the entering dataset plus the new flights of every round so far.
    aggregate = sum(samples + index * sum(dagger) for index in range(1, rounds + 1))
    retraining = rounds * DAGGER_ROUND_SECONDS + aggregate * settings["dagger_epochs"] * DAGGER_SAMPLE_EPOCH_SECONDS
    configurations = settings["training_trials"] if settings.get("training_automl", True) else 1
    candidates = settings["shortlist"] if settings.get("training_automl", True) else 0
    if "model" in refs and "train" not in stages:
        search = read_json(verify_reference(refs["model"]) / "automl_search.json")
        candidates = len(search.get("shortlist", [])) if search else 0
    dagger_validation = "dagger" in stages or bool(context.get("dagger", {}).get("original_model"))
    if "dagger" in stages:
        candidates = 0  # One selected model is corrected, never every AutoML candidate.
    validation_policies = 3 if dagger_validation else 2
    if purpose in MODEL_CHECK_PURPOSES:
        candidates, validation_policies = 0, 2  # One frozen model and its teacher; no candidate selection.
    if purpose in REGION_CHECKS:
        cases = region_check_workload(purpose)  # fixed check cases fly their whole budget, no maneuver allowance
        flights["validate"] = launches([cases["steps"]] * cases["flights"])
    else:
        flights["validate"] = launches(case_steps("validate")) * (validation_policies * (candidates + 1))
    estimates = {}
    for stage in stages:
        if stage == "train":
            units, count, rate = samples * settings["epochs"] * configurations, 0, TRAINING_SAMPLE_EPOCH_SECONDS
        else:
            units, count = sum(flights[stage]), len(flights[stage])
            rate = GPU_BATCH_STEP_SECONDS[stage] if gpu_batch else PROCESS_STEP_SECONDS
            if stage == "collect":
                count *= COLLECTION_ROUNDS      # replacement rounds relaunch; their few flights are in the reserve
        planned = STARTUP_SECONDS_PER_LAUNCH * count + units * rate + (retraining if stage == "dagger" else 0)
        factors = _history_factors(history, stage, settings, purpose, scene)
        factor = statistics.median(factors) if factors else None
        estimated = math.ceil(planned * (factor or 1))
        estimates[stage] = {"work_units": units, "unit": "sample_epochs" if stage == "train" else "control_steps",
                            "launches": count, "seconds_per_unit": rate, "planned_seconds": math.ceil(planned),
                            "history_factor": factor,
                            "rate_source": "completed_stage_timings" if factors else "planning_rates",
                            "estimated_seconds": estimated,
                            "wall_minutes": math.ceil(estimated * TIME_SAFETY_FACTOR / 60)}
        if stage == "dagger":
            estimates[stage]["retraining_seconds"] = math.ceil(retraining)
    # Round up; a long workload is never silently truncated to the former eight-hour UI maximum.
    wall_minutes = max(30, math.ceil(sum(item["wall_minutes"] for item in estimates.values()) / 15) * 15)
    return {"schema": TIME_BUDGET_SCHEMA,
            "wall_minutes": settings["wall_minutes"] if settings["wall_time_override"] else wall_minutes,
            "estimated_wall_minutes": wall_minutes, "source": "manual" if settings["wall_time_override"] else "automatic",
            "safety_factor": TIME_SAFETY_FACTOR, "startup_seconds_per_launch": STARTUP_SECONDS_PER_LAUNCH,
            "stages": estimates, "scene": scene, "gpu_slices": settings["gpu_slices"], "purpose": purpose,
            "flight_backend": settings["flight_backend"], "batch_environments": settings["batch_environments"]}


def planned_case_steps(base_steps, family):
    """Planned control steps of one case: its base steps plus the family's planned maneuver time, within the cap."""
    extra = PLANNED_MANEUVER_STEPS.get(family, PLANNED_MANEUVER_STEPS["maneuvers"])
    return min(base_steps + extra, max_case_steps(base_steps))


def _history_factors(history, stage, settings, purpose, scene):
    """Measured/planned ratios of a stage in the ten newest completed same-resource tasks.

    Only budgets that recorded planned_seconds were planned with this model; earlier ones used other units.
    """
    factors = []
    for previous in history:
        options = previous.get("settings", {})
        if (options.get("gpu_slices") != settings["gpu_slices"]
                or previous.get("purpose", "training") != purpose
                or options.get("flight_backend", "process") != settings["flight_backend"]
                or (settings["flight_backend"] == "gpu_batch"
                    and options.get("batch_environments") != settings["batch_environments"])
                or previous.get("time_budget", {}).get("scene") != scene):
            continue
        seconds = previous.get("stage_timings", {}).get(stage, {}).get("elapsed_seconds")
        planned = previous.get("time_budget", {}).get("stages", {}).get(stage, {}).get("planned_seconds")
        if (stage in previous.get("completed_stages", [])
                and all(isinstance(value, (int, float)) and math.isfinite(value) and value > 0
                        for value in (seconds, planned))):
            factors.append(seconds / planned)
    return factors[:10]


def prepare_learning_request(body, *, history=()):
    """Resolve a browser or CLI request once, including artifact identity and automatic time budgeting."""
    if not isinstance(body, dict) or set(body) - {"stage", "run_all", "settings", "inputs", "purpose"}:
        raise ValueError("Invalid learning request")
    purpose = body.get("purpose", "training")
    if purpose not in ("training", *MODEL_CHECK_PURPOSES):
        raise ValueError("Unknown learning task purpose")
    stage = body.get("stage")
    if stage not in STAGES or type(body.get("run_all", False)) is not bool:
        raise ValueError("Choose a learning stage")
    supplied = body.get("settings", {})
    if not isinstance(supplied, dict):
        raise ValueError("Learning settings must be an object")
    if purpose in MODEL_CHECK_PURPOSES:
        # CPU compatibility and both region checks evaluate a published model on native CPU physics.
        if stage != "validate" or body.get("run_all", False):
            raise ValueError("Model checks evaluate one frozen model only")
        if supplied.get("flight_backend", "process") != "process":
            raise ValueError("Model checks require the process flight backend")
        if supplied.get("search_batch_size", 1) != 1 or supplied.get("continue_from"):
            raise ValueError("Model checks do not search or initialize training")
        supplied = {**supplied, "flight_backend": "process", "search_batch_size": 1}
    elif supplied.get("flight_backend", "gpu_batch") != "gpu_batch":
        raise ValueError("New BC training uses GPU batch flights; use the separate CPU compatibility check for a model")
    settings = validate_learning_settings(supplied)
    if purpose in REGION_CHECKS and settings["u2_handoff"]:
        # Their headless Live flights never export U2 (live_check_flight_config); refuse it rather than drop it.
        raise ValueError("Region checks record no U2 export; only the CPU compatibility check accepts u2_handoff")
    inputs = body.get("inputs", {})
    if not isinstance(inputs, dict) or set(inputs) - set(ARTIFACT_FILES):
        raise ValueError("Invalid artifact selection")
    refs = {kind: artifact_reference(kind, path) for kind, path in inputs.items() if path}
    if any(kind not in refs for kind in STAGE_INPUTS[stage]):
        raise ValueError("Select the preceding result or import an existing artifact first")
    if purpose in REGION_CHECKS:
        _require_region_check_scene(refs["model"])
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
    # Region checks fly fixed core cases, so no family counts apply to them.
    plans = {} if purpose in REGION_CHECKS else plan_learning_episodes(settings, stages, refs)
    for name, plan in plans.items():
        field = EPISODE_COUNT_FIELDS[name]
        if field not in supplied:
            settings[field] = plan["default"]
        count = validate_episode_count(settings[field], plan["families"], "validate" if name == "optimize" else name)
        plan.update(count=count, allocation=plan["allocations"][str(count)])
    return {"settings": settings, "inputs": refs, "stages": stages, "episode_plans": plans, "purpose": purpose,
            "continuation": continuation,
            "time_budget": estimate_learning_time(settings, stages, refs, history, purpose=purpose,
                                                  episode_plans=plans)}


def live_flight_config(path, *, policy="bc", seed=None, steps=None, u2_handoff=False, region_history=None,
                       inspection_mode="total_nbv", segment_regions=None):
    """Resolve one Live flight: a saved BC model or its teacher on one seed and the stage 5 case budget.

    Seed, step and scene rules stay with the run configuration; FlightTasks validates them and the BC launch
    settings (flight_control.require_bc_flight_settings) before submission. The inspection task fields come from
    live_inspection_fields. ``region_history`` None (a CLI --playback or API request that omits it; Step 6 always
    sends its box) records the eight-region coverage wherever the flown scene has the component regions.
    """
    if policy not in LIVE_POLICIES:
        raise ValueError("Live flight policy must be bc or teacher")
    if type(u2_handoff) is not bool:
        raise ValueError("u2_handoff must be boolean")
    for name, value in (("seed", seed), ("steps", steps)):
        if value is not None and type(value) is not int:
            raise ValueError(f"Live flight {name} must be an integer")
    model = Path(artifact_reference("model", path)["path"])
    if policy == "teacher":
        teacher = _model_teacher(model)
        if teacher is None:
            raise ValueError("This model has no teacher lineage, so its teacher cannot fly live")
        config = teacher_flight_config(verify_reference(teacher))
    else:
        config = read_json(model / "bc_run_config.json")
        config["checkpoint"] = str(model / "policy.pt")
    if region_history is None:
        region_history = inspection_mode == "segment_total_nbv" or _regional_scene(config)
    task = live_inspection_fields(inspection_mode, segment_regions, region_history)
    if steps is None:
        # Stage 5 gives both policies the recorded case budget; a model's own saved budget can be longer.
        steps = _case_budget(model) or config.get("episode_length_steps")
    config.update(stream=True, episodes=1, u2_handoff=u2_handoff, episode_length_steps=steps, **task)
    if policy == "bc":
        config["close_up"] = {**config.get("close_up", {}), "trigger_step": -1}   # never a timed BC close-up
    if seed is not None:
        config["seed"] = seed
    config["capture"] = {**config.get("capture", {}), "enabled": False}
    return config


def live_inspection_fields(inspection_mode, segment_regions, region_history):
    """Validate one Live flight's inspection task and return its configuration fields.

    Every Live flight takes them from here: Step 6, the region check flights and Stage S teacher flights.
    ``region_history`` records the eight-region coverage alongside the flight (display only); the live choice
    decides it, never a value saved with the model or teacher (live_flight_config supplies the default). A
    component (Segment NBV) flight starts with it on, continues to its completion Hover and uses the checked
    coverage target (p5_region_checks.component_flight_fields).
    """
    if inspection_mode not in LIVE_INSPECTION_MODES:
        raise ValueError("Live flight inspection mode must be total_nbv or segment_total_nbv")
    segment = inspection_mode == "segment_total_nbv"
    if (segment_regions is not None) != segment:
        raise ValueError("Choose component regions only for a Segment NBV live flight")
    if segment and (not isinstance(segment_regions, (list, tuple))
                    or any(not isinstance(name, str) for name in segment_regions)):
        raise ValueError("segment_regions must be a list of component names")
    if type(region_history) is not bool:
        raise ValueError("region_history must be boolean")
    if segment and not region_history:
        raise ValueError("A Segment NBV live flight records the eight-region history")
    if segment:
        return component_flight_fields(segment_regions)
    return {"inspection_mode": inspection_mode, "region_history_enabled": region_history}


def segment_flight_available(model):
    """Whether run_config accepts a Segment NBV Live flight of this saved model; its scene decides.

    The model's teacher flies the same scene, so Step 6 reads this for both policies.
    """
    model = Path(model)
    try:
        validate_config({**read_json(model / "bc_run_config.json"), "checkpoint": str(model / "policy.pt"),
                         **live_inspection_fields("segment_total_nbv", [FLOW_REGION], True)})
    except (OSError, ValueError, KeyError, TypeError):
        return False
    return True


def _regional_scene(config):
    """Whether a flight configuration's scene has the eight component regions: JWST, JWST evaluation or Solar."""
    return config.get("scene") == "group1" and config.get("group1_scene_mode") in ("jwst", "jwst_eval", "solar")


def _require_region_check_scene(model):
    """A region check flies a model trained in the JWST or Solar scene, whatever its capability states."""
    if not _regional_scene(read_json(verify_reference(model) / "bc_run_config.json", {})):
        raise ValueError("Region checks fly the JWST or Solar scene the model was trained in")


def teacher_flight_config(directory, *, exact=True):
    """Fold a teacher's exported parameters into its saved Scripted configuration, as its stage flights apply them.

    ``exact`` rejects a historical parameter with no current setting instead of flying something different;
    the CLI preview passes False to describe such a teacher without blocking its submission.
    """
    directory = Path(directory)
    config = validate_config(read_json(directory / "teacher_run_config.json"))
    refuse_stop_on_target(config, "BC learning")
    # Fixed Scripted values: a historical teacher that still lists one at that value flies the same.
    fixed = {key.split(".", 1)[1]: value for key, value in FIXED_SCRIPTED_FIELDS.items()}
    for name, value in read_json(directory / "teacher_experiment.json")["parameters"].items():
        if name in CONTROL_PARAMETERS:
            config[CONTROL_PARAMETERS[name][0]][name] = value
        elif exact and not (name in fixed and value == fixed[name]):
            raise ValueError(f"Historical teacher parameter {name}={value} has no current Scripted setting")
    return validate_config(config)


def _model_teacher(model):
    """A model's teacher: its recorded lineage, else the teacher of the stage 5 comparison that published it."""
    teacher = read_json(model / "learning_context.json", {}).get("teacher")
    return teacher or _published_assessment(model).get("teacher")


def _published_assessment(model):
    """The stage 5 comparison that published this model, or {} when the model records none for itself."""
    recorded = read_json(model / "model_info.json", {}).get("validation_comparison")
    comparison = read_json(Path(recorded), {}) if recorded else {}
    published = comparison.get("model", {}).get("path")
    return comparison if published and Path(published).resolve() == model.resolve() else {}


def _case_budget(model):
    """Stage 5's recorded case budget, else the teacher's; a BC flight needs neither, so unreadable lineage is skipped."""
    try:
        budget = _published_assessment(model).get("episode_budget", {}).get("steps")
        if budget:
            return budget
        teacher = _model_teacher(model)
        return (read_json(Path(teacher["path"]) / "teacher_run_config.json", {}).get("episode_length_steps")
                if teacher else None)
    except (OSError, ValueError, TypeError, KeyError, AttributeError):
        return None
