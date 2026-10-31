"""Search and qualify Scripted teacher parameters with measured native flights and constrained TPE.

The caller supplies the native flight runner. This module owns teacher search and ranking only;
shared cases, physical execution and flight measurements remain separate.
"""
from __future__ import annotations

from copy import deepcopy
from dataclasses import asdict
from functools import partial
import hashlib
import json
import math
from pathlib import Path
import re

from autonomous.behavior_cloning.flight_evaluation import candidate_rank, compare_teacher_cost, AcceptanceLimits
from autonomous.behavior_cloning.flight_cases import (
    EXPERIMENT_SCHEMA,
    SCENARIO_FAMILIES,
    scenario_suite,
    selected_scenarios,
    validate_episode_count,
    validate_experiment,
)
from autonomous.environment.parameter_settings import (
    PARAMETER_NAMES, CONTROL_GRIDS, control_grid, control_space, snap_control_value,
)
from autonomous.environment.definitions import FreeFlyerConfig
from autonomous.evaluation.artifact_io import atomic_json
from autonomous.behavior_cloning.automl_settings import initial_exploration_sets, require_optuna, suggest_parameters
from autonomous.behavior_cloning.workflow_checkpoint import raise_if_stopping, run_lock
from interface.run_config import VERSION as RUN_CONFIG_SCHEMA, mission_config, refuse_stop_on_target, validate_config
from interface.group1.group1_inspector import PHYSICS_PROFILE, VALVE_MOMENT_ARM_M


PROJECT_ROOT = Path(__file__).resolve().parents[2]
# v9: search cases end on task completion and trials are scored by time and estimated impulse (compare_teacher_cost).
# v10: nominal / maneuvers / viewpoint families; viewpoint cases pin the scene's exported viewpoint table.
SETTINGS_SCHEMA = "jwst-scripted-tuning-v10"
# Held-out validation flies the best few search candidates, not only the first. Each search trial sees one case per
# family, so the single search winner is optimistic (2026-10-16 study: 0.754 in search, 0.880 when validated).
VALIDATION_CANDIDATES = 5
VALIDATION_SCHEMA = "jwst-teacher-validation-v2"
SETTINGS_FIELDS = frozenset({
    "schema", "base_config", "actuator_assumption", "physical_profile", "bounds", "limits",
    "budget", "startup_trials", "seed", "initial_parameters", "scenarios", "validation_scenarios",
    "timeout_seconds", "search_batch_size", "viewpoint_table",
})
SIMPLE_PHYSICS_PROFILE = "simple-isotropic-v1"


# Searched speeds stay below the sampled speed limit, which is also the safety line every BC stage judges against.
# Inspection keeps the widest margin: it is most of the flight, where recovery pushes, radial corrections and BC
# imitation error act (2026-10-18: a teacher cruising at its limit failed every perturbed demonstration).
TEACHER_SPEED_FRACTIONS = {"approach_speed_mps": 0.9, "orbit_speed_mps": 0.8, "abort_speed_mps": 0.9}
TEACHER_SPEED_DEPENDENCIES = {name: "velocity_limit_mps" for name in TEACHER_SPEED_FRACTIONS}


def speed_ceiling(name, limit_mps, fraction, scene):
    """Highest command on this speed's grid within fraction x limit; the tolerance absorbs float products."""
    return snap_control_value(name, limit_mps * fraction + 1e-9, direction="lower", scene=scene)


def validation_policies(trials):
    """Count held-out validation policies for planning: the baseline plus up to the top search candidates."""
    return 1 + min(trials, VALIDATION_CANDIDATES)


def attitude_lever_arm_m(scene):
    """Lever arm that converts torque impulse to equivalent force impulse in teacher scoring only.

    Group 1 uses the mean moment arm of the published valves; Simple uses its default torque/thrust ratio
    (0.05 N*m / 0.5 N = 0.1 m). Scripted control, physics and braking never use this value.
    """
    if scene == "group1":
        return VALVE_MOMENT_ARM_M
    defaults = FreeFlyerConfig()
    return defaults.max_torque_nm / defaults.max_thrust_n


def viewpoint_table_identity(config):
    """The scene's exported viewpoint table as studies record it, {"scene_mode", "sha256"}; None without one.

    Simple and Roman export no table; a JWST or Solar scene has one once its file was generated
    (interface.group1.viewpoint_table owns the files). Every viewpoint case of the study carries its table_sha256.
    """
    from interface.group1.viewpoint_table import viewpoint_table_identity as scene_table_identity

    return scene_table_identity(config.get("group1_scene_mode")) if config.get("scene") == "group1" else None


def search_cases(scenarios):
    """Mark search cases to end once the whole task is complete; held-out validation keeps full flights."""
    return [{**scenario, "end_on_completion": True} for scenario in scenarios]


def teacher_control_space(config, overrides=None):
    """Fit searched teacher speeds under their fraction of the sampled speed limit (TEACHER_SPEED_FRACTIONS).

    Scene defaults are narrowed to fit: the Group 1 default Abort 0.8 m/s starts at 0.7 m/s under the default
    0.8 m/s limit, Inspection searches up to 0.6 m/s and the limit from 0.5 m/s. Supplied values must already fit.
    """
    overrides = {} if overrides is None else overrides
    space = control_space(config, overrides)
    scene = config["scene"]
    limit = space["velocity_limit_mps"]

    def supplied(name, field):
        """Whether the request set this field; defaults may be narrowed, supplied values may not."""
        return field in overrides.get(name, {})

    # The lowest searched limit must still leave every speed's lower bound a legal command.
    needed = snap_control_value("velocity_limit_mps", max(space[name]["low"] / fraction - 1e-9
                                for name, fraction in TEACHER_SPEED_FRACTIONS.items()), direction="upper", scene=scene)
    if limit["low"] < needed:
        if supplied("velocity_limit_mps", "low"):
            raise ValueError(f"velocity_limit_mps lower search bound must be at least {needed} so every searched "
                             "speed keeps a legal value")
        limit["low"] = needed
    limit["minimum"] = max(limit["minimum"], needed)
    if limit["low"] > limit["value"]:
        raise ValueError(f"velocity_limit_mps starting value must be at least {needed}")
    for name, fraction in TEACHER_SPEED_FRACTIONS.items():
        item = space[name]
        top = speed_ceiling(name, limit["high"], fraction, scene)
        if item["high"] > top:
            if supplied(name, "high"):
                raise ValueError(f"{name} upper search bound must not exceed {top} ({fraction:.0%} of the highest "
                                 "searched speed limit)")
            item["high"] = top
        item["maximum"] = min(item["maximum"], speed_ceiling(name, limit["maximum"], fraction, scene))
        start = speed_ceiling(name, limit["value"], fraction, scene)
        if item["value"] > start:
            if supplied(name, "value") or supplied("velocity_limit_mps", "value"):
                raise ValueError(f"{name} starting value must not exceed {start} ({fraction:.0%} of the starting "
                                 "speed limit)")
            item["value"] = start
        if (item["low"] > speed_ceiling(name, limit["low"], fraction, scene)
                or not item["low"] <= item["value"] <= item["high"]):
            raise ValueError(f"{name} lower search bound must fit {fraction:.0%} of the lowest searched speed limit")
        if item["high"] <= item["low"]:
            step = control_grid(name, scene=scene)["step"]
            needed_high = snap_control_value("velocity_limit_mps", (item["low"] + step) / fraction - 1e-9,
                                             direction="upper", scene=scene)
            raise ValueError(f"{name} has no search range left under {fraction:.0%} of the speed limit; raise the "
                             f"speed-limit upper bound to at least {needed_high}")
    return space


def example_settings(*, scene="group1", seed=20260904) -> dict:
    """Build a teacher search with scene-specific speed, ideal force and torque ranges.

    Every family is searched once (Stage 1 search shapes) and validated twice; scenes without an exported
    viewpoint table fly the nominal and maneuvers families only.
    """
    config = validate_config({"scene": scene, "controller": "scripted", "stream": False,
                              "capture": {"enabled": False}, "seed": seed, "episodes": 4,
                              "episode_length_steps": 12000})
    space = teacher_control_space(config)
    table = viewpoint_table_identity(config)
    families = [name for name in SCENARIO_FAMILIES if table or name != "viewpoint"]
    return {
        "schema": SETTINGS_SCHEMA, "base_config": config,
        "actuator_assumption": "Ideal independent world-axis force and torque; no nozzle or fuel constraints",
        "physical_profile": PHYSICS_PROFILE if scene == "group1" else SIMPLE_PHYSICS_PROFILE,
        "bounds": {name: [item["low"], item["high"]] for name, item in space.items()},
        "limits": asdict(AcceptanceLimits.for_mission(mission_config(FreeFlyerConfig(), config))),
        "budget": 24, "startup_trials": initial_exploration_sets(24), "seed": seed,
        "initial_parameters": {},
        "scenarios": search_cases(scenario_suite(seed, episode_steps=12000, families=families,
                                                 viewpoint_table=table, search=True)),
        "validation_scenarios": scenario_suite(seed + 100000, repetitions=2, episode_steps=12000, families=families,
                                               viewpoint_table=table),
        "timeout_seconds": 7200, "search_batch_size": 1, "viewpoint_table": table,
    }


def validate_settings(raw: dict) -> dict:
    """Freeze objective/scenario definitions and restrict search to registered control/planning/actuator bounds."""
    if (not isinstance(raw, dict) or set(raw) - SETTINGS_FIELDS
            or SETTINGS_FIELDS - set(raw) - {"search_batch_size"} or raw.get("schema") != SETTINGS_SCHEMA):
        raise ValueError("Invalid tuning settings; create a new study from example_settings()")
    settings = deepcopy(raw)
    settings.setdefault("search_batch_size", 1)
    if type(settings["search_batch_size"]) is not int or not 1 <= settings["search_batch_size"] <= 8:
        raise ValueError("search_batch_size must be an integer from 1 to 8")
    settings["startup_trials"] = initial_exploration_sets(settings["budget"])
    config = validate_config(settings["base_config"])
    if config["schema"] != RUN_CONFIG_SCHEMA:
        raise ValueError("New teacher studies require a current run configuration; preserve historical studies separately")
    if config["inspection_target"] != "whole" or config["inspection_mode"] != "total_nbv":
        raise ValueError("Teacher search currently qualifies whole-target inspection only")
    refuse_stop_on_target(config, "BC learning")
    if config["controller"] != "scripted" or config["capture"]["enabled"] or config["stream"]:
        raise ValueError("Tuning requires Scripted, headless numerical flights with capture disabled")
    settings["base_config"] = config
    if settings["search_batch_size"] > 1 and config.get("solar_dynamics"):
        raise ValueError("Stage 1 GPU batches do not yet support solar dynamics; use search_batch_size=1")
    expected_profile = PHYSICS_PROFILE if config["scene"] == "group1" else SIMPLE_PHYSICS_PROFILE
    if settings["physical_profile"] != expected_profile:
        raise ValueError("Physics profile changed; create and qualify a new teacher study")
    permitted = teacher_control_space(config)
    if (not isinstance(settings["bounds"], dict)
            or set(settings["bounds"]) != set(PARAMETER_NAMES)):
        raise ValueError("Search bounds must include all and only registered control/planning/actuator parameters")
    for name, bounds in settings["bounds"].items():
        if (not isinstance(bounds, list) or len(bounds) != 2
                or any(isinstance(value, bool) or not isinstance(value, (int, float))
                       or not math.isfinite(value)
                       or not permitted[name]["minimum"] <= value <= permitted[name]["maximum"]
                       for value in bounds)
                or bounds[0] > bounds[1]
                or (bounds[0] == bounds[1] and permitted[name]["minimum"] != permitted[name]["maximum"])):
            raise ValueError(f"Invalid bounds for {name}")
    initial = settings["initial_parameters"]
    if not isinstance(initial, dict) or set(initial) - set(settings["bounds"]):
        raise ValueError("Starting values must name searched parameters")
    for name, value in initial.items():
        if type(value) not in (int, float) or not settings["bounds"][name][0] <= value <= settings["bounds"][name][1]:
            raise ValueError("Starting values must lie inside search bounds")
    # One registry validates the API, authored studies and the native-unit quantization contract.
    teacher_control_space(config, {name: {"low": bounds[0], "high": bounds[1],
                                 "value": initial.get(name, permitted[name]["value"])}
                           for name, bounds in settings["bounds"].items()})
    AcceptanceLimits(**settings["limits"])
    for key in ("budget", "startup_trials", "timeout_seconds"):
        if type(settings[key]) is not int or settings[key] < 1:
            raise ValueError(f"Invalid {key}")
    if type(settings["seed"]) is not int or not 0 <= settings["seed"] <= 2147483647:
        raise ValueError("Invalid search seed")
    for key in ("scenarios", "validation_scenarios"):
        validate_experiment({"schema": EXPERIMENT_SCHEMA, "parameters": {}, "scenarios": settings[key]})
        if any(command.get("trigger_step", 1) >= config["episode_length_steps"]
               for scenario in settings[key] for command in scenario["commands"]):
            raise ValueError("Scheduled triggers must leave remaining episode steps for maneuvers")
    if (not all(scenario.get("end_on_completion") for scenario in settings["scenarios"])
            or any("end_on_completion" in scenario for scenario in settings["validation_scenarios"])):
        raise ValueError("Search cases end on task completion and held-out validation cases fly their full budget")
    training_seeds = {scenario["seed"] for scenario in settings["scenarios"]}
    if training_seeds & {scenario["seed"] for scenario in settings["validation_scenarios"]}:
        raise ValueError("Validation initial-state seeds must be disjoint from tuning seeds")
    _validate_viewpoint_table(settings, config)
    return settings


def _validate_viewpoint_table(settings, config):
    """Viewpoint cases fly the study's pinned table, which must still be the scene's current exported table."""
    table = settings["viewpoint_table"]
    cases = [scenario for key in ("scenarios", "validation_scenarios") for scenario in settings[key]
             if "viewpoint_table" in scenario]
    if table is None:
        if cases:
            raise ValueError("Viewpoint cases need the study's viewpoint_table")
        return
    if (not isinstance(table, dict) or set(table) != {"scene_mode", "sha256"}
            or table["scene_mode"] != config.get("group1_scene_mode")):
        raise ValueError("viewpoint_table must name this scene mode and its table sha256")
    if viewpoint_table_identity(config) != table:
        raise ValueError(f"The {table['scene_mode']} viewpoint table is missing or was regenerated; "
                         "optimize a new teacher")
    if any(scenario["viewpoint_table"] != table["sha256"] for scenario in cases):
        raise ValueError("Every viewpoint case must carry the study's viewpoint table sha256")


def optimization_settings(options):
    """Resolve UI search choices into a frozen study while preserving physical and acceptance requirements."""
    validate_episode_count(options["validation_episodes"], options["scenarios"], "validate")
    settings = example_settings(scene="simple" if options["scene"] == "simple" else "group1", seed=options["seed"])
    settings["base_config"].update(episode_length_steps=options["steps"],
                                    group1_scene_mode="solar" if options["scene"] == "simple" else options["scene"],
                                    continuous=options.get("continuous", True),
                                    survey_mode=options.get("survey_mode", "directional"),
                                    solar_dynamics=options.get("solar_dynamics", False))
    settings.update(budget=options["trials"], startup_trials=initial_exploration_sets(options["trials"]),
                    search_batch_size=options.get("search_batch_size", 1))
    if "wall_minutes" in options:
        settings["timeout_seconds"] = options["wall_minutes"] * 60
    space = teacher_control_space(settings["base_config"], options["parameter_space"])
    settings["bounds"] = {name: [item["low"], item["high"]] for name, item in space.items()}
    # Starting values may differ from the scene defaults; the native plan always overrides linked UI fields.
    settings["initial_parameters"] = {name: item["value"] for name, item in space.items()}
    table = viewpoint_table_identity(settings["base_config"]) if "viewpoint" in options["scenarios"] else None
    if "viewpoint" in options["scenarios"] and table is None:
        raise ValueError(f"The viewpoint family needs the scene's exported viewpoint table and the {options['scene']} "
                         "scene has none; generate it with python -m interface.group1.viewpoint_table (JWST and "
                         "Solar only) or leave viewpoint out")
    settings["viewpoint_table"] = table
    settings["scenarios"] = search_cases(selected_scenarios(options["seed"], options["scenarios"],
        len(options["scenarios"]), episode_steps=options["steps"], viewpoint_table=table, search=True))
    settings["validation_scenarios"] = selected_scenarios(options["seed"] + 100000, options["scenarios"],
        options["validation_episodes"], episode_steps=options["steps"], viewpoint_table=table)
    return settings


def run_study(settings: dict, output, *, runner) -> dict:
    """Search and qualify a teacher with one runner on independent case sets; retain resumable artifacts."""
    settings = validate_settings(settings)
    output = Path(output).expanduser().resolve()
    with run_lock(output, name="teacher_search.lock"):
        return _run_study(settings, output, runner=runner)


def _run_study(settings, output, *, runner):
    """Own proposals and receipts under one writer lock, including recovery after an interrupted tell."""
    backend = getattr(runner, "settings", {}).get("flight_backend", "process")
    execution = {"search_backend": backend, "validation_backend": backend}
    score = partial(compare_teacher_cost, attitude_lever_arm_m=attitude_lever_arm_m(settings["base_config"]["scene"]))
    baseline = {name: item["value"] for name, item in teacher_control_space(settings["base_config"]).items()}
    baseline.update(settings["initial_parameters"])
    source_hashes = {
        path.relative_to(PROJECT_ROOT).as_posix(): hashlib.sha256(path.read_bytes()).hexdigest()
        for package in ("autonomous", "interface", "launchers")
        for path in sorted((PROJECT_ROOT / package).rglob("*.py"))
    }
    profile_path = PROJECT_ROOT / "interface/group1/group1_scene/inspector_profile.json"
    source_hashes[profile_path.relative_to(PROJECT_ROOT).as_posix()] = hashlib.sha256(profile_path.read_bytes()).hexdigest()
    search = ParameterSearch(output / "search.json", settings["bounds"], baseline, budget=settings["budget"],
                            startup_trials=settings["startup_trials"], seed=settings["seed"],
                            experiment_identity={"settings": {key: value for key, value in settings.items()
                                if key != "timeout_seconds"}, "source_sha256": source_hashes, "execution": execution},
                            dependencies=TEACHER_SPEED_DEPENDENCIES, dependency_fractions=TEACHER_SPEED_FRACTIONS,
                            scene=settings["base_config"]["scene"],
                            batch_size=settings["search_batch_size"])
    atomic_json(output / "settings.json", settings)
    baseline_path = output / "baseline.json"
    baseline_failure = {
        "status": "baseline_unqualified", "teacher_exported": False,
        "reason": "The baseline did not meet the fixed requirements or has missing completion times. "
                  "Check coverage progress, maneuver results and episode budget before comparing parameters.",
    }
    baseline_receipt = json.loads(baseline_path.read_text(encoding="utf-8")) if baseline_path.is_file() else None
    if baseline_receipt and (baseline_receipt["parameters"] != baseline
                             or baseline_receipt["scenarios"] != settings["scenarios"]):
        raise ValueError("Baseline receipt no longer matches the frozen study")
    if baseline_receipt and search.state["trials"] and search.state["trials"][0]["result"] is not None:
        baseline_check = score(baseline_receipt["measurement"], baseline_receipt["measurement"])
        if not baseline_check["feasible"]:
            rejected = {**baseline_failure, "search_result": baseline_check}
            atomic_json(output / "result.json", rejected)
            return rejected
    while batch := search.ask_batch(settings["search_batch_size"]):
        raise_if_stopping()
        resuming = bool(getattr(runner, "settings", {}).get("resume", False))
        attempts = [Path(trial["attempts"][-1]["directory"]) if resuming and trial["attempts"] else
                    output / f"trial_{trial['index']:04d}_attempt_{len(trial['attempts']) + 1:02d}" for trial in batch]
        for trial, attempt in zip(batch, attempts):
            search.record_attempt(trial["index"], directory=str(attempt))
        try:
            if batch[0]["index"] == 0 and baseline_receipt is not None:
                measurements = [baseline_receipt["measurement"]]
            elif len(batch) == 1:
                measurements = [runner.run(attempts[0], batch[0]["parameters"], settings["scenarios"])]
            else:
                measurements = runner.run_batch(
                    list(zip(attempts, [trial["parameters"] for trial in batch])), settings["scenarios"])
            if len(measurements) != len(batch):
                raise ValueError("Batch runner returned the wrong number of trial measurements")
            if batch[0]["index"] == 0 and baseline_receipt is None:
                baseline_receipt = {"parameters": baseline, "scenarios": settings["scenarios"],
                                    "measurement": measurements[0]}
                atomic_json(baseline_path, baseline_receipt)
            if baseline_receipt is None:
                raise ValueError("No measured baseline is available for this study")
            # Check every result before committing this batch to the optimizer.
            results = [score(measured, baseline_receipt["measurement"])
                       for measured in measurements]
        except BaseException as exc:
            for trial, attempt in zip(batch, attempts):
                search.record_attempt(trial["index"], directory=str(attempt), error=f"{type(exc).__name__}: {exc}")
            raise
        for trial, result in zip(batch, results):
            search.tell(trial["index"], result)
            print(f"Set {trial['index'] + 1}/{settings['budget']}: "
                  f"evaluation={result['evaluation_value']}, qualified={result['feasible']}", flush=True)
            if trial["index"] == 0 and not result["feasible"]:
                rejected = {**baseline_failure, "search_result": result}
                atomic_json(output / "result.json", rejected)
                return rejected
    if search.best() is None:  # best() also refreshes the optional parameter-importance analysis.
        result = {"status": "no_feasible_teacher", "teacher_exported": False,
                  "reason": "No measured candidate met every fixed constraint; review failures before collecting BC"}
        atomic_json(output / "result.json", result)
        return result
    candidates = search.ranked(VALIDATION_CANDIDATES)
    receipt = _validate_candidates(settings, output, runner, candidates, baseline, execution)
    base = receipt["baseline_measurement"]
    comparisons = [score(item["measurement"], base) for item in receipt["candidates"]]
    passed = [index for index, comparison in enumerate(comparisons) if comparison["feasible"]]
    # Select by validated score; when none qualifies, report the search leader's validation.
    chosen = max(passed, key=lambda index: candidate_rank(comparisons[index])) if passed else 0
    best = candidates[chosen]
    qualified = bool(passed)
    validation = {"parameters": best["parameters"], "execution": execution, "candidate": comparisons[chosen],
                  "baseline": score(base, base)}
    result = {"status": "validated_teacher" if qualified else "validation_failed", "teacher_exported": qualified,
              "best_trial": best["index"], "parameters": best["parameters"], "search_result": best["result"],
              "validation": validation,
              "validated_candidates": [
                  {"trial": trial["index"], "search_rank": rank,
                   "search_evaluation": trial["result"].get("evaluation_value"),
                   "validation_evaluation": comparison.get("evaluation_value"), "feasible": comparison["feasible"]}
                  for rank, (trial, comparison) in enumerate(zip(candidates, comparisons), 1)],
              "selection_rule": (f"Lowest validated teacher score S among the feasible top {VALIDATION_CANDIDATES} "
                                 "search candidates; S = mean over families of 0.5 time ratio + 0.5 estimated "
                                 "impulse ratio"),
              "claim": "Best validated feasible search candidate; not a global optimum or hardware certification"}
    if qualified:
        atomic_json(output / "teacher_run_config.json", settings["base_config"])
        # Later stages read only the exported parameters; the plan keeps the held-out cases they were validated on.
        atomic_json(output / "teacher_experiment.json", validate_experiment({
            "schema": EXPERIMENT_SCHEMA, "parameters": best["parameters"], "scenarios": settings["validation_scenarios"],
        }))
        atomic_json(output / "acceptance_limits.json", settings["limits"])
    atomic_json(output / "result.json", result)
    return result


def _validate_candidates(settings, output, runner, candidates, baseline, execution):
    """Fly the baseline, then each top search candidate, on the held-out cases; persist after every policy.

    Explicit resume reuses the current attempt's case receipts. An ordinary retry starts a new attempt
    directory for the policies that are still unmeasured; measured policies are never flown again.
    """
    path = output / "validation.json"
    plan = {"schema": VALIDATION_SCHEMA, "execution": execution, "baseline_parameters": baseline,
            "candidates": [{"trial": trial["index"], "parameters": trial["parameters"]} for trial in candidates]}
    receipt = json.loads(path.read_text(encoding="utf-8")) if path.is_file() else None
    if receipt is None:
        receipt = {**plan, "baseline_measurement": None,
                   "candidates": [{**item, "measurement": None} for item in plan["candidates"]]}
    elif (receipt.get("schema") != VALIDATION_SCHEMA
          or any(receipt.get(key) != plan[key] for key in ("execution", "baseline_parameters"))
          or [{"trial": item["trial"], "parameters": item["parameters"]} for item in receipt["candidates"]]
          != plan["candidates"]):
        raise ValueError("Validation receipt no longer matches the selected candidates; use a new study directory")
    attempts = [int(match.group(1)) for item in output.glob("validation_*")
                if (match := re.fullmatch(r"validation_.+_(\d{2})", item.name))]
    resuming = bool(getattr(runner, "settings", {}).get("resume", False))
    attempt = max(attempts, default=1) if resuming else max(attempts, default=0) + 1
    scenarios = settings["validation_scenarios"]
    if receipt["baseline_measurement"] is None:
        raise_if_stopping()
        receipt["baseline_measurement"] = runner.run(
            output / f"validation_baseline_{attempt:02d}", baseline, scenarios)
        atomic_json(path, receipt)
    for item in receipt["candidates"]:
        if item["measurement"] is None:
            raise_if_stopping()
            # The search baseline is trial 0; its held-out flights are the baseline measurement above.
            item["measurement"] = (receipt["baseline_measurement"] if item["trial"] == 0 else runner.run(
                output / f"validation_trial_{item['trial']:04d}_{attempt:02d}", item["parameters"], scenarios))
            atomic_json(path, receipt)
    return receipt


def create_sampler(optuna, startup_trials, seed, *, batch_size=1):
    """Create constrained TPE; objective and feasibility come from measured flight results."""
    def constraints(trial):
        """Return recorded signed flight margins to the sampler; unmeasured trials stay infeasible."""
        return trial.user_attrs.get("constraints", [1.0])

    return optuna.samplers.TPESampler(seed=seed, n_startup_trials=startup_trials, constraints_func=constraints,
                                     constant_liar=batch_size > 1)


class ParameterSearch:
    """Ask/tell wrapper retaining the Dashboard receipt and an Optuna SQLite study beside it.

    Only one worker owns this teacher study. Native failures leave the same proposal pending for an explicit
    resume; they never become invented unsafe-flight measurements. Stored source/config identities are frozen.
    """

    def __init__(self, path, bounds, baseline, *, budget=24, startup_trials=None, seed=20260904,
                 experiment_identity=None, dependencies=None, dependency_fractions=None, scene="simple",
                 batch_size=1):
        """Open an identical study or create a fresh one with the current controller as its first trial."""
        if startup_trials is None:
            startup_trials = initial_exploration_sets(budget)
        if (type(budget) is not int or budget < 1 or type(startup_trials) is not int
                or not 1 <= startup_trials <= budget):
            raise ValueError("Initial exploration must fit within the positive set budget")
        if type(batch_size) is not int or not 1 <= batch_size <= 8:
            raise ValueError("batch_size must be an integer from 1 to 8")
        self.batch_size = batch_size
        dependencies = {} if dependencies is None else dict(dependencies)
        # A dependent value may use at most this fraction of its sampled parent (1 when not listed).
        fractions = {} if dependency_fractions is None else dict(dependency_fractions)
        if set(fractions) - set(dependencies) or any(
                isinstance(value, bool) or not isinstance(value, (int, float)) or not 0 < value <= 1
                for value in fractions.values()):
            raise ValueError("Dependency fractions need a listed dependency and a value in (0, 1]")
        if not bounds or set(bounds) != set(baseline):
            raise ValueError("Baseline must name every searched parameter exactly once")
        if any(name not in bounds or parent not in bounds or name == parent
               or parent in dependencies for name, parent in dependencies.items()):
            raise ValueError("Speed dependencies need independent searched ceiling parameters")
        baseline = {name: snap_control_value(name, value, scene=scene) for name, value in baseline.items()}
        for name, interval in bounds.items():
            if (len(interval) != 2 or not all(math.isfinite(x) for x in interval)
                    or interval[0] > interval[1] or not interval[0] <= baseline[name] <= interval[1]):
                raise ValueError(f"Invalid search interval for {name}")
            if name in CONTROL_GRIDS and any(
                not math.isclose(value, snap_control_value(name, value, scene=scene), rel_tol=1e-10, abs_tol=1e-12)
                for value in interval
            ):
                raise ValueError(f"{name} bounds must align with the control grid")
        for name, parent in dependencies.items():
            fraction = fractions.get(name, 1.0)
            if (bounds[name][0] > speed_ceiling(name, bounds[parent][0], fraction, scene)
                    or baseline[name] > speed_ceiling(name, baseline[parent], fraction, scene)):
                raise ValueError("Target speed must fit every selected speed ceiling")
        self.path = Path(path).expanduser().resolve()
        self.path.parent.mkdir(parents=True, exist_ok=True)
        settings = {"bounds": bounds, "baseline": baseline, "budget": budget, "startup_trials": startup_trials,
                    "seed": seed, "sampler": "tpe", "experiment": experiment_identity or {},
                    "resolution": {name: dict(control_grid(name, scene=scene))
                                   for name in bounds if name in CONTROL_GRIDS}}
        if batch_size > 1:
            settings["batch_size"] = batch_size
        if dependencies or scene != "simple":
            settings.update(dependencies=dependencies, scene=scene)
        if fractions:
            settings["dependency_fractions"] = fractions
        fingerprint = hashlib.sha256(json.dumps(settings, sort_keys=True, allow_nan=False).encode()).hexdigest()
        fresh = not self.path.exists()
        if fresh:
            self.state = {"schema": "jwst-optuna-search-v1", "fingerprint": fingerprint,
                          "settings": settings, "trials": [], "importance": {}}
        else:
            self.state = json.loads(self.path.read_text(encoding="utf-8"))
            if self.state.get("fingerprint") != fingerprint or self.state.get("schema") != "jwst-optuna-search-v1":
                raise ValueError("Study configuration changed; use a new output directory")
        self.optuna = require_optuna()
        self.study = self.optuna.create_study(
            study_name="teacher", storage="sqlite:///" + self.path.with_suffix(".sqlite3").as_posix(),
            direction="maximize", load_if_exists=True,
            sampler=create_sampler(self.optuna, startup_trials, seed, batch_size=batch_size),
        )
        stored = self.study.user_attrs.get("fingerprint")
        if stored not in (None, fingerprint):
            raise ValueError("Study configuration changed in the Optuna database")
        self.study.set_user_attr("fingerprint", fingerprint)
        if not self.study.trials:
            self.study.enqueue_trial({name: round(value * CONTROL_GRIDS[name]["scale"], 12)
                                      if name in CONTROL_GRIDS else value for name, value in baseline.items()})
        self._save()

    def ask(self):
        """Return one proposal, retaining the sequential API for existing callers."""
        batch = self.ask_batch(1)
        return batch[0] if batch else None

    def ask_batch(self, size):
        """Persist a bounded batch; recover unfinished proposals before sampling more.

        Baseline is always measured alone. Only this coordinator writes Optuna and JSON;
        physical workers never update the study. A crash retains the exact pending parameters.
        """
        if type(size) is not int or not 1 <= size <= self.batch_size:
            raise ValueError("Requested batch exceeds this study's configured batch size")
        for pending in self.state["trials"]:
            if pending["result"] is None:
                frozen = next(t for t in self.study.trials if t.number == pending["number"])
                measured = frozen.user_attrs.get("measured_result")
                if measured is not None:
                    self.tell(pending["index"], measured)
        pending = [trial for trial in self.state["trials"] if trial["result"] is None]
        if pending:
            return deepcopy(pending[:size])
        count = min(size, self.state["settings"]["budget"] - len(self.state["trials"]))
        if not self.state["trials"]:
            count = min(count, 1)
        return [self._propose() for _ in range(count)]

    def _propose(self):
        """Sample or recover one unregistered Optuna proposal, then durably publish its identity."""
        trials, settings = self.state["trials"], self.state["settings"]
        known = {trial["number"] for trial in trials}
        running = [t for t in self.study.trials
                   if t.state == self.optuna.trial.TrialState.RUNNING and t.number not in known]
        live = self.optuna.trial.Trial(self.study, running[0]._trial_id) if running else self.study.ask()
        space = {name: {"kind": "float", "low": interval[0], "high": interval[1]}
                 for name, interval in sorted(settings["bounds"].items())}
        dependencies = settings.get("dependencies", {})
        fractions = settings.get("dependency_fractions", {})
        parameters = {}
        # Sample ceilings first, then construct legal conditional target-speed ranges on the same grid.
        parents = sorted(set(dependencies.values()))
        order = parents + [name for name in space if name not in parents]
        for name in order:
            item = dict(space[name])
            if name in dependencies:
                item["high"] = min(item["high"], speed_ceiling(name, parameters[dependencies[name]],
                                                               fractions.get(name, 1.0),
                                                               settings.get("scene", "simple")))
            parameters.update(suggest_parameters(live, {name: item}, resolution=settings.get("resolution")))
        trial = {"index": len(trials), "number": live.number, "parameters": parameters,
                 "method": ("baseline" if not trials else "random" if len(trials) < settings["startup_trials"]
                            else "optuna_" + settings["sampler"]),
                 "result": None, "attempts": []}
        trials.append(trial)
        self._save()
        return json.loads(json.dumps(trial))

    def record_attempt(self, index, *, directory, error=None):
        """Retain a native attempt separately from scientific results."""
        trial = self.state["trials"][index]
        if trial["result"] is not None:
            raise ValueError("Cannot add attempts to a finished trial")
        attempt = {"directory": directory, "error": error}
        if trial["attempts"] and trial["attempts"][-1]["directory"] == directory:
            trial["attempts"][-1] = attempt
        else:
            trial["attempts"].append(attempt)
        self._save()

    def tell(self, index, result):
        """Record a measured objective and all signed constraint margins, then update the sampler."""
        trial = self.state["trials"][index]
        if trial["result"] is not None:
            raise ValueError("Result must correspond to the pending trial")
        constraints = result.get("constraints")
        if not isinstance(constraints, dict) or not constraints:
            raise ValueError("A measured result needs explicit constraints")
        values = [result.get("objective"), *constraints.values()]
        if any(type(v) not in (float, int) or not math.isfinite(v) for v in values):
            raise ValueError("Objective and constraints must be finite numbers")
        previous = [t["result"] for t in self.state["trials"] if t["result"]]
        if previous and set(previous[0]["constraints"]) != set(constraints):
            raise ValueError("Constraint definitions changed within the study")
        result = json.loads(json.dumps(result, allow_nan=False))
        result["feasible"] = all(v <= 0 for v in constraints.values())
        frozen = next(t for t in self.study.trials if t.number == trial["number"])
        if frozen.state == self.optuna.trial.TrialState.RUNNING:
            live = self.optuna.trial.Trial(self.study, frozen._trial_id)
            live.set_user_attr("measured_result", result)
            live.set_user_attr("constraints", [constraints[k] for k in sorted(constraints)])
            self.study.tell(live, result["objective"])
        elif frozen.value != result["objective"]:
            raise ValueError("Recovered Optuna result does not match measured flight")
        trial["result"] = result
        self._save()

    def best(self):
        """Select an actually feasible measurement; predicted performance never qualifies a teacher."""
        feasible = [t for t in self.state["trials"] if t["result"] and t["result"]["feasible"]]
        if len(self.study.trials) >= 8:
            try:
                self.state["importance"] = self.optuna.importance.get_param_importances(
                    self.study, evaluator=self.optuna.importance.FanovaImportanceEvaluator(seed=0))
                self.state.pop("importance_error", None)
            except (ImportError, ValueError, RuntimeError) as exc:
                # Parameter importance is optional analysis, not a qualification condition.
                # Optuna's fANOVA extra may be absent from an otherwise valid Isaac environment.
                self.state["importance"] = {}
                self.state["importance_error"] = str(exc)
            self._save()
        return max(feasible, key=lambda t: candidate_rank(t["result"])) if feasible else None

    def ranked(self, limit):
        """Return up to `limit` measured feasible trials in selection order (the first equals best())."""
        feasible = [t for t in self.state["trials"] if t["result"] and t["result"]["feasible"]]
        return deepcopy(sorted(feasible, key=lambda t: candidate_rank(t["result"]), reverse=True)[:limit])

    def _save(self):
        """Publish a complete JSON progress receipt atomically."""
        atomic_json(self.path, self.state, nonfinite="error")
