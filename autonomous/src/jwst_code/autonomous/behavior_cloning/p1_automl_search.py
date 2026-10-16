"""Search and qualify Scripted teacher parameters with measured native flights and constrained TPE.

The caller supplies the native flight runner. This module owns teacher search and ranking only;
shared cases, physical execution and flight measurements remain separate.
"""
from __future__ import annotations

from copy import deepcopy
from dataclasses import asdict
import hashlib
import json
import math
from pathlib import Path

from autonomous.behavior_cloning.flight_evaluation import candidate_rank, compare_flight_times, AcceptanceLimits
from autonomous.behavior_cloning.flight_cases import (
    EXPERIMENT_SCHEMA,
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
from interface.run_config import VERSION as RUN_CONFIG_SCHEMA, mission_config, validate_config
from interface.group1.group1_inspector import PHYSICS_PROFILE


PROJECT_ROOT = Path(__file__).resolve().parents[2]
SETTINGS_SCHEMA = "jwst-scripted-tuning-v8"
SETTINGS_FIELDS = frozenset({
    "schema", "base_config", "actuator_assumption", "physical_profile", "bounds", "limits",
    "budget", "startup_trials", "seed", "initial_parameters", "scenarios", "validation_scenarios",
    "timeout_seconds", "search_batch_size",
})
SIMPLE_PHYSICS_PROFILE = "simple-isotropic-v1"


TEACHER_SPEED_DEPENDENCIES = {
    name: "velocity_limit_mps" for name in ("approach_speed_mps", "orbit_speed_mps", "abort_speed_mps")
}


def teacher_control_space(config, overrides=None):
    """Validate searched teacher speeds against their shared, sampled safety ceiling."""
    space = control_space(config, overrides)
    ceiling = space["velocity_limit_mps"]
    for name in TEACHER_SPEED_DEPENDENCIES:
        if space[name]["value"] > ceiling["value"]:
            raise ValueError(f"{name} starting value must not exceed the starting speed limit")
        if space[name]["low"] > ceiling["low"]:
            raise ValueError(f"{name} lower search bound must not exceed the speed-limit lower bound")
    return space


def example_settings(*, scene="group1", seed=20260904) -> dict:
    """Build a teacher search with scene-specific speed, ideal force and torque ranges."""
    config = validate_config({"scene": scene, "controller": "scripted", "stream": False,
                              "capture": {"enabled": False}, "seed": seed, "episodes": 4,
                              "episode_length_steps": 12000})
    space = teacher_control_space(config)
    return {
        "schema": SETTINGS_SCHEMA, "base_config": config,
        "actuator_assumption": "Ideal independent world-axis force and torque; no nozzle or fuel constraints",
        "physical_profile": PHYSICS_PROFILE if scene == "group1" else SIMPLE_PHYSICS_PROFILE,
        "bounds": {name: [item["low"], item["high"]] for name, item in space.items()},
        "limits": asdict(AcceptanceLimits.for_mission(mission_config(FreeFlyerConfig(), config))),
        "budget": 24, "startup_trials": initial_exploration_sets(24), "seed": seed,
        "initial_parameters": {},
        "scenarios": scenario_suite(seed, episode_steps=12000),
        "validation_scenarios": scenario_suite(seed + 100000, repetitions=2, episode_steps=12000),
        "timeout_seconds": 7200, "search_batch_size": 1,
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
    training_seeds = {scenario["seed"] for scenario in settings["scenarios"]}
    if training_seeds & {scenario["seed"] for scenario in settings["validation_scenarios"]}:
        raise ValueError("Validation initial-state seeds must be disjoint from tuning seeds")
    return settings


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
    settings["scenarios"] = selected_scenarios(options["seed"], options["scenarios"], len(options["scenarios"]),
                                               episode_steps=options["steps"])
    settings["validation_scenarios"] = selected_scenarios(
        options["seed"] + 100000, options["scenarios"], options["validation_episodes"], episode_steps=options["steps"])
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
                            dependencies=TEACHER_SPEED_DEPENDENCIES, scene=settings["base_config"]["scene"],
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
        baseline_check = compare_flight_times(baseline_receipt["measurement"], baseline_receipt["measurement"])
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
            results = [compare_flight_times(measured, baseline_receipt["measurement"])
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
    best = search.best()
    if best is None:
        result = {"status": "no_feasible_teacher", "teacher_exported": False,
                  "reason": "No measured candidate met every fixed constraint; review failures before collecting BC"}
        atomic_json(output / "result.json", result)
        return result
    best = deepcopy(best)
    validation_path = output / "validation.json"
    if validation_path.exists():
        validation = json.loads(validation_path.read_text(encoding="utf-8"))
        if validation["parameters"] != best["parameters"] or validation.get("execution") != execution:
            raise ValueError("Validation receipt no longer matches the selected teacher")
    else:
        # Explicit resume retains valid case receipts from the current attempt. Ordinary independent
        # retries retain their previous directories and start a new attempt as before.
        prior_attempts = len(list(output.glob("validation_candidate_*")))
        resuming = bool(getattr(runner, "settings", {}).get("resume", False))
        attempt = max(1, prior_attempts) if resuming else prior_attempts + 1
        raise_if_stopping()
        measured = runner.run(output / f"validation_candidate_{attempt:02d}", best["parameters"],
                              settings["validation_scenarios"])
        baseline_measured = measured
        if best["index"] != 0:
            baseline_measured = runner.run(output / f"validation_baseline_{attempt:02d}", baseline,
                                            settings["validation_scenarios"])
        validation = {"parameters": best["parameters"], "execution": execution,
                      "candidate": compare_flight_times(measured, baseline_measured),
                      "baseline": compare_flight_times(baseline_measured, baseline_measured)}
        atomic_json(validation_path, validation)
    qualified = validation["candidate"]["feasible"]
    result = {"status": "validated_teacher" if qualified else "validation_failed", "teacher_exported": qualified,
              "best_trial": best["index"], "parameters": best["parameters"], "search_result": best["result"],
              "validation": validation,
              "claim": "Best observed feasible search candidate; not a global optimum or hardware certification"}
    if qualified:
        atomic_json(output / "teacher_run_config.json", settings["base_config"])
        for name, seed_offset, repetitions in (("teacher_experiment.json", 200000, 3),
                                               ("evaluation_experiment.json", 300000, 2)):
            atomic_json(output / name, validate_experiment({
                "schema": EXPERIMENT_SCHEMA, "parameters": best["parameters"],
                "scenarios": scenario_suite(settings["seed"] + seed_offset, repetitions=repetitions),
            }))
        atomic_json(output / "acceptance_limits.json", settings["limits"])
    atomic_json(output / "result.json", result)
    return result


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
                 experiment_identity=None, dependencies=None, scene="simple", batch_size=1):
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
            parent_low = bounds[parent][0]
            if bounds[name][0] > parent_low or baseline[name] > baseline[parent]:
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
        parameters = {}
        # Sample ceilings first, then construct legal conditional target-speed ranges on the same grid.
        parents = sorted(set(dependencies.values()))
        order = parents + [name for name in space if name not in parents]
        for name in order:
            item = dict(space[name])
            if name in dependencies:
                item["high"] = snap_control_value(
                    name, min(item["high"], parameters[dependencies[name]]), direction="lower",
                    scene=settings.get("scene", "simple"),
                )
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

    def _save(self):
        """Publish a complete JSON progress receipt atomically."""
        atomic_json(self.path, self.state, nonfinite="error")
