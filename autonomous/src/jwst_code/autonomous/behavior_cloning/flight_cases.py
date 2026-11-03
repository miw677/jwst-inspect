"""Validate repeatable flight experiments and schedule maneuvers through the existing core API.

This module owns experiment configuration and command timing, not flight dynamics or phase transitions.
The same plans are used for parameter trials, Scripted demonstrations and held-out BC evaluation.
Families: nominal (Total inspection only), maneuvers (Hover and Abort / Return requests, including planned
interrupts) and viewpoint (exported view goals flown on GPU batches; a minority keep Total coverage and fly 1-2
goals inside it). Read in order: constants, budget policy, plan validation, plan generators, episode counts,
the scalar (process) scheduler, the batch (GPU) scheduler.
"""
from __future__ import annotations

from copy import deepcopy
import json
import math
from pathlib import Path
import random

from autonomous.environment.definitions import (
    MANEUVER_EVENT_FIELDS, MAX_EPISODE_STEPS, PHASE_NAMES, VIEWPOINT_EVENT_FIELDS, MissionPhase,
)
from autonomous.environment.segment_nbv_planner import NEARBY_SHELL_ANGLE_DEG
from autonomous.environment.task_rules import FLIGHT_COMMAND_PHASES
from autonomous.behavior_cloning.flight_evaluation import AcceptanceLimits
from autonomous.environment.parameter_settings import CONTROL_PARAMETERS, PARAMETER_NAMES


EXPERIMENT_SCHEMA = "jwst-flight-experiment-v1"
SCENARIO_FAMILIES = ("nominal", "maneuvers", "viewpoint")
# Codes 0-3 keep their recorded meaning; viewpoint goals and their release are batch-only (BatchScenarioScheduler).
SCENARIO_COMMANDS = ("hover", "continue_inspection", "abort", "return_to_inspect", "viewpoint", "resume_total")
# Phases a plan may issue each command in; close_up and inspection_task are never scheduled.
SCHEDULED_COMMAND_PHASES = {
    **{name: FLIGHT_COMMAND_PHASES[name] for name in SCENARIO_COMMANDS[:4]},
    "viewpoint": (MissionPhase.INSPECT, MissionPhase.HOVER), "resume_total": (MissionPhase.INSPECT, MissionPhase.HOVER),
}
CYCLE_NAMES = (None, "hover", "abort_return")
# The budget-compensated cycle a command starts; an Abort from Hover turns the open hover cycle into abort_return.
COMMAND_CYCLES = {"hover": "hover", "abort": "abort_return"}
CYCLE_COMPLETED_EVENTS = {"hover": "hover_inspect_completed_event", "abort_return": "return_completed_event"}
SCHEDULE_EVENT_FIELDS = MANEUVER_EVENT_FIELDS + VIEWPOINT_EVENT_FIELDS
BUDGET_FAILURES = (None, "maneuver_timeout", "failed_maneuver", "episode_hard_cap", "viewpoint_timeout")
STABILITY_VIOLATIONS = (
    "keepout_violation", "corridor_violation", "velocity_violation", "angular_velocity_violation", "outside_range",
)
# Exported viewpoint goals, resolved on device at issue time from the scene's viewpoint table (shell arc in metres).
VIEWPOINT_KINDS = ("table", "band", "neighbour")
NEAR_ARC_M, FAR_ARC_M = (2.0, 12.0), (15.0, 40.0)
NEIGHBOUR_DEG = (10, NEARBY_SHELL_ANGLE_DEG)   # the planner's nearby shell cones, with its six azimuths
NEIGHBOUR_AZIMUTHS_DEG = tuple(range(0, 360, 60))
# Every fourth viewpoint case keeps Total coverage and flies 1-2 goals inside it ("mixed").
MIXED_VIEWPOINT_EVERY = 4
# Planned maneuver cycles: how a cycle started by Hover ends, or an Abort from Inspect. Abort-ending cycles may
# stay in the outer orbit before Return. Collection cycles one special per case through MANEUVER_SPECIALS.
MANEUVER_CYCLES = ("hover", "early_continue", "interrupted_abort", "settled_abort", "abort")
MANEUVER_SPECIALS = ("early_continue", "interrupted_abort", "settled_abort", "outer_stay")
# Per-stage family weights of new requests (1 when absent); counts move in steps of the weight sum.
FAMILY_EPISODE_WEIGHTS = {"collect": {"viewpoint": 2}}
MAX_STAGE_EPISODES = 256
MANEUVER_BUDGET_MULTIPLIER = 3
# Qualified historical teachers may carry this old multiplier; new searches fix it in the run config.
HISTORICAL_PARAMETER_RANGES = {
    "safety_speed_fraction": (0.1, 1.0),
    "radial_gain_per_s": (0.05, 3.0), "velocity_gain_per_s": (0.05, 5.0),
    "attitude_gain_per_s2": (0.05, 5.0), "angular_velocity_gain_per_s": (0.05, 5.0),
    "approach_speed_mps": (0.001, 1.0), "orbit_speed_mps": (0.001, 1.0), "abort_speed_mps": (0.001, 1.0),
    "velocity_limit_mps": (0.05, 1.0), "angular_velocity_limit_radps": (math.radians(1), math.radians(20)),
    "nbv_travel_weight": (0.0, 1.0), "nbv_goal_tolerance_deg": (0.5, 15.0),
}


def max_case_steps(base_steps):
    """Bound actual flight work for one base budget, shared by scheduling, receipts and resource estimates."""
    actual_steps = base_steps * MANEUVER_BUDGET_MULTIPLIER
    return actual_steps.clamp(max=MAX_EPISODE_STEPS) if hasattr(actual_steps, "clamp") else min(
        actual_steps, MAX_EPISODE_STEPS)


def maneuver_cycle_limits(limits, dt_s):
    """Compile the one hover/retreat timing policy into control-step limits before flight execution."""
    return {"hover": max(1, math.ceil(
        (2 * limits.maximum_hover_settle_seconds + limits.hover_hold_seconds) / dt_s)),
        "abort_return": max(1, math.ceil(2 * limits.maximum_abort_seconds / dt_s))}


def cycle_stay_steps(commands):
    """Planned outer-orbit stay per command: an Abort's next Return delay, added to its cycle limit; else 0."""
    stays = []
    for index, command in enumerate(commands):
        following = next((item for item in commands[index + 1:] if item["command"] == "return_to_inspect"), None)
        stays.append(following["delay_steps"] if command["command"] == "abort" and following else 0)
    return stays


def maneuver_deadline(base_steps, maneuver_steps, in_cycle, total_steps, cycle_steps, cycle_limit, hard_cap):
    """Extend the base clock by real maneuver time, bounded by the cycle timeout and episode cap.

    Scalar and tensor arithmetic share this policy; the tensor kernel never reads a flight back to Python.
    """
    limit = base_steps + maneuver_steps + in_cycle
    if hasattr(limit, "clamp"):
        import torch

        remaining = (cycle_limit - cycle_steps).clamp_min(1)
        limit = torch.where(in_cycle, torch.minimum(limit, total_steps + remaining), limit)
        return torch.minimum(limit, hard_cap)
    if in_cycle:
        limit = min(limit, total_steps + max(1, cycle_limit - cycle_steps))
    return min(limit, hard_cap)


def command_ready(phase_matches, event_ready, clock_step, trigger_step, stable_required, stable_seconds, limits):
    """Apply identical command eligibility to Python booleans and per-flight tensor masks."""
    return (phase_matches & event_ready & (clock_step + 1 >= trigger_step)
            & ((stable_required == 0) | (stable_seconds + 1e-8 >= limits.hover_hold_seconds)))


def hover_is_stable(hover_phase, position_error_m, speed_mps, violation, limits):
    """Use one stability definition for both schedulers' required hover hold time."""
    return (hover_phase & (position_error_m < limits.hover_position_tolerance_m)
            & (speed_mps < limits.hover_speed_tolerance_mps) & (violation == 0))


def maneuver_budget_status(base_steps, total_steps, maneuver_steps, hard_cap, active_cycle, failure_reason):
    """Build the shared externally recorded clocks without changing telemetry steps or physical time."""
    return {"mode": "actual_maneuver_time", "base_steps": base_steps,
            "base_steps_used": total_steps - maneuver_steps, "maneuver_steps": maneuver_steps,
            "actual_steps": total_steps, "hard_cap_steps": hard_cap, "active_cycle": active_cycle,
            "failure_reason": failure_reason}


def validate_experiment(raw: dict) -> dict:
    """Return an owned, strict experiment; reject unknown parameters, impossible commands and invalid seeds."""
    if not isinstance(raw, dict) or raw.get("schema") != EXPERIMENT_SCHEMA:
        raise ValueError(f"Expected {EXPERIMENT_SCHEMA}")
    unknown = set(raw) - {"schema", "parameters", "scenarios"}
    if unknown:
        raise ValueError(f"Unknown experiment fields: {sorted(unknown)}")
    plan = deepcopy(raw)
    parameters = plan.setdefault("parameters", {})
    if not isinstance(parameters, dict) or set(parameters) - (set(PARAMETER_NAMES) | HISTORICAL_PARAMETER_RANGES.keys()):
        raise ValueError("Only registered control, planning and actuator parameters may be overridden")
    for name, value in parameters.items():
        minimum, maximum = (HISTORICAL_PARAMETER_RANGES[name] if name in HISTORICAL_PARAMETER_RANGES
                            else CONTROL_PARAMETERS[name][3:5])
        if (type(value) not in (int, float) or not math.isfinite(value)
                or not minimum <= value <= maximum):
            raise ValueError(f"{name} must be finite and within its registered bounds")
    scenarios = plan.get("scenarios")
    if not isinstance(scenarios, list) or not scenarios:
        raise ValueError("An experiment needs at least one scenario")
    names = set()
    for scenario in scenarios:
        required = {"name", "seed", "commands"}
        if (not isinstance(scenario, dict) or not required <= set(scenario)
                or set(scenario) - required - {"collection", "episode_steps", "base_steps", "recovery_perturbation",
                                               "end_on_completion", "coverage_required", "viewpoint_table"}):
            raise ValueError("Each scenario requires name, seed and commands with supported collection metadata")
        if "collection" in scenario and scenario["collection"] is not True:
            raise ValueError("collection must explicitly be true")
        # Pure viewpoint cases are judged without the Total coverage requirement; every other case keeps it.
        if "coverage_required" in scenario and scenario["coverage_required"] is not False:
            raise ValueError("coverage_required may only be given as false")
        # Goals resolve from the scene's table at issue time; a shortened profile copy may keep the identity.
        if (_flies_viewpoints(scenario) or "viewpoint_table" in scenario) and not _is_sha256(
                scenario.get("viewpoint_table")):
            raise ValueError("Cases with viewpoint goals carry their table's viewpoint_table sha256")
        # Stage 1 search cases may stop once the whole task is complete; every other case flies its budget.
        if "end_on_completion" in scenario and (scenario["end_on_completion"] is not True
                                                or "base_steps" not in scenario or scenario.get("collection")):
            raise ValueError("end_on_completion must be true and is only valid for base-budget assessment cases")
        if "base_steps" in scenario:
            if type(scenario["base_steps"]) is not int or not 4 <= scenario["base_steps"] <= MAX_EPISODE_STEPS:
                raise ValueError(f"base_steps must be an integer in [4, {MAX_EPISODE_STEPS}]")
            if "episode_steps" in scenario:
                raise ValueError("Use a base budget or a historical fixed budget, not both")
        elif scenario.get("collection"):
            if (type(scenario.get("episode_steps")) is not int
                    or not 100 <= scenario["episode_steps"] <= MAX_EPISODE_STEPS):
                raise ValueError("Collection scenarios need a bounded episode_steps budget")
        elif "episode_steps" in scenario:
            raise ValueError("Only collection scenarios may carry an adaptive episode budget")
        recovery = scenario.get("recovery_perturbation")
        if recovery is not None:
            if (not scenario.get("collection") or not isinstance(recovery, dict)
                    or set(recovery) != {"enabled", "seed"} or type(recovery["enabled"]) is not bool
                    or type(recovery["seed"]) is not int or not 0 <= recovery["seed"] <= 2147483647):
                raise ValueError("Recovery perturbations require a collection case, boolean mode and valid seed")
        name = scenario["name"]
        if not isinstance(name, str) or not name.strip() or name in names:
            raise ValueError("Scenario names must be nonempty and unique")
        names.add(name)
        if type(scenario["seed"]) is not int or not 0 <= scenario["seed"] <= 2147483647:
            raise ValueError("Scenario seed must be an integer in [0, 2147483647]")
        if not isinstance(scenario["commands"], list):
            raise ValueError("Scenario commands must be a list")
        for command in scenario["commands"]:
            if not isinstance(command, dict) or set(command) - {
                "command", "phase", "delay_steps", "after_event", "trigger_step", "stable_hover", "interrupt",
                "parameters", "reserve_steps", "cumulative_delay",
            }:
                raise ValueError("Invalid scheduled command fields")
            if not {"command", "phase", "delay_steps"} <= set(command):
                raise ValueError("Scheduled commands require command, phase and delay_steps")
            if not isinstance(command["command"], str) or not isinstance(command["phase"], str):
                raise ValueError("Scheduled command and phase must be names")
            allowed = {PHASE_NAMES[phase] for phase in SCHEDULED_COMMAND_PHASES.get(command["command"], ())}
            if command["phase"] not in allowed:
                raise ValueError(f"Command is not legal in its requested phase: {command}")
            if type(command["delay_steps"]) is not int or command["delay_steps"] < 0:
                raise ValueError("delay_steps must be a nonnegative integer")
            if "trigger_step" in command and (type(command["trigger_step"]) is not int
                                              or command["trigger_step"] < 1):
                raise ValueError("trigger_step must be a positive episode step")
            if "stable_hover" in command and (type(command["stable_hover"]) is not bool
                                               or command["phase"] != "hover"):
                raise ValueError("stable_hover is only valid for commands issued in Hover")
            # An interrupt may replace a Hover that has not settled; once settled, it waits for the stable hold.
            if "interrupt" in command and (command["interrupt"] is not True or command.get("stable_hover")
                                           or command["phase"] != "hover"
                                           or command["command"] not in ("continue_inspection", "abort")):
                raise ValueError("interrupt is only valid as true for Continue or Abort issued in Hover")
            if ("parameters" in command) != (command["command"] == "viewpoint"):
                raise ValueError("Viewpoint goals, and only those, carry parameters")
            if command["command"] == "viewpoint":
                _validate_viewpoint_parameters(command["parameters"])
            if command.get("after_event") not in (None, *SCHEDULE_EVENT_FIELDS):
                raise ValueError("after_event must name a recorded maneuver or viewpoint event")
            if "reserve_steps" in command or "cumulative_delay" in command:
                if not scenario.get("collection") or "episode_steps" not in scenario or command["phase"] != "inspect":
                    raise ValueError("Adaptive reserve/gap fields are only allowed for collection starts")
                if (type(command.get("reserve_steps")) is not int or command["reserve_steps"] < 1
                        or command.get("cumulative_delay") is not True):
                    raise ValueError("Collection starts need positive reserve_steps and cumulative_delay=true")
    return plan


def _validate_viewpoint_parameters(parameters):
    """One goal: a table entry, a shell-arc band drawn at issue time, or a neighbour cone; final marks the last."""
    if not isinstance(parameters, dict) or parameters.get("kind") not in VIEWPOINT_KINDS:
        raise ValueError(f"Viewpoint parameters need a kind in {VIEWPOINT_KINDS}")
    fields = {"table": {"target"}, "band": {"min_arc_m", "max_arc_m", "draw"},
              "neighbour": {"neighbour_deg", "azimuth_deg"}}[parameters["kind"]]
    if set(parameters) != {"kind", "final"} | fields or type(parameters["final"]) is not bool:
        raise ValueError(f"{parameters['kind']} viewpoint goals need exactly {sorted(fields)} and a boolean final")
    finite = {name: type(parameters[name]) in (int, float) and math.isfinite(parameters[name])
              for name in fields}
    if parameters["kind"] == "table" and (type(parameters["target"]) is not int or parameters["target"] < 0):
        raise ValueError("A table viewpoint target must be a nonnegative entry index")
    if parameters["kind"] == "band" and not (all(finite.values()) and 0 <= parameters["min_arc_m"]
                                             < parameters["max_arc_m"] and 0 <= parameters["draw"] < 1):
        raise ValueError("A viewpoint band needs 0 <= min_arc_m < max_arc_m and a draw in [0, 1)")
    if parameters["kind"] == "neighbour" and (parameters["neighbour_deg"] not in NEIGHBOUR_DEG
                                              or type(parameters["neighbour_deg"]) is not int
                                              or not finite["azimuth_deg"]):
        raise ValueError(f"A neighbour viewpoint needs neighbour_deg in {NEIGHBOUR_DEG} and a finite azimuth")


def _flies_viewpoints(scenario):
    """Whether a case issues viewpoint goals or their release, which only GPU batches fly."""
    return isinstance(scenario.get("commands"), list) and any(
        isinstance(command, dict) and command.get("command") in ("viewpoint", "resume_total")
        for command in scenario["commands"])


def _is_sha256(value):
    """A lowercase hexadecimal SHA-256 digest."""
    return isinstance(value, str) and len(value) == 64 and all(char in "0123456789abcdef" for char in value)


def viewpoint_table_sha256(table) -> str:
    """The table identity plans carry: a digest, Stage 1's {"scene_mode", "sha256"} or a loaded table."""
    digest = table.get("table_sha256", table.get("sha256")) if isinstance(table, dict) else table
    if not _is_sha256(digest):
        raise ValueError("Viewpoint cases need the scene's viewpoint table (a sha256 identity)")
    return digest


def load_experiment(path: str | Path) -> dict:
    """Load a UTF-8 plan without starting an engine or creating output."""
    return validate_experiment(json.loads(Path(path).read_text(encoding="utf-8")))


def mixed_viewpoint_count(viewpoint_cases: int) -> int:
    """Mixed cases among a request's viewpoint cases: every MIXED_VIEWPOINT_EVERY-th one (suite and collection)."""
    return viewpoint_cases // MIXED_VIEWPOINT_EVERY


def scenario_suite(seed: int = 20260904, *, repetitions: int = 1, episode_steps: int,
                   families=SCENARIO_FAMILIES, viewpoint_table=None, search: bool = False) -> list[dict]:
    """Build base-budget assessment cases: per repetition one case of each requested family, in family order.

    A case's seed and commands depend only on (seed, repetition, family), so the selected families never change
    another family's cases. Triggers count base steps, including Approach but excluding accepted maneuver cycles.
    Stage 1 search cases (search=True) fly one shape per family; held-out cases vary their maneuver special by
    repetition, and every MIXED_VIEWPOINT_EVERY-th viewpoint repetition keeps Total coverage (mixed).
    """
    if type(repetitions) is not int or repetitions < 1:
        raise ValueError("Scenario repetitions must be positive")
    if type(episode_steps) is not int or not 4 <= episode_steps <= MAX_EPISODE_STEPS:
        raise ValueError(f"Episode steps must be an integer in [4, {MAX_EPISODE_STEPS}]")
    families = _families(families, "assessment")
    table = viewpoint_table_sha256(viewpoint_table) if "viewpoint" in families else None
    scenarios = []
    for repeat in range(repetitions):
        for name in families:
            case_seed = seed + repeat * len(SCENARIO_FAMILIES) + SCENARIO_FAMILIES.index(name)
            rng = random.Random(case_seed)
            case = {"name": f"{name}_{repeat + 1}", "seed": case_seed, "commands": [], "base_steps": episode_steps}
            if name == "maneuvers":
                cycles = ([("early_continue", 0), ("settled_abort", rng.randint(100, 300))] if search
                          else maneuver_cycles(rng, MANEUVER_SPECIALS[repeat % len(MANEUVER_SPECIALS)]))
                case["commands"] = maneuver_commands(rng, episode_steps, cycles)
            elif name == "viewpoint":
                if not search and repeat % MIXED_VIEWPOINT_EVERY == MIXED_VIEWPOINT_EVERY - 1:
                    case["commands"] = mixed_viewpoint_commands(rng, episode_steps)
                else:
                    case["commands"] = (viewpoint_commands(rng, rng.randint(3, 4), far=rng.random() < .5,
                                                           final_hover=True, early_switch=False) if search
                                        else pure_viewpoint_commands(rng))
                    case["coverage_required"] = False
                case["viewpoint_table"] = table
            scenarios.append(case)
    return scenarios


def maneuver_cycles(rng, special):
    """1-2 Hover and 1-2 Abort cycles in random order; the first Hover or the last Abort carries the special."""
    if special not in MANEUVER_SPECIALS:
        raise ValueError(f"Choose a maneuver special in {MANEUVER_SPECIALS}")
    cycles = [["hover", 0] for _ in range(rng.randint(1, 2))] + [["abort", 0] for _ in range(rng.randint(1, 2))]
    if special == "outer_stay":
        cycles[-1][1] = rng.randint(100, 300)
    else:
        cycles[0][0] = special
    rng.shuffle(cycles)
    return [tuple(cycle) for cycle in cycles]


def maneuver_commands(rng, base_steps, cycles):
    """Commands of planned (kind, stay_steps) cycles at stratified base-clock steps, each after the previous ends.

    hover holds stably, then continues; early_continue continues 5-30 steps after the Hover request, which is an
    interrupt unless the brake has settled by then; interrupted_abort and settled_abort leave the Hover by Abort
    (an interrupt, or after the stable hold); abort starts from Inspect. Abort-ending cycles stay stay_steps in the
    outer orbit before Return. Every cycle leaves an inspection interval before, between and after it.
    """
    commands, prior_event = [], None
    for index, (kind, stay) in enumerate(cycles):
        if kind not in MANEUVER_CYCLES or type(stay) is not int or stay < 0:
            raise ValueError(f"Maneuver cycles are ({MANEUVER_CYCLES}, nonnegative stay steps)")
        trigger = int(base_steps * (index + rng.uniform(.4, .8)) / (len(cycles) + 1))
        start = {"command": "abort" if kind == "abort" else "hover", "phase": "inspect", "delay_steps": 0,
                 "trigger_step": max(1, trigger)}
        if prior_event:
            start["after_event"] = prior_event
        commands.append(start)
        if kind == "hover":
            commands.append({"command": "continue_inspection", "phase": "hover", "delay_steps": 0,
                             "after_event": "hover_completed_event", "stable_hover": True})
        elif kind in ("early_continue", "interrupted_abort"):
            commands.append({"command": "continue_inspection" if kind == "early_continue" else "abort",
                             "phase": "hover", "delay_steps": rng.randint(5, 30), "interrupt": True})
        elif kind == "settled_abort":
            commands.append({"command": "abort", "phase": "hover", "delay_steps": 0,
                             "after_event": "hover_completed_event", "stable_hover": True})
        retreats = kind in ("interrupted_abort", "settled_abort", "abort")
        if retreats:
            commands.append({"command": "return_to_inspect", "phase": "outer_orbit", "delay_steps": stay,
                             "after_event": "abort_completed_event"})
        prior_event = "return_completed_event" if retreats else "hover_inspect_completed_event"
    return commands


def pure_viewpoint_commands(rng):
    """A held-out or collected pure viewpoint case: 3-6 goals, each option drawn per case."""
    return viewpoint_commands(rng, rng.randint(3, 6), far=rng.random() < .5, final_hover=rng.random() < .5,
                              early_switch=rng.random() < .5)


def viewpoint_commands(rng, count, *, far, final_hover, early_switch):
    """count exported view goals from the first Inspect step; each next goal follows the previous completion.

    The first goal is a near shell-arc band. One later goal may be a far band (far), others near bands or
    neighbour cones, and one may replace its predecessor before completion (early_switch: shortly after its
    arrival, or after a fixed delay). When final_hover, the last goal is final: Hover follows its completion and
    resume_total leaves after the stable hold (Continue is refused there); otherwise resume_total follows it.
    """
    if type(count) is not int or count < 1:
        raise ValueError("A viewpoint case needs at least one goal")
    far_index = rng.randrange(1, count) if far and count > 1 else None
    switch_index = rng.randrange(1, count) if early_switch and count > 1 else None
    commands = []
    for index in range(count):
        if index == far_index:
            goal = _band_goal(rng, FAR_ARC_M)
        elif index and rng.random() < .5:
            goal = {"kind": "neighbour", "neighbour_deg": rng.choice(NEIGHBOUR_DEG),
                    "azimuth_deg": float(rng.choice(NEIGHBOUR_AZIMUTHS_DEG))}
        else:
            goal = _band_goal(rng, NEAR_ARC_M)
        command = {"command": "viewpoint", "phase": "inspect", "delay_steps": 0,
                   "parameters": {**goal, "final": bool(final_hover and index == count - 1)}}
        if index == switch_index:
            if rng.random() < .5:
                command.update(after_event="viewpoint_reached_event", delay_steps=rng.randint(0, 10))
            else:
                command["delay_steps"] = rng.randint(20, 100)
        elif index:
            command["after_event"] = "viewpoint_completed_event"
        commands.append(command)
    if final_hover:
        return commands + [
            {"command": "hover", "phase": "inspect", "delay_steps": 0, "after_event": "viewpoint_completed_event"},
            {"command": "resume_total", "phase": "hover", "delay_steps": 0, "after_event": "hover_completed_event",
             "stable_hover": True}]
    return commands + [{"command": "resume_total", "phase": "inspect", "delay_steps": 0,
                        "after_event": "viewpoint_completed_event"}]


def mixed_viewpoint_commands(rng, base_steps):
    """1-2 near goals inside Total cruise at stratified base-clock steps, each released after its completion."""
    count, commands = rng.randint(1, 2), []
    for index in range(count):
        trigger = int(base_steps * (index + rng.uniform(.4, .8)) / (count + 1))
        commands += [{"command": "viewpoint", "phase": "inspect", "delay_steps": 0, "trigger_step": max(1, trigger),
                      "parameters": {**_band_goal(rng, NEAR_ARC_M), "final": False}},
                     {"command": "resume_total", "phase": "inspect", "delay_steps": 0,
                      "after_event": "viewpoint_completed_event"}]
    return commands


def _band_goal(rng, arc_m):
    """A shell-arc band; the draw picks the entry, in table order, among those in the band at issue time."""
    return {"kind": "band", "min_arc_m": arc_m[0], "max_arc_m": arc_m[1], "draw": rng.random()}


def _families(names, purpose):
    """Distinct supported families of a request, in the shared family order."""
    if (not isinstance(names, (list, tuple)) or not names or any(not isinstance(name, str) for name in names)
            or len(set(names)) != len(names) or set(names) - set(SCENARIO_FAMILIES)):
        raise ValueError(f"Choose supported, distinct {purpose} scenario families")
    return [name for name in SCENARIO_FAMILIES if name in names]


def selected_scenarios(seed, names, count, *, episode_steps, viewpoint_table=None, search=False):
    """Balance requested families in suite order, sharing exactly the worker's case allocation."""
    families = _families(names, "assessment")
    if type(count) is not int or count < 1:
        raise ValueError("Assessment episode count must be positive")
    return scenario_suite(seed, repetitions=math.ceil(count / len(families)), episode_steps=episode_steps,
                          families=families, viewpoint_table=viewpoint_table, search=search)[:count]


def episode_count_plan(families, stage):
    """Describe weighted per-family episode counts for a new collection, DAgger or assessment request.

    Totals move in steps of the stage's weight sum (collection weights viewpoint twice); variants count the
    mixed viewpoint cases inside each total. Default counts belong to the caller's settings, not to this plan.
    """
    ordered = _families(families, "episode")
    if stage not in ("collect", "dagger", "validate"):
        raise ValueError("Episode counts apply to collect, dagger or validate")
    weights = {name: FAMILY_EPISODE_WEIGHTS.get(stage, {}).get(name, 1) for name in ordered}
    step = sum(weights.values())
    minimum = math.ceil(3 / step) * step if stage == "collect" else step
    allocations = {str(total): {name: total // step * weights[name] for name in ordered}
                   for total in range(minimum, MAX_STAGE_EPISODES // step * step + 1, step)}
    variants = ({total: {"viewpoint_mixed": mixed_viewpoint_count(allocation["viewpoint"])}
                 for total, allocation in allocations.items()} if "viewpoint" in ordered else {})
    return {"families": ordered, "scenario_count": len(ordered), "min": minimum,
            "max": MAX_STAGE_EPISODES // step * step, "step": step, "allocations": allocations, "variants": variants}


def validate_episode_count(count, families, stage):
    """Reject unbalanced new allocations without changing historical plans or silently rounding user values."""
    plan = episode_count_plan(families, stage)
    if type(count) is not int or str(count) not in plan["allocations"]:
        samples = ", ".join(list(plan["allocations"])[:4])
        weighted = [f"each {name} case counts as {weight}"
                    for name, weight in FAMILY_EPISODE_WEIGHTS.get(stage, {}).items() if name in plan["families"]]
        step = "; ".join(["the family weight sum", *weighted]) if weighted else "one case of each family"
        noun = "family" if plan["scenario_count"] == 1 else "families"
        raise ValueError(
            f"{stage} episodes for {plan['scenario_count']} {noun} ({', '.join(plan['families'])}) "
            f"must be an integer from {plan['min']} to {plan['max']} in steps of {plan['step']} "
            f"({step}; for example {samples}); received {count!r}"
        )
    return count


class ScenarioScheduler:
    """Issue eligible requests at control boundaries; retain evidence when a planned command never executes."""

    def __init__(self, plan: dict, limits: AcceptanceLimits | None = None):
        """Own a validated plan and episode-local schedule state."""
        self.plan = validate_experiment(plan)
        self.limits = limits or AcceptanceLimits()
        self.results = []
        self.current = None

    def begin_episode(self, episode: int) -> None:
        """Reset dwell and event history for the requested one-based episode."""
        self.current = self.plan["scenarios"][episode - 1]
        self.index, self.dwell = 0, 0
        self.skipped = []
        self.events, self.executed = set(), []
        self.hover_stable_seconds = 0.0
        self.base_steps = self.current.get("base_steps")
        self.total_steps = self.maneuver_steps = 0
        self.active_cycle = None
        self.cycle_steps = 0
        self.stays, self.cycle_stay = cycle_stay_steps(self.current["commands"]), 0
        self.failure_reason = None
        self.hard_cap = max_case_steps(self.base_steps) if self.base_steps else None
        self.cycle_limit = 1
        self._applied_deadline = None
        self.task_completed = False

    @property
    def end_reason(self) -> str | None:
        """Why the case ended early: a budget failure, or task completion for an end_on_completion case."""
        return self.failure_reason or ("task_complete" if self.task_completed else None)

    def before_step(self, environment, step: int) -> None:
        """Schedule commands on the base clock and extend the physical deadline only for an active cycle."""
        self._issue_command(environment, step)
        if self.base_steps is not None:
            if self.active_cycle is not None:
                self.cycle_limit = (maneuver_cycle_limits(self.limits, environment.step_dt)[self.active_cycle]
                                    + self.cycle_stay)
            limit = maneuver_deadline(self.base_steps, self.maneuver_steps, self.active_cycle is not None,
                                      step, self.cycle_steps, self.cycle_limit, self.hard_cap)
            if limit != self._applied_deadline:
                environment.set_episode_step_limit(limit)
                self._applied_deadline = limit

    def _issue_command(self, environment, step: int) -> None:
        """Issue one legal command; leave unsupported or unexecuted requests visible in the receipt."""
        commands = self.current["commands"]
        if self.index == len(commands):
            return
        request = commands[self.index]
        if ("reserve_steps" in request
                and self.current["episode_steps"] - step < request["reserve_steps"]):
            self.skipped = [{"command": item["command"], "reason": "insufficient_remaining_budget"}
                            for item in commands[self.index:]]
            self.index = len(commands)
            return
        clock_step = step - self.maneuver_steps if self.base_steps is not None else step
        # An interrupt replaces a pending Hover at once; after this cycle's Hover settled it waits for the hold.
        stable = bool(request.get("stable_hover")) or bool(
            request.get("interrupt") and "hover_completed_event" in self.events)
        ready = command_ready(environment.flight_state()["phase"] == request["phase"],
                              not request.get("after_event") or request["after_event"] in self.events,
                              clock_step, request.get("trigger_step", 1), stable, self.hover_stable_seconds,
                              self.limits)
        if not ready:
            if not request.get("cumulative_delay"):
                self.dwell = 0
            return
        if self.dwell < request["delay_steps"]:
            self.dwell += 1
            return
        if request["command"] in ("viewpoint", "resume_total"):
            raise ValueError("Viewpoint goals run only in GPU BC batches")
        result = environment.request_flight_command(request["command"])
        if not result["accepted"]:
            raise RuntimeError(f"Scheduled command was rejected at its eligible boundary: {result}")
        cycle = COMMAND_CYCLES.get(request["command"])
        if self.base_steps is not None and cycle:
            # An Abort from Hover converts the open hover cycle into an abort_return cycle with its own limit.
            if self.active_cycle is not None and not (cycle == "abort_return" and self.active_cycle == "hover"):
                raise RuntimeError("A new maneuver cannot overlap an unfinished cycle")
            self.active_cycle, self.cycle_steps, self.cycle_stay = cycle, 0, self.stays[self.index]
        executed = {"command": request["command"], "step": step}
        if "trigger_step" in request:
            executed.update(planned_step=request["trigger_step"], actual_step=step + 1)
            if self.base_steps is not None:
                executed["base_step"] = clock_step + 1
        self.executed.append(executed)
        self.index += 1
        self.dwell = 0
        self.events.clear()

    def after_step(self, row: dict) -> None:
        """Credit actual cycle steps, enforce timeouts, and retain events needed by the next command."""
        if self.base_steps is not None:
            if int(row["step"]) != self.total_steps + 1:
                raise ValueError("Compensated budgets require contiguous actual steps")
            self.total_steps += 1
            if self.active_cycle is not None:
                self.maneuver_steps += 1
                self.cycle_steps += 1
                finished = CYCLE_COMPLETED_EVENTS[self.active_cycle]
                if row.get(finished) and row["phase"] == "inspect":
                    self.active_cycle = None
                elif self.cycle_steps >= self.cycle_limit:
                    self.failure_reason = "maneuver_timeout"
            if any(row.get(name) for name in MANEUVER_EVENT_FIELDS if "failed" in name):
                self.failure_reason = "failed_maneuver"
            if row.get("viewpoint_timeout_event"):
                self.failure_reason = self.failure_reason or "viewpoint_timeout"
            if self.total_steps >= self.hard_cap and (
                    self.active_cycle is not None or self.total_steps - self.maneuver_steps < self.base_steps):
                self.failure_reason = self.failure_reason or "episode_hard_cap"
        self.events.update(name for name in SCHEDULE_EVENT_FIELDS if row.get(name))
        stable = hover_is_stable(row.get("phase") == "hover", row.get("hover_position_error_m", math.inf),
                                row.get("speed_mps", math.inf),
                                any(row.get(name) for name in STABILITY_VIOLATIONS), self.limits)
        self.hover_stable_seconds = self.hover_stable_seconds + float(row["dt_s"]) if stable else 0.0

    def budget_status(self) -> dict | None:
        """Expose both clocks without changing CSV steps or time-based assessment metrics."""
        if self.base_steps is None:
            return None
        return maneuver_budget_status(self.base_steps, self.total_steps, self.maneuver_steps, self.hard_cap,
                                      self.active_cycle, self.failure_reason)

    def end_episode(self, completed: bool) -> dict:
        """Record schedule completion separately from physical maneuver success and normal episode termination."""
        result = {"name": self.current["name"], "seed": self.current["seed"],
                  "planned_commands": len(self.current["commands"]), "executed": list(self.executed),
                  "schedule_complete": completed and self.index == len(self.current["commands"])}
        if self.current.get("collection"):
            result.update(skipped=self.skipped, episode_steps=self.current.get("episode_steps", self.total_steps))
        if self.base_steps is not None:
            result["budget"] = self.budget_status()
            result["schedule_complete"] &= (not self.failure_reason and self.active_cycle is None
                                            and (self.task_completed
                                                 or self.total_steps - self.maneuver_steps == self.base_steps))
        if self.current.get("end_on_completion"):
            result["ended_on_completion"] = self.task_completed
        self.results.append(result)
        return result


class BatchScenarioScheduler:
    """BC flight scheduling on device, with independent command/event/budget state per flight.

    This implements the same validated scenario contract as ScenarioScheduler, plus the exported viewpoint goals
    only batches fly: each goal is resolved on device at issue time from the scene's viewpoint table and the
    flight's current shell position. Scalar receipts are assembled only at recording boundaries; no per-flight
    Python scheduling runs in the GPU control loop.
    """

    COMMANDS = SCENARIO_COMMANDS
    # Request fields stored per (flight, command slot); viewpoint goal parameters are float64.
    INTEGER_FIELDS = (("command", -1), ("phase", -1), ("after_event", -1), ("trigger", 1), ("delay", 0), ("stable", 0),
                      ("cumulative", 0), ("interrupt", 0), ("stay", 0), ("vp_kind", -1), ("vp_target", 0),
                      ("vp_final", 0))
    GOAL_FIELDS = {"vp_target": "target", "vp_min": "min_arc_m", "vp_max": "max_arc_m", "vp_draw": "draw",
                   "vp_deg": "neighbour_deg", "vp_azimuth": "azimuth_deg"}
    FLOAT_FIELDS = ("vp_min", "vp_max", "vp_draw", "vp_deg", "vp_azimuth")

    def __init__(self, plans, limits, device, dt_s, *, viewpoint_table=None):
        import torch

        self.torch, self.device, self.dt_s = torch, device, dt_s
        self.reference = [ScenarioScheduler(plan, limits) for plan in plans]
        for scheduler in self.reference:
            scheduler.begin_episode(1)
            if scheduler.base_steps is None:
                raise ValueError("GPU BC batches require base-budget scenarios; historical fixed budgets use process")
        self.limits = limits
        self.count = len(plans)
        width = max(1, max(len(s.current["commands"]) for s in self.reference))
        self.rows = torch.arange(self.count, device=device)
        self.index = torch.zeros(self.count, dtype=torch.long, device=device)
        self.lengths = torch.tensor([len(s.current["commands"]) for s in self.reference], device=device)
        self.base_steps = torch.tensor([s.base_steps for s in self.reference], device=device)
        self.hard_cap = max_case_steps(self.base_steps)
        self.total_steps = self.index.clone()
        self.maneuver_steps = self.index.clone()
        self.cycle_steps = self.index.clone()
        self.cycle = self.index.clone()  # 0 none, 1 hover, 2 abort/return
        self.cycle_limit = self.index.clone() + 1  # the open cycle's step limit, including its planned stay
        self.failure = self.index.clone()  # 1 timeout, 2 failed maneuver, 3 hard cap, 4 viewpoint timeout
        self.dwell = self.index.clone()
        self.last_target = self.index.clone() - 1  # each flight's previous viewpoint table entry
        self.hover_stable = torch.zeros(self.count, dtype=torch.float64, device=device)
        self.events = torch.zeros(self.count, len(SCHEDULE_EVENT_FIELDS), dtype=torch.bool, device=device)
        self.executed_steps = torch.full((self.count, width), -1, device=device, dtype=torch.long)
        self.executed_clock = self.executed_steps.clone()
        self.executed_target = self.executed_steps.clone()
        fields = {name: [[default] * width for _ in plans] for name, default in (
            *self.INTEGER_FIELDS, *((name, 0.) for name in self.FLOAT_FIELDS))}
        phase_ids = {name: int(index) for index, name in PHASE_NAMES.items()}
        for i, scheduler in enumerate(self.reference):
            for j, request in enumerate(scheduler.current["commands"]):
                fields["command"][i][j] = self.COMMANDS.index(request["command"])
                fields["phase"][i][j] = phase_ids[request["phase"]]
                fields["after_event"][i][j] = (SCHEDULE_EVENT_FIELDS.index(request["after_event"])
                                                if request.get("after_event") else -1)
                for field, key in (("trigger", "trigger_step"), ("delay", "delay_steps"), ("stable", "stable_hover"),
                                   ("cumulative", "cumulative_delay"), ("interrupt", "interrupt")):
                    fields[field][i][j] = int(request.get(key, 1 if field == "trigger" else 0))
                fields["stay"][i][j] = scheduler.stays[j]
                goal = request.get("parameters")
                if goal is not None:
                    fields["vp_kind"][i][j] = VIEWPOINT_KINDS.index(goal["kind"])
                    fields["vp_final"][i][j] = int(goal["final"])
                    for field, key in self.GOAL_FIELDS.items():
                        fields[field][i][j] = goal.get(key, fields[field][i][j])
        self.requests = {name: torch.tensor(value, device=device,
                                            dtype=torch.float64 if name in self.FLOAT_FIELDS else torch.long)
                         for name, value in fields.items()}
        cycle_limits = maneuver_cycle_limits(limits, dt_s)
        self.cycle_limits = torch.tensor([1, *(cycle_limits[name] for name in CYCLE_NAMES[1:])], device=device)
        self.command_cycle = torch.tensor([CYCLE_NAMES.index(COMMAND_CYCLES.get(name)) for name in self.COMMANDS],
                                          device=device)
        # Only commands some plan issues are offered to the task, so Total batches never touch the viewpoint API.
        self.codes = sorted({self.COMMANDS.index(request["command"]) for scheduler in self.reference
                             for request in scheduler.current["commands"]})
        self.table = self._viewpoint_table(viewpoint_table)

    def _viewpoint_table(self, table):
        """Device copies of the table's goals when some plan flies viewpoint goals; plans must name this table."""
        used = {scheduler.current["viewpoint_table"] for scheduler in self.reference
                if _flies_viewpoints(scheduler.current)}
        if not used:
            return None
        if table is None or used != {viewpoint_table_sha256(table)}:
            raise ValueError("Viewpoint cases need the viewpoint table their plans were made with")
        torch = self.torch
        goals = {name: torch.as_tensor(table["candidates"][name], dtype=torch.float64, device=self.device)
                 for name in ("direction", "aim_point_m", "optical_up")}
        entries = len(goals["direction"])
        if entries < 2 or any(value.shape != (entries, 3) for value in goals.values()):
            raise ValueError("A viewpoint table needs at least two (K, 3) direction, aim point and optical up rows")
        targets = [request["parameters"]["target"] for scheduler in self.reference
                   for request in scheduler.current["commands"]
                   if request.get("parameters", {}).get("kind") == "table"]
        if targets and max(targets) >= entries:
            raise ValueError("A table viewpoint target lies outside the viewpoint table")
        return {**goals, "standoff_m": float(table["standoff_m"])}

    def before_step(self, task, state, active):
        """Apply addressed commands and return each flight's current physical deadline."""
        torch = self.torch
        slot = self.index.clamp(max=self.executed_steps.shape[1] - 1)
        request = {name: values[self.rows, slot] for name, values in self.requests.items()}
        clock = self.total_steps - self.maneuver_steps
        event_ready = ((request["after_event"] < 0)
                       | self.events[self.rows, request["after_event"].clamp_min(0)])
        # An interrupt replaces a pending Hover at once; after this cycle's Hover settled it waits for the hold.
        hover_done = self.events[:, SCHEDULE_EVENT_FIELDS.index("hover_completed_event")]
        stable = (request["stable"] != 0) | ((request["interrupt"] != 0) & hover_done)
        ready = active & (self.index < self.lengths) & command_ready(
            task._phase == request["phase"], event_ready, clock, request["trigger"], stable,
            self.hover_stable, self.limits)
        issue = ready & (self.dwell >= request["delay"])
        self.dwell = torch.where(~ready & (request["cumulative"] == 0), 0, self.dwell)
        self.dwell += (ready & ~issue).long()
        cycle = self.command_cycle[request["command"].clamp_min(0)]
        starts = issue & (cycle != 0)
        # An Abort from Hover converts the open hover cycle; any other start inside a cycle is an overlap.
        overlap = starts & (self.cycle != 0) & ~((cycle == 2) & (self.cycle == 1))
        rejected = torch.zeros_like(active)
        for code in self.codes:
            command, mask = self.COMMANDS[code], issue & (request["command"] == code)
            if command == "viewpoint":
                direction, aim, up, target = self._resolve_viewpoints(state, request)
                accepted = task.request_viewpoint_goal(state, direction, aim, up, final=request["vp_final"] != 0,
                                                       viewpoint_id=target, env_mask=mask)["accepted"]
                self.executed_target[self.rows, slot] = torch.where(mask, target,
                                                                    self.executed_target[self.rows, slot])
                self.last_target = torch.where(mask, target, self.last_target)
            elif command == "resume_total":
                accepted = task.clear_viewpoint_goal(state, env_mask=mask)["accepted"]
            else:
                accepted = task.request_flight_command(command, state, env_mask=mask)["accepted"]
            rejected |= mask & ~accepted
        self.invalid_command = rejected | overlap
        self.executed_steps[self.rows, slot] = torch.where(issue, self.total_steps,
                                                          self.executed_steps[self.rows, slot])
        self.executed_clock[self.rows, slot] = torch.where(issue, clock + 1, self.executed_clock[self.rows, slot])
        self.cycle = torch.where(starts, cycle, self.cycle)
        self.cycle_limit = torch.where(starts, self.cycle_limits[cycle] + request["stay"], self.cycle_limit)
        self.cycle_steps = torch.where(starts, 0, self.cycle_steps)
        self.index += issue.long()
        self.dwell = torch.where(issue, 0, self.dwell)
        self.events &= ~issue[:, None]
        return maneuver_deadline(self.base_steps, self.maneuver_steps, self.cycle != 0, self.total_steps,
                                  self.cycle_steps, self.cycle_limit, self.hard_cap)

    def _resolve_viewpoints(self, state, request):
        """Each flight's goal for its current request: (direction, aim point, optical up, table entry), on device.

        A band picks the draw-th entry, in table order, among entries whose shell arc from the current position
        lies in the band (the previous goal excluded), else the entry nearest the band. A neighbour rotates the
        current radial by the planner's nearby cone and borrows the nearest entry's aim point and optical up.
        """
        torch, table = self.torch, self.table
        directions = table["direction"]
        position = state.position_m.to(torch.float64)
        radial = position / position.norm(dim=1, keepdim=True).clamp_min(1e-9)
        arc = torch.acos((radial @ directions.T).clamp(-1, 1)) * table["standoff_m"]
        allowed = torch.arange(len(directions), device=self.device)[None, :] != self.last_target[:, None]
        low, high = request["vp_min"][:, None], request["vp_max"][:, None]
        inside = allowed & (arc >= low) & (arc <= high)
        pick = torch.floor(request["vp_draw"] * inside.sum(dim=1)).long()
        chosen = (inside & (inside.cumsum(dim=1) - 1 == pick[:, None])).long().argmax(dim=1)
        gap = torch.where(allowed, (low - arc).clamp_min(0) + (arc - high).clamp_min(0), math.inf)
        band = torch.where(inside.any(dim=1), chosen, gap.argmin(dim=1))
        # The planner's cone basis about the radial: axis z, or y within about 25 degrees of the z axis.
        polar = (radial[:, 2].abs() >= .9)[:, None]
        axis = torch.where(polar, radial.new_tensor([0., 1., 0.]), radial.new_tensor([0., 0., 1.]))
        tangent = torch.linalg.cross(radial, axis, dim=1)
        tangent = tangent / tangent.norm(dim=1, keepdim=True)
        bitangent = torch.linalg.cross(radial, tangent, dim=1)
        angle, azimuth = torch.deg2rad(request["vp_deg"])[:, None], torch.deg2rad(request["vp_azimuth"])[:, None]
        cone = torch.cos(angle) * radial + torch.sin(angle) * (torch.cos(azimuth) * tangent
                                                               + torch.sin(azimuth) * bitangent)
        nearest = (cone @ directions.T).argmax(dim=1)
        kind = request["vp_kind"]
        target = torch.where(kind == 0, request["vp_target"], torch.where(kind == 1, band, nearest))
        target = target.clamp(0, len(directions) - 1)
        direction = torch.where((kind == 2)[:, None], cone, directions[target])
        return direction, table["aim_point_m"][target], table["optical_up"][target], target

    def after_step(self, telemetry, active):
        """Accumulate real maneuver time and events without transferring the state batch to Python."""
        torch = self.torch
        phase = telemetry["phase_id"]
        phase_ids = {name: int(index) for index, name in PHASE_NAMES.items()}
        self.total_steps += active.long()
        in_cycle = active & (self.cycle != 0)
        self.maneuver_steps += in_cycle.long()
        self.cycle_steps += in_cycle.long()
        finished = torch.zeros_like(active)
        for code, name in enumerate(CYCLE_NAMES[1:], 1):
            finished |= (self.cycle == code) & telemetry[CYCLE_COMPLETED_EVENTS[name]]
        finished &= phase == phase_ids["inspect"]
        timeout = in_cycle & ~finished & (self.cycle_steps >= self.cycle_limit)
        self.failure = torch.where(timeout, 1, self.failure)
        self.cycle = torch.where(in_cycle & finished, 0, self.cycle)
        current_events = torch.stack([telemetry[name] for name in SCHEDULE_EVENT_FIELDS], dim=1)
        failed = torch.stack([telemetry[name] for name in MANEUVER_EVENT_FIELDS if "failed" in name], dim=1).any(1)
        self.failure = torch.where(active & failed, 2, self.failure)
        self.failure = torch.where(active & telemetry["viewpoint_timeout_event"] & (self.failure == 0), 4, self.failure)
        exhausted = active & (self.total_steps >= self.hard_cap) & (
            (self.cycle != 0) | (self.total_steps - self.maneuver_steps < self.base_steps))
        self.failure = torch.where(exhausted & (self.failure == 0), 3, self.failure)
        self.events |= current_events & active[:, None]
        violation = torch.stack([telemetry[name] for name in STABILITY_VIOLATIONS], 1).any(1)
        stable = hover_is_stable(phase == phase_ids["hover"], telemetry["hover_position_error_m"],
                                telemetry["speed_mps"], violation, self.limits)
        updated = torch.where(stable, self.hover_stable + telemetry["dt_s"].double(), 0.)
        self.hover_stable = torch.where(active, updated, self.hover_stable)

    def finish(self, index, completed, *, task_complete=False):
        """Populate the existing scalar receipt builder once for one finished flight."""
        scheduler = self.reference[index]
        scheduler.task_completed = task_complete
        scheduler.index = int(self.index[index])
        scheduler.total_steps = int(self.total_steps[index])
        scheduler.maneuver_steps = int(self.maneuver_steps[index])
        scheduler.active_cycle = CYCLE_NAMES[int(self.cycle[index])]
        scheduler.failure_reason = BUDGET_FAILURES[int(self.failure[index])]
        for slot, request in enumerate(scheduler.current["commands"][:scheduler.index]):
            step = int(self.executed_steps[index, slot])
            entry = {"command": request["command"], "step": step}
            if "trigger_step" in request:
                entry.update(planned_step=request["trigger_step"], actual_step=step + 1,
                             base_step=int(self.executed_clock[index, slot]))
            if request["command"] == "viewpoint":
                entry["target"] = int(self.executed_target[index, slot])
            scheduler.executed.append(entry)
        return scheduler.end_episode(completed)
