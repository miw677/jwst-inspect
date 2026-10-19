"""Validate repeatable flight experiments and schedule maneuvers through the existing core API.

This module owns experiment configuration and command timing, not flight dynamics or phase transitions.
The same plans are used for parameter trials, Scripted demonstrations and held-out BC evaluation.
"""
from __future__ import annotations

from copy import deepcopy
import json
import math
from pathlib import Path
import random

from autonomous.environment.definitions import MANEUVER_EVENT_FIELDS, MAX_EPISODE_STEPS, PHASE_NAMES
from autonomous.environment.task_rules import FLIGHT_COMMAND_PHASES
from autonomous.behavior_cloning.flight_evaluation import AcceptanceLimits
from autonomous.environment.parameter_settings import CONTROL_PARAMETERS, PARAMETER_NAMES


EXPERIMENT_SCHEMA = "jwst-flight-experiment-v1"
SCENARIO_FAMILIES = ("nominal", "hover", "abort_return", "combined")
SCENARIO_COMMANDS = ("hover", "continue_inspection", "abort", "return_to_inspect")
CYCLE_NAMES = (None, "hover", "abort_return")
CYCLE_COMPLETED_EVENTS = {"hover": "hover_inspect_completed_event", "abort_return": "return_completed_event"}
BUDGET_FAILURES = (None, "maneuver_timeout", "failed_maneuver", "episode_hard_cap")
STABILITY_VIOLATIONS = (
    "keepout_violation", "corridor_violation", "velocity_violation", "angular_velocity_violation", "outside_range",
)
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
                                               "end_on_completion"}):
            raise ValueError("Each scenario requires name, seed and commands with supported collection metadata")
        if "collection" in scenario and scenario["collection"] is not True:
            raise ValueError("collection must explicitly be true")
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
                "command", "phase", "delay_steps", "after_event", "trigger_step", "stable_hover",
                "reserve_steps", "cumulative_delay",
            }:
                raise ValueError("Invalid scheduled command fields")
            if not {"command", "phase", "delay_steps"} <= set(command):
                raise ValueError("Scheduled commands require command, phase and delay_steps")
            if not isinstance(command["command"], str) or not isinstance(command["phase"], str):
                raise ValueError("Scheduled command and phase must be names")
            allowed = {PHASE_NAMES[phase] for phase in FLIGHT_COMMAND_PHASES.get(command["command"], ())}
            if command["phase"] not in allowed:
                raise ValueError(f"Command is not legal in its requested phase: {command}")
            if type(command["delay_steps"]) is not int or command["delay_steps"] < 0:
                raise ValueError("delay_steps must be a nonnegative integer")
            if "trigger_step" in command and (type(command["trigger_step"]) is not int
                                              or command["trigger_step"] < 1):
                raise ValueError("trigger_step must be a positive episode step")
            if "stable_hover" in command and (type(command["stable_hover"]) is not bool
                                               or command["command"] != "continue_inspection"):
                raise ValueError("stable_hover is only valid for Continue inspection")
            if command.get("after_event") not in (None, *MANEUVER_EVENT_FIELDS):
                raise ValueError("after_event must name a recorded maneuver event")
            if "reserve_steps" in command or "cumulative_delay" in command:
                if not scenario.get("collection") or "episode_steps" not in scenario or command["phase"] != "inspect":
                    raise ValueError("Adaptive reserve/gap fields are only allowed for collection starts")
                if (type(command.get("reserve_steps")) is not int or command["reserve_steps"] < 1
                        or command.get("cumulative_delay") is not True):
                    raise ValueError("Collection starts need positive reserve_steps and cumulative_delay=true")
    return plan


def load_experiment(path: str | Path) -> dict:
    """Load a UTF-8 plan without starting an engine or creating output."""
    return validate_experiment(json.loads(Path(path).read_text(encoding="utf-8")))


def scenario_suite(seed: int = 20260904, *, repetitions: int = 1, episode_steps: int | None = None) -> list[dict]:
    """Build fractional-base-step assessment cases or historical varied-delay cases.

    Tuning uses one episode per family per repetition. Triggers count baseline steps, including Approach but
    excluding accepted maneuver cycles. Historical plans without base_steps retain their original timing.
    """
    if type(repetitions) is not int or repetitions < 1:
        raise ValueError("Scenario repetitions must be positive")
    if episode_steps is not None and (type(episode_steps) is not int or episode_steps < 4):
        raise ValueError("Episode steps must be an integer of at least four")
    randomizer = random.Random(seed)
    hover = [
        {"command": "hover", "phase": "inspect", "delay_steps": 50},
        {"command": "continue_inspection", "phase": "hover", "delay_steps": 100,
         "after_event": "hover_completed_event"},
    ]
    abort = [
        {"command": "abort", "phase": "inspect", "delay_steps": 80},
        {"command": "return_to_inspect", "phase": "outer_orbit", "delay_steps": 100,
         "after_event": "abort_completed_event"},
    ]
    if episode_steps is not None:
        hover = [
            {"command": "hover", "phase": "inspect", "delay_steps": 0, "trigger_step": episode_steps // 2},
            {"command": "continue_inspection", "phase": "hover", "delay_steps": 0,
             "after_event": "hover_completed_event", "stable_hover": True},
        ]
        abort = [
            {"command": "abort", "phase": "inspect", "delay_steps": 0, "trigger_step": episode_steps // 2},
            {"command": "return_to_inspect", "phase": "outer_orbit", "delay_steps": 0,
             "after_event": "abort_completed_event"},
        ]
    combined = deepcopy(hover + abort)
    if episode_steps is not None:
        combined[0]["trigger_step"] = max(1, episode_steps * 3 // 10)
        combined[2].update(trigger_step=episode_steps * 7 // 10, after_event="hover_inspect_completed_event")
    scenarios = []
    for repeat in range(repetitions):
        for name, commands in (("nominal", []), ("hover", hover), ("abort_return", abort),
                               ("combined", combined)):
            commands = deepcopy(commands)
            if episode_steps is None:
                for command in commands:
                    command["delay_steps"] += randomizer.randint(0, 50)
            scenarios.append({"name": f"{name}_{repeat + 1}", "seed": seed + len(scenarios),
                              "commands": commands})
            if episode_steps is not None:
                scenarios[-1]["base_steps"] = episode_steps
    return scenarios


def selected_scenarios(seed, names, count, *, episode_steps=None):
    """Balance requested families in suite order, sharing exactly the worker's case allocation."""
    supported = {"nominal", "hover", "abort_return", "combined"}
    if not names or len(set(names)) != len(names) or set(names) - supported:
        raise ValueError("Choose supported, distinct assessment scenario families")
    if type(count) is not int or count < 1:
        raise ValueError("Assessment episode count must be positive")
    result = [scenario for scenario in scenario_suite(seed, repetitions=math.ceil(count / len(names)),
                                                     episode_steps=episode_steps)
              if scenario["name"].rsplit("_", 1)[0] in names]
    return result[:count]


def episode_count_plan(families, stage):
    """Describe equal per-family episode counts for a new collection, DAgger or assessment request."""
    if (not isinstance(families, (list, tuple)) or not families
            or any(not isinstance(name, str) for name in families)
            or len(set(families)) != len(families) or set(families) - set(SCENARIO_FAMILIES)):
        raise ValueError("Choose supported, distinct episode scenario families")
    if stage not in ("collect", "dagger", "validate"):
        raise ValueError("Episode counts apply to collect, dagger or validate")
    ordered = [name for name in SCENARIO_FAMILIES if name in families]
    count = len(ordered)
    minimum = math.ceil(3 / count) * count if stage == "collect" else count
    maximum = 100 // count * count
    default = count * {"collect": 10, "dagger": 1, "validate": 2}[stage]
    return {"families": ordered, "scenario_count": count, "min": minimum, "max": maximum,
            "step": count, "default": default,
            "allocations": {str(total): {name: total // count for name in ordered}
                            for total in range(minimum, maximum + 1, count)}}


def validate_episode_count(count, families, stage):
    """Reject unequal new allocations without changing historical plans or silently rounding user values."""
    plan = episode_count_plan(families, stage)
    if type(count) is not int or str(count) not in plan["allocations"]:
        samples = ", ".join(list(plan["allocations"])[:4])
        raise ValueError(
            f"{stage} episodes for {plan['scenario_count']} scenarios ({', '.join(plan['families'])}) "
            f"must be an integer from {plan['min']} to {plan['max']} in steps of {plan['step']} "
            f"(for example {samples}); received {count!r}"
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
                self.cycle_limit = maneuver_cycle_limits(self.limits, environment.step_dt)[self.active_cycle]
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
        ready = command_ready(environment.flight_state()["phase"] == request["phase"],
                              not request.get("after_event") or request["after_event"] in self.events,
                              clock_step, request.get("trigger_step", 1), bool(request.get("stable_hover")),
                              self.hover_stable_seconds, self.limits)
        if not ready:
            if not request.get("cumulative_delay"):
                self.dwell = 0
            return
        if self.dwell < request["delay_steps"]:
            self.dwell += 1
            return
        result = environment.request_flight_command(request["command"])
        if not result["accepted"]:
            raise RuntimeError(f"Scheduled command was rejected at its eligible boundary: {result}")
        if self.base_steps is not None and request["command"] in {"hover", "abort"}:
            if self.active_cycle is not None:
                raise RuntimeError("A new maneuver cannot overlap an unfinished cycle")
            self.active_cycle = "hover" if request["command"] == "hover" else "abort_return"
            self.cycle_steps = 0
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
            if self.total_steps >= self.hard_cap and (
                    self.active_cycle is not None or self.total_steps - self.maneuver_steps < self.base_steps):
                self.failure_reason = self.failure_reason or "episode_hard_cap"
        self.events.update(name for name in MANEUVER_EVENT_FIELDS if row.get(name))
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

    This implements the same validated scenario contract as ScenarioScheduler. Scalar receipts are assembled
    only at recording boundaries; no per-flight Python scheduling runs in the GPU control loop.
    """

    COMMANDS = SCENARIO_COMMANDS

    def __init__(self, plans, limits, device, dt_s):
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
        self.failure = self.index.clone()  # 1 timeout, 2 failed maneuver, 3 hard cap
        self.dwell = self.index.clone()
        self.hover_stable = torch.zeros(self.count, dtype=torch.float64, device=device)
        self.events = torch.zeros(self.count, len(MANEUVER_EVENT_FIELDS), dtype=torch.bool, device=device)
        self.executed_steps = torch.full((self.count, width), -1, device=device, dtype=torch.long)
        self.executed_clock = self.executed_steps.clone()
        fields = {name: [[default] * width for _ in plans] for name, default in (
            ("command", -1), ("phase", -1), ("after_event", -1), ("trigger", 1),
            ("delay", 0), ("stable", 0), ("cumulative", 0))}
        phase_ids = {name: int(index) for index, name in PHASE_NAMES.items()}
        for i, scheduler in enumerate(self.reference):
            for j, request in enumerate(scheduler.current["commands"]):
                fields["command"][i][j] = self.COMMANDS.index(request["command"])
                fields["phase"][i][j] = phase_ids[request["phase"]]
                fields["after_event"][i][j] = (MANEUVER_EVENT_FIELDS.index(request["after_event"])
                                                if request.get("after_event") else -1)
                for field, key in (("trigger", "trigger_step"), ("delay", "delay_steps"),
                                   ("stable", "stable_hover"), ("cumulative", "cumulative_delay")):
                    fields[field][i][j] = int(request.get(key, 1 if field == "trigger" else 0))
        self.requests = {name: torch.tensor(value, device=device) for name, value in fields.items()}
        cycle_limits = maneuver_cycle_limits(limits, dt_s)
        self.cycle_limits = torch.tensor([1, *(cycle_limits[name] for name in CYCLE_NAMES[1:])], device=device)

    def before_step(self, task, state, active):
        """Apply addressed commands and return each flight's current physical deadline."""
        torch = self.torch
        slot = self.index.clamp(max=self.executed_steps.shape[1] - 1)
        request = {name: values[self.rows, slot] for name, values in self.requests.items()}
        clock = self.total_steps - self.maneuver_steps
        event_ready = ((request["after_event"] < 0)
                       | self.events[self.rows, request["after_event"].clamp_min(0)])
        ready = active & (self.index < self.lengths) & command_ready(
            task._phase == request["phase"], event_ready, clock, request["trigger"], request["stable"].bool(),
            self.hover_stable, self.limits)
        issue = ready & (self.dwell >= request["delay"])
        self.dwell = torch.where(~ready & (request["cumulative"] == 0), 0, self.dwell)
        self.dwell += (ready & ~issue).long()
        rejected = torch.zeros_like(active)
        overlap = issue & ((request["command"] == 0) | (request["command"] == 2)) & (self.cycle != 0)
        for code, command in enumerate(self.COMMANDS):
            mask = issue & (request["command"] == code)
            accepted = task.request_flight_command(command, state, env_mask=mask)["accepted"]
            rejected |= mask & ~accepted
        self.invalid_command = rejected | overlap
        self.executed_steps[self.rows, slot] = torch.where(issue, self.total_steps,
                                                          self.executed_steps[self.rows, slot])
        self.executed_clock[self.rows, slot] = torch.where(issue, clock + 1, self.executed_clock[self.rows, slot])
        starts = issue & ((request["command"] == 0) | (request["command"] == 2))
        self.cycle = torch.where(starts, request["command"] // 2 + 1, self.cycle)
        self.cycle_steps = torch.where(starts, 0, self.cycle_steps)
        self.index += issue.long()
        self.dwell = torch.where(issue, 0, self.dwell)
        self.events &= ~issue[:, None]
        return maneuver_deadline(self.base_steps, self.maneuver_steps, self.cycle != 0, self.total_steps,
                                  self.cycle_steps, self.cycle_limits[self.cycle], self.hard_cap)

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
        timeout = in_cycle & ~finished & (self.cycle_steps >= self.cycle_limits[self.cycle])
        self.failure = torch.where(timeout, 1, self.failure)
        self.cycle = torch.where(in_cycle & finished, 0, self.cycle)
        current_events = torch.stack([telemetry[name] for name in MANEUVER_EVENT_FIELDS], dim=1)
        failed = torch.stack([telemetry[name] for name in MANEUVER_EVENT_FIELDS if "failed" in name], dim=1).any(1)
        self.failure = torch.where(active & failed, 2, self.failure)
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
            scheduler.executed.append(entry)
        return scheduler.end_episode(completed)
