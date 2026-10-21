"""Assess teacher trials and BC rollouts using existing episode metrics plus sustained maneuver checks.

The fixed acceptance limits and reward aggregation belong to the experiment, never to the search space.
CSV schemas and the core's live success/reward rules are unchanged.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, replace
import math

import numpy as np

from autonomous.environment.flight_math import fibonacci_sphere
from autonomous.environment.task_rules import visible_patch_mask
from autonomous.evaluation.metrics import OnlineEpisodeMetrics


# A teacher must keep measured peaks below this fraction of its own speed and angular-rate limits in every scored
# flight, so recovery pushes and BC imitation error do not cross the safety line BC is later judged by.
TEACHER_PEAK_LIMIT_FRACTION = 0.95
# Time measured per scenario family; a case averages its ratios. Mixed viewpoint cases also time coverage.
FAMILY_TIME_METRICS = {"nominal": ("coverage_seconds",),
                       "maneuvers": ("coverage_seconds", "hover_seconds", "abort_return_seconds"),
                       "viewpoint": ("viewpoint_seconds",)}
# The command kind each request time measures; a kind whose requests were all interrupted is not timed.
TIMED_REQUESTS = {"hover_seconds": "hover", "abort_return_seconds": "abort", "viewpoint_seconds": "viewpoint"}


def scenario_family(name: str) -> str:
    """The family of a case named <family>_<n>; retired family names of saved records pass through unchanged."""
    return name.rsplit("_", 1)[0]


@dataclass(frozen=True)
class AcceptanceLimits:
    """Initial experiment quality bar; these values are configurable requirements, not validated vehicle limits."""

    minimum_coverage: float = 0.95
    maximum_standoff_mae_m: float = 1.0
    maximum_pointing_p95_deg: float = 2.5  # deg; about a fifth of the camera's 12.5 deg half field of view
    hover_position_tolerance_m: float = 0.2
    hover_speed_tolerance_mps: float = 0.1
    hover_hold_seconds: float = 5.0
    maximum_hover_settle_seconds: float = 120.0
    maximum_abort_seconds: float = 180.0
    coverage_reference_half_angle_deg: float | None = None

    @classmethod
    def for_mission(cls, mission):
        """Freeze a physical-vehicle starting bar before search, retaining all geometric/safety requirements.

        Time allowances use the default available acceleration, not a trial's chosen actuator budget.
        They include conservative braking/recovery and cruise acquisition time; native flight must qualify them.
        """
        base = cls(coverage_reference_half_angle_deg=mission.coverage_half_angle_deg)
        if mission.thruster_model is None:
            return base
        speed = mission.velocity_limit_mps
        acceleration = mission.max_thrust_n * mission.braking_reserve / mission.mass_kg
        stop_time = speed / acceleration + mission.braking_delay_s
        hover_time = 1.5 * (1 + math.sqrt(2)) * stop_time + base.hover_hold_seconds
        abort_time = 1.5 * (2 * stop_time + abs(mission.abort_orbit_radius_m - mission.standoff_m) / speed)
        return replace(base, hover_speed_tolerance_mps=mission.settled_speed_tolerance_mps,
                       maximum_hover_settle_seconds=math.ceil(hover_time / 60) * 60,
                       maximum_abort_seconds=math.ceil(abort_time / 60) * 60)

    def __post_init__(self):
        """Reject invalid limits before any flight is launched."""
        for name, value in asdict(self).items():
            if name == "coverage_reference_half_angle_deg" and value is None:
                continue
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value <= 0:
                raise ValueError(f"{name} must be finite and positive")
        if self.minimum_coverage > 1:
            raise ValueError("minimum_coverage cannot exceed one")
        if self.coverage_reference_half_angle_deg is not None and self.coverage_reference_half_angle_deg > 90:
            raise ValueError("coverage_reference_half_angle_deg cannot exceed 90 degrees")

    def hover_settled(self, segment: dict) -> bool:
        """Whether one recorded Hover segment settled within the settle limit and then held for the hold time.

        Callers choose the segments it judges; current records skip a Hover a planned later command interrupted.
        """
        settle = segment.get("settle_s")
        return (settle is not None and settle <= self.maximum_hover_settle_seconds
                and segment.get("stable_s", 0) + 1e-8 >= self.hover_hold_seconds)


def abort_time_met(constraints: dict) -> bool:
    """Whether a recorded abort_time margin (seconds over maximum_abort_seconds, <= 0 passes) is finite and met."""
    margin = constraints.get("abort_time")
    return type(margin) in (int, float) and math.isfinite(margin) and margin <= 0


class FlightAssessment:
    """Reuse the shared metrics accumulator and separately measure each contiguous hover segment."""

    def __init__(self, limits: AcceptanceLimits | None = None, *, mission=None, scenario: dict | None = None):
        """Start an independent assessment for one episode; scenario commands define its whole-task completion."""
        if mission is not None and (mission.inspection_target != "whole" or mission.inspection_mode != "total_nbv"):
            raise ValueError("BC flight assessment currently qualifies whole-target inspection only")
        self.limits = limits or AcceptanceLimits()
        self.metrics = OnlineEpisodeMetrics()
        self.pointing = []
        self.hover_segments = []
        self.hover = None
        self.rows = 0
        self.last_step = 0
        self.last_termination_reason = None
        self.coverage_seconds = None
        self.abort_started_seconds = None
        self.abort_return_seconds = []
        # The planned stay (outer orbit after the Abort completed, before Return) is not abort / return flight time;
        # settling into the orbit cruise before abort_completed_event is.
        self.outer_orbit_seconds, self.abort_settled = 0.0, False
        self.hover_started_seconds = None
        self.hover_cycle_seconds = []
        self.hover_superseded = self.hover_converted = 0
        self.viewpoint_completed = self.viewpoint_superseded = self.viewpoint_timeouts = 0
        self.viewpoint_request_id, self.viewpoint_started_seconds = 0, None
        self.viewpoint_cycle_seconds = []
        self.previous_phase = None
        self.mission = mission
        self.translation_impulse_ns = 0.0
        self.force_record_complete = mission is not None
        self.attitude_impulse_nms = 0.0
        self.torque_record_complete = mission is not None
        # The whole task is complete at the first instant with coverage (unless a pure viewpoint case waives it),
        # every scheduled maneuver cycle done and every viewpoint goal completed or replaced.
        commands = [command["command"] for command in (scenario or {}).get("commands", [])]
        self.coverage_required = (scenario or {}).get("coverage_required", True)
        self.expected_cycles = {"hover": commands.count("hover"), "abort_return": commands.count("abort"),
                                "viewpoint": commands.count("viewpoint")}
        self.task_completion = None
        self.reference_normals = self.reference_covered = None
        self.qualification_coverage = None
        if self.limits.coverage_reference_half_angle_deg is not None:
            if mission is None:
                raise ValueError("Fixed-angle coverage assessment requires mission geometry")
            self.reference_normals = np.asarray(fibonacci_sphere(mission.coverage_patches), dtype=np.float32)
            self.reference_covered = np.zeros(mission.coverage_patches, dtype=bool)
            self.qualification_coverage = 0.0

    def append(self, row: dict) -> None:
        """Observe one completed physical step; detect gaps and measure continuous in-tolerance hover time."""
        step = int(row["step"])
        if step != self.last_step + 1:
            raise ValueError("Assessment requires contiguous episode control steps starting at one")
        dt = float(row["dt_s"])
        if not math.isfinite(dt) or dt <= 0:
            raise ValueError("Invalid control timestep")
        self.last_step = step
        self.rows += 1
        self.last_termination_reason = row.get("termination_reason")
        force = [row.get(f"applied_force_{axis}_normalized") for axis in "xyz"]
        if self.force_record_complete and all(type(value) in (int, float) and math.isfinite(value) for value in force):
            self.translation_impulse_ns += math.hypot(*force) * self.mission.max_thrust_n * dt
        else:
            self.force_record_complete = False
        torque = [row.get(f"applied_torque_{axis}_normalized") for axis in "xyz"]
        if self.torque_record_complete and all(type(value) in (int, float) and math.isfinite(value)
                                               for value in torque):
            self.attitude_impulse_nms += math.hypot(*torque) * self.mission.max_torque_nm * dt
        else:
            self.torque_record_complete = False
        pointing = self.metrics.append(row)
        elapsed = self.metrics.values["duration_s"]
        coverage = self.metrics.values["unique_coverage_fraction"]
        if self.reference_covered is not None:
            coverage = self._measure_reference_coverage(row)
        if self.coverage_seconds is None and coverage > self.limits.minimum_coverage:
            self.coverage_seconds = elapsed
        if row.get("abort_trigger_event"):
            self.abort_started_seconds, self.outer_orbit_seconds, self.abort_settled = elapsed - dt, 0.0, False
            if self.hover_started_seconds is not None:   # an Abort from Hover ends that hover cycle
                self.hover_converted += 1
                self.hover_started_seconds = None
        if row["phase"] == "outer_orbit" and self.abort_started_seconds is not None and self.abort_settled:
            self.outer_orbit_seconds += dt
        if row.get("abort_completed_event") and self.abort_started_seconds is not None:
            self.abort_settled = True   # this step still counts; later outer-orbit steps wait for Return
        if row.get("return_completed_event") and self.abort_started_seconds is not None:
            self.abort_return_seconds.append(elapsed - self.abort_started_seconds - self.outer_orbit_seconds)
            self.abort_started_seconds = None
        if row["phase"] == "hover" and self.previous_phase != "hover":
            self.hover_started_seconds = elapsed - dt
        if row.get("hover_inspect_completed_event") and self.hover_started_seconds is not None:
            self.hover_cycle_seconds.append(elapsed - self.hover_started_seconds)
            self.hover_started_seconds = None
        self._append_viewpoint(row, elapsed, dt)
        if (self.task_completion is None and (self.coverage_seconds is not None or not self.coverage_required)
                and len(self.hover_cycle_seconds) + self.hover_converted >= self.expected_cycles["hover"]
                and len(self.abort_return_seconds) >= self.expected_cycles["abort_return"]
                and self.viewpoint_completed + self.viewpoint_superseded >= self.expected_cycles["viewpoint"]):
            # A cut-off for consumption only; the per-family times above remain the time measurements.
            self.task_completion = {
                "seconds": elapsed,
                "translation_impulse_ns": self.translation_impulse_ns if self.force_record_complete else None,
                "attitude_impulse_nms": self.attitude_impulse_nms if self.torque_record_complete else None,
            }
        self.previous_phase = row["phase"]
        if pointing is not None:
            self.pointing.append(pointing)
        self.hover_superseded += bool(row.get("hover_superseded_event"))
        if row["phase"] != "hover":
            if self.hover is not None:
                # A planned Continue / Abort replaced this Hover before it settled; it is not a stability failure.
                self.hover["interrupted"] = bool(row.get("hover_superseded_event"))
                self.hover_segments.append(self.hover)
                self.hover = None
            return
        if self.hover is None:
            self.hover = {"duration_s": 0.0, "stable_s": 0.0, "longest_stable_s": 0.0,
                          "settle_s": None, "maximum_error_m": 0.0, "interrupted": False}
        hover = self.hover
        error, speed = float(row["hover_position_error_m"]), float(row["speed_mps"])
        if not math.isfinite(error) or not math.isfinite(speed):
            raise ValueError("Hover assessment requires finite position error and speed")
        hover["duration_s"] += dt
        hover["maximum_error_m"] = max(hover["maximum_error_m"], error)
        stable = error < self.limits.hover_position_tolerance_m and speed < self.limits.hover_speed_tolerance_mps
        hover["stable_s"] = hover["stable_s"] + dt if stable else 0.0
        hover["longest_stable_s"] = max(hover["longest_stable_s"], hover["stable_s"])
        if hover["settle_s"] is None and hover["stable_s"] + 1e-8 >= self.limits.hover_hold_seconds:
            hover["settle_s"] = max(0.0, hover["duration_s"] - hover["stable_s"])

    def _append_viewpoint(self, row, elapsed, dt):
        """Count viewpoint goal outcomes and time each goal from its request to its completion (jsonl fields)."""
        self.viewpoint_completed += bool(row.get("viewpoint_completed_event"))
        self.viewpoint_superseded += bool(row.get("viewpoint_superseded_event"))
        self.viewpoint_timeouts += bool(row.get("viewpoint_timeout_event"))
        request = row.get("viewpoint_request_id") or 0
        if request != self.viewpoint_request_id:
            self.viewpoint_request_id, self.viewpoint_started_seconds = request, elapsed - dt
        if row.get("viewpoint_completed_event") and self.viewpoint_started_seconds is not None:
            self.viewpoint_cycle_seconds.append(elapsed - self.viewpoint_started_seconds)
            self.viewpoint_started_seconds = None
        if not row.get("viewpoint_active"):
            self.viewpoint_started_seconds = None

    @property
    def task_complete(self) -> bool:
        """True once coverage (if required), every scheduled maneuver cycle and viewpoint goal are done."""
        return self.task_completion is not None

    def _measure_reference_coverage(self, row: dict) -> float:
        """Measure visited patches at one frozen angle, reusing core visibility geometry without editing telemetry."""
        position = np.asarray([row[f"position_{axis}_m"] for axis in "xyz"], dtype=np.float32)
        if not np.isfinite(position).all():
            raise ValueError("Fixed-angle coverage requires finite target-relative position")
        range_m = float(np.linalg.norm(position))
        eligible = (row["phase"] in {"hold", "inspect", "hover"}
                    and abs(range_m - self.mission.standoff_m) <= 2 * self.mission.standoff_tolerance_m)
        if eligible and range_m > 0:
            visible = visible_patch_mask(position[None, :] / range_m, self.reference_normals,
                                         self.limits.coverage_reference_half_angle_deg)
            self.reference_covered |= visible[0]
        self.qualification_coverage = float(self.reference_covered.mean())
        return self.qualification_coverage

    def finish(self, *, completed: bool, scenario: dict | None = None, schedule: dict | None = None,
               reason: str | None = None) -> dict:
        """Return objective and explicit signed constraints (<=0 feasible), preserving failed-flight evidence."""
        # Step rows precede recorder finalization. Apply the same lifecycle outcome to this independent
        # accumulator; completion means the episode ended, not that its flight passed qualification.
        outcome = "failed" if reason == "error" else "stopped" if not completed else "completed"
        self.metrics.set_outcome(outcome, reason or self.last_termination_reason or "completed")
        p95 = float(np.percentile(self.pointing, 95)) if self.pointing else math.nan
        summary = self.metrics.summary(pointing_p95=p95)
        if summary is None:
            summary = {**self.metrics.values, "standoff_mae_m": math.nan}
        limits = self.limits
        safety = sum(summary[name] for name in (
            "keepout_violation_count", "corridor_violation_count", "velocity_violation_count",
            "angular_velocity_violation_count", "outside_range_count", "collision_steps",
        ))
        # The core also latches safety failures without a counted violation, such as invalid/recovery states.
        safety = max(safety, int(summary["safety_failed"]))
        requested = [command["command"] for command in (scenario or {}).get("commands", [])]
        # Per command kind: a request ends completed, interrupted by a planned later command, or failed.
        outcomes = {name: {"requested": requested.count(name), "completed": int(completed_count),
                           "interrupted": int(interrupted), "failed": int(failed)}
                    for name, completed_count, interrupted, failed in (
                        ("hover", summary["hover_completed_count"], self.hover_superseded,
                         summary["hover_failed_count"]),
                        ("continue_inspection", summary["hover_inspect_completed_count"], 0,
                         summary["hover_inspect_failed_count"]),
                        ("abort", summary["abort_completed_count"], 0, summary["abort_failed_count"]),
                        ("return_to_inspect", summary["return_to_inspect_count"], 0, summary["return_failed_count"]),
                        ("viewpoint", self.viewpoint_completed, self.viewpoint_superseded, self.viewpoint_timeouts))}
        missing = sum(max(0, item["requested"] - item["completed"] - item["interrupted"]) for item in outcomes.values())
        failures = sum(item["failed"] for item in outcomes.values())
        hover_segments = self.hover_segments + ([self.hover] if self.hover is not None else [])
        unstable = sum(not segment.get("interrupted") and not limits.hover_settled(segment)
                       for segment in hover_segments)
        standoff = float(summary["standoff_mae_m"])
        abort_time = float(summary["abort_response_time_s"])
        coverage = (self.qualification_coverage if self.qualification_coverage is not None
                    else float(summary["unique_coverage_fraction"]))
        constraints = {
            "safety": float(safety),
            "complete": (-1.0 if completed and self.rows and (schedule is None or schedule["schedule_complete"])
                         else 1.0),
            "coverage": limits.minimum_coverage - coverage + 1e-9 if self.coverage_required else -1.0,
            "standoff": standoff - limits.maximum_standoff_mae_m if math.isfinite(standoff) else 1e3,
            "pointing": p95 - limits.maximum_pointing_p95_deg if math.isfinite(p95) else 1e3,
            "maneuvers": float(missing + failures + unstable),
            "abort_time": (abort_time - limits.maximum_abort_seconds if math.isfinite(abort_time) else 1e3)
                          if outcomes["abort"]["requested"] or summary["abort_count"] else -1.0,
        }
        reward = float(summary["episode_return"])
        if not math.isfinite(reward):
            raise ValueError("Nonfinite episode reward cannot be used for tuning")
        hover_times = [segment["settle_s"] + limits.hover_hold_seconds for segment in hover_segments
                       if segment["settle_s"] is not None]
        timings = {"coverage_seconds": self.coverage_seconds,
                   "hover_seconds": max(hover_times) if hover_times else None,
                   "hover_cycle_seconds": max(self.hover_cycle_seconds) if self.hover_cycle_seconds else None,
                   "abort_return_seconds": max(self.abort_return_seconds) if self.abort_return_seconds else None,
                   "viewpoint_seconds": sum(self.viewpoint_cycle_seconds) if self.viewpoint_cycle_seconds else None}
        return {"objective": reward, "constraints": constraints,
                "feasible": all(value <= 0 for value in constraints.values()),
                "steps": self.rows, "hover_segments": hover_segments, "outcomes": outcomes,
                "coverage_required": self.coverage_required,
                "translation_impulse_ns": self.translation_impulse_ns if self.force_record_complete and self.rows else None,
                "task_completion": self.task_completion,
                "peak_limit_fractions": self._peak_limit_fractions(summary),
                "scenario": (scenario or {}).get("name"), "seed": (scenario or {}).get("seed"), "timings": timings,
                "qualification_coverage": coverage,
                "coverage_reference_half_angle_deg": limits.coverage_reference_half_angle_deg,
                "schedule": schedule,
                "summary": {key: (None if isinstance(value, float) and not math.isfinite(value) else value)
                            for key, value in summary.items()}}

    def _peak_limit_fractions(self, summary):
        """Peak speed and angular rate as fractions of this flight's own limits; None without mission limits."""
        if self.mission is None:
            return None
        fractions = {}
        for key, peak, limit in (("speed", summary.get("max_speed_mps"), self.mission.velocity_limit_mps),
                                 ("angular_rate", summary.get("max_angular_speed_radps"),
                                  self.mission.angular_velocity_limit_radps)):
            valid = all(type(value) in (int, float) and math.isfinite(value) for value in (peak, limit))
            fractions[key] = float(peak / limit) if valid and limit > 0 else None
        return fractions


def aggregate_assessments(episodes: list[dict]) -> dict:
    """Summarize diagnostic Policy rewards and worst constraints; the compare_* functions own candidate ranking."""
    if not episodes:
        raise ValueError("No completed flight assessments")
    names = set(episodes[0]["constraints"])
    if any(set(episode["constraints"]) != names for episode in episodes):
        raise ValueError("Inconsistent assessment constraints")
    constraints = {name: max(episode["constraints"][name] for episode in episodes) for name in sorted(names)}
    return {"objective": float(np.mean([episode["objective"] for episode in episodes])),
            "worst_reward": min(episode["objective"] for episode in episodes), "constraints": constraints,
            "feasible": all(value <= 0 for value in constraints.values()), "episode_count": len(episodes)}


def compare_flight_times(candidate: dict, baseline: dict) -> dict:
    """Rank matched measured cases by 50% worst-family and 50% mean-family time ratios (stage 5 BC vs teacher).

    Absolute requirements remain constraints. Reward is auxiliary; missing/unqualified reference measurements
    cannot produce a ratio. The negative evaluation value fits the existing maximization sampler contract.
    """
    pairs = _matched_cases(candidate, baseline)
    constraints = dict(candidate["constraints"])
    reference_ok = baseline.get("feasible") is True
    rows, families = [], {}
    timing_ok = True
    for family, episode, previous in pairs:
        case = _time_rows(family, episode, previous)
        rows += case
        timed = [row for row in case if not row["skipped"]]
        reference_ok &= all(_positive(row["baseline_seconds"]) for row in timed)
        timing_ok &= all(_positive(row["candidate_seconds"]) for row in timed)
        if timed and all(row["ratio"] is not None for row in timed):
            families.setdefault(family, []).append(float(np.mean([row["ratio"] for row in timed])))
    constraints.update(reference=0.0 if reference_ok else 1.0, timing=0.0 if timing_ok else 1.0)
    category_ratios = {family: float(np.mean(values)) for family, values in families.items()}
    value = None
    if reference_ok and timing_ok and category_ratios:
        value = .5 * max(category_ratios.values()) + .5 * float(np.mean(list(category_ratios.values())))
    summaries = [episode.get("summary", {}) for _, episode, _ in pairs]
    effort_ratios = []
    for metric in ("translation_effort_ns", "attitude_effort_nms"):
        current = float(np.mean([summary.get(metric) or 0 for summary in summaries]))
        initial = float(np.mean([previous.get("summary", {}).get(metric) or 0 for _, _, previous in pairs]))
        effort_ratios.append(current / initial if initial > 0 else (0.0 if current == 0 else 1e6))
    effort = float(np.mean(effort_ratios))
    return {**candidate, "objective": -value if value is not None else -1e6, "policy_reward": candidate["objective"],
            "evaluation_value": value, "evaluation_resolution": .001,
            "category_ratios": category_ratios, "time_comparison": rows,
            "quality_tiebreak": _quality_tiebreak(summaries), "effort_tiebreak": effort, "constraints": constraints,
            "feasible": all(margin <= 0 for margin in constraints.values())}


def compare_teacher_cost(candidate: dict, baseline: dict, *, attitude_lever_arm_m: float) -> dict:
    """Score a stage 1 teacher trial against the default on identical cases; lower is better, default = 1.

    Per case, T is the time ratio of the family metrics above and I the ratio of estimated equivalent impulse
    up to task completion (coverage and every scheduled maneuver): translation impulse plus attitude impulse
    divided by one fixed lever arm. Family means give S_k = 0.5 T_k + 0.5 I_k and S = mean(S_k); only the mean
    ranks, so one family may trade against another. The impulse is a ranking estimate, not metered propellant.
    Teacher-only constraints keep measured peak speed and angular rate under TEACHER_PEAK_LIMIT_FRACTION of
    the flight's own limits; later BC stages still judge only the limits themselves.
    """
    if not (math.isfinite(attitude_lever_arm_m) and attitude_lever_arm_m > 0):
        raise ValueError("Attitude lever arm must be finite and positive")
    pairs = _matched_cases(candidate, baseline)
    constraints = dict(candidate["constraints"])
    reference_ok = baseline.get("feasible") is True
    timing_ok = impulse_ok = True
    rows, impulse_rows, times, impulses = [], [], {}, {}
    for family, episode, previous in pairs:
        case = _time_rows(family, episode, previous)
        rows += case
        timed = [row for row in case if not row["skipped"]]
        initial, measured = (_equivalent_impulse(item, attitude_lever_arm_m) for item in (previous, episode))
        reference_ok &= _positive(initial) and all(_positive(row["baseline_seconds"]) for row in timed)
        timing_ok &= all(_positive(row["candidate_seconds"]) for row in timed)
        impulse_ok &= _positive(measured)
        ratio = measured / initial if _positive(initial) and _positive(measured) else None
        impulse_rows.append({"scenario": episode["scenario"], "family": family, "seed": episode["seed"],
                             "baseline_completion_seconds": (previous.get("task_completion") or {}).get("seconds"),
                             "candidate_completion_seconds": (episode.get("task_completion") or {}).get("seconds"),
                             "baseline_impulse_ns": initial, "candidate_impulse_ns": measured, "ratio": ratio})
        if ratio is not None and timed and all(row["ratio"] is not None for row in timed):
            times.setdefault(family, []).append(float(np.mean([row["ratio"] for row in timed])))
            impulses.setdefault(family, []).append(ratio)
    constraints.update(reference=0.0 if reference_ok else 1.0, timing=0.0 if timing_ok else 1.0,
                       impulse=0.0 if impulse_ok else 1.0)
    peaks = [episode.get("peak_limit_fractions") or {} for _, episode, _ in pairs]
    for key in ("speed", "angular_rate"):
        values = [peak.get(key) for peak in peaks]
        measured = all(type(value) in (int, float) and math.isfinite(value) for value in values)
        constraints[f"{key}_headroom"] = max(values) - TEACHER_PEAK_LIMIT_FRACTION if measured else 1.0
    value, family_scores = None, {}
    if reference_ok and timing_ok and impulse_ok and times:
        for family in times:
            time_ratio, impulse_ratio = float(np.mean(times[family])), float(np.mean(impulses[family]))
            family_scores[family] = {"time_ratio": time_ratio, "impulse_ratio": impulse_ratio,
                                     "score": .5 * time_ratio + .5 * impulse_ratio}
        value = float(np.mean([item["score"] for item in family_scores.values()]))
    summaries = [episode.get("summary", {}) for _, episode, _ in pairs]
    return {**candidate, "objective": -value if value is not None else -1e6, "policy_reward": candidate["objective"],
            "evaluation_value": value, "evaluation_resolution": .001,
            "family_scores": family_scores, "attitude_lever_arm_m": attitude_lever_arm_m,
            "time_comparison": rows, "impulse_comparison": impulse_rows,
            "quality_tiebreak": _quality_tiebreak(summaries),
            "effort_tiebreak": (float(np.mean([item["impulse_ratio"] for item in family_scores.values()]))
                                if family_scores else 0.0),
            "constraints": constraints, "feasible": all(margin <= 0 for margin in constraints.values())}


def _matched_cases(candidate, baseline):
    """Pair each candidate case with the same-name, same-seed baseline case and name its scenario family."""
    reference = {(episode["scenario"], episode["seed"]): episode for episode in baseline.get("episodes", [])}
    received = candidate.get("episodes", [])
    keys = [(episode["scenario"], episode["seed"]) for episode in received]
    if not received or len(reference) != len(baseline.get("episodes", [])) or len(set(keys)) != len(keys):
        raise ValueError("Time comparison needs unique measured scenario/seed pairs")
    if set(keys) != set(reference):
        raise ValueError("Time comparison requires identical scenario names and initial-state seeds")
    pairs = []
    for episode in received:
        family = scenario_family(episode["scenario"])
        if family not in FAMILY_TIME_METRICS:
            raise ValueError(f"Unsupported time comparison family: {family}")
        pairs.append((family, episode, reference[episode["scenario"], episode["seed"]]))
    return pairs


def _time_rows(family, episode, previous):
    """Build one case's per-metric time rows; a ratio exists only when both measured times are positive.

    A request kind that one policy left entirely to planned interrupts is not timed (skipped: interrupted).
    """
    rows = []
    metrics = FAMILY_TIME_METRICS[family]
    if family == "viewpoint" and episode.get("coverage_required", True):
        metrics = ("coverage_seconds", *metrics)
    for metric in metrics:
        initial = previous.get("timings", {}).get(metric)
        measured = episode.get("timings", {}).get(metric)
        kind = TIMED_REQUESTS.get(metric)
        skipped = "interrupted" if kind and any(_all_interrupted(item, kind) for item in (episode, previous)) else None
        rows.append({"scenario": episode["scenario"], "family": family, "metric": metric, "seed": episode["seed"],
                     "baseline_seconds": initial, "candidate_seconds": measured,
                     "ratio": (measured / initial if not skipped and _positive(initial) and _positive(measured)
                               else None), "skipped": skipped,
                     "qualified": episode.get("feasible") is True,
                     "quality_pass": all(margin <= 0 for key, margin in episode["constraints"].items()
                                         if key not in {"coverage", "complete"}),
                     "coverage": episode.get("qualification_coverage",
                                             episode.get("summary", {}).get("unique_coverage_fraction")),
                     "schedule_complete": episode.get("constraints", {}).get("complete", 1) <= 0,
                     "executed": (episode.get("schedule") or {}).get("executed", [])})
    return rows


def _all_interrupted(episode, kind):
    """Whether every request of this kind ended interrupted (recorded outcomes only; older records time all)."""
    outcome = (episode.get("outcomes") or {}).get(kind)
    return bool(outcome) and outcome["requested"] > 0 and outcome["requested"] - outcome["interrupted"] <= 0


def _equivalent_impulse(episode, lever_arm_m):
    """Translation N*s plus attitude N*m*s over the lever arm, up to task completion; None when unmeasured."""
    completion = episode.get("task_completion") or {}
    translation, attitude = completion.get("translation_impulse_ns"), completion.get("attitude_impulse_nms")
    if any(type(value) not in (int, float) or not math.isfinite(value) for value in (translation, attitude)):
        return None
    return translation + attitude / lever_arm_m


def _positive(value):
    """Accept only finite positive measurements as ratio terms."""
    return type(value) in (int, float) and math.isfinite(value) and value > 0


def _quality_tiebreak(summaries):
    """Tracking and pointing error; only resolves evaluation values within the 0.001 comparison resolution."""
    quality = float(np.mean([summary.get("standoff_mae_m") or 0 for summary in summaries]))
    return quality + float(np.mean([summary.get("p95_pointing_error_deg") or 0 for summary in summaries])) / 2


def candidate_rank(result: dict) -> tuple:
    """Prefer lower evaluation values, then lower errors/effort; retain historical reward ranking for reads."""
    if result.get("evaluation_value") is not None:
        return (-round(result["evaluation_value"], 3), -result.get("quality_tiebreak", 0),
                -result.get("effort_tiebreak", 0), -result["evaluation_value"])
    return (result["objective"], 0, 0, 0)
