"""Episode statistics, incremental accumulation, multi-episode gates and action differences.

Read in order: telemetry positions, complete-episode analysis, online accumulation, gate aggregation, then
comparison of supplied actions. Task rules produce per-step measurements and flags; this module summarizes them.
The recorder owns output/database writes and supplies online pointing quantiles. The offline CSV reader reuses
the same accumulator without writing files. Regional history and its gate live in regional_metrics;
this module retains the original Total/common formulas. No function runs a policy or simulator.
"""

from __future__ import annotations

from collections.abc import Sequence
import csv
from itertools import groupby
import math
from pathlib import Path
from typing import Any

import numpy as np
from autonomous.environment.task_rules import episode_success
from autonomous.evaluation.artifact_io import (
    gate_section as _gate_section, read_flag as _read_flag, read_scalar as _read_scalar,
)
from autonomous.evaluation.regional_metrics import (
    RegionalEpisodeMetrics, compute_regional_gate, load_inspection_history,
)


# ========================================================================================================
# TELEMETRY VALUE READERS
# ========================================================================================================
def _read_position(record: dict[str, Any]) -> np.ndarray:
    """Read position_m with shape (3,), or fall back to the three flattened position fields in metres."""
    if "position_m" in record:
        value = record["position_m"]
        array = np.asarray(value, dtype=np.float64)
        if array.shape == (3,):
            return array
    return np.asarray(
        (
            _read_scalar(record, "position_x_m"), _read_scalar(record, "position_y_m"),
            _read_scalar(record, "position_z_m"),
        ),
        dtype=np.float64,
    )


# Phases whose steps count toward standoff and camera quality; retreat and return are excluded.
NOMINAL_INSPECTION_PHASES = frozenset({"hold", "inspect", "hover", "complete"})


def is_nominal_inspection_step(row: dict[str, Any]) -> bool:
    """Return whether a step belongs to the nominal standoff band used by every standoff statistic."""
    return row.get("phase") in NOMINAL_INSPECTION_PHASES and not _read_flag(row, "abort_requested")


# ========================================================================================================
# COMPLETE-EPISODE METRICS
# ========================================================================================================
def compute_episode_metrics(
    records: Sequence[dict[str, Any]], *, standoff_target_m=None, coverage_target=None, inspection_tasks=(),
) -> dict[str, Any]:
    """Rebuild a summary with the same accumulator used during flight; current CSV rows need no config file.

    Explicit target arguments support older records that lack measured standoff error or a recorded coverage
    threshold. Camera P95 uses only finite samples in the documented nominal inspection window.
    """
    if not records:
        raise ValueError("records cannot be empty")
    accumulator = OnlineEpisodeMetrics(standoff_target_m=standoff_target_m, coverage_target=coverage_target)
    pointing = []
    for row in records:
        sample = accumulator.append(row)
        if sample is not None:
            pointing.append(sample)
    accumulator.record_inspection_tasks(inspection_tasks)
    p95 = float(np.percentile(pointing, 95)) if pointing else math.nan
    return accumulator.summary(pointing_p95=p95)


def recompute_episode_metrics(telemetry_path) -> list[dict[str, Any]]:
    """Replay measured steps and any identity-matched task sidecar, including commands between two rows."""
    path = Path(telemetry_path)
    histories = load_inspection_history(path.parent)
    with open(telemetry_path, newline="", encoding="utf-8") as stream:
        episodes = groupby(csv.DictReader(stream), key=lambda row: int(row["episode_id"]))
        return [compute_episode_metrics(list(rows), inspection_tasks=histories.get(episode, ()))
                for episode, rows in episodes]


# ========================================================================================================
# INCREMENTAL EPISODE METRICS
# ========================================================================================================
class OnlineEpisodeMetrics:
    """Accumulate ordered steps once; return summary snapshots without file I/O or simulator dependencies.

    The recorder retains eligible pointing samples for exact P95. Offline replay uses the same append/summary
    functions. Safety counts measure violating control steps; abort response time is the slowest completed retreat.
    """

    def __init__(self, *, standoff_target_m=None, coverage_target=None):
        """Initialize episode totals and the small amount of state needed between consecutive steps."""
        self.standoff_target_m = standoff_target_m
        self.coverage_target = coverage_target
        self.count = self.error_count = self.camera_count = self.aligned_count = 0
        self.error_sum = self.error_max = 0.0
        self.previous_position = None
        self.previous_phase = None
        self.abort_time = None
        self.active_abort_id = 0
        self.completed_abort_id = 0
        self.recovery_ids = set()
        self.completed_recovery_ids = set()
        self.failed_recovery_ids = set()
        self.previous_contact = False
        self.latest_status = "running"
        self.values = dict(
            episode_id=0, seed=0, duration_s=0.0, termination_reason="running", task_success=False,
            inspection_target="whole",
            manual_assisted=False, manual_steps=0, automatic_steps=0,
            recovery_count=0, recovery_steps=0, recovery_completed_count=0, recovery_failed_count=0,
            recovery_state="idle", recovery_failure="", collision_count=0, collision_steps=0,
            collision_monitor_available=False, safety_failed=False,
            final_coverage=0.0, time_to_coverage_target_s=math.nan, nbv_goals_reached=0,
            min_range_m=math.inf, max_speed_mps=0.0, max_angular_speed_radps=0.0, path_length_m=0.0,
            translation_effort_ns=0.0, attitude_effort_nms=0.0,
            abort_injected=False, abort_success=False, abort_response_time_s=math.nan,
            hover_count=0, hover_steps=0,
            hover_completed_count=0, hover_failed_count=0,
            hover_inspect_completed_count=0, hover_inspect_failed_count=0,
            abort_failed_count=0, return_failed_count=0, maneuver_reward=0.0,
            abort_count=0, abort_steps=0, abort_completed_count=0, return_to_inspect_count=0,
            episode_return=0.0, completed_cycles=0, unique_coverage_fraction=0.0,
            mirror_coverage_fraction=None, sunshield_coverage_fraction=None,
        )
        for name in ("keepout", "corridor", "velocity", "angular_velocity"):
            self.values[name + "_violation_count"] = 0
        self.values["outside_range_count"] = 0
        self.regional = RegionalEpisodeMetrics(self.values)

    def append(self, row):
        """Consume one post-action step and return its eligible camera error, or None."""
        metrics = self.values
        self.count += 1
        if self.count == 1:
            metrics.update(episode_id=int(_read_scalar(row, "episode_id")), seed=int(_read_scalar(row, "seed")))
            metrics["inspection_target"] = row.get("inspection_target") or "whole"
        if (row.get("inspection_target") or "whole") != metrics["inspection_target"]:
            raise ValueError("Inspection target cannot change inside an episode")
        regional = metrics["inspection_target"] != "whole"
        metrics["manual_assisted"] |= _read_flag(row, "manual_assisted") or row.get("control_mode") == "manual"
        metrics["manual_steps"] += int(row.get("control_mode") == "manual")
        metrics["automatic_steps"] = self.count - metrics["manual_steps"]
        self._record_recovery(row)
        detected = _read_flag(row, "collision_detected")
        metrics["collision_monitor_available"] |= _read_flag(row, "collision_monitor_available")
        metrics["collision_steps"] += int(detected)
        metrics["collision_count"] += int(detected and not self.previous_contact)
        self.previous_contact = detected
        metrics["duration_s"] += _read_scalar(row, "dt_s")
        self.set_outcome(row.get("episode_status", "running"), row.get("termination_reason"))

        # Count recorded phase rows; each contiguous hover segment starts one hover. Outer orbit and return
        # are separate phases, so neither contributes to outward-retreat steps. Pause produces no new row.
        phase = row.get("phase")
        if phase == "hover":
            metrics["hover_count"] += int(self.previous_phase != "hover")
            metrics["hover_steps"] += 1
        elif phase == "abort":
            metrics["abort_steps"] += 1
        self.previous_phase = phase

        # Coverage and events are step facts. Cumulative values are computed here, never copied from UI caches.
        metrics["final_coverage"] = _read_scalar(row, "coverage_fraction")
        metrics["unique_coverage_fraction"] = _read_scalar(row, "unique_coverage_fraction", metrics["final_coverage"])
        for name in ("mirror_coverage_fraction", "sunshield_coverage_fraction"):
            value = math.nan if row.get(name) in (None, "") else _read_scalar(row, name)
            if math.isfinite(value):
                metrics[name] = value
        metrics["completed_cycles"] += int(_read_flag(row, "cycle_completed"))
        metrics["episode_return"] += _read_scalar(row, "reward")
        metrics["maneuver_reward"] += _read_scalar(row, "maneuver_reward")
        # Abort completion and its response time retain the identity-based accumulator below.
        for prefix, outcomes in (("hover", ("completed", "failed")), ("hover_inspect", ("completed", "failed")),
                                 ("abort", ("failed",)), ("return", ("failed",))):
            for outcome in outcomes:
                metrics[f"{prefix}_{outcome}_count"] += int(_read_flag(row, f"{prefix}_{outcome}_event"))
        threshold = (math.nan if regional else _read_scalar(
            row, "coverage_target", self.coverage_target if self.coverage_target is not None else .95))
        fresh_regions = row.get("inspection_task_semantics") == "fresh_region_visit_v1"
        if (not regional and (row.get("inspection_mode") != "segment_total_nbv" or fresh_regions)
                and metrics["unique_coverage_fraction"] > threshold
                and not math.isfinite(metrics["time_to_coverage_target_s"])):
            metrics["time_to_coverage_target_s"] = metrics["duration_s"]

        # Physical extrema and path length use the recorded state, including all maneuver phases.
        distance = _read_scalar(row, "range_m")
        metrics["min_range_m"] = min(metrics["min_range_m"], distance)
        metrics["max_speed_mps"] = max(metrics["max_speed_mps"], _read_scalar(row, "speed_mps"))
        metrics["max_angular_speed_radps"] = max(
            metrics["max_angular_speed_radps"], _read_scalar(row, "angular_speed_radps"),
        )
        position = _read_position(row)
        if self.previous_position is not None:
            metrics["path_length_m"] += float(np.linalg.norm(position - self.previous_position))
        self.previous_position = position

        # Include manual hover in inspection quality; retreat/return remain outside the nominal distance band.
        nominal = is_nominal_inspection_step(row)
        pointing = _read_scalar(row, "camera_pointing_error_deg", math.nan)
        if nominal:
            if "standoff_error_m" in row:
                error = _read_scalar(row, "standoff_error_m")
            elif self.standoff_target_m is not None:
                error = abs(distance - self.standoff_target_m)
            else:
                raise ValueError("Telemetry needs standoff_error_m for independent evaluation")
            self.error_sum += error
            self.error_max = max(self.error_max, error)
            self.error_count += 1
            if math.isfinite(pointing):
                self.camera_count += 1
                self.aligned_count += int(_read_flag(row, "camera_aligned"))

        for name in ("translation_effort_ns", "attitude_effort_nms"):
            value = _read_scalar(row, name, math.nan)
            if math.isfinite(value):
                metrics[name] += value
        metrics["nbv_goals_reached"] += int(_read_flag(row, "nbv_goal_reached_event"))
        for name in ("keepout", "corridor", "velocity", "angular_velocity"):
            metrics[name + "_violation_count"] += int(_read_flag(row, name + "_violation"))
        metrics["outside_range_count"] += int(_read_flag(row, "outside_range"))
        self._record_abort_events(row)
        had_violation = any(metrics[name] for name in (
            "keepout_violation_count", "corridor_violation_count", "velocity_violation_count",
            "angular_velocity_violation_count", "outside_range_count",
            "collision_steps",
        ))
        metrics["safety_failed"] |= had_violation or _read_flag(row, "safety_failed")
        metrics["task_success"] = bool(episode_success(
            metrics["unique_coverage_fraction"], metrics["safety_failed"],
            metrics["abort_count"], metrics["abort_completed_count"], threshold,
        ))
        self.regional.append(row)
        if regional or metrics["manual_assisted"]:
            metrics["task_success"] = None  # Regional or assisted flights do not qualify the autonomous gate.
        return pointing if nominal and math.isfinite(pointing) else None

    def record_inspection_tasks(self, tasks):
        """Attach command history without adding a physics step or changing the original Total result."""
        self.regional.record_inspection_tasks(tasks)

    def _record_recovery(self, row):
        """Count physical recovery rows and identity-bound outcomes without clearing earlier failures."""
        metrics = self.values
        state = row.get("recovery_state") or "idle"
        event = row.get("recovery_event") or ""
        # A runtime error can amend the last valid row; never add an unrecorded physics step.
        recovering = (state in {"retreat", "return", "outer_orbit"} or event == "completed"
                      or event == "failed" and row.get("phase") in {"abort", "return"})
        metrics["recovery_steps"] += int(recovering and row.get("control_mode") != "manual")
        self.record_recovery_outcome(row)

    def record_recovery_outcome(self, row):
        """Set identity-bound recovery outcomes, including a runtime failure without another valid step."""
        metrics = self.values
        state = row.get("recovery_state") or "idle"
        event = row.get("recovery_event") or ""
        identity = int(_read_scalar(row, "recovery_id") or 0) if row.get("recovery_id") not in (None, "") else 0
        metrics["recovery_state"] = state
        metrics["recovery_failure"] = row.get("recovery_failure") or metrics["recovery_failure"]
        if identity:
            self.recovery_ids.add(identity)
            if event == "completed":
                self.completed_recovery_ids.add(identity)
            if event == "failed":
                self.failed_recovery_ids.add(identity)
        metrics["recovery_count"] = len(self.recovery_ids)
        metrics["recovery_completed_count"] = len(self.completed_recovery_ids)
        metrics["recovery_failed_count"] = len(self.failed_recovery_ids)

    def _record_abort_events(self, row):
        """Pair each retreat start with one completion; repeated success flags cannot count twice."""
        metrics = self.values
        trigger = _read_flag(row, "abort_trigger_event")
        if "abort_id" not in row and not metrics["abort_count"]:
            trigger |= _read_flag(row, "abort_requested")
        if trigger:
            metrics["abort_count"] += 1
            self.active_abort_id = int(_read_scalar(row, "abort_id", metrics["abort_count"]))
            self.abort_time = metrics["duration_s"]
        completed = _read_flag(row, "abort_completed_event" if "abort_completed_event" in row else "abort_success")
        if completed and self.active_abort_id > self.completed_abort_id:
            metrics["abort_completed_count"] += 1
            self.completed_abort_id = self.active_abort_id
            response = metrics["duration_s"] - self.abort_time
            previous = metrics["abort_response_time_s"]
            metrics["abort_response_time_s"] = max(previous, response) if math.isfinite(previous) else response
        metrics["abort_injected"] = metrics["abort_count"] > 0
        metrics["abort_success"] = metrics["abort_injected"] and metrics["abort_count"] == metrics["abort_completed_count"]
        metrics["return_to_inspect_count"] += int(_read_flag(row, "return_completed_event"))

    def set_outcome(self, status, reason=None):
        """Update lifecycle metadata without inventing a physics step or altering accumulated measurements."""
        self.latest_status = status or "running"
        self.values["termination_reason"] = reason or "running"

    def summary(self, *, pointing_p95=math.nan, partial=None, reason=None):
        """Return dynamic totals; completion status is independent of whether the mission met its objective."""
        if not self.count:
            return None
        result = dict(
            self.values,
            standoff_mae_m=self.error_sum / self.error_count if self.error_count else math.nan,
            standoff_max_error_m=self.error_max if self.error_count else math.nan,
            p95_pointing_error_deg=pointing_p95,
            camera_aligned_fraction=self.aligned_count / self.camera_count if self.camera_count else math.nan,
            partial=self.latest_status in {"stopped", "failed", "interrupted"} if partial is None else bool(partial),
            episode_status=self.latest_status, steps=self.count,
        )
        self.regional.update_summary(result)
        if reason:
            result["termination_reason"] = reason
        return result


# ========================================================================================================
# MULTI-EPISODE GATE AGGREGATION
# ========================================================================================================
def compute_gate_summary(
    episodes: Sequence[dict[str, Any]], *, standoff_target_m: float, min_episodes: int = 100,
    standoff_fraction_limit: float = 0.05, coverage_target: float = 0.35, require_abort_episode: bool = True,
) -> dict[str, Any]:
    """Aggregate episode summaries and evaluate the existing mission acceptance checks.

    Nominal episodes supply distance/coverage success metrics; injected-abort episodes supply abort success.
    All five safety counts include every supplied episode, including retreat and return phases.
    Camera statistics are reported but do not add a gate condition.
    The caller decides whether a run is complete and eligible for this evaluation.
    """
    if not episodes:
        raise ValueError("episodes cannot be empty")
    targets = {episode.get("inspection_target") or "whole" for episode in episodes}
    regional_section = compute_regional_gate(episodes)
    regional = regional_section["applicable"]
    assisted = any(_read_flag(episode, "manual_assisted") for episode in episodes)

    # Split nominal and injected-abort episodes before calculating their respective outcomes.
    nominal = [episode for episode in episodes if not episode["abort_injected"]]
    abort = [episode for episode in episodes if episode["abort_injected"]]
    standoff_values = [
        float(episode["standoff_mae_m"]) for episode in nominal
        if episode.get("standoff_mae_m") is not None and math.isfinite(float(episode["standoff_mae_m"]))
    ]
    standoff_mae = float(np.mean(standoff_values)) if standoff_values else math.nan
    abort_success_rate = float(np.mean([episode["abort_success"] for episode in abort])) if abort else math.nan
    total_nominal = []
    for episode in nominal:
        if episode.get("inspection_target", "whole") != "whole":
            continue
        evidence = episode.get("inspection_evidence", {})
        if episode.get("inspection_tasks") or episode.get("inspection_task_count", 0):
            if evidence.get("mode_steps", {}).get("total_nbv", 0) and evidence.get("total_progress"):
                total_nominal.append({**episode, **evidence["total_progress"]})
        elif episode.get("inspection_mode") != "segment_total_nbv":
            total_nominal.append(episode)
    total_applicable = (bool(total_nominal) or not regional or any(
        episode.get("inspection_target", "whole") == "whole"
        and episode.get("inspection_evidence", {}).get("mode_steps", {}).get("total_nbv", 0) for episode in episodes))
    nominal_success_rate = (float(np.mean([episode["task_success"] for episode in total_nominal]))
                            if total_nominal and not assisted else math.nan)
    min_nominal_coverage = (min(float(episode["final_coverage"]) for episode in total_nominal)
                            if total_nominal else math.nan)

    # Aggregate flagged steps and descriptive camera statistics.
    violation_counts = {
        name: sum(episode[f"{name}_violation_count"] for episode in episodes)
        for name in ("keepout", "corridor", "velocity", "angular_velocity")
    }
    outside_range_count = sum(episode["outside_range_count"] for episode in episodes)
    collision_steps = sum(episode.get("collision_steps", 0) for episode in episodes)
    collision_count = sum(episode.get("collision_count", 0) for episode in episodes)
    contact_available = any(_read_flag(episode, "collision_monitor_available") for episode in episodes)
    safety_failed = (any(violation_counts.values()) or bool(outside_range_count or collision_steps)
                     or any(_read_flag(episode, "safety_failed") for episode in episodes))
    aligned_fractions = [
        float(episode["camera_aligned_fraction"])
        for episode in nominal if episode.get("camera_aligned_fraction") is not None
        and math.isfinite(float(episode["camera_aligned_fraction"]))
    ]
    pointing_p95_values = [
        float(episode["p95_pointing_error_deg"])
        for episode in nominal if episode.get("p95_pointing_error_deg") is not None
        and math.isfinite(float(episode["p95_pointing_error_deg"]))
    ]

    # Preserve published check keys; the standoff threshold uses the supplied fraction parameter.
    checks = {
        "no_recorded_safety_failure": not safety_failed,
        "episode_count": len(episodes) >= min_episodes,
        "has_nominal_episode": bool(nominal),
        "has_abort_episode": bool(abort) or not require_abort_episode,
        "zero_keepout_violations": violation_counts["keepout"] == 0,
        "zero_corridor_violations": violation_counts["corridor"] == 0,
        "zero_velocity_violations": violation_counts["velocity"] == 0,
        "zero_angular_velocity_violations": violation_counts["angular_velocity"] == 0,
        "zero_outside_range_violations": outside_range_count == 0,
        "abort_success_100_percent": (
            bool(abort) and abort_success_rate == 1.0 or (not require_abort_episode and not abort)
        ),
        "standoff_mae_within_5_percent": (
            math.isfinite(standoff_mae) and standoff_mae <= standoff_target_m * standoff_fraction_limit
        ),
        "nominal_coverage_floor": (
            bool(total_nominal) and min_nominal_coverage >= coverage_target and nominal_success_rate == 1.0
        ),
    }
    if not total_applicable or assisted:
        checks["nominal_coverage_floor"] = None
    if contact_available or collision_steps:
        checks["zero_detected_collisions"] = collision_steps == 0

    common_checks = {key: value for key, value in checks.items() if key != "nominal_coverage_floor"}
    sample_checks = {key: checks[key] for key in ("episode_count", "has_nominal_episode", "has_abort_episode")}
    common_failed = (safety_failed or bool(abort) and not checks["abort_success_100_percent"]
                     or math.isfinite(standoff_mae) and not checks["standoff_mae_within_5_percent"])
    common_status = ("failed" if common_failed else "incomplete"
                     if not all(sample_checks.values()) or not math.isfinite(standoff_mae) else "passed")
    common_section = _gate_section(True, common_checks, status=common_status, safety_passed=not safety_failed,
                                   qualification_sample_checks=sample_checks,
                                   reason="Qualification sample requirements are incomplete" if common_status == "incomplete" else "")
    total_interrupted = (regional and bool(total_nominal) and not checks["nominal_coverage_floor"]
                         and any(episode.get("interrupted") for episode in total_nominal))
    total_reason = ("Total NBV was interrupted before reaching its coverage target" if total_interrupted else
                    "" if total_applicable else "No Total NBV inspection was performed")
    total_section = _gate_section(total_applicable, {"nominal_coverage_floor": checks["nominal_coverage_floor"]},
                                  status="incomplete" if total_interrupted else None, reason=total_reason,
                                  nominal_episode_count=len(total_nominal), min_nominal_coverage=min_nominal_coverage,
                                  nominal_success_rate=nominal_success_rate, coverage_target=coverage_target)
    sections = {"common": common_section, "total": total_section, "regional": regional_section}
    relevant = [section for section in sections.values() if section["applicable"]]
    incomplete = any(section["status"] in {"incomplete", "unavailable"} for section in relevant)
    applicable = not assisted and not incomplete
    gate_green = (False if safety_failed or any(section["status"] == "failed" for section in relevant)
                  else None if assisted or incomplete else all(section["passed"] for section in relevant))
    if assisted and not safety_failed:
        gate_green = None
    elif not regional and not assisted:
        gate_green, applicable = all(checks.values()), True  # Published pure Total acceptance stays unchanged.
    return {
        "schema": "jwst-gate-v2", "sections": sections,
        "gate_green": gate_green, "applicable": applicable,
        "safety_failed": bool(safety_failed), "collision_monitor_available": contact_available,
        "collision_steps": collision_steps, "collision_count": collision_count,
        "reason": ("Manual assistance; this run is not an autonomous qualification" if assisted else
                   regional_section["reason"] if regional and regional_section["status"] != "passed" else ""),
        "inspection_targets": sorted(targets),
        "checks": checks,
        "episode_count": len(episodes),
        "required_episode_count": min_episodes,
        "nominal_episode_count": len(nominal),
        "abort_episode_count": len(abort),
        "nominal_success_rate": nominal_success_rate,
        "abort_success_rate": abort_success_rate,
        "mean_standoff_mae_m": standoff_mae,
        "standoff_limit_m": standoff_target_m * standoff_fraction_limit,
        "min_nominal_coverage": min_nominal_coverage,
        "coverage_target": coverage_target if total_applicable else None,
        "keepout_violation_count": violation_counts["keepout"],
        "corridor_violation_count": violation_counts["corridor"],
        "velocity_violation_count": violation_counts["velocity"],
        "angular_velocity_violation_count": violation_counts["angular_velocity"],
        "outside_range_count": outside_range_count,
        "mean_camera_aligned_fraction": float(np.mean(aligned_fractions)) if aligned_fractions else math.nan,
        "worst_episode_p95_pointing_error_deg": max(pointing_p95_values) if pointing_p95_values else math.nan,
    }


# ========================================================================================================
# BOOTSTRAP CONFIDENCE INTERVALS
# ========================================================================================================
def bootstrap_mean_ci(values, *, resamples: int = 1000, level: float = 0.95, seed: int = 0):
    """Return (mean, low, high) from a percentile bootstrap over episodes; bounds are NaN below two samples.

    The resampling unit is the episode. One function serves the pilot (I.4) and the full evaluation (J.5).
    """
    values = np.asarray([v for v in values if math.isfinite(float(v))], dtype=float)
    if not values.size:
        return math.nan, math.nan, math.nan
    point = float(values.mean())
    if values.size < 2:
        return point, math.nan, math.nan
    rng = np.random.default_rng(seed)
    means = values[rng.integers(0, values.size, (resamples, values.size))].mean(axis=1)
    tail = (1.0 - level) / 2.0 * 100.0
    return point, float(np.percentile(means, tail)), float(np.percentile(means, 100.0 - tail))


def bootstrap_gap_ci(baseline, treatment, *, paired: bool, resamples: int = 1000, level: float = 0.95,
                     seed: int = 0):
    """Return (gap, low, high) for mean(treatment) - mean(baseline) with a percentile episode bootstrap.

    Paired inputs must be aligned (same seed at the same index) and are resampled jointly; unpaired inputs
    are resampled independently. Non-finite values are dropped (pairwise when paired).
    """
    a, b = np.asarray(baseline, dtype=float), np.asarray(treatment, dtype=float)
    if paired:
        if a.shape != b.shape:
            raise ValueError("Paired bootstrap needs aligned arrays of equal length")
        keep = np.isfinite(a) & np.isfinite(b)
        a, b = a[keep], b[keep]
    else:
        a, b = a[np.isfinite(a)], b[np.isfinite(b)]
    if not a.size or not b.size:
        return math.nan, math.nan, math.nan
    gap = float(b.mean() - a.mean())
    if min(a.size, b.size) < 2:
        return gap, math.nan, math.nan
    rng = np.random.default_rng(seed)
    if paired:
        index = rng.integers(0, a.size, (resamples, a.size))
        gaps = (b[index] - a[index]).mean(axis=1)
    else:
        gaps = (b[rng.integers(0, b.size, (resamples, b.size))].mean(axis=1)
                - a[rng.integers(0, a.size, (resamples, a.size))].mean(axis=1))
    tail = (1.0 - level) / 2.0 * 100.0
    return gap, float(np.percentile(gaps, tail)), float(np.percentile(gaps, 100.0 - tail))


# ========================================================================================================
# ROBUST PAIRED STATISTICS: MEDIAN, INTERQUARTILE MEAN, WILCOXON SIGNED-RANK, HOLM CORRECTION
# ========================================================================================================
# Per-seed paired differences are summarized by the median and the interquartile mean with bootstrap intervals; H0 is
# tested with the Wilcoxon signed-rank test, and the number of comparisons and the multiple-comparison correction are
# reported with the result.
def interquartile_mean(values) -> float:
    """Mean of the middle half: floor(n/4) values are dropped at each end (scipy trim_mean with 0.25).

    For n < 4 nothing is trimmed and the result is the plain mean. Non-finite values are ignored.
    """
    finite = np.sort(np.asarray([v for v in values if math.isfinite(float(v))], dtype=float))
    if not finite.size:
        return math.nan
    cut = finite.size // 4
    return float(finite[cut:finite.size - cut].mean())


def bootstrap_statistic_ci(values, statistic, *, resamples: int = 1000, level: float = 0.95, seed: int = 0):
    """Return (statistic, low, high) from a percentile bootstrap of any one-sample statistic.

    values are per-pair differences (or per-episode values); the resampling unit is the pair. Bounds are NaN
    below two samples, as in bootstrap_mean_ci.
    """
    values = np.asarray([v for v in values if math.isfinite(float(v))], dtype=float)
    if not values.size:
        return math.nan, math.nan, math.nan
    point = float(statistic(values))
    if values.size < 2:
        return point, math.nan, math.nan
    rng = np.random.default_rng(seed)
    draws = values[rng.integers(0, values.size, (resamples, values.size))]
    estimates = np.asarray([statistic(row) for row in draws], dtype=float)
    tail = (1.0 - level) / 2.0 * 100.0
    return point, float(np.percentile(estimates, tail)), float(np.percentile(estimates, 100.0 - tail))


def _average_ranks(values: np.ndarray) -> np.ndarray:
    """Ranks 1..n of values in ascending order, ties sharing their average rank."""
    order = np.argsort(values, kind="mergesort")
    ranks = np.empty(values.size, dtype=float)
    sorted_values = values[order]
    start = 0
    while start < values.size:
        stop = start
        while stop + 1 < values.size and sorted_values[stop + 1] == sorted_values[start]:
            stop += 1
        ranks[order[start:stop + 1]] = (start + stop) / 2.0 + 1.0
        start = stop + 1
    return ranks


def wilcoxon_signed_rank(differences, *, exact_max_pairs: int = 50) -> dict[str, Any]:
    """Two-sided Wilcoxon signed-rank test of H0: the paired differences are symmetric about zero.

    Zero differences are dropped before ranking (Wilcoxon's convention, scipy's zero_method="wilcox"); tied
    magnitudes share their average rank. With at most exact_max_pairs nonzero pairs and no tied magnitudes the
    p-value is exact (the null distribution of W+ by enumeration of rank sums); otherwise it is the normal
    approximation with the tie correction of the variance and no continuity correction. The statistic is
    min(W+, W-). Returns n_pairs, n_nonzero, w_plus, w_minus, statistic, z (NaN when exact), p_value, method.
    """
    finite = np.asarray([v for v in differences if math.isfinite(float(v))], dtype=float)
    nonzero = finite[finite != 0]
    n = int(nonzero.size)
    result = {"n_pairs": int(finite.size), "n_nonzero": n, "w_plus": 0.0, "w_minus": 0.0, "statistic": 0.0,
              "z": math.nan, "p_value": math.nan, "method": "no pairs"}
    if not finite.size:
        return result
    if n == 0:
        return {**result, "p_value": 1.0, "method": "all differences zero"}
    magnitudes = np.abs(nonzero)
    ranks = _average_ranks(magnitudes)
    w_plus, w_minus = float(ranks[nonzero > 0].sum()), float(ranks[nonzero < 0].sum())
    statistic = min(w_plus, w_minus)
    _, tie_counts = np.unique(magnitudes, return_counts=True)
    tied = bool((tie_counts > 1).any())
    if n <= exact_max_pairs and not tied:
        # counts[s] = number of sign assignments whose positive ranks sum to s (subset sums of 1..n).
        total = n * (n + 1) // 2
        counts = [1] + [0] * total
        for rank in range(1, n + 1):
            for value in range(total, rank - 1, -1):
                counts[value] += counts[value - rank]
        observed = int(round(w_plus))
        lower = sum(counts[:observed + 1])
        upper = sum(counts[observed:])
        p_value = min(1.0, 2.0 * min(lower, upper) / float(2 ** n))
        return {**result, "w_plus": w_plus, "w_minus": w_minus, "statistic": statistic, "p_value": p_value,
                "method": "exact"}
    mean = n * (n + 1) / 4.0
    variance = n * (n + 1) * (2 * n + 1) / 24.0 - float(((tie_counts ** 3) - tie_counts).sum()) / 48.0
    z = (w_plus - mean) / math.sqrt(variance) if variance > 0 else 0.0
    p_value = min(1.0, math.erfc(abs(z) / math.sqrt(2.0)))
    return {**result, "w_plus": w_plus, "w_minus": w_minus, "statistic": statistic, "z": z, "p_value": p_value,
            "method": "normal approximation" + (" with tie correction" if tied else "")}


def holm_adjust(p_values) -> list[float]:
    """Holm-Bonferroni step-down adjusted p-values in the input order; NaN entries stay NaN and do not count.

    With m finite p-values sorted ascending, the k-th (1-based) is multiplied by m - k + 1, capped at 1 and made
    non-decreasing. A hypothesis is rejected at family-wise level alpha when its adjusted p-value is <= alpha.
    """
    values = [float(p) for p in p_values]
    finite = sorted((p, index) for index, p in enumerate(values) if math.isfinite(p))
    adjusted = [math.nan] * len(values)
    m, running = len(finite), 0.0
    for k, (p, index) in enumerate(finite):
        running = max(running, min(1.0, (m - k) * p))
        adjusted[index] = running
    return adjusted


# ========================================================================================================
# COMPARISON OF SUPPLIED ACTIONS
# ========================================================================================================
def compare_actions(realtime, pathtraced, ground_truth):
    """Return per-axis differences of three finite normalized action batches with matching shape (N, 6).

    Callers supply actions from equivalent policy histories. These single-step differences do not run a model,
    estimate trajectory-level R2P performance or determine mission success.
    """
    values = [np.asarray(a, dtype=float) for a in (realtime, pathtraced, ground_truth)]
    if any(a.ndim != 2 or a.shape[1] != 6 or not np.isfinite(a).all() for a in values):
        raise ValueError("Actions must be finite arrays with shape (N, 6)")
    if not (values[0].shape == values[1].shape == values[2].shape):
        raise ValueError("Action batches must have matching shapes")
    rt, pt, truth = values
    return {
        "realtime_minus_truth": rt - truth,
        "pathtraced_minus_truth": pt - truth,
        "pathtraced_minus_realtime": pt - rt,
    }
