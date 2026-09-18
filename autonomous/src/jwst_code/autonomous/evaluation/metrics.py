"""Episode statistics, incremental accumulation, multi-episode gates and action differences.

Read in order: telemetry readers, complete-episode analysis, online accumulation, gate aggregation, then
comparison of supplied actions. Task rules produce per-step measurements and flags; this module summarizes them.
The recorder owns output/database writes and supplies online pointing quantiles. The offline CSV reader reuses
the same accumulator without writing files. No function runs a policy or simulator.
"""

from __future__ import annotations

from collections.abc import Sequence
import csv
from itertools import groupby
import math
from typing import Any

import numpy as np
from autonomous.environment.task_rules import episode_success


# ========================================================================================================
# TELEMETRY VALUE READERS
# ========================================================================================================
def _read_scalar(record: dict[str, Any], key: str, default: float = 0.0) -> float:
    """Read a float from a scalar or one-element container, using the supplied default for a missing field."""
    value = record.get(key, default)
    if isinstance(value, str) and value.lower() in {"true", "false"}:
        value = value.lower() == "true"
    if isinstance(value, (list, tuple, np.ndarray)):
        array = np.asarray(value)
        if array.size != 1:
            raise ValueError(f"{key} must be scalar, got shape {array.shape}")
        value = array.reshape(-1)[0]
    return float(value)


def _read_flag(record: dict[str, Any], key: str) -> bool:
    """Read a telemetry flag through the scalar reader; missing fields default to false."""
    return bool(_read_scalar(record, key, 0.0))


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


# ========================================================================================================
# COMPLETE-EPISODE METRICS
# ========================================================================================================
def compute_episode_metrics(
    records: Sequence[dict[str, Any]], *, standoff_target_m=None, coverage_target=None,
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
    p95 = float(np.percentile(pointing, 95)) if pointing else math.nan
    return accumulator.summary(pointing_p95=p95)


def recompute_episode_metrics(telemetry_path) -> list[dict[str, Any]]:
    """Read complete telemetry.csv episodes in order and return derived summaries without writing files."""
    with open(telemetry_path, newline="", encoding="utf-8") as stream:
        episodes = groupby(csv.DictReader(stream), key=lambda row: int(row["episode_id"]))
        return [compute_episode_metrics(list(rows)) for _, rows in episodes]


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
        self.latest_status = "running"
        self.values = dict(
            episode_id=0, seed=0, duration_s=0.0, termination_reason="running", task_success=False,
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
        )
        for name in ("keepout", "corridor", "velocity", "angular_velocity"):
            self.values[name + "_violation_count"] = 0
        self.values["outside_range_count"] = 0

    def append(self, row):
        """Consume one post-action step and return its eligible camera error, or None."""
        metrics = self.values
        self.count += 1
        if self.count == 1:
            metrics.update(episode_id=int(_read_scalar(row, "episode_id")), seed=int(_read_scalar(row, "seed")))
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
        metrics["completed_cycles"] += int(_read_flag(row, "cycle_completed"))
        metrics["episode_return"] += _read_scalar(row, "reward")
        metrics["maneuver_reward"] += _read_scalar(row, "maneuver_reward")
        # Abort completion and its response time retain the identity-based accumulator below.
        for prefix, outcomes in (("hover", ("completed", "failed")), ("hover_inspect", ("completed", "failed")),
                                 ("abort", ("failed",)), ("return", ("failed",))):
            for outcome in outcomes:
                metrics[f"{prefix}_{outcome}_count"] += int(_read_flag(row, f"{prefix}_{outcome}_event"))
        threshold = _read_scalar(row, "coverage_target", self.coverage_target if self.coverage_target is not None else .95)
        if metrics["unique_coverage_fraction"] > threshold and not math.isfinite(metrics["time_to_coverage_target_s"]):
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
        nominal = phase in {"hold", "inspect", "hover", "complete"} and not _read_flag(row, "abort_requested")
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
        ))
        metrics["task_success"] = bool(episode_success(
            metrics["unique_coverage_fraction"], had_violation,
            metrics["abort_count"], metrics["abort_completed_count"], threshold,
        ))
        return pointing if nominal and math.isfinite(pointing) else None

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

    # Split nominal and injected-abort episodes before calculating their respective outcomes.
    nominal = [episode for episode in episodes if not episode["abort_injected"]]
    abort = [episode for episode in episodes if episode["abort_injected"]]
    standoff_values = [
        float(episode["standoff_mae_m"]) for episode in nominal if math.isfinite(float(episode["standoff_mae_m"]))
    ]
    standoff_mae = float(np.mean(standoff_values)) if standoff_values else math.nan
    abort_success_rate = float(np.mean([episode["abort_success"] for episode in abort])) if abort else math.nan
    nominal_success_rate = float(np.mean([episode["task_success"] for episode in nominal])) if nominal else math.nan
    min_nominal_coverage = min(float(episode["final_coverage"]) for episode in nominal) if nominal else math.nan

    # Aggregate flagged steps and descriptive camera statistics.
    violation_counts = {
        name: sum(episode[f"{name}_violation_count"] for episode in episodes)
        for name in ("keepout", "corridor", "velocity", "angular_velocity")
    }
    outside_range_count = sum(episode["outside_range_count"] for episode in episodes)
    aligned_fractions = [
        float(episode["camera_aligned_fraction"])
        for episode in nominal if math.isfinite(float(episode["camera_aligned_fraction"]))
    ]
    pointing_p95_values = [
        float(episode["p95_pointing_error_deg"])
        for episode in nominal if math.isfinite(float(episode["p95_pointing_error_deg"]))
    ]

    # Preserve published check keys; the standoff threshold uses the supplied fraction parameter.
    checks = {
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
            bool(nominal) and min_nominal_coverage >= coverage_target and nominal_success_rate == 1.0
        ),
    }

    return {
        "gate_green": all(checks.values()),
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
        "coverage_target": coverage_target,
        "keepout_violation_count": violation_counts["keepout"],
        "corridor_violation_count": violation_counts["corridor"],
        "velocity_violation_count": violation_counts["velocity"],
        "angular_velocity_violation_count": violation_counts["angular_velocity"],
        "outside_range_count": outside_range_count,
        "mean_camera_aligned_fraction": float(np.mean(aligned_fractions)) if aligned_fractions else math.nan,
        "worst_episode_p95_pointing_error_deg": max(pointing_p95_values) if pointing_p95_values else math.nan,
    }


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
