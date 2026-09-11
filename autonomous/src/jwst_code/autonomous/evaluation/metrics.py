"""Batch and incremental episode metrics, plus mission gate aggregation."""

from __future__ import annotations

from collections.abc import Sequence
import math
from typing import Any

import numpy as np


# =============================================================================
# TELEMETRY VALUE HELPERS
# =============================================================================
def _number(record: dict[str, Any], key: str, default: float = 0.0) -> float:
    value = record.get(key, default)
    if isinstance(value, (list, tuple, np.ndarray)):
        array = np.asarray(value)
        if array.size != 1:
            raise ValueError(f"{key} must be scalar, got shape {array.shape}")
        value = array.reshape(-1)[0]
    return float(value)


def _flag(record: dict[str, Any], key: str) -> bool:
    return bool(_number(record, key, 0.0))


def _count_flags(records: Sequence[dict[str, Any]], key: str) -> int:
    return sum(_flag(record, key) for record in records)


def _position(record: dict[str, Any]) -> np.ndarray:
    if "position_m" in record:
        value = record["position_m"]
        array = np.asarray(value, dtype=np.float64)
        if array.shape == (3,):
            return array
    return np.asarray(
        (
            _number(record, "position_x_m"),
            _number(record, "position_y_m"),
            _number(record, "position_z_m"),
        ),
        dtype=np.float64,
    )


def _series(
    records: Sequence[dict[str, Any]],
    key: str,
    default: float = 0.0,
) -> np.ndarray:
    """Return one scalar telemetry field as a float array."""

    return np.asarray([_number(record, key, default) for record in records])


def _finite_total(records: Sequence[dict[str, Any]], key: str) -> float:
    """Sum finite per-step effort samples."""

    values = _series(records, key, math.nan)
    return float(values[np.isfinite(values)].sum())


def _camera_summary(
    records: Sequence[dict[str, Any]], inspection_mask: np.ndarray
) -> dict[str, float]:
    """Summarize target pointing during nominal hold and inspection."""

    errors = _series(records, "camera_pointing_error_deg", math.nan)
    valid = inspection_mask & np.isfinite(errors)
    if not valid.any():
        return {
            "p95_pointing_error_deg": math.nan,
            "camera_aligned_fraction": math.nan,
        }
    aligned = np.asarray(
        [_flag(record, "camera_aligned") for record in records]
    )
    return {
        "p95_pointing_error_deg": float(np.percentile(errors[valid], 95)),
        "camera_aligned_fraction": float(aligned[valid].mean()),
    }


def _abort_summary(
    records: Sequence[dict[str, Any]], elapsed_time: np.ndarray
) -> dict[str, Any]:
    """Summarize an injected abort and its time to safe completion."""

    abort_requested = np.asarray(
        [_flag(record, "abort_requested") for record in records]
    )
    trigger_indices = [
        index
        for index, record in enumerate(records)
        if _flag(record, "abort_trigger_event")
    ]
    if not trigger_indices:
        trigger_indices = list(np.flatnonzero(abort_requested)[:1])

    response_time = math.nan
    if trigger_indices:
        trigger_index = trigger_indices[0]
        success_indices = [
            index
            for index in range(trigger_index, len(records))
            if _flag(records[index], "abort_success")
        ]
        if success_indices:
            response_time = float(
                elapsed_time[success_indices[0]] - elapsed_time[trigger_index]
            )

    return {
        "abort_injected": bool(trigger_indices) or bool(abort_requested.any()),
        "abort_success": any(
            _flag(record, "abort_success") for record in records
        ),
        "abort_response_time_s": response_time,
    }


# =============================================================================
# EPISODE METRICS
# =============================================================================
def compute_episode_metrics(
    records: Sequence[dict[str, Any]],
    *,
    standoff_target_m: float,
    coverage_target: float,
) -> dict[str, Any]:
    """Calculate one compact, nonredundant episode summary.

    Standoff stability is evaluated only after the spacecraft first enters a
    hold/inspect phase. Camera alignment uses the same nominal inspection
    window, so approach and abort maneuvers do not distort inspection quality.
    """

    if not records:
        raise ValueError("records cannot be empty")

    first = records[0]
    last = records[-1]
    positions = np.stack([_position(record) for record in records])
    ranges = np.asarray(
        [
            _number(record, "range_m", np.linalg.norm(position))
            for record, position in zip(records, positions, strict=True)
        ]
    )
    speeds = _series(records, "speed_mps")
    angular_speeds = _series(records, "angular_speed_radps")
    coverage = _series(records, "coverage_fraction")
    phases = [str(record.get("phase", "")) for record in records]
    abort_requested = np.asarray(
        [_flag(record, "abort_requested") for record in records]
    )
    standoff_mask = np.asarray(
        [phase in {"hold", "inspect", "complete"} for phase in phases]
    ) & ~abort_requested
    standoff_errors = np.abs(ranges[standoff_mask] - standoff_target_m)

    segment_lengths = (
        np.linalg.norm(np.diff(positions, axis=0), axis=1)
        if len(positions) > 1
        else np.zeros(0)
    )
    path_length = float(segment_lengths.sum())
    dt_values = _series(records, "dt_s")
    elapsed_time = np.cumsum(dt_values)
    coverage_hits = np.flatnonzero(coverage >= coverage_target)
    time_to_coverage = (
        float(elapsed_time[coverage_hits[0]])
        if coverage_hits.size
        else math.nan
    )
    task_success = any(_flag(record, "task_success") for record in records)
    reason = str(last.get("termination_reason", ""))
    if not reason:
        reason = "running"

    return {
        # Basic result
        "episode_id": int(_number(first, "episode_id", 0)),
        "seed": int(_number(first, "seed", 0)),
        "duration_s": float(elapsed_time[-1]),
        "termination_reason": reason,
        "task_success": task_success,
        # Inspection result
        "final_coverage": float(coverage[-1]),
        "time_to_coverage_target_s": time_to_coverage,
        "nbv_goals_reached": _count_flags(
            records, "nbv_goal_reached_event"
        ),
        # Distance control
        "min_range_m": float(ranges.min()),
        "standoff_mae_m": (
            float(standoff_errors.mean()) if standoff_errors.size else math.nan
        ),
        "standoff_max_error_m": (
            float(standoff_errors.max()) if standoff_errors.size else math.nan
        ),
        # Camera control
        **_camera_summary(records, standoff_mask),
        # Motion
        "max_speed_mps": float(speeds.max()),
        "max_angular_speed_radps": float(angular_speeds.max()),
        "path_length_m": path_length,
        # Control effort
        "translation_effort_ns": _finite_total(
            records, "translation_effort_ns"
        ),
        "attitude_effort_nms": _finite_total(
            records, "attitude_effort_nms"
        ),
        # Abort
        **_abort_summary(records, elapsed_time),
        # Safety violations
        "keepout_violation_count": _count_flags(
            records, "keepout_violation"
        ),
        "corridor_violation_count": _count_flags(
            records, "corridor_violation"
        ),
        "velocity_violation_count": _count_flags(
            records, "velocity_violation"
        ),
        "angular_velocity_violation_count": _count_flags(
            records, "angular_velocity_violation"
        ),
    }


# =============================================================================
# INCREMENTAL EPISODE METRICS
# =============================================================================
class OnlineEpisodeMetrics:
    """Constant-memory counterpart of compute_episode_metrics; quantiles live on disk."""

    def __init__(self, *, standoff_target_m, coverage_target):
        self.standoff = standoff_target_m
        self.target = coverage_target
        self.count = self.error_count = self.camera_count = self.aligned_count = 0
        self.error_sum = self.error_max = 0.0
        self.previous_position = None
        self.abort_time = None
        self.values = dict(episode_id=0, seed=0, duration_s=0., termination_reason="running",
                           task_success=False, final_coverage=0., time_to_coverage_target_s=math.nan,
                           nbv_goals_reached=0, min_range_m=math.inf, max_speed_mps=0.,
                           max_angular_speed_radps=0., path_length_m=0., translation_effort_ns=0.,
                           attitude_effort_nms=0., abort_injected=False, abort_success=False,
                           abort_response_time_s=math.nan, episode_return=0., completed_cycles=0,
                           unique_coverage_fraction=0.)
        for name in ("keepout", "corridor", "velocity", "angular_velocity"):
            self.values[name+"_violation_count"] = 0

    def append(self, row):
        v = self.values
        self.count += 1
        if self.count == 1:
            v.update(episode_id=int(row["episode_id"]), seed=int(row["seed"]))
        v["duration_s"] += float(row["dt_s"])
        v["termination_reason"] = row.get("termination_reason") or "running"
        v["task_success"] |= bool(row["task_success"])
        v["final_coverage"] = float(row["coverage_fraction"])
        v["unique_coverage_fraction"] = max(v["unique_coverage_fraction"], float(row.get("unique_coverage_fraction", row["coverage_fraction"])))
        v["completed_cycles"] = int(row.get("completed_cycles", 0))
        v["episode_return"] += float(row["reward"])
        if v["final_coverage"] >= self.target and not math.isfinite(v["time_to_coverage_target_s"]):
            v["time_to_coverage_target_s"] = v["duration_s"]
        distance = float(row["range_m"])
        v["min_range_m"] = min(v["min_range_m"], distance)
        v["max_speed_mps"] = max(v["max_speed_mps"], float(row["speed_mps"]))
        v["max_angular_speed_radps"] = max(v["max_angular_speed_radps"], float(row["angular_speed_radps"]))
        position = _position(row)
        if self.previous_position is not None:
            v["path_length_m"] += float(np.linalg.norm(position-self.previous_position))
        self.previous_position = position
        nominal = row.get("phase") in {"hold", "inspect", "complete"} and not row["abort_requested"]
        pointing = float(row.get("camera_pointing_error_deg", math.nan))
        if nominal:
            error = abs(distance-self.standoff)
            self.error_sum += error
            self.error_max = max(self.error_max, error)
            self.error_count += 1
            if math.isfinite(pointing):
                self.camera_count += 1
                self.aligned_count += int(bool(row["camera_aligned"]))
        for name in ("translation_effort_ns", "attitude_effort_nms"):
            value = float(row[name])
            if math.isfinite(value):
                v[name] += value
        v["nbv_goals_reached"] += int(bool(row["nbv_goal_reached_event"]))
        for name in ("keepout", "corridor", "velocity", "angular_velocity"):
            v[name+"_violation_count"] += int(bool(row[name+"_violation"]))
        if row["abort_trigger_event"] or row["abort_requested"]:
            v["abort_injected"] = True
            if self.abort_time is None:
                self.abort_time = v["duration_s"]
        if row["abort_success"]:
            v["abort_success"] = True
            if self.abort_time is not None and not math.isfinite(v["abort_response_time_s"]):
                v["abort_response_time_s"] = v["duration_s"]-self.abort_time
        return pointing if nominal and math.isfinite(pointing) else None

    def summary(self, *, pointing_p95=math.nan, partial=False, reason=None):
        if not self.count:
            return None
        result = dict(self.values, standoff_mae_m=self.error_sum/self.error_count if self.error_count else math.nan,
                      standoff_max_error_m=self.error_max if self.error_count else math.nan,
                      p95_pointing_error_deg=pointing_p95,
                      camera_aligned_fraction=self.aligned_count/self.camera_count if self.camera_count else math.nan,
                      partial=bool(partial), steps=self.count)
        if reason:
            result["termination_reason"] = reason
        if partial:
            result["task_success"] = False
        return result


# =============================================================================
# MISSION GATE AGGREGATION
# =============================================================================
def compute_gate_summary(
    episodes: Sequence[dict[str, Any]],
    *,
    standoff_target_m: float,
    min_episodes: int = 100,
    standoff_fraction_limit: float = 0.05,
    coverage_target: float = 0.35,
    require_abort_episode: bool = True,
) -> dict[str, Any]:
    """Aggregate episode metrics and evaluate the scripted safety gate."""

    if not episodes:
        raise ValueError("episodes cannot be empty")

    nominal = [episode for episode in episodes if not episode["abort_injected"]]
    abort = [episode for episode in episodes if episode["abort_injected"]]
    standoff_values = [
        float(episode["standoff_mae_m"])
        for episode in nominal
        if math.isfinite(float(episode["standoff_mae_m"]))
    ]
    standoff_mae = (
        float(np.mean(standoff_values)) if standoff_values else math.nan
    )
    abort_success_rate = (
        float(np.mean([episode["abort_success"] for episode in abort]))
        if abort
        else math.nan
    )
    nominal_success_rate = (
        float(np.mean([episode["task_success"] for episode in nominal]))
        if nominal
        else math.nan
    )
    min_nominal_coverage = (
        min(float(episode["final_coverage"]) for episode in nominal)
        if nominal
        else math.nan
    )
    violation_counts = {
        name: sum(episode[f"{name}_violation_count"] for episode in episodes)
        for name in ("keepout", "corridor", "velocity", "angular_velocity")
    }
    aligned_fractions = [
        float(episode["camera_aligned_fraction"])
        for episode in nominal
        if math.isfinite(float(episode["camera_aligned_fraction"]))
    ]
    pointing_p95_values = [
        float(episode["p95_pointing_error_deg"])
        for episode in nominal
        if math.isfinite(float(episode["p95_pointing_error_deg"]))
    ]

    checks = {
        "episode_count": len(episodes) >= min_episodes,
        "has_nominal_episode": bool(nominal),
        "has_abort_episode": bool(abort) or not require_abort_episode,
        "zero_keepout_violations": violation_counts["keepout"] == 0,
        "zero_corridor_violations": violation_counts["corridor"] == 0,
        "zero_velocity_violations": violation_counts["velocity"] == 0,
        "zero_angular_velocity_violations": (
            violation_counts["angular_velocity"] == 0
        ),
        "abort_success_100_percent": (
            bool(abort)
            and abort_success_rate == 1.0
            or (not require_abort_episode and not abort)
        ),
        "standoff_mae_within_5_percent": (
            math.isfinite(standoff_mae)
            and standoff_mae
            <= standoff_target_m * standoff_fraction_limit
        ),
        "nominal_coverage_floor": (
            bool(nominal)
            and min_nominal_coverage >= coverage_target
            and nominal_success_rate == 1.0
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
        "angular_velocity_violation_count": violation_counts[
            "angular_velocity"
        ],
        "mean_camera_aligned_fraction": (
            float(np.mean(aligned_fractions))
            if aligned_fractions
            else math.nan
        ),
        "worst_episode_p95_pointing_error_deg": (
            max(pointing_p95_values) if pointing_p95_values else math.nan
        ),
    }
