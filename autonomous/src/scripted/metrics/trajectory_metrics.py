"""Coverage, standoff, path-quality, and safety metrics.

The functions operate on plain dictionaries so the same analysis works for
telemetry produced by the shared Pilot/Isaac mission contract.
"""

from __future__ import annotations

from collections.abc import Sequence
import math
from typing import Any

import numpy as np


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


def compute_episode_metrics(
    records: Sequence[dict[str, Any]],
    *,
    standoff_target_m: float = 15.0,
    velocity_limit_mps: float = 0.5,
) -> dict[str, Any]:
    """Calculate metrics for one completed episode.

    Standoff stability is evaluated only after the spacecraft first enters a
    hold/inspect phase.  Approach distance is therefore not incorrectly counted
    as standoff error.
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
    speeds = np.asarray(
        [_number(record, "speed_mps") for record in records]
    )
    coverage = np.asarray(
        [_number(record, "coverage_fraction") for record in records]
    )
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
    direct_displacement = float(np.linalg.norm(positions[-1] - positions[0]))
    path_length = float(segment_lengths.sum())
    dt_values = [_number(record, "dt_s", 0.0) for record in records]
    fuel_samples = [
        _number(record, "fuel_proxy_ns", math.nan) for record in records
    ]
    fuel_proxy = float(sum(value for value in fuel_samples if math.isfinite(value)))

    abort_injected = any(
        _flag(record, "abort_trigger_event") for record in records
    ) or bool(abort_requested.any())
    abort_success = any(_flag(record, "abort_success") for record in records)
    task_success = any(_flag(record, "task_success") for record in records)
    reason = str(last.get("termination_reason", ""))
    if not reason:
        reason = "running"

    return {
        "episode_id": int(_number(first, "episode_id", 0)),
        "seed": int(_number(first, "seed", 0)),
        "steps": int(_number(last, "step", len(records))),
        "duration_s": float(sum(dt_values)),
        "termination_reason": reason,
        "task_success": task_success,
        "abort_injected": abort_injected,
        "abort_success": abort_success,
        "final_coverage": float(coverage[-1]),
        "max_coverage": float(coverage.max()),
        "coverage_gain": float(coverage[-1] - coverage[0]),
        "standoff_sample_count": int(standoff_mask.sum()),
        "standoff_mae_m": (
            float(standoff_errors.mean()) if standoff_errors.size else math.nan
        ),
        "standoff_rmse_m": (
            float(np.sqrt(np.mean(standoff_errors**2)))
            if standoff_errors.size
            else math.nan
        ),
        "standoff_max_error_m": (
            float(standoff_errors.max()) if standoff_errors.size else math.nan
        ),
        "mean_speed_mps": float(speeds.mean()),
        "max_speed_mps": float(speeds.max()),
        "velocity_margin_mps": float(velocity_limit_mps - speeds.max()),
        "path_length_m": path_length,
        "direct_displacement_m": direct_displacement,
        "path_efficiency": (
            direct_displacement / path_length if path_length > 0 else 1.0
        ),
        "fuel_proxy_ns": fuel_proxy,
        "keepout_violation_count": _count_flags(
            records, "keepout_violation"
        ),
        "corridor_violation_count": _count_flags(
            records, "corridor_violation"
        ),
        "velocity_violation_count": _count_flags(
            records, "velocity_violation"
        ),
    }


def compute_gate_summary(
    episodes: Sequence[dict[str, Any]],
    *,
    min_episodes: int = 100,
    standoff_target_m: float = 15.0,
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
        for name in ("keepout", "corridor", "velocity")
    }

    checks = {
        "episode_count": len(episodes) >= min_episodes,
        "has_nominal_episode": bool(nominal),
        "has_abort_episode": bool(abort) or not require_abort_episode,
        "zero_keepout_violations": violation_counts["keepout"] == 0,
        "zero_corridor_violations": violation_counts["corridor"] == 0,
        "zero_velocity_violations": violation_counts["velocity"] == 0,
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
    }
