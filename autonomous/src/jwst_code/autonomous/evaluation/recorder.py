"""Record flight episodes and persist telemetry, metrics, and gate files.

This module owns the stable CSV/JSON output boundary. It does not define
mission behavior, choose actions, or communicate with the simulator.
"""

from __future__ import annotations

import csv
from datetime import datetime, timezone
import json
import math
from pathlib import Path
from typing import Any

from autonomous.mission.definitions import (
    PHASE_NAMES,
    TERMINATION_NAMES,
    TerminationCode,
)
from autonomous.evaluation.metrics import compute_gate_summary

TELEMETRY_SCHEMA_VERSION = "jwst-telemetry-v2"
EPISODE_METRICS_SCHEMA_VERSION = "jwst-episode-metrics-v2"


# =============================================================================
# TELEMETRY CSV SCHEMA
# =============================================================================
SCALAR_TELEMETRY_FIELDS = (
    "episode_id",
    "seed",
    "step",
    "dt_s",
    "range_m",
    "standoff_error_m",
    "speed_mps",
    "angular_speed_radps",
    "navigation_goal_index",
    "nbv_goal_reached_event",
    "camera_pointing_error_deg",
    "camera_aligned",
    "corridor_angle_deg",
    "corridor_violation",
    "keepout_violation",
    "velocity_violation",
    "angular_velocity_violation",
    "abort_requested",
    "abort_trigger_event",
    "abort_success",
    "coverage_fraction",
    "new_coverage",
    "translation_effort_ns",
    "attitude_effort_nms",
    "reward",
    "task_success",
    "outside_range",
    "time_out",
)

VECTOR_TELEMETRY_COLUMNS = (
    ("position_m", ("position_x_m", "position_y_m", "position_z_m")),
    (
        "quaternion_xyzw",
        ("quaternion_x", "quaternion_y", "quaternion_z", "quaternion_w"),
    ),
    (
        "linear_velocity_mps",
        (
            "linear_velocity_x_mps",
            "linear_velocity_y_mps",
            "linear_velocity_z_mps",
        ),
    ),
    (
        "angular_velocity_radps",
        (
            "angular_velocity_x_radps",
            "angular_velocity_y_radps",
            "angular_velocity_z_radps",
        ),
    ),
    (
        "commanded_action",
        (
            "commanded_force_x_normalized",
            "commanded_force_y_normalized",
            "commanded_force_z_normalized",
            "commanded_torque_x_normalized",
            "commanded_torque_y_normalized",
            "commanded_torque_z_normalized",
        ),
    ),
    (
        "applied_action",
        (
            "applied_force_x_normalized",
            "applied_force_y_normalized",
            "applied_force_z_normalized",
            "applied_torque_x_normalized",
            "applied_torque_y_normalized",
            "applied_torque_z_normalized",
        ),
    ),
)


# Columns stay short and machine-friendly. These groups control their visual
# order in each standard one-header-row CSV; the same headings are documented
# in HOW_TO_USE.md for people reading the files directly.
TELEMETRY_CSV_GROUPS = (
    (
        "Basic",
        (
            "backend",
            "observation_version",
            "episode_id",
            "seed",
            "step",
            "dt_s",
            "phase",
            "phase_id",
            "termination_reason",
        ),
    ),
    (
        "Pose",
        (
            "position_x_m",
            "position_y_m",
            "position_z_m",
            "quaternion_x",
            "quaternion_y",
            "quaternion_z",
            "quaternion_w",
        ),
    ),
    (
        "Motion",
        (
            "linear_velocity_x_mps",
            "linear_velocity_y_mps",
            "linear_velocity_z_mps",
            "angular_velocity_x_radps",
            "angular_velocity_y_radps",
            "angular_velocity_z_radps",
            "range_m",
            "standoff_error_m",
            "speed_mps",
            "angular_speed_radps",
        ),
    ),
    (
        "Control",
        (
            "commanded_force_x_normalized",
            "commanded_force_y_normalized",
            "commanded_force_z_normalized",
            "commanded_torque_x_normalized",
            "commanded_torque_y_normalized",
            "commanded_torque_z_normalized",
            "applied_force_x_normalized",
            "applied_force_y_normalized",
            "applied_force_z_normalized",
            "applied_torque_x_normalized",
            "applied_torque_y_normalized",
            "applied_torque_z_normalized",
            "translation_effort_ns",
            "attitude_effort_nms",
        ),
    ),
    (
        "Inspection",
        (
            "navigation_goal_index",
            "nbv_goal_reached_event",
            "coverage_fraction",
            "new_coverage",
            "camera_pointing_error_deg",
            "camera_aligned",
            "reward",
            "task_success",
        ),
    ),
    (
        "Abort",
        (
            "abort_requested",
            "abort_trigger_event",
            "abort_success",
        ),
    ),
    (
        "Safety",
        (
            "corridor_angle_deg",
            "keepout_violation",
            "corridor_violation",
            "velocity_violation",
            "angular_velocity_violation",
            "outside_range",
            "time_out",
        ),
    ),
)

EPISODE_CSV_GROUPS = (
    (
        "Basic result",
        (
            "episode_id",
            "seed",
            "duration_s",
            "termination_reason",
            "task_success",
        ),
    ),
    (
        "Inspection result",
        (
            "final_coverage",
            "time_to_coverage_target_s",
            "nbv_goals_reached",
        ),
    ),
    (
        "Distance control",
        ("min_range_m", "standoff_mae_m", "standoff_max_error_m"),
    ),
    (
        "Camera control",
        ("p95_pointing_error_deg", "camera_aligned_fraction"),
    ),
    (
        "Motion",
        ("max_speed_mps", "max_angular_speed_radps", "path_length_m"),
    ),
    (
        "Control effort",
        ("translation_effort_ns", "attitude_effort_nms"),
    ),
    (
        "Abort",
        ("abort_injected", "abort_success", "abort_response_time_s"),
    ),
    (
        "Safety violations",
        (
            "keepout_violation_count",
            "corridor_violation_count",
            "velocity_violation_count",
            "angular_velocity_violation_count",
        ),
    ),
)


# =============================================================================
# BACKEND VALUE CONVERSION AND TELEMETRY FLATTENING
# =============================================================================
def as_numpy(value: Any) -> Any:
    """Move a tensor to CPU NumPy while leaving other values unchanged."""

    if hasattr(value, "detach"):
        value = value.detach().cpu().numpy()
    return value


def env_value(value: Any, index: int = 0) -> Any:
    """Extract one environment's scalar value from NumPy or torch data."""

    value = as_numpy(value)
    if isinstance(value, str):
        return value
    if hasattr(value, "shape") and getattr(value, "ndim", 0) > 0:
        value = value[index]
    if hasattr(value, "item") and getattr(value, "ndim", 0) == 0:
        return value.item()
    return value


def telemetry_vector(
    telemetry: dict[str, Any], key: str, index: int = 0
) -> list[float]:
    """Extract one environment's vector as ordinary Python floats."""

    value = as_numpy(telemetry[key])
    if getattr(value, "ndim", 0) > 1:
        value = value[index]
    return [float(item) for item in value]


def telemetry_row(
    telemetry: dict[str, Any],
    *,
    backend: str,
    index: int = 0,
) -> dict[str, Any]:
    """Flatten one environment's telemetry into the stable CSV schema."""

    phase_id = int(env_value(telemetry["phase_id"], index))
    termination_code = TerminationCode(
        int(env_value(telemetry["termination_code"], index))
    )
    row: dict[str, Any] = {
        "backend": backend,
        "phase_id": phase_id,
        "phase": PHASE_NAMES[phase_id],
        "termination_reason": TERMINATION_NAMES[termination_code],
        "observation_version": str(telemetry["observation_version"]),
    }
    for key in SCALAR_TELEMETRY_FIELDS:
        row[key] = env_value(telemetry[key], index)
    for source, columns in VECTOR_TELEMETRY_COLUMNS:
        row.update(
            dict(
                zip(
                    columns,
                    telemetry_vector(telemetry, source, index),
                    strict=True,
                )
            )
        )
    return row


# =============================================================================
# ARTIFACT SERIALIZATION
# =============================================================================
def _grouped_columns(
    groups: tuple[tuple[str, tuple[str, ...]], ...],
) -> list[str]:
    return [column for _, columns in groups for column in columns]


def write_csv(
    path: Path,
    rows: list[dict[str, Any]],
    *,
    column_groups: tuple[tuple[str, tuple[str, ...]], ...],
) -> None:
    """Write a standard CSV with columns ordered by documented categories."""

    if not rows:
        raise ValueError(f"cannot write empty CSV: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = _grouped_columns(column_groups)
    expected = set(fields)
    for index, row in enumerate(rows):
        missing = [field for field in fields if field not in row]
        extra = sorted(set(row) - expected)
        if missing or extra:
            raise ValueError(
                f"CSV row {index} schema mismatch for {path}: "
                f"missing={missing}, extra={extra}"
            )
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def json_safe(value: Any) -> Any:
    """Replace non-finite floats so the result is strict JSON."""

    if isinstance(value, dict):
        return {key: json_safe(item) for key, item in value.items()}
    if isinstance(value, list):
        return [json_safe(item) for item in value]
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


# =============================================================================
# RUN FINALIZATION AND FILE OUTPUT
# =============================================================================
def finalize_flight_run(
    args: Any,
    telemetry: list[dict[str, Any]],
    episode_metrics: list[dict[str, Any]],
    cfg: Any,
) -> dict[str, Any]:
    """Compute the gate and persist artifacts before simulator shutdown."""

    gate = compute_gate_summary(
        episode_metrics,
        min_episodes=args.gate_min_episodes,
        standoff_target_m=cfg.standoff_m,
        coverage_target=cfg.coverage_target,
        require_abort_episode=args.abort_every > 0,
    )
    gate["artifact_schemas"] = {
        "telemetry": TELEMETRY_SCHEMA_VERSION,
        "episode_metrics": EPISODE_METRICS_SCHEMA_VERSION,
    }
    scene_metadata = getattr(args, "scene_metadata", None)
    if scene_metadata:
        gate["scene"] = json_safe(scene_metadata)
    runtime_metadata = getattr(args, "runtime_metadata", None)
    if runtime_metadata:
        gate["runtime"] = json_safe(runtime_metadata)
    run_id = (
        datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        + f"_{args.backend}_{args.episodes}ep_seed{args.seed}"
    )
    out_root = Path(args.out_dir).resolve()
    telemetry_path = out_root / "telemetry" / f"{run_id}.csv"
    metrics_path = out_root / "metrics" / f"{run_id}_episodes.csv"
    gate_path = out_root / "metrics" / f"{run_id}_gate.json"
    write_csv(
        telemetry_path,
        telemetry,
        column_groups=TELEMETRY_CSV_GROUPS,
    )
    write_csv(
        metrics_path,
        episode_metrics,
        column_groups=EPISODE_CSV_GROUPS,
    )
    gate_path.parent.mkdir(parents=True, exist_ok=True)
    gate_path.write_text(
        json.dumps(json_safe(gate), indent=2, sort_keys=True),
        encoding="utf-8",
    )

    result = {
        "run_id": run_id,
        "backend": args.backend,
        "gate": gate,
        "scene": json_safe(scene_metadata),
        "runtime": json_safe(runtime_metadata),
        "telemetry_path": str(telemetry_path),
        "episode_metrics_path": str(metrics_path),
        "gate_path": str(gate_path),
    }
    print(json.dumps(json_safe(result), indent=2, sort_keys=True), flush=True)
    return result
