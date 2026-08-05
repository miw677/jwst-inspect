"""Mission rules shared by native Pilot runtime integrations.

This module contains no simulator code.  It defines the one source of truth for
the action/observation layout, mission parameters, safety checks, task progress,
reward, and telemetry field names.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import IntEnum
import math
from typing import Any

import numpy as np


OBSERVATION_VERSION = "jwst-pilot-state-v3"
OBSERVATION_SIZE = 18
ACTION_SIZE = 6

OBS_POSITION = slice(0, 3)
OBS_QUATERNION = slice(3, 7)
OBS_LINEAR_VELOCITY = slice(7, 10)
OBS_ANGULAR_VELOCITY = slice(10, 13)
OBS_STANDOFF_ERROR = 13
OBS_COVERAGE = 14
OBS_SPEED = 15
OBS_RANGE = 16
OBS_ABORT_REQUESTED = 17


class MissionPhase(IntEnum):
    APPROACH = 0
    HOLD = 1
    INSPECT = 2
    ABORT = 3
    COMPLETE = 4


PHASE_NAMES = {
    MissionPhase.APPROACH: "approach",
    MissionPhase.HOLD: "hold",
    MissionPhase.INSPECT: "inspect",
    MissionPhase.ABORT: "abort",
    MissionPhase.COMPLETE: "complete",
}


class TerminationCode(IntEnum):
    NONE = 0
    MISSION_SUCCESS = 1
    ABORT_SUCCESS = 2
    KEEPOUT_VIOLATION = 3
    OUTSIDE_MAX_RANGE = 4
    TIMEOUT = 5


TERMINATION_NAMES = {
    TerminationCode.NONE: "",
    TerminationCode.MISSION_SUCCESS: "mission_success",
    TerminationCode.ABORT_SUCCESS: "abort_success",
    TerminationCode.KEEPOUT_VIOLATION: "keepout_violation",
    TerminationCode.OUTSIDE_MAX_RANGE: "outside_max_range",
    TerminationCode.TIMEOUT: "timeout",
}


@dataclass(frozen=True, slots=True)
class FreeFlyerConfig:
    """Mission, controller, and native Pilot dynamics configuration."""

    dt_s: float = 0.1
    mass_kg: float = 12.0
    inertia_kgm2: float = 0.8
    max_thrust_n: float = 0.5
    max_torque_nm: float = 0.05
    keepout_m: float = 20.0
    standoff_m: float = 25.0
    standoff_tolerance_m: float = 1.0
    abort_clearance_m: float = 32.0
    max_range_m: float = 50.0
    velocity_limit_mps: float = 1.0
    angular_velocity_limit_radps: float = 0.25
    approach_start_min_m: float = 35.0
    approach_start_max_m: float = 40.0
    corridor_half_angle_deg: float = 20.0
    approach_axis_xyz: tuple[float, float, float] = (1.0, 0.0, 0.0)
    episode_length_steps: int = 2400
    hold_min_steps: int = 50
    coverage_patches: int = 64
    coverage_half_angle_deg: float = 40.0
    coverage_target: float = 0.35
    latency_steps: int = 1
    sensor_noise_std: float = 0.0
    abort_trigger_step: int = -1

    def __post_init__(self) -> None:
        if self.dt_s <= 0:
            raise ValueError("dt_s must be positive")
        if self.mass_kg <= 0 or self.inertia_kgm2 <= 0:
            raise ValueError("mass and inertia must be positive")
        if not 0 < self.keepout_m < self.standoff_m < self.max_range_m:
            raise ValueError("expected keepout < standoff < max_range")
        if self.abort_clearance_m <= self.standoff_m:
            raise ValueError("abort_clearance_m must be outside standoff_m")
        if self.approach_start_min_m <= self.standoff_m:
            raise ValueError("approach must start outside the standoff radius")
        if self.approach_start_max_m < self.approach_start_min_m:
            raise ValueError("invalid approach start range")
        if self.latency_steps < 0:
            raise ValueError("latency_steps cannot be negative")
        if self.coverage_patches < 1:
            raise ValueError("coverage_patches must be positive")


DEFAULT_MISSION_CONFIG = FreeFlyerConfig()


def fibonacci_sphere(count: int) -> list[tuple[float, float, float]]:
    """Return approximately uniform outward surface normals."""

    normals: list[tuple[float, float, float]] = []
    golden_angle = math.pi * (1.0 + math.sqrt(5.0))
    for index in range(count):
        fraction = (index + 0.5) / count
        phi = math.acos(1.0 - 2.0 * fraction)
        theta = golden_angle * (index + 0.5)
        normals.append(
            (
                math.cos(theta) * math.sin(phi),
                math.sin(theta) * math.sin(phi),
                math.cos(phi),
            )
        )
    return normals


@dataclass(slots=True)
class MissionProgress:
    phase: Any
    abort_requested: Any
    trigger_event: Any
    hold_steps: Any
    covered: Any
    gained_patches: Any
    coverage_fraction: Any


@dataclass(slots=True)
class MissionEvaluation:
    phase: Any
    corridor_violation: Any
    keepout_violation: Any
    velocity_violation: Any
    outside_range: Any
    abort_success: Any
    mission_success: Any
    task_success: Any
    terminated: Any


def _copy_array(value: Any) -> Any:
    return value.clone() if hasattr(value, "clone") else value.copy()


def _where(condition: Any, when_true: Any, when_false: Any) -> Any:
    if condition.__class__.__module__.startswith("torch"):
        import torch

        return torch.where(condition, when_true, when_false)
    return np.where(condition, when_true, when_false)


def _as_float(value: Any) -> Any:
    return value.float() if hasattr(value, "float") else value.astype(float)


def _norm(value: Any, *, axis: int) -> Any:
    if value.__class__.__module__.startswith("torch"):
        import torch

        return torch.linalg.norm(value, dim=axis)
    return np.linalg.norm(value, axis=axis)


def _concatenate(values: tuple[Any, ...], *, axis: int) -> Any:
    if values[0].__class__.__module__.startswith("torch"):
        import torch

        return torch.cat(values, dim=axis)
    return np.concatenate(values, axis=axis)


def _column(value: Any) -> Any:
    return value.unsqueeze(1) if hasattr(value, "unsqueeze") else value[:, None]


def build_observation(
    *,
    position_m: Any,
    quaternion_xyzw: Any,
    linear_velocity_mps: Any,
    angular_velocity_radps: Any,
    coverage_fraction: Any,
    abort_requested: Any,
    cfg: FreeFlyerConfig,
) -> Any:
    """Build the shared normalized 18-value policy observation."""

    range_m = _norm(position_m, axis=1)
    speed_mps = _norm(linear_velocity_mps, axis=1)
    return _concatenate(
        (
            position_m / cfg.max_range_m,
            quaternion_xyzw,
            linear_velocity_mps / cfg.velocity_limit_mps,
            angular_velocity_radps / cfg.angular_velocity_limit_radps,
            _column((range_m - cfg.standoff_m) / cfg.standoff_m),
            _column(_as_float(coverage_fraction)),
            _column(speed_mps / cfg.velocity_limit_mps),
            _column(range_m / cfg.max_range_m),
            _column(_as_float(abort_requested)),
        ),
        axis=1,
    )


def update_mission_progress(
    *,
    phase: Any,
    abort_requested: Any,
    abort_trigger_step: Any,
    step_count: Any,
    hold_steps: Any,
    covered: Any,
    radial_direction: Any,
    surface_normals: Any,
    range_m: Any,
    speed_mps: Any,
    cfg: FreeFlyerConfig,
) -> MissionProgress:
    """Advance phase, abort, hold, and coverage state from Pilot state."""

    phase = _copy_array(phase)
    covered = _copy_array(covered)
    trigger_event = (
        (abort_trigger_step >= 0)
        & (step_count >= abort_trigger_step)
        & ~abort_requested
    )
    abort_requested = abort_requested | trigger_event

    inside_band = abs(range_m - cfg.standoff_m) <= cfg.standoff_tolerance_m
    stable = inside_band & (speed_mps <= cfg.velocity_limit_mps)
    hold_steps = _where(stable, hold_steps + 1, hold_steps * 0)

    nominal = ~abort_requested
    phase[nominal & ~inside_band] = int(MissionPhase.APPROACH)
    phase[nominal & inside_band] = int(MissionPhase.HOLD)
    phase[nominal & (hold_steps >= cfg.hold_min_steps)] = int(
        MissionPhase.INSPECT
    )
    phase[abort_requested] = int(MissionPhase.ABORT)

    visible = radial_direction @ surface_normals.T >= math.cos(
        math.radians(cfg.coverage_half_angle_deg)
    )
    inspection_phase = (phase == int(MissionPhase.HOLD)) | (
        phase == int(MissionPhase.INSPECT)
    )
    eligible = inspection_phase & (
        abs(range_m - cfg.standoff_m) <= cfg.standoff_tolerance_m * 2.0
    )
    newly_visible = visible & eligible[:, None]
    gained_patches = (newly_visible & ~covered).sum(1)
    covered = covered | newly_visible
    coverage_fraction = _as_float(covered).mean(1)

    return MissionProgress(
        phase=phase,
        abort_requested=abort_requested,
        trigger_event=trigger_event,
        hold_steps=hold_steps,
        covered=covered,
        gained_patches=gained_patches,
        coverage_fraction=coverage_fraction,
    )


def evaluate_mission(
    *,
    phase: Any,
    abort_requested: Any,
    range_m: Any,
    speed_mps: Any,
    corridor_angle_deg: Any,
    radial_velocity_mps: Any,
    coverage_fraction: Any,
    hold_steps: Any,
    cfg: FreeFlyerConfig,
) -> MissionEvaluation:
    """Apply the shared safety and success rules."""

    corridor_violation = (phase == int(MissionPhase.APPROACH)) & (
        corridor_angle_deg > cfg.corridor_half_angle_deg
    )
    keepout_violation = range_m < cfg.keepout_m
    velocity_violation = speed_mps > cfg.velocity_limit_mps
    outside_range = range_m > cfg.max_range_m
    abort_success = (
        abort_requested
        & (range_m >= cfg.abort_clearance_m)
        & (radial_velocity_mps >= 0.0)
        & ~velocity_violation
    )
    mission_success = (
        ~abort_requested
        & (coverage_fraction >= cfg.coverage_target)
        & (hold_steps >= cfg.hold_min_steps)
    )
    task_success = abort_success | mission_success
    terminated = keepout_violation | outside_range | task_success
    phase = _copy_array(phase)
    phase[task_success] = int(MissionPhase.COMPLETE)

    return MissionEvaluation(
        phase=phase,
        corridor_violation=corridor_violation,
        keepout_violation=keepout_violation,
        velocity_violation=velocity_violation,
        outside_range=outside_range,
        abort_success=abort_success,
        mission_success=mission_success,
        task_success=task_success,
        terminated=terminated,
    )


def termination_codes(
    step_count: Any,
    evaluation: MissionEvaluation,
    truncated: Any,
) -> Any:
    """Return numeric termination codes for batched array state."""

    codes = step_count * 0
    codes[evaluation.mission_success] = int(TerminationCode.MISSION_SUCCESS)
    codes[evaluation.abort_success] = int(TerminationCode.ABORT_SUCCESS)
    codes[evaluation.keepout_violation] = int(TerminationCode.KEEPOUT_VIOLATION)
    codes[evaluation.outside_range] = int(TerminationCode.OUTSIDE_MAX_RANGE)
    codes[truncated & ~evaluation.terminated] = int(TerminationCode.TIMEOUT)
    return codes


def compute_reward(
    *,
    gained_patches: Any,
    standoff_error_m: Any,
    fuel_proxy_ns: Any,
    evaluation: MissionEvaluation,
) -> Any:
    """Shared scripted/PPO reward definition."""

    safety_violation = (
        evaluation.keepout_violation
        | evaluation.outside_range
        | evaluation.corridor_violation
    )
    return (
        10.0 * gained_patches
        - 0.5 * standoff_error_m
        - 0.05 * fuel_proxy_ns
        - 50.0 * _as_float(safety_violation)
        - 0.5 * _as_float(evaluation.velocity_violation)
    )


TELEMETRY_FIELDS = (
    "episode_id",
    "seed",
    "step",
    "dt_s",
    "phase_id",
    "position_m",
    "quaternion_xyzw",
    "linear_velocity_mps",
    "angular_velocity_radps",
    "commanded_action",
    "applied_action",
    "range_m",
    "standoff_error_m",
    "speed_mps",
    "corridor_angle_deg",
    "corridor_violation",
    "keepout_violation",
    "velocity_violation",
    "abort_requested",
    "abort_trigger_event",
    "abort_success",
    "coverage_fraction",
    "new_coverage",
    "fuel_proxy_ns",
    "reward",
    "task_success",
    "outside_range",
    "time_out",
    "termination_code",
)


def make_telemetry(**values: Any) -> dict[str, Any]:
    """Build one backend-independent telemetry dictionary."""

    missing = [field for field in TELEMETRY_FIELDS if field not in values]
    if missing:
        raise KeyError(f"missing telemetry fields: {', '.join(missing)}")
    telemetry = {field: values[field] for field in TELEMETRY_FIELDS}
    telemetry["observation_version"] = OBSERVATION_VERSION
    return telemetry
