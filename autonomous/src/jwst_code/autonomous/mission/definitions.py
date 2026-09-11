"""Shared mission settings, state types, observation layout and telemetry fields."""

from __future__ import annotations

from dataclasses import dataclass
from enum import IntEnum
from math import radians
from typing import Any

import numpy as np


# =============================================================================
# POLICY OBSERVATION AND ACTION CONTRACT
# =============================================================================
OBSERVATION_VERSION = "jwst-inspection-state-v1"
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


# =============================================================================
# MISSION PHASE AND TERMINATION ENUMERATIONS
# =============================================================================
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


# =============================================================================
# MISSION CONFIGURATION
# =============================================================================
@dataclass(frozen=True, slots=True)
class RewardWeights:
    coverage: float = 10.0
    standoff: float = 0.5
    effort: float = 0.05
    safety: float = 50.0
    speed: float = 0.5
    # Points per N·m·s. Ten times the translation weight matches relative
    # actuator use at the default 0.5 N / 0.05 N·m per-axis limits.
    attitude_effort: float = 0.5


@dataclass(slots=True)
class ScriptedControllerConfig:
    """Controller settings shared with configuration clients without importing Torch."""

    approach_speed_mps: float = 0.60
    orbit_speed_mps: float = 0.50
    abort_speed_mps: float = 0.80
    braking_distance_m: float = 5.0
    radial_gain_per_s: float = 0.35
    velocity_gain_per_s: float = 0.80
    safety_speed_fraction: float = 0.90
    attitude_gain_per_s2: float = 0.80
    angular_velocity_gain_per_s: float = 1.20


@dataclass(frozen=True, slots=True)
class FreeFlyerConfig:
    """Simulator-independent mission, controller, and dynamics settings."""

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
    camera_alignment_tolerance_deg: float = 2.0
    approach_start_min_m: float = 35.0
    approach_start_max_m: float = 40.0
    corridor_half_angle_deg: float = 20.0
    approach_axis_xyz: tuple[float, float, float] = (1.0, 0.0, 0.0)
    episode_length_steps: int = 2400
    hold_min_steps: int = 50
    coverage_patches: int = 256
    coverage_half_angle_deg: float = 40.0
    coverage_target: float = 0.35
    continuous_inspection: bool = False
    reward_weights: RewardWeights = RewardWeights()
    view_candidates: int = 256
    nbv_travel_weight: float = 0.05
    nbv_goal_tolerance_deg: float = 5.0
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
        if self.view_candidates < 1:
            raise ValueError("view_candidates must be positive")
        if self.nbv_travel_weight < 0:
            raise ValueError("nbv_travel_weight cannot be negative")
        if not 0 < self.nbv_goal_tolerance_deg < 180:
            raise ValueError("nbv_goal_tolerance_deg must be between 0 and 180")
        if not 0 < self.camera_alignment_tolerance_deg < 180:
            raise ValueError(
                "camera_alignment_tolerance_deg must be between 0 and 180"
            )


    @property
    def angular_braking_angle_rad(self) -> float:
        """Ideal single-axis full-torque stop angle plus a fixed two degrees.

        Used as a progressive Scripted slowdown region, not a hard stop guarantee.
        The current Inspector has scalar inertia and per-axis torque limits.
        The allowance covers 0.1 s at the dashboard's 20 deg/s upper limit;
        it stays fixed when speed or configured latency changes.
        """
        omega = self.angular_velocity_limit_radps
        return (self.inertia_kgm2 * omega**2 / (2 * self.max_torque_nm)
                + radians(2.0))


DEFAULT_MISSION_CONFIG = FreeFlyerConfig()


# =============================================================================
# MISSION PROGRESS AND EVALUATION RESULTS
# =============================================================================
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


# =============================================================================
# BACKEND-INDEPENDENT OBSERVATION BUILDING
# =============================================================================
def as_float_array(value: Any) -> Any:
    return value.float() if hasattr(value, "float") else value.astype(float)


def array_norm(value: Any, *, axis: int, keepdims: bool = False) -> Any:
    if value.__class__.__module__.startswith("torch"):
        import torch

        return torch.linalg.norm(value, dim=axis, keepdim=keepdims)
    return np.linalg.norm(value, axis=axis, keepdims=keepdims)


def rotate_vectors_xyzw(quaternion_xyzw: Any, vector: Any) -> Any:
    """Rotate vectors using body-to-world quaternions in contract XYZW order."""

    quaternion_vector = quaternion_xyzw[:, :3]
    quaternion_scalar = quaternion_xyzw[:, 3:4]
    if quaternion_xyzw.__class__.__module__.startswith("torch"):
        import torch

        first_cross = torch.linalg.cross(quaternion_vector, vector, dim=1)
        second_cross = torch.linalg.cross(
            quaternion_vector, first_cross, dim=1
        )
    else:
        first_cross = np.cross(quaternion_vector, vector, axis=1)
        second_cross = np.cross(quaternion_vector, first_cross, axis=1)
    return vector + 2.0 * (quaternion_scalar * first_cross + second_cross)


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

    range_m = array_norm(position_m, axis=1)
    speed_mps = array_norm(linear_velocity_mps, axis=1)
    return _concatenate(
        (
            position_m / cfg.max_range_m,
            quaternion_xyzw,
            linear_velocity_mps / cfg.velocity_limit_mps,
            angular_velocity_radps / cfg.angular_velocity_limit_radps,
            _column((range_m - cfg.standoff_m) / cfg.standoff_m),
            _column(as_float_array(coverage_fraction)),
            _column(speed_mps / cfg.velocity_limit_mps),
            _column(range_m / cfg.max_range_m),
            _column(as_float_array(abort_requested)),
        ),
        axis=1,
    )


def _batch_signal(value: Any, like: Any, *, boolean: bool) -> Any:
    """Expand one scalar mission signal to the kinematic batch size."""

    if hasattr(value, "ndim") and value.ndim > 0:
        return value
    count = int(like.shape[0])
    if like.__class__.__module__.startswith("torch"):
        import torch

        dtype = torch.bool if boolean else like.dtype
        return torch.full((count,), value, dtype=dtype, device=like.device)
    return np.full((count,), value, dtype=bool if boolean else float)


@dataclass(frozen=True, slots=True)
class TargetRelativeState:
    """Complete target-relative kinematics shared by every state source."""

    position_m: Any
    quaternion_xyzw: Any
    linear_velocity_mps: Any
    angular_velocity_radps: Any

    def to_policy_observation(
        self,
        *,
        coverage_fraction: Any,
        abort_requested: Any,
        cfg: FreeFlyerConfig,
    ) -> Any:
        """Convert GT or estimated kinematics through the same 18-D contract."""

        return build_observation(
            position_m=self.position_m,
            quaternion_xyzw=self.quaternion_xyzw,
            linear_velocity_mps=self.linear_velocity_mps,
            angular_velocity_radps=self.angular_velocity_radps,
            coverage_fraction=_batch_signal(
                coverage_fraction, self.position_m, boolean=False
            ),
            abort_requested=_batch_signal(
                abort_requested, self.position_m, boolean=True
            ),
            cfg=cfg,
        )


# =============================================================================
# TELEMETRY CONTRACT
# =============================================================================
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
