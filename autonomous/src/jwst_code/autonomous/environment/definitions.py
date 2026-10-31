"""Shared data contracts and configuration for the Group 3 task core.

Read in order: policy layout and enums, configuration, state/result types, observation assembly, then telemetry
assembly. Task decisions and control formulas live in the modules that consume these definitions.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import IntEnum
import math
from typing import Any

import numpy as np

from autonomous.environment.flight_math import angular_braking_angle, array_norm


# ========================================================================================================
# POLICY OBSERVATION AND ACTION CONTRACT
# ========================================================================================================
OBSERVATION_VERSION = "jwst-inspection-state-v1"
OBSERVATION_SIZE = 18
ACTION_SIZE = 6
MAX_EPISODE_STEPS = 864000

# Each observation row follows this fixed order; build_observation applies the scales.
# Actions contain world-frame force XYZ followed by torque XYZ.
OBS_POSITION = slice(0, 3)
OBS_QUATERNION = slice(3, 7)
OBS_LINEAR_VELOCITY = slice(7, 10)
OBS_ANGULAR_VELOCITY = slice(10, 13)
OBS_STANDOFF_ERROR = 13
OBS_COVERAGE = 14
OBS_SPEED = 15
OBS_RANGE = 16
OBS_ABORT_REQUESTED = 17


# ========================================================================================================
# MISSION PHASE AND TERMINATION ENUMERATIONS
# ========================================================================================================
class MissionPhase(IntEnum):
    APPROACH = 0
    HOLD = 1
    INSPECT = 2
    ABORT = 3
    COMPLETE = 4
    OUTER_ORBIT = 5
    RETURN = 6
    HOVER = 7


PHASE_NAMES = {
    MissionPhase.APPROACH: "approach",
    MissionPhase.HOLD: "hold",
    MissionPhase.INSPECT: "inspect",
    MissionPhase.ABORT: "abort",
    MissionPhase.COMPLETE: "complete",
    MissionPhase.OUTER_ORBIT: "outer_orbit",
    MissionPhase.RETURN: "return",
    MissionPhase.HOVER: "hover",
}


class Maneuver(IntEnum):
    """Accepted user requests; separate from the physical phase used by the controller."""

    NONE = -1
    HOVER = 0
    HOVER_INSPECT = 1
    ABORT = 2
    ABORT_INSPECT = 3


# Reward/config names and recorded event names share this order. Preserve the published return event name.
MANEUVER_NAMES = ("hover", "hover_inspect", "abort", "abort_inspect")
MANEUVER_EVENT_PREFIXES = ("hover", "hover_inspect", "abort", "return")
# Close-up markers (C.4) recorded in telemetry.jsonl; telemetry.csv keeps its published columns.
CLOSE_UP_STEP_FIELDS = (
    "close_up_active", "close_up_hold_steps", "close_up_started_event", "close_up_completed_event",
    "close_up_aborted_event", "close_up_refused_event", "close_up_target_radius_m",
    "close_up_fuel_refused_event", "close_up_fuel_needed_kg",
)
MANEUVER_EVENT_FIELDS = tuple(
    f"{prefix}_{outcome}_event" for prefix in MANEUVER_EVENT_PREFIXES for outcome in ("completed", "failed")
)
# Propellant-reserve markers (telemetry.jsonl only): the rule is active, and the step it triggered.
RESERVE_STEP_FIELDS = ("propellant_reserve_active", "propellant_reserve_event")
# Batched exported viewpoint goals (telemetry.jsonl only, on every row; idle rows record zeros, id -1 and NaN).
# viewpoint_request_id counts accepted goal requests per episode; viewpoint_id is the caller's table entry.
VIEWPOINT_STEP_FIELDS = (
    "viewpoint_active", "viewpoint_final", "viewpoint_id", "viewpoint_request_id", "viewpoint_arc_m",
    "viewpoint_attitude_error_deg", "viewpoint_dwell_s", "viewpoint_completed_count",
)
VIEWPOINT_EVENT_FIELDS = (
    "viewpoint_reached_event", "viewpoint_completed_event", "viewpoint_timeout_event", "viewpoint_superseded_event",
)
# A Continue or Abort that replaces a pending Hover request (telemetry.jsonl only). The recorded command code is
# the index in HOVER_SUPERSEDING_COMMANDS plus one; 0 means no replacement on that step.
HOVER_SUPERSEDING_COMMANDS = ("continue_inspection", "abort")
SUPERSEDED_STEP_FIELDS = ("hover_superseded_event", "hover_superseded_command")

# Runtime assurance: the control-barrier-function filter between every policy and the actuators.
SAFETY_FILTER_MODES = ("off", "cbf")
# Bit per constraint in the recorded constraint mask; "backup" marks a command no admissible projection existed for.
SAFETY_FILTER_CONSTRAINT_BITS = {"keepout": 1, "keepin": 2, "speed": 4, "spin": 8, "backup": 16}
# Per-step fields in telemetry.jsonl while the filter is on; telemetry.csv keeps its published columns.
SAFETY_FILTER_STEP_FIELDS = (
    "safety_filter_active", "safety_filter_constraints", "safety_filter_correction",
    "safety_filter_keepout_barrier", "safety_filter_keepin_barrier", "safety_filter_speed_barrier",
    "safety_filter_spin_barrier",
)


def validate_safety_filter_settings(mode, margin_m, speed_fraction, spin_fraction, gain_per_s, braking_fraction):
    """Reject safety-filter settings the barrier math cannot honour (shared by the mission and run configuration)."""
    if mode not in SAFETY_FILTER_MODES:
        raise ValueError(f"safety_filter must be one of {SAFETY_FILTER_MODES}")
    values = (margin_m, speed_fraction, spin_fraction, gain_per_s, braking_fraction)
    if any(isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v) for v in values):
        raise ValueError("safety_filter settings must be finite numbers")
    if not 0 <= margin_m <= 5:
        raise ValueError("safety_filter margin_m must be between 0 and 5 m")
    if not 0 < speed_fraction <= 1 or not 0 < spin_fraction <= 1:
        raise ValueError("safety_filter speed_fraction and spin_fraction must be in (0, 1]")
    if not 0 < gain_per_s <= 10:
        raise ValueError("safety_filter gain_per_s must be in (0, 10]")
    if not 0 < braking_fraction <= 1:
        raise ValueError("safety_filter braking_fraction must be in (0, 1]")


class TerminationCode(IntEnum):
    NONE = 0
    MISSION_SUCCESS = 1
    ABORT_SUCCESS = 2
    KEEPOUT_VIOLATION = 3
    OUTSIDE_MAX_RANGE = 4
    TIMEOUT = 5
    RECOVERY_FAILED = 6
    COLLISION = 7
    INVALID_STATE = 8
    PROPELLANT_RESERVE = 9


TERMINATION_NAMES = {
    TerminationCode.NONE: "",
    TerminationCode.MISSION_SUCCESS: "mission_success",
    TerminationCode.ABORT_SUCCESS: "abort_success",
    TerminationCode.KEEPOUT_VIOLATION: "keepout_violation",
    TerminationCode.OUTSIDE_MAX_RANGE: "outside_max_range",
    TerminationCode.TIMEOUT: "timeout",
    TerminationCode.RECOVERY_FAILED: "recovery_failed",
    TerminationCode.COLLISION: "collision",
    TerminationCode.INVALID_STATE: "invalid_state",
    TerminationCode.PROPELLANT_RESERVE: "propellant_reserve",
}


# ========================================================================================================
# MISSION CONFIGURATION
# ========================================================================================================
@dataclass(frozen=True, slots=True)
class RewardWeights:
    """Coefficients used by the task reward calculation."""

    coverage: float = 10.0
    standoff: float = 0.5
    effort: float = 0.05
    safety: float = 50.0
    speed: float = 0.5
    # Points per N·m·s. Ten times the translation weight matches relative actuator use
    # at the default 0.5 N / 0.05 N·m per-axis limits.
    attitude_effort: float = 0.5

    # Signed, one-time amounts per accepted request. Zero disables only that scoring contribution.
    hover_failure: float = -10.0
    hover_success: float = 10.0
    hover_inspect_failure: float = -10.0
    hover_inspect_success: float = 10.0
    abort_failure: float = -10.0
    abort_success: float = 10.0
    abort_inspect_failure: float = -10.0
    abort_inspect_success: float = 10.0

    def __post_init__(self) -> None:
        """Keep signed maneuver settings valid for both direct Python use and Dashboard runs."""
        for name in MANEUVER_NAMES:
            for outcome, low, high in (("failure", -50, 0), ("success", 0, 50)):
                value = getattr(self, f"{name}_{outcome}")
                if isinstance(value, bool) or not np.isfinite(value) or not low <= value <= high:
                    raise ValueError(f"{name}_{outcome} must be between {low} and {high}")


@dataclass(frozen=True, slots=True)
class FreeFlyerConfig:
    """Shared task and dynamics parameters, independent of simulator and policy.

    Units appear in field names; step counts refer to control steps. Field order is preserved for callers that
    construct this dataclass positionally.
    """

    # Control time step.
    dt_s: float = 0.1

    # Rigid body and Simple per-axis limits; physical profiles use simultaneous force/torque norm budgets.
    mass_kg: float = 12.0
    inertia_kgm2: float = 0.8
    max_thrust_n: float = 0.5
    max_torque_nm: float = 0.05

    # Mission distances and safety boundaries.
    keepout_m: float = 20.0
    standoff_m: float = 25.0
    standoff_tolerance_m: float = 1.0
    abort_clearance_m: float = 32.0
    max_range_m: float = 50.0

    # Motion limits and camera pointing tolerance.
    velocity_limit_mps: float = 1.0
    angular_velocity_limit_radps: float = 0.25
    camera_alignment_tolerance_deg: float = 2.0

    # Initial approach range and direction.
    approach_start_min_m: float = 35.0
    approach_start_max_m: float = 40.0
    corridor_half_angle_deg: float = 20.0
    approach_axis_xyz: tuple[float, float, float] = (1.0, 0.0, 0.0)

    # Episode duration and minimum hold time.
    episode_length_steps: int = 2400
    hold_min_steps: int = 50

    # Inspection coverage and cycle completion.
    coverage_patches: int = 256
    coverage_half_angle_deg: float = 40.0
    coverage_target: float = 0.95
    continuous_inspection: bool = True

    # Task scoring.
    reward_weights: RewardWeights = RewardWeights()

    # Next-best-view candidate selection and arrival tolerance.
    view_candidates: int = 256
    nbv_travel_weight: float = 0.05
    nbv_goal_tolerance_deg: float = 5.0

    # Action delay, observation noise and scheduled abort (-1 disables it).
    latency_steps: int = 1
    sensor_noise_std: float = 0.0
    abort_trigger_step: int = -1

    # Effective cruise target after the selected controller's speed cap; not a separate UI control.
    maneuver_cruise_speed_mps: float = 0.5

    # Optional measured/derived rigid-body data. None retains the Simple isotropic model.
    inertia_tensor_body_kgm2: tuple[tuple[float, float, float], ...] | None = None
    center_of_mass_body_m: tuple[float, float, float] = (0.0, 0.0, 0.0)
    camera_up_axis_body: str = "y"  # Optical forward stays -X; the published Inspector uses +Z up.

    thruster_model: dict | None = None  # Verified body-frame valve geometry and allocation certificate.
    survey_mode: str = "directional"  # Retained for historical configuration readers.
    inspection_target: str = "whole"  # Regional missions have descriptive coverage, without a success threshold.
    external_dynamics: dict | None = None  # Immutable provenance for an optional external force provider.
    asset_baseline: dict | None = None  # Fixed vehicle/target asset identity for replay and learned policies.

    # Comms path in control steps, separate from actuation latency_steps: policy observations arrive this many
    # steps late, and ground commands (Hover, Abort, Return, Continue) take effect this many steps after sending.
    observation_delay_steps: int = 0
    command_delay_steps: int = 0

    # Propellant reserve (D.6 follow-up). With a valve model, once the remaining propellant falls to this fraction
    # of the initial load, the inspector starts the abort retreat (no return, no new inspection) and the run ends
    # as "propellant_reserve" on reaching the holding orbit, instead of emptying the tank near the target.
    # 0 disables the rule; ideal actuation carries no propellant, so the rule never applies to it.
    propellant_reserve_fraction: float = 0.25

    # Relative motion about the target (E.1). "none" keeps free-space dynamics; "cw" adds the Hill/Clohessy-Wiltshire
    # gravity-gradient and Coriolis acceleration for mean motion cw_mean_motion_radps. The Hill frame's radial and
    # along-track axes are given in world axes; cross-track completes the right-handed frame (radial x along-track).
    relative_motion_model: str = "none"
    cw_mean_motion_radps: float = 0.0
    hill_radial_axis_xyz: tuple[float, float, float] = (1.0, 0.0, 0.0)
    hill_along_track_axis_xyz: tuple[float, float, float] = (0.0, 1.0, 0.0)

    # Close-up inspection (C.4): on the close_up command or at close_up_trigger_step (-1 disables), fly to the point
    # at close_up_radius_m (0 = midway between keep-out and standoff) on the line from the target to the designated
    # surface direction (None = the current line of sight), hold there for close_up_hold_steps once settled, then
    # retreat to the outer orbit. Any safety flag during the close-up starts the retreat at once.
    close_up_radius_m: float = 0.0
    close_up_direction_xyz: tuple[float, float, float] | None = None
    close_up_hold_steps: int = 50
    close_up_trigger_step: int = -1
    # With a propellant model, a close-up starts only if the tank stays above the reserve after it: the estimate is
    # the episode's measured burn rate x (hold time + in-and-out travel at the current speed, never slower than
    # close_up_min_speed_mps) x close_up_fuel_margin. Without a propellant model there is no tank to check.
    close_up_fuel_margin: float = 2.0
    close_up_min_speed_mps: float = 0.01

    # Runtime assurance. "cbf" passes every command (Scripted, BC, PPO, manual) through a
    # control-barrier-function filter that keeps the predicted state outside keep-out + margin, inside max range -
    # margin, below speed_fraction x the speed limit and spin_fraction x the spin limit, assuming braking_fraction of
    # the thrust; gain_per_s is the barrier decay rate. "off" leaves commands untouched. The spin cap and the gain are
    # set so that recorded compliant flights (component inspection slews to 94% of the spin limit) are never changed.
    safety_filter: str = "off"
    safety_filter_margin_m: float = 0.5
    safety_filter_speed_fraction: float = 0.95
    safety_filter_spin_fraction: float = 0.98
    safety_filter_gain_per_s: float = 5.0
    safety_filter_braking_fraction: float = 0.8

    # Component planning is opt-in. Legacy observation/action shapes and Total NBV remain unchanged.
    inspection_mode: str = "total_nbv"
    region_history_enabled: bool = False
    inspection_task_semantics: str = "fresh_region_visit_v1"
    segment_regions: tuple[str, ...] = ("mirror", "structure", "sunshield", "bus", "solar_array", "antenna", "sensor", "mli")
    segment_planning_mode: str = "sequential"
    segment_completion_rule: str = "per_region"
    segment_coverage_target: float = .95

    def __post_init__(self) -> None:
        """Check configuration constraints before the task uses these values."""

        # Time and rigid body.
        if self.inspection_mode not in ("total_nbv", "segment_total_nbv"):
            raise ValueError("inspection_mode must be total_nbv or segment_total_nbv")
        if type(self.region_history_enabled) is not bool:
            raise ValueError("region_history_enabled must be a boolean")
        if self.inspection_mode == "segment_total_nbv":
            from autonomous.environment.segment_nbv_planner import SegmentTask
            if self.inspection_task_semantics != "fresh_region_visit_v1":
                raise ValueError("New flights require inspection_task_semantics=fresh_region_visit_v1")
            SegmentTask.from_config(self)
            if self.inspection_target != "whole" or self.survey_mode != "directional":
                raise ValueError("Segment NBV uses segment_regions, not legacy survey selectors")
            if not self.continuous_inspection:
                raise ValueError("Segment tasks require continuous inspection so completion can Hover")
        if self.survey_mode not in ("directional", "regions"):
            raise ValueError("survey_mode must be directional or regions")
        if self.inspection_target not in ("whole", "mirror", "sunshield"):
            raise ValueError("inspection_target must be whole, mirror or sunshield")
        if self.inspection_target != "whole" and self.survey_mode != "regions":
            raise ValueError("Regional inspection requires survey_mode=regions")
        if self.dt_s <= 0:
            raise ValueError("dt_s must be positive")
        if not np.isfinite(self.maneuver_cruise_speed_mps) or self.maneuver_cruise_speed_mps <= 0:
            raise ValueError("maneuver_cruise_speed_mps must be finite and positive")
        if self.mass_kg <= 0 or self.inertia_kgm2 <= 0:
            raise ValueError("mass and inertia must be positive")
        center = np.asarray(self.center_of_mass_body_m)
        if self.camera_up_axis_body not in ("y", "z"):
            raise ValueError("camera_up_axis_body must be y or z")
        if center.shape != (3,) or not np.isfinite(center).all():
            raise ValueError("center of mass must contain three finite body-frame coordinates")
        if self.inertia_tensor_body_kgm2 is not None:
            inertia = np.asarray(self.inertia_tensor_body_kgm2, dtype=float)
            if (inertia.shape != (3, 3) or not np.isfinite(inertia).all()
                    or not np.allclose(inertia, inertia.T, atol=1e-10)
                    or np.linalg.eigvalsh(inertia).min() <= 0):
                raise ValueError("body inertia must be a symmetric positive definite 3x3 tensor")

        if self.thruster_model is not None:
            from autonomous.environment.thruster_actuation import actuator_envelope
            force_limit, torque_limit = actuator_envelope(self.thruster_model)
            for value, limit in ((self.max_thrust_n, force_limit), (self.max_torque_nm, torque_limit)):
                if not np.isfinite(value) or not 0 < value <= limit * (1 + 1e-9):
                    raise ValueError("Requested force/torque exceeds the certified thruster envelope")

        # Mission distances and initial approach range.
        if not 0 < self.keepout_m < self.standoff_m < self.max_range_m:
            raise ValueError("expected keepout < standoff < max_range")
        if not self.standoff_m < self.abort_clearance_m < self.max_range_m:
            raise ValueError("expected standoff < abort_clearance < max_range")
        if self.approach_start_min_m <= self.standoff_m:
            raise ValueError("approach must start outside the standoff radius")
        if self.approach_start_max_m < self.approach_start_min_m:
            raise ValueError("invalid approach start range")

        # Action delay and discrete coverage/candidate counts.
        if self.latency_steps < 0:
            raise ValueError("latency_steps cannot be negative")
        for name in ("observation_delay_steps", "command_delay_steps"):
            if type(getattr(self, name)) is not int or getattr(self, name) < 0:
                raise ValueError(f"{name} must be a non-negative integer")
        if not np.isfinite(self.propellant_reserve_fraction) or not 0 <= self.propellant_reserve_fraction < 1:
            raise ValueError("propellant_reserve_fraction must be in [0, 1)")

        # Relative-motion model and Hill frame.
        if self.relative_motion_model not in ("none", "cw"):
            raise ValueError("relative_motion_model must be 'none' or 'cw'")
        if not np.isfinite(self.cw_mean_motion_radps) or self.cw_mean_motion_radps < 0:
            raise ValueError("cw_mean_motion_radps must be finite and non-negative")
        if self.relative_motion_model == "cw" and self.cw_mean_motion_radps <= 0:
            raise ValueError("relative_motion_model='cw' needs a positive cw_mean_motion_radps")
        radial = np.asarray(self.hill_radial_axis_xyz, dtype=float)
        along = np.asarray(self.hill_along_track_axis_xyz, dtype=float)
        if (radial.shape != (3,) or along.shape != (3,) or not np.isfinite([*radial, *along]).all()
                or not np.isclose(np.linalg.norm(radial), 1, atol=1e-9)
                or not np.isclose(np.linalg.norm(along), 1, atol=1e-9) or abs(radial @ along) > 1e-9):
            raise ValueError("Hill radial and along-track axes must be orthogonal unit vectors")

        # Close-up inspection: the radius is checked against the zones by validate_close_up_radius() once the
        # scene's zones are final (the launcher's first mission carries the default 20 / 25 m zones).
        if not np.isfinite(self.close_up_radius_m) or self.close_up_radius_m < 0:
            raise ValueError("close_up_radius_m must be zero (midway) or a positive distance in metres")
        if self.close_up_direction_xyz is not None:
            direction = np.asarray(self.close_up_direction_xyz, dtype=float)
            if direction.shape != (3,) or not np.isfinite(direction).all() or np.linalg.norm(direction) < 1e-9:
                raise ValueError("close_up_direction_xyz must be a finite non-zero 3-vector")
        if type(self.close_up_hold_steps) is not int or self.close_up_hold_steps < 1:
            raise ValueError("close_up_hold_steps must be a positive integer")
        if type(self.close_up_trigger_step) is not int or self.close_up_trigger_step < -1:
            raise ValueError("close_up_trigger_step must be -1 (disabled) or a step number")
        if not np.isfinite(self.close_up_fuel_margin) or self.close_up_fuel_margin < 1:
            raise ValueError("close_up_fuel_margin must be finite and at least 1")
        if not np.isfinite(self.close_up_min_speed_mps) or self.close_up_min_speed_mps <= 0:
            raise ValueError("close_up_min_speed_mps must be finite and positive")
        validate_safety_filter_settings(
            self.safety_filter, self.safety_filter_margin_m, self.safety_filter_speed_fraction,
            self.safety_filter_spin_fraction, self.safety_filter_gain_per_s, self.safety_filter_braking_fraction)
        if self.coverage_patches < 1:
            raise ValueError("coverage_patches must be positive")
        if self.view_candidates < 1:
            raise ValueError("view_candidates must be positive")

        # Navigation and camera tolerances.
        if self.nbv_travel_weight < 0:
            raise ValueError("nbv_travel_weight cannot be negative")
        if not 0 < self.nbv_goal_tolerance_deg < 180:
            raise ValueError("nbv_goal_tolerance_deg must be between 0 and 180")
        if not 0 < self.camera_alignment_tolerance_deg < 180:
            raise ValueError("camera_alignment_tolerance_deg must be between 0 and 180")


    def validate_close_up_radius(self) -> None:
        """Require an explicit close-up radius strictly between keep-out + tolerance and standoff - tolerance.

        Called where the zones are final: the environment at construction. The launcher builds its first mission
        before the Group 1 scene applies its own zones, so a radius legal on the scene must not fail there.
        """
        if self.close_up_radius_m != 0 and not (
                self.keepout_m + self.standoff_tolerance_m < self.close_up_radius_m
                < self.standoff_m - self.standoff_tolerance_m):
            raise ValueError(f"close_up_radius_m {self.close_up_radius_m} must lie between keep-out + tolerance "
                             f"({self.keepout_m + self.standoff_tolerance_m}) and standoff - tolerance "
                             f"({self.standoff_m - self.standoff_tolerance_m})")

    # Derived maneuver geometry and attitude-control parameters.
    @property
    def close_up_target_radius_m(self) -> float:
        """Close-up radius in metres; the default sits midway between the keep-out shell and the standoff."""
        return self.close_up_radius_m or 0.5 * (self.keepout_m + self.standoff_m)

    @property
    def abort_orbit_radius_m(self) -> float:
        """Place the holding circle beyond clearance with room remaining inside the outer safety boundary."""
        margin = min(self.standoff_tolerance_m, (self.max_range_m - self.abort_clearance_m) * 0.25)
        return self.abort_clearance_m + margin

    @property
    def angular_braking_angle_rad(self) -> float:
        """Conservative scalar stop angle plus two degrees and configured physical-actuator delay.

        Used as a progressive Scripted slowdown region, not a hard stop guarantee. inertia_kgm2 is the largest
        principal inertia for a tensor body. Physical valves additionally reserve 20 percent torque headroom
        and include transport, valve and control-interval delay; the Simple baseline retains its fixed allowance.
        """
        omega = self.angular_velocity_limit_radps
        return angular_braking_angle(
            self.inertia_kgm2, omega, self.max_torque_nm * self.braking_reserve,
        ) + omega * self.braking_delay_s

    @property
    def braking_reserve(self) -> float:
        """Retain 20 percent braking headroom for pulsing/control tracking on physical valves."""
        return 0.8 if self.thruster_model is not None else 1.0

    @property
    def settled_speed_tolerance_mps(self) -> float:
        """Require near-zero motion relative to the physical vehicle's smaller speed envelope."""
        return min(0.1, self.velocity_limit_mps * 0.05) if self.thruster_model is not None else 0.1

    @property
    def braking_delay_s(self) -> float:
        """Inspector planning includes transport/control delay, plus valve delay when valves are selected."""
        if self.thruster_model is None:
            return (self.latency_steps + 1) * self.dt_s if self.inertia_tensor_body_kgm2 is not None else 0.0
        return self.latency_steps * self.dt_s + self.thruster_model["command_delay_s"] + self.dt_s


DEFAULT_MISSION_CONFIG = FreeFlyerConfig()


@dataclass(slots=True)
class ScriptedControllerConfig:
    """Scripted policy settings, readable without importing its Torch controller."""

    # Requested speeds for approach, inspection and abort.
    approach_speed_mps: float = 0.60
    orbit_speed_mps: float = 0.50
    abort_speed_mps: float = 0.80

    # Translation: braking, radial recovery and velocity feedback.
    braking_distance_m: float = 5.0
    radial_gain_per_s: float = 0.35
    velocity_gain_per_s: float = 0.80
    safety_speed_fraction: float = 0.90

    # Attitude: pointing response and angular-velocity feedback.
    attitude_gain_per_s2: float = 0.80
    angular_velocity_gain_per_s: float = 1.20

    # Propellant saving (D.6 follow-up), all 0 = off. Inside a deadband the controller commands nothing and
    # coasts, instead of pulsing valves on every step against errors the valves cannot resolve: translation
    # while the velocity error is below velocity_deadband_mps; attitude while the attitude error is below
    # attitude_deadband_deg and the body turns slower than angular_rate_deadband_radps (both must be set).
    # A channel with its deadband set also saturates as a vector, keeping the requested direction.
    velocity_deadband_mps: float = 0.0
    attitude_deadband_deg: float = 0.0
    angular_rate_deadband_radps: float = 0.0

    # Coasting orbit (D.6 follow-up), all 0 = off. standoff_hold_band_m: during inspection, inside this distance of
    # the standoff the radial part of the velocity error is ignored, so the inspector coasts on straight chords and
    # corrects range only near the band edge. pointing_rate_feedforward (0-1): add that fraction of the sightline's
    # own turn rate, (r x v) / |r|^2, to the attitude request, so the body turns with the orbit instead of lagging it.
    standoff_hold_band_m: float = 0.0
    pointing_rate_feedforward: float = 0.0

    def __post_init__(self) -> None:
        """Check the propellant-saving settings; the remaining fields are checked by the run configuration."""
        if not 0 <= self.pointing_rate_feedforward <= 1:
            raise ValueError("pointing_rate_feedforward must be between 0 and 1")
        for name in ("velocity_deadband_mps", "attitude_deadband_deg", "angular_rate_deadband_radps",
                     "standoff_hold_band_m", "pointing_rate_feedforward"):
            value = getattr(self, name)
            if isinstance(value, bool) or not np.isfinite(value) or value < 0:
                raise ValueError(f"{name} must be finite and non-negative")
        if (self.attitude_deadband_deg > 0) != (self.angular_rate_deadband_radps > 0):
            raise ValueError("attitude_deadband_deg and angular_rate_deadband_radps are set together")


# ========================================================================================================
# STATE INPUT AND TASK RESULTS
# ========================================================================================================
@dataclass(frozen=True, slots=True)
class TargetRelativeState:
    """Batched kinematics shared by truth and estimated state sources.

    Position is measured from the task origin in metres with world-aligned axes. Quaternion XYZW describes body
    orientation in those axes; linear and angular velocity also use those axes (m/s and rad/s). For N inspectors,
    position and velocities have shape (N, 3), and quaternion has shape (N, 4). Fields use matching NumPy arrays or
    Torch tensors.
    """

    position_m: Any
    quaternion_xyzw: Any
    linear_velocity_mps: Any
    angular_velocity_radps: Any

    def to_policy_observation(
        self, *, coverage_fraction: Any, abort_requested: Any, cfg: FreeFlyerConfig,
    ) -> Any:
        """Build (N, 18) observations, broadcasting scalar coverage/abort inputs."""

        return build_observation(
            position_m=self.position_m, quaternion_xyzw=self.quaternion_xyzw,
            linear_velocity_mps=self.linear_velocity_mps,
            angular_velocity_radps=self.angular_velocity_radps,
            coverage_fraction=_broadcast_signal(coverage_fraction, self.position_m, boolean=False),
            abort_requested=_broadcast_signal(abort_requested, self.position_m, boolean=True),
            cfg=cfg,
        )


@dataclass(slots=True)
class MissionProgress:
    """Batched phase/coverage update returned by task rules to the environment."""

    phase: Any
    abort_requested: Any
    trigger_event: Any
    hold_steps: Any
    covered: Any
    gained_patches: Any
    coverage_fraction: Any


@dataclass(slots=True)
class MissionEvaluation:
    """Batched safety and outcome flags calculated from the current task state."""

    phase: Any
    corridor_violation: Any
    keepout_violation: Any
    velocity_violation: Any
    outside_range: Any
    abort_success: Any
    task_success: Any
    terminated: Any


# ========================================================================================================
# BACKEND-INDEPENDENT OBSERVATION BUILDING
# ========================================================================================================
def as_float_array(value: Any) -> Any:
    """Convert numeric or boolean arrays to floats using their existing backend."""

    return value.float() if hasattr(value, "float") else value.astype(float)


def _concatenate(values: tuple[Any, ...], *, axis: int) -> Any:
    """Join observation components using their existing array backend."""

    if values[0].__class__.__module__.startswith("torch"):
        import torch

        return torch.cat(values, dim=axis)
    return np.concatenate(values, axis=axis)


def _as_column(value: Any) -> Any:
    """Turn one (N,) signal into an (N, 1) observation column."""

    return value.unsqueeze(1) if hasattr(value, "unsqueeze") else value[:, None]


def _broadcast_signal(value: Any, like: Any, *, boolean: bool) -> Any:
    """Expand one scalar mission signal to the kinematic batch size."""

    if hasattr(value, "ndim") and value.ndim > 0:
        return value
    count = int(like.shape[0])
    if like.__class__.__module__.startswith("torch"):
        import torch

        dtype = torch.bool if boolean else like.dtype
        return torch.full((count,), value, dtype=dtype, device=like.device)
    return np.full((count,), value, dtype=bool if boolean else float)


def build_observation(
    *, position_m: Any, quaternion_xyzw: Any, linear_velocity_mps: Any, angular_velocity_radps: Any,
    coverage_fraction: Any, abort_requested: Any, cfg: FreeFlyerConfig,
) -> Any:
    """Assemble (N, 18) policy observations in the OBS_* field order.

    Kinematics use the units, axes and shapes defined by TargetRelativeState. Coverage and abort inputs have shape
    (N,). The state method above also accepts scalars and broadcasts them before calling this function.
    """

    range_m = array_norm(position_m, axis=1)
    speed_mps = array_norm(linear_velocity_mps, axis=1)
    return _concatenate(
        (
            position_m / cfg.max_range_m,
            quaternion_xyzw,
            linear_velocity_mps / (_as_column(cfg.velocity_limit_mps)
                                   if getattr(cfg.velocity_limit_mps, "ndim", 0) else cfg.velocity_limit_mps),
            angular_velocity_radps / (_as_column(cfg.angular_velocity_limit_radps)
                                      if getattr(cfg.angular_velocity_limit_radps, "ndim", 0)
                                      else cfg.angular_velocity_limit_radps),
            _as_column((range_m - cfg.standoff_m) / cfg.standoff_m),
            _as_column(as_float_array(coverage_fraction)),
            _as_column(speed_mps / cfg.velocity_limit_mps),
            _as_column(range_m / cfg.max_range_m),
            _as_column(as_float_array(abort_requested)),
        ),
        axis=1,
    )


# ========================================================================================================
# TELEMETRY CONTRACT
# ========================================================================================================
TELEMETRY_FIELDS = (
    "episode_id", "seed", "step", "dt_s", "phase_id",
    "position_m", "quaternion_xyzw", "linear_velocity_mps", "angular_velocity_radps",
    "commanded_action", "applied_action",
    "range_m", "standoff_error_m", "speed_mps", "angular_speed_radps",
    "navigation_goal_index", "nbv_goal_reached_event",
    "camera_pointing_error_deg", "camera_aligned",
    "corridor_angle_deg", "corridor_violation", "keepout_violation", "velocity_violation", "angular_velocity_violation",
    "abort_requested", "abort_trigger_event", "abort_success",
    "coverage_fraction", "new_coverage",
    "translation_effort_ns", "attitude_effort_nms", "reward",
    "task_success", "outside_range", "time_out", "termination_code",
)


def build_telemetry(**values: Any) -> dict[str, Any]:
    """Pack required telemetry fields and the observation version for recording.

    Values are already calculated by the caller; this function only checks required fields and assembles the
    dictionary in TELEMETRY_FIELDS order.
    """

    missing = [field for field in TELEMETRY_FIELDS if field not in values]
    if missing:
        raise KeyError(f"missing telemetry fields: {', '.join(missing)}")
    telemetry = {field: values[field] for field in TELEMETRY_FIELDS}
    telemetry["observation_version"] = OBSERVATION_VERSION
    return telemetry
