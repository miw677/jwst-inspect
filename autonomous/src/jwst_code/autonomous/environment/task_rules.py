"""Shared task rules for the Group 3 environment and all of its policies.

Read in order: maneuver contracts, array helpers, scene-distance configuration, proxy visibility, phase/coverage updates,
safety/completion decisions, then per-step reward. Functions consume supplied state and return results; the
environment owns the persistent task history. No function reads scene files or captures images.

Batched state uses matching NumPy arrays or Torch tensors. Unless stated otherwise, per-environment values have
shape (N,), distances use metres, speeds use m/s, angles use degrees, and counters use control steps.
"""

from __future__ import annotations

from dataclasses import replace
import math
from typing import Any

from autonomous.environment.definitions import (
    MANEUVER_NAMES, PHASE_NAMES, FreeFlyerConfig, MissionEvaluation, MissionPhase, MissionProgress, RewardWeights,
    TerminationCode, as_float_array,
)
from autonomous.environment.flight_math import array_where


# ========================================================================================================
# SHARED MANEUVER CONTRACTS
# ========================================================================================================
# Both UI availability and control-boundary validation read this policy-independent table.
FLIGHT_COMMAND_PHASES = {
    "abort": (MissionPhase.INSPECT, MissionPhase.HOVER),
    "return_to_inspect": (MissionPhase.OUTER_ORBIT,),
    "hover": (MissionPhase.INSPECT,),
    "continue_inspection": (MissionPhase.HOVER,),
    "close_up": (MissionPhase.INSPECT,),
}
HOVER_POSITION_TOLERANCE_M = 0.2
MANEUVER_CRUISE_SPEED_FRACTION = 0.5


# ========================================================================================================
# ARRAY HELPERS
# ========================================================================================================
def _copy_array(value: Any) -> Any:
    """Copy a NumPy array or Torch tensor before changing its entries."""
    return value.clone() if hasattr(value, "clone") else value.copy()


def _constant_bool_mask(reference, value):
    """Return all-true or all-false values with the reference boolean array's shape.

    Boolean operations preserve the NumPy/Torch backend and Torch device. value is a scalar flag; reference is a
    boolean array or tensor.
    """
    return (reference | ~reference) if value else (reference & ~reference)


# ========================================================================================================
# SCENE-DISTANCE CONFIGURATION
# ========================================================================================================
def derive_config_from_scene_zones(base: FreeFlyerConfig, *, keepout_m, standoff_m, outer_range_m):
    """Derive a new task configuration from supplied scene radii in metres.

    Keep existing approach/abort distances when they fit within the new outer range. Otherwise use the existing
    fractions of the available radial span. The caller reads the scene; this function only applies Group 3 distance
    rules.
    """
    available_span_m = outer_range_m - standoff_m

    # Place the abort clearance outside standoff and inside the outer boundary.
    abort_clearance_m = base.abort_clearance_m
    if not standoff_m < abort_clearance_m < outer_range_m:
        abort_clearance_m = standoff_m + 0.35 * available_span_m

    # Keep a valid approach interval, or derive the existing 55%-90% interval.
    approach_start_min_m, approach_start_max_m = base.approach_start_min_m, base.approach_start_max_m
    if not standoff_m < approach_start_min_m <= approach_start_max_m < outer_range_m:
        approach_start_min_m, approach_start_max_m = (
            standoff_m + 0.55 * available_span_m, standoff_m + 0.90 * available_span_m,
        )

    return replace(
        base, keepout_m=keepout_m, standoff_m=standoff_m, max_range_m=outer_range_m,
        abort_clearance_m=abort_clearance_m,
        approach_start_min_m=approach_start_min_m, approach_start_max_m=approach_start_max_m,
    )


# ========================================================================================================
# PROXY COVERAGE VISIBILITY
# ========================================================================================================
def visible_patch_mask(view_directions: Any, surface_normals: Any, half_angle_deg: float) -> Any:
    """Return a boolean (V, P) mask for V views and P proxy surface directions.

    Inputs are unit directions with shapes (V, 3) and (P, 3), expressed in the same axes. A patch qualifies when its
    angle to the view is at most the supplied half-angle. This is a directional coverage proxy, not an image
    analysis or surface-occlusion test.
    """
    if getattr(half_angle_deg, "ndim", 0):
        if hasattr(half_angle_deg, "cos"):
            threshold = (half_angle_deg * (math.pi / 180)).cos()
        else:
            import numpy as np
            threshold = np.cos(np.deg2rad(half_angle_deg))
        if threshold.ndim == 1:
            threshold = threshold[:, None]
    else:
        threshold = math.cos(math.radians(half_angle_deg))
    return view_directions @ surface_normals.T >= threshold


# ========================================================================================================
# PHASE AND COVERAGE PROGRESSION
# ========================================================================================================
def allowed_flight_commands(phase: str) -> tuple[str, ...]:
    """Expose legal user maneuvers; the environment rechecks these rules at the execution boundary."""
    return tuple(
        command for command, phases in FLIGHT_COMMAND_PHASES.items()
        if any(PHASE_NAMES[allowed_phase] == phase for allowed_phase in phases)
    )


def episode_success(coverage, had_violation, abort_count, abort_completed_count, coverage_target=0.95):
    """Evaluate cumulative success for scalars or arrays, independently of episode termination."""
    return (coverage > coverage_target) & (had_violation == False) & (abort_count == abort_completed_count)


def update_mission_progress(
    *, phase: Any, abort_requested: Any, abort_trigger_step: Any, step_count: Any, hold_steps: Any,
    covered: Any, radial_direction: Any, surface_normals: Any, range_m: Any, speed_mps: Any, cfg: FreeFlyerConfig,
) -> MissionProgress:
    """Calculate this step's phase, abort, hold counter and coverage results.

    covered is a boolean (N, P) history; radial_direction is (N, 3) and surface_normals is (P, 3). Other batched
    inputs have shape (N,). Returns MissionProgress without modifying the supplied history arrays. gained_patches is
    a count of new patches; coverage_fraction is a fraction.
    """
    # Work on copies of arrays whose individual entries may change.
    phase = _copy_array(phase)
    covered = _copy_array(covered)

    # Latch a scheduled abort once; a negative trigger step disables scheduling.
    trigger_event = (
        (abort_trigger_step >= 0) & (step_count >= abort_trigger_step)
        & (phase == int(MissionPhase.INSPECT)) & ~abort_requested
    )
    abort_requested = abort_requested | trigger_event

    # Accumulate consecutive stable steps inside the standoff band.
    inside_standoff_band = abs(range_m - cfg.standoff_m) <= cfg.standoff_tolerance_m
    standoff_stable = inside_standoff_band & (speed_mps <= cfg.velocity_limit_mps)
    hold_steps = array_where(standoff_stable, hold_steps + 1, hold_steps * 0)

    # Later phase assignments take precedence; abort overrides normal operation.
    maneuver = (
        (phase == int(MissionPhase.ABORT)) | (phase == int(MissionPhase.OUTER_ORBIT))
        | (phase == int(MissionPhase.RETURN)) | (phase == int(MissionPhase.HOVER))
    )
    not_aborting = ~abort_requested & ~maneuver
    phase[not_aborting & ~inside_standoff_band] = int(MissionPhase.APPROACH)
    phase[not_aborting & inside_standoff_band] = int(MissionPhase.HOLD)
    phase[not_aborting & (hold_steps >= cfg.hold_min_steps)] = int(MissionPhase.INSPECT)
    phase[trigger_event] = int(MissionPhase.ABORT)

    # Hover observes the same patches; the existing history excludes repeat views from coverage gain.
    visible = visible_patch_mask(radial_direction, surface_normals, cfg.coverage_half_angle_deg)
    inspection_phase = (
        (phase == int(MissionPhase.HOLD)) | (phase == int(MissionPhase.INSPECT)) | (phase == int(MissionPhase.HOVER))
    )
    coverage_allowed = inspection_phase & (abs(range_m - cfg.standoff_m) <= cfg.standoff_tolerance_m * 2.0)
    eligible_visible_patches = visible & coverage_allowed[:, None]
    # Eligible patches may already be covered; exclude them only from the gain.
    gained_patches = (eligible_visible_patches & ~covered).sum(1)
    covered = covered | eligible_visible_patches
    coverage_fraction = as_float_array(covered).mean(1)

    return MissionProgress(
        phase=phase, abort_requested=abort_requested, trigger_event=trigger_event, hold_steps=hold_steps,
        covered=covered, gained_patches=gained_patches, coverage_fraction=coverage_fraction,
    )


# ========================================================================================================
# SAFETY, COMPLETION AND TERMINATION
# ========================================================================================================
def evaluate_safety_and_outcome(
    *, phase: Any, abort_requested: Any, range_m: Any, speed_mps: Any, corridor_angle_deg: Any,
    radial_velocity_mps: Any, cfg: FreeFlyerConfig,
) -> MissionEvaluation:
    """Return per-environment safety flags, success flags and termination state.

    Inputs and returned fields have shape (N,). Positive radial velocity means moving outward. abort_success is a
    current-step arrival candidate; the environment also checks the holding-circle radius before counting it.
    task_success stays false until the environment supplies complete history through episode_success(). Timeout
    is evaluated separately. This function does not decide success from current-cycle coverage.
    """
    # Violations are flags: corridor/linear-speed violations alone do not terminate.
    corridor_violation = (phase == int(MissionPhase.APPROACH)) & (
        corridor_angle_deg > cfg.corridor_half_angle_deg
    )
    keepout_violation = range_m < cfg.keepout_m
    velocity_violation = speed_mps > cfg.velocity_limit_mps
    outside_range = range_m > cfg.max_range_m

    # Arrival requires clearance and nearly settled radial motion, with acceptable total speed.
    abort_success = (
        abort_requested & (range_m >= cfg.abort_clearance_m)
        & (abs(radial_velocity_mps) <= cfg.settled_speed_tolerance_mps) & ~velocity_violation
    )

    # The environment supplies cumulative history; success ends a flight only under stop_on_coverage_target.
    task_success = _constant_bool_mask(keepout_violation, False)
    terminated = keepout_violation | outside_range
    phase = _copy_array(phase)

    return MissionEvaluation(
        phase=phase, corridor_violation=corridor_violation, keepout_violation=keepout_violation,
        velocity_violation=velocity_violation, outside_range=outside_range,
        abort_success=abort_success, task_success=task_success, terminated=terminated,
    )


def orbit_cruise_complete(*, range_m, speed_mps, radial_velocity_mps, target_radius_m, cfg):
    """Confirm radius, settled radial motion and actual cruising for all three orbit-entry requests.

    Tangential speed is measured from the physical velocity, not the command. No dwell timer is added.
    The cruise target is resolved from the selected controller's capped configuration before the run.
    """
    tangential_speed = (speed_mps ** 2 - radial_velocity_mps ** 2).clip(0, None) ** 0.5
    return (
        (abs(range_m - target_radius_m) <= cfg.standoff_tolerance_m)
        & (abs(radial_velocity_mps) < cfg.settled_speed_tolerance_mps)
        & (tangential_speed >= MANEUVER_CRUISE_SPEED_FRACTION * cfg.maneuver_cruise_speed_mps)
    )


def cycle_completion_mask(progress, evaluation, cfg):
    """Return (N,) flags for a completed continuous-inspection coverage cycle.

    Requires full (100%) coverage, no abort request, no task termination and continuous mode. This event does not
    reset the body or end the flight; the environment owns cycle counting and clearing coverage for the next cycle.
    Hover defers cycle rollover until inspection resumes, preserving its locked NBV target.
    """
    return (
        (progress.coverage_fraction >= 1.0) & ~progress.abort_requested & ~evaluation.terminated
        & ((progress.phase == int(MissionPhase.HOLD)) | (progress.phase == int(MissionPhase.INSPECT)))
        & _constant_bool_mask(evaluation.terminated, cfg.continuous_inspection)
    )


def compute_termination_codes(step_count: Any, evaluation: MissionEvaluation, truncated: Any) -> Any:
    """Return (N,) numeric termination codes with the step counter's backend/type.

    Outside-range takes priority over keepout. Timeout applies only when no safety termination occurred.
    Successful coverage or retreat never produces a code here; under stop_on_coverage_target the environment
    writes MISSION_SUCCESS itself on the row where the qualified success ends the flight.
    """
    # Start with NONE; keep assignment order to preserve the reason priority.
    codes = step_count * 0
    codes[evaluation.keepout_violation] = int(TerminationCode.KEEPOUT_VIOLATION)
    codes[evaluation.outside_range] = int(TerminationCode.OUTSIDE_MAX_RANGE)
    codes[truncated & ~evaluation.terminated] = int(TerminationCode.TIMEOUT)
    return codes


# ========================================================================================================
# PER-STEP REWARD
# ========================================================================================================
def compute_maneuver_reward(completed, failed, weights):
    """Sum signed one-time outcomes from (N, 4) event arrays; the environment prevents repeated settlement."""
    reward = as_float_array(completed[:, 0]) * 0.0
    for index, name in enumerate(MANEUVER_NAMES):
        reward = reward + as_float_array(completed[:, index]) * getattr(weights, f"{name}_success")
        reward = reward + as_float_array(failed[:, index]) * getattr(weights, f"{name}_failure")
    return reward


def compute_reward(
    *, gained_patches: Any, standoff_error_m: Any, translation_effort_ns: Any,
    evaluation: MissionEvaluation, inspection_started: Any, weights=None, attitude_effort_nms: Any = 0.0,
    maneuver_step: Any = False, maneuver_reward: Any = 0.0, angular_velocity_violation: Any = False,
) -> Any:
    """Return the shared per-step score for any controller.

    Batched values have shape (N,); compatible scalars may broadcast. Coverage uses the number of newly gained
    patches, not the coverage fraction. The caller supplies absolute standoff error in metres and integrated
    actuator effort in N*s / N*m*s. Manual maneuver steps receive only outcome and safety scores;
    coverage and effort measurements are still recorded. Ordinary scoring starts at the first INSPECT step;
    initial APPROACH/HOLD steps receive only safety penalties. The caller resets this flag per episode.
    """
    weights = weights or RewardWeights()

    # Multiple safety violations share one penalty; speeding is scored separately.
    safety_violation = (
        evaluation.keepout_violation | evaluation.outside_range | evaluation.corridor_violation
        | angular_velocity_violation
    )

    # Name each contribution while retaining the existing coefficients and units.
    coverage_reward = weights.coverage * gained_patches
    standoff_penalty = weights.standoff * standoff_error_m
    translation_effort_penalty = weights.effort * translation_effort_ns
    attitude_effort_penalty = weights.attitude_effort * attitude_effort_nms
    safety_penalty = weights.safety * as_float_array(safety_violation)
    speed_penalty = weights.speed * as_float_array(evaluation.velocity_violation)

    inspection_reward = coverage_reward - standoff_penalty - translation_effort_penalty - attitude_effort_penalty
    ordinary_scoring = inspection_started & (maneuver_step == False)
    phase_reward = array_where(ordinary_scoring, inspection_reward, inspection_reward * 0.0)
    return phase_reward + maneuver_reward - safety_penalty - speed_penalty
