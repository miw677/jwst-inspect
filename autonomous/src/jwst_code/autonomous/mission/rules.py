"""Mission phases, proxy coverage, safety, reward and termination for NumPy and Torch."""

from __future__ import annotations

import math
from typing import Any

import numpy as np

from autonomous.mission.definitions import (
    FreeFlyerConfig,
    MissionEvaluation,
    MissionPhase,
    MissionProgress,
    TerminationCode,
    array_norm,
    as_float_array,
)


# =============================================================================
# COVERAGE GEOMETRY
# =============================================================================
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


# =============================================================================
# SHARED MISSION ARRAY OPERATIONS
# =============================================================================
# These small operations keep one authoritative set of safety, coverage, and
# reward rules for both offline NumPy validation and the live Torch runtime.
def _copy_array(value: Any) -> Any:
    return value.clone() if hasattr(value, "clone") else value.copy()


def _where(condition: Any, when_true: Any, when_false: Any) -> Any:
    if condition.__class__.__module__.startswith("torch"):
        import torch

        return torch.where(condition, when_true, when_false)
    return np.where(condition, when_true, when_false)


def _clip(
    value: Any, minimum: float | None, maximum: float | None
) -> Any:
    if value.__class__.__module__.startswith("torch"):
        return value.clamp(min=minimum, max=maximum)
    return np.clip(value, minimum, maximum)


def _arccos(value: Any) -> Any:
    if value.__class__.__module__.startswith("torch"):
        import torch

        return torch.acos(value)
    return np.arccos(value)


def _sum(value: Any, *, axis: int) -> Any:
    if value.__class__.__module__.startswith("torch"):
        return value.sum(dim=axis)
    return value.sum(axis=axis)


def _any(value: Any, *, axis: int) -> Any:
    if value.__class__.__module__.startswith("torch"):
        return value.any(dim=axis)
    return value.any(axis=axis)


def _argmax(value: Any, *, axis: int) -> Any:
    if value.__class__.__module__.startswith("torch"):
        return value.argmax(dim=axis)
    return value.argmax(axis=axis)


# =============================================================================
# NEXT-BEST-VIEW PLANNING
# =============================================================================
def visible_patch_mask(
    view_directions: Any,
    surface_normals: Any,
    half_angle_deg: float,
) -> Any:
    """Return which proxy surface patches are visible from each view."""

    return view_directions @ surface_normals.T >= math.cos(
        math.radians(half_angle_deg)
    )


def select_next_view(
    *,
    current_direction: Any,
    covered: Any,
    candidate_directions: Any,
    surface_normals: Any,
    half_angle_deg: float,
    travel_weight: float,
) -> tuple[Any, Any]:
    """Choose one deterministic next-best-view direction per environment.

    The score rewards newly visible proxy patches and mildly penalizes angular
    travel. A caller owns target locking; this pure function only selects a new
    target when asked.
    """

    if current_direction.ndim != 2 or current_direction.shape[1] != 3:
        raise ValueError("current_direction must have shape (N, 3)")
    if candidate_directions.ndim != 2 or candidate_directions.shape[1] != 3:
        raise ValueError("candidate_directions must have shape (C, 3)")
    if surface_normals.ndim != 2 or surface_normals.shape[1] != 3:
        raise ValueError("surface_normals must have shape (P, 3)")
    expected_covered = (current_direction.shape[0], surface_normals.shape[0])
    if tuple(covered.shape) != expected_covered:
        raise ValueError(f"covered must have shape {expected_covered}")
    if travel_weight < 0:
        raise ValueError("travel_weight cannot be negative")

    current_unit = current_direction / _clip(
        array_norm(current_direction, axis=1, keepdims=True), 1e-9, None
    )
    candidate_unit = candidate_directions / _clip(
        array_norm(candidate_directions, axis=1, keepdims=True), 1e-9, None
    )

    visible = visible_patch_mask(
        candidate_unit, surface_normals, half_angle_deg
    )
    newly_visible = visible[None, :, :] & ~covered[:, None, :]
    gain_counts = _sum(as_float_array(newly_visible), axis=2)
    gain_fraction = gain_counts / float(surface_normals.shape[0])

    alignment = _clip(current_unit @ candidate_unit.T, -1.0, 1.0)
    travel_fraction = _arccos(alignment) / math.pi
    score = gain_fraction - travel_weight * travel_fraction

    has_any_gain = _any(gain_counts > 0, axis=1)
    selectable = (gain_counts > 0) | ~has_any_gain[:, None]
    score = _where(selectable, score, score * 0.0 - float("inf"))
    indices = _argmax(score, axis=1)
    if candidate_unit.__class__.__module__.startswith("torch"):
        goals = candidate_unit.index_select(0, indices)
    else:
        goals = candidate_unit[indices]
    return indices, goals


# =============================================================================
# MISSION STATE AND COVERAGE PROGRESSION
# =============================================================================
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
    """Advance phase, abort, hold, and coverage state from simulator state."""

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

    visible = visible_patch_mask(
        radial_direction,
        surface_normals,
        cfg.coverage_half_angle_deg,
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
    coverage_fraction = as_float_array(covered).mean(1)

    return MissionProgress(
        phase=phase,
        abort_requested=abort_requested,
        trigger_event=trigger_event,
        hold_steps=hold_steps,
        covered=covered,
        gained_patches=gained_patches,
        coverage_fraction=coverage_fraction,
    )


# =============================================================================
# SAFETY, SUCCESS, TERMINATION, AND REWARD
# =============================================================================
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
    task_success = abort_success if cfg.continuous_inspection else abort_success | mission_success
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
    codes[evaluation.mission_success & evaluation.task_success] = int(TerminationCode.MISSION_SUCCESS)
    codes[evaluation.abort_success] = int(TerminationCode.ABORT_SUCCESS)
    codes[evaluation.keepout_violation] = int(TerminationCode.KEEPOUT_VIOLATION)
    codes[evaluation.outside_range] = int(TerminationCode.OUTSIDE_MAX_RANGE)
    codes[truncated & ~evaluation.terminated] = int(TerminationCode.TIMEOUT)
    return codes


def compute_reward(
    *,
    gained_patches: Any,
    standoff_error_m: Any,
    translation_effort_ns: Any,
    evaluation: MissionEvaluation,
    weights=None,
    attitude_effort_nms: Any = 0.0,
) -> Any:
    """Score coverage, distance, control effort and safety for any controller."""

    from autonomous.mission.definitions import RewardWeights
    weights = weights or RewardWeights()
    safety_violation = (
        evaluation.keepout_violation
        | evaluation.outside_range
        | evaluation.corridor_violation
    )
    return (
        weights.coverage * gained_patches
        - weights.standoff * standoff_error_m
        - weights.effort * translation_effort_ns
        - weights.attitude_effort * attitude_effort_nms
        - weights.safety * as_float_array(safety_violation)
        - weights.speed * as_float_array(evaluation.velocity_violation)
    )


def _constant_bool(reference, value):
    return (reference | ~reference) if value else (reference & ~reference)


def cycle_completion_mask(progress, evaluation, cfg):
    """A completed repeat survey is an event, never a rigid-body reset."""
    return ((progress.coverage_fraction >= 1.0) & ~progress.abort_requested
            & ~evaluation.terminated & _constant_bool(evaluation.terminated, cfg.continuous_inspection))
