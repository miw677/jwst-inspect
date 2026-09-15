"""NBV candidate scoring, goal locking and reselection for the inspection task.

The environment owns coverage. This planner reads that coverage and owns only the candidate directions, current goal
and goal-reached event. Goals describe inspection positions around the task origin; camera pointing is independent.
"""
from __future__ import annotations

import math
from typing import TYPE_CHECKING, Any

import numpy as np

from autonomous.environment.definitions import FreeFlyerConfig, MissionPhase, as_float_array
from autonomous.environment.flight_math import array_norm, array_sum, array_where, fibonacci_sphere
from autonomous.environment.task_rules import visible_patch_mask

if TYPE_CHECKING:
    import torch


# ========================================================================================================
# ARRAY HELPERS
# ========================================================================================================
def _clip(value: Any, minimum: float | None, maximum: float | None) -> Any:
    """Limit values using their existing NumPy or Torch backend."""
    if value.__class__.__module__.startswith("torch"):
        return value.clamp(min=minimum, max=maximum)
    return np.clip(value, minimum, maximum)


def _arccos(value: Any) -> Any:
    """Return angles in radians using the input's array backend."""
    if value.__class__.__module__.startswith("torch"):
        import torch

        return torch.acos(value)
    return np.arccos(value)


def _any(value: Any, *, axis: int) -> Any:
    """Reduce a boolean array along one axis."""
    if value.__class__.__module__.startswith("torch"):
        return value.any(dim=axis)
    return value.any(axis=axis)


def _argmax(value: Any, *, axis: int) -> Any:
    """Return the first maximum's index along one axis."""
    if value.__class__.__module__.startswith("torch"):
        return value.argmax(dim=axis)
    return value.argmax(axis=axis)


# ========================================================================================================
# CANDIDATE SCORING AND SELECTION
# ========================================================================================================
def select_next_view(
    *, current_direction: Any, covered: Any, candidate_directions: Any, surface_normals: Any,
    half_angle_deg: float, travel_weight: float,
) -> tuple[Any, Any]:
    """Choose one deterministic next-best-view direction per environment.

    Use matching NumPy arrays or Torch tensors on the same device: current_direction (N, 3), covered (N, P),
    candidate_directions (C, 3), and unit surface_normals (P, 3). Directions use the same world axes; covered is
    boolean. N is the batch size, C the candidate count, P the proxy patch count.

    Score = new patch count / P - travel_weight * angular travel / pi.
    half_angle_deg controls directional proxy visibility, not image visibility. Candidates with no gain are excluded
    if any candidate has positive gain. If none does, all candidates remain eligible under the same scoring rule.

    Returns selected indices (N,) and normalized goal directions (N, 3). Ties select the first candidate.
    Inputs are unchanged; the caller locks goals.
    """
    # Validate the shared batch, direction and coverage shapes.
    if current_direction.ndim != 2 or current_direction.shape[1] != 3:
        raise ValueError("current_direction must have shape (N, 3)")
    if candidate_directions.ndim != 2 or candidate_directions.shape[1] != 3:
        raise ValueError("candidate_directions must have shape (C, 3)")
    if surface_normals.ndim != 2 or surface_normals.shape[1] != 3:
        raise ValueError("surface_normals must have shape (P, 3)")
    expected_covered_shape = (current_direction.shape[0], surface_normals.shape[0])
    if tuple(covered.shape) != expected_covered_shape:
        raise ValueError(f"covered must have shape {expected_covered_shape}")
    if travel_weight < 0:
        raise ValueError("travel_weight cannot be negative")

    # Normalize directions before comparing angular distance and visibility.
    current_unit = current_direction / _clip(array_norm(current_direction, axis=1, keepdims=True), 1e-9, None)
    candidate_unit = candidate_directions / _clip(array_norm(candidate_directions, axis=1, keepdims=True), 1e-9, None)

    # Candidate visibility (C, P) becomes new coverage per environment (N, C, P).
    candidate_visible_patches = visible_patch_mask(candidate_unit, surface_normals, half_angle_deg)
    newly_visible_patches = candidate_visible_patches[None, :, :] & ~covered[:, None, :]
    gain_counts = array_sum(as_float_array(newly_visible_patches), axis=2)
    gain_fraction = gain_counts / float(surface_normals.shape[0])

    # Both terms have shape (N, C); travel_fraction spans zero to one.
    alignment = _clip(current_unit @ candidate_unit.T, -1.0, 1.0)
    travel_fraction = _arccos(alignment) / math.pi
    candidate_scores = gain_fraction - travel_weight * travel_fraction

    # Prefer candidates with gain; retain the existing fallback when all are spent.
    has_any_gain = _any(gain_counts > 0, axis=1)
    selectable = (gain_counts > 0) | ~has_any_gain[:, None]
    candidate_scores = array_where(selectable, candidate_scores, candidate_scores * 0.0 - float("inf"))

    # Select without modifying the caller's coverage or locked goal.
    selected_indices = _argmax(candidate_scores, axis=1)
    if candidate_unit.__class__.__module__.startswith("torch"):
        selected_directions = candidate_unit.index_select(0, selected_indices)
    else:
        selected_directions = candidate_unit[selected_indices]
    return selected_indices, selected_directions


# ========================================================================================================
# LOCKED GOALS AND PER-STEP RESELECTION
# ========================================================================================================
class NBVPlanner:
    """Maintain one locked navigation direction per environment using Torch.

    The environment supplies coverage and phases. This class updates only its own goal state;
    it does not update coverage or compute force/torque actions.
    """

    def __init__(
        self, cfg: FreeFlyerConfig, surface_normals: torch.Tensor, num_envs: int, device: str | torch.device,
    ) -> None:
        """Create fixed candidates and empty goals on the requested device."""
        import torch

        self.cfg = cfg
        self.surface_normals = surface_normals
        self.candidate_directions = torch.tensor(
            fibonacci_sphere(cfg.view_candidates), dtype=torch.float32, device=device,
        )

        # The environment selects initial goals during reset; -1 means unassigned.
        self.goal_direction = torch.zeros(num_envs, 3, device=device)
        self.goal_index = torch.full((num_envs,), -1, dtype=torch.long, device=device)
        self.goal_reached_event = torch.zeros(num_envs, dtype=torch.bool, device=device)

    def select_and_lock_goal(
        self, env_ids: torch.Tensor, radial: torch.Tensor, covered: torch.Tensor,
    ) -> None:
        """Select and store goals for the specified environments.

        env_ids (K,) indexes the full batch. radial (K, 3) already contains only those environments' unit directions,
        from the task origin to Inspector. covered (N, P) is the full coverage batch and is indexed here.

        Used for initial goals, new coverage cycles and per-step reselection. Preserve goal_reached_event:
        a new goal must not erase the old goal's arrival event before the environment records it.
        """
        selected_indices, selected_directions = select_next_view(
            current_direction=radial, covered=covered[env_ids], candidate_directions=self.candidate_directions,
            surface_normals=self.surface_normals, half_angle_deg=self.cfg.coverage_half_angle_deg,
            travel_weight=self.cfg.nbv_travel_weight,
        )
        self.goal_index[env_ids] = selected_indices
        self.goal_direction[env_ids] = selected_directions

    def update_locked_goal(self, radial: torch.Tensor, covered: torch.Tensor, phase: torch.Tensor) -> None:
        """Check existing goals and reselect only where INSPECT requires it.

        Inputs cover the full batch: unit radial directions (N, 3), boolean covered patches (N, P), and phase IDs (N,).
        Angles are measured in degrees. Reaching the goal or exhausting its visible patches triggers reselection.
        Other goals remain locked; supplied coverage and phases remain unchanged.
        """
        import torch

        # Check whether the locked goal can still add coverage.
        is_inspecting = phase == int(MissionPhase.INSPECT)
        if not is_inspecting.any():
            self.goal_reached_event.zero_()
            return
        goal_visible_patches = visible_patch_mask(
            self.goal_direction, self.surface_normals, self.cfg.coverage_half_angle_deg,
        )
        goal_has_uncovered_patches = torch.any(goal_visible_patches & ~covered, dim=1)

        # Measure arrival against the old goal, before any reselection.
        goal_alignment = torch.sum(radial * self.goal_direction, dim=1).clamp(-1.0, 1.0)
        goal_angle_deg = torch.rad2deg(torch.acos(goal_alignment))
        self.goal_reached_event = is_inspecting & (goal_angle_deg <= self.cfg.nbv_goal_tolerance_deg)

        # Only active inspection goals can be replaced by this per-step update.
        needs_replan = is_inspecting & (self.goal_reached_event | ~goal_has_uncovered_patches)
        replan_env_ids = torch.nonzero(needs_replan, as_tuple=False).flatten()
        if replan_env_ids.numel():
            self.select_and_lock_goal(replan_env_ids, radial[replan_env_ids], covered)
