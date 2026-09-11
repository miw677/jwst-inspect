"""Decision state for live image integration; never writes to the simulator.

The current runner supplies truth. A future perception/filter adapter can pass
``PerceptionStateEstimate.state`` to the same update method. Coverage here is
the existing directional proxy, computed from the supplied state only.
"""

from __future__ import annotations

import numpy as np

from autonomous.mission.definitions import FreeFlyerConfig, MissionPhase, TargetRelativeState
from autonomous.mission.rules import (
    evaluate_mission, fibonacci_sphere, select_next_view, cycle_completion_mask,
    update_mission_progress, visible_patch_mask,
)


def copy_state(state: TargetRelativeState) -> TargetRelativeState:
    """Validate a single inspector and isolate the caller's arrays."""
    values = {}
    for name, size in (("position_m", 3), ("quaternion_xyzw", 4),
                       ("linear_velocity_mps", 3), ("angular_velocity_radps", 3)):
        value = np.array(getattr(state, name), dtype=np.float32, copy=True)
        if value.shape != (1, size) or not np.isfinite(value).all():
            raise ValueError(f"{name} must have shape (1, {size}) and be finite")
        values[name] = value
    if not np.allclose(np.linalg.norm(values["quaternion_xyzw"], axis=1), 1, atol=1e-4):
        raise ValueError("decision quaternion must be normalized (xyzw)")
    return TargetRelativeState(**values)


def state_record(state: TargetRelativeState) -> dict:
    state = copy_state(state)
    return {name: getattr(state, name)[0].tolist() for name in
            ("position_m", "quaternion_xyzw", "linear_velocity_mps", "angular_velocity_radps")}


class DecisionStateTracker:
    """Independent phase, coverage and locked NBV history for one episode.

    Call once at each pre-action state k, starting with k=0 after reset.
    Physics termination and evaluation remain owned by IsaacInspectionEnv.
    """

    def __init__(self, cfg: FreeFlyerConfig, *, visual_target_relative_m):
        self.cfg = cfg
        self.visual_target = np.asarray(visual_target_relative_m, dtype=np.float32).reshape(1, 3)
        self.normals = np.asarray(fibonacci_sphere(cfg.coverage_patches), dtype=np.float32)
        self.candidates = np.asarray(fibonacci_sphere(cfg.view_candidates), dtype=np.float32)
        self.covered = np.zeros((1, cfg.coverage_patches), dtype=bool)
        self.phase = np.array([int(MissionPhase.APPROACH)])
        self.hold_steps = np.zeros(1, dtype=np.int64)
        self.abort_requested = np.zeros(1, dtype=bool)
        self.goal = None
        self.last_step = -1

    def _plan(self, radial):
        self.goal_index, self.goal = select_next_view(
            current_direction=radial, covered=self.covered,
            candidate_directions=self.candidates, surface_normals=self.normals,
            half_angle_deg=self.cfg.coverage_half_angle_deg,
            travel_weight=self.cfg.nbv_travel_weight,
        )

    def update(self, state: TargetRelativeState, *, step: int, abort_step: int = -1) -> dict:
        if step != self.last_step + 1:
            raise ValueError("decision updates must be consecutive, starting at step 0")
        state = copy_state(state)
        cfg = self.cfg
        distance = np.linalg.norm(state.position_m, axis=1)
        if np.any(distance < 1e-8):
            raise ValueError("decision position is at the mission origin")
        radial = state.position_m / distance[:, None]
        speed = np.linalg.norm(state.linear_velocity_mps, axis=1)
        if step == 0:
            self._plan(radial)
        else:
            progress = update_mission_progress(
                phase=self.phase, abort_requested=self.abort_requested,
                abort_trigger_step=np.array([abort_step]), step_count=np.array([step]),
                hold_steps=self.hold_steps, covered=self.covered,
                radial_direction=radial, surface_normals=self.normals,
                range_m=distance, speed_mps=speed, cfg=cfg,
            )
            self.phase, self.hold_steps = progress.phase, progress.hold_steps
            self.covered, self.abort_requested = progress.covered, progress.abort_requested
            visible = visible_patch_mask(self.goal, self.normals, cfg.coverage_half_angle_deg)
            angle = np.rad2deg(np.arccos(np.clip(np.sum(radial * self.goal, axis=1), -1, 1)))
            if bool(self.phase[0] == MissionPhase.INSPECT) and (
                angle[0] <= cfg.nbv_goal_tolerance_deg or not np.any(visible & ~self.covered)
            ):
                self._plan(radial)
            axis = np.asarray(cfg.approach_axis_xyz, dtype=np.float32)
            axis /= np.linalg.norm(axis)
            evaluation = evaluate_mission(
                phase=self.phase, abort_requested=self.abort_requested,
                range_m=distance, speed_mps=speed,
                corridor_angle_deg=np.rad2deg(np.arccos(np.clip(radial @ axis, -1, 1))),
                radial_velocity_mps=np.sum(state.linear_velocity_mps * radial, axis=1),
                coverage_fraction=progress.coverage_fraction,
                hold_steps=self.hold_steps, cfg=cfg,
            )
            self.phase = evaluation.phase
            if bool(cycle_completion_mask(progress, evaluation, cfg)[0]):
                self.covered[:] = False
                self._plan(radial)
        direction = self.visual_target - state.position_m
        direction /= np.maximum(np.linalg.norm(direction, axis=1, keepdims=True), 1e-8)
        self.last_step = step
        return {
            "observation": state.to_policy_observation(
                coverage_fraction=self.covered.astype(np.float32).mean(axis=1),
                abort_requested=self.abort_requested, cfg=cfg),
            "navigation_goal": self.goal.copy(),
            "pointing_direction": direction,
            "inspection_enabled": (self.phase == MissionPhase.INSPECT),
        }
