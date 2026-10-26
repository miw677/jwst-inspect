"""Scripted flight that follows per-row viewpoint guidance supplied with the controller inputs.

The learning teacher (GPU batch flights, demonstration relabelling, DAgger) has no live SegmentNBVPlanner, so the
environment hands it the planner's decisions as three inputs per row:

- region_mode (N,) bool: the inspection tangent brakes into the view by the remaining shell arc
  (segment_scripted_controller.arc_braked_tangent) instead of cruising at constant speed;
- target_attitude_valid (N,) bool and target_attitude (N, 4) XYZW: the attitude target is the supplied body
  quaternion, and its camera up becomes the roll memory carried after the view.

Each choice is a per-row torch.where over the unchanged Scripted result, with no host synchronisation, so rows
without guidance, and calls without the keys, are exactly ScriptedFlightController. The environment owns which rows
are guided (mode, goal and phase); live Scripted flights keep SegmentScriptedFlightController, which reads the
same guidance from the planner itself.
"""
from __future__ import annotations

import torch

from autonomous.controllers.scripted_controller import ScriptedFlightController
from autonomous.controllers.segment_scripted_controller import arc_braked_tangent
from autonomous.environment.flight_math import rotate_vectors_xyzw


class GuidedScriptedFlightController(ScriptedFlightController):
    """Batched learning teacher: the Scripted law plus regional braking and attitude targets given as inputs."""

    def __init__(self, mission_cfg=None, policy_cfg=None):
        super().__init__(mission_cfg, policy_cfg)
        # (region_mode, target_attitude_valid, target_attitude) of the running act() call; never kept across calls.
        self._guidance = None

    def act(self, observation, navigation_goal=None, pointing_direction=None, inspection_enabled=None,
            flight_phase=None, orbit_normal=None, hover_position_m=None,
            region_mode=None, target_attitude_valid=None, target_attitude=None):
        """Return Scripted actions with this call's viewpoint guidance applied row by row.

        region_mode and target_attitude_valid accept a scalar or (N,); target_attitude accepts (4,) or (N, 4) and
        is read only on valid rows. Absent or all-False keys give exactly the Scripted actions. As in the Scripted
        attitude law, the target attitude applies only when pointing_direction is supplied.
        """
        if target_attitude_valid is not None and target_attitude is None:
            raise ValueError("target_attitude_valid requires target_attitude")
        self._guidance = (region_mode, target_attitude_valid, target_attitude)
        try:
            return super().act(observation, navigation_goal, pointing_direction, inspection_enabled,
                               flight_phase, orbit_normal, hover_position_m)
        finally:
            self._guidance = None

    def _inspection_tangent(self, radial, navigation_goal=None):
        """Brake by the remaining shell arc on region_mode rows; other rows keep the constant-cruise tangent."""
        tangent = super()._inspection_tangent(radial, navigation_goal)
        if self._guidance is None or self._guidance[0] is None:
            return tangent
        region = self._inspection_mask(radial, self._guidance[0], "region_mode")
        return torch.where(region[:, None], arc_braked_tangent(self, tangent, radial, navigation_goal), tangent)

    def _compute_target_body_quaternion(self, observation, current_quaternion, pointing_direction):
        """Track target_attitude on valid rows and keep its camera up as the roll memory after the view."""
        desired = super()._compute_target_body_quaternion(observation, current_quaternion, pointing_direction)
        if self._guidance is None or self._guidance[1] is None:
            return desired
        count = observation.shape[0]
        valid = self._inspection_mask(observation, self._guidance[1], "target_attitude_valid")[:, None]
        target = torch.as_tensor(self._guidance[2], dtype=observation.dtype, device=observation.device)
        if tuple(target.shape) == (4,):
            target = target.unsqueeze(0).expand(count, -1)
        if tuple(target.shape) != (count, 4):
            raise ValueError("target_attitude must have shape (4,) or (N, 4)")
        # The mission's camera-up body axis under the target attitude (Segment uses the candidate's mount up).
        local_up = observation.new_zeros((count, 3))
        local_up[:, 1 if self.mission_cfg.camera_up_axis_body == "y" else 2] = 1.0
        self._camera_up = torch.where(valid, rotate_vectors_xyzw(target, local_up), self._camera_up)
        return torch.where(valid, target, desired)
