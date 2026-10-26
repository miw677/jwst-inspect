"""Scripted component inspection with braking into NBV views on the existing safety shell."""
from __future__ import annotations

import torch

from autonomous.controllers.scripted_controller import ScriptedFlightController
from autonomous.environment.definitions import OBS_POSITION
from autonomous.environment.flight_math import rotation_matrix_to_quaternion_xyzw
from autonomous.environment.parameter_settings import parameter_rows


class SegmentScriptedFlightController(ScriptedFlightController):
    """Execute calibrated regional views with existing actuators and all original Total maneuvers."""

    def __init__(self, mission_cfg, policy_cfg=None, *, region_planner=None, regional_module=None):
        """Follow the core's live task ownership; no controller or physical reset is needed when switching."""
        super().__init__(mission_cfg, policy_cfg)
        self.region_planner = region_planner
        self.regional_module = regional_module
        self._pointing_phases = None

    def act(self, observation, navigation_goal=None, pointing_direction=None, inspection_enabled=None,
            flight_phase=None, orbit_normal=None, hover_position_m=None,
            region_mode=None, target_attitude_valid=None, target_attitude=None):
        """Scope the calibrated regional attitude to this control call's authoritative mission phase.

        The viewpoint guidance keys are accepted for the shared controller interface; this live controller reads
        the same guidance from the planner itself.
        """
        self._pointing_phases = flight_phase
        try:
            return super().act(observation, navigation_goal, pointing_direction, inspection_enabled,
                               flight_phase, orbit_normal, hover_position_m)
        finally:
            self._pointing_phases = None

    def _inspection_tangent(self, radial, navigation_goal=None):
        """Scale the original tangent by the existing braking law using remaining shell arc length.

        A current-position goal requests zero tangential speed. The inherited controller still applies
        radial recovery, keep-out escape, physical speed limits, delayed actuation and velocity feedback.
        """
        tangent = super()._inspection_tangent(radial, navigation_goal)
        planner = self.regional_module.planner if self.regional_module is not None else self.region_planner
        if planner is None or not planner.active.any():
            return tangent
        return arc_braked_tangent(self, tangent, radial, navigation_goal)

    def _compute_target_body_quaternion(self, observation, current_quaternion, pointing_direction):
        """Track the exact regional optical roll and offset; leave other rows on original attitude logic."""
        desired = super()._compute_target_body_quaternion(observation, current_quaternion, pointing_direction)
        planner = self.regional_module.planner if self.regional_module is not None else self.region_planner
        if planner is None or self._pointing_phases is None or not planner.active.any():
            return desired
        phases = torch.as_tensor(self._pointing_phases).detach().cpu().numpy()
        position = observation[:, OBS_POSITION] * self.mission_cfg.max_range_m
        active, rotations = planner.attitude_guidance(
            position.detach().cpu().numpy(), phases, current_quaternion.detach().cpu().numpy())
        if not active.any():
            return desired
        selected = torch.as_tensor(active, dtype=torch.bool, device=observation.device)
        rotation = torch.as_tensor(rotations[active], dtype=observation.dtype, device=observation.device)
        desired[selected] = rotation_matrix_to_quaternion_xyzw(rotation)
        mount = torch.as_tensor(planner.geometry.camera_rotation, dtype=rotation.dtype, device=rotation.device)
        # Returning to Total transports the last commanded camera up without changing its control formula.
        self._camera_up[selected] = (rotation @ mount)[:, :, 1]
        return desired


def arc_braked_tangent(controller, tangent, radial, navigation_goal):
    """Scale (N, 3) unit tangents by the controller's braking law over the remaining shell arc to the goal.

    The arc uses the mission standoff, not the actual range; a zero goal falls back to the radial (zero arc) and a
    missing goal requests zero tangential speed. The single owner of the regional braking law: the live Segment
    controller applies it to the whole batch, GuidedScriptedFlightController to region_mode rows only.
    """
    if navigation_goal is None:
        return torch.zeros_like(tangent)
    goal = controller._prepare_navigation_goal(radial, navigation_goal, radial)
    cosine = (goal * radial).sum(dim=1).clamp(-1, 1)
    sine = torch.linalg.vector_norm(torch.linalg.cross(radial, goal, dim=1), dim=1)
    distance = torch.atan2(sine, cosine) * controller.mission_cfg.standoff_m
    speed = controller._maneuver_radial_speed(distance, controller.policy_cfg.orbit_speed_mps).abs()
    cruise = parameter_rows(controller.policy_cfg.orbit_speed_mps, column=False)
    return tangent * (speed / cruise).clamp(max=1)[:, None]
