"""Scripted component inspection with braking into NBV views on the existing safety shell."""
from __future__ import annotations

import torch

from autonomous.controllers.scripted_controller import ScriptedFlightController
from autonomous.environment.parameter_settings import parameter_rows


class SegmentScriptedFlightController(ScriptedFlightController):
    """Reuse attitude, actuators and all maneuvers; slow only nominal inspection travel near its view."""

    def __init__(self, mission_cfg, policy_cfg=None, *, region_planner=None):
        """Follow the core's live task ownership; no controller or physical reset is needed when switching."""
        super().__init__(mission_cfg, policy_cfg)
        self.region_planner = region_planner

    def _inspection_tangent(self, radial, navigation_goal=None):
        """Scale the original tangent by the existing braking law using remaining shell arc length.

        A current-position goal requests zero tangential speed. The inherited controller still applies
        radial recovery, keep-out escape, physical speed limits, delayed actuation and velocity feedback.
        """
        tangent = super()._inspection_tangent(radial, navigation_goal)
        if self.region_planner is not None and not self.region_planner.active.any():
            return tangent
        if navigation_goal is None:
            return torch.zeros_like(tangent)
        goal = self._prepare_navigation_goal(radial, navigation_goal, radial)
        cosine = (goal * radial).sum(dim=1).clamp(-1, 1)
        sine = torch.linalg.vector_norm(torch.linalg.cross(radial, goal, dim=1), dim=1)
        distance = torch.atan2(sine, cosine) * self.mission_cfg.standoff_m
        speed = self._maneuver_radial_speed(distance, self.policy_cfg.orbit_speed_mps).abs()
        cruise = parameter_rows(self.policy_cfg.orbit_speed_mps, column=False)
        return tangent * (speed / cruise).clamp(max=1)[:, None]
