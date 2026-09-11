"""Batched PyTorch guidance for approach, inspection, abort and camera pointing.

The controller converts the 18-value observation and optional guidance into
six normalized world-frame force and torque commands.
"""

from __future__ import annotations

import torch

from autonomous.mission.definitions import (
    ACTION_SIZE,
    OBSERVATION_SIZE,
    OBS_ABORT_REQUESTED,
    OBS_ANGULAR_VELOCITY,
    OBS_LINEAR_VELOCITY,
    OBS_POSITION,
    OBS_QUATERNION,
    FreeFlyerConfig,
    ScriptedControllerConfig,
    rotate_vectors_xyzw,
)


# =============================================================================
# SCRIPTED 6-DOF CONTROLLER
# =============================================================================
class ScriptedFlightController:
    """Fly approach, hold, 3D inspection, and abort mission phases."""

    def __init__(
        self,
        mission_cfg: FreeFlyerConfig | None = None,
        policy_cfg: ScriptedControllerConfig | None = None,
    ) -> None:
        self.mission_cfg = mission_cfg or FreeFlyerConfig()
        self.cfg = policy_cfg or ScriptedControllerConfig()
        if self.cfg.angular_velocity_gain_per_s <= 0:
            raise ValueError("angular velocity damping gain must be positive")
        if self.mission_cfg.max_torque_nm <= 0 or self.mission_cfg.angular_velocity_limit_radps <= 0:
            raise ValueError("torque and angular speed limits must be positive")
        self._camera_up: torch.Tensor | None = None

    # -------------------------------------------------------------------------
    # CONTROLLER STATE AND ACTION CONSTRUCTION
    # -------------------------------------------------------------------------
    def reset(self, mask: torch.Tensor | None = None) -> None:
        """Clear controller memory for all or selected environments."""

        if mask is None:
            self._camera_up = None
            return
        if self._camera_up is not None:
            selected = torch.as_tensor(
                mask, dtype=torch.bool, device=self._camera_up.device
            )
            self._camera_up[selected] = 0.0

    def act(
        self,
        observation: torch.Tensor,
        navigation_goal: torch.Tensor | None = None,
        pointing_direction: torch.Tensor | None = None,
        inspection_enabled: torch.Tensor | bool | None = None,
    ) -> torch.Tensor:
        """Return one normalized force/torque action per environment.

        ``observation`` is the stable 18-D policy state. ``navigation_goal``
        selects where the Inspector should fly, while ``pointing_direction``
        independently selects where its body-mounted camera should look.
        ``inspection_enabled`` comes from the environment's authoritative
        mission phase, so the controller does not duplicate hold/phase state.
        """

        if not torch.is_tensor(observation):
            raise TypeError("observation must be a PyTorch tensor")
        obs = observation.unsqueeze(0) if observation.ndim == 1 else observation
        if obs.ndim != 2 or obs.shape[1] != OBSERVATION_SIZE:
            raise ValueError(
                f"observation must have shape ({OBSERVATION_SIZE},) or "
                f"(N, {OBSERVATION_SIZE})"
            )

        mission = self.mission_cfg
        position = obs[:, OBS_POSITION] * mission.max_range_m
        velocity = obs[:, OBS_LINEAR_VELOCITY] * mission.velocity_limit_mps
        abort = obs[:, OBS_ABORT_REQUESTED] >= 0.5
        range_m = torch.linalg.norm(position, dim=1)
        radial = position / range_m.unsqueeze(1).clamp_min(1e-8)
        standoff_error = range_m - mission.standoff_m
        inspect = self._inspection_mask(obs, inspection_enabled) & ~abort

        desired_velocity = self._desired_velocity(
            radial,
            range_m,
            standoff_error,
            abort,
            inspect,
            navigation_goal,
        )
        acceleration = self.cfg.velocity_gain_per_s * (
            desired_velocity - velocity
        )
        normalized_force = (
            mission.mass_kg * acceleration / mission.max_thrust_n
        )

        action = obs.new_zeros((obs.shape[0], ACTION_SIZE))
        action[:, :3] = normalized_force.clamp(-1.0, 1.0)
        action[:, 3:] = self._attitude_action(obs, pointing_direction)
        return action

    @staticmethod
    def _inspection_mask(
        observation: torch.Tensor,
        inspection_enabled: torch.Tensor | bool | None,
    ) -> torch.Tensor:
        """Normalize the environment-owned inspection flag to shape ``(N,)``."""

        if inspection_enabled is None:
            return torch.zeros(
                observation.shape[0], dtype=torch.bool, device=observation.device
            )
        result = torch.as_tensor(
            inspection_enabled, dtype=torch.bool, device=observation.device
        )
        if result.ndim == 0:
            result = result.expand(observation.shape[0])
        if tuple(result.shape) != (observation.shape[0],):
            raise ValueError("inspection_enabled must be scalar or have shape (N,)")
        return result

    # -------------------------------------------------------------------------
    # APPROACH, STANDOFF, INSPECTION, AND ABORT TRANSLATION
    # -------------------------------------------------------------------------
    def _desired_velocity(
        self,
        radial: torch.Tensor,
        range_m: torch.Tensor,
        error: torch.Tensor,
        abort: torch.Tensor,
        inspect: torch.Tensor,
        navigation_goal: torch.Tensor | None = None,
    ) -> torch.Tensor:
        mission = self.mission_cfg
        max_speed = self.cfg.safety_speed_fraction * mission.velocity_limit_mps

        inbound_speed = (
            self.cfg.radial_gain_per_s * error
        ).clamp(0.04, self.cfg.approach_speed_mps)
        desired = -radial * inbound_speed.unsqueeze(1)

        # Reduce closing speed continuously across the final braking distance.
        braking_command = (
            -self.cfg.approach_speed_mps
            * error
            / self.cfg.braking_distance_m
        ).clamp(-self.cfg.approach_speed_mps, self.cfg.approach_speed_mps)
        braking = torch.abs(error) <= self.cfg.braking_distance_m
        desired[braking] = radial[braking] * braking_command[braking].unsqueeze(1)

        radial_command = -self.cfg.radial_gain_per_s * error
        tangent = self._inspection_tangent(radial, navigation_goal)
        desired[inspect] = (
            radial[inspect] * radial_command[inspect].unsqueeze(1)
            + tangent[inspect] * self.cfg.orbit_speed_mps
        )

        abort_speed = torch.where(
            range_m < mission.abort_clearance_m,
            torch.full_like(range_m, self.cfg.abort_speed_mps),
            torch.full_like(range_m, 0.05),
        )
        desired[abort] = radial[abort] * abort_speed[abort].unsqueeze(1)

        emergency = range_m < mission.keepout_m * 1.25
        desired[emergency] = radial[emergency] * max(
            self.cfg.abort_speed_mps, 0.25
        )

        desired_norm = torch.linalg.norm(desired, dim=1, keepdim=True)
        speed_scale = (
            max_speed / desired_norm.clamp_min(1e-8)
        ).clamp(max=1.0)
        return desired * speed_scale

    # -------------------------------------------------------------------------
    # THREE-DIMENSIONAL NEXT-BEST-VIEW GUIDANCE
    # -------------------------------------------------------------------------
    def _inspection_tangent(
        self,
        radial: torch.Tensor,
        navigation_goal: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Point along the sphere's shortest path to a locked NBV goal."""

        goal = self._prepare_navigation_goal(radial, navigation_goal)
        tangent = goal - torch.sum(goal * radial, dim=1, keepdim=True) * radial
        tangent_norm = torch.linalg.norm(tangent, dim=1, keepdim=True)

        fallback_goal = self._fallback_goal(radial)
        fallback = fallback_goal - torch.sum(
            fallback_goal * radial, dim=1, keepdim=True
        ) * radial
        fallback = fallback / torch.linalg.norm(
            fallback, dim=1, keepdim=True
        ).clamp_min(1e-8)
        return torch.where(
            tangent_norm > 1e-8,
            tangent / tangent_norm.clamp_min(1e-8),
            fallback,
        )

    def _prepare_navigation_goal(
        self,
        radial: torch.Tensor,
        navigation_goal: torch.Tensor | None,
    ) -> torch.Tensor:
        """Normalize and batch a planner goal without changing observation."""

        if navigation_goal is None:
            return self._fallback_goal(radial)
        goal = self._batched_vector(navigation_goal, radial, "navigation_goal")
        goal_norm = torch.linalg.norm(goal, dim=1, keepdim=True)
        return torch.where(
            goal_norm > 1e-8,
            goal / goal_norm.clamp_min(1e-8),
            self._fallback_goal(radial),
        )

    @staticmethod
    def _fallback_goal(radial: torch.Tensor) -> torch.Tensor:
        """Return a deterministic non-planar direction when no goal is given."""

        z_axis = torch.zeros_like(radial)
        z_axis[:, 2] = 1.0
        y_axis = torch.zeros_like(radial)
        y_axis[:, 1] = 1.0
        return torch.where(
            (torch.abs(radial[:, 2]) > 0.9).unsqueeze(1), y_axis, z_axis
        )

    # -------------------------------------------------------------------------
    # CAMERA LOOK-AT FRAME WITH MINIMUM-ROLL TRANSPORT
    # -------------------------------------------------------------------------
    @staticmethod
    def _batched_vector(
        value: torch.Tensor,
        like: torch.Tensor,
        name: str,
    ) -> torch.Tensor:
        vector = torch.as_tensor(value, dtype=like.dtype, device=like.device)
        if vector.ndim == 1:
            if tuple(vector.shape) != (3,):
                raise ValueError(f"{name} must have shape (3,) or (N, 3)")
            vector = vector.unsqueeze(0).expand(like.shape[0], -1)
        if tuple(vector.shape) != (like.shape[0], 3):
            raise ValueError(f"{name} must have shape (3,) or (N, 3)")
        return vector

    def _prepare_pointing_direction(
        self,
        observation: torch.Tensor,
        current_quaternion: torch.Tensor,
        pointing_direction: torch.Tensor,
    ) -> torch.Tensor:
        """Normalize one target line of sight for every environment."""

        direction = self._batched_vector(
            pointing_direction, observation[:, :3], "pointing_direction"
        )

        # A zero direction falls back to the camera's current boresight. USD
        # cameras look down local -Z; the mount maps that to body local -X.
        local_forward = observation.new_zeros((observation.shape[0], 3))
        local_forward[:, 0] = -1.0
        current_forward = rotate_vectors_xyzw(
            current_quaternion, local_forward
        )
        direction_norm = torch.linalg.norm(direction, dim=1, keepdim=True)
        return torch.where(
            direction_norm > 1e-8,
            direction / direction_norm.clamp_min(1e-8),
            current_forward,
        )

    def _previous_camera_up(
        self,
        observation: torch.Tensor,
        current_quaternion: torch.Tensor,
    ) -> torch.Tensor:
        """Use transported up, or initialize it from the live body pose."""

        count = observation.shape[0]
        if (
            self._camera_up is None
            or tuple(self._camera_up.shape) != (count, 3)
            or self._camera_up.device != observation.device
            or self._camera_up.dtype != observation.dtype
        ):
            self._camera_up = observation.new_zeros((count, 3))

        local_up = observation.new_zeros((count, 3))
        local_up[:, 1] = 1.0
        current_up = rotate_vectors_xyzw(current_quaternion, local_up)
        stored_norm = torch.linalg.norm(
            self._camera_up, dim=1, keepdim=True
        )
        return torch.where(
            stored_norm > 1e-8,
            self._camera_up / stored_norm.clamp_min(1e-8),
            current_up,
        )

    @staticmethod
    def _fallback_camera_up(forward: torch.Tensor) -> torch.Tensor:
        """Choose a nonparallel world axis only at a look-at singularity."""

        world_z = torch.zeros_like(forward)
        world_z[:, 2] = 1.0
        world_y = torch.zeros_like(forward)
        world_y[:, 1] = 1.0
        reference = torch.where(
            (torch.abs(forward[:, 2]) < 0.9).unsqueeze(1), world_z, world_y
        )
        projected = reference - torch.sum(
            reference * forward, dim=1, keepdim=True
        ) * forward
        return projected / torch.linalg.norm(
            projected, dim=1, keepdim=True
        ).clamp_min(1e-8)

    def _desired_camera_quaternion(
        self,
        observation: torch.Tensor,
        pointing_direction: torch.Tensor,
    ) -> torch.Tensor:
        """Build a target-facing body quaternion with continuous camera roll."""

        raw_current = observation[:, OBS_QUATERNION]
        current = raw_current / torch.linalg.norm(
            raw_current, dim=1, keepdim=True
        ).clamp_min(1e-12)
        forward = self._prepare_pointing_direction(
            observation, current, pointing_direction
        )

        # Project the previous up vector into the new image plane. This is the
        # nearest valid up direction and avoids fixed-world-up pole flips.
        previous_up = self._previous_camera_up(observation, current)
        projected_up = previous_up - torch.sum(
            previous_up * forward, dim=1, keepdim=True
        ) * forward
        projected_norm = torch.linalg.norm(projected_up, dim=1, keepdim=True)
        camera_up = torch.where(
            projected_norm > 1e-8,
            projected_up / projected_norm.clamp_min(1e-8),
            self._fallback_camera_up(forward),
        )
        self._camera_up = camera_up.detach().clone()

        # Camera boresight is body -X and camera up is body +Y.
        body_x = -forward
        body_z = torch.linalg.cross(body_x, camera_up, dim=1)
        body_z = body_z / torch.linalg.norm(
            body_z, dim=1, keepdim=True
        ).clamp_min(1e-8)
        body_y = torch.linalg.cross(body_z, body_x, dim=1)
        body_y = body_y / torch.linalg.norm(
            body_y, dim=1, keepdim=True
        ).clamp_min(1e-8)
        rotation = torch.stack((body_x, body_y, body_z), dim=2)
        return self._rotation_matrix_to_quaternion_xyzw(rotation)

    @staticmethod
    def _rotation_matrix_to_quaternion_xyzw(
        matrix: torch.Tensor,
    ) -> torch.Tensor:
        """Convert batched body-to-world matrices to XYZW quaternions."""

        quaternion = matrix.new_zeros((matrix.shape[0], 4))
        m00, m01, m02 = matrix[:, 0, 0], matrix[:, 0, 1], matrix[:, 0, 2]
        m10, m11, m12 = matrix[:, 1, 0], matrix[:, 1, 1], matrix[:, 1, 2]
        m20, m21, m22 = matrix[:, 2, 0], matrix[:, 2, 1], matrix[:, 2, 2]
        trace = m00 + m11 + m22

        trace_case = trace > 0.0
        x_case = (~trace_case) & (m00 > m11) & (m00 > m22)
        y_case = (~trace_case) & (~x_case) & (m11 > m22)
        z_case = ~(trace_case | x_case | y_case)

        def fill(mask: torch.Tensor, values: tuple[torch.Tensor, ...]) -> None:
            for column, value in enumerate(values):
                quaternion[mask, column] = value[mask]

        scale = 2.0 * torch.sqrt((trace + 1.0).clamp_min(1e-12))
        fill(
            trace_case,
            (
                (m21 - m12) / scale,
                (m02 - m20) / scale,
                (m10 - m01) / scale,
                0.25 * scale,
            ),
        )
        scale = 2.0 * torch.sqrt(
            (1.0 + m00 - m11 - m22).clamp_min(1e-12)
        )
        fill(
            x_case,
            (
                0.25 * scale,
                (m01 + m10) / scale,
                (m02 + m20) / scale,
                (m21 - m12) / scale,
            ),
        )
        scale = 2.0 * torch.sqrt(
            (1.0 + m11 - m00 - m22).clamp_min(1e-12)
        )
        fill(
            y_case,
            (
                (m01 + m10) / scale,
                0.25 * scale,
                (m12 + m21) / scale,
                (m02 - m20) / scale,
            ),
        )
        scale = 2.0 * torch.sqrt(
            (1.0 + m22 - m00 - m11).clamp_min(1e-12)
        )
        fill(
            z_case,
            (
                (m02 + m20) / scale,
                (m12 + m21) / scale,
                0.25 * scale,
                (m10 - m01) / scale,
            ),
        )
        return quaternion / torch.linalg.norm(
            quaternion, dim=1, keepdim=True
        ).clamp_min(1e-12)

    # -------------------------------------------------------------------------
    # QUATERNION ERROR AND PHYSX TORQUE COMMAND
    # -------------------------------------------------------------------------
    def _attitude_action(
        self,
        observation: torch.Tensor,
        pointing_direction: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Track the visual target or hold the identity reference attitude."""

        mission = self.mission_cfg
        raw_current = observation[:, OBS_QUATERNION]
        current = raw_current / torch.linalg.norm(
            raw_current, dim=1, keepdim=True
        ).clamp_min(1e-12)
        if pointing_direction is None:
            desired = torch.zeros_like(current)
            desired[:, 3] = 1.0
        else:
            desired = self._desired_camera_quaternion(
                observation, pointing_direction
            )
        angular_velocity = (
            observation[:, OBS_ANGULAR_VELOCITY]
            * mission.angular_velocity_limit_radps
        )

        # q_error = q_desired * inverse(q_current), expressed in world frame.
        desired_vector, desired_scalar = desired[:, :3], desired[:, 3:4]
        current_vector, current_scalar = current[:, :3], current[:, 3:4]
        error_vector = (
            current_scalar * desired_vector
            - desired_scalar * current_vector
            + torch.linalg.cross(current_vector, desired_vector, dim=1)
        )
        error_scalar = desired_scalar * current_scalar + torch.sum(
            desired_vector * current_vector, dim=1, keepdim=True
        )
        sign = torch.where(
            error_scalar >= 0.0,
            torch.ones_like(error_scalar),
            -torch.ones_like(error_scalar),
        )
        orientation_error = 2.0 * sign * error_vector
        # True shortest rotation angle (0..pi), while retaining the original
        # quaternion error vector for the unsaturated PD response.
        remaining_angle = 2.0 * torch.atan2(
            torch.linalg.norm(error_vector, dim=1, keepdim=True),
            torch.abs(error_scalar),
        )
        desired_angular_velocity = self._desired_angular_velocity(
            orientation_error, remaining_angle
        )
        angular_acceleration = self.cfg.angular_velocity_gain_per_s * (
            desired_angular_velocity - angular_velocity
        )
        normalized_torque = (
            mission.inertia_kgm2
            * angular_acceleration
            / mission.max_torque_nm
        )
        return normalized_torque.clamp(-1.0, 1.0)

    def _desired_angular_velocity(
        self, orientation_error: torch.Tensor, remaining_angle: torch.Tensor
    ) -> torch.Tensor:
        """Cap a turn-rate request, then taper it through the braking angle.

        Like approach translation, this bounds a target velocity, not PhysX
        state. Where neither cap binds, kd * (target - omega) is exactly the
        original kp * quaternion_error - kd * omega. Gains still set response;
        torque saturation and latency can produce actual-speed overshoot.
        """
        mission = self.mission_cfg
        desired = (self.cfg.attitude_gain_per_s2
                   / self.cfg.angular_velocity_gain_per_s) * orientation_error
        allowed_speed = mission.angular_velocity_limit_radps * (
            remaining_angle / mission.angular_braking_angle_rad
        ).clamp(0.0, 1.0).sqrt()
        desired_norm = torch.linalg.norm(desired, dim=1, keepdim=True)
        return desired * (allowed_speed / desired_norm.clamp_min(1e-12)).clamp(max=1.0)
