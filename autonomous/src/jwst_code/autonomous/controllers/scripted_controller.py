"""Scripted translation and attitude control for the Group 3 inspection task.

Read in order: configuration/reset, action entry point, translation, attitude, camera-facing body orientation,
then shared input helpers. The controller consumes the 18-value observation and optional guidance, returning
six normalized world-frame force/torque commands in [-1, 1].

The environment owns mission phase and coverage; the NBV planner supplies navigation goals. This policy owns
velocity feedback, attitude feedback and the camera-up memory used to keep roll continuous. It performs no
physics stepping, scene loading or image capture.
"""

from __future__ import annotations

import math

import torch

from autonomous.environment.definitions import (
    ACTION_SIZE, OBSERVATION_SIZE, OBS_ABORT_REQUESTED, OBS_ANGULAR_VELOCITY, OBS_LINEAR_VELOCITY,
    OBS_POSITION, OBS_QUATERNION, FreeFlyerConfig, MissionPhase, ScriptedControllerConfig,
)
from autonomous.environment.flight_math import (
    circular_orbit_velocity, rotate_vectors_xyzw, rotation_matrix_to_quaternion_xyzw,
)


class ScriptedFlightController:
    """Compute batched control commands from task state, navigation goals and camera pointing guidance."""

    # ====================================================================================================
    # CONFIGURATION AND CONTROLLER MEMORY
    # ====================================================================================================
    def __init__(
        self, mission_cfg: FreeFlyerConfig | None = None, policy_cfg: ScriptedControllerConfig | None = None,
    ) -> None:
        """Keep task limits separate from policy gains and initialize camera-roll memory."""
        self.mission_cfg = mission_cfg or FreeFlyerConfig()
        self.policy_cfg = policy_cfg or ScriptedControllerConfig()
        if self.policy_cfg.angular_velocity_gain_per_s <= 0:
            raise ValueError("angular velocity damping gain must be positive")
        if self.mission_cfg.max_torque_nm <= 0 or self.mission_cfg.angular_velocity_limit_radps <= 0:
            raise ValueError("torque and angular speed limits must be positive")
        if self.policy_cfg.standoff_hold_band_m > self.mission_cfg.standoff_tolerance_m:
            raise ValueError("standoff_hold_band_m must not exceed mission standoff_tolerance_m: coasting past the "
                             "tolerance leaves the inspection phase and resets its hold counter")
        if self.policy_cfg.attitude_deadband_deg >= self.mission_cfg.camera_alignment_tolerance_deg:
            raise ValueError("attitude_deadband_deg must be below mission camera_alignment_tolerance_deg: the body "
                             "coasts up to the deadband, so a wider one lets the camera drift out of alignment")
        if not 0 < self.policy_cfg.standoff_hold_band_reentry_fraction <= 1:
            raise ValueError("standoff_hold_band_reentry_fraction must be in (0, 1]")

        # World-frame camera-up direction from the preceding target attitude, one (N, 3) batch.
        self._camera_up: torch.Tensor | None = None
        # Coasting-orbit hysteresis: which environments are coasting inside the hold band, one (N,) batch.
        self._coasting: torch.Tensor | None = None

    def reset(self, mask: torch.Tensor | None = None) -> None:
        """Clear camera-roll memory for all environments, or zero selected rows of the existing batch."""
        if mask is None:
            self._camera_up = None
            self._coasting = None
            return
        if self._camera_up is not None:
            selected = torch.as_tensor(mask, dtype=torch.bool, device=self._camera_up.device)
            self._camera_up[selected] = 0.0
        if self._coasting is not None:
            self._coasting[torch.as_tensor(mask, dtype=torch.bool, device=self._coasting.device)] = False

    # ====================================================================================================
    # ACTION ENTRY POINT
    # ====================================================================================================
    def act(
        self, observation: torch.Tensor, navigation_goal: torch.Tensor | None = None,
        pointing_direction: torch.Tensor | None = None, inspection_enabled: torch.Tensor | bool | None = None,
        flight_phase: torch.Tensor | None = None, orbit_normal: torch.Tensor | None = None,
        hover_position_m: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Return (N, 6) normalized world-frame force XYZ followed by torque XYZ.

        observation is the stable 18-D policy state, accepted as (18,) or (N, 18). navigation_goal is a direction
        from the task origin to the desired inspection position; pointing_direction independently selects the
        camera sightline. Both guidance vectors use world axes and accept (3,) or (N, 3).
        inspection_enabled comes from the environment's authoritative phase; None disables inspection motion.
        hover_position_m is a fixed target-relative position in metres, used only in the HOVER phase.
        """
        # Validate the policy input and turn a single observation into a batch.
        if not torch.is_tensor(observation):
            raise TypeError("observation must be a PyTorch tensor")
        obs = observation.unsqueeze(0) if observation.ndim == 1 else observation
        if obs.ndim != 2 or obs.shape[1] != OBSERVATION_SIZE:
            raise ValueError(f"observation must have shape ({OBSERVATION_SIZE},) or (N, {OBSERVATION_SIZE})")

        # Restore physical position/velocity and read the supplied mission flags.
        mission = self.mission_cfg
        position = obs[:, OBS_POSITION] * mission.max_range_m
        velocity = obs[:, OBS_LINEAR_VELOCITY] * mission.velocity_limit_mps
        abort = obs[:, OBS_ABORT_REQUESTED] >= 0.5
        range_m = torch.linalg.norm(position, dim=1)
        radial = position / range_m.unsqueeze(1).clamp_min(1e-8)
        standoff_error = range_m - mission.standoff_m
        inspect = self._inspection_mask(obs, inspection_enabled) & ~abort

        # Translation: target velocity -> velocity feedback -> normalized force.
        desired_velocity = self._compute_target_velocity(
            radial, range_m, standoff_error, abort, inspect, navigation_goal,
            flight_phase=flight_phase, orbit_normal=orbit_normal, hover_position_m=hover_position_m,
        )
        velocity_error = desired_velocity - velocity
        band = self.policy_cfg.standoff_hold_band_m
        if band > 0:
            # Coasting orbit: inside the hold band, leave range to coast on the chord and correct only the
            # tangential motion; the full radial correction returns near the band edge.
            # Never inside the early-escape buffer: the keep-out escape below is a radial request and would be
            # cancelled with the rest of the radial correction.
            # Hysteresis: coasting starts only within reentry_fraction x band of the standoff and stops at the band
            # edge, so the radial correction that ends a coast brings range well inside before the next coast
            # instead of cycling on and off at the edge every few steps.
            if self._coasting is None or self._coasting.shape != standoff_error.shape:
                self._coasting = torch.zeros_like(inspect)
            reentry = band * self.policy_cfg.standoff_hold_band_reentry_fraction
            edge = torch.where(self._coasting, torch.full_like(range_m, band), torch.full_like(range_m, reentry))
            # Braking-aware edge: the coast also ends once the radial speed away from the standoff is more than the
            # maneuvers' braking rule allows for the room left to the edge. Ending at the edge itself overshot the
            # standoff tolerance (the chord's outward speed at a 0.8 m edge needs ~0.2 m to stop), which dropped
            # the phase back to approach outside the corridor (variation matrix, 2026-10-15).
            away_mps = ((velocity * radial).sum(dim=1) * standoff_error.sign()).clamp_min(0)
            room_m = (edge - standoff_error.abs()).clamp_min(0)
            brakeable_mps = self._maneuver_radial_speed(room_m, float("inf")).abs()
            inside = (standoff_error.abs() < edge) & (away_mps <= brakeable_mps)
            coasting = inspect & inside & (range_m >= mission.keepout_m * 1.25)
            self._coasting = coasting.detach().clone()
            radial_error = (velocity_error * radial).sum(dim=1, keepdim=True) * radial
            velocity_error = torch.where(coasting[:, None], velocity_error - radial_error, velocity_error)
        deadband = self.policy_cfg.velocity_deadband_mps
        if deadband > 0:
            # Coast while the error is below what the valves can usefully correct (propellant saving). Only during
            # inspection: abort, return and hover must settle within settled_speed_tolerance_mps, which a deadband
            # above that tolerance would otherwise prevent for good.
            coast = inspect & (torch.linalg.norm(velocity_error, dim=1) < deadband)
            velocity_error = torch.where(coast[:, None], torch.zeros_like(velocity_error), velocity_error)
        acceleration = self.policy_cfg.velocity_gain_per_s * velocity_error
        normalized_force = mission.mass_kg * acceleration / mission.max_thrust_n
        if deadband > 0 or mission.thruster_model is not None:
            # Saturate as a vector so thrust keeps the requested direction; per-axis clipping turns every
            # saturated request into a diagonal (+-1, +-1, +-1) that the valves then share three ways. The
            # published valves saturate on almost every step (25 mN each on 162 kg), so with per-axis clipping the
            # thrust direction is a sign pattern: the inspector drifts radially out of the standoff band instead of
            # orbiting (measured 2026-10-15: 13.7 % coverage after 30,000 steps, approach/inspect cycling).
            normalized_force = normalized_force / normalized_force.abs().amax(dim=1, keepdim=True).clamp_min(1.0)

        # Assemble force and attitude-control torque, each with per-axis actuator limits.
        action = obs.new_zeros((obs.shape[0], ACTION_SIZE))
        action[:, :3] = normalized_force.clamp(-1.0, 1.0)
        action[:, 3:] = self._compute_torque_command(obs, pointing_direction)
        return action

    # ====================================================================================================
    # TRANSLATION: APPROACH, INSPECTION, MANUAL MANEUVERS AND ESCAPE
    # ====================================================================================================
    def _compute_target_velocity(
        self, radial: torch.Tensor, range_m: torch.Tensor, error: torch.Tensor,
        abort: torch.Tensor, inspect: torch.Tensor, navigation_goal: torch.Tensor | None = None,
        *, flight_phase: torch.Tensor | None = None, orbit_normal: torch.Tensor | None = None,
        hover_position_m: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Compute (N, 3) target velocity in m/s; later overrides take precedence.

        radial is the outward unit direction, error is range minus standoff in metres, and abort/inspect are
        boolean (N,) masks. Emergency escape overrides ordinary flight; the final norm limit applies to all modes.
        """
        mission = self.mission_cfg
        max_speed = self.policy_cfg.safety_speed_fraction * mission.velocity_limit_mps

        # Approach the standoff sphere with the existing minimum closing-speed request.
        minimum_speed = min(0.04, self.policy_cfg.approach_speed_mps)
        inbound_speed = (self.policy_cfg.radial_gain_per_s * error).clamp(minimum_speed, self.policy_cfg.approach_speed_mps)
        desired = -radial * inbound_speed.unsqueeze(1)

        # Reduce closing speed continuously across the final braking distance.
        braking_command = (
            -self.policy_cfg.approach_speed_mps * error / self.policy_cfg.braking_distance_m
        ).clamp(-self.policy_cfg.approach_speed_mps, self.policy_cfg.approach_speed_mps)
        braking = torch.abs(error) <= self.policy_cfg.braking_distance_m
        desired[braking] = radial[braking] * braking_command[braking].unsqueeze(1)

        # During inspection, combine radial recovery with motion tangent to the supplied goal.
        radial_command = -self.policy_cfg.radial_gain_per_s * error
        if mission.thruster_model is not None:
            # The valves give ~8e-5 m/s^2: a proportional range request overshoots the standoff band and the
            # inspector swings through it radially every few hundred seconds, spending the thrust on range instead
            # of the orbit. Request no more radial speed than it can brake within the error (the maneuvers' rule).
            radial_command = self._maneuver_radial_speed(-error, max_speed)
        tangent = self._inspection_tangent(radial, navigation_goal)
        desired[inspect] = (
            radial[inspect] * radial_command[inspect].unsqueeze(1)
            + tangent[inspect] * self.policy_cfg.orbit_speed_mps
        )

        # Brake into the outer holding radius instead of drifting out of the allowed workspace.
        abort_speed = self._maneuver_radial_speed(mission.abort_orbit_radius_m - range_m,
                                                  self.policy_cfg.abort_speed_mps)
        desired[abort] = radial[abort] * abort_speed[abort].unsqueeze(1)
        if flight_phase is not None:
            returning = flight_phase == int(MissionPhase.RETURN)
            return_speed = self._maneuver_radial_speed(-error, self.policy_cfg.approach_speed_mps)
            desired[returning] = radial[returning] * return_speed[returning].unsqueeze(1)
            orbiting = flight_phase == int(MissionPhase.OUTER_ORBIT)
            if orbiting.any():
                if orbit_normal is None:
                    raise ValueError("outer_orbit requires the environment's fixed orbit_normal")
                desired[orbiting] = circular_orbit_velocity(
                    (radial * range_m.unsqueeze(1))[orbiting], orbit_normal[orbiting],
                    mission.abort_orbit_radius_m, self.policy_cfg.orbit_speed_mps, self.policy_cfg.radial_gain_per_s,
                )
            hovering = flight_phase == int(MissionPhase.HOVER)
            if hovering.any():
                if hover_position_m is None:
                    raise ValueError("hover requires the environment's fixed hover_position_m")
                target = self._batched_vector(hover_position_m, radial, "hover_position_m")
                displacement = target[hovering] - (radial * range_m.unsqueeze(1))[hovering]
                distance = torch.linalg.norm(displacement, dim=1, keepdim=True)
                # Position recovery requests a bounded speed; the shared velocity feedback brakes real motion.
                recovery_speed = self._maneuver_radial_speed(distance, self.policy_cfg.approach_speed_mps)
                desired[hovering] = displacement / distance.clamp_min(1e-8) * recovery_speed

        # The nominal early-escape buffer overlaps the valid inspection band. Hover must recover its saved
        # point within that band; the actual keep-out boundary still overrides position holding.
        escape_radius = torch.full_like(range_m, mission.keepout_m * 1.25)
        if flight_phase is not None:
            escape_radius[flight_phase == int(MissionPhase.HOVER)] = mission.keepout_m
        emergency = range_m < escape_radius
        desired[emergency] = radial[emergency] * max(self.policy_cfg.abort_speed_mps, 0.25)

        if mission.thruster_model is not None:
            # Physical valves cannot support the old approach/cruise requests at small clearances.
            distance = error.abs()
            clearance = torch.minimum(range_m - mission.keepout_m, mission.max_range_m - range_m).clamp_min(0)
            distance = torch.where(inspect, clearance, distance)
            distance = torch.where(abort, (mission.abort_orbit_radius_m - range_m).abs(), distance)
            if flight_phase is not None:
                distance = torch.where(orbiting, clearance, distance)
                if hovering.any():
                    distance[hovering] = torch.linalg.norm(target[hovering] - radial[hovering] * range_m[hovering, None], dim=1)
            distance = torch.where(emergency, (mission.standoff_m - range_m).clamp_min(0), distance)
            safe_speed = self._maneuver_radial_speed(distance, max_speed).abs()
            norm = torch.linalg.norm(desired, dim=1).clamp_min(1e-8)
            desired *= (safe_speed / norm).clamp(max=1)[:, None]

        # Limit the combined vector while preserving its radial/tangential balance.
        desired_norm = torch.linalg.norm(desired, dim=1, keepdim=True)
        speed_scale = (max_speed / desired_norm.clamp_min(1e-8)).clamp(max=1.0)
        return desired * speed_scale

    def _maneuver_radial_speed(self, distance_to_target: torch.Tensor, speed_limit: float) -> torch.Tensor:
        """Brake outward/inward maneuvers before arrival using available acceleration and radial error.

        The conservative braking envelope leaves headroom for delayed actions and velocity feedback. Close to
        the target, proportional recovery smoothly brings radial speed to zero instead of reversing abruptly.
        """
        distance = distance_to_target.abs()
        acceleration = self.mission_cfg.max_thrust_n * self.mission_cfg.braking_reserve / self.mission_cfg.mass_kg
        delay = self.mission_cfg.braking_delay_s
        braking_speed = 0.7 * (torch.sqrt((acceleration * delay)**2 + 2.0 * acceleration * distance)
                               - acceleration * delay)
        recovery_speed = self.policy_cfg.radial_gain_per_s * distance
        return distance_to_target.sign() * torch.minimum(braking_speed, recovery_speed).clamp(max=speed_limit)

    def _inspection_tangent(
        self, radial: torch.Tensor, navigation_goal: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Project the supplied goal onto the sphere's tangent plane; use a fallback at parallel directions."""
        fallback_goal = self._fallback_goal(radial)
        goal = self._prepare_navigation_goal(radial, navigation_goal, fallback_goal)
        tangent = goal - torch.sum(goal * radial, dim=1, keepdim=True) * radial
        tangent_norm = torch.linalg.norm(tangent, dim=1, keepdim=True)

        fallback = fallback_goal - torch.sum(fallback_goal * radial, dim=1, keepdim=True) * radial
        fallback = fallback / torch.linalg.norm(fallback, dim=1, keepdim=True).clamp_min(1e-8)
        return torch.where(tangent_norm > 1e-8, tangent / tangent_norm.clamp_min(1e-8), fallback)

    def _prepare_navigation_goal(
        self, radial: torch.Tensor, navigation_goal: torch.Tensor | None, fallback_goal: torch.Tensor,
    ) -> torch.Tensor:
        """Normalize and batch the planner's goal, using the caller's fallback for missing or zero goals."""
        if navigation_goal is None:
            return fallback_goal
        goal = self._batched_vector(navigation_goal, radial, "navigation_goal")
        goal_norm = torch.linalg.norm(goal, dim=1, keepdim=True)
        return torch.where(goal_norm > 1e-8, goal / goal_norm.clamp_min(1e-8), fallback_goal)

    @staticmethod
    def _fallback_goal(radial: torch.Tensor) -> torch.Tensor:
        """Choose world Z or Y as a nonparallel fallback goal direction; this does not select an NBV."""
        z_axis = torch.zeros_like(radial)
        z_axis[:, 2] = 1.0
        y_axis = torch.zeros_like(radial)
        y_axis[:, 1] = 1.0
        return torch.where((torch.abs(radial[:, 2]) > 0.9).unsqueeze(1), y_axis, z_axis)

    # ====================================================================================================
    # ATTITUDE: ROTATION ERROR, TARGET ANGULAR VELOCITY AND TORQUE
    # ====================================================================================================
    def _compute_torque_command(
        self, observation: torch.Tensor, pointing_direction: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Return (N, 3) normalized world-frame torque; track the sightline or hold identity attitude."""
        # Normalize current body attitude once and share it with target-attitude construction.
        raw_current = observation[:, OBS_QUATERNION]
        current = raw_current / torch.linalg.norm(raw_current, dim=1, keepdim=True).clamp_min(1e-12)
        if pointing_direction is None:
            desired = torch.zeros_like(current)
            desired[:, 3] = 1.0
        else:
            desired = self._compute_target_body_quaternion(observation, current, pointing_direction)
        feedforward = None
        if pointing_direction is not None and self.policy_cfg.pointing_rate_feedforward > 0:
            # The sightline to the target turns at (r x v) / |r|^2; turning with it needs no torque in free space.
            mission = self.mission_cfg
            position = observation[:, OBS_POSITION] * mission.max_range_m
            velocity = observation[:, OBS_LINEAR_VELOCITY] * mission.velocity_limit_mps
            rate = torch.linalg.cross(position, velocity, dim=1) / (position * position).sum(dim=1, keepdim=True).clamp_min(1e-8)
            feedforward = self.policy_cfg.pointing_rate_feedforward * rate
        return self.torque_for_attitude(observation, desired, current_quaternion=current, feedforward=feedforward)

    def torque_for_attitude(
        self, observation: torch.Tensor, desired: torch.Tensor, *, current_quaternion: torch.Tensor | None = None,
        feedforward: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Track a body-to-world XYZW target using the same bounded attitude law as Scripted flight.

        feedforward is an optional (N, 3) world-frame turn rate in rad/s added to the PD request (coasting orbit).
        """
        current = current_quaternion
        if current is None:
            raw = observation[:, OBS_QUATERNION]
            current = raw / torch.linalg.norm(raw, dim=1, keepdim=True).clamp_min(1e-12)
        # q_error = q_desired * inverse(q_current), expressed in world frame.
        desired_vector, desired_scalar = desired[:, :3], desired[:, 3:4]
        current_vector, current_scalar = current[:, :3], current[:, 3:4]
        error_vector = (
            current_scalar * desired_vector - desired_scalar * current_vector
            + torch.linalg.cross(current_vector, desired_vector, dim=1)
        )
        error_scalar = desired_scalar * current_scalar + torch.sum(
            desired_vector * current_vector, dim=1, keepdim=True
        )
        sign = torch.where(error_scalar >= 0.0, torch.ones_like(error_scalar), -torch.ones_like(error_scalar))
        orientation_error = 2.0 * sign * error_vector

        # Use the true shortest angle (0..pi) for braking; keep the quaternion error for the PD response.
        remaining_angle = 2.0 * torch.atan2(
            torch.linalg.norm(error_vector, dim=1, keepdim=True), torch.abs(error_scalar),
        )
        desired_angular_velocity = self._compute_target_angular_velocity(orientation_error, remaining_angle)
        reference_rate = torch.zeros_like(desired_angular_velocity) if feedforward is None else feedforward
        desired_angular_velocity = desired_angular_velocity + reference_rate
        if feedforward is not None:
            # The PD request was capped before the feedforward was added; keep the sum within the mission's
            # angular-speed limit so the orbit-rate term cannot push a slew into a violation.
            rate_norm = torch.linalg.norm(desired_angular_velocity, dim=1, keepdim=True)
            desired_angular_velocity = desired_angular_velocity * (
                self.mission_cfg.angular_velocity_limit_radps / rate_norm.clamp_min(1e-12)).clamp(max=1.0)

        torque = self.torque_for_angular_velocity(observation, desired_angular_velocity, current_quaternion=current)
        deadband_rad = math.radians(self.policy_cfg.attitude_deadband_deg)
        if deadband_rad > 0:
            # Coast while the attitude error is inside the deadband and the body is barely turning (propellant
            # saving). The turn rate is compared with zero, not with the PD request, which is itself
            # proportional to the error and would keep the valves pulsing inside the deadband.
            angular_velocity = observation[:, OBS_ANGULAR_VELOCITY] * self.mission_cfg.angular_velocity_limit_radps
            turning = torch.linalg.norm(angular_velocity - reference_rate, dim=1)   # relative to the orbit's turn
            # With delayed observations the error read here is observation_delay_steps old: judge the deadband on
            # where the turn has carried it since, or the body coasts past the deadband and every correction comes
            # late and larger (+14 % propellant with a 2-step delay, 2026-10-15). No delay: unchanged.
            lead_s = self.mission_cfg.observation_delay_steps * self.mission_cfg.dt_s
            predicted = remaining_angle[:, 0] + turning * lead_s
            quiet = (predicted < deadband_rad) & (turning < self.policy_cfg.angular_rate_deadband_radps)
            torque = torch.where(quiet[:, None], torch.zeros_like(torque), torque)
        return torque

    def torque_for_angular_velocity(
        self, observation: torch.Tensor, desired_angular_velocity: torch.Tensor,
        *, current_quaternion: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Convert a world-frame turn rate to physical torque, including the published inertia tensor."""
        mission = self.mission_cfg
        current = current_quaternion
        if current is None:
            raw = observation[:, OBS_QUATERNION]
            current = raw / torch.linalg.norm(raw, dim=1, keepdim=True).clamp_min(1e-12)
        angular_velocity = observation[:, OBS_ANGULAR_VELOCITY] * mission.angular_velocity_limit_radps
        # Angular-velocity feedback -> angular acceleration -> normalized torque.
        angular_acceleration = self.policy_cfg.angular_velocity_gain_per_s * (
            desired_angular_velocity - angular_velocity
        )
        if mission.inertia_tensor_body_kgm2 is None:
            torque_world = mission.inertia_kgm2 * angular_acceleration
        else:
            # Limit requested acceleration to the available moment budget, then use Euler's rigid-body equation.
            # Commands remain physical world-frame torques; no policy or simulator state is overwritten.
            limit = mission.max_torque_nm / mission.inertia_kgm2
            angular_acceleration = angular_acceleration.clamp(-limit, limit)
            inverse = current.clone()
            inverse[:, :3] *= -1
            acceleration_body = rotate_vectors_xyzw(inverse, angular_acceleration)
            omega_body = rotate_vectors_xyzw(inverse, angular_velocity)
            inertia = observation.new_tensor(mission.inertia_tensor_body_kgm2)
            torque_body = acceleration_body @ inertia.T + torch.linalg.cross(
                omega_body, omega_body @ inertia.T, dim=1,
            )
            torque_world = rotate_vectors_xyzw(current, torque_body)
        normalized_torque = torque_world / mission.max_torque_nm
        if self.policy_cfg.attitude_deadband_deg > 0 or mission.thruster_model is not None:
            # Propellant-saving mode and the valve model saturate the torque as a vector, keeping the requested axis
            # (see act()).
            normalized_torque = normalized_torque / normalized_torque.abs().amax(dim=1, keepdim=True).clamp_min(1.0)
        return normalized_torque.clamp(-1.0, 1.0)

    def _compute_target_angular_velocity(
        self, orientation_error: torch.Tensor, remaining_angle: torch.Tensor,
    ) -> torch.Tensor:
        """Return a world-frame turn-rate request (N, 3), capped and tapered through the braking angle.

        remaining_angle is (N, 1) in radians. Where neither limit binds, kd * (target - omega) is exactly the
        original kp * quaternion_error - kd * omega. Gains still set response; torque saturation and latency can
        produce actual-speed overshoot. This limits the request, without overwriting physical angular velocity.
        """
        mission = self.mission_cfg
        desired = (
            self.policy_cfg.attitude_gain_per_s2 / self.policy_cfg.angular_velocity_gain_per_s
        ) * orientation_error
        allowed_speed = mission.angular_velocity_limit_radps * (
            remaining_angle / mission.angular_braking_angle_rad
        ).clamp(0.0, 1.0).sqrt()
        desired_norm = torch.linalg.norm(desired, dim=1, keepdim=True)
        return desired * (allowed_speed / desired_norm.clamp_min(1e-12)).clamp(max=1.0)

    # ====================================================================================================
    # CAMERA POINTING AND TARGET BODY ORIENTATION
    # ====================================================================================================
    def _compute_target_body_quaternion(
        self, observation: torch.Tensor, current_quaternion: torch.Tensor, pointing_direction: torch.Tensor,
    ) -> torch.Tensor:
        """Build target body-to-world XYZW quaternions (N, 4) while keeping camera roll continuous.

        current_quaternion is already normalized by the torque calculation. The camera mount maps its boresight
        to body -X; the configured up axis is +Y (Simple) or +Z (published Inspector).
        """
        forward = self._prepare_pointing_direction(observation, current_quaternion, pointing_direction)

        # Project the previous up vector into the new image plane to avoid fixed-world-up pole flips.
        previous_up = self._previous_camera_up(observation, current_quaternion)
        projected_up = previous_up - torch.sum(previous_up * forward, dim=1, keepdim=True) * forward
        projected_norm = torch.linalg.norm(projected_up, dim=1, keepdim=True)
        camera_up = torch.where(
            projected_norm > 1e-8, projected_up / projected_norm.clamp_min(1e-8), self._fallback_camera_up(forward),
        )
        self._camera_up = camera_up.detach().clone()

        # Construct orthonormal body axes from the requested boresight and transported camera up.
        body_x = -forward
        body_z = torch.linalg.cross(body_x, camera_up, dim=1)
        body_z = body_z / torch.linalg.norm(body_z, dim=1, keepdim=True).clamp_min(1e-8)
        body_y = torch.linalg.cross(body_z, body_x, dim=1)
        body_y = body_y / torch.linalg.norm(body_y, dim=1, keepdim=True).clamp_min(1e-8)
        rotation = torch.stack((body_x, body_y, body_z), dim=2)
        if self.mission_cfg.camera_up_axis_body == "z":
            # Columns above are camera-aligned axes. Map +Z-up optics back to the actual body basis.
            rotation = torch.stack((body_x, -body_z, body_y), dim=2)
        return rotation_matrix_to_quaternion_xyzw(rotation)

    def _prepare_pointing_direction(
        self, observation: torch.Tensor, current_quaternion: torch.Tensor, pointing_direction: torch.Tensor,
    ) -> torch.Tensor:
        """Normalize each target sightline; a zero vector falls back to the current camera boresight."""
        direction = self._batched_vector(pointing_direction, observation[:, :3], "pointing_direction")

        # USD cameras look down local -Z; the fixed mount maps that to body local -X.
        local_forward = observation.new_zeros((observation.shape[0], 3))
        local_forward[:, 0] = -1.0
        current_forward = rotate_vectors_xyzw(current_quaternion, local_forward)
        direction_norm = torch.linalg.norm(direction, dim=1, keepdim=True)
        return torch.where(direction_norm > 1e-8, direction / direction_norm.clamp_min(1e-8), current_forward)

    def _previous_camera_up(
        self, observation: torch.Tensor, current_quaternion: torch.Tensor,
    ) -> torch.Tensor:
        """Read transported up; initialize missing/reset rows from the current body attitude."""
        count = observation.shape[0]
        if (
            self._camera_up is None or tuple(self._camera_up.shape) != (count, 3)
            or self._camera_up.device != observation.device or self._camera_up.dtype != observation.dtype
        ):
            self._camera_up = observation.new_zeros((count, 3))

        local_up = observation.new_zeros((count, 3))
        local_up[:, 1 if self.mission_cfg.camera_up_axis_body == "y" else 2] = 1.0
        current_up = rotate_vectors_xyzw(current_quaternion, local_up)
        stored_norm = torch.linalg.norm(self._camera_up, dim=1, keepdim=True)
        return torch.where(stored_norm > 1e-8, self._camera_up / stored_norm.clamp_min(1e-8), current_up)

    @staticmethod
    def _fallback_camera_up(forward: torch.Tensor) -> torch.Tensor:
        """Project a nonparallel world axis into the image plane when transported up becomes singular."""
        world_z = torch.zeros_like(forward)
        world_z[:, 2] = 1.0
        world_y = torch.zeros_like(forward)
        world_y[:, 1] = 1.0
        reference = torch.where((torch.abs(forward[:, 2]) < 0.9).unsqueeze(1), world_z, world_y)
        projected = reference - torch.sum(reference * forward, dim=1, keepdim=True) * forward
        return projected / torch.linalg.norm(projected, dim=1, keepdim=True).clamp_min(1e-8)

    # ====================================================================================================
    # SHARED INPUT HELPERS
    # ====================================================================================================
    @staticmethod
    def _inspection_mask(
        observation: torch.Tensor, inspection_enabled: torch.Tensor | bool | None,
    ) -> torch.Tensor:
        """Normalize the environment-owned inspection flag to (N,); None means no inspection motion."""
        if inspection_enabled is None:
            return torch.zeros(observation.shape[0], dtype=torch.bool, device=observation.device)
        result = torch.as_tensor(inspection_enabled, dtype=torch.bool, device=observation.device)
        if result.ndim == 0:
            result = result.expand(observation.shape[0])
        if tuple(result.shape) != (observation.shape[0],):
            raise ValueError("inspection_enabled must be scalar or have shape (N,)")
        return result

    @staticmethod
    def _batched_vector(value: torch.Tensor, like: torch.Tensor, name: str) -> torch.Tensor:
        """Accept (3,) or (N, 3), matching the reference batch size, dtype and device."""
        vector = torch.as_tensor(value, dtype=like.dtype, device=like.device)
        if vector.ndim == 1:
            if tuple(vector.shape) != (3,):
                raise ValueError(f"{name} must have shape (3,) or (N, 3)")
            vector = vector.unsqueeze(0).expand(like.shape[0], -1)
        if tuple(vector.shape) != (like.shape[0], 3):
            raise ValueError(f"{name} must have shape (3,) or (N, 3)")
        return vector
