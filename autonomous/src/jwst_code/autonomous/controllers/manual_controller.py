"""Target-relative manual movement, camera-relative turning and bounded Scripted recovery wrenches."""
from __future__ import annotations

import math
import time
import uuid

import torch

from autonomous.controllers.scripted_controller import ScriptedFlightController
from autonomous.environment.definitions import (
    OBS_POSITION, OBS_LINEAR_VELOCITY, OBS_QUATERNION, MissionPhase,
)
from autonomous.environment.flight_math import rotate_vectors_xyzw


class ManualFlightController(ScriptedFlightController):
    """Own one interactive vehicle until explicit release; never overwrite physical state or mission phase."""

    def __init__(self, mission_cfg, policy_cfg=None):
        super().__init__(mission_cfg, policy_cfg)
        self.max_speed_mps = mission_cfg.velocity_limit_mps * self.policy_cfg.safety_speed_fraction
        self.max_turn_degps = math.degrees(mission_cfg.angular_velocity_limit_radps) * 0.8
        self.speed_mps = min(0.10, self.max_speed_mps)
        self.turn_degps = min(2.0, self.max_turn_degps)
        self.reset()

    def reset(self, mask=None):
        """Clear only manual episode memory; preserve selected rates across episodes."""
        super().reset(mask)
        self.active = self.assisted = False
        self.session = ""
        self.position_target = self.attitude_target = None
        self.tangent_reference = self.radius_target = None
        self.moving = self.turning = self.looking = False
        self.commanded_move = self.commanded_turn = [0., 0., 0.]
        self.input_state = "idle"

    @staticmethod
    def can_take_over(inputs):
        """Automatic maneuvers own their flight until completion; ordinary approach/hold/inspection can yield."""
        phase = int(inputs["flight_phase"][0].item())
        return phase in {int(MissionPhase.APPROACH), int(MissionPhase.HOLD), int(MissionPhase.INSPECT)}

    def handle(self, command, parameters, inputs):
        """Apply a validated request at the action boundary and return whether automatic memory must reset."""
        if command == "manual_speed":
            speed = float(parameters.get("speed_mps", self.speed_mps))
            turn = float(parameters.get("turn_degps", self.turn_degps))
            if not (math.isfinite(speed) and math.isfinite(turn)
                    and 0 < speed <= self.max_speed_mps and 0 < turn <= self.max_turn_degps):
                raise ValueError("Manual speed exceeds the flight limits")
            self.speed_mps, self.turn_degps = speed, turn
            return False
        if command == "automatic":
            self.assisted = True  # A user-requested recovery is intervention even without prior manual motion.
            self.release()
            return True
        if command == "manual":
            if not self.can_take_over(inputs):
                raise ValueError("Finish the current maneuver before manual takeover")
            if not self.active:
                self.active = self.assisted = True
                self._hold(inputs["observation"])
                _, _, up = self.camera_axes(inputs["observation"])
                self.tangent_reference = up.clone()
            return False
        if not self.active:
            raise ValueError("Take manual control first")
        if command == "brake":
            self._hold(inputs["observation"])
        elif command == "turn_stop":
            self.attitude_target = inputs["observation"][:, OBS_QUATERNION].clone()
            self.turning = self.looking = False
            self.session = uuid.uuid4().hex
        elif command == "look_at_target":
            self.session = uuid.uuid4().hex
            self.turning = False
            self.looking = True
        else:
            raise ValueError("Unknown manual command")
        return False

    def release(self):
        """Yield action ownership without clearing the episode's manual-assistance evidence."""
        self.active = False
        self.session = ""
        self.moving = self.turning = self.looking = False
        self.commanded_move = self.commanded_turn = [0., 0., 0.]
        self.input_state = "idle"

    def _hold(self, observation):
        """Capture real position and attitude as targets; finite force and torque brake the vehicle."""
        self.position_target = observation[:, OBS_POSITION].clone() * self.mission_cfg.max_range_m
        self.radius_target = torch.linalg.norm(self.position_target, dim=1, keepdim=True)
        self.attitude_target = observation[:, OBS_QUATERNION].clone()
        self.moving = self.turning = self.looking = False
        self.session = uuid.uuid4().hex
        self.commanded_move = self.commanded_turn = [0., 0., 0.]
        self.input_state = "idle"

    def status(self):
        """Expose actual mode, input rates and limits without importing UI or command transport."""
        return {"active": self.active, "manual_assisted": self.assisted, "session": self.session,
                "speed_mps": self.speed_mps, "turn_degps": self.turn_degps,
                "max_speed_mps": self.max_speed_mps, "max_turn_degps": self.max_turn_degps,
                "commanded_move": self.commanded_move, "commanded_turn": self.commanded_turn,
                "input_state": self.input_state}

    def manual_action(self, inputs, held_input, *, episode, now=None):
        """Follow renewable target-relative movement input; expiry brakes, camera turns never rotate movement axes."""
        obs = inputs["observation"]
        if obs.shape[0] != 1:
            raise ValueError("Manual control requires a single interactive vehicle")
        now = time.time() if now is None else now
        live = (held_input and held_input.get("session") == self.session
                and held_input.get("episode_id") == episode and held_input.get("expires_at", 0) > now)
        parameters = held_input["parameters"] if live else {}
        move = obs.new_tensor(parameters.get("move", [0, 0, 0])).reshape(1, 3)
        turn = obs.new_tensor(parameters.get("turn", [0, 0, 0])).reshape(1, 3)
        move = move / torch.linalg.norm(move, dim=1, keepdim=True).clamp_min(1)
        turn = turn / torch.linalg.norm(turn, dim=1, keepdim=True).clamp_min(1)
        mission = self.mission_cfg
        position = obs[:, OBS_POSITION] * mission.max_range_m
        velocity = obs[:, OBS_LINEAR_VELOCITY] * mission.velocity_limit_mps
        forward, right, up = self.camera_axes(obs)
        moving, turning = bool(move.any()), bool(turn.any())
        self.commanded_move, self.commanded_turn = move[0].tolist(), turn[0].tolist()
        expired = bool(held_input and held_input.get("session") == self.session
                       and held_input.get("episode_id") == episode and not live)
        self.input_state = "latched" if moving else "held" if turning else "expired" if expired else "idle"
        if moving:
            radius = torch.linalg.norm(position, dim=1, keepdim=True)
            radial = position / radius.clamp_min(1e-8)
            tangent_front, tangent_right = self.movement_axes(position)
            desired_velocity = (tangent_front * move[:, :1] + tangent_right * move[:, 1:2]
                                - radial * move[:, 2:3]) * self.speed_mps
            if bool(move[:, 2].any()):
                self.radius_target = radius.clone()
            else:
                radial_speed = self._maneuver_radial_speed(self.radius_target - radius, self.speed_mps)
                desired_velocity += radial * radial_speed
            desired_velocity *= (self.max_speed_mps /
                torch.linalg.norm(desired_velocity, dim=1, keepdim=True).clamp_min(1e-8)).clamp(max=1)
        else:
            if self.moving:
                self.position_target = position.clone()
            displacement = self.position_target - position
            distance = torch.linalg.norm(displacement, dim=1, keepdim=True)
            desired_velocity = displacement / distance.clamp_min(1e-8) * self._maneuver_radial_speed(distance, self.speed_mps)
        force = mission.mass_kg * self.policy_cfg.velocity_gain_per_s * (desired_velocity - velocity)
        if moving and not bool(move[:, 2].any()):
            # Supply centripetal acceleration as the tangent rotates around the target; radial feedback
            # corrects residual finite-force/latency error instead of silently spiralling outward.
            tangent_velocity = velocity - (velocity * radial).sum(dim=1, keepdim=True) * radial
            force -= mission.mass_kg * tangent_velocity.square().sum(dim=1, keepdim=True) / radius.clamp_min(1) * radial
        if turning:
            desired_rate = (right * turn[:, :1] + up * turn[:, 1:2] + forward * turn[:, 2:3]) * math.radians(self.turn_degps)
            torque = self.torque_for_angular_velocity(obs, desired_rate)
            self.looking = False
        else:
            if self.turning:
                self.attitude_target = obs[:, OBS_QUATERNION].clone()
            if self.looking:
                current = obs[:, OBS_QUATERNION]
                self.attitude_target = self._compute_target_body_quaternion(obs, current, inputs["pointing_direction"])
            torque = self.torque_for_attitude(obs, self.attitude_target)
        self.moving, self.turning = moving, turning
        return torch.cat(((force / mission.max_thrust_n).clamp(-1, 1), torque), dim=1)

    def movement_axes(self, position):
        """Project the takeover camera-up reference onto the current target tangent plane, independent of attitude."""
        radial = position / torch.linalg.norm(position, dim=1, keepdim=True).clamp_min(1e-8)
        reference = self.tangent_reference
        tangent = reference - (reference * radial).sum(dim=1, keepdim=True) * radial
        length = torch.linalg.norm(tangent, dim=1, keepdim=True)
        fallback = self._fallback_goal(radial)
        fallback -= (fallback * radial).sum(dim=1, keepdim=True) * radial
        tangent = torch.where(length > 1e-5, tangent, fallback)
        tangent /= torch.linalg.norm(tangent, dim=1, keepdim=True).clamp_min(1e-8)
        return tangent, torch.linalg.cross(tangent, radial, dim=1)

    def recovery_action(self, inputs):
        """Brake toward the retreat sphere, then return radially using the selected Scripted gains and limits."""
        obs, mission = inputs["observation"], self.mission_cfg
        position = obs[:, OBS_POSITION] * mission.max_range_m
        velocity = obs[:, OBS_LINEAR_VELOCITY] * mission.velocity_limit_mps
        radius = torch.linalg.norm(position, dim=1, keepdim=True)
        returning = bool((inputs["flight_phase"] == int(MissionPhase.RETURN)).all())
        target = mission.standoff_m if returning else mission.abort_orbit_radius_m
        speed = self.policy_cfg.approach_speed_mps if returning else self.policy_cfg.abort_speed_mps
        desired = position / radius.clamp_min(1e-8) * self._maneuver_radial_speed(target - radius,
                                                                                 min(speed, self.max_speed_mps))
        force = mission.mass_kg * self.policy_cfg.velocity_gain_per_s * (desired - velocity)
        torque = self._compute_torque_command(obs, inputs["pointing_direction"])
        return torch.cat(((force / mission.max_thrust_n).clamp(-1, 1), torque), dim=1)

    def camera_axes(self, observation):
        """Return forward/right/up in world axes for either supported fixed inspection-camera mount."""
        local = observation.new_zeros((1, 3))
        local[:, 0] = -1
        quaternion = observation[:, OBS_QUATERNION]
        quaternion = quaternion / torch.linalg.norm(quaternion, dim=1, keepdim=True).clamp_min(1e-12)
        forward = rotate_vectors_xyzw(quaternion, local)
        local = torch.zeros_like(local)
        local[:, 1 if self.mission_cfg.camera_up_axis_body == "y" else 2] = 1
        up = rotate_vectors_xyzw(quaternion, local)
        return forward, torch.linalg.cross(forward, up, dim=1), up
