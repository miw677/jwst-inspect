"""Deterministic autopilot for the JWST scripted inspection mission.

The policy accepts NumPy observations from native Pilot and retains PyTorch
compatibility for a future learned-policy pipeline. The flight logic is written
once; the small helpers only bridge array-library syntax differences.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from environment.mission_common import (
    ACTION_SIZE,
    OBS_ABORT_REQUESTED,
    OBS_ANGULAR_VELOCITY,
    OBS_LINEAR_VELOCITY,
    OBS_POSITION,
    OBS_QUATERNION,
    FreeFlyerConfig,
)


def _is_numpy(value: Any) -> bool:
    return isinstance(value, np.ndarray)


def _norm(value: Any, *, axis: int, keepdims: bool = False) -> Any:
    if _is_numpy(value):
        return np.linalg.norm(value, axis=axis, keepdims=keepdims)
    return value.norm(dim=axis, keepdim=keepdims)


def _clip(value: Any, minimum: float | None, maximum: float | None) -> Any:
    if _is_numpy(value):
        return np.clip(value, minimum, maximum)
    return value.clamp(min=minimum, max=maximum)


def _where(condition: Any, when_true: Any, when_false: Any) -> Any:
    if _is_numpy(condition):
        return np.where(condition, when_true, when_false)
    import torch

    return torch.where(condition, when_true, when_false)


def _stack(values: tuple[Any, ...], *, axis: int) -> Any:
    if _is_numpy(values[0]):
        return np.stack(values, axis=axis)
    import torch

    return torch.stack(values, dim=axis)


def _zeros(shape: tuple[int, ...], like: Any) -> Any:
    if _is_numpy(like):
        return np.zeros(shape, dtype=like.dtype)
    return like.new_zeros(shape)


@dataclass(slots=True)
class ScriptedPolicyConfig:
    """Controller gains and conservative speed commands."""

    approach_speed_mps: float = 0.60
    orbit_speed_mps: float = 0.50
    abort_speed_mps: float = 0.80
    braking_distance_m: float = 5.0
    radial_gain_per_s: float = 0.35
    velocity_gain_per_s: float = 0.80
    safety_speed_fraction: float = 0.90
    orbit_start_tolerance_m: float = 0.75
    attitude_gain_per_s2: float = 0.80
    angular_velocity_gain_per_s: float = 1.20


class ScriptedPolicy:
    """Fly approach, hold, inspection-orbit, and abort phases."""

    def __init__(
        self,
        mission_cfg: FreeFlyerConfig | None = None,
        policy_cfg: ScriptedPolicyConfig | None = None,
    ) -> None:
        self.mission_cfg = mission_cfg or FreeFlyerConfig()
        self.cfg = policy_cfg or ScriptedPolicyConfig(
            orbit_start_tolerance_m=self.mission_cfg.standoff_tolerance_m
        )
        self._hold_steps_numpy: np.ndarray | None = None
        self._hold_steps_torch: Any = None

    def reset(self, mask: Any = None) -> None:
        """Clear controller state for all or selected environments."""

        if mask is None:
            self._hold_steps_numpy = None
            self._hold_steps_torch = None
            return
        if self._hold_steps_numpy is not None:
            self._hold_steps_numpy[np.asarray(mask, dtype=bool)] = 0
        if self._hold_steps_torch is not None:
            self._hold_steps_torch[mask] = 0

    def act(self, observation: Any) -> Any:
        """Return normalized ``[force_xyz, torque_xyz]`` actions."""

        if isinstance(observation, dict):
            observation = observation["policy"]
        if _is_numpy(observation):
            obs = np.asarray(observation)
        elif observation.__class__.__module__.startswith("torch"):
            obs = observation
        else:
            raise TypeError(
                "observation must be a NumPy array, PyTorch tensor, or policy dict"
            )
        if obs.ndim == 1:
            obs = obs[None, :]

        mission = self.mission_cfg
        position = obs[:, OBS_POSITION] * mission.max_range_m
        velocity = obs[:, OBS_LINEAR_VELOCITY] * mission.velocity_limit_mps
        abort = obs[:, OBS_ABORT_REQUESTED] >= 0.5
        range_m = _norm(position, axis=1)
        radial = position / _clip(range_m[:, None], 1e-8, None)
        standoff_error = range_m - mission.standoff_m

        hold_steps = self._get_hold_steps(obs)
        inside_hold = (
            abs(standoff_error) <= self.cfg.orbit_start_tolerance_m
        ) & (_norm(velocity, axis=1) <= mission.velocity_limit_mps)
        hold_steps = _where(inside_hold, hold_steps + 1, hold_steps * 0)
        self._set_hold_steps(obs, hold_steps)
        inspect = (hold_steps >= mission.hold_min_steps) & ~abort

        desired_velocity = self._desired_velocity(
            radial, range_m, standoff_error, abort, inspect
        )
        acceleration = self.cfg.velocity_gain_per_s * (
            desired_velocity - velocity
        )
        normalized_force = (
            mission.mass_kg * acceleration / mission.max_thrust_n
        )

        action = _zeros((obs.shape[0], ACTION_SIZE), obs)
        action[:, :3] = _clip(normalized_force, -1.0, 1.0)
        action[:, 3:] = self._attitude_action(obs)
        if _is_numpy(action):
            return action.astype(np.float32, copy=False)
        return action

    def _get_hold_steps(self, obs: Any) -> Any:
        count = obs.shape[0]
        if _is_numpy(obs):
            if self._hold_steps_numpy is None or len(self._hold_steps_numpy) != count:
                self._hold_steps_numpy = np.zeros(count, dtype=np.int64)
            return self._hold_steps_numpy

        if (
            self._hold_steps_torch is None
            or len(self._hold_steps_torch) != count
            or self._hold_steps_torch.device != obs.device
        ):
            self._hold_steps_torch = obs.new_zeros((count,)).long()
        return self._hold_steps_torch

    def _set_hold_steps(self, obs: Any, hold_steps: Any) -> None:
        if _is_numpy(obs):
            self._hold_steps_numpy = hold_steps
        else:
            self._hold_steps_torch = hold_steps

    def _desired_velocity(
        self,
        radial: Any,
        range_m: Any,
        error: Any,
        abort: Any,
        inspect: Any,
    ) -> Any:
        mission = self.mission_cfg
        max_speed = self.cfg.safety_speed_fraction * mission.velocity_limit_mps

        inbound_speed = _clip(
            self.cfg.radial_gain_per_s * error,
            0.04,
            self.cfg.approach_speed_mps,
        )
        desired = -radial * inbound_speed[:, None]

        # Linearly reduce closing speed across the final five metres instead
        # of waiting until the standoff tolerance band to brake.
        braking_command = _clip(
            -self.cfg.approach_speed_mps
            * error
            / self.cfg.braking_distance_m,
            -self.cfg.approach_speed_mps,
            self.cfg.approach_speed_mps,
        )
        braking = abs(error) <= self.cfg.braking_distance_m
        desired[braking] = (
            radial[braking] * braking_command[braking, None]
        )

        radial_command = _clip(
            -self.cfg.radial_gain_per_s * error, -0.20, 0.20
        )

        tangent = _stack(
            (-radial[:, 1], radial[:, 0], radial[:, 0] * 0.0), axis=1
        )
        tangent_norm = _norm(tangent, axis=1, keepdims=True)
        fallback = tangent * 0.0
        fallback[:, 1] = 1.0
        tangent = _where(
            tangent_norm > 1e-8,
            tangent / _clip(tangent_norm, 1e-8, None),
            fallback,
        )
        desired[inspect] = (
            radial[inspect] * radial_command[inspect, None]
            + tangent[inspect] * self.cfg.orbit_speed_mps
        )

        abort_speed = _where(
            range_m < mission.abort_clearance_m,
            range_m * 0.0 + self.cfg.abort_speed_mps,
            range_m * 0.0 + 0.05,
        )
        desired[abort] = radial[abort] * abort_speed[abort, None]

        emergency = range_m < mission.keepout_m * 1.25
        desired[emergency] = radial[emergency] * max(
            self.cfg.abort_speed_mps, 0.25
        )

        desired_norm = _norm(desired, axis=1, keepdims=True)
        speed_scale = _clip(
            max_speed / _clip(desired_norm, 1e-8, None), None, 1.0
        )
        return desired * speed_scale

    def _attitude_action(self, observation: Any) -> Any:
        """Hold the episode's initial Pilot camera orientation."""

        mission = self.mission_cfg
        quaternion = observation[:, OBS_QUATERNION]
        angular_velocity = (
            observation[:, OBS_ANGULAR_VELOCITY]
            * mission.angular_velocity_limit_radps
        )
        scalar = quaternion[:, 3:4]
        sign = _where(scalar >= 0.0, scalar * 0.0 + 1.0, scalar * 0.0 - 1.0)
        orientation_error = -2.0 * sign * quaternion[:, :3]
        angular_acceleration = (
            self.cfg.attitude_gain_per_s2 * orientation_error
            - self.cfg.angular_velocity_gain_per_s * angular_velocity
        )
        normalized_torque = (
            mission.inertia_kgm2
            * angular_acceleration
            / mission.max_torque_nm
        )
        return _clip(normalized_torque, -1.0, 1.0)


ScriptedInspector = ScriptedPolicy
