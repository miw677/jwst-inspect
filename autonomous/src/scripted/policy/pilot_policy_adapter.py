"""Bridge native Pilot state, the shared policy, and mission telemetry.

This module deliberately has no Isaac Sim dependency.  The native Pilot
runtime owns USD and PhysX; this adapter owns only controller-facing state:
the 18-value observation, action latency, mission progress, reward, terminal
rules, and backend-independent telemetry.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from environment.mission_common import (
    ACTION_SIZE,
    FreeFlyerConfig,
    MissionPhase,
    build_observation,
    compute_reward,
    evaluate_mission,
    fibonacci_sphere,
    make_telemetry,
    termination_codes,
    update_mission_progress,
)


@dataclass(frozen=True, slots=True)
class PilotKinematicState:
    """One or more target-relative native Pilot rigid-body states."""

    position_m: np.ndarray
    quaternion_xyzw: np.ndarray
    linear_velocity_mps: np.ndarray
    angular_velocity_radps: np.ndarray

    def batched(self) -> "PilotKinematicState":
        """Return the state with a leading environment dimension."""

        def rows(value: Any, width: int) -> np.ndarray:
            array = np.asarray(value, dtype=np.float64)
            return array.reshape(-1, width)

        return PilotKinematicState(
            position_m=rows(self.position_m, 3),
            quaternion_xyzw=rows(self.quaternion_xyzw, 4),
            linear_velocity_mps=rows(self.linear_velocity_mps, 3),
            angular_velocity_radps=rows(self.angular_velocity_radps, 3),
        )


@dataclass(frozen=True, slots=True)
class PilotAdapterStep:
    """Controller and benchmark result for one native Pilot control step."""

    observation: np.ndarray
    reward: np.ndarray
    terminated: np.ndarray
    truncated: np.ndarray
    telemetry: dict[str, Any]


class PilotPolicyAdapter:
    """Maintain mission state around a native Pilot physics runtime."""

    def __init__(
        self,
        cfg: FreeFlyerConfig,
        *,
        num_envs: int = 1,
    ) -> None:
        self.cfg = cfg
        self.num_envs = int(num_envs)
        if self.num_envs < 1:
            raise ValueError("num_envs must be positive")
        n = self.num_envs
        self.surface_normals = np.asarray(
            fibonacci_sphere(cfg.coverage_patches), dtype=np.float64
        )
        self.covered = np.zeros((n, cfg.coverage_patches), dtype=bool)
        self.step_count = np.zeros(n, dtype=np.int64)
        self.hold_steps = np.zeros(n, dtype=np.int64)
        self.phase = np.full(n, int(MissionPhase.APPROACH), dtype=np.int8)
        self.abort_requested = np.zeros(n, dtype=bool)
        self.abort_trigger_step = np.full(
            n, cfg.abort_trigger_step, dtype=np.int64
        )
        self.episode_id = np.zeros(n, dtype=np.int64)
        self.episode_seed = np.zeros(n, dtype=np.int64)
        self._episode_counter = 0
        self._action_buffer = np.zeros(
            (cfg.latency_steps + 1, n, ACTION_SIZE), dtype=np.float64
        )
        self.commanded_action = np.zeros((n, ACTION_SIZE), dtype=np.float64)
        self.applied_action = np.zeros((n, ACTION_SIZE), dtype=np.float64)
        self._attitude_reference_xyzw = np.zeros((n, 4), dtype=np.float64)
        self._attitude_reference_xyzw[:, 3] = 1.0

    def reset(
        self,
        state: PilotKinematicState,
        *,
        seed: int,
        abort_trigger_step: int = -1,
    ) -> np.ndarray:
        """Reset controller/mission memory around an already-reset rigid body."""

        state = state.batched()
        self._validate_state(state)
        self.covered[:] = False
        self.step_count[:] = 0
        self.hold_steps[:] = 0
        self.phase[:] = int(MissionPhase.APPROACH)
        self.abort_requested[:] = False
        self.abort_trigger_step[:] = int(abort_trigger_step)
        self._action_buffer[:] = 0.0
        self.commanded_action[:] = 0.0
        self.applied_action[:] = 0.0
        quaternion_norm = np.linalg.norm(
            state.quaternion_xyzw, axis=1, keepdims=True
        )
        self._attitude_reference_xyzw = state.quaternion_xyzw / np.maximum(
            quaternion_norm, 1e-12
        )
        self._episode_counter += 1
        self.episode_id[:] = self._episode_counter
        self.episode_seed[:] = int(seed)
        return self.observation(state)

    def queue_action(self, action: Any) -> np.ndarray:
        """Clip a policy command and return the latency-delayed action to apply."""

        commanded = np.asarray(action, dtype=np.float64).reshape(
            self.num_envs, ACTION_SIZE
        )
        self.commanded_action = np.clip(commanded, -1.0, 1.0)
        self._action_buffer[:-1] = self._action_buffer[1:]
        self._action_buffer[-1] = self.commanded_action
        self.applied_action = self._action_buffer[0].copy()
        return self.applied_action.copy()

    def observation(self, state: PilotKinematicState) -> np.ndarray:
        """Build the shared normalized policy observation from native state."""

        state = state.batched()
        self._validate_state(state)
        reference_vector = self._attitude_reference_xyzw[:, :3]
        reference_scalar = self._attitude_reference_xyzw[:, 3:4]
        current_vector = state.quaternion_xyzw[:, :3]
        current_scalar = state.quaternion_xyzw[:, 3:4]
        relative_vector = (
            reference_scalar * current_vector
            - current_scalar * reference_vector
            - np.cross(reference_vector, current_vector)
        )
        relative_scalar = (
            reference_scalar * current_scalar
            + np.sum(reference_vector * current_vector, axis=1, keepdims=True)
        )
        relative_quaternion = np.concatenate(
            (relative_vector, relative_scalar), axis=1
        )
        return build_observation(
            position_m=state.position_m,
            quaternion_xyzw=relative_quaternion,
            linear_velocity_mps=state.linear_velocity_mps,
            angular_velocity_radps=state.angular_velocity_radps,
            coverage_fraction=self.covered.mean(axis=1),
            abort_requested=self.abort_requested,
            cfg=self.cfg,
        )

    def advance(self, state: PilotKinematicState) -> PilotAdapterStep:
        """Advance shared mission bookkeeping after native PhysX has stepped."""

        state = state.batched()
        self._validate_state(state)
        cfg = self.cfg
        self.step_count += 1
        range_m = np.linalg.norm(state.position_m, axis=1)
        speed_mps = np.linalg.norm(state.linear_velocity_mps, axis=1)
        radial = state.position_m / np.maximum(range_m[:, None], 1e-9)

        progress = update_mission_progress(
            phase=self.phase,
            abort_requested=self.abort_requested,
            abort_trigger_step=self.abort_trigger_step,
            step_count=self.step_count,
            hold_steps=self.hold_steps,
            covered=self.covered,
            radial_direction=radial,
            surface_normals=self.surface_normals,
            range_m=range_m,
            speed_mps=speed_mps,
            cfg=cfg,
        )
        self.phase = progress.phase
        self.abort_requested = progress.abort_requested
        self.hold_steps = progress.hold_steps
        self.covered = progress.covered

        axis = np.asarray(cfg.approach_axis_xyz, dtype=np.float64)
        axis /= np.linalg.norm(axis)
        corridor_angle = np.degrees(
            np.arccos(np.clip(radial @ axis, -1.0, 1.0))
        )
        radial_velocity = np.sum(state.linear_velocity_mps * radial, axis=1)
        evaluation = evaluate_mission(
            phase=self.phase,
            abort_requested=self.abort_requested,
            range_m=range_m,
            speed_mps=speed_mps,
            corridor_angle_deg=corridor_angle,
            radial_velocity_mps=radial_velocity,
            coverage_fraction=progress.coverage_fraction,
            hold_steps=self.hold_steps,
            cfg=cfg,
        )
        self.phase = evaluation.phase
        truncated = self.step_count >= cfg.episode_length_steps
        fuel_proxy = (
            np.abs(self.applied_action[:, :3] * cfg.max_thrust_n).sum(axis=1)
            * cfg.dt_s
        )
        standoff_error = np.abs(range_m - cfg.standoff_m)
        reward = np.asarray(
            compute_reward(
                gained_patches=progress.gained_patches,
                standoff_error_m=standoff_error,
                fuel_proxy_ns=fuel_proxy,
                evaluation=evaluation,
            ),
            dtype=np.float32,
        )
        codes = termination_codes(self.step_count, evaluation, truncated)
        telemetry = make_telemetry(
            episode_id=self.episode_id.copy(),
            seed=self.episode_seed.copy(),
            step=self.step_count.copy(),
            dt_s=np.full(self.num_envs, cfg.dt_s, dtype=np.float64),
            phase_id=evaluation.phase.copy(),
            position_m=state.position_m.copy(),
            quaternion_xyzw=state.quaternion_xyzw.copy(),
            linear_velocity_mps=state.linear_velocity_mps.copy(),
            angular_velocity_radps=state.angular_velocity_radps.copy(),
            commanded_action=self.commanded_action.copy(),
            applied_action=self.applied_action.copy(),
            range_m=range_m,
            standoff_error_m=standoff_error,
            speed_mps=speed_mps,
            corridor_angle_deg=corridor_angle,
            corridor_violation=evaluation.corridor_violation.copy(),
            keepout_violation=evaluation.keepout_violation.copy(),
            velocity_violation=evaluation.velocity_violation.copy(),
            abort_requested=self.abort_requested.copy(),
            abort_trigger_event=progress.trigger_event.copy(),
            abort_success=evaluation.abort_success.copy(),
            coverage_fraction=progress.coverage_fraction.copy(),
            new_coverage=(
                np.asarray(progress.gained_patches, dtype=np.float64)
                / cfg.coverage_patches
            ),
            fuel_proxy_ns=fuel_proxy,
            reward=reward.copy(),
            task_success=evaluation.task_success.copy(),
            outside_range=evaluation.outside_range.copy(),
            time_out=truncated.copy(),
            termination_code=codes.copy(),
        )
        return PilotAdapterStep(
            observation=self.observation(state),
            reward=reward,
            terminated=evaluation.terminated.copy(),
            truncated=truncated.copy(),
            telemetry=telemetry,
        )

    def _validate_state(self, state: PilotKinematicState) -> None:
        expected = self.num_envs
        shapes = {
            "position_m": (expected, 3),
            "quaternion_xyzw": (expected, 4),
            "linear_velocity_mps": (expected, 3),
            "angular_velocity_radps": (expected, 3),
        }
        for name, shape in shapes.items():
            if getattr(state, name).shape != shape:
                raise ValueError(f"{name} must have shape {shape}")
