"""Convert future Group 2 state estimates into Group 3 policy actions.

The same perception model processes the paired RT and PT images, and the same
policy processes both estimates plus a Group 3 ground-truth state. This module
stops at the three actions; matched PhysX environments produce next states.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
import math
from typing import Any, Protocol

import numpy as np

from autonomous.mission.definitions import FreeFlyerConfig, TargetRelativeState
from interface_group2.group2_reader import (
    Group2ContractError,
    Group2FrameBundle,
    Group2ModelInput,
    SUPPORTED_RENDERERS,
)


PERCEPTION_STATE_SCHEMA_VERSION = "group2-perception-state-v1"


def _state_vector(
    record: Mapping[str, Any], key: str, size: int
) -> tuple[float, ...]:
    if key not in record:
        raise Group2ContractError(f"missing required prediction field: {key}")
    value = np.asarray(record[key], dtype=np.float64)
    if value.shape != (size,) or not np.all(np.isfinite(value)):
        raise Group2ContractError(
            f"{key} must contain {size} finite numbers, got {record[key]!r}"
        )
    return tuple(float(item) for item in value)


class PerceptionModel(Protocol):
    """The same model instance must process both RT and PT inputs."""

    def predict(self, model_input: Group2ModelInput) -> Mapping[str, Any]: ...


class PolicyController(Protocol):
    """Shared single-step policy used by RT, PT, and ground-truth branches."""

    def act(self, observation: np.ndarray) -> np.ndarray: ...


def _target_relative_state(value: Mapping[str, Any]) -> TargetRelativeState:
    """Validate one Group 2 state mapping and return the shared core type."""

    quaternion = _state_vector(value, "quaternion_target_xyzw", 4)
    if not math.isclose(
        float(np.linalg.norm(quaternion)), 1.0, rel_tol=1e-4, abs_tol=1e-4
    ):
        raise Group2ContractError("quaternion_target_xyzw must be normalized")
    return TargetRelativeState(
        position_m=np.asarray(
            (_state_vector(value, "position_target_m", 3),), dtype=np.float64
        ),
        quaternion_xyzw=np.asarray((quaternion,), dtype=np.float64),
        linear_velocity_mps=np.asarray(
            (_state_vector(value, "linear_velocity_target_mps", 3),),
            dtype=np.float64,
        ),
        angular_velocity_radps=np.asarray(
            (_state_vector(value, "angular_velocity_target_radps", 3),),
            dtype=np.float64,
        ),
    )


@dataclass(frozen=True, slots=True)
class PerceptionStateEstimate:
    """Complete kinematics required from a future Group 2 state model."""

    frame_id: int
    renderer: str
    state: TargetRelativeState
    confidence: float

    @property
    def position_target_m(self) -> tuple[float, float, float]:
        return tuple(float(value) for value in self.state.position_m[0])

    @property
    def quaternion_target_xyzw(self) -> tuple[float, float, float, float]:
        return tuple(float(value) for value in self.state.quaternion_xyzw[0])

    @property
    def linear_velocity_target_mps(self) -> tuple[float, float, float]:
        return tuple(float(value) for value in self.state.linear_velocity_mps[0])

    @property
    def angular_velocity_target_radps(self) -> tuple[float, float, float]:
        return tuple(float(value) for value in self.state.angular_velocity_radps[0])

    @classmethod
    def from_mapping(cls, value: Mapping[str, Any]) -> "PerceptionStateEstimate":
        """Validate a model prediction without filling missing state fields."""

        if value.get("schema_version") != PERCEPTION_STATE_SCHEMA_VERSION:
            raise Group2ContractError(
                f"expected schema_version={PERCEPTION_STATE_SCHEMA_VERSION!r}"
            )
        if value.get("coordinate_frame") != "target":
            raise Group2ContractError("coordinate_frame must be 'target'")
        if value.get("units") != "m-rad-s":
            raise Group2ContractError("units must be 'm-rad-s'")
        if value.get("quaternion_order") != "xyzw":
            raise Group2ContractError("quaternion_order must be 'xyzw'")
        if "frame_id" not in value:
            raise Group2ContractError("missing required prediction field: frame_id")
        try:
            frame_id = int(value["frame_id"])
        except (TypeError, ValueError) as exc:
            raise Group2ContractError(
                "frame_id must be a non-negative integer"
            ) from exc
        if frame_id < 0:
            raise Group2ContractError("frame_id must be a non-negative integer")
        renderer = str(value.get("renderer", ""))
        if renderer not in SUPPORTED_RENDERERS:
            raise Group2ContractError(
                f"renderer must be one of {sorted(SUPPORTED_RENDERERS)}"
            )
        confidence = float(value.get("confidence", math.nan))
        if not math.isfinite(confidence) or not 0.0 <= confidence <= 1.0:
            raise Group2ContractError("confidence must be between 0 and 1")

        return cls(
            frame_id=frame_id,
            renderer=renderer,
            state=_target_relative_state(value),
            confidence=confidence,
        )

    def to_policy_observation(
        self,
        *,
        coverage_fraction: float,
        abort_requested: bool,
        cfg: FreeFlyerConfig,
    ) -> np.ndarray:
        """Convert this estimate to the shared 18-value observation."""

        if not 0.0 <= coverage_fraction <= 1.0:
            raise Group2ContractError("coverage_fraction must be between 0 and 1")
        return self.state.to_policy_observation(
            coverage_fraction=coverage_fraction,
            abort_requested=abort_requested,
            cfg=cfg,
        )


@dataclass(frozen=True, slots=True)
class CounterfactualPolicyActions:
    """Single-step RT/PT/ground-truth outputs before three PhysX steps."""

    frame_id: int
    realtime_estimate: PerceptionStateEstimate
    pathtraced_estimate: PerceptionStateEstimate
    realtime_action: np.ndarray
    pathtraced_action: np.ndarray
    ground_truth_action: np.ndarray


def _policy_action(
    controller: PolicyController, observation: np.ndarray
) -> np.ndarray:
    action = np.asarray(controller.act(observation), dtype=np.float64)
    if action.shape != (1, 6) or not np.all(np.isfinite(action)):
        raise Group2ContractError(
            f"policy action must have shape (1, 6) and be finite, got {action}"
        )
    return action


def compare_policy_actions(
    frame: Group2FrameBundle,
    *,
    perception_model: PerceptionModel,
    controller: PolicyController,
    ground_truth_state: TargetRelativeState,
    coverage_fraction: float,
    abort_requested: bool,
    cfg: FreeFlyerConfig,
) -> CounterfactualPolicyActions:
    """Run the same model/policy over RT, PT, and true state for one frame.

    This implements each chain through its action. The caller must apply the
    three actions to matched PhysX environments to obtain physical next states.
    """

    estimates: dict[str, PerceptionStateEstimate] = {}
    actions: dict[str, np.ndarray] = {}
    for renderer in ("realtime", "pathtraced"):
        prediction = perception_model.predict(frame.model_input(renderer))
        estimate = PerceptionStateEstimate.from_mapping(prediction)
        if estimate.frame_id != frame.frame_id:
            raise Group2ContractError("model prediction frame_id mismatch")
        if estimate.renderer != renderer:
            raise Group2ContractError("model prediction renderer mismatch")
        observation = estimate.to_policy_observation(
            coverage_fraction=coverage_fraction,
            abort_requested=abort_requested,
            cfg=cfg,
        )
        estimates[renderer] = estimate
        actions[renderer] = _policy_action(controller, observation)

    if not 0.0 <= coverage_fraction <= 1.0:
        raise Group2ContractError("coverage_fraction must be between 0 and 1")
    ground_truth_observation = ground_truth_state.to_policy_observation(
        coverage_fraction=coverage_fraction,
        abort_requested=abort_requested,
        cfg=cfg,
    )
    return CounterfactualPolicyActions(
        frame_id=frame.frame_id,
        realtime_estimate=estimates["realtime"],
        pathtraced_estimate=estimates["pathtraced"],
        realtime_action=actions["realtime"],
        pathtraced_action=actions["pathtraced"],
        ground_truth_action=_policy_action(controller, ground_truth_observation),
    )


def prediction_to_policy_observation(
    prediction: Mapping[str, Any],
    *,
    coverage_fraction: float,
    abort_requested: bool,
    cfg: FreeFlyerConfig,
) -> np.ndarray:
    """Validate one future Group 2 prediction and build the policy input."""

    estimate = PerceptionStateEstimate.from_mapping(prediction)
    return estimate.to_policy_observation(
        coverage_fraction=coverage_fraction,
        abort_requested=abort_requested,
        cfg=cfg,
    )
