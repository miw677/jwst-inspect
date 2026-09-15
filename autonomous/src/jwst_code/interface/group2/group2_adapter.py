"""Adapt Group 2 predictions and capture snapshots to the shared Group 3 state contract.

Predictions are validated and converted to core observations; capture snapshots are copied and serialized.
Neither path runs a policy, maintains navigation history or overwrites the true simulated body state.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
import math
from typing import Any, Protocol

import numpy as np

from autonomous.environment.definitions import FreeFlyerConfig, TargetRelativeState
from interface.group2.group2_reader import (
    Group2ContractError, Group2FrameBundle, Group2ModelInput, SUPPORTED_RENDERERS,
)


# ========================================================================================================
# EXCHANGE CONTRACTS: PREDICTION VERSION, SNAPSHOT FIELDS AND MODEL INTERFACE
# ========================================================================================================
PERCEPTION_STATE_SCHEMA_VERSION = "group2-perception-state-v1"

# One Inspector per exchanged snapshot; preserve this field order in the serialized capture record.
STATE_COMPONENT_SIZES = (
    ("position_m", 3), ("quaternion_xyzw", 4),
    ("linear_velocity_mps", 3), ("angular_velocity_radps", 3),
)


class PerceptionModel(Protocol):
    """An external model instance processes both RT and PT inputs through the same prediction interface."""

    def predict(self, model_input: Group2ModelInput) -> Mapping[str, Any]:
        """Return one complete versioned state prediction for the supplied image and frame metadata."""
        ...


# ========================================================================================================
# VALIDATED PREDICTION: INPUT CHECKS, CORE OBSERVATION AND COMPONENT ACCESS
# ========================================================================================================
@dataclass(frozen=True, slots=True)
class PerceptionStateEstimate:
    """One prediction's frame/renderer identity, shared core state and reported confidence.

    from_mapping validates the external record. Confidence is checked for range, not used as a policy gate.
    The frozen container prevents field reassignment; it does not make the state's NumPy arrays immutable.
    """

    frame_id: int
    renderer: str
    state: TargetRelativeState
    confidence: float

    # --- External prediction validation -----------------------------------------------------------------
    @classmethod
    def from_mapping(cls, value: Mapping[str, Any]) -> "PerceptionStateEstimate":
        """Validate schema, identity and complete target-frame kinematics; never fill missing state fields."""
        # Coordinate and unit declarations describe the supplied values; no frame conversion is inferred here.
        if value.get("schema_version") != PERCEPTION_STATE_SCHEMA_VERSION:
            raise Group2ContractError(f"expected schema_version={PERCEPTION_STATE_SCHEMA_VERSION!r}")
        if value.get("coordinate_frame") != "target":
            raise Group2ContractError("coordinate_frame must be 'target'")
        if value.get("units") != "m-rad-s":
            raise Group2ContractError("units must be 'm-rad-s'")
        if value.get("quaternion_order") != "xyzw":
            raise Group2ContractError("quaternion_order must be 'xyzw'")

        # Retain the existing integer conversion and renderer/confidence checks in their original order.
        if "frame_id" not in value:
            raise Group2ContractError("missing required prediction field: frame_id")
        try:
            frame_id = int(value["frame_id"])
        except (TypeError, ValueError) as exc:
            raise Group2ContractError("frame_id must be a non-negative integer") from exc
        if frame_id < 0:
            raise Group2ContractError("frame_id must be a non-negative integer")
        renderer = str(value.get("renderer", ""))
        if renderer not in SUPPORTED_RENDERERS:
            raise Group2ContractError(f"renderer must be one of {sorted(SUPPORTED_RENDERERS)}")
        confidence = float(value.get("confidence", math.nan))
        if not math.isfinite(confidence) or not 0.0 <= confidence <= 1.0:
            raise Group2ContractError("confidence must be between 0 and 1")

        return cls(
            frame_id=frame_id, renderer=renderer,
            state=_prediction_to_target_state(value), confidence=confidence,
        )

    # --- Observation assembly remains owned by the core --------------------------------------------------
    def to_policy_observation(
        self, *, coverage_fraction: float, abort_requested: bool, cfg: FreeFlyerConfig,
    ) -> np.ndarray:
        """Build a (1, 18) core observation using caller-supplied coverage and abort status."""
        if not 0.0 <= coverage_fraction <= 1.0:
            raise Group2ContractError("coverage_fraction must be between 0 and 1")
        return self.state.to_policy_observation(
            coverage_fraction=coverage_fraction, abort_requested=abort_requested, cfg=cfg,
        )

    # --- Read-only component views; no second copy of the decision state ----------------------------------
    @property
    def position_target_m(self) -> tuple[float, float, float]:
        """Return the single predicted position as a tuple, in metres relative to the task origin."""
        return tuple(float(value) for value in self.state.position_m[0])

    @property
    def quaternion_target_xyzw(self) -> tuple[float, float, float, float]:
        """Return the single predicted body orientation as an XYZW quaternion tuple."""
        return tuple(float(value) for value in self.state.quaternion_xyzw[0])

    @property
    def linear_velocity_target_mps(self) -> tuple[float, float, float]:
        """Return the predicted linear velocity tuple in the shared target-frame axes, in m/s."""
        return tuple(float(value) for value in self.state.linear_velocity_mps[0])

    @property
    def angular_velocity_target_radps(self) -> tuple[float, float, float]:
        """Return the predicted angular velocity tuple in the shared target-frame axes, in rad/s."""
        return tuple(float(value) for value in self.state.angular_velocity_radps[0])


# ========================================================================================================
# PREDICTION ENTRY POINTS: ONE OBSERVATION OR MATCHED RT/PT STATE ESTIMATES
# ========================================================================================================
def prediction_to_policy_observation(
    prediction: Mapping[str, Any], *, coverage_fraction: float,
    abort_requested: bool, cfg: FreeFlyerConfig,
) -> np.ndarray:
    """Validate one external prediction and delegate its observation construction to the core."""
    estimate = PerceptionStateEstimate.from_mapping(prediction)
    return estimate.to_policy_observation(
        coverage_fraction=coverage_fraction, abort_requested=abort_requested, cfg=cfg,
    )


def predict_frame_states(
    frame: Group2FrameBundle, perception_model: PerceptionModel,
) -> dict[str, PerceptionStateEstimate]:
    """Run the same model on RT then PT, require matching identities and return estimates in that order.

    Stop at the first invalid result. Policy execution and any model-history management belong to the caller.
    """
    estimates = {}
    for renderer in ("realtime", "pathtraced"):
        model_input = frame.model_input(renderer)
        prediction = perception_model.predict(model_input)
        estimate = PerceptionStateEstimate.from_mapping(prediction)
        if estimate.frame_id != frame.frame_id:
            raise Group2ContractError("model prediction frame_id mismatch")
        if estimate.renderer != renderer:
            raise Group2ContractError("model prediction renderer mismatch")
        estimates[renderer] = estimate
    return estimates


# ========================================================================================================
# CAPTURE SNAPSHOTS: VALIDATED ARRAY COPIES AND JSON-READY RECORDS
# ========================================================================================================
def copy_inspector_state(state: TargetRelativeState) -> TargetRelativeState:
    """Validate a single NumPy-compatible Inspector state and return independent float32 arrays.

    Require (1, 3) position/velocity and (1, 4) normalized XYZW orientation. This snapshot conversion does not
    change the caller's data or the core state type, which also supports batched Torch simulation states.
    """
    components = {}
    for name, size in STATE_COMPONENT_SIZES:
        component = np.array(getattr(state, name), dtype=np.float32, copy=True)
        if component.shape != (1, size) or not np.isfinite(component).all():
            raise ValueError(f"{name} must have shape (1, {size}) and be finite")
        components[name] = component
    if not np.allclose(np.linalg.norm(components["quaternion_xyzw"], axis=1), 1, atol=1e-4):
        raise ValueError("decision quaternion must be normalized (xyzw)")
    return TargetRelativeState(**components)


def serialize_inspector_state(state: TargetRelativeState) -> dict[str, list[float]]:
    """Validate/copy one state and return its four component lists in the existing capture-record order."""
    snapshot = copy_inspector_state(state)
    return {name: getattr(snapshot, name)[0].tolist() for name, _ in STATE_COMPONENT_SIZES}


# ========================================================================================================
# PRIVATE PREDICTION CONVERSION: COMPLETE CORE STATE AND REQUIRED FINITE VECTORS
# ========================================================================================================
def _prediction_to_target_state(value: Mapping[str, Any]) -> TargetRelativeState:
    """Convert declared target-frame kinematics to a one-Inspector float64 core state without inventing values."""
    quaternion = _read_prediction_vector(value, "quaternion_target_xyzw", 4)
    if not math.isclose(float(np.linalg.norm(quaternion)), 1.0, rel_tol=1e-4, abs_tol=1e-4):
        raise Group2ContractError("quaternion_target_xyzw must be normalized")

    # Keep vector validation/conversion order and explicit batch axes; predictions retain float64 precision.
    position_m = np.asarray((_read_prediction_vector(value, "position_target_m", 3),), dtype=np.float64)
    quaternion_xyzw = np.asarray((quaternion,), dtype=np.float64)
    linear_velocity_mps = np.asarray(
        (_read_prediction_vector(value, "linear_velocity_target_mps", 3),), dtype=np.float64,
    )
    angular_velocity_radps = np.asarray(
        (_read_prediction_vector(value, "angular_velocity_target_radps", 3),), dtype=np.float64,
    )
    return TargetRelativeState(
        position_m=position_m, quaternion_xyzw=quaternion_xyzw,
        linear_velocity_mps=linear_velocity_mps, angular_velocity_radps=angular_velocity_radps,
    )


def _read_prediction_vector(record: Mapping[str, Any], key: str, size: int) -> tuple[float, ...]:
    """Read one required finite prediction vector and return a tuple of the declared length."""
    if key not in record:
        raise Group2ContractError(f"missing required prediction field: {key}")
    value = np.asarray(record[key], dtype=np.float64)
    if value.shape != (size,) or not np.all(np.isfinite(value)):
        raise Group2ContractError(f"{key} must contain {size} finite numbers, got {record[key]!r}")
    return tuple(float(item) for item in value)

