"""Run a trained BC MLP through the same observation/guidance/action interface as Scripted.

All phases, including manual Hover/Abort/Return, use the learned policy. No Scripted fallback is concealed.
Task state, command eligibility, actuator saturation/delay and PhysX stepping remain in their existing owners.
A v3 checkpoint also follows viewpoint guidance (region mode, target attitude); a v2 checkpoint (2026-10-19)
flies Total rows only, reading the first 53 columns of the same frame.
"""
from __future__ import annotations

import torch

from autonomous.behavior_cloning.bc_model import (
    FEATURE_SCHEMA, FeatureEncoder, contract_hash, frame_layout, mission_contract, model_from_checkpoint,
    read_checkpoint,
)
from autonomous.evaluation.training_provenance import bc_training_environment


class BCFlightController:
    """Load one compatible policy and map each step's inputs to commands with no memory between steps."""

    def __init__(self, mission_cfg, checkpoint: str, *, device="cpu", checkpoint_payload=None,
                 capture_inference=False, validate_on_device=False):
        """Check dynamics/units before any inference and prepare the same encoder used for demonstrations."""
        payload = read_checkpoint(checkpoint) if checkpoint_payload is None else checkpoint_payload
        if payload["mission_contract"] != mission_contract(mission_cfg):
            raise ValueError("BC checkpoint physics/observation contract differs from this flight configuration")
        self.model = model_from_checkpoint(payload, device=device)
        # An older frame equals the leading v3 columns only on Total rows, so its encoder refuses guided rows.
        self.encoder = FeatureEncoder(mission_cfg, validate_on_device=validate_on_device,
                                      region_inputs=payload["feature_schema"] == FEATURE_SCHEMA)
        self.feature_groups = frame_layout(payload["feature_schema"])[0]
        self.device = torch.device(device)
        self.capture_inference = bool(capture_inference)
        self.last_inference = None
        self.metadata = {"policy_type": "bc_mlp", "checkpoint": str(checkpoint),
                         "bc_feature_schema": payload["feature_schema"], "bc_frame_size": self.model.frame_size,
                         "bc_contract_hash": contract_hash(payload["mission_contract"]),
                         "bc_maneuver_policy": "learned_no_scripted_fallback",
                         "bc_training_source": payload.get("training_source", "unknown"),
                         "training_env": payload.get("training_env") or bc_training_environment(payload)}

    def reset(self, mask=None) -> None:
        """The policy keeps no state between steps; only the optional inference snapshot is cleared."""
        self.last_inference = None

    @torch.inference_mode()
    def act(self, observation, navigation_goal=None, pointing_direction=None, inspection_enabled=None,
            flight_phase=None, orbit_normal=None, hover_position_m=None, region_mode=None,
            target_attitude_valid=None, target_attitude=None):
        """Predict six normalized world-axis commands from the current state and public mission guidance."""
        inputs = {"observation": observation, "navigation_goal": navigation_goal,
                  "pointing_direction": pointing_direction, "flight_phase": flight_phase,
                  "orbit_normal": orbit_normal, "hover_position_m": hover_position_m, "region_mode": region_mode,
                  "target_attitude_valid": target_attitude_valid, "target_attitude": target_attitude}
        features = self.encoder.encode(inputs)
        model_input = features.to(self.device, dtype=torch.float32)
        action = self.model(model_input).to(observation)
        self.last_inference = None
        if self.capture_inference:
            frame_size = self.model.frame_size
            self.last_inference = {
                "feature_schema": self.metadata["bc_feature_schema"], "frame_size": frame_size,
                "encoded_features": model_input[:, :frame_size].detach().cpu().clone(),
                "feature_groups": [f"{name}[{size}]" for name, size in self.feature_groups],
                "normalization": "raw encoded float32 input; forward uses checkpoint feature_mean/feature_std",
            }
        return action
