"""Run a trained BC MLP through the same observation/guidance/action interface as Scripted.

All phases, including manual Hover/Abort/Return, use the learned policy. No Scripted fallback is concealed.
Task state, command eligibility, actuator saturation/delay and PhysX stepping remain in their existing owners.
"""
from __future__ import annotations

import torch

from autonomous.behavior_cloning.bc_model import (
    HistoryEncoder, contract_hash, mission_contract, model_from_checkpoint, read_checkpoint,
)


class BCFlightController:
    """Load one compatible policy and retain only its causal feature history."""

    def __init__(self, mission_cfg, checkpoint: str, *, device="cpu", checkpoint_payload=None):
        """Check dynamics/units before any inference and prepare the same encoder used for demonstrations."""
        payload = read_checkpoint(checkpoint) if checkpoint_payload is None else checkpoint_payload
        if payload["mission_contract"] != mission_contract(mission_cfg):
            raise ValueError("BC checkpoint physics/observation contract differs from this flight configuration")
        self.model = model_from_checkpoint(payload, device=device)
        self.encoder = HistoryEncoder(mission_cfg, payload["history_steps"])
        self.device = torch.device(device)
        self.metadata = {"policy_type": "bc_mlp", "checkpoint": str(checkpoint),
                         "bc_feature_schema": payload["feature_schema"], "bc_history_steps": payload["history_steps"],
                         "bc_contract_hash": contract_hash(payload["mission_contract"]),
                         "bc_maneuver_policy": "learned_no_scripted_fallback",
                         "bc_training_source": payload.get("training_source", "unknown")}

    def reset(self, mask=None) -> None:
        """Clear per-episode history, including previous actions and any optional vector reset mask."""
        self.encoder.reset(mask)

    @torch.inference_mode()
    def act(self, observation, navigation_goal=None, pointing_direction=None, inspection_enabled=None,
            flight_phase=None, orbit_normal=None, hover_position_m=None):
        """Predict six normalized world-axis commands using explicit public mission guidance."""
        inputs = {"observation": observation, "navigation_goal": navigation_goal,
                  "pointing_direction": pointing_direction, "flight_phase": flight_phase,
                  "orbit_normal": orbit_normal, "hover_position_m": hover_position_m}
        features = self.encoder.encode(inputs)
        action = self.model(features.to(self.device, dtype=torch.float32)).to(observation)
        self.encoder.record_action(action)
        return action
