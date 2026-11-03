"""Replay a canonical PPO actor through the existing flight controller interface.

Adapted from Christian Coffrant's ccoffrant/ppo-recovery, commit 216961fc60b1
(original ppo_controller.py SHA256 1c7938679849939374ecb6ada225d2f41f45808ec83bcd422cd9697d5f61465e).
Training and recovery orchestration stay outside this inference-only module.
"""

from __future__ import annotations

import hashlib
from pathlib import Path

from autonomous.environment.definitions import ACTION_SIZE, OBSERVATION_SIZE, OBSERVATION_VERSION
from autonomous.evaluation.training_provenance import ppo_training_environment


def checkpoint_files(checkpoint) -> tuple[Path, Path]:
    """Resolve the saved run layout without importing Torch, RSL-RL or Kit."""
    if not checkpoint or not str(checkpoint).strip():
        raise ValueError("--controller=ppo requires --checkpoint")
    path = Path(checkpoint).expanduser().resolve(strict=True)
    config_path = path.parent / "params" / "agent.yaml"
    for artifact in (path, config_path):
        if not artifact.is_file():
            raise FileNotFoundError(f"PPO requires checkpoint and sibling params/agent.yaml: {artifact}")
        with artifact.open("rb") as stream:
            if not stream.read(1):
                raise ValueError(f"PPO artifact is empty: {artifact}")
    return path, config_path


class PPOFlightController:
    """Deterministic saved state policy; produces all six force/torque actions.

    Navigation/pointing/inspection hints keep the shared controller interface, but are not inputs to the
    existing 18-D actor. Explicit user retreat/return/hover maneuvers use the shared Scripted controller; ordinary
    inspection remains learned. Model errors still fail the run and are never hidden by a fallback.
    """

    def __init__(self, environment, checkpoint, *, mission_cfg=None):
        """Load an actor using an already adapted RSL-RL environment."""
        checkpoint_path, config_path = checkpoint_files(checkpoint)
        # Default scripted runs do not import any of these learning dependencies.
        import yaml
        from rsl_rl.runners import OnPolicyRunner

        config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
        if not isinstance(config, dict) or config.get("class_name") != "OnPolicyRunner":
            raise ValueError("Only the canonical PPO OnPolicyRunner configuration is supported")

        # Bind the already-adapted environment before restoring the saved actor and its normalization.
        self.device = environment.device
        self.num_envs = environment.num_envs
        self.wrapper = environment
        self.runner = OnPolicyRunner(self.wrapper, config, log_dir=None, device=self.device)
        self.runner.load(str(checkpoint_path), map_location=self.device)
        self.policy = self.runner.get_inference_policy(device=self.device)
        from autonomous.controllers.scripted_controller import ScriptedFlightController

        self.maneuver_controller = ScriptedFlightController(mission_cfg) if mission_cfg is not None else None

        # Record the exact artifacts and the capabilities of this inference-only policy.
        self.metadata = {
            "checkpoint": str(checkpoint_path), "checkpoint_sha256": _file_sha256(checkpoint_path),
            "agent_config": str(config_path), "agent_config_sha256": _file_sha256(config_path),
            "inference": "deterministic", "policy_quality_verified": False,
            "policy_observation_version": OBSERVATION_VERSION,
            "uses_navigation_goal": False, "uses_pointing_direction": False,
            "uses_inspection_enabled": False,
            "view_planner": "none_direct_ppo_actions",
            "evaluation_view_planner": "fibonacci_sphere_nbv",
            "attitude_controller": "learned_state_policy",
            "user_maneuver_controller": "scripted" if self.maneuver_controller is not None else "unavailable",
            # RSL-RL trains outside this package; launchers.record_training_env writes the sidecar.
            "training_env": ppo_training_environment(checkpoint_path),
        }
        self.reset()

    def reset(self):
        """Reset the loaded actor and shared manual-maneuver controller for a new episode."""
        import torch

        reset_mask = torch.ones(self.num_envs, dtype=torch.bool, device=self.device)
        self.policy.reset(reset_mask)
        if self.maneuver_controller is not None:
            self.maneuver_controller.reset()

    def act(self, observation, navigation_goal=None, pointing_direction=None, inspection_enabled=None,
            flight_phase=None, orbit_normal=None, hover_position_m=None,
            region_mode=None, target_attitude_valid=None, target_attitude=None):
        """Infer bounded actions; replace explicit maneuver rows with shared Scripted control.

        The viewpoint guidance keys are accepted for the shared interface and ignored: the actor does not read
        them and the maneuver rows stay on the Total Scripted law.
        """
        import torch
        from tensordict import TensorDict

        # Reject malformed state before it reaches the actor; do not alter the supplied observation.
        if not torch.is_tensor(observation):
            raise TypeError("PPO observation must be a PyTorch tensor")
        if tuple(observation.shape) != (self.num_envs, OBSERVATION_SIZE):
            raise ValueError(f"PPO observation must have shape ({self.num_envs}, {OBSERVATION_SIZE})")
        if not torch.isfinite(observation).all():
            raise ValueError("PPO observation contains non-finite values")

        with torch.inference_mode():
            policy_inputs = TensorDict({"policy": observation}, batch_size=[self.num_envs])
            actions = self.policy(policy_inputs)
            valid_actions = (
                torch.is_tensor(actions) and tuple(actions.shape) == (self.num_envs, ACTION_SIZE)
                and torch.isfinite(actions).all()
            )
            if not valid_actions:
                raise RuntimeError("PPO violated the finite six-action contract")
            actions = actions.clamp(-1.0, 1.0)
            if flight_phase is not None:
                from autonomous.environment.definitions import MissionPhase

                maneuver = ((flight_phase == MissionPhase.ABORT) | (flight_phase == MissionPhase.OUTER_ORBIT)
                            | (flight_phase == MissionPhase.RETURN) | (flight_phase == MissionPhase.HOVER))
                if maneuver.any():
                    if self.maneuver_controller is None:
                        raise RuntimeError("User maneuvers require the live mission configuration")
                    guided = self.maneuver_controller.act(
                        observation, navigation_goal, pointing_direction, inspection_enabled, flight_phase, orbit_normal,
                        hover_position_m=hover_position_m,
                    )
                    actions = torch.where(maneuver[:, None], guided, actions)
            return actions


def _file_sha256(path: Path) -> str:
    """Hash the artifact bytes for provenance without loading the checkpoint or its dependencies."""
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()
