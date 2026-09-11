"""Replay a canonical PPO actor through the existing flight controller interface.

Adapted from Christian Coffrant's ccoffrant/ppo-recovery, commit 216961fc60b1
(original ppo_controller.py SHA256 1c7938679849939374ecb6ada225d2f41f45808ec83bcd422cd9697d5f61465e).
Training and recovery orchestration stay outside this inference-only module.
"""

from __future__ import annotations

import hashlib
from pathlib import Path

from autonomous.mission.definitions import ACTION_SIZE, OBSERVATION_SIZE, OBSERVATION_VERSION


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


def _digest(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


class PPOFlightController:
    """Deterministic saved state policy; produces all six force/torque actions.

    Navigation/pointing/inspection hints are accepted for interface compatibility
    but are not inputs to Christian's existing 18-D actor. No scripted fallback.
    """

    def __init__(self, environment, checkpoint):
        path, config_path = checkpoint_files(checkpoint)
        # Default scripted runs do not import any of these learning dependencies.
        import yaml
        from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper
        from rsl_rl.runners import OnPolicyRunner

        config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
        if not isinstance(config, dict) or config.get("class_name") != "OnPolicyRunner":
            raise ValueError("Only the canonical PPO OnPolicyRunner configuration is supported")
        self.device = environment.device
        self.num_envs = environment.num_envs
        self.wrapper = RslRlVecEnvWrapper(environment, clip_actions=1.0)
        self.runner = OnPolicyRunner(self.wrapper, config, log_dir=None, device=self.device)
        # The installed runner restores the actor and its learned normalization.
        self.runner.load(str(path), map_location=self.device)
        self.policy = self.runner.get_inference_policy(device=self.device)
        self.metadata = {
            "checkpoint": str(path), "checkpoint_sha256": _digest(path),
            "agent_config": str(config_path), "agent_config_sha256": _digest(config_path),
            "inference": "deterministic", "policy_quality_verified": False,
            "policy_observation_version": OBSERVATION_VERSION,
            "uses_navigation_goal": False, "uses_pointing_direction": False,
            "uses_inspection_enabled": False,
            "view_planner": "none_direct_ppo_actions",
            "evaluation_view_planner": "fibonacci_sphere_nbv",
            "attitude_controller": "learned_state_policy",
        }
        self.reset()

    def reset(self):
        import torch
        self.policy.reset(torch.ones(self.num_envs, dtype=torch.bool, device=self.device))

    def act(self, observation, navigation_goal=None, pointing_direction=None,
            inspection_enabled=None):
        import torch
        from tensordict import TensorDict

        if not torch.is_tensor(observation):
            raise TypeError("PPO observation must be a PyTorch tensor")
        if tuple(observation.shape) != (self.num_envs, OBSERVATION_SIZE):
            raise ValueError(f"PPO observation must have shape ({self.num_envs}, {OBSERVATION_SIZE})")
        if not torch.isfinite(observation).all():
            raise ValueError("PPO observation contains non-finite values")
        with torch.inference_mode():
            action = self.policy(TensorDict({"policy": observation}, batch_size=[self.num_envs]))
            if (not torch.is_tensor(action) or tuple(action.shape) != (self.num_envs, ACTION_SIZE)
                    or not torch.isfinite(action).all()):
                raise RuntimeError("PPO violated the finite six-action contract")
            return action.clamp(-1.0, 1.0)
