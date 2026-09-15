"""Adapt Isaac's vector environment to the core PPO inference controller.

Model validation/loading/inference belong to autonomous.controllers. This module supplies only the
engine wrapper, the model-file transfer plan and the controller's recorded runtime description.
"""
from __future__ import annotations

from pathlib import Path

from autonomous.controllers.ppo_controller import checkpoint_files
from interface.policy_registry import PolicyArtifact


# ---- Input and model files --------------------------------------------------------------------

def resolve_checkpoint(checkpoint: str, *, check_files: bool = True) -> str:
    """Require a PPO model path and optionally resolve the core's checkpoint/config file contract."""
    if not checkpoint.strip():
        raise ValueError("PPO requires a checkpoint with matching params/agent.yaml")
    return str(checkpoint_files(checkpoint)[0]) if check_files else checkpoint


def required_artifacts(config) -> tuple[PolicyArtifact, ...]:
    """Describe the two files inference needs; do not copy unrelated training logs or checkpoints."""
    checkpoint, agent_config = checkpoint_files(config["checkpoint"])
    return (
        PolicyArtifact(checkpoint, Path("checkpoint") / checkpoint.name, "checkpoint"),
        PolicyArtifact(agent_config, Path("checkpoint/params/agent.yaml")),
    )


# ---- Controller construction -----------------------------------------------------------------

def create_controller(environment, args):
    """Wrap the existing environment for RSL-RL, construct the core actor and return its metadata."""
    from autonomous.controllers.ppo_controller import PPOFlightController
    from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper

    policy_environment = RslRlVecEnvWrapper(environment, clip_actions=1.0)
    controller = PPOFlightController(policy_environment, args.checkpoint, mission_cfg=environment.mission_cfg)
    return controller, controller.metadata
