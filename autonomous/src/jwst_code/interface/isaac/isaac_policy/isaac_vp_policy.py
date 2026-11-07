"""Construct Scripted flight control with a viewpoint policy (BC or PPO reading image features) as its Total NBV planner.

Episode, model loading and inference belong to autonomous.viewpoint_policy.flight. This module builds the unchanged
Scripted controller, installs the policy planner on the task and returns the runtime description, including the
atlas and policy hashes.
"""
from __future__ import annotations

from pathlib import Path


# ---- Input and model files --------------------------------------------------------------------

def resolve_checkpoint(checkpoint: str, *, check_files: bool = True) -> str:
    """Require a viewpoint flight spec (JSON: atlas, model, variant, policy, episode_seed)."""
    if not checkpoint or not checkpoint.strip():
        raise ValueError("vp_policy requires --checkpoint <viewpoint flight spec .json>")
    if not check_files:
        return checkpoint
    path = Path(checkpoint).expanduser().resolve(strict=True)
    if not path.is_file() or path.stat().st_size == 0:
        raise FileNotFoundError(f"viewpoint flight spec is missing or empty: {path}")
    from autonomous.viewpoint_policy.flight import read_spec

    read_spec(path)
    return str(path)


# ---- Controller construction -----------------------------------------------------------------

def create_controller(environment, args):
    """Create Scripted from resolved core parameters, then replace its task's NBV choice by the policy's."""
    from autonomous.viewpoint_policy.flight import install_policy
    from interface.isaac.isaac_policy import isaac_scripted

    controller, metadata = isaac_scripted.create_controller(environment, args)
    task = getattr(environment, "task", environment)
    out_dir = getattr(args, "out_dir", "") or ""
    log = Path(out_dir) / "viewpoint_decisions.jsonl" if out_dir else None
    _, policy = install_policy(task, args.checkpoint, decision_log=log)
    metadata.update(policy)
    metadata["attitude_controller"] = metadata.get("attitude_controller", "target_center_minimum_roll")
    return controller, metadata
