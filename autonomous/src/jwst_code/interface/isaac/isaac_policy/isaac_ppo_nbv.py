"""Construct Scripted flight control with the learned PPO viewpoint chooser (G3-07) as its Total NBV planner.

Model loading and inference belong to autonomous.nbv_chooser. This module builds the unchanged Scripted
controller, installs the chooser on the task and returns the runtime description, including the bundle hash.
"""
from __future__ import annotations

from pathlib import Path


# ---- Input and model files --------------------------------------------------------------------

def resolve_checkpoint(checkpoint: str, *, check_files: bool = True) -> str:
    """Require a chooser bundle (chooser.pt written by launchers.run_nbv_chooser export)."""
    if not checkpoint or not checkpoint.strip():
        raise ValueError("ppo_nbv requires --checkpoint <chooser bundle .pt>")
    if not check_files:
        return checkpoint
    path = Path(checkpoint).expanduser().resolve(strict=True)
    if not path.is_file() or path.stat().st_size == 0:
        raise FileNotFoundError(f"chooser bundle is missing or empty: {path}")
    return str(path)


# ---- Controller construction -----------------------------------------------------------------

def create_controller(environment, args):
    """Create Scripted from resolved core parameters, then replace its task's NBV choice by the chooser."""
    import torch

    from autonomous.nbv_chooser.planner import install_chooser
    from interface.isaac.isaac_policy import isaac_scripted

    controller, metadata = isaac_scripted.create_controller(environment, args)
    task = getattr(environment, "task", environment)
    # The Scripted inspection cruise the chooser was trained for (one value for a single flight).
    cruise = float(torch.as_tensor(controller.policy_cfg.orbit_speed_mps).reshape(-1)[0])
    out_dir = getattr(args, "out_dir", "") or ""
    log = Path(out_dir) / "chooser_decisions.jsonl" if out_dir else None
    _, chooser = install_chooser(task, args.checkpoint, cruise, decision_log=log)
    metadata.update(chooser)
    metadata["attitude_controller"] = metadata.get("attitude_controller", "target_center_minimum_roll")
    return controller, metadata
