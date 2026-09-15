"""Describe the existing PPO inference form; training and model logic remain in autonomous."""

DESCRIPTOR = {
    "checkpoint": True,
    "policy_note": "PPO inference · compatible checkpoint required",
    "reward_note": "Evaluation weights only. Changing these does not retrain the checkpoint.",
    "model_note": (
        "PPO inference uses the checkpoint and matching params/agent.yaml. "
        "Training parameters remain in the training pipeline."
    ),
    "disabled_controls": ["ja-nbv-travel", "ja-nbv-tolerance"],
    "sections": [],
}
