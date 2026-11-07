"""Describe the viewpoint policy form; Scripted flies, the BC or PPO viewpoint policy chooses each next viewpoint."""

DESCRIPTOR = {
    "checkpoint": True,
    "policy_note": "Viewpoint policy (camera images) · Scripted flight control · flight spec required",
    "model_note": (
        "The flight spec (JSON: atlas, perception model, renderer, policy checkpoint, episode seed) replaces only the "
        "next-view choice with one viewpoint-policy episode. Flight control, safety and maneuvers use the default "
        "Scripted parameters."
    ),
    "disabled_controls": ["ja-nbv-travel"],
    "sections": [],
}
