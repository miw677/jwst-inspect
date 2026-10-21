"""Describe checkpoint-based BC playback in the existing common Dashboard form."""

DESCRIPTOR = {
    "checkpoint": True,
    "policy_note": "BC inference · compatible trained checkpoint required",
    "model_note": (
        "BC uses learned actions in every phase it was trained on; Hover and Abort/Return are offered only to "
        "models trained with those maneuvers. "
        "The checkpoint restores its trained actuator limits and validates physics and observation scaling. "
        "Action-loss validation does not certify closed-loop flight quality."
    ),
    "disabled_controls": ["ja-thrust"],
    "sections": [],
}
