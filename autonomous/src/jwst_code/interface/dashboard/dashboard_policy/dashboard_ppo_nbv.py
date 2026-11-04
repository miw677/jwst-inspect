"""Describe the PPO viewpoint chooser form; Scripted flies, the learned model chooses each next NBV goal."""

DESCRIPTOR = {
    "checkpoint": True,
    "policy_note": "PPO viewpoint chooser · Scripted flight control · chooser bundle required",
    "model_note": (
        "The chooser bundle (chooser.pt from launchers.run_nbv_chooser export) replaces only the next-view choice. "
        "Flight control, safety and maneuvers use the default Scripted parameters."
    ),
    "disabled_controls": ["ja-nbv-travel"],
    "sections": [],
}
