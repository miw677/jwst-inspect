"""Describe Scripted configuration and controls while reusing the core's parameter definitions.

The shared core registry supplies names, bounds and steps; this form supplies explanatory text.
Flight formulas and decisions remain in autonomous. Common configuration supplies derived braking.
"""
from __future__ import annotations

from copy import deepcopy
from dataclasses import asdict

from autonomous.environment.definitions import ScriptedControllerConfig
from autonomous.environment.parameter_settings import CONTROL_GRIDS, CONTROL_PARAMETERS


# ---- Current and historical form ranges -------------------------------------------------------

LEGACY_RANGES = {
    "scripted": {
        "radial_gain_per_s": (0.1, 0.7), "velocity_gain_per_s": (0.3, 1.5),
        "attitude_gain_per_s2": (0.3, 1.5), "angular_velocity_gain_per_s": (0.6, 2.4),
        "approach_speed_mps": (0.05, 1.8), "orbit_speed_mps": (0.05, 1.8), "abort_speed_mps": (0.05, 1.8),
    },
}
PARAMETER_RANGES = {
    "scripted": {
        **{name: entry[3:5] for name, entry in CONTROL_PARAMETERS.items() if entry[0] == "scripted"},
        "braking_distance_m": (0.1, 100), "safety_speed_fraction": (0.01, 1),
    },
}
LINKED_FIELDS = {"scripted.braking_distance_m": "braking_distance_m"}
FIXED_LINKED_FIELDS = {"scripted.safety_speed_fraction": 1.0}


# ---- Shared frontend presentation contract ---------------------------------------------------

DESCRIPTOR = {
    "checkpoint": False,
    "policy_note": "Deterministic control · editable gains and commands",
    "model_note": "",
    "disabled_controls": [],
    "sections": [
        {"id": "ja-scripted-controls", "title": "05 / SCRIPTED ONLY", "fields": [
            {
                "id": "ja-gain-radial", "path": "scripted.radial_gain_per_s", "name": "Distance recovery",
                "native": "Radial position gain kᵣ", "step": 0.01, "digits": 2, "unit": "s⁻¹",
                "description": (
                    "Turns distance error into a return-speed request. Larger values request faster recovery."
                ),
                "formula": "Return speed = kᵣ × distance error",
                "detail": (
                    "Too far out: move inward. Too close: move outward. During inspection, radial correction and "
                    "tangential motion share the Speed limit. Approach uses the braking distance in Section 04."
                ),
                "example": {"template": "At 1 m too far out: request {0} m/s inward before the combined Speed limit.",
                            "terms": [{"digits": 3}]},
            },
            {
                "id": "ja-gain-velocity", "path": "scripted.velocity_gain_per_s", "name": "Speed response",
                "native": "Velocity gain kᵥ", "step": 0.05, "digits": 2, "unit": "s⁻¹",
                "description": "Sets acceleration or braking toward requested velocity; larger gains correct faster.",
                "formula": "Acceleration request = kᵥ × (target velocity − current velocity)",
                "detail": "Below target speed: accelerate. Above it: brake. Available thrust limits acceleration.",
                "example": {
                    "template": "Target 0.5 m/s, current 0.2 m/s: request {0} m/s² before thrust clipping.",
                    "terms": [{"factor": 0.3, "digits": 3}],
                },
            },
            {
                "id": "ja-gain-attitude", "path": "scripted.attitude_gain_per_s2", "name": "Camera alignment",
                "native": "Attitude gain kₚ", "step": 0.05, "digits": 2, "unit": "s⁻²",
                "description": "Sets how strongly the spacecraft turns its camera toward the target.",
                "formula": "Turn-rate request ≈ (kₚ / k𝒹) × pointing error",
                "detail": (
                    "This small-angle request is limited by Angular speed limit and tapered near the target using "
                    "Braking angle. Without those limits, the original alignment/damping equation is unchanged."
                ),
                "example": {
                    "template": "At about 10° error and Turn braking {0} s⁻¹: request about {1} °/s before limits.",
                    "terms": [{"input": "ja-gain-angular", "digits": 2},
                              {"factor": 10, "divide_by": "ja-gain-angular", "digits": 1}],
                },
            },
            {
                "id": "ja-gain-angular", "path": "scripted.angular_velocity_gain_per_s", "name": "Turn braking",
                "native": "Angular velocity damping gain k𝒹", "step": 0.05, "digits": 2, "unit": "s⁻¹",
                "description": "Applies active braking against rotation to reduce overshoot.",
                "formula": "Turning acceleration = k𝒹 × (target rate − current rate)",
                "detail": (
                    "Target rate comes from Camera alignment, Angular speed limit and Braking angle. Above the "
                    "requested rate, reverse torque brakes rotation. Stronger damping lowers the raw alignment rate."
                ),
                "example": {
                    "template": "At a target rate of 0°/s and current rate of 5°/s: request −{0} °/s² before clipping.",
                    "terms": [{"factor": 5, "digits": 1}],
                },
            },
        ]},
        {"id": "ja-speed-controls", "title": "06 / SPEED COMMANDS / m·s⁻¹", "fields": [
            {"id": "ja-command-approach", "path": "scripted.approach_speed_mps", "name": "Approach speed",
             "step": 0.05, "digits": 2, "unit": "m/s", "help": False},
            {"id": "ja-command-orbit", "path": "scripted.orbit_speed_mps", "name": "Inspection speed",
             "step": 0.05, "digits": 2, "unit": "m/s", "help": False},
            {"id": "ja-command-abort", "path": "scripted.abort_speed_mps", "name": "Abort speed",
             "step": 0.05, "digits": 2, "unit": "m/s", "help": False},
        ]},
    ],
}


# ---- Configuration defaults and independent UI description -----------------------------------

def default_config() -> dict:
    """Select supported editable/derived fields from the core dataclass without duplicating defaults."""
    values = asdict(ScriptedControllerConfig())
    return {"scripted": {name: values[name] for name in PARAMETER_RANGES["scripted"]}}


def describe_controls() -> dict:
    """Return a fresh JSON descriptor, adding limits/defaults from the same tables used by validation."""
    descriptor = deepcopy(DESCRIPTOR)
    defaults = default_config()
    for section in descriptor["sections"]:
        for field in section["fields"]:
            group, name = field["path"].split(".")
            field["name"], field["unit"] = CONTROL_PARAMETERS[name][1:3]
            field["min"], field["max"] = PARAMETER_RANGES[group][name]
            field["base"] = defaults[group][name]
            field["step"] = CONTROL_GRIDS[name]["step"]
    descriptor.update(linked_fields=LINKED_FIELDS.copy(), fixed_linked_fields=FIXED_LINKED_FIELDS.copy())
    return descriptor
