"""Describe Scripted configuration and controls while reusing the core's parameter definitions.

The shared core registry supplies names, bounds and steps; this form supplies explanatory text.
Flight formulas and decisions remain in autonomous. Common configuration supplies derived braking.
"""
from __future__ import annotations

from copy import deepcopy

from autonomous.environment.parameter_settings import (
    CONTROL_PARAMETERS, control_grid, control_range, snap_control_value,
)
from interface.run_config import FIXED_SCRIPTED_FIELDS, SCRIPTED_LINKED_FIELDS, scripted_defaults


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

def describe_controls(*, scene="group1", velocity_limit_mps=0.8) -> dict:
    """Return a fresh JSON descriptor, adding limits/defaults from the same tables used by validation."""
    descriptor = deepcopy(DESCRIPTOR)
    defaults = scripted_defaults(scene=scene)
    for section in descriptor["sections"]:
        for field in section["fields"]:
            _, name = field["path"].split(".")
            field["name"], field["unit"] = CONTROL_PARAMETERS[name][1:3]
            field["min"], field["max"] = control_range(name, scene=scene, velocity_limit_mps=velocity_limit_mps)
            field["max"] = snap_control_value(name, field["max"], direction="lower", scene=scene)
            field["base"] = min(field["max"], max(field["min"], defaults[name]))
            field["step"] = control_grid(name, scene=scene)["step"]
    descriptor.update(linked_fields=SCRIPTED_LINKED_FIELDS.copy(), fixed_linked_fields=FIXED_SCRIPTED_FIELDS.copy())
    return descriptor
