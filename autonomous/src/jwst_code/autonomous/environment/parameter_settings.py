"""Own shared flight-control names, units, ranges and application for Scripted and learned policies."""
from __future__ import annotations

from dataclasses import replace
import math

from autonomous.environment.definitions import ScriptedControllerConfig
from autonomous.environment.flight_math import compute_torque_and_braking


CONTROL_GRIDS = {
    "radial_gain_per_s": {"step": 0.01, "scale": 1.0},
    "velocity_gain_per_s": {"step": 0.05, "scale": 1.0},
    "attitude_gain_per_s2": {"step": 0.05, "scale": 1.0},
    "angular_velocity_gain_per_s": {"step": 0.05, "scale": 1.0},
    "approach_speed_mps": {"step": 0.01, "scale": 1.0},
    "orbit_speed_mps": {"step": 0.01, "scale": 1.0},
    "abort_speed_mps": {"step": 0.01, "scale": 1.0},
    "coverage_half_angle_deg": {"step": 1.0, "scale": 1.0},
    "nbv_travel_weight": {"step": 0.005, "scale": 1.0},
    "nbv_goal_tolerance_deg": {"step": 0.5, "scale": 1.0},
    "max_thrust_n": {"step": 0.05, "scale": 1.0},
    "max_torque_nm": {"step": 0.05, "scale": 1.0},
    "velocity_limit_mps": {"step": 0.01, "scale": 1.0},
    "angular_velocity_limit_radps": {"step": 0.01, "scale": 180 / math.pi},
}


CONTROL_PARAMETERS = {
    "radial_gain_per_s": ("scripted", "Distance recovery", "s⁻¹", 0.1, 0.7, "gains"),
    "velocity_gain_per_s": ("scripted", "Speed response", "s⁻¹", 0.3, 1.5, "gains"),
    "attitude_gain_per_s2": ("scripted", "Camera alignment", "s⁻²", 0.3, 1.5, "gains"),
    "angular_velocity_gain_per_s": ("scripted", "Turn braking", "s⁻¹", 0.6, 2.4, "gains"),
    "approach_speed_mps": ("scripted", "Approach speed", "m/s", 0.05, 0.8, "speeds"),
    "orbit_speed_mps": ("scripted", "Inspection speed", "m/s", 0.05, 0.8, "speeds"),
    "abort_speed_mps": ("scripted", "Abort speed", "m/s", 0.05, 0.8, "speeds"),
    "velocity_limit_mps": ("mission", "Speed limit", "m/s", 0.4, 0.8, "limits"),
    "angular_velocity_limit_radps": ("mission", "Angular speed limit", "rad/s", math.radians(5),
                                     math.radians(10), "limits"),
    "coverage_half_angle_deg": ("mission", "Coverage angle", "deg", 20.0, 60.0, "planning"),
    "nbv_travel_weight": ("mission", "Travel penalty", "weight", 0.0, 0.1, "planning"),
    "nbv_goal_tolerance_deg": ("mission", "Waypoint tolerance", "deg", 2.0, 8.0, "planning"),
    "max_thrust_n": ("mission", "Available thrust", "N", 0.001, 1000.0, "actuators"),
    "max_torque_nm": ("mission", "Available torque", "N·m", 0.001, 1000.0, "actuators"),
}


GAIN_NAMES = ("radial_gain_per_s", "velocity_gain_per_s", "attitude_gain_per_s2", "angular_velocity_gain_per_s")


DYNAMICS_PARAMETER_NAMES = ("max_thrust_n", "max_torque_nm", "velocity_limit_mps", "angular_velocity_limit_radps")


CONTROLLER_NAMES = tuple(name for name, entry in CONTROL_PARAMETERS.items() if entry[0] == "scripted")


MISSION_PARAMETER_NAMES = tuple(name for name, entry in CONTROL_PARAMETERS.items() if entry[0] == "mission")


PARAMETER_NAMES = tuple(CONTROL_PARAMETERS)


def snap_control_value(name, value, *, direction="nearest"):
    """Align native-unit values to their command grid; angular grids use degree increments."""
    grid = CONTROL_GRIDS.get(name)
    if grid is None:
        return value
    index = value * grid["scale"] / grid["step"]
    if direction == "lower":
        index = math.floor(index + 1e-9)
    elif direction == "upper":
        index = math.ceil(index - 1e-9)
    else:
        index = round(index)
    return round(index * grid["step"], 12) / grid["scale"]


def control_space(config, overrides=None):
    """Resolve a bounded search for every registered controller parameter in this scene."""
    overrides = {} if overrides is None else overrides
    if not isinstance(overrides, dict) or set(overrides) - set(CONTROL_PARAMETERS):
        raise ValueError("Unknown controller search parameters")
    result = {}
    for name, (section, label, unit, minimum, maximum, group) in CONTROL_PARAMETERS.items():
        baseline = config[section][name]
        if group == "speeds":
            maximum = min(maximum, config["mission"]["velocity_limit_mps"])
            baseline = min(baseline, maximum)
        elif group == "limits":
            # Search stricter operational limits without relaxing the study's pre-set safety ceilings.
            maximum = min(maximum, baseline)
        low, high = max(minimum, baseline * 0.5), min(maximum, baseline * 1.5)
        if group == "actuators":
            if config["scene"] == "group1":
                minimum, maximum = (3.0, 12.0) if name == "max_thrust_n" else (1.5, 6.0)
                low, high = minimum, maximum
            else:
                minimum, maximum = (0.5, 1.0) if name == "max_thrust_n" else (0.05, 0.1)
                low, high = minimum, maximum
        grid = CONTROL_GRIDS.get(name)
        if grid:
            minimum = snap_control_value(name, minimum, direction="upper")
            maximum = snap_control_value(name, maximum, direction="lower")
            baseline = min(maximum, max(minimum, snap_control_value(name, baseline)))
            low = max(minimum, snap_control_value(name, low, direction="lower"))
            high = min(maximum, snap_control_value(name, high, direction="upper"))
        if high <= low:
            low, high = minimum, maximum
        item = {"value": baseline, "low": low, "high": high}
        supplied = overrides.get(name, {})
        if not isinstance(supplied, dict) or set(supplied) - set(item):
            raise ValueError(f"Invalid search settings for {name}")
        item.update(supplied)
        for field in ("value", "low", "high"):
            number = item[field]
            if type(number) not in (int, float) or not math.isfinite(number) or not minimum <= number <= maximum:
                raise ValueError(f"{name} {field} must be between {minimum} and {maximum}")
            if grid:
                aligned = snap_control_value(name, number)
                if not math.isclose(number, aligned, rel_tol=1e-10, abs_tol=1e-12):
                    raise ValueError(f"{name} {field} must use increments of {grid['step']} in display units")
                item[field] = aligned
        if item["low"] >= item["high"] or not item["low"] <= item["value"] <= item["high"]:
            raise ValueError(f"{name}: lower < upper and the starting value must lie inside its search range")
        result[name] = {**item, "label": label, "unit": unit, "section": section, "group": group,
                        "minimum": minimum, "maximum": maximum, "kind": "float"}
        if grid:
            result[name]["step"] = grid["step"] / grid["scale"]
    return result


def experiment_mission(mission, plan: dict | None):
    """Apply control limits and cruise context without relaxing the study's baseline safety ceilings."""
    values = {} if plan is None else plan["parameters"]
    updates = {name: values[name] for name in MISSION_PARAMETER_NAMES if name in values}
    for name in ("velocity_limit_mps", "angular_velocity_limit_radps"):
        if name in values and values[name] > getattr(mission, name):
            raise ValueError(f"{name} exceeds the experiment's baseline safety ceiling")
    if any(name in values for name in ("orbit_speed_mps", "safety_speed_fraction", "velocity_limit_mps")):
        updates["maneuver_cruise_speed_mps"] = min(
            values.get("orbit_speed_mps", mission.maneuver_cruise_speed_mps),
            values.get("safety_speed_fraction", 1.0)
            * values.get("velocity_limit_mps", mission.velocity_limit_mps),
        )
    return replace(mission, **updates)


def build_scripted_config(mission, base: ScriptedControllerConfig, plan: dict | None) -> ScriptedControllerConfig:
    """Build Scripted parameters from mission limits and optional overrides, recalculating braking distance."""
    if plan is None and mission.thruster_model is None and mission.inertia_tensor_body_kgm2 is None:
        return base
    values = {} if plan is None else plan["parameters"]
    braking = compute_torque_and_braking(
        mission.max_thrust_n, mission.velocity_limit_mps, mission.angular_velocity_limit_radps,
        mass_kg=mission.mass_kg, inertia_kgm2=mission.inertia_kgm2, torque_nm=mission.max_torque_nm,
        delay_s=mission.braking_delay_s, braking_reserve=mission.braking_reserve,
    )["braking_distance_m"]
    overrides = {name: values[name] for name in (*CONTROLLER_NAMES, "safety_speed_fraction") if name in values}
    if mission.thruster_model is not None:
        for name in ("approach_speed_mps", "orbit_speed_mps", "abort_speed_mps"):
            overrides[name] = min(overrides.get(name, getattr(base, name)), mission.velocity_limit_mps)
    return replace(base, braking_distance_m=braking, **overrides)
