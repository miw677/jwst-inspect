"""Build and validate shared run configuration for Dashboard, CLI and native flight workers.

This module owns the JSON contract and UI ranges. Core dataclasses and flight_math
remain responsible for physical parameters and formulas; no flight decisions live here.
"""
from __future__ import annotations

from copy import deepcopy
from dataclasses import asdict, replace
import json
import math
import os
from pathlib import Path

from autonomous.environment.definitions import MANEUVER_NAMES, FreeFlyerConfig, RewardWeights, ScriptedControllerConfig
from autonomous.environment.flight_math import compute_torque_and_braking
from autonomous.environment.segment_nbv_planner import SEGMENT_REGIONS, SegmentTask
from autonomous.environment.parameter_settings import (
    CONTROL_GRIDS,
    CONTROL_PARAMETERS,
    INSPECTOR_SCRIPTED_DEFAULTS,
    SPEED_COMMAND_NAMES,
    control_grid,
    control_range,
    control_space,
    snap_control_value,
)
from interface.policy_registry import DEFAULT_POLICY, POLICIES, get_policy, load_policy_module
from interface.group1.group1_adapter import GROUP1_SCENE_MODES
from interface.group1.group1_inspector import inspector_mission, ACTUATION_PROFILE
from interface.group2.render_profiles import (
    LEGACY, PT_WAIT_FRAMES, PT_WAIT_STALL_S_DEFAULT, validate_capture_fields, validate_profile_scene,
)
from interface.runtime_assets import canonical_group2_factory_root, runtime_asset_path


# ---- Schema versions, UI defaults and accepted ranges ------------------------------------------

VERSION = "jwst-run-config-v11"
PRE_CAPTURE_OPTION_VERSION = "jwst-run-config-v10"
PRE_OPTIONAL_REGION_VERSION = "jwst-run-config-v9"
PRE_SEGMENT_VERSION = "jwst-run-config-v8"
CONTINUOUS_SPEED_VERSION = "jwst-run-config-v7"
IDEAL_VERSION = "jwst-run-config-v6"
PHYSICAL_VERSION = "jwst-run-config-v5"
WRENCH_VERSION = "jwst-run-config-v4"
LINKED_VERSION = "jwst-run-config-v3"
STEP_VERSION = "jwst-run-config-v2"
LEGACY_VERSION = "jwst-run-config-v1"
STEPS_PER_MINUTE = round(60 / FreeFlyerConfig().dt_s)
DEFAULT_RENDER_STRIDE = 4
DEFAULT_EPISODE_STEPS = 8000
DEFAULT_SPEED_LIMIT_MPS = 0.8
DEFAULT_ANGULAR_SPEED_RADPS = math.radians(10)
CADENCES = (1, 10, 50, 100)
CAPTURE_OPTIONS = ('optionA', 'optionB', 'both')

# Shared Scripted schema belongs to configuration, not a particular UI form.
SCRIPTED_RANGES = {
    **{name: entry[3:5] for name, entry in CONTROL_PARAMETERS.items() if entry[0] == "scripted"},
    "braking_distance_m": (0.1, 100), "safety_speed_fraction": (0.01, 1),
    # Propellant-saving deadbands (0 = off), D.6 follow-up.
    "velocity_deadband_mps": (0, 0.1), "attitude_deadband_deg": (0, 10), "angular_rate_deadband_radps": (0, 0.1),
    # Coasting orbit (0 = off), D.6 follow-up.
    "standoff_hold_band_m": (0, 5), "pointing_rate_feedforward": (0, 1),
}
LEGACY_SCRIPTED_RANGES = {
    "radial_gain_per_s": (0.1, 0.7), "velocity_gain_per_s": (0.3, 1.5),
    "attitude_gain_per_s2": (0.3, 1.5), "angular_velocity_gain_per_s": (0.6, 2.4),
    "approach_speed_mps": (0.05, 1.8), "orbit_speed_mps": (0.05, 1.8), "abort_speed_mps": (0.05, 1.8),
}
SCRIPTED_LINKED_FIELDS = {"scripted.braking_distance_m": "braking_distance_m"}
FIXED_SCRIPTED_FIELDS = {"scripted.safety_speed_fraction": 1.0}

# Historical files retain their original speed ranges and independent control settings.
LEGACY_MISSION_RANGES = {
    "velocity_limit_mps": (0.1, 2), "angular_velocity_limit_radps": (math.pi / 180, math.pi / 6),
}
MISSION_RANGES = {
    **{name: entry[3:5] for name, entry in CONTROL_PARAMETERS.items() if entry[0] == "mission"},
    "max_thrust_n": (0.5, 1), "max_torque_nm": (0.05, 0.1),
    "propellant_reserve_fraction": (0, 0.9),   # valve propellant kept for the retreat; 0 = rule off
}
REWARD_RANGES = {
    "coverage": (0, 20), "standoff": (0, 2), "effort": (0, 0.2),
    "attitude_effort": (0, 2), "safety": (0, 100), "speed": (0, 2),
    **{f"{name}_{outcome}": bounds for name in MANEUVER_NAMES
       for outcome, bounds in (("failure", (-50, 0)), ("success", (0, 50)))},
}
RUN_INTEGER_RANGES = (
    ("episode_length_steps", 1, 1440 * STEPS_PER_MINUTE), ("episodes", 1, 100),
    ("seed", 0, 2147483647), ("display_speed", 1, 100), ("wall_time_minutes", 1, 43200),
    ("gpu_slices", 1, 32),
)


# ---- Public configuration lifecycle ------------------------------------------------------------

def defaults(*, legacy=False):
    """Return an independent JSON-ready configuration, with motion fields linked by core formulas."""
    config = _build_default_config(legacy=legacy)
    if not legacy:
        _apply_linked_motion_settings(config)
    return config


def capture_option(value):
    """Normalize the public A/B aliases into the single shared capture option contract."""
    aliases = {'A': 'optionA', 'B': 'optionB', 'optionA': 'optionA', 'optionB': 'optionB', 'both': 'both'}
    if not isinstance(value, str) or value not in aliases:
        raise ValueError('capture.option must be A, B, or both')
    return aliases[value]


def scripted_defaults(*, scene="simple"):
    """Read supported Scripted values from the core, applying the shared Inspector baseline when selected."""
    values = asdict(ScriptedControllerConfig())
    values = {name: values[name] for name in SCRIPTED_RANGES}
    if scene == "group1":
        values.update(INSPECTOR_SCRIPTED_DEFAULTS)
    return values


def motion_profiles():
    """Expose scene-specific physical inputs to the UI; all limits derive from the same core configuration."""
    simple = FreeFlyerConfig()
    group1 = inspector_mission(simple)
    profiles = {
        name: {"mass_kg": cfg.mass_kg, "inertia_kgm2": cfg.inertia_kgm2,
               "speed_default_mps": cfg.velocity_limit_mps if cfg.thruster_model else DEFAULT_SPEED_LIMIT_MPS,
               "angular_default_radps": cfg.angular_velocity_limit_radps if cfg.thruster_model else DEFAULT_ANGULAR_SPEED_RADPS,
               "delay_s": cfg.braking_delay_s, "braking_reserve": cfg.braking_reserve,
               "physical_thrusters": cfg.thruster_model is not None,
               "profile": ACTUATION_PROFILE if name == "group1" else "simple-isotropic-v1"}
        for name, cfg in (("simple", simple), ("group1", group1))
    }
    for name, profile in profiles.items():
        config = _build_default_config(legacy=False, scene=name)
        controls = control_space(config)
        for prefix, parameter in (("approach", "approach_speed_mps"), ("inspection", "orbit_speed_mps"),
                                  ("abort", "abort_speed_mps")):
            profile[f"{prefix}_default_mps"] = config["scripted"][parameter]
        profile["controls"] = controls
        for parameter, prefix, unit in (("max_thrust_n", "thrust", "n"), ("max_torque_nm", "torque", "nm")):
            item = controls[parameter]
            profile[f"{prefix}_default_{unit}"] = item["value"]
            profile[f"{prefix}_min_{unit}"] = item["minimum"]
            profile[f"{prefix}_max_{unit}"] = item["maximum"]
    return profiles


def validate_config(raw, *, check_files=False):
    """Resolve defaults/legacy fields and validate the complete contract without mutating caller input."""
    supplied, legacy = _normalize_config_input(raw)
    config = _build_default_config(legacy=legacy, scene=supplied.get("scene", "group1"))
    if supplied["schema"] == CONTINUOUS_SPEED_VERSION and config["scene"] == "group1":
        # Omitted v7 fields retain that schema's Inspector baseline, independent of later default tuning.
        config["mission"].update(max_thrust_n=8.0, max_torque_nm=6.0)
        config["scripted"].update(orbit_speed_mps=.45, attitude_gain_per_s2=1.5, angular_velocity_gain_per_s=.8)
    _merge_config_fields(config, supplied)
    if config["schema"] == VERSION:
        _limit_default_speeds(config, supplied.get("scripted", {}))
    # Saved configurations with an explicit nondefault time retain their prior allocation budget.
    time_was_explicit = "wall_time_override" not in supplied or raw.get("schema", VERSION) != VERSION
    if time_was_explicit and supplied.get("wall_time_minutes", 60) != 60:
        config["wall_time_override"] = True
    if type(config["wall_time_override"]) is not bool:
        raise ValueError("wall_time_override must be a boolean")
    if not config["wall_time_override"]:
        config["wall_time_minutes"] = 60

    # Explicit five-weight reward sections retain their scoring, including partial saved sections.
    # Omitting the entire reward section still uses the fresh default attitude-effort weight.
    if isinstance(supplied.get("reward"), dict) and "attitude_effort" not in supplied["reward"]:
        config["reward"]["attitude_effort"] = 0.0

    _validate_run_settings(config)
    _validate_close_up(config)
    _validate_stop_on_target(config)
    _validate_parameter_sections(config, legacy=legacy)
    if not legacy:
        # Recompute after supplied values pass validation, even when their derived fields are stale.
        _apply_linked_motion_settings(config)
    _validate_capture_settings(config)
    _validate_asset_paths(config, check_files=check_files)
    ScriptedControllerConfig(**config["scripted"])   # pairing rules of the propellant-saving deadbands
    return config


def describe_policies() -> list[dict]:
    """Describe all policy buttons and implemented forms without importing native engines or models."""
    descriptions = []
    for policy in POLICIES:
        descriptor = {}
        if policy.available:
            form = load_policy_module(policy.name, "dashboard")
            descriptor = form.describe_controls() if hasattr(form, "describe_controls") else deepcopy(form.DESCRIPTOR)
        descriptor.update(name=policy.name, label=policy.label, available=policy.available,
                          unavailable_reason=policy.unavailable_reason)
        descriptions.append(descriptor)
    return descriptions


def native_form_fields(config):
    """Describe native run fields using the same controller registry, defaults and accepted ranges."""
    fields = []
    for name, low, high in RUN_INTEGER_RANGES:
        if name in {"wall_time_minutes", "gpu_slices"}:
            continue  # Allocation is fixed until Close session; the outer CLI/Dashboard owns its request.
        fields.append({"path": name, "label": name.replace("_", " ").capitalize(),
                       "group": "Scene & mission", "kind": "int", "minimum": low, "maximum": high})
    fields += [
        {"path": "continuous", "label": "Continuous inspection", "group": "Scene & mission", "kind": "bool"},
        {"path": "inspection_mode", "label": "Inspection mode", "group": "Scene & mission",
         "kind": "choice", "choices": ["total_nbv", "segment_total_nbv"],
         "choice_labels": ["Total NBV", "Segment NBV"]},
        {"path": "region_history_enabled", "label": "Record regional history", "group": "Scene & mission", "kind": "bool"},
        {"path": "segment_regions", "label": "Component regions", "group": "Scene & mission",
         "kind": "multi_choice", "choices": list(SEGMENT_REGIONS)},
        {"path": "segment_coverage_target", "label": "Required coverage (0–1)", "group": "Scene & mission",
         "kind": "float", "minimum": .01, "maximum": 1},
        {"path": "solar_dynamics", "label": "Solar orbital dynamics", "group": "Scene & mission", "kind": "bool"},
    ]
    ranges = control_space(config)
    for name, (section, label, unit, _, _, group) in CONTROL_PARAMETERS.items():
        value = ranges[name]
        fields.append({"path": f"{section}.{name}", "label": f"{label} ({unit})", "kind": "float",
                       "group": "Inspection & scoring" if group == "planning" else "Controller",
                       "minimum": value["minimum"], "maximum": value["maximum"],
                       "step": value["step"]})
    for name, (low, high) in REWARD_RANGES.items():
        fields.append({"path": "reward." + name, "label": name.replace("_", " ").capitalize(),
                       "group": "Inspection & scoring", "kind": "float", "minimum": low, "maximum": high})
    for name, label, kind, choices in (
        ("option", "Delivery option", "choice", list(CAPTURE_OPTIONS)),
        ("enabled", "Automatic capture", "bool", None), ("archive", "Save automatic images", "bool", None),
        ("factory_root", "Camera source directory", "text", None),
        ("cadence_steps", "Capture every (steps)", "choice", list(CADENCES)),
        ("pt_spp", "PT samples per pixel", "int", None),
    ):
        field = {"path": "capture." + name, "label": label, "group": "Camera & capture",
                 "kind": kind, "choices": choices}
        if name == 'option':
            field['choice_labels'] = ['A · RGB + pose', 'B · RGB + GT', 'Both A and B']
        fields.append(field)
    for cadence in CADENCES:
        fields.append({"path": f"capture.keep_by_cadence.{cadence}", "label": f"Keep episodes · {cadence} steps",
                       "group": "Camera & capture", "kind": "int"})
    return fields


def mission_config(base, config):
    """Build a core configuration from validated UI fields while preserving unspecified base parameters."""
    if config["scene"] == "group1":
        base = inspector_mission(base)
    parameters = dict(config["mission"])
    if base.thruster_model is not None:
        # Published valves fix the actuator authority (D.1): UI force/torque ranges describe the ideal model
        # only, and requested speed limits are capped at what the valve envelope can brake from in time.
        parameters.pop("max_thrust_n", None)
        parameters.pop("max_torque_nm", None)
        for name in ("velocity_limit_mps", "angular_velocity_limit_radps"):
            if name in parameters:
                parameters[name] = min(parameters[name], getattr(base, name))
    # BC retains the teacher's cruise context and the PPO viewpoint chooser and the viewpoint policy are flown by
    # Scripted; PPO's explicit maneuvers use default Scripted settings.
    controller = (
        ScriptedControllerConfig(**config["scripted"])
        if config["controller"] in ("scripted", "bc", "ppo_nbv", "vp_policy") else ScriptedControllerConfig()
    )
    speed_limit = parameters.get("velocity_limit_mps", base.velocity_limit_mps)
    cruise_speed = min(controller.orbit_speed_mps, controller.safety_speed_fraction * speed_limit)
    regional = config["inspection_mode"] == "segment_total_nbv"
    region_defaults = FreeFlyerConfig()
    region_values = {name: config[name] if regional else getattr(region_defaults, name) for name in (
        "inspection_task_semantics", "segment_regions", "segment_planning_mode", "segment_completion_rule",
        "segment_coverage_target")}
    if regional:
        region_values["segment_regions"] = tuple(region_values["segment_regions"])
    return replace(
        base, **parameters, **close_up_settings(config), continuous_inspection=config["continuous"],
        survey_mode=config["survey_mode"], inspection_target=config["inspection_target"],
        inspection_mode=config["inspection_mode"], region_history_enabled=config["region_history_enabled"], **region_values,
        coverage_target=0.95,
        episode_length_steps=config["episode_length_steps"],
        reward_weights=RewardWeights(**config["reward"]),
        maneuver_cruise_speed_mps=cruise_speed,
        stop_on_coverage_target=config["stop_on_coverage_target"],
    )


def refuse_stop_on_target(config, use):
    """Refuse a configuration that stops on the coverage target where ``use`` (a learning path) needs full flights."""
    if config.get("stop_on_coverage_target"):
        raise ValueError(f"stop_on_coverage_target is a flight option; {use} flies the full step budget")


def close_up_settings(config):
    """Return the mission fields of the validated `close_up` section (C.4); empty when it is absent."""
    section = config.get("close_up")
    if section is None:
        return {}
    direction = section["direction_xyz"]
    return {
        "close_up_trigger_step": section["trigger_step"], "close_up_radius_m": float(section["radius_m"]),
        "close_up_hold_steps": section["hold_steps"],
        "close_up_fuel_margin": float(section.get("fuel_margin", 2.0)),
        "close_up_min_speed_mps": float(section.get("min_speed_mps", 0.01)),
        "close_up_direction_xyz": None if direction is None else tuple(float(v) for v in direction),
    }


def _close_up_from_args(args, config):
    """Write explicitly supplied C.4 launcher options into the `close_up` section."""
    section = config["close_up"]
    for option, field in (("close_up_at_step", "trigger_step"), ("close_up_radius_m", "radius_m"),
                          ("close_up_hold_steps", "hold_steps")):
        value = getattr(args, option, None)
        if value is not None:
            section[field] = value
    direction = getattr(args, "close_up_direction", None)
    if direction is not None:
        section["direction_xyz"] = [float(value) for value in direction]


def relative_motion_settings(args):
    """Translate the E.1 launcher options into mission fields; omitted options keep the config defaults."""
    model = getattr(args, "relative_motion", "none") or "none"
    rate = getattr(args, "cw_mean_motion_radps", None)
    period = getattr(args, "cw_orbit_period_s", None)
    if period is not None:
        from autonomous.environment.relative_dynamics import mean_motion_from_period

        rate = mean_motion_from_period(period)
    if model == "none" and rate is not None:
        raise ValueError("A CW mean motion or period needs --relative-motion cw")
    settings = {"relative_motion_model": model}
    if rate is not None:
        settings["cw_mean_motion_radps"] = float(rate)
    for option, field in (("hill_radial_axis", "hill_radial_axis_xyz"),
                          ("hill_along_track_axis", "hill_along_track_axis_xyz")):
        axis = getattr(args, option, None)
        if axis is not None:
            settings[field] = tuple(float(value) for value in axis)
    return settings


def apply_to_args(args, *, raw_config=None, scene_overrides=None):
    """Resolve CLI-only and JSON runs through the same defaults, ranges and linked motion formulas.

    A saved JSON supplies omitted settings. Explicit episode/seed/budget/continuous and control/reward
    options override that snapshot; --set edits apply last. Shell defaults must not become JSON overrides.
    Public CLI scene overrides apply after saved-schema migration; omitted motion fields use the new scene's
    defaults, while explicitly saved physical values remain subject to its final constraints.
    """
    path = getattr(args, "run_config", "")
    supplied_config = raw_config if raw_config is not None else (
        json.loads(Path(path).read_text(encoding='utf-8')) if path else {})
    option_explicit = (isinstance(supplied_config, dict) and isinstance(supplied_config.get('capture'), dict)
                       and 'option' in supplied_config['capture'])
    livestream = getattr(args, "livestream", 0)
    if livestream < 0:  # Native AppLauncher uses -1 to inherit LIVESTREAM, not to enable streaming.
        livestream = int(os.environ.get("LIVESTREAM", "0"))
    visualizers = getattr(args, "visualizer", getattr(args, "viz", None)) or []
    if isinstance(visualizers, str):
        visualizers = visualizers.split(",")
    visualized = livestream > 0 or "kit" in visualizers
    if path or raw_config is not None:
        config = validate_config(supplied_config)
        if hasattr(args, "livestream") or hasattr(args, "visualizer") or hasattr(args, "viz"):
            config["stream"] = visualized
    else:
        config = _build_default_config(legacy=False, scene=getattr(args, "scene_source", "group1"))
        for field, argument in (
            ("scene", "scene_source"), ("group1_scene_mode", "group1_scene_mode"),
            ("controller", "controller"), ("checkpoint", "checkpoint"), ("display_speed", "display_speed"),
        ):
            config[field] = getattr(args, argument, config[field])
        # Standalone headless has no viewport capture; WebRTC uses the Dashboard capture defaults.
        config["stream"] = visualized
        capture = config["capture"]
        for field, argument in (
            ("enabled", "capture"), ("archive", "capture_archive"), ("factory_root", "group2_factory_root"),
            ("cadence_steps", "group2_capture_every"), ("resolution", "group2_resolution"),
            ("pt_spp", "group2_pt_spp"),
        ):
            value = getattr(args, argument, None)
            if value is not None:
                capture[field] = list(value) if field == "resolution" else value
        keep = getattr(args, "group2_keep_episodes", None)
        if keep is not None:
            capture["keep_by_cadence"][str(capture["cadence_steps"])] = keep

    if scene_overrides:
        if set(scene_overrides) - {"scene", "group1_scene_mode"}:
            raise ValueError("Scene overrides may only select scene or group1_scene_mode")
        scene = scene_overrides.get("scene", config["scene"])
        if scene != config["scene"]:
            scene_defaults = _build_default_config(legacy=config["schema"] == STEP_VERSION, scene=scene)
            for section in ("mission", "scripted"):
                explicit = supplied_config.get(section, {})
                for name, value in scene_defaults[section].items():
                    if name not in explicit:
                        config[section][name] = value
        config.update(scene_overrides)

    # These parser values stay None until explicitly supplied, so defaults cannot erase a saved run.
    for field, argument in (("episodes", "episodes"), ("seed", "seed"),
                            ("episode_length_steps", "max_steps"), ("continuous", "continuous"),
                            ("u2_handoff", "u2_handoff"), ("stop_on_coverage_target", "stop_on_coverage_target")):
        value = getattr(args, argument, None)
        if value is not None:
            config[field] = value

    if getattr(args, "inspection_target", None) is not None:
        config["inspection_target"] = args.inspection_target
        if args.inspection_target != "whole":
            config["survey_mode"] = "regions"
    for field in ("inspection_mode", "region_history_enabled", "segment_regions", "segment_planning_mode", "segment_completion_rule",
                  "segment_coverage_target"):
        value = getattr(args, field, None)
        if value is not None:
            config[field] = value
    for name, argument in (("enabled", "capture"), ("archive", "capture_archive"), ("semantic_gt", "capture_semantic_gt"),
                           ("option", "group2_option")):
        value = getattr(args, argument, None)
        if value is not None:
            config["capture"][name] = value
    if not option_explicit and getattr(args, 'group2_option', None) is None:
        legacy_gt = getattr(args, 'capture_semantic_gt', None)
        if legacy_gt is not None:
            config['capture']['option'] = 'both' if legacy_gt else 'optionA'

    for name, entry in CONTROL_PARAMETERS.items():
        value = getattr(args, name, None)
        if value is not None:
            config[entry[0]][name] = value
    angular_deg = getattr(args, "angular_speed_limit", None)
    if angular_deg is not None:
        if getattr(args, "angular_velocity_limit_radps", None) is not None:
            raise ValueError("Choose either --angular-speed-limit (deg/s) or --angular-velocity-limit-radps")
        config["mission"]["angular_velocity_limit_radps"] = math.radians(angular_deg)
    for name in REWARD_RANGES:
        value = getattr(args, "reward_" + name, None)
        if value is not None:
            config["reward"][name] = value
    _close_up_from_args(args, config)
    for edit in getattr(args, "config_edits", []):
        field, separator, encoded = edit.partition("=")
        if not separator:
            raise ValueError("--set requires FIELD=JSON_VALUE, for example capture.archive=false")
        target = config
        parts = field.split(".")
        if parts[0] in ("gpu_slices", "wall_time_minutes", "wall_time_override", "stream"):
            raise ValueError("GPU/time/display mode belongs to the outer launcher, not --set flight settings")
        for part in parts[:-1]:
            if part not in target or not isinstance(target[part], dict):
                raise ValueError(f"Unknown configuration field: {field}")
            target = target[part]
        if parts[-1] not in target:
            raise ValueError(f"Unknown configuration field: {field}")
        try:
            target[parts[-1]] = json.loads(encoded)
        except json.JSONDecodeError as exc:
            raise ValueError(f"--set {field} requires a JSON value") from exc
        if (field == 'capture.semantic_gt' and not option_explicit and getattr(args, 'group2_option', None) is None
                and not any(value.startswith('capture.option=') for value in getattr(args, 'config_edits', []))):
            config['capture']['option'] = 'both' if target[parts[-1]] else 'optionA'
    edited = {name for name in CONTROL_PARAMETERS if getattr(args, name, None) is not None}
    control_paths = {f"{entry[0]}.{name}": name for name, entry in CONTROL_PARAMETERS.items()}
    edited.update(control_paths[edit.partition("=")[0]] for edit in getattr(args, "config_edits", [])
                  if edit.partition("=")[0] in control_paths)
    if config["schema"] == VERSION:
        if raw_config is not None:
            explicit = set(raw_config.get("scripted", {}))
        else:
            explicit = set(SPEED_COMMAND_NAMES) if path else set()
        explicit.update(name for name in SPEED_COMMAND_NAMES if getattr(args, name, None) is not None)
        explicit.update(edit.partition("=")[0].removeprefix("scripted.")
                        for edit in getattr(args, "config_edits", []) if edit.startswith("scripted."))
        _limit_default_speeds(config, explicit)
    else:
        # Historical playback stays exact, but a new CLI speed edit follows today's scene controls.
        for name in edited & {*SPEED_COMMAND_NAMES, "velocity_limit_mps"}:
            section = CONTROL_PARAMETERS[name][0]
            minimum, maximum = control_range(name, scene=config["scene"])
            value = _validate_number(config[section][name], minimum, maximum, f"{section}.{name}")
            if not math.isclose(value, snap_control_value(name, value, scene=config["scene"]),
                                rel_tol=1e-10, abs_tol=1e-12):
                step = control_grid(name, scene=config["scene"])["step"]
                raise ValueError(f"{section}.{name} must use increments of {step}")
        if "velocity_limit_mps" in edited:
            _limit_default_speeds(config, edited)
        for name in edited & set(SPEED_COMMAND_NAMES):
            if config["scripted"][name] > config["mission"]["velocity_limit_mps"] + 1e-12:
                raise ValueError(f"scripted.{name} must not exceed mission.velocity_limit_mps")
    config = validate_config(config)
    if config["inspection_mode"] == "segment_total_nbv" and getattr(args, "require_green", False):
        raise ValueError("--require-green (require_green) is the legacy Total NBV gate; use explicit Segment acceptance")

    # Publish the resolved selection and budget for all runtime consumers.
    args.scene_source = config["scene"]
    args.group1_scene_mode = config["group1_scene_mode"]
    args.inspection_target = config["inspection_target"]
    args.inspection_mode = config["inspection_mode"]
    args.region_history_enabled = config["region_history_enabled"]
    args.controller = config["controller"]
    args.checkpoint = config["checkpoint"]
    args.episodes = config["episodes"]
    args.seed = config["seed"]
    args.max_steps = config["episode_length_steps"]
    args.display_speed = config["display_speed"]
    args.u2_handoff = config["u2_handoff"] and config["controller"] in ("scripted", "bc")
    # Abort injection and gate exit status are explicit diagnostics, independent of a saved flight JSON.

    # Capture options remain transport settings; core state and policy are configured elsewhere.
    capture = config["capture"]
    selector_supplied = (option_explicit or getattr(args, 'group2_option', None) is not None
                         or any(edit.partition('=')[0] == 'capture.option'
                                for edit in getattr(args, 'config_edits', [])))
    # Old GT requests with custom image roots keep their existing layout; the adapter checks the path contract.
    args.legacy_group2_delivery = bool(not selector_supplied and capture['semantic_gt']
                                       and getattr(args, 'group2_storage_root', ''))
    args.group2_option = capture['option']
    args.group2_factory_root = capture["factory_root"] if capture["enabled"] and config["scene"] == "group1" else ""
    args.group2_capture_every = capture["cadence_steps"]
    args.group2_keep_episodes = capture["keep_by_cadence"][str(capture["cadence_steps"])]
    args.group2_resolution = capture["resolution"]
    args.group2_pt_spp = capture["pt_spp"]
    # Explicit legacy archive modes remain usable; fresh runs use the Dashboard cadence/archive contract.
    args.legacy_capture_storage = not path and getattr(
        args, "legacy_capture_storage", getattr(args, "group2_save_mode", None) is not None,
    )
    if getattr(args, "group2_save_mode", None) is None:
        args.group2_save_mode = 0
    args.resolved_run_config = config
    return config


# ---- Base configuration, input normalization and field merge -----------------------------------


def _build_default_config(*, legacy, scene="group1"):
    """Build an owned base configuration; callers link motion fields only after their inputs are final."""
    mission = asdict(FreeFlyerConfig())
    if not legacy and scene == "group1":
        mission = asdict(inspector_mission(FreeFlyerConfig()))
    if not legacy:
        mission.update(
            velocity_limit_mps=min(mission["velocity_limit_mps"], DEFAULT_SPEED_LIMIT_MPS),
            angular_velocity_limit_radps=min(mission["angular_velocity_limit_radps"], DEFAULT_ANGULAR_SPEED_RADPS),
        )
        for name in CONTROL_GRIDS:
            if name in mission:
                mission[name] = snap_control_value(name, mission[name])
    config = {
        "schema": STEP_VERSION if legacy else VERSION,
        "scene": scene, "controller": DEFAULT_POLICY, "checkpoint": "",
        "group1_scene_mode": "jwst",
        "episode_length_steps": DEFAULT_EPISODE_STEPS, "episodes": 1, "seed": 20260904, "continuous": True,
        "display_speed": DEFAULT_RENDER_STRIDE,
        "survey_mode": "directional",
        "inspection_target": "whole",
        "inspection_mode": "total_nbv", "segment_regions": list(SEGMENT_REGIONS),
        "region_history_enabled": False,
        "inspection_task_semantics": "fresh_region_visit_v1",
        "segment_planning_mode": "sequential", "segment_completion_rule": "per_region",
        "segment_coverage_target": .95,
        "solar_dynamics": False,
        "u2_handoff": False,
        # End the flight at the step the whole-target mission succeeds instead of flying the full budget (off).
        "stop_on_coverage_target": False,
        # C.4 close-up: trigger_step -1 disables the schedule; radius 0 = midway; direction null = line of sight.
        "close_up": {"trigger_step": -1, "radius_m": 0.0, "direction_xyz": None, "hold_steps": 50,
                     "fuel_margin": 2.0, "min_speed_mps": 0.01},
        "mission": {key: mission[key] for key in MISSION_RANGES},
        "reward": asdict(RewardWeights()),
        "capture": {
            "enabled": True, "archive": True, "semantic_gt": False, "cadence_steps": 100, "option": "optionA",
            "keep_by_cadence": {"1": 1, "10": 3, "50": 3, "100": 5},
            "factory_root": runtime_asset_path("group2_factory").as_posix(),
            "resolution": [2464, 2056], "pt_spp": 128,
            # D6 and G1-27 (interface/group2/render_profiles.py): the defaults capture exactly as before these fields.
            "pt_wait": PT_WAIT_FRAMES, "pt_wait_stall_s": PT_WAIT_STALL_S_DEFAULT, "render_profile": LEGACY,
        },
        "stream": True, "wall_time_minutes": 60, "wall_time_override": False, "gpu_slices": 4,
    }
    # Inactive policy fields stay lossless when forms or historical configurations switch policies.
    config["scripted"] = scripted_defaults(scene=scene if not legacy else "simple")
    return config


def _normalize_config_input(raw) -> tuple[dict, bool]:
    """Copy the input once, remove retired scheduling fields and upgrade minutes to exact control steps."""
    if not isinstance(raw, dict):
        raise ValueError("Configuration must be an object")
    supplied = deepcopy(raw)
    capture = supplied.get('capture')
    if isinstance(capture, dict) and 'option' not in capture and capture.get('semantic_gt') is True:
        capture['option'] = 'both'  # Old image+GT requests retain both deliverables.
    if "schema" in supplied and "survey_mode" not in supplied:
        supplied["survey_mode"] = "directional"
    # Every new run owns one selected scene; the historical parallel flag has no scheduling effect.
    if "parallel" in supplied and type(supplied.pop("parallel")) is not bool:
        raise ValueError("parallel must be boolean in an older configuration")
    version = supplied.get("schema", VERSION)
    # These versions share current motion settings; omitted history and capture-option fields use current defaults.
    if version in (PRE_SEGMENT_VERSION, PRE_OPTIONAL_REGION_VERSION, PRE_CAPTURE_OPTION_VERSION):
        version = VERSION
    if version not in (VERSION, CONTINUOUS_SPEED_VERSION, IDEAL_VERSION, PHYSICAL_VERSION, WRENCH_VERSION, LINKED_VERSION,
                       STEP_VERSION, LEGACY_VERSION):
        raise ValueError("Unsupported schema")
    legacy = version in (STEP_VERSION, LEGACY_VERSION)
    if version not in (VERSION, CONTINUOUS_SPEED_VERSION, IDEAL_VERSION) and supplied.get("scene", "group1") == "group1":
        profile = motion_profiles()["group1"]
        section = supplied.setdefault("mission", {})
        if not isinstance(section, dict):
            raise ValueError("mission must be an object")
        old_force, old_torque = {
            PHYSICAL_VERSION: (.0125, .028167042874533817),
            WRENCH_VERSION: (5.062779674816295, 1.40678281482233),
        }.get(version, (.5, .05))
        for key, old, current in (("max_thrust_n", old_force, profile["thrust_default_n"]),
                                  ("max_torque_nm", old_torque, profile["torque_default_nm"])):
            if key in section:
                value = _validate_number(section[key], 0.00001, 100, key)
                section[key] = max(.5, min(2., value / old)) * current
        for key, old, current, minimum, maximum in (
            ("velocity_limit_mps", .026058606790324807, DEFAULT_SPEED_LIMIT_MPS, .5, 1.),
            ("angular_velocity_limit_radps", .012847243664419531, DEFAULT_ANGULAR_SPEED_RADPS,
             math.radians(5), math.radians(20)),
        ):
            if key in section:
                value = _validate_number(section[key], 0.00001, 100, key)
                if version == PHYSICAL_VERSION:
                    value *= current / old
                section[key] = max(minimum, min(value, maximum))
        for key in ("approach_speed_mps", "orbit_speed_mps", "abort_speed_mps"):
            if key in supplied.get("scripted", {}):
                value = _validate_number(supplied["scripted"][key], 0.00001, 100, key)
                if version == PHYSICAL_VERSION:
                    old = .020846885432259846 if key == "orbit_speed_mps" else .026058606790324807
                    value *= profile['controls'][key]['value'] / old
                supplied["scripted"][key] = max(CONTROL_PARAMETERS[key][3], min(value, 1.))
        legacy = False
    if version not in (VERSION, CONTINUOUS_SPEED_VERSION) and not legacy:
        # Older linked configurations become explicit independent commands on the current control grids.
        section = supplied.get("mission", {})
        if not isinstance(section, dict):
            raise ValueError("mission must be an object")
        profile = motion_profiles()[supplied.get("scene", "group1")]
        for name, item in profile["controls"].items():
            group = CONTROL_PARAMETERS[name][0]
            if name in supplied.get(group, {}):
                value = _validate_number(supplied[group][name], 0 if name == "nbv_travel_weight" else 0.00001,
                                         100, name)
                supplied[group][name] = snap_control_value(name, min(item["maximum"], max(item["minimum"], value)))
    if "duration_minutes" in supplied:
        minutes = _validate_number(supplied.pop("duration_minutes"), 10, 1440, "duration_minutes", integer=True)
        legacy_steps = minutes * STEPS_PER_MINUTE
        if "episode_length_steps" in supplied and supplied["episode_length_steps"] != legacy_steps:
            raise ValueError("Conflicting episode_length_steps and duration_minutes")
        supplied.setdefault("episode_length_steps", legacy_steps)
    supplied["schema"] = STEP_VERSION if legacy else VERSION if version == VERSION else CONTINUOUS_SPEED_VERSION
    return supplied, legacy


def _merge_config_fields(target, supplied, prefix=""):
    """Merge the already-owned input copy into defaults and reject unknown fields with their full path."""
    if not isinstance(supplied, dict):
        raise ValueError(f"{prefix} must be an object")
    for key, value in supplied.items():
        if key not in target:
            raise ValueError(f"Unknown configuration field: {prefix}{key}")
        if isinstance(target[key], dict):
            _merge_config_fields(target[key], value, prefix + key + ".")
        else:
            # Normalization already isolated this input; do not deep-copy each leaf a second time.
            target[key] = value


def _limit_default_speeds(config, explicit):
    """Fit omitted cruise defaults below a stricter ceiling; never change explicit requested speeds."""
    limit = config["mission"]["velocity_limit_mps"]
    if type(limit) not in (int, float) or not math.isfinite(limit):
        return  # The normal ordered validation reports malformed limit values.
    for name in SPEED_COMMAND_NAMES:
        if name not in explicit:
            config["scripted"][name] = min(config["scripted"][name],
                                           snap_control_value(name, limit, direction="lower", scene=config["scene"]))


# ---- Ordered validation stages -----------------------------------------------------------------

def _validate_run_settings(config):
    """Check scene/policy selection, integer run limits and top-level boolean switches."""
    if config["scene"] not in ("simple", "group1"):
        raise ValueError("Choose one scene: simple or group1")
    if config["group1_scene_mode"] not in GROUP1_SCENE_MODES:
        raise ValueError(f"group1_scene_mode must be one of: {', '.join(GROUP1_SCENE_MODES)}")
    if type(config["solar_dynamics"]) is not bool:
        raise ValueError("solar_dynamics must be a boolean")
    if config["solar_dynamics"] and (config["scene"] != "group1" or config["group1_scene_mode"] != "solar"):
        raise ValueError("Orbital dynamics is available only in the Solar scene")
    get_policy(config["controller"])
    for name, minimum, maximum in RUN_INTEGER_RANGES:
        config[name] = _validate_number(config[name], minimum, maximum, name, integer=True)
    for name in ("continuous", "stream", "u2_handoff", "region_history_enabled", "stop_on_coverage_target"):
        if type(config[name]) is not bool:
            raise ValueError(f"{name} must be boolean")
    if config["inspection_target"] in ("mirror", "sunshield"):
        # A specific old region has an unambiguous replacement. The new threshold is explicit in saved config.
        if config["segment_planning_mode"] != "sequential" or config["segment_completion_rule"] != "per_region":
            raise ValueError("Regional global/aggregate tasks are retired")
        config.update(inspection_mode="segment_total_nbv", segment_regions=[config["inspection_target"]],
                      segment_planning_mode="sequential", segment_completion_rule="per_region",
                      inspection_target="whole", survey_mode="directional")
    if config["survey_mode"] == "regions":
        raise ValueError("The two-region planner is retired; choose Total NBV with survey_mode=directional "
                         "or Segment NBV with explicit segment_regions")
    if config["survey_mode"] not in ("directional", "regions"):
        raise ValueError("survey_mode must be directional or regions")
    if config["inspection_target"] not in ("whole", "mirror", "sunshield"):
        raise ValueError("inspection_target must be whole, mirror or sunshield")
    if config["inspection_target"] != "whole":
        if config["scene"] != "group1" or config["controller"] != "scripted":
            raise ValueError("Regional inspection currently requires Scripted with a Group 1 scene")
        if config["survey_mode"] != "regions":
            raise ValueError("Regional inspection requires survey_mode=regions")
    if config["inspection_mode"] not in ("total_nbv", "segment_total_nbv"):
        raise ValueError("Choose Total NBV or Segment NBV")
    if config["region_history_enabled"] and (config["scene"] != "group1" or config["group1_scene_mode"] == "roman"
                                             or config["controller"] not in ("scripted", "bc")):
        raise ValueError("Regional history requires Scripted or BC with the JWST or Solar scene")
    if config["inspection_mode"] == "segment_total_nbv":
        if config["inspection_task_semantics"] != "fresh_region_visit_v1":
            raise ValueError("New flights require inspection_task_semantics=fresh_region_visit_v1")
        task = SegmentTask(tuple(config["segment_regions"]) if isinstance(config["segment_regions"], list)
                           else config["segment_regions"], config["segment_planning_mode"],
                           config["segment_completion_rule"], config["segment_coverage_target"])
        config["segment_regions"] = list(task.regions)
        # Structural only: a BC model's component capability is checked at launch (FlightTasks.start), because the
        # region checks that create it fly through run_autonomous.
        if (config["scene"] != "group1" or config["group1_scene_mode"] == "roman"
                or config["controller"] not in ("scripted", "bc")):
            raise ValueError("Segment NBV requires Scripted or BC with the JWST or Solar scene")
        if not config["continuous"]:
            raise ValueError("Segment NBV requires continuous inspection to Hover after completion")
        if config["survey_mode"] != "directional" or config["inspection_target"] != "whole":
            raise ValueError("Use segment_regions instead of the retired two-region selectors")


def _validate_close_up(config):
    """Check the C.4 section's types and ranges; the radius against keep-out and standoff is checked by the core."""
    section = config["close_up"]
    if not isinstance(section, dict):
        raise ValueError("close_up must be an object")
    section["trigger_step"] = _validate_number(section["trigger_step"], -1, 1440 * STEPS_PER_MINUTE,
                                               "close_up.trigger_step", integer=True)
    section["hold_steps"] = _validate_number(section["hold_steps"], 1, 1440 * STEPS_PER_MINUTE,
                                             "close_up.hold_steps", integer=True)
    radius = section["radius_m"]
    if isinstance(radius, bool) or not isinstance(radius, (int, float)) or not math.isfinite(radius) or radius < 0:
        raise ValueError("close_up.radius_m must be 0 (midway) or a positive distance in metres")
    section["radius_m"] = float(radius)
    for key, low, label in (("fuel_margin", 1.0, "at least 1"), ("min_speed_mps", 0.0, "positive")):
        value = section.setdefault(key, {"fuel_margin": 2.0, "min_speed_mps": 0.01}[key])
        if (isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value)
                or value < low or (low == 0.0 and value == 0)):
            raise ValueError(f"close_up.{key} must be a finite number, {label}")
        section[key] = float(value)
    direction = section["direction_xyz"]
    if direction is not None:
        if (not isinstance(direction, (list, tuple)) or len(direction) != 3
                or not all(isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v) for v in direction)
                or not any(direction)):
            raise ValueError("close_up.direction_xyz must be null or three finite numbers, not all zero")
        section["direction_xyz"] = [float(v) for v in direction]


def _validate_stop_on_target(config):
    """The stop on the coverage target ends only whole-target Total NBV success, never a scheduled close-up (C.4)."""
    if not config["stop_on_coverage_target"]:
        return
    if config["inspection_mode"] != "total_nbv":
        raise ValueError("stop_on_coverage_target requires Total NBV; Segment NBV success is regional")
    if config["inspection_target"] != "whole":
        raise ValueError("stop_on_coverage_target requires inspection_target=whole")
    if config["close_up"]["trigger_step"] >= 0:
        raise ValueError("stop_on_coverage_target cannot be combined with a scheduled close-up (close_up.trigger_step); "
                         "the close-up never returns to inspection")


def _validate_parameter_sections(config, *, legacy):
    """Validate shared and policy-owned ranges, retaining inactive fields and legacy overrides."""
    mission_ranges = {**MISSION_RANGES, **LEGACY_MISSION_RANGES} if legacy else dict(MISSION_RANGES)
    if not legacy and config["scene"] == "group1":
        profile = motion_profiles()["group1"]
        mission_ranges["max_thrust_n"] = (profile["thrust_min_n"], profile["thrust_max_n"])
        mission_ranges["max_torque_nm"] = (profile["torque_min_nm"], profile["torque_max_nm"])
    scripted_ranges = {**SCRIPTED_RANGES, **(LEGACY_SCRIPTED_RANGES if legacy else {})}
    sections = {"mission": mission_ranges, "scripted": scripted_ranges, "reward": REWARD_RANGES}
    current = config["schema"] == VERSION
    if current:
        for key, (section, *_rest) in CONTROL_PARAMETERS.items():
            sections[section][key] = control_range(key, scene=config["scene"])
    for section, ranges in sections.items():
        for key, (minimum, maximum) in ranges.items():
            config[section][key] = _validate_number(config[section][key], minimum, maximum, f"{section}.{key}")
            if not legacy and key in CONTROL_GRIDS:
                value = config[section][key]
                scene = config["scene"] if current else "simple"
                if not math.isclose(value, snap_control_value(key, value, scene=scene), rel_tol=1e-10, abs_tol=1e-12):
                    raise ValueError(f"{section}.{key} must use increments of {control_grid(key, scene=scene)['step']}")
    if current:
        for key in SPEED_COMMAND_NAMES:
            if config["scripted"][key] > config["mission"]["velocity_limit_mps"] + 1e-12:
                raise ValueError(f"scripted.{key} must not exceed mission.velocity_limit_mps")


def _apply_linked_motion_settings(config):
    """Write torque/braking outputs using flight_math; do not duplicate physical formulas here."""
    mission = config["mission"]
    profile = motion_profiles()[config["scene"]]
    linked = compute_torque_and_braking(
        mission["max_thrust_n"], mission["velocity_limit_mps"], mission["angular_velocity_limit_radps"],
        mass_kg=profile["mass_kg"], inertia_kgm2=profile["inertia_kgm2"], torque_nm=mission["max_torque_nm"],
        delay_s=profile["delay_s"], braking_reserve=profile["braking_reserve"],
    )
    values = {path: linked[key] for path, key in SCRIPTED_LINKED_FIELDS.items()}
    values.update(FIXED_SCRIPTED_FIELDS)
    for path, value in values.items():
        section, field = path.split(".")
        config[section][field] = value


def _validate_capture_settings(config):
    """Validate capture switches, cadence, retention and image settings; disable capture when streaming is off."""
    capture = config["capture"]
    capture['option'] = capture_option(capture['option'])
    if capture['option'] == 'optionB' and config['u2_handoff']:
        raise ValueError('U2 handoff requires Option A; select A or both, or disable U2 handoff')
    for key in ("enabled", "archive", "semantic_gt"):
        if type(capture[key]) is not bool:
            raise ValueError(f"capture.{key} must be boolean")
    capture['semantic_gt'] = capture['option'] in {'optionB', 'both'}
    if capture["semantic_gt"] and (config["scene"] != "group1" or config["group1_scene_mode"] == "roman"):
        raise ValueError("Semantic GT currently requires the JWST or Solar scene")
    if not config["stream"]:
        capture["enabled"] = False
    capture["cadence_steps"] = _validate_number(capture["cadence_steps"], 1, 100, "capture cadence", integer=True)
    if capture["cadence_steps"] not in CADENCES:
        raise ValueError("Capture cadence must be 1, 10, 50 or 100 steps")
    for key, value in capture["keep_by_cadence"].items():
        capture["keep_by_cadence"][key] = _validate_number(value, 1, 5, "retention", integer=True)
    if not isinstance(capture["resolution"], list) or len(capture["resolution"]) != 2:
        raise ValueError("resolution must contain width and height")
    capture["resolution"] = [
        _validate_number(value, 64, 4096, "resolution", integer=True) for value in capture["resolution"]
    ]
    capture["pt_spp"] = _validate_number(capture["pt_spp"], 1, 2048, "pt_spp", integer=True)
    validate_capture_fields(capture)
    # A profile's exposure is calibrated for one target; the capture re-checks the composed stage itself.
    validate_profile_scene(capture["render_profile"], config["scene"], config["group1_scene_mode"])


def _validate_asset_paths(config, *, check_files):
    """Check path text, delegate model requirements and optionally require the external Factory directory."""
    capture = config["capture"]
    for section, key in ((config, "checkpoint"), (capture, "factory_root")):
        value = section[key]
        if not isinstance(value, str) or len(value) > 4096 or any(ord(character) < 32 for character in value):
            raise ValueError(f"Invalid {key}")
    capture["factory_root"] = canonical_group2_factory_root(capture["factory_root"])
    policy = load_policy_module(config["controller"], "isaac")
    config["checkpoint"] = policy.resolve_checkpoint(config["checkpoint"], check_files=check_files)
    if check_files and capture["enabled"] and config["scene"] != "simple":
        factory = Path(capture["factory_root"]).expanduser()
        if not capture["factory_root"] or not factory.is_dir():
            raise ValueError("Group 1 capture requires the readable external Factory directory")


def _validate_number(value, minimum, maximum, field, *, integer=False):
    """Reject booleans/non-finite values and enforce bounds before returning the required numeric type."""
    if isinstance(value, bool) or not isinstance(value, (float, int)) or not math.isfinite(value):
        raise ValueError(f"{field} must be a finite number")
    # HTML range controls round to 15 significant digits; snap only endpoint roundoff to exact limits.
    if not integer:
        if value < minimum and math.isclose(value, minimum, rel_tol=1e-12, abs_tol=1e-12):
            value = minimum
        elif value > maximum and math.isclose(value, maximum, rel_tol=1e-12, abs_tol=1e-12):
            value = maximum
    if not minimum <= value <= maximum or (integer and int(value) != value):
        raise ValueError(f"{field} must be {'an integer ' if integer else ''}between {minimum} and {maximum}")
    return int(value) if integer else float(value)
