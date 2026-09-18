"""Build and validate Dashboard configuration, then adapt it to the existing launcher.

This module owns the JSON contract and UI ranges. Core dataclasses and flight_math
remain responsible for physical parameters and formulas; no flight decisions live here.
"""
from __future__ import annotations

from copy import deepcopy
from dataclasses import asdict, replace
import json
import math
from pathlib import Path

from autonomous.environment.definitions import MANEUVER_NAMES, FreeFlyerConfig, RewardWeights, ScriptedControllerConfig
from autonomous.environment.flight_math import compute_torque_and_braking
from interface.policy_registry import DEFAULT_POLICY, POLICIES, get_policy, load_policy_module


# ---- Schema versions, UI defaults and accepted ranges ------------------------------------------

VERSION = "jwst-run-config-v3"
STEP_VERSION = "jwst-run-config-v2"
LEGACY_VERSION = "jwst-run-config-v1"
STEPS_PER_MINUTE = round(60 / FreeFlyerConfig().dt_s)
DEFAULT_RENDER_STRIDE = 4
DEFAULT_SPEED_LIMIT_MPS = 0.8
DEFAULT_ANGULAR_SPEED_RADPS = math.radians(10)
CADENCES = (1, 10, 50, 100)
POLICY_FORMS = tuple(load_policy_module(policy.name, "dashboard") for policy in POLICIES if policy.available)

# Historical files retain their original speed ranges and independent control settings.
LEGACY_MISSION_RANGES = {
    "velocity_limit_mps": (0.1, 2), "angular_velocity_limit_radps": (math.pi / 180, math.pi / 6),
}
MISSION_RANGES = {
    "coverage_half_angle_deg": (20, 60), "nbv_travel_weight": (0, 0.10),
    "nbv_goal_tolerance_deg": (2, 8),
    "velocity_limit_mps": (0.5, 1), "angular_velocity_limit_radps": (math.radians(5), math.radians(20)),
    "max_thrust_n": (0.5, 1), "max_torque_nm": (0.05, 0.1),
}
REWARD_RANGES = {
    "coverage": (0, 20), "standoff": (0, 2), "effort": (0, 0.2),
    "attitude_effort": (0, 2), "safety": (0, 100), "speed": (0, 2),
    **{f"{name}_{outcome}": bounds for name in MANEUVER_NAMES
       for outcome, bounds in (("failure", (-50, 0)), ("success", (0, 50)))},
}
RUN_INTEGER_RANGES = (
    ("episode_length_steps", 1, 1440 * STEPS_PER_MINUTE), ("episodes", 1, 100),
    ("seed", 0, 2147483647), ("display_speed", 1, 100), ("wall_time_minutes", 1, 480),
)


# ---- Public configuration lifecycle ------------------------------------------------------------

def defaults(*, legacy=False):
    """Return an independent JSON-ready configuration, with v3 motion fields linked by core formulas."""
    config = _build_default_config(legacy=legacy)
    if not legacy:
        _apply_linked_motion_settings(config)
    return config


def validate_config(raw, *, check_files=False):
    """Resolve defaults/legacy fields and validate the complete contract without mutating caller input."""
    supplied, legacy = _normalize_config_input(raw)
    config = _build_default_config(legacy=legacy)
    _merge_config_fields(config, supplied)

    # Explicit five-weight reward sections retain their scoring, including partial saved sections.
    # Omitting the entire reward section still uses the fresh default attitude-effort weight.
    if isinstance(supplied.get("reward"), dict) and "attitude_effort" not in supplied["reward"]:
        config["reward"]["attitude_effort"] = 0.0

    _validate_run_settings(config)
    _validate_parameter_sections(config, legacy=legacy)
    if not legacy:
        # Recompute after supplied values pass validation, even when their derived fields are stale.
        _apply_linked_motion_settings(config)
    _validate_capture_settings(config)
    _validate_asset_paths(config, check_files=check_files)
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


def load_config(path):
    """Read one UTF-8 JSON file and validate its contents without checking workstation asset existence."""
    return validate_config(json.loads(Path(path).read_text(encoding="utf-8")))


def mission_config(base, config):
    """Build a core configuration from validated UI fields while preserving unspecified base parameters."""
    # PPO's explicit maneuvers use default Scripted settings, not its inactive Dashboard form.
    controller = (
        ScriptedControllerConfig(**config["scripted"])
        if config["controller"] == "scripted" else ScriptedControllerConfig()
    )
    speed_limit = config["mission"].get("velocity_limit_mps", base.velocity_limit_mps)
    cruise_speed = min(controller.orbit_speed_mps, controller.safety_speed_fraction * speed_limit)
    return replace(
        base, **config["mission"], continuous_inspection=config["continuous"],
        coverage_target=0.95,
        episode_length_steps=config["episode_length_steps"],
        reward_weights=RewardWeights(**config["reward"]),
        maneuver_cruise_speed_mps=cruise_speed,
    )


def apply_to_args(args):
    """Apply a run-config over overlapping CLI options; leave arguments untouched when no file is supplied."""
    path = getattr(args, "run_config", "")
    if not path:
        return None
    config = load_config(path)

    # Flight selection and episode controls override manually supplied launcher values.
    args.scene_source = config["scene"]
    args.controller = config["controller"]
    args.checkpoint = config["checkpoint"]
    args.episodes = config["episodes"]
    args.seed = config["seed"]
    args.max_steps = config["episode_length_steps"]
    args.display_speed = config["display_speed"]
    args.abort_every = 0
    args.require_green = False

    # Capture options remain transport settings; core state and policy are configured elsewhere.
    capture = config["capture"]
    args.group2_factory_root = capture["factory_root"] if capture["enabled"] and config["scene"] == "group1" else ""
    args.group2_capture_every = capture["cadence_steps"]
    args.group2_keep_episodes = capture["keep_by_cadence"][str(capture["cadence_steps"])]
    args.group2_resolution = capture["resolution"]
    args.group2_pt_spp = capture["pt_spp"]
    args.resolved_run_config = config
    return config


# ---- Base configuration, input normalization and field merge -----------------------------------


def _build_default_config(*, legacy):
    """Build an owned base configuration; callers link motion fields only after their inputs are final."""
    mission = asdict(FreeFlyerConfig())
    if not legacy:
        mission.update(
            velocity_limit_mps=DEFAULT_SPEED_LIMIT_MPS,
            angular_velocity_limit_radps=DEFAULT_ANGULAR_SPEED_RADPS,
        )
    config = {
        "schema": STEP_VERSION if legacy else VERSION,
        "scene": "group1", "controller": DEFAULT_POLICY, "checkpoint": "",
        "episode_length_steps": 6000, "episodes": 1, "seed": 20260904, "continuous": True,
        "display_speed": DEFAULT_RENDER_STRIDE,
        "mission": {key: mission[key] for key in MISSION_RANGES},
        "reward": asdict(RewardWeights()),
        "capture": {
            "enabled": True, "archive": True, "cadence_steps": 100,
            "keep_by_cadence": {"1": 1, "10": 3, "50": 3, "100": 5},
            "factory_root": "", "resolution": [1920, 1080], "pt_spp": 128,
        },
        "stream": True, "wall_time_minutes": 60,
    }
    # Retain inactive policy fields so saved v1/v2/v3 configs and switching forms remain lossless.
    for form in POLICY_FORMS:
        if hasattr(form, "default_config"):
            config.update(form.default_config())
    return config


def _normalize_config_input(raw) -> tuple[dict, bool]:
    """Copy the input once, remove retired scheduling fields and upgrade minutes to exact control steps."""
    if not isinstance(raw, dict):
        raise ValueError("Configuration must be an object")
    supplied = deepcopy(raw)
    # Every new run owns one selected scene; the historical parallel flag has no scheduling effect.
    if "parallel" in supplied and type(supplied.pop("parallel")) is not bool:
        raise ValueError("parallel must be boolean in an older configuration")
    version = supplied.get("schema", VERSION)
    if version not in (VERSION, STEP_VERSION, LEGACY_VERSION):
        raise ValueError("Unsupported schema")
    legacy = version != VERSION
    if "duration_minutes" in supplied:
        minutes = _validate_number(supplied.pop("duration_minutes"), 10, 1440, "duration_minutes", integer=True)
        legacy_steps = minutes * STEPS_PER_MINUTE
        if "episode_length_steps" in supplied and supplied["episode_length_steps"] != legacy_steps:
            raise ValueError("Conflicting episode_length_steps and duration_minutes")
        supplied.setdefault("episode_length_steps", legacy_steps)
    supplied["schema"] = STEP_VERSION if legacy else VERSION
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


# ---- Ordered validation stages -----------------------------------------------------------------

def _validate_run_settings(config):
    """Check scene/policy selection, integer run limits and top-level boolean switches."""
    if config["scene"] not in ("simple", "group1"):
        raise ValueError("Choose one scene: simple or group1")
    get_policy(config["controller"])
    for name, minimum, maximum in RUN_INTEGER_RANGES:
        config[name] = _validate_number(config[name], minimum, maximum, name, integer=True)
    for name in ("continuous", "stream"):
        if type(config[name]) is not bool:
            raise ValueError(f"{name} must be boolean")


def _validate_parameter_sections(config, *, legacy):
    """Validate shared and policy-owned ranges, retaining inactive fields and legacy overrides."""
    mission_ranges = {**MISSION_RANGES, **LEGACY_MISSION_RANGES} if legacy else MISSION_RANGES
    sections = {"mission": mission_ranges}
    for form in POLICY_FORMS:
        for section, ranges in getattr(form, "PARAMETER_RANGES", {}).items():
            overrides = getattr(form, "LEGACY_RANGES", {}).get(section, {}) if legacy else {}
            sections[section] = {**ranges, **overrides}
    sections["reward"] = REWARD_RANGES
    for section, ranges in sections.items():
        for key, (minimum, maximum) in ranges.items():
            config[section][key] = _validate_number(config[section][key], minimum, maximum, f"{section}.{key}")


def _apply_linked_motion_settings(config):
    """Write v3 torque/braking outputs using flight_math; do not duplicate physical formulas here."""
    mission = config["mission"]
    linked = compute_torque_and_braking(
        mission["max_thrust_n"], mission["velocity_limit_mps"], mission["angular_velocity_limit_radps"],
    )
    mission["max_torque_nm"] = linked["torque_nm"]
    for form in POLICY_FORMS:
        values = {path: linked[key] for path, key in getattr(form, "LINKED_FIELDS", {}).items()}
        values.update(getattr(form, "FIXED_LINKED_FIELDS", {}))
        for path, value in values.items():
            section, field = path.split(".")
            config[section][field] = value


def _validate_capture_settings(config):
    """Validate capture switches, cadence, retention and image settings; disable capture when streaming is off."""
    capture = config["capture"]
    for key in ("enabled", "archive"):
        if type(capture[key]) is not bool:
            raise ValueError(f"capture.{key} must be boolean")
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


def _validate_asset_paths(config, *, check_files):
    """Check path text, delegate model requirements and optionally require the external Factory directory."""
    capture = config["capture"]
    for section, key in ((config, "checkpoint"), (capture, "factory_root")):
        value = section[key]
        if not isinstance(value, str) or len(value) > 4096 or any(ord(character) < 32 for character in value):
            raise ValueError(f"Invalid {key}")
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
    if not minimum <= value <= maximum or (integer and int(value) != value):
        raise ValueError(f"{field} must be {'an integer ' if integer else ''}between {minimum} and {maximum}")
    return int(value) if integer else float(value)
