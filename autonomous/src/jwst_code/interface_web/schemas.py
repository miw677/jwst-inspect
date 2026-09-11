"""Validated dashboard configuration shared by HTTP and the existing CLI."""
from __future__ import annotations

from copy import deepcopy
from dataclasses import asdict, replace
import json
import math
from pathlib import Path

from autonomous.mission.definitions import FreeFlyerConfig, RewardWeights, ScriptedControllerConfig

VERSION = "jwst-run-config-v3"
STEP_VERSION = "jwst-run-config-v2"
LEGACY_VERSION = "jwst-run-config-v1"
STEPS_PER_MINUTE = round(60 / FreeFlyerConfig().dt_s)
DEFAULT_RENDER_STRIDE = 4
DEFAULT_SPEED_LIMIT_MPS = 0.8
DEFAULT_ANGULAR_SPEED_RADPS = math.radians(10)
CADENCES = (1, 10, 50, 100)
LEGACY_MISSION_RANGES = {
    "velocity_limit_mps": (.1, 2), "angular_velocity_limit_radps": (math.pi/180, math.pi/6),
}
LEGACY_SCRIPTED_RANGES = {
    "radial_gain_per_s": (.1, .7), "velocity_gain_per_s": (.3, 1.5),
    "attitude_gain_per_s2": (.3, 1.5), "angular_velocity_gain_per_s": (.6, 2.4),
    "approach_speed_mps": (.05, 1.8), "orbit_speed_mps": (.05, 1.8), "abort_speed_mps": (.05, 1.8),
}
MISSION_RANGES = {
    "coverage_half_angle_deg": (20, 60), "nbv_travel_weight": (0, .10),
    "nbv_goal_tolerance_deg": (2, 8),
    "velocity_limit_mps": (.5, 1), "angular_velocity_limit_radps": (math.radians(5), math.radians(20)),
    "max_thrust_n": (.5, 1), "max_torque_nm": (.05, .1),
}
SCRIPTED_RANGES = {
    **LEGACY_SCRIPTED_RANGES,
    "approach_speed_mps": (.5, 1), "orbit_speed_mps": (.5, 1), "abort_speed_mps": (.5, 1),
    "braking_distance_m": (.1, 100), "safety_speed_fraction": (0.01, 1),
}
DELAY_ALLOWANCE_M = .1


def motion_parameters(thrust_n, speed_mps, angular_speed_radps=DEFAULT_ANGULAR_SPEED_RADPS):
    """Derived run settings for the current 12 kg Inspector, not a flight guarantee.

    The fixed 0.1 m covers one delayed 0.1 s command at at most 1 m/s.
    Braking distance is measured before desired standoff, not from the target.
    The existing progressive velocity controller still determines actual stopping.
    """
    torque = round(thrust_n * .1, 10)
    physical = FreeFlyerConfig(max_torque_nm=torque,
                               angular_velocity_limit_radps=angular_speed_radps)
    return {
        "torque_nm": torque,
        "braking_angle_rad": physical.angular_braking_angle_rad,
        "braking_distance_m": FreeFlyerConfig().mass_kg * speed_mps**2 / (2 * thrust_n) + DELAY_ALLOWANCE_M,
    }
REWARD_RANGES = {"coverage": (0, 20), "standoff": (0, 2), "effort": (0, .2),
                 "attitude_effort": (0, 2), "safety": (0, 100), "speed": (0, 2)}


def defaults(*, legacy=False):
    mission, scripted = asdict(FreeFlyerConfig()), asdict(ScriptedControllerConfig())
    if not legacy:
        mission.update(velocity_limit_mps=DEFAULT_SPEED_LIMIT_MPS,
                       angular_velocity_limit_radps=DEFAULT_ANGULAR_SPEED_RADPS)
    result = {"schema": STEP_VERSION if legacy else VERSION, "scene": "group1", "controller": "scripted", "checkpoint": "",
            "episode_length_steps": 6000, "episodes": 1, "seed": 20260904, "continuous": True,
            "display_speed": DEFAULT_RENDER_STRIDE, "mission": {k: mission[k] for k in MISSION_RANGES},
            "scripted": {k: scripted[k] for k in SCRIPTED_RANGES}, "reward": asdict(RewardWeights()),
            "capture": {"enabled": True, "archive": True, "cadence_steps": 10,
                        "keep_by_cadence": {"1": 1, "10": 3, "50": 3, "100": 5},
                        "factory_root": "", "resolution": [1920, 1080], "pt_spp": 128},
            "stream": True, "wall_time_minutes": 60}
    if not legacy:
        linked = motion_parameters(mission["max_thrust_n"], mission["velocity_limit_mps"],
                                   mission["angular_velocity_limit_radps"])
        result["mission"]["max_torque_nm"] = linked["torque_nm"]
        result["scripted"].update(braking_distance_m=linked["braking_distance_m"], safety_speed_fraction=1.0)
    return result


def _number(value, lo, hi, name, integer=False):
    if isinstance(value, bool) or not isinstance(value, (float, int)) or not math.isfinite(value):
        raise ValueError(f"{name} must be a finite number")
    if not lo <= value <= hi or (integer and int(value) != value):
        raise ValueError(f"{name} must be {'an integer ' if integer else ''}between {lo} and {hi}")
    return int(value) if integer else float(value)


def validate_config(raw, *, check_files=False):
    if not isinstance(raw, dict):
        raise ValueError("Configuration must be an object")
    raw = deepcopy(raw)
    # Older single-worker configs contain this scheduling field. It has no
    # effect now: every new run owns exactly one selected scene.
    if "parallel" in raw and type(raw.pop("parallel")) is not bool:
        raise ValueError("parallel must be boolean in an older configuration")
    version = raw.get("schema", VERSION)
    if version not in (VERSION, STEP_VERSION, LEGACY_VERSION):
        raise ValueError("Unsupported schema")
    legacy = version != VERSION
    # Upgrade saved minute-based configs without rounding away control steps.
    if "duration_minutes" in raw:
        minutes = _number(raw.pop("duration_minutes"), 10, 1440, "duration_minutes", True)
        legacy_steps = minutes * STEPS_PER_MINUTE
        if "episode_length_steps" in raw and raw["episode_length_steps"] != legacy_steps:
            raise ValueError("Conflicting episode_length_steps and duration_minutes")
        raw.setdefault("episode_length_steps", legacy_steps)
    raw["schema"] = STEP_VERSION if legacy else VERSION
    result = defaults(legacy=legacy)
    def merge(target, supplied, prefix=""):
        if not isinstance(supplied, dict):
            raise ValueError(f"{prefix} must be an object")
        for key, value in supplied.items():
            if key not in target:
                raise ValueError(f"Unknown configuration field: {prefix}{key}")
            if isinstance(target[key], dict):
                merge(target[key], value, prefix+key+".")
            else:
                target[key] = deepcopy(value)
    merge(result, raw)
    # Existing v1 configurations contain five reward weights. Preserve their
    # scoring when replayed; fresh defaults/UI requests include the sixth key.
    if isinstance(raw.get("reward"), dict) and "attitude_effort" not in raw["reward"]:
        result["reward"]["attitude_effort"] = 0.0
    if result["scene"] not in ("simple", "group1"):
        raise ValueError("Choose one scene: simple or group1")
    if result["controller"] not in ("scripted", "ppo"):
        raise ValueError("BC is unavailable: no compatible BC controller/checkpoint has been delivered")
    for name, lo, hi in (("episode_length_steps", 1, 1440 * STEPS_PER_MINUTE), ("episodes", 1, 100),
                         ("seed", 0, 2147483647), ("display_speed", 1, 100), ("wall_time_minutes", 1, 480)):
        result[name] = _number(result[name], lo, hi, name, integer=True)
    for name in ("continuous", "stream"):
        if type(result[name]) is not bool:
            raise ValueError(f"{name} must be boolean")
    mission_ranges = {**MISSION_RANGES, **LEGACY_MISSION_RANGES} if legacy else MISSION_RANGES
    scripted_ranges = {**SCRIPTED_RANGES, **LEGACY_SCRIPTED_RANGES} if legacy else SCRIPTED_RANGES
    for section, ranges in (("mission", mission_ranges), ("scripted", scripted_ranges), ("reward", REWARD_RANGES)):
        for key, (lo, hi) in ranges.items():
            result[section][key] = _number(result[section][key], lo, hi, f"{section}.{key}")
    if not legacy:
        linked = motion_parameters(result["mission"]["max_thrust_n"], result["mission"]["velocity_limit_mps"],
                                   result["mission"]["angular_velocity_limit_radps"])
        # These are linked outputs, recomputed even if a client supplies stale values.
        result["mission"]["max_torque_nm"] = linked["torque_nm"]
        result["scripted"].update(braking_distance_m=linked["braking_distance_m"], safety_speed_fraction=1.0)
    cap = result["capture"]
    for key in ("enabled", "archive"):
        if type(cap[key]) is not bool:
            raise ValueError(f"capture.{key} must be boolean")
    if not result["stream"]:
        cap["enabled"] = False
    cap["cadence_steps"] = _number(cap["cadence_steps"], 1, 100, "capture cadence", True)
    if cap["cadence_steps"] not in CADENCES:
        raise ValueError("Capture cadence must be 1, 10, 50 or 100 steps")
    for key, value in cap["keep_by_cadence"].items():
        cap["keep_by_cadence"][key] = _number(value, 1, 5, "retention", True)
    if not isinstance(cap["resolution"], list) or len(cap["resolution"]) != 2:
        raise ValueError("resolution must contain width and height")
    cap["resolution"] = [_number(v, 64, 4096, "resolution", True) for v in cap["resolution"]]
    cap["pt_spp"] = _number(cap["pt_spp"], 1, 2048, "pt_spp", True)
    for obj, key in ((result, "checkpoint"), (cap, "factory_root")):
        if not isinstance(obj[key], str) or len(obj[key]) > 4096 or any(ord(c) < 32 for c in obj[key]):
            raise ValueError(f"Invalid {key}")
    if result["controller"] == "ppo":
        if not result["checkpoint"].strip():
            raise ValueError("PPO requires a checkpoint with matching params/agent.yaml")
        if check_files:
            from autonomous.controllers.ppo_controller import checkpoint_files
            result["checkpoint"] = str(checkpoint_files(result["checkpoint"])[0])
    elif result["checkpoint"]:
        raise ValueError("Checkpoint is only used with PPO")
    if check_files and cap["enabled"] and result["scene"] != "simple":
        factory = Path(cap["factory_root"]).expanduser()
        if not cap["factory_root"] or not factory.is_dir():
            raise ValueError("Group 1 capture requires the readable external Factory directory")
    return result


def load_config(path):
    return validate_config(json.loads(Path(path).read_text(encoding="utf-8")))


def mission_config(base, config):
    return replace(base, **config["mission"], continuous_inspection=config["continuous"],
                   coverage_target=1.0 if config["continuous"] else base.coverage_target,
                   episode_length_steps=config["episode_length_steps"],
                   reward_weights=RewardWeights(**config["reward"]))


def apply_to_args(args):
    """A run-config is authoritative over overlapping launcher CLI options."""
    path = getattr(args, "run_config", "")
    if not path:
        return None
    config = load_config(path)
    args.scene_source, args.controller, args.checkpoint = config["scene"], config["controller"], config["checkpoint"]
    args.episodes, args.seed = config["episodes"], config["seed"]
    args.max_steps, args.display_speed = config["episode_length_steps"], config["display_speed"]
    args.abort_every = 0
    args.require_green = False
    cap = config["capture"]
    args.group2_factory_root = cap["factory_root"] if cap["enabled"] and config["scene"] == "group1" else ""
    args.group2_capture_every = cap["cadence_steps"]
    args.group2_keep_episodes = cap["keep_by_cadence"][str(cap["cadence_steps"])]
    args.group2_resolution, args.group2_pt_spp = cap["resolution"], cap["pt_spp"]
    args.resolved_run_config = config
    return config
