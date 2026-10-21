"""Deterministic viewpoint-guided BC rows and the frozen pre-guidance (inputs v1 / frame v2) golden data.

golden_v2_frames.npz was written once by capture_golden_v2.py run against commit d36a37b, before the v3 change
(its docstring gives the regeneration recipe): frames and actions of a seeded v2 network on mixed-phase Total rows
of two missions, plus relabelled copies and feedback-probe results on Total cruise rows. Nothing here represents
native flight evidence.
"""
from pathlib import Path
import json
import sys

import numpy as np
import torch

from autonomous.behavior_cloning.expert_relabel import quaternion_product
from autonomous.behavior_cloning.p2_dataset import upgrade_v1_inputs
from autonomous.controllers.guided_scripted_controller import GuidedScriptedFlightController
from autonomous.environment.definitions import FreeFlyerConfig, MissionPhase

GOLDEN = Path(__file__).with_name("golden_v2_frames.npz")
GOLDEN_KEYS = ("observation", "navigation_goal", "pointing_direction", "flight_phase", "orbit_normal",
               "hover_position_m")
# The two missions the golden data was recorded with (FreeFlyerConfig defaults and the published-body mission).
GOLDEN_MISSIONS = {
    "simple": FreeFlyerConfig(),
    "tensor": FreeFlyerConfig(mass_kg=162.098477, inertia_kgm2=70.69, max_thrust_n=5.95, max_torque_nm=7.15,
                              inertia_tensor_body_kgm2=((70.69, 0.0, 0.0), (0.0, 47.78, 0.0), (0.0, 0.0, 28.39)),
                              camera_up_axis_body="z", keepout_m=19.69, standoff_m=27.40, max_range_m=41.09,
                              velocity_limit_mps=0.67, angular_velocity_limit_radps=0.166),
}


# capture_golden_v2.py ran on win32 with torch 2.5.1; on that platform the frozen results must match bit for bit.
# Other torch builds round differently; near-zero attitude errors pass through a square root, so their differences
# reach about 1.3e-4 (measured with torch 2.10 on Linux). A layout or formula change moves values by orders of
# magnitude more than this tolerance.
GOLDEN_PLATFORM_EXACT = sys.platform == "win32" and torch.__version__.split("+")[0] == "2.5.1"
GOLDEN_TOLERANCE = 1e-3


def assert_golden(actual, expected):
    """Compare with a frozen result: exact on the capture platform, within GOLDEN_TOLERANCE elsewhere."""
    expected = torch.as_tensor(expected)
    if GOLDEN_PLATFORM_EXACT:
        assert torch.equal(actual, expected)
    else:
        torch.testing.assert_close(actual, expected, rtol=GOLDEN_TOLERANCE, atol=GOLDEN_TOLERANCE)


def assert_golden_tree(actual, expected, path="result"):
    """assert_golden for nested JSON results (dicts, lists, numbers, strings, booleans)."""
    if isinstance(expected, dict):
        assert isinstance(actual, dict) and set(actual) == set(expected), path
        for key in expected:
            assert_golden_tree(actual[key], expected[key], f"{path}.{key}")
    elif isinstance(expected, list):
        assert isinstance(actual, list) and len(actual) == len(expected), path
        for index, (a, e) in enumerate(zip(actual, expected)):
            assert_golden_tree(a, e, f"{path}[{index}]")
    elif isinstance(expected, float) and not GOLDEN_PLATFORM_EXACT:
        assert abs(actual - expected) <= GOLDEN_TOLERANCE * (1 + abs(expected)), f"{path}: {actual} != {expected}"
    else:
        assert actual == expected, f"{path}: {actual!r} != {expected!r}"


def golden():
    """The frozen arrays (an NpzFile); JSON entries are 0-d string arrays, see golden_json."""
    return np.load(GOLDEN, allow_pickle=False)


def golden_json(data, key):
    return json.loads(str(data[key]))


def golden_inputs(data, name):
    """Controller inputs of one golden mission's mixed-phase rows (no viewpoint keys: Total rows)."""
    return {key: torch.from_numpy(data[f"{name}__in__{key}"]) for key in GOLDEN_KEYS}


def golden_weights(data, name):
    prefix = f"{name}__weight__"
    return {key[len(prefix):]: torch.from_numpy(data[key]) for key in data.files if key.startswith(prefix)}


def golden_cruise_rows(data):
    """The golden Total cruise rows upgraded to the current stored-input layout, with their teacher actions."""
    return torch.from_numpy(upgrade_v1_inputs(data["cruise__packed"])), torch.from_numpy(data["cruise__actions"])


def braking_speed(mission, policy, arc_m):
    """The Segment/Guided cruise speed along the tangent: min(0.7 b(s), k_r s, cruise) for a remaining arc s."""
    acceleration = mission.max_thrust_n * mission.braking_reserve / mission.mass_kg
    delay = mission.braking_delay_s
    envelope = torch.sqrt((acceleration * delay) ** 2 + 2.0 * acceleration * arc_m) - acceleration * delay
    return torch.minimum(0.7 * envelope, policy.radial_gain_per_s * arc_m).clamp(max=policy.orbit_speed_mps)


def viewpoint_states(mission, policy, count, *, seed=0, arc_deg=(1.5, 8.0), target_deg=2.0,
                     phase=MissionPhase.INSPECT, position_jitter_m=0.03, velocity_jitter_mps=0.004):
    """Unsaturated regional rows near the standoff sphere, labelled by the memoryless guided teacher.

    The goal lies ``arc_deg`` along a random great circle from the current direction, the velocity follows the
    teacher's braking speed for that arc, and the valid target attitude is the current attitude turned by up to
    ``target_deg`` about a random world axis (roll included). Returns (inputs with the three viewpoint keys,
    teacher commands).
    """
    generator = torch.Generator().manual_seed(seed)
    radial = torch.randn(count, 3, generator=generator)
    radial = radial / radial.norm(dim=1, keepdim=True)
    range_m = mission.standoff_m + (torch.rand(count, 1, generator=generator) * 2 - 1) * position_jitter_m
    position = radial * range_m
    forward = -radial
    cross = torch.linalg.cross(torch.tensor([[-1.0, 0.0, 0.0]]).expand(count, -1), forward, dim=1)
    current = torch.cat((cross, 1 - forward[:, 0:1]), dim=1)
    current = current / current.norm(dim=1, keepdim=True)
    side = torch.linalg.cross(radial, torch.randn(count, 3, generator=generator), dim=1)
    side = side / side.norm(dim=1, keepdim=True)
    arc = torch.deg2rad(torch.empty(count, 1).uniform_(*arc_deg, generator=generator))
    goal = radial * torch.cos(arc) + side * torch.sin(arc)
    speed = braking_speed(mission, policy, arc * mission.standoff_m)
    velocity = (side * speed if phase == MissionPhase.INSPECT else torch.zeros(count, 3))
    velocity = velocity + torch.randn(count, 3, generator=generator) * velocity_jitter_mps
    axis = torch.randn(count, 3, generator=generator)
    axis = axis / axis.norm(dim=1, keepdim=True)
    half = torch.deg2rad(torch.rand(count, 1, generator=generator) * target_deg) / 2
    target = quaternion_product(torch.cat((axis * torch.sin(half), torch.cos(half)), dim=1), current)
    target = target * torch.where(target[:, 3:4] < 0, -1.0, 1.0)
    angular = torch.randn(count, 3, generator=generator) * 0.01 * mission.angular_velocity_limit_radps
    observation = torch.zeros(count, 18)
    observation[:, 0:3] = position / mission.max_range_m
    observation[:, 3:7] = current * torch.where(current[:, 3:4] < 0, -1.0, 1.0)
    observation[:, 7:10] = velocity / mission.velocity_limit_mps
    observation[:, 10:13] = angular / mission.angular_velocity_limit_radps
    observation[:, 13] = (range_m[:, 0] - mission.standoff_m) / mission.standoff_m
    observation[:, 16] = range_m[:, 0] / mission.max_range_m
    inputs = {"observation": observation, "navigation_goal": goal, "pointing_direction": forward,
              "inspection_enabled": torch.full((count,), phase == MissionPhase.INSPECT),
              "flight_phase": torch.full((count,), int(phase)),
              "orbit_normal": torch.tensor([[0.0, 0.0, 1.0]]).expand(count, -1),
              "hover_position_m": (position + torch.randn(count, 3, generator=generator) * 0.05
                                   if phase == MissionPhase.HOVER else torch.zeros(count, 3)),
              "region_mode": torch.ones(count, dtype=torch.bool),
              "target_attitude_valid": torch.ones(count, dtype=torch.bool), "target_attitude": target}
    teacher = GuidedScriptedFlightController(mission, policy)
    teacher.reset()
    return inputs, teacher.act(**inputs)


def total_keys(inputs):
    """The same rows with explicit Total guidance (no region, no target attitude, identity quaternion)."""
    count = len(inputs["observation"])
    return {**inputs, "region_mode": torch.zeros(count, dtype=torch.bool),
            "target_attitude_valid": torch.zeros(count, dtype=torch.bool),
            "target_attitude": torch.tensor([[0.0, 0.0, 0.0, 1.0]]).expand(count, -1).clone()}


def without_guidance(inputs):
    """Controller inputs with the three viewpoint keys removed (the plain Scripted call form)."""
    return {key: value for key, value in inputs.items()
            if key not in ("region_mode", "target_attitude_valid", "target_attitude")}
