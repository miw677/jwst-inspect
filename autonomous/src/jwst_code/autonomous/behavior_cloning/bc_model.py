"""Define the BC input contract, the derived state/error feature frame and the small numerical-state MLP.

Read in order: contracts and constants, the mission rebuilt from a stored contract, the stateless FeatureEncoder
(pack the policy inputs, derive the feature frame), the network, then checkpoint IO.

The planner inside the environment decides where to fly and where to look; it hands every controller the same
public guidance each control step. The policy learns only how to fly there: the encoder consumes the current
observation and that guidance, never the engine, a teacher's private memory or the policy's own earlier
commands, so the same checkpoint serves whichever planner supplies the targets.

Stored inputs v2 add the viewpoint guidance (region mode, target-attitude flag, target body quaternion); rows
without it are Total rows, and v1 rows (38 values) are upgraded to Total rows on load. Frame v3 appends the
regional braking and target-attitude columns after the 53 v2 columns, whose expressions are unchanged on Total
rows: a v2 checkpoint (FRAME_LAYOUTS) reads the first 53 columns of the same frame and refuses guided rows.
"""
from __future__ import annotations

from dataclasses import asdict, replace
import hashlib
from itertools import accumulate
import json
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

from autonomous.environment.definitions import (
    ACTION_SIZE, OBSERVATION_SIZE, OBS_ABORT_REQUESTED, OBS_ANGULAR_VELOCITY, OBS_LINEAR_VELOCITY,
    OBS_POSITION, OBS_QUATERNION, FreeFlyerConfig, MissionPhase,
)
from autonomous.environment.flight_math import rotate_vectors_xyzw
from autonomous.environment.task_rules import derive_config_from_scene_zones


# ========================================================================================================
# CONTRACTS
# ========================================================================================================
# Stored per control step: exactly what the policy saw. Datasets keep these, so the derived frame below can
# change without re-flying, and sensitivity probes can perturb raw quantities.
INPUT_SCHEMA = "jwst-bc-policy-inputs-v2"
INPUT_GROUPS = (("observation", OBSERVATION_SIZE), ("phase_one_hot", len(MissionPhase)), ("navigation_goal", 3),
                ("pointing_direction", 3), ("orbit_normal", 3), ("hover_error_normalized", 3),
                ("region_mode", 1),                # a viewpoint/region task is active (any phase)
                ("target_attitude_valid", 1),      # the attitude target below applies (Inspect/Hover of that task)
                ("target_attitude", 4))            # body-to-world XYZW, w >= 0; identity on rows without it
INPUT_SIZE = sum(size for _, size in INPUT_GROUPS)
IN_OBSERVATION = slice(0, OBSERVATION_SIZE)
IN_PHASE = slice(OBSERVATION_SIZE, OBSERVATION_SIZE + len(MissionPhase))
IN_NAVIGATION_GOAL = slice(IN_PHASE.stop, IN_PHASE.stop + 3)
IN_POINTING = slice(IN_NAVIGATION_GOAL.stop, IN_NAVIGATION_GOAL.stop + 3)
IN_ORBIT_NORMAL = slice(IN_POINTING.stop, IN_POINTING.stop + 3)
IN_HOVER_ERROR = slice(IN_ORBIT_NORMAL.stop, IN_ORBIT_NORMAL.stop + 3)
IN_REGION_MODE = slice(IN_HOVER_ERROR.stop, IN_HOVER_ERROR.stop + 1)
IN_TARGET_ATTITUDE_VALID = slice(IN_REGION_MODE.stop, IN_REGION_MODE.stop + 1)
IN_TARGET_ATTITUDE = slice(IN_TARGET_ATTITUDE_VALID.stop, IN_TARGET_ATTITUDE_VALID.stop + 4)
# Datasets recorded before viewpoint guidance stored the first 38 columns; their rows are Total rows, upgraded
# on load by appending this guidance (no region, no target attitude, identity quaternion).
V1_INPUT_SCHEMA, V1_INPUT_SIZE = "jwst-bc-policy-inputs-v1", IN_HOVER_ERROR.stop
TOTAL_GUIDANCE_INPUTS = (0.0, 0.0, 0.0, 0.0, 0.0, 1.0)

# Fed to the network: world-axis directions, errors and inertia-weighted terms, computed from the stored inputs
# and mission constants only (no teacher gains or speed targets). Absolute position, the raw quaternion and the
# coverage/speed/range observation columns are deliberately absent: the teacher never reads them and a network
# can only memorize the orbit through them. The v2 groups form the prefix of the v3 frame.
FEATURE_SCHEMA_V2 = "jwst-bc-state-error-v2"
FEATURE_GROUPS_V2 = (
    ("phase_one_hot", len(MissionPhase)),        # mission phase gates
    ("abort_flag", 1),                           # ground abort request
    ("radial_unit", 3),                          # outward unit vector, world axes
    ("standoff_error", 1),                       # (range - standoff) / tolerance
    ("abort_radius_error", 1),                   # (range - abort orbit radius) / tolerance
    ("escape_margin", 1),                        # (range - early-escape radius) / tolerance
    ("target_displacement", 3),                  # phase-selected displacement to the target point / tolerance
    ("target_distance", 1),                      # |target_displacement|
    ("braking_shape", 3),                        # braking-envelope speed shape along the displacement / limit
    ("cruise_tangent", 3),                       # unit tangent of the planner's goal (inspection, outer orbit)
    ("velocity", 3),                             # / velocity limit
    ("radial_speed", 1),                         # velocity . radial_unit / limit
    ("cruise_speed", 1),                         # velocity . cruise_tangent / limit
    # Total rows: tilt only. Roll about the boresight is deliberately not an input there: Scripted keeps a
    # camera-up reference as private memory and roll is unscored, so a BC policy damps roll rate but holds no roll
    # reference; every label it learns from (relabelled copies, DAgger) is the teacher's command with that memory
    # reset. Rows with a valid target attitude carry the teacher's full error to it instead, roll included.
    ("attitude_error", 3),                       # 2 sin(theta/2) * tilt axis, boresight -> pointing direction
    ("remaining_angle", 1),                      # theta, rad
    ("rate_cap", 1),                             # sqrt(clamp(theta / braking angle, 0, 1))
    ("inertia_attitude_error", 3),               # J_world attitude_error / max torque
    ("angular_velocity", 3),                     # / angular velocity limit
    ("inertia_angular_velocity", 3),             # J_world angular velocity / max torque
    ("sightline_rate", 3),                       # (r x v) / |r|^2 / angular velocity limit
    ("inertia_sightline_rate", 3),               # J_world sightline rate / max torque
    ("gyroscopic_torque", 3),                    # R (w_b x I w_b) / max torque
)
# Viewpoint cruise brakes along the cruise tangent t by the remaining shell arc s to the view, at
# min(0.7 b(s), k_r s, cruise); t s and t b(s) make that law piecewise linear in the frame. Zero on every other
# row, so Total rows only gain zero columns.
FEATURE_SCHEMA = "jwst-bc-state-error-v3"
FEATURE_GROUPS = FEATURE_GROUPS_V2 + (
    ("region_inspect", 1),                       # region_mode in Inspect without abort: the arc law's gate
    ("goal_arc_tangent", 3),                     # gate * cruise_tangent * s / tolerance
    ("goal_braking_tangent", 3),                 # gate * cruise_tangent * braking-envelope speed b(s) / limit
    ("target_attitude_valid", 1),                # the attitude block follows the supplied target attitude
)
FRAME_SIZE = sum(size for _, size in FEATURE_GROUPS)
# The network's two heads read disjoint blocks (phase one-hot in both), mirroring the teacher: its force law reads
# position, velocity and guidance only; its torque law reads attitude and rates, and translation only through the
# sightline rate. A rotation-only input change therefore cannot move the force output.
FORCE_FEATURE_GROUPS = ("phase_one_hot", "abort_flag", "radial_unit", "standoff_error", "abort_radius_error",
                        "escape_margin", "target_displacement", "target_distance", "braking_shape", "cruise_tangent",
                        "velocity", "radial_speed", "cruise_speed",
                        "region_inspect", "goal_arc_tangent", "goal_braking_tangent")
TORQUE_FEATURE_GROUPS = ("phase_one_hot", "attitude_error", "remaining_angle", "rate_cap", "inertia_attitude_error",
                         "angular_velocity", "inertia_angular_velocity", "sightline_rate", "inertia_sightline_rate",
                         "gyroscopic_torque", "target_attitude_valid")
# Feature groups per served frame schema; every older layout is a prefix of the current frame.
FRAME_LAYOUTS = {FEATURE_SCHEMA: FEATURE_GROUPS, FEATURE_SCHEMA_V2: FEATURE_GROUPS_V2}


# Frame column slice of every feature group, in frame order: the one place the group offsets are derived.
FEATURE_COLUMNS = {name: slice(stop - size, stop)
                   for (name, size), stop in zip(FEATURE_GROUPS, accumulate(size for _, size in FEATURE_GROUPS))}


def feature_indices(groups):
    """Frame column indices of the named feature groups, in frame order."""
    return tuple(index for name in groups for index in range(FEATURE_COLUMNS[name].start, FEATURE_COLUMNS[name].stop))


FORCE_FEATURES = feature_indices(FORCE_FEATURE_GROUPS)
TORQUE_FEATURES = feature_indices(TORQUE_FEATURE_GROUPS)


def frame_layout(schema):
    """(groups, frame size, force-head columns, torque-head columns) of a served frame schema.

    Filtering the current head columns by size is exact because every older layout is a prefix of the frame.
    """
    if not isinstance(schema, str) or schema not in FRAME_LAYOUTS:
        raise ValueError(f"Unknown BC feature schema: {schema!r}")
    groups = FRAME_LAYOUTS[schema]
    size = sum(width for _, width in groups)
    return (groups, size, tuple(index for index in FORCE_FEATURES if index < size),
            tuple(index for index in TORQUE_FEATURES if index < size))


def guided_rows(frame):
    """(N,) rows a viewpoint task steers: regional cruise braking or a valid target attitude."""
    return ((frame[:, FEATURE_COLUMNS["region_inspect"].start] > 0.5)
            | (frame[:, FEATURE_COLUMNS["target_attitude_valid"].start] > 0.5))

CHECKPOINT_SCHEMA = "jwst-bc-mlp-v2"
CONTRACT_FIELDS = (
    "dt_s", "mass_kg", "inertia_kgm2", "inertia_tensor_body_kgm2", "center_of_mass_body_m",
    "camera_up_axis_body", "max_thrust_n", "max_torque_nm", "keepout_m", "standoff_m",
    "standoff_tolerance_m", "abort_clearance_m", "max_range_m", "velocity_limit_mps",
    "angular_velocity_limit_radps", "camera_alignment_tolerance_deg", "latency_steps",
    "maneuver_cruise_speed_mps", "thruster_model",
)
OPTIONAL_CONTRACT_FIELDS = ("survey_mode", "external_dynamics", "asset_baseline")


def mission_contract(mission) -> dict:
    """Freeze physics, action scaling and observation units; omit reward weights and episode duration.

    The inspection mode (Total or regional) is not part of the contract: viewpoint guidance arrives as inputs.
    """
    if mission.inspection_target != "whole":
        raise ValueError("BC requires whole-target inspection")
    values = asdict(mission)
    contract = {name: values[name] for name in CONTRACT_FIELDS}
    # Absence means historical directional guidance. Keep old checkpoint fingerprints valid.
    if mission.survey_mode == "regions":
        contract["survey_mode"] = "regions"
    if mission.external_dynamics is not None:
        contract["external_dynamics"] = mission.external_dynamics
    if mission.asset_baseline is not None:
        contract["asset_baseline"] = mission.asset_baseline
    return json.loads(json.dumps(contract, allow_nan=False))


def contract_hash(value: dict) -> str:
    """Hash a JSON-compatible contract deterministically, including nested inertia and axis definitions."""
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode(),
    ).hexdigest()


def mission_from_contract(contract: dict) -> FreeFlyerConfig:
    """Rebuild the mission constants the feature frame needs from a stored contract.

    Training and probes derive features without a flight configuration; the result reproduces the contract
    exactly (mission_contract(result) == contract), so load-time and flight-time frames agree.
    """
    fields = {name: contract[name] for name in CONTRACT_FIELDS}
    fields.update({name: contract[name] for name in OPTIONAL_CONTRACT_FIELDS if name in contract})
    for name in ("inertia_tensor_body_kgm2", "center_of_mass_body_m"):
        if fields.get(name) is not None:
            fields[name] = tuple(tuple(row) if isinstance(row, list) else row for row in fields[name])
    zones = {name: fields.pop(name) for name in ("keepout_m", "standoff_m", "max_range_m", "abort_clearance_m")}
    # Approach-start defaults may not fit another scene's radii; the shared scene-zone rule derives them.
    base = derive_config_from_scene_zones(FreeFlyerConfig(**fields), keepout_m=zones["keepout_m"],
                                          standoff_m=zones["standoff_m"], outer_range_m=zones["max_range_m"])
    return replace(base, abort_clearance_m=zones["abort_clearance_m"])


# ========================================================================================================
# STATELESS FEATURE ENCODER
# ========================================================================================================
class FeatureEncoder:
    """Pack the policy's current inputs into one stored row and derive the feature frame the network reads."""

    def __init__(self, mission, *, validate_on_device=False, region_inputs=True):
        """Bind the mission constants used for scaling; no per-episode state exists, so there is nothing to reset.

        ``region_inputs=False`` serves a v2 policy, whose frame equals the first v3 columns only on Total rows:
        rows carrying viewpoint guidance are then refused.
        """
        self.mission = mission
        self.validate_on_device = bool(validate_on_device)
        self.region_inputs = bool(region_inputs)
        self._inertia = {}

    # ---- stored inputs ---------------------------------------------------------------------------------
    def pack(self, inputs: dict) -> torch.Tensor:
        """Validate and join observation, phase and planner guidance into (N, INPUT_SIZE) rows.

        The three viewpoint keys come together or not at all; absent, every row is a Total row.
        """
        obs = torch.as_tensor(inputs["observation"])
        if obs.ndim == 1:
            obs = obs.unsqueeze(0)
        if obs.ndim != 2 or obs.shape[1] != OBSERVATION_SIZE or not torch.is_floating_point(obs):
            raise ValueError("BC requires a floating (N, 18) observation")
        checks = [(torch.isfinite(obs).all(), "BC observation contains nonfinite values")]
        obs = obs.detach().clone()
        quaternion_norm = obs[:, OBS_QUATERNION].norm(dim=1)
        checks.append((torch.isclose(quaternion_norm, torch.ones_like(quaternion_norm), atol=1e-3).all(),
                       "BC requires normalized XYZW quaternions"))
        # q and -q encode the same rotation; use the same canonical representation in training/inference.
        obs[:, OBS_QUATERNION] *= torch.where(obs[:, 6:7] < 0, -1.0, 1.0)
        phase_value = inputs.get("flight_phase")
        if phase_value is None:
            raise ValueError("BC requires explicit flight_phase and mission guidance")
        phase = torch.as_tensor(phase_value, device=obs.device).reshape(-1)
        if phase.shape != (len(obs),):
            raise ValueError("flight_phase must contain one integer per environment")
        checks.append((torch.isfinite(phase).all() & (phase == phase.long()).all(),
                       "flight_phase must contain one integer per environment"))
        phase = phase.long()
        checks.append((((phase >= 0) & (phase < len(MissionPhase))).all(), "Unknown BC flight phase"))
        vectors = []
        for name in ("navigation_goal", "pointing_direction", "orbit_normal", "hover_position_m"):
            if inputs.get(name) is None:
                raise ValueError(f"BC requires {name}")
            value = torch.as_tensor(inputs[name], device=obs.device, dtype=obs.dtype)
            if value.shape == (3,):
                value = value.unsqueeze(0).expand(len(obs), -1)
            if value.shape != (len(obs), 3):
                raise ValueError(f"{name} must be finite with shape (N, 3)")
            checks.append((torch.isfinite(value).all(), f"{name} must be finite with shape (N, 3)"))
            vectors.append(value)
        region, valid, target = self._guidance(inputs, obs, phase, checks)
        self._validate_values(checks)
        hover_error = vectors[-1] / self.mission.max_range_m - obs[:, OBS_POSITION]
        vectors[-1] = torch.where((phase == int(MissionPhase.HOVER))[:, None], hover_error, 0.0)
        return torch.cat((obs, F.one_hot(phase, len(MissionPhase)).to(obs), *vectors,
                          region[:, None].to(obs), valid[:, None].to(obs), target), dim=1)

    def _guidance(self, inputs, obs, phase, checks):
        """Read the viewpoint keys as (N,) region and valid flags and (N, 4) w >= 0 targets, identity when invalid."""
        values = [inputs.get(name) for name in ("region_mode", "target_attitude_valid", "target_attitude")]
        count = len(obs)
        if all(value is None for value in values):
            region = valid = torch.zeros(count, dtype=torch.bool, device=obs.device)
            target = obs.new_zeros((count, 4))
        elif any(value is None for value in values):
            raise ValueError("BC requires region_mode, target_attitude_valid and target_attitude together")
        else:
            region, valid = (self._row_flags(value, count, obs.device, name, checks)
                             for value, name in zip(values[:2], ("region_mode", "target_attitude_valid")))
            target = torch.as_tensor(values[2], device=obs.device, dtype=obs.dtype)
            if target.shape == (4,):
                target = target.unsqueeze(0).expand(count, -1)
            if target.shape != (count, 4):
                raise ValueError("target_attitude must have shape (N, 4)")
            unit = torch.isclose(target.norm(dim=1), torch.ones_like(target[:, 0]), atol=1e-3)
            steered = (phase == int(MissionPhase.INSPECT)) | (phase == int(MissionPhase.HOVER))
            checks.extend(((torch.isfinite(target).all(), "target_attitude must be finite"),
                           ((unit | ~valid).all(), "BC requires normalized XYZW target attitudes"),
                           ((region | ~valid).all(), "A target attitude requires an active region task"),
                           ((steered | ~valid).all(), "A target attitude applies only in Inspect or Hover")))
            if not self.region_inputs:
                checks.append(((~(region | valid)).all(), "Viewpoint guidance rows require a v3 BC policy"))
        identity = obs.new_zeros((count, 4))
        identity[:, 3] = 1.0
        target = torch.where(valid[:, None], target * torch.where(target[:, 3:4] < 0, -1.0, 1.0), identity)
        return region, valid, target

    @staticmethod
    def _row_flags(value, count, device, name, checks):
        """One boolean per environment; numeric 0/1 flags are accepted and checked with the other values."""
        flags = torch.as_tensor(value, device=device).reshape(-1)
        if flags.shape != (count,):
            raise ValueError(f"{name} must contain one flag per environment")
        if flags.dtype != torch.bool:
            checks.append((((flags == 0) | (flags == 1)).all(), f"{name} must contain boolean flags"))
            flags = flags != 0
        return flags

    def unpack(self, packed: torch.Tensor) -> dict:
        """Rebuild the controller inputs a stored row came from, so a teacher can be queried on that state."""
        obs = packed[:, IN_OBSERVATION].clone()
        phase = packed[:, IN_PHASE].argmax(dim=1)
        return {"observation": obs, "flight_phase": phase,
                "inspection_enabled": phase == int(MissionPhase.INSPECT),
                "navigation_goal": packed[:, IN_NAVIGATION_GOAL].clone(),
                "pointing_direction": packed[:, IN_POINTING].clone(),
                "orbit_normal": packed[:, IN_ORBIT_NORMAL].clone(),
                "hover_position_m": (packed[:, IN_HOVER_ERROR] + obs[:, OBS_POSITION]) * self.mission.max_range_m,
                "region_mode": packed[:, IN_REGION_MODE.start] > 0.5,
                "target_attitude_valid": packed[:, IN_TARGET_ATTITUDE_VALID.start] > 0.5,
                "target_attitude": packed[:, IN_TARGET_ATTITUDE].clone()}

    # ---- derived frame ---------------------------------------------------------------------------------
    def frame(self, packed: torch.Tensor) -> torch.Tensor:
        """Derive the (N, FRAME_SIZE) v3 feature frame; tensor-only so native GPU batches never synchronize."""
        mission = self.mission
        obs = packed[:, IN_OBSERVATION]
        phase = packed[:, IN_PHASE]
        tolerance = mission.standoff_tolerance_m
        position = obs[:, OBS_POSITION] * mission.max_range_m
        range_m = position.norm(dim=1, keepdim=True)
        radial = position / range_m.clamp_min(1e-8)
        velocity = obs[:, OBS_LINEAR_VELOCITY] * mission.velocity_limit_mps
        angular_velocity = obs[:, OBS_ANGULAR_VELOCITY] * mission.angular_velocity_limit_radps
        quaternion = obs[:, OBS_QUATERNION]
        abort = obs[:, OBS_ABORT_REQUESTED:OBS_ABORT_REQUESTED + 1] >= 0.5
        hover = phase[:, int(MissionPhase.HOVER):int(MissionPhase.HOVER) + 1] > 0.5
        orbiting = phase[:, int(MissionPhase.OUTER_ORBIT):int(MissionPhase.OUTER_ORBIT) + 1] > 0.5
        returning = phase[:, int(MissionPhase.RETURN):int(MissionPhase.RETURN) + 1] > 0.5
        inspect = (phase[:, int(MissionPhase.INSPECT):int(MissionPhase.INSPECT) + 1] > 0.5) & ~abort

        # Translation targets: the same precedence as the teacher's phase rules (abort, then return/orbit/hover).
        abort_radius = mission.abort_orbit_radius_m
        escape_radius = torch.where(hover, mission.keepout_m, 1.25 * mission.keepout_m)
        displacement = (mission.standoff_m - range_m) * radial
        displacement = torch.where(abort & ~orbiting & ~returning & ~hover, (abort_radius - range_m) * radial,
                                   displacement)
        normal = packed[:, IN_ORBIT_NORMAL]
        height = (position * normal).sum(dim=1, keepdim=True)
        projected = position - height * normal
        rho = projected.norm(dim=1, keepdim=True)
        ring = -((rho - abort_radius) * projected / rho.clamp_min(1e-8) + height * normal)
        displacement = torch.where(orbiting, ring, displacement)
        displacement = torch.where(hover, packed[:, IN_HOVER_ERROR] * mission.max_range_m, displacement)
        distance = displacement.norm(dim=1, keepdim=True)
        direction = displacement / distance.clamp_min(1e-8)
        acceleration = mission.max_thrust_n * mission.braking_reserve / mission.mass_kg
        delay = mission.braking_delay_s
        braking = direction * (torch.sqrt((acceleration * delay) ** 2 + 2.0 * acceleration * distance)
                               - acceleration * delay) / mission.velocity_limit_mps
        tangent = torch.where(inspect, self._inspection_tangent(radial, packed[:, IN_NAVIGATION_GOAL]), 0.0)
        tangent = torch.where(orbiting, torch.linalg.cross(normal, projected / rho.clamp_min(1e-8), dim=1), tangent)

        # Attitude: tilt from the camera boresight (body -X) to the planner's pointing direction.
        boresight = rotate_vectors_xyzw(quaternion, self._body_axis(obs, 0, -1.0))
        pointing = packed[:, IN_POINTING]
        pointing_norm = pointing.norm(dim=1, keepdim=True)
        forward = torch.where(pointing_norm > 1e-8, pointing / pointing_norm.clamp_min(1e-8), boresight)
        cross = torch.linalg.cross(boresight, forward, dim=1)
        sine = cross.norm(dim=1, keepdim=True)
        angle = torch.atan2(sine, (boresight * forward).sum(dim=1, keepdim=True))
        axis = torch.where(sine > 1e-6, cross / sine.clamp_min(1e-8), self._perpendicular(boresight))
        attitude_error = axis * (2.0 * torch.sin(angle / 2.0))
        # Target-attitude rows: the teacher's full error q_t * q_c^-1 (2 sign(w) vec, shortest angle). A select
        # over the unchanged tilt expressions, so every other row keeps its v2 value bit for bit.
        valid = packed[:, IN_TARGET_ATTITUDE_VALID] > 0.5
        current = quaternion / quaternion.norm(dim=1, keepdim=True).clamp_min(1e-12)
        target = packed[:, IN_TARGET_ATTITUDE]
        error_vector = (current[:, 3:4] * target[:, :3] - target[:, 3:4] * current[:, :3]
                        + torch.linalg.cross(current[:, :3], target[:, :3], dim=1))
        error_scalar = target[:, 3:4] * current[:, 3:4] + (target[:, :3] * current[:, :3]).sum(dim=1, keepdim=True)
        attitude_error = torch.where(valid, 2.0 * torch.where(error_scalar >= 0.0, 1.0, -1.0) * error_vector,
                                     attitude_error)
        angle = torch.where(valid, 2.0 * torch.atan2(error_vector.norm(dim=1, keepdim=True), error_scalar.abs()),
                            angle)
        rate_cap = (angle / mission.angular_braking_angle_rad).clamp(0.0, 1.0).sqrt()
        sightline_rate = (torch.linalg.cross(position, velocity, dim=1)
                          / (position * position).sum(dim=1, keepdim=True).clamp_min(1e-8))
        torque_scale = 1.0 / mission.max_torque_nm

        # Regional cruise: remaining shell arc s to the goal (a zero goal falls back to the radial, s = 0) and the
        # braking-envelope speed b(s) with the braking_shape constants, both along the cruise tangent.
        region_inspect = (packed[:, IN_REGION_MODE] > 0.5) & inspect
        goal = packed[:, IN_NAVIGATION_GOAL]
        goal_norm = goal.norm(dim=1, keepdim=True)
        goal = torch.where(goal_norm > 1e-8, goal / goal_norm.clamp_min(1e-8), radial)
        arc_m = torch.atan2(torch.linalg.cross(radial, goal, dim=1).norm(dim=1, keepdim=True),
                            (goal * radial).sum(dim=1, keepdim=True).clamp(-1.0, 1.0)) * mission.standoff_m
        arc_speed = torch.sqrt((acceleration * delay) ** 2 + 2.0 * acceleration * arc_m) - acceleration * delay
        return torch.cat((
            phase, abort.to(obs), radial, (range_m - mission.standoff_m) / tolerance,
            (range_m - abort_radius) / tolerance, (range_m - escape_radius) / tolerance,
            displacement / tolerance, distance / tolerance, braking, tangent,
            obs[:, OBS_LINEAR_VELOCITY], (velocity * radial).sum(dim=1, keepdim=True) / mission.velocity_limit_mps,
            (velocity * tangent).sum(dim=1, keepdim=True) / mission.velocity_limit_mps,
            attitude_error, angle, rate_cap, self._inertia_product(quaternion, attitude_error) * torque_scale,
            obs[:, OBS_ANGULAR_VELOCITY], self._inertia_product(quaternion, angular_velocity) * torque_scale,
            sightline_rate / mission.angular_velocity_limit_radps,
            self._inertia_product(quaternion, sightline_rate) * torque_scale,
            self._gyroscopic_torque(quaternion, angular_velocity) * torque_scale,
            region_inspect.to(obs), torch.where(region_inspect, tangent * arc_m / tolerance, 0.0),
            torch.where(region_inspect, tangent * arc_speed / mission.velocity_limit_mps, 0.0), valid.to(obs),
        ), dim=1)

    def encode(self, inputs: dict) -> torch.Tensor:
        """Validate the current inputs and return the frame the network consumes this control step."""
        return self.frame(self.pack(inputs))

    # ---- geometry shared with the teacher's conventions -------------------------------------------------
    @staticmethod
    def _body_axis(like, index, sign=1.0):
        """World-shaped batch of one body axis, used to rotate the fixed camera boresight."""
        axis = torch.zeros((like.shape[0], 3), dtype=like.dtype, device=like.device)
        axis[:, index] = sign
        return axis

    @staticmethod
    def _perpendicular(forward):
        """Project world Z (or Y near the pole) perpendicular to forward; the teacher's singular-axis fallback."""
        reference = torch.zeros_like(forward)
        reference[:, 2] = 1.0
        polar = torch.zeros_like(forward)
        polar[:, 1] = 1.0
        reference = torch.where((forward[:, 2:3].abs() < 0.9), reference, polar)
        projected = reference - (reference * forward).sum(dim=1, keepdim=True) * forward
        return projected / projected.norm(dim=1, keepdim=True).clamp_min(1e-8)

    @staticmethod
    def _inspection_tangent(radial, goal):
        """Unit tangent of the planner's goal on the standoff sphere, with the teacher's parallel-goal fallback."""
        fallback = torch.zeros_like(radial)
        fallback[:, 2] = 1.0
        polar = torch.zeros_like(radial)
        polar[:, 1] = 1.0
        fallback = torch.where(radial[:, 2:3].abs() > 0.9, polar, fallback)
        goal_norm = goal.norm(dim=1, keepdim=True)
        goal = torch.where(goal_norm > 1e-8, goal / goal_norm.clamp_min(1e-8), fallback)
        tangent = goal - (goal * radial).sum(dim=1, keepdim=True) * radial
        tangent_norm = tangent.norm(dim=1, keepdim=True)
        spare = fallback - (fallback * radial).sum(dim=1, keepdim=True) * radial
        spare = spare / spare.norm(dim=1, keepdim=True).clamp_min(1e-8)
        return torch.where(tangent_norm > 1e-8, tangent / tangent_norm.clamp_min(1e-8), spare)

    def _inertia_tensor(self, like):
        """Body inertia tensor on the caller's device/dtype, cached; None for the isotropic Simple body."""
        tensor = self.mission.inertia_tensor_body_kgm2
        if tensor is None:
            return None
        key = (like.device, like.dtype)
        if key not in self._inertia:
            self._inertia[key] = torch.as_tensor(tensor, dtype=like.dtype, device=like.device)
        return self._inertia[key]

    def _inertia_product(self, quaternion, vector):
        """J_world vector = R I_body R^T vector, the same rotate-multiply-rotate sequence as the teacher."""
        inertia = self._inertia_tensor(vector)
        if inertia is None:
            return self.mission.inertia_kgm2 * vector
        inverse = quaternion.clone()
        inverse[:, :3] *= -1
        return rotate_vectors_xyzw(quaternion, rotate_vectors_xyzw(inverse, vector) @ inertia.T)

    def _gyroscopic_torque(self, quaternion, angular_velocity):
        """World-axis w x (I w) of the tensor body; zero for the isotropic body."""
        inertia = self._inertia_tensor(angular_velocity)
        if inertia is None:
            return torch.zeros_like(angular_velocity)
        inverse = quaternion.clone()
        inverse[:, :3] *= -1
        omega_body = rotate_vectors_xyzw(inverse, angular_velocity)
        return rotate_vectors_xyzw(quaternion, torch.linalg.cross(omega_body, omega_body @ inertia.T, dim=1))

    def _validate_values(self, checks):
        """Keep ordinary validation errors; native batches assert fatal invariants on their CUDA stream.

        CUDA assertion failure requires restarting that native worker. Previously completed case receipts
        remain recoverable; a failed GPU context is never reused or allowed to score unfinished cases.
        """
        if self.validate_on_device and checks[0][0].device.type == "cuda":
            torch._assert_async(torch.stack([condition for condition, _ in checks]).all(),
                                "Invalid BC input contract in native GPU batch")
        else:
            for condition, message in checks:
                if not bool(condition):
                    raise ValueError(message)


# ========================================================================================================
# NETWORK AND CHECKPOINTS
# ========================================================================================================
class BCNetwork(nn.Module):
    """Regress bounded world-frame commands from standardized frames: a force head on the translation blocks and
    a torque head on the rotation blocks (FORCE_FEATURE_GROUPS / TORQUE_FEATURE_GROUPS), ReLU stacks of equal sizes.

    ``feature_schema`` selects the frame layout the network was trained on; it reads that layout's leading
    columns of the current frame, which is how a v2 checkpoint keeps flying."""

    def __init__(self, hidden_sizes=(128, 128), feature_schema=FEATURE_SCHEMA):
        """Construct both heads and the checkpointed training-only normalization buffers."""
        super().__init__()
        if (not 1 <= len(hidden_sizes) <= 5
                or any(type(size) is not int or not 1 <= size <= 1024 for size in hidden_sizes)):
            raise ValueError("Use one to five hidden layers of 1..1024 units")
        _, self.frame_size, force, torque = frame_layout(feature_schema)
        self.feature_schema = feature_schema
        self.force = self._head(len(force), hidden_sizes)
        self.torque = self._head(len(torque), hidden_sizes)
        self.register_buffer("feature_mean", torch.zeros(self.frame_size))
        self.register_buffer("feature_std", torch.ones(self.frame_size))
        # The column selections follow the module to its device but are fixed by the contract, not checkpointed.
        self.register_buffer("force_index", torch.tensor(force), persistent=False)
        self.register_buffer("torque_index", torch.tensor(torque), persistent=False)

    @staticmethod
    def _head(inputs, hidden_sizes):
        layers, previous = [], inputs
        for size in hidden_sizes:
            layers.extend((nn.Linear(previous, size), nn.ReLU()))
            previous = size
        layers.extend((nn.Linear(previous, ACTION_SIZE // 2), nn.Tanh()))   # three force or three torque axes
        return nn.Sequential(*layers)

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        """Standardize with the training statistics, then return three force and three torque commands per sample.

        The single place an older layout is served: the network reads only its own leading frame columns.
        """
        standardized = (features[:, :self.frame_size] - self.feature_mean) / self.feature_std
        return torch.cat((self.force(standardized[:, self.force_index]),
                          self.torque(standardized[:, self.torque_index])), dim=1)


def read_checkpoint(path: str | Path) -> dict:
    """Read and validate one tensor-only checkpoint on CPU before configuring the flight environment."""
    source = Path(path).expanduser().resolve(strict=True)
    payload = torch.load(source, map_location="cpu", weights_only=True)
    if not isinstance(payload, dict) or payload.get("schema") != CHECKPOINT_SCHEMA:
        raise ValueError("Not a compatible JWST BC checkpoint")
    schema = payload.get("feature_schema")
    if (not isinstance(schema, str) or schema not in FRAME_LAYOUTS
            or payload.get("frame_size") != frame_layout(schema)[1]):
        raise ValueError("BC feature schema mismatch")
    contract = payload.get("mission_contract")
    if (not isinstance(contract, dict)
            or set(contract) - set(OPTIONAL_CONTRACT_FIELDS) != set(CONTRACT_FIELDS)
            or contract.get("survey_mode", "directional") not in ("directional", "regions")):
        raise ValueError("Incomplete BC physics/normalization contract")
    if "external_dynamics" in contract and not isinstance(contract["external_dynamics"], dict):
        raise ValueError("Invalid BC external dynamics contract")
    if "asset_baseline" in contract and not isinstance(contract["asset_baseline"], dict):
        raise ValueError("Invalid BC asset baseline contract")
    if payload.get("contract_hash") != contract_hash(contract):
        raise ValueError("BC contract fingerprint mismatch")
    weights = payload.get("state_dict")
    if not isinstance(weights, dict) or not weights:
        raise ValueError("Missing BC checkpoint weights")
    if any(not isinstance(value, torch.Tensor) or not torch.isfinite(value).all() for value in weights.values()):
        raise ValueError("Nonfinite BC checkpoint weights/statistics")
    if "feature_std" not in weights or (weights["feature_std"] <= 0).any():
        raise ValueError("BC normalization standard deviations must be positive")
    return payload


def model_from_checkpoint(payload: dict, *, device="cpu") -> BCNetwork:
    """Construct one inference network from a validated payload and strictly check all tensor shapes.

    A payload without ``feature_schema`` (a continuation parent's bare weights) is built in the current layout.
    """
    model = BCNetwork(payload["hidden_sizes"], payload.get("feature_schema", FEATURE_SCHEMA)).to(device)
    model.load_state_dict(payload["state_dict"], strict=True)
    # A finite higher-precision checkpoint can overflow/underflow when copied into inference weights.
    if any(not torch.isfinite(value).all() for value in model.state_dict().values()):
        raise ValueError("Nonfinite BC checkpoint weights/statistics after dtype conversion")
    if (model.feature_std <= 0).any():
        raise ValueError("BC normalization standard deviations must be positive after dtype conversion")
    return model.eval()


def load_checkpoint(path: str | Path, *, device="cpu") -> tuple[BCNetwork, dict]:
    """Load a checkpoint for standalone inference/test callers that do not need mission setup first."""
    payload = read_checkpoint(path)
    model = model_from_checkpoint(payload, device=device)
    return model, payload
