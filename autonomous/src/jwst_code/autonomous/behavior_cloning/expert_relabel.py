"""Ask the Scripted teacher what it would command at states its own flights never visit (expert relabelling).

On the teacher's flights the camera lags the pointing direction by a fixed multiple of the body rate, so attitude
error and angular velocity are one degree of freedom in the recorded rows: a learner cannot tell which of them the
torque follows, nor that the force follows neither. This module owns the way out that needs no flight: perturb
stored policy inputs off that manifold and label them with the recorded teacher configuration run memorylessly
(reset before every call), which is exactly the static law the feature frame represents. The teacher is the
guided Scripted law (GuidedScriptedFlightController), which also follows the rows' viewpoint guidance: regional
arc-length braking and the supplied target attitude; on Total rows it is the plain Scripted law.

Five perturbation kinds: velocity, attitude, angular rate, pointing (on rows with a valid target attitude the
target attitude turns instead, since the teacher then ignores pointing) and, on regional cruise rows only, the
goal's remaining arc. Pole-cap rows (stored ``polar_cap``) are never turned in attitude or target attitude: there
the planner's target follows the current attitude, so a turned copy would carry a stale target. Hover rows also
get dedicated range copies: the hover point is stored relative to the vehicle, so a radial move leaves the
teacher's hover command unchanged, while the recorded Hover rows never vary their range and a learner would carry
Inspect's standoff response into Hover (the gate's Hover range probes).

Two consumers share the primitives. The feedback-sensitivity gate (feedback_probes) applies fixed perturbations to
held-out rows and compares responses; stage 3 training (p3_train.PreparedTrainingData) appends copies of a seeded
sample of recorded rows with continuous random perturbations and the teacher's answers. Perturbations act on the
stored policy-input layout; the observation's standoff/coverage/speed/range columns stay as recorded because
neither the feature frame nor the teacher reads them. Nothing here writes to a dataset directory: relabelled rows
live in training memory and are described in the training report.
"""
from __future__ import annotations

import hashlib
import math

import torch

from autonomous.behavior_cloning.bc_model import (
    IN_NAVIGATION_GOAL, IN_OBSERVATION, IN_PHASE, IN_POINTING, IN_REGION_MODE, IN_TARGET_ATTITUDE,
    IN_TARGET_ATTITUDE_VALID, FeatureEncoder,
)
from autonomous.controllers.guided_scripted_controller import GuidedScriptedFlightController
from autonomous.environment.definitions import (
    OBS_ABORT_REQUESTED, OBS_ANGULAR_VELOCITY, OBS_COVERAGE, OBS_LINEAR_VELOCITY, OBS_POSITION, OBS_QUATERNION,
    MissionPhase, ScriptedControllerConfig,
)
from autonomous.environment.flight_math import rotate_vectors_xyzw


RELABEL_SCHEMA = "jwst-bc-expert-relabel-v3"
# Training-time relabelling, fixed for every entry point: per split, this share of the recorded rows is requested as
# copies; parents come from rows not in ``exclude``, so fewer are drawn when the excluded rows leave too few.
RELABEL_FRACTION = 0.25
RELABEL_KIND_PROBABILITY = 0.5            # each perturbation kind is drawn independently for every copy
RELABEL_RANGES = {"velocity_mps": 0.06,   # per world axis, uniform in +-range
                  "attitude_deg": 3.0,    # uniform in [0, range] about a random axis perpendicular to the boresight
                  "angular_rate": 0.12,   # per world axis, fraction of the angular velocity limit, uniform in +-range
                  "pointing_deg": 3.0,    # uniform in [0, range] about a random axis perpendicular to the pointing
                                          # (the target boresight on target-attitude rows)
                  "goal_arc_deg": 1.5,    # uniform in +-range along the goal's great circle: ~0.7 m at 27.4 m
                                          # (larger arc changes mostly saturate the braking force and are dropped)
                  "hover_range_m": 0.15}  # Hover range copies: uniform in +-range along the radial
HOVER_RANGE_COPIES = 4                    # range copies per recorded Hover row (Hover is ~0.3 % of the rows)
SATURATION = 0.9                          # a teacher command at or beyond this on any axis is not a usable label
RELABEL_BATCH = 4096

# Column slices of the stored policy-input row (bc_model.FeatureEncoder.pack layout).
POSITION = slice(IN_OBSERVATION.start + OBS_POSITION.start, IN_OBSERVATION.start + OBS_POSITION.stop)
QUATERNION = slice(IN_OBSERVATION.start + OBS_QUATERNION.start, IN_OBSERVATION.start + OBS_QUATERNION.stop)
LINEAR_VELOCITY = slice(IN_OBSERVATION.start + OBS_LINEAR_VELOCITY.start,
                        IN_OBSERVATION.start + OBS_LINEAR_VELOCITY.stop)
ANGULAR_VELOCITY = slice(IN_OBSERVATION.start + OBS_ANGULAR_VELOCITY.start,
                         IN_OBSERVATION.start + OBS_ANGULAR_VELOCITY.stop)
COVERAGE = IN_OBSERVATION.start + OBS_COVERAGE
ABORT = IN_OBSERVATION.start + OBS_ABORT_REQUESTED
INSPECT = IN_PHASE.start + int(MissionPhase.INSPECT)


def relabel_settings():
    """The fixed training-time relabelling rule, recorded in every training report and policy checkpoint."""
    return {"schema": RELABEL_SCHEMA, "fraction": RELABEL_FRACTION, "kind_probability": RELABEL_KIND_PROBABILITY,
            "ranges": dict(RELABEL_RANGES), "hover_range_copies": HOVER_RANGE_COPIES, "saturation": SATURATION}


# ---- perturbation primitives (shared by the gate and by training) ------------------------------------------
def _column(value, like):
    """Broadcast a scalar or one-element magnitude, or reshape a per-row (N,) / (N, 1) one, to (N, 1) like ``like``."""
    column = torch.as_tensor(value, dtype=like.dtype, device=like.device)
    return column.expand(len(like), 1) if column.numel() == 1 else column.reshape(-1, 1)


def quaternion_product(a, b):
    """Hamilton product of XYZW quaternions, (N, 4) each."""
    ax, ay, az, aw = a.unbind(1)
    bx, by, bz, bw = b.unbind(1)
    return torch.stack((aw * bx + ax * bw + ay * bz - az * by, aw * by - ax * bz + ay * bw + az * bx,
                        aw * bz + ax * by - ay * bx + az * bw, aw * bw - ax * bx - ay * by - az * bz), dim=1)


def rotate_about(vector, axis, degrees):
    """Rodrigues rotation of (N, 3) vectors about unit axes (N, 3) by a scalar or per-row angle in degrees."""
    angle = torch.deg2rad(_column(degrees, vector))
    cosine, sine = torch.cos(angle), torch.sin(angle)
    return (vector * cosine + torch.linalg.cross(axis, vector, dim=1) * sine
            + axis * (axis * vector).sum(dim=1, keepdim=True) * (1 - cosine))


def perpendicular_axis(unit, angle_rad):
    """A unit axis perpendicular to ``unit`` (N, 3), rotated from a fixed reference by a scalar or per-row angle."""
    first = FeatureEncoder._perpendicular(unit)
    second = torch.linalg.cross(unit, first, dim=1)
    angle = _column(angle_rad, unit)
    return first * torch.cos(angle) + second * torch.sin(angle)


def boresight_axes(packed):
    """Camera boresight (body -X) in world axes and two world axes perpendicular to it."""
    forward = torch.zeros((len(packed), 3), dtype=packed.dtype, device=packed.device)
    forward[:, 0] = -1.0
    boresight = rotate_vectors_xyzw(packed[:, QUATERNION], forward)
    first = FeatureEncoder._perpendicular(boresight)
    return boresight, first, torch.linalg.cross(boresight, first, dim=1)


def pointing_unit(packed):
    """The planner's pointing direction (IN_POINTING) as a world unit vector, the axis pointing probes turn about."""
    pointing = packed[:, IN_POINTING]
    return pointing / pointing.norm(dim=1, keepdim=True).clamp_min(1e-8)


def rotate_attitude(packed, axis, degrees):
    """Rotate the stored attitude about world unit axes (N, 3) by a scalar or per-row angle; keep w >= 0."""
    out = packed.clone()
    half = torch.deg2rad(_column(degrees, packed)) / 2
    rotation = torch.cat((axis * torch.sin(half), torch.cos(half)), dim=1)
    quaternion = quaternion_product(rotation, packed[:, QUATERNION])
    out[:, QUATERNION] = quaternion * torch.where(quaternion[:, 3:4] < 0, -1.0, 1.0)
    return out


def shift_velocity(packed, mission, delta_mps):
    """Add a world-axis velocity change (N, 3) in m/s to the stored normalized velocity."""
    out = packed.clone()
    out[:, LINEAR_VELOCITY] += (torch.as_tensor(delta_mps, dtype=packed.dtype, device=packed.device)
                                / mission.velocity_limit_mps)
    return out


def shift_angular_rate(packed, delta):
    """Add a world-axis angular-rate change (N, 3), as a fraction of the angular velocity limit."""
    out = packed.clone()
    out[:, ANGULAR_VELOCITY] += torch.as_tensor(delta, dtype=packed.dtype, device=packed.device)
    return out


def rotate_pointing(packed, axis, degrees):
    """Rotate the planner's pointing direction about world unit axes (N, 3) by a scalar or per-row angle."""
    out = packed.clone()
    out[:, IN_POINTING] = rotate_about(packed[:, IN_POINTING], axis, degrees)
    return out


def shift_range(packed, mission, delta_m):
    """Move the stored position along its radial direction by a scalar or per-row distance in metres."""
    out = packed.clone()
    position = packed[:, POSITION]
    radial = position / position.norm(dim=1, keepdim=True).clamp_min(1e-8)
    out[:, POSITION] += radial * _column(delta_m, packed) / mission.max_range_m
    return out


def rotate_goal(packed, degrees):
    """Rotate the planner's navigation goal about the radial direction by a scalar or per-row angle."""
    out = packed.clone()
    position = packed[:, POSITION]
    radial = position / position.norm(dim=1, keepdim=True).clamp_min(1e-8)
    out[:, IN_NAVIGATION_GOAL] = rotate_about(packed[:, IN_NAVIGATION_GOAL], radial, degrees)
    return out


def rotate_goal_arc(packed, degrees):
    """Turn the navigation goal along its great circle through the radial: the remaining arc grows by ``degrees``.

    The axis is r x g normalized (a goal parallel to the radial turns about a fixed perpendicular), so a positive
    angle moves the goal away from the current direction; the goal's length is kept. "Parallel" is |r x g| below
    1e-5 of the goal length: float32 cross products of near-parallel unit vectors carry ~1e-7 of noise, whose
    direction is not perpendicular to the goal (a goal at its view, where arrival rows sit).
    """
    out = packed.clone()
    position = packed[:, POSITION]
    radial = position / position.norm(dim=1, keepdim=True).clamp_min(1e-8)
    goal = packed[:, IN_NAVIGATION_GOAL]
    cross = torch.linalg.cross(radial, goal, dim=1)
    norm = cross.norm(dim=1, keepdim=True)
    parallel = norm <= 1e-5 * goal.norm(dim=1, keepdim=True)
    axis = torch.where(parallel, FeatureEncoder._perpendicular(radial), cross / norm.clamp_min(1e-12))
    out[:, IN_NAVIGATION_GOAL] = rotate_about(goal, axis, degrees)
    return out


def target_boresight(packed):
    """Camera boresight (body -X) of the stored target attitude, in world axes."""
    forward = torch.zeros((len(packed), 3), dtype=packed.dtype, device=packed.device)
    forward[:, 0] = -1.0
    return rotate_vectors_xyzw(packed[:, IN_TARGET_ATTITUDE], forward)


def rotate_target_attitude(packed, axis, degrees):
    """Rotate the stored target attitude of target-attitude rows about world unit axes (N, 3); keep w >= 0."""
    out = packed.clone()
    half = torch.deg2rad(_column(degrees, packed)) / 2
    rotation = torch.cat((axis * torch.sin(half), torch.cos(half)), dim=1)
    target = quaternion_product(rotation, packed[:, IN_TARGET_ATTITUDE])
    target = target * torch.where(target[:, 3:4] < 0, -1.0, 1.0)
    valid = packed[:, IN_TARGET_ATTITUDE_VALID] > 0.5
    out[:, IN_TARGET_ATTITUDE] = torch.where(valid, target, packed[:, IN_TARGET_ATTITUDE])
    return out


def shift_coverage(packed, delta):
    """Change the stored coverage fraction (which neither the frame nor the teacher reads)."""
    out = packed.clone()
    out[:, COVERAGE] += delta
    return out


# ---- the memoryless teacher and training-time relabelling --------------------------------------------------
class MemorylessTeacher:
    """The recorded Scripted configuration, following each row's viewpoint guidance, queried as a static
    state-to-command map: reset before every call."""

    def __init__(self, encoder, teacher_parameters):
        self.encoder = encoder
        self.controller = GuidedScriptedFlightController(encoder.mission,
                                                         ScriptedControllerConfig(**teacher_parameters))

    @torch.inference_mode()
    def act(self, packed):
        """Commands for stored policy-input rows (N, INPUT_SIZE), evaluated in batches with a reset before each."""
        outputs = []
        for start in range(0, len(packed), RELABEL_BATCH):
            self.controller.reset()
            outputs.append(self.controller.act(**self.encoder.unpack(packed[start:start + RELABEL_BATCH])))
        return torch.cat(outputs) if outputs else packed.new_zeros((0, 6))


def relabel_perturbed_rows(encoder, teacher_parameters, inputs, phases, *, generator, exclude=None, polar_cap=None):
    """Copy a seeded sample of recorded rows, perturb each copy off the teacher's manifold and relabel it.

    ``inputs`` (N, INPUT_SIZE), ``phases`` (N,) and ``polar_cap`` (N,) bool (None: no pole-cap row) are the
    recorded rows of one split; ``exclude`` lists row indices that may not serve as parents (the gate's probe rows).
    Copies left identical to their parent (no kind drawn, or none that changed the row) or whose teacher command
    saturates are dropped; ``kinds_applied`` counts the kinds applied to the kept copies. Parents come from every
    recorded phase and the copies keep their parent's phase. The random draws do not depend on the rows: the
    four Total kinds come first, as before viewpoint guidance, so Total rows are perturbed exactly as then. Every
    Hover row that may be a parent then adds HOVER_RANGE_COPIES range-only copies, drawn after all the other kinds.
    Returns ``(inputs, labels, phases, report)``.
    """
    packed = torch.as_tensor(inputs, dtype=torch.float32).cpu()
    phases = torch.as_tensor(phases).reshape(-1).cpu()
    polar_flags = (torch.zeros(len(packed), dtype=torch.bool) if polar_cap is None
                   else torch.as_tensor(polar_cap, dtype=torch.bool).reshape(-1).cpu())
    if polar_flags.shape != phases.shape:
        raise ValueError("polar_cap must hold one flag per recorded row")
    mission = encoder.mission
    candidates = torch.ones(len(packed), dtype=torch.bool)
    if exclude is not None:
        candidates[torch.as_tensor(exclude, dtype=torch.long).cpu()] = False
    candidates = candidates.nonzero().flatten()
    requested = min(round(RELABEL_FRACTION * len(packed)), len(candidates))
    parents = candidates[torch.randperm(len(candidates), generator=generator)[:requested]]
    rows = packed[parents]
    count = len(rows)
    kinds = torch.rand((count, 4), generator=generator) < RELABEL_KIND_PROBABILITY
    ranges = RELABEL_RANGES
    guided = rows[:, IN_TARGET_ATTITUDE_VALID.start] > 0.5
    polar = polar_flags[parents] & guided
    cruise = (rows[:, IN_REGION_MODE.start] > 0.5) & (rows[:, INSPECT] > 0.5) & (rows[:, ABORT] < 0.5)
    kinds[:, 1] &= ~polar           # in the pole cap the true target follows the current attitude
    kinds[:, 3] &= ~polar

    def uniform(shape, low, high):
        return torch.empty(shape).uniform_(low, high, generator=generator)

    def masked(values, column):
        return torch.where(kinds[:, column:column + 1], values, torch.zeros_like(values))

    rows = shift_velocity(rows, mission,
                          masked(uniform((count, 3), -ranges["velocity_mps"], ranges["velocity_mps"]), 0))
    boresight, _, _ = boresight_axes(rows)
    rows = rotate_attitude(rows, perpendicular_axis(boresight, uniform((count, 1), 0.0, 2 * math.pi)),
                           masked(uniform((count, 1), 0.0, ranges["attitude_deg"]), 1))
    rows = shift_angular_rate(rows, masked(uniform((count, 3), -ranges["angular_rate"], ranges["angular_rate"]), 2))
    turn, degrees = uniform((count, 1), 0.0, 2 * math.pi), masked(uniform((count, 1), 0.0, ranges["pointing_deg"]), 3)
    rows = torch.where(guided[:, None],
                       rotate_target_attitude(rows, perpendicular_axis(target_boresight(rows), turn), degrees),
                       rotate_pointing(rows, perpendicular_axis(pointing_unit(rows), turn), degrees))
    # The goal's arc steers only regional cruise; drawn after the Total kinds and for every row.
    kinds = torch.cat((kinds, (torch.rand((count, 1), generator=generator) < RELABEL_KIND_PROBABILITY)
                       & cruise[:, None]), dim=1)
    rows = rotate_goal_arc(rows, masked(uniform((count, 1), -ranges["goal_arc_deg"], ranges["goal_arc_deg"]), 4))
    # Hover range copies come last, so every draw above (and so each Total copy) is unchanged.
    hover_parents = candidates[phases[candidates] == int(MissionPhase.HOVER)].repeat(HOVER_RANGE_COPIES)
    hover_rows = shift_range(packed[hover_parents], mission,
                             uniform((len(hover_parents), 1), -ranges["hover_range_m"], ranges["hover_range_m"]))
    kinds = torch.cat((torch.cat((kinds, torch.zeros((count, 1), dtype=torch.bool)), dim=1),
                       torch.cat((torch.zeros((len(hover_parents), 5), dtype=torch.bool),
                                  torch.ones((len(hover_parents), 1), dtype=torch.bool)), dim=1)))
    guided = torch.cat((guided, hover_rows[:, IN_TARGET_ATTITUDE_VALID.start] > 0.5))
    rows, parents = torch.cat((rows, hover_rows)), torch.cat((parents, hover_parents))
    labels = MemorylessTeacher(encoder, teacher_parameters).act(rows) if len(rows) else packed.new_zeros((0, 6))
    # Perturbed means changed: a drawn kind can leave the row as it was (a zero pointing vector has no rotation),
    # and an exact copy of its parent carrying a different label is not a usable row.
    changed = (rows != packed[parents]).any(dim=1)
    usable = (labels.abs() < SATURATION).all(dim=1)
    keep = changed & usable
    kept_parents = parents[keep]
    kept_phases = phases[kept_parents]
    applied = {"velocity": kinds[:, 0], "attitude": kinds[:, 1], "angular_rate": kinds[:, 2],
               "pointing": kinds[:, 3] & ~guided, "target_attitude": kinds[:, 3] & guided, "goal_arc": kinds[:, 4],
               "hover_range": kinds[:, 5]}
    report = {**relabel_settings(), "recorded_rows": int(len(packed)),
              "excluded_rows": int(len(packed) - len(candidates)), "requested": int(count),
              "hover_range_requested": int(len(hover_parents)), "kept": int(keep.sum()),
              "unchanged": int((~changed).sum()), "saturated": int((changed & ~usable).sum()),
              "guided_rows": int(guided[keep].sum()), "polar_rows_skipped": int(polar.sum()),
              "kinds_applied": {name: int(mask[keep].sum()) for name, mask in applied.items()},
              "phase_samples": {str(int(phase)): int((kept_phases == phase).sum())
                                for phase in torch.unique(kept_phases)},
              "parents_sha256": hashlib.sha256(kept_parents.to(torch.int64).numpy().tobytes()).hexdigest()}
    return rows[keep], labels[keep], kept_phases, report
