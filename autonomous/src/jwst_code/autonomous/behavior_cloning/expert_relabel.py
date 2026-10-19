"""Ask the Scripted teacher what it would command at states its own flights never visit (expert relabelling).

On the teacher's flights the camera lags the pointing direction by a fixed multiple of the body rate, so attitude
error and angular velocity are one degree of freedom in the recorded rows: a learner cannot tell which of them the
torque follows, nor that the force follows neither. This module owns the way out that needs no flight: perturb
stored policy inputs off that manifold and label them with the recorded teacher configuration run memorylessly
(reset before every call), which is exactly the static law the feature frame represents.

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

from autonomous.behavior_cloning.bc_model import IN_NAVIGATION_GOAL, IN_OBSERVATION, IN_POINTING, FeatureEncoder
from autonomous.controllers.scripted_controller import ScriptedFlightController
from autonomous.environment.definitions import (
    OBS_ANGULAR_VELOCITY, OBS_COVERAGE, OBS_LINEAR_VELOCITY, OBS_POSITION, OBS_QUATERNION, ScriptedControllerConfig,
)
from autonomous.environment.flight_math import rotate_vectors_xyzw


RELABEL_SCHEMA = "jwst-bc-expert-relabel-v1"
# Training-time relabelling, fixed for every entry point: per split, this share of the recorded rows is requested as
# copies; parents come from rows not in ``exclude``, so fewer are drawn when the excluded rows leave too few.
RELABEL_FRACTION = 0.25
RELABEL_KIND_PROBABILITY = 0.5            # each perturbation kind is drawn independently for every copy
RELABEL_RANGES = {"velocity_mps": 0.06,   # per world axis, uniform in +-range
                  "attitude_deg": 3.0,    # uniform in [0, range] about a random axis perpendicular to the boresight
                  "angular_rate": 0.12,   # per world axis, fraction of the angular velocity limit, uniform in +-range
                  "pointing_deg": 3.0}    # uniform in [0, range] about a random axis perpendicular to the pointing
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


def relabel_settings():
    """The fixed training-time relabelling rule, recorded in every training report and policy checkpoint."""
    return {"schema": RELABEL_SCHEMA, "fraction": RELABEL_FRACTION, "kind_probability": RELABEL_KIND_PROBABILITY,
            "ranges": dict(RELABEL_RANGES), "saturation": SATURATION}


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


def shift_coverage(packed, delta):
    """Change the stored coverage fraction (which neither the frame nor the teacher reads)."""
    out = packed.clone()
    out[:, COVERAGE] += delta
    return out


# ---- the memoryless teacher and training-time relabelling --------------------------------------------------
class MemorylessTeacher:
    """The recorded Scripted configuration queried as a static state-to-command map: reset before every call."""

    def __init__(self, encoder, teacher_parameters):
        self.encoder = encoder
        self.controller = ScriptedFlightController(encoder.mission, ScriptedControllerConfig(**teacher_parameters))

    @torch.inference_mode()
    def act(self, packed):
        """Commands for stored policy-input rows (N, 38), evaluated in batches with a reset before each."""
        outputs = []
        for start in range(0, len(packed), RELABEL_BATCH):
            self.controller.reset()
            outputs.append(self.controller.act(**self.encoder.unpack(packed[start:start + RELABEL_BATCH])))
        return torch.cat(outputs) if outputs else packed.new_zeros((0, 6))


def relabel_perturbed_rows(encoder, teacher_parameters, inputs, phases, *, generator, exclude=None):
    """Copy a seeded sample of recorded rows, perturb each copy off the teacher's manifold and relabel it.

    ``inputs`` (N, 38) and ``phases`` (N,) are the recorded rows of one split; ``exclude`` lists row indices that
    may not serve as parents (the gate's probe rows). Copies left identical to their parent (no kind drawn, or none
    that changed the row) or whose teacher command saturates are dropped; ``kinds_applied`` counts the kinds drawn
    for the kept copies. Parents come from every recorded phase and the copies keep their parent's phase. Returns
    ``(inputs, labels, phases, report)``.
    """
    packed = torch.as_tensor(inputs, dtype=torch.float32).cpu()
    phases = torch.as_tensor(phases).reshape(-1).cpu()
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
    rows = rotate_pointing(rows, perpendicular_axis(pointing_unit(rows), uniform((count, 1), 0.0, 2 * math.pi)),
                           masked(uniform((count, 1), 0.0, ranges["pointing_deg"]), 3))
    labels = MemorylessTeacher(encoder, teacher_parameters).act(rows) if count else packed.new_zeros((0, 6))
    # Perturbed means changed: a drawn kind can leave the row as it was (a zero pointing vector has no rotation),
    # and an exact copy of its parent carrying a different label is not a usable row.
    changed = (rows != packed[parents]).any(dim=1)
    usable = (labels.abs() < SATURATION).all(dim=1)
    keep = changed & usable
    kept_parents = parents[keep]
    kept_phases = phases[kept_parents]
    report = {**relabel_settings(), "recorded_rows": int(len(packed)),
              "excluded_rows": int(len(packed) - len(candidates)), "requested": int(count), "kept": int(keep.sum()),
              "unchanged": int((~changed).sum()), "saturated": int((changed & ~usable).sum()),
              "kinds_applied": {name: int(kinds[keep, index].sum())
                                for index, name in enumerate(("velocity", "attitude", "angular_rate", "pointing"))},
              "phase_samples": {str(int(phase)): int((kept_phases == phase).sum())
                                for phase in torch.unique(kept_phases)},
              "parents_sha256": hashlib.sha256(kept_parents.to(torch.int64).numpy().tobytes()).hexdigest()}
    return rows[keep], labels[keep], kept_phases, report
