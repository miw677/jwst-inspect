"""Batched exported viewpoint goals: a geometric twin of the regional planner's view arrival for GPU flights.

The regional planner (segment_nbv_planner) needs one labelled single-vehicle scene and selects its own views. Batched
learning flights receive their goals from the caller instead: one safe-shell direction, aim point and optical up per
row. This module owns only that per-row state, its navigation/pointing/attitude overrides, the arrival, dwell and
timeout proxy, and the telemetry.jsonl fields. It never selects a goal, measures coverage or starts a Hover; the
caller (the batch scenario scheduler) decides what follows each event. Read in order: idle record, construction and
lifecycle, guidance overrides, per-step update.
"""
from __future__ import annotations

import math

import torch

from autonomous.environment.definitions import (
    OBS_POSITION, OBS_QUATERNION, VIEWPOINT_EVENT_FIELDS, MissionPhase,
)
from autonomous.environment.flight_math import rotate_vectors_xyzw
from autonomous.environment.segment_nbv_planner import GOAL_DWELL_S, GOAL_REACHED_DISTANCE_M, GOAL_TIMEOUT_S
from autonomous.environment.surface_survey import aim_camera_rotation_batch, pole_guided_optical_up


def idle_viewpoint_telemetry(num_envs: int, device) -> dict[str, torch.Tensor]:
    """Viewpoint jsonl fields for flights without exported goals: inactive, id -1, NaN geometry, no events."""
    def zeros(dtype):
        return torch.zeros(num_envs, dtype=dtype, device=device)

    return {
        "viewpoint_active": zeros(torch.bool), "viewpoint_final": zeros(torch.bool),
        "viewpoint_id": zeros(torch.long) - 1, "viewpoint_request_id": zeros(torch.long),
        "viewpoint_arc_m": zeros(torch.float64) * math.nan,
        "viewpoint_attitude_error_deg": zeros(torch.float64) * math.nan,
        "viewpoint_dwell_s": zeros(torch.float64), "viewpoint_completed_count": zeros(torch.long),
        **{name: zeros(torch.bool) for name in VIEWPOINT_EVENT_FIELDS},
    }


def _norm(vector: torch.Tensor) -> torch.Tensor:
    """Row norms of (N, k) vectors, as a plain square root of the summed squares."""
    return torch.sqrt((vector * vector).sum(dim=1))


def _matrix_quaternion_xyzw(matrix: torch.Tensor) -> torch.Tensor:
    """flight_math.rotation_matrix_to_quaternion_xyzw without its boolean-mask writes, which sync a CUDA batch.

    Every row evaluates the same four branch formulas and takes its own branch with torch.where, so the values are
    bitwise identical to the shared conversion.
    """
    m00, m01, m02 = matrix[:, 0, 0], matrix[:, 0, 1], matrix[:, 0, 2]
    m10, m11, m12 = matrix[:, 1, 0], matrix[:, 1, 1], matrix[:, 1, 2]
    m20, m21, m22 = matrix[:, 2, 0], matrix[:, 2, 1], matrix[:, 2, 2]
    trace = m00 + m11 + m22
    trace_case = trace > 0.0
    x_case = (~trace_case) & (m00 > m11) & (m00 > m22)
    y_case = (~trace_case) & (~x_case) & (m11 > m22)
    scale = 2.0 * torch.sqrt((trace + 1.0).clamp_min(1e-12))
    w_branch = torch.stack(((m21 - m12) / scale, (m02 - m20) / scale, (m10 - m01) / scale, 0.25 * scale), dim=1)
    scale = 2.0 * torch.sqrt((1.0 + m00 - m11 - m22).clamp_min(1e-12))
    x_branch = torch.stack((0.25 * scale, (m01 + m10) / scale, (m02 + m20) / scale, (m21 - m12) / scale), dim=1)
    scale = 2.0 * torch.sqrt((1.0 + m11 - m00 - m22).clamp_min(1e-12))
    y_branch = torch.stack(((m01 + m10) / scale, 0.25 * scale, (m12 + m21) / scale, (m02 - m20) / scale), dim=1)
    scale = 2.0 * torch.sqrt((1.0 + m22 - m00 - m11).clamp_min(1e-12))
    z_branch = torch.stack(((m02 + m20) / scale, (m12 + m21) / scale, 0.25 * scale, (m10 - m01) / scale), dim=1)
    quaternion = torch.where(trace_case[:, None], w_branch, torch.where(
        x_case[:, None], x_branch, torch.where(y_case[:, None], y_branch, z_branch)))
    return quaternion / torch.linalg.norm(quaternion, dim=1, keepdim=True).clamp_min(1e-12)


class ViewpointGoals:
    """Per-row exported view goals on the task device; a geometric proxy for the planner's measured target view.

    A goal is the shell position direction x standoff_m, an aim point on the target and the calibrated optical up
    at that view. Arrival means within GOAL_REACHED_DISTANCE_M of the goal position in INSPECT. A goal completes
    after GOAL_DWELL_S of continuous arrival once, on some 1 s measurement step inside the radius, the camera was
    aligned with the aim point (the stand-in for the planner actually seeing its target sample). Goal age counts
    INSPECT steps up to GOAL_TIMEOUT_S; Hover and retreat freeze both timers, and leaving the radius resets the dwell.
    A completed goal stays active (navigation, pointing, attitude) until the caller replaces or releases it.
    """

    # Every per-row tensor; the environment freezes these for retired batch rows.
    EPISODE_FIELDS = (
        "active", "final", "completed", "timed_out", "viewpoint_id", "request_id", "direction", "aim_m",
        "optical_up", "age_s", "dwell_s", "observed", "completed_count", "superseded_event",
        "target_valid", "target_quaternion",
    )

    def __init__(self, camera, num_envs: int, device) -> None:
        """Validate the optical mount (camera_rotation optical->body, camera_offset_m in body metres) and allocate."""
        values = [camera.get(name) if isinstance(camera, dict) else getattr(camera, name, None)
                  for name in ("camera_rotation", "camera_offset_m")]
        if any(value is None for value in values):
            raise ValueError("Invalid optical camera calibration")
        rotation, offset = (torch.as_tensor(value, dtype=torch.float64) for value in values)
        if (rotation.shape != (3, 3) or offset.shape != (3,) or not torch.isfinite(rotation).all()
                or not torch.isfinite(offset).all()
                or not torch.allclose(rotation.T @ rotation, torch.eye(3, dtype=torch.float64), atol=1e-6)
                or abs(float(torch.linalg.det(rotation)) - 1) > 1e-6):
            raise ValueError("Invalid optical camera calibration")
        self.num_envs, self.device = num_envs, torch.device(device)
        self.camera_rotation, self.camera_offset_m = rotation.to(self.device), offset.to(self.device)

        def zeros(*shape, dtype=torch.float64):
            return torch.zeros(*shape, dtype=dtype, device=self.device)

        self.active, self.final, self.completed, self.timed_out = (zeros(num_envs, dtype=torch.bool) for _ in range(4))
        self.observed, self.superseded_event, self.target_valid = (zeros(num_envs, dtype=torch.bool) for _ in range(3))
        self.viewpoint_id = zeros(num_envs, dtype=torch.long) - 1
        self.request_id, self.completed_count = zeros(num_envs, dtype=torch.long), zeros(num_envs, dtype=torch.long)
        self.direction, self.aim_m, self.optical_up = zeros(num_envs, 3), zeros(num_envs, 3), zeros(num_envs, 3)
        self.age_s, self.dwell_s = zeros(num_envs), zeros(num_envs)
        self.target_quaternion = zeros(num_envs, 4)

    # ====================================================================================================
    # GOAL LIFECYCLE
    # ====================================================================================================
    def reset(self, env_ids) -> None:
        """Clear selected episodes, including their request and completion counters."""
        for name in self.EPISODE_FIELDS:
            getattr(self, name)[env_ids] = 0
        self.viewpoint_id[env_ids] = -1

    def assign(self, rows, direction, aim_m, optical_up, final, viewpoint_id, standoff_m) -> torch.Tensor:
        """Write new goals on rows (N,) and return the rows written; non-finite or unsolvable goals are refused.

        direction (N, 3) need not be unit length; aim_m and optical_up are (N, 3) target-local. optical_up None
        derives each row's up from the default-up solve at the goal, exactly as the planner's candidate rotation.
        final and viewpoint_id are scalars or (N,) tensors. Replacing an unfinished goal records it as superseded.
        """
        def rows_of(value, dtype=torch.float64, width=(3,)):
            return torch.as_tensor(value, dtype=dtype, device=self.device).expand(self.num_envs, *width)

        direction, aim = rows_of(direction), rows_of(aim_m)
        length = _norm(direction)
        written = rows & torch.isfinite(length) & (length > 1e-9) & torch.isfinite(aim).all(dim=1)
        unit = direction / torch.where(written, length, 1.)[:, None]
        if optical_up is None:
            rotation, solved = aim_camera_rotation_batch(
                self.camera_rotation, self.camera_offset_m, unit * standoff_m, aim)
            up = (rotation @ self.camera_rotation)[:, :, 1]
            written &= solved
        else:
            up = rows_of(optical_up)
            written &= torch.isfinite(up).all(dim=1) & (_norm(up) > 1e-9)
        final = rows_of(final, torch.bool, ())
        viewpoint_id = rows_of(-1 if viewpoint_id is None else viewpoint_id, torch.long, ())
        self.superseded_event |= written & self.active & ~self.completed
        self.active |= written
        self.final = torch.where(written, final, self.final)
        self.viewpoint_id = torch.where(written, viewpoint_id, self.viewpoint_id)
        self.request_id += written.long()
        for name, value in (("direction", unit), ("aim_m", aim), ("optical_up", up)):
            setattr(self, name, torch.where(written[:, None], value, getattr(self, name)))
        self._restart(written)
        return written

    def release(self, rows) -> torch.Tensor:
        """Deactivate goals on rows (N,); return the rows that had one. An unfinished goal is recorded superseded."""
        released = rows & self.active
        self.superseded_event |= released & ~self.completed
        self.active &= ~released
        self.final &= ~released
        self.viewpoint_id = torch.where(released, -1, self.viewpoint_id)
        self._restart(released)
        return released

    def _restart(self, rows) -> None:
        """Start a goal's arrival evidence and timers from zero; episode counters are kept."""
        for name in ("completed", "timed_out", "observed", "target_valid"):
            getattr(self, name).masked_fill_(rows, False)
        for name in ("age_s", "dwell_s"):
            getattr(self, name).masked_fill_(rows, 0.)

    def final_completed(self) -> torch.Tensor:
        """Rows whose active final goal is complete: only a new goal or a release leaves their Hover."""
        return self.active & self.final & self.completed

    # ====================================================================================================
    # GUIDANCE OVERRIDES (SAME FORMULAS AS THE LIVE REGIONAL PATH)
    # ====================================================================================================
    def navigation(self, navigation, radial, phase):
        """Radial hold on goal rows, the goal direction while inspecting; other rows keep Total NBV unchanged."""
        navigation = torch.where(self.active[:, None], radial.to(navigation.dtype), navigation)
        guided = self.active & (phase == MissionPhase.INSPECT)
        return torch.where(guided[:, None], self.direction.to(navigation.dtype), navigation)

    def pointing_target(self, target, position_dtype, quaternion, phase):
        """Aim the optical centre, not the body origin, at the goal's aim point in Inspect and Hover."""
        pointed = self.active & ((phase == MissionPhase.INSPECT) | (phase == MissionPhase.HOVER))
        offset = self.camera_offset_m.to(position_dtype).expand(self.num_envs, -1)
        points = self.aim_m.to(position_dtype) - rotate_vectors_xyzw(quaternion, offset)
        return torch.where(pointed[:, None], points, target)

    def target_attitude(self, observation, phase, max_range_m):
        """Return valid rows, target body quaternions (N, 4) in the observation dtype, and pole-cap rows.

        Position and attitude come from this observation exactly as the regional controller reads them. The pole
        cap starts the optical up from the current camera up near the sightline singularity (planner rule). Rows
        that are not pointed at a goal, or whose solve fails, are invalid and carry the identity quaternion.
        """
        position = observation[:, OBS_POSITION] * max_range_m
        raw = observation[:, OBS_QUATERNION]
        current = raw / torch.linalg.norm(raw, dim=1, keepdim=True).clamp_min(1e-12)
        pointed = self.active & ((phase == MissionPhase.INSPECT) | (phase == MissionPhase.HOVER))
        up, polar_cap = pole_guided_optical_up(self.camera_rotation, self.optical_up, position, self.aim_m, current)
        rotation, solved = aim_camera_rotation_batch(self.camera_rotation, self.camera_offset_m, position,
                                                     self.aim_m, up)
        valid = pointed & solved
        quaternion = _matrix_quaternion_xyzw(rotation.to(observation.dtype))
        identity = torch.zeros_like(quaternion)
        identity[:, 3] = 1
        quaternion = torch.where(valid[:, None], quaternion, identity)
        # Kept for the step's attitude-error diagnostic only; controllers receive the returned values.
        self.target_valid, self.target_quaternion = valid.clone(), quaternion.to(torch.float64)
        return valid, quaternion, polar_cap & valid

    # ====================================================================================================
    # PER-STEP ARRIVAL, DWELL AND TIMEOUT
    # ====================================================================================================
    def update(self, position, quaternion, phase, aligned, measured, terminated, standoff_m, dt_s):
        """Advance one evaluated control step and return its jsonl fields (VIEWPOINT_STEP/EVENT_FIELDS).

        Only unfinished goals in INSPECT advance. The dwell and age use the planner's float64 seconds arithmetic,
        so they cross GOAL_DWELL_S and GOAL_TIMEOUT_S on the same step. The timeout is reported once and the goal is
        kept; reached fires on the first step of each arrival streak.
        """
        position = position.to(torch.float64)
        pending = self.active & (phase == MissionPhase.INSPECT) & ~terminated & ~self.completed
        reached = _norm(position - self.direction * standoff_m) <= GOAL_REACHED_DISTANCE_M
        previous = self.dwell_s
        self.dwell_s = torch.where(pending, torch.where(reached, previous + dt_s, 0.), previous)
        self.age_s = torch.where(pending, self.age_s + dt_s, self.age_s)
        self.observed |= pending & reached & aligned & measured
        reached_event = pending & reached & (previous == 0)
        completed_event = pending & (self.dwell_s >= GOAL_DWELL_S) & self.observed
        timeout_event = pending & ~completed_event & ~self.timed_out & (self.age_s >= GOAL_TIMEOUT_S)
        self.timed_out |= timeout_event
        self.completed |= completed_event
        self.completed_count += completed_event.long()

        # Arc to the goal on the shell (the regional braking formula) and the full target-attitude error.
        radial = position / _norm(position).clamp_min(1e-9)[:, None]
        cosine = (radial * self.direction).sum(dim=1).clamp(-1, 1)
        arc = torch.atan2(_norm(torch.linalg.cross(radial, self.direction, dim=1)), cosine) * standoff_m
        current = quaternion.to(torch.float64)
        current = current / _norm(current).clamp_min(1e-12)[:, None]
        alignment = (current * self.target_quaternion).sum(dim=1).abs().clamp(0, 1)
        error = torch.rad2deg(2 * torch.acos(alignment))
        nan = torch.full_like(arc, math.nan)
        telemetry = {
            "viewpoint_active": self.active.clone(), "viewpoint_final": self.final.clone(),
            "viewpoint_id": self.viewpoint_id.clone(), "viewpoint_request_id": self.request_id.clone(),
            "viewpoint_arc_m": torch.where(self.active, arc, nan),
            "viewpoint_attitude_error_deg": torch.where(self.active & self.target_valid, error, nan),
            "viewpoint_dwell_s": self.dwell_s.clone(), "viewpoint_completed_count": self.completed_count.clone(),
            "viewpoint_reached_event": reached_event, "viewpoint_completed_event": completed_event,
            "viewpoint_timeout_event": timeout_event, "viewpoint_superseded_event": self.superseded_event.clone(),
        }
        self.superseded_event.zero_()
        return telemetry

