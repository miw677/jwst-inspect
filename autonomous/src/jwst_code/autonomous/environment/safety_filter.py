"""Runtime assurance for every policy: a control-barrier-function filter between the policy and the actuators.

Before a command reaches the actuators, check that it keeps the inspector outside the keep-out sphere, inside the
allowed range, below the speed limit and below the spin-rate limit; when it does not, replace it with the closest
command that does. This is an active-set invariance filter: each limit is a barrier function h(x) >= 0 whose rate
must satisfy dh/dt >= -gain * h, which is linear in the command, and the closest admissible command is found by
projecting onto the half-spaces and the actuator limits (Dykstra's alternating projections, a fixed number of
passes). The two distance barriers are braking barriers, sqrt(2 a_brake (distance to the boundary)) + the speed
toward it, so the inspector can always stop in time with a fraction of its thrust.

The filter is policy-independent: Scripted, BC, PPO and manual commands pass through the same check, in the
environment, at the actuator boundary. It reads the inspector's own navigation state (position, velocity, attitude,
spin) at the control step and predicts it across the commands already queued by actuation latency, so a command is
judged at the moment it will act. It records every intervention, and it never changes what counts as a violation:
keep-out, range, speed and spin are still measured on the physical state at every step. Read in order: settings,
geometry and prediction, the four barriers, the projection, then the per-step record.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import torch

from autonomous.environment.definitions import (
    SAFETY_FILTER_CONSTRAINT_BITS as CONSTRAINT_BITS, validate_safety_filter_settings,
)


# A fixed numerical choice of the projection, not a tuning knob: enough alternating passes for three half-spaces and
# the actuator limit to converge well below the 1e-6 feasibility tolerance.
PROJECTION_PASSES = 60
# The barrier's square root needs a positive distance; inside it the barrier asks for the strongest braking.
MIN_BOUNDARY_DISTANCE_M = 0.01


@dataclass(frozen=True)
class SafetyFilterSettings:
    """Margins, limit fractions and barrier gain; read from the mission configuration (safety_filter_* fields)."""

    margin_m: float
    speed_fraction: float
    spin_fraction: float
    gain_per_s: float
    braking_fraction: float

    @classmethod
    def from_mission(cls, cfg) -> "SafetyFilterSettings":
        return cls(margin_m=float(cfg.safety_filter_margin_m), speed_fraction=float(cfg.safety_filter_speed_fraction),
                   spin_fraction=float(cfg.safety_filter_spin_fraction), gain_per_s=float(cfg.safety_filter_gain_per_s),
                   braking_fraction=float(cfg.safety_filter_braking_fraction))


def _rows(value: Any, like: torch.Tensor) -> torch.Tensor:
    """A scalar or per-environment configuration value as an (N,) tensor matching `like`."""
    tensor = torch.as_tensor(value, dtype=like.dtype, device=like.device)
    return tensor.expand(like.shape[0]).clone() if tensor.ndim == 0 else tensor.reshape(-1).clone()


def _rotation_matrices(quaternion_xyzw: torch.Tensor) -> torch.Tensor:
    """(N, 3, 3) body-to-world rotations from XYZW unit quaternions."""
    q = quaternion_xyzw / torch.linalg.norm(quaternion_xyzw, dim=1, keepdim=True).clamp_min(1e-12)
    x, y, z, w = q.unbind(dim=1)
    return torch.stack((
        torch.stack((1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)), dim=1),
        torch.stack((2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)), dim=1),
        torch.stack((2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)), dim=1),
    ), dim=1)


class RuntimeAssuranceFilter:
    """Filter normalized (N, 6) world-axis force/torque commands; keep the latest per-row record for telemetry."""

    def __init__(self, cfg, *, external_acceleration=None):
        """cfg is the mission configuration; external_acceleration(position, velocity) adds known forces (CW)."""
        validate_safety_filter_settings(cfg.safety_filter, cfg.safety_filter_margin_m,
                                        cfg.safety_filter_speed_fraction, cfg.safety_filter_spin_fraction,
                                        cfg.safety_filter_gain_per_s, cfg.safety_filter_braking_fraction)
        if cfg.safety_filter == "off":
            raise ValueError("The safety filter is off; the environment must not construct it")
        self.cfg = cfg
        self.settings = SafetyFilterSettings.from_mission(cfg)
        self.external_acceleration = external_acceleration
        self.vector_limited = cfg.thruster_model is not None  # valves saturate the force vector, not each axis
        self.last: dict[str, torch.Tensor] | None = None

    # ------------------------------------------------------------------------------------------------
    # Prediction across the actuator queue
    # ------------------------------------------------------------------------------------------------
    def _inertia(self, quaternion_xyzw: torch.Tensor) -> torch.Tensor:
        """(N, 3, 3) world inertia: the body tensor rotated to world axes, or the scalar inertia times identity."""
        n = quaternion_xyzw.shape[0]
        tensor = getattr(self.cfg, "inertia_tensor_body_kgm2", None)
        if tensor is None:
            scalar = _rows(self.cfg.inertia_kgm2, quaternion_xyzw[:, 0])
            return torch.eye(3, dtype=quaternion_xyzw.dtype, device=quaternion_xyzw.device).expand(n, 3, 3) \
                * scalar[:, None, None]
        body = torch.as_tensor(tensor, dtype=quaternion_xyzw.dtype, device=quaternion_xyzw.device).expand(n, 3, 3)
        rotation = _rotation_matrices(quaternion_xyzw)
        return rotation @ body @ rotation.transpose(1, 2)

    def _limits(self, like: torch.Tensor) -> dict[str, torch.Tensor]:
        cfg = self.cfg
        return {
            "mass": _rows(cfg.mass_kg, like), "thrust": _rows(cfg.max_thrust_n, like),
            "torque": _rows(cfg.max_torque_nm, like), "keepout": _rows(cfg.keepout_m, like),
            "max_range": _rows(cfg.max_range_m, like), "speed": _rows(cfg.velocity_limit_mps, like),
            "spin": _rows(cfg.angular_velocity_limit_radps, like), "dt": _rows(cfg.dt_s, like),
        }

    def _predict(self, state, queued: torch.Tensor, limits, inertia_inverse, inertia):
        """Advance position, velocity and spin across the already-queued commands (L, N, 6), one control step each."""
        position = state.position_m.to(queued.dtype).clone()
        velocity = state.linear_velocity_mps.to(queued.dtype).clone()
        spin = state.angular_velocity_radps.to(queued.dtype).clone()
        dt = limits["dt"][:, None]
        for command in queued:
            acceleration = command[:, :3] * (limits["thrust"] / limits["mass"])[:, None]
            if self.external_acceleration is not None:
                acceleration = acceleration + self.external_acceleration(position, velocity).to(queued.dtype)
            position = position + velocity * dt + 0.5 * acceleration * dt * dt
            velocity = velocity + acceleration * dt
            torque = command[:, 3:] * limits["torque"][:, None]
            gyroscopic = torch.linalg.cross(spin, (inertia @ spin[:, :, None])[:, :, 0])
            spin = spin + (inertia_inverse @ (torque - gyroscopic)[:, :, None])[:, :, 0] * dt
        return position, velocity, spin

    # ------------------------------------------------------------------------------------------------
    # Barriers and projection
    # ------------------------------------------------------------------------------------------------
    def filter(self, actions: torch.Tensor, state, queued: torch.Tensor | None = None) -> torch.Tensor:
        """Return admissible commands; rows that already satisfy every barrier are returned unchanged.

        actions are the policy's normalized commands (N, 6) after the actuator clamp; state is the inspector's
        TargetRelativeState at this control step; queued holds the commands (L, N, 6) that act before these ones.
        """
        dtype = actions.dtype if actions.is_floating_point() else torch.float32
        commands = actions.to(dtype)
        n = commands.shape[0]
        if queued is None:
            queued = commands.new_zeros((0, n, 6))
        limits = self._limits(commands[:, 0])
        settings = self.settings
        inertia = self._inertia(state.quaternion_xyzw.to(dtype))
        inertia_inverse = torch.linalg.inv(inertia)
        position, velocity, spin = self._predict(state, queued.to(dtype), limits, inertia_inverse, inertia)

        # Geometry at the moment the new command starts to act.
        range_m = torch.linalg.norm(position, dim=1).clamp_min(1e-9)
        radial = position / range_m[:, None]
        radial_speed = (velocity * radial).sum(dim=1)
        tangential_sq = ((velocity * velocity).sum(dim=1) - radial_speed ** 2).clamp_min(0.0)
        centripetal = tangential_sq / range_m
        external = (self.external_acceleration(position, velocity).to(dtype)
                    if self.external_acceleration is not None else torch.zeros_like(position))
        external_radial = (external * radial).sum(dim=1)
        force_scale = limits["thrust"] / limits["mass"]           # m/s^2 per unit normalized force
        braking = settings.braking_fraction * force_scale         # braking capacity the barriers may assume
        gain = settings.gain_per_s

        # Keep-out: h = sqrt(2 a_b (r - r_ko)) + v_r >= 0  =>  n.a >= b_keepout.
        clearance = (range_m - limits["keepout"] - settings.margin_m)
        distance = clearance.clamp_min(MIN_BOUNDARY_DISTANCE_M)
        root = torch.sqrt(2.0 * braking * distance)
        keepout_barrier = torch.where(clearance > 0, root, torch.zeros_like(root)) + radial_speed
        keepout_bound = (-gain * keepout_barrier - braking * radial_speed / root - centripetal - external_radial)
        # Keep-in: h = sqrt(2 a_b (r_max - r)) - v_r >= 0  =>  n.a <= b_keepin.
        room = limits["max_range"] - settings.margin_m - range_m
        room_distance = room.clamp_min(MIN_BOUNDARY_DISTANCE_M)
        room_root = torch.sqrt(2.0 * braking * room_distance)
        keepin_barrier = torch.where(room > 0, room_root, torch.zeros_like(room_root)) - radial_speed
        keepin_bound = (gain * keepin_barrier - braking * radial_speed / room_root - centripetal - external_radial)
        # Speed: h = v_s^2 - |v|^2 >= 0  =>  v.a <= b_speed.
        speed_cap = settings.speed_fraction * limits["speed"]
        speed_barrier = speed_cap ** 2 - (velocity * velocity).sum(dim=1)
        speed_bound = 0.5 * gain * speed_barrier - (velocity * external).sum(dim=1)
        # Spin: h = w_s^2 - |w|^2 >= 0  =>  (I^-1 w).tau <= gain h / 2 + w.I^-1 (w x I w).
        spin_cap = settings.spin_fraction * limits["spin"]
        spin_barrier = spin_cap ** 2 - (spin * spin).sum(dim=1)
        weighted_spin = (inertia_inverse @ spin[:, :, None])[:, :, 0]
        gyroscopic = torch.linalg.cross(spin, (inertia @ spin[:, :, None])[:, :, 0])
        spin_bound = 0.5 * gain * spin_barrier + (weighted_spin * gyroscopic).sum(dim=1)

        # Linear constraints in normalized command units: g . u <= b (keep-out written as -n . u <= -b / s).
        force_constraints = (
            ("keepout", -radial, -keepout_bound / force_scale),
            ("keepin", radial, keepin_bound / force_scale),
            ("speed", velocity, speed_bound / force_scale),
        )
        torque_constraints = (("spin", weighted_spin * limits["torque"][:, None], spin_bound),)
        force, torque = commands[:, :3], commands[:, 3:]
        filtered_force, force_mask, force_backup = self._project(force, force_constraints, radial, velocity)
        filtered_torque, torque_mask, torque_backup = self._project(torque, torque_constraints, None, spin)
        result = torch.cat((filtered_force, filtered_torque), dim=1)
        mask = force_mask | torque_mask
        mask = mask | torch.where(force_backup | torque_backup, CONSTRAINT_BITS["backup"], 0)
        changed = (result != commands).any(dim=1)
        self.last = {
            "safety_filter_active": changed,
            "safety_filter_constraints": torch.where(changed, mask, torch.zeros_like(mask)),
            "safety_filter_correction": torch.linalg.norm(result - commands, dim=1),
            "safety_filter_keepout_barrier": keepout_barrier, "safety_filter_keepin_barrier": keepin_barrier,
            "safety_filter_speed_barrier": speed_barrier, "safety_filter_spin_barrier": spin_barrier,
        }
        # Unchanged rows keep the caller's exact tensor values.
        return torch.where(changed[:, None], result.to(actions.dtype), actions)

    def _project(self, command, constraints, radial, velocity):
        """Closest command (N, 3) in every half-space g.u <= b and the actuator limit; a backup when none exists.

        Returns the command, the bitmask of constraints the original command violated, and the rows that needed
        the backup (constraints that cannot all be met inside the actuator limit).
        """
        violated = torch.zeros(command.shape[0], dtype=torch.int64, device=command.device)
        active = torch.zeros(command.shape[0], dtype=torch.bool, device=command.device)
        normals, bounds = [], []
        for name, normal, bound in constraints:
            magnitude = (normal * normal).sum(dim=1)
            usable = magnitude > 1e-18
            excess = (normal * command).sum(dim=1) - bound
            broken = usable & (excess > 0)
            violated = violated | torch.where(broken, CONSTRAINT_BITS[name], 0)
            active = active | broken
            normals.append(torch.where(usable[:, None], normal, torch.zeros_like(normal)))
            bounds.append(torch.where(usable, bound, torch.zeros_like(bound) + 1.0))
        backup = torch.zeros_like(active)
        if not bool(active.any()):
            return command, violated, backup
        sets = [("half", g, b) for g, b in zip(normals, bounds)] + [("limit", None, None)]
        x = command.clone()
        increments = [torch.zeros_like(command) for _ in sets]
        for _ in range(PROJECTION_PASSES):
            for index, (kind, normal, bound) in enumerate(sets):
                y = x + increments[index]
                if kind == "half":
                    magnitude = (normal * normal).sum(dim=1).clamp_min(1e-18)
                    excess = ((normal * y).sum(dim=1) - bound).clamp_min(0.0)
                    projected = y - (excess / magnitude)[:, None] * normal
                else:
                    projected = self._limit(y)
                increments[index] = y - projected
                x = projected
        x = self._limit(x)
        tolerance = 1e-6
        feasible = torch.ones_like(active)
        for normal, bound in zip(normals, bounds):
            scale = torch.linalg.norm(normal, dim=1).clamp_min(1e-12)
            feasible = feasible & (((normal * x).sum(dim=1) - bound) <= tolerance * scale + tolerance)
        backup = active & ~feasible
        if bool(backup.any()):
            x = torch.where(backup[:, None], self._backup(command, radial, velocity, violated), x)
        return torch.where(active[:, None], x, command), violated, backup

    def _limit(self, value: torch.Tensor) -> torch.Tensor:
        """Project onto the actuator limit: the unit box per axis (ideal), or the unit ball (valve vector limit)."""
        if not self.vector_limited:
            return value.clamp(-1.0, 1.0)
        norm = torch.linalg.norm(value, dim=1, keepdim=True)
        return value / norm.clamp_min(1.0)

    def _backup(self, command, radial, velocity, violated):
        """Brake: push away from the keep-out sphere or back from the range limit, else oppose the motion."""
        if radial is None:  # spin: oppose the angular velocity at full authority
            direction = -velocity
        else:
            keepout = (violated & CONSTRAINT_BITS["keepout"]) > 0
            keepin = (violated & CONSTRAINT_BITS["keepin"]) > 0
            direction = torch.where(keepout[:, None], radial, torch.where(keepin[:, None], -radial, -velocity))
        scale = (direction.abs().amax(dim=1, keepdim=True) if not self.vector_limited
                 else torch.linalg.norm(direction, dim=1, keepdim=True)).clamp_min(1e-12)
        braking = direction / scale
        return torch.where((direction.abs().sum(dim=1) > 0)[:, None], braking, torch.zeros_like(command))
