"""Allocate body wrenches to nonnegative valves using verified pure-axis solutions.

The profile contains twelve maximum pure-axis allocations, solved offline with bounded linear programs.
Their convex mixtures are feasible without a solver in the flight loop. Translation and attitude reserve
equal capacity; norm limits guarantee feasibility in every body orientation. Pulse widths and fuel are
resolved per control interval: PhysX receives the interval-average wrench, not instantaneous valve pulses.
"""
from __future__ import annotations

import math

import numpy as np


def actuator_envelope(model: dict) -> tuple[float, float]:
    """Verify the allocation certificate and return simultaneous isotropic force/torque budgets."""
    if model.get("schema") != "jwst-thruster-allocation-v1":
        raise ValueError("Unsupported thruster allocation model")
    matrix = np.asarray(model["wrench_body_per_valve"], dtype=float)
    basis = np.asarray(model["axis_duty_cycles"], dtype=float)
    limits = np.asarray(model["axis_limits"], dtype=float)
    thrust = np.asarray(model["thrust_per_valve_n"], dtype=float)
    count = len(model["names"])
    if (matrix.shape != (6, count) or basis.shape != (12, count) or limits.shape != (12,)
            or thrust.shape != (count,) or count < 6
            or not all(np.isfinite(a).all() for a in (matrix, basis, limits, thrust))
            or np.any(limits <= 0) or np.any(thrust <= 0)
            or basis.min() < -1e-9 or basis.max() > 1 + 1e-9):
        raise ValueError("Invalid thruster allocation dimensions or bounds")
    axes = np.repeat(np.eye(6), 2, axis=0) * np.tile([1, -1], 6)[:, None]
    if not np.allclose(basis @ matrix.T, axes * limits[:, None], atol=1e-9, rtol=1e-7):
        raise ValueError("Thruster certificate does not produce the declared pure-axis wrenches")
    if not np.allclose(np.linalg.norm(matrix[:3], axis=0), thrust, atol=1e-9):
        raise ValueError("Thruster force columns disagree with valve ratings")
    for field in ("minimum_on_time_s", "minimum_impulse_ns", "specific_impulse_s", "propellant_kg"):
        if not math.isfinite(model[field]) or model[field] <= 0:
            raise ValueError(f"Invalid thruster {field}")
    if not math.isfinite(model["command_delay_s"]) or model["command_delay_s"] < 0:
        raise ValueError("Invalid valve command delay")
    share = model["translation_share"]
    if not math.isfinite(share) or not 0 < share < 1:
        raise ValueError("Translation/attitude capacity must have positive shares")
    return float(limits[:6].min() * share / math.sqrt(3)), float(limits[6:].min() * (1-share) / math.sqrt(3))


class ThrusterActuation:
    """Own valve delay, pulse residuals and finite cold-gas propellant for a batch of spacecraft."""

    def __init__(self, model, count, dt_s, device):
        """Load the verified certificate on the caller's device; allocate episode-local state."""
        import torch

        actuator_envelope(model)
        self.model, self.dt_s = model, dt_s
        self.matrix = torch.tensor(model["wrench_body_per_valve"], dtype=torch.float32, device=device)
        self.basis = torch.tensor(model["axis_duty_cycles"], dtype=torch.float32, device=device)
        self.limits = torch.tensor(model["axis_limits"], dtype=torch.float32, device=device)
        self.thrust = torch.tensor(model["thrust_per_valve_n"], dtype=torch.float32, device=device)
        self.pulse_s = torch.maximum(
            torch.full_like(self.thrust, model["minimum_on_time_s"]), model["minimum_impulse_ns"] / self.thrust,
        )
        if dt_s + 1e-9 < float(self.pulse_s.max()):
            raise ValueError("Control interval is shorter than a minimum valve pulse")
        delay_steps = model["command_delay_s"] / dt_s
        self.delay_whole = math.floor(delay_steps)
        self.delay_fraction = delay_steps - self.delay_whole
        self.delay = torch.zeros(self.delay_whole + 2, count, self.thrust.numel(), device=device)
        self.residual_s = torch.zeros_like(self.delay[0])
        self.on_time_s = torch.zeros_like(self.residual_s)
        self.fuel_kg = torch.full((count,), model["propellant_kg"], dtype=torch.float64, device=device)
        self.exhausted = torch.zeros(count, dtype=torch.bool, device=device)

    def reset(self, env_ids):
        """Reset only the selected spacecraft; retain other episodes' valve and fuel history."""
        self.delay[:, env_ids] = 0
        self.residual_s[env_ids] = 0
        self.on_time_s[env_ids] = 0
        self.fuel_kg[env_ids] = self.model["propellant_kg"]
        self.exhausted[env_ids] = False

    def allocate(self, wrench_body):
        """Return bounded duty cycles; scale coupled requests together if they leave the certified hull."""
        import torch

        pairs = torch.stack((wrench_body.clamp_min(0), (-wrench_body).clamp_min(0)), dim=2).flatten(1)
        weights = pairs / self.limits
        weights = weights / weights.sum(dim=1, keepdim=True).clamp_min(1)
        return (weights @ self.basis).clamp(0, 1)

    def advance(self, wrench_body):
        """Delay valves, accumulate minimum pulses and return their physical interval-average body wrench.

        A zero delayed command cancels sub-pulse residuals. Depletion disables the entire next pulse batch
        instead of silently creating undersized pulses. Vehicle mass/inertia remain at initial wet values.
        """
        import torch

        self.delay[:-1] = self.delay[1:].clone()
        self.delay[-1] = self.allocate(wrench_body)
        recent = self.delay[-1 - self.delay_whole]
        older = self.delay[-2 - self.delay_whole]
        duty = (1 - self.delay_fraction) * recent + self.delay_fraction * older
        requested_time = duty * self.dt_s + torch.where(duty > 0, self.residual_s, 0)
        ticks = torch.floor((requested_time + 1e-8) / self.pulse_s)
        ticks = torch.minimum(ticks, torch.floor((self.dt_s + 1e-8) / self.pulse_s))
        on_time = ticks * self.pulse_s
        needed_fuel = (on_time.double() * self.thrust.double()).sum(dim=1)
        needed_fuel /= self.model["specific_impulse_s"] * 9.80665
        self.exhausted |= needed_fuel > self.fuel_kg
        on_time[self.exhausted] = 0
        self.fuel_kg -= torch.where(self.exhausted, 0, needed_fuel)
        self.residual_s = (requested_time - on_time).clamp_min(0)
        self.residual_s[self.exhausted] = 0
        self.on_time_s = on_time
        return (on_time / self.dt_s) @ self.matrix.T
