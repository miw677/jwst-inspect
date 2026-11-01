"""Decision-level training model of the Total NBV survey, calibrated to the team runtime.

Only the goal choice is learned, so training needs the survey's geometry and timing, not PhysX. This model keeps
the runtime's exact pieces (the Fibonacci candidates and patches, the 40-degree directional coverage rule, the
Scripted planner's eligibility mask, NBVPlanner's replanning triggers: arrival within the goal tolerance or a goal
with no uncovered patches left) and replaces the rigid body by a point on the stand-off shell that the Scripted
law would fly: cruise toward the goal along the great circle, velocity feedback with the Scripted gain, limited by
the vehicle's thrust-to-mass acceleration.

Calibration (calibration.py, jwst seed 50 on the workstation): INSPECT cruises at 0.5 m/s on the 27.4 m shell
(1.045 deg/s), HOLD begins 4.9 s before INSPECT and its view already counts, INSPECT begins 34.5 s after reset.
The gate's 8,000 steps are 800 s. Units: seconds, metres, radians unless a name says otherwise.
"""
from __future__ import annotations

from dataclasses import dataclass
import math

import torch

from autonomous.nbv_chooser.features import CandidateGeometry


@dataclass(frozen=True)
class SurveyTiming:
    """Runtime timing and kinematics the model reproduces (defaults: Inspector v2, Scripted defaults)."""

    episode_s: float = 800.0                  # 8,000 control steps of 0.1 s
    substep_s: float = 0.5                    # model step; triggers are checked every substep
    cruise_mps: float = 0.5                   # scripted.orbit_speed_mps
    velocity_gain_per_s: float = 0.8          # scripted.velocity_gain_per_s
    max_accel_mps2: float = 8.0 / 162.1       # mission.max_thrust_n / Inspector v2 mass
    standoffs_m: tuple[float, ...] = (27.395, 25.0)   # jwst and simple scene stand-off
    inspect_start_s: tuple[float, float] = (28.0, 46.0)
    hold_before_inspect_s: float = 4.9
    corridor_half_angle_deg: float = 20.0 * 0.6       # reset samples inside 0.6 x the approach corridor
    approach_axis: tuple[float, float, float] = (1.0, 0.0, 0.0)
    goal_tolerance_deg: float = 5.0


@dataclass(frozen=True)
class RewardWeights:
    """Reward terms; each is logged separately. Coverage uses the runtime's reward.coverage weight."""

    coverage: float = 10.0          # per unit of truth coverage gained
    target_bonus: float = 2.0       # once, when truth coverage first reaches the gate's 0.95
    discount_per_s: float = 0.997   # semi-Markov discount: earlier coverage is worth more
    coverage_target: float = 0.95


def sample_cone(generator, count, axis, half_angle_deg, device):
    """Uniform directions in a cone (same construction as flight_math.sample_directions_in_cone)."""
    axis = torch.tensor(axis, dtype=torch.float32, device=device)
    axis = axis / axis.norm()
    helper = torch.tensor((0.0, 0.0, 1.0), device=device)
    if abs(float(axis @ helper)) > 0.9:
        helper = torch.tensor((0.0, 1.0, 0.0), device=device)
    u = torch.linalg.cross(axis, helper)
    u = u / u.norm()
    v = torch.linalg.cross(axis, u)
    cos_t = 1.0 - torch.rand(count, generator=generator, device=device) * (1.0 - math.cos(math.radians(half_angle_deg)))
    sin_t = (1.0 - cos_t ** 2).clamp_min(0).sqrt()
    phi = 2 * math.pi * torch.rand(count, generator=generator, device=device)
    return cos_t[:, None] * axis + sin_t[:, None] * (torch.cos(phi)[:, None] * u + torch.sin(phi)[:, None] * v)


class SurveySurrogate:
    """N independent bounded surveys advanced together; decisions are requested per row.

    Use: reset(); then loop { rows = pending_rows(); give goals with set_goals(rows, idx); step() } until done.
    chooser_inputs(rows) returns what the chooser may see: its direction estimate, its coverage map (truth on the
    oracle track, its own belief on the estimated track), time left and the cruise rate.
    """

    def __init__(self, geometry: CandidateGeometry, num_envs: int, *, timing=SurveyTiming(),
                 rewards=RewardWeights(), estimator=None, seed=0):
        self.geometry, self.timing, self.rewards = geometry, timing, rewards
        self.n, self.device = num_envs, geometry.device
        self.estimator = estimator
        self.generator = torch.Generator(device=self.device)
        self.generator.manual_seed(int(seed))
        self.cos_tolerance = math.cos(math.radians(timing.goal_tolerance_deg))

    # ---- episode state ---------------------------------------------------------------------------------
    def reset(self, *, start_direction=None, standoff_m=None, inspect_at_s=None):
        """Sample new surveys; the keyword overrides pin a recorded runtime start (calibration)."""
        t, g, n, dev = self.timing, self.generator, self.n, self.device
        self.time_s = torch.zeros(n, device=dev)
        self.u = sample_cone(g, n, t.approach_axis, t.corridor_half_angle_deg, dev)
        pick = torch.randint(len(t.standoffs_m), (n,), generator=g, device=dev)
        self.standoff = torch.tensor(t.standoffs_m, device=dev)[pick]
        low, high = t.inspect_start_s
        self.inspect_at = low + (high - low) * torch.rand(n, generator=g, device=dev)
        if start_direction is not None:
            u = torch.as_tensor(start_direction, dtype=torch.float32, device=dev).reshape(-1, 3).expand(n, 3)
            self.u = u / u.norm(dim=1, keepdim=True)
        if standoff_m is not None:
            self.standoff = torch.full((n,), float(standoff_m), device=dev)
        if inspect_at_s is not None:
            self.inspect_at = torch.full((n,), float(inspect_at_s), device=dev)
        self.velocity = torch.zeros(n, 3, device=dev)
        self.covered = torch.zeros(n, self.geometry.normals.shape[0], dtype=torch.bool, device=dev)
        self.goal_index = torch.full((n,), -1, dtype=torch.long, device=dev)
        self.pending = torch.ones(n, dtype=torch.bool, device=dev)      # reset selects the first goal
        self.done = torch.zeros(n, dtype=torch.bool, device=dev)
        self.target_time_s = torch.full((n,), math.nan, device=dev)
        self.decisions = torch.zeros(n, dtype=torch.long, device=dev)
        # Reward accumulated since each row's last decision, discounted to that decision.
        self.since_decision_s = torch.zeros(n, device=dev)
        self.pending_reward = {name: torch.zeros(n, device=dev) for name in ("coverage", "target_bonus")}
        if self.estimator is not None:
            self.estimator.reset(self.u * self.standoff[:, None])
            self.belief = torch.zeros_like(self.covered)

    @property
    def rate_radps(self):
        return self.timing.cruise_mps / self.standoff

    def coverage(self):
        return self.covered.float().mean(1)

    def chooser_view(self):
        """(direction, coverage map) the chooser sees for every row."""
        if self.estimator is None:
            return self.u, self.covered
        return self.estimator.direction(), self.belief

    def chooser_inputs(self, rows):
        direction, covered = self.chooser_view()
        return direction[rows], covered[rows], (self.timing.episode_s - self.time_s[rows]), self.rate_radps[rows]

    def pending_rows(self):
        return torch.nonzero(self.pending & ~self.done, as_tuple=False).flatten()

    def set_goals(self, rows, indices):
        self.goal_index[rows] = indices
        self.pending[rows] = False
        self.decisions[rows] += 1
        self.since_decision_s[rows] = 0.0
        for value in self.pending_reward.values():
            value[rows] = 0.0

    def take_reward(self, rows):
        """Per-term discounted reward since each row's last decision, and the discount to now."""
        terms = {name: value[rows].clone() for name, value in self.pending_reward.items()}
        return terms, self.rewards.discount_per_s ** self.since_decision_s[rows]

    # ---- one model step ------------------------------------------------------------------------------
    def step(self):
        t, dt = self.timing, self.timing.substep_s
        active = ~self.done & ~self.pending
        inspecting = active & (self.time_s >= self.inspect_at)
        observing = active & (self.time_s >= self.inspect_at - t.hold_before_inspect_s)

        # Scripted cruise toward the goal on the shell: tangent to the goal, velocity feedback, thrust limit.
        goal = self.geometry.candidates[self.goal_index.clamp_min(0)]
        tangent = goal - (goal * self.u).sum(1, keepdim=True) * self.u
        tangent = tangent / tangent.norm(dim=1, keepdim=True).clamp_min(1e-9)
        accel = t.velocity_gain_per_s * (t.cruise_mps * tangent - self.velocity)
        norm = accel.norm(dim=1, keepdim=True)
        accel = accel * (t.max_accel_mps2 / norm.clamp_min(1e-12)).clamp(max=1.0)
        velocity = self.velocity + accel * dt
        velocity = velocity - (velocity * self.u).sum(1, keepdim=True) * self.u
        speed = velocity.norm(dim=1, keepdim=True)
        heading = velocity / speed.clamp_min(1e-12)
        angle = speed * dt / self.standoff[:, None]
        new_u = torch.cos(angle) * self.u + torch.sin(angle) * heading
        new_u = new_u / new_u.norm(dim=1, keepdim=True)
        new_v = speed * (-torch.sin(angle) * self.u + torch.cos(angle) * heading)
        move = inspecting[:, None]
        self.u = torch.where(move, new_u, self.u)
        self.velocity = torch.where(move, new_v, self.velocity)
        self.time_s = torch.where(active, self.time_s + dt, self.time_s)
        self.since_decision_s = torch.where(active, self.since_decision_s + dt, self.since_decision_s)

        # Truth coverage and the reward terms, discounted to each row's last decision.
        before = self.coverage()
        self.covered |= self.geometry.visible(self.u) & observing[:, None]
        after = self.coverage()
        discount = self.rewards.discount_per_s ** self.since_decision_s
        self.pending_reward["coverage"] += self.rewards.coverage * (after - before) * discount
        reached = (after >= self.rewards.coverage_target) & torch.isnan(self.target_time_s) & active
        self.target_time_s = torch.where(reached, self.time_s, self.target_time_s)
        self.pending_reward["target_bonus"] += self.rewards.target_bonus * reached.float() * discount

        # NBVPlanner's replanning triggers (INSPECT only). Arrival is the flight controller's own report of reaching
        # its goal (truth-state Scripted); goal exhaustion is judged on the chooser's coverage map (its belief on the
        # estimated track), so a biased estimate cannot hold the inspector at a goal it has already reached.
        if self.estimator is not None:
            self.estimator.advance(self.u * self.standoff[:, None], dt)
            self.belief |= self.geometry.visible(self.estimator.direction()) & observing[:, None]
        _, covered = self.chooser_view()
        goal = self.geometry.candidates[self.goal_index.clamp_min(0)]
        arrived = (self.u * goal).sum(1) >= self.cos_tolerance
        exhausted = ~(self.geometry.candidate_visible[self.goal_index.clamp_min(0)] & ~covered).any(1)
        self.pending |= inspecting & (arrived | exhausted)
        self.done |= active & ((self.time_s >= t.episode_s - 1e-6) | self.covered.all(1))
