"""Candidate features shared by surrogate training and flight inference.

Every decision sees the same 256 Fibonacci candidates the Scripted NBV planner scores, described by the same
directional coverage proxy (task_rules.visible_patch_mask). Inputs are the chooser's own view of the mission:
its unit direction from the task origin, its coverage map, the time left and the cruise rate on the shell. The
oracle track passes the truth direction and the environment's coverage map; the estimated-state track passes a
sensor estimate and the chooser's own belief map (estimated_state.py). Nothing here reads anything else.
"""
from __future__ import annotations

import math

import torch

from autonomous.environment.flight_math import fibonacci_sphere

FEATURE_VERSION = "nbv-chooser-features-v1"
CANDIDATE_FEATURES = (
    "gain", "sweep_gain", "travel", "travel_time_ratio", "alignment", "uncovered_alignment",
    "uncovered_mass", "coverage", "travel_left", "greedy_score",
)
CONTEXT_FEATURES = ("coverage", "travel_left", "uncovered_mass", "max_gain", "mean_gain", "max_sweep_gain")
SWEEP_POINTS = 6


class CandidateGeometry:
    """Fixed candidate and patch directions with their visibility table, on one device."""

    def __init__(self, view_candidates: int, coverage_patches: int, half_angle_deg: float,
                 travel_weight: float, device="cpu"):
        self.device = torch.device(device)
        self.candidates = torch.tensor(fibonacci_sphere(view_candidates), dtype=torch.float32, device=self.device)
        self.normals = torch.tensor(fibonacci_sphere(coverage_patches), dtype=torch.float32, device=self.device)
        self.cos_half_angle = math.cos(math.radians(half_angle_deg))
        self.travel_weight = float(travel_weight)
        # (C, P): the patches each candidate sees, the same rule as visible_patch_mask.
        self.candidate_visible = self.candidates @ self.normals.T >= self.cos_half_angle

    @classmethod
    def from_mission(cls, cfg, device="cpu"):
        return cls(cfg.view_candidates, cfg.coverage_patches, float(cfg.coverage_half_angle_deg),
                   float(cfg.nbv_travel_weight), device)

    def visible(self, directions: torch.Tensor) -> torch.Tensor:
        """(N, 3) unit directions -> (N, P) visible patches."""
        return directions @ self.normals.T >= self.cos_half_angle

    def selectable(self, covered: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Endpoint gain counts (N, C) and the Scripted planner's eligibility mask.

        Candidates without gain are excluded when any has gain (nbv_planner.select_next_view); the runtime replans
        at once on a goal without uncovered patches, so the chooser keeps the same eligibility.
        """
        gain = (self.candidate_visible[None] & ~covered[:, None, :]).sum(2)
        has_gain = (gain > 0).any(1, keepdim=True)
        return gain, (gain > 0) | ~has_gain

    def greedy_choice(self, direction: torch.Tensor, covered: torch.Tensor) -> torch.Tensor:
        """The Scripted NBV choice (gain fraction - travel weight x travel / pi, first maximum)."""
        gain, selectable = self.selectable(covered)
        travel = torch.acos((direction @ self.candidates.T).clamp(-1, 1)) / math.pi
        score = gain.float() / self.normals.shape[0] - self.travel_weight * travel
        return score.masked_fill(~selectable, -math.inf).argmax(1)

    def features(self, direction: torch.Tensor, covered: torch.Tensor, time_left_s: torch.Tensor,
                 rate_radps: torch.Tensor) -> dict[str, torch.Tensor]:
        """Return candidate features (N, C, F), context (N, G) and the eligibility mask (N, C)."""
        count, patches = covered.shape
        direction = direction / direction.norm(dim=1, keepdim=True).clamp_min(1e-9)
        gain, selectable = self.selectable(covered)
        gain_fraction = gain.float() / patches
        alignment = (direction @ self.candidates.T).clamp(-1, 1)
        travel_rad = torch.acos(alignment)
        travel_left = (time_left_s.clamp_min(0) * rate_radps)  # radians the chooser can still fly
        # Patches swept on the great-circle path to each candidate (interior points plus the endpoint).
        sweep = self._sweep_gain(direction, covered, travel_rad) / patches
        uncovered = (~covered).float()
        mass = uncovered.sum(1, keepdim=True)
        centroid = (uncovered @ self.normals) / mass.clamp_min(1.0)
        centroid_norm = centroid.norm(dim=1, keepdim=True)
        centroid_unit = centroid / centroid_norm.clamp_min(1e-6)
        coverage = 1.0 - mass / patches
        candidate = torch.stack([
            gain_fraction * 10.0,
            sweep * 10.0,
            travel_rad / math.pi,
            (travel_rad / travel_left.clamp_min(1e-3)[:, None]).clamp(max=2.0),
            alignment,
            centroid_unit @ self.candidates.T,
            centroid_norm.expand(-1, self.candidates.shape[0]),
            coverage.expand(-1, self.candidates.shape[0]),
            (travel_left / math.pi).clamp(max=4.0)[:, None].expand(-1, self.candidates.shape[0]),
            (gain_fraction - self.travel_weight * travel_rad / math.pi) * 10.0,
        ], dim=2)
        masked_gain = gain_fraction.masked_fill(~selectable, 0.0)
        context = torch.cat([
            coverage, (travel_left / math.pi).clamp(max=4.0)[:, None], centroid_norm,
            masked_gain.max(1, keepdim=True).values * 10.0, masked_gain.mean(1, keepdim=True) * 10.0,
            sweep.masked_fill(~selectable, 0.0).max(1, keepdim=True).values * 10.0,
        ], dim=1)
        return {"candidate": candidate, "context": context, "mask": selectable}

    def _sweep_gain(self, direction, covered, travel_rad, chunk=64):
        """Count uncovered patches visible from SWEEP_POINTS evenly spaced points of each path (N, C)."""
        out = []
        steps = torch.arange(1, SWEEP_POINTS + 1, device=direction.device, dtype=direction.dtype) / SWEEP_POINTS
        for start in range(0, direction.shape[0], chunk):
            u = direction[start:start + chunk]
            theta = travel_rad[start:start + chunk]                    # (n, C)
            sin_theta = torch.sin(theta).clamp_min(1e-4)
            # Slerp weights (n, C, K); a near-antipodal candidate keeps its finite great-circle arc.
            a = torch.sin((1 - steps) * theta[..., None]) / sin_theta[..., None]
            b = torch.sin(steps * theta[..., None]) / sin_theta[..., None]
            points = a[..., None] * u[:, None, None, :] + b[..., None] * self.candidates[None, :, None, :]
            points = points / points.norm(dim=3, keepdim=True).clamp_min(1e-9)
            seen = (points @ self.normals.T >= self.cos_half_angle).any(2)   # (n, C, P)
            out.append((seen & ~covered[start:start + chunk, None, :]).sum(2).float())
        return torch.cat(out, 0)
