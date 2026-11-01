"""Declared position-estimate model for the estimated-state track.

The runtime has no estimated-state source yet (OBSERVATION_SOURCE accepts only truth; Group 2's target-relative
state model is unpublished), so this track conditions the chooser on a declared stand-in: a per-episode bias,
white noise and a fixed delay on the target-relative position, all per axis in metres. Defaults are a stress
setting, 5x the plan's 0.20 m 95th-percentile pose bar (bias 1.0 m, noise 0.3 m, delay 0.5 s). The chooser then
builds its own coverage belief from these estimates; it never reads the truth direction or the truth coverage map.
The flight controller remains the team's truth-state Scripted law.

Randomness comes from the model's own generator, never the global Torch stream, so the runtime's scenario
sampling (reset directions, distances) is unchanged by the chooser.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass

import torch

MODEL_VERSION = "nbv-chooser-estimated-state-v1"


@dataclass(frozen=True)
class EstimatedStateConfig:
    bias_std_m: float = 1.0
    noise_std_m: float = 0.3
    delay_s: float = 0.5

    def describe(self):
        return {"model": MODEL_VERSION, **asdict(self)}


class PositionEstimator:
    """Batched biased, noisy, delayed position estimates (N, 3)."""

    def __init__(self, config: EstimatedStateConfig, num_envs: int, device="cpu", seed=0, history_step_s=0.1):
        self.config, self.n, self.device = config, num_envs, torch.device(device)
        self.generator = torch.Generator(device=self.device)
        self.generator.manual_seed(int(seed))
        self.history_step_s = history_step_s
        self.bias = torch.zeros(num_envs, 3, device=self.device)
        self.history = None
        self.estimate = torch.zeros(num_envs, 3, device=self.device)

    def reseed(self, seed):
        self.generator.manual_seed(int(seed))

    def reset(self, position_m, rows=None):
        rows = torch.arange(self.n, device=self.device) if rows is None else rows
        draw = torch.randn(len(rows), 3, generator=self.generator, device=self.device)
        self.bias[rows] = draw * self.config.bias_std_m
        depth = max(1, int(round(self.config.delay_s / self.history_step_s)) + 1)
        if self.history is None:
            self.history = position_m.new_zeros((depth, self.n, 3)) if position_m.shape[0] == self.n else \
                torch.zeros(depth, self.n, 3, device=self.device)
        self.history[:, rows] = position_m.to(self.device)[None] if position_m.shape[0] == len(rows) else \
            position_m[rows].to(self.device)[None]
        self._publish(rows)

    def advance(self, position_m, step_s=None):
        """Record this step's truth position; the estimate is the one delay_s old, plus bias and noise."""
        steps = 1 if step_s is None else max(1, int(round(step_s / self.history_step_s)))
        for _ in range(steps):
            self.history = torch.roll(self.history, 1, dims=0)
            self.history[0] = position_m
        self._publish(torch.arange(self.n, device=self.device))

    def _publish(self, rows):
        delayed = self.history[-1, rows]
        noise = torch.randn(len(rows), 3, generator=self.generator, device=self.device) * self.config.noise_std_m
        self.estimate[rows] = delayed + self.bias[rows] + noise

    def direction(self):
        return self.estimate / self.estimate.norm(dim=1, keepdim=True).clamp_min(1e-9)
