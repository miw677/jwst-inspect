"""Christian's 192-view inspection task behind the viewpoint policy's episode interface, so our behaviour cloning, PPO
and evaluation (autonomous.viewpoint_policy.learn) run on it unchanged.

What differs from the policy's own task (env.ViewpointEpisodes, whose observation code is reused as it is):
- candidates: all of his 192 views in every episode (the base class draws them in a random order), the start at a
  random one of them (his missions start away from the target and fly in first; the acquisition is not modelled);
- costs in seconds from his flight model (cnav_task.move_time along the shell arc between views, plus his settle and
  dwell per view); the episode budget is his mission time; a view is admissible only while the time left covers the
  move there and the move home from there, and only within his decision limit;
- reward and truth: his geometric coverage, the area-weighted share of each component's external samples covered,
  averaged over his 4 components (cnav_task.Task); the truth-informed expert is the base class's (most new coverage
  per second, among admissible views);
- observation: the base class's layout from our segmenters' features of each view's image (8 families), the views'
  directions on his shell (rotated by a random target attitude per episode unless rotate is off), his cameras' axes,
  and the time left as the budget fraction.
Settings reuse env.EpisodeSettings: travel_budget_m is read as the mission time in seconds and view_cost_m as the
per-view settle and dwell in seconds (cnav_settings builds them from his config).
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import torch

from autonomous.viewpoint_policy.atlas import FEATURE_SIZE, Atlas
from autonomous.viewpoint_policy.env import EpisodeSettings, ViewpointEpisodes
from cnav_raster import look_rotation
from cnav_task import Task


def cnav_atlas(task: Task, features: dict) -> Atlas:
    """His views as an Atlas: shell directions, his visibility, his components as the sample regions (0..3), the
    camera axes of his cameras (aimed at each view's aim point, no roll), and features {model: {variant: (192, 24)}}."""
    offset = task.positions - task.center
    directions = offset / np.linalg.norm(offset, axis=1, keepdims=True)
    axes = np.stack([look_rotation(p, a)[:, :2].T for p, a in zip(task.positions, task.aims)])     # (D, 2, 3)
    for model, variants in features.items():
        for variant, values in variants.items():
            if np.asarray(values).shape != (len(directions), FEATURE_SIZE):
                raise ValueError(f"features {model}/{variant} must be ({len(directions)}, {FEATURE_SIZE})")
    return Atlas(directions, float(np.linalg.norm(offset, axis=1).mean()), task.visible.astype(bool),
                 task.groups.astype(np.int64), features, {"source": "cnav_task (Christian's atlas)"}, axes)


def cnav_settings(task: Task, max_time_s: float | None = None, **overrides) -> EpisodeSettings:
    """EpisodeSettings for his task: every view a candidate, his mission time and per-view overhead (seconds)."""
    return EpisodeSettings(candidates=len(task.positions),
                           travel_budget_m=float(max_time_s or task.config["flight"]["max_time_s"]),
                           view_cost_m=float(task.overhead_s), **overrides)


class CnavEpisodes(ViewpointEpisodes):
    def __init__(self, task: Task, atlas: Atlas, model: str, settings: EpisodeSettings, device="cpu"):
        if settings.candidates != atlas.size:
            raise ValueError("his task offers every view in every episode: candidates must equal the atlas size")
        super().__init__(atlas, model, settings, device)
        t = lambda value: torch.as_tensor(np.asarray(value), dtype=torch.float32, device=self.device)
        self.task = task
        self.move_s = t(task.move_s)                                                   # (D, D) seconds
        self.home = int(task.home)
        self.max_decisions = int(task.max_decisions)
        share = np.zeros((len(task.groups), len(task.components)), dtype=np.float64)
        share[np.arange(len(task.groups)), task.groups] = task.weights / task.denominators[task.groups]
        self.share = t(share)                                                          # (S, 4)
        self.value = t(task.value)                                                     # (S,)

    def reset(self, seeds, first=None) -> None:
        """New episodes; first (one view per seed) starts each at that view (vp_producer: where the mission arrives)."""
        super().reset(seeds) if first is None else super().reset(seeds, first=first)
        self.budget = self.budget - self.settings.view_cost_m        # the start view's settle and dwell take time too
        self.done = ~self.mask().any(1)

    def _pose(self) -> torch.Tensor:
        return self.subset[torch.arange(self.n, device=self.device), self.current]

    def move_cost(self) -> torch.Tensor:
        """(N, K) seconds from the current view to each candidate, settle and dwell included."""
        rows = self.move_s[self._pose()]                                               # (N, D)
        return torch.gather(rows, 1, self.subset) + self.settings.view_cost_m

    def home_cost(self) -> torch.Tensor:
        """(N, K) seconds from each candidate back home."""
        return self.move_s[self.subset, self.home]

    def mask(self) -> torch.Tensor:
        """(N, K) unvisited candidates whose move and return home fit in the time left, within the decision limit."""
        fits = self.move_cost() + self.home_cost() <= self.budget[:, None]
        return (~self.visited) & fits & (self.steps < self.max_decisions)[:, None]

    def region_coverage(self) -> torch.Tensor:
        return self.covered @ self.share                                               # (N, 4)

    def coverage(self) -> torch.Tensor:
        return self.region_coverage().mean(1)

    def candidate_gain(self) -> torch.Tensor:
        every = ((1.0 - self.covered) * self.value) @ self.visible.T                   # (N, D)
        return torch.gather(every, 1, self.subset)

    def mission_s(self) -> torch.Tensor:
        """Seconds used so far plus the move home (the first view's settle and dwell included)."""
        return self.travel + self.settings.view_cost_m + self.move_s[self._pose(), self.home]


def cnav_episode_results(env: CnavEpisodes) -> list[dict]:
    """One row per episode on his task: his geometric coverage (mean of the 4 components and each), targets met,
    views, the mission time including the return home, and the views flown in order."""
    regions = env.region_coverage().cpu().numpy()
    subset = env.subset.cpu().numpy()
    mission = env.mission_s().cpu().numpy()
    targets = env.task.targets
    return [{"seed": int(env.seeds[n]), "coverage": float(regions[n].mean()), "views": int(env.steps[n]),
             "mission_s": float(mission[n]), "targets_met": int((regions[n] >= targets).sum()),
             **{f"coverage_{name}": float(regions[n, r]) for r, name in enumerate(env.task.components)},
             "poses": " ".join(str(int(subset[n, k])) for k in env.path[n])}
            for n in range(env.n)]


def load_features(path: Path) -> dict:
    """{model: {variant: (192, 24)}} from an npz with keys features__<model>__<variant>."""
    out = {}
    with np.load(path) as data:
        for key in data.files:
            if key.startswith("features__"):
                _, model, variant = key.split("__")
                out.setdefault(model, {})[variant] = data[key].astype(np.float32)
    return out
