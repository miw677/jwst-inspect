"""Batched inspection episodes on a viewpoint atlas: a policy picks the next viewpoint from what its camera has seen
(segmentation features) and its own state, under a travel budget; the reward is the true new component coverage.

One episode, fully determined by its seed:
- K candidate poses, a random subset of the atlas directions, so the candidate layout carries no information about
  the target's attitude; the start pose is the first of them.
- A random rotation R of the frame the policy observes, standing in for an unknown target attitude: every direction
  the policy sees is R d. Poses, images and truth do not change, so a flight can fly the same episode physically.
- The image variant observed at each candidate, drawn once from the configured variants ("raster" for nominal
  training, "raster" plus "raster_dr<k>" for randomized training, "rt" or "pt" to evaluate under another renderer).
- A travel budget: a move costs the arc between the two poses on the shell plus a fixed cost per view (settling,
  dwell and capture). Unreachable and visited candidates are masked; the episode ends when no candidate is left.
- blind (a control): every image feature is zero, so the policy has only its state; a camera-reading policy must
  beat it.
- feature_floor (off at 0): a family covering less than this fraction of an image reads as absent, fraction and
  centroid 0, in every image the episodes read (training, evaluation and every variant alike). Stray pixels of a family
  otherwise count as a sighting and place a centroid.
- noise (off, None): a FeatureNoise on every candidate's features, drawn from the episode's seed on its own stream,
  so the candidates, attitude and variants are those of the same episode without it. learn.py sets it for training
  only; evaluation reads the features as they are.
- the mission's coverage (tracked when mission_weight > 0 or mission_track): the share of the flight's coverage
  patches (mission_patches directions on the unit sphere, FreeFlyerConfig.coverage_patches) seen within
  mission_half_angle_deg (FreeFlyerConfig.coverage_half_angle_deg) of the inspector's direction from the target, along
  the whole path flown on the shell, as the flight's unique_coverage_fraction counts it (the mission's task target).
  It is geometry only: the start pose and every great-circle arc flown add the patches within the angle of them.
  With mission_weight > 0 it also enters the reward (weight x new share) and the expert's score, and the policy
  observes the mission coverage so far (global) and each candidate's new share along the arc to it (candidate).
- Christian's inspection ledgers (reported when an InspectionEvidence is given, inspection.py): per component of his
  task, the external area his geometric rule credits over the views taken, and the area his RGB assessor accepts in
  the image each view was read from (the candidate's own variant). Reporting only: observations, rewards, the expert
  and every episode are the same with and without it.
- reward ("parts" by default): what the reward and the expert count. "parts" is the 8-part coverage below;
  "geometric" is Christian's geometric coverage (the mean over his components of the external area seen) and
  "christian" the mean of his geometric and accepted coverage, with the accepted masks of reward_accepted_variant (the
  raster images by default: the truth of how inspectable a view is, whichever randomized image the policy reads).
  Both need the inspection evidence. Observations never change.

Observation, image plus state and no truth (global_size and candidate_size give the widths):
- global: budget left, views taken, the current image's features, and per family the largest fraction seen so far,
  the summed fraction (log scale) and the fraction-weighted mean direction it was seen from, in the rotated frame;
- per candidate: its rotated direction, its arc distance from the current pose, whether it is reachable and
  whether it was visited, the class fractions of the visited views around it (Gaussian kernel in angle), and per
  family the image direction evidence: in those views, how far the family's mask centroid lies toward the candidate
  (the candidate's direction in each view's image, from the view's camera right and up, dotted with the centroid).
  Only dot products enter it, so it carries no more of the hidden attitude than the images do.

Reward: the increase of coverage, the mean over the eight families of the fraction of the family's samples seen,
plus mission_weight times the increase of the mission's coverage. The expert (expert_actions) knows the truth and
picks the reachable candidate with the most new reward per metre.

Path efficiency (Gwen, 2026-11-06: "why are the paths so unoptimal?"), both off by default:
- early_weight (0 to 1): a view's reward is its new coverage times (1 - w) + w x (budget left after the move over the
  travel budget), so coverage gained early in the budget counts more; at 1 an episode's return is the area under its
  coverage-against-distance curve over the budget. Episodes, the budget and what ends them do not change (every
  episode still flies its budget out): only what a view is worth changes, and with it the expert's choice.
- expert_lookahead (1 or 2): 1 is the greedy expert above; 2 scores each of the greedy expert's best
  LOOKAHEAD_CANDIDATES first views by the best two-view sequence starting with it (both views' weighted new reward over
  both moves' metres, the second view's reward counted after the first's coverage), so a view that opens a cheap,
  rich next view can win over a slightly richer dead end.
- backtrack_weight (b >= 0): every move after the first costs b x max(0, -cos t) of reward, t the turn between the
  direction the inspector arrived in and the direction it leaves in (great-circle tangents at the current pose), so
  a move that doubles back pays up to b and a move onward pays nothing; the greedy expert scores the same (new reward
  less the turn's cost, per metre). Not with expert_lookahead 2.
- budget_range (lo, hi): each episode's travel budget drawn uniformly from [lo, hi] on its own stream (BUDGET_STREAM;
  every other draw unchanged), so a policy learns to spend whatever budget it has; the observed budget left stays
  scaled by travel_budget_m, and the early factor uses the episode's own budget. Training only (learn.py refuses it
  in evaluation, whose episodes keep travel_budget_m).
"""
from __future__ import annotations

from dataclasses import dataclass
import math

import numpy as np
import torch

from autonomous.viewpoint_policy.atlas import CLASSES, FEATURE_SIZE, Atlas
from autonomous.viewpoint_policy.inspection import InspectionEvidence


FAMILIES = len(CLASSES)
GLOBAL_SIZE = 2 + FEATURE_SIZE + FAMILIES * 5
CANDIDATE_SIZE = 3 + 1 + 1 + 1 + FAMILIES + 1 + FAMILIES
NOISE_STREAM = 7_013
BUDGET_STREAM = 7_017
REWARDS = ("parts", "geometric", "christian")
LOOKAHEAD_CANDIDATES = 8          # the first views a two-step expert scores (its greedy best ones)


@dataclass(frozen=True)
class FeatureNoise:
    """Noise on the image features of training episodes, standing in for what a renderer change does to a perception
    model's masks; it is sized by measuring that model's Raster and path-traced predictions of the same views.

    Per family: drop, the chance that a present family reads absent; extra, the chance that an absent family reads
    present, as a false part with a fraction log-uniform in extra_fraction and a uniform centroid; centroid_sd, the
    standard deviation of a present family's centroid change on each axis (image units, 2 = the width); and
    fraction_log_sd, the standard deviation of its log fraction.
    """

    drop: tuple[float, ...] = (0.0,) * FAMILIES
    extra: tuple[float, ...] = (0.0,) * FAMILIES
    extra_fraction: tuple[float, float] = (1e-5, 1e-3)
    centroid_sd: tuple[float, ...] = (0.0,) * FAMILIES
    fraction_log_sd: tuple[float, ...] = (0.0,) * FAMILIES

    def __post_init__(self):
        for name in ("drop", "extra", "centroid_sd", "fraction_log_sd"):
            values = getattr(self, name)
            if len(values) != FAMILIES or not all(math.isfinite(v) and v >= 0.0 for v in values):
                raise ValueError(f"Feature noise {name} needs {FAMILIES} finite values of at least 0")
        if any(v > 1.0 for v in (*self.drop, *self.extra)):
            raise ValueError("Feature noise drop and extra are probabilities")
        low, high = self.extra_fraction
        if not 0.0 < low <= high < 1.0:
            raise ValueError("Feature noise extra_fraction must satisfy 0 < low <= high < 1")

    @classmethod
    def from_config(cls, config: dict) -> "FeatureNoise":
        """From a JSON object with per-family values keyed by family name (a family left out gets 0) and
        extra_fraction as [low, high]; other keys (schema, source) are ignored."""
        values = {}
        for key in ("drop", "extra", "centroid_sd", "fraction_log_sd"):
            if key in config:
                if unknown := sorted(set(config[key]) - set(CLASSES)):
                    raise ValueError(f"Unknown families in feature noise {key}: {unknown}")
                values[key] = tuple(float(config[key].get(name, 0.0)) for name in CLASSES)
        if "extra_fraction" in config:
            values["extra_fraction"] = tuple(float(v) for v in config["extra_fraction"])
        return cls(**values)

    def apply(self, features, rng: np.random.Generator) -> np.ndarray:
        """(K, F) features with the noise drawn from rng; every draw is made whatever the features hold, so one
        episode's stream stays aligned."""
        out = np.array(features, dtype=np.float32, copy=True)
        shape = (out.shape[0], FAMILIES)
        u_drop, u_extra = rng.random(shape), rng.random(shape)
        false_fraction = np.exp(rng.uniform(*np.log(self.extra_fraction), shape))
        false_x, false_y = rng.uniform(-1.0, 1.0, shape), rng.uniform(-1.0, 1.0, shape)
        jitter_x, jitter_y, jitter_f = rng.normal(size=shape), rng.normal(size=shape), rng.normal(size=shape)
        fraction, x, y = out[:, 0::3], out[:, 1::3], out[:, 2::3]            # views of out
        present = fraction > 0.0
        dropped = present & (u_drop < np.asarray(self.drop))
        added = ~present & (u_extra < np.asarray(self.extra))
        kept = present & ~dropped
        centroid_sd, fraction_sd = np.asarray(self.centroid_sd), np.asarray(self.fraction_log_sd)
        fraction[kept] = np.minimum(fraction * np.exp(fraction_sd * jitter_f), 1.0)[kept]
        x[kept] = np.clip(x + centroid_sd * jitter_x, -1.0, 1.0)[kept]
        y[kept] = np.clip(y + centroid_sd * jitter_y, -1.0, 1.0)[kept]
        fraction[dropped], x[dropped], y[dropped] = 0.0, 0.0, 0.0
        fraction[added], x[added], y[added] = false_fraction[added], false_x[added], false_y[added]
        return out


@dataclass(frozen=True)
class EpisodeSettings:
    """Every episode knob in one place; the defaults are the study's settings."""

    candidates: int = 96
    travel_budget_m: float = 400.0
    view_cost_m: float = 3.0
    kernel_deg: float = 20.0
    rotate: bool = True
    variants: tuple[str, ...] = ("raster",)
    blind: bool = False
    feature_floor: float = 0.0
    noise: FeatureNoise | None = None
    mission_weight: float = 0.0
    mission_track: bool = False
    mission_patches: int = 256
    mission_half_angle_deg: float = 40.0
    reward: str = "parts"
    reward_accepted_variant: str = "raster"
    early_weight: float = 0.0
    expert_lookahead: int = 1
    backtrack_weight: float = 0.0
    budget_range: tuple | None = None

    def __post_init__(self):
        if self.reward not in REWARDS:
            raise ValueError(f"reward must be one of {REWARDS}")
        if self.candidates < 2 or self.travel_budget_m <= 0 or self.view_cost_m < 0 or self.kernel_deg <= 0:
            raise ValueError("Invalid episode settings")
        if not (math.isfinite(self.mission_weight) and self.mission_weight >= 0.0):
            raise ValueError("mission_weight must be a finite number of at least 0")
        if self.mission_patches < 1 or not 0.0 < self.mission_half_angle_deg < 90.0:
            raise ValueError("mission_patches must be positive and mission_half_angle_deg in (0, 90)")
        if not self.variants:
            raise ValueError("Give at least one image variant")
        if not (math.isfinite(self.feature_floor) and 0.0 <= self.feature_floor < 1.0):
            raise ValueError("The feature floor must be a fraction in [0, 1)")
        if self.noise is not None and not isinstance(self.noise, FeatureNoise):
            raise ValueError("noise must be a FeatureNoise or None")
        if not (isinstance(self.early_weight, (int, float)) and math.isfinite(self.early_weight)
                and 0.0 <= self.early_weight <= 1.0):
            raise ValueError("early_weight must be a number in [0, 1]")
        if self.expert_lookahead not in (1, 2):
            raise ValueError("expert_lookahead must be 1 (greedy) or 2 (two views)")
        if self.expert_lookahead == 2 and self.mission_weight > 0.0:
            raise ValueError("expert_lookahead 2 does not score the mission's coverage; use mission_weight 0")
        if not (isinstance(self.backtrack_weight, (int, float)) and math.isfinite(self.backtrack_weight)
                and self.backtrack_weight >= 0.0):
            raise ValueError("backtrack_weight must be a finite number of at least 0")
        if self.expert_lookahead == 2 and self.backtrack_weight > 0.0:
            raise ValueError("expert_lookahead 2 does not score turns; use backtrack_weight 0")
        if self.budget_range is not None:
            pair = tuple(self.budget_range) if isinstance(self.budget_range, (list, tuple)) else ()
            if not (len(pair) == 2 and all(isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v)
                                           for v in pair) and 0 < pair[0] <= pair[1]):
                raise ValueError("budget_range must be (low, high) metres with 0 < low <= high")
            object.__setattr__(self, "budget_range", (float(pair[0]), float(pair[1])))


def floor_features(features, floor: float):
    """(D, F) features with every family below floor read as absent (fraction and centroid 0); floor 0 returns them
    as they are."""
    if floor <= 0.0:
        return features
    values = np.asarray(features)
    out = values.copy()
    out[np.repeat(values[:, 0::3] < floor, 3, axis=1)] = 0.0
    return out


def arc_coverage(directions, normals, half_angle_deg: float, chunk: int = 16) -> np.ndarray:
    """(D, D, P) bool: patch p lies within half_angle_deg of the minor great-circle arc from direction a to b (a == b:
    of a). The angle to the arc is the angle to its circle where the patch's nearest circle point falls between a and
    b, else the angle to the nearer end."""
    d = np.asarray(directions, dtype=np.float64)
    d = d / np.linalg.norm(d, axis=1, keepdims=True)
    n = np.asarray(normals, dtype=np.float64)
    n = n / np.linalg.norm(n, axis=1, keepdims=True)
    limit = math.radians(half_angle_deg)
    to_pose = np.arccos(np.clip(d @ n.T, -1.0, 1.0))                                       # (D, P)
    out = np.zeros((len(d), len(d), len(n)), dtype=bool)
    for start in range(0, len(d), chunk):
        a = d[start:start + chunk]                                                         # (A, 3)
        pole = np.cross(a[:, None, :], d[None, :, :])                                      # (A, D, 3)
        size = np.linalg.norm(pole, axis=2)
        degenerate = size < 1e-9
        pole = pole / np.where(degenerate, 1.0, size)[..., None]
        height = np.einsum("adi,pi->adp", pole, n)                                         # (A, D, P): n . pole
        foot = n[None, None, :, :] - height[..., None] * pole[:, :, None, :]               # nearest circle points
        between = ((np.einsum("adpi,adi->adp", np.cross(a[:, None, None, :], foot), pole) >= 0.0)
                   & (np.einsum("adpi,adi->adp", np.cross(foot, d[None, :, None, :]), pole) >= 0.0))
        to_circle = np.arcsin(np.clip(np.abs(height), 0.0, 1.0))
        to_ends = np.minimum(to_pose[start:start + chunk, None, :], to_pose[None, :, :])
        angle = np.where(between & ~degenerate[..., None], to_circle, to_ends)
        out[start:start + chunk] = angle <= limit
    return out


def random_rotation(rng: np.random.Generator) -> np.ndarray:
    """A rotation matrix uniform on SO(3) (normalized Gaussian quaternion)."""
    q = rng.normal(size=4)
    q /= np.linalg.norm(q)
    w, x, y, z = q
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


class ViewpointEpisodes:
    """N episodes in parallel on one atlas and one perception model's features (torch, any device)."""

    def __init__(self, atlas: Atlas, model: str, settings: EpisodeSettings, device="cpu",
                 inspection: InspectionEvidence | None = None, report: bool = True):
        if model not in atlas.features:
            raise ValueError(f"The atlas holds no features of perception model {model!r}")
        missing = [v for v in settings.variants if v not in atlas.features[model]]
        if missing:
            raise ValueError(f"The atlas holds no {missing} features of {model!r}")
        if settings.candidates > atlas.size:
            raise ValueError(f"{settings.candidates} candidates requested from an atlas of {atlas.size} poses")
        self.atlas, self.model, self.settings = atlas, model, settings
        self.device = torch.device(device)
        t = lambda value, dtype=torch.float32: torch.as_tensor(np.asarray(value), dtype=dtype, device=self.device)
        self.directions = t(atlas.directions)
        self.visible = t(atlas.visible)
        onehot = np.zeros((atlas.visible.shape[1], FAMILIES), dtype=np.float32)
        onehot[np.arange(len(atlas.sample_region)), atlas.sample_region] = 1.0
        self.onehot = t(onehot)
        self.counts = t(atlas.region_counts())
        self.features = torch.stack([t(floor_features(atlas.features[model][v], settings.feature_floor))
                                     for v in settings.variants])                          # (V, D, F)
        self.axes = t(atlas.camera_axes)                                                   # (D, 2, 3)
        self.kernel_rad = math.radians(settings.kernel_deg)
        self.mission_on = settings.mission_weight > 0.0       # reward, expert and observation
        self.mission_tracked = self.mission_on or settings.mission_track
        self.global_size = GLOBAL_SIZE + (1 if self.mission_on else 0)
        self.candidate_size = CANDIDATE_SIZE + (1 if self.mission_on else 0)
        if self.mission_tracked:
            from autonomous.environment.flight_math import fibonacci_sphere
            arcs = arc_coverage(atlas.directions, fibonacci_sphere(settings.mission_patches),
                                settings.mission_half_angle_deg)
            self.mission_arc = torch.as_tensor(arcs, device=self.device)                   # (D, D, P) bool
        self.ledger_reward = settings.reward != "parts"
        if self.ledger_reward:                               # Christian's ledgers as the reward and the expert's score
            if inspection is None:
                raise ValueError(f"The {settings.reward!r} reward needs the inspection evidence")
            inspection.check_atlas(atlas)
            if settings.reward_accepted_variant not in inspection.accepted:
                raise ValueError(f"The inspection evidence holds no accepted masks of "
                                 f"{settings.reward_accepted_variant!r}")
            self.rw_geometric = torch.as_tensor(inspection.geometric, device=self.device)                # (D, S)
            self.rw_accepted = torch.as_tensor(inspection.accepted[settings.reward_accepted_variant],
                                               device=self.device)
            self.rw_geometric_t = self.rw_geometric.double().T                                          # (S, D)
            self.rw_accepted_t = self.rw_accepted.double().T
            # A sample's share of the mean over his components (each component's external area sums to one).
            self.rw_share = torch.as_tensor(inspection.weights().sum(1) / len(inspection.components),
                                            dtype=torch.float64, device=self.device)
        self.inspection = inspection if report else None
        if self.inspection is not None:                      # Christian's ledgers: reported, never used
            inspection.check_atlas(atlas)
            missing = [v for v in settings.variants if v not in inspection.accepted]
            if missing:
                raise ValueError(f"The inspection evidence holds no accepted masks of {missing}")
            self.ins_geometric = torch.as_tensor(inspection.geometric, device=self.device)               # (D, S)
            self.ins_accepted = torch.stack([torch.as_tensor(inspection.accepted[v], device=self.device)
                                             for v in settings.variants])                             # (V, D, S)
            self.ins_weights = torch.as_tensor(inspection.weights(), dtype=torch.float64, device=self.device)

    # ----------------------------------------------------------------------------------------------------
    # Reset, step and the truth
    # ----------------------------------------------------------------------------------------------------
    def reset(self, seeds, first=None) -> None:
        """New episodes, one per seed. first (optional, one atlas pose per seed) starts each episode at that pose
        instead of the first one drawn: the two swap places among the candidates, and every other draw is unchanged
        (a live mission's chooser starts where the flight arrived first). The pose must be among the drawn candidates."""
        settings, k = self.settings, self.settings.candidates
        if first is not None and len(first) != len(seeds):
            raise ValueError("first needs one pose per seed")
        subsets, rotations, variants = [], [], []
        for i, seed in enumerate(seeds):
            rng = np.random.default_rng([int(seed), 7_011])
            subset = rng.choice(self.atlas.size, size=k, replace=False)
            if first is not None:
                where = np.flatnonzero(subset == int(first[i]))
                if not len(where):
                    raise ValueError(f"pose {first[i]} is not among episode {seed}'s candidates")
                subset[[0, where[0]]] = subset[[where[0], 0]]
            subsets.append(subset)
            rotations.append(random_rotation(rng) if settings.rotate else np.eye(3))
            variants.append(rng.integers(len(settings.variants), size=k))
        self.seeds = np.asarray(seeds)
        self.n = len(self.seeds)
        self.subset = torch.as_tensor(np.stack(subsets), device=self.device)
        self.rotation = torch.as_tensor(np.stack(rotations), dtype=torch.float32, device=self.device)
        variant = torch.as_tensor(np.stack(variants), device=self.device)
        self.variant = variant                                                             # (N, K) index
        self.cand_features = self.features[variant, self.subset]                          # (N, K, F)
        if settings.noise is not None:          # its own stream: the same episode with and without the noise
            noisy = np.stack([settings.noise.apply(features, np.random.default_rng([int(seed), NOISE_STREAM]))
                              for seed, features in zip(self.seeds, self.cand_features.cpu().numpy())])
            noisy = floor_features(noisy.reshape(-1, FEATURE_SIZE), settings.feature_floor).reshape(noisy.shape)
            self.cand_features = torch.as_tensor(noisy, dtype=torch.float32, device=self.device)
        if settings.blind:                      # the control: the same policy and state with every image blanked
            self.cand_features = torch.zeros_like(self.cand_features)
        directions = self.directions[self.subset]                                          # (N, K, 3)
        self.cand_directions = directions
        self.rotated = torch.einsum("nij,nkj->nki", self.rotation, directions)
        cosine = torch.einsum("nki,nli->nkl", directions, directions).clamp(-1.0, 1.0)
        self.angle = torch.arccos(cosine)                                                  # (N, K, K)
        self.weight = torch.exp(-(self.angle / self.kernel_rad) ** 2)
        # Where candidate j lies in the image of view k: its offset projected on k's camera right and down.
        axes = self.axes[self.subset]                                                      # (N, K, 2, 3)
        offset = directions[:, :, None, :] - directions[:, None, :, :]                     # (N, j, k, 3)
        image_x = torch.einsum("njki,nki->njk", offset, axes[:, :, 0])
        image_y = -torch.einsum("njki,nki->njk", offset, axes[:, :, 1])
        length = torch.sqrt(image_x * image_x + image_y * image_y)
        scale = torch.where(length > 1e-6, 1.0 / length.clamp_min(1e-6), torch.zeros_like(length))
        self.toward = torch.stack([image_x * scale, image_y * scale], -1)                 # (N, j, k, 2) unit or 0
        self.visited = torch.zeros(self.n, k, dtype=torch.bool, device=self.device)
        self.covered = torch.zeros(self.n, self.visible.shape[1], device=self.device)
        if self.inspection is not None:
            self.ins_geometric_seen = torch.zeros(self.n, self.visible.shape[1], dtype=torch.bool, device=self.device)
            self.ins_accepted_seen = torch.zeros_like(self.ins_geometric_seen)
        if self.ledger_reward:
            self.rw_geometric_seen = torch.zeros(self.n, self.visible.shape[1], dtype=torch.bool, device=self.device)
            self.rw_accepted_seen = torch.zeros_like(self.rw_geometric_seen)
        if settings.budget_range is not None:             # each episode's own budget, drawn on its own stream
            budgets = [np.random.default_rng([int(seed), BUDGET_STREAM]).uniform(*settings.budget_range)
                       for seed in self.seeds]
        else:
            budgets = [settings.travel_budget_m] * self.n
        self.start_budget = torch.as_tensor(budgets, dtype=torch.float32, device=self.device)
        self.budget = self.start_budget.clone()
        self.previous = torch.full((self.n,), -1, dtype=torch.long, device=self.device)
        self.steps = torch.zeros(self.n, dtype=torch.long, device=self.device)
        self.travel = torch.zeros(self.n, device=self.device)
        self.done = torch.zeros(self.n, dtype=torch.bool, device=self.device)
        self.current = torch.zeros(self.n, dtype=torch.long, device=self.device)
        self.path = [[0] for _ in range(self.n)]
        if self.mission_tracked:                             # the start pose's own patches
            start = self.subset[:, 0]
            self.mission_covered = self.mission_arc[start, start].clone()                  # (N, P)
        self._arrive(torch.ones(self.n, dtype=torch.bool, device=self.device), self.current)
        self.done = ~self.mask().any(1)

    def step(self, actions) -> tuple[torch.Tensor, torch.Tensor]:
        """Move every running episode to its chosen candidate; return (reward, done). Finished episodes ignore it."""
        actions = torch.as_tensor(actions, device=self.device).long()
        running = ~self.done
        mask = self.mask()
        chosen = mask[torch.arange(self.n, device=self.device), actions]
        if bool((running & ~chosen).any()):
            raise ValueError("An action chose a visited or unreachable candidate")
        before = self.reward_coverage()
        arange = torch.arange(self.n, device=self.device)
        cost = self.move_cost()[arange, actions]
        turn = self.turn_cost()[arange, actions] if self.settings.backtrack_weight > 0.0 else None
        mission_before = self.mission_coverage() if self.mission_tracked else None
        if self.mission_tracked:                             # the arc flown, before the current pose moves
            target = torch.where(running, actions, self.current)
            arc = self.mission_arc[self.subset[arange, self.current], self.subset[arange, target]]
            self.mission_covered = self.mission_covered | (arc & running[:, None])
        self.budget = torch.where(running, self.budget - cost, self.budget)
        self.travel = torch.where(running, self.travel + cost, self.travel)
        self.previous = torch.where(running, self.current, self.previous)                  # before the pose moves
        self._arrive(running, torch.where(running, actions, self.current))
        for n in torch.nonzero(running).flatten().tolist():
            self.path[n].append(int(actions[n]))
        gained = self.reward_coverage() - before
        if self.mission_on:
            gained = gained + self.settings.mission_weight * (self.mission_coverage() - mission_before)
        if self.settings.early_weight > 0.0:                 # coverage gained early in the budget counts more
            gained = gained * self.early_factor(self.budget)
        if turn is not None:                                  # a move that doubles back pays for its turn
            gained = gained - turn
        reward = torch.where(running, gained, torch.zeros_like(before))
        self.done = self.done | ~self.mask().any(1)
        return reward, self.done.clone()

    def _arrive(self, rows, index) -> None:
        arange = torch.arange(self.n, device=self.device)
        self.current = torch.where(rows, index, self.current)
        self.visited[arange[rows], index[rows]] = True
        pose = self.subset[arange, index]
        self.covered = torch.where(rows[:, None], torch.maximum(self.covered, self.visible[pose]), self.covered)
        if self.inspection is not None:                      # each view is a capture read in its own variant
            self.ins_geometric_seen |= self.ins_geometric[pose] & rows[:, None]
            self.ins_accepted_seen |= self.ins_accepted[self.variant[arange, index], pose] & rows[:, None]
        if self.ledger_reward:                               # the reward's truth, the same for every variant
            self.rw_geometric_seen |= self.rw_geometric[pose] & rows[:, None]
            self.rw_accepted_seen |= self.rw_accepted[pose] & rows[:, None]
        self.steps = self.steps + rows.long()

    def move_cost(self) -> torch.Tensor:
        """(N, K) metres from the current pose to each candidate, view cost included."""
        arange = torch.arange(self.n, device=self.device)
        return self.angle[arange, self.current] * self.atlas.standoff_m + self.settings.view_cost_m

    def mask(self) -> torch.Tensor:
        """(N, K) candidates that are unvisited and reachable within the budget left."""
        return (~self.visited) & (self.move_cost() <= self.budget[:, None])

    def region_coverage(self) -> torch.Tensor:
        return (self.covered @ self.onehot) / self.counts

    def coverage(self) -> torch.Tensor:
        return self.region_coverage().mean(1)

    def reward_coverage(self) -> torch.Tensor:
        """(N,) what the reward counts: the 8-part coverage ("parts"), Christian's geometric coverage ("geometric"),
        or the mean of his geometric and accepted coverage ("christian")."""
        if not self.ledger_reward:
            return self.coverage()
        geometric = self.rw_geometric_seen.double() @ self.rw_share
        if self.settings.reward == "geometric":
            return geometric.float()
        return (0.5 * (geometric + self.rw_accepted_seen.double() @ self.rw_share)).float()

    def candidate_gain(self) -> torch.Tensor:
        """(N, K) the true new reward coverage each candidate would add (the truth: the expert's, never observed)."""
        if self.ledger_reward:
            every = ((~self.rw_geometric_seen).double() * self.rw_share) @ self.rw_geometric_t             # (N, D)
            if self.settings.reward == "christian":
                every = 0.5 * (every + ((~self.rw_accepted_seen).double() * self.rw_share) @ self.rw_accepted_t)
            return torch.gather(every.float(), 1, self.subset)
        share = (self.onehot @ (1.0 / self.counts)) / FAMILIES                            # (S,): a sample's coverage
        every = ((1.0 - self.covered) * share) @ self.visible.T                           # (N, D): every atlas pose
        return torch.gather(every, 1, self.subset)

    def inspection_coverage(self) -> tuple[torch.Tensor, torch.Tensor]:
        """((N, C) geometric, (N, C) accepted): per component of Christian's task, the share of its external area his
        ledgers credit over the views taken so far (episodes with inspection evidence only)."""
        return (self.ins_geometric_seen.double() @ self.ins_weights, self.ins_accepted_seen.double() @ self.ins_weights)

    def mission_coverage(self) -> torch.Tensor:
        """(N,) the share of the mission's coverage patches seen so far (tracked episodes only)."""
        return self.mission_covered.float().mean(1)

    def mission_gain(self) -> torch.Tensor:
        """(N, K) the share of the mission's patches the arc to each candidate would add (geometry, observable)."""
        arange = torch.arange(self.n, device=self.device)
        arcs = self.mission_arc[self.subset[arange, self.current][:, None], self.subset]   # (N, K, P)
        return (arcs & ~self.mission_covered[:, None, :]).float().mean(2)

    def early_factor(self, budget_left: torch.Tensor) -> torch.Tensor:
        """What a view's new coverage is worth when it arrives with budget_left metres to spare: (1 - w) + w x the
        share of the travel budget left (early_weight w; 1 everywhere at w = 0)."""
        w = self.settings.early_weight
        start = self.start_budget.reshape(-1, *([1] * (budget_left.dim() - 1)))           # the episode's own budget
        return (1.0 - w) + w * (budget_left / start).clamp(0.0, 1.0)

    def turn_cost(self) -> torch.Tensor:
        """(N, K) what a move to each candidate pays for doubling back: backtrack_weight x max(0, -cos t), t the turn at
        the current pose between the great-circle direction the inspector arrived in and the one toward the
        candidate; nothing on the first move."""
        arange = torch.arange(self.n, device=self.device)
        here = self.cand_directions[arange, self.current]                                  # (N, 3)
        before = self.cand_directions[arange, self.previous.clamp_min(0)]
        arriving = (before * here).sum(1, keepdim=True) * here - before                    # along the arc's end
        leaving = self.cand_directions - (self.cand_directions @ here[:, :, None]) * here[:, None, :]   # (N, K, 3)
        cosine = (leaving @ arriving[:, :, None]).squeeze(-1) / (
            arriving.norm(dim=1, keepdim=True) * leaving.norm(dim=2)).clamp_min(1e-9)
        cost = self.settings.backtrack_weight * (-cosine).clamp_min(0.0)
        return torch.where((self.previous >= 0)[:, None], cost, torch.zeros_like(cost))

    def expert_actions(self) -> torch.Tensor:
        """The truth-informed choice: most new reward per metre (new coverage, plus the mission's weighted when it is
        on, times the early factor at its arrival), the nearest when nothing new is in reach; with expert_lookahead
        2, the first view of the best two-view sequence among the greedy best LOOKAHEAD_CANDIDATES."""
        gain = self.candidate_gain()
        if self.mission_on:
            gain = gain + self.settings.mission_weight * self.mission_gain()
        cost = self.move_cost()
        mask = self.mask()
        if self.settings.early_weight > 0.0:
            gain = gain * self.early_factor(self.budget[:, None] - cost)
        if self.settings.backtrack_weight > 0.0:
            gain = gain - self.turn_cost()
        score = torch.where(mask, gain / cost.clamp_min(1e-6), torch.full_like(gain, -1.0))
        nearest = torch.where(mask, -cost, torch.full_like(cost, -1e9)).argmax(1)
        best = score.argmax(1)
        if self.settings.expert_lookahead == 2:
            best = self._lookahead(score, gain, cost)
        useful = score.max(1).values > 0
        return torch.where(useful, best, nearest)

    def _lookahead(self, score, gain, cost) -> torch.Tensor:
        """(N,) the first view of each episode's best two-view sequence: of its LOOKAHEAD_CANDIDATES best first views
        by score, the one whose best reachable second view gives the most weighted new reward over both moves'
        metres (a first view with no second in reach scores alone)."""
        n, k = score.shape
        arange = torch.arange(n, device=self.device)
        first = score.topk(min(LOOKAHEAD_CANDIDATES, k), dim=1).indices                   # (N, M)
        valid = torch.gather(score, 1, first) > -1.0                                       # masked first views out
        g1, c1 = torch.gather(gain, 1, first).float(), torch.gather(cost, 1, first)       # (N, M)
        c2 = self.angle[arange[:, None], first] * self.atlas.standoff_m + self.settings.view_cost_m   # (N, M, K)
        left = self.budget[:, None, None] - c1[:, :, None] - c2
        reach = ((~self.visited)[:, None, :] & (left >= 0.0)
                 & (torch.arange(k, device=self.device)[None, None, :] != first[:, :, None]))
        g2 = self._gain_after(first)                                                       # (N, M, K)
        if self.settings.early_weight > 0.0:
            g2 = g2 * self.early_factor(left)
        pair = torch.where(reach, (g1[:, :, None] + g2) / (c1[:, :, None] + c2).clamp_min(1e-6),
                           torch.full_like(g2, -1.0)).max(2).values
        value = torch.where(reach.any(2), pair, g1 / c1.clamp_min(1e-6))
        value = torch.where(valid, value, torch.full_like(value, float("-inf")))
        return first[arange, value.argmax(1)]

    def _gain_after(self, first) -> torch.Tensor:
        """(N, M, K) the true new reward of every candidate once candidate first[n, m] has been viewed (float32)."""
        n, m = first.shape
        pose = self.subset[torch.arange(n, device=self.device)[:, None], first]          # (N, M) atlas poses
        if self.ledger_reward:
            share = self.rw_share.float()
            seen = self.rw_geometric_seen[:, None, :] | self.rw_geometric[pose]          # (N, M, S)
            every = ((~seen).float() * share) @ self.rw_geometric_t.float()               # (N, M, D)
            if self.settings.reward == "christian":
                seen = self.rw_accepted_seen[:, None, :] | self.rw_accepted[pose]
                every = 0.5 * (every + ((~seen).float() * share) @ self.rw_accepted_t.float())
        else:
            share = (self.onehot @ (1.0 / self.counts)) / FAMILIES                       # (S,)
            covered = torch.maximum(self.covered[:, None, :], self.visible[pose])          # (N, M, S)
            every = ((1.0 - covered) * share) @ self.visible.T                            # (N, M, D)
        return torch.gather(every, 2, self.subset[:, None, :].expand(-1, m, -1))

    # ----------------------------------------------------------------------------------------------------
    # Observation
    # ----------------------------------------------------------------------------------------------------
    def observe(self) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """(global (N, G), candidates (N, K, C), mask (N, K)) from images and state only."""
        arange = torch.arange(self.n, device=self.device)
        fractions = self.cand_features[:, :, 0::3]                                         # (N, K, 8)
        seen = fractions * self.visited[:, :, None]
        seen_max = seen.max(1).values
        seen_sum = seen.sum(1)
        seen_dir = torch.einsum("nkc,nki->nci", seen, self.rotated) / (seen_sum[:, :, None] + 1e-6)
        current = self.cand_features[arange, self.current]
        glob = torch.cat([(self.budget / self.settings.travel_budget_m)[:, None],
                          (self.steps.float() / 32.0)[:, None], current, seen_max,
                          torch.log1p(10.0 * seen_sum), seen_dir.reshape(self.n, -1)], 1)
        weight = self.weight * self.visited[:, None, :]                                    # (N, K, K): candidate, view
        weight_sum = weight.sum(2)
        nearby = torch.einsum("nkj,njc->nkc", weight, fractions) / (weight_sum[:, :, None] + 1e-6)
        centroid_x, centroid_y = self.cand_features[:, :, 1::3], self.cand_features[:, :, 2::3]
        evidence = (torch.einsum("nkj,njc->nkc", weight * self.toward[..., 0], fractions * centroid_x)
                    + torch.einsum("nkj,njc->nkc", weight * self.toward[..., 1], fractions * centroid_y))
        evidence = evidence / (weight_sum[:, :, None] + 1e-6)
        distance = self.angle[arange, self.current] / math.pi
        mask = self.mask()
        cand = torch.cat([self.rotated, distance[:, :, None], mask[:, :, None].float(),
                          self.visited[:, :, None].float(), nearby, torch.log1p(weight_sum)[:, :, None], evidence], 2)
        if self.mission_on:                                   # the mission's coverage: geometry the flight knows
            glob = torch.cat([glob, self.mission_coverage()[:, None]], 1)
            cand = torch.cat([cand, self.mission_gain()[:, :, None]], 2)
        return glob, cand, mask
