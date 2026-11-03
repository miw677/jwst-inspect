"""Training data: one view per item, the same native-resolution crop window for every renderer of that view.

Item key (view index, epoch). The window depends only on (seed, epoch, view): the generator is
np.random.default_rng([seed, epoch, view]), so crops are bitwise identical for any number of loader workers and
after a resume. With probability UNIFORM_P (or when no scored class reaches MIN_CLASS_PX in the view) the window is
uniform; otherwise a present class c is drawn with weight w_c ~ (A_c / sum A)^-0.5 over the training pixel totals,
a random pixel of c (from the RT GT subsampled by 8) is the centre, jittered by up to JITTER_PX and clamped. RT and PT
share the frame's GT; the Raster row has its own mask, and its loss target also ignores the RT ignore pixels. Images
travel as uint8 (cast to float /255 on the GPU by models.infer.to_tensor). Augmentation is off by default
(geo_photo: one rot90/flip for the whole view, brightness/gamma/noise per image; sensor: the camera randomization
of SENSOR_RANDOMIZATION per image, no geometry). With a cache root every training image must have its cache entry
(a PNG decode costs about 120 ms and starves the GPU), unless allow_uncached.

Domain randomization (all off by default, so the default item is unchanged): train_renderers names the renderers
whose crops are trained (the RT row still sets the window and the ignore band); raster_variants (from
dataset.variants.read_variants) swaps the Raster crop for one of the view's randomized renders or the nominal one,
chosen uniformly by np.random.default_rng([seed, epoch, view, VARIANT_STREAM]), so the choice is as reproducible as
the window and does not move it; aug "sensor" then randomizes gain, white balance, gamma, blur and noise per image.
aug "strong" is non-realistic on purpose (random textures after Tobin et al. 2017; sun flare and texture randomization
after spacecraft pose estimation across the lab domain gap, Park et al. 2023): per image, each component's pixels
(ids 1..8 of the crop's GT) get, with probability texture_p, a random colour or a random two-colour pattern that keeps
the rendered shading at a random brightness; the background gets speckle; one glare blob may be added; then the camera
randomization of STRONG_SENSOR, wider than SENSOR_RANDOMIZATION. Masks and targets never change.

Beyond the real renders (all off unless a configuration names them, so every earlier configuration gives the same
images and random stream): a sensor configuration may add the camera effects of SENSOR_EXTRAS (motion blur,
vignetting, stray light, blooming, readout banding, hot pixels and radiation hits, JPEG), and aug "sensor" may take a
part configuration (PART_RANDOMIZATION): each component's brightness, its contrast and a soft shadow, drawn per image
from the crop's masks before the camera randomization. Both are meant to reach past what path-traced images show,
because a real camera goes further than the renderer (domain_randomization PLAN.md, 2026-11-02). A ramp
(RAMP_DEFAULTS) grows every aug "sensor" randomization from a starting strength to full strength over the first
epochs; copy-paste (COPY_PASTE_DEFAULTS, Raster-only training) pastes parts of another view's Raster crop, with their
labels, into the crop before any randomization. Both are off unless given, and leave every other item unchanged.

Flips and turns (GEOMETRY_DEFAULTS; off unless given, any aug but geo_photo, which turns and flips the view itself):
the whole view, every renderer's crop with its targets, Raster/RT agreement and component ids, takes one of the square
crop's 8 orientations after copy-paste and before any photometric randomization, so camera effects stay in the
camera's frame.
"""
from __future__ import annotations

from collections import defaultdict
import math

import numpy as np
import torch

from G2_benchmark.dataset import camera_effects as E
from G2_benchmark.dataset.images import decode_mask, decode_rgb, decode_worker_init, open_rgb, uncached_rows
from G2_benchmark.dataset.tables import RENDERERS, read_dataset, roots
from G2_benchmark.models.taxonomy import class_table, loss_target


CROP = 1024
UNIFORM_P = 0.25
JITTER_PX = 256
MIN_CLASS_PX = 64
SUBSAMPLE = 8
MIN_WORKERS = 4
AUGMENTATIONS = ("none", "geo_photo", "sensor", "strong")
VARIANT_STREAM = 1
# Camera randomization per training image (aug "sensor"): gain log-uniform, white balance per channel
# 1 + U(-w, w), gamma uniform, a Gaussian blur with probability blur_p, then read noise and signal-dependent shot noise
# with standard deviation sqrt(read^2 + shot^2 x value) on the [0, 1] scale.
SENSOR_RANDOMIZATION = {"gain": [0.5, 2.0], "white_balance": 0.1, "gamma": [0.8, 1.25], "blur_p": 0.3,
                        "blur_sigma_px": [0.3, 1.2], "read_noise": [0.0, 0.02], "shot_noise": [0.0, 0.05]}
# Camera effects after that model (dataset.camera_effects), present only when a sensor configuration names one of
# them: motion blur with probability motion_blur_p over motion_blur_px; vignetting, the corner darkening drawn from
# vignetting; a black level drawn from black_level (shadows crushed to black, as path-traced shadows are); stray light
# with probability haze_p, a veil drawn from haze; blooming with probability bloom_p around light above
# bloom_threshold, radius bloom_radius_px, strength bloom_strength; readout banding, row_noise; hot pixels and
# radiation hits, the pixel share impulse_density; a JPEG round trip with probability jpeg_p at a quality from
# jpeg_quality. Ranges are uniform. They draw from a child generator made only when they are present.
SENSOR_EXTRAS = {"motion_blur_p": 0.0, "motion_blur_px": [2.0, 8.0], "vignetting": [0.0, 0.0],
                 "black_level": [0.0, 0.0], "haze_p": 1.0, "haze": [0.0, 0.0], "bloom_p": 0.0, "bloom_threshold": 0.9,
                 "bloom_radius_px": [2.0, 12.0], "bloom_strength": [0.3, 1.0], "row_noise": [0.0, 0.0],
                 "impulse_density": [0.0, 0.0], "jpeg_p": 0.0, "jpeg_quality": [40.0, 95.0]}
# Per-part randomization (aug "sensor" with a part configuration): for each component present in the crop, a
# brightness factor log-uniform from <part>_brightness, a contrast factor log-uniform from <part>_contrast applied to
# the log luminance about the part's geometric mean, and with probability <part>_shadow_p a soft shadow over a share
# of the crop drawn from shadow_share that darkens the part by a depth from <part>_shadow_depth. Every channel of a
# pixel is scaled by the same factor, so colours keep their hue. Parts are the dataset's component names.
PART_KEYS = {"brightness": [1.0, 1.0], "contrast": [1.0, 1.0], "shadow_p": 0.0, "shadow_depth": [0.5, 0.9]}
PART_SHARED = {"shadow_share": [0.2, 0.7]}
SHADOW_GRID = 6
SHADOW_EDGE = 0.08
# A ramp (aug "sensor"): every randomization starts at strength start and grows linearly to full strength at epoch
# epochs. Strength s scales each range's distance from "no change": gain, gamma and part brightness and contrast in log
# space toward 1, white balance, noise, black level, stray light, vignetting, banding and hot pixels linearly toward 0,
# and every effect's probability by s; sizes when an effect fires (blur sigma, bloom radius, shadow depth, JPEG
# quality) stay. It depends on the epoch only, so a resumed run continues it exactly.
RAMP_DEFAULTS = {"epochs": 0, "start": 0.25}
# Copy-paste (Raster-only training): with probability p, up to max_parts components of another training view's Raster
# crop (drawn by that view's own crop rule) are pasted with their labels into the crop, before any randomization. It
# draws from its own stream (PASTE_STREAM), so with p 0 every item is unchanged.
COPY_PASTE_DEFAULTS = {"p": 0.0, "max_parts": 2}
PASTE_STREAM = 2
# Flips and turns: with probability p the view is turned by 0 to 3 quarter turns and mirrored with probability 1/2, so
# p 1 draws each of the square crop's 8 orientations equally often. Every renderer's crop, its loss target, the
# Raster/RT agreement and the component ids move together, after copy-paste and before any photometric randomization,
# so camera effects stay in the camera's frame (banding along rows, vignetting about the sensor). It draws from its
# own stream (GEOMETRY_STREAM), so with p 0 every item is unchanged and with p > 0 every other draw is the one made
# without it.
GEOMETRY_DEFAULTS = {"p": 0.0}
GEOMETRY_STREAM = 3


# aug "strong": wider camera randomization, and the appearance randomization drawn before it (STRONG_RANDOMIZATION):
# texture_p per component, its colour or pattern blended at alpha from texture_alpha, a pattern (stripes or checks of
# period pattern_period_px, log-uniform) with probability pattern_p, the shading's brightness times a log-uniform
# factor from texture_brightness; background speckle with probability background_p, amplitude from
# background_speckle; a glare blob with probability flare_p, radius from flare_radius_frac (of the longer side) and
# peak from flare_gain, centred on a random component pixel.
STRONG_SENSOR = {"gain": [0.25, 4.0], "white_balance": 0.3, "gamma": [0.5, 2.0], "blur_p": 0.5,
                 "blur_sigma_px": [0.3, 2.5], "read_noise": [0.0, 0.05], "shot_noise": [0.0, 0.1]}
STRONG_RANDOMIZATION = {"texture_p": 0.5, "texture_alpha": [0.5, 1.0], "texture_brightness": [0.3, 3.0],
                        "pattern_p": 0.5, "pattern_period_px": [8.0, 96.0], "background_p": 0.5,
                        "background_speckle": [0.0, 0.05], "flare_p": 0.3, "flare_radius_frac": [0.05, 0.35],
                        "flare_gain": [0.3, 1.0]}
COMPONENT_IDS = range(1, 9)
PART_NAMES = ("mirror", "structure", "sunshield", "bus", "solar_array", "antenna", "sensor", "mli")   # ids 1..8


def _pair(pair, key: str, positive: bool, top: float | None = None) -> list[float]:
    """A checked [low, high] pair: finite numbers, 0 < low (or 0 <= low), low <= high, high <= top when given."""
    if (not isinstance(pair, (list, tuple)) or len(pair) != 2
            or not all(isinstance(v, (int, float)) and math.isfinite(v) for v in pair)):
        raise ValueError(f"{key} must be a [low, high] pair, not {pair!r}")
    low, high = float(pair[0]), float(pair[1])
    if not (0 < low if positive else 0 <= low) or low > high or (top is not None and high > top):
        raise ValueError(f"{key} must satisfy {'0 <' if positive else '0 <='} low <= high"
                         f"{f' <= {top}' if top is not None else ''}, not {pair!r}")
    return [low, high]


def _probability(value, key: str) -> float:
    if not isinstance(value, (int, float)) or not math.isfinite(value) or not 0 <= value <= 1:
        raise ValueError(f"{key} must be a number in [0, 1], not {value!r}")
    return float(value)


def load_appearance(config=None) -> dict:
    """STRONG_RANDOMIZATION with the given mapping's values, each checked; unknown keys are refused."""
    config = dict(config or {})
    unknown = sorted(set(config) - set(STRONG_RANDOMIZATION))
    if unknown:
        raise ValueError(f"unknown appearance randomization keys: {unknown}")
    values = {**STRONG_RANDOMIZATION, **config}
    for key in ("texture_alpha", "texture_brightness", "pattern_period_px", "background_speckle",
                "flare_radius_frac", "flare_gain"):
        pair = values[key]
        if (not isinstance(pair, (list, tuple)) or len(pair) != 2
                or not all(isinstance(v, (int, float)) and math.isfinite(v) for v in pair)):
            raise ValueError(f"{key} must be a [low, high] pair, not {pair!r}")
        low, high = float(pair[0]), float(pair[1])
        positive = key in ("texture_brightness", "pattern_period_px", "flare_radius_frac")
        if not (0 < low if positive else 0 <= low) or low > high or (key == "texture_alpha" and high > 1):
            raise ValueError(f"{key} must satisfy {'0 <' if positive else '0 <='} low <= high, not {pair!r}")
        values[key] = [low, high]
    for key in ("texture_p", "pattern_p", "background_p", "flare_p"):
        value = values[key]
        if not isinstance(value, (int, float)) or not math.isfinite(value) or not 0 <= value <= 1:
            raise ValueError(f"{key} must be a number in [0, 1], not {value!r}")
        values[key] = float(value)
    return values


def load_sensor(config=None) -> dict:
    """SENSOR_RANDOMIZATION with the given mapping's values, each checked; unknown keys are refused. SENSOR_EXTRAS
    join, with their defaults filled, only when the mapping names at least one of them, so a configuration without
    them loads exactly as before."""
    config = dict(config or {})
    unknown = sorted(set(config) - set(SENSOR_RANDOMIZATION) - set(SENSOR_EXTRAS))
    if unknown:
        raise ValueError(f"unknown sensor randomization keys: {unknown}")
    extras = any(key in config for key in SENSOR_EXTRAS)
    values = {**SENSOR_RANDOMIZATION, **(SENSOR_EXTRAS if extras else {}), **config}
    if extras:
        for key, positive, top in (("motion_blur_px", True, None), ("vignetting", False, 1.0),
                                   ("black_level", False, 0.5), ("haze", False, None),
                                   ("bloom_radius_px", True, None), ("bloom_strength", False, None),
                                   ("row_noise", False, None), ("impulse_density", False, 0.1),
                                   ("jpeg_quality", True, 95.0)):
            values[key] = _pair(values[key], key, positive, top)
        for key in ("motion_blur_p", "haze_p", "bloom_p", "jpeg_p"):
            values[key] = _probability(values[key], key)
        threshold = values["bloom_threshold"]
        if not isinstance(threshold, (int, float)) or not math.isfinite(threshold) or not 0 < threshold < 1:
            raise ValueError(f"bloom_threshold must be a number in (0, 1), not {threshold!r}")
        values["bloom_threshold"] = float(threshold)
        if values["jpeg_quality"][0] < 1:
            raise ValueError(f"jpeg_quality must lie in [1, 95], not {values['jpeg_quality']!r}")
    for key in ("gain", "gamma", "blur_sigma_px", "read_noise", "shot_noise"):
        pair = values[key]
        if (not isinstance(pair, (list, tuple)) or len(pair) != 2
                or not all(isinstance(v, (int, float)) and math.isfinite(v) for v in pair)):
            raise ValueError(f"{key} must be a [low, high] pair, not {pair!r}")
        low, high = float(pair[0]), float(pair[1])
        positive = key in ("gain", "gamma", "blur_sigma_px")
        if not (0 < low if positive else 0 <= low) or low > high:
            raise ValueError(f"{key} must satisfy {'0 <' if positive else '0 <='} low <= high, not {pair!r}")
        values[key] = [low, high]
    for key, closed in (("white_balance", False), ("blur_p", True)):
        value = values[key]
        if (not isinstance(value, (int, float)) or not math.isfinite(value)
                or not (0 <= value <= 1 if closed else 0 <= value < 1)):
            raise ValueError(f"{key} must be a number in [0, 1{']' if closed else ')'}, not {value!r}")
        values[key] = float(value)
    return values


def load_ramp(config) -> dict:
    """RAMP_DEFAULTS with the given values, checked: epochs an integer >= 1, start a number in [0, 1]."""
    values = {**RAMP_DEFAULTS, **dict(config or {})}
    if unknown := sorted(set(values) - set(RAMP_DEFAULTS)):
        raise ValueError(f"unknown ramp keys: {unknown}")
    if not isinstance(values["epochs"], int) or isinstance(values["epochs"], bool) or values["epochs"] < 1:
        raise ValueError(f"ramp epochs must be an integer >= 1, not {values['epochs']!r}")
    values["start"] = _probability(values["start"], "ramp start")
    return values


def load_copy_paste(config) -> dict:
    """COPY_PASTE_DEFAULTS with the given values, checked: p in [0, 1], max_parts an integer in 1..8."""
    values = {**COPY_PASTE_DEFAULTS, **dict(config or {})}
    if unknown := sorted(set(values) - set(COPY_PASTE_DEFAULTS)):
        raise ValueError(f"unknown copy-paste keys: {unknown}")
    values["p"] = _probability(values["p"], "copy-paste p")
    parts = values["max_parts"]
    if not isinstance(parts, int) or isinstance(parts, bool) or not 1 <= parts <= len(PART_NAMES):
        raise ValueError(f"copy-paste max_parts must be an integer in 1..{len(PART_NAMES)}, not {parts!r}")
    return values


def load_geometry(config) -> dict:
    """GEOMETRY_DEFAULTS with the given values, checked: p in [0, 1]."""
    values = {**GEOMETRY_DEFAULTS, **dict(config or {})}
    if unknown := sorted(set(values) - set(GEOMETRY_DEFAULTS)):
        raise ValueError(f"unknown geometry keys: {unknown}")
    values["p"] = _probability(values["p"], "geometry p")
    return values


def ramp_strength(epoch: int, ramp: dict | None) -> float:
    """Strength at epoch: start at epoch 0, 1 from epoch ramp['epochs'] on, linear between; 1 without a ramp."""
    if ramp is None:
        return 1.0
    return min(1.0, ramp["start"] + (1.0 - ramp["start"]) * epoch / ramp["epochs"])


def _toward_one(pair, s: float) -> list[float]:
    return [math.exp(s * math.log(pair[0])), math.exp(s * math.log(pair[1]))]


def scaled_sensor(config: dict, s: float) -> dict:
    """A loaded sensor configuration at strength s (RAMP_DEFAULTS' rules); the same dict at s 1."""
    if s >= 1.0:
        return config
    out = dict(config)
    out["gain"], out["gamma"] = _toward_one(config["gain"], s), _toward_one(config["gamma"], s)
    out["white_balance"], out["blur_p"] = config["white_balance"] * s, config["blur_p"] * s
    for key in ("read_noise", "shot_noise", "vignetting", "black_level", "haze", "row_noise", "impulse_density"):
        if key in config:
            out[key] = [config[key][0] * s, config[key][1] * s]
    for key in ("motion_blur_p", "haze_p", "bloom_p", "jpeg_p"):
        if key in config:
            out[key] = config[key] * s
    return out


def scaled_parts(config: dict, s: float) -> dict:
    """A loaded part configuration at strength s (RAMP_DEFAULTS' rules); the same dict at s 1."""
    if s >= 1.0:
        return config
    out = dict(config)
    for part in PART_NAMES:
        for key in ("brightness", "contrast"):
            out[f"{part}_{key}"] = _toward_one(config[f"{part}_{key}"], s)
        out[f"{part}_shadow_p"] = config[f"{part}_shadow_p"] * s
    return out


def load_parts(config) -> dict:
    """PART_RANDOMIZATION for every component of PART_NAMES (<part>_<key> from PART_KEYS, defaults neutral) and
    PART_SHARED, with the given mapping's values, each checked; unknown keys are refused."""
    config = dict(config or {})
    defaults = {f"{part}_{key}": value for part in PART_NAMES for key, value in PART_KEYS.items()}
    unknown = sorted(set(config) - set(defaults) - set(PART_SHARED))
    if unknown:
        raise ValueError(f"unknown part randomization keys: {unknown}")
    values = {**defaults, **PART_SHARED, **config}
    for part in PART_NAMES:
        for key in ("brightness", "contrast"):
            values[f"{part}_{key}"] = _pair(values[f"{part}_{key}"], f"{part}_{key}", True)
        values[f"{part}_shadow_p"] = _probability(values[f"{part}_shadow_p"], f"{part}_shadow_p")
        values[f"{part}_shadow_depth"] = _pair(values[f"{part}_shadow_depth"], f"{part}_shadow_depth", False, 1.0)
    values["shadow_share"] = _pair(values["shadow_share"], "shadow_share", True, 1.0)
    return values


# ========================================================================================================
# ORDER AND CROP WINDOW
# ========================================================================================================
class EpochSampler(torch.utils.data.Sampler):
    """Yields (view index, epoch) in a per-epoch permutation of torch.Generator(seed * 1_000_003 + epoch)."""

    def __init__(self, n_views: int, seed: int):
        self.n_views, self.seed, self.epoch, self.start = int(n_views), int(seed), 0, 0

    def set_epoch(self, epoch: int, start: int = 0) -> None:
        """Select the epoch; start skips the views already done (mid-epoch resume)."""
        self.epoch, self.start = int(epoch), int(start)

    def order(self, epoch: int) -> list[int]:
        generator = torch.Generator().manual_seed(self.seed * 1_000_003 + int(epoch))
        return torch.randperm(self.n_views, generator=generator).tolist()

    def __iter__(self):
        for index in self.order(self.epoch)[self.start:]:
            yield index, self.epoch

    def __len__(self) -> int:
        return self.n_views - self.start


def centre_weights(rt_rows: list[dict], table: dict) -> np.ndarray:
    """Per-class centre weights w_c ~ (A_c / sum A)^-0.5 over the scored classes' training pixels; 0 elsewhere."""
    weights = np.zeros(len(table["names"]), dtype=np.float64)
    area = np.array([sum(row[f"gt_px_{table['id2name'][c]}"] for row in rt_rows) for c in table["scored_ids"]],
                    dtype=np.float64)
    present = area > 0
    if present.any():
        share = area[present] / area[present].sum()
        weights[np.asarray(table["scored_ids"])[present]] = share ** -0.5
        weights /= weights.sum()
    return weights


def crop_window(gt_rt: np.ndarray, counts, weights: np.ndarray, rng: np.random.Generator, crop: int,
                hw: tuple[int, int]) -> tuple[int, int]:
    """Top-left (y0, x0) of one crop: uniform, or centred on a weighted random present class (module docstring)."""
    height, width = hw
    if crop > height or crop > width:
        raise ValueError(f"Crop {crop} exceeds the frame {width}x{height}")
    present = [c for c in range(len(weights)) if weights[c] > 0 and counts[c] >= MIN_CLASS_PX]
    if rng.random() < UNIFORM_P or not present:
        return int(rng.integers(0, height - crop + 1)), int(rng.integers(0, width - crop + 1))
    chance = weights[present] / weights[present].sum()
    target = present[int(rng.choice(len(present), p=chance))]
    ys, xs = np.nonzero(gt_rt[::SUBSAMPLE, ::SUBSAMPLE] == target)
    step = SUBSAMPLE
    if not ys.size:                       # a class thinner than the subsample grid
        (ys, xs), step = np.nonzero(gt_rt == target), 1
    pick = int(rng.integers(ys.size))
    cy = int(ys[pick]) * step + int(rng.integers(-JITTER_PX, JITTER_PX + 1))
    cx = int(xs[pick]) * step + int(rng.integers(-JITTER_PX, JITTER_PX + 1))
    return (int(np.clip(cy - crop // 2, 0, height - crop)), int(np.clip(cx - crop // 2, 0, width - crop)))


# ========================================================================================================
# DATASET AND LOADER
# ========================================================================================================
class ViewDataset(torch.utils.data.Dataset):
    """Deduplicated views of one split; item (i, epoch) -> crops of every renderer of view i.

    Returns {"images": uint8 [R,3,c,c], "targets": uint8 [R,c,c] (loss_target, 255 ignore), "same_label": uint8
    [c,c] (Raster GT == RT GT; all ones without Raster), "renderers": list, "view_id": str}, R being the trained
    renderers (train_renderers, default every renderer present). late_crop (> 0) is used from epoch late_start on.
    Both crop sizes are checked against the first view's frame here, so a late crop that does not fit fails at start
    rather than hours in; so do train_renderers outside renderers and a view without randomized variants.
    """

    def __init__(self, dataset_dir, *, split: str = "train", cache_root=None, crop: int = CROP, seed: int = 50,
                 renderers=RENDERERS, late_crop: int = 0, late_start: int | None = None, aug: str = "none",
                 allow_uncached: bool = False, train_renderers=None, raster_variants: dict | None = None,
                 sensor: dict | None = None, appearance: dict | None = None, parts: dict | None = None,
                 ramp: dict | None = None, copy_paste: dict | None = None, geometry: dict | None = None):
        if aug not in AUGMENTATIONS:
            raise ValueError(f"Unknown augmentation {aug!r}; expected one of {AUGMENTATIONS}")
        if sensor is not None and aug not in ("sensor", "strong"):
            raise ValueError("a sensor randomization needs aug 'sensor' or 'strong'")
        if appearance is not None and aug != "strong":
            raise ValueError("an appearance randomization needs aug 'strong'")
        if parts is not None and aug != "sensor":
            raise ValueError("a part randomization needs aug 'sensor'")
        if ramp is not None and aug != "sensor":
            raise ValueError("a ramp needs aug 'sensor'")
        if copy_paste is not None and list(train_renderers or []) != ["raster"]:
            raise ValueError("copy-paste needs train_renderers ['raster'] (Raster-only training)")
        if geometry is not None and aug == "geo_photo":
            raise ValueError("aug 'geo_photo' turns and flips the view itself; flips and turns would do it twice")
        self.ramp = load_ramp(ramp) if ramp is not None else None
        self.copy_paste = load_copy_paste(copy_paste) if copy_paste is not None else None
        self.geometry = load_geometry(geometry) if geometry is not None else None
        self._ramped: dict[int, tuple] = {}
        rows, meta = read_dataset(dataset_dir)
        self.table, self.roots, self.cache_root = class_table(meta["classes"]), roots(meta), cache_root
        if parts is not None and [self.table["id2name"].get(c) for c in COMPONENT_IDS] != list(PART_NAMES):
            raise ValueError(f"the part randomization expects components {PART_NAMES} as ids 1-8")
        self.parts = load_parts(parts) if parts is not None else None
        self.crop, self.seed, self.late_crop, self.late_start, self.aug = crop, seed, late_crop, late_start, aug
        self.sensor = (load_sensor(sensor) if aug == "sensor" else
                       load_sensor({**STRONG_SENSOR, **(sensor or {})}) if aug == "strong" else None)
        self.appearance = load_appearance(appearance) if aug == "strong" else None
        by_view = defaultdict(dict)
        for row in rows:
            if row["split"] == split and row["duplicate_of"] is None and row["renderer"] in renderers:
                by_view[row["physical_view_id"]][row["renderer"]] = row
        self.views = [(view, [by[r] for r in RENDERERS if r in by]) for view, by in sorted(by_view.items())]
        if not self.views or any(view_rows[0]["renderer"] != "rt" for _, view_rows in self.views):
            raise ValueError(f"Split {split!r} needs views that each hold an RT row (the crop window reads its GT)")
        present = [name for name in RENDERERS if any(name in {row["renderer"] for row in view_rows}
                                                     for _, view_rows in self.views)]
        self.train_renderers = tuple(present if train_renderers is None else
                                     [name for name in RENDERERS if name in set(train_renderers)])
        if not self.train_renderers or set(train_renderers or ()) - set(present):
            raise ValueError(f"train_renderers {train_renderers} must name renderers of split {split!r}: {present}")
        self.raster_variants = raster_variants
        if raster_variants is not None:
            if "raster" not in self.train_renderers:
                raise ValueError("Raster variants need 'raster' among the trained renderers")
            missing = [view for view, view_rows in self.views
                       if any(row["renderer"] == "raster" for row in view_rows) and not raster_variants.get(view)]
            if missing:
                raise ValueError(f"{len(missing)} {split} views have no randomized Raster variants, e.g. {missing[0]}")
        self.weights = centre_weights([view_rows[0] for _, view_rows in self.views], self.table)
        first = self.views[0][1][0]
        height, width = decode_mask(self.roots[first["image_root"]] / first["gt_path"]).shape
        if too_big := [size for size in (crop, late_crop) if size > min(height, width)]:
            raise ValueError(f"Crop {too_big[0]} does not fit the {width}x{height} frames of split {split!r}")
        if cache_root is not None:
            missing = uncached_rows([row for _, view_rows in self.views for row in view_rows
                                     if row["renderer"] in self.train_renderers], cache_root)
            if missing and not allow_uncached:
                raise ValueError(f"{len(missing)} {split} images have no entry in the RGB cache {cache_root}; fill it "
                                 "with python -m G2_benchmark.dataset.images --dataset <dataset>, or allow uncached")
            if missing:
                print(f"[g3-seg data] {len(missing)} {split} images are not cached and decode from PNG", flush=True)

    def __len__(self) -> int:
        return len(self.views)

    def crop_for(self, epoch: int) -> int:
        return self.late_crop if self.late_crop and self.late_start is not None and epoch >= self.late_start \
            else self.crop

    def __getitem__(self, key):
        index, epoch = key
        view_id, view_rows = self.views[index]
        crop = self.crop_for(epoch)
        rng = np.random.default_rng([self.seed, int(epoch), int(index)])
        rt = view_rows[0]
        gt_rt = decode_mask(self.roots[rt["image_root"]] / rt["gt_path"])
        counts = [rt[f"gt_px_{name}"] for name in self.table["names"]]
        y0, x0 = crop_window(gt_rt, counts, self.weights, rng, crop, gt_rt.shape)
        window = (slice(y0, y0 + crop), slice(x0, x0 + crop))
        rt_crop = gt_rt[window]
        inspector = self.table["inspector_id"]
        crops, targets, raster_gt = [], [], None
        trained = [row for row in view_rows if row["renderer"] in self.train_renderers]
        for row in trained:
            image = (self._raster_image(row, view_id, epoch, index)
                     if row["renderer"] == "raster" and self.raster_variants is not None
                     else open_rgb(row, self.roots, self.cache_root))
            crops.append(np.array(image[window], dtype=np.uint8))
            if row["renderer"] == "raster":
                raster_gt = decode_mask(self.roots[row["image_root"]] / row["gt_path"])[window]
                targets.append(loss_target(raster_gt, rt_crop, inspector))
            elif row["gt_path"] == rt["gt_path"]:
                targets.append(loss_target(rt_crop, None, inspector))
            else:
                targets.append(loss_target(decode_mask(self.roots[row["image_root"]] / row["gt_path"])[window],
                                           None, inspector))
        same = (raster_gt == rt_crop) if raster_gt is not None else np.ones_like(rt_crop, dtype=bool)
        if self.copy_paste is not None:
            raster_gt = self._paste(crops[0], targets[0], raster_gt, same, index, epoch, crop)
        images, targets, same = np.stack(crops), np.stack(targets), same.astype(np.uint8)
        if self.geometry is not None:
            turns, mirrored = self.orientation(index, epoch)
            images, targets = _orient(images, turns, mirrored, (1, 2)), _orient(targets, turns, mirrored, (1, 2))
            same, rt_crop = _orient(same, turns, mirrored), _orient(rt_crop, turns, mirrored)
            raster_gt = None if raster_gt is None else _orient(raster_gt, turns, mirrored)
        sensor, parts = self._configs(epoch)
        if self.aug == "geo_photo":
            images, targets, same = _augment(images, targets, same, rng)
        elif self.aug == "sensor" and parts is not None:
            ids = raster_gt if raster_gt is not None else rt_crop
            images = np.stack([_sensor(_parts(image, ids, rng, parts), rng, sensor) for image in images])
        elif self.aug == "sensor":
            images = np.stack([_sensor(image, rng, sensor) for image in images])
        elif self.aug == "strong":
            ids = raster_gt if raster_gt is not None else rt_crop
            images = np.stack([_sensor(_appearance(image, ids, rng, self.appearance), rng, self.sensor)
                               for image in images])
        return {"images": torch.from_numpy(np.ascontiguousarray(images.transpose(0, 3, 1, 2))),
                "targets": torch.from_numpy(np.ascontiguousarray(targets)),
                "same_label": torch.from_numpy(np.ascontiguousarray(same)),
                "renderers": [row["renderer"] for row in trained], "view_id": view_id}

    def _configs(self, epoch: int) -> tuple[dict | None, dict | None]:
        """(sensor, parts) at this epoch's ramp strength; the loaded configurations themselves without a ramp."""
        if self.ramp is None:
            return self.sensor, self.parts
        if epoch not in self._ramped:
            s = ramp_strength(epoch, self.ramp)
            self._ramped[epoch] = (None if self.sensor is None else scaled_sensor(self.sensor, s),
                                   None if self.parts is None else scaled_parts(self.parts, s))
        return self._ramped[epoch]

    def _paste(self, image: np.ndarray, target: np.ndarray, raster_gt: np.ndarray, same: np.ndarray, index: int,
               epoch: int, crop: int) -> np.ndarray:
        """Copy-paste in place: with probability p, components of another view's Raster crop (its own crop rule, on
        PASTE_STREAM) replace the pixels, loss targets and agreement mask under them. Returns the crop's ids after."""
        rng = np.random.default_rng([self.seed, int(epoch), int(index), PASTE_STREAM])
        pasted, donor = rng.random() < self.copy_paste["p"], int(rng.integers(len(self.views) - 1))
        donor += donor >= index                                   # any view but this one
        if not pasted:
            return raster_gt
        donor_rows = {row["renderer"]: row for row in self.views[donor][1]}
        rt_row, raster_row = donor_rows["rt"], donor_rows.get("raster")
        if raster_row is None:
            return raster_gt
        gt_rt = decode_mask(self.roots[rt_row["image_root"]] / rt_row["gt_path"])
        counts = [rt_row[f"gt_px_{name}"] for name in self.table["names"]]
        y0, x0 = crop_window(gt_rt, counts, self.weights, rng, crop, gt_rt.shape)
        window = (slice(y0, y0 + crop), slice(x0, x0 + crop))
        donor_gt = decode_mask(self.roots[raster_row["image_root"]] / raster_row["gt_path"])[window]
        present = [c for c in COMPONENT_IDS if int((donor_gt == c).sum()) >= MIN_CLASS_PX]
        if not present:
            return raster_gt
        chosen = rng.choice(present, size=int(rng.integers(1, min(self.copy_paste["max_parts"], len(present)) + 1)),
                            replace=False)
        donor_image = open_rgb(raster_row, self.roots, self.cache_root)[window]
        donor_target = loss_target(donor_gt, gt_rt[window], self.table["inspector_id"])
        return _paste_parts(image, target, np.array(raster_gt), same, donor_image, donor_target, donor_gt,
                            donor_gt == gt_rt[window], np.isin(donor_gt, chosen))      # decoded masks are read-only

    def raster_choice(self, view_id: str, epoch: int, index: int) -> int:
        """0 for the nominal Raster render, k for randomized variant k (uniform over the nominal and the variants)."""
        options = len(self.raster_variants[view_id])
        return int(np.random.default_rng([self.seed, int(epoch), int(index), VARIANT_STREAM]).integers(options + 1))

    def orientation(self, index: int, epoch: int) -> tuple[int, bool]:
        """(quarter turns, mirrored) of view index at epoch, drawn on GEOMETRY_STREAM; (0, False) without flips and
        turns, or when the draw with probability p does not fire."""
        if self.geometry is None:
            return 0, False
        rng = np.random.default_rng([self.seed, int(epoch), int(index), GEOMETRY_STREAM])
        fires, turns, mirrored = rng.random() < self.geometry["p"], int(rng.integers(4)), bool(rng.random() < 0.5)
        return (turns, mirrored) if fires else (0, False)

    def _raster_image(self, row: dict, view_id: str, epoch: int, index: int) -> np.ndarray:
        choice = self.raster_choice(view_id, epoch, index)
        if choice == 0:
            return open_rgb(row, self.roots, self.cache_root)
        return decode_rgb(self.raster_variants[view_id][choice - 1]["path"])


def make_loader(dataset: ViewDataset, sampler: EpochSampler, workers: int = 8) -> torch.utils.data.DataLoader:
    """One view per item (batch_size None), persistent pinned workers with prefetch 2; at least MIN_WORKERS workers.

    Workers ignore SIGTERM (dataset.images.decode_worker_init); the trainer saves at the next optimizer step.
    """
    if workers < MIN_WORKERS:
        raise ValueError(f"Training loads with at least {MIN_WORKERS} workers, not {workers}")
    return torch.utils.data.DataLoader(dataset, batch_size=None, sampler=sampler, num_workers=workers,
                                       pin_memory=torch.cuda.is_available(), persistent_workers=True,
                                       prefetch_factor=2, worker_init_fn=decode_worker_init)


# ========================================================================================================
# HELPERS
# ========================================================================================================
def _orient(array: np.ndarray, turns: int, mirrored: bool, axes: tuple[int, int] = (0, 1)) -> np.ndarray:
    """array turned by quarter turns in the plane of axes (from the first axis toward the second), then mirrored
    across the second axis if asked."""
    array = np.rot90(array, turns, axes=axes)
    return np.flip(array, axis=axes[1]) if mirrored else array


def _augment(images: np.ndarray, targets: np.ndarray, same: np.ndarray, rng: np.random.Generator):
    """One rot90/flip for every image and mask of the view; brightness, gamma and noise drawn per image."""
    turns, flip = int(rng.integers(4)), bool(rng.random() < 0.5)
    images, targets = _orient(images, turns, flip, (1, 2)), _orient(targets, turns, flip, (1, 2))
    same = _orient(same, turns, flip)
    out = np.empty(images.shape, dtype=np.uint8)
    for k, image in enumerate(images):
        value = (image.astype(np.float32) / 255.0) * rng.uniform(0.8, 1.2)
        value = np.clip(value, 0.0, 1.0) ** rng.uniform(0.8, 1.25)
        value = value + rng.normal(0.0, rng.uniform(0.0, 3.0) / 255.0, size=value.shape)
        out[k] = np.clip(np.rint(value * 255.0), 0, 255).astype(np.uint8)
    return out, np.ascontiguousarray(targets), np.ascontiguousarray(same)


def _appearance(image: np.ndarray, ids: np.ndarray, rng: np.random.Generator, config: dict) -> np.ndarray:
    """Non-realistic appearance randomization of one uint8 HxWx3 crop given its component ids (STRONG_RANDOMIZATION).

    The same count of draws on rng every call (every component slot draws, used or not; per-pixel noise comes from a
    child generator), so the camera randomization drawn after it does not depend on the crop's content.
    """
    value = image.astype(np.float32) / 255.0
    luminance = value @ np.float32([0.299, 0.587, 0.114])
    noise_rng = np.random.default_rng(int(rng.integers(1 << 62)))
    out = value.copy()
    for component in COMPONENT_IDS:
        textured, patterned = rng.random() < config["texture_p"], rng.random() < config["pattern_p"]
        colours = rng.random((2, 3)).astype(np.float32)
        alpha = rng.uniform(*config["texture_alpha"])
        brightness = math.exp(rng.uniform(*np.log(config["texture_brightness"])))
        period = math.exp(rng.uniform(*np.log(config["pattern_period_px"])))
        angle, checks = rng.uniform(0.0, math.pi), rng.random() < 0.5
        region = ids == component
        if not textured or not region.any():
            continue
        ys, xs = np.nonzero(region)
        if patterned:
            u = (xs * math.cos(angle) + ys * math.sin(angle)) / period
            w = (ys * math.cos(angle) - xs * math.sin(angle)) / period
            first = (np.floor(u) + (np.floor(w) if checks else 0)) % 2 == 0
            colour = np.where(first[:, None], colours[0], colours[1])
        else:
            colour = np.broadcast_to(colours[0], (len(ys), 3))
        target = np.clip(luminance[ys, xs] * np.float32(brightness), 0.0, 1.0)
        chroma = colour / (colour @ np.float32([0.299, 0.587, 0.114]) + np.float32(1e-3))[:, None]
        out[ys, xs] = (1 - alpha) * value[ys, xs] + alpha * np.clip(chroma * target[:, None], 0.0, 1.0)
    speckled = rng.random() < config["background_p"]
    amplitude = rng.uniform(*config["background_speckle"])
    flared = rng.random() < config["flare_p"]
    radius_frac, gain = rng.uniform(*config["flare_radius_frac"]), rng.uniform(*config["flare_gain"])
    pick, tint = rng.random(), 0.85 + 0.15 * rng.random(3).astype(np.float32)
    if speckled:
        background = ~np.isin(ids, list(COMPONENT_IDS))
        count = int(background.sum())
        out[background] += np.float32(amplitude) * noise_rng.standard_normal((count, 3), dtype=np.float32) ** 2
    if flared:
        ys, xs = np.nonzero(np.isin(ids, list(COMPONENT_IDS)))
        if len(ys):
            cy, cx = ys[int(pick * len(ys))], xs[int(pick * len(ys))]
        else:
            cy, cx = int(pick * ids.shape[0]), int(pick * ids.shape[1])
        radius = radius_frac * max(ids.shape)
        grid_y, grid_x = np.ogrid[0:ids.shape[0], 0:ids.shape[1]]
        glare = np.float32(gain) * np.exp(-((grid_y - cy) ** 2 + (grid_x - cx) ** 2) / np.float32(radius * radius))
        out = 1.0 - (1.0 - out) * (1.0 - glare[..., None] * tint)
    return np.clip(np.rint(out * 255.0), 0, 255).astype(np.uint8)


def _sensor(image: np.ndarray, rng: np.random.Generator, config: dict) -> np.ndarray:
    """Camera randomization of one uint8 HxWx3 image (SENSOR_RANDOMIZATION); the same count of draws every call.
    With SENSOR_EXTRAS in config, one more draw seeds their child generator after the base draws, so the base
    effects are the same with or without them."""
    from scipy.ndimage import gaussian_filter

    gain = math.exp(rng.uniform(math.log(config["gain"][0]), math.log(config["gain"][1])))
    balance = 1.0 + config["white_balance"] * (2.0 * rng.random(3) - 1.0)
    gamma = rng.uniform(*config["gamma"])
    blur, sigma = rng.random(), rng.uniform(*config["blur_sigma_px"])
    read, shot = rng.uniform(*config["read_noise"]), rng.uniform(*config["shot_noise"])
    noise = rng.standard_normal(image.shape, dtype=np.float32)
    extras = np.random.default_rng(int(rng.integers(1 << 62))) if "jpeg_p" in config else None
    value = np.clip(image.astype(np.float32) / 255.0 * np.float32(gain) * balance.astype(np.float32), 0.0, 1.0)
    value = value ** np.float32(gamma)
    if blur < config["blur_p"]:
        value = gaussian_filter(value, sigma=(sigma, sigma, 0.0), mode="nearest")
    if extras is not None:
        return _sensor_extras(value, noise, read, shot, extras, config)
    value = value + noise * np.sqrt(np.float32(read * read) + np.float32(shot * shot) * value)
    return np.clip(np.rint(value * 255.0), 0, 255).astype(np.uint8)


def _sensor_extras(value: np.ndarray, noise: np.ndarray, read: float, shot: float, rng: np.random.Generator,
                   config: dict) -> np.ndarray:
    """SENSOR_EXTRAS around the base model's noise: every parameter drawn first, in one order. Optics and exposure
    (motion blur, vignetting, black level, stray light, blooming) act before the sensor noise; banding and hot pixels
    after it; JPEG last."""
    moved = rng.random() < config["motion_blur_p"]
    length, angle = rng.uniform(*config["motion_blur_px"]), rng.uniform(0.0, math.pi)
    vignette, centre = rng.uniform(*config["vignetting"]), (rng.uniform(0.3, 0.7), rng.uniform(0.3, 0.7))
    black = rng.uniform(*config["black_level"])
    hazed = rng.random() < config["haze_p"]
    veil, direction, slope = rng.uniform(*config["haze"]), rng.uniform(0.0, 2.0 * math.pi), rng.random()
    bloomed = rng.random() < config["bloom_p"]
    radius, strength = rng.uniform(*config["bloom_radius_px"]), rng.uniform(*config["bloom_strength"])
    banding, density = rng.uniform(*config["row_noise"]), rng.uniform(*config["impulse_density"])
    compressed, quality = rng.random() < config["jpeg_p"], rng.uniform(*config["jpeg_quality"])
    if moved:
        value = E.motion_blur(value, length, angle)
    value = E.black_level(E.vignetting(value, vignette, centre), black)
    if hazed:
        value = E.haze(value, veil, direction, slope)
    if bloomed:
        value = E.bloom(value, config["bloom_threshold"], radius, strength)
    value = E.impulses(E.row_noise(E.shot_read_noise(value, read, shot, noise), banding, rng), density, rng)
    out = E.to_uint8(value)
    return E.jpeg(out, quality) if compressed else out


def _paste_parts(image: np.ndarray, target: np.ndarray, ids: np.ndarray, same: np.ndarray, donor_image: np.ndarray,
                 donor_target: np.ndarray, donor_ids: np.ndarray, donor_same: np.ndarray,
                 mask: np.ndarray) -> np.ndarray:
    """Copy-paste in place: where mask is set, the donor's pixels, loss targets, component ids and Raster/RT agreement
    replace this crop's. Returns ids (changed in place)."""
    image[mask] = donor_image[mask]
    target[mask] = donor_target[mask]
    ids[mask] = donor_ids[mask]
    same[mask] = donor_same[mask]
    return ids


def _parts(image: np.ndarray, ids: np.ndarray, rng: np.random.Generator, config: dict) -> np.ndarray:
    """Per-part brightness, contrast and soft shadow of one uint8 HxWx3 crop given its component ids
    (PART_RANDOMIZATION); every channel of a pixel gets the same factor, so hues stay. The same count of draws on
    rng every call (every part draws, present or not; the shadow field comes from a child generator), so the camera
    randomization after it does not depend on the crop's content."""
    from PIL import Image

    value = image.astype(np.float32) / 255.0
    luminance = value @ np.float32([0.299, 0.587, 0.114])
    field_rng = np.random.default_rng(int(rng.integers(1 << 62)))
    factor = np.ones(ids.shape, dtype=np.float32)
    field = None
    for component, part in zip(COMPONENT_IDS, PART_NAMES):
        brightness = math.exp(rng.uniform(*np.log(config[f"{part}_brightness"])))
        contrast = math.exp(rng.uniform(*np.log(config[f"{part}_contrast"])))
        shadowed = rng.random() < config[f"{part}_shadow_p"]
        depth, share = rng.uniform(*config[f"{part}_shadow_depth"]), rng.uniform(*config["shadow_share"])
        region = ids == component
        if not region.any():
            continue
        scale = np.full(int(region.sum()), np.float32(brightness), dtype=np.float32)
        if contrast != 1.0:
            lum = luminance[region]
            lit = lum > np.float32(1.0 / 255.0)
            if lit.any():
                centre = np.float32(np.exp(np.log(lum[lit]).mean()))
                scale[lit] *= (lum[lit] / centre) ** np.float32(contrast - 1.0)
        if shadowed:
            if field is None:              # one smooth random field per crop, thresholded per part
                grid = field_rng.random((SHADOW_GRID, SHADOW_GRID)).astype(np.float32)
                field = np.asarray(Image.fromarray(grid).resize((ids.shape[1], ids.shape[0]),
                                                                Image.Resampling.BILINEAR))
            level = np.quantile(field, 1.0 - share)
            shade = np.clip((field[region] - level) / np.float32(SHADOW_EDGE) + 0.5, 0.0, 1.0)
            scale *= 1.0 - np.float32(depth) * shade
        factor[region] = scale
    return E.to_uint8(value * factor[..., None])
