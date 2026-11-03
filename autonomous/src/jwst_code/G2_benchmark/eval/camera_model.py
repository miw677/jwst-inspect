"""One fixed camera for the scoring stress test: every scored image passes through the same exposure, optics, sensor and
downlink effects (dataset.camera_effects) before the model sees it. Parameters are single values, not ranges, because
the stress test is one camera rather than a randomization. Each frame's random draws (sensor noise, banding, hot
pixels) come from a generator seeded by the camera's seed and the row's id, so a rescore reproduces the images exactly
and every model scored in one pass sees the same ones.

Keys (CAMERA_DEFAULTS, all neutral): name; seed; exposure (gain on the decoded image, then clipped) and gamma; optics
blur_sigma_px (Gaussian PSF), motion_blur_px at motion_blur_angle_deg, vignetting (corner darkening, about the frame
centre) and haze (a uniform stray-light veil); blooming around light above bloom_threshold, radius bloom_radius_px,
strength bloom_strength; sensor read_noise and shot_noise (standard deviation sqrt(read^2 + shot^2 x value) on the
[0, 1] scale), row_noise (banding) and impulse_density (hot pixels and radiation hits); jpeg_quality (0 for none).
"""
from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path

import numpy as np

from G2_benchmark.dataset import camera_effects as E


CAMERA_DEFAULTS = {"name": "neutral", "seed": 0, "exposure": 1.0, "gamma": 1.0, "blur_sigma_px": 0.0,
                   "motion_blur_px": 0.0, "motion_blur_angle_deg": 0.0, "vignetting": 0.0, "haze": 0.0,
                   "bloom_threshold": 0.95, "bloom_radius_px": 0.0, "bloom_strength": 0.0, "read_noise": 0.0,
                   "shot_noise": 0.0, "row_noise": 0.0, "impulse_density": 0.0, "jpeg_quality": 0}
_POSITIVE = ("exposure", "gamma")
_FRACTIONS = ("vignetting", "impulse_density")


def load(config) -> dict:
    """CAMERA_DEFAULTS with the given mapping (or JSON file) values, each checked; unknown keys are refused."""
    if isinstance(config, (str, Path)):
        config = json.loads(Path(config).read_text(encoding="utf-8"))
    config = dict(config or {})
    unknown = sorted(set(config) - set(CAMERA_DEFAULTS))
    if unknown:
        raise ValueError(f"unknown camera model keys: {unknown}")
    values = {**CAMERA_DEFAULTS, **config}
    if not isinstance(values["name"], str) or not values["name"]:
        raise ValueError(f"name must be a non-empty string, not {values['name']!r}")
    if not isinstance(values["seed"], int) or values["seed"] < 0:
        raise ValueError(f"seed must be a non-negative integer, not {values['seed']!r}")
    for key, value in values.items():
        if key in ("name", "seed"):
            continue
        if not isinstance(value, (int, float)) or not math.isfinite(value) or value < 0:
            raise ValueError(f"{key} must be a finite number >= 0, not {value!r}")
        if key in _POSITIVE and value <= 0:
            raise ValueError(f"{key} must be > 0, not {value!r}")
        if key in _FRACTIONS and value > 1:
            raise ValueError(f"{key} must be at most 1, not {value!r}")
        values[key] = float(value) if key != "jpeg_quality" else int(round(value))
    if not 0 < values["bloom_threshold"] < 1:
        raise ValueError(f"bloom_threshold must lie in (0, 1), not {values['bloom_threshold']!r}")
    if values["jpeg_quality"] > 95:
        raise ValueError(f"jpeg_quality must be 0 (none) or 1-95, not {values['jpeg_quality']!r}")
    return values


def frame_rng(config: dict, key: str) -> np.random.Generator:
    """The generator of one frame: the camera's seed and the first 8 bytes of sha256(key)."""
    digest = int.from_bytes(hashlib.sha256(key.encode("utf-8")).digest()[:8], "little")
    return np.random.default_rng([int(config["seed"]), digest])


def apply(rgb: np.ndarray, key: str, config: dict) -> np.ndarray:
    """uint8 (H, W, 3) through the camera; key (a dataset row id) seeds the frame's draws."""
    from scipy.ndimage import gaussian_filter

    rng = frame_rng(config, key)
    value = np.clip(rgb.astype(np.float32) / 255.0 * np.float32(config["exposure"]), 0.0, 1.0)
    if config["gamma"] != 1.0:
        value = value ** np.float32(config["gamma"])
    if config["blur_sigma_px"] > 0:
        value = gaussian_filter(value, sigma=(config["blur_sigma_px"], config["blur_sigma_px"], 0.0), mode="nearest")
    value = E.motion_blur(value, config["motion_blur_px"], math.radians(config["motion_blur_angle_deg"]))
    value = E.haze(E.vignetting(value, config["vignetting"]), config["haze"])
    value = E.bloom(value, config["bloom_threshold"], config["bloom_radius_px"], config["bloom_strength"])
    if config["read_noise"] > 0 or config["shot_noise"] > 0:
        value = E.shot_read_noise(value, config["read_noise"], config["shot_noise"],
                                  rng.standard_normal(value.shape, dtype=np.float32))
    value = E.impulses(E.row_noise(value, config["row_noise"], rng), config["impulse_density"], rng)
    out = E.to_uint8(value)
    return E.jpeg(out, config["jpeg_quality"]) if config["jpeg_quality"] else out
