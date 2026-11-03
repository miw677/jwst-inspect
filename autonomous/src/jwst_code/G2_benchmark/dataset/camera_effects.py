"""Camera, optics and downlink effects on one image, shared by the training-time camera randomization (training.data)
and the scoring stress test (eval.camera_model). Images are float32 (H, W, 3) on the [0, 1] scale (values may leave it
until the caller clips), except jpeg, which takes and returns uint8. Every strength is an argument and every random
draw comes from the generator passed in, so the caller decides what is random and what is fixed. No torch or
interface imports.
"""
from __future__ import annotations

import io
import math

import numpy as np


def motion_blur(value: np.ndarray, length_px: float, angle: float) -> np.ndarray:
    """The image averaged over a line of length_px pixels at angle (radians): whole-pixel shifts, edges repeated.
    Under 1.5 px it returns the image unchanged."""
    steps = int(round(length_px))
    if steps < 2:
        return value
    out = np.zeros_like(value)
    for k in range(steps):
        t = k - (steps - 1) / 2.0
        out += _shift(value, int(round(t * math.sin(angle))), int(round(t * math.cos(angle))))
    return out / np.float32(steps)


def _shift(value: np.ndarray, dy: int, dx: int) -> np.ndarray:
    """value moved by (dy, dx) pixels: out[y, x] = value[y - dy, x - dx], the border filled from the nearest edge."""
    padded = np.pad(value, ((abs(dy), abs(dy)), (abs(dx), abs(dx)), (0, 0)), mode="edge")
    height, width = value.shape[:2]
    y0, x0 = abs(dy) - dy, abs(dx) - dx
    return padded[y0:y0 + height, x0:x0 + width]


def vignetting(value: np.ndarray, strength: float, centre: tuple[float, float] = (0.5, 0.5)) -> np.ndarray:
    """Radial falloff: brightness times 1 - strength x (r / r_max)^2, r measured from centre (as fractions of the
    height and width) and r_max the distance to the farthest corner."""
    if strength <= 0:
        return value
    height, width = value.shape[:2]
    cy, cx = centre[0] * (height - 1), centre[1] * (width - 1)
    yy, xx = np.ogrid[0:height, 0:width]
    r2 = ((yy - cy) ** 2 + (xx - cx) ** 2).astype(np.float32)
    r2_max = max((y - cy) ** 2 + (x - cx) ** 2 for y in (0, height - 1) for x in (0, width - 1))
    return value * (1.0 - np.float32(strength) * r2 / np.float32(max(r2_max, 1.0)))[..., None]


def black_level(value: np.ndarray, level: float) -> np.ndarray:
    """A camera black level: everything at or below level goes to black and the rest is stretched back to the full
    range, (value - level) / (1 - level), clipped at zero. Deep shadows stay black instead of grey."""
    if level <= 0:
        return value
    return np.clip((value - np.float32(level)) / np.float32(1.0 - level), 0.0, None)


def haze(value: np.ndarray, level: float, direction: float = 0.0, slope: float = 0.0) -> np.ndarray:
    """Stray light: a veil added to every pixel, level at the image centre, changing linearly across the image along
    direction (radians) by up to slope x level at the edges (never below zero)."""
    if level <= 0:
        return value
    height, width = value.shape[:2]
    yy, xx = np.ogrid[0:height, 0:width]
    along = ((xx / max(width - 1, 1) - 0.5) * math.cos(direction)
             + (yy / max(height - 1, 1) - 0.5) * math.sin(direction)).astype(np.float32)
    veil = np.float32(level) * (1.0 + np.float32(2.0 * slope) * along)
    return value + np.clip(veil, 0.0, None)[..., None]


def bloom(value: np.ndarray, threshold: float, radius_px: float, strength: float) -> np.ndarray:
    """Blooming around glints: the light above threshold, spread by a Gaussian of radius_px and added back at
    strength (relative to the brightest possible glint)."""
    from scipy.ndimage import gaussian_filter

    if strength <= 0 or radius_px <= 0:
        return value
    bright = np.clip(value - np.float32(threshold), 0.0, None)
    if not bright.any():
        return value
    spread = gaussian_filter(bright, sigma=(radius_px, radius_px, 0.0), mode="constant")
    return value + np.float32(strength / max(1.0 - threshold, 1e-3)) * spread


def shot_read_noise(value: np.ndarray, read: float, shot: float, normal: np.ndarray) -> np.ndarray:
    """Sensor noise with standard deviation sqrt(read^2 + shot^2 x value) on the [0, 1] scale; normal holds the
    standard-normal draws (same shape as value), so callers keep their own draw order."""
    return value + normal * np.sqrt(np.float32(read * read) + np.float32(shot * shot) * np.clip(value, 0.0, None))


def row_noise(value: np.ndarray, sigma: float, rng: np.random.Generator) -> np.ndarray:
    """Readout banding: one offset per row with standard deviation sigma, the same in every channel."""
    if sigma <= 0:
        return value
    return value + np.float32(sigma) * rng.standard_normal((value.shape[0], 1, 1), dtype=np.float32)


def impulses(value: np.ndarray, density: float, rng: np.random.Generator) -> np.ndarray:
    """Hot pixels and radiation hits: about density of the pixels set to a near-white level (0.7-1, all channels)."""
    if density <= 0:
        return value
    height, width = value.shape[:2]
    count = int(rng.binomial(height * width, min(float(density), 1.0)))
    if not count:
        return value
    out = value.copy()
    ys, xs = np.divmod(rng.integers(0, height * width, size=count), width)
    out[ys, xs] = rng.uniform(0.7, 1.0, size=(count, 1)).astype(np.float32)
    return out


def jpeg(image: np.ndarray, quality: float) -> np.ndarray:
    """A JPEG round trip of a uint8 (H, W, 3) image at quality (1-95) with PIL's defaults (4:2:0 chroma)."""
    from PIL import Image

    buffer = io.BytesIO()
    Image.fromarray(image).save(buffer, format="JPEG", quality=int(round(quality)))
    buffer.seek(0)
    with Image.open(buffer) as decoded:
        return np.array(decoded.convert("RGB"))


def to_uint8(value: np.ndarray) -> np.ndarray:
    """float [0, 1] (clipped) to uint8, rounded to the nearest level."""
    return np.clip(np.rint(value * 255.0), 0, 255).astype(np.uint8)
