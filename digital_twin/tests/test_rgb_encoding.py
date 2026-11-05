"""The rgb encoding check judges lit pixels, so a small lit target on a black frame is decided rather than averaged away."""

from __future__ import annotations

import numpy as np

from programs import capture_suite


def frame(lit_side: int, size: int = 256, level: float = 0.18) -> np.ndarray:
    """An unclipped colour frame that is black except for a lit square."""
    hdr = np.zeros((size, size, 4), dtype=np.float32)
    ramp = np.linspace(level / 4, level, lit_side, dtype=np.float32)
    hdr[:lit_side, :lit_side, :3] = ramp[:, None, None] * np.array([1.0, 0.8, 0.5], dtype=np.float32)
    hdr[..., 3] = 1.0
    return hdr


def encode(hdr: np.ndarray, srgb: bool) -> np.ndarray:
    """The eight-bit rgb a renderer would deliver from this colour, sRGB-encoded or linear."""
    linear = np.clip(hdr[..., :3], 0.0, 1.0)
    value = np.where(linear <= 0.0031308, 12.92 * linear, 1.055 * linear ** (1 / 2.4) - 0.055) if srgb else linear
    rgb = np.concatenate([np.round(value * 255.0), np.full(linear.shape[:2] + (1,), 255.0)], axis=-1)
    return rgb.astype(np.uint8)


def test_a_small_lit_target_on_black_is_decided_both_ways() -> None:
    hdr = frame(lit_side=24)
    srgb = capture_suite.classify_rgb_encoding(encode(hdr, srgb=True), hdr, "Linear (Off)")
    linear = capture_suite.classify_rgb_encoding(encode(hdr, srgb=False), hdr, "Linear (Off)")
    assert srgb["encoding"] == "srgb" and linear["encoding"] == "linear"
    assert srgb["lit_pixels"] == 24 * 24 and srgb["lit_share"] < 0.01


def test_a_non_linear_tone_mapper_is_never_judged() -> None:
    hdr = frame(lit_side=64)
    judged = capture_suite.classify_rgb_encoding(encode(hdr, srgb=False), hdr, "Aces")
    assert judged["encoding"] == "undetermined" and "not in DT_CAPTURE_RGB_ENCODING_LINEAR_OPS" in judged["reason"]
    assert judged["mean_abs_to_srgb_of_hdr"] is None


def test_too_few_lit_pixels_leave_it_undetermined() -> None:
    hdr = frame(lit_side=4)
    judged = capture_suite.classify_rgb_encoding(encode(hdr, srgb=False), hdr, "Linear (Off)")
    assert judged["encoding"] == "undetermined" and judged["lit_pixels"] == 16
