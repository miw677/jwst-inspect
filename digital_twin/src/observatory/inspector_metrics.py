"""Appearance metrics on the array module the allocation grants: luminance, gradients, detail density, highlights, colour diversity and periodicity, on CuPy inside a shard grant or numpy on the host."""

from __future__ import annotations

import os
from typing import Any

import numpy as np


def array_module(device: str | None = None) -> tuple[Any, str]:
    """CuPy on a visible CUDA device, numpy otherwise; a forced cuda request fails loudly when no device is granted."""
    choice = (device or os.environ.get("INSPECTOR_TEXTURE_DEVICE", "auto")).lower()
    if choice == "cpu":
        return np, "cpu"
    try:
        import cupy

        if cupy.cuda.runtime.getDeviceCount() > 0:
            props = cupy.cuda.runtime.getDeviceProperties(cupy.cuda.runtime.getDevice())
            name = props["name"].decode() if isinstance(props["name"], bytes) else props["name"]
            return cupy, f"cuda:{name}"
        raise RuntimeError("no CUDA device visible")
    except Exception as exc:  # noqa: BLE001
        if choice == "cuda":
            raise RuntimeError(f"INSPECTOR_TEXTURE_DEVICE=cuda but no CUDA device is usable here ({exc}); run inside a scheduled allocation") from exc
        return np, f"cpu (cuda unavailable: {type(exc).__name__})"


def host(xp: Any, value: Any) -> Any:
    return xp.asnumpy(value) if xp is not np else np.asarray(value)


def luminance(rgb: Any, xp: Any = np) -> Any:
    return (0.2126 * rgb[..., 0] + 0.7152 * rgb[..., 1] + 0.0722 * rgb[..., 2]).astype(xp.float32) / 255.0


def sobel(image: Any, xp: Any = np) -> Any:
    gx = xp.zeros_like(image)
    gy = xp.zeros_like(image)
    gx[:, 1:-1] = image[:, 2:] - image[:, :-2]
    gy[1:-1, :] = image[2:, :] - image[:-2, :]
    return xp.hypot(gx, gy)


def foreground_mask(depth: Any, xp: Any = np) -> Any:
    return xp.isfinite(depth) & (depth > 0) & (depth < np.finfo(np.float32).max / 2)


def detail_metrics(rgb: Any, mask: Any, *, edge_floor: float, xp: Any = np) -> dict[str, float]:
    """Edge density, high-frequency energy, highlight share, colour diversity and mean luminance on the masked pixels."""
    lum = luminance(rgb, xp)
    grad = sobel(lum, xp)
    fg = mask & xp.roll(mask, 1, 0) & xp.roll(mask, -1, 0) & xp.roll(mask, 1, 1) & xp.roll(mask, -1, 1)
    count = int(fg.sum())
    if count == 0:
        return {"foreground_pixels": 0, "edge_density": 0.0, "highfreq_energy": 0.0, "highlight_fraction": 0.0, "colour_diversity": 0, "mean_luminance": 0.0}
    lap = xp.abs(4 * lum - xp.roll(lum, 1, 0) - xp.roll(lum, -1, 0) - xp.roll(lum, 1, 1) - xp.roll(lum, -1, 1))
    quant = (rgb[fg] // 16).astype(xp.int32)
    keys = quant[:, 0] * 256 + quant[:, 1] * 16 + quant[:, 2]
    return {
        "foreground_pixels": count,
        "edge_density": float((grad[fg] > edge_floor).mean()),
        "highfreq_energy": float(lap[fg].mean()),
        "highlight_fraction": float((lum[fg] > 0.9).mean()),
        "colour_diversity": int(xp.unique(keys).size),
        "mean_luminance": float(lum[fg].mean()),
    }


def periodicity(rgb: Any, mask: Any, *, axis: int, min_period_px: int, max_period_px: int, xp: Any = np) -> dict[str, float]:
    """Autocorrelation peak of the masked luminance profile along one image axis (array cells, radiator perforations)."""
    lum = luminance(rgb, xp)
    lum = xp.where(mask, lum, xp.nan)
    profile = xp.nanmean(lum, axis=1 - axis)
    profile = profile[xp.isfinite(profile)]
    if int(profile.size) < 2 * max_period_px:
        return {"period_px": 0.0, "peak": 0.0}
    profile = profile - profile.mean()
    corr = xp.correlate(profile, profile, mode="full")[int(profile.size) - 1 :]
    corr = corr / max(float(corr[0]), 1e-9)
    window = corr[min_period_px:max_period_px]
    k = int(xp.argmax(window)) + min_period_px
    return {"period_px": float(k), "peak": float(corr[k])}


def geometry_edges(normals: Any, depth: Any, mask: Any, *, crease_deg: float = 15.0, depth_rel: float = 0.01, xp: Any = np) -> dict[str, float]:
    """Geometric detail from the renderer's geometry buffers: share of masked pixels on a normal crease and on a relative depth discontinuity."""
    n = normals[..., :3]
    fg = mask
    crease = xp.zeros(depth.shape, dtype=bool)
    edge = xp.zeros(depth.shape, dtype=bool)
    cos_floor = float(np.cos(np.radians(crease_deg)))
    for shift, axis in ((1, 0), (-1, 0), (1, 1), (-1, 1)):
        nb = xp.roll(n, shift, axis=axis)
        fgb = xp.roll(fg, shift, axis=axis)
        both = fg & fgb
        cosine = xp.clip((n * nb).sum(-1), -1.0, 1.0)
        crease |= (cosine < cos_floor) & both
        if shift == 1:
            db = xp.roll(depth, shift, axis=axis)
            edge |= (xp.abs(depth - db) / xp.maximum(depth, 1e-6) > depth_rel) & both
    count = int(fg.sum())
    if count == 0:
        return {"crease_density": 0.0, "depth_edge_density": 0.0}
    return {"crease_density": float(crease[fg].mean()), "depth_edge_density": float(edge[fg].mean())}
