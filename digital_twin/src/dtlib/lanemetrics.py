"""Lane-against-reference measurements for the rasterization study: one display frame per lane, then appearance, region, label and depth parity on the device.

RTX's rgb annotator is the display frame, and its capture report records the encoding it was written in
(rgb_encoding, judged against the frame's own HdrColor). A capture that rendered HdrColor on the rgb render product
wrote rgb linear in radiance, with no sRGB transfer, although /rtx/post/tonemap/enableSrgbToGamma reads back true
(raster_verdict_v1, lane_fixtures_v1); since HdrColor renders on its own product the rgb carries the declared sRGB
transfer. Storm and nvdiffrast return linear radiance, which is exposed with the gain RTX's output was measured to
carry, encoded as the reference's frames were and clamped to eight bits, so every lane reaches the G1-18 metrics as
the same kind of frame.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from dtlib import regression

DISPLAY_ENCODINGS = ("linear", "srgb")


def display_from_linear(linear_rgb: np.ndarray, gain: float, encoding: str = "linear") -> np.ndarray:
    """An eight-bit opaque rgba display frame from linear radiance under an exposure gain, in the encoding the reference frame it is compared with was written in."""
    if encoding not in DISPLAY_ENCODINGS:
        raise ValueError(f"display encoding {encoding!r} is not one of {DISPLAY_ENCODINGS}")
    exposed = np.clip(np.asarray(linear_rgb, dtype=np.float64)[..., :3] * gain, 0.0, 1.0)
    if encoding == "srgb":
        exposed = np.where(exposed <= 0.0031308, 12.92 * exposed, 1.055 * np.power(exposed, 1 / 2.4) - 0.055)
    rgb = np.clip(np.rint(exposed * 255.0), 0, 255).astype(np.uint8)
    return np.concatenate([rgb, np.full(rgb.shape[:2] + (1,), 255, dtype=np.uint8)], axis=-1)


def luma_linear(rgba: np.ndarray) -> np.ndarray:
    """Rec. 709 luminance of an eight-bit display frame written linear in radiance."""
    rgb = np.asarray(rgba, dtype=np.float64)[..., :3] / 255.0
    w = regression.LUMA_WEIGHTS
    return rgb[..., 0] * w[0] + rgb[..., 1] * w[1] + rgb[..., 2] * w[2]


def semantic_names(semantic: np.ndarray, id_to_labels: dict[str, Any]) -> dict[int, str]:
    """Map the ids a segmentation buffer carries to class names, from RTX's idToLabels or a lane's own class table."""
    names = {}
    for key, value in id_to_labels.items():
        label = value.get("class") if isinstance(value, dict) else value
        names[int(key)] = str(label)
    return {int(i): names.get(int(i), "UNLABELLED") for i in np.unique(semantic)}


def compare(reference: np.ndarray, lane: np.ndarray, *, xp: Any, gaussian: Any, tile: int, reference_distance: np.ndarray, lane_distance: np.ndarray | None, reference_classes: np.ndarray | None, class_names: dict[int, str], lane_classes: np.ndarray | None = None, lane_class_names: dict[int, str] | None = None) -> dict[str, Any]:
    """Appearance, region, depth and label parity of one lane frame against the reference frame of the same view."""
    ref_d, lane_d = xp.asarray(reference), xp.asarray(lane)
    la, lb = regression.luma(ref_d, xp=xp), regression.luma(lane_d, xp=xp)
    ra, rb = regression.flatten(ref_d, xp=xp), regression.flatten(lane_d, xp=xp)
    delta_levels = xp.abs(ra - rb).mean(axis=-1) * 255.0
    target = xp.asarray(np.isfinite(reference_distance))
    row: dict[str, Any] = {
        "mapd_levels": regression.mapd(ref_d, lane_d, xp=xp) * 255.0,
        "ssim": regression.ssim(la, lb, gaussian=gaussian),
        "worst_tile_mad_levels": regression.worst_tile_mad(la, lb, tile=tile, xp=xp) * 255.0,
        "changed_fraction": float((delta_levels > 0.5).mean()),
        "target_fraction": float(target.mean()),
        "target_mad_levels": float(delta_levels[target].mean()) if bool(target.any()) else float("nan"),
        "background_mad_levels": float(delta_levels[~target].mean()) if bool((~target).any()) else float("nan"),
        "target_luma_ratio": float(la[target].mean() / lb[target].mean()) if bool(target.any()) and float(lb[target].mean()) > 0 else float("nan"),
        "saturated_fraction_reference": float((ra >= 1.0).any(axis=-1).mean()),
        "saturated_fraction_lane": float((rb >= 1.0).any(axis=-1).mean()),
    }
    if reference_classes is not None:
        ids = xp.asarray(reference_classes)
        for class_id, name in class_names.items():
            mask = (ids == class_id) & target
            count = int(mask.sum())
            if count:
                row[f"class_mad_levels::{name}"] = float(delta_levels[mask].mean())
                row[f"class_pixels::{name}"] = count
    if lane_distance is not None:
        ld = np.asarray(lane_distance)
        both = np.isfinite(reference_distance) & np.isfinite(ld)
        either = np.isfinite(reference_distance) | np.isfinite(ld)
        row["coverage_agreement"] = float(both.sum() / either.sum()) if either.any() else float("nan")
        if both.any():
            dd = np.abs(ld[both] - reference_distance[both])
            row["depth_abs_median_m"] = float(np.median(dd))
            row["depth_abs_p99_m"] = float(np.percentile(dd, 99))
    if reference_classes is not None and lane_classes is not None and lane_class_names is not None:
        ref_named = np.vectorize(class_names.get)(np.asarray(reference_classes))
        lane_named = np.vectorize(lane_class_names.get)(np.asarray(lane_classes))
        labelled = np.isfinite(reference_distance)
        row["label_agreement"] = float((ref_named[labelled] == lane_named[labelled]).mean()) if labelled.any() else float("nan")
    return row
