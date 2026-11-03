"""Four-panel overlays for looking at results: RGB | GT | prediction | difference, scaled down.

Per renderer and scored class, the median and the worst own-scope frame by that class's IoU among frames with at
least 256 GT pixels of it (duplicates left out). Difference panel: green where the prediction matches a valid GT
pixel, red where it does not, grey where the GT is ignored. Written to overlays/<renderer>/<class>_{median,worst}.png,
under overlays/<variant>_<input_mode>/ for a model folder holding several variants (a0_original).
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

from G2_benchmark.dataset.images import decode_mask, decode_rgb
from G2_benchmark.models.taxonomy import metric_target


PALETTE = {0: (0, 0, 0), 1: (31, 119, 180), 2: (255, 127, 14), 3: (44, 160, 44), 4: (214, 39, 40),
           5: (148, 103, 189), 6: (140, 86, 75), 7: (227, 119, 194), 8: (188, 189, 34), 9: (23, 190, 207)}
IGNORE_GREY = (128, 128, 128)
SCALE = 0.25
MIN_GT_PX = 256


def pick_frames(per_frame: list[dict], renderer: str, class_name: str) -> dict:
    """{"median": row, "worst": row} by iou_<class> among own-scope, non-duplicate frames with >= 256 GT pixels."""
    pool = [row for row in per_frame if row["renderer"] == renderer and row["mask_scope"] == "own"
            and not row["duplicate_of"] and int(row[f"gt_px_{class_name}"]) >= MIN_GT_PX
            and row[f"iou_{class_name}"] not in (None, "")]
    if not pool:
        return {}
    pool.sort(key=lambda row: (float(row[f"iou_{class_name}"]), row["row_id"]))
    return {"median": pool[len(pool) // 2], "worst": pool[0]}


def colorize(mask: np.ndarray) -> np.ndarray:
    lut = np.array([PALETTE.get(value, IGNORE_GREY) for value in range(256)], dtype=np.uint8)
    return lut[mask]


def four_panel(rgb: np.ndarray, gt: np.ndarray, pred: np.ndarray, scale: float = SCALE):
    """One PIL image: RGB | GT | prediction | difference, each resized by scale (masks with nearest)."""
    from PIL import Image

    height, width = gt.shape
    size = (max(1, round(width * scale)), max(1, round(height * scale)))
    valid = gt != 255
    diff = np.full((height, width, 3), IGNORE_GREY, dtype=np.uint8)
    diff[valid & (pred == gt)] = (40, 200, 40)
    diff[valid & (pred != gt)] = (220, 40, 40)
    panels = [Image.fromarray(rgb).resize(size, Image.Resampling.BILINEAR)]
    panels += [Image.fromarray(image).resize(size, Image.Resampling.NEAREST)
               for image in (colorize(gt), colorize(pred), diff)]
    canvas = Image.new("RGB", (size[0] * 4, size[1]))
    for k, panel in enumerate(panels):
        canvas.paste(panel, (k * size[0], 0))
    return canvas


def write_overlays(per_frame: list[dict], model_dir, table: dict) -> None:
    """Write the median and worst four-panel images per renderer and scored class into model_dir/overlays/."""
    model_dir = Path(model_dir)
    variants = sorted({(row["variant"], row["input_mode"]) for row in per_frame})
    for variant, mode in variants:
        rows = [row for row in per_frame if (row["variant"], row["input_mode"]) == (variant, mode)]
        base = model_dir / "overlays" / (f"{variant}_{mode}" if len(variants) > 1 else "")
        for renderer in sorted({row["renderer"] for row in rows}):
            for class_name in table["scored_names"]:
                for label, row in pick_frames(rows, renderer, class_name).items():
                    if not row.get("pred_path"):
                        continue
                    gt = metric_target(decode_mask(row["gt_path"]), table["inspector_id"])
                    panel = four_panel(decode_rgb(row["rgb_path"]), gt, decode_mask(model_dir / row["pred_path"]))
                    out = base / renderer / f"{class_name}_{label}.png"
                    out.parent.mkdir(parents=True, exist_ok=True)
                    panel.save(out)
