#!/usr/bin/env python3
"""Measure the supplied VERITAS H reference renders with colour and texture thresholds and write reproducible pixel measurements with metre estimates."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image

PACKAGE = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PACKAGE / "src"))

SCHEMA = "inspector-reference-measurements-v1"


def knob(name: str, default: float) -> float:
    import os

    return float(os.environ.get(name, default))


def span(mask: np.ndarray, axis: int, floor: float) -> tuple[int, int]:
    """First and last index along an axis where the mask density exceeds the floor."""
    profile = mask.mean(axis=axis)
    hits = np.where(profile > floor)[0]
    if not hits.size:
        raise ValueError("threshold matched nothing; adjust the detector floor knob")
    return int(hits.min()), int(hits.max())


def measure_front(image: np.ndarray) -> list[dict]:
    """Front reference: arm faces, crimson stripes, radiator interruption, bus face, dish, array strip."""
    r, g, b = image[..., 0], image[..., 1], image[..., 2]
    lum = image.mean(-1)
    sat = image.max(-1) - image.min(-1)
    height, width = lum.shape
    rows: list[dict] = []
    red = (r > knob("INSPECTOR_REF_RED_R_MIN", 150)) & (g < knob("INSPECTOR_REF_RED_GB_MAX", 90)) & (b < knob("INSPECTOR_REF_RED_GB_MAX", 90))
    white = (lum > knob("INSPECTOR_REF_WHITE_LUM_MIN", 170)) & (sat < knob("INSPECTOR_REF_WHITE_SAT_MAX", 40))
    metal = (lum > knob("INSPECTOR_REF_METAL_LUM_MIN", 120)) & (sat < knob("INSPECTOR_REF_METAL_SAT_MAX", 30))
    blue = (b > knob("INSPECTOR_REF_BLUE_B_MIN", 70)) & (b > r + knob("INSPECTOR_REF_BLUE_MARGIN", 25)) & (b > g + knob("INSPECTOR_REF_BLUE_MARGIN", 25))
    half = width // 2
    for side, sl in (("left", slice(0, half)), ("right", slice(half, width))):
        offset = 0 if side == "left" else half
        x0, x1 = span(red[:, sl], 0, 0.02)
        y0, y1 = span(red[:, sl], 1, 0.002)
        rows.append({"image": "front", "feature": f"stripe_{side}", "x0": x0 + offset, "x1": x1 + offset, "y0": y0, "y1": y1, "detector": "crimson colour threshold"})
        column = (x0 + x1) // 2 + offset
        red_rows = np.where(red[:, column])[0]
        gaps = np.where(np.diff(red_rows) > 3)[0]
        for k, gap in enumerate(gaps):
            rows.append({"image": "front", "feature": f"stripe_{side}_gap{k}", "x0": column, "x1": column, "y0": int(red_rows[gap]), "y1": int(red_rows[gap + 1]), "detector": "stripe interruption along its centre column (radiator plate)"})
        wx0, wx1 = span(white[:, sl], 0, knob("INSPECTOR_REF_ARM_WHITE_FLOOR", 0.45))
        wy0, wy1 = span(white[:, offset + wx0 : offset + wx1 + 1], 1, 0.3)
        rows.append({"image": "front", "feature": f"arm_face_{side}", "x0": wx0 + offset, "x1": wx1 + offset, "y0": wy0, "y1": wy1, "detector": "white low-saturation face columns"})
        bx0, bx1 = span(blue[:, sl], 0, knob("INSPECTOR_REF_ARRAY_FLOOR", 0.05))
        by0, by1 = span(blue[:, offset + bx0 : offset + bx1 + 1], 1, 0.2)
        rows.append({"image": "front", "feature": f"array_{side}", "x0": bx0 + offset, "x1": bx1 + offset, "y0": by0, "y1": by1, "detector": "blue solar-cell colour threshold"})
    bus_band = white[int(height * 0.26) : int(height * 0.68), int(width * 0.27) : int(width * 0.74)]
    bx0, bx1 = span(bus_band, 0, knob("INSPECTOR_REF_BUS_FLOOR", 0.3))
    by0, by1 = span(bus_band[:, bx0 : bx1 + 1], 1, 0.3)
    rows.append({"image": "front", "feature": "bus_face_white", "x0": bx0 + int(width * 0.27), "x1": bx1 + int(width * 0.27), "y0": by0 + int(height * 0.26), "y1": by1 + int(height * 0.26), "detector": "white face density inside the central band"})
    dish_band = metal[int(height * 0.23) : int(height * 0.34), int(width * 0.39) : int(width * 0.62)]
    dx0, dx1 = span(dish_band, 0, knob("INSPECTOR_REF_DISH_FLOOR", 0.08))
    dy0, dy1 = span(dish_band[:, dx0 : dx1 + 1], 1, knob("INSPECTOR_REF_DISH_FLOOR", 0.08))
    rows.append({"image": "front", "feature": "dish", "x0": dx0 + int(width * 0.39), "x1": dx1 + int(width * 0.39), "y0": dy0 + int(height * 0.23), "y1": dy1 + int(height * 0.23), "detector": "bright neutral metal in the top-centre band"})
    return rows


def with_scale(rows: list[dict], arm_length_m: float) -> list[dict]:
    """Attach a metres-per-pixel scale from the left arm face height against the source arm length."""
    arm = next(row for row in rows if row["feature"] == "arm_face_left")
    scale = arm_length_m / max(1, arm["y1"] - arm["y0"])
    for row in rows:
        row["width_px"] = row["x1"] - row["x0"] + 1
        row["height_px"] = row["y1"] - row["y0"] + 1
        row["width_m_est"] = round(row["width_px"] * scale, 4)
        row["height_m_est"] = round(row["height_px"] * scale, 4)
        row["metres_per_px"] = round(scale, 6)
        row["scale_basis"] = f"arm_face_left height {arm['y1'] - arm['y0'] + 1} px equals the source arm structure length {arm_length_m} m"
    return rows


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--front", type=Path, required=True)
    parser.add_argument("--oblique", type=Path, required=True)
    parser.add_argument("--arm-length-m", type=float, required=True, help="source arm structure length in metres, read from the retained asset bounds")
    parser.add_argument("--out", type=Path, required=True, help="CSV path; a JSON sidecar with hashes and knobs is written beside it")
    args = parser.parse_args()
    front = np.asarray(Image.open(args.front).convert("RGB")).astype(float)
    rows = with_scale(measure_front(front), args.arm_length_m)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    fields = ["image", "feature", "x0", "x1", "y0", "y1", "width_px", "height_px", "width_m_est", "height_m_est", "metres_per_px", "detector", "scale_basis"]
    with args.out.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    sidecar = {
        "schema": SCHEMA,
        "front": {"path": str(args.front), "sha256": hashlib.sha256(args.front.read_bytes()).hexdigest(), "size_px": list(front.shape[1::-1])},
        "oblique": {"path": str(args.oblique), "sha256": hashlib.sha256(args.oblique.read_bytes()).hexdigest(), "use": "qualitative surface and component reference; not measured (perspective)"},
        "arm_length_m": args.arm_length_m,
        "rows": len(rows),
        "qualification": "pixel measurements on supplied design renders; metre estimates assume the front render is near-orthographic across the arm face and carry no metrology claim",
    }
    args.out.with_suffix(".json").write_text(json.dumps(sidecar, indent=2) + "\n", encoding="utf-8")
    for row in rows:
        print(f"[REFERENCE] {row['image']} {row['feature']:22s} x={row['x0']}..{row['x1']} y={row['y0']}..{row['y1']} w_m={row['width_m_est']} h_m={row['height_m_est']}", flush=True)
    print(f"[REFERENCE done] rows={len(rows)} csv={args.out} scale_m_per_px={rows[0]['metres_per_px']}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
