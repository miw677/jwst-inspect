"""Place primary mirror segments in the JWST V frame and name each flight position from a cited layout."""

import argparse
import json
import math
import os
from pathlib import Path

import numpy as np
from pxr import Usd, UsdGeom


def _centre(cache, stage, path):
    prim = stage.GetPrimAtPath(path)
    if not prim.IsValid():
        raise RuntimeError(f"flight frame anchor is absent: {path}")
    return np.asarray(cache.ComputeWorldBound(prim).ComputeAlignedRange().GetMidpoint(), dtype=np.float64)


def v_frame(stage, anchors):
    """Derive unit V1, V2, V3 from the scene's primary, secondary and sunshield centres."""
    cache = UsdGeom.BBoxCache(Usd.TimeCode.Default(), [UsdGeom.Tokens.default_, UsdGeom.Tokens.render])
    primary = _centre(cache, stage, anchors["v1_from"])
    v1 = _centre(cache, stage, anchors["v1_to"]) - primary
    v1 /= np.linalg.norm(v1)
    away = primary - _centre(cache, stage, anchors["v3_away_from"])
    v3 = away - v1 * (away @ v1)
    v3 /= np.linalg.norm(v3)
    return cache, primary, v1, np.cross(v3, v1), v3


def flight_labels(stage, layout):
    """Return each segment's ring, angle and flight label; fail when positions are ambiguous."""
    tolerance = float(os.environ.get("G1_12S_LAYOUT_ANGLE_TOL_DEG", "2.0"))
    cache, primary, _, v2, v3 = v_frame(stage, layout["frame"]["scene_anchors"])
    root = stage.GetPrimAtPath(layout["frame"]["scene_anchors"]["segments_root"])
    placed = []
    for prim in root.GetChildren():
        offset = np.asarray(cache.ComputeWorldBound(prim).ComputeAlignedRange().GetMidpoint()) - primary
        a, b = float(offset @ v2), float(offset @ v3)
        placed.append((str(prim.GetPath()), math.hypot(a, b), math.degrees(math.atan2(b, a))))
    rings = sorted(layout["layout"]["rings"].items(), key=lambda item: item[1]["order"])
    counts = [len(ring["positions_deg"]) for _, ring in rings]
    if len(placed) != sum(counts):
        raise RuntimeError(f"segment count {len(placed)} differs from the layout's {sum(counts)} positions")
    by_radius = sorted(placed, key=lambda row: row[1])
    labels, start = {}, 0
    for (letter, ring), count in zip(rings, counts):
        for path, radius, angle in by_radius[start:start + count]:
            label, nominal = min(ring["positions_deg"].items(), key=lambda item: abs((angle - item[1] + 180) % 360 - 180))
            miss = abs((angle - nominal + 180) % 360 - 180)
            if miss > tolerance:
                raise RuntimeError(f"{path} sits {miss:.2f} deg from the nearest {letter} position; tolerance {tolerance} deg")
            labels[path] = {"flight": label, "ring": letter, "radius_m": radius, "angle_deg": angle, "miss_deg": miss}
        start += count
    if len({row["flight"] for row in labels.values()}) != len(labels):
        raise RuntimeError("two segments resolved to one flight position")
    return labels


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", required=True)
    parser.add_argument("--layout", required=True)
    parser.add_argument("--out")
    args = parser.parse_args()
    labels = flight_labels(Usd.Stage.Open(args.stage), json.loads(Path(args.layout).read_text()))
    for path, row in sorted(labels.items()):
        print(f"{path} flight={row['flight']} radius_m={row['radius_m']:.4f} angle_deg={row['angle_deg']:.2f} miss_deg={row['miss_deg']:.2f}", flush=True)
    if args.out:
        Path(args.out).write_text(json.dumps(labels, indent=2) + "\n")


if __name__ == "__main__":
    main()
