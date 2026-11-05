"""Legacy fixture API; use g2_03_fixture_gate.py for G2-03 acceptance."""
import argparse
import json
from pathlib import Path

import numpy as np


def check_plane_depth(depth_path, plane_cfg):
    depth = np.load(depth_path)
    finite = np.isfinite(depth)
    if not finite.any():
        return {"passed": False, "reason": "no finite depth pixels"}
    mean_depth = float(depth[finite].mean())
    expected = plane_cfg["distance_m"]
    tolerance = plane_cfg.get("tolerance_m", 0.01)
    error = abs(mean_depth - expected)
    return {
        "passed": error <= tolerance,
        "mean_depth_m": mean_depth,
        "expected_m": expected,
        "error_m": error,
        "tolerance_m": tolerance,
    }


def project(point_world, camera):
    x, y, z = point_world
    if z <= 0:
        return None
    u = camera["fx"] * x / z + camera["cx"]
    v = camera["fy"] * y / z + camera["cy"]
    return u, v


def check_checkerboard(checkerboard_cfg, camera):
    corners_world = checkerboard_cfg["corners_world"]
    corners_expected = checkerboard_cfg["corners_px_expected"]
    tolerance = checkerboard_cfg.get("tolerance_px", 2)

    errors = []
    for world_pt, expected_px in zip(corners_world, corners_expected):
        projected = project(world_pt, camera)
        if projected is None:
            errors.append(float("inf"))
            continue
        error_px = float(np.hypot(projected[0] - expected_px[0], projected[1] - expected_px[1]))
        errors.append(error_px)

    max_error = max(errors) if errors else float("inf")
    return {
        "passed": max_error <= tolerance,
        "max_error_px": max_error,
        "per_corner_error_px": errors,
        "tolerance_px": tolerance,
    }


def check_sphere_silhouette(mask_path, sphere_cfg):
    from PIL import Image

    mask = np.array(Image.open(mask_path))
    foreground = mask.any(axis=-1) if mask.ndim == 3 else mask > 0
    if not foreground.any():
        return {"passed": False, "reason": "no foreground pixels"}

    ys, xs = np.nonzero(foreground)
    center_px = [float(xs.mean()), float(ys.mean())]
    radius_px = float(np.sqrt(foreground.sum() / np.pi))

    expected_center = sphere_cfg["center_px"]
    expected_radius = sphere_cfg["radius_px"]
    tolerance = sphere_cfg.get("tolerance_px", 2)

    center_error = float(np.hypot(center_px[0] - expected_center[0], center_px[1] - expected_center[1]))
    radius_error = abs(radius_px - expected_radius)

    return {
        "passed": center_error <= tolerance and radius_error <= tolerance,
        "center_px": center_px,
        "center_error_px": center_error,
        "radius_px": radius_px,
        "radius_error_px": radius_error,
        "tolerance_px": tolerance,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("fixture_json", type=Path, help="ground-truth fixture geometry")
    parser.add_argument("--depth", type=Path, help="rendered depth .npy for the plane check")
    parser.add_argument("--mask", type=Path, help="rendered mask .png for the sphere check")
    parser.add_argument("--out", type=Path, default=None, help="path to write the JSON report")
    args = parser.parse_args()

    fixture = json.loads(args.fixture_json.read_text())
    report = {}

    if args.depth and "plane" in fixture:
        report["plane"] = check_plane_depth(args.depth, fixture["plane"])

    if "checkerboard" in fixture:
        report["checkerboard"] = check_checkerboard(fixture["checkerboard"], fixture["camera"])

    if args.mask and "sphere" in fixture:
        report["sphere"] = check_sphere_silhouette(args.mask, fixture["sphere"])

    all_passed = all(check.get("passed", False) for check in report.values())
    report["all_passed"] = all_passed

    print(json.dumps(report, indent=2))

    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(report, indent=2))

    return 0 if all_passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
