"""Science-camera poses around Christian's target for a labelled Raster training set, kept away from his test views.

His views (the 192 mission candidates of live-nav-mission200 atlas.npz and the 12 fresh-view confirmation pairs) sit
on an 18.9 m shell around the shell centre and look at a target sample with no roll (camera up toward world +z).
Training and validation poses follow the same pattern with more spread:
  - camera on a shell of radius R ~ U(R_MIN, R_MAX) about the atlas shell centre, at an azimuth ~ U(0, 360) deg and
    an elevation with sin(el) ~ U(sin(-EL_MAX), sin(EL_MAX)) (uniform over the sphere band);
  - aim at an external target sample of a component drawn uniformly (atlas sample_groups), plus a 0.3 m jitter;
  - camera up toward world +z, then a roll ~ U(-ROLL, ROLL) on ROLL_P of the poses;
  - refused when closer than CLEARANCE_M to any target sample, or within TEST_S of any held-out view, where
    s = max(d / 2 m, theta / 10 deg) is the dataset builder's seen scale (d between camera positions, theta between
    optical axes; a view with s < 1 counts as seen in G2_benchmark.dataset.build).
Writes OUT/poses_<split>.jsonl (one capture row per pose: body state, camera position and rotation, intrinsics, the
pose's draw and its nearest held-out view) and OUT/poses.json (settings, counts, refusals).

Usage (any Python with numpy):
  python make_poses.py ATLAS_NPZ FRESH12_ROOT OUT [--train 1900] [--val 400] [--seed 50]
"""
import argparse
import json
from pathlib import Path

import numpy as np

from cnav_raster import frozen_constants, look_rotation, pose_row

R_MIN, R_MAX = 16.5, 22.0          # m from the atlas shell centre (his views: 18.6-18.9 m)
EL_MAX = 85.0                      # deg (his candidate elevations reach +-85)
ROLL, ROLL_P = 30.0, 0.25          # deg, share of rolled poses
AIM_JITTER_M = 0.3
CLEARANCE_M = 3.5                  # his keep-out clearance 2.0 m + inspector radius 1.5 m (atlas config)
TEST_S = 1.5                       # refuse s < 1.5 to every held-out view (seen is s < 1)
SEEN_POS_M, SEEN_ANG_DEG = 2.0, 10.0


def held_out(atlas: dict, fresh_root: Path) -> list[dict]:
    """The 192 candidate views (the view position looking at its aim; his camera sits about 0.42 m from it on the
    mount, well inside the TEST_S margin over the seen scale) and the 12 fresh-view cameras."""
    views = []
    for k, (p, a) in enumerate(zip(atlas["positions"], atlas["aims"])):
        axis = (a - p) / np.linalg.norm(a - p)
        views.append({"name": f"atlas{k:03d}", "position": np.asarray(p, float), "axis": axis})
    for f in sorted(fresh_root.glob("pairs/capture_*_repeat0/pair.json")):
        pair = json.loads(f.read_text(encoding="utf-8"))
        R = np.asarray(pair["camera_to_world_rotation"], float)
        views.append({"name": f.parent.name, "position": np.asarray(pair["camera_position_m"], float), "axis": -R[:, 2]})
    if sum(v["name"].startswith("capture_") for v in views) != 12:
        raise SystemExit(f"expected 12 fresh views under {fresh_root}")
    return views


def nearest(eye, axis, views) -> tuple[float, str, float, float]:
    best = (np.inf, "", 0.0, 0.0)
    for v in views:
        d = float(np.linalg.norm(eye - v["position"]))
        theta = float(np.degrees(np.arccos(np.clip(axis @ v["axis"], -1.0, 1.0))))
        s = max(d / SEEN_POS_M, theta / SEEN_ANG_DEG)
        if s < best[0]:
            best = (s, v["name"], d, theta)
    return best


def draw_poses(n: int, rng: np.random.Generator, atlas: dict, views: list[dict], constants: dict, split: str):
    centre = np.asarray(atlas["center"], float)
    points, groups, external = atlas["points"], atlas["sample_groups"], atlas["external"]
    by_group = [np.flatnonzero((groups == g) & external) for g in np.unique(groups)]
    rows, refused = [], {"clearance": 0, "held_out": 0}
    while len(rows) < n:
        az = rng.uniform(0.0, 2 * np.pi)
        el = np.arcsin(rng.uniform(np.sin(np.radians(-EL_MAX)), np.sin(np.radians(EL_MAX))))
        radius = rng.uniform(R_MIN, R_MAX)
        eye = centre + radius * np.array([np.cos(el) * np.cos(az), np.cos(el) * np.sin(az), np.sin(el)])
        group = int(rng.integers(len(by_group)))
        sample = int(by_group[group][rng.integers(by_group[group].size)])
        aim = points[sample] + rng.normal(0.0, AIM_JITTER_M, 3)
        roll = float(rng.uniform(-ROLL, ROLL)) if rng.random() < ROLL_P else 0.0
        if np.min(np.linalg.norm(points - eye, axis=1)) < CLEARANCE_M:
            refused["clearance"] += 1
            continue
        Rwc = look_rotation(eye, aim, roll_deg=roll)
        s, name, d, theta = nearest(eye, -Rwc[:, 2], views)
        if s < TEST_S:
            refused["held_out"] += 1
            continue
        row = pose_row(eye, Rwc, constants)
        row.update(view_id=f"{split}{len(rows):05d}", split=split,
                   draw={"azimuth_deg": float(np.degrees(az)), "elevation_deg": float(np.degrees(el)),
                         "radius_m": float(radius), "aim_group": group, "aim_sample": sample,
                         "aim_m": aim.tolist(), "roll_deg": roll},
                   nearest_held_out={"view": name, "s": s, "d_m": d, "theta_deg": theta})
        rows.append(row)
    return rows, refused


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("atlas", type=Path)
    parser.add_argument("fresh", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--train", type=int, default=1900)
    parser.add_argument("--val", type=int, default=400)
    parser.add_argument("--seed", type=int, default=50)
    args = parser.parse_args()
    atlas = dict(np.load(args.atlas))
    views = held_out(atlas, args.fresh)
    constants = frozen_constants()
    args.out.mkdir(parents=True, exist_ok=True)
    summary = {"schema": "g3-cnav-raster-poses-v1", "atlas": str(args.atlas), "fresh": str(args.fresh),
               "seed": args.seed, "settings": {"radius_m": [R_MIN, R_MAX], "elevation_max_deg": EL_MAX,
               "roll_deg": ROLL, "roll_p": ROLL_P, "aim_jitter_m": AIM_JITTER_M, "clearance_m": CLEARANCE_M,
               "held_out_min_s": TEST_S, "seen_scale": [SEEN_POS_M, SEEN_ANG_DEG]},
               "held_out_views": len(views), "splits": {}}
    for split, n, stream in (("train", args.train, 1), ("val", args.val, 2)):
        rng = np.random.default_rng([args.seed, stream])
        rows, refused = draw_poses(n, rng, atlas, views, constants, split)
        with open(args.out / f"poses_{split}.jsonl", "w", encoding="utf-8") as f:
            for row in rows:
                f.write(json.dumps(row) + "\n")
        summary["splits"][split] = {"poses": len(rows), "refused": refused,
                                    "min_s_to_held_out": min(r["nearest_held_out"]["s"] for r in rows)}
        print(split, summary["splits"][split], flush=True)
    # His 192 mission views as his loop takes them: the inspector's body at the view position, the camera rotation
    # looking from there at the view's aim with no roll, and the camera on its mount (about 0.42 m from the body), as
    # his recorded fresh views are (checked below). Never trained on; rendered for the viewpoint policy's features.
    rows = [atlas_row(k, p, a, constants) for k, (p, a) in enumerate(zip(atlas["positions"], atlas["aims"]))]
    summary["splits"]["atlas192"] = {"poses": len(rows), "fresh_view_match": check_fresh_match(rows, args.fresh)}
    with open(args.out / "poses_atlas192.jsonl", "w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row) + "\n")
    print("atlas192", summary["splits"]["atlas192"], flush=True)
    (args.out / "poses.json").write_text(json.dumps(summary, indent=1) + "\n", encoding="utf-8")


def atlas_row(k: int, position, aim, constants: dict) -> dict:
    """His view k: body at the view position, camera rotation from there toward the aim, camera on the mount."""
    position = np.asarray(position, dtype=np.float64)
    Rwc = look_rotation(position, aim)
    eye = position + (Rwc @ constants["r_body_camera"].T) @ constants["mount"]
    row = pose_row(eye, Rwc, constants)
    row.update(view_id=f"atlas{k:03d}", split="atlas192", atlas_view=k, aim_m=np.asarray(aim).tolist())
    return row


def check_fresh_match(rows: list[dict], fresh_root: Path, tol_m: float = 1e-4, tol_rot: float = 1e-6) -> dict:
    """His 12 fresh views were taken at atlas views (metadata/FRESH12-POSES.json, source_atlas_view): our row for each
    of those views must put the body and the camera where his recorded pair did, with the same rotation."""
    pairs = json.loads((fresh_root / "metadata" / "FRESH12-POSES.json").read_text(encoding="utf-8"))["pairs"]
    worst = {"body_m": 0.0, "camera_m": 0.0, "rotation": 0.0}
    for pair in pairs:
        row = rows[int(pair["source_atlas_view"])]
        worst["body_m"] = max(worst["body_m"], float(np.max(np.abs(
            np.subtract(row["body_state"]["actual_position_m"], pair["body_state"]["actual_position_m"])))))
        worst["camera_m"] = max(worst["camera_m"], float(np.max(np.abs(
            np.subtract(row["camera_position_m"], pair["camera_position_m"])))))
        worst["rotation"] = max(worst["rotation"], float(np.max(np.abs(
            np.subtract(row["camera_to_world_rotation"], pair["camera_to_world_rotation"])))))
    if worst["body_m"] > tol_m or worst["camera_m"] > tol_m or worst["rotation"] > tol_rot:
        raise SystemExit(f"atlas rows differ from his recorded fresh views: {worst}")
    return {"views": len(pairs), **worst}


if __name__ == "__main__":
    main()
