"""Select shadow-side inspector survey poses from a recorded observatory encounter: body origins in the release target frame on the side of the target away from a lighting preset's Sun, spaced evenly in time, each with the point the camera looks at."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from dtlib import encounter_trajectory as et  # noqa: E402

POSE_COUNT = int(os.environ.get("OBS_POSES_COUNT", "6"))
COLD_ANGLE_DEG = float(os.environ.get("OBS_POSES_COLD_ANGLE_DEG", "120.0"))
PHASE = os.environ.get("OBS_POSES_PHASE", "survey")
WORKERS = int(os.environ.get("OBS_POSES_WORKERS", os.environ.get("SLURM_CPUS_PER_TASK", "8")))


def preset_sun(mission_scene: Path, target: str, preset: str) -> tuple[np.ndarray, np.ndarray]:
    """Unit vector toward the preset's Sun and the target's bound centre, in the release frame the mission scene composes for one target."""
    from pxr import Usd, UsdGeom, UsdLux

    stage = Usd.Stage.Open(str(mission_scene))
    stage.GetPrimAtPath("/World").GetVariantSet("target").SetVariantSelection(target)
    stage.GetPrimAtPath("/World/Environment").GetVariantSet("lighting").SetVariantSelection(preset)
    suns = [p for p in stage.Traverse() if p.IsA(UsdLux.DistantLight) and UsdGeom.Imageable(p).ComputeVisibility() != UsdGeom.Tokens.invisible]
    if len(suns) != 1:
        raise SystemExit(f"{target}/{preset} composes {len(suns)} visible distant lights; the shadow side needs exactly one Sun")
    matrix = np.asarray(UsdGeom.Xformable(suns[0]).ComputeLocalToWorldTransform(0), dtype=np.float64)
    toward = matrix[2, :3] / np.linalg.norm(matrix[2, :3])
    stage.GetPrimAtPath("/World/Inspector").SetActive(False)
    bound = UsdGeom.BBoxCache(0, ["default", "render"]).ComputeWorldBound(stage.GetPrimAtPath("/World")).ComputeAlignedRange()
    centre = np.asarray(bound.GetMidpoint(), dtype=np.float64)
    return toward, centre


def select(times: np.ndarray, positions: np.ndarray, phases: np.ndarray, toward_sun: np.ndarray, centre: np.ndarray, count: int, cold_angle_deg: float, phase: str) -> tuple[np.ndarray, np.ndarray]:
    """Indices of steps of one phase whose direction from the target centre lies at least the cold angle from the Sun, spaced evenly through the eligible steps in time order."""
    offset = positions - centre
    angle = np.degrees(np.arccos(np.clip((offset / np.linalg.norm(offset, axis=1, keepdims=True)) @ toward_sun, -1.0, 1.0)))
    eligible = np.flatnonzero((phases == phase) & (angle >= cold_angle_deg))
    if len(eligible) < count:
        raise SystemExit(f"only {len(eligible)} {phase} steps lie at least {cold_angle_deg} degrees from the Sun; {count} poses asked")
    chosen = eligible[np.linspace(0, len(eligible) - 1, count).round().astype(np.int64)]
    if len(np.unique(chosen)) != count:
        raise SystemExit(f"the {count} poses are not distinct steps")
    return chosen, angle


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--encounter", type=Path, required=True)
    parser.add_argument("--branch", default=None)
    parser.add_argument("--mission-scene", type=Path, required=True)
    parser.add_argument("--target", required=True, choices=("jwst", "roman"))
    parser.add_argument("--preset", required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    args = parser.parse_args()
    started = time.perf_counter()
    print(f"[POSES before] encounter={args.encounter} target={args.target} preset={args.preset} count={POSE_COUNT} cold_angle_deg={COLD_ANGLE_DEG} phase={PHASE} workers={WORKERS}", flush=True)
    toward_sun, centre = preset_sun(args.mission_scene, args.target, args.preset)
    print(f"[POSES sun] toward_sun={toward_sun.round(5).tolist()} target_centre={centre.round(4).tolist()}", flush=True)
    files = et.interval_files(args.encounter)
    listing = hashlib.sha256("\n".join(f"{p.name}:{p.stat().st_size}" for p in files).encode()).hexdigest()
    print(f"[POSES read] intervals={len(files):,} listing_sha256={listing[:16]}; parsing", flush=True)
    intervals = et.read_intervals(args.encounter, WORKERS)
    table = et.assemble(intervals, args.branch)
    steps = table["steps"]
    alignment = table["intervals"][0]["alignment"]
    origins = et.body_origin_in_release_frame(steps, alignment)
    print(f"[POSES table] steps={len(steps['et']):,} branch={table['branch'][:16]} duplicates_dropped={table['duplicates_dropped']} phases={dict(zip(*np.unique(steps['phase'], return_counts=True)))} elapsed_s={time.perf_counter() - started:,.1f}", flush=True)
    times = steps["et"] - steps["et"][0]
    chosen, angle = select(times, origins, steps["phase"], toward_sun, centre, POSE_COUNT, COLD_ANGLE_DEG, PHASE)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    for k, index in enumerate(chosen):
        position = origins[index]
        rows.append({"target": args.target, "preset": args.preset, "pose": f"{args.target}_{args.preset}_p{k:02d}", "step_index": int(index), "time_s": float(times[index]), "phase": str(steps["phase"][index]),
                     "x_m": float(position[0]), "y_m": float(position[1]), "z_m": float(position[2]), "range_m": float(np.linalg.norm(position - centre)), "sun_angle_deg": float(angle[index]),
                     "look_x_m": float(centre[0]), "look_y_m": float(centre[1]), "look_z_m": float(centre[2])})
    out_csv = args.out_dir / f"poses_{args.target}_{args.preset}.csv"
    tmp = out_csv.with_suffix(".tmp")
    with tmp.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    tmp.replace(out_csv)
    manifest = {
        "schema": "dt-inspector-survey-poses-v1", "written_at_utc": datetime.now(timezone.utc).isoformat(), "encounter": str(args.encounter), "interval_files": len(files), "listing_sha256": listing,
        "branch": table["branch"], "steps": int(len(steps["et"])), "alignment": np.asarray(alignment).tolist(), "mission_scene": str(args.mission_scene), "target": args.target, "preset": args.preset,
        "toward_sun": toward_sun.tolist(), "target_centre": centre.tolist(), "rule": {"count": POSE_COUNT, "cold_angle_deg": COLD_ANGLE_DEG, "phase": PHASE, "spacing": "evenly through the eligible steps in time order"},
        "eligible_steps": int(((steps["phase"] == PHASE) & (angle >= COLD_ANGLE_DEG)).sum()), "poses_csv": str(out_csv), "poses_sha256": hashlib.sha256(out_csv.read_bytes()).hexdigest(),
        "qualification": table["intervals"][0]["qualification"], "policy_access": table["intervals"][0]["policy_access"],
    }
    (args.out_dir / f"poses_{args.target}_{args.preset}.manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    for row in rows:
        print(f"[POSES pose] {row['pose']} t={row['time_s']:,.1f}s range={row['range_m']:.2f}m sun_angle={row['sun_angle_deg']:.1f}deg xyz=({row['x_m']:.2f}, {row['y_m']:.2f}, {row['z_m']:.2f})", flush=True)
    print(f"[POSES after] wrote {out_csv} eligible={manifest['eligible_steps']:,} elapsed_s={time.perf_counter() - started:,.1f}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
