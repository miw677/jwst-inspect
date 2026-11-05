"""Write the inspector's body-origin trajectory in the release target frame from a recorded observatory encounter, for the G1-03 swept clearance check, and refuse it unless every frame in the chain reproduces what the solver recorded."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import subprocess
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from dtlib import encounter_trajectory as et  # noqa: E402


def knob(name: str, default: float) -> float:
    return float(os.environ.get(name, default))


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 22), b""):
            digest.update(chunk)
    return digest.hexdigest()


BACKENDS = ("numpy", "cupy", "auto")


def device(requested: str = "numpy"):
    """Return the array module and its label for the requested backend: numpy, cupy (refused without a device), or auto."""
    if requested not in BACKENDS:
        raise SystemExit(f"backend {requested!r} is not one of {', '.join(BACKENDS)}")
    if requested == "numpy":
        return np, "numpy (requested)"
    try:
        import cupy as cp

        if cp.cuda.runtime.getDeviceCount() > 0:
            return cp, f"cupy {cp.__version__} on {cp.cuda.runtime.getDeviceProperties(0)['name'].decode()}"
        reason = "no device visible"
    except Exception as exc:  # noqa: BLE001 - named in the refusal or the auto label
        reason = f"no device in this session: {type(exc).__name__}"
    if requested == "cupy":
        raise SystemExit(f"backend cupy was requested and cannot run: {reason}")
    return np, f"numpy ({reason})"


def backend_family(label: str) -> str:
    """Return numpy or cupy from a manifest's recorded backend label."""
    family = str(label).split(" ", 1)[0]
    if family not in ("numpy", "cupy"):
        raise ValueError(f"recorded backend {label!r} names neither numpy nor cupy")
    return family


def host(value):
    return value.get() if hasattr(value, "get") else np.asarray(value)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--encounter", type=Path, required=True, help="the directory of one encounter's interval records")
    parser.add_argument("--branch", default=None, help="the solver branch to read when the records carry more than one")
    parser.add_argument("--release-scene", type=Path, required=True, help="the release scene whose default prim is the target frame")
    parser.add_argument("--inspector-scene", type=Path, required=True)
    parser.add_argument("--inspector-body-prim", default="/World")
    parser.add_argument("--out-csv", type=Path, required=True)
    parser.add_argument("--out-manifest", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=int(os.environ.get("SLURM_CPUS_PER_TASK", os.cpu_count() or 1)))
    # the CSV's last printed digit depends on the reduction order of the backend, so a re-derivation names the
    # backend its published manifest records; numpy is the documented default because revision 4 was written on it
    parser.add_argument("--backend", choices=BACKENDS, default=os.environ.get("DT_TRAJECTORY_BACKEND", "numpy"),
                        help="array backend for the transforms: numpy (default, DT_TRAJECTORY_BACKEND), cupy, or auto")
    args = parser.parse_args(argv)
    frame_tol = knob("DT_TRAJECTORY_FRAME_TOL_M", 1e-6)
    clearance_tol = knob("DT_TRAJECTORY_CLEARANCE_TOL_M", 1e-6)
    started = time.perf_counter()
    xp, backend = device(args.backend)
    print(f"[TRAJECTORY start] encounter={args.encounter} release={args.release_scene} inspector={args.inspector_scene}{args.inspector_body_prim} workers={args.workers} frame_tol_m={frame_tol} clearance_tol_m={clearance_tol} backend={backend}", flush=True)

    intervals = et.read_intervals(args.encounter, args.workers)
    print(f"[TRAJECTORY read] intervals={len(intervals)} bytes={sum(r['bytes'] for r in intervals)} elapsed_s={time.perf_counter() - started:.1f}", flush=True)
    assembled = et.assemble(intervals, args.branch)
    steps, chosen = assembled["steps"], assembled["intervals"]
    first = chosen[0]
    print(f"[TRAJECTORY assemble] branch={assembled['branch'][:12]} branches={len(assembled['branches'])} intervals={len(chosen)} steps={len(steps['et'])} duplicates_dropped={assembled['duplicates_dropped']} phases={dict(Counter(steps['phase'].tolist()))}", flush=True)

    # the target frame: the release scene carried through the alignment must reproduce the bounds the solver flew against
    release = et.release_bounds_through_alignment(args.release_scene, first["alignment"])
    frame_residual = float(np.abs(release["bounds_body_m"] - first["target_bounds_body_m"]).max())
    geometry_residual = float(np.abs(first["geometry_bounds_m"] - first["target_bounds_body_m"]).max())
    print(f"[TRAJECTORY frame] release_meshes={release['meshes']} target_prim={release['target_prim']} residual_m={frame_residual:.3e} recorded_geometry_vs_solver_m={geometry_residual:.3e}", flush=True)
    if frame_residual > frame_tol:
        raise SystemExit(f"the release scene through the alignment misses the solver's target bounds by {frame_residual:.3e} m (tolerance {frame_tol:.1e})")

    # the inspector frame: the published geometry must sit inside the box the solver's conservative envelope was built from
    inspector = et.inspector_geometry(args.inspector_scene, args.inspector_body_prim)
    solver_box = first["inspector_bounds_body_m"]
    inside = et.contained(inspector["bounds_body_m"], solver_box, frame_tol)
    print(f"[TRAJECTORY inspector] meshes={inspector['meshes']} shapes={inspector['shapes']} bounds={inspector['bounds_body_m'].round(4).tolist()} solver_box={solver_box.round(4).tolist()} inside={inside} radius_about_origin_m={inspector['radius_about_origin_m']:.4f} solver_radius_about_com_m={first['inspector_radius_about_com_m']:.4f}", flush=True)
    if not inside:
        raise SystemExit("the published inspector geometry reaches outside the body box the encounter solver used")

    # the solver's own states: its recorded clearance bound must recompute from the steps this trajectory is built from
    recomputed = host(et.solver_clearance(steps, first["target_bounds_body_m"], xp=xp))
    clearance_residual = float(np.abs(recomputed - steps["recorded_clearance_m"]).max())
    print(f"[TRAJECTORY solver] steps={len(recomputed)} clearance_residual_m={clearance_residual:.3e} recorded_min_m={steps['recorded_clearance_m'].min():.4f}", flush=True)
    if clearance_residual > clearance_tol:
        raise SystemExit(f"the recorded clearance bound does not recompute from the recorded states: residual {clearance_residual:.3e} m (tolerance {clearance_tol:.1e})")

    points = host(et.body_origin_in_release_frame(steps, first["alignment"], xp=xp))
    time_s = steps["et"] - steps["et"][0]
    if not np.all(np.diff(time_s) > 0) or not np.isfinite(points).all():
        raise SystemExit("the trajectory is not finite with strictly increasing time")
    args.out_csv.parent.mkdir(parents=True, exist_ok=True)
    tmp = args.out_csv.with_suffix(".csv.tmp")
    with tmp.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle, lineterminator="\n")
        writer.writerow(["time_s", "x_m", "y_m", "z_m"])
        writer.writerows(zip(*(np.char.mod("%.9f", column) for column in (time_s, points[:, 0], points[:, 1], points[:, 2])), strict=True))
    tmp.replace(args.out_csv)
    radius = np.linalg.norm(points, axis=1)
    try:
        commit = subprocess.run(["git", "-C", str(ROOT), "rev-parse", "HEAD"], capture_output=True, text=True, check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError) as exc:
        commit = f"unreadable ({type(exc).__name__})"
    manifest = {
        "schema": "dt-encounter-trajectory-v1", "task_card": "G1-03",
        "frame": f"release target frame {release['target_prim']} of {args.release_scene}, metres; body origin of {args.inspector_body_prim} in {args.inspector_scene}",
        "trajectory": {"path": str(args.out_csv), "sha256": sha256(args.out_csv), "rows": int(len(time_s)), "time_origin_tdb_et_s": float(steps["et"][0]), "duration_s": float(time_s[-1]),
                       "radius_from_target_origin_m": {"min": float(radius.min()), "max": float(radius.max())}, "phases": dict(Counter(steps["phase"].tolist()))},
        "source": {"encounter": str(args.encounter), "session": first["session"], "branch": assembled["branch"], "environment_branch": first["environment_branch"],
                   "intervals": len(chosen), "interval_bytes": int(sum(r["bytes"] for r in chosen)), "interval_sha256": hashlib.sha256("".join(sorted(r["sha256"] for r in chosen)).encode()).hexdigest(),
                   "duplicates_dropped": assembled["duplicates_dropped"], "qualification": first["qualification"], "policy_access": first["policy_access"]},
        "checks": {
            "target_frame": {"release_meshes": release["meshes"], "residual_m": frame_residual, "tolerance_m": frame_tol, "alignment": first["alignment"].tolist(), "solver_bounds_body_m": first["target_bounds_body_m"].tolist()},
            "inspector_frame": {"meshes": inspector["meshes"], "shapes": inspector["shapes"], "bounds_body_m": inspector["bounds_body_m"].tolist(), "solver_box_m": solver_box.tolist(), "inside": inside,
                                "radius_about_origin_m": inspector["radius_about_origin_m"], "solver_radius_about_com_m": first["inspector_radius_about_com_m"]},
            "solver_clearance": {"steps": int(len(recomputed)), "residual_m": clearance_residual, "tolerance_m": clearance_tol, "recorded_min_m": float(steps["recorded_clearance_m"].min())},
        },
        "inputs": {"release_scene_sha256": sha256(args.release_scene), "inspector_scene_sha256": sha256(args.inspector_scene)},
        "code_commit": commit, "command": " ".join([Path(sys.argv[0]).name, *(argv if argv is not None else sys.argv[1:])]), "backend": backend,
        "elapsed_s": round(time.perf_counter() - started, 1),
    }
    args.out_manifest.write_text(json.dumps(manifest, indent=1) + "\n", encoding="utf-8")
    print(f"[TRAJECTORY done] rows={len(time_s)} duration_s={time_s[-1]:.1f} radius_m={radius.min():.3f}..{radius.max():.3f} csv={args.out_csv} manifest={args.out_manifest} elapsed_s={manifest['elapsed_s']}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
