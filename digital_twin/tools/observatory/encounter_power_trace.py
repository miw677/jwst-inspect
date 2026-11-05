"""Write a recorded encounter's power trace in the release target frame: per kept step the inspector body origin and attitude, the Sun direction, and the power, battery and array terms the solver recorded, for the v3 power validation.

The solver's illumination accounts for celestial bodies only; this trace carries what the GPU notebook needs to add
the target's own shadow on the inspector's arrays. Steps are kept on a fixed stride of solver step ids so the trace
is reproducible from the interval records alone. Parsing runs in parallel worker processes; nothing here touches an
image, mesh or tensor, so the extraction is a CPU job.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from dtlib import encounter_trajectory as et  # noqa: E402

STRIDE = int(os.environ.get("OBS_POWER_TRACE_STRIDE", "100"))
WORKERS = int(os.environ.get("OBS_POWER_TRACE_WORKERS", os.environ.get("SLURM_CPUS_PER_TASK", "8")))


def read(path: str) -> dict | None:
    """The kept steps of one interval record with their environment's target and Sun."""
    record = json.loads(Path(path).read_bytes())
    if record.get("schema") != et.INTERVAL_SCHEMA:
        return None
    env, state = record["environment"], record["state"]
    sun = next(b for b in env["gravitating_bodies"] if b["name"] == "Sun")
    geometry = env["provenance"]["target_geometry"]
    rows = []
    for s in record.get("physics_steps") or []:
        if int(s["step_id"]) % STRIDE:
            continue
        act, res = s["actuators"], s["resources"]
        arrays = act.get("solar_arrays") or {}
        rows.append({"et": float(s["et"]), "step_id": int(s["step_id"]), "phase": s["phase"], "relative_com_m": s["relative_com_state"][:3], "inspector_to_inertial": s["body_to_inertial"],
                     "solar_power_w": float(act["solar_power_w"]), "load_power_w": float(act["load_power_w"]), "lamp_load_w": float(act.get("lamp_load_w", 0.0)), "illuminated_solar_fraction": float(act["illuminated_solar_fraction"]),
                     "wing_angle_rad": float(arrays.get("wing_angle_rad", np.nan)), "wing_cosine": float(arrays.get("wing_cosine", np.nan)), "rear_cosine": float(arrays.get("rear_cosine", np.nan)), "wing_area_m2": float(arrays.get("wing_area_m2", np.nan)), "rear_area_m2": float(arrays.get("rear_area_m2", np.nan)),
                     "battery_energy_j": float(res["battery_energy_j"]), "battery_fraction": float(res["battery_fraction"])})
    return {"branch": state["branch"], "target_to_inertial": env["target"]["body_to_inertial"], "target_position_m": env["target"]["state"][:3], "sun_position_m": sun["state"][:3], "alignment": geometry["alignment_matrix"], "com_body_m": state["center_of_mass_body_m"], "rows": rows}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--encounter", type=Path, required=True)
    parser.add_argument("--branch", default=None)
    parser.add_argument("--target", required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    args = parser.parse_args()
    started = time.perf_counter()
    files = et.interval_files(args.encounter)
    listing = hashlib.sha256("\n".join(f"{p.name}:{p.stat().st_size}" for p in files).encode()).hexdigest()
    print(f"[TRACE before] encounter={args.encounter} intervals={len(files):,} stride={STRIDE} workers={WORKERS} listing_sha256={listing[:16]}", flush=True)
    with ProcessPoolExecutor(max_workers=WORKERS) as pool:
        parsed = [r for r in pool.map(read, [str(f) for f in files], chunksize=max(1, len(files) // (8 * WORKERS))) if r is not None]
    branches = sorted({r["branch"] for r in parsed})
    branch = args.branch or (branches[0] if len(branches) == 1 else None)
    if branch is None:
        raise SystemExit(f"the records carry {len(branches)} branches {branches}; name one")
    parsed = [r for r in parsed if r["branch"] == branch]
    alignment = np.asarray(parsed[0]["alignment"], dtype=float)
    turn = et.rotation(alignment[:3, :3], "the release-to-body alignment")
    rows = []
    for r in parsed:
        T = np.asarray(r["target_to_inertial"], dtype=float)
        to_sun = np.asarray(r["sun_position_m"], dtype=float) - np.asarray(r["target_position_m"], dtype=float)
        sun_release = turn @ T.T @ (to_sun / np.linalg.norm(to_sun))
        for row in r["rows"]:
            rows.append({**row, "target_to_inertial": T, "sun_release": sun_release, "com_body_m": r["com_body_m"]})
    rows.sort(key=lambda x: (x["et"], x["step_id"]))
    steps = {"relative_com_m": np.asarray([x["relative_com_m"] for x in rows]), "inspector_to_inertial": np.asarray([x["inspector_to_inertial"] for x in rows]), "target_to_inertial": np.stack([x["target_to_inertial"] for x in rows]), "inspector_com_body_m": np.asarray([x["com_body_m"] for x in rows])}
    origin = et.body_origin_in_release_frame(steps, alignment)
    rotation = np.einsum("ij,njk,nkl->nil", turn, np.transpose(steps["target_to_inertial"], (0, 2, 1)), steps["inspector_to_inertial"])
    frame = pd.DataFrame({k: [x[k] for x in rows] for k in ("et", "step_id", "phase", "solar_power_w", "load_power_w", "lamp_load_w", "illuminated_solar_fraction", "wing_angle_rad", "wing_cosine", "rear_cosine", "wing_area_m2", "rear_area_m2", "battery_energy_j", "battery_fraction")})
    frame["time_s"] = frame["et"] - frame["et"].iloc[0]
    for i, axis in enumerate("xyz"):
        frame[f"origin_{axis}_m"] = origin[:, i]
        frame[f"sun_{axis}"] = [x["sun_release"][i] for x in rows]
    for i in range(3):
        for j in range(3):
            frame[f"r{i}{j}"] = rotation[:, i, j]
    args.out_dir.mkdir(parents=True, exist_ok=True)
    out = args.out_dir / f"power_trace_{args.target}.parquet"
    tmp = out.with_suffix(".tmp")
    frame.to_parquet(tmp, index=False)
    tmp.replace(out)
    manifest = {"schema": "dt-encounter-power-trace-v1", "written_at_utc": datetime.now(timezone.utc).isoformat(), "encounter": str(args.encounter), "intervals": len(files), "listing_sha256": listing, "branch": branch, "stride_steps": STRIDE, "rows": len(frame),
                "alignment": alignment.tolist(), "trace": str(out), "trace_sha256": hashlib.sha256(out.read_bytes()).hexdigest(), "frame": "release target frame; rotation rIJ maps inspector body axes into it (columns)", "note": "solar_power_w is the solver's, with celestial shadowing only"}
    (args.out_dir / f"power_trace_{args.target}.manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(f"[TRACE after] rows={len(frame):,} duration_s={frame['time_s'].iloc[-1]:,.0f} phases={frame['phase'].value_counts().to_dict()} battery_min={frame['battery_fraction'].min():.4f} lamp_on_share={(frame['lamp_load_w'] > 0).mean():.4f} out={out} elapsed_s={time.perf_counter() - started:,.1f}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
