"""Retain complete dated mission-design references without splicing them into active dynamics."""

import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import spiceypy as spice
from scipy.interpolate import CubicHermiteSpline
from tqdm import tqdm

from observatory.layout import package_root

study = package_root()
from observatory.common import atomic_json, sha256, utc
from observatory.ephemeris import Reference
from observatory.frames import unit
from observatory.inputs import fetch

parser = argparse.ArgumentParser()
parser.add_argument("--attempt", required=True, type=Path)
mode = parser.add_mutually_exclusive_group()
mode.add_argument("--prediction", action="store_true", help="Prepare a separate conditional coast branch; retain the dated design reference")
mode.add_argument("--controlled", action="store_true", help="Prepare a separately labeled engineering insertion design")
mode.add_argument(
    "--stationkeeping", action="store_true", help="Continue a validated insertion through the sourced Roman mission horizon with finite stationkeeping"
)
mode.add_argument("--finite-burn-target", action="store_true", help="Target a finite-duration engineering insertion through the next rotating-plane crossing")
mode.add_argument("--finite-burn", action="store_true", help="Prepare a qualified finite-duration insertion seed from an independently validated arrival")
parser.add_argument("--arrival-validation", type=Path, help="Accepted independent arrival-event validation receipt")
mode.add_argument("--arrival-only", action="store_true", help="Stop after the independently refined arrival event; do not run insertion targeting")
parser.add_argument("--boundary-receipt", type=Path, help="Verified exact source boundary receipt for controlled arrival/insertion")
parser.add_argument("--output-directory", type=Path, help="Private candidate output directory, required for new prediction branches")
parser.add_argument("--insertion-feasibility", type=Path, help="Passed physical burn-vector feasibility receipt")
parser.add_argument("--insertion-independent", type=Path, help="Passed independent full insertion-arc receipt")
parser.add_argument(
    "--stationkeeping-prefix", type=Path, help="Retained unsuccessful branch whose complete unchanged-force pre-correction coasts may seed a fresh branch"
)
args = parser.parse_args()
if args.stationkeeping and (args.insertion_feasibility is None or args.insertion_independent is None):
    parser.error("--stationkeeping requires both insertion receipts")
if not args.stationkeeping and (args.insertion_feasibility is not None or args.insertion_independent is not None or args.stationkeeping_prefix is not None):
    parser.error("insertion receipts require --stationkeeping")
if (args.finite_burn or args.finite_burn_target) and args.arrival_validation is None:
    parser.error("--finite-burn requires --arrival-validation")
if args.arrival_validation is not None and not (args.finite_burn or args.finite_burn_target):
    parser.error("--arrival-validation requires --finite-burn")
if args.arrival_only and args.boundary_receipt is None:
    parser.error("--arrival-only requires --boundary-receipt")
if args.boundary_receipt is not None and not (args.arrival_only or args.controlled):
    parser.error("--boundary-receipt requires --arrival-only or --controlled")
root = args.attempt
configuration = study / "config/observatory/design_trajectories.json"
config = json.loads(configuration.read_text())
reference = Reference(root, json.loads((root / "outputs/config.json").read_text()))
if args.prediction or args.controlled or args.arrival_only or args.finite_burn or args.finite_burn_target or args.stationkeeping:
    if args.output_directory is None:
        parser.error("new prediction branches require --output-directory")
    from observatory.design_paths import prediction_output_lease, prepare_controlled_design, prepare_finite_burn, prepare_prediction, prepare_stationkeeping

    with prediction_output_lease(root, args.output_directory):
        if args.stationkeeping:
            prepare_stationkeeping(
                root, reference, config["controlled"], args.output_directory, args.insertion_feasibility, args.insertion_independent, args.stationkeeping_prefix
            )
        elif args.finite_burn or args.finite_burn_target:
            prepare_finite_burn(root, reference, config["controlled"], args.output_directory, args.arrival_validation, args.finite_burn_target)
        elif args.controlled or args.arrival_only:
            prepare_controlled_design(root, reference, config["controlled"], args.output_directory, args.arrival_only, args.boundary_receipt)
        else:
            prepare_prediction(root, reference, config["prediction"], args.output_directory)
    raise SystemExit(0)
if args.output_directory is not None:
    parser.error("--output-directory is only used with a prediction mode")
guide = fetch(config["guide"]["url"], root / "inputs/mission_design" / config["guide"]["file"])
records = []
for entry in config["trajectories"]:
    source = fetch(entry["url"], root / "inputs/mission_design" / entry["file"])
    path = Path(source["path"])
    raw = np.loadtxt(path)
    header = path.read_text().splitlines()[:6]
    for key, value in [("origin", entry["source_origin"]), ("axes", entry["source_axes"])]:
        if f"# input {key}: {value}" not in header:
            raise ValueError(f"mission-design source {key} differs from its configured convention")
    if raw.ndim != 2 or raw.shape[1] != 7 or len(raw) < 2 or not np.isfinite(raw).all() or np.any(np.diff(raw[:, 0]) <= 0):
        raise ValueError("mission-design source contains missing, nonfinite, duplicate or unordered states")
    identity = {
        "source_sha256": source["sha256"],
        "guide_sha256": guide["sha256"],
        "configuration_sha256": sha256(configuration),
        "implementation_sha256": sha256(__file__),
        "numpy": np.__version__,
        "spiceypy": spice.__version__,
        "kernels": {str(p): sha256(p) for p in reference.kernel_paths},
    }
    key = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()
    directory = root / "outputs/mission_design" / entry["body"] / key
    manifest_path = directory / "manifest.json"
    if manifest_path.is_file():
        manifest = json.loads(manifest_path.read_text())
        for artifact in manifest["artifacts"]:
            if sha256(artifact["path"]) != artifact["sha256"]:
                raise ValueError("mission-design artifact checksum changed")
        print(
            f"Mission-design cache hit path={manifest_path} retrieved_at={source['retrieved_at']} age_s={time.time() - manifest_path.stat().st_mtime}",
            flush=True,
        )
        records.append({"body": entry["body"], "manifest": str(manifest_path), "sha256": sha256(manifest_path)})
        continue
    directory.mkdir(parents=True, exist_ok=True)
    et = (raw[:, 0] - 2451545.0) * 86400.0
    matrix = np.asarray(spice.sxform(entry["source_frame"], "ECLIPJ2000", float(et[0])))
    local = (raw[:, 1:] * 1000.0) @ matrix.T
    origins = {}
    for name in tqdm(("Sun", "Earth", "Moon"), desc="Mission-design origin ephemerides"):
        body = reference.bodies[reference.indices[name]]
        origins[name] = np.asarray([spice.spkezr(str(body["spice_id"]), float(t), "ECLIPJ2000", "NONE", "0")[0] for t in et]) * 1000.0
    state = local + origins[entry["source_origin"]]
    earth = origins["Earth"] - origins["Sun"]
    x = unit(earth[:, :3])
    z = unit(np.cross(earth[:, :3], earth[:, 3:]))
    y = np.cross(z, x)
    data = {"et": et, "state_ssb_eclipj2000": state, "barycentric": state[:, :3]}
    for frame, origin in [("heliocentric", "Sun"), ("earth", "Earth"), ("moon", "Moon")]:
        data[frame] = state[:, :3] - origins[origin][:, :3]
    relative = data["earth"]
    data["sun_earth_rotating"] = np.stack([np.sum(relative * axis, axis=1) for axis in (x, y, z)], axis=1)
    interval = np.diff(et)
    position_steps = np.linalg.norm(np.diff(local[:, :3], axis=0), axis=1)
    speed = np.linalg.norm(local[:, 3:], axis=1)
    spline = CubicHermiteSpline(et, local[:, :3], local[:, 3:], extrapolate=False)
    midpoint = (et[:-1] + et[1:]) / 2
    mid_speed = np.linalg.norm(spline(midpoint, 1), axis=1)
    audit = {
        "raw_rows": len(raw),
        "retained_rows": len(et),
        "nonfinite_values": 0,
        "duplicate_epochs": 0,
        "first": reference.clock(float(et[0])),
        "last": reference.clock(float(et[-1])),
        "sample_interval_s": {"min": float(interval.min()), "median": float(np.median(interval)), "max": float(interval.max())},
        "geocentric_distance_m": {"min": float(np.linalg.norm(local[:, :3], axis=1).min()), "max": float(np.linalg.norm(local[:, :3], axis=1).max())},
        "geocentric_speed_m_s": {"min": float(speed.min()), "median": float(np.median(speed)), "max": float(speed.max())},
        "largest_position_step_m": float(position_steps.max()),
        "interpolated_midpoint_speed_max_m_s": float(mid_speed.max()),
        "cleaning": "No numerical rows removed, reordered, phase shifted or epoch shifted. Convert kilometres to metres, rotate J2000 to ECLIPJ2000, and add the source-epoch Earth state for SSB coordinates.",
    }
    output = directory / "trajectory.npz"
    with output.with_suffix(".tmp").open("wb") as f:
        np.savez_compressed(f, **data)
    output.with_suffix(".tmp").replace(output)
    csv_path = directory / "states.csv"
    temp = csv_path.with_suffix(".tmp")
    np.savetxt(
        temp,
        np.column_stack((raw[:, 0], et, state, data["sun_earth_rotating"])),
        delimiter=",",
        header="jd_tdb,et_tdb_s,x_ssb_m,y_ssb_m,z_ssb_m,vx_ssb_m_s,vy_ssb_m_s,vz_ssb_m_s,x_rotating_m,y_rotating_m,z_rotating_m",
        comments="",
    )
    temp.replace(csv_path)
    manifest = {
        "schema": "observatory-design-path-v1",
        "body": entry["body"],
        "source": source,
        "frame_guide": guide,
        "identity": identity,
        "audit": audit,
        "classification": entry["classification"],
        "qualification": entry["qualification"],
        "uncertainty": entry["uncertainty"],
        "source_page": entry["source_page"],
        "path": str(output),
        "sha256": sha256(output),
        "artifacts": [{"path": str(p), "sha256": sha256(p), "bytes": p.stat().st_size} for p in (output, csv_path)],
        "frame_policy": "Every point uses its own source epoch. The complete design is shown separately from selected-year reference trajectories; rotating-frame context uses the current display basis without changing the retained epochs.",
        "utc": utc(),
    }
    atomic_json(manifest_path, manifest)
    records.append({"body": entry["body"], "manifest": str(manifest_path), "sha256": sha256(manifest_path)})
    print(
        f"Mission-design reference ready body={entry['body']} retained_rows={len(et)} start_utc={audit['first']['utc']} end_utc={audit['last']['utc']} output={manifest_path}",
        flush=True,
    )
atomic_json(root / "outputs/mission_design/latest.json", {"schema": "observatory-design-path-index-v1", "trajectories": records})
