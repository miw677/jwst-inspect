"""Plume-safe braking feasibility of a vehicle's engineering record over attitudes and protected angles: for each protected angle, the largest outward force with zero side force and torque, at the diagonal maneuver attitude, at a declared braking axis and at the best of a Fibonacci set of attitudes."""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from pathlib import Path

import numpy as np
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
from observatory.braking_design import attitude_capacity, fibonacci_directions  # noqa: E402


def feasibility(engineering: dict, target_radius_m: float, attitudes: int, angles_deg: list[float]) -> list[dict]:
    """One row per protected angle: the diagonal, declared-axis and best-attitude capacities in nominal thrusts."""
    propulsion = engineering["propulsion"]
    rows = propulsion["thrusters"]
    com = np.asarray(engineering["initial_wet"]["center_of_mass_body_m"], dtype=float)
    exhaust = np.asarray([r["exhaust_direction_body"] for r in rows], dtype=float)
    exhaust /= np.linalg.norm(exhaust, axis=1, keepdims=True)
    thrust = -exhaust
    torque = np.cross(np.asarray([r["position_body_m"] for r in rows], dtype=float) - com, thrust)
    half = float(propulsion["plume_half_angle_deg"]["value"])
    sphere = fibonacci_directions(attitudes)
    diagonal = np.ones(3) / math.sqrt(3.0)
    declared = propulsion.get("braking_axis_body")
    out = []
    for angle in tqdm(angles_deg, desc="protected angles"):
        protected = math.radians(angle)
        caps = np.array([attitude_capacity(thrust, torque, exhaust, u, protected) for u in sphere])
        best = int(caps.argmax())
        apparent = angle - half
        row = {
            "protected_angle_deg": angle,
            "distance_from_centre_m": float(target_radius_m / math.sin(math.radians(apparent))) if 0 < apparent < 90 else None,
            "diagonal_capacity_nominal": attitude_capacity(thrust, torque, exhaust, diagonal, protected),
            "declared_axis_capacity_nominal": attitude_capacity(thrust, torque, exhaust, np.asarray(declared, float), protected) if declared else None,
            "best_capacity_nominal": float(caps[best]),
            "best_axis_body": sphere[best].tolist(),
            "attitudes_with_capacity_fraction": float((caps > 1e-9).mean()),
        }
        out.append(row)
        print(f"[FEASIBILITY angle] protected_deg={angle} distance_m={row['distance_from_centre_m']} diagonal={row['diagonal_capacity_nominal']:.3f} declared={row['declared_axis_capacity_nominal']} best={row['best_capacity_nominal']:.3f} share={row['attitudes_with_capacity_fraction']:.3f}", flush=True)
    return out


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--engineering", type=Path, required=True)
    parser.add_argument("--target-radius-m", type=float, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--attitudes", type=int, default=int(os.environ.get("BRAKING_FEASIBILITY_ATTITUDES", "4000")))
    parser.add_argument("--angles-deg", default=os.environ.get("BRAKING_FEASIBILITY_ANGLES_DEG", "45,50,55,60,62,63,64,66,68,70,72,74,76,78,80,85"))
    args = parser.parse_args()
    started = time.perf_counter()
    engineering = json.loads(args.engineering.read_text())
    angles = [float(v) for v in args.angles_deg.split(",")]
    print(f"[FEASIBILITY start] engineering={args.engineering} thrusters={len(engineering['propulsion']['thrusters'])} attitudes={args.attitudes} angles_deg={angles} target_radius_m={args.target_radius_m}", flush=True)
    rows = feasibility(engineering, args.target_radius_m, args.attitudes, angles)
    record = {"schema": "braking-feasibility-v1", "engineering": str(args.engineering), "thrusters": len(engineering["propulsion"]["thrusters"]), "plume_half_angle_deg": float(engineering["propulsion"]["plume_half_angle_deg"]["value"]), "target_radius_m": args.target_radius_m, "attitudes": args.attitudes, "nominal_thrust_n": float(engineering["propulsion"]["nominal_thrust_n"]), "rows": rows, "elapsed_s": time.perf_counter() - started}
    tmp = args.out.with_suffix(".tmp")
    tmp.write_text(json.dumps(record, indent=2) + "\n")
    tmp.replace(args.out)
    print(f"[FEASIBILITY done] out={args.out} elapsed_s={record['elapsed_s']:.1f}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
