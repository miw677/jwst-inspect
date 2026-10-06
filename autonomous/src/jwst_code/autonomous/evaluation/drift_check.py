"""E.3 drift comparison: replay a recorded flight's applied thrust through the RK4 reference and measure drift.

The recorded run supplies, per control step k, the post-step target-relative position and velocity (world axes)
and the normalized world-axis force actually applied during that step. Starting from the first recorded state,
each step is integrated once with RK4 under that force held constant plus, when the run used them, the same CW
terms (mission relative_motion_model / cw_mean_motion_radps / Hill axes). The reference trajectory is then compared
with the PhysX trajectory sample by sample.
"""

from __future__ import annotations

import csv
import json
import math
from itertools import groupby
from pathlib import Path
from typing import Any

import numpy as np

from autonomous.environment.relative_dynamics import compare_trajectories, rk4_trajectory


DRIFT_SCHEMA_VERSION = "jwst-drift-check-v1"
# Platform PhysX demo class from the kickoff plan: 0.29 m final drift (0.15 m RMS) over a 55.5 m path.
DEFAULT_DRIFT_LIMIT_M = 0.29
DEFAULT_MIN_PATH_M = 50.0
POSITION = ("position_x_m", "position_y_m", "position_z_m")
VELOCITY = ("linear_velocity_x_mps", "linear_velocity_y_mps", "linear_velocity_z_mps")
FORCE = ("applied_force_x_normalized", "applied_force_y_normalized", "applied_force_z_normalized")


def _metrics_dir(path) -> Path:
    path = Path(path)
    for candidate in (path, path / "metrics"):
        if (candidate / "telemetry.csv").is_file():
            return candidate
    raise FileNotFoundError(f"No telemetry.csv under {path} or {path / 'metrics'}")


def load_episode(run, episode_id: int | None = None) -> tuple[dict[str, Any], list[dict[str, str]]]:
    """Return the run's mission settings and one episode's telemetry rows (the first episode by default)."""
    metrics = _metrics_dir(run)
    mission = json.loads((metrics / "manifest.json").read_text(encoding="utf-8"))["mission"]
    with (metrics / "telemetry.csv").open(newline="", encoding="utf-8") as stream:
        for key, rows in groupby(csv.DictReader(stream), key=lambda row: int(row["episode_id"])):
            if episode_id is None or key == episode_id:
                return mission, list(rows)
    raise ValueError(f"Episode {episode_id} not found in {metrics / 'telemetry.csv'}")


def hill_rotation(mission: dict[str, Any]) -> np.ndarray:
    """World-to-Hill rotation with rows radial, along-track, cross-track (identity for free space)."""
    radial = np.asarray(mission.get("hill_radial_axis_xyz", (1.0, 0.0, 0.0)), dtype=float)
    along = np.asarray(mission.get("hill_along_track_axis_xyz", (0.0, 1.0, 0.0)), dtype=float)
    return np.stack((radial, along, np.cross(radial, along)))


def relative_motion_terms(mission: dict[str, Any]) -> tuple[float, float]:
    """Return (n, c2) the run flew with: n = 0 for free space, c2 = 1 for CW and the recorded l2_c2 for L2."""
    model = mission.get("relative_motion_model", "none")
    if model == "none":
        return 0.0, 1.0
    if model not in ("cw", "l2"):
        raise ValueError(f"Unknown relative_motion_model {model!r} in the run manifest")
    c2 = float(mission["l2_c2"]) if model == "l2" else 1.0
    return float(mission["cw_mean_motion_radps"]), c2


def replay_reference(mission: dict[str, Any], rows: list[dict[str, str]]) -> np.ndarray:
    """Integrate the reference from the first recorded state; return world positions with shape (len(rows), 3)."""
    if len(rows) < 2:
        raise ValueError("Need at least two recorded steps")
    mass, thrust = float(mission["mass_kg"]), float(mission["max_thrust_n"])
    n, c2 = relative_motion_terms(mission)
    rotation = hill_rotation(mission)
    first = rows[0]
    state = np.concatenate((rotation @ np.array([float(first[c]) for c in POSITION]),
                            rotation @ np.array([float(first[c]) for c in VELOCITY])))
    positions = [rotation.T @ state[:3]]
    for row in rows[1:]:
        acceleration = rotation @ (np.array([float(row[c]) for c in FORCE]) * thrust / mass)
        state = rk4_trajectory(state, n=n, c2=c2, dt_s=float(row["dt_s"]), steps=1,
                               control=lambda t, s, a=acceleration: a)[-1]
        positions.append(rotation.T @ state[:3])
    return np.asarray(positions)


def drift_check(run, *, episode_id: int | None = None, drift_limit_m: float = DEFAULT_DRIFT_LIMIT_M,
                min_path_m: float = DEFAULT_MIN_PATH_M) -> dict[str, Any]:
    """Compare PhysX against the RK4 replay and say whether the E.3 target class is met."""
    mission, rows = load_episode(run, episode_id)
    measured = np.array([[float(row[c]) for c in POSITION] for row in rows])
    reference = replay_reference(mission, rows)
    result = compare_trajectories(measured, reference)
    model = mission.get("relative_motion_model", "none")
    n, c2 = relative_motion_terms(mission)
    result.update(
        schema=DRIFT_SCHEMA_VERSION, run=str(_metrics_dir(run)), episode_id=int(rows[0]["episode_id"]),
        seed=int(rows[0]["seed"]), steps=len(rows), dt_s=float(rows[0]["dt_s"]),
        relative_motion_model=model, cw_mean_motion_radps=n, relative_motion_c2=c2,
        hill_radial_axis_xyz=list(mission.get("hill_radial_axis_xyz", (1.0, 0.0, 0.0))),
        hill_along_track_axis_xyz=list(mission.get("hill_along_track_axis_xyz", (0.0, 1.0, 0.0))),
        actuation="valves" if mission.get("thruster_model") else "ideal",
        drift_per_100m=100 * result["final_drift_m"] / result["reference_path_length_m"]
        if result["reference_path_length_m"] > 0 else math.nan,
        drift_limit_m=drift_limit_m, min_path_m=min_path_m,
        target_class_met=bool(result["final_drift_m"] <= drift_limit_m
                              and result["reference_path_length_m"] >= min_path_m),
    )
    return result
