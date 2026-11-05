"""G1-22 frame reference: the frame graph, its transform functions, the generated transform cases, and the epoch and precision checks the frame reference bundle publishes.

Conventions, stated once and used everywhere: quaternions are scalar-first (w, x, y, z) unit quaternions of active
rotations; R_XY maps components in frame Y into frame X (v_X = R_XY v_Y); positions are metres and times TDB.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from dtlib import dynamics, flightstate

SECONDS_PER_DAY = dynamics.SECONDS_PER_DAY


@dataclass(frozen=True)
class Frame:
    """One node of the frame graph: its parent, how the transform to the parent is obtained, and where that comes from."""

    name: str
    parent: str | None
    origin: str
    axes: str
    kind: str
    source: str


def mission_frames(obliquity_deg: float, crafts: tuple[str, ...], inspector_graph: dict[str, Any]) -> list[Frame]:
    """Return the frame graph: the inertial and rotating frames, each target's body and asset frames, and the inspector's own nodes."""
    frames = [
        Frame("ECLIPJ2000_SUN", None, "Sun centre", "J2000 mean ecliptic and equinox", "root", "JPL Horizons vectors, CENTER 500@10, REF_PLANE ECLIPTIC, VEC_CORR NONE, TDB"),
        Frame("EQJ2000_SUN", "ECLIPJ2000_SUN", "Sun centre", "J2000 mean equator and equinox", "fixed rotation", f"rotation about +X by the J2000 obliquity {obliquity_deg} deg (flightstate.equatorial_to_ecliptic_matrix)"),
        Frame("ECLIPJ2000_EARTH", "ECLIPJ2000_SUN", "Earth centre", "J2000 mean ecliptic and equinox", "time-varying translation", "Earth state from the sun- and earth-centred Horizons tables (flightstate.merge_states)"),
        Frame("SE_ROTATING", "ECLIPJ2000_SUN", "Sun centre", "radial Sun to Earth, along-track, orbit normal", "time-varying rotation", "flightstate.rotating_frame_axes from the Earth state"),
        Frame("SE_L2_ROTATING", "SE_ROTATING", "small-mass L2 point", "SE_ROTATING axes", "time-varying translation", "flightstate.l2_marker_track"),
    ]
    for craft in crafts:
        frames.append(Frame(f"{craft.upper()}_BODY", "ECLIPJ2000_SUN", f"{craft} centre of mass", "+Z boresight, +X sunward transverse, +Y completing the right-handed set", "time-varying pose", "position from the Hermite interpolant of the Horizons table; rotation R_IB from flightstate.target_frame (constructed attitude)"))
        frames.append(Frame(f"{craft.upper()}_ASSET", f"{craft.upper()}_BODY", "asset origin shifted by the calibrated centre of mass", "the published scene package's stage axes", "fixed pose", f"data/calibration/mission_frames_{craft.lower()}.json r_ba_rows and com_m (mission_frames_v1)"))
    for node in inspector_graph.get("nodes", []):
        parent = node.get("parent")
        frames.append(Frame(f"INSPECTOR/{node['name']}", f"INSPECTOR/{parent}" if parent else "TARGET_BODY", "node translation in the inspector body frame", "node rotation in the inspector body frame",
                            "time-varying pose" if parent is None else "fixed pose", f"inspector frame graph {inspector_graph.get('schema', 'unknown')}: {node.get('description', '')[:120]}"))
    return frames


def graph_layout(frames: list[Frame]) -> tuple[dict[str, tuple[int, int]], list[tuple[str, str]]]:
    """Return a depth-by-row position for every frame and the parent edges, with inspector roots hung under the first target body."""
    parents = {frame.name: frame.parent for frame in frames}
    anchor = next((frame.name for frame in frames if frame.name.endswith("_BODY") and not frame.name.startswith("INSPECTOR")), None)
    resolved = {name: (anchor if parent == "TARGET_BODY" else parent) for name, parent in parents.items()}
    depth: dict[str, int] = {}
    for name in parents:
        steps, cursor = 0, name
        while resolved.get(cursor) in parents:
            cursor, steps = resolved[cursor], steps + 1
        depth[name] = steps
    rows: dict[int, int] = {}
    place = {}
    for frame in frames:
        level = depth[frame.name]
        place[frame.name] = (level, -rows.get(level, 0))
        rows[level] = rows.get(level, 0) + 1
    edges = [(parent, name) for name, parent in resolved.items() if parent in place]
    return place, edges


def load_inspector_graph(path: Path) -> dict[str, Any]:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def quat_multiply(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Return the Hamilton product a * b of scalar-first quaternions."""
    w1, x1, y1, z1 = a
    w2, x2, y2, z2 = b
    return np.array([w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2, w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2, w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2, w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2])


def quat_conjugate(q: np.ndarray) -> np.ndarray:
    return np.array([q[0], -q[1], -q[2], -q[3]])


def rotate(q: np.ndarray, v: np.ndarray) -> np.ndarray:
    """Actively rotate a vector by a unit quaternion through the sandwich product."""
    return quat_multiply(quat_multiply(q, np.r_[0.0, v]), quat_conjugate(q))[1:]


def quat_angle(a: np.ndarray, b: np.ndarray) -> float:
    """Return the rotation angle between two unit quaternions, treating q and -q as the same rotation."""
    return float(2.0 * np.arccos(np.clip(abs(float(np.dot(flightstate.unit(a), flightstate.unit(b)))), 0.0, 1.0)))


def angle_rad(a: np.ndarray, b: np.ndarray) -> float:
    """Return the angle between two vectors, by the arctangent form that keeps precision near zero."""
    a, b = np.asarray(a, dtype=np.float64), np.asarray(b, dtype=np.float64)
    return float(np.arctan2(np.linalg.norm(np.cross(a, b)), float(np.dot(a, b))))


def axis_angle_quat(axis: np.ndarray, angle_rad: float) -> np.ndarray:
    axis = flightstate.unit(axis)
    return np.r_[np.cos(angle_rad / 2.0), np.sin(angle_rad / 2.0) * axis]


def transform_cases(count: int, seed: int, position_scales_m: tuple[float, ...]) -> list[dict[str, Any]]:
    """Return the generated transform cases: every axis at the sign and edge angles, q and -q pairs, near-180 degree turns, then seeded random rotations."""
    cases: list[dict[str, Any]] = []
    axes = {"+X": [1, 0, 0], "-X": [-1, 0, 0], "+Y": [0, 1, 0], "-Y": [0, -1, 0], "+Z": [0, 0, 1], "-Z": [0, 0, -1]}
    edge_angles = (0.0, np.pi / 2, np.pi, -np.pi / 2, np.pi - 1e-9, 1e-9)
    for name, axis in axes.items():
        for angle in edge_angles:
            cases.append({"family": "axis_edge", "label": f"{name} {np.degrees(angle):.9g} deg", "q": axis_angle_quat(np.asarray(axis, float), angle)})
    rng = np.random.default_rng(seed)
    while len(cases) < count:
        q = flightstate.unit(rng.normal(size=4))
        cases.append({"family": "random", "label": f"random {len(cases)}", "q": q})
        if len(cases) < count:
            cases.append({"family": "sign_pair", "label": f"-q of random {len(cases) - 1}", "q": -q})
    for index, case in enumerate(cases):
        scale = position_scales_m[index % len(position_scales_m)]
        case["position_m"] = rng.normal(size=3) * scale
    return cases


def run_transform_case(case: dict[str, Any], origin_m: np.ndarray) -> dict[str, Any]:
    """Measure one case: quaternion to matrix and back, the active rotation and its inverse, the matrix against the sandwich product, and a local-origin and heliocentric position round trip."""
    q = flightstate.unit(np.asarray(case["q"], dtype=np.float64))
    p = np.asarray(case["position_m"], dtype=np.float64)
    matrix = flightstate.matrix_from_quat_wxyz(q)
    recovered = flightstate.quat_wxyz_from_matrix(matrix)
    rotated = rotate(q, p)
    back = rotate(quat_conjugate(q), rotated)
    # the local path: body offset to the parent frame and back about the local origin, as the transform functions pass it
    local_out = matrix @ p
    local_back = matrix.T @ local_out
    # the heliocentric path: the same offset carried through an absolute heliocentric origin and back
    helio_out = matrix @ p + origin_m
    helio_back = matrix.T @ (helio_out - origin_m)
    return {
        "family": case["family"], "label": case["label"], "position_norm_m": float(np.linalg.norm(p)),
        "quat_round_trip_rad": quat_angle(q, recovered),
        "matrix_vs_sandwich_m": float(np.abs(local_out - rotated).max()),
        "rotation_round_trip_m": float(np.linalg.norm(back - p)),
        "local_round_trip_m": float(np.linalg.norm(local_back - p)),
        "heliocentric_round_trip_m": float(np.linalg.norm(helio_back - p)),
        "orthonormality": float(np.abs(matrix @ matrix.T - np.eye(3)).max()),
        "determinant": float(np.linalg.det(matrix)),
    }


def rotating_round_trip(earth_sun_pos_m: np.ndarray, earth_sun_vel_m_s: np.ndarray, sc_sun_pos_m: np.ndarray, mu_ratio: float) -> dict[str, float]:
    """Carry spacecraft positions into the rotating Sun-Earth L2 frame and back, and report the residual against the inertial input."""
    axes = flightstate.rotating_frame_axes(earth_sun_pos_m, earth_sun_vel_m_s)
    rotating = flightstate.l2_marker_track(sc_sun_pos_m, earth_sun_pos_m, earth_sun_vel_m_s, mu_ratio)
    earth = np.asarray(earth_sun_pos_m, dtype=np.float64)
    d = np.linalg.norm(earth, axis=1)
    l2 = earth * (1.0 + d * (mu_ratio / 3.0) ** (1.0 / 3.0) / d)[:, None]
    back = np.einsum("nij,nj->ni", axes, rotating) + l2
    residual = np.linalg.norm(back - sc_sun_pos_m, axis=1)
    orthonormality = np.abs(np.einsum("nij,nkj->nik", axes, axes) - np.eye(3)).max()
    return {"rows": int(len(residual)), "max_round_trip_m": float(residual.max()), "median_round_trip_m": float(np.median(residual)), "axes_orthonormality": float(orthonormality)}


def single_states(frame, au_m: float, prefix: str):
    """Return one Horizons vector table in metres under a merged-state prefix, for a table fetched without its earth-centred twin."""
    import pandas as pd

    au_per_day = au_m / SECONDS_PER_DAY
    out = pd.DataFrame({"jd_tdb": frame["datetime_jd"].to_numpy(), "datetime_tdb": frame["datetime_tdb"].to_numpy()})
    for axis in ("x", "y", "z"):
        out[f"{prefix}_{axis}_m"] = frame[axis].to_numpy() * au_m
        out[f"{prefix}_v{axis}_m_s"] = frame[f"v{axis}"].to_numpy() * au_per_day
    return out


def interpolant(states, prefix: str) -> dynamics.HermiteEphemeris:
    """Return the Hermite interpolant of one state column family from a merged Horizons table."""
    return dynamics.HermiteEphemeris(states["jd_tdb"].to_numpy(), flightstate.positions(states, prefix), flightstate.velocities(states, prefix))


def sun_direction(hermite: dynamics.HermiteEphemeris, jd_tdb: float) -> np.ndarray:
    """Return the unit vector from the spacecraft to the Sun at an epoch, from the interpolated sun-centred position."""
    return flightstate.unit(-hermite((float(jd_tdb) - hermite.jd0) * SECONDS_PER_DAY))


def out_of_span_refused(hermite: dynamics.HermiteEphemeris, margin_days: float) -> dict[str, Any]:
    """Ask the interpolant for an epoch before and after its coverage and report whether each request was refused."""
    outcome = {}
    for label, jd in (("before", hermite.jd0 - margin_days), ("after", hermite.jd0 + hermite.t_s[-1] / SECONDS_PER_DAY + margin_days)):
        try:
            hermite((jd - hermite.jd0) * SECONDS_PER_DAY)
            outcome[label] = {"jd_tdb": jd, "refused": False, "message": ""}
        except ValueError as error:
            outcome[label] = {"jd_tdb": jd, "refused": True, "message": str(error)[:160]}
    return outcome


def held_out_epochs(jd_grid: np.ndarray, count: int, seed: int, minute_quantum_days: float) -> np.ndarray:
    """Return seeded epochs strictly between grid knots, on whole minutes, so none coincides with a knot the interpolant was built from."""
    rng = np.random.default_rng(seed)
    grid = np.asarray(jd_grid, dtype=np.float64)
    picks: list[float] = []
    intervals = rng.choice(len(grid) - 1, size=min(count, len(grid) - 1), replace=False)
    for index in np.sort(intervals):
        lo, hi = grid[index], grid[index + 1]
        steps = int(round((hi - lo) / minute_quantum_days))
        offset = int(rng.integers(1, max(2, steps)))
        picks.append(lo + offset * minute_quantum_days)
    return np.array(picks)


def float32_origin_errors(origin_m: np.ndarray, offsets_m: np.ndarray) -> dict[str, float]:
    """Compare a float32 renderer given absolute heliocentric coordinates with one given offsets from a local origin, against float64 truth."""
    origin = np.asarray(origin_m, dtype=np.float64)
    offsets = np.asarray(offsets_m, dtype=np.float64)
    absolute32 = (origin + offsets).astype(np.float32).astype(np.float64) - origin.astype(np.float32).astype(np.float64)
    local32 = offsets.astype(np.float32).astype(np.float64)
    return {
        "absolute_float32_max_m": float(np.linalg.norm(absolute32 - offsets, axis=1).max()),
        "local_float32_max_m": float(np.linalg.norm(local32 - offsets, axis=1).max()),
        "offset_max_m": float(np.linalg.norm(offsets, axis=1).max()),
        "origin_norm_m": float(np.linalg.norm(origin)),
    }


def step_ladder(start_minutes: int, count: int) -> list[int]:
    """Return a halving ladder of whole-minute steps, stopping before a step that would no longer be a whole minute."""
    ladder = [int(start_minutes)]
    while len(ladder) < count and ladder[-1] % 2 == 0:
        ladder.append(ladder[-1] // 2)
    return ladder


def mid_errors(coarse, fine, prefix: str) -> tuple[np.ndarray, np.ndarray]:
    """Return the fine grid's mid-interval epochs and the coarse-grid Hermite interpolant's position error at each."""
    hermite = interpolant(coarse, prefix)
    coarse_jd = coarse["jd_tdb"].to_numpy()
    fine_jd = fine["jd_tdb"].to_numpy()
    fine_pos = flightstate.positions(fine, prefix)
    knots = np.isin(np.round(fine_jd, 9), np.round(coarse_jd, 9))
    inside = (fine_jd > coarse_jd[0]) & (fine_jd < coarse_jd[-1]) & ~knots
    errors = [np.linalg.norm(hermite((jd - hermite.jd0) * SECONDS_PER_DAY) - pos) for jd, pos in zip(fine_jd[inside], fine_pos[inside], strict=True)]
    return fine_jd[inside], np.asarray(errors, dtype=np.float64)


def interpolant_error_at_mids(coarse, fine, prefix: str) -> np.ndarray:
    """Return the position error of the coarse-grid Hermite interpolant at the fine grid's samples that fall midway between coarse knots."""
    return mid_errors(coarse, fine, prefix)[1]


def event_windows(mid_jd: np.ndarray, errors: np.ndarray, step_days: float, tolerance_m: float) -> list[tuple[float, float, float]]:
    """Return merged windows around mid epochs whose error on the finest rung pair still exceeds the tolerance: impulsive events no step bridges."""
    windows: list[list[float]] = []
    for jd, err in sorted(zip(mid_jd, errors, strict=True)):
        if err <= tolerance_m:
            continue
        lo, hi = jd - step_days, jd + step_days
        if windows and lo <= windows[-1][1]:
            windows[-1][1] = max(windows[-1][1], hi)
            windows[-1][2] = max(windows[-1][2], err)
        else:
            windows.append([lo, hi, err])
    return [(lo, hi, peak) for lo, hi, peak in windows]


def clear_of(mid_jd: np.ndarray, step_days: float, windows: list[tuple[float, float, float]]) -> np.ndarray:
    """Return which mids have a bracketing interval, one coarse step either side, that overlaps no event window."""
    keep = np.ones(len(mid_jd), dtype=bool)
    for lo, hi, _ in windows:
        keep &= (mid_jd + step_days < lo) | (mid_jd - step_days > hi)
    return keep
