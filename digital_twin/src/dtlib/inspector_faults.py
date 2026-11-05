"""Inspector temporal faults from flight and laboratory data: star tracker loss of track from exclusion geometry along recorded encounters, anomaly outcomes, straylight, valve and seal-leak thrust faults and Li-ion fade, with the array work on the GPU."""

from __future__ import annotations

import ast
import hashlib
import io
import json
import os
import zipfile
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from dtlib import damage_sources as ds

RECEIPT_SKIP = {"latest.json", "native_composition.json"}
OUTCOMES = ("reset", "transient", "mission_impact", "other")


def knob(name: str, default: str) -> str:
    """One environment knob with its documented default."""
    return os.environ.get(name, default)


def array_module(device: str):
    """CuPy on the scheduled GPU, or NumPy when the caller names the host explicitly."""
    if device == "gpu":
        import cupy

        return cupy
    if device == "host":
        return np
    raise ValueError(f"device must be gpu or host, got {device!r}")


class Facts:
    """Matched catalog facts of one damage_sources_v1 attempt, with provenance per lookup."""

    def __init__(self, attempt: Path):
        self.attempt = Path(attempt)
        self.table = pd.read_csv(self.attempt / "outputs/tables/facts.csv")
        self.used: list[dict[str, Any]] = []

    def row(self, source: str, fact: str) -> pd.Series:
        hit = self.table[(self.table.source_id == source) & (self.table.fact == fact)]
        if hit.empty:
            raise LookupError(f"fact {source}/{fact} is not in {self.attempt}/outputs/tables/facts.csv")
        return hit.iloc[0]

    def text(self, source: str, fact: str) -> list[str]:
        row = self.row(source, fact)
        self.used.append({"source_id": source, "fact": fact, "values": row["values"], "unit": row["unit"], "page": row["page"]})
        return list(ast.literal_eval(row["values"]))

    def values(self, source: str, fact: str) -> list[float]:
        return [ds.number(v) for v in self.text(source, fact)]

    def manifest_row(self, source: str) -> dict[str, Any]:
        manifest = pd.read_csv(self.attempt / "outputs/tables/source_manifest.csv")
        return manifest[manifest.source_id == source].iloc[0].to_dict()

    def raw(self, source: str, kind: str) -> Path:
        return self.attempt / "outputs/raw" / f"{source}.{kind}"


def nist_table(path: Path) -> pd.DataFrame:
    """A NIST WebBook fluid table as downloaded, tab separated with units in the header."""
    return pd.read_csv(path, sep="\t")


def ideal_sonic_speed(temperature_k, gamma, molar_mass_kg_mol):
    """Ideal-gas speed of sound sqrt(gamma R T / M), with R from CODATA via scipy."""
    from scipy.constants import R

    return np.sqrt(gamma * R * np.asarray(temperature_k) / molar_mass_kg_mol)


def fluid_at(table: pd.DataFrame, temperature_k: float, cp: str, cv: str, sound: str) -> dict[str, float]:
    """Heat-capacity ratio and sound speed interpolated from a NIST table at one temperature, refused outside its range."""
    t = table["Temperature (K)"].to_numpy(float)
    if not t.min() <= temperature_k <= t.max():
        raise ValueError(f"{temperature_k} K is outside the NIST table range {t.min()} to {t.max()} K")
    order = np.argsort(t)
    gamma = np.interp(temperature_k, t[order], (table[cp] / table[cv]).to_numpy(float)[order])
    return {"temperature_k": temperature_k, "gamma": float(gamma), "real_sound_speed_m_s": float(np.interp(temperature_k, t[order], table[sound].to_numpy(float)[order]))}


def interval_receipts(directory: Path) -> list[Path]:
    """Every retained interval receipt of one encounter directory."""
    return sorted(p for p in Path(directory).glob("*.json") if not p.name.endswith(".checkpoint.json") and p.name not in RECEIPT_SKIP)


def read_interval(task: tuple[str, int]) -> dict[str, Any]:
    """Step samples at the tracker cadence from one interval receipt, the interval's body ephemerides, and the file digest."""
    path, stride = task
    data = Path(path).read_bytes()
    record = json.loads(data)
    env = record["environment"]
    bodies = {b["name"]: np.asarray(b["state"], float) for b in env["gravitating_bodies"]}
    steps = record["physics_steps"][stride - 1::stride]
    # the ephemerides are given at the interval epoch and the steps fall up to one interval before it, so each body moves linearly to its step epoch
    lag = np.array([s["et"] for s in steps]) - float(env["et"])
    out = {"et": np.array([s["et"] for s in steps]), "R": np.array([s["body_to_inertial"] for s in steps]),
           "rel": np.array([s["relative_com_state"][:3] for s in steps]), "omega": np.array([s["angular_velocity_body_rad_s"] for s in steps]),
           "battery_j": np.array([s["resources"]["battery_energy_j"] for s in steps]), "mass_kg": np.array([s["resources"]["mass_kg"] for s in steps]),
           "propellant_kg": np.array([s["resources"]["propellant_kg"] for s in steps]), "elong_deg": np.array([s["safety"]["camera_solar_elongation_deg"] for s in steps]),
           "phase": np.array([s["phase"] for s in steps])}
    n = len(steps)
    target = np.asarray(env["target"]["state"], float)
    out["target_pos"] = target[:3] + lag[:, None] * target[3:]
    out["target_vel"] = np.tile(target[3:], (n, 1))
    out["env_et_step"] = np.full(n, float(env["et"]))
    out["target_R"] = np.tile(np.asarray(env["target"]["body_to_inertial"], float), (n, 1, 1))
    out["target_bounds"] = np.tile(np.asarray(env["target"]["bounds_body_m"], float), (n, 1, 1))
    for name in ("Sun", "Earth", "Moon"):
        out[f"{name.lower()}_pos"] = bodies[name][:3] + lag[:, None] * bodies[name][3:]
    out["env_et"] = float(env["et"])
    out["sha256"] = hashlib.sha256(data).hexdigest()
    out["bytes"] = len(data)
    out["path"] = str(path)
    return out


def load_encounter(directory: Path, stride: int, workers: int, limit: int | None = None, progress=None) -> tuple[dict[str, np.ndarray], pd.DataFrame]:
    """Tracker-rate samples over a whole recorded encounter in epoch order, read in parallel, with one hash row per receipt."""
    receipts = interval_receipts(directory)
    if limit is not None:
        receipts = receipts[:limit]
    parts = []
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for part in pool.map(read_interval, [(str(p), stride) for p in receipts], chunksize=16):
            parts.append(part)
            if progress is not None:
                progress(len(parts), len(receipts))
    parts.sort(key=lambda p: p["env_et"])
    # an initialization or arrival receipt can carry fewer physics steps than one tracker sample; it is hashed but adds no samples
    sampled = [p for p in parts if len(p["et"])]
    keys = [k for k in sampled[0] if isinstance(sampled[0][k], np.ndarray)]
    enc = {k: np.concatenate([p[k] for p in sampled]) for k in keys}
    order = np.argsort(enc["et"], kind="stable")
    enc = {k: v[order] for k, v in enc.items()}
    hashes = pd.DataFrame([{"path": p["path"], "bytes": p["bytes"], "sha256": p["sha256"], "env_et": p["env_et"], "samples": len(p["et"])} for p in parts])
    return enc, hashes


def fibonacci_directions(count: int, xp=np):
    """Near-uniform unit directions on the sphere, the candidate tracker boresights."""
    i = xp.arange(count, dtype=xp.float64) + 0.5
    z = 1.0 - 2.0 * i / count
    phi = i * np.pi * (3.0 - np.sqrt(5.0))
    r = xp.sqrt(1.0 - z * z)
    return xp.stack((r * xp.cos(phi), r * xp.sin(phi), z), axis=1)


def _unit(v, xp):
    return v / xp.linalg.norm(v, axis=-1, keepdims=True)


def body_frame_geometry(enc: dict[str, np.ndarray], xp=np) -> dict[str, Any]:
    """Directions in the inspector body frame to the Sun, Earth, Moon and target centre, the target's angular radius from its box corners, and the body rate."""
    R = xp.asarray(enc["R"])
    rel = xp.asarray(enc["rel"])
    insp = xp.asarray(enc["target_pos"]) + rel

    def to_body(v):
        # R maps body to inertial, so its transpose maps back
        return xp.einsum("tji,tj->ti", R, v)

    geom = {name: to_body(_unit(xp.asarray(enc[f"{name}_pos"]) - insp, xp)) for name in ("sun", "earth", "moon")}
    tR, bounds = xp.asarray(enc["target_R"]), xp.asarray(enc["target_bounds"])
    centre_t = 0.5 * (bounds[:, 0] + bounds[:, 1])
    centre = xp.einsum("tij,tj->ti", tR, centre_t) - rel
    geom["target"] = to_body(_unit(centre, xp))
    geom["target_range_m"] = xp.linalg.norm(centre, axis=1)
    picks = xp.asarray(np.array([[i >> k & 1 for k in range(3)] for i in range(8)], dtype=float))
    corners = bounds[:, None, 0, :] + picks[None] * (bounds[:, None, 1, :] - bounds[:, None, 0, :])
    corner_dirs = _unit(xp.einsum("tij,tkj->tki", tR, corners) - rel[:, None, :], xp)
    cos = xp.clip(xp.einsum("tki,ti->tk", corner_dirs, _unit(centre, xp)), -1.0, 1.0)
    geom["target_radius_rad"] = xp.arccos(cos).max(axis=1)
    geom["omega"] = xp.asarray(enc["omega"])
    return geom


def angles_to(directions_body, boresights, xp=np):
    """Angle in radians between each sample's body direction and each candidate boresight, shape samples by boresights."""
    return xp.arccos(xp.clip(directions_body @ boresights.T, -1.0, 1.0))


def cross_boresight_rate(omega, boresights, xp=np):
    """Star motion across the field, the body rate component perpendicular to each boresight, rad/s."""
    along = omega @ boresights.T
    total = xp.sum(omega * omega, axis=1)[:, None]
    return xp.sqrt(xp.maximum(total - along**2, 0.0))


def excluded(geom: dict[str, Any], boresights, limits: dict[str, float], xp=np) -> dict[str, Any]:
    """Per-cause exclusion masks for one condition: Sun, Earth and Moon within their half-angles, the target limb within the bright-body half-angle, and a rate above the tracking limit."""
    masks = {}
    for body in ("sun", "earth", "moon"):
        masks[body] = angles_to(geom[body], boresights, xp) < limits[body]
    masks["target"] = angles_to(geom["target"], boresights, xp) - geom["target_radius_rad"][:, None] < limits["target"]
    masks["rate"] = cross_boresight_rate(geom["omega"], boresights, xp) > limits["rate"]
    return masks


def with_reacquisition(loss, samples: int, xp=np):
    """Extend each loss of track by the tracker's reacquisition time in samples: a sample is valid only when no loss falls in the preceding window."""
    if samples <= 0:
        return loss
    c = xp.cumsum(loss.astype(xp.int32), axis=0)
    shifted = xp.concatenate((xp.zeros((samples, loss.shape[1]), dtype=c.dtype), c[:-samples]), axis=0) if loss.shape[0] > samples else xp.zeros_like(c)
    return (c - shifted) > 0


def outage_statistics(invalid, xp=np) -> dict[str, Any]:
    """Outage fraction and number of outages per boresight from a samples-by-boresights invalid mask."""
    x = invalid.astype(xp.int8)
    starts = xp.sum(xp.diff(x, axis=0, prepend=xp.zeros((1, x.shape[1]), dtype=xp.int8)) == 1, axis=0)
    return {"fraction": invalid.mean(axis=0), "count": starts}


def run_lengths(mask: np.ndarray, t: np.ndarray, dt_s: float) -> pd.DataFrame:
    """Start, end and duration of every true run of one boolean timeline, a run ending wherever the record has a gap longer than one sample, its duration its samples times the sample period."""
    mask = np.asarray(mask, bool)
    gap = np.r_[False, np.diff(t) > 1.5 * dt_s]
    begin = mask & (~np.r_[False, mask[:-1]] | gap)
    finish = mask & (~np.r_[mask[1:], False] | np.r_[gap[1:], False])
    starts, ends = np.flatnonzero(begin), np.flatnonzero(finish)
    return pd.DataFrame({"start_s": t[starts], "end_s": t[ends], "duration_s": (ends - starts + 1) * dt_s, "first": starts, "last": ends})


def hampel_keep(values: np.ndarray, window: int, k: float) -> np.ndarray:
    """Points a centred rolling-median outlier test keeps: within k scaled median absolute deviations of the local median, or in a window with no spread."""
    s = pd.Series(np.asarray(values, float))
    med = s.rolling(window, center=True, min_periods=1).median()
    mad = (s - med).abs().rolling(window, center=True, min_periods=1).median() * 1.4826
    return ((s - med).abs() <= k * mad) | (mad == 0)


def anomaly_census(count: int, outcome_p: dict[str, float], seu_given_recovered: float, seed: int, xp=np) -> dict[str, Any]:
    """Seeded outcome classes and SEU causes of a population of tracker anomalies from the Lagadec fractions; an unrecovered, non-mission remainder is its own class."""
    rng = xp.random.default_rng(seed) if hasattr(xp.random, "default_rng") else xp.random.RandomState(seed)
    p = xp.asarray([outcome_p[k] for k in OUTCOMES])
    u = rng.random(count)
    cls = xp.searchsorted(xp.cumsum(p), u, side="right")
    recovered = cls <= 1
    seu = recovered & (rng.random(count) < seu_given_recovered)
    return {"cls": cls, "seu": seu}


def anomaly_timeline(t: np.ndarray, onset_s: float, outcome: str, recovery_s: float) -> np.ndarray:
    """Invalid samples of one anomaly from its onset: recovered classes for the recovery time, the other two to the end of the record."""
    after = t >= onset_s
    if outcome in ("reset", "transient"):
        return after & (t < onset_s + recovery_s)
    return after


def leak_drift(t, R, force_body_n, mass_kg, xp=np):
    """Open-loop relative displacement and velocity of a body-fixed force along a recorded attitude history, the disturbance the controller must reject."""
    accel = xp.einsum("tij,j->ti", R, force_body_n) / mass_kg[:, None]
    dt = xp.diff(t, prepend=t[:1])
    dv = xp.cumsum(accel * dt[:, None], axis=0)
    dr = xp.cumsum(dv * dt[:, None], axis=0)
    return dr, dv


def thrust_window(names: list[str], scales: dict[str, float], start_et: float, end_et: float) -> dict[str, Any]:
    """An encounter fault window with one thrust scale per nozzle, the shape the encounter's fault hook reads."""
    unknown = sorted(set(scales) - set(names))
    if unknown:
        raise ValueError(f"no such nozzles on the vehicle: {unknown}")
    return {"start_et": float(start_et), "end_et": float(end_et), "thrust_scale": np.array([float(scales.get(n, 1.0)) for n in names])}


def own_vram_mib(pids: list[int] | None = None) -> float:
    """Device memory the given processes hold, by default this one, from the driver's compute-process list."""
    import subprocess

    pids = set(pids or [os.getpid()])
    out = subprocess.run(["nvidia-smi", "--query-compute-apps=pid,used_memory", "--format=csv,noheader,nounits"], capture_output=True, text=True, check=True).stdout
    return float(sum(float(m) for p, m in (line.split(",") for line in out.strip().splitlines() if line.strip()) if int(p) in pids))


def replay_unit(task: dict[str, Any]) -> dict[str, Any]:
    """One closed-loop encounter replay from a retained survey checkpoint with logged operator commands re-applied, healthy or with a thrust-scale or body-force window, returning its truth arrays; run in a spawned worker."""
    import time

    from dtlib import fault_episodes_v2 as fe

    started = time.perf_counter()
    chain = fe.encounter_chain(Path(task["encounter"]))
    window = None
    if task.get("scales") or task.get("body_force_n") is not None:
        core = fe.restore(chain[task["start"]]["checkpoint"])
        start_et = float(core.et) + float(task["onset_s"])
        end_et = float(core.et) + float(task.get("duration_s") or task["horizon_s"]) + 1.0
        if task.get("scales"):
            names = [row["name"] for row in core.engineering["propulsion"]["thrusters"]]
            window = thrust_window(names, task["scales"], start_et, end_et)
        else:
            window = {"start_et": start_et, "end_et": end_et}
        if task.get("body_force_n") is not None:
            window["body_force_n"] = np.asarray(task["body_force_n"], dtype=float)
            window["body_torque_nm"] = np.asarray(task.get("body_torque_nm") or [0.0, 0.0, 0.0], dtype=float)
    out = fe.replay(chain, task["start"], float(task["horizon_s"]), window, compare_retained=task.get("compare_retained", False))
    keep = ("et", "relative_m", "velocity_m_s", "rotation", "propellant_kg", "mass_kg", "thrust_on", "force_body_n")
    return {"vram_mib": own_vram_mib(), "unit": task["unit"], "target": task["target"], "status": out["status"], "phase": out["phase"], "steps": out["steps"], "intervals": out["intervals"],
            "events": out["events"], "reapplied_operator_events": len(out["reapplied_operator_events"]), "largest_retained_difference": out["largest_retained_difference"],
            "arrays": {k: out["arrays"][k] for k in keep}, "wall_s": time.perf_counter() - started}


def _scalar(value) -> float:
    """The real part of a scalar MATLAB field, NaN when absent or not scalar."""
    return float(np.real(value)) if value is not None and np.size(value) == 1 else float("nan")


def pcoe_cells(zip_path: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Discharge capacity and EIS electrolyte and charge-transfer resistance of every PCoE cell, each impedance test tagged with the discharges that preceded it."""
    import scipy.io

    cap_rows, imp_rows = [], []
    with zipfile.ZipFile(zip_path) as outer:
        for inner_name in sorted(n for n in outer.namelist() if n.endswith(".zip")):
            with zipfile.ZipFile(io.BytesIO(outer.read(inner_name))) as inner:
                for mat_name in sorted(n for n in inner.namelist() if n.endswith(".mat")):
                    cell = Path(mat_name).stem
                    record = scipy.io.loadmat(io.BytesIO(inner.read(mat_name)), squeeze_me=True, struct_as_record=False)[cell]
                    done = 0
                    for cycle in np.atleast_1d(record.cycle):
                        if cycle.type == "discharge":
                            capacity = getattr(cycle.data, "Capacity", None)
                            value = float(np.real(capacity)) if capacity is not None and np.size(capacity) == 1 else float("nan")
                            cap_rows.append({"archive": Path(inner_name).name, "cell": cell, "discharge_index": done, "ambient_c": float(cycle.ambient_temperature), "capacity_ah": value})
                            done += 1
                        elif cycle.type == "impedance":
                            re_, rct = (getattr(cycle.data, k, None) for k in ("Re", "Rct"))
                            imp_rows.append({"cell": cell, "discharges_before": done, "ambient_c": float(cycle.ambient_temperature), "re_ohm": _scalar(re_), "rct_ohm": _scalar(rct)})
                    print(f"[inspector_faults pcoe] {Path(inner_name).name}/{mat_name} discharges={done} impedance_tests={sum(r['cell'] == cell for r in imp_rows)}", flush=True)
    return pd.DataFrame(cap_rows), pd.DataFrame(imp_rows)


def fit_power_growth(series: list[tuple[np.ndarray, np.ndarray]], exponents, xp=np) -> pd.DataFrame:
    """Least-squares y = a n^b per series over a grid of exponents b, all series at once: the closed-form a for each b and the b with the smallest residual."""
    lengths = [len(n) for n, _ in series]
    width = max(lengths)
    n_pad = np.ones((len(series), width))
    y_pad = np.zeros((len(series), width))
    w_pad = np.zeros((len(series), width))
    for i, (n, y) in enumerate(series):
        n_pad[i, : len(n)], y_pad[i, : len(n)], w_pad[i, : len(n)] = n, y, 1.0
    n_g, y_g, w_g, b_g = (xp.asarray(a) for a in (n_pad, y_pad, w_pad, np.asarray(exponents, float)))
    basis = n_g[:, None, :] ** b_g[None, :, None]
    a = xp.sum(w_g[:, None] * basis * y_g[:, None], axis=2) / xp.maximum(xp.sum(w_g[:, None] * basis**2, axis=2), 1e-300)
    sse = xp.sum(w_g[:, None] * (y_g[:, None] - a[..., None] * basis) ** 2, axis=2)
    best = xp.argmin(sse, axis=1)
    rows = xp.arange(len(series))
    to_host = (lambda v: v.get()) if xp is not np else (lambda v: v)
    return pd.DataFrame({"a": to_host(a[rows, best]), "b": to_host(b_g[best]), "rmse": to_host(xp.sqrt(sse[rows, best] / xp.asarray(lengths, dtype=float))), "points": lengths})


def holdout(cells: list[str], fraction: float, seed: int) -> set[str]:
    """A seeded, hash-ordered held-out subset of cells."""
    keyed = sorted(cells, key=lambda c: hashlib.sha256(f"{seed}:{c}".encode()).hexdigest())
    return set(keyed[: max(1, round(fraction * len(cells)))])


def leave_one_out(cells: list[str]) -> list[tuple[str, list[str]]]:
    """Every usable cell held out once, paired with the cells its population fit is drawn from."""
    ordered = sorted(cells)
    return [(c, [o for o in ordered if o != c]) for c in ordered]
