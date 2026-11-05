"""Measure reference velocity increments unexplained by the explicit force model."""

import argparse
import csv
import json
import time
import uuid
from pathlib import Path

import numpy as np
from tqdm import tqdm

from observatory.layout import package_root

study = package_root()
from observatory.common import Activity, atomic_json, knob, sha256
from observatory.dynamics import Propagator
from observatory.ephemeris import Reference

p = argparse.ArgumentParser()
p.add_argument("--attempt", required=True, type=Path)
p.add_argument("--body", required=True)
p.add_argument("--start", required=True)
p.add_argument("--end", required=True)
a = p.parse_args()
out = a.attempt / "outputs/validation/mission_force_audit" / uuid.uuid4().hex
out.mkdir(parents=True)
ref = Reference(a.attempt, json.loads((study / "config/observatory/observatory.json").read_text()))
physics = Propagator(ref, a.attempt, Activity(a.attempt), load_maneuvers=False)
start, end = ref.epoch(a.start), ref.epoch(a.end)
index = ref.indices[a.body]
data = ref.crafts[a.body]
stride = knob("OBS_FORCE_AUDIT_INTERVAL_S", 3600.0)
times = data["et"][(data["et"] >= start) & (data["et"] <= end)]
times = times[np.r_[True, np.diff(np.floor((times - times[0] + knob("OBS_FORCE_AUDIT_TIME_EPS_S", 0.001)) / stride)) > 0]]
if len(times) < 2:
    raise ValueError("force audit needs at least two covered reference samples")
order = knob("OBS_FORCE_AUDIT_QUADRATURE_ORDER", 3)
nodes, weights = np.polynomial.legendre.leggauss(order)
rows = []
started = time.perf_counter()
heartbeat = started
print(f"Force audit body={a.body} intervals={len(times) - 1} quadrature_order={order} output={out}", flush=True)
for t0, t1 in tqdm(zip(times[:-1], times[1:], strict=False), total=len(times) - 1):
    before, active = ref.states(t0)
    after, known = ref.states(t1)
    if not active[index] or not known[index]:
        raise ValueError("force audit crossed a reference coverage gap")
    half = (t1 - t0) / 2
    mid = (t0 + t1) / 2
    integral = np.zeros(3)
    for node, weight in zip(nodes, weights, strict=False):
        et = mid + node * half
        state, valid = ref.states(et)
        integral += weight * physics.acceleration(state[:, :3], valid, et)[index] * half
    residual = after[index, 3:] - before[index, 3:] - integral
    state, _ = ref.states(mid)
    radial = state[index, :3] - state[ref.indices["Sun"], :3]
    radial /= np.linalg.norm(radial)
    projection = np.dot(residual, radial)
    tangent = residual - projection * radial
    rows.append(
        {
            "body": a.body,
            "start_et": t0,
            "end_et": t1,
            "start_utc": ref.clock(t0)["utc"],
            "duration_s": t1 - t0,
            "residual_dv_m_s": float(np.linalg.norm(residual)),
            "radial_dv_m_s": float(projection),
            "transverse_dv_m_s": float(np.linalg.norm(tangent)),
            **{f"residual_dv_{axis}_m_s": float(residual[i]) for i, axis in enumerate("xyz")},
        }
    )
    if time.perf_counter() - heartbeat >= knob("OBS_FORCE_AUDIT_PROGRESS_S", 10.0):
        print(f"Force audit progress body={a.body} intervals={len(rows)} elapsed_s={time.perf_counter() - started}", flush=True)
        heartbeat = time.perf_counter()
temporary = out / "residuals.csv.part"
with temporary.open("w") as f:
    writer = csv.DictWriter(f, fieldnames=list(rows[0]))
    writer.writeheader()
    writer.writerows(rows)
temporary.replace(out / "residuals.csv")
values = np.array([r["residual_dv_m_s"] for r in rows])
result = {
    "schema": "observatory-force-audit-v1",
    "body": a.body,
    "start": a.start,
    "end": a.end,
    "interval_s": stride,
    "quadrature_order": order,
    "intervals": len(rows),
    "elapsed_s": time.perf_counter() - started,
    "residual_dv_percentiles_m_s": dict(zip(["50", "90", "99", "100"], np.percentile(values, [50, 90, 99, 100]).tolist(), strict=False)),
    "largest_intervals": sorted(rows, key=lambda row: row["residual_dv_m_s"], reverse=True)[: knob("OBS_FORCE_AUDIT_REPORTED_EVENTS", 30)],
    "csv": str(out / "residuals.csv"),
    "csv_sha256": sha256(out / "residuals.csv"),
    "implementation_hashes": {name: sha256(study / "src/observatory" / name) for name in ("dynamics.py", "mission.py", "ephemeris.py", "harmonics.py")},
    "config_sha256": sha256(study / "config/observatory/observatory.json"),
    "mission_sources_sha256": sha256(study / "config/observatory/mission_sources.json"),
    "interpretation": "Integrated model acceleration along the supplied reference states, without fitted burns. Residuals include maneuvers, force-model error, interpolation, and navigation-solution discontinuities. They are not automatically classified as thrust and are not a forward-propagation validation.",
}
atomic_json(out / "result.json", result)
physics.close()
print(f"Force audit complete result={out / 'result.json'} percentiles={result['residual_dv_percentiles_m_s']}", flush=True)
