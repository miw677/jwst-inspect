"""Infer explicit finite-burn parameters with published quantities held fixed."""

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
from scipy.integrate import solve_ivp
from scipy.optimize import least_squares

study = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
from observatory.common import Activity, atomic_json, knob, sha256
from observatory.dynamics import Propagator
from observatory.ephemeris import Reference
from observatory.mission import published_events, reconstruction_identity

p = argparse.ArgumentParser()
p.add_argument("--attempt", required=True, type=Path)
a = p.parse_args()
config = json.loads((a.attempt / "outputs/config.json").read_text())
ref = Reference(a.attempt, config)
physics = Propagator(ref, a.attempt, Activity(a.attempt), load_maneuvers=False)
source_path = study / "config/observatory/mission_sources.json"
rtol = knob("OBS_MANEUVER_FIT_RTOL", 1e-11)
atol = np.asarray([knob("OBS_MANEUVER_FIT_POSITION_ATOL_M", 0.001)] * 3 + [knob("OBS_MANEUVER_FIT_VELOCITY_ATOL_M_S", 1e-9)] * 3)
max_step = knob("OBS_MANEUVER_FIT_MAX_STEP_S", 60.0)
records = []


def direction(angles):
    longitude, latitude = angles
    return np.array([np.cos(latitude) * np.cos(longitude), np.cos(latitude) * np.sin(longitude), np.sin(latitude)])


for event in published_events(a.attempt):
    body = event["body"]
    started = time.perf_counter()
    start, end = ref.epoch(event["start_utc"]), ref.epoch(event["end_utc"])
    padding = event.get("fit_padding_s", 0.0)
    begin, finish = start - padding, end + padding
    index = ref.indices[body]
    initial, active = ref.states(begin)
    target, covered = ref.states(finish)
    if not active[index] or not covered[index]:
        raise ValueError(f"{body} maneuver has no complete reference fit window")
    print(
        f"Maneuver reconstruction body={body} event={event['name']} duration_s={end - start} published_delta_v_m_s={event.get('delta_v_m_s')} fit_padding_s={padding}",
        flush=True,
    )

    def propagate(impulse, dense=False):
        segments = []
        state = initial[index].copy()
        bounds = sorted(set([begin, start, end, finish]))
        for t0, t1 in zip(bounds[:-1], bounds[1:], strict=False):
            thrust = impulse / (end - start) if t0 >= start and t1 <= end else np.zeros(3)

            def rhs(t, y):
                state, known = ref.states(t)
                state[index] = y
                return np.r_[y[3:], physics.acceleration(state[:, :3], known, t)[index] + thrust]

            solution = solve_ivp(rhs, (t0, t1), state, method="DOP853", rtol=rtol, atol=atol, max_step=max_step, dense_output=dense)
            if not solution.success:
                raise RuntimeError(solution.message)
            state = solution.y[:, -1]
            segments.append(solution)
        return state, segments

    baseline, _ = propagate(np.zeros(3))
    residual = target[index, 3:] - baseline[3:]
    magnitude = float(np.linalg.norm(residual))
    unit = residual / magnitude
    if "delta_v_m_s" in event:
        guess = np.asarray([np.arctan2(unit[1], unit[0]), np.arcsin(unit[2])])
        vector = lambda parameters: event["delta_v_m_s"] * direction(parameters)
        bounds = (-np.inf, np.inf)
    else:
        guess = residual
        vector = lambda parameters: parameters
        limit = knob("OBS_MANEUVER_INFER_COMPONENT_LIMIT_M_S", 50.0)
        bounds = (-limit, limit)
    objective = lambda parameters: propagate(vector(parameters))[0][3:] - target[index, 3:]
    fit = least_squares(
        objective,
        guess,
        bounds=bounds,
        diff_step=knob("OBS_MANEUVER_FIT_PARAMETER_STEP", 1e-4),
        xtol=knob("OBS_MANEUVER_FIT_XTOL", 1e-8),
        ftol=knob("OBS_MANEUVER_FIT_FTOL", 1e-8),
        gtol=knob("OBS_MANEUVER_FIT_GTOL", 1e-8),
        max_nfev=knob("OBS_MANEUVER_FIT_MAX_EVALUATIONS", 40),
    )
    if not fit.success:
        raise RuntimeError(f"maneuver parameter fit failed: {fit.message}")
    impulse = vector(fit.x)
    delta_v = float(np.linalg.norm(impulse))
    final, segments = propagate(impulse, dense=True)
    interior = np.linspace(begin, finish, knob("OBS_MANEUVER_HOLDOUT_SAMPLES", 19) + 2)[1:-1]
    predicted = np.asarray([next(segment.sol(t) for segment in segments if segment.t[0] <= t <= segment.t[-1]) for t in interior])
    expected = np.asarray([ref.states(t)[0][index] for t in interior])
    position_errors = np.linalg.norm(predicted[:, :3] - expected[:, :3], axis=1)
    velocity_errors = np.linalg.norm(predicted[:, 3:] - expected[:, 3:], axis=1)
    record = {
        "body": body,
        "name": event["name"],
        "start_et": start,
        "end_et": end,
        "delta_v_m_s": delta_v,
        "published_delta_v_m_s": event.get("delta_v_m_s"),
        "direction_eclipj2000": (impulse / delta_v).tolist(),
        "kind": "engineering reconstruction: finite constant inertial acceleration; published timing and available impulse held fixed, missing parameters fitted to an ending Horizons velocity",
        "source_event": event,
        "fit": {
            "success": bool(fit.success),
            "evaluations": fit.nfev,
            "begin_et": begin,
            "finish_et": finish,
            "ending_velocity_residual_m_s": float(np.linalg.norm(fit.fun)),
            "ending_position_residual_m": float(np.linalg.norm(final[:3] - target[index, :3])),
            "unforced_velocity_residual_m_s": magnitude,
            "source": "Merged retained Horizons reference; this is parameter inference, not independent trajectory validation.",
        },
        "holdout": {
            "kind": "Interior epochs not used by the endpoint fit; same Horizons solution, not independent navigation data. Source interpolation may smooth a short burn.",
            "epochs_et": interior.tolist(),
            "position_residual_m": position_errors.tolist(),
            "velocity_residual_m_s": velocity_errors.tolist(),
        },
        "mass_model": "constant nominal mass; integrated acceleration is constrained, detailed tank depletion and thruster modulation are unresolved",
        "elapsed_s": time.perf_counter() - started,
    }
    contrast_limit = knob("OBS_MANEUVER_FORCE_CONTRAST_FRACTION", 0.25)
    consistency = abs(magnitude - delta_v) / delta_v
    record["force_contrast_fraction"] = consistency
    record["force_contrast_limit"] = contrast_limit
    record["applied"] = event.get("delta_v_m_s") is None or consistency <= contrast_limit
    record["qualification"] = (
        "inferred magnitude and direction from a predicted reference; not flight telemetry"
        if event.get("delta_v_m_s") is None
        else "published impulse with fitted direction; trajectory acceptance remains separate"
        if record["applied"]
        else "direction unresolved: unexplained force increment differs too much from the published impulse; retained as an event but no invented thrust direction is applied"
    )
    records.append(record)
    print(
        f"Maneuver reconstructed body={body} event={event['name']} delta_v_m_s={delta_v} endpoint_velocity_residual_m_s={record['fit']['ending_velocity_residual_m_s']} interior_max_position_residual_m={position_errors.max()} elapsed_s={record['elapsed_s']}",
        flush=True,
    )
    atomic_json(a.attempt / "outputs/mission/maneuver_reconstruction.partial.json", {"burns": records})
result = {
    "schema": "observatory-maneuver-reconstruction-v2",
    "mission_sources_sha256": sha256(source_path),
    "input_hashes": {str(path): sha256(path) for path in sorted((a.attempt / "inputs/horizons").glob("*.csv"))},
    "force_identity": reconstruction_identity(ref, a.attempt),
    "rtol": rtol,
    "atol": atol.tolist(),
    "max_step_s": max_step,
    "burns": records,
    "trajectory_acceptance": "Not established by the reconstruction fit; evaluate independently propagated arcs and uncertainty separately.",
}
atomic_json(a.attempt / "outputs/mission/maneuver_reconstruction.json", result)
physics.close()
print(f"Maneuver reconstruction ready burns={len(records)} path={a.attempt / 'outputs/mission/maneuver_reconstruction.json'}", flush=True)
