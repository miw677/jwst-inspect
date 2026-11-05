"""Check finite impulses, source qualification, cache rejection and independent coast arcs."""

import argparse
import copy
import json
import sys
import time
import uuid
from pathlib import Path

import numpy as np
from scipy.integrate import solve_ivp

from observatory.layout import package_root

study = package_root()
from observatory.common import Activity, atomic_json, knob, sha256
from observatory.dynamics import Propagator
from observatory.ephemeris import Reference
from observatory.mission import MissionForces

p = argparse.ArgumentParser()
p.add_argument("--attempt", required=True, type=Path)
a = p.parse_args()
out = a.attempt / "outputs/validation/mission_forces" / uuid.uuid4().hex
out.mkdir(parents=True)


def failure(kind, error, traceback):
    atomic_json(out / "result.json", {"status": "failed", "error": f"{kind.__name__}: {error}", "progress": str(out / "progress.json")})
    sys.__excepthook__(kind, error, traceback)


sys.excepthook = failure
ref = Reference(a.attempt, json.loads((study / "config/observatory/observatory.json").read_text()))
physics = Propagator(ref, a.attempt, Activity(a.attempt))
mission = physics.mission
checks = []
arcs = []
impulse_tolerance = knob("OBS_MANEUVER_IMPULSE_TEST_ATOL_M_S", 1e-8)
for burn in mission.burns:
    begin, end = burn["start_et"], burn["end_et"]
    body = burn["body"]
    index = ref.indices[body]
    solution = solve_ivp(
        lambda t, y: mission.thrust_acceleration(body, min(t, np.nextafter(end, -np.inf))),
        (begin, end),
        np.zeros(3),
        method="DOP853",
        rtol=knob("OBS_MANEUVER_TEST_RTOL", 1e-11),
        atol=knob("OBS_MANEUVER_TEST_ATOL_M_S", 1e-11),
        max_step=(end - begin) / knob("OBS_MANEUVER_TEST_BURN_STEPS", 16),
    )
    expected = burn["direction"] * burn["delta_v_m_s"]
    error = float(np.linalg.norm(solution.y[:, -1] - expected))
    if not solution.success or error > impulse_tolerance:
        raise AssertionError(f"finite burn integral failed: {body} {burn['name']}, {error}")
    np.testing.assert_array_equal(mission.thrust_acceleration(body, np.nextafter(begin, -np.inf)), np.zeros(3))
    np.testing.assert_array_equal(mission.thrust_acceleration(body, end), np.zeros(3))
    checks.append(
        {"body": body, "name": burn["name"], "integral_error_m_s": error, "expected_delta_v_m_s": burn["delta_v_m_s"], "qualification": burn["qualification"]}
    )
    start = burn["fit"]["begin_et"]
    finish = burn["fit"]["finish_et"] + knob("OBS_MANEUVER_COAST_HOLDOUT_S", 86400.0)
    initial, active = ref.states(start)
    target, known = ref.states(finish)
    if not active[index] or not known[index]:
        raise ValueError("coast validation exceeds source coverage")
    started = time.perf_counter()
    state = initial[index].copy()
    evaluations = 0
    boundaries = sorted({start, finish, *mission.boundaries(start, finish)})
    for t0, t1 in zip(boundaries[:-1], boundaries[1:], strict=False):

        def rhs(t, y):
            t = min(t, np.nextafter(t1, -np.inf))
            current, valid = ref.states(t)
            current[index] = y
            return np.r_[y[3:], physics.acceleration(current[:, :3], valid, t)[index]]

        solution = solve_ivp(
            rhs,
            (t0, t1),
            state,
            method="DOP853",
            rtol=physics.rtol,
            atol=physics.atol[index * 6 : (index + 1) * 6],
            max_step=knob("OBS_MANEUVER_COAST_STEP_S", 300.0),
        )
        if not solution.success:
            raise RuntimeError(solution.message)
        state = solution.y[:, -1]
        evaluations += solution.nfev
    row = {
        "body": body,
        "name": burn["name"],
        "begin_et": start,
        "end_et": finish,
        "position_error_m": float(np.linalg.norm(state[:3] - target[index, :3])),
        "velocity_error_m_s": float(np.linalg.norm(state[3:] - target[index, 3:])),
        "evaluations": evaluations,
        "elapsed_s": time.perf_counter() - started,
        "kind": "forward propagation into a coast epoch excluded from the endpoint parameter fit; comparison uses the same Horizons solution, not independent tracking",
    }
    arcs.append(row)
    atomic_json(out / "progress.json", {"checks": checks, "arcs": arcs})
    print(
        f"Maneuver coast check body={body} event={burn['name']} position_error_m={row['position_error_m']} velocity_error_m_s={row['velocity_error_m_s']} elapsed_s={row['elapsed_s']}",
        flush=True,
    )
original = copy.deepcopy(ref.config)
ref.config["physical_constants"]["solar_irradiance_w_m2"] *= knob("OBS_MANEUVER_STALE_TEST_FACTOR", 1.01)
try:
    MissionForces(ref, a.attempt)
except ValueError as exc:
    if "stale" not in str(exc):
        raise
else:
    raise AssertionError("changed force configuration accepted a stale maneuver reconstruction")
finally:
    ref.config = original
disabled = [
    {key: record[key] for key in ("body", "name", "qualification", "force_contrast_fraction")} for record in mission.reported_events if not record["applied"]
]
for record in mission.reported_events:
    if not record["applied"] and any(b["body"] == record["body"] and b["name"] == record["name"] for b in mission.burns):
        raise AssertionError("unresolved event direction was applied as thrust")
result = {
    "status": "numerical impulse and cache checks passed; coast residuals measured, mission trajectory acceptance not established",
    "impulse_checks": checks,
    "disabled_events": disabled,
    "coast_arcs": arcs,
    "impulse_atol_m_s": impulse_tolerance,
    "stale_configuration_rejected": True,
    "reconstruction_sha256": sha256(mission.reconstruction_path),
    "test_source_sha256": sha256(__file__),
}
atomic_json(out / "result.json", result)
physics.close()
print(f"Mission force validation complete evidence={out / 'result.json'}", flush=True)
