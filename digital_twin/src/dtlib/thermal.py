"""Radiative thermal network for the sunshield stack, the two-node lumped transient model, and the pointing coupling.

The stack model is one-dimensional: the sun-facing layer absorbs solar flux, adjacent layers exchange through the
two-surface effective emissivity, and both end faces radiate to the deep-space sink. The two-node model lumps the
sunshield and the telescope into uniform-temperature nodes joined by one leak conductance (G1-26). Every coefficient
is a knob the caller documents as an engineering estimate or a derived fit; the gates test energy closure, timestep
convergence and analytic fixtures, which estimates cannot fake.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, replace

import numpy as np  # network assembly
from numba import njit  # ordered explicit time stepping
from scipy.integrate import solve_ivp  # stiff reference integration
from scipy.optimize import brentq, fsolve  # steady-state solves

STEFAN_BOLTZMANN_W_M2_K4 = 5.670374419e-8


def effective_emissivity(e1: float, e2: float) -> float:
    """Two-parallel-surface effective emissivity."""
    return 1.0 / (1.0 / e1 + 1.0 / e2 - 1.0)


def solve_shield_stack(*, absorbed_flux_w_m2: float, layers: int, emissivity: float, sink_k: float, inner_emissivity: float | None = None, vent_fraction: float = 0.0) -> dict:
    """Steady-state layer temperatures of the radiative stack, with the energy-closure residual.

    The end faces radiate with the outer emissivity; interlayer exchange uses the inner-face emissivity, which is far
    lower for aluminised films; and each layer may vent a knob fraction of its emission to space from the open edges,
    which is the V-groove mechanism that lets the real shield reach tens of kelvin on the cold side.
    """
    if layers < 2:
        raise ValueError("a stack needs at least two layers")
    if not 0.0 <= vent_fraction < 1.0:
        raise ValueError("vent fraction must lie in [0, 1)")
    sigma = STEFAN_BOLTZMANN_W_M2_K4
    inner = emissivity if inner_emissivity is None else inner_emissivity
    e_eff = effective_emissivity(inner, inner)
    sink4 = sink_k**4

    def vent(t4_i: float) -> float:
        return vent_fraction * inner * sigma * (t4_i - sink4)

    def residuals(t4: np.ndarray) -> np.ndarray:
        out = np.zeros(layers)
        out[0] = absorbed_flux_w_m2 - emissivity * sigma * (t4[0] - sink4) - e_eff * sigma * (t4[0] - t4[1]) - vent(t4[0])
        for i in range(1, layers - 1):
            out[i] = e_eff * sigma * (t4[i - 1] - t4[i]) - e_eff * sigma * (t4[i] - t4[i + 1]) - vent(t4[i])
        out[-1] = e_eff * sigma * (t4[-2] - t4[-1]) - emissivity * sigma * (t4[-1] - sink4) - vent(t4[-1])
        return out

    guess = np.linspace(350.0, 60.0, layers) ** 4
    t4, info, ok, message = fsolve(residuals, guess, full_output=True)
    if ok != 1:
        raise RuntimeError(f"stack solve did not converge: {message}")
    if (t4 <= 0).any():
        raise RuntimeError(f"stack solve produced non-physical fourth powers: {t4}")
    temperatures = t4**0.25
    radiated = emissivity * sigma * (t4[0] - sink4) + emissivity * sigma * (t4[-1] - sink4) + sum(vent(t) for t in t4)
    closure = abs(absorbed_flux_w_m2 - radiated) / absorbed_flux_w_m2
    return {
        "temperatures_k": temperatures,
        "interlayer_flux_w_m2": float(e_eff * sigma * (t4[0] - t4[1])),
        "radiated_w_m2": float(radiated),
        "vented_w_m2": float(sum(vent(t) for t in t4)),
        "closure_fraction": float(closure),
        "effective_emissivity": float(e_eff),
    }


def analytic_stack(*, absorbed_flux_w_m2: float, layers: int, emissivity: float, sink_k: float) -> np.ndarray:
    """Closed-form check of the same stack: one scalar equation in the through-stack flux."""
    sigma = STEFAN_BOLTZMANN_W_M2_K4
    e_eff = effective_emissivity(emissivity, emissivity)
    sink4 = sink_k**4

    def scalar(q: float) -> float:
        t_last4 = q / (emissivity * sigma) + sink4
        t_first4 = t_last4 + (layers - 1) * q / (e_eff * sigma)
        return absorbed_flux_w_m2 - emissivity * sigma * (t_first4 - sink4) - q

    q = float(fsolve(scalar, absorbed_flux_w_m2 / 2.0)[0])
    t_last4 = q / (emissivity * sigma) + sink4
    t4 = np.array([t_last4 + (layers - 1 - i) * q / (e_eff * sigma) for i in range(layers)])
    return t4**0.25


def pointing_shift_rad(*, delta_t_k: np.ndarray, cte_per_k: float, lever_m: float, baseline_m: float) -> np.ndarray:
    """First-order thermal-distortion pointing coupling: expansion over the lever tilts the boresight."""
    return np.asarray(delta_t_k, dtype=np.float64) * cte_per_k * lever_m / baseline_m


@dataclass(frozen=True)
class TwoNodeParams:
    """Sunshield (hot) and telescope (cold) lumped nodes joined by one leak conductance."""

    solar_flux_w_m2: float
    sink_k: float
    area_sunshield_m2: float
    emissivity_sunshield: float
    capacity_sunshield_j_k: float
    absorptivity_sunshield: float
    area_telescope_m2: float
    emissivity_telescope: float
    capacity_telescope_j_k: float
    leak_w_k: float
    sigma: float = STEFAN_BOLTZMANN_W_M2_K4

    def as_dict(self) -> dict:
        return asdict(self)


def calibrate_two_node(params: TwoNodeParams, *, target_sunshield_k: float, target_telescope_k: float) -> dict:
    """Leak conductance and sunshield absorptivity that make the two target temperatures the exact steady state."""
    if not target_sunshield_k > target_telescope_k > params.sink_k:
        raise ValueError(f"targets must order sunshield > telescope > sink, got {target_sunshield_k} > {target_telescope_k} > {params.sink_k}")
    sink4 = params.sink_k**4
    q_rad_telescope = params.emissivity_telescope * params.sigma * params.area_telescope_m2 * (target_telescope_k**4 - sink4)
    leak = q_rad_telescope / (target_sunshield_k - target_telescope_k)
    q_rad_sunshield = params.emissivity_sunshield * params.sigma * params.area_sunshield_m2 * (target_sunshield_k**4 - sink4)
    absorptivity = (q_rad_sunshield + q_rad_telescope) / (params.solar_flux_w_m2 * params.area_sunshield_m2)
    if not 0.0 < absorptivity <= 1.0:
        raise ValueError(f"derived absorptivity {absorptivity:.6f} lies outside (0, 1]; the targets are not reachable with these areas and emissivities")
    return {
        "params": replace(params, absorptivity_sunshield=float(absorptivity), leak_w_k=float(leak)),
        "absorptivity_sunshield": float(absorptivity),
        "leak_w_k": float(leak),
        "q_rad_telescope_w": float(q_rad_telescope),
        "q_rad_sunshield_w": float(q_rad_sunshield),
    }


def two_node_flows(params: TwoNodeParams, t_sunshield_k, t_telescope_k) -> dict:
    """Solar input, radiated losses and leak for scalar or array node temperatures."""
    t_s = np.asarray(t_sunshield_k, dtype=np.float64)
    t_t = np.asarray(t_telescope_k, dtype=np.float64)
    sink4 = params.sink_k**4
    q_solar = params.absorptivity_sunshield * params.solar_flux_w_m2 * params.area_sunshield_m2 * np.ones_like(t_s)
    q_rad_s = params.emissivity_sunshield * params.sigma * params.area_sunshield_m2 * (t_s**4 - sink4)
    q_rad_t = params.emissivity_telescope * params.sigma * params.area_telescope_m2 * (t_t**4 - sink4)
    q_leak = params.leak_w_k * (t_s - t_t)
    return {"q_solar_w": q_solar, "q_rad_sunshield_w": q_rad_s, "q_rad_telescope_w": q_rad_t, "q_leak_w": q_leak}


def two_node_steady_state(params: TwoNodeParams) -> dict:
    """Steady-state node temperatures and the relative energy-closure residual of the solved point.

    The telescope balance gives the sunshield temperature explicitly from the telescope's, which leaves one monotone
    residual in the telescope temperature, bracketed from the sink upward and solved to machine precision.
    """
    sink4 = params.sink_k**4
    q_solar = params.absorptivity_sunshield * params.solar_flux_w_m2 * params.area_sunshield_m2
    a_s = params.emissivity_sunshield * params.sigma * params.area_sunshield_m2
    a_t = params.emissivity_telescope * params.sigma * params.area_telescope_m2

    def sunshield_of(t_t: float) -> float:
        return t_t + a_t * (t_t**4 - sink4) / params.leak_w_k

    if params.leak_w_k > 0.0:
        def residual(t_t: float) -> float:
            t_s = sunshield_of(t_t)
            return q_solar - a_s * (t_s**4 - sink4) - params.leak_w_k * (t_s - t_t)

        hi = 2.0 * params.sink_k + 1.0
        while residual(hi) > 0.0:
            hi *= 2.0
        t_t = brentq(residual, params.sink_k, hi, xtol=1e-13, rtol=4.0 * np.finfo(float).eps, maxiter=500)
        t_s = sunshield_of(t_t)
    else:
        # uncoupled nodes: the telescope sits at the sink and the sunshield balances the sun alone
        t_t = params.sink_k
        t_s = (q_solar / a_s + sink4) ** 0.25
    f = two_node_flows(params, t_s, t_t)
    radiated = float(f["q_rad_sunshield_w"] + f["q_rad_telescope_w"])
    closure = abs(q_solar - radiated) / q_solar if q_solar > 0.0 else abs(radiated)
    return {"t_sunshield_k": float(t_s), "t_telescope_k": float(t_t), "closure_fraction": float(closure), "q_leak_w": float(f["q_leak_w"]), "q_solar_w": float(q_solar)}


def two_node_conductances(params: TwoNodeParams, t_sunshield_k: float, t_telescope_k: float) -> dict:
    """Linearised node conductances, time constants and the explicit-Euler stability limit at a state."""
    g_s = 4.0 * params.emissivity_sunshield * params.sigma * params.area_sunshield_m2 * t_sunshield_k**3 + params.leak_w_k
    g_t = 4.0 * params.emissivity_telescope * params.sigma * params.area_telescope_m2 * t_telescope_k**3 + params.leak_w_k
    jacobian = np.array([[-g_s / params.capacity_sunshield_j_k, params.leak_w_k / params.capacity_sunshield_j_k], [params.leak_w_k / params.capacity_telescope_j_k, -g_t / params.capacity_telescope_j_k]])
    eigen = np.linalg.eigvals(jacobian).real
    return {"jacobian_per_s": jacobian, "tau_sunshield_s": float(params.capacity_sunshield_j_k / g_s), "tau_telescope_s": float(params.capacity_telescope_j_k / g_t), "euler_limit_s": float(2.0 / np.max(np.abs(eigen)))}


@njit(cache=True)
def _euler_kernel(t_s0, t_t0, dt, steps, record_every, flux_in, a_s, a_t, sink4, leak, c_s, c_t, dense_steps, dense_every):
    rows = steps // record_every + dense_steps // dense_every + 1
    out = np.zeros((rows, 6))
    t_s, t_t, e_in, e_out, e_net, carry = t_s0, t_t0, 0.0, 0.0, 0.0, 0.0
    out[0, 1], out[0, 2] = t_s, t_t
    row = 1
    for i in range(1, steps + 1):
        q_rad_s = a_s * (t_s**4 - sink4)
        q_rad_t = a_t * (t_t**4 - sink4)
        q_leak = leak * (t_s - t_t)
        e_in += flux_in * dt
        e_out += (q_rad_s + q_rad_t) * dt
        # compensated sum of the small net power, so the ledger does not cancel two large running totals
        term = (flux_in - q_rad_s - q_rad_t) * dt - carry
        total = e_net + term
        carry = (total - e_net) - term
        e_net = total
        t_s, t_t = t_s + (flux_in - q_rad_s - q_leak) / c_s * dt, t_t + (q_leak - q_rad_t) / c_t * dt
        if i % record_every == 0 or (i <= dense_steps and i % dense_every == 0):
            out[row, 0], out[row, 1], out[row, 2], out[row, 3], out[row, 4], out[row, 5] = i * dt, t_s, t_t, e_in, e_out, e_net
            row += 1
    return out[:row]


def integrate_two_node_euler(params: TwoNodeParams, *, initial_k: tuple[float, float], dt_s: float, horizon_s: float, record_every_s: float, dense_until_s: float = 0.0, dense_record_s: float | None = None) -> dict:
    """Explicit Euler, the derivation note's integrator, with cumulative absorbed and radiated energy.

    Rows are written every `record_every_s`, and additionally every `dense_record_s` (at least every step) up to
    `dense_until_s`, so a fast transient at the start is scored on a grid that resolves it.
    """
    steps = int(round(horizon_s / dt_s))
    record_every = max(int(round(record_every_s / dt_s)), 1)
    if steps < 1 or abs(steps * dt_s - horizon_s) > 1e-9 * horizon_s:
        raise ValueError(f"horizon {horizon_s} s is not a whole number of {dt_s} s steps")
    if steps % record_every:
        raise ValueError(f"record cadence {record_every_s} s does not divide the horizon {horizon_s} s")
    if not 0.0 <= dense_until_s <= horizon_s:
        raise ValueError(f"dense window {dense_until_s} s lies outside the horizon {horizon_s} s")
    dense_steps = int(round(dense_until_s / dt_s))
    dense_every = max(int(round((dense_record_s or dt_s) / dt_s)), 1)
    steady = two_node_steady_state(params)
    # the fastest mode stiffens as the nodes warm, so the limit is the tighter of the initial and steady states
    limit = min(two_node_conductances(params, *initial_k)["euler_limit_s"], two_node_conductances(params, steady["t_sunshield_k"], steady["t_telescope_k"])["euler_limit_s"])
    if dt_s >= limit:
        raise ValueError(f"dt {dt_s} s is at or above the explicit-Euler stability limit {limit:.1f} s")
    sink4 = params.sink_k**4
    table = _euler_kernel(
        float(initial_k[0]), float(initial_k[1]), float(dt_s), steps, record_every,
        params.absorptivity_sunshield * params.solar_flux_w_m2 * params.area_sunshield_m2,
        params.emissivity_sunshield * params.sigma * params.area_sunshield_m2,
        params.emissivity_telescope * params.sigma * params.area_telescope_m2,
        sink4, params.leak_w_k, params.capacity_sunshield_j_k, params.capacity_telescope_j_k,
        dense_steps, dense_every,
    )
    return {"time_s": table[:, 0], "t_sunshield_k": table[:, 1], "t_telescope_k": table[:, 2], "energy_in_j": table[:, 3], "energy_out_j": table[:, 4], "energy_net_j": table[:, 5], "dt_s": float(dt_s), "steps": steps, "stability_limit_s": float(limit)}


def record_times(*, dt_s: float, horizon_s: float, record_every_s: float, dense_until_s: float = 0.0, dense_record_s: float | None = None) -> np.ndarray:
    """The times `integrate_two_node_euler` writes a row at for the same arguments, so a reference can be sampled there before any Euler run."""
    steps = int(round(horizon_s / dt_s))
    record_every = max(int(round(record_every_s / dt_s)), 1)
    dense_steps = int(round(dense_until_s / dt_s))
    dense_every = max(int(round((dense_record_s or dt_s) / dt_s)), 1)
    index = np.union1d(np.arange(0, steps + 1, record_every), np.arange(0, dense_steps + 1, dense_every))
    return index.astype(np.float64) * dt_s


def integrate_two_node_reference(params: TwoNodeParams, *, initial_k: tuple[float, float], horizon_s: float, sample_time_s: np.ndarray, rtol: float, atol_k: float) -> dict:
    """Stiff implicit reference (Radau) with the energy ledger carried as extra state."""
    def rhs(_t: float, y: np.ndarray) -> np.ndarray:
        f = two_node_flows(params, y[0], y[1])
        return np.array([
            (f["q_solar_w"] - f["q_rad_sunshield_w"] - f["q_leak_w"]) / params.capacity_sunshield_j_k,
            (f["q_leak_w"] - f["q_rad_telescope_w"]) / params.capacity_telescope_j_k,
            f["q_solar_w"],
            f["q_rad_sunshield_w"] + f["q_rad_telescope_w"],
            f["q_solar_w"] - f["q_rad_sunshield_w"] - f["q_rad_telescope_w"],
        ], dtype=np.float64)

    sol = solve_ivp(rhs, (0.0, float(horizon_s)), np.array([initial_k[0], initial_k[1], 0.0, 0.0, 0.0]), method="Radau", t_eval=np.asarray(sample_time_s, dtype=np.float64), rtol=rtol, atol=np.array([atol_k, atol_k, 1.0, 1.0, 1.0]))
    if not sol.success:
        raise RuntimeError(f"reference integration failed: {sol.message}")
    return {"time_s": sol.t, "t_sunshield_k": sol.y[0], "t_telescope_k": sol.y[1], "energy_in_j": sol.y[2], "energy_out_j": sol.y[3], "energy_net_j": sol.y[4], "evaluations": int(sol.nfev)}


def energy_ledger(params: TwoNodeParams, trajectory: dict) -> dict:
    """Stored-energy change against the integrated net absorbed minus radiated power, over the characteristic energy."""
    stored = params.capacity_sunshield_j_k * (trajectory["t_sunshield_k"] - trajectory["t_sunshield_k"][0]) + params.capacity_telescope_j_k * (trajectory["t_telescope_k"] - trajectory["t_telescope_k"][0])
    exchanged = trajectory["energy_net_j"]
    characteristic = characteristic_energy_j(params, trajectory)
    residual = np.abs(stored - exchanged)
    return {"stored_j": stored, "exchanged_j": exchanged, "characteristic_j": characteristic, "max_residual_fraction": float(residual.max() / characteristic)}


def characteristic_energy_j(params: TwoNodeParams, trajectory: dict) -> float:
    """Energy each node stores across the fixture, summed; the scale the G1-26 residual bar is quoted against."""
    return float(params.capacity_sunshield_j_k * np.ptp(trajectory["t_sunshield_k"]) + params.capacity_telescope_j_k * np.ptp(trajectory["t_telescope_k"]))


def trajectory_error_fraction(params: TwoNodeParams, candidate: dict, reference: dict) -> float:
    """Largest node-energy departure of a candidate from the reference at shared times, over the characteristic energy."""
    return departure_profile(params, candidate, reference)["max_fraction"]


TRAJECTORY_KEYS = ("time_s", "t_sunshield_k", "t_telescope_k", "energy_in_j", "energy_out_j", "energy_net_j")


def sample_at(trajectory: dict, time_s: np.ndarray, *, atol_s: float = 1e-6) -> dict:
    """The rows of a trajectory at exactly the given times, refusing any time it was not recorded at."""
    times = np.asarray(time_s, dtype=np.float64)
    index = np.clip(np.searchsorted(trajectory["time_s"], times), 0, len(trajectory["time_s"]) - 1)
    lower = np.clip(index - 1, 0, None)
    index = np.where(np.abs(trajectory["time_s"][lower] - times) < np.abs(trajectory["time_s"][index] - times), lower, index)
    miss = np.abs(trajectory["time_s"][index] - times) > atol_s
    if miss.any():
        raise ValueError(f"{int(miss.sum())} requested times were not recorded, first {float(times[miss][0])} s")
    return {k: np.asarray(trajectory[k])[index] for k in TRAJECTORY_KEYS if k in trajectory}


def window(trajectory: dict, until_s: float) -> dict:
    """The rows of a trajectory up to and including a time."""
    keep = np.asarray(trajectory["time_s"]) <= until_s + 1e-6
    return {k: np.asarray(trajectory[k])[keep] for k in TRAJECTORY_KEYS if k in trajectory}


def departure_profile(params: TwoNodeParams, candidate: dict, reference: dict, *, characteristic_j: float | None = None) -> dict:
    """Node-energy departure of a candidate from the reference at every shared time, over a characteristic energy (the reference's own by default)."""
    if len(candidate["time_s"]) != len(reference["time_s"]) or not np.allclose(candidate["time_s"], reference["time_s"], rtol=0.0, atol=1e-6):
        raise ValueError("candidate and reference are not sampled at the same times")
    scale = characteristic_energy_j(params, reference) if characteristic_j is None else float(characteristic_j)
    departure = params.capacity_sunshield_j_k * np.abs(candidate["t_sunshield_k"] - reference["t_sunshield_k"]) + params.capacity_telescope_j_k * np.abs(candidate["t_telescope_k"] - reference["t_telescope_k"])
    fraction = departure / scale
    peak = int(np.argmax(fraction))
    return {"time_s": np.asarray(candidate["time_s"]), "fraction": fraction, "max_fraction": float(fraction[peak]), "peak_time_s": float(candidate["time_s"][peak]), "characteristic_j": scale}


def exchange_residual_fraction(params: TwoNodeParams, candidate: dict, reference: dict, *, characteristic_j: float | None = None) -> float:
    """Energy a candidate stores against the net exchange the reference integrates continuously, at shared times, over a characteristic energy.

    For explicit Euler the candidate's own ledger is an algebraic identity (the leak cancels between the two node
    updates), so it measures roundoff only; this residual sees the truncation error.
    """
    if len(candidate["time_s"]) != len(reference["time_s"]) or not np.allclose(candidate["time_s"], reference["time_s"], rtol=0.0, atol=1e-6):
        raise ValueError("candidate and reference are not sampled at the same times")
    stored = params.capacity_sunshield_j_k * (candidate["t_sunshield_k"] - candidate["t_sunshield_k"][0]) + params.capacity_telescope_j_k * (candidate["t_telescope_k"] - candidate["t_telescope_k"][0])
    scale = characteristic_energy_j(params, reference) if characteristic_j is None else float(characteristic_j)
    return float(np.max(np.abs(stored - reference["energy_net_j"])) / scale)


def scoring_grid_check(params: TwoNodeParams, *, dense_record_s: float, long_record_s: float, resolve_fraction: float) -> dict:
    """Refuse a scoring cadence too coarse to see a node's response: the dense window against the sunshield time constant, the long cadence against the telescope's."""
    steady = two_node_steady_state(params)
    cond = two_node_conductances(params, steady["t_sunshield_k"], steady["t_telescope_k"])
    limits = {"dense_limit_s": resolve_fraction * cond["tau_sunshield_s"], "long_limit_s": resolve_fraction * cond["tau_telescope_s"]}
    if dense_record_s > limits["dense_limit_s"]:
        raise ValueError(f"dense scoring cadence {dense_record_s} s is coarser than {resolve_fraction} of the sunshield time constant ({limits['dense_limit_s']:.2f} s), so the transient would go unseen")
    if long_record_s > limits["long_limit_s"]:
        raise ValueError(f"long scoring cadence {long_record_s} s is coarser than {resolve_fraction} of the telescope time constant ({limits['long_limit_s']:.0f} s)")
    return {**limits, "tau_sunshield_s": cond["tau_sunshield_s"], "tau_telescope_s": cond["tau_telescope_s"], "dense_record_s": float(dense_record_s), "long_record_s": float(long_record_s), "resolve_fraction": float(resolve_fraction)}


def radiative_cooling_closed_form(*, initial_k: float, emissivity: float, area_m2: float, capacity_j_k: float, time_s: np.ndarray, sigma: float = STEFAN_BOLTZMANN_W_M2_K4) -> np.ndarray:
    """Exact cooling of one isolated node radiating to a 0 K sink: T = T0 / (1 + 3 e sigma A T0^3 t / C)^(1/3)."""
    rate = 3.0 * emissivity * sigma * area_m2 * initial_k**3 / capacity_j_k
    return initial_k / np.cbrt(1.0 + rate * np.asarray(time_s, dtype=np.float64))


def linear_response(params: TwoNodeParams, *, equilibrium_k: tuple[float, float], offset_k: tuple[float, float], time_s: np.ndarray) -> np.ndarray:
    """Exact small-signal response about equilibrium through the Jacobian's eigen-decomposition; rows are times."""
    jac = two_node_conductances(params, *equilibrium_k)["jacobian_per_s"]
    values, vectors = np.linalg.eig(jac)
    coeffs = np.linalg.solve(vectors, np.asarray(offset_k, dtype=np.float64))
    modes = np.exp(np.outer(np.asarray(time_s, dtype=np.float64), values)) * coeffs
    return (modes @ vectors.T).real + np.asarray(equilibrium_k, dtype=np.float64)
