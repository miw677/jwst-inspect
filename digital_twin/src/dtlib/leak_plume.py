"""Cold-gas leak physics: the body force and torque of a leak on the inspector rigid body, integrated on the GPU in NVIDIA Warp, and SPARTA DSMC decks for a free jet from a sonic orifice into vacuum with the Ashkenas-Sherman far-field relations it is verified against. Gas, rates and geometry are arguments; nothing here names a target, a component or a gas."""
from __future__ import annotations

import hashlib
import json
import math
import os
import shutil
import subprocess
import time
from pathlib import Path

import numpy as np
import pandas as pd
import warp as wp
import yaml
from scipy import constants
from scipy.special import erf

K_B = constants.k
G0 = constants.g


def knob(name, default):
    """One environment knob with its documented default."""
    return os.environ.get(name, default)


def leak_knobs(run_mode):
    """Knobs of the leak dynamics and the jet runs, read from the environment with their documented defaults."""
    test = run_mode == "test"
    return {
        "force_tol": float(knob("DT_GATE_LEAK_FORCE_TOL", "0.20")),  # flight force from its mass rate; the flight force is approximate and its rate was itself derived from an assumed exit speed
        "record_every": int(knob("DT_LEAK_RECORD_EVERY", "100")),  # integrator steps per recorded state
        "horizon_scale": float(knob("DT_LEAK_HORIZON_SCALE", "1.0")),  # multiple of the encounter approach leg integrated
        "diameters_mm": [float(v) for v in knob("DT_LEAK_ORIFICE_MM", "4" if test else "1:4").split(":")],  # bracket, the orifice diameter is unsourced; 0.25 mm is estimated, not run (D-apmc5-378)
        "lx_d": float(knob("DT_LEAK_DOMAIN_LX_D", "40")),  # jet domain length in orifice diameters
        "ly_d": float(knob("DT_LEAK_DOMAIN_LY_D", "30")),  # jet domain radius in orifice diameters
        "cells_per_d": int(knob("DT_LEAK_BASE_CELLS_PER_D", "4")),  # base grid cells per orifice diameter
        "kn_cell": float(knob("DT_LEAK_CELL_KN", "2")),  # refine a cell while its mean free path is below this many cell sizes
        "max_levels": int(knob("DT_LEAK_MAX_REFINE", "6")),  # refinement levels allowed below the base grid
        "dt_frac": float(knob("DT_LEAK_DT_FRAC", "0.3")),  # time step times the limiting speed over the finest cell
        "particles": float(knob("DT_LEAK_PARTICLES", "3e5" if test else "3e6")),  # target simulated particles in the domain
        "settle_coarse": float(knob("DT_LEAK_SETTLE_COARSE_TRANSITS", "1" if test else "2")),  # base-grid fill, in domain transits at the limiting speed
        "adapt_d_transits": float(knob("DT_LEAK_ADAPT_D_TRANSITS", "20")),  # sampling before each refinement, in orifice-diameter transits at the sonic speed
        "settle": float(knob("DT_LEAK_SETTLE_TRANSITS", "1" if test else "2")),  # settling on the final grid, in domain transits
        "sample": float(knob("DT_LEAK_SAMPLE_TRANSITS", "1" if test else "4")),  # sampling window, in domain transits
        "sample_every": int(knob("DT_LEAK_SAMPLE_EVERY", "2")),  # steps between grid samples
        "stats_every": int(knob("DT_LEAK_STATS_EVERY", "200")),  # steps between SPARTA status lines
        "vremax_every": int(knob("DT_LEAK_VREMAX_EVERY", "100")),  # steps between resets of the collision-pair maximum
        "wall_accommodation": float(knob("DT_LEAK_WALL_ACCOMMODATION", "1.0")),
        "plate_edge_offset": float(knob("DT_LEAK_PLATE_EDGE_OFFSET", "0.01")),  # plate edge above the orifice radius in finest cells, numerical only  # diffuse fraction of the plate around the orifice, held at the stagnation temperature
        "stall_s": float(knob("DT_LEAK_STALL_S", "600")),  # stall window on the SPARTA log
        "poll_s": float(knob("DT_LEAK_POLL_S", "10")),  # log poll cadence
        "fit_r_min_d": float(knob("DT_LEAK_FIT_RMIN_D", "6")),  # inner radius of the far-field comparison, in diameters from the source point
        "fit_r_max_frac": float(knob("DT_LEAK_FIT_RMAX_FRAC", "0.8")),  # outer radius over the domain length
        "axis_deg": float(knob("DT_LEAK_AXIS_DEG", "10")),  # half-angle of the near-axis cone for the centerline comparison
        "angle_max_deg": float(knob("DT_LEAK_ANGLE_MAX_DEG", "60")),  # largest polar angle compared with the angular law
        "angle_bins": int(knob("DT_LEAK_ANGLE_BINS", "12")),
        "radial_bins": int(knob("DT_LEAK_RADIAL_BINS", "12")),
        "control_x_d": [float(v) for v in knob("DT_LEAK_CONTROL_X_D", "10:20:30").split(":")],  # control-box lengths in diameters
        "control_r_d": [float(v) for v in knob("DT_LEAK_CONTROL_R_D", "10:20:25").split(":")],  # control-box radii in diameters
        "density_tol": float(knob("DT_GATE_JET_DENSITY_TOL", "0.10")),  # DSMC against the relation: its own 3 percent plus sampling and finite Knudsen number
        "slope_tol": float(knob("DT_GATE_JET_SLOPE_TOL", "0.05")),  # far-field decay exponent against -2
        "mass_tol": float(knob("DT_GATE_JET_MASS_TOL", "0.02")),  # mass flow through control surfaces against the domain exits
        "los_samples": int(knob("DT_LEAK_LOS_SAMPLES", "20001")),  # points along each inspector line of sight
        "discharge_iter": int(knob("DT_LEAK_DISCHARGE_ITER", "60")),  # fixed-point iterations of the discharge bracket; the residual is reported
    }


# Gas properties


def gas_record(species_values, vss_values, species_id):
    """A DSMC gas from the species-file and VSS-file values of one species, in file column order."""
    molwt, molmass, rot_dof, rot_rel, vib_dof, vib_rel, vib_temp, weight, charge = species_values
    diameter, omega, tref, alpha = vss_values
    zeta = 3 + int(rot_dof)  # vibration frozen, see frozen_vibration
    return {"species": species_id, "molwt_amu": molwt, "mass_kg": molmass, "rot_dof": int(rot_dof), "rot_rel": rot_rel, "vib_dof": int(vib_dof), "vib_rel": vib_rel,
            "vib_temp_k": vib_temp, "weight": weight, "charge": charge, "vss_diameter_m": diameter, "vss_omega": omega, "vss_tref_k": tref, "vss_alpha": alpha,
            "gamma": (zeta + 2) / zeta}


def frozen_vibration(gas, t0_k):
    """Ratio of the stagnation temperature to the vibrational temperature; vibration is frozen when this is small."""
    return t0_k / gas["vib_temp_k"]


def ideal_sonic(gamma, mass_kg, t0_k):
    """Stagnation sound speed, sonic temperature and sonic speed of an ideal gas."""
    t_star = 2.0 * t0_k / (gamma + 1.0)
    return {"a0": math.sqrt(gamma * K_B * t0_k / mass_kg), "t_star": t_star, "u_star": math.sqrt(gamma * K_B * t_star / mass_kg)}


def sonic_from_sound_speed(a0, gamma):
    """Sonic speed from a measured stagnation sound speed and specific heat ratio, with the ideal-gas isentropic relation."""
    return a0 * math.sqrt(2.0 / (gamma + 1.0))


def exhaust_speeds(u_star, gamma, isp_s=None):
    """Effective exhaust speeds of a leak: momentum only at the sonic speed, a choked orifice with its pressure thrust, and an optional nominal specific impulse."""
    out = {"sonic_momentum": u_star, "choked_orifice": u_star * (1.0 + 1.0 / gamma)}
    if isp_s is not None:
        out["nominal_isp"] = isp_s * G0
    return out


def flight_force_check(mass_rate_kg_s, force_n, vapour_rows):
    """Force predicted from a flight leak's mass rate under each exhaust condition, per stagnation state, against the flight force."""
    rows = []
    for v in vapour_rows:
        gamma = v["cp"] / v["cv"]
        u_star = sonic_from_sound_speed(v["a0"], gamma)
        for condition, c in exhaust_speeds(u_star, gamma).items():
            rows.append({"t0_k": v["t_k"], "p0_mpa": v["p_mpa"], "gamma": gamma, "a0_m_s": v["a0"], "u_star_m_s": u_star, "condition": condition, "exhaust_m_s": c,
                         "force_n": mass_rate_kg_s * c, "ratio": mass_rate_kg_s * c / force_n, "implied_rate_kg_s": force_n / c})
    return pd.DataFrame(rows)


# Inspector rigid body


def load_inspector(spec_path):
    """Mass, centre of mass, inertia and thruster table of the published inspector specification."""
    spec = yaml.safe_load(Path(spec_path).read_text())
    thrusters = pd.DataFrame([{"name": t["name"], "px": t["position_body_m"][0], "py": t["position_body_m"][1], "pz": t["position_body_m"][2],
                               "ex": t["exhaust_direction_body"][0], "ey": t["exhaust_direction_body"][1], "ez": t["exhaust_direction_body"][2],
                               "max_thrust_n": t["maximum_thrust_n"]} for t in spec["actuators"]["thrusters"]])
    return {"mass_kg": float(spec["mass"]["initial_wet_kg"]), "com_m": np.array(spec["mass"]["center_of_mass_wet_body_m"], dtype=np.float64),
            "inertia": np.array(spec["mass"]["inertia_wet_com_body_kg_m2"], dtype=np.float64), "thrusters": thrusters,
            "isp_s": float(spec["actuators"]["cold_gas"]["specific_impulse_s"]), "cameras": spec["camera"]["mounts"] if "mounts" in spec["camera"] else None,
            "sha256": hashlib.sha256(Path(spec_path).read_bytes()).hexdigest(), "spec": spec}


def leak_wrench(inspector, thruster, mass_rate_kg_s, exhaust_m_s):
    """Body-frame force and torque about the centre of mass of a leak exhausting along a thruster's exhaust axis."""
    e = np.array([thruster.ex, thruster.ey, thruster.ez], dtype=np.float64)
    e /= np.linalg.norm(e)
    force = -mass_rate_kg_s * exhaust_m_s * e
    arm = np.array([thruster.px, thruster.py, thruster.pz]) - inspector["com_m"]
    return force, np.cross(arm, force)


@wp.func
def _omega_dot(w: wp.vec3d, tau: wp.vec3d, inertia: wp.mat33d, inertia_inv: wp.mat33d):
    return inertia_inv * (tau - wp.cross(w, inertia * w))


@wp.func
def _q_dot(q: wp.quatd, w: wp.vec3d):
    return wp.mul(q, wp.quatd(w[0], w[1], w[2], wp.float64(0.0))) * wp.float64(0.5)


@wp.kernel
def _rigid_body_rk4(force: wp.array(dtype=wp.vec3d), torque: wp.array(dtype=wp.vec3d), mass0: wp.array(dtype=wp.float64), mdot: wp.array(dtype=wp.float64),
                    inertia: wp.mat33d, inertia_inv: wp.mat33d, dt: wp.float64, nsteps: int, every: int,
                    angle: wp.array2d(dtype=wp.float64), rate: wp.array2d(dtype=wp.float64), dist: wp.array2d(dtype=wp.float64),
                    speed: wp.array2d(dtype=wp.float64), momentum: wp.array2d(dtype=wp.float64)):
    i = wp.tid()
    half = wp.float64(0.5)
    sixth = dt / wp.float64(6.0)
    two = wp.float64(2.0)
    q = wp.quatd(wp.float64(0.0), wp.float64(0.0), wp.float64(0.0), wp.float64(1.0))
    w = wp.vec3d(wp.float64(0.0), wp.float64(0.0), wp.float64(0.0))
    r = wp.vec3d(wp.float64(0.0), wp.float64(0.0), wp.float64(0.0))
    v = wp.vec3d(wp.float64(0.0), wp.float64(0.0), wp.float64(0.0))
    m = mass0[i]
    f = force[i]
    tau = torque[i]
    md = mdot[i]
    for k in range(nsteps):
        k1w = _omega_dot(w, tau, inertia, inertia_inv)
        k1q = _q_dot(q, w)
        k1v = wp.quat_rotate(q, f) / m
        k1r = v
        w2 = w + k1w * (half * dt)
        q2 = q + k1q * (half * dt)
        m2 = m - md * half * dt
        k2w = _omega_dot(w2, tau, inertia, inertia_inv)
        k2q = _q_dot(q2, w2)
        k2v = wp.quat_rotate(wp.normalize(q2), f) / m2
        k2r = v + k1v * (half * dt)
        w3 = w + k2w * (half * dt)
        q3 = q + k2q * (half * dt)
        k3w = _omega_dot(w3, tau, inertia, inertia_inv)
        k3q = _q_dot(q3, w3)
        k3v = wp.quat_rotate(wp.normalize(q3), f) / m2
        k3r = v + k2v * (half * dt)
        w4 = w + k3w * dt
        q4 = q + k3q * dt
        m4 = m - md * dt
        k4w = _omega_dot(w4, tau, inertia, inertia_inv)
        k4q = _q_dot(q4, w4)
        k4v = wp.quat_rotate(wp.normalize(q4), f) / m4
        k4r = v + k3v * dt
        w = w + (k1w + k2w * two + k3w * two + k4w) * sixth
        q = wp.normalize(q + (k1q + k2q * two + k3q * two + k4q) * sixth)
        r = r + (k1r + k2r * two + k3r * two + k4r) * sixth
        v = v + (k1v + k2v * two + k3v * two + k4v) * sixth
        m = m4
        if (k + 1) % every == 0:
            j = (k + 1) / every - 1
            qv = wp.vec3d(q[0], q[1], q[2])
            angle[i, j] = two * wp.atan2(wp.length(qv), wp.abs(q[3]))
            rate[i, j] = wp.length(w)
            dist[i, j] = wp.length(r)
            speed[i, j] = wp.length(v)
            momentum[i, j] = wp.length(inertia * w)


def integrate_leaks(inspector, wrenches, mass_rates, horizon_s, dt_s, every, device="cuda:0"):
    """Free rigid-body response of the inspector to each constant body-frame leak wrench over the horizon, one GPU thread per case, RK4 at the encounter step."""
    n = len(wrenches)
    nsteps = int(math.ceil(horizon_s / dt_s))
    nrec = nsteps // every
    inertia = inspector["inertia"]
    f = wp.array(np.array([w[0] for w in wrenches]), dtype=wp.vec3d, device=device)
    tq = wp.array(np.array([w[1] for w in wrenches]), dtype=wp.vec3d, device=device)
    m0 = wp.array(np.full(n, inspector["mass_kg"]), dtype=wp.float64, device=device)
    md = wp.array(np.asarray(mass_rates, dtype=np.float64), dtype=wp.float64, device=device)
    outs = [wp.zeros((n, nrec), dtype=wp.float64, device=device) for _ in range(5)]
    started = time.perf_counter()
    wp.launch(_rigid_body_rk4, dim=n, inputs=[f, tq, m0, md, wp.mat33d(*inertia.ravel()), wp.mat33d(*np.linalg.inv(inertia).ravel()), wp.float64(dt_s), nsteps, every], outputs=outs, device=device)
    wp.synchronize_device(device)
    elapsed = time.perf_counter() - started
    t = np.arange(1, nrec + 1) * every * dt_s
    names = ("angle_rad", "rate_rad_s", "distance_m", "speed_m_s", "momentum_n_m_s")
    return t, {k: o.numpy() for k, o in zip(names, outs, strict=True)}, {"cases": n, "steps": nsteps, "records": nrec, "elapsed_s": elapsed, "case_steps_per_s": n * nsteps / elapsed}


def first_crossing(t, series, limit):
    """First recorded time a series exceeds a limit, NaN if it never does."""
    hit = np.nonzero(series > limit)[0]
    return float(t[hit[0]]) if len(hit) else float("nan")


# Free-jet far field (Ashkenas and Sherman 1965, Eq. 1 and Eq. 3 with Table 1)


def as_constants(table1_values):
    """Named Table 1 constants from the matched row: x0/D, x0'/D, A, C, x_min/D and phi."""
    x0, x0p, a, c, xmin, phi = table1_values
    return {"x0_d": x0, "x0p_d": x0p, "A": a, "C": c, "xmin_d": xmin, "phi": phi}


def as_mach(x_d, k, gamma):
    """Centerline Mach number at x/D from the orifice, Eq. 1."""
    z = k["A"] * np.power(np.maximum(np.asarray(x_d, dtype=np.float64) - k["x0_d"], 1e-12), gamma - 1.0)
    return z - 0.5 * (gamma + 1.0) / (gamma - 1.0) / z


def isentropic_density(mach, gamma):
    """Density over stagnation density at a Mach number."""
    return np.power(1.0 + 0.5 * (gamma - 1.0) * np.asarray(mach) ** 2, -1.0 / (gamma - 1.0))


def stagnation_density(mass_rate, d_m, u_star, gamma):
    """Stagnation density that passes the mass rate through a uniform sonic plane of diameter d."""
    rho_ratio = (2.0 / (gamma + 1.0)) ** (1.0 / (gamma - 1.0))
    return mass_rate / (0.25 * math.pi * d_m**2 * u_star * rho_ratio)


def as_density(x, r, d_m, rho0, k, gamma):
    """Far-field density at axial x and radius r from the orifice: Eq. 1 along the axis at the same distance from the source point, times the Eq. 3 angular law."""
    xs = np.asarray(x, dtype=np.float64) - k["x0_d"] * d_m
    big_r = np.hypot(xs, r)
    theta = np.arctan2(r, xs)
    axis = rho0 * isentropic_density(as_mach(big_r / d_m + k["x0_d"], k, gamma), gamma)
    return np.where(theta < k["phi"], axis * np.cos(0.5 * np.pi * theta / k["phi"]) ** 2, 0.0)


# SPARTA jet case and deck


def bird_flux_factor(t_k, u_m_s, mass_kg):
    """Number flux per unit density of a drifting Maxwellian through a plane normal to its drift (Bird 1994 eq. 4.22), the rate SPARTA's face emission uses."""
    beta = math.sqrt(mass_kg / (2.0 * K_B * t_k))
    s = u_m_s * beta
    return (math.exp(-s * s) + math.sqrt(math.pi) * s * (1.0 + erf(s))) / (2.0 * math.sqrt(math.pi) * beta)


def vss_mean_free_path(gas, n_m3, t_k):
    """Variable-soft-sphere mean free path at a number density and temperature, the form SPARTA's lambda/grid uses."""
    return 1.0 / (math.sqrt(2.0) * math.pi * gas["vss_diameter_m"] ** 2 * n_m3 * (gas["vss_tref_k"] / t_k) ** (gas["vss_omega"] - 0.5))


def jet_case(gas, mass_rate, t0_k, d_m, knobs, seed):
    """Every derived number of one jet run: sonic emission state, stagnation state, Knudsen number, domain, grid levels, time steps, particle weight and stage lengths."""
    gamma, m = gas["gamma"], gas["mass_kg"]
    son = ideal_sonic(gamma, m, t0_k)
    area = 0.25 * math.pi * d_m**2
    phi_flux = bird_flux_factor(son["t_star"], son["u_star"], m)
    n_emit = mass_rate / (m * area * phi_flux)
    n_star = mass_rate / (m * area * son["u_star"])
    p0 = n_star * K_B * son["t_star"] * ((gamma + 1.0) / 2.0) ** (gamma / (gamma - 1.0))
    lam = vss_mean_free_path(gas, n_star, son["t_star"])
    u_lim = math.sqrt(2.0 * gamma / (gamma - 1.0) * K_B * t0_k / m)
    lx, ly = knobs["lx_d"] * d_m, knobs["ly_d"] * d_m
    nx, ny = int(round(knobs["lx_d"] * knobs["cells_per_d"])), int(round(knobs["ly_d"] * knobs["cells_per_d"]))
    base = d_m / knobs["cells_per_d"]
    levels = int(min(max(math.ceil(math.log2(base * knobs["kn_cell"] / lam)), 0), knobs["max_levels"]))
    dts = [knobs["dt_frac"] * base / 2**k / u_lim for k in range(levels + 1)]
    transit = lx / u_lim
    fnum = mass_rate / m * transit / knobs["particles"]
    tau_star = lam / math.sqrt(8.0 * K_B * son["t_star"] / (math.pi * m))
    finest = base / 2**levels
    orifice_cell_particles = n_star * 2.0 * math.pi * (0.25 * d_m) * finest**2 / fnum
    steps = {"settle_coarse": int(math.ceil(knobs["settle_coarse"] * transit / dts[0])),
             "adapt": [int(math.ceil(knobs["adapt_d_transits"] * d_m / son["u_star"] / dts[k])) for k in range(levels)],
             "settle": int(math.ceil(knobs["settle"] * transit / dts[-1]))}
    sample = int(math.ceil(knobs["sample"] * transit / dts[-1]))
    steps["sample"] = sample - sample % knobs["sample_every"] + knobs["sample_every"]
    return {"species": gas["species"], "mass_rate_kg_s": mass_rate, "t0_k": t0_k, "d_m": d_m, "gamma": gamma, "t_star_k": son["t_star"], "u_star_m_s": son["u_star"],
            "a0_m_s": son["a0"], "u_lim_m_s": u_lim, "flux_factor_m_s": phi_flux, "n_emit_m3": n_emit, "n_star_m3": n_star, "p0_pa": p0, "lambda_star_m": lam,
            "kn_star": lam / d_m, "tau_star_s": tau_star, "lx_m": lx, "ly_m": ly, "nx": nx, "ny": ny, "base_cell_m": base, "levels": levels, "finest_cell_m": finest,
            "dts_s": dts, "dt_over_tau": dts[-1] / tau_star, "transit_s": transit, "fnum": fnum, "orifice_cell_particles": orifice_cell_particles,
            "expected_emit_kg_s": n_emit * m * area * phi_flux, "steps": steps, "seed": int(seed), "frozen_vibration_ratio": frozen_vibration(gas, t0_k),
            "vremax_every": knobs["vremax_every"], "stats_every": knobs["stats_every"], "sample_every": knobs["sample_every"], "kn_cell": knobs["kn_cell"],
            "plate_m": base, "plate_edge_offset_m": knobs["plate_edge_offset"] * finest, "wall_t_k": t0_k, "wall_accommodation": knobs["wall_accommodation"]}


def ideal_reduced_rate(gamma):
    """Reduced flow rate of an ideal sonic orifice (discharge coefficient A = 1 in Sharipov and Seleznev 1998 Eq. 4.29)."""
    return math.sqrt(2.0 * math.pi * gamma) * (2.0 / (gamma + 1.0)) ** ((gamma + 1.0) / (2.0 * (gamma - 1.0)))


def eq414_rate(delta, eq414):
    """Reduced orifice flow rate at a large pressure drop, Sharipov and Seleznev 1998 Eq. 4.14, from its matched numerator and denominator constants."""
    c1, c2, c3, c4 = eq414
    return 1.0 + (c1 + c2 / math.sqrt(delta)) / (1.0 + c3 / delta + c4 / delta**2)


def discharge_bracket(case, mass_kg, mu_pa_s, liepmann_g, eq414, eq414_delta_max, iterations):
    """Reservoir pressure and throat Knudsen number that carry a jet case's imposed sonic mass rate under Liepmann's hydrodynamic discharge and under Eq. 4.14, by fixed-point iteration on the rarefaction parameter."""
    g, a, p0 = case["gamma"], 0.5 * case["d_m"], case["p0_pa"]
    v0 = math.sqrt(2.0 * K_B * case["t0_k"] / mass_kg)
    g_imp = ideal_reduced_rate(g)

    def delta(p):
        return a * p / (mu_pa_s * v0)

    rows = [{"d_m": case["d_m"], "relation": "imposed ideal sonic", "reduced_rate": g_imp, "delta": delta(p0), "p0_pa": p0, "p0_ratio": 1.0, "kn_star": case["kn_star"],
             "eq414_in_range": delta(p0) < eq414_delta_max, "residual": 0.0}]
    for name, rate in (("Liepmann Table 28", lambda d: liepmann_g), ("Eq. 4.14", lambda d: eq414_rate(d, eq414))):
        p, prev = p0, p0
        for _ in range(iterations):
            prev, p = p, p0 * g_imp / rate(delta(p))
        rows.append({"d_m": case["d_m"], "relation": name, "reduced_rate": rate(delta(p)), "delta": delta(p), "p0_pa": p, "p0_ratio": p / p0, "kn_star": case["kn_star"] * p0 / p,
                     "eq414_in_range": delta(p) < eq414_delta_max, "residual": abs(p - prev) / p})
    return rows


def stage_costs(log_path, case):
    """Steps, loop seconds, seconds per step, particles and the per-step collision probability at the throat (time step over the sonic collision time) of every run stage in a SPARTA jet log."""
    lines = Path(log_path).read_text().splitlines()
    loops = [(float(line.split()[3]), int(line.split()[-2])) for line in lines if line.startswith("Loop time of")]
    s = case["steps"]
    kinds = ["settle_coarse"] + [f"adapt_{k}" for k in range(1, len(s["adapt"]) + 1)] + ["settle", "sample"]
    steps = [s["settle_coarse"], *s["adapt"], s["settle"], s["sample"]]
    level = [0, *range(len(s["adapt"])), case["levels"], case["levels"]]
    if len(loops) < len(steps):
        raise ValueError(f"{log_path} has {len(loops)} completed runs, the deck has {len(steps)} stages")
    rows = [{"d_m": case["d_m"], "stage": kind, "level": lv, "steps": n, "loop_s": t, "s_per_step": t / n, "particles": p, "load": case["dts_s"][lv] / case["tau_star_s"]}
            for kind, n, lv, (t, p) in zip(kinds, steps, level, loops, strict=False)]
    return pd.DataFrame(rows)


def estimate_stage_costs(target, reference):
    """Seconds per stage of a jet case not run, from measured stage costs two ways: level-matched (each stage costs per step what the measured stages on the same grid level cost, the deepest measured level standing in for deeper ones) and load-matched (seconds per step interpolated, and extrapolated, log-linearly in the per-step throat collision probability)."""
    ref = reference.copy()
    settle = ref[ref.stage == "settle"]
    sample_overhead = float((ref[ref.stage == "sample"].s_per_step.to_numpy() / settle.s_per_step.to_numpy()).mean())
    fit_rows = ref[ref.stage != "sample"]
    slope, icpt = np.polyfit(np.log(fit_rows.load), np.log(fit_rows.s_per_step), 1)
    s = target["steps"]
    kinds = ["settle_coarse"] + [f"adapt_{k}" for k in range(1, len(s["adapt"]) + 1)] + ["settle", "sample"]
    steps = [s["settle_coarse"], *s["adapt"], s["settle"], s["sample"]]
    level = [0, *range(len(s["adapt"])), target["levels"], target["levels"]]
    rows = []
    for kind, n, lv in zip(kinds, steps, level, strict=True):
        load = target["dts_s"][lv] / target["tau_star_s"]
        overhead = sample_overhead if kind == "sample" else 1.0
        level_s = float(fit_rows[fit_rows.level == min(lv, int(fit_rows.level.max()))].s_per_step.median()) * overhead
        load_s = float(np.exp(icpt + slope * np.log(load))) * overhead
        rows.append({"d_m": target["d_m"], "stage": kind, "level": lv, "steps": n, "load": load, "extrapolated": not (fit_rows.load.min() <= load <= fit_rows.load.max()),
                     "level_matched_s": level_s * n, "load_matched_s": load_s * n})
    return pd.DataFrame(rows), {"slope": float(slope), "intercept": float(icpt), "sample_overhead": sample_overhead, "load_range": [float(fit_rows.load.min()), float(fit_rows.load.max())]}


def _num(value):
    """Shortest exact text of a number for a SPARTA input line."""
    return repr(float(value))


def species_files(gas):
    """Text of the SPARTA species and VSS files for one species, written from its matched values."""
    sp = f"{gas['species']} {_num(gas['molwt_amu'])} {_num(gas['mass_kg'])} {gas['rot_dof']} {_num(gas['rot_rel'])} {gas['vib_dof']} {_num(gas['vib_rel'])} {_num(gas['vib_temp_k'])} {_num(gas['weight'])} {_num(gas['charge'])}\n"
    vss = f"{gas['species']} {_num(gas['vss_diameter_m'])} {_num(gas['vss_omega'])} {_num(gas['vss_tref_k'])} {_num(gas['vss_alpha'])}\n"
    return sp, vss


def deck_text(case):
    """SPARTA input for one jet case: an axisymmetric box whose inlet face is closed by a diffuse plate except for the orifice, sonic emission through the orifice, Knudsen-driven grid refinement in stages, then a sampled window."""
    c, s, sp = case, case["steps"], case["species"]
    lines = ["# free jet from a sonic orifice into vacuum, written by dtlib.leak_plume.deck_text from case.json beside it",
             f"seed {c['seed']}", "dimension 2", "global gridcut 0.0", "boundary o ao p",
             f"create_box 0.0 {_num(c['lx_m'])} 0.0 {_num(c['ly_m'])} -0.5 0.5", f"create_grid {c['nx']} {c['ny']} 1", "balance_grid rcb cell",
             f"species species.txt {sp}", f"mixture jet {sp} nrho {_num(c['n_emit_m3'])} vstream {_num(c['u_star_m_s'])} 0.0 0.0 temp {_num(c['t_star_k'])} trot {_num(c['t_star_k'])} tvib {_num(c['t_star_k'])}",
             f"global fnum {_num(c['fnum'])}", "collide vss jet vss.txt", f"collide_modify vremax {c['vremax_every']} yes vibrate no rotate smooth",
             "read_surf plate.txt clip", f"surf_collide wall diffuse {_num(c['wall_t_k'])} {_num(c['wall_accommodation'])}", "surf_modify all collide wall",
             "fix in emit/face jet xlo",
             f"stats {c['stats_every']}", "stats_style step elapsed cpu np ncoll nattempt nexit ngrid maxlevel",
             f"timestep {_num(c['dts_s'][0])}", f"run {s['settle_coarse']}"]
    for k, n in enumerate(s["adapt"], start=1):
        lines += ["reset_timestep 0", f"compute gA{k} grid all jet n nrho", f"compute tA{k} thermal/grid all jet temp press",
                  f"fix aA{k} ave/grid all 1 {n} {n} c_gA{k}[2] c_tA{k}[1]", f"compute lA{k} lambda/grid f_aA{k}[1] f_aA{k}[2] knall",
                  f"run {n}", f"adapt_grid all refine value c_lA{k} {_num(c['kn_cell'])} {_num(c['kn_cell'])} thresh less more maxlevel {k + 1} cells 2 2 1",
                  f"unfix aA{k}", f"uncompute lA{k}", f"uncompute tA{k}", f"uncompute gA{k}", f"timestep {_num(c['dts_s'][k])}"]
    ev = c["sample_every"]
    lines += [f"run {s['settle']}", "reset_timestep 0",
              "compute g grid all jet n nrho massrho u v pxrho pyrho trot", "compute t thermal/grid all jet temp press",
              f"fix ave ave/grid all {ev} {s['sample'] // ev} {s['sample']} c_g[*] c_t[1]",
              "stats_style step elapsed cpu np npave nexit nexitave ncoll nattempt ngrid maxlevel",
              f"run {s['sample']}", f"dump g grid all {s['sample']} grid.txt id xlo ylo xhi yhi f_ave[*]", "run 0"]
    return "\n".join(lines) + "\n"


def plate_text(case):
    """Surface file of the plate around the orifice: a clockwise rectangle, so its normals face the flow, from the orifice edge to beyond the box and one base cell thick, clipped to the box by read_surf."""
    r_o, t, ly = 0.5 * case["d_m"], case["plate_m"], case["ly_m"]
    # the edge sits a small fraction of a cell above the orifice radius: on the radius itself SPARTA marks the outer orifice cell's corner inside and skips that cell's emission
    edge = r_o + case["plate_edge_offset_m"]
    pts = [(-t, edge), (-t, ly + t), (t, ly + t), (t, edge)]
    body = "\n".join(f"{i} {_num(x)} {_num(y)}" for i, (x, y) in enumerate(pts, start=1))
    return f"plate around the orifice, written by dtlib.leak_plume.plate_text\n\n4 points\n4 lines\n\nPoints\n\n{body}\n\nLines\n\n1 1 2\n2 2 3\n3 3 4\n4 4 1\n"


def write_deck(case, gas, out_dir):
    """Write the deck, the plate, the species files and the case record into a run directory and return the deck path."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    (out / "plate.txt").write_text(plate_text(case))
    sp, vss = species_files(gas)
    (out / "species.txt").write_text(sp)
    (out / "vss.txt").write_text(vss)
    (out / "case.json").write_text(json.dumps(case, indent=2))
    deck = out / "in.jet"
    deck.write_text(deck_text(case))
    return deck


def sparta_command(binary, deck):
    """Command line of the Kokkos CUDA SPARTA binary on one GPU."""
    # SPARTA block-buffers its screen when redirected, so the stall monitor would see no output for thousands of live steps
    line_buffer = ["stdbuf", "-oL"] if knob("DT_SPARTA_LINE_BUFFER", "1") == "1" and shutil.which("stdbuf") else []
    return [*line_buffer, str(binary), "-k", "on", "g", "1", "-sf", "kk", "-in", deck.name, "-log", "log.sparta"]


def run_sparta(binary, deck, stall_s, poll_s, echo=print):
    """Run SPARTA in the deck's directory, streaming its status lines and stopping it only when its log stops growing for the stall window."""
    out = Path(deck).parent
    stdout = (out / "stdout.txt").open("w")
    started = time.perf_counter()
    proc = subprocess.Popen(sparta_command(binary, Path(deck)), cwd=out, stdout=stdout, stderr=subprocess.STDOUT)
    log, seen, last_change = out / "stdout.txt", 0, time.perf_counter()
    while proc.poll() is None:
        time.sleep(poll_s)
        size = log.stat().st_size
        if size != seen:
            with log.open() as handle:
                handle.seek(seen)
                for line in handle.read().splitlines()[-3:]:
                    echo(f"[sparta live] {out.name}: {line.strip()}")
            seen, last_change = size, time.perf_counter()
        elif time.perf_counter() - last_change > stall_s:
            smi = subprocess.run(["nvidia-smi", "--query-compute-apps=pid,used_memory", "--format=csv,noheader"], capture_output=True, text=True).stdout.strip()
            echo(f"[sparta stall] {out.name}: log unchanged for {time.perf_counter() - last_change:.0f} s (window {stall_s} s); pid {proc.pid} state {proc.poll()}; device apps '{smi}'; terminating")
            proc.terminate()
            proc.wait()
            raise RuntimeError(f"SPARTA stalled in {out}: no output for {stall_s} s")
    stdout.close()
    elapsed = time.perf_counter() - started
    if proc.returncode != 0:
        raise RuntimeError(f"SPARTA exited {proc.returncode} in {out}; tail: {log.read_text()[-2000:]}")
    return elapsed


def read_stats(log_path):
    """Status lines of every run in a SPARTA log as one table, with the run index."""
    rows, header, run = [], None, -1
    for line in Path(log_path).read_text().splitlines():
        parts = line.split()
        if parts[:2] == ["Step", "Elapsed"]:
            header, run = parts, run + 1
            continue
        if header and len(parts) == len(header):
            try:
                rows.append({"run": run, **{h.lower(): float(v) for h, v in zip(header, parts, strict=True)}})
            except ValueError:
                header = None
        elif header and parts[:1] == ["Loop"]:
            header = None
    return pd.DataFrame(rows)


def read_grid_dump(path):
    """The last snapshot of a SPARTA grid dump as a table."""
    lines = Path(path).read_text().splitlines()
    start = max(i for i, line in enumerate(lines) if line.startswith("ITEM: CELLS"))
    cols = lines[start].split()[2:]
    return pd.DataFrame([[float(v) for v in line.split()] for line in lines[start + 1:] if line.strip()], columns=cols)


def sampled_exits(log_path):
    """Mean particles per step in the box and leaving it over the sampled window, from the last status line of the sampling run (compute boundary/kk is not used: it faults on this axisymmetric deck)."""
    stats = read_stats(log_path)
    if "nexitave" not in stats or not stats.nexitave.notna().any():
        raise ValueError(f"no sampling-run status line with nexitave in {log_path}")
    last = stats[stats.nexitave.notna()].sort_values("elapsed").iloc[-1]
    return {"npave": float(last.npave), "nexitave": float(last.nexitave), "steps": float(last.elapsed)}


def cell_geometry(grid, d_m, k):
    """Cell centres, axisymmetric volumes, and radius and angle from the free-jet source point."""
    g = grid.copy()
    g["xc"], g["yc"] = 0.5 * (g.xlo + g.xhi), 0.5 * (g.ylo + g.yhi)
    g["volume_m3"] = math.pi * (g.yhi**2 - g.ylo**2) * (g.xhi - g.xlo)
    xs = g.xc - k["x0_d"] * d_m
    g["r_src_m"] = np.hypot(xs, g.yc)
    g["theta_rad"] = np.arctan2(g.yc, xs)
    return g


def plane_flux(grid, x, r_max, tol):
    """Mass flow through the plane at x out to r_max, from the momentum density of the cells on either side; tol absorbs the dump's printed precision."""
    flows = []
    for side in (grid[(grid.xhi - x).abs() < tol], grid[(grid.xlo - x).abs() < tol]):
        sel = side[side.yhi <= r_max + tol]
        if len(sel):
            flows.append(float((sel["f_ave[6]"] * math.pi * (sel.yhi**2 - sel.ylo**2)).sum()))
    return sum(flows) / len(flows)


def cylinder_flux(grid, r, x_max, tol):
    """Radial mass flow through the cylinder at r out to x_max, from the momentum density of the cells on either side."""
    flows = []
    for side in (grid[(grid.yhi - r).abs() < tol], grid[(grid.ylo - r).abs() < tol]):
        sel = side[side.xhi <= x_max + tol]
        if len(sel):
            flows.append(float((sel["f_ave[7]"] * 2.0 * math.pi * r * (sel.xhi - sel.xlo)).sum()))
    return sum(flows) / len(flows)


def column_density(grid, x):
    """Number column density along a line of sight through the axis normal to it at axial x, from the cells that straddle x."""
    sel = grid[(grid.xlo <= x) & (grid.xhi > x)]
    return float(2.0 * (sel["f_ave[2]"] * (sel.yhi - sel.ylo)).sum())


def line_of_sight_column(origin, direction, length, source, axis, model, samples):
    """Number column density of a far-field jet model along a ray, with the jet's source point and unit axis in the same frame."""
    s = np.linspace(0.0, length, samples)
    p = origin[None, :] + s[:, None] * direction[None, :]
    rel = p - source[None, :]
    x = rel @ axis
    r = np.linalg.norm(rel - x[:, None] * axis[None, :], axis=1)
    n = model(x, r)
    return float(np.trapezoid(n, s)), float(np.min(np.hypot(x, r)))
