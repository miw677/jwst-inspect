"""Meteoroid impactor environment on the GPU: relative velocities drawn from a cataloged flux model, impact rates on oriented one-sided surfaces, and impactor mass, speed, direction and density per attitude."""
from __future__ import annotations

import math
import os
from dataclasses import dataclass

import cupy as cp
import numpy as np
import pandas as pd

J_PER_G_KMS2 = 500.0  # kinetic energy in J of 1 g at 1 km/s
DAYS_PER_JULIAN_YEAR = 365.25


def knob(name: str, default: str) -> str:
    return os.environ.get(name, default)


def env_knobs(run_mode: str) -> dict:
    """Knobs of the environment sampler, read from the environment with their documented defaults."""
    full = run_mode == "full"
    grid = knob("DT_ENV_ENERGY_GRID_J", "1e-3:1e4:57" if full else "1e-2:1e3:11").split(":")  # log-spaced thresholds of the exceedance curves: lowest, highest, count
    return {"proposals": int(knob("DT_ENV_PROPOSALS", str(1 << 22 if full else 1 << 18))),  # Monte Carlo relative-velocity draws per target
            "chunk": int(knob("DT_ENV_CHUNK", str(1 << 13))),  # draws per GPU batch of the rate product
            "pointings": int(knob("DT_ENV_POINTINGS", "2048" if full else "256")),  # surface normals on the Fibonacci sphere of the ram frame
            "mass_grid": int(knob("DT_ENV_MASS_GRID", "4096")),  # log-mass nodes of the Gruen inverse table
            "energy_grid_j": np.logspace(math.log10(float(grid[0])), math.log10(float(grid[1])), int(grid[2])),
            "sample_events": int(knob("DT_ENV_SAMPLE_EVENTS", str(1 << 16 if full else 1 << 12))),  # impactors drawn per target and attitude model
            "sample_rounds": int(knob("DT_ENV_SAMPLE_ROUNDS", "4096")),  # rejection rounds before an undrawn impactor fails the run
            "recurrence_per_year": float(knob("DT_ENV_RECURRENCE_PER_YEAR", "1"))}  # the exceedance rate whose energy is reported: once per mission-year


_UNIFORM = cp.ElementwiseKernel(
    "uint64 seed, uint64 gid, uint64 stream", "float64 u",
    """
    unsigned long long z = seed * 0x9E3779B97F4A7C15ULL;
    z ^= gid + 0x632BE59BD9B4E019ULL * (stream + 1ULL);
    for (int k = 0; k < 2; ++k) {
        z += 0x9E3779B97F4A7C15ULL;
        z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
        z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
        z ^= z >> 31;
    }
    u = ((double)(z >> 11) + 0.5) * (1.0 / 9007199254740992.0);
    """, "dt_splitmix_uniform")


def uniforms(seed: int, ids, stream: int):
    """Counter-based uniforms in (0, 1) keyed by seed, global id and stream, so a draw depends on its id and never on batch order."""
    ids = cp.asarray(ids, dtype=cp.uint64)
    return _UNIFORM(cp.uint64(seed), ids, cp.uint64(stream))


def fact_table(facts: pd.DataFrame):
    """Lookup of numeric fact values by source and fact id from a damage_sources facts table."""
    import ast

    from dtlib import damage_sources as ds

    def fact(source: str, name: str) -> list[float]:
        rows = facts[(facts.source_id == source) & (facts.fact == name)]
        if not len(rows):
            raise LookupError(f"fact {source}/{name} is not in the catalog attempt")
        return [ds.number(v) for v in ast.literal_eval(rows["values"].iloc[0])]

    return fact


def gruen_coefficients(fact, source: str) -> dict[str, float]:
    """TM 4527 equation 7-4 coefficients assembled from the matched mantissas and exponents of the flux source the target config names."""
    c = {"c0": fact(source, "c0")[0] * 10 ** fact(source, "c0")[1], "c1": fact(source, "c1")[0] * 10 ** fact(source, "c1")[1], "c2": fact(source, "c2")[0],
         "c3": fact(source, "c3")[0] * 10 ** fact(source, "c3")[1], "c4": 10 ** fact(source, "c4")[0], "c5": 10 ** fact(source, "c5")[0],
         "c6": fact(source, "c6")[0] * 10 ** fact(source, "c6")[1], "c7": 10 ** fact(source, "c7")[0]}
    p306, q1, p4, p5, q3, p7, q6 = fact(source, "exponents")
    # the c1 term power is printed as m0.306, so its matched digits are the decimals
    c.update({"p1": p306 / 10 ** len(str(int(p306))), "q1": q1, "p4": p4, "p5": p5, "q3": q3, "p7": p7, "q6": q6})
    return c


def gruen(mass_g, c: dict[str, float]):
    """Cumulative interplanetary flux at 1 au (per m2 per year, mass m or greater, randomly tumbling one-sided surface), TM 4527 equation 7-4, on the device."""
    m = cp.asarray(mass_g, dtype=cp.float64)
    return c["c0"] * ((c["c1"] * m ** c["p1"] + c["c2"]) ** c["q1"] + c["c3"] * (m + c["c4"] * m ** c["p4"] + c["c5"] * m ** c["p5"]) ** c["q3"]
                      + c["c6"] * (m + c["c7"] * m ** c["p7"]) ** c["q6"])


@dataclass
class SpeedDistribution:
    """Piecewise meteoroid speed distribution of TM 4527 equation 7-3: constant, power law, constant, in km/s."""

    v0: float
    v1: float
    v2: float
    v3: float
    c_low: float
    a_mid: float
    p_mid: float
    c_high: float

    @classmethod
    def from_facts(cls, fact, source: str) -> SpeedDistribution:
        c_low, v0 = fact(source, "vdist_low")
        mid_m, mid_e = fact(source, "vdist_mid")
        high_m, high_e = fact(source, "vdist_high")
        v1, v1b, v2, p_mid, v2b, v3 = fact(source, "vdist_breaks")
        if v1 != v1b or v2 != v2b:
            raise ValueError(f"equation 7-3 breaks disagree: {v1} vs {v1b}, {v2} vs {v2b}")
        return cls(v0, v1, v2, v3, c_low, mid_m * 10 ** mid_e, p_mid, high_m * 10 ** high_e)

    def segment_masses(self) -> tuple[float, float, float]:
        q = self.p_mid + 1
        return (self.c_low * (self.v1 - self.v0), self.a_mid / q * (self.v2 ** q - self.v1 ** q), self.c_high * (self.v3 - self.v2))

    def pdf(self, v):
        v = cp.asarray(v, dtype=cp.float64)
        raw = cp.where(v < self.v0, 0.0, cp.where(v < self.v1, self.c_low, cp.where(v < self.v2, self.a_mid * v ** self.p_mid, cp.where(v <= self.v3, self.c_high, 0.0))))
        return raw / sum(self.segment_masses())

    def sample(self, u):
        """Speeds for uniforms u by the exact inverse of the normalised piecewise distribution."""
        m1, m2, m3 = self.segment_masses()
        x = cp.asarray(u) * (m1 + m2 + m3)
        q = self.p_mid + 1
        low = self.v0 + x / self.c_low
        mid = (self.v1 ** q + cp.clip(x - m1, 0, m2) * q / self.a_mid) ** (1 / q)
        high = self.v2 + cp.clip(x - m1 - m2, 0, m3) / self.c_high
        return cp.where(x < m1, low, cp.where(x < m1 + m2, mid, high))


def density_steps(fact, source: str) -> tuple[float, float, float, float, float]:
    """TM 4527 recommended densities (g/cm3) and their mass bounds (g): rho_small below m_a, rho_mid up to m_b, rho_large above."""
    rho_small, exp_a, rho_mid, m_b, rho_large, m_b2 = fact(source, "density_steps")
    if m_b != m_b2:
        raise ValueError(f"density step bounds disagree: {m_b} vs {m_b2}")
    return rho_small, 10 ** exp_a, rho_mid, m_b, rho_large


def density(mass_g, steps):
    rho_small, m_a, rho_mid, m_b, rho_large = steps
    m = cp.asarray(mass_g)
    return cp.where(m < m_a, rho_small, cp.where(m < m_b, rho_mid, rho_large))


def shield_focus(r_km, shield_radius_km: float):
    """Earth shielding sf (TM 4527 eq. 7-5) and gravitational focusing GE (eq. 7-6) at geocentric distance r."""
    r = cp.asarray(r_km, dtype=cp.float64)
    sin_eta = cp.clip(shield_radius_km / r, 0.0, 1.0)
    return (1 + cp.sqrt(1 - sin_eta ** 2)) / 2, 1 + shield_radius_km / r


def fibonacci_normals(n: int):
    """n near-uniform unit vectors on the sphere, as an (n, 3) device array; +x is the ram direction of the frame they are used in."""
    k = cp.arange(n, dtype=cp.float64) + 0.5
    z = 1 - 2 * k / n
    phi = math.pi * (3 - math.sqrt(5)) * k
    s = cp.sqrt(1 - z ** 2)
    return cp.stack([s * cp.cos(phi), s * cp.sin(phi), z], axis=1)


def relative_states(states: pd.DataFrame, earth: pd.DataFrame, shield_radius_km: float) -> pd.DataFrame:
    """Spacecraft speed relative to Earth, geocentric distance, sf and GE per epoch, joined on Julian date."""
    joined = states.merge(earth, on="jd_tdb", suffixes=("", "_earth"))
    if len(joined) != len(states):
        raise ValueError(f"{len(states) - len(joined)} spacecraft epochs have no Earth state")
    dv = joined[["vx_kms", "vy_kms", "vz_kms"]].to_numpy() - joined[["vx_kms_earth", "vy_kms_earth", "vz_kms_earth"]].to_numpy()
    dr = joined[["x_km", "y_km", "z_km"]].to_numpy() - joined[["x_km_earth", "y_km_earth", "z_km_earth"]].to_numpy()
    sf, ge = shield_focus(np.linalg.norm(dr, axis=1), shield_radius_km)
    return pd.DataFrame({"jd_tdb": joined.jd_tdb, "u_kms": np.linalg.norm(dv, axis=1), "r_km": np.linalg.norm(dr, axis=1), "shield_sf": cp.asnumpy(sf), "focus_ge": cp.asnumpy(ge)})


@dataclass
class Pool:
    """Relative velocities (km/s, meteoroid minus spacecraft, in the ram frame) and rate weights of one environment model."""

    w: cp.ndarray
    g: cp.ndarray
    epoch: cp.ndarray
    model: str

    @property
    def n(self) -> int:
        return int(self.w.shape[0])


def gruen_pool(n: int, speeds: SpeedDistribution, rel: pd.DataFrame, seed: int, source: str) -> Pool:
    """Draws of the TM 4527 environment: speed from eq. 7-3 and an isotropic Earth-frame direction at a trajectory epoch, vector-summed with the spacecraft velocity relative to Earth."""
    # 4 sf GE / v turns eq. 7-3, read as an impact-flux distribution, into number density, so a spacecraft at rest recovers Fr on every one-sided surface
    ids = cp.arange(n, dtype=cp.uint64)
    v = speeds.sample(uniforms(seed, ids, 0))
    cos_t = 2 * uniforms(seed, ids, 1) - 1
    phi = 2 * math.pi * uniforms(seed, ids, 2)
    epoch = cp.minimum((uniforms(seed, ids, 3) * len(rel)).astype(cp.int64), len(rel) - 1)
    sin_t = cp.sqrt(1 - cos_t ** 2)
    u = cp.asarray(rel.u_kms.to_numpy())[epoch]
    w = cp.stack([v * cos_t - u, v * sin_t * cp.cos(phi), v * sin_t * cp.sin(phi)], axis=1)
    g = 4 * cp.asarray(rel.shield_sf.to_numpy())[epoch] * cp.asarray(rel.focus_ge.to_numpy())[epoch] / v
    return Pool(w, g, epoch, f"gruen_{source}")


def garwood(count: int, confidence: float) -> tuple[float, float]:
    """Exact (Garwood) two-sided Poisson interval on the mean for an observed count."""
    from scipy.stats import chi2
    alpha = 1 - confidence
    return (float(chi2.ppf(alpha / 2, 2 * count) / 2) if count > 0 else 0.0, float(chi2.ppf(1 - alpha / 2, 2 * count + 2) / 2))


def max_energy_cdf(energies_j: np.ndarray, rate: np.ndarray, reference_j: float, count: int) -> np.ndarray:
    """P(largest energy <= E) among count impacts above reference_j, from the exceedance-rate shape alone, so independent of the absolute flux."""
    r_ref = float(np.exp(np.interp(math.log(reference_j), np.log(energies_j), np.log(rate))))
    frac = np.clip(np.asarray(rate) / r_ref, 0.0, 1.0)
    return np.where(np.asarray(energies_j) >= reference_j, (1 - frac) ** count, 0.0)


def energy_mass_g(energy_j, speed_kms):
    return cp.asarray(energy_j) / (J_PER_G_KMS2 * cp.asarray(speed_kms) ** 2)


def rate_map(pool: Pool, normals, energies_j, c: dict[str, float], mass_cap_g: float, chunk: int, progress=None):
    """Impacts per m2 per year above each energy threshold on a one-sided surface of each normal, (pointings, energies), from a GPU product over pool chunks; also the share of terms past the mass cap."""
    normals = cp.asarray(normals, dtype=cp.float64)
    e = cp.asarray(energies_j, dtype=cp.float64)
    total = cp.zeros((normals.shape[0], e.size), dtype=cp.float64)
    capped = cp.zeros(e.size, dtype=cp.float64)
    for start in range(0, pool.n, chunk):
        w, g = pool.w[start:start + chunk], pool.g[start:start + chunk]
        speed2 = cp.sum(w * w, axis=1)
        mass = e[None, :] / (J_PER_G_KMS2 * speed2[:, None])
        flux = cp.where(mass <= mass_cap_g, gruen(cp.minimum(mass, mass_cap_g), c), 0.0)
        capped += cp.sum(mass > mass_cap_g, axis=0)
        total += cp.maximum(-(normals @ w.T), 0.0) @ (g[:, None] * flux)
        if progress is not None:
            progress(min(start + chunk, pool.n))
    return total / pool.n, capped / pool.n


def ram_angle_deg(normals):
    return cp.degrees(cp.arccos(cp.clip(cp.asarray(normals)[:, 0], -1, 1)))


def exceedance_energy(energies_j: np.ndarray, rate: np.ndarray, level: float) -> float:
    """Energy at which the exceedance rate falls to level, by log-log interpolation; NaN when the level lies outside the curve."""
    rate = np.asarray(rate)
    if not (rate[-1] <= level <= rate[0]):
        return float("nan")
    return float(np.exp(np.interp(math.log(level), np.log(rate[::-1]), np.log(energies_j[::-1]))))


def mass_inverse_table(c: dict[str, float], floor_g: float, cap_g: float, nodes: int):
    """Log-mass nodes and their log cumulative flux, increasing in log flux, for the truncated Gruen inverse."""
    log_m = cp.linspace(math.log(floor_g), math.log(cap_g), nodes)
    log_f = cp.log(gruen(cp.exp(log_m), c))
    if bool(cp.any(cp.diff(log_f) >= 0)):
        raise ValueError("the Gruen cumulative flux is not strictly decreasing on the table")
    return log_m[::-1].copy(), log_f[::-1].copy()


def sample_impacts(pool: Pool, normals, allowed, energy_min_j: float, c: dict[str, float], steps, table, cap_g: float, ids, seed: int, rounds: int) -> dict:
    """Impactors above an energy on a one-sided surface: a pointing drawn uniformly from the allowed normals, a relative velocity by rejection on the impact weight, and a mass from the Gruen tail truncated at the cap; every draw keyed by global id."""
    normals = cp.asarray(normals)
    allowed_idx = cp.nonzero(cp.asarray(allowed))[0]
    ids = cp.asarray(ids, dtype=cp.uint64)
    pick = allowed_idx[cp.minimum((uniforms(seed, ids, 10) * allowed_idx.size).astype(cp.int64), allowed_idx.size - 1)]
    n_hat = normals[pick]
    speed2 = cp.sum(pool.w * pool.w, axis=1)
    m_floor_all = energy_min_j / (J_PER_G_KMS2 * speed2)
    tail_all = cp.where(m_floor_all <= cap_g, gruen(cp.minimum(m_floor_all, cap_g), c) - gruen(cap_g, c), 0.0)
    # the envelope bounds relu(-w.n) by |w| for every pointing, so one bound serves all normals
    envelope = float(cp.max(pool.g * cp.sqrt(speed2) * tail_all))
    chosen = cp.full(ids.size, -1, dtype=cp.int64)
    for r in range(rounds):
        todo = cp.nonzero(chosen < 0)[0]
        if todo.size == 0:
            break
        cand = cp.minimum((uniforms(seed, ids[todo], 100 + 2 * r) * pool.n).astype(cp.int64), pool.n - 1)
        weight = pool.g[cand] * cp.maximum(-cp.sum(pool.w[cand] * n_hat[todo], axis=1), 0.0) * tail_all[cand]
        accept = uniforms(seed, ids[todo], 101 + 2 * r) * envelope < weight
        chosen[todo[accept]] = cand[accept]
    if bool(cp.any(chosen < 0)):
        raise RuntimeError(f"{int(cp.sum(chosen < 0))} of {ids.size} impactors undrawn after {rounds} rejection rounds; raise DT_ENV_SAMPLE_ROUNDS")
    w = pool.w[chosen]
    speed = cp.sqrt(cp.sum(w * w, axis=1))
    m_a = energy_mass_g(energy_min_j, speed)
    log_m_nodes, log_f_nodes = table
    f_hi, f_lo = gruen(cap_g, c), gruen(m_a, c)
    target = cp.log(f_hi + uniforms(seed, ids, 11) * (f_lo - f_hi))
    mass = cp.exp(cp.interp(target, log_f_nodes, log_m_nodes))
    mass = cp.clip(mass, m_a, cap_g)
    rho = density(mass, steps)
    cos_inc = cp.maximum(-cp.sum(w * n_hat, axis=1), 0.0) / speed
    # in-plane azimuth of the incoming direction from the projection of ram onto the surface
    ram = cp.zeros_like(n_hat)
    ram[:, 0] = 1.0
    e1 = ram - cp.sum(ram * n_hat, axis=1, keepdims=True) * n_hat
    e1 /= cp.maximum(cp.linalg.norm(e1, axis=1, keepdims=True), 1e-12)
    e2 = cp.cross(n_hat, e1)
    radiant = -w / speed[:, None]
    return {"global_id": ids, "pointing": pick, "ram_angle_deg": ram_angle_deg(n_hat), "epoch": pool.epoch[chosen], "speed_kms": speed, "mass_g": mass, "density_g_cm3": rho,
            "diameter_um": 1e4 * (6 * mass / (math.pi * rho)) ** (1 / 3), "energy_j": J_PER_G_KMS2 * mass * speed ** 2, "incidence_deg": cp.degrees(cp.arccos(cp.clip(cos_inc, 0, 1))),
            "radiant_azimuth_from_ram_deg": cp.degrees(cp.arctan2(cp.sum(radiant * e2, axis=1), cp.sum(radiant * e1, axis=1))), "envelope": envelope}
