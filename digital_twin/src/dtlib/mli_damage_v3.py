"""MLI damage model v3: outer-layer impact physics with an empirical depth chain for the inner layers.

Layer 1 through-holes come from a Pareto population of reference-equivalent impactors through Neish-Kibe 2001 equation 3,
with the Bay 5 Table 2 equations giving the outer through-hole and the petal morphology over a bracketed impact-condition
distribution. Behind layer 1 each through-hole leaves one feature on the next layer and a feature is a through-hole with a
continuation probability p(i) = p2 exp(-kappa (i - 2)), fitted on the Bay 5 counts. The chain describes one flight-returned
HST-like aluminised FEP over thin Kapton blanket and is applied to no other construction.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
from scipy import stats

from dtlib import damage_sources
from dtlib import mli_damage as md
from dtlib import mli_damage_v2 as m2
from dtlib.mli_damage import Relations, Stack, _host


def v3_knobs(run_mode: str) -> dict[str, Any]:
    """Grid, sampling and gate knobs with their documented defaults; test mode shrinks only the sample counts."""
    full = run_mode == "full"
    s_lo, s_hi, s_n = (float(v) for v in md.knob("DT_MLI_V3_S_RANGE", "0.1:6:2048").split(":"))
    k_lo, k_hi = (float(v) for v in md.knob("DT_MLI_V3_KAPPA_RANGE", "-1:2").split(":"))
    c0 = md.knob("DT_MLI_V3_C0", "")
    return {
        "c0": float(c0) if c0 else None,
        "s_grid": (s_lo, s_hi, int(s_n)),
        "kappa_range": (k_lo, k_hi),
        "grid": int(md.knob("DT_MLI_V3_GRID", "512")),
        "theta_max_deg": float(md.knob("DT_MLI_V3_THETA_MAX_DEG", "75")),
        "replicas": int(md.knob("DT_MLI_V3_REPLICAS", "2000" if full else "200")),
        "chain_draws": int(md.knob("DT_MLI_V3_CHAIN_DRAWS", "200000" if full else "20000")),
        "record_impacts": int(md.knob("DT_MLI_V3_RECORD_IMPACTS", "100000" if full else "2000")),
        "size_pool_from": int(md.knob("DT_MLI_V3_SIZE_POOL_FROM", "5")),
        "open_bin_factor": float(md.knob("DT_MLI_V3_OPEN_BIN_FACTOR", "1.5")),
        "nk_iters": int(md.knob("DT_MLI_NK_ITERS", "48")),
        "interval": float(md.knob("DT_MLI_V3_INTERVAL", "0.95")),
        "gates": {
            "formula_tol": float(md.knob("DT_MLI_V3_FORMULA_TOL", "0.01")),
            "layer1_tail_p_min": float(md.knob("DT_GATE_MLI_V3_LAYER1_TAIL_P_MIN", "0.05")),
            "kappa_positive_min": float(md.knob("DT_GATE_MLI_V3_KAPPA_POSITIVE_MIN", "0.95")),
            "one_feature_ci": float(md.knob("DT_GATE_MLI_V3_ONE_FEATURE_CI", "0.95")),
            "one_feature_dispersion_p_min": float(md.knob("DT_GATE_MLI_V3_ONE_FEATURE_DISPERSION_P_MIN", "0.05")),
            "lolo_fold_p_min": float(md.knob("DT_GATE_MLI_V3_LOLO_FOLD_P_MIN", str(0.05 / 3))),
            "lolo_pooled_p_min": float(md.knob("DT_GATE_MLI_V3_LOLO_POOLED_P_MIN", "0.05")),
            "depth_two_sided_p_min": float(md.knob("DT_GATE_MLI_V3_DEPTH_TWO_SIDED_P_MIN", "0.05")),
            "p_zero_full_min": float(md.knob("DT_GATE_MLI_V3_P_ZERO_FULL_MIN", "0.05")),
            "lolo_layers": [int(v) for v in md.knob("DT_GATE_MLI_V3_LOLO_LAYERS", "2,3,4").split(",")],
        },
    }


def gate_mismatches(registered: dict[str, Any], gates: dict[str, Any], observed_deepest: int) -> list[dict[str, Any]]:
    """Every registered gate value against the value in use; an empty list means the block matches."""
    used = dict(gates, observed_deepest=observed_deepest)
    rows = []
    for name, value in registered.items():
        mine = used.get(name)
        same = list(map(int, value)) == list(map(int, mine)) if isinstance(value, list) else mine is not None and math.isclose(float(value), float(mine), rel_tol=0, abs_tol=1e-15)
        rows.append({"gate": name, "registered": value, "in_use": mine, "match": bool(same)})
    return rows


# Formula check


def formula_check(mw: m2.Multiwall, rel: Relations) -> dict[str, Any]:
    """Equation 1 at the worked-example diameter, the reference glass density and speed at normal incidence, against the stated thickness."""
    t = float(m2.fmax_um(mw.example_dp_um, mw, rel))
    return {"dp_um": mw.example_dp_um, "rho_gcc": rel.rho_ref_gcc, "v_kms": rel.v_ref_kms, "theta_deg": 0.0, "eq1_thickness_um": t,
            "stated_thickness_um": mw.example_thickness_um, "relative_difference": abs(t - mw.example_thickness_um) / mw.example_thickness_um}


# Layer 1 tail


@dataclass
class Tail:
    t_um: float
    d_min_um: float
    d_complete_um: float
    hole_edges_um: np.ndarray
    d_edges_um: np.ndarray
    counts: np.ndarray
    n_through: int


def d_for_hole_um(hole_um, t_um: float, rel: Relations) -> np.ndarray:
    """Reference-equivalent diameter that opens a through-hole of the given size by Neish-Kibe equation 3."""
    h = np.asarray(hole_um, dtype=np.float64)
    return np.where(np.isinf(h), np.inf, t_um * damage_sources.neish_kibe_projectile_over_t(np.where(np.isinf(h), 0, h) / t_um, rel.c0, rel.a, rel.b))


def layer1_tail(obs: pd.DataFrame, labels: list[str], edges, rel: Relations, stack: Stack, c0: float | None) -> Tail:
    """Layer 1 bins above the largest layer 1 crater plus the remaining through-holes above the completeness limit as one cell."""
    t = float(stack.thickness_um[0])
    tail = m2.tail_bins(rel, edges, len(labels))
    hole_edges = np.array([edges[b] for b in tail] + [edges[tail[-1] + 1]], dtype=np.float64)
    d_min = (rel.c0 if c0 is None else c0) * t
    d_complete = max(d_min, float(d_for_hole_um(rel.th_complete_um, t, rel)))
    counts = obs.loc[1, labels].to_numpy(float)[tail]
    n = int(obs.loc[1, "Through-Holes"])
    return Tail(t, d_min, d_complete, hole_edges, d_for_hole_um(hole_edges, t, rel), counts, n)


def tail_cells(xp, s, tail: Tail):
    """Cell probabilities (remainder first, then the tail bins) of a hole above the completeness limit for every s."""
    s = xp.asarray(s, dtype=xp.float64)[:, None]
    surv = xp.asarray(tail.d_edges_um / tail.d_complete_um, dtype=xp.float64)[None, :] ** (-s)
    bins = surv[:, :-1] - surv[:, 1:]
    return xp.concatenate([1 - surv[:, :1], bins], axis=1)


def multinomial_deviance(xp, counts, n, probs):
    counts = xp.asarray(counts, dtype=xp.float64)
    expected = n * xp.maximum(probs, 1e-300)
    return 2 * xp.sum(xp.where(counts > 0, counts * xp.log(xp.where(counts > 0, counts, 1) / expected), 0), axis=-1)


def grid_interval(grid: np.ndarray, weights: np.ndarray, level: float) -> tuple[float, float, float]:
    """Posterior median and equal-tailed interval of a gridded marginal."""
    cdf = np.cumsum(weights) / weights.sum()
    q = [(1 - level) / 2, 0.5, (1 + level) / 2]
    lo, med, hi = (float(np.interp(v, cdf, grid)) for v in q)
    return med, lo, hi


def fit_tail(xp, tail: Tail, knobs: dict, rs) -> dict[str, Any]:
    """Grid posterior of s under a flat prior, the in-sample multinomial deviance check and the largest-hole probability."""
    lo, hi, n = knobs["s_grid"]
    s = xp.linspace(lo, hi, n)
    observed = xp.asarray(np.concatenate([[tail.n_through - tail.counts.sum()], tail.counts]))
    probs = tail_cells(xp, s, tail)
    loglik = xp.sum(observed[None, :] * xp.log(xp.maximum(probs, 1e-300)), axis=1)
    w = xp.exp(loglik - loglik.max())
    w = w / w.sum()
    mean_p = (w[:, None] * probs).sum(axis=0)
    pick = xp.searchsorted(xp.cumsum(w), rs.uniform(0, 1, knobs["replicas"]))
    pick = xp.minimum(pick, n - 1)
    rp = probs[pick]
    reps, left = [], xp.full(knobs["replicas"], tail.n_through, dtype=xp.int64)
    rest = xp.ones(knobs["replicas"])
    for c in range(rp.shape[1] - 1):
        q = xp.clip(rp[:, c] / xp.maximum(rest, 1e-300), 0, 1)
        draw = rs.binomial(left, q)
        reps.append(draw); left = left - draw; rest = rest - rp[:, c]
    reps.append(left)
    reps = xp.stack(reps, axis=1)
    d_obs = float(multinomial_deviance(xp, observed[None, :], tail.n_through, mean_p[None, :])[0])
    d_rep = multinomial_deviance(xp, reps, tail.n_through, mean_p[None, :])
    s_h, w_h = _host(s), _host(w)
    med, s_lo, s_hi = grid_interval(s_h, w_h, knobs["interval"])
    return {"s": s_h, "weights": w_h, "cells_mean": _host(mean_p), "observed": _host(observed), "deviance_observed": d_obs, "p_value": float((d_rep >= d_obs).mean()),
            "s_median": med, "s_lo": s_lo, "s_hi": s_hi, "s_map": float(s_h[np.argmax(w_h)])}


def p_max_below(fit: dict[str, Any], tail: Tail, hole_max_um: float, rel: Relations) -> float:
    """Probability that the largest of the observed number of holes stays at or below the largest observed through-hole."""
    d_max = float(d_for_hole_um(hole_max_um, tail.t_um, rel))
    above = (d_max / tail.d_complete_um) ** (-fit["s"])
    return float(np.sum(fit["weights"] * (1 - above) ** tail.n_through))


# Impact bracket and outer morphology


def bracket(config: dict[str, Any], facts: md.Facts, rel: Relations, theta_max_deg: float) -> dict[str, Any]:
    """Speeds and densities of the impact-condition bracket from the facts and the incidence truncation knob."""
    b = config["impact_bracket"]
    speeds = {k: facts.num(v) for k, v in b["speeds_kms"].items()}
    if b["densities"] != "evaluation_densities_gcc":
        raise ValueError(f"unknown density bracket {b['densities']}")
    return {"speeds_kms": speeds, "speed_refs": b["speeds_kms"], "densities_gcc": list(rel.eval_densities_gcc), "theta_max_deg": theta_max_deg, "angle": b["angle"]}


def draw_conditions(xp, rs, n: int, br: dict[str, Any]):
    """Speed and density uniform over the bracket values; incidence from the isotropic flux law sin cos, truncated."""
    speeds = xp.asarray(list(br["speeds_kms"].values()), dtype=xp.float64)
    dens = xp.asarray(br["densities_gcc"], dtype=xp.float64)
    v = speeds[rs.randint(0, len(speeds), n)]
    rho = dens[rs.randint(0, len(dens), n)]
    smax = math.sin(math.radians(br["theta_max_deg"]))
    theta = xp.arcsin(xp.sqrt(rs.uniform(0, 1, n)) * smax)
    return v, rho, theta


def outer_morphology(xp, d_eq, rho, v, theta, stack: Stack, rel: Relations, iters: int) -> dict[str, Any]:
    """Equation 3 inner through-hole, Table 2 outer through-hole and petals for each impact at its condition."""
    outer = stack.layers[0]
    t = float(outer.thickness_um)
    dp = d_eq / md.equivalent_diameter_um(1.0, rho, v, theta, rel, xp)
    ith = t * md.nk_hole_over_t(d_eq / t, rel, xp, iters)
    ratio = md.oth_over_ith(dp, rho, v, theta, rel, xp)
    petaled = (d_eq / t < rel.clean_hole_ratio) & outer.morphology.startswith("petal")
    oth = xp.where(petaled, ith * xp.maximum(ratio, 1.0), ith)
    i = rel.ith
    ith_t2 = 1e3 * i["c"] * (dp * 1e-3) ** i["alpha"] * rho ** i["beta"] * xp.maximum(v * xp.cos(theta), 1e-6) ** i["gamma"]
    return {"dp_um": dp, "ith_um": ith, "oth_over_ith_eq1": ratio, "oth_um": oth, "petaled": petaled,
            "petal_annulus_mm2": xp.pi / 4 * (oth**2 - ith**2) * 1e-6, "petal_length_um": (oth - ith) / 2, "ith_table2_um": ith_t2}


# Depth chain


def layer_counts(obs: pd.DataFrame) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    layers = np.array(obs.index, dtype=int)
    return layers, obs["Through-Holes"].to_numpy(int), obs["Total Features"].to_numpy(int)


def transmission(th1: int, f2: int, level: float) -> dict[str, Any]:
    """Beta(1 + F2, 1 + TH1 - F2) posterior of tau2 with the exact Clopper-Pearson interval."""
    a, b = 1 + f2, 1 + th1 - f2
    alpha = 1 - level
    cp_lo = 0.0 if f2 == 0 else float(stats.beta.ppf(alpha / 2, f2, th1 - f2 + 1))
    cp_hi = 1.0 if f2 == th1 else float(stats.beta.ppf(1 - alpha / 2, f2 + 1, th1 - f2))
    return {"th1": th1, "f2": f2, "tau2_hat": f2 / th1, "beta_a": a, "beta_b": b, "posterior_mean": a / (a + b),
            "posterior_lo": float(stats.beta.ppf(alpha / 2, a, b)), "posterior_hi": float(stats.beta.ppf(1 - alpha / 2, a, b)), "cp_lo": cp_lo, "cp_hi": cp_hi}


def continuation_grid(xp, knobs: dict):
    g = knobs["grid"]
    p2 = (xp.arange(g, dtype=xp.float64) + 0.5) / g
    kappa = xp.linspace(*knobs["kappa_range"], g)
    return p2, kappa


def p_layer(xp, p2, kappa, layer):
    return p2 * xp.exp(-kappa * (layer - 2))


def continuation_posterior(xp, knobs: dict, layers, th, f, fit_layers: list[int], stack_layers: int) -> dict[str, Any]:
    """Binomial grid posterior of (p2, kappa) on the fit layers, flat prior, zero wherever p(i) exceeds one in the stack."""
    p2, kappa = continuation_grid(xp, knobs)
    P2, K = p2[:, None], kappa[None, :]
    valid = xp.ones((len(p2), len(kappa)), dtype=bool)
    for i in range(2, stack_layers + 1):
        valid &= p_layer(xp, P2, K, i) <= 1
    loglik = xp.zeros_like(valid, dtype=xp.float64)
    for layer, t_i, f_i in zip(layers, th, f, strict=True):
        if layer not in fit_layers:
            continue
        p = xp.clip(p_layer(xp, P2, K, int(layer)), 1e-300, 1)
        q = xp.clip(1 - p, 1e-300, 1)
        loglik = loglik + t_i * xp.log(p) + (f_i - t_i) * xp.log(q)
    loglik = xp.where(valid, loglik, -xp.inf)
    w = xp.exp(loglik - loglik.max())
    w = w / w.sum()
    return {"p2": p2, "kappa": kappa, "w": w}


def summarize_posterior(post: dict[str, Any], level: float) -> dict[str, float]:
    p2, kappa, w = _host(post["p2"]), _host(post["kappa"]), _host(post["w"])
    m_p2, lo_p2, hi_p2 = grid_interval(p2, w.sum(axis=1), level)
    m_k, lo_k, hi_k = grid_interval(kappa, w.sum(axis=0), level)
    i, j = np.unravel_index(np.argmax(w), w.shape)
    return {"p2_median": m_p2, "p2_lo": lo_p2, "p2_hi": hi_p2, "kappa_median": m_k, "kappa_lo": lo_k, "kappa_hi": hi_k,
            "p2_map": float(p2[i]), "kappa_map": float(kappa[j]), "p_kappa_positive": float(w[:, kappa > 0].sum())}


def draw_posterior(xp, rs, post: dict[str, Any], n: int):
    """Draws of (p2, kappa) from the gridded posterior by inverse CDF of the flattened grid."""
    flat = post["w"].ravel()
    idx = xp.minimum(xp.searchsorted(xp.cumsum(flat), rs.uniform(0, 1, n)), flat.size - 1)
    g = post["w"].shape[1]
    return post["p2"][idx // g], post["kappa"][idx % g]


def one_feature(layers, th, f, level: float) -> dict[str, Any]:
    """Features on layers 3 to the last against through-holes one layer up, with the conditional binomial interval and dispersion."""
    rows = [(int(layers[k]), int(th[k]), int(f[k + 1])) for k in range(len(layers) - 1) if layers[k] >= 2]
    t_sum, f_sum = sum(r[1] for r in rows), sum(r[2] for r in rows)
    n = t_sum + f_sum
    alpha = 1 - level
    lo = float(stats.beta.ppf(alpha / 2, f_sum, n - f_sum + 1)) if f_sum else 0.0
    hi = float(stats.beta.ppf(1 - alpha / 2, f_sum + 1, n - f_sum)) if f_sum < n else 1.0
    pi = f_sum / n
    chi = sum((fn - (tn + fn) * pi) ** 2 / ((tn + fn) * pi * (1 - pi)) for _, tn, fn in rows)
    dof = len(rows) - 1
    return {"pairs": rows, "through_holes": t_sum, "features_next": f_sum, "ratio": f_sum / t_sum, "ratio_lo": lo / (1 - lo), "ratio_hi": hi / (1 - hi) if hi < 1 else np.inf,
            "chi2": chi, "dof": dof, "dispersion_p": float(stats.chi2.sf(chi, dof))}


def poisson_dev_cells(xp, obs, exp_):
    return md.poisson_deviance(xp, obs, xp.maximum(exp_, 1e-12))


def lolo_fold(xp, knobs: dict, layers, th, f, k: int, stack_layers: int, seed: int) -> dict[str, Any]:
    """Refit without layer k, replicate (TH_k, F_k - TH_k) from the fold posterior and return the deviance check."""
    fit = [int(v) for v in layers if v >= 2 and v != k]
    post = continuation_posterior(xp, knobs, layers, th, f, fit, stack_layers)
    rs = xp.random.RandomState(seed)
    n = knobs["replicas"]
    p2, kappa = draw_posterior(xp, rs, post, n)
    i = list(layers).index(k)
    if k == 2:
        fk = xp.full(n, int(f[i]), dtype=xp.int64)
    else:
        fk = rs.poisson(float(th[i - 1]), n).astype(xp.int64)
    tk = rs.binomial(fk, xp.clip(p_layer(xp, p2, kappa, k), 0, 1))
    rep = xp.stack([tk, fk - tk], axis=1).astype(xp.float64)
    mean = rep.mean(axis=0)
    o = xp.asarray([float(th[i]), float(f[i] - th[i])])
    d_obs = float(poisson_dev_cells(xp, o[None, :], mean[None, :])[0])
    d_rep = poisson_dev_cells(xp, rep, mean[None, :])
    summ = summarize_posterior(post, knobs["interval"])
    return {"layer": k, "fit_layers": fit, "observed_through": int(th[i]), "observed_craters": int(f[i] - th[i]), "expected_through": float(mean[0]), "expected_craters": float(mean[1]),
            "deviance_observed": d_obs, "p_value": float((d_rep >= d_obs).mean()), "seed": seed, "d_rep": d_rep, **summ}


def forward_chain(xp, rs, n: int, th1: int, tr: dict[str, Any], post: dict[str, Any], stack_layers: int) -> dict[str, Any]:
    """Population chain: tau2, F2 ~ Bin(TH1, tau2), TH_i ~ Bin(F_i, p(i)), F_(i+1) ~ Poisson(TH_i) through every layer."""
    tau2 = rs.beta(tr["beta_a"], tr["beta_b"], n)
    p2, kappa = draw_posterior(xp, rs, post, n)
    f_i = rs.binomial(xp.full(n, th1, dtype=xp.int64), tau2)
    feats, ths = [xp.full(n, -1, dtype=xp.int64), f_i], [xp.full(n, th1, dtype=xp.int64)]
    for layer in range(2, stack_layers + 1):
        t_i = rs.binomial(f_i, xp.clip(p_layer(xp, p2, kappa, layer), 0, 1))
        ths.append(t_i)
        if layer < stack_layers:
            f_i = rs.poisson(t_i.astype(xp.float64)).astype(xp.int64)
            feats.append(f_i)
    F = xp.stack(feats[1:], axis=1)  # layers 2..L
    T = xp.stack(ths, axis=1)  # layers 1..L
    has = F > 0
    last = xp.where(has.any(axis=1), stack_layers - xp.argmax(has[:, ::-1], axis=1), 1)
    return {"deepest": _host(last), "through": _host(T), "features": _host(F), "full": _host(T[:, -1] > 0)}


def depth_summary(chain: dict[str, Any], deepest_obs: int, stack_layers: int) -> dict[str, float]:
    d = chain["deepest"]
    le, ge = float((d <= deepest_obs).mean()), float((d >= deepest_obs).mean())
    return {"draws": int(d.size), "observed_deepest": deepest_obs, "p_deepest_le_observed": le, "p_deepest_ge_observed": ge, "two_sided_p": min(1.0, 2 * min(le, ge)),
            "deepest_median": float(np.median(d)), "deepest_p95": float(np.quantile(d, 0.95)), "p_zero_full": float(1 - chain["full"].mean()), "stack_layers": stack_layers}


# Feature sizes and per-impact records


def size_bins(obs: pd.DataFrame, labels: list[str], edges, pool_from: int, open_factor: float) -> dict[int, tuple[np.ndarray, np.ndarray, np.ndarray]]:
    """Per-layer bin probabilities with lower and upper edges; layers from pool_from on share the pooled deeper bins."""
    lo = np.asarray(edges[:-1], dtype=np.float64)
    hi = np.asarray(edges[1:], dtype=np.float64)
    hi = np.where(np.isinf(hi), lo * open_factor, hi)
    out = {}
    for layer in obs.index:
        if layer < 2:
            continue
        rows = [layer] if layer < pool_from else [v for v in obs.index if v >= pool_from]
        c = obs.loc[rows, labels].to_numpy(float).sum(axis=0)
        out[int(layer)] = (c / c.sum(), lo, hi)
    return out


def draw_sizes(xp, rs, bins, layer: int, n: int):
    key = layer if layer in bins else max(bins)
    p, lo, hi = bins[key]
    b = xp.minimum(xp.searchsorted(xp.cumsum(xp.asarray(p)), rs.uniform(0, 1, n)), len(p) - 1)
    lo, hi = xp.asarray(lo)[b], xp.asarray(hi)[b]
    return lo + (hi - lo) * rs.uniform(0, 1, n)


def impact_records(xp, rs, n: int, fit_s: dict[str, Any], tail: Tail, br: dict[str, Any], tr: dict[str, Any], post: dict[str, Any], bins, stack: Stack, rel: Relations, iters: int) -> pd.DataFrame:
    """Per layer 1 through-hole impact: condition, outer morphology, breach depth, deepest feature and exposed area."""
    L = len(stack.layers)
    w = xp.asarray(fit_s["weights"])
    s = xp.asarray(fit_s["s"])[xp.minimum(xp.searchsorted(xp.cumsum(w), rs.uniform(0, 1, n)), w.size - 1)]
    d_eq = tail.d_complete_um * rs.uniform(1e-12, 1, n) ** (-1 / s)
    v, rho, theta = draw_conditions(xp, rs, n, br)
    m = outer_morphology(xp, d_eq, rho, v, theta, stack, rel, iters)
    tau2 = rs.beta(tr["beta_a"], tr["beta_b"], n)
    p2, kappa = draw_posterior(xp, rs, post, n)
    feature = xp.zeros((n, L))
    through = xp.zeros((n, L), dtype=bool)
    feature[:, 0], through[:, 0] = m["ith_um"], True
    alive = rs.uniform(0, 1, n) < tau2
    for layer in range(2, L + 1):
        size = draw_sizes(xp, rs, bins, layer, n)
        feature[:, layer - 1] = xp.where(alive, size, 0)
        hole = alive & (rs.uniform(0, 1, n) < xp.clip(p_layer(xp, p2, kappa, layer), 0, 1))
        through[:, layer - 1] = hole
        alive = hole
    breach = xp.cumprod(through.astype(xp.int64), axis=1).sum(axis=1)
    has = feature > 0
    deepest = L - xp.argmax(has[:, ::-1], axis=1)
    # area of the first unbroken layer visible at normal view through the coaxial holes above it
    min_open = xp.full(n, xp.inf)
    for i in range(L):
        min_open = xp.where(i < breach, xp.minimum(min_open, feature[:, i]), min_open)
    exposed = xp.pi / 4 * min_open**2 * 1e-6
    crack = md.check_crack_evidence(stack, rel)["crack_eligible"]
    h = {k: _host(val) for k, val in m.items()}
    return pd.DataFrame({
        "stack": stack.stack_id, "applicable": True, "s": _host(s), "d_equiv_um": _host(d_eq), "dp_um": h["dp_um"], "rho_gcc": _host(rho), "v_kms": _host(v), "theta_deg": np.degrees(_host(theta)),
        "ith_um": h["ith_um"], "oth_over_ith_eq1": h["oth_over_ith_eq1"], "oth_um": h["oth_um"], "petaled": h["petaled"], "petal_annulus_mm2": h["petal_annulus_mm2"],
        "petal_length_um": h["petal_length_um"], "ith_table2_um": h["ith_table2_um"], "crack_eligible": bool(crack), "open_area_layer1_mm2": np.pi / 4 * h["ith_um"] ** 2 * 1e-6,
        "tau2": _host(tau2), "p2": _host(p2), "kappa": _host(kappa), "breach_depth_layers": _host(breach), "deepest_feature_layer": _host(deepest),
        "full_perforation": _host(breach == L), "exposed_underlying_area_mm2": _host(exposed),
        "feature_um_by_layer": [list(map(float, r)) for r in _host(feature)], "through_by_layer": [list(map(bool, r)) for r in _host(through)],
    })


def records_complete(records: pd.DataFrame, n_expected: int) -> dict[str, Any]:
    """Row count and finiteness of every scalar and list column."""
    bad = []
    for col in records.columns:
        v = records[col]
        if v.dtype == object and isinstance(v.iloc[0], list):
            ok = bool(np.isfinite(np.asarray(v.tolist(), dtype=float)).all())
        elif v.dtype == object:
            ok = bool(v.notna().all())
        else:
            ok = bool(np.isfinite(v.to_numpy(dtype=float)).all())
        if not ok:
            bad.append(col)
    return {"rows": len(records), "expected_rows": n_expected, "non_finite_columns": bad, "complete": len(records) == n_expected and not bad}


def stack_records(stacks: dict[str, Stack], applicable: str) -> pd.DataFrame:
    """One row per host: the validation stack is applicable, every unsourced construction is not applicable with its gap."""
    rows = []
    for sid, st in stacks.items():
        if sid == applicable:
            rows.append({"stack": sid, "target": st.target, "host": "validation", "applicable": True, "status": st.status, "layers": len(st.layers),
                         "reason": "HST-like Al-FEP over thin Kapton construction the depth chain was fitted on"})
            continue
        for host in st.hosts or ["none"]:
            rows.append({"stack": sid, "target": st.target, "host": host, "applicable": False, "status": st.status, "layers": len(st.layers),
                         "reason": f"not applicable: {st.gap or 'construction differs from the HST-like Al-FEP over thin Kapton blanket'}"})
    return pd.DataFrame(rows)
