"""MLI damage model v2: the v1 debris-cloud Monte Carlo with crater against through-hole decided by the Neish-Kibe 2001 multiwall limit.

Layer 1 keeps the v1 rule. Behind it a perforating cloud opens a through-hole at layer i only when the equation 1 limit
Fmax of its first-layer equivalent diameter reaches the cumulative thickness of layers 1..i; otherwise it leaves a crater
when it still exceeds the v1 crater threshold. Only the thickness fragmentation law is fitted. Validation is
leave-one-layer-out over the Bay 5 layers. Every constant comes from the facts table; every limit is a knob.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

from dtlib import mli_damage as md
from dtlib.mli_damage import PARAMS, Relations, Stack, _host, binned, detection, from_unit, kept_fraction, nk_hole_over_t, poisson_deviance, sample_population


def v2_knobs(run_mode: str) -> dict[str, Any]:
    """The v1 knobs restricted to the thickness law, with the per-fold search budget and the pre-registered gate thresholds."""
    full = run_mode == "full"
    knobs = md.mli_knobs(run_mode)
    knobs["laws"] = ["thickness"]
    knobs["refine_rounds"] = int(md.knob("DT_MLI_V2_FOLD_REFINE_ROUNDS", "4" if full else "1"))
    knobs["candidates"] = int(md.knob("DT_MLI_V2_FOLD_CANDIDATES", "4096" if full else "256"))
    knobs["gate_p_min"] = float(md.knob("DT_GATE_MLI_V2_P_MIN", "0.05"))
    knobs["fold_p_min"] = float(md.knob("DT_GATE_MLI_V2_FOLD_P_MIN", "0.00625"))
    knobs["multiwall_check_tol"] = float(md.knob("DT_MLI_V2_MULTIWALL_CHECK_TOL", "0.05"))
    return knobs


@dataclass
class Multiwall:
    v_exponent: float
    dp_exponent: float
    rho_exponent: float
    coefficient: float
    example_dp_um: float
    example_ratio: float
    example_thickness_um: float
    statement: str
    bumper: str
    example_check: float


def resolve_multiwall(config: dict[str, Any], facts: md.Facts, tol: float) -> Multiwall:
    """Equation 1 constants from the facts, refused when the worked example in the same source does not reproduce its stated ratio."""
    c = config["relations"]["multiwall_ballistic_limit"]
    dp, ratio, thick = facts.num(c["example_dp_um"]), facts.num(c["example_ratio"]), facts.num(c["example_thickness_um"])
    check = abs(dp / thick - ratio) / ratio
    if check > tol:
        raise ValueError(f"multiwall example dp/T {dp / thick:.4f} against stated {ratio} differs by {check:.3f} > tolerance {tol}")
    return Multiwall(facts.num(c["v_exponent"]), facts.num(c["dp_exponent"]), facts.num(c["rho_exponent"]), facts.num(c["coefficient"]),
                     dp, ratio, thick, str(facts.raw(c["statement"])), str(facts.raw(c["bumper"])), check)


def fmax_um(d_um, mw: Multiwall, rel: Relations, xp=np):
    """Equation 1 limit thickness in um for a reference-equivalent diameter at the Neish-Kibe reference speed and density, normal incidence."""
    return 1e4 * mw.coefficient * (xp.asarray(d_um) * 1e-4) ** mw.dp_exponent * rel.rho_ref_gcc ** mw.rho_exponent * rel.v_ref_kms ** mw.v_exponent


def propagate_v2(xp, thickness_um, d1_um, params: dict[str, Any], eps_d, eps_f, rel: Relations, mw: Multiwall, iters: int, layers: int | None = None) -> dict[str, list]:
    """The v1 layer recursion with the multiwall limit of the first-layer diameter gating through-holes behind layer 1."""
    n = len(thickness_um) if layers is None else layers
    d, footprint = d1_um, xp.zeros_like(d1_um)
    alive = xp.ones(d1_um.shape, dtype=bool)
    limit = fmax_um(d1_um, mw, rel, xp)
    cum = np.cumsum(np.asarray(thickness_um, dtype=np.float64))
    out = {"feature_um": [], "hole_um": [], "through": [], "crater": []}
    for i in range(n):
        t = float(thickness_um[i]); x = d / t
        if i == 0:
            through = alive & (x >= rel.c0)
            crater = xp.zeros_like(through)
        else:
            through = alive & (x >= rel.c0) & (limit >= float(cum[i]))
            crater = alive & ~through & (x >= params["q_frac"] * rel.c0)
        hole = t * nk_hole_over_t(x, rel, xp, iters) * through
        feature = xp.where(through, xp.maximum(hole, footprint), xp.where(crater, footprint, 0))
        for key, value in (("feature_um", feature), ("hole_um", hole), ("through", through), ("crater", crater)):
            out[key].append(value)
        d = xp.where(through, kept_fraction(xp, params["law"], params["frag"], t, d) * xp.maximum(d - rel.c0 * t, 0) * xp.exp(params["sigma_d"] * eps_d[i]), 0)
        footprint = xp.where(through, params["g"] * feature * xp.exp(params["sigma_f"] * eps_f[i]), 0)
        alive = through
    return out


def fit_statistics_v2(xp, stack: Stack, rel: Relations, mw: Multiwall, obs: pd.DataFrame, labels: list[str], edges, params: dict[str, Any], u, eps_d, eps_f, knobs: dict, fit_layers: list[int]):
    """The v1 fit deviance over any set of fit layers, with the v2 recursion."""
    t = stack.thickness_um
    d1 = sample_population(xp, u[None, :], params["s"], rel.c0 * float(t[0]))
    out = propagate_v2(xp, t, d1, params, eps_d, eps_f, rel, mw, knobs["nk_iters"], layers=max(fit_layers))
    th, cr = detection(out, rel, xp)
    nb = len(labels)
    norm = float(obs.loc[1, "Through-Holes"]) / xp.maximum(th[0].sum(axis=1), 1.0)
    floor = knobs["mc_floor"] * norm
    dev = xp.zeros(d1.shape[0])
    tail = xp.asarray(tail_bins(rel, edges, nb))
    for layer in fit_layers:
        i = layer - 1
        e_th = binned(xp, out["feature_um"][i], th[i], edges, nb) * norm[:, None]
        if layer == 1:
            o = obs.loc[1, labels].to_numpy(float)[_host(tail)]
            dev = dev + poisson_deviance(xp, o, e_th[:, tail] + floor[:, None]); continue
        e_cr = binned(xp, out["feature_um"][i], cr[i], edges, nb) * norm[:, None]
        dev = dev + poisson_deviance(xp, obs.loc[layer, labels].to_numpy(float), e_th + e_cr + floor[:, None])
        n_th, n_cr = e_th.sum(axis=1) + floor, e_cr.sum(axis=1) + floor
        o_th, o_cr = float(obs.loc[layer, "Through-Holes"]), float(obs.loc[layer, "Craters"])
        p = n_th / (n_th + n_cr); n = o_th + o_cr
        dev = dev + 2 * ((o_th * math.log(o_th / n) if o_th else 0) - o_th * xp.log(p) + (o_cr * math.log(o_cr / n) if o_cr else 0) - o_cr * xp.log(1 - p))
    return dev, norm


def tail_bins(rel: Relations, edges, nb: int) -> list[int]:
    """Layer 1 bins above the largest layer 1 crater, where every feature is a through-hole."""
    return [b for b in range(nb) if edges[b] >= rel.crater_max_layer1_um]


def calibrate_v2(xp, stack: Stack, rel: Relations, mw: Multiwall, obs, labels, edges, knobs: dict, seed: int, fit_layers: list[int], progress=None) -> pd.DataFrame:
    """The v1 random search and shrinking resampling for the thickness law on an explicit fit-layer set."""
    law = "thickness"
    rs = xp.random.RandomState(seed)
    m = knobs["fit_impacts"]
    u = rs.uniform(1e-9, 1.0, size=m).astype(xp.float32)
    eps_d = rs.standard_normal((max(fit_layers), m)).astype(xp.float32)
    eps_f = rs.standard_normal((max(fit_layers), m)).astype(xp.float32)
    priors = knobs["priors"]

    def evaluate(z):
        devs = []
        for start in range(0, z.shape[0], knobs["candidate_chunk"]):
            zc = z[start:start + knobs["candidate_chunk"]]
            p = {k: v[:, None].astype(xp.float32) for k, v in from_unit(xp, zc, priors, law).items()}
            p["law"] = law
            dev, _ = fit_statistics_v2(xp, stack, rel, mw, obs, labels, edges, p, u, eps_d, eps_f, knobs, fit_layers)
            devs.append(dev)
        return xp.concatenate(devs)

    zs = [rs.uniform(0, 1, size=(knobs["candidates"], len(PARAMS)))]
    ds = [evaluate(zs[0])]
    rounds = [0] * knobs["candidates"]
    scale = 0.25
    for r in range(1, knobs["refine_rounds"] + 1):
        z_all, d_all = xp.concatenate(zs), xp.concatenate(ds)
        best = z_all[xp.argsort(d_all)[: knobs["refine_top"]]]
        per = max(1, knobs["candidates"] // knobs["refine_top"])
        z_new = xp.clip(xp.repeat(best, per, axis=0) + scale * rs.standard_normal((best.shape[0] * per, len(PARAMS))), 0, 1)
        zs.append(z_new)
        ds.append(evaluate(z_new))
        rounds += [r] * z_new.shape[0]
        if progress:
            progress(r, float(xp.concatenate(ds).min()), scale)
        scale *= knobs["refine_shrink"]
    z_all, d_all = xp.concatenate(zs), xp.concatenate(ds)
    table = pd.DataFrame({k: _host(v) for k, v in from_unit(xp, z_all, priors, law).items()})
    table["law"] = law
    table["deviance"] = _host(d_all)
    table["round"] = rounds
    return table


def predict_v2(xp, stack: Stack, rel: Relations, mw: Multiwall, obs, labels, edges, members: pd.DataFrame, knobs: dict, seed: int) -> dict[str, np.ndarray]:
    """The v1 ensemble prediction with the v2 recursion."""
    rs = xp.random.RandomState(seed + 1)
    t = stack.thickness_um
    n_layers, nb, m = len(t), len(labels), knobs["predict_impacts"]
    u = rs.uniform(1e-9, 1.0, size=m).astype(xp.float32)
    eps_d = rs.standard_normal((n_layers, m)).astype(xp.float32)
    eps_f = rs.standard_normal((n_layers, m)).astype(xp.float32)
    th_bins = np.zeros((len(members), n_layers, nb))
    cr_bins = np.zeros_like(th_bins)
    survival = np.zeros((len(members), n_layers + 1))
    full = np.zeros(len(members))
    perforated_hist = np.zeros((len(members), n_layers + 1))
    expected_impacts = np.zeros(len(members))
    chunk = knobs["predict_chunk"]
    for start in range(0, len(members), chunk):
        rows = members.iloc[start:start + chunk]
        p = {k: xp.asarray(rows[k].to_numpy(np.float32))[:, None] for k in PARAMS}
        p["law"] = str(rows.law.iloc[0])
        d1 = sample_population(xp, u[None, :], p["s"], rel.c0 * float(t[0]))
        out = propagate_v2(xp, t, d1, p, eps_d, eps_f, rel, mw, knobs["nk_iters"])
        th, cr = detection(out, rel, xp)
        norm = float(obs.loc[1, "Through-Holes"]) / xp.maximum(th[0].sum(axis=1), 1.0)
        sl = slice(start, start + len(rows))
        for i in range(n_layers):
            th_bins[sl, i] = _host(binned(xp, out["feature_um"][i], th[i], edges, nb) * norm[:, None])
            cr_bins[sl, i] = _host(binned(xp, out["feature_um"][i], cr[i], edges, nb) * norm[:, None])
        miss = xp.ones(d1.shape, dtype=xp.float32)
        surv = [xp.zeros(d1.shape[0])]
        for i in range(n_layers - 1, -1, -1):
            miss = miss * (1 - xp.clip(th[i] + cr[i], 0, 1))
            surv.append((1 - miss).mean(axis=1))
        survival[sl] = _host(xp.stack(surv[::-1], axis=1))[:, :n_layers + 1]
        depth = sum(o.astype(xp.int32) for o in out["through"])
        perforated_hist[sl] = _host(binned(xp, depth.astype(xp.float32), xp.ones(depth.shape, dtype=xp.float32), np.arange(n_layers + 2, dtype=np.float32) - 0.5, n_layers + 1)) / m
        full[sl] = _host(out["through"][-1].mean(axis=1))
        expected_impacts[sl] = _host(norm * m)
    return {"th_bins": th_bins, "cr_bins": cr_bins, "survival": survival, "full": full, "perforated_hist": perforated_hist, "impacts": expected_impacts}


def folds(layers: list[int]) -> list[dict[str, Any]]:
    """Fold 0 fits every layer (diagnostic); fold k holds out layer k and fits the rest."""
    out = [{"fold": 0, "holdout": None, "fit_layers": list(layers)}]
    out += [{"fold": k, "holdout": k, "fit_layers": [layer for layer in layers if layer != k]} for k in layers]
    return out


def holdout_cells(pred: dict[str, np.ndarray], obs: pd.DataFrame, labels: list[str], rel: Relations, edges, layer: int) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Member-wise expected through-hole and crater bins of the held-out layer and the observed counts the statistic compares."""
    i = layer - 1
    if layer == 1:
        tail = tail_bins(rel, edges, len(labels))
        return pred["th_bins"][:, i, tail], np.zeros_like(pred["th_bins"][:, i, tail]), obs.loc[1, labels].to_numpy(float)[tail], np.zeros(0)
    return pred["th_bins"][:, i], pred["cr_bins"][:, i], obs.loc[layer, labels].to_numpy(float), obs.loc[layer, ["Through-Holes", "Craters"]].to_numpy(float)


def fold_ppc(xp, rs, pred: dict[str, np.ndarray], obs, labels, rel: Relations, edges, layer: int, replicas: int) -> tuple[float, Any, dict[str, Any]]:
    """Posterior-predictive test of one held-out layer: observed statistic, replica statistics and a summary row."""
    e_th, e_cr, o_bins, o_split = holdout_cells(pred, obs, labels, rel, edges, layer)
    e_th, e_cr = xp.asarray(e_th, dtype=xp.float64), xp.asarray(e_cr, dtype=xp.float64)
    mean_th, mean_cr = e_th.mean(axis=0), e_cr.mean(axis=0)
    mean_bins = mean_th + mean_cr + 1e-12
    mean_split = xp.stack([mean_th.sum(), mean_cr.sum()]) + 1e-12
    pick = rs.randint(0, e_th.shape[0], size=replicas)
    r_th, r_cr = rs.poisson(e_th[pick]).astype(xp.float64), rs.poisson(e_cr[pick]).astype(xp.float64)
    ob, os_ = xp.asarray(o_bins, dtype=xp.float64), xp.asarray(o_split, dtype=xp.float64)
    d_obs = float(poisson_deviance(xp, ob[None, :], mean_bins[None, :])[0])
    d_rep = poisson_deviance(xp, r_th + r_cr, mean_bins[None, :])
    if os_.size:
        d_obs += float(poisson_deviance(xp, os_[None, :], mean_split[None, :])[0])
        d_rep = d_rep + poisson_deviance(xp, xp.stack([r_th.sum(axis=1), r_cr.sum(axis=1)], axis=1), mean_split[None, :])
    row = {"layer": layer, "cells": int(ob.size + os_.size), "observed_total": float(ob.sum()), "expected_total": float(mean_bins.sum()),
           "observed_through": float(os_[0]) if os_.size else float(ob.sum()), "expected_through": float(mean_th.sum()),
           "observed_craters": float(os_[1]) if os_.size else 0.0, "expected_craters": float(mean_cr.sum()),
           "deviance_observed": d_obs, "p_value": float((d_rep >= d_obs).mean())}
    return d_obs, d_rep, row


def depth_test(pred: dict[str, np.ndarray], deepest_obs: int) -> dict[str, float]:
    """The v1 deepest-feature two-sided p and the probability of no full-stack perforation in a Bay 5 record."""
    lam = pred["impacts"]
    p_le = np.exp(-lam * pred["survival"][:, deepest_obs])
    p_lt = np.exp(-lam * pred["survival"][:, deepest_obs - 1])
    return {"expected_perforating_impacts": float(lam.mean()), "p_deepest_le_observed": float(p_le.mean()), "p_deepest_ge_observed": float(1 - p_lt.mean()),
            "two_sided_p": float(min(1.0, 2 * min(p_le.mean(), 1 - p_lt.mean()))), "expected_full_perforations": float((lam * pred["full"]).mean()),
            "p_zero_full": float(np.exp(-lam * pred["full"]).mean())}
