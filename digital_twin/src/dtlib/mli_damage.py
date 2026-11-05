"""GPU Monte Carlo of a hypervelocity impactor through a multilayer insulation blanket, calibrated on flight-returned layer statistics.

Every layer holes by the published Neish-Kibe relation; the debris cloud loses mass and spreads layer to layer by a lumped
residual-diameter and footprint law whose constants are fitted on a declared split of a flight record and judged on the rest.
Blanket construction, relations and observations are read from a stack configuration whose entries point at catalog facts.
"""

from __future__ import annotations

import ast
import hashlib
import json
import math
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yaml

from dtlib import damage_sources


def knob(name: str, default: str) -> str:
    return os.environ.get(name, default)


def mli_knobs(run_mode: str) -> dict[str, Any]:
    """Search, ensemble, prediction and gate knobs with their documented defaults; test mode shrinks only the sample counts."""
    full = run_mode == "full"

    def bounds(name: str, default: str) -> tuple[float, float]:
        lo, hi = (float(v) for v in knob(name, default).split(":"))
        return lo, hi

    return {
        "fit_layers": [int(v) for v in knob("DT_MLI_FIT_LAYERS", "1,2").split(",")],
        "laws": knob("DT_MLI_FRAGMENTATION_LAWS", "constant,thickness").split(","),
        "fit_impacts": int(knob("DT_MLI_FIT_IMPACTS", "40000" if full else "4000")),
        "candidates": int(knob("DT_MLI_CANDIDATES", "8192" if full else "512")),
        "refine_rounds": int(knob("DT_MLI_REFINE_ROUNDS", "6" if full else "2")),
        "refine_top": int(knob("DT_MLI_REFINE_TOP", "64" if full else "16")),
        "refine_shrink": float(knob("DT_MLI_REFINE_SHRINK", "0.6")),
        "candidate_chunk": int(knob("DT_MLI_CANDIDATE_CHUNK", "128")),
        "predict_chunk": int(knob("DT_MLI_PREDICT_CHUNK", "8")),
        "ensemble_cl": float(knob("DT_MLI_ENSEMBLE_CL", "0.68")),
        "ensemble_max": int(knob("DT_MLI_ENSEMBLE_MAX", "256" if full else "32")),
        "predict_impacts": int(knob("DT_MLI_PREDICT_IMPACTS", "200000" if full else "20000")),
        "replicas": int(knob("DT_MLI_REPLICAS", "20000" if full else "2000")),
        "mc_floor": float(knob("DT_MLI_MC_FLOOR_IMPACTS", "0.5")),
        "nk_iters": int(knob("DT_MLI_NK_ITERS", "48")),
        "gate_p_min": float(knob("DT_GATE_MLI_P_MIN", "0.05")),
        "interval": float(knob("DT_MLI_INTERVAL", "0.95")),
        "priors": {
            "s": ("linear", bounds("DT_MLI_PRIOR_S", "0.3:6")),
            "frag_constant": ("log", bounds("DT_MLI_PRIOR_FRAG_CONSTANT", "0.02:1")),
            "frag_thickness": ("log", bounds("DT_MLI_PRIOR_FRAG_THICKNESS", "0.01:100")),
            "q_frac": ("log", bounds("DT_MLI_PRIOR_Q_FRAC", "0.001:1")),
            "g": ("log", bounds("DT_MLI_PRIOR_G", "0.3:30")),
            "sigma_d": ("linear", bounds("DT_MLI_PRIOR_SIGMA_D", "0:3")),
            "sigma_f": ("linear", bounds("DT_MLI_PRIOR_SIGMA_F", "0:3")),
        },
    }


PARAMS = ("s", "frag", "q_frac", "g", "sigma_d", "sigma_f")
LAWS = {"constant": "the cloud keeps a constant fraction frag of the unconsumed diameter at every layer",
        "thickness": "the kept fraction is exp(-frag T/d), so a film thin against the projectile barely fragments it and a thick one shatters it"}


class Facts:
    """Matched catalog facts addressed as [source_id, fact_id, group index]."""

    def __init__(self, facts_csv: Path):
        self.path = Path(facts_csv)
        self.table = pd.read_csv(self.path)

    def raw(self, ref: list) -> str:
        source, fact, index = ref
        rows = self.table[(self.table.source_id == source) & (self.table.fact == fact)]
        if rows.empty:
            raise LookupError(f"fact {source}.{fact} is not in {self.path}")
        return ast.literal_eval(rows["values"].iloc[0])[index]

    def num(self, ref: list) -> float:
        return float(str(self.raw(ref)).replace(",", ""))

    def page(self, ref: list) -> int:
        rows = self.table[(self.table.source_id == ref[0]) & (self.table.fact == ref[1])]
        return int(rows.page.iloc[0])


@dataclass
class Layer:
    index: int
    role: str
    material: str
    thickness_um: float
    morphology: str
    refs: dict[str, list]


@dataclass
class Stack:
    stack_id: str
    target: str
    status: str
    hosts: list[str]
    layers: list[Layer] = field(default_factory=list)
    known: dict[str, str] = field(default_factory=dict)
    gap: str = ""

    @property
    def thickness_um(self) -> np.ndarray:
        return np.array([layer.thickness_um for layer in self.layers], dtype=np.float32)


@dataclass
class Relations:
    c0: float
    a: float
    b: float
    v_ref_kms: float
    rho_ref_gcc: float
    projectile_ref: str
    ith: dict[str, float]
    oth: dict[str, float]
    clean_hole_ratio: float
    th_complete_um: float
    crater_limits_um: list[float]
    crater_weights: list[float]
    crater_max_layer1_um: float
    crack_material: str
    crack_thickness_um: float
    crack_statement: str
    eval_densities_gcc: list[float]


def load_config(path: Path) -> dict[str, Any]:
    return yaml.safe_load(Path(path).read_text(encoding="utf-8"))


def resolve_relations(config: dict[str, Any], facts: Facts) -> Relations:
    """Every relation constant read from its fact."""
    r = config["relations"]
    nk, comp, crack = r["neish_kibe"], r["completeness"], r["crack_evidence"]
    groups = [float(v) for v in comp["crater_sample_groups"]]
    return Relations(
        c0=facts.num(nk["constant"]), a=facts.num(nk["a"]), b=facts.num(nk["b"]),
        v_ref_kms=facts.num(nk["reference_speed_kms"]), rho_ref_gcc=facts.num(nk["reference_density_gcc"]), projectile_ref=str(facts.raw(nk["reference_projectile"])),
        ith={k: facts.num(v) for k, v in r["damage_equation"]["inner_through_hole"].items()},
        oth={k: facts.num(v) for k, v in r["damage_equation"]["outer_through_hole"].items()},
        clean_hole_ratio=facts.num(r["clean_hole_ratio"]),
        th_complete_um=facts.num(comp["through_hole_um"]),
        crater_limits_um=[facts.num(v) for v in comp["crater_um_by_sample_group"]],
        crater_weights=[g / sum(groups) for g in groups],
        crater_max_layer1_um=facts.num(r["crater_max_layer1_um"]),
        crack_material=str(facts.raw(crack["material"])), crack_thickness_um=facts.num(crack["thickness_um"]), crack_statement=str(facts.raw(crack["statement"])),
        eval_densities_gcc=[facts.num(v) for v in r["evaluation_densities_gcc"]],
    )


def resolve_stacks(config: dict[str, Any], facts: Facts) -> dict[str, Stack]:
    """Layer-by-layer constructions for every sourced stack and the gap record of every unsourced one."""
    stacks = {}
    for stack_id, spec in config["stacks"].items():
        stack = Stack(stack_id, spec["target"], spec["status"], list(spec.get("hosts", [])), gap=spec.get("gap", ""))
        stack.known = {k: str(facts.raw(v)) for k, v in (spec.get("known") or {}).items()}
        if spec["status"] == "sourced":
            c = spec["construction"]
            if c["layout"] != "outer_inner_outer":
                raise ValueError(f"{stack_id}: unknown layout {c['layout']}")
            total, inner_n = int(facts.num(c["total_layers"])), int(facts.num(c["inner"]["count"]))
            outer_n = total - inner_n
            if outer_n != 2:
                raise ValueError(f"{stack_id}: {total} layers less {inner_n} inner leaves {outer_n} outer layers; the outer_inner_outer layout needs two")
            o, i = c["outer"], c["inner"]
            outer = {"material": str(facts.raw(o["material"])), "thickness_um": facts.num(o["thickness_um"]), "morphology": str(facts.raw(o["morphology"]))}
            inner = {"material": str(facts.raw(i["material"])), "thickness_um": facts.num(i["thickness_um"]), "morphology": str(facts.raw(i["morphology"]))}
            roles = ["outer"] + ["inner"] * inner_n + ["outer"]
            for n, role in enumerate(roles, start=1):
                part, refs = (outer, o) if role == "outer" else (inner, i)
                stack.layers.append(Layer(n, role, part["material"], part["thickness_um"], part["morphology"], {k: v for k, v in refs.items() if isinstance(v, list)}))
        stacks[stack_id] = stack
    return stacks


def check_crack_evidence(stack: Stack, rel: Relations) -> dict[str, Any]:
    """Cracking applies only where the outer layer matches the flight-retrieved Al-FEP in material and thickness."""
    outer = stack.layers[0]
    match = outer.material == rel.crack_material and math.isclose(outer.thickness_um, rel.crack_thickness_um)
    return {"stack": stack.stack_id, "outer_material": outer.material, "outer_um": outer.thickness_um, "evidence_material": rel.crack_material,
            "evidence_um": rel.crack_thickness_um, "crack_eligible": bool(match), "evidence": rel.crack_statement}


def observed_table(table_csv: Path) -> tuple[pd.DataFrame, list[str], np.ndarray]:
    """Bay 5 Table 1 as bins by layer plus the per-layer totals, with bin edges derived from the row labels."""
    raw = pd.read_csv(table_csv)
    labels = [r for r in raw.row.unique() if r not in ("Total Features", "Through-Holes", "Craters")]
    edges = [0.0]
    for label in labels:
        if label.startswith("<"):
            edges.append(float(label[1:]) + 0.5)
        elif label.startswith(">"):
            edges.append(np.inf)
        else:
            edges.append(float(label.split("-")[1]) + 0.5)
    pivot = raw.pivot(index="layer", columns="row", values="count")
    return pivot[labels + ["Total Features", "Through-Holes", "Craters"]], labels, np.array(edges, dtype=np.float32)


def nk_hole_over_t_exact(x, rel: Relations, iters: int) -> np.ndarray:
    """Hole over thickness for projectile over thickness by bisection of Neish-Kibe equation 3 in float64; zero at or below c0."""
    x = np.asarray(x, dtype=np.float64)
    y = np.maximum(x - rel.c0, 0)
    lo, hi = y.copy(), y / (1 - rel.a ** rel.b) + 1e-12
    for _ in range(iters):
        mid = 0.5 * (lo + hi)
        below = damage_sources.neish_kibe_projectile_over_t(mid, rel.c0, rel.a, rel.b) < x
        lo, hi = np.where(below, mid, lo), np.where(below, hi, mid)
    return np.where(x > rel.c0, 0.5 * (lo + hi), 0)


_NK_TABLES: dict[tuple, tuple] = {}


def nk_hole_over_t(x, rel: Relations, xp, iters: int):
    """Neish-Kibe inverse on the device by log-log interpolation of an exact bisection table over the excess x - c0."""
    key = (rel.c0, rel.a, rel.b, iters, xp.__name__)
    if key not in _NK_TABLES:
        lo_e, hi_e, n = (float(v) for v in knob("DT_MLI_NK_TABLE", "-9:5:8192").split(":"))
        excess = np.logspace(lo_e, hi_e, int(n))
        h = nk_hole_over_t_exact(rel.c0 + excess, rel, iters)
        _NK_TABLES[key] = (xp.asarray(np.log(excess), dtype=xp.float32), xp.asarray(np.log(h), dtype=xp.float32))
    log_e, log_h = _NK_TABLES[key]
    excess = xp.maximum(x - rel.c0, 1e-30)
    return xp.where(x > rel.c0, xp.exp(xp.interp(xp.log(excess).astype(xp.float32), log_e, log_h)), 0)


def equivalent_diameter_um(dp_um, rho_gcc, v_kms, theta_rad, rel: Relations, xp=np):
    """Diameter of the Neish-Kibe reference projectile that opens the same outer through-hole, by the Table 2 exponents."""
    o = rel.oth
    vn = xp.maximum(v_kms * xp.cos(theta_rad), 1e-6)
    return dp_um * (rho_gcc / rel.rho_ref_gcc) ** (o["beta"] / o["alpha"]) * (vn / rel.v_ref_kms) ** (o["gamma"] / o["alpha"])


def oth_over_ith(dp_um, rho_gcc, v_kms, theta_rad, rel: Relations, xp=np):
    """Outer over inner through-hole diameter from the two Table 2 equations (dp in mm as the paper states)."""
    o, i = rel.oth, rel.ith
    dp_mm, vn = dp_um * 1e-3, xp.maximum(v_kms * xp.cos(theta_rad), 1e-6)
    return (o["c"] / i["c"]) * dp_mm ** (o["alpha"] - i["alpha"]) * rho_gcc ** (o["beta"] - i["beta"]) * vn ** (o["gamma"] - i["gamma"])


def crater_weight(f_um, rel: Relations, xp):
    """Expected detection of a crater feature over the samples, each complete to its stated limit."""
    w = 0
    for limit, weight in zip(rel.crater_limits_um, rel.crater_weights, strict=True):
        w = w + weight * (f_um >= limit)
    return w


def kept_fraction(xp, law: str, frag, t_um: float, d_um):
    """Fraction of the unconsumed diameter the cloud carries past a perforated layer under the named fragmentation law."""
    if law == "constant":
        return frag
    if law == "thickness":
        return xp.exp(-frag * t_um / xp.maximum(d_um, 1e-6))
    raise ValueError(f"unknown fragmentation law {law}")


def propagate(xp, thickness_um, d1_um, params: dict[str, Any], eps_d, eps_f, rel: Relations, iters: int, layers: int | None = None) -> dict[str, list]:
    """Carry the impactor and its debris cloud layer by layer; d1 and params broadcast, eps are (layers, impacts), params carry the law."""
    n = len(thickness_um) if layers is None else layers
    d, footprint = d1_um, xp.zeros_like(d1_um)
    alive = xp.ones(d1_um.shape, dtype=bool)
    out = {"feature_um": [], "hole_um": [], "through": [], "crater": []}
    for i in range(n):
        t = float(thickness_um[i])
        x = d / t
        through = alive & (x >= rel.c0)
        crater = xp.zeros_like(through) if i == 0 else alive & ~through & (x >= params["q_frac"] * rel.c0)
        hole = t * nk_hole_over_t(x, rel, xp, iters) * through
        feature = xp.where(through, xp.maximum(hole, footprint), xp.where(crater, footprint, 0))
        for key, value in (("feature_um", feature), ("hole_um", hole), ("through", through), ("crater", crater)):
            out[key].append(value)
        # the cloud leaving a perforated layer keeps a fraction of the diameter the layer did not consume and widens by g
        d = xp.where(through, kept_fraction(xp, params["law"], params["frag"], t, d) * xp.maximum(d - rel.c0 * t, 0) * xp.exp(params["sigma_d"] * eps_d[i]), 0)
        footprint = xp.where(through, params["g"] * feature * xp.exp(params["sigma_f"] * eps_f[i]), 0)
        alive = through
    return out


def detection(out: dict[str, list], rel: Relations, xp) -> tuple[list, list]:
    """Expected detection weight of the through-hole and crater feature on every layer."""
    th = [o & (f >= rel.th_complete_um) for o, f in zip(out["through"], out["feature_um"], strict=True)]
    cr = [c * crater_weight(f, rel, xp) for c, f in zip(out["crater"], out["feature_um"], strict=True)]
    return [v.astype(xp.float32) for v in th], [xp.asarray(v, dtype=xp.float32) for v in cr]


def sample_population(xp, u, s, d_min_um):
    """Perforating impactors above the outer-layer limit with a cumulative power-law size distribution of index s."""
    return d_min_um * u ** (-1.0 / s)


def binned(xp, values, weights, edges, nbins: int):
    """Per-candidate weighted histogram of (candidates, impacts) values into the table bins."""
    c = values.shape[0]
    idx = xp.clip(xp.searchsorted(xp.asarray(edges), values, side="right") - 1, 0, nbins - 1)
    flat = (xp.arange(c)[:, None] * nbins + idx).ravel()
    return xp.bincount(flat, weights=weights.ravel(), minlength=c * nbins).reshape(c, nbins)


def poisson_deviance(xp, obs, exp_):
    obs = xp.asarray(obs, dtype=xp.float64)
    term = xp.where(obs > 0, obs * xp.log(xp.where(obs > 0, obs, 1) / exp_), 0)
    return 2 * xp.sum(exp_ - obs + term, axis=-1)


def fit_statistics(xp, stack: Stack, rel: Relations, obs: pd.DataFrame, labels: list[str], edges, params: dict[str, Any], u, eps_d, eps_f, knobs: dict, fit_layers: list[int]):
    """Deviance of every candidate on the fit split: the through-hole-only tail of layer 1 and the bins and type split of later fit layers."""
    t = stack.thickness_um
    d_min = rel.c0 * float(t[0])
    d1 = sample_population(xp, u[None, :], params["s"], d_min)
    out = propagate(xp, t, d1, params, eps_d, eps_f, rel, knobs["nk_iters"], layers=max(fit_layers))
    th, cr = detection(out, rel, xp)
    nb, m = len(labels), u.shape[0]
    norm = float(obs.loc[1, "Through-Holes"]) / xp.maximum(th[0].sum(axis=1), 1.0)
    floor = knobs["mc_floor"] * norm
    dev = xp.zeros(d1.shape[0])
    # layer 1 bins above the largest published crater hold only through-holes
    tail = xp.asarray([b for b in range(nb) if edges[b] >= rel.crater_max_layer1_um])
    for layer in fit_layers:
        i = layer - 1
        e_th = binned(xp, out["feature_um"][i], th[i], edges, nb) * norm[:, None]
        if layer == 1:
            o = obs.loc[1, labels].to_numpy(float)[_host(tail)]
            dev = dev + poisson_deviance(xp, o, e_th[:, tail] + floor[:, None])
            continue
        e_cr = binned(xp, out["feature_um"][i], cr[i], edges, nb) * norm[:, None]
        dev = dev + poisson_deviance(xp, obs.loc[layer, labels].to_numpy(float), e_th + e_cr + floor[:, None])
        n_th, n_cr = e_th.sum(axis=1) + floor, e_cr.sum(axis=1) + floor
        o_th, o_cr = float(obs.loc[layer, "Through-Holes"]), float(obs.loc[layer, "Craters"])
        p = n_th / (n_th + n_cr)
        n = o_th + o_cr
        dev = dev + 2 * ((o_th * math.log(o_th / n) if o_th else 0) - o_th * xp.log(p) + (o_cr * math.log(o_cr / n) if o_cr else 0) - o_cr * xp.log(1 - p))
    return dev, norm, m


def prior_of(name: str, law: str, priors: dict) -> tuple:
    return priors[f"frag_{law}"] if name == "frag" else priors[name]


def to_unit(xp, raw: dict[str, Any], priors: dict, law: str) -> Any:
    cols = []
    for name in PARAMS:
        kind, (lo, hi) = prior_of(name, law, priors)
        v = raw[name]
        cols.append((xp.log(v) - math.log(lo)) / (math.log(hi) - math.log(lo)) if kind == "log" else (v - lo) / (hi - lo))
    return xp.stack(cols, axis=1)


def from_unit(xp, z, priors: dict, law: str) -> dict[str, Any]:
    out = {}
    for j, name in enumerate(PARAMS):
        kind, (lo, hi) = prior_of(name, law, priors)
        zj = xp.clip(z[:, j], 0, 1)
        out[name] = xp.exp(math.log(lo) + zj * (math.log(hi) - math.log(lo))) if kind == "log" else lo + zj * (hi - lo)
    return out


def calibrate(xp, stack: Stack, rel: Relations, obs, labels, edges, knobs: dict, seed: int, law: str, progress=None) -> pd.DataFrame:
    """Random search then shrinking resampling around the best candidates, all on common random numbers; returns every candidate's deviance."""
    rs = xp.random.RandomState(seed)
    fit_layers = knobs["fit_layers"]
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
            dev, _, _ = fit_statistics(xp, stack, rel, obs, labels, edges, p, u, eps_d, eps_f, knobs, fit_layers)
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


def _host(v):
    return v.get() if hasattr(v, "get") else np.asarray(v)


def ensemble(candidates: pd.DataFrame, knobs: dict, seed: int) -> tuple[pd.DataFrame, float]:
    """Candidates within the chi-square band of the minimum deviance, thinned to the ensemble cap."""
    from scipy.stats import chi2

    band = float(chi2.ppf(knobs["ensemble_cl"], df=len(PARAMS)))
    keep = candidates[candidates.deviance <= candidates.deviance.min() + band].sort_values("deviance")
    if len(keep) > knobs["ensemble_max"]:
        keep = pd.concat([keep.iloc[:1], keep.iloc[1:].sample(knobs["ensemble_max"] - 1, random_state=seed)])
    return keep.reset_index(drop=True), band


def predict(xp, stack: Stack, rel: Relations, obs, labels, edges, members: pd.DataFrame, knobs: dict, seed: int) -> dict[str, np.ndarray]:
    """Expected Bay 5 counts per member on fresh random numbers: bins by layer and type, the deepest-detected-feature survival and full perforation."""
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
        out = propagate(xp, t, d1, p, eps_d, eps_f, rel, knobs["nk_iters"])
        th, cr = detection(out, rel, xp)
        norm = float(obs.loc[1, "Through-Holes"]) / xp.maximum(th[0].sum(axis=1), 1.0)
        sl = slice(start, start + len(rows))
        for i in range(n_layers):
            th_bins[sl, i] = _host(binned(xp, out["feature_um"][i], th[i], edges, nb) * norm[:, None])
            cr_bins[sl, i] = _host(binned(xp, out["feature_um"][i], cr[i], edges, nb) * norm[:, None])
        # probability that the deepest detected feature of one impact lies at layer L or deeper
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


def impact_records(xp, stack: Stack, rel: Relations, params: dict[str, float], dp_um, rho_gcc, v_kms, theta_rad, seed: int, iters: int) -> pd.DataFrame:
    """Per-impact output: per-layer hole and feature sizes, penetration depth, petal geometry, crack eligibility and exposed area."""
    rs = xp.random.RandomState(seed)
    t = stack.thickness_um
    n = len(dp_um)
    d_eq = equivalent_diameter_um(xp.asarray(dp_um, dtype=xp.float32), xp.asarray(rho_gcc, dtype=xp.float32), xp.asarray(v_kms, dtype=xp.float32), xp.asarray(theta_rad, dtype=xp.float32), rel, xp)
    eps_d = rs.standard_normal((len(t), n)).astype(xp.float32)
    eps_f = rs.standard_normal((len(t), n)).astype(xp.float32)
    out = propagate(xp, t, d_eq[None, :], {k: (v if k == "law" else float(v)) for k, v in params.items()}, eps_d, eps_f, rel, iters)
    holes = _host(xp.stack([h[0] for h in out["hole_um"]], axis=1))
    features = _host(xp.stack([f[0] for f in out["feature_um"]], axis=1))
    through = _host(xp.stack([o[0] for o in out["through"]], axis=1))
    crater = _host(xp.stack([c[0] for c in out["crater"]], axis=1))
    perforated = np.cumprod(through, axis=1).sum(axis=1)
    deepest = np.where(crater.any(axis=1), crater.argmax(axis=1) + 1, perforated)
    ratio = _host(oth_over_ith(xp.asarray(dp_um, dtype=xp.float32), xp.asarray(rho_gcc, dtype=xp.float32), xp.asarray(v_kms, dtype=xp.float32), xp.asarray(theta_rad, dtype=xp.float32), rel, xp))
    outer = stack.layers[0]
    petaled = through[:, 0] & outer.morphology.startswith("petal") & (_host(d_eq) / outer.thickness_um < rel.clean_hole_ratio)
    ith = holes[:, 0]
    # above about a millimetre the two Table 2 fits cross and the ratio falls below one, outside the test campaign; no ripping zone is drawn there
    oth = np.where(petaled, ith * np.maximum(ratio, 1.0), ith)
    # area visible from outside down to each layer through the coaxial holes above it, at normal view
    min_open = np.minimum.accumulate(np.where(through, holes, 0.0), axis=1)
    exposed_next = np.where(perforated > 0, np.pi / 4 * min_open[np.arange(n), np.maximum(perforated - 1, 0)] ** 2, 0.0)
    crack = check_crack_evidence(stack, rel)["crack_eligible"]
    return pd.DataFrame({
        "dp_um": np.asarray(dp_um), "rho_gcc": np.asarray(rho_gcc), "v_kms": np.asarray(v_kms), "theta_deg": np.degrees(np.asarray(theta_rad)), "d_equiv_um": _host(d_eq),
        "perforated_layers": perforated, "deepest_feature_layer": deepest, "full_perforation": perforated == len(t),
        "hole_um_by_layer": [list(map(float, r)) for r in holes], "feature_um_by_layer": [list(map(float, r)) for r in features],
        "petaled": petaled, "oth_over_ith_eq1": ratio, "ith_um": ith, "oth_um": oth, "petal_length_um": np.where(petaled, (oth - ith) / 2, 0.0), "petal_count": np.nan,
        "crack_eligible": crack & through[:, 0], "open_area_layer1_mm2": np.pi / 4 * ith**2 * 1e-6, "exposed_underlying_area_mm2": exposed_next * 1e-6,
    })


def identity(*paths: Path, extra: dict | None = None) -> str:
    """Cache key over input bytes and knobs."""
    h = hashlib.sha256()
    for p in paths:
        h.update(Path(p).read_bytes())
    h.update(json.dumps(extra or {}, sort_keys=True, default=str).encode())
    return h.hexdigest()
