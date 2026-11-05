# %% [markdown]
# # 1. MLI Impact Damage V3
# Model the outer blanket layer with Neish-Kibe 2001 equation 3 and the Bay 5 Table 2 petal equations over a bracketed impact-condition distribution, and the inner layers with an empirical depth chain: each through-hole leaves one feature on the next layer and a feature is a through-hole with continuation probability p(i) = p2 exp(-kappa (i - 2)).
#
# ## Contents
# - [1. MLI Impact Damage V3](#1-mli-impact-damage-v3)
# - [2. Setup & Parameters](#2-setup--parameters)
# - [3. Pre-Registration Check](#3-pre-registration-check)
# - [4. Inputs & Formula Check](#4-inputs--formula-check)
# - [5. Layer 1 Tail](#5-layer-1-tail)
# - [6. Depth Chain](#6-depth-chain)
# - [7. Leave-One-Layer-Out](#7-leave-one-layer-out)
# - [8. Depth & Full Perforation](#8-depth--full-perforation)
# - [9. Per-Impact Records](#9-per-impact-records)
# - [10. Gaps, Gates & Summary](#10-gaps-gates--summary)
#
# **Goal:** test the pre-registered v3 forms against the Hubble Bay 5 record and emit per-impact damage records for the HST-like stack only.
# **Nature of the test:** the Bay 5 counts were inspected while the model was formed, so every gate is cross-validation and posterior-predictive checking on data already seen, not a blind test.
# **Validity:** the depth chain describes one flight-returned HST-like aluminised FEP over thin Kapton blanket; JWST and Roman stacks receive not-applicable records.
# **Acceptance:** the thresholds committed in the protocol before the first run; every gate is reported whether it passes or fails.

# %% [markdown]
# ## 2. Setup & Parameters
# Load the libraries, read the knobs, assert the scheduled GPU and start the compute sampler.

# %% [markdown]
# ### 2.1 Imports
# Load the file, table, plotting and GPU APIs this notebook uses.

# %%
# Load the libraries this experiment uses, each with its role.
print('[mli_damage_v3] Load the libraries this experiment uses, each with its role', flush=True)
import json  # sidecars and the summary
import os  # documented knobs
import pickle  # stage checkpoints
import subprocess  # device and git queries
import sys  # interpreter version
import time  # elapsed time
from pathlib import Path  # artifact paths

import cupy as cp  # GPU grid posteriors and Monte Carlo chains
import matplotlib.pyplot as plt  # figures
import numpy as np  # host arrays
import pandas as pd  # tables
import psutil  # host resources
import yaml  # experiment record
from IPython.display import display  # tables
from tqdm.auto import tqdm  # loop progress

from dtlib.run import file_age_s  # cache age of a reused artifact
from dtlib import mli_damage as md  # v1 relations, stack resolution and table reader
from dtlib import mli_damage_v2 as m2  # equation 1 constants and the layer 1 tail bins
from dtlib import mli_damage_v3 as m3  # the v3 outer physics and depth chain
from dtlib import telemetry  # background compute sampler

print(f"[mli3 imports] python={sys.version.split()[0]} numpy={np.__version__} pandas={pd.__version__} cupy={cp.__version__} v3={m3.__file__}", flush=True)

# %% [markdown]
# ### 2.2 Parameters
# The model knobs come from `mli_damage_v3.v3_knobs`; inputs and cadence follow. Test mode shrinks only the replica, chain and record counts.

# %%
# Resolve the parameters and the output tree.
RUN_MODE = os.environ.get("DT_RUN_MODE", "full")
SEED = int(os.environ.get("DT_SEED", "50"))
PACKAGE_ROOT = Path(os.environ.get("DT_PACKAGE_ROOT", Path.cwd()))
ATTEMPT_ROOT = Path(os.environ["DT_ATTEMPT_ROOT"])
SOURCES_ATTEMPT = Path(os.environ["DT_DAMAGE_SOURCES_ATTEMPT"])
STACKS_REL = os.environ.get("DT_MLI_STACKS", "config/damage/mli_stacks_v3.yaml")
STACKS_CONFIG = PACKAGE_ROOT / STACKS_REL
PREREG_COMMIT = os.environ.get("DT_MLI_V3_PREREG_COMMIT", "")
PROTOCOL_REL = "research/studies/semantics_zones_anomalies/protocols/mli_damage_v3.md"
EXPERIMENT_REL = "research/studies/semantics_zones_anomalies/experiments/mli_damage_v3.yaml"
FROZEN = ["research/studies/semantics_zones_anomalies/protocols/mli_damage_v3.md", "config/damage/mli_stacks_v3.yaml", EXPERIMENT_REL]
EXPECTED_GPUS = int(os.environ.get("DT_EXPECTED_GPUS", "1"))
POLL_S = float(os.environ.get("DT_SOURCES_POLL_S", "5"))
KNOBS = m3.v3_knobs(RUN_MODE)
OUTPUT_ROOT = ATTEMPT_ROOT / "outputs"
TABLES, FIGURES, CHECKPOINTS = OUTPUT_ROOT / "tables", OUTPUT_ROOT / "figures", ATTEMPT_ROOT / "checkpoints"
for folder in tqdm((TABLES, FIGURES, CHECKPOINTS), desc="folders"):
    folder.mkdir(parents=True, exist_ok=True)
started = time.perf_counter()
np.random.seed(SEED)
cp.random.seed(SEED)
print(f"[mli3 params] run_mode={RUN_MODE} seed={SEED} attempt={ATTEMPT_ROOT} sources={SOURCES_ATTEMPT.name} stacks={STACKS_CONFIG} prereg={PREREG_COMMIT or 'unset'}", flush=True)
print(f"[mli3 params] knobs={ {k: v for k, v in KNOBS.items() if k != 'gates'} }", flush=True)
print(f"[mli3 params] gates={KNOBS['gates']}", flush=True)

# %% [markdown]
# ### 2.3 Device & Compute Sampler
# Assert the scheduled GPU against the expected count and start sampling CPU, memory, device, disk and network.

# %%
# Check the allocation and start the sampler.
count = cp.cuda.runtime.getDeviceCount()
props = cp.cuda.runtime.getDeviceProperties(0)
smi = subprocess.run(["nvidia-smi", "--query-gpu=uuid,name,memory.total", "--format=csv,noheader"], capture_output=True, text=True, check=True).stdout.strip()
print(f"[mli3 device] job={os.environ.get('SLURM_JOB_ID', 'absent')} detected={count} expected={EXPECTED_GPUS} device={props['name'].decode()} vram_gib={props['totalGlobalMem'] / 2**30:.1f} cuda_runtime={cp.cuda.runtime.runtimeGetVersion()} smi='{smi}'", flush=True)
if count != EXPECTED_GPUS:
    raise SystemExit(f"detected {count} GPUs, expected {EXPECTED_GPUS}")
sampler = telemetry.Sampler(interval_s=POLL_S).start()
sampler.set_phase("prereg")
print(f"[mli3 compute] sampling every {POLL_S} s cpus={psutil.cpu_count()} ram_gib={psutil.virtual_memory().total / 2**30:.0f}", flush=True)

# %% [markdown]
# ## 3. Pre-Registration Check
# Refuse to run unless the pre-registration commit is set and is an ancestor of the checkout, the frozen protocol, stack configuration and experiment record equal that commit, and the gate block equals the gate knobs in use.

# %%
# Verify the pre-registered files and thresholds.
def git(*args):
    """Run git in the package and return stdout, failing loudly."""
    return subprocess.run(["git", *args], cwd=PACKAGE_ROOT, capture_output=True, text=True, check=True).stdout.strip()


if not PREREG_COMMIT:
    raise SystemExit("refused: DT_MLI_V3_PREREG_COMMIT is unset")
head = git("rev-parse", "HEAD")
git("cat-file", "-e", f"{PREREG_COMMIT}^{{commit}}")
ancestor = subprocess.run(["git", "merge-base", "--is-ancestor", PREREG_COMMIT, head], cwd=PACKAGE_ROOT).returncode == 0
diff = subprocess.run(["git", "diff", "--quiet", PREREG_COMMIT, "--", *FROZEN], cwd=PACKAGE_ROOT).returncode
dirty = git("status", "--porcelain", "--", *FROZEN)
print(f"[mli3 prereg] head={head} prereg={PREREG_COMMIT} ancestor={ancestor} frozen unchanged={diff == 0} worktree clean={not dirty}", flush=True)
if not ancestor or diff != 0 or dirty:
    raise SystemExit(f"refused: pre-registered files differ from {PREREG_COMMIT} (ancestor={ancestor}, diff exit {diff}, dirty={dirty!r})")
registered = yaml.safe_load((PACKAGE_ROOT / EXPERIMENT_REL).read_text())["gates"]
facts = md.Facts(SOURCES_ATTEMPT / "outputs/tables/facts.csv")
config = md.load_config(STACKS_CONFIG)
deepest_obs = int(facts.num(config["observations"]["deepest_feature_layer"]))
prereg = pd.DataFrame(m3.gate_mismatches(registered, KNOBS["gates"], deepest_obs))
display(prereg)
if not prereg.match.all():
    raise SystemExit(f"refused: gate knobs differ from the pre-registered thresholds: {prereg[~prereg.match].to_dict(orient='records')}")
print(f"[mli3 prereg] all {len(prereg)} registered gate values match the knobs in use", flush=True)

# %% [markdown]
# ### 3.1 Stage Checkpoints
# Every expensive stage caches its result under a key over the input bytes, the knobs, the seed and the model source, so a rerun resumes finished stages.

# %%
# Define the cache key and the checkpoint helper.
CACHE_KEY = md.identity(SOURCES_ATTEMPT / "outputs/tables/facts.csv", SOURCES_ATTEMPT / "outputs/tables" / config["observations"]["table"], STACKS_CONFIG, Path(m3.__file__), Path(md.__file__), Path(m2.__file__),
                        extra={"knobs": KNOBS, "seed": SEED, "run_mode": RUN_MODE, "prereg": PREREG_COMMIT})


def cached(name, compute):
    """Load a finished stage from its checkpoint or compute and store it, printing hit or miss."""
    path = CHECKPOINTS / f"{name}__{CACHE_KEY[:16]}.pkl"
    if path.exists():
        age = file_age_s(path)
        print(f"[mli3 cache] hit {name} key={CACHE_KEY[:16]} path={path} age_s={age:.0f}", flush=True)
        return pickle.loads(path.read_bytes())
    print(f"[mli3 cache] miss {name} key={CACHE_KEY[:16]}; computing", flush=True)
    t0 = time.perf_counter()
    value = compute()
    tmp = path.with_suffix(".tmp")
    tmp.write_bytes(pickle.dumps(value))
    tmp.replace(path)
    print(f"[mli3 cache] stored {name} in {time.perf_counter() - t0:.2f} s at {path}", flush=True)
    return value


print(f"[mli3 cache] key={CACHE_KEY} checkpoints={CHECKPOINTS}", flush=True)

# %% [markdown]
# ## 4. Inputs & Formula Check
# Read the relations, the Bay 5 stack and table from the catalog attempt, and check equation 1 against its worked example.

# %% [markdown]
# ### 4.1 Relations, Stack & Table
# The v1 relation and stack resolution are reused; the table is audited row by row.

# %%
# Resolve relations, stacks and observations.
sampler.set_phase("inputs")
rel = md.resolve_relations(config, facts)
stacks = md.resolve_stacks(config, facts)
bay5 = stacks[config["observations"]["stack"]]
L = len(bay5.layers)
table_path = SOURCES_ATTEMPT / "outputs/tables" / config["observations"]["table"]
obs, labels, edges = md.observed_table(table_path)
no_full = int(facts.num(config["observations"]["no_full_penetration_layers"]))
layers, th, feats = m3.layer_counts(obs)
consistent = ((obs[labels].sum(axis=1) == obs["Total Features"]) & (obs["Through-Holes"] + obs["Craters"] == obs["Total Features"])).all()
obs.to_csv(TABLES / "observed.csv")
print(f"[mli3 inputs] facts={facts.path} rows={len(facts.table)} table={table_path} sha256={md.identity(table_path)[:16]}", flush=True)
print(f"[mli3 inputs] stack {bay5.stack_id} {L} layers, thicknesses {bay5.thickness_um.tolist()}, outer {bay5.layers[0].material} {bay5.layers[0].morphology}", flush=True)
print(f"[mli3 inputs] layers {layers.tolist()} through-holes {th.tolist()} features {feats.tolist()}; consistent={bool(consistent)}; deepest {deepest_obs}, no full penetration of {no_full}", flush=True)
if not consistent or no_full != L:
    raise SystemExit(f"Bay 5 table inconsistent ({consistent}) or no-full-penetration layers {no_full} differ from the stack {L}")
display(obs)

# %% [markdown]
# ### 4.2 Equation 1 Worked Example
# Evaluate Neish-Kibe 2001 equation 1 at the worked-example diameter, the reference glass density and speed, at normal incidence, and compare with the stated combined thickness.

# %%
# Run the formula check.
mw = m2.resolve_multiwall(config, facts, KNOBS["gates"]["formula_tol"])
fc = m3.formula_check(mw, rel)
pd.DataFrame([fc]).to_csv(TABLES / "formula_check.csv", index=False)
print(f"[mli3 formula] Fmax = {mw.coefficient} dp^{mw.dp_exponent} rho^{mw.rho_exponent} (V cos theta)^{mw.v_exponent} cgs", flush=True)
print(f"[mli3 formula] dp={fc['dp_um']} um rho={fc['rho_gcc']} g/cm3 v={fc['v_kms']} km/s theta=0: T={fc['eq1_thickness_um']:.2f} um against stated {fc['stated_thickness_um']} um, relative difference {fc['relative_difference']:.5f} (tolerance {KNOBS['gates']['formula_tol']})", flush=True)
display(pd.DataFrame([fc]))

# %% [markdown]
# ## 5. Layer 1 Tail
# Fit the Pareto index s of reference-equivalent diameters on the layer 1 bins above the largest layer 1 crater, conditioned on holes above the completeness limit, on a CuPy grid.

# %% [markdown]
# ### 5.1 Tail Cells & Posterior
# The remainder cell holds the through-holes between the completeness limit and the first tail edge; the tail bins hold every feature above the largest crater.

# %%
# Fit the tail and run the in-sample posterior-predictive check.
sampler.set_phase("layer1_tail")
tail = m3.layer1_tail(obs, labels, edges, rel, bay5, KNOBS["c0"])
print(f"[mli3 tail] T1={tail.t_um} um d_min={tail.d_min_um:.2f} um d_complete={tail.d_complete_um:.2f} um hole edges {tail.hole_edges_um.tolist()} -> d edges {np.round(tail.d_edges_um, 2).tolist()} counts {tail.counts.tolist()} of {tail.n_through}", flush=True)
fit_s = cached("layer1_tail", lambda: m3.fit_tail(cp, tail, KNOBS, cp.random.RandomState(SEED + 1)))
hole_max = facts.num(config["observations"]["layer1_through_hole_max_um"])
p_max = m3.p_max_below(fit_s, tail, hole_max, rel)
tail_row = {"s_median": fit_s["s_median"], "s_lo": fit_s["s_lo"], "s_hi": fit_s["s_hi"], "s_map": fit_s["s_map"], "deviance_observed": fit_s["deviance_observed"], "p_value": fit_s["p_value"],
            "replicas": KNOBS["replicas"], "largest_hole_um": hole_max, "p_largest_at_or_below_observed": p_max, "cells_observed": fit_s["observed"].tolist(), "cells_expected": (fit_s["cells_mean"] * tail.n_through).tolist()}
pd.DataFrame([tail_row]).to_csv(TABLES / "layer1_tail.csv", index=False)
print(f"[mli3 tail] s median {fit_s['s_median']:.3f} [{fit_s['s_lo']:.3f}, {fit_s['s_hi']:.3f}] map {fit_s['s_map']:.3f}; deviance {fit_s['deviance_observed']:.3f} p={fit_s['p_value']:.4f}; P(max of {tail.n_through} <= {hole_max} um)={p_max:.4f}", flush=True)
display(pd.DataFrame([tail_row]))

# %% [markdown]
# ### 5.2 Tail Figure
# Plot the s posterior and the observed against expected tail cells.

# %%
# Draw the layer 1 tail figure.
print('[mli_damage_v3] Draw the layer 1 tail figure', flush=True)
figure, axes = plt.subplots(1, 2, figsize=(12, 4))
axes[0].plot(fit_s["s"], fit_s["weights"], color="#76b900")
axes[0].axvspan(fit_s["s_lo"], fit_s["s_hi"], alpha=0.15, color="#76b900")
axes[0].set_xlabel("Pareto index s")
axes[0].set_ylabel("posterior weight")
cells = ["remainder"] + [labels[b] for b in m2.tail_bins(rel, edges, len(labels))]
x = np.arange(len(cells))
axes[1].bar(x - 0.2, fit_s["observed"], 0.4, color="#3a3a3a", label="observed")
axes[1].bar(x + 0.2, fit_s["cells_mean"] * tail.n_through, 0.4, color="#76b900", label="posterior mean")
axes[1].set_xticks(x, cells)
axes[1].set_yscale("log")
axes[1].legend()
figure.tight_layout()
figure.savefig(FIGURES / "layer1_tail.png", dpi=110)
(FIGURES / "layer1_tail.sidecar.json").write_text(json.dumps({**tail_row, "cells": cells}, indent=2, default=float))
print(f"[mli3 tail] figure {FIGURES / 'layer1_tail.png'}", flush=True)
plt.show()

# %% [markdown]
# ## 6. Depth Chain
# Fit the layer 2 transmission and the continuation probability, and test the one-feature-per-through-hole hypothesis.

# %% [markdown]
# ### 6.1 Layer 2 Transmission
# tau2 has a Beta(1 + F2, 1 + TH1 - F2) posterior with an exact Clopper-Pearson interval.

# %%
# Fit tau2.
sampler.set_phase("chain_fit")
tr = m3.transmission(int(th[0]), int(feats[1]), KNOBS["interval"])
pd.DataFrame([tr]).to_csv(TABLES / "transmission.csv", index=False)
print(f"[mli3 tau2] F2={tr['f2']} of TH1={tr['th1']}: tau2 {tr['tau2_hat']:.4f}, posterior mean {tr['posterior_mean']:.4f} [{tr['posterior_lo']:.4f}, {tr['posterior_hi']:.4f}], Clopper-Pearson [{tr['cp_lo']:.4f}, {tr['cp_hi']:.4f}]", flush=True)
display(pd.DataFrame([tr]))

# %% [markdown]
# ### 6.2 Continuation Fit
# Binomial likelihood of through-holes given features on layers 2 to 8 over a CuPy grid of p2 and kappa, zero prior wherever p(i) exceeds one in the stack.

# %%
# Fit the continuation posterior on every observed inner layer.
chain_layers = [int(v) for v in layers if v >= 2]
post = cached("continuation", lambda: m3.continuation_posterior(cp, KNOBS, layers, th, feats, chain_layers, L))
cont = m3.summarize_posterior(post, KNOBS["interval"])
cont_rows = pd.DataFrame([{"layer": int(k), "features": int(f_), "through_holes": int(t_), "observed_p": t_ / f_, "fitted_p_map": min(1.0, cont["p2_map"] * np.exp(-cont["kappa_map"] * (k - 2)))}
                          for k, t_, f_ in zip(layers, th, feats, strict=True) if k >= 2])
pd.concat([pd.DataFrame([{**cont, "fit_layers": chain_layers, "grid": KNOBS["grid"], "kappa_range": KNOBS["kappa_range"]}]), cont_rows], ignore_index=True).to_csv(TABLES / "continuation.csv", index=False)
print(f"[mli3 continuation] p2 {cont['p2_median']:.4f} [{cont['p2_lo']:.4f}, {cont['p2_hi']:.4f}], kappa {cont['kappa_median']:.4f} [{cont['kappa_lo']:.4f}, {cont['kappa_hi']:.4f}], map ({cont['p2_map']:.4f}, {cont['kappa_map']:.4f}); P(kappa > 0) = {cont['p_kappa_positive']:.4f}", flush=True)
display(cont_rows.round(4))

# %% [markdown]
# ### 6.3 One Feature Per Through-Hole
# Compare features on layers 3 to 8 with through-holes on layers 2 to 7, with the exact conditional binomial interval of the ratio and the chi-square dispersion of the per-layer ratios.

# %%
# Test the one-feature hypothesis and draw the continuation figure.
print('[mli_damage_v3] Test the one-feature hypothesis and draw the continuation figure', flush=True)
of = m3.one_feature(layers, th, feats, KNOBS["gates"]["one_feature_ci"])
pd.DataFrame([{k: v for k, v in of.items() if k != "pairs"} | {"pairs": json.dumps(of["pairs"])}]).to_csv(TABLES / "one_feature.csv", index=False)
print(f"[mli3 one_feature] features {of['features_next']} / through-holes {of['through_holes']} = {of['ratio']:.4f} [{of['ratio_lo']:.4f}, {of['ratio_hi']:.4f}]; chi2 {of['chi2']:.4f} dof {of['dof']} p={of['dispersion_p']:.4f}; pairs {of['pairs']}", flush=True)
figure, axes = plt.subplots(1, 2, figsize=(12, 4))
w = m3._host(post["w"])
axes[0].contourf(m3._host(post["kappa"]), m3._host(post["p2"]), w, levels=20, cmap="Greens")
axes[0].axvline(0, color="#3a3a3a", ls="--")
axes[0].set_xlabel("kappa")
axes[0].set_ylabel("p2")
ks = np.arange(2, L + 1)
draws_p2, draws_k = (m3._host(v) for v in m3.draw_posterior(cp, cp.random.RandomState(SEED + 4), post, 4000))
band = np.quantile(np.minimum(1, draws_p2[:, None] * np.exp(-draws_k[:, None] * (ks[None, :] - 2))), [0.025, 0.5, 0.975], axis=0)
axes[1].fill_between(ks, band[0], band[2], color="#76b900", alpha=0.2)
axes[1].plot(ks, band[1], color="#76b900", label="posterior p(i)")
axes[1].errorbar(cont_rows.layer, cont_rows.observed_p, fmt="o", color="#3a3a3a", label="TH / F observed")
axes[1].set_xlabel("layer")
axes[1].set_ylabel("continuation probability")
axes[1].legend()
figure.tight_layout()
figure.savefig(FIGURES / "continuation.png", dpi=110)
(FIGURES / "continuation.sidecar.json").write_text(json.dumps({**cont, "observed": cont_rows.to_dict(orient="records"), "band_layers": ks.tolist(), "band": band.tolist()}, indent=2, default=float))
plt.show()

# %% [markdown]
# ## 7. Leave-One-Layer-Out
# For each of layers 2, 3 and 4, refit the continuation without that layer and replicate its through-holes and craters from the fold posterior, seed 50 + 100 + k.

# %%
# Run the folds and the pooled test.
sampler.set_phase("lolo")
folds = {}
for k in tqdm(KNOBS["gates"]["lolo_layers"], desc="lolo folds"):
    folds[k] = cached(f"lolo_{k}", lambda k=k: m3.lolo_fold(cp, KNOBS, layers, th, feats, k, L, SEED + 100 + k))
    r = folds[k]
    print(f"[mli3 lolo] layer {k}: TH {r['observed_through']} C {r['observed_craters']} vs expected {r['expected_through']:.2f} {r['expected_craters']:.2f}; deviance {r['deviance_observed']:.3f} p={r['p_value']:.4f}; fold kappa {r['kappa_median']:.3f} [{r['kappa_lo']:.3f}, {r['kappa_hi']:.3f}]", flush=True)
d_obs_sum = sum(r["deviance_observed"] for r in folds.values())
d_rep_sum = sum(r["d_rep"] for r in folds.values())
pooled_p = float((d_rep_sum >= d_obs_sum).mean())
lolo = pd.DataFrame([{k: v for k, v in r.items() if k != "d_rep"} for r in folds.values()])
lolo = pd.concat([lolo, pd.DataFrame([{"layer": "pooled", "deviance_observed": d_obs_sum, "p_value": pooled_p}])], ignore_index=True)
lolo.to_csv(TABLES / "lolo.csv", index=False)
print(f"[mli3 lolo] pooled deviance {d_obs_sum:.3f} p={pooled_p:.4f} over {KNOBS['replicas']} replicas", flush=True)
figure, axes = plt.subplots(1, len(folds) + 1, figsize=(4 * (len(folds) + 1), 3.5))
for axis, (k, r) in zip(axes, list(folds.items()) + [("pooled", {"d_rep": d_rep_sum, "deviance_observed": d_obs_sum, "p_value": pooled_p})], strict=True):
    axis.hist(m3._host(r["d_rep"]), bins=40, color="#76b900", alpha=0.7)
    axis.axvline(r["deviance_observed"], color="#d62728", ls="--")
    axis.set_title(f"layer {k}: p={r['p_value']:.3f}", fontsize=9)
    axis.set_xlabel("Poisson deviance")
figure.tight_layout()
figure.savefig(FIGURES / "lolo.png", dpi=110)
(FIGURES / "lolo.sidecar.json").write_text(lolo.to_json(orient="records", indent=2))
display(lolo.round(4))
plt.show()

# %% [markdown]
# ## 8. Depth & Full Perforation
# Run the forward chain through every layer of the stack: tau2, F2 from Binomial(TH1, tau2), TH_i from Binomial(F_i, p(i)) and F_(i+1) from Poisson(TH_i).

# %%
# Run the chain and the depth gates.
sampler.set_phase("forward_chain")
chain = cached("forward_chain", lambda: m3.forward_chain(cp, cp.random.RandomState(SEED + 2), KNOBS["chain_draws"], int(th[0]), tr, post, L))
depth = m3.depth_summary(chain, deepest_obs, L)
pd.DataFrame([depth]).to_csv(TABLES / "depth.csv", index=False)
print(f"[mli3 depth] {depth['draws']} draws: P(deepest <= {deepest_obs})={depth['p_deepest_le_observed']:.4f} P(>= {deepest_obs})={depth['p_deepest_ge_observed']:.4f} two-sided {depth['two_sided_p']:.4f}; median {depth['deepest_median']}, p95 {depth['deepest_p95']}; P(no full perforation of {L})={depth['p_zero_full']:.5f}", flush=True)
hist = np.bincount(chain["deepest"], minlength=L + 1)[1:] / depth["draws"]
mean_f = np.concatenate([[float(feats[0])], chain["features"].mean(axis=0)])
figure, axes = plt.subplots(1, 2, figsize=(12, 4))
axes[0].bar(np.arange(1, L + 1), hist, color="#76b900")
axes[0].axvline(deepest_obs, color="#d62728", ls="--", label=f"observed deepest {deepest_obs}")
axes[0].set_xlabel("deepest feature layer")
axes[0].set_ylabel("probability")
axes[0].legend()
axes[1].semilogy(np.arange(2, L + 1), np.maximum(mean_f[1:], 1e-6), "o-", color="#76b900", label="chain mean features")
axes[1].semilogy(layers[1:], feats[1:], "s", color="#3a3a3a", label="observed features")
axes[1].set_xlabel("layer")
axes[1].legend()
figure.tight_layout()
figure.savefig(FIGURES / "depth.png", dpi=110)
(FIGURES / "depth.sidecar.json").write_text(json.dumps({**depth, "deepest_hist": hist.tolist(), "mean_features_by_layer": mean_f.tolist()}, indent=2, default=float))
display(pd.DataFrame([depth]))
plt.show()

# %% [markdown]
# ## 9. Per-Impact Records
# Draw layer 1 through-hole impacts from the posterior over the impact-condition bracket and run each through the depth chain, one feature per through-hole.

# %% [markdown]
# ### 9.1 Impact Bracket
# Speeds and densities come from the cited facts; the incidence angle follows the isotropic flux law truncated at the knob value.

# %%
# Resolve the bracket.
sampler.set_phase("records")
br = m3.bracket(config, facts, rel, KNOBS["theta_max_deg"])
bracket_rows = [{"quantity": f"speed_{k}_kms", "value": v, "source": json.dumps(br["speed_refs"][k])} for k, v in br["speeds_kms"].items()]
bracket_rows += [{"quantity": f"density_{i}_gcc", "value": v, "source": json.dumps(ref)} for i, (v, ref) in enumerate(zip(br["densities_gcc"], config["relations"]["evaluation_densities_gcc"], strict=True))]
bracket_rows.append({"quantity": "theta_max_deg", "value": br["theta_max_deg"], "source": "knob DT_MLI_V3_THETA_MAX_DEG (gap)"})
pd.DataFrame(bracket_rows).to_csv(TABLES / "impact_bracket.csv", index=False)
print(f"[mli3 bracket] speeds {br['speeds_kms']} km/s, densities {br['densities_gcc']} g/cm3, theta <= {br['theta_max_deg']} deg, angle source {br['angle']}", flush=True)
display(pd.DataFrame(bracket_rows))

# %% [markdown]
# ### 9.2 Records
# Each record carries the outer hole morphology, the breach depth in layers, the deepest feature and the area of the first unbroken layer exposed through the holes; inner feature sizes come from the Bay 5 bins.

# %%
# Draw the records and the stack records.
bins = m3.size_bins(obs, labels, edges, KNOBS["size_pool_from"], KNOBS["open_bin_factor"])
print(f"[mli3 records] drawing {KNOBS['record_impacts']} impacts; size bins for layers {sorted(bins)} (pooled from {KNOBS['size_pool_from']}, open bin cap x{KNOBS['open_bin_factor']})", flush=True)
records = cached("impact_records", lambda: m3.impact_records(cp, cp.random.RandomState(SEED + 3), KNOBS["record_impacts"], fit_s, tail, br, tr, post, bins, bay5, rel, KNOBS["nk_iters"]))
tmp = TABLES / "impact_records.parquet.tmp"
records.to_parquet(tmp, index=False)
tmp.replace(TABLES / "impact_records.parquet")
stack_rec = m3.stack_records(stacks, bay5.stack_id)
stack_rec.to_csv(TABLES / "stack_records.csv", index=False)
complete = m3.records_complete(records, KNOBS["record_impacts"])
na_hosts = stack_rec[~stack_rec.applicable]
na_ok = {"jwst", "roman"} <= set(na_hosts.target)
print(f"[mli3 records] {complete['rows']} rows, non-finite columns {complete['non_finite_columns']}; petaled {records.petaled.mean():.4f}; breach median {records.breach_depth_layers.median()}, max {records.breach_depth_layers.max()}; full perforation {records.full_perforation.mean():.5f}", flush=True)
print(f"[mli3 records] not-applicable hosts {na_hosts[['target', 'host']].to_dict(orient='records')}; present={na_ok}", flush=True)
display(stack_rec)
display(records.drop(columns=["feature_um_by_layer", "through_by_layer"]).describe().T.round(4))

# %% [markdown]
# ### 9.3 ITH Cross-Check & Morphology
# Compare the equation 3 inner through-hole with the Table 2 inner through-hole at each bracket condition, and plot the outer morphology.

# %%
# Tabulate the cross-check and draw the morphology figure.
records["ith_ratio_table2_over_eq3"] = records.ith_table2_um / records.ith_um
ith_x = records.groupby(["v_kms", "rho_gcc"]).ith_ratio_table2_over_eq3.describe(percentiles=[0.05, 0.5, 0.95]).reset_index()
ith_x.to_csv(TABLES / "ith_crosscheck.csv", index=False)
print(f"[mli3 ith] Table 2 over equation 3 ITH median {records.ith_ratio_table2_over_eq3.median():.3f}, p05 {records.ith_ratio_table2_over_eq3.quantile(0.05):.3f}, p95 {records.ith_ratio_table2_over_eq3.quantile(0.95):.3f}", flush=True)
display(ith_x.round(3))
figure, axes = plt.subplots(1, 3, figsize=(15, 4))
axes[0].loglog(records.ith_um, records.oth_um, ".", ms=1, color="#76b900")
axes[0].set_xlabel("ITH um (equation 3)")
axes[0].set_ylabel("OTH um (Table 2 ratio)")
axes[1].hist(records.breach_depth_layers, bins=np.arange(0.5, L + 1.5), color="#76b900")
axes[1].set_yscale("log")
axes[1].set_xlabel("breach depth, layers")
axes[2].loglog(records.d_equiv_um, records.exposed_underlying_area_mm2, ".", ms=1, color="#3a3a3a")
axes[2].set_xlabel("reference-equivalent diameter um")
axes[2].set_ylabel("exposed underlying area mm2")
figure.tight_layout()
figure.savefig(FIGURES / "morphology.png", dpi=110)
morph = {"petaled_fraction": float(records.petaled.mean()), "oth_over_ith_median": float((records.oth_um / records.ith_um).median()), "breach_hist": np.bincount(records.breach_depth_layers, minlength=L + 1).tolist(),
         "exposed_area_median_mm2": float(records.exposed_underlying_area_mm2.median()), "ith_ratio_median": float(records.ith_ratio_table2_over_eq3.median())}
(FIGURES / "morphology.sidecar.json").write_text(json.dumps(morph, indent=2))
records = records.drop(columns=["ith_ratio_table2_over_eq3"])
plt.show()

# %% [markdown]
# ## 10. Gaps, Gates & Summary
# Record what the inputs do not settle, evaluate the twelve registered gates, plot the compute use and write the summary.

# %% [markdown]
# ### 10.1 Gaps & Gates
# Gates G1 to G12 as registered in the protocol.

# %%
# Record the gaps and evaluate the gates.
gaps = pd.DataFrame([
    {"item": "nature of the test", "finding": "the Bay 5 counts shaped the v3 forms", "consequence": "every gate is in-sample cross-validation or posterior-predictive checking, not a blind test"},
    {"item": "impact bracket", "finding": "the Bay 5 paper gives no impact speeds or angles; speeds and densities are borrowed and the incidence law and its truncation are knobs", "consequence": "outer morphology is bracketed, not measured"},
    {"item": "chain scope", "finding": "tau2 and p(i) do not depend on impactor size or condition", "consequence": "breach depth is independent of the outer hole size in the records"},
    {"item": "back layer", "finding": f"layer {L} is the second outer Al-FEP layer and follows the inner continuation law", "consequence": "the full-perforation probability treats the back film like a Kapton film"},
    {"item": "feature sizes", "finding": "Bay 5 Table 1 bins mix through-holes and craters; the open bin is capped at the knob factor", "consequence": "inner hole sizes and the exposed area are drawn from all features"},
    {"item": "layer 1 craters", "finding": "records cover layer 1 through-hole impacts only", "consequence": "layer 1 craters are not simulated"},
    {"item": "sources attempt", "finding": f"the attempt carrying the equation 1 facts is {SOURCES_ATTEMPT.name}; its Bay 5 table sha256 is {md.identity(table_path)[:16]}", "consequence": "table identity is recorded with the run"},
    {"item": "spacing and petal count", "finding": "sheet spacing and petal count are not sourced", "consequence": "standoff effects and petal count are not modelled"},
    {"item": "other constructions", "finding": "JWST and Roman blanket constructions are unsourced", "consequence": "their hosts carry not-applicable records"}])
gaps.to_csv(TABLES / "gaps.csv", index=False)
G = KNOBS["gates"]
gate_rows = [
    {"gate": "G1 formula_check", "value": fc["relative_difference"], "threshold": G["formula_tol"], "direction": "<="},
    {"gate": "G2 layer1_tail (in-sample)", "value": fit_s["p_value"], "threshold": G["layer1_tail_p_min"], "direction": ">="},
    {"gate": "G3 kappa_positive", "value": cont["p_kappa_positive"], "threshold": G["kappa_positive_min"], "direction": ">="},
    {"gate": "G4 one_feature ratio interval contains one", "value": float(of["ratio_lo"] <= 1 <= of["ratio_hi"]), "threshold": 1.0, "direction": ">="},
    {"gate": "G4 one_feature dispersion", "value": of["dispersion_p"], "threshold": G["one_feature_dispersion_p_min"], "direction": ">="}]
for n_, k in enumerate(G["lolo_layers"], start=5):
    gate_rows.append({"gate": f"G{n_} lolo layer {k}", "value": folds[k]["p_value"], "threshold": G["lolo_fold_p_min"], "direction": ">="})
gate_rows += [
    {"gate": "G8 lolo pooled", "value": pooled_p, "threshold": G["lolo_pooled_p_min"], "direction": ">="},
    {"gate": "G9 depth two-sided", "value": depth["two_sided_p"], "threshold": G["depth_two_sided_p_min"], "direction": ">="},
    {"gate": "G10 no_full_perforation", "value": depth["p_zero_full"], "threshold": G["p_zero_full_min"], "direction": ">="},
    {"gate": "G11 prereg_guard", "value": float(ancestor and diff == 0 and not dirty and prereg.match.all()), "threshold": 1.0, "direction": ">="},
    {"gate": "G12 records_complete", "value": float(complete["complete"] and na_ok), "threshold": 1.0, "direction": ">="}]
for g in tqdm(gate_rows, desc='mli_damage_v3: Record the gaps and evaluate the gates', leave=False):
    g["pass"] = bool(g["value"] >= g["threshold"]) if g["direction"] == ">=" else bool(g["value"] <= g["threshold"])
    print(f"[mli3 gates] {g['gate']}: {g['value']:.5f} {g['direction']} {g['threshold']:.5f} -> {'pass' if g['pass'] else 'fail'}", flush=True)
gates = pd.DataFrame(gate_rows)
gates.to_csv(TABLES / "gates.csv", index=False)
print(f"[mli3 gates] passed {int(gates['pass'].sum())} of {len(gates)} rows", flush=True)
display(gaps)
display(gates.round(5))

# %% [markdown]
# ### 10.2 Compute Usage & Summary
# Plot CPU, memory, device utilization, device memory, disk and network over the run, shaded by phase, and print the summary with the checkpoint and artifact paths.

# %%
# Stop the sampler, draw the compute figure and write the run summary.
print("[mli3 compute] stopping the sampler and drawing the compute figure", flush=True)
compute = sampler.stop()
sampler.write(OUTPUT_ROOT / "compute.parquet")
compute["minutes"] = compute.elapsed_s / 60
figure, axes = plt.subplots(6, 1, figsize=(11, 12), sharex=True)
series = (("cpu_pct", "host CPU percent"), ("ram_used_gib", "host RAM GiB"), ("gpu_util_pct", "device util percent"), ("gpu_mem_mib", "device memory MiB"), ("disk_write_mib", "disk written MiB"), ("net_recv_mib", "network received MiB"))
for axis, (column, label) in zip(axes, series, strict=True):
    axis.plot(compute.minutes, compute[column], color="#76b900")
    axis.set_ylabel(label)
    for name, group in compute.groupby("phase", sort=False):
        axis.axvspan(group.minutes.min(), group.minutes.max(), alpha=0.08, color="#3a3a3a")
        if column == "cpu_pct":
            axis.text(group.minutes.min(), axis.get_ylim()[1] * 0.9, name, fontsize=7)
axes[-1].set_xlabel("minutes")
figure.tight_layout()
figure.savefig(FIGURES / "compute_usage.png", dpi=110)
phase_cost = compute.groupby("phase", sort=False).agg(minutes=("minutes", lambda v: float(v.max() - v.min())), gpu_util_median=("gpu_util_pct", "median"), gpu_mem_peak_mib=("gpu_mem_mib", "max")).reset_index()
(FIGURES / "compute_usage.sidecar.json").write_text(phase_cost.to_json(orient="records", indent=2))
display(phase_cost)
summary = {"prereg_commit": PREREG_COMMIT, "head": head, "run_mode": RUN_MODE, "gates_passed": int(gates["pass"].sum()), "gate_rows": gate_rows, "formula_check": fc, "layer1_tail": tail_row,
           "transmission": tr, "continuation": cont, "one_feature": {k: v for k, v in of.items()}, "lolo": lolo.to_dict(orient="records"), "depth": depth, "records": complete, "morphology": morph,
           "sources_attempt": str(SOURCES_ATTEMPT), "checkpoints": str(CHECKPOINTS), "cache_key": CACHE_KEY, "elapsed_s": round(time.perf_counter() - started, 1), "attempt": str(ATTEMPT_ROOT)}
(OUTPUT_ROOT / "run_summary.json").write_text(json.dumps(summary, indent=2, default=float))
print(f"[mli_damage_v3 done] gates={summary['gates_passed']}/{len(gate_rows)} elapsed={summary['elapsed_s']}s checkpoints={CHECKPOINTS} records={TABLES / 'impact_records.parquet'} summary={OUTPUT_ROOT / 'run_summary.json'}", flush=True)
plt.show()
