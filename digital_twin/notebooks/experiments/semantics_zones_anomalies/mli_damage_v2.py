# %% [markdown]
# # 1. MLI Impact Damage V2
# Re-test the MLI debris-cloud Monte Carlo with one change fixed in advance: behind the outer layer, a perforating cloud opens a through-hole only when the Neish-Kibe 2001 multiwall limit of its first-layer diameter reaches the cumulative sheet thickness, and otherwise leaves a crater. Only the thickness fragmentation law is fitted, and every Bay 5 layer is held out once.
#
# ## Contents
# - [1. MLI Impact Damage V2](#1-mli-impact-damage-v2)
# - [2. Setup & Parameters](#2-setup--parameters)
# - [3. Pre-Registration Check](#3-pre-registration-check)
# - [4. Inputs & Multiwall Limit](#4-inputs--multiwall-limit)
# - [5. Leave-One-Layer-Out Folds](#5-leave-one-layer-out-folds)
# - [6. Held-Out Agreement](#6-held-out-agreement)
# - [7. Penetration Depth](#7-penetration-depth)
# - [8. Gaps, Gates & Summary](#8-gaps-gates--summary)
#
# **Goal:** decide whether the pre-registered multiwall crater rule repairs the v1 failure of the held-out through-hole and crater split without breaking the depth bound or the absence of full-stack perforation.
# **Deliverables:** the resolved multiwall limit and its worked-example check, one calibration ensemble per fold, held-out posterior-predictive tests per layer and pooled, the fold 8 depth tests, gaps, gates and a compute plot.
# **Acceptance:** the thresholds committed in the protocol before the first run; every fold and the pooled result are reported whether they pass or fail.

# %% [markdown]
# ## 2. Setup & Parameters
# Load the libraries, read the knobs, assert the scheduled GPU and start the compute sampler.

# %% [markdown]
# ### 2.1 Imports
# Load the file, table, plotting and GPU APIs this notebook uses.

# %%
# Load the libraries this experiment uses, each with its role.
print('[mli_damage_v2] Load the libraries this experiment uses, each with its role', flush=True)
import json  # sidecars and the summary
import os  # documented knobs
import subprocess  # device and git queries
import sys  # interpreter version
import time  # elapsed time
from pathlib import Path  # artifact paths

import cupy as cp  # GPU Monte Carlo arrays
import matplotlib.pyplot as plt  # figures
import numpy as np  # host arrays
import pandas as pd  # tables
import psutil  # host resources
import yaml  # experiment record
from IPython.display import display  # tables
from tqdm.auto import tqdm  # loop progress

from dtlib.run import file_age_s  # cache age of a reused artifact
from dtlib import mli_damage as md  # the v1 MLI damage model and helpers
from dtlib import mli_damage_v2 as m2  # the v2 multiwall rule and fold machinery
from dtlib import telemetry  # background compute sampler

print(f"[mli2 imports] python={sys.version.split()[0]} numpy={np.__version__} pandas={pd.__version__} cupy={cp.__version__} v2={m2.__file__}", flush=True)

# %% [markdown]
# ### 2.2 Parameters
# The model knobs come from `mli_damage_v2.v2_knobs`; inputs and cadence follow. Test mode shrinks only the sample counts and search budget.

# %%
# Resolve the parameters and the output tree.
RUN_MODE = os.environ.get("DT_RUN_MODE", "full")
SEED = int(os.environ.get("DT_SEED", "50"))
PACKAGE_ROOT = Path(os.environ.get("DT_PACKAGE_ROOT", Path.cwd()))
ATTEMPT_ROOT = Path(os.environ["DT_ATTEMPT_ROOT"])
SOURCES_ATTEMPT = Path(os.environ["DT_DAMAGE_SOURCES_ATTEMPT"])  # the damage_sources_v1 attempt of config/damage/sources_mli_v2.yaml
STACKS_REL = os.environ.get("DT_MLI_STACKS", "config/damage/mli_stacks_v2.yaml")
STACKS_CONFIG = PACKAGE_ROOT / STACKS_REL
PREREG_COMMIT = os.environ["DT_MLI_V2_PREREG_COMMIT"]
PROTOCOL_REL = "research/studies/semantics_zones_anomalies/protocols/mli_damage_v2.md"
EXPERIMENT_REL = "research/studies/semantics_zones_anomalies/experiments/mli_damage_v2.yaml"
EXPECTED_GPUS = int(os.environ.get("DT_EXPECTED_GPUS", "1"))
POLL_S = float(os.environ.get("DT_SOURCES_POLL_S", "5"))
KNOBS = m2.v2_knobs(RUN_MODE)
OUTPUT_ROOT = ATTEMPT_ROOT / "outputs"
TABLES, FIGURES, CHECKPOINTS = OUTPUT_ROOT / "tables", OUTPUT_ROOT / "figures", ATTEMPT_ROOT / "checkpoints"
for folder in tqdm((TABLES, FIGURES, CHECKPOINTS), desc="folders"):
    folder.mkdir(parents=True, exist_ok=True)
started = time.perf_counter()
np.random.seed(SEED)
cp.random.seed(SEED)
print(f"[mli2 params] run_mode={RUN_MODE} seed={SEED} attempt={ATTEMPT_ROOT} sources={SOURCES_ATTEMPT.name} stacks={STACKS_CONFIG} prereg={PREREG_COMMIT}", flush=True)
print(f"[mli2 params] knobs={ {k: v for k, v in KNOBS.items() if k != 'priors'} }", flush=True)
print(f"[mli2 params] priors={KNOBS['priors']}", flush=True)

# %% [markdown]
# ### 2.3 Device & Compute Sampler
# Assert the scheduled GPU against the expected count and start sampling CPU, memory, device, disk and network.

# %%
# Check the allocation and start the sampler.
count = cp.cuda.runtime.getDeviceCount()
props = cp.cuda.runtime.getDeviceProperties(0)
smi = subprocess.run(["nvidia-smi", "--query-gpu=uuid,name,memory.total", "--format=csv,noheader"], capture_output=True, text=True, check=True).stdout.strip()
print(f"[mli2 device] job={os.environ.get('SLURM_JOB_ID', 'absent')} detected={count} expected={EXPECTED_GPUS} device={props['name'].decode()} vram_gib={props['totalGlobalMem'] / 2**30:.1f} cuda_runtime={cp.cuda.runtime.runtimeGetVersion()} smi='{smi}'", flush=True)
if count != EXPECTED_GPUS:
    raise SystemExit(f"detected {count} GPUs, expected {EXPECTED_GPUS}")
sampler = telemetry.Sampler(interval_s=POLL_S).start()
sampler.set_phase("prereg")
print(f"[mli2 compute] sampling every {POLL_S} s cpus={psutil.cpu_count()} ram_gib={psutil.virtual_memory().total / 2**30:.0f}", flush=True)

# %% [markdown]
# ## 3. Pre-Registration Check
# Refuse to run unless the protocol, the stack configuration and the experiment record are byte-identical to the pre-registration commit, and the gate knobs equal the committed thresholds.

# %%
# Verify the pre-registered files and thresholds.
def git(*args):
    """Run git in the package and return stdout, failing loudly."""
    return subprocess.run(["git", *args], cwd=PACKAGE_ROOT, capture_output=True, text=True, check=True).stdout.strip()


head = git("rev-parse", "HEAD")
git("cat-file", "-e", f"{PREREG_COMMIT}^{{commit}}")
ancestor = subprocess.run(["git", "merge-base", "--is-ancestor", PREREG_COMMIT, head], cwd=PACKAGE_ROOT).returncode == 0
diff = subprocess.run(["git", "diff", "--quiet", PREREG_COMMIT, "--", PROTOCOL_REL, STACKS_REL, EXPERIMENT_REL], cwd=PACKAGE_ROOT).returncode
print(f"[mli2 prereg] head={head} prereg={PREREG_COMMIT} ancestor={ancestor} files unchanged={diff == 0}", flush=True)
if not ancestor or diff != 0:
    raise SystemExit(f"refused: pre-registered files differ from {PREREG_COMMIT} (ancestor={ancestor}, diff exit {diff})")
registered = yaml.safe_load((PACKAGE_ROOT / EXPERIMENT_REL).read_text())["gates"]
checks = [("fold_p_min", KNOBS["fold_p_min"]), ("pooled_p_min", KNOBS["gate_p_min"]), ("depth_two_sided_p_min", KNOBS["gate_p_min"]),
          ("p_zero_full_min", KNOBS["gate_p_min"]), ("multiwall_check_max", KNOBS["multiwall_check_tol"])]
prereg = pd.DataFrame([{"gate": name, "registered": float(registered[name]), "knob": float(value), "match": float(registered[name]) == float(value)} for name, value in checks])
display(prereg)
if not prereg.match.all():
    raise SystemExit(f"refused: gate knobs differ from the pre-registered thresholds: {prereg[~prereg.match].to_dict(orient='records')}")
print(f"[mli2 prereg] gates match the registration; holdout layers {registered['holdout_layers']}, depth fold {registered['depth_fold']}", flush=True)

# %% [markdown]
# ## 4. Inputs & Multiwall Limit
# Read the relations, the Bay 5 stack and table, and the equation 1 constants from the catalog attempt.

# %% [markdown]
# ### 4.1 Relations, Stack & Table
# The v1 relations and stack resolution are reused; the table is audited row by row.

# %%
# Resolve relations, stack and observations.
sampler.set_phase("inputs")
facts = md.Facts(SOURCES_ATTEMPT / "outputs/tables/facts.csv")
config = md.load_config(STACKS_CONFIG)
rel = md.resolve_relations(config, facts)
stacks = md.resolve_stacks(config, facts)
bay5 = stacks[config["observations"]["stack"]]
table_path = SOURCES_ATTEMPT / "outputs/tables" / config["observations"]["table"]
obs, labels, edges = md.observed_table(table_path)
deepest_obs = int(facts.num(config["observations"]["deepest_feature_layer"]))
no_full = int(facts.num(config["observations"]["no_full_penetration_layers"]))
layers_obs = list(obs.index)
if layers_obs != list(registered["holdout_layers"]):
    raise SystemExit(f"table layers {layers_obs} differ from the registered holdout layers {registered['holdout_layers']}")
consistent = ((obs[labels].sum(axis=1) == obs["Total Features"]) & (obs["Through-Holes"] + obs["Craters"] == obs["Total Features"])).all()
obs.to_csv(TABLES / "observed.csv")
print(f"[mli2 inputs] facts={facts.path} rows={len(facts.table)}; stack {bay5.stack_id} {len(bay5.layers)} layers, thicknesses {bay5.thickness_um.tolist()}", flush=True)
print(f"[mli2 inputs] table {len(layers_obs)} layers x {len(labels)} bins, consistent={bool(consistent)}; through-holes {obs['Through-Holes'].astype(int).tolist()}, craters {obs['Craters'].astype(int).tolist()}; deepest {deepest_obs}, no full {no_full}", flush=True)
if not consistent:
    raise SystemExit("Bay 5 table rows inconsistent")
display(obs)

# %% [markdown]
# ### 4.2 Equation 1 & Worked Example
# Resolve the multiwall constants and refuse when the worked example of the same source does not reproduce its stated ratio within the registered tolerance; tabulate the first-layer diameter needed to perforate each cumulative thickness.

# %%
# Resolve the multiwall limit and tabulate its per-layer thresholds.
mw = m2.resolve_multiwall(config, facts, KNOBS["multiwall_check_tol"])
cum = np.cumsum(bay5.thickness_um)
ref = 1e4 * mw.coefficient * rel.rho_ref_gcc ** mw.rho_exponent * rel.v_ref_kms ** mw.v_exponent
d_needed = (cum / ref) ** (1 / mw.dp_exponent) * 1e4  # um, inverting Fmax(d) = ref (d 1e-4)^dp_exponent
multiwall = pd.DataFrame({"layer": np.arange(1, len(cum) + 1), "thickness_um": bay5.thickness_um, "cumulative_um": cum, "d1_needed_um": d_needed,
                          "check": float(np.max(np.abs(m2.fmax_um(d_needed, mw, rel) / cum - 1)))})
multiwall.to_csv(TABLES / "multiwall.csv", index=False)
print(f"[mli2 multiwall] Fmax = {mw.coefficient} dp^{mw.dp_exponent} rho^{mw.rho_exponent} V^{mw.v_exponent} (cgs) at {rel.v_ref_kms} km/s, {rel.rho_ref_gcc} g/cm3", flush=True)
print(f"[mli2 multiwall] worked example dp/T {mw.example_dp_um}/{mw.example_thickness_um} = {mw.example_dp_um / mw.example_thickness_um:.4f} against {mw.example_ratio}: relative difference {mw.example_check:.4f} (tolerance {KNOBS['multiwall_check_tol']})", flush=True)
print(f"[mli2 multiwall] statement: '{mw.statement}'; bumper: '{mw.bumper}'", flush=True)
display(multiwall.round(3))

# %% [markdown]
# ### 4.3 Multiwall Limit Against Cumulative Thickness
# Equation 1 against first-layer diameter, with the cumulative thickness of each Bay 5 layer and the outer-layer perforation limit.

# %%
# Plot the multiwall limit.
print('[mli_damage_v2] Plot the multiwall limit', flush=True)
print("[mli2 figure] multiwall limit against cumulative thickness", flush=True)
d_grid = np.geomspace(rel.c0 * bay5.thickness_um[0], 2 * d_needed.max(), 400)
figure, axis = plt.subplots(figsize=(8, 4.5))
axis.loglog(d_grid, m2.fmax_um(d_grid, mw, rel), color="#76b900", label="Neish-Kibe 2001 eq. 1 Fmax")
for i, c in enumerate(cum):
    axis.axhline(c, color="#3a3a3a", lw=0.6, ls=":")
    axis.text(d_grid[0], c, f"L{i + 1}", fontsize=7, va="bottom")
axis.axvline(rel.c0 * bay5.thickness_um[0], color="#d62728", ls="--", label="outer-layer perforation limit")
axis.set_xlabel("first-layer reference-equivalent diameter um")
axis.set_ylabel("thickness um")
axis.legend(fontsize=8)
figure.tight_layout()
figure.savefig(FIGURES / "multiwall.png", dpi=110)
(FIGURES / "multiwall.sidecar.json").write_text(json.dumps({"constants": {k: v for k, v in mw.__dict__.items() if isinstance(v, float)}, "table": multiwall.to_dict(orient="records")}, indent=2))
plt.show()

# %% [markdown]
# ## 5. Leave-One-Layer-Out Folds
# Fold 0 fits all eight layers and is a diagnostic only; fold k fits the other seven and predicts layer k on fresh random numbers.

# %% [markdown]
# ### 5.1 Fold Plan & Cache Keys
# Each fold is keyed on the facts, the stack configuration, the table, both model sources, every knob, the seed and the fold.

# %%
# Build the fold plan and look up the caches.
print('[mli_damage_v2] Build the fold plan and look up the caches', flush=True)
plan = m2.folds(layers_obs)
sources = (facts.path, STACKS_CONFIG, table_path, Path(md.__file__), Path(m2.__file__))
for f in plan:
    f["seed"] = SEED + 100 + f["fold"]
    f["key"] = md.identity(*sources, extra={"knobs": KNOBS, "seed": f["seed"], "fold": f["fold"], "fit_layers": f["fit_layers"]})
    f["cache"] = CHECKPOINTS / f"fold_{f['fold']}_{f['key'][:16]}.parquet"
    print(f"[mli2 cache] fold {f['fold']} holdout {f['holdout']} fit {f['fit_layers']} seed {f['seed']}: {'hit' if f['cache'].exists() else 'miss'} {f['cache']}", flush=True)

# %% [markdown]
# ### 5.2 Calibrate, Predict & Test Each Fold
# Random search and shrinking resampling per fold, the chi-square ensemble, the ensemble prediction, and the posterior-predictive test of the held-out layer on a shared replica stream.

# %%
# Run every fold.
sampler.set_phase("folds")
rs = cp.random.RandomState(SEED + 2)
fold_rows, member_rows, holdout_rows, cell_rows, d_obs_all, d_rep_all, preds = [], [], [], [], {}, {}, {}
bar = tqdm(plan, desc="folds")
for f in bar:
    t0 = time.perf_counter()
    if f["cache"].exists():
        table = pd.read_parquet(f["cache"])
        print(f"[mli2 fold {f['fold']}] cache hit {f['cache']} age_s={file_age_s(f['cache']):.0f}", flush=True)
    else:
        print(f"[mli2 fold {f['fold']}] calibrating on layers {f['fit_layers']}: {KNOBS['candidates']} candidates x {KNOBS['refine_rounds'] + 1} rounds on {KNOBS['fit_impacts']} impacts", flush=True)
        table = m2.calibrate_v2(cp, bay5, rel, mw, obs, labels, edges, KNOBS, f["seed"], f["fit_layers"],
                                progress=lambda r, d, s, k=f["fold"]: print(f"[mli2 fold {k}] round {r}: best deviance {d:.3f}, step {s:.3f}", flush=True))
        tmp = f["cache"].with_suffix(".tmp")
        table.to_parquet(tmp)
        tmp.replace(f["cache"])
        print(f"[mli2 fold {f['fold']}] wrote {f['cache']} ({len(table)} rows)", flush=True)
    ens, band = md.ensemble(table, KNOBS, SEED)
    best = ens.iloc[0]
    on_bound = []
    for name in md.PARAMS:
        kind, (lo, hi) = md.prior_of(name, "thickness", KNOBS["priors"])
        pos = (np.log(best[name]) - np.log(lo)) / (np.log(hi) - np.log(lo)) if kind == "log" else (best[name] - lo) / (hi - lo)
        if pos < 0.01 or pos > 0.99:
            on_bound.append(f"{name}={best[name]:.4g}")
    pred = m2.predict_v2(cp, bay5, rel, mw, obs, labels, edges, ens, KNOBS, f["seed"])
    preds[f["fold"]] = pred
    m = ens.copy()
    m["fold"] = f["fold"]
    member_rows.append(m)
    row = {"fold": f["fold"], "holdout": f["holdout"], "fit_layers": ",".join(map(str, f["fit_layers"])), "seed": f["seed"], "cache": str(f["cache"]), "candidates": len(table),
           "min_deviance": float(table.deviance.min()), "band": band, "ensemble": len(ens), "on_prior_bound": ",".join(on_bound) or "none", **{f"best_{p}": float(best[p]) for p in md.PARAMS}}
    if f["holdout"] is not None:
        d_obs, d_rep, h = m2.fold_ppc(cp, rs, pred, obs, labels, rel, edges, f["holdout"], KNOBS["replicas"])
        d_obs_all[f["fold"]], d_rep_all[f["fold"]] = d_obs, d_rep
        h["fold"] = f["fold"]
        holdout_rows.append(h)
        row["p_value"] = h["p_value"]
        i = f["holdout"] - 1
        for j, label in enumerate(labels):
            cell_rows.append({"fold": f["fold"], "layer": f["holdout"], "bin": label, "observed": int(obs.loc[f["holdout"], label]),
                              "through_mean": float(pred["th_bins"][:, i, j].mean()), "crater_mean": float(pred["cr_bins"][:, i, j].mean())})
    else:
        for i, layer in enumerate(layers_obs):
            for j, label in enumerate(labels):
                cell_rows.append({"fold": 0, "layer": layer, "bin": label, "observed": int(obs.loc[layer, label]),
                                  "through_mean": float(pred["th_bins"][:, i, j].mean()), "crater_mean": float(pred["cr_bins"][:, i, j].mean())})
    row["wall_s"] = round(time.perf_counter() - t0, 1)
    fold_rows.append(row)
    bar.set_postfix(fold=f["fold"], p=row.get("p_value", float("nan")), dev=round(row["min_deviance"], 2))
    print(f"[mli2 fold {f['fold']}] min deviance {row['min_deviance']:.3f}, {len(ens)} members in band {band:.2f}, on bound {row['on_prior_bound']}; "
          f"{'held-out layer ' + str(f['holdout']) + ' p=' + format(row['p_value'], '.4f') if f['holdout'] else 'diagnostic'}; wall {row['wall_s']} s", flush=True)
fold_table = pd.DataFrame(fold_rows)
fold_table.to_csv(TABLES / "folds.csv", index=False)
pd.concat(member_rows, ignore_index=True).to_csv(TABLES / "fold_members.csv", index=False)
holdout = pd.DataFrame(holdout_rows)
holdout.to_csv(TABLES / "holdout.csv", index=False)
pd.DataFrame(cell_rows).to_csv(TABLES / "predictions_bins.csv", index=False)
display(fold_table.drop(columns=["cache"]).round(4))

# %% [markdown]
# ## 6. Held-Out Agreement
# Combine the eight held-out tests and compare the held-out counts with their predictions.

# %% [markdown]
# ### 6.1 Pooled Test
# Sum the observed statistics and the replica statistics over folds 1 to 8; the pooled p-value is the fraction of summed replicas at least as large as the summed observation.

# %%
# Compute the pooled test on the device.
sampler.set_phase("pooled")
held = [f["fold"] for f in plan if f["holdout"] is not None]
sum_obs = float(sum(d_obs_all[k] for k in held))
sum_rep = sum(d_rep_all[k] for k in held)
pooled = pd.DataFrame([{"folds": ",".join(map(str, held)), "replicas": KNOBS["replicas"], "deviance_observed": sum_obs, "replica_mean": float(sum_rep.mean()),
                        "replica_p95": float(cp.quantile(sum_rep, 0.95)), "p_value": float((sum_rep >= sum_obs).mean())}])
pooled.to_csv(TABLES / "pooled.csv", index=False)
print(f"[mli2 pooled] folds {held}: summed deviance {sum_obs:.2f} against replica mean {pooled.replica_mean[0]:.2f}, p95 {pooled.replica_p95[0]:.2f}; p={pooled.p_value[0]:.4f}", flush=True)
display(holdout.round(4))
display(pooled.round(4))

# %% [markdown]
# ### 6.2 Fold P-Values
# Per-fold held-out p-values against the per-fold threshold.

# %%
# Plot the fold p-values.
print('[mli_damage_v2] Plot the fold p-values', flush=True)
print("[mli2 figure] fold p-values", flush=True)
figure, axis = plt.subplots(figsize=(8, 4))
axis.bar(holdout.layer, holdout.p_value, color=np.where(holdout.p_value >= KNOBS["fold_p_min"], "#76b900", "#d62728"))
axis.axhline(KNOBS["fold_p_min"], color="#3a3a3a", ls="--", label=f"per-fold threshold {KNOBS['fold_p_min']}")
axis.set_yscale("symlog", linthresh=1e-3)
axis.set_xlabel("held-out layer")
axis.set_ylabel("posterior-predictive p")
axis.set_title(f"pooled p = {pooled.p_value[0]:.4f}", fontsize=10)
axis.legend(fontsize=8)
figure.tight_layout()
figure.savefig(FIGURES / "fold_pvalues.png", dpi=110)
(FIGURES / "fold_pvalues.sidecar.json").write_text(json.dumps({"holdout": holdout.to_dict(orient="records"), "pooled": pooled.to_dict(orient="records")}, indent=2, default=float))
plt.show()

# %% [markdown]
# ### 6.3 Held-Out Counts
# Observed and predicted through-holes and craters of each layer when it was held out.

# %%
# Plot the held-out counts.
print('[mli_damage_v2] Plot the held-out counts', flush=True)
print("[mli2 figure] held-out through-holes and craters", flush=True)
figure, axes = plt.subplots(1, 2, figsize=(13, 4.5))
for axis, kind in ((axes[0], "through"), (axes[1], "craters")):
    axis.semilogy(holdout.layer, holdout[f"observed_{kind}"].clip(lower=0.5), "ko", label="observed (zero at 0.5)")
    axis.semilogy(holdout.layer, holdout[f"expected_{kind}"].clip(lower=1e-3), "o-", color="#76b900", label="held-out prediction")
    axis.set_title(kind, fontsize=10)
    axis.set_xlabel("held-out layer")
    axis.legend(fontsize=8)
axes[0].set_ylabel("features")
figure.tight_layout()
figure.savefig(FIGURES / "holdout_counts.png", dpi=110)
(FIGURES / "holdout_counts.sidecar.json").write_text(holdout.to_json(orient="records", indent=2))
plt.show()

# %% [markdown]
# ## 7. Penetration Depth
# The depth bound and the full-perforation test from the registered depth fold, with fold 0 shown as a diagnostic.

# %%
# Evaluate and plot the depth tests.
sampler.set_phase("depth")
depth_fold = int(registered["depth_fold"])
depth = pd.DataFrame([{"fold": k, "role": "gate" if k == depth_fold else "diagnostic", **m2.depth_test(preds[k], deepest_obs)} for k in (depth_fold, 0)])
depth.to_csv(TABLES / "depth.csv", index=False)
for r in depth.to_dict(orient="records"):
    print(f"[mli2 depth] fold {r['fold']} ({r['role']}): {r['expected_perforating_impacts']:.1f} impacts; two-sided p {r['two_sided_p']:.4f}; expected full perforations {r['expected_full_perforations']:.3e}, P(none) {r['p_zero_full']:.4f}", flush=True)
figure, axes = plt.subplots(1, 2, figsize=(13, 4.5))
for k, color in ((depth_fold, "#76b900"), (0, "#3a3a3a")):
    p = preds[k]
    axes[0].semilogy(range(p["perforated_hist"].shape[1]), np.maximum(p["perforated_hist"].mean(axis=0), 1e-7), "o-", color=color, label=f"fold {k}")
    cdf = np.exp(-p["impacts"][:, None] * p["survival"][:, 1:]).mean(axis=0)
    axes[1].step(range(1, len(cdf) + 1), cdf, where="post", color=color, label=f"fold {k}")
axes[0].set_xlabel("perforated layers per perforating impact")
axes[0].set_ylabel("fraction of impacts")
axes[1].axvline(deepest_obs, color="#d62728", ls="--", label=f"observed deepest, layer {deepest_obs}")
axes[1].set_xlabel("deepest detected feature layer in a Bay 5 record")
axes[1].set_ylabel("cumulative probability")
for axis in axes:
    axis.legend(fontsize=8)
figure.tight_layout()
figure.savefig(FIGURES / "penetration_depth.png", dpi=110)
(FIGURES / "penetration_depth.sidecar.json").write_text(depth.to_json(orient="records", indent=2))
display(depth.round(5))
plt.show()

# %% [markdown]
# ## 8. Gaps, Gates & Summary
# Record what the inputs do not settle, evaluate the registered gates, plot the compute use and write the summary.

# %% [markdown]
# ### 8.1 Gaps & Gates
# Gates: every held-out fold, the pooled test, the fold 8 depth bound, no full-stack perforation in fold 8, and the worked-example check of equation 1.

# %%
# Record the gaps and evaluate the gates.
gaps = pd.DataFrame([
    {"item": "normalisation", "finding": "every fold scales its prediction to the observed layer 1 through-hole total, including fold 1", "consequence": "fold 1 tests the layer 1 size tail and not the layer 1 total"},
    {"item": "equation 1 state", "finding": f"Fmax is evaluated at the Neish-Kibe reference {rel.v_ref_kms} km/s and {rel.rho_ref_gcc} g/cm3 at normal incidence, from the first-layer equivalent diameter", "consequence": "speed, density and angle enter only through the equivalent diameter"},
    {"item": "sheet spacing", "finding": "equation 1 compares the combined sheet thickness and ignores spacing; the Bay 5 paper gives no spacing", "consequence": "standoff effects are not represented"},
    {"item": "equation 1 provenance", "finding": f"the catalog cites equation 1 as the Mandeville single-wall limit applied to the combined thickness; the source also says the blanket behaves as a bumper ('{mw.bumper}')", "consequence": "the rule is an approximation stated by the source, judged by the gates"},
    {"item": "layer 1 rule", "finding": "layer 1 keeps the v1 rule; the multiwall limit gates only layers 2 and deeper", "consequence": "layer 1 craters remain unmodelled"},
    {"item": "worked example scope", "finding": f"the check verifies dp/T {mw.example_dp_um}/{mw.example_thickness_um} against {mw.example_ratio}; the EuReCa speed and density are not catalog facts", "consequence": "the example checks the transcription of the ratio, not the equation 1 constants"},
    {"item": "v1 gaps", "finding": "JWST and Roman constructions, layer spacing, Bay 5 speeds, petal count, crack geometry, Table 1 diameter definition and the Neish-Kibe range carry over from mli_damage_v1", "consequence": "as recorded in the mli_damage_v1 gaps table"}])
gaps.to_csv(TABLES / "gaps.csv", index=False)
gate_rows = [{"gate": f"held-out layer {r['layer']} (fold {r['fold']}) posterior-predictive p", "value": r["p_value"], "threshold": KNOBS["fold_p_min"], "direction": ">="} for r in holdout_rows]
gate_rows.append({"gate": "pooled held-out p, folds 1 to 8", "value": float(pooled.p_value[0]), "threshold": KNOBS["gate_p_min"], "direction": ">="})
dg = depth[depth.fold == depth_fold].iloc[0]
gate_rows.append({"gate": f"deepest detected feature at layer {deepest_obs} not extreme, fold {depth_fold} (two-sided p)", "value": float(dg.two_sided_p), "threshold": KNOBS["gate_p_min"], "direction": ">="})
gate_rows.append({"gate": f"no perforation of all {no_full} layers, fold {depth_fold} (P of none)", "value": float(dg.p_zero_full), "threshold": KNOBS["gate_p_min"], "direction": ">="})
gate_rows.append({"gate": "equation 1 worked-example relative difference", "value": mw.example_check, "threshold": KNOBS["multiwall_check_tol"], "direction": "<="})
for g in tqdm(gate_rows, desc='mli_damage_v2: Record the gaps and evaluate the gates', leave=False):
    g["pass"] = bool(g["value"] >= g["threshold"]) if g["direction"] == ">=" else bool(g["value"] <= g["threshold"])
    print(f"[mli2 gates] {g['gate']}: {g['value']:.5f} {g['direction']} {g['threshold']} -> {'pass' if g['pass'] else 'fail'}", flush=True)
gates = pd.DataFrame(gate_rows)
gates.to_csv(TABLES / "gates.csv", index=False)
print(f"[mli2 gates] passed {int(gates['pass'].sum())} of {len(gates)}", flush=True)
display(gaps)
display(gates.round(5))

# %% [markdown]
# ### 8.2 Compute Usage & Summary
# Plot CPU, memory, device utilization, device memory, disk and network over the run, shaded by phase, and print the summary with the checkpoint and artifact paths.

# %%
# Stop the sampler, draw the compute figure and write the run summary.
print("[mli2 compute] stopping the sampler and drawing the compute figure", flush=True)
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
summary = {"prereg_commit": PREREG_COMMIT, "head": head, "gates_passed": int(gates["pass"].sum()), "gates": len(gates), "gate_rows": gate_rows, "folds": fold_table.to_dict(orient="records"),
           "holdout": holdout.to_dict(orient="records"), "pooled": pooled.to_dict(orient="records")[0], "depth": depth.to_dict(orient="records"), "multiwall_check": mw.example_check,
           "checkpoints": [str(f["cache"]) for f in plan], "sources_attempt": str(SOURCES_ATTEMPT), "elapsed_s": round(time.perf_counter() - started, 1), "attempt": str(ATTEMPT_ROOT), "run_mode": RUN_MODE}
(OUTPUT_ROOT / "run_summary.json").write_text(json.dumps(summary, indent=2, default=float))
print(f"[mli_damage_v2 done] gates={summary['gates_passed']}/{summary['gates']} pooled_p={pooled.p_value[0]:.4f} elapsed={summary['elapsed_s']}s checkpoints={CHECKPOINTS} summary={OUTPUT_ROOT / 'run_summary.json'}", flush=True)
plt.show()
