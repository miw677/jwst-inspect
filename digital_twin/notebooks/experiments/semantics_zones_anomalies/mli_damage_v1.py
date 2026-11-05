# %% [markdown]
# # 1. MLI Impact Damage
# Model a hypervelocity impactor perforating a multilayer insulation blanket as a GPU Monte Carlo: per-layer holes from the published Neish-Kibe relation, debris-cloud mass loss and spreading layer to layer calibrated on a declared fit split of the Hubble Bay 5 flight record, and judged on the layers held out.
#
# ## Contents
# - [1. MLI Impact Damage](#1-mli-impact-damage)
# - [2. Setup & Parameters](#2-setup--parameters)
# - [3. Inputs & Audit](#3-inputs--audit)
# - [4. Relations](#4-relations)
# - [5. Calibration](#5-calibration)
# - [6. Held-Out Prediction](#6-held-out-prediction)
# - [7. Penetration Depth](#7-penetration-depth)
# - [8. Per-Impact Damage](#8-per-impact-damage)
# - [9. Target Swap](#9-target-swap)
# - [10. Gaps, Gates & Summary](#10-gaps-gates--summary)
#
# **Goal:** decide from flight-returned layer statistics whether a sourced hole relation plus a two-parameter debris-cloud law reproduces how deep impacts reach into a 17-layer blanket, before MLI damage enters the fault pack.
# **Deliverables:** the resolved blanket constructions and gap records, the calibration ensemble per fragmentation law, held-out predictions against the Bay 5 table, the penetration-depth distribution, per-impact hole, petal, crack and exposed-area records, a mass and speed sweep, gates and a compute plot.
# **Acceptance:** the held-out per-layer counts, size distribution and type split are not rejected by their posterior-predictive tests, the deepest observed feature is not extreme under the model, and no full-stack perforation is predicted where none was found; every result is stated with its numbers whether or not it agrees.

# %% [markdown]
# ## 2. Setup & Parameters
# Load the libraries, read the knobs, assert the scheduled GPU and start the compute sampler.

# %% [markdown]
# ### 2.1 Imports
# Load the file, table, plotting and GPU APIs this notebook uses.

# %%
# Load the libraries this experiment uses, each with its role.
print('[mli_damage_v1] Load the libraries this experiment uses, each with its role', flush=True)
import json  # sidecars and the summary
import os  # documented knobs
import subprocess  # device query
import sys  # interpreter version
import time  # elapsed time
from pathlib import Path  # artifact paths

import cupy as cp  # GPU Monte Carlo arrays
import matplotlib.pyplot as plt  # figures
import numpy as np  # host arrays
import pandas as pd  # tables
import psutil  # host resources
from IPython.display import display  # tables
from matplotlib.patches import Circle  # hole geometry
from tqdm.auto import tqdm  # loop progress

from dtlib.run import file_age_s  # cache age of a reused artifact
from dtlib import mli_damage as md  # the MLI damage model
from dtlib import telemetry  # background compute sampler

print(f"[mli imports] python={sys.version.split()[0]} numpy={np.__version__} pandas={pd.__version__} cupy={cp.__version__} mli_damage={md.__file__}", flush=True)

# %% [markdown]
# ### 2.2 Parameters
# The model knobs come from `mli_damage.mli_knobs`; the inputs, sweep and cadence knobs follow. Test mode shrinks only the sample counts.

# %%
# Resolve the parameters and the output tree.
RUN_MODE = os.environ.get("DT_RUN_MODE", "full")
SEED = int(os.environ.get("DT_SEED", "50"))
PACKAGE_ROOT = Path(os.environ.get("DT_PACKAGE_ROOT", Path.cwd()))
ATTEMPT_ROOT = Path(os.environ["DT_ATTEMPT_ROOT"])
SOURCES_ATTEMPT = Path(os.environ["DT_DAMAGE_SOURCES_ATTEMPT"])  # the damage_sources_v1 attempt of config/damage/sources_mli_v1.yaml
STACKS_CONFIG = PACKAGE_ROOT / os.environ.get("DT_MLI_STACKS", "config/damage/mli_stacks_v1.yaml")
IMPACTORS = os.environ.get("DT_MLI_IMPACTOR_SAMPLES", "")  # lane L2 sampler output (parquet); empty uses the sweep only
EXPECTED_GPUS = int(os.environ.get("DT_EXPECTED_GPUS", "1"))
SWEEP_POINTS = int(os.environ.get("DT_MLI_SWEEP_POINTS", "64" if RUN_MODE == "full" else "16"))
SWEEP_SPEED = os.environ.get("DT_MLI_SWEEP_SPEED_FACT", "heaney_2010:speed_range_kms")  # catalog fact bounding the swept speeds
POPULATION_RECORDS = int(os.environ.get("DT_MLI_POPULATION_RECORDS", "20000" if RUN_MODE == "full" else "2000"))
EXAMPLE_MIN_DEPTH = int(os.environ.get("DT_MLI_EXAMPLE_MIN_DEPTH", "2"))
POLL_S = float(os.environ.get("DT_SOURCES_POLL_S", "5"))
KNOBS = md.mli_knobs(RUN_MODE)
OUTPUT_ROOT = ATTEMPT_ROOT / "outputs"
TABLES, FIGURES, CHECKPOINTS = OUTPUT_ROOT / "tables", OUTPUT_ROOT / "figures", ATTEMPT_ROOT / "checkpoints"
for folder in tqdm((TABLES, FIGURES, CHECKPOINTS), desc="folders"):
    folder.mkdir(parents=True, exist_ok=True)
started = time.perf_counter()
np.random.seed(SEED)
cp.random.seed(SEED)
print(f"[mli params] run_mode={RUN_MODE} seed={SEED} attempt={ATTEMPT_ROOT} sources={SOURCES_ATTEMPT.name} stacks={STACKS_CONFIG}", flush=True)
print(f"[mli params] knobs={ {k: v for k, v in KNOBS.items() if k != 'priors'} }", flush=True)
print(f"[mli params] priors={KNOBS['priors']} impactors={IMPACTORS or 'none'} sweep={SWEEP_POINTS} points speed fact {SWEEP_SPEED}", flush=True)

# %% [markdown]
# ### 2.3 Device & Compute Sampler
# Assert the scheduled GPU against the expected count and start sampling CPU, memory, device, disk and network.

# %%
# Check the allocation and start the sampler.
count = cp.cuda.runtime.getDeviceCount()
props = cp.cuda.runtime.getDeviceProperties(0)
smi = subprocess.run(["nvidia-smi", "--query-gpu=uuid,name,memory.total", "--format=csv,noheader"], capture_output=True, text=True, check=True).stdout.strip()
print(f"[mli device] job={os.environ.get('SLURM_JOB_ID', 'absent')} detected={count} expected={EXPECTED_GPUS} device={props['name'].decode()} vram_gib={props['totalGlobalMem'] / 2**30:.1f} cuda_runtime={cp.cuda.runtime.runtimeGetVersion()} smi='{smi}'", flush=True)
if count != EXPECTED_GPUS:
    raise SystemExit(f"detected {count} GPUs, expected {EXPECTED_GPUS}")
sampler = telemetry.Sampler(interval_s=POLL_S).start()
sampler.set_phase("inputs")
print(f"[mli compute] sampling every {POLL_S} s cpus={psutil.cpu_count()} ram_gib={psutil.virtual_memory().total / 2**30:.0f}", flush=True)

# %% [markdown]
# ## 3. Inputs & Audit
# Read the relations and constructions from their facts, load the Bay 5 table, audit it and declare the fit split.

# %% [markdown]
# ### 3.1 Relations From Facts
# Every constant of the hole relation, the damage-equation exponents, the survey completeness and the cracking evidence is read from the catalog attempt.

# %%
# Resolve the relations.
facts = md.Facts(SOURCES_ATTEMPT / "outputs/tables/facts.csv")
config = md.load_config(STACKS_CONFIG)
rel = md.resolve_relations(config, facts)
print(f"[mli relations] facts={facts.path} rows={len(facts.table)}", flush=True)
print(f"[mli relations] Neish-Kibe c0={rel.c0} A={rel.a} B={rel.b} at {rel.v_ref_kms} km/s, {rel.projectile_ref} {rel.rho_ref_gcc} g/cm3, normal incidence", flush=True)
print(f"[mli relations] Table 2 ITH={rel.ith} OTH={rel.oth}; clean holes above dp/T={rel.clean_hole_ratio}", flush=True)
print(f"[mli relations] completeness: through-holes {rel.th_complete_um} um; craters {rel.crater_limits_um} um weighted {rel.crater_weights}; layer 1 craters up to {rel.crater_max_layer1_um} um", flush=True)
print(f"[mli relations] cracking evidence: {rel.crack_thickness_um:g} um {rel.crack_material}: '{rel.crack_statement}'", flush=True)
relations = pd.DataFrame([{"relation": k, "value": json.dumps(v) if isinstance(v, dict | list) else v} for k, v in rel.__dict__.items()])
relations.to_csv(TABLES / "relations.csv", index=False)
display(relations)

# %% [markdown]
# ### 3.2 Blanket Constructions
# Resolve every stack in the configuration: sourced stacks get their layers, unsourced stacks keep their gap record and are not simulated.

# %%
# Resolve the stacks.
stacks = md.resolve_stacks(config, facts)
rows = []
for stack in tqdm(stacks.values(), desc='mli_damage_v1: Resolve the stacks', leave=False):
    for layer in stack.layers:
        rows.append({"stack": stack.stack_id, "target": stack.target, "layer": layer.index, "role": layer.role, "material": layer.material, "thickness_um": layer.thickness_um, "morphology": layer.morphology})
    if not stack.layers:
        rows.append({"stack": stack.stack_id, "target": stack.target, "layer": None, "role": stack.status, "material": stack.known.get("outer_material", ""), "thickness_um": None, "morphology": stack.gap})
    print(f"[mli stacks] {stack.stack_id} ({stack.target}) status={stack.status} layers={len(stack.layers)} hosts={stack.hosts} known={stack.known}", flush=True)
layers_table = pd.DataFrame(rows)
layers_table.to_csv(TABLES / "stacks.csv", index=False)
bay5 = stacks[config["observations"]["stack"]]
crack = md.check_crack_evidence(bay5, rel)
print(f"[mli stacks] validation stack {bay5.stack_id}: {len(bay5.layers)} layers, areal thickness {bay5.thickness_um.sum():.2f} um; cracking eligible={crack['crack_eligible']}", flush=True)
display(layers_table)

# %% [markdown]
# ### 3.3 Bay 5 Table & Fit Split
# The table counts features by diameter bin and layer; the bin edges come from the row labels. The fit split is declared by knob before any fit is run.

# %%
# Load and audit the observed table.
obs, labels, edges = md.observed_table(SOURCES_ATTEMPT / "outputs/tables" / config["observations"]["table"])
deepest_obs = int(facts.num(config["observations"]["deepest_feature_layer"]))
stack_layers_obs = int(facts.num(config["observations"]["stack_layers"]))
no_full = int(facts.num(config["observations"]["no_full_penetration_layers"]))
layers_obs = list(obs.index)
holdout_layers = [layer for layer in layers_obs if layer not in KNOBS["fit_layers"]]
audit = pd.DataFrame({"layer": layers_obs, "bins_sum": obs[labels].sum(axis=1).to_numpy(), "total": obs["Total Features"].to_numpy(),
                      "through_plus_craters": (obs["Through-Holes"] + obs["Craters"]).to_numpy(), "missing": obs.isna().sum(axis=1).to_numpy()})
audit["consistent"] = (audit.bins_sum == audit.total) & (audit.through_plus_craters == audit.total) & (audit.missing == 0)
audit["split"] = ["fit" if layer in KNOBS["fit_layers"] else "holdout" for layer in layers_obs]
audit.to_csv(TABLES / "observed_audit.csv", index=False)
obs.to_csv(TABLES / "observed.csv")
print(f"[mli observed] {len(layers_obs)} layers x {len(labels)} bins; edges {edges.tolist()}; consistent rows {int(audit.consistent.sum())}/{len(audit)}", flush=True)
print(f"[mli observed] fit layers {KNOBS['fit_layers']}, holdout layers {holdout_layers}; deepest feature layer {deepest_obs} of {stack_layers_obs}; no feature through all {no_full}", flush=True)
if not audit.consistent.all():
    raise SystemExit(f"Bay 5 table rows inconsistent: {audit[~audit.consistent].to_dict(orient='records')}")
display(audit)

# %% [markdown]
# ### 3.4 Observed Features By Layer
# The raw record: totals, through-holes and craters per layer, and the size distribution of each layer as a heat map.

# %%
# Plot the observed table.
print('[mli_damage_v1] Plot the observed table', flush=True)
print("[mli figure] observed features by layer and size", flush=True)
figure, axes = plt.subplots(1, 2, figsize=(13, 4.5))
for column, color in (("Total Features", "#76b900"), ("Through-Holes", "#1f77b4"), ("Craters", "#d62728")):
    axes[0].semilogy(layers_obs, obs[column].clip(lower=0.5), "o-", color=color, label=column)
axes[0].axvspan(min(KNOBS["fit_layers"]) - 0.5, max(KNOBS["fit_layers"]) + 0.5, color="#3a3a3a", alpha=0.12, label="fit split")
axes[0].set_xlabel("layer")
axes[0].set_ylabel("features (zero drawn at 0.5)")
axes[0].legend(fontsize=8)
image = axes[1].imshow(np.log10(obs[labels].to_numpy(float) + 1), aspect="auto", cmap="viridis", origin="lower", extent=[-0.5, len(labels) - 0.5, 0.5, len(layers_obs) + 0.5])
axes[1].set_xticks(range(len(labels)), labels, rotation=45, fontsize=7)
axes[1].set_xlabel("feature diameter bin (um)")
axes[1].set_ylabel("layer")
figure.colorbar(image, ax=axes[1], label="log10(count + 1)")
figure.tight_layout()
figure.savefig(FIGURES / "observed.png", dpi=110)
(FIGURES / "observed.sidecar.json").write_text(obs.reset_index().to_json(orient="records", indent=2))
plt.show()

# %% [markdown]
# ## 4. Relations
# Check the hole relation and the equivalent-diameter scaling before any fit uses them.

# %% [markdown]
# ### 4.1 Neish-Kibe Hole Relation
# The device inverse is checked against an exact bisection of `damage_sources.neish_kibe_projectile_over_t`; the curve shows hole over projectile against projectile over thickness, with the Burchell transition-regime factor and the convergence ratio from the catalog for reference.

# %%
# Verify and plot the hole relation.
sampler.set_phase("relations")
x_grid = np.logspace(np.log10(rel.c0 * 1.0001), 3, 4000)
exact = md.nk_hole_over_t_exact(x_grid, rel, KNOBS["nk_iters"])
device = cp.asnumpy(md.nk_hole_over_t(cp.asarray(x_grid, dtype=cp.float32), rel, cp, KNOBS["nk_iters"]))
nk_err = float(np.max(np.abs(device / exact - 1)))
factor = [facts.num(["burchell_2026", "neish_factor", i]) for i in range(3)]
converge = [facts.num(["burchell_2026", "convergence", i]) for i in range(2)]
print(f"[mli nk] device inverse against exact bisection: max relative error {nk_err:.2e} over {len(x_grid)} points", flush=True)
print(f"[mli nk] Burchell: hole over projectile typically {factor[0]} for dp/T {factor[1]} to {factor[2]}; holes converge above dp/T {converge}", flush=True)
in_band = (x_grid >= factor[1]) & (x_grid <= factor[2])
print(f"[mli nk] Neish-Kibe hole over projectile in that band: {np.min(exact[in_band] / x_grid[in_band]):.2f} to {np.max(exact[in_band] / x_grid[in_band]):.2f}", flush=True)
figure, axis = plt.subplots(figsize=(8, 4.5))
axis.semilogx(x_grid, exact / x_grid, color="#76b900", label="Neish-Kibe equation 3, Dh/dp")
axis.axhline(factor[0], color="#3a3a3a", ls=":", label=f"Burchell factor {factor[0]}")
axis.axvspan(factor[1], factor[2], color="#3a3a3a", alpha=0.1)
axis.axvspan(converge[0], converge[1], color="#1f77b4", alpha=0.1, label="convergence range")
axis.axvline(rel.c0, color="#d62728", ls="--", label=f"perforation limit c0 = {rel.c0}")
axis.set_xlabel("projectile diameter over film thickness dp/T")
axis.set_ylabel("hole over projectile diameter")
axis.legend(fontsize=8)
figure.tight_layout()
figure.savefig(FIGURES / "neish_kibe.png", dpi=110)
(FIGURES / "neish_kibe.sidecar.json").write_text(json.dumps({"c0": rel.c0, "a": rel.a, "b": rel.b, "max_rel_err": nk_err, "burchell_factor": factor, "convergence": converge}, indent=2))
plt.show()

# %% [markdown]
# ### 4.2 Equivalent Diameter & Petal Ratio
# A projectile of any density, speed and angle is mapped to the Neish-Kibe reference projectile that opens the same outer through-hole by the Table 2 exponents; the same table gives the outer over inner through-hole ratio used for petal length.

# %%
# Tabulate the scaling at the two evaluation densities.
rows = []
for rho in rel.eval_densities_gcc:
    for v in (rel.v_ref_kms,):
        for dp in (rel.c0 * bay5.layers[0].thickness_um, bay5.layers[0].thickness_um, rel.clean_hole_ratio * bay5.layers[0].thickness_um):
            rows.append({"rho_gcc": rho, "v_kms": v, "dp_um": dp, "d_equiv_um": float(md.equivalent_diameter_um(dp, rho, v, 0.0, rel)), "oth_over_ith": float(md.oth_over_ith(dp, rho, v, 0.0, rel))})
scaling = pd.DataFrame(rows)
scaling.to_csv(TABLES / "scaling.csv", index=False)
print(f"[mli scaling] exponents beta/alpha={rel.oth['beta'] / rel.oth['alpha']:.3f}, gamma/alpha={rel.oth['gamma'] / rel.oth['alpha']:.3f}; OTH/ITH from {scaling.oth_over_ith.min():.3f} to {scaling.oth_over_ith.max():.3f}", flush=True)
display(scaling.round(4))

# %% [markdown]
# ## 5. Calibration
# Fit the population index, the fragmentation constant, the crater-formation threshold, the spreading factor and the two scatters on the fit split, once per declared fragmentation law, on common random numbers.

# %% [markdown]
# ### 5.1 Cache Check
# The calibration is keyed on the facts, the stack configuration, the observed table, the model source and every knob; a hit is loaded instead of recomputed.

# %%
# Look up the calibration cache.
source_file = Path(md.__file__)
key = md.identity(facts.path, STACKS_CONFIG, SOURCES_ATTEMPT / "outputs/tables" / config["observations"]["table"], source_file, extra={"knobs": KNOBS, "seed": SEED})
cache_path = CHECKPOINTS / f"calibration_{key[:16]}.parquet"
if cache_path.exists():
    age = file_age_s(cache_path)
    print(f"[mli cache] hit key={key[:16]} path={cache_path} age_s={age:.0f}", flush=True)
else:
    print(f"[mli cache] miss key={key[:16]} path={cache_path}; calibrating {len(KNOBS['laws'])} laws", flush=True)

# %% [markdown]
# ### 5.2 Fit Per Fragmentation Law
# Random search over the prior box, then rounds of resampling around the best candidates with a shrinking step. Laws: `constant` keeps a fixed fraction of the unconsumed diameter at every layer; `thickness` keeps exp(-frag T/d).

# %%
# Run or load the calibration.
sampler.set_phase("calibration")
if cache_path.exists():
    candidates = pd.read_parquet(cache_path)
else:
    parts = []
    for law in tqdm(KNOBS["laws"], desc="fragmentation laws"):
        t0 = time.perf_counter()
        print(f"[mli fit] law {law}: {md.LAWS[law]}; {KNOBS['candidates']} candidates x {KNOBS['refine_rounds'] + 1} rounds on {KNOBS['fit_impacts']} impacts", flush=True)
        part = md.calibrate(cp, bay5, rel, obs, labels, edges, KNOBS, SEED, law,
                            progress=lambda r, d, s, law=law: print(f"[mli fit] law {law} round {r}: best deviance {d:.3f}, step {s:.3f}", flush=True))
        parts.append(part)
        print(f"[mli fit] law {law} done: {len(part)} candidates, best deviance {part.deviance.min():.3f}, wall {time.perf_counter() - t0:.1f} s", flush=True)
    candidates = pd.concat(parts, ignore_index=True)
    tmp = cache_path.with_suffix(".tmp")
    candidates.to_parquet(tmp)
    tmp.replace(cache_path)
    print(f"[mli cache] wrote {cache_path} ({len(candidates)} rows)", flush=True)
candidates.to_parquet(TABLES / "candidates.parquet")
display(candidates.sort_values("deviance").groupby("law").head(3).round(4))

# %% [markdown]
# ### 5.3 Ensemble & Law Selection
# Each law keeps the candidates within the chi-square band of its minimum deviance; the law with the lower fit-split deviance is selected for the gates, a rule fixed before the held-out layers are predicted. Candidates on a prior bound are flagged.

# %%
# Build the ensembles and select the law.
ensembles, band = {}, None
law_rows = []
for law, group in tqdm(candidates.groupby("law"), desc='mli_damage_v1: Build the ensembles and select the law', leave=False):
    ens, band = md.ensemble(group, KNOBS, SEED)
    ensembles[law] = ens
    best = ens.iloc[0]
    on_bound = []
    for name in md.PARAMS:
        kind, (lo, hi) = md.prior_of(name, law, KNOBS["priors"])
        span = (np.log(hi) - np.log(lo)) if kind == "log" else (hi - lo)
        value = (np.log(best[name]) - np.log(lo)) / span if kind == "log" else (best[name] - lo) / span
        if value < 0.01:
            on_bound.append(f"{name} at lower bound {lo:g}")
        elif value > 0.99:
            on_bound.append(f"{name} at upper bound {hi:g}")
    law_rows.append({"law": law, "min_deviance": float(group.deviance.min()), "ensemble": len(ens), "band": band, **{f"best_{p}": float(best[p]) for p in md.PARAMS},
                     **{f"range_{p}": f"{ens[p].min():.4g} to {ens[p].max():.4g}" for p in md.PARAMS}, "on_prior_bound": ",".join(on_bound) or "none"})
    print(f"[mli ensemble] law {law}: min deviance {group.deviance.min():.3f}, {len(ens)} members within {band:.2f}; best {dict((p, round(float(best[p]), 4)) for p in md.PARAMS)}; on bound: {on_bound or 'none'}", flush=True)
laws = pd.DataFrame(law_rows).sort_values("min_deviance").reset_index(drop=True)
selected = str(laws.law.iloc[0])
laws["selected"] = laws.law == selected
laws.to_csv(TABLES / "laws.csv", index=False)
print(f"[mli ensemble] selected law by fit-split deviance: {selected}", flush=True)
display(laws.T)

# %% [markdown]
# ### 5.4 Calibration Landscape
# Deviance of every candidate of the selected law against each parameter, with the ensemble highlighted.

# %%
# Plot the calibration landscape.
print('[mli_damage_v1] Plot the calibration landscape', flush=True)
print(f"[mli figure] calibration landscape for law {selected}", flush=True)
group = candidates[candidates.law == selected]
figure, axes = plt.subplots(2, 3, figsize=(13, 7))
for axis, name in zip(axes.ravel(), md.PARAMS, strict=True):
    axis.scatter(group[name], group.deviance, s=2, color="#3a3a3a", alpha=0.3)
    axis.scatter(ensembles[selected][name], ensembles[selected].deviance, s=6, color="#76b900")
    axis.set_xscale("log" if md.prior_of(name, selected, KNOBS["priors"])[0] == "log" else "linear")
    axis.set_ylim(group.deviance.min() - 1, group.deviance.min() + 40)
    axis.set_xlabel(name)
    axis.set_ylabel("fit deviance")
figure.tight_layout()
figure.savefig(FIGURES / "calibration.png", dpi=110)
(FIGURES / "calibration.sidecar.json").write_text(laws.to_json(orient="records", indent=2))
plt.show()

# %% [markdown]
# ## 6. Held-Out Prediction
# Predict the whole table from each ensemble member on fresh random numbers, normalised to the observed layer 1 through-holes, and compare the held-out layers.

# %% [markdown]
# ### 6.1 Ensemble Predictions
# Expected counts by layer, bin and type, the survival of the deepest detected feature, the perforated-layer distribution and the full-stack perforation fraction.

# %%
# Predict with every ensemble of every law.
sampler.set_phase("prediction")
predictions = {}
for law, ens in tqdm(ensembles.items(), desc="law ensembles"):
    t0 = time.perf_counter()
    predictions[law] = md.predict(cp, bay5, rel, obs, labels, edges, ens, KNOBS, SEED)
    p = predictions[law]
    total = (p["th_bins"] + p["cr_bins"]).sum(axis=2).mean(axis=0)
    print(f"[mli predict] law {law}: {len(ens)} members x {KNOBS['predict_impacts']} impacts in {time.perf_counter() - t0:.1f} s; mean features by layer {np.round(total[:len(layers_obs)], 2).tolist()}; full perforation fraction {p['full'].mean():.2e}", flush=True)
cells = []
for law, p in predictions.items():
    for i, layer in enumerate(layers_obs):
        for j, label in enumerate(labels):
            cells.append({"law": law, "layer": layer, "bin": label, "split": "fit" if layer in KNOBS["fit_layers"] else "holdout", "observed": int(obs.loc[layer, label]),
                          "expected_mean": float((p["th_bins"][:, i, j] + p["cr_bins"][:, i, j]).mean()), "through_mean": float(p["th_bins"][:, i, j].mean()), "crater_mean": float(p["cr_bins"][:, i, j].mean())})
pd.DataFrame(cells).to_csv(TABLES / "predictions_bins.csv", index=False)
print(f"[mli predict] wrote {TABLES / 'predictions_bins.csv'} ({len(cells)} cells)", flush=True)

# %% [markdown]
# ### 6.2 Posterior-Predictive Agreement
# Replicate the Bay 5 record by drawing an ensemble member and Poisson counts; the p-value of each statistic is the fraction of replicas at least as discrepant as the observation under the ensemble-mean expectation.

# %%
# Compute the posterior-predictive statistics on the device.
rs = cp.random.RandomState(SEED + 2)
hold_idx = [layers_obs.index(layer) for layer in holdout_layers]


def ppc(expected_members, observed, name, law):
    """Posterior-predictive deviance p-value of one statistic, with per-cell predictive intervals."""
    e = cp.asarray(expected_members, dtype=cp.float64)
    pick = rs.randint(0, e.shape[0], size=KNOBS["replicas"])
    reps = rs.poisson(e[pick]).astype(cp.float64)
    mean = e.mean(axis=0) + 1e-12
    d_obs = float(md.poisson_deviance(cp, cp.asarray(observed, dtype=cp.float64)[None, :], mean[None, :])[0])
    d_rep = md.poisson_deviance(cp, reps, mean[None, :])
    tail = (1 - KNOBS["interval"]) / 2
    lo, hi = cp.quantile(reps, tail, axis=0), cp.quantile(reps, 1 - tail, axis=0)
    inside = ((cp.asarray(observed) >= lo) & (cp.asarray(observed) <= hi)).sum()
    return {"law": law, "statistic": name, "cells": len(observed), "observed_total": float(np.sum(observed)), "expected_total": float(mean.sum()), "deviance_observed": d_obs,
            "p_value": float((d_rep >= d_obs).mean()), "cells_inside_interval": int(inside), "interval": KNOBS["interval"]}, cp.asnumpy(lo), cp.asnumpy(hi)


agreement, bands = [], {}
for law, p in tqdm(predictions.items(), desc='mli_damage_v1: Compute the posterior-predictive statistics o', leave=False):
    tot = (p["th_bins"] + p["cr_bins"]).sum(axis=2)
    stat, lo, hi = ppc(tot[:, hold_idx], obs.loc[holdout_layers, "Total Features"].to_numpy(float), "held-out features per layer", law)
    agreement.append(stat)
    bands[law] = {"total": (lo, hi)}
    pooled = (p["th_bins"] + p["cr_bins"])[:, hold_idx, :].sum(axis=1)
    stat, lo, hi = ppc(pooled, obs.loc[holdout_layers, labels].sum(axis=0).to_numpy(float), "held-out size distribution, pooled", law)
    agreement.append(stat)
    split = np.concatenate([p["th_bins"].sum(axis=2)[:, hold_idx], p["cr_bins"].sum(axis=2)[:, hold_idx]], axis=1)
    stat, lo, hi = ppc(split, np.concatenate([obs.loc[holdout_layers, "Through-Holes"].to_numpy(float), obs.loc[holdout_layers, "Craters"].to_numpy(float)]), "held-out through-holes and craters per layer", law)
    agreement.append(stat)
    full_bins = (p["th_bins"] + p["cr_bins"]).sum(axis=2)
    for i, layer in enumerate(layers_obs):
        _, lo_l, hi_l = ppc(full_bins[:, [i]], np.array([float(obs.loc[layer, "Total Features"])]), f"layer {layer}", law)
        bands[law].setdefault("by_layer", []).append((float(lo_l[0]), float(hi_l[0])))
    for row in agreement[-3:]:
        print(f"[mli ppc] law {law} {row['statistic']}: observed {row['observed_total']:.0f}, expected {row['expected_total']:.2f}, deviance {row['deviance_observed']:.2f}, p={row['p_value']:.4f}, cells inside {row['cells_inside_interval']}/{row['cells']}", flush=True)
agreement = pd.DataFrame(agreement)
agreement.to_csv(TABLES / "agreement.csv", index=False)
display(agreement.round(4))

# %% [markdown]
# ### 6.3 Features By Layer, Predicted And Observed
# Per-layer totals with the ensemble predictive interval for both laws; the fit split is shaded.

# %%
# Plot features by layer.
print('[mli_damage_v1] Plot features by layer', flush=True)
print("[mli figure] features by layer, predicted against observed", flush=True)
figure, axes = plt.subplots(1, 3, figsize=(16, 4.8))
colors = {"constant": "#1f77b4", "thickness": "#76b900"}
n_show = len(bay5.layers)
for law, p in predictions.items():
    tot = (p["th_bins"] + p["cr_bins"]).sum(axis=2)
    mean = tot.mean(axis=0)[:n_show]
    axes[0].semilogy(range(1, n_show + 1), np.maximum(mean, 1e-3), "-", color=colors.get(law, "#3a3a3a"), label=f"{law} law mean{' (selected)' if law == selected else ''}")
    lo, hi = np.array(bands[law]["by_layer"]).T
    axes[0].fill_between(layers_obs, np.maximum(lo, 0.5), np.maximum(hi, 0.5), color=colors.get(law, "#3a3a3a"), alpha=0.15)
    for axis, kind, column in ((axes[1], "th_bins", "Through-Holes"), (axes[2], "cr_bins", "Craters")):
        axis.semilogy(range(1, n_show + 1), np.maximum(p[kind].sum(axis=2).mean(axis=0)[:n_show], 1e-3), "-", color=colors.get(law, "#3a3a3a"), label=f"{law} law")
for axis, column in ((axes[0], "Total Features"), (axes[1], "Through-Holes"), (axes[2], "Craters")):
    axis.semilogy(layers_obs, obs[column].clip(lower=0.5), "ko", label="Bay 5 observed (zero at 0.5)")
    axis.axvspan(min(KNOBS["fit_layers"]) - 0.5, max(KNOBS["fit_layers"]) + 0.5, color="#3a3a3a", alpha=0.12)
    axis.axvline(stack_layers_obs + 0.5, color="#d62728", ls=":")
    axis.set_title(column, fontsize=10)
    axis.set_xlabel("layer")
    axis.set_ylim(1e-3, 2e3)
axes[0].set_ylabel("features in the Bay 5 samples")
axes[0].legend(fontsize=7)
figure.tight_layout()
figure.savefig(FIGURES / "features_by_layer.png", dpi=110)
(FIGURES / "features_by_layer.sidecar.json").write_text(json.dumps({law: {"mean_total": (p["th_bins"] + p["cr_bins"]).sum(axis=2).mean(axis=0).tolist(), "interval_by_layer": bands[law]["by_layer"]} for law, p in predictions.items()}, indent=2))
plt.show()

# %% [markdown]
# ### 6.4 Size Distributions By Layer
# Observed bin counts against the selected law's ensemble mean for every layer of the table.

# %%
# Plot the size distribution of every layer.
print('[mli_damage_v1] Plot the size distribution of every layer', flush=True)
print(f"[mli figure] size distributions by layer for law {selected}", flush=True)
p = predictions[selected]
figure, axes = plt.subplots(2, 4, figsize=(16, 7), sharex=True)
for axis, (i, layer) in zip(axes.ravel(), enumerate(layers_obs), strict=False):
    e = (p["th_bins"][:, i] + p["cr_bins"][:, i])
    axis.bar(range(len(labels)), obs.loc[layer, labels].to_numpy(float), color="#3a3a3a", alpha=0.5, label="observed")
    axis.plot(range(len(labels)), e.mean(axis=0), "o-", color="#76b900", label="predicted mean")
    axis.fill_between(range(len(labels)), np.percentile(e, 5, axis=0), np.percentile(e, 95, axis=0), color="#76b900", alpha=0.2, label="ensemble 5 to 95 percent")
    axis.set_title(f"layer {layer} ({'fit' if layer in KNOBS['fit_layers'] else 'holdout'})", fontsize=9)
    axis.set_xticks(range(len(labels)), labels, rotation=60, fontsize=6)
axes.ravel()[0].legend(fontsize=7)
figure.tight_layout()
figure.savefig(FIGURES / "size_by_layer.png", dpi=110)
(FIGURES / "size_by_layer.sidecar.json").write_text(json.dumps({"law": selected, "labels": labels, "mean": (p["th_bins"] + p["cr_bins"]).mean(axis=0).tolist()}, indent=2))
plt.show()

# %% [markdown]
# ## 7. Penetration Depth
# The per-impact perforated-layer distribution, the deepest detected feature in a Bay 5-sized record, and the full-stack perforation expectation.

# %%
# Evaluate the depth bound and plot the distributions.
sampler.set_phase("depth")
depth_rows = []
for law, p in predictions.items():
    lam = p["impacts"]
    # a Poisson record of lam perforating impacts: P(deepest detected feature < L) = exp(-lam S(L))
    p_le = np.exp(-lam * p["survival"][:, deepest_obs])  # nothing at layer deepest_obs + 1 or deeper
    p_lt = np.exp(-lam * p["survival"][:, deepest_obs - 1])
    p_zero_full = np.exp(-lam * p["full"])
    depth_rows.append({"law": law, "expected_perforating_impacts": float(lam.mean()), "p_deepest_le_observed": float(p_le.mean()), "p_deepest_ge_observed": float(1 - p_lt.mean()),
                       "two_sided_p": float(min(1.0, 2 * min(p_le.mean(), 1 - p_lt.mean()))), "expected_full_perforations": float((lam * p["full"]).mean()), "p_zero_full": float(p_zero_full.mean()),
                       "mean_perforated_layers": float((p["perforated_hist"] * np.arange(p["perforated_hist"].shape[1])).sum(axis=1).mean())})
    print(f"[mli depth] law {law}: {lam.mean():.1f} perforating impacts; P(deepest <= {deepest_obs}) {p_le.mean():.4f}, P(deepest >= {deepest_obs}) {1 - p_lt.mean():.4f}; expected full perforations {(lam * p['full']).mean():.3e}, P(none) {p_zero_full.mean():.4f}", flush=True)
depth = pd.DataFrame(depth_rows)
depth.to_csv(TABLES / "depth.csv", index=False)
figure, axes = plt.subplots(1, 2, figsize=(13, 4.5))
for law, p in predictions.items():
    hist = p["perforated_hist"].mean(axis=0)
    axes[0].semilogy(range(len(hist)), np.maximum(hist, 1e-7), "o-", color=colors.get(law, "#3a3a3a"), label=f"{law} law")
    lam = p["impacts"][:, None]
    cdf = np.exp(-lam * p["survival"][:, 1:]).mean(axis=0)  # P(deepest detected < L + 1) for L = 1..n
    axes[1].step(range(1, len(cdf) + 1), cdf, where="post", color=colors.get(law, "#3a3a3a"), label=f"{law} law")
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
# ## 8. Per-Impact Damage
# Run single impacts through the validation stack with the selected law's best member: a population draw at the reference state, a mass and speed sweep, and the lane L2 sampler slot.

# %% [markdown]
# ### 8.1 Population Records
# Draw perforating impactors from the fitted population at the Neish-Kibe reference state and record holes, depth, petals, cracking and exposed area per impact.

# %%
# Draw and record the population.
sampler.set_phase("records")
best = {name: float(ensembles[selected].iloc[0][name]) for name in md.PARAMS}
best["law"] = selected
u = np.random.default_rng(SEED).uniform(1e-9, 1.0, POPULATION_RECORDS)
dp_pop = rel.c0 * bay5.layers[0].thickness_um * u ** (-1 / best["s"])
records = md.impact_records(cp, bay5, rel, best, dp_pop, np.full_like(dp_pop, rel.rho_ref_gcc), np.full_like(dp_pop, rel.v_ref_kms), np.zeros_like(dp_pop), SEED + 3, KNOBS["nk_iters"])
records.to_parquet(TABLES / "population_records.parquet")
print(f"[mli records] {len(records)} impacts at {rel.rho_ref_gcc} g/cm3, {rel.v_ref_kms} km/s, normal: perforated layers mean {records.perforated_layers.mean():.2f} max {records.perforated_layers.max()}; petaled {records.petaled.mean():.3f}; crack eligible {records.crack_eligible.mean():.3f}", flush=True)
print(f"[mli records] Table 2 OTH over ITH below one (outside the test range, no ripping zone) for {int((records.petaled & (records.oth_over_ith_eq1 < 1)).sum())} petaled impacts", flush=True)
print(f"[mli records] petal length median {records.petal_length_um[records.petaled].median():.1f} um; exposed underlying area median {records.exposed_underlying_area_mm2.median():.4f} mm2, max {records.exposed_underlying_area_mm2.max():.3f} mm2", flush=True)
display(records.drop(columns=["hole_um_by_layer", "feature_um_by_layer"]).describe().T.round(4))

# %% [markdown]
# ### 8.2 Mass & Speed Sweep
# Perforated layers over a grid of projectile diameter, from the outer-layer limit to the diameter behind the largest observed layer 1 hole, and speed over the catalog's stated hypervelocity test range, at both evaluation densities and normal incidence.

# %%
# Run the sweep.
print('[mli_damage_v1] Run the sweep', flush=True)
d_max = float(md.damage_sources.neish_kibe_projectile_over_t(facts.num(config["observations"]["layer1_through_hole_max_um"]) / bay5.layers[0].thickness_um, rel.c0, rel.a, rel.b)) * bay5.layers[0].thickness_um
v_src, v_fact = SWEEP_SPEED.split(":")
v_lo, v_hi = facts.num([v_src, v_fact, 0]), facts.num([v_src, v_fact, 1])
dp_axis = np.geomspace(rel.c0 * bay5.layers[0].thickness_um, d_max, SWEEP_POINTS)
v_axis = np.linspace(v_lo, v_hi, SWEEP_POINTS)
sweep_rows = []
for rho in tqdm(rel.eval_densities_gcc, desc="sweep densities"):
    dd, vv = np.meshgrid(dp_axis, v_axis)
    rec = md.impact_records(cp, bay5, rel, best, dd.ravel(), np.full(dd.size, rho), vv.ravel(), np.zeros(dd.size), SEED + 4, KNOBS["nk_iters"])
    rec["rho_gcc"] = rho
    sweep_rows.append(rec.drop(columns=["hole_um_by_layer", "feature_um_by_layer"]))
    print(f"[mli sweep] rho {rho} g/cm3: dp {dp_axis[0]:.1f} to {dp_axis[-1]:.1f} um, v {v_lo} to {v_hi} km/s; perforated layers up to {rec.perforated_layers.max()}, full perforations {int(rec.full_perforation.sum())}", flush=True)
sweep = pd.concat(sweep_rows, ignore_index=True)
sweep["mass_g"] = sweep.rho_gcc * np.pi / 6 * (sweep.dp_um * 1e-4) ** 3
sweep.to_parquet(TABLES / "sweep.parquet")
figure, axes = plt.subplots(1, len(rel.eval_densities_gcc), figsize=(13, 4.5))
for axis, rho in zip(np.atleast_1d(axes), rel.eval_densities_gcc, strict=True):
    grid = sweep[sweep.rho_gcc == rho].perforated_layers.to_numpy().reshape(len(v_axis), len(dp_axis))
    image = axis.pcolormesh(dp_axis, v_axis, grid, cmap="magma", shading="auto", vmin=0, vmax=len(bay5.layers))
    axis.set_xscale("log")
    axis.set_xlabel("projectile diameter um")
    axis.set_ylabel("speed km/s (normal incidence)")
    axis.set_title(f"perforated layers, {rho} g/cm3", fontsize=10)
    figure.colorbar(image, ax=axis)
figure.tight_layout()
figure.savefig(FIGURES / "sweep.png", dpi=110)
(FIGURES / "sweep.sidecar.json").write_text(json.dumps({"dp_um": dp_axis.tolist(), "v_kms": v_axis.tolist(), "densities": rel.eval_densities_gcc, "speed_fact": SWEEP_SPEED, "params": best}, indent=2))
plt.show()

# %% [markdown]
# ### 8.3 Example Petaled Hole
# The petaled population impact with the median petal length among petaled impacts reaching at least the example depth (or the deepest petaled impact when none does): the outer-layer inner and outer through-holes with the petal zone between them, and the hole and footprint at every layer it reaches.

# %%
# Draw the example impact.
petaled = records[records.petaled]
if petaled.empty:
    raise SystemExit("no population impact is petaled")
deep = petaled[petaled.perforated_layers >= EXAMPLE_MIN_DEPTH]
example = deep.iloc[int(np.argmin(np.abs(deep.petal_length_um - deep.petal_length_um.median())))] if len(deep) else petaled.loc[petaled.perforated_layers.idxmax()]
print(f"[mli example] {len(petaled)} petaled impacts, {len(deep)} reach {EXAMPLE_MIN_DEPTH} layers", flush=True)
holes, feats = np.array(example.hole_um_by_layer), np.array(example.feature_um_by_layer)
print(f"[mli example] dp {example.dp_um:.1f} um, perforated {example.perforated_layers} layers, deepest feature {example.deepest_feature_layer}; ITH {example.ith_um:.1f} um, OTH {example.oth_um:.1f} um, petal length {example.petal_length_um:.1f} um, petal count unpublished", flush=True)
figure = plt.figure(figsize=(14, 5.5))
top = figure.add_subplot(1, 2, 1)
top.add_patch(Circle((0, 0), example.oth_um / 2, color="#76b900", alpha=0.35, label="petal zone between ITH and OTH"))
top.add_patch(Circle((0, 0), example.ith_um / 2, color="#121212", label="inner through-hole"))
lim = example.oth_um * 0.7
top.set_xlim(-lim, lim)
top.set_ylim(-lim, lim)
top.set_aspect("equal")
top.set_title(f"layer 1 ({bay5.layers[0].material}, {bay5.layers[0].thickness_um:g} um): petal length {example.petal_length_um:.1f} um", fontsize=9)
top.set_xlabel("um")
top.legend(fontsize=7, loc="upper right")
ax3 = figure.add_subplot(1, 2, 2, projection="3d")
theta = np.linspace(0, 2 * np.pi, 120)
reach = int(example.deepest_feature_layer)
for i in range(reach):
    z = -(i + 1)
    if holes[i] > 0:
        ax3.plot(holes[i] / 2 * np.cos(theta), holes[i] / 2 * np.sin(theta), z, color="#76b900")
    ax3.plot(feats[i] / 2 * np.cos(theta), feats[i] / 2 * np.sin(theta), z, color="#d62728", ls="--", lw=0.8)
ax3.set_zlabel("layer (down)")
ax3.set_xlabel("um")
ax3.set_title("holes (green) and feature footprints (red) by layer", fontsize=9)
figure.tight_layout()
figure.savefig(FIGURES / "example_hole.png", dpi=110)
(FIGURES / "example_hole.sidecar.json").write_text(json.dumps({k: (v.tolist() if isinstance(v, np.ndarray) else v) for k, v in example.to_dict().items()}, indent=2, default=float))
plt.show()

# %% [markdown]
# ### 8.4 Lane L2 Impactor Slot
# When the environment lane's sampler output is supplied, every sampled impactor is run through the validation stack; JWST and Roman stacks have no sourced construction yet, so their damage is not simulated.

# %%
# Run the supplied impactor samples, if any.
if IMPACTORS:
    samples = pd.read_parquet(IMPACTORS)
    dp_s = samples.dp_um.to_numpy() if "dp_um" in samples else (6 * samples.mass_g.to_numpy() / (np.pi * samples.density_gcc.to_numpy())) ** (1 / 3) * 1e4
    l2 = md.impact_records(cp, bay5, rel, best, dp_s, samples.density_gcc.to_numpy(), samples.speed_kms.to_numpy(), np.radians(samples.angle_deg.to_numpy()), SEED + 5, KNOBS["nk_iters"])
    l2.to_parquet(TABLES / "l2_records.parquet")
    print(f"[mli l2] {len(l2)} sampled impactors from {IMPACTORS}: perforating {int((l2.perforated_layers > 0).sum())}, mean depth {l2.perforated_layers.mean():.2f}", flush=True)
else:
    print("[mli l2] no DT_MLI_IMPACTOR_SAMPLES given; the sweep stands in until the lane L2 sampler output exists", flush=True)

# %% [markdown]
# ## 9. Target Swap
# Every target host is resolved from configuration alone; a host whose blanket construction is not sourced gets a not-applicable record with its reason.

# %%
# Write the target records.
target_rows = [{"stack": s.stack_id, "target": s.target, "hosts": ",".join(s.hosts), "status": s.status, "simulated": bool(s.layers), "known": json.dumps(s.known), "reason": s.gap or "sourced construction"} for s in stacks.values()]
targets = pd.DataFrame(target_rows)
targets.to_csv(TABLES / "target_records.csv", index=False)
for row in target_rows:
    print(f"[mli target] {row['stack']} ({row['target']}, hosts {row['hosts'] or 'validation only'}): {row['status']}; {row['reason']}", flush=True)
display(targets)

# %% [markdown]
# ## 10. Gaps, Gates & Summary
# Record what the inputs do not settle, evaluate the gates, plot the compute use and write the summary.

# %% [markdown]
# ### 10.1 Gaps & Gates
# Gates on the selected law: the three posterior-predictive tests on the held-out layers, the deepest observed feature against the model, and no full-stack perforation.

# %%
# Record the gaps and evaluate the gates.
gaps = pd.DataFrame([
    {"item": "JWST blanket construction", "finding": f"the catalog gives only the OTE outer layer ({stacks['jwst_thermal_blanket'].known.get('outer_material', '')}) and that cryogenic MLI and SLI are used", "consequence": "no JWST MLI damage is simulated; the thermal_blanket host carries a not-applicable record"},
    {"item": "Roman blanket construction", "finding": "no Roman silver MLI construction is in the catalog", "consequence": "lane L1 sources it; until then the spacecraft_bus and optical_barrel hosts carry not-applicable records"},
    {"item": "layer spacing", "finding": "the Bay 5 paper gives no layer spacing", "consequence": "debris spreading is a per-gap factor fitted on Bay 5 and is not transferable to another blanket without its spacing"},
    {"item": "impactor speed and density for Bay 5", "finding": "the paper interprets sizes with HST attitude histories but does not tabulate the speeds", "consequence": "the population is fitted in Neish-Kibe reference-equivalent diameter; speed and density enter only through the Table 2 exponents"},
    {"item": "petal count", "finding": "petaling is shown and confirmed by FIB but no petal count or length is tabulated", "consequence": "petal length comes from the Table 2 OTH over ITH ratio; petal count is left empty"},
    {"item": "crack geometry", "finding": "fine cracking near impact sites in the embrittled Al-FEP is described, without lengths or counts", "consequence": "cracking is a per-impact eligibility flag, not a geometry"},
    {"item": "Table 1 diameter definition", "finding": "Table 1 does not say whether its diameters are ITH, OTH or largest", "consequence": "the model compares its Neish-Kibe hole and footprint with the tabulated diameter"},
    {"item": "Neish-Kibe range", "finding": f"equation 3 is fitted on Kapton of {facts.num(['burchell_2026', 'neish_kibe_range_um', 0]):g} to {facts.num(['burchell_2026', 'neish_kibe_range_um', 1]):g} um; the Bay 5 inner layers are {bay5.layers[1].thickness_um:g} um and the outer layer is Teflon", "consequence": "the relation is extrapolated in thickness and material and the gates judge the result"},
    {"item": "layer 1 craters", "finding": "the paper states no crater damage equation", "consequence": "layer 1 craters are not modelled; layer 1 enters through its through-hole tail above the largest crater and the through-hole total"}])
gaps.to_csv(TABLES / "gaps.csv", index=False)
all_rows = []
for law in tqdm(ensembles, desc='mli_damage_v1: Record the gaps and evaluate the gates', leave=False):
    ag = agreement[agreement.law == law].set_index("statistic")
    dl = depth[depth.law == law].iloc[0]
    rows_l = [{"gate": f"{name} (posterior-predictive p)", "value": float(ag.loc[name, "p_value"])} for name in ag.index]
    rows_l.append({"gate": f"deepest detected feature at layer {deepest_obs} not extreme (two-sided p)", "value": float(dl.two_sided_p)})
    rows_l.append({"gate": f"no perforation of all {no_full} layers (P of none in a Bay 5 record)", "value": float(dl.p_zero_full)})
    for row in rows_l:
        row.update({"law": law, "selected": law == selected, "threshold": KNOBS["gate_p_min"], "pass": row["value"] >= KNOBS["gate_p_min"]})
    all_rows += rows_l
gates = pd.DataFrame(all_rows)
gates.to_csv(TABLES / "gates.csv", index=False)
gate_rows = gates[gates.selected].drop(columns=["selected"]).to_dict(orient="records")
for g in all_rows:
    print(f"[mli gates] law {g['law']}{' (selected)' if g['selected'] else ''} {g['gate']}: {g['value']:.4f} against {g['threshold']} -> {'pass' if g['pass'] else 'fail'}", flush=True)
gates_sel = gates[gates.selected]
print(f"[mli gates] selected law {selected}: passed {int(gates_sel['pass'].sum())} of {len(gates_sel)}", flush=True)
display(gaps)
display(gates.round(5))

# %% [markdown]
# ### 10.2 Compute Usage & Summary
# Plot CPU, memory, device utilization, device memory, disk and network over the run, shaded by phase, and print the summary with the checkpoint and artifact paths.

# %%
# Stop the sampler, draw the compute figure and write the run summary.
print("[mli compute] stopping the sampler and drawing the compute figure", flush=True)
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
summary = {"selected_law": selected, "gates_passed": int(gates_sel["pass"].sum()), "gates": len(gates_sel), "gate_rows": gate_rows, "gate_rows_all_laws": all_rows, "laws": laws.to_dict(orient="records"), "agreement": agreement.to_dict(orient="records"),
           "depth": depth.to_dict(orient="records"), "targets": target_rows, "calibration_cache": str(cache_path), "cache_key": key, "sources_attempt": str(SOURCES_ATTEMPT),
           "elapsed_s": round(time.perf_counter() - started, 1), "attempt": str(ATTEMPT_ROOT), "run_mode": RUN_MODE}
(OUTPUT_ROOT / "run_summary.json").write_text(json.dumps(summary, indent=2, default=float))
print(f"[mli_damage_v1 done] law={selected} gates={summary['gates_passed']}/{summary['gates']} elapsed={summary['elapsed_s']}s checkpoint={cache_path} summary={OUTPUT_ROOT / 'run_summary.json'}", flush=True)
plt.show()
