# %% [markdown]
# # 1. SPH Crater Ladder
# Calibrate coating loss on the Heaney latex condition with the gold and oxide layers cut at measured spall strengths, check that coating loss then converges with spacing, and fix the oxide value before any held-out comparison.
#
# ## Contents
# - [1. SPH Crater Ladder](#1-sph-crater-ladder)
# - [2. Setup & Parameters](#2-setup--parameters)
# - [3. Inputs & Cases](#3-inputs--cases)
# - [4. Calibration Runs](#4-calibration-runs)
# - [5. Crater & Coating Measurement](#5-crater--coating-measurement)
# - [6. Coating Calibration](#6-coating-calibration)
# - [7. Cost, Gates & Summary](#7-cost-gates--summary)
#
# **Goal:** replace the unbounded coating tension that made the CP1b coating-loss diameter move with resolution by sourced spall cutoffs, and select the oxide cutoff inside its measured bracket that reproduces the Heaney latex damage diameter.
# **Deliverables:** coating-loss diameter against oxide cutoff at each spacing beside the Heaney band, coating displacement maps, crater profiles, the substrate comparison with CP1b, the calibrated oxide value, convergence, GPU cost and a compute plot.
# **Acceptance:** coating loss converges between the two spacings at the selected cutoff, the Heaney mean is reached inside the sourced bracket, and the substrate crater matches CP1b; every result is stated with its numbers whether or not it agrees.

# %% [markdown]
# ## 2. Setup & Parameters
# Load the libraries, read the knobs, assert the scheduled GPU and start the compute sampler.

# %% [markdown]
# ### 2.1 Imports
# Load the file, table, plotting and GPU APIs this notebook uses.

# %%
# Load the libraries this experiment uses, each with its role.
import json  # run records and sidecars
import os  # documented knobs
import subprocess  # device query
import sys  # interpreter version
import time  # elapsed time
from pathlib import Path  # artifact paths

import cupy as cp  # surface maps, profiles and edge rays on the allocated GPU
import matplotlib.pyplot as plt  # maps and comparisons
import numpy as np  # host arrays
import pandas as pd  # run tables
import psutil  # host resources
from IPython.display import display  # tables in the executed notebook
from tqdm.auto import tqdm  # loop progress

import dtlib  # locate the package
from dtlib import damage_sources as ds  # digests
from dtlib import sph_crater as sc  # particle setup, runs and crater measurement
from dtlib import telemetry  # background compute sampler

print(f"[ladder imports] python={sys.version.split()[0]} numpy={np.__version__} pandas={pd.__version__} cupy={cp.__version__}", flush=True)
print(f"[ladder imports] sph_crater={sc.__file__} h5_python={sc.H5_PYTHON} stall_s={sc.STALL_S} poll_s={sc.POLL_S}", flush=True)

# %% [markdown]
# ### 2.2 Parameters
# The case knobs come from the shared reader in `sph_crater`, so the notebook and the parallel case driver build identical cases; the measurement and gate knobs follow, with the CP1b values as defaults.

# %%
# Resolve the parameters and the output tree.
PACKAGE_ROOT = Path(dtlib.__file__).resolve().parents[2]
RUN_MODE = os.environ.get("DT_RUN_MODE", "full")
SEED = int(os.environ.get("DT_SEED", "50"))
ATTEMPT_ROOT = Path(os.environ["DT_ATTEMPT_ROOT"])
MATERIALS_ATTEMPT = Path(os.environ["DT_SPH_MATERIALS_ATTEMPT"])
SOURCES_ATTEMPT = Path(os.environ["DT_DAMAGE_SOURCES_ATTEMPT"])
SPALL_ATTEMPT = Path(os.environ["DT_SPH_SPALL_ATTEMPT"])
CP1B_ATTEMPT = Path(os.environ["DT_SPH_CP1B_ATTEMPT"])  # the approved CP1b attempt whose crater metrics the substrate is compared with
KNOBS = sc.ladder_knobs(RUN_MODE)
BINARY = KNOBS["binary"]
SML_FACTOR, RK_PRECISION, DUMPS = KNOBS["sml_factor"], KNOBS["rk_precision"], KNOBS["dumps"]
CONVERTER = PACKAGE_ROOT / "tools/miluph_h5_to_npz.py"
POLL_S = float(os.environ.get("DT_SOURCES_POLL_S", "5"))
EXPECTED_GPUS = int(os.environ.get("DT_EXPECTED_GPUS", "1"))
EJECTA_FRAC = float(os.environ.get("DT_SPH_EJECTA_SPEED_FRAC", "0.02"))
MAP_EXTENT_D = float(os.environ.get("DT_SPH_MAP_EXTENT_D", "3.0"))  # surface map half-width in projectile diameters, capped at the uniform-spacing radius
EDGE_RAYS = int(os.environ.get("DT_CRATER_EDGE_RAYS", "72"))
EDGE_FRAC = float(os.environ.get("DT_CRATER_EDGE_DEPTH_FRAC", "0.1"))
EDGE_STEP_FRAC = float(os.environ.get("DT_CRATER_EDGE_STEP_FRAC", "0.25"))
EDGE_MEASURE = {"smooth_cells": float(os.environ.get("DT_CRATER_EDGE_SMOOTH_CELLS", "1.0")), "crest_window": float(os.environ.get("DT_CRATER_CREST_WINDOW", "2.0")), "from_deepest": True}
GROWTH_DUMPS = int(os.environ.get("DT_SPH_GROWTH_DUMPS", "3"))  # last dumps measured for the late-growth check
ENERGY_TOL = float(os.environ.get("DT_GATE_ENERGY_TOL", "0.01"))
LATE_GROWTH = float(os.environ.get("DT_GATE_LATE_GROWTH", "0.01"))
OUTPUT_ROOT = ATTEMPT_ROOT / "outputs"
RUNS, TABLES, FIGURES = (OUTPUT_ROOT / name for name in ("runs", "tables", "figures"))
for folder in tqdm((RUNS, TABLES, FIGURES), desc="folders"):
    folder.mkdir(parents=True, exist_ok=True)
started = time.perf_counter()
np.random.seed(SEED)
print(f"[ladder params] run_mode={RUN_MODE} attempt={ATTEMPT_ROOT} materials={MATERIALS_ATTEMPT.name} sources={SOURCES_ATTEMPT.name} spall={SPALL_ATTEMPT.name} cp1b={CP1B_ATTEMPT.name}", flush=True)
print(f"[ladder params] binary={BINARY} knobs={ {k: v for k, v in KNOBS.items() if k not in ('binary', 'resume_binary')} }", flush=True)

# %% [markdown]
# ### 2.3 Device & Compute Sampler
# Assert the scheduled GPU the measurement runs on and start sampling CPU, memory, device, disk and network.

# %%
# Check the allocation and start the sampler.
devices = cp.cuda.runtime.getDeviceCount()
if devices != EXPECTED_GPUS:
    raise RuntimeError(f"expected {EXPECTED_GPUS} CUDA device(s) in the allocation, detected {devices}")
props = cp.cuda.runtime.getDeviceProperties(0)
smi = subprocess.run(["nvidia-smi", "--query-gpu=uuid,name,memory.total", "--format=csv,noheader"], capture_output=True, text=True, check=True).stdout.strip()
print(f"[ladder device] job={os.environ.get('SLURM_JOB_ID', 'absent')} device={props['name'].decode()} vram_gib={props['totalGlobalMem'] / 2**30:.1f} cuda_runtime={cp.cuda.runtime.runtimeGetVersion()} smi='{smi}'", flush=True)
sampler = telemetry.Sampler(interval_s=POLL_S).start()
sampler.set_phase("inputs")
print(f"[ladder compute] sampling every {POLL_S} s cpus={psutil.cpu_count()} ram_gib={psutil.virtual_memory().total / 2**30:.0f}", flush=True)

# %% [markdown]
# ## 3. Inputs & Cases
# Load the gated materials, read the laboratory values and the coating spall strengths from their documents, and derive the calibration cases.

# %% [markdown]
# ### 3.1 Materials & Solver Build
# Load the materials record, verify every table against its recorded digest, and record the solver build and its patches.

# %%
# Load the materials and verify the tables.
materials = json.loads((MATERIALS_ATTEMPT / "outputs/materials.json").read_text())
for mid, m in tqdm(materials.items(), desc="tables"):
    digest = ds.sha256_file(m["eos_table"])
    if digest != m["eos_sha256"]:
        raise RuntimeError(f"{mid} table digest {digest[:12]} differs from the record {m['eos_sha256'][:12]}")
variant = (BINARY.parent.parent / "variant.defines").read_text()
patches = [line.split()[1] for line in variant.splitlines() if line.startswith("patch ")]
print(f"[ladder materials] {list(materials)} tables verified", flush=True)
print(f"[ladder build] binary sha256={ds.sha256_file(BINARY)[:16]} patches={patches} " + " ".join(f"{p}={ds.sha256_file(PACKAGE_ROOT / 'config/damage/miluphcuda' / p)[:12]}" for p in patches), flush=True)

# %% [markdown]
# ### 3.2 Laboratory Values & Coating Strengths
# Read the Heaney latex condition and result, the beryllium constants, and the gold and glass spall strengths from the catalog v3 attempt; every value prints with its source.

# %%
# Read the comparison values and the spall strengths.
PROFILE = sc.crater_profile(SOURCES_ATTEMPT, MATERIALS_ATTEMPT)
lab, flight, steinberg = sc.read_crater_inputs(SOURCES_ATTEMPT, MATERIALS_ATTEMPT, PROFILE)
spall = sc.coating_spall(SPALL_ATTEMPT, PROFILE)
spall_facts = pd.read_csv(SPALL_ATTEMPT / "outputs/tables/facts.csv")
spall_facts = spall_facts[spall_facts.source_id.isin(["osti_gold_spall_2013", "davis_2016", "rosenberg_1985"])][["source_id", "fact", "values", "unit", "page", "meaning"]]
mean_um, sd_um = lab["damage_um"]
print(f"[ladder facts] Heaney latex {lab['latex_diameter_um']} um at {lab['latex_speed_kms']} km/s, damage {mean_um} +- {sd_um} um over {lab['craters']:.0f} craters; oxide {lab['oxide_nm']} nm over gold {lab['gold_nm']} nm", flush=True)
print(f"[ladder facts] gold spall {spall['gold_gpa']} +- {spall['gold_sd_gpa']} GPa (range {spall['gold_range_gpa']}, OSTI 1171643); glass spall bracket {spall['glass_range_gpa']} GPa (doi:10.1111/ijag.12200); Be cut {steinberg['spall_rs_gpa']:.3f} GPa", flush=True)
display(spall_facts)

# %% [markdown]
# ### 3.3 Calibration Cases
# Each case is the CP1b latex geometry at one spacing, with gold cut at its mean spall strength and the oxide at one point of the glass bracket.

# %%
# Build the case table.
scenarios = sc.ladder_calibration_scenarios(lab, flight, materials, KNOBS, spall, PROFILE)
scen = pd.DataFrame(scenarios)
scen["energy_nj"] = 0.5 * scen.mass * scen.speed**2 * 1e9
scen.to_csv(TABLES / "scenarios.csv", index=False)
print(f"[ladder cases] {len(scen)} cases at spacings {KNOBS['cal_dx_nm']} nm and oxide cutoffs {sorted(set(np.round(scen.oxide_cutoff_pa / 1e9, 3)))} GPa; latex energy {scen.energy_nj.iloc[0]:.3f} nJ", flush=True)
display(scen[["name", "dx", "r_fine", "radius", "speed", "energy_nj", "oxide_cutoff_pa", "gold_cutoff_pa", "t_end"]])

# %% [markdown]
# ## 4. Calibration Runs
# Run each case through the module supervisor; a case the parallel driver finished with identical inputs is a cache hit, and an unfinished one resumes from its last complete dump.

# %% [markdown]
# ### 4.1 Run Supervisor
# One function writes the particles and the material file with the coating cutoffs, runs or reuses the solver, and keeps every heartbeat.

# %%
# Define the run supervisor and the heartbeat log.
heartbeat_rows = []


def heartbeat(name):
    """Return a heartbeat callback that prints and stores one row per poll."""
    def log(row):
        if "resume" in row:
            print(f"[ladder resume] {name} {row}", flush=True)
            return
        heartbeat_rows.append({"run": name, **row})
        if row.get("stall") or len(heartbeat_rows) % 8 == 1:
            print(f"[ladder heartbeat] {name} t={row['t']:.3e} dt={row['dt']:.2e} progress={row['progress']:.1%} dumps={row['dumps']} elapsed={row['elapsed_s']:.0f}s", flush=True)
    return log


def run(s):
    """Build and run one calibration case with its coating cutoffs."""
    sampler.set_phase(s["name"])
    particles, sml, names, nproj = sc.crater_v2_case(s, PROFILE, materials, KNOBS["seed"])
    dicts = sc.crater_v2_dicts(names, materials, steinberg, 0.0, tension_cutoffs_pa=sc.layer_tension_cutoffs(s, PROFILE), profile=PROFILE)
    rec = sc.run_case(RUNS / s["name"], particles, names, materials, s["dx"], s["t_end"], SML_FACTOR, DUMPS, RK_PRECISION, BINARY, heartbeat(s["name"]), sml=sml, material_dicts=dicts,
                      resume_binary=KNOBS["resume_binary"] if KNOBS["resume"] else None)
    print(f"[ladder run] {s['name']} cache={rec['cache']} job={rec.get('job')} particles={rec['particles']} projectile={nproj} elapsed={rec['elapsed_s']:.0f}s energy drift={rec['energy_drift']:.2e} input={rec['input_sha256'][:12]}", flush=True)
    return rec


print(f"[ladder supervisor] runs under {RUNS}; solver {BINARY.name}; integrator rk2_adaptive Q={RK_PRECISION}; stall window {sc.STALL_S}s", flush=True)

# %% [markdown]
# ### 4.2 Run The Cases
# The coarsest spacing runs first so the curve shape is visible early.

# %%
# Run or reuse every calibration case.
records = {}
for s in tqdm(sorted(scenarios, key=lambda s: (-s["dx"], s["oxide_cutoff_pa"])), desc="calibration cases"):
    records[s["name"]] = run(s)
print(f"[ladder runs] finished {list(records)}", flush=True)

# %% [markdown]
# ## 5. Crater & Coating Measurement
# Measure the substrate crater and the coating loss of every run with the CP1b method: displacement of the target surface from its first-dump map on the GPU, the ray-measured edge, and the coating particles displaced by more than the coating thickness.

# %% [markdown]
# ### 5.1 Measurement
# The surface map stays inside the uniform-spacing region; the late-growth check uses the last dumps only.

# %%
# Measure every run.
def measure(s):
    """Crater and coating metrics of the last dump of one run, with the depth change over its last dumps."""
    rdir = RUNS / s["name"]
    dumps = sorted(rdir.glob("impact.0*.h5"))
    d0 = sc.read_h5(dumps[0], CONVERTER, fields=("x", "material_type", "sml"))
    extent, cell, growth = min(MAP_EXTENT_D * s["diameter"], s["r_fine"]), s["dx"], []
    mask0 = np.isin(d0["material_type"], [0, 1, 2])
    hmap0 = sc.surface_map(cp.asarray(d0["x"][:, 0]), cp.asarray(d0["x"][:, 1]), cp.asarray(d0["x"][:, 2]), cp.asarray(mask0), extent, cell, xp=cp)
    for dump in tqdm(dumps[-GROWTH_DUMPS:], desc=f"{s['name']} dumps"):
        d = sc.read_h5(dump, CONVERTER, fields=("x", "v", "p_min", "material_type", "time", "sml"))
        mask = sc.surface_mask(d["x"], d["v"], d["material_type"], [0, 1, 2], 0.0, EJECTA_FRAC * s["speed"])
        hmap = sc.surface_map(cp.asarray(d["x"][:, 0]), cp.asarray(d["x"][:, 1]), cp.asarray(d["x"][:, 2]), cp.asarray(mask), extent, cell, xp=cp) - hmap0
        r, prof = sc.radial_profile(hmap, extent, cell, int(extent / cell), xp=cp)
        growth.append({"time_s": float(np.ravel(d["time"])[0]), **sc.crater_metrics(cp.asnumpy(r), cp.asnumpy(prof), ref=0.0, interpolate=True)})
    x0, x1, mat = d0["x"], d["x"], d["material_type"]
    out = {"name": s["name"], "dx_nm": s["dx"] * 1e9, "oxide_cutoff_gpa": s["oxide_cutoff_pa"] / 1e9, **growth[-1], "hmap": cp.asnumpy(hmap), "r": cp.asnumpy(r), "profile": cp.asnumpy(prof), "extent": extent}
    out["depth_growth_last_frac"] = float((growth[-1]["depth"] - growth[0]["depth"]) / growth[-1]["depth"])
    theta, edge_r, crest_r = sc.azimuthal_radii(cp.asarray(out["hmap"]), cell, out["far_field_level"], out["depth"], EDGE_RAYS, EDGE_FRAC, EDGE_STEP_FRAC, **EDGE_MEASURE, xp=cp)
    out["edge_mean"], out["crest_mean"] = float(np.nanmean(edge_r)), float(np.nanmean(crest_r))
    coat = np.isin(mat, [1, 2])
    disp = np.linalg.norm(x1 - x0, axis=1)
    out["coating_d"], out["coating_moved"] = sc.coating_damage(x0[:, 0], x0[:, 1], x0[:, 2], x1[:, 0], x1[:, 1], x1[:, 2], coat, (lab["oxide_nm"] + lab["gold_nm"]) * 1e-9)
    out["oxide_tension_peak_gpa"] = float(-d["p_min"][mat == 2].min() / 1e9)
    out["gold_tension_peak_gpa"] = float(-d["p_min"][mat == 1].min() / 1e9)
    out["coat_xy"], out["coat_disp"] = x0[coat][:, :2], disp[coat]
    print(f"[ladder measure] {s['name']} depth={out['depth'] * 1e9:.0f} nm edge={out['edge_mean'] * 1e9:.0f} nm coating moved diameter={out['coating_d'] * 1e9:.0f} nm ({out['coating_moved']} particles) "
          f"peak tension oxide {out['oxide_tension_peak_gpa']:.2f} GPa gold {out['gold_tension_peak_gpa']:.2f} GPa; depth change over the last {GROWTH_DUMPS} dumps {out['depth_growth_last_frac']:.2%}", flush=True)
    return out


sampler.set_phase("measure")
meas = {s["name"]: measure(s) for s in tqdm(scenarios, desc="measure")}
cal = pd.DataFrame([{k: v for k, v in m.items() if np.isscalar(v)} for m in meas.values()]).sort_values(["dx_nm", "oxide_cutoff_gpa"], ascending=[False, True])
cal.to_csv(TABLES / "calibration_metrics.csv", index=False)
display(cal[["name", "dx_nm", "oxide_cutoff_gpa", "depth", "edge_mean", "diameter_at_level", "coating_d", "coating_moved", "oxide_tension_peak_gpa", "gold_tension_peak_gpa", "depth_growth_last_frac"]].round(9))

# %% [markdown]
# ### 5.2 Coating Displacement Maps
# Plot each coating particle at its original position, coloured by how far it moved, with the Heaney mean damage circle and the measured coating-loss circle.

# %%
# Draw the coating displacement maps.
print(f"[ladder figure] coating displacement maps for {len(meas)} runs", flush=True)
cols = int(KNOBS["oxide_points"])
rows = len(KNOBS["cal_dx_nm"])
figure, axes = plt.subplots(rows, cols, figsize=(4.2 * cols, 4.0 * rows), squeeze=False)
thick = (lab["oxide_nm"] + lab["gold_nm"]) * 1e-9
for axis, m in zip(axes.ravel(), [meas[n] for n in cal.name], strict=True):
    lim = 1.5 * max(mean_um / 2, m["coating_d"] * 1e6 / 2)
    sel = (np.abs(m["coat_xy"]) < lim * 1e-6).all(axis=1)
    im = axis.scatter(m["coat_xy"][sel, 0] * 1e6, m["coat_xy"][sel, 1] * 1e6, c=np.clip(m["coat_disp"][sel] / thick, 0, 3), s=0.5, cmap="viridis", vmin=0, vmax=3)
    for radius, style, label in ((mean_um / 2, "-", "Heaney mean"), (m["coating_d"] * 1e6 / 2, "--", "coating moved")):
        axis.add_patch(plt.Circle((0, 0), radius, fill=False, ls=style, color="#76b900" if style == "-" else "white", lw=1.2, label=label))
    axis.set_title(f"{m['dx_nm']:.0f} nm, oxide cut {m['oxide_cutoff_gpa']:.2f} GPa", fontsize=9)
    axis.set_aspect("equal")
    axis.set_xlim(-lim, lim)
    axis.set_ylim(-lim, lim)
    axis.set_xlabel("x um")
    print(f"[ladder figure] {m['name']}: {int(sel.sum())} coating particles drawn within {lim:.2f} um, {int((m['coat_disp'][sel] > thick).sum())} moved more than the {thick * 1e9:.0f} nm coating", flush=True)
axes[0, 0].legend(fontsize=7, loc="upper right")
figure.colorbar(im, ax=axes, shrink=0.6, label="displacement over coating thickness")
figure.savefig(FIGURES / "calibration_views.png", dpi=110)
(FIGURES / "calibration_views.sidecar.json").write_text(json.dumps({"heaney_um": [mean_um, sd_um], "coating_thickness_nm": thick * 1e9, **{n: {"coating_d_um": m["coating_d"] * 1e6, "moved": int(m["coating_moved"])} for n, m in meas.items()}}, indent=2))
print(f"[ladder figure] wrote {FIGURES / 'calibration_views.png'} and its sidecar", flush=True)
plt.show()

# %% [markdown]
# ### 5.3 Substrate Against CP1b
# The cutoffs act on the coating only, so the substrate crater at each spacing should match the approved CP1b run of the same spacing; compare depth and edge radius.

# %%
# Compare the substrate crater with CP1b.
cp1b = pd.read_csv(CP1B_ATTEMPT / "outputs/tables/test_crater_metrics.csv")
sub_rows = []
for m in tqdm(meas.values(), desc="substrate against CP1b"):
    ref = cp1b[cp1b.name == f"test_dx{m['dx_nm']:g}nm"].iloc[0]
    print(f"[ladder substrate] {m['name']} against {ref['name']}: depth {m['depth'] * 1e9:.0f} vs {ref.depth * 1e9:.0f} nm, edge {m['edge_mean'] * 1e9:.0f} vs {ref.edge_mean * 1e9:.0f} nm", flush=True)
    sub_rows.append({"run": m["name"], "cp1b_run": ref["name"], "depth_nm": m["depth"] * 1e9, "cp1b_depth_nm": ref.depth * 1e9, "depth_change": m["depth"] / ref.depth - 1,
                     "edge_nm": m["edge_mean"] * 1e9, "cp1b_edge_nm": ref.edge_mean * 1e9, "edge_change": m["edge_mean"] / ref.edge_mean - 1,
                     "coating_d_nm": m["coating_d"] * 1e9, "cp1b_coating_d_nm": ref.coating_d * 1e9})
substrate = pd.DataFrame(sub_rows)
substrate.to_csv(TABLES / "substrate_vs_cp1b.csv", index=False)
print(f"[ladder substrate] largest depth change {substrate.depth_change.abs().max():.2%}, largest edge change {substrate.edge_change.abs().max():.2%} against {CP1B_ATTEMPT.name}", flush=True)
display(substrate.round(4))

# %% [markdown]
# ## 6. Coating Calibration
# Plot coating loss against the oxide cutoff at each spacing beside the Heaney band, interpolate the cutoff that reproduces the Heaney mean, and check convergence there.

# %% [markdown]
# ### 6.1 Coating Loss Against Oxide Cutoff
# The band is the Heaney latex mean and spread; the shaded span is the sourced glass bracket.

# %%
# Draw coating loss against the oxide cutoff.
print(f"[ladder figure] coating loss against oxide cutoff at {KNOBS['cal_dx_nm']} nm", flush=True)
figure, axis = plt.subplots(figsize=(8, 5))
axis.axhspan(mean_um - sd_um, mean_um + sd_um, color="#76b900", alpha=0.25, label=f"Heaney latex {mean_um} +- {sd_um} um")
axis.axvspan(*spall["glass_range_gpa"], color="#3a3a3a", alpha=0.12, label="glass spall bracket, doi:10.1111/ijag.12200")
for dx_nm, group in cal.groupby("dx_nm", sort=False):
    axis.plot(group.oxide_cutoff_gpa, group.coating_d * 1e6, marker="o", label=f"{dx_nm:.0f} nm spacing")
    print(f"[ladder figure] {dx_nm:.0f} nm: coating loss " + ", ".join(f"{r.coating_d * 1e6:.3f} um at {r.oxide_cutoff_gpa:.2f} GPa" for r in group.itertuples()), flush=True)
axis.set_xlabel("oxide tension cutoff GPa")
axis.set_ylabel("coating-loss diameter um")
axis.legend(fontsize=8)
figure.tight_layout()
figure.savefig(FIGURES / "coating_calibration.png", dpi=110)
(FIGURES / "coating_calibration.sidecar.json").write_text(json.dumps({"heaney_um": [mean_um, sd_um], "glass_bracket_gpa": spall["glass_range_gpa"], "gold_cut_gpa": spall["gold_gpa"],
                                                                     "points": cal[["name", "dx_nm", "oxide_cutoff_gpa", "coating_d"]].to_dict(orient="records")}, indent=2))
print(f"[ladder figure] wrote {FIGURES / 'coating_calibration.png'} and its sidecar", flush=True)
plt.show()

# %% [markdown]
# ### 6.2 Calibrated Oxide Cutoff & Convergence
# At each spacing, interpolate the oxide cutoff at which the coating-loss diameter equals the Heaney mean; a spacing whose curve never reaches the mean inside the bracket reports no value. Convergence compares the finest spacing with the next spacing up at the finest spacing's calibrated cutoff, the CP1b resolution rule; the change between every pair of neighbouring spacings is tabulated beside it.

# %%
# Interpolate the calibrated cutoff and check convergence.
def crossing(group, target):
    """Oxide cutoff at which a monotone coating-loss curve meets the target diameter, or NaN when the bracket does not reach it."""
    g = group.sort_values("oxide_cutoff_gpa")
    x, y = g.oxide_cutoff_gpa.to_numpy(), g.coating_d.to_numpy() * 1e6
    steps = np.diff(y)
    if not y.min() <= target <= y.max() or not (np.all(steps <= 0) or np.all(steps >= 0)):
        return float("nan")
    order = np.argsort(y)
    return float(np.interp(target, y[order], x[order]))


calib = pd.DataFrame([{"dx_nm": dx, "oxide_cutoff_gpa": crossing(g, mean_um), "coating_d_min_um": g.coating_d.min() * 1e6, "coating_d_max_um": g.coating_d.max() * 1e6} for dx, g in cal.groupby("dx_nm")])
spacings = sorted(cal.dx_nm.unique())
finest = spacings[0]
neighbour = spacings[1] if len(spacings) > 1 else float("nan")
selected = float(calib.set_index("dx_nm").oxide_cutoff_gpa.get(finest, np.nan))
at = {dx: float(np.interp(selected, g.oxide_cutoff_gpa, g.coating_d)) if np.isfinite(selected) else float("nan") for dx, g in cal.groupby("dx_nm")}
pairs = pd.DataFrame([{"fine_dx_nm": fine, "coarse_dx_nm": coarse, "fine_coating_d_um": at[fine] * 1e6, "coarse_coating_d_um": at[coarse] * 1e6, "change": abs(at[fine] / at[coarse] - 1)}
                      for fine, coarse in zip(spacings[:-1], spacings[1:], strict=True)], columns=["fine_dx_nm", "coarse_dx_nm", "fine_coating_d_um", "coarse_coating_d_um", "change"])
convergence = float(pairs.change.iloc[0]) if len(pairs) and np.isfinite(selected) else float("nan")
calib.to_csv(TABLES / "calibration_convergence.csv", index=False)
pairs.to_csv(TABLES / "convergence_pairs.csv", index=False)
print(f"[ladder calibration] cutoff reproducing the Heaney mean {mean_um} um: " + ", ".join(f"{r.dx_nm:.0f} nm {r.oxide_cutoff_gpa:.3f} GPa" for r in calib.itertuples()), flush=True)
print(f"[ladder calibration] selected oxide cutoff {selected:.3f} GPa from the {finest:.0f} nm spacing; coating loss there {at.get(finest, float('nan')) * 1e6:.3f} um at {finest:.0f} nm and {at.get(neighbour, float('nan')) * 1e6:.3f} um at {neighbour:.0f} nm, change {convergence:.2%}", flush=True)
print("[ladder calibration] neighbouring spacings at the selected cutoff: " + ", ".join(f"{r.fine_dx_nm:.0f} against {r.coarse_dx_nm:.0f} nm {r.change:.2%}" for r in pairs.itertuples()), flush=True)
display(calib.round(4))
display(pairs.round(4))

# %% [markdown]
# ## 7. Cost, Gates & Summary
# Tabulate the GPU cost, evaluate the acceptance gates, plot the compute use and write the summary.

# %% [markdown]
# ### 7.1 GPU Cost
# Particles, steps, wall time and particle-steps per second of every run, a resumed run summing its segments.

# %%
# Tabulate the GPU cost per run.
cost = pd.DataFrame(records.values())
cost["elapsed_s"] = [sc.case_wall_s(RUNS / r["name"], r) for r in records.values()]
cost["steps"] = cost.steps_accepted + cost.steps_rejected
cost["particle_steps_per_s"] = cost.particles * cost.steps / cost.elapsed_s
cost.to_csv(TABLES / "gpu_cost.csv", index=False)
pd.DataFrame(heartbeat_rows).to_csv(TABLES / "heartbeats.csv", index=False)
print(f"[ladder cost] runs={len(cost)} total GPU wall {cost.elapsed_s.sum() / 3600:.2f} h", flush=True)
display(cost[["name", "particles", "steps", "elapsed_s", "particle_steps_per_s", "energy_drift", "job"]].round(4))

# %% [markdown]
# ### 7.2 Gates
# Energy conservation and late growth for every run, the substrate match with CP1b, the calibrated cutoff inside the sourced bracket, and coating-loss convergence at that cutoff within the Heaney spread over its mean.

# %%
# Evaluate the gates.
resolution_tol = float(os.environ.get("DT_GATE_RESOLUTION_FRAC", str(sd_um / mean_um)))
gate_rows = [{"gate": f"{r['name']} energy drift", "value": abs(r["energy_drift"]), "tolerance": ENERGY_TOL} for r in records.values()]
gate_rows += [{"gate": f"{m['name']} depth change over the last {GROWTH_DUMPS} dumps", "value": abs(m["depth_growth_last_frac"]), "tolerance": LATE_GROWTH} for m in meas.values()]
gate_rows += [{"gate": f"{r.run} depth against {r.cp1b_run}", "value": abs(r.depth_change), "tolerance": resolution_tol} for r in substrate.itertuples()]
gate_rows += [{"gate": f"{r.run} edge against {r.cp1b_run}", "value": abs(r.edge_change), "tolerance": resolution_tol} for r in substrate.itertuples()]
lo, hi = spall["glass_range_gpa"]
gate_rows += [{"gate": "calibrated oxide cutoff inside the glass bracket (distance outside, GPa)", "value": max(lo - selected, selected - hi, 0.0) if np.isfinite(selected) else float("inf"), "tolerance": 0.0},
              {"gate": f"coating loss change between {finest:.0f} and {neighbour:.0f} nm at the calibrated cutoff", "value": convergence if np.isfinite(convergence) else float("inf"), "tolerance": resolution_tol}]
gates = pd.DataFrame(gate_rows)
gates["pass"] = gates.value <= gates.tolerance
gates.to_csv(TABLES / "gates.csv", index=False)
print(f"[ladder gates] passed {int(gates['pass'].sum())} of {len(gates)}; resolution tolerance {resolution_tol:.3f}", flush=True)
display(gates.round(5))

# %% [markdown]
# ### 7.3 Compute Usage & Summary
# Plot CPU, memory, device utilization, device memory, disk and network over the run, shaded by phase, and print the summary.

# %%
# Stop the sampler, draw the compute figure and write the run summary.
print("[ladder compute] stopping the sampler and drawing the compute figure", flush=True)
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
summary = {"runs": list(records), "gates_passed": int(gates["pass"].sum()), "gates": len(gates), "selected_oxide_cutoff_gpa": selected, "convergence": convergence, "convergence_pairs": pairs.to_dict(orient="records"), "spall": spall,
           "calibration": cal.to_dict(orient="records"), "substrate": substrate.to_dict(orient="records"), "elapsed_s": round(time.perf_counter() - started, 1), "attempt": str(ATTEMPT_ROOT)}
(OUTPUT_ROOT / "run_summary.json").write_text(json.dumps(summary, indent=2, default=float))
print(f"[sph_crater_ladder done] runs={len(records)} gates={summary['gates_passed']}/{summary['gates']} oxide cutoff={selected:.3f} GPa convergence={convergence:.2%} elapsed={summary['elapsed_s']}s", flush=True)
plt.show()
