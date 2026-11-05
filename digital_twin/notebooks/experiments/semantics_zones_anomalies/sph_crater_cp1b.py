# %% [markdown]
# # 1. SPH Crater Checkpoint Rerun
# Rerun the two CP1 hydrocode impacts with the method fixes the owner approved: targets on graded hemispherical shells about the impact point instead of a cubic lattice, a larger test domain, a 25 nm spacing step, a C3 impactor resolved by 20 particles across, Steinberg strain hardening of beryllium, and a beryllium tension cutoff at its measured spall strength.
#
# ## Contents
# - [1. SPH Crater Checkpoint Rerun](#1-sph-crater-checkpoint-rerun)
# - [2. Setup & Parameters](#2-setup--parameters)
# - [3. Inputs & Scenarios](#3-inputs--scenarios)
# - [4. Solver & Layout Verification](#4-solver--layout-verification)
# - [5. Test-Condition Impact](#5-test-condition-impact)
# - [6. C3-Energy Impact](#6-c3-energy-impact)
# - [7. Pressure-Term Bracket](#7-pressure-term-bracket)
# - [8. Cost, Gates & Summary](#8-cost-gates--summary)
#
# **Goal:** show the owner whether the method fixes remove the four CP1 defects (lattice-shaped rims, an unfinished test crater, no resolution convergence, an under-resolved C3 impactor) and what the craters then say against the laboratory and flight evidence.
# **Deliverables:** cross-section videos, final cross-sections, height maps, plastic-strain sections, an exposed-material top view beside the laboratory SEM image, crater and coating metrics against Heaney et al., the C3 wavefront error against Rigby et al., edge and rim harmonics, a pressure-term bracket, verification of the new build and layout, and GPU cost per run.
# **Acceptance:** the CP1 planar and energy tolerances hold on the new build, the settled target stays quiet, smoothing lengths stay at their file values, and the symmetry, time and resolution gates are evaluated; every comparison is stated with its own numbers whether or not it agrees.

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
import shutil  # truncated copy for the restart check
import subprocess  # ffmpeg and the solver
import sys  # interpreter version
import time  # elapsed time
from pathlib import Path  # artifact paths

import cupy as cp  # surface maps, profiles and edge rays on the allocated GPU
import matplotlib.pyplot as plt  # frames, maps and comparisons
import numpy as np  # host arrays
import pandas as pd  # run tables
import psutil  # host resources
from IPython.display import Image, Video, display  # tables, frames and videos in the executed notebook
from scipy.spatial import cKDTree  # closest projectile particle pairs
from tqdm.auto import tqdm  # loop progress

import dtlib  # locate the package
from dtlib import damage_sources as ds  # digests
from dtlib import sph_crater as sc  # particle setup, runs and crater measurement
from dtlib import telemetry  # background compute sampler

print(f"[crater imports] python={sys.version.split()[0]} numpy={np.__version__} pandas={pd.__version__} cupy={cp.__version__}", flush=True)
print(f"[crater imports] sph_crater={sc.__file__} h5_python={sc.H5_PYTHON} stall_s={sc.STALL_S} poll_s={sc.POLL_S}", flush=True)

# %% [markdown]
# ### 2.2 Parameters
# The case knobs come from the shared reader in `sph_crater`, so the notebook and the parallel case driver build identical cases; the analysis and gate knobs follow.

# %%
# Resolve the parameters and the output tree.
PACKAGE_ROOT = Path(dtlib.__file__).resolve().parents[2]
RUN_MODE = os.environ.get("DT_RUN_MODE", "full")
SEED = int(os.environ.get("DT_SEED", "50"))
ATTEMPT_ROOT = Path(os.environ["DT_ATTEMPT_ROOT"])
MATERIALS_ATTEMPT = Path(os.environ["DT_SPH_MATERIALS_ATTEMPT"])
SOURCES_ATTEMPT = Path(os.environ["DT_DAMAGE_SOURCES_ATTEMPT"])
KNOBS = sc.crater_v2_knobs(RUN_MODE)
BINARY = KNOBS["binary"]
SML_FACTOR, RK_PRECISION, DUMPS = KNOBS["sml_factor"], KNOBS["rk_precision"], KNOBS["dumps"]
CONVERTER = PACKAGE_ROOT / "tools/miluph_h5_to_npz.py"
POLL_S = float(os.environ.get("DT_SOURCES_POLL_S", "5"))
EXPECTED_GPUS = int(os.environ.get("DT_EXPECTED_GPUS", "1"))
EJECTA_FRAC = float(os.environ.get("DT_SPH_EJECTA_SPEED_FRAC", "0.02"))
SETTLE_CROSSINGS = float(os.environ.get("DT_SPH_SETTLE_CROSSINGS", "2"))
PLANAR_DX_NM = float(os.environ.get("DT_SPH_PLANAR_DX_NM", "50"))
PLANAR_SPEED_KMS = float(os.environ.get("DT_SPH_PLANAR_SPEED_KMS", "2"))
THRESHOLDS_GPA = np.logspace(np.log10(float(os.environ.get("DT_SPH_TENSION_MIN_GPA", "0.05"))), np.log10(float(os.environ.get("DT_SPH_TENSION_MAX_GPA", "10"))), int(os.environ.get("DT_SPH_TENSION_POINTS", "25")))
VIDEO_FPS = int(os.environ.get("DT_SPH_VIDEO_FPS", "4"))
VIDEO_MARGIN = float(os.environ.get("DT_SPH_VIDEO_MARGIN", "1.3"))  # frame half-width over the larger of the final crater depth and rim radius
EDGE_RAYS = int(os.environ.get("DT_CRATER_EDGE_RAYS", "72"))  # rays from the impact point for the edge and rim-crest radii
EDGE_FRAC = float(os.environ.get("DT_CRATER_EDGE_DEPTH_FRAC", "0.1"))  # the edge is where a ray rises to the far-field level less this fraction of the depth
EDGE_STEP_FRAC = float(os.environ.get("DT_CRATER_EDGE_STEP_FRAC", "0.25"))  # ray sample spacing over the map cell
EDGE_SMOOTH_CELLS = float(os.environ.get("DT_CRATER_EDGE_SMOOTH_CELLS", "1.0"))  # moving-average length along each ray in map cells
CREST_WINDOW = float(os.environ.get("DT_CRATER_CREST_WINDOW", "2.0"))  # the rim crest is searched between the edge and this multiple of the edge radius
EDGE_MEASURE = {"smooth_cells": EDGE_SMOOTH_CELLS, "crest_window": CREST_WINDOW, "from_deepest": True}
HARMONICS = list(range(2, int(os.environ.get("DT_CRATER_HARMONIC_MAX", "8")) + 1))  # azimuthal orders tabulated for the edge and rim crest
STRAIN_CLIP = float(os.environ.get("DT_CRATER_STRAIN_CLIP", "2"))  # colour limit of the plastic strain sections
RESTART_DUMP = int(os.environ.get("DT_SPH_RESTART_DUMP", str(DUMPS // 2)))  # the restart check resumes a copy of the coarsest test run from this dump
REFERENCE_RUNS = Path(os.environ["DT_SPH_REFERENCE_ATTEMPT"]) / "outputs/runs"  # the attempt that ran the same ladder with the latex carrying its table tension
OUTPUT_ROOT = ATTEMPT_ROOT / "outputs"
RUNS, TABLES, FIGURES, MEDIA = (OUTPUT_ROOT / name for name in ("runs", "tables", "figures", "media"))
for folder in tqdm((RUNS, TABLES, FIGURES, MEDIA), desc="folders"):
    folder.mkdir(parents=True, exist_ok=True)
started = time.perf_counter()
np.random.seed(SEED)
print(f"[crater params] run_mode={RUN_MODE} attempt={ATTEMPT_ROOT} materials={MATERIALS_ATTEMPT.name} sources={SOURCES_ATTEMPT.name}", flush=True)
print(f"[crater params] binary={BINARY} knobs={ {k: v for k, v in KNOBS.items() if k != 'binary'} }", flush=True)

# %% [markdown]
# ### 2.3 Device & Compute Sampler
# Assert the scheduled GPU the solver runs on and start sampling CPU, memory, device, disk and network.

# %%
# Check the allocation and start the sampler.
devices = cp.cuda.runtime.getDeviceCount()
if devices != EXPECTED_GPUS:
    raise RuntimeError(f"expected {EXPECTED_GPUS} CUDA device(s) in the allocation, detected {devices}")
props = cp.cuda.runtime.getDeviceProperties(0)
uuid = subprocess.run(["nvidia-smi", "--query-gpu=uuid,name,memory.total", "--format=csv,noheader"], capture_output=True, text=True, check=True).stdout.strip()
print(f"[crater device] job={os.environ.get('SLURM_JOB_ID', 'absent')} device={props['name'].decode()} vram_gib={props['totalGlobalMem'] / 2**30:.1f} cuda_runtime={cp.cuda.runtime.runtimeGetVersion()} smi='{uuid}'", flush=True)
sampler = telemetry.Sampler(interval_s=POLL_S).start()
sampler.set_phase("inputs")
print(f"[crater compute] sampling every {POLL_S} s cpus={psutil.cpu_count()} ram_gib={psutil.virtual_memory().total / 2**30:.0f}", flush=True)

# %% [markdown]
# ## 3. Inputs & Scenarios
# Load the gated materials, read the laboratory, flight and beryllium strength values from their documents, and derive each scenario.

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
gates_m = pd.read_csv(MATERIALS_ATTEMPT / "outputs/tables/gates.csv")
variant = (BINARY.parent.parent / "variant.defines").read_text()
patches = [line.split()[1] for line in variant.splitlines() if line.startswith("patch ")]
print(f"[crater materials] {list(materials)} tables verified; materials gates passed {int(gates_m['pass'].sum())} of {len(gates_m)}", flush=True)
print(f"[crater build] binary sha256={ds.sha256_file(BINARY)[:16]} patches={patches} " + " ".join(f"{p}={ds.sha256_file(PACKAGE_ROOT / 'config/damage/miluphcuda' / p)[:12]}" for p in patches), flush=True)

# %% [markdown]
# ### 3.2 Laboratory, Flight & Strength Values
# Read the Heaney et al. condition and results, the C3 wavefront record and energy, the segment size, and the S-200 beryllium Steinberg constants and spall tests of OSTI 1129991 from the attempts' tables and raw documents.

# %%
# Read every comparison and strength value from its own document.
PROFILE = sc.crater_profile(SOURCES_ATTEMPT, MATERIALS_ATTEMPT)
lab, flight, steinberg = sc.read_crater_inputs(SOURCES_ATTEMPT, MATERIALS_ATTEMPT, PROFILE)
spall = pd.DataFrame(steinberg["spall_tests"])
pressure_coeff = steinberg["gp_over_g0_printed"] / sc.MBAR_PA
print(f"[crater facts] lab: latex {lab['latex_diameter_um']} um at {lab['latex_speed_kms']} km/s, damage {lab['damage_um']} um over {lab['craters']:.0f} craters, oxide {lab['oxide_nm']} nm, gold {lab['gold_nm']} nm", flush=True)
print(f"[crater facts] flight: C3 {flight['c3_wfe_nm']} nm rms, corrected to {flight['c3_corrected_nm']} nm (page {flight['c3_corrected_page']}); local part {flight['c3_local_nm']:.0f} nm; energy {flight['c3_energy_j']} J (page {flight['c3_energy_page']}); segment {flight['segment_area_m2']:.3f} m2", flush=True)
print(f"[crater facts] Steinberg S-200 Be (page {steinberg['page']}): Y0 {steinberg['y0_gpa']} GPa, Ymax {steinberg['ymax_gpa']} GPa, beta {steinberg['beta']}, n {steinberg['n']}; printed dG/dP over G0 {steinberg['gp_over_g0_printed']} without a unit, read per Mbar as {pressure_coeff:.3e} per Pa", flush=True)
print(f"[crater facts] Be spall (page {steinberg['spall_page']}): Romanchenko-Stepanov {steinberg['spall_rs_range_gpa']} GPa, mean {steinberg['spall_rs_gpa']:.3f} GPa used as the tension cutoff; pull-back {steinberg['spall_pullback_range_gpa']} GPa", flush=True)
display(spall)

# %% [markdown]
# ### 3.3 Scenarios
# Derive each case's spacing, fine radius, domain, contact time, boundary return and end time with the shared scenario builder.

# %%
# Build the scenario table.
scenarios, c_long_be = sc.crater_v2_scenarios(lab, flight, materials, KNOBS, PROFILE)
be = materials["beryllium"]
scen = pd.DataFrame(scenarios)
scen["energy_j"] = 0.5 * scen.mass * scen.speed**2
scen.to_csv(TABLES / "scenarios.csv", index=False)
print(f"[crater scenarios] Be longitudinal speed {c_long_be:.0f} m/s; {len(scen)} cases: {scen.name.tolist()}", flush=True)
display(scen)

# %% [markdown]
# ### 3.4 Run Supervisor
# One function builds a run directory, writes the particles with their smoothing lengths and the material file, runs the solver with heartbeats on a stall window, and records the result; a finished run with identical inputs is a cache hit, which is how the cases the driver ran in parallel join this notebook.

# %%
# Define the run supervisor and the heartbeat log.
heartbeat_rows = []


def heartbeat(name):
    """Return a heartbeat callback that prints and stores one row per poll."""
    def log(row):
        if "resume" in row:
            print(f"[crater resume] {name} {row}", flush=True)
            return
        heartbeat_rows.append({"run": name, **row})
        if row.get("stall"):
            print(f"[crater stall] {name} {row}", flush=True)
        elif len(heartbeat_rows) % 8 == 1:
            print(f"[crater heartbeat] {name} t={row['t']:.3e} dt={row['dt']:.2e} progress={row['progress']:.1%} acc={row['accepted']} rej={row['rejected']} dumps={row['dumps']} elapsed={row['elapsed_s']:.0f}s", flush=True)
    return log


def run_case(name, particles, names, dx, t_end, sml, dicts):
    """Write, run and record one solver case through the module supervisor."""
    sampler.set_phase(name)
    print(f"[crater run] {name} particles={len(particles[0])} materials={names} dx={dx:.3e} t_end={t_end:.3e} precision={RK_PRECISION}", flush=True)
    rec = sc.run_case(RUNS / name, particles, names, materials, dx, t_end, SML_FACTOR, DUMPS, RK_PRECISION, BINARY, heartbeat(name), sml=sml, material_dicts=dicts,
                      resume_binary=KNOBS["resume_binary"] if KNOBS["resume"] else None)
    print(f"[crater run] {name} cache={rec['cache']} job={rec.get('job')} elapsed={rec['elapsed_s']:.0f}s dumps={rec['dumps']} energy drift={rec['energy_drift']:.2e} extreme={rec['energy_extreme']:.2e} input={rec['input_sha256'][:12]}", flush=True)
    return rec


def case(s, pressure=0.0, target_only=False, suffix=""):
    """Build and run one scenario, optionally with the pressure term or without its projectile."""
    particles, sml, names, nproj = sc.crater_v2_case(s, PROFILE, materials, KNOBS["seed"], target_only=target_only)
    dicts = sc.crater_v2_dicts(names, materials, steinberg, pressure, profile=PROFILE)
    t_end = SETTLE_CROSSINGS * s["r_fine"] / c_long_be if target_only else s["t_end"]
    return {"scenario": s, "nproj": nproj, "sml": sml, "record": run_case(s["name"] + suffix, particles, names, s["dx"], t_end, sml, dicts)}


print(f"[crater supervisor] runs under {RUNS}; solver {BINARY.name}; integrator rk2_adaptive Q={RK_PRECISION}; stall window {sc.STALL_S}s", flush=True)

# %% [markdown]
# ## 4. Solver & Layout Verification
# Check the new build on the CP1 planar beryllium impact, then check that a shell target left alone stays at rest.

# %% [markdown]
# ### 4.1 Planar Impact Run
# A symmetric impact at speed v gives a particle velocity of v/2 behind the shock; the flyer and slab keep the cubic lattice, where it is exact for a planar wave, with the Steinberg beryllium of the production runs.

# %%
# Run the planar verification case on the new build.
dxp = PLANAR_DX_NM * 1e-9
px, py, pz, flyer = sc.planar_flyer(dxp, 60 * dxp, 60 * dxp, 20 * dxp, (SML_FACTOR + 1) * dxp)
rho_be = np.full(px.shape, be["rho0_kgm3"])
vz = np.where(flyer, -PLANAR_SPEED_KMS * 1e3, 0.0)
t_planar = (SML_FACTOR + 1) * dxp / (PLANAR_SPEED_KMS * 1e3) + 0.8 * 20 * dxp / (be["hugoniot"]["c0"] * 1e3)
print(f"[crater planar] flyer {PLANAR_SPEED_KMS} km/s onto Be, spacing {dxp * 1e9:.0f} nm, gap {(SML_FACTOR + 1) * dxp * 1e9:.0f} nm, end {t_planar:.3e} s", flush=True)
planar = run_case("planar_be", (px, py, pz, vz, rho_be * dxp**3, rho_be, np.zeros(px.shape, dtype=int)), ["beryllium"], dxp, t_planar, np.full(px.shape, SML_FACTOR * dxp),
                  sc.crater_v2_dicts(["beryllium"], materials, steinberg, 0.0, profile=PROFILE))
print(f"[crater planar] particles={planar['particles']} flyer={int(flyer.sum())} t_end={t_planar:.3e}s energy drift={planar['energy_drift']:.2e}", flush=True)

# %% [markdown]
# ### 4.2 Shocked State Against The Hugoniot
# Sample a central column behind the front in every dump and compare the longitudinal stress, particle velocity, density and energy with the Rankine-Hugoniot state. The LASL Hugoniot relates shock stress to particle velocity, and in a material with strength the longitudinal stress p - S_zz exceeds the mean pressure by two thirds of the flow stress, so the stress is the quantity to compare; the pressure is kept beside it.

# %%
# Compare the planar shock state with Rankine-Hugoniot.
up_rh = PLANAR_SPEED_KMS / 2
us_rh = be["hugoniot"]["c0"] + be["hugoniot"]["slopes"][0] * up_rh
rh = {"sigma": be["rho0_kgm3"] * us_rh * up_rh * 1e6, "up": up_rh * 1e3, "rho": be["rho0_kgm3"] / (1 - up_rh / us_rh), "e": 0.5 * (up_rh * 1e3) ** 2}
rh["p"] = rh["sigma"]
rows = []
for dump in tqdm(sorted((RUNS / "planar_be").glob("impact.0*.h5"))[1:], desc="planar dumps"):
    d = sc.read_h5(dump, CONVERTER, fields=("x", "v", "rho", "e", "p", "deviatoric_stress", "time"))
    x = d["x"]
    col = (np.abs(x[:, 0]) < 5 * dxp) & (np.abs(x[:, 1]) < 5 * dxp) & (x[:, 2] < 0)
    shocked = col & (d["p"] > 0.5 * rh["p"])
    if shocked.sum() < 20:
        continue
    front = x[shocked, 2].min()
    band = col & (x[:, 2] < -6 * dxp) & (x[:, 2] > front + 5 * dxp)
    if band.sum() >= 20:
        sigma = d["p"][band] - d["deviatoric_stress"][band, 8]
        rows.append({"time": float(np.ravel(d["time"])[0]), "front_um": front * 1e6, "n": int(band.sum()), "sigma": np.median(sigma), "p": np.median(d["p"][band]), "up": -np.median(d["v"][band, 2]),
                     "rho": np.median(d["rho"][band]), "e": np.median(d["e"][band])})
planar_tab = pd.DataFrame(rows)
for k in ("sigma", "p", "up", "rho", "e"):
    planar_tab[f"{k}_rel"] = planar_tab[k] / rh[k] - 1
planar_tab.to_csv(TABLES / "planar_verification.csv", index=False)
print(f"[crater planar] Rankine-Hugoniot: stress={rh['sigma'] / 1e9:.2f} GPa up={rh['up']:.0f} m/s rho={rh['rho']:.1f} e={rh['e']:.3e}; sampled dumps={len(planar_tab)}", flush=True)
print(f"[crater planar] last dump: longitudinal stress {planar_tab.sigma_rel.iloc[-1]:+.4f}, mean pressure {planar_tab.p_rel.iloc[-1]:+.4f}, offset {(planar_tab.sigma.iloc[-1] - planar_tab.p.iloc[-1]) / 1e9:.3f} GPa", flush=True)
display(planar_tab.round(4))

# %% [markdown]
# ### 4.3 Settling Of The Shell Target
# Run the coarsest test target without its projectile for a set number of sound crossings of the fine region, and measure the speed and pressure noise the irregular layout produces at rest.

# %%
# Run the settling case and measure its noise.
s_settle = max((s for s in scenarios if s["kind"] == "test"), key=lambda s: s["dx"])
settle = case(s_settle, target_only=True, suffix="_settle")
d_settle = sc.read_h5(sorted((RUNS / (s_settle["name"] + "_settle")).glob("impact.0*.h5"))[-1], CONVERTER, fields=("x", "v", "p", "sml", "material_type", "time"))
speed_settle = np.linalg.norm(d_settle["v"], axis=1)
r_settle = np.linalg.norm(d_settle["x"], axis=1)
settle_tab = pd.DataFrame([{"run": s_settle["name"] + "_settle", "time_s": float(np.ravel(d_settle["time"])[0]), "particles": len(speed_settle), "speed_rms_ms": float(np.sqrt((speed_settle**2).mean())),
                            "speed_p99_ms": float(np.percentile(speed_settle, 99)), "speed_max_ms": float(speed_settle.max()), "speed_max_r_um": float(r_settle[np.argmax(speed_settle)] * 1e6),
                            "p_rms_pa": float(np.sqrt((d_settle["p"] ** 2).mean())), "impact_speed_ms": s_settle["speed"], "y0_pa": steinberg["y0_gpa"] * 1e9}])
settle_tab.to_csv(TABLES / "settling.csv", index=False)
print(f"[crater settle] rms speed {settle_tab.speed_rms_ms.iloc[0]:.3e} m/s, p99 {settle_tab.speed_p99_ms.iloc[0]:.3e}, max {settle_tab.speed_max_ms.iloc[0]:.3e} at r {settle_tab.speed_max_r_um.iloc[0]:.2f} um; p rms {settle_tab.p_rms_pa.iloc[0]:.3e} Pa", flush=True)
display(settle_tab)

# %% [markdown]
# ## 5. Test-Condition Impact
# Run the latex impact over the resolution ladder, then measure the crater, the coating damage, the plastic strain, the edge symmetry and the convergence, and render the finest run.

# %% [markdown]
# ### 5.1 Ladder Runs
# The target is a beryllium hemisphere of graded shells under the gold and the oxide overcoat; the latex sphere of uniform shells falls normal to the surface.

# %%
# Run the test-condition ladder.
test_runs = {}
for s in tqdm([s for s in scenarios if s["kind"] == "test"], desc="test ladder"):
    test_runs[s["name"]] = case(s)
    r = test_runs[s["name"]]
    print(f"[crater test] {s['name']} particles={r['record']['particles']} projectile={r['nproj']} spacing {s['dx'] * 1e9:.0f} nm inside {s['r_fine'] * 1e6:.2f} um, domain {s['radius'] * 1e6:.1f} um", flush=True)
print(f"[crater test] finished {list(test_runs)}", flush=True)

# %% [markdown]
# ### 5.2 Crater Measurement
# Map the displacement of the target surface from its first-dump position on the GPU, inside the uniform-spacing region, and measure depth below and diameter at the original surface, rim, coating displacement, the oxide peak-tension curve, plastic strain, smoothing-length drift and the azimuthal harmonics of the crater edge and rim crest.

# %%
# Measure every run.
def measure(name, s, coating_ids, extent_factor, runs=RUNS):
    """Crater growth over every dump, and crater, coating, tension, strain and symmetry metrics of the last dump of one run."""
    rdir = runs / name
    dumps = sorted(rdir.glob("impact.0*.h5"))
    d0 = sc.read_h5(dumps[0], CONVERTER, fields=("x", "material_type", "sml"))
    # the map stays inside the uniform-spacing region, where every cell holds a surface particle; outside it the coarser shells leave cells that alternate between rings
    extent, cell, growth = min(extent_factor * s["diameter"], s["r_fine"]), s["dx"], []
    # heights are displacements from the same map of the first dump, so the original surface is level zero
    mask0 = np.isin(d0["material_type"], [0, *coating_ids])
    hmap0 = sc.surface_map(cp.asarray(d0["x"][:, 0]), cp.asarray(d0["x"][:, 1]), cp.asarray(d0["x"][:, 2]), cp.asarray(mask0), extent, cell, xp=cp)
    for dump in tqdm(dumps[1:], desc=f"{name} growth"):
        d = sc.read_h5(dump, CONVERTER, fields=("x", "v", "rho", "e", "p", "p_min", "p_max", "material_type", "time", "sml", "total_plastic_strain"))
        if not np.array_equal(d0["material_type"], d["material_type"]):
            raise RuntimeError(f"{name}: particle order changed between dumps")
        mask = sc.surface_mask(d["x"], d["v"], d["material_type"], [0, *coating_ids], 0.0, EJECTA_FRAC * s["speed"])
        hmap = sc.surface_map(cp.asarray(d["x"][:, 0]), cp.asarray(d["x"][:, 1]), cp.asarray(d["x"][:, 2]), cp.asarray(mask), extent, cell, xp=cp) - hmap0
        r, prof = sc.radial_profile(hmap, extent, cell, int(extent / cell), xp=cp)
        growth.append({"time_s": float(np.ravel(d["time"])[0]), **sc.crater_metrics(cp.asnumpy(r), cp.asnumpy(prof), ref=0.0, interpolate=True)})
    x0, x1, mat = d0["x"], d["x"], d["material_type"]
    out = {"name": name, "dx_nm": s["dx"] * 1e9, **growth[-1], "growth": pd.DataFrame(growth), "hmap": cp.asnumpy(hmap), "r": cp.asnumpy(r), "profile": cp.asnumpy(prof), "extent": extent, "cell": cell,
           "x0": x0, "x1": x1, "mat": mat, "d1": d, "mask": mask, "mask0": mask0}
    out["map_coverage"] = float(np.isfinite(out["hmap"]).mean())
    out["outer_level"] = float(np.nanmedian(out["profile"][out["r"] > 0.8 * out["r"].max()]))
    late = out["growth"].tail(3)
    out["depth_growth_last_frac"] = float((late.depth.iloc[-1] - late.depth.iloc[0]) / late.depth.iloc[-1])
    out["sml_drift_max"] = float(np.abs(d["sml"] / d0["sml"] - 1).max())
    be_mask = mat == 0
    out["plastic_strain_p99"] = float(np.percentile(d["total_plastic_strain"][be_mask], 99))
    out["be_tension_min_gpa"] = float(d["p_min"][be_mask].min() / 1e9)
    out["edge_theta"], out["edge_r"], out["crest_r"] = sc.azimuthal_radii(cp.asarray(out["hmap"]), cell, out["far_field_level"], out["depth"], EDGE_RAYS, EDGE_FRAC, EDGE_STEP_FRAC, **EDGE_MEASURE, xp=cp)
    out["edge_mean"], out["crest_mean"] = float(np.nanmean(out["edge_r"])), float(np.nanmean(out["crest_r"]))
    out["edge_rays_found"], out["crest_rays_found"] = int(np.isfinite(out["edge_r"]).sum()), int(np.isfinite(out["crest_r"]).sum())
    for k in HARMONICS:
        out[f"edge_h{k}"] = sc.harmonic_amplitude(out["edge_theta"], out["edge_r"], k)
        out[f"crest_h{k}"] = sc.harmonic_amplitude(out["edge_theta"], out["crest_r"], k)
    out["edge_fourfold"], out["crest_fourfold"] = out["edge_h4"], out["crest_h4"]
    out["crest_fourfold_ratio"] = out["crest_h4"] / float(np.mean([out[f"crest_h{k}"] for k in (3, 5, 6, 7)]))
    out["edge_fourfold_floor"] = sc.disc_edge_floor(out["hmap"].shape, cell, out["edge_mean"], EDGE_RAYS, EDGE_STEP_FRAC, 4, **EDGE_MEASURE)
    if coating_ids:
        coat = np.isin(mat, coating_ids)
        out["coating_d"], out["coating_moved"] = sc.coating_damage(x0[:, 0], x0[:, 1], x0[:, 2], x1[:, 0], x1[:, 1], x1[:, 2], coat, (lab["oxide_nm"] + lab["gold_nm"]) * 1e-9)
        out["tension_d"] = sc.tension_curve(x0[:, 0], x0[:, 1], d["p_min"], mat == 2, THRESHOLDS_GPA * 1e9)
    print(f"[crater measure] {name} t={out['time_s']:.3e}s depth={out['depth'] * 1e9:.0f} nm level diameter={out['diameter_at_level'] * 1e9:.0f} nm depth change over the last three dumps {out['depth_growth_last_frac']:.1%}", flush=True)
    print(f"[crater measure] {name} edge {out['edge_mean'] * 1e9:.0f} nm on {out['edge_rays_found']}/{EDGE_RAYS} rays four-fold {out['edge_h4']:.3f} (floor {out['edge_fourfold_floor']:.3f}); rim crest {out['crest_mean'] * 1e9:.0f} nm on {out['crest_rays_found']}/{EDGE_RAYS} rays four-fold {out['crest_h4']:.3f}, ratio to orders 3, 5, 6, 7 {out['crest_fourfold_ratio']:.2f}; "
          f"Be plastic strain p99 {out['plastic_strain_p99']:.2f}; Be peak tension {out['be_tension_min_gpa']:.2f} GPa; smoothing-length drift {out['sml_drift_max']:.2e}", flush=True)
    return out


sampler.set_phase("measure")
test_meas = {name: measure(name, run["scenario"], [1, 2], 3.0) for name, run in tqdm(test_runs.items(), desc="measure")}
test_tab = pd.DataFrame([{k: v for k, v in m.items() if np.isscalar(v)} for m in test_meas.values()])
pd.concat([m["growth"].assign(run=n) for n, m in test_meas.items()]).to_csv(TABLES / "test_crater_growth.csv", index=False)
test_tab.to_csv(TABLES / "test_crater_metrics.csv", index=False)
print(f"[crater test] Heaney latex damage diameter {lab['damage_um'][0]} +- {lab['damage_um'][1]} um ({lab['craters']:.0f} craters)", flush=True)
display(test_tab.round(4))

# %% [markdown]
# ### 5.3 Coating Damage Against The Laboratory
# Plot the oxide damage diameter against the tensile threshold assumed for the film, with the coating-displacement diameter and Heaney's measured mean and spread.

# %%
# Draw the coating damage comparison.
print(f"[crater figure] coating damage for {len(test_meas)} runs against {len(THRESHOLDS_GPA)} thresholds", flush=True)
figure, axis = plt.subplots(figsize=(8, 5))
mean, sd = lab["damage_um"]
axis.axhspan(mean - sd, mean + sd, color="#76b900", alpha=0.25, label=f"Heaney et al. {mean} +- {sd} um")
for name, m in test_meas.items():
    (line,) = axis.plot(THRESHOLDS_GPA, m["tension_d"] * 1e6, marker="o", ms=3, label=f"{name} peak oxide tension")
    axis.axhline(m["coating_d"] * 1e6, ls="--", lw=0.8, color=line.get_color(), label=f"{name} coating moved > its thickness")
axis.set_xscale("log")
axis.set_xlabel("oxide tensile threshold GPa")
axis.set_ylabel("damage diameter um")
axis.legend(fontsize=7)
figure.tight_layout()
figure.savefig(FIGURES / "coating_damage.png", dpi=110)
(FIGURES / "coating_damage.sidecar.json").write_text(json.dumps({"thresholds_gpa": THRESHOLDS_GPA.tolist(), "heaney_um": [mean, sd], **{n: {"tension_d_um": (m["tension_d"] * 1e6).tolist(), "coating_d_um": m["coating_d"] * 1e6} for n, m in test_meas.items()}}, indent=2))
crossing = {n: float(np.interp(mean, (m["tension_d"] * 1e6)[::-1], THRESHOLDS_GPA[::-1])) for n, m in test_meas.items()}
print(f"[crater figure] threshold at which each run's oxide damage equals the laboratory mean: {crossing}", flush=True)
plt.show()

# %% [markdown]
# ### 5.4 Cross-Section Video
# Render a thin slice through the impact axis in every dump of a run, coloured by material and by pressure, and assemble the frames into a video.

# %%
# Render the cross-section frames and the video of the finest test run.
def render_video(name, s, colors, labels, zoom):
    """Slice frames of every dump of one run, material and pressure, as PNG frames and an MP4."""
    frames = MEDIA / f"{name}_frames"
    frames.mkdir(exist_ok=True)
    dumps = sorted((RUNS / name).glob("impact.0*.h5"))
    for k, dump in enumerate(tqdm(dumps, desc=f"{name} frames")):
        d = sc.read_h5(dump, CONVERTER, fields=("x", "p", "material_type", "time"), slice_y=0.6 * s["dx"])
        x, mat, p = d["x"], d["material_type"], d["p"]
        fig, axes = plt.subplots(1, 2, figsize=(12, 5))
        for mid, color in enumerate(colors):
            sel = mat == mid
            axes[0].scatter(x[sel, 0] * 1e6, x[sel, 2] * 1e6, s=1.2, c=color, label=labels[mid], linewidths=0)
        sca = axes[1].scatter(x[:, 0] * 1e6, x[:, 2] * 1e6, s=1.2, c=np.clip(p, -2e9, 2e10) / 1e9, cmap="inferno", linewidths=0)
        fig.colorbar(sca, ax=axes[1], label="pressure GPa (clipped -2 to 20)")
        for a in axes:
            a.set_xlim(-zoom * 1e6, zoom * 1e6)
            a.set_ylim(-zoom * 1e6, 0.6 * zoom * 1e6)
            a.set_aspect("equal")
            a.set_xlabel("x um")
            a.set_ylabel("z um")
        axes[0].legend(markerscale=6, fontsize=7, loc="upper right")
        fig.suptitle(f"{name}  t = {float(np.ravel(d['time'])[0]) * 1e9:.3f} ns  (slice |y| < {0.6 * s['dx'] * 1e9:.0f} nm)")
        fig.savefig(frames / f"frame_{k:04d}.png", dpi=90)
        plt.close(fig)
    video = MEDIA / f"{name}_cross_section.mp4"
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-framerate", str(VIDEO_FPS), "-i", str(frames / "frame_%04d.png"), "-vf", "pad=ceil(iw/2)*2:ceil(ih/2)*2", "-pix_fmt", "yuv420p", str(video)], check=True)
    return video, frames


finest = min(test_runs, key=lambda n: test_runs[n]["scenario"]["dx"])
sampler.set_phase("render")
test_zoom = VIDEO_MARGIN * max(test_meas[finest]["depth"], 0.5 * test_meas[finest]["rim_diameter"])
test_video, test_frames = render_video(finest, test_runs[finest]["scenario"], ["#9c9c9c", "#d4af37", "#4fa3e0", "#e05f4f"], ["beryllium", "gold", "oxide", "latex (Styrolux)"], test_zoom)
print(f"[crater video] {test_video} frames={len(list(test_frames.glob('*.png')))} bytes={test_video.stat().st_size}", flush=True)
display(Video(str(test_video), embed=True, width=900))

# %% [markdown]
# ### 5.5 Height Map, Top View & Edge Symmetry
# Show the surface height map in 2D and 3D, the radial profile, a top view coloured by the material exposed at the surface beside the laboratory SEM image, and the crater edge and rim-crest radii against azimuth.

# %%
# Draw the final test crater views.
m = test_meas[finest]
print(f"[crater figure] {finest} depth={m['depth'] * 1e9:.0f} nm level diameter={m['diameter_at_level'] * 1e9:.0f} nm rim={m['rim_height'] * 1e9:.0f} nm coating moved diameter={m['coating_d'] * 1e9:.0f} nm", flush=True)
fig = plt.figure(figsize=(15, 9))
ax1 = fig.add_subplot(2, 3, 1)
ext = m["extent"] * 1e6
im = ax1.imshow(m["hmap"].T * 1e9, origin="lower", extent=(-ext, ext, -ext, ext), cmap="viridis")
fig.colorbar(im, ax=ax1, label="surface displacement nm")
ax1.set_title("surface displacement map")
ax2 = fig.add_subplot(2, 3, 2, projection="3d")
g = np.linspace(-ext, ext, m["hmap"].shape[0])
gx, gy = np.meshgrid(g, g, indexing="ij")
ax2.plot_surface(gx, gy, np.nan_to_num(m["hmap"] * 1e9), cmap="viridis", linewidth=0)
ax2.set_title("surface displacement 3D (nm)")
ax3 = fig.add_subplot(2, 3, 3)
ax3.plot(m["r"] * 1e6, m["profile"] * 1e9, color="#76b900")
ax3.axhline(0, color="black", lw=0.6)
ax3.set_xlabel("radius um")
ax3.set_ylabel("mean displacement nm")
ax3.set_title("radial profile")
ax4 = fig.add_subplot(2, 3, 4)
exposed = sc.surface_material(m["x1"][:, 0], m["x1"][:, 1], m["x1"][:, 2], m["mat"], m["mask"] | (m["mat"] == 3), m["extent"], m["cell"])
# cells whose first-dump top particle is not oxide are layout gaps of the coarser outer shells, not exposure, and are left dark
exposed0 = sc.surface_material(m["x0"][:, 0], m["x0"][:, 1], m["x0"][:, 2], m["mat"], m["mask0"], m["extent"], m["cell"])
exposed = np.where(exposed0 == 2, exposed, -1)
palette = np.array([[0.61, 0.61, 0.61], [0.83, 0.69, 0.22], [0.31, 0.64, 0.88], [0.88, 0.37, 0.31], [0.07, 0.07, 0.07]])
ax4.imshow(palette[np.where(exposed < 0, 4, exposed)].transpose(1, 0, 2), origin="lower", extent=(-ext, ext, -ext, ext))
ax4.set_title("exposed material from above")
ax4.legend(handles=[plt.Rectangle((0, 0), 1, 1, color=c) for c in palette], labels=["Be", "Au", "oxide", "latex", "no oxide at start"], loc="upper center", bbox_to_anchor=(0.5, -0.08), ncol=3, fontsize=7, frameon=False)
print(f"[crater figure] {int((exposed0 == 2).sum())} of {exposed0.size} map cells start with oxide on top", flush=True)
exposed_frac = {k: float((exposed == i).mean()) for i, k in enumerate(["beryllium", "gold", "oxide", "latex"])}
print(f"[crater figure] exposed surface fractions within +-{ext:.2f} um: {exposed_frac}", flush=True)
ax5 = fig.add_subplot(2, 3, 5)
ax5.imshow(plt.imread(SOURCES_ATTEMPT / "outputs/reference_images/heaney_2010__sem_latex_iron.png"))
ax5.axis("off")
ax5.set_title("Heaney et al. 2010 SEM, latex and iron craters")
ax6 = fig.add_subplot(2, 3, 6, projection="polar")
for name, meas in test_meas.items():
    ring = np.r_[meas["edge_theta"], meas["edge_theta"][:1]]
    (line,) = ax6.plot(ring, np.r_[meas["edge_r"], meas["edge_r"][:1]] * 1e9, lw=1.2, label=f"{name} edge: four-fold {meas['edge_h4']:.3f} (floor {meas['edge_fourfold_floor']:.3f})")
    ax6.plot(ring, np.r_[meas["crest_r"], meas["crest_r"][:1]] * 1e9, lw=0.8, ls="--", color=line.get_color(), label=f"{name} rim crest: four-fold {meas['crest_h4']:.3f}")
ax6.set_title("crater edge and rim crest radius nm against azimuth")
ax6.legend(fontsize=7, loc="lower left", bbox_to_anchor=(-0.15, -0.35))
fig.tight_layout()
fig.savefig(FIGURES / "test_crater_views.png", dpi=110)
(FIGURES / "test_crater_views.sidecar.json").write_text(json.dumps(test_tab[test_tab.name == finest].iloc[0].to_dict(), indent=2, default=float))
plt.show()

# %% [markdown]
# ### 5.6 Final Cross-Section
# Show the last video frame of the finest run at full size: material on the left and pressure on the right.

# %%
# Show the final cross-section frame of the finest test run.
final_test_frame = sorted(test_frames.glob("*.png"))[-1]
print(f"[crater figure] final cross-section {final_test_frame} bytes={final_test_frame.stat().st_size}", flush=True)
display(Image(filename=str(final_test_frame)))

# %% [markdown]
# ### 5.7 Resolution & Time Convergence
# Plot depth, diameter and coating diameter against particle spacing, and crater depth against time with each run's boundary return marked.

# %%
# Draw the convergence of the ladder.
print(f"[crater figure] convergence over {len(test_tab)} spacings", flush=True)
figure, (axis, gaxis) = plt.subplots(1, 2, figsize=(13, 4.5))
for col, label in tqdm((("depth", "depth"), ("diameter_at_level", "diameter at far-field level"), ("coating_d", "coating moved")), desc="convergence series"):
    axis.plot(test_tab.dx_nm, test_tab[col] * 1e9, "o-", label=label)
axis.set_xlabel("particle spacing nm")
axis.set_ylabel("nm")
axis.invert_xaxis()
axis.legend()
for name, meas in tqdm(test_meas.items(), desc="growth series"):
    gaxis.plot(meas["growth"].time_s * 1e9, meas["growth"].depth * 1e9, "o-", ms=3, label=f"{name} depth")
    gaxis.axvline((test_runs[name]["scenario"]["t_contact"] + test_runs[name]["scenario"]["t_return"]) * 1e9, color="#3a3a3a", lw=0.6, ls=":")
gaxis.set_xlabel("time ns (dotted: boundary release returns)")
gaxis.set_ylabel("crater depth nm")
gaxis.legend(fontsize=7)
figure.tight_layout()
figure.savefig(FIGURES / "test_convergence.png", dpi=110)
(FIGURES / "test_convergence.sidecar.json").write_text(test_tab.to_json(orient="records", indent=2))
print(f"[crater figure] saved {FIGURES / 'test_convergence.png'}", flush=True)
plt.show()

# %% [markdown]
# ### 5.8 Restart Continuity
# A case longer than one scheduler window resumes from its last complete dump. Copy the coarsest test run up to a mid-run dump, resume the copy with the restart variant through the same supervisor, and compare its final crater, coating damage and peak tension with the unbroken run.

# %%
# Resume a truncated copy of the coarsest test run and compare it with the unbroken run.
assert KNOBS["resume"], "the restart check needs DT_SPH_RESUME=1"
s_restart = max((s for s in scenarios if s["kind"] == "test"), key=lambda s: s["dx"])
copy_name = f"{s_restart['name']}_restart_check"
copy_dir = RUNS / copy_name
if not (copy_dir / "done.json").exists() and not (copy_dir / f"impact.{RESTART_DUMP + 1:04d}.h5").exists():
    copy_dir.mkdir(exist_ok=True)
    source_dir = RUNS / s_restart["name"]
    files = ["impact.0000", "material.cfg", "conserved_quantities.log", *[f"impact.{k:04d}.h5" for k in range(RESTART_DUMP + 1)]]
    for f in tqdm(files, desc="copy truncated run"):
        shutil.copy2(source_dir / f, copy_dir / f)
    print(f"[crater restart] copied {s_restart['name']} through dump {RESTART_DUMP} into {copy_dir}", flush=True)
restart_run = case(s_restart, suffix="_restart_check")
segments = json.loads((copy_dir / "segments.json").read_text())
print(f"[crater restart] resumed segments {[(seg['start_dump'], seg['binary_sha256'][:16], seg['steps_accepted']) for seg in segments]}", flush=True)
restart_meas = measure(copy_name, s_restart, [1, 2], 3.0)
unbroken = test_meas[s_restart["name"]]
restart_keys = ("depth", "diameter_at_level", "rim_diameter", "coating_d", "edge_mean", "crest_mean", "plastic_strain_p99", "be_tension_min_gpa")
restart_tab = pd.DataFrame([{"metric": k, "unbroken": unbroken[k], "resumed": restart_meas[k], "rel_change": restart_meas[k] / unbroken[k] - 1} for k in restart_keys])
tension_change = np.abs(restart_meas["tension_d"] / np.where(unbroken["tension_d"] > 0, unbroken["tension_d"], np.nan) - 1)
restart_tab.loc[len(restart_tab)] = {"metric": "oxide damage diameter over thresholds (max)", "unbroken": float(np.nanmax(unbroken["tension_d"])), "resumed": float(np.nanmax(restart_meas["tension_d"])),
                                     "rel_change": float(np.nanmax(tension_change))}
restart_tab.to_csv(TABLES / "restart_continuity.csv", index=False)
print(f"[crater restart] largest relative change {restart_tab.rel_change.abs().max():.2e} over {len(restart_tab)} metrics; table {TABLES / 'restart_continuity.csv'}", flush=True)
display(restart_tab)

# %% [markdown]
# ### 5.9 Projectile Tension Against The Reference Attempt
# The latex has no strength in the materials record, so the strength model treats it as a fluid, yet its Mie-Grueneisen table lets it pull in expansion. The reference attempt ran the same ladder that way.

# %% [markdown]
# #### 5.9.1 Time Step Of The Finest Run In Both Attempts
# Plot the time step against simulated time of the finest test run in the reference attempt, every solver segment included, beside this attempt's, and print the solver's own stop messages.

# %%
# Read the time-step histories of the finest test run in both attempts.
def dt_history(rdir):
    """Heartbeat rows of every solver segment of one run, in simulated-time order."""
    files = sorted(rdir.glob("heartbeats*.csv"))
    if not files:
        raise FileNotFoundError(f"no heartbeat files under {rdir}")
    return pd.concat([pd.read_csv(f).assign(segment=f.stem) for f in files]).sort_values("t")


print(f"[crater tension] reference runs {REFERENCE_RUNS}; finest run {finest}", flush=True)
ref_finest = REFERENCE_RUNS / finest
ref_beats, new_beats = dt_history(ref_finest), dt_history(RUNS / finest)
ref_errors = {f.name: f.read_text().strip() for f in sorted(ref_finest.glob("*.error")) if f.read_text().strip()}
print(f"[crater tension] reference {finest} solver stop messages: { {k: v.splitlines()[-1] for k, v in ref_errors.items()} }", flush=True)
print(f"[crater tension] reference {finest} done={(ref_finest / 'done.json').exists()} last t={ref_beats.t.max():.4e} s smallest dt={ref_beats.dt.min():.3e} s; "
      f"this attempt done={(RUNS / finest / 'done.json').exists()} last t={new_beats.t.max():.4e} s smallest dt={new_beats.dt.min():.3e} s", flush=True)
figure, axis = plt.subplots(figsize=(9, 4.5))
axis.semilogy(ref_beats.t * 1e9, ref_beats.dt, ".", ms=3, label=f"reference attempt: latex with table tension ({ref_beats.segment.nunique()} segments)")
axis.semilogy(new_beats.t * 1e9, new_beats.dt, ".", ms=3, label="this attempt: strengthless latex without tension")
axis.set_xlabel("simulated time ns")
axis.set_ylabel("time step s")
axis.legend(fontsize=8)
figure.tight_layout()
figure.savefig(FIGURES / "finest_time_step.png", dpi=110)
(FIGURES / "finest_time_step.sidecar.json").write_text(json.dumps({"run": finest, "reference": str(ref_finest), "reference_errors": ref_errors, "reference_min_dt_s": float(ref_beats.dt.min()),
                                                                   "reference_last_t_s": float(ref_beats.t.max()), "min_dt_s": float(new_beats.dt.min()), "last_t_s": float(new_beats.t.max())}, indent=2))
print(f"[crater figure] saved {FIGURES / 'finest_time_step.png'}", flush=True)
plt.show()

# %% [markdown]
# #### 5.9.2 Latex State Before The Collapse
# Read the reference run's last complete dump and report the latex pressure, density, energy and speed, the height of the most stretched particles above the target surface, and the closest particle pairs.

# %%
# Read the latex state in the reference run's last complete dump.
ref_last = sorted(ref_finest.glob("impact.[0-9][0-9][0-9][0-9].h5"))[-1]
d_ref = sc.read_h5(ref_last, CONVERTER, fields=("x", "v", "rho", "e", "p", "sml", "material_type", "time"))
latex = d_ref["material_type"] == PROFILE["test_materials"].index("styrolux")
xl, pl, rl = d_ref["x"][latex], d_ref["p"][latex], d_ref["rho"][latex]
stretched = pl < -1e9
pair_d, _ = cKDTree(xl).query(xl, k=2)
s_finest = test_runs[finest]["scenario"]
latex_tab = pd.DataFrame([{"dump": ref_last.name, "time_s": float(np.ravel(d_ref["time"])[0]), "particles": int(latex.sum()), "p_min_gpa": float(pl.min() / 1e9),
                           "rho_min_kgm3": float(rl.min()), "rho0_kgm3": materials["styrolux"]["rho0_kgm3"], "speed_max_ms": float(np.linalg.norm(d_ref["v"][latex], axis=1).max()),
                           "below_minus_1gpa": int(stretched.sum()), "below_minus_1gpa_above_2d": int((stretched & (xl[:, 2] > 2 * s_finest["diameter"])).sum()),
                           "closest_pair_m": float(pair_d[:, 1].min()), "smoothing_length_m": float(d_ref["sml"][latex].min())}])
latex_tab.to_csv(TABLES / "reference_latex_state.csv", index=False)
print(f"[crater tension] reference {ref_last.name}: latex p min {latex_tab.p_min_gpa.iloc[0]:.2f} GPa, rho min {latex_tab.rho_min_kgm3.iloc[0]:.1f} kg/m3 of {latex_tab.rho0_kgm3.iloc[0]:.0f}, "
      f"{latex_tab.below_minus_1gpa.iloc[0]} particles below -1 GPa ({latex_tab.below_minus_1gpa_above_2d.iloc[0]} above two projectile diameters), closest pair {latex_tab.closest_pair_m.iloc[0]:.2e} m", flush=True)
display(latex_tab)

# %% [markdown]
# #### 5.9.3 Crater Change From The Tension Rule
# Measure the reference attempt's finished test runs with the same code and compare their craters with this attempt's.

# %%
# Compare the craters of both attempts at the spacings the reference finished.
rule_rows = []
compare_names = [n for n in test_runs if (REFERENCE_RUNS / n / "done.json").exists()]
for name in tqdm(compare_names, desc="reference craters"):
    ref_m = measure(name, test_runs[name]["scenario"], [1, 2], 3.0, runs=REFERENCE_RUNS)
    new_m = test_meas[name]
    for k in ("depth", "diameter_at_level", "rim_diameter", "coating_d", "plastic_strain_p99"):
        rule_rows.append({"run": name, "metric": k, "reference": ref_m[k], "no_tension": new_m[k], "rel_change": new_m[k] / ref_m[k] - 1})
rule_tab = pd.DataFrame(rule_rows)
rule_tab.to_csv(TABLES / "tension_rule_effect.csv", index=False)
print(f"[crater tension] compared {len(compare_names)} runs {compare_names}; largest relative change {rule_tab.rel_change.abs().max():.3f}", flush=True)
display(rule_tab.round(4))

# %% [markdown]
# ## 6. C3-Energy Impact
# Run a silicate impactor at the energy the JWST team's hydrocode work gives for C3 into a graded beryllium half-space, measure the crater, integrate its reflected wavefront error over the segment, and show its plastic strain.

# %% [markdown]
# ### 6.1 Run
# The 320 nm coating is far below the spacing at this scale and is not represented.

# %%
# Run the C3-energy cases.
c3_runs = {s["name"]: case(s) for s in tqdm([s for s in scenarios if s["kind"] == "c3"], desc="c3 cases")}
c3_name = max(c3_runs, key=lambda n: (c3_runs[n]["nproj"], c3_runs[n]["scenario"]["radius"]))  # the finest impactor in the largest domain
s3 = c3_runs[c3_name]["scenario"]
print(f"[crater c3] {c3_name} particles={c3_runs[c3_name]['record']['particles']} projectile={c3_runs[c3_name]['nproj']} ({s3['diameter'] / s3['dx']:.1f} across) energy {0.5 * s3['mass'] * s3['speed'] ** 2:.2f} J", flush=True)

# %% [markdown]
# ### 6.2 Crater, Wavefront & Video
# Measure the crater, compute the reflected wavefront error the height map adds over one segment, and render the cross-section video.

# %%
# Measure the C3 crater and its wavefront error.
m3 = measure(c3_name, s3, [], 6.0)
wfe = sc.segment_wfe_rms(m3["hmap"] - m3["far_field_level"], m3["cell"], flight["segment_area_m2"])
c3_tab = pd.DataFrame([{**{k: v for k, v in m3.items() if np.isscalar(v)}, "energy_j": 0.5 * s3["mass"] * s3["speed"] ** 2, "speed_kms": s3["speed"] / 1e3, "wfe_rms_nm": wfe * 1e9,
                        "c3_local_nm": flight["c3_local_nm"], "c3_corrected_nm": flight["c3_corrected_nm"]}])
c3_tab.to_csv(TABLES / "c3_crater_metrics.csv", index=False)
m3["growth"].to_csv(TABLES / "c3_crater_growth.csv", index=False)
print(f"[crater c3] depth={m3['depth'] * 1e3:.3f} mm level diameter={m3['diameter_at_level'] * 1e3:.3f} mm rim={m3['rim_height'] * 1e6:.1f} um; WFE over the segment {wfe * 1e9:.1f} nm rms vs C3 local {flight['c3_local_nm']:.0f} nm", flush=True)
display(c3_tab.round(4))
c3_zoom = VIDEO_MARGIN * max(m3["depth"], 0.5 * m3["rim_diameter"])
c3_video, c3_frames = render_video(c3_name, s3, ["#9c9c9c", "#e05f4f"], ["beryllium", "silicate impactor (fused silica)"], c3_zoom)
print(f"[crater video] {c3_video} bytes={c3_video.stat().st_size}", flush=True)
display(Video(str(c3_video), embed=True, width=900))

# %% [markdown]
# ### 6.3 C3 Views
# Show the height map, the profile, the depth growth with the boundary return marked, and the crater edge and rim-crest radii against azimuth.

# %%
# Draw the C3 views.
print(f"[crater figure] C3 views; boundary return at {s3['t_return']:.3e}s, run end {s3['t_end']:.3e}s", flush=True)
fig = plt.figure(figsize=(13, 10))
ext3 = m3["extent"] * 1e3
ax_map = fig.add_subplot(2, 2, 1)
im = ax_map.imshow(m3["hmap"].T * 1e6, origin="lower", extent=(-ext3, ext3, -ext3, ext3), cmap="viridis")
fig.colorbar(im, ax=ax_map, label="surface displacement um")
ax_map.set_title("C3-energy crater displacement map (mm)")
ax_prof = fig.add_subplot(2, 2, 2)
ax_prof.plot(m3["r"] * 1e3, m3["profile"] * 1e6, color="#76b900")
ax_prof.axhline(0, color="black", lw=0.6)
ax_prof.set_xlabel("radius mm")
ax_prof.set_ylabel("mean displacement um")
ax_prof.set_title("radial profile")
ax_grow = fig.add_subplot(2, 2, 3)
ax_grow.plot(m3["growth"].time_s * 1e6, m3["growth"].depth * 1e3, "o-", ms=3, color="#76b900")
ax_grow.axvline((s3["t_contact"] + s3["t_return"]) * 1e6, color="#3a3a3a", lw=0.6, ls=":")
ax_grow.set_xlabel("time us (dotted: boundary release returns)")
ax_grow.set_ylabel("crater depth mm")
ax_edge = fig.add_subplot(2, 2, 4, projection="polar")
ring3 = np.r_[m3["edge_theta"], m3["edge_theta"][:1]]
ax_edge.plot(ring3, np.r_[m3["edge_r"], m3["edge_r"][:1]] * 1e3, color="#76b900", label=f"edge: four-fold {m3['edge_h4']:.3f} (floor {m3['edge_fourfold_floor']:.3f})")
ax_edge.plot(ring3, np.r_[m3["crest_r"], m3["crest_r"][:1]] * 1e3, color="#76b900", ls="--", lw=0.8, label=f"rim crest: four-fold {m3['crest_h4']:.3f}")
ax_edge.set_title("crater edge and rim crest radius mm against azimuth")
ax_edge.legend(fontsize=7, loc="lower left", bbox_to_anchor=(-0.15, -0.25))
fig.tight_layout()
fig.savefig(FIGURES / "c3_crater_views.png", dpi=110)
(FIGURES / "c3_crater_views.sidecar.json").write_text(c3_tab.to_json(orient="records", indent=2))
print(f"[crater figure] saved {FIGURES / 'c3_crater_views.png'} with sidecar", flush=True)
plt.show()

# %% [markdown]
# ### 6.4 C3 Cross-Section & Flight Wavefront Map
# Show the last C3 video frame and the JDox wavefront-sensing image of the C3 damage at full size.

# %%
# Show the final C3 cross-section frame and the flight wavefront reference.
final_c3_frame = sorted(c3_frames.glob("*.png"))[-1]
jdox_c3 = SOURCES_ATTEMPT / "outputs/reference_images/jdox_maz__c3_wavefront.png"
print(f"[crater figure] final C3 cross-section {final_c3_frame}; flight reference {jdox_c3}", flush=True)
display(Image(filename=str(final_c3_frame)))
display(Image(filename=str(jdox_c3)))

# %% [markdown]
# ### 6.5 Plastic Strain Sections
# Show a slice through the impact axis of the last dump of the finest test run and of the C3 run, coloured by the accumulated equivalent plastic strain of the beryllium that sets its Steinberg yield.

# %%
# Draw the plastic strain sections.
print("[crater figure] plastic strain sections of the finest test run and the C3 run", flush=True)
fig, axes = plt.subplots(1, 2, figsize=(14, 5.5))
for axis, (name, meas, zoom, unit, scale) in zip(axes, ((finest, test_meas[finest], test_zoom, "um", 1e6), (c3_name, m3, c3_zoom, "mm", 1e3)), strict=True):
    d = meas["d1"]
    sel = (np.abs(d["x"][:, 1]) < 0.6 * meas["cell"]) & (d["material_type"] == 0)
    print(f"[crater figure] {name}: {int(sel.sum())} Be particles in the slice, plastic strain max {d['total_plastic_strain'][sel].max():.2f}, colour clip {STRAIN_CLIP}", flush=True)
    sca = axis.scatter(d["x"][sel, 0] * scale, d["x"][sel, 2] * scale, s=1.5, c=np.clip(d["total_plastic_strain"][sel], 0, STRAIN_CLIP), cmap="magma", linewidths=0)
    fig.colorbar(sca, ax=axis, label=f"equivalent plastic strain (clipped at {STRAIN_CLIP:g})")
    axis.set_xlim(-zoom * scale, zoom * scale)
    axis.set_ylim(-zoom * scale, 0.6 * zoom * scale)
    axis.set_aspect("equal")
    axis.set_xlabel(f"x {unit}")
    axis.set_ylabel(f"z {unit}")
    axis.set_title(f"{name}: Be plastic strain p99 {meas['plastic_strain_p99']:.2f}")
fig.tight_layout()
fig.savefig(FIGURES / "plastic_strain.png", dpi=110)
(FIGURES / "plastic_strain.sidecar.json").write_text(json.dumps({n: {"plastic_strain_p99": mm["plastic_strain_p99"], "be_tension_min_gpa": mm["be_tension_min_gpa"]} for n, mm in ((finest, test_meas[finest]), (c3_name, m3))}, indent=2))
print(f"[crater figure] saved {FIGURES / 'plastic_strain.png'} with sidecar", flush=True)
plt.show()

# %% [markdown]
# ### 6.6 Shape Convergence Ladder
# Measure every C3 run over its dumps, so the bowl diameter, rim diameter and rim height are compared across impactor resolution and domain radius as well as the depth.

# %%
# Measure the other C3 runs and tabulate the shape metrics of the ladder.
C3_HEAVY = ("x0", "x1", "mat", "d1", "mask", "mask0", "hmap")  # per-particle arrays only the reference run keeps for its figures
c3_meas = {c3_name: m3}
for name in tqdm([n for n in c3_runs if n != c3_name], desc="c3 ladder measure"):
    c3_meas[name] = {k: v for k, v in measure(name, c3_runs[name]["scenario"], [], 6.0).items() if k not in C3_HEAVY}
c3_ladder = pd.DataFrame([{"run": n, "across": c3_runs[n]["scenario"]["diameter"] / c3_runs[n]["scenario"]["dx"], "radius_mm": c3_runs[n]["scenario"]["radius"] * 1e3,
                           "t_end_s": c3_runs[n]["scenario"]["t_end"], "particles": c3_runs[n]["record"]["particles"], **{m: mm[m] for m in sc.SHAPE_METRICS}} for n, mm in c3_meas.items()])
c3_ladder.to_csv(TABLES / "c3_convergence.csv", index=False)
pd.concat([mm["growth"].assign(run=n) for n, mm in c3_meas.items()]).to_csv(TABLES / "c3_ladder_growth.csv", index=False)
print(f"[crater c3 ladder] {len(c3_ladder)} runs {c3_ladder.run.tolist()} written to {TABLES / 'c3_convergence.csv'} and {TABLES / 'c3_ladder_growth.csv'}", flush=True)
display(c3_ladder.round(6))

# %% [markdown]
# #### 6.6.1 Shape Growth Figure
# Plot depth, bowl diameter, rim diameter and rim height against time for every C3 run, with each run's boundary return marked.

# %%
# Draw the C3 shape growth of the ladder.
print(f"[crater figure] C3 shape growth over {len(c3_meas)} runs", flush=True)
fig, axes = plt.subplots(1, len(sc.SHAPE_METRICS), figsize=(18, 4.2))
for axis, metric in zip(axes, sc.SHAPE_METRICS, strict=True):
    for name, mm in c3_meas.items():
        line, = axis.plot(mm["growth"].time_s * 1e6, mm["growth"][metric] * 1e3, "o-", ms=2, label=name)
        axis.axvline((c3_runs[name]["scenario"]["t_contact"] + c3_runs[name]["scenario"]["t_return"]) * 1e6, color=line.get_color(), lw=0.6, ls=":")
    axis.set_xlabel("time us (dotted: boundary release returns)")
    axis.set_ylabel(f"{metric} mm")
axes[0].legend(fontsize=7)
fig.tight_layout()
fig.savefig(FIGURES / "c3_shape_convergence.png", dpi=110)
(FIGURES / "c3_shape_convergence.sidecar.json").write_text(c3_ladder.to_json(orient="records", indent=2))
print(f"[crater figure] saved {FIGURES / 'c3_shape_convergence.png'} with sidecar", flush=True)
plt.show()

# %% [markdown]
# ## 7. Pressure-Term Bracket
# Repeat the 35 nm test case and the C3 case with Steinberg's pressure hardening term, applying the unitless printed derivative per Mbar, the only unit that keeps the shear-modulus law physical, and compare the craters.

# %%
# Run the pressure-term bracket and compare it with the runs without it.
bracket_names = [n for n in (os.environ.get("DT_SPH_BRACKET_TEST", "test_dx35nm"), os.environ.get("DT_SPH_BRACKET_C3", next(iter(c3_runs)))) if n in {**test_runs, **c3_runs}]
bracket = {}
for name in tqdm(bracket_names, desc="pressure bracket"):
    s = {**test_runs, **c3_runs}[name]["scenario"]
    print(f"[crater bracket] {name}_p: pressure coefficient {pressure_coeff:.3e} per Pa on the same particles as {name}", flush=True)
    bracket[name] = case(s, pressure=pressure_coeff, suffix="_p")
rows = []
for name in bracket_names:
    s = {**test_runs, **c3_runs}[name]["scenario"]
    base = test_meas.get(name) if name in test_meas else c3_meas[name]
    mp = measure(name + "_p", s, [1, 2] if s["kind"] == "test" else [], 3.0 if s["kind"] == "test" else 6.0)
    print(f"[crater bracket] {name}: depth {base['depth'] * 1e9:.0f} to {mp['depth'] * 1e9:.0f} nm, level diameter {base['diameter_at_level'] * 1e9:.0f} to {mp['diameter_at_level'] * 1e9:.0f} nm with the pressure term", flush=True)
    for label, mm in (("without", base), ("with", mp)):
        row = {"case": name, "pressure_term": label, "depth_nm": mm["depth"] * 1e9, "diameter_nm": mm["diameter_at_level"] * 1e9, "rim_diameter_nm": mm["rim_diameter"] * 1e9, "late_depth_growth": mm["depth_growth_last_frac"]}
        if s["kind"] == "c3":
            row["wfe_rms_nm"] = sc.segment_wfe_rms(mm["hmap"] - mm["far_field_level"], mm["cell"], flight["segment_area_m2"]) * 1e9
        else:
            row["coating_moved_d_nm"] = mm["coating_d"] * 1e9
        rows.append(row)
bracket_tab = pd.DataFrame(rows)
bracket_tab.to_csv(TABLES / "pressure_bracket.csv", index=False)
print(f"[crater bracket] pressure coefficient {pressure_coeff:.3e} per Pa; cases {bracket_names}", flush=True)
display(bracket_tab.round(2))

# %% [markdown]
# ### 7.1 Bracket Figure
# Plot depth and diameter with and without the pressure term for each bracketed case.

# %%
# Draw the pressure bracket.
print(f"[crater figure] pressure bracket for {len(bracket_names)} cases", flush=True)
figure, axes = plt.subplots(1, max(len(bracket_names), 1), figsize=(6 * max(len(bracket_names), 1), 4.5), squeeze=False)
for axis, name in zip(axes[0], bracket_names, strict=False):
    sub = bracket_tab[bracket_tab.case == name]
    print(f"[crater figure] {name}: {sub[['pressure_term', 'depth_nm', 'diameter_nm']].round(0).to_dict(orient='records')}", flush=True)
    xs = np.arange(2)
    axis.bar(xs - 0.2, sub.depth_nm, width=0.4, label="depth", color="#76b900")
    axis.bar(xs + 0.2, sub.diameter_nm, width=0.4, label="diameter at level", color="#3a3a3a")
    axis.set_xticks(xs, sub.pressure_term)
    axis.set_ylabel("nm")
    axis.set_title(f"{name}: pressure term")
    axis.legend(fontsize=7)
figure.tight_layout()
figure.savefig(FIGURES / "pressure_bracket.png", dpi=110)
(FIGURES / "pressure_bracket.sidecar.json").write_text(bracket_tab.to_json(orient="records", indent=2))
print(f"[crater figure] saved {FIGURES / 'pressure_bracket.png'} with sidecar", flush=True)
plt.show()

# %% [markdown]
# ## 8. Cost, Gates & Summary
# Record the GPU cost of every run, tabulate the harmonics, evaluate the gates, list the gaps, and close the compute record.

# %% [markdown]
# ### 8.1 GPU Cost
# Particles, steps, wall time and particle-steps per second of every run.

# %%
# Tabulate the GPU cost per run.
records = [planar, settle["record"], *[r["record"] for r in test_runs.values()], restart_run["record"], *[r["record"] for r in c3_runs.values()], *[r["record"] for r in bracket.values()]]
cost = pd.DataFrame(records)
# a resumed case sums its segments, a segment cut off by its job counting to its output's last write
cost["elapsed_s"] = [sc.case_wall_s(RUNS / r["name"], r) for r in records]
cost["steps"] = cost.steps_accepted + cost.steps_rejected
cost["particle_steps_per_s"] = cost.particles * cost.steps / cost.elapsed_s
cost.to_csv(TABLES / "gpu_cost.csv", index=False)
beats = pd.DataFrame(heartbeat_rows)
beats.to_csv(TABLES / "heartbeats.csv", index=False)
print(f"[crater cost] runs={len(cost)} total GPU wall {cost.elapsed_s.sum() / 3600:.2f} h; heartbeats={len(beats)}", flush=True)
display(cost[["name", "particles", "steps", "elapsed_s", "particle_steps_per_s", "energy_drift", "energy_extreme", "job"]].round(4))

# %% [markdown]
# ### 8.2 Harmonics
# Tabulate the azimuthal harmonics of the crater edge and rim crest of every measured run.

# %%
# Tabulate the harmonics.
all_meas = {**test_meas, **c3_meas}
harm = pd.DataFrame([{"run": n, "feature": f, **{f"h{k}": mm[f"{f}_h{k}"] for k in HARMONICS}} for n, mm in all_meas.items() for f in ("edge", "crest")])
harm.to_csv(TABLES / "harmonics.csv", index=False)
print(f"[crater harmonics] {len(harm)} rows over orders {HARMONICS}", flush=True)
display(harm.round(4))

# %% [markdown]
# ### 8.3 Gates
# Planar state and energy as in CP1, the settled target, the smoothing lengths, the rim symmetry, the time convergence of the finest test crater, the agreement of the two finest spacings within the laboratory spread, the restart continuity within a share of that spread, and for every C3 run the late change of depth, bowl diameter, rim diameter and rim height, with the change of each between neighbouring impactor resolutions at one domain radius and between neighbouring domain radii at one resolution.

# %%
# Evaluate the gates.
TOL = {k: float(os.environ.get(f"DT_GATE_PLANAR_{k.upper()}_TOL", v)) for k, v in (("sigma", os.environ.get("DT_GATE_PLANAR_P_TOL", "0.02")), ("up", "0.02"), ("rho", "0.01"), ("e", "0.10"))}
ENERGY_TOL = float(os.environ.get("DT_GATE_ENERGY_TOL", "0.01"))
SETTLE_SPEED_FRAC = float(os.environ.get("DT_GATE_SETTLE_SPEED_FRAC", "1e-4"))
SETTLE_P_FRAC = float(os.environ.get("DT_GATE_SETTLE_P_FRAC", "0.01"))
SML_TOL = float(os.environ.get("DT_GATE_SML_TOL", "0.01"))  # the dumps hold h after the last integration stage; the next right-hand side resets it to the file value
FOURFOLD_RATIO = float(os.environ.get("DT_GATE_FOURFOLD_RATIO", "2"))
LATE_GROWTH = float(os.environ.get("DT_GATE_LATE_GROWTH", "0.01"))
RESOLUTION_FRAC = float(os.environ.get("DT_GATE_RESOLUTION_FRAC", str(lab["damage_um"][1] / lab["damage_um"][0])))
RESTART_SHARE = float(os.environ.get("DT_GATE_RESTART_SHARE", "0.1"))  # a restart may move a gated crater metric by this share of the resolution tolerance, so it cannot decide that gate
last = planar_tab.iloc[-1]
gate_rows = [{"gate": f"planar {k} vs Rankine-Hugoniot", "value": abs(last[f"{k}_rel"]), "tolerance": TOL[k]} for k in TOL]
gate_rows += [{"gate": f"{r['name']} energy conservation (extreme)", "value": r["energy_extreme"], "tolerance": ENERGY_TOL} for r in records if r["name"] != settle["record"]["name"]]
gate_rows += [{"gate": "settled rms speed over impact speed", "value": settle_tab.speed_rms_ms.iloc[0] / settle_tab.impact_speed_ms.iloc[0], "tolerance": SETTLE_SPEED_FRAC},
              {"gate": "settled rms pressure over Y0", "value": settle_tab.p_rms_pa.iloc[0] / settle_tab.y0_pa.iloc[0], "tolerance": SETTLE_P_FRAC}]
gate_rows += [{"gate": f"{n} smoothing-length drift", "value": mm["sml_drift_max"], "tolerance": SML_TOL} for n, mm in all_meas.items()]
gate_rows += [{"gate": f"{n} rim-crest four-fold over orders 3, 5, 6, 7", "value": mm["crest_fourfold_ratio"], "tolerance": FOURFOLD_RATIO} for n, mm in all_meas.items()]
gate_rows += [{"gate": f"{finest} depth change over the last three dumps", "value": abs(test_meas[finest]["depth_growth_last_frac"]), "tolerance": LATE_GROWTH}]
by_dx = sorted(test_meas, key=lambda n: test_runs[n]["scenario"]["dx"])
if len(by_dx) > 1:
    fine, next_fine = test_meas[by_dx[0]], test_meas[by_dx[1]]
    gate_rows += [{"gate": f"{by_dx[1]} to {by_dx[0]} {k} change", "value": abs(fine[k] / next_fine[k] - 1), "tolerance": RESOLUTION_FRAC} for k in ("depth", "diameter_at_level", "coating_d")]
SHAPE_GATES = sc.shape_gate_knobs(LATE_GROWTH, RESOLUTION_FRAC)
shape_gates = sc.shape_convergence_gates({n: mm for n, mm in c3_meas.items()}, {n: mm["growth"] for n, mm in c3_meas.items()}, {n: c3_runs[n]["scenario"] for n in c3_meas}, SHAPE_GATES)
gate_rows += shape_gates[["gate", "value", "tolerance"]].to_dict(orient="records")
print(f"[crater gates] C3 shape: {len(shape_gates)} rows over {list(sc.SHAPE_METRICS)}; late window {SHAPE_GATES['late_dumps']} dumps; tolerances late {SHAPE_GATES['late']} resolution {SHAPE_GATES['resolution']}", flush=True)
gate_rows += [{"gate": f"restart {r.metric} change", "value": abs(r.rel_change), "tolerance": RESTART_SHARE * RESOLUTION_FRAC} for r in restart_tab.itertuples() if r.metric in ("depth", "diameter_at_level", "coating_d")]
gates = pd.DataFrame(gate_rows)
gates["pass"] = gates.value <= gates.tolerance
gates.to_csv(TABLES / "gates.csv", index=False)
print(f"[crater gates] passed {int(gates['pass'].sum())} of {len(gates)}", flush=True)
display(gates.round(5))

# %% [markdown]
# ### 8.4 Gaps
# Name what these runs still do not represent, with the measured values that bound them.

# %%
# Record the gaps.
print("[crater gaps] recording what the rerun does not represent", flush=True)
gaps = pd.DataFrame([
    {"item": "tension in the coating and projectile", "finding": f"beryllium is cut at the {steinberg['spall_rs_gpa']:.2f} GPa mean Romanchenko-Stepanov spall strength of OSTI 1129991, and the strengthless latex carries no tension; "
     f"gold and oxide have no sourced spall strength and reach {min(m['d1']['p_min'][m['mat'] == 1].min() for m in test_meas.values()) / 1e9:.1f} and {min(m['d1']['p_min'][m['mat'] == 2].min() for m in test_meas.values()) / 1e9:.1f} GPa",
     "consequence": "the oxide tension curve is read against its swept threshold as in CP1; gold and oxide spall strengths are sourced before the coating-loss calibration"},
    {"item": "fracture", "finding": "beryllium at its cutoff keeps carrying that tension instead of opening voids, and keeps its deviatoric strength",
     "consequence": "spall separation and damaged strength need a fracture model calibrated on the same spall tests"},
    {"item": "thermal softening and melt", "finding": f"the Steinberg temperature term and melt law (Tm0 {steinberg['tm0_k']:.0f} K, gamma0 {steinberg['gamma0']}) need a temperature the Mie-Grueneisen tables do not carry",
     "consequence": "strength near the impact point is overstated; a thermal model with sourced heat capacity comes before the crater ladder"},
    {"item": "pressure-term unit", "finding": f"OSTI 1129991 prints dG/dP over G0 as {steinberg['gp_over_g0_printed']} without a unit; the bracket reads it per Mbar",
     "consequence": "the production runs omit the term; the bracket bounds its effect"},
    {"item": "impact angle and speed", "finding": "normal incidence; the latex speed is the middle of the reported 11.5 to 12.5 km/s; the C3 speed is the 20 km/s the stray-light paper assumes",
     "consequence": "angle and speed ladders follow, with MEM 3 speeds once the owner runs MEM"},
    {"item": "C3 target", "finding": "a beryllium half-space at room-temperature strength; no facesheet, ribs or cryogenic strength", "consequence": "plate bending and rear-face effects are not in this run"}])
gaps.to_csv(TABLES / "gaps.csv", index=False)
display(gaps)
print(f"[crater gaps] items={len(gaps)} table={TABLES / 'gaps.csv'}", flush=True)

# %% [markdown]
# ### 8.5 Compute Usage & Summary
# Plot CPU, memory, device utilization, device memory, disk and network over the run, shaded by phase, and print the summary.

# %%
# Stop the sampler, draw the compute figure and write the run summary.
print("[crater compute] stopping the sampler and drawing the compute figure", flush=True)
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
summary = {"runs": [r["name"] for r in records], "gates_passed": int(gates["pass"].sum()), "gates": len(gates), "test": test_tab.to_dict(orient="records"), "c3": c3_tab.to_dict(orient="records"),
           "c3_wfe_nm": float(c3_tab.wfe_rms_nm.iloc[0]), "c3_local_nm": flight["c3_local_nm"], "steinberg": {k: v for k, v in steinberg.items() if k != "spall_tests"}, "videos": [str(test_video), str(c3_video)],
           "elapsed_s": round(time.perf_counter() - started, 1), "attempt": str(ATTEMPT_ROOT)}
(OUTPUT_ROOT / "run_summary.json").write_text(json.dumps(summary, indent=2, default=float))
print(f"[sph_crater_cp1b done] runs={summary['runs']} gates={summary['gates_passed']}/{summary['gates']} c3_wfe={summary['c3_wfe_nm']:.1f} nm elapsed={summary['elapsed_s']}s", flush=True)
plt.show()
