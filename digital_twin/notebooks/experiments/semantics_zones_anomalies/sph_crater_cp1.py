# %% [markdown]
# # 1. SPH Crater Checkpoint
# Run the first two hydrocode impacts of fault pack v2 on the GPU with miluphcuda and the gated material models: one at the Heaney et al. laboratory condition (0.75 um latex at 11.5 to 12.5 km/s into the oxide, gold and beryllium mirror stack) and one at the energy the JWST team's own hydrocode work gives for the May 2022 C3 strike. A planar beryllium impact first checks that the solver reproduces the measured Hugoniot.
#
# ## Contents
# - [1. SPH Crater Checkpoint](#1-sph-crater-checkpoint)
# - [2. Setup & Parameters](#2-setup--parameters)
# - [3. Inputs & Scenarios](#3-inputs--scenarios)
# - [4. Solver Verification](#4-solver-verification)
# - [5. Test-Condition Impact](#5-test-condition-impact)
# - [6. C3-Energy Impact](#6-c3-energy-impact)
# - [7. Cost, Gates & Summary](#7-cost-gates--summary)
#
# **Goal:** show the owner, before any ladder, what one real crater run looks like and how it compares with the laboratory and flight evidence.
# **Deliverables:** cross-section videos, final cross-sections, height maps, an exposed-material top view beside the laboratory SEM image, crater and coating metrics against Heaney et al., the C3 wavefront error against Rigby et al., a beryllium strength bracket, energy conservation, and GPU cost per run.
# **Acceptance:** the planar shock state matches the LASL Hugoniot, every run conserves energy, and every comparison is stated with its own numbers whether or not it agrees.

# %% [markdown]
# ## 2. Setup & Parameters
# Load the libraries, read the knobs, assert the scheduled GPU and start the compute sampler.

# %% [markdown]
# ### 2.1 Imports
# Load the file, table, plotting and GPU APIs this notebook uses.

# %%
# Load the libraries this experiment uses, each with its role.
import ast  # fact values stored as Python lists
import json  # run records and sidecars
import os  # documented knobs
import subprocess  # ffmpeg and the solver
import sys  # interpreter version
import time  # elapsed time
from pathlib import Path  # artifact paths

import cupy as cp  # surface maps and profiles on the allocated GPU
import matplotlib.pyplot as plt  # frames, maps and comparisons
import numpy as np  # host arrays
import pandas as pd  # run tables
import psutil  # host resources
from IPython.display import Image, Video, display  # tables, frames and videos in the executed notebook
from tqdm.auto import tqdm  # loop progress

import dtlib  # locate the package
from dtlib import damage_sources as ds  # source text and fact matching
from dtlib import sph_crater as sc  # particle setup, runs and crater measurement
from dtlib import telemetry  # background compute sampler

print(f"[crater imports] python={sys.version.split()[0]} numpy={np.__version__} pandas={pd.__version__} cupy={cp.__version__}", flush=True)
print(f"[crater imports] sph_crater={sc.__file__} h5_python={sc.H5_PYTHON} stall_s={sc.STALL_S} poll_s={sc.POLL_S}", flush=True)

# %% [markdown]
# ### 2.2 Parameters
# Every knob is read from the environment with its documented default; the material and source attempts are the gated CP0 and materials runs.

# %%
# Resolve the parameters and the output tree.
PACKAGE_ROOT = Path(dtlib.__file__).resolve().parents[2]
RUN_MODE = os.environ.get("DT_RUN_MODE", "full")
SEED = int(os.environ.get("DT_SEED", "50"))
ATTEMPT_ROOT = Path(os.environ["DT_ATTEMPT_ROOT"])
MATERIALS_ATTEMPT = Path(os.environ["DT_SPH_MATERIALS_ATTEMPT"])
SOURCES_ATTEMPT = Path(os.environ["DT_DAMAGE_SOURCES_ATTEMPT"])
BINARY = Path(os.environ.get("DT_MILUPH_BINARY", f"/data/scratch/{os.environ['USER']}/g1_24_fault_pack_v2/codes/miluphcuda-build/crater/build/miluphcuda"))
CONVERTER = PACKAGE_ROOT / "tools/miluph_h5_to_npz.py"
POLL_S = float(os.environ.get("DT_SOURCES_POLL_S", "5"))
EXPECTED_GPUS = int(os.environ.get("DT_EXPECTED_GPUS", "1"))
SML_FACTOR = float(os.environ.get("DT_SPH_SML_FACTOR", "2.8"))  # smoothing length over spacing, as the upstream nakamura case
RK_PRECISION = os.environ.get("DT_SPH_RK_PRECISION", "1e-1")  # D-apmc5 precision comparison: 1e-1 matches 1e-2 and 1e-3 on the 50 nm latex case
DUMPS = int(os.environ.get("DT_SPH_DUMPS", "20"))
EJECTA_FRAC = float(os.environ.get("DT_SPH_EJECTA_SPEED_FRAC", "0.02"))
TEST_DX_NM = [float(v) for v in os.environ.get("DT_SPH_TEST_DX_NM", "50,35" if RUN_MODE == "full" else "50").split(",")]
TEST_RADIUS_UM = float(os.environ.get("DT_SPH_TEST_RADIUS_UM", "4.0"))
C3_DX_UM = float(os.environ.get("DT_SPH_C3_DX_UM", "40" if RUN_MODE == "full" else "120"))
C3_RADIUS_MM = float(os.environ.get("DT_SPH_C3_RADIUS_MM", "5.0"))
C3_SPEED_KMS = float(os.environ.get("DT_SPH_C3_SPEED_KMS", "20"))
END_FRAC = float(os.environ.get("DT_SPH_END_FRAC_RETURN", "1.0" if RUN_MODE == "full" else "0.3"))
PLANAR_DX_NM = float(os.environ.get("DT_SPH_PLANAR_DX_NM", "50"))
PLANAR_SPEED_KMS = float(os.environ.get("DT_SPH_PLANAR_SPEED_KMS", "2"))
THRESHOLDS_GPA = np.logspace(np.log10(float(os.environ.get("DT_SPH_TENSION_MIN_GPA", "0.05"))), np.log10(float(os.environ.get("DT_SPH_TENSION_MAX_GPA", "10"))), int(os.environ.get("DT_SPH_TENSION_POINTS", "25")))
VIDEO_FPS = int(os.environ.get("DT_SPH_VIDEO_FPS", "4"))
VIDEO_MARGIN = float(os.environ.get("DT_SPH_VIDEO_MARGIN", "1.3"))  # frame half-width over the larger of the final crater depth and rim radius
EDGE_RAYS = int(os.environ.get("DT_CRATER_EDGE_RAYS", "72"))  # rays from the impact point for the edge and rim-crest radii
EDGE_FRAC = float(os.environ.get("DT_CRATER_EDGE_DEPTH_FRAC", "0.1"))  # the edge is where a ray rises to the far-field level less this fraction of the depth
EDGE_STEP_FRAC = float(os.environ.get("DT_CRATER_EDGE_STEP_FRAC", "0.25"))  # ray sample spacing over the map cell
OUTPUT_ROOT = ATTEMPT_ROOT / "outputs"
RUNS, TABLES, FIGURES, MEDIA = (OUTPUT_ROOT / name for name in ("runs", "tables", "figures", "media"))
for folder in tqdm((RUNS, TABLES, FIGURES, MEDIA), desc="folders"):
    folder.mkdir(parents=True, exist_ok=True)
started = time.perf_counter()
np.random.seed(SEED)
print(f"[crater params] run_mode={RUN_MODE} attempt={ATTEMPT_ROOT} materials={MATERIALS_ATTEMPT.name} sources={SOURCES_ATTEMPT.name}", flush=True)
print(f"[crater params] binary={BINARY} sml_factor={SML_FACTOR} rk_precision={RK_PRECISION} dumps={DUMPS} test_dx_nm={TEST_DX_NM} c3_dx_um={C3_DX_UM} end_frac={END_FRAC}", flush=True)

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
# Load the gated materials, read the laboratory and flight values from the CP0 sources, and derive each scenario's geometry and timing.

# %% [markdown]
# ### 3.1 Materials & Solver Build
# Load the materials record, verify every table against its recorded digest, and record the solver build.

# %%
# Load the materials and verify the tables.
materials = json.loads((MATERIALS_ATTEMPT / "outputs/materials.json").read_text())
for mid, m in tqdm(materials.items(), desc="tables"):
    digest = ds.sha256_file(m["eos_table"])
    if digest != m["eos_sha256"]:
        raise RuntimeError(f"{mid} table digest {digest[:12]} differs from the record {m['eos_sha256'][:12]}")
gates_m = pd.read_csv(MATERIALS_ATTEMPT / "outputs/tables/gates.csv")
build_log = BINARY.parent.parent / "build.log"
print(f"[crater materials] {list(materials)} tables verified; materials gates passed {int(gates_m['pass'].sum())} of {len(gates_m)}", flush=True)
print(f"[crater build] binary sha256={ds.sha256_file(BINARY)[:16]} variant={(BINARY.parent.parent / 'variant.defines').read_text().count(chr(10))} lines build_log={build_log}", flush=True)

# %% [markdown]
# ### 3.2 Laboratory & Flight Values
# Read the Heaney et al. laboratory condition and results, the C3 wavefront record and energy, and the segment size from the sources the earlier attempts fetched.

# %%
# Read every comparison value from its own document.
facts0 = pd.read_csv(SOURCES_ATTEMPT / "outputs/tables/facts.csv")
facts1 = pd.read_csv(MATERIALS_ATTEMPT / "outputs/tables/facts.csv")


def fact(table, source_id, fact_id):
    """Numeric values of one matched fact."""
    return [ds.number(v) for v in ast.literal_eval(table[(table.source_id == source_id) & (table.fact == fact_id)]["values"].iloc[0])]


def read_new(source_id, pattern):
    """Numeric groups of a pattern matched in a CP0 raw source, with page."""
    pages = ds.document_pages(SOURCES_ATTEMPT / f"outputs/raw/{source_id}.pdf", "pdf")
    hit = ds.find_fact(pages, pattern, [])
    return [ds.number(v) for v in hit["groups"]], hit["page"]


lab = {"latex_diameter_um": fact(facts0, "heaney_2010", "latex_grain_um")[0], "latex_speed_kms": fact(facts0, "heaney_2010", "latex_speed_kms"), "latex_density_gcc": fact(facts0, "heaney_2010", "latex_density")[0],
       "damage_um": fact(facts0, "heaney_2010", "latex_damage_um"), "craters": fact(facts0, "heaney_2010", "latex_count")[0], "oxide_nm": fact(facts0, "heaney_2010", "oxide_nm")[0], "gold_nm": fact(facts0, "heaney_2010", "gold_nm")[0]}
c3_corrected, c3_page = read_new("rigby_2023", r"reduced this error to (\d+) nm")
c3_energy, c3_epage = read_new("moorhead_2023", r"Hydrocode simulations of the impact suggest an energy around (\d+) J")
flight = {"c3_wfe_nm": fact(facts0, "rigby_2023", "c3_wfe_nm"), "c3_corrected_nm": c3_corrected[0], "c3_energy_j": c3_energy[0], "c3_energy_range_j": fact(facts0, "stray_light_2025", "c3_energy_j"),
          "segment_flat_m": fact(facts1, "nasa_webb_mirrors", "segment_flat_m")[0]}
flight["c3_local_nm"] = float(np.sqrt(flight["c3_corrected_nm"] ** 2 - flight["c3_wfe_nm"][0] ** 2))
flight["segment_area_m2"] = float(np.sqrt(3) / 2 * flight["segment_flat_m"] ** 2)
PROFILE = sc.crater_profile(SOURCES_ATTEMPT, MATERIALS_ATTEMPT)  # the lattice cases take their materials and layers from the target's damage profile
print(f"[crater profile] target={PROFILE['target']} test materials={PROFILE['test_materials']} layers={PROFILE['test_layers']} flight materials={PROFILE['flight_materials']}", flush=True)
print(f"[crater facts] lab: latex {lab['latex_diameter_um']} um at {lab['latex_speed_kms']} km/s, damage {lab['damage_um']} um over {lab['craters']:.0f} craters, oxide {lab['oxide_nm']} nm, gold {lab['gold_nm']} nm", flush=True)
print(f"[crater facts] flight: C3 {flight['c3_wfe_nm']} nm rms, corrected to {flight['c3_corrected_nm']} nm (rigby page {c3_page}); local part {flight['c3_local_nm']:.0f} nm; energy {flight['c3_energy_j']} J (moorhead page {c3_epage}); segment {flight['segment_area_m2']:.3f} m2", flush=True)

# %% [markdown]
# ### 3.3 Scenarios
# Derive projectile mass and size, the domain, the time the first boundary release returns to the impact point, and the end time of each run.

# %%
# Build the scenario table.
be = materials["beryllium"]
c_long_be = float(np.sqrt((be["bulk_pa"] + 4 / 3 * be["shear_pa"]) / be["rho0_kgm3"]))
scenarios = []
for dx_nm in tqdm(TEST_DX_NM, desc="test scenarios"):
    dx, radius = dx_nm * 1e-9, TEST_RADIUS_UM * 1e-6
    v = np.mean(lab["latex_speed_kms"]) * 1e3
    gap = (SML_FACTOR + 1) * dx
    t_return = 2 * radius / c_long_be
    scenarios.append({"name": f"test_dx{dx_nm:g}nm", "kind": "test", "dx": dx, "radius": radius, "speed": v, "projectile": "styrolux", "diameter": lab["latex_diameter_um"] * 1e-6,
                      "mass": materials["styrolux"]["rho0_kgm3"] * np.pi / 6 * (lab["latex_diameter_um"] * 1e-6) ** 3, "gap": gap, "t_contact": gap / v, "t_return": t_return, "t_end": gap / v + END_FRAC * t_return})
dx, radius, v = C3_DX_UM * 1e-6, C3_RADIUS_MM * 1e-3, C3_SPEED_KMS * 1e3
c3_mass = 2 * flight["c3_energy_j"] / v**2
c3_d = (6 * c3_mass / (np.pi * materials["fused_silica"]["rho0_kgm3"])) ** (1 / 3)
scenarios.append({"name": f"c3_dx{C3_DX_UM:g}um", "kind": "c3", "dx": dx, "radius": radius, "speed": v, "projectile": "fused_silica", "diameter": c3_d, "mass": c3_mass, "gap": (SML_FACTOR + 1) * dx,
                  "t_contact": (SML_FACTOR + 1) * dx / v, "t_return": 2 * radius / c_long_be, "t_end": (SML_FACTOR + 1) * dx / v + END_FRAC * 2 * radius / c_long_be})
scen = pd.DataFrame(scenarios)
scen["energy_j"] = 0.5 * scen.mass * scen.speed**2
scen.to_csv(TABLES / "scenarios.csv", index=False)
print(f"[crater scenarios] Be longitudinal speed {c_long_be:.0f} m/s; latex mass {scen.mass.iloc[0]:.3e} kg vs Heaney's stated 0.24e-15 kg; C3 impactor {c3_mass * 1e9:.1f} ug, {c3_d * 1e3:.3f} mm", flush=True)
display(scen)

# %% [markdown]
# ### 3.4 Run Supervisor
# One function builds a run directory, writes the particles and the material file, runs the solver with heartbeats on a stall window, and records the result; a finished run is a cache hit.

# %%
# Define the run supervisor and the heartbeat log.
heartbeat_rows = []


def heartbeat(name):
    """Return a heartbeat callback that prints and stores one row per poll."""
    def log(row):
        heartbeat_rows.append({"run": name, **row})
        if row.get("stall"):
            print(f"[crater stall] {name} {row}", flush=True)
        elif len(heartbeat_rows) % 8 == 1:
            print(f"[crater heartbeat] {name} t={row['t']:.3e} dt={row['dt']:.2e} progress={row['progress']:.1%} acc={row['accepted']} rej={row['rejected']} dumps={row['dumps']} elapsed={row['elapsed_s']:.0f}s", flush=True)
    return log


def run_case(name, particles, mats, dx, t_end, record_set=None):
    """Write, run and record one solver case through the module supervisor; a finished record with identical inputs is a cache hit."""
    sampler.set_phase(name)
    print(f"[crater run] {name} particles={len(particles[0])} materials={mats} dx={dx:.3e} t_end={t_end:.3e} precision={RK_PRECISION}", flush=True)
    rec = sc.run_case(RUNS / name, particles, mats, record_set or materials, dx, t_end, SML_FACTOR, DUMPS, RK_PRECISION, BINARY, heartbeat(name))
    print(f"[crater run] {name} cache={rec['cache']} job={rec.get('job')} elapsed={rec['elapsed_s']:.0f}s dumps={rec['dumps']} energy drift={rec['energy_drift']:.2e} extreme={rec['energy_extreme']:.2e} input={rec['input_sha256'][:12]}", flush=True)
    return rec


print(f"[crater supervisor] runs under {RUNS}; solver {BINARY.name}; integrator rk2_adaptive Q={RK_PRECISION}; stall window {sc.STALL_S}s", flush=True)

# %% [markdown]
# ## 4. Solver Verification
# Fire a beryllium flyer onto a beryllium slab and compare the shocked state behind the front with the Rankine-Hugoniot state of the fitted LASL Hugoniot, before the release waves reach the sampled column.

# %% [markdown]
# ### 4.1 Planar Impact Run
# A symmetric impact at speed v gives a particle velocity of v/2 behind the shock.

# %%
# Run the planar verification case.
dxp = PLANAR_DX_NM * 1e-9
px, py, pz, flyer = sc.planar_flyer(dxp, 60 * dxp, 60 * dxp, 20 * dxp, (SML_FACTOR + 1) * dxp)
rho_be = np.full(px.shape, be["rho0_kgm3"])
vz = np.where(flyer, -PLANAR_SPEED_KMS * 1e3, 0.0)
t_planar = (SML_FACTOR + 1) * dxp / (PLANAR_SPEED_KMS * 1e3) + 0.8 * 20 * dxp / (be["hugoniot"]["c0"] * 1e3)
print(f"[crater planar] flyer {PLANAR_SPEED_KMS} km/s onto Be, spacing {dxp * 1e9:.0f} nm, gap {(SML_FACTOR + 1) * dxp * 1e9:.0f} nm, end {t_planar:.3e} s", flush=True)
planar = run_case("planar_be", (px, py, pz, vz, rho_be * dxp**3, rho_be, np.zeros(px.shape, dtype=int)), ["beryllium"], dxp, t_planar)
print(f"[crater planar] particles={planar['particles']} flyer={int(flyer.sum())} t_end={t_planar:.3e}s energy drift={planar['energy_drift']:.2e}", flush=True)

# %% [markdown]
# ### 4.2 Shocked State Against The Hugoniot
# Sample a central column behind the front in every dump and compare pressure, particle velocity, density and energy with the Rankine-Hugoniot state.

# %%
# Compare the planar shock state with Rankine-Hugoniot.
up_rh = PLANAR_SPEED_KMS / 2
us_rh = be["hugoniot"]["c0"] + be["hugoniot"]["slopes"][0] * up_rh
rh = {"p": be["rho0_kgm3"] * us_rh * up_rh * 1e6, "up": up_rh * 1e3, "rho": be["rho0_kgm3"] / (1 - up_rh / us_rh), "e": 0.5 * (up_rh * 1e3) ** 2}
rows = []
for dump in tqdm(sorted((RUNS / "planar_be").glob("impact.0*.h5"))[1:], desc="planar dumps"):
    d = sc.read_h5(dump, CONVERTER, fields=("x", "v", "rho", "e", "p", "time"))
    x = d["x"]
    col = (np.abs(x[:, 0]) < 5 * dxp) & (np.abs(x[:, 1]) < 5 * dxp) & (x[:, 2] < 0)
    shocked = col & (d["p"] > 0.5 * rh["p"])
    if shocked.sum() < 20:
        continue
    front = x[shocked, 2].min()
    band = col & (x[:, 2] < -6 * dxp) & (x[:, 2] > front + 5 * dxp)
    if band.sum() >= 20:
        rows.append({"time": float(np.ravel(d["time"])[0]), "front_um": front * 1e6, "n": int(band.sum()), "p": np.median(d["p"][band]), "up": -np.median(d["v"][band, 2]), "rho": np.median(d["rho"][band]), "e": np.median(d["e"][band])})
planar_tab = pd.DataFrame(rows)
for k in ("p", "up", "rho", "e"):
    planar_tab[f"{k}_rel"] = planar_tab[k] / rh[k] - 1
planar_tab.to_csv(TABLES / "planar_verification.csv", index=False)
print(f"[crater planar] Rankine-Hugoniot: P={rh['p'] / 1e9:.2f} GPa up={rh['up']:.0f} m/s rho={rh['rho']:.1f} e={rh['e']:.3e}; sampled dumps={len(planar_tab)}", flush=True)
display(planar_tab.round(4))

# %% [markdown]
# ## 5. Test-Condition Impact
# Run the latex impact over the resolution ladder, then measure the crater, the coating damage and the convergence, and render the finest run.

# %% [markdown]
# ### 5.1 Ladder Runs
# The target is a hemisphere of beryllium under the gold and the oxide overcoat; the latex sphere falls normal to the surface.

# %%
# Run the test-condition ladder.
test_runs = {}
for s in tqdm([s for s in scenarios if s["kind"] == "test"], desc="test ladder"):
    particles, tmat, nproj = sc.test_particles(s, PROFILE, materials)
    print(f"[crater test] {s['name']} target={len(tmat)} (layers {np.bincount(tmat).tolist()}) projectile={nproj} lattice mass {materials['styrolux']['rho0_kgm3'] * s['dx'] ** 3 * nproj:.3e} kg vs sphere {s['mass']:.3e} kg speed={s['speed']:.0f} m/s", flush=True)
    test_runs[s["name"]] = {"scenario": s, "record": run_case(s["name"], particles, PROFILE["test_materials"], s["dx"], s["t_end"])}
print(f"[crater test] finished {list(test_runs)}", flush=True)

# %% [markdown]
# ### 5.2 Crater Measurement
# Read the first and last dumps, map the surface of the settled target particles on the GPU, and measure depth, diameter at the original surface, rim, coating displacement and the peak-tension curve of the oxide.

# %%
# Measure every test run.
def measure(name, s, coating_ids, extent_factor):
    """Crater growth over every dump, and crater, coating and tension metrics of the last dump of one run."""
    rdir = RUNS / name
    dumps = sorted(rdir.glob("impact.0*.h5"))
    d0 = sc.read_h5(dumps[0], CONVERTER, fields=("x", "material_type"))
    extent, cell, growth = extent_factor * s["diameter"], s["dx"], []
    for dump in tqdm(dumps[1:], desc=f"{name} growth"):
        d = sc.read_h5(dump, CONVERTER)
        if not np.array_equal(d0["material_type"], d["material_type"]):
            raise RuntimeError(f"{name}: particle order changed between dumps")
        mask = sc.surface_mask(d["x"], d["v"], d["material_type"], [0, *coating_ids], 0.0, EJECTA_FRAC * s["speed"])
        hmap = sc.surface_map(cp.asarray(d["x"][:, 0]), cp.asarray(d["x"][:, 1]), cp.asarray(d["x"][:, 2]), cp.asarray(mask), extent, cell, xp=cp)
        r, prof = sc.radial_profile(hmap, extent, cell, int(extent / cell), xp=cp)
        growth.append({"time_s": float(np.ravel(d["time"])[0]), **sc.crater_metrics(cp.asnumpy(r), cp.asnumpy(prof))})
    x0, x1, mat = d0["x"], d["x"], d["material_type"]
    out = {"name": name, "dx_nm": s["dx"] * 1e9, **growth[-1], "growth": pd.DataFrame(growth), "hmap": cp.asnumpy(hmap), "r": cp.asnumpy(r), "profile": cp.asnumpy(prof), "extent": extent, "cell": cell,
           "x0": x0, "x1": x1, "mat": mat, "d1": d, "mask": mask}
    late = out["growth"].tail(3)
    out["depth_growth_last_frac"] = float((late.depth.iloc[-1] - late.depth.iloc[0]) / late.depth.iloc[-1])
    out["edge_theta"], out["edge_r"], out["crest_r"] = sc.azimuthal_radii(cp.asarray(out["hmap"]), cell, out["far_field_level"], out["depth"], EDGE_RAYS, EDGE_FRAC, EDGE_STEP_FRAC, xp=cp)
    out["edge_mean"], out["crest_mean"] = float(out["edge_r"].mean()), float(out["crest_r"].mean())
    out["edge_fourfold"] = sc.harmonic_amplitude(out["edge_theta"], out["edge_r"], 4)
    out["crest_fourfold"] = sc.harmonic_amplitude(out["edge_theta"], out["crest_r"], 4)
    out["edge_fourfold_floor"] = sc.disc_edge_floor(out["hmap"].shape, cell, out["edge_mean"], EDGE_RAYS, EDGE_STEP_FRAC, 4)
    if coating_ids:
        coat = np.isin(mat, coating_ids)
        out["coating_d"], out["coating_moved"] = sc.coating_damage(x0[:, 0], x0[:, 1], x0[:, 2], x1[:, 0], x1[:, 1], x1[:, 2], coat, (lab["oxide_nm"] + lab["gold_nm"]) * 1e-9)
        out["tension_d"] = sc.tension_curve(x0[:, 0], x0[:, 1], d["p_min"], mat == 2, THRESHOLDS_GPA * 1e9)
    print(f"[crater measure] {name} t={out['time_s']:.3e}s depth={out['depth'] * 1e9:.0f} nm level diameter={out['diameter_at_level'] * 1e9:.0f} nm depth change over the last three dumps {out['depth_growth_last_frac']:.1%}", flush=True)
    print(f"[crater measure] {name} edge radius {out['edge_mean'] * 1e9:.0f} nm four-fold {out['edge_fourfold']:.3f} (grid floor {out['edge_fourfold_floor']:.3f}); rim crest radius {out['crest_mean'] * 1e9:.0f} nm four-fold {out['crest_fourfold']:.3f}", flush=True)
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
# Render a thin slice through the impact axis in every dump of the finest run, coloured by material and by pressure, and assemble the frames into a video.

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
# Show the surface height map in 2D and 3D, the radial profile, a top view coloured by the material exposed at the surface beside the laboratory SEM image, and the crater edge radius against azimuth, whose four-fold harmonic measures how much of the cubic particle lattice the crater carries.

# %%
# Draw the final test crater views.
m = test_meas[finest]
print(f"[crater figure] {finest} depth={m['depth'] * 1e9:.0f} nm level diameter={m['diameter_at_level'] * 1e9:.0f} nm rim={m['rim_height'] * 1e9:.0f} nm coating moved diameter={m['coating_d'] * 1e9:.0f} nm", flush=True)
fig = plt.figure(figsize=(15, 9))
ax1 = fig.add_subplot(2, 3, 1)
ext = m["extent"] * 1e6
im = ax1.imshow((m["hmap"].T + 0.5 * m["cell"]) * 1e9, origin="lower", extent=(-ext, ext, -ext, ext), cmap="viridis")
fig.colorbar(im, ax=ax1, label="height nm")
ax1.set_title("surface height map")
ax2 = fig.add_subplot(2, 3, 2, projection="3d")
g = np.linspace(-ext, ext, m["hmap"].shape[0])
gx, gy = np.meshgrid(g, g, indexing="ij")
ax2.plot_surface(gx, gy, np.nan_to_num((m["hmap"] + 0.5 * m["cell"]) * 1e9), cmap="viridis", linewidth=0)
ax2.set_title("surface 3D (nm)")
ax3 = fig.add_subplot(2, 3, 3)
ax3.plot(m["r"] * 1e6, (m["profile"] + 0.5 * m["cell"]) * 1e9, color="#76b900")
ax3.axhline(0, color="black", lw=0.6)
ax3.set_xlabel("radius um")
ax3.set_ylabel("mean height nm")
ax3.set_title("radial profile")
ax4 = fig.add_subplot(2, 3, 4)
exposed = sc.surface_material(m["x1"][:, 0], m["x1"][:, 1], m["x1"][:, 2], m["mat"], m["mask"] | (m["mat"] == 3), m["extent"], m["cell"])
palette = np.array([[0.61, 0.61, 0.61], [0.83, 0.69, 0.22], [0.31, 0.64, 0.88], [0.88, 0.37, 0.31], [0.07, 0.07, 0.07]])
ax4.imshow(palette[np.where(exposed < 0, 4, exposed)].transpose(1, 0, 2), origin="lower", extent=(-ext, ext, -ext, ext))
ax4.set_title("exposed material from above (grey Be, gold Au, blue oxide, red latex)")
exposed_frac = {k: float((exposed == i).mean()) for i, k in enumerate(["beryllium", "gold", "oxide", "latex"])}
print(f"[crater figure] exposed surface fractions within +-{ext:.2f} um: {exposed_frac}", flush=True)
ax5 = fig.add_subplot(2, 3, 5)
ax5.imshow(plt.imread(SOURCES_ATTEMPT / "outputs/reference_images/heaney_2010__sem_latex_iron.png"))
ax5.axis("off")
ax5.set_title("Heaney et al. 2010 SEM, latex and iron craters")
ax6 = fig.add_subplot(2, 3, 6, projection="polar")
for name, meas in test_meas.items():
    ring = np.r_[meas["edge_theta"], meas["edge_theta"][:1]]
    (line,) = ax6.plot(ring, np.r_[meas["edge_r"], meas["edge_r"][:1]] * 1e9, lw=1.2, label=f"{name} edge: four-fold {meas['edge_fourfold']:.3f} (floor {meas['edge_fourfold_floor']:.3f})")
    ax6.plot(ring, np.r_[meas["crest_r"], meas["crest_r"][:1]] * 1e9, lw=0.8, ls="--", color=line.get_color(), label=f"{name} rim crest: four-fold {meas['crest_fourfold']:.3f}")
ax6.set_title("crater edge and rim crest radius nm against azimuth")
ax6.legend(fontsize=7, loc="lower left", bbox_to_anchor=(-0.15, -0.3))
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
# ### 5.7 Resolution Convergence
# Plot depth, diameter and coating diameter against particle spacing, and crater depth against time with the boundary return marked.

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
    gaxis.axvline(test_runs[name]["scenario"]["t_contact"] + test_runs[name]["scenario"]["t_return"], color="#3a3a3a", lw=0.6, ls=":")
gaxis.set_xlabel("time ns (dotted: boundary release returns)")
gaxis.set_ylabel("crater depth nm")
gaxis.legend(fontsize=7)
figure.tight_layout()
figure.savefig(FIGURES / "test_convergence.png", dpi=110)
(FIGURES / "test_convergence.sidecar.json").write_text(test_tab.to_json(orient="records", indent=2))
print(f"[crater figure] saved {FIGURES / 'test_convergence.png'}", flush=True)
plt.show()

# %% [markdown]
# ## 6. C3-Energy Impact
# Run a silicate impactor at the energy the JWST team's hydrocode work gives for C3 into a beryllium half-space, measure the crater, integrate its reflected wavefront error over the segment, and bracket the beryllium strength.

# %% [markdown]
# ### 6.1 Run
# The 320 nm coating is far below the spacing at this scale and is not represented.

# %%
# Run the C3-energy case.
s3 = next(s for s in scenarios if s["kind"] == "c3")
particles3, nproj3 = sc.c3_particles(s3, PROFILE, materials)
mats3 = PROFILE["flight_materials"]
mass_actual = materials["fused_silica"]["rho0_kgm3"] * s3["dx"] ** 3 * nproj3
print(f"[crater c3] particles={len(particles3[0])} projectile={nproj3} lattice mass {mass_actual * 1e9:.2f} ug vs target {s3['mass'] * 1e9:.2f} ug; energy {0.5 * mass_actual * s3['speed'] ** 2:.2f} J", flush=True)
c3_run = run_case(s3["name"], particles3, mats3, s3["dx"], s3["t_end"])
print(f"[crater c3] {s3['name']} elapsed={c3_run['elapsed_s']:.0f}s energy drift={c3_run['energy_drift']:.2e}", flush=True)

# %% [markdown]
# ### 6.2 Crater, Wavefront & Video
# Measure the crater, compute the reflected wavefront error the height map adds over one segment, and render the cross-section video.

# %%
# Measure the C3 crater and its wavefront error.
m3 = measure(s3["name"], s3, [], 6.0)
wfe = sc.segment_wfe_rms(m3["hmap"] - m3["far_field_level"], m3["cell"], flight["segment_area_m2"])
c3_tab = pd.DataFrame([{**{k: v for k, v in m3.items() if np.isscalar(v)}, "energy_j": 0.5 * mass_actual * s3["speed"] ** 2, "speed_kms": s3["speed"] / 1e3, "wfe_rms_nm": wfe * 1e9,
                        "c3_local_nm": flight["c3_local_nm"], "c3_corrected_nm": flight["c3_corrected_nm"]}])
c3_tab.to_csv(TABLES / "c3_crater_metrics.csv", index=False)
print(f"[crater c3] depth={m3['depth'] * 1e3:.3f} mm level diameter={m3['diameter_at_level'] * 1e3:.3f} mm rim={m3['rim_height'] * 1e6:.1f} um; WFE over the segment {wfe * 1e9:.1f} nm rms vs C3 local {flight['c3_local_nm']:.0f} nm", flush=True)
m3["growth"].to_csv(TABLES / "c3_crater_growth.csv", index=False)
display(c3_tab.round(4))
c3_zoom = VIDEO_MARGIN * max(m3["depth"], 0.5 * m3["rim_diameter"])
c3_video, c3_frames = render_video(s3["name"], s3, ["#9c9c9c", "#e05f4f"], ["beryllium", "silicate impactor (fused silica)"], c3_zoom)
print(f"[crater video] {c3_video} bytes={c3_video.stat().st_size}", flush=True)
display(Video(str(c3_video), embed=True, width=900))

# %% [markdown]
# ### 6.3 C3 Views
# Show the height map, the profile, the depth growth with the boundary return marked, and the crater edge radius against azimuth.

# %%
# Draw the C3 views.
print(f"[crater figure] C3 views; boundary return at {s3['t_return']:.3e}s, run end {s3['t_end']:.3e}s", flush=True)
fig = plt.figure(figsize=(13, 10))
ext3 = m3["extent"] * 1e3
ax_map = fig.add_subplot(2, 2, 1)
im = ax_map.imshow((m3["hmap"].T + 0.5 * m3["cell"]) * 1e6, origin="lower", extent=(-ext3, ext3, -ext3, ext3), cmap="viridis")
fig.colorbar(im, ax=ax_map, label="height um")
ax_map.set_title("C3-energy crater height map (mm)")
ax_prof = fig.add_subplot(2, 2, 2)
ax_prof.plot(m3["r"] * 1e3, (m3["profile"] + 0.5 * m3["cell"]) * 1e6, color="#76b900")
ax_prof.axhline(0, color="black", lw=0.6)
ax_prof.set_xlabel("radius mm")
ax_prof.set_ylabel("mean height um")
ax_prof.set_title("radial profile")
ax_grow = fig.add_subplot(2, 2, 3)
ax_grow.plot(m3["growth"].time_s * 1e6, m3["growth"].depth * 1e3, "o-", ms=3, color="#76b900")
ax_grow.axvline((s3["t_contact"] + s3["t_return"]) * 1e6, color="#3a3a3a", lw=0.6, ls=":")
ax_grow.set_xlabel("time us (dotted: boundary release returns)")
ax_grow.set_ylabel("crater depth mm")
ax_edge = fig.add_subplot(2, 2, 4, projection="polar")
ring3 = np.r_[m3["edge_theta"], m3["edge_theta"][:1]]
ax_edge.plot(ring3, np.r_[m3["edge_r"], m3["edge_r"][:1]] * 1e3, color="#76b900", label=f"edge: four-fold {m3['edge_fourfold']:.3f} (floor {m3['edge_fourfold_floor']:.3f})")
ax_edge.plot(ring3, np.r_[m3["crest_r"], m3["crest_r"][:1]] * 1e3, color="#76b900", ls="--", lw=0.8, label=f"rim crest: four-fold {m3['crest_fourfold']:.3f}")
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
# ### 6.5 Strength Bracket
# Repeat the coarsest test-condition run and the C3 run with the beryllium yield at Steinberg's work-hardened maximum instead of his initial yield, since a constant yield cannot follow the hardening a crater's large strains produce.

# %%
# Run the strength bracket and compare it with the initial-yield runs.
materials_ymax = {**materials, "beryllium": {**materials["beryllium"], "yield_pa": materials["beryllium"]["yield_max_pa"]}}
s50 = max((s for s in scenarios if s["kind"] == "test"), key=lambda s: s["dx"])
bracket = {"test": {**s50, "name": s50["name"] + "_ymax"}, "c3": {**s3, "name": s3["name"] + "_ymax"}}
particles50, _, _ = sc.test_particles(s50, PROFILE, materials)
bracket_runs = {"test": run_case(bracket["test"]["name"], particles50, PROFILE["test_materials"], s50["dx"], s50["t_end"], materials_ymax),
                "c3": run_case(bracket["c3"]["name"], particles3, mats3, s3["dx"], s3["t_end"], materials_ymax)}
mb_test = measure(bracket["test"]["name"], bracket["test"], [1, 2], 3.0)
mb_c3 = measure(bracket["c3"]["name"], bracket["c3"], [], 6.0)
wfe_ymax = sc.segment_wfe_rms(mb_c3["hmap"] - mb_c3["far_field_level"], mb_c3["cell"], flight["segment_area_m2"])
y0, ym = materials["beryllium"]["yield_pa"] / 1e9, materials["beryllium"]["yield_max_pa"] / 1e9
bracket_tab = pd.DataFrame([
    {"case": "test", "be_yield_gpa": y0, "depth_nm": test_meas[s50["name"]]["depth"] * 1e9, "diameter_nm": test_meas[s50["name"]]["diameter_at_level"] * 1e9, "coating_moved_d_nm": test_meas[s50["name"]]["coating_d"] * 1e9, "late_depth_growth": test_meas[s50["name"]]["depth_growth_last_frac"]},
    {"case": "test", "be_yield_gpa": ym, "depth_nm": mb_test["depth"] * 1e9, "diameter_nm": mb_test["diameter_at_level"] * 1e9, "coating_moved_d_nm": mb_test["coating_d"] * 1e9, "late_depth_growth": mb_test["depth_growth_last_frac"]},
    {"case": "c3", "be_yield_gpa": y0, "depth_nm": m3["depth"] * 1e9, "diameter_nm": m3["diameter_at_level"] * 1e9, "wfe_rms_nm": wfe * 1e9, "late_depth_growth": m3["depth_growth_last_frac"]},
    {"case": "c3", "be_yield_gpa": ym, "depth_nm": mb_c3["depth"] * 1e9, "diameter_nm": mb_c3["diameter_at_level"] * 1e9, "wfe_rms_nm": wfe_ymax * 1e9, "late_depth_growth": mb_c3["depth_growth_last_frac"]}])
bracket_tab.to_csv(TABLES / "strength_bracket.csv", index=False)
print(f"[crater bracket] Be yield {y0} vs {ym} GPa; C3 WFE {wfe * 1e9:.0f} vs {wfe_ymax * 1e9:.0f} nm rms against the C3 local {flight['c3_local_nm']:.0f} nm", flush=True)
display(bracket_tab.round(3))

# %% [markdown]
# ### 6.6 Strength Bracket Figure
# Plot the oxide damage curves and the C3 depth growth for both yields.

# %%
# Draw the strength bracket.
print(f"[crater figure] strength bracket for test and C3 at yields {y0} and {ym} GPa", flush=True)
figure, (ax_a, ax_b) = plt.subplots(1, 2, figsize=(13, 4.5))
ax_a.axhspan(mean - sd, mean + sd, color="#76b900", alpha=0.25, label=f"Heaney et al. {mean} +- {sd} um")
for label, meas, meas_c3 in tqdm((("Y0", test_meas[s50["name"]], m3), ("Ymax", mb_test, mb_c3)), desc="bracket curves"):
    ax_a.plot(THRESHOLDS_GPA, meas["tension_d"] * 1e6, marker="o", ms=3, label=f"{label} peak oxide tension")
    ax_b.plot(meas_c3["growth"].time_s * 1e6, meas_c3["growth"].depth * 1e3, "o-", ms=3, label=f"C3 {label}")
ax_a.set_xscale("log")
ax_a.set_xlabel("oxide tensile threshold GPa")
ax_a.set_ylabel("damage diameter um")
ax_a.legend(fontsize=7)
ax_b.axvline((s3["t_contact"] + s3["t_return"]) * 1e6, color="#3a3a3a", lw=0.6, ls=":")
ax_b.set_xlabel("time us")
ax_b.set_ylabel("C3 crater depth mm")
ax_b.legend(fontsize=7)
figure.tight_layout()
figure.savefig(FIGURES / "strength_bracket.png", dpi=110)
(FIGURES / "strength_bracket.sidecar.json").write_text(bracket_tab.to_json(orient="records", indent=2))
print(f"[crater figure] saved {FIGURES / 'strength_bracket.png'}", flush=True)
plt.show()

# %% [markdown]
# ## 7. Cost, Gates & Summary
# Record the GPU cost of every run, evaluate the gates, list the gaps, and close the compute record.

# %% [markdown]
# ### 7.1 GPU Cost
# Particles, steps, wall time, particle-steps per second, and the device utilization and memory sampled during each run.

# %%
# Tabulate the GPU cost per run.
records = [planar, *[r["record"] for r in test_runs.values()], c3_run, *bracket_runs.values()]
cost = pd.DataFrame(records)
cost["steps"] = cost.steps_accepted + cost.steps_rejected
cost["particle_steps_per_s"] = cost.particles * cost.steps / cost.elapsed_s
cost.to_csv(TABLES / "gpu_cost.csv", index=False)
beats = pd.DataFrame(heartbeat_rows)
beats.to_csv(TABLES / "heartbeats.csv", index=False)
print(f"[crater cost] runs={len(cost)} total GPU wall {cost.elapsed_s.sum() / 3600:.2f} h; heartbeats={len(beats)}", flush=True)
display(cost[["name", "particles", "steps", "elapsed_s", "particle_steps_per_s", "energy_drift", "energy_extreme"]].round(4))

# %% [markdown]
# ### 7.2 Gates
# Planar shock state within tolerance of Rankine-Hugoniot at the last sampled dump, and energy conserved by every run.

# %%
# Evaluate the gates.
TOL = {k: float(os.environ.get(f"DT_GATE_PLANAR_{k.upper()}_TOL", v)) for k, v in (("p", "0.02"), ("up", "0.02"), ("rho", "0.01"), ("e", "0.10"))}
ENERGY_TOL = float(os.environ.get("DT_GATE_ENERGY_TOL", "0.01"))
last = planar_tab.iloc[-1]
gate_rows = [{"gate": f"planar {k} vs Rankine-Hugoniot", "value": abs(last[f"{k}_rel"]), "tolerance": TOL[k]} for k in TOL]
gate_rows += [{"gate": f"{r['name']} energy conservation (extreme)", "value": r["energy_extreme"], "tolerance": ENERGY_TOL} for r in records]
gates = pd.DataFrame(gate_rows)
gates["pass"] = gates.value <= gates.tolerance
gates.to_csv(TABLES / "gates.csv", index=False)
print(f"[crater gates] passed {int(gates['pass'].sum())} of {len(gates)}", flush=True)
display(gates.round(5))

# %% [markdown]
# ### 7.3 Gaps
# Name what these two runs do not represent.

# %%
# Record the gaps.
print("[crater gaps] recording what the first runs do not represent", flush=True)
by_dx = sorted(test_meas, key=lambda n: test_runs[n]["scenario"]["dx"])
fine, coarse = test_meas[by_dx[0]], test_meas[by_dx[-1]]
lattice_text = "; ".join(f"{n} edge {m['edge_fourfold']:.3f} (floor {m['edge_fourfold_floor']:.3f}), rim crest {m['crest_fourfold']:.3f}" for n, m in {**test_meas, s3["name"]: m3}.items())
measured_gaps = [
    {"item": "particle lattice", "finding": f"targets start on a cubic lattice, and the four-fold harmonic of the crater edge and rim-crest radii relative to their means is {lattice_text}",
     "consequence": "the crater ladder starts targets on a lattice without a preferred in-plane axis and gates the four-fold harmonic against the grid floor"},
    {"item": "time convergence", "finding": f"the finest test crater still deepens by {fine['depth_growth_last_frac']:.1%} over its last three dumps when the release returns from the {TEST_RADIUS_UM:g} um boundary; C3 {m3['depth_growth_last_frac']:.1%}",
     "consequence": "the test domain grows until the crater stops deepening before the release returns"},
    {"item": "resolution convergence", "finding": f"from {coarse['dx_nm']:.0f} to {fine['dx_nm']:.0f} nm spacing the depth changes {fine['depth'] / coarse['depth'] - 1:+.1%}, the level diameter {fine['diameter_at_level'] / coarse['diameter_at_level'] - 1:+.1%} and the coating-moved diameter {fine['coating_d'] / coarse['coating_d'] - 1:+.1%}",
     "consequence": "the ladder adds a finer spacing until the metrics change by less than the laboratory spread"}]
gaps = pd.DataFrame(measured_gaps + [
    {"item": "coating loss mechanism", "finding": "no interface or film fracture model; coating damage is read from displacement and from peak oxide tension against a swept threshold", "consequence": "the craters stage calibrates the film threshold on the latex campaign and tests it on the iron population"},
    {"item": "impact angle and speed", "finding": "normal incidence; the latex speed is the middle of the reported 11.5 to 12.5 km/s; the C3 speed is the 20 km/s the stray-light paper assumes", "consequence": "angle and speed ladders follow, with MEM 3 speeds once the owner runs MEM"},
    {"item": "beryllium strength", "finding": "a constant von Mises yield; the bracket spans Steinberg Y0 and Ymax but no strain, rate, pressure or temperature hardening is followed", "consequence": "the crater ladder adopts a hardening model mapped from the published Steinberg parameters"},
    {"item": "C3 target", "finding": "a beryllium half-space at room-temperature strength; no facesheet, ribs or cryogenic strength", "consequence": "plate bending and rear-face effects, part of the measured wavefront change, are not in this run"},
    {"item": "domain size", "finding": "free hemisphere boundaries; each run ends when the first release returns to the impact point", "consequence": "late crater relaxation after that time is not simulated"},
    {"item": "solver energy term", "finding": "the pinned miluphcuda solid energy term carried the wrong sign; our build applies energy_sign.patch and the planar test and energy gates verify it", "consequence": "the fix should be reported upstream"}])
gaps.to_csv(TABLES / "gaps.csv", index=False)
display(gaps)
print(f"[crater gaps] items={len(gaps)} table={TABLES / 'gaps.csv'}", flush=True)

# %% [markdown]
# ### 7.4 Compute Usage & Summary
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
summary = {"runs": [r["name"] for r in records], "gates_passed": int(gates["pass"].sum()), "gates": len(gates), "test": test_tab.drop(columns=[], errors="ignore").to_dict(orient="records"), "c3_wfe_nm": c3_tab.wfe_rms_nm.iloc[0],
           "c3_local_nm": flight["c3_local_nm"], "videos": [str(test_video), str(c3_video)], "elapsed_s": round(time.perf_counter() - started, 1), "attempt": str(ATTEMPT_ROOT)}
(OUTPUT_ROOT / "run_summary.json").write_text(json.dumps(summary, indent=2, default=float))
print(f"[sph_crater_cp1 done] runs={summary['runs']} gates={summary['gates_passed']}/{summary['gates']} c3_wfe={summary['c3_wfe_nm']:.1f} nm elapsed={summary['elapsed_s']}s", flush=True)
plt.show()
