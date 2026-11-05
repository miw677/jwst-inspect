# %% [markdown]
# # 1. Leak Plumes & Inspector Leak Dynamics
# Version 2 of the leak family for fault pack v2: the validated channels are gated, the unvalidated channels are reported beside them, and the imposed sonic inlet is bracketed by published orifice discharge. Model a cold-gas leak two ways: as a body force and torque on the inspector, integrated on the GPU in NVIDIA Warp from flight leak rates, and as a free jet from a sonic orifice into vacuum, simulated with SPARTA DSMC on the GPU and verified against the Ashkenas and Sherman free-jet relations. Then report what each sensor channel can see.
#
# ## Contents
# - [1. Leak Plumes & Inspector Leak Dynamics](#1-leak-plumes--inspector-leak-dynamics)
# - [2. Setup & Parameters](#2-setup--parameters)
# - [3. Inputs](#3-inputs)
# - [4. Flight Leak Force Check](#4-flight-leak-force-check)
# - [5. Inspector Leak Dynamics](#5-inspector-leak-dynamics)
# - [6. Free Jet DSMC](#6-free-jet-dsmc)
# - [7. Jet Verification](#7-jet-verification)
# - [8. Channel Signatures](#8-channel-signatures)
# - [9. Gaps, Gates & Summary](#9-gaps-gates--summary)
#
# **Goal:** turn the flight leak records into an inspector fault with physical force, torque and drift, and give the leak plume a verified density field so its range, optical and infrared signatures are stated from physics rather than drawn.
# **Deliverables:** the flight force check, the inspector drift and attitude response per thruster and condition, SPARTA decks and full-fidelity fields for the 1 mm and 4 mm orifices, the inlet discharge bracket, far-field and mass-flow verification, column densities along the inspector's lines of sight with their stated uncertainty, the infrared statement, measured stage costs, the 0.25 mm cost estimate, and a compute plot.
# **Acceptance:** the validated set only: the flight force from its mass rate within the stated tolerance, the DSMC far-field decay exponent within tolerance of -2, and mass conserved through every control surface. Near-axis density, angular shape and rotational freeze-out have no open source at these throat conditions; they are reported with their numbers and never gated.

# %% [markdown]
# ## 2. Setup & Parameters
# Load the libraries, read the knobs, assert the scheduled GPU, record the co-tenants and start the compute sampler.

# %% [markdown]
# ### 2.1 Imports
# Load the file, table, plotting and GPU APIs this notebook uses.

# %%
# Load the libraries this experiment uses, each with its role.
import ast  # matched fact values
import calendar  # month names in the CryoSat stop date
import hashlib  # cache keys and digests
import json  # sidecars and the summary
import math  # unit conversions
import os  # documented knobs
import shutil  # copying a finished jet field from a prior attempt
import subprocess  # device and scheduler queries
import sys  # interpreter version
import time  # elapsed time
from datetime import date  # CryoSat leak span
from pathlib import Path  # artifact paths

import matplotlib.pyplot as plt  # curves and maps
import numpy as np  # host arrays
import pandas as pd  # tables
import psutil  # host resources
import warp as wp  # GPU rigid-body integration
import yaml  # configuration and the inspector specification
from IPython.display import display  # tables
from tqdm.auto import tqdm  # loop progress

from dtlib.run import file_age_s  # cache age of a reused artifact
import dtlib  # locate the package
from dtlib import damage_sources as ds  # fact numbers
from dtlib import leak_plume as lp  # leak dynamics, jet decks and the free-jet relations
from dtlib import telemetry  # background compute sampler

wp.init()
print(f"[leak imports] python={sys.version.split()[0]} numpy={np.__version__} pandas={pd.__version__} warp={wp.__version__} leak_plume={lp.__file__}", flush=True)
print(f"[leak imports] warp CUDA devices visible: {wp.get_cuda_device_count()}; damage_sources={ds.__file__}", flush=True)

# %% [markdown]
# ### 2.2 Parameters
# The solver and gate knobs come from `leak_plume.leak_knobs`; the input attempts, the configuration and the SPARTA binary follow. The orifice diameter is a bracket because no flight leak publishes its size.

# %%
# Resolve the parameters and the output tree.
PACKAGE_ROOT = Path(dtlib.__file__).resolve().parents[2]
RUN_MODE = os.environ.get("DT_RUN_MODE", "full")
SEED = int(os.environ.get("DT_SEED", "50"))
ATTEMPT_ROOT = Path(os.environ["DT_ATTEMPT_ROOT"])
SOURCES_ATTEMPT = Path(os.environ["DT_DAMAGE_SOURCES_ATTEMPT"])  # the damage_sources_v1 attempt of the leak catalog
CONFIG_PATH = PACKAGE_ROOT / os.environ.get("DT_LEAK_CONFIG", "config/damage/leak_plume_v2.yaml")
ESTIMATE_MM = [float(v) for v in os.environ.get("DT_LEAK_ESTIMATE_MM", "0.25").split(":")]  # orifice diameters estimated from the measured stage rates, not run
SPARTA_BIN = Path(os.environ.get("DT_SPARTA_BIN", str(Path(os.environ.get("DT_SPARTA_ROOT", f"/data/scratch/{os.environ['USER']}/g1_24_fault_pack_v2/codes/sparta-build")) / "kokkos_cuda/build/src/spa_kokkos_cuda")))
SPARTA_SHA_PREFIX = os.environ.get("DT_SPARTA_BIN_SHA256_PREFIX", "16cc6363268f6bf7")  # the pinned build, D-apmc5-311
ASSETS_CURRENT = Path(os.environ.get("DT_ASSETS_CURRENT", "/data/shared/assets/CURRENT.csv"))
KNOBS = lp.leak_knobs(RUN_MODE)
JET_CACHE_ROOTS = [p for p in os.environ.get("DT_LEAK_JET_CACHE_ROOTS", "").split(":") if p]  # outputs/jet folders of prior attempts whose finished fields are reused by key
POLL_S = float(os.environ.get("DT_SOURCES_POLL_S", "5"))
EXPECTED_GPUS = int(os.environ.get("DT_EXPECTED_GPUS", "1"))
OUTPUT_ROOT = ATTEMPT_ROOT / "outputs"
TABLES, FIGURES, JET = (OUTPUT_ROOT / name for name in ("tables", "figures", "jet"))
for folder in tqdm((TABLES, FIGURES, JET), desc="folders"):
    folder.mkdir(parents=True, exist_ok=True)
started = time.perf_counter()
np.random.seed(SEED)
print(f"[leak params] run_mode={RUN_MODE} seed={SEED} attempt={ATTEMPT_ROOT} sources={SOURCES_ATTEMPT.name} config={CONFIG_PATH}", flush=True)
print(f"[leak params] knobs={KNOBS}", flush=True)
print(f"[leak params] orifices run {KNOBS['diameters_mm']} mm, estimated only {ESTIMATE_MM} mm, jet cache roots {JET_CACHE_ROOTS}", flush=True)

# %% [markdown]
# ### 2.3 Device, Co-Tenants & Compute Sampler
# Assert the scheduled GPU, record the other processes sharing it and the queue, verify the pinned SPARTA binary, and start sampling CPU, memory, device, disk and network.

# %%
# Check the allocation, the co-tenants and the binary, and start the sampler.
if wp.get_cuda_device_count() != EXPECTED_GPUS:
    raise RuntimeError(f"expected {EXPECTED_GPUS} CUDA device(s) in the allocation, detected {wp.get_cuda_device_count()}")
device = wp.get_device("cuda:0")
smi = subprocess.run(["nvidia-smi", "--query-gpu=uuid,name,memory.total,utilization.gpu", "--format=csv,noheader"], capture_output=True, text=True, check=True).stdout.strip()


def co_tenants(label):
    """Processes on the allocated device and the running scheduler jobs, as one record."""
    apps = subprocess.run(["nvidia-smi", "--query-compute-apps=pid,process_name,used_memory", "--format=csv,noheader"], capture_output=True, text=True).stdout.strip().splitlines()
    queue = subprocess.run(["squeue", "-t", "R", "-h", "-o", "%i %u %j %b"], capture_output=True, text=True).stdout.strip().splitlines()
    util = subprocess.run(["nvidia-smi", "--query-gpu=utilization.gpu,memory.used", "--format=csv,noheader"], capture_output=True, text=True).stdout.strip()
    print(f"[leak co-tenants] {label}: device util/memory '{util}', {len(apps)} compute processes, {len(queue)} running jobs", flush=True)
    for a in tqdm(apps, desc='leak_plume_v2: Check the allocation, the co-tenants and the ', leave=False):
        print(f"[leak co-tenants] {label} process: {a}", flush=True)
    return {"label": label, "utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "device": util, "processes": apps, "jobs": queue}


tenancy = [co_tenants("start")]
binary_sha = hashlib.sha256(SPARTA_BIN.read_bytes()).hexdigest()
if not binary_sha.startswith(SPARTA_SHA_PREFIX):
    raise RuntimeError(f"SPARTA binary {SPARTA_BIN} sha256 {binary_sha[:16]} does not match the pinned prefix {SPARTA_SHA_PREFIX}")
print(f"[leak device] job={os.environ.get('SLURM_JOB_ID', 'absent')} device={device.name} sm_{device.arch} vram_gib={device.total_memory / 2**30:.1f} smi='{smi}'", flush=True)
print(f"[leak device] SPARTA {SPARTA_BIN.name} sha256 {binary_sha[:16]} matches the pin; SPARTA is GPL-2.0, used for research", flush=True)
sampler = telemetry.Sampler(interval_s=POLL_S).start()
sampler.set_phase("inputs")
print(f"[leak compute] sampling every {POLL_S} s cpus={psutil.cpu_count()} ram_gib={psutil.virtual_memory().total / 2**30:.0f}", flush=True)

# %% [markdown]
# ## 3. Inputs
# Read every model input from its document, specification or configuration file, never typed.

# %% [markdown]
# ### 3.1 Catalog Facts
# Load the matched facts of the leak catalog attempt and index them through the lane configuration.

# %%
# Load the facts and the configuration.
config = yaml.safe_load(CONFIG_PATH.read_text())
facts = pd.read_csv(SOURCES_ATTEMPT / "outputs/tables/facts.csv")
manifest = pd.read_csv(SOURCES_ATTEMPT / "outputs/tables/source_manifest.csv")


def fact(ref):
    """Numeric values of one matched fact named by a configuration reference."""
    return [ds.number(v) for v in ast.literal_eval(facts[(facts.source_id == ref["source"]) & (facts.fact == ref["fact"])]["values"].iloc[0])]


def fact_text(ref):
    """Matched text of one fact."""
    return ast.literal_eval(facts[(facts.source_id == ref["source"]) & (facts.fact == ref["fact"])]["values"].iloc[0])


used = sorted({s for s in facts.source_id if s in {"stevenson_2024", "esa_cryosat_2023", "ashkenas_sherman_1965", "sparta_air_species", "sparta_air_vss", "nist_r236fa_258k", "nist_r236fa_313k", "nist_n2_isobar", "giss_2010_greenhouse", "sharipov_seleznev_1998"}})
inputs_table = facts[facts.source_id.isin(used)][["source_id", "fact", "values", "unit", "page", "meaning"]]
inputs_table.to_csv(TABLES / "input_facts.csv", index=False)
print(f"[leak facts] catalog attempt {SOURCES_ATTEMPT.name}: {len(facts)} facts, {len(inputs_table)} used from {len(used)} sources; schema {config['schema']}", flush=True)
display(manifest[manifest.source_id.isin(used)][["source_id", "url", "bytes", "sha256", "retrieved_at_utc"]])
display(inputs_table)

# %% [markdown]
# ### 3.2 Inspector & Encounter
# Resolve the current inspector version through the asset index, read its mass, inertia, centre of mass, thrusters and cameras, and read the encounter's step, limits and approach leg.

# %%
# Load the inspector specification and the encounter configuration.
current = pd.read_csv(ASSETS_CURRENT)
row = current[(current.iloc[:, 0] == "digital_twin") & (current.iloc[:, 1] == config["inspector"]["deliverable"])].iloc[0]
spec_path = Path(row.iloc[4]) / config["inspector"]["spec_file"]
inspector = lp.load_inspector(spec_path)
store = inspector["spec"]["stores"][config["jet_gas"]["inspector_store"].split(".")[1]]
encounter = json.loads((PACKAGE_ROOT / config["encounter"]["config"]).read_text())["parameters"]
horizon_s = KNOBS["horizon_scale"] * (encounter["initial_surface_clearance_m"] - encounter["survey_surface_clearance_m"]) / encounter["approach_speed_m_s"]
dt_s = encounter["integration_step_s"]
clearance_margin = encounter["survey_surface_clearance_m"] - encounter["minimum_surface_clearance_m"]
print(f"[leak inspector] {spec_path} sha256 {inspector['sha256'][:12]}: mass {inspector['mass_kg']:.2f} kg, {len(inspector['thrusters'])} thrusters, cold-gas Isp {inspector['isp_s']} s, store {store['initial_kg']} kg", flush=True)
print(f"[leak encounter] horizon {horizon_s:.0f} s (approach leg x {KNOBS['horizon_scale']}), step {dt_s} s, speed limit {encounter['maximum_relative_speed_m_s']} m/s, rate limit {encounter['maximum_angular_rate_rad_s']} rad/s, clearance margin {clearance_margin} m", flush=True)
display(inspector["thrusters"])

# %% [markdown]
# ### 3.3 Jet Gas
# Build the DSMC gas from SPARTA's species and VSS files at the pinned commit, and check its specific heat ratio against NIST.

# %%
# Build the gas record and cross-check its specific heat ratio.
jg = config["jet_gas"]
gas = lp.gas_record(fact(jg["species"]), fact(jg["vss"]), jg["species_id"])
nist_gamma = [fact({"source": jg["cross_check"]["source"], "fact": f})[4] / fact({"source": jg["cross_check"]["source"], "fact": f})[3] for f in jg["cross_check"]["facts"]]
t_cold = fact(config["stagnation_bracket"]["cold"])[0] + 273.15
t_warm = fact(config["stagnation_bracket"]["warm"])[0] + 273.15
t_jet = {"cold": t_cold, "warm": t_warm}[config["stagnation_bracket"]["jet_run"]]
print(f"[leak gas] {gas['species']}: mass {gas['mass_kg']:.3e} kg, rotational dof {gas['rot_dof']} so gamma {gas['gamma']:.4f}; NIST Cp/Cv {nist_gamma[0]:.4f} and {nist_gamma[1]:.4f} over the bracket", flush=True)
print(f"[leak gas] VSS d {gas['vss_diameter_m']:.3e} m omega {gas['vss_omega']} alpha {gas['vss_alpha']}; vibration frozen: T0/Tvib {lp.frozen_vibration(gas, t_warm):.3f} at the warm end; bracket {t_cold:.2f} to {t_warm:.2f} K", flush=True)

# %% [markdown]
# ## 4. Flight Leak Force Check
# The Starling report gives a leak rate it derived from an orbit-reconstructed body-fixed force by assuming a near-sonic exit. Predict the force from that rate with the propellant's own saturated-vapour sound speed and specific heats at the two sourced temperatures, under the report's assumption and under a choked orifice with its pressure thrust.

# %%
# Predict the flight force from its mass rate.
sampler.set_phase("flight_check")
starling = next(f for f in config["flight_leaks"] if f["id"] == "starling_sv1")
starling_rate = fact(starling["mass_rate"])[0] * 1e-3 / 3600.0
starling_force = fact(starling["force"])[0] * 1e-6
vapour = [dict(zip(("t_k", "p_mpa", "rho", "cv", "cp", "a0"), fact(s), strict=True)) for s in starling["stagnation_states"]]
check = lp.flight_force_check(starling_rate, starling_force, vapour)
check.to_csv(TABLES / "flight_force_check.csv", index=False)
paper_day = fact({"source": "stevenson_2024", "fact": "leak_g_per_day"})
paper_speed = [starling_force / (g * 1e-3 / 86400.0) for g in paper_day]
print(f"[leak flight] propellant {fact_text({'source': 'stevenson_2024', 'fact': 'propellant'})[0]}, rate {starling_rate * 1e3 * 3600:.2f} g/h, force {starling_force * 1e6:.0f} uN, assumption '{fact_text(starling['exit_assumption'])[0]}' exit", flush=True)
print(f"[leak flight] the report's {paper_day[0]:.0f} to {paper_day[1]:.0f} g/day imply exit speeds {paper_speed[1]:.1f} to {paper_speed[0]:.1f} m/s; the vapour sound speed is {vapour[0]['a0']} and {vapour[1]['a0']} m/s", flush=True)
for r in tqdm(check.itertuples(), desc='leak_plume_v2: Predict the flight force from its mass rate', leave=False):
    print(f"[leak flight] T0 {r.t0_k} K {r.condition}: exit {r.exhaust_m_s:.1f} m/s -> force {r.force_n * 1e6:.1f} uN = {r.ratio:.3f} x flight; rate for the flight force {r.implied_rate_kg_s * 3.6e6:.2f} g/h", flush=True)
display(check.round(4))

# %% [markdown]
# ## 5. Inspector Leak Dynamics
# Apply a leak at each thruster of the inspector, exhausting along that thruster's exhaust axis, at the flight leak rates and under each exhaust condition of its own cold gas, and integrate the free rigid body over the encounter approach leg.

# %% [markdown]
# ### 5.1 Leak Cases
# Mass rates: the Starling rate carried over as a mass rate, and the CryoSat nitrogen loss spread between its detection year and its stop date and over its years in orbit, a derived bracket. Exhaust conditions: sonic momentum at both bracket temperatures, a choked orifice at the warm end, and the thruster's nominal specific impulse.

# %%
# Build the leak cases and their wrenches.
cryo = next(f for f in config["flight_leaks"] if f["id"] == "cryosat_primary")
lost_kg = fact(cryo["lost_mass"])[cryo["lost_mass"]["index"]]
stop_day, stop_month, stop_year = fact_text(cryo["stopped"])
stop = date(int(stop_year), list(calendar.month_name).index(stop_month), int(stop_day))
detected = date(int(fact(cryo["detected_year"])[0]), 1, 1)
year_s = 365.25 * 86400.0
cryo_hi = lost_kg / ((stop - detected).days * 86400.0)
cryo_lo = lost_kg / (fact(cryo["years_in_orbit"])[0] * year_s)
rates = {"starling_rate": starling_rate, "cryosat_mean_since_detection": cryo_hi, "cryosat_mean_over_mission": cryo_lo}
conditions = {}
for label, t0 in tqdm((("cold", t_cold), ("warm", t_warm)), desc='leak_plume_v2: Build the leak cases and their wrenches', leave=False):
    son = lp.ideal_sonic(gas["gamma"], gas["mass_kg"], t0)
    speeds = lp.exhaust_speeds(son["u_star"], gas["gamma"], inspector["isp_s"])
    conditions[f"sonic_momentum_{label}"] = speeds["sonic_momentum"]
    if label == "warm":
        conditions["choked_orifice_warm"], conditions["nominal_isp"] = speeds["choked_orifice"], speeds["nominal_isp"]
cases = []
for (rate_label, mdot) in rates.items():
    for cond, c in conditions.items():
        for t in inspector["thrusters"].itertuples():
            f, tq = lp.leak_wrench(inspector, t, mdot, c)
            cases.append({"rate": rate_label, "mass_rate_kg_s": mdot, "condition": cond, "exhaust_m_s": c, "thruster": t.name, "force_n": float(np.linalg.norm(f)), "torque_n_m": float(np.linalg.norm(tq)),
                          "fx": f[0], "fy": f[1], "fz": f[2], "tx": tq[0], "ty": tq[1], "tz": tq[2]})
cases = pd.DataFrame(cases)
print(f"[leak cases] CryoSat {lost_kg:.0f} kg lost, detected {detected.year}, stopped {stop}: mean {cryo_hi * 3.6e6:.3f} g/h since detection, {cryo_lo * 3.6e6:.3f} g/h over {fact(cryo['years_in_orbit'])[0]:.0f} years; Starling {starling_rate * 3.6e6:.2f} g/h", flush=True)
print(f"[leak cases] {len(cases)} cases = {len(rates)} rates x {len(conditions)} exhaust conditions x {len(inspector['thrusters'])} thrusters; exhaust speeds {({k: round(v, 1) for k, v in conditions.items()})} m/s", flush=True)
display(cases.groupby(["rate", "condition"]).agg(force_un=("force_n", lambda v: v.max() * 1e6), torque_max_un_m=("torque_n_m", lambda v: v.max() * 1e6)).round(2))

# %% [markdown]
# ### 5.2 GPU Integration
# One Warp thread per case integrates attitude, rate, position, velocity and mass with fourth-order Runge-Kutta at the encounter's integration step; the record keeps rotation angle, rate, distance, speed and angular momentum.

# %%
# Integrate every case on the GPU.
sampler.set_phase("dynamics")
print(f"[leak dynamics] integrating {len(cases)} cases over {horizon_s:.0f} s at {dt_s} s on {device.name}, recording every {KNOBS['record_every']} steps", flush=True)
wrenches = [(np.array([r.fx, r.fy, r.fz]), np.array([r.tx, r.ty, r.tz])) for r in cases.itertuples()]
t_rec, rec, dyn_info = lp.integrate_leaks(inspector, wrenches, cases.mass_rate_kg_s.to_numpy(), horizon_s, dt_s, KNOBS["record_every"])
print(f"[leak dynamics] {dyn_info['cases']} cases x {dyn_info['steps']} steps in {dyn_info['elapsed_s']:.2f} s on the GPU = {dyn_info['case_steps_per_s']:.3g} case-steps/s", flush=True)
np.savez_compressed(OUTPUT_ROOT / "dynamics_records.npz", t_s=t_rec, **rec)
m0 = inspector["mass_kg"]
cases["drift_m"] = rec["distance_m"][:, -1]
cases["speed_m_s"] = rec["speed_m_s"][:, -1]
cases["angle_deg"] = np.degrees(rec["angle_rad"][:, -1])
cases["rate_rad_s"] = rec["rate_rad_s"][:, -1]
cases["momentum_n_m_s"] = rec["momentum_n_m_s"][:, -1]
cases["held_drift_m"] = 0.5 * cases.force_n / m0 * horizon_s**2
cases["held_dump_n_m_s"] = cases.torque_n_m * horizon_s
cases["t_speed_limit_s"] = [lp.first_crossing(t_rec, rec["speed_m_s"][i], encounter["maximum_relative_speed_m_s"]) for i in range(len(cases))]
cases["t_rate_limit_s"] = [lp.first_crossing(t_rec, rec["rate_rad_s"][i], encounter["maximum_angular_rate_rad_s"]) for i in range(len(cases))]
cases["t_clearance_s"] = [lp.first_crossing(t_rec, rec["distance_m"][i], clearance_margin) for i in range(len(cases))]
cases["held_t_speed_limit_s"] = encounter["maximum_relative_speed_m_s"] * m0 / cases.force_n
cases["held_t_clearance_s"] = np.sqrt(2.0 * clearance_margin * m0 / cases.force_n)
cases.to_csv(TABLES / "leak_dynamics.csv", index=False)
print(f"[leak dynamics] mass lost over the horizon at most {cases.mass_rate_kg_s.max() * horizon_s * 1e3:.3f} g of {m0:.1f} kg; wrote {TABLES / 'leak_dynamics.csv'}", flush=True)

# %% [markdown]
# ### 5.3 Drift & Limits
# Summarize drift, attitude and the time to each encounter limit per rate and condition, worst thruster first; the held-attitude columns assume the attitude control absorbs the torque.

# %%
# Summarize the dynamics.
summary_dyn = cases.sort_values("torque_n_m", ascending=False).groupby(["rate", "condition"]).first().reset_index()
cols = ["rate", "condition", "thruster", "force_n", "torque_n_m", "drift_m", "angle_deg", "rate_rad_s", "held_drift_m", "held_dump_n_m_s", "t_rate_limit_s", "held_t_clearance_s", "held_t_speed_limit_s"]
summary_dyn[cols].to_csv(TABLES / "leak_dynamics_summary.csv", index=False)
for r in summary_dyn.itertuples():
    print(f"[leak drift] {r.rate} {r.condition} worst {r.thruster}: {r.force_n * 1e6:.1f} uN, {r.torque_n_m * 1e6:.1f} uN m; after {horizon_s:.0f} s free {r.drift_m:.3f} m, {r.angle_deg:.2f} deg, {r.rate_rad_s:.2e} rad/s; held {r.held_drift_m:.3f} m; rate limit at {r.t_rate_limit_s:.0f} s, held clearance at {r.held_t_clearance_s:.0f} s", flush=True)
display(summary_dyn[cols].round(6))

# %% [markdown]
# ### 5.4 Response Curves
# Plot distance and rotation for the worst thruster of each condition at the Starling rate, with the encounter limits.

# %%
# Draw the response curves.
print("[leak figure] drift and rotation curves at the Starling rate", flush=True)
figure, axes = plt.subplots(1, 3, figsize=(15, 4.5))
for r in summary_dyn[summary_dyn.rate == "starling_rate"].itertuples():
    i = cases[(cases.rate == r.rate) & (cases.condition == r.condition) & (cases.thruster == r.thruster)].index[0]
    axes[0].plot(t_rec, rec["distance_m"][i], label=r.condition)
    axes[1].plot(t_rec, np.degrees(rec["angle_rad"][i]), label=r.condition)
    axes[2].plot(t_rec, rec["rate_rad_s"][i], label=r.condition)
axes[2].axhline(encounter["maximum_angular_rate_rad_s"], color="#3a3a3a", ls=":", label="encounter rate limit")
for axis, label in zip(axes, ("free drift m", "rotation angle from the start attitude, deg", "rate rad/s"), strict=True):
    axis.set_xlabel("s")
    axis.set_ylabel(label)
    axis.legend(fontsize=7)
figure.suptitle("Inspector free response to a leak at the Starling rate, worst thruster per exhaust condition")
figure.tight_layout()
figure.savefig(FIGURES / "leak_dynamics.png", dpi=110)
(FIGURES / "leak_dynamics.sidecar.json").write_text(summary_dyn[cols].to_json(orient="records", indent=2))
print(f"[leak figure] wrote {FIGURES / 'leak_dynamics.png'}", flush=True)
plt.show()

# %% [markdown]
# ## 6. Free Jet DSMC
# Simulate the inspector gas leaking at the Starling mass rate through a sonic orifice in a diffuse plate into vacuum, axisymmetric in SPARTA on the GPU, for each bracketed orifice diameter. The deck, species files and plate are written from the case record; nothing in them is typed.

# %% [markdown]
# ### 6.1 Cases
# Derive the sonic emission state, stagnation pressure, throat Knudsen number, domain, grid refinement, time steps and particle weight of each diameter.

# %%
# Derive every jet case.
sampler.set_phase("jet_cases")
jet_cases = [lp.jet_case(gas, starling_rate, t_jet, d * 1e-3, KNOBS, SEED) for d in KNOBS["diameters_mm"]]
jet_table = pd.DataFrame([{k: v for k, v in c.items() if k not in ("dts_s", "steps")} | {"total_steps": c["steps"]["settle_coarse"] + sum(c["steps"]["adapt"]) + c["steps"]["settle"] + c["steps"]["sample"]} for c in jet_cases])
jet_table.to_csv(TABLES / "jet_cases.csv", index=False)
for c in jet_cases:
    print(f"[leak jet case] D {c['d_m'] * 1e3:g} mm (bracket, unsourced): p0 {c['p0_pa']:.1f} Pa, Kn* {c['kn_star']:.4f}, {c['levels']} refinement levels, finest {c['finest_cell_m'] * 1e6:.1f} um, dt {c['dts_s'][-1]:.3e} s = {c['dt_over_tau']:.2f} tau*, fnum {c['fnum']:.3g}, {c['orifice_cell_particles']:.1f} particles per finest orifice cell", flush=True)
display(jet_table[["d_m", "p0_pa", "kn_star", "levels", "finest_cell_m", "fnum", "orifice_cell_particles", "total_steps"]])

# %% [markdown]
# ### 6.2 Inlet Discharge Bracket
# The jets impose an ideal sonic throat. Find the reservoir pressure and throat Knudsen number that carry the same mass rate under Liepmann's N2 discharge coefficient (Sharipov and Seleznev Table 28) and under their transitional large-pressure-drop formula, Eq. 4.14, by fixed-point iteration on the rarefaction parameter. Eq. 4.14 was fitted to air and is stated valid only below its rarefaction limit, so each row says whether it is inside that range. The result bounds the inlet; it is not a gate.

# %%
# Bracket the reservoir pressure of every jet case.
dc = config["discharge"]
mu_warm = fact(dc["viscosity"])[dc["viscosity"]["index"]] * 1e-6
t28 = fact(dc["liepmann"])
eq414 = fact(dc["eq414_numerator"]) + fact(dc["eq414_denominator"])
eq414_max = fact(dc["eq414_range"])[0]
print(f"[leak discharge] N2 viscosity {mu_warm * 1e6:.3f} uPa s at {fact(dc['viscosity'])[0]} K against the jet T0 {t_jet:.2f} K; Table 28 at gamma {t28[dc['liepmann']['gamma_index']]} (gas {gas['gamma']:.4f}): A {t28[dc['liepmann']['a_index']]}, G {t28[dc['liepmann']['g_index']]}", flush=True)
print(f"[leak discharge] Eq. 4.14 constants {eq414}, valid below delta {eq414_max:g}, fitted to {fact_text(dc['eq414_gas'])[0]}; ideal sonic reduced rate {lp.ideal_reduced_rate(gas['gamma']):.4f}; {KNOBS['discharge_iter']} iterations", flush=True)
discharge = pd.DataFrame([row for c in jet_cases for row in lp.discharge_bracket(c, gas["mass_kg"], mu_warm, t28[dc["liepmann"]["g_index"]], eq414, eq414_max, KNOBS["discharge_iter"])])
discharge.to_csv(TABLES / "discharge_bracket.csv", index=False)
for r in tqdm(discharge[discharge.relation != "imposed ideal sonic"].itertuples(), desc='leak_plume_v2: Bracket the reservoir pressure of every jet c', leave=False):
    print(f"[leak discharge] D {r.d_m * 1e3:g} mm {r.relation}: reduced rate {r.reduced_rate:.4f}, delta {r.delta:.2f} ({'inside' if r.eq414_in_range else 'outside'} the Eq. 4.14 range), p0 {r.p0_pa:.2f} Pa = {r.p0_ratio:.4f} x imposed, Kn* {r.kn_star:.4f}, residual {r.residual:.1e}", flush=True)
display(discharge.round(4))

# %% [markdown]
# ### 6.3 Runs
# Write each deck into a directory keyed by its case and the binary digest; a completed directory is reused, otherwise SPARTA runs with its log watched on the stall window.

# %%
# Run or reuse every jet case.
sampler.set_phase("jet_runs")
jet_runs = []
for c in tqdm(jet_cases, desc="jet cases"):
    key = hashlib.sha256((json.dumps(c, sort_keys=True, default=float) + binary_sha + json.dumps(lp.species_files(gas)) + lp.deck_text(c) + lp.plate_text(c)).encode()).hexdigest()[:16]
    run = JET / f"d{c['d_m'] * 1e3:g}mm_{key}"
    prior = [Path(root) / run.name for root in JET_CACHE_ROOTS if (Path(root) / run.name / "grid.txt").is_file() and (Path(root) / run.name / "wall.json").is_file()]
    if not (run / "grid.txt").is_file() and prior:
        print(f"[leak jet cache] hit key {key} in prior attempt {prior[0]}; copying the finished field", flush=True)
        shutil.copytree(prior[0], run)
    done = run / "grid.txt"
    if done.is_file() and (run / "wall.json").is_file():
        print(f"[leak jet cache] hit key {key} path {run} age {file_age_s(done):.0f} s; reusing the field", flush=True)
        wall = json.loads((run / "wall.json").read_text())["wall_s"]
    else:
        print(f"[leak jet cache] miss key {key}: writing {run} and running SPARTA", flush=True)
        deck = lp.write_deck(c, gas, run)
        wall = lp.run_sparta(SPARTA_BIN, deck, KNOBS["stall_s"], KNOBS["poll_s"], echo=lambda s: print(s, flush=True))
        (run / "wall.json").write_text(json.dumps({"wall_s": wall, "job": os.environ.get("SLURM_JOB_ID")}))
    log = (run / "log.sparta").read_text().splitlines()
    loops = [float(line.split()[3]) for line in log if line.startswith("Loop time of")]
    moves = [float(line.split("=")[1].split()[0]) for line in log if line.startswith("Particle moves")]
    jet_runs.append({"d_m": c["d_m"], "run": str(run), "key": key, "wall_s": wall, "loop_s": sum(loops), "particle_moves": sum(moves), "moves_per_s": sum(moves) / sum(loops)})
    print(f"[leak jet run] D {c['d_m'] * 1e3:g} mm: wall {wall:.0f} s, {sum(moves):.3g} particle moves, {jet_runs[-1]['moves_per_s']:.3g} moves/s", flush=True)
tenancy.append(co_tenants("after jet runs"))
jet_runs = pd.DataFrame(jet_runs)
jet_runs.to_csv(TABLES / "jet_runs.csv", index=False)
display(jet_runs)

# %% [markdown]
# ### 6.4 Stage Cost
# Split each run's loop time into its stages (coarse settle, each refinement, final settle, sample) from its own SPARTA log, beside the per-step collision probability at the throat, the time step over the sonic collision time, that sets how much collision work each step carries. These measured rates size every later run.

# %%
# Measure the cost of every stage of every jet run.
stage_cost = pd.concat([lp.stage_costs(Path(r.run) / "log.sparta", c) for c, r in zip(jet_cases, jet_runs.itertuples(), strict=True)], ignore_index=True)
stage_cost.to_csv(TABLES / "stage_costs.csv", index=False)
for r in stage_cost.itertuples():
    print(f"[leak stage] D {r.d_m * 1e3:g} mm {r.stage}: level {r.level}, {r.steps} steps in {r.loop_s:.1f} s = {r.s_per_step:.3e} s/step, {r.particles} particles, throat collision probability per step {r.load:.3f}", flush=True)
display(stage_cost.round(5))

# %% [markdown]
# ### 6.5 Fields
# Read each sampled grid and the sampled exit rate, and place every cell relative to the free-jet source point.

# %%
# Load the sampled fields.
as_k = lp.as_constants(fact(config["free_jet_relation"]["constants"]))
fields = {}
for c, r in zip(jet_cases, jet_runs.itertuples(), strict=True):
    grid = lp.cell_geometry(lp.read_grid_dump(Path(r.run) / "grid.txt"), c["d_m"], as_k)
    bnd = lp.sampled_exits(Path(r.run) / "log.sparta")
    fields[c["d_m"]] = (grid, bnd)
    print(f"[leak jet field] D {c['d_m'] * 1e3:g} mm: {len(grid)} cells, mean particles per cell {grid['f_ave[1]'].mean():.1f}, sampled window {bnd}", flush=True)
print(f"[leak jet relation] Ashkenas-Sherman Table 1 for gamma 1.40: {as_k}", flush=True)

# %% [markdown]
# ## 7. Jet Verification
# Compare each field with the published far-field relations, with the stagnation density set by the measured net mass rate, and close the mass balance through nested control surfaces.

# %% [markdown]
# ### 7.1 Mass Conservation
# The total exit rate SPARTA counts must equal its emission rate in steady state, and the outflow through every control box must equal the outflow through the far boundaries, both from the sampled momentum density; the difference between total exits and far outflow is the backflow into the orifice.

# %%
# Close the mass balance.
sampler.set_phase("verification")
mass_rows = []
for c in tqdm(jet_cases, desc='leak_plume_v2: Close the mass balance', leave=False):
    grid, bnd = fields[c["d_m"]]
    tol = 1e-3 * c["finest_cell_m"]
    exits_total = bnd["nexitave"] * c["fnum"] * gas["mass_kg"] / c["dts_s"][-1]
    far = lp.plane_flux(grid, c["lx_m"], c["ly_m"], tol) + lp.cylinder_flux(grid, c["ly_m"], c["lx_m"], tol)
    row = {"d_m": c["d_m"], "emit_expected_kg_s": c["expected_emit_kg_s"], "exits_total_kg_s": exits_total, "backflow_kg_s": exits_total - far, "far_exits_kg_s": far}
    for x_d, r_d in zip(KNOBS["control_x_d"], KNOBS["control_r_d"], strict=True):
        x, rc = x_d * c["d_m"], r_d * c["d_m"]
        row[f"box_{x_d:g}x{r_d:g}_kg_s"] = lp.plane_flux(grid, x, rc, tol) + lp.cylinder_flux(grid, rc, x, tol)
    mass_rows.append(row)
    print(f"[leak mass] D {c['d_m'] * 1e3:g} mm: emitted {row['emit_expected_kg_s']:.4e}, exits {row['exits_total_kg_s']:.4e} (backflow {row['backflow_kg_s'] / row['exits_total_kg_s']:.2%}), far {far:.4e} kg/s; boxes {[round(v / far, 4) for k, v in row.items() if k.startswith('box_')]} x far", flush=True)
mass = pd.DataFrame(mass_rows)
mass.to_csv(TABLES / "mass_balance.csv", index=False)
display(mass)

# %% [markdown]
# ### 7.2 Far-Field Decay
# Bin the near-axis cone by distance from the source point and fit the decay exponent, the validated far-field check. The DSMC density against Eq. 1 and the far-cone rotational temperature are reported only: the relation assumes rotational equilibrium and the DSMC gas freezes rotation.

# %%
# Compare the centerline far field with the relation.
axis_rows, decay = [], {}
for c, m in zip(jet_cases, mass_rows, strict=True):
    grid, _ = fields[c["d_m"]]
    rho0 = lp.stagnation_density(m["far_exits_kg_s"], c["d_m"], c["u_star_m_s"], c["gamma"])
    grid["rho_as"] = lp.as_density(grid.xc, grid.yc, c["d_m"], rho0, as_k, c["gamma"])
    r_lo, r_hi = max(KNOBS["fit_r_min_d"], as_k["xmin_d"]) * c["d_m"], KNOBS["fit_r_max_frac"] * c["lx_m"]
    cone = grid[(grid.theta_rad < math.radians(KNOBS["axis_deg"])) & (grid.r_src_m >= r_lo) & (grid.r_src_m <= r_hi)].copy()
    edges = np.geomspace(r_lo, r_hi, KNOBS["radial_bins"] + 1)
    cone["bin"] = np.digitize(cone.r_src_m, edges) - 1
    b = cone.groupby("bin").apply(lambda g: pd.Series({"r_m": np.average(g.r_src_m, weights=g.volume_m3), "rho_dsmc": np.average(g["f_ave[3]"], weights=g.volume_m3), "rho_as": np.average(g.rho_as, weights=g.volume_m3), "cells": len(g)}), include_groups=False)
    b["ratio"] = b.rho_dsmc / b.rho_as
    slope = float(np.polyfit(np.log(b.r_m), np.log(b.rho_dsmc), 1)[0])
    decay[c["d_m"]] = b
    # an equilibrium expansion reaches the limiting speed with the internal modes drained; the outer half of the cone shows how far the DSMC gas got
    outer = cone[cone.r_src_m >= np.sqrt(r_lo * r_hi)]
    w = outer.volume_m3 * outer["f_ave[3]"]
    u_far, t_far, trot_far = (float(np.average(outer[col], weights=w)) for col in ("f_ave[4]", "f_ave[9]", "f_ave[8]"))
    axis_rows.append({"d_m": c["d_m"], "kn_star": c["kn_star"], "rho0_kg_m3": rho0, "slope": slope, "median_ratio": float(b.ratio.median()), "max_abs_dev": float((b.ratio - 1).abs().max()), "bins": len(b),
                      "u_far_over_u_lim": u_far / c["u_lim_m_s"], "t_far_k": t_far, "trot_far_k": trot_far, "t_star_k": c["t_star_k"]})
    print(f"[leak decay] D {c['d_m'] * 1e3:g} mm Kn* {c['kn_star']:.4f}: rho0 {rho0:.4e} kg/m3, decay exponent {slope:.3f}, DSMC over relation median {b.ratio.median():.3f}, max deviation {(b.ratio - 1).abs().max():.3f} over {len(b)} bins", flush=True)
    print(f"[leak decay] D {c['d_m'] * 1e3:g} mm far cone: axial speed {u_far:.1f} m/s = {u_far / c['u_lim_m_s']:.3f} of the limiting {c['u_lim_m_s']:.1f} m/s, T {t_far:.1f} K, Trot {trot_far:.1f} K against the sonic {c['t_star_k']:.1f} K", flush=True)
axis_table = pd.DataFrame(axis_rows)
axis_table.to_csv(TABLES / "far_field_axis.csv", index=False)
display(axis_table.round(4))

# %% [markdown]
# ### 7.3 Angular Law
# At fixed distance from the source point, compare the polar profile of density with Eq. 3, normalized by the near-axis ratio so only the shape is judged. Reported, not gated.

# %%
# Compare the angular profile with the relation.
ang_rows, profiles = [], {}
for c, a in tqdm(zip(jet_cases, axis_rows, strict=True), desc='leak_plume_v2: Compare the angular profile with the relation', leave=False):
    grid, _ = fields[c["d_m"]]
    r_lo, r_hi = max(KNOBS["fit_r_min_d"], as_k["xmin_d"]) * c["d_m"], KNOBS["fit_r_max_frac"] * c["lx_m"]
    shell = grid[(grid.r_src_m >= r_lo) & (grid.r_src_m <= r_hi) & (grid.theta_rad <= math.radians(KNOBS["angle_max_deg"]))].copy()
    shell["bin"] = np.digitize(np.degrees(shell.theta_rad), np.linspace(0.0, KNOBS["angle_max_deg"], KNOBS["angle_bins"] + 1)) - 1
    p = shell.groupby("bin").apply(lambda g: pd.Series({"theta_deg": np.degrees(np.average(g.theta_rad, weights=g.volume_m3)), "ratio": np.average(g["f_ave[3]"], weights=g.volume_m3) / np.average(g.rho_as, weights=g.volume_m3)}), include_groups=False)
    p["shape"] = p.ratio / a["median_ratio"]
    profiles[c["d_m"]] = p
    ang_rows.append({"d_m": c["d_m"], "max_shape_dev": float((p["shape"] - 1).abs().max()), "bins": len(p)})
    print(f"[leak angular] D {c['d_m'] * 1e3:g} mm: angular shape against cos^2(pi theta / 2 phi), phi {as_k['phi']}: max deviation {ang_rows[-1]['max_shape_dev']:.3f} over {len(p)} bins to {KNOBS['angle_max_deg']} deg", flush=True)
ang_table = pd.DataFrame(ang_rows)
ang_table.to_csv(TABLES / "far_field_angular.csv", index=False)
display(ang_table.round(4))

# %% [markdown]
# ### 7.4 Field Figures
# Draw each density field beside the relation, the centerline decay with the inverse-square slope, and the angular profiles.

# %%
# Draw the verification figures.
print(f"[leak figure] density fields, decay and angular profiles for {len(jet_cases)} cases", flush=True)
figure, axes = plt.subplots(2, len(jet_cases), figsize=(5.5 * len(jet_cases), 9), squeeze=False)
for j, c in enumerate(jet_cases):
    grid, _ = fields[c["d_m"]]
    # volume-weighted resampling onto the base grid, so refined cells average into their parents
    bins = (np.linspace(0.0, c["lx_m"], c["nx"] + 1), np.linspace(0.0, c["ly_m"], c["ny"] + 1))
    mass_map = np.histogram2d(grid.xc, grid.yc, bins=bins, weights=grid["f_ave[3]"] * grid.volume_m3)[0]
    vol_map = np.histogram2d(grid.xc, grid.yc, bins=bins, weights=grid.volume_m3)[0]
    rel_map = np.histogram2d(grid.xc, grid.yc, bins=bins, weights=grid.rho_as * grid.volume_m3)[0]
    with np.errstate(divide="ignore", invalid="ignore"):
        log_d, log_r = np.log10(mass_map / vol_map), np.log10(rel_map / vol_map)
    lo, hi = np.nanpercentile(log_d[np.isfinite(log_d)], [2, 99.5])
    ext = [0.0, c["lx_m"] / c["d_m"], 0.0, c["ly_m"] / c["d_m"]]
    sc = axes[0, j].imshow(log_d.T, origin="lower", extent=ext, cmap="magma", vmin=lo, vmax=hi, aspect="auto")
    axes[0, j].contour(log_r.T, levels=np.linspace(lo, hi, 7), colors="#76b900", linewidths=0.8, extent=ext)
    axes[0, j].contour(log_d.T, levels=np.linspace(lo, hi, 7), colors="white", linewidths=0.5, linestyles="dashed", extent=ext)
    axes[0, j].set_title(f"D {c['d_m'] * 1e3:g} mm: log10 density kg/m3, DSMC (dashed) and Eq. 1 x Eq. 3 (green)", fontsize=8)
    axes[0, j].set_xlabel("x / D")
    axes[0, j].set_ylabel("r / D")
    figure.colorbar(sc, ax=axes[0, j], fraction=0.04)
    b, p = decay[c["d_m"]], profiles[c["d_m"]]
    axes[1, j].loglog(b.r_m / c["d_m"], b.rho_dsmc, "o", color="#76b900", label="DSMC near-axis cone")
    axes[1, j].loglog(b.r_m / c["d_m"], b.rho_as, "-", color="#3a3a3a", label="Eq. 1 isentropic")
    axes[1, j].set_xlabel("R / D from the source point")
    axes[1, j].set_ylabel("density kg/m3")
    inset = axes[1, j].inset_axes([0.55, 0.55, 0.42, 0.4])
    inset.plot(p.theta_deg, p["shape"], "o-", color="#76b900")
    inset.axhline(1.0, color="#3a3a3a", ls=":")
    inset.set_title("angular shape / Eq. 3", fontsize=7)
    axes[1, j].legend(fontsize=7, loc="lower left")
figure.tight_layout()
figure.savefig(FIGURES / "jet_verification.png", dpi=110)
(FIGURES / "jet_verification.sidecar.json").write_text(json.dumps({"axis": axis_rows, "angular": ang_rows, "mass": mass_rows, "relation": as_k}, indent=2, default=float))
print(f"[leak figure] wrote {FIGURES / 'jet_verification.png'}", flush=True)
plt.show()

# %% [markdown]
# ## 8. Channel Signatures
# State what each inspector channel sees of a leak: the dynamics from section 5, the gas column along its lines of sight from the verified field, the range channel and the infrared channel.

# %% [markdown]
# ### 8.1 Column Density Normal To The Jet
# Integrate the DSMC number density along lines of sight normal to the jet axis inside the domain and compare with the relation; the ratio inherits the unvalidated near-axis comparison and is reported only.

# %%
# Compute the normal column densities.
col_rows = []
for c in tqdm(jet_cases, desc='leak_plume_v2: Compute the normal column densities', leave=False):
    grid, _ = fields[c["d_m"]]
    for x_d in KNOBS["control_x_d"]:
        x = x_d * c["d_m"]
        r = np.linspace(0.0, c["ly_m"], KNOBS["los_samples"])
        n_as = lp.as_density(np.full_like(r, x), r, c["d_m"], axis_rows[jet_cases.index(c)]["rho0_kg_m3"], as_k, c["gamma"]) / gas["mass_kg"]
        col_rows.append({"d_m": c["d_m"], "x_d": x_d, "column_dsmc_m2": lp.column_density(grid, x), "column_relation_m2": float(2.0 * np.trapezoid(n_as, r))})
columns = pd.DataFrame(col_rows)
columns["ratio"] = columns.column_dsmc_m2 / columns.column_relation_m2
columns.to_csv(TABLES / "column_density_normal.csv", index=False)
print(f"[leak column] normal columns at x/D {KNOBS['control_x_d']}: DSMC over relation {columns.ratio.round(3).tolist()}", flush=True)
display(columns)

# %% [markdown]
# ### 8.2 Inspector Lines Of Sight
# Place each orifice's DSMC-calibrated far field, the relation scaled by that case's measured near-axis ratio, at every thruster along its exhaust axis and integrate it along each navigation camera's optical axis out to the survey clearance, for each flight leak rate. Beyond the fit window the field keeps the inverse-square decay; its stated uncertainty is the measured decay-exponent deviation applied beyond the fit window, either sign, and the case's largest mass-balance deviation. The angular shape enters as the relation's law and is unvalidated; its measured deviation is reported beside the band, and the spread between the two orifices is reported as the diameter sensitivity.

# %%
# Integrate the plume along the camera lines of sight with its uncertainty band.
sampler.set_phase("signatures")
los_rows, bands = [], []
for c, a, g, m in zip(jet_cases, axis_rows, ang_rows, mass_rows, strict=True):
    d = c["d_m"]
    r_cal = KNOBS["fit_r_max_frac"] * c["lx_m"]
    dev = abs(a["slope"] + 2.0)
    eps = max([abs(m["exits_total_kg_s"] / m["emit_expected_kg_s"] - 1)] + [abs(v / m["far_exits_kg_s"] - 1) for k, v in m.items() if k.startswith("box_")])
    bands.append({"d_m": d, "fit_window_outer_m": r_cal, "slope_dev": dev, "mass_dev": eps, "near_axis_ratio": a["median_ratio"], "angular_shape_dev_unvalidated": g["max_shape_dev"]})
    print(f"[leak los] D {d * 1e3:g} mm: calibration ratio {a['median_ratio']:.3f}, fit window to {r_cal * 1e3:.1f} mm, exponent deviation {dev:.4f}, mass deviation {eps:.4f}, angular shape deviation {g['max_shape_dev']:.3f} (unvalidated)", flush=True)
    for rate_label, mdot in tqdm(rates.items(), desc=f"lines of sight D {d * 1e3:g} mm"):
        rho0 = lp.stagnation_density(mdot, d, c["u_star_m_s"], c["gamma"])
        for cam in inspector["spec"]["camera"]["mounts"]:
            origin, look = np.array(cam["position_body_m"], dtype=float), np.array(cam["optical_axis_body"], dtype=float)
            for t in inspector["thrusters"].itertuples():
                axis = np.array([t.ex, t.ey, t.ez]) / np.linalg.norm([t.ex, t.ey, t.ez])
                source = np.array([t.px, t.py, t.pz]) + as_k["x0_d"] * d * axis
                band = {}
                for name, s in (("low", -dev), ("mid", 0.0), ("high", dev)):
                    # the decay beyond the fit window carries the measured exponent deviation; inside it the calibrated field stands
                    model = lambda x, r, s=s, rho0=rho0: float(a["median_ratio"]) * lp.as_density(x, r, d, rho0, as_k, c["gamma"]) / gas["mass_kg"] * np.maximum(np.hypot(x, r) / r_cal, 1.0) ** s  # noqa: E731
                    band[name], closest = lp.line_of_sight_column(origin, look / np.linalg.norm(look), encounter["survey_surface_clearance_m"], source, axis, model, KNOBS["los_samples"])
                los_rows.append({"d_m": d, "rate": rate_label, "camera": cam["name"], "thruster": t.name, "column_m2": band["mid"], "column_low_m2": band["low"] * (1 - eps), "column_high_m2": band["high"] * (1 + eps),
                                 "closest_m": closest, "near_field": closest < as_k["xmin_d"] * d, "inside_fit_window": closest < r_cal})
los = pd.DataFrame(los_rows)
los["rel_low"], los["rel_high"] = los.column_low_m2 / los.column_m2 - 1, los.column_high_m2 / los.column_m2 - 1
los.to_csv(TABLES / "line_of_sight_columns.csv", index=False)
bands = pd.DataFrame(bands)
bands.to_csv(TABLES / "column_uncertainty.csv", index=False)
top = los.sort_values("column_m2", ascending=False).groupby(["d_m", "rate"]).head(1)
print(f"[leak los] {len(los)} orifice-rate-camera-thruster lines to {encounter['survey_surface_clearance_m']} m; {int(los.near_field.sum())} pass inside the near field, {int(los.inside_fit_window.sum())} inside the fit window", flush=True)
for r in top.itertuples():
    print(f"[leak los] D {r.d_m * 1e3:g} mm {r.rate} {r.camera} through {r.thruster}: column {r.column_m2:.3e} molecules/m2, band {r.column_low_m2:.3e} to {r.column_high_m2:.3e} ({r.rel_low:+.3f}, {r.rel_high:+.3f}), closest {r.closest_m:.3f} m", flush=True)
spread = los[los.column_m2 > 0].pivot_table(index=["rate", "camera", "thruster"], columns="d_m", values="column_m2")
orifice_spread = (spread.max(axis=1) / spread.min(axis=1)).dropna() if spread.shape[1] > 1 else pd.Series(dtype=float)
if len(orifice_spread):
    print(f"[leak los] orifice sensitivity over {len(orifice_spread)} lines seen by every orifice: largest over smallest column median {orifice_spread.median():.3f}, max {orifice_spread.max():.3f}", flush=True)
display(bands.round(5))
display(top)

# %% [markdown]
# ### 8.3 Range & Infrared
# The range channel returns surfaces; the jet is not a surface and the inspector specification certifies no lidar channel. The infrared statement comes from the cited source; a condensate would change it, and none is modelled.

# %%
# State the range and infrared signatures.
ir = fact_text(config["jet_gas"]["infrared"])[0]
signatures = pd.DataFrame([
    {"channel": "dynamics", "signature": f"body-fixed force up to {cases[cases.rate == 'starling_rate'].force_n.max() * 1e6:.1f} uN and torque up to {cases[cases.rate == 'starling_rate'].torque_n_m.max() * 1e6:.1f} uN m at the Starling rate", "evidence": "tables/leak_dynamics.csv"},
    {"channel": "range", "signature": "no return: the jet is not a surface and no lidar channel is certified", "evidence": f"{spec_path} other_visible_sensors"},
    {"channel": "optical column", "signature": f"largest camera-line column {los.column_m2.max():.3e} molecules/m2 (band {los.loc[los.column_m2.idxmax(), 'column_low_m2']:.3e} to {los.loc[los.column_m2.idxmax(), 'column_high_m2']:.3e}) at D {los.loc[los.column_m2.idxmax(), 'd_m'] * 1e3:g} mm; optical depth needs a scattering cross-section, not sourced", "evidence": "tables/line_of_sight_columns.csv"},
    {"channel": "LWIR", "signature": f"none from the gas: '{ir}' ({config['jet_gas']['infrared']['source']}); a condensate source is not modelled", "evidence": "tables/input_facts.csv"}])
signatures.to_csv(TABLES / "signatures.csv", index=False)
print(f"[leak signatures] {len(signatures)} channels; infrared statement '{ir}'; other visible sensors '{inspector['spec']['camera'].get('other_visible_sensors', 'not stated')}'", flush=True)
display(signatures)

# %% [markdown]
# ## 9. Gaps, Gates & Summary
# Record what the inputs do not settle, evaluate the gates, plot the compute use and write the summary.

# %% [markdown]
# ### 9.1 Gaps & Gates
# Gate the validated set: the flight force from its mass rate, and for each jet case the decay exponent and the mass balance. Report the unvalidated set beside it without a verdict: the near-axis density and angular shape against the relation, and the far-cone rotational over translational temperature.

# %%
# Record the gaps and evaluate the gates.
gaps = pd.DataFrame([
    {"item": "Starling propellant", "finding": f"the Starling leak is {fact_text({'source': 'stevenson_2024', 'fact': 'propellant'})[0]} vapour, not the inspector gas", "consequence": "the flight check uses the propellant's NIST properties; the rate is carried to the inspector gas as a mass rate"},
    {"item": "orifice diameter", "finding": "no flight leak publishes its orifice or crack size", "consequence": f"bracket {KNOBS['diameters_mm']} mm run, {ESTIMATE_MM} mm estimated only, all unsourced; the far field depends on the mass rate, the near field and Knudsen number on the diameter"},
    {"item": "inlet discharge", "finding": f"the jets impose an ideal sonic throat; Liepmann and Eq. 4.14 need {discharge[discharge.relation != 'imposed ideal sonic'].p0_ratio.min():.3f} to {discharge[discharge.relation != 'imposed ideal sonic'].p0_ratio.max():.3f} x the imposed reservoir pressure for the same mass rate", "consequence": "a bracket on the reservoir pressure and throat Knudsen number; the far field is set by the mass rate and is not moved by it"},
    {"item": "near-axis density, angular shape, freeze-out", "finding": "no open source checks an N2 jet's near-axis density, angular shape or rotational freeze-out at these throat Knudsen numbers", "consequence": "reported beside the gates, never gated; the line-of-sight band carries the angular shape as the relation's law"},
    {"item": "inspector gas temperature", "finding": "no inspector or CryoSat gas temperature is published", "consequence": "the Starling coldest tested and operational temperatures are carried over as a bracket"},
    {"item": "CryoSat leak history", "finding": "only the total loss, the detection year and the stop date are published", "consequence": "the rate is a derived bracket of two means"},
    {"item": "free-jet source point", "finding": "the report's text says x0 is measured in orifice radii while Table 1 and Eq. 1 use x0/D", "consequence": "x0/D is used; the far field beyond x_min is insensitive to it"},
    {"item": "scattering cross-section", "finding": "no Rayleigh cross-section of the gas is in the catalog", "consequence": "column densities are reported, optical depths are not"},
    {"item": "condensation", "finding": "no clustering or condensate relation is in the catalog", "consequence": "the infrared statement holds for the gas alone"},
    {"item": "target-side leaks", "finding": "no target propellant or pressurant plume source is in the lane catalog", "consequence": "target leaks are a named gap for lane L1's catalog"}])
gaps.to_csv(TABLES / "gaps.csv", index=False)
momentum = check[check.condition == "sonic_momentum"]
gate_rows = [{"class": "validated", "gate": f"flight force from its rate, sonic momentum, T0 {r.t0_k} K", "value": abs(r.ratio - 1), "tolerance": KNOBS["force_tol"]} for r in momentum.itertuples()]
for a, g, m in tqdm(zip(axis_rows, ang_rows, mass_rows, strict=True), desc='leak_plume_v2: Record the gaps and evaluate the gates', leave=False):
    tag = f"D {a['d_m'] * 1e3:g} mm"
    gate_rows += [{"class": "validated", "gate": f"{tag} far-field decay exponent against -2", "value": abs(a["slope"] + 2.0), "tolerance": KNOBS["slope_tol"]},
                  {"class": "validated", "gate": f"{tag} exits against emission", "value": abs(m["exits_total_kg_s"] / m["emit_expected_kg_s"] - 1), "tolerance": KNOBS["mass_tol"]}]
    gate_rows += [{"class": "validated", "gate": f"{tag} {k} against far exits", "value": abs(v / m["far_exits_kg_s"] - 1), "tolerance": KNOBS["mass_tol"]} for k, v in m.items() if k.startswith("box_")]
    gate_rows += [{"class": "unvalidated", "gate": f"{tag} near-axis density against Eq. 1", "value": abs(a["median_ratio"] - 1.0), "tolerance": KNOBS["density_tol"]},
                  {"class": "unvalidated", "gate": f"{tag} angular shape against Eq. 3", "value": g["max_shape_dev"], "tolerance": KNOBS["density_tol"]},
                  {"class": "unvalidated", "gate": f"{tag} far-cone Trot over T (freeze-out)", "value": a["trot_far_k"] / a["t_far_k"], "tolerance": float("nan")}]
gates = pd.DataFrame(gate_rows)
gates["pass"] = (gates.value <= gates.tolerance).where(gates["class"] == "validated")
gates.to_csv(TABLES / "gates.csv", index=False)
gated = gates[gates["class"] == "validated"]
valid = [a["d_m"] for a in axis_rows if gated[gated.gate.str.startswith(f"D {a['d_m'] * 1e3:g} mm ")]["pass"].astype(bool).all()]
gpu_h = jet_runs.wall_s.sum() / 3600.0
throughput = {"particle_moves_per_s": float(jet_runs.particle_moves.sum() / jet_runs.loop_s.sum()), "valid_cases": len(valid), "gpu_hours": gpu_h, "valid_cases_per_gpu_hour": len(valid) / gpu_h if gpu_h else float("nan")}
print(f"[leak gates] validated gates passed {int(gated['pass'].astype(bool).sum())} of {len(gated)}; {int((gates['class'] == 'unvalidated').sum())} unvalidated rows reported without a verdict; valid jet cases {valid}; throughput {throughput}", flush=True)
for r in gates[gates["class"] == "unvalidated"].itertuples():
    print(f"[leak reported] {r.gate}: {r.value:.4f} (reference tolerance {r.tolerance}, not gated)", flush=True)
display(gaps)
display(gates.round(5))

# %% [markdown]
# ### 9.2 Cost Of The 0.25 mm Orifice
# Derive the case each estimated diameter would run and price each of its stages from this run's measured stage rates two ways: level-matched, where a stage costs per step what the measured stages on the same grid level cost, and load-matched, where seconds per step follow a log-linear fit in the per-step throat collision probability. First predict each measured case from the other measured cases, so the two mappings are checked against a real run before either is used.

# %%
# Check both mappings on the measured cases, then estimate the cases not run.
cost_checks = []
for c in jet_cases:
    others = stage_cost[stage_cost.d_m != c["d_m"]]
    if others.empty:
        print(f"[leak cost check] D {c['d_m'] * 1e3:g} mm: no other measured case in this run to predict it from", flush=True)
        continue
    pred, _ = lp.estimate_stage_costs(c, others)
    measured = float(stage_cost[stage_cost.d_m == c["d_m"]].loop_s.sum())
    cost_checks.append({"d_m": c["d_m"], "measured_s": measured, "level_matched_s": float(pred.level_matched_s.sum()), "load_matched_s": float(pred.load_matched_s.sum())})
    print(f"[leak cost check] D {c['d_m'] * 1e3:g} mm predicted from {sorted(others.d_m.unique() * 1e3)} mm: measured {measured:.0f} s, level-matched {cost_checks[-1]['level_matched_s']:.0f} s, load-matched {cost_checks[-1]['load_matched_s']:.0f} s", flush=True)
cost_checks = pd.DataFrame(cost_checks)
cost_checks.to_csv(TABLES / "stage_cost_checks.csv", index=False)
estimates = {}
for d in tqdm(ESTIMATE_MM, desc='leak_plume_v2: Check both mappings on the measured cases, th', leave=False):
    target = lp.jet_case(gas, starling_rate, t_jet, d * 1e-3, KNOBS, SEED)
    est, fit = lp.estimate_stage_costs(target, stage_cost)
    est.to_csv(TABLES / f"stage_cost_estimate_d{d:g}mm.csv", index=False)
    totals = {k: float(est[k].sum()) for k in ("level_matched_s", "load_matched_s")}
    estimates[d] = {"levels": target["levels"], "kn_star": target["kn_star"], "steps": int(est.steps.sum()), "fit": fit, **totals, "gpu_hours": {k: v / 3600.0 for k, v in totals.items()}, "extrapolated_stages": est[est.extrapolated].stage.tolist()}
    print(f"[leak estimate] D {d:g} mm (not run): Kn* {target['kn_star']:.4f}, {target['levels']} levels, {int(est.steps.sum())} steps; fit slope {fit['slope']:.3f} over loads {fit['load_range'][0]:.3f} to {fit['load_range'][1]:.3f}", flush=True)
    for r in est.itertuples():
        print(f"[leak estimate] D {d:g} mm {r.stage}: level {r.level}, {r.steps} steps, load {r.load:.3f}{' (extrapolated)' if r.extrapolated else ''}: level-matched {r.level_matched_s:.0f} s, load-matched {r.load_matched_s:.0f} s", flush=True)
    print(f"[leak estimate] D {d:g} mm total: level-matched {totals['level_matched_s']:.0f} s = {totals['level_matched_s'] / 3600:.3f} GPU-h, load-matched {totals['load_matched_s']:.0f} s = {totals['load_matched_s'] / 3600:.3f} GPU-h on this allocation", flush=True)
    display(est.round(3))
display(cost_checks)

# %% [markdown]
# ### 9.3 Compute Usage & Summary
# Plot CPU, memory, device utilization, device memory, disk and network over the run, shaded by phase, and print the summary.

# %%
# Stop the sampler, draw the compute figure and write the run summary.
print("[leak compute] stopping the sampler and drawing the compute figure", flush=True)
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
(OUTPUT_ROOT / "co_tenancy.json").write_text(json.dumps(tenancy, indent=2))
display(phase_cost)
summary = {"gates_passed": int(gated["pass"].astype(bool).sum()), "gates": len(gated), "reported_unvalidated": gates[gates["class"] == "unvalidated"].to_dict(orient="records"), "valid_cases_mm": [v * 1e3 for v in valid],
           "flight_check": check.to_dict(orient="records"), "dynamics": summary_dyn[cols].to_dict(orient="records"), "discharge": discharge.to_dict(orient="records"),
           "jet_axis": axis_rows, "jet_angular": ang_rows, "mass_balance": mass_rows, "column_uncertainty": bands.to_dict(orient="records"), "top_columns": top.to_dict(orient="records"),
           "orifice_spread_median": float(orifice_spread.median()) if len(orifice_spread) else None, "orifice_spread_max": float(orifice_spread.max()) if len(orifice_spread) else None,
           "stage_costs": stage_cost.to_dict(orient="records"), "cost_checks": cost_checks.to_dict(orient="records"), "estimates": estimates,
           "throughput": throughput, "co_tenancy": str(OUTPUT_ROOT / "co_tenancy.json"), "run_mode": RUN_MODE, "jets": jet_runs.to_dict(orient="records"),
           "sources_attempt": str(SOURCES_ATTEMPT), "inspector_spec": str(spec_path), "inspector_sha256": inspector["sha256"], "sparta_sha256": binary_sha,
           "elapsed_s": round(time.perf_counter() - started, 1), "attempt": str(ATTEMPT_ROOT)}
(OUTPUT_ROOT / "run_summary.json").write_text(json.dumps(summary, indent=2, default=float))
print(f"[leak_plume_v2 done] gates={summary['gates_passed']}/{summary['gates']} valid jet cases={len(valid)} elapsed={summary['elapsed_s']}s checkpoints={JET}", flush=True)
plt.show()
