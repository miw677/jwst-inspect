# %% [markdown]
# # 1. Meteoroid Impact Environment
# Build the meteoroid impactor environment of each target on the GPU from cataloged NASA sources (the Grün mass spectrum and the speed and density distributions of NASA TM 4527), fit its absolute rate to the flight record (the impacts Moorhead et al. counted on JWST over seventeen months above their to-date threshold), test the spectrum shape of the fitted model against the largest recorded impact energy, and derive per target the impact energies exceeded once per mission-year, once per ten years and beyond, with the expected count per inspection episode.
#
# ## Contents
# - [1. Meteoroid Impact Environment](#1-meteoroid-impact-environment)
# - [2. Setup & Parameters](#2-setup--parameters)
# - [3. Inputs](#3-inputs)
# - [4. Environment Model Checks](#4-environment-model-checks)
# - [5. Impact Rates By Attitude](#5-impact-rates-by-attitude)
# - [6. Normalisation & Gates](#6-normalisation--gates)
# - [7. Recurrence & Severity](#7-recurrence--severity)
# - [8. Impactor Samples](#8-impactor-samples)
# - [9. Gaps, Gates & Summary](#9-gaps-gates--summary)
#
# **Goal:** fit the absolute impact rate to the full JWST flight record and decide whether the fitted spectrum carries the largest recorded energy before its energies set the physical severity scale of the v3 fault registries.
# **Deliverables:** rate maps over pointing, the un-normalised comparison, the normalisation constant with its exact interval, the gating largest-energy test, the non-gating Rigby count and first-months share, exceedance curves and the recurrence-band energies per target and attitude before and after normalisation, the expected impacts per inspection episode, proposed `impact_severity_v3.yaml` per target, sampled impactors with mass, speed, direction and density, figures with sidecars, and a compute plot.
# **Acceptance:** the Moorhead largest-energy estimate lies inside the central interval of the largest-of-N distribution at the configured confidence; the absolute rate is fitted to the flight record, so no gate tests absolute flux; the non-gating rows are reported with their numbers; a miss is reported and never tuned.

# %% [markdown]
# ## 2. Setup & Parameters
# Load the libraries, read the knobs, assert the scheduled GPU and start the compute sampler.

# %% [markdown]
# ### 2.1 Imports
# Load the file, table, statistics, plotting and GPU array libraries this notebook uses.

# %%
# Load the libraries this experiment uses, each with its role.
print('[impact_environment_v1] Load the libraries this experiment uses, each with its role', flush=True)
import ast  # matched fact text
import json  # sidecars and the summary
import os  # documented knobs
import subprocess  # device query
import sys  # interpreter version
import time  # elapsed time
from pathlib import Path  # artifact paths

import cupy as cp  # GPU arrays, cuBLAS products and the counter-based draws
import matplotlib.pyplot as plt  # curves, maps and histograms
import numpy as np  # host arrays
import pandas as pd  # tables
import psutil  # host resources
import yaml  # target configs
from dateutil import parser as dateparser  # the Rigby window dates
from dateutil.relativedelta import relativedelta  # calendar-month offsets of the normalisation window
from IPython.display import display  # tables in the executed notebook
from scipy.stats import binom, poisson  # stationarity test and exact Poisson tails
from tqdm.auto import tqdm  # loop progress

import dtlib  # package root
from dtlib import impact_env as ie  # the environment sampler
from dtlib import telemetry  # background compute sampler

print(f"[env imports] python={sys.version.split()[0]} numpy={np.__version__} pandas={pd.__version__} cupy={cp.__version__} impact_env={ie.__file__}", flush=True)

# %% [markdown]
# ### 2.2 Parameters
# The sampler knobs come from `impact_env`; the inputs, targets, gate and threshold knobs follow. The threshold default is the measurable impact energy Moorhead et al. state.

# %%
# Resolve the parameters and the output tree.
PACKAGE_ROOT = Path(dtlib.__file__).resolve().parents[2]
RUN_MODE = os.environ.get("DT_RUN_MODE", "full")
SEED = int(os.environ.get("DT_SEED", "50"))
ATTEMPT_ROOT = Path(os.environ["DT_ATTEMPT_ROOT"])
SOURCES_ATTEMPT = Path(os.environ["DT_DAMAGE_SOURCES_ATTEMPT"])  # the damage_sources_v1 attempt of config/damage/sources_environment_v1.yaml
KNOBS = ie.env_knobs(RUN_MODE)
TARGETS = os.environ.get("DT_ENV_TARGETS", "jwst,roman").split(",")
TARGET_CONFIG = os.environ.get("DT_ENV_TARGET_CONFIG", "impact_environment_v1.yaml")  # file under config/targets/<target>/
THRESHOLD_J = float(os.environ.get("DT_IMPACT_ENERGY_THRESHOLD_J", "1"))  # Moorhead et al. 2023: impacts of about 1 J are measurable
POISSON_CL = float(os.environ.get("DT_GATE_POISSON_CL", "0.95"))  # confidence level of the exact interval
NORM_THRESHOLD = os.environ.get("DT_ENV_NORM_THRESHOLD", "kmin_to_date")  # kmin_to_date: the Moorhead kmin of the seventeen-month count; knob: DT_IMPACT_ENERGY_THRESHOLD_J
BAND_RECURRENCE_YEARS = [float(y) for y in os.environ.get("DT_ENV_BAND_RECURRENCE_YEARS", "1,10,100").split(",")]  # severity bands: the energy exceeded once per this many mission-years
CONTRACT = os.environ.get("DT_MISSION_CONTRACT", "interface/v2/mission_contract_v1.yaml")  # source of the inspection-episode horizon
HORIZON_IDS = os.environ.get("DT_ENV_HORIZON_IDS", "mission_horizon,mission_horizon_sensitivity_min,mission_horizon_sensitivity_max").split(",")  # contract quantities read as episode lengths
SEVERITY_FILE = os.environ.get("DT_ENV_SEVERITY_FILE", "impact_severity_v3.yaml")  # proposed severity inputs written per target into the attempt outputs
MAX_GRID = int(os.environ.get("DT_ENV_MAX_GRID", "4000"))  # log-spaced energies of the largest-energy distribution
POLL_S = float(os.environ.get("DT_SOURCES_POLL_S", "5"))
EXPECTED_GPUS = int(os.environ.get("DT_EXPECTED_GPUS", "1"))
OUTPUT_ROOT = ATTEMPT_ROOT / "outputs"
TABLES, FIGURES, SAMPLES = (OUTPUT_ROOT / name for name in ("tables", "figures", "samples"))
for folder in tqdm((TABLES, FIGURES, SAMPLES), desc="folders"):
    folder.mkdir(parents=True, exist_ok=True)
started = time.perf_counter()
np.random.seed(SEED)
cp.random.seed(SEED)
print(f"[env params] run_mode={RUN_MODE} seed={SEED} attempt={ATTEMPT_ROOT} sources={SOURCES_ATTEMPT.name} targets={TARGETS} model=gruen_tm4527", flush=True)
print(f"[env params] proposals={KNOBS['proposals']} chunk={KNOBS['chunk']} pointings={KNOBS['pointings']} energies={len(KNOBS['energy_grid_j'])} from {KNOBS['energy_grid_j'][0]:g} to {KNOBS['energy_grid_j'][-1]:g} J; samples={KNOBS['sample_events']}", flush=True)
print(f"[env params] threshold={THRESHOLD_J} J cl={POISSON_CL} recurrence={KNOBS['recurrence_per_year']} per year normalisation threshold={NORM_THRESHOLD} max_grid={MAX_GRID}", flush=True)
print(f"[env params] bands once per {BAND_RECURRENCE_YEARS} years; horizons {HORIZON_IDS} from {CONTRACT}; severity file {SEVERITY_FILE}", flush=True)

# %% [markdown]
# ### 2.3 Device & Compute Sampler
# Assert the scheduled GPU and start sampling CPU, memory, device, disk and network.

# %%
# Check the allocation and start the sampler.
devices = cp.cuda.runtime.getDeviceCount()
if devices != EXPECTED_GPUS:
    raise RuntimeError(f"expected {EXPECTED_GPUS} CUDA device(s) in the allocation, detected {devices}")
props = cp.cuda.runtime.getDeviceProperties(0)
smi = subprocess.run(["nvidia-smi", "--query-gpu=uuid,name,memory.total,memory.used", "--format=csv,noheader"], capture_output=True, text=True, check=True).stdout.strip()
budget = subprocess.run(["jwst-gpu-budget"], capture_output=True, text=True).stdout.strip().splitlines()
print(f"[env device] job={os.environ.get('SLURM_JOB_ID', 'absent')} device={props['name'].decode()} vram_gib={props['totalGlobalMem'] / 2**30:.1f} cuda_runtime={cp.cuda.runtime.runtimeGetVersion()} smi='{smi}'", flush=True)
print(f"[env device] grant: {' | '.join(budget[:3]) if budget else 'jwst-gpu-budget printed nothing'}", flush=True)
cotenants = subprocess.run(["squeue", "-h", "-t", "RUNNING", "-o", "%i %u %j %b"], capture_output=True, text=True).stdout.strip().splitlines()
print(f"[env device] {len(cotenants)} running jobs share the node's cards: {'; '.join(cotenants)}", flush=True)
sampler = telemetry.Sampler(interval_s=POLL_S).start()
sampler.set_phase("inputs")
print(f"[env compute] sampling every {POLL_S} s cpus={psutil.cpu_count()} ram_gib={psutil.virtual_memory().total / 2**30:.0f}", flush=True)

# %% [markdown]
# ## 3. Inputs
# Read every environment value from its document through the catalog attempt, and every target value from its config.

# %% [markdown]
# ### 3.1 Catalog Facts
# Assemble the Grün coefficients, the TM 4527 speed distribution, the density steps, the Earth shielding radius and the validity cap of the flux.

# %%
# Read the environment facts.
facts = pd.read_csv(SOURCES_ATTEMPT / "outputs/tables/facts.csv")
fact = ie.fact_table(facts)


def fact_text(source, name):
    """Matched text groups of one fact, for dates, words and statements."""
    return ast.literal_eval(facts[(facts.source_id == source) & (facts.fact == name)]["values"].iloc[0])



# the flux source is a per-target config entry; one environment model serves every target, so the configs must agree
flux_sources = {target: yaml.safe_load((PACKAGE_ROOT / "config/targets" / target / TARGET_CONFIG).read_text())["flux_model"]["source_id"] for target in TARGETS}
if len(set(flux_sources.values())) != 1:
    raise ValueError(f"target configs name different flux sources: {flux_sources}")
FLUX_SOURCE = next(iter(flux_sources.values()))
print(f"[env facts] flux source {FLUX_SOURCE} from {TARGET_CONFIG} of {sorted(flux_sources)}", flush=True)
gc = ie.gruen_coefficients(fact, FLUX_SOURCE)
speeds = ie.SpeedDistribution.from_facts(fact, FLUX_SOURCE)
steps = ie.density_steps(fact, FLUX_SOURCE)
shield_km = fact(FLUX_SOURCE, "earth_shield_radius_km")[0]
mass_cap_g = fact(FLUX_SOURCE, "mass_limit_g")[0]
segments = speeds.segment_masses()
print(f"[env facts] catalog attempt {SOURCES_ATTEMPT.name}: {len(facts)} facts; Gruen coefficients {gc}", flush=True)
print(f"[env facts] TM 4527 eq. 7-3: {speeds}; published integral {sum(segments):.4f} (segments {[round(s, 4) for s in segments]}), renormalised to 1", flush=True)
print(f"[env facts] densities {steps} (g/cm3 below, bound g, g/cm3, bound g, g/cm3 above); shielding radius {shield_km} km; flux valid below {mass_cap_g} g", flush=True)
display(facts[facts.source_id.isin(["tm4527", "moorhead_2023", "rigby_2023", "tfaws_2023", "nasa_roman_mirror"])][["source_id", "fact", "values", "unit", "page"]])

# %% [markdown]
# ### 3.2 Targets
# Read each target's environment config: its exposed area route, trajectory and attitude facts, and the observed record where one exists.

# %%
# Resolve each target's area, trajectory, attitude and record.
targets = {}
for target in tqdm(TARGETS, desc="targets"):
    spec = yaml.safe_load((PACKAGE_ROOT / "config/targets" / target / TARGET_CONFIG).read_text())
    area_spec = spec["area"]
    value = fact(area_spec["fact"]["source_id"], area_spec["fact"]["fact"])[area_spec["fact"]["index"]]
    if area_spec["route"] == "fact_area":
        area = value
    elif area_spec["route"] == "fact_disk_diameter":
        area = np.pi * value ** 2 / 4
        name = area_spec.get("crosscheck_knob")
        target_knobs = yaml.safe_load((PACKAGE_ROOT / "config/targets" / target / "target.yaml").read_text())["knobs"]
        knob_value = float(os.environ.get(f"DT_{name}", target_knobs[name]["value"])) if name else value
        if knob_value != value:
            raise ValueError(f"{target}: catalog diameter {value} m disagrees with target knob {area_spec['crosscheck_knob']}={knob_value}")
    else:
        raise ValueError(f"{target}: unknown area route {area_spec['route']}")
    att = spec["attitude"]
    maz = fact(att["avoidance_zone_fact"]["source_id"], att["avoidance_zone_fact"]["fact"])[att["avoidance_zone_fact"]["index"]] if "avoidance_zone_fact" in att else None
    targets[target] = {"spec": spec, "area_m2": area, "maz_deg": maz, "states_table": spec["trajectory"]["states_table"], "proxy": spec["trajectory"].get("proxy_decision")}
    print(f"[env targets] {target}: host {spec['host_semantic_class']}, area {area:.3f} m2 by {area_spec['route']} ({area_spec['fact']['source_id']}/{area_spec['fact']['fact']}={value}); states {targets[target]['states_table']}{' proxy ' + targets[target]['proxy'] if targets[target]['proxy'] else ''}; avoidance zone {maz} deg", flush=True)
display(pd.DataFrame([{"target": t, "area_m2": v["area_m2"], "states": v["states_table"], "proxy": v["proxy"], "maz_deg": v["maz_deg"], "observed": v["spec"].get("observed") is not None} for t, v in targets.items()]))

# %% [markdown]
# ### 3.3 Trajectories Relative To Earth
# TM 4527 states its distribution is isotropic in an Earth-fixed frame, so the spacecraft velocity relative to Earth sets the ram direction and the Earth distance sets shielding and focusing.

# %%
# Join each trajectory with Earth and compute the relative speed, distance, sf and GE.
earth = pd.read_csv(SOURCES_ATTEMPT / "outputs/tables/earth_states.csv")
relative = {}
for table in tqdm(sorted({v["states_table"] for v in targets.values()}), desc="trajectories"):
    states = pd.read_csv(SOURCES_ATTEMPT / "outputs/tables" / table)
    relative[table] = ie.relative_states(states, earth, shield_km)
    r = relative[table]
    print(f"[env trajectory] {table}: {len(r)} epochs {states.calendar.iloc[0]} to {states.calendar.iloc[-1]}; speed relative to Earth {r.u_kms.min():.3f}..{r.u_kms.max():.3f} km/s; distance {r.r_km.min() / 1e6:.3f}..{r.r_km.max() / 1e6:.3f} million km; sf {r.shield_sf.min():.6f}..{r.shield_sf.max():.6f}; GE {r.focus_ge.min():.6f}..{r.focus_ge.max():.6f}", flush=True)
    relative[table].to_csv(TABLES / f"relative_{table}", index=False)
figure, axes = plt.subplots(1, 3, figsize=(14, 4))
for table, r in relative.items():
    days = r.jd_tdb - r.jd_tdb.iloc[0]
    axes[0].plot(days, r.u_kms, label=table)
    axes[1].plot(days, r.r_km / 1e6, label=table)
    axes[2].plot(days, r.focus_ge - 1, label=f"{table} GE - 1")
    axes[2].plot(days, 1 - r.shield_sf, ls=":", label=f"{table} 1 - sf")
axes[0].set_ylabel("speed relative to Earth km/s")
axes[1].set_ylabel("distance from Earth, million km")
axes[2].set_ylabel("departure from deep space")
axes[2].set_yscale("log")
for axis in axes:
    axis.set_xlabel("days from the first epoch")
    axis.legend(fontsize=7)
figure.tight_layout()
figure.savefig(FIGURES / "trajectories.png", dpi=110)
(FIGURES / "trajectories.sidecar.json").write_text(json.dumps({t: r.describe().to_dict() for t, r in relative.items()}, indent=2, default=lambda o: float(o) if isinstance(o, (int, float, np.number)) else str(o)))
print(f"[env figure] wrote {FIGURES / 'trajectories.png'}", flush=True)
plt.show()

# %% [markdown]
# ## 4. Environment Model Checks
# Check the speed distribution against the means TM 4527 states, and draw the Grün flux with the density steps.

# %% [markdown]
# ### 4.1 Speed Distribution
# Draw speeds on the GPU by the exact inverse of equation 7-3 and compare the mean with the Earth-frame value TM 4527 states; read as a flux distribution, the mean relative speed on a tumbling surface at the low Earth orbit speed TM 4527 uses is compared with its two stated orbiting-spacecraft values (sections 7.1 and 7.3).

# %%
# Sample speeds and test the stated means.
sampler.set_phase("checks")
n_check = KNOBS["proposals"]
ids = cp.arange(n_check, dtype=cp.uint64)
v = speeds.sample(ie.uniforms(SEED, ids, 0))
mean_earth = float(cp.mean(v))
stated_earth, stated_orbit = fact("tm4527", "vdist_mean_kms")
stated_tumbling = fact("tm4527", "tumbling_speed_kms")[0]
u_leo = fact("tm4527", "orbital_speed_kms")[0]
cos_t = 2 * ie.uniforms(SEED, ids, 1) - 1


def tumbling_mean(u_kms):
    """Impact-weighted mean relative speed on a randomly tumbling surface moving at u through the isotropic distribution read as a flux distribution."""
    w = cp.sqrt(v ** 2 + u_kms ** 2 - 2 * v * u_kms * cos_t)
    weight = w / v
    return float(cp.sum(weight * w) / cp.sum(weight))


checks = pd.DataFrame([{"check": "mean of eq. 7-3 relative to Earth", "model_kms": mean_earth, "stated_kms": stated_earth},
                       {"check": f"tumbling surface at {u_leo} km/s", "model_kms": tumbling_mean(u_leo), "stated_kms": stated_orbit},
                       {"check": f"tumbling surface at {u_leo} km/s against section 7.3", "model_kms": tumbling_mean(u_leo), "stated_kms": stated_tumbling},
                       {"check": "surface at rest (no stated value)", "model_kms": tumbling_mean(0.0), "stated_kms": float("nan")}])
checks["difference_kms"] = checks.model_kms - checks.stated_kms
checks.to_csv(TABLES / "speed_checks.csv", index=False)
for row in tqdm(checks.itertuples(), desc='impact_environment_v1: Sample speeds and test the stated mea', leave=False):
    print(f"[env speeds] {row.check}: model {row.model_kms:.2f} km/s against stated about {row.stated_kms:g} km/s", flush=True)
grid = cp.linspace(speeds.v0 - 1, speeds.v3 + 1, 800)
figure, axis = plt.subplots(figsize=(9, 4.5))
axis.hist(cp.asnumpy(v), bins=200, density=True, color="#3a3a3a", alpha=0.6, label=f"{n_check} GPU draws")
axis.plot(cp.asnumpy(grid), cp.asnumpy(speeds.pdf(grid)), color="#76b900", label="TM 4527 eq. 7-3, renormalised")
axis.set_xlabel("meteoroid speed relative to Earth km/s")
axis.set_ylabel("per km/s")
axis.legend()
figure.tight_layout()
figure.savefig(FIGURES / "speed_distribution.png", dpi=110)
(FIGURES / "speed_distribution.sidecar.json").write_text(json.dumps({"distribution": speeds.__dict__, "published_integral": sum(segments), "checks": checks.to_dict(orient="records")}, indent=2, default=lambda o: float(o) if isinstance(o, (int, float, np.number)) else str(o)))
display(checks.round(3))
plt.show()

# %% [markdown]
# ### 4.2 Flux & Density
# Draw the Grün cumulative flux over the mass range that joule-class impacts span, with the mass of the threshold energy at the lowest and highest speeds and the TM 4527 density steps.

# %%
# Plot the Gruen flux and the densities.
print('[impact_environment_v1] Plot the Gruen flux and the densities', flush=True)
masses = cp.logspace(-12, np.log10(mass_cap_g), 400)
flux = ie.gruen(masses, gc)
m_thr = [float(ie.energy_mass_g(THRESHOLD_J, s)) for s in (speeds.v3, speeds.v0)]
figure, axes = plt.subplots(1, 2, figsize=(13, 4.5))
axes[0].loglog(cp.asnumpy(masses), cp.asnumpy(flux), color="#76b900", label="Gruen, TM 4527 eq. 7-4")
for m, s in zip(m_thr, (speeds.v3, speeds.v0), strict=True):
    axes[0].axvline(m, color="#3a3a3a", ls=":", label=f"{THRESHOLD_J} J at {s} km/s = {m:.2e} g")
axes[0].set_xlabel("mass g")
axes[0].set_ylabel("flux of mass or more per m2 per year")
axes[0].legend(fontsize=7)
axes[1].semilogx(cp.asnumpy(masses), cp.asnumpy(ie.density(masses, steps)), color="#76b900", drawstyle="steps-post")
axes[1].set_xlabel("mass g")
axes[1].set_ylabel("density g/cm3 (TM 4527)")
figure.tight_layout()
figure.savefig(FIGURES / "gruen_flux.png", dpi=110)
(FIGURES / "gruen_flux.sidecar.json").write_text(json.dumps({"coefficients": gc, "threshold_j": THRESHOLD_J, "threshold_mass_g_fast_slow": m_thr, "flux_at_threshold_mass": [float(ie.gruen(m, gc)) for m in m_thr], "density_steps": steps}, indent=2))
print(f"[env flux] {THRESHOLD_J} J needs {m_thr[0]:.2e} g at {speeds.v3} km/s (flux {float(ie.gruen(m_thr[0], gc)):.3g} /m2/yr) and {m_thr[1]:.2e} g at {speeds.v0} km/s (flux {float(ie.gruen(m_thr[1], gc)):.3g} /m2/yr)", flush=True)
plt.show()

# %% [markdown]
# ## 5. Impact Rates By Attitude
# Build each target's relative-velocity pool on the GPU and integrate the rate of impacts above every energy threshold over a sphere of surface normals in the ram frame.

# %% [markdown]
# ### 5.1 Relative-Velocity Pools
# The Grün route vector-sums each draw with the spacecraft velocity at a trajectory epoch, as TM 4527 prescribes.

# %%
# Build the pool of every trajectory.
sampler.set_phase("pools")
pools = {}
for target, info in tqdm(targets.items(), desc="pools"):
    t0 = time.perf_counter()
    key = info["states_table"]
    if key not in pools:
        pools[key] = ie.gruen_pool(KNOBS["proposals"], speeds, relative[key], SEED, FLUX_SOURCE)
    info["pool_key"] = key
    pool = pools[info["pool_key"]]
    speed = cp.sqrt(cp.sum(pool.w ** 2, axis=1))
    print(f"[env pool] {target}: {pool.model} pool {info['pool_key']} of {pool.n} draws, relative speed {float(speed.min()):.2f}..{float(speed.max()):.2f} km/s, weight mean {float(cp.mean(pool.g)):.4f}; {time.perf_counter() - t0:.2f} s", flush=True)
print(f"[env pool] {len(pools)} pools built for {len(targets)} targets", flush=True)

# %% [markdown]
# ### 5.2 Rate Maps
# For each pool, multiply the relu of the normal-velocity products by the weighted Grün tail above each threshold in GPU batches, giving impacts per square metre per year for every normal and threshold.

# %%
# Integrate the rate maps on the GPU.
sampler.set_phase("rates")
normals = ie.fibonacci_normals(KNOBS["pointings"])
ram_deg = cp.asnumpy(ie.ram_angle_deg(normals))
maps, capped, rate_cost = {}, {}, []
for key, pool in tqdm(pools.items(), desc="rate maps"):
    bar = tqdm(total=pool.n, desc=f"{key} draws", leave=False)
    cp.cuda.Device().synchronize()
    t0 = time.perf_counter()
    last = [0]

    def advance(done, bar=bar, last=last):
        bar.update(done - last[0])
        last[0] = done

    rmap, cap_share = ie.rate_map(pool, normals, KNOBS["energy_grid_j"], gc, mass_cap_g, KNOBS["chunk"], advance)
    cp.cuda.Device().synchronize()
    wall = time.perf_counter() - t0
    bar.close()
    maps[key], capped[key] = cp.asnumpy(rmap), cp.asnumpy(cap_share)
    rate_cost.append({"pool": key, "draws": pool.n, "pointings": normals.shape[0], "energies": len(KNOBS["energy_grid_j"]), "wall_s": wall, "draw_pointing_energy_per_s": pool.n * normals.shape[0] * len(KNOBS["energy_grid_j"]) / wall,
                      "peak_pool_mib": cp.get_default_memory_pool().total_bytes() / 2**20})
    print(f"[env rates] {key}: {pool.n} draws x {normals.shape[0]} normals x {len(KNOBS['energy_grid_j'])} thresholds in {wall:.2f} s; share of terms past the {mass_cap_g} g cap at the highest threshold {capped[key][-1]:.2e}; device pool {rate_cost[-1]['peak_pool_mib']:.0f} MiB", flush=True)
rate_cost = pd.DataFrame(rate_cost)
rate_cost.to_csv(TABLES / "rate_cost.csv", index=False)
display(rate_cost)

# %% [markdown]
# ### 5.3 Pointing Map
# Show the rate above the threshold for every surface normal against its angle from ram, and as a sky map in the ram frame.

# %%
# Draw the rate against pointing.
print('[impact_environment_v1] Draw the rate against pointing', flush=True)
i_thr = int(np.argmin(np.abs(np.log(KNOBS["energy_grid_j"] / THRESHOLD_J))))
e_thr_grid = float(KNOBS["energy_grid_j"][i_thr])
nh = cp.asnumpy(normals)
figure = plt.figure(figsize=(14, 4.8))
ax1 = figure.add_subplot(1, 2, 1)
ax2 = figure.add_subplot(1, 2, 2, projection="mollweide")
for key, rmap in maps.items():
    ax1.scatter(ram_deg, rmap[:, i_thr], s=4, label=key)
ax1.set_xlabel("surface normal angle from ram, deg")
ax1.set_ylabel(f"impacts per m2 per year above {e_thr_grid:.3g} J")
ax1.legend(fontsize=7)
first = next(iter(maps))
sc = ax2.scatter(np.arctan2(nh[:, 1], nh[:, 0]), np.arcsin(nh[:, 2]), c=maps[first][:, i_thr], s=6, cmap="viridis")
figure.colorbar(sc, ax=ax2, shrink=0.7, label=f"per m2 per year, {first}")
ax2.set_title("normal direction in the ram frame (ram at the centre)", fontsize=9)
figure.tight_layout()
figure.savefig(FIGURES / "pointing_map.png", dpi=110)
(FIGURES / "pointing_map.sidecar.json").write_text(json.dumps({k: {"threshold_j": e_thr_grid, "min": float(m[:, i_thr].min()), "max": float(m[:, i_thr].max()), "mean": float(m[:, i_thr].mean())} for k, m in maps.items()}, indent=2))
for key, rmap in tqdm(maps.items(), desc='impact_environment_v1: Draw the rate against pointing', leave=False):
    print(f"[env pointing] {key}: above {e_thr_grid:.3g} J the rate per m2 per year spans {rmap[:, i_thr].min():.4g}..{rmap[:, i_thr].max():.4g} over normals (max over min {rmap[:, i_thr].max() / rmap[:, i_thr].min():.4f})", flush=True)
plt.show()

# %% [markdown]
# ### 5.4 Attitude Models
# Average each target's map over its attitude models: every pointing (the Cycle 1 statement), pointings outside the avoidance zone where the target has one, and the ram-facing and anti-ram normals as bounds; multiply by the exposed area.

# %%
# Reduce the maps to per-target exceedance curves per attitude model.
ram_i, anti_i = int(np.argmin(ram_deg)), int(np.argmax(ram_deg))
curves = []
for target, info in tqdm(targets.items(), desc="attitudes"):
    rmap = maps[info["pool_key"]]
    models = {"isotropic pointing": np.ones(len(ram_deg), bool), "ram-facing": np.arange(len(ram_deg)) == ram_i, "anti-ram": np.arange(len(ram_deg)) == anti_i}
    if info["maz_deg"] is not None:
        models["outside avoidance zone"] = ram_deg > info["maz_deg"]
    info["attitudes"] = models
    for name, mask in models.items():
        rate = rmap[mask].mean(axis=0) * info["area_m2"]
        for e, r in zip(KNOBS["energy_grid_j"], rate, strict=True):
            curves.append({"target": target, "attitude": name, "pointings": int(mask.sum()), "energy_j": e, "impacts_per_year": r})
        print(f"[env attitude] {target} {name}: {int(mask.sum())} normals, {rate[i_thr]:.3f} impacts per year above {e_thr_grid:.3g} J on {info['area_m2']:.2f} m2", flush=True)
curves = pd.DataFrame(curves)
curves.to_csv(TABLES / "exceedance_curves.csv", index=False)
display(curves[np.isclose(curves.energy_j, e_thr_grid)].round(4))

# %% [markdown]
# ## 6. Normalisation & Gates
# Fit the absolute rate to the flight record: the Moorhead et al. count over seventeen months above their to-date threshold. The absolute flux is then fitted, not predicted, so no gate tests it. Gate C, held out and gating, asks whether the Grün mass spectrum carries the largest recorded energy. Gate A reports the Rigby et al. count, whose window lies inside the fitted window and whose threshold is unsourced, and gate B reports the first-months share of the record as a detection-completeness finding; neither gates.

# %% [markdown]
# ### 6.1 Un-normalised Comparison
# Keep the raw Grün and TM 4527 prediction beside each record at the knob threshold and at each sourced threshold, with the exact Poisson interval; these rows measure the absolute offset the normalisation absorbs.

# %%
# Compare the raw prediction with the records.
sampler.set_phase("gates")
ALPHA = 1 - POISSON_CL
DATE_DEFAULT = dateparser.parse("2000-01-01")  # missing day or month fields of a cataloged date resolve to the first


def rate_at(target, attitude, energy):
    """Impacts per year above an energy, log-log interpolated on the curve."""
    c = curves[(curves.target == target) & (curves.attitude == attitude)]
    return float(np.exp(np.interp(np.log(energy), np.log(c.energy_j), np.log(c.impacts_per_year))))


def parse_date(text):
    """Calendar date of a cataloged date string."""
    return dateparser.parse(text, default=DATE_DEFAULT)


def poisson_tails(observed, mu):
    """P(N <= observed) and P(N >= observed) for a Poisson mean."""
    return float(poisson.cdf(observed, mu)), float(poisson.sf(observed - 1, mu))


gate_rows, compare_rows = [], []
for target, info in tqdm(targets.items(), desc='impact_environment_v1: Compare the raw prediction with the r', leave=False):
    obs = info["spec"].get("observed")
    if not obs:
        print(f"[env raw] {target}: no observed record in its config; recurrence only", flush=True)
        continue
    count = fact(obs["count_fact"]["source_id"], obs["count_fact"]["fact"])[obs["count_fact"]["index"]]
    w0, w1 = (parse_date(d) for d in fact_text(obs["window_fact"]["source_id"], obs["window_fact"]["fact"]))
    years = (w1 - w0).days / ie.DAYS_PER_JULIAN_YEAR
    lo, hi = ie.garwood(int(count), POISSON_CL)
    thresholds = [("knob DT_IMPACT_ENERGY_THRESHOLD_J", THRESHOLD_J)] + [(t["label"], fact(t["source_id"], t["fact"])[t["index"]]) for t in obs.get("threshold_facts", [])]
    for label, e in thresholds:
        for attitude in info["attitudes"]:
            mu = rate_at(target, attitude, e) * years
            gate_rows.append({"target": target, "threshold": label, "energy_j": e, "attitude": attitude, "window_years": years, "observed": count, "interval_lo": lo, "interval_hi": hi,
                              "predicted": mu, "predicted_over_observed": mu / count, "p_at_least_observed": float(poisson.sf(count - 1, mu)), "inside": bool(lo <= mu <= hi)})
    print(f"[env raw] {target}: {count:.0f} impacts in {years:.3f} years ({w0.date()} to {w1.date()}), exact {POISSON_CL:.0%} interval {lo:.2f}..{hi:.2f}", flush=True)
    for cnt_fact, label in (("first_six_months", "kmin_first_months"), ("seventeen_months", "kmin_to_date")):
        n_obs, months = fact("moorhead_2023", cnt_fact)
        e = fact("moorhead_2023", label)[0]
        mu = rate_at(target, "isotropic pointing", e) * months / 12
        compare_rows.append({"target": target, "record": f"Moorhead {n_obs:.0f} impacts in {months:.0f} months", "moorhead_kmin_j": e, "gruen_predicted": mu, "observed": n_obs, "gruen_over_observed": mu / n_obs})
raw = pd.DataFrame(gate_rows)
compare = pd.DataFrame(compare_rows)
raw.to_csv(TABLES / "gate_unnormalised.csv", index=False)
compare.to_csv(TABLES / "moorhead_comparison.csv", index=False)
for row in raw.itertuples():
    print(f"[env raw] {row.target} {row.attitude} at {row.energy_j:g} J ({row.threshold}): predicted {row.predicted:.2f} against observed {row.observed:.0f} in [{row.interval_lo:.2f}, {row.interval_hi:.2f}]; ratio {row.predicted_over_observed:.3f}", flush=True)
display(raw.round(4))
display(compare.round(4))

# %% [markdown]
# ### 6.2 Normalisation Constant
# The normalisation host is the target whose config carries the observed record. The constant is the Moorhead seventeen-month count over the raw isotropic-pointing prediction at the Moorhead to-date threshold, with the exact Poisson interval of that count carried as the interval of the constant. The absolute rate is therefore fitted to the flight record.

# %%
# Solve for the normalisation constant.
norm_hosts = [t for t, info in targets.items() if info["spec"].get("observed")]
if not norm_hosts:
    raise RuntimeError("no target config carries an observed block; the normalisation needs its host")
NORM_TARGET, NORM_ATTITUDE = norm_hosts[0], "isotropic pointing"
n6, m6 = fact("moorhead_2023", "first_six_months")
n17, m17 = fact("moorhead_2023", "seventeen_months")
e_first, n_first = fact("moorhead_2023", "kmin_first_months")
e_todate, n_todate = fact("moorhead_2023", "kmin_to_date")
if (n_first, n_todate) != (n6, n17):
    raise ValueError(f"kmin counts {n_first:g}, {n_todate:g} disagree with the record counts {n6:g}, {n17:g}")
norm_routes = {
    "kmin_to_date": (e_todate, n17, m17, "sourced: moorhead_2023 kmin_to_date and seventeen_months, the full flight record"),
    "kmin_first_months": (e_first, n6, m6, "sourced: moorhead_2023 kmin_first_months and first_six_months"),
    "knob": (THRESHOLD_J, n17, m17, "knob: DT_IMPACT_ENERGY_THRESHOLD_J against the seventeen-month count"),
}
if NORM_THRESHOLD not in norm_routes:
    raise ValueError(f"DT_ENV_NORM_THRESHOLD={NORM_THRESHOLD} is not one of {sorted(norm_routes)}")
E_NORM, N_NORM, M_NORM, NORM_ROUTE = norm_routes[NORM_THRESHOLD]
expected_norm = rate_at(NORM_TARGET, NORM_ATTITUDE, E_NORM) * M_NORM / 12
K = N_NORM / expected_norm
K_LO, K_HI = (b / expected_norm for b in ie.garwood(int(N_NORM), POISSON_CL))
normalisation = pd.DataFrame([{"host": NORM_TARGET, "attitude": NORM_ATTITUDE, "e_norm_j": E_NORM, "route": NORM_ROUTE, "count": N_NORM, "months": M_NORM, "raw_expected": expected_norm,
                               "k": K, "k_lo": K_LO, "k_hi": K_HI, "cl": POISSON_CL, "rate_fitted_to": "flight record"}])
normalisation.to_csv(TABLES / "normalisation.csv", index=False)
print(f"[env norm] host={NORM_TARGET} {NORM_ATTITUDE} e_norm={E_NORM:g} J route='{NORM_ROUTE}'", flush=True)
print(f"[env norm] raw expectation {expected_norm:.4f} over {M_NORM:g} months against {N_NORM:g} observed -> k={K:.4f} exact {POISSON_CL:.0%} interval {K_LO:.4f}..{K_HI:.4f}; absolute rate fitted to the flight record", flush=True)
display(normalisation.round(4))

# %% [markdown]
# ### 6.3 Normalisation Window
# The catalog states no start date for the Moorhead months, so the start is unsourced and stated at two candidate dates: launch and commissioning end. The seventeen-month end is bounded by the month of the Moorhead deck. The constant does not use the dates, only the month count; the dates show that the Rigby window lies inside the normalisation window, which is why gate A cannot be independent of the fit.

# %%
# State the normalisation window and measure the Rigby window inside it.
launch = parse_date(fact_text("rigby_2023", "launch_date")[0])
commissioning = parse_date(fact_text("rigby_2023", "commissioning_end")[0])
commissioning_tfaws, launch_tfaws = parse_date(fact_text("tfaws_2023", "commissioning_end")[0]), parse_date(fact_text("tfaws_2023", "launch")[0])
deck = parse_date(fact_text("moorhead_2023", "deck_date")[0])
deck_end = deck + relativedelta(months=1) - relativedelta(days=1)
obs = targets[NORM_TARGET]["spec"]["observed"]
rigby_count = fact(obs["count_fact"]["source_id"], obs["count_fact"]["fact"])[obs["count_fact"]["index"]]
w0, w1 = (parse_date(d) for d in fact_text(obs["window_fact"]["source_id"], obs["window_fact"]["fact"]))
rigby_days = (w1 - w0).days
print(f"[env window] launch {launch.date()} (tfaws {launch_tfaws.date()}), commissioning end {commissioning.date()} (tfaws {commissioning_tfaws.date()}), deck month end {deck_end.date()}, Rigby window {w0.date()}..{w1.date()}", flush=True)
window_rows = []
for start, t0, route in tqdm((("launch", launch, "rigby_2023 launch_date"), ("commissioning end", commissioning, "rigby_2023 commissioning_end")), desc='impact_environment_v1: State the normalisation window and me', leave=False):
    t_end = t0 + relativedelta(months=int(M_NORM))
    inside = max(0, (min(t_end, w1) - max(t0, w0)).days)
    window_rows.append({"candidate_start": start, "route": route, "start_sourced": False, "t0": t0.date(), "months": M_NORM, "window_end": t_end.date(), "end_within_deck_month": bool(t_end <= deck_end),
                        "rigby_days": rigby_days, "rigby_days_inside": inside, "rigby_fraction_inside": inside / rigby_days})
    print(f"[env window] start {start} ({route}, unsourced): {t0.date()}..{t_end.date()} ({'within' if t_end <= deck_end else 'PAST'} the deck month); {inside} of {rigby_days} Rigby days inside ({inside / rigby_days:.3f})", flush=True)
window = pd.DataFrame(window_rows)
window.to_csv(TABLES / "window.csv", index=False)
display(window)

# %% [markdown]
# #### 6.4 Gate A
# Set the normalised expectation over the Rigby window against the exact interval of the Rigby count, at the normalisation threshold and at the knob threshold. Gate A is reported and does not gate: the Rigby window lies inside the normalisation window, so the two counts share impacts, and the energy threshold behind the Rigby count is not sourced.

# %%
# Evaluate gate A, reported and not gating.
r_lo, r_hi = ie.garwood(int(rigby_count), POISSON_CL)
gate_a_rows = []
for label, e in tqdm((("normalisation threshold", E_NORM), ("knob DT_IMPACT_ENERGY_THRESHOLD_J", THRESHOLD_J)), desc='impact_environment_v1: Evaluate gate A, reported and not gat', leave=False):
    mu = K * rate_at(NORM_TARGET, NORM_ATTITUDE, e) * rigby_days / ie.DAYS_PER_JULIAN_YEAR
    p_low, p_high = poisson_tails(rigby_count, mu)
    gate_a_rows.append({"test": "pure", "threshold": label, "energy_j": e, "observed": rigby_count, "interval_lo": r_lo, "interval_hi": r_hi, "expected": mu,
                        "expected_k_lo": mu * K_LO / K, "expected_k_hi": mu * K_HI / K, "p_low": p_low, "p_high": p_high, "gating": False,
                        "note": "Rigby window lies inside the normalisation window; Rigby threshold unsourced", "pass": bool(r_lo <= mu <= r_hi)})
gate_a = pd.DataFrame(gate_a_rows)
gate_a.to_csv(TABLES / "gate_a.csv", index=False)
for r in gate_a.to_dict(orient="records"):
    print(f"[env gate a] reported, not gating: at {r['energy_j']:g} J ({r['threshold']}) expected {r['expected']:.2f} (k interval {r['expected_k_lo']:.2f}..{r['expected_k_hi']:.2f}) against {r['observed']:.0f} in [{r['interval_lo']:.2f}, {r['interval_hi']:.2f}]; P(N<=obs)={r['p_low']:.3g} P(N>=obs)={r['p_high']:.3g} -> {'inside' if r['pass'] else 'outside'}", flush=True)
display(gate_a.round(4))

# %% [markdown]
# #### 6.5 Gate B
# Ask whether the first-months share of the seventeen-month count matches the share of time. The test uses no constant and no window date. Gate B is reported and does not gate: a shortfall in the first months reads as detection completeness of the early record, not as a flux test.

# %%
# Evaluate gate B, reported and not gating.
p_share = m6 / m17
p_low, p_high = float(binom.cdf(n6, int(n17), p_share)), float(binom.sf(n6 - 1, int(n17), p_share))
s_lo, s_hi = float(binom.ppf(ALPHA / 2, int(n17), p_share)), float(binom.ppf(1 - ALPHA / 2, int(n17), p_share))
gate_b = pd.DataFrame([{"test": "binomial share", "threshold": "count split, no constant", "observed": n6, "months": m6, "of_count": n17, "of_months": m17, "expected": n17 * p_share,
                        "expected_lo": s_lo, "expected_hi": s_hi, "p_low": p_low, "p_high": p_high, "gating": False, "note": "detection completeness of the first months",
                        "pass": bool(min(p_low, p_high) >= ALPHA / 2)}])
gate_b.to_csv(TABLES / "gate_b.csv", index=False)
r = gate_b.iloc[0]
print(f"[env gate b] reported, not gating: {r['observed']:.0f} of {r['of_count']:.0f} in the first {r['months']:g} of {r['of_months']:g} months; expected {r['expected']:.2f} ({POISSON_CL:.0%} binomial range {s_lo:.0f}..{s_hi:.0f}); P(N<=obs)={p_low:.3g} P(N>=obs)={p_high:.3g} -> {'consistent' if r['pass'] else 'detection completeness shortfall'}", flush=True)
display(gate_b.round(4))

# %% [markdown]
# #### 6.6 Gate C
# Among the seventeen-month impacts above a reference energy, the distribution of the largest energy follows from the shape of the exceedance curve alone, so it is independent of the constant and the window start. Report the quantile at which the Moorhead largest-energy estimate falls and the probability mass inside its stated range, at the normalisation threshold and at the to-date threshold.

# %%
# Evaluate gate C.
largest = fact("moorhead_2023", "largest_energy_j")[0]
l_lo, l_hi = fact("moorhead_2023", "largest_energy_range_j")
c_iso = curves[(curves.target == NORM_TARGET) & (curves.attitude == NORM_ATTITUDE)]
gate_c_rows, cdf_frames = [], []
for label, ref in tqdm(dict.fromkeys([("normalisation threshold", E_NORM)] + ([("kmin_to_date", e_todate)] if e_todate != E_NORM else [])), desc='impact_environment_v1: Evaluate gate C', leave=False):
    grid = np.logspace(np.log10(ref), np.log10(KNOBS["energy_grid_j"][-1]), MAX_GRID)
    rate = np.exp(np.interp(np.log(grid), np.log(c_iso.energy_j), np.log(c_iso.impacts_per_year)))
    cdf = ie.max_energy_cdf(grid, rate, ref, int(n17))

    def cdf_at(e):
        """CDF of the largest energy at an energy on the grid."""
        return float(np.interp(np.log(e), np.log(grid), cdf))

    def quantile(p):
        """Energy at a CDF level, NaN beyond the grid."""
        return float(np.exp(np.interp(p, cdf, np.log(grid), left=np.nan, right=np.nan)))

    q20 = cdf_at(largest)
    gate_c_rows.append({"reference": label, "reference_j": ref, "count": n17, "largest_j": largest, "q_largest": q20, "cdf_range_lo": cdf_at(l_lo), "cdf_range_hi": cdf_at(l_hi), "p_in_range": cdf_at(l_hi) - cdf_at(l_lo),
                        "e_q_lo_j": quantile(ALPHA / 2), "e_median_j": quantile(0.5), "e_q_hi_j": quantile(1 - ALPHA / 2), "cdf_at_grid_top": float(cdf[-1]), "gating": label == "normalisation threshold",
                        "pass": bool(ALPHA / 2 <= q20 <= 1 - ALPHA / 2)})
    cdf_frames.append(pd.DataFrame({"reference": label, "energy_j": grid, "cdf": cdf}))
gate_c = pd.DataFrame(gate_c_rows)
max_cdf = pd.concat(cdf_frames, ignore_index=True)
gate_c.to_csv(TABLES / "gate_c.csv", index=False)
max_cdf.to_csv(TABLES / "max_energy_cdf.csv", index=False)
for r in gate_c.to_dict(orient="records"):
    print(f"[env gate c] {r['reference']} {r['reference_j']:g} J, N={r['count']:.0f}: {r['largest_j']:g} J falls at quantile {r['q_largest']:.4f}; CDF {r['cdf_range_lo']:.4f} at {l_lo:g} J and {r['cdf_range_hi']:.4f} at {l_hi:g} J (mass {r['p_in_range']:.4f}); quantiles {ALPHA / 2:.3f}/0.5/{1 - ALPHA / 2:.3f} at {r['e_q_lo_j']:.3g}/{r['e_median_j']:.3g}/{r['e_q_hi_j']:.3g} J -> {'pass' if r['pass'] else 'MISS'}", flush=True)
display(gate_c.round(4))

# %% [markdown]
# #### 6.7 Gate Figure
# Draw gate A and gate B against their exact intervals and the largest-energy distribution of gate C against the Moorhead estimate and range.

# %%
# Plot the gates.
print('[impact_environment_v1] Plot the gates', flush=True)
figure, axes = plt.subplots(1, 3, figsize=(17, 4.8))
x = np.arange(len(gate_a))
axes[0].errorbar(x, gate_a.expected, yerr=[gate_a.expected - gate_a.expected_k_lo, gate_a.expected_k_hi - gate_a.expected], fmt="o", color="#76b900", label="normalised expectation, k interval")
axes[0].axhspan(r_lo, r_hi, color="#3a3a3a", alpha=0.25, label=f"observed {rigby_count:.0f}, exact {POISSON_CL:.0%} interval")
axes[0].axhline(rigby_count, color="#3a3a3a")
axes[0].set_xticks(x)
axes[0].set_xticklabels([f"{e:.3g} J" for e in gate_a.energy_j], fontsize=7)
axes[0].set_title("gate A, Rigby window (reported, not gating)", fontsize=9)
axes[0].legend(fontsize=7)
gb = gate_b.iloc[0]
axes[1].errorbar([0], [gb.expected], yerr=[[gb.expected - gb.expected_lo], [gb.expected_hi - gb.expected]], fmt="o", color="#76b900", label=f"time share of {gb.of_count:.0f}, {POISSON_CL:.0%} binomial range")
axes[1].axhline(gb.observed, color="#3a3a3a", label=f"observed {gb.observed:.0f} in first {gb.months:g} months")
axes[1].set_xticks([])
axes[1].set_title("gate B, first-months share (detection completeness)", fontsize=9)
axes[1].legend(fontsize=7)
for ref, c in max_cdf.groupby("reference", sort=False):
    axes[2].semilogx(c.energy_j, c.cdf, label=f"largest of {n17:.0f} above {ref}")
axes[2].axvline(largest, color="#3a3a3a", label="Moorhead largest estimate")
axes[2].axvspan(l_lo, l_hi, color="#3a3a3a", alpha=0.15, label="Moorhead range")
axes[2].set_xlabel("impact kinetic energy J")
axes[2].set_ylabel("P(largest <= E)")
axes[2].set_title("gate C, spectrum shape", fontsize=9)
axes[2].legend(fontsize=7)
figure.tight_layout()
figure.savefig(FIGURES / "gates.png", dpi=110)
(FIGURES / "gates.sidecar.json").write_text(json.dumps({"normalisation": normalisation.to_dict(orient="records"), "window": window.astype(str).to_dict(orient="records"), "gate_a": gate_a.to_dict(orient="records"),
                                                        "gate_b": gate_b.to_dict(orient="records"), "gate_c": gate_c.to_dict(orient="records")}, indent=2, default=lambda o: float(o) if isinstance(o, (int, float, np.number)) else str(o)))
print(f"[env figure] wrote {FIGURES / 'gates.png'}", flush=True)
plt.show()

# %% [markdown]
# ## 7. Recurrence & Severity
# Per target and attitude model, the energy distribution of impacts per year above each threshold and the energy exceeded once per mission-year, the physical severity scale the v3 registries read. The rate is fitted to the seventeen-month flight record: the fitted rows multiply the raw Grün flux by the constant of section 6.2 and carry its interval, and the raw rows stay beside them. Each target's own exposed area enters through its own curve; Roman has no flight record and uses the JWST constant as a proxy (D-apmc5-302).

# %%
# Draw the raw and normalised exceedance curves and solve for the once-per-year energy.
sampler.set_phase("recurrence")
recurrence = []
figure, axis = plt.subplots(figsize=(9, 5.5))
for (target, attitude), c in curves.groupby(["target", "attitude"], sort=False):
    energy, raw_rate = c.energy_j.to_numpy(), c.impacts_per_year.to_numpy()
    k_source = "flight record fit" if target == NORM_TARGET else f"proxy {NORM_TARGET} k, D-apmc5-302"
    e1 = ie.exceedance_energy(energy, raw_rate, KNOBS["recurrence_per_year"])
    e1n, e1n_lo, e1n_hi = (ie.exceedance_energy(energy, k * raw_rate, KNOBS["recurrence_per_year"]) for k in (K, K_LO, K_HI))
    row = {"target": target, "attitude": attitude, "area_m2": targets[target]["area_m2"], "k": K, "k_lo": K_LO, "k_hi": K_HI, "k_source": k_source,
           "energy_once_per_year_j": e1, "energy_once_per_year_norm_j": e1n, "energy_once_per_year_norm_k_lo_j": e1n_lo, "energy_once_per_year_norm_k_hi_j": e1n_hi,
           "rate_above_threshold_per_year": rate_at(target, attitude, THRESHOLD_J), "rate_above_threshold_norm_per_year": K * rate_at(target, attitude, THRESHOLD_J),
           "rate_above_e_norm_norm_per_year": K * rate_at(target, attitude, E_NORM)}
    for e in tqdm((1e-2, 1e-1, 1, 10, 100), desc='impact_environment_v1: Draw the raw and normalised exceedanc', leave=False):
        if KNOBS["energy_grid_j"][0] <= e <= KNOBS["energy_grid_j"][-1]:
            row[f"per_year_above_{e:g}_j"] = rate_at(target, attitude, e)
            row[f"per_year_norm_above_{e:g}_j"] = K * rate_at(target, attitude, e)
    recurrence.append(row)
    line = axis.loglog(energy, raw_rate, ls="-" if attitude == "isotropic pointing" else ":", alpha=0.5, label=f"{target}, {attitude}, raw")[0]
    axis.loglog(energy, K * raw_rate, ls="--", color=line.get_color(), label=f"{target}, {attitude}, normalised")
    print(f"[env recurrence] {target} {attitude} (k {k_source}): energy exceeded {KNOBS['recurrence_per_year']:g} times per year raw {e1:.4g} J, normalised {e1n:.4g} J (k interval {e1n_lo:.4g}..{e1n_hi:.4g} J); "
          f"above {THRESHOLD_J} J raw {row['rate_above_threshold_per_year']:.3f}, normalised {row['rate_above_threshold_norm_per_year']:.3f} per year; above {E_NORM:g} J normalised {row['rate_above_e_norm_norm_per_year']:.3f} per year", flush=True)
axis.axhline(KNOBS["recurrence_per_year"], color="#3a3a3a", ls="--", label="once per mission-year")
axis.set_xlabel("impact kinetic energy J")
axis.set_ylabel("impacts per year at or above")
axis.legend(fontsize=7)
figure.tight_layout()
figure.savefig(FIGURES / "exceedance.png", dpi=110)
recurrence = pd.DataFrame(recurrence)
recurrence.to_csv(TABLES / "recurrence.csv", index=False)
(FIGURES / "exceedance.sidecar.json").write_text(recurrence.to_json(orient="records", indent=2))
display(recurrence.round(5))
plt.show()

# %% [markdown]
# ### 7.2 Severity Bands & Episode Exposure
# Define each severity band by its recurrence: the fitted energy exceeded once per each configured number of mission-years, with the constant's interval. Read the inspection-episode horizons from the mission contract and turn the fitted rate into the expected impact count and the probability of at least one impact per episode at the normalisation energy, the threshold and each band energy. Write a proposed `impact_severity_v3.yaml` per target from the isotropic-pointing rows. A band energy off the computed grid is reported as NaN, never extrapolated.

# %%
# Compute the recurrence bands, the per-episode exposure and the proposed severity files.
sampler.set_phase("severity")
contract_path = PACKAGE_ROOT / CONTRACT
contract = {q["id"]: q for q in yaml.safe_load(contract_path.read_text())["quantities"]}
missing = [h for h in HORIZON_IDS if h not in contract]
if missing:
    raise KeyError(f"horizon ids {missing} not in {contract_path}")
horizons = {h: contract[h] for h in HORIZON_IDS}
for h, q in horizons.items():
    if q["units"] not in ("s", "second", "seconds"):
        raise ValueError(f"horizon {h} in {contract_path} has units {q['units']!r}, expected seconds")
    print(f"[env severity] horizon {h} = {q['value']} {q['units']} ({q.get('time_context')}); source {q.get('source')}", flush=True)
seconds_per_year = ie.DAYS_PER_JULIAN_YEAR * 86400.0
band_rows, exposure_rows = [], []
for (target, attitude), c in tqdm(curves.groupby(["target", "attitude"], sort=False), desc='impact_environment_v1: Compute the recurrence bands, the per', leave=False):
    energy, raw_rate = c.energy_j.to_numpy(), c.impacts_per_year.to_numpy()
    k_source = "flight record fit" if target == NORM_TARGET else f"proxy {NORM_TARGET} k, D-apmc5-302"
    levels = [("normalisation energy", E_NORM), ("threshold", THRESHOLD_J)]
    for years in BAND_RECURRENCE_YEARS:
        e, e_lo, e_hi = (ie.exceedance_energy(energy, k * raw_rate, 1.0 / years) for k in (K, K_LO, K_HI))
        e_raw = ie.exceedance_energy(energy, raw_rate, 1.0 / years)
        band_rows.append({"target": target, "attitude": attitude, "band": f"once_per_{years:g}_years", "recurrence_years": years, "energy_j": e, "energy_k_lo_j": e_lo, "energy_k_hi_j": e_hi, "energy_raw_j": e_raw, "k_source": k_source})
        levels.append((f"once_per_{years:g}_years", e))
        print(f"[env band] {target} {attitude}: once per {years:g} years fitted {e:.4g} J (k interval {e_lo:.4g}..{e_hi:.4g} J) raw {e_raw:.4g} J; k {k_source}", flush=True)
    for h, q in horizons.items():
        for level, e in levels:
            rate = rate_at(target, attitude, e) if np.isfinite(e) else np.nan
            mu, mu_lo, mu_hi = (k * rate * float(q["value"]) / seconds_per_year for k in (K, K_LO, K_HI))
            exposure_rows.append({"target": target, "attitude": attitude, "horizon": h, "horizon_s": float(q["value"]), "level": level, "energy_j": e, "expected_impacts": mu, "expected_k_lo": mu_lo, "expected_k_hi": mu_hi,
                                  "p_at_least_one": -np.expm1(-mu), "p_k_lo": -np.expm1(-mu_lo), "p_k_hi": -np.expm1(-mu_hi), "k_source": k_source})
bands = pd.DataFrame(band_rows)
exposure = pd.DataFrame(exposure_rows)
bands.to_csv(TABLES / "bands.csv", index=False)
exposure.to_csv(TABLES / "episode_exposure.csv", index=False)
for r in exposure[(exposure.attitude == "isotropic pointing") & (exposure.horizon == HORIZON_IDS[0])].itertuples():
    print(f"[env exposure] {r.target} {r.horizon} {r.horizon_s:g} s at {r.level} ({r.energy_j:.4g} J): expected {r.expected_impacts:.3g} (k interval {r.expected_k_lo:.3g}..{r.expected_k_hi:.3g}), P(at least one) {r.p_at_least_one:.3g}", flush=True)
severity_dir = OUTPUT_ROOT / "severity"
severity_dir.mkdir(parents=True, exist_ok=True)
severity_paths = {}
for target in bands.target.unique():
    b = bands[(bands.target == target) & (bands.attitude == "isotropic pointing")]
    x = exposure[(exposure.target == target) & (exposure.attitude == "isotropic pointing")]
    k_source = b.k_source.iloc[0]
    doc = {"schema": "impact_severity_v3", "status": "proposed", "task_card": "G1-24", "target": target, "attitude": "isotropic pointing", "energy_units": "J",
           "bands": [{"id": r.band, "recurrence_years": float(r.recurrence_years), "energy_j": float(r.energy_j), "energy_k_interval_j": [float(r.energy_k_lo_j), float(r.energy_k_hi_j)], "energy_raw_j": float(r.energy_raw_j)} for r in b.itertuples()],
           "episode_exposure": [{"horizon": r.horizon, "horizon_s": float(r.horizon_s), "level": r.level, "energy_j": float(r.energy_j), "expected_impacts": float(r.expected_impacts), "expected_k_interval": [float(r.expected_k_lo), float(r.expected_k_hi)], "p_at_least_one": float(r.p_at_least_one)} for r in x.itertuples()],
           "provenance": {"rate_fitted_to": "flight record", "facts": ["moorhead_2023 kmin_to_date", "moorhead_2023 seventeen_months"], "norm_route": NORM_ROUTE, "k": float(K), "k_interval": [float(K_LO), float(K_HI)], "k_cl": POISSON_CL, "k_source": k_source,
                          "horizons": {h: f"{CONTRACT}#{h} (source: {q.get('source')})" for h, q in horizons.items()}, "band_recurrence_knob": "DT_ENV_BAND_RECURRENCE_YEARS", "model": "gruen_tm4527", "seed": SEED, "run_mode": RUN_MODE,
                          "attempt": str(ATTEMPT_ROOT), "slurm_job": os.environ.get("SLURM_JOB_ID", "absent"), "sources_attempt": str(SOURCES_ATTEMPT)}}
    path = severity_dir / f"{target}_{SEVERITY_FILE}"
    path.with_suffix(".tmp").write_text(yaml.safe_dump(doc, sort_keys=False))
    path.with_suffix(".tmp").replace(path)
    severity_paths[target] = str(path)
    print(f"[env severity] wrote {path} with {len(doc['bands'])} bands and {len(doc['episode_exposure'])} exposure rows (k {k_source})", flush=True)
display(bands.round(5))
display(exposure[exposure.attitude == "isotropic pointing"].round(6))

# %% [markdown]
# ## 8. Impactor Samples
# Draw impactors above the threshold for each target and attitude model, keyed by global id so the same ids draw the same random numbers at every target's own attitude, and show their mass, speed, incidence, density and size.

# %% [markdown]
# ### 8.1 Draw Impactors
# A pointing is drawn from the attitude model, a relative velocity by rejection on the impact weight, and a mass from the Grün tail above the threshold energy up to the validity cap.

# %%
# Sample impactors on the GPU and write them.
sampler.set_phase("samples")
sample_frames = []
for target, info in tqdm(targets.items(), desc="sample targets"):
    pool = pools[info["pool_key"]]
    fastest = float(cp.sqrt(cp.max(cp.sum(pool.w ** 2, axis=1))))
    table = ie.mass_inverse_table(gc, float(ie.energy_mass_g(THRESHOLD_J, fastest)), mass_cap_g, KNOBS["mass_grid"])
    for a_index, (attitude, mask) in enumerate(info["attitudes"].items()):
        if mask.sum() < 2:
            continue
        t0 = time.perf_counter()
        ids = cp.arange(KNOBS["sample_events"], dtype=cp.uint64)
        draw = ie.sample_impacts(pool, normals, cp.asarray(mask), THRESHOLD_J, gc, steps, table, mass_cap_g, ids, SEED, KNOBS["sample_rounds"])
        frame = pd.DataFrame({k: cp.asnumpy(v) for k, v in draw.items() if k != "envelope"})
        frame.insert(0, "attitude", attitude)
        frame.insert(0, "target", target)
        frame["jd_tdb"] = relative[info["states_table"]].jd_tdb.to_numpy()[frame.epoch] if pool.model == "gruen_tm4527" else np.nan
        path = SAMPLES / f"{target}__{attitude.replace(' ', '_')}.parquet"
        frame.to_parquet(path.with_suffix(".tmp"), index=False)
        path.with_suffix(".tmp").replace(path)
        sample_frames.append(frame)
        print(f"[env samples] {target} {attitude}: {len(frame)} impactors in {time.perf_counter() - t0:.2f} s; energy median {frame.energy_j.median():.3g} J p99 {frame.energy_j.quantile(0.99):.3g} J; speed median {frame.speed_kms.median():.1f} km/s; mass median {frame.mass_g.median():.3g} g; incidence median {frame.incidence_deg.median():.1f} deg; wrote {path}", flush=True)
samples = pd.concat(sample_frames, ignore_index=True)
summary_samples = samples.groupby(["target", "attitude"]).agg(n=("energy_j", "size"), energy_median_j=("energy_j", "median"), energy_p99_j=("energy_j", lambda s: s.quantile(0.99)), speed_median_kms=("speed_kms", "median"),
                                                             mass_median_g=("mass_g", "median"), diameter_median_um=("diameter_um", "median"), incidence_median_deg=("incidence_deg", "median")).reset_index()
summary_samples.to_csv(TABLES / "sample_summary.csv", index=False)
display(summary_samples.round(4))

# %% [markdown]
# ### 8.2 Impactor Distributions
# Histogram the sampled energy, speed, mass, incidence and density of the isotropic-pointing impactors of every target.

# %%
# Draw the impactor distributions.
print('[impact_environment_v1] Draw the impactor distributions', flush=True)
iso = samples[samples.attitude == "isotropic pointing"]
figure, axes = plt.subplots(1, 5, figsize=(20, 4))
for target, s in iso.groupby("target"):
    axes[0].hist(np.log10(s.energy_j), bins=80, histtype="step", label=target)
    axes[1].hist(s.speed_kms, bins=80, histtype="step", label=target)
    axes[2].hist(np.log10(s.mass_g), bins=80, histtype="step", label=target)
    axes[3].hist(s.incidence_deg, bins=45, histtype="step", label=target)
    axes[4].hist(s.density_g_cm3, bins=20, histtype="step", label=target)
for axis, label in zip(axes, ("log10 energy J", "relative speed km/s", "log10 mass g", "incidence from normal deg", "density g/cm3"), strict=True):
    axis.set_xlabel(label)
    axis.legend(fontsize=7)
figure.tight_layout()
figure.savefig(FIGURES / "impactors.png", dpi=110)
(FIGURES / "impactors.sidecar.json").write_text(summary_samples.to_json(orient="records", indent=2))
print(f"[env figure] wrote {FIGURES / 'impactors.png'} from {len(iso)} isotropic-pointing impactors", flush=True)
plt.show()

# %% [markdown]
# ## 9. Gaps, Gates & Summary
# Record what the sources do not settle, evaluate the gates, plot the compute use and write the summary.

# %% [markdown]
# ### 9.1 Gaps & Gates
# The absolute rate is fitted to the seventeen-month flight record, so no gate tests the absolute Grün flux. Gate C, held out from the fit, is the only gating gate: it tests whether the Grün mass spectrum carries the largest recorded energy. Gates A and B are reported beside it and do not gate.

# %%
# Record the gaps and collect the gating rows.
gaps = pd.DataFrame([
    {"item": "directionality", "finding": "TM 4527 states the Grün/TM 4527 environment is isotropic in an Earth-fixed frame; Moorhead et al. state the L2 environment is not isotropic and ram-facing pointings take more impacts, but publish the enhancement only as maps", "consequence": "the ram enhancement is unquantified; only the vector sum with the small spacecraft speed relative to Earth enters"},
    {"item": "normalisation window start", "finding": "the catalog states no start date for the Moorhead months", "consequence": "the start is stated unsourced in window.csv; k depends only on the window length and no gate depends on the start"},
    {"item": "TFAWS dates", "finding": "tfaws_2023 restates launch and commissioning end", "consequence": "used as a cross-check of the Rigby dates only"},
    {"item": "seventeen-month end", "finding": "the seventeen-month window end is not dated in the catalog beyond the month of the Moorhead deck", "consequence": "the window enters k as seventeen months of exposure; its calendar end is a stated gap"},
    {"item": "absolute flux", "finding": "the rate is fitted to the seventeen-month flight record", "consequence": "no gate tests the absolute Grün flux; the raw rows of section 6.1 report it beside the fit"},
    {"item": "Rigby window and threshold", "finding": "the Rigby window lies inside the fitted window and Rigby et al. state no energy threshold", "consequence": "gate A is reported and does not gate"},
    {"item": "first-months share", "finding": "the first-months share of the record depends on detection completeness of the early record", "consequence": "gate B is reported as a detection-completeness finding and does not gate"},
    {"item": "band horizon", "finding": "the mission contract horizons are an inspection-episode clock, not a mission lifetime", "consequence": "band energies are stated per mission-year recurrence and episode exposure per contract horizon; neither is a lifetime probability"},
    {"item": "off-curve bands", "finding": "a recurrence energy can fall outside the computed energy grid", "consequence": "it is reported as NaN, never extrapolated"},
    {"item": "seventeen-month count", "finding": "Moorhead et al. state about 39 impacts in seventeen months", "consequence": "39 is used as exact"},
    {"item": "commissioning pointing", "finding": "pointing during commissioning differs from science operations and is not cataloged", "consequence": "isotropic pointing is applied across both"},
    {"item": "Roman constant", "finding": "no Roman impact record exists", "consequence": "Roman borrows the JWST k as a proxy over its own exposed-area curve (D-apmc5-302)"},
    {"item": "speed distribution frame", "finding": "equation 7-3 is defined relative to Earth with its lower bound near Earth; no L2 speed distribution is published in the catalog", "consequence": "the near-Earth distribution is applied at L2 unchanged"},
    {"item": "speed distribution reading", "finding": "TM 4527 calls equation 7-3 the normalized velocity distribution in number per km/s without saying flux or number density", "consequence": "it is read as an impact-flux distribution; section 4.1 compares both stated means"},
    {"item": "mass and speed independence", "finding": "TM 4527 states the flux, speed and density as separate models", "consequence": "mass is drawn independently of speed and direction"},
    {"item": "Roman exposed area", "finding": "only the 2.4 m diameter is cataloged; the secondary obscuration and the optical barrel's shielding of the primary are unsourced", "consequence": "the Roman rates are an upper bound over the full disk and a half-sky exposure"},
    {"item": "Roman trajectory and pointing", "finding": "Horizons covers Roman only to 2026-10-26 and no Roman pointing distribution is cataloged", "consequence": "the JWST L2 halo and the JWST Cycle 1 pointing statement are the proxies (D-apmc5-302)"},
    {"item": "pointing constraints", "finding": "the sunshield field of regard limits JWST pointing relative to the Sun, but its bounds are not in the catalog", "consequence": "isotropic pointing averages over every normal; under the Grün route the pointing spread is small"},
    {"item": "epochs", "finding": "the Rigby, normalisation and seventeen-month windows all fall at L2 after launch", "consequence": "the Grün environment does not depend on epoch except through the relative speed, which stays at L2 values"}])
gaps.to_csv(TABLES / "gaps.csv", index=False)
gates = pd.concat([g[g.gating].assign(gate=name) for name, g in (("A", gate_a), ("B", gate_b), ("C", gate_c))], ignore_index=True)
gates.to_csv(TABLES / "gates.csv", index=False)
reported = pd.concat([g[~g.gating].assign(gate=name) for name, g in (("A", gate_a), ("B", gate_b), ("C", gate_c))], ignore_index=True)
reported.to_csv(TABLES / "gates_reported.csv", index=False)
print(f"[env gates] gating passed {int(gates['pass'].sum()) if len(gates) else 0} of {len(gates)}; reported rows inside {int(reported['pass'].sum()) if len(reported) else 0} of {len(reported)}; a miss is a finding and is not tuned", flush=True)
display(gaps)
display(gates)

# %% [markdown]
# ### 9.2 Compute Usage & Summary
# Plot CPU, memory, device utilization, device memory, disk and network over the run, shaded by phase, and write the summary with the artifact paths.

# %%
# Stop the sampler, draw the compute figure and write the run summary.
print("[env compute] stopping the sampler and drawing the compute figure", flush=True)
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
summary = {"model": "gruen_tm4527", "run_mode": RUN_MODE, "seed": SEED, "sources_attempt": str(SOURCES_ATTEMPT), "threshold_j": THRESHOLD_J, "rate_fitted_to": "flight record", "gates_passed": int(gates["pass"].sum()) if len(gates) else 0, "gates": len(gates), "gating_gates": sorted(gates.gate.unique().tolist()) if len(gates) else [],
           "reported_inside": int(reported["pass"].sum()) if len(reported) else 0, "reported": len(reported), "bands_csv": str(TABLES / "bands.csv"), "exposure_csv": str(TABLES / "episode_exposure.csv"), "severity_paths": severity_paths,
           "k": K, "k_interval": [K_LO, K_HI], "e_norm_j": E_NORM, "norm_route": NORM_ROUTE, "window": window.astype(str).to_dict(orient="records"),
           "gate_a": gate_a.to_dict(orient="records"), "gate_b": gate_b.to_dict(orient="records"), "gate_c": gate_c.to_dict(orient="records"), "raw": raw.to_dict(orient="records"), "recurrence": recurrence.to_dict(orient="records"), "speed_checks": checks.to_dict(orient="records"), "rate_cost": rate_cost.to_dict(orient="records"),
           "samples": str(SAMPLES), "tables": str(TABLES), "elapsed_s": round(time.perf_counter() - started, 1), "attempt": str(ATTEMPT_ROOT)}
(OUTPUT_ROOT / "run_summary.json").write_text(json.dumps(summary, indent=2, default=lambda o: float(o) if isinstance(o, (int, float, np.number)) else str(o)))
print(f"[impact_environment_v1 done] gates={summary['gates_passed']}/{summary['gates']} elapsed={summary['elapsed_s']}s tables={TABLES} samples={SAMPLES}", flush=True)
plt.show()
