# %% [markdown]
# # 1. Inspector Temporal Faults From Flight Data
# Re-derive the inspector's temporal faults from flight and laboratory records instead of design bands: star tracker loss of track from Sun, Earth, Moon and target exclusion geometry along recorded JWST and Roman encounters, tracker anomaly outcomes from the in-flight statistics, straylight degradation from the Aqua lightshade flight data, stuck valves and a seal leak from the Starling flight report, and Li-ion capacity fade and impedance growth from the NASA PCoE cells.
#
# ## Contents
# - [1. Inspector Temporal Faults From Flight Data](#1-inspector-temporal-faults-from-flight-data)
# - [2. Setup & Parameters](#2-setup--parameters)
# - [3. Inputs](#3-inputs)
# - [4. Star Tracker Exclusion](#4-star-tracker-exclusion)
# - [5. Tracker Anomalies](#5-tracker-anomalies)
# - [6. Thrust Faults](#6-thrust-faults)
# - [7. Battery Fade](#7-battery-fade)
# - [8. Registries, Gaps, Gates & Summary](#8-registries-gaps-gates--summary)
#
# **Goal:** replace the v1 temporal families, whose severities were design assumptions, with families whose every parameter comes from a catalog fact, a recorded encounter or a named gap (cards G1-24 and G1-23).
# **Deliverables:** dropout timelines and exclusion geometry per target, the anomaly census, the leak and stuck-valve effect on the trajectory, fade and impedance curves, and a proposed `temporal_faults_v2.yaml` per target with per-parameter provenance.
# **Acceptance:** the healthy closed-loop replay, with the logged operator commands re-applied, reproduces the recorded encounter exactly on every target, and a body-force window carrying zero force equals no fault; the Starling exit model, evaluated with the ideal-gas sound speed the paper assumes, reproduces its force from its mass rate within the tolerance its own daily-loss range implies, while the inspector leak uses the NIST real-gas sound speed and carries the real-to-ideal gap as uncertainty; the leak is flown closed loop beside its open-loop drift; the anomaly census reproduces the Lagadec fractions within their sampling error; and, with every usable PCoE cell left out once, the left-out fade and impedance fall inside the other cells' envelope at the rate exchangeability predicts.

# %% [markdown]
# ## 2. Setup & Parameters
# Load the libraries, read every knob, assert the scheduled GPU and start the compute sampler.

# %% [markdown]
# ### 2.1 Imports
# Load the file, table, plotting and GPU APIs this notebook uses.

# %%
# Load the libraries this experiment uses, each with its role.
print('[inspector_faults_v2] Load the libraries this experiment uses, each with its role', flush=True)
import hashlib  # seeds and input digests
import json  # sidecars and the summary
import math  # unit conversions
import multiprocessing as mp  # spawned replay workers
import os  # documented knobs
import shutil  # copy the unsealed encounter into the attempt
import subprocess  # device query
import sys  # interpreter version
import time  # elapsed time
from concurrent.futures import ProcessPoolExecutor  # parallel replays
from datetime import UTC, datetime  # leak-period dates
from pathlib import Path  # artifact paths

import cupy as cp  # GPU arrays for the geometry, census, drift and fits
import matplotlib.pyplot as plt  # figures
import numpy as np  # host arrays
import pandas as pd  # tables
import psutil  # host resources
import scipy.constants as sc  # CODATA gas constant and standard gravity
import yaml  # configuration and registries
from IPython.display import display  # tables
from scipy.stats import spearmanr  # capacity trend screen
from tqdm.auto import tqdm  # loop progress

from dtlib.run import file_age_s  # cache age of a reused artifact
import dtlib  # package root
from dtlib import fault_episodes_v2 as fe  # retained encounter chains and replay with operator commands re-applied
from dtlib import inspector_faults as inf  # the inspector fault physics
from dtlib import telemetry  # background compute sampler

print(f"[faults imports] python={sys.version.split()[0]} numpy={np.__version__} pandas={pd.__version__} cupy={cp.__version__} inspector_faults={inf.__file__}", flush=True)

# %% [markdown]
# ### 2.2 Parameters
# Every knob is read from the environment with its documented default; the targets and encounters come from the experiment layer. Test mode bounds the encounter read, the horizon, the boresight grid and the sample counts for structural checks only.

# %%
# Resolve the parameters and the output tree.
PACKAGE_ROOT = Path(dtlib.__file__).resolve().parents[2]
RUN_MODE = os.environ.get("DT_RUN_MODE", "full")
SEED = int(os.environ.get("DT_SEED", "50"))
ATTEMPT_ROOT = Path(os.environ["DT_ATTEMPT_ROOT"]).resolve()
SOURCES_ATTEMPT = Path(os.environ["DT_IF_SOURCES_ATTEMPT"])  # the damage_sources_v1 attempt of config/damage/sources_temporal_v1.yaml
LAYER = yaml.safe_load((PACKAGE_ROOT / "config/experiments/inspector_faults_v2.yaml").read_text())["knobs"]


def cfg(name):
    """One experiment-layer knob, overridable as DT_IF_<NAME>."""
    return os.environ.get(f"DT_IF_{name}", str(LAYER[name]["value"]))


TARGETS = cfg("TARGETS").split()
ENCOUNTERS = {t: Path(cfg(f"ENCOUNTER_{t.upper()}")) for t in TARGETS}
SEALED_ROOTS = [Path(p) for p in cfg("SEALED_ROOTS").split(",")]
INSPECTOR_SPEC, MEASUREMENT_SPEC = Path(cfg("INSPECTOR_SPEC")), PACKAGE_ROOT / cfg("MEASUREMENT_SPEC")
FAULT_REGISTRY = cfg("FAULT_REGISTRY")
TEST = RUN_MODE == "test"
READ_WORKERS = int(os.environ.get("DT_IF_READ_WORKERS", str(len(os.sched_getaffinity(0)))))  # receipt readers, one per allotted CPU
TEST_INTERVALS = int(os.environ.get("DT_IF_TEST_INTERVALS", "120"))  # receipts read per encounter in test mode
BORESIGHTS = int(os.environ.get("DT_IF_BORESIGHTS", "256" if TEST else "2048"))  # candidate tracker boresights on the sphere
CHUNK = int(os.environ.get("DT_IF_BORESIGHT_CHUNK", "32"))  # boresights per GPU batch, sized so a whole-encounter batch stays inside one slice
SELECT_RULE = os.environ.get("DT_IF_BORESIGHT_RULE", "minimax")  # minimax over targets of the specified-condition outage, or an explicit body axis such as +x
ANOMALY_SAMPLES = int(os.environ.get("DT_IF_ANOMALY_SAMPLES", "100000" if TEST else "4000000"))  # Monte Carlo anomalies for the census
GATE_Z = float(os.environ.get("DT_IF_GATE_Z", "3"))  # standard errors a sampled fraction may sit from its reference
LEAK_TOL = os.environ.get("DT_IF_LEAK_FORCE_TOL", "")  # empty derives it from the Starling daily-loss range
REPLAY_WORKERS = os.environ.get("DT_IF_REPLAY_WORKERS", "")  # spawned closed-loop replays; empty sizes the faulted stage from the healthy stage's measured device memory
TEST_HORIZON_S = float(os.environ.get("DT_IF_TEST_HORIZON_S", "60"))
PCOE_MIN_DISCHARGES = int(os.environ.get("DT_IF_PCOE_MIN_DISCHARGES", "20"))  # discharges a cell needs to enter a fit
PCOE_REF_POINTS = int(os.environ.get("DT_IF_PCOE_REF_POINTS", "5"))  # first valid points whose median is the reference capacity or resistance
PCOE_TREND_ALPHA = float(os.environ.get("DT_IF_PCOE_TREND_ALPHA", "0.01"))  # significance at which a rising capacity series is a protocol artefact and is excluded
REPLAY_IDENTITY_TOL = float(os.environ.get("DT_IF_REPLAY_IDENTITY_TOL", "0"))  # largest retained-state difference a healthy replay may show; zero demands the recording bit for bit
PCOE_MIN_IMPEDANCE = int(os.environ.get("DT_IF_PCOE_MIN_IMPEDANCE", "10"))  # impedance tests a cell needs to enter a fit
HAMPEL_WINDOW = int(os.environ.get("DT_IF_PCOE_HAMPEL_WINDOW", "5"))  # points in the centred rolling-median outlier window
HAMPEL_K = float(os.environ.get("DT_IF_PCOE_HAMPEL_K", "3"))  # scaled median absolute deviations a kept point may sit from the local median
EXPONENTS = np.arange(*[float(v) for v in os.environ.get("DT_IF_FIT_EXPONENTS", "0.05:3.0:0.01").split(":")])  # power-law exponent grid
POLL_S = float(os.environ.get("DT_IF_POLL_S", "5"))
OUTPUT_ROOT = ATTEMPT_ROOT / "outputs"
TABLES, FIGURES, REGISTRIES, CHECKPOINTS = OUTPUT_ROOT / "tables", OUTPUT_ROOT / "figures", OUTPUT_ROOT / "registries", ATTEMPT_ROOT / "checkpoints"
for folder in tqdm((TABLES, FIGURES, REGISTRIES, CHECKPOINTS, ATTEMPT_ROOT / "inputs"), desc="folders"):
    folder.mkdir(parents=True, exist_ok=True)
started = time.perf_counter()
np.random.seed(SEED)
cp.random.seed(SEED)
print(f"[faults params] run_mode={RUN_MODE} seed={SEED} attempt={ATTEMPT_ROOT} sources={SOURCES_ATTEMPT.name} targets={TARGETS}", flush=True)
print(f"[faults params] boresights={BORESIGHTS} chunk={CHUNK} rule={SELECT_RULE} anomalies={ANOMALY_SAMPLES} gate_z={GATE_Z} read_workers={READ_WORKERS} replay_workers={REPLAY_WORKERS or 'measured'}", flush=True)
print(f"[faults params] pcoe hampel window={HAMPEL_WINDOW} k={HAMPEL_K} min_discharges={PCOE_MIN_DISCHARGES} ref_points={PCOE_REF_POINTS} trend_alpha={PCOE_TREND_ALPHA} evaluation=leave-one-cell-out replay_identity_tol={REPLAY_IDENTITY_TOL:g} min_impedance={PCOE_MIN_IMPEDANCE} exponents {EXPONENTS[0]:.2f} to {EXPONENTS[-1]:.2f}", flush=True)

# %% [markdown]
# ### 2.3 Device & Compute Sampler
# Assert the scheduled GPU, read the slice budget and start sampling CPU, memory, device, disk and network.

# %%
# Check the allocation and start the sampler.
if not os.environ.get("SLURM_JOB_ID"):
    raise RuntimeError("the geometry, census and replay environments run on CUDA and need the kernel inside a Slurm GPU allocation")
devices = cp.cuda.runtime.getDeviceCount()
if devices != 1:
    raise RuntimeError(f"expected 1 CUDA device in the shard grant, detected {devices}")
props = cp.cuda.runtime.getDeviceProperties(0)
smi = subprocess.run(["nvidia-smi", "--query-gpu=uuid,name,memory.total", "--format=csv,noheader"], capture_output=True, text=True, check=True).stdout.strip()
budget = subprocess.run(["jwst-gpu-budget", "--mib"], capture_output=True, text=True).stdout.strip()
print(f"[faults device] job={os.environ['SLURM_JOB_ID']} device={props['name'].decode()} vram_gib={props['totalGlobalMem'] / 2**30:.1f} cuda_runtime={cp.cuda.runtime.runtimeGetVersion()} smi='{smi}' budget_mib={budget or 'unreported'}", flush=True)
sampler = telemetry.Sampler(interval_s=POLL_S).start()
sampler.set_phase("inputs")
print(f"[faults compute] sampling every {POLL_S} s cpus={len(os.sched_getaffinity(0))} ram_gib={psutil.virtual_memory().total / 2**30:.0f}", flush=True)


# %%
# Define the figure writer every section uses.
def save(figure, name, sidecar):
    """Write one figure and the sidecar of the numbers it shows."""
    figure.tight_layout()
    figure.savefig(FIGURES / f"{name}.png", dpi=110)
    (FIGURES / f"{name}.sidecar.json").write_text(json.dumps(sidecar, indent=2, default=float))
    print(f"[faults figure] wrote {FIGURES / (name + '.png')} and its sidecar", flush=True)


print(f"[faults figures] writing into {FIGURES}", flush=True)

# %% [markdown]
# ## 3. Inputs
# Read the catalog facts, the inspector sheets and the recorded encounters, and check the geometry pipeline against a quantity the encounter recorded itself.

# %% [markdown]
# ### 3.1 Catalog Facts
# Every fault value below is looked up here by source and fact id; the table lists each one with its page.

# %%
# Read the facts of the lane catalog attempt.
facts = inf.Facts(SOURCES_ATTEMPT)
summary_run = json.loads((SOURCES_ATTEMPT / "outputs/run_summary.json").read_text())
if summary_run["facts"] != summary_run["facts_expected"]:
    raise RuntimeError(f"catalog attempt matched {summary_run['facts']} of {summary_run['facts_expected']} facts")
st_fov = facts.values("ball_ct601_datasheet", "fov_deg")
st_acq_full, st_acq_reduced = facts.values("ball_ct601_datasheet", "acquisition_s")
st_rate_full, st_rate_reduced = facts.values("ball_ct601_datasheet", "tracking_rate_deg_s")
st_update_hz = facts.values("ball_ct601_datasheet", "update_hz")[0]
st_accuracy_arcsec = facts.values("ball_ct601_datasheet", "angular_accuracy_arcsec")[0]
sun_spec, moon_spec = facts.values("aqua_lightshade_2003", "sun_spec_deg")[0], facts.values("aqua_lightshade_2003", "moon_spec_deg")[0]
sun_flown, moon_flown = facts.values("aqua_lightshade_2003", "violation_angle_deg")[0], facts.values("aqua_lightshade_2003", "moon_flight_deg")[0]
aqua_outage_s, aqua_factor = facts.values("aqua_lightshade_2003", "outage_s")[0], facts.values("aqua_lightshade_2003", "prediction_factor")[0]
tracker_model = facts.text("aqua_lightshade_2003", "tracker_model")[0]
lag_seu = facts.values("lagadec_star_tracker", "seu_pct")[0] / 100
lag_recovered, lag_reset, lag_transient = (v / 100 for v in facts.values("lagadec_star_tracker", "recovered_pct"))
lag_mission = facts.values("lagadec_star_tracker", "mission_impact_pct")[0] / 100
lag_no_false = facts.text("lagadec_star_tracker", "no_false_quaternions")[0]
leak_g_h, leak_un = facts.values("stevenson_2024", "leak_g_per_h")[0], facts.values("stevenson_2024", "leak_force_un")[0]
daily_lo, daily_hi = facts.values("stevenson_2024", "daily_loss_g")
stuck_factor, unstick_pulses = facts.values("stevenson_2024", "stuck_factor")[0], facts.values("stevenson_2024", "unstick_pulses")[0]
cold_c, operating_c = facts.values("stevenson_2024", "cold_limit_c")[0], facts.values("stevenson_2024", "operating_c")[0]
starling_propellant = facts.text("stevenson_2024", "propellant")[0]
cryo_deficit_kg = facts.values("esa_cryosat_2023", "deficit_kg")[1]
cryo_noticed = int(facts.values("esa_cryosat_2023", "noticed_year")[0])
cryo_month, cryo_year = facts.text("esa_cryosat_2023", "as_of")
r236_m = facts.values("nist_r236fa_species", "molar_mass_g_mol")[0] / 1000
n2_m = facts.values("nist_n2_species", "molar_mass_g_mol")[0] / 1000
used = pd.DataFrame(facts.used)
used.to_csv(TABLES / "facts_used.csv", index=False)
print(f"[faults facts] {len(used)} facts read from {SOURCES_ATTEMPT / 'outputs/tables/facts.csv'}; tracker {tracker_model} sun {sun_spec:g} deg spec, {sun_flown:g} deg as flown; moon {moon_spec:g} spec, {moon_flown:g} as flown", flush=True)
print(f"[faults facts] CT-601 fov {st_fov} deg acquisition {st_acq_full} s full field rate limits {st_rate_full}/{st_rate_reduced} deg/s update {st_update_hz:g} Hz; Starling {leak_g_h} g/h -> {leak_un} uN on {starling_propellant}", flush=True)
display(used)

# %% [markdown]
# ### 3.2 Inspector Sheets
# Read the published inspector's mass properties, propellant centre and specific impulse, the camera mount the encounter's safety record uses, and the episode horizon of the v1 registry.

# %%
# Read the inspector values the leak torque, compensation and the geometry check use.
spec = yaml.safe_load(INSPECTOR_SPEC.read_text())
cold_gas = spec["actuators"]["cold_gas"]
isp_s = float(cold_gas["specific_impulse_s"])
tank_centre = np.asarray(cold_gas["propellant_center_m"], float)
com = np.asarray(spec["mass"]["center_of_mass_wet_body_m"], float)
camera_axis = np.asarray(spec["camera"]["mounts"][0]["optical_axis_body"], float)
measurement = yaml.safe_load(MEASUREMENT_SPEC.read_text())
registry_v1 = {t: yaml.safe_load((PACKAGE_ROOT / FAULT_REGISTRY.format(target=t)).read_text()) for t in TARGETS}
horizon_full = {t: float(registry_v1[t]["sample_budget"]["temporal"]["horizon_s"]["value"]) for t in TARGETS}
print(f"[faults inspector] spec={INSPECTOR_SPEC} sha256={hashlib.sha256(INSPECTOR_SPEC.read_bytes()).hexdigest()[:12]} isp={isp_s} s tank_centre={tank_centre} com={com} camera {spec['camera']['mounts'][0]['name']} axis {camera_axis}", flush=True)
print(f"[faults inspector] v1 registry horizons {horizon_full}; v1 temporal families {[sorted(r['families']['temporal']) for r in registry_v1.values()]}", flush=True)

# %% [markdown]
# ### 3.3 Recorded Encounters
# Copy an unsealed encounter into the attempt, then read every interval receipt at the tracker update rate in parallel, hashing each file as it is read. A cache keyed by the receipt digests resumes a later run without rereading.

# %%
# Stage and read every encounter.
sampler.set_phase("encounters")
stride = int(round(1.0 / (st_update_hz * 0.01)))  # physics steps are 100 Hz, so the stride takes one per tracker update
encounters, hash_tables = {}, {}
for target in TARGETS:
    source = ENCOUNTERS[target]
    sealed = any(root in source.parents for root in SEALED_ROOTS)
    directory = source
    if not sealed:
        directory = ATTEMPT_ROOT / "inputs" / "encounters" / target
        if directory.is_dir() and len(list(directory.iterdir())) == len(list(source.iterdir())):
            print(f"[faults encounter] {target} cache hit {directory} files={len(list(directory.iterdir()))}", flush=True)
        else:
            print(f"[faults encounter] {target} copying unsealed {source} -> {directory}", flush=True)
            t0 = time.perf_counter()
            shutil.copytree(source, directory, dirs_exist_ok=True)
            print(f"[faults encounter] {target} copied files={len(list(directory.iterdir()))} in {time.perf_counter() - t0:.1f} s", flush=True)
    ENCOUNTERS[target] = directory
    limit = TEST_INTERVALS if TEST else None
    cache = CHECKPOINTS / f"encounter_{target}_s{stride}_{'all' if limit is None else limit}.npz"
    t0 = time.perf_counter()
    if cache.is_file():
        loaded = np.load(cache, allow_pickle=False)
        encounters[target] = {k: loaded[k] for k in loaded.files if k != "phase"} | {"phase": loaded["phase"].astype(str)}
        hash_tables[target] = pd.read_csv(cache.with_suffix(".hashes.csv"))
        print(f"[faults encounter] {target} cache hit {cache} age_s={file_age_s(cache):.0f} samples={len(encounters[target]['et'])}", flush=True)
    else:
        print(f"[faults encounter] {target} reading {len(inf.interval_receipts(directory)) if limit is None else limit} receipts from {directory} with {READ_WORKERS} workers, stride {stride}", flush=True)
        bar = tqdm(desc=f"{target} receipts", total=len(inf.interval_receipts(directory)) if limit is None else limit)

        def advance(done, _total, bar=bar):
            """Move the receipt bar to the count read so far."""
            bar.update(done - bar.n)

        enc, hashes = inf.load_encounter(directory, stride, READ_WORKERS, limit, progress=advance)
        bar.close()
        np.savez(cache, **{k: (v.astype("U16") if k == "phase" else v) for k, v in enc.items()})
        hashes.to_csv(cache.with_suffix(".hashes.csv"), index=False)
        encounters[target], hash_tables[target] = enc, hashes
    enc = encounters[target]
    gaps_s = np.diff(enc["et"])
    print(f"[faults encounter] {target} sealed={sealed} samples={len(enc['et'])} span_h={(enc['et'][-1] - enc['et'][0]) / 3600:.2f} receipts={len(hash_tables[target])} without_samples={int((hash_tables[target].samples == 0).sum())} bytes={int(hash_tables[target].bytes.sum())} "
          f"phases={dict(zip(*np.unique(enc['phase'], return_counts=True), strict=True))} largest_gap_s={gaps_s.max():.3f} read_s={time.perf_counter() - t0:.1f}", flush=True)
    hash_tables[target].to_csv(TABLES / f"encounter_{target}_receipts.csv", index=False)
inputs_digest = {t: hashlib.sha256("".join(hash_tables[t].sort_values("path").sha256).encode()).hexdigest() for t in TARGETS}
print(f"[faults encounter] receipt-set digests {inputs_digest}", flush=True)

# %% [markdown]
# ### 3.4 Geometry Check
# Recompute the angle between the navigation camera axis and the Sun from the recorded attitude and ephemerides, each body moved to its step epoch, and compare it with the camera solar elongation the encounter's safety monitor recorded at every step. The tolerance is the CT-601 per-update angular accuracy: geometry error below what the tracker itself resolves cannot change a verdict.

# %%
# Build the body-frame geometry on the GPU and check it.
sampler.set_phase("geometry")
geometry, check_rows = {}, []
for target in tqdm(TARGETS, desc='inspector_faults_v2: Build the body-frame geometry on the GP', leave=False):
    enc = encounters[target]
    geom = inf.body_frame_geometry(enc, cp)
    geometry[target] = geom
    elong = cp.degrees(cp.arccos(cp.clip(geom["sun"] @ cp.asarray(camera_axis), -1, 1))).get()
    tol = st_accuracy_arcsec / 3600
    diff = float(np.max(np.abs(elong - enc["elong_deg"])))
    check_rows.append({"target": target, "samples": len(elong), "max_abs_diff_deg": diff, "tolerance_deg": tol, "pass": diff <= tol})
    print(f"[faults geometry] {target}: camera solar elongation recomputed against recorded, max |diff| {diff:.3e} deg against the CT-601 accuracy {tol:.3e} deg; target range {float(geom['target_range_m'].min()):.1f} to {float(geom['target_range_m'].max()):.1f} m", flush=True)
geometry_check = pd.DataFrame(check_rows)
geometry_check.to_csv(TABLES / "geometry_check.csv", index=False)
display(geometry_check)

# %% [markdown]
# ## 4. Star Tracker Exclusion
# Fly a Ball CT-60x tracker along each encounter: the Aqua paper gives the CT-602 Sun and Moon exclusion as specified and as flown, and the CT-601 datasheet gives its field, acquisition time and tracking-rate limits. The inspector sheet carries no tracker mount, so every direction on the sphere is evaluated and one is selected by a stated rule.

# %% [markdown]
# ### 4.1 Exclusion Conditions
# Two conditions bound the lightshade: as specified, and as the Aqua tracker flew before its software patch, when the Sun violated the background limit far outside the specified cone while the Moon was tolerated closer than specified. Earth and the sunlit target have no published tracker exclusion; both take the Moon's value, a proxy recorded as a gap.

# %%
# Assemble the per-cause half-angles of both conditions.
conditions = {"specified": {"sun": sun_spec, "earth": moon_spec, "moon": moon_spec, "target": moon_spec},
              "as_flown": {"sun": sun_flown, "earth": moon_flown, "moon": moon_flown, "target": moon_flown}}
limits = {name: {**{k: math.radians(v) for k, v in c.items()}, "rate": math.radians(st_rate_reduced)} for name, c in conditions.items()}
reacquire = int(math.ceil(st_acq_full * st_update_hz))
cond_table = pd.DataFrame([{"condition": n, **{f"{k}_deg": v for k, v in c.items()}, "rate_limit_deg_s": st_rate_reduced, "reacquisition_s": st_acq_full} for n, c in conditions.items()])
cond_table.to_csv(TABLES / "exclusion_conditions.csv", index=False)
print(f"[faults exclusion] conditions {conditions}; loss above {st_rate_reduced} deg/s cross-boresight rate, reduced accuracy above {st_rate_full} deg/s; reacquisition {reacquire} samples", flush=True)
display(cond_table)

# %% [markdown]
# ### 4.2 Boresight Sweep
# For every candidate boresight and both conditions, mask each cause, extend every loss by the reacquisition time and count the outage fraction and the number of outages, in GPU batches.

# %%
# Sweep the sphere of boresights on the GPU.
sampler.set_phase("sweep")
candidates = inf.fibonacci_directions(BORESIGHTS, cp)
axes_body = cp.asarray(np.vstack([np.eye(3), -np.eye(3)]))
axis_names = ["+x", "+y", "+z", "-x", "-y", "-z"]
directions = cp.concatenate((axes_body, candidates))
names = axis_names + [f"f{i}" for i in range(BORESIGHTS)]
sweep_rows = []
for target in TARGETS:
    geom = geometry[target]
    for cond, lim in limits.items():
        t0 = time.perf_counter()
        fractions = {k: [] for k in ("outage", "sun", "earth", "moon", "target", "rate", "reduced_accuracy")}
        counts = []
        for start in tqdm(range(0, directions.shape[0], CHUNK), desc=f"{target} {cond}"):
            b = directions[start:start + CHUNK]
            masks = inf.excluded(geom, b, lim, cp)
            loss = masks["sun"] | masks["earth"] | masks["moon"] | masks["target"] | masks["rate"]
            invalid = inf.with_reacquisition(loss, reacquire, cp)
            stats = inf.outage_statistics(invalid, cp)
            fractions["outage"].append(stats["fraction"])
            counts.append(stats["count"])
            for k in ("sun", "earth", "moon", "target", "rate"):
                fractions[k].append(masks[k].mean(axis=0))
            fractions["reduced_accuracy"].append((inf.cross_boresight_rate(geom["omega"], b, cp) > math.radians(st_rate_full)).mean(axis=0))
        block = pd.DataFrame({k: cp.concatenate(v).get() for k, v in fractions.items()})
        block["outages"] = cp.concatenate(counts).get()
        block["boresight"], block["target"], block["condition"] = names, target, cond
        sweep_rows.append(block)
        best = block.iloc[6:]["outage"].min()
        print(f"[faults sweep] {target} {cond}: {len(block)} boresights in {time.perf_counter() - t0:.1f} s; outage fraction min {best:.4f} median {block.iloc[6:]['outage'].median():.4f}; "
              f"body axes {dict(zip(axis_names, block['outage'].iloc[:6].round(4), strict=True))}", flush=True)
sweep = pd.concat(sweep_rows, ignore_index=True)
dirs_host = directions.get()
sweep = sweep.merge(pd.DataFrame({"boresight": names, "bx": dirs_host[:, 0], "by": dirs_host[:, 1], "bz": dirs_host[:, 2]}), on="boresight")
sweep.to_parquet(TABLES / "boresight_sweep.parquet", index=False)
main_vram = inf.own_vram_mib()
print(f"[faults sweep] wrote {TABLES / 'boresight_sweep.parquet'} rows={len(sweep)}; this process holds {main_vram:.0f} MiB on the device, pool peak {cp.get_default_memory_pool().total_bytes() / 2**20:.0f} MiB, budget {budget or 'unreported'} MiB", flush=True)
display(sweep.iloc[[i for i in range(len(sweep)) if not sweep.boresight.iloc[i].startswith("f")]][["target", "condition", "boresight", "outage", "outages"]].reset_index(drop=True))

# %% [markdown]
# ### 4.3 Boresight Selection
# Select the boresight by the configured rule: by default the direction whose worst outage fraction over the targets, in the specified condition, is smallest, since one vehicle carries one mount to every target.

# %%
# Apply the selection rule.
spec_frac = sweep[sweep.condition == "specified"].pivot(index="boresight", columns="target", values="outage")
if SELECT_RULE == "minimax":
    selected = spec_frac.max(axis=1).idxmin()
elif SELECT_RULE in axis_names:
    selected = SELECT_RULE
else:
    raise ValueError(f"DT_IF_BORESIGHT_RULE must be minimax or one of {axis_names}, got {SELECT_RULE}")
boresight = dirs_host[names.index(selected)]
camera_sep = math.degrees(math.acos(float(np.clip(boresight @ camera_axis, -1, 1))))
print(f"[faults select] rule={SELECT_RULE} selected {selected} boresight_body={np.round(boresight, 4)} worst specified outage {spec_frac.loc[selected].max():.4f}; {camera_sep:.1f} deg from the camera axis", flush=True)
display(sweep[sweep.boresight == selected].round(5))

# %% [markdown]
# ### 4.4 Outage Maps
# Plot the outage fraction over the body-frame sphere for each target and condition, with the selected boresight and the camera axis marked.

# %%
# Draw the outage maps.
print('[inspector_faults_v2] Draw the outage maps', flush=True)
print("[faults figure] outage fraction over the boresight sphere", flush=True)
figure, axes = plt.subplots(len(TARGETS), 2, figsize=(13, 4.2 * len(TARGETS)), subplot_kw={"projection": "mollweide"}, squeeze=False)


def lon(v):
    """Body-frame azimuth for the map."""
    return np.arctan2(v[..., 1], v[..., 0])


def lat(v):
    """Body-frame elevation for the map."""
    return np.arcsin(np.clip(v[..., 2], -1, 1))


for row, target in enumerate(TARGETS):
    for col, cond in enumerate(limits):
        block = sweep[(sweep.target == target) & (sweep.condition == cond)].iloc[6:]
        sc_ = axes[row, col].scatter(lon(block[["bx", "by", "bz"]].to_numpy()), lat(block[["bx", "by", "bz"]].to_numpy()), c=block["outage"], s=6, cmap="magma", vmin=0, vmax=1)
        axes[row, col].plot(lon(boresight), lat(boresight), "o", color="#76b900", ms=9, label="selected")
        axes[row, col].plot(lon(camera_axis), lat(camera_axis), "x", color="cyan", ms=9, label="camera axis")
        axes[row, col].set_title(f"{target} {cond}", fontsize=9)
        axes[row, col].grid(alpha=0.3)
figure.colorbar(sc_, ax=axes, shrink=0.6, label="outage fraction")
axes[0, 0].legend(fontsize=7, loc="lower left")
save(figure, "outage_maps", sweep[sweep.boresight == selected].to_dict(orient="records"))
plt.show()

# %% [markdown]
# ### 4.5 Dropout Timelines
# Build the selected boresight's validity over each whole encounter, by cause and condition, and list every outage with its start and length.

# %%
# Compute the selected boresight's timelines and outage runs.
sampler.set_phase("timelines")
timelines, runs_rows, angle_series = {}, [], {}
b_sel = cp.asarray(boresight[None, :])
for target in tqdm(TARGETS, desc="inspector_faults_v2: Compute the selected boresight's timeli", leave=False):
    geom, t = geometry[target], encounters[target]["et"] - encounters[target]["et"][0]
    angle_series[target] = {k: cp.degrees(inf.angles_to(geom[k], b_sel, cp)[:, 0]).get() for k in ("sun", "earth", "moon", "target")}
    angle_series[target]["target_limb"] = angle_series[target]["target"] - np.degrees(geom["target_radius_rad"].get())
    angle_series[target]["rate_deg_s"] = np.degrees(inf.cross_boresight_rate(geom["omega"], b_sel, cp)[:, 0].get())
    for cond, lim in limits.items():
        masks = {k: v[:, 0].get() for k, v in inf.excluded(geom, b_sel, lim, cp).items()}
        loss = np.logical_or.reduce([masks[k] for k in masks])
        invalid = inf.with_reacquisition(loss[:, None], reacquire, np)[:, 0]
        timelines[(target, cond)] = {"t": t, "invalid": invalid, **masks}
        runs = inf.run_lengths(invalid, t, 1.0 / st_update_hz)
        runs["target"], runs["condition"] = target, cond
        first, last = runs["first"].to_numpy(), runs["last"].to_numpy()
        present = {k: np.r_[0, np.cumsum(v)][last + 1] - np.r_[0, np.cumsum(v)][first] > 0 for k, v in masks.items()}
        runs["cause"] = [",".join(k for k in masks if present[k][i]) or "reacquisition" for i in range(len(runs))]
        runs_rows.append(runs)
        print(f"[faults timeline] {target} {cond}: invalid {invalid.mean():.4f} of {len(t)} samples, {len(runs)} outages, longest {runs.duration_s.max() if len(runs) else 0:.1f} s; by cause "
              f"{ {k: round(float(v.mean()), 4) for k, v in masks.items()} }", flush=True)
outage_runs = pd.concat(runs_rows, ignore_index=True)
outage_runs.to_csv(TABLES / "outage_runs.csv", index=False)
display(outage_runs.groupby(["target", "condition"]).agg(outages=("duration_s", "size"), total_s=("duration_s", "sum"), longest_s=("duration_s", "max")).reset_index())

# %% [markdown]
# ### 4.6 Timeline & Exclusion Geometry Figures
# Show, for each target, the angles from the selected boresight to each bright body against both conditions' cones, and the resulting validity by condition.

# %%
# Draw the exclusion geometry and dropout timelines.
print('[inspector_faults_v2] Draw the exclusion geometry and dropout timelines', flush=True)
print("[faults figure] exclusion geometry and dropout timelines", flush=True)
figure, axes = plt.subplots(2 * len(TARGETS), 1, figsize=(13, 5.2 * len(TARGETS)), sharex=False, squeeze=False)
colours = {"sun": "#f2c200", "earth": "#3c8dde", "moon": "#bbbbbb", "target_limb": "#76b900"}
for i, target in enumerate(TARGETS):
    t_h = timelines[(target, "specified")]["t"] / 3600
    ax = axes[2 * i, 0]
    for k, c in colours.items():
        ax.plot(t_h, angle_series[target][k], color=c, lw=0.8, label=k)
    for cond, style in (("specified", "--"), ("as_flown", ":")):
        ax.axhline(conditions[cond]["sun"], color=colours["sun"], ls=style, lw=1)
        ax.axhline(conditions[cond]["moon"], color=colours["moon"], ls=style, lw=1)
    ax.set_ylabel("angle from boresight deg")
    ax.set_title(f"{target}: bright bodies from the selected boresight (dashed specified, dotted as flown)", fontsize=9)
    ax.legend(fontsize=7, ncol=4)
    ax = axes[2 * i + 1, 0]
    for j, cond in enumerate(limits):
        tl = timelines[(target, cond)]
        ax.fill_between(t_h, j, j + 0.8 * tl["invalid"], step="mid", color="#d9534f", alpha=0.8)
        for k, (cause, c) in enumerate(zip(("sun", "earth", "moon", "target", "rate"), ("#f2c200", "#3c8dde", "#bbbbbb", "#76b900", "#9b59b6"), strict=True)):
            ax.fill_between(t_h, j - 0.18 - 0.04 * k, j - 0.18 - 0.04 * k + 0.035 * tl[cause], step="mid", color=c)
    ax.set_yticks([0.4, 1.4], list(limits))
    ax.set_xlabel("hours from encounter start")
    ax.set_title(f"{target}: tracker invalid (red) with cause strips (sun, earth, moon, target, rate)", fontsize=9)
save(figure, "dropout_timelines", outage_runs.groupby(["target", "condition"]).agg(outages=("duration_s", "size"), total_s=("duration_s", "sum"), longest_s=("duration_s", "max")).reset_index().to_dict(orient="records"))
plt.show()

# %% [markdown]
# ### 4.7 Straylight Degradation
# State the straylight fault as the change from the specified to the as-flown sun cone, the Aqua shade whose attenuation fell short of its prediction, and measure the outage it adds along each encounter.

# %%
# Measure the added outage from the degraded lightshade.
stray_rows = []
for target in tqdm(TARGETS, desc='inspector_faults_v2: Measure the added outage from the degra', leave=False):
    spec_inv, flown_inv = timelines[(target, "specified")]["invalid"], timelines[(target, "as_flown")]["invalid"]
    dt = float(np.median(np.diff(timelines[(target, "specified")]["t"])))
    stray_rows.append({"target": target, "specified_outage_frac": spec_inv.mean(), "as_flown_outage_frac": flown_inv.mean(), "added_outage_s": float((flown_inv & ~spec_inv).sum() * dt),
                       "removed_outage_s": float((spec_inv & ~flown_inv).sum() * dt), "sun_cone_deg": f"{sun_spec:g} to {sun_flown:g}", "aqua_attenuation_shortfall": aqua_factor})
straylight = pd.DataFrame(stray_rows)
straylight.to_csv(TABLES / "straylight.csv", index=False)
print(f"[faults straylight] sun cone {sun_spec:g} -> {sun_flown:g} deg (Aqua attenuation off by a factor {aqua_factor:g}, {aqua_outage_s:g} s ignored in flight); {straylight.round(4).to_dict(orient='records')}", flush=True)
display(straylight.round(5))

# %% [markdown]
# ## 5. Tracker Anomalies
# Sample tracker anomalies from the Lagadec in-flight review on the GPU: each anomaly is recovered by a reset, recovers by itself, ends in a mission-level impact, or falls in the remainder the review does not classify; single-event upsets are a cause inside the recovered share. The review gives fractions of anomalies, not a rate per unit time.

# %% [markdown]
# ### 5.1 Census
# Draw the population and count each class.

# %%
# Sample the census on the GPU.
sampler.set_phase("anomalies")
other = 1.0 - lag_reset - lag_transient - lag_mission
outcome_p = {"reset": lag_reset, "transient": lag_transient, "mission_impact": lag_mission, "other": other}
seu_given = lag_seu / lag_recovered
census_draw = inf.anomaly_census(ANOMALY_SAMPLES, outcome_p, seu_given, SEED, cp)
counts = cp.bincount(census_draw["cls"], minlength=len(inf.OUTCOMES)).get()
seu_count = int(census_draw["seu"].sum().get())
census = pd.DataFrame({"class": [*inf.OUTCOMES, "seu (of all)", "recovered (reset + transient)"],
                       "reference": [*outcome_p.values(), lag_seu, lag_recovered],
                       "sampled": [*(counts / ANOMALY_SAMPLES), seu_count / ANOMALY_SAMPLES, (counts[0] + counts[1]) / ANOMALY_SAMPLES]})
census["standard_error"] = np.sqrt(census.reference * (1 - census.reference) / ANOMALY_SAMPLES)
census["z"] = (census.sampled - census.reference) / census.standard_error
census.to_csv(TABLES / "anomaly_census.csv", index=False)
print(f"[faults census] {ANOMALY_SAMPLES} anomalies; remainder class {other:.3f}; SEU among recovered {seu_given:.4f}; largest |z| {census.z.abs().max():.2f}; {lag_no_false!r} supports removing the v1 step bias", flush=True)
display(census.round(5))

# %% [markdown]
# ### 5.2 Anomaly Timelines
# Place one anomaly of each class at a seeded onset inside each encounter's survey and overlay it on the geometric outage: recovered classes last the CT-601 full-field acquisition time, a lower bound since the reset time is unpublished; the other two persist to the end of the record.

# %%
# Build and draw the anomaly timelines.
print('[inspector_faults_v2] Build and draw the anomaly timelines', flush=True)
rng = np.random.default_rng([SEED, int(hashlib.sha256(b"anomaly_onsets").hexdigest()[:8], 16)])
anomaly_rows = []
figure, axes = plt.subplots(len(TARGETS), 1, figsize=(13, 2.6 * len(TARGETS)), squeeze=False)
for i, target in enumerate(TARGETS):
    tl = timelines[(target, "specified")]
    survey = encounters[target]["phase"] == "survey"
    onset = float(rng.uniform(tl["t"][survey].min(), tl["t"][survey].max()))
    for j, outcome in enumerate(inf.OUTCOMES):
        mask = inf.anomaly_timeline(tl["t"], onset, outcome, st_acq_full)
        combined = mask | tl["invalid"]
        anomaly_rows.append({"target": target, "outcome": outcome, "onset_s": onset, "anomaly_invalid_s": float(mask.sum() / st_update_hz), "combined_invalid_frac": float(combined.mean())})
        axes[i, 0].fill_between(tl["t"] / 3600, j, j + 0.8 * combined, step="mid", color="#d9534f", alpha=0.5)
        axes[i, 0].fill_between(tl["t"] / 3600, j, j + 0.8 * mask, step="mid", color="#76b900")
    axes[i, 0].set_yticks(np.arange(len(inf.OUTCOMES)) + 0.4, inf.OUTCOMES)
    axes[i, 0].set_title(f"{target}: one anomaly at {onset / 3600:.2f} h (green) over the geometric outage (red)", fontsize=9)
axes[-1, 0].set_xlabel("hours from encounter start")
anomalies = pd.DataFrame(anomaly_rows)
anomalies.to_csv(TABLES / "anomaly_timelines.csv", index=False)
save(figure, "anomaly_timelines", anomaly_rows)
display(anomalies.round(4))
plt.show()

# %% [markdown]
# ## 6. Thrust Faults
# Reproduce the Starling leak force from its mass rate with the paper's own exit model and NIST fluid properties, scale the leak to the inspector's nitrogen, fly it open loop along the recorded attitude, and replay the closed-loop encounter with valves stuck closed and partly closed.

# %% [markdown]
# ### 6.1 Starling Leak Gate
# Stevenson converts the force to a mass rate by assuming a pinhole leak with a near-sonic exit velocity, so the force is the mass rate times the sound speed. Evaluate the ideal-gas sound speed of R-236fa vapour from the NIST heat-capacity ratio and molar mass at the Starling operating temperature and across the bracket down to the cold limit: that ideal-gas value is the arithmetic check that reproduces the published force. The real-gas NIST sound speed sits below it, and the inspector leak below takes its force from the real-gas value, carrying the real-over-ideal ratio as its uncertainty.

# %%
# Compute the leak force from the Starling mass rate.
sampler.set_phase("leak")
r236 = inf.nist_table(facts.raw("nist_r236fa_saturation", "html"))
n2 = inf.nist_table(facts.raw("nist_n2_isobar", "html"))
mdot_starling = leak_g_h / 1000 / 3600
rows = []
for label, temp_c in tqdm((("cold limit", cold_c), ("operating", operating_c)), desc='inspector_faults_v2: Compute the leak force from the Starlin', leave=False):
    fl = inf.fluid_at(r236, temp_c + sc.zero_Celsius, "Cp (v, J/mol*K)", "Cv (v, J/mol*K)", "Sound Spd. (v, m/s)")
    c_ideal = float(inf.ideal_sonic_speed(fl["temperature_k"], fl["gamma"], r236_m))
    rows.append({"temperature": label, **fl, "ideal_sound_speed_m_s": c_ideal, "force_ideal_un": mdot_starling * c_ideal * 1e6, "force_real_un": mdot_starling * fl["real_sound_speed_m_s"] * 1e6,
                 "daily_loss_from_50un_g": leak_un * 1e-6 / c_ideal * 86400 * 1000, "daily_loss_real_from_50un_g": leak_un * 1e-6 / fl["real_sound_speed_m_s"] * 86400 * 1000,
                 "real_over_ideal": fl["real_sound_speed_m_s"] / c_ideal})
starling = pd.DataFrame(rows)
tol = float(LEAK_TOL) if LEAK_TOL else (daily_hi - daily_lo) / (daily_hi + daily_lo)
op = starling[starling.temperature == "operating"].iloc[0]
starling.to_csv(TABLES / "starling_leak.csv", index=False)
print(f"[faults leak] {leak_g_h} g/h at the {operating_c:g} C operating temperature: ideal sonic {op.ideal_sound_speed_m_s:.1f} m/s -> {op.force_ideal_un:.1f} uN against {leak_un:g} uN "
      f"(ratio {op.force_ideal_un / leak_un:.3f}, tolerance {tol:.4f} from the {daily_lo:g} to {daily_hi:g} g/day range); "
      f"NIST real-gas {op.real_sound_speed_m_s:.2f} m/s -> {op.force_real_un:.1f} uN, real over ideal {starling.real_over_ideal.min():.4f} to {starling.real_over_ideal.max():.4f} across the bracket", flush=True)
display(starling.round(4))

# %% [markdown]
# ### 6.2 Inspector Seal Leak
# Scale the leak to the inspector's nitrogen at two flight rates, the Starling O-ring rate and the CryoSat mean rate over the span from the year its excess use was noticed to the date of its deficit, with the same sonic-exit model evaluated at the NIST real-gas sound speed of nitrogen over the Starling temperature bracket; the ideal-gas force rides beside it as the arithmetic check. The leak direction and seal location on this vehicle are unpublished: the direction is seeded uniformly and the torque arm runs from the centre of mass to the propellant tank centre.

# %%
# Build the inspector leak cases.
cryo_end = datetime.strptime(f"1 {cryo_month} {cryo_year} +0000", "%d %B %Y %z")
spans_s = [(cryo_end - datetime(cryo_noticed, 1, 1, tzinfo=UTC)).total_seconds(), (cryo_end - datetime(cryo_noticed + 1, 1, 1, tzinfo=UTC)).total_seconds()]
leak_rates = {"starling_rate": (mdot_starling, mdot_starling), "cryosat_mean_rate": (cryo_deficit_kg / spans_s[0], cryo_deficit_kg / spans_s[1])}
dir_rng = np.random.default_rng([SEED, int(hashlib.sha256(b"leak_direction").hexdigest()[:8], 16)])
leak_dir = dir_rng.normal(size=3)
leak_dir /= np.linalg.norm(leak_dir)
arm = tank_centre - com
leak_rows = []
for case, (rate_lo, rate_hi) in tqdm(leak_rates.items(), desc='inspector_faults_v2: Build the inspector leak cases', leave=False):
    for label, temp_c in (("cold limit", cold_c), ("operating", operating_c)):
        fl = inf.fluid_at(n2, temp_c + sc.zero_Celsius, "Cp (J/mol*K)", "Cv (J/mol*K)", "Sound Spd. (m/s)")
        c_n2 = float(inf.ideal_sonic_speed(fl["temperature_k"], fl["gamma"], n2_m))
        c_real = float(fl["real_sound_speed_m_s"])
        for bound, rate in (("low", rate_lo), ("high", rate_hi)):
            force = rate * c_real
            leak_rows.append({"case": case, "temperature": label, "rate_bound": bound, "mass_rate_g_h": rate * 3.6e6, "n2_ideal_sound_speed_m_s": c_n2, "n2_real_sound_speed_m_s": c_real,
                              "force_un": force * 1e6, "force_ideal_un": rate * c_n2 * 1e6, "torque_unm": float(np.linalg.norm(np.cross(arm, leak_dir * force)) * 1e6)})
inspector_leak = pd.DataFrame(leak_rows)
inspector_leak.to_csv(TABLES / "inspector_leak.csv", index=False)
print(f"[faults leak] CryoSat {cryo_deficit_kg:g} kg from {cryo_noticed} to {cryo_month} {cryo_year}: {leak_rates['cryosat_mean_rate'][0] * 3.6e6:.3f} to {leak_rates['cryosat_mean_rate'][1] * 3.6e6:.3f} g/h; "
      f"leak direction {np.round(leak_dir, 4)} arm {np.round(arm, 4)} m", flush=True)
display(inspector_leak.round(4))

# %% [markdown]
# ### 6.3 Open-Loop Leak Drift
# Integrate each leak force, fixed in the body, along each encounter's recorded attitude and mass on the GPU: the displacement it would cause unopposed is the disturbance the controller must reject, and the impulse sets the propellant that rejection costs at the inspector's specific impulse.

# %%
# Integrate the leak drift on the GPU.
drift_rows, drift_series = [], {}
for target in tqdm(TARGETS, desc='inspector_faults_v2: Integrate the leak drift on the GPU', leave=False):
    enc = encounters[target]
    t = cp.asarray(enc["et"] - enc["et"][0])
    R, mass = cp.asarray(enc["R"]), cp.asarray(enc["mass_kg"])
    for case in leak_rates:
        force = float(inspector_leak[(inspector_leak.case == case) & (inspector_leak.temperature == "operating") & (inspector_leak.rate_bound == "high")].force_un.iloc[0]) * 1e-6
        dr, dv = inf.leak_drift(t, R, cp.asarray(leak_dir * force), mass, cp)
        disp = cp.linalg.norm(dr, axis=1).get()
        drift_series[(target, case)] = (t.get(), disp)
        span = float(t[-1].get())
        at_h = float(np.interp(horizon_full[target], t.get(), disp))
        drift_rows.append({"target": target, "case": case, "force_un": force * 1e6, "span_s": span, "drift_end_m": disp[-1], "drift_at_horizon_m": at_h, "horizon_s": horizon_full[target], "dv_end_mm_s": float(cp.linalg.norm(dv[-1]).get() * 1e3),
                           "compensation_propellant_g": force * span / (isp_s * sc.g) * 1e3, "leaked_g": float(leak_rates[case][1]) * span * 1e3})
        print(f"[faults drift] {target} {case}: {force * 1e6:.1f} uN over {span / 3600:.2f} h drifts {disp[-1]:.2f} m open loop, {at_h:.3f} m within the {horizon_full[target]:g} s episode horizon; rejecting it costs {drift_rows[-1]['compensation_propellant_g']:.2f} g at Isp {isp_s:g} s, the leak itself {drift_rows[-1]['leaked_g']:.2f} g", flush=True)
drift = pd.DataFrame(drift_rows)
drift.to_csv(TABLES / "leak_drift.csv", index=False)
display(drift.round(4))

# %% [markdown]
# ### 6.4 Stuck Valves
# Replay each encounter closed loop from a seeded survey checkpoint, healthy and with three Starling-grounded valve states held over the horizon: one nozzle stuck closed, one nozzle delivering the Starling fraction of nominal, and every nozzle at that fraction as when Starling's common refill valves stuck. The healthy replay also guards against drift from the retained states, and a body-force window carrying zero force must reproduce the healthy replay bit for bit before the leak force through the same input is trusted. Replays run in spawned workers because each holds its own CUDA environment.

# %%
# Run the healthy replays.
sampler.set_phase("replay")
cp.get_default_memory_pool().free_all_blocks()
horizon = {t: TEST_HORIZON_S if TEST else horizon_full[t] for t in TARGETS}
chains = {t: fe.encounter_chain(ENCOUNTERS[t]) for t in TARGETS}
starts = {t: fe.survey_starts(chains[t], horizon[t], 1, SEED, SEED, t)[0] for t in TARGETS}
context = mp.get_context("spawn")
print(f"[faults replay] horizons {horizon} s; survey starts {starts}; one spawned worker per target for the healthy stage", flush=True)
t0 = time.perf_counter()
with ProcessPoolExecutor(max_workers=len(TARGETS), mp_context=context) as pool:
    healthy = {r["target"]: r for r in pool.map(inf.replay_unit, [{"unit": "healthy", "target": t, "encounter": str(ENCOUNTERS[t]), "start": starts[t], "horizon_s": horizon[t], "scales": {}, "compare_retained": True} for t in TARGETS])}
identity = {}
for t, r in tqdm(healthy.items(), desc='inspector_faults_v2: Run the healthy replays', leave=False):
    identity[t] = bool(r["largest_retained_difference"] <= REPLAY_IDENTITY_TOL)
    print(f"[faults replay] {t} healthy: status={r['status']} steps={r['steps']} intervals={r['intervals']} operator events reapplied {r['reapplied_operator_events']} "
          f"largest retained difference {r['largest_retained_difference']:.3e} against tolerance {REPLAY_IDENTITY_TOL:g} -> {'PASS' if identity[t] else 'FAIL'}; wall {r['wall_s']:.1f} s device memory {r['vram_mib']:.0f} MiB", flush=True)
pd.DataFrame([{"target": t, "intervals": r["intervals"], "reapplied_operator_events": r["reapplied_operator_events"], "largest_retained_difference": r["largest_retained_difference"],
               "tolerance": REPLAY_IDENTITY_TOL, "pass": identity[t]} for t, r in healthy.items()]).to_csv(TABLES / "replay_identity.csv", index=False)
print(f"[faults replay] healthy stage {time.perf_counter() - t0:.1f} s", flush=True)

# %%
# Run the stuck-valve replays from the healthy duty.
names_by_target = {t: [row["name"] for row in fe.restore(chains[t][starts[t]]["checkpoint"]).engineering["propulsion"]["thrusters"]] for t in TARGETS}
units = []
for t in TARGETS:
    duty = healthy[t]["arrays"]["thrust_on"].mean(axis=0)
    busiest = names_by_target[t][int(np.argmax(duty))]
    print(f"[faults replay] {t}: busiest nozzle {busiest} duty {duty.max():.4f}; Starling fraction 1/{stuck_factor:g}", flush=True)
    for unit, scales in (("one_stuck_closed", {busiest: 0.0}), ("one_partly_closed", {busiest: 1.0 / stuck_factor}), ("all_partly_closed", dict.fromkeys(names_by_target[t], 1.0 / stuck_factor))):
        units.append({"unit": unit, "target": t, "encounter": str(ENCOUNTERS[t]), "start": starts[t], "horizon_s": horizon[t], "onset_s": 0.0, "scales": scales, "nozzle": busiest})
    for case in leak_rates:
        force = float(inspector_leak[(inspector_leak.case == case) & (inspector_leak.temperature == "operating") & (inspector_leak.rate_bound == "high")].force_un.iloc[0]) * 1e-6
        units.append({"unit": f"leak_{case}", "target": t, "encounter": str(ENCOUNTERS[t]), "start": starts[t], "horizon_s": horizon[t], "onset_s": 0.0,
                      "body_force_n": (leak_dir * force).tolist(), "body_torque_nm": np.cross(arm, leak_dir * force).tolist(), "nozzle": "none", "case": case, "force_n": force})
    # an active body-force window carrying zero force must leave the replay bit for bit equal to the healthy one
    units.append({"unit": "zero_force", "target": t, "encounter": str(ENCOUNTERS[t]), "start": starts[t], "horizon_s": horizon[t], "onset_s": 0.0,
                  "body_force_n": [0.0, 0.0, 0.0], "body_torque_nm": [0.0, 0.0, 0.0], "nozzle": "none", "zero_force": True, "compare_retained": True})
per_worker = max(r["vram_mib"] for r in healthy.values())
fit = int((float(budget) - inf.own_vram_mib()) // per_worker) if budget and per_worker > 0 else len(units)
workers = int(REPLAY_WORKERS) if REPLAY_WORKERS else max(1, min(len(units), len(os.sched_getaffinity(0)) - 1, fit))
print(f"[faults replay] sizing: {len(units)} independent replays, {per_worker:.0f} MiB measured per worker, budget {budget or 'unreported'} MiB, main process {inf.own_vram_mib():.0f} MiB -> {workers} workers", flush=True)
t0 = time.perf_counter()
with ProcessPoolExecutor(max_workers=workers, mp_context=context) as pool:
    faulted = list(tqdm(pool.map(inf.replay_unit, units), total=len(units), desc="valve and leak replays"))
valve_rows, valve_series, closed_rows, zero_rows = [], {}, [], []
for u, r in zip(units, faulted, strict=True):
    h = healthy[r["target"]]["arrays"]
    if u.get("zero_force"):
        shapes = all(h[k].shape == r["arrays"][k].shape for k in h)
        worst = max(float(np.max(np.abs(h[k] - r["arrays"][k]))) if h[k].size else 0.0 for k in h) if shapes else float("inf")
        zero_rows.append({"target": r["target"], "status": r["status"], "steps": r["steps"], "fields": len(h), "shapes_match": shapes, "max_abs_difference": worst,
                          "largest_retained_difference": r["largest_retained_difference"], "wall_s": r["wall_s"]})
        print(f"[faults hook] {r['target']} zero-force active window against no fault: {len(h)} fields, shapes match {shapes}, largest absolute difference {worst:.3e}, "
              f"retained difference {r['largest_retained_difference']:.3e}", flush=True)
        continue
    n = min(len(h["et"]), len(r["arrays"]["et"]))
    dev = np.linalg.norm(r["arrays"]["relative_m"][:n] - h["relative_m"][:n], axis=1)
    valve_series[(r["target"], r["unit"])] = (h["et"][:n] - h["et"][0], dev)
    extra_g = float((h["propellant_kg"][0] - h["propellant_kg"][n - 1] - (r["arrays"]["propellant_kg"][0] - r["arrays"]["propellant_kg"][n - 1])) * -1e3)
    if "case" in u:
        span = float(h["et"][n - 1] - h["et"][0])
        tt, disp = drift_series[(r["target"], u["case"])]
        open_at = float(np.interp(span, tt, disp))
        closed_rows.append({"target": r["target"], "case": u["case"], "force_un": u["force_n"] * 1e6, "status": r["status"], "span_s": span, "closed_max_deviation_m": float(dev.max()),
                            "closed_end_deviation_m": float(dev[-1]), "open_loop_drift_at_span_m": open_at, "rejection_ratio": open_at / float(dev.max()) if dev.max() > 0 else float("inf"),
                            "extra_propellant_g": extra_g, "compensation_propellant_bound_g": u["force_n"] * span / (isp_s * sc.g) * 1e3, "wall_s": r["wall_s"]})
        print(f"[faults leak closed] {r['target']} {u['case']}: {u['force_n'] * 1e6:.1f} uN closed loop over {span:g} s: max deviation {dev.max():.4f} m, end {dev[-1]:.4f} m from healthy, "
              f"against {open_at:.4f} m open loop over the same span; extra propellant {extra_g:.3f} g against the {closed_rows[-1]['compensation_propellant_bound_g']:.3f} g impulse bound", flush=True)
        continue
    valve_rows.append({"target": r["target"], "unit": r["unit"], "nozzle": u["nozzle"], "status": r["status"], "steps": r["steps"], "max_deviation_m": float(dev.max()), "end_deviation_m": float(dev[-1]),
                       "extra_propellant_g": extra_g,
                       "events": len(r["events"]), "wall_s": r["wall_s"], "vram_mib": r["vram_mib"]})
    print(f"[faults replay] {r['target']} {r['unit']}: status={r['status']} max deviation {dev.max():.4f} m from healthy, wall {r['wall_s']:.1f} s, device memory {r['vram_mib']:.0f} MiB", flush=True)
valves = pd.DataFrame(valve_rows)
valves.to_csv(TABLES / "stuck_valves.csv", index=False)
leak_closed = pd.DataFrame(closed_rows)
leak_closed.to_csv(TABLES / "leak_closed_loop.csv", index=False)
zero_force = pd.DataFrame(zero_rows)
zero_force.to_csv(TABLES / "zero_force_identity.csv", index=False)
display(zero_force)
replay_sizing = {"units": len(units), "workers": workers, "per_worker_mib": per_worker, "budget_mib": budget, "stage_s": time.perf_counter() - t0, "unit_wall_s": [r["wall_s"] for r in faulted]}
print(f"[faults replay] faulted stage {replay_sizing['stage_s']:.1f} s for {len(units)} replays on {workers} workers", flush=True)
display(valves.round(5))
display(leak_closed.round(5))

# %% [markdown]
# ### 6.5 Trajectory Effect
# Plot the open-loop leak drift over each whole encounter, the closed-loop position deviation of each valve state from its healthy replay, and the closed-loop leak deviation against the open-loop drift over the same replay span.

# %%
# Draw the thrust fault effect on the trajectory.
print('[inspector_faults_v2] Draw the thrust fault effect on the trajectory', flush=True)
print("[faults figure] leak drift and stuck-valve deviation", flush=True)
figure, axes = plt.subplots(len(TARGETS), 3, figsize=(18, 3.8 * len(TARGETS)), squeeze=False)
for i, target in enumerate(TARGETS):
    for case in leak_rates:
        tt, disp = drift_series[(target, case)]
        axes[i, 0].plot(tt / 3600, disp, label=case)
    axes[i, 0].set_ylabel("open-loop drift m")
    axes[i, 0].set_xlabel("hours")
    axes[i, 0].set_title(f"{target}: body-fixed leak drift, unopposed", fontsize=9)
    axes[i, 0].legend(fontsize=7)
    for unit in ("one_stuck_closed", "one_partly_closed", "all_partly_closed"):
        tt, dev = valve_series[(target, unit)]
        axes[i, 1].plot(tt, dev, label=unit)
    axes[i, 1].set_ylabel("deviation from healthy m")
    axes[i, 1].set_xlabel("seconds from the survey checkpoint")
    axes[i, 1].set_title(f"{target}: closed-loop replay with stuck valves", fontsize=9)
    axes[i, 1].legend(fontsize=7)
    for case in leak_rates:
        tt, dev = valve_series[(target, f"leak_{case}")]
        line, = axes[i, 2].plot(tt, dev, label=f"{case} closed loop")
        to, do = drift_series[(target, case)]
        span = to <= tt[-1]
        axes[i, 2].plot(to[span], do[span], ls="--", color=line.get_color(), label=f"{case} open loop")
    axes[i, 2].set_yscale("symlog", linthresh=1e-4)
    axes[i, 2].set_ylabel("deviation m")
    axes[i, 2].set_xlabel("seconds from the survey checkpoint")
    axes[i, 2].set_title(f"{target}: seal leak flown closed loop against unopposed drift", fontsize=9)
    axes[i, 2].legend(fontsize=7)
save(figure, "thrust_fault_trajectory", {"drift": drift.to_dict(orient="records"), "valves": valves.to_dict(orient="records"), "leak_closed_loop": leak_closed.to_dict(orient="records")})
plt.show()

# %% [markdown]
# ## 7. Battery Fade
# Read capacity and impedance for every NASA PCoE cell, clean them by stated rules, fit a power-law growth per cell on the GPU, and test the population by leaving each cell out of it in turn.

# %% [markdown]
# ### 7.1 Read & Clean
# Read every discharge capacity and EIS resistance. The rules: drop non-finite and non-positive values; keep each cell's rows at its most common ambient temperature; drop points a centred rolling-median test marks as outliers, such as the low first discharges after storage; drop a cell whose capacity rises significantly with cycling, a load-profile artefact rather than ageing; and require a minimum number of points.

# %%
# Read and clean the PCoE cells.
sampler.set_phase("battery")


def hampel(frame, order, columns):
    """Rows of a per-cell series every named column keeps under the rolling-median outlier test."""
    keep = pd.Series(True, index=frame.index)
    for _, g in tqdm(frame.sort_values(order).groupby("cell"), desc='inspector_faults_v2: Read and clean the PCoE cells', leave=False):
        for column in columns:
            keep.loc[g.index] &= inf.hampel_keep(g[column].to_numpy(), HAMPEL_WINDOW, HAMPEL_K).to_numpy()
    return frame[keep]


pcoe_zip = facts.raw("pcoe_battery", "zip")
print(f"[faults pcoe] reading {pcoe_zip} sha256 {facts.manifest_row('pcoe_battery')['sha256'][:12]}", flush=True)
cap_raw, imp_raw = inf.pcoe_cells(pcoe_zip)
cap = cap_raw[np.isfinite(cap_raw.capacity_ah) & (cap_raw.capacity_ah > 0)].copy()
modal = cap.groupby("cell").ambient_c.agg(lambda v: v.mode().iloc[0])
cap = cap[cap.ambient_c == cap.cell.map(modal)]
before_hampel = len(cap)
cap = hampel(cap, "discharge_index", ["capacity_ah"])
removed_cap = before_hampel - len(cap)
trend = cap.groupby("cell").apply(lambda g: pd.Series(spearmanr(g.discharge_index, g.capacity_ah), index=["rho", "p"]), include_groups=False)
rising = trend[(trend.rho > 0) & (trend.p < PCOE_TREND_ALPHA)].index
short = cap.groupby("cell").size()[lambda s: s < PCOE_MIN_DISCHARGES].index
cap = cap[~cap.cell.isin(rising.union(short))]
imp = imp_raw[np.isfinite(imp_raw.re_ohm) & np.isfinite(imp_raw.rct_ohm) & (imp_raw.re_ohm > 0) & (imp_raw.rct_ohm > 0)].copy()
imp = imp[imp.ambient_c == imp.cell.map(modal)]
before_hampel_imp = len(imp)
imp = hampel(imp, "discharges_before", ["re_ohm", "rct_ohm"])
removed_imp = before_hampel_imp - len(imp)
imp = imp[imp.cell.isin(imp.groupby("cell").size()[lambda s: s >= PCOE_MIN_IMPEDANCE].index)]
audit = pd.DataFrame({"raw_discharges": cap_raw.groupby("cell").size(), "clean_discharges": cap.groupby("cell").size(), "raw_impedance": imp_raw.groupby("cell").size(),
                      "clean_impedance": imp.groupby("cell").size(), "ambient_c": modal, "rho": trend.rho, "p": trend.p}).fillna(0)
audit["excluded"] = np.where(audit.index.isin(rising), "rising capacity", np.where(audit.index.isin(short), "too few discharges", ""))
cap_raw.to_parquet(TABLES / "pcoe_capacity_raw.parquet", index=False)
imp_raw.to_parquet(TABLES / "pcoe_impedance_raw.parquet", index=False)
audit.to_csv(TABLES / "pcoe_audit.csv")
print(f"[faults pcoe] outlier test removed {removed_cap} of {before_hampel} discharges and {removed_imp} of {before_hampel_imp} impedance tests", flush=True)
print(f"[faults pcoe] raw {len(cap_raw)} discharges {len(imp_raw)} impedance tests over {cap_raw.cell.nunique()} cells; clean {len(cap)} discharges in {cap.cell.nunique()} cells, {len(imp)} tests in {imp.cell.nunique()} cells; "
      f"excluded rising {list(rising)} short {list(short)}", flush=True)
display(audit)

# %% [markdown]
# ### 7.2 Per-Cell Fits
# Normalise each series by the median of its first points and fit fade, and relative resistance growth, as a times n to the b in the number of discharges, all cells in one GPU batch per quantity.

# %%
# Fit the fade and impedance growth per cell on the GPU.
def growth_series(frame, ncol, ycol, fade):
    """Per-cell cycle counts and growth relative to the median of the first points."""
    out = {}
    for cell, g in frame.sort_values(ncol).groupby("cell"):
        ref = g[ycol].iloc[:PCOE_REF_POINTS].median()
        out[cell] = (g[ncol].to_numpy(float), (1 - g[ycol].to_numpy(float) / ref) if fade else (g[ycol].to_numpy(float) / ref - 1), float(g.ambient_c.iloc[0]))
    return out


quantities = {"capacity_fade": growth_series(cap, "discharge_index", "capacity_ah", True), "re_growth": growth_series(imp, "discharges_before", "re_ohm", False), "rct_growth": growth_series(imp, "discharges_before", "rct_ohm", False)}
fits = []
for q, series in tqdm(quantities.items(), desc='inspector_faults_v2: Fit the fade and impedance growth per c', leave=False):
    cells = sorted(series)
    table = inf.fit_power_growth([(np.maximum(series[c][0], 1.0), series[c][1]) for c in cells], EXPONENTS, cp)
    table.insert(0, "cell", cells)
    table.insert(1, "quantity", q)
    table["ambient_c"] = [series[c][2] for c in cells]
    table["last_n"] = [series[c][0].max() for c in cells]
    table["observed_end"] = [np.median(series[c][1][-PCOE_REF_POINTS:]) for c in cells]
    table["exponent_at_grid_edge"] = np.isclose(table.b, EXPONENTS[0]) | np.isclose(table.b, EXPONENTS[-1])
    fits.append(table)
    print(f"[faults fit] {q}: {len(cells)} cells, median b {table.b.median():.2f}, median rmse {table.rmse.median():.4f}, exponent at a grid edge {int(table.exponent_at_grid_edge.sum())}", flush=True)
fits = pd.concat(fits, ignore_index=True)
fits.to_csv(TABLES / "pcoe_fits.csv", index=False)
display(fits.round(4))

# %% [markdown]
# ### 7.3 Leave-One-Out Reproduction
# Leave each usable cell out in turn and compare its observed value with the predictions of every other fitted cell at the same ambient temperature whose own test reached that cycle count, so no fit is extrapolated: the comparison cycle is the left-out cell's last cycle, or the largest cycle at least two peers reached. For exchangeable cells the expected coverage of an envelope of m fits is (m - 1) / (m + 1); the gate allows the stated number of standard errors below it.

# %%
# Test every left-out cell against the envelope of the remaining cells without extrapolation.
cover_rows = []
for q in tqdm(quantities, desc='inspector_faults_v2: Test every left-out cell against the en', leave=False):
    f = fits[fits.quantity == q]
    for cell, rest in inf.leave_one_out(list(f.cell)):
        r = f[f.cell == cell].iloc[0]
        pool_ = f[f.cell.isin(rest) & (f.ambient_c == r.ambient_c)]
        if len(pool_) < 2:
            cover_rows.append({"quantity": q, "cell": r.cell, "ambient_c": r.ambient_c, "peers": len(pool_), "covered": np.nan, "expected": np.nan})
            continue
        n_star = min(r.last_n, float(np.sort(pool_.last_n.to_numpy())[-2]))
        peers = pool_[pool_.last_n >= n_star]
        n_obs, y_obs, _ = quantities[q][r.cell]
        observed = float(np.median(y_obs[n_obs <= n_star][-PCOE_REF_POINTS:]))
        pred = peers.a.to_numpy() * n_star ** peers.b.to_numpy()
        cover_rows.append({"quantity": q, "cell": r.cell, "ambient_c": r.ambient_c, "cycle": n_star, "peers": len(peers), "observed": observed, "envelope_lo": pred.min(), "envelope_hi": pred.max(),
                           "covered": float(pred.min() <= observed <= pred.max()), "expected": (len(peers) - 1) / (len(peers) + 1)})
coverage = pd.DataFrame(cover_rows)
coverage.to_csv(TABLES / "pcoe_leave_one_out.csv", index=False)
loo_gates = []
for q, g in coverage.dropna(subset=["covered"]).groupby("quantity"):
    p = g.expected.mean()
    loo_gates.append({"quantity": q, "cells": len(g), "covered": g.covered.mean(), "expected": p, "floor": p - GATE_Z * math.sqrt(p * (1 - p) / len(g))})
loo_gates = pd.DataFrame(loo_gates)
print(f"[faults leave-one-out] {loo_gates.round(3).to_dict(orient='records')}; cells without two same-temperature peers {coverage.covered.isna().sum()}", flush=True)
display(coverage.round(4))

# %% [markdown]
# ### 7.4 Fade & Impedance Curves
# Plot every cell's observed growth with its fit, coloured by ambient temperature.

# %%
# Draw the fade and impedance curves.
print('[inspector_faults_v2] Draw the fade and impedance curves', flush=True)
print("[faults figure] fade and impedance growth per cell", flush=True)
figure, axes = plt.subplots(1, 3, figsize=(16, 4.6))
cmap = {4.0: "#3c8dde", 24.0: "#76b900", 43.0: "#d9534f", 44.0: "#d9534f"}
for ax, q in zip(axes, quantities, strict=True):
    for r in fits[fits.quantity == q].itertuples():
        n, y, amb = quantities[q][r.cell]
        colour = cmap.get(amb, "#bbbbbb")
        ax.plot(n, y, ".", ms=2, color=colour, alpha=0.5)
        grid = np.linspace(1, n.max(), 100)
        ax.plot(grid, r.a * grid ** r.b, ls="-", lw=0.8, color=colour)
    ax.set_xlabel("discharges")
    ax.set_title(q.replace("_", " "), fontsize=9)
axes[0].set_ylabel("relative change")
save(figure, "pcoe_fade_impedance", loo_gates.to_dict(orient="records"))
plt.show()

# %% [markdown]
# ### 7.5 Encounter Energy Margin
# Apply the fitted fade population to each encounter's recorded battery energy draw: the lowest state of charge the recorded draw would leave with the capacity a cell has lost at its test end, at the population's lower quartile, median and upper quartile per ambient temperature.

# %%
# Map the fade population onto the recorded energy draw.
soc_rows = []
fade_fit = fits[fits.quantity == "capacity_fade"]
for target in tqdm(TARGETS, desc='inspector_faults_v2: Map the fade population onto the record', leave=False):
    enc = encounters[target]
    capacity_j = float(np.max(enc["battery_j"]))
    drawn = capacity_j - enc["battery_j"]
    for amb, g in fade_fit.groupby("ambient_c"):
        end_fade = g.a * g.last_n ** g.b
        for label, value in (("q25", end_fade.quantile(0.25)), ("median", end_fade.median()), ("q75", end_fade.quantile(0.75))):
            soc = 1 - drawn / ((1 - value) * capacity_j)
            soc_rows.append({"target": target, "ambient_c": amb, "quantile": label, "capacity_lost": value, "cycles": float(g.last_n.median()), "min_soc": float(soc.min())})
energy = pd.DataFrame(soc_rows)
energy.to_csv(TABLES / "energy_margin.csv", index=False)
print(f"[faults energy] recorded draw over each encounter mapped onto {len(energy)} fade cases; lowest state of charge {energy.min_soc.min():.4f}", flush=True)
display(energy.round(4))

# %% [markdown]
# ## 8. Registries, Gaps, Gates & Summary
# Write the proposed v2 temporal registry for each target with the physical severity and provenance of every parameter, record what the sources leave open, evaluate the gates and plot the compute use.

# %% [markdown]
# ### 8.1 Proposed Registries
# One file per target; the inspector parameters are shared and the measured effects are the target's own.

# %%
# Write the proposed temporal_faults_v2 registries.
print('[inspector_faults_v2] Write the proposed temporal_faults_v2 registries', flush=True)
cat = f"{SOURCES_ATTEMPT}/outputs/tables/facts.csv"


def prov(source, fact_id):
    """Provenance string of one catalog fact."""
    return f"{source}/{fact_id} ({cat})"


registry_rows = []
for target in tqdm(TARGETS, desc='inspector_faults_v2: Write the proposed temporal_faults_v2 r', leave=False):
    sel = sweep[(sweep.boresight == selected) & (sweep.target == target)].set_index("condition")
    reg = {"schema": "temporal_faults_v2_proposal", "target": target, "task_cards": ["G1-24", "G1-23"], "status": "proposed, not merged; supersedes the v1 temporal families after review",
           "generated_by": {"attempt": str(ATTEMPT_ROOT), "job": os.environ["SLURM_JOB_ID"], "run_mode": RUN_MODE, "sources_attempt": str(SOURCES_ATTEMPT), "encounter": str(ENCOUNTERS[target]), "encounter_receipts_digest": inputs_digest[target]},
           "replaces": {"attitude_estimate_bias": f"removed: no source supports a persistent step bias, and {prov('lagadec_star_tracker', 'no_false_quaternions')} reports none",
                        "thrust_underperformance": "replaced by cold_gas_valve_stuck with the Starling fraction", "power_deviation": "replaced by battery_fade from the PCoE cells"},
           "families": {
               "star_tracker_loss_of_track": {"channel": "attitude_estimate", "mechanism": "Sun, Earth, Moon and sunlit-target exclusion and cross-boresight rate along the recorded encounter",
                   "tracker": {"family": f"Ball {tracker_model} exclusion with CT-601 field, acquisition and rate", "fov_deg": {"value": st_fov, "source": prov("ball_ct601_datasheet", "fov_deg")},
                               "reacquisition_s": {"value": st_acq_full, "source": prov("ball_ct601_datasheet", "acquisition_s")}, "rate_limit_deg_s": {"value": st_rate_reduced, "source": prov("ball_ct601_datasheet", "tracking_rate_deg_s")},
                               "update_hz": {"value": st_update_hz, "source": prov("ball_ct601_datasheet", "update_hz")}},
                   "exclusion_deg": {c: {k: {"value": v, "source": prov("aqua_lightshade_2003", {"specified": {"sun": "sun_spec_deg"}, "as_flown": {"sun": "violation_angle_deg"}}[c].get(k, "moon_spec_deg" if c == "specified" else "moon_flight_deg")),
                                             **({"proxy": "Moon value, no published Earth or near-field target exclusion"} if k in ("earth", "target") else {})} for k, v in conditions[c].items()} for c in conditions},
                   "boresight_body": {"value": [round(float(x), 6) for x in boresight], "source": f"rule {SELECT_RULE} over {BORESIGHTS} directions and the six body axes, {TABLES / 'boresight_sweep.parquet'}", "gap": "no tracker mount on the published inspector"},
                   "measured": {c: {"outage_fraction": float(sel.loc[c, "outage"]), "outages": int(sel.loc[c, "outages"]), "source": str(TABLES / "outage_runs.csv")} for c in conditions}},
               "star_tracker_straylight": {"channel": "attitude_estimate", "severity": {"name": "effective sun exclusion half-angle", "unit": "deg", "nominal": sun_spec, "degraded": sun_flown,
                   "source": f"{prov('aqua_lightshade_2003', 'sun_spec_deg')}; {prov('aqua_lightshade_2003', 'violation_angle_deg')}", "attenuation_shortfall": {"value": aqua_factor, "source": prov("aqua_lightshade_2003", "prediction_factor")}},
                   "measured": straylight[straylight.target == target].drop(columns="target").to_dict(orient="records")[0]},
               "star_tracker_anomaly": {"channel": "attitude_estimate", "outcomes": {k: {"probability": v, "source": prov("lagadec_star_tracker", "mission_impact_pct" if k == "mission_impact" else "recovered_pct") if k != "other" else "remainder of the Lagadec fractions"} for k, v in outcome_p.items()},
                   "seu_given_recovered": {"value": seu_given, "source": prov("lagadec_star_tracker", "seu_pct")}, "duration_s": {"reset": {"lower_bound": st_acq_full, "gap": "reset time unpublished"}, "transient": {"value": st_acq_full}, "mission_impact": "rest of episode", "other": "rest of episode, recovery action unpublished"},
                   "rate": {"gap": f"the review gives fractions, not a rate per unit time ({prov('lagadec_star_tracker', 'no_rate_trend')}); inject one anomaly per episode at a seeded onset, a conditional injection, not a recurrence"}},
               "cold_gas_valve_stuck": {"channel": "actuators.cold_gas", "severity": {"name": "delivered over commanded thrust", "partly_closed": 1.0 / stuck_factor, "closed": 0.0, "source": f"{prov('stevenson_2024', 'stuck_factor')}; the first SV1 checkout showed no thrust before cycling"},
                   "scope": {"single_nozzle": "one valve", "common_feed": "every nozzle behind one refill valve, as on Starling", "gap": "the inspector's feed topology is unpublished"},
                   "recovery": {"pulses_to_partial": {"value": unstick_pulses, "source": prov("stevenson_2024", "unstick_pulses")}, "full": prov("stevenson_2024", "second_round")},
                   "measured": valves[valves.target == target].drop(columns="target").to_dict(orient="records"), "replay_sizing": replay_sizing},
               "cold_gas_seal_leak": {"channel": "dynamics", "severity": {"name": "leak mass rate", "unit": "g/h", "cases": {c: [v * 3.6e6 for v in r] for c, r in leak_rates.items()},
                   "source": f"{prov('stevenson_2024', 'leak_g_per_h')}; {prov('esa_cryosat_2023', 'deficit_kg')} over {prov('esa_cryosat_2023', 'noticed_year')} to {prov('esa_cryosat_2023', 'as_of')}"},
                   "force_model": {"value": "mass rate times the NIST real-gas sonic speed of nitrogen", "source": prov("stevenson_2024", "exit_assumption"), "gate": "ideal-gas Starling force arithmetic check in section 6.1",
                                   "uncertainty_real_over_ideal": [float(starling.real_over_ideal.min()), float(starling.real_over_ideal.max())]},
                   "force_un": inspector_leak.drop(columns="torque_unm").to_dict(orient="records"), "direction_body": {"value": [round(float(x), 6) for x in leak_dir], "gap": "seal location unpublished; seeded uniform direction"},
                   "torque_arm_m": {"value": [round(float(x), 6) for x in arm], "source": f"{INSPECTOR_SPEC}#actuators.cold_gas.propellant_center_m minus mass.center_of_mass_wet_body_m"},
                   "measured": drift[drift.target == target].drop(columns="target").to_dict(orient="records"),
                   "closed_loop": leak_closed[leak_closed.target == target].drop(columns="target").to_dict(orient="records")},
               "battery_fade": {"channel": "battery_state", "severity": {"name": "capacity lost and resistance growth at a cycle count", "model": "a n^b per cell", "source": f"pcoe_battery ({facts.manifest_row('pcoe_battery')['url']}), fits in {TABLES / 'pcoe_fits.csv'}"},
                   "population": fits.groupby(["quantity", "ambient_c"]).agg(cells=("cell", "size"), a_median=("a", "median"), b_median=("b", "median"), end_min=("observed_end", "min"), end_max=("observed_end", "max")).reset_index().to_dict(orient="records"),
                   "thermal_coupling": {"gap": "no coupling is applied; the PCoE ambient groups are kept separate until the G1-26 thermal model exists"},
                   "measured": energy[energy.target == target].drop(columns="target").to_dict(orient="records")}}}
    path = REGISTRIES / target / "temporal_faults_v2.yaml"
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(yaml.safe_dump(json.loads(json.dumps(reg, default=float)), sort_keys=False, width=200))
    tmp.replace(path)
    print(f"[faults registry] wrote {path} sha256 {hashlib.sha256(path.read_bytes()).hexdigest()[:12]} families {list(reg['families'])}", flush=True)
    registry_rows.append({"target": target, "path": str(path.relative_to(OUTPUT_ROOT)), "sha256": hashlib.sha256(path.read_bytes()).hexdigest()[:12], "families": ", ".join(reg["families"])})
display(pd.DataFrame(registry_rows))

# %% [markdown]
# ### 8.2 Gaps
# Record every value the sources do not settle and what stands in its place.

# %%
# Record the gaps.
gaps = pd.DataFrame([
    {"item": "tracker mount", "finding": "the published inspector carries no star tracker", "consequence": "every direction is evaluated and one is selected by rule"},
    {"item": "tracker model", "finding": f"the Aqua paper gives the {tracker_model} exclusion; field, acquisition and rate come from the CT-601 datasheet of the same family", "consequence": "a family assumption"},
    {"item": "Earth and target exclusion", "finding": "no published tracker exclusion for Earth at L2 or a sunlit spacecraft in the near field", "consequence": "both take the Moon's value"},
    {"item": "anomaly rate", "finding": "Lagadec gives fractions of anomalies only", "consequence": "one anomaly per episode, a conditional injection"},
    {"item": "reset time", "finding": "unpublished", "consequence": "the acquisition time is a lower bound"},
    {"item": "leak location and tank temperature", "finding": "unpublished for this vehicle", "consequence": "seeded direction, tank-centre torque arm, Starling temperature bracket"},
    {"item": "real against ideal gas", "finding": f"the NIST real-gas sonic speed is {starling.real_over_ideal.min():.3f} to {starling.real_over_ideal.max():.3f} of the ideal-gas value across the Starling bracket", "consequence": "the leak force uses the real gas; the ratio is carried as uncertainty and the ideal-gas Starling force is an arithmetic check"},
    {"item": "star tracker spec block", "finding": "the published inspector has no tracker block", "consequence": "sourced values proposed in config/experiments/star_tracker_spec_block_v1.yaml; mount, Earth and target exclusion stay open"},
    {"item": "valve feed topology", "finding": "unpublished for this vehicle", "consequence": "single-nozzle and common-feed cases"},
    {"item": "battery coupling", "finding": "no inspector thermal model and no pack current", "consequence": "fade by ambient group; resistance growth reported, not applied to a load"}])
gaps.to_csv(TABLES / "gaps.csv", index=False)
print(f"[faults gaps] {len(gaps)} gaps recorded in {TABLES / 'gaps.csv'}", flush=True)
display(gaps)

# %% [markdown]
# ### 8.3 Gates
# Evaluate the geometry check, the healthy replay identity on each target, the zero-force body-force identity on each target, the ideal-gas Starling force arithmetic check and daily loss, the real-gas Starling force with the real-to-ideal gap carried as uncertainty, the leak closed loop against its open-loop drift, the anomaly census and the leave-one-out PCoE reproduction.

# %%
# Evaluate the gates.
gate_rows = [{"gate": f"geometry check {r.target} (deg)", "value": r.max_abs_diff_deg, "tolerance": r.tolerance_deg} for r in geometry_check.itertuples()]
gate_rows += [{"gate": f"healthy replay identity {t}, largest retained difference", "value": float(healthy[t]["largest_retained_difference"]), "tolerance": REPLAY_IDENTITY_TOL} for t in TARGETS]
gate_rows.append({"gate": "ideal-gas Starling force arithmetic check, relative error", "value": abs(op.force_ideal_un / leak_un - 1), "tolerance": tol})
gate_rows.append({"gate": "real-gas Starling force against the published force, relative error within the range tolerance plus the carried real-to-ideal gap", "value": abs(op.force_real_un / leak_un - 1), "tolerance": tol + (1 - op.real_over_ideal)})
gate_rows += [{"gate": f"zero-force fault equals no fault {r.target}, largest absolute difference", "value": r.max_abs_difference, "tolerance": 0.0} for r in zero_force.itertuples()]
gate_rows += [{"gate": f"leak closed loop {r.target} {r.case}, deviation above open-loop drift (m)", "value": max(r.closed_max_deviation_m - r.open_loop_drift_at_span_m, 0.0), "tolerance": 0.0} for r in leak_closed.itertuples()]
gate_rows.append({"gate": "Starling daily loss from 50 uN, distance outside the published range (g/day)", "value": max(daily_lo - op.daily_loss_from_50un_g, op.daily_loss_from_50un_g - daily_hi, 0.0), "tolerance": 0.0})
gate_rows += [{"gate": f"anomaly census {r._1} (standard errors)", "value": abs(r.z), "tolerance": GATE_Z} for r in census.itertuples()]
gate_rows += [{"gate": f"leave-one-out {r.quantity} coverage shortfall below floor", "value": max(r.floor - r.covered, 0.0), "tolerance": 0.0} for r in loo_gates.itertuples()]
gates = pd.DataFrame(gate_rows)
gates["pass"] = gates.value <= gates.tolerance
gates.to_csv(TABLES / "gates.csv", index=False)
print(f"[faults gates] passed {int(gates['pass'].sum())} of {len(gates)}", flush=True)
display(gates)

# %% [markdown]
# ### 8.4 Compute Usage & Summary
# Plot CPU, memory, device utilisation, device memory, disk and network over the run, shaded by phase, and write the summary with the artifact paths.

# %%
# Stop the sampler, draw the compute figure and write the run summary.
print("[faults compute] stopping the sampler and drawing the compute figure", flush=True)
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
phase_cost = compute.groupby("phase", sort=False).agg(minutes=("minutes", lambda v: float(v.max() - v.min())), gpu_util_median=("gpu_util_pct", "median"), gpu_mem_peak_mib=("gpu_mem_mib", "max")).reset_index()
save(figure, "compute_usage", phase_cost.to_dict(orient="records"))
display(phase_cost)
summary = {"gates_passed": int(gates["pass"].sum()), "gates": len(gates), "selected_boresight": selected, "boresight_body": boresight.tolist(), "geometry_check": geometry_check.to_dict(orient="records"),
           "starling": starling.to_dict(orient="records"), "leak_tolerance": tol, "census": census.to_dict(orient="records"), "leave_one_out": loo_gates.to_dict(orient="records"),
           "replay_identity": {t: {"pass": identity[t], "largest_retained_difference": float(healthy[t]["largest_retained_difference"])} for t in TARGETS},
           "zero_force_identity": zero_force.to_dict(orient="records"),
           "leak_closed_loop": leak_closed.to_dict(orient="records"), "real_over_ideal": [float(starling.real_over_ideal.min()), float(starling.real_over_ideal.max())],
           "straylight": straylight.to_dict(orient="records"), "valves": valves.to_dict(orient="records"), "drift": drift.to_dict(orient="records"),
           "registries": {t: str(REGISTRIES / t / "temporal_faults_v2.yaml") for t in TARGETS}, "checkpoints": str(CHECKPOINTS), "elapsed_s": round(time.perf_counter() - started, 1), "attempt": str(ATTEMPT_ROOT), "run_mode": RUN_MODE}
(OUTPUT_ROOT / "run_summary.json").write_text(json.dumps(summary, indent=2, default=float))
print(f"[inspector_faults_v2 done] gates={summary['gates_passed']}/{summary['gates']} elapsed={summary['elapsed_s']}s summary={OUTPUT_ROOT / 'run_summary.json'} checkpoints={CHECKPOINTS}", flush=True)
plt.show()
