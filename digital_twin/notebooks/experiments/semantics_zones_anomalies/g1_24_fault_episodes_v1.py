# %% [markdown]
# # 1. Paired Fault Episodes
# Replay retained survey encounters for JWST and Roman healthy and with every G1-24 temporal fault, then measure which inspector channel each fault reaches.
#
# ## Contents
# - [1. Paired Fault Episodes](#1-paired-fault-episodes)
# - [2. Source & Reproducibility](#2-source--reproducibility)
# - [3. Episode Starts & Guard](#3-episode-starts--guard)
# - [4. Commands & Unit Plan](#4-commands--unit-plan)
# - [5. Paired Replay](#5-paired-replay)
# - [6. Channel Observability](#6-channel-observability)
# - [7. Index, Manifest & Compute](#7-index-manifest--compute)
#
# **Goal:** reference episodes in which a healthy control and a faulted episode differ only by the commanded fault, on two telescopes, from one code path.
# **Deliverables:** guard reports, seeded episode starts, every temporal command, step-rate truth tables per unit, an episode index, channel statistics against a measured null and a detection summary per family, band and channel.
# **Acceptance:** the guard reproduces retained states exactly on both targets, every planned unit completes, every cell carries the frozen episode count and every channel verdict cites its null false-alarm rate.

# %% [markdown]
# ## 2. Source & Reproducibility
# Each target's registry freezes the episodes per family and band and the horizon. The G1-23 specification sets the sensor rates and noise. Every random draw comes from the project seed.

# %% [markdown]
# ### 2.1 Imports
# Load the file, process, table, plotting and GPU APIs this experiment uses.

# %%
# Load the libraries this experiment uses, each with its role.
import concurrent.futures  # score episodes in parallel processes
import contextlib  # route per-command prints to a log
import json  # read and write records
import multiprocessing  # spawn scoring processes
import os  # read documented run parameters
import shutil  # copy the Roman encounter into the attempt
import subprocess  # run the guard and the replay workers
import sys  # locate the interpreter
import time  # stamp records and report elapsed time
from pathlib import Path  # manage project and artifact paths

import cupy as cp  # confirm the scheduled device the replay environments run on
import matplotlib.pyplot as plt  # starts, parameters, detection and compute figures
import numpy as np  # seeded selection and statistics
import pandas as pd  # episode index and detection tables
import psutil  # CPU, memory, disk and network samples
import yaml  # read the measurement specification
from IPython.display import display  # show tables in the executed notebook
from tqdm.auto import tqdm  # report loop progress

import dtlib  # locate the installed personal package
from dtlib import fault_episodes as fe  # replay, sampling and statistics
from dtlib import (
    fault_registry,  # validate each registry before any episode
    telemetry,  # background compute sampler for the closing figure
)
from programs.fault_inject import command as write_command  # the published temporal command writer

print(f"[G1-24 episodes imports] numpy={np.__version__} pandas={pd.__version__} cupy={cp.__version__} python={sys.version.split()[0]}", flush=True)
print(f"[G1-24 episodes imports] psutil={psutil.__version__} yaml={yaml.__version__} dtlib={Path(dtlib.__file__).parent}", flush=True)

# %% [markdown]
# ### 2.2 Parameters
# Every knob is read from the environment with its documented default. Test mode shortens the horizon and the episode count for structural checks only.

# %%
# Resolve the run parameters and assert the scheduled GPU.
PACKAGE_ROOT = Path(dtlib.__file__).resolve().parents[2]
RUN_MODE = os.environ.get("DT_RUN_MODE", "full")
STUDY, EXPERIMENT = "semantics_zones_anomalies", "g1_24_fault_episodes_v1"
TARGETS = os.environ.get("DT_FAULT_TARGETS", "jwst roman").split()
SEED = int(os.environ.get("DT_SEED", "50"))
ENCOUNTERS = {
    "jwst": Path(os.environ.get("DT_FAULT_ENCOUNTER_JWST", "/data/groups/digital_twin/records/runs/reuse_reproduction/native_observatory_v1__20260924T223821Z__apmc5__ece217/attempt/outputs/encounters/d033d2371e154994b2aeeb8d617bc8cd/5352ff168e9f4ec5a7cbc4f2a1e4266a")),
    "roman": Path(os.environ.get("DT_FAULT_ENCOUNTER_ROMAN", "/data/shared/ov-cache/observatory-sessions/apmc5/native_observatory_v1__20260930T223509Z__apmc5__2c523a/outputs/encounters/af22b502026841e99c003287e07fac83/f7bb290f5c04493988437868bb55f2a4")),
}
SEALED_PREFIX = "/data/groups/digital_twin/records/"
INSPECTOR_SPEC = Path(os.environ.get("DT_INSPECTOR_SPEC", str(PACKAGE_ROOT / "interface/v2/inspector_spec_v1.yaml")))
WORKERS = int(os.environ.get("DT_FAULT_WORKERS", "28"))
SCORE_WORKERS = int(os.environ.get("DT_FAULT_SCORE_WORKERS", str(WORKERS)))
STALL_S = float(os.environ.get("DT_FAULT_STALL_S", "900"))
POLL_S = float(os.environ.get("DT_FAULT_POLL_S", "15"))
GUARD_INTERVALS = int(os.environ.get("DT_FAULT_GUARD_INTERVALS", "24"))
NULL_QUANTILE = float(os.environ.get("DT_FAULT_NULL_QUANTILE", "0.99"))
EXPECTED_GPUS = int(os.environ.get("G1_24_EXPECTED_GPUS", "1"))
CHANNELS = ("inertial", "attitude_estimate", "battery_state")
SIMULATED = ("thrust_underperformance", "power_deviation")
# Attitude-estimate faults share the healthy physical trajectory and get separate command-derived truth records.
WORKER_ENV = {"NUMBA_NUM_THREADS": "1", "OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1", "MKL_NUM_THREADS": "1", "OBS_ENCOUNTER_KERNEL": "numba"}

if RUN_MODE not in {"full", "test"}:
    raise ValueError(f"DT_RUN_MODE must be full or test, received {RUN_MODE!r}")
invalid_targets = sorted(set(TARGETS) - set(ENCOUNTERS))
if not TARGETS or invalid_targets:
    raise ValueError(f"DT_FAULT_TARGETS must select one or more configured targets; invalid={invalid_targets}")
required_inputs = (INSPECTOR_SPEC, *(ENCOUNTERS[target] for target in TARGETS))
missing = [str(path) for path in required_inputs if not path.exists()]
if missing:
    raise FileNotFoundError(f"required inputs for {TARGETS} are absent: {missing}")
if not os.environ.get("SLURM_JOB_ID"):
    raise RuntimeError("the replay environments run on CUDA and require the notebook kernel inside a Slurm GPU allocation")
if cp.cuda.runtime.getDeviceCount() != EXPECTED_GPUS:
    raise RuntimeError(f"detected {cp.cuda.runtime.getDeviceCount()} CUDA devices, expected G1_24_EXPECTED_GPUS={EXPECTED_GPUS}")
device = cp.cuda.runtime.getDeviceProperties(0)
allotted = len(os.sched_getaffinity(0))
if allotted < WORKERS + 1:
    raise RuntimeError(f"DT_FAULT_WORKERS={WORKERS} single-threaded workers plus this kernel need {WORKERS + 1} CPUs, the allocation grants {allotted}")
print(f"[G1-24 episodes GPU] job={os.environ['SLURM_JOB_ID']} device={device['name'].decode() if isinstance(device['name'], bytes) else device['name']} vram_gib={device['totalGlobalMem'] / 2**30:.1f} cuda_runtime={cp.cuda.runtime.runtimeGetVersion()} cpus={allotted}", flush=True)
print(f"[G1-24 episodes start] mode={RUN_MODE} targets={TARGETS} seed={SEED} workers={WORKERS} score_workers={SCORE_WORKERS} stall_s={STALL_S} null_quantile={NULL_QUANTILE}", flush=True)

# %% [markdown]
# ### 2.3 Registries & Budget
# Validate each registry and read its frozen temporal budget; the run refuses a registry whose budget is not frozen or whose temporal families carry no reference runtime.

# %%
# Validate both registries and resolve the episodes per cell and the horizon.
started = time.perf_counter()
registries, registry_paths, budgets = {}, {}, {}
for target in tqdm(TARGETS, desc="Registries"):
    registry_paths[target] = PACKAGE_ROOT / f"config/targets/{target}/fault_registry.yaml"
    registry = fault_registry.load(registry_paths[target])
    report = fault_registry.validate(registry, PACKAGE_ROOT)
    for problem in report["problems"]:
        print(f"[G1-24 episodes registry problem] target={target} {problem}", flush=True)
    if report["problems"]:
        raise RuntimeError(f"{registry_paths[target]} has {len(report['problems'])} problems")
    temporal = registry["sample_budget"]["temporal"]
    episodes = int(temporal["episodes_per_cell"]["value"]) if RUN_MODE == "full" else int(os.environ.get("DT_FAULT_TEST_EPISODES", "2"))
    horizon = float(temporal["horizon_s"]["value"]) if RUN_MODE == "full" else float(os.environ.get("DT_FAULT_TEST_HORIZON_S", "300"))
    registries[target], budgets[target] = registry, {"episodes": episodes, "horizon_s": horizon}
    families = registry["families"]["temporal"]
    print(f"[G1-24 episodes registry] target={target} budget={registry['sample_budget']['status']} episodes_per_cell={episodes} horizon_s={horizon} families={list(families)} privilege_register={report['verdict']['privilege_register']['status']}", flush=True)
    for family_id, family in families.items():
        print(f"[G1-24 episodes family] target={target} id={family_id} class={family['family_class']} channel={family['channel']} bands={ {band: (row['min'], row['max']) for band, row in family['bands'].items()} } runtime={family['injection']['reference_runtime']}", flush=True)
spec = yaml.safe_load(INSPECTOR_SPEC.read_text(encoding="utf-8"))
INERTIAL_HZ = float(spec["sensors"]["inertial"]["sample_rate_hz"]["value"])
STATE_HZ = float(spec["sensors"]["attitude_estimate"]["sample_rate_hz"]["value"])
allowlist = set(spec["observable_allowlist"])
print(f"[G1-24 episodes sensors] inertial_hz={INERTIAL_HZ} attitude_estimate_hz={STATE_HZ} allowlist={sorted(allowlist)} spec={INSPECTOR_SPEC}", flush=True)

# %% [markdown]
# ### 2.4 Attempt & Encounter Inputs
# Adopt the allocated attempt. A sealed encounter stays where its record holds it; any other encounter is copied into the attempt inputs so it is sealed with this attempt. Every encounter file is hashed.

# %%
# Adopt the attempt, copy unsealed encounters and hash every encounter file.
if not os.environ.get("DT_ATTEMPT_ROOT"):
    raise RuntimeError("allocate the attempt with tools/allocate_attempt.py and pass DT_ATTEMPT_ROOT")
ATTEMPT_ROOT = Path(os.environ["DT_ATTEMPT_ROOT"]).resolve()
OUTPUT_ROOT = ATTEMPT_ROOT / "outputs"
FIGURE_ROOT = OUTPUT_ROOT / "figures"
for directory in (OUTPUT_ROOT, FIGURE_ROOT, ATTEMPT_ROOT / "inputs" / "encounters", ATTEMPT_ROOT / "logs"):
    directory.mkdir(parents=True, exist_ok=True)


def write_json_atomic(path: Path, payload) -> None:
    """Write a JSON record through a temporary file."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2, default=str) + "\n", encoding="utf-8")
    temporary.replace(path)


write_json_atomic(OUTPUT_ROOT / "run_metadata.json", {"schema": "g1_24_episode_run_metadata_v1", "run_mode": RUN_MODE,
                                                       "targets": TARGETS, "episodes_per_cell": {target: budgets[target]["episodes"] for target in TARGETS},
                                                       "horizon_s": {target: budgets[target]["horizon_s"] for target in TARGETS},
                                                       "attempt_id": ATTEMPT_ROOT.name, "slurm_job_id": os.environ["SLURM_JOB_ID"],
                                                       "registry_paths": {target: str(path.relative_to(PACKAGE_ROOT)) for target, path in registry_paths.items()},
                                                       "registry_sha256": {target: fe.sha256_file(path) for target, path in registry_paths.items()}})


def hash_tree(root: Path) -> list[dict]:
    """Digest every file under one directory with parallel readers."""
    files = sorted(path for path in Path(root).rglob("*") if path.is_file())
    with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, allotted)) as pool:
        digests = list(tqdm(pool.map(fe.sha256_file, files), total=len(files), desc=f"Hash {Path(root).name[:12]}"))
    return [{"path": str(path), "bytes": path.stat().st_size, "sha256": digest} for path, digest in zip(files, digests, strict=True)]


encounter_dirs, input_rows = {}, []
for target in TARGETS:
    source = ENCOUNTERS[target]
    if str(source).startswith(SEALED_PREFIX):
        encounter_dirs[target] = source
        print(f"[G1-24 episodes encounter] target={target} sealed={source}", flush=True)
    else:
        destination = ATTEMPT_ROOT / "inputs" / "encounters" / target
        if destination.is_dir() and len(list(destination.iterdir())) == len(list(source.iterdir())):
            print(f"[G1-24 episodes encounter] target={target} cache hit {destination} files={len(list(destination.iterdir()))} source={source}", flush=True)
        else:
            copy_started = time.perf_counter()
            print(f"[G1-24 episodes encounter] target={target} copying {source} -> {destination}", flush=True)
            shutil.copytree(source, destination, dirs_exist_ok=True)
            print(f"[G1-24 episodes encounter] target={target} copied files={len(list(destination.iterdir()))} elapsed_s={time.perf_counter() - copy_started:.1f}", flush=True)
        encounter_dirs[target] = destination
    rows = hash_tree(encounter_dirs[target])
    input_rows += [{"target": target, "encounter": source.name, "file": str(Path(row["path"]).relative_to(encounter_dirs[target])), "bytes": row["bytes"], "sha256": row["sha256"]} for row in rows]
    print(f"[G1-24 episodes encounter] target={target} files={len(rows)} bytes={sum(row['bytes'] for row in rows)} dir={encounter_dirs[target]}", flush=True)

gravity_model = None
gravity_source = os.environ.get("DT_FAULT_GRAVITY_SOURCE")
if TARGETS == ["jwst"]:
    if not gravity_source:
        raise RuntimeError("set DT_FAULT_GRAVITY_SOURCE to the accessible, hash-matching EGM96 input directory")
    gravity_chain = fe.encounter_chain(encounter_dirs["jwst"])
    gravity_model = fe.stage_gravity_inputs(Path(gravity_source), ATTEMPT_ROOT, gravity_chain[0]["checkpoint"])
    os.environ["DT_FAULT_GRAVITY_ROOT"] = str(ATTEMPT_ROOT)
    print("[G1-24 episodes gravity] staged hash-pinned EGM96 metadata and coefficients in the attempt inputs", flush=True)
elif gravity_source:
    raise ValueError("DT_FAULT_GRAVITY_SOURCE is supported only for JWST-only runs")

pd.DataFrame(input_rows).to_csv(ATTEMPT_ROOT / "inputs" / "encounter_manifest.csv", index=False)
# inputs are named package-relative, by sealed record or attempt-relative, so no output names a private root
recorded_encounters = {t: str(d) if str(d).startswith(SEALED_PREFIX) else str(d.relative_to(ATTEMPT_ROOT)) for t, d in encounter_dirs.items()}
write_json_atomic(OUTPUT_ROOT / "inputs.json", {"registries": {t: {"path": str(p.relative_to(PACKAGE_ROOT)), "sha256": fe.sha256_file(p)} for t, p in registry_paths.items()},
                                               "inspector_spec": {"path": str(INSPECTOR_SPEC.relative_to(PACKAGE_ROOT)), "sha256": fe.sha256_file(INSPECTOR_SPEC)},
                                               "encounters": recorded_encounters, "encounter_sources": {t: ENCOUNTERS[t].name for t in TARGETS},
                                               "encounter_manifest": "inputs/encounter_manifest.csv", "gravity_model": gravity_model})
print(f"[G1-24 episodes inputs] attempt={ATTEMPT_ROOT} encounter_files={len(input_rows)} manifest={ATTEMPT_ROOT / 'inputs' / 'encounter_manifest.csv'}", flush=True)

# %% [markdown]
# #### 2.4.1 Compute Sampling
# Sample CPU, memory, disk, network and the allocated device on a fixed cadence for the whole run, labelled by phase.

# %%
# Start the compute sampler that feeds the final compute figure.
sampler = telemetry.Sampler(interval_s=POLL_S).start()
sampler.set_phase("inputs")
print(f"[G1-24 episodes compute] sampling every {POLL_S} s with dtlib.telemetry.Sampler", flush=True)
print(f"[G1-24 episodes compute] cpus={psutil.cpu_count()} ram_gib={psutil.virtual_memory().total / 2**30:.0f} phase={sampler.phase}", flush=True)

# %% [markdown]
# ## 3. Episode Starts & Guard
# Draw distinct survey starts whose next horizon of retained intervals stays inside one running survey, then prove that the fault hook changes nothing while it is inactive.

# %% [markdown]
# ### 3.1 Episode Starts
# Every episode id names one start per target; its healthy control is shared by every family and band drawn on it.

# %%
# Select seeded survey starts per target and plot them against the survey.
sampler.set_phase("starts")
chains, starts = {}, {}
for target in tqdm(TARGETS, desc="Episode starts"):
    chains[target] = fe.encounter_chain(encounter_dirs[target])
    starts[target] = fe.survey_starts(chains[target], budgets[target]["horizon_s"], budgets[target]["episodes"], registries[target]["seed_base"], SEED, target)
    survey = [row["et"] for row in chains[target] if row["phase"] == "survey"]
    write_json_atomic(OUTPUT_ROOT / "starts" / f"{target}_starts.json", {"target": target, "seed": SEED, "horizon_s": budgets[target]["horizon_s"],
                                                                          "episodes": [{"episode": e, "start_index": i, "start_et": chains[target][i]["et"]} for e, i in enumerate(starts[target])]})
    print(f"[G1-24 episodes starts] target={target} checkpoints={len(chains[target])} survey_checkpoints={len(survey)} survey_s={survey[-1] - survey[0]:.0f} episodes={len(starts[target])} first_et={chains[target][starts[target][0]]['et']:.1f}", flush=True)
figure, axes = plt.subplots(1, len(TARGETS), figsize=(6 * len(TARGETS), 3), squeeze=False)
for axis, target in zip(axes[0], TARGETS, strict=True):
    survey = np.array([row["et"] for row in chains[target] if row["phase"] == "survey"])
    offsets = np.array([chains[target][i]["et"] for i in starts[target]]) - survey[0]
    axis.hist(offsets, bins=25, color="#76b900")
    axis.axvspan(0, survey[-1] - survey[0], color="#3a3a3a", alpha=0.2)
    axis.set_title(f"{target} episode starts within the survey")
    axis.set_xlabel("seconds from survey start")
figure.tight_layout()
figure.savefig(FIGURE_ROOT / "episode_starts.png", dpi=110)
write_json_atomic(FIGURE_ROOT / "episode_starts.sidecar.json", {t: {"episodes": len(starts[t]), "start_indices": starts[t]} for t in TARGETS})
plt.show()
print(f"[G1-24 episodes figure] path={FIGURE_ROOT / 'episode_starts.png'} episodes={ {t: len(starts[t]) for t in TARGETS} }", flush=True)

# %% [markdown]
# ### 3.2 Healthy-Replay Guard
# Replay retained intervals healthy, with an empty window and with a window outside the replay; every replay must match the retained states with zero difference and the three step histories must be bit-identical.

# %%
# Run the guard on each target at its first episode start.
sampler.set_phase("guard")
guards = {}
for target in tqdm(TARGETS, desc="Guard"):
    out = OUTPUT_ROOT / "guard" / f"{target}_guard.json"
    command = [sys.executable, "-u", "-m", "programs.fault_episode", "guard", "--encounter-dir", str(encounter_dirs[target]), "--start-index", str(starts[target][0]), "--intervals", str(GUARD_INTERVALS), "--out", str(out)]
    print(f"[G1-24 episodes guard start] target={target} start_index={starts[target][0]} intervals={GUARD_INTERVALS} out={out}", flush=True)
    result = subprocess.run(command, cwd=PACKAGE_ROOT, env={**os.environ, **WORKER_ENV, "PYTHONPATH": str(PACKAGE_ROOT / "src")}, capture_output=True, text=True)
    print(result.stdout.strip()[-2000:], flush=True)
    if result.returncode != 0:
        raise RuntimeError(f"guard failed for {target}: {result.stderr[-2000:]}")
    guards[target] = json.loads(out.read_text(encoding="utf-8"))
    print(f"[G1-24 episodes guard] target={target} reproduces_retained={guards[target]['reproduces_retained']} bit_identical={guards[target]['inactive_windows_bit_identical']} kernels={guards[target]['kernels']} largest={guards[target]['largest_retained_difference']}", flush=True)
display(pd.DataFrame([{"target": t, "intervals": g["intervals"], "steps": g["steps"], "reproduces_retained": g["reproduces_retained"], "bit_identical": g["inactive_windows_bit_identical"], "kernels": g["kernels"]} for t, g in guards.items()]))

# %% [markdown]
# ## 4. Commands & Unit Plan
# Write every temporal command with the published writer, then plan one simulated unit per healthy control and per dynamic fault.

# %% [markdown]
# ### 4.1 Temporal Commands
# The command seed is the project seed plus the episode id, so a family and band's draws differ across episodes and repeat exactly across runs.

# %%
# Write every command and plot the drawn parameters per family and band.
sampler.set_phase("commands")
command_rows = []
command_log = ATTEMPT_ROOT / "logs" / "commands.log"
with command_log.open("w", encoding="utf-8") as log, contextlib.redirect_stdout(log):
    for target in tqdm(TARGETS, desc="Command targets"):
        horizon = budgets[target]["horizon_s"]
        for family_id, family in registries[target]["families"]["temporal"].items():
            for band in family["bands"]:
                for episode in range(budgets[target]["episodes"]):
                    out = OUTPUT_ROOT / "commands" / target / family_id / band / f"e{episode:03d}"
                    record = write_command(registry_paths[target], family_id, band, SEED + episode, horizon, out)
                    command_rows.append({"target": target, "family": family_id, "severity": band, "episode": episode, "path": str(out / "fault_command.json"),
                                         "parameter": record[family["parameter"]["name"]], "onset_s": record["onset_s"], "duration_s": record["duration_s"],
                                         "mode": record.get("mode"), "thruster": record.get("thruster")})
commands = pd.DataFrame(command_rows)
print(f"[G1-24 episodes commands] written={len(commands)} log={command_log} per_target={commands.groupby('target').size().to_dict()}", flush=True)
display(commands.groupby(["target", "family", "severity"]).agg(episodes=("episode", "count"), parameter_min=("parameter", "min"), parameter_max=("parameter", "max"), onset_mean_s=("onset_s", "mean"), duration_mean_s=("duration_s", "mean")))
temporal_ids = list(registries[TARGETS[0]]["families"]["temporal"])
figure, axes = plt.subplots(1, len(temporal_ids), figsize=(5 * len(temporal_ids), 3.2), squeeze=False)
for axis, family_id in zip(axes[0], temporal_ids, strict=True):
    for band, colour in zip(("minor", "moderate", "severe"), ("#a9d46f", "#76b900", "#3f6300"), strict=True):
        values = commands[(commands.family == family_id) & (commands.severity == band)].parameter
        axis.hist(values, bins=20, color=colour, alpha=0.8, label=band)
    axis.set_title(family_id)
    axis.legend()
figure.tight_layout()
figure.savefig(FIGURE_ROOT / "command_parameters.png", dpi=110)
write_json_atomic(FIGURE_ROOT / "command_parameters.sidecar.json", commands.groupby(["target", "family", "severity"]).parameter.describe().reset_index().to_dict(orient="records"))
plt.show()

# %% [markdown]
# ### 4.2 Unit Plan
# A unit is one simulated episode: a healthy control per episode id, and one per dynamic fault command. Attitude-estimate faults reuse the healthy truth because they change only the measurement.

# %%
# Build the interleaved unit plan the workers share by index.
sampler.set_phase("plan")
units = []
for episode in tqdm(range(max(budgets[t]["episodes"] for t in TARGETS)), desc="Plan episodes"):
    for target in TARGETS:
        if episode >= budgets[target]["episodes"]:
            continue
        base = {"target": target, "episode": episode, "start_index": starts[target][episode], "encounter_dir": str(encounter_dirs[target]), "horizon_s": budgets[target]["horizon_s"]}
        units.append({**base, "unit_id": f"{target}_healthy_e{episode:03d}", "kind": "healthy", "family": None, "severity": None})
        for row in commands[(commands.target == target) & (commands.episode == episode) & commands.family.isin(SIMULATED)].itertuples():
            units.append({**base, "unit_id": f"{target}_{row.family}_{row.severity}_e{episode:03d}", "kind": "faulted", "family": row.family, "severity": row.severity, "command_path": row.path})
PLAN_PATH = OUTPUT_ROOT / "plan" / "units.jsonl"
PLAN_PATH.parent.mkdir(parents=True, exist_ok=True)
PLAN_PATH.write_text("".join(json.dumps(unit) + "\n" for unit in units), encoding="utf-8")
plan = pd.DataFrame(units)
print(f"[G1-24 episodes plan] units={len(units)} workers={WORKERS} plan={PLAN_PATH} sha256={fe.sha256_file(PLAN_PATH)[:12]}", flush=True)
display(plan.groupby(["target", "kind"]).size().rename("units").reset_index())

# %% [markdown]
# ## 5. Paired Replay
# Run the planned units across single-threaded workers inside the allocation. Each worker owns every unit whose plan index matches its id, skips units already complete and appends a heartbeat per unit.

# %% [markdown]
# ### 5.1 Worker Run
# A run that writes no heartbeat for the stall window is probed and refused; work that is still progressing is never cut short.

# %%
# Launch the workers and follow their heartbeats until every unit is complete.
sampler.set_phase("replay")
EPISODE_ROOT = OUTPUT_ROOT / "episodes"
(EPISODE_ROOT / "logs").mkdir(parents=True, exist_ok=True)
replay_started = time.perf_counter()
processes = []
for worker in range(WORKERS):
    log = (EPISODE_ROOT / "logs" / f"worker_{worker:03d}.log").open("a", encoding="utf-8")
    processes.append(subprocess.Popen([sys.executable, "-u", "-m", "programs.fault_episode", "run", "--plan", str(PLAN_PATH), "--worker", str(worker), "--workers", str(WORKERS),
                                       "--out-dir", str(EPISODE_ROOT), "--rate-hz", str(INERTIAL_HZ), "--state-hz", str(STATE_HZ)],
                                      cwd=PACKAGE_ROOT, env={**os.environ, **WORKER_ENV, "PYTHONPATH": str(PACKAGE_ROOT / "src")}, stdout=log, stderr=subprocess.STDOUT))
print(f"[G1-24 episodes replay start] workers={len(processes)} pids={[p.pid for p in processes][:4]}... units={len(units)} out={EPISODE_ROOT}", flush=True)


def completed_units() -> int:
    """Count unit records already written."""
    return sum(1 for unit in units if (EPISODE_ROOT / unit["target"] / "truth" / f"{unit['unit_id']}.json").is_file())


last_progress, last_done = time.time(), completed_units()
bar = tqdm(total=len(units), initial=last_done, desc="Replay units")
while any(process.poll() is None for process in processes):
    time.sleep(POLL_S)
    done = completed_units()
    beats = [path.stat().st_mtime for path in (EPISODE_ROOT / "heartbeats").glob("*.jsonl")] if (EPISODE_ROOT / "heartbeats").is_dir() else []
    newest = max(beats) if beats else last_progress
    if done > last_done:
        bar.update(done - last_done)
        last_done, last_progress = done, time.time()
    elapsed = time.perf_counter() - replay_started
    rate = done / elapsed * 3600 if elapsed > 0 else 0.0
    alive = sum(process.poll() is None for process in processes)
    # heartbeat ages compare file times, so they are read on the same wall clock
    now = time.time()
    print(f"[G1-24 episodes replay] done={done}/{len(units)} alive_workers={alive} units_per_hour={rate:.0f} elapsed_s={elapsed:.0f} newest_heartbeat_age_s={now - newest:.0f}", flush=True)
    if now - max(newest, last_progress) > STALL_S:
        probes = [{"pid": p.pid, "status": psutil.Process(p.pid).status(), "cpu_percent": psutil.Process(p.pid).cpu_percent(interval=1.0)} for p in processes if p.poll() is None]
        print(f"[G1-24 episodes stall probe] stall_s={STALL_S} probes={probes}", flush=True)
        if not any(probe["cpu_percent"] > 0 for probe in probes):
            for process in processes:
                process.terminate()
            raise RuntimeError(f"no heartbeat for {STALL_S} s and no worker using CPU; see {EPISODE_ROOT / 'logs'}")
bar.close()
codes = [process.returncode for process in processes]
if any(codes):
    raise RuntimeError(f"replay workers failed with return codes {codes}; see {EPISODE_ROOT / 'logs'}")
replay_elapsed = time.perf_counter() - replay_started
print(f"[G1-24 episodes replay done] units={completed_units()}/{len(units)} elapsed_s={replay_elapsed:.0f} units_per_hour={len(units) / replay_elapsed * 3600:.0f}", flush=True)

# %% [markdown]
# ### 5.2 Completeness & Shared Tables
# Load every unit record, confirm each one completed with both tables, and point any faulted unit whose tables equal its healthy control's at the control's tables instead of keeping a duplicate.

# %%
# Assemble the episode index and replace identical faulted tables by references.
sampler.set_phase("index")
index_rows = []
for unit in tqdm(units, desc="Index units"):
    record_path = EPISODE_ROOT / unit["target"] / "truth" / f"{unit['unit_id']}.json"
    record = json.loads(record_path.read_text(encoding="utf-8"))
    for key in ("inertial_parquet", "state_parquet"):
        if not (record_path.parent / record[key]).is_file():
            raise FileNotFoundError(f"{record_path} names {record[key]}, which is absent")
    index_rows.append({"unit_id": unit["unit_id"], "target": unit["target"], "kind": unit["kind"], "family": unit["family"], "severity": unit["severity"], "episode": unit["episode"],
                       "start_index": unit["start_index"], "start_et": record["start_et"], "end_et": record["end_et"], "status": record["status"], "phase": record["phase"],
                       "intervals": record["intervals"], "events": len(record["events"]), "kernels": ",".join(record["kernels"]), "faulted_nozzle_duty_in_window": record["faulted_nozzle_duty_in_window"],
                       "largest_retained_difference": record["largest_retained_difference"], "record": str(record_path.relative_to(OUTPUT_ROOT)),
                       "inertial_parquet": str((record_path.parent / record["inertial_parquet"]).relative_to(OUTPUT_ROOT)), "inertial_sha256": record["inertial_parquet_sha256"],
                       "state_parquet": str((record_path.parent / record["state_parquet"]).relative_to(OUTPUT_ROOT)), "state_sha256": record["state_parquet_sha256"],
                       "command": str(Path(unit["command_path"]).relative_to(OUTPUT_ROOT)) if unit.get("command_path") else None, "tables_shared_with": None})
index = pd.DataFrame(index_rows)
healthy = index[index.kind == "healthy"].set_index(["target", "episode"])
shared = 0
for position, row in index[index.kind == "faulted"].iterrows():
    control = healthy.loc[(row.target, row.episode)]
    if row.inertial_sha256 == control.inertial_sha256 and row.state_sha256 == control.state_sha256:
        for key in ("inertial_parquet", "state_parquet"):
            (OUTPUT_ROOT / row[key]).unlink()
            index.at[position, key] = control[key]
        index.at[position, "tables_shared_with"] = control.unit_id
        shared += 1
measurement_rows = []
for row in commands[commands.family == "attitude_estimate_bias"].itertuples():
    control = healthy.loc[(row.target, row.episode)]
    control_record = json.loads((OUTPUT_ROOT / control["record"]).read_text(encoding="utf-8"))
    command = json.loads(Path(row.path).read_text(encoding="utf-8"))
    unit_id = f"{row.target}_{row.family}_{row.severity}_e{row.episode:03d}"
    command_relative = Path(row.path).relative_to(OUTPUT_ROOT).as_posix()
    unit = {**control_record["unit"], "unit_id": unit_id, "kind": "faulted", "family": row.family,
            "severity": row.severity, "command_path": command_relative}
    truth_record = fe.measurement_fault_truth_record(control_record, command, unit)
    truth_path = EPISODE_ROOT / row.target / "truth" / f"{unit_id}.json"
    fe.write_json_atomic(truth_path, truth_record)
    measurement_rows.append({"unit_id": unit_id, "target": row.target, "kind": "faulted", "family": row.family,
                            "severity": row.severity, "episode": int(row.episode), "start_index": int(control["start_index"]),
                            "start_et": float(control["start_et"]), "end_et": float(control["end_et"]),
                            "status": control["status"], "phase": control["phase"], "intervals": int(control["intervals"]),
                            "events": len(truth_record["events"]), "kernels": control["kernels"],
                            "faulted_nozzle_duty_in_window": None, "largest_retained_difference": 0.0,
                            "record": str(truth_path.relative_to(OUTPUT_ROOT)),
                            "inertial_parquet": control["inertial_parquet"], "inertial_sha256": control["inertial_sha256"],
                            "state_parquet": control["state_parquet"], "state_sha256": control["state_sha256"],
                            "command": command_relative, "tables_shared_with": control["unit_id"]})
if measurement_rows:
    index = pd.concat([index, pd.DataFrame(measurement_rows)], ignore_index=True)
print(f"[G1-24 episodes index] measurement_only_faults={len(measurement_rows)}", flush=True)
pq_path = OUTPUT_ROOT / "episodes_index.parquet"
index.to_parquet(pq_path, index=False)
statuses = index.groupby(["target", "kind", "status"]).size().rename("units").reset_index()
print(f"[G1-24 episodes index] units={len(index)} faulted_tables_shared_with_healthy={shared} healthy_retained_difference_max={index[index.kind == 'healthy'].largest_retained_difference.max()} out={pq_path}", flush=True)
display(statuses)
display(index[index.family == "thrust_underperformance"].groupby(["target", "severity"]).faulted_nozzle_duty_in_window.describe())

# %% [markdown]
# ## 6. Channel Observability
# Draw each faulted stream and an independent healthy stream from the G1-23 noise models, score them inside the fault window and compare the score with the null of two healthy draws over the same window.

# %% [markdown]
# ### 6.1 Scoring
# One task per target and episode samples its healthy control twice and every faulted unit once; tasks run in parallel processes.

# %%
# Score every faulted unit in every channel against its episode's null.
sampler.set_phase("scoring")
tasks = []
for target in TARGETS:
    axis_body = json.loads((OUTPUT_ROOT / healthy.loc[(target, 0)].record).read_text(encoding="utf-8"))["camera_axis_body"]
    for episode in range(budgets[target]["episodes"]):
        faulted = []
        for row in commands[(commands.target == target) & (commands.episode == episode)].itertuples():
            unit = index[(index.target == target) & (index.episode == episode) & (index.family == row.family) & (index.severity == row.severity)]
            tables = [str(OUTPUT_ROOT / unit.iloc[0].inertial_parquet), str(OUTPUT_ROOT / unit.iloc[0].state_parquet)] if len(unit) else None
            faulted.append({"unit_id": f"{target}_{row.family}_{row.severity}_e{episode:03d}", "tables": tables, "command_path": row.path})
        control = index[(index.target == target) & (index.episode == episode) & (index.kind == "healthy")].iloc[0]
        tasks.append({"target": target, "episode": episode, "healthy_tables": [str(OUTPUT_ROOT / control.inertial_parquet), str(OUTPUT_ROOT / control.state_parquet)], "spec_path": str(INSPECTOR_SPEC),
                      "camera_axis_body": axis_body, "noise_seed_a": fe.noise_seed(SEED, target, episode, "A"), "noise_seed_b": fe.noise_seed(SEED, target, episode, "B"),
                      "channels": list(CHANNELS), "faulted": faulted})
print(f"[G1-24 episodes scoring start] tasks={len(tasks)} faulted_per_task={len(tasks[0]['faulted'])} channels={list(CHANNELS)} score_workers={SCORE_WORKERS}", flush=True)
score_started = time.perf_counter()
rows = []
with concurrent.futures.ProcessPoolExecutor(max_workers=SCORE_WORKERS, mp_context=multiprocessing.get_context("spawn")) as pool:
    for result in tqdm(pool.map(fe.score_episode, tasks), total=len(tasks), desc="Score episodes"):
        rows += result
statistics = pd.DataFrame(rows)
statistics.to_parquet(OUTPUT_ROOT / "channel_statistics.parquet", index=False)
print(f"[G1-24 episodes scoring] tasks={len(tasks)} rows={len(statistics)} score_workers={SCORE_WORKERS} elapsed_s={time.perf_counter() - score_started:.1f} out={OUTPUT_ROOT / 'channel_statistics.parquet'}", flush=True)

# %% [markdown]
# ### 6.2 Detection Summary
# A faulted unit is detected in a channel when its statistic exceeds the configured quantile of its cell's null statistics. The threshold is fitted on even episodes and applied to odd ones and the reverse, so no unit is scored against a threshold it helped set. Battery housekeeping is deterministic and not on the observable allowlist; it is reported as housekeeping truth.

# %%
# Fit two-fold null thresholds and summarise detection per family, band and channel.
sampler.set_phase("detection")
statistics["fold"] = statistics.episode % 2
statistics["detected"] = False
statistics["null_alarm"] = False
for key, group in tqdm(statistics.groupby(["target", "family", "severity", "channel"]), desc="Null thresholds"):
    for fold in (0, 1):
        fit, held = group[group.fold != fold], group[group.fold == fold]
        if key[3] == "battery_state":
            threshold = 0.0
        else:
            nulls = fit.null_statistic.dropna()
            threshold = float(np.quantile(nulls, NULL_QUANTILE)) if len(nulls) else np.inf
        statistics.loc[held.index, "threshold"] = threshold
        # a dropout is seen as missing samples, so an unavailable stream counts as detected
        statistics.loc[held.index, "detected"] = (held.statistic.fillna(-np.inf) > threshold) | (held.invalid_samples > 0)
        statistics.loc[held.index, "null_alarm"] = held.null_statistic.fillna(-np.inf) > threshold
statistics["channel_on_allowlist"] = statistics.channel.isin(allowlist)
summary = statistics.groupby(["target", "family", "severity", "channel"]).agg(episodes=("episode", "nunique"), detected_fraction=("detected", "mean"), null_alarm_fraction=("null_alarm", "mean"),
                                                                           median_statistic=("statistic", "median"), median_null=("null_statistic", "median"), dropout_units=("invalid_samples", lambda v: int((v > 0).sum())),
                                                                           on_allowlist=("channel_on_allowlist", "first")).reset_index()
summary.to_csv(OUTPUT_ROOT / "detection_summary.csv", index=False)
statistics.to_parquet(OUTPUT_ROOT / "channel_statistics.parquet", index=False)
print(f"[G1-24 episodes detection] cells={len(summary)} null_quantile={NULL_QUANTILE} out={OUTPUT_ROOT / 'detection_summary.csv'}", flush=True)
display(summary.pivot_table(index=["target", "family", "severity"], columns="channel", values="detected_fraction"))
display(summary.pivot_table(index=["target", "family", "severity"], columns="channel", values="null_alarm_fraction"))

# %% [markdown]
# ### 6.3 Detection Figures
# Plot the detected fraction per band for each family and channel on both targets, and each statistic against the null threshold.

# %%
# Draw detection fractions and statistics against thresholds with their sidecars.
figure, axes = plt.subplots(len(TARGETS), len(temporal_ids), figsize=(5 * len(temporal_ids), 3.4 * len(TARGETS)), squeeze=False)
for row_axes, target in zip(axes, TARGETS, strict=True):
    for axis, family_id in zip(row_axes, temporal_ids, strict=True):
        cell = summary[(summary.target == target) & (summary.family == family_id)].pivot(index="severity", columns="channel", values="detected_fraction").reindex(["minor", "moderate", "severe"])
        cell.plot.bar(ax=axis, color=["#76b900", "#3f6300", "#9a9a9a"][: len(cell.columns)], rot=0)
        axis.set_ylim(0, 1.05)
        axis.set_title(f"{target} {family_id}")
        axis.set_ylabel("detected fraction")
figure.tight_layout()
figure.savefig(FIGURE_ROOT / "detection_fraction.png", dpi=110)
write_json_atomic(FIGURE_ROOT / "detection_fraction.sidecar.json", summary.to_dict(orient="records"))
plt.show()
print(f"[G1-24 episodes figure] path={FIGURE_ROOT / 'detection_fraction.png'} cells={len(summary)}", flush=True)
scored = statistics[statistics.channel != "battery_state"].merge(commands[["target", "family", "severity", "episode", "parameter"]], on=["target", "family", "severity", "episode"])
figure, axes = plt.subplots(len(TARGETS), 2, figsize=(11, 3.4 * len(TARGETS)), squeeze=False)
for row_axes, target in zip(axes, TARGETS, strict=True):
    for axis, (family_id, channel) in zip(row_axes, (("thrust_underperformance", "inertial"), ("attitude_estimate_bias", "attitude_estimate")), strict=True):
        cell = scored[(scored.target == target) & (scored.family == family_id) & (scored.channel == channel)]
        axis.scatter(cell.parameter, cell.statistic, s=8, c=cell.detected.map({True: "#76b900", False: "#9a9a9a"}))
        axis.axhline(cell.threshold.median(), color="#3f6300", linestyle=":")
        axis.set_yscale("log")
        axis.set_title(f"{target} {family_id} in {channel}")
        axis.set_xlabel("commanded parameter")
figure.tight_layout()
figure.savefig(FIGURE_ROOT / "statistic_vs_parameter.png", dpi=110)
write_json_atomic(FIGURE_ROOT / "statistic_vs_parameter.sidecar.json", scored[["target", "family", "severity", "episode", "channel", "parameter", "statistic", "threshold", "detected"]].to_dict(orient="records"))
plt.show()
print(f"[G1-24 episodes figure] path={FIGURE_ROOT / 'statistic_vs_parameter.png'} points={len(scored)}", flush=True)

# %% [markdown]
# ## 7. Index, Manifest & Compute
# Hash every output, then plot the compute the run used per phase.

# %% [markdown]
# ### 7.1 Output Manifest
# Every output file carries its digest and size.

# %%
# Hash every output file into the attempt manifest.
sampler.set_phase("manifest")
manifest = [{"path": str(Path(row["path"]).relative_to(OUTPUT_ROOT)), "bytes": row["bytes"], "sha256": row["sha256"]} for row in hash_tree(OUTPUT_ROOT) if not row["path"].endswith(".tmp") and Path(row["path"]).name != "compute.jsonl"]
pd.DataFrame(manifest).to_csv(OUTPUT_ROOT / "manifest.csv", index=False)
print(f"[G1-24 episodes manifest] files={len(manifest)} bytes={sum(row['bytes'] for row in manifest)} out={OUTPUT_ROOT / 'manifest.csv'}", flush=True)

# %% [markdown]
# ### 7.2 Compute Usage
# Plot CPU, memory, device utilization, device memory, disk and network over the run, shaded by phase.

# %%
# Stop the sampler, draw the compute figure and print the run summary.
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
figure.savefig(FIGURE_ROOT / "compute_usage.png", dpi=110)
print(f"[G1-24 episodes compute] samples={len(compute)} phases={compute.phase.unique().tolist()} figure={FIGURE_ROOT / 'compute_usage.png'}", flush=True)
write_json_atomic(FIGURE_ROOT / "compute_usage.sidecar.json", compute.groupby("phase", sort=False).agg(minutes=("minutes", lambda v: float(v.max() - v.min())), cpu_pct_median=("cpu_pct", "median"), gpu_util_median=("gpu_util_pct", "median"), gpu_mem_mib_max=("gpu_mem_mib", "max")).reset_index().to_dict(orient="records"))
plt.show()
run_summary = {"targets": TARGETS, "units": len(index), "guard": {t: guards[t]["reproduces_retained"] and guards[t]["inactive_windows_bit_identical"] for t in TARGETS}, "workers": WORKERS,
               "replay_units_per_hour": round(len(units) / replay_elapsed * 3600, 1), "detection_cells": len(summary), "elapsed_s": round(time.perf_counter() - started, 1),
               "attempt": str(ATTEMPT_ROOT), "episodes_index": str(pq_path), "detection_summary": str(OUTPUT_ROOT / "detection_summary.csv")}
write_json_atomic(OUTPUT_ROOT / "run_summary.json", run_summary)
print(f"[g1_24_fault_episodes_v1 done] {run_summary}", flush=True)
