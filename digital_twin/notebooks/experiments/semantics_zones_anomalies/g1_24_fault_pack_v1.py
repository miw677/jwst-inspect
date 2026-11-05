# %% [markdown]
# # 1. Fault Pack
# Assemble the G1-24 multimodal anomaly ground truth and fault-injection pack for JWST and Roman from the G1-12S variant runs and the G1-24 paired episode runs, and stage it for publication as `digital_twin/fault_pack`.
#
# ## Contents
# - [1. Fault Pack](#1-fault-pack)
# - [2. Source & Reproducibility](#2-source--reproducibility)
# - [3. Visual Evidence](#3-visual-evidence)
# - [4. Temporal Evidence](#4-temporal-evidence)
# - [5. Pack Assembly](#5-pack-assembly)
# - [6. Benchmark & Budget](#6-benchmark--budget)
# - [7. Publication Staging & Compute](#7-publication-staging--compute)
#
# **Goal:** one pack Groups 2 and 3 can sample from, in which every positive is a measured positive and every truth field stays supervision-only, built the same way for any target with a registry.
# **Deliverables:** event-level truth, a spatial-mask index, channel observability for every fault and channel, matched healthy and anomalous pairs, a plausibility report, the frozen sample budget against what the runs achieved, a JWST and Roman benchmark, a runnable sampling example, a manifest and the reproduction record.
# **Acceptance:** every input run passed its own acceptance, every visual label comes from its own capture with below resolution outranking every other state, every temporal verdict cites its null, every frozen cell is met or named, and no published file names a private path.

# %% [markdown]
# ## 2. Source & Reproducibility
# Name the variant runs and the episode run by attempt. A run is read from its sealed record when the seal exists and from its attempt otherwise; either way the pack cites the sealed record the run carries.

# %% [markdown]
# ### 2.1 Imports
# Load the file, table, plotting and GPU APIs used to assemble the pack.

# %%
# Load the libraries this experiment uses, each with its role.
import contextlib  # route regenerated-command prints to a log
import json  # read run records and write pack documents
import os  # read documented run parameters
import shutil  # copy run artifacts into the pack tree
import subprocess  # run the sampling example against the assembled pack
import sys  # locate the interpreter
import time  # stamp records and report elapsed time
from pathlib import Path  # manage project and artifact paths

import cupy as cp  # mask and buffer statistics on the allocated GPU
import jsonschema  # validate every truth record against the shared schema
import matplotlib.pyplot as plt  # contact sheets, detection and benchmark figures
import numpy as np  # bridge buffers and tables
import pandas as pd  # pack tables
import psutil  # CPU, memory, disk and network samples
import yaml  # read registries and the measurement specification
from IPython.display import display  # show pack tables in the executed notebook
from tqdm.auto import tqdm  # report loop progress

import dtlib  # locate the installed personal package
from dtlib import fault_episodes as fe  # truth-table loading and channel sampling for the episode videos
from dtlib import fault_pack as fp  # labels, budget and private-path checks
from dtlib import (
    fault_registry,  # validate each registry
    publication,  # the custody scan for private paths
    telemetry,  # background compute sampler for the closing figure
)
from programs import fault_pack_media as fpm  # proof images and videos from the runs' own captures and tables
from programs.fault_inject import command as write_command  # the published temporal command writer

print(f"[G1-24 pack imports] numpy={np.__version__} pandas={pd.__version__} cupy={cp.__version__} jsonschema={jsonschema.__version__} python={sys.version.split()[0]}", flush=True)
print(f"[G1-24 pack imports] psutil={psutil.__version__} yaml={yaml.__version__} dtlib={Path(dtlib.__file__).parent}", flush=True)

# %% [markdown]
# ### 2.2 Parameters
# Every knob is read from the environment with its documented default.

# %%
# Resolve the run parameters and assert the scheduled GPU.
PACKAGE_ROOT = Path(dtlib.__file__).resolve().parents[2]
RUN_MODE = os.environ.get("DT_RUN_MODE", "full")
STUDY, EXPERIMENT = "semantics_zones_anomalies", "g1_24_fault_pack_v1"
SEED = int(os.environ.get("DT_SEED", "50"))
# the input runs are named per run, never defaulted, so a pack can only be built from runs someone chose
missing_knobs = [name for name in ("DT_FAULT_VARIANT_ATTEMPTS", "DT_FAULT_EPISODE_ATTEMPT") if not os.environ.get(name)]
if missing_knobs:
    raise RuntimeError(f"name the input runs with {missing_knobs}")
VARIANT_LIST, EPISODE_ATTEMPT = Path(os.environ["DT_FAULT_VARIANT_ATTEMPTS"]), Path(os.environ["DT_FAULT_EPISODE_ATTEMPT"])
RECORDS_ROOT = Path(os.environ.get("DT_RECORDS_ROOT", "/data/groups/digital_twin/records"))
TRUTH_SCHEMA = PACKAGE_ROOT / "config/common/anomaly_truth_v2.schema.json"
INSPECTOR_SPEC = PACKAGE_ROOT / os.environ.get("DT_INSPECTOR_SPEC", "interface/v2/inspector_spec_v1.yaml")
DELIVERABLE, VERSION = os.environ.get("DT_FAULT_PACK_DELIVERABLE", "fault_pack"), os.environ.get("DT_FAULT_PACK_VERSION", "v1")
RANGE_MIN_PIXELS = int(os.environ.get("G1_24_RANGE_MIN_PIXELS", "1"))
POLL_S = float(os.environ.get("DT_FAULT_POLL_S", "15"))
EXPECTED_GPUS = int(os.environ.get("G1_24_EXPECTED_GPUS", "1"))
PUBLISHED_ROOTS = tuple(os.environ.get("DT_PUBLISHED_INPUT_ROOTS", "/data/shared/assets:/data/shared/raw:/data/shared/datasets:/data/shared/checkpoints").split(":"))
BANDS = ("minor", "moderate", "severe")
PUBLICATION_TEXT_MAX_BYTES = int(os.environ.get("PUBLICATION_TEXT_MAX_BYTES", str(64 << 20)))

if RUN_MODE not in {"full", "test"}:
    raise ValueError(f"DT_RUN_MODE must be full or test, received {RUN_MODE!r}")
if not os.environ.get("SLURM_JOB_ID"):
    raise RuntimeError("buffer statistics run on the GPU and require the notebook kernel inside a Slurm GPU allocation")
if cp.cuda.runtime.getDeviceCount() != EXPECTED_GPUS:
    raise RuntimeError(f"detected {cp.cuda.runtime.getDeviceCount()} CUDA devices, expected G1_24_EXPECTED_GPUS={EXPECTED_GPUS}")
if not os.environ.get("DT_ATTEMPT_ROOT"):
    raise RuntimeError("allocate the attempt with tools/allocate_attempt.py and pass DT_ATTEMPT_ROOT")
ATTEMPT_ROOT = Path(os.environ["DT_ATTEMPT_ROOT"]).resolve()
OUTPUT_ROOT = ATTEMPT_ROOT / "outputs"
PACK = OUTPUT_ROOT / DELIVERABLE
FIGURE_ROOT = OUTPUT_ROOT / "figures"
MEDIA_ROOT = PACK / "media"
MEDIA_FPS = float(os.environ.get("G1_24_MEDIA_FPS", "12"))
EPISODE_FRAME_S = float(os.environ.get("G1_24_MEDIA_EPISODE_FRAME_S", "10"))
PACK.mkdir(parents=True, exist_ok=True)
FIGURE_ROOT.mkdir(parents=True, exist_ok=True)
MEDIA_ROOT.mkdir(parents=True, exist_ok=True)
device = cp.cuda.runtime.getDeviceProperties(0)
started = time.perf_counter()
print(f"[G1-24 pack GPU] job={os.environ['SLURM_JOB_ID']} device={device['name'].decode() if isinstance(device['name'], bytes) else device['name']} vram_gib={device['totalGlobalMem'] / 2**30:.1f} cuda_runtime={cp.cuda.runtime.runtimeGetVersion()}", flush=True)
print(f"[G1-24 pack start] mode={RUN_MODE} attempt={ATTEMPT_ROOT} pack={PACK} variants={VARIANT_LIST} episodes={EPISODE_ATTEMPT.name}", flush=True)

# %% [markdown]
# #### 2.2.1 Compute Sampling
# Sample CPU, memory, disk, network and the device for the compute figure.

# %%
# Start the compute sampler.
sampler = telemetry.Sampler(interval_s=POLL_S).start()
sampler.set_phase("inputs")
print(f"[G1-24 pack compute] sampling every {POLL_S} s with dtlib.telemetry.Sampler", flush=True)
print(f"[G1-24 pack compute] cpus={psutil.cpu_count()} ram_gib={psutil.virtual_memory().total / 2**30:.0f} phase={sampler.phase}", flush=True)

# %% [markdown]
# ### 2.3 Registries & Input Runs
# Validate both registries, then resolve every input run and require that it passed: each variant run's notebook executed and its acceptance holds, and the episode run's guard reproduced the retained encounter on both targets.

# %%
# Validate registries and resolve the input runs.
registries, registry_paths = {}, {}
for target in tqdm(("jwst", "roman"), desc="Registries"):
    registry_paths[target] = PACKAGE_ROOT / f"config/targets/{target}/fault_registry.yaml"
    registry = fault_registry.load(registry_paths[target])
    report = fault_registry.validate(registry, PACKAGE_ROOT)
    if report["problems"]:
        raise RuntimeError(f"{registry_paths[target]} has problems: {report['problems']}")
    registries[target] = registry
    print(f"[G1-24 pack registry] target={target} scene={registry['target_scene']['deliverable']}@{registry['target_scene']['version']} budget={registry['sample_budget']['status']} privilege_register={report['verdict']['privilege_register']['status']}", flush=True)
truth_schema = json.loads(TRUTH_SCHEMA.read_text(encoding="utf-8"))
spec = yaml.safe_load(INSPECTOR_SPEC.read_text(encoding="utf-8"))
variant_runs = []
for line in tqdm(VARIANT_LIST.read_text(encoding="utf-8").splitlines(), desc="Variant runs"):
    if not line.strip():
        continue
    target, severity, attempt = line.split()
    run = fp.resolve_run(Path(attempt), RECORDS_ROOT, STUDY)
    summary = json.loads(next((run["root"] / "outputs" / "runs").glob("*/reports/run_summary.json")).read_text(encoding="utf-8"))
    acceptance = json.loads((run["root"] / "outputs" / "visibility_acceptance.json").read_text(encoding="utf-8"))
    if not summary["execution_passed"] or not acceptance["all_closeups_resolvable"] or not acceptance["all_below_resolution_controls"]:
        raise RuntimeError(f"variant run {run['run_id']} did not pass: executed={summary['execution_passed']} closeups={acceptance['all_closeups_resolvable']} below_resolution={acceptance['all_below_resolution_controls']}")
    variant_runs.append({**run, "target": target, "severity": severity, "slurm_job_id": summary["slurm_job_id"]})
    print(f"[G1-24 pack input] variants target={target} severity={severity} run={run['run_id']} sealed={run['sealed']} job={summary['slurm_job_id']} visible_closeups={acceptance['visible_closeups']} occlusion={acceptance['occlusion_controls']}", flush=True)
episode_run = fp.resolve_run(EPISODE_ATTEMPT, RECORDS_ROOT, STUDY)
episode_outputs = episode_run["root"] / "outputs"
episode_summary = json.loads((episode_outputs / "run_summary.json").read_text(encoding="utf-8"))
if not all(episode_summary["guard"].values()):
    raise RuntimeError(f"episode run {episode_run['run_id']} guard failed: {episode_summary['guard']}")
print(f"[G1-24 pack input] episodes run={episode_run['run_id']} sealed={episode_run['sealed']} units={episode_summary['units']} guard={episode_summary['guard']}", flush=True)
cells = {(row["target"], row["severity"]) for row in variant_runs}
missing_cells = [(t, b) for t in registries for b in BANDS if (t, b) not in cells]
if missing_cells and RUN_MODE == "full":
    raise RuntimeError(f"variant runs are missing for {missing_cells}")

# %% [markdown]
# ## 3. Visual Evidence
# Validate every truth record, take each pair's label from its own measurement and measure every pair's damage mask, RGB change and range change on the GPU.

# %% [markdown]
# ### 3.1 Truth & Labels
# A pair's label is the status its capture measured. A pair whose projected footprint is under the resolvable size and is not labelled below resolution is refused, as is a visible pair without measured contrast pixels.

# %%
# Validate truth records and label every pair from its own capture.
sampler.set_phase("visual_labels")
visual_rows, truth_records = [], {}
for run in tqdm(variant_runs, desc="Variant runs"):
    outputs = run["root"] / "outputs"
    handoff = json.loads((outputs / "group2_handoff.json").read_text(encoding="utf-8"))
    if handoff["schema"] != "g1_12s_group2_handoff_v2" or handoff["downstream_task_card"] != "G1-24" or handoff["truth_is_supervision_only"] is not True:
        raise ValueError(f"{run['run_id']} handoff is not a G1-24 truth-only v2 handoff")
    if handoff["truth_field"] != registries[run["target"]]["truth_access"]["register_field"] or handoff["target"] != run["target"] or handoff["severity"] != run["severity"]:
        raise ValueError(f"{run['run_id']} handoff names {handoff['target']}/{handoff['severity']} with truth field {handoff['truth_field']}")
    for preset, report_path in handoff["capture_reports"].items():
        if json.loads((outputs / report_path).read_text(encoding="utf-8"))["status"] != "MEASURED":
            raise ValueError(f"{run['run_id']} capture {preset} is not measured")
    for pair_id, sample in handoff["samples"].items():
        record = truth_records.setdefault((run["target"], run["severity"], sample["family"]), json.loads((outputs / sample["truth_record"]).read_text(encoding="utf-8")))
        jsonschema.validate(record, truth_schema)
        if record["family_class"] != registries[run["target"]]["families"]["visual"][sample["family"]]["family_class"] or record["severity_achieved"] != run["severity"]:
            raise ValueError(f"{run['run_id']} {sample['family']} truth class or band disagrees with the registry and the run")
        label = fp.visual_label(sample)
        visual_rows.append({"target": run["target"], "severity": run["severity"], "family": sample["family"], "family_class": record["family_class"], "pair_id": pair_id,
                            "purpose": sample["purpose"], "lighting_preset": sample["lighting_preset"], "run_id": run["run_id"], "outputs": outputs, "sample": sample, **label})
visual = pd.DataFrame([{k: v for k, v in row.items() if k not in ("outputs", "sample")} for row in visual_rows])
print(f"[G1-24 pack visual] pairs={len(visual)} truth_records={len(truth_records)} not_as_declared={int((visual.as_declared == False).sum())}", flush=True)  # noqa: E712
display(visual.pivot_table(index=["target", "family", "severity"], columns="purpose", values="status", aggfunc="first"))

# %% [markdown]
# ### 3.2 Masks & Channel Changes
# Read each pair's damage mask and matched buffers on the GPU. The RGB channel is observable when the pair is visible; the range channel counts mask pixels whose range change exceeds the G1-23 range noise at that range.

# %%
# Measure mask geometry, RGB change and range change for every pair on the GPU.
sampler.set_phase("visual_masks")
range_model = spec["sensors"]["range"]["noise_model"]
sigma_floor, sigma_fraction = float(range_model["sigma_floor_m"]["value"]), float(range_model["sigma_fraction_of_range"]["value"])
measurements = []
for row in tqdm(visual_rows, desc="Pair masks"):
    root = row["outputs"] / row["sample"]["render_root"]
    sidecars = {state: json.loads((root / f"{row['sample'][state + '_view']}.sidecar.json").read_text(encoding="utf-8")) for state in ("healthy", "damaged")}
    units = sidecars["healthy"]["camera_params"]["metersPerSceneUnit"]
    buffers = {state: {name: cp.asarray(np.load(root / sidecars[state]["buffers"][name]["path"])) for name in ("rgb", "distance_to_camera")} for state in sidecars}
    mask = cp.asarray(np.load(root / row["sample"]["detectability"]["mask"])).astype(bool)
    count = int(cp.count_nonzero(mask))
    rgb_change = cp.abs(buffers["healthy"]["rgb"][..., :3].astype(cp.float32) - buffers["damaged"]["rgb"][..., :3].astype(cp.float32)).max(axis=2) / 255
    depth_h, depth_d = buffers["healthy"]["distance_to_camera"] * units, buffers["damaged"]["distance_to_camera"] * units
    finite = cp.isfinite(depth_h) & cp.isfinite(depth_d)
    sigma = cp.maximum(sigma_floor, sigma_fraction * cp.where(finite, depth_h, 0.0))
    range_pixels = int(cp.count_nonzero(mask & finite & (cp.abs(depth_d - depth_h) > sigma)))
    rows_, cols_ = cp.nonzero(mask)
    # a mask over open space has no finite range on both sides, so its range change is undefined rather than zero
    range_change = cp.abs(depth_d - depth_h)[mask & finite]
    measurements.append({"pair_id": row["pair_id"], "target": row["target"], "severity": row["severity"], "mask_pixels": count,
                         "mask_bbox_px": [int(cols_.min()), int(rows_.min()), int(cols_.max()), int(rows_.max())] if count else None,
                         "rgb_change_mean_in_mask": float(rgb_change[mask].mean()) if count else None, "range_change_pixels_above_sigma": range_pixels,
                         "range_finite_mask_pixels": int(range_change.size), "range_change_max_m": float(range_change.max()) if range_change.size else None})
    del buffers, mask, rgb_change, depth_h, depth_d
measured = pd.DataFrame(measurements)
visual = visual.merge(measured, on=["pair_id", "target", "severity"])
visual["range_observable"] = visual.status.isin(["visible", "unresolved"]) & (visual.range_change_pixels_above_sigma >= RANGE_MIN_PIXELS)
print(f"[G1-24 pack masks] pairs={len(visual)} with_mask_pixels={int((visual.mask_pixels > 0).sum())} range_observable={int(visual.range_observable.sum())} range_sigma_floor_m={sigma_floor} range_sigma_fraction={sigma_fraction}", flush=True)
display(visual[visual.purpose == "closeup"][["target", "family", "severity", "status", "mask_pixels", "rgb_change_mean_in_mask", "range_change_pixels_above_sigma"]])

# %% [markdown]
# ### 3.3 Close-Up Contact Sheet
# Show every close-up pair on both targets at every band with its damage mask outlined.

# %%
# Draw the close-up contact sheet with its sidecar.
closeups = [row for row in visual_rows if row["purpose"] == "closeup"]
figure, axes = plt.subplots(len(closeups), 2, figsize=(8, 2.4 * len(closeups)), squeeze=False)
for (healthy_axis, damaged_axis), row in zip(axes, closeups, strict=True):
    root = row["outputs"] / row["sample"]["render_root"]
    for axis, state in ((healthy_axis, "healthy"), (damaged_axis, "damaged")):
        sidecar = json.loads((root / f"{row['sample'][state + '_view']}.sidecar.json").read_text(encoding="utf-8"))
        axis.imshow(np.load(root / sidecar["buffers"]["rgb"]["path"])[..., :3])
        if state == "damaged":
            axis.contour(np.load(root / row["sample"]["detectability"]["mask"]), levels=[0.5], colors=["#76b900"], linewidths=0.6)
        axis.set_title(f"{row['target']} {row['family']} {row['severity']} {state} ({row['status']})", fontsize=7)
        axis.axis("off")
figure.tight_layout()
figure.savefig(MEDIA_ROOT / "closeup_contact_sheet.png", dpi=90)
print(f"[G1-24 pack figure start] closeups={len(closeups)} path={MEDIA_ROOT / 'closeup_contact_sheet.png'}", flush=True)
fp.write_json_atomic(MEDIA_ROOT / "closeup_contact_sheet.sidecar.json", visual[visual.purpose == "closeup"][["target", "family", "severity", "status", "mask_pixels", "rgb_change_mean_in_mask"]].to_dict(orient="records"))
plt.show()
print(f"[G1-24 pack figure] path={MEDIA_ROOT / 'closeup_contact_sheet.png'} sidecar={MEDIA_ROOT / 'closeup_contact_sheet.sidecar.json'}", flush=True)

# %% [markdown]
# ## 4. Temporal Evidence
# Read the episode run's index, commands and channel statistics, and require every frozen temporal cell to carry its episodes.

# %%
# Load the episode index, statistics and commands.
sampler.set_phase("temporal")
episodes = pd.read_parquet(episode_outputs / "episodes_index.parquet")
statistics = pd.read_parquet(episode_outputs / "channel_statistics.parquet")
detection = pd.read_csv(episode_outputs / "detection_summary.csv")
command_rows = []
for path in tqdm(sorted((episode_outputs / "commands").rglob("fault_command.json")), desc="Commands"):
    command = json.loads(path.read_text(encoding="utf-8"))
    target, episode = path.relative_to(episode_outputs / "commands").parts[0], int(path.parent.name[1:])
    command_rows.append({"target": target, "episode": episode, "family": command["family"], "severity": command["severity"], "command": str(path.relative_to(episode_outputs)), **command})
commands = pd.DataFrame(command_rows)
print(f"[G1-24 pack temporal] units={len(episodes)} statuses={episodes.status.value_counts().to_dict()} commands={len(commands)} statistic_rows={len(statistics)} detection_cells={len(detection)}", flush=True)
display(detection.pivot_table(index=["target", "family", "severity"], columns="channel", values="detected_fraction"))

# %% [markdown]
# ### 4.1 Reproduction Checks
# The same fault configuration must reproduce its truth. Regenerate every temporal command from its registry and seed and compare bytes, then replay one dynamic fault per target and family from the same plan entry and compare both truth tables by digest.

# %%
# Regenerate every command and replay one dynamic fault per target and family.
sampler.set_phase("reproduction")
check_root = OUTPUT_ROOT / "reproduction"
mismatched = []
with (OUTPUT_ROOT / "reproduction_commands.log").open("w", encoding="utf-8") as log, contextlib.redirect_stdout(log):
    for row in tqdm(list(commands.itertuples()), desc="Regenerate commands"):
        out = check_root / "commands" / row.command
        write_command(PACKAGE_ROOT / row.registry, row.family, row.severity, int(row.seed), float(row.horizon_s), out.parent)
        if (out.parent / "fault_command.json").read_bytes() != (episode_outputs / row.command).read_bytes():
            mismatched.append(row.command)
print(f"[G1-24 pack reproduction] commands={len(commands)} byte_identical={len(commands) - len(mismatched)} mismatched={mismatched[:5]}", flush=True)
if mismatched:
    raise RuntimeError(f"{len(mismatched)} regenerated commands differ from the episode run")
encounters = json.loads((episode_outputs / "inputs.json").read_text(encoding="utf-8"))["encounters"]
plan_rows = []
for target in registries:
    for family in ("thrust_underperformance", "power_deviation"):
        unit = episodes[(episodes.target == target) & (episodes.family == family) & (episodes.severity == "severe")].sort_values("episode").iloc[0]
        encounter = Path(encounters[target]) if Path(encounters[target]).is_absolute() else episode_run["root"] / encounters[target]
        plan_rows.append({"unit_id": unit.unit_id, "target": target, "kind": "faulted", "family": family, "severity": "severe", "episode": int(unit.episode), "start_index": int(unit.start_index),
                          "encounter_dir": str(encounter), "horizon_s": float(registries[target]["sample_budget"]["temporal"]["horizon_s"]["value"]), "command_path": str(episode_outputs / unit.command)})
check_plan = check_root / "units.jsonl"
check_plan.write_text("".join(json.dumps(row) + "\n" for row in plan_rows), encoding="utf-8")
replay_env = {**os.environ, "PYTHONPATH": str(PACKAGE_ROOT / "src"), "NUMBA_NUM_THREADS": "1", "OMP_NUM_THREADS": "1", "OBS_ENCOUNTER_KERNEL": "numba"}
spec_rates = (str(spec["sensors"]["inertial"]["sample_rate_hz"]["value"]), str(spec["sensors"]["attitude_estimate"]["sample_rate_hz"]["value"]))
workers = [subprocess.Popen([sys.executable, "-u", "-m", "programs.fault_episode", "run", "--plan", str(check_plan), "--worker", str(k), "--workers", str(len(plan_rows)), "--out-dir", str(check_root / "episodes"),
                             "--rate-hz", spec_rates[0], "--state-hz", spec_rates[1]], cwd=PACKAGE_ROOT, env=replay_env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True) for k in range(len(plan_rows))]
for worker in workers:
    output, _ = worker.communicate()
    print(output.strip().splitlines()[-1], flush=True)
    if worker.returncode:
        raise RuntimeError(f"reproduction replay failed: {output[-2000:]}")
replays = []
for row in plan_rows:
    stored = episodes[episodes.unit_id == row["unit_id"]].iloc[0]
    record = json.loads((check_root / "episodes" / row["target"] / "truth" / f"{row['unit_id']}.json").read_text(encoding="utf-8"))
    replays.append({"unit_id": row["unit_id"], "inertial_identical": record["inertial_parquet_sha256"] == stored.inertial_sha256, "state_identical": record["state_parquet_sha256"] == stored.state_sha256})
reproduction = {"commands_regenerated": len(commands), "commands_byte_identical": len(commands) - len(mismatched), "replays": replays}
fp.write_json_atomic(PACK / "reproduction.json", reproduction)
print(f"[G1-24 pack reproduction] replays={replays}", flush=True)
if not all(r["inertial_identical"] and r["state_identical"] for r in replays):
    raise RuntimeError(f"replayed faults did not reproduce their truth tables: {replays}")

# %% [markdown]
# ## 5. Pack Assembly
# Copy the run artifacts into one tree and write the pack tables beside them. Paths inside the pack are relative to its root.

# %% [markdown]
# ### 5.1 Artifact Tree
# Visual runs land under `visual/<target>/<band>/` with their USD, truth, renders and handoff; episode artifacts land under `temporal/`. Run logs that record where a run executed stay in the sealed records.

# %%
# Copy run artifacts into the pack tree.
sampler.set_phase("copy")
print(f"[G1-24 pack copy start] variant_runs={len(variant_runs)} episode_run={episode_run['run_id']} pack={PACK}", flush=True)
copied = []


def copy_into(source: Path, destination: Path, run_id: str, sealed_record: str, run_root: Path) -> None:
    """Copy one file into the pack and remember where its sealed copy lives."""
    destination.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(source, destination)
    copied.append({"pack_path": str(destination.relative_to(PACK)), "run_id": run_id, "sealed_path": str(Path(sealed_record) / "attempt" / source.relative_to(run_root)), "sealed": source.is_relative_to(RECORDS_ROOT)})


for run in tqdm(variant_runs, desc="Copy variant runs"):
    outputs, base = run["root"] / "outputs", PACK / "visual" / run["target"] / run["severity"]
    for path in sorted(outputs.rglob("*")):
        relative = path.relative_to(outputs)
        kept = relative.parts[0] in ("usd", "truth", "renders", "figures") and path.name != "capture.log"
        if path.is_file() and (kept or relative.as_posix() in ("group2_handoff.json", "visibility_acceptance.json", "geometry_validation.json")):
            copy_into(path, base / relative, run["run_id"], run["sealed_record"], run["root"])
for path in tqdm(sorted(episode_outputs.rglob("*")), desc="Copy episode run"):
    relative = path.relative_to(episode_outputs)
    kept = relative.parts[0] in ("commands", "guard", "starts", "figures") or (relative.parts[0] == "episodes" and len(relative.parts) > 2 and relative.parts[1] not in ("logs", "heartbeats"))
    if path.is_file() and (kept or relative.as_posix() in ("episodes_index.parquet", "channel_statistics.parquet", "detection_summary.csv", "inputs.json")):
        copy_into(path, PACK / "temporal" / relative, episode_run["run_id"], episode_run["sealed_record"], episode_run["root"])
(PACK / "registries").mkdir(parents=True, exist_ok=True)
for target, path in registry_paths.items():
    shutil.copy2(path, PACK / "registries" / f"{target}_fault_registry.yaml")
shutil.copy2(TRUTH_SCHEMA, PACK / "registries" / TRUTH_SCHEMA.name)
print(f"[G1-24 pack copy] files={len(copied)} bytes={sum((PACK / row['pack_path']).stat().st_size for row in copied)} pack={PACK}", flush=True)

# %% [markdown]
# ### 5.2 Event-Level Truth
# One row per fault event: every visual variant and every temporal command, with its causal parameter, timing, location or channel, and the truth record it comes from. Every row is supervision-only.

# %%
# Write the event-level truth table.
sampler.set_phase("tables")
print(f"[G1-24 pack events start] visual_records={len(truth_records)} commands={len(commands)}", flush=True)
truth_field = registries["jwst"]["truth_access"]["register_field"]
events = []
for (target, severity, family), record in tqdm(truth_records.items(), desc="Visual events"):
    family_spec = registries[target]["families"]["visual"][family]
    parameter = family_spec["parameter"]["name"]
    events.append({"event_id": f"{target}__{family}__{severity}__seed{record['seed']}", "target": target, "group": "visual", "family": family, "family_class": record["family_class"], "kind": record["kind"],
                   "severity": severity, "parameter": parameter, "value": float(record[parameter]) if parameter in record else float(record["characteristic_size_m"]), "onset_s": 0.0, "duration_s": None,
                   "onset_rule": family_spec["onset"], "location_prim": record["prim"], "anomaly_prim": record.get("anomaly_prim"), "semantic_class": record["semantic_class"],
                   "centroid_world_m": record["centroid_world_m"], "channel": None, "episode": None, "truth_record": f"visual/{target}/{severity}/{record['truth_path']}", "truth_access": truth_field})
for row in tqdm(commands.itertuples(), total=len(commands), desc="Temporal events"):
    family_spec = registries[row.target]["families"]["temporal"][row.family]
    events.append({"event_id": f"{row.target}__{row.family}__{row.severity}__e{row.episode:03d}", "target": row.target, "group": "temporal", "family": row.family, "family_class": family_spec["family_class"],
                   "kind": family_spec["kind"], "severity": row.severity, "parameter": family_spec["parameter"]["name"], "value": float(getattr(row, family_spec["parameter"]["name"])),
                   "onset_s": float(row.onset_s), "duration_s": float(row.duration_s), "onset_rule": None, "location_prim": None, "anomaly_prim": None, "semantic_class": None, "centroid_world_m": None,
                   "channel": family_spec["channel"], "episode": int(row.episode), "truth_record": f"temporal/{row.command}", "truth_access": truth_field})
event_truth = pd.DataFrame(events)
event_truth.to_parquet(PACK / "event_truth.parquet", index=False)
print(f"[G1-24 pack events] rows={len(event_truth)} out={PACK / 'event_truth.parquet'}", flush=True)
display(event_truth.groupby(["target", "group", "family", "severity"]).size().rename("events").unstack("severity"))

# %% [markdown]
# ### 5.3 Spatial Masks, Observability & Pairs
# The spatial-mask index names each pair's mask and buffers inside the pack. Channel observability holds a row per fault and channel: visual rows from each pair's capture, temporal rows from the paired-episode statistics against their null. Pairs list every matched healthy and anomalous example.

# %%
# Write the spatial-mask index, channel observability and matched pairs.
masks, pairs, observability = [], [], []
for row in tqdm(visual_rows, desc="Visual pairs"):
    base = f"visual/{row['target']}/{row['severity']}/{row['sample']['render_root']}"
    measured_row = visual[visual.pair_id.eq(row["pair_id"]) & visual.target.eq(row["target"]) & visual.severity.eq(row["severity"])].iloc[0]
    event_id = next(e["event_id"] for e in events if e["group"] == "visual" and e["target"] == row["target"] and e["severity"] == row["severity"] and e["family"] == row["family"])
    masks.append({"event_id": event_id, "pair_id": row["pair_id"], "target": row["target"], "severity": row["severity"], "family": row["family"], "purpose": row["purpose"], "status": row["status"],
                  "mask": f"{base}/{row['sample']['detectability']['mask']}", "mask_pixels": int(measured_row.mask_pixels), "mask_bbox_px": measured_row.mask_bbox_px,
                  "mask_method": row["sample"]["detectability"]["mask_method"], "group2_mask": row["sample"]["group2_mask"]})
    pairs.append({"pair_id": f"{row['target']}__{row['severity']}__{row['pair_id']}", "event_id": event_id, "group": "visual", "target": row["target"], "severity": row["severity"], "family": row["family"],
                  "purpose": row["purpose"], "healthy": f"{base}/{row['sample']['healthy_view']}.sidecar.json", "anomalous": f"{base}/{row['sample']['damaged_view']}.sidecar.json",
                  "label": row["label"], "observable_positive": row["observable_positive"], "lighting_preset": row["lighting_preset"]})
    observability += [{"event_id": event_id, "pair_id": pairs[-1]["pair_id"], "target": row["target"], "family": row["family"], "severity": row["severity"], "purpose": row["purpose"], "channel": "camera_rgb",
                       "observable": bool(row["observable_positive"]), "basis": f"pair status {row['status']} from its own capture", "on_allowlist": True},
                      {"event_id": event_id, "pair_id": pairs[-1]["pair_id"], "target": row["target"], "family": row["family"], "severity": row["severity"], "purpose": row["purpose"], "channel": "range",
                       "observable": bool(measured_row.range_observable), "basis": f"{int(measured_row.range_change_pixels_above_sigma)} mask pixels change range by more than the G1-23 range sigma", "on_allowlist": True}]
healthy_units = episodes[episodes.kind == "healthy"].set_index(["target", "episode"])
for row in tqdm(statistics.itertuples(), total=len(statistics), desc="Temporal observability"):
    event_id = f"{row.target}__{row.family}__{row.severity}__e{row.episode:03d}"
    observability.append({"event_id": event_id, "pair_id": event_id, "target": row.target, "family": row.family, "severity": row.severity, "purpose": "paired_episode", "channel": row.channel,
                          "observable": bool(row.detected), "basis": f"statistic {row.statistic} against null threshold {row.threshold} (quantile fitted on the other fold)", "on_allowlist": bool(row.channel_on_allowlist)})
for row in tqdm(commands.itertuples(), total=len(commands), desc="Temporal pairs"):
    control = healthy_units.loc[(row.target, row.episode)]
    unit = episodes[(episodes.target == row.target) & (episodes.episode == row.episode) & (episodes.family == row.family) & (episodes.severity == row.severity)]
    pairs.append({"pair_id": f"{row.target}__{row.family}__{row.severity}__e{row.episode:03d}", "event_id": f"{row.target}__{row.family}__{row.severity}__e{row.episode:03d}", "group": "temporal",
                  "target": row.target, "severity": row.severity, "family": row.family, "purpose": "paired_episode", "healthy": f"temporal/{control.state_parquet}",
                  "anomalous": f"temporal/{unit.iloc[0].state_parquet}" if len(unit) else f"temporal/{control.state_parquet}", "label": "fault_injected", "observable_positive": None,
                  "lighting_preset": None})
spatial_masks, observability_table, pairs_table = pd.DataFrame(masks), pd.DataFrame(observability), pd.DataFrame(pairs)
spatial_masks.to_parquet(PACK / "spatial_masks.parquet", index=False)
observability_table.to_parquet(PACK / "channel_observability.parquet", index=False)
pairs_table.to_parquet(PACK / "pairs.parquet", index=False)
print(f"[G1-24 pack tables] masks={len(spatial_masks)} observability={len(observability_table)} pairs={len(pairs_table)} out={PACK}", flush=True)
display(observability_table.groupby(["target", "family", "severity", "channel"]).observable.mean().unstack("channel"))

# %% [markdown]
# ### 5.4 Plausibility Report
# Per target and family: the causal parameter, bands, representable bands and their evidence, timing, the measurements the registry expects to change against the channels that measurably changed, and the limitations that still hold.

# %%
# Write the plausibility report for both targets.
duty = episodes[episodes.family == "thrust_underperformance"].groupby("target").faulted_nozzle_duty_in_window.median().to_dict()
plausibility = {"schema": "g1_24_plausibility_report_v2", "task_card": "G1-24", "truth_field": truth_field, "targets": {}}
print(f"[G1-24 pack plausibility start] targets={list(registries)} thrust_duty_median={duty}", flush=True)
for target, registry in tqdm(registries.items(), desc="Plausibility"):
    families = {}
    for group in ("visual", "temporal"):
        for family_id, family in registry["families"][group].items():
            seen = observability_table[(observability_table.target == target) & (observability_table.family == family_id)]
            measured_channels = sorted(seen[seen.observable].channel.unique())
            families[family_id] = {"group": group, "family_class": family["family_class"], "kind": family["kind"], "description": family["description"], "causal_parameter": family["parameter"],
                                   "bands": registry["severity_bands"] if group == "visual" else family["bands"], "representable_bands": family.get("representable_bands", list(family.get("bands", {}))),
                                   "representable_evidence": family.get("representable_evidence"), "onset": family["onset"], "duration": family.get("duration", "pre-existing for the whole episode"),
                                   "expected_measurements": family["affected_measurements"], "measured_channels": measured_channels, "source_status": family["source_status"],
                                   "outcomes": (visual[(visual.target == target) & (visual.family == family_id)].groupby(["severity", "purpose"]).status.first().unstack().to_dict(orient="index") if group == "visual"
                                                else detection[(detection.target == target) & (detection.family == family_id)].pivot(index="severity", columns="channel", values="detected_fraction").to_dict(orient="index"))}
    plausibility["targets"][target] = {"scene": registry["target_scene"], "confounders": registry["confounders"], "families": families}
plausibility["limitations"] = [
    "Severity bands, onsets, durations and representations are design assumptions where the registry says so; no flight report fixes a defect size.",
    "Temporal observability is counterfactual: a faulted stream is compared with its matched healthy control under independent noise draws, which shows a fault's signature exceeds sensor noise, not that a deployed detector without the control would find it.",
    f"Battery housekeeping is not on the G1-23 observable allowlist ({INSPECTOR_SPEC.relative_to(PACKAGE_ROOT)}); power faults are scored there as housekeeping truth only.",
    f"Thrust faults scale one nozzle whose median duty inside the window is {duty} per target (episode index), so their signature is bounded by how often the guidance fires that nozzle.",
    "The thermal coupling of power faults stays pilot-only until the G1-26 validation of 2026-10-16 (card G1-24).",
]
fp.write_json_atomic(PACK / "plausibility_report.json", plausibility)
print(f"[G1-24 pack plausibility] targets={list(plausibility['targets'])} out={PACK / 'plausibility_report.json'}", flush=True)
display(pd.DataFrame([{"target": t, "family": f, "class": v["family_class"], "expected": ",".join(v["expected_measurements"]), "measured": ",".join(v["measured_channels"])} for t, entry in plausibility["targets"].items() for f, v in entry["families"].items()]))

# %% [markdown]
# ## 6. Benchmark & Budget
# Compare JWST and Roman cell by cell under the same code path, and set the frozen budget against what the runs achieved.

# %% [markdown]
# ### 6.1 Sample Budget
# Count matched pairs per visual family and band and completed episodes per temporal family and band; any short cell is named.

# %%
# Report the frozen budget against the achieved counts per target.
budgets = {}
for target, registry in tqdm(registries.items(), desc="Budget"):
    achieved = {"visual": {}, "temporal": {}}
    for row in visual[visual.target == target].itertuples():
        achieved["visual"].setdefault(row.family, {}).setdefault(row.severity, 0)
        achieved["visual"][row.family][row.severity] += 1
    attitude = commands[(commands.target == target) & (commands.family == "attitude_estimate_bias")].groupby("severity").size().to_dict()
    # an episode that a fault drives out of the survey is still a completed episode with its truth
    for (family, severity), count in episodes[(episodes.target == target) & (episodes.kind == "faulted")].groupby(["family", "severity"]).size().items():
        achieved["temporal"].setdefault(family, {})[severity] = int(count)
    achieved["temporal"]["attitude_estimate_bias"] = {severity: int(count) for severity, count in attitude.items()}
    budgets[target] = fp.budget_report(registry, achieved)
    print(f"[G1-24 pack budget] target={target} all_met={budgets[target]['all_met']} short={[(c['family'], c['severity'], c['achieved'], c['frozen']) for c in budgets[target]['short_cells']]}", flush=True)
fp.write_json_atomic(PACK / "sample_budget.json", {"schema": "g1_24_sample_budget_v1", "task_card": "G1-24", "decision": "D-apmc5-133", "targets": budgets})
display(pd.DataFrame([{**cell, "target": target} for target, report in budgets.items() for cell in report["cells"]]).pivot_table(index=["group", "family", "severity"], columns="target", values="achieved"))

# %% [markdown]
# ### 6.2 JWST & Roman Benchmark
# Set each family class, band and outcome side by side on both targets: the visual label per pair purpose and the detected fraction per temporal channel.

# %%
# Build the cross-target benchmark table and figure.
# a test run may carry one target only; its missing column reads as no outcome rather than a comparison
visual_bench = visual.pivot_table(index=["family_class", "severity", "purpose"], columns="target", values="status", aggfunc="first").reindex(columns=list(registries)).reset_index()
visual_bench["same_outcome"] = visual_bench["jwst"] == visual_bench["roman"]
class_of = {fid: fam["family_class"] for reg in registries.values() for fid, fam in reg["families"]["temporal"].items()}
temporal_bench = detection.assign(family_class=detection.family.map(class_of)).pivot_table(index=["family_class", "severity", "channel"], columns="target", values="detected_fraction").reset_index()
temporal_bench["difference"] = temporal_bench["roman"] - temporal_bench["jwst"]
visual_bench.to_csv(PACK / "benchmark_visual.csv", index=False)
temporal_bench.to_csv(PACK / "benchmark_temporal.csv", index=False)
print(f"[G1-24 pack benchmark] visual_rows={len(visual_bench)} same_outcome={int(visual_bench.same_outcome.sum())}/{len(visual_bench)} temporal_rows={len(temporal_bench)} max_abs_difference={temporal_bench.difference.abs().max():.3f}", flush=True)
display(visual_bench)
allowed = temporal_bench[temporal_bench.channel != "battery_state"]
classes, channels = sorted(allowed.family_class.unique()), sorted(allowed.channel.unique())
severity_colour = {"minor": "#a9d46f", "moderate": "#76b900", "severe": "#3f6300"}
channel_marker = dict(zip(channels, ["o", "s", "^", "D", "v", "P"], strict=False))
figure, axes = plt.subplots(1, len(classes), figsize=(4.2 * len(classes), 4.4), squeeze=False)
for axis, family_class in zip(axes[0], classes, strict=True):
    for row in allowed[allowed.family_class == family_class].itertuples():
        axis.scatter(row.jwst, row.roman, color=severity_colour[row.severity], marker=channel_marker[row.channel], s=60, edgecolor="#121212", linewidth=0.5)
    axis.plot([0, 1], [0, 1], color="#3a3a3a", linestyle=":")
    axis.set_xlim(-0.03, 1.03)
    axis.set_ylim(-0.03, 1.03)
    axis.set_title(family_class.replace("_", " "), fontsize=10)
    axis.set_xlabel("JWST detected fraction")
axes[0][0].set_ylabel("Roman detected fraction")
handles = [plt.Line2D([], [], color=c, marker="o", linestyle="", label=s) for s, c in severity_colour.items()]
handles += [plt.Line2D([], [], color="#3a3a3a", marker=m, linestyle="", label=ch.replace("_", " ")) for ch, m in channel_marker.items()]
figure.legend(handles=handles, loc="lower center", ncol=len(handles), fontsize=8, frameon=False)
figure.suptitle("Temporal fault signatures on JWST and Roman: detected fraction per family class, severity and allowlisted channel", fontsize=11)
figure.tight_layout(rect=(0, 0.08, 1, 0.95))
figure.savefig(MEDIA_ROOT / "benchmark_temporal.png", dpi=110)
fp.write_json_atomic(MEDIA_ROOT / "benchmark_temporal.sidecar.json", allowed.to_dict(orient="records"))
plt.show()

# %% [markdown]
# ### 6.3 Proof Images & Videos
# Draw each target's close-up severity strip, encode a healthy/damaged flip video of every close-up and a paired-episode video of a severe thrust fault and a severe attitude-estimate bias, all from the runs' own captures and truth tables, on the job's GPU encoder. Every file carries a sidecar with the numbers it shows.

# %%
# Draw the severity strips and encode the flip and paired-episode videos.
sampler.set_phase("media")
print(f"[G1-24 pack media start] codec={os.environ.get('G1_24_MEDIA_CODEC', 'h264_nvenc')} fps={MEDIA_FPS} episode_frame_s={EPISODE_FRAME_S} out={MEDIA_ROOT}", flush=True)
media = []
for target in tqdm(list(registries), desc="Media targets"):
    closeup_rows = [{**row, "root": row["outputs"] / row["sample"]["render_root"]} for row in visual_rows if row["target"] == target and row["purpose"] == "closeup"]
    # a full run carries every target's variant runs (refused otherwise above); a test run may carry one
    if closeup_rows:
        media.append({"kind": "image", **fpm.severity_strip(target, closeup_rows, MEDIA_ROOT / f"severity_strip_{target}.png")})
        media.append({"kind": "video", **fpm.flip_video(target, closeup_rows, MEDIA_ROOT / f"closeup_flip_{target}.mp4", MEDIA_FPS)})
    # the clearest thrust example is the severe episode whose commanded nozzle fires most inside its window
    unit = episodes[(episodes.target == target) & (episodes.family == "thrust_underperformance") & (episodes.severity == "severe")].sort_values("faulted_nozzle_duty_in_window", ascending=False).iloc[0]
    control = healthy_units.loc[(target, unit.episode)]
    thrust = {"unit_id": unit.unit_id, "command_path": unit.command, "command": json.loads((episode_outputs / unit.command).read_text(encoding="utf-8")),
              "healthy_state": fe.load_tables(episode_outputs / control.inertial_parquet, episode_outputs / control.state_parquet)[1],
              "faulted_state": fe.load_tables(episode_outputs / unit.inertial_parquet, episode_outputs / unit.state_parquet)[1]}
    bias = commands[(commands.target == target) & (commands.family == "attitude_estimate_bias") & (commands.severity == "severe") & (commands["mode"] == "bias")].sort_values("episode").iloc[0]
    control = healthy_units.loc[(target, bias.episode)]
    inertial, state = fe.load_tables(episode_outputs / control.inertial_parquet, episode_outputs / control.state_parquet)
    axis_body = json.loads((episode_outputs / control.record).read_text(encoding="utf-8"))["camera_axis_body"]
    command = json.loads((episode_outputs / bias.command).read_text(encoding="utf-8"))
    faulted = fe.sample_channels(inertial, state, spec, fe.noise_seed(SEED, target, int(bias.episode), "A"), command, axis_body)["attitude_estimate"]
    healthy = fe.sample_channels(inertial, state, spec, fe.noise_seed(SEED, target, int(bias.episode), "B"), None, axis_body)["attitude_estimate"]
    attitude = {"unit_id": f"{target}__attitude_estimate_bias__severe__e{int(bias.episode):03d}", "command_path": bias.command, "command": command, "faulted_channel": faulted,
                "faulted_error": fpm.attitude_error_rad(state, faulted), "healthy_error": fpm.attitude_error_rad(state, healthy)}
    media.append({"kind": "video", **fpm.episode_video(target, thrust, attitude, MEDIA_ROOT / f"paired_episodes_{target}.mp4", MEDIA_FPS, EPISODE_FRAME_S)})
    print(f"[G1-24 pack media] target={target} files={[m.get('image', m.get('video')) for m in media if m['target'] == target]}", flush=True)
media_table = pd.DataFrame([{"target": m["target"], "kind": m["kind"], "file": m.get("image", m.get("video")), "frames": m.get("frames"), "codec": m.get("codec"), "bytes": m.get("bytes")} for m in media])
display(media_table)
print(f"[G1-24 pack media done] files={len(media)} videos={int((media_table.kind == 'video').sum())} out={MEDIA_ROOT}", flush=True)

# %% [markdown]
# ### 6.4 Sampling Example & Pack Card
# Write a runnable example that loads a visual pair with its mask and a temporal pair with its command from the pack alone, run it against the assembled pack, and write the pack card.

# %%
# Copy the sampling example and the pack card from the package, then run the example against the assembled pack.
example_source, card_source = PACKAGE_ROOT / "src/programs/fault_pack_sample.py", PACKAGE_ROOT / "config/common/fault_pack_card.md"
print(f"[G1-24 pack example start] example={example_source.relative_to(PACKAGE_ROOT)} card={card_source.relative_to(PACKAGE_ROOT)} pack={PACK}", flush=True)
shutil.copy2(example_source, PACK / "sampling_example.py")
shutil.copy2(card_source, PACK / "README.md")
result = subprocess.run([sys.executable, str(PACK / "sampling_example.py"), str(PACK)], capture_output=True, text=True)
print(result.stdout.strip(), flush=True)
if result.returncode != 0:
    raise RuntimeError(f"sampling example failed: {result.stderr[-2000:]}")
print(f"[G1-24 pack example done] returncode={result.returncode} readme={PACK / 'README.md'}", flush=True)

# %% [markdown]
# ## 7. Publication Staging & Compute
# Scan every text file for private paths, write the manifest and the reproduction record, then plot the compute the assembly used.

# %% [markdown]
# ### 7.1 Private Paths, Manifest & Reproduction Record
# A publication refuses a file that names a private scratch or home path, so the scan runs before the manifest is written.

# %%
# Scan for private paths, then write the pack manifest and REPRODUCE.json.
sampler.set_phase("staging")
offenders = publication.private_mentions(PACK, max_bytes=PUBLICATION_TEXT_MAX_BYTES)
offenders += [{"path": str(path.relative_to(PACK)), "mention": mention} for path in tqdm(sorted(PACK.rglob("*.py")), desc="Python files") for mention in fp.private_paths(path.read_text(encoding="utf-8"))]
print(f"[G1-24 pack private-path scan] text_ceiling_bytes={PUBLICATION_TEXT_MAX_BYTES} findings={len(offenders)}", flush=True)
if offenders:
    raise RuntimeError(f"{len(offenders)} private path mentions in the pack, first: {offenders[:5]}")
head = subprocess.run(["git", "-C", str(PACKAGE_ROOT), "rev-parse", "HEAD"], capture_output=True, text=True, check=True).stdout.strip()
published_inputs = {}
for registry in registries.values():
    stage = Path(registry["target_stage"])
    published_inputs[str(stage)] = fp.sha256_file(stage)
for record in truth_records.values():
    if record.get("damage_material"):
        published_inputs[record["damage_material"]["optical_constants"]] = record["damage_material"]["optical_constants_sha256"]
manifest = [{"path": str(path.relative_to(PACK)), "bytes": path.stat().st_size, "sha256": fp.sha256_file(path)} for path in tqdm(sorted(p for p in PACK.rglob("*") if p.is_file()), desc="Manifest")]
by_path = {row["path"]: row["sha256"] for row in manifest}
reproduce = dict(  # noqa: C408 - the clean-clone recipe travels as the entry_point keyword the shape gate recognises
    schema="jwst-asset-reproduce-v1", repository=os.environ.get("DT_CANONICAL_REPOSITORY", "jwst-inspect/jwst_inspect"), commit=head,
    entry_point=(f"git-temu clone && cd jwst_inspect/digital_twin && git checkout {head} && sbatch --array=0-5 sbatch/run_g1_12s_anomaly_variants_v2.sbatch && "
                 "sbatch sbatch/run_g1_24_fault_episodes_v1.sbatch && sbatch sbatch/run_g1_24_fault_pack_v1.sbatch, each with its measured GPU plan and allocated attempts as the sealed run records hold them"),
    environment="kernel jwst-dt from the shared Miniforge with the pins in environment/jwst-dt.requirements.lock at the commit; captures in /data/shared/containers/isaac-sim-6.1.0.sqsh",
    run_record=str(RECORDS_ROOT / "runs" / STUDY / ATTEMPT_ROOT.name),
    inputs=[{"path": path, "sha256": digest} for path, digest in sorted(published_inputs.items()) if path.startswith(PUBLISHED_ROOTS)],
    record_inputs=[{"path": row["sealed_path"], "sha256": by_path[row["pack_path"]]} for row in copied],
    runs=[{"run_id": run["run_id"], "sealed_record": run["sealed_record"], "sealed_when_packed": run["sealed"]} for run in (*variant_runs, episode_run)],
)
fp.write_json_atomic(PACK / "REPRODUCE.json", reproduce)
pd.DataFrame(manifest).to_csv(PACK / "PACK_MANIFEST.csv", index=False)
print(f"[G1-24 pack staging] files={len(manifest)} bytes={sum(r['bytes'] for r in manifest)} commit={head[:12]} inputs={len(reproduce['inputs'])} record_inputs={len(reproduce['record_inputs'])} unsealed_runs={sum(not r['sealed_when_packed'] for r in reproduce['runs'])}", flush=True)
print(f"[G1-24 pack request] jwst-asset-publish scan {PACK}; jwst-asset-publish request --group digital_twin --deliverable {DELIVERABLE} --version {VERSION} --source {PACK} --note '<what it is, cards G1-12S and G1-24>'", flush=True)

# %% [markdown]
# ### 7.2 Compute Usage
# Plot CPU, memory, device utilization, device memory, disk and network over the assembly, shaded by phase, and print the run summary.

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
print(f"[G1-24 pack compute] samples={len(compute)} phases={compute.phase.unique().tolist()} figure={FIGURE_ROOT / 'compute_usage.png'}", flush=True)
fp.write_json_atomic(FIGURE_ROOT / "compute_usage.sidecar.json", compute.groupby("phase", sort=False).agg(minutes=("minutes", lambda v: float(v.max() - v.min())), gpu_util_median=("gpu_util_pct", "median"), gpu_mem_mib_max=("gpu_mem_mib", "max")).reset_index().to_dict(orient="records"))
plt.show()
run_summary = {"pack": str(PACK), "files": len(manifest), "bytes": sum(r["bytes"] for r in manifest), "events": len(event_truth), "pairs": len(pairs_table), "budget_met": {t: b["all_met"] for t, b in budgets.items()},
               "visual_same_outcome": f"{int(visual_bench.same_outcome.sum())}/{len(visual_bench)}", "elapsed_s": round(time.perf_counter() - started, 1), "attempt": str(ATTEMPT_ROOT)}
fp.write_json_atomic(OUTPUT_ROOT / "run_summary.json", run_summary)
print(f"[g1_24_fault_pack_v1 done] {run_summary}", flush=True)
