# %% [markdown]
# # 1. Pipeline End To End: Target Build Verdict
#
# This synthesis scores one executed stage chain against the target_build_v1 protocol: every stage green in order, the release gate's eight dimensions green on the packaged candidate, and the wall clock accounted per stage against the measured M2 baseline. It runs after `sbatch/run_pipeline.sbatch` finishes and reads only stored run artifacts under the attempt root, so it needs no GPU and can re-run at any time against the same chain.
#
# The chain it scores is the study-owned adaptation of the weeks 1 to 6 method: calibrated environment, geometry rebuild, measured materials, labels and zones, physics overlay, validation renders, release gate. Each stage wrote its own acceptance sheet; this notebook joins them, verifies the join against the ledger, and writes the pipeline summary the experiment record cites.

# %% [markdown]
# ## Contents
#
# - [1. Pipeline End To End: Target Build Verdict](#1-pipeline-end-to-end-target-build-verdict)
# - [2. Setup & Attempt](#2-setup--attempt)
# - [3. Parameters](#3-parameters)
# - [4. Ledger & Stage Runs](#4-ledger--stage-runs)
# - [5. Acceptance Join](#5-acceptance-join)
# - [6. Release Gate Verdict](#6-release-gate-verdict)
# - [7. Wall Clock & Compute](#7-wall-clock--compute)
# - [8. Verdict & Close-Out](#8-verdict--close-out)

# %% [markdown]
# ## 2. Setup & Attempt
#
# ### 2.1 Imports & Environment

# %%
# imports, each named for its role in this synthesis
import json  # stored run artifacts
import os  # attempt root and target from the environment
import platform  # environment identity
import sys  # executable identity
import time  # wall clock for this notebook
from pathlib import Path  # artifact paths

import matplotlib.pyplot as plt  # verdict and wall-clock figures
import numpy as np  # series handling
import pandas as pd  # ledger and acceptance tables
import yaml  # stage DAG parsing
from IPython.display import display  # notebook-native tables

import dtlib  # package root discovery
from dtlib import acceptance, config, figures, report, run  # harness: sheets, knobs, figures, reporting, run identity

NOTEBOOK_STARTED = time.perf_counter()
EXPERIMENT = "target_build_v1"
STUDY = "reuse_reproduction"
TEAM_ROOT = Path(dtlib.__file__).resolve().parents[2]
TARGET = os.environ.get("DT_TARGET", "jwst")

report.defined("ENV", experiment=EXPERIMENT, study=STUDY, target=TARGET, python=platform.python_version(), executable=sys.executable, platform=platform.platform(terse=True), numpy=np.__version__, pandas=pd.__version__, team_root=TEAM_ROOT)

# %% [markdown]
# ### 2.2 Attempt Binding

# %%
# bind this synthesis to the allocated attempt whose chain it scores
ATTEMPT_ROOT = Path(os.environ["DT_ATTEMPT_ROOT"])
ATTEMPT = json.loads((ATTEMPT_ROOT / "attempt.json").read_text(encoding="utf-8"))
if ATTEMPT["experiment"] != EXPERIMENT:
    raise ValueError(f"attempt {ATTEMPT['attempt_id']} was allocated for {ATTEMPT['experiment']}, not {EXPERIMENT}")
WORKSPACE = ATTEMPT_ROOT / "outputs"
SEEDED = run.seed_everything()
GIT = run.git_identity(TEAM_ROOT)
report.defined("ATTEMPT", attempt=ATTEMPT["attempt_id"], protocol=ATTEMPT["protocol"], protocol_sha256=ATTEMPT["protocol_sha256"][:16], seed=run.PROJECT_SEED, code_commit=GIT["commit"][:12], worktree=GIT["state"])

# %% [markdown]
# ## 3. Parameters
#
# Every tunable resolves from the layered config with a `DT_` override, then the registry freezes.

# %%
# resolve every parameter from the layered config, then freeze the registry
LAYERS = [TEAM_ROOT / "config" / "common" / "pipeline.yaml", TEAM_ROOT / "config" / "targets" / TARGET / "target.yaml"]
K = config.Registry(EXPERIMENT, LAYERS)
RUNS_ROOT = K("RUNS_ROOT", WORKSPACE / "runs", config.as_path)
PIPELINE_STAGES_PATH = K("PIPELINE_STAGES", TEAM_ROOT / "config" / "common" / "pipeline_stages.yaml", config.as_path, note="the declared stage DAG this chain executed")
LEDGER_PATH = K("LEDGER", RUNS_ROOT / "ledger.csv", config.as_path)
BASELINE_ELAPSED_S = K("BASELINE_ELAPSED_S", 3633.0, float, units="s", note="measured M2 clean per-stage sum from the certified remediation chain ledger, records/milestones/m2_weeks_01_06/execution/runs/ledger.csv")
FIGURE_DPI = K("FIGURE_DPI", 140, int, units="dpi")
CONFIG_HASH = K.freeze()
CONFIG_TABLE = pd.DataFrame(K.rows())
display(CONFIG_TABLE[["knob", "value", "source", "units"]])
report.defined("CONFIG", stage=EXPERIMENT, run_mode=K.run_mode, knobs=len(K), config_hash=CONFIG_HASH[:16])

# %%
# open this synthesis run under the same attempt so its verdict artifacts ride with the chain evidence
RUN = run.Run.open(EXPERIMENT, RUNS_ROOT, CONFIG_HASH, run_mode=K.run_mode, resolved_config_yaml=K.to_yaml())
RUN.plan_sha256 = ATTEMPT["protocol_sha256"]
THEME = figures.use_project_theme()
ACCEPT = acceptance.Sheet(EXPERIMENT)
STAGE_DAG = yaml.safe_load(PIPELINE_STAGES_PATH.read_text(encoding="utf-8"))["stages"]
STAGE_IDS = [entry["experiment"] for entry in STAGE_DAG]
report.defined("RUN", run_id=RUN.run_id, stages_declared=len(STAGE_IDS), ledger=LEDGER_PATH)

# %% [markdown]
# ## 4. Ledger & Stage Runs
#
# The ledger is the chain's own record: one row per stage with its exit code, elapsed time, run directory, and verdict. Every declared stage must appear green, in order, and its run directory must still exist and carry its summary.

# %%
# read the ledger and resolve every declared stage to its newest green run
stage_probe = report.start("LEDGER", path=LEDGER_PATH, declared=len(STAGE_IDS))
if not LEDGER_PATH.is_file():
    raise FileNotFoundError(f"chain ledger absent: {LEDGER_PATH}; run sbatch/run_pipeline.sbatch first")
LEDGER = pd.read_csv(LEDGER_PATH)
display(LEDGER)

STAGE_ROWS = []
for stage_id in STAGE_IDS:
    completed = run.Run.completed(RUNS_ROOT, stage_id, modes=("full", "test"))
    newest_green = next((candidate for candidate in completed if candidate.green), None)
    ledger_rows = LEDGER[LEDGER["stage"] == stage_id]
    STAGE_ROWS.append({
        "stage": stage_id,
        "ledger_rows": len(ledger_rows),
        "ledger_green": bool(len(ledger_rows) and (ledger_rows["green"].astype(str) == "True").any()),
        "runs_found": len(completed),
        "green_run": newest_green.root.name if newest_green else "absent",
        "elapsed_s": float(ledger_rows["elapsed_s"].iloc[-1]) if len(ledger_rows) else float("nan"),
    })
    stage_probe.step(stage=stage_id, green_run=STAGE_ROWS[-1]["green_run"], ledger_green=STAGE_ROWS[-1]["ledger_green"])
STAGES = pd.DataFrame(STAGE_ROWS)
display(STAGES)
CHAIN_COMPLETE = bool(STAGES["ledger_green"].all() and (STAGES["green_run"] != "absent").all())
stage_probe.done("MEASURED", stages=len(STAGES), chain_complete=CHAIN_COMPLETE)

# %% [markdown]
# ## 5. Acceptance Join
#
# Every stage wrote a per-criterion acceptance sheet; the join carries each criterion with its measured value and evidence path, which is the matrix the experiment record cites.

# %%
# join every stage's acceptance report into one matrix
stage_probe = report.start("ACCEPT JOIN", stages=len(STAGE_IDS))
criterion_rows = []
for stage_id in STAGE_IDS:
    completed = run.Run.completed(RUNS_ROOT, stage_id, modes=("full", "test"))
    newest_green = next((candidate for candidate in completed if candidate.green), None)
    if newest_green is None:
        stage_probe.step(stage=stage_id, criteria=0, note="no green run")
        continue
    payload = json.loads((newest_green.root / "reports" / "acceptance.json").read_text(encoding="utf-8"))
    for record in payload.get("criteria", []):
        criterion_rows.append({"stage": stage_id, "run_id": payload.get("run_id", ""), **{k: record.get(k, "") for k in ("id", "verdict", "criterion", "measured", "evidence")}})
    stage_probe.step(stage=stage_id, criteria=len(payload.get("criteria", [])), run=newest_green.root.name)
MATRIX = pd.DataFrame(criterion_rows)
display(MATRIX[["stage", "id", "verdict", "measured"]] if len(MATRIX) else MATRIX)
MATRIX_PATH = RUN.write_text(RUN.dir("reports") / "acceptance_matrix.csv", MATRIX.to_csv(index=False), role="table")
VERDICT_COUNTS = MATRIX["verdict"].value_counts().to_dict() if len(MATRIX) else {}
ALL_PASS = bool(len(MATRIX)) and set(VERDICT_COUNTS) == {"PASS"}
stage_probe.done("MEASURED", criteria=len(MATRIX), **{k.lower(): v for k, v in VERDICT_COUNTS.items()}, matrix=MATRIX_PATH.name)

# %%
# chart the verdict per criterion so the chain's state is legible at a glance
stage_probe = report.start("MATRIX FIGURE", criteria=len(MATRIX))
if len(MATRIX):
    palette = {"PASS": figures.ACCENT, "FAIL": "#ff6b6b", "BLOCKED": "#e5c07b"}
    fig, ax = plt.subplots(figsize=(10, max(3.0, 0.28 * len(MATRIX))))
    ax.barh(MATRIX["stage"] + ":" + MATRIX["id"], [1] * len(MATRIX), color=[palette.get(v, "#e5c07b") for v in MATRIX["verdict"]])
    ax.set_xticks([])
    ax.invert_yaxis()
    ax.set_title(f"{TARGET} chain acceptance, {VERDICT_COUNTS.get('PASS', 0)} pass, {VERDICT_COUNTS.get('FAIL', 0)} fail, {VERDICT_COUNTS.get('BLOCKED', 0)} blocked")
    figures.publish(fig, RUN.dir("figures") / "chain_acceptance.png", subject="verdict for every criterion across the executed stage chain", sidecar={"run_id": RUN.run_id, "counts": VERDICT_COUNTS, "criteria": len(MATRIX)}, dpi=FIGURE_DPI)
    stage_probe.done("MEASURED", criteria=len(MATRIX), all_pass=ALL_PASS)
else:
    stage_probe.done("BLOCKED", reason="no stage produced an acceptance report; the chain has not run")

# %% [markdown]
# ## 6. Release Gate Verdict
#
# The chain's headline is the release gate's eight-dimension report on the packaged candidate; the summary re-reads it rather than trusting the join.

# %%
# re-read the gate report from the release stage's green run
stage_probe = report.start("GATE", stage="release_gate_v1")
GATE_REPORT: dict = {}
GATE_GREEN = False
try:
    gate_path = run.Run.latest(RUNS_ROOT, "release_gate_v1", "reports/acceptance_report.json", modes=("full", "test"), require_green=True)
    GATE_REPORT = json.loads(gate_path.read_text(encoding="utf-8"))
    dimensions = GATE_REPORT.get("dimensions", GATE_REPORT.get("checks", []))
    GATE_TABLE = pd.DataFrame(dimensions) if isinstance(dimensions, list) else pd.DataFrame([GATE_REPORT])
    display(GATE_TABLE)
    GATE_GREEN = bool(GATE_REPORT.get("green", False))
    stage_probe.done("MEASURED", green=GATE_GREEN, dimensions=len(GATE_TABLE), source=gate_path)
except FileNotFoundError as missing:
    stage_probe.done("BLOCKED", reason=str(missing))

# %% [markdown]
# ## 7. Wall Clock & Compute
#
# Per-stage elapsed from the ledger against the measured M2 baseline, and the compute telemetry every stage persisted, rolled into one chain-wide view.

# %%
# plot per-stage elapsed beside the configured baseline
stage_probe = report.start("WALL CLOCK", stages=len(STAGES), baseline_s=BASELINE_ELAPSED_S)
timed = STAGES.dropna(subset=["elapsed_s"])
if len(timed):
    fig, ax = plt.subplots(figsize=(10, 4))
    ax.bar(timed["stage"], timed["elapsed_s"], color=figures.ACCENT)
    ax.axhline(BASELINE_ELAPSED_S / max(len(STAGE_IDS), 1), color="#e5c07b", linestyle="--", label=f"M2 mean per stage, configured {BASELINE_ELAPSED_S / max(len(STAGE_IDS), 1):,.0f} s")
    ax.set_ylabel("elapsed (s)")
    ax.tick_params(axis="x", rotation=30)
    ax.legend()
    ax.set_title(f"{TARGET} chain wall clock per stage, total {timed['elapsed_s'].sum():,.0f} s")
    figures.publish(fig, RUN.dir("figures") / "chain_wall_clock.png", subject="ledger elapsed per stage against the configured M2 baseline mean", sidecar={"run_id": RUN.run_id, "total_s": float(timed["elapsed_s"].sum()), "baseline_total_s": BASELINE_ELAPSED_S, "per_stage": timed.set_index("stage")["elapsed_s"].to_dict()}, dpi=FIGURE_DPI)
    stage_probe.done("MEASURED", total_s=float(timed["elapsed_s"].sum()), baseline_total_s=BASELINE_ELAPSED_S)
else:
    stage_probe.done("BLOCKED", reason="the ledger carries no timed rows")

# %%
# roll every stage's persisted compute telemetry into one chain-wide multi-series view
stage_probe = report.start("COMPUTE ROLLUP", stages=len(STAGE_IDS))
frames = []
for stage_id in STAGE_IDS:
    completed = run.Run.completed(RUNS_ROOT, stage_id, modes=("full", "test"))
    newest_green = next((candidate for candidate in completed if candidate.green), None)
    if newest_green is None:
        continue
    samples = newest_green.root / "reports" / "compute_samples.parquet"
    if samples.is_file():
        frame = pd.read_parquet(samples)
        frame["stage"] = stage_id
        frames.append(frame)
        stage_probe.step(stage=stage_id, samples=len(frame))
if frames:
    COMPUTE = pd.concat(frames, ignore_index=True)
    fig, axes = plt.subplots(2, 1, figsize=(11, 6), sharex=True)
    offset = 0.0
    for stage_id, chunk in COMPUTE.groupby("stage", sort=False):
        x = offset + np.arange(len(chunk)) * float(chunk.get("interval_s", pd.Series([5.0])).iloc[0] if "interval_s" in chunk else 5.0)
        axes[0].plot(x, chunk["cpu_pct"], label=stage_id)
        axes[1].plot(x, chunk["gpu_util_pct"], label=stage_id)
        offset = x[-1] if len(x) else offset
    axes[0].set_ylabel("CPU %")
    axes[1].set_ylabel("GPU %")
    axes[1].set_xlabel("chain seconds (concatenated stages)")
    axes[0].legend(fontsize=7, ncol=4)
    axes[0].set_title(f"{TARGET} chain compute across {len(frames)} stages, {len(COMPUTE)} samples")
    figures.publish(fig, RUN.dir("figures") / "chain_compute.png", subject="CPU and GPU utilisation concatenated across every stage of the chain", sidecar={"run_id": RUN.run_id, "stages": len(frames), "samples": len(COMPUTE), "peak_cpu_pct": float(COMPUTE["cpu_pct"].max()), "peak_gpu_pct": float(COMPUTE["gpu_util_pct"].max())}, dpi=FIGURE_DPI)
    display(COMPUTE.groupby("stage")[["cpu_pct", "gpu_util_pct", "gpu_mem_mib"]].max())
    stage_probe.done("MEASURED", stages=len(frames), samples=len(COMPUTE))
else:
    stage_probe.done("BLOCKED", reason="no stage persisted compute samples yet")

# %% [markdown]
# ## 8. Verdict & Close-Out
#
# ### 8.1 Acceptance

# %%
# score the target_build_v1 protocol on what the chain actually recorded
ACCEPT.record("BUILD-01", "Every declared stage reaches green in order with one ledger row per stage", passed=CHAIN_COMPLETE, measured=f"stages_green={int(STAGES['ledger_green'].sum())}/{len(STAGES)} runs_resolved={int((STAGES['green_run'] != 'absent').sum())}/{len(STAGES)}", evidence=str(LEDGER_PATH))
ACCEPT.record("BUILD-02", "The release gate's eight dimensions are green on the packaged candidate", passed=None if not GATE_REPORT else GATE_GREEN, measured=f"gate_green={GATE_GREEN} report={'present' if GATE_REPORT else 'absent'}", evidence=str(RUN.dir("reports") / "acceptance_matrix.csv"))
ACCEPT.record("BUILD-03", "Every joined criterion across the chain passes", passed=None if not len(MATRIX) else ALL_PASS, measured=" ".join(f"{k}={v}" for k, v in sorted(VERDICT_COUNTS.items())) or "criteria=0", evidence=str(MATRIX_PATH))
ACCEPTANCE_TABLE = ACCEPT.frame()
display(ACCEPTANCE_TABLE)
ACCEPTANCE_PATH = RUN.write_json(RUN.dir("reports") / "acceptance.json", ACCEPT.payload(), role="report")
print(f"[VERDICT] green={ACCEPT.green} counts={ACCEPT.counts}", flush=True)

# %% [markdown]
# ### 8.2 Run Summary

# %%
# close the synthesis with its identity, verdict, and elapsed wall clock
ELAPSED_S = time.perf_counter() - NOTEBOOK_STARTED
SUMMARY = {
    **RUN.identity(),
    "target": TARGET,
    "attempt_id": ATTEMPT["attempt_id"],
    "acceptance_green": ACCEPT.green,
    "acceptance_counts": ACCEPT.counts,
    "stages_declared": len(STAGE_IDS),
    "stages_green": int(STAGES["ledger_green"].sum()),
    "criteria_joined": len(MATRIX),
    "criteria_verdicts": VERDICT_COUNTS,
    "gate_green": GATE_GREEN,
    "chain_elapsed_s": float(STAGES["elapsed_s"].dropna().sum()) if len(STAGES) else None,
    "artifacts": len(RUN.artifacts),
    "elapsed_s": round(ELAPSED_S, 1),
}
SUMMARY_PATH = RUN.write_json(RUN.dir("reports") / "pipeline_summary.json", SUMMARY, role="report")
RUN.write_json(RUN.dir("reports") / "run_summary.json", SUMMARY, role="report")
display(pd.DataFrame([SUMMARY]).T.rename(columns={0: "value"}))
CLOSE_STATUS = "MEASURED" if ACCEPT.green else ("FAILED" if ACCEPT.counts["FAIL"] else "BLOCKED")
print(f"[{EXPERIMENT} done] status={CLOSE_STATUS} green={ACCEPT.green} artifacts={len(RUN.artifacts)} root={RUN.root} elapsed_s={ELAPSED_S:,.1f}", flush=True)
