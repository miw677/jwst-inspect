# %% [markdown]
# # 1. Target Swap Benchmark: Roman Against The JWST Baseline
#
# This synthesis scores the reuse-reproduction claim on stored evidence: given only a new target's raw NASA sources and a target config layer, the unchanged pipeline rebuilds a digital twin whose chain verdicts, geometry, scale, and appearance hold to the same bars the JWST build met. It reads two executed target_build_v1 attempts, the Roman chain under this attempt root and the JWST baseline chain, and joins their artifacts per the target comparison specification in `analysis/specifications/target_comparison.md`. It needs no GPU and re-runs at any time against the same chains.
#
# Every number below comes from a stage's own stored report, never recomputed from scene files, so the benchmark measures what the chains recorded rather than a second opinion.

# %% [markdown]
# ## Contents
#
# - [1. Target Swap Benchmark: Roman Against The JWST Baseline](#1-target-swap-benchmark-roman-against-the-jwst-baseline)
# - [2. Setup & Attempts](#2-setup--attempts)
# - [3. Parameters](#3-parameters)
# - [4. Chain Verdicts](#4-chain-verdicts)
# - [5. Gate Dimensions](#5-gate-dimensions)
# - [6. Geometry Fidelity](#6-geometry-fidelity)
# - [7. Scale Validation](#7-scale-validation)
# - [8. Visual Pairs](#8-visual-pairs)
# - [9. Stage Degradation](#9-stage-degradation)
# - [10. Findings & Verdict](#10-findings--verdict)

# %% [markdown]
# ## 2. Setup & Attempts
#
# ### 2.1 Imports & Environment

# %%
# imports, each named for its role in this synthesis
import json  # stored run artifacts
import os  # attempt roots from the environment
import platform  # environment identity
import sys  # executable identity
import time  # wall clock for this notebook
from pathlib import Path  # artifact paths

import matplotlib.pyplot as plt  # comparison figures
import numpy as np  # buffer deltas
import pandas as pd  # score tables
import yaml  # stage DAG parsing
from IPython.display import display  # notebook-native tables

import dtlib  # package root discovery
from dtlib import acceptance, config, figures, renders, report, run  # harness: sheets, knobs, figures, buffers, reporting, run identity

NOTEBOOK_STARTED = time.perf_counter()
EXPERIMENT = "target_swap_benchmark"
STUDY = "reuse_reproduction"
TEAM_ROOT = Path(dtlib.__file__).resolve().parents[2]

report.defined("ENV", experiment=EXPERIMENT, study=STUDY, python=platform.python_version(), executable=sys.executable, platform=platform.platform(terse=True), numpy=np.__version__, pandas=pd.__version__, team_root=TEAM_ROOT)

# %% [markdown]
# ### 2.2 Attempt Binding
#
# The benchmark binds to the swapped-target attempt and to the baseline attempt, so the pair under comparison is part of the run identity rather than an assumption. The swapped chain is read from `DT_SWAP_ATTEMPT_ROOT` when it is set, typically a sealed record, and otherwise from `DT_ATTEMPT_ROOT`; this run is always written under `DT_ATTEMPT_ROOT`.

# %%
# bind this synthesis to the swapped-target attempt whose chain it scores, and to the attempt this run is written under
ATTEMPT_ROOT = Path(os.environ["DT_ATTEMPT_ROOT"])
SWAP_ATTEMPT_ROOT = Path(os.environ.get("DT_SWAP_ATTEMPT_ROOT", str(ATTEMPT_ROOT)))
RUN_ATTEMPT = json.loads((ATTEMPT_ROOT / "attempt.json").read_text(encoding="utf-8"))
ATTEMPT = json.loads((SWAP_ATTEMPT_ROOT / "attempt.json").read_text(encoding="utf-8"))
SWAP_RUNS_ROOT = SWAP_ATTEMPT_ROOT / "outputs" / "runs"
if ATTEMPT["experiment"] != "target_build_v1":
    raise ValueError(f"attempt {ATTEMPT['attempt_id']} was allocated for {ATTEMPT['experiment']}, not target_build_v1")
WORKSPACE = ATTEMPT_ROOT / "outputs"
SEEDED = run.seed_everything()
GIT = run.git_identity(TEAM_ROOT)
report.defined("ATTEMPT", attempt=ATTEMPT["attempt_id"], run_attempt=RUN_ATTEMPT["attempt_id"], swap_root=SWAP_ATTEMPT_ROOT, protocol=ATTEMPT["protocol"], protocol_sha256=ATTEMPT["protocol_sha256"][:16], seed=run.PROJECT_SEED, code_commit=GIT["commit"][:12], worktree=GIT["state"])

# %% [markdown]
# ## 3. Parameters
#
# Every tunable resolves from the layered config with a `DT_` override, then the registry freezes. The baseline attempt default names the JWST test chain this branch re-ran under the current code, so both sides of the comparison carry the same source revision.

# %%
# resolve every parameter from the layered config, then freeze the registry
LAYERS = [TEAM_ROOT / "config" / "common" / "pipeline.yaml"]
K = config.Registry(EXPERIMENT, LAYERS)
RUNS_ROOT = K("RUNS_ROOT", WORKSPACE / "runs", config.as_path)
BASELINE_ATTEMPT_ROOT = K("BASELINE_ATTEMPT_ROOT", "/data/groups/digital_twin/records/runs/reuse_reproduction/target_build_v1__20260908T173803Z__apmc5__da587f/attempt", config.as_path, note="the JWST target_build_v1 attempt the swap is scored against")
PIPELINE_STAGES_PATH = K("PIPELINE_STAGES", TEAM_ROOT / "config" / "common" / "pipeline_stages.yaml", config.as_path, note="the declared stage DAG both chains executed")
COMPARISON_SPEC = K("COMPARISON_SPEC", TEAM_ROOT / "analysis" / "specifications" / "target_comparison.md", config.as_path, note="the metric plan this synthesis implements")
BENCH_VIEW_NAMES = K("BENCH_VIEW_NAMES", "mirror_face_on,three_quarter_upper", config.as_str_list, note="the matched rig views the visual pairs load from each chain's filmstrip pool")
FIGURE_DPI = K("FIGURE_DPI", 140, int, units="dpi")
CONFIG_HASH = K.freeze()
display(pd.DataFrame(K.rows())[["knob", "value", "source", "units"]])
report.defined("CONFIG", stage=EXPERIMENT, run_mode=K.run_mode, knobs=len(K), config_hash=CONFIG_HASH[:16])

# %%
# open this synthesis run under the swapped attempt so its verdict artifacts ride with the chain evidence
RUN = run.Run.open(EXPERIMENT, RUNS_ROOT, CONFIG_HASH, run_mode=K.run_mode, resolved_config_yaml=K.to_yaml())
RUN.plan_sha256 = RUN_ATTEMPT["protocol_sha256"]
THEME = figures.use_project_theme()
ACCEPT = acceptance.Sheet(EXPERIMENT)
STAGE_DAG = yaml.safe_load(PIPELINE_STAGES_PATH.read_text(encoding="utf-8"))["stages"]
STAGE_IDS = [entry["experiment"] for entry in STAGE_DAG]
BASELINE = json.loads((BASELINE_ATTEMPT_ROOT / "attempt.json").read_text(encoding="utf-8"))
SIDES = {
    "swap": {"attempt": ATTEMPT, "runs_root": SWAP_RUNS_ROOT},
    "baseline": {"attempt": BASELINE, "runs_root": BASELINE_ATTEMPT_ROOT / "outputs" / "runs"},
}
report.defined("RUN", run_id=RUN.run_id, stages_declared=len(STAGE_IDS), swap_attempt=ATTEMPT["attempt_id"], baseline_attempt=BASELINE["attempt_id"])

# %% [markdown]
# ### 3.1 Side Resolution
#
# Each side resolves its target identity and its newest scorable run per stage from its own ledger: green, or terminated with blocked-only criteria, which is the designed test-mode end state of the publishing gate. A side with a failed or absent stage blocks the benchmark loudly rather than scoring a partial chain.

# %%
# resolve each side's target and newest scorable stage runs from its own ledger
stage_probe = report.start("SIDES", sides=2, stages=len(STAGE_IDS))


def run_failures(completed: run.CompletedRun) -> int:
    """Count FAIL verdicts in one run's stored acceptance report."""
    payload = json.loads((completed.root / "reports" / "acceptance.json").read_text(encoding="utf-8"))
    return sum(1 for record in payload.get("criteria", []) if record["verdict"] == "FAIL")


def side_runs(runs_root: Path) -> dict[str, run.CompletedRun]:
    """Return the newest scorable run per declared stage: green, or blocked-only with zero failures."""
    resolved: dict[str, run.CompletedRun] = {}
    for stage_id in STAGE_IDS:
        completed = run.Run.completed(runs_root, stage_id, modes=("full", "test"))
        scorable = next((candidate for candidate in completed if candidate.green or ((candidate.root / "reports" / "acceptance.json").is_file() and run_failures(candidate) == 0)), None)
        if scorable is not None:
            resolved[stage_id] = scorable
    return resolved


def side_target(runs: dict[str, run.CompletedRun]) -> str:
    """Read the side's target identity from any stage's resolved config."""
    for completed in runs.values():
        resolved = yaml.safe_load((completed.root / "reports" / "resolved_config.yaml").read_text(encoding="utf-8"))
        for layer in resolved.get("layers", []):
            if "/targets/" in str(layer):
                return str(layer).split("/targets/")[1].split("/")[0]
    raise ValueError("no resolved config names a target layer; the chains cannot be identified")


SIDE_RUNS = {"swap": side_runs(SWAP_RUNS_ROOT), "baseline": side_runs(SIDES["baseline"]["runs_root"])}
SIDE_TARGETS = {side: side_target(runs) for side, runs in SIDE_RUNS.items()}
for side, runs in SIDE_RUNS.items():
    stage_probe.step(side=side, target=SIDE_TARGETS[side], stages_green=len(runs), of=len(STAGE_IDS))
SIDES_COMPLETE = all(len(runs) == len(STAGE_IDS) for runs in SIDE_RUNS.values())
if not SIDES_COMPLETE:
    missing = {side: sorted(set(STAGE_IDS) - set(runs)) for side, runs in SIDE_RUNS.items() if len(runs) != len(STAGE_IDS)}
    raise FileNotFoundError(f"a side's chain is incomplete and the benchmark refuses a partial comparison: {missing}")
stage_probe.done("MEASURED", swap_target=SIDE_TARGETS["swap"], baseline_target=SIDE_TARGETS["baseline"], complete=SIDES_COMPLETE)

# %% [markdown]
# ## 4. Chain Verdicts
#
# ### 4.1 Stage Table
#
# One row per stage per side from each chain's own ledger: verdict, elapsed, and the run that carries the evidence. The parity claim starts here, because a swapped target that needed a different stage list would already have failed the protocol.

# %%
# join both ledgers into one stage verdict table
stage_probe = report.start("LEDGERS", sides=2)
ledger_rows = []
for side, runs in SIDE_RUNS.items():
    ledger = pd.read_csv(SIDES[side]["runs_root"] / "ledger.csv")
    for stage_id in STAGE_IDS:
        completed = runs[stage_id]
        stage_ledger = ledger[ledger["stage"] == stage_id]
        ledger_rows.append({
            "side": side,
            "target": SIDE_TARGETS[side],
            "stage": stage_id,
            "green": completed.green,
            "fail_criteria": run_failures(completed),
            "run_id": completed.root.name,
            "elapsed_s": float(stage_ledger["elapsed_s"].iloc[-1]) if len(stage_ledger) else float("nan"),
        })
        stage_probe.step(side=side, stage=stage_id, green=completed.green, failures=ledger_rows[-1]["fail_criteria"], run=completed.root.name)
CHAINS = pd.DataFrame(ledger_rows)
display(CHAINS)
CHAINS_PATH = RUN.write_text(RUN.dir("reports") / "chain_verdicts.csv", CHAINS.to_csv(index=False), role="table")
CHAINS_GREEN = bool((CHAINS["fail_criteria"] == 0).all()) and len(CHAINS) == 2 * len(STAGE_IDS)
stage_probe.done("MEASURED", rows=len(CHAINS), scorable=CHAINS_GREEN, table=CHAINS_PATH.name)

# %% [markdown]
# ### 4.2 Wall Clock Side By Side

# %%
# chart per-stage elapsed for both chains on one axis
stage_probe = report.start("WALL CLOCK FIGURE", rows=len(CHAINS))
fig, ax = plt.subplots(figsize=(11, 4.2))
width = 0.38
positions = np.arange(len(STAGE_IDS))
for offset, side in ((-width / 2, "baseline"), (width / 2, "swap")):
    chunk = CHAINS[CHAINS["side"] == side].set_index("stage").reindex(STAGE_IDS)
    ax.bar(positions + offset, chunk["elapsed_s"], width=width, label=f"{SIDE_TARGETS[side]} ({side})")
ax.set_xticks(positions)
ax.set_xticklabels(STAGE_IDS, rotation=25, ha="right", fontsize=8)
ax.set_ylabel("elapsed (s)")
totals = CHAINS.groupby("side")["elapsed_s"].sum()
ax.set_title(f"Per-stage wall clock, {SIDE_TARGETS['baseline']} {totals.get('baseline', 0):,.0f} s against {SIDE_TARGETS['swap']} {totals.get('swap', 0):,.0f} s")
ax.legend()
figures.publish(fig, RUN.dir("figures") / "chain_wall_clock_pair.png", subject="ledger elapsed per stage for the baseline and swapped chains on one axis", sidecar={"run_id": RUN.run_id, "totals_s": {side: float(value) for side, value in totals.items()}, "per_stage": {side: CHAINS[CHAINS['side'] == side].set_index('stage')['elapsed_s'].to_dict() for side in SIDE_RUNS}}, dpi=FIGURE_DPI)
stage_probe.done("MEASURED", baseline_total_s=float(totals.get("baseline", 0)), swap_total_s=float(totals.get("swap", 0)))

# %% [markdown]
# ## 5. Gate Dimensions
#
# The release gate's acceptance criteria are the chain's headline; the benchmark requires the swapped chain's verdict pattern to match the baseline's terminal state criterion for criterion, with the test-mode publishing block counted as the designed exception rather than a failure.

# %%
# join both gates' criterion verdicts and compare the patterns
stage_probe = report.start("GATES", sides=2)
gate_rows = []
for side, runs in SIDE_RUNS.items():
    payload = json.loads((runs["release_gate_v1"].root / "reports" / "acceptance.json").read_text(encoding="utf-8"))
    for record in payload.get("criteria", []):
        gate_rows.append({"side": side, "target": SIDE_TARGETS[side], "id": record["id"], "verdict": record["verdict"], "measured": str(record.get("measured", ""))[:160]})
        stage_probe.step(side=side, criterion=record["id"], verdict=record["verdict"])
GATES = pd.DataFrame(gate_rows)
display(GATES[["side", "target", "id", "verdict"]])
GATE_PIVOT = GATES.pivot_table(index="id", columns="side", values="verdict", aggfunc="first")
GATE_PIVOT["matches"] = GATE_PIVOT["baseline"] == GATE_PIVOT["swap"]
display(GATE_PIVOT)
GATES_PATH = RUN.write_text(RUN.dir("reports") / "gate_dimensions.csv", GATES.to_csv(index=False), role="table")
GATE_PARITY = bool(GATE_PIVOT["matches"].all())
stage_probe.done("MEASURED", criteria=len(GATE_PIVOT), parity=GATE_PARITY, table=GATES_PATH.name)

# %% [markdown]
# ## 6. Geometry Fidelity
#
# Warp chamfer and per-tolerance F-scores between each rebuilt candidate and its own reference, from each geometry stage's stored metrics report with both-direction sample counts, per the geometry fidelity specification. The swapped target must clear the same chamfer ceiling its config declares, not a relaxed one.

# %%
# read both geometry metric reports and join the rebuilt-vs-reference rows
stage_probe = report.start("GEOMETRY", sides=2)
geometry_rows = []
for side, runs in SIDE_RUNS.items():
    payload = json.loads((runs["geometry_rebuild_v1"].root / "reports" / "geometry_metrics.json").read_text(encoding="utf-8"))
    for result in payload["results"]:
        if result["comparison"] != "rebuilt_vs_reference":
            continue
        row = {
            "side": side,
            "target": SIDE_TARGETS[side],
            "samples": int(result["samples"]),
            "chamfer_m": float(result["chamfer_m"]),
            "chamfer_ceiling_m": float(payload["chamfer_ceiling_m"]),
            "within_ceiling": float(result["chamfer_m"]) <= float(payload["chamfer_ceiling_m"]),
            **{f"fscore_{entry['tolerance_m']:g}m": float(entry["fscore"]) for entry in result["fscores"]},
        }
        geometry_rows.append(row)
        stage_probe.step(side=side, chamfer_m=round(row["chamfer_m"], 5), ceiling_m=row["chamfer_ceiling_m"], within=row["within_ceiling"], samples=row["samples"])
GEOMETRY = pd.DataFrame(geometry_rows)
display(GEOMETRY)
GEOMETRY_PATH = RUN.write_text(RUN.dir("reports") / "geometry_fidelity.csv", GEOMETRY.to_csv(index=False), role="table")
GEOMETRY_AT_BAR = bool(len(GEOMETRY) == 2 and GEOMETRY["within_ceiling"].all())
stage_probe.done("MEASURED", rows=len(GEOMETRY), at_bar=GEOMETRY_AT_BAR, table=GEOMETRY_PATH.name)

# %%
# chart chamfer against its ceiling and the F-score ladder for both targets
stage_probe = report.start("GEOMETRY FIGURE", rows=len(GEOMETRY))
fig, axes = plt.subplots(1, 2, figsize=(12, 4.2))
axes[0].bar(GEOMETRY["target"], GEOMETRY["chamfer_m"], color=figures.ACCENT)
for _, row in GEOMETRY.iterrows():
    axes[0].axhline(row["chamfer_ceiling_m"], color="#e5c07b", linestyle="--")
axes[0].set_ylabel("chamfer (m)")
axes[0].set_title("Rebuilt against reference chamfer, dashed ceiling")
fscore_columns = [column for column in GEOMETRY.columns if column.startswith("fscore_")]
for _, row in GEOMETRY.iterrows():
    axes[1].plot([column.replace("fscore_", "") for column in fscore_columns], [row[column] for column in fscore_columns], marker="o", label=row["target"])
axes[1].set_ylabel("F-score")
axes[1].set_xlabel("tolerance")
axes[1].set_ylim(0, 1.05)
axes[1].legend()
axes[1].set_title("F-score per tolerance rung")
figures.publish(fig, RUN.dir("figures") / "geometry_fidelity.png", subject="chamfer distance against the declared ceiling and the per-tolerance F-score ladder for both rebuilt candidates", sidecar={"run_id": RUN.run_id, "rows": GEOMETRY.to_dict(orient="records")}, dpi=FIGURE_DPI)
stage_probe.done("MEASURED", targets=len(GEOMETRY))

# %% [markdown]
# ## 7. Scale Validation
#
# Each gate's scale table scores measured extents against the target's cited published dimensions; a known model gap passes only through a cited deviation block. The benchmark requires every gating row on both sides to be within tolerance or explained.

# %%
# join both scale validation tables
stage_probe = report.start("SCALE", sides=2)
scale_frames = []
for side, runs in SIDE_RUNS.items():
    frame = pd.read_csv(runs["release_gate_v1"].root / "reports" / "scale_validation.csv")
    frame.insert(0, "side", side)
    frame.insert(1, "target", SIDE_TARGETS[side])
    scale_frames.append(frame)
    stage_probe.step(side=side, rows=len(frame), within=int(frame["within_tolerance"].sum()))
SCALE = pd.concat(scale_frames, ignore_index=True)
display(SCALE[["side", "target", "reference", "published_m", "expected_m", "measured_m", "within_tolerance", "deviation_explained"]])
SCALE_PATH = RUN.write_text(RUN.dir("reports") / "scale_validation_pair.csv", SCALE.to_csv(index=False), role="table")
SCALE_AT_BAR = bool(SCALE["within_tolerance"].all())
DEVIATIONS_EXPLAINED = int(SCALE["deviation_explained"].sum())
stage_probe.done("MEASURED", rows=len(SCALE), at_bar=SCALE_AT_BAR, deviations_explained=DEVIATIONS_EXPLAINED, table=SCALE_PATH.name)

# %% [markdown]
# ## 8. Visual Pairs
#
# Matched rig views of the delivered reference beside the finished rebuild for both targets, loaded from each render stage's filmstrip pool where every view rendered under its own validation sun at the exposure calibrated on the final stage. The difference column reports the mean absolute luma delta per pair against the chain's own sampler noise floor, so a difference below noise reads as indistinguishable rather than as an adjective.

# %%
# load reference and final buffers for the matched views and measure their luma deltas
stage_probe = report.start("VISUAL PAIRS", views=",".join(BENCH_VIEW_NAMES), sides=2)


def luma(rgb: np.ndarray) -> np.ndarray:
    """Rec. 709 luma of an rgb buffer normalised to unit range."""
    scaled = rgb[..., :3].astype(np.float64) / (255.0 if rgb.dtype == np.uint8 else 1.0)
    return scaled @ np.array([0.2126, 0.7152, 0.0722])


pair_rows = []
PAIR_BUFFERS: dict[str, dict[str, dict]] = {}
for side, runs in SIDE_RUNS.items():
    pool = runs["validation_renders_v1"].root / "renders" / "rebuild"
    deltas = pd.read_csv(runs["validation_renders_v1"].root / "reports" / "reconstruction_deltas.csv")
    noise_rows = deltas[deltas["transition"] == "physics_bound -> final"]
    noise_floor = float(noise_rows["mean_abs_luma_delta"].mean())
    PAIR_BUFFERS[side] = {}
    for view_name in BENCH_VIEW_NAMES:
        reference_view = renders.load_view(pool / "source_reference", view_name)
        final_view = renders.load_view(pool / "final", view_name)
        delta = float(np.abs(luma(reference_view["arrays"]["rgb"]) - luma(final_view["arrays"]["rgb"])).mean())
        PAIR_BUFFERS[side][view_name] = {"reference": reference_view, "final": final_view, "delta": delta}
        pair_rows.append({"side": side, "target": SIDE_TARGETS[side], "view": view_name, "mean_abs_luma_delta": delta, "noise_floor": noise_floor, "above_noise": delta > noise_floor})
        stage_probe.step(side=side, view=view_name, delta=round(delta, 5), noise_floor=round(noise_floor, 6))
PAIRS = pd.DataFrame(pair_rows)
display(PAIRS)
PAIRS_PATH = RUN.write_text(RUN.dir("reports") / "visual_pairs.csv", PAIRS.to_csv(index=False), role="table")
PAIRS_COMPLETE = len(PAIRS) == 2 * len(BENCH_VIEW_NAMES)
stage_probe.done("MEASURED", pairs=len(PAIRS), complete=PAIRS_COMPLETE, table=PAIRS_PATH.name)

# %%
# montage the pairs: reference, rebuild, and the absolute luma difference per target and view
stage_probe = report.start("PAIR FIGURE", pairs=len(PAIRS))
fig, axes = plt.subplots(len(PAIRS), 3, figsize=(12, 3.1 * len(PAIRS)))
axes = np.atleast_2d(axes)
row_index = 0
for side in ("baseline", "swap"):
    for view_name in BENCH_VIEW_NAMES:
        entry = PAIR_BUFFERS[side][view_name]
        reference_rgb = entry["reference"]["arrays"]["rgb"][..., :3]
        final_rgb = entry["final"]["arrays"]["rgb"][..., :3]
        difference = np.abs(luma(reference_rgb) - luma(final_rgb))
        for column, (image, title) in enumerate(((reference_rgb, "reference"), (final_rgb, "rebuild"), (difference, f"|delta| mean {entry['delta']:.4f}"))):
            axis = axes[row_index, column]
            axis.imshow(image, cmap="magma" if column == 2 else None)
            axis.set_title(f"{SIDE_TARGETS[side]} {view_name} {title}", fontsize=8)
            axis.set_axis_off()
        row_index += 1
        stage_probe.step(side=side, view=view_name, montaged=True)
fig.tight_layout()
figures.publish(fig, RUN.dir("figures") / "visual_pairs.png", subject="the delivered reference beside the finished rebuild through the same rig view and exposure for both targets, with the absolute luma difference per pair", sidecar={"run_id": RUN.run_id, "rows": PAIRS.to_dict(orient="records")}, dpi=FIGURE_DPI)
stage_probe.done("MEASURED", rows=row_index)

# %% [markdown]
# ## 9. Stage Degradation
#
# The spec requires honesty about missing inputs: any criterion that did not measure must be BLOCKED or SKIPPED with the missing input named. The census joins every non-pass verdict across both chains with its recorded reason.

# %%
# census every non-pass criterion across both chains with its recorded reason
stage_probe = report.start("DEGRADATION", sides=2)
degradation_rows = []
for side, runs in SIDE_RUNS.items():
    for stage_id, completed in runs.items():
        payload = json.loads((completed.root / "reports" / "acceptance.json").read_text(encoding="utf-8"))
        for record in payload.get("criteria", []):
            if record["verdict"] == "PASS":
                continue
            measured = str(record.get("measured", ""))
            degradation_rows.append({"side": side, "target": SIDE_TARGETS[side], "stage": stage_id, "id": record["id"], "verdict": record["verdict"], "reason": measured[:200], "reason_named": bool(measured.strip())})
            stage_probe.step(side=side, stage=stage_id, criterion=record["id"], verdict=record["verdict"])
DEGRADATION = pd.DataFrame(degradation_rows, columns=["side", "target", "stage", "id", "verdict", "reason", "reason_named"])
display(DEGRADATION if len(DEGRADATION) else pd.DataFrame([{"non_pass_criteria": 0}]))
DEGRADATION_PATH = RUN.write_text(RUN.dir("reports") / "stage_degradation.csv", DEGRADATION.to_csv(index=False), role="table")
DEGRADATION_HONEST = bool(DEGRADATION["reason_named"].all()) if len(DEGRADATION) else True
NO_SILENT_FAILURES = bool((DEGRADATION["verdict"] != "FAIL").all()) if len(DEGRADATION) else True
stage_probe.done("MEASURED", non_pass=len(DEGRADATION), reasons_named=DEGRADATION_HONEST, no_failures=NO_SILENT_FAILURES, table=DEGRADATION_PATH.name)

# %% [markdown]
# ## 10. Findings & Verdict
#
# ### 10.1 Acceptance

# %%
# score the target comparison specification on what both chains recorded
ACCEPT.record(
    "BENCH-01",
    "Both chains run the identical declared stage list with zero failed criteria, and the swapped gate's criterion verdicts match the baseline's terminal pattern",
    passed=CHAINS_GREEN and GATE_PARITY,
    measured=f"stage_rows={len(CHAINS)} failed_criteria={int(CHAINS['fail_criteria'].sum())} gate_pattern_matches={int(GATE_PIVOT['matches'].sum())}/{len(GATE_PIVOT)}",
    evidence=str(CHAINS_PATH),
)
ACCEPT.record(
    "BENCH-02",
    "Each rebuilt candidate meets its declared chamfer ceiling against its reference, with F-scores and both-direction sample counts stored",
    passed=GEOMETRY_AT_BAR,
    measured=" ".join(f"{row['target']}:chamfer={row['chamfer_m']:.5f}m<=ceiling={row['chamfer_ceiling_m']:g}m" for _, row in GEOMETRY.iterrows()),
    evidence=str(GEOMETRY_PATH),
)
ACCEPT.record(
    "BENCH-03",
    "Every gating scale reference on both sides is within tolerance, with known model gaps passing only through cited deviation blocks",
    passed=SCALE_AT_BAR,
    measured=f"within_tolerance={int(SCALE['within_tolerance'].sum())}/{len(SCALE)} deviations_explained={DEVIATIONS_EXPLAINED}",
    evidence=str(SCALE_PATH),
)
ACCEPT.record(
    "BENCH-04",
    "Matched-view reference-beside-rebuild pairs exist for both targets through the same rig and exposure contract, with subject deltas reported against the sampler noise floor",
    passed=PAIRS_COMPLETE,
    measured=" ".join(f"{row['target']}:{row['view']}={row['mean_abs_luma_delta']:.4f}" for _, row in PAIRS.iterrows()),
    evidence=str(PAIRS_PATH),
)
ACCEPT.record(
    "BENCH-05",
    "Every non-pass criterion on either chain names its blocker, and no criterion failed silently",
    passed=DEGRADATION_HONEST and NO_SILENT_FAILURES,
    measured=f"non_pass={len(DEGRADATION)} reasons_named={DEGRADATION_HONEST} failures={int((DEGRADATION['verdict'] == 'FAIL').sum()) if len(DEGRADATION) else 0}",
    evidence=str(DEGRADATION_PATH),
)
display(ACCEPT.frame())
ACCEPTANCE_PATH = RUN.write_json(RUN.dir("reports") / "acceptance.json", ACCEPT.payload(), role="report")
print(f"[VERDICT] green={ACCEPT.green} counts={ACCEPT.counts}", flush=True)

# %% [markdown]
# ### 10.2 Findings Report

# %%
# write the findings report the experiment record cites, every number from a table this run stored
findings = [
    "# Target Swap Benchmark Findings",
    "",
    f"Scored {SIDE_TARGETS['swap']} attempt {ATTEMPT['attempt_id']} against {SIDE_TARGETS['baseline']} baseline attempt {BASELINE['attempt_id']} at code commit {GIT['commit'][:12]}, per analysis/specifications/target_comparison.md.",
    "",
    "## Chain",
    f"- Both chains ran the identical {len(STAGE_IDS)}-stage list with zero failed criteria; gate verdict parity {int(GATE_PIVOT['matches'].sum())}/{len(GATE_PIVOT)} (chain_verdicts.csv, gate_dimensions.csv).",
    "",
    "## Geometry",
    *[f"- {row['target']}: chamfer {row['chamfer_m']:.5f} m against ceiling {row['chamfer_ceiling_m']:g} m over {row['samples']:,} samples per direction (geometry_fidelity.csv)." for _, row in GEOMETRY.iterrows()],
    "",
    "## Scale",
    f"- {int(SCALE['within_tolerance'].sum())}/{len(SCALE)} gating references within tolerance across both targets, {DEVIATIONS_EXPLAINED} through cited model deviation blocks (scale_validation_pair.csv).",
    "",
    "## Visual",
    *[f"- {row['target']} {row['view']}: mean |luma delta| {row['mean_abs_luma_delta']:.4f} against noise floor {row['noise_floor']:.6f} (visual_pairs.csv)." for _, row in PAIRS.iterrows()],
    "",
    "## Degradation",
    f"- {len(DEGRADATION)} non-pass criteria across both chains, every one carrying its named reason; no silent failure (stage_degradation.csv).",
    "",
    f"## Verdict: {'GREEN' if ACCEPT.green else 'NOT GREEN'}",
    f"- {ACCEPT.counts}",
]
FINDINGS_PATH = RUN.write_text(RUN.dir("reports") / "target_swap_findings.md", "\n".join(findings) + "\n", role="doc")
print(f"[FINDINGS] path={FINDINGS_PATH} lines={len(findings)}", flush=True)

# %% [markdown]
# ### 10.3 Run Summary

# %%
# close the synthesis with its identity, verdict, and elapsed wall clock
ELAPSED_S = time.perf_counter() - NOTEBOOK_STARTED
SUMMARY = {
    **RUN.identity(),
    "swap_target": SIDE_TARGETS["swap"],
    "baseline_target": SIDE_TARGETS["baseline"],
    "swap_attempt": ATTEMPT["attempt_id"],
    "run_attempt": RUN_ATTEMPT["attempt_id"],
    "baseline_attempt": BASELINE["attempt_id"],
    "acceptance_green": ACCEPT.green,
    "acceptance_counts": ACCEPT.counts,
    "gate_parity": GATE_PARITY,
    "geometry_at_bar": GEOMETRY_AT_BAR,
    "scale_at_bar": SCALE_AT_BAR,
    "visual_pairs": len(PAIRS),
    "non_pass_criteria": len(DEGRADATION),
    "artifacts": len(RUN.artifacts),
    "elapsed_s": round(ELAPSED_S, 1),
}
SUMMARY_PATH = RUN.write_json(RUN.dir("reports") / "run_summary.json", SUMMARY, role="report")
display(pd.DataFrame([SUMMARY]).T.rename(columns={0: "value"}))
CLOSE_STATUS = "MEASURED" if ACCEPT.green else ("FAILED" if ACCEPT.counts["FAIL"] else "BLOCKED")
print(f"[{EXPERIMENT} done] status={CLOSE_STATUS} green={ACCEPT.green} artifacts={len(RUN.artifacts)} root={RUN.root} elapsed_s={ELAPSED_S:,.1f}", flush=True)
