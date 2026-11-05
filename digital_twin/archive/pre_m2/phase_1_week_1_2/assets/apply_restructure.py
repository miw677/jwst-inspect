#!/usr/bin/env python3
"""Restructure phase1_weeks1_2.ipynb for release: split oversized code cells at
top-level statement boundaries, insert numbered markdown headings with anchors,
rebuild the table of contents to depth 3, and add the step-checkpoint resume
layer (cell magic plus harness helpers) so the notebook can pause and resume at
step granularity without recomputing finished work.

The transformation never changes computation logic: fragments partition the
original sources byte-identically, every appended line is a print statement,
and the checkpoint guards wrap whole cell bodies through a cell magic so no
line of original code is re-indented or altered. Two deliberate, documented
exceptions (both part of the checkpoint feature, not the science):
  1. REGISTRY_VOLATILE_GLOBS gains checkpoints/** so checkpoint state never
     counts against manifest coverage.
  2. mlflow_task_end refuses to close the parent run when a checkpoint hit
     skipped the matching mlflow_task_start.

A third additive layer (edit block 9, cell 5.8): live narration. Every run-log
record can echo into the executing cell (LIVE_ECHO), every cell prints a start
banner and a finish line with elapsed time, a per-cell heartbeat reports
elapsed/phase/last-log whenever output goes quiet (HEARTBEAT_S), run_streamed
announces every child launch and exit and streams un-tapped child output
through the logger, and the long steps carry explicit before/during/after
notes. All of it is prints and log routing; no computation changes.

Usage:
  python apply_restructure.py --analyze   # report split plan, provides, checks
  python apply_restructure.py --apply     # write the restructured notebook
"""

import argparse
import ast
import builtins
import copy
import json
import sys
from pathlib import Path

import nbformat

P1_ROOT = Path("/data/groups/digital_twin/phase_1_week_1_2")
NB_PATH = P1_ROOT / "phase1_weeks1_2.ipynb"
BACKUP_GLOB = "backup/phase1_weeks1_2.pre_restructure_*.ipynb"

# ---------------------------------------------------------------------------
# Split map: original code-cell index -> ordered fragments.
# Each fragment: (start_line, end_line, number, title, guard_step, guard_role)
# Lines are 1-based inclusive against source.splitlines(); fragments must
# partition the cell exactly. guard_role in {None, "only", "first", "middle",
# "last"}; a guarded fragment gets a %%step_checkpoint magic line.
# ---------------------------------------------------------------------------
F = lambda s, e, num, title, guard=None, role=None: dict(
    start=s, end=e, num=num, title=title, guard=guard, role=role)

SPLITS = {
    2: [
        F(1, 47, "3.1", "Imports & Notebook Start"),
        F(48, None, "3.2", "Environment Report & GPU Discovery"),
    ],
    4: [
        F(1, 32, "4.1", "Knob Registry, Run Mode & Identity"),
        F(33, 65, "4.2", "Plan Baseline & Input Paths"),
        F(66, 104, "4.3", "Texture & Material Knobs"),
        F(105, 168, "4.4", "Contract Bars, Component Spec & Reference Knobs"),
        F(169, 232, "4.5", "Render Baseline & GPU Profile Knobs"),
        F(233, 325, "4.6", "Capture Suite & Benchmark Knobs"),
        F(326, 443, "4.7", "Quality Gates, Evidence & Release Gate Knobs"),
        F(444, None, "4.8", "Profile Preflight, Config Hash & Knob Freeze"),
    ],
    5: [F(1, None, "4.9", "Run Staging & Review Snapshot")],
    7: [
        F(1, 62, "5.1", "Seeds, Logger & Artifact Registry"),
        F(63, 148, "5.2", "Hashing, Registry Writes & Contained Subprocesses"),
        F(149, 260, "5.3", "Compute Telemetry Sampler"),
        F(261, 319, "5.4", "Plan Baseline & Provenance Identity"),
        F(320, 434, "5.5", "MLflow Harness"),
        F(435, None, "5.6", "Pipeline Progress & Step Timing"),
    ],
    9: [F(1, None, "6.1", "Corpus Manifest Audit")],
    10: [F(1, None, "6.2", "Input Integrity & Containment Audit")],
    11: [F(1, None, "6.3", "Corpus Size Chart")],
    14: [
        F(1, 48, "7.1.1", "Stage Dependency Audit (OpenUSD)"),
        F(49, 119, "7.1.2", "Archive Scan & Audit Negative Controls"),
        F(120, None, "7.1.3", "Texture Classification & Inventory"),
    ],
    15: [F(1, None, "7.1.4", "Texture Conversion & Pixel Fidelity", "tex_convert", "only")],
    16: [F(1, None, "7.1.5", "Converted Map Gallery")],
    17: [F(1, None, "7.1.6", "Authored Material Library")],
    19: [F(1, None, "7.2.1", "Scene Contract Draft")],
    21: [F(1, None, "7.3.1", "Taxonomy V1 & Model A Evidence")],
    22: [F(1, None, "7.3.2", "Hierarchy & Evidence Charts")],
    24: [F(1, None, "7.4.1", "Optical Constants Audit")],
    25: [F(1, None, "7.4.2", "Solar Spectrum & Star Map Audit")],
    27: [
        F(1, 42, "7.5.1", "Bar Knobs & Decision Log"),
        F(43, 79, "7.5.2", "MLflow Tracking Decision"),
        F(80, 112, "7.5.3", "Team README & Sharing Gate"),
        F(113, 450, "7.5.4", "Packaging Script"),
        F(451, None, "7.5.5", "Write-Access Proof & Governance Wrap-Up"),
    ],
    30: [F(1, None, "8.1.1", "Conversion Script & Regeneration Drill", "convert_script", "only")],
    31: [F(1, None, "8.1.2", "GPU Decode Preview")],
    32: [F(1, None, "8.1.3", "Hierarchy Rebuild Plan")],
    33: [F(1, None, "8.1.4", "Component Instance Identity")],
    35: [
        F(1, 51, "8.2.1", "Semantics Layer: Class Claims & Zone Radii"),
        F(52, 99, "8.2.2", "Semantics Layer Authoring"),
        F(100, None, "8.2.3", "Label Audit & Reviewer Sample"),
    ],
    36: [
        F(1, 71, "8.2.4", "Check Stage Overlay & Zone Shells"),
        F(72, 143, "8.2.5", "Material Plates & Check Stage Wrappers"),
        F(144, None, "8.2.6", "Semantic Colors & Check Stage Table"),
    ],
    37: [F(1, None, "8.2.7", "The dtkit Structural CLI")],
    38: [
        F(1, 25, "8.2.8", "dtkit Runner Helper"),
        F(26, 54, "8.2.9", "Smoke Profile & Contract Control", "validator", "only"),
        F(55, 206, "8.2.10", "Release Control Authoring"),
        F(207, None, "8.2.11", "Release Negative Controls", "negative_controls", "only"),
    ],
    39: [F(1, None, "8.2.12", "Omniverse Asset Validator", "asset_validator", "only")],
    41: [
        F(1, 3, "8.3.1", "Render Task & Preflight Setup"),
        F(4, None, "8.3.2", "Doctor Preflight", "doctor", "only"),
    ],
    42: [
        F(1, 121, "8.3.3", "Image Metrics & Capture Mask Helpers"),
        F(122, 326, "8.3.4", "Latency Probe Script"),
        F(327, 394, "8.3.5", "Probe & Render Job Runners"),
        F(395, 451, "8.3.6", "Baseline Lane Execution", "render_baseline", "first"),
        F(452, 574, "8.3.7", "Latency Waterfall & Sidecar", "render_baseline", "middle"),
        F(575, 620, "8.3.8", "Baseline Figures & Gates", "render_baseline", "last"),
        F(621, None, "8.3.9", "Nsight Systems Profile", "nsys_profile", "only"),
    ],
    44: [F(1, None, "8.4.1", "Zone Knob List & Coverage Re-Check")],
    46: [
        F(1, 116, "8.5.1", "Landmark Constructions & Measures", "scale_frames", "first"),
        F(117, 192, "8.5.2", "Scale Fit, Bootstrap & Anisotropy", "scale_frames", "middle"),
        F(193, None, "8.5.3", "Scale Report, Figure & Plan Doc", "scale_frames", "last"),
    ],
    47: [F(1, None, "8.5.4", "Ephemeris Loader & Frame Transform")],
    48: [F(1, None, "8.5.5", "Mission Geometry Plots")],
    50: [
        F(1, 385, "9.1.1", "Capture Suite Script"),
        F(386, 411, "9.1.2", "Visual Direction Roadmap"),
        F(412, None, "9.1.3", "Blocked SPP Benchmark Script"),
    ],
    51: [
        F(1, 121, "9.2.1", "Capture Jobs, Lanes & Runner"),
        F(122, 193, "9.2.2", "Capture Lane Execution & Registry Import", "capture_suite", "only"),
        F(194, 264, "9.2.3", "Kill-and-Resume Drill", "resume_drill", "only"),
        F(265, 291, "9.2.4", "DCGM Health Diagnostic", "dcgm_diag", "only"),
        F(292, 346, "9.2.5", "Blocked Sweep Launcher", "render_sweep", "first"),
        F(347, 398, "9.2.6", "Sweep Execution & Calibration", "render_sweep", "middle"),
        F(399, 459, "9.2.7", "Concurrency & Block Bootstrap", "render_sweep", "middle"),
        F(460, 523, "9.2.8", "Quality Axis & Sweep Sidecar", "render_sweep", "middle"),
        F(524, None, "9.2.9", "Sweep Figures & Summary", "render_sweep", "last"),
    ],
    52: [F(1, None, "9.3.1", "Per-Class & Per-Instance Visibility", "class_visibility", "only")],
    53: [
        F(1, 44, "9.4.1", "Multi-View Semantic Coverage", "mosaic_panels", "first"),
        F(45, 114, "9.4.2", "Sensor Mosaic Figure", "mosaic_panels", "middle"),
        F(115, 135, "9.4.3", "Per-Class Close-Ups", "mosaic_panels", "middle"),
        F(136, None, "9.4.4", "Material Plates & Safety View Gates", "mosaic_panels", "last"),
    ],
    54: [F(1, None, "9.5.1", "Hero Composite & Turntable Media", "turntable_media", "only")],
    55: [F(1, None, "9.6.1", "Determinism & Render Mode Triptychs", "triptychs", "only")],
    56: [
        F(1, 109, "9.7.1", "Lineage Edges & Registry Checks", "provenance_graph", "first"),
        F(110, None, "9.7.2", "Faceted Layout & Interactive Export", "provenance_graph", "last"),
    ],
    58: [F(1, None, "10.1", "Experiment Loop Record")],
    60: [F(1, None, "11.1", "Member Evidence")],
    61: [
        F(1, 78, "11.2", "Review Record Validation"),
        F(79, 193, "11.3", "Acceptance Criteria & Technical States"),
        F(194, None, "11.4", "Checklist, Decision Log & Acceptance Verdict"),
    ],
    63: [F(1, None, "12.1", "Run Manifest & Deliverable Validation")],
    64: [F(1, None, "12.2", "Release Gate")],
    65: [F(1, None, "12.3", "MLflow Evidence")],
    67: [F(1, None, "13.1", "Compute Usage Timeseries")],
    68: [
        F(1, 41, "13.2", "RAPIDS Crossover Study", "rapids_crossover", "only"),
        F(42, None, "13.3", "Per-Section Compute Report"),
    ],
    70: [
        F(1, 31, "14.1", "Telemetry Close & Run Summary"),
        F(32, 198, "14.2", "Execution & Review Reports"),
        F(199, None, "14.3", "Close-Out"),
    ],
}

# New H2 markdown cells inserted before an original code cell (section 9 has
# only an H1 today; each capture workstream gets its own H2 above its H3s).
NEW_H2_BEFORE = {
    50: [("9.1", "Capture Instrument")],
    51: [("9.2", "Capture Run & Benchmarks")],
    52: [("9.3", "Class Visibility")],
    53: [("9.4", "Sensor Mosaic & Material Plates")],
    54: [("9.5", "Hero & Turntable Media")],
    55: [("9.6", "Regression Triptychs")],
    56: [("9.7", "Provenance Graph")],
}

# Existing markdown H2 cells that need anchors added (index -> anchor id).
MD_ANCHOR_ADD = {
    13: "sec7-1", 18: "sec7-2", 20: "sec7-3", 23: "sec7-4", 26: "sec7-5",
    29: "sec8-1", 34: "sec8-2", 40: "sec8-3", 43: "sec8-4", 45: "sec8-5",
}

# Fragments that are dedicated script-string writers (exempt from the size
# target and from the silent-fragment auto print, since they end with prints).
SCRIPT_FRAGMENTS = {(27, "7.5.4"), (37, "8.2.7"), (42, "8.3.4"), (50, "9.1.1"), (50, "9.1.3")}

# MLflow task ends whose matching start lives OUTSIDE the guarded region: on a
# checkpoint hit the still-open child is closed FINISHED with a resume tag.
STEP_TASK_ENDS = {"tex_convert": "G1-01", "render_baseline": "G1-06-render", "triptychs": "visual"}

# Names never pickled into a checkpoint (figures, axes, USD/session handles,
# private temporaries). If one is genuinely consumed downstream the analysis
# raises instead of silently dropping it.
PROVIDES_BLOCKLIST_SAFE = {
    "fig", "fig2", "fig_cu", "ax", "axes", "axes2", "axes_cu", "im", "grid",
    "ax_t", "ax_p", "ax_e", "ax_views", "ax_class", "ax_rt", "ax_abs", "ax_norm",
}

TARGETED_EDITS = [
    # 1. Imports for the checkpoint layer (cell 2, fragment 3.1).
    ("3.1",
     "import random                                      # python RNG seeded from the global seed\n",
     "import random                                      # python RNG seeded from the global seed\n"
     "import pickle                                      # step-checkpoint variable snapshots for pause-and-resume\n"),
    ("3.1",
     "from IPython.display import display, Image as IPImage, Markdown, Video  # rich cell outputs including the turntable clip",
     "from IPython.display import display, Image as IPImage, Markdown, Video  # rich cell outputs including the turntable clip\n"
     "from IPython.core.magic import register_cell_magic  # %%step_checkpoint cell magic for the step resume layer"),
    # 2. Checkpoint state is bookkeeping, never a run output.
    ("4.7",
     '"**/.ipynb_checkpoints/**,**/*.tmp,**/cufile.log,outputs/logs/run_*.log,outputs/reports/artifact_registry.*"',
     '"**/.ipynb_checkpoints/**,**/*.tmp,**/cufile.log,outputs/logs/run_*.log,outputs/reports/artifact_registry.*,checkpoints/**"'),
    # 3. Restore three knobs the notebook consumes but no longer defines (lost
    #    in an edit before this restructure; the last full run would prove they
    #    existed then). Values recovered from run 20260803T100405Z_full_scientific
    #    artifacts: src/asset_validate.py enables ["omni.asset_validator.core"],
    #    outputs/capture/capture_jobs_lane0.json records rt_mode
    #    "RealTimePathTracing", and the run log shows the validator lane ran
    #    (gate on). Without these, cell 8.2 and the capture cell raise NameError.
    ("4.5",
     'RENDER_PT_MODE = knob("RENDER_PT_MODE", "PathTracing", source_note="/rtx/rendermode token for the offline path tracer; every render asserts this token read back unchanged because the settings layer accepts an unknown token silently and leaves the previous mode running")\n',
     'RENDER_PT_MODE = knob("RENDER_PT_MODE", "PathTracing", source_note="/rtx/rendermode token for the offline path tracer; every render asserts this token read back unchanged because the settings layer accepts an unknown token silently and leaves the previous mode running")\n'
     'RENDER_RT_MODE = knob("RENDER_RT_MODE", "RealTimePathTracing", source_note="/rtx/rendermode token for the realtime comparison lane of the capture suite; asserted read back like the path-traced token because the settings layer accepts an unknown token silently")\n'),
    ("4.5",
     'VALIDATOR_KIT_CACHE = knob("VALIDATOR_KIT_CACHE", f"/data/shared/ov-cache/kit-6.0/{getpass.getuser()}/asset_validator", source_note="per-user shader and extension cache for the validator app, kept warm across runs")',
     'VALIDATOR_KIT_CACHE = knob("VALIDATOR_KIT_CACHE", f"/data/shared/ov-cache/kit-6.0/{getpass.getuser()}/asset_validator", source_note="per-user shader and extension cache for the validator app, kept warm across runs")\n'
     'VALIDATOR_EXTENSIONS = knob("VALIDATOR_EXTENSIONS", "omni.asset_validator.core", source_note="comma-separated Kit extensions the validation app enables before stage analysis; the app aborts if one cannot be enabled")\n'
     'ASSET_VALIDATOR = knob("ASSET_VALIDATOR", "1", as_bool, source_note="asset validator lane gate; when off the lane is skipped, the release gate reads a disabled validator state and cannot pass")'),
    # 4. README template (fragment 7.5.3, regenerated on disk every run):
    #    inventory section, corrected plan-revision line, checkpoint/resume
    #    documentation, per-member next steps, parallel-work guidance, and
    #    JupyterHub/GitLab practices. The on-disk README.md mirrors the
    #    rendered result so the next run's regeneration is a no-op.
    ("7.5.3",
     "personal copy via `DT_P1_P1_ROOT`.\n\n## Notebook Conventions\n",
     """personal copy via `DT_P1_P1_ROOT`.

## What Lives Here

- `phase1_weeks1_2.ipynb` — single end-to-end pipeline (source of truth)
- `requirements.txt` — pins for the shared `jwst-dt` kernel
- `run_full.sbatch` — Slurm entry point (`full_scientific` by default)
- `reviews/` — recorded human-gate evidence the notebook scores
- `assets/` — operational helpers (`testloop.sh`, `watch_run.sh`, drill, PDF/offline builders)
- `materials/`, `usd_files/`, `src/` — authored artifacts the notebook also regenerates under `runs/<RUN_ID>/`
- `digitaltwin_phase1_readme.md` — living session ledger and finding reconciliation

## Notebook Conventions
"""),
    ("7.5.3",
     "- Run isolation: every execution writes only into `runs/<RUN_ID>/`; nothing from a prior run can satisfy a current-run deliverable check. Resume an interrupted run with `DT_P1_RESUME_RUN_ID=<run id>`.\n"
     "- The plan baseline is frozen: the notebook hashes `digital_twin_plan.md` revision 2 and refuses to run against a drifted plan; measured results live in the run's execution report, never in the plan.\n",
     """- Run isolation: every execution writes only into `runs/<RUN_ID>/`; nothing from a prior run can satisfy a current-run deliverable check.
- The plan baseline is frozen: the notebook hashes `digital_twin_plan_rev{PLAN_REVISION}.md` against its change-control record and refuses to run against a drifted plan; measured results live in the run's execution report, never in the plan.

## Checkpoints, Pause & Resume

- Every expensive step commits a checkpoint into `runs/<RUN_ID>/checkpoints/`: a state file bound to the run's frozen config hash plus a verified snapshot of exactly the variables later cells consume.
- Pause by interrupting or stopping the kernel at any point; finished steps keep their checkpoints.
- Resume by setting `DT_P1_RESUME_RUN_ID=<run id>` before the kernel starts, then running all cells: every step whose checkpoint validates is skipped in seconds with its variables restored, and execution continues from the first unfinished step.
- Any knob change invalidates every checkpoint through the config hash, so a resumed run can never mix results from two configurations. To force one step to re-execute under the same config, delete its `runs/<RUN_ID>/checkpoints/step_<name>.json`.
- Logging: every run appends to `runs/<RUN_ID>/outputs/logs/`; each step also reports wall time in the notebook output, the master progress bar, and MLflow when tracking is on.
"""),
    ("7.5.3",
     '5. Batch alternative: `sbatch run_full.sbatch` wraps the same steps (notebook, packaging, verification) in one Slurm job.\n"""',
     """5. Batch alternative: `sbatch run_full.sbatch` wraps the same steps (notebook, packaging, verification) in one Slurm job.

## Next Steps Per Member

- Arthur Perotti (`apmc5`, owner): run the final `full_scientific`, then close G-12 (test-versus-full comparison) and G-13 (clean-account bundle reproduction) and stage promotion.
- Chenchen Shen (semantics lead): close the W1-D contract review and W2-E taxonomy alignment records under `reviews/`; owns semantics, labels, and zone follow-ups.
- Michal Maciejewski (physics fidelity lead): close the W1-D contract review record; owns material fidelity and render-quality follow-ups.
- Seema Kavatkar (with Yaimara Gonzalez Pineiro, Group 2): W2-H material plate review record under `reviews/`.
- Every member: W1-A access checklist evidence and W2-D M1 evidence (one Slurm GPU job and one MLflow run under your own account); both stay `to_review` until provided.

## Working In Parallel Without Conflict

- Never iterate inside the shared tree. Copy the folder, point `DT_P1_P1_ROOT` at your copy, and work there; the shared tree changes only through reviewed GitLab merges and owner-run releases.
- Run isolation already prevents data collisions: every execution writes only `runs/<RUN_ID>/`, and run ids are timestamped per submission, so simultaneous runs by different members never touch the same files.
- Iterate on one section without recomputing the pipeline: run once in `test` mode to populate checkpoints, then edit your section, delete only your step's checkpoint file, and re-run with `DT_P1_RESUME_RUN_ID` set — everything upstream restores from checkpoints in seconds.
- Keep one member per lane at a time and scope each merge request to that lane's cells, so notebook merges stay reviewable; coordinate ownership through GitLab issues.
- MLflow tracking uses your own workstation credentials, so parallel tracked runs never conflict.

## JupyterHub Best Practices

- Use the shared `jwst-dt` kernelspec; never install packages into the shared environment — propose pin changes through `requirements.txt` in a merge request.
- The notebook server never holds a GPU: all GPU work goes through Slurm from inside the notebook, so JupyterHub sessions stay lightweight and no member blocks a device by leaving a notebook open.
- Stop idle kernels when you step away; the workstation's memory is shared.
- Prefer pause-and-resume (see Checkpoints) over re-running from the top after a crash or an interrupted session.

## GitLab Best Practices

- One branch per member and lane (for example `feature/<user>-<lane>`); merge to `main` only through a reviewed merge request, never by direct push.
- Commit the notebook with outputs cleared so diffs review cleanly; executed evidence lives in `runs/` trees and packaged bundles, which are never committed.
- Generated content stays out of git: `runs/`, `bundles/`, `backup/`, HTML/PDF exports, and logs are covered by `.gitignore`; large binaries under `materials/` and `usd_files/` travel through Git LFS per `.gitattributes`.
- One logical change per commit, referencing the ledger line or review record it implements; author as the human maintainer only.
- Maintainer upload set: the notebook (outputs cleared), `requirements.txt`, `run_full.sbatch`, `share.sh`, `README.md`, `reviews/`, `assets/` (except local caches), `docs/`, `interface/`, `progress_checklist.md`, `decisions.md`, `digitaltwin_phase1_readme.md`, `.gitignore`, `.gitattributes`; large `materials/` and `usd_files/` content ships through LFS or as manifest plus fetch.
\"\"\""""),
    # 5. Resume tolerance for the frozen-baseline snapshot (fragment 5.4): the
    #    plan revision and policy records are copied read-only into the run on
    #    the first pass, so shutil.copy2 onto the existing copy dies with
    #    PermissionError when the run is re-entered (observed job 1714). Skip
    #    the copy when the destination exists; the sha asserts keep every
    #    resume byte-verified against the published baseline.
    ("5.4",
     """shutil.copy2(PLAN_PATH, PLAN_SNAPSHOT)
assert sha256_file(PLAN_SNAPSHOT) == PLAN_SHA_MEASURED, "plan snapshot copy does not match the published revision byte for byte"
record_artifact(PLAN_SNAPSHOT, producer="3 harness", sources=[PLAN_PATH], note=f"immutable plan baseline revision {PLAN_REVISION}")
for policy_src in (PLAN_REVISION_JSON, BAR_POLICY_JSON):
    policy_dst = DIR_BASELINE / policy_src.name
    shutil.copy2(policy_src, policy_dst)
    record_artifact(policy_dst, producer="3 harness", sources=[policy_src], note="change control record travelling with the run")
""",
     """if not PLAN_SNAPSHOT.exists():
    shutil.copy2(PLAN_PATH, PLAN_SNAPSHOT)
assert sha256_file(PLAN_SNAPSHOT) == PLAN_SHA_MEASURED, "plan snapshot copy does not match the published revision byte for byte"
record_artifact(PLAN_SNAPSHOT, producer="3 harness", sources=[PLAN_PATH], note=f"immutable plan baseline revision {PLAN_REVISION}")
for policy_src in (PLAN_REVISION_JSON, BAR_POLICY_JSON):
    policy_dst = DIR_BASELINE / policy_src.name
    if not policy_dst.exists():
        shutil.copy2(policy_src, policy_dst)
    assert sha256_file(policy_dst) == sha256_file(policy_src), f"baseline record {policy_dst.name} in the run tree differs from the published {policy_src}; the frozen baseline must not drift within one run"
    record_artifact(policy_dst, producer="3 harness", sources=[policy_src], note="change control record travelling with the run")
"""),
    # 6. Identity-independent configuration hash (fragment 4.8) plus restamps:
    #    CONFIG_HASH includes RUN_ID, RESUME_RUN_ID, and SLURM_PARENT_JOB, so
    #    every provenance stamp bound to it goes stale the moment a run is
    #    re-entered from a new Slurm submission (observed job 1721: deliverable
    #    validation rejected registry rows from the killed attempt). Provenance
    #    stamps, sidecar currency, deliverable validation, and step checkpoints
    #    now bind to STABLE_CONFIG_HASH, which drops only those three knobs;
    #    run identity stays enforced through the separate run_id fields, and
    #    any scientific knob change still invalidates everything. CONFIG_HASH
    #    itself is untouched as the attempt identity in reports and prints.
    ("4.8",
     "CONFIG_HASH = hashlib.sha256(CONFIG_YAML_TEXT.encode()).hexdigest()\n",
     """CONFIG_HASH = hashlib.sha256(CONFIG_YAML_TEXT.encode()).hexdigest()
# Identity-independent hash: the frozen config minus the run-identity and execution-context knobs, which legitimately differ between a run and its own resume. Artifact provenance, sidecar currency, and step checkpoints bind to this hash so pause-and-resume across Slurm submissions stays valid.
_stable_cfg = yaml.safe_load(CONFIG_YAML_TEXT)
for _context_knob in ("RUN_ID", "RESUME_RUN_ID", "SLURM_PARENT_JOB"):
    _stable_cfg.pop(_context_knob, None)
STABLE_CONFIG_YAML_TEXT = yaml.safe_dump(_stable_cfg, sort_keys=True)
STABLE_CONFIG_HASH = hashlib.sha256(STABLE_CONFIG_YAML_TEXT.encode()).hexdigest()
del _stable_cfg
"""),
    ("*",
     '"sha256": sha256_file(path), "bytes": path.stat().st_size, "parameter_hash": CONFIG_HASH,',
     '"sha256": sha256_file(path), "bytes": path.stat().st_size, "parameter_hash": STABLE_CONFIG_HASH,'),
    ("*",
     'sidecar = {"figure": name, "run_id": RUN_ID, "created_utc": utc_now(), "dpi": FIG_DPI, "seed": GLOBAL_SEED, "parameter_hash": CONFIG_HASH}',
     'sidecar = {"figure": name, "run_id": RUN_ID, "created_utc": utc_now(), "dpi": FIG_DPI, "seed": GLOBAL_SEED, "parameter_hash": STABLE_CONFIG_HASH}'),
    ("*",
     'dtkit_env["DTKIT_EXPECTED_PARAM_HASH"] = CONFIG_HASH',
     'dtkit_env["DTKIT_EXPECTED_PARAM_HASH"] = STABLE_CONFIG_HASH'),
    ("*",
     'sidecar = {"run_id": RUN_ID, "created_utc": utc_now(), "parameter_hash": CONFIG_HASH, "image_sha256"',
     'sidecar = {"run_id": RUN_ID, "created_utc": utc_now(), "parameter_hash": STABLE_CONFIG_HASH, "image_sha256"'),
    ("*",
     '(d / "frame_000.state.json").write_text(json.dumps({"status": "done", "param_hash": CONFIG_HASH, "outputs"',
     '(d / "frame_000.state.json").write_text(json.dumps({"status": "done", "param_hash": STABLE_CONFIG_HASH, "outputs"'),
    ("*",
     '"figure": out_png.name, "run_id": RUN_ID, "created_utc": utc_now(), "parameter_hash": CONFIG_HASH, "view": "scientific_validation",',
     '"figure": out_png.name, "run_id": RUN_ID, "created_utc": utc_now(), "parameter_hash": STABLE_CONFIG_HASH, "view": "scientific_validation",'),
    ("*",
     '"figure": plates_png.name, "run_id": RUN_ID, "created_utc": utc_now(), "parameter_hash": CONFIG_HASH,',
     '"figure": plates_png.name, "run_id": RUN_ID, "created_utc": utc_now(), "parameter_hash": STABLE_CONFIG_HASH,'),
    ("*",
     '"figure": annotated_png.name, "run_id": RUN_ID, "created_utc": utc_now(), "parameter_hash": CONFIG_HASH,',
     '"figure": annotated_png.name, "run_id": RUN_ID, "created_utc": utc_now(), "parameter_hash": STABLE_CONFIG_HASH,'),
    ("*",
     '"figure": hero_path.name, "run_id": RUN_ID, "created_utc": utc_now(), "parameter_hash": CONFIG_HASH, "view": "presentation",',
     '"figure": hero_path.name, "run_id": RUN_ID, "created_utc": utc_now(), "parameter_hash": STABLE_CONFIG_HASH, "view": "presentation",'),
    ("*",
     '''        if reg["parameter_hash"] != CONFIG_HASH:
            problems.append("parameter hash mismatch: produced under a different configuration")''',
     '''        if reg["parameter_hash"] != STABLE_CONFIG_HASH:
            problems.append("parameter hash mismatch: produced under a different configuration")'''),
    # Freshness on a resumed run anchors to the run's first-attempt start
    # (RUN_STARTED_UTC, persisted by the checkpoint layer); anchoring to the
    # current attempt rejected every artifact a checkpoint legitimately
    # restored (observed job 1723). Fresh runs are unchanged: the marker is
    # written from NOTEBOOK_START_UTC on the first pass.
    ("*",
     '''        if reg["created_utc"] < NOTEBOOK_START_UTC:
            problems.append(f"created {reg['created_utc']} before notebook start {NOTEBOOK_START_UTC}")''',
     '''        if reg["created_utc"] < RUN_STARTED_UTC:
            problems.append(f"created {reg['created_utc']} before this run started {RUN_STARTED_UTC}")'''),
    # 7. The generated package_run.py carries its own hardcoded volatile-glob
    #    default for registry coverage (used when DT_P1_REGISTRY_VOLATILE_GLOBS
    #    is not exported); without checkpoints/** there, packaging counted the
    #    checkpoint state files against coverage and failed (observed job 1725).
    ("*",
     'os.environ.get("DT_P1_REGISTRY_VOLATILE_GLOBS", "**/.ipynb_checkpoints/**,**/*.tmp,**/cufile.log,outputs/logs/run_*.log,outputs/reports/artifact_registry.*").split(",")',
     'os.environ.get("DT_P1_REGISTRY_VOLATILE_GLOBS", "**/.ipynb_checkpoints/**,**/*.tmp,**/cufile.log,outputs/logs/run_*.log,outputs/reports/artifact_registry.*,checkpoints/**").split(",")'),
    # 8. mlflow_task_end must never close the parent when a checkpoint hit
    #    skipped the matching start.
    ("5.5",
     '''def mlflow_task_end(task_id, metrics=None, artifacts=()):
    """Close the active task child after its outputs validate, logging its final metrics and artifact files."""
    if not MLFLOW_ON:
        return
''',
     '''def mlflow_task_end(task_id, metrics=None, artifacts=()):
    """Close the active task child after its outputs validate, logging its final metrics and artifact files."""
    if not MLFLOW_ON:
        return
    _active_now = mlflow.active_run()
    if _active_now is None or _active_now.info.run_id == MLFLOW_PARENT_RUN_ID:
        logger.error(f"mlflow task {task_id} end called with no active child (a checkpoint hit likely skipped its start); leaving the parent open")
        return
'''),
    # ------------------------------------------------------------------
    # 9. Live narration: before/during/after visibility for every long
    #    process, in the cell output where the reader is watching. The run
    #    log was already rich; almost none of it reached the notebook, so an
    #    8-minute capture step showed nothing until it finished. These edits
    #    add knobs (4.7), echo/banners/heartbeat (new cell 5.8), child
    #    launch/exit notes and un-tapped output streaming (5.2), a throttled
    #    live repaint for mid-step bar updates (5.6), and explicit intent and
    #    progress notes inside every long step. Prints and log routing only.
    # ------------------------------------------------------------------
    ("4.7",
     'PBAR_MININTERVAL_S = knob("PBAR_MININTERVAL_S", 5.0, float)',
     'PBAR_MININTERVAL_S = knob("PBAR_MININTERVAL_S", 5.0, float)\n'
     'LIVE_ECHO = knob("LIVE_ECHO", "1", as_bool, source_note="mirror every run-log record into the executing cell output so long steps narrate live (before/during/after); the log file keeps the full record either way")\n'
     'HEARTBEAT_S = knob("HEARTBEAT_S", 30.0, float, units="s", valid=">=5", source_note="liveness cadence: any cell whose output has been quiet this long prints elapsed time, telemetry phase, log traffic, and the newest log line, so nothing ever runs silently")\n'
     'ECHO_NOISE_REGEX = knob("ECHO_NOISE_REGEX", r"\\[Warning\\] \\[(?:carb|omni\\.|gpu\\.foundation)|\\[Error\\] \\[omni\\.ext\\.plugin\\]|Failed to startup python extension", source_note="child log lines matching this pattern are counted by the heartbeat instead of echoed (benign container startup noise would otherwise flood cell outputs); they remain verbatim in the log file")'),
    ("5.1",
     "# File logger records everything; the console stays quiet so cell outputs remain dataframes and figures.",
     "# File logger records everything; cell 5.8 mirrors the same records into the executing cell's output (LIVE_ECHO) so every long step narrates live, while the file stays the durable copy."),
    ("5.2",
     """    grace_s = SUBPROC_GRACE_S if grace_s is None else grace_s
    proc = subprocess.Popen(cmd, env=env, cwd=cwd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1, start_new_session=True)""",
     """    grace_s = SUBPROC_GRACE_S if grace_s is None else grace_s
    _cmd_shown = " ".join(str(c) for c in cmd)
    note(f"{label}: launching child process, timeout {int(timeout_s)}s: {_cmd_shown[:240]}{' ...' if len(_cmd_shown) > 240 else ''}")
    _t_child = time.time()
    proc = subprocess.Popen(cmd, env=env, cwd=cwd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1, start_new_session=True)"""),
    ("5.2",
     """            lines.append(line.rstrip())
            if on_line is not None:
                on_line(line.rstrip())""",
     """            lines.append(line.rstrip())
            if on_line is not None:
                on_line(line.rstrip())
            else:
                logger.info(f"{label}| {line.rstrip()[:200]}")"""),
    ("5.2",
     "    return proc.returncode, lines, timed_out",
     """    note(f"{label}: child exited {proc.returncode} after {round(time.time() - _t_child, 1)}s with {len(lines)} output line(s)" + (", timed out" if timed_out else ""))
    return proc.returncode, lines, timed_out"""),
    ("5.6",
     "STEP_TIMES = []\n_LAST_STEP_T = time.time()",
     "STEP_TIMES = []\n_LAST_STEP_T = time.time()\n_LAST_PBAR_PAINT = time.time()"),
    ("5.6",
     '''def step_progress(name, text):
    """Update the master bar postfix with live inner-loop progress without advancing the step count."""
    PBAR.set_postfix_str(f"{name} | {text}", refresh=False)
    logger.info(f"progress {name}: {text}")''',
     '''def step_progress(name, text):
    """Update the master bar postfix with live inner-loop progress and repaint at most once per PBAR_MININTERVAL_S, so mid-step progress is visible while the step runs instead of only after it finishes."""
    global _LAST_PBAR_PAINT
    PBAR.set_postfix_str(f"{name} | {text}", refresh=False)
    _now_paint = time.time()
    if _now_paint - _LAST_PBAR_PAINT >= PBAR_MININTERVAL_S:
        _LAST_PBAR_PAINT = _now_paint
        with PBAR.get_lock():
            PBAR.refresh()
    logger.info(f"progress {name}: {text}")'''),
    # README (7.5.3): document the narration layer in the checkpoint section.
    ("7.5.3",
     "- Logging: every run appends to `runs/<RUN_ID>/outputs/logs/`; each step also reports wall time in the notebook output, the master progress bar, and MLflow when tracking is on.\n",
     "- Logging: every run appends to `runs/<RUN_ID>/outputs/logs/`; each step also reports wall time in the notebook output, the master progress bar, and MLflow when tracking is on. The same log narrates live inside each executing cell (`DT_P1_LIVE_ECHO`, on by default), every cell prints a start banner and a finish line with elapsed time, and a heartbeat line reports elapsed, phase, and the newest log line whenever a cell goes quiet for `DT_P1_HEARTBEAT_S` seconds.\n"),
    # 6.2: intent and per-file progress for the full re-hash, per-corpus notes
    # for the seeded spot-check.
    ("6.2",
     """consumed_rows = []
t_hash = time.time()
for path in consumed_paths:
    relpath = str(path.relative_to(DATA_ROOT))""",
     """consumed_rows = []
t_hash = time.time()
note(f"integrity audit: re-hashing {len(consumed_paths)} consumed file(s), {sum(p.stat().st_size for p in consumed_paths) / 1024**2:.0f} MB total, against the provenance manifest (chunked sha256; the largest files dominate the wait)")
for path in consumed_paths:
    relpath = str(path.relative_to(DATA_ROOT))
    note(f"integrity {len(consumed_rows) + 1}/{len(consumed_paths)}: hashing {relpath} ({path.stat().st_size / 1024**2:.1f} MB)")""",),
    ("6.2",
     """    picks = rng.sample(candidates, min(SPOT_CHECK_PER_CORPUS, len(candidates)))
    for relpath, recorded_sha, nbytes in picks:""",
     """    picks = rng.sample(candidates, min(SPOT_CHECK_PER_CORPUS, len(candidates)))
    note(f"integrity spot-check: corpus {dataset}, hashing {len(picks)} seeded file(s)")
    for relpath, recorded_sha, nbytes in picks:"""),
    # 7.1.4: conversion intent before the per-map loop (each map already logs
    # its own line as it completes, which the echo now surfaces).
    ("7.1.4",
     "conversion_rows = []\nfor p in tex_paths:",
     'conversion_rows = []\nnote(f"texture conversion: {len(tex_paths)} map(s) to {TEX_LDR_FORMAT.upper()}/{TEX_HDR_FORMAT.upper()} at native resolution into {DIR_MATERIALS}; each map gets GPU pixel-fidelity, channel, orientation, and colour-space checks and logs here as it completes")\nfor p in tex_paths:'),
    # 8.2.12: what the validator child is about to do and why it looks quiet
    # during Kit startup.
    ("8.2.12",
     """    t_validator = time.time()
    summary_path = DIR_AUDIT / "asset_validator_summary.json"
    for validator_attempt in range(1, VALIDATOR_RETRIES + 1):""",
     """    t_validator = time.time()
    summary_path = DIR_AUDIT / "asset_validator_summary.json"
    note(f"asset validator: {len(validator_jobs)} stage(s) through the Omniverse Asset Validator in one contained Kit child (renderer {VALIDATOR_RENDERER}); Kit startup takes a couple of minutes before per-stage results stream here")
    for validator_attempt in range(1, VALIDATOR_RETRIES + 1):"""),
    # 8.3.6: baseline plan note; probe milestones and per-lane prints then
    # stream through the echo while the heartbeat covers the long accumulation
    # windows between milestones.
    ("8.3.6",
     "t_baseline = time.time()\nstage_list = [s.strip() for s in RENDER_STAGES if s.strip()]",
     't_baseline = time.time()\nstage_list = [s.strip() for s in RENDER_STAGES if s.strip()]\nnote(f"render baseline: {len(stage_list)} stage(s) x {len(LATENCY_LAUNCH_KINDS)} launch kind(s) on up to {GPU_LANES} GPU lane(s); every launch is one contained srun Kit child whose milestone announcements stream into this cell (path-traced accumulation between milestones can stay quiet for minutes; the heartbeat keeps reporting elapsed time and the last milestone)")'),
    # 8.3.9: nsys intent (nonzero child exit is the designed success path) and
    # per-report stats notes.
    ("8.3.9",
     """    prof_env = dict(os.environ)
    prof_env["LATENCY_SPEC"] = str(nsys_spec_path)""",
     """    prof_env = dict(os.environ)
    prof_env["LATENCY_SPEC"] = str(nsys_spec_path)
    note(f"nsys profile: bounded {NSYS_DURATION_S}s Nsight Systems capture of one cache-warm launch plus persistent frames on device 0; the profiler sigkills the non-exiting Kit target at the window edge by design, so a nonzero child exit alongside a finalized .nsys-rep is the success signature here")"""),
    ("8.3.9",
     '''    for report_name in [r.strip() for r in NSYS_STATS_REPORTS.split(",") if r.strip()]:
        stats_out = nsys_dir / f"cold_persistent_{report_name}.txt"''',
     '''    for report_name in [r.strip() for r in NSYS_STATS_REPORTS.split(",") if r.strip()]:
        note(f"nsys stats: generating the {report_name} summary from {rep_path.name}")
        stats_out = nsys_dir / f"cold_persistent_{report_name}.txt"'''),
    # 8.5.2: bootstrap size before the resampling loop.
    ("8.5.2",
     "rng_scale = np.random.RandomState(GLOBAL_SEED)\nboot_medians = np.empty(SCALE_BOOTSTRAP_B)",
     'rng_scale = np.random.RandomState(GLOBAL_SEED)\nnote(f"scale fit: bootstrapping {SCALE_BOOTSTRAP_B} family-first resamples over {len(fit_families)} landmark families ({len(fit_pool)} admissible fit landmarks)")\nboot_medians = np.empty(SCALE_BOOTSTRAP_B)'),
    # 8.5.4: ephemeris load intent.
    ("8.5.4",
     'mlflow_task_start("ephemeris-frames")\neph_frames = {}',
     'mlflow_task_start("ephemeris-frames")\nnote(f"ephemeris loader: reading both Horizons CSVs from {EPHEMERIS_DIR} into GPU dataframes, validating row totals, unit bands, sun-vector norms, and cadence, then writing parquet artifacts" + (f" (row cap {EPH_ROWS_LIMIT})" if EPH_ROWS_LIMIT > 0 else ""))\neph_frames = {}'),
    # 9.2.2: the user-facing fix for the silent 8-minute capture step: the
    # lane plan up front, per-attempt and per-finish lane notes, and progress
    # during the registry import sweep.
    ("9.2.2",
     "t_capture = time.time()\nlane_results = [None] * len(lanes)",
     't_capture = time.time()\nlane_results = [None] * len(lanes)\nnote(f"capture suite: {sum(len(lane) for lane in lanes)} job(s) across {len(lanes)} srun lane(s), each lane one contained Kit child streaming per-frame progress into this cell; " + "; ".join(f"lane{i}: {\', \'.join(j[\'name\'] for j in lane)}" for i, lane in enumerate(lanes)))'),
    ("9.2.2",
     """        for attempt in range(1, CAPTURE_LANE_RETRIES + 2):
            resume_this_attempt = RESUMING or attempt > 1
            code, lines = run_capture_lane(idx, lanes[idx], resume=resume_this_attempt)""",
     """        for attempt in range(1, CAPTURE_LANE_RETRIES + 2):
            resume_this_attempt = RESUMING or attempt > 1
            note(f"capture lane {idx}: attempt {attempt} starting ({len(lanes[idx])} job(s), resume {resume_this_attempt})")
            code, lines = run_capture_lane(idx, lanes[idx], resume=resume_this_attempt)"""),
    ("9.2.2",
     """            lane_results[idx] = (code, lines)
            if code == 0:
                return""",
     """            lane_results[idx] = (code, lines)
            if code == 0:
                note(f"capture lane {idx}: finished clean on attempt {attempt}")
                return"""),
    ("9.2.2",
     """            record_artifact(artifact, producer=f"9.2 capture {job['name']}", sources=[Path(job["stage"])], note="imported from the capture lane job directory")
            capture_imported += 1""",
     """            record_artifact(artifact, producer=f"9.2 capture {job['name']}", sources=[Path(job["stage"])], note="imported from the capture lane job directory")
            capture_imported += 1
            if capture_imported % 50 == 0:
                note(f"capture registry import: {capture_imported} artifact(s) registered so far, currently {job['name']}")"""),
    # 9.2.3: drill intent (two child launches and a deliberate kill).
    ("9.2.3",
     "drill_kill_result = {}\ndrill_holder = {}",
     'drill_kill_result = {}\ndrill_holder = {}\nnote(f"resume drill: launch a {RESUME_DRILL_FRAMES}-frame capture child, kill its process group after a checkpointed frame lands, relaunch with resume, and prove the finished frame is restored rather than recomputed; both child launches stream here")'),
    # 9.2.5: sweep intent (independent blocked children, thermal settling).
    ("9.2.5",
     'TEL.set_phase("9.2 blocked spp benchmark")\nDIR_SWEEP = DIR_CAPTURE / "sweep_blocks"',
     'TEL.set_phase("9.2 blocked spp benchmark")\nnote(f"spp sweep: independent blocked Kit processes per device over the spp ladder {SWEEP_SPP_LIST} ({SWEEP_FRAMES} frame(s) per spp per block); thermal settling between blocks can hold a device quiet for a while, and each child streams its own progress here")\nDIR_SWEEP = DIR_CAPTURE / "sweep_blocks"'),
    # 9.3.1: per-class progress through the segmentation analysis.
    ("9.3.1",
     """for spec in class_view_specs:
    job_dir = DIR_CAPTURE / f"class_view_{spec['class']}\"""",
     """for spec in class_view_specs:
    note(f"class visibility: measuring {spec['class']} from its instance-id segmentation ({len(class_visibility_rows) + 1}/{len(class_view_specs)})")
    job_dir = DIR_CAPTURE / f"class_view_{spec['class']}\""""),
    # 9.5.1: per-turntable encode note.
    ("9.5.1",
     """    for tt_name, tt_title in (("turntable_clean", "clean technical"), ("turntable_annotated", "annotated")):
        turn_dir = DIR_CAPTURE / tt_name""",
     """    for tt_name, tt_title in (("turntable_clean", "clean technical"), ("turntable_annotated", "annotated")):
        note(f"turntable media: encoding {tt_name} ({TURNTABLE_FRAMES} frames) through ffmpeg at crf {TURNTABLE_CRF}, then building its contact sheet")
        turn_dir = DIR_CAPTURE / tt_name"""),
    # 13.2: per-size benchmark progress.
    ("13.2",
     """    for size in CROSSOVER_SIZES:
        pdf = pd.DataFrame({"key": rng_x.randint(0, max(size // 100, 2), size), "a": rng_x.rand(size), "b": rng_x.rand(size)})""",
     """    for size in CROSSOVER_SIZES:
        note(f"rapids crossover: benchmarking {size} row(s) x 3 op(s) x {CROSSOVER_REPEATS} repeat(s) on pandas and cuDF")
        pdf = pd.DataFrame({"key": rng_x.randint(0, max(size // 100, 2), size), "a": rng_x.rand(size), "b": rng_x.rand(size)})"""),
    # ------------------------------------------------------------------
    # 10. Acceptance abort armed with the knob off (observed runs
    #     20260803T100405Z and 20260803T211030Z, both full_scientific):
    #     knob() records defaults uncast, so the string default "0" of
    #     ACCEPTANCE_ABORT_ON_HARD_FAIL evaluated truthy and the 11.4 assert
    #     killed every full run with release-tier fails even though the knob
    #     was off. Test runs never tripped it because their release rows come
    #     out deferred/pending, not fail. The default becomes a real bool and
    #     the guard coerces totally so no type accident can arm it again.
    # ------------------------------------------------------------------
    ("4.1",
     'ACCEPTANCE_ABORT_ON_HARD_FAIL = knob("ACCEPTANCE_ABORT_ON_HARD_FAIL", "0", as_bool, source_note="when off (default), release-tier acceptance fails and pending member reviews are recorded and keep the release gate closed, but the notebook continues through packaging so an unfinished human-review lane cannot abort a full technical run; set to 1 only for the final release cut")',
     'ACCEPTANCE_ABORT_ON_HARD_FAIL = knob("ACCEPTANCE_ABORT_ON_HARD_FAIL", False, as_bool, source_note="when off (default), release-tier acceptance fails and pending member reviews are recorded and keep the release gate closed, but the notebook continues through packaging so an unfinished human-review lane cannot abort a full technical run; set to 1 only for the final release cut. The default is a real bool because knob() records defaults uncast: the old string default \\"0\\" evaluated truthy and armed the abort even when the knob was off")'),
    ("11.4",
     '''acceptance_abort_on_hard_fail = globals().get("ACCEPTANCE_ABORT_ON_HARD_FAIL")
if acceptance_abort_on_hard_fail is None:
    acceptance_abort_on_hard_fail = str(os.environ.get("DT_P1_ACCEPTANCE_ABORT_ON_HARD_FAIL", "0")).strip().lower() in ("1", "true", "yes", "on")''',
     '''acceptance_abort_on_hard_fail = globals().get("ACCEPTANCE_ABORT_ON_HARD_FAIL")
if acceptance_abort_on_hard_fail is None:
    acceptance_abort_on_hard_fail = os.environ.get("DT_P1_ACCEPTANCE_ABORT_ON_HARD_FAIL", "0")
# Total coercion, bool or string alike: knob() records defaults uncast, so a string "0" used to arrive here truthy and abort a full run with the knob off. The abort now fires only when explicitly enabled.
acceptance_abort_on_hard_fail = str(acceptance_abort_on_hard_fail).strip().lower() in ("1", "true", "yes", "on")'''),
]

CHECKPOINT_CELL_TEMPLATE = '''# Step-level checkpoint and resume layer. Every expensive pipeline step commits a checkpoint (a JSON state file bound to the frozen config hash plus a pickle of exactly the variables downstream cells consume) into runs/<RUN_ID>/checkpoints/. Re-entering the run with DT_P1_RESUME_RUN_ID skips every step whose checkpoint validates and restores its variables, so a crash or pause never forces recomputing finished work; a parameter change invalidates every checkpoint through the hash. Guarded cells start with %%step_checkpoint <step> <role>; the magic executes the untouched cell body (no line of step code is re-indented) or skips the whole region on a validated hit.
DIR_CKPT = RUN_ROOT / "checkpoints"
DIR_CKPT.mkdir(parents=True, exist_ok=True)

# Step checkpoints bind to STABLE_CONFIG_HASH (section 4: the frozen config minus the run-identity and execution-context knobs, which legitimately differ between a run and its own resume); every scientific knob change still invalidates every checkpoint. The exact text hashed is written beside the checkpoints so a surprising invalidation can be diffed, never guessed at.
STEP_CKPT_HASH = STABLE_CONFIG_HASH

# The run's first-attempt start, persisted so artifact freshness on a resumed run anchors to when the run began, not when the current attempt began; nothing can legitimately predate the run tree's creation.
_run_started_file = DIR_CKPT / "run_started_utc.txt"
if not _run_started_file.exists():
    atomic_write_text(_run_started_file, NOTEBOOK_START_UTC, register=False)
RUN_STARTED_UTC = _run_started_file.read_text().strip()

_ckpt_cfg_file = DIR_CKPT / "step_ckpt_config.yaml"
if _ckpt_cfg_file.exists():
    _ckpt_prev = yaml.safe_load(_ckpt_cfg_file.read_text()) or {}
    _ckpt_now = yaml.safe_load(STABLE_CONFIG_YAML_TEXT)
    _ckpt_drift = sorted(k for k in set(_ckpt_prev) | set(_ckpt_now) if _ckpt_prev.get(k) != _ckpt_now.get(k))
    if _ckpt_drift:
        logger.warning(f"step checkpoints from the previous attempt will not validate: config drifted at {', '.join(_ckpt_drift)}")
atomic_write_text(_ckpt_cfg_file, STABLE_CONFIG_YAML_TEXT, register=False)

# Cross-cell contract, derived by AST analysis in assets/apply_restructure.py: for each step, the names assigned inside its guarded region that later cells read. These are restored from the pickle on a checkpoint hit.
STEP_CKPT_PROVIDES = __PROVIDES__

# Task children whose mlflow_task_start sits outside the guarded region: a checkpoint hit closes the still-open child cleanly instead of leaving it for the next start to fail.
STEP_CKPT_TASK_ENDS = __TASK_ENDS__

_STEP_CKPT_ACTIVE = {}
_STEP_CKPT_T0 = {}

def step_ckpt_path(name):
    """State-file path for one step checkpoint."""
    return DIR_CKPT / f"step_{name}.json"

def step_ckpt_valid(name):
    """Return the parsed state when a step checkpoint exists, matches this run's frozen config (identity knobs excluded), and its variable pickle verifies; else None (execute)."""
    state_file = step_ckpt_path(name)
    if not state_file.exists():
        return None
    try:
        state = json.loads(state_file.read_text())
    except (json.JSONDecodeError, OSError):
        return None
    if state.get("status") != "done" or state.get("param_hash") != STEP_CKPT_HASH:
        return None
    pkl = DIR_CKPT / f"step_{name}.pkl"
    if state.get("provides") and (not pkl.exists() or sha256_file(pkl) != state.get("pickle_sha256")):
        return None
    return state

def step_ckpt_begin(name):
    """Open a guarded region: on a validated checkpoint restore the step's variables, close any task child whose end lives inside the skipped region, advance the pipeline bar, and return True (skip); else arm the region for execution and return False."""
    state = step_ckpt_valid(name)
    if state is None:
        _STEP_CKPT_ACTIVE[name] = False
        _STEP_CKPT_T0[name] = time.time()
        logger.info(f"checkpoint miss for step {name}: executing (state file {'stale or invalid' if step_ckpt_path(name).exists() else 'absent'})")
        return False
    provides = state.get("provides", [])
    if provides:
        with open(DIR_CKPT / f"step_{name}.pkl", "rb") as f:
            get_ipython().user_ns.update(pickle.load(f))
    if MLFLOW_ON and name in STEP_CKPT_TASK_ENDS:
        _active_child = mlflow.active_run()
        if _active_child is not None and _active_child.info.run_id != MLFLOW_PARENT_RUN_ID:
            quiet_mlflow(mlflow.set_tag, "closed_by_checkpoint_resume", name)
            MLFLOW_CHILDREN.append({"task_experiment": f"{MLFLOW_TASK_PREFIX}{STEP_CKPT_TASK_ENDS[name]}", "run_id": _active_child.info.run_id})
            quiet_mlflow(mlflow.end_run)
            quiet_mlflow(mlflow.set_experiment, MLFLOW_EXPERIMENT)
    _STEP_CKPT_ACTIVE[name] = True
    step_done(name, resumed_from_checkpoint=state.get("created_utc", "unknown"))
    logger.info(f"step {name} resumed from checkpoint {state.get('created_utc')}; {len(provides)} variable(s) restored, {state.get('wall_s', '?')}s of work skipped")
    return True

def step_ckpt_commit(name):
    """Close a guarded region after clean execution: pickle the step's downstream-consumed variables and write the state file atomically."""
    provides = STEP_CKPT_PROVIDES.get(name, [])
    ns = get_ipython().user_ns
    missing = [v for v in provides if v not in ns]
    assert not missing, f"step {name} finished without defining {missing}; the checkpoint contract in STEP_CKPT_PROVIDES is stale"
    pkl = DIR_CKPT / f"step_{name}.pkl"
    with open(str(pkl) + ".tmp", "wb") as f:
        pickle.dump({v: ns[v] for v in provides}, f, protocol=pickle.HIGHEST_PROTOCOL)
    os.replace(str(pkl) + ".tmp", pkl)
    state = {"status": "done", "step": name, "run_id": RUN_ID, "param_hash": STEP_CKPT_HASH,
             "created_utc": utc_now(), "provides": provides, "pickle_sha256": sha256_file(pkl),
             "pickle_bytes": pkl.stat().st_size, "wall_s": round(time.time() - _STEP_CKPT_T0.get(name, time.time()), 1)}
    atomic_write_text(step_ckpt_path(name), json.dumps(state, indent=2), register=False)
    logger.info(f"checkpoint committed for step {name}: {len(provides)} variable(s), {state['pickle_bytes']} pickle bytes, {state['wall_s']}s wall")

@register_cell_magic
def step_checkpoint(line, cell):
    """Cell magic guarding one fragment of a checkpointed step region: `%%step_checkpoint <step> <first|middle|last|only>`. The first fragment decides hit or miss for the whole region; the last fragment commits after clean execution. The body runs unmodified in the notebook namespace."""
    parts = line.split()
    name, role = parts[0], (parts[1] if len(parts) > 1 else "only")
    if role in ("first", "only"):
        resumed = step_ckpt_begin(name)
    else:
        resumed = _STEP_CKPT_ACTIVE.get(name, False)
    if resumed:
        print(f"step {name}: resumed from {step_ckpt_path(name).name}; this cell's work was restored, not recomputed")
        return
    exec(compile(cell, f"<step {name}>", "exec"), get_ipython().user_ns)
    if role in ("last", "only"):
        step_ckpt_commit(name)

# Resuming re-enters the same run directory with a fresh kernel, so the on-disk registry rows written by earlier attempts are reloaded here; skipped steps then still satisfy provenance-based deliverable validation. Paths the current attempt has already re-registered (config.yaml, the plan baseline) are skipped: their fresh rows are the truth and deliverable validation resolves each path to its newest row. Fresh runs have no prior rows and load nothing.
_ckpt_registry_restored = 0
if RESUMING and REGISTRY_PATH.exists():
    _seen_rows = {(row.get("path"), row.get("sha256")) for row in ARTIFACT_REGISTRY}
    _current_paths = {row.get("path") for row in ARTIFACT_REGISTRY}
    for _line in REGISTRY_PATH.read_text().splitlines():
        if not _line.strip():
            continue
        _row = json.loads(_line)
        if _row.get("path") in _current_paths:
            continue
        if (_row.get("path"), _row.get("sha256")) not in _seen_rows:
            ARTIFACT_REGISTRY.append(_row)
            _seen_rows.add((_row.get("path"), _row.get("sha256")))
            _ckpt_registry_restored += 1
_existing_ckpts = sorted(p.stem.replace("step_", "") for p in DIR_CKPT.glob("step_*.json"))
print(f"step checkpoint layer ready at {DIR_CKPT}: {len(STEP_CKPT_PROVIDES)} guarded steps, param hash {STEP_CKPT_HASH[:16]}; {len(_existing_ckpts)} prior checkpoint(s) found" + (f" ({', '.join(_existing_ckpts[:8])}{'...' if len(_existing_ckpts) > 8 else ''})" if _existing_ckpts else "") + f"; {_ckpt_registry_restored} registry row(s) restored from earlier attempts")
print("pause and resume: interrupt or let a cell fail at any point, save, then rerun top to bottom with DT_P1_RESUME_RUN_ID=" + RUN_ID + "; every step with a valid checkpoint is skipped and its variables restored")'''


NARRATION_CELL_TEMPLATE = '''# Live narration layer: the run log already tells the whole story, so mirror it into the executing cell (LIVE_ECHO), print a start banner and a finish line for every cell, and keep a per-cell heartbeat that reports elapsed time, telemetry phase, log traffic, and the newest log line whenever output goes quiet for HEARTBEAT_S. Nothing in this notebook may run silently: every process announces what it is about to do, what it is doing, and what it did.
_ECHO_NOISE_RE = re.compile(ECHO_NOISE_REGEX) if ECHO_NOISE_REGEX else None
_NARR = {"cell_t0": time.time(), "cell_label": "", "last_emit_t": time.time(), "suppressed": 0, "last_record": "", "records_since_beat": 0, "stop": None}

class _EchoHandler(logging.Handler):
    """Mirror run-log records into the executing cell's stdout; lines matching ECHO_NOISE_REGEX are counted for the heartbeat instead of printed, and every record feeds the heartbeat's last-log field."""
    def emit(self, record):
        msg = record.getMessage()
        _NARR["last_record"] = msg[:157] + "..." if len(msg) > 160 else msg
        _NARR["records_since_beat"] += 1
        if _ECHO_NOISE_RE is not None and _ECHO_NOISE_RE.search(msg):
            _NARR["suppressed"] += 1
            return
        _NARR["last_emit_t"] = time.time()
        print(f"[{dt.datetime.now().strftime('%H:%M:%S')}] {record.levelname.lower()}: {msg}", flush=True)

for _h in list(logger.handlers):
    if getattr(_h, "name", "") == "dt_p1_echo":
        logger.removeHandler(_h)
if LIVE_ECHO:
    _echo_handler = _EchoHandler(level=logging.INFO)
    _echo_handler.name = "dt_p1_echo"
    logger.addHandler(_echo_handler)

def _fmt_span(seconds):
    """Compact wall-time formatter for banners and heartbeats."""
    seconds = int(seconds)
    if seconds >= 3600:
        return f"{seconds // 3600}h{(seconds % 3600) // 60:02d}m{seconds % 60:02d}s"
    if seconds >= 60:
        return f"{seconds // 60}m{seconds % 60:02d}s"
    return f"{seconds}s"

def note(msg):
    """Narrate one event: the message lands in the run log and, through the echo handler, in the executing cell's output (or prints directly when the echo is off)."""
    logger.info(msg)
    if not LIVE_ECHO:
        print(msg, flush=True)

def _cell_label(raw):
    """Banner label for a cell: the checkpoint step for guarded cells (plus its first comment), else the first comment line, else the first code line."""
    lines = [l for l in (raw or "").splitlines() if l.strip()]
    if not lines:
        return "empty cell"
    if lines[0].startswith("%%step_checkpoint"):
        parts = lines[0].split()
        rest = next((l.lstrip("# ").strip() for l in lines[1:] if l.lstrip().startswith("#")), "")
        return f"checkpointed step {parts[1] if len(parts) > 1 else '?'}" + (f": {rest[:110]}" if rest else "")
    return lines[0].lstrip("# ").strip()[:130]

def _heartbeat(stop, label, t0):
    """Per-cell liveness thread: whenever the cell output has been quiet for HEARTBEAT_S, print elapsed time, telemetry phase, log traffic since the last beat, suppressed-noise count, and the newest log line."""
    while not stop.wait(min(max(HEARTBEAT_S, 1.0), 5.0)):
        if time.time() - _NARR["last_emit_t"] < HEARTBEAT_S:
            continue
        n_new, _NARR["records_since_beat"] = _NARR["records_since_beat"], 0
        supp, _NARR["suppressed"] = _NARR["suppressed"], 0
        noise = f"; {supp} noisy container line(s) suppressed (verbatim in the log file)" if supp else ""
        tail = f"; last log: {_NARR['last_record']}" if _NARR["last_record"] else ""
        print(f"[{dt.datetime.now().strftime('%H:%M:%S')}] .. still running: {label} | elapsed {_fmt_span(time.time() - t0)} | phase {TEL.phase} | {n_new} log record(s) since last beat{noise}{tail}", flush=True)
        _NARR["last_emit_t"] = time.time()

def _pre_run_cell(info):
    """Before every cell: announce what is about to run and start this cell's heartbeat (the thread is created inside the cell's execution so its output routes to the right cell)."""
    _NARR["cell_t0"] = time.time()
    _NARR["cell_label"] = _cell_label(getattr(info, "raw_cell", ""))
    _NARR["last_emit_t"] = time.time()
    print(f"[{dt.datetime.now().strftime('%H:%M:%S')}] >> {_NARR['cell_label']}", flush=True)
    _NARR["stop"] = threading.Event()
    threading.Thread(target=_heartbeat, args=(_NARR["stop"], _NARR["cell_label"], _NARR["cell_t0"]), daemon=True).start()

def _post_run_cell(result):
    """After every cell: stop the heartbeat and report elapsed wall time and success or the exception type, loudly."""
    if _NARR["stop"] is not None:
        _NARR["stop"].set()
    err = getattr(result, "error_in_exec", None) or getattr(result, "error_before_exec", None)
    status = "done" if err is None else f"FAILED {type(err).__name__}: {str(err)[:150]}"
    print(f"[{dt.datetime.now().strftime('%H:%M:%S')}] << {status} in {_fmt_span(time.time() - _NARR['cell_t0'])}", flush=True)

_ip_narr = get_ipython()
for _ev_name, _ev_fn in (("pre_run_cell", _pre_run_cell), ("post_run_cell", _post_run_cell)):
    for _cb in list(_ip_narr.events.callbacks.get(_ev_name, [])):
        if getattr(_cb, "__name__", "") == _ev_fn.__name__:
            _ip_narr.events.unregister(_ev_name, _cb)
    _ip_narr.events.register(_ev_name, _ev_fn)
print(f"live narration ready: log echo {'on' if LIVE_ECHO else 'off'}, heartbeat after {HEARTBEAT_S:.0f}s of quiet, start/finish banners on every cell; long steps report before, during, and after in their own output, and the run log at {LOG_PATH} keeps the complete record")'''


# ---------------------------------------------------------------------------
# Analysis helpers
# ---------------------------------------------------------------------------
BUILTINS = set(dir(builtins)) | {"get_ipython", "display", "__name__", "__file__"}


def top_level_assigned(src):
    """Names bound by top-level statements, in order of first binding."""
    names, seen = [], set()

    def add(name):
        if name not in seen:
            seen.add(name)
            names.append(name)

    def targets(node):
        if isinstance(node, ast.Name):
            add(node.id)
        elif isinstance(node, (ast.Tuple, ast.List)):
            for elt in node.elts:
                targets(elt)
        elif isinstance(node, ast.Starred):
            targets(node.value)

    tree = ast.parse(src)
    for stmt in tree.body:
        if isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            add(stmt.name)
        elif isinstance(stmt, ast.Assign):
            for t in stmt.targets:
                targets(t)
        elif isinstance(stmt, (ast.AnnAssign, ast.AugAssign)):
            targets(stmt.target)
        elif isinstance(stmt, (ast.For, ast.AsyncFor)):
            targets(stmt.target)
            for sub in stmt.body:
                for name in stmt_assigned(sub):
                    add(name)
        elif isinstance(stmt, (ast.If, ast.While, ast.Try, ast.With)):
            for name in stmt_assigned(stmt):
                add(name)
        elif isinstance(stmt, (ast.Import, ast.ImportFrom)):
            for alias in stmt.names:
                add((alias.asname or alias.name).split(".")[0])
        for node in ast.walk(stmt):
            if isinstance(node, ast.NamedExpr) and isinstance(node.target, ast.Name):
                add(node.target.id)
    return names


def stmt_assigned(stmt):
    """Recursively collect names stored anywhere inside one statement (excluding nested function/class bodies, whose bindings are local)."""
    out = []
    for node in ast.walk(stmt):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)) and node is not stmt:
            continue
        if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Store):
            out.append(node.id)
        elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            out.append(node.name)
    return out


def node_loads(node):
    """Names read by one statement or expression, excluding nested function and lambda bodies (their reads resolve at call time and are handled through symtable) and excluding comprehension-scope targets."""
    loads, comp_targets = set(), set()

    def walk(n):
        if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda)):
            return
        if isinstance(n, ast.comprehension):
            for t in ast.walk(n.target):
                if isinstance(t, ast.Name):
                    comp_targets.add(t.id)
        if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Load):
            loads.add(n.id)
        for child in ast.iter_child_nodes(n):
            walk(child)

    walk(node)
    return loads - comp_targets


def free_names(src):
    """Free variables of a cell: names read before being bound, tracked through control flow at top level (function and class bodies resolved through symtable so locals never count)."""
    import symtable

    tree = ast.parse(src)
    bound, free = set(), set()

    def note_loads(node):
        free.update(n for n in node_loads(node) if n not in bound and n not in BUILTINS)

    def seq(stmts):
        for stmt in stmts:
            if isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                for dec in stmt.decorator_list:
                    note_loads(dec)
                bound.add(stmt.name)
            elif isinstance(stmt, (ast.Import, ast.ImportFrom)):
                for alias in stmt.names:
                    bound.add((alias.asname or alias.name).split(".")[0])
            elif isinstance(stmt, (ast.For, ast.AsyncFor)):
                note_loads(stmt.iter)
                bound.update(n.id for n in ast.walk(stmt.target) if isinstance(n, ast.Name))
                seq(stmt.body)
                seq(stmt.orelse)
            elif isinstance(stmt, (ast.While, ast.If)):
                note_loads(stmt.test)
                seq(stmt.body)
                seq(stmt.orelse)
            elif isinstance(stmt, (ast.With, ast.AsyncWith)):
                for item in stmt.items:
                    note_loads(item.context_expr)
                    if item.optional_vars is not None:
                        bound.update(n.id for n in ast.walk(item.optional_vars) if isinstance(n, ast.Name))
                seq(stmt.body)
            elif isinstance(stmt, ast.Try):
                seq(stmt.body)
                for handler in stmt.handlers:
                    if handler.name:
                        bound.add(handler.name)
                    seq(handler.body)
                seq(stmt.orelse)
                seq(stmt.finalbody)
            else:
                note_loads(stmt)
                bound.update(stmt_assigned(stmt))

    seq(tree.body)

    # Names read inside function or class bodies resolve against the notebook
    # namespace at call time; symtable knows exactly which are global reads.
    # Names the cell itself assigns at module scope are bound before any call
    # of its own functions, so they never depend on an earlier cell.
    module_assigned = set(top_level_assigned(src))

    def scopes(table):
        for child in table.get_children():
            if child.get_type() in ("function", "class"):
                for sym in child.get_symbols():
                    # Only global reads resolve against the notebook namespace.
                    # Free symbols are closure variables bound in an enclosing
                    # function or comprehension scope (e.g. an outer listcomp
                    # target read inside a nested any(...) generator), so they
                    # can never be a cross-cell dependency; counting them put
                    # a USD Prim loop variable into a checkpoint pickle once.
                    if sym.is_global() and sym.is_referenced() and not sym.is_assigned():
                        name = sym.get_name()
                        if name not in BUILTINS and name not in module_assigned:
                            free.add(name)
            scopes(child)

    scopes(symtable.symtable(src, "<cell>", "exec"))
    return free


def has_output(src):
    """Heuristic: does this fragment already produce visible output."""
    markers = ("print(", "display(", "plt.show()", ".show()", "PBAR.", "step_done(", "step_ckpt")
    return any(m in src for m in markers)


def auto_print(src, num, title):
    """Generate a logic-neutral end-of-fragment summary print."""
    try:
        tree = ast.parse(src)
    except SyntaxError:
        return f'print("{num} {title}: fragment loaded")'
    scalarish, funcs = [], []
    for stmt in tree.body:
        if isinstance(stmt, ast.Assign) and len(stmt.targets) == 1 and isinstance(stmt.targets[0], ast.Name):
            name = stmt.targets[0].id
            if not name.startswith("_"):
                scalarish.append(name)
        elif isinstance(stmt, (ast.FunctionDef, ast.ClassDef)):
            funcs.append(stmt.name)
    picks = [n for n in scalarish if not n.startswith("_")][:4]
    if picks:
        joined = ", ".join(picks)
        return (f'print("{num} {title}: " + ", ".join(f"{{_n}}={{str(globals()[_n])[:60]}}" '
                f'for _n in {picks!r}) + " (and {max(len(scalarish) - len(picks), 0)} more binding(s))")')
    if funcs:
        return f'print("{num} {title}: defined {", ".join(funcs[:6])}")'
    return f'print("{num} {title}: fragment executed")'


# ---------------------------------------------------------------------------
# Build
# ---------------------------------------------------------------------------

def build(nb, analyze_only):
    cells = nb.cells
    assert len(cells) == 72, f"expected 72 cells, found {len(cells)}; refusing to run against a drifted notebook"

    # --- 1. cut fragments -------------------------------------------------
    frag_records = []  # (orig_idx, frag_dict, src)
    for idx, cell in enumerate(cells):
        if cell.cell_type != "code":
            continue
        assert idx in SPLITS, f"code cell {idx} missing from the split map"
        lines = cell.source.splitlines()
        frags = SPLITS[idx]
        if frags[-1]["end"] is None:
            frags[-1]["end"] = len(lines)
        if frags[-1]["end"] < len(lines) and all(not l.strip() for l in lines[frags[-1]["end"]:]):
            frags[-1]["end"] = len(lines)
        assert frags[0]["start"] == 1 and frags[-1]["end"] == len(lines), \
            f"cell {idx}: fragments do not span 1..{len(lines)} ({frags[0]['start']}..{frags[-1]['end']})"
        for a, b in zip(frags, frags[1:]):
            assert b["start"] == a["end"] + 1, f"cell {idx}: gap between fragments {a['num']} and {b['num']}"
        joined = []
        for frag in frags:
            src = "\n".join(lines[frag["start"] - 1: frag["end"]])
            joined.append(src)
            frag_records.append((idx, frag, src))
        assert "\n".join(joined) == "\n".join(lines), f"cell {idx}: fragment reassembly is not byte-identical"

    # --- 2. targeted edits -------------------------------------------------
    frag_by_num = {frag["num"]: i for i, (_, frag, _) in enumerate(frag_records)}
    for num, old, new in TARGETED_EDITS:
        if num == "*":
            hits = [i for i, (_, _, src) in enumerate(frag_records) if old in src]
            assert len(hits) == 1, f"global targeted edit anchor matched {len(hits)} fragments: {old[:80]!r}"
            i = hits[0]
        else:
            i = frag_by_num[num]
        idx, frag, src = frag_records[i]
        assert old in src, f"targeted edit anchor not found in fragment {num}: {old[:80]!r}"
        assert src.count(old) == 1, f"targeted edit anchor not unique in fragment {num}"
        frag_records[i] = (idx, frag, src.replace(old, new))

    # --- 3. parse check + strip boundary blanks ---------------------------
    cleaned = []
    for idx, frag, src in frag_records:
        stripped = src.strip("\n")
        try:
            ast.parse(stripped)
        except SyntaxError as exc:
            raise SystemExit(f"fragment {frag['num']} (cell {idx}, lines {frag['start']}-{frag['end']}) does not parse: {exc}")
        cleaned.append((idx, frag, stripped))
    frag_records = cleaned

    # --- 4. checkpoint provides analysis ----------------------------------
    regions = {}  # step -> list of positions in frag_records
    for pos, (idx, frag, src) in enumerate(frag_records):
        if frag["guard"]:
            regions.setdefault(frag["guard"], []).append(pos)
    for step, positions in regions.items():
        assert positions == list(range(positions[0], positions[-1] + 1)), f"guard region {step} is not contiguous"
        roles = [frag_records[p][1]["role"] for p in positions]
        if len(positions) == 1:
            assert roles == ["only"], f"guard region {step}: single fragment must have role 'only'"
        else:
            assert roles[0] == "first" and roles[-1] == "last" and all(r == "middle" for r in roles[1:-1]), \
                f"guard region {step}: bad roles {roles}"

    provides = {}
    problems = []
    for step, positions in sorted(regions.items(), key=lambda kv: kv[1][0]):
        assigned = []
        for p in positions:
            for name in top_level_assigned(frag_records[p][2]):
                if name not in assigned:
                    assigned.append(name)
        later_free = set()
        for p in range(positions[-1] + 1, len(frag_records)):
            later_free |= free_names(frag_records[p][2])
        wanted = [n for n in assigned if n in later_free and not n.startswith("_")]
        funcs_in_region = set()
        for p in positions:
            tree = ast.parse(frag_records[p][2])
            for stmt in tree.body:
                if isinstance(stmt, (ast.FunctionDef, ast.ClassDef)):
                    funcs_in_region.add(stmt.name)
        func_leaks = [n for n in wanted if n in funcs_in_region]
        if func_leaks:
            problems.append(f"step {step}: functions defined in the guarded region are used later and cannot be pickled: {func_leaks}")
        blocked = [n for n in wanted if n in PROVIDES_BLOCKLIST_SAFE]
        if blocked and analyze_only:
            print(f"note: step {step}: dropping figure/axes temporaries from provides: {blocked}")
        provides[step] = [n for n in wanted if n not in PROVIDES_BLOCKLIST_SAFE]

    if analyze_only:
        print("=== guard regions and provides ===")
        for step in provides:
            print(f"{step:20s} ({len(provides[step]):3d}): {', '.join(provides[step])}")
        if problems:
            print("\n=== PROBLEMS ===")
            for p in problems:
                print("  " + p)
    if problems:
        raise SystemExit("provides analysis found problems; fix boundaries before applying")

    # --- 5. assemble final cell list ---------------------------------------
    def md_cell(source):
        return nbformat.v4.new_markdown_cell(source)

    def code_cell(source):
        c = nbformat.v4.new_code_cell(source)
        return c

    def anchor_id(num):
        return "sec" + num.replace(".", "-")

    def heading_cell(num, title):
        level = "#" * (num.count(".") + 1)
        return md_cell(f'<a id="{anchor_id(num)}"></a>\n{level} {num} {title}')

    ckpt_src = CHECKPOINT_CELL_TEMPLATE.replace(
        "__PROVIDES__", json.dumps(provides, indent=4)).replace(
        "__TASK_ENDS__", json.dumps(STEP_TASK_ENDS))
    ast.parse(ckpt_src)
    ast.parse(NARRATION_CELL_TEMPLATE)

    final = []
    frag_iter = {}
    for pos, (idx, frag, src) in enumerate(frag_records):
        frag_iter.setdefault(idx, []).append((frag, src))

    for idx, cell in enumerate(cells):
        if cell.cell_type != "code":
            new_md = copy.deepcopy(cell)
            if idx in MD_ANCHOR_ADD and "<a id=" not in new_md.source:
                new_md.source = f'<a id="{MD_ANCHOR_ADD[idx]}"></a>\n' + new_md.source
            if idx == 71:
                assert "## 14.1 Feeds Into Week 3" in new_md.source
                new_md.source = new_md.source.replace("## 14.1 Feeds Into Week 3",
                                                      '<a id="sec14-4"></a>\n## 14.4 Feeds Into Week 3')
            final.append(new_md)
            continue
        for num, title in NEW_H2_BEFORE.get(idx, []):
            final.append(md_cell(f'<a id="{anchor_id(num)}"></a>\n## {num} {title}'))
        for frag, src in frag_iter[idx]:
            final.append(heading_cell(frag["num"], frag["title"]))
            body = src
            if not has_output(body):
                body = body + "\n" + auto_print(body, frag["num"], frag["title"])
            if frag["guard"]:
                body = f"%%step_checkpoint {frag['guard']} {frag['role']}\n" + body
            final.append(code_cell(body))
        if idx == 7:
            final.append(heading_cell("5.7", "Step Checkpoint & Resume Layer"))
            final.append(code_cell(ckpt_src))
            final.append(heading_cell("5.8", "Live Narration & Cell Banners"))
            final.append(code_cell(NARRATION_CELL_TEMPLATE))

    # --- 6. TOC rebuild -----------------------------------------------------
    toc_lines = []
    for cell in final:
        if cell.cell_type != "markdown":
            continue
        lines = cell.source.splitlines()
        anchor = None
        for ln in lines:
            if ln.startswith("<a id="):
                anchor = ln.split('"')[1]
            elif ln.startswith("#") and anchor:
                level = len(ln) - len(ln.lstrip("#"))
                text = ln.lstrip("#").strip()
                if level <= 3:
                    toc_lines.append("  " * (level - 1) + f"- [{text}](#{anchor})")
                anchor = None
    cell0 = final[0]
    src0 = cell0.source
    head, _, _tail = src0.partition("# 2. Contents")
    assert head and "# 2. Contents" in src0, "cell 0 lost its Contents heading"
    cell0.source = head + "# 2. Contents\n\n" + "\n".join(toc_lines)

    # --- 7. final verification ---------------------------------------------
    oversized = []
    for cell in final:
        if cell.cell_type != "code":
            continue
        body = cell.source
        if body.startswith("%%step_checkpoint"):
            body = body.split("\n", 1)[1]
        ast.parse(body)
        n = len(cell.source.splitlines())
        first = body.splitlines()[0][:60]
        if n > 160:
            oversized.append((n, first))
    nb_out = copy.deepcopy(nb)
    nb_out.cells = final
    nbformat.validate(nb_out)

    n_code = sum(1 for c in final if c.cell_type == "code")
    n_md = len(final) - n_code
    print(f"\nfinal notebook: {len(final)} cells ({n_code} code, {n_md} markdown); "
          f"{len(regions)} checkpointed steps; TOC entries: {len(toc_lines)}")
    big = sorted(oversized, reverse=True)
    for n, first in big:
        print(f"  cell over 160 lines ({n}): {first}")
    return nb_out


def main():
    ap = argparse.ArgumentParser()
    mode = ap.add_mutually_exclusive_group(required=True)
    mode.add_argument("--analyze", action="store_true")
    mode.add_argument("--apply", action="store_true")
    ap.add_argument("--source", type=Path, default=None,
                    help="read this 72-cell notebook instead of the live one (staging builds)")
    ap.add_argument("--out", type=Path, default=None,
                    help="write the result here instead of the live notebook (staging builds)")
    args = ap.parse_args()

    backups = sorted(P1_ROOT.glob(BACKUP_GLOB))
    assert backups, "no pre-restructure backup found in backup/; refusing to modify the notebook"
    nb = nbformat.read(args.source or NB_PATH, as_version=4)
    nb_out = build(nb, analyze_only=args.analyze)
    if args.apply:
        out_path = args.out or NB_PATH
        nbformat.write(nb_out, out_path)
        print(f"wrote restructured notebook to {out_path}")
    else:
        print("analyze mode: no file written")


if __name__ == "__main__":
    main()
