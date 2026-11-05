# Digital Twin Reviewer Entrance

This is the Group 1 reading path for the locked Weeks 1 through 6 record and for the research work that follows it. The root of this tree is the published source; `README.md` explains the layout and the GitTemu workflow.

## Contents

- [1. Read](#1-read)
- [2. Verify](#2-verify)
- [3. Replay](#3-replay)
- [4. Continue](#4-continue)
- [5. Find History](#5-find-history)
- [6. Known Limits](#6-known-limits)

## 1. Read

- **Finding:** `archive/m2_weeks_01_06/docs/group_1_status_report_2026-09-05_post_remediation.md` is the M2 status audit.
- **Frozen source:** `archive/m2_weeks_01_06/notebooks/week_01.py` through `week_06.py` with their configs, plans, and submit scripts, pinned by `research/freeze_m2.csv`.
- **Executed weeks:** `records/milestones/m2_weeks_01_06/execution/notebooks/` holds the executed notebooks beside the historical sources.
- **Release:** the current targets are `/data/shared/assets/digital_twin/jwst_inspect_scene/versions/v2/` and `/data/shared/assets/digital_twin/roman_inspect_scene/versions/v3/`; cite the pinned version path and its `PUBLICATION_MANIFEST.csv` digest, and find every current deliverable in `/data/shared/assets/CURRENT.csv`.
- **Guide:** `docs/guides/v2/README.md` is the executable reader's guide (hierarchy, mission physics, target adapter, anomalies and sensors, sources and releases); its walkthrough notebook `notebooks/experiments/reuse_reproduction/guide_walkthrough_v2.py` runs every command it gives.
- **Reuse proof:** `records/milestones/m3_target_reuse/execution/RECORD.md` is the M3 record: the same chain rebuilt the Roman telescope from raw data, the `target_swap_benchmark` scored both builds against their references, and `/data/shared/assets/digital_twin/target_swap_benchmark_20260909/figures/visual_pairs.png` shows reference, rebuild, and delta for both targets. The side-by-side stages at `/data/shared/assets/jwst_side_by_side_v1/` and `/data/shared/assets/digital_twin/roman_side_by_side_v1/` open in Isaac Sim with the delivered model and the rebuild in one frame.
- **Criteria:** `records/milestones/m2_weeks_01_06/closure_001/manifests/input/chain.json` names the selected runs. The post-remediation audit maps each due criterion to those artifacts.
- **Closure:** `records/milestones/m2_weeks_01_06/closure_001/` is the sealed exact-byte record. Read its README and `seal.json` for preservation and replay states.

## 2. Verify

- **Seal:** `records/milestones/m2_weeks_01_06/closure_001/seal.json` records the closure manifest digest; addenda under `closure_001_addenda/` supersede its pending states without rewriting it.
- **Install:** `records/stewardship/m2_closure_001_install.json` records how this closure was installed; the relocation addendum records where the execution record moved.
- **Catalog:** `records/catalog/` is the generated index of retained records, week navigation, and in-place archive marks.
- **Source generation:** `SOURCE_GENERATION.json` at this root names the canonical commit and manifest digest this tree materializes; the tag `g1-m2-v1.1` marks the M2 post-execution attestation.

## 3. Replay

Replay is a private scratch run of the sealed historical source. It must not write the milestone execution record, the frozen source, or the published scene.

- **Preparer:** `tools/closure/prepare_m2_replay.py`
- **Batch:** `sbatch/replay_m2.sbatch`
- **Rule:** Use an unused destination under `/data/scratch2/<account>/digital_twin/replays/m2/`. Never reuse a failed root.
- **State:** `records/milestones/m2_weeks_01_06/closure_001_addenda/safe_replay_001/safe_replay.json` records the proven private replay; `clean_clone_reproduction_001/` records the proven clean-clone reproduction.

## 4. Continue

Future work is owned by studies, not by week folders, and is scoped by the active plan.

- **Plan:** `plans/active/group1_digital_twin_project_plan.md` is the Group 1 north star: task cards G1-01 to G1-30 with owners, acceptance bars, and the dated gates through the December 10, 2026 release. Progress is reported against those cards in `docs/reports/weekly_status/`, one frozen report per date.
- **Studies:** scene reconstruction, materials and radiometry, lighting and epochs, semantics zones and anomalies, inspector physics, render fidelity regression, and reuse reproduction, all under `research/studies/`. The weeks 1 to 6 method lives on as their registered experiments: seven chained stage notebooks under `notebooks/experiments/` plus the `target_build_v1` chain, runnable end to end for any target with a config layer via `sbatch/run_pipeline.sbatch` (guide: `docs/guides/run_pipeline.md`). Milestone M3 proved that reuse on the Roman telescope; `research/timeline/milestones/m3.md` points at its record.
- **Proof:** a run counts only as its executed notebook. Every entrypoint ends a green full-mode run by executing the built `.ipynb` end to end and exporting HTML and PDF from it, and `tools/collect_notebook_exports.py` lands the `ipynb + html + pdf` triplet with its manifest under `docs/notebooks/`; an HTML without its executed notebook is invalid evidence.
- **Week 7:** `archive/m2_weeks_01_06/notebooks/week_07.py` and its config remain an abandoned scaffold. Do not treat them as the next baseline.
- **Authoring:** `git-temu login` and `git-temu clone` set up `~/jwst_inspect` from your personal fork. Branch as `<username>/<topic>`, push, and `git-temu pr`. Merges need a non-author approval and a green `gitemu-ci/gates` status; the forge refuses direct pushes to `main` and a pre-receive gate refuses frozen drift and generated content. Full guide: `README.md` section 5 and `/data/shared/admin/gittemu/git-temu_readme.md`.
- **Attempts:** `tools/allocate_attempt.py` allocates a unique private root under your scratch before any write and refuses shared, retained, release, and milestone paths.
- **Protocols:** `research/studies/<study>/protocols/` holds the restart protocols; `research/timeline/weeks/week_07.md` carries the narrative.

## 5. Find History

- **Decisions:** `decisions.md` is the only scope decision log; the M2-era snapshot is `archive/m2_weeks_01_06/decisions.md`.
- **Logs:** `agent_logs/` holds session evidence.
- **Execution record:** `records/milestones/m2_weeks_01_06/execution/` holds the runs, ledger, historical interface, and the superseded Phase 1 tree under `old/`.
- **Archive registry:** `records/archive/catalog.csv` records movement and archived-in-place marks. Unused bytes are not deleted.

## 6. Known Limits

- **Second reviewer:** merges to canonical `main` still rely on an administrator force-merge until a second human maintainer account is enabled; every such merge is in the audit journal.
- **Safe replay:** proven once at the operating point recorded in the safe-replay addendum. Earlier private attempts are retained under `/data/scratch/<account>/digital_twin/replays/m2/` as evidence and never reused.
- **Portable reproduction:** proven from a clean clone on this workstation per `records/milestones/m2_weeks_01_06/closure_001_addenda/clean_clone_reproduction_001/clean_clone_reproduction.json`. Byte identity of path-traced pixels is not claimed; the audit gates are the acceptance instrument.
- **Custody:** `records/milestones/m2_weeks_01_06/closure_001_addenda/custody_001/custody.json` supersedes the seal's staged preservation state; the seal file itself is never rewritten.
