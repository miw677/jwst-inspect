# Contributing To The Digital Twin Package

We develop in personal clones, execute in private scratch attempts, review through GitTemu, and publish only sealed records and read-only source generations.

## Contents

- [1. Where Work Happens](#1-where-work-happens)
- [2. Branches And Requests](#2-branches-and-requests)
- [3. Execution And Records](#3-execution-and-records)
- [4. What Git Carries](#4-what-git-carries)
- [5. Frozen Paths](#5-frozen-paths)

## 1. Where Work Happens

- **Clone:** `~/jwst_inspect` cloned from the personal GitTemu fork, never from the shared tree.
- **Read-only source:** `/data/groups/digital_twin` is the published generation of canonical `main`, materialized at the group root. Nobody edits or runs from it; `SOURCE_GENERATION.json` names the commit it reflects.
- **Execution:** private roots under `/data/scratch2/<account>/digital_twin/` (`JWST_SCRATCH_ROOT`, default `/data/scratch2`); attempts allocated before 2026-10-30 stay readable under `/data/scratch/<account>/digital_twin/`, which is nearly full and takes no new attempts. Every attempt allocates a new unique directory and fails if it exists.

## 2. Branches And Requests

- **Branch name:** `<username>/<topic>`.
- **Request:** open a pull request against canonical `main` in `jwst-inspect/jwst_inspect`. Direct pushes to `main` and to `import/**` are rejected by the forge.
- **Review:** one approval from a reviewer other than the author, dismissed automatically when new commits arrive.
- **Context:** every request names its study, experiment, attempt, evidence paths, and any closed agent-log receipt.
- **Tests in CI:** a request that changes this package runs the whole `tests/` suite in `gitemu-ci/gates` as a CI account that reads published assets but not the group records or other teams' trees. A test that reads such a path, directly or through a published file that cites one, marks itself with `readable.needs_records` or `readable.needs(<path>)` from `tests/readable.py`, so it skips there with the path named and still runs in member checkouts.

## 3. Execution And Records

- **Attempts:** write only under the allocated private root, record explicit inputs and protocol revision, and heartbeat long work.
- **Records:** terminal attempts move to `records/runs/<study_id>/<attempt_id>/` and are sealed with a complete manifest.
- **Milestones:** closures under `records/milestones/` are never edited; a correction is a new addendum.

## 4. What Git Carries

- **Yes:** methods, authored configuration, small contracts, analysis recipes, protocols, documentation, generated navigation indexes, and the executed-notebook proof sets under `docs/notebooks/` (executed `.ipynb` plus its HTML and PDF exports plus the manifest, committed together per the executed-notebook proof rule).
- **No:** run outputs outside the proof sets, caches, checkpoints, datasets, renders, secrets, or anything else a job wrote. An HTML or PDF export without its executed `.ipynb` in the same set is refused in review.
- **Never a private folder or a symlink:** every file a request adds or changes is published, so it must name no member's home or scratch folder and must not be a symlink. `gitemu-ci/gates` and the canonical pre-receive gate refuse the request otherwise, PDF text included. Cite a run by its sealed record under `records/runs/`, write `${DT_PRIVATE_SCRATCH}` or `${HOME}` where a path must be shown, and collect proof sets with `tools/collect_notebook_exports.py`, which tokenizes the notebook and HTML and exports the PDF again from that notebook. `tools/portable_published.py` applies the same rules to evidence already tracked: proof sets keep each file's earlier digest as `source_sha256`, a sealed attempt root becomes its record path, and code, configs and binaries are listed for a person to fix. An LFS file is judged by the content the forge's LFS store holds for it.

## 5. Frozen Paths

- **Historical M2:** `archive/m2_weeks_01_06/` carries the exact-byte weeks 1 to 6 source pinned by `research/freeze_m2.csv`; the execution record lives at `records/milestones/m2_weeks_01_06/execution/`. Changes to a frozen path require an administrator review and a decision entry.
- **Archive:** `archive/pre_m2/` and `archive/m2_weeks_01_06/` are tracked history and are not imported by new code.
