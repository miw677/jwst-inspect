# Fault Pack v2 Walkthrough Protocol

## Contents

- [1. Question](#1-question)
- [2. Inputs](#2-inputs)
- [3. Stage Card](#3-stage-card)
- [4. Checks](#4-checks)
- [5. Acceptance](#5-acceptance)
- [6. Evidence](#6-evidence)

## 1. Question

Can one notebook show the whole of fault pack v2, from the pinned JWST v2 scene to the anomaly scene with every gated damage built in, with every number read from the stage that produced it and no stage rerun? It serves G1-24 and the anomaly-scene hand-off, and it is the entry point of the CP6 review.

## 2. Inputs

- **Pipeline:** `config/fault_pack_v2/pipeline.yaml`, transcribed from the plan's dependency graph: stage ids, titles, owners, checkpoints, upstream stages, the start scene pin with its healthy views, and the end scene.
- **Stage cards:** one file per stage under `config/fault_pack_v2/stages/`, written by the lane that owns the stage, so lanes keep disjoint files.
- **Preview manifests:** one file per preview under `config/fault_pack_v2/previews/`, listing the damage results a preview builds onto the scene and the families it leaves out with the reason.
- **Decision log:** the group's `decisions.md`, read for every decision a card cites.

## 3. Stage Card

- **Required keys:** `schema` (fault-pack-v2-stage-card-v1), `stage` (matching the file name), `task_card`, `owner`, `checkpoint` (id and decision ids), `notebook`, `sbatch`, `target_knob`, `approval`, and `runs`.
- **Approval:** `state` is one of `approved`, `held`, `test_only`, `pending`, `not_applicable` or `stopped`, with the `decisions` that set it (possibly empty), a `note`, and optionally `detail`, the lane's finer wording; the walkthrough colours and tabulates each stage by this state alone, and a stage without a card shows as having no card.
- **Runs:** per target, a list of runs, each with `attempt`, `role` and optionally `primary`, `notebook` (when the run came from a different notebook than the card's), `proof_set`, `sealed_record`, `job` (scheduler job id or ids), `cost`, `note` and `digests` (artifact path inside the run to sha256).
- **Cost:** optional `cost` on the card, overridable per run, naming the run's cost table `file` (default `outputs/tables/gpu_cost.csv`), the wall-second `columns` summed (default `elapsed_s`), and `per`, the columns naming one launch when a launch's wall time repeats on each of its rows (default none). A run whose table is absent or lacks the columns is costed from the scheduler's elapsed time for its jobs (the run's `job`, else `job` in its run summary, else its `logs/slurm-<job>` file names), and every row records which source it used.
- **Optional keys:** `gates` and `summary` (paths inside the run), `figure`, `gaps`, `headline` (JSON key paths or CSV columns with a row filter), `note`, and for the anomaly scenes `renders` (matched healthy and damaged views).

## 4. Checks

- **Start:** the pinned version's manifest digest against its publication record, and each healthy view against the manifest.
- **Links:** every run's attempt or sealed record exists, its executed notebook and proof set are present, and every recorded digest matches the file now.
- **Decisions:** every decision a card cites is in the log.
- **Values:** gate counts and headline numbers are read from each stage's own tables; this notebook types no result.
- **End:** healthy and damaged renders of the same view are differenced on the GPU once the anomaly scenes are carded.

## 5. Acceptance

- **Both modes:** no digest mismatch, no missing run root, no cited decision missing from the log, and the start scene verifies.
- **Full mode:** every pipeline stage carries a card and every primary run names a sealed record; test mode reports these without gating, so it serves as the progress view while lanes run.

## 6. Evidence

- **Tables:** `checkpoint_timeline.csv`, `links.csv`, `digests.csv`, `progress.csv`, `headlines.csv`, `stage_cost.csv`, `gates.csv`, `walkthrough_index.csv` and `reproduction_recipe_<target>.csv`.
- **Figures:** `flow.png` and `compute_usage.png` with sidecars, and the end views once they exist.
- **Proof:** the executed notebook, HTML and PDF from the run inside its allocation.
