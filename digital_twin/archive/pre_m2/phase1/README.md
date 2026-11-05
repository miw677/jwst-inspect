# Digital Twin Phase 1 Weeks 1 and 2

This folder is the Phase 1 (weeks 1 and 2) release unit of Group 1: the notebook, per-run staging trees under `runs/`, promoted release trees under `releases/`, and the review evidence. It is group-readable under `jwst-digital_twin` at `/data/groups/digital_twin/phase_1_week_1_2`; members reproduce with the shared `jwst-dt` kernel or a personal copy via `DT_P1_P1_ROOT`.

## What Lives Here

- `phase1_weeks1_2.ipynb` — single end-to-end pipeline (source of truth)
- `requirements.txt` — pins for the shared `jwst-dt` kernel
- `run_full.sbatch` — Slurm entry point (`full_scientific` by default)
- `reviews/` — recorded human-gate evidence the notebook scores
- `assets/` — operational helpers (`testloop.sh`, `watch_run.sh`, drill, PDF/offline builders)
- `materials/`, `usd_files/`, `src/` — authored artifacts the notebook also regenerates under `runs/<RUN_ID>/`
- `digitaltwin_phase1_readme.md` — living session ledger and finding reconciliation

## Notebook Conventions

- One pipeline notebook, `phase1_weeks1_2.ipynb`, kernel from the shared environment `/data/shared/env/miniforge3/envs/jwst-dt` (Python 3.11), dependencies pinned in `requirements.txt`.
- Real data only: inputs are `/data/shared/raw` (verified against `manifest.csv`) plus artifacts this notebook authors; no stubs, no admin-only reads; the section 6 self-containment audit enforces both.
- Global seed 50 for python, numpy, and cupy; every knob is a `DT_P1_*` environment override with units, valid range, and source recorded in the frozen section 4 config table (hash travels with every artifact).
- Run modes: `test` traverses every code path at reduced cost, `full_scientific` is the week 1-2 release run (audits, validators, benchmark, validation visuals), `extended_visuals` adds the presentation lane (4K hero, turntables, star composites, media). Set `DT_P1_RUN_MODE` accordingly; `full` is accepted as an alias for `full_scientific`.
- Run isolation: every execution writes only into `runs/<RUN_ID>/`; nothing from a prior run can satisfy a current-run deliverable check.
- The plan baseline is frozen: the notebook hashes `digital_twin_plan_rev3.md` against its change-control record and refuses to run against a drifted plan; measured results live in the run's execution report, never in the plan.

## Checkpoints, Pause & Resume

- Every expensive step commits a checkpoint into `runs/<RUN_ID>/checkpoints/`: a state file bound to the run's frozen config hash plus a verified snapshot of exactly the variables later cells consume.
- Pause by interrupting or stopping the kernel at any point; finished steps keep their checkpoints.
- Resume by setting `DT_P1_RESUME_RUN_ID=<run id>` before the kernel starts, then running all cells: every step whose checkpoint validates is skipped in seconds with its variables restored, and execution continues from the first unfinished step.
- Any knob change invalidates every checkpoint through the config hash, so a resumed run can never mix results from two configurations. To force one step to re-execute under the same config, delete its `runs/<RUN_ID>/checkpoints/step_<name>.json`.
- Logging: every run appends to `runs/<RUN_ID>/outputs/logs/`; each step also reports wall time in the notebook output, the master progress bar, and MLflow when tracking is on. The same log narrates live inside each executing cell (`DT_P1_LIVE_ECHO`, on by default), every cell prints a start banner and a finish line with elapsed time, and a heartbeat line reports elapsed, phase, and the newest log line whenever a cell goes quiet for `DT_P1_HEARTBEAT_S` seconds.

## GPU Profiles (member-reproducible by default)

- `single` (default): one GPU, reproducible by any member on a standard student allocation; all principal findings come from this profile.
- `dual`: both GPUs for lane-parallel renders and the scaling comparison; requires `DT_P1_GPU_PROFILE=dual` plus `DT_P1_DUAL_GPU_GRANT` recording who granted the second device and when.

## Release Layout

- `runs/<RUN_ID>/baseline/`: the exact plan revision this run was scored against, its change-control record, the ratified bar policy, and the git revision and worktree patch
- `runs/<RUN_ID>/interface/`: scene contract draft and semantic labels v1 draft, the published team interface candidates
- `runs/<RUN_ID>/src/`: graduated pipeline stages: convert_textures.py, dtkit.py, capture_suite.py, package_run.py
- `runs/<RUN_ID>/materials/textures_model_a/`: converted texture set with conversion and dependency manifests
- `runs/<RUN_ID>/usd_files/`: authored check scenes: model A wrappers, semantics layer, zone overlay, material plates, semantic colors, negative controls
- `runs/<RUN_ID>/docs/`: rebuild plan, frames and scale plan, zone knobs, visual direction roadmap
- `runs/<RUN_ID>/reviews/`: snapshot of the recorded review evidence this run scored against (source of truth stays in the top-level reviews/)
- `runs/<RUN_ID>/outputs/`: run record: figures, reports, renders, captures, media, telemetry, artifact registry, execution report
- `releases/candidate/`: the atomically promoted run tree awaiting approval (promote.sh, only after the gate)
- `releases/approved/`: the approved release tree (human gate)
- `reviews/, phase1_weeks1_2.ipynb, requirements.txt, run_full.sbatch, share.sh`: review evidence source plus the notebook, pinned environment, Slurm entry point, and sharing gate at the folder root

## How To Run (any member)

1. Open `phase1_weeks1_2.ipynb` on JupyterHub with the shared `jwst-dt` kernel (or a folder copy you own with `DT_P1_P1_ROOT` pointed at it) and run all cells; GPU render work goes through Slurm srun, never held by the notebook server.
2. Export `MLFLOW_TRACKING_USERNAME` and `MLFLOW_TRACKING_PASSWORD` (your workstation login) before starting if tracking should be on; without them the run records the tracking decision loudly and the MLflow-dependent criteria stay open.
3. After the notebook finishes, package and verify the run: `python src/package_run.py --run-id <RUN_ID>` (exports the executed notebook to HTML, renders the review PDF, builds the final manifest, SHA256SUMS, and the artifact bundle, verifies the bundle by re-extraction, and closes the parent MLflow run).
4. Promotion: `./runs/<RUN_ID>/promote.sh` reads only `outputs/reports/release_gate.json` and moves the tree into `releases/candidate/` when that gate is open; it stages the new copy before removing the previous one, and refuses on a closed gate, a run-id mismatch, an incomplete hash chain, or any release-tier row that is not `pass`. Approval into `releases/approved/` is a human gate.
5. Batch alternative: `sbatch run_full.sbatch` wraps the same steps (notebook, packaging, verification) in one Slurm job.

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
