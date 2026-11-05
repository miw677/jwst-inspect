# Digital Twin Phase 1 Weeks 1 and 2

This folder is the Phase 1 (weeks 1 and 2) release unit of Group 1: the notebook, per-run staging trees under `runs/`, promoted release trees under `releases/`, and the review evidence. It is group-readable under `jwst-digital_twin` at `/data/groups/digital_twin/phase_1_week_1_2`; members reproduce with the shared `jwst-dt` kernel or a personal copy via `DT_P1_P1_ROOT`.

## What Lives Here

- `phase1_weeks1_2.ipynb` — single end-to-end pipeline (source of truth)
- `requirements.txt` — pins for the shared `jwst-dt` kernel
- `run_full.sbatch` — Slurm entry point (`full_scientific` by default)
- `reviews/` — recorded human-gate evidence the notebook scores
- `assets/` — operational helpers: `run_checks.sh` (the static gate), `testloop.sh`, `watch_run.sh`, the reproduction drill, `lod_decimate.py` (GPU vertex-clustering decimation for the level-of-detail candidates), `notebook_to_pdf.py` and `pdf/build_review_pdf.py` (the two thin-margin PDFs), `bundle_review.py` (the reviewer's slim bundle and its exclusion record), `slurm_terminal_accounting.py`, `check_exit_gate.py` (verifies a finished run against the seven exit conditions and prints why each one passed or failed), and `rework/` (one module per applied workstream, each edit exact-match asserted against the notebook)
- `materials/`, `usd_files/`, `src/` — authored artifacts the notebook also regenerates under `runs/<RUN_ID>/`
- `digitaltwin_phase1_readme.md` — living session ledger and finding reconciliation

## Notebook Conventions

- One pipeline notebook, `phase1_weeks1_2.ipynb`, kernel from the shared environment `/data/shared/env/miniforge3/envs/jwst-dt` (Python 3.11), dependencies pinned in `requirements.txt`.
- Real data only: inputs are `/data/shared/raw` (verified against `manifest.csv`) plus artifacts this notebook authors; no stubs, no admin-only reads; the section 6 self-containment audit enforces both.
- Global seed 50 for python, numpy, and cupy; every knob is a `DT_P1_*` environment override with units, valid range, and source recorded in the frozen section 4 config table (hash travels with every artifact).
- Run modes: `test` traverses every code path at reduced cost, `full_scientific` is the week 1-2 release run (audits, validators, benchmark, validation visuals), `extended_visuals` adds the presentation lane (4K hero, turntables, star composites, media). Set `DT_P1_RUN_MODE` accordingly; `full` is accepted as an alias for `full_scientific`.
- Run isolation: every execution writes only into `runs/<RUN_ID>/`; nothing from a prior run can satisfy a current-run deliverable check.
- The plan baseline is frozen: the notebook hashes `digital_twin_plan_rev5.md` against its change-control record and refuses to run against a drifted plan; measured results live in the run's execution report, never in the plan.

## Checkpoints, Pause & Resume

- Every expensive step commits a checkpoint into `runs/<RUN_ID>/checkpoints/`: a state file bound to the run's frozen config hash plus a verified snapshot of exactly the variables later cells consume.
- Pause by interrupting or stopping the kernel at any point; finished steps keep their checkpoints.
- Continue a run by running all cells again. A scientific run is named by its frozen configuration, so an interactive execution continues the run on disk that shares it and reports which run it chose, why, and which candidates it rejected. Every step whose checkpoint validates is skipped in seconds with its variables restored, and execution continues from the first unfinished step. `DT_P1_RUN_CONTINUE=new` starts a fresh run, which is what an independent repeat of a measurement needs; `DT_P1_RESUME_RUN_ID=<run id>` continues one by name and says what its configuration does not match. A submission is a new run unless it names one, because its banner and its accounting record name the run before the notebook starts.
- Any knob change invalidates every checkpoint through the config hash, so a resumed run can never mix results from two configurations. To force one step to re-execute under the same config, delete its `runs/<RUN_ID>/checkpoints/step_<name>.json`.
- Logging: every run appends to `runs/<RUN_ID>/outputs/logs/`; each step also reports wall time in the notebook output, the master progress bar, and MLflow when tracking is on. The same log narrates live inside each executing cell (`DT_P1_LIVE_ECHO`, on by default), every cell prints a start banner and a finish line with elapsed time, and a heartbeat line reports elapsed, phase, and the newest log line whenever a cell goes quiet for `DT_P1_HEARTBEAT_S` seconds.

## GPU Profiles (member-reproducible by default)

- `single` (default): one GPU, reproducible by any member on a standard student allocation; all principal findings come from this profile.
- `dual`: both GPUs for lane-parallel renders and the scaling comparison; requires `DT_P1_GPU_PROFILE=dual` plus `DT_P1_DUAL_GPU_GRANT` recording who granted the second device and when.
- Which card, not how many: this workstation holds two RTX PRO 6000 Blackwell cards whose two enumerations disagree — the shared Max-Q is NVML minor 0 and CUDA ordinal 1, the administrative card the reverse — so a run that selects by index selects a different card depending on which library is asking. Every workload here names its card by UUID: `run_full.sbatch` resolves `DT_P1_GPU_UUID` and exports it as `CUDA_VISIBLE_DEVICES` before the kernel starts, and the notebook asserts that Slurm's allocation, CUDA's visible set, the NVML handles telemetry samples, Warp's device by PCI bus id, DCGM's watched devices and every container step's device request all resolve to that one UUID. A mismatch fails the run rather than quietly measuring a neighbour's work.
- The profile check compares sets, not sizes: the cards this run may use against the cards CUDA can see. Written as an inequality against the host's card count it was true on any two-card workstation, which is what let a kernel, a telemetry sampler and a per-phase memory summary each land on the wrong device while every check still passed.

## Release Layout

- `runs/<RUN_ID>/baseline/`: the exact plan revision this run was scored against, its change-control record, the ratified bar policy, and the git revision and worktree patch
- `runs/<RUN_ID>/interface/`: scene contract draft and semantic labels v1 draft, the published team interface candidates, and the Kit application configuration every contained step started from (dt_p1_phase1.kit) with the startup contract it was verified against (kit_contract.json)
- `runs/<RUN_ID>/src/`: graduated pipeline stages: kit_app.py, convert_textures.py, contract_rules.py, capture_suite.py, package_run.py
- `runs/<RUN_ID>/materials/textures_model_a/`: converted texture set with conversion and dependency manifests
- `runs/<RUN_ID>/usd_files/`: authored check scenes: model A wrappers, semantics layer, zone overlay, material plates, semantic colors, collider level-of-detail overlays, lighting-versus-material factorial variants
- `runs/<RUN_ID>/docs/`: rebuild plan, frames and scale plan, zone knobs, visual direction roadmap
- `runs/<RUN_ID>/reviews/`: snapshot of the recorded review evidence this run scored against (source of truth stays in the top-level reviews/)
- `runs/<RUN_ID>/outputs/`: run record: figures, reports, renders, captures, media, telemetry, artifact registry, execution report
- `bundles/`: what leaves the workstation: the verified release tarball and its sha256, the reviewer's slim bundle (raw buffers, Nsight reports and the two notebook exports dropped, with a sidecar naming every exclusion and where those bytes still are), the findings-first review PDF, the whole executed notebook as a PDF at A4 with 8mm margins, and the terminal Slurm accounting record written after the job leaves the queue
- `releases/candidate/`: the atomically promoted run tree awaiting approval (promote.sh, only after the gate)
- `releases/approved/`: the approved release tree (human gate)
- `tests/`: the static gate: unit tests over the notebook's own functions (material math, frames, hulls, image metrics, dispatch), the state graph and document linter, and the promotion gate's refusals, plus integration checks over a completed run tree
- `reviews/, phase1_weeks1_2.ipynb, requirements.txt, ruff.toml, run_full.sbatch, share.sh`: review evidence source plus the notebook, pinned environment, lint settings, Slurm entry point, and sharing gate at the folder root

## How To Run (any member)

1. Open `phase1_weeks1_2.ipynb` on JupyterHub with the shared `jwst-dt` kernel (or a folder copy you own with `DT_P1_P1_ROOT` pointed at it) and run all cells; GPU render work goes through Slurm srun, never held by the notebook server.
2. Export `MLFLOW_TRACKING_USERNAME` and `MLFLOW_TRACKING_PASSWORD` (your workstation login) before starting if tracking should be on; without them the run records the tracking decision loudly and the MLflow-dependent criteria stay open.
3. After the notebook finishes, package and verify the run: `python src/package_run.py --run-id <RUN_ID>` (exports the executed notebook to HTML, renders both thin-margin PDFs and the reviewer's slim bundle, builds the final manifest, SHA256SUMS, and the artifact bundle, verifies the bundle by re-extraction, and closes the parent MLflow run).
4. Promotion: `./runs/<RUN_ID>/promote.sh` reads only `outputs/reports/release_gate.json` and moves the tree into `releases/candidate/` when that gate is open; it stages the new copy before removing the previous one, and refuses on a closed gate, a run-id mismatch, an incomplete hash chain, or any release-tier row that is not `pass`. Approval into `releases/approved/` is a human gate.
5. Batch alternative: `sbatch run_full.sbatch` wraps the same steps (notebook, packaging, verification) in one Slurm job, and queues a second one-CPU job behind it with `--dependency=afterany` to record the terminal accounting.
6. Static gate before submitting anything: `./assets/run_checks.sh` compiles every notebook cell with warnings promoted to errors, resolves names across cells in execution order, checks the checkpoint contract, lints the maintained sources with ruff, and runs the `tests/` suite. It launches no GPU, no container and no Slurm job, so it costs seconds; a run submitted past a failing stage wastes an allocation on a defect the gate already found.
7. Terminal accounting (batch runs): the parent's exit code, peak RSS, CPU time, GPU allocation and per-step states are written to `bundles/phase1_<RUN_ID>.slurm_accounting.json` by `assets/slurm_terminal_accounting.py` after the job leaves the queue. Nothing measured from inside the allocation can carry them: `sacct` called from within a job reports it `RUNNING` with no exit code, and a job the time limit or the out-of-memory handler ends writes nothing at all, which is the case the record exists for. It lands beside the bundle rather than in the run tree because the manifest and `SHA256SUMS` are closed before the parent exits, and `promote.sh` refuses a batch run whose record is missing, non-terminal, or not a clean exit.

## What Plan Revision 5 Changed

The phase 1 review of run `20260809T191423Z_full_scientific` found six defects that were not arithmetic errors but
measurements of the wrong thing, and revision 5 is the re-baseline that answers them. Each is now a mechanism in the
notebook rather than a note in a document.

- **Attribution.** Per-phase GPU memory is this job's own footprint, reported by each containerized child; the device
  total and the co-tenants' share are separate columns with a sentinel recording who else was resident. The previous
  column was a whole-device reading on a shared card, so it measured the neighbour as much as the run, and GPU-active
  seconds were summed across two devices as though time were additive.
- **The render instrument.** Convergence is judged per band, with separate tolerances for highlights and shadows,
  because a single whole-image error is dominated by whichever band has more pixels. The OptiX denoiser is a declared
  condition with an off arm, the reference is rendered in independent launches with recorded seeds, and a 256-sample
  rung scores the hero preset. A level-of-detail noise-floor pilot measures the spread of repeats of one candidate, so
  week 3's sweep knows what difference its instrument can resolve before it reports one.
- **Physics.** `PhysxSceneAPI` is authored on the scene, the device is chosen and asserted at runtime against the
  simulation manager's own answer, collider candidates are de-duplicated, the overlap ceiling is a real bar rather than
  1.0, and fidelity limits are per class. The previous run reported `cpu` with nothing in the notebook requesting it.
- **The external render path.** `jwst-gui render` starts the same governed Kit experience against the run's published
  render specification and is held to the same error policy and image gates; the exemption that used to cover the
  difference is gone.
- **The report.** Every published count is regenerated at close-out from the artifact it names, and the document lint
  reads the shipped files off disk, compares numbers as numbers, and runs last.
- **The frame.** The Horizons query is recorded with a provenance sidecar derived from the tables themselves, and the
  lighting attitude is a declared synthetic pitch and roll composed with the measured observatory-to-stage rotation
  rather than an implied identity.

Week 3 inherits the entry conditions those mechanisms create: the level-of-detail sweep waits on the noise-floor pilot,
the metrics pipeline's memory column is wired to the per-child measurement, and the scale study needs off-plane
landmarks before it may claim a per-axis result.

## Next Steps Per Member

- Arthur Perotti (`apmc5`, owner): run the final `full_scientific`, then close G-12 (test-versus-full comparison) and G-13 (clean-account bundle reproduction) and stage promotion.
- Chenchen Shen (semantics lead): close the W1-D contract review and W2-E taxonomy alignment records under `reviews/`; owns semantics, labels, and zone follow-ups.
- Michal Maciejewski (physics fidelity lead): close the W1-D contract review record; owns material fidelity and render-quality follow-ups.
- Seema Kavatkar (with Yaimara Gonzalez Pineiro, Group 2): W2-H material plate review record under `reviews/`.
- Every member: W1-A access checklist evidence and W2-D M1 evidence (one Slurm GPU job and one MLflow run under your own account); both stay `to_review` until provided. Under plan revision 5 these are evidence tier: they are measured and reported on every run, and an account still being set up is reported as what it is rather than holding the technical release gate closed.

## Where This Run's Status Lives

A README written during a run cannot quote that run's results, so it says where they are instead. Every number a reader wants is in the run tree this execution wrote.

- **The verdict:** `runs/<RUN_ID>/outputs/reports/release_gate.json`, the only file a promotion reads. It names every required state, its required value, and whether it holds.
- **The measurements:** `outputs/reports/execution_report.md` for every measured exit, `review_report.md` for the reviewer's structure with the state matrix on page one, and `results.json` for the machine-readable form.
- **The acceptance rows:** `outputs/reports/acceptance_week1_2.csv`, one row per bar with its tier, owner, status and measured value.
- **The seven exit conditions:** `python3 assets/check_exit_gate.py --run-id <RUN_ID>` prints each one with the reason it passed or failed.
- **The findings for readers outside the group:** `docs/phase1_findings_v2.md` and the PDF beside it, written from the newest completed run.
- **The living record across runs:** `digitaltwin_phase1_readme.md`, which carries the run ledger, the change log, and what is still open.

## Week 3 And 4 Preparation

What weeks 3 and 4 start from, and the two entry conditions this phase measured rather than assumed. The plan is the authority; this is the part that touches the artifacts in this folder.

- **Week 3 starts from measured identity and measured light.** The 18 mirror segments resolve as component instances on exclusive roots (`interface/component_hierarchy.csv`), the illumination is derived from the TSIS-1 spectrum and the star map with the renderer's own radiance response measured, and the physics overlay carries both dynamics tiers with a collider level of detail already selected on fidelity against cost.
- **The sweep waits on the pilot.** The level-of-detail sweep may not start before the noise-floor pilot publishes the render instrument's own resolution, and the metrics pipeline's peak-memory column may only be wired to per-child, job-scoped measurement.
- **A per-axis scale claim waits on geometry.** The fit rests on two landmark families against a five-family floor, so off-plane landmarks are the entry condition before any axis is claimed separately.
- **Week 4 lands the labels and the sunshield.** Labels v1 and the zone set finalize with both consumer-group sign-offs, the five sunshield layers separate into independent labeled meshes (which is also the repair for the coincident duplicates and truncated ends this phase measured), and render-validate becomes the release instrument for every publish after it.

## Working In Parallel Without Conflict

- Never iterate inside the shared tree. Copy the folder, point `DT_P1_P1_ROOT` at your copy, and work there; the shared tree changes only through reviewed GitLab merges and owner-run releases.
- Run isolation already prevents data collisions: every execution writes only `runs/<RUN_ID>/`, and run ids are timestamped per submission, so simultaneous runs by different members never touch the same files.
- Iterate on one section without recomputing the pipeline: run once in `test` mode to populate checkpoints, then edit your section and run again. Deleting a checkpoint by hand is no longer how a change takes effect: each step's checkpoint is keyed to the code that produced it, so editing a step re-runs that step and the steps that consume it, and leaves the rest restored. Everything upstream comes back in seconds. Rewording a comment or reformatting a cell changes nothing, because the key is over executable content.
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
