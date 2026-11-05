# Digital Twin Weekly Notebooks

One notebook per programme week, each authored as a jupytext percent script and built to a notebook. The script is the source of truth; the `.ipynb` is a build artifact and is never hand-edited.

## Contents

- [1. Layout](#1-layout)
- [2. Running A Week](#2-running-a-week)
- [3. Parameters](#3-parameters)
- [4. The Execution Model](#4-the-execution-model)
- [5. Gates](#5-gates)
- [6. Evidence Flow](#6-evidence-flow)
- [7. State](#7-state)

## 1. Layout

- **`notebooks/week_NN.py`** the week's notebook source, and `notebooks/week_NN.ipynb` built from it.
- **`runs/<stamp>_week_NN_<mode>/`** one directory per execution, holding that run's figures, reports, tables, logs, renders and authored USD; `runs/_cache/` holds the identity-keyed cache of finished renders and candidates; `runs/ledger.csv` is the chain ledger `run_weeks.sbatch` appends to.
- **`config/week_NN.yaml`** every tunable the week uses, with units, valid ranges and provenance notes.
- **`config/scene_components.yaml`** the required hierarchy and safety regions as data, read by the contract.
- **`config/subtree_spec.yaml`** the geometric selection rules that assemble the component subtrees, and the export artifacts excluded from the rebuild.
- **`config/taxonomy_v1_draft.yaml`** the semantic class vocabulary with its stable integer ids and the evidence grounding each class.
- **`config/reference_dimensions.yaml`** published JWST dimensions with a source URL, the sentence quoted, a retrieved-at and whether the entry gates.
- **`config/lighting_presets.yaml`** the named sun directions the release ships as a variant set.
- **`config/validator_allowlist.yaml`** the curated warning rules the Asset Validator may report on a release, each with the reason it is carried from the delivered export.
- **`config/bar_floor_map.yaml`** which knob is checked against which ratified floor in `plans/bar_policy.json`.
- **`config/owners.yaml`** who owns an open item per area, from the plan's responsibility table.
- **`run_week.sbatch`** the operator submit path for one week; **`run_weeks.sbatch`** runs weeks 1 to 6 in order inside one allocation and stops on the first week that is not green; **`run_shared_remediation.sbatch`** is the administrator's full shared-GPU release and post-test integrity gate.
- **`src/dtlib/`** the shared harness: parameters, run identity and upstream lookup, three-phase reporting, figures and montages, telemetry, allocation, container steps, cache, Kit contract, render stage, image comparison, Warp geometry metrics, reference dimension measurement, sample export, glare.
- **`src/programs/`** programs a week invokes, some on the host (composition, extraction, decimation, topology repair, physics, contract, validator, acceptance, scripted episode) and some inside the pinned Isaac Sim container (capture, sweep, baseline, probe).
- **`interface/`** the published stable interface other weeks and other teams consume, including `textures_model_a/`.
- **`docs/`** the member-facing documents. `week_progress_walkthrough.md` is the hands-on path through the certified chain, the contract-validator probe, and the Composer or Isaac Sim inspection. `group1_weeks1_6_report.md` is the operational record of the weeks 1 to 6 runs and `group1_weeks1_6_findings.md` explains the same work for readers new to physical AI; both build to PDF through the shared converter selectors `g1report16` and `g1findings16`. `build_docs_assets.py` curates every image they show from the run tree named in `doc_assets.yaml` into `docs/assets/`, writing `assets_manifest.csv` with a sha256 per image and a sidecar beside every composite; its paths, cell width, caption font and palette are `DT_DOCS_*` environment knobs.
- **`tests/`** unit tests for every harness module and program, the notebook shape gate, and the in-allocation smokes.
- **`decisions.md`** the scope decision log, continuing the Phase 1 log that ran to D-024.
- **`old/`** the superseded Phase 1 tree, archival and inert; its archiving is an administrator action (D-049).

## 2. Running A Week

The kernel is the shared pinned environment, so any member reproduces a run.

```bash
source /data/shared/env/miniforge3/etc/profile.d/conda.sh && conda activate jwst-dt
cd /data/groups/digital_twin
python notebooks/week_01.py                      # the full run on full data, which is the default
DT_RUN_MODE=test python notebooks/week_01.py     # the same code paths over reduced counts
```

Build the notebook from the script after any change, and never the other way round:

```bash
jwst-nb check notebooks/week_01.py && jwst-nb build notebooks/week_01.py
```

Weeks consume the previous week's published artifacts from `interface/` and the newest completed upstream run under `runs/`, so run them in order the first time.

## 3. Parameters

Every ceiling, floor, threshold, resolution, samples-per-pixel count, tolerance and path resolves from the week's YAML with a `DT_` environment override. Nothing is a literal in a notebook cell, so a reviewer raises or lowers any limit by setting a variable rather than editing a line.

```bash
DT_RENDER_BASELINE_TOTAL_SPP=256 DT_RENDER_BASELINE_FRAMES=32 python notebooks/week_02.py
```

The registry freezes after the parameter section, so a parameter introduced later raises rather than silently taking a default. Every knob that maps to a ratified floor is checked at that point and a weaker bar fails the week. The resolved configuration is displayed as a table, hashed, and written beside the artifacts as `reports/resolved_config.yaml`.

## 4. The Execution Model

A notebook creates no Slurm job. It runs inside the allocation JupyterHub granted it and uses that allocation's slices, so it never double-books the card or overrides the profile the operator chose. Container work runs as a job step inside the parent allocation, which consumes no additional slices.

Start the server from a JupyterHub **batch** profile. The interactive tier caps at two slices, which the render stages exceed. An operator running a week headlessly holds the allocation with `run_week.sbatch` instead, which puts the script in exactly the position a kernel would occupy:

```bash
sbatch run_week.sbatch notebooks/week_05.py
sbatch run_weeks.sbatch                      # the whole chain, weeks 01 to 06
DT_WEEKS="03 04" sbatch run_weeks.sbatch     # part of it
sbatch run_shared_remediation.sbatch          # administrator: all shared-GPU slices plus post-run gates
```

After a week finishes green the chain rebuilds its notebook from the script, executes it in the same allocation where the caches are warm, and exports the HTML. `DT_EXPORT_ON_GREEN=0` skips the export entirely.

The full-card path uses `DT_RELEASE_CAPTURE_WORKERS=3` and `DT_FILMSTRIP_CAPTURE_WORKERS=1`, with four CPU threads per active worker. The three independent lighting presets render concurrently. Reconstruction calibrates the final stage once and renders the remaining stages serially because the same-card eight-worker measurement increased each heavy path-traced capture from 40-123 seconds to 313-822 seconds while the aggregate GPU was already saturated. Worker outputs, logs, shader caches, and Omniverse HOME paths remain isolated, and Enroot writable data lives on `/data/scratch` rather than the nearly full ZFS publication pool. The single-pass notebook runner removes the old script-plus-export duplication.

Container steps run the Kit interpreter at `/isaac-sim/python.sh` in a writable container with `/data`, a warm per-program shader cache and the host denoiser weights bound. Consent is assigned on the step as `OMNI_KIT_ACCEPT_EULA=Y`, `ACCEPT_EULA=Y` and `PRIVACY_CONSENT=Y`, the persisted `EULA_ACCEPTED` marker is bound over the image path Kit reads, and stdin is closed, because Kit's `check_eula` prompts on a missing marker and a notebook parent turns that prompt into a per-stage hang. None of that is optional: the image ships no bare `python`, mounts no host tree, and cannot start the ray tracer against a read-only cache.

Each week reads its granted budget at entry and asserts the workload fits. A shortfall fails the stage as `BLOCKED` naming the measured deficit and the profile that would cover it; it never reduces resolution, samples or frame count to fit.

Every render and candidate stage is cached by identity: the sha256 of every layer the stage composes, the views, the knobs, the container image and the program sources. A hit is validated file by file, reported with its age, materialised into the run and marked `CACHED`; a miss runs the step and stores the result. `DT_CACHE_REFRESH=true` forces recomputation.

## 5. Gates

Every week runs the same gate:

```bash
cd /data/groups/digital_twin
python -m ruff check src/ tests/ notebooks/
python -m pytest tests/ -q
python tests/nbshape.py notebooks/week_0*.py    # the shape gate, zero findings required
```

The shape gate fails on a silent cell, a comment block over three lines, an oversized docstring, a string literal over twenty-five lines, generated-and-executed Python, a shell-constructed command, a wall-clock duration, a suppressed warning category, a swallowed exception, a stage that transforms data and shows neither figure nor table, and any `sbatch`, `salloc` or resource-carrying `srun`.

Verifying the in-allocation container step and the renderer needs an allocation:

```bash
sbatch run_week.sbatch tests/allocation_smoke.py    # exit 0 only when the step's device matches its parent's
sbatch run_week.sbatch tests/render_smoke.py        # exit 0 only when labels reach the renderer, the ladder and probe work, and a two-arm sweep renders
```

When the batch scheduler is stalled but allocations still go through, hold one with `salloc --no-shell -p batch --gres=shard:user:4 --cpus-per-task=16 --mem=64G --time=03:00:00` and run the same scripts with `srun --jobid=<id> --overlap bash run_week.sbatch <script>`; release the allocation with `scancel` as soon as the step ends (D-056).

Two renderer facts every container program is built around, both measured in an allocation on 2026-08-19: the colour pass only starts once the camera transform changes after the render product exists, so every program warms up unposed and poses each view afterwards (D-050); and `SimulationApp.close` can hang holding the GIL, so every program writes its report first and `kit_app.shutdown` kills the process after the close window, which is why a week reads the report's status and never the exit code (D-051).

The release gate is `src/programs/acceptance_report.py`, which scores a package on the eight ratified dimensions and is the artifact a publish is gated on. Week 5 dry-runs it against the candidate; week 6 incorporates its deterministic report into the package manifest, repeats the gate until that report hash is stable, and promotes only when every package file is listed exactly once with matching bytes, checksum, and provenance. `DT_MANIFEST_CONVERGENCE_MAX_PASSES` controls the fail-fast convergence ceiling. Test-mode glare and downstream records resolve under `interface_test/` or explicit `DT_*_TEST` paths and never overwrite `interface/`.

## 6. Evidence Flow

To evaluate the increment without re-reading every notebook, follow `docs/week_progress_walkthrough.md`. It names the certified chain folders, the two-scene contract probe, and the Composer or Isaac Sim clicks for labels, lighting, and the rebuild-stage variant set.

- Week 1 audits the corpus, converts the texture maps and drafts the contract and taxonomy.
- Week 2 proves the conversion reproduces, publishes the maps to `interface/textures_model_a/`, authors the textured material library against them by relative path, authors the semantics and zones layer, freezes the contract candidate and measures the render baseline.
- Week 3 extracts the segments, composes the working scene (`scene_compose.py` deactivates every claimed source copy at its composed path, binds every rebuilt mesh and authors renderer-readable labels), authors the physics overlay on the composed scene, produces the level-of-detail candidates as overlays over it, measures the render noise floor on repeated renders and sweeps the candidates, then freezes the contract.
- Week 4 assembles the remaining subtrees, promotes labels v1 with ids, composes the full hierarchy, renders the calibrated twelve-view validation set with every annotator, and assembles the fidelity-versus-compute curve.
- Week 5 composes the release candidate, runs the validator against the curated allowlist, validates scale against the published dimensions, calibrates and measures exposure per lighting preset, renders the release validation set, decides the working level of detail, and dry-runs the eight-dimension gate.
- Week 6 closes the material library, packages the candidate with its renders and textures, runs the gate, promotes the package and the `jwst_inspect_scene_v1.usd` pointer to the shared asset tree, renders the labelled sample against the Benchmark schema, runs the scripted episode against PhysX with an OmniPVD trace and Warp collider-fidelity metrics, measures glare consistency on the real release masks, and encodes the component-by-component assembly animation from the rebuild stages.

## 7. State

See `progress_checklist.md` for the checked state of every acceptance criterion with the run that carries its evidence, and `decisions.md` for every deviation from the frozen plan. The current chain of record is the resumed sequence 4108, 4118, and 4168 under plan revision 9. Its 39 acceptance criteria pass, X-01 passes 14 of 14 artifact checks, the current interface verifies 5 of 5 byte-and-measurement checks, the full 363-test suite preserves both interface hashes, and the published release passes all eight independent dimensions with exact 441-of-441 manifest coverage. The chain ledger is `runs/ledger.csv`; final remediation evidence is under `docs/evidence/remediation_4168/`.
