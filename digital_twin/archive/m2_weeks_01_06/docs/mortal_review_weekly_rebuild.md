# MORTAL Review

Rebuild of the Phase 1 notebook into per-week notebooks on a tested harness, weeks 1 to 4 of 6.

## Scope Inspected

- **Files:** `phase_1_week_1_2/phase1_weeks1_2.py` (22,164 lines, the target being replaced); authored `week_01` through `week_04` scripts and notebooks; `src/dtlib` (8 modules); `src/programs` (8 programs); `tests` (6 modules plus the shape checker and the allocation verifier); `config` (7 files); `pyproject.toml`.
- **Notebook cells:** 301 in the old script (139 code, 162 markdown) inventoried; 216 authored across four weeks (104 code, 112 markdown).
- **External modules:** `dtlib` and `programs`, both installed editable from this tree; no `sys.path` mutation anywhere.
- **Processes and services:** the in-allocation container step builder, the Slurm allocation reader, MLflow tracking, the NVIDIA Asset Validator engine.
- **Artifacts:** the published `interface/` set, per-run figure, report, table and USD trees, and the artifact manifest each run writes with a sha256 per file.

## Critical And High Fixes

- **[PROC-003, NB-006]** The old script held 19 complete Python programs as triple-quoted strings written to disk and executed, and used a `%%step_checkpoint` cell magic that `exec`s cell source. Both are gone. Programs are version-controlled files under `src/programs` with argparse interfaces; resume is artifact existence under a matching configuration hash. Validated by the shape gate, which fails on a string literal over 25 lines and on `exec`, and by 81 passing tests.
- **[DYN-001, ERR-010]** Statuses were interchangeable. The harness now closes a stage with one of `MEASURED`, `ESTIMATED`, `CONFIGURED`, `CACHED`, `SKIPPED`, `BLOCKED` or `FAILED`, and refuses any other value. Validated by `test_harness.py::TestReport::test_status_vocabulary_is_closed`.
- **[GPU-012, ART-006]** GPU budget was a fixed 46,880 MiB literal in `run_full.sbatch` against a measured peak of 7,735 MiB. Budget is now read from the site shard knobs at runtime and asserted per stage, failing `BLOCKED` with the deficit. Validated by six allocation tests including `test_require_names_the_deficit_and_the_covering_profile`.
- **[ERR-019]** `seed_everything` crashed when cupy imported without a reachable device. It now reports `cupy: unseeded_CUDARuntimeError` rather than raising or lying. Found by executing it; validated by `test_seed_reports_what_it_could_not_seed`.
- **[PY-009]** Two invented APIs were caught by running rather than by reading: `Sdf.Layer.GetCompositionAssetDependency` does not exist (the correct call is `UsdUtils.ComputeAllDependencies`), and `UsdGeom.Sphere.CreateAttribute` does not exist (attributes belong to the prim). Both corrected and covered by tests.
- **[ART-006]** `figures.publish` wrote through a `.tmp` name, and matplotlib infers its container from the extension, so every figure write failed. The format is now stated rather than inferred.

## Medium Fixes

- **[COM-005, COM-012]** 449 `source_note=` prose essays and 68 cells with comment blocks over three lines are gone. Provenance moved to the `note:` field of the per-week YAML, one line each. The new scripts carry 121 comment lines across 2,601 code lines.
- **[CFG-001, CFG-009]** 621 knob calls scattered through 1,911 lines of registry now resolve from per-week YAML with a `DT_` override, freeze after the parameter section, and display as one table with a configuration hash.
- **[NB-021]** Test mode is a reduced named parameter beside the full value rather than a branch, and the default is the full run on full data. Validated by `test_test_mode_uses_the_named_reduced_parameter`.
- **[VIS-027]** Every stage that transforms data shows a figure or a bounded table, or states in its output why it has nothing to show. The blocked render stages say so explicitly rather than drawing an empty chart.

## Intentional Behavior Changes

- **Change:** one notebook per week under `week_NN/` instead of the single `phase1_weeks1_2.ipynb` the plan names. **Reason:** the single file was unmaintainable and held work the plan schedules for weeks 3 to 5. **Validation:** D-025; four weeks execute independently from the published interface.
- **Change:** the notebook creates no Slurm job, inverting the plan's requirement that notebooks submit and never park an allocation. **Reason:** submitting on top of the granted allocation double-books the card, and the measured 7,735 MiB peak fits the four-slice batch profile. **Validation:** D-026 and D-027; the shape gate fails on `sbatch`, `salloc` or a resource-carrying `srun`.
- **Change:** the contract checks the mirror segments and sunshield layers for a transformable prim rather than a mesh. **Reason:** the floor is that each is individually posable, and a posable component carries its geometry by reference beneath its own transform. **Validation:** D-029; the corrected check closed one gap in week 3 and six more in week 4 with no regression.

## Before And After

- **Notebook source lines:** 22,164 in one file, against 3,802 across four weeks.
- **Code lines in notebooks:** 17,293 against 2,601.
- **Comment lines in notebooks:** 1,993 against 121.
- **Code cells:** 139 against 104; markdown cells 162 against 112.
- **Embedded program strings over 25 lines:** 8 remaining in the old file's own cells (19 counted across the whole file including generated composites), against 0.
- **`source_note=` prose arguments:** 449 against 0.
- **Cells with no output:** 7 against 0.
- **Comment blocks over three lines:** 68 against 0.
- **Generated-and-executed Python:** present, against 0.
- **Built notebook size:** 14.3 MiB against 76, 79, 61 and 54 KiB.
- **Supporting code that did not previously exist as files:** 1,042 lines of tested harness, 1,770 lines of programs, 1,015 lines of tests.

## Validation

- **`python -m ruff check src/ tests/ week_0*/`** all checks passed.
- **`python -m pytest tests/ -q`** 81 passed.
- **`python tests/nbshape.py week_0*/week_0*.py`** zero findings on all four weeks.
- **`jwst-nb check` and `jwst-nb build`** each week valid percent-format with zero structure warnings.
- **Fresh-interpreter execution** each notebook's own cells run top to bottom and reach the close-out line, asserted by `test_notebook_executes.py`; the built notebook's cells are asserted identical to its script's.
- **Full-mode execution** week 1 green on 5 of 5 criteria in 5.7 s. Weeks 2, 3 and 4 pass every criterion that does not need a device.
- **Artifacts checked** every run writes an artifact manifest with a sha256 per file, validated non-empty at registration; the published interface is verified byte-identical after install.
- **Real measurements produced** 218 manifest rows audited with 12 of 12 digests clean; the model A stage resolving 1 layer and 1 asset with 0 unresolved; 3,008 Asset Validator issues at 0 error severity; 13 of 13 textures converted at native resolution and byte-identical across independent runs; 18 of 18 mirror segments; 5 of 5 sunshield layers; 1,601 of 1,601 meshes labelled; a solar integral of 1,326 W/m² against the published 1,361 W/m².

## Remaining Blockers

- **Exact blocker:** the Slurm controller is down. `scontrol ping` reports `Slurmctld(primary) at NVIDIA-AI-Workstation is DOWN` and slurmdbd refuses connections on localhost:6819. Restoring both daemons requires administrative privilege.
- **Affected path:** every GPU stage. Week 2's render throughput baseline, week 3's noise-floor pilot and therefore the LOD sweep, and week 4's twelve-view validation render set all report `BLOCKED` with their measured deficit.
- **Validation still required:** `python tests/allocation_smoke.py` must exit 0, proving a pyxis container step created with `--overlap --jobid` inside a JupyterHub batch allocation starts and sees the same device UUID the parent holds. No recorded run on this box has done so; every prior run used a standalone `srun` from a desktop session. Until it passes, the in-allocation execution model is designed and unit-tested but not demonstrated.
- **Not authored:** weeks 5 and 6. Week 5 closes the rebuild and lighting at their bars, validates scale per component, decides the working LOD and dry-runs the gate. Week 6 assembles scene v1.1, runs the full gate to a green eight-dimension report, closes MDL v1 and publishes the package. Both depend on week 4's render set, so both are gated on the same scheduler outage.
- **Deferred:** archiving `phase_1_week_1_2/`. Its own gate requires weeks 1 and 2 green, and week 2 holds one blocked criterion, so the old tree stays in place as the fallback.
