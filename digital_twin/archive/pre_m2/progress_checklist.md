# Digital Twin Progress Checklist

Checked from measured run evidence rather than from intent. Every checked item names the run report that carries its number. An item that could not be measured stays unchecked and says why, because a stage that did not run has not passed. The host-side state below is from the 2026-08-19 test-mode chain under `runs/`; the GPU-gated items are re-scored by the full chain `run_weeks.sbatch` (job 3456), whose ledger is `runs/ledger.csv`.

## Contents

- [1. Phase 1, Weeks 1 To 2](#1-phase-1-weeks-1-to-2)
- [2. Phase 2, Weeks 3 To 6](#2-phase-2-weeks-3-to-6)
- [3. Infrastructure](#3-infrastructure)
- [4. Open](#4-open)

## 1. Phase 1, Weeks 1 To 2

- [x] **W1-01** Team infrastructure live: `decisions.md` and the per-week parameter files exist in the team tree (run `20260819T192059Z_week_01_test`).
- [x] **W1-02** Texture inventory re-runs from a clean interpreter and writes its manifest: 13 maps, 0 unresolved.
- [x] **W1-03** First conversion pass at native resolution: 13 of 13, fidelity 1.000 against a floor of 1.000.
- [x] **W1-04** Contract draft enumerates its checks and discriminates against the unrebuilt export.
- [x] **W1-05** Taxonomy covers every planned subtree, and Au, Al and Si are all grounded across the render band.
- [x] **W2-01** G1-01 bar: conversion reproduces byte-identically from the script alone, maps published to `interface/textures_model_a/` (run `20260819T192107Z_week_02_test`).
- [x] **W2-02** Authored material library under `/World/Looks/MaterialLibrary` reads the published maps by relative path through `UsdShade`, validates with 0 issues, and the check scene composes the published copy.
- [x] **W2-03** Structural stage exits nonzero on a missing contract item and is green on the governed allowlist.
- [x] **W2-04** Semantics and zones load as prims with every radius derived from the measured envelope and every zone ratio a knob.
- [ ] **W2-05** Render throughput measured on the real device. **GPU-gated:** the baseline now measures frames it asserts are rendered and records its memory probe; re-scored by the chain.

## 2. Phase 2, Weeks 3 To 6

- [x] **W3-01** 18 primary mirror segments extracted as named posable prims, selected geometrically from 63 candidate plates, labelled three ways (run `20260819T192231Z_week_03_test`).
- [x] **W3-02** LOD candidates are overlays over the composed working scene, UVs preserved and the primary mirror protected: face ratios 0.464 to 0.783 in test mode.
- [ ] **W3-03** Sweep opens only after the noise-floor pilot publishes the instrument resolution. **GPU-gated:** `lod_sweep.py` renders the reference and every candidate at every camera, rung and repeat in one Kit session (verified by `tests/render_smoke.py`, 16 of 16 frames); the gate is written from the measured floor by the chain.
- [x] **W3-04** Environment layer carries a star-map dome and a sun at the measured irradiance and its real 0.53 degree diameter, typed under `/World/Environment`.
- [x] **W3-05** Physics overlay on the composed working scene gives every active mesh a collider with measured fidelity: 1,600 of 1,600, coverage 1.000, mass carried per collider.
- [x] **W3-06** Contract v1 frozen and change-controlled, with the segment gap it closed verified.
- [x] **W3-07** Working scene composes with every claimed source copy deactivated and every rebuilt mesh bound and labelled for the renderer: 1,600 active meshes, bound fraction 1.000.
- [x] **W4-01** Five sunshield layers separate as labelled prims and all 8 component subtrees meet their floor; the export's cube, light, camera and dome light are excluded (run `20260819T192404Z_week_04_test`).
- [x] **W4-02** Labels v1 frozen with stable integer ids: 12 classes, 9 present in the hierarchy.
- [ ] **W4-03** Label coverage on the composed hierarchy and on the rendered masks. **Host half green:** 19 of 19 contract checks, 8 closed, 0 regressed, bound fraction 1.000; the rendered-mask half is GPU-gated (the smoke shows 2 classes reach the renderer on a labelled stage).
- [x] **W4-04** MLI foil and truss composite authored from measured tables with band coverage recorded.
- [ ] **W4-05** Render-validate produces the 12-view set under a calibrated exposure with every buffer, PNG, labels json and sidecar. **GPU-gated:** `capture_suite` ladder, probe, PNGs, labels json and intrinsics cross-check are verified by the smoke; re-scored by the chain.
- [x] **W5-01** G1-02 bar green through the acceptance checks: segments 18 of 18 posable, contract 19 of 19, bound 1.000, validator 0 errors with 100 percent of warnings under the curated allowlist, candidate composed from published layers (run `20260819T192532Z_week_05_test`).
- [ ] **W5-02** G1-04 bar green on histogram evidence under a calibrated exposure carried on the variant and reproducible from the sidecar. **GPU-gated:** re-scored by the chain.
- [ ] **W5-03** DP-G1-A decided against the measured noise floor. **GPU-gated:** decided by `imagecompare.decide_working_lod` once the week 3 sweep has run.
- [x] **W5-04** Physics overlay on the release candidate: 1,600 of 1,600 colliders, 9 classes all at bar, device recorded.
- [ ] **W5-05** Eight-dimension dry run green with every open item owned. **7 of 8 host-side,** the render dimension is GPU-gated.
- [ ] **W6-01** Release published to the shared asset tree with the stable pointer. **Publishing is disabled in test mode by design;** the package builds at 33 files with the textures and eleven layers (run `20260819T192708Z_week_06_test`) and the chain publishes on a green gate.
- [ ] **W6-02** Acceptance report green on all 8 dimensions. **7 of 8 host-side:** `render_completes` waits on the week 5 release set.
- [ ] **W6-03** Labelled sample against the Benchmark schema and a scripted episode. **Episode passes** (abort fired at the injected step, 0 keep-out entries); the sample render is GPU-gated.
- [ ] **W6-04** Glare consistency measured on the release masks and recorded. **GPU-gated:** needs the release renders.
- [x] **W6-05** Material library ships at its ratified size under the default prim with a table and a class per material, and the bus binds: 5 of 5 materials, 8 bus meshes bound.

## 3. Infrastructure

- [x] Harness installed and tested: run identity with `Run.latest`, floors enforced from `plans/bar_policy.json`, identity-keyed cache, Kit contract, render stage, image comparison, montages, sample export, glare.
- [x] Container programs are version-controlled files with argparse interfaces; each writes its report before Kit closes and the report is the verdict.
- [x] Test suite passes: 245 tests over the harness, the programs, the shape gate and notebook execution in test mode.
- [x] Every week passes the shape gate with zero findings, weeks 1 through 6, and builds with `jwst-nb`.
- [x] Every week executes end to end in a fresh interpreter, and its notebook matches its script.
- [x] The in-allocation container step is verified: `tests/allocation_smoke.py` exits 0 (job 3448).
- [x] The render side is verified in an allocation: `tests/render_smoke.py` exits 0 with the probe, a ladder-calibrated labelled capture with an exposure probe that responds, and a two-arm sweep of 16 frames in one Kit session (`${DT_PRIVATE_SCRATCH}/render_smoke/20260819T205358Z`).
- [x] The operator submit paths are version-controlled files, `run_week.sbatch` and `run_weeks.sbatch`, which check the slices they hold against the memory the stages need.

## 4. Open

- [ ] **Full chain.** `sbatch run_weeks.sbatch` is queued as job 3456 and runs weeks 1 to 6 in order, stopping on the first week that is not green. It waits on the batch scheduler, which stalled after the 12:14 PDT clock step (D-052) and resumes by itself at about 15:15 PDT; the ledger is `runs/ledger.csv` and the per-week logs are under `${DT_PRIVATE_SCRATCH}/logs/`. Owner: render operations.
- [ ] **Backlit preset.** If `sunshield_backlit` never reaches the exposure band on the ladder, W5-02 fails with its curve plotted; the ladder ceiling `EXPOSURE_LADDER` is the knob to widen, not the band.
- [ ] **Glare ratio tolerance.** The gold-to-aluminium luminance ratio against the measured reflectance ratio is a first measurement; if it sits outside `GLARE_RATIO_TOL_STOPS`, revisit the metric before the tolerance.
- [ ] **Administrator actions.** Archive `old/`, remove the empty root-owned directories (D-049), and reconfigure slurmctld if the batch scheduler has not resumed by 15:15 PDT.
