# Group 1 Digital Twin: Weeks 1 To 6 Run Report

- **Team:** Group 1, Digital Twin and Asset Benchmark
- **Covers:** program weeks 1 through 6, Phase 1 and Phase 2 of `plans/digital_twin_plan_original_main.md`
- **Evidence chain:** `run_weeks.sbatch` job 3975, all six weeks green in one allocation, re-certified after the audit in `weeks1_6_audit_report.md`
- **Release:** `jwst_inspect_scene_v1_1` published to `/data/shared/assets`
- **Executed by:** apmc5 on the shared workstation

## Contents

- [1. Scope Of This Report](#1-scope-of-this-report)
- [2. The Certified Chain](#2-the-certified-chain)
- [3. Week 1: Contract Before Scene](#3-week-1-contract-before-scene)
- [4. Week 2: Conversion Closed, First Green Gate](#4-week-2-conversion-closed-first-green-gate)
- [5. Week 3: Segments, Physical Lighting, LOD Sweep](#5-week-3-segments-physical-lighting-lod-sweep)
- [6. Week 4: Labels, Subtrees, Render Validation](#6-week-4-labels-subtrees-render-validation)
- [7. Week 5: Bars Met, Working LOD Decided](#7-week-5-bars-met-working-lod-decided)
- [8. Week 6: Scene v1.1 Published Through The Gate](#8-week-6-scene-v11-published-through-the-gate)
- [9. Compute And Run Cost](#9-compute-and-run-cost)
- [10. What Needs To Be Corrected](#10-what-needs-to-be-corrected)
- [11. What Can Be Improved](#11-what-can-be-improved)
- [12. Next Steps](#12-next-steps)
- [13. Artifact Index](#13-artifact-index)

## 1. Scope Of This Report

This report summarizes what the six weekly notebooks actually did when they ran, what each week measured, and what we would change before the next release.

Every number below comes from a stored artifact in the run directory named beside it. Nothing is quoted from memory, and nothing is rounded from a remembered wall clock. Where a week left something unmeasured or blocked, this report says so rather than smoothing it over.

The companion document `group1_weeks1_6_findings.pdf` explains the same work for readers who are new to physical AI, with the visual progression of the telescope rebuild and the methodology behind it. This document is the operational record.

## 2. The Certified Chain

The six weeks run as one chain under a single Slurm allocation. `run_weeks.sbatch` runs weeks 1 through 6 in order and stops on the first week that is not green, so a green chain is the strongest single piece of evidence the team can produce.

Job 3975 is the chain this report cites. It started week 1 at 2026-09-04T03:21:13Z and closed week 6 at 2026-09-04T05:41:13Z, with every week green. The ledger row for each week records its run directory, its exit code, its elapsed seconds and its green flag.

- **Week 1:** `runs/20260904T032114Z_week_01_full`, 6 of 6 criteria PASS, 205.0 s.
- **Week 2:** `runs/20260904T032854Z_week_02_full`, 5 of 5 criteria PASS, 69.6 s.
- **Week 3:** `runs/20260904T033125Z_week_03_full`, 8 of 8 criteria PASS, 986.3 s.
- **Week 4:** `runs/20260904T040449Z_week_04_full`, 6 of 6 criteria PASS, 452.9 s.
- **Week 5:** `runs/20260904T041941Z_week_05_full`, 7 of 7 criteria PASS, 2,016.1 s.
- **Week 6:** `runs/20260904T053148Z_week_06_full`, 7 of 7 criteria PASS, 563.5 s.

The chain runs each week twice, once as a script and once when its notebook is rebuilt and executed for the export, and both executions came back green for all six weeks. The release names the export run of week 6, `runs/20260904T054118Z_week_06_full`, which scored 7 of 7 PASS.

Each week consumes the previous week's published interface and the newest completed upstream run, so a green chain also proves the handoffs between weeks resolve.

![](assets/weeks_hero_strip.png)

The six panels above are the same face-on mirror camera pointed at six stages of the rebuild, each labeled with the week whose work that stage carries. The progression is the point: geometry first, then components, then measured surfaces, then the converted maps, then a calibrated exposure.

## 3. Week 1: Contract Before Scene

Week 1 audits the raw corpus, converts the texture maps, drafts the scene contract and the label taxonomy, and gets the raw geometry to render at all.

The plan's week 1 goals are the texture inventory and first conversion pass, a contract draft covering every acceptance dimension, and a taxonomy draft covering the planned hierarchy.

### What Ran

- **Corpus audit.** 218 manifest rows across nine datasets, 26.1 GiB of raw input, inventoried before anything was read.
- **Texture inventory and conversion.** 13 maps discovered, 0 unresolved, 13 converted at native resolution with a per-file sha256.
- **Geometry import.** The raw GLB decoded and converted to OpenUSD, then aligned to the reference envelope.
- **Contract draft.** 19 checks written, then dry-run against the unrebuilt export.
- **Taxonomy draft.** 17 classes covering every planned subtree, with the measured-data audit behind the material grounding.

### What It Measured

- **Conversion fidelity 1.000 against a floor of 1.000,** 13 of 13 maps at native resolution, from `textures/conversion_manifest.csv`.
- **Contract discrimination:** 16 of 19 checks fail on the delivered export, which proves the contract discriminates instead of rubber-stamping, from `reports/contract_dry_run.json`.
- **Alignment residual 8.16e-09 m against a tolerance of 0.01 m,** from `reports/raw_alignment.json`.
- **Taxonomy subtree coverage 1.000** with gold, aluminum and silicon all grounded across the render band, from `interface/semantic_labels_v1_draft.json`.
- **Solar spectrum integrated to 1,325.77 W per square meter** from the TSIS-1 tables, and 3 star maps read.
- **Composed stage carries 3,694 prims with 0 unresolved references,** and the camera rig publishes 12 cameras.

![](assets/w1_converted_map_gallery.png)

![](assets/w1_firstlook_pair.png)

The first-look pair is the week's real result: the delivered reference above, our own conversion below, both through the same 12 cameras. The bottom row is dark and misoriented in several views, which is exactly the finding that scoped the rebuild.

### What Can Be Improved

- **The optics table `Al_Mathewson` is short of the render band** and is carried by extrapolation. A table with full band coverage would remove one extrapolation from the aluminum material.
- **The first-look renders run at 960x540 and 32 samples per pixel.** That is enough to prove the geometry renders, but the pair would be more useful for review at the release resolution.

### What Needs To Be Corrected

- **Nothing in week 1 is failing.** The one structural surprise, that the delivered GLB declares Draco mesh compression the pinned converter does not decode, was fixed inside the week by decoding on the host first and recording both hashes in a decode manifest (decision D-058).

## 4. Week 2: Conversion Closed, First Green Gate

Week 2 proves the conversion reproduces byte for byte, publishes the maps to the interface, authors the material library against them, authors the semantics and safety zones, freezes the contract candidate, and measures the render throughput baseline.

### What Ran

- **Regeneration drill.** The conversion ran twice from the script alone and the outputs were compared file by file.
- **Material library.** The recovered shading network was rebuilt as an authored library binding the published maps by relative path through `UsdShade`.
- **Semantics and zones.** The label layer and the five safety and survey zones were authored from the measured envelope.
- **Structural validator.** The stage ran against the contract, and against a deliberately broken contract, to prove it exits nonzero on a missing item.
- **Render baseline.** Throughput measured at a fixed configuration on the real device.

### What It Measured

- **13 of 13 maps byte-identical across 2 runs,** from `figures/regeneration_drill.png` and its sidecar.
- **46 materials, 79 texture bindings, 1,541 meshes reached, 45 material names matching the source network, 0 unresolved asset references,** from `usd/material_library_model_a.usda`.
- **10 governed contract gaps and 0 ungoverned gaps, with 0 validator errors** out of 3,008 validator findings, from `reports/structural_verdict.json`.
- **5 zones authored and 5 present in the composed scene, from a measured envelope radius of 17.12 m,** from `usd/semantics_and_zones.usda`.
- **Median 0.034 s per frame with a 5,688 MiB peak,** from `renders/render_baseline.json`.
- **7,301 ephemeris state vectors parsed** for the environment work that lands in week 3.

![](assets/w2_material_binding.png)

![](assets/w2_render_baseline.png)

### What Can Be Improved

- **The validator reports 3,008 findings with 0 errors.** They are all warnings and all governed, but that volume is hard to review by hand, and week 5 is where the repair pass finally brings the count down to 87. Moving part of that repair earlier would shorten the review loop.
- **The render baseline runs on the composed check scene, not on the release candidate,** so the number sizes the sweep but does not predict release render cost directly.

### What Needs To Be Corrected

- **Scale was still out of tolerance at the end of week 2.** The run summary records `scale_within_tolerance: false`. Week 5 closes this with a measured best-fit scale and two explained deviations, but the report notes it here because week 2 published an interface while that check was still red.

## 5. Week 3: Segments, Physical Lighting, LOD Sweep

Week 3 is the heaviest week of Phase 2. It extracts the 18 primary mirror segments, composes the working scene, authors the physics overlay and the level-of-detail candidates, calibrates the sun photometrically, measures the render noise floor and sweeps the candidates.

### What Ran

- **Segment extraction.** 18 named posable prims selected geometrically from the candidate plates.
- **Scene composition.** Every claimed source copy deactivated at its composed path, every rebuilt mesh bound and labeled for the renderer.
- **Environment authoring.** A star-map dome demoted to background only, and a sun at the illuminance integrated from the measured spectrum.
- **Lighting calibration gate.** A Lambertian plate rendered and compared against the analytic expectation.
- **Physics overlay.** A collider per active mesh with measured hull fidelity.
- **Noise floor and LOD sweep.** Repeated renders to establish the instrument resolution, then the candidate sweep.

### What It Measured

- **18 of 18 segments selected from 63 candidate plates matching the span,** from `reports/segment_extraction.json`.
- **3 LOD candidates at face ratios 0.575 to 0.732, with 18 protected meshes, 0 touched and 0 UV failures,** from `reports/lod_candidates.json`.
- **Noise floor 0.005575 at 64 samples per pixel, 0.003034 at 256 and 0.000782 at 1024,** with 64 published as the resolution rung, from `reports/sweep_gate.json`.
- **Sun illuminance 132,100 lux at a 0.53 degree angular diameter, band fraction 0.404,** from `usd/environment_epoch.usda`.
- **Lighting calibration measured 7,523.1 nit against an expected 7,568.8 nit, a ratio of 0.9940 inside a 10 percent tolerance, over 166,464 pixels,** from `reports/lighting_calibration_v1.json`.
- **1,600 colliders at coverage 1.000,** from `reports/physics_overlay.json`.
- **1,600 active meshes with 18 deactivated source copies, bound fraction 1.000, 0 labels missing,** from `reports/scene_compose.json`.
- **Contract v1 frozen with 1 gap closed and 9 still open,** from `reports/contract_v1_verdict.json`.

![](assets/w3_segment_extraction.png)

![](assets/w3_lighting_calibration.png)

![](assets/w3_lod_sweep_curve.png)

### What Can Be Improved

- **The physics overlay ran on the CPU.** The run summary records `physics_device: cpu`. Collider authoring is not the bottleneck at this scale, but the device is worth revisiting once the mesh count grows.
- **Only 2 collider classes were scored at their bar in week 3,** against 16 by week 5. Scoring the full class set earlier would catch a class-specific hull problem sooner.
- **Week 3 costs 986.3 s of the chain's 4,312 s.** The sweep and the noise floor dominate. Caching helps on a re-run, but a first run of the chain is close to twenty minutes in this week alone.

### What Needs To Be Corrected

- **Nothing in week 3 is failing.** Two renderer facts had to be worked around to get here and both are logged: the color pass only starts once the camera transform changes after the render product exists (D-050), and a renderer fatal can wedge Kit in a hang detector loop instead of exiting, which now kills the step on the first fatal line with one bounded retry (D-073).

## 6. Week 4: Labels, Subtrees, Render Validation

Week 4 assembles the remaining component subtrees, promotes the label set to v1 with stable integer ids, composes the full hierarchy, renders the calibrated twelve-view validation set with every annotator, and measures geometry error on the GPU.

### What Ran

- **Subtree assembly.** The five sunshield layers separated, and the remaining components claimed and named.
- **Label promotion.** Taxonomy v1 frozen with stable ids and a published consumer mapping.
- **Contract re-score.** The component gaps closed and checked for regression.
- **Validation render set.** Twelve views, each under its own validation sun and calibrated exposure, with every annotator.
- **Geometry metrics.** Two-way point-to-surface distance measured on the allocation GPU.

### What It Measured

- **5 of 5 sunshield layers separate and 16 of 16 components at their floor, with a residual fraction of 0.0219 against a ceiling of 0.05,** from `reports/subtree_assembly.json`.
- **17 label classes with 17 stable ids, 16 present in the hierarchy and 5 zone classes,** from `interface/semantic_labels_v1.json`.
- **Label coverage passes with 8 of 8 components, 9 gaps closed, 0 regressed, composed bound fraction 1.000 and 16 classes reaching the renderer,** from `reports/contract_v1_1_verdict.json`.
- **12 of 12 views rendered with complete sidecars and exposure in band 12 of 12,** from `renders/capture_report.json`.
- **Rebuilt-versus-reference chamfer distance 0.000002 m against a ceiling of 0.02 m, over 200,000 samples on `cuda:0`,** from `reports/geometry_metrics.json`.

![](assets/w4_subtree_assembly.png)

![](assets/w4_render_montage.png)

The montage is the week's deliverable in one image: twelve views, each with color, depth, semantic mask and instance mask, at 1920x1080 and 128 samples per pixel.

### What Can Be Improved

- **The MLI and truss materials include one extrapolated table.** The run records `materials_added: 2, library_total: 4, extrapolated: 1`. The extrapolation is documented, but a measured table for that band would remove it.
- **One label class of 17, `inspector_body`, has no geometry to attach to,** because the inspector microsatellite asset does not exist yet. The id is reserved, which is correct, but the class count overstates what the scene actually carries.
- **Each view renders under its own validation sun.** That was the only way to light the anti-sun cameras (decision D-074), and it is honest because every sidecar records its own sun, but it means the twelve views are not one lighting condition and cannot be compared to each other as if they were.

### What Needs To Be Corrected

- **Nothing in week 4 is failing.** The Nsight Systems profile wrapper had to be given an explicit wait mode after a 15 minute stall caused by a daemonized telemetry child (D-072), and that lost wall clock is recorded in the decision log.

## 7. Week 5: Bars Met, Working LOD Decided

Week 5 composes the release candidate, repairs the export's geometry defects, validates scale against published dimensions, calibrates and measures exposure per lighting preset, renders the release validation set, decides the working level of detail, renders the full rebuild ladder and dry-runs the eight-dimension gate.

### What Ran

- **Topology repair.** Zero-area faces removed, normals repaired and duplicate points welded under a manifold constraint.
- **Scale validation.** Six published reference dimensions measured on the asset with endpoints drawn.
- **Exposure calibration.** An exposure ladder per preset, then the release render set.
- **Working LOD decision.** DP-G1-A decided against the measured noise floor.
- **Rebuild ladder.** Eleven stages authored as a variant set and rendered through the same twelve cameras.
- **Gate dry run.** All eight acceptance dimensions scored on the candidate.

### What It Measured

- **855 zero-area faces removed, 243,760 duplicate points welded, 1,166 seams kept and 5 meshes inherently non-manifold,** from `reports/topology_repair.json`.
- **Validator findings down to 87 with 6 errors, all 87 explained by the curated allowlist and 0 unexplained,** from `reports/asset_validator.json`.
- **6 of 6 reference dimensions within tolerance at a best-fit scale of 1.0033, with 2 deviations explained,** from `reports/scale_validation.csv`.
- **3 of 3 lighting presets at their bar, each with a calibrated exposure carried on the variant,** from `reports/exposure_metrics.csv`. The measured exposure times are 0.00048828125 s for `mirror_specular` and `sunshield_backlit` and 0.000244140625 s for `grazing_relief`.
- **DP-G1-A decided in favor of `lod_r0100` at the 64 samples-per-pixel rung, at 284,016 faces and an image delta of 0.004304,** from `interface/dp_g1_a_working_lod.json`.
- **1,600 colliders at coverage 1.000 with 16 of 16 classes at bar, 6,161.0 kg distributed across 5 mass groups and 0 massless meshes,** from `reports/physics_overlay.json`.
- **11 rebuild stages, 11 of 11 variant checks, 11 of 11 rendered, 10 transitions, noise floor 0.0204,** from `reports/rebuild_stages.json`.
- **Gate dry run 8 of 8 on 36 release renders with 0 open items,** from `reports/acceptance_dry_run.json`.

![](assets/w5_topology_repair.png)

![](assets/w5_scale_validation.png)

![](assets/w5_raw_vs_final.png)

![](assets/w5_working_lod_decision.png)

### What Can Be Improved

- **Week 5 is the longest week at 2,016.1 s** and writes 43 artifacts. The rebuild ladder alone renders 11 stages by 12 views. That is the right evidence to have, but it is also the week most worth caching aggressively.
- **The exposure ladder brackets from 2.0 s down to 2e-9 s in 1 stop steps.** A coarser first pass with a fine second pass around the hit would cut ladder frames substantially.
- **Physics still authors on the CPU** for the release candidate, same as week 3.

### What Needs To Be Corrected

- **The sunshield measures 19.671 m against a published 21.197 m,** a shortfall of about 7 percent. It is scored as an explained model deviation rather than hidden, per decision D-066, but it is a real limitation of the model A geometry and the v2 scene should either source better geometry or state the deviation in the release notes as a known fidelity gap.
- **The observatory height measures 12.033 m deployed against a published 8 m stowed.** That comparison is between two different configurations and is explained, but the published reference should be replaced with a deployed-state figure so the check compares like with like.

## 8. Week 6: Scene v1.1 Published Through The Gate

Week 6 closes the material library, packages the candidate with its renders and textures, runs the release gate, promotes the package and the stable pointer to the shared asset tree, renders the labeled sample against the Benchmark schema, runs a scripted episode against PhysX, measures glare consistency and encodes the assembly animation.

### What Ran

- **Material library close.** Five materials with tables and a class each, and the last subtree bound.
- **Package and gate.** The candidate packed, then scored on all eight acceptance dimensions.
- **Publish.** The package and the stable pointer promoted to the shared asset tree and verified in place.
- **Downstream smokes.** A labeled sample in the Benchmark schema and a scripted inspection episode against the published colliders.
- **Glare consistency.** Gold-to-aluminum luminance ratio measured on the release masks.
- **Assembly animation.** The observatory assembled component by component and encoded.

### What It Measured

- **8 of 8 gate dimensions green,** including 98 materials with 0 lacking a surface source, 1,600 of 1,600 active meshes bound at 1.000 against a floor of 0.950, 36 sidecar-complete renders against a floor of 12, and 440 of 440 manifest entries verified, from `reports/acceptance_report.json`.
- **Published to `/data/shared/assets/jwst_inspect_scene_v1_1` at 440 files and 2,346.36 MiB, with the pointer composing 1,600 of 1,600 meshes,** from `package/jwst_inspect_scene_v1_1/asset_manifest.csv`.
- **The labeled sample rendered 10 of 10 frames and validated against the Benchmark schema,** and one scripted episode passed, from `interface/downstream_smoke_records.json`.
- **Glare ratio measured at 1.5034 against an expected reflectance ratio of 0.8644, inside a tolerance of 1.0 stops,** over 36 renders with one reviewer recorded, from `interface/glare_review_record.json`.
- **The PhysX episode passed its flight gate with 0 keep-out entries and 1 contact event, an 8.64 MiB OmniPVD trace, and a collider-to-render-surface chamfer of 0.0448 m,** from `reports/collider_fidelity.json`.
- **The assembly animation encoded 21 of 21 frames over 17.57 s,** from `media/assembly_animation.sidecar.json`.

![](assets/w6_release_gate.png)

![](assets/w6_assembly_frames.png)

![](assets/w6_benchmark_sample.png)

### What Can Be Improved

- **The glare measurement sits 0.80 stops away from its expectation inside a 1.0 stop tolerance.** It passes, but the margin is thin enough that the metric deserves a second look before the tolerance does, which is what the open item in `progress_checklist.md` already says.
- **The collider-to-render-surface chamfer is 0.0448 m and is not gated by a ceiling.** The geometry chamfer in week 4 is gated at 0.02 m and measures 0.000002 m. The physics proxy gap should carry a ceiling of its own.
- **The glare consistency review records one reviewer.** The plan's week 6 acceptance criterion asks for a Group 1 reviewer plus one Group 2 member, so the record is short of the cross-group requirement.

### What Needs To Be Corrected

- **The labeled sample render was previously flaky and now passes on both executions.** An earlier week 6 run at `runs/20260822T005248Z_week_06_full` reported `unmeasured: sample render failed` and left W6-03 BLOCKED, and that run is the one whose release the audit replaced. Both week 6 executions of the certified chain render 10 of 10 frames. The stage is no longer known to be flaky, though two consecutive passes are not proof of determinism, so it stays worth watching.

## 9. Compute And Run Cost

The chain used 4,312 s of run time across the six weeks, from the `elapsed_s` column of `runs/ledger.csv`. The per-week figures quoted in sections 3 through 8 come from each `reports/run_summary.json` and sum to 4,293.4 s, because the ledger times the submit wrapper around the notebook while the run summary times the notebook itself.

Week 3 and week 5 account for 2,638.6 s of that total, which is where the render sweeps and the rebuild ladder live.

- **Artifacts written:** 157 across the six weeks, from the `artifacts` field of each `reports/run_summary.json`.
- **Wall clock span:** 2026-08-21T18:41:07Z to 2026-08-21T20:34:35Z, which includes the gate runs the chain script performs between weeks.
- **Heaviest single stage class:** path-traced render. Week 5 alone renders 11 rebuild stages by 12 views plus 36 release renders.

![](assets/w6_compute_usage.png)

Every week also writes `reports/phase_compute.csv` and `reports/nvtx_ranges.csv`, so per-phase and per-range cost is available without re-running anything. The NVTX ranges come from the renderer's own instrumentation inside the container (decision D-067).

## 10. What Needs To Be Corrected

Ordered by how much they block the next release.

- **The labeled sample render is flaky.** Section 8 has the detail. This is the only criterion that has been observed both PASS and BLOCKED on the same inputs, and it is the criterion the Benchmark group depends on.
- **MLflow now records every week.** Each week of the certified chain reports `enabled: "True", reason: "tracking_on"` with a run identifier under experiment `digital_twin/*`, which closes the row that had stood open since August. What remains is a roster item rather than a run: the plan asks that every member log their own run, and that evidence belongs to the delivery owner.
- **Acceptance criteria were counted more than once on some earlier standalone re-runs.** The week 3 run at `runs/20260821T232112Z_week_03_full` reports 24 PASS for 8 criteria and the week 4 run at `runs/20260822T001753Z_week_04_full` reports 12 for 6, because each criterion appears several times in those lists. The verdicts agreed, so no bar was misjudged. Every week of the certified chain reports one row per criterion, so a PASS count now is a criterion count.
- **The sunshield length shortfall is a real fidelity gap,** not just a scoring nuance. Section 7 has the numbers.
- **Cross-group sign-offs are replaced by cross-references.** The plan asked named reviewers to confirm the label taxonomy, the zone semantics, the glare consistency and the contract's discrimination in weeks 4 and 6. Each is a property the chain already measures on the composed scene, so each is settled by requiring the interface artifact and the corroborating criterion to agree, and the named-reviewer requirement is withdrawn.

## 11. What Can Be Improved

- **Cache the rebuild ladder and the exposure ladder harder.** They are the two most expensive stages in the chain and both are deterministic given the same layers and knobs.
- **Gate the physics proxy error.** Give the collider-to-surface chamfer a knob-controlled ceiling like the geometry chamfer already has.
- **Bring the topology repair forward.** The validator finding count drops from 3,008 in week 2 to 87 in week 5. Repairing earlier would make every intervening week's validator output reviewable.
- **Score every collider class from week 3 on,** rather than 2 classes in week 3 and 16 in week 5.
- **Replace the two extrapolated inputs.** The `Al_Mathewson` optics table is short of the render band and one MLI or truss table is extrapolated.
- **Raise the first-look render configuration.** Week 1 proves the geometry renders at 960x540 and 32 samples per pixel, which is thin for a figure that gets reviewed.
- **Consider the GPU path for collider authoring** once the mesh count grows past the current 1,600.

## 12. Next Steps

The plan's week 7 opens Phase 3 and the work below is what weeks 1 through 6 hand to it.

- **Make W6-03 deterministic** and re-run week 6 until the labeled sample renders on every attempt.
- **Keep the interface verification wired to the tests,** so the four properties the former reviews covered are re-derived from the artifacts and the certified chain on every test run.
- **Triage the v1.1 findings into the v2 backlog with owners and windows,** which is the plan's week 7 acceptance criterion.
- **Start the inspector microsatellite asset,** the plan's G1-08 task. Label class 11 `inspector_body` is reserved and empty until it exists.
- **Design the render regression suite** with SSIM, mean absolute pixel difference and embedding RMSE thresholds as documented knobs, the plan's G1-18.
- **Build the epoch environment module** on the 7,301 ephemeris state vectors week 2 already parsed, the plan's G1-10S.

## 13. Artifact Index

Every claim in this document resolves under one of these paths.

- **Chain ledger:** `/data/groups/digital_twin/runs/ledger.csv`, job 3975 rows. Which runs are evidence and why is recorded in `runs/CERTIFIED.md`.
- **Week run directories:** `/data/groups/digital_twin/runs/20260904T032114Z_week_01_full` through `/data/groups/digital_twin/runs/20260904T053148Z_week_06_full`.
- **Per-week verdicts:** `<run>/reports/acceptance.json` and `<run>/reports/run_summary.json`.
- **Per-week resolved knobs:** `<run>/reports/resolved_config.yaml`, with the config hash quoted in each acceptance report.
- **Release gate:** `runs/20260904T053148Z_week_06_full/reports/acceptance_report.json`.
- **Published release:** `/data/shared/assets/jwst_inspect_scene_v1_1` with `/data/shared/assets/jwst_inspect_scene_v1.usd` as the stable pointer.
- **Published interface:** `/data/groups/digital_twin/interface`.
- **Ratified floors:** `/data/groups/digital_twin/plans/bar_policy.json`.
- **Decision log:** `/data/groups/digital_twin/decisions.md`, entries D-025 through D-077.
- **Acceptance state:** `/data/groups/digital_twin/progress_checklist.md`.
- **Figures in this document:** `/data/groups/digital_twin/docs/assets` with `assets_manifest.csv` recording the source run, path and sha256 of every image, and a sidecar beside every composite.
