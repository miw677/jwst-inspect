# Full Run Review v2

> **Superseded on 2026-08-09 by `reviews/full_scientific_review_v4.md`,** which reviews the later and deeper run `20260809T191423Z_full_scientific` under plan revision 5. This document remains the accurate record of run `20260807T191620Z_full_scientific` and of what plan revision 4 changed, and it is the last review written before the defects the v4 review found in resource attribution, render convergence, the physics device, the external render path, report accuracy and frame provenance. Read it for history; read v4 for the current standard and for the seven-item exit gate that replaces this document's gate language.

**Accept run `20260807T191620Z_full_scientific` as the week 1 and 2 technical record under plan revision 4.** Release acceptance stays gated, exactly as the fail-closed gate reports: three states remain open (`scene_release_gate`, `frame_mapping`, `image_quality`), every one owned by scheduled week 3 work, plus review evidence that must be re-recorded against the revision 4 content hashes. The workaround era the v1 review and the 2026-08-06 data audit exposed is closed: every binding comes from the recovered authoring record, the dead-reference stand-in is deleted, the bespoke validator and both validator-for-the-validator control sets are gone, and the delivered stage resolves with zero unresolved dependencies for the first time.

This review supersedes `full_run_review_missing_data.md` (v1). It is written from the artifacts of one uninterrupted batch run: Slurm job 2384 on the admin GPU, 54 of 54 steps, 51:00 wall clock, packaged and verified in the same job, bundle sha256 `53cac8dd36747f6e`, artifact registry coverage 1.000, MLflow parent FINISHED. Every number below names its artifact under `runs/20260807T191620Z_full_scientific/`.

## Contents

- [What Changed Since v1](#what-changed-since-v1)
- [What Worked](#what-worked)
- [What Did Not](#what-did-not)
- [Compliance Walk](#compliance-walk)
- [Acceptance And Gate State](#acceptance-and-gate-state)
- [Next Steps](#next-steps)

## What Changed Since v1

- **The data came back before the methods did.** The 2026-08-06 raw audit recovered the Maya shading network to `/data/shared/raw/jwst_geometry/model_a/shading_network_model_a.json` and restored the exporter's dome-light sidecar, then froze the raw tree root-owned read-only with a sha256 baseline and a daily verify. Plan revision 4 (`plans/digital_twin_plan_rev4.md`, change-control sha `5279257fb4f60db7`) rebaselined the phase on that record: no inference, stand-in, or derivation where a recorded answer exists.
- **Appearance is authored, not guessed.** The ten name-regex binding rules and the hex-decoded constant texture are deleted. The material library reads the recovered record role by role: recorded Blinn eccentricity to roughness, recorded specular colour, the one recorded colour map to `diffuseColor`, bump maps derived to tangent normal maps, and the 38 legacy reflection-environment chains audited and deliberately unbound because RTX path tracing reflects the authored environment (`outputs/reports/material_library.json`, `materials/textures_model_a/binding_audit.csv`).
- **Validation is the NVIDIA engine, in two lanes.** dtkit, its 28 authored-defect negative controls, and the 4 dependency-audit defect controls are deleted, not migrated. The scene contract executes as ten `BaseRuleChecker` rules registered on `usd_validation_nvidia` 1.19.3 in-kernel (graduated to `src/contract_rules.py` with a config JSON for standalone reruns), and the full 60-rule registry runs in the pinned Isaac Sim container over every release stage (`outputs/reports/validator_contract_rules.json`, `outputs/audit/asset_validator_summary.json`).
- **Physics exists.** G1-20 tier 1 shipped inside this run: a rigid body over the flattened stage, a collision approximation on every mesh, the NASA-cited total mass with a documented volume-weighted distribution, and a zero-gravity load-and-step smoke in the container (`usd_files/physics_model_a.usda`, `outputs/reports/physics_report.json`).
- **The run opens with a raw-data gate.** Every consumed file re-hashes against its own manifest row (the archive-chain fallback is retired because the extracted members now carry rows), the recovered record and sidecar are required inputs, and the tree's lock state is printed with the audit.

## What Worked

- [x] **Delivered-stage dependencies, closed.** `UsdUtils.ComputeAllDependencies` on `nasa-jwst-model-a.usdc`: 1 resolved asset, 0 unresolved at both layer and shader level; the flattened release stage carries 0 unresolved of either kind (`outputs/reports/usd_dependency_audit.json`, `material_library.json`). The v1 finding W2-A that failed on the shipped dead reference now passes with the real sidecar on disk.
- [x] **Conversion fidelity, full set.** 13 of 13 maps converted at native resolution with GPU pixel difference 0.0, byte-identical regeneration from the graduated script, 8 of 8 record-required maps bound; colour spaces assigned from recorded roles, not extensions (`materials/textures_model_a/conversion_manifest.csv`).
- [x] **The recovered record joins the stage as predicted.** 45 of 46 recorded shading groups apply (the one absentee is the layered `shld_double` material the glTF export dropped, exactly as the recovery documented); 1,312 of 1,601 meshes join by prim name plus 253 through their bound material, leaving 36 outside the record (Blender startup prims and the untextured default); 38 materials carry role-correct textures through 39 authored `UsdUVTexture` shaders (`material_library.json`, `binding_audit.csv`).
- [x] **Both validator lanes green on what we author.** Contract rules: zero hard fails outside the governed allowlist on the authored scene check. Kit lane: 8 stages against the full 60-rule registry with zero failure-severity issues on the release stages and zero on the delivered source, after this run's own findings fixed our check-stage authoring (typed `Materials` scopes, explicit flat subdivision plus authored normals, `float3` texture outputs).
- [x] **Physics tier 1 at its bar.** 1,600 convex-hull colliders, component-instance coverage 1.000 against the ratified floor 1.000, cited 6,200 kg (stored NASA fact sheet, `docs/refs/nasa_webb_fact_sheet.provenance.txt`) distributed by hull volume with the method printed, diagonal inertia (234, 7558, 7665) kg su^2 about a centre of mass at (-0.631, -0.289, 4.269) su, and a zero-gravity smoke with centre-of-mass drift 0.000e+00 over the full window: `physics_smoke_pass` (W2-M pass; `physics_report.json`).
- [x] **Identity, scale, and visibility hold.** 18 of 18 mirror segments and 5 of 5 sunshield layers on exclusive transformable roots; scale fit 0.9985 meters per unit, 95 percent interval 0.9946 to 1.0002; all six class views over the occupancy floor with matcher precision and recall 1.0 on both instanced classes (`component_instances.json`, `scale_analysis.json`, `class_visibility.json`).
- [x] **Run mechanics.** One sbatch command produced the executed notebook, exports, manifest, SHA256SUMS, verified bundle, and a FINISHED MLflow parent; the kill-and-resume drill (jobs 2377 and 2379 on run `20260807T164409Z_test`) killed a run at 9m45s and the resume restored all four new step checkpoints, skipping 134.5s of validator and 45.6s of smoke work, then completed end to end. Render economics reconfirmed: cold launch median 355.2s, cache-warm 74.2s, persistent frame median 0.626s (`render_baseline_sidecar.json`).

## What Did Not

- [ ] **One coherent finding: record-true materials under v1 lighting fail three display floors.** The physically corrected materials (specular workflow, recorded roughness, normal maps) reflect the near-black environment instead of scattering diffusely, so the baseline subject median luminance measures 9.0 against the ratified floor 18.0, the annotated reference pair measures 4.0 against its floor 8, and the material plates' edge density measures 0.0117 against the floor 0.02 (`render_baseline_sidecar.json`, `material_plates.png.sidecar.json`). This is the glare-and-darkness regime the benchmark exists to study, surfaced the moment the appearance became honest; the flat-colour era had tuned the validation lighting around it. It fails W2-C and W2-G and holds `image_quality_fail`. The fix is G1-04's measured lighting (TSIS-1 sun plus star-map dome with a calibrated exposure preset), scheduled week 3; the floors do not move.
- [ ] **The delivered asset's real gaps, reported bare.** The release pass with no allowlist fails exactly three contract rules on the scene check: `ContractHandednessChecker` (98 meshes under mirroring transforms), `ContractLabelCoverageChecker` (coverage 0.440 against floor 1.0), `ContractUvPresenceChecker` (bound meshes without texture coordinates). All three are delivered-asset properties the G1-02 rebuild owns in weeks 3 to 5; `scene_release_gate` stays honestly failed until then (`validator_contract_rules.json`).
- [ ] **Frame mapping still pending.** The V1/V2/V3-to-stage transform remains unvalidated against an independent attitude reference; machinery exists, the verification is week 3 scope (`frame_transform_tests.json`).
- [ ] **Review evidence must re-record.** W1-D and W2-E review records pin to contract and label stable hashes that changed under revision 4, so they honestly re-opened to pending; W1-A and W2-D member evidence stays pending by owner decision D-007; W2-I re-opens until a reproduction drill binds to this run's bundle.
- [ ] **Sunshield geometry mismatch stands.** The scale study again rejects the published sunshield length-to-width ratio (`geometry_fidelity_shape_mismatch`), reconfirming v1's main geometry finding; the rebuild owns the investigation.

## Compliance Walk

- [x] **Prints:** every new step announces intent, inputs, and knobs before running, streams per-item progress (per-map, per-material, per-rule, per-group, per-smoke-step), and closes with counts, verdicts, paths, and elapsed; the narration layer's banners and heartbeats cover the container lanes.
- [x] **Checkpoints:** all four new steps carry `%%step_checkpoint` contracts and proved restoration in the drill; sub-step caches print their hits (bump-to-normal reuse, per-stage validator reports, warm Kit caches with measured cold-versus-warm deltas).
- [x] **Caching:** no downloads exist; every consumed byte re-hashes against the frozen manifest at the gate, and the environment changed only through the pinned `requirements.txt` (`usd-validation-nvidia==1.19.3`).
- [x] **Structure:** headings, TOC, knobs with source notes in section 4, `moded()` test costs on every new expensive path, imports with role comments, seed 50 throughout, dataframe display, telemetry phases feeding the per-section compute report.
- [x] **GPU discipline:** the run and its inner lanes held only the admin GPU (`--gres=gpu:admin:1`; the capture-lane launcher now uses the overlap-aware resource branch), and the whole pipeline ran under Slurm.

## Acceptance And Gate State

- **Acceptance:** 12 pass, 2 fail (W2-C, W2-G, both the lighting finding), 4 pending (member evidence and re-records), 0 deferred (`outputs/reports/acceptance_week1_2.csv`).
- **Finalized gate:** `release_ready=False` with open states `scene_release_gate`, `frame_mapping`, `image_quality`; hash chain complete, registry coverage 1.000, bundle verified by re-extraction (`bundles/phase1_20260807T191620Z_full_scientific.release_gate.json`).
- **States that held for the first time:** `asset_validator_pass`, `physics_authoring_pass`, `physics_smoke_pass`, `source_stage_dependency_pass`, `conversion_fidelity_pass`, `authored_material_integration_pass`.

## Next Steps

Ordered; each lands per plan revision 4 with its owner, and none is a workaround.

- [ ] **N-01 (G1-04, Michal, week 3):** author the measured lighting environment (TSIS-1 sun, star-map dome, calibrated exposure preset) and close the three display floors with before-and-after histograms; W2-C, W2-G, and `image_quality` gate on it.
- [ ] **N-02 (G1-02, Swapnil with Michal and Seema, weeks 3 to 5):** the hierarchy rebuild owns the three bare release-pass failures: fix the 98 mirroring transforms, label to full coverage, and author texture coordinates where bound meshes lack them; `scene_release_gate` closes when the release pass runs clean.
- [ ] **N-03 (Michal, week 3):** validate the V1/V2/V3 frame mapping against an independent attitude reference at three or more epochs; `frame_mapping` closes.
- [ ] **N-04 (Chenchen and Seema, week 3):** re-record the W1-D and W2-E review evidence against the revision 4 contract and label stable hashes, and run the W2-I reproduction drill against bundle `53cac8dd36747f6e` under a clean non-author account.
- [ ] **N-05 (Michal, weeks 3 to 5):** physics tier 2 per G1-20: refine the mass distribution against per-component references, add the physics stage to the LOD decision, and hand Group 3 the collider set.
- [ ] **N-06 (Seema, week 3):** contract freeze consumes this run's contract-rule and Asset Validator reports plus the recorded review findings, per the plan's week 3 entry criteria.
- [ ] **N-07 (owner):** investigate the sunshield length-to-width mismatch with the rebuild (it is a real geometry finding, not a scale artifact), and keep the recovered record as the reference for any re-export experiment.
