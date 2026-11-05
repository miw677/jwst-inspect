# Digital Twin Phase 1 Technical Review Report

## Technical State Matrix

- **plan_baseline:** plan_baseline_verified
- **technical_preflight:** technical_preflight_pass
- **g1_01_conversion:** g1_01_conversion_fail
- **validator_discrimination:** validator_discrimination_fail
- **configuration_policy:** configuration_policy_verified
- **scene_release_gate:** scene_release_gate_fail
- **scale_validation:** scale_validation_pass
- **scale_anisotropy:** uniform_scale_not_separable_population_underdetermines_axes
- **geometry_fidelity:** geometry_fidelity_shape_mismatch
- **frame_mapping:** frame_mapping_pending
- **hierarchy_instance_counts:** hierarchy_instance_counts_pass
- **class_visibility:** class_visibility_pass
- **label_audit:** label_audit_reviewed
- **hierarchy_rebuild:** hierarchy_rebuild_pending
- **image_quality:** image_quality_fail
- **week2:** week2_not_completed
- **m1:** m1_incomplete
- **release:** release_not_approved

**Release gate at notebook exit:** 4/11 required states hold; packaging decides the rest and finalizes the gate beside the bundle.

**Top blockers:** W1-A (pending); W1-D (pending); W2-A (fail); W2-C (deferred); W2-D (pending); W2-G (fail); W2-I (pending).

![](../figures/registry_coverage.svg)

## 1. Scope and Identity

- **Scope:** Group 1 Digital Twin, Phase 1 weeks 1 and 2 (texture pipeline, contract and taxonomy drafts, structural validation, render baseline, scale and frames, visual validation).
- **Plan revision:** digital_twin_plan.md revision 2, sha256 e8f722272b5b2faa, verification state verified.
- **Run:** 20260803T211030Z_full_scientific (full_scientific mode, single GPU profile, seed 50) on NVIDIA-AI-Workstation, elapsed 3443.7s.
- **Hashes:** config a5aa15fa4d49245d; notebook source 939e490f285a4a4e; input manifest d637ddf77bebe32b; Isaac container fd80247bb92db40c.

Presentation hero deferred to the extended_visuals profile; validation visuals below are the scientific record.

## 2. Plan-to-Execution Status

- **plan_baseline:** plan_baseline_verified (expected e8f722272b5b2faa)
- **technical_preflight:** technical_preflight_pass (doctor exit, integrity re-hash, smoke validator, negative controls)
- **g1_01_conversion:** g1_01_conversion_fail (required maps 13/13 converted, pixel 13/13 bit-exact, 1 unresolved stage dependency after authoring)
- **validator_discrimination:** validator_discrimination_fail (contract control exit 2, release base release_pass, 10 authored release controls)
- **configuration_policy:** configuration_policy_verified (22 ratified floors checked against the effective knobs, policy 03e99ec46395d0c3)
- **scene_release_gate:** scene_release_gate_fail (release profile exit 2, failing checks L01, SC01, C-secondary_support_strut, C-secondary_mirror, C-star_tracker, C-backplane)
- **scale_validation:** scale_validation_pass (best fit 0.9985 (cluster CI 0.9946-1.0002) from plane-fit and hull landmarks, worst admissible residual 0.39%, holdout ok True)
- **scale_anisotropy:** uniform_scale_not_separable_population_underdetermines_axes (F 7.03 p 0.0070 at alpha 0.05; axes below the leverage floor: x)
- **geometry_fidelity:** geometry_fidelity_shape_mismatch (2 landmark(s) failed a scale-free shape check: sunshield deployed length, sunshield deployed width)
- **frame_mapping:** frame_mapping_pending (machinery dual-implementation verified; V1/V2/V3 stage mapping unresolved)
- **hierarchy_instance_counts:** hierarchy_instance_counts_pass (primary_mirror_segment 18, sunshield_layer 5 from material-plus-name rules, 43 exclusive transformable roots)
- **class_visibility:** class_visibility_pass (6 class-targeted views, 23/23 instances separably visible)
- **label_audit:** label_audit_reviewed (matcher precision 1.00 to 1.00 against the material-anchored reference, conflict rate 0.199, unmatched mesh rate 0.562)
- **hierarchy_rebuild:** hierarchy_rebuild_pending (2697 unmatched prims and the zero-evidence classes belong to G1-02 (weeks 3-5))
- **image_quality:** image_quality_fail (per-view gates: baseline False, plates False, safety view False)
- **week2:** week2_not_completed (open release rows: W2-A, W2-C, W2-D, W2-G, W2-I)
- **m1:** m1_incomplete (open release rows: W1-A, W2-A, W2-C, W2-D, W2-G, W2-I; evidence_only rows never count)
- **release:** release_not_approved (decided by outputs/reports/release_gate.json after packaging; notebook-side states not at a pass value: g1_01_conversion, scene_release_gate, frame_mapping, image_quality)

## 3. Key Findings

- Scale measured from geometry, not bounding boxes: best-fit metersPerUnit 0.9985 (cluster bootstrap 95 percent CI 0.9946 to 1.0002) against authored 1.0, which agrees within 5%; state scale_validation_pass, geometry fidelity geometry_fidelity_shape_mismatch.
- Component identity is separate from class: 18 primary_mirror_segment, 5 sunshield_layer resolved from material-plus-name rules on 43 exclusive transformable roots, evidenced by 6 class-targeted renders (class_visibility_pass).
- The release profile of dtkit fails the authored scene as expected this phase (exit 2; failing: L01, SC01, C-secondary_support_strut, C-secondary_mirror, C-star_tracker, C-backplane); the smoke profile passes only through the governed allowlist and never feeds release acceptance.
- Launch cost and render cost are now separate measurements from separate instruments: the 9-milestone waterfall puts a cold launch at a median 386.8s and a cache-warm launch at 70.8s to first written frame, while the persistent renderer inside that same process costs 1.381s per frame, so one warm launch is worth 51 frames of rendering.
- The isolated render sweep (fixed subframes, capture-on-play off, accumulation restarted by the orchestrator on every step) measures 2.241s median per frame at 128 spp and 1920x1080; medians are reported per stage and per device, never pooled across two different products.
- Canonical one-class-per-prim semantics eliminated compound segmentation labels; multi-view pixel coverage is 0.0332 across 4 views (smoke evidence; the rebuild owns coverage).

## 4. Failed and Open Bars

- **W1-A** (release, pending): 3/6 members show a completed Slurm GPU job since 2026-07-27 and 0/6 show both a GPU job and an MLflow run; members run their own access checklist and provide evidence; review scheduled at the next all-hands (Saturday 08:00 PT)
- **W1-D** (evidence_only, pending): review records not valid yet: reviewed content hash 3cedd031e6661726 does not match this run's b6405d9dfe97fbc7: content drifted after review, gate reopens; reviewed content hash 3cedd031e6661726 does not match this run's b6405d9dfe97fbc7: content drifted after review, gate reopens
- **W2-A** (release, fail): required maps converted 13/13, pixel-verified 13/13, authored library binds 1516 mesh(es) with 0 unresolved, regeneration identical 13/13
- **W2-C** (release, deferred): max launch latency 402.2s, cold median 386.8s against cache-warm 70.8s, renderer median 1.381s per frame per stage-device pair, sweep median at 128 spp 2.241s per frame (isolated methodology), content pass, gates fail; MLflow credentials absent in environment, tracking off for this run and recorded as deferred
- **W2-D** (release, pending): 3/6 members show a completed Slurm GPU job since 2026-07-27 and 0/6 show both a GPU job and an MLflow run; members run their own access checklist and provide evidence; review scheduled at the next all-hands (Saturday 08:00 PT); decision log live
- **W2-G** (release, fail): material plates rendered with gates fail; preview-surface tier, MDL library is G1-05 week 3-6 scope
- **W2-I** (release, pending): drill record not valid yet: drill reproduced run 20260801T214642Z_full, not this run; rerun it against this run's verified bundle after packaging; share.sh staged

## 5. Texture Conversion

- Authoritative OpenUSD audit of nasa-jwst-model-a.usdc: 1 layer(s), 0 resolved asset(s), 1 unresolved layer-level, 0 shader asset input(s) with 0 unresolved. Classification: referenced_by_usdc 0, bound_by_authored_material 13, intentionally_unused 0, unresolved 1.
- Conversion: required maps 13/13; pixel-verified 13/13 at tolerance 0.0; regeneration byte-identical 13/13; channel, orientation, colour space, and HDR-range checks pass; per-file license and source URL recorded.
- Authored material library `model_a_materials.usda` binds 1516 mesh(es) through UsdUVTexture with explicit colour spaces and resolves the one dead reference the delivered stage shipped; composed stage unresolved count is 0.
- Dependency-audit negative controls (unresolved_shader_asset, unresolved_reference, unbound_material, missing_uv_primvar) each authored a real defect into a throwaway stage and were caught by the resolver path itself.

## 6. Taxonomy and Ambiguity

- Definition completeness 1.000; vocabulary alignment 0.833; 2697 unmatched prims; 98 conflicts in the review queue (unresolved, never tie-broken); seeded manual audit sample exported (40 rows requested).

## 7. Structural Validation and Negative Controls

- Smoke: expected_gap_smoke_pass (exit 0), geometry label coverage 0.440 within the governed allowlist; mutated-contract control exit 2.
- Release: synthetic compliant base release_pass; all 10 authored defect controls exit nonzero; real scene release gate fail (exit 2).

## 8. Scale and Frames

- Landmarks are geometric constructions (plane fit, projected convex hull, rotating-caliper minimum width) recorded in outputs/reports/scale_analysis.json: 19 admissible fit ratios across 2 families, 1 rejected by a scale-free shape check, holdout sunshield deployed width within tolerance: True.
- Per-axis model: x 0.8906 at 1.1% leverage, y 1.0008 at 49.4% leverage, z 1.0009 at 49.5% leverage; F 7.03 p 0.0070; state uniform_scale_not_separable_population_underdetermines_axes.
- Frame machinery dual-implementation agreement 2.2e-16; observatory-to-stage mapping pending; zones stay design hypotheses.

![scale residuals](../figures/scale_residuals.png)

Figure: landmark residuals at the best fit with the tolerance band, and the per-axis fit with each axis's leverage (sidecar outputs/reports/scale_analysis.json).

## 8b. Component Instances

- Instance identity from parameterized material-plus-name rules: 18 primary_mirror_segment, 5 sunshield_layer against required 18 primary_mirror_segment, 5 sunshield_layer; 43 exclusive transformable roots, zero cross-nested.
- Label matcher scored against the independent material-anchored reference: precision 1.00 to 1.00, recall 1.00 to 1.00, conflict rate 0.199, unmatched mesh rate 0.562.
- Class-targeted views: primary_mirror_segment at 21.2 percent of frame, 18/18 instances separable; sunshield_layer at 10.8 percent of frame, 5/5 instances separable; spacecraft_bus at 8.1 percent of frame, 0/0 instances separable; instrument_housing at 13.1 percent of frame, 0/0 instances separable; high_gain_antenna at 8.3 percent of frame, 0/0 instances separable; truss at 7.8 percent of frame, 0/0 instances separable.

![class targeted views](../figures/class_targeted_views.png)

Figure: one framed render per instanced class with measured occupancy and instance separability (sidecar outputs/reports/class_visibility.json).
## 9. Render Latency Distributions

- **NVIDIA RTX PRO 6000 Blackwell Workstation Edition at 16 spp:** median 0.334s over 3 block(s) and 60 frames, p95 0.382s, between-block cv 0.01, CI 0.330 to 0.335s, 146.3 J per frame
- **NVIDIA RTX PRO 6000 Blackwell Workstation Edition at 32 spp:** median 0.606s over 3 block(s) and 60 frames, p95 0.661s, between-block cv 0.00, CI 0.603 to 0.607s, 271.1 J per frame
- **NVIDIA RTX PRO 6000 Blackwell Workstation Edition at 64 spp:** median 1.141s over 3 block(s) and 60 frames, p95 1.202s, between-block cv 0.01, CI 1.128 to 1.145s, 520.5 J per frame
- **NVIDIA RTX PRO 6000 Blackwell Workstation Edition at 128 spp:** median 2.241s over 3 block(s) and 60 frames, p95 2.318s, between-block cv 0.02, CI 2.194 to 2.282s, 1030.2 J per frame

![render sweep](../figures/persistent_render_sweep.png)

Figure: isolated spp sweep with bootstrap confidence intervals (run 20260803T211030Z_full_scientific, config a5aa15fa4d49, sidecar outputs/reports/persistent_render_sweep.json).

## 10. Compute and Resources

![compute](../figures/compute_usage_timeseries.png)

Figure: job-attributed use and capacity-normalized host pressure (run 20260803T211030Z_full_scientific, config a5aa15fa4d49, sidecar outputs/figures/compute_usage_timeseries.png.sidecar.json).

## 11. Reproducibility and Artifacts

- Run isolation: fresh runs/20260803T211030Z_full_scientific staging; 454 registry rows with producer, sources, parameter hash, and timestamps; deliverables validated by provenance, never existence.
- Checkpointing: per-frame capture checkpoints with a kill-and-resume drill (1 frames resumed after SIGTERM without recomputation).
- Tracking: credentials absent in environment, tracking off for this run and recorded as deferred.
- Packaging order: executed notebook, HTML, and review PDF first, then the final manifest, SHA256SUMS, bundle, detached hash, extract-verify, and finally the release gate (src/package_run.py).
- Release authority: outputs/reports/release_gate.json is the only input a promotion reads. At notebook exit 4 of 11 required states hold, 3 are deferred to packaging, and the gate is closed; promote.sh refuses a closed gate, a run-id mismatch, an incomplete hash chain, or any release row that is not pass.

## 12. Required Next Actions

- promote the authored material library into the release scene graph so downstream stages consume bound maps rather than untextured surfaces; owner Swapnil, week 3
- member evidence: 3/6 members show a completed Slurm GPU job since 2026-07-27 and 0/6 show both a GPU job and an MLflow run; members run their own access checklist and provide evidence; review scheduled at the next all-hands (Saturday 08:00 PT)
- sunshield geometry: the membrane stack's principal aspect misses the published length over width, so no uniform scale reconciles it; re-author or re-source the membranes in the rebuild; owner Swapnil with Michal, weeks 3-5
- anisotropy identifiability: uniform_scale_not_separable_population_underdetermines_axes; the segment population leaves x under the 5% leverage floor, so G1-02 adds off-plane landmarks before any per-axis claim; owner Swapnil
- frame mapping: resolve the V1/V2/V3-to-stage axis mapping and verify the transform against an independent attitude reference at three epochs; owner Michal
- scene release gate: 17 failing release checks (L01, SC01, C-secondary_support_strut, C-secondary_mirror, C-star_tracker, C-backplane) are the rebuild's checklist
- reviewer-authenticated review records to replace admin-recorded evidence; owner Arthur
- archive a test-mode and a full_scientific-mode run from clean staging as the two-mode evidence pair

## 13. Visual Evidence Appendix

![sensor mosaic](../figures/sensor_mosaic.png)

Figure: multi-view sensor mosaic (run 20260803T211030Z_full_scientific, config a5aa15fa4d49, sidecar outputs/figures/sensor_mosaic.png.sidecar.json).

![baseline frames](../figures/render_baseline_frames.png)

Figure: validation renders with image quality gates (run 20260803T211030Z_full_scientific, config a5aa15fa4d49, sidecar outputs/figures/render_baseline_frames.png.sidecar.json).

![render mode comparison](../figures/illustrative_render_mode_comparison.png)

Figure: illustrative render-mode comparison, not an autonomy or reliability measurement (run 20260803T211030Z_full_scientific, config a5aa15fa4d49, sidecar outputs/reports/illustrative_render_mode_comparison.json).

![provenance](../figures/provenance_graph.png)

Figure: provenance DAG with registry checks (run 20260803T211030Z_full_scientific, config a5aa15fa4d49, sidecar outputs/figures/provenance_graph.png.sidecar.json).
