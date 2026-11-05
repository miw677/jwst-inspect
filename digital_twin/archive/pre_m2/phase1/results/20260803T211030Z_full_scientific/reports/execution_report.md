# Phase 1 Execution Report (run 20260803T211030Z_full_scientific)

This report carries every measured exit for run 20260803T211030Z_full_scientific; the plan (digital_twin_plan.md revision 2, sha256 e8f722272b5b2faa) is the immutable baseline and holds no execution data.

## Identity

- **Run:** 20260803T211030Z_full_scientific (full_scientific mode, single GPU profile, seed 50), elapsed 3443.7s.
- **Hashes:** plan e8f722272b5b2faa; config a5aa15fa4d49245d; notebook source 939e490f285a4a4e; input manifest d637ddf77bebe32b.

## Technical States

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

## Measured Acceptance Rows

- **W1-A** (release, pending, owner Arthur): access checklist per member (SSH, JupyterHub, Slurm GPU job, MLflow run); measured 3/6 members show a completed Slurm GPU job since 2026-07-27 and 0/6 show both a GPU job and an MLflow run; members run their own access checklist and provide evidence; review scheduled at the next all-hands (Saturday 08:00 PT)
- **W1-B** (evidence_only, pass, owner Arthur): team infrastructure live: decisions log, checklist, conventions README; measured 3/3 files (existence is evidence, not acceptance)
- **W1-C** (release, pass, owner Swapnil): texture pipeline re-runs end to end with the three-way dependency manifest (regex-derived lower bound); measured authoritative OpenUSD audit: 0 resolved, 1 unresolved layer-level, 0 unresolved shader-level; classified referenced_by_usdc 0, bound_by_authored_material 13, intentionally_unused 0, unresolved 1, run mode full_scientific
- **W1-D** (evidence_only, pending, owner Chenchen, Michal): contract draft reviewed by two non-authors with findings recorded (admin-recorded, not reviewer-authenticated); measured review records not valid yet: reviewed content hash 3cedd031e6661726 does not match this run's b6405d9dfe97fbc7: content drifted after review, gate reopens; reviewed content hash 3cedd031e6661726 does not match this run's b6405d9dfe97fbc7: content drifted after review, gate reopens
- **W1-E** (evidence_only, pass, owner Chenchen): taxonomy v1 defines a class for every planned component (schema definition completeness, floor 1.0); measured definition completeness 1.000 (a class-list property, never scene coverage); vocabulary alignment 0.833; 98 unresolved conflicts queued
- **W2-A** (release, fail, owner Swapnil): G1-01 bar: every referenced texture converted at native resolution with pixel fidelity, attribute checks, and byte-identical script regeneration (floor 1.0); measured required maps converted 13/13, pixel-verified 13/13, authored library binds 1516 mesh(es) with 0 unresolved, regeneration identical 13/13
- **W2-B** (evidence_only, pass, owner Seema, Sarthak): dtkit smoke profile green within the governed allowlist, negative controls failing via exit codes (an expected-gap smoke result, never structural completeness); measured smoke expected_gap_smoke_pass (0 hard fails, exit 0), contract control exit 2, release base release_pass, 28/10 release controls failed as designed
- **W2-C** (release, deferred, owner Sarthak): render baseline measured below 1800s with warm statistics, image quality gates, lane attribution, the isolated spp sweep with confidence intervals, and MLflow logging; measured max launch latency 402.2s, cold median 386.8s against cache-warm 70.8s, renderer median 1.381s per frame per stage-device pair, sweep median at 128 spp 2.241s per frame (isolated methodology), content pass, gates fail; MLflow credentials absent in environment, tracking off for this run and recorded as deferred
- **W2-D** (release, pending, owner Arthur): M1 evidence: Slurm GPU job and MLflow run per member, decision log live; measured 3/6 members show a completed Slurm GPU job since 2026-07-27 and 0/6 show both a GPU job and an MLflow run; members run their own access checklist and provide evidence; review scheduled at the next all-hands (Saturday 08:00 PT); decision log live
- **W2-E** (evidence_only, pass, owner Chenchen): taxonomy alignment session 1 held and recorded (admin-recorded review evidence); measured Chenchen Shen with Yaimara Gonzalez Pineiro (Group 2) on 2026-08-02T21:34:08+00:00 (3 findings, recorded by apmc5 on behalf)
- **W2-F** (evidence_only, pass, owner Sarthak): doctor preflight green for the render lane; measured exit 0
- **W2-G** (release, fail, owner Swapnil, Michal): gold and sunshield maps bound to materials and rendered under RTX path tracing with image quality gates; measured material plates rendered with gates fail; preview-surface tier, MDL library is G1-05 week 3-6 scope
- **W2-H** (evidence_only, pass, owner Seema plus one Group 2 member): gold and sunshield renders reviewed by the named reviewers (admin-recorded); measured Seema Kavatkar with Yaimara Gonzalez Pineiro (Group 2) on 2026-08-02T21:34:08+00:00 (3 findings, recorded by apmc5 on behalf)
- **W2-I** (release, pending, owner Arthur): non-administrator reproduction drill recorded against a current-parameter run and the sharing gate staged; measured drill record not valid yet: drill reproduced run 20260801T214642Z_full, not this run; rerun it against this run's verified bundle after packaging; share.sh staged
- **W2-J** (release, pass, owner Swapnil): component instance identity resolves exactly 18 primary_mirror_segment, 5 sunshield_layer from parameterized material-plus-name rules, each on exclusive transformable roots; measured primary_mirror_segment 18/18, sunshield_layer 5/5; 43 exclusive roots, zero cross-nested, all transformable
- **W2-K** (release, pass, owner Swapnil, Seema): every instanced class is evidenced by a class-targeted render occupying at least 5 percent of frame with every instance separably visible above 64 px; measured 6 view(s), occupancy 7.8 to 21.2 percent, 23/23 instances separable
- **W2-L** (release, pass, owner Seema): the label matcher is scored against an independent material-anchored reference with precision, recall, conflict rate, and unmatched rate reported; measured 2 class(es) scored, precision 1.00 to 1.00, recall 1.00 to 1.00, conflict rate 0.199, unmatched mesh rate 0.562; reviewer verdicts reviewed

## Experiments

- **E1 G1-01 conversion probe** (iterate): stage unresolved 1 layer-level and 0 shader-level; required maps converted 13/13, pixel-verified 13/13; authored material library binds 1516 mesh(es); script regeneration byte-identical 13/13
- **E2 G1-06 validator discrimination** (advance): scene verdict expected_gap_smoke_pass (0 hard fails, exit 0); negative control verdict fail (exit 2)
- **E3 G1-06 render throughput baseline** (iterate): max launch latency 402.2s (ceiling 1800s); cold median 386.8s against cache-warm median 70.8s; renderer median 1.38s per frame from the persistent process across 2 stage-device pair(s); 5 Kit startup(s) total; MLflow credentials absent in environment, tracking off for this run and recorded as deferred
- **E4 semantics bridge for segmentation annotators (smoke evidence, never release acceptance)** (advance): 6 distinct canonical classes, mean labeled pixel fraction 0.0332 across 4 views
