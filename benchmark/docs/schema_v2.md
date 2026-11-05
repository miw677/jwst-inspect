# Synthetic schema v2 and canonical generation

The active implementation is `benchmark/src/generation`. Both retained Factory folders are historical/reference implementations, not alternate entry points for this walkthrough.

## Reconciled fixes
- Ported the no-op viewport resolution guard and capture permissions from `12_synthetic_data_factory`.
- Canonical component-class ordering was already implemented in `factory/class_labels.py`; preserved.
- Preserved the advanced Factory's per-frame seed sequence: `frame_indexed_v1`, base `seed + frame_index * 10000`, light offset 1000, camera offset 2000. Both global random and dedicated RNG streams are reseeded. The older Factory uses a different string-seeded sequence; this is intentionally not silently substituted.
- New G1 preparation always enables per-frame reseeding. Checkpoints hash all eight core frame artifacts and are committed atomically after capture. Resume verifies run/config/scene identity and requires seeded counterfactual mode; incomplete frames are regenerated. The original run manifest is preserved, and concurrent launcher execution of one bundle is rejected.

## Contract and validation
`interface/synthetic_schema_v2.json` describes G1 scene `jwst_inspect_scene_v1_1`, semantic contract `semantic_labels_v1`, frame records, paired RGB records, segmentation sidecars and run manifests. Frames carry scene/contract hashes, exact versions and seed strategy. Sidecars carry exact component names, stable `contract_id`, and separate coarse `group2_mask` families. Colors are display encodings, not numeric semantic IDs. Unknown/coarse aliases cannot replace component labels. Unobserved declared classes need not occur in each view; an observed unmapped pixel still fails nominal validation.

Frozen v1 is unchanged. Disabled material randomization is represented by an empty record, consistent with real G1 outputs; it does not mean missing source materials. Existing nominal checks still cover masks/depth/bboxes/images. Schema validation adds structural, provenance and cross-file checks, and its failure now fails the launch.

This is the nominal G1 image-dataset contract, not the complete A3 sensor packet: observation timestamps, calibrated measurement/noise definitions, privilege register, safety-zone geometry and downstream consumption remain separate acceptance work. No claim of retroactively fixing earlier datasets.

## Execution
Open `../notebooks/group1_generation_walkthrough.ipynb` from the Git Temu checkout. It prepares an immutable source snapshot, pins schema/contract/config hashes, submits 30 frames via Slurm using Isaac Sim 6.0.1, validates four reports and displays sample views. New bundles and outputs live under `/data/scratch/<user>/benchmark/scene_check/<attempt>/`; retain accepted evidence through the team records workflow, not Git. Existing historical runs are not moved.

CPU regression tests cover seed stream independence, incomplete/corrupt checkpoints, incompatible resume and schema rejection. The small GPU interruption/restart check is recorded below; it verifies resume integrity but does not establish rendered byte identity. Executed notebook outputs remain outside Git.

## Group 1 materials are retained and recorded
G1 authored materials and binding preservation were already used in job 5595 and remain unchanged. The frame `materials` field records randomization only; `{}` is expected when disabled. It is not the source material library.

V2 additionally pins the original `material_library_v1.json` by version and SHA-256, retaining its named materials and `applies_to_class` mappings. Each frame references the existing `ingestion_live.json` by hash. That inventory records the actual mesh/subset bindings for allPurpose, preview and full, with component labels and subset face indices. Both documents are schema-validated. G1 intended measured-material mappings are kept distinct from actual composed bindings; discrepancies are not silently rewritten or declared physically calibrated.

## A3 acceptance crosswalk (not a closure claim)
Source: updated CPA A3a/A3b and current project_alignment.md G2-01/G2-16.

| Required result | Current implementation / remaining gap |
|---|---|
| Versioned schema, migration notes and rejecting validator | Implemented for nominal G1 frames, pairing, semantic IDs and material provenance; v1 remains unchanged |
| Valid and invalid examples | [Authored fixtures](../interface/fixtures/schema_v2/README.md), plus runtime validator regression test |
| Field/privilege register | [Draft register](../interface/field_privilege_register_v2.json) inventories current output families and proposed restrictions. Not a complete approved per-field measurement contract |
| Required units, frames, provenance and use for every field | Partial: inherited definitions plus current field-family register; sensor calibration, transforms and full required-field inventory need reconciliation |
| Observation/label separation, temporal IDs, latency and masks | G2-16 v1 contracts define an interface-approved incomplete packet revision and consistency rules. Current frames remain independent randomized views, not timed sensor episodes |
| Reject wrong dimensions / invalid labels / missing required fields | Nominal and schema validators; rejecting fixtures cover component IDs and inconsistent frame identity |
| Reject future/inconsistent timestamps and forbidden inference fields | Implemented in `validate_g2_16_contract.py` with an observation-only mission-packet fixture; Group 3 loader integration remains pending |
| Published-scene 10-frame Group 3 consumption smoke | Not executed. A 30-frame generator smoke does not substitute for it |
| Schema/register/sample and evidence ledger handoff | Linked here and in recovery ledger; publication and consumer acceptance remain pending |

The Group 1 source remains unchanged. This update does not reinterpret frame indices as timestamps. G2-16 is an incomplete interface revision pending Group 3 receiver acceptance; actual synchronized histories remain G2-18 work, and downstream operational receipt remains separate.

## Settings carried forward
The successful 5595 nominal run used 1024x1024 source lighting with sequential RNG. The earlier lighting controller used 1080x1080, per-frame reseeding, 128 PT samples, denoiser off and Isaac 6.0.1; its 25% Sun / 5%-of-source-Sun fill case remains a diagnostic overlay, not adopted physical lighting. The current nominal check retains source lighting and 1024 resolution, but enables per-frame reseeding, so seed 50 no longer means the same 30-view sequence as job 5595. Dedicated camera rig/target guard, class ordering and material preservation remain in the canonical code. No brightness threshold is relaxed.

Both active historical pipeline/lighting notebooks now pass their scratch bundle roots to the same canonical preparation helper and discover results under each bundle's output root. Their preserved saved outputs remain historical evidence, not execution of the updated cells.

## Validation recorded September 20, 2026
Workstation job **5775**, run `run_20260920T041800Z_299530`, generated all 30 frame artifact sets and 30 completion checkpoints. Schema v2 (including material library/binding references) passed; ingestion preserved 1,600 meshes and passed 5,127 binding checks with zero issues. The reused material audit reproduced 2,832 matching rows and 2,295 without a declared expectation, with no mismatches/unbound rows; its `needs_review` scope remains unchanged.

**The overall run failed:** frame 0022 failed the unchanged RT nonblack-content floor. The earlier candidate job 5774 failed on the same frame (0.457% nonblack versus required 0.5%). Complete files and valid schema do not imply acceptable image content. No image-quality, full A3, or resume-equivalence acceptance is claimed. CPU checks: 16 generation/schema/material tests, four QA/routing tests, and 38 layout pairs passed. The final runtime Python and schema hashes match the job 5775 snapshot; later edits were documentation, authored fixtures/register and notebook caller routing.

## Integration with PR 45

Canonical main `9911c33` is merged into this branch as `15ea318`. Preparation retains private scratch defaults and pinned semantic/material contracts while supporting `--work-dir`, `--output-root`, and `--resolution`. Both resume layers now require all eight core artifacts and matching checkpoint hashes; a nonempty RGB/mask/depth subset cannot bypass incomplete metadata. The launcher retains identity checks, locking and schema validation alongside the cache and Slurm-step options. Canonical colors are set after loading the semantic adapter so that assignment cannot discard the setting.

Evidence root: `/data/scratch/chuang/benchmark/merge_pr45/20260920T205339Z_8742ca`. `integration_summary.json`, `preparation_checks.json`, the job logs and per-run reports contain the verdicts; `resume_test.py` records the controlled interruption procedure. These are small integration tests, not G2-02/G2-04 closure or a lighting correction.

- Fresh job 5921: four frames at 1080x1080; ingestion, nominal artifacts, schema and all checkpoints pass.
- Job 5922: deliberately cancelled after frame 0 had an atomic completion checkpoint. Job 5923 resumed the same run, left that frame's core hashes and modification times unchanged, completed the remaining frames, and passed all launch validators.
- Job 5924: two frames at 1932x1080 via the resolution override; actual RT/PT/mask/depth dimensions, ingestion, nominal artifacts, schema and checkpoints pass. The diagnostic preview shows corresponding silhouettes; this is not a calibrated reprojection test or a full camera-model acceptance claim.
- Job 5925: combined two-environment suite reports 119 passed, zero failed and zero skipped. Four QA/routing tests also pass. Scratch-path rejection tests refuse shared destinations and traversal outside our scratch root.
- The separate fresh and interrupted/resumed runs have matching camera records and byte-identical semantic masks, class sidecars and depth for all four frames. Neither RT nor PT RGB is byte-identical for any of those four frames. Exact RGB regeneration remains unmet; no tolerance or image-quality threshold is changed.

The fresh and rectangular checks retain QA previews; the interruption/resume check exercises `FACTORY_SKIP_QA_PREVIEWS=1`. Optional preview omission does not remove required artifacts. All run outputs remain in private scratch; no dataset publication is claimed.

## Fresh RGB study and actual-launch rejection

[The new matched 200-frame run](rgb_200_and_a2_run.md), job 5950, passes ingestion,
nominal/schema validation and all core-output checkpoints. The separate unchanged
RGB quality check, job 5953, passes 133 frames and flags 67; overall RGB quality
therefore fails under these provisional rules. This is not a threshold change.

[A2 jobs 5951 and 5952](a2_launch_rejection.md) prove a valid one-frame control and
actual-launch rejection after a required frame ID is removed from a fresh test
output. Renderer/nominal exits stay zero, schema exit is one, and launch status is
fail for the deliberately invalid case. Test receipts, outputs and source hashes
are retained with the new study. A3 contract/consumer acceptance remains separate.

## Class coverage has two denominators

`semantic_labels_v1` declares **17** classes. The G1 adapter
(`group1_semantic_adapter_jwst_inspect_scene_v1_1.yaml`) maps **16** of them. The
difference is `inspector_body`, which is not present in this scene, so no G1 run can ever
observe all 17. A 1,000-frame pilot at 1920x1080 observed 16/16 adapter classes.

State which denominator a coverage claim uses. Read against the contract, a complete G1
run looks like 16/17 and invites a reader to hunt a missing class that was never in the
scene. The schema already allows this: unobserved declared classes need not occur, while
an observed unmapped pixel still fails.

Sidecar class names are checked twice, and the two checks are not redundant. The JSON
Schema enumerates every class as a const `class`/`contract_id`/`group2_mask` triple, so a
misspelled or wrongly-numbered label fails there. The Python check in
`validate_schema_v2.py` compares against the contract *file*, which catches the case the
schema cannot see: a class the schema permits that the contract does not declare, or
declares with a different id. That is drift between two documents that have to agree.

## A3a draft contract extension

See the [A3a contract guide and smoke evidence](a3a_acceptance_and_smoke.md) for the versioned field/privilege register, shared examples, temporal profiles, opt-in published inspector camera mapping and selected 30-frame evidence. [Research notes](a3_contract_research.md) explain the design. The nominal v2 validator and legacy preparation defaults remain unchanged. A1 stays accepted; A3a field/privilege agreements, A3b handoff and B1 repeatability remain distinct. Image-quality assessment is not part of this A3 smoke.
