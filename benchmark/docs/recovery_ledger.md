# G2-15 — Recovery, Canonical Generator, and Evidence Ledger

Maintainer: Crystal Huang. Assessment date: 2026-09-20.

This is the recovery evidence entry point for **G2-15** in *Physical AI Project
Alignment — Review Draft*, v1, pages 63–64. It records the selected generator,
source map, legacy-task evidence and remaining acceptance tests. The published
package is partial evidence for the broader milestone. Crystal confirmed CPA A1
acceptance; expanded contracts and downstream handoff/access are separate work.
Related schema, measurement and release work is mapped below to its own
alignment-plan milestone.

## Selected baseline and source map

The selected implementation is Arturo's advanced Factory, organized under
`benchmark/src/generation/`. Source revision **d1c6eef** was exercised by job
**5595**. The evidence notebook was committed as **da0cd8b**; later notebook
organization does not retroactively change the executed revision.

| Function | Current tracked location | Scope |
|---|---|---|
| Factory implementation | [generation/factory](../src/generation/factory/) | Reusable modules for scene loading, cameras, semantic labels, materials, lighting, randomization, rendering and output metadata |
| Preparation | [prepare_group1_shared_run.py](../src/generation/prepare_group1_shared_run.py) | Creates a run-specific source snapshot, camera overlay, semantic rules and resolved configuration before submission |
| Generation | [generate_dataset.py](../src/generation/generate_dataset.py) | Starts Isaac Sim, loads the scene, applies semantics, checks ingestion and generates the configured frames |
| Slurm launch | [group1_review.sbatch](../sbatch/group1_review.sbatch) / [host launcher](../src/generation/run_shared_job.py) | Requests Slurm resources, verifies copied source hashes, runs the generator and records validation results |
| Semantic adapter | [semantic_contract_adapter.py](../src/generation/semantic_contract_adapter.py) | Reads Group 1’s authored component classes and generates Factory path rules that reproduce those labels |
| Nominal validation | [validate_group1_sample.py](../src/validation/validate_group1_sample.py) | Checks expected output counts, image content, mask-to-class decoding and finite depth; does not enforce the complete schema |
| Schema | [schema v2](../interface/synthetic_schema_v2.json), [acceptance crosswalk](schema_v2.md), [privilege register](../interface/field_privilege_register_v2.json), [observation contract](../interface/observation_contract_v1.json), [temporal contract](../interface/temporal_contract_v1.schema.json) | Canonical G1 nominal frame/label/material contract plus an interface-approved incomplete G2-16 packet revision; Group 3 receiver acceptance remains open. Frozen [v1](../interface/synthetic_schema_v1.json) is preserved. |
| Schema enforcement | [validator](../src/validation/validate_schema_v2.py), [valid/rejecting examples](../interface/fixtures/schema_v2/README.md) | Called by the actual host launcher; schema failure fails the run |
| Current integration walkthrough | [G1 schema-v2 walkthrough](../notebooks/group1_generation_walkthrough.ipynb) | Canonical generator, existing material-class reconciliation, 30 frames, reports and visual review; not A3 closure |
| Sample card | [30-frame data card](../interface/data_card_group1_nominal_30.md) | Describes the earlier 30-frame sample’s inputs, render settings, outputs, reviewed views and known limitations; the source-relocation smoke has a separate evidence record |
| Execution / presentation | [pipeline walkthrough](../notebooks/pipeline_walkthrough.ipynb) / [semantic evidence](../notebooks/g2_04_1_acceptance_walkthrough.ipynb) | Pipeline notebook prepares and submits a run; semantic walkthrough explains saved adapter rules, label preservation and mask evidence without generating data |
| Perception and metrics | [perception](../src/perception/) | Segmentation training and evaluation, shared metrics and renderer fidelity analysis; model acceptance is separate from generator validation |
| Comparison and telemetry | [validation](../src/validation/) | Dataset comparison, sensor-fixture math, material audits, GPU sampling and MLflow logging; each tool has its own validation scope |
| File migration integrity | [copy manifest](../qa/layout_copy_manifest.json) | Maps original files to reorganized locations and records hashes so copied or moved source can be checked |

[12_synthetic_data_factory/](../12_synthetic_data_factory/) and
[factory-advanced-engineering-baseline/](../factory-advanced-engineering-baseline/) remain
preserved. The original episode generator is retained under
[legacy/](../src/generation/legacy/). Earlier schema-validation and coverage work
on `chuang/g2-04-dataset-validator` at `6b13b6e` is a reuse candidate; no branch-only
file is needed to read the core evidence linked here. Current owner work on other
branches must be reconciled before assuming that a missing result means no work exists.

The separate `chuang/purpose-based-dev-runs` branch changes development output
routing and indexing. Its local tests and read-only preview are **not** a new
live result. It is not a prerequisite for reviewing the recorded source-relocation evidence against d1c6eef.

## Launcher ownership and drift checks

The selected path for new Group 1 nominal and lighting runs is
`benchmark/src/generation/`, with configuration templates in `benchmark/configs/`.
Both active execution notebooks prepare this code into retained source bundles.
The following older sampler workflows retain their own provenance and are not
alternate canonical launchers:

| Job entry point | Source actually executed | Status |
|---|---|---|
| [Group 1 launcher](../sbatch/group1_review.sbatch) | Prepared `source/benchmark/src/generation/` | Selected nominal and lighting path; lighting notebook routing changed after job 5595 and awaits its own smoke |
| [Original sampler drill](../sbatch/gpu_sampler_drill.sbatch) | `12_synthetic_data_factory/scripts/generate_dataset.py` | Historical generator/retry workflow |
| [Advanced sampler drill](../sbatch/gpu_sampler_drill_advanced_factory.sbatch) | `factory-advanced-engineering-baseline/scripts/generate_dataset.py` | Retained advanced-Factory drill; not yet migrated |
| [Sampler smoke](../sbatch/gpu_sampler_smoke_test.sbatch) | `/data/groups/benchmark/synthetic_data_factory/scripts/generate_dataset.py` | Historical external live tree; not covered by repository copy hashes |

Git Temu is the current forge; see [team governance](governance/gittemu.md). The local [layout check](../qa/check_layout.py) verifies 38 recorded source/destination pairs. Factory sources moved under `benchmark/` in PR #43; canonical destination changes are intentional and recorded in the copy manifest. Historical source revisions remain pinned. Current-branch forge CI must still run after push; local tests are not a forge CI result.

## Current deadline status

Crystal confirmed CPA A1 acceptance on September 20. The broader G2-15 and
later milestone gaps below remain separate; they do not reopen A1.

[Fresh RGB and A2 execution](rgb_200_and_a2_run.md) records the new matched
200-frame run, the actual-launch invalid-record test and retained evidence.
A2 control job 5951 passed; job 5952 proved actual-launch rejection of a missing required frame field. The fresh 200-frame run passed nominal/ingestion/schema checks and all 200 checkpoints; provisional RGB quality passed 133 frames and flagged 67 (overall fail). Evidence is retained with hashes and team-read ACLs. A3a/A3b will proceed in separate PRs.

## Current schema-v2 integration result

Job **5775** generated 30 complete frame sets. Schema v2 and live ingestion passed (1,600 meshes, 5,127 binding checks, zero issues), while nominal RGB content failed on frame 0022. Overall launch status is **fail**, not accepted. The reused material-class audit matches the earlier result: 2,832 matches, 2,295 not specified, no mismatches/unbound bindings. See [implementation and A3 acceptance crosswalk](schema_v2.md). Checkpoint support is implemented and CPU-tested. Later small interrupted/resumed GPU validation passed for core artifacts; RGB was not byte-identical. See [the PR45 integration results](schema_v2.md#integration-with-pr-45). Executed evidence remains in the operator's scratch pending retention/publication; this paragraph is not a release receipt.

## Evidence ledger

| ID | Evidence | Result and boundary |
|---|---|---|
| E01 | [Schema v1](../interface/synthetic_schema_v1.json), [freeze notes](schema_v1.md), [decision log](../decisions.md) | September 3 structural freeze for the earlier Factory/stub scope. Not an expanded observation or safety-zone contract. |
| E02 | [Nominal Group 1 sample card](../interface/data_card_group1_nominal_30.md) | Job 4943, source 3dea6ee, 30 nominal frames; four recorded visual views. Does not certify full-output release acceptance. |
| E03 | [Committed ingestion report](evidence/g2_04_1_ingestion_validation.json), [method](semantic_integration.md#ingestion-verification) | Separate run run_20260916T142655Z_a5ece6: 1,600 meshes, 5,127 binding checks, zero issues. Not retroactive evidence inside job 4943. |
| E04 | [Factory source-relocation smoke evidence](evidence/a1_layout_smoke_5595.md) | End-to-end check that the reorganized Factory prepares a bundle, launches, preserves scene labels/bindings and produces a valid 30-frame nominal sample. Records report locations, provenance, hashes and a reviewed frame. |
| E05 | [Historical regeneration decision](../decisions.md) | September 4 older-Factory 1,000-frame pairs: recorded 7,998/8,000 tiered checks. RGB tolerance is not byte identity; does not transfer to the current Factory. |
| E06 | [Historical comparison summary](evidence/archive/renderer_comparison_summary.md) | Outside this MR’s review scope; reconcile with Arturo before using it for current acceptance. No final-scale release or physical lighting policy is established by this package. |
| E07 | [Perception status](g2-06_status.md), [fidelity notebook](../notebooks/fidelity_gap.ipynb) | Existing teammate results retained; alignment-plan evaluation evidence needs owner reconciliation. |

Archived notebooks preserve earlier outputs, including private-path and failed
attempt history. Use the [notebook archive index](../notebooks/archive/README.md)
to find them; use active entry points for new runs.

## Carried-forward inventory and remaining tests

Every row below has an evidence pointer or an explicit owner reconciliation.
“Open” means acceptance is not established by this reviewed package, not that
another teammate has done no work.

| Alignment-plan milestone | Existing evidence | Next acceptance test or reconciliation | Accountable owner |
|---|---|---|---|
| G2-01 — Synthetic Schema v1 | E01; [additive v2 work](schema_v2.md); G2-16 v1 measurement and timing contracts | Nominal schema, measurement register, timestamp checks and rejecting fixtures implemented; Group 3 operational consumption remains open | Crystal; Chi Chun supplies sensor definitions |
| G2-02 — Replicator Pipeline v1 and Throughput Measurement | E04, E05, E06 | Real-launch invalid-record rejection now demonstrated by [A2 jobs 5951/5952](a2_launch_rejection.md); confirm required-output profile. Formal B1 repeated batches remain separate | Arturo |
| G2-03 — Sensor Model and Output Validation Suite | [Rendered fixtures, corruption rejection, pilot integrity and stratified radiometry](g2_03_sensor_validation.md) | Review revision in progress; image acceptance, retained proof set, Git publication and handoff pending | Chi Chun |
| G2-04 — Dataset v0.1, Stub Scene, Fixed Seed | E02–E04 | Fixed-seed dataset manifest, required outputs and receiving-side acceptance; measurement/mission packet belongs to G2-16 and learned pilot handoff to G2-23 | Arturo; Crystal reviews |
| G2-05 — Domain Randomization as Physical Parameters | E06 and generation code | Accepted variation ranges, physical rationale and coverage; diagnostic fill is not a production fixture | Arturo |
| G2-06 — Perception Baseline Tier 1, From Scratch | E07 | Reconcile latest model, seeds, splits, metrics and acceptance report | Chloe |
| G2-07 — Dataset v0.2 on Scene v2 | No accepted v0.2 manifest identified in this package | Supply the manifest and acceptance verdict, or record a gap | Arturo |
| G2-08 — Dataset v1.0 at Full Scale | No accepted final-scale manifest identified here | Generation/QA evidence and final manifest seal | Arturo; Crystal for manifest |
| G2-09 — Perception Tier 2, Pretrained Fine-Tune | Prior model work is not audited here | Supply backbone/license, training and comparison artifacts | Chloe |
| G2-10 — Anomaly Detection Suite | Final anomaly acceptance not established here | Supply anomaly evaluation and acceptance artifacts | Yaimara |
| G2-11S — SPEED+ Transfer Track | Stretch work in revised plan | Owner status; record stretch status separately from G2-15 recovery acceptance | Chloe |
| G2-12 — Robustness, Ablations, and Failure Modes | Existing metric/comparison tools | Frozen evaluation matrix and campaign results | Yi-wei |
| G2-13S — Cosmos Augmentation Study | Stretch work in revised plan | Owner status; record stretch status separately from G2-15 recovery acceptance | Chi Chun |
| G2-14 — Data Card, Quality Report, and Release | E02 sample card, E04 record | Final data/model cards, quality report and frozen production package | Crystal |
| G2-15 — Recovery, Canonical Generator, and Evidence Ledger | This index, source map and migration manifest | Team baseline decision, source/evidence access, seed-policy reconciliation and clone/notebook/batch acceptance checks below | Crystal; Arturo reviews launcher |
| G2-16 — Mission Measurements and Observation Privilege Specification | `measurement_register_v1.yaml`, `observation_contract_v1.json`, `temporal_contract_v1.schema.json`, example mission packet and rejecting validator | Incomplete interface revision: structure approved, producer fixture-only, Group 3 receiver acceptance pending, operational status not ready | Chi Chun; Group 3 reviews contract |
| Safety-zone consumption | Group 1 interface definitions; not E04 component-label proof | Confirm published zone geometry/contract, then validate standoff/keep-out evaluation | Group 1 provides definitions; Group 2 owns its consumer/evaluator |

Full-scale, physical-validation and receiver tests remain open under their own
alignment-plan milestones. G2-15 records concrete gaps; it does not require every
later milestone to be complete. Split/seed lineage is developed under G2-17,
temporal datasets under G2-18, the learned pilot interface under G2-23, and the
final reproduction audit under G2-28. The revised
semantic-adapter presentation is not yet a newly executed result; its predecessor
and job 5595 notebook retain the original outputs.

## Publication and completion boundary

This package uses repository-relative links so it is navigable on the review
branch now and on main after merge. The source-relocation summary and audit hash manifests are published here;
full run reports, configuration and the dataset stay on the workstation. Historical artifacts retain their original paths and scope.

Publication to the MR branch does not itself grant repository/workstation access,
merge code, or provide receiving-team acceptance. The historical broader recovery/handoff checklist follows. CPA A1 acceptance is
already confirmed and is not reopened by these later checks:

- CPA A1 source/evidence inventory acceptance: confirmed by Crystal on September 20.
- Merge/publication to the agreed shared access location and an actual teammate
  access check of the source and required shared artifacts.
- Reconcile the seed-50 policy and independently derived train/validation/evaluation
  seeds with the selected configuration; record any remaining implementation gap.
- Confirm one configuration-driven code path serves notebook and batch, with a
  real Slurm launch from a clone and clean-kernel end-to-end execution evidence.
  The recorded smoke has dirty-checkout provenance and does not alone establish
  all of these conditions.
- Confirm live-source ownership, configuration/QA/documentation indexes, and
  outputs outside source. Preserve competing roots until provenance and restore
  checks permit archiving; their presence is not proof of canonical ownership.
- Record team acceptance of the recovery package and concrete gaps for every
  legacy task. Related milestone acceptance remains separate.

## Controlled RGB Capture Evidence

The [capture experiment](rgb_capture_experiment.md) adds an executed notebook and optional diagnostic controls to PR44. Baseline and Reinhard each pass 21/28 frames, extra settling passes 20/28, and double ISO passes 17/28. Half ISO fails during rendering in both the initial and guarded attempts, so it has no complete quality verdict. Generation/schema checks pass for the four completed trials; camera/config/scene matching is verified. No threshold changed and no new setting is promoted.

Evidence roots: `/data/scratch/chuang/benchmark/rgb_capture/20260920T234902Z` and `/data/scratch/chuang/benchmark/rgb_capture/20260921T000919Z`. The continuation records reuse of completed unaffected controls and preserves both failed attempts. Chi Chun's three agreed area/brightness limits and two accepted-for-now clipping/background limits are recorded in the guide. No 200-frame confirmation, repeatability campaign, A3 closure or release acceptance is claimed by this diagnostic study. A1 acceptance remains as previously confirmed.

## A3a draft contract extension

See the [A3a contract guide and smoke evidence](a3a_acceptance_and_smoke.md) for the versioned field/privilege register, shared examples, temporal profiles, opt-in published inspector camera mapping and selected 30-frame evidence. [Research notes](a3_contract_research.md) explain the design. The nominal v2 validator and legacy preparation defaults remain unchanged. A1 stays accepted; A3a field/privilege agreements, A3b handoff and B1 repeatability remain distinct. Image-quality assessment is not part of this A3 smoke.
