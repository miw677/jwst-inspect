# Semantic integration: status, verification and history

**Technical verification complete for the nominal semantic contract adapter; ready for team acceptance.** This scope preserves Group 1's classes and material assignments through Factory ingestion and provides separate rendered-output evidence. It does not close the parent G2-04 release bar or G2-04.2.

## Evidence and acceptance

| Check | Result / evidence |
|---|---|
| Source classes to adapter rules | 1,600 meshes; zero unmatched/mismatched; 16 present classes, inspector_body declared but absent |
| Live ingestion | `run_20260916T142655Z_a5ece6`: 1,600 source/live meshes; 5,127 material-binding checks; zero issues |
| Nominal rendered sample | Job 4943, `run_20260915T100311Z_b925c3`: 30 frames passed nominal validation |
| Visual review | RT/PT/masks for 0000, 0010, 0020, 0029; finite depth on 100% of semantic foreground in those views; appearance limitations remain |
| Shared paths | New configs/source snapshots/logs under `/data/groups/benchmark/runs/integration/`; datasets under `/data/groups/benchmark/runs/experiments/`; actual teammate access still to confirm |
| Remaining gates | Team acceptance; appearance/fine-class visibility; randomized configurations; full schema/replay/loader; release splits, scale and publication |

The ingestion-only run and earlier rendered sample are distinct evidence. The new gate was not retroactively executed inside job 4943. Binding preservation does not certify physical material correctness, shader/texture execution or source subset coverage. Ingestion is checked before randomization/rendering. Nominal validation parses metadata but is not the full schema suite.

## Review entry points

- [Team progress PDF](G2-04_1_Semantic_Adapter_Progress_Update.pdf).
- [Acceptance walkthrough](../notebooks/g2_04_1_acceptance_walkthrough.ipynb): reruns saved snapshot comparison and presents existing images.
- [Live ingestion procedure](semantic_integration.md#ingestion-verification).
- [30-frame data card](../interface/data_card_group1_nominal_30.md).
- [Diagnostic history](semantic_integration.md#diagnostic-history).

## Code included in the MR

| Change | Code |
|---|---|
| Strict adapter source validation | `benchmark/src/generation/semantic_contract_adapter.py` |
| Live source/Factory class and binding comparison | `src/generation/factory/ingestion_check.py`, invoked by `src/generation/generate_dataset.py` |
| Dedicated camera rig and parent guard | `benchmark/src/generation/prepare_group1_shared_run.py`, `src/generation/factory/camera.py` |
| Shared output root independent of source checkout | `src/generation/factory/experiment.py` |
| RGB failure context | `src/generation/factory/replicator.py` |
| Shared bundle launch and output gates | `sbatch/group1_review.sbatch`, `src/generation/run_shared_job.py` |
| Nominal pixel/depth/artifact validation | `benchmark/src/validation/validate_group1_sample.py` |

Relative `src/` and `sbatch/` paths above are within `benchmark/`. The original
`factory-advanced-engineering-baseline` is retained as history. Its existing general Slurm entry point is unchanged from main; the Group 1 bundle has a separate launcher. Development output defaults to `/data/groups/benchmark/runs` for this output manager; explicit roots are supported. Production routing is implemented with collision protection but has not been exercised as a release and is disallowed by the shared review launcher. Ingestion checking is opt-in for other configurations and enabled by the Group 1 preparation helper.

The checked-in older `group1_semantic_adapter_jwst_inspect_scene_v1_1.yaml` predates this release. New shared preparation regenerates and verifies its own adapter from the selected published package; do not substitute the older artifact.

## Earlier work reused

The reviewed earlier branch is `origin/chuang/g2-04-dataset-validator` (`6b13b6e`). Shared dev/prod root separation and completeness/content-floor concepts were adapted; the old engine was not ported wholesale. Prior byte-identity results do not transfer to this pipeline. Coverage/split tooling needs nominal-metadata and paired-view handling before reuse. Existing stub evidence remains historical and is not erased by this MR.

## New-layout smoke (2026-09-19)

Job **5595** executed the copied Factory layout for a 30-frame nominal sample.
The saved notebook reports launch, live ingestion and nominal validation as pass.
See the [separate evidence record](evidence/a1_layout_smoke_5595.md) for source
revision, paths, review limits and remaining handoff checks. This run is distinct
from job 4943 and the earlier ingestion-only result above.


## Ingestion verification

The requirement is to preserve Group 1's meaning through Factory ingestion: each mesh keeps its authored class; renderer class labels agree; each mesh/subset keeps its intended material binding. A source-only material inventory does not prove this boundary.

### Evidence already collected

The workstation material audit (`material_review_20260916T140730780818Z`) inspected 1,600 meshes: 2,832 exact matching rows and 2,295 rows without a five-entry material-library expectation. It found no mismatches or unbound results. Counts include three binding purposes and subsets, not unique meshes. Group 1's semantic contract additionally describes several original shading groups. The supplied local root files match the release manifest, so differing semantic/material run IDs alone do not establish an incompatibility.

### The new check

`benchmark/src/generation/factory/ingestion_check.py` captures a plain-data reference **before** `SceneManager.load()`. The real generator compares it with the live stage after loading, `SemanticManager.apply()` and initialization updates, **before** randomization and rendering.

| Comparison | Required result |
|---|---|
| Mesh paths | No missing or unexpected mesh |
| Authored class | Declared in contract and unchanged |
| Live renderer labels, including ancestors | Exactly the source class; no extra/conflicting class |
| Effective material for each mesh/subset | Same material prim path for allPurpose, preview and full |
| Material subset indices/family type | Unchanged |
| Published inputs | Manifest hashes match for scene, contracts and loaded package layers; source files remain unchanged |

All bindings are compared, including classes previously marked `not_specified`. This is a preservation test against the published input, not an independent claim that its materials are physically correct. Shader parameters/execution, texture resolution, subset coverage validity and later randomization are outside this check. Rendered ID/family decoding remains the separate nominal-output gate; no new pixel verification is claimed by this job.

The feature is opt-in for other Factory configurations and enabled by the Group 1 preparation helper. Failed/missing ingestion evidence makes the shared launcher fail, even if Isaac exits zero. An ingestion-only job closes Isaac immediately after comparison and does not produce dataset frames.

### Workstation procedure

From the repository root, after pulling the branch and preserving local notebook changes:

```bash
/data/shared/env/miniforge3/envs/jwst-dt/bin/python -m unittest discover \
  -s benchmark/tests -p test_ingestion_check.py -v

/data/shared/env/miniforge3/envs/jwst-dt/bin/python \
  benchmark/src/generation/prepare_group1_shared_run.py \
  --attempt ingestion_01 --ingestion-only
```

The first command must pass both tests (no USD skip). The second prepares a **new shared source/config bundle** and prints its exact `sbatch` command. Submit that printed command with the existing scheduler allocation. It uses the actual Isaac Factory load path but stops before frame generation. Do not edit attempt_04 or its retained source hashes.

The run directory under `/data/groups/benchmark/runs/experiments/` contains:

- `ingestion_source.json`: source classes, effective binding paths and subsets.
- `ingestion_live.json`: corresponding live Factory state.
- `ingestion_validation.json`: status, mesh count, binding-check count, issues, input hashes and scope.

A pass requires zero issues. Share the final log summary and the validation JSON. Only then mark live ingestion preservation verified. Existing job 4943 remains evidence for the earlier 30-frame rendered sample; this check does not rewrite its provenance or close full G2-04 acceptance.

### Implementation status

Local drift tests and Python syntax checks passed. The USD fixture uses the actual SemanticManager and deliberately changes a material to check failure detection; it passed on workstation jwst-dt. Live Isaac ingestion subsequently passed: run_20260916T142655Z_a5ece6; 1,600 source/live meshes, 5,127 material-binding checks, zero issues. Both workstation tests passed. No scene assets have been changed by this implementation.

### Team walkthrough

Use [the acceptance notebook](../notebooks/g2_04_1_acceptance_walkthrough.ipynb) to recheck the saved snapshots and show separate rendering evidence. See [the current progress PDF](G2-04_1_Semantic_Adapter_Progress_Update.pdf) for the team-facing explanation and acceptance checklist.

## Material reconciliation

**Latest step:** the source-only material audit completed with no declared-assignment mismatches. The remaining requirement is [live Factory ingestion preservation](semantic_integration.md#ingestion-verification). Live ingestion subsequently passed with 1,600 meshes and zero issues; see the linked report.

This is the remaining input-contract check for G2-04.1. The existing adapter and 30-frame nominal validation cover semantic integration. They do not establish that each mesh uses Group 1's expected material. A prim is an item in the USD scene; this audit focuses on mesh prims and their material subsets.

Run the two cells in [the material review notebook](../notebooks/diagnostics/g2_04_1_material_review.ipynb) with the workstation **jwst-dt** kernel. No GPU job or new dataset is needed. Outputs go to a new shared review directory. The audit reads the current Group 1 package; it does not retroactively certify the material state used by job 4943.

| Check | Current evidence / action |
|---|---|
| Authored class -> Factory label -> decoded mask | Verified for nominal integration; retain existing evidence |
| Effective binding -> declared material path | Source audit complete; five declared assignments matched |
| Inherited/collection and subset bindings | Resolved/inventoried by audit; subset face coverage remains a review item |
| Shader connections | Universal/MDL surface-source paths inventoried; execution and textures not validated |
| Contract versions | Both run IDs and input hashes recorded; confirm compatibility when IDs differ |
| Appearance / optics | Not accepted; follow up after binding review |

### What the report means

- **match:** expected path equals effective bound material, with a connected surface source.
- **mismatch:** a declared expectation differs. Check release compatibility before proposing any binding change.
- **not_specified:** the library does not declare an expected material for that class. This is not automatically a defect; obtain/record the intended policy.
- **unbound / missing_or_unknown_class / missing_surface_source:** investigate the listed prim.
- **ambiguous_expectation:** multiple declared paths for one class need a selection rule.

The supplied library lists five classes: primary mirror, sunshield membrane, thermal blanket, secondary support strut and spacecraft bus. Do not infer an expected material for the other classes from their semantic family. The local library run ID is newer than the semantic freeze; the workstation copies are what the audit actually reads.

### Deliverables and closure

`reconciliation.json` records input hashes, versions, detailed rows and limits; `reconciliation.csv` is the per-prim review table; `reconciliation.html` groups results for team review. Three binding purposes and subset rows mean row counts are not mesh counts. The tool never calls stage Save, Apply or Bind.

Review the actual report, resolve unexpected bindings or document agreed exceptions, and confirm release compatibility. Then append that evidence to the G2-04.1 handoff. Do not mark reconciliation complete merely because the script ran. Keep lighting/exposure improvement, randomization and downstream acceptance as follow-up work. Do not rebind Group 1 assets automatically.

Code: `benchmark/src/validation/audit_group1_materials.py`. Tests: `benchmark/tests/test_group1_materials.py`. Local classification tests passed; the USD inheritance/subset fixture must run on jwst-dt. Binding API reference: https://openusd.org/release/api/class_usd_shade_material_binding_a_p_i.html

## Diagnostic history

Historical evidence only. Current acceptance scope is in the [integration report](semantic_integration.md).

| Attempt / job | Result | Interpretation |
|---|---|---|
| attempt_01 / 4926 | RGB array shape exception | Actual shape was not recorded; original shape failure remains unexplained |
| attempt_02 / 4931 | Correct RGBA dimensions but nearly black preview; empty boxes; every depth pixel positive infinity | Unusable capture. A success message from the old wrapper did not establish completion |
| attempt_03 / 4932 | 3/3 frames completed; Slurm 0:0, 75 seconds; semantic decoding and depth inspected | Dedicated camera rig provided positive runtime evidence; images retain appearance limitations |
| attempt_04 / 4943 | Shared 30-frame sample; nominal validator pass; four views inspected | Technical output evidence; not full schema, replay, appearance or release acceptance |
| ingestion_01 | 1,600 source/live meshes; 5,127 binding checks; zero issues | Live Factory ingestion preserves source classes and material assignments before randomization/rendering |

### Camera hierarchy correction

The original overlay put the camera directly under `/World`. Factory camera randomization writes the camera parent's transform, so this hierarchy also moved the target scene. The corrected overlay uses `/World/CameraRig/Camera`; a guard rejects shared camera/target parents before mutation. The original camera algorithm remains in place.

The RGB diagnostics retain array type/shape/dtype/size in failure messages. They do not establish the cause of attempt_01's original shape exception. Host-copy, plugin shutdown and physics warnings were seen in logs; no unsupported causal conclusion is drawn from them.

### Earlier private sample

The executed [three-frame notebook](../notebooks/archive/g2_04_1/g2_04_1_simple_workstation.ipynb) retains user outputs and historical private paths. No claim is made that these were shared or that later hashes establish their historical source state. New runs use shared bundles and output roots.

Depth finite fractions for frames 0000/0001/0002 were 6.34%, 8.08%, 7.91%, with positive finite depths and no NaNs. Masks decoded successfully; unused lookup labels were ignored only when they selected zero pixels. RT overlays supported coarse alignment. Small mirror regions, bright highlights and dark regions limited visual acceptance.

A one-off attempt_02-to-attempt_03 camera migration helper and an older overlapping solution PDF were superseded by the shared preparation workflow and current progress PDF. Earlier versions remain in Git history. Executed notebook outputs were preserved.
