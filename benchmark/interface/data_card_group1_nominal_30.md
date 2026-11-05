# Group 1 nominal integration sample - data card

Updated September 16, 2026. **Development sample; not a production dataset release.**

## Summary and intended use

Thirty synthetic frames of Group 1's JWST scene, rendered by
`factory-advanced-engineering-baseline` for G2-04.1 integration verification.
Each frame has RT/PT RGB, semantic annotations, depth, boxes and metadata.
This sample demonstrates scene/adapter/camera integration and supports review
of the next Factory changes. It is not an accepted training or evaluation
benchmark and does not establish the full parent G2-04 acceptance bar.

**Status:** `ready_for_team_review_with_limitations`.
**Milestone acceptance:** `pending_team_review`.
**Appearance quality:** not accepted.

## Source run and access

| Item | Value |
|---|---|
| Job | 4943 |
| Frames | 30, indices 0000-0029 |
| Experiment | `g2_04_1_group1_nominal_30_dc6ba66cea13` |
| Run | `run_20260915T100311Z_b925c3` |
| Generation date | September 15, 2026 UTC |
| Prepared checkout | `3dea6eeb762af45a3cfef2b952e3b37a1e39ed05`; preparation reported a clean working tree |
| Review contact | Crystal Huang; Factory/milestone review with Arturo M. Gamboa |

Shared run directory:

```text
/data/groups/benchmark/runs/experiments/g2_04_1_group1_nominal_30_dc6ba66cea13/runs/run_20260915T100311Z_b925c3/
```

The directory contains `dataset/`, `nominal_validation.json`, and the saved
`handoff_review.json`. The launcher also writes `launch_result.json`.
Prepared inputs, adapter, source snapshot, hashes and Slurm logs are under:

```text
/data/groups/benchmark/runs/integration/g2_04_1/attempt_04/
```

The inspected attempt directory/config ACLs grant `jwst` read/traverse access
and `jwst-benchmark` read/write access as applicable. Actual teammate access
to every input and output has not been independently confirmed. Artifacts
remain on the workstation; Git contains code and documentation, not the dataset.

## Scene and semantic provenance

- Release: `/data/shared/assets/jwst_inspect_scene_v1_1/`.
- Scene: `jwst_inspect_scene_v1_1.usda`, composed through the shared
  `group1_camera.usda` overlay.
- Contract: `semantic_labels_v1.json`; September release freeze used in the
  preceding scene verification: `20260905T120722Z_week_04_full`. The generated
  adapter's provenance is the authoritative record for this prepared bundle.
- Recorded contract SHA-256:
  `58feaa1e7f8aa4f2cd492dcc7df38e5661e5e09b466c7dc8f888cd89d34ed2f0`.
- Adapter: `benchmark/src/generation/semantic_contract_adapter.py`; generated artifact
  `attempt_04/semantic_adapter.yaml`. It derives path rules from authored mesh
  labels and verifies agreement before writing. It records scene/contract hashes.
- The source inventory inspected earlier contained 1,600 meshes, 17 declared
  leaf classes and nine families. `inspector_body` was declared but absent.
  The checked-in older adapter YAML is not used as proof of this release.

Mask colors are renderer codes. Decode them through the matching
`segmentation_classes_NNNN.json`, then use the contract's class IDs/families.
Examples: `primary_mirror_segment` -> ID 1 / `mirror`;
`secondary_support_strut` -> ID 3 / `structure`.
No pixels were marked UNLABELLED in the four explicitly reviewed frames.
The validator rejects that label if it is used by any actual mask pixel;
labels listed in the lookup table but used by zero pixels are safely skipped.

## Pipeline and adapter integration

The generator for this sample is **`factory-advanced-engineering-baseline`**,
executed from the prepared shared source snapshot:

```text
/data/groups/benchmark/runs/integration/g2_04_1/attempt_04/source/factory-advanced-engineering-baseline/
```

`12_synthetic_data_factory` was not the pipeline executed for this sample.
Earlier work informed the shared-output and validation design.

During preparation, `benchmark/src/generation/semantic_contract_adapter.py` reads Group 1's
published class labels, derives verified path rules, and puts those rules into
`group1_smoke.yaml`. The advanced Factory's `factory/semantics.py` consumes that
configuration and applies renderer labels to the loaded scene. The decoder
then resolves rendered mask colors through each frame's sidecar to the published
class IDs and Group 2 families. The adapter is a preparation step whose output
is used by the actual generator; it is not a separate replacement pipeline.

## Generation settings

| Setting | Value |
|---|---|
| Seed | 50 |
| Resolution | 1024 x 1024 |
| RT / PT | `RealTimePathTracing` / `PathTracing` |
| PT settings | 128 samples per pixel; denoiser off; maximum bounces 4 |
| Camera | `/World/CameraRig/Camera`; dedicated parent rig |
| Camera randomization | Engineering-constrained viewpoints around `/World` |
| Materials / lights | Randomization disabled; nominal authored state retained |
| Container | `/data/shared/containers/isaac-sim-6.0.1.sqsh` |
| Output mode | Shared development output; no production publication |

The config is `attempt_04/group1_smoke.yaml`; retain its experiment snapshot
for exact ranges/settings. No measured 30-frame camera-range summary is
claimed here. The camera rig corrects the earlier common-parent transform
problem; a framing PASS alone is not an image-quality assessment.

## Files per frame

Under `dataset/`, with `NNNN` denoting the four-digit frame index:

- `rgb_rt_NNNN.png`, `rgb_pt_NNNN.png`: paired render outputs.
- `semantic_segmentation_NNNN.png`, `segmentation_classes_NNNN.json`: color
  mask and its class lookup table.
- `depth_NNNN.npy`: depth array. Source annotator definition and scene units
  should be checked before treating values as calibrated metric measurements.
- `bbox_NNNN.json`, `bbox_preview_NNNN.png`: native boxes and preview.
- `refined_bbox_NNNN.json`, `refined_bbox_preview_NNNN.png`: postprocessed boxes.
- `frame_NNNN.json`, `counterfactual_pair_NNNN.json`: frame and pair metadata.

The nominal validator checks eight required artifact families, including
RT/PT, masks/sidecars, depth, native boxes, frame and pair JSON. Refinement
completion is reported by the Factory log; it is not equivalent to full
refined-box schema or class-preservation acceptance.

## Validation and reviewed coverage

Factory output reports 30 frames successful and zero failed. The host-side
nominal validator returned `pass`, with expected frame count 30 and no failures.
Its checks cover exact required frame sets, readable image dimensions,
nonempty boxes, valid semantic pixel decoding, positive finite depth and
basic RGB/depth content floors. JSON parseability is checked; full schema
compliance is not established by this report.

RT/PT/mask panels were visually reviewed for **0000, 0010, 0020 and 0029**.
All four report finite depth on **100% of semantic foreground pixels**.
This indicates depth availability at those pixels, not independently verified
label truth or calibrated depth accuracy.

| Frame | Finite depth, whole image | Primary mirror pixels | Secondary mirror pixels | Visual finding |
|---|---:|---:|---:|---|
| 0000 | 6.34% | 17 | 6 | Washed-out bright surfaces |
| 0010 | 5.01% | 13 | 4 | Very dark spacecraft regions |
| 0020 | 3.97% | 0 | 5 | Very dark regions; primary mirror not visible in mask |
| 0029 | 5.14% | 0 | 6 | Bright highlights and dark central regions |

These are selected-frame observations, not aggregate class coverage for all
30 frames. Detailed per-frame class counts are in `nominal_validation.json`.
The other 26 frames passed automated checks but were not visually inspected
in this review. Zero visible pixels for a class do not alone indicate an
adapter failure; viewing angle and occlusion must be considered.

## Additional live-ingestion evidence (separate run)

A subsequent ingestion-only run on September 16 verified the actual advanced
Factory scene after loading, semantic application and initialization:

```text
/data/groups/benchmark/runs/experiments/g2_04_1_ingestion_61b7afeb79fe/runs/run_20260916T142655Z_a5ece6/ingestion_validation.json
```

Its source bundle is `ingestion_01/source/factory-advanced-engineering-baseline/`
under `/data/groups/benchmark/runs/integration/g2_04_1/`.
The saved report records **PASS: 1,600 source/live meshes, 5,127 material-binding
checks and zero issues**. Authored classes, renderer class labels, effective
material bindings and material subset indices/family types were preserved.
The gate also checked selected published input hashes and source-file stability.

This adds evidence for nominal adapter/ingestion technical completion, ready
for team acceptance. **It did not generate these 30 frames or run inside job
4943.** The sample's generation revision remains the `3dea6ee...` revision above.
The newer report does not retroactively certify the earlier run's full material
state. It checks ingestion before randomization/rendering, not shader execution,
texture correctness, original subset coverage validity or appearance.

See the [retained ingestion report](../docs/evidence/g2_04_1_ingestion_validation.json)
and [acceptance walkthrough](../notebooks/g2_04_1_acceptance_walkthrough.ipynb)
for the distinct ingestion and rendered-output evidence.

## Splits and reproducibility

**No train/validation/test splits assigned.** All 30 frames are a development
review sample. Do not reuse the stub dataset's split counts or episode scheme.
If a future release assigns splits, keep RT/PT and associated annotations for
one frame together and assess leakage between nearby views and shared scenes.

**Independent replay and clean-clone regeneration are not verified for this
sample.** Seed 50 is recorded, but a fixed seed is not proof of byte identity.
The earlier pipeline's 7,998/8,000 result does not transfer to this run.

The prepared bundle includes `source_hashes.json` and `provenance.json`;
the shared launcher checks the copied source hashes before generation.
This is stronger provenance for this attempt, not retrospective proof of the
sources used in earlier private attempts. Full transitive asset/environment
reproducibility remains a separate requirement.

## Known limitations and next use

1. Bright/dark appearance varies substantially by view; RGB quality is not
   accepted. PT noise is visible. Compare Group 1 reference lighting/exposure,
   materials and effective render settings before a controlled correction.
2. Small or absent mirror regions limit fine-label verification. Full taxonomy
   coverage and sufficient training signal are not established.
3. Broad visual correspondence is not quantitative RT/PT pairing validation
   or a pixel-accurate semantic/depth audit.
4. Full schema/value validation, independent replay, publication and downstream
   perception-loader checks remain open for this configuration.
5. No safety-zone evaluator, anomaly dataset or randomized material/light
   coverage was validated in this nominal pass.

Recommended use: review the integration and select controlled follow-up tests.
Do not report benchmark/training results from this sample as an accepted release.

## Source rights and related documents

The project records the scene as derived from NASA geometry. This card does
not independently verify all geometry, material or texture licenses. Retain
Group 1's asset manifest and provenance and review redistribution terms before
external publication. No license is newly granted by this card.

- [Integration solution and verification report](../docs/semantic_integration.md)
- [Integration PDF](../docs/G2-04_1_Semantic_Adapter_Progress_Update.pdf)
- [Shared review notebook](../notebooks/archive/g2_04_1/g2_04_1_shared_review.ipynb)
- [Nominal validator](../src/validation/validate_group1_sample.py)
- [Historical generator card](data_card.md)

Structure adapted from Crystal's earlier `chuang/g2-04-dataset-validator`
card for `jwst_synth_v0.1`; no stub-specific validation or split claims were
carried over. Evidence here comes from user-supplied job logs, prepared
provenance, validator output, screenshots and the saved handoff record.
