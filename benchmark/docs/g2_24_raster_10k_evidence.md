# G2-24 — Option B Raster 10K Dataset Handoff

## Purpose

This evidence-only report documents the generation, validation,
and shared publication of a 10,000-frame nvdiffrast Raster dataset
using the Group 1 v2 JWST scene.

This work completes the Raster dataset generation and handoff
portion of the Option B reinforcement. It does not implement
the separate Option B+ flight-based inference campaign.

The Raster frames reuse the camera views associated with the
existing Group 2 v2 10K RealTimePathTracing/PathTracing dataset,
providing a paired input set for downstream renderer-domain
comparison.

## Completion Status

| Item | Status |
|---|---|
| Raster dataset generation | COMPLETE (10,000/10,000) |
| Source structural audit | PASS (50,000/50,000 buffers) |
| Missing or invalid buffers | 0 |
| Capture reports | PASS (41/41) |
| Shared archives | PUBLISHED (40/40) |
| Shared archive SHA256 verification | PASS |
| Frame-to-archive index | PASS (10,000/10,000) |
| Seven-pose Raster/RTX alignment pilot | PASS |
| Full 10K semantic alignment | PENDING |
| Dataset quality acceptance | PENDING |
| Model inference or retraining | NOT CLAIMED |

## Dataset and Renderer

- Scene: Group 1 JWST v2.
- Raster backend: nvdiffrast.
- Renderer lane: `nvdiffrast_preview_normals`.
- Renderer release commit:
  `2373794e16dd21f34c9346c9568fbb7aae47e65e`
- Resolution: 1920 x 1080.
- Frames: 10,000.
- Camera source: existing Group 2 v2 10K capture poses.

Each frame contains five NumPy buffers:

- `HdrColor`
- `distance_to_camera`
- `normals`
- `instance_id`
- `semantic_id`

The original timeout-retained segment contains 318 frames.
Its remaining 182 frames were recovered through three workers.
The retained segment has no final capture report, but its
buffers passed the full structural audit.

## Shared Dataset

Published candidate:

`/data/groups/benchmark/runs/g2_24_raster_v2_10k_candidate/`

Contents include:

- `archives/`: 40 lossless tar.zst archives and SHA256 manifest.
- `frame_archive_index.csv`: 10,000 frame-to-archive mappings.
- `manifests/`: replay plan, GPU plan, task manifest,
  camera views, and USD wrapper.
- `evidence/`: source provenance, Slurm accounting,
  archive verification, and alignment pilot.
- `README.md`: extraction and audit instructions.

Original execution origins are recorded in the shared candidate `evidence/source_provenance.json`; consume the shared archives rather than a private working directory.

Existing RTX RT/PT reference:

`/data/groups/benchmark/runs/group1_v2_10k_11173_candidate/dataset`

The Scratch source remains preserved. The shared release uses
archives to reduce storage requirements; consumers must extract
the required data before using a file-based training loader.

## Reference RTX Dataset Limitation

The existing Group 1 v2 RTX 10K reference dataset has
193 RealTimePathTracing content-floor failures, as reported
in PR #162. These inherited RTX quality failures are not
resolved or cleared by the G2-24 Raster generation.

RTX RealTimePathTracing is distinct from the nvdiffrast
Raster backend introduced by this campaign.

## Validation Evidence

The full source dataset passed a structural audit covering
10,000 frames, 50,000 NumPy buffers, shape, dtype,
file size, and source-frame mappings.

All 40 production archives passed compressed-stream integrity
checks. Their shared copies passed SHA256 verification against
the generated archive manifest.

A separate 250-frame archive probe passed full archive-to-source
comparison. Full per-file comparison of all production archives
against the original source was not performed.

The seven-pose alignment pilot passed the established
Raster/RTX silhouette and semantic agreement thresholds.
Its evidence is retained in:

`evidence/multi_pose_alignment_v1.json`

This pilot result must not be interpreted as full 10K semantic
alignment acceptance.

The full structural audit was observed during execution; a
standalone machine-generated audit receipt was not retained.

## Downstream Evaluation — Not Part of This PR

The next Option B experiment can evaluate the existing
RT-trained perception model against held-out frames from
the new Raster dataset.

The evaluation should preserve compatible frame identities,
semantic class mappings, and train/validation/test partitions.

Required consumer checks include:

- HDR Raster input preprocessing and RGB conversion.
- Semantic ID and ignore/unknown class mapping.
- Paired frame identities and held-out split consistency.
- Core and per-class mIoU, including failure-scoring rules.

No Raster 10K model evaluation or retraining result is claimed
by this PR.

Option B+ flight-based receiving checks, scoring, and
designated inference probes remain separate downstream work.

## Acceptance Boundary

This PR establishes completed Raster 10K generation,
source structural validation, shared archive publication,
and reviewable provenance.

It does not constitute:

- Full 10K semantic alignment acceptance.
- Final dataset quality acceptance.
- RT-trained model inference on Raster frames.
- Raster-trained model retraining.
- Option B+ flight-campaign completion.

## Selected Visual Review

Open the [executed Raster / RT / PT gallery](notebooks/g2_24_raster_review/g2_24_raster_review.ipynb) or its [HTML](notebooks/g2_24_raster_review/g2_24_raster_review.html) and [PDF](notebooks/g2_24_raster_review/g2_24_raster_review.pdf) exports for camera-diverse corresponding examples. The gallery is qualitative development review, not model selection, photometric calibration or dataset-wide acceptance. Both gain-one and explicitly labeled logarithmic HDR previews are shown; original RT/PT PNGs are unchanged.

The [percent-format source](../notebooks/g2_24_raster_review.py) selects cameras deterministically from hash-checked replay metadata, reads the indexed shared archive members, checks selected camera positions and targets against RTX metadata, and retains source hashes and display settings. The [reproduction guide](g2_24_raster_visual_review.md) records the runtime, parameters and proof manifest.
