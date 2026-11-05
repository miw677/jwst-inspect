# Scene v2 candidate data card

## Intended use

Review the existing generated dataset, its metadata and compatibility with downstream consumers. Training membership, evaluation splits and a v2 checkpoint must be agreed and recorded separately. This is a simulation dataset with independent camera views, not operational flight data.

## Identity and contents

The inventory pins the run, experiment, scene/config hashes, production source and current preparation source. The run uses seed 50 and contains 10,000 views at 1920 x 1080. RT and PT are the recorded viewport capture modes; we do not rename RT as rasterization without backend evidence. PT used 128 samples per pixel, denoiser off and maximum four bounces. Advanced material randomization was off.

Each frame has twelve artifacts:

| Files | Content |
| --- | --- |
| `rgb_rt_*.png`, `rgb_pt_*.png` | Paired RGB images |
| `depth_*.npy`, `depth_statistics_*.json` | Depth array and statistics |
| `semantic_segmentation_*.png`, `segmentation_classes_*.json` | Semantic image and its class mapping |
| `bbox_*.json`, `refined_bbox_*.json`, `refined_bbox_preview_*.png` | Original/refined boxes and preview |
| `frame_*.json` | Generation and camera metadata |
| `counterfactual_pair_*.json` | Pair metadata |
| `checkpoint_*.json` | Per-frame completion/integrity record |

There are 120,000 dataset files and four run-level reports. The producer verified their 94,754,658,788 bytes against the original copy. Our preparation separately checks 124 sampled dataset/report files and all 417 supporting evidence files against their manifests. We do not repeat the full dataset rehash.

## Validation and selection

The retained schema report passes. Nominal validation reports 9,807 passing frames and 193 RT content-floor failures. Overall launch validation fails. The nominal validator stops later checks on an affected frame; those checks are not established for the 193 frames.

All 10,000 frames remain in the candidate. No exclusion list, new split or threshold change is authorized by this preparation. The 9,807 passing frames are a reported count, not an accepted training subset. G2-04's full acceptance includes at least 10,000 valid frames and additional specification, split and regeneration requirements; filtering alone does not meet that full gate.

Image-quality adjudication remains with G2-03 / CPA B2. This preparation reads existing reports and performs file-integrity checks, not a new image-quality assessment.

## Camera and pose limitations

Frame metadata includes camera position, look-at target and authored intrinsics. These are useful inputs for compatibility investigation. They are not yet a validated label contract in Group 3's `jwst_body` and camera optical frames.

The team reported a one-frame quaternion reconstruction, which suggests possible reuse but does not establish full-dataset pose accuracy. Before pose training, validate coordinate handedness, units, quaternion direction/order, asset-to-body transform, optical-frame transform, and pixel-intrinsic derivation against actual rendered samples. Do not infer a body transform from mass/center-of-mass metadata or transplant a different scene revision's calibration.

Group 3 should supply representative independent observations so we can compare viewpoint, roll, intrinsics, resolution and timing. Increasing dataset volume alone does not resolve a viewpoint or calibration mismatch. This package does not fabricate timestamps, trajectories, velocities or temporal windows from frame IDs.

## Known model and scientific limits

The v1 models and their reported scores cannot be relabelled as v2 results. The cross-version evidence in the preparation README documents material/appearance and mirror-label differences. V2-trained UNet and DeepLabV3-R50 candidates are reported in [PR #187](http://jwst-ws:3970/jwst-inspect/jwst_inspect/pulls/187). Binding one into this package still requires label/split reconciliation, the model owner's recommendation and verified training/evaluation artifacts.

The candidate is one fixed-seed scene campaign with advanced material randomization off. It does not alone answer the research questions on factor effects, domain-randomization robustness, diversity versus volume, independent mission generalization or closed-loop performance.

## Consumer notes for Groups 1 and 3

`consumer_profile.json`, written by `src/release/profile_v2_candidate.py` from every frame's metadata and the nominal report (no image is read), records the facts below; it travels with the shared copy.

- **Scene:** all 10,000 frames name one scene contract, Group 1's published `jwst_inspect_scene` v2 root (sha256 `e62838b7`, the release's own root digest) with `semantic_labels_v1`, so the candidate is the first large consumer exercise of that release.
- **Renderers:** the RT image is Isaac's `RealTimePathTracing` mode and the PT image `PathTracing` at 128 samples per pixel, denoiser off, four bounces. The pairs are real-time against reference path tracing; neither is a rasterized lane, so they are not the rasterized-to-path-traced pairs the R2P comparison names.
- **Camera:** one fixed nominal camera on every frame, 50 mm focal length with a 20.955 by 15.291 mm aperture (23.67 by 17.39 degrees) at 1920 by 1080. Group 1's inspector specification v1.1 camera is 16 mm with an 8.5008 by 7.0932 mm aperture at 2464 by 2056 pixels (`digital_twin/interface/v2/inspector_spec_v1_1.yaml`), so these views are not the inspector's sensor.
- **Range:** cameras sit 55.66 to 113.45 m from the target box centre (median 97.64 m), 2.0 to 4.0 times the box's largest dimension, at elevations from -35.0 to 45.0 degrees over the full azimuth circle. JWST v2's zone shells are centred 6.87 m from that box centre, so every camera is at least 48.79 m from them, outside the 41.09 m approach corridor and well beyond the 27.40 m standoff shell (`/data/shared/assets/digital_twin/jwst_inspect_scene/versions/v2`, `/World/Zones`). The candidate covers far-field whole-observatory views, not the inspection range Group 3's policies fly.
- **Lighting and materials:** no frame records its own lights or materials (both empty on all 10,000); illumination is the release's authored lighting and materials are the authored bindings with randomization off.
- **Classes:** the primary mirror segments appear in 5,068 frames and the star trackers in 4,419; every frame carries some unlabelled pixels.
- **Nominal failures:** all 193 are RT images below the 0.5 percent content floor (non-black fraction 0.00013 to 0.00496); the validator did not test their PT images.
- **Paths:** every `frame_*.json` and `counterfactual_pair_*.json` names a producer scratch path (the semantic contract, material library and RGB locations); resolve artifacts by their file names inside `dataset/`, never by those paths.

## Custody and release status

Shared copies live under `runs/` and are hash-pinned for review. Formal retained-record references, clean-environment regeneration proof, a release split, model package and publication destination remain open. Historical run manifests retain execution paths as provenance; consumers use the shared review roots in the README.

## Shared storage copy

The authorized shared-copy procedure delivers this dataset candidate and the
417-file supporting evidence package together into separate versioned folders
under /data/shared/datasets. See shared_copy.json for pinned input identities
and destinations, and publication.md for the copy command and failure handling.
The new candidate COPY_RECEIPT.json records both relocation mappings; original
reports and their historical paths remain unchanged. This delivery does not
complete formal records intake or dataset quality acceptance.
