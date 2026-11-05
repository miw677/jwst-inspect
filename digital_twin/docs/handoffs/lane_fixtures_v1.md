# G1-27 Lane Fixtures v1

The projection and depth fixtures of G1-27 for Chi Chun Siu (Group 2, perception) and Justin Wei (Group 3, inspection policy): a target grid over the inspector camera's field of view at every published range, rendered in every render lane, with each lane's certificate against plan section 3.2's bars. The run of record on JWST v2, the current release, is attempt `lane_fixtures_v1__20260929T032911Z__apmc5__e42b5e`, Slurm job 8366 (section 4); the Roman v3 run of record is attempt `lane_fixtures_v1__20260929T164642Z__apmc5__f986d5`, Slurm job 8457 (section 5); the JWST v1.1 run of record is attempt `lane_fixtures_v1__20260928T235858Z__apmc5__d0d898`, Slurm job 8287. Protocol `research/studies/render_fidelity_regression/protocols/lane_fixtures_v1.md`.

## Contents

- [1. What The Fixtures Are](#1-what-the-fixtures-are)
- [2. What The Bundle Holds](#2-what-the-bundle-holds)
- [3. Lane Certificate](#3-lane-certificate)
- [4. JWST v2 Re-Run](#4-jwst-v2-re-run)
- [5. Roman v3 Run](#5-roman-v3-run)
- [6. How To Use Them](#6-how-to-use-them)
- [7. Limits](#7-limits)

## 1. What The Fixtures Are

- **Camera:** the published inspector camera (`inspector_microsat` v2 `inspector_spec.yaml`), 2464 by 2056 pixels, its own intrinsics and exposure; the expected pixel of every edge is the pinhole projection of the target's corners through those intrinsics.
- **Ranges:** every row of `interface/v2/pixel_footprint_v1.csv` (5, 10, 25, 30 and 60 m), one camera per range, sunward of the observatory so nothing shadows the fixtures.
- **Targets:** nine square Lambert targets per range over 80 percent of the frame, each 120 px on a side at every range and each at its own sub-pixel phase on both axes, 1 cm in front of a Lambert backdrop; the targets cast no shadow, so every edge is a clean step.
- **Light and levels:** the release's own sun; albedos solved so the targets and backdrop sit at declared linear output levels under the exposure-gain model.

## 2. What The Bundle Holds

- **Stage:** `fixture/fixtures.usda`, the fixture layer over the released JWST scene, with its layout `fixture/plan.json`.
- **Expectations:** `reports/expected_targets.csv`, one row per target with its expected edge pixels, centre and side.
- **Measurements:** `reports/fixture_targets.csv` (every target in every view of every launch, in the lane's own encoding), `repeat_floor.csv`, `lane_agreement.csv`, `settling.csv`, `encoding_summary.csv`.
- **Certificate:** `reports/certificate.csv` and `reports/fixture_certificate.json` (bars, sensor, release sha256, sun, gain, albedos, each lane's encoding and verdict, and the reference lane's gain ratio).
- **Proof sets:** the executed notebook with its HTML and PDF under `docs/notebooks/lane_fixtures_v1_full_e42b5e` (JWST v2), `docs/notebooks/lane_fixtures_v1_full_f986d5` (Roman v3) and `docs/notebooks/lane_fixtures_v1_full_d0d898` (JWST v1.1).

## 3. Lane Certificate

A lane passes when every edge is within 0.5 px, every distance within the larger of 1 mm and 0.1 percent of range, no edge is missing, and its launch-to-launch floor is below both bars. From the JWST v1.1 run's `reports/certificate.csv`:

- **Pass:** the reference path tracer (worst edge 0.018 px), Hydra Storm (0.111 px), nvdiffrast (0.222 px) and RTX Minimal mode 3 (0.444 px), each with a repeat floor of zero.
- **Fail:** RTX Real-Time 2.0 (0.934 px), RTX Real-Time Legacy as held (0.861 px) and Legacy with DLAA (0.503 px); their reconstruction renders partly covered edge pixels darker than their coverage, so targets read narrow.
- **Unmeasurable:** Legacy with DLSS and Ray Reconstruction removed, which exceeds the bar under either reading of its frame (0.77 px as linear) and whose encoding test is ambiguous.
- **Depth:** every lane is within 0.5 percent of the depth bar; every RTX lane's distance buffer equals the path tracer's.
- **Radiometry:** RTX writes its frame linear in radiance at 3.135 times the exposure-gain model t·(ISO/100)/N²·responsivity (within 0.2 percent of π); Minimal writes its eight-bit frame sRGB-encoded.

## 4. JWST v2 Re-Run

The same notebook, bars and lanes over the JWST v2 release (`/data/shared/assets/digital_twin/jwst_inspect_scene/versions/v2/jwst_inspect_scene_v2.usda`), whose sun direction and irradiance match v1.1's. From job 8366's `reports/certificate.csv` and `reports/fixture_certificate.json`, proof set `docs/notebooks/lane_fixtures_v1_full_e42b5e`:

- **Unchanged and passing:** the path tracer (0.018 px), Storm (0.111 px), nvdiffrast (0.222 px) and Minimal mode 3 (0.444 px, sRGB-encoded), each with a repeat floor of zero; the reference gain ratio is 3.135 again.
- **Real-time lanes now unmeasurable:** RTX Real-Time 2.0 (worst edge 0.930 px), Legacy as held (0.971 px), Legacy with DLAA (0.536 px) and Legacy without reconstruction (0.769 px) still place edges beyond the bar, but on v2 their edges move between two identical launches by more than the bar: repeat floors 1.027, 1.226, 0.726 and 1.058 px against 0.169, 0.235 and 0.137 px on v1.1 (`reports/repeat_floor.csv` of each run). A floor above the bar leaves the verdict unmeasurable rather than failed; neither reading certifies these lanes for sub-pixel geometry.
- **What changed:** only the scene the fixtures compose over; the fixture targets, their materials and the sun are the same, so the rise in the real-time lanes' launch-to-launch spread comes from what their reconstruction sees behind and around the targets. The cause is not yet measured.

## 5. Roman v3 Run

The same notebook, bars and lanes over the Roman v3 release (`/data/shared/assets/digital_twin/roman_inspect_scene/versions/v3/roman_inspect_scene_v3.usda`), with the preview lanes also rendered with their normal inputs kept (`storm_preview_normals`, `nvdiffrast_preview_normals`). Roman v3's sun direction and irradiance equal JWST v2's, so the albedos and model gain are the same. The fixture is sound: no target fails in every lane, so no target is shadowed or mis-set by the Roman model. From job 8457's `reports/certificate.csv` and `reports/fixture_certificate.json`, proof set `docs/notebooks/lane_fixtures_v1_full_f986d5`:

- **Passing:** the path tracer (worst edge 0.020 px), Storm (0.111 px), nvdiffrast (0.222 px), both with and without their normal inputs, and Minimal mode 3 (0.444 px, sRGB-encoded), each with a repeat floor of zero; the reference gain ratio is 3.135, as on both JWST versions.
- **Legacy with DLAA passes here:** worst edge 0.479 px on a repeat floor of 0.151 px, where it was 0.503 px on v1.1 and unmeasurable on JWST v2.
- **Unmeasurable:** RTX Real-Time 2.0 (0.955 px, floor 1.324 px), Legacy as held (1.011 px, floor 0.772 px) and Legacy without reconstruction (0.827 px, floor 1.072 px).
- **Depth:** every lane within its bar; the worst is Storm at 0.6 percent of it.
- **Run history:** job 8447 stopped when the Storm stage treated MDL shader modules as textures (fixed in the texture scan), and job 8449 when the scratch volume filled; job 8457 resumed the captured lanes and rendered the one that was missing (D-apmc5-222).

## 6. How To Use Them

- **Projection check:** render `fixture/fixtures.usda` through your pipeline with the published camera at each view in `plan.json` and compare your detected edges with `expected_targets.csv`; a pipeline that reads its frames in the wrong encoding shows up as targets that are too narrow.
- **Depth check:** compare your distance at each target centre with `expected_distance_m` in `fixture_targets.csv`.
- **Lane choice:** a lane that fails here should not be used for sub-pixel geometry; the path tracer, Storm and nvdiffrast are certified at the bar, and Minimal only at point sampling.

## 7. Limits

- **Static scene:** the targets are planar, sun-facing and static; motion, rolling readout and lens distortion are not modelled.
- **Temporal lanes:** the certificate reads frames straight after the pose; after 16 still frames every temporal lane's worst edge is larger (`settling.csv`).
- **Publication:** the JWST v2 and Roman v3 certificates, with each scene's display gain and normal-input equality, are published in the rasterized arm `/data/shared/assets/digital_twin/rasterized_arm/versions/v1/certificates/`; every run's full bundle stays in its sealed record under `records/runs/render_fidelity_regression/`.
