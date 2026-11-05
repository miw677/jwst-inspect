# Rasterized Arm Consumer Check Protocol V1

G1-27 publishes the rasterized arm so Groups 2 and 3 render it from a versioned copy instead of from our source tree. This protocol fixes the test that the published copy is the arm its certificates describe: the published capture program, run as a consumer would run it, must reproduce the certified fixture captures.

## Contents

- [1. Hypothesis](#1-hypothesis)
- [2. Conditions](#2-conditions)
- [3. Metrics](#3-metrics)
- [4. Acceptance](#4-acceptance)
- [5. Evidence](#5-evidence)
- [6. Revisions](#6-revisions)

## 1. Hypothesis

The capture program under `/data/shared/assets/digital_twin/rasterized_arm/versions/<version>/programs/` is deterministic, so rendering a certified capture's stage and views with it gives the certified buffers bit for bit, and every certificate in the version applies to what a consumer renders.

## 2. Conditions

- **Program from the published version only.** The check runs `programs/nvdiffrast_capture.py` from the published version directory and reads nothing from the repository's own copy of the program.
- **Certified inputs from the sealed records.** For each scene the version certifies, the certified nvdiffrast capture in the sealed `lane_fixtures_v1` record supplies the stage, the views, the frame size and the clipping range.
- **The pinned environment.** The program runs in the environment the version's lock pins, built by its `tools/build_raster_env.sh`.
- **A GPU grant sized from the certified peak.** The grant holds the peak device memory the certified capture reports, with headroom.

## 3. Metrics

- **Buffer match:** per view and buffer (HdrColor, distance, normals, instance and semantic ids), whether the sha256 of the published program's array equals the certified array's.
- **Peak device memory and elapsed time** of each scene's render, from the program's own report.

## 4. Acceptance

- Every buffer of every certified view matches its certified digest, for every scene the version certifies.
- The report names the published version path, its manifest sha256, the sealed record of each scene and the scheduler job.

## 5. Evidence

- The consumer check report `outputs/consumer_check.json` and each scene's render report and buffers under the attempt, sealed under `records/runs/render_fidelity_regression/<attempt_id>/`.

## 6. Revisions

- **v1, 2026-09-29:** first version, for `digital_twin/rasterized_arm` v1; the check was first run against a scratch copy of the program before publication (jobs 8468, out of memory at two slices, and 8469, 50 of 50 digests).
