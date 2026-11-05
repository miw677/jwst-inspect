# G1-17 Notice: Detail Sensitivity And Consumer Recommendations

Our Digital Twin notice to Groups 2 and 3 on the level-of-detail study of task card G1-17. The full evaluation, tables and citations are in `docs/reports/g1_17_detail_sensitivity_report.md`.

## Contents

- [1. Recipients](#1-recipients)
- [2. What We Found](#2-what-we-found)
- [3. What Was Measured](#3-what-was-measured)
- [4. Recommendations For Group 2](#4-recommendations-for-group-2)
- [5. Recommendations For Group 3](#5-recommendations-for-group-3)
- [6. Evidence](#6-evidence)

## 1. Recipients

- **Group 2, Benchmark:** Yi-wei Liu (synthetic data and paired perception), Chi Chun Siu (sensor booking), Crystal Huang (delivery owner).
- **Group 3, Autonomous Inspection:** Arturo and Justin Wei (policy evaluation and the paired R2P harness), David W. Trott, Haibin Zhang.
- **Group 1, Digital Twin:** Swapnil Daingade (card owner), Michal Maciejewski (reviewer), Arthur Perotti (`apmc5`, delivery owner).

## 2. What We Found

- **Damage is untouched by every overlay:** across all 27 scenes of `jwst_anomaly_scenes` v2, every visible anomaly mask is pixel-identical between the full reference and each of `lod_r0500`, `lod_r0250` and `lod_r0100`, and no fault disappears (mean and minimum mask IoU 1.000000, 0 deleted faults, jobs 21737 and 22006).
- **The overlays buy no path-tracing time or memory:** `lod_r0100` renders a median 0.977 of the reference's time per scene at the same memory, and the LOD sweep shows the same at 64, 256 and 1024 samples.
- **`lod_r0100` is detectable at high sample counts:** its image delta exceeds three times the noise floor at 1024 samples (detect ratio 3.693).

## 3. What Was Measured

- **Working detail on JWST v2:** DP-G1-A selected `lod_r0100` at 64 samples (delta 0.004194, detect ratio 0.711), the smallest rung where three times the noise floor fits under 0.02.
- **Retention:** `lod_r0100` keeps 367,004 of 493,785 faces and 435,818 of 508,474 points, because the mirrors, the five sunshield layers and the secondary support are protected; their points are identical to the reference on every composed stage of the anomaly run.
- **Geometric distance of `lod_r0100`:** Chamfer 4.98 mm, sampled Hausdorff 0.4606 m.
- **Noise floor:** 0.005897 at 64 samples, 0.003331 at 256, 0.000824 at 1024.
- **Roman v4:** DP-G1-A is decided at 1024 samples (delta 0.009135, ratio 1.772, 309,440 faces), because Roman's floors at 64 and 256 samples are too high to resolve the 0.02 threshold.
- **Anomaly run:** 30 labeled roots, 120 renders of all declared views at the inspector frame (2464 by 2056, 64 samples), 1,084 view renders; 241 visible anomaly-view footprints per arm (craters 147, perforations 85, tears 5, segment figure 4), all identical on every overlay; the reference render reproduces the release's published masks at mean IoU 0.99992 on 139 gated masks.

## 4. Recommendations For Group 2

- **Synthetic data:** keep the full reference `jwst_inspect_scene` v2 for Replicator generation. The overlays save no time or memory under path tracing and `lod_r0100` is detectable at 1024 samples.
- **Labels:** if a configuration ever needs fewer faces, the overlays do not move a single damage pixel or label, so anomaly masks stay valid on any of them.

## 5. Recommendations For Group 3

- **Path-traced evaluation:** keep the full reference model.
- **Real-time lanes or collision meshes:** `lod_r0100` is a candidate where fewer faces help; it keeps every damage pixel and every protected component, and its sampled Hausdorff deviation of 0.461 m is 9.2 percent of the 5.0 m minimum surface clearance in `config/observatory/encounter_jwst.json`. Its rasterization throughput and collision clearance are not measured yet.

## 6. Evidence

- **Report:** `docs/reports/g1_17_detail_sensitivity_report.md`.
- **Anomaly run:** render pass `records/runs/render_fidelity_regression/lod_anomaly_fidelity_v1__20261019T034413Z__apmc5__3c05e9` (job 21737) and evaluation of record `records/runs/render_fidelity_regression/lod_anomaly_fidelity_v1__20261019T073707Z__apmc5__bdd496` (job 22006); proof set `docs/notebooks/lod_anomaly_fidelity_v1_full_bdd496`.
- **Decision records:** `/data/shared/assets/digital_twin/jwst_inspect_scene/versions/v2/dp_g1_a_working_lod.json` and `/data/shared/assets/digital_twin/roman_inspect_scene/versions/v4/dp_g1_a_working_lod.json`.
- **LOD sweep:** `lod_curve.csv` (sha256 `8e4b51a02eea6f553b668cc2c3a2c8f6e11ead4a03a8366e7592e597b84b92eb`) and `geometry_metrics.csv` (sha256 `28833411dcd15603f47e5ebb892b38d1e33851d9147c984e20ea02b9b641c177`) of attempt `target_build_v1__20260928T192814Z__apmc5__26d016`.
- **Anomaly registry:** `/data/shared/assets/digital_twin/jwst_anomaly_scenes/versions/v2/` (`SCENES.csv`, `ANOMALIES.csv`).
