# G1-17 Diagnostic Detail Sensitivity Report

- **For:** Yi-wei Liu and Chi Chun Siu (Group 2 Benchmark), Justin Wei and Arturo (Group 3 Autonomous Inspection), Arthur Perotti (`apmc5`, delivery owner), Michal Maciejewski (reviewer).
- **From:** our team (Digital Twin), task card [G1-17](http://jwst-ws:3970/gittemu/task/G1-17), owner Swapnil Daingade.
- **As of:** October 19, 2026, after the full anomaly run of record (render job 21737, evaluation job 22006).
- **Scope:** detail sensitivity of `jwst_inspect_scene` v2 and `roman_inspect_scene` v4, the noise-floor scaling behind DP-G1-A, and the rendered anomaly mask check over every scene of `jwst_anomaly_scenes` v2.

## Contents

- [1. Summary](#1-summary)
- [2. Task Mandate](#2-task-mandate)
- [3. Working Detail Decision On JWST V2](#3-working-detail-decision-on-jwst-v2)
- [4. Noise Floor Across Sample Counts](#4-noise-floor-across-sample-counts)
- [5. Geometric And Visual Sensitivity](#5-geometric-and-visual-sensitivity)
- [6. Render Cost And Memory](#6-render-cost-and-memory)
- [7. Protected Geometry Per Target](#7-protected-geometry-per-target)
- [8. Anomaly Fidelity Across The Release](#8-anomaly-fidelity-across-the-release)
- [9. Recommended Consumer Configurations](#9-recommended-consumer-configurations)
- [10. Limits](#10-limits)
- [11. Evidence](#11-evidence)

## 1. Summary

- **Anomalies survive every detail level:** across all 27 scenes and 30 labeled roots of `jwst_anomaly_scenes` v2, rendered at the inspector frame of 2464 by 2056 at 64 samples under each of `reference`, `lod_r0500`, `lod_r0250` and `lod_r0100`, no fault is deleted and every visible anomaly mask matches the reference render exactly: mean and minimum mask IoU 1.000000 on each LOD arm over 241 visible anomaly-view footprints per arm, 170 of them resolvable, with zero change in mask pixel count. G1-17's acceptance "no chosen detail level deletes a required resolvable fault" is met for all three overlays.
- **The check reproduces the release:** the reference render matches the release's published masks on 139 gated masks at mean IoU 0.99992 (minimum 0.99865) with no miss; 9 tear masks whose openings project to under 0.06 px are recorded, not gated.
- **Working detail:** DP-G1-A on JWST v2 selected `lod_r0100` at 64 samples (image delta 0.004194, detect ratio 0.711 against a noise floor of 0.005897); it keeps 367,004 of 493,785 faces because the mirrors, sunshield layers and secondary support are protected.
- **No render gain:** `lod_r0100` costs a median 0.977 of the reference capture time on the same root in the full run (range 0.61 to 1.43 over 30 roots) at the same peak process memory, and the LOD sweep shows the same at 64, 256 and 1024 samples.
- **High sample counts see the decimation:** at 1024 samples `lod_r0100` has image delta 0.003043 against a noise floor of 0.000824, a detect ratio of 3.693 above the 3.0 threshold.
- **Recommendation:** path-traced consumers keep the full reference scene, because the overlays buy no time or memory and `lod_r0100` becomes detectable at 1024 samples; an overlay is safe for anomaly labels wherever a consumer needs fewer faces, since no overlay changes a single damage pixel (section 9).

## 2. Task Mandate

- **Goal:** choose level of detail from measured geometric, visual and computational error, including its effect on anomaly visibility.
- **Work:** preserve the accepted fidelity-versus-compute curve and DP-G1-A; compare at least three detail configurations on diagnostic scenes while protecting mirrors, supports and thin membranes; measure two-way surface distance, image error, render cost, memory and anomaly mask and visibility changes; include Roman's protected geometry.
- **Acceptance:** protected component counts hold at every tested detail; noise floor measured before image comparison; no chosen detail level deletes a required resolvable fault; a changed default has measured justification and versioned configuration; failure to find a smaller acceptable asset validly retains full detail.
- **Handoff:** the diagnostic detail recommendation to Yi-wei Liu, Arturo and Justin Wei, due October 16.

## 3. Working Detail Decision On JWST V2

DP-G1-A is recorded in `/data/shared/assets/digital_twin/jwst_inspect_scene/versions/v2/dp_g1_a_working_lod.json`, decided by run `20260928T195529Z_validation_renders_v1_full` of attempt `target_build_v1__20260928T192814Z__apmc5__26d016`.

- **Decision:** `state` decided, `working_lod` `lod_r0100`, `rung_spp` 64, threshold 0.02, detect ratio 3.0, `faces_after` 367,004.
- **Reason recorded:** at 64 samples three candidates are admissible (delta at most 0.02, not detected at ratio 3.0), and `lod_r0100` is the coarsest, with delta 0.004194.
- **Curve:** `lod_curve.csv` of that run, sha256 `8e4b51a02eea6f553b668cc2c3a2c8f6e11ead4a03a8366e7592e597b84b92eb`.
- **Rung rule:** `dtlib/imagecompare.py` picks the smallest sample rung whose noise floor times the detect ratio fits under the threshold; on JWST v2 that is 64 samples (0.005897 times 3.0 is 0.01769).

## 4. Noise Floor Across Sample Counts

From `lod_curve.csv` of the v2 target build:

- **64 samples:** noise floor 0.005897.
- **256 samples:** 0.003331, 1.77 times lower for four times the samples.
- **1024 samples:** 0.000824, 4.04 times lower again.
- **Reading:** the floor does not fall as one over the square root of the samples (2.0 per fourfold step). The cause is not isolated here. The consequence is that decimation deltas stay below detection at 64 and 256 samples and `lod_r0100` is detected at 1024.

## 5. Geometric And Visual Sensitivity

From `geometry_metrics.csv` of run `20260928T192945Z_geometry_rebuild_v1_full` (sha256 `28833411dcd15603f47e5ebb892b38d1e33851d9147c984e20ea02b9b641c177`) and `lod_curve.csv`:

- **Reference:** 493,785 triangles and 508,474 points.
- **`lod_r0500`:** 407,602 triangles (82.5 percent), Chamfer 3.64 mm, sampled Hausdorff 0.4444 m, F-score 0.9336 at 5 mm, 0.9788 at 20 mm, 0.9937 at 50 mm.
- **`lod_r0250`:** 378,638 triangles (76.7 percent), Chamfer 4.23 mm, Hausdorff 0.4444 m, F-score 0.9205, 0.9747, 0.9926.
- **`lod_r0100`:** 367,004 triangles (74.3 percent) and 435,818 points (85.7 percent), Chamfer 4.98 mm, Hausdorff 0.4606 m, F-score 0.8965, 0.9720, 0.9920.
- **Image delta and detect ratio, 64 samples:** `lod_r0500` 0.003518 and 0.597, `lod_r0250` 0.003122 and 0.530, `lod_r0100` 0.004194 and 0.711; none detected.
- **256 samples:** 0.003025 and 0.908, 0.002479 and 0.745, 0.003700 and 1.111; none detected.
- **1024 samples:** 0.002346 and 2.848, 0.002076 and 2.519, 0.003043 and 3.693; only `lod_r0100` detected.

## 6. Render Cost And Memory

- **LOD sweep (`lod_curve.csv`):** per frame at 64 samples the reference takes 0.068 s and `lod_r0100` 0.119 s; at 256 samples 1.814 s and 1.910 s; at 1024 samples 8.779 s and 8.499 s. Peak device memory stays between 10,512 and 10,635 MiB across every arm and rung.
- **Full anomaly run (job 21737, four workers sharing the admin card):** mean capture per arm launch 310.0 s for the reference, 309.5 s for `lod_r0500`, 303.3 s for `lod_r0250` and 303.3 s for `lod_r0100`, a median of 46.7 against 47.7 s per view; per root, `lod_r0100` takes a median 0.977 of the reference's capture time (0.61 to 1.43). Peak Kit process memory is 9,109 MiB for the reference and 9,201 MiB for the LOD arms.
- **Reading:** removing 126,781 faces from unprotected structure changes neither path-traced frame time nor memory in a way a consumer can bank on.

## 7. Protected Geometry Per Target

- **JWST (`config/targets/jwst/target.yaml`):** `LOD_PROTECT_PATTERNS` is `/World/PrimaryMirror`, `/World/Sunshield`, `/World/SecondarySupport`; `LOD_REQUIRE_PROTECTED` adds each of the five sunshield layers. The full run asserted that every point under those three prefixes is identical to the reference on all 90 composed LOD stages (30 roots times three overlays) before rendering.
- **Roman (`config/targets/roman/target.yaml`):** `/World/PrimaryMirror`, `/World/SolarArraySunShield`, `/World/HighGainAntenna`, `/World/OpticalBarrel`. DP-G1-A for Roman v4 (`/data/shared/assets/digital_twin/roman_inspect_scene/versions/v4/dp_g1_a_working_lod.json`) is decided at 1024 samples (delta 0.009135, detect ratio 1.772, 309,440 faces), because Roman's noise floors at 64 samples (0.0662) and 256 samples (0.0228) times 3.0 exceed 0.02, while 0.00515 at 1024 samples fits.

## 8. Anomaly Fidelity Across The Release

Experiment `lod_anomaly_fidelity_v1` (protocol `research/studies/render_fidelity_regression/protocols/lod_anomaly_fidelity_v1.md`) composed every labeled root of the release with each overlay sublayered over it, verified the composed stages, rendered every declared view of every arm with `programs.capture_suite`, and compared each LOD arm's anomaly masks with the reference render's.

- **Coverage:** 27 scenes, 30 labeled roots, 120 arm launches and 1,084 view renders; 59 anomalies (drawn in four families), 26,072 records over arms, views and footprints.
- **Acceptance:** verdict PASS; 0 faults deleted against a ceiling of 0; mean and minimum mask IoU 1.000000 against a floor of 0.999 on the mean; no visible mask changed its pixel count on any arm.
- **Per family on `lod_r0100` (visible anomaly-view footprints, of which resolvable):** micrometeoroid craters 147 (115), film perforations 85 (47), membrane tears 5 (4), segment figure 4 (4); identical counts and IoU 1.0 on `lod_r0500` and `lod_r0250`.
- **What is visible:** 50 of the 59 anomalies are visible in at least one declared view; the other 9 are not visible in the reference render either, so no detail level can delete them.
- **Check against the release:** the reference render's masks are compared with the release's published masks before any LOD metric is computed. 148 published masks are scored: 139 crater, perforation and figure masks gate at mean IoU 0.99992 and minimum 0.99865 with no miss. The 9 tear masks are recorded, not gated, because a 7.7 micrometre opening projects to 0.007 to 0.054 px and the release classes every tear capture unresolved; 5 match exactly, and the 4 that do not are the same tear in the four combined scenes, whose 2 published pixels fall on its coated-layer patch in our render (D-apmc5-619).
- **How the masks are built:** each anomaly's replacement mesh inside its physical footprint in its recorded tangent frame, as the release builds them; for a through-hole perforation also the pixels that look through the hole, rebuilt from the one capture by intersecting each ray with the host plane inside the hole's disc (0.9997 and 0.9999 IoU against the release on the perforations checked before the run).

## 9. Recommended Consumer Configurations

Applying G1-17's rule that failing to find a smaller acceptable asset validly retains full detail:

- **Group 2, Replicator synthetic data:** keep the full reference `jwst_inspect_scene` v2. The overlays save no frame time or memory under path tracing (section 6) and `lod_r0100` is detectable at 1024 samples. Anomaly masks and labels would not change on any overlay (section 8), so the choice rests on cost and appearance, not on label safety.
- **Group 3, path-traced evaluation:** keep the full reference model for the same reasons.
- **Group 3, real-time lanes and collision meshes:** `lod_r0100` preserves every damage pixel and every protected component, with a sampled Hausdorff deviation of 0.461 m, 9.2 percent of the 5.0 m minimum surface clearance in `config/observatory/encounter_jwst.json`; its rasterization throughput and collision clearance are not measured here.

## 10. Limits

- **Mask check, not appearance:** the anomaly run measures damage masks, deletions and resolvability; image change on the simplified unprotected structure is the LOD sweep's geometric distance and noise-floor ratio (sections 4 and 5).
- **One sample count:** every arm renders at 64 samples, the DP-G1-A rung; masks come from instance segmentation and do not depend on the sample count.
- **Deposits not evaluated:** the release's perforation deposit footprints have no counterpart here; every one of its 324 deposit masks is empty.
- **Segment 13 in `figure_c3`:** Kit logs "Invalid mesh topology found in /World/PrimaryMirror/Segment_13/Geom. Geometry will be ignored" in all four arms of that scene, reference included, so the host segment is absent from those renders while the figure patch renders; it comes from the release scene, not from decimation, and is reported to the release owner.
- **Raw buffers:** the sealed full-run record keeps every capture report, sidecar, labels file, preview and log but not the 87.9 GB of raw `.npy` buffers, which regenerate from the sealed commit in 3.25 h on the admin card (D-apmc5-620).

## 11. Evidence

- **Render pass:** `records/runs/render_fidelity_regression/lod_anomaly_fidelity_v1__20261019T034413Z__apmc5__3c05e9`, job 21737 at commit `bad8ec71`: 120 arm launches, 1,084 view renders in 11,686.9 s on four workers, render-phase GPU utilization median and p95 100 percent, preflight probe SM median 100 at 298.3 of 318 W (`reports/render_throughput.json`, `probe.json`); its evaluation stopped on the tear rule fixed in D-apmc5-619.
- **Evaluation of record:** `records/runs/render_fidelity_regression/lod_anomaly_fidelity_v1__20261019T073707Z__apmc5__bdd496`, job 22006 at commit `ed31a789`, the renders of job 21737 reused: `reports/lod_anomaly_metrics.parquet` and `.csv`, `reports/lod_anomaly_summary.json`, `reports/sanity_gate.csv`, six figures with sidecars.
- **Proof set:** `docs/notebooks/lod_anomaly_fidelity_v1_full_bdd496` (executed notebook, HTML and PDF with manifest).
- **Worker ladder:** records `lod_anomaly_fidelity_v1__20261019T021819Z__apmc5__52087d` (1 worker, 23.85 arms per hour, job 21587), `lod_anomaly_fidelity_v1__20261019T031022Z__apmc5__f9a5f0` (4 workers, 62.95, job 21725) and `lod_anomaly_fidelity_v1__20261019T031022Z__apmc5__66c383` (9 workers, 57.28, job 21680); the cancelled job 21631 is `lod_anomaly_fidelity_v1__20261019T025210Z__apmc5__db96a5` (D-apmc5-618).
- **LOD sweep:** `records/runs/reuse_reproduction/target_build_v1__20260928T192814Z__apmc5__26d016/attempt/outputs/runs/20260928T195529Z_validation_renders_v1_full/reports/lod_curve.csv` and `.../20260928T192945Z_geometry_rebuild_v1_full/reports/geometry_metrics.csv`.
- **Decisions:** DP-G1-A records above; D-sdaingade-005 to D-sdaingade-007; D-apmc5-618 to D-apmc5-621.
