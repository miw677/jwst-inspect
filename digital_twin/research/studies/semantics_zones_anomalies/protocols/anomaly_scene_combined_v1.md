# Combined Anomaly Scene Protocol V1

## Contents

- [1. Hypothesis](#1-hypothesis)
- [2. Conditions](#2-conditions)
- [3. Metrics](#3-metrics)
- [4. Acceptance](#4-acceptance)
- [5. Evidence](#5-evidence)
- [6. Handoff](#6-handoff)

## 1. Hypothesis

The isolated layers that the anomaly-scene runs of record wrote over the pinned JWST scene can be composed into one scene carrying several anomalies at once without any layer changing another's geometry, holes or measured observability, so Group 2 receives a combined multi-anomaly scene (D-apmc5-301) built only from results already gated or approved (D-apmc5-486).

## 2. Conditions

- **Inputs:** the anomaly-scene attempts named by `DT_COMBINED_SCENE_ATTEMPTS`, the CP3 `sunshield_thermal_v1` run of record named by `DT_COMBINED_THERMAL_ATTEMPT` and the leak run named by `DT_COMBINED_LEAK_ATTEMPT`; no physics is rerun.
- **Selection:** per family class and recurrence band, the severity draw nearest the configured percentile; per source scene and family class, the primary record; both rules and the conflict priority come from `config/targets/jwst/anomaly_scene_combined_v1.yaml` and their knobs.
- **Composition:** every drawn anomaly's layers copied byte for byte, a merged layer authoring the union of the hole lists on each host several layers cut, the anomalies' own source views as cameras, and the pinned stage by its published `versions/<version>` path.
- **Conflicts:** two anomalies that replace the same host faces cannot both be drawn without re-cutting one into the other; the later family in the priority becomes a not-drawn truth row.
- **Captures:** RTX path tracing of the healthy and combined roots, one launch per state and family preset with that preset's published calibration view, sample count, exposure and Kit contract; each anomaly's family preset in test mode and every published preset in full mode.
- **Channels:** the render, the inspector camera model of `inspector_spec_v1_1.yaml` at the exposure-change stops, the range channel, and the LWIR chain `lwir_sensor.camera_frame` over `lwir.render` (D-apmc5-376) with the CP3 cell temperatures and each perforation's CP3 hot spot.
- **Not drawn:** MLI damage (D-apmc5-379) and the leak plume (signatures of its run of record) as truth rows with reasons.

## 3. Metrics

- **Isolation:** per layer, pairwise between anomalies, composed against healthy, and each anomaly's composed prims against its own source scene.
- **Separation:** distance between drawn sites less each footprint's reach.
- **Observability:** per anomaly, footprint, preset, view and channel, the status and contrast pixels; cross-talk pixels of other anomalies in each measured disc; agreement with the source run's verdicts and, for LWIR, its thermal contrast.

## 4. Acceptance

- **Isolation:** every copied layer is byte-identical to its source and passes isolation; no drawn pair conflicts; the composed scene changes nothing outside the drawn subtrees and the merged holes; every drawn anomaly's prims compose as in its source scene.
- **Cross-talk:** no other anomaly's pixels inside any measured disc.
- **Truth:** every drawn record validates against the shared schema and carries its source run, approval state and gaps.
- **Captures:** every pair is matched in camera, render settings and exposure.

## 5. Evidence

- **Run:** the executed notebook, its HTML and PDF from a scheduled allocation, with the attempt's tables, figures, sidecars, renders and capture reports.

## 6. Handoff

- **Group 2:** the scene folder of the full-mode run, once the sources' records are sealed, its commit is on canonical main and the CP5b review passes.
