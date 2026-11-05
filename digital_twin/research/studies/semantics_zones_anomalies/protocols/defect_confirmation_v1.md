# Anomaly Location And Detection Confirmation Protocol

## Contents

- [1. Question](#1-question)
- [2. Conditions](#2-conditions)
- [3. Metrics](#3-metrics)
- [4. Acceptance](#4-acceptance)
- [5. Evidence](#5-evidence)

## 1. Question

Does every anomaly the JWST anomaly scenes v3 release draws sit where its label maps it, and does an inspector image, taken with the inspector's own lens at or beyond its minimum clearance, detect it?

## 2. Conditions

- **Release:** `jwst_anomaly_scenes` v3 by its version path; its labels (`labels/damage_labels.csv`) and the sealed record of each scene run named in its `REPRODUCE.json`.
- **Captures:** every damaged capture each scene run kept and its healthy twin, in every lighting preset and view; a capture is an inspector view when its lens is the inspector camera's and its range is at or beyond the minimum clearance; the magnified diagnostic view is not.
- **Images:** the camera-model image (`renders/sensor/ev+0`, Poisson signal, dark noise, 12-bit quantisation) where the run kept one, otherwise the rendered 8-bit image.
- **Location:** the mapped centre, projected through the capture's own camera, against the pixels of the anomaly's own prims in the capture's instance buffer.
- **Detection:** the largest change from the healthy twin inside the anomaly's projected footprint over the same pair's noise in a ring around it, required to reach the threshold, to exceed every same-size window on the anomaly's own replacement patch away from its footprint, to exceed every seeded empty window of the same capture, and to be contained: the connected change around the peak lies inside the footprint, since damage cannot change pixels beyond its projection while a patch that shades differently shifts streaks across many.

## 3. Metrics

- **Location:** the distance from the projected centre to the nearest pixel of the anomaly's prims against its footprint radius.
- **Detection:** the footprint change over noise, the patch and empty-window maxima, and per anomaly the closest inspector range and lighting that detect it.
- **False alarm:** the fraction of empty windows that reach the threshold, and the fraction that, taken in turn as the candidate, would pass the full decision rule against the other empty windows of their capture.

## 4. Acceptance

- **Coverage:** every drawn anomaly measured.
- **Location:** every drawn anomaly confirmed in at least one capture.
- **False alarm:** empty windows passing the decision rule at most `DT_GATE_CONFIRM_FALSE_ALARM`, default 1 percent.
- **Statement:** each anomaly's detection is stated with its numbers whether or not it is detected; an anomaly that no inspector view detects is reported with its projected size and the change measured, never resized.

## 5. Evidence

- **Tables:** `outputs/tables/{captures,anomaly_verdicts,family_summary,gaps,gates}.csv` and `captures.parquet` with every empty-window value.
- **Figures:** `outputs/figures/{location_detection,verdict_matrix,capture_gallery,compute_usage}.png` with sidecars.
