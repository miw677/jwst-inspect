# Validation Renders Protocol V1

We adapt the proven weeks 1 to 6 method into this study-owned experiment; the frozen originals stay pinned under `archive/m2_weeks_01_06/` and the measured M2 baselines remain the reference.

## Contents

- [1. Hypothesis](#1-hypothesis)
- [2. Conditions](#2-conditions)
- [3. Metrics](#3-metrics)
- [4. Acceptance](#4-acceptance)
- [5. Evidence](#5-evidence)

## 1. Hypothesis

The composed scene renders a sidecar-complete path-traced validation set under calibrated exposure, the LOD sweep picks a working level whose image difference stays under the fidelity threshold at the measured noise floor, and every preset render reproduces from its sidecar alone.

## 2. Conditions

- **Upstream:** the composed labelled scene, the material library, the environment layer with presets, and the LOD candidates from the geometry stage.

## 3. Metrics

- **Baseline:** render throughput measured over the configured frames with warm-up discarded.
- **Validation set:** at least the release floor of path-traced views at the configured resolution and samples, each with a complete settings sidecar.
- **LOD:** the sweep gates candidates on the measured noise floor and records the working-LOD decision with its delta.
- **Presets:** every preset renders through the rig and one re-renders from its sidecar within the reproduction tolerance.
- **Filmstrip:** the rebuild stages render with difference heatmaps.

## 4. Acceptance

- The validation set, LOD decision, preset reproduction, and filmstrip all hold at their floors and the render evidence publishes with sidecars.

## 5. Evidence

- Sealed under `records/runs/render_fidelity_regression/<attempt_id>/`; the run's acceptance sheet and artifact manifest carry every number this protocol's verdict cites.
