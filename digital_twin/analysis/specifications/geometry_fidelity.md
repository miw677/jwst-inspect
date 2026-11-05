# Geometry Fidelity Specification

Metric plan for the geometry_rebuild_v1 experiment family: how rebuilt geometry is scored against its source and its published dimensions.

## Contents

- [1. Question](#1-question)
- [2. Metrics](#2-metrics)
- [3. Selection](#3-selection)
- [4. Uncertainty](#4-uncertainty)

## 1. Question

Does the rebuilt hierarchy reproduce the raw source geometry and the published dimensions of the real observatory within stated tolerances?

## 2. Metrics

- **Chamfer distance (m):** area-weighted bidirectional mean over sampled surface points between the raw aligned import and the rebuilt candidate, computed on the allocation device with Warp; ceiling from the `GEOMETRY_CHAMFER_CEILING_M` knob mapped to its ratified floor.
- **F-score at tolerance:** fraction of samples within each physical tolerance in `GEOMETRY_TOLERANCES_M`, reported per tolerance rung.
- **Scale residual (fraction):** measured extent against each cited published dimension in the target's reference dimensions file, gated by `SCALE_TOLERANCE`.
- **Alignment residual (fraction):** bounding-radius residual of the aligned import against the reference envelope, gated by `RAW_ALIGN_TOLERANCE`.

## 3. Selection

Sample counts come from `GEOMETRY_METRICS_SAMPLES`, area-weighted per mesh; every comparison names its source and candidate layer by run id and sha256 in the run's artifact manifest.

## 4. Uncertainty

Sampling noise is bounded by re-running the metric at the test-mode sample count and reporting the delta beside the full-count value; a metric whose verdict changes between counts is undersampled and fails rather than passes.
