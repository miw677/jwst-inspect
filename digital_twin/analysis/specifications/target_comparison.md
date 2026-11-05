# Target Comparison Specification

Metric plan for the target_swap_benchmark family under the reuse_reproduction study: how a pipeline rebuild of a new telescope is scored against its published reference model.

## Contents

- [1. Question](#1-question)
- [2. Metrics](#2-metrics)
- [3. Selection](#3-selection)
- [4. Uncertainty](#4-uncertainty)

## 1. Question

Given only a new target's raw NASA sources and a target config layer, does the unchanged pipeline rebuild a digital twin whose geometry and appearance match the published reference model within the same tolerances the JWST build met?

## 2. Metrics

- **Geometry:** Warp chamfer and F-score between the rebuilt candidate and the reference stage converted from the published NASA model, at the tolerances in `GEOMETRY_TOLERANCES_M`.
- **Scale:** measured extents against the target's cited published dimensions within `SCALE_TOLERANCE`.
- **Gate:** the same eight acceptance dimensions the JWST release gate runs, on the packaged candidate.
- **Visual:** matched-view path-traced pairs, rebuilt beside reference, rendered through the same rig with the same exposure contract, published with sidecars; differences are reported as subject-pixel deltas, not adjectives.
- **Stage degradation:** any stage that requires target data the corpus lacks reports SKIPPED or BLOCKED with the missing input named; a silent pass on missing data is a defect.

## 3. Selection

The reference stage is the published NASA model converted through the same import path as the JWST model A conversion; raw sources and their manifest rows pin the inputs by sha256 and URL.

## 4. Uncertainty

Geometry metrics report both sample counts as in the geometry fidelity specification; visual deltas carry the measured repeat noise of the render pair so a difference below noise is reported as indistinguishable.
