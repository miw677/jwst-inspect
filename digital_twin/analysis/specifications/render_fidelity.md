# Render Fidelity Specification

Metric plan for the validation_renders_v1 experiment family: how render evidence is scored and how the working LOD is chosen.

## Contents

- [1. Question](#1-question)
- [2. Metrics](#2-metrics)
- [3. Selection](#3-selection)
- [4. Uncertainty](#4-uncertainty)

## 1. Question

Does the composed scene render a reproducible, correctly exposed validation set, and which level of detail is visually indistinguishable from the full-resolution reference at measured noise?

## 2. Metrics

- **Exposure:** subject-pixel median inside `EXPOSURE_MEDIAN_MIN`..`EXPOSURE_MEDIAN_MAX` with clipped fraction under `EXPOSURE_CLIPPED_MAX`, per view.
- **Reproduction (fraction):** a preset re-rendered from its sidecar alone lands within `EXPOSURE_REPRODUCTION_TOLERANCE` of the original's subject median.
- **LOD delta (fraction):** mean absolute subject-pixel difference of each candidate against the converged reference, detected only above `LOD_DETECT_RATIO` times the measured repeat noise, decided against `LOD_FIDELITY_THRESHOLD`.
- **Throughput (s/frame):** median frame time over `RENDER_BASELINE_FRAMES` after warm-up, the baseline every later sweep is sized from.

## 3. Selection

Views come from the canonical rig by name; sun geometry per view from the configured offsets; the sweep's sample ladder climbs `LOD_SWEEP_SPP_LADDER` until the noise floor resolves the threshold.

## 4. Uncertainty

Within-condition noise is measured by `NOISE_FLOOR_REPEATS` identical renders (denoiser on) plus `LOD_DENOISER_OFF_REPEATS` with the denoiser declared off; a deterministic accumulator falls back to the residual against a `LOD_FLOOR_ANCHOR_FACTOR` times converged anchor.
