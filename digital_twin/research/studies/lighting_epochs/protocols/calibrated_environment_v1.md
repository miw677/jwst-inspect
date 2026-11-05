# Calibrated Environment Protocol V1

We adapt the proven weeks 1 to 6 method into this study-owned experiment; the frozen originals stay pinned under `archive/m2_weeks_01_06/` and the measured M2 baselines remain the reference.

## Contents

- [1. Hypothesis](#1-hypothesis)
- [2. Conditions](#2-conditions)
- [3. Metrics](#3-metrics)
- [4. Acceptance](#4-acceptance)
- [5. Evidence](#5-evidence)

## 1. Hypothesis

A physically scaled environment layer, a star-map dome plus a TSIS-1 derived sun at the ephemeris epoch, exposes a Lambertian reference plate within the calibration tolerance, so every downstream render inherits measured rather than tuned lighting.

## 2. Conditions

- **Inputs:** the JPL Horizons ephemeris, the TSIS-1 solar spectrum, the NASA SVS star maps, and the CIE data under `data/cie/`, all read from the shared raw corpus by manifest.
- **Isolation:** the calibration plate is self-authored, so this stage depends on no other pipeline stage.

## 3. Metrics

- **Sun vector:** the epoch sun direction derives from the ephemeris states and is written with its epoch.
- **Illuminance:** the sun intensity derives from the integrated spectrum over the render band and is reported in lux.
- **Calibration:** the rendered plate luminance sits within the configured tolerance of the analytic expectation.
- **Presets:** the named lighting presets author as a variant set with per-preset sun geometry.

## 4. Acceptance

- The calibration gate passes at the configured tolerance and the environment layer, sun vector record, and preset variant layer publish to the attempt interface with the run's identity.

## 5. Evidence

- Sealed under `records/runs/lighting_epochs/<attempt_id>/`; the run's acceptance sheet and artifact manifest carry every number this protocol's verdict cites.
