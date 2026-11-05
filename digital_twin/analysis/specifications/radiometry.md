# Radiometry Specification

Metric plan for the calibrated_environment_v1 and measured_materials_v1 experiment families: how lighting scale and material response are grounded in measured data.

## Contents

- [1. Question](#1-question)
- [2. Metrics](#2-metrics)
- [3. Selection](#3-selection)
- [4. Uncertainty](#4-uncertainty)

## 1. Question

Do the scene's lighting and materials derive from published measurements, and does the renderer reproduce the analytic expectation those measurements imply?

## 2. Metrics

- **Sun illuminance (lux):** the TSIS-1 spectrum integrated over the render band through the CIE observer, compared against the configured solar-constant reference within `SOLAR_CONSTANT_TOLERANCE`.
- **Calibration ratio:** rendered Lambertian plate luminance over the analytic expectation, gated by `CAL_TOLERANCE`.
- **Spectral grounding:** every coating element in `REQUIRED_COATING_ELEMENTS` resolves to a measured n and k table covering the render band, with band gaps named.
- **Conversion fidelity (fraction):** referenced texture maps converting at native resolution, floor `CONVERSION_FIDELITY_FLOOR`; byte identity across `REGENERATION_RUNS` independent conversions.
- **Glare ratio (stops):** gold-to-aluminium luminance ratio on release masks against the measured reflectance ratio, tolerance `GLARE_RATIO_TOL_STOPS`, measured by the release gate.

## 3. Selection

Tables are named per material by knob (`GOLD_TABLE`, `KAPTON_ALUMINIUM_TABLE`, `MLI_ALUMINIUM_TABLE`, `TRUSS_ALUMINIUM_TABLE`, `BUS_ALUMINIUM_TABLE`); the reference wavelength is `MATERIAL_REFERENCE_WAVELENGTH_NM`.

## 4. Uncertainty

Calibration renders use a sample count high enough that residual path-tracing noise sits far inside the gate tolerance; the noise contribution is reported beside the ratio from the repeat renders the gate takes.
