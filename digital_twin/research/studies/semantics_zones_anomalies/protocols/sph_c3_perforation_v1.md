# SPH C3 Facesheet Perforation Protocol

## Contents

- [1. Hypothesis](#1-hypothesis)
- [2. Conditions](#2-conditions)
- [3. Metrics](#3-metrics)
- [4. Acceptance](#4-acceptance)
- [5. Evidence](#5-evidence)

## 1. Hypothesis

Menzel 2023 attributes the May 2022 C3 change to a micrometeoroid that penetrated the beryllium segment and struck the whiffletree behind it. A semi-infinite beryllium target cannot show that, so we cut the C3 half-space case at the facesheet thickness the public sources bracket and ask whether the same impact perforates the facesheet into its open-back pocket and what leaves the rear face toward the whiffletree.

## 2. Conditions

- **Base case:** the sph_crater_cp1b C3 flight case, its fused-silica projectile, speed, spacing, graded shells, Steinberg beryllium with its spall cutoff, run end and solver build unchanged; the uncut particle file must reproduce the half-space run's input digest.
- **Plate:** target particles below the facesheet thickness are dropped, which leaves a free back face over an open pocket and a free lateral edge at the half-space domain radius. The rib boundary is not modelled; the domain radius lies inside the mean pocket, so the free back face is the simplest bound.
- **Thickness:** one row of the facesheet bracket, which carries the stated machined values, the AMSD heritage face plate and the mass-budget limits with their sources.
- **Resolution:** the fine region keeps the half-space radius, so a plate thicker than that radius has its rear face in the graded shells; the case record states the rear-face spacing.

## 3. Metrics

- **Perforation:** a through-hole in projection of the plate sheet inside its original slab, the sph_perforation_v1 hole measure, and the first dump that shows it.
- **Rear face:** the lowest plate material below the original rear face and the mass that has left it.
- **Debris:** mass by material, kinetic energy, mass quantiles of speed and cone angle, and the ballistic footprint radius enclosing 90 percent of the debris mass at the substrate back plane, compared with the inscribed radius of a mean pocket for the unsourced cell shapes.

## 4. Acceptance

- **Comparable:** the uncut particles reproduce the half-space input digest.
- **Hole measure:** no through-hole in the initial state.
- **Energy:** drift within 1 percent when the run completes.

## 5. Evidence

- **Runs:** `outputs/runs/<case>_plate_<row>/` with `plate_series.csv`, `plate_metrics.json` and the cross-section figure and sidecar.
- **Telemetry:** `logs/<case>_plate_<row>_gpu_samples.csv` and the preflight probe record.
