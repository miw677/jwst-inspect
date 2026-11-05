# LWIR Sensor Fixture Protocol V1

We check the Warp LWIR sensor model of the inspector specification v1.1 on blackbody plates over the full 640 by 512 array before any thermal capture uses it.

## Contents

- [1. Hypothesis](#1-hypothesis)
- [2. Conditions](#2-conditions)
- [3. Metrics](#3-metrics)
- [4. Acceptance](#4-acceptance)
- [5. Evidence](#5-evidence)

## 1. Hypothesis

The model's band radiance, optics scaling, MTF, time-constant lag and NEDT noise reproduce the physics and the datasheet values the specification cites, so any later difference in a thermal capture comes from the scene and not from the sensor model.

## 2. Conditions

- **Configuration:** every physical value is read from `sensors.thermal_camera` of `interface/v2/inspector_spec_v1_1.yaml`; the fixture types none.
- **Plates:** uniform blackbody and grey plates, Nyquist column and row patterns, and a temperature step, all on the full array.
- **Device:** one CUDA device inside a Slurm allocation; the run refuses to start without one.

## 3. Metrics

- **Band radiance:** the Warp Gauss-Legendre band integral against adaptive quadrature and against the Widger-Woodall series, as relative error.
- **Scaling:** grey over blackbody plate against the emissivity, and focal-plane over scene radiance against transmission over f-number squared.
- **MTF:** modulation of a Nyquist pattern after the blur against the sourced on-axis MTF at Nyquist.
- **Lag:** step response at frame times against the first-order response of the sourced time constant.
- **Noise:** the per-pixel temporal, column and row standard deviations of the apparent temperature of a blackbody plate at the NEDT reference temperature, separated by a two-way decomposition of each frame, against the datasheet limits scaled by (f/#)^2 over transmission, per grade; a grade without a column or row limit must show no such term.

## 4. Acceptance

- Every gate in `outputs/tables/gates.csv` passes at its configured tolerance, and no pixel clamps at the inversion bracket.

## 5. Evidence

- The attempt's tables, figure sidecar and `run_summary.json`, the Slurm log and the accounting record of the job; sealed under `records/runs/inspector_physics/<attempt_id>/` when the specification is approved.
