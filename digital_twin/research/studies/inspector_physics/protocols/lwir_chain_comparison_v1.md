# LWIR Chain Comparison Protocol V1

We run one band-radiance image from the session A renderer through both LWIR camera chains with matched settings and report where they differ, term by term, so the single LWIR model of D-apmc5-370 states what the scene part hands the camera part and what the camera part adds.

## Contents

- [1. Hypothesis](#1-hypothesis)
- [2. Conditions](#2-conditions)
- [3. Metrics](#3-metrics)
- [4. Acceptance](#4-acceptance)
- [5. Evidence](#5-evidence)

## 1. Hypothesis

With the same lens and the same datasheet noise limits, `dtlib.lwir.sensor_frame` and `dtlib.lwir_sensor.camera_frame` agree on the noise split and the NEDT scaling, and differ only by the MTF form, the range defocus, the bolometer lag and the image border, each of which the comparison measures.

## 2. Conditions

- **Scene:** a blackbody plate split at the optical axis into a hot half and a half at the NEDT reference temperature, rendered by `dtlib.lwir.render` with `dtlib.lwir.camera_rays` at the thermal pitch and focal length, once at the focus distance and once at a second range.
- **Matched settings:** both chains take the selected lens f-number and transmission and the selected grade's temporal, column and row limits from `interface/v2/inspector_spec_v1_1.yaml`; `sensor_frame` reads its noise slope at the datasheet reference temperature instead of its own default, and the default's effect is reported.
- **Device:** one CUDA device inside a Slurm allocation; `sensor_frame` runs on CuPy and `camera_frame` on Warp.

## 3. Metrics

- **MTF:** each chain's Nyquist MTF and the Nyquist modulation of the rendered edge's line spread function, and the 10 to 90 percent edge width.
- **Defocus:** the blur diameter at the second range and the edge modulation it leaves.
- **Lag:** the fraction of a temperature step reached one frame after it.
- **NEDT scaling:** the lens factor, the band-radiance slope and the scene-referred sigma of each noise term.
- **Noise split:** the temporal, column and row standard deviations of each chain's apparent-temperature residual on the reference half, against the configured limits.

## 4. Acceptance

- Every gate in `outputs/tables/gates.csv` passes: the render reproduces each half's band radiance, the camera chain's edge modulation equals its sourced MTF with and without defocus, and both chains reproduce each configured noise term within the NEDT tolerance. The remaining rows of `outputs/tables/terms.csv` are reported differences, not gates.

## 5. Evidence

- The attempt's tables, figure sidecar and `run_summary.json`, the Slurm log and the accounting record of the job; sealed under `records/runs/inspector_physics/<attempt_id>/` when the specification is approved.
