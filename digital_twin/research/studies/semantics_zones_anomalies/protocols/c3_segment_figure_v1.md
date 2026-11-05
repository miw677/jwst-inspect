# C3 Segment Figure Protocol V1

## Contents

- [1. Hypothesis](#1-hypothesis)
- [2. Conditions](#2-conditions)
- [3. Metrics](#3-metrics)
- [4. Acceptance](#4-acceptance)
- [5. Evidence](#5-evidence)

## 1. Hypothesis

The measured segment-scale figure change of JWST primary segment C3, imposed on the scene's C3 segment as a surface displacement, is or is not observable to the inspector at its mission ranges, including where the camera sees the sun's specular reflection on the change.

## 2. Conditions

- **Figure:** post-correction minus pre-hit WSS OPD over the segment's reported pixels, piston and both slopes removed as segment pose, unreported hexagon pixels filled by the discrete biharmonic surface with the Clough-Tocher interpolant as comparison, made pose-free over the hexagon.
- **Surface:** height along the reflective-side normal is sign times OPD over twice the cosine of the host's incidence on V1; the sign and the factor of two are quoted from stpsf and poppy at pinned commits.
- **Frame:** pupil columns follow +V2 and rows +V3 (entrance-pupil orientation); the map is registered to the segment edges by the WSS-over-scene apothem ratio and follows the scene's V2-V3 axes without rotation; the clocking residual is measured and recorded.
- **Layer:** the host's whole front surface is one patch; the map spans it and the layer's edge rule carries heights and slopes to the patch boundary.
- **Views:** close-up and survey presets toward the family reference camera, and glint views on the reflection of the glare preset's sun about the bump normal, at the same ranges.

## 3. Metrics

- **Map:** figure rms, peak-to-valley, maximum and p99 slope, fill disagreement, post repeatability.
- **Layer:** readback height and slope error against the map, rim step, float32 step.
- **Observability:** D-apmc5-346 contrast verdict on the bump footprint per preset and view, the largest change over the projected segment against the rest of the frame, the camera-model verdict per exposure stop and the range-channel verdict.

## 4. Acceptance

- **Isolation:** layer and composed diff PASS.
- **Readback:** slope error well below the map's own slope.
- **Measurement:** every planned view rendered with a clear line of sight and measured.

## 5. Evidence

- **Run:** the executed notebook, its tables, figures with sidecars, the truth record and the Slurm accounting of the job.
