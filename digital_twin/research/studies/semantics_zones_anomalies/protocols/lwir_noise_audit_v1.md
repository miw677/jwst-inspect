# LWIR Noise Audit V1

## Contents

- [1. Question](#1-question)
- [2. Method](#2-method)
- [3. Acceptance](#3-acceptance)

## 1. Question

The perforation scene's LWIR observability threshold is a detection multiple of the noise measured on each frame's surround. We test whether that measured noise is sensor noise, scene structure or a code fault, so the threshold rests on the camera alone.

## 2. Method

- **Uniform scenes:** run `lwir_sensor.camera_frame` on uniform band-radiance scenes at the NEDT reference temperature and at the run's surround temperatures, and recover the noise two ways: noisy minus noise-free, and the difference of two independent noisy realisations over the square root of two. Compare each with the datasheet terms referred to the scene through the lens and scaled by the band-radiance slope at the reference over the slope at the scene temperature.
- **Saved frames:** reproduce each damaged frame's surround residual from the saved noisy and noise-free apparent temperatures, refer it to the reference temperature through the band radiance, and split the row and column line means from the per-pixel temporal residual.
- **Verdicts:** recompute every LWIR verdict from the saved frames with the noise-only estimator, without re-rendering.

## 3. Acceptance

Every recovered noise on a uniform scene lies within the stated tolerance of its slope-scaled datasheet value, and every saved frame's residual lies within the same tolerance of the value its surround temperatures predict.
