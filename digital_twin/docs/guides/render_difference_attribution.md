# Render Difference Attribution

Our team compares render lanes (the path tracer, the RTX real-time modes, Hydra Storm and nvdiffrast) on the same scene and views, and any difference between two frames has several possible owners. This guide is the order in which we attribute a difference, and the artifact that decides each step, so a number in a report is never read as a renderer effect before the steps ahead of it have been ruled out.

## Contents

- [1. Geometry First](#1-geometry-first)
- [2. Encoding And Exposure](#2-encoding-and-exposure)
- [3. The Reference Noise Floor](#3-the-reference-noise-floor)
- [4. Material Model Against Renderer](#4-material-model-against-renderer)
- [5. Reconstruction And Effects](#5-reconstruction-and-effects)
- [6. Primary Visibility](#6-primary-visibility)
- [7. Checklist](#7-checklist)

## 1. Geometry First

- **Question:** do both lanes place every point where the published pinhole intrinsics put it, and return the same distance?
- **Decided by:** `lane_fixtures_v1`, whose certificate reads each lane's edge and depth errors against plan section 3.2's bars (0.5 px over the field of view; the larger of 1 mm and 0.1 percent of range) and against the lane's own repeat floor.
- **Why first:** a lane that misplaces edges by a fraction of a pixel produces a difference band along every silhouette, which every appearance metric reads as rendering. A lane without a passing certificate is not compared for appearance.

## 2. Encoding And Exposure

- **Question:** are both frames the same kind of number?
- **RTX:** the rgb annotator is the display frame, and the HdrColor annotator equals it before the eight-bit clamp (`raster_verdict_v1` `reports/hdrcolor.csv`, which labels that agreement `display_encoded`). Under the Linear tonemap operator both are linear in radiance, with no sRGB transfer, although `/rtx/post/tonemap/enableSrgbToGamma` reads back true: `lane_fixtures_v1` decides each lane's encoding from its own targets, whose widths are unbiased and whose target-to-backdrop ratio equals the albedo ratio only under the right reading (`reports/encoding_summary.csv`). Minimal writes no HdrColor, so its eight-bit frame is read instead.
- **Storm and nvdiffrast:** they return linear radiance, which our pipeline exposes with the physical-camera gain (time times ISO over one hundred over the f-number squared, times responsivity) times the ratio RTX's reference frame was measured to carry on the fixtures' Lambert targets (`fixture_certificate.json` `reference_gain_ratio`), and clamps to eight bits without an sRGB transfer, as RTX does. The fixtures test the gain model on every lane (`target_radiometric_ratio`).
- **Why second:** a gain or encoding mismatch shifts every pixel by a level-dependent amount, and reads as a lighting difference.

## 3. The Reference Noise Floor

- **Question:** is the difference larger than the reference's own launch-to-launch difference at the sample count used?
- **Decided by:** the reference repeat in `raster_tradeoff_v1` (`reports/reference_floor.csv`), and the G1-18 floor `config/regression/golden_thresholds_v2.json` for the golden views.
- **Rule:** a lane within the floor is indistinguishable from the reference at that sample count, and is reported so rather than as better or worse.

## 4. Material Model Against Renderer

- **Question:** how much of a raster lane's difference is its material model?
- **Why it arises:** the release's materials are MDL; Storm and nvdiffrast shade the UsdPreviewSurface variant every material carries in its `materialModel` set. The path tracer can render either.
- **Decided by:** `raster_tradeoff_v1`'s decomposition (`reports/decomposition.csv`): the material part is the path tracer on preview against the path tracer on MDL; the renderer part is the lane against the path tracer on preview, on the same views.
- **Rule:** a claim about a rasterizer's fidelity cites the renderer part, never the total.

## 5. Reconstruction And Effects

- **Question:** which pass of a real-time lane produces its difference?
- **Reconstruction:** RTX Real-Time Legacy runs DLSS with Ray Reconstruction on every frame as the build holds it. Its ladder (Ray Reconstruction off, DLSS Quality, DLAA, and no DLSS once `/rtx-transient/post/aa/limitedOps` is false) is measured in `raster_verdict_v1` (which passes run) and `raster_tradeoff_v1` (what each changes in the frame and in time).
- **Effects:** the Legacy ablation switches reflections, translucency, indirect diffuse, ambient occlusion and shadows off one at a time and together, so each effect's contribution to fidelity and cost is read from `reports/legacy_variants.csv`.
- **Settling:** a temporal lane read straight after a camera cut is not the lane at a still pose; both are measured (`raster_verdict_v1` `reports/settling.csv`, `lane_fixtures_v1` `reports/settling.csv`).

## 6. Primary Visibility

- **Question:** does a lane rasterize primary visibility or trace it?
- **Decided by:** `raster_verdict_v1`, from the GPU work each lane issues under Nsight Systems, read only when the controls (the path tracer traces, Storm and nvdiffrast rasterize) show their known signatures (`reports/verdicts.csv`), beside the renderer inventory of the pinned image (`reports/renderer_inventory.json`).
- **Why last:** it names the comparison. A rasterized-to-path-traced gap is a difference between a lane whose verdict is `rasterizes` and the reference, after every step above.

## 7. Checklist

- [ ] **Geometry:** both lanes hold a passing fixture certificate.
- [ ] **Encoding:** both frames are linear eight-bit display frames under one measured gain, with the fixture certificate's encoding verdict and gain ratio cited.
- [ ] **Floor:** the difference is compared with the reference repeat floor.
- [ ] **Material:** a raster lane's claim cites its renderer part.
- [ ] **Passes:** a real-time lane's difference names its reconstruction and effect settings as held.
- [ ] **Name:** the comparison is called rasterized-to-path-traced only when the fast lane's verdict is `rasterizes`.
