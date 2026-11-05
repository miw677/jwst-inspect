# Lane Explainer Protocol V1

`raster_verdict_v1` read which lanes rasterize from their GPU work, `lane_fixtures_v1` measured where each lane puts an edge, and `raster_tradeoff_v1` measured what each lane is worth against the path tracer. None of them shows a reader how a rasterizer builds a frame or why a ray tracer's frame converges, and all three ran on JWST v1.1. This stage renders the seven main lanes on the current release, JWST v2, and makes the mechanisms visible: the rasterizer's intermediate buffers and a prim-by-prim build-up, the path tracer's sample ladder and the real-time lane's settle ladder, one pixel window resolved at sub-pixel precision, the trace evidence, the re-measured stills and fixture edges, and one camera move rendered by all seven lanes side by side.

## Contents

- [1. Hypothesis](#1-hypothesis)
- [2. Conditions](#2-conditions)
- [3. Metrics](#3-metrics)
- [4. Acceptance](#4-acceptance)
- [5. Evidence](#5-evidence)
- [6. Revisions](#6-revisions)

## 1. Hypothesis

On JWST v2 the lanes keep the signatures and ordering measured on v1.1: the RTX lanes trace primary visibility and Storm and nvdiffrast rasterize it; a hard pixel staircase comes from one sample per pixel rather than from rasterization, so RTX Minimal shows it too; and the difference between a lane and the reference splits into a material part and a renderer part whose sizes are visible in the frames, the ladders and the film.

## 2. Conditions

- **Same everything but the lane.** Every lane renders the v2 release through `raster.capture_lane` with the stage, cameras, frame, calibrated exposure and device held; the preview lanes keep their UsdPreviewSurface normal inputs because v2's preview variant reads tangent-space normal maps.
- **Display gain from a v2 fixture certificate.** Storm and nvdiffrast radiance is exposed with the gain the reference showed on the `lane_fixtures_v1` targets of this release at each preset's exposure, as `raster_tradeoff_v1` does.
- **Pixel window.** nvdiffrast renders one window of the focus view off axis at K by K sub-samples per pixel, K odd, with the projected corners of every triangle that reaches it; the pixel-centre sub-sample is the one-sample raster, the sub-sample mean is the exact coverage.
- **Stage buffers and build-up.** nvdiffrast writes its triangle ids, barycentrics, depth, UVs, shading terms, sun visibility and shadow map for the focus view, and draws the scene prim by prim in its stored order with the shadow map rebuilt from the casters drawn so far; Storm writes its colour, prim codes, eye-space normals and, when the build offers it, a wireframe draw mode.
- **Ladders.** The path tracer renders the focus view at each sample rung in its own launch with the per-iteration count set to the rung, or with the accumulation limit raised above one iteration; RTX Real-Time 2.0 renders the focus pose after each settle count in one launch; Legacy renders it with its reconstruction held and with every reconstruction switch off.
- **Traces.** Each lane renders the focus view under Nsight Systems through `raster.probe_lane`, read by `gputrace.signature` and `gputrace.controlled_verdicts` with the path tracer, Storm and nvdiffrast as controls.
- **Film.** A centripetal Catmull-Rom path through retained cameras, resampled under a trapezoidal speed profile; every frame is a still capture converged at its pose with the lane's own settle frames, no motion blur and no history from the previous frame; nvdiffrast renders the path first so the camera's clearance is checked before the path tracer renders it.
- **One launch at a time.** Lanes render one after another on one device, because stills and film print per-frame cost and a co-tenant launch would change it.
- **Blocked rather than shrunk.** A grant below the required budget or a volume below the required free space blocks the stage; frames, samples, views and film length are never reduced to fit.

## 3. Metrics

- **Appearance:** the G1-18 metrics through `lanemetrics.compare`, each lane against the reference and against the preview path tracer, over the frame and inside the mirror, sunshield and bus regions.
- **Coverage:** per pixel of the window, the one-sample raster value, the exact coverage and the path tracer's measured value.
- **Convergence:** each ladder rung's mean absolute difference from the ladder's last rung and from the reference, in eight-bit levels.
- **Trace signature:** per delivered frame, ray-traced and rasterized G-buffer passes, synthetic ray generation, OpenGL draw calls and CUDA raster kernels.
- **Geometry:** each lane's worst edge error on the v2 fixtures, from the certificate.
- **Film:** per-frame renderer time and distance from the reference per lane, and the film's frame count, rate, size, codec and sha256.

## 4. Acceptance

- **LE-01:** every lane renders every still view and every film frame, and the film frame counts of all lanes agree.
- **LE-02:** the trace controls hold on v2, so the other lanes' verdicts are read.
- **LE-03:** every path tracer rung reports the effective sample count it was asked for.
- **LE-04:** the window holds at least one partly covered pixel, and at least the configured share of its pixel-centre sub-samples resolve the same triangle as the full-frame raster at those pixels.
- **LE-05:** the film and the build-up film decode back to their planned frame counts at the planned rate.
- **LE-06:** every film frame's nearest visible surface in the nvdiffrast pass lies at least the configured clearance from the camera.

## 5. Evidence

The run writes the per-view and per-lane tables, the window, ladder, trace and scorecard tables, every figure with a sidecar, the build-up film and the lane film with sidecars, and the executed notebook proof set.

## 6. Revisions

- **v1, 2026-09-28:** first version.
- **v1, 2026-09-28, before any run of record:** the test run (job 8375, attempt `lane_explainer_v1__20260929T040424Z__apmc5__228b5a`) showed the window's pixel-centre sub-samples resolving the full frame's triangle at 2277 of 2304 pixels: 15 of the rest take the other triangle of the same prim across a shared edge and 12 are silhouette centres the two projections, at different resolutions, place on either side of the boom's edge. LE-04 now compares the prim each pixel centre resolves, the surface the pixel shows, and the triangle agreement is reported beside it. The same run showed the path tracer's one-sample rung already smooth, because the reference denoises; the sample ladder now renders every rung with the denoiser on, as the reference does, and off.
