# Raster Verdict Protocol V1

The benchmark's headline is a rasterized-to-path-traced (R2P) gap, and plan section 3.1 allows that name only for a lane verified to rasterize. `paired_render_v1` probed three RTX modes with two tests that cannot separate a rasterizer from a one-sample path tracer. This protocol decides, per lane, whether primary visibility is rasterized. It reads what the GPU was told to do, with a rasterizer the answer is known for as the positive control and the path tracer as the negative one, and it records every renderer setting a lane holds so a switch that changes the answer is found and then tested by a run.

## Contents

- [1. Hypothesis](#1-hypothesis)
- [2. Conditions](#2-conditions)
- [3. Metrics](#3-metrics)
- [4. Acceptance](#4-acceptance)
- [5. Evidence](#5-evidence)
- [6. Revisions](#6-revisions)

## 1. Hypothesis

On the pinned Isaac Sim 6.1.0 image the RTX modes produce their G-buffer by ray generation, which the static strings of `librtx.raytracing.plugin.so` predict (`Gbuffer.rgs.hlsl`, `rayGenGbuffer`), while Hydra Storm (in the image's `omni.usd.libs`) and nvdiffrast rasterize. RTX - Minimal, enabled by default on this build and never probed before, is undetermined. Each RTX lane's frames may also pass through DLSS reconstruction, which changes what a fast-lane pixel is regardless of how visibility is computed.

## 2. Conditions

- **Lanes from one catalogue.** Every lane is a declared specification in `config/lanes/raster_lanes_v1.yaml`: backend, render mode, launch settings on both carb branches, SimulationApp launch keys, runtime settings written after the stage opens, settle frames and material model. Nothing a lane declares is asserted at startup in this experiment, because a setting the build overwrites is the measurement.
- **One scene, one view set.** The pinned release `jwst_inspect_scene/versions/v1_1`, the retained `mirror_specular` validation cameras, their calibrated exposure, one frame size, one allocation, one launch at a time.
- **Still-pose frame ladder.** Each view renders a fixed number of frames at one pose, with buffers kept at declared indices, so a temporal lane's convergence after a camera cut is measured rather than assumed.
- **Settings census.** The whole `/rtx`, `/rtx-defaults`, `/rtx-transient`, `/persistent/rtx`, `/app/renderer` and `/renderer` trees are dumped after startup, after the stage opens and after the views. Reconstruction, Legacy effects, Minimal shading and path-tracing sample settings are read back on every kept frame.
- **Trace with controls.** Every lane runs under Nsight Systems with Vulkan, Vulkan annotations and NVTX traced and each Vulkan workload resolved individually; Storm runs under the OpenGL trace and nvdiffrast under the CUDA trace. A verdict for any RTX lane is published only when Storm or nvdiffrast shows the raster signature and the path tracer the ray signature.
- **Minimal is not left at one black frame.** Minimal is probed at every shading mode, with and without the ambient term, on the release lighting whose only illuminant is one distant light, and across an exposure ladder.
- **Reconstruction is tested, not assumed.** The anti-aliasing operator is declared through the command line, through the launcher's own key and through runtime writes; the trace, not the setting readback, says whether DLSS ran.

## 3. Metrics

- **Mode held:** the render mode on the live branch after startup, after the stage opens and on every kept frame.
- **Pass census:** per lane, the Vulkan debug-label passes and their counts inside the render ranges, classified as ray-traced G-buffer, rasterized G-buffer, reconstruction, denoising, post-processing and overlay by the rule in `dtlib.gputrace`, and the API calls the trace instruments.
- **Raster signature:** geometry draw calls or rasterization kernels whose count scales with the rendered meshes; **ray signature:** a G-buffer pass produced by ray generation or trace dispatches with no geometry draws.
- **Reconstruction:** operator and DLSS mode held per frame, and the DLSS and denoiser passes the trace counts.
- **Convergence:** per kept frame, the difference to the last kept frame at the same pose, over colour, linear colour and depth.
- **Cost:** per-frame step time, stage load and first-use compile time, peak device memory.

## 4. Acceptance

- Every lane in the catalogue that the experiment names has a retained probe report, its settings dumps and its trace report.
- The positive and negative controls return their expected signatures, or no RTX verdict is published and the finding says the instrument failed.
- The finding states per lane: rasterizes, traces, or undetermined, with the pass names and counts behind it, and names every setting found in the census that could change the answer together with the run that tested it.
- A claim that a setting cannot be held is published only with the trace of the frames that ran under it.

## 5. Evidence

- Sealed under `records/runs/render_fidelity_regression/<attempt_id>/`: per-lane probe reports, settings dumps, kept frames, `.nsys-rep` profiles and their exported census tables, and the verdict table.
- The executed proof set under `docs/notebooks/raster_verdict_v1_full_<attempt>`.

## 6. Revisions

- **v1, 2026-09-28:** first version, written after request 97's evidence could not be verified (review comments 1196 and 1214).
