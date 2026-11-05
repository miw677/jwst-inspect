# Render Lanes Explained

How each render lane of the R2P study finds what the camera sees, shown on JWST v2 with the lanes' own buffers, and what it means when one lane rasterizes better than another. Every figure and number comes from `lane_explainer_v1` (G1-27, G1-15S), run of record `20260929T085618Z_lane_explainer_v1_full` (Slurm job 8397, resumed from the captures job 8382 rendered in attempt `lane_explainer_v1__20260929T040424Z__apmc5__228b5a`), proof set `docs/notebooks/lane_explainer_v1_full_228b5a`, and from the JWST v2 fixture run `lane_fixtures_v1__20260929T032911Z__apmc5__e42b5e` (job 8366). The figures sit beside this guide in `render_lanes_explained/`, each with the sidecar JSON of the numbers it shows; the conclusion and path forward are in `docs/findings/rasterized_lane_finding.md` section 11.

## Contents

- [1. The One Question Every Renderer Answers](#1-the-one-question-every-renderer-answers)
- [2. Inside A Rasterizer](#2-inside-a-rasterizer)
- [3. Inside A Ray Tracer](#3-inside-a-ray-tracer)
- [4. How We Know Which Is Which](#4-how-we-know-which-is-which)
- [5. The Seven Lanes](#5-the-seven-lanes)
- [6. What Rasterizing Better Means](#6-what-rasterizing-better-means)
- [7. Why The Gold Mirror Goes Black](#7-why-the-gold-mirror-goes-black)
- [8. The Film](#8-the-film)
- [9. Evidence](#9-evidence)

## 1. The One Question Every Renderer Answers

Before any shading, a renderer decides which surface each pixel shows. A rasterizer loops over triangles: it projects each triangle's three corners onto the image, marks every pixel whose centre falls inside, and keeps the nearest triangle per pixel in a depth buffer. A ray tracer loops over pixels: it sends a ray from the camera through the pixel and asks an acceleration structure which surface that ray meets first. The answer is the same surface either way; what differs is how it is found and how many samples each pixel averages.

![One pixel window on a secondary support strut](render_lanes_explained/pixel_window.png)

The window above is 48 by 48 pixels on a secondary support strut of the focus view (`mirror_specular__mirror_oblique`). The lower left panel is rasterization itself: the red lines are the edges of the 21 triangles nvdiffrast projected into the window, the dots are the pixel centres it tested, and green marks the pixels whose centre fell inside. The same window rendered at 33 by 33 sub-samples per pixel gives each pixel's true coverage, and 91 pixels are only partly covered (`pixel_window.png.sidecar.json`). The scatter compares each lane's edge pixels with that coverage: the pixel-centre raster can only answer 0 or 1, which is the staircase; the path tracer's pixels spread along the coverage because it averages many rays per pixel.

- **A staircase is not the signature of rasterization.** RTX Minimal ray traces (section 4) yet draws the same hard staircase, because it takes one sample per pixel. Aliasing comes from the sample count, visibility from the method.
- **Storm and nvdiffrast soften their edges differently.** nvdiffrast averages a 2 by 2 supersample (`model.ssaa` in its capture report); Storm's edge pixels take intermediate values too, so its colour output is not one sample per pixel either.

## 2. Inside A Rasterizer

nvdiffrast is the rasterized arm of the study. Its pipeline, stage by stage on the focus view:

![nvdiffrast stage by stage](render_lanes_explained/raster_stages.png)

- **1 to 3, visibility:** the triangle each pixel shows, where inside that triangle (barycentric weights) and how far away; 13,599 distinct triangles are visible and 41 percent of the frame is covered (`raster_stages.png.sidecar.json`).
- **4 to 6, attributes:** the normals and texture coordinates interpolated from the triangle's corners with the barycentric weights, and the material's albedo.
- **7 and 12, shadows:** a second rasterization from the sun, the shadow map, stores the depth the sun sees; a point is lit when nothing sits between it and the sun.
- **8 and 9, shading:** the diffuse term (Lambert) and the specular term (a GGX lobe), from the sun only; nothing reflects the scene or the sky.
- **10 and 11, samples:** one sample at the pixel centre, and the final 2 by 2 supersample average.

Rasterization is order-independent in its result but not in its work. The build-up draws the 1,600 prims of JWST v2 in the order the stage stores them, 492,930 triangles in all, and after each step shows what the depth test kept; the shadow map is rebuilt from the casters drawn so far (`buildup_steps.png.sidecar.json`, film `buildup.mp4`).

![Six steps of the build-up](render_lanes_explained/buildup_steps.png)

Storm, the OpenGL rasterizer inside USD, reports the prim it drew per pixel, its eye-space normals and depth, and on this build draws its triangle edges over the surfaces in the `DRAW_WIREFRAME_ON_SURFACE` mode (`storm_buffers.png.sidecar.json`).

![Storm's buffers](render_lanes_explained/storm_buffers.png)

## 3. Inside A Ray Tracer

A path tracer estimates each pixel by averaging random light paths, so a frame starts as noise and settles as samples accumulate. The reference path tracer renders 128 samples per pixel and denoises them.

![How the ray tracers converge](render_lanes_explained/ladders.png)

- **Raw samples:** without the denoiser the focus crop sits 10.1 levels from its 256-sample rung at 1 sample, 4.1 at 4, 2.4 at 16, 1.4 at 64 and 0.9 at 128 (`ladders.png.sidecar.json`), the Monte Carlo noise falling with samples.
- **Denoised samples:** with the reference's denoiser the rungs approach the reference from 0.76 levels at 1 sample through 0.47, 0.28 and 0.13 at 4, 16 and 64 samples; the denoiser trades noise for smoothing, and the raw 128-sample rung still sits 1.02 levels from its denoised self. The 256-sample rung, two accumulated 128-sample frames with the same settings read back, sits 0.53 levels from the reference while the raw 256-sample rung moves closer to it; we have not measured why the denoised result moves past the reference's own sample count.
- **RTX Real-Time 2.0:** traces a few rays per pixel per frame and reuses earlier frames at a still pose. On this view it stays 0.54 to 0.74 levels from its own 32-frame result at every settle count and about 3.5 levels from the reference, so on v2 the settle frames buy little here; its fixture edges are also not repeatable (section 5).
- **RTX Real-Time Legacy:** with its reconstruction (DLSS and Ray Reconstruction) off it is 3.8 levels from itself with it on, the sparse raw samples showing through.

## 4. How We Know Which Is Which

A frame cannot say how it was made, so each lane rendered the focus view once more under Nsight Systems, and the trace was read for the GPU work that found each pixel's surface. The verdict counts only because the control lanes, whose answer is known, showed their own signature under the same instrument on v2 (`trace_signatures.png.sidecar.json`).

![What each lane's GPU did per frame](render_lanes_explained/trace_signatures.png)

- **Path tracer, preview path tracer, Real-Time 2.0, Legacy:** 16.7 to 17.7 ray-traced G-buffer passes and 8.3 to 8.8 ray-generation passes per delivered frame, no rasterized G-buffer.
- **Minimal:** no G-buffer pass at all and 16.7 ray-generation passes per frame: it ray traces its primary visibility directly.
- **Storm:** 12.2 OpenGL draw calls per frame, no ray tracing.
- **nvdiffrast:** 34.2 CUDA rasterizer kernels per frame, no ray tracing.

## 5. The Seven Lanes

Distances and agreements are means over the 36 retained v2 views against the reference path tracer and times are medians per view (`scorecard.png.sidecar.json`), with each lane's worst fixture edge from the v2 fixture certificate.

- **Path tracer, MDL (`pt_mdl`, reference):** ray traces with 128 samples per pixel, denoised, on the MDL materials; worst fixture edge 0.018 px; 14.1 s per view.
- **Path tracer, preview materials (`pt_preview_normals`):** the same renderer on the UsdPreviewSurface materials the rasterizers read, so its 4.45 levels from the reference are the material part of every preview lane's distance; 7.3 s per view.
- **RTX Real-Time 2.0 (`rt2`):** ray traced, few rays per frame with temporal reuse; 1.68 levels from the reference at 0.29 s per view; worst fixture edge 0.930 px with a repeat floor of 1.027 px, unmeasurable against the 0.5 px bar.
- **RTX Real-Time Legacy (`legacy`):** ray-traced effects over a reconstructed frame; 1.74 levels at 0.43 s; worst fixture edge 0.971 px, repeat floor 1.226 px, unmeasurable.
- **RTX Minimal (`minimal_m3`):** ray traced at one sample per pixel with simplified shading; 14.7 levels at 0.22 s; worst fixture edge 0.444 px, passing, in its sRGB-encoded frame.
- **Hydra Storm (`storm_preview_normals`):** rasterized by OpenGL; 6.92 levels, 3.88 of it renderer, at 3 ms per view; worst fixture edge 0.111 px, passing; it casts no shadows, so it renders dark only 45 percent of where the reference is dark.
- **nvdiffrast (`nvdiffrast_preview_normals`):** rasterized by CUDA with a shadow map; 4.14 levels, 2.82 of it renderer, at 31 ms per view; worst fixture edge 0.222 px, passing; dark where the reference is dark 96 percent of the time.

## 6. What Rasterizing Better Means

Only Storm and nvdiffrast rasterize, so "better" compares the two and weighs each against the ray-traced lanes it could stand in for. A rasterized lane is better when it:

- **Places geometry exactly:** every fixture edge within 0.5 px of the pinhole projection, repeatably; both pass, Storm at 0.111 px and nvdiffrast at 0.222 px (`fixture_edges.png.sidecar.json`).
- **Leaves only the material gap:** the renderer part of its distance, measured against the path tracer on the same preview materials, is small; nvdiffrast 2.82 levels, Storm 3.88.
- **Shades what the light does:** renders dark where the reference is dark; nvdiffrast 0.96 with its shadow map, Storm 0.45 without shadows.
- **Labels and measures like the reference:** label agreement 1.00 for nvdiffrast and 0.99 for Storm.
- **Costs little:** nvdiffrast 31 ms and Storm 3 ms per view against 14.1 s for the reference.

On every axis but cost nvdiffrast is the better rasterizer, which is why it is the rasterized arm of the study.

![The scorecard](render_lanes_explained/scorecard.png)

The material part and the renderer part are two distances measured separately, so they do not add up to a lane's distance from the reference; nvdiffrast is 4.14 levels from the reference while each part alone is 4.45 and 2.82.

![One fixture edge in every lane](render_lanes_explained/fixture_edges.png)

## 7. Why The Gold Mirror Goes Black

In the focus view the reference shows the lower mirror segments glowing gold, the preview path tracer shows them dim, and both rasterizers show them black. The gold primary mirror's preview material is a metal (metallic 1, roughness 0.08), and a mirror shows only what it reflects, so its look carries two separate parts.

![The same view in every lane](render_lanes_explained/side_by_side__mirror_specular__mirror_oblique.png)

- **Material part:** the same view's edge crop is 96 percent sunshield membrane in the reference's labels (`crop_classes` in `side_by_side__mirror_specular__mirror_oblique.png.sidecar.json`), and there the same path tracer renders the membrane bright on the MDL variant and dark on the preview variant. Both membrane materials share their colour, metalness 1 and roughness 0.25 across the variants; the MDL variant adds a wrinkle detail normal map, whose p99 tilt is a design assumption between 10 and 40 degrees, and the thin-walled flag (`layers/measured_materials_v1.usda` of JWST v2). The explainer does not separate which of the two lights the membrane. The mirror reflects the membrane its own variant renders, so on the preview materials it reflects a dark one.
- **Renderer part:** the rasterizers light each surface from the sun alone and follow no reflected ray, so the mirror returns light only where the sun's own highlight lands; reflections, bounce light and the sky are absent by design, and that is the gap an R2P comparison measures.
- **No texture on the preview variant:** on JWST v2 every mesh is bound to one of 14 measured materials, and none of their preview variants carries a texture (`scene.materials` in the nvdiffrast focus capture report), so the detail normal maps reach only the lanes that read the MDL variant.

## 8. The Film

One 30 s camera move around JWST v2, 720 frames at 24 fps along a 137.9 m path through nine retained cameras, starting and ending at the approach camera, rendered by all seven lanes one launch at a time and composed side by side (`lane_film.sidecar.json`). Green titles are the rasterized lanes. Each cell's bottom line is that frame's renderer time and its distance from the path tracer; the green box marks the same pixels in every cell, magnified in the inset and moved with the reference frame's strongest edges.

![Three frames of the film](render_lanes_explained/film_frames.png)

- **Where it is:** `lane_film.mp4` and `buildup.mp4` in the run's `film/` directory; both are requested for publication as the versioned deliverable `digital_twin/render_lane_explainer`.
- **How to read it:** watch the inset for edge crawl in the one-sample lanes, the mirror in the rasterized lanes, and the per-frame distance line for where each lane departs from the reference along the move.
- **What it shows:** from 10 to 15 s the camera looks across the sunlit sunshield, and the three lanes on the preview variant render the membrane blown out to white where the lanes on the MDL variant render it grey: the preview path tracer, Storm and nvdiffrast average 33.6, 36.5 and 29.7 levels from the reference there, while Real-Time 2.0 and Legacy on the MDL variant average 8.9 and 8.0 (`reports/film_frames.csv`). Over the whole move the camera stays 7.1 to 17.1 m from the nearest surface.
- **What it costs:** the median renderer time per frame is 5.3 s for the reference, 3.7 s for the preview path tracer, 157 and 158 ms for Real-Time 2.0 and Legacy, 105 ms for Minimal, 50 ms for nvdiffrast and 2 ms for Storm (`reports/film_frames.csv`).

## 9. Evidence

- **Run of record:** attempt `lane_explainer_v1__20260929T040424Z__apmc5__228b5a`, run `20260929T085618Z_lane_explainer_v1_full` (job 8397, every capture a cache hit of job 8382, the film re-composed byte-identical to 8382's), tables under `outputs/runs/20260929T085618Z_lane_explainer_v1_full/reports/` (`per_view.csv`, `window.csv`, `ladders.csv`, `signatures.csv`, `fixture_edges.csv`, `scorecard.csv`, `film_frames.csv`, `buildup_steps.csv`, `display_gain.csv`, `launches.csv`); proof set `docs/notebooks/lane_explainer_v1_full_228b5a`.
- **Fixtures on v2:** attempt `lane_fixtures_v1__20260929T032911Z__apmc5__e42b5e`, job 8366, `reports/certificate.csv` and `reports/fixture_certificate.json`; handoff `docs/handoffs/lane_fixtures_v1.md` section 4.
- **Figures:** `docs/guides/render_lanes_explained/*.png`, copied from the run's `figures/` with their `.png.sidecar.json`, and the film's `lane_film.sidecar.json`.
- **Protocol:** `research/studies/render_fidelity_regression/protocols/lane_explainer_v1.md`.
