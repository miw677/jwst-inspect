# Twin Render Gallery Protocol V1

The gallery shows each rebuilt telescope whole from six canonical angles, and each side-by-side stage from two wide views, for reports and presentations. Its renders carry a dome fill and per-view exposure so shadowed sides stay readable, which makes every one of them a presentation render: none may enter mission training or evaluation data.

## Contents

- [1. Question](#1-question)
- [2. Conditions](#2-conditions)
- [3. Metrics](#3-metrics)
- [4. Acceptance](#4-acceptance)
- [5. Evidence](#5-evidence)

## 1. Question

How does each rebuilt telescope, and each delivered-beside-rebuilt pair, look whole from fixed canonical cameras under a declared presentation fill?

## 2. Conditions

- **Scenes:** the published stages the spec names, each at a pinned `versions/<version>/` path; `tools/render_gallery.py` refuses a legacy alias or a missing stage.
- **Fill:** one dome light, invisible to primary rays, at `/World/PresentationGalleryFill` for a presentation capture, at the intensity the spec declares; `DT_GALLERY_FILL_INTENSITY` overrides it. The capture program writes it into `presentation_fill.usda` in the capture folder, a layer that sublayers the subject stage, and opens that layer, because a dome added after the stage opens does not light the render. Every capture sidecar records the intensity, the capture report names the fill layer, and the gallery sidecar records the intensity with its source. Runs before the render-category contract authored the dome in a gallery stage layer at `/World/GalleryFill`.
- **Cameras:** six axis views per rebuilt telescope and two wide views per pair, each placed at the distance that fits the stage bounds with margin `DT_GALLERY_FIT_MARGIN` at focal length `DT_GALLERY_FOCAL_MM`.
- **Exposure:** the release exposure ladder, metered per view for the axis views and once per set for the pairs.
- **Renderer:** the RTX path tracer through the release capture program in the pinned Isaac Sim container, inside a GPU grant, at `DT_GALLERY_SPP` samples per pixel.

## 3. Metrics

- **Buffers per view:** RGB and distance to camera with their per-view sidecars.
- **Gallery sidecar:** stage, fill prim, intensity and source, views, bounds, exposure scope, config hash, cache key and Slurm job per subject.

## 4. Acceptance

- **Complete:** every subject renders every view with a measured capture report and a gallery sidecar.
- **Pinned inputs:** every stage resolves at a pinned version path that every member can compose, or the spec says why it cannot.
- **Refusal:** a spec without a declared fill intensity, with an unknown subject kind or with an unpinned stage stops the run.

## 5. Evidence

Renders and sidecars are written to the allocated attempt root and sealed under `records/runs/scene_reconstruction/`; publications and report figures cite the sealed record.
