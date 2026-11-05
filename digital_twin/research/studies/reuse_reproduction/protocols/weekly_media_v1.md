# Weekly Media Protocol V1

The weekly status package carries videos of the week's published releases and findings. This protocol fixes how those videos are made, so every frame traces to a published version or a sealed run record and nothing is rendered or retouched for the report.

## Contents

- [1. Question](#1-question)
- [2. Conditions](#2-conditions)
- [3. Metrics](#3-metrics)
- [4. Acceptance](#4-acceptance)
- [5. Evidence](#5-evidence)

## 1. Question

Can the week's scene, inspector, observatory and render-lane results be shown as short videos built only from the frames their own releases and runs retained?

## 2. Conditions

- **Sources:** images under `/data/shared/assets` versions and `/data/groups/digital_twin/records/runs` only, named per slide in the week's `videos_spec.json`; no new render, no gain, grading or retouching beyond a crop to the application viewport.
- **Composition:** each slide lays its panels out in one row under the video title with a label per panel and a caption; slides hold for `hold_s` and crossfade over `fade_s` (`DT_VIDEO_HOLD_S`, `DT_VIDEO_FADE_S`).
- **Device:** crossfades are blended on the granted GPU (`DT_VIDEO_DEVICE`, default `cuda`) and encoded with the GPU encoder (`DT_VIDEO_CODEC`, default `h264_nvenc`) inside a one-slice grant; frame size and rate are `DT_VIDEO_WIDTH`, `DT_VIDEO_HEIGHT` and `DT_VIDEO_FPS`.
- **Output:** one mp4, poster and sidecar per video, and a manifest, under the allocated attempt's `outputs/videos/`.

## 3. Metrics

- **Frames and duration** of each video, from the frames written to the encoder.
- **Source digests:** sha256 and bytes of every image a slide reads.
- **Encoded digest:** sha256 and bytes of each mp4.

## 4. Acceptance

- **Traceable:** every source in every sidecar resolves under a published version or a sealed record, with its digest.
- **Complete:** every video in the spec is written with its poster and sidecar, and the frame count equals slides times hold plus fades.
- **Refusal:** a missing source, an unavailable device when `cuda` is configured, or an encoder failure stops the build without writing that video.

## 5. Evidence

The videos are written to the allocated attempt root and sealed under `records/runs/reuse_reproduction/`; the week's `items.yaml` lists each sealed video under `videos`, and `tools/pack_weekly_status.py` carries them into the week's package.
