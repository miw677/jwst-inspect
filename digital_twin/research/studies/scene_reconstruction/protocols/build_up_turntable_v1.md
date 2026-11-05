# Build-Up Turntable V1

The protocol for the JWST build-up turntable, a presentation shot of task card G1-15S: the pinned JWST release rendered under RTX path tracing while its top-level subsystems appear bottom to top and the craft turns about its centre, every frame delivered with a sidecar stating its render category, from a job whose restart loses at most one declared checkpoint interval.

## Contents

- [1. Question](#1-question)
- [2. Subject And Shot](#2-subject-and-shot)
- [3. Render](#3-render)
- [4. Checkpoints And Resume](#4-checkpoints-and-resume)
- [5. Acceptance](#5-acceptance)
- [6. Outputs](#6-outputs)
- [7. Limits](#7-limits)

## 1. Question

- **Delivery:** can the shot be rendered at 4K under the production renderer settings with every frame traceable to its time code, camera, exposure and render category?
- **Robustness:** does an interrupted render resume without redoing finished frames and without losing more than one checkpoint interval?

## 2. Subject And Shot

- **Scene:** `jwst_inspect_scene` by its pinned version path, never `current`; the build-up layer is authored over it by `tools/jwst_build_up_rotation.py` into the run's own directory, guarded so it can never clear a layer the scene composes.
- **Motion:** time-sampled visibility per top-level group and one turntable rotation about the craft's box centre, keyed per frame; the stage's time range is the shot.
- **Camera:** the authored `/DemoCamera`, fixed.
- **Lighting and exposure:** one release lighting preset, its calibrated exposure from the release's `lighting_exposure_v1.json`, held for every frame; the star dome is background only.

## 3. Render

- **Renderer:** `capture_suite` under the production settings of `config/render/production_settings_v1.yaml`, at `DT_TURNTABLE_WIDTH` by `DT_TURNTABLE_HEIGHT` and `DT_TURNTABLE_TOTAL_SPP`.
- **Time:** each view carries its time code; the capture moves the timeline there, settles, and steps with the timeline held, so every accumulated sample sees one time; the sidecar records the requested and read-back time code.
- **Category:** `presentation` on every frame; the shot is never mission training or evaluation data.

## 4. Checkpoints And Resume

- **Interval:** `DT_TURNTABLE_CHUNK_FRAMES` frames per capture launch; a chunk counts only when its capture report is measured and every frame's image and sidecar exist.
- **Resume:** a relaunch on the same attempt skips finished chunks and renders an interrupted chunk again from its first frame, keeping the partial output under `frames/interrupted/`.
- **Loss bound:** at most the chunks in flight, one per worker, which is one checkpoint interval of wall time.
- **Test:** the run of record is interrupted once by the operator after at least one chunk finishes and resumed on the same attempt; `progress.jsonl` records both launches.

## 5. Acceptance

- **TT-01:** every delivered frame has a sidecar with `render_category` `presentation` and its own time code.
- **TT-02:** the encoded sequence has exactly as many frames as the stage's time range.
- **TT-03:** after the interruption, the resumed launch skips every chunk the first launch finished and redoes only chunks that were in flight.

## 6. Outputs

- **Sequence:** `jwst_build_up_turntable.mp4`, its poster, and `jwst_build_up_turntable.sidecar.json` with every frame's time code, image digest and sidecar path.
- **Frames:** `frames/chunk_*/` with each frame's buffers, image and sidecar, and the capture reports.
- **Health:** `progress.jsonl`, one line per launch, skip, redo, queued and finished chunk with elapsed time, frames per hour and peak process memory.

## 7. Limits

- **One shot:** other G1-15S shots follow the shot list; this protocol covers the build-up turntable only.
- **No mission claim:** the presentation category keeps the frames out of every training and evaluation set.
