# Flight Clip Export Protocol V1

We export time-sampled clips from the published flight stages through their mounted cameras: one persistent Replicator render product per clip, every frame mapped to its TDB epoch, and metadata sufficient for a world-model conditioning pipeline to consume the clip without reading USD.

## Contents

- [1. Hypothesis](#1-hypothesis)
- [2. Conditions](#2-conditions)
- [3. Metrics](#3-metrics)
- [4. Acceptance](#4-acceptance)
- [5. Evidence](#5-evidence)

## 1. Hypothesis

The flight stages' mounted cameras and authored time samples export as frame sequences whose count, size, and luminance variation match the replayed motion, with a frame-to-epoch map and camera metadata that make the clip self-describing.

## 2. Conditions

- **Inputs:** the published flight-stage asset with its mounted state-fixed cameras; frames render inside the pinned container through one persistent render product per clip, never a rebuilt one per frame.
- **Writer:** the Cosmos writer when the pinned image registers one, otherwise the basic writer, with the live choice recorded; the clip assembles to video through the pinned ffmpeg when frames land as images.
- **Variants:** world-model variant generation is a separate follow-up consuming the exported clip contract; its model artifact caches with a manifest and its environment pins resolve from the model card, never from memory.

## 3. Metrics

- **Yield:** produced frame files against the requested count.
- **Motion:** the frame-to-frame luminance difference must be nonzero across the clip, because a replayed stage that renders a static clip is a time-sampling defect.
- **Contract:** the metadata carries the stage identity, camera mounting, resolution, subframes, and the full frame-to-epoch map.

## 4. Acceptance

- Every metric passes or reports blocked with the measured deficit; the render criterion blocks without a device budget.

## 5. Evidence

- Terminal attempts seal under `records/runs/lighting_epochs/<attempt_id>/`; frames, the assembled video, the metadata JSON, and the writer report ride in the run tree.
