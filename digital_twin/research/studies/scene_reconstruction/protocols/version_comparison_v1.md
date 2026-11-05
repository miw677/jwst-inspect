# Version Comparison Protocol V1

A comparison between published versions of one target is only fair when each version is seen whole, from the same place, in the same light and at the same exposure. The release views frame each version's own geometry, so they cannot serve; this protocol fixes a shared set of whole-target cameras.

## Contents

- [1. Question](#1-question)
- [2. Conditions](#2-conditions)
- [3. Metrics](#3-metrics)
- [4. Acceptance](#4-acceptance)
- [5. Evidence](#5-evidence)

## 1. Question

What changed between published versions of a target, seen whole from identical cameras?

## 2. Conditions

- **Scenes:** the published stages named in the spec, unchanged; each is composed under the look-dev clean-room dome with its own lights switched off.
- **Cameras:** one camera per spec direction, aimed at the centre of the union of every version's bounds and placed at the nearest distance where every corner of those bounds projects inside `DT_COMPARE_FILL` of the frame; every version renders through the same cameras.
- **Light and exposure:** the look-dev clean-room radiance and the fixed exposure metered by the sealed clean-room capture the spec names, identical for every version.
- **Renderer:** the RTX path tracer through the release capture program in the pinned Isaac Sim container, one capture owner per version, inside a GPU grant.

## 3. Metrics

- **Buffers per view and version:** RGB, depth, normals, semantic and instance segmentation with sidecars.
- **Framing:** each camera's distance and the bounds it frames, in the comparison manifest.

## 4. Acceptance

- **Complete:** every version renders every view with a measured capture report.
- **Identical cameras:** the views file of every version is the same.
- **Refusal:** an exposure source that is not a measured capture report, or bounds that cannot be framed, stops the run.

## 5. Evidence

Renders and the manifest are written to the allocated attempt root and sealed under `records/runs/scene_reconstruction/`; report figures cite the sealed record.
