# Sponsor Brief Protocol V1

The sponsor brief is a short PDF and a film that show what our digital twin and the Solar System Observatory do, with every picture and number traceable. This protocol fixes how its images, animations and film are made so nothing in the brief is drawn, retouched or quoted from memory.

## Contents

- [1. Question](#1-question)
- [2. Conditions](#2-conditions)
- [3. Metrics](#3-metrics)
- [4. Acceptance](#4-acceptance)
- [5. Evidence](#5-evidence)

## 1. Question

Can the JWST and Roman reconstructions, their exploded structure, the inspector's sensors and the live observatory be shown to a sponsor in at most six pages and ten minutes, using only published versions, sealed records and photographs held under `/data/shared/raw`?

## 2. Conditions

- **Sources:** scenes are pinned published versions under `/data/shared/assets/<group>/<deliverable>/versions/<version>/`; photographs are the admin-intake copies under `/data/shared/raw/telescope_photos/` with their provenance rows; live segments come from a sealed observatory session of the published v7 package.
- **Photo triptychs:** each photograph is matched by fitting a camera to the subject's silhouette and a lighting rig to its shading; the original scene and the reconstruction are then path traced from that one camera under that one rig, at final resolution, beside the photograph.
- **Exploded views:** the upper half of each telescope blows out horizontally and the lower half vertically, every component in its scene contract's order and spaced by its own bounds, through an override layer over the pinned stage; the published scene is never edited.
- **Stills and animation:** path traced in the clean room at `BRIEF_STILL_WIDTH` by `BRIEF_STILL_HEIGHT` and `BRIEF_EXPLODE_TOTAL_SPP`, with exposure fitted once per set so a sequence never flickers; animations are frame-locked renders encoded with the GPU encoder, every frame kept.
- **Film:** live real-time capture of the observatory for the sensor wall, telemetry and flight, after a measured performance pass; frame-locked 4K orbits and the exploded animation are cut in and labelled as frame-locked; total running time at most ten minutes.
- **Brief:** markdown exported through the shared converter in the project dark theme, at most six pages, every number cited to the artifact it came from.
- **Device:** renders, blends and encodes run inside a GPU grant on the granted card.

## 3. Metrics

- **Silhouette IoU:** intersection over union of the photograph's subject mask and the fitted render's subject mask, per triptych.
- **Placement:** each exploded unit's displacement against its planned offset, and the overlap depth between every pair of exploded units.
- **Film:** running time, frame count, and the share of frame-locked against live footage.
- **Brief:** page count of the exported PDF.
- **Digests:** sha256 and bytes of every source image, render, video and the PDF.

## 4. Acceptance

- **Traceable:** every image, frame and number in the brief resolves to a published version, a sealed record or a raw-intake photograph, with its digest.
- **Triptychs:** the fitted silhouette IoU meets `BRIEF_TRIPTYCH_MIN_IOU` for each pair shown.
- **Exploded:** every unit sits within `BRIEF_EXPLODE_PLACE_TOL_M` of its plan and no two exploded units overlap by more than `BRIEF_EXPLODE_OVERLAP_TOL_M` on every axis.
- **Limits:** the PDF is at most six pages and the film at most ten minutes.
- **Refusal:** a missing source, a failed capture or a failed gate stops that artifact without writing it.

## 5. Evidence

Artifacts are written to the allocated attempt root, sealed under `records/runs/reuse_reproduction/`, and published as the `sponsor_brief` deliverable through `jwst-asset-publish`.
