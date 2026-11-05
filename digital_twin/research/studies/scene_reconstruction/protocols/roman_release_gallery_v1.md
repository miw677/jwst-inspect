# Roman Release Gallery Protocol V1

A new Roman release joins the side-by-side record every earlier Roman version is in. This protocol renders a published Roman release beside NASA's 2015 model A, every earlier release and the commissioning reference model through identical cameras and light, re-renders it at the cameras the reference package fitted to NASA's final-configuration animation after checking that it carries that geometry, and records two orbit loops of it.

## Contents

- [1. Question](#1-question)
- [2. Sources](#2-sources)
- [3. Conditions](#3-conditions)
- [4. Metrics](#4-metrics)
- [5. Acceptance](#5-acceptance)
- [6. Evidence](#6-evidence)

## 1. Question

How does the release look beside every earlier Roman version and the commissioning reference model under one exposure, and does it still carry the geometry the reference package matched to NASA's final-configuration animation?

## 2. Sources

- **Release:** the release root in the shared custody tree, by its pinned version path (`ROMAN_RELEASE_ROOT`); only a test run may point at a release still staged in an attempt.
- **Reference package:** the published `roman_reference_model` version, its root and its `reports/svs_match.csv` and `reports/svs_spin_camera.json`, which carry the fitted spin camera per SVS frame.
- **Final configuration:** NASA SVS 14971, the 2026 360-degree spin, ProRes 4444 with alpha, from the shared raw tree.
- **Earlier versions:** the scenes of `config/targets/roman/version_comparison_spec_v004.json`.
- **Exposure:** the sealed look-dev clean-room capture report every earlier comparison used.

## 3. Conditions

- **Silhouettes:** the release's massed meshes in world space, rasterised on the GPU at the reference package's fitted cameras at the fit resolution, against the SVS alpha at the same frames.
- **Renders:** RTX path tracing through the release capture program: the release at the fitted cameras and the comparison stills through shared whole-target cameras, both in the look-dev clean room at the sealed exposure.
- **Loops:** evenly spaced azimuths at one distance; the clean-room loop holds the sealed exposure, and the space loop keeps the release's own epoch Sun and star dome, with a recorded display-only star gain, metered once on the frame facing the Sun's azimuth.

## 4. Metrics

- **Silhouette:** intersection over union per SVS frame for the release and for the reference package at the same camera, and their difference.
- **Renders:** per-view capture reports and sidecars, loop frame digests and encoded stream checks.
- **Composition:** unresolved assets and private layers per version.

## 5. Acceptance

- **Inputs verified:** every input hashed; a full run renders only a release published in the shared custody tree.
- **Same geometry:** the release composes the reference package's geometry layer, and its IoU equals the reference package's at every frame within `ROMAN_SVS_IOU_TOLERANCE`.
- **Renders complete:** every composing version renders every view and the release is among them; every loop stream holds its frame count; every SVS camera renders.
- **Publishable:** no file of the side-by-side folder names a private folder after relocation to the sealed record.
- **Refusal:** a release outside custody in a full run, a release that does not compose or does not share the reference geometry, or an exposure source that is not a measured capture report stops the run.

## 6. Evidence

The side-by-side folder, renders, loops and reports are written to the allocated attempt root and sealed under `records/runs/scene_reconstruction/`; the publication cites the sealed record.
