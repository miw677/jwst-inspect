# Stardome Alignment Protocol V1

We measure the star map's orientation without assuming its form: rendered dome-only fields, star-blob centroids mapped through the recorded pinhole camera, and a triangle-vote solve of the full texture-to-equatorial rotation against an all-sky Gaia bright catalog, judged afterwards against the pure pole-spin hypothesis.

## Contents

- [1. Hypothesis](#1-hypothesis)
- [2. Conditions](#2-conditions)
- [3. Metrics](#3-metrics)
- [4. Acceptance](#4-acceptance)
- [5. Evidence](#5-evidence)

## 1. Hypothesis

The dome texture is an equirectangular J2000 equatorial star map mounted with its pole true, so the measured texture-to-equatorial rotation collapses to a pure azimuthal spin about the celestial pole within tolerance, and that spin matches Gaia star positions at sub-map-pixel residuals.

## 2. Conditions

- **Inputs:** the published calibrated environment layer's star dome rendered alone with its sun deactivated and identity orientation, so the solve happens in the texture's own frame; one all-sky Gaia DR3 magnitude cut fetched through the TAP service into the attempt raw cache with a manifest.
- **Solve:** seeded observed triangles, including cross-field baselines, match bright-catalog triangles by side lengths; each hypothesis is Wahba-fitted, verified by tight matches of every blob against the whole catalog, and the winner refines over its matched pairs. A nearest-neighbour point score is not used because it carries no discrimination power against a dense catalog.
- **Fields:** at least two field centres, each a knob; any centre whose frame holds the blob count works, so no field is a handpicked constellation.
- **Camera model:** the capture sidecar's recorded focal length and view transform, with the vertical aperture derived from the image aspect; both image parities ride into the solve because triangle matching is chirality-blind, so a mirrored map surfaces as a losing or winning parity rather than a silent distortion.
- **Epochs:** Gaia astrometry is epoch J2016.0; proper-motion displacement to J2000 stays far below the residual tolerance for the bright stars used, and the approximation is recorded.

## 3. Metrics

- **Blob yield:** each rendered field yields at least the required star-blob count above the percentile threshold.
- **Consensus quality:** the winning rotation matches at least the required fraction of all blobs within the verification radius, at a median error inside the residual tolerance.
- **Model verdict:** the measured pole tilt stays inside its ceiling for the pure-spin model to stand; a larger tilt is a named finding that obliges the flight stages to compose the full rotation.
- **Parity:** the winning parity is recorded; a mirrored winner is a named finding.

## 4. Acceptance

- Every metric passes or reports blocked with the measured deficit; the render criterion reports blocked when no device budget is granted. The measured spin becomes the documented default of `DT_STARDOME_RA_OFFSET_DEG` only from a green run, with a decisions entry.

## 5. Evidence

- Terminal attempts are sealed under `records/runs/lighting_epochs/<attempt_id>/`; the alignment artifact `stardome_alignment.json` publishes into the run and attempt interface trees with the fetched cones and rendered fields beside it.
