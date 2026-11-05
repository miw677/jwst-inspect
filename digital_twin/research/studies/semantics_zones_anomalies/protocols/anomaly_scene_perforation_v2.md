# Sunshield Perforation Scene Protocol V2

## Contents

- [1. Hypothesis](#1-hypothesis)
- [2. Conditions](#2-conditions)
- [3. Metrics](#3-metrics)
- [4. Acceptance](#4-acceptance)
- [5. Evidence](#5-evidence)
- [6. Handoff](#6-handoff)

## 1. Hypothesis

The perforation severity of each fault registry v3 recurrence band is a distribution, not one draw (D-apmc5-386). Drawn from the impact environment and sized by the CP2 perforation relations (D-apmc5-367), the hole footprint at the inspector ranges can be stated per band as a distribution with its resolvable and extrapolated fractions, and scenes rendered at the band's median and 90th-percentile holes can be measured per channel (RGB, range, LWIR) as in protocol V1, with the hole cut through both layer-1 meshes so a camera ray can pass the hole to layer 2.

## 2. Conditions

- **Band draws:** per band, `DT_PERF_BAND_DRAWS` impactors drawn uniformly with replacement from the impact-environment samples inside the band's k interval, seeded from the project seed, the global anomaly id and the band id.
- **Hole and spray:** per draw, the CP2 hole ladder at the draw's projectile-to-film ratio on the CP3 layer 1 thickness, and the CP2 spray case nearest in ratio at the CP3 scene's median layer 1 to 2 centre gap.
- **Footprint:** hole diameter over the RGB and thermal pixel footprints of `interface/v2/pixel_footprint_v1_1.csv` at the inspector ranges; resolvable at the specification's resolvable pixel count.
- **Extrapolation:** a draw is extrapolated when its speed, the film thickness, its incidence or its projectile-to-film ratio lies outside the range the CP2 film cases simulated; each flag and their union are reported.
- **Renders:** one scene per band at the draw of the median hole and one at the 90th-percentile hole (nearest rank), each with its own seeded site, the V1 spray, spot, residue and isolation rules at the scene's own spacing, and one healthy launch carrying every scene's views over the pinned stage.
- **Through-cut:** the face hole sits at the site; the film hole sits where the camera line through the site meets layer 1's film (`DT_PERF_THROUGH_CUT=camera_line`), so the two meshes of the one physical film share an aperture along the inspector's line; `stack_normal` reproduces V1.
- **Line of sight:** the composer's segment test includes the host mesh (`anomaly_scene.line_of_sight`, `include_host`).
- **Through view:** rays from each camera through a grid inside the face hole are traced on the damaged LWIR scene and the first layer each meets is counted; the central ray's landing point on layer 2 is placed against the deposit r90 and the spot profile.
- **LWIR threshold:** the detection multiple of the NETD measured on the frame surround at scene temperature, as V1.

## 3. Metrics

- **Distribution:** per band and range, hole median and 90th percentile, resolvable fraction for RGB and thermal, extrapolated fractions.
- **Observability:** per scene, capture and footprint the V1 render, camera-model, range and LWIR flags.
- **Through view:** per scene and view, rays reaching layer 2, the landing offset from the deposit centre, and the spot rise there.

## 4. Acceptance

- Every V1 reproduction and isolation check holds for every scene or the run stops.
- Observability and through view are reported as measured; occlusion, sub-pixel holes and extrapolation are findings, not failures.

## 5. Evidence

- The executed notebook, `outputs/tables/*.csv`, `outputs/figures/` with sidecars, `outputs/lwir/`, the scene folders and `outputs/run_summary.json` in the attempt.

## 6. Handoff

- Test content only. No scene joins the Group 2 anomaly scenes before the owner's CP4 and CP5b reviews.
