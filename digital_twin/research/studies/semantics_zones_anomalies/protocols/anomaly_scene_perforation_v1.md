# Sunshield Perforation Scene Protocol V1

## Contents

- [1. Hypothesis](#1-hypothesis)
- [2. Conditions](#2-conditions)
- [3. Metrics](#3-metrics)
- [4. Acceptance](#4-acceptance)
- [5. Evidence](#5-evidence)
- [6. Handoff](#6-handoff)

## 1. Hypothesis

A sunshield perforation sized by the CP2 perforation run (D-apmc5-367) at an impactor drawn from a fault registry v3 severity band, with its CP2 debris deposit on layer 2 at the pinned scene's own layer spacing and the CP3 hot spot re-solved at the scene's hole (D-apmc5-368), can be authored as isolated damage layers over the pinned scene (D-apmc5-348), and its observability can be stated per capture for the RGB render, the inspector camera model, the range channel and the LWIR channel (D-apmc5-346, D-apmc5-376).

## 2. Conditions

- **Impactor:** one draw, uniform over the impact-environment samples whose energy lies inside the band's k interval, from the project seed plus the global anomaly id; the same generator then draws the site.
- **Hole:** the simulated dh/dp of the CP2 refinement run's ladder, linear in log projectile-to-film ratio on the layer 1 film thickness CP3 recorded; outside the ladder it is held at the end value and flagged. Every run-of-record attempt is tabulated at the same ratio.
- **Spray:** the CP2 case nearest in log ratio; debris mass scaled to the drawn projectile by the case's projectile mass fraction; r90 interpolated linearly in gap between the case's tabulated footprint rows; areal density the percentile share of the mass over the r90 disc.
- **Geometry:** the hole cuts layer 1's Si-coated sun face and its film along the stack normal (D-apmc5-337); the deposit is the impactor-residue class on layer 2's sun face. Each is a flat micro-mesh patch in its own subtree with the host's patch faces as holes.
- **Spacing:** film-to-film distance from layer 1 to layer 2 along the CP3 stack normal at the site.
- **Spot:** `film_spot` with the inputs the CP3 run recorded, the hotter Si absorptance and the lower-conductance film (the CP3 reference choices), the scene's hole, spacing and the CP3 layer 2 temperature at the deposit point.
- **Capture:** the `sunshield_backlit` preset, which puts the sun on layer 1's side, with exposure calibrated on the view that preset's own publication probed. The camera line runs toward the first published sun-side view, by elevation above layer 1, that is clear of other geometry and of the host film itself at every range; close-up and survey ranges, a diagnostic view sized on the hole on the close-up line, and the registry's lighting confounders in test mode.
- **LWIR:** every sunshield face takes its CP3 patch temperature (frame and numbering proven by patch areas), layer 2 adds the spot in the damaged state, every other body is opaque with unknown temperature; `lwir.render` then `lwir_sensor.camera_frame` from the inspector specification v1.1, at the RGB views' positions.

## 3. Metrics

- **Reproduction:** CP2 areal rebuild error, CP3 reference spot peak against its table, CP3 patch-area agreement, through-hole read-back radius.
- **Isolation:** per-leaf opinion check and the composed healthy-to-damaged diff.
- **Observability:** per capture and footprint (hole, deposit) the measured status and contrast flag for the render and the camera model at each stop; the range change against its standard error; the LWIR noise-free apparent-temperature change in a window covering the spot, blur and defocus, against the detection multiple of the lens-referred NETD.

## 4. Acceptance

- Every reproduction check is within its knob tolerance or the run stops.
- Every leaf and the composed diff pass isolation; the truth record validates.
- Observability is reported as measured; an occluded or below-resolution footprint is a finding, not a failure.

## 5. Evidence

- The executed notebook, `outputs/tables/*.csv`, `outputs/figures/*.png` with sidecars, `outputs/lwir/`, the scene folder and `outputs/run_summary.json` in the attempt.

## 6. Handoff

- Test content only. The scene joins the Group 2 anomaly scenes only after the owner's CP4 and CP5b reviews.
