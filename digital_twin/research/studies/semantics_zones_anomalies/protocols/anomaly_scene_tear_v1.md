# Sunshield Tear Anomaly Scene Protocol V1

## Contents

- [1. Hypothesis](#1-hypothesis)
- [2. Conditions](#2-conditions)
- [3. Metrics](#3-metrics)
- [4. Acceptance](#4-acceptance)
- [5. Evidence](#5-evidence)
- [6. Handoff](#6-handoff)

## 1. Hypothesis

A sunshield tear whose length and opening come from the pd_tear_v1 peridynamic film can be cut through layer 1 of the pinned JWST scene as an isolated layer, and its observability per capture and per inspector channel, including whether layer 2 shows through the opening, can be measured rather than assumed (D-apmc5-346).

## 2. Conditions

- **Physics:** the pd_tear_v1 film is re-solved with its own code, knobs and inputs. The recorded tear is the largest recorded deployment tear (spacenews_2018, with webb_irb_2018) held at the design stress at the ambient condition; the arrested tear is the snag case with rip-stop strips of the bracket's middle width, run until it passes the strip's near edge, held, released and settled under the design tension alone. Each torn sheet is paired with an uncracked sheet under the same load.
- **Cut and opening:** the cut spans the outermost points where broken bonds cross the slit plane; the opening is the displacement the tear adds to the healthy film at the two face rows. The cold and hot openings follow by the modulus ratio of the linear solve.
- **Geometry:** a seeded film site facing the family reference view; the cut micro-mesh carries elliptic rings at the solve's lattice spacing out to a margin of horizons beyond each tip, joined to the host patch boundary, and is written through both layer-1 meshes, the film and its Si-coated copy, as one film (D-apmc5-386); the copy's site is where the film normal meets it.
- **Cameras:** close-up and survey at the inspector ranges and a diagnostic view sized on the recorded tear, on the camera line toward the first published sun-side view of the `sunshield_backlit` preset that is clear of other geometry and of the host film at every range.
- **Captures:** RTX path tracing of the healthy root and both torn roots at the preset's sample count and fixed exposure calibrated on its published calibration view; the registry's lighting confounders in test mode and every published preset in full mode.
- **Channels:** the render, the inspector camera model of `inspector_spec_v1_1.yaml` at the exposure-change stops, and the range channel.
- **Status:** the owner approved the tear model under CP2 (D-apmc5-390); every output carries that status and each truth record's run of record names the pd_tear_v1 attempt, its job and D-apmc5-334. Test-mode outputs remain test content.
- **LWIR:** not captured; this lane carries the visible camera and the range channel, and the LWIR chain needs the scene's per-face temperature and emissivity, which this experiment does not author.

## 3. Metrics

- **Reproduction:** the re-solved recorded half-length and the strip case's start and reach-the-strip snag forces against the pd_tear_v1 tables.
- **Tear geometry:** length, endpoints, opening profile and area, off-plane broken bonds, and the opening read back through composition against the solve.
- **Observability:** per state, preset, range and channel, the opening footprint's status and contrast pixels on the first layer-1 mesh the camera meets, with the site's largest change beside the rest of the frame.
- **See-through:** the fraction of the opening area through which a camera ray clears both layer-1 meshes, the first surface behind, the pixel fill fraction, and the pixels behind layer 1 near the tear in the healthy and torn captures.

## 4. Acceptance

- **Reproduction:** every reproduced number within `DT_DAMAGE_REPRO_RTOL`.
- **Isolation:** every cut layer and each torn composition changes nothing outside its subtrees except the declared host holes.
- **Truth:** every record validates against the shared schema and carries the CP2 status.
- **Captures:** every pair is matched in camera, render settings and exposure.

## 5. Evidence

- **Run:** the executed notebook, its HTML and PDF from a scheduled allocation, with the attempt's tables, figures, sidecars, renders and capture reports.

## 6. Handoff

- **Group 2:** the scene folder of the full-mode run under the owner's CP2 tear approval (D-apmc5-390), once its records are sealed and its commit is on canonical main.
