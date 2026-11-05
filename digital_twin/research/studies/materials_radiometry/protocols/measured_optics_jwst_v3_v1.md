# Measured Optics On JWST V3 Protocol

We carry the measured-optics v2 families onto the current JWST release v3 and measure what they change there, with three inputs grounded in public sources where the v2 run assumed them: the overcoat thickness is checked against the published OTE throughput, the rip-stop strip width is measured in a photograph of the flight sunshield, and a family map gives each class its own copy of every release material it binds. This protocol serves task cards G1-11S, G1-05 and G1-06, reopened by the delivery owner on 2026-10-26. Every rule below is fixed before the run of record's renders are read.

## Contents

- [1. Hypothesis](#1-hypothesis)
- [2. Conditions](#2-conditions)
- [3. Arms](#3-arms)
- [4. Measured Inputs](#4-measured-inputs)
- [5. Glare Estimator & Tolerance](#5-glare-estimator--tolerance)
- [6. Metrics](#6-metrics)
- [7. Acceptance](#7-acceptance)
- [8. Evidence](#8-evidence)

## 1. Hypothesis

- **Overcoat.** The release's 25 nm silica overcoat on 100 nm of gold is consistent with the published OTE throughput budget; the budget cannot fix the thickness, because its other losses are not separable from the coating.
- **Rip-stops.** The flight sunshield's rip-stop strips are resolved in the October 2019 deployment photograph, so their width can be measured against the published 1.83 m spacing rather than assumed.
- **Detail on v3.** With the family map confining each family to its class, the v2 coating and surface detail change per-class appearance on v3 by more than the render noise floor, at a measured cost, and the release gold already carries the design-thickness colour.

## 2. Conditions

- **Stage:** the published release `jwst_inspect_scene/versions/v3`, opened read-only; the v2 arm composes a family map layer and a detail layer over the same stage and never edits it.
- **Views and exposure:** every view the published v3 capture reports carry (three lighting presets by twelve views), with the recorded camera pose, lens and per-preset exposure time; the preset is selected per view through the `lighting` variant on `/World/Environment`.
- **Renderer:** the pinned container and Kit contract every release capture uses, path traced at the published frame size and sample count, one launch per arm and preset with the exposure probe on the preset's published calibration view.
- **Shader cache:** every launch renders on one of the worker lanes of one shader-cache family; each cold lane is warmed with one view before the arms, because the release captures spent 739 s of a 978 s launch compiling shaders.
- **Order:** the launches run preset by preset with the arms interleaved inside each preset, so slow drift across the run cannot line up with one arm.
- **Repeat and anchor:** a second launch of the identical configuration, and the same configuration at four times the sample count through `--accumulate-total`.

## 3. Arms

- **v3 reference:** the release configuration.
- **v3 repeat:** the release configuration in a second launch.
- **v3 anchor:** the release configuration at the anchor sample count.
- **v2 on v3:** the release with the family map and the v2 detail layer.
- **Overcoat 16 nm and 50 nm:** the release gold coloured at each thickness from the primary gold table, on the presets that light the mirror.

## 4. Measured Inputs

- **Overcoat fit.** At every thickness on the declared grid, the four-reflection product of the protected-gold reflectance (Johnson and Christy, then Babar and Weaver, under Malitson silica) is fitted to the Pandeia OTE throughput table by linear least squares in a flat scale and a term falling as the fourth power of wavelength, and without that term, over each declared window. The interval is every thickness within `OPTICS_OTE_INTERVAL_FACTOR` of the best residual. The design thickness stays 25 nm by the owner's decision of 2026-10-26; the fit is consistency evidence and the 16 and 50 nm arms bound its effect.
- **Rip-stop width.** In each declared region of the photograph, a Hessian ridge filter at `SEAM_RIDGE_SIGMA_PX` finds bright lines, a Hough transform restricted to the continuous strip direction finds long straight ones, duplicates are merged, and a line counts as a rip-stop when its fitted contrast reaches `SEAM_MIN_RELATIVE_AMPLITUDE` of the region's strongest. Each strip's profile across it, the median along its straight run, is fitted with the raised-cosine trough the seam generator draws. For adjacent strips the width in metres is their mean fitted width over their local spacing times 1.83 m, so the view's foreshortening cancels. The width is the median over kept pairs; the photograph's blur widens every profile, so it is an upper bound.
- **Family map.** Every geometry prim of a family's class is grouped by the release material it binds; each group gets a copy of that material by internal reference and each prim is rebound to its copy. A class binding a material the map does not name, an instance proxy, an ancestor binding or a stronger-than-descendants binding stops the run.

## 5. Glare Estimator & Tolerance

- **Estimator.** The stratified paired estimator of `measured_optics_v2` section 4: per-render group means of the gold and aluminium-coated classes, lit only when both reach one eight-bit linear quantum, stratified by preset, paired by render name, median log-two ratio difference per stratum.
- **Floor.** Per measurable stratum and noise comparison (repeat and anchor against the reference), the larger of the absolute stratum median and its bootstrap standard error over views; the stratum floor is the larger over the two comparisons, and the tolerance is `GLARE_TOL_NOISE_MULTIPLIER` times the largest stratum floor.
- **Valid floor.** The floor counts only when every noise-arm launch spent at most `GLARE_TOL_MAX_SHADER_WARMUP_S` in its `shader_warmup` NVTX range.
- **Gate.** Each material arm's glare is reported against the derived tolerance and beside the release gate's current tolerance.

## 6. Metrics

- **Per class:** relative change of the mean linear luminance against the reference, with the per-render floor set by the repeat and the anchor, detected at `OPTICS_DETECT_RATIO` over it.
- **Per view:** mean absolute luma difference and structural similarity on the device, cross-checked once against the host implementation.
- **Coverage:** per-class pixel counts against the reference, bounded by the share that could move a class mean detectably.
- **Cost:** seconds per delivered frame and peak process memory from each arm's capture reports.

## 7. Acceptance

- **MJ-01 Sidecars.** Every render of every arm carries its sidecar and required buffers under the published camera.
- **MJ-02 Composition.** Every family prim resolves to its class copy, every override resolves, and no coverage change exceeds the bound.
- **MJ-03 Floor first.** Every noise-arm launch started normally, and the floor and tolerance were written before any material comparison.
- **MJ-04 Release gold.** The design-thickness colour from the primary gold table reproduces the release's authored gold within `OPTICS_COLOUR_RESIDUAL_MAX`.
- **MJ-05 Claims over the floor.** Every detected difference reaches the detection ratio over its floor.
- **MJ-06 Strip width.** The width rests on at least `SEAM_MIN_PAIRS` adjacent-strip pairs.
- **MJ-07 Throughput fit.** The fit covers both gold tables, every window and both models, and the primary interval lies inside the grid.
- **MJ-08 Anchor accumulation.** Every anchor view reads back at least the anchor's sample count.
- **MJ-09 Inclusion record.** The run writes a proposed inclusion record; the benchmark material changes only by the delivery owner's recorded decision.

## 8. Evidence

- The executed notebook and its HTML and PDF exports land as a proof set under `docs/notebooks/`; terminal attempts are sealed under `records/runs/materials_radiometry/<attempt_id>/` through the custody workflow.
