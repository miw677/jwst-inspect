# Mission Scene Validation V1

Render fidelity and regression study, task card G1-14.

## Contents

- [1. Question](#1-question)
- [2. Inputs](#2-inputs)
- [3. Method](#3-method)
- [4. Acceptance](#4-acceptance)
- [5. Limits Stated Before The Run](#5-limits-stated-before-the-run)

## 1. Question

Does the published mission scene render a complete validation set for every target and scenario combination it records, with a sidecar per frame, valid buffers and physical darkness told apart from an unrendered frame, and what does each damage scenario change in those frames against a measured repeat?

The target releases ship a validation set each, made by their release gate. The mission scene composes those releases with the inspector and the damage scenarios and ships none, so the content only it carries has no declared-view render set.

## 2. Inputs

- **Package:** the published `mission_scene` version named by `MSV_PACKAGE`, never `current/`.
- **Declared views:** the views each composed target release rendered for its own validation set, read from that release's `validation_renders/<preset>/capture_report.json`: pose, lens and the calibrated exposure time of the preset. We declare no new views.
- **Shipped frames:** the colour buffers each release ships for those views, for the comparison of section 3.
- **Rendering:** the frame size, sample count, annotators and exposure contract of the release captures.

## 3. Method

- **Combinations:** every row of the package's `CHECKS.csv`. One session root per combination sublayers the published root, restates its units and up axis, and selects the target and scenario variants.
- **Launches:** one Kit launch per combination and lighting preset under RTX path tracing, at the release's calibrated exposure for the preset with the exposure probe on the preset's calibration view. The combinations in `MSV_ALL_PRESET_COMBINATIONS` render every preset; the others render `MSV_SCENARIO_PRESET`. Independent launches run concurrently up to `MSV_CAPTURE_WORKERS`.
- **Repeat:** `MSV_REPEAT_COMBINATION` renders a second time under the scenario preset. Its per-view difference from the first launch is this run's repeat floor.
- **Release-root control:** each target's release root is rendered by itself under the scenario preset in the same job, so the difference from the shipped frames splits into what the mission root adds and what changed since the release shipped.
- **Ablations:** `MSV_ABLATION_COMBINATION` renders under the scenario preset twice more, once with the inspector deactivated and once with only the lights under it deactivated, so a difference between the mission root and the release root is attributed to the inspector's geometry or to its lights.
- **Warm shader lanes:** every launch of one target shares a Kit shader cache per worker lane, warmed by one discarded launch per lane (D-apmc5-077). A launch whose shader warm-up or stage load exceeds `MSV_MAX_WARMUP_S` is evicted from the capture cache and rendered again, because a cold start moves pixels (D-apmc5-041).
- **Readback:** every view is read back from disk with its sidecar and buffers and measured on the granted device.
- **Disposition:** a view is `failed` when its sidecar or a buffer is missing or incomplete, its colour buffer is all zero, its renderer or reached sample count differs from the declared contract, or no labelled surface is in frame. A rendered view whose lit share of labelled surface is below `MSV_LIT_MIN_FRACTION` is `accepted_dark`. Every other view is `accepted`.
- **Against shipped frames:** each view of a combination without a damage scenario is compared with the frame its release ships, over the whole frame and outside the inspector's pixels, and under the scenario preset with the release root rendered in the same job.
- **Scenario differences:** each view of a damage scenario is compared with the same view of the undamaged combination under the same preset, on the mean luma difference and on the count of pixels that change by at least `MSV_DARK_QUANTA` quanta. It counts as showing the scenario when either reaches `MSV_DETECT_RATIO` times the same reading of the view's repeat.
- **Throughput:** seconds per delivered frame, renderer seconds per frame, Kit start time and peak process memory per launch from the capture reports, and valid frames per hour of the capture phase at the configured owner count.

## 4. Acceptance

- **MV-01:** the published root matches its recorded digest, the package records every combination as passed, and every session root restates the root's units and carries the inspector.
- **MV-02:** every combination has at least `MSV_MIN_VIEWS` views at or above `MSV_MIN_WIDTH` by `MSV_MIN_HEIGHT`, rendered under path tracing at `MSV_TOTAL_SPP`.
- **MV-03:** no sidecar is missing, every sidecar carries renderer, samples, timing, device memory and exposure, and every requested buffer is present at full size.
- **MV-04:** no frame has an all-zero colour buffer, and every dark frame carries its geometry and labels and is recorded as physically dark.
- **MV-05:** every frame is rendered with its declared camera and lighting preset in the published root's metres per scene unit.
- **MV-06:** every launch shows lit and dark labelled surface, the repeat floor is measured on every view, and every scenario view is read against it.
- **MV-07:** every launch rendered in the run started normally, its shader warm-up and stage load each within `MSV_MAX_WARMUP_S`.
- **Revised October 14, before the run of record:** test job 13773 spent 249 to 310 s of every launch compiling shaders in per-name cold caches, so the warm lanes and MV-07 were added. Test job 14521 accepted a Roman mirror view with 99.5 percent of its labelled surface dark at a lit floor of 0.001, so the floor became 0.02. The same job showed healthy mission frames differing from the shipped frames on up to 26 percent of pixels with the inspector out of frame, so the release-root control was added. Its scenario rows showed localized changes the frame mean did not reach, so the pixel-count reading was added. Test job 14594 then showed the healthy mission frames darker than the release root rendered in the same job, on up to 20 percent of JWST pixels and 26 percent of Roman pixels with the inspector out of frame, while the release root matched the shipped frames on all but 0.7 percent; the two ablations were added to attribute it. Full job 14673 failed MV-01 because the criterion counted the ablation session roots with the combinations, and counted a view as showing a scenario on any nonzero mean difference where the repeat was identical, though no pixel changed by a quantum; MV-01 now counts the combination roots and an identical repeat leaves the decision to the pixel reading. Its frames are not reused: the run of record renders in a fresh attempt.

## 5. Limits Stated Before The Run

- **No frozen tolerance for these releases:** the frozen regression thresholds were measured on JWST v1.1 under one preset and cannot judge JWST v2 or Roman v4 (G1-18 status report). The comparison with shipped frames is therefore measured and reported, not judged, and a difference there is not called a regression.
- **Repeat floor from one pair:** the floor is one repeat of one combination under one preset. It is applied to the scenario views of the same target and preset only.
- **Scenario presets:** damage scenarios render under one preset. A scenario that shows in no view under it is reported as not shown under that preset, not as invisible.
- **Test mode:** a test run renders fewer views per launch at the full frame and sample count. It checks structure and supplies the sizing measurement; it is never the set.
