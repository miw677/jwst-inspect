# Reconstruction Comparison Protocol V1

The corrected releases exist because the first rebuilds carried reconstruction artifacts an inspector would learn as healthy appearance. This protocol shows, under one camera set and one calibrated exposure, the delivered NASA model, the first rebuild and the corrected rebuild of one telescope side by side; measures what each rebuild changed against a repeat-render noise floor; renders the reconstruction stage by stage from the chain that built the corrected release; audits both rebuilds with the appearance audit; and compares the corrected components with the reference photographs as evidence.

## Contents

- [1. Hypothesis](#1-hypothesis)
- [2. Conditions](#2-conditions)
- [3. Metrics](#3-metrics)
- [4. Acceptance](#4-acceptance)
- [5. Evidence](#5-evidence)
- [6. Revisions](#6-revisions)

## 1. Hypothesis

The corrected rebuild removes the first rebuild's audited artifacts, every change it makes is visible above the render noise floor where it was intended, and its component appearance is consistent with the reference photographs the appearance specification cites.

## 2. Conditions

- **Subjects:** three stages of one target, named by the experiment's `COMPARE_<TARGET>_*` knobs and pinned by path and layer-closure digest: the delivered NASA model in the observatory frame, the first rebuild and the corrected rebuild.
- **Rendering:** every subject renders standalone through the release's recorded camera views, at the release frame size and sample count, under the corrected release's lighting presets and the calibrated exposure of one preset, as fresh launches with no cache. Every view of a labelled subject shows at least the declared number of labelled classes, two for the release and chain subjects; the first rebuild, which predates the geometry the rig frames, needs one, because a close-up one of its larger parts fills is a real frame.
- **Noise floor:** the corrected subject renders a second time in the same allocation; the chosen percentile of the per-pixel luma difference between the two is the floor.
- **Process:** the intermediate stages of the chain attempt that built the corrected release (the aligned raw import, the geometry candidate, the measured-materials scene and the release package) render through one view under the same lighting.
- **Audit:** the appearance audit rules and limits of `appearance_audit_v1`, applied to both rebuilds.
- **Photographs:** for each class with a family whose evidence cites a photograph, the dominant hues of that photograph are compared with the rendered hue inside the class mask; this is evidence and sets no number.

## 3. Metrics

- **Identity:** per subject its root and closure sha256, bounds in Z-up metres and composed prim count; the side-by-side stage's sidecar.
- **Deltas:** per view and class, the mean absolute luma difference first minus NASA and corrected minus first, over the rebuild's class mask, against the noise floor.
- **Audit:** findings per kind for each rebuild, and the kinds the correction cleared.
- **Photo consistency:** per class and photograph, the rendered hue, the nearest dominant photo hue and their angular distance.

## 4. Acceptance

- **RC-01:** every subject opens and is digested, the delivered model sits in the rebuilds' frame (its per-axis extents, as its render wrapper composes it with the export artifacts off, within the frame tolerance of the first rebuild's, which keeps the delivered geometry), and the side-by-side stage composes all three with labels, per-subject cameras and no anonymous layer.
- **RC-02:** every subject and the noise repeat render every requested view with a measured capture report.
- **RC-03:** the delta table covers every requested view and every class present in the corrected rebuild's masks, each against the measured noise floor.
- **RC-04:** the corrected rebuild carries zero appearance findings, and every finding kind of the first rebuild is shown cleared.
- **RC-05:** every reconstruction stage of the chain attempt renders through the process view.
- **RC-06:** at least one class is scored against a cited photograph, and every scored pair is reported with its verdict.

## 5. Evidence

The run writes the side-by-side stage and sidecar, per-view three-column figures with delta columns, the process strip, the audit comparison, the photo-consistency table and figure, every figure's sidecar, and the executed notebook proof set. The figures are the verification assets the published comparison deliverable carries.

## 6. Revisions

- **v1, 2026-09-27:** first version.
- **v1, 2026-09-28:** the first rebuild's per-view class requirement drops to one labelled class, after the Roman v0.2 outreach sun shield filled the v0.3 `sunshield_closeup` with one class and stopped job 8125's capture at 5 of 12 views.
