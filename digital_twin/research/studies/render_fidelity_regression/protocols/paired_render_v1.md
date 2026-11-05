# Paired Render Protocol V1

The open register item asks whether the fast RTX lane rasterizes, because the project's headline is a rasterized-to-path-traced gap and a fast-versus-reference comparison cannot be labelled that way unless the fast lane really rasterizes. This protocol fixes how the lane is probed, what the probe can and cannot establish, and how the paired evidence both lanes produce is rendered and compared.

## Contents

- [1. Hypothesis](#1-hypothesis)
- [2. Conditions](#2-conditions)
- [3. Metrics](#3-metrics)
- [4. Acceptance](#4-acceptance)
- [5. Evidence](#5-evidence)
- [6. Revisions](#6-revisions)

## 1. Hypothesis

The pinned build either honours a requested render mode at startup or silently replaces it, and a lane that ignores the path-tracing sample controls behaves differently from the reference path tracer in both bytes and per-frame cost. Rendering the same views through the fast lane and the reference under identical conditions isolates the appearance and cost difference a policy or a regression suite would see.

## 2. Conditions

- **Lane as a knob.** The Kit contract carries the render mode as a parameter written to `/rtx` and `/rtx-defaults` at launch, because opening a stage re-applies the defaults branch over the live one and a mode written after startup is discarded without a diagnostic. The reference lane stays the path tracer; the fast lane is the stage knob `DT_PAIRED_FAST_RENDER_MODE` with a documented default, passed into every contract the stage builds so a sidecar's declared fast lane is the lane the stage rendered. A mode the build offers only behind a launch flag carries that flag in the contract.
- **Probe.** Every mode the build offers is probed at each launch sample count of the ladder, the reference among them as the control. The requested mode is dropped from the startup readback contract on purpose, so a build that replaces the mode is recorded rather than raising and leaving nothing measured. A probe refuses the moment its mode is not held, except under a flag variant named as a substitution variant, whose purpose is to record what the build substitutes when the setting that offers the mode is declared false.
- **Refusal stops the pairing.** A probe that refused or failed blocks the paired render, so no lane is measured after a probe the build would not confirm.
- **Paired render.** The fast lane, every further candidate lane (`DT_PAIRED_COMPARE_MODES`, the real-time path tracer by default) and the reference render the same views in the same order from the retained validation set, at the same frame size, sample count, annotator bundle, calibrated exposure, materials and stage, inside one allocation on one device and one launch at a time, so the candidate lanes' costs compare within one job.
- **Blocked rather than shrunk.** A granted budget below the configured requirement blocks the stage and reports the deficit; frame size, sample count and view list are never reduced to fit.

## 3. Metrics

- **Mode honoured:** the render mode read back from the live branch after startup, against the mode requested.
- **Sample response:** the maximum and mean pixel difference between frames rendered at the lowest and highest rung of the sample ladder, and whether the bytes are identical.
- **Sample cost:** the per-frame time at each rung of the runtime ladder, and the ratio of the per-frame cost at the highest launch sample count to the lowest. A ladder of one launch rung reports that ratio as unmeasured.
- **Selection trail:** each binding surface the probe called with the mode the live branch held after it, and the Kit start-up time, which carries the shader compile of a mode's first use on a fresh cache.
- **Repeat behaviour:** whether identical frames rendered back to back return identical bytes, and how far apart they are when they do not.
- **Paired difference and cost:** per view and candidate lane, the delivered-frame and renderer seconds of the lane and the reference, and the mean, maximum and changed-pixel fraction of the difference between the two images, taken over the three colour channels with alpha premultiplied as `dtlib.regression` defines it for G1-18, in eight-bit levels; per lane, the medians over every view and without the exposure calibration view, which is rendered right after the exposure probe at its own pose, and a census of every other compute process the device listed beside the lane's frames.

## 4. Acceptance

- Every probed mode has a retained sidecar carrying its readback, its ladder and its repeats, and the probe frames are retained beside it.
- The finding states what was observed in the probe's own terms and names what remains undetermined. The two tests the register specifies separate a lane from the reference path tracer; they do not separate a rasterizer from a path tracer running one sample per pixel without accumulation, because both ignore the sample controls and both repeat themselves. A finding that claims the stronger separation on this evidence is refused.
- The comparison is labelled for what the probe found. Until a mode is verified to rasterize, the label is fast-renderer-to-reference-renderer, and the R2P task identifiers stay.
- Every sidecar records the lane the frame was rendered in and the fast lane the study declares, and the declared fast lane equals `DT_PAIRED_FAST_RENDER_MODE`.
- Every field of the finding artifact is derived from the probe and launch tables it sits beside.
- The costs of two lanes are compared as properties of the lanes only when their censuses list the same other processes, which `census_matched` records.

## 5. Evidence

- Sealed under `records/runs/render_fidelity_regression/<attempt_id>/`; the probe sidecars and frames, the finding, the launch-cost, per-view and per-lane tables, the figure sidecars and the telemetry carry every number the register entry and the decision line cite.
- Executed proof sets under `docs/notebooks/`: `paired_render_v1_full_784d72` (job 6337), `paired_render_v1_full_ab3d56` (job 7056), `paired_render_v1_full_471844` (job 7737, a shared card) and the run of record `paired_render_v1_full_5f6d2a` (job 7746, an unshared card).

## 6. Revisions

- **September 25, 2026, after reviews 75 and 105 on request 75:** the lane knob named in the documents did not reach the contracts the stage built, so a sidecar could carry one lane's label on another's frames; the stage's `DT_PAIRED_FAST_RENDER_MODE` is now the one knob and is passed into every contract. The finding artifact carried a fixed explanation and launch ratios of a rung divided by itself; every field is now derived from the tables. The run of record measures the two-rung launch ladder, the declared-false flag row as a substitution variant, and the real-time path tracer as a third lane in the same job, so the claims that rested on runs without a proof set rest on this one. The first view's cost is read with and without it, because it is the exposure calibration view.
- **September 26, 2026, after the review of request 88:** the difference was a mean over the four channels of the rgba buffer, whose alpha is 255 in every frame, so it read a quarter low against the colour-channel difference `dtlib.regression` defines for G1-18; it is now taken over the colour channels, committed in `2e508f0` before job 7746 ran. Job 7737's census listed another account's process beside the Real-Time 2.0 lane and the reference but not beside RTX Real-Time, so its reading of the fast-mode cost ordering compared lanes under different contention; the same-job comparison now records `census_matched`, and the run of record is job 7746, on a card with no other process.
