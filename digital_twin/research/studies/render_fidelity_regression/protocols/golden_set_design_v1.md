# Golden Set Design Protocol V1

We fix the regression design before any code: a fixed-seed golden image set per release, image-difference thresholds, and an embedding comparison, every threshold a documented knob. This revision preregisters the golden views, the noise estimator, the threshold rule, the sensitivity fixtures and the acceptance criteria of the design-freeze run, before that run renders.

## Contents

- [1. Hypothesis](#1-hypothesis)
- [2. Conditions](#2-conditions)
- [3. Metrics](#3-metrics)
- [4. Threshold Rule](#4-threshold-rule)
- [5. Sensitivity Fixtures](#5-sensitivity-fixtures)
- [6. Acceptance](#6-acceptance)
- [7. Evidence](#7-evidence)

## 1. Hypothesis

A release change that alters appearance is detected by the golden set at the documented thresholds without false alarms on a same-release rerun.

## 2. Conditions

- **Golden views:** every published v1.1 validation view of one lighting preset (`REGRESSION_GOLDEN_PRESET`, the stage's default selection), rendered again with the published pose, lens and calibrated exposure read from each capture report. One preset, because a fixture's local opinion on the sun would override every preset's variant opinion at once.
- **Seeds:** the project seed derives every seeded library in the run; the path tracer's own sampling is fixed by its launch sample count. D-343 expects bit-identical repeats on this build, but run bd68ad found the repeat differing from the golden set, so the run measures which applies rather than assuming it.
- **Renderer:** the pinned container image and renderer settings recorded in each render sidecar, at the published resolution and sample count.
- **Hardware context:** the granted device by UUID, name and memory, recorded in the run summary and the sizing record.
- **Arms:** golden; a second launch of the golden configuration (repeat); an anchor that raises the path tracer's accumulation limit (`/rtx/pathtracing/totalSpp` and `clampSpp`) to `REGRESSION_ANCHOR_FACTOR` times the samples and records the limit read back on every view; one arm per fixture in section 5.

## 3. Metrics

- **Structural similarity** on Rec. 709 luma with the host implementation's Gaussian window, per view against the golden image.
- **Mean absolute pixel difference** over the three colour channels in [0, 1], per view against the golden image.
- **Worst-tile difference:** the largest mean absolute luma difference over square tiles of `REGRESSION_TILE_PX`, per view against the golden image, so a change confined to one component is not averaged away by the whole frame.
- **Embedding distance:** root mean square difference between the pooled feature vectors of a hash-pinned ResNet-50 (`REGRESSION_EMBED_WEIGHTS_SHA256`), per view against the golden embedding, the candidate frame untied as for the pixel metrics and the network in FP32 (`REGRESSION_EMBED_PRECISION`; revision after run 45aa66). An embedding supplements the pixel checks and defines no physical truth.
- **Buffers:** every view carries its sidecar and every requested annotator buffer.
- **Labels:** the pixel share of every class name in the semantic segmentation, per view against the golden view, and the relabelled pixels: those whose instance prim is the same in both frames while their class differs.
- **Instance ties:** pixels that show another prim of the same class at a distance change no larger than `REGRESSION_TIE_DEPTH_M`: coincident surfaces whose owner the renderer settles per launch. Counted per arm and view with the prim pairs involved; the repeat arm's count is the instance floor. Every image comparison with the golden view (the four metrics and the change region) reads a tie pixel as unchanged, on the floor comparisons and every fixture alike, because a tie pixel's colour is whichever coincident surface the launch resolved; a real change at such a pixel moves its depth or class and so is no tie.
- **Change region:** a pixel changed when its luma moves by the detection ratio over the smoothed local noise of the floor comparison, never below one eight-bit quantum; enrichment is the changed share inside the annotated region over the region's share of the frame. The changed pixels outside the region are counted and named by class, reported and not gated.

## 4. Threshold Rule

- **Floor:** the repeat comparison sets the floor unless it is identical, in which case the anchor comparison sets it (the project rule in `src/dtlib/imagecompare.py`).
- **Thresholds:** at `REGRESSION_DETECT_RATIO` over the worst view of the floor comparison: structural similarity floor `1 - ratio x worst dissimilarity`, pixel-difference ceiling `ratio x worst difference`, worst-tile ceiling `ratio x worst tile difference`, embedding ceiling `ratio x worst embedding distance`. A view breaches when any metric crosses; an arm is flagged when any view breaches.
- **Labels:** a class share moves when it changes by the detection ratio over the floor comparison's move, or at all when the floor comparison does not move it. A view whose relabelled pixels exceed `REGRESSION_RELABEL_MIN_PIXELS` is semantic drift on any arm, annotated or not. A class-share move with no relabel is geometry revealing or hiding a neighbour: it is an accepted change only on an annotated arm whose moved instances (pixels showing a different prim than the golden view, instance ties excluded) concentrate in the annotated region at the detection ratio, and a regression everywhere else. A tie is never counted as moved geometry.
- **Order:** only the floor comparisons (repeat and anchor) are computed before the thresholds are written; every fixture comparison is computed afterwards, and the run checks the write time against the fixture start time.

- **Revision before the full run:** the test-mode run of September 23 (attempt `golden_set_design__20260924T003622Z__apmc5__dd08e9`, job 6583) flagged the one-segment tilt on none of its views under the three frame-level metrics, because one segment covers a tiny fraction of the frame; the worst-tile metric was added, with its tile side taken from the segment footprint in the sealed glare record, before the full run rendered. The same run showed the test-mode anchor carries the launch sample count of the golden arm, so only the full-mode anchor is a convergence reference.
- **Revision after the full run bd68ad (September 24), before the rerun:** review of bd68ad (job 6594) found three things. The anchor stepped four iterations but never raised the accumulation limit, which the launch pins at the golden count, so it rendered 128 samples; it now raises the limit and records the read-back. Label breaches had no verdict, and annotating the relabel fixture accepted exactly the drift RG-05 must fail; the label verdict above was added and the relabel fixture unannotated. RG-03 compared the threshold file with a table written after every comparison, so it passed by construction; the order rule above replaced it. The four thresholds bd68ad froze were not changed by these revisions; the rerun measures them again.
- **Revision after the rerun b8261b (September 24), before the next run:** the rerun (job 6833) passed RG-01 to RG-08, with the anchor at an effective 512 samples, and failed RG-09 on one view: the segment tilt's backlit sunshield view moved 171,027 instance pixels with an enrichment of 1.88. All but 11 of those pixels swap between sunshield layers 000 and 001 or 002 and 003 at exactly zero distance change. Across every arm and view of b8261b, 3,234,475 same-class swaps away from the tilted segment all sit at zero distance change, while all 274 swaps involving the segment change distance by at least 1.9e-5 m, and the repeat arm itself swaps up to 479,470 pixels of one view between layers 000 and 001. The published sunshield carries coincident membranes whose instance owner varies between launches; the instance-tie metric above was added with `REGRESSION_TIE_DEPTH_M` at zero from that measurement, and the ties are reported, not hidden. No threshold, fixture or annotation changed.
- **Revision after run 188a46 (September 24), before the next run:** the run (job 6847) passed eight of nine criteria and failed RG-04: the image metrics flagged the segment tilt on no view. The tilt's worst tile (0.00282 on mirror_closeup) was the same in all three runs, while the tile ceiling, three times the noisiest repeat view, moved between 0.00197 and 0.00284. In 188a46 the noisiest repeat tile (0.00095 on approach) was 91 percent tie pixels between sunshield layers 002 and 003; the image metrics were counting a surface-ownership coin flip as render noise. The image comparisons now apply the tie definition above. Replayed on the 188a46 buffers, the ceiling falls to 0.00210, set by one-code rounding differences on bus_detail, and the tilt is flagged on mirror_closeup; no threshold rule, fixture or annotation changed.
- **Revision after run 45aa66 (September 24), before run 3e2b03:** review on request 66 found the embedding step read the candidate frames with their tie pixels, unlike the pixel metrics, and ran under the reduced-precision default. The embedding now reads untied candidate frames in FP32 with TF32 disabled (`REGRESSION_EMBED_PRECISION`), commit ab5bcb4, made before the run; this line is written after it. Criteria, fixtures and every other knob are unchanged. Run 3e2b03 (job 7135) passed RG-01 to RG-09 and froze `config/regression/golden_thresholds_v2.json` (D-apmc5-058). RG-08's read-back from the renderer is one read-back per launch, recorded in every view's sidecar.
- **Revision after run 20260928T144647Z (September 28), before the next run:** the first run on the v1.3 release whose gold faces are the surface seen (job 8109) passed eight of nine criteria and failed RG-06 on two views. On `mirror_closeup` the gold-roughness change lay 0.989 inside the mirror, which fills 0.549 of the frame, so its enrichment could not exceed 1.82 against a ratio of 3; the change is now also localized by outside depletion, 41 there. On `secondary_instrument_side` the mirror showed about four pixels and the change reached the membrane through its reflection; a change judged by its pixels now needs a region holding one tile of them, so that view is reported with the classes it reached (D-apmc5-185).
- **Revision after the Roman v4 gate run of October 20, before the Roman v2 re-lock:** the release gate refused an unchanged Roman v4 on 11 of 12 `sunshield_backlit` views against golden v1 (job 24510): renders inside one job match bit for bit while another job's renders of the unchanged release differ, by up to 6.75e-04 MAPD. Each preset's floor now also takes renders of the unchanged release from other jobs, named in `REGRESSION_FLOOR_RUNS`: an earlier golden set, or a release gate's GATE-10 regression arm (`REGRESSION_FLOOR_REGRESSION_SUBDIR`), checked for samples, frame size, views and exposure and, for a gate, every render input of its package against the release (`REGRESSION_FLOOR_RENDER_SUFFIXES`, skipping `REGRESSION_FLOOR_SKIP_DIR`; a file allowed to differ is named in `REGRESSION_FLOOR_ACCEPTED_DIFFS`). Each view takes its worst over the repeat and every floor run. Labels: each view's largest class-share move over the same floor comparisons is written with the thresholds as `share_noise`, and a move is judged against the larger of it and the floor comparison's own move (D-apmc5-634, D-apmc5-635). Run `golden_set_design__20261020T183159Z__apmc5__c9fe5c` (jobs 24678 and 24846) closed 10 of 10 on these rules.

## 5. Sensitivity Fixtures

Every fixture magnitude is a knob and a design assumption.

- **Sun:** the preset sun rotated about the world up axis by `REGRESSION_SUN_DELTA_DEG`. Unannotated, so it must be flagged as a regression.
- **Material:** the gold mirror's roughness raised by `REGRESSION_ROUGHNESS_FACTOR`, capped at one. Annotated as an intentional change on the primary mirror segments.
- **Geometry:** `REGRESSION_SEGMENT_PRIM` tilted by `REGRESSION_SEGMENT_TILT_DEG` about its own local x axis through its centre. Annotated as an intentional change on that segment.
- **Label drift:** every prim labelled `REGRESSION_LABEL_FROM` relabelled `REGRESSION_LABEL_TO`. Unannotated, so the suite must report it as semantic drift; the pixels do not move, so only the label check may see it.
- **Missing buffer:** a copy of the repeat set with `REGRESSION_MISSING_BUFFER` removed from one view, a fixture on disk rather than a render.

The annotations live in `config/regression/expected_changes_v1.yaml`.

## 6. Acceptance

- **RG-01:** every golden, repeat, anchor and fixture view renders with the published pose and lens and carries its sidecar and every requested buffer.
- **RG-02:** the unchanged repetition passes every threshold on every view, moves no class share and relabels no pixel.
- **RG-03:** the thresholds are derived from the floor comparison and written before any fixture comparison is computed.
- **RG-04:** the sun, material and geometry fixtures are each flagged on at least one view.
- **RG-05:** the missing-buffer fixture fails the buffer check and the label-drift fixture fails the label check as semantic drift.
- **RG-06:** each annotated fixture the suite flags lands in its annotated region at an enrichment, or an outside depletion where the region fills too much of the frame for enrichment to reach it, of at least the detection ratio on the views it breaches where the region is in frame; a change judged by its pixels needs a region holding at least one tile of them.
- **RG-07:** the threshold record names every threshold, its floor, its worst view and the artifact it came from, and the embedding ledger records every forward pass.
- **RG-08:** the anchor accumulates its declared sample count on every view, read back from the renderer, and its frames differ from the golden frames.
- **RG-09:** only the relabel fixture shows semantic drift, and every class-share move on the image fixtures is accepted geometry in its annotated region.

## 7. Evidence

- The design note lives at `docs/methods/render_regression_design_v1.md`; the executed notebook is `notebooks/experiments/render_fidelity_regression/golden_set_design.py`, collected as a proof set under `docs/notebooks/`; measured regressions are sealed under `records/runs/render_fidelity_regression/<attempt_id>/`.
