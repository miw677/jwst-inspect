# Render Regression Design V1

The G1-18 design freeze: how the render regression suite tells an unintended scene change from an expected change and from rendering noise. The design is measured, not proposed. The thresholds come from the golden-set design run, and every one of them is a knob a reviewer can move.

## Contents

- [1. Golden Set](#1-golden-set)
- [2. Noise Floor](#2-noise-floor)
- [3. Metrics](#3-metrics)
- [4. Thresholds](#4-thresholds)
- [5. Buffers & Labels](#5-buffers--labels)
- [6. Expected Changes](#6-expected-changes)
- [7. Sensitivity Fixtures](#7-sensitivity-fixtures)
- [8. Package Integration](#8-package-integration)
- [9. Evidence](#9-evidence)
- [10. Limits](#10-limits)

## 1. Golden Set

- **Views:** every published validation view of one lighting preset of the release, `REGRESSION_GOLDEN_PRESET`, which is the stage's default selection. Each view is rendered again with the published pose, lens and calibrated exposure, read from that preset's capture report. The run refuses a rendered view whose camera differs from the published one.
- **Renderer:** the pinned container, the published resolution and sample count, and the release denoiser setting. Each sidecar records the renderer settings and the device.
- **One preset:** a fixture's local opinion on the sun overrides every preset's variant opinion at once, so a multi-preset golden set would test one sun change as several.
- **Per release:** a new release renders its own golden set under the same knobs; the thresholds travel with the knobs, not with the images.

## 2. Noise Floor

- **Rule:** the repeat launch sets the floor unless it is identical to the golden set, then the anchor at `REGRESSION_ANCHOR_FACTOR` times the samples sets it. This is the project rule in `src/dtlib/imagecompare.py`.
- **Floor runs:** renders inside one job can match bit for bit while another job's renders of the unchanged release differ (Roman v4: up to 6.75e-04 MAPD, D-apmc5-634), so a floor measured inside one job does not hold for a gate rendered in another. From the Roman v2 golden set each preset's floor also takes the renders of the unchanged release named in `REGRESSION_FLOOR_RUNS`, earlier golden sets or release gate regression arms, each view taking its worst over all of them, and the thresholds record each view's class-share noise over the same comparisons (`share_noise`) for the label check (D-apmc5-635).
- **This build:** D-343 records bit-identical repeats once the launch sample count is set, but the full design runs found repeats that differ by a few eight-bit levels in a small number of pixels, so the repeat has set the floor. The run records which estimator applied.
- **Anchor:** the launch pins the path tracer's accumulation limit (`/rtx/pathtracing/totalSpp` and `clampSpp`) at the per-iteration count, and accumulation stops at that limit, so stepping more iterations alone does not add samples. The anchor therefore raises the limit to its declared count through `capture_suite --accumulate-total` and records the value read back in every sidecar; RG-08 checks it. Without that, the anchor of run bd68ad rendered the golden 128 samples, which is why it matched the repeat exactly. If the repeat were ever identical, a frozen anchor would be identical too and the floor would be refused as zero.

## 3. Metrics

- **Structural similarity:** on Rec. 709 luma with the host implementation's Gaussian window, computed on the granted device and cross-checked once against the host.
- **Mean absolute pixel difference:** over the three colour channels in [0, 1].
- **Worst-tile difference:** the largest mean absolute luma difference over square tiles of `REGRESSION_TILE_PX`. The frame-level metrics average a change confined to one component over the whole frame; the test-mode run missed a one-segment tilt on every view under them, and the worst tile caught it. The tile side is at least one primary mirror segment's mean footprint in the view built for the mirror, taken from the sealed v1.1 glare review record.
- **Embedding distance:** root mean square difference between the pooled 2048-dimension feature vectors of a torchvision ResNet-50 whose weights are pinned by sha256 (`REGRESSION_EMBED_WEIGHTS_SHA256`). The whole frame is resized to the network's evaluation size on its short side, not cropped. The candidate frame enters untied, its tie pixels taken from the golden frame (`regression.untie`), exactly as the pixel metrics see it, so the coincident membranes that change owner between launches do not move the embedding. The network runs in full FP32 with TF32 disabled for convolutions and matrix products (`REGRESSION_EMBED_PRECISION`), because under the reduced-precision default the repeat's device distance read 1.2 to 2.1 times the same comparison on the host, as review of request 66 found, so the floor would have depended on the card and build that measured it. The embedding supplements the pixel checks; it defines no physical truth. Every forward pass writes a ledger record with the inputs' digests, the parameters, the precision settings read back and the output norms.

## 4. Thresholds

- **Rule:** at `REGRESSION_DETECT_RATIO` over the worst view of the floor comparison, the project's detection ratio (`LOD_DETECT_RATIO`). The structural similarity floor is one minus the ratio times the worst dissimilarity; the pixel-difference, worst-tile and embedding ceilings are the ratio times the worst value.
- **Scope:** from golden v3 (`REGRESSION_THRESHOLD_SCOPE` view, schema `render_regression_thresholds_v2`) each view is judged against its own floor, held at or above the median view's floor so a view whose repeat happened to sit close is not given a hair trigger; the worst-view thresholds stay in the record. The worst-view rule suited v1.1, whose worst-tile floors spread 2.6-fold across views; on v1.3 the measured gold mirror seen face-on under the sun flips a quarter of a tile's eight-bit values between launches, one view's floor rose six-fold, and at worst-view scope that one view hid the segment tilt on all twelve (D-apmc5-167).
- **Breach:** a view breaches when any metric crosses its threshold, and an arm is flagged when any view breaches.
- **Order:** only the floor comparisons are computed before the thresholds are written; the fixture comparisons are computed afterwards, and acceptance checks the threshold file's write time against the recorded start of the fixture comparisons. The fixture tie masks and embedding vectors are inputs built earlier, in the notebook's section 6; they compare nothing against a threshold, and the thresholds read only the repeat's figures.
- **Knobs:** the measured values are recorded as `REGRESSION_SSIM_FLOOR`, `REGRESSION_MAPD_CEILING`, `REGRESSION_TILE_MAD_CEILING` and `REGRESSION_EMBEDDING_RMSE_CEILING` in `config/experiments/golden_set_design.yaml`, each citing the threshold record it came from.

## 5. Buffers & Labels

- **Buffers:** every view must carry its sidecar and every requested annotator buffer. The inventory reads the sidecar and checks each declared file without loading it, so a missing buffer is reported rather than raised.
- **Labels:** the pixel share of every class name in the semantic segmentation, per view. A share moves when it changes by the detection ratio over the floor comparison's move, or at all when the floor comparison does not move it.
- **Label verdict:** a relabel and a geometry change both move class shares, so the suite tells them apart per pixel. A relabelled pixel keeps its instance prim while its class changes; geometry changes which prim a pixel shows. Instance ids are compared by prim path and classes by name, because two launches number their ids differently.
  - **Semantic drift:** a view with more relabelled pixels than `REGRESSION_RELABEL_MIN_PIXELS` (zero) fails on any arm, annotated or not.
  - **Instance ties:** a pixel that shows another prim of the same class at unchanged distance (`REGRESSION_TIE_DEPTH_M`, zero) is a tie between coincident surfaces. The published sunshield carries coincident membranes whose owner the renderer settles per launch, so even the unchanged repeat swaps such pixels; ties are counted per arm and view, the repeat's count is the instance floor, and a tie never counts as moved geometry. The image metrics and the change region read a tie pixel as unchanged in every comparison with the golden view, because its colour is whichever coincident surface that launch resolved; without this the noisiest repeat tile on the approach view was mostly tie pixels and set the global tile ceiling.
  - **Accepted geometry:** a share move with no relabel on an annotated arm is accepted when the moved-instance pixels, ties excluded, concentrate in the annotated region at the detection ratio. A one-degree segment tilt moves neighbouring classes (backplane support, tower, blanket) as the segment reveals and hides them; those pixels sit inside the union of the segment's golden and tilted masks.
  - **Regression:** a share move anywhere else.

## 6. Expected Changes

- **Annotations:** `config/regression/expected_changes_v1.yaml` names, per change, the reason and the region it must land in, by semantic class or by prim path through instance segmentation, never by pixel box.
- **Accepted change:** a flagged change on an annotated arm is accepted only when its changed pixels land in the annotated region. A pixel counts as changed when its luma moves by the detection ratio over the smoothed local noise of the floor comparison, never below one eight-bit quantum. The changed share inside the region must exceed the region's share of the frame by the detection ratio.
- **Regression:** a flagged change on an arm with no annotation is a regression.
- **Outside the region:** the changed pixels that land outside an annotated region are counted and named by class for every breached view. They are reported and not gated, because a material change legitimately reaches reflections, so the enrichment test alone would let an unintended change ride along with an accepted one on a small region. The Sep 25 implementation sets, per annotation, the reflection classes such pixels may fall in, from these counts.
- **Resolution:** a breach whose changed pixels number fewer than one tile (`REGRESSION_TILE_PX` squared) gives the pixel statistic no footing, so it is judged at the worst-tile metric's own resolution: the tiles over the view's worst-tile ceiling must concentrate in the tiles the region touches at the detection ratio. On v1.3 the roughness fixture breached the sunshield top view through one tile, which holds 59 of the view's 76 mirror pixels, while the pixel detector resolved a single changed pixel. The consumer suite applies the same rule.
- **Region out of frame:** a breached view in which the annotated region occupies no pixel has no enrichment to score, so localization is gated only on views where the region is in frame; such a view stays in the table with the classes its change reached. On v1.3 the specular sunshield membrane carries a gold roughness change into the sunshield close-up, where the mirror itself is out of frame.
- **Relabels are never annotated:** semantic drift has no accepted form.

## 7. Sensitivity Fixtures

Every fixture is an override layer composed over the untouched release as a stronger sublayer and read back through composition before it renders. Each fixture magnitude is a knob and a design assumption.

- **Sun:** the preset sun rotated about world up. The authoring check confirms the elevation is unchanged and the direction turns by the expected angle. It is unannotated, so it must be flagged as a regression.
- **Material:** the gold mirror's roughness raised by one octave. Annotated on the primary mirror segments.
- **Geometry:** one primary mirror segment tilted about its own centre. The authoring check confirms the centre stays put and the normal turns by the configured angle. Annotated on that segment's prim.
- **Label drift:** the secondary mirror relabelled as the primary mirror class. Unannotated, so the suite must report it as semantic drift; the pixels do not move, so only the label check may see it.
- **Missing buffer:** a copy of the repeat set with one buffer removed, a fixture on disk rather than a render.

## 8. Package Integration

The plan names the package `dtkit`; in this repository it is `dtlib`. The suite's checks live in `src/dtlib/regression.py`, which is device-generic: every array function takes the array module and the matching Gaussian filter. The embedding step is `src/programs/embed_views.py`, which runs in the torch environment inside the allocation. The design run is `notebooks/experiments/render_fidelity_regression/golden_set_design.py` with `sbatch/run_golden_set_design.sbatch`, and the protocol is `research/studies/render_fidelity_regression/protocols/golden_set_design_v1.md`.

The suite a consumer runs is `python -m programs.regression_check --golden <golden> --floor <repeat> --candidate <renders> [--annotation <arm>] --out <dir>`, from the package root inside a GPU allocation. It applies the frozen thresholds in `config/regression/golden_thresholds_v2.json`, the tie rule, the untied FP32 embedding, the label verdict and, for an annotated change, the change region, and it writes `check_report.json` and `view_verdicts.csv`. The report records the code commit, the knobs and the embedding's weights digest and precision. It exits 1 when any view fails: a missing buffer, semantic drift, or a change that is unannotated or lands outside its annotated region (`regression.view_verdict`). It exits 2 when every view passes but the embedding ceiling was not checked (`--no-embed`), so a consumer cannot read a partial check as a pass. The golden and repeat renders it compares against are published with the thresholds and annotations as `/data/shared/assets/digital_twin/render_regression_golden_v2/`, and the pinned network weights as `/data/shared/assets/digital_twin/resnet50_imagenet1k_v1_weights/`, the knob's default, so a consumer needs no private cache. The validation of the published suite is itself published as `/data/shared/assets/digital_twin/render_regression_suite_validation_v2/`, whose `summary.json` lists every case and its verdicts; sealing it under the group's records is the custodian's step. The earlier v1 golden set stays published beside v2 for the reports that cite it.

## 9. Evidence

- **Proof set:** `docs/notebooks/golden_set_design_full_3e2b03`, the full-mode design run (job 7135, attempt `golden_set_design__20260925T044156Z__apmc5__3e2b03`) with acceptance green on every criterion, the first to embed untied frames in FP32. It supersedes run 45aa66 (job 6886), whose embedding read tied frames at reduced precision, and that run superseded bd68ad (job 6594), whose anchor had rendered the golden sample count; the bd68ad proof set was committed in `9271861` and removed from the tree when it was superseded.
- **Threshold record:** `config/regression/golden_thresholds_v2.json`, the run's `reports/regression_thresholds.json` frozen with the floor of every view; the knobs cite it. The v1 record stays for the 45aa66 reports.
- **Suite validation:** the published copy named in section 8, from the committed program against the published golden set v2 and threshold v2.
- **Decisions:** D-341 to D-343 for the render-mode contract and the bit-identical repeats, D-sbaral-002 for the per-frame cost the batch sizing uses, D-apmc5-038 for the tie rule and the anchor accumulation, and D-apmc5-058 for the untied FP32 embedding, this run of record, the v2 thresholds and the published weights.

## 10. Limits

- **Coverage:** one preset and the published views. A change visible only under another preset's light reaches the suite through that preset's own golden set, not this one.
- **Fixture sizes:** the fixture magnitudes are design assumptions that demonstrate sensitivity, not a measured detection limit. The one-segment tilt breaches only on the worst-tile metric, on half the views, and at a few times its ceiling at most, so a much smaller tilt would pass unseen; the smallest detectable change of each kind is a later measurement.
- **Anchor:** the anchor at four times the samples departs from the golden set on every view, far beyond the repeat, so the golden sample count is not converged. The repeat still sets the floor under the project rule, which measures launch-to-launch noise, not the distance to a converged frame.
- **Tile alignment:** tiles sit on a fixed grid, so a change straddling a tile boundary splits across tiles and reads weaker than one inside a tile. Whether a sliding window is needed is decided with the regression suite's implementation, due September 25.
- **Mirror framing:** the published views give each primary mirror segment only a few hundred pixels at most, so segment-level faults have little room in them. A regression view framed on the mirror belongs with the mission-compatible target handoff on October 9.
- **Coincident membranes:** the published v1.1 sunshield has coincident layers whose instance owner changes between launches. The tie rule keeps them out of every verdict, but a consumer of the instance buffer sees the swaps; the fix is in the scene, on the v2 backlog.
- **What ties hide:** a pixel that shows another prim of the same class at unchanged distance reads as unchanged in every metric, the embedding included. A real fault that only changes which of two coincident same-class surfaces is visible, with no change of distance or class, is invisible to the suite by construction.
- **Embedding:** the network is trained on photographs, not renders; its distance ranks change and carries no physical unit. Its ceiling comes from one repeat launch, the same single floor comparison as every other metric, so it bounds what one launch pair moves, not the tail over many launches.
