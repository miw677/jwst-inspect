# G2-06 Perception Baseline: Error Analysis (D1, scene v1.1)

Chloe Seo · 2026-10-06 · Tier 1, group2 families, RT renders, job 8470, sealed frame-level split
(D-chuang-010) · three frozen seeds of the scene-v1 development MVP (D-chuang-011)

This replaces the August analysis on the 20-frame factory run, which is kept in git history. Every
number comes from a sealed record: the cross-version evaluation
(`/data/groups/benchmark/records/d1_cross_version_eval_11567/`, guide
[`d1_cross_version_eval.md`](d1_cross_version_eval.md)) and the shortcut probes
(`/data/groups/benchmark/records/d1_shortcut_probes_11618/`, proof set
[`notebooks/d1_shortcut_probes_full_842c87/`](notebooks/d1_shortcut_probes_full_842c87/)).
Development scope: within-scene pose generalization, not a held-out-family claim; the test split is
scored once per fixed checkpoint.

## Where the baseline stands

| Model on the 1,480 test frames | mIoU_core (sunshield, mirror, bus) |
| --- | --- |
| Three frozen seeds, mean (sd) | **0.373 (0.028)** |
| Appearance probe: per-pixel random forest on RGB, HSV and position, no spatial context | **0.250** |
| Shuffled-label run: B6 recipe, training labels permuted among frames (job 11607) | **0.138** (sunshield 0.41, every other class 0.00) |
| Null predictor (background everywhere) | 0.000 |

The G2-06 bar is 0.60. The baseline misses it, and the two shortcut checks say why that number
should not be improved on this data: a per-pixel forest with no spatial context recovers two thirds of the seeds' score (0.250 against 0.373, gap 0.123, per-frame paired gap 0.172), and its most important features are the pixel's image position (y 0.30, x 0.20), not its colour. The shuffled-label run reaches 0.138 with no image-to-label correspondence at all, entirely by predicting the sunshield where it usually sits (sunshield IoU 0.41, every other class 0.00). A third of the baseline's score is attainable from the capture's framing alone. That is a property of independently randomized poses around one target at similar standoff, which is why these results are development-only and a B3 family split remains required before any score is quoted as generalization.

## Method

- **Shortcut checks (G2-06.4).** The forest is trained on 1,500 object and 1,500 background pixels
  from each of 400 training frames and scored on a stride-4 grid upsampled nearest to the native
  label through the same confusion path as the U-Net. The shuffled-label view is a symlink dataset
  in which every training frame carries another training frame's label sidecars (permutation
  seeded, no fixed points, `permutation.json` sealed); validation and test are untouched and the
  trainer, plan and recipe are B6's.
- **Shared-error mask (G2-06.7).** Pixels the forest and all three seeds get wrong, cross-tabulated
  by label class against the seeds' consensus prediction; frames ranked by shared-error share of
  their object pixels for Yaimara's label adjudication.
- **Slices.** Per-frame mIoU_core averaged over seeds, binned on the generator's camera azimuth,
  elevation and distance; bins with n >= 20, flagged at a drop over 0.10 below the overall mean.
- **Atlas.** Ten worst frames per core class among frames with at least 1,000 labelled pixels of the
  class, and seed 1's most confident false-positive regions (softmax >= 0.9, area >= 2,000 px) keyed
  to frame id and pixel box.
- **Cross-version pairing.** The same checkpoints on identical poses rendered by scene v2, which
  separates label effects from render effects (pose identity verified on all 9,973 frames).

## The three findings

Each has the G2-06.8 shape: slice, observed drop, models affected, hypothesis, requested generator
change, acceptance test on the next capture, owner.

### 1. The v1.1 primary mirror is labelled as backplane structure (label defect)

- **Slice:** every frame in which the mirror is visible; 0.84% of all test pixels.
- **Observed:** v1.1 sidecars tag the mirror pixels `mirror_backplane_support` (family structure);
  the v2 rebuild tags the same pixels `primary_mirror_segment` (family mirror). This is the only
  material off-diagonal cell in the v1.1-to-v2 pixel label confusion (0.89% relabelled in total).
  Mirror IoU of 0.15 on v1.1 was scored against almost no true mirror pixels; on v2 the same models
  score mirror 0.00 and structure falls 0.79 to 0.14 because they call the mirror structure, as
  they were taught.
- **Models affected:** all three seeds; the MVP's mirror core class is unreliable.
- **Root cause (not established):** both v1.1 and v2 carry explicit `primary_mirror_segment`
  semantic layers. Yi-wei's inspection of the assets finds v1.1 selecting the `mirrorXX` meshes and
  v2 the distinct `mirrorXXb` meshes for all 18 primary segments; which binding the rendered labels
  followed, and why, needs Group 1 confirmation. The label-defect conclusion stands on the pixel
  evidence alone.
- **Requested change:** Group 1 confirms the v2 binding and records a v1.1 label erratum; the MVP
  data card notes that its models were trained with this label; Yi-wei's core-class decision is
  re-read with the mirror properly labelled.
- **Acceptance test:** on the next v2 capture, `primary_mirror_segment` pixels exceed
  `mirror_backplane_support` pixels in at least 95% of mirror-facing frames, and the scene changelog
  explains the structure-to-mirror cell.
- **Owner:** Group 1 scene owner (apmc5) with Yi-wei for the contract; Yaimara adjudicates.

### 2. Substantial position and appearance shortcut signal, which the v1.1 materials allow

- **Slice:** all poses; largest losses on v2 at azimuth (90, 135] (-0.41) and elevation (15, 45]
  (-0.27), the views with most of the observatory lit. On v1.1 itself the flagged bins are
  azimuth (-180, -135] at -0.14 and elevation (-45, -15] at -0.20.
- **Observed:** the appearance probe reaches **0.250** with no spatial context; the shared-error
  cross-tab is dominated by object pixels that every model calls background (mli 26%, sunshield 25%, bus 19%, solar array 9% of the 42.6 M shared-error pixels, 1.4% of all scored pixels). On identical poses rendered with v2's resolved
  materials, bus falls 0.34 to 0.06, mli 0.45 to 0.15 and sunshield 0.64 to 0.51 with under 1% of
  pixels relabelled. The atlas shows v1.1's observatory as uniformly bright grey-white and v2's with
  distinct gold, dark and textured surfaces.
- **Models affected:** all three seeds; the frozen checkpoints must not be used on v2 or on any
  render with resolved materials (the adapter says so in every observation).
- **Hypothesis:** v1.1's materials did not resolve as authored on the RT lane, so pixel appearance
  and image position carried the class and the models never needed shape or texture. The probe mixes
  colour and position features and there is no position-only or colour-only ablation, so the split
  between the two is not measured; "shortcut signal" is the claim, not a causal attribution to
  brightness.
- **Requested change:** none to the generator beyond landing v2. Group 2 retrains the three seeds on
  v2 once Crystal accepts a v2 split, reports v1.1-trained and v2-trained on matched poses, and
  retires v1.1 as a training source.
- **Acceptance test:** v2-trained seeds reach at least 0.38 mIoU_core on v2 test poses and the
  appearance probe's share of their score falls.
- **Owner:** Chloe (training), Crystal (split acceptance), Group 1 (material resolution).

### 3. v2 goes black below the sunshield plane; the same views are the weakest slice on v1.1

- **Slice:** camera elevation approximately -35 to -17 degrees, standoff about 104 m; on v1.1 the elevation (-45, -15] bin is the
  weakest slice across seeds (0.24 against 0.44 overall) and holds the ten worst sunshield frames, dim views that
  pass the content floor but render almost black.
- **Observed:** all 166 frames that fail the 0.5% content floor only in v2 lie in this band (overall
  mean elevation +3 degrees); on frames that pass, elevation (-45, -15] is the worst bin on both
  versions (v1.1 0.22, v2 0.06). 1.93% of the v2 campaign is lost against 0.27% of v1.1.
- **Models affected:** none directly (the frames are excluded); the dataset and every slice below
  the plane are affected.
- **Hypothesis:** from below, the camera sees the cold side; v2's less reflective materials drop it
  below the floor where v1.1's washed-out materials kept it above.
- **Requested change:** Group 1 decides between an exposure or fill-light rule for low-elevation
  views and a pose-sampler floor at elevation >= -15 degrees for nominal captures.
  The 0.5% RT content floor stays unchanged (Yi-wei, PR #163 review): the 193 failures form a
  structured low-elevation cluster, which is a capture, sampler or lighting issue, not validator
  noise, and relaxing the gate would hide it.
- **Acceptance test:** on a v2 recapture of the 166 poses, at least 95% pass the content floor, or
  the sampler emits no nominal pose below -15 degrees.
- **Owner:** Group 1 (lighting, pose sampler), Yi-wei (validator).

## Label adjudication hand-off (Yaimara)

`shared_error_candidates.csv` ranks the twenty test frames with the largest share of object pixels
that every model gets wrong, and `shared_error_xtab.csv` says what the label and the consensus call
them. Two patterns to adjudicate. First, the twenty top-ranked frames are dim views that pass the 0.5% content floor but render almost black (frames 8116, 4525, 8158, 3813 and 2566 lose over 53% of their object pixels to background in every model; the ten worst sunshield frames score 0.04 to 0.05 for the seeds while the position-driven forest still scores 0.37 to 0.48 on them). Whether these are valid labelled frames or belong with the content-floor exclusions is a data decision, not a model one. Second, seed 1's most confident bus false positives (softmax 0.97 to 0.99; 252 regions over 2,000 px; the largest at frames 5709, 8835, 2519 and 7860, image x 1000 to 1260, y 380 to 600) sit on dark box-like surfaces that the label calls mli: the bus under its MLI blanket. Whether blanket-covered bus is bus or mli is a label-definition question for the contract, and the answer changes two core-class scores.

## Group 3 hand-off (Gwen, Oct 9)

`benchmark/src/perception/observation_adapter.py` loads a frozen MVP checkpoint and turns one RGB
frame into a component observation (status, per-family area and confidence, pixel boxes, model
identity, timestamps) with the conventions of `observation_contract_v1` and the scope above attached
to every output. It never reads per-frame ground-truth labels or sidecars, and its import is
isolated from the training environment (`DATASET`, `SPLITS`, `B3_MANIFEST`). Unit tests pass on the
cpu partition. The pilot checkpoint
is seed 1; it is integration evidence, not an effectiveness claim.
