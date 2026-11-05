# D1 Cross-Version Evaluation: Scene v1.1 Against v2

Chloe Seo · Group 2 (Benchmark) · CPA D1, G2-06.7 and G2-06.8 (error analysis feeding generator
requests) · 2026-10-06

## Status

Development evidence, no training. The three frozen B6 checkpoints of the scene-v1 development
MVP (D-chuang-011) scored the same 1,456 test poses rendered by scene v1.1 (job 8470) and by
Group 1's v2 rebuild (Yi-wei's v2 10K, jobs 10842, 11019, 11173). Pose identity was verified on
all 9,973 frames before anything was compared. Three findings with acceptance tests follow; the
first is a **label defect in v1.1** that changes how the B6 mirror result should be read.

Scope: the sealed frame-level split (D-chuang-010), within one scene configuration. The v2 10K
is a working dataset with a failed nominal report, not an accepted release; nothing here
registers it. G2-06 is not closed by this guide. The D1 error analysis, with the shortcut probes that
say why the baseline scores as it does, is [`error_analysis.md`](error_analysis.md).

## Evidence

Executed proof set:
[`notebooks/d1_cross_version_eval_full_f3b143/`](notebooks/d1_cross_version_eval_full_f3b143/)
(job 11567). Tables, figures, the v2 nominal report and the pipeline are sealed under
`/data/groups/benchmark/records/d1_cross_version_eval_11567/` with a sha256 manifest. Source
`benchmark/notebooks/d1_cross_version_eval.py`, run by
`benchmark/sbatch/d1_cross_version_eval.sbatch`; checkpoints and alias map from the MVP package,
scorer and loader from the trainer.

| Measure | v1.1 (job 8470) | v2 (Yi-wei's v2 10K) |
| --- | --- | --- |
| Camera identical, all frames | 9,973 / 9,973 | same |
| Content-floor failures (RT RGB below 0.5%) | 27 | 193, a strict superset: **166 new** |
| Class names unresolved by the alias map | none | none |
| Pixels labelled differently between versions | | **0.89%** of all test pixels; 0.84% is `structure -> mirror` |
| Test mIoU_core, mean of 3 frozen seeds | **0.379** | **0.189** |
| Pooled difference over seeds | | **-0.19** [-0.21, -0.17] |
| Per-frame difference | | 447 of 1,456 frames drop by more than 0.30; 1 frame improves |
| Per-class IoU (mean over seeds) | structure 0.79, sunshield 0.64, mli 0.45, bus 0.34, mirror 0.15 | structure 0.14, sunshield 0.51, mli 0.15, bus 0.06, mirror 0.00 |

mIoU_core averages bus, mirror and sunshield; structure and mli are reported because they carry
the two largest drops. Scoring is fp32 at native resolution on the paired test frames (1,456 of
the 1,480 sealed test frames; the 24 excluded fail the content floor in either version).

## Findings

### F1. v1.1 labels the primary mirror as backplane structure (label defect)

- **Slice:** every frame in which the primary mirror is visible; 0.84% of all test pixels.
- **Observed:** in v1.1 sidecars the mirror pixels carry `mirror_backplane_support`, which the
  v1 contract maps to `structure`; `primary_mirror_segment` covers about 0.03% of pixels. In v2
  the same pixels carry `primary_mirror_segment` (`mirror`). The pixel-level label confusion
  between versions is otherwise near-diagonal (`label_identity_confusion.csv`).
- **Models affected:** all three B6 seeds. Their v1.1 mirror IoU of 0.15 was scored against
  almost no true mirror pixels, and on v2 they predict `structure` where the label now says
  `mirror`, so mirror IoU is 0.00 and structure IoU falls from 0.79 to 0.14. B6's "mirror is
  0.12% of object pixels" was this defect, not a small-object property of the scene.
- **Root cause (not established):** both v1.1 and v2 carry explicit `primary_mirror_segment`
  semantic layers. Yi-wei's inspection of the assets finds v1.1 selecting the `mirrorXX` meshes and
  v2 the distinct `mirrorXXb` meshes for all 18 primary segments; which binding the rendered labels
  followed, and why, needs Group 1 confirmation. The label-defect conclusion stands on the pixel
  evidence alone.
- **Requested change:** Group 1 to confirm the v2 binding is the intended one and record a v1.1
  label erratum; the MVP data card should carry a note that its models were trained with this
  label; Yi-wei's core-class decision (mirror stays core) should be re-read with the mirror now
  properly labelled rather than near-absent.
- **Acceptance test (on the next v2 capture):** on frames where the mirror faces the camera,
  `primary_mirror_segment` pixels exceed `mirror_backplane_support` pixels in at least 95% of
  frames, and the `structure -> mirror` cell of the v1.1-to-v2 label confusion is explained in
  the scene changelog.
- **Owner:** Group 1 scene owner (apmc5) with Yi-wei for the contract; Yaimara adjudicates
  labels.

### F2. The v1.1 renders are near-white; models trained on them do not transfer to real materials

- **Slice:** all poses; largest in azimuth (90, 135] (drop -0.41) and elevation (15, 45]
  (-0.27), the views with most of the observatory lit.
- **Observed:** with under 1% of pixels relabelled, the remaining drops are render effects:
  bus -0.28, mli -0.30, sunshield -0.13 and most of structure. In the atlas the v1.1 observatory
  is uniformly bright grey-white; v2 shows the gold mirror, dark bus and MLI tones and a
  textured sunshield. v1.1-trained models lean on appearance and position cues rather than shape,
  and v2 changes the appearance cue.
- **Models affected:** all three B6 seeds; the frozen MVP checkpoints should not be used on v2
  renders or on anything rendered with resolved materials.
- **Hypothesis:** v1.1's materials did not resolve as authored on the RT lane, so every surface
  rendered near-white; v2's do. Group 1 owns the cause.
- **Requested change:** none to the generator beyond landing v2. For Group 2: retrain the three
  seeds on v2 once Crystal accepts a v2 split (D1 ablation), report v1.1-trained and v2-trained
  on matched poses, and retire v1.1 as the training source for anything downstream.
- **Acceptance test:** v2-trained seeds reach at least the v1.1 mIoU_core (0.38) on v2 test
  poses; expected to exceed it given the restored contrast.
- **Owner:** Chloe (training), Crystal (split acceptance).

### F3. v2 goes black below the sunshield plane

- **Slice:** camera elevation approximately -35 to -17 degrees, standoff about 104 m: all 166 frames that fail
  the content floor only in v2 lie there (overall mean elevation is +3 degrees).
- **Observed:** on identical poses the v1.1 RT frame passes the 0.5% non-black floor and the v2
  frame does not; the few lit pixels are specular glints. Elevation (-45, -15] is also the worst
  slice for both versions among the frames that do pass (v1.1 0.22, v2 0.06).
- **Models affected:** none directly; these frames are excluded from training and scoring.
  The effect is on the dataset: 1.93% of the campaign is lost, seven times v1.1's loss.
- **Hypothesis:** from below the sunshield the camera sees the cold side; v2's less reflective
  materials drop it below the floor where v1.1's washed-out materials kept it above.
- **Requested change:** Group 1 to decide between an exposure or fill-light rule for
  low-elevation views and a pose-sampler floor at elevation >= -15 degrees for nominal captures.
  The 0.5% content floor stays unchanged: the failures form a structured low-elevation cluster, not
  validator noise (Yi-wei, PR #163 review).
- **Acceptance test:** on a v2 recapture of the 166 poses, at least 95% pass the content floor,
  or the sampler emits no nominal pose below -15 degrees elevation.
- **Owner:** Group 1 (scene lighting, pose sampler), Yi-wei (validator).

## Slices

All eight azimuth bins, all three elevation bins and all four distance bins (n >= 139) are
flagged for the v2 minus v1.1 drop; the drop is everywhere, so the slice table's use here is the
ranking: azimuth (90, 135] -0.41 and (45, 90] -0.32 lose most, elevation (-45, -15] is the weak
slice in both versions. Distance has no effect (-0.23 to -0.25 in every quartile).

## Rerun

```bash
jwst-nb build benchmark/notebooks/d1_cross_version_eval.py
D1_REPO=$PWD sbatch -p interactive --gres=shard:2 -c 10 --mem=32G -t 1:00:00 \
  benchmark/sbatch/d1_cross_version_eval.sbatch benchmark/notebooks/d1_cross_version_eval.ipynb <attempt_root> full
```
Inputs default to the job-8470 dataset, Yi-wei's v2 10K working path, the sealed D-chuang-010
split and the MVP checkpoints; override with `D1_V1_DATASET`, `D1_V2_DATASET`, `D1_SPLITS`,
`D1_MVP`. Test mode scores 48 frames and is not evidence. Full mode takes about 9 minutes on two
slices.
