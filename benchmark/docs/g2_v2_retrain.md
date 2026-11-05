# G2-06 on scene v2: UNet retrain, per-class feedback, and a DeepLabV3-R50 control

Status: development evidence on Yi-wei's scene v2 10K working dataset (2026-10-05 run), the sealed D-chuang-010 split
table (`records/b6_split_10k_1080p_8470/splits.json`) and the B6 recipe. v2 is not an accepted release; nothing here
registers it. Record: `records/g2_v2_retrain_12556_12955/` (sha256 manifest). Roman outputs:
`roman_quarantine/records/c4_zero_shot_v2models_12612_13104/`.

## What was run

| run | recipe | jobs |
| --- | --- | --- |
| UNet, 3 seeds | B6 (30 epochs, 1920x1080, bf16, channels-last, batch 1, DATASET_SEED 50), MLflow off | 12472 (9 h limit at epoch 27-28) + 12556 (resume) |
| UNet, shuffled labels | same, seed 1, train labels permuted among train frames (`shuffle/permutation.json`) | 12613 |
| Shortcut probes on the UNet seeds | `d1_shortcut_probes` notebook, full mode | 12614, proof set `d1_shortcut_probes_full_e462bc` |
| DeepLabV3-ResNet50, 3 seeds | same recipe, `MODEL=deeplabv3_r50`, ImageNet ResNet-50 backbone (sha-pinned shared file), ASPP pooling BatchNorm replaced by GroupNorm for batch 1 | 12671 (ladder), 12687/12708/12737/12846/12955 (disk full, two preemptions, one admin cancel, 16 h limit; hourly checkpoints and `RESUME=1` carried every seed through) |
| Shortcut probes on the DeepLab seeds | same notebook, `MODEL=deeplabv3_r50`, shuffled-label reference is the UNet run | 13105, proof set `d1_shortcut_probes_full_dfd99d` |
| Roman v0.2 zero-shot (G2-25 / C4.1) | `roman_zero_shot.py` on the 460-frame capture, both model families | 12612, 12832, 13026, 13104 |

Checkpoints were scored through a shim package (`frozen/seed_k_checkpoint/unet_best.pt` symlinks beside the frozen MVP
contract and scoring profile), so the probes notebook and the Roman scorer ran unchanged apart from the `MODEL` knob.
The probes notebook labels every trainable model `unet_seedN` in `probe_models.csv`; for the DeepLab proof set read
that as `deeplab_seedN`.

## Findings

Test split, 1,480 frames, mIoU over the three core classes (sunshield, mirror, bus):

| model | seeds | mean (sd) | appearance probe | shuffled labels | null |
| --- | --- | --- | --- | --- | --- |
| UNet, v1.1 (sealed B6) | 0.354 / 0.398 / 0.366 | 0.373 (0.029) | 0.250 | 0.138 | 0 |
| UNet, v2 | 0.612 / 0.607 / 0.547 | 0.589 (0.036) | 0.499 | 0.125 | 0 |
| DeepLabV3-R50, v2 | 0.813 / 0.812 / 0.847 | 0.824 (0.020) | 0.499 | (UNet run) | 0 |

Per class (IoU, 3-seed mean; probe = per-pixel random forest on RGB, HSV and position, no spatial context):

| family | core | UNet v1.1 | UNet v2 | DeepLab v2 | v2 probe | UNet v2 verdict | DeepLab verdict |
| --- | --- | --- | --- | --- | --- | --- | --- |
| mirror | yes | 0.151 | 0.940 | 0.951 | 0.864 | shortcut | shortcut |
| sunshield | yes | 0.634 | 0.576 | 0.826 | 0.466 | framing | framing |
| bus | yes | 0.333 | 0.251 | 0.696 | 0.166 | learning | learning |
| structure | | 0.789 | 0.576 | 0.780 | 0.454 | shortcut | learning |
| mli | | 0.445 | 0.380 | 0.701 | 0.207 | learning | learning |
| solar_array | | 0.023 | 0.006 | 0.255 (sd 0.13) | 0.187 | absent | shortcut |
| antenna | | 0.003 | 0.044 | 0.072 | 0.000 | absent | learning |
| sensor | | 0.000 | 0.000 | 0.017 | 0.000 | absent | absent |

Verdicts (`per_class_feedback.py`): shortcut = probe recovers at least 2/3 of the model IoU; absent = model IoU below
0.05; framing = shuffled-label IoU above 0.10; learning = none of these.

1. **The v2 mirror is a label fix, not a learning result.** v1.1 tagged the primary mirror as structure (D-cseo-003);
   on v2 both model families score about 0.95 on it, and so does the appearance probe (0.86). The probe's own core
   score doubled from 0.25 to 0.50 for the same reason, so the UNet's v2 gain of 0.22 is mostly the mirror becoming
   trivially visible: the UNet beats colour-and-position by 0.09 on v2.
2. **Capacity, not data, limits the UNet on bus, structure, mli and solar array.** With the identical recipe, split and
   data, DeepLabV3-R50 lifts bus 0.25 to 0.70, mli 0.38 to 0.70, structure 0.58 to 0.78 and solar array 0.01 to 0.26,
   and its three seeds agree within 0.035 where the UNet's spread 0.06. The 0.60 bar is cleared by every DeepLab seed.
   The run confounds architecture with ImageNet pretraining; a random-init DeepLab seed separates them.
3. **Sunshield is still predicted by where it sits.** Shuffled labels alone reach 0.375 on it (0.414 on v1.1), and
   both families keep the framing verdict. Antenna and sensor are not learned by either model.
4. **Training is unstable at batch 1 with a flat learning rate, for both architectures.** Validation mIoU swings
   0.22 to 0.60 (UNet) and 0.22 to 0.85 (DeepLab) between consecutive epochs while the loss falls monotonically; two UNet
   seeds kept their epoch-3 checkpoint. Every reported number is the best-validation epoch of an oscillating curve.
5. **The same slices fail for both families, less deeply for DeepLab.** Flagged on both: azimuth bins around +-135 to
   180 deg and elevation -45 to -15 deg (the below-sunshield views of D1 finding 3). UNet 0.21-0.30 vs 0.59-0.60 overall
   in those bins; DeepLab 0.57-0.60 vs 0.82. Eleven of the twenty worst shared-error frames are common to both families.
6. **A stronger JWST model transfers worse to Roman.** Zero-shot mIoU over the common classes on the 460-frame Roman
   v0.2 capture: UNet v1.1 0.020, UNet v2 0.027 (0.015 / 0.040 / 0.026), DeepLab v2 0.005 / 0.003 / 0.006. Roman mirror
   IoU is 0.000 for all nine models; DeepLab sends 61% of Roman mirror pixels to background and 37% to "other JWST part",
   and 69% of Roman bus and structure pixels to "other JWST part". The appearance floor trained on Roman itself is 0.415.
   This closes the question left open in `c4_roman_transfer.md`: the adapter needs Roman-domain supervision or a
   representation that does not key on JWST appearance; better JWST models move it the wrong way.

## Recipe follow-ups (one knob per unit)

Six DeepLabV3-R50 seed-1 units, 30 epochs on the same data and split, each one knob away from the sealed control
(`records/g2_v2_retrain_12556_12955/deeplab/seed_1`). Jobs 13725 (three units at three workers on a shared card)
and 13875 (three units in sequence at one worker, the gate's best rung on a free card). Record
`records/g2_v2_recipe_13725_13875/` (units, probes, ladders, plans, launchers); Roman outputs
`roman_quarantine/records/c4_zero_shot_recipe_13821_14469/`. Knobs: `LR_SCHEDULE=cosine WARMUP_EPOCHS=1`,
`BACKBONE_WEIGHTS=random_init`, `CLASS_WEIGHTS=median_freq`, `AUG=flipcrop`.

| unit | test core | all | bus | solar array | antenna | sensor | mli | val sd, epochs 16-30 | probe gap | Roman common |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| control (flat LR) | 0.813 | 0.517 | 0.676 | 0.179 | 0.059 | 0.000 | 0.701 | oscillating | 0.326 | 0.0046 |
| cosine | 0.854 | 0.602 | 0.755 | 0.354 | 0.164 | 0.130 | 0.754 | 0.082 | 0.356 | 0.0023 |
| cosine + class weights | 0.841 | 0.618 | 0.738 | 0.390 | 0.243 | 0.218 | 0.738 | 0.015 | 0.343 | 0.0013 |
| cosine + flip/crop | 0.822 | 0.528 | 0.685 | 0.150 | 0.127 | 0.004 | 0.669 | 0.250 | 0.324 | 0.0114 |
| flip/crop | 0.788 | 0.495 | 0.627 | 0.142 | 0.073 | 0.009 | 0.599 | 0.190 | 0.290 | 0.0027 |
| class weights | 0.607 | 0.357 | 0.393 | 0.007 | 0.037 | 0.048 | 0.377 | 0.167 | 0.108 | 0.0133 |
| random init | 0.477 | 0.257 | 0.135 | 0.009 | 0.000 | 0.000 | 0.155 | 0.029 | -0.022 | 0.0199 |

Probe gap is the unit's core score minus the colour-and-position random forest (0.498 on every unit, same test
frames). Roman common is zero-shot mIoU over the five common classes on the 460-frame Roman v0.2 capture; the
Roman-trained appearance floor is 0.415.

7. **The cosine schedule lifts every class and, on seed 1, calms the curve.** Validation stays 0.78 to 0.86 over the
   last fifteen epochs once the decay starts (flat LR: 0.2 to 0.85); solar array doubles. The gain over the probe
   grows, so it is learning, not a shortcut. Seeds 2 and 3 (finding 12) show the calm curve was seed 1's luck.
8. **Class weights only work with the schedule.** Alone, median-frequency weights never settle (validation 0.07 to
   0.60 epoch to epoch) and lose on every class. With cosine they give the most stable seed-1 curve of the study (sd 0.015),
   the best all-class score (0.618), and the first non-trivial antenna (0.24) and sensor (0.22), for 0.013 of core.
   This is the adopted recipe (D-cseo-007); its three-seed check is finding 12.
9. **ImageNet pretraining is most of the architecture gain.** The random-init backbone lands at the probe's score
   (gap -0.02): the UNet-to-DeepLab jump in finding 2 is the pretrained features, not the network shape.
10. **Flips and crops hurt, with or without the schedule**, and bring the oscillation back (sd 0.19 and 0.25). The
    shuffled-label run was not retrained with augmentation, so whether flips and crops move the sunshield framing
    score is untested; what is measured is that they lower every class. Augmentation is off the list for this data.
11. **Roman keeps moving the wrong way.** The two best JWST recipes are the two worst on Roman (0.0023, 0.0013);
    the random-init model is the least bad (0.020). Every unit is two orders below the Roman floor, and the same
    three pose slices are flagged for every unit. Nothing trained on JWST alone will close C4.1.

## Three-seed check of the adopted recipe (job 15195)

Seeds 2 and 3 of cosine + class weights, same data, split and 30 epochs as seed 1; the two-slice sequential plan
(`plan_required.json`, ladder re-measured 2026-10-14 on a shared card: 0.2216 / 0.213 / 0.2155 units per hour at
1 / 2 / 3 workers). Sealed with the data-size curve below as `records/g2_v2_required_15195/`.

| seed | test core | all | mirror | structure | sunshield | bus | solar array | antenna | sensor | mli | val min after epoch 10 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1 (sealed) | 0.841 | 0.618 | 0.949 | 0.830 | 0.837 | 0.738 | 0.390 | 0.243 | 0.218 | 0.738 | 0.78 |
| 2 | 0.806 | 0.531 | 0.968 | 0.838 | 0.763 | 0.686 | 0.064 | 0.106 | 0.157 | 0.664 | 0.21 |
| 3 | 0.801 | 0.474 | 0.963 | 0.815 | 0.785 | 0.655 | 0.095 | 0.104 | 0.135 | 0.238 | 0.23 |
| mean (sd) | 0.816 (0.022) | 0.541 (0.073) | 0.960 (0.010) | 0.827 (0.012) | 0.795 (0.038) | 0.693 (0.042) | 0.183 (0.180) | 0.151 (0.080) | 0.170 (0.043) | 0.547 (0.270) | |

12. **The core floor holds on every seed; the stability claim does not.** All three seeds clear 0.60 core (mean
    0.816, sd 0.022, inside the control's 0.035). Seeds 2 and 3 oscillate as the control did (validation 0.21 and
    0.23 after epoch 10, recovering to 0.75 to 0.81 by epoch 30), so the cosine + class-weight recipe does not fix
    the batch-1 oscillation; seed 1 was the calm draw. Reported numbers remain best-validation epochs.
13. **The parts classes are seed-fragile in two different ways.** Solar array is missed, not confused: precision
    0.90 with recall 0.06 to 0.10 on seeds 2 and 3 (0.44 recall on seed 1). Antenna and sensor sit at 0.10 to 0.16.
    These are the three pixel-starved classes of the coverage report (median 395, 122 and 3,609 test pixels), so
    whether a seed learns them is close to chance. MLI collapses on seed 3 only (0.238, precision 0.26 at recall
    0.77): that seed paints MLI over other surfaces, a confusion worth a mask audit of MLI against bus and structure.
14. **Three seeds change the recipe verdict from "fixed" to "best available".** Cosine + class weights stays the
    reference (every seed above the floor, best mean all-class of anything measured), but the per-class numbers in
    the recipe table are the upper end of the seed spread, and the small-class gains in finding 8 are not reliable
    without more pixels and views for those classes. The data-size curve (TRAIN_FRACTION 0.5 and 0.25, seeds 1 to 3)
    follows in the same chain.

## Data-size curve on the adopted recipe (G2-22, job 15195)

`TRAIN_FRACTION` keeps a nested, deterministic subset of the train split (sha256 of the dataset seed and frame id,
so the quarter sits inside the half); validation and test are untouched; 30 epochs at every size, so a smaller set
also means fewer optimizer updates. Test core / all-class mIoU:

| seed | full (7,038 frames) | half (3,519) | quarter (1,763) |
| --- | --- | --- | --- |
| 1 | 0.841 / 0.618 | 0.837 / 0.631 | 0.845 / 0.624 |
| 2 | 0.806 / 0.531 | 0.840 / 0.617 | 0.799 / 0.587 |
| 3 | 0.801 / 0.474 | 0.833 / 0.616 | 0.762 / 0.548 |
| mean (sd) | 0.816 (0.022) / 0.541 (0.073) | 0.837 (0.003) / 0.621 (0.008) | 0.802 (0.042) / 0.586 (0.038) |

15. **The curve is flat in frame count.** Three seeds: half the frames scores the same as all of them (core 0.837 vs 0.816, all-class 0.621 vs 0.541), and a quarter costs about 0.01 core on the mean with one seed (3) dropping to 0.762, still above the floor. Solar array, antenna and sensor land in the same band at every size. The spread across seeds at a fixed size (up to 0.08 core, 0.14 all-class) exceeds any change with size between half and full. Under the plateau rule this is a recorded data diagnosis: the model has learned what this distribution offers by roughly 2,000 to 3,500 frames, and rendering more frames of the same views under the same lighting will not move it. The frames that will are the ones the diagnostics below ask for. For the v1.0 budget this means the perception floor is covered by a small fraction of the planned 200 GB; spend the rest on coverage, not count. Sealed: `records/g2_v2_required_15195/`.

## Data diagnostics handed to the generator owners

`benchmark/notebooks/g2_v2_coverage_report.py` (executed proof `records/g2_v2_coverage_report_14891/`) reads the
v2 frames, the sealed split and the adopted-recipe probes and trains nothing. Findings: no frame has randomized
lights or materials; antenna and sensor never exceed about 1k pixels and never reach 0.5 IoU in any size bin, solar
array first does at 1k to 4k pixels; the rear-low view bins (elevation -40 to -20 deg, |azimuth| above 135 deg) hold
12 to 18 train frames against a uniform 98 and every class collapses there on test. The rendering request
(`rendering_request.md` in the record) goes to Arturo (C1, D8), the size bins and the MLI / antenna / solar-array
label leads to Yaimara (C3, G2-19), the exposure validity mask to Chi Chun (B2), the strata to Yi-wei (E1).

## Tier 1 UNet on the adopted recipe (D1, job 17717)

The from-scratch UNet re-run with the adopted recipe (cosine + 1 warm-up epoch + median-frequency class weights,
30 epochs, batch 1, three seeds, same v2 frames and D-chuang-010 split as the DeepLab seeds; sealed
`records/g2_v2_unet_recipe_17717/`). The earlier UNet numbers (0.612 / 0.607 / 0.547) were the flat-LR B6 recipe.

| seed | test core | 95% CI | all | sunshield | mirror | bus | structure | mli | solar array | antenna | sensor | best val |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | 0.600 | 0.590–0.610 | 0.341 | 0.606 | 0.943 | 0.252 | 0.552 | 0.358 | 0.007 | 0.007 | 0.003 | 0.598 |
| 2 | 0.629 | 0.619–0.639 | 0.388 | 0.616 | 0.964 | 0.308 | 0.687 | 0.454 | 0.024 | 0.048 | 0.007 | 0.626 |
| 3 | 0.637 | 0.626–0.647 | 0.394 | 0.615 | 0.967 | 0.328 | 0.692 | 0.458 | 0.018 | 0.071 | 0.006 | 0.634 |
| mean (sd) | 0.622 (0.019) | | 0.374 (0.029) | 0.612 | 0.958 | 0.296 | 0.644 | 0.423 | 0.016 | 0.042 | 0.005 | |
| flat LR (sealed B6 recipe) | 0.589 (0.036) | | | 0.576 | 0.94 | 0.251 | 0.576 | 0.38 | 0.006 | 0.044 | 0.000 | |

16. The Tier 1 floor is met on the adopted recipe: every seed's point estimate is at or above 0.60 and the mean is
    0.622 (sd 0.019). Seed 1 sits on the line (0.600, interval 0.590 to 0.610), so the claim is "met, narrowly",
    not "cleared". The recipe adds 0.033 core over the flat-LR UNet, mostly structure (+0.07) and bus (+0.05).
17. The UNet still does not see the parts classes (solar array, antenna, sensor all under 0.08) and bus stays at 0.30
    against DeepLab's 0.69, so the Tier 1 vs Tier 2 gap (0.622 vs 0.816 core, 0.374 vs 0.541 all) is the UNet's
    capacity, and it is the same unlit hot-side components that both tiers miss. Tier 1 and Tier 2 remain separate
    claims per the alignment; the paired per-frame interval is still to be computed.
18. Validation oscillates on the UNet too (0.11 to 0.63 at epoch 30 across seeds while the loss is flat at 0.140),
    so reported scores are best-validation epochs of an unstable curve, as for DeepLab.

## E2: Group 3 package and adapter switch (D-cseo-010)

The three DeepLab seeds of the adopted recipe are packaged for the Group 3 inference adapter as
`records/g2_v2_deeplab_package_20261015/` (release id `scene_v2_deeplab_20261015`, 21 files, sealed). The
package follows the scene-v1 MVP layout: `release.json` with SHA-256 pins for the three checkpoints, their
metrics and throughput records, the scoring profile, semantic contract, class alias map, dataset schema, split
file, and the trainer and scorer at the training commit; `frozen/seed_<k>_checkpoint/`; a `dataset` link to the
shared v2 candidate delivery; `model_card.md`; `MANIFEST.sha256`. The repository mirrors `release.json`,
`scoring.json` and `model_card.md` under `benchmark/releases/scene_v2_deeplab/`, and
`benchmark/src/perception/package_v2_model.py` rebuilds the package from the sealed records (it refuses seeds
that disagree on dataset, split or class-table fingerprints, and any private path in `release.json`).

`observation_adapter.py` now reads `model` from the package's `release.json` (`unet` by default, so the v1 MVP
package loads unchanged) and refuses a checkpoint whose SHA-256 does not match its pin. DeepLab is built with
`weights="random_init"` at inference, so Group 3 needs no backbone file; the checkpoint carries the whole
network. Observations gain a `model` key, `model_id` reads `g2-06-deeplabv3-r50-group2-rt-seed<k>`, and the
package's `scope_card` replaces the v1 scope block. Seed 1 is recommended (highest best-validation core
mIoU 0.844; test never selected). 13 adapter tests pass on the cpu partition, including a throwaway
random-weight DeepLab package (switch, pin mismatch, unknown model) and the sealed package on a real v2
frame; the CLI on frame 3509 returns `valid` in 4.7 s on CPU.

### Paired Tier 1 vs Tier 2 interval (job 18789)

`paired_tier_interval.py` rescored the six checkpoints (three UNet seeds from `records/g2_v2_unet_recipe_17717`, three
DeepLab seeds from the package) on the 1,480 test frames through the trainer's own loader and `evaluate()`, reproducing
every sealed headline to four decimals, and bootstrapped the frames in pairs: one resample per draw shared by all six
models (2,000 draws). Sealed `records/g2_v2_paired_tiers_18789/` (per-frame TP/FP/FN per class kept for reuse).

| pair | core: tier 2 - tier 1 | 95% interval | all: tier 2 - tier 1 | 95% interval |
| --- | --- | --- | --- | --- |
| seed 1 | +0.241 | +0.233 to +0.248 | +0.277 | +0.270 to +0.283 |
| seed 2 | +0.177 | +0.170 to +0.183 | +0.143 | +0.138 to +0.147 |
| seed 3 | +0.163 | +0.156 to +0.170 | +0.078 | +0.073 to +0.083 |
| seed mean | +0.194 | +0.186 to +0.200 | +0.166 | +0.161 to +0.171 |

19. The Tier 2 gap is large, certain and seed-dependent: +0.19 core on the seed mean with an interval seven hundredths
    wide, positive in every draw, and ranging from +0.16 to +0.24 across matched seeds (the UNet's seed spread is small,
    DeepLab's is not). Frame sampling is not what limits the comparison; seed draws are. The two tiers remain separate
    claims; this number says how far apart they sit on identical frames.

### Held-out renderer: the same six checkpoints on the PT counterpart frames (job 18795)

Both tiers were trained on RT frames only. The PT (PathTracing) counterpart of every test frame shares geometry and
camera, so scoring it with `RENDERER=pt` through the same script is a held-out-renderer test and the benchmark-data
version of Plan B's RT-PT gap. Sealed `records/g2_v2_paired_tiers_pt_18795/`.

| model | RT core | PT core | change | RT all | PT all | change |
| --- | --- | --- | --- | --- | --- | --- |
| UNet seed 1 | 0.600 | 0.564 | -0.037 | 0.341 | 0.345 | +0.004 |
| UNet seed 2 | 0.629 | 0.597 | -0.032 | 0.388 | 0.372 | -0.016 |
| UNet seed 3 | 0.638 | 0.591 | -0.047 | 0.395 | 0.342 | -0.053 |
| DeepLab seed 1 | 0.841 | 0.733 | -0.108 | 0.618 | 0.457 | -0.161 |
| DeepLab seed 2 | 0.805 | 0.666 | -0.139 | 0.531 | 0.390 | -0.141 |
| DeepLab seed 3 | 0.801 | 0.668 | -0.133 | 0.474 | 0.347 | -0.127 |

Paired Tier 2 minus Tier 1 on PT: +0.105 core (0.101 to 0.109) and +0.045 all-class (0.042 to 0.047) on the seed mean,
down from +0.194 and +0.166 on RT.

20. The renderer change costs DeepLab three to four times what it costs the UNet (core -0.11 to -0.14 against -0.03 to
    -0.05), and the Tier 2 lead halves on PT. The losses are concentrated in structure (0.83 to 0.67 on DeepLab seed 1),
    bus (0.74 to 0.46) and mli (0.74 to 0.54); mirror, sunshield and background hold. The pretrained encoder has learnt
    RT-specific appearance of the metallic and blanket surfaces, which is exactly what Plan B's RT/PT comparison will
    probe on flight frames. Two consequences: the delivered checkpoint should be scored on both renderers in every
    handoff record, and training on paired RT+PT frames (or PT-only) is the obvious next experiment if Group 3's flight
    captures are path-traced. The UNet's solar-array IoU rising from 0.01 to 0.31 on PT (seeds 1 and 2) is a lighting
    effect, not learning: PT lights the array where RT does not.

### E2 loading walkthrough in Group 3's environment (record `g2_e2_walkthrough_20261022`)

The sealed package loads in Group 3's project environment without any change on either side. The adapter CLI was
run on the same Option B RT frame (flight 5949, step 5000) with Group 2's `jwst-base` interpreter (Python 3.11,
torch 2.12) and with Group 3's `/data/shared/env/IsaacLab/env_isaaclab` interpreter (Python 3.12, torch 2.10),
CPU only, package pin enforced. Both return `status: valid` with `model_id g2-06-deeplabv3-r50-group2-rt-seed1`;
the two observations differ only in timestamps and `inference_ms`, and the two family masks are pixel-identical.
About 15 s per frame on CPU including model load. The one-line command is in the record's `COMMAND.txt`.

This closes the E2 open item. What it does not do: feed the flight loop. Group 3's receiving contract
(`group2-perception-state-v1`, U3) expects target-relative pose and velocity, which a segmentation model does not
produce, and Group 3 has confirmed (2026-10-22) that pose estimation is their Option A work. The package is
available to them for the component-recognition and inspection-progress channel of the replay, where their report
used 65-view U-Nets.

## Next runs (in order)

1. Promote the three-seed table (`records/g2_v2_required_15195/`) to the G2-06 reference once Crystal accepts a v2
   split.
2. Re-run the paired interval (RT and PT) when the lighting-fixed frames arrive, to see whether the gap closes with the data.
3. One DeepLab seed trained on paired RT+PT frames, scored on both renderers, to see whether the renderer gap is a training-data choice.
4. Re-run the coverage notebook and one seed of the adopted recipe on the first v0.2 shards that add rear-low views,
   closer standoffs or lighting variation, to measure whether the requested frames move the small classes.
5. Roman-domain supervision for C4.1 (a small labelled Roman set or a representation that does not key on JWST
   appearance), since no JWST-only recipe moved the zero-shot score the right way.
6. A third architecture only to vary a specific bias (e.g. a transformer encoder for thin antenna and truss parts).

## Open items

- The recipe units other than cosine + class weights are single seeds; differences under 0.02 core are within the
  control's seed spread (0.035). The adopted recipe now has three seeds (finding 12).

- v2 remains a working dataset; the frozen v2 split and the data card are Group 1 / Crystal decisions.
- MLflow returned 401 for this member throughout; runs are recorded on disk only.
- The DeepLab plan (`plan_deeplab.json`) was re-based on the two-worker ladder rung after the gate refused a contended
  single-worker re-measurement; the control ran seeds 2 and 3 concurrently on four slices.
