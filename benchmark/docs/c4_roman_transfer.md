# C4.1 Roman Zero-Shot Transfer: Protocol and Quarantine

Chloe Seo · Group 2 (Benchmark) · G2-25 / CPA C4 · 2026-10-06 · reviewer Yi-wei Liu

## Status

**C4.1 has a zero-shot transfer result.** The 460-frame Roman v0.2 capture (nominal pose family of
360 frames plus an aperture-facing family of 100, rendered 2026-10-08 under the `roman_quarantine`
group from Yi-wei's pilot recipe) meets every capture requirement below, and the three frozen JWST
MVP seeds score **0.020 mIoU_common (sd 0.005)** on it against a Roman-internal appearance-probe
floor of 0.415 and a null floor of 0. The result section below has the numbers; the record is
`/data/groups/roman_quarantine/records/c4_zero_shot_capture_12437/`. The 16-frame pilot smoke
(job 12394) is kept as the integration record. What remains for G2-25 is the paired-uncertainty
and native-model work of the later milestones, not this zero-shot measurement.

## What G2-25 requires (acceptance bar, verbatim in substance)

- Zero Roman images or episodes in JWST training or checkpoint selection.
- No unjustified JWST-specific labels or dimensions imposed on Roman.
- Native and transfer results reported separately; unsupported classes explicit.
- Transfer improvement is an empirical outcome, never assumed from target complexity.

## Quarantine, enforced in the loader

`perception_baseline.py` decides Roman identity per frame, provenance first: the factory writes
`dataset_contract.scene_version` and `source_scene` into every `frame_NNNN.json`, and a value naming
a Roman scene marks the frame Roman whatever its labels say. Label names are the safeguard for
frames without provenance: a sidecar carrying a class name that occurs only in the Roman contract
(`roman_only_label_names` in
[`../interface/roman_jwst_common_classes_v1.json`](../interface/roman_jwst_common_classes_v1.json))
marks the frame Roman too. A Roman capture must therefore emit the provenance block; the 16-frame
pilot's sidecars are the first thing to check once the quarantine copy exists.

| Situation | Behaviour |
| --- | --- |
| Roman names found, `ROMAN_ROLE` unset | `SystemExit` before any frame is used |
| Roman names found, `ROMAN_ROLE=quarantine` | every frame indexed as `test`; `main()` refuses to train and writes no checkpoint |
| Roman and JWST frames mixed in one dataset | refused under every role: contamination, not a capture |
| No Roman names (JWST data) | unchanged |

`benchmark/tests/test_roman_quarantine.py` covers refusal by provenance with only shared labels,
refusal by label names under JWST provenance, the mixed-dataset refusal, the hold-out under the role,
untouched JWST data, and the map's consistency with both contracts. The Roman capture itself should also be stored outside every JWST dataset root,
under a path and Unix group that the JWST training sbatch cannot read (Yi-wei: `roman_quarantine`
role on the capture).

## Common-class map

Both contracts carry a `group2_mask` family per class. Transfer scoring maps a JWST prediction and a
Roman label into one common id space:

| Common class | JWST families | Roman classes |
| --- | --- | --- |
| mirror | mirror | primary_mirror |
| structure | structure | optical_barrel, support_truss, unclassified_structure |
| bus | bus | spacecraft_bus |
| antenna | antenna | high_gain_antenna |
| solar_array | solar_array | solar_array_sunshield (family spelled `solar` in the Roman contract) |
| other_jwst_family | sunshield, mli, sensor, inspector | none: a JWST prediction here is a miss |
| unsupported (ignored) | none | instrument_module |

Two decisions the map makes explicit rather than silently: Roman's panels double as its sunshield,
and JWST's sunshield has no Roman counterpart, so sunshield is unsupported on Roman rather than
folded into the panels; Roman's instrument module is not JWST's ISIM enclosure (which the JWST
contract folds into bus), so it is unsupported rather than mapped. Both are Yi-wei's to confirm.

## Scoring protocol (C4.1, zero-shot)

1. **Inputs.** The three frozen MVP checkpoints (D-chuang-011, seeds 1 to 3, scorer fp32 at native
   resolution), the Roman capture indexed under `ROMAN_ROLE=quarantine`. The scorer
   (`benchmark/src/perception/roman_zero_shot.py`) imports the trainer with the MVP's frozen JWST
   contract as the model's class table and decodes the Roman labels from their own
   `segmentation_classes_NNNN.json` sidecars (RGBA keys: `BACKGROUND` is transparent black,
   `UNLABELLED` opaque black), so no contract is swapped under either side. It first runs the loader
   without the role in a subprocess and records the refusal (`guard_selfcheck.json`).
2. **Mapping.** Predictions (JWST family ids) and labels (Roman family ids) are both remapped to
   common ids by the JSON map; Roman `instrument` pixels are masked out of the confusion and their
   share reported.
3. **Metrics.** Per common class IoU and the mean over the five scored common classes;
   the `unclassified_structure` pixel share is reported separately beside the structure score,
   since it is a residual bucket of materials without component identity
   (`mIoU_common`), per seed, with mean and sample sd over seeds and a percentile bootstrap over
   frames (the MVP scoring profile's settings; the bootstrap lands with the full capture, 16 frames
   are too few). Three floors go through the same confusion path: the null predictor, the majority
   common class, and a Roman-internal appearance probe (D1's per-pixel random forest on colour and
   position, leave-one-frame-out, nothing retained), so transfer is read against what colour and
   position alone recover on Roman.
4. **Reporting.** Transfer results on Roman are a separate table from JWST-native results; they
   are never combined into one number. The JWST test score of the same checkpoints (0.379
   mIoU_core on v1.1) is quoted beside the Roman transfer score with the class-set difference stated.
5. **Slices.** The Roman capture's camera knobs (azimuth, elevation, distance) with the D1 slice
   rule (n >= 20, drop > 0.10 flagged).
6. **What is not claimed.** No Roman-trained (native) model exists; C4.1 says what JWST-trained
   models recognise on Roman and nothing about what a Roman-trained model would. The D1 finding
   that the v1.1-trained models segment by brightness and silhouette predicts poor transfer; that
   prediction is written down here before any Roman score is seen.

## Zero-shot transfer result on the 460-frame capture (job 12437)

Capture: `/data/groups/roman_quarantine/roman_v02_capture/` (`nominal360/`, `aperture100/`, merged
scoring view `dataset_view/` with aperture frames renumbered 1000 to 1099). Both families are
Yi-wei's pilot bundle with the paths moved, seeds 51 and 52, and for the aperture family azimuth
135 to 195 degrees, elevation -15 to 30, distance scale 1.5 to 3.0 (`PROVENANCE.md` in each). Render
jobs 12396 and 12397 (interactive partition, 2 lanes x 3 shards, 44 and 17 min), finalize 12398 and
12399: nominal validation passes on both; the JWST schema step fails as it must (`scene_version`
is a constant `jwst_inspect_scene_v1_1` in that schema) and both families pass the Roman schema
`synthetic_schema_v2_roman_v0_2.json` with zero failures (`schema_validation_roman.json`).
Scorer run 12437 on the cpu partition, fp32 at 1920x1080, guard self-check refusal recorded,
460 of 460 frames indexed as test.

| Scored on 460 Roman frames, five common classes | mIoU_common | 95% bootstrap over frames |
| --- | --- | --- |
| Frozen JWST seed 1 | 0.026 | 0.024 to 0.028 |
| Frozen JWST seed 2 | 0.019 | 0.017 to 0.021 |
| Frozen JWST seed 3 | 0.017 | 0.014 to 0.019 |
| Three seeds, mean (sd) | **0.020 (0.005)** | |
| Appearance probe, Roman-internal, 10-fold by frame | 0.415 | solar_array 0.83, structure 0.43, bus 0.37, antenna 0.28, mirror 0.16 |
| Null predictor and majority common class (background) | 0.000 | |

The same checkpoints score 0.379 mIoU_core on their own JWST v1.1 test split (sunshield, mirror,
bus; D1, PR #163). The two numbers are on different class sets and are never combined.

- **Per class (seed 1, pixel-level):** 99.3% of Roman mirror pixels are predicted background;
  88.7% of solar-array pixels are predicted JWST-only families (sunshield or mli, scored as
  `other_jwst_family`); bus pixels go 47% background, 22% structure, 29% JWST-only, 0.8% bus;
  antenna pixels go 55% JWST-only, 35% structure, 0% antenna. No scored class exceeds IoU 0.14
  for any seed.
- **Per family:** nominal 0.029 / 0.022 / 0.022, aperture 0.015 / 0.010 / 0.004 (seeds 1 to 3).
  The aperture family, where the mirror is large (median 15,700 px in the 58 frames that carry
  it), scores lower, not higher: the models have no mirror concept that transfers.
- **Slices:** every azimuth, elevation and distance bin has n >= 25 and none is flagged under
  the D1 rule; the per-frame score is between 0.009 and 0.047 in every bin. The failure is
  uniform over pose, not a bad-view effect.
- **Coverage and shares:** frames with >= 1,000 labelled px: mirror 89, antenna 261,
  optical_barrel 452, bus 460, solar array 460. Pixel shares: background 72.9%, solar array
  11.1%, bus 7.4%, barrel 6.6%, antenna 1.2%, truss 0.5%, mirror 0.33%; unclassified_structure
  0.03% (reported separately), instrument_module 0.004% (masked).
- **Reading.** The frozen v1.1-trained JWST models carry JWST's bright-sunshield prior onto
  Roman's panels and call everything else background or backplane structure, at softmax
  confidence near 0.99. The appearance probe shows the Roman frames themselves are separable
  from colour and position alone (0.415), so the gap is the models, not the capture. The
  prediction written in this guide before any Roman score was seen is confirmed:
  development-only JWST checkpoints do not transfer zero-shot, and G2-25's transfer claim, if
  any, must come from models trained on scene v2 with resolved materials or from a
  Roman-native model, scored through this same path.

## Pipeline smoke on the 16-frame pilot (job 12394, not a result)

Scorer run on the quarantined pilot, cpu partition, fp32 at 1920x1080, 88 s. Record:
`/data/groups/roman_quarantine/records/c4_zero_shot_smoke16_12394/` (summary, per-frame CSV,
per-seed common-class confusions, guard self-check, seed-1 common-id masks, log, sha256 manifest).

| Scored on the 16 Roman frames, five common classes | mIoU_common |
| --- | --- |
| Frozen JWST seeds 1 to 3, mean (sd) | **0.029 (0.006)** (per seed 0.036, 0.025, 0.026) |
| Appearance probe, Roman-internal, leave-one-frame-out | 0.328 (solar_array 0.84, structure 0.35, bus 0.30, antenna 0.14, mirror 0.00) |
| Null predictor and majority common class (both background) | 0.000 |

What the smoke established:

- The guard behaves as specified on real Roman data: refusal without the role (recorded in the
  self-check), 16 of 16 frames indexed as `test` under it, provenance read from
  `dataset_contract.scene_version` in every sidecar.
- Path resolution is clean: `dataset` is a symlink into `source_run/`, the sidecars'
  `semantic_contract` and `material_library` fields still point at Yi-wei's scratch paths, and the
  scorer needs neither (labels are decoded from the per-frame class sidecars). The full capture
  should emit shared paths anyway.
- Pixel shares: background 75.6%, solar_array_sunshield 9.4%, spacecraft_bus 7.4%,
  optical_barrel 5.8%, high_gain_antenna 1.3%, support_truss 0.5%, primary_mirror 0.03% (2 frames
  with >= 1,000 px), unclassified_structure 0.03% (reported separately), instrument_module 0.004%
  (masked). Mirror and antenna cannot be scored on this capture, as predicted in the capture
  requirements.
- The transfer failure has the predicted shape (D1, PR #163): 93% of Roman solar-array pixels
  are predicted as JWST-only families (sunshield or mli, scored as `other_jwst_family`), 42% of
  bus pixels as background and 27% as structure, and mean softmax confidence stays at 0.97 to
  0.99 for seeds 1 and 2 while being wrong. The frozen models carry JWST's bright-sunshield
  prior onto Roman's panels; nothing here is a statement about Roman, only about what v1.1-trained
  JWST models recognise.

## Capture requirements for the 300 to 500 frame run (from the 16-frame pilot, PR #165)

Yi-wei's pilot (job 11900) rendered all eight Roman classes but unevenly: `primary_mirror` in 3
of 16 frames with about 3,400 px per visible frame, `instrument_module` in 12 frames but at most
234 px in any one. Scaling the same sampler to 500 frames would give roughly 95 mirror frames of a
few thousand pixels each, which is the JWST v1.1 mirror situation again (D-cseo-003). Before the
capture scales:

| Requirement | Value | Why |
| --- | --- | --- |
| Frames | 300 to 500, seed 50, `frame_indexed_reseed` | enough for the slice rule below |
| Per scored common class | visible in >= 50 frames with >= 1,000 labelled px each | IoU on fewer frames is noise; the D1 atlas rule uses 1,000 px |
| Mirror | an aperture-facing pose family of at least 60 frames | the mirror is small from most views; the sampler must look into the aperture |
| Slices | each azimuth, elevation and distance bin with n >= 20 frames | D1 slice rule (n >= 20, drop > 0.10 flagged) |
| Content floor | the 0.5% RT floor reported per frame, failures listed, not silently dropped | same gate as JWST so the exclusions are comparable |
| Labels | native Roman sidecars unchanged; no `group2_mask` remap at capture time | the common-class map is applied at scoring, never baked into the data |
| `instrument_module` | no requirement | unsupported in the common map; its pixel count only needs reporting |
| Quarantine | stored outside every JWST dataset root under a `roman_quarantine` Unix group; indexable only with `ROMAN_ROLE=quarantine` | G2-25 bar; the loader guard is the second line of defence |

Self-check for any Roman capture: indexing it through `perception_baseline.py` without
`ROMAN_ROLE` must exit with "Roman labels ... found"; with `ROMAN_ROLE=quarantine` every frame must
come back as `test`. The pilot's sidecars carry all six Roman-only names, so both outcomes apply
to it.

## Acceptance tests for this branch

- The quarantine tests and the scorer tests (`benchmark/tests/test_roman_zero_shot.py`: RGBA decode,
  common remap, unsupported masking, masked confusion, scored mean) pass under the shared test
  harness.
- The scorer runs end to end on a quarantined Roman capture with the guard self-check recorded
  (done on the 16-frame pilot, job 12394).
- A JWST training run on job-8470 data is byte-identical in behaviour (the guard finds no Roman
  names and returns the items unchanged).
- The map validates against both contracts: every JWST family and every Roman class is mapped or
  explicitly unsupported.

## Open items

- The `solar` spelling waits on Group 1's next contract revision (map note).
- G2-25's later milestones (frozen Roman evaluation set Nov 6, paired uncertainty, native Roman
  model) start from this capture and scorer; the 460 frames are a development capture, not the
  frozen evaluation set, until Crystal and Yi-wei accept it as such.
- `finalize_run.py` should take a schema path so a Roman run finalizes green without the manual
  Roman-schema pass (small change, Group 1 code).
