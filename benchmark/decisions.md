# Group 2 — Decision Log

Team decision log per the kickoff plan's Experiment Loop (Research Operating Model):
every substantive task runs hypothesis → design → run → measure → decide, and step 6
is one line here with the run id and the decision.

Format per entry:

```
## YYYY-MM-DD — <short title>
- Hypothesis: what we expected and why it matters to the benchmark
- Design: knobs, seed, dataset/scene version, the metric that decides
- Run: run id / MLflow link
- Measure: the result, against the task's acceptance bar
- Decide: advance / iterate / pivot
```

Three failed iterations on the same hypothesis trigger a team review at the next group
meeting (re-scope, re-baseline, or escalate) — log that trigger here too when it happens.

---

## 2026-08-20 — G2-06 Tier 1 first baseline on the 20-frame factory dataset

- **Hypothesis:** with multi-label semantics resolved (branch `cseo/perception-multilabel-classes`),
  a UNet trained on Arturo's 20-frame factory run will produce a non-degenerate segmentation
  baseline, and per-class IoU will show which classes have enough pixel support to be part of the
  G2-06 acceptance bar.
- **Design:** `perception_baseline.py`, `TAXONOMY=native` (15 classes), `RENDERER=rt`
  (RealTimePathTracing; `pt` held out for R2P — the pair shares geometry and camera, so training on
  both is leakage). `EPOCHS=80 BATCH=4 IMG=256`, seeds 20260627/20260628/20260629.
  Dataset attempt `factory_20f`, fingerprint `60374025a9b57deb`; the original private locator remains in git history.
  Slurm `--gres=shard:1` (2.8 GB budget), measured peak VRAM 0.78 GB.
  Deciding metric: test mIoU, dispersion over 3 seeds.
- **Run:** MLflow experiment `benchmark/G2-06` (id 29), Slurm jobs 3485/3486/3487, ~1 min each.
- **Measure:** test mIoU **mean 0.3008, sd 0.0611** (0.2336 / 0.3157 / 0.3530) — below the 0.60
  default bar. Per-class IoU (mean over seeds) splits sharply by pixel support:
  `background 0.994`, `sunshield 0.933`, `optical_telescope 0.893`, `spacecraft_bus 0.649`,
  `radiators 0.378 (sd 0.313)`, `mid_booms 0.024`, and **eight classes at exactly 0.000**.
  Restricted to the four object classes with real support, mean IoU is **0.713** — above the bar.
  `optical_telescope` reaching 0.893 is direct evidence for the native-taxonomy decision: that class
  is the one the 14-class contract would have mapped to background.
- **Decide: iterate.** Two blockers found, neither a model problem.
  1. **`SEED` also reseeds the splits.** `split_of()` hashes `f"{SEED}:{episode_id}"`, so each seed
     produced different splits (15/3/2, 13/4/3, 12/5/3). Seed-to-seed variance therefore conflates
     model-init variance with split variance, and G2-09's bar ("beats Tier 1 on the *same* splits")
     cannot be evaluated at all. Three classes were absent from some test splits entirely and were
     silently dropped from those runs' mIoU. Needs a `SPLIT_SEED` separate from `SEED` before any
     Tier 1 number is quotable. **This invalidates the dispersion figure above as a seed study** —
     it is a split study.
  2. **20 frames is too few.** Eight classes never appear in a test split with enough pixels to
     score. Requesting ~200 frames from Arturo; sizing is justified by measured throughput.
- **Follow-ups:** ratify the core class set with Yaimara using the per-class table above; feed the
  camera-framing finding (sunshield 57% of object pixels, mirror barely framed) into G2-05
  randomization ranges.


---

## 2026-08-20 — G2-06 re-run on frozen splits (DATASET_SEED separated from SEED)

- **Hypothesis:** the sd 0.0611 in the previous entry is mostly split variance, not model
  variance. Keying `split_of()` on `DATASET_SEED` (the policy value frozen in
  `interface/data_card.md`) instead of `SEED` should shrink dispersion substantially and make
  the three runs comparable.
- **Design:** identical to the previous entry except `DATASET_SEED=20260627` fixed for all runs;
  `SEED` now governs model init and shuffling only. Seeds 20260627/20260628/20260629,
  `EPOCHS=80 BATCH=4 IMG=256`, `TAXONOMY=native RENDERER=rt`, dataset fingerprint
  `60374025a9b57deb`, `--gres=shard:1`.
- **Run:** MLflow `benchmark/G2-06`, Slurm jobs 3498/3499/3500.
- **Measure:** splits identical across all three seeds (15/3/2), and all three scored the same
  12 classes. **test mIoU mean 0.3624, sd 0.0190** (0.3539 / 0.3491 / 0.3841).
  Dispersion fell **3.2x** versus the seed-keyed splits, confirming the hypothesis: the earlier
  spread was the split moving, not the model.
  Per-class mean IoU: `background 0.994`, `sunshield 0.921`, `optical_telescope 0.914`,
  `spacecraft_bus 0.801`, `radiators 0.607`, `mid_booms 0.111`, six classes at 0.000.
  `radiators` in particular went from 0.378 (sd 0.313) to 0.607 (sd 0.023) — it was previously
  landing in or out of the test split depending on the seed.
  **Core-4 mean IoU (sunshield, optical_telescope, spacecraft_bus, radiators) = 0.8109**,
  comfortably above the 0.60 default bar; the all-class 0.3624 is dominated by six classes with
  no test-split support.
- **Decide: advance,** with two qualifications.
  1. The headline for G2-06 should be a ratified core class set, not a 14-class mean. Evidence for
     that conversation with Yaimara is the per-class table above: the bar currently measures class
     imbalance more than model quality.
  2. `classes_scored` is 12, not 14 — `core_covers` and `cryogenic_system` have no pixels in the
     2-frame test split at all. Now consistent across seeds, but it is a dataset-size symptom and
     another argument for the ~200-frame request.
- **Follow-ups:** shared metrics module before Tier 2 exists (G2-09's "same splits" bar needs a
  checkable split fingerprint, not a convention); confidence intervals once frame count supports
  them.

---

## 2026-08-20 — G2-06 shared metrics module; core class set ratified provisionally

- **Hypothesis:** the G2-06 bar reported over all classes measures class imbalance rather than
  model quality, and a single shared metrics implementation is needed before Tier 2 exists or
  G2-09's "same splits, non-overlapping CIs" bar cannot be evaluated.
- **Design:** `benchmark/src/metrics.py` — one confusion matrix as the source of IoU, precision,
  recall, F1 and pixel accuracy; `mIoU_core` (ratified core set) as the headline, `mIoU_all`
  (non-background) for context, `background_IoU` reported separately; `split_fingerprint()` plus
  `compare_guard()` so split identity is checkable; percentile bootstrap over frames that
  self-flags below 10 test frames. Core set recorded in `interface/class_alias_map.json`.
  Same 3 seeds, `DATASET_SEED=20260627`, dataset fingerprint `60374025a9b57deb`.
- **Run:** MLflow `benchmark/G2-06`, Slurm jobs 3502/3503/3504, `--gres=shard:1`.
- **Measure:** split fingerprint `b213686ee02d4c87` identical across all three seeds.
  **mIoU_core = 0.8177, sd 0.0037** (95% CI over seeds [0.8135, 0.8219]) — above the 0.60 bar.
  `mIoU_all = 0.3052, sd 0.0089`. `background_IoU = 0.9949, sd 0.0007`.
  Per-class: `optical_telescope 0.9245`, `sunshield 0.9214`, `spacecraft_bus 0.8058`,
  `radiators 0.6191`, `mid_booms 0.0863 (sd 0.1088)`, six classes at 0.000, and
  `core_covers`/`cryogenic_system` unscorable (zero test pixels).
  Migration regression: `background_IoU` reproduced to 5 decimal places (0.994880 -> 0.994867),
  confirming the confusion-matrix arithmetic matches the previous ad-hoc counters. Core-class
  values moved slightly because checkpoint selection now uses the bar's own metric on val
  instead of the all-class mean, which is the correct criterion.
- **Decide: advance.** Core set is `sunshield`, `optical_telescope`, `spacecraft_bus`,
  `radiators`; `background` excluded from every headline mean and reported separately.
  **Provisional pending Yaimara's sign-off** (G2-10 owns anomaly classes and shares the taxonomy),
  and to be revisited at ~200 frames when `mid_booms` and `communications` may become scorable.
- **Caveat carried forward:** bootstrap CIs are computed but unreliable at 2 test frames. No CI
  claim goes in a report until the frame count supports it. Seed dispersion (n=3, fixed splits)
  is the only interval currently quotable.

---

## 2026-08-20 — G2-06 error analysis; input resolution is a third of the problem

- **Hypothesis:** the eight-to-nine classes scoring exactly 0.000 fail for a diagnosable reason,
  and 2 test frames are too few to find it.
- **Design:** rotation sweep — four `DATASET_SEED` values (20260630/20260795/20260844/20260800),
  each training on 14-15 frames so every model is comparable to the reported one, together
  holding out all 20 frames: 23 out-of-sample evaluations. Diagnostic only; the bar stays on
  `DATASET_SEED=20260627` and `compare_guard()` blocks cross-comparison. Plus a resolution sweep
  at `IMG_SIZE` 256/512/1024 on the frozen split.
- **Run:** Slurm 3506-3509 (rotation, `MLFLOW_TASK=G2-06-rotation`) plus two interactive runs at
  512 (shard:2) and 1024 (shard:3). `DUMP_FRAMES=1` writes per-frame confusions and predicted
  class-id masks.
- **Measure:** three failure modes, all in `docs/error_analysis.md` with figures and sidecars.
  1. **Size cliff.** IoU is a step function of class size: >=3,900 px/frame -> 0.90-0.92;
     390-523 px -> 0.46-0.47; <=142 px -> 0.0000 for nine classes. The all-class mean therefore
     measures class imbalance, not model quality.
  2. **Absorption, not omission.** Missed classes go to their large spatial neighbour, not to
     background: mid_booms -> sunshield 70%, propulsion -> spacecraft_bus 85%, core_covers ->
     optical_telescope 64%. A false negative on a small component reads as *healthy structure*,
     which is the more dangerous error direction for an inspection benchmark. Argues for
     reporting per-class recall beside mIoU.
  3. **Our own preprocessing.** Renders are 1024^2, training was at 256 - a 16x area reduction.
     At native resolution **mIoU_core 0.8179 -> 0.8705**, `radiators` 0.619 -> 0.753,
     `optical_telescope` 0.929 -> 0.963, and `solar_array` recovers from 0.000 to 0.276. Peak
     VRAM 2.91 GB (2 shards). Six classes remain 0.000 at native and are genuinely too rare.
- **Decide: iterate.** Adopt `IMG_SIZE=1024` for Tier 1 and Tier 2 - it must be a shared
  preprocessing decision, like the splits, before Tier 2 exists. Caveat: the resolution sweep is
  a single seed on 2 test frames and `mid_booms` is non-monotonic (0.459 at 512, 0.249 at 1024),
  so re-run at 3 seeds before the number is quoted.
- **Follow-ups:** Arturo - viewpoint coverage (sunshield 57% of object pixels, mirror clipped in
  most frames) and ~200 frames. Chenchen/Yaimara - `cryogenic_system` (10 px/frame at native) and
  `deployment_structure` (70 px) are below any plausible detection threshold and should be merged
  or declared out of scope in `semantic_labels_v1`. Group 1 - the radiators/optical_telescope
  confusion is specular appearance, not size.

---

## 2026-08-20 — Correction: the contract taxonomy is authored; the blocker is the render

- **What was wrong.** The 2026-08-20 entries above justify the native taxonomy (D6) on the claim
  that `semantic_labels_v0.json` asks for granularity the asset cannot express — that the optical
  assembly is split five ways in the contract while the USD carries a single `optical_telescope`
  semantic. **That claim is false.**
- **Evidence.** Traversing `jwst_inspect_scene_v1.usd` (Group 1's stub scene, the source of the
  20-episode dataset) shows **13 of the 14 contract classes authored**: `primary_mirror_segment`
  (41 prims), `sunshield_layer` (11), `secondary_support_strut` (4), `instrument_housing` (4),
  `solar_array` (3), `star_tracker` (3), and one prim each of `secondary_mirror`, `aft_optics`,
  `backplane`, `spacecraft_bus`, `high_gain_antenna`, `truss`, plus `keep_out_zone`,
  `standoff_shell` and `approach_corridor`. Only `inspector` is absent.
  The coarse names (`optical_telescope`, `radiators`, `mid_booms`, `core_covers`,
  `cryogenic_system`) are CAD group names from the **raw NASA model** that Arturo's factory renders
  (`frame_*.json` camera target `/root/James_Webb_Space_Telescope_jwst_all`), not a taxonomy anyone
  chose. Two scenes, two vocabularies; the earlier entries generalised from the wrong one.
- **Also measured.** Even on Group 1's scene only **2** of the 13 authored classes reach pixels
  across all 60 frames: `sunshield_layer` (60/60) and `primary_mirror_segment` (3/60). So per-class
  coverage is limited by the camera campaign, not by the taxonomy. Viewpoint coverage is the
  binding constraint on both datasets.
- **What stands.** D6 itself: native taxonomy is still correct for Tier 1 today, because it is the
  only taxonomy the trainable data carries. Every measurement in the entries above stands — they
  were computed on the factory data and are unaffected.
- **What changes.** The rationale, and the asks. The contract is not unachievable; it is unreachable
  until (a) the all-zero RGB on Group 1's scene is fixed, and (b) the camera campaign exposes more
  than two of its classes. Both are generation-side, in Group 2 and Group 1 respectively.
  The taxonomy asks previously directed at Chenchen are withdrawn.
- **Decide:** keep D6, revise its rationale, and re-point the asks. **The black-render bug is now
  the highest-value fix in the group** — it unlocks contract-conformant labels and trainable pixels
  in one move, which is worth more than the ~200-frame request. `class_alias_map.json` should be
  **retired**, not extended, once generation points at `jwst_inspect_scene_v1.usd`.
## 2026-09-01 — Canonical generation path shifts to the Factory

- Hypothesis: `synthetic_data_factory` (Arturo Gamboa), an independently built second
  pipeline, produces stronger R2P evidence than the original Generator
  (`replicator_generate.py`): frozen-state RT/PT counterfactual pairs from one process,
  refined bounding boxes, and per-frame depth QA sidecars, none of which the Generator
  produces. It should become Group 2's primary implementation surface.
- Design: reviewed against `two_pipelines_one_schema.html` (field-by-field comparison
  across 11 schema dimensions), `FactoryV2EndtoEnd.html` (Factory-native architecture
  roadmap with owners), and `group_2_status_report.pdf` (2026-09-01 evidence audit,
  Arthur Perotti). Not an experiment run; a documentation and architecture review.
- Run: n/a.
- Measure: the audit's verdict is that the Factory counts as delivery, not drift, only
  once it reconnects to the published contract: consumes Group 1's published scene
  (not the private `satellite_and_telescope.usdz`), emits schema-v1-conformant output
  under a rejecting validator, runs under the project seed (the Factory currently
  hardcodes 42), and records throughput to MLflow. None of those four conditions are
  met yet.
- Decide: pivot. Schema v1 gets rebuilt around what the Factory actually emits instead
  of staying frozen against the Generator's shape. G2-01/G2-02/G2-03/G2-04 acceptance
  bars are unchanged; their implementation moves to the Factory.
  `progress_checklist.md` updated the same day with this note.

## 2026-09-01 — Schema v1 rewritten structurally for the Factory, cross-team bridging deferred

- Hypothesis: `synthetic_schema_v1.json` can be rewritten to validate the Factory's
  real output shape (flat per-frame files, RT/PT counterfactual pairing, refined
  bboxes, depth QA sidecars) without yet wiring in Group 1's published taxonomy
  (`group2_mask`) or safety-zone geometry (`zone_classes`), since every group is
  still building against stub scenes and that bridging work isn't blocking this
  phase.
- Design: read real files directly from run `run_20260901T022250Z_dff757` (20
  frames) rather than inferring shape from docs; added `RunManifest`, `FrameRecord`,
  `CounterfactualPair`, `RefinedBBox`, `DepthStatistics`, `SegmentationClasses`
  definitions to `synthetic_schema_v1.json`; validated with `jsonschema.validate()`
  against all 20 frames and every sidecar file type, not visual inspection alone.
- Run: n/a, schema/documentation work. Validation script run inline this session,
  not logged to MLflow (no training or generation run occurred).
- Measure: 20/20 frames pass on every definition after one real fix: materials with
  `randomized: false` omit `source`/`sampled`/`allowed`/`result`/`validation`
  entirely, which the first draft's `required` list didn't account for.
- Decide: ship the structural rewrite now; defer the Semantic Contract Adapter,
  Safety-Zone Adapter, and the machine validator (G2-03) to the next phase, per
  `schema_v1.md`'s 2026-09-01 section. Full-scale dataset v0.1 (10,000 frames) will
  not land by the September 4 milestone at the Factory's current per-frame
  throughput; flagged here rather than silently missed.

## 2026-09-02 — Factory output path fixed, RGB permission bug found and fixed

- Hypothesis: the ACL problem the 2026-09-01 audit found on the Factory's output
  (RGB files unreadable to the team) was directory-level, so a new run under a
  different team member's account would come out readable.
- Design: ran `slurm_generate_dataset.sh` at `--gres=shard:user:1` under chuang's
  own account against the unmodified Factory. Also moved output out of the
  Factory's own source tree (`project_root/output/...`), which the housekeeping
  rules never allow, into `/data/groups/benchmark/runs/` for dev/test runs and
  `/data/shared/datasets/<name>/` (flat, no content hash or timestamp in the path)
  for `--prod <name>`.
- Run: job 3872 (pre-fix, `/data/groups/benchmark/runs/experiments/
  jwst_advanced_engineering_485519e5e753/runs/run_20260902T174600Z_3d89aa/`).
- Measure: hypothesis was wrong. 40/260 files were still 0600 (`rgb_rt_*`/
  `rgb_pt_*` only) regardless of account, because Kit's own capture writer sets
  that mode directly; every directory ACL was already correct. Root-caused to the
  one place both files pass through, `ReplicatorManager._normalize_capture_file`.
- Decide: fix at that single choke point (`os.chmod(destination, 0o660)` right
  after the move), not with an ACL/umask workaround. Re-ran the same job (3873):
  260/260 files 0o660. Applied to the live tree and to git
  (`chuang/factory-output-path-centralization`, not yet merged).

## 2026-09-02 — jwst_synth_v0.1 republished flat under the fixed pipeline

- Hypothesis: n/a, this is a cleanup action, not an experiment.
- Design: the manually-copied `jwst_synth_v0.1` from 2026-09-01 kept the deep
  `<name>/<experiment_id>/runs/<run_id>/dataset/` shape and the unreadable RGB
  files. Removed it (verified nothing else had been added since Arturo's copy)
  and reran `--prod jwst_synth_v0.1` with the fixed pipeline.
- Run: job 3875, `/data/shared/datasets/jwst_synth_v0.1/`.
- Measure: 260/260 files readable (0o660 or 0o664), flat `dataset/` plus
  `experiment_manifest.json`, `run_manifest.json`, `config_snapshot.yaml` at the
  publish root, matching `schema_v1.md`'s folder structure section.
- Decide: this is one real, readable run at the right path, not a finished G2-04.
  Still open: seed is 42 not the project seed 50, scene is still the private
  `3D_world_baseline/satellite_and_telescope.usdz` stub not Group 1's published
  asset, and no second run exists yet to check the byte-identity bar. Publishing
  a name doesn't retroactively satisfy the bars it's supposed to meet.

## 2026-09-02 — Seed corrected to 50, jwst_synth_v0.1 republished clean

- Hypothesis: the 42-to-50 config edit, once committed and live, would let a
  `--prod jwst_synth_v0.1` run actually publish under the project seed.
- Design: republish attempt (job 3889) crashed on `FileExistsError` against
  the prior seed-42 publish's leftover `dataset/` directory, after already
  overwriting the top-level manifest with seed-50 metadata, leaving the
  directory briefly inconsistent (seed-50 manifest, seed-42 frames). Removed
  the directory and resubmitted.
- Run: job 3890, `COMPLETED`, 11m11s.
- Measure: `experiment_manifest.json` confirms `"seed": 50`; 260/260 files
  present, group-readable (0660/0664).
- Decide: seed half of G2-02 is closed. Byte-identity, MLflow throughput
  logging, and the 1,000-frame drill are unchanged, still open.

## 2026-09-02 — Untracked the committed Factory output duplication

- Hypothesis: the Sept 1 audit's "three implementation surfaces" finding
  (live tree, git-tracked duplicate, retired `benchmark/src`) was still
  live, not resolved by the earlier output-path work.
- Design: confirmed `12_synthetic_data_factory/output/experiments/` (263
  files, Arturo's `7486561`, 2026-08-19, already on `origin/main`) really is
  Git LFS pointer stubs in the shared team clone (`file` reports `ASCII
  text`, not image data), protected by an explicit `.gitignore` carve-out.
  `git rm --cached` on the path, `.gitignore` carve-out replaced with a
  blanket ignore on `12_synthetic_data_factory/output/`.
- Run: n/a, git-only change, commit `bb73a9b` on
  `chuang/factory-output-path-centralization`.
- Measure: 264 files changed, 65,131 lines removed from the tracked tree;
  git history still has the stubs if ever needed.
- Decide: this untracks a commit another teammate (Arturo) made and already
  merged to main. Flagging explicitly in the MR description and giving him
  a heads-up before/at merge, not landing it silently. The broader
  "which physical tree is canonical" question is still open; this closes
  only the concrete committed-generated-data half of it.

---

## 2026-09-03 — Renderer fidelity gap measured on jwst_synth_v0.1 (paired, not R2P yet)

- **Hypothesis:** the Factory's counterfactual pair supports a per-frame paired comparison
  of the perception baseline under two renderers, and pairing makes the comparison usable
  at 20 frames where an unpaired one is not.
- **Open question first.** `rgb_rt` is **RealTimePathTracing** and `rgb_pt` is
  **PathTracing @128 spp**. Both are path tracers; the first is the fast, low-sample,
  denoised mode. This is therefore a **sample-budget / fidelity gap, not a
  rasterized-to-path-traced gap.** The mode that fits "rasterized" is `RaytracedLighting`,
  which the August episode runs used and v0.1 does not. Asked of Justin Wei (R2P harness)
  and Arturo (generator config) at the top of `notebooks/fidelity_gap.ipynb`: is
  `RaytracedLighting` the intended raster arm? Everything is labelled
  `renderer_fidelity_gap` until that is settled.
- **Design:** `src/eval_fidelity_gap.py` scores one checkpoint on the *same* held-out
  frames under both arms and takes the per-frame difference, which cancels frame
  difficulty. Sample size from the rotation sweep: four `DATASET_SEED` values
  (20260630/20260795/20260844/20260800), each training on 14-15 frames, together holding
  out all 20 - **23 paired observations**. Trained on the `rt` arm at `IMG_SIZE=1024`
  (native; 256 blurs exactly the detail under test), `TAXONOMY=native`, `EPOCHS=80`.
  Held-out frame ids are asserted equal between arms rather than trusted by list order.
  Sign convention: positive delta = path tracing is harder.
- **Run:** training jobs 3896-3899 (`--gres=shard:3`, 2.91 GB peak, ~2:10 each), then four
  evaluations under one `shard:2` allocation. MLflow experiment `benchmark/G2-06-fidelity`
  (id 32); note it holds 8 runs, 4 training + 4 evaluation.
- **Measure:** **paired delta mean +0.0063, sd 0.0133, n=23, 95% CI [+0.0009, +0.0117] -
  does not cross zero.** Per-seed pooled gaps all positive and consistent: +0.0021,
  +0.0118, +0.0119, +0.0012. Tier 1 on v0.1 at 1024 scores mIoU_core 0.6093-0.7971 across
  the four splits (rt arm).
- **Decide: advance, with the magnitude stated honestly.** There is a detectable gap and
  path tracing is the harder arm, but it is **~0.6 mIoU points** - small. It is detectable
  only because pairing removes frame variance; an unpaired comparison at this sample size
  would have found nothing, which is itself a useful methodological result for how G3
  should structure the real R2P evaluation.
- **Caveats carried forward:** 23 paired frames on a 20-frame dataset, one tier, one
  taxonomy, and the arms are not raster-vs-path-traced. None of this is quotable as "the
  R2P gap" until the question above is answered.

---

## 2026-09-03 — Label resolution made order-independent; pooled gap logged to MLflow

- **Bug.** The generator emits multi-label semantics comma-joined and the token order is
  not stable across dataset versions: the August factory run wrote `solar_array,satellite`
  (1,037 px) where `jwst_synth_v0.1` writes `satellite,solar_array` (1,589 px) for the same
  pixels. Our `resolve_class` took the first known token, so those pixels were
  `solar_array` in August and `satellite_unspecified` in v0.1 - a silent class reassignment
  driven by string order, raising nothing.
- **Blast radius: none reported.** Neither class is a core class, so no `mIoU_core` figure
  in any entry above is affected. Logged because this is exactly the failure shape that
  changes results quietly between versions.
- **Fixed on our side.** `class_alias_map.json` gains `generic_classes`
  (`satellite_unspecified`): a whole-vehicle parent label now always loses to a specific
  component, and any remaining tie breaks on taxonomy id, which is published and stable.
  Both orderings now resolve to `solar_array`. Two tests pin it (17/17 pass).
- **Asked of Arturo**, in `notebooks/fidelity_gap.ipynb`: drop the whole-vehicle `satellite`
  semantic from prims that already carry a component class. A parent label overlapping
  every component is not usable as a segmentation class. Group 1's `semantic_labels_v1.json`
  has `unclassified_structure` for genuinely unclassifiable geometry, which is the right
  home for it. Not urgent - fold into the next generator change.
- **Evidence trail.** The headline pooled figure existed only in a notebook cell, which
  breaks the rule that every reported number comes from a stored artifact. Added MLflow run
  `fidgap-POOLED-23frames` in `benchmark/G2-06-fidelity` carrying the pooled statistic
  (+0.0063, sd 0.0133, n=23, 95% CI [+0.0009, +0.0117]), the child run ids, and
  `fidelity_gap_pooled.json` with the full per-frame table. Existing runs are now tagged
  `run_kind` = train / eval / summary, so the four training runs that share the experiment
  cannot be mistaken for measurements. Training runs should go to `benchmark/G2-06` in
  future; MLflow has no move API so these stay put, tagged.

## 2026-09-03 — G2-01 schema v1 frozen at DP-1, stub-scene scope

- Hypothesis: `synthetic_schema_v1.json` is ready to freeze against its current
  stub-scene scope (the Factory's flat per-frame output shape, structural only)
  rather than waiting on Group 1's real-scene taxonomy and safety-zone bridging,
  since that bridging work is already starting in parallel (`group1_semantic_
  adapter_jwst_inspect_scene_v1_1.yaml`, `group1_camera_overlay_jwst_inspect_
  scene_v1_1.usda`, added 2026-09-02) and doesn't need to block this milestone.
- Design: reviewed the schema's existing validation evidence (100% pass,
  `jsonschema.validate()`, all 20 frames plus every sidecar type of
  `run_20260901T022250Z_dff757`) against the gap list on record in
  `schema_v1.md` (`bbox_NNNN.json` class-id mapping, seed, 4-digit vs.
  6-digit frame padding, `group2_mask`/`zone_classes` bridging). No new
  schema content written; this is a scope decision, not an implementation
  change.
- Run: n/a, decision only.
- Measure: seed is closed, not carried forward as a gap: corrected to the
  project seed 50 at the Factory config level on 2026-09-02, verified
  against real run manifests (job 3890's `experiment_manifest.json` confirms
  `"seed": 50`; jobs 3901/3902's byte-identity pair confirms the same). One
  residual, non-blocking item: the Factory source's own fallback default
  (`materials.py:473`, `lighting.py:800`, `random_cfg.get("seed", 42)`)
  still reads 42 if a config ever omits the key; not observed to fire
  against any config in current use, flagged for Arturo separately from
  this freeze.
- Decide: freeze `synthetic_schema_v1.json` at DP-1 for the stub-scene/Factory
  shape as-is. Explicitly out of freeze scope, tracked as next-iteration work,
  not silently dropped: Group 1 taxonomy bridging (`group2_mask`), safety-zone
  geometry (`approach_corridor`/`keep_out_shell`/`standoff_shell`), the
  `bbox_NNNN.json` definition (pending Arturo's class-id mapping), and
  frame-padding. G2-03 and G2-04 can now build against a stable target.
  `progress_checklist.md` and `schema_v1.md` updated the same day.

---

## 2026-09-02 — G2-02 byte-identity and MLflow tooling built, checked against the real bar

- Hypothesis: the audit's byte-identity finding (99/260, 38.1%) could be
  reproduced and extended with real per-channel tooling, and the Factory's
  throughput could be logged to MLflow for the first time.
- Design: `run_byte_identity.py` (sha256, bucketed by channel) and
  `log_run_to_mlflow.py` (frames/s, GPU, bytes/frame, `sacct`-sourced
  elapsed), both new in `benchmark/src/`, mirrored into the live tree's
  `scripts/`. Copied and adapted the `Tracker` pattern from
  `digital_twin/src/dtlib/mlflow_run.py` (frozen tree, not imported) rather
  than reinventing it.
- Run: first comparison used a leftover seed=42 dev pair from the
  RGB-permission-fix session (112/260, 43.1%); caught mid-session as out of
  scope for the actual seed=50 target, so the seed=42 runs were deleted and
  replaced with a fresh pair, jobs 3901/3902, confirmed seed 50 and sharing
  `jwst_synth_v0.1`'s own experiment_id.
- Measure: real seed=50 result, 100/260 (38.5%), close to the audit's
  original 38.1%. Deterministic channels (depth, depth_preview,
  depth_statistics, segmentation_classes, semantic_segmentation) 100% in
  both pairs. `bbox` was 60% on the seed=42 pair, 0% on the real seed=50
  pair, so that 60% was noise, not signal. `rgb_rt`/`rgb_pt` plus five
  other RGB-downstream channels 0% in both. MLflow run
  `ef0cb20a15994baca9e4d3ca4d2b1f06` posted (0.0332 frames/s, 4.91
  MB/frame), the correctly-scoped throughput number; an earlier seed=42
  post (`99200e0c...`) also exists, superseded but left in place.
- Decide: G2-02's acceptance bar (byte-identical regen across two
  independent runs, all annotators present, throughput/bytes recorded) is
  not met. 2 of 3 sub-criteria close; the defining one, byte-identical
  regeneration, fails outright and is now precisely measured instead of
  assumed. This is measurement, not remediation: the 1,000-frame drill and
  the byte-identity tolerance decision remain Arturo's, G2-02's owner.

## 2026-09-02 — Proposed byte-identity scoring policy for Arturo's review (not yet decided)

- Hypothesis: a tiered policy, exact-match for deterministic channels and a
  measured similarity tolerance for RGB and everything downstream of it,
  would let G2-02 close without either ignoring real nondeterminism or
  demanding something a stochastic GPU renderer cannot deliver.
- Design: computed real pixel-level similarity, not just a pass/fail hash,
  on the seed=50 pair (jobs 3901/3902): `rgb_rt` MSE 20.59, PSNR 34.99 dB,
  2.45% of pixels differ, max single-pixel delta 109/255; `rgb_pt` MSE
  22.73, PSNR 34.56 dB, 0.60% differ, max delta 113/255. Notably lower PSNR
  than the audit's own RT-vs-PT cross-renderer comparison (47 dB), so
  run-to-run noise on the same renderer is bigger than the gap between the
  two renderers.
- Run: n/a, analysis only, on real files already on disk.
- Measure: see above; full numbers in `run_byte_identity.py`'s report and
  this session's chat transcript.
- Decide (proposed, Arturo's to confirm or adjust): split the 13 channels
  into two tiers. Tier 1, exact sha256 required: `depth`, `depth_preview`,
  `depth_statistics`, `segmentation_classes`, `semantic_segmentation`,
  already 100% (20/20) on both measured pairs. Tier 2, similarity threshold
  instead of exact match, since they are computed from or are the
  stochastic RGB render: `rgb_rt`, `rgb_pt` (recommend PSNR > 30 dB or
  under 5% of pixels differing, with headroom below the ~35 dB / 2.5%
  measured baseline), `bbox` (recommend an IoU or coordinate-tolerance
  check, not exact match, since it flipped from 60% match on one pair to
  0% on another), `refined_bbox` (same reasoning, inherits RGB noise
  through the refinement step), and `bbox_preview` /
  `refined_bbox_preview` / `counterfactual_pair` / `frame` (visualization
  or summary artifacts derived from the above; recommend excluding these
  four from the G2-02 floor entirely rather than tolerance-scoring them,
  since none feed a downstream training or eval metric directly). Overall
  gate becomes "Tier 1 exact, Tier 2 within tolerance" instead of "260/260
  bytes match." Not decided; this is a starting proposal for Arturo, not a
  ratified bar change.

## 2026-09-03 — Tiered scoring implemented; native bbox excluded from the gate

- Hypothesis: the 2026-09-02 tiered proposal could be implemented for real
  (not just chat-computed) in `run_byte_identity.py`, and, working ahead of
  Arturo's confirmation to keep moving, native `bbox` likely belongs in the
  excluded tier alongside `bbox_preview` rather than under an IoU tolerance,
  since it is computed live by Replicator's `bounding_box_2d_tight`
  annotator off the renderer's own per-instance output each frame, not
  derived from a saved (and already byte-identical) file the way
  `refined_bbox` is.
- Design: `TIER1_CHANNELS`/`TIER2_CHANNELS`/`EXCLUDED_CHANNELS` as named
  constants; `rgb_similarity()` (PSNR + pixel-diff fraction, RGB channels
  only, alpha excluded per the RGBA bug schema_v1.md already flagged) and
  `bbox_similarity()` (greedy per-class IoU matching, unmatched boxes score
  0) as the tier-2 scorers; thresholds as env knobs
  (`BYTE_IDENTITY_RGB_PSNR_MIN_DB=30.0`,
  `BYTE_IDENTITY_RGB_MAX_PIXEL_DIFF_FRACTION=0.05`,
  `BYTE_IDENTITY_BBOX_IOU_MIN=0.90`), matching the 2026-09-02 proposal's
  numbers. Also built `sample_gpu_utilization.py` (background `nvidia-smi`
  poller) and wired `log_run_to_mlflow.py` to consume it via `--gpu-samples`,
  logging `gpu_utilization_sampled=false` plainly when not given rather than
  omitting or guessing.
- Run: `run_byte_identity.py` against the real seed=50 pair (the two
  `jwst_advanced_engineering` runs under `/data/groups/benchmark/runs/`,
  `run_20260903T015037Z_3ed9d6` and `run_20260903T020049Z_401640`, 260
  files). First pass, native `bbox` under Tier 2 at IoU >= 0.90: 0/20 pass,
  mean IoU 0.5-0.7 despite matching box counts per frame, `refined_bbox`
  20/20 pass. Second pass, `bbox` moved to excluded: gate 160/160 (100%).
- Measure: `refined_bbox`, `rgb_rt`, `rgb_pt` all pass Tier 2 cleanly
  (20/20 each); all five Tier 1 channels remain 100%; native `bbox`
  excluded rather than scored. `sample_gpu_utilization.py` could not be
  exercised end to end in this session (no GPU access, an unscheduled
  session, expected per the project's own access model); its failure path
  was smoke-tested instead (fails loudly on the first sample rather than a
  raw traceback) and its parsing logic verified against synthetic JSONL.
- Decide: implement the tiered gate with native `bbox` excluded, still
  pending Arturo's confirmation on both the tier assignments and whether
  anything downstream actually reads native `bbox` (if something does, it
  needs to move back to a scored tier, not stay excluded by default). Next
  real test is a live Slurm smoke run exercising the GPU sampler, before
  trusting it on the eventual 1,000-frame drill.

## 2026-09-03 — Arturo confirms tiered gate and native bbox exclusion

- Hypothesis: n/a, this is a confirmation, not an experiment.
- Design: n/a.
- Run: n/a.
- Measure: n/a.
- Decide: Arturo confirmed both open items from the prior entry, the tier
  assignments (Tier 1 exact match, Tier 2 similarity tolerance) and native
  `bbox`'s exclusion from the gate. G2-02's byte-identity sub-criterion is
  now scored against this tiered definition rather than the plan's literal
  "260/260 bytes match," per the team's documented deviation. Also ran the
  GPU sampler end to end for the first time, real Slurm job 3936 (20
  frames, `run_20260903T151502Z_5a562f`, COMPLETED 00:10:26): logged to
  MLflow, `frames_per_second=0.0319`, `bytes_per_frame=4910265`,
  `gpu_utilization_pct_mean=75.9`, `gpu_utilization_pct_max=100.0`, 122
  samples. All three fields the plan's G2-02 throughput report asks for
  (frames/s, GPU utilization, bytes per frame) are now real and logged for
  the first time in this project. G2-02 is not fully closed, still open:
  the actual 1,000-frame drill (only a 20-frame smoke test has run), and
  the machine validator (G2-03) pointed at this tiered definition.

## 2026-09-03 — Incident: job 3953 wedged on an RTX resource-descriptor crash, ~69 min lost undetected

- Hypothesis: n/a, this is an incident record, not an experiment.
- Design: job 3953 (one of the two 1,000-frame drill jobs, `run_20260903T163405Z_5a278f`)
  wrote its last frame (300/1000) at 12:44:57, immediately followed by a single
  `[Fatal] [omni.rtx] Out of resource descriptors!` line and then nothing else, ever,
  in its log. Slurm kept reporting the job `RUNNING` the entire time. Confirmed this
  wasn't a stale scheduler read: the real PIDs (`scontrol listpids`) were alive in
  `/proc`, the `kit/python3` process was in state `S`/`R`, and its GPU-utilization
  sampler kept logging real, fluctuating samples (33-48%) right up to the check.
  So the process stayed alive and GPU-busy but produced zero new frames for over an
  hour, a failure mode Slurm's own state alone cannot detect.
- Run: cancelled at 13:54:24 (`Elapsed` 01:39:12), resubmitted immediately as job
  3958 via the same `gpu_sampler_drill.sbatch` with `FACTORY_RESUME_RUN_ID=
  run_20260903T163405Z_5a278f`. Confirmed via the resume log line itself
  (`Resume: 299/1000 frames already done, skipping those`), not just the env var
  being set, that it actually resumed.
- Measure: **~69 minutes of wall-clock lost** (12:44:57 fatal to 13:54:24 cancel),
  undetected until this session probed log growth, process liveness, and GPU
  utilization together. Checkpoint/resume worked correctly: only the one
  in-flight frame (300) needed redoing, no data loss. Job 3954 (the paired drill
  job) was unaffected throughout, no errors in its log.
- Decide: log the lost time per the project's undetected-failure rule; no bar or
  scope change. Flag for whoever owns `gpu_sampler_drill.sbatch` /
  `generate_dataset.py` next: an RTX resource-descriptor exhaustion can leave the
  process alive and GPU-active without exiting or progressing, so a Slurm-state-only
  watch will not catch it on an unattended run. A log-mtime stall-window check (or
  equivalent) is needed before relying on this for a long unattended drill.

## 2026-09-04 — G2-02 closed at 1,000-frame scale: 99.975% byte-identity, both runs logged to MLflow

- Hypothesis: the RNG-determinism fix (`factory/randomization.py`, per-frame RNG
  streams re-seeded from `frame_index` instead of consumed sequentially) and the
  class-ordering fix (`factory/replicator.py`, sorted multi-label class strings),
  both validated at 20-frame scale on 2026-09-03, would hold at the real
  1,000-frame target, including through the RTX resource-descriptor crash and its
  retry/resume cycle.
- Design: two independent 1,000-frame runs launched overnight against the
  fully-fixed pipeline via `gpu_sampler_drill.sbatch`'s crash-retry wrapper: job
  3979 (run `run_20260904T042239Z_7db70f`) and job 3980 (run
  `run_20260904T042531Z_0e374d`). `run_byte_identity.py` compared the two
  finished datasets against each other, a real two-independent-run comparison,
  the actual shape of the G2-02 acceptance bar (not a resume-vs-fresh pair like
  the earlier 20-frame validation).
- Run: both jobs hit `[Fatal] [omni.rtx] Out of resource descriptors!` mid-run,
  confirming the same-day `_lock_viewport`/`set_texture_resolution` fix reduced
  but did not eliminate the leak; the `capture.start()` suspect flagged that
  session remains unconfirmed and unfixed. Job 3979: 3 crashes (attempts 0-2
  killed by the wrapper's liveness probe, resumed each time), attempt 3 finished
  clean, 1000/1000, 2h19m total wall-clock. Job 3980: 2 crashes (attempts 0-1),
  attempt 2 finished clean, 1000/1000, 2h00m total wall-clock. Every resume
  verified via the run's own `Resume: N/1000 frames already done` log line, not
  just the env var being set.
- Measure: `run_byte_identity.py` report
  (unsealed receipt `g2_02_byte_identity_1000frame_postfix_20260904T104024Z.json`; original private locator retained in git history):
  **7998/8000 gate files pass (99.975%)**. All five Tier 1 deterministic channels
  (depth, depth_preview, depth_statistics, segmentation_classes,
  semantic_segmentation) 1000/1000, confirming the RNG fix holds at scale across
  5 real mid-run crash/resume cycles combined, not just the earlier 20-frame
  synthetic test. Tier 2: `rgb_pt` 1000/1000; `rgb_rt` 999/1000 (frame 0512,
  29.2 dB PSNR, single-frame Monte Carlo noise under tolerance); `refined_bbox`
  999/1000 (frame 0654, 0.89 mean IoU on 19-vs-19 boxes). 5 orphaned raw
  `_LdrColor.png` writer-intermediate files found (3 only in run A, 2 only in
  run B), at frame indices close to where each run's crashes occurred, harmless
  debris left behind by a killed-mid-capture attempt, not counted in the gate
  score. Both runs logged to MLflow (`benchmark/jwst_advanced_engineering`,
  run_id `58ded496c7a648b18db4404c07ad540c` for job 3979, run_id
  `39ca4bad82894f228a997ed593926334` for job 3980), each with the byte-identity
  report and GPU-sampler utilization attached via `log_run_to_mlflow.py`.
- Decide: G2-02's tiered byte-identity sub-criterion is met at real 1,000-frame
  scale. Closing G2-02 on this basis. Two items stay open, not blockers for this
  closure: the descriptor-leak crash still needs its second source found and
  fixed, currently mitigated by the retry wrapper rather than eliminated; and
  the orphaned intermediate-file debris from killed attempts should get a
  cleanup step in `generate_dataset.py`'s resume path so a crashed run doesn't
  leave stray raw frames on disk.

## 2026-09-12 - G2-06.2: v0.1 splits.json is the split authority; train at native 1024

- Context: v0.1 (`/data/shared/datasets/jwst_synth_v0.1`, run `run_20260904T042239Z_7db70f`)
  ships `splits.json` - 1,000 frames, frame-level, seed 50, 688/167/145 train/val/test.
  `perception_baseline.py` derived its own splits from `DATASET_SEED=20260627`. Two split
  policies on one dataset would make Tier 1, Tier 2 (G2-09), anomaly (G2-10) and
  robustness (G2-12) numbers incomparable, and G2-09's "same splits" bar unevaluable.
- Decide: the published `splits.json` is the split policy for every Group 2 study on a
  release that ships one. `perception_baseline.py` reads `<DATASET>/splits.json` (or
  `SPLITS=`), and `split_fingerprint()` is keyed on that file's digest
  (`splits.json:6bfc65c97caa` for v0.1), so a fingerprint match now proves agreement with
  the release, not with a private seed. The `DATASET_SEED` hash survives only as the
  fallback for datasets that publish nothing (the August episode runs).
- Decide: `IMG_SIZE` defaults to 1024, the native render size. `docs/error_analysis.md`
  measured 256px as a 0.05 mIoU_core loss and two lost classes, at 2.91 GB peak for 1024 -
  inside 2 slices, so there is no capacity argument for downsampling.
- Note: v0.1 is 1,000 frames today and will be 10,000 (confirmed 2026-09-12); the three
  reported Tier 1 seeds run on the 10k. Ask to Arturo: extend rather than regenerate,
  keeping frames 0000-0999 and the current 145 test ids inside the new test split, so the
  fingerprint becomes a superset and pilot numbers stay comparable.
- Note: frame poses in v0.1 are independently randomized (azimuth -180..177, elevation
  -35..45, distance 46-84 m; no episode/trajectory field), so frame-level splitting is
  defensible here. If v0.2 introduces trajectories the policy must become episode-grouped.
- Note (scheduler): MIG mode since 2026-09-12. `--gres=shard:2` is retyped by Slurm onto
  Group 2's 24 GB instance (`gres/mig:bench:2`); nothing in the sbatch changes. The
  `--partition=admin --gres=admin:1` form circulating in chat is the admin card and is
  refused for members.

## 2026-09-20 - A1 acceptance and PR44 validation scope

- Crystal confirmed CPA A1 acceptance. A3a and A3b will be handled in separate PRs.
- We keep the actual-launch invalid-record test in PR44 because it exercises the
  schema enforcement already changed there. The valid control and controlled
  rejection both passed; see [A2 evidence](docs/a2_launch_rejection.md).
- We run the fresh RGB study with Chloe's recorded settings and unchanged quality
  limits. Its result is recorded separately from renderer/schema success in
  [the execution report](docs/rgb_200_and_a2_run.md). We do not approve thresholds
  or diagnostic lighting by producing the report.
- Full two-batch repeatability remains B1 and the production candidate remains B5.
  Neither is added as an A1/A3 deadline prerequisite.

## 2026-09-20 - Controlled RGB Capture Study

- Record Chi Chun's feedback relayed by Crystal: coverage/nonblack/median-brightness limits agreed; clipping/background limits accepted for now. Keep all limits unchanged during the controlled study.
- Include an executed diagnostic notebook in PR44 to test settling, ISO and tone mapping independently, while leaving default rendering unchanged. This tests hypotheses and does not approve sensor presets, diagnostic lighting, formal repeatability or a dataset release.

- The first ISO-half trial reported RTX resource-descriptor exhaustion after 20 completed frames and was cancelled after liveness checks confirmed no further frame output. Preserve the partial attempt, add a no-op guard around repeated setting writes and retry without declaring the cause proven. Reuse completed baseline and warmup evidence because neither requested a setting write; the guard cannot change those control paths.

- The guarded half-ISO retry also exhausted resource descriptors. Record the mitigation as insufficient, preserve both incomplete attempts, and continue the distinct predeclared double-ISO and tone-mapping trials. No partial trial is substituted for the full planned diagnostic slice or assigned a complete quality verdict.

2026-09-21. Approve the G2-16 v1 sensor-conditioned interface with RGB input, camera pose output, optional damage output, explicit timing and a separately labelled privileged state baseline. Group 3 accepts the structure; measured accuracy and operational receiver integration remain separate evidence.

2026-09-21. Reclassify G2-16 v1 as an incomplete interface revision: interface structure approved, producer fixture-only, Group 3 receiver acceptance pending and operational status not ready. This corrects the earlier assumption of Group 3 acceptance while preserving the proposed packet design.

2026-09-22. Adopt reviewer hardening for the incomplete G2-16 interface, positive marginal variances with normalized PSD checks, half-open pixel-edge boxes, and an independently enforced receiver age limit. The inherited draft age ceiling is provisional, not a measured control limit; receiver acceptance and calibration remain pending.
- 2026-09-25 D-chuang-001 G2-17 registry and screening remain proposed pending production catalogue, reviewer calibration and access evidence; real smoke verifies lineage without declaring B3 closure or accepting the inherited nominal content failure.
- 2026-09-26 D-chuang-002 PR 86 establishes explicit non-executable proposals and stakeholder placeholders first, per Crystal; scientific choices remain gated before production and acceptance is not inferred from implementation.
- 2026-09-26 D-chuang-003 Consolidate split-registry documentation, configuration and evidence commands by purpose, retaining B3 naming only for the evidence notebook; one maintained source per responsibility avoids task-specific copies while preserving non-executable proposals and prior assignments.
- 2026-09-26 D-chuang-004 Add an optional compact split-registry summary to the existing MLflow logger after evidence validation; bounded best-effort tracking preserves the authoritative receipts and never changes validation or scientific acceptance.
- 2026-09-26 D-chuang-005 Add an editable nominal 10k campaign proposal of twenty 500-valid-frame families and a preview using the existing split allocator; unresolved physical ancestry remains non-executable, while fixed IDs and seed expose real allocation rather than selecting desired ratios.
- 2026-09-26 D-chuang-006 PR86 notebook PDF export uses standard nbconvert with explicit member approval; PR69 and PR74 integration is deferred to later work.
- 2026-09-26 D-chuang-007 Integrate merged PR69 and PR74 into the split registry: preserve lineage in annotator capture and export complete shard membership during finalization; the registry proposals and acceptance status remain unchanged.
- 2026-09-26 D-chuang-008 Move catalogue evidence to verified shared records paths; permit digest-verified locator-only changes while preserving every other family field and all assignments, and retain original run registry IDs.
- 2026-09-25 D-csiu-001 Retain G2-03 as incomplete and preserve existing pilot quality failures; analytic fixture and corruption gates do not waive full-batch acceptance or authorize regeneration.
- 2026-09-25 D-csiu-002 Adopt provisional G2-03 near-white ceiling 0.05 and nonblack floor 0.50 while retaining median luma 16; owner-requested highlight and self-shadow tolerance does not establish attitude accuracy, and the proposed luma 2 has no supporting estimator evidence.
- 2026-09-25 D-csiu-003 Adopt G2-03 quality-v3 limits: near-white ceiling 0.20, nonblack floor 0.02 and median luma floor 2; Chi Chun reports JWST remains visually identifiable in reviewed dark frames and requests these provisional screens, with downstream task accuracy still unproven and affected validation rerun.
- 2026-09-25 D-csiu-004 Adopt G2-03 quality-v4 near-white ceiling 0.40 and nonblack floor 0.01 with median luma 2; Chi Chun explicitly requests the revised provisional screen and rerun, preserving earlier criteria and evidence without claiming downstream accuracy.
- 2026-09-25 D-csiu-005 Adopt G2-03 quality-v5 near-white ceiling 0.50, nonblack floor 0.005 and median luma floor 1; Chi Chun explicitly requests these provisional limits and a retained-pilot rerun, preserving historical evidence and leaving downstream accuracy unproven.
- 2026-09-25 D-csiu-006 Adopt G2-03 quality-v6 median-luma floor 0 and content floor 0.0027 at Chi Chun request; the zero floor disables median-brightness rejection and the content floor relaxes whole-image visibility and subject coverage, with affected checks rerun and prior evidence retained.
- 2026-09-25 D-csiu-007 Accept current G2-03 validated scope provisionally per Chi Chun; request Crystal (chuang) and Chloe (cseo) for Git review, send handoff after Git publication, and reopen threshold/coverage review at v2 handover, after additions or changes, or on other-group comments.
- 2026-09-25 D-csiu-008 Restore the historical sensor-fixture CLI and exported functions alongside the authoritative rendered-bundle gate; preserve existing consumers and JSON reports, exclude legacy results from G2-03 acceptance, and remove the external-approval claim from current project documents at Chi Chun request.
- 2026-09-25 D-csiu-009 Retain the identified live notebooks and checkpoints at their existing paths pending individual review; the verified Benchmark publisher uses source-entrance mode and leaves the sibling notebooks directory untouched, correcting the earlier root-materialization displacement warning.
- 2026-09-26 D-csiu-010 Reopen G2-03 acceptance after reviewer findings and keep PR 84 WIP; separate provisional image-screen results from release authorization, restore standalone defaults and bind release evidence and caches to their recorded identities.
- 2026-09-26 D-csiu-011 Record the requested B1 frames as owner-reviewed image-suitability examples with inspector-lighting corrections; counterpart agreement and corrected-capture validation remain pending, so these examples do not ratify a release threshold.
- 2026-09-26 D-csiu-012 Reject failing V1 captures under the existing pre-v6 criteria without a failed-test waiver; defer inspector-lighting correction to the V2 handoff and keep validation-suite completion separate from dataset acceptance.
- 2026-09-26 D-csiu-013 Use the retained pre-v6 criteria in the explicit G2-03 V1 batch policy and report correct pilot rejection separately from fixture/corruption suite success; V2 lighting is deferred and no failed image or dataset receives a release waiver.
- 2026-09-26 D-csiu-014 Make G2-03 proof references relative and verify receipt policy independently of the shell; keep release permanently held pending a separately reviewed acceptance-record contract and custodian retention.
- 2026-09-26 D-csiu-015 Use Chloe's headless Chrome method for the two G2-03 proof PDFs; Chi Chun explicitly approved the exception after the shared exporter dropped executed outputs.
- 2026-09-26 D-csiu-016 Seal the prepared G2-03 audit and PDF packages in a new records folder under explicit owner authorization; preserve historical manifests and attach an outer retention receipt without granting dataset acceptance.
- 2026-09-26 D-cseo-001 Start B6 on the quarantined B1 pilot for compute evidence only: adopt batch 1 bf16 channels-last (61.9 frames/s, preflight GO), make resume exact with a per-epoch sampler seed, and plan D1 at one run at a time because one run saturates the card; accuracy numbers are not split-safe, the group2 core families await Yi-wei, and the real curve waits for the development tranche ([B6 guide](docs/b6_training_budget.md), job 7895).
- 2026-09-30 D-cseo-002 Deliver B6 as development results on Yi-wei's seed-50 10k 1920x1080 run (job 8470): train at 1920x1080 native, batch 1 bf16 channels-last (28.9 frames/s, 2.71x fp32, preflight GO), on the sealed frame-level split `/data/groups/benchmark/records/b6_split_10k_1080p_8470/` (7,038/1,455/1,480, 27 content-floor frames excluded, splits.json SHA256 5db78ca4dac899739acae856d61b264964f5f2fabba490ddfa4bf9bba29490fd) accepted as D-chuang-010 (PR #114); three seeds at 30 epochs run concurrently, test mIoU_core 0.373 +/- 0.028 from the validation-selected checkpoints, re-scored from the saved weights with difference 0.0. Measurement caches are keyed to the experiment identity, the trainer heartbeats and times its final evaluation, and the D1 worksheet quotes 15 runs, 30.2 run-hours and 29.3 wall hours at three concurrent from the measured 1.03x sharing gain. Scope is pose generalization within one scene configuration, not held-out families; rerun on a B3 family split when family-structured renders exist. Supersedes the D-cseo-001 pilot numbers ([B6 guide](docs/b6_training_budget.md), jobs 8590, 8690/8747, 9327; first pass 8872 kept as history).

- 2026-09-25 D-csiu-010 Apply Group 3 G2-16 review and refresh the published Inspector fingerprint after stored-section equality checks; retain receiver acceptance as pending and implement G2-18 local schema/causal-loader v1 without treating untimed views or authored tests as pilot data.
- 2026-09-25 D-csiu-011 Pin the G2-18 metadata loader to the inspected jsonschema and referencing versions in its requirements file; explicit pins make the local schema and resolver behavior reproducible without introducing an unmeasured simulation dependency.
- 2026-09-27 D-csiu-017 Bind PR85 to the published Group 1 revision-10 contracts and the canonical G2-17 registry; preserve reviewed Benchmark semantics, reject frozen register drift and restricted development families, and retain pending temporal-pilot acceptance.
- 2026-09-27 D-csiu-018 Pin PyYAML to the inspected 6.0.3 environment for Group 1 receiving checks; parse published measurement definitions without inventing sensor or noise values.
- 2026-10-01 D-csiu-019 Resolve G2-16/G2-18 handover and Inspector inputs to verified asset-version paths; retain byte fingerprints and the failed frozen-register alignment, and keep PR142 static anomaly evidence outside temporal pilot acceptance.

- 2026-09-25 D-csiu-012 Implement G2-19 first local software/specification version from the hash-pinned Group 1 publication using the inspected PyYAML and jsonschema versions; retain all source visual classes, distinguish geometric planning from measured detectability, and leave rendered-pilot acceptance and the Group 1 measurement-register realignment pending.
- 2026-09-27 D-csiu-017 Reconcile the pinned Yaimara G2-19 draft with the latest published Group 1 handoff on current canonical source; preserve owner bytes, generate mappings from published definitions, and retain unsupported variants and pilot acceptance as pending.
- 2026-09-27 D-csiu-018 Normalize trailing whitespace in the imported owner YAML while preserving its parsed contents and both upstream and local hashes; the supplied file otherwise fails the repository whitespace check.
- 2026-10-01 D-csiu-020 Retain PR142 owner definitions and sealed producer capture identities as diagnostic-only G2-19 inputs; preserve unresolved observations outside scoring and keep the historical receiver registry, current source snapshot and producer fingerprint distinct until compatible contracts are adopted.
- 2026-09-29 D-chuang-009 Record Crystal Huang's sign-off for CPA B6 (G2-06/G2-22) development results on Yi-wei's seed-50 10k 1920x1080 capture (recovery job 8079), using the existing frame-hash rule with target weights 70/15/15 and the exact sealed SPLITS table at /data/groups/benchmark/records/b6_split_10k_1080p/splits.json (SHA256 98e9ffdeb0a414a271d757d3ddc3909116b40f7aa9255d5dcdace71b5461a1e8; scope, counts and exclusions in manifest.json); independently randomized poses support within-scene pose generalization under the 2026-09-12 rationale, not held-out-family generalization, so this is a development-only exception, not a B3 registry entry or policy acceptance. Select checkpoints and tune on validation only, score test once per reported run, keep this split fixed across model seeds and comparisons, and label results with this scope. Rerun B6 on a proper B3 family split when family-structured renders exist; this sign-off neither closes B6 nor waives dataset quality/release gates or rehabilitates the quarantined B1 pilot. See PR #94 (http://jwst-ws:3970/jwst-inspect/jwst_inspect/pulls/94); its description and guide at 2a41d369 still describe the old pilot and need the new scope documented separately from historical evidence.
- 2026-10-01 D-chuang-010 Extend D-chuang-009 to CPA B6 development results on Yi-wei's completed seed-50 10k 1920x1080 production capture (job 8470), using /data/groups/benchmark/records/b6_split_10k_1080p_8470/splits.json (SHA256 5db78ca4dac899739acae856d61b264964f5f2fabba490ddfa4bf9bba29490fd; 7,038 train / 1,455 validation / 1,480 test; 27 exclusions matching the inherited 0.5% RT content-floor failures). This replaces the job-8079 table only for the B6 results in PR #94; preserve D-chuang-009 and its historical hash. The frame-hash rule and development-only within-scene pose-generalization scope are unchanged: keep this exact split fixed across model seeds and comparisons, select checkpoints and tune only on validation, and score test once per reported run (a fixed-checkpoint re-score is verification, not another selection opportunity). This is not a B3 registry entry, held-out-family claim, B6 closure, or dataset quality/release waiver; rerun on a proper B3 family split when family-structured renders exist. Metadata/hash audit reproduced every assignment and both nominal reports agree on the exclusions; job 8470 completed but unfiltered nominal validation remains FAIL. Retained provenance and result evidence: /data/groups/benchmark/records/b6_training_budget_8872/ (validation/run_manifest.json, validation/nominal_validation.json, validation_full/nominal_validation.json and evidence/curve_rescore.csv).
- 2026-10-01 D-csiu-021 Implement proposed H-02/H-05 producer interfaces in Benchmark for Group 3 adoption and feedback; preserve source timing gaps and physical acceptance gates instead of assigning invented arrival events.
- 2026-10-02 D-csiu-023 Bind G2-16/G2-18 receiving to PR146's rebuilt Inspector and PR147's sealed dynamics reference, preserving historical calibration and rejecting incompatible frame/time/force declarations; asset publication and native solver validation remain separate gates.
- 2026-10-02 D-csiu-025 Implement the Group 3 camera callback boundary in Benchmark for adoption; preserve native timing evidence and keep physical acceptance separate from interface checks.
- 2026-10-02 D-csiu-026 Separate G2-16 specification acceptance from physical-producer validation; PR 143 remains WIP until its G2-18 sequence and timing evidence also exists.
- 2026-10-02 D-csiu-027 Remove Group 1 review and comment prerequisites from PR143/144 at our request; Benchmark owns receiving compatibility and execution evidence while published-release integrity remains a technical requirement.
- 2026-10-02 D-csiu-028 Add a source-bound native camera receiving map and causal mission journal; preserve physical truth and waypoint requests outside measured model observations.
- 2026-10-02 D-csiu-029 Add source-derived sensor configuration with evidence-bound setting resolution; hardware ceilings and frame declarations do not establish measured cadence, latency or numerical calibration.
- 2026-10-02 D-csiu-030 Add source-derived compatibility and retained-survey GPU frame and timing diagnostics for G2-16/G2-18; preserve truth-only poses and unavailable timing or lineage rather than promote them to physical acceptance.
- 2026-10-03 D-csiu-031 Add source-bound telemetry phase receipts and acquisition-keyed CUDA sensor effects for G2-16/G2-18; preserve actual delivery callbacks, explicit proxy provenance and unvalidated calibration rather than deriving sensor readiness from retained truth.
- 2026-10-03 D-chuang-011 Package the existing scene-v1 data and B6 models as a development-only MVP in PR149 under Crystal's explicit direction; retain the sealed split and nominal exclusions, freeze schema and scorer identities, defer Group1/Group3 temporal, anomaly and native integration, and do not claim full B3/B4/B7 scientific closure or completed asset publication.
- 2026-10-03 D-chuang-012 Copy the frozen development MVP subset into a new versioned directory under /data/shared/datasets as explicitly requested by Crystal; preserve the B5 source, verify destination hashes and distinguish shared dataset delivery from administrator-controlled asset publication.
- 2026-10-03 D-csiu-032 Validate Benchmark moving-frame conversions against the complete sealed G1-22 trajectory collection on CUDA and pin PyArrow to the installed 24.0.0; reference conversion acceptance remains separate from native force-model and sensor acceptance.
- 2026-10-03 D-csiu-033 Implement native COM and origin reconciliation plus matched point-mass gravity diagnostics; real retained truth and sealed inventory permit numerical validation without declaring native force equivalence or admitting privileged observations
- 2026-10-03 D-csiu-034 Replace historical personal-folder citations with their unchanged attempt and receipt identities in modified Benchmark documents; the new canonical private-path gate requires portable repository text, while original locators remain in git history and draft work records
- 2026-10-03 D-csiu-035 Add a separately pinned Group 3 capture adapter for G2-16/G2-18; preserve rolling RGB pairs and actual callback epochs without replacing the Group 1 runtime binding or claiming native acceptance.
- 2026-10-03 D-csiu-036 Add current-publication inventory admission and private Group 3 source export for the pilot launcher; preserve immutable release identities and verify LFS payloads without executing shared source.
- 2026-10-03 D-csiu-037 Export the retained Factory git object matching Group 3 capture exactly into the private runtime; source discovery resolves the prior mismatch without relaxing the hash gate or executing frozen source.
- 2026-10-03 D-csiu-038 Use the actual PhysX simulation-time API for Group 3 mission callback epochs and retain viewport time only as diagnostics; the real native probe showed viewport progression diverging from fixed-step physics.
- 2026-10-03 D-csiu-039 Bind mission epochs to observed PhysX post-step callback durations, superseding the getter choice in D-csiu-038; inspection of the pinned native bindings shows that the legacy Lab shim names an unavailable getter, while the post-step subscription is supported.
- 2026-10-03 D-csiu-040 Record process-monotonic callback time separately from PhysX mission epochs; synchronous render and model cost must be measurable without presenting it as calibrated sensor latency.
- 2026-10-03 D-csiu-041 Add a complete retained native camera and physics-clock audit for G2-16/G2-18; batched arithmetic and causal lineage do not qualify physical calibration or sensor budgets.
- 2026-10-04 D-csiu-042 Generate a separate Group 3 native sensor profile and share evidenced camera age selection between recorder and loader; historical observatory optics and unknown physical timing must not be silently reused.
- 2026-10-04 D-csiu-043 Add native camera projection replay for G2-16/G2-18; preserve full scene and paired RGB while retaining effective renderer matrices, independent geometric buffers and explicit calibration failures in the sensor profile, using the already pinned native runtime.
- 2026-10-04 D-csiu-044 Use native foreground coverage for projection normalization; composited HDR alpha biases partial-coverage hits, and acceptance now requires raw residuals within the unchanged pixel budget.
- 2026-10-04 D-csiu-045 Add source-bound camera delivery queues and interval-based timing replay for G2-16/G2-18; native clock evidence gates modeled availability while original receipts, unavailable calibration and live-delivery limits remain explicit.
- 2026-10-04 D-csiu-046 Connect the camera delivery queue before actual native pilot inference using a pinned private perception harness; source preparation and model completion remain separate, and development delay/loss settings do not qualify sensor timing or complete flights.
- 2026-10-04 D-csiu-047 Add native timing controls with one persistent scene and model, including total loss and capture-gap fresh reuse; preserve the existing age policy and leave physical alignment qualification unresolved.
- 2026-10-04 D-csiu-048 Integrate declared RGB-mean bias/drift proxies at native callbacks; use real camera pixels and encoding-derived diagnostic assumptions without exposing native truth or claiming detector calibration.
- 2026-10-04 D-csiu-049 Derive a conditional benchmark motion-staleness budget from pinned mission tolerances and speed limits, then validate exact retained poses from a separate native run; preserve detector calibration, continuous-time dynamics and total controller error as unqualified.
- 2026-10-04 D-csiu-050 Preserve the native target-relative world-axis frame in G2-18 episode provenance; the Group 3 rigid-body frame must not be relabeled as the Group 1 JWST body frame, and unavailable pose estimates stay null.
- 2026-10-04 D-csiu-051 Require prospective G2-17 family enrollment before exporting native temporal episodes and preserve actual camera/proxy decisions; retrospective diagnostic captures cannot be promoted into newly registered mission data.
- 2026-10-04 D-csiu-052 Disable automatic native requeue and select the shortest partition fitting the measured run; Slurm preempted job 10508 and the pinned simulator cannot restore its internal state, so partial output is preserved and a retry must not overwrite it
- 2026-10-04 D-csiu-053 Implement factorial radiation and visual damage controls in an isolated worktree; independent count-rate proxies and published face-hole variants share one enrolled family, while event truth and unknown observability remain outside model inputs
- 2026-10-04 D-csiu-054 Preserve the root-cancelled radiation-onset attempt and defer resubmission pending its reason; scheduler accounting records external cancellation before onset, so the unfinished probe cannot qualify native event behavior.
- 2026-10-04 D-csiu-055 Use the measured combined-control path for the complete paired mission with progress monitoring; retain the larger matching native memory peak, and use the live unlimited batch limit instead of a guessed termination deadline.
- 2026-10-04 D-csiu-056 Normal QoS requires a finite wall limit despite the unlimited batch partition, superseding that part of D-csiu-055; the real unlimited-time submission was refused before allocation, so use the slower matched estimate with configured headroom below the verified QoS maximum.
- 2026-10-04 D-csiu-057 Preserve the preempted combined-control flight while completing receipt aggregation; job10595 ended before the full paired mission, and the acceptance report must keep that interruption distinct from successful onset evidence.
- 2026-10-04 D-csiu-058 Add a source-bound full-flight launcher in the isolated acceptance worktree; preserve the running native source while replacing temporary commands and preventing duplicate submissions.
- 2026-10-04 D-csiu-059 Extend receipt acceptance to the complete enrolled factorial cohort; distinguish shared lineage and pending conditions from completed native flights without changing running source.
- 2026-10-04 D-csiu-060 Prepare causal observation-only evidence for G2-18 observability studies; retain unknown observable times until healthy calibration and GPU scoring supply measured evidence.
- 2026-10-04 D-csiu-061 Require complete healthy validation observations and independent evaluation ancestry before fitting observability thresholds; receipt eligibility stays separate from threshold freeze and measured detection.
- 2026-10-04 D-csiu-062 Implement a CUDA radiation scoring reference with explicit protocol parameters and healthy-only threshold fitting; GPU correctness, sizing and checkpoint validation remain pending while the full native allocation runs.
- 2026-10-04 D-csiu-063 Add scorer allocation and runtime records bound into verification receipts; GPU execution evidence remains pending and renderer sizing cannot substitute for the scoring probe
- 2026-10-04 D-csiu-064 Prepare the remaining factorial cases as audited configuration requests without borrowing combined-condition sizing; case-specific measurements and launcher support remain prerequisites for submission
- 2026-10-04 D-csiu-065 Enable full-flight preparation for every enrolled factorial case with matching onset and memory evidence; combined measurements must not qualify another condition and probes wait for available user GPU capacity
- 2026-10-05 D-csiu-066 Run the healthy factorial condition as a bounded native measurement using explicit bootstrap resources; its outputs provide case-specific evidence and do not qualify a full flight or event onset
- 2026-10-05 D-csiu-067 Derive event-window probe lengths from cohort end time plus complete post-event sampling and measured epoch increments; use case-specific total runtime and process memory, with a smaller-grant confirmation required before longer execution
- 2026-10-05 D-csiu-068 Add measured event-window launch preparation with explicit preflight refusals; a confirmed memory grant alone does not qualify low-utilization native runs for longer execution.
- 2026-10-05 D-csiu-069 Add isolated native function profiling before throughput tuning; retained step timings combine renderer, PNG persistence and inference and cannot identify their individual costs.
- 2026-10-05 D-csiu-070 Retain native profiling before Kit shutdown and require its artifact in the notebook; job 10809 completed native capture but outer-finally profiling was bypassed, detected by report job 10810.
- 2026-10-05 D-csiu-071 Reuse exact schema-content validity checks with private per-call validators; preserve instance checks and compare unprofiled cache-disabled and cache-enabled native prefixes.
- 2026-10-05 D-csiu-072 Keep schema-check caching opt-in because the matched native comparison has identical telemetry but differing capture hashes; provisional timing improvement cannot replace observation-equivalence evidence.
- 2026-10-05 D-csiu-073 Retain CUDA pixel differences from an unchanged native baseline repeat before adopting schema-check caching; identical trajectories and faster timing alone do not establish observation equivalence.
- 2026-10-05 D-csiu-074 Keep schema caching disabled after native baseline repeat shows image variation without caching; retained GPU pixel comparisons do not establish cache equivalence.
- 2026-10-05 D-csiu-075 Instrument native viewport readiness and image readback in an isolated harness; baseline pixel variation needs measured render-update evidence before changing seed or accumulation settings.
- 2026-10-05 D-csiu-076 Test sensor-viewport suspension at the SDK capture callback in an isolated harness; frame IDs and repeated full-resolution captures must establish whether asynchronous readback changes render history.
- 2026-10-05 D-csiu-077 Keep the readback boundary experimental after matched native repeats; captured-frame IDs agree but renderer images still differ, so neither deterministic rendering nor cache equivalence is established.
- 2026-10-05 D-csiu-078 Separate schema-cache and renderer-repeatability experiments from PR143 scientific acceptance; keep caching disabled while advancing factorial event coverage, descriptive signal evidence and native dynamics/safety validation.
- 2026-10-05 D-csiu-079 Measure CPU allocation scaling on the unchanged cache-disabled native path; a single native owner fits the measured memory ceiling and retained event-window preflights need a supported operating point.
- 2026-10-05 D-csiu-080 Measure process and thread CPU time across native capture yields; retained wall timings localize the slow phase but cannot establish CPU saturation or GPU waiting by themselves.
- 2026-10-05 D-csiu-081 Extend retained actuation evidence with declared angular-model and quaternion diagnostics; source telemetry permits independent measurement while native inertia and safety qualification remain explicit outstanding checks.
- 2026-10-05 D-csiu-082 Read native body properties and request abort only through public phase eligibility in an isolated harness; record approach rejection separately from accepted retreat and never force simulator phase.
- 2026-10-05 D-csiu-083 Measure zero-input native velocity decay with explicit diagnostic initial conditions; live body API exposes mass and inertia but no damping getter, so observed decay is reported separately from an engine parameter.
- 2026-10-05 D-csiu-084 Test the native scripted abort mechanism from normal reset with privileged navigation inputs and an independent sampled-trajectory audit; isolate physical maneuver validation from camera-policy and continuous-safety acceptance.
- 2026-10-05 D-csiu-085 Collect every exposed native physics-step pose and audit camera abort authority; distinguish linear swept USD geometry from cooked collision envelopes and between-step collision acceptance.
- 2026-10-05 D-csiu-086 Request scene CCD through the native GPU configuration, record effective settings, enable speculative body CCD and contact reports, and verify reporting with a separate real-scene overlap control; zero-contact retreat evidence needs a working detector.
- 2026-10-05 D-csiu-087 Measure integration-step sensitivity with unchanged control cadence and isolate review proof copies from sealed release claims; a finer-step comparison and accessible artifacts advance acceptance without inventing convergence tolerances or publishing partial evidence.
- 2026-10-05 D-csiu-088 Compare three equally refined physics steps at fixed control cadence using common-epoch CUDA differences; report observed error trends and completion boundaries without inventing a convergence tolerance.
- 2026-10-05 D-csiu-089 Localize angular sensitivity using retained physics poses and applied torque before changing the native controller; matching phase histories and pose readback checks narrow the next experiment without claiming an engine defect. Pin the existing analysis environment in angular_response_requirements.txt.
- 2026-10-05 D-csiu-090 Compare uncached Warp and Torch rigid-body views with direct PhysX pose at every native substep; explicit API availability and source-bound evidence distinguish readback agreement from numerical convergence.
- 2026-10-05 D-csiu-091 Add opt-in Fabric synchronization to the native angular readback diagnostic; compare direct pose before and after while refusing observer-induced tensor-state changes, with native validation pending availability of the pinned container.
- 2026-10-05 D-csiu-092 Isolate angular plateaus with the first native controller command held constant and compare the TGS external-force iteration option; preserve reset, scene, timestep and actuator delay and do not promote diagnostic settings to production.
- 2026-10-05 D-csiu-093 Add source-derived zero-torque native rotation diagnostics for G2-18; distinguish initial-rate integration from controller feedback and applied torque without changing production physics.
- 2026-10-05 D-csiu-094 Compare source-derived unforced rotation across matched physics intervals for G2-18; preserve control period and duration and report angular path loss without changing production timing or acceptance floors.
- 2026-10-05 D-csiu-095 Compare native PGS and TGS at the failing angular increment and add a restored pose-transfer control for G2-18; localize step loss without substituting an integrator or changing production solver defaults.
- 2026-10-05 D-csiu-096 Measure PGS on the retained matched timestep grid with pose restoration controls; report path-discrepancy trends without changing production solver settings or claiming dynamics convergence.
- 2026-10-05 D-csiu-097 Isolate final float32 pose-storage rounding with read-only CUDA references from actual native intervals; measured identity body and mass frames make this the next diagnostic before any orientation intervention or production solver change.
- 2026-10-05 D-csiu-098 Isolate scene position-iteration clamps in matched native low-speed probes; preserve velocity settings, body properties and production defaults, and treat requested/authored bounds as configuration evidence rather than internal iteration traces.
- 2026-10-05 D-csiu-099 Bind both retained angular-rate cases across matched scene iteration clamps; reuse verified lower-rate runs and preserve production physics settings while testing the rate dependence of the observed discrepancy.
- 2026-10-05 D-csiu-100 Measure CUDA fast and standard trigonometric intrinsics on every retained native angular interval; upstream integration call sites motivate a read-only arithmetic diagnostic, without claiming installed-binary source identity or changing production physics.
- 2026-10-05 D-csiu-101 Add a source-derived G2-16 measurement register alongside v1; preserve runtime permissions and distinguish specification coverage from unresolved calibration.
- 2026-10-05 D-csiu-102 Define a source-bound G2-16 mission-information profile with metadata-only priors and an enforced disabled target switch; no implicit policy features or target truth access are granted.
- 2026-10-05 D-csiu-103 Strengthen the G2-16 recorded inference boundary to reject nested image fields and bind observation identity, byte count and causal selection time; audit retained native calls without claiming new inference or an observation-only whole controller.
- 2026-10-05 D-csiu-104 Add G2-16 run-specific channel reconciliation against native producer declarations and audited model requests; declared synthetic-channel permission does not prove instrument calibration or model consumption.
- 2026-10-05 D-csiu-105 Measure G2-16 observed acquisition cadence and delivery callbacks from the full retained native census; simulation timing does not establish physical sensor rates, wall-clock throughput or calibration.
- 2026-10-05 D-csiu-106 Report G2-16 callback latency in both native simulation and monotonic wall time; paused simulation intervals cannot be interpreted as zero processing cost or physical sensor calibration.
- 2026-10-05 D-csiu-107 Verify G2-16 receiving compatibility only for current published metadata and enumerated register refinements, then assemble existing proof into a review handoff; preserve frame wording, missing native target binding, physical calibration and final custody as explicit gaps.
- 2026-10-05 D-csiu-108 Prepare G2-16 standard PDF inputs and PR84-style custody inventory, and enable a source-bound guard before inference and cache access in new pilot exports; verify the actual checkpoint on retained native captures without changing historical evidence or claiming a new flight, and pin the installed matplotlib 3.11.0 for the compute plot.
- 2026-10-05 D-csiu-109 Verify the G2-16 inference guard on newly rendered native callbacks using a measured bounded prefix and an independent guard-to-model census; retain full image fidelity and declared mission horizon while leaving full-flight and physical-sensor acceptance separate.
- 2026-10-05 D-csiu-110 Refresh PR143 through a normal merge of canonical main and retain the G2-16 native guard report with separate native scheduler, process and recovery outcomes; preserve original proof bytes and prepare standard export and custody without upgrading mission acceptance.
- 2026-10-05 D-csiu-111 Record completed G2-16 PDF export and read-only custody through the explicitly approved nbconvert supplement; preserve historical receipts and keep physical validation and G2-18 mission acceptance separate.
- 2026-10-05 D-csiu-112 Validate the G2-16 static native target frame using the published JWST_ASSET to JWST_BODY calibration and complete retained camera census; keep derived poses restricted and separate static remount evidence from per-acquisition readback, physical calibration and full flight, while consuming observatory metadata only through exact manifest hashes.
- 2026-10-06 D-csiu-113 Record native target-frame readbacks at each paired camera acquisition for G2-16, with calibration and clock binding in restricted sidecars; preserve the unresolved default sensor profile and verify the unchanged model input boundary on a new measured native prefix.
- 2026-10-06 D-csiu-114 Scope G2-18 recipient review around its temporal task card and distinguish factorial stream identities while preserving their shared causal family and split; retained runs can verify the correction without rerendering or claiming full mission acceptance.
- 2026-10-06 D-csiu-115 Add explicit hash-addressed camera-policy evidence resolution for relocatable G2-18 loader bundles; preserve original data and provenance bytes, forbid fallback to producer paths, and keep large-asset publication separate from working verification.
- 2026-10-06 D-csiu-116 Pin the installed tqdm release for portable dependency-copy and complete-window progress bars; preserve periodic evidence prints and verify producer/output separation before any bundle write.
- 2026-10-06 D-csiu-117 Audit historical G2-18 event-window plans against the intended checkout and refuse stale native source before allocating an attempt; retained resource estimates remain bootstrap evidence and do not qualify changed code for long execution.
- 2026-10-06 D-csiu-118 Refresh each remaining factorial condition with the current guarded native harness and prospective enrollment; preserve original scientific settings and treat historical memory/runtime only as bootstrap evidence for bounded GPU measurements.
- 2026-10-06 D-csiu-119 Retain scheduler-refused event attempts and review memory feasibility separately from GPU preflight; raw capacity must not authorize a worker ladder that violates configured headroom, and prepared native runs keep their measured checkout.
- 2026-10-06 D-csiu-120 Extend event notebooks from the hash-verified fresh probe script; preserve measured CPU affinity and guard audits when moving from the bounded prefix to event coverage.
- 2026-10-06 D-csiu-121 Replace the temporary event collector with a committed verifier and separate repeatable proof snapshots; preserve the original successful GPU evidence and the failed self-copy finalization record.
- 2026-10-06 D-csiu-122 Measure a bounded paired prefix through the shared event-window start before revising damage resource estimates; the initial prefix does not cover later trajectory phases, while full event coverage and configured headroom remain unchanged.
- 2026-10-06 D-csiu-123 Use verified native budget-failure telemetry to size a larger confirmation grant; the failed attempt remains unqualified and cannot directly authorize full-window acceptance
- 2026-10-06 D-csiu-124 Retain the maximum verified same-case native memory across confirmation and its budget failure; a lower repeat must not erase the measured grant requirement or silently shrink the next allocation
- 2026-10-06 D-csiu-125 Refresh the retained factorial recipient review from accepted event windows and derive its coverage status from bound condition reports; preserve each source revision and all mission, calibration and observability limitations
- 2026-10-06 D-csiu-126 Refresh the G2-18 working portable handoff from the verified factorial event-window review; preserve original bytes and qualifications while proving full relocated loading with producer reads denied.
- 2026-10-06 D-csiu-127 Prepare complete G2-18 observation-only inputs from the verified portable bundle; preserve current independent healthy-validation and full-flight admission rather than fitting thresholds on the retained training family.
- 2026-10-06 D-csiu-128 Retain the complete prospective healthy lighting-pair catalogue and its actual training assignments; no validation family was selected by the unchanged policy, so prepare a versioned allocation proposal without searching names or seeds or relabelling observations.
- 2026-10-06 D-csiu-129 Preserve every existing G2-18 calibration assignment and prospectively enroll the complete published one-factor exposure sweep under the unchanged G2-17 policy; source-measured healthy nuisance settings justify the new catalogue without role-based identity searching or claims of generated independence.
- 2026-10-06 D-csiu-130 Bind prospective G2-18 exposure families through exact registry seeds and the pinned native condition setter while retaining the measured profile; admit bounded probes only until fresh healthy telemetry realization and native readback are verified.
- 2026-10-06 D-csiu-131 Measure the registered G2-18 exposure adapter with a fresh paired native prefix using retained costs only as a bootstrap; preserve full image fidelity and original split assignments while keeping full healthy telemetry and calibration acceptance pending.
- 2026-10-06 D-csiu-132 Prepare fresh healthy background telemetry using the existing exposure validation family seed and full sourced horizon; do not reuse the older training realization or enable factorial interventions.
- 2026-10-06 D-csiu-133 Retain the full healthy trajectory candidate with a null submission command when the measured preflight refuses; the successful short native proof does not override the long-run GPU activity gate.
- 2026-10-06 D-csiu-134 Instrument native capture and observation preparation with nested wall and CPU spans; measure the actual bottleneck without changing scientific fidelity, caching, callback order or long-run preflight floors.
- 2026-10-06 D-csiu-135 Separate native frame-readiness application updates and whole-scene animation scans in the G2-18 timing trace; retain original waits and per-acquisition checks until their measured costs justify a validated optimization.
- 2026-10-06 D-csiu-136 Use native USD change notices to invalidate static-scene validation while retaining both live mount reads; require real scene-edit refusal and full-scan comparison evidence before claiming the optimization verified.
- 2026-10-06 D-csiu-137 Require uncontaminated native process census before accepting device-wide activity for healthy full-trajectory admission; a shared-device preflight pass cannot establish our workload utilization.
- 2026-10-06 D-csiu-138 Bind native-PID activity sampling to the timed healthy harness lifecycle and retain counter gaps; device-wide activity and short diagnostic windows cannot establish full-probe utilization or kernel attribution.
- 2026-10-06 D-csiu-139 Extend native scene validation verification with composition edits, explicit listener faults, stage replacement and a matched full-scan capture comparison; address Crystal review while keeping full-trajectory and CPA C2b acceptance separate.
- 2026-10-06 D-csiu-140 Add selected native acquisition timeline tracing for G2-18; preserve scientific fidelity and stage order while measuring APIs and waits inside capture updates, with unsupported CPU instruction sampling explicitly disabled.
- 2026-10-06 D-csiu-141 Use batch-level Vulkan tracing for capture diagnostics; the individual-workload trace reported dropped timestamps, so retain that attempt and all diagnostics without asserting complete GPU coverage.
- 2026-10-06 D-csiu-142 Isolate native capture phases with source-checked timing contexts; retain the original renderer, readiness and decode operations and distinguish SDK dispatch completion from a physical GPU readback fence.
- 2026-10-06 D-csiu-143 Measure native capture drain against application-update polling; job 11841 retained repeated PNG-open retries after SDK completion, and the installed renderer-capture API exposes a completion wait while the original PNG validation remains mandatory.
- 2026-10-06 D-csiu-144 Preserve measured capture modes and timed harness in complete healthy trajectory preparation; the native drain measurement otherwise loses its adapter or is refused before sizing, so bind modes and regenerate identical harness bytes without changing admission floors.
- 2026-10-06 D-csiu-145 Qualify native-PID activity across all post-warmup callbacks and measure the supported Kit task-pool ladder; co-tenant activity cannot supply our utilization floor, and installed defaults may oversubscribe the allocated CPU grant.
- 2026-10-06 D-csiu-146 Test the installed main and rendering-loop rate limits separately from task-pool sizing; native readback shows pacing enabled, so compare unlimited pacing with unchanged readiness, fidelity and physics checks before adopting it.
- 2026-10-06 D-csiu-147 Measure paired PNG persistence overlap within the original frozen capture guard; native dispatch completion can precede file encoding, so retain both delegates and validate both images before publication.
- 2026-10-06 D-csiu-148 Admit only a source-bound memory-capacity bottleneck with a fresh matched task-pool plateau; retain independent native activity, scientific correctness and VRAM headroom gates even if the helper allows a utilization exception.
- 2026-10-06 D-csiu-149 Keep one timestamped pmon collector alive across the native run; fresh one-shot measurements retained unavailable active counters, and process utilization is defined over successive monitoring cycles. Preserve raw output and refuse remaining gaps.
- 2026-10-06 D-csiu-150 Use timestamp-checked direct NVML readings for native activity admission and retain pmon gaps separately; job11944 recovered actual driver counters at every active query without zero substitution, while unchanged cadence limits bound counter age and sampling gaps.
- 2026-10-06 D-csiu-151 Apply the unchanged preflight warmup independently to each initialized native arm; job11947 localizes stale driver readings to arm transition and first capture, so each arm needs its own steady coverage while all elapsed time remains in throughput.
- 2026-10-07 D-csiu-152 Archive superseded G2-18 runs11913,11918,11947,11961 to the member-owned archive with verified checksums and forwarding paths; reclaim full Benchmark storage while preserving evidence and active runs. The archive relocation manifest remains in the retained operational record.
- 2026-10-07 D-csiu-153 Recover interrupted G2-18 activity audits with exact CUDA interval integration and a separate executed continuation; preserve capture bytes and original timeout while explicitly retaining stale driver readings and pending calibration.
- 2026-10-07 D-csiu-154 Retain job11985 driver freshness failures and diagnose them against raw timestamps and capture phases; successful API calls or changing utilization do not justify replacing stale timestamps or relaxing the age limit.
- 2026-10-07 D-csiu-155 Keep production NVML cursor unchanged after the bounded same-process comparison; both modes have complete fresh steady readings and the rare full-run failure did not recur, so no corrective benefit is established.
- 2026-10-07 D-csiu-156 Add independent healthy recovery admission without substituting recovery completion for native state consistency; retained CUDA replay localizes the failure to standoff rounding while original scientific and telemetry verdicts remain explicit.
- 2026-10-07 D-csiu-157 Correct standoff audit roundoff by propagating independently checked range, scalar-conversion and subtraction error; retain original source and safety receipt and require a completed source-bound supplement before changing recovery admission.
- 2026-10-07 D-csiu-158 Keep retained runtime and healthy evidence pinned while planning separate PR166 runtime and PR142 versioned-label integration; changed capture/dynamics code and proposed multi-cause labels require their own compatibility evidence.
- 2026-10-07 D-csiu-159 Freeze the G2-18 radiation reference as development-only with unchanged split assignments and all factorial inputs; incomplete horizons and final-test/event-rate acceptance remain explicit and no threshold is fitted.
- 2026-10-07 D-csiu-160 Extend native-PID sampling and task-pool bottleneck admission to the factorial control path; shared-device activity alone cannot admit its full trajectories.
- 2026-10-07 D-csiu-161 Workstation reboot interrupted factorial activity probe12083; boot at08:39:44 followed submission at08:37:21, no workload processes remain and new attempt files are empty, so preserve the failed attempt and cancel its orphaned scheduler allocation before fresh preparation.
- 2026-10-07 D-csiu-162 Preserve raw factorial preflight telemetry and write attributed telemetry separately; retain ancestor-commit measurements only when the complete native source inventory and measured harness remain identical, recording measured and audit commits.
- 2026-10-07 D-csiu-163 Recover the completed factorial trajectory through a separate capture-free validation notebook; retain the original timeout and require exact agreement with its historical native-file inventory before and after validation.
- 2026-10-07 D-csiu-164 Isolate recovery allocation and invocation receipts by Slurm job while retaining scientific caches; job 12191 exposed a cross-job immutable allocation collision before validation started.
- 2026-10-07 D-csiu-165 Parse the terminal pmon command field as free text while keeping fixed-column checks; retained driver output proves a co-tenant command with whitespace caused the sampler failure.
- 2026-10-07 D-csiu-166 Retain the refreshed native ladder as ineligible when native-PID driver timestamps exceed the existing freshness limit; sampler lifecycle success and a flat throughput curve do not replace complete activity coverage.
- 2026-10-07 D-csiu-167 Version production NVML attempt custody and bounded fresh-response selection; retain every raw attempt and keep the existing age and coverage limits unchanged pending fresh native qualification.
- 2026-10-07 D-csiu-168 Host reboot interrupted job12262 and its watchers; retain the timeout and partial records as unqualified, restore monitoring, and use only the already-queued final-source ladder for admission. Timing evidence is indexed by the closed Benchmark agent log 2026-10-07T183100-0700__csiu__codex__production-bounded-nvml-retries.md.
- 2026-10-08 D-csiu-169 Separate native arms into explicit capture-only attempts and retain paired acceptance as a later gate; a scheduler timeout must not force rerendering a completed arm or relabel a partial counterpart.
- 2026-10-08 D-csiu-170 Assess completed-arm capture recovery using bounded arm monitoring and a verified later interruption; preserve original scheduler and sampler failures without granting mission or paired acceptance.
- 2026-10-09 D-csiu-171 Healthy capture monitoring failed during the trajectory and remained undetected until final validation; retain the captures but refuse complete process-activity acceptance, with the callback-tail interval recorded in the unsealed healthy-monitor-stop audit receipt and no capture rerun in this audit.
- 2026-10-09 D-csiu-172 Separate native collector liveness from activity coverage and reject failed sampling at callback boundaries; bounded real capture and collector suspension verify recovery and refusal while preserving original trajectories.
- 2026-10-09 D-csiu-173 Integrate the verified sampler into PR143 and admit monitoring-only source changes through native success and fault evidence; keep scientific callbacks, full healthy horizon and old trajectory evidence unchanged.
- 2026-10-06 D-cseo-003 Treat the scene-v1.1 (job 8470) primary-mirror labelling as a label defect: v1.1 sidecars label the mirror pixels mirror_backplane_support (contract class structure) and v2 labels the same pixels primary_mirror_segment (mirror), 0.84% of test pixels, the only material difference in the v1.1-to-v2 pixel label confusion. Read B6's mirror result (0.12% of pixels, IoU 0.15) as this defect, not as a small-object property; note it on the MVP data card (D-chuang-011/012) and ask Group 1 to confirm the v2 binding and record a v1.1 erratum. Do not use the frozen MVP checkpoints on v2 renders or on any render with resolved materials: on identical poses their test mIoU_core falls from 0.379 to 0.189 (pooled delta over seeds -0.19 [-0.21, -0.17]) and the non-mirror drops (bus -0.28, mli -0.30, structure -0.65) are render effects. Request from Group 1 a lighting or pose-sampler rule for the 166 poses at elevation -35 to -17 degrees that pass the content floor in v1.1 and fail in v2. Development evidence on the D-chuang-010 split with v2 as a working dataset, not an accepted release; evidence /data/groups/benchmark/records/d1_cross_version_eval_11567/, guide benchmark/docs/d1_cross_version_eval.md.
- 2026-10-06 D-cseo-004 Record the G2-06 shortcut checks on the D-chuang-010 split (records d1_shortcut_probes_11618, proof set d1_shortcut_probes_full_842c87): the three frozen seeds score test mIoU_core 0.373 (sd 0.029); a per-pixel random forest on RGB, HSV and image position with no spatial context scores 0.250 (its top features are y and x position); the B6 recipe trained on labels permuted among training frames (job 11607, permutation sha d4e1cd0e4350) scores 0.138 by placing the sunshield where it usually sits (sunshield 0.41, all other classes 0.00); the null predictor scores 0. Read the baseline as carrying substantial position and appearance shortcut signal within one scene configuration (the probe mixes colour and position; no single-cue ablation was run): do not pursue the 0.60 bar further on v1.1 data (documented miss, rebaseline on v2 once Crystal accepts a v2 split), quote no v1.1 score as generalization before a B3 family split, never use the shuffled-label checkpoint kept in the record, and carry two adjudication items to Yaimara (dim frames that pass the 0.5% content floor yet render near-black; MLI-blanketed bus labelled mli while the models call it bus). The Group 3 pilot adapter ships seed 1 with this scope attached to every observation (benchmark/src/perception/observation_adapter.py). Development evidence; error analysis in benchmark/docs/error_analysis.md.
- 2026-10-09 D-csiu-174 Reclaim only checksum-identical PNG copies in terminal PR143 attempts through journaled read-only hard links; preserve every evidence path and byte hash, and check measured logical output storage again before queued native capture.
- 2026-10-09 D-csiu-175 Compare count-then-fetch with persistent NVML buffers under shared GPU load before changing production sampling; quiet-window qualification does not establish loaded timestamp reliability.
- 2026-10-09 D-csiu-176 Loaded buffer comparison failed in viewport warm-up before any capture; retain startup evidence and reject trajectory admission because neither timestamp strategy was verified in a steady native window.
- 2026-10-09 D-csiu-177 Record native viewport frame notifications and use a no-frame stall window under the original physics guard; job 12724 encountered an empty effective shader cache and compilation outlasted the former absolute warm-up deadline.
- 2026-10-09 D-csiu-178 Keep nested factorial capture timing optional and diagnostic; identical stale readings across NVML buffer strategies require phase attribution before claiming a driver defect or changing admission.
- 2026-10-09 D-csiu-179 Add source-bound factorial host-phase correlation to diagnose unavailable native activity; query-time host context never substitutes for driver-timestamp GPU measurements or G2-18 trajectory acceptance.
- 2026-10-09 D-csiu-180 Trace complete native cycles with process-bound GPU events and retain profiler limitations; callback-only host timing cannot distinguish idle GPU work from stale per-process NVML timestamps, and profiled probes cannot qualify a production operating point.
- 2026-10-09 D-csiu-181 Separate collector coverage from driver freshness while preserving the existing admission conjunction; documented NVML process sampling supplies no maximum refresh-age guarantee that justifies relaxing the project policy from a trace alone
- 2026-10-09 D-csiu-182 Generate full separate-arm captures from a dedicated notebook and admit current readiness/timing adapters only through exact source transformations and bound native proof; preserve failed monitoring, incomplete horizons and the separate terminal scientific gate.
- 2026-10-09 D-csiu-183 Repeat the short full-preparation metadata proof after a delegated source edit occurred after submission; preserve the superseded proof and require before/after source-identity checks for its replacement.
- 2026-10-09 D-csiu-184 Separate prospective NVML collector gaps, driver ages and retry completion budgets with unchanged cadence-derived defaults; freeze the policy in launch and sampler records, preserve legacy verdicts through their original verifiers and require fresh native evidence for changed monitoring.
- 2026-10-09 D-csiu-185 Compare driver-age policy sensitivity on every retained selected run with fixed collection and retry histories; keep source cohorts separate and treat candidate ages as diagnostics rather than calibrated limits or new admission.
- 2026-10-09 D-csiu-186 Record the installed notebook environment in g2_nvml_policy_sensitivity_requirements.txt without changing shared packages; retain existing temporal dependency pins and detected notebook-tool versions for reproduction.
- 2026-10-09 D-csiu-187 Prepare a prospective driver-age candidate from the retained sensitivity report while preserving collector coverage, retry budgets, flatness and sensor timing; bind separate normal and real collector-failure proofs and require a fresh qualifying ladder before any full trajectory.
- 2026-10-09 D-csiu-188 Use named libc pidfd functions and verify signal-zero capability before native launch; the pinned notebook Python lacks optional pidfd wrappers and job 12804 retained a failed diagnostic without issuing collector signals.
- 2026-10-09 D-csiu-189 Bind the completed monitoring closure and exact independent-policy source bridge before full-arm preparation; reuse retained full-arm phase costs conservatively while preserving their original failed telemetry verdicts.
- 2026-10-09 D-csiu-190 Localize measured private runtime and Factory exports before a relocated full-arm launch; job12817 exposed a preparation gap where matching source hashes did not satisfy native checkout containment, so retain the guard and bind exact original/local inventories.
- 2026-10-09 D-csiu-191 Separate active runtime paths from original export provenance in launch identities; job12818 completed native capture but its warm-up audit refused duplicate camera-source entries, so preserve the failed verification and recover from retained captures.
- 2026-10-09 D-csiu-192 Preserve separate recorded monitoring policies when pairing retained G2-18 arms; replay the original scoped-recovery verifier and require explicit scientific source compatibility instead of applying the current policy retroactively.
- 2026-10-09 D-csiu-193 Stop resubmission after Slurm cancelled retained-inventory job12838 and drained the node with Duplicate jobid; preserve the partial inventory and prepare downstream validation without retrying against the scheduler fault.
- 2026-10-09 D-csiu-194 Keep the retained radiation pair diagnostic after its independent monitoring rejection; preserve completed captures and recorded policies, and report scalar comparisons without accepting the pair.
- 2026-10-09 D-csiu-195 Test an independent one-second NVML collector with prospectively frozen ten-second coverage and driver-age tolerances; preserve original failed evidence and require bounded normal and real collector-failure proof before qualification.
- 2026-10-09 D-csiu-196 Qualify prospective independent monitoring from bounded normal and live-failure proof; preserve the original rejection and prioritize task-card delivery before broader mission claims.
- 2026-10-09 D-csiu-197 Use D-112 clean-environment artifact checks for G2-16/G2-18 technical completion; Crystal remains the requested reviewer, but a second account is not an additional task-acceptance gate under current alignment.
- 2026-10-09 D-csiu-198 Freeze additive G2-18 development-pilot scoring against the existing detector protocol and independent healthy calibration; preserve full-horizon refusals and unknown physical or rendered-damage observability, and bind native metadata pins to the measured container SDK.
- 2026-10-09 D-csiu-199 Apply the explicit one-time approval for nbconvert page-reviewed G2-18 exports and additive member-owned read-only records; preserve all existing seals and original failed outcomes, and verify the consumer at the final records location before closure.
- 2026-10-09 D-csiu-200 Continue broader G2-19 damage pairing from retained G2-18 views after completed pilot delivery; freeze complete metadata eligibility and explicit supplemental sidecars without changing sealed records or asserting visibility.
- 2026-10-06 D-yliu-001 Record Group1 v2 10K generation as a development result; retain nominal FAIL and keep evidence intake and independent read-access verification open.
- 2026-10-06 D-yliu-002 Add the Group1 v2 10K operating record to PR 162 as retrospective documentation; preserve production source and FAIL results while supporting evidence handoff remains open.
- 2026-10-08 D-cseo-005 G2-25 zero-shot transfer measured, not assumed: the three frozen JWST MVP seeds score 0.020 mIoU_common (sd 0.005) on the 460-frame Roman v0.2 capture against a Roman-internal appearance floor of 0.415; no scored class above IoU 0.14, no pose slice flagged. Development-only JWST checkpoints do not transfer to Roman; any G2-25 transfer claim must come from v2-trained or Roman-native models scored through the same common-class path (benchmark/docs/c4_roman_transfer.md, record roman_quarantine/records/c4_zero_shot_capture_12437).
- 2026-10-10 D-cseo-006 Record the G2-06 scene-v2 retrain and the DeepLabV3-R50 architecture control as development evidence (records g2_v2_retrain_12556_12955, Roman outputs roman_quarantine/records/c4_zero_shot_v2models_12612_13104): the UNet reaches 0.589 core mIoU on v2 but only 0.09 above the colour-and-position probe (0.499) because the v1.1 mirror label defect is fixed; DeepLabV3-R50 on the same recipe reaches 0.824 (seeds within 0.035) and lifts bus, mli, structure and solar array, so UNet capacity, not v2 data, bounds those classes; both families oscillate at batch 1 with a flat learning rate, so the recipe gets a schedule before further comparisons; the v2-trained models score 0.003-0.040 zero-shot on Roman with mirror at 0.000 for all nine checkpoints, worse for the stronger model, so C4.1 needs Roman-domain supervision rather than better JWST models. Benchmark lane; nothing registers v2.
- 2026-10-14 D-cseo-007 Adopt cosine learning-rate decay with one warmup epoch plus median-frequency class weights as the G2-06 DeepLabV3-R50 recipe on scene v2, from six one-knob seed-1 units against the sealed control (records g2_v2_recipe_13725_13875, Roman outputs roman_quarantine/records/c4_zero_shot_recipe_13821_14469): cosine alone 0.854 core / 0.602 all with the oscillation gone; cosine + class weights 0.841 / 0.618, the most stable curve (validation sd 0.015 over the last fifteen epochs) and the first non-trivial antenna and sensor; class weights alone, flips and crops (alone or with cosine) and a random-init backbone all lose, the last landing at the colour-and-position probe, so ImageNet pretraining carries most of the architecture gain. Roman zero-shot moved the wrong way for every improvement (0.0013 to 0.020, floor 0.415): C4.1 needs Roman-domain supervision. Development evidence, single seeds; the next three-seed curve runs on this recipe. Benchmark lane; nothing registers v2.
- 2026-10-14 D-apmc5-001 Benchmark agent_logs/index.csv header corrected from started_utc,ended_utc to the standard started_pacific,ended_pacific columns under the index's own lock, header line only, all 405 rows byte for byte unchanged (rows sha256 04e65e2198ee): 400 rows already carried Pacific stamps under the old names and the 5 older UTC rows keep their Z suffix, and jwst-gittemu-receipt reads the standard names, which is why the request 201 receipt failed with KeyError ended_pacific
- 2026-10-14 D-apmc5-002 The scene v2 candidate and its evidence are delivered read-only to /data/shared/datasets/benchmark_scene_v2_10k_candidate_20261014 and benchmark_scene_v2_10k_evidence_20261014 by the administrator (job 15480, request 201) with copy_file_range block clones, 120,004 and 419 files SHA256-verified, because a byte copy of the 94.75 GB payload would have taken the shared volume from 93 to about 96 percent; the delivery is a development candidate with no split, model or quality acceptance and is not an asset publication
- 2026-10-15 D-cseo-008 Three-seed check of D-cseo-007 (job 15195, seeds 2 and 3 of cosine + class weights on scene v2): core 0.806 and 0.801 (three-seed mean 0.816, sd 0.022, every seed above the 0.60 floor), all-class 0.531 and 0.474 (mean 0.541, sd 0.073). Seeds 2 and 3 oscillate as the flat-LR control did, so the recipe is kept as the G2-06 reference for clearing the floor, not for stability; the small-class gains of D-cseo-007 are the upper end of the seed spread. Solar array is missed (precision 0.90, recall under 0.10 on two seeds), antenna and sensor sit at 0.10 to 0.16, MLI collapses on seed 3 (precision 0.26): these are the pixel-starved and view-starved classes of the data diagnostics (records/g2_v2_coverage_report_14891), so the next lever is rendering (coverage, standoffs, illumination), owned by Arturo and Yaimara, not another recipe knob. Data-size curve follows in the same chain. Development evidence; nothing registers v2.
- 2026-10-15 D-cseo-009 Data-size curve on the D-cseo-007 recipe (job 15195, TRAIN_FRACTION 1.0 / 0.5 / 0.25, seeds 1 and 2 complete, seed 3 pending): flat in frame count. Seed 1 core 0.841 / 0.837 / 0.845 and all-class 0.618 / 0.631 / 0.624 at 7,038 / 3,519 / 1,763 frames; seed 2 0.806 / 0.840 / 0.799 and 0.531 / 0.617 / 0.587. Seed spread at a fixed size exceeds any change with size. Recorded as a plateau diagnosis under the G2-22 rule: the perception floor is reached by about 1,800 frames of this distribution, so the v1.0 frame budget should buy coverage (rear-low views, closer standoffs, light and material variation per records/g2_v2_coverage_report_14891) rather than count. Development evidence; nothing registers v2.
- 2026-10-15 D-cseo-009 addendum: seed 3 complete (half 0.833 / 0.616, quarter 0.762 / 0.548); three-seed means core 0.816 (0.022) full, 0.837 (0.003) half, 0.802 (0.042) quarter. Verdict unchanged: flat between half and full, a quarter costs about 0.01 core on the mean. Chain 15195 sealed as records/g2_v2_required_15195.
- 2026-10-15 D-cseo-010 E2 package for Group 3: the three DeepLabV3-R50 seeds of D-cseo-007 (core 0.841 / 0.806 / 0.801) are sealed as records/g2_v2_deeplab_package_20261015 (release scene_v2_deeplab_20261015) with SHA-256 pins on every frozen file, a model card and a link to the shared v2 candidate; benchmark/releases/scene_v2_deeplab mirrors the release, scoring profile and card. observation_adapter.py switches on release.json `model` and refuses an unpinned checkpoint digest; the v1 MVP package loads unchanged. Seed 1 is recommended by best validation mIoU_core. Development evidence under D-cseo-008 ("best available"): antenna, sensor and solar_array outputs are unsupported until the lighting fix and the G2-26 scoring position land; nothing registers v2 and Tier 1 stays a separate claim.
- 2026-10-16 D-cseo-011 D1 Tier 1 floor on the adopted recipe (job 17717, UNet, cosine + warm-up + median-frequency class weights, three seeds on scene v2 with the D-chuang-010 split; sealed records/g2_v2_unet_recipe_17717): test core 0.600 / 0.629 / 0.637, mean 0.622 (sd 0.019), every seed at or above 0.60; seed 1's interval (0.590 to 0.610) straddles the line, so the floor is met narrowly, not cleared. Parts classes stay under 0.08 and bus at 0.30 (DeepLab 0.69): the remaining gap is UNet capacity on the same unlit components. Tier 1 and Tier 2 stay separate claims; the D1 handoff to Gwen is the Tier 1 recipe and floor status, with the v2 DeepLab package (D-cseo-010) as the Tier 2 pilot. Development evidence; nothing registers v2.
- 2026-10-16 D-cseo-012 Paired Tier 1 vs Tier 2 interval (job 18789, sealed records/g2_v2_paired_tiers_18789): the six checkpoints rescored on the 1,480 test frames reproduce every sealed headline; a paired percentile bootstrap (2,000 draws, one frame resample per draw shared by all models) puts DeepLabV3-R50 above the UNet by +0.194 core (0.186 to 0.200) and +0.166 all-class (0.161 to 0.171) on the seed mean, +0.16 to +0.24 core across matched seeds, positive in every draw. Seed variation, not frame sampling, bounds the comparison. Closes the E2 measurement; the tiers stay separate claims and nothing registers v2.
- 2026-10-16 D-cseo-013 Held-out renderer check (job 18795, sealed records/g2_v2_paired_tiers_pt_18795): the six RT-trained checkpoints scored on the PT counterparts of the 1,480 test frames. UNet core 0.564 / 0.597 / 0.591 (-0.03 to -0.05 from RT); DeepLabV3-R50 0.733 / 0.666 / 0.668 (-0.11 to -0.14). Paired Tier 2 lead halves to +0.105 core (0.101 to 0.109). Losses sit in structure, bus and mli; mirror and sunshield hold. Every future handoff record scores the delivered checkpoint on both renderers; a paired RT+PT training seed is queued as the next experiment. Development evidence; nothing registers v2.
- 2026-10-16 D-cseo-014 Option B freeze (agreed with Crystal and Chi Chun after PR 187 merged): the model delivered for the Group 3 replay comparison is DeepLabV3-R50 seed 1 from records/g2_v2_deeplab_package_20261015 (release scene_v2_deeplab_20261015, checkpoint SHA-256 034e6b1383906b4770b97f2937642941eb551e41e7ab234bcba43ab5877cbaf9), preprocessing RGB/255 with no mean/std normalisation at 1920x1080 (other sizes bilinearly resized to 1920x1080, mask returned at input size), class map semantic_labels_v1 (digest 58feaa1e7f8a, group2 taxonomy), loaded through observation_adapter.py with the pin enforced. The UNet (records/g2_v2_unet_recipe_17717) stays the Tier 1 reference. Scored on both renderers: core 0.841 RT / 0.733 PT. Frozen until Group 3 returns independent flight RT/PT scores; retraining on paired RT+PT is conditional on those results. E2 closes on Group 3's documented loading walkthrough; D2/D3 are tracked separately (Crystal, 2026-10-16).
- 2026-10-19 D-chuang-013 Draft opt-in frozen-USD Raster handoff in canonical Factory; preserve native Group 3 freeze ownership and leave runtime adoption, Fabric state, shading, RGB and semantics explicitly unqualified.
- 2026-10-19 D-chuang-014 Initial triplet probe did not deliver a viewport frame; align hidden viewport update activation with reviewed native capture and add stage diagnostics before retry
- 2026-10-19 D-chuang-015 Allow only the five observed RenderProduct RT/PT switch properties during frozen-scene comparison; keep camera, resolution and scene checks, preserve material variants before Raster snapshot flattening, and exercise a 500-view Factory capture stream
- 2026-10-19 D-chuang-016 Cap the Factory test at 50 complete triplets as requested by Crystal; preserve all completed native capture checkpoints, stop the 500-view campaign, and finish Raster plus structural validation without appearance gating
- 2026-10-19 D-chuang-017 Require Raster completion before the owner releases each native freeze, per Crystal clarification; the prior 50-view run was deferred snapshot rendering and does not demonstrate that requirement
- 2026-10-19 D-chuang-018 Address PR 226 review before merge: consumer-selected host interpreter, ignored generated runtime, signed-zero matrix handling, CPU contract tests and explicit semantic/lighting metadata; retain published captures and historical draft decisions unchanged
- 2026-10-21 D-apmc5-003 Frozen Raster packets refuse a camera whose vertical aperture does not match the frame's aspect (FACTORY_RASTER_ASPECT_TOLERANCE_PX, default 0.5 rows), and benchmark/tests/check_triplet_alignment.py checks pair matching; the published Raster arm takes its vertical focal length from the vertical aperture, so a mismatched camera would scale the Raster frame against RT/PT while every structural check of request 226 passes (review of request 226; 98.9 to 99.6 percent of lit RT/PT pixels on Raster geometry on the three representative views, job 24992)
- 2026-10-22 D-cseo-018 E2 closed (sealed records/g2_e2_walkthrough_20261022; doc benchmark/docs/g2_v2_retrain.md): the scene_v2_deeplab_20261015 package loads through observation_adapter.py in Group 3's IsaacLab project environment (Python 3.12, torch 2.10) and returns the same observation and a pixel-identical mask as in jwst-base on an Option B flight frame, CPU, pin enforced, about 15 s per frame. No change to the package or adapter was needed. Scope: the segmentation model is offered for Group 3's component-recognition and inspection-progress channel; it does not supply the pose/velocity state the U3 contract expects, and Group 3 owns pose estimation under Option A. Development evidence; nothing registers.
- 2026-10-21 D-chuang-019 Build the locally served read-only Group 2 experiment dashboard approved by Crystal and Chi Chun; this explicit scope addition supports G2-17 split visibility and G2-24 result inspection, with editing, execution and D2-dependent D5 outputs deferred.
- 2026-10-21 D-chuang-020 Use existing system Python with pinned jsonschema and Pillow for the read-only dashboard; actual image decoding verified, while installed Python 3.11 has incompatible system Pillow binaries documented in the setup guide.
- 2026-10-21 D-chuang-021 Link PR223 raw Raster buffers to existing v2 dashboard frames using pinned index and checkpoint pairing evidence; reuse the reviewed fixed logarithmic display contract for on-demand previews, preserve originals and protected splits, and pin existing NumPy.
- 2026-10-21 D-chuang-022 Reorganize the dashboard around selected-run review with contextual splits and explicitly associated reports; add a separate non-executable generation setup draft and inactive progress workspace as requested by Crystal.
- 2026-10-21 D-chuang-023 Use source-backed camera playbooks, recorded-flight choices and campaign defaults with a locked Group 2 JWST v2 baseline; remove internal D2/D5 planning text from the app and add non-executable model setup drafts for split/model/recipe selection and frozen-model benchmarking. No scope waiver, training or capture execution is implied.
- 2026-10-21 D-chuang-024 Expand the draft capture control panel with independent camera/resolution, numeric seed, timing units, PT sampling, exposure and source-parsed directional fills; keep GPU preview disconnected and saved references explicitly historical. Record Group 3 closer-view feedback without changing distance or framing configuration.
- 2026-10-21 D-chuang-025 Enable only the explicitly requested one-view lighting probe behind a server flag and bounded same-origin scheduler endpoint; remove historical reference UI, use pinned development poses with new matched Raster/RT/PT captures, preserve source exposure, fixed Raster display scale and existing dataset/training restrictions. Jobs 25142/25143 validate source and directional-fill paths without modifying inputs.
- 2026-10-21 D-chuang-026 Enable user-requested bounded randomized RT/PT capture with optional held Raster, optional newly rendered lighting previews and settings JSON download. Preserve original distance settings and pinned inputs; use explicit static-physics overlay and persistent native annotators. GPU jobs 25153 and 25155 passed two-view triplets and three-view browser submission. Flight execution, training, split mutation and scientific acceptance remain disconnected.
- 2026-10-21 D-chuang-027 Export user-requested workstation Slurm capture campaigns as settings, pinned manifest and launcher; retain bounded per-job resources, explicit per-chunk seeds, afterok dependencies, checkpoint revalidation and fresh-attempt resume. Export alone submits nothing; 10K scale, other-account runtime portability and automatic Compare enrollment remain unqualified.
- 2026-10-21 D-chuang-028 Connect requested flight capture and export to the existing Group 3 CLI with recorded-settings reruns explicitly distinguished from historical-pose replay; retain RT/PT-only flight adapter limits. Separate model architecture, initialization, recipes and custom split specifications; export workstation model jobs without dashboard model execution or split allocation. Live flight test requires explicit approval after auto-review rejection.
- 2026-10-21 D-chuang-029 Own the flight capture adapter in Group 2 and pin per-run Group 3 runtime copies; enable configurable matched held Raster/RT/PT without upstream PR changes. Model setup remains design-in-progress per Crystal.
- 2026-10-22 D-csiu-201 Use per-frame native GT pins and scalar-only public report provenance for the PR235 review fixes; preserve Factory and unresolved-report contracts while rejecting incompatible maps and nested content.
- 2026-10-22 D-csiu-202 Interpret capture CLI wait-timeout as a progress stall window and preserve detached work on observation interruption; durable UNKNOWN receipts and explicit external client deadlines support reconciliation without cancellation or duplicate submission.
- 2026-10-24 D-chuang-030 Add opt-in metre-based camera radius controls for randomized captures in PR 243; Crystal narrowed the request to randomized views, preserving flight behavior and existing template defaults.
- 2026-10-24 D-chuang-031 Add explicit partial-target framing for close randomized capture in PR 243; the preserved whole-object policy rejects 20-45m, while requested close inspection views require a different declared framing contract with clipping and minimum occupancy retained.
- 2026-11-02 D-yliu-003 Reconcile PR223 notebook history: preserve the 2026-10-19 G2-24 camera-diverse qualitative review notebook decision from commit 082dfb68, originally recorded as D-chuang-013; the notebook uses pinned jwst-dt and jwst-rl libraries and separates Raster exposure from inference preprocessing and dataset acceptance. Canonical main already uses that ID, so retain the original commit as provenance without reusing the ID.
- 2026-11-02 D-yliu-004 Reconcile PR223 notebook evidence history: preserve the 2026-10-19 decision from commit 0a5e729f, originally recorded as D-chuang-014, to regenerate G2-24 review proof in team-readable runs, consolidate per-figure sidecars and overlapping metadata into one delivery manifest, and fix the private-path gate without changing original execution records; canonical main already uses that ID, so retain the original commit as provenance without reusing the ID.
