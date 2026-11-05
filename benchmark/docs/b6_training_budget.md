# B6 Training Budget and Reported Curve

Chloe Seo · Group 2 (Benchmark) · CPA B6, mapped to G2-06 and G2-22 · 2026-09-26, revised 2026-09-30

## Status

B6 is **delivered as development results**: the training cost is measured at the production
resolution, resume is exact, a three-seed curve is trained on 10,000 frames of 1920x1080, and
the reported number is shown to come from the validation-selected checkpoint. It is **not a
B3-registered result**. The split is frame-level within one render run, accepted for
development use as D-chuang-010 (PR #114, commit 5245e581; D-chuang-009 is the same rule on the
earlier job-8079 run), so the scores measure generalization across poses within one scene
configuration, not to held-out families. Rerun on a B3 family split when family-structured
renders exist. The measured core mean is below G2-06's 0.60 floor; this guide closes the budget
and resume evidence, not G2-06.

## Data and split

Training uses Yi-wei's 10k production run at 1920x1080 (Slurm job 8470, run
`run_1f99d76_prod10k_1080p_w4_20260929T161010Z`, seed 50, `frame_indexed_reseed`, source
lighting). It is the first 10k run that meets the alignment document's 1080p floor; the earlier
10k runs were 1024x1024 (job 8376) or a recovery campaign with a failed lane (job 8079).

The split is sealed at `/data/groups/benchmark/records/b6_split_10k_1080p_8470/` by
`benchmark/src/perception/seal_frame_split.py`: the trainer's own hash rule,
`sha256("50:" + frame) % 1000 / 1000` against 0.70 and 0.85, giving **7,038 train, 1,455
validation and 1,480 test frames**, with 27 frames excluded because the nominal validator failed
them (rt RGB below the inherited 0.5% content floor). The validator ran as eight frame-range
shards (`validate_shards.py`) to fit before a maintenance window; the single-process run kept
beside it agrees on every frame. Every trainer run reads the sealed table through `SPLITS=`, a
frame missing from it is excluded from every split, and the trainer refuses a competing B3
manifest. Checkpoints are selected on validation only and test is scored once per run.

## What the notebook shows

The executed proof set is
[`notebooks/b6_training_budget_full_26df5e/`](notebooks/b6_training_budget_full_26df5e/), from
job 9327, a single fresh pass: every measurement run in it was trained by that job with the
current trainer. The seed runs, the worker ladder (job 8590), both validator reports, the GPU
plans and the pipeline scripts are sealed under
`/data/groups/benchmark/records/b6_training_budget_9327/` with a sha256 manifest; the earlier
pass (job 8872, `b6_training_budget_8872/`) stays sealed as history. The sealed manifest's
`split_scope` string names D-chuang-009; `b6_training_budget_9327_erratum/` beside it records
the correction to D-chuang-010 without touching the sealed files. The source is
`benchmark/notebooks/b6_training_budget.py`, run by `benchmark/sbatch/b6_training_budget.sbatch`;
the seeds ran through `benchmark/sbatch/b6_curve_seeds.sbatch`.

Every trainer run and the probe carry an `identity.json` (dataset path and run-manifest hash,
split hash, trainer hash, resolution, precision, memory format, batch, epochs, seed, workers,
run mode). A cached run is reused only when that identity matches the current request;
anything else stops the notebook and asks for a fresh attempt root. A resumed run keeps its
identity, since resume continues the same experiment.

| Measure | Result |
| --- | --- |
| Operating point | batch 1, bf16, channels-last, 1920x1080 native |
| Training throughput | 28.9 frames/s, 2.71x the fp32 batch-1 reference (10.7 frames/s); the first pass (job 8872) measured 24.8 on a card shared with other tenants' jobs |
| Validation throughput | 25.8 frames/s at native resolution |
| Peak VRAM | 3.04 GB allocated, 3.16 GB reserved: two 2.9 GB slices per run |
| Checkpoint | 22 MB, 0.02 s per epoch |
| Final test evaluation and latency pass | 58.8 s per run, timed by the trainer and charged per run in the worksheet |
| Inference latency | 23.9 ms per frame |
| Preflight verdict | GO, SM median 100% against the 80% floor |
| Resume proof | PASS, bit-identical loss, mIoU and weights after SIGTERM and restart |
| Reported curve | 3 seeds x 30 epochs, test mIoU_core **0.373 +/- 0.028** (sd) |

**The batch ladder still falls at 1080p, so batch 1 stays.** Batches 1, 2 and 4 ran at 28.9, 27.3
and 26.2 frames/s while VRAM grew 3.0, 6.1 and 12.1 GB. One batch-1 run already saturates the
card's SMs; a larger batch only costs memory.

**The reported number belongs to the saved checkpoint.** Section 9 loads each seed's
`unet_best.pt`, scores the test split again at native resolution in the run's own memory format,
and reproduces the recorded number exactly (difference 0.0 on all three). Selected epochs: 22, 30
and 21 of 30. Test mIoU_core per seed: 0.354, 0.405 and 0.360, each with a bootstrap CI of about
+/- 0.01, so the seed spread (0.05) is the uncertainty to quote, not one seed's CI.

**The curve is still rising and it is noisy.** Validation mIoU climbs from about 0.19 at epoch 1
to the mid 0.30s by epoch 20 and is still drifting up at epoch 30, with single-epoch dips to
0.05 to 0.20 on every seed. That is why the validation-selected checkpoint is reported rather
than the last epoch. A learning-rate schedule and a longer run are the obvious follow-ups; both
are ablations for D1, not changes made here.

**Per class on test (mean over seeds):** structure 0.79, sunshield 0.63, mli 0.44, bus 0.33,
mirror 0.15, solar_array 0.02, antenna and sensor 0. Mirror is 0.12% of object pixels; it scored
0 on the pilot and now reaches 0.09 to 0.19 across seeds, but it still caps the core mean at
roughly two thirds of what sunshield and bus achieve.

## Concurrency and the GPU plan

The worker ladder (job 8590, sealed as `ladder_8590/`) ran one, two and three trainers at once
for one epoch each on the same-shape job-8079 dataset while another tenant rendered: 17.2, 25.7
and 27.8 frames/s combined. Three at once finished the three seeds soonest, so the seed job ran
all three concurrently on six slices under `plan_seeds.json` (accepted by the gate). The ladder's
single-run point was depressed by the other tenant, so its apparent 1.6x gain overstates what
sharing buys. The matched measurement is the seed runs themselves: on this data, at this
resolution and split, each of the three concurrent trainers averaged 9.4 frames/s and 14.6
minutes per epoch (training, validation and checkpoint), against 28.9 frames/s and 5.0 minutes
for the operating point running alone. Three at once therefore do **1.03x** the work of one
run per wall hour, not 3x: on a card one run already saturates, sharing only reorders the
work. Each seed took about 7.3 h of wall clock for 30 epochs. The seeds
were interrupted once by a workstation reboot at 10:00 on 2026-09-30 and resumed from their
hourly checkpoints (job 8690, then 8747); the history in each run is continuous across the
resume.

## Capacity for D1

At the measured rates, the worksheet costs the planned workload (three seeds on the full train
split, the G2-22 data-size curve at a quarter and a half of it, and two ablations, all at 30
epochs with the 1,455 validation frames, each run charged its measured final evaluation) at
**15 runs and 30.2 run-hours**. The wall-clock figure uses the measured concurrency gain
above, not a division by three: three runs at a time finish the campaign in about **29.3
wall hours**, against 30.2 one at a time. That is an extrapolation from a measured
rate to a planned campaign, not a measured campaign time; the data-size blocks train on fewer
frames and may share the card differently. The capacity figure shows the split per block.

## Class taxonomy for review (Yi-wei)

`TAXONOMY=group2` trains on the v1 contract's `group2_mask` families read from the contract, with
sunshield, mirror and bus as the provisional core families (`group2_core_classes` in
`benchmark/interface/class_alias_map.json`). Radiators has no v1 counterpart and is dropped.
Inspector has no pixels in this run.

Yi-wei's review of PR #94 (2026-10-01) keeps mirror in the core set: it is 0.12% of object
pixels but present in 9,929 of 9,973 frames, so its low IoU is a small-object and class-imbalance
limitation of the model, not a reason to remove it from the metric or to add a support threshold
after the fact. Loss weighting or a support rule are for a separate, pre-defined experiment.

## What went wrong on the way, and what changed

- The notebook's stall watchdog killed the fp32 reference in job 8760 after 600 s of silence:
  the trainer printed once per epoch and an fp32 epoch on 7,000 frames at 1080p takes about 11
  minutes. Widening the window (job 8872) only moved the failure to a longer epoch. The trainer
  now prints a heartbeat every 60 s within an epoch (`HEARTBEAT_S`), the window is back to 600 s
  (ten missed heartbeats), and the watchdog checks liveness before it terminates: a silent
  trainer that is still consuming CPU is left alone and logged.
- `train()` returned any existing `throughput.json` in the attempt root regardless of what was
  requested, so a reused attempt root could attach stale measurements to a new report
  (reproduced by Crystal against the sealed ladder run with a different dataset, split,
  resolution and epoch count). Cache hits are now bound to the experiment identity described
  above, for trainer runs and for the preflight probe.
- The trainer stopped its wall clock before the final test evaluation and latency pass, so the
  cycle profile charged 0.01 s to that phase. The trainer now times both explicitly
  (`final_eval_seconds`, `latency_measure_seconds`); the worksheet charges them per run.
- The capacity worksheet quoted wall hours at one run at a time and the guide divided by three;
  the worksheet now uses the concurrency gain measured on the seed runs.
- The checkpoint re-score compared a contiguous model against numbers recorded with a
  channels-last model; the kernels differ in the third decimal of mIoU (0.0013 on seed 2). The
  re-score now uses the run's memory format and tolerates 0.005.
- Family support decoded every mask ahead of the GPU loop; on 10,000 masks of 1080p that was
  more than 32 GB of host memory. Decodes are now bounded to 64 frames in flight.

The seed runs were trained before the heartbeat and timing changes (trainer
`87e81265…`); the diff since then is log lines and timers, with no change to the data path,
model, optimizer or evaluation, and section 9 re-scores their checkpoints with the current code.

## Rerun

```bash
jwst-nb build benchmark/notebooks/b6_training_budget.py
python benchmark/src/perception/seal_frame_split.py <dataset> <records> --nominal <nominal_validation.json>
SEEDS="1 2 3" WORKERS=3 CURVE_ROOT=<seeds> JWST_REPO=$PWD DATASET=<dataset> SPLITS=<records>/splits.json \
  DATASET_SEED=50 TAXONOMY=group2 IMG_W=1920 IMG_H=1080 AMP=bf16 CHANNELS_LAST=1 EPOCHS=30 \
  sbatch --gres=shard:6 --comment="$(jwst-gpu-plan comment plan_seeds.json)" -t 9:00:00 benchmark/sbatch/b6_curve_seeds.sbatch
B6_DATASET=<dataset> B6_SPLITS=<records>/splits.json B6_CURVE_ROOT=<seeds> B6_RECORDS_READ=<records> \
  sbatch -p interactive --gres=shard:6 -c 10 --mem=48G -t 3:00:00 \
  benchmark/sbatch/b6_training_budget.sbatch benchmark/notebooks/b6_training_budget.ipynb <attempt_root> full
```
The scripts that ran these in order on 2026-09-30 are sealed under `pipeline/` in the records.

## History

The 2026-09-26 version of this guide measured the same notebook on the quarantined B1 pilot
(job 7895, `/data/groups/benchmark/records/b6_training_budget_7895/`, D-cseo-001). Those numbers
were compute evidence only and are superseded by the table above; the resume fix and the group2
taxonomy from that phase are unchanged.
