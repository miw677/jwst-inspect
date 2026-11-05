# Render and training performance — what actually helps

Chloe Seo · 2026-09-20 · shared RTX PRO 6000 Blackwell Max-Q, Slurm slice scheduler
Analysis code: `benchmark/src/validation/compare_render_quality.py` · raw arm index
`/data/scratch/cseo/lever_datasets.json`

Before committing GPU to a 10,000-frame campaign it is worth knowing where the time
actually goes, and whether anything that makes rendering faster also makes the dataset
worse. This records the measurements, including the ones that found nothing, because a
lever that does not work is as useful to know about as one that does.

Every arm renders 24 frames at native 1920×1080 from seed 50 on the `d2-smoke` profile.
Each frame is rendered **twice** — a `RealTimePathTracing` pass (RT) and a `PathTracing`
pass (PT) at 128 samples per pixel, denoiser off, 4 bounces — so "per frame" below always
means both passes plus all annotators.

## Answers first

1. **No render setting tested makes rendering meaningfully faster without changing the
   image.** The render-optimisation question is closed, and the answer is negative. The
   one free win, skipping QA previews, is worth 3%.
2. Marginal render cost is **9.94 s/frame** at 1920×1080. Earlier quotes of 12.2–12.4
   s/frame had fixed startup amortised into them and overstate the campaign cost.
3. Rendering is **not sample-bound**: the entire 128-spp path-traced pass is only about
   2.4 s of those 9.94 s.
4. Extra VRAM slices give **exactly zero** speedup. Slices partition memory, not compute.
5. Training is **2.15× faster** with bf16 + `channels_last`, which is a real win.
6. The renderer is **not deterministic** for RGB, and the variation is now quantified.
7. **Running four renderers at once is 21% slower than running one.** The card is
   already saturated by a single renderer at this resolution, so the concurrency that
   worked for a 1024x1024 workload does not transfer to ours.

## 1. The render levers

| arm | slices | spp | bounces | wall | startup | render | s/frame |
|---|---|---|---|---|---|---|---|
| `baseline` | 2 | 128 | 4 | 303 s | 24.7 s | 238.6 s | **9.94** |
| `more_shards` | 8 | 128 | 4 | 303 s | 24.6 s | 239.0 s | 9.96 |
| `low_spp` | 2 | 32 | 4 | 262 s | 24.7 s | 194.7 s | 8.11 |
| `low_spp_shards` | 8 | 32 | 4 | 253 s | 24.3 s | 193.9 s | 8.08 |
| `very_low_spp` | 8 | 16 | 2 | 242 s | 25.4 s | 182.3 s | 7.59 |

Two results stand out. **Eight slices render exactly as fast as two** (239.0 s vs 238.6 s,
a 0.2% difference that is noise). The Slurm scheduler will grant an elastic burst to 16
slices without approval, and for rendering that burst is worthless: a slice is a VRAM
partition and the render was never memory-bound. The burst still matters for training,
where batch size is capped by the 5.70 GiB self-cap.

And **quartering the sample count buys only 18%**. That is the tell that the path-traced
pass is not the dominant cost.

## 2. Where the time actually goes

Omniverse stamps its log lines with milliseconds since process start, which brackets the
phases without needing the renderer to cooperate (`render_timing.py`):

- **~35–42 s** Slurm scheduling and launcher startup before Omniverse logs at all
- **24.7 s** simulator boot, constant across every arm
- **9.94 s/frame** actual rendering

Fixed overhead is therefore **60–67 s per job**. At 24 frames that is a fifth of the wall
clock, which is why the early 12-frame probes looked startup-dominated and misled an
earlier estimate. At 1,000-frame production shards it amortises to under 0.07 s/frame and
can be ignored.

If PT time scales with sample count, then PT(128) − PT(32) = 1.83 s over 96 spp implies
the **whole 128-spp path-traced pass costs only ~2.4 s** of the 9.94 s frame. The other
~75% is the RT pass, the annotators, and writing ~10 MB per frame to disk. This estimate
assumes linearity in spp and should be treated as indicative, but it is consistent with
the 16-spp arm and it correctly predicts that sample count is a weak lever.

## 3. Does the faster image survive scrutiny?

Scored against the `baseline` render of the same seed and frame. Subject-masked figures
use the segmentation mask, because the background is empty space and flatters every
comparison.

| arm | RT PSNR | PT PSNR | PT SSIM | PT subject PSNR | verdict |
|---|---|---|---|---|---|
| *repeated-render floor* | *51.60 dB* | *54.90 dB* | *0.9993* | *45.01 dB* | *noise* |
| `more_shards` | 51.59 dB | 54.56 dB | 0.9991 | 44.68 dB | indistinguishable from noise |
| `low_spp` | 51.30 dB | **31.60 dB** | 0.9720 | **21.77 dB** | large, real degradation |
| `low_spp_shards` | 51.39 dB | **31.60 dB** | 0.9720 | **21.77 dB** | large, real degradation |
| `very_low_spp` | 50.00 dB | **24.57 dB** | 0.9445 | **14.58 dB** | severe degradation |

The comparison only means anything if the arms share camera poses, and they do: the RT
column is flat at ~51 dB everywhere, which is what you would see if the scene matched and
only the path-traced pass changed. Had the seed stream diverged, RT would have collapsed
too.

**Sample count is a scientific change, not a speed knob.** Dropping to 32 spp costs about
23 dB of subject signal relative to the noise floor, to save 18% of render time. That is
not a trade worth making for a dataset whose entire purpose is learned inspection of
surface detail.

## 4. The renderer is not deterministic, and by how much

`baseline` was re-run from the **byte-identical config** (`sha256
828df1d2…`, config hash `c26823f4…`) on the same machine with the same code. Comparing
the two runs' required outputs:

| output | identical | differing |
|---|---|---|
| `rgb_rt` | 0 | 24 |
| `rgb_pt` | 0 | 24 |
| `semantic_segmentation` | 24 | 0 |
| `depth_*` (npy, stats, preview) | 72 | 0 |

**Geometry-derived outputs reproduce bit-exactly; radiance-derived RGB never does.** Not
one frame of 24 matched in either render mode. The nondeterminism lives in path-traced
sampling, not in the seed stream driving poses or in the scene.

This is direct evidence for the reproduction criterion: matching segmentation masks alone
would have suggested the pipeline reproduces exactly, and that conclusion would have been
wrong. The measured floor is **51.60 dB RT / 54.90 dB PT**, subject-masked **41.81 /
45.01 dB**, with ~2% of pixels differing by more than one code value. Any image tolerance
that replaces exact-byte equality has to sit looser than roughly 42 dB subject PSNR, and
that revision needs to be recorded before it is relied on.

## 5. QA previews

The bounding-box and depth previews are written for every frame, are not required
outputs, and are never read by training. Unlike sample count, skipping them cannot change
a dataset pixel, so they were the one remaining candidate for a genuinely free speedup.
Gated behind `FACTORY_SKIP_QA_PREVIEWS=1`, both arms run from one bundle so the only
difference is the flag.

| arm | wall | preview writes |
|---|---|---|
| `previews_on` | 292 s | 48 |
| `previews_off` | 283 s | 0 |

**A 3.1% saving, or 0.375 s/frame.** Small, but it is the only speedup measured here that
costs nothing at all, and it is worth switching on for a production campaign precisely
because it needs no quality argument to justify it.

## 6. Training throughput

Three epochs on the 1,000-frame v0.1 set, scoring always in fp32:

| arm | examples/s | peak VRAM | speedup |
|---|---|---|---|
| fp32, batch 1 | 25.65 | 2.91 GB | 1.00× |
| TF32 | 25.51 | 2.91 GB | 0.99× |
| bf16 | 26.99 | 1.57 GB | 1.05× |
| **bf16 + `channels_last`** | **55.03** | **1.57 GB** | **2.15×** |

`channels_last` is the entire win; bf16 alone is worth 5%. At batch 1 the GPU is starved
rather than compute-bound, and the memory-format change is what lets it coalesce.

Batch 4 and batch 8 both failed with CUDA OOM despite 79.96 GiB free on the card. That is
not a bug: `jwst-selfcap` caps the process at 5.70 GiB for a 2-slice allocation. Larger
batches need more slices, and this is the one place the elastic burst genuinely helps.

**The mIoU figures across these arms (0.7227–0.8187) are three-epoch noise and do not
establish that bf16 is accuracy-neutral.** A matched ablation with fixed validation would
be needed to claim that, and none of the throughput conclusions depend on it.

## 7. Nothing is lost to a timeout

Frames are flushed to disk as they are produced, so an interrupted job keeps everything it
already rendered — but the launcher had no way to be told that, and restarting a shard
re-rendered every frame from zero. At ~10 s of GPU per frame that was the dominant cost of
any interruption.

`FACTORY_RESUME_SKIP_EXISTING=1` now skips frames whose required outputs all exist and are
non-empty. A frame interrupted midway through its own writes is incomplete and gets redone
rather than trusted.

Skipping is only sound when a frame's random draw is a function of its index. Under
sequence reseeding, skipping frame *k* shifts every later frame's draw and silently
produces a different dataset, so the flag **refuses to act** unless `frame_indexed_reseed`
is set, and says why. That refusal is tested behaviour, not an incidental guard.

## 8. Concurrency does not help this workload

The obvious remaining lever was to render several frames at once. A neighbouring 10,000
frame campaign reached 8 workers at 94% mean GPU activity and finished in about three
hours, so the approach clearly works somewhere. It does not work here, and it took three
failed attempts to establish that honestly.

**Attempt 1 measured nothing.** Four renderers were backgrounded with `&` inside one
allocation and ran strictly one after another; `sacct` showed them as consecutive job
steps. The launcher spawns an `srun` step, and a step claims the whole allocation unless
passed `--overlap`. Anyone backgrounding workers without it pays N times the wall clock
for no gain, which is the likely explanation for a neighbouring run whose **2 workers
showed lower mean GPU activity than its 1 worker**.

**Attempt 2 fixed the wrong thing.** Giving each worker its own kit cache to avoid
concurrent writes cost 113 s of startup per worker against 25 s warm, because each cache
began cold. The shared cache is read-mostly once populated and is the correct default.

**Attempt 3 hit `srun` defaults.** Without `--ntasks=1`, `srun` filled the allocation with
tasks, so each worker spawned several renderers into one output root — three run
directories in a second, and an OOM kill.

With `--overlap --ntasks=1` and a per-step share of slices, CPUs and memory, four workers
finally ran genuinely concurrently, each with **more** resources than the solo baseline
(3 slices against 2, 6 CPUs against 4). The result:

| workers | per-worker rate | aggregate | vs solo |
|---|---|---|---|
| 1 | 9.94 s/frame | 9.94 s/frame | 1.00x |
| 4 | 25.6 - 50.3 s/frame | 12.57 s/frame | **0.79x** |

Per-worker throughput collapsed by a factor of 2.6 to 5. This is not resource starvation,
because every worker had more of everything than the solo run. **One renderer already
saturates the GPU at 1920x1080**, and additional workers only add context-switching. The
neighbouring campaign that scaled to 8 workers ran at 1024x1024, half the pixels, on a
different card, and its single-worker trace showed 38% mean GPU activity - real headroom
that our workload does not have.

The lesson generalises: **utilisation headroom is a property of the workload, not the
machine.** Confirm headroom exists before paying for parallelism.

## 9. What this means for the campaign

At the provisional 66% acceptance rate, 10,000 accepted frames need ~15,200 renders. With
previews off at 9.57 s/frame:

- **40.4 GPU-hours** single-stream
- **~154 GB** at 10.13 MB/frame measured at 1920x1080 (2.3 TB free on `/data/scratch`)

Two *separate* jobs previously showed no per-job penalty, so modest job-level concurrency
may still be worth having even though in-job worker concurrency is not; that measurement
predates this work and should be re-taken before it is relied on. Raising
`QOSMaxJobsPerUserLimit` above 2 is only worth requesting if it is re-confirmed.

Shards should be sized at ~1,000 frames so fixed startup stays negligible, and launched
with `FACTORY_RESUME_SKIP_EXISTING=1` and a fixed `FACTORY_RESUME_RUN_ID` so an
interruption costs only the frames in flight. That resume path needed a launcher fix: it
required exactly one *new* run directory and therefore failed on every resumed attempt,
after the renderer had already done the work correctly.

**Operational note.** The workstation rebooted three times within one hour on 2026-09-20
after running for days, and the cause is not established. Any multi-hour campaign needs
the resume path above, and the instability needs the GPU owner's attention before a
10,000-frame run is committed.
