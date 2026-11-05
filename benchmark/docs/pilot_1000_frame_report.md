# 1,000-frame pilot at 1920x1080 — diagnostic run

Chloe Seo · 2026-09-20 · development track, `physical_fixture_verified=false`

The first generation at the production resolution and output specification. Its purpose is
to establish that the pipeline produces a complete, correctly-labelled dataset at
1920x1080 and survives interruption — not to produce a dataset anyone may train a reported
result on. What it does **not** establish is listed at the end, and that list is the more
important half of this document.

## What was run

| | |
|---|---|
| frames | 1,000 |
| resolution | 1920 x 1080 (native, not upscaled) |
| profile | `d2-smoke`, `frame_indexed_reseed` |
| seed | 50 |
| lighting scenario | `pilot1_dev` — **synthetic, tuned, not physically validated** |
| renderer | `counterfactual`: every frame rendered twice, RT and PT |
| PT settings | 128 spp, denoiser off, 4 bounces |
| QA previews | skipped (`FACTORY_SKIP_QA_PREVIEWS=1`) |
| config sha256 | `3d0e2e7b3f7c932448ba63df9c8767190707170084cec5f97c29410bb9cadbf7` |
| scene sha256 | `1a1b35e92179a157f38fc3d177d772fc36eecabf30622ba8cb519d3b80b9eba8` |
| run id | `run_pilot1` |

The bundle carries a `source_hashes.json` pinning the sha256 of every source file the run
executed, so the code is identified by content rather than by a branch that may have moved.

## Structural validation

`benchmark/src/validation/validate_pilot.py`, which checks the failures that would
silently poison training rather than merely counting files. Its scope is **structural
only** — file presence, sequence integrity, dimensions, label alignment and class
coverage. It runs none of the mask-aware RGB exposure checks, so a PASS here says the
dataset is well-formed, not that the images are usable. Those are measured separately in
the next section, and they are the weaker result.

| check | result |
|---|---|
| frames | **1,000 / 1,000**, ids 0–999, no gap and no duplicate |
| required outputs | all nine present and non-empty on every frame |
| resolution | 1920 x 1080 on all three image outputs, 100 frames sampled |
| label alignment | mask and both RGB modes agree in size on every sampled frame |
| depth shape | (1080, 1920) on every sampled frame |
| contract class coverage | **16 / 16**, none absent |
| classes under 25% frame coverage | none |
| **failures** | **0 — PASS**, structural scope only |

Class coverage is reported against the 16 classes the semantic adapter defines.
`BACKGROUND` and `UNLABELLED` also appear, which is why a raw class count reads 18; they
are labels, not object classes, and are excluded from the contract comparison. The thin
tail check is reported alongside the empty-set check because a class present in only a
handful of frames is technically "covered" and still trains badly.

Storage is **9.1 GB for 1,000 frames**, or 9.1 MB/frame with previews skipped. At the
measured 61% acceptance rate below, a 10,000-frame campaign implies ~16,400 renders and
about **149 GB**.

## Image quality acceptance, measured on these 1,000 frames

`check_image_quality.py` (`metric_version` 2, report-only) was run over the finished
dataset. No re-rendering was involved: these are the same PNGs the structural check
passed.

| | frames |
|---|---|
| accepted | **610 (61.0%)** |
| unacceptable | 390 (39.0%) |

| failures citing | count |
|---|---|
| RT | 326 |
| PT | 274 |
| both modes | 210 |
| RT only | 116 |
| PT only | 64 |

Reasons: 258 clipped white, 159 pure black, 60 low median subject luma. The distribution
matters more than the count — `rt_subject_median_luma` spans min 1.30, median 61.09, max
166.73, so the RT tail reaches frames that are essentially black rather than marginally
dark. Subject coverage is only ~10% of the frame at the median, which is why these
defects survive whole-frame eyeballing and appear only under the mask.

**This supersedes the provisional 66% figure**, which came from the earlier study and was
never measured on this pilot. The shortfall is not noise: clipped highlights and dark RT
subjects are the same signature `rgb_capture_experiment.md` set out to diagnose, and that
experiment closed with no candidate passing its full diagnostic slice. The acceptance
ceiling here is being set by a known, open, unfixed exposure defect.

If RT were held to a looser bar than PT — which #44 argues for, on the grounds that RT is
not required to match PT — PT-only acceptance is **726 / 1,000 (72.6%)**, and the campaign
falls to ~13,800 renders, ~36 GPU-hours and ~125 GB. That is a criterion decision, not a
measurement, and it is not assumed anywhere in this report.

Evidence: `evidence/pilot1_quality.json`, 1,000 frame records and 390 failures.

### Debris, and why it is not a correctness problem

63 files sit outside the nine required patterns and are worth naming rather than ignoring:

- **30 `refined_bbox_*.json` and 30 `refined_bbox_preview_*.png`, frames 0000–0029 only.**
  A refinement artefact produced for the first 30 frames and no others. Not a required
  output and not consumed by training, but the partial coverage is unexplained and should
  be tracked down before the campaign so the output specification is exhaustive.
- **3 orphaned `*_LdrColor.png` temp files**, at frames 455, 615 and 850 — precisely the
  three frames that were mid-write when the renderer wedged.

The second group is the useful one. Each interruption left one partial write, and all
three of those frames were subsequently **re-rendered complete**: every one of their nine
outputs is present, non-empty, and decodes at 1920x1080. That is the resume contract
working as designed — a frame interrupted partway through its own writes is treated as
incomplete and redone, not trusted because a file with the right name exists.

Each frame carries nine required outputs: `rgb_rt`, `rgb_pt`, `semantic_segmentation`,
`segmentation_classes`, `depth` (`.npy`), `depth_statistics`, `bbox`, `frame` and
`counterfactual_pair`. A frame is counted only when all nine exist and are non-empty, so a
frame interrupted partway through its own writes is treated as incomplete rather than
trusted.

## Interruption and resume

Item 6 asks for controlled interruption through the real launcher. One interruption was
deliberate; the other three were real crashes, which is better evidence than a contrived
case. The run was interrupted four times and completed 1,000 frames anyway.

| | |
|---|---|
| | deliberate kill | wedge | wedge | wedge |
|---|---|---|---|---|
| frames complete | 377 | 455 | 615 | 850 |
| frames lost | 0 | 0 | 0 | 0 |
| skipped on resume | 377 | 455 | 615 | 850 |
| first frame re-rendered | 377 | 455 | 615 | 850 |
| gap or duplicate at the seam | none | none | none | none |

Each skip was logged individually as `already complete`, and rendering resumed at exactly
the next frame. **60 of 60** pre-interruption frames checked after the first resume were
byte-identical, 0 mismatches.

Nothing was redone, nothing was overwritten, and the sequence has no gap or duplicate at
the seam. The checksum step matters: a resume that silently re-rendered earlier frames
would still produce the right *count*, and only a byte comparison distinguishes the two.

This required a launcher fix. Resume was already supported by the experiment manager, but
`run_shared_job.py` demanded exactly one *new* run directory and raised when it found
none — so every resumed attempt failed on the way out, after the renderer had already done
the work correctly.

## The renderer wedges, and a campaign must expect it

Three times the renderer stopped producing frames with `[Fatal] [omni.rtx] Out of resource
descriptors!` while the **Slurm job continued to report `RUNNING`**. This is the RTX
descriptor wedge already known on this project. It is intermittent rather than a fixed
frame budget: one process rendered 377 frames cleanly, another wedged after 78.

The operational consequence is larger than the frames lost. A shard launched with plain
`sbatch --requeue` does not recover from this, because nothing died — the job sits wedged
and the scheduler is satisfied. Recovery needs **stall detection**: no new frame for N
seconds is a failure, even while the job is healthy by every other measure.

That lesson recurred one level up. The watchdog itself died partway through this run and
nothing noticed for about three hours, during which the pilot barely advanced. A
supervisor that can silently die is only marginally better than none, so for the campaign
it belongs in something that survives a reboot — a cron entry or a dependency chain —
rather than a `nohup` loop.

## Throughput

Measured from the renderer's own log timestamps, not from wall clock.

| condition | rate |
|---|---|
| quiet card | **6.06 s/frame** |
| sharing the card with one neighbouring Isaac job | **9.05 s/frame** |
| busy node, six neighbouring jobs | **~9.8 s/frame** |
| simulator startup | ~22 s, once per shard |

The spread is the headline. Render throughput here is a function of who else is on the
GPU, so a campaign budget quoted from a quiet card will be wrong by about half whenever a
teammate is working. **Budget at the contended rate.** At ~9.5 s/frame and the provisional
measured 61% acceptance rate, 10,000 accepted frames (~16,400 renders) is about **43
GPU-hours** of rendering — plus whatever the wedges cost, which is not a fixed multiplier and is the
largest remaining uncertainty in the schedule. Wall-clock elapsed for this 1,000-frame
pilot was roughly 5 hours against about 2.5 hours of actual rendering.

Startup amortises to under 0.03 s/frame at this shard size and can be ignored; it is the
reason the earlier 12- and 24-frame probes overstated per-frame cost.

## What this pilot does not establish

- **Split integrity.** Scenario families are not yet assigned to splits before generation,
  seed streams are not derived per split, and frames carry no unique global identifier.
  Until that lands, retries and shards could in principle duplicate samples or leak
  related frames across splits, and no count of frames can rule it out.
- **Reproduction.** RGB does not reproduce byte-exactly and cannot be made to; geometry
  does. See the repeated-render measurements in `render_performance_experiments.md`. No
  tolerance has been agreed, so no reproduction verdict is claimed here.
- **Mission validity.** The lighting is synthetic and tuned. Illumination units, exposure
  and tone mapping have not been validated with the physical-lighting owner, and
  `physical_fixture_verified` stays **false**.
- **Acceptance thresholds.** The clipping limits remain provisional and are not ratified
  by this run. Acceptance was *measured* at 61%, but the limits it was measured against
  are themselves unratified, and whether RT is gated at PT's bar is undecided — that one
  choice moves the campaign budget by about 7 GPU-hours.
- **Fresh-render repeatability.** The 60/60 preserved hashes show that completed files
  survived resume. They are not a fresh-render reproduction result and should not be read
  as one.
- **A second independent pilot.** Item 6 asks for two; this is one.

This is a development-track artefact. It is evidence that the pipeline works at the
production resolution and survives interruption, and it is not a dataset acceptance claim.
