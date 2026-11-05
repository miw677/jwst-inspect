# Can we regenerate RGB frames exactly? No.

**Chloe Seo — Group 2 — 21 September 2026**

Short answer: the renderer cannot reproduce RGB bit-for-bit, and the fixes we can reach do
not close the gap — including NVIDIA's own documented deterministic path, which we
implemented and tested after review pointed out we had missed it. Geometry reproduces
perfectly. The exact-byte floor in the Group 2 plan is unmet and should be recorded as
failed rather than quietly relaxed.

## What we measured

Two runs of one configuration — same seed, same scene, same machine, same container — then
a series of experiments changing one thing at a time. Roughly 20 renders, 8 frames each at
1920x1080. Error is reported per semantic class, because the spacecraft occupies about a
tenth of the frame and whole-image PSNR hides almost all of it.

## The floor

With the same configuration, seed, scene, sequence position and warmup, runs are still
**0 of 8 byte-identical**, at a mean absolute RT difference around 0.072 code values.
Every mechanism we could disable moved that number slightly and none removed it.

Segmentation and depth were bit-identical in every single comparison, so the pose and seed
streams are sound. This is confined to radiance.

## The strongest candidate, tested and failed

Review correctly objected that our search for renderer controls had only walked the
settings tree, so "there is no control" was not something we had established. Re-probing at
the API level found one: `reset_renderer_accumulation()`, which NVIDIA documents as making
subsequent frames deterministic regardless of prior frame history. It also found that
multi-GPU rendering had been enabled throughout — an untested confound.

We built that lane: multi-GPU off, an accumulation reset immediately before every capture
(confirmed firing 16 times per run), and the two sample-count keys finally set apart.
Three clean repeats, three pairs: **0 of 48 comparisons byte-identical.** RT run-to-run
variation came out about 18% *higher* than control, not lower.

But it is not nothing. With sample counts matched, the reset cuts **average** path-traced
error by 27x to 75x — mean absolute difference 0.0027 down to around 0.00006, measured
over four runs and six pairs. Real-time mode is unaffected.

It does not control the worst case. Across those six pairs no frame stays within one code
value, and the largest single-pixel difference reaches 96 of 255. An earlier draft of this
note, written on the first pair alone, said half the frames agreed to within one code
value; three more repeats removed that and it should not be quoted. The mean is tiny, the
tail is not, and a tolerance has to be set on the tail.

We also tested the last suggested route, suppressing renderer updates between captures.
It reported **8 of 8 byte-identical** path-traced frames, and held up across three runs
and all three pairs — and every one of those frames was pure black, because rendering in
our capture path is driven by the very updates the gate suppresses. The runs agreed
because all of them produced nothing.

That near-miss is worth the team's attention on its own: **a byte-equality check would
have reported a crashed renderer as perfect reproducibility.** Any reproducibility gate
we ship needs a non-degeneracy check beside it.

So the verdict now rests on a measured negative rather than on not having looked.

## What we ruled out

Persistent light and path caches, cache jitter, and temporal denoising with 100 frames of
history — all disabled, all made no meaningful difference. Restarting a job costs nothing
on its own.

## What actually matters

**Where a frame sits in the render sequence changes its pixels.** A frame rendered first
instead of eighth differs about 3x more than a plain re-run. The penalty does not grow
with the size of the shift — what matters is that the position changed at all.

**The number of renderer updates before a capture selects the result.** Five extra updates
shift the output to 1.75x the run-to-run baseline for RT and 5.6x for PT, and that shift
reproduces exactly across independent pairs. So position and update count select renderer
state in a repeatable way, consistent with sample or frame-index advancement. We observed
the dependence; we did not read a frame index, so the mechanism is inferred.

Together these explain a 3x multiplier on top of the floor. They do not explain the floor.

## Consequences

**Resume and sharding change the dataset.** Not because restarting is harmful, but because
both re-position frames. The 1,000-frame pilot was interrupted four times, so its frames
were produced across five invocations at shifted positions. Every frame is a valid render;
the set is not what one uninterrupted run would have produced. Keeping frames at stable
sequence positions is the cheapest improvement available and is entirely within our control.

**Differences are worst exactly where they matter.** Background pixels change 0.16% of the
time; small components change across 89-95% of their pixels under RT. Mean differences stay
under 5 code values while individual pixels reach 232 of 255. "Slight variation" is true of
the average and wrong about the tail.

**Acceptance gates are close to the noise.** Verdicts matched across our repeat pair, but
one measurement in 144 sat closer to its threshold than the observed drift. A 10,000-frame
campaign should expect frames whose accept or reject depends on which render it got.

## What we recommend

1. Record the exact-byte verdict as **failed** and take it to the Program Director for a
   recorded criterion change, publishing the measured variation and predeclaring tolerances.
   The plan is explicit that a tolerance cannot be introduced silently.
2. Set any tolerance **per component**, not on whole-image PSNR, which is dominated by a
   static black background.
3. Design shards and resume to preserve each frame's sequence position.
4. Add a gate-stability check, since reproducibility of a verdict is not the same as
   reproducibility of a pixel.

## Still open

**The sample-count defect is now blocking, not cosmetic.** `/rtx/pathtracing/spp` and
`totalSpp` are set from one config value although NVIDIA documents them as different
quantities. We confirmed the settings store echoes back anything it is given, including
`spp=512`, which is far outside the documented 1-32 per-frame range — so reading the key
proves nothing. Until the accumulated count is *measured*, no PT result may be labelled by
its configured sample count, and the counterfactual sidecar currently misreports it.

**One route remains, and it is a rebuild.** Testing update gating honestly would need a
capture architecture driven by `orchestrator.step` rather than by `app.update()` wait
loops. That is a change to how we capture, not a flag, and nothing measured so far
suggests it would succeed for real-time mode. It should not hold up the criterion-change
request.

**A practical note for the tolerance discussion.** Under the reset lane a PT tolerance
would need to be around 100 code values on a sparse pixel set — set by the tail, not by
the mean error, which is roughly 0.00006. That is still workable for a per-component
criterion, but it is not the near-exact result a single pair first suggested. RT is
further out again.

## Evidence

Branch `cseo/g2-rgb-determinism-diagnostic`. Full method and per-experiment numbers in
`benchmark/docs/rgb_determinism_diagnostic.md`, with raw data under
`benchmark/docs/evidence/determinism_*`.
