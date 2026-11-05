# RGB reproducibility diagnostic

Whether two runs of the same configuration produce the same rendered pixels, and if not,
why. The exact-byte floor this tests against is inherited, not ours to relax: the Group 2
plan requires "two byte-identical fixed-seed regenerations under the pinned environment"
and states that if exact rendered-byte regeneration is not attainable we must "retain a
failed exact-byte verdict and ask the Program Director for a recorded criterion change."
A tolerance cannot be introduced silently.

This document accumulates phase by phase. Findings are recorded when measured, including
the ones that contradict earlier claims in this repository.

## Scope correction carried in from review

An earlier note in `render_performance_experiments.md` reported that geometry reproduces
and radiance does not, and treated that as settled. It is not settled, for two reasons
raised in review and accepted here:

- Matching segmentation and depth establishes that **pose and geometry streams** agree. It
  does not establish identical lighting, materials, exposure or animation time. Until the
  scene is frozen and replayed, "same inputs, different pixels" is not distinguishable
  from "slightly different inputs".
- The capture-wait instrumentation shows 11 capture updates and 1 flush update for all 48
  captures in both runs (`slurm-5887.out`, `repeat-5899.out`). That is consistent with
  identical renderer state but does not prove it: it covers only those two polling loops,
  and says nothing about renderer frame indices, updates before the loops, accumulated
  samples or temporal history. Polling through `app.update()` can itself advance
  rendering state.

## Blocking experimental-validity defect: `spp` vs `totalSpp`

`replicator.py` sets `/rtx/pathtracing/spp` and `/rtx/pathtracing/totalSpp` **from the same
`samples_per_pixel` value** (128 in every pinned config). NVIDIA documents these as
different quantities: samples per rendered frame, documented in the 1-32 range, versus the
accumulated limit. The samples actually accumulated per frame are therefore unverified,
and any statement of the form "this run used 128 spp" is unproven, including the sample
count comparison in `render_performance_experiments.md` section 3. **This is a blocking defect for any PT convergence claim, not an open item.** Until the
two keys are set independently and the accumulated count is read back, no arm may be
labelled by its configured sample count, and any existing PT result stated in terms of
samples per pixel — including the sample-count comparison in
`render_performance_experiments.md` section 3 — is unlabelled rather than merely
imprecise. It must be resolved before, not during, any convergence sweep.

Separately, nothing in `benchmark/src/generation/` sets any RTX sampler seed: a search for
`pathtracing/seed`, `blueNoise`, `sampleSeed` and `frameSeed` returns nothing. The
all-groups plan already requires that "renderer streams" derive from stable identifiers,
so this is an unmet plan requirement rather than only a diagnostic question.

## Phase 0 — what the existing repeat pair already shows

No new rendering. Runs `run_20260920T172737Z_25f147` (A) and `run_20260920T180200Z_eadceb`
(B), 24 frames, both render modes, same configuration bytes.

### Decoded pixels differ, not just PNG containers

| comparison | equal |
|---|---|
| PNG file SHA-256 | **0 / 48** |
| decoded RGB array | **0 / 48** |

Measured separately on purpose. The difference is in pixel data, not encoder metadata.

### Whole-image error hides the subject

Background changes in 0.16% of pixels (RT) and 0.05% (PT). Subject components change in
28-95%. Reporting whole-image PSNR against a mostly black frame understates the effect by
a wide margin, which is why the numbers below are per class.

| class | mode | changed px | mean abs diff | max abs diff |
|---|---|---|---|---|
| secondary_mirror | rt | 0.952 | 4.06 | 21 |
| propulsion_component | rt | 0.951 | 3.88 | 46 |
| star_tracker | rt | 0.944 | 4.27 | 34 |
| antenna_dish | rt | 0.895 | 4.02 | 24 |
| primary_mirror_segment | rt | 0.890 | 2.67 | 26 |
| mirror_backplane_support | rt | 0.854 | 3.06 | **158** |
| solar_array_panel | rt | 0.852 | 1.74 | 22 |
| thermal_blanket | pt | 0.327 | 0.78 | **232** |
| sunshield_membrane | pt | 0.348 | 0.84 | **214** |
| BACKGROUND | rt | 0.002 | 0.01 | 74 |

Two things stand out. **Small components are worst affected in RT** — the secondary
mirror, star tracker, propulsion components and antenna dish all change across more than
89% of their pixels. And the distribution is **heavy-tailed**: mean absolute differences
sit below 5 code values while individual pixels reach 232 of 255. Describing the variation
as "slight" is accurate for the average and wrong for the tail.

RT changes roughly two to three times more pixels than PT, consistent with RT carrying
temporal accumulation that PT does not.

### The differences are structured, not uniform noise

`evidence/determinism_ph0_diff.png` shows the four largest-difference pairs as run A, run
B, and an 8x amplified difference. A and B are visually indistinguishable. The amplified
difference concentrates on sunshield membrane surfaces, component silhouettes and struts,
and is genuinely zero on the background.

### Quality-gate decisions did not change, but gate stability is not established

All 24 frames produced identical accept/reject verdicts in both runs, failing the same
seven frames (0001, 0006, 0008, 0009, 0011, 0017, 0018).

That is a weaker result than it appears. Observed run-to-run drift per metric:

| metric | median | p95 | max |
|---|---|---|---|
| `subject_clipped` | 0.00002 | 0.00010 | 0.00023 |
| `subject_nonblack` | 0.00051 | 0.00209 | 0.00311 |
| `subject_median_luma` | 0.010 | 0.267 | 0.512 |

One measurement of 144 sits closer to its threshold than the largest observed drift on
that metric: frame 0003 `rt_subject_nonblack` is 0.80129 against a limit of 0.80, a margin
of 0.00129 against a maximum drift of 0.00311. It passed in both runs (B measured
0.80295), so no verdict flipped — but it passed inside the noise band rather than clear of
it. **Gate reproducibility was not exercised here, not demonstrated.** At roughly 0.7% of
measurements landing in that band, a 10,000-frame campaign would be expected to contain
frames whose accept/reject verdict depends on which render it got.

### What Phase 0 does and does not establish

Establishes: decoded pixels differ run to run; the difference is concentrated on the
subject and on small components; it is structured rather than uniform; and it is large
enough in the tail to matter near thresholds.

Does not establish: that the inputs were identical, that the renderer is the cause, or
that any particular renderer feature is responsible. Those are Phases 1 through 5.

## Phase 2a — what the installed build actually exposes

Probed inside the pinned container (`isaac-sim-6.0.1.sqsh`, Slurm job 6039) by starting
`SimulationApp` headless and walking `/rtx`, `/omni/replicator` and `/app/renderer`.
Full dump: `evidence/determinism_probe_rtx_settings.json`.

### No RTX sampler seed was found under the probed settings roots

No key containing "seed" exists under any of those roots. Per review, an absent settings
key does not prove no control exists — an API may — so this is recorded as strong evidence
rather than proof. **That caveat was later vindicated.** An API probe (job 6107) found that
renderer state *can* be controlled outside the settings tree, through
`omni.usd.get_context().reset_renderer_accumulation()`, which NVIDIA documents as making a
fixed number of subsequent rendered frames deterministic irrespective of prior frame
history. Every statement in Phases 0-4 below was measured without that reset. See Phase 5. But it does mean the plan requirement
that "renderer streams" derive from stable identifiers cannot currently be met through
settings, and the sampler cannot be pinned the way the pose stream is.

### Temporally reused caches are enabled by default, in both render modes

This is the most likely mechanism found so far, and it was not visible from the config.

| setting | value |
|---|---|
| `/rtx/pathtracing/lightcache/cached/enabled` | **True** |
| `/rtx/pathtracing/lightcache/cached/temporalAlpha` | 0.2 |
| `/rtx/pathtracing/lightcache/cached/temporalReuse` | 48 |
| `/rtx/pathtracing/lightcache/cached/enableSpatialJittering` | **True** |
| `/rtx/pathtracing/lightcache/cached/forceReset` | False |
| `/rtx/pathtracing/cached/enabled` | True |
| `/rtx/pathtracing/rayguide/temporalAlpha` / `temporalReuse` | 0.5 / 8 |
| `/rtx/raytracing/lightcache/spatialCache/temporalReuse` | 48 |
| `/rtx/rtpt/cached/jitterPosition` | **True** |

A spatially jittered light cache blended across 48 frames of reuse is persistent state
that survives between captures. It gives a concrete mechanism for both run-to-run
variation and for a frame depending on what was rendered before it — the ordering question
in Phase 4. `forceReset` keys exist for the light cache and the rayguide, so the reset
experiment has something real to toggle.

`/rtx/pathtracing/temporalAccumulation` is False and `optixDenoiser/temporalMode/enabled`
is False, so those two are not the explanation.

### A pre-denoise output exists

`/rtx/pathtracing/preDenoisedResultAOV` is present and False. Enabling it should allow the
linear pre-denoising image to be compared against the final PNG, which is how we separate
"light sampling differs" from "later image processing differs".

### The sample-budget question is still open

At probe time the build's defaults are `/rtx/pathtracing/spp = 64` and
`/rtx/pathtracing/totalSpp = 64`. Our configs set both to 128. That the key accepts a
value does not establish that the renderer honours it, so the accumulated sample count per
frame remains unverified and no arm may be labelled by its configured number until it is.

### Consequence for the plan

The `capture_experiment` hook in `factory/capture_diagnostics.py` is the right vehicle for
the next phases — it already validates, applies and receipts settings, and refuses to
proceed if a requested setting is not retained. Its `SETTING_PATHS` allowlist currently
covers only tonemap and histogram keys, so the cache and reset keys must be added to it.
That change will be made in a scratch bundle copy first, and only proposed to the repository
if it proves useful.

## Phase 2b — disabling the persistent caches does not restore reproducibility

Two conditions, 8 frames each at 1920x1080, seed 50, same scene and configuration.
Control leaves the caches at their defaults. The treatment disables
`pathtracing/cached`, `pathtracing/lightcache/cached`, `raytracing/cached`,
`rtpt/cached` and `rtpt/cached/jitterPosition` through the `capture_experiment` hook,
which receipts every setting before and after capture and fails the run if one did not
hold. Three runs were completed in the treatment condition, giving three pairwise repeats.

| condition | mode | changed px | mean abs diff | max abs diff |
|---|---|---|---|---|
| control r1 vs r2 | rt | 0.0356 | 0.0729 | 96 |
| control r1 vs r2 | pt | 0.0023 | 0.0027 | 196 |
| nocache r1 vs r2 | rt | 0.0373 | 0.0792 | 122 |
| nocache r1 vs r2 | pt | 0.0011 | 0.0011 | 122 |
| nocache r1 vs r3 | rt | 0.0377 | 0.0813 | 135 |
| nocache r1 vs r3 | pt | 0.0013 | 0.0016 | 159 |
| nocache r2 vs r3 | rt | 0.0374 | 0.0794 | 159 |
| nocache r2 vs r3 | pt | 0.0018 | 0.0022 | 159 |

Byte equality: control 0/8 RT and 0/8 PT; treatment 0/8 RT and 1/8 PT on both pairings.
Segmentation and depth were 8/8 identical in every comparison, as expected.

**The cache hypothesis is not supported.** Turning the caches off leaves RT unchanged —
marginally worse, within the spread of the three repeats — and roughly halves PT's average
difference without approaching byte equality. The largest single-pixel differences stay in
the same range under both conditions. Persistent cache state is therefore at most a
contributing term for PT and not the mechanism.

The three treatment repeats agree closely with one another, so the variation is stable in
magnitude rather than drifting between runs.

Taken with the absence of any sampler seed key under the probed settings roots, the
remaining explanation to test is
unseeded stochastic sampling, possibly combined with nondeterministic GPU reduction order.
Neither is established yet, and Phase 5 was explicitly reframed so that a convergence
curve alone cannot decide between them.

### A byproduct worth keeping

`forceReset` keys behave as one-shot triggers: `/rtx/pathtracing/rayguide/forceReset` was
set true, observed true before capture, and read back false afterwards. The receipt
mechanism correctly failed that run rather than reporting a setting that had not held.
Trigger-style settings cannot be verified by the retained-value check and need a different
treatment if they are ever used.

### Method note

`run_shared_job.py` takes an exclusive non-blocking lock per bundle, so repeats of one
bundle must be sequential; two different bundles can run concurrently. Three runs were
lost to lock collisions before this was understood.

## Phase 4 — restart and rendering order both change the pixels

The claim in the pilot report that resumed frames "almost certainly" differ from their
uninterrupted counterparts was speculation. It is now measured, and the effect is larger
than an ordinary re-run.

Resume skips a frame only when its checkpoint verifies, so these runs re-render exactly
the intended frames and nothing else, confirmed from the render log.

### Restart

A run was seeded with frames 0-3 from an uninterrupted reference and resumed, so frames
4-7 were rendered in a fresh process. Those four frames are compared against the same four
frames of the reference, alongside a plain re-run of the whole sequence as the baseline.

| comparison | mode | changed px | mean abs diff | max |
|---|---|---|---|---|
| plain re-run, frames 4-7 | rt | 0.0353 | 0.0783 | 96 |
| **restart**, frames 4-7 | rt | 0.0423 | **0.2257** | 224 |
| plain re-run, frames 4-7 | pt | 0.0044 | 0.0052 | 196 |
| **restart**, frames 4-7 | pt | 0.0072 | **0.0102** | 196 |

Restarting roughly triples RT mean error and doubles PT against a plain re-run. A resumed
dataset is therefore not merely "a different valid render"; it is further from a clean run
than two clean runs are from each other.

### Rendering order

A run was seeded with frames 0-6, so frame 7 was rendered first in its process instead of
eighth. Same frame, same seed, same pose — only its position in the sequence differs.

| comparison | mode | changed px | mean abs diff | max |
|---|---|---|---|---|
| plain re-run, frame 7 | rt | 0.0287 | 0.0612 | 96 |
| **rendered first**, frame 7 | rt | 0.0389 | **0.3972** | 204 |
| plain re-run, frame 7 | pt | 0.000011 | 0.000131 | 96 |
| **rendered first**, frame 7 | pt | 0.00227 | **0.00262** | 121 |

A frame depends on what was rendered before it. For PT the changed-pixel fraction rises by
roughly two orders of magnitude, from 1.1e-5 to 2.3e-3.

### The caches are not the cause of the order dependence either

Repeating the ordering test in the cache-disabled condition:

| comparison | mode | changed px | mean abs diff | max |
|---|---|---|---|---|
| nocache plain re-run, frame 7 | rt | 0.0324 | 0.0780 | 53 |
| nocache **rendered first** | rt | 0.0410 | **0.8429** | 220 |
| nocache plain re-run, frame 7 | pt | 0.000005 | 0.000040 | 39 |
| nocache **rendered first** | pt | 0.000300 | **0.000538** | 96 |

Order dependence survives with the caches off and, for RT, is larger in absolute terms
than with them on. Disabling the caches lowers PT's absolute ordering error by about seven
times but does not remove the effect. So the caches modulate the magnitude and do not
explain the mechanism, consistent with Phase 2b.

### Consequences

- **The pilot's 1,000 frames are a mosaic.** It was interrupted four times, so its frames
  were produced across five process invocations at varying sequence positions. The dataset
  is internally valid and each frame is a correct render of its scene, but it is not the
  dataset a single uninterrupted run would have produced, and it is further from one than
  the run-to-run figures alone imply.
- **Sharding a campaign changes its pixels.** Splitting 10,000 frames across shards puts
  frames at different sequence positions than a single run would, which is a design
  decision about the dataset rather than a scheduling detail.
- Seeds deriving from stable identifiers remains necessary but is demonstrably not
  sufficient: the pose stream is already frame-indexed and reproduces exactly, and the
  pixels still move.

### Limits of this evidence

The ordering result rests on a single frame and the restart result on four, in one scene,
with one repeat each. The direction and rough size are consistent across both render modes
and both cache conditions, but the magnitudes should not be quoted as settled until this
is repeated across the eight representative scenes and at least three repeats per
condition. That replication is the next thing to run, not a later refinement.

## Phase 4 replicated — it is the position change, not the restart

The Phase 4 runs above confounded two things: a resumed frame is rendered both in a fresh
process *and* at a different position in the sequence. This replication separates them.

Resume renders in ascending frame order, so seeding a subset controls both which frames
render and where each lands. Two conditions against an uninterrupted reference:

- **S1** seed frames 0-3, so 4,5,6,7 render at positions 0,1,2,3 — shift 4 for each.
- **S2** seed frames 1,3,5,7, so 0,2,4,6 render at positions 0,1,2,3 — shifts 0,1,2,3.

Frame 0 in S2 re-renders at its original position 0 in a fresh process. That is the
control that isolates restart from position change. Three repeats per condition, plus a
third full run so the baseline is the mean over all three pairings of full runs.

| shift | mode | n | observed mean | baseline | ratio | max |
|---|---|---|---|---|---|---|
| **0** | rt | 3 | 0.0796 | 0.0825 | **0.97x** | 96 |
| 1 | rt | 3 | 0.1613 | 0.0448 | 3.60x | 187 |
| 2 | rt | 3 | 0.2927 | 0.0834 | 3.51x | 247 |
| 3 | rt | 3 | 0.3588 | 0.1044 | 3.44x | 169 |
| 4 | rt | 12 | 0.2266 | 0.0789 | 2.87x | 222 |
| **0** | pt | 3 | 0.0002 | 0.0002 | **0.85x** | 45 |
| 1 | pt | 3 | 0.0102 | 0.0011 | 9.19x | 126 |
| 2 | pt | 3 | 0.0182 | 0.0087 | 2.09x | 162 |
| 3 | pt | 3 | 0.0047 | 0.0036 | 1.31x | 166 |
| 4 | pt | 12 | 0.0105 | 0.0040 | 2.62x | 196 |

**Restarting by itself costs nothing.** At shift 0 the ratio is 0.97x for RT and 0.85x for
PT: a frame re-rendered at its original position in a fresh process is no further from the
reference than an ordinary re-run. The earlier claim that "restart changes the pixels"
attributed the effect to the wrong cause.

**Changing a frame's position costs about 3x in RT**, and the effect does not grow with
the size of the shift — 3.60x, 3.51x, 3.44x and 2.87x for shifts of 1 through 4. What
matters is that the position changed at all, not by how much. PT shows the same direction
with much more scatter (9.19x, 2.09x, 1.31x, 2.62x) on small absolute values, so the PT
magnitude should not be quoted from these three repeats.

### Frame coverage

The eight frames in this `d2-smoke` configuration all contain glare; five are dark, seven
shadowed and three have the subject under 9% of the frame. That covers the conditions
worth stressing, but it is deliberately harsher than pilot content — clipped subject
fractions here reach 0.25 against roughly 0.01 at the pilot median — so these ratios
characterise the effect, not production frames.

### What this changes

The operational consequence from Phase 4 stands, but for a sharper reason. Interrupting
and resuming a run is harmless *if* frames keep their positions; it is the re-positioning
that resume necessarily causes which moves the pixels. So:

- The pilot's 1,000 frames remain a mosaic, and its four interruptions did shift the
  positions of every frame rendered after each one.
- Sharding is the larger exposure: every shard boundary re-positions every frame after it,
  and the penalty applies at any shift.
- A resume scheme that preserved each frame's original position would avoid this entirely.
  That is worth investigating before the campaign, and is a cheaper lever than pursuing
  renderer determinism.

## Phase 3 — temporal denoising is not the cause either

PT runs with `denoiser: false`, so a pre-denoise comparison has nothing to separate in that
mode: the written PNG is already the undenoised result. RT is where denoising lives, and
the probe found `/rtx/indirectDiffuse/denoiser/temporal/enabled = True` with
`maxHistory = 100` — up to a hundred frames of history, which Phase 2b did not touch. That
made it the best remaining candidate for RT's position dependence.

Disabled through the capture hook, two full runs plus one position test:

| measurement | temporal denoiser ON | temporal denoiser OFF |
|---|---|---|
| run-to-run RT, mean abs diff | 0.0825 | 0.0712 |
| run-to-run RT, identical | 0/8 | 0/8 |
| position shift 0 (control) | 0.97x | **0.98x** |
| position shift 1 | 3.60x | **3.35x** |
| position shift 2 | 3.51x | **3.63x** |
| position shift 3 | 3.44x | **3.47x** |

**No effect.** The position penalty is unchanged to within the scatter of the measurement,
and run-to-run variation is barely moved. PT again agrees in direction with too much
scatter to quote from three frames.

Three candidate mechanisms have now been eliminated: the persistent light and path caches
(Phase 2b), rendering-order dependence attributed to restart (Phase 4 replication, which
showed restart itself is free), and temporal denoising. No sampler seed is exposed.

### The hypothesis this points at

Everything observed is consistent with the sample sequence being keyed to the renderer's
own frame counter rather than to anything we control:

- a frame rendered at a different sequence position gets a different sample sequence, so
  its pixels move — and the penalty does not grow with the size of the shift, which is what
  a changed sequence rather than a changed amount of history predicts;
- a frame re-rendered at the *same* position matches an ordinary re-run, because it draws
  the same part of the sequence;
- disabling caches and temporal denoising changes nothing, because neither is the state
  that matters;
- no seed key exists, because the sequence is positional rather than seeded.

This is a hypothesis, not a result. It is directly testable with machinery already present:
`capture_experiment` accepts `warmup_updates`, which inserts a fixed number of extra
`app.update()` calls before capture. If the sampler is keyed to a frame counter, a run with
a constant nonzero warmup should differ systematically from one without, and two runs with
the same warmup should agree with each other as well as two ordinary runs do. That is the
next experiment, and it is cheap.

If it holds, the useful consequence is not that the renderer can be made deterministic, but
that **reproducibility depends on a frame being rendered at a stable position**. That is an
engineering target we control — through how shards and resumes are laid out — rather than
one that requires a renderer feature that does not exist.

## Phase 2c — the update count before capture selects the result

`capture_experiment` accepts `warmup_updates`, which inserts a fixed number of extra
`app.update()` calls before each capture and changes nothing else. Two bundles identical
apart from that number, two runs each, eight frames.

| comparison | mode | identical | mean abs diff | ratio to baseline |
|---|---|---|---|---|
| warmup 0 vs warmup 0 | rt | 0/8 | 0.0729 | — |
| warmup 5 vs warmup 5 | rt | 0/8 | 0.0718 | — |
| **warmup 0 vs warmup 5**, pair 1 | rt | 0/8 | **0.1266** | 1.75x |
| **warmup 0 vs warmup 5**, pair 2 | rt | 0/8 | **0.1249** | 1.73x |
| warmup 0 vs warmup 0 | pt | 0/8 | 0.0012 | — |
| warmup 5 vs warmup 5 | pt | 0/8 | 0.0016 | — |
| **warmup 0 vs warmup 5**, pair 1 | pt | 0/8 | **0.0079** | 5.6x |
| **warmup 0 vs warmup 5**, pair 2 | pt | 0/8 | **0.0081** | 5.6x |

Five extra renderer updates before capture move the pixels well beyond run-to-run noise,
and the size of the shift reproduces across two independent pairings — 0.1266 against
0.1249 for RT, 0.0079 against 0.0081 for PT. Runs sharing a warmup agree with each other
as well as ordinary repeats do, so the extra updates are not simply adding noise.

This supports the hypothesis from Phase 3: **how many renderer updates precede a capture
determines which part of the sample sequence that capture uses.** It is not proof that the
sampler is seeded from a frame counter — extra updates could advance some other state —
but caches and temporal denoising have both been eliminated, and a convergence explanation
does not fit, since more warmup would then reduce the spread within a condition and it
does not.

## Phase 5 — NVIDIA's documented deterministic path, tested

Prompted by external review, which correctly objected that Phase 2a searched only the
carb settings trees and so could not support a claim about what the build exposes. An API
probe (job 6107) found three controls invisible to that search:

| control | present |
|---|---|
| `omni.usd.get_context().reset_renderer_accumulation()` | yes |
| `hydra_texture.set_updates_enabled()` | yes |
| `/renderer/multiGpu/enabled` | **True** — multi-GPU was on for every earlier phase |

NVIDIA documents `reset_renderer_accumulation()` as making a fixed number of subsequently
rendered frames deterministic irrespective of prior frame history. That is exactly the
history dependence Phase 2c measured, so it is the strongest available candidate.

### The deterministic lane

Opt-in behind `FACTORY_DETERMINISTIC_CAPTURE=1`; production behaviour is unchanged. It
disables multi-GPU, calls `reset_renderer_accumulation()` immediately before every
`capture.start()` with nothing rendering in between, and sets `/rtx/pathtracing/spp`
independently of `totalSpp`. Bundle `dt_det`: 8 frames, 1920x1080, seed 50, same config
bytes as the `dt_control` bundle apart from paths. Reset confirmed in the logs at 16 calls
per run — once before each capture, both render modes, all 8 frames.

### Result: it does not produce byte-identical RGB

Three clean repeats, all three pairs:

| pair | RT identical | PT identical | segmentation | depth |
|---|---|---|---|---|
| rep1 vs rep2 | 0 / 8 | 0 / 8 | 8 / 8 | 8 / 8 |
| rep1 vs rep3 | 0 / 8 | 0 / 8 | 8 / 8 | 8 / 8 |
| rep2 vs rep3 | 0 / 8 | 0 / 8 | 8 / 8 | 8 / 8 |

**0 of 48 RGB comparisons identical**, by decoded array and by PNG hash alike. Review
asked for more than one lucky identical pair before declaring success; there was not one.

### It does not even reduce the variation

Mean absolute decoded-RGB difference, three pairs per arm:

| arm | RT MAD | PT MAD |
|---|---|---|
| control (no deterministic lane) | 0.0729, 0.0731, 0.0729 | 0.0027, 0.0016, 0.0029 |
| deterministic lane, `spp=32` | 0.0867, 0.0865, 0.0854 | confounded, not attributed |
| deterministic lane, `spp=128` (matched) | 0.0837 | **0.0001** |

Both RT clusters are tight and cleanly separated. The deterministic lane **increases** RT
run-to-run variation by roughly 18% rather than removing it. Which of its two changes is
responsible — disabling multi-GPU, or discarding warmed renderer state at the reset — was
not decomposed; it would take two more arms and does not affect the conclusion.

### Caveats recorded against this phase

- The first deterministic arm ran `spp=32` against the control's 128, so its PT column
  is confounded by convergence and is not attributed. The matched arm below replaces it.
- **"Single GPU" is weaker than it sounds.** The kit app starts with
  `--/renderer/multiGpu/enabled=True` and the lane flips it to `False` after startup,
  before any capture. Whether the renderer re-partitions devices on that late change is
  unverified.
- `set_updates_enabled(False)` gating **was** tested, in two forms. Both failed for the
  structural reason anticipated here. See the gating section below.

### PT-matched arm: the reset helps PT a great deal, and still not enough

Repeating the lane with `spp=128`, matching the control, so the reset and single-GPU are
the only differences:

Four runs, six pairs. PT mean absolute difference falls from **0.0027 (control) to
0.000035 - 0.000102** — roughly 27x to 75x. RT is untouched (MAD 0.080 - 0.086, in line
with the `spp=32` arm and above control). Every pair is **0/8 byte-identical**.

**A correction against the first pair.** On a single pair this arm looked as though four
of eight frames agreed to within one code value, and that was written up as such. Running
three more repeats removed it. Maximum PT code-value difference per frame, taken over all
six pairs:

| frame | max diff over 6 pairs | per-pair values |
|---|---|---|
| 0000 | 4 | 1, 1, 4, 1, 4, 4 |
| 0001 | 18 | 1, 18, 1, 18, 1, 18 |
| 0002 | 6 | 6, 6, 6, 1, 1, 1 |
| 0003 | 2 | 1, 1, 2, 1, 2, 2 |
| 0004 | 7 | 7, 7, 7, 1, 4, 4 |
| 0005 | 40 | 40, 40, 40, 1, 1, 1 |
| 0006 | 57 | 57, 57, 57, 57, 57, 2 |
| 0007 | 96 | 96, 96, 96, 40, 40, 1 |

**No frame stays within one code value across every pair** (0 of 8), and the worst case
reaches 96 of 255. Any given pair can look near-exact on a given frame; which frames those
are is not stable. We checked whether the pattern tracked submission order within a batch
and it does not — the pairwise mean differences show no such grouping.

So the accumulation reset genuinely does large work on the *average* error for path
tracing, and does not control the *tail*. The mean is tiny and the maximum is not.

The practical reading has to be stated on the tail, not the mean: a predeclared tolerance
for PT would need to be set around 100 code values on a sparse pixel set, not around one.
That is still a defensible tolerance for a per-component criterion, but it is a much
weaker claim than the first pair suggested, and the earlier wording overstated it.

### Update gating: tested, and incompatible with this capture path

Review called this the crucial test. It was run twice.

**Gated from render-product creation.** The run died on frame 0 with
`Unexpected RGB array shape. array_shape=(0,)` — the RGB annotator returns a zero-length
array because the hydra texture never updated. Our annotation pass needs the same updates
the gate suppresses.

**Gated only over the idle window between frames** (open before `rep.orchestrator.step`,
closed after the frame's metadata is written). This runs to completion: 8 frames, 32 gate
transitions per run, no errors. The comparison looks like a decisive success:

| mode | PNG identical | decoded array identical |
|---|---|---|
| RT | 0 / 8 | 0 / 8 |
| PT | **8 / 8** | **8 / 8** |

**It is not a success. The PT frames are pure black.** Mean luma 0.00, max 0, one unique
value across all 1920x1080 pixels of all eight frames. Three complete runs were made and
all three pairs score 8/8 — the repetition the review asked for is satisfied, and it
certifies nothing, because every run produced nothing. The failure mode of the first form did not go away in the second, it
only stopped raising.

| arm | PT mean luma range | all-black frames |
|---|---|---|
| control | 4.27 - 23.77 | 0 / 8 |
| deterministic lane, `spp=128` | 3.53 - 21.82 | 0 / 8 |
| update gating | 0.00 - 0.00 | **8 / 8** |

Recorded at length because a byte-equality check alone would have reported this arm as
the result the whole diagnostic was looking for. **Any future reproducibility claim in
this project must carry a non-degeneracy check alongside the equality check.** The same
trap would accept a crashed renderer as perfect reproducibility.

Update gating is therefore not available to us: rendering in this path is driven by
`app.update()`, so suppressing updates suppresses the image. Testing it properly would
require the `orchestrator.step`-based harness the review assumed we had, which is a
different capture architecture rather than a flag.

### The sample-count defect cannot be closed by readback

A separate probe (job 6123) set the two keys apart and read them back. The settings store
echoes whatever it is given, including `spp=512`, far outside the 1-32 per-frame range
NVIDIA documents:

```
default    spp=64  totalSpp=64
after set  spp=32  totalSpp=128   (stable across 10 updates)
requested spp=1/8/32/64/128/512 -> readback 1/8/32/64/128/512
```

So readback is not verification, and the blocking defect recorded at the top of this
document stands. Note also that the `counterfactual_pair_*.json` sidecar still records
`samples_per_pixel` from the single config value, so it reports 128 for a run that set
`spp=32`. That is a provenance defect in its own right and needs fixing before any
convergence work.

## Conclusion of the diagnostic

**Exact-byte RGB regeneration is not attainable with this renderer on this build,
including along NVIDIA's own documented deterministic path. Stabilising frame position
would not achieve it either.**

This verdict was deliberately re-tested after review found the earlier version rested on a
settings-tree search that could not see the renderer-reset API. The API exists, it was
implemented, it was confirmed firing before every capture, and it does not close the gap —
so the conclusion is now held on a measured negative rather than on an absence of
evidence.

The decisive observation is in the table above and in every condition tested: with the
same configuration, same seed, same scene, same sequence position and the same warmup,
runs are still **0/8 byte-identical**, at an RT mean absolute difference around 0.072.
Position accounts for roughly a 3x multiplier on top of that floor; it does not explain
the floor itself. Removing every mechanism we can reach — light caches, path caches, rtpt
caches, cache jitter, temporal denoising — moves the floor slightly and never to zero.
Phase 5 adds the strongest remaining candidate, `reset_renderer_accumulation()` combined
with single-GPU rendering: 0 of 48 comparisons identical across three repeats, with RT
variation about 18% *higher* than control rather than lower. No sampler-seed setting was
found under the probed settings roots, and the one documented renderer-determinism API
this build does expose has now been tested and does not deliver byte equality here.

What was established, in order:

1. Decoded pixels differ run to run, not just PNG containers, concentrated on the subject
   and heaviest on small components, with a heavy tail reaching 232 of 255.
2. Geometry and depth reproduce bit-exactly in every comparison, so the pose and seed
   streams are sound and the problem is confined to radiance.
3. Persistent caches are not the cause.
4. Restart is free; changing a frame's sequence position costs about 3x in RT and does not
   grow with the size of the shift.
5. Temporal denoising is not the cause.
6. The number of renderer updates before capture systematically selects renderer state
   in a repeatable way, consistent with sample/frame-index advancement. This is an
   observed dependence, not a demonstrated mechanism: we did not read a frame index.
7. A residual run-to-run difference survives all of the above.
8. NVIDIA's documented renderer-accumulation reset, with multi-GPU disabled and the
   sample-count keys separated, leaves the RT residual intact and slightly enlarges it,
   but shrinks the PT residual by roughly 27x — to at most one code value on four of
   eight frames. It does not reach byte equality.
9. Suppressing renderer updates outside capture does reach byte equality, by producing
   black frames. It is not usable.

### What this means for the campaign

- **The exact-byte floor is unmet and should be recorded as failed**, which is what the
  Group 2 plan requires: retain the failed verdict and ask the Program Director for a
  recorded criterion change, with the measured variation published, tolerances predeclared,
  and original hashes kept. Nothing here justifies introducing a tolerance quietly.
- **Sharding and resume remain worth designing carefully.** They are responsible for the
  3x multiplier, not the floor, but that multiplier is ours to avoid by keeping frames at
  stable sequence positions. This is cheaper than anything else on the list.
- **A tolerance must be set per component, not on whole-image PSNR.** Background is
  effectively static while small components change across most of their pixels, so a
  whole-image figure would be set by the wrong pixels.
- **Gate stability needs its own check.** Verdicts were identical across the repeat pair,
  but one measurement of 144 sat closer to its limit than the observed drift, so a
  campaign should expect some frames whose accept/reject depends on which render it got.

### Still open

- **The `spp`/`totalSpp` conflation** is recorded above as a blocking validity defect for
  PT convergence claims. Phase 5 separated the keys and showed the settings store echoes
  any value, including illegal ones, so readback cannot close it. Verifying the count
  actually accumulated needs a measurement, not a read.
- **Update gating is closed, not outstanding.** It was tested in two forms; both starve
  the capture. The route by which the verdict could still change is an
  `orchestrator.step`-based capture architecture, which is a rebuild rather than a flag.
- **Equality checks need a non-degeneracy companion.** The gating arm scored 8/8
  byte-identical PT with entirely black images. Nothing in our validation would have
  caught that.
- **The counterfactual sidecar misreports `samples_per_pixel`** whenever the two keys
  differ, since it records the single config value.
- **Infrastructure:** the RTX descriptor wedge recurred (job 6115), and the process did
  not exit on the fatal error — it held a GPU slice in RUNNING until cancelled manually.
  Worth flagging to whoever owns the node, since an unattended campaign would stall on it.
