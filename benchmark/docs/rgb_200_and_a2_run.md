# Fresh RGB run and A2 launch validation

Status: generation/schema pass; A2 rejection test passes; provisional RGB quality
fails overall (133/200 pass, 67 flagged). No thresholds changed.

We are running a fresh nominal Group 1 sample through PR #44 and measuring it
against the unchanged provisional RGB rules from Chloe's quality study. This is
an image-quality test, not the B1 repeatability campaign or a production release.

## Setup and jobs

The source bundle is from PR head `115181037c38ad1c44738e7bdf8f0ba0dca2226e`.
The config matches Chloe's recorded quality-study config except private paths;
the USD lighting overlay is byte-identical. It uses seed 50, 1080x1080, paired
RT/PT output, PT 128 samples/pixel, denoiser off and four bounces. Diagnostic
lighting is 10% source Sun plus 5% opposite fill. Required outputs and QA previews
are retained. This does not approve diagnostic fill as production lighting.

| Job | Purpose | Result |
|---|---|---|
| 5949 | Prepare immutable 200-frame and one-frame bundles | Completed |
| 5950 | Fresh 200-frame render | COMPLETED in 30m02s; nominal/ingestion/schema pass |
| 5951 | A2 one-frame valid control through actual launcher | Pass: renderer, nominal and schema exits 0 |
| 5952 | A2 one-frame missing-field rejection through actual launcher | Pass: schema exit 1 and launch failure, as expected |
| 5953 | Unchanged RGB quality checks on all 200 new frames | FAILED in 1m08s: 133 pass, 67 flagged |
| 5960 | Checkpoint verification and evidence retention | Completed: 200/200 checkpoints, 1,600 core artifacts |

The RGB report checks size/framing, spacecraft brightness and clipping, as well
as the provisional background rule. A successful launcher is distinct from a
passing RGB report. No limit will be changed to make this sample pass.

The [A2 test procedure](a2_launch_rejection.md) explains the controlled metadata
fault and why the negative Slurm job is expected to fail with exit 1 when the
test itself succeeds. All renderer and validator subprocesses are real.

## What the new RGB check found

All 200 frames pass the original whole-image nonblack floor in both render modes.
Under the unchanged provisional quality checks, 133 pass and 67 are flagged:
54 have clipping failures and 14 have brightness failures; one is in both groups.
All 14 brightness failures occur in RT; PT has none. Clipping flags occur in
29 RT frames and 54 PT frames. These counts are recorded in
`quality_by_renderer.json`. They identify what to investigate, not the cause.
Chloe's reference had 132 passes and 68 flags. This new run therefore does not
establish a fully passing RGB batch or an accepted repeatability criterion.

These flags measure potential loss of spacecraft detail. They are not an approved
classification of unusable images. Chi Chun still needs to review the limits and
legitimate shadow/highlight exceptions. If an all-frame pass is required under
these limits, image generation needs further work; loosening a limit or discarding
flagged views is not recorded as a fix here.

The frame counts, settings, thresholds and failures are in `rgb_quality_200.json`,
`quality_summary.json` and `final_summary.json` in the retained record. The latter
also records the passing nominal/schema result and all checkpoint checks. The
quality command returns nonzero on the observed failure; it is not report-only.

## Evidence

Retained record directory:
`/data/groups/benchmark/runs/rgb_a2_20260920T223604Z`.

Active output/source bundles:
`/data/scratch/chuang/benchmark/rgb_a2/20260920T223604Z`.

The retained record includes configs/source snapshots, matched-setup verification,
submission scripts, scheduler accounting, logs, quality/nominal/schema reports,
checkpoint results and a SHA-256 evidence manifest. Complete A2 control/rejection
outputs are retained. For the RGB study, the first two passing and first two
flagged frames are retained with their core outputs; `selected_frames.json`
records the selection. The full 200-frame dataset remains at its original scratch
path. This is not a production dataset publication.

The inherited ACLs permit team read access. We have not claimed a receiving-user
consumption test; that remains separate A3b work.

## Acceptance boundary

Crystal confirmed CPA A1 acceptance. A2 receives actual-launch acceptance
results from this test; its accountable owner still confirms the required-output
profile. A3a and A3b are separate PRs for the expanded contracts and handoff.
No 1,000-frame repeatability campaign or 10,000-frame candidate is claimed here.
