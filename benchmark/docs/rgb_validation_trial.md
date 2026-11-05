# Draft RGB validation trial

The [G2-03 quality-policy revision](g2_03_sensor_validation.md#quality-policy) is an explicitly selected batch-only provisional screen. The standalone checker retains the limits documented below. Earlier reports remain historical evidence; image acceptance is reopened following reviewer comments.

The current G2-03 trial uses the existing image-quality checker with failures retained, alongside generation and resume work in PR #44. Chi Chun agreed to spacecraft area at least 0.5%, spacecraft nonblack pixels at least 80%, and median spacecraft brightness at least 16/255. Near-white spacecraft pixels at most 2% and nonblack background pixels at most 2% are accepted for now, with adjustment anticipated. This feedback was relayed by Crystal; no thresholds have changed. Chloe supports measurements and image review.

The [controlled capture notebook](rgb_capture_experiment.md) tests rendering hypotheses. The quality validator evaluates RT and PT individually; byte equality between renderers or between independent runs is not a quality criterion. Formal repeatability remains separate under B1. Historical measurements below retain their original scope.

## Four questions

- Size/framing: is enough of the spacecraft visible and large enough to inspect?
- Brightness: can we see useful detail on the spacecraft?
- Clipping: are bright areas losing important detail?
- Background: is space behaving as expected without stray rendered content?

The original whole-image 0.5% nonblack rule and the provisional 0.5% spacecraft-area
rule are different. One counts pixels that are not black; the other uses the mask
to measure the spacecraft's area. Neither alone proves an image is useful.

## What the existing trial shows

We compared both RT and PT whole-frame nonblack fractions with the existing 0.5%
floor, then checked the recorded mask-aware quality verdict for the same frames.
We did not change any limit or reclassify a flagged image as approved.

| Saved study | Frames passing the nonblack floor in both modes | Of those, flagged by the provisional quality checks |
|---|---:|---:|
| Chloe's diagnostic-lighting study | 200/200 | 68/200 |
| Our source-lighting study | 29/30 | 29/29 |

The extra checks expose brightness and clipping concerns that the original floor
misses. This establishes diagnostic value, not that every flagged image is bad or
that the provisional limits are correct. Chi Chun can review the images to decide whether any shadow/highlight exceptions or revisions to the provisional limits are justified.

Evidence: `/data/scratch/cseo/phases/endurance_v2_200.json` and
`/data/scratch/chuang/benchmark/rgb_review/20260920T211921Z/export/evidence/source_lighting_quality_30.json`.
The first result uses Chloe's saved measurements, not independent access to every
raw image. Do not pool these studies: their lighting and image sizes differ.

The separate repeat pilot compares three fresh runs at four matched views. RGB
still differs; masks, depth, class sidecars and camera records match in all twelve
pair comparisons. Those are correlated comparisons of four views, not twelve
independent views. Evidence and scripts are under
`/data/scratch/chuang/benchmark/rgb_review/20260920T211921Z`.
Retain accepted evidence through the team records workflow before closure.

## How to trial the checks

Reuse `benchmark/src/validation/check_image_quality.py --report-only` and
`benchmark/src/validation/compare_render_quality.py`. The first already measures
size, brightness and clipping on the spacecraft; the second measures repeated RGB
differences. No second implementation of those metrics is needed.

1. Review a small set with a readable example, a dark example, a bright/clipped
   example and a component whose local detail is affected. Record the frame IDs,
   renderer, settings, measurements and the visual judgement together.
2. Report the original whole-image floor beside spacecraft size, spacecraft
   brightness and clipping. Preserve both failures and difficult cases.
3. Compare genuinely fresh runs with the same scene, config, seed, source,
   environment, frame IDs and required outputs. Verify those identities and all
   expected frame pairs before interpreting RGB similarity. Missing pairs or
   comparison errors must not count as passes. Record interrupted/resumed runs
   separately from independent fresh runs.
4. Keep exact-byte and decoded-pixel verdicts visible. Report RT and PT separately,
   including spacecraft-only differences and the worst frame. Do not choose a
   threshold simply because it passes the observed sample.
5. After Chi Chun's technical review and the required policy decision, freeze the
   checks and thresholds, then test a separate set of good, broken and difficult
   cases. If needed, test whether the permitted changes obscure relevant defects.

A successful report-only command means the report was produced. It does not mean
its frames passed quality or repeatability acceptance.

## What Chi Chun needs to agree

- Which checks should block acceptance, and which should only flag a review?
- What limit applies to each check? Is the denominator the image, spacecraft or
  individual component? Are both render modes required to meet it?
- Which shadows or highlights are legitimate exceptions, and how are they tagged?
- What difference between regenerated RGB images is acceptable, and must every
  frame meet the limit? How do we verify that useful detail is preserved?
- Which image size and lighting settings are approved for the acceptance runs?

The Sep 3 decision records an RGB tolerance tier, while the newer alignment plan
retains an exact-byte requirement. Crystal must obtain the authoritative decision
and any required Program Director revision. Chi Chun's technical recommendation
alone does not resolve that policy conflict. Until then, RGB exact equality remains
unmet; the measurements do not become a passing tolerance verdict.

## Milestone boundary

Source: `Group_2_CPA_Submission_Updated (2).xlsm`, `Project Plan` acceptance cells
T12, T13, T14, T16, T17, T21 and T24. See also the current
[schema acceptance crosswalk](schema_v2.md#a3-acceptance-crosswalk-not-a-closure-claim)
and [recovery ledger](recovery_ledger.md).

| Task | What must be complete |
|---|---|
| A1, Crystal, G2-15 | Evidence ledger, source map and remaining acceptance tests; record the baseline, publication/access and team review. The larger repeatability campaign is not an A1 prerequisite. |
| A2, Arturo, G2-02/G2-15 | Real Slurm launch, invalid-record rejection and a small sample with the required outputs. A green unit suite alone does not prove launch-time rejection. |
| A3a, Crystal, G2-01/G2-15/G2-16 | At the time of this trial, nominal schema v2 was implemented while the expanded sensor/temporal contract remained open. The later G2-16 v1 contract is documented in `a3a_acceptance_and_smoke.md`. |
| A3b, Crystal, G2-01/G2-15/G2-16 | Published-scene ten-frame downstream smoke, Group 3-consumable packet, schema/register and evidence ledger. Producer renders do not replace a receiving-side check. |
| B1, Arturo, G2-02 | Two independent 1,000-frame full-output runs, repeatability under the applicable agreed rule, resume evidence and measured output cost. |
| B5, Arturo, G2-04 | The 10,000-frame candidate plus manifests, provisional splits, data card, loading notebook and regeneration evidence. Its CPA predecessors include B1, B2 and B3. |
| B7, Crystal | Release promotion after the accepted candidate and frozen schema/split/metric versions agree; B4 and B5 precede this. |

The small repeatability diagnostic fits PR #44's generation/resume review. Formal
repeatability belongs to B1. Finishing B1 or rendering the B5 candidate does not
automatically close A1, A2, A3a or A3b; each needs its own acceptance evidence.

## Fresh matched-setup run

The [new 200-frame execution](rgb_200_and_a2_run.md) completed with nominal/schema
success and intact checkpoints. It passes the unchanged provisional RGB rules on
133 frames and flags 67, so overall RGB acceptance is not achieved. This confirms
that repeating Chloe's settings alone does not make every frame pass. A2's actual
launch rejection is now demonstrated; see [its test record](a2_launch_rejection.md).
Crystal has confirmed A1 acceptance. A3a/A3b remain separate PRs.
