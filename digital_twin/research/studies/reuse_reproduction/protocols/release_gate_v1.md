# Release Gate Protocol V1

We adapt the proven weeks 1 to 6 method into this study-owned experiment; the frozen originals stay pinned under `archive/m2_weeks_01_06/` and the measured M2 baselines remain the reference.

## Contents

- [1. Hypothesis](#1-hypothesis)
- [2. Conditions](#2-conditions)
- [3. Metrics](#3-metrics)
- [4. Acceptance](#4-acceptance)
- [5. Evidence](#5-evidence)

## 1. Hypothesis

A release candidate assembled entirely from the published stage layers passes the eight-dimension acceptance gate, packages with a complete provenance manifest, and proves downstream consumability against the other groups' published interfaces.

## 2. Conditions

- **Upstream:** every prior stage's published interface layers.
- **Contract:** the frozen v1 scene contract under `interface/v1/`, consumed rather than re-authored.
- **Publication:** the package lands under the attempt publish root; promotion to `/data/shared/assets` is a separate administrator step and the published v1.1 release is never overwritten.

## 3. Metrics

- **Candidate:** composes from published layers only, with topology repair driving export defect classes to zero against the validator allowlist.
- **Scale:** the release candidate measures within tolerance of every published reference dimension.
- **Gate:** all eight acceptance dimensions green on the packaged candidate.
- **Manifest:** every packaged file carries provenance and sha256, and the manifest covers the package exactly.
- **Downstream:** a labelled sample validates against the Benchmark schema and a scripted inspection episode completes with zero keep-out entries.
- **Release renders:** every render the package ships is rendered by the gate from the packaged release root at the cameras, frame size, sample count and calibrated exposure the upstream release set recorded, and every shipped sidecar names that root; the upstream validation frames are never copied into the package, because that stage renders before the gate authors the topology repairs and so cannot describe the package.
- **Look-dev standing:** a lookdev_review_v1 run of this candidate is green on every criterion (the optical face seen in its views, colours agreeing with balanced photograph crops, no view unlit under every preset, no depth fight), every upstream layer it installed is byte-identical to the one the gate installed, and the owner approved its contact sheets by naming the run (`LOOKDEV_APPROVED_RUN`, D-apmc5-169); otherwise the gate does not promote. The v1.1 release and the first v1.3 attempt fail it: their mirror views show the primary mirror at 0.007 of the mirror and backplane pixels.
- **Glare:** the gold-to-aluminium luminance ratio on the release masks agrees with the certified baseline within the configured stop tolerance under the configured estimator (`GLARE_ESTIMATOR`): by default the stratified paired estimator of the measured-optics experiment, which pairs each lit render with the same render of the baseline within its lighting preset; the median per-render ratio is reported beside it. Where the target declares a certified package (`GLARE_BASELINE_PACKAGE`), its root is checked against its own manifest and rendered twice in the same allocation at the candidate's views and exposure; the candidate is paired with the first render, and the second must lie within the same tolerance of the first, so a noisier instrument fails the check instead of widening it. A declared sealed record (`GLARE_BASELINE_RECORD`) is paired and reported beside. Revised September 24 after the measured-optics provenance finding: the v1.1 record's renders came from the week 5 candidate without `bus_surface_v1.usda`, and the September 13 chain shipped validation frames rendered without the measured MLI, truss, bus and topology layers the package composes. Where the configured estimator finds no stratum with enough lit pairs, which happens on a target whose views seldom see its mirror lit, the verdict rests instead on every shipped frame lying as close to the in-job certified baseline's frame as the baseline's own repeat does: per render, the candidate's largest absolute pixel difference from the baseline must not exceed the repeat's largest absolute pixel difference from the baseline (`GLARE_UNMEASURED_FRAME_EQUIVALENCE`, `glare.frame_equivalence`), and a render that exceeds it fails. Only where the repeat is exact does this mean equal frames, which carry the baseline's ratio under any grouping, as for Roman v0.2 (36 of 36 frames identical, repeat 0.0). How far a frame within an inexact repeat can move the ratio is the open step of register section 10.
- **Render regression (GATE-10):** the gate renders the candidate once more per preset with the pinned golden set's views, fixed exposure, samples, frame size and buffers (`RELEASE_GOLDEN_SET`, by its version path) and judges those renders at the golden set's thresholds; in the same run it must refuse the golden set's unannotated segment-tilt canary. Without a pinned golden set it is blocked and the gate does not promote.
- **Re-gating a published release:** a re-gate seeds a fresh attempt with the green upstream runs of the release's sealed run of record and names that release's recorded look-dev approval (`LOOKDEV_APPROVED_RUN`). Sealing writes the published group root (`PUBLISHED_PACKAGE_ROOT`) in place of a clone path, so staging rewrites package paths under it to the gate's commit as it does clone paths, keeping the sealed records (D-apmc5-636).

## 4. Acceptance

- The eight-dimension gate is green, the manifest is exact, both downstream consumability records exist with passing verdicts, and the approved look-dev review stands for the candidate.

## 5. Evidence

- Sealed under `records/runs/reuse_reproduction/<attempt_id>/`; the run's acceptance sheet and artifact manifest carry every number this protocol's verdict cites.
