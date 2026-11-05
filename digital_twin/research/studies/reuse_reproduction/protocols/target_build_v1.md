# Target Build Protocol V1

We adapt the proven weeks 1 to 6 method into this study-owned experiment; the frozen originals stay pinned under `archive/m2_weeks_01_06/` and the measured M2 baselines remain the reference.

## Contents

- [1. Hypothesis](#1-hypothesis)
- [2. Conditions](#2-conditions)
- [3. Metrics](#3-metrics)
- [4. Acceptance](#4-acceptance)
- [5. Evidence](#5-evidence)

## 1. Hypothesis

The full stage chain rebuilds a telescope digital twin from raw data for any target whose target config layer exists, producing a gate-green release candidate without editing source, which is the reuse claim the interface makes.

## 2. Conditions

- **Inputs:** one target config layer under `config/targets/<target>/` naming the raw sources, component specification, taxonomy, reference dimensions, and mass budget.
- **Chain:** the ordered stages in `config/common/pipeline_stages.yaml`, each an attempt-scoped run under one shared attempt root, stopping on the first stage that is not green.

## 3. Metrics

- **Chain:** every stage reaches green in order, with one ledger row per stage.
- **Verdict:** the release gate's eight dimensions on the final candidate.
- **Wall clock:** per-stage elapsed recorded in the ledger against the measured M2 baseline.

## 4. Acceptance

- Every stage green and the release gate verdict green on the packaged candidate for the named target.

## 5. Evidence

- Sealed under `records/runs/reuse_reproduction/<attempt_id>/`; the run's acceptance sheet and artifact manifest carry every number this protocol's verdict cites.
