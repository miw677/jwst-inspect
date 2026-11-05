# Ephemeris Loader Protocol V1

We convert the Horizons ephemeris CSVs into a manifest-backed parquet and validate sun-vector-at-epoch against the tool-verified reference.

## Contents

- [1. Hypothesis](#1-hypothesis)
- [2. Conditions](#2-conditions)
- [3. Metrics](#3-metrics)
- [4. Acceptance](#4-acceptance)
- [5. Evidence](#5-evidence)

## 1. Hypothesis

The parquet reproduces the source CSVs with zero row loss, and sun-vector-at-epoch agrees with the deterministic reference at sampled epochs within the documented tolerance.

## 2. Conditions

- **Inputs:** the raw ephemeris CSVs under the shared raw tree, recorded by path, size, and sha256 in the attempt record.
- **Seed:** the project seed selects the sampled epochs; the sample count is a knob.
- **Reference:** the tool-verified sun-vector path, with run identifiers recorded in the attempt.

## 3. Metrics

- **Row identity:** source row count equals parquet row count; source sha256 recorded in the manifest.
- **Vector agreement:** per-axis absolute difference at each sampled epoch against the documented tolerance knob.

## 4. Acceptance

- All sampled epochs agree within tolerance and no row is lost. Any miss is a finding, not a threshold change.

## 5. Evidence

- Terminal attempts are sealed under `records/runs/lighting_epochs/<attempt_id>/`; the finding cites that path.
