# G1-24 Fault Pack Protocol V1

## Contents

- [1. Hypothesis](#1-hypothesis)
- [2. Conditions](#2-conditions)
- [3. Metrics](#3-metrics)
- [4. Acceptance](#4-acceptance)
- [5. Evidence](#5-evidence)
- [6. Handoff](#6-handoff)

## 1. Hypothesis

The G1-12S variant runs and the G1-24 paired-episode runs, assembled by one notebook, give Groups 2 and 3 a pack in which every positive is measured, every truth field is supervision-only and every outcome on JWST has a counterpart on Roman built by the same code path.

## 2. Conditions

- **Inputs:** the six variant runs (JWST v2 and Roman v3 at minor, moderate and severe) and the one episode run, each read from its sealed record when the seal exists and from its attempt otherwise; both fault registries, the shared truth schema and the G1-23 measurement specification.
- **Run gate:** a variant run enters only if its notebook executed, every close-up is visible and every below-resolution control is below resolution; the episode run enters only if its healthy-replay guard passed on both targets.
- **Labels:** a visual pair's label is the status its own capture measured. A pair projected under the resolvable size is refused unless it is labelled below resolution, a visible pair needs measured contrast pixels, and occluded pairs keep their label. No probe or second capture can promote a pair.
- **Channels:** the RGB channel is observable for a visible pair; the range channel counts mask pixels whose range change exceeds the G1-23 range sigma. Temporal channels carry the paired-episode verdict against a null fitted on the other fold.
- **Budget:** Group 1 freezes the sample budget in each registry (card G1-24, D-apmc5-133); the pack sets it against what the runs achieved and names any short cell.
- **Execution:** one Slurm job runs the percent-format notebook built with `jwst-nb` inside its allocation.

## 3. Metrics

- **Coverage:** pairs and events per target, family and band; budget cells met.
- **Labels:** label per pair purpose and its agreement with the declared state.
- **Benchmark:** per family class, band and outcome, the JWST and Roman values side by side.
- **Publication readiness:** private paths found in published text files, files and bytes in the manifest.

## 4. Acceptance

- Every input run passes its gate and every truth record validates against the shared schema.
- Every frozen budget cell is met or named in `sample_budget.json`.
- The sampling example runs against the assembled pack.
- No published text file names a private scratch or home path.

## 5. Evidence

- **Attempt:** allocate with `tools/allocate_attempt.py --study semantics_zones_anomalies --experiment g1_24_fault_pack_v1`; the pack is written under the attempt's `outputs/fault_pack/`.
- **Proof:** the executed notebook with its HTML and PDF exports and the pack manifest, sealed under `records/runs/semantics_zones_anomalies/`.

## 6. Handoff

The pack is requested as `digital_twin/fault_pack` version `v1` with `jwst-asset-publish`. Groups 2 and 3 build on its `current` pointer and report problems as issues against the published version.
