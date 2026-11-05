# G1-24 Fault Pack Protocol V2

## Contents

- [1. Hypothesis](#1-hypothesis)
- [2. Conditions](#2-conditions)
- [3. Metrics](#3-metrics)
- [4. Acceptance](#4-acceptance)
- [5. Evidence](#5-evidence)
- [6. Handoff](#6-handoff)

## 1. Hypothesis

The anomaly scenes, the sunshield thermal run, the impact environment, the leak plume, the inspector temporal faults and the MLI damage run, assembled by one notebook without rerunning any physics, give Groups 2 and 3 a pack in which every family carries its physical severity and recurrence band, the provenance of each parameter, its gate results, its approval state, its observability per channel and its named gaps.

## 2. Conditions

- **Inputs:** one attempt per stage of `config/damage/fault_pack_v2_stages.yaml`, named per run in `DT_FAULT_PACK_STAGE_ATTEMPTS` and read from its sealed record when the seal exists; both v3 registries and their basis; the group decisions log, read only.
- **Cap:** the work is bounded by D-apmc5-486; no physics campaign is started for the pack, and anything not finished ships as a named gap.
- **Severity:** each parameter is one row of a stage table; a key column named `band` is the recurrence band. A family with no band cites the decision or the registry basis gap that explains why.
- **Gates:** a gate is a row of a stage's gates or verdict table, or a boolean or PASS field of its run summary; a failing gate is carried as a named gap, never hidden.
- **Observability:** per family, stage and channel, captures and observable captures are counted from each scene's own observability table and its own observable column; signature-only channels are marked as such.
- **Applicability:** a family is not applicable on a target when a stage records its host as unsourced there; a target the cap leaves unrendered carries one not-applicable row per registry family with its decision. Lanes stopped under the cap appear as rows with their stopping decisions.
- **Captures:** masks and healthy and damaged pairs are read once, hashed as they load and reduced on the allocated GPU.
- **Execution:** one Slurm job runs the percent-format notebook built with `jwst-nb` inside its allocation; test mode bounds masks and pairs per stage and allows a pending stage to be absent.

## 3. Metrics

- **Families:** status per family, recurrence bands covered, provenance rows, gates passed against total, named gaps.
- **Observability:** observable fraction per family and channel.
- **Captures:** masks and pairs indexed, pairs with changed pixels.
- **Publication readiness:** scenes withheld for private paths, private-path findings in the pack, files and bytes in the manifest.
- **Cost:** wall time and the full-mode wall estimate from the run's own capture throughput.

## 4. Acceptance

- Every number in the family table traces to a provenance, gate or observability row naming its stage table and hash.
- Every stopped lane, not-applicable family and pending stage appears as a row with its reason.
- No published text file names a private scratch or home path.
- The run of record is a full-mode run with every stage, including the combined scene, named.

## 5. Evidence

- **Attempt:** allocate with `tools/allocate_attempt.py --study semantics_zones_anomalies --experiment g1_24_fault_pack_v2 --input <stage list>`; the pack is written under the attempt's `outputs/fault_pack/`.
- **Proof:** the executed notebook with its HTML and PDF exports and the pack manifest, sealed under `records/runs/semantics_zones_anomalies/`.

## 6. Handoff

The pack is requested as `digital_twin/fault_pack` version `v2` with `jwst-asset-publish` after the full run is sealed. Groups 2 and 3 build on its `current` pointer and report problems as issues against the published version.
