# G1-24 Temporal Reproduction Protocol V1

Task card G1-24 asks that the same fault configuration reproduces its truth. Request 303 reruns the frozen temporal core under the fault registry pinned to JWST scene v4, so the registry's digest changes while its temporal content does not. This protocol fixes, before the comparison runs, how the rerun is judged against the temporal run of record of the scene v2 pin.

## Contents

- [1. Question](#1-question)
- [2. Conditions](#2-conditions)
- [3. Metrics](#3-metrics)
- [4. Acceptance](#4-acceptance)
- [5. Known Before The Run](#5-known-before-the-run)
- [6. Evidence](#6-evidence)
- [7. Revisions](#7-revisions)

## 1. Question

Does `g1_24_core_fault_episodes_v1` under the registry at its scene v4 pin produce the same fault commands, event truth and truth streams as the run of record under the scene v2 pin, apart from fields that name the registry digest or the run's own wall time?

## 2. Conditions

- **Reference:** the sealed run of record `g1_24_core_fault_episodes_v1__20261022T234747Z__cshen__d31689`, job 25334, registry digest `0839bf9b`.
- **Candidate:** the sealed rerun `g1_24_core_fault_episodes_v1__20261031T162606Z__cshen__025beb`, job 30012, registry digest `55012dfd`, at the same episode count and horizon.
- **Copies judged:** both sealed records under `records/runs/semantics_zones_anomalies/`, never a working run.
- **Scope:** every `fault_command.json` under `outputs/commands/`, every truth record and every truth stream under `outputs/episodes/*/truth/`, taken from the union of both trees so a file present on one side only is counted.
- **Tool:** `tools/compare_temporal_runs.py` at the commit the attempt records.

## 3. Metrics

- **Per path:** identical bytes, identical once parsed, differing fields (JSON records, with every differing field path named), differing bytes (streams), or missing on one side.
- **Census:** paths by kind and status, and every differing field path with the number of records it differs in.

## 4. Acceptance

- **Reproduced:** no path is missing on either side, every truth stream is byte-identical, and every differing field of a command or truth record is in the declared set `DT_TEMPORAL_ALLOWED_FIELDS`: `.registry_sha256` of a command, `.events[].registry_sha256` of a truth record, and `.elapsed_s`, the episode's own wall time.
- **Claim kept narrow:** a pass shows the scene pin does not reach the temporal truth on this workstation and container. It says nothing about another machine.

## 5. Known Before The Run

- **Sample:** on November 2, one command and two truth records of each run were compared by hand, and the only differing fields were the registry digest and the wall time.
- **Streams:** a hash walk on November 2 found the inertial and state streams of both runs equal in pairs. That walk is not stored, and this comparison replaces it.

## 6. Evidence

The attempt, with `outputs/comparison/comparison.csv` (one row per path) and `outputs/comparison/comparison.json` (census and verdict), is sealed under `records/runs/semantics_zones_anomalies/` and cited by the G1-24 core fault pack v3 finding.

## 7. Revisions

- **V1:** first version, written before the comparison ran.
