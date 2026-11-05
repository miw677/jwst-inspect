# Digital Twin Research Layout Draft

Personal draft of the durable research layout. It is not the published Group 1 source entrance.

## Contents

- [1. Status](#1-status)
- [2. Historical Record](#2-historical-record)
- [3. Studies](#3-studies)
- [4. Claims Registry](#4-claims-registry)

## 1. Status

The published Group 1 source is materialized at `/data/groups/digital_twin`; `SOURCE_GENERATION.json` names the commit. Author in a personal clone and submit through GitTemu.

## 2. Historical Record

Weeks 1 through 6 remain in the historical team root and in the sealed M2 closure. This draft does not copy those bytes.

## 3. Studies

Each study directory holds protocols, experiment notes, analysis, and findings. None of those files invent results.

## 4. Claims Registry

`claims_registry_v1.yaml` (G1-30) registers our hypotheses against the questions in `questions/`, the metrics and bars they are judged by, the claims we make with the sealed record, criterion or JSON value each one resolves to, and the runs still planned. Negative findings and limitations are claims in their own right. `tools/check_claims_registry.py` checks the structure and resolves every claim against the records tree (`DT_RECORDS_ROOT`); `--strict` also fails evidence still waiting on an open request.
