# Damage Sources Protocol V1

## Contents

- [1. Hypothesis](#1-hypothesis)
- [2. Conditions](#2-conditions)
- [3. Metrics](#3-metrics)
- [4. Acceptance](#4-acceptance)
- [5. Evidence](#5-evidence)

## 1. Hypothesis

The damage, thermal and fault models of fault pack v2 can rest on public NASA, ESA and laboratory sources alone: every value they calibrate on can be read from a downloaded document's own text, tied to its page and digest, and every value that cannot is named as a gap rather than assumed.

## 2. Conditions

- **Catalog:** `config/damage/sources_v1.yaml` names each source, its licence, what we use it for and the pattern of every fact we read from it. Scanned text is read with literal substitutions listed in the catalog.
- **Downloads:** every source is fetched into the attempt with its URL, retrieved-at time, byte count and sha256. The shared raw tree is written only by the administrator's copy script.
- **No simulation:** this experiment reads and plots; the physics models come later and are judged against what it records.
- **Trajectories:** the MEM 3 inputs are JPL Horizons heliocentric ecliptic state vectors in the MEM 3 file format; MEM 3 itself is run by the owner.

## 3. Metrics

- **Facts:** catalog facts matched against catalog facts declared.
- **Tables:** catalog tables parsed and their row counts.
- **References:** reference images rendered or fetched, each with source, page and licence.
- **Gaps:** items the sources do not support and corrections they force on the plan.

## 4. Acceptance

- Every fact is found in its own document, every table parses to rows, every figure carries a sidecar, the trajectory files follow the MEM 3 format, and every gap is listed. The owner reviews the result at checkpoint CP0 before any model is built on it.

## 5. Evidence

- Terminal attempts seal under `records/runs/semantics_zones_anomalies/<attempt_id>/`; the executed notebook, HTML and PDF form the proof set.
