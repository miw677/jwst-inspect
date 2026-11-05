# Inspector Change Notice Protocol V1

We tell a consumer exactly what changed between the inspector package it pinned and the one we publish now, so the switch is a reviewed change rather than a silent one. The protocol serves the H-03 handoff (task cards G1-23 and G1-08): Group 2 pinned the September 21 inspector, and the September 25 freeze publishes v6.

## Contents

- [1. Hypothesis](#1-hypothesis)
- [2. Conditions](#2-conditions)
- [3. Metrics](#3-metrics)
- [4. Acceptance](#4-acceptance)
- [5. Evidence](#5-evidence)

## 1. Hypothesis

Every leaf that differs between the two packages' specification, engineering, frame-graph and label files is listed with its old and new value, and every field a consumer's pinned reference reads is classified as unchanged, changed or absent in the new package.

## 2. Conditions

- **Packages:** two immutable published roots under `/data/shared/assets/digital_twin/`, read only, identified by their publication request and manifest digest.
- **Files:** `DT_INSPECTOR_DIFF_FILES` (default `inspector_spec.yaml`, `engineering.json`, `frame_graph.json`, `semantic_labels.json`), each parsed and flattened to dotted leaf paths; lists compare by position.
- **Consumer reference:** `DT_INSPECTOR_DIFF_CONSUMER_REFERENCE`, a consumer's committed reference file read in place; its `DT_INSPECTOR_DIFF_CONSUMER_PREFIX` key mirrors the package specification.
- **Execution:** `tools/inspector_package_diff.py` on the CPU, since it opens no image, texture, mesh or tensor; it writes only into an allocated attempt root.

## 3. Metrics

- **Per file:** leaf counts old and new, changed, added and removed leaves, and whether the bytes are identical.
- **Consumer:** fields read, fields whose value changed, fields missing from the new package, and whether the pinned digest matches the old or the new file.

## 4. Acceptance

- **IC-01:** both packages resolve with their publication records, and every compared file digest is recorded.
- **IC-02:** the consumer's pinned digest matches the earlier package, so the notice addresses the version the consumer actually holds.
- **IC-03:** the notice names every changed and missing field the consumer reads.

## 5. Evidence

`outputs/reports/inspector_diff.json` and `outputs/reports/inspector_diff.csv` in the attempt root; the notice at `docs/handoffs/notices/h03_inspector_v6_notice.md` cites the attempt.
