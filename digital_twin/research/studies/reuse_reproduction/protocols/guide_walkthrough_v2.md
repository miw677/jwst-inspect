# Guide Walkthrough Protocol V2

We execute the v2 guides' own commands as the G1-16 reproduction record, so the guide is proven by running it rather than by reading it.

## Contents

- [1. Hypothesis](#1-hypothesis)
- [2. Conditions](#2-conditions)
- [3. Metrics](#3-metrics)
- [4. Acceptance](#4-acceptance)
- [5. Evidence](#5-evidence)

## 1. Hypothesis

A reader who follows `docs/guides/v2/` from a clone needs no private search path and no undocumented step: every command in the guides runs as written and every file they name exists.

## 2. Conditions

- **Guides:** every `*.md` under `docs/guides/v2/` at the run's commit.
- **Execution:** each Python block in order, from the package root with `src` on the path, in a fresh namespace, inside one Slurm shard grant.

## 3. Metrics

- **Blocks:** exit state, printed output and its digest, and elapsed time per block.
- **Names:** every absolute path a guide names, and whether it exists; every private home or scratch folder a guide names.

## 4. Acceptance

- **GW-01:** every block runs to completion.
- **GW-02:** no guide names a private folder.
- **GW-03:** every named absolute path exists.

## 5. Evidence

- The run's `tables/blocks.csv`, `tables/block_outputs.json`, `tables/named_paths.csv`, `tables/guides.csv` and `reports/acceptance.json`, the executed notebook and its exports, sealed under `records/runs/reuse_reproduction/<attempt_id>/`.
