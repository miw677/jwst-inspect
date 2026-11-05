# Reproduce Shared Assets Protocol V1

Every current Group 1 version under `/data/shared/assets/digital_twin/` must be usable and reproducible by a member who did not publish it. This protocol fixes how that is shown.

## Contents

- [1. Question](#1-question)
- [2. Conditions](#2-conditions)
- [3. Metrics](#3-metrics)
- [4. Acceptance](#4-acceptance)
- [5. Evidence](#5-evidence)

## 1. Question

Can a non-owner member, from their own clone and scratch, load every current version and follow the reproduction its `REPRODUCE.json` names?

## 2. Conditions

- **Account:** a member account that published none of the versions and holds only group permissions (the drill account `dtdrill`), run by the administrator through sudo.
- **Clone and scratch:** the account's own GitTemu fork cloned with `git-temu clone`, and its own `/data/scratch/<account>`; nothing is read from the publisher's home or scratch.
- **Load check:** `tools/reproduce_shared_asset.py load` over every current version, inside a one-slice interactive grant because it composes USD stages.
- **Re-run:** each entry point that rebuilds without a multi-hour GPU pipeline is re-run from the named commit in a worktree of the account's clone, and its output compared file by file with the published manifest. Scene, flight-stage and observatory rebuilds are GPU jobs of hours with a measured plan and are booked in the recurring windows.

## 3. Metrics

- **Per version:** files matching the manifest, USD stages composed and asset paths unresolved (renderer-native material modules excluded), presence of `REPRODUCE.json`, its commit state on the account's `canonical/main`, pinned inputs still matching, and whether the account can read the run record.
- **Per re-run:** files identical, differing and missing against the published manifest.

## 4. Acceptance

- **Verdicts:** every version is REPRODUCIBLE, LOADS or FAILS by the rule the tool prints, and each FAILS names the unresolved path or mismatched file.
- **Re-runs:** deterministic files reproduce byte for byte; a `REPRODUCE.json` may differ only in its free-text note.

## 5. Evidence

The account's tables, sidecars, logs and rebuild comparisons are brought into an allocated attempt and sealed under `records/runs/reuse_reproduction/`; the sidecars name the account and its clone's commit.
