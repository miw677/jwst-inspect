# Current Pins V1

The protocol for the currency guard: every live default in the Digital Twin package names the current version of each published deliverable, never a retired version or a legacy alias, and every exemption is history, lineage or a pending repin owned by a named card.

## Contents

- [1. Question](#1-question)
- [2. Subjects](#2-subjects)
- [3. Measurements](#3-measurements)
- [4. Decision Rules](#4-decision-rules)
- [5. Controls](#5-controls)
- [6. Outputs](#6-outputs)
- [7. Limits](#7-limits)

## 1. Question

- **Primary:** does any file under the live scope name a Digital Twin deliverable version other than the one `CURRENT.csv` records as current, or a flat alias `LEGACY_PATHS.csv` lists?
- **Exemptions:** is every reference that is not current classified as history, lineage or a pending repin, each with its reason, and does every pending repin name the card whose request resolves it?
- **Aliases:** which legacy aliases does live code still cite, since an alias kept for canonical `main` is removed once nothing current cites it?

## 2. Subjects

- **Package:** the Digital Twin package at the run's commit, scope `config`, `src`, `tools`, `sbatch` and `notebooks/experiments` as `config/currency/currency_rules.yaml` declares.
- **Current set:** `/data/shared/assets/CURRENT.csv` and `/data/shared/assets/LEGACY_PATHS.csv` as read when the run starts; both are digested into the report.
- **Registry:** each experiment's status from `research/studies/*/experiments/*.yaml`; a file of an experiment recorded executed, retracted or stopped is history.

## 3. Measurements

- **References:** every match of `<deliverable>/versions/<version>` for a Digital Twin deliverable, and every alias path segment under the asset tree, with file, line, named version and current version.
- **Classification:** retired, pending, history or lineage, with the reason the rules or the registry give.
- **Counts:** references per state, per deliverable and per pending card; alias citations per alias.

## 4. Decision Rules

- **The package passes** when no reference is retired.
- **Pending is reported, not passed:** each pending repin stays listed with its card until the request that resolves it merges, and the check is rerun then.
- **An exemption without a reason, or a pending repin without a card, refuses the rules file.**

## 5. Controls

- **Canonical main:** the same check runs on a `git archive` of canonical `main` at the run's base commit with the same rules, so it must refuse exactly the live references this change repins; the difference between the two reports is the change's effect.
- **No other control is injected:** the main tree's own retired defaults are the refusal the check must make.

## 6. Outputs

- **Reports:** `outputs/reports/pins_branch.json` and `pins_main.json`, the full classification of each tree; `outputs/reports/summary.json`, the counts, the input digests and the refusal difference; `outputs/reports/exit_codes.csv`.
- **Logs:** one per step under `logs/`, and the scheduler's allocation record.

## 7. Limits

- **Text references only:** a version reached through a variable built at run time is not seen; the live defaults this protocol targets are literal paths.
- **Published assets are not scanned:** a current asset that composes a retired version is replaced by a new version of that asset, found by the USD composition audit, not by this check.
