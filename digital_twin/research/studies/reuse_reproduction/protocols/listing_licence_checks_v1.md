# Listing And Licence Checks V1

The protocol for task card G1-28's listing and licence acceptance: every distributed file of a release listed once at a path inside the package, no licence left unknown or shipped as something other than its release provenance declares, and the checks shown to refuse each defect on real released data.

## Contents

- [1. Question](#1-question)
- [2. Subjects](#2-subjects)
- [3. Measurements](#3-measurements)
- [4. Decision Rules](#4-decision-rules)
- [5. Controls](#5-controls)
- [6. Outputs](#6-outputs)
- [7. Limits](#7-limits)

## 1. Question

- **Primary:** does each current published release list every shipped file exactly once, at a path inside the package, with every licence statement naming a licence that matches its release provenance?
- **Clearance:** what would the November 6 release clearance refuse today, with pending licences no longer allowed?
- **Sensitivity:** do the two rows refuse a duplicated, escaping, missing and unlisted file, a differing licence and a placeholder licence when each is injected into a real release?

## 2. Subjects

- **Releases:** the current version of each target's scene release by its pinned version path, read from `CURRENT.csv` when the run is planned; the run script's knobs name them.
- **Gate inputs:** the frame graph and the JWST anomaly set the release gate's named-checks stage pins by default, so the named checks run exactly as GATE-09 calls them.
- **Declarations:** each target's `config/targets/<target>/release_provenance.yaml` at the run's commit.

## 3. Measurements

- **Named checks:** `programs.named_checks` on each release, with `--published-as` its own version path.
- **Provenance check:** `programs.provenance_check` on each release with its declaration, then again with `DT_GATE_ALLOW_PENDING_LICENCE=0`.
- **Counts:** shipped, listed, duplicated, escaping, missing and unlisted files; licence statements, placeholders, differing, undisclosed and pending files, each read from the reports.

## 4. Decision Rules

- **Releases pass** when the named checks are green and both new rows pass with the default knobs.
- **The clearance verdict is reported, not required:** a release that fails only on pending licences under the clearance setting is the expected state while a licence review is owed, and the finding names the upstream that blocks it.
- **Controls pass** when every injected defect is named in the detail of the row that must refuse it.

## 5. Controls

- **Injected defects:** `tools/g1_28_listing_controls.py` copies the JWST release into the attempt, picks four derived rows with the project seed, and writes one duplicated row, one row whose path leaves the package, one listed file deleted, one shipped file not listed, one licence changed to a public-domain statement and one to a placeholder.
- **The copy is judged by the same function** the gate calls, and removed after the report is written.

## 6. Outputs

- **Reports:** `outputs/reports/named_<target>.json`, `provenance_<target>.json`, `clearance_<target>.json`, `controls_jwst.json` and `exit_codes.csv`.
- **Logs:** one per step under `logs/`, and the scheduler's allocation record.

## 7. Limits

- **The release gate itself is not run:** the named checks are called through the entry the gate uses, on the published releases the gate staged.
- **Licence correctness is not judged:** the rows compare manifests with declarations and refuse placeholders and silent substitutions; whether a declared licence is right is the source review's call.
