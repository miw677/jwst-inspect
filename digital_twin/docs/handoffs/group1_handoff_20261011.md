# Group 1 Handoff Bundle, October 11 GATE-09 Closure

Our Group 1 Digital Twin handoff after the JWST v2 GATE-09 run of record (task cards G1-06 and G1-19). It changes no frozen interface: the mission contract v1.2, the measurement specification v1.1 and the target adapter schema v1.1 are carried byte for byte from `group1_handoff/versions/20261010`. It replaces the JWST GATE-09 evidence with the run of record, keeps the first run's evidence beside it, and carries the updated finding; `provenance.json` names the source, commit, size and sha256 of each file.

## Contents

- [1. What Changed From October 10](#1-what-changed-from-october-10)
- [2. GATE-09 Proof](#2-gate-09-proof)
- [3. Companions](#3-companions)
- [4. Reading The Earlier READMEs](#4-reading-the-earlier-readmes)
- [5. Status](#5-status)

## 1. What Changed From October 10

- **JWST GATE-09 evidence:** `evidence/gate09/jwst/` now holds the run of record, a rebuild at canonical main with the component subtree overlay in the text encoding v2 was built with, which passes all nine gate criteria and all five named checks with its scene root byte identical to the published root.
- **First run kept:** the October 10 bundle's JWST evidence, the first run at 4 of 5 named checks, moves to `evidence/gate09/jwst/first_run/` unchanged in content.
- **Finding:** `findings/gate09_proof_finding.md` states both runs, the reproduction of each release and the gaps that remain.
- **Unchanged:** every interface file, notice, validator, regression-suite file and the Roman evidence are carried byte for byte.

## 2. GATE-09 Proof

- **Result:** both published releases pass GATE-09 on a full-mode rebuild from canonical main, Roman v3 at 4 of 4 judged named checks and JWST v2 at 5 of 5, each with 9 of 9 gate criteria and its rebuilt root identical to the published root byte for byte.
- **Evidence:** `evidence/gate09/<target>/` holds each release gate's named checks, acceptance, contract verdict and run summary, copied from the sealed records, and `published_named_checks.json`, the same checks on the published version; `evidence/gate09/<target>/reproduction/` holds the file-by-file comparison of the gate's staged package with the published version (`summary.json`, `comparison.csv`) and the G1-19 drill's stricter comparison (`g1_19_comparison.*`); `evidence/gate09/jwst/power_admin_card_allocations.csv` is the power governor's record of the admin card's limit during the run of record.
- **Building JWST v2 again:** a rebuild reproduces the published root only with `DT_SUBTREE_OVERLAY_FILE=component_subtrees.usda`, because canonical main writes that overlay in crate encoding by default; on the default the content is identical and the bytes are not.

## 3. Companions

- **Pinned versions:** the companions of `group1_handoff/versions/20261010`, unchanged; `provenance.json` names each by its `versions/<version>` folder and its publication request.

## 4. Reading The Earlier READMEs

- **`README_20261010.md`:** the README of the October 10 freeze, for the contract and specification refreeze, the inspector acceptance and the files not carried from revision 10.
- **`README_r10.md` to `README_r4.md`:** as `README_20261010.md` describes them.

## 5. Status

- **Branch:** the changed files are on `apmc5/g1-handoff-20261011`; the bundle is built from its merged commit with `tools/build_handoff_bundle.py @digital_twin/docs/handoffs/group1_handoff_20261011.args`.
- **Immutable:** this directory is a snapshot; the October 10 bundle and the earlier bundles stay published and unaltered.
