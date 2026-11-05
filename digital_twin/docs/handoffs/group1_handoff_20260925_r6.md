# Group 1 Handoff Bundle, September 25 Freeze, Revision 6

The Group 1 Digital Twin handoff of September 25 after the fifth review round of request 76: revision 5 with the G1-25 target adapter schema pointing at the G1-03 contract by its request and repository path, and the G1-25 and G1-23 frozen files carrying their sign-off rules. Every other file of `group1_handoff_20260925_r5` is carried byte for byte; `provenance.json` names the branch, commit, size and sha256 of each file and whether it changed from revision 5.

## Contents

- [1. What Changed From Revision 5](#1-what-changed-from-revision-5)
- [2. Reading The Earlier READMEs](#2-reading-the-earlier-readmes)
- [3. Sign-Off](#3-sign-off)
- [4. Status](#4-status)

## 1. What Changed From Revision 5

- **G1-25 adapter schema:** `interface_v2/target_adapter_schema_v1.yaml` points its observable surfaces at the G1-03 contract on request 78 by its repository path, instead of the first `label_zone_contract_v1` publication, which has since been superseded twice. The publication current at the freeze is the one `provenance.json` names among this bundle's companions, `label_zone_contract_v1_r3`, whose contract is the copy in `interface_v2/`. The schema also gains its sign-off rule.
- **G1-23 measurement specification:** `interface_v2/inspector_spec_v1.yaml` gains its sign-off rule, and its last recipient is named in full, Gwen Sarapata. The footprint table it generates is unchanged.
- **Unchanged:** every other file of revision 5, including its G1-05 material ranges, the H-01 and H-03 change notices and the mission contract v1.1.

## 2. Reading The Earlier READMEs

- **`README_r5.md`:** the README of revision 5, for the material ranges, the change notices, the mission contract v1.1 and their validation.
- **`README_r4.md`:** the README of revision 4, for the frozen files, the label and zone contract, the fault registry, the Roman release and the regression suite. Two things there read differently now. The G1-23 recipients it names in short are Chi Chun Siu, Yaimara Gonzalez Pineiro, Jonathan Cirone and Gwen Sarapata. The G1-24 registry it lists among the frozen files is the taxonomy, whose status is `taxonomy` and whose sign-off is pending the freeze of its values with Group 2.

## 3. Sign-Off

- **Rule:** each frozen file's sign-off block names its owner, reviewer and recipients, and its sign-off rule says that approvals are recorded on the canonical request that merges it and that a requested change is a new version.
- **Where:** request 76 for G1-21, G1-23, G1-24 and G1-25, and request 78 for G1-03.

## 4. Status

- **Branches:** the two changed files are on the Group 1 freeze branch of request 76; the G1-05 files and notices of revision 5 are on `apmc5/g1-05-material-ranges`, stacked on it; the G1-03 contract is on request 78.
- **Immutable:** this directory is a snapshot; revision 5 and the earlier bundles stay published and unaltered.
