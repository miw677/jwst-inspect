# Group 1 Handoff Bundle, September 25 Freeze, Revision 10

The Group 1 Digital Twin handoff of September 25 after the last review of request 78: revision 9 with the G1-03 label and zone contract at its revision 4 and the interface README listing it. No file was rendered or re-run for this revision; every other file of `group1_handoff_20260925_r9` is carried byte for byte, and `provenance.json` names the source, branch, commit, size and sha256 of each file and whether it changed from revision 9.

## Contents

- [1. What Changed From Revision 9](#1-what-changed-from-revision-9)
- [2. Reading The Earlier READMEs](#2-reading-the-earlier-readmes)
- [3. Status](#3-status)

## 1. What Changed From Revision 9

- **Label and zone contract:** `interface_v2/label_zone_contract_v1.yaml` is revision 4, the bytes published in `label_zone_contract_v1_r4`. Its verdict is named by distance (flight 43.2 to 83.3 m from the zone centre, outside every zone), its standoff line rests the claim on the geometric bound with the standoff control confirming it, it names both flown follow-up encounters, its footprint note states exactly how the frozen G1-23 table differs from v0, it carries its revision number and the digests of revisions 1 to 3, and it names the sealed interval records the trajectory is derived from. The zones, classes, surfaces, clearance rule and every number are those of revision 3.
- **Companion:** `provenance.json` names `label_zone_contract_v1_r4` as the contract bundle this revision is read with, in place of `label_zone_contract_v1_r3`.
- **Interface README:** `interface_v2/README.md` lists the contract beside the other frozen files.
- **Unchanged:** the G1-05 materials and the current protocol of revision 9, the telescope-package receipts of job 7710, the validators, the frozen files and the change notices.

## 2. Reading The Earlier READMEs

- **`README_r9.md`:** the README of revision 9, for the methods file, the telescope-package records and which adopted records are current.
- **`README_r8.md` to `README_r4.md`:** as `README_r9.md` section 3 describes them.

## 3. Status

- **Branch:** the changed files are on `apmc5/g1-03-label-zone-contract`, request 78, after request 81 landed on main.
- **Sign-off:** not required. Publication of this bundle completes the handoff; the contract's `sign_off` block names who it is for, and no recipient approval is a condition (D-apmc5-133, D-apmc5-134).
- **Immutable:** this directory is a snapshot; revision 9 and the earlier bundles stay published and unaltered.
