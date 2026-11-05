# Group 1 Handoff Bundle, October 10 Freeze

Our Group 1 Digital Twin handoff after GATE-09 (task cards G1-06, G1-21, G1-23, G1-08 and G1-29). It carries the frozen mission contract v1.2, the measurement specification v1.1, the target adapter schema v1.1, the G1-08 inspector acceptance, the GATE-09 proof records of both releases and the anomaly label map v1.1 with the anomaly scene and fault pack findings. Every other file of `group1_handoff_20260925_r10` is carried byte for byte unless its repository source changed or it named a private folder, and `provenance.json` names the source, commit, size and sha256 of each file.

## Contents

- [1. What Changed From Revision 10](#1-what-changed-from-revision-10)
- [2. GATE-09 Proof](#2-gate-09-proof)
- [3. Files Not Carried](#3-files-not-carried)
- [4. Companions](#4-companions)
- [5. Reading The Earlier READMEs](#5-reading-the-earlier-readmes)
- [6. Status](#6-status)

## 1. What Changed From Revision 10

- **Mission contract:** `interface_v2/mission_contract_v1_2.yaml`, frozen October 8, names the pinned `jwst_inspect_scene/versions/v2`, `roman_inspect_scene/versions/v3` and `inspector_microsat/versions/v2` roots, the 1720 Wh battery its source states and the VERITAS exclusion. v1 and v1.1 are not carried (section 3) and stay readable in revision 10.
- **Measurement specification:** `interface_v2/inspector_spec_v1_1.yaml`, frozen in place October 8, adds the thermal camera and the star tracker; `notices/inspector_spec_v1_1_notice_group2.md` and `notices/inspector_spec_v1_1_notice_group3.md` state what each consumer changes.
- **Target adapter schema:** `interface_v2/target_adapter_schema_v1_1.yaml`, the schema the GATE-09 named checks judge, with the pixel footprint v1.1 table and the capture sidecar v2 schema beside it.
- **Inspector acceptance:** `findings/inspector_microsat_v2_v6_acceptance.md` accepts the published inspector (candidate 10) on all five G1-08 items, and `interface_v2/inspector_microsat_v2.json` names that candidate.
- **Change notice:** `notices/h03_contract_spec_refreeze_notice.md` is the H-03 notice for the refreeze.
- **Anomaly labels:** `interface_v2/damage_label_map_v1_1.yaml` appends the visibility states the v2 anomaly scenes record; `notices/g1_12s_anomaly_scenes_v2_notice.md` tells Group 2 what changed, and `findings/jwst_anomaly_scenes_v2_finding.md` and `findings/fault_pack_v3_finding.md` state what each release measured.
- **Refreshed sources:** the interface README, the source discrepancy cards, the inspector v6 notice, the fault registry and injector, the regression suite and the validators carry the bytes canonical main holds now; the previous copies named retired asset aliases or private folders.

## 2. GATE-09 Proof

- **Finding:** `findings/gate09_proof_finding.md` states the proof run of both releases, the named checks and what a rebuild reproduces.
- **Result:** Roman v3 passes GATE-09 in its full-mode run of record; JWST v2's run of record passes GATE-01 to GATE-08 and 4 of 5 named checks, `mission_frames` failing only because main writes the subtree overlay in crate encoding where v2's root names the text layer; v2 itself, judged directly by the same checks, passes 5 of 5.
- **Evidence:** `evidence/gate09/<target>/` holds each release gate's named checks, acceptance, contract verdict and run summary, copied from the sealed records, and `published_named_checks.json`, the same checks on the published version; `evidence/gate09/<target>/reproduction/` holds the file-by-file comparison of the gate's staged package with the published version (`summary.json`, `comparison.csv`) and the G1-19 drill's stricter comparison (`g1_19_comparison.*`); `evidence/gate09/jwst/power_admin_card_allocations.csv` is the power governor's record of the card's limit during the JWST run.

## 3. Files Not Carried

- **Rule:** a revision-10 file is left out when it names a private folder or a retired asset alias and canonical main holds no corrected source for it. `dropped_from_previous` in `provenance.json` lists every file with its reason, and each stays readable in `group1_handoff/versions/20260925_r10`.
- **Material ranges:** the G1-05 files under `materials/` (the adopted ranges, the JWST and Roman range and measured-material tables, the anchor, endpoint, noise-floor, probe and draw tables and the endpoint figure).
- **Superseded frozen files:** `interface_v2/mission_contract_v1.yaml`, `mission_contract_v1_1.yaml`, `inspector_spec_v1.yaml`, `target_adapter_schema_v1.yaml` and `pixel_footprint_v1.*`; their successors are carried.
- **Contract and receipts:** `interface_v2/label_zone_contract_v1.yaml`, whose current revision is the companion `label_zone_contract/versions/v1_r4`, and the telescope-package README and receipts.
- **Surveys and diffs:** `faults/fault_surface_survey_v1.*`, whose current source is the companion fault pack, and `evidence/inspector_diff.json` with its table.
- **Carried history:** a carried file's provenance row names `carried_from`; where its previous row named a private folder, `history_fields_in_previous` lists the fields that remain in revision 10's record.

## 4. Companions

- **Pinned versions:** `provenance.json` names every companion by its `versions/<version>` folder and its publication request: the JWST v2 and Roman v3 scenes, the inspector v2, mission scene v2, thermal model v1, fault pack v3, solar system observatory v4, dynamics and frame references v1, flight stages v5, the label and zone contract v1 r4, the render regression golden set and suite validation v2, the anomaly scenes v2 and the ResNet-50 weights v2.
- **Retired names:** the flat companion names of revision 10 are retired from this record; `LEGACY_PATHS.csv` maps each to its version folder.

## 5. Reading The Earlier READMEs

- **`README_r10.md`:** the README of revision 10, for the label and zone contract revision 4.
- **`README_r9.md` to `README_r4.md`:** as `README_r10.md` and `README_r9.md` describe them.

## 6. Status

- **Branch:** the changed files are on `apmc5/g1-06-gate09-proof`; the bundle is built from its merged commit with `tools/build_handoff_bundle.py @digital_twin/docs/handoffs/group1_handoff_20261010.args`.
- **Immutable:** this directory is a snapshot; revision 10 and the earlier bundles stay published and unaltered.
