# Group 1 Handoff Bundle, September 25 Freeze, Revision 9

The Group 1 Digital Twin handoff of September 25 after review 137 on request 81 and the merge of request 76: revision 8 with its methods file, interface README, telescope-package records and handoff validator taken from the repository at the building commit, and one bytecode file dropped. No file was rendered for this revision; the materials folder is carried byte for byte. `provenance.json` names the source, branch, commit, size and sha256 of each file and whether it changed from revision 8.

## Contents

- [1. What Changed From Revision 8](#1-what-changed-from-revision-8)
- [2. Which Adopted Records Are Current](#2-which-adopted-records-are-current)
- [3. Reading The Earlier READMEs](#3-reading-the-earlier-readmes)
- [4. Status](#4-status)

## 1. What Changed From Revision 8

- **Methods file:** `methods/material_ranges_v1.md` is the protocol as it stands. Revisions 7 and 8 carried the copy of revision 5, which still gave the withdrawn metallic-cell cause of the solar-cell refusal (D-apmc5-110), said a refused endpoint fails its render check and takes its midpoint rung, and treated the repeat as the only noise floor. The current protocol decides a refused endpoint by its render check with the exposure probe off, takes each floor as the larger of the repeat and the 512-sample anchor, and carries MR-09 (D-apmc5-111, D-apmc5-114). These are the rules the materials of revision 8 were measured under.
- **Interface README:** `interface_v2/README.md` lists mission contract v1.1, which the bundle has shipped since revision 5.
- **Telescope packages:** receipts G1-07 and G1-25 and `telescope_packages/README.md` come from the consumer-view handoff run on the freeze merged with main (attempt `telescope_package_handoff_v1__20260926T022135Z__apmc5__f9eb56`, job 7710, proof set `telescope_package_handoff_v1_full_f9eb56`): acceptance green on all eight criteria, both receipts accepted with no open issues. Revisions 6 to 8 carried the receipts of job 7091, which predate request 72's native-module rule.
- **Handoff validator:** `validators/handoff.py` is `dtlib.handoff` with request 72's native-module list, the code that wrote those receipts.
- **Dropped:** `validators/__pycache__/material_ranges.cpython-311.pyc`, interpreter bytecode written into revision 7's staging when the bundled validator ran there. It had no source in any provenance record.
- **Unchanged:** the materials folder (adopted records, verdicts, draws, floors, anchor read-back, probe-off launches, figure), both range specifications, mission contract v1.1, the change notices, the frozen files and every other file of revision 8.

## 2. Which Adopted Records Are Current

- **Current pair:** `materials/adopted_ranges_jwst.json` and `materials/adopted_ranges_roman.json` of this revision, the same bytes as revision 8.
- **Superseded Roman records still apply:** the Roman specification's bytes have not changed since revision 5, so the Roman records of revisions 5, 6 and 7 still pass `--adopted` against it and each gives the withdrawn solar-cell roughness range [0.3, 0.6]. Use this revision's pair, whose Roman record keeps the rule bounds [0.15, 0.6].
- **Superseded JWST records:** those of revisions 5 and 6 are refused on their specification digest.
- **Receipts:** the H-01 receiving receipts of Groups 2 and 3 are the place to record which pair each group took.

## 3. Reading The Earlier READMEs

- **`README_r8.md`:** the README of revision 8, for what the floors measure, what Roman measured and the approach-view margins of the two JWST narrowings.
- **`README_r7.md` to `README_r4.md`:** as `README_r8.md` section 5 describes them.

## 4. Status

- **Branch:** the changed files are on `apmc5/g1-05-material-ranges`, request 81, after requests 72, 76 and 80 landed on main.
- **Builder:** `tools/build_handoff_bundle.py` now drops bytecode and refuses to carry a file whose repository source changed unless it is passed again or kept with a stated reason; revision 9 passes every such file.
- **Immutable:** this directory is a snapshot; revision 8 and the earlier bundles stay published and unaltered.
