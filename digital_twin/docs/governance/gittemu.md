# GitTemu Governance For Group 1

We publish through GitTemu. The member workflow is documented at `/data/shared/admin/gittemu/git-temu_readme.md` and in the package `README.md` section 5; this page records what the Group 1 package requires of every request.

## Contents

- [1. Required Context](#1-required-context)
- [2. Required Checks](#2-required-checks)
- [3. Frozen Paths](#3-frozen-paths)

## 1. Required Context

- **Study, experiment, attempt:** named in the request body and resolvable in `research/registry.yaml` and the study `experiments/` directory.
- **Evidence:** retained record paths, never scratch paths, for any claimed result.
- **Receipt:** the closed agent-log receipt submitted with `jwst-gittemu-receipt` when an agent authored any part of the change.

## 2. Required Checks

- **Gate status:** `gitemu-ci/gates` must be green on the exact head commit; it runs the freeze check, the layout gates, and a compile pass on the prospective merge tree under the CPU partition.
- **Review:** one approval from a non-author; approvals expire when the head moves.

## 3. Frozen Paths

- **Manifest:** `research/freeze_m2.csv` lists every frozen Weeks 1 to 6 path under `archive/m2_weeks_01_06/` with its digest. Changing one requires an administrator review and a decision entry, and the pre-receive gate refuses the merge otherwise.
- **Publication:** a merge becomes live when the publisher materializes the merged commit at `/data/groups/digital_twin`; nothing changes on disk at merge time itself.
