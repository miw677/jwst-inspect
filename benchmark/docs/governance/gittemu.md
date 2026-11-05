# Git Temu Governance For Group 2

Group 2 (Benchmark) publishes through Git Temu like every team; the member workflow is in `/data/shared/admin/gittemu/git-temu_readme.md` and in the project README section 17. This page records what is specific to the Group 2 package: the team merge lane the administrator enabled on 2026-09-19 at the team's request, its exact scope, and what still needs the administrator.

## Contents

- [1. The Ask](#1-the-ask)
- [2. The Benchmark Merge Lane](#2-the-benchmark-merge-lane)
- [3. What Stays With The Administrator](#3-what-stays-with-the-administrator)
- [4. Required Context And Checks](#4-required-context-and-checks)
- [5. How It Is Enforced](#5-how-it-is-enforced)

## 1. The Ask

- **Request:** Group 2 asked that any member of the team be able to approve and merge the team's own canonical pull requests without waiting for a separate approver, including a member's own request.
- **Boundary set by the administrator:** the self-service applies only to the team's published folder, the `benchmark/` subtree that `/data/groups/benchmark/source` points at; nothing outside it can be approved or merged by the team on its own.
- **Unchanged:** Arthur Perotti (`apmc5`) remains the approver and merger for everything published under `/data/shared` and `/data/groups/digital_twin`, and for every other path of the canonical repository.

## 2. The Benchmark Merge Lane

- **Who:** every account in the `jwst-benchmark` Unix group. Membership is the roster; the forge team `jwst-inspect/benchmark-mergers` mirrors it and is reconciled by the administrator's sync, never edited by hand.
- **What:** a pull request to canonical `main` whose every changed path, including the old name of a renamed file, is under `benchmark/`.
- **How:** any lane member, the author included, presses Merge on the request page once `gitemu-ci/gates` is green on the head commit. No separate approval is required. The forge refuses the literal self-approve click for everyone, so in this lane the merge itself is the team's approval; a teammate's review stays welcome and a teammate's Approve or Request changes is advisory.
- **Merge when checks succeed:** not available in the lane, because the lane check runs at the moment of the merge and a scheduled merge would land later without it. Merge once the gate is green.

## 3. What Stays With The Administrator

- **Any request that touches a path outside `benchmark/`:** the repository root files, `digital_twin/`, `autonomous/`, `docs/`, `assets/`, `data/`, `bin/`, and the GitLab-era top-level folders such as `12_synthetic_data_factory/` and `3D_world_baseline/`. The gateway refuses the lane merge and lists the paths outside the lane; split the request so the `benchmark/` part rides the lane, or ask the administrator to merge the whole.
- **Holds:** the administrator can hold any request by requesting their own review on it; the forge blocks the merge until that review is done.
- **Publication elsewhere:** cross-group deliverables still go through `jwst-asset-publish` with administrator approval; nothing lands under `/data/shared/assets` on the team's own authority.

## 4. Required Context And Checks

- **Gate status:** `gitemu-ci/gates` must be green on the exact head commit; a new push gets a new run and the merge button waits for it.
- **Request body:** names the task card it serves (Group 2 plan, `project_alignment.md` section 14), the study or experiment, and evidence paths under retained records rather than scratch.
- **Receipt:** the closed agent-log receipt when an agent authored any part of the change.
- **Up to date:** the branch must not be behind `main`; update it and let the gate rerun before merging.

## 5. How It Is Enforced

- **Gateway:** every merge request, from the browser and from the API, passes the merge-lane policy before the forge sees it; a refusal names the reason and the paths outside the lane, and every decision is written to the audit journal.
- **Forge:** the `main` protection lists the administrator and the `benchmark-mergers` team as the only mergers, requires the gate status, and blocks on outdated branches, official rejections, and open administrator review requests.
- **Pre-receive gate:** the root-owned hook re-checks the same confinement when the merge lands and refuses a non-administrator push to `main` that reaches outside its lane, so a misconfigured gateway could not widen the lane.
