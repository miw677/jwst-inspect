# Git Temu Governance For Group 3

Group 3 (Autonomous Inspection) publishes through Git Temu like every team; the member workflow is in the member guide served at the forge (`/gittemu/readme`) and in the project README section 17. This page records what is specific to the Group 3 package: the team merge lane the administrator enabled on 2026-09-19, its exact scope, and what still needs the administrator.

## Contents

- [1. The Decision](#1-the-decision)
- [2. The Autonomous Merge Lane](#2-the-autonomous-merge-lane)
- [3. What Stays With The Administrator](#3-what-stays-with-the-administrator)
- [4. Required Context And Checks](#4-required-context-and-checks)
- [5. How It Is Enforced](#5-how-it-is-enforced)

## 1. The Decision

- **Grant:** on 2026-09-19 the administrator, Arthur Perotti (`apmc5`), extended the team merge lanes to Group 3 so that anyone on the team can approve and merge the pull requests the team creates within its own published folder, without waiting for a separate approver.
- **Boundary:** the self-service applies only to the `autonomous/` subtree of canonical `main`, the folder that `/data/groups/autonomous/source` points at; nothing outside it can be approved or merged by the team on its own.
- **Unchanged:** `apmc5` remains the approver and merger for everything published under `/data/shared` and `/data/groups/digital_twin`, and for every other path of the canonical repository.

## 2. The Autonomous Merge Lane

- **Who:** every account in the `jwst-autonomous` Unix group. Membership is the roster; the forge team `jwst-inspect/autonomous-mergers` mirrors it and is reconciled by the administrator's sync, never edited by hand. Sponsor committee accounts are not team members and hold no lane.
- **What:** a pull request to canonical `main` whose every changed path, including the old name of a renamed file, is under `autonomous/`.
- **How:** any lane member, the author included, presses Merge on the request page once `gitemu-ci/gates` is green on the head commit. No separate approval is required. The forge refuses the literal self-approve click for everyone, so in this lane the merge itself is the team's approval; a teammate's review stays welcome and a teammate's Approve or Request changes is advisory.
- **Merge when checks succeed:** not available in the lane, because the lane check runs at the moment of the merge and a scheduled merge would land later without it. Merge once the gate is green.

## 3. What Stays With The Administrator

- **Any request that touches a path outside `autonomous/`:** the repository root files, `digital_twin/`, `benchmark/`, `docs/`, `assets/`, `data/`, `bin/`, and the GitLab-era top-level folders. The gateway refuses the lane merge and lists the paths outside the lane; split the request so the `autonomous/` part rides the lane, or ask the administrator to merge the whole.
- **Holds:** the administrator can hold any request by requesting their own review on it; the forge blocks the merge until that review is done.
- **Publication elsewhere:** cross-group deliverables (`scripted_policy.py`, `ppo_policy_checkpoint.pt`, `raster_vs_path_traced_eval.csv`, and anything another team consumes from the shared trees) still go through `jwst-asset-publish` with administrator approval; nothing lands under `/data/shared/assets` on the team's own authority.

## 4. Required Context And Checks

- **Gate status:** `gitemu-ci/gates` must be green on the exact head commit; a new push gets a new run and the merge button waits for it.
- **Request body:** names the task card it serves (Group 3 plan, `project_alignment.md` section 15), the study or experiment, and evidence paths under retained records rather than scratch.
- **Receipt:** the closed agent-log receipt when an agent authored any part of the change.
- **Up to date:** the branch must not be behind `main`; update it and let the gate rerun before merging.
- **Hard gates are not waived:** the scripted-baseline credibility gate and the safety floors still govern any headline claim; the lane changes who merges, not what counts as done.

## 5. How It Is Enforced

- **Gateway:** every merge request, from the browser and from the API, passes the merge-lane policy before the forge sees it; a refusal names the reason and the paths outside the lane, and every decision is written to the audit journal.
- **Forge:** the `main` protection lists the administrator and the `benchmark-mergers` and `autonomous-mergers` teams as the only mergers, requires the gate status, and blocks on outdated branches, official rejections, and open administrator review requests; every other branch and every tag stay administrator-only.
- **Pre-receive gate:** the root-owned hook re-checks the same confinement when the merge lands and refuses a non-administrator push to `main` that reaches outside its lane, so a misconfigured gateway could not widen the lane.
