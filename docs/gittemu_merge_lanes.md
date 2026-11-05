# Git Temu Merge Lanes

Who may press Merge on a canonical pull request depends on the paths it changes. A merge lane names a team's Unix group and the folder that team publishes; a request whose every changed path is inside that folder is merged by the team itself, author included, without a separate approver. Everything else on `main` is reviewed and merged by the administrator, Arthur Perotti (`apmc5`). This page is the member-readable record of the two lanes granted on 2026-09-19 and of what stays with the administrator; the administrator's detailed records live beside the Git Temu notes.

## Contents

- [1. The Lanes](#1-the-lanes)
- [2. How A Lane Merge Works](#2-how-a-lane-merge-works)
- [3. What Stays With The Administrator](#3-what-stays-with-the-administrator)
- [4. Who Is On A Team](#4-who-is-on-a-team)
- [5. How It Is Enforced](#5-how-it-is-enforced)
- [6. Evidence](#6-evidence)

## 1. The Lanes

- **Benchmark lane (Group 2):** members of the `jwst-benchmark` Unix group merge requests confined to `benchmark/`, the subtree published at `/data/groups/benchmark/source`. Granted at Group 2's request: the team asked that anyone on the team be able to approve and merge the team's own requests without waiting for a separate approver.
- **Autonomous lane (Group 3):** members of the `jwst-autonomous` Unix group merge requests confined to `autonomous/`, the subtree published at `/data/groups/autonomous/source`. Granted by the administrator on the same terms so that anyone from the team can approve and merge the requests the team creates within its own folder.
- **Digital Twin (Group 1):** no lane; `digital_twin/` is materialized at the group root and merged by the administrator, who is a member of that team.

## 2. How A Lane Merge Works

- **Scope test:** every changed path, including the old name of a renamed file, must start with the lane's prefix. A path with a `..` segment is never inside. A request that changes nothing is not self-serviceable.
- **Gate:** `gitemu-ci/gates` must be green on the exact head commit, and the branch must not be behind `main`.
- **Approval:** none required inside the lane. The forge refuses the literal Approve click on one's own request for every account, so the merge itself is the team's approval, recorded under the merging member's identity. A teammate's Approve or Request changes is advisory.
- **Merge when checks succeed:** not available in a lane, because the lane check runs at the moment of the merge and a scheduled merge would land later without it. Merge once the gate is green.
- **Seeing the verdict:** the home page tags each request (`benchmark lane: you may merge`, `autonomous lane`, `administrator merge`); `gittemu-agent lane <n>` prints the same verdict with the paths outside the lane, and Temu Jensen knows the rule.

## 3. What Stays With The Administrator

- **Any request that touches a path outside its lane:** the repository root files, `digital_twin/`, `docs/`, `assets/`, `data/`, `bin/`, the GitLab-era top-level folders (`12_synthetic_data_factory/`, `3D_world_baseline/`), a request that spans both lanes, and anything else. The gateway refuses the lane merge and lists the paths outside; split the request so the lane part rides on its own, or ask the administrator to merge the whole.
- **Holds:** the administrator can hold any request by requesting their own review on it; the forge blocks the merge until that review is submitted.
- **Everything published under `/data/shared`:** cross-group deliverables go through `jwst-asset-publish` with administrator approval; nothing lands there on a team's own authority.
- **Every other branch and every tag of the canonical repository:** administrator-only, so a lane buys nothing beyond merging into `main` inside its folder.

## 4. Who Is On A Team

- **The Unix group is the roster.** `getent group jwst-benchmark` and `getent group jwst-autonomous` name the lane members; the forge teams `jwst-inspect/benchmark-mergers` and `jwst-inspect/autonomous-mergers` mirror them and are reconciled by the administrator's sync, never edited by hand. A group change is applied by rerunning the sync; the gateway refreshes its view of the groups within five minutes or at a restart.
- **Sponsor committee accounts are not team members.** On 2026-09-19 the administrator removed `agraham` and `mabourizk`, NVIDIA sponsor committee members, from the three team groups; they keep project sign-in and read access and hold no lane.
- **Service accounts** below the roster uid floor are never lane members.

## 5. How It Is Enforced

- **Gateway:** every merge request, from the browser and from the API, is classified before the forge sees it; the route match is case-insensitive and decoded; the actor is the signed-in member or the token owner; every decision is written to the chained audit journal.
- **Forge:** the `main` protection lists the administrator and the two lane teams as the only mergers, requires the gate status, and blocks outdated branches, official rejections, and open administrator review requests; a catch-all rule keeps every other branch and every tag administrator-only.
- **Pre-receive gate:** the root-owned hook re-checks the same confinement when the merge lands and refuses a non-administrator push to `main` that reaches outside a lane the pusher's group owns, so a misconfigured gateway could not widen a lane.

## 6. Evidence

- **Group 2:** request #34 (mixed paths) refused for a lane member with the 32 outside paths listed; request #35 (`benchmark/docs/governance/gittemu.md`) merged by a lane member with no reviews and published to `/data/groups/benchmark` (merge commit `29454d07bf7a73abe4caa9ea2868c63da655f3de`); Group 2's own request #33 merged by its author through the lane on 2026-09-19.
- **Group 3:** request #38 (`autonomous/docs/governance/gittemu.md`) refused for an account holding only the benchmark lane, then merged by the same account once in `jwst-autonomous`, with no reviews, and published to `/data/groups/autonomous` (merge commit `b9a47ca1b69e245241b1ec9ca8d53f729d3d574e`).
- **Team pages:** `benchmark/docs/governance/gittemu.md` and `autonomous/docs/governance/gittemu.md` in the canonical repository, published at each team's `source/docs/governance/gittemu.md`.
- **Journal:** `merge_lane_allowed`, `merge_lane_refused`, and `merge_lane_policy` events in the Git Temu audit journal, readable by the administrator.
