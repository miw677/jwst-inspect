# Git Temu

Git Temu is the project's source forge. It runs only on the workstation, holds the one canonical JWST-Inspect monorepo and one personal fork per member, and gives you pull requests, diffs, comments, approvals, protected branches, and commit statuses. There is no GitLab, no GitHub, and no password: the Linux account you are already logged in as is your identity.

This replaces the GitLab forks, the deploy keys, and the representative-merges-the-fork routine. Read this once; the daily loop is four commands.

## Contents

- [1. What Changed](#1-what-changed)
- [2. Getting In](#2-getting-in)
- [3. First-Time Setup](#3-first-time-setup)
- [4. The Daily Loop](#4-the-daily-loop)
- [5. Pull Requests, Review, And Gates](#5-pull-requests-review-and-gates)
- [6. Where Code Becomes Live](#6-where-code-becomes-live)
- [7. Runs, Records, And What Git Does Not Carry](#7-runs-records-and-what-git-does-not-carry)
- [8. Agents](#8-agents)
- [9. What Is Refused, And Why](#9-what-is-refused-and-why)
- [10. Troubleshooting](#10-troubleshooting)
- [11. Reference](#11-reference)

## 1. What Changed

- **Before:** one GitLab monorepo with one fork per team, five shared login seats, a deploy key in every home, and a representative who merged the fork and opened merge requests upstream.
- **Now:** one local forge. Every member has a personal fork under their own account. You push topic branches to your fork and open a pull request straight to canonical `main`. The gate check must be green, the request is merged by whoever its merge lane allows (the administrator for most of the tree, the team itself for the subtree it owns; section 5), and the publisher writes a read-only source generation that your team's `source` link points at.
- **Identity:** no accounts to create and nothing to remember. `git-temu` proves who you are from the account running it and signs your browser in. Git pushes use a token minted for your account the same way.
- **Shared trees:** a team with a published package reads it at its own group root, materialized read-only from canonical `main`. You never edit it, you never run from it, and it changes only when something merges.

## 2. Getting In

- **Desktop:** double-click the **Git Temu** icon on your Desktop. It signs you in and opens the site in your browser.
- **Terminal on the workstation:** run `git-temu`. It prints a one-time link and opens it when a desktop is present.
- **VS Code, Cursor, or JetBrains over SSH:** run `git-temu` in the IDE terminal. It opens a loopback sign-in link through the editor's SSH tunnel and signs you in. If a tailnet tab times out, Ctrl+click the printed `http://127.0.0.1:3970` line. The tailnet name and numeric address also work now that port 3970 is open on the tailnet.
- **Plain SSH:** run `git-temu` and paste either printed link into the browser on your laptop. The link is single use and expires in a few minutes; your browser session then lasts thirty days.
- **Address:** `http://jwst-ws.tail95855c.ts.net:3970` over the private network. Nothing is exposed to the internet.
- **Your home page:** signing in lands on your own dashboard. Open pull requests are split by who has to act. **Needs Your Action** holds your own requests, the ones where the next step is yours (a review requested from you, or a request you merge that is ready), and the rest of your scope with the person the next step belongs to; your scope is your team's merge lane, or your team package when your team has no lane. Drafts (a `WIP:` title) never count as needing action: yours and those in your scope sit in a separate **Drafts** card until the author takes `WIP:` out. **Other Groups** lists every other open request by group, for visibility only, each naming who merges it and who acts next. The page refreshes itself every few seconds while it is open (the pill beside your name shows when it last updated, and new or changed rows flash green), pauses while the tab is hidden, and catches up as soon as you return. Below that sit your fork and daily loop, your recent activity, the repositories you can reach, and the published source generations. The left sidebar reaches Projects, Groups, Pull Requests, Issues, Milestones, Notifications, and Temu Jensen from every page.
- **Sidebar and side panel:** on a wide screen, drag the sidebar's right edge to resize it (double-click the edge to reset, or use the arrow keys on it), or press the panel button at its top right to fold it down to a slim rail that keeps a Temu Jensen button; dragging the edge to the far left folds it too. On a phone or narrow window the sidebar sits on top and starts folded to one line; press **Menu** to open it. On a pull request or issue, **Hide side panel** above the conversation removes the reviewers, labels, and milestone column so the conversation uses the full width. Your browser remembers each choice on every page.

## 3. First-Time Setup

Run these once on the workstation.

```
git-temu login
git-temu clone
```

- `git-temu login` mints a repository token bound to your account and configures git to use it. No password is involved; the helper checks which account is calling it.
- `git-temu clone` clones your personal fork into `~/jwst_inspect` and adds a `canonical` remote for `jwst-inspect/jwst_inspect`. If you already have a `~/jwst_inspect` from the GitLab era, move it aside first; that history is preserved inside the canonical repository under `import/<team>/...` and you do not need the old clone.

Git identity stays yours: set `git config --global user.name` and `user.email` if you have not.

## 4. The Daily Loop

```
cd ~/jwst_inspect
git fetch canonical
git checkout -b <you>/<topic> canonical/main
```

Work and test in your clone. Run in your private scratch, or, in Groups 2 and 3, in your team's run folder `/data/groups/<team>/runs/` when teammates should be able to open and continue the run without a push. Commit with short plain titles. Then:

```
git push origin <you>/<topic>
git-temu pr
```

`git-temu pr` opens the compare page for your branch against canonical `main`. Fill in the request body with the study, experiment, attempt, and evidence paths it belongs to (see section 7), and ask a teammate to review.

Start the title with the task card the work serves, such as `G1-21 Mission contract draft` (`WIP: G1-21 ...` while it is a draft; keep `WIP:` first), taking the ID from your group's section of `project_alignment.md`, and link the card in the description as `http://jwst-ws:3970/gittemu/task/G1-21`. Name each card when a request serves several, and say so when it serves none. A missing ID never blocks a request.

Useful while working:

- `git-temu status` shows your account, fork, current branch, and the pull request list.
- `git-temu` at any time reopens the site signed in.

### Sharing a branch with a teammate

In Groups 2 and 3 every member has write on every teammate's personal fork, so two people commit to the same branch with nothing to grant and no second fork. Add the teammate's fork as a remote, fetch it, check the branch out, and push back to it:

```
git remote add <teammate> http://127.0.0.1:3970/<teammate>/jwst_inspect.git
git fetch <teammate>
git checkout -b <branch> <teammate>/<branch>
git push <teammate> <branch>
```

- **Access follows the roster:** a fork is shared with the rest of its owner's team within two minutes of `git-temu clone` creating it, and someone who leaves the team loses it on the same cadence. The grants appear under the fork's Settings, Collaborators; they are kept in step with the roster, so ask the administrator rather than removing a teammate there.
- **"Repository not found" on fetch:** the teammate has not created their fork yet (they run `git-temu clone` once), the fork is younger than two minutes, or the account is not on your team.
- **Use a team fork for whole-team work:** fork the canonical repository once into your team organization (`benchmark` or `autonomous`) and everyone on the team has write on every branch of it through the team's `members` group. Add it as a remote (`git remote add team http://127.0.0.1:3970/<team>/jwst_inspect.git`) and push topic branches there.
- **Who merges:** either of you can open the request, and in a team lane the author or any teammate merges it once the gate is green, with no separate approval (section 5).

`git-temu pr` follows the branch: it reads the remote you pushed to and opens the compare from that fork, whether it is your own, a teammate's, or the team fork, and tells you when the fork is not yours. A branch that was never pushed falls back to your own account. You can always open the compare page directly instead:

```
http://jwst-ws.tail95855c.ts.net:3970/jwst-inspect/jwst_inspect/compare/main...<fork owner>:<branch>
```

Everything after that is unchanged: the gate runs on the prospective merge, the merge lane is decided by who merges and which paths changed, and the head branch's fork makes no difference to either.

Group 1 (Digital Twin) is the exception by owner direction: its forks are not shared automatically, its members neither search for teammates nor appear in another group's search, and the `digital_twin` organization does not allow members to create repositories, so branch sharing on that package is arranged with the administrator.

## 5. Pull Requests, Review, And Gates

Every request to canonical `main` goes through three things, and all three are visible on the request page.

- **Review and merge lanes:** who may press Merge depends on the paths the request changes. A request whose every changed path is under `benchmark/` is in the benchmark lane, and one confined to `autonomous/` is in the autonomous lane: any member of the owning team's Unix group (`jwst-benchmark`, `jwst-autonomous`), the author included, merges it once the gate is green, with no separate approval. The forge refuses the literal self-approve click for everyone, so in a lane the merge itself is the team's approval and a teammate's Approve or Request changes is advisory. Every other request, anything touching `digital_twin/`, the repository root, `docs/`, `assets/`, `data/`, a path outside your lane, or both lanes at once, is reviewed and merged by the administrator (`apmc5`); a request that mixes lane paths with other paths waits for the administrator or gets split. Pushing a new commit dismisses earlier approvals, so approve the commit you actually read.
- **Merge when checks succeed:** not available in a team lane, because the lane check runs at the moment of the merge and a scheduled merge would land later without it. Merge once the gate is green.
- **Gate check:** `gitemu-ci/gates` runs on the *prospective merge* of your branch, under Slurm on the CPU lane, as a credential-free CI account. It runs the frozen-path check, the layout and hygiene tests, and a compile pass. The status is bound to your exact head commit; a new push gets a new run.
- **Pre-receive gate:** when the merge lands, a root-owned hook re-checks the tree and refuses generated content, unknown top-level package folders, and any change to the frozen historical paths (executed-notebook proof sets are committable per the executed-notebook proof rule). It refuses administrators too.

Direct pushes to `main`, and to every other branch of the canonical repository, are rejected by the forge for everyone but the administrator. A lane merge that reaches outside its lane is refused by the gateway before the forge sees it, and again by the root-owned pre-receive gate when the merge would land.

## 6. Where Code Becomes Live

Accepting a merge publishes it: within seconds the publisher takes the merged commit, writes it as a new immutable generation in service storage with a full `SOURCE_MANIFEST.csv`, and materializes every team subtree the merge changed as real read-only directories at the group root. Your home page shows each group root as current with main or publish pending:

```
/data/groups/digital_twin/    the published Digital Twin source, front and center
```

`SOURCE_GENERATION.json` at that root names the commit and manifest digest the tree reflects. Digital Twin materializes at its root; benchmark and autonomous keep their own root layout and read the published package through the read-only `/data/groups/<team>/source` entrance instead. Group records (`records/`, `agent_logs/`, `decisions.md`) sit beside the source and are never touched by the publisher. Nothing of any group's source lives under `/data/shared`; that tree carries only cross-group artifacts such as `/data/shared/assets`. Nobody edits a generation in place; the next merge produces the next generation and the previous ones stay in service storage for history.

### Team spaces

Every team also has its own private organization on the forge, named after the team. Members create repositories there with whatever layout the team wants, invisible to the other teams; the sidebar's Projects and Groups pages show yours. Git Temu is optional for team-internal work. The canonical monorepo and its review gates exist for what crosses team boundaries.

## 7. Runs, Records, And What Git Does Not Carry

- **Git carries** methods, authored configuration, small contracts, analysis recipes, protocols, documentation, and generated navigation indexes.
- **Git never carries** run outputs, executed notebooks with payloads, caches, checkpoints, datasets, renders, or secrets. The gate refuses them.
- **Runs** happen in a unique attempt root under an allowed run root: your private `/data/scratch/<you>/`, or, in Groups 2 and 3, the team run folder `/data/groups/<team>/runs/`, which every teammate can read and write, so a run there is visible and can be continued without pushing anything. The Benchmark launchers read the allowed roots from `BENCHMARK_RUN_ROOTS` and refuse published source, `records/`, and `/data/shared`. The Digital Twin package ships `tools/allocate_attempt.py`, which allocates the root (private scratch by default, any other with `--executions-root`), records the protocol and inputs, and refuses to write into shared source, retained records, releases, or the historical tree; the Digital Twin group root, its `runs/` included, is the read-only published copy.
- **Records** are durable evidence outside Git: `/data/groups/<team>/records/`. Terminal attempts are sealed there with a manifest; milestone closures are never edited, only extended by addenda.
- **Requests cite records.** A pull request body names its study, experiment, attempt, and evidence paths under `records/`, never a working run path under scratch or `runs/`, because those can still change.
- **Cross-group deliverables** (datasets, interface artifacts, anything another team consumes) publish to `/data/shared/assets/<group>/<name>/` only through `jwst-asset-publish request --group <team> --source <path> --name <asset>`; the administrator verifies the manifest and approves or refuses. Every publication lands root-owned and read-only with `PUBLICATION_MANIFEST.csv` and a `PUBLICATION.json` sidecar.

## 8. Agents

Temu Jensen is built into the forge. Open it from the sidebar on any page: it signs in as you, already knows how Git Temu works, your fork and clone state, your open requests and their gate states, and the canonical repository layout, so you never have to explain the setup. It can inspect diffs, read and add review comments, check gates, open and update your own draft pull requests, and run git work in your clone at your own privilege. It cannot approve, merge, or publish; the forge refuses those for agent credentials and a human does them on the request page.

The same restricted surface is available from the terminal as `gittemu-agent` (run `gittemu-agent --help`).

Coding agents follow the same path as people, with two additions.

- **Preflight:** `jwst-agent-context --require-mutable` before an agent changes anything. It refuses shared source, retained records, releases, and the historical M2 tree, and it reports the topic branch and base commit the agent is on.
- **Log receipt:** every mutating agent session keeps one `jwst-agent-log`. After the log is closed, `jwst-gittemu-receipt --log <path> --request <number> --commit <head>` copies the verified log into custodian-owned request evidence and writes an audit receipt. Agents may create and update draft requests and read CI state; they cannot approve, merge, change access policy, or publish.

## 9. What Is Refused, And Why

- **Direct push to `main` or `import/**`:** history moves only through review.
- **Self approval, and a merge without review outside a team lane:** the forge refuses the self-approve click for everyone. Outside a lane the administrator's review is the control; inside a team lane the team's own merge is, and it is confined to the team's folder (`benchmark/`, `autonomous/`) by the gateway and the pre-receive gate.
- **Generated content in a commit:** bytecode, logs, caches, and executed notebooks are outputs, not source.
- **Frozen path drift:** Weeks 1 to 6 are a sealed record; changing them needs an administrator review and a decision entry, not a quiet edit.
- **Writes under the published group root, `records`, or a published release:** those are published copies, not workspaces. The file modes refuse the write and the allocator refuses the path.
- **Talking to the forge port directly:** only the gateway, the CI account, and the publisher may. Browsers use the gateway; git uses the token the gateway path gives you.

## 10. Troubleshooting

- **"Link expired or already used":** run `git-temu` again; links are single use.
- **The IDE printed a link but nothing opened:** Ctrl+click the printed link, or paste the numeric-address line into your laptop browser. Tailscale must be signed in on that laptop. Then tell the administrator if `jwst-browser` did not say it opened the editor's local browser.
- **`git-temu` says the gateway is down:** `systemctl is-active jwst-gittemu-gateway`; tell the administrator if it is not active.
- **Git asks for a username:** run `git-temu login` again; it rewrites your token and the credential helper.
- **A teammate's fork says "Repository not found":** they have not run `git-temu clone` yet, or the fork is under two minutes old; Groups 2 and 3 get teammates' forks automatically (section 4), Group 1 arranges sharing with the administrator. Do not fork their fork.
- **Your old clone shows eleven modified `.usda` files:** that is the GitLab-era LFS filter, not a real change. Use a fresh `git-temu clone`.
- **Merge button disabled:** look at the checks list on the request; either the gate is red, an approval was dismissed by a new push, or your branch is behind `main`.
- **Merge refused by the merge-lane policy:** the page lists the paths outside your team's lane. Split the request so the lane part rides on its own, or ask the administrator to merge the whole. `gittemu-agent lane <n>` shows the same verdict from a terminal.
- **Pre-receive refused a merge you expected to pass:** the message names the offending path; frozen-path changes need an administrator request.

## 11. Reference

- **Site:** `http://jwst-ws.tail95855c.ts.net:3970` (loopback `http://127.0.0.1:3970` on the workstation).
- **Commands:** `git-temu`, `git-temu login`, `git-temu clone`, `git-temu status`, `git-temu pr`, `gittemu-agent`, `jwst-asset-publish`, `jwst-gittemu-receipt`, `jwst-agent-context`.
- **Canonical repository:** `jwst-inspect/jwst_inspect`; your fork: `<you>/jwst_inspect`.
- **Team entrances:** the team's own group root, for example `/data/groups/digital_twin`; benchmark and autonomous read the published package at `/data/groups/<team>/source`.
- **Team organizations:** private per-team repo space on the forge (`digital_twin`, `benchmark`, `autonomous`); any layout, team-visible only.
- **Team package rules:** `CONTRIBUTING.md` and `docs/governance/gittemu.md` inside each team package.
- **Merge lanes:** `benchmark/` is merged by the `jwst-benchmark` team itself and `autonomous/` by the `jwst-autonomous` team itself; everything else by the administrator. Policy record: `/data/shared/docs/gittemu_merge_lanes.md`; team pages: `benchmark/docs/governance/gittemu.md` and `autonomous/docs/governance/gittemu.md`, published at each team's `source/docs/governance/gittemu.md`.
- **Administrator notes:** `/data/shared/admin/gittemu/README.md`.
