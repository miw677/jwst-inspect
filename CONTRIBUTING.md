# Contributing

One main project, one fork per team. The main project is
`gitlab.com/nvidia-harvard/jwst_inspect`; your team works in its fork
(`jwst_inspect-digital_twin`, `jwst_inspect-benchmark`, `jwst_inspect-autonomous`).
Full guide with commands: [docs/gitlab_workflow.md](docs/gitlab_workflow.md).

Who does what:

- Members push and pull on their own team's fork (per-person deploy key, no
  GitLab account needed; `ssh -T` greets deploy keys with the admin's name -
  normal, your commits still carry your own git identity): branch from the
  fork's `main`, commit, push `<username>/<topic>`, ask the representative
  for review. Members edit only their own team's tree (`<team>/src`,
  `<team>/sbatch`, `<team>/interface`).
- The representative (one GitLab seat per team, SSH via a personal key on the
  own gitlab.com account - see the guide's one-time setup) reviews and merges
  member branches into the fork's `main`, opens the merge request from the
  fork to the main project (weekly, and on every interface change), and syncs
  the fork from the main project after every upstream merge.
- The admin reviews and merges main-project merge requests and owns the shared
  root: `README.md`, `data/`, `docs/`, `assets/`, `bin/`, seats, deploy keys,
  and the size budget.

Hard rules:

- Every pull request, from every member and every agent, states its `## Findings` (what the work established, with numbers and `records/` paths), its `## Impact` (what the work changed for the project) and its `## Conclusion` (the definite outcome and takeaway) in its description. Git Temu refuses to open, save, or merge a ready request without all three, and `gitemu-ci/findings` must be green on `main`. A draft (a `WIP:` or `[WIP]` title) may be opened and edited without them, but WIP cannot come off until all three are there. An inconclusive result is not ready for a pull request. The new-request form starts from `.forgejo/pull_request_template.md`.
- Findings are results, not tallies. They report measurements on the research object against the task card's **Acceptance** line, or **Completion** on an X card (the quantity and unit, the comparison, the spread across seeds or interval, the margin to the bar) and what was observed, failures included. Counts of tests, files, code cells, checks or pages, test summaries, and tallies such as "16 of 16 executed" or "green 5/5" are refused in Findings and the Conclusion; they go, with their logs, under an optional `## Verification` section, which never counts as a result. A ratio is a finding only when its denominator is the protocol's own population (seeds, held-out views, defects, episodes), with an interval when that population is small.
- Impact is improvement, growth and value. The improvement is measured against a named, matched baseline (`main`, the previous version, the scripted policy, an earlier run under the same seeds and data) in the quantity and unit that changed, with its spread; the growth is what the project can do now that it could not before (a capability, a dataset, a model, a task-card criterion met, a hand-off unblocked); the value is why that matters to the project, in plain words. Git Temu refuses an Impact with no sentence that puts a measured value beside what it is compared with, or with too little explanation in words. A measured null or negative result is a real impact; an adjective without its number and baseline, or effort such as hours, lines changed or jobs run, is not.
- The main project's `main` moves only by merge request; a fork's `main` moves
  only by its representative or the admin; members push topic branches only.
- No secrets, caches, run outputs, containers, checkpoints, or generated
  datasets in git; `.gitignore` covers the known offenders. Big artifacts have
  homes on the workstation (`/data/shared/{assets,datasets,checkpoints}`).
- Binaries go through Git LFS (`.gitattributes`); anything over 100 MB or any
  new dataset goes through the admin first (the project has a hard 10 GiB
  free-tier cap).
