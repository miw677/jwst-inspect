# JWST Replay Drill Protocol V1

Task card G1-19 asks us to prove that the expanded pipeline rebuilds a target through declared inputs and configuration. This protocol fixes how the JWST drill is run and judged before it is run: a member who did not publish the release follows the release's own reproduction record and compares what comes out with what was published.

## Contents

- [1. Question](#1-question)
- [2. Conditions](#2-conditions)
- [3. Metrics](#3-metrics)
- [4. Acceptance](#4-acceptance)
- [5. Known Before The Run](#5-known-before-the-run)
- [6. Evidence](#6-evidence)
- [7. Revisions](#7-revisions)

## 1. Question

Can a member account, from a clean checkout at the commit the published JWST scene's `REPRODUCE.json` names, rebuild that scene with the command the record gives, and is the result the published package?

## 2. Conditions

- **Release under drill:** the current published `jwst_inspect_scene` version, read by its pinned version path; its `REPRODUCE.json` supplies the commit, the entry point, the environment and the pinned inputs.
- **Account and checkout:** a member account that did not publish the release, in a worktree of its own clone at the recorded commit with a clean state; outputs go to an attempt root allocated in that account's private scratch.
- **Command:** the recorded entry point, unchanged. Anything that has to be added for it to run (an environment variable, a larger grant, a knob) is a defect and is recorded as one with the reason; the drill does not edit the checked-out source.
- **Raw inputs:** the chain starts from the staged raw corpus. The NASA-delivered conversion is a documented input and is named as one; the drill does not describe it as a reconstruction stage.
- **Mode and scale:** full mode at the release's own views, resolution and sample counts. A test-mode pass may precede it to find faults cheaply and never stands in for it.
- **Allocation:** a batch job with a measured plan sized from the chain's own ledger and a fresh single-worker measurement; no interactive job is started while another account's target build is running.
- **Look-dev approval:** the release gate stages a package only on a look-dev run its owner approved by id. A member's rebuild writes a new look-dev run, so GATE-08 and GATE-09 are reported as not measured for the rebuild, and the gate's unstaged package is the one compared; the drill does not work around the approval.
- **Copy judged:** the comparison and the private-path check read the sealed copy of the attempt. Sealing rewrites the attempt root to its record path and the checkout to the published package, as it did for the publisher's own pre-staging package; what the unsealed package named is listed beside it.

## 3. Metrics

- **Stage ledger:** each stage's exit code, elapsed time and green verdict from the chain's ledger, beside the same stages of the publisher's run of record.
- **File comparison:** `tools/compare_rebuilt_package.py` against the published manifest: per file identical, differing or missing, by kind (deterministic, run-bearing record, rendered buffer, publisher staging record), with the differing lines of a text file, and a text layer whose every differing line sets a declared provenance attribute (`DT_REPLAY_PROVENANCE_KEYS`) reported as a provenance difference.
- **Release checks on the rebuild:** the eight-dimension acceptance report and the named checks, on the staged version where the gate stages one and otherwise on the package with that stated.
- **Rendered buffers:** the frozen render regression check where a golden set for the release exists, run on the rebuild's validation renders against the published validation renders at the golden set's per-view thresholds, with the published renders against the golden frames reported beside it as the control; where none exists the buffers are counted as differing or identical and not judged.
- **Defects:** every departure from the recorded command, every stage that is not green and every file that is missing or differs deterministically, each with its cause where found.

## 4. Acceptance

- **Runs as recorded:** the entry point runs to the end of the chain from the recorded commit, and every addition it needed is in the defect list.
- **No private path or manual repair:** nothing in the rebuilt package names a home or scratch folder, and no output was edited by hand.
- **Reproduced:** no manifest file is missing apart from the publisher's staging records, and no deterministic file differs. A text layer whose only differing lines set the declared provenance attributes, `physics:massBudgetPath` (the commit pin staging writes) and `physics:sourceScene` (the building attempt's own input scene), is reported as a provenance difference with its lines and does not count against reproduction.
- **Checks agree:** the acceptance report and the named checks give the rebuild the verdicts the published release has, or the difference is explained.
- **Claim kept narrow:** the result is a same-workstation reproduction by a second account. It is not a second-machine reproduction and is not described as one.

## 5. Known Before The Run

- **Controls:** the published v2 against itself reproduces with 456 of 456 files identical. The publisher's sealed pre-staging package (attempt `26d016`) and the GATE-09 rebuild at main with the text subtree overlay (attempt `b9880e`) both reproduce v2 under section 4, each differing deterministically only on `layers/physics_v1.usda`'s provenance lines (one and two lines). The first GATE-09 rebuild (attempt `7feefc`, crate overlay) does not: its root names `component_subtrees.usdc` and `component_subtrees.usda` is missing (sealed snapshot `snapshots_20261011/g1_19_comparison_controls_v2`).
- **Defects of the recorded entry point:** the test-mode fault-finding pass at the recorded commit (job 12980, attempt `target_build_v1__20261010T104316Z__sbaral__36449a`) needed six slices where the launcher requests four, for look-dev's two capture owners, and an exported `PLAYWRIGHT_BROWSERS_PATH`; its release gate stage was stopped by the three-hour interactive limit, so the gate is not yet exercised at that commit.
- **Clean clone:** the 378 Git LFS objects a clean clone could not fetch were restored to the canonical store on October 11 (D-apmc5-605); the drill's checkout records whether any file is still an LFS pointer.

## 6. Evidence

The attempt with its ledger, logs, comparison tables and reports is sealed under `records/runs/reuse_reproduction/`, the executed notebooks of the chain are collected as proof sets, and the defect list and stage timings are written as a finding for the reviewer of the card.

## 7. Revisions

- **V1:** first version, written before any run of the drill.
- **V1.1:** October 11, still before any run. The review dispositions of D-apmc5-586 (keep the recorded commit, report GATE-08 and GATE-09 as not measured without an approved look-dev run, count rendered buffers without judging them) are written into the conditions; the copy judged is named; the provenance rule names `physics:sourceScene` beside the commit pin, because the controls show every rebuild's physics layer names its own attempt, and the rule is a declared knob of the comparison tool rather than prose; section 5 records what the controls and the test-mode pass found.
- **V1.2:** October 21, written after the JWST drill (request 200) and the Roman drill (request 231) had run, and changing no verdict either reports. The rendered-buffer metric names its reference: the published validation renders of v2 fail 13 of 36 views and those of Roman v4 2 of 36 against their own golden frames, which were captured in other jobs, so validation renders are judged against the published renders at the golden set's thresholds and the golden frames serve as the control. Both findings report both comparisons (D-apmc5-637).
