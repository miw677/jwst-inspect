# Weeks 1 To 6 Acceptance Matrix

- **Chain of record:** job 3975, all six weeks green in one allocation, finished 2026-09-04T05:50:47Z
- **Compared against:** job 3523, the chain the previous documents cited
- **Matrix:** `weeks1_6_acceptance_matrix.csv`, 39 rows, one per criterion
- **Built by:** `python src/programs/acceptance_matrix.py --job 3975 --compare-job 3523`

## Contents

- [1. Result](#1-result)
- [2. What Moved](#2-what-moved)
- [3. Numbers The Previous Documents Got Wrong](#3-numbers-the-previous-documents-got-wrong)
- [4. Four Open Questions, Settled](#4-four-open-questions-settled)
- [5. Two Run Ids Per Week](#5-two-run-ids-per-week)

## 1. Result

39 of 39 criteria PASS, zero FAIL, zero BLOCKED, and every row carries the absolute path of the artifact its measured value came from. No ratified floor in `plans/bar_policy.json` was moved in the looser direction; the policy is read at parameter resolution time in every week, so a weakened bar would have failed the week before any work ran.

Week runtimes were 208 s, 72 s, 989 s, 456 s, 2,020 s and 567 s, totalling 4,312 s of scheduler-measured work against 3,540 s for the compared chain. The difference is contention, not scope: a second team's generation job shared the card for part of the window.

## 2. What Moved

Only four of the 39 rows changed value at all, and none changed verdict. Three of the four are measurement noise reproducing the same result, which is the outcome that makes the chain citable.

- **W2-05 render throughput** improved to a 0.034 s median per frame at a 5,688 MiB peak, from 0.081 s and 6,896 MiB.
- **W3-03 noise floor** measured 0.005575, 0.003034 and 0.000782 at the 64, 256 and 1024 sample rungs, against 0.005545, 0.003014 and 0.000766. That is agreement to within half a percent on a Monte Carlo convergence residual.
- **W5-03 working level of detail** decided `lod_r0100` again at 284,016 faces on the 64 sample rung, with an image delta of 0.004304 against 0.005109.
- **W6-04 glare ratio** measured 1.5034540 against 1.5034020.

## 3. Numbers The Previous Documents Got Wrong

Three figures quoted in `group1_weeks1_6_findings.md` did not come from the chain that document says it cites. The fresh chain settles each one, and the document is corrected against these values rather than against the earlier ones.

- **The resolution rung is 64, not 256.** Both chains measure `resolution_rung_spp=64` in `reports/sweep_gate.json` and decide DP-G1-A on the 64 rung. The 256 figure came from a standalone run outside either chain.
- **The noise floor is 0.005575, 0.003034 and 0.000782,** not 0.00770, 0.00417 and 0.00108. The larger set came from the same outside run.
- **The render throughput baseline is 0.034 s per frame at a 5,688 MiB peak,** not 0.024 s at 9,647 MiB. Neither chain has ever measured the quoted pair.

## 4. Four Open Questions, Settled

**The glare margin is thin and should be watched.** Measured 1.503454 against an expected 0.864445 is a ratio of 1.739213, which is 0.7984 stops against a 1.0 stop tolerance, so the check passes on 79.8 percent of its allowance. The tolerance itself is not in `bar_policy.json`; it appears only in the annotated revision 3 status marks. Ratifying it, and tightening it once the metric is understood, is v2 work.

**The collider proxy error is unbounded by name but sits inside a ratified scale.** The collider-to-render-surface chamfer measures 0.044822 m. No floor names it, which is the finding. It is 17.9 percent of `PHYSICS_LOD_FIDELITY_TOL_FLOOR_M`, the ratified 0.25 m smallest absolute per-class limit, so the measurement is comfortably inside the only ratified quantity at its scale. A named ceiling is proposed for v2 rather than added now, because adding a floor to `bar_policy.json` without a knob in `config/bar_floor_map.yaml` checks nothing, and adding the knob would change week code that this chain has already certified.

**The observatory height reference is not comparable and stays recorded as such.** The model measures 12.033 m deployed against a published 8.0 m stowed figure. All six landmarks score `within_tolerance=True` because each is judged against its own measured expectation with the published gap reported alongside, per decision D-066. Replacing the reference with a deployed-state figure changes week 5's scale validation, so it is a v2 correction rather than a post-certification edit.

**The sunshield shortfall is a real limit of the source geometry.** 19.671 m measured against 21.197 m published, about 7 percent short. It is not a pipeline defect and it is not fixable by re-running; it needs better source geometry. It ships stated in the release notes as a known gap.

## 5. Two Run Ids Per Week

Worth knowing before reading a provenance line. The chain runs each week twice: once as a script, which is the row written to `runs/ledger.csv`, and again when the notebook is rebuilt and executed for the member-facing export. Both executions are full runs that write their own run directory, score their own criteria and repeat their own side effects, including publication.

The consequence is that the ledgered run and the run named inside a published artifact differ by one step for the same week. For week 6 the ledger holds `20260904T053148Z_week_06_full` while the release names `20260904T054118Z_week_06_full`. Both scored 7 of 7 PASS with the gate green on all eight dimensions, so the release traces to a fully green run either way. This matrix scores the ledgered runs, because the ledger is the chain of record.
