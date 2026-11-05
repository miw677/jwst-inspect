# G1-18 Render Regression Suite Status

- **For:** Arthur Perotti (`apmc5`), delivery owner, and Seema Kavatkar, reviewer of the card.
- **From:** our team (Digital Twin), task card [G1-18](http://jwst-ws:3970/gittemu/task/G1-18), owner Sarthak Baral.
- **As of:** canonical main `08cfb901`, read on October 9, 2026. A read-through of committed and published artifacts, with one short run on October 10: the frozen check as the handoff recipe gives it, on the golden set and on JWST v2's shipped renders (section 9).

## Contents

- [1. Summary](#1-summary)
- [2. What The Card Asks](#2-what-the-card-asks)
- [3. What Is Delivered](#3-what-is-delivered)
- [4. Where The Suite Is Used](#4-where-the-suite-is-used)
- [5. What Is Missing](#5-what-is-missing)
- [6. Records That Have Drifted](#6-records-that-have-drifted)
- [7. History And Ownership](#7-history-and-ownership)
- [8. Choices For The Owner](#8-choices-for-the-owner)
- [9. The Frozen Check On JWST v2](#9-the-frozen-check-on-jwst-v2)
- [10. Evidence](#10-evidence)

## 1. Summary

The suite the card describes exists, is published and works as designed on the release it was built for: the twelve `mirror_specular` views of JWST v1.1. It has not followed the releases. Applied to JWST v2's own shipped renders it calls every view a regression, and it cannot say why, because those renders differ from the golden set in exposure as well as in scene. No golden set exists for JWST v2 or Roman v3, the release gate does not call the check, and the mission extension due October 9 has not been started. The weekly status of October 8 lists "wire it in by Oct 9" under our name; that wiring was attempted in request 107 and closed, and nothing has replaced it.

## 2. What The Card Asks

- **Deliverables:** golden sets, threshold configuration, comparison notebook, sensitivity fixtures, expected-change annotations and dtkit integration.
- **Acceptance:** unchanged repetitions pass the preregistered noise envelope; required perturbations are detected; missing buffers and semantic drift fail; accepted intentional changes identify the expected region and reason; thresholds are chosen before inspecting final evaluation outcomes.
- **Dates:** design freeze September 18, first implementation September 25, mission extension October 9, paired rendering evidence to Justin Wei October 16, locked references with G1-13 on November 6.

## 3. What Is Delivered

- **Golden set:** `render_regression_golden` v2, published September 25, the golden and repeat renders of the design run of record (job 7135) for twelve views of JWST v1.1 under `mirror_specular`.
- **Thresholds:** `config/regression/golden_thresholds_v2.json`, frozen from the repeat floor of that run with a detection ratio of 3, before any perturbation was read; per-view thresholds and tile localization were added to the code on September 27 and 28.
- **Comparison notebook and code:** `golden_set_design` (proof set `docs/notebooks/golden_set_design_full_3e2b03`, acceptance 9 of 9 as the evidence index records it), `src/dtlib/regression.py` and `src/programs/regression_check.py`.
- **Sensitivity fixtures:** `render_regression_suite_validation` v2 (job 7142), eight cases, all as designed: the golden set and a repeat pass; an annotated tilt and an annotated roughness change are accepted; an unannotated tilt, a sun change, a label drift and a missing buffer fail.
- **Expected-change annotations:** `expected_changes_v1.yaml`, by semantic class or prim path, with label drift left unannotated on purpose.
- **Handoff:** `docs/handoffs/render_regression_suite/README.md`, the recipe given to Swapnil Daingade and Seema Kavatkar on September 25, merged with request 66.

## 4. Where The Suite Is Used

- **Not in the release gate.** `notebooks/experiments/reuse_reproduction/release_gate_v1.py`, `src/programs/acceptance_report.py` and `src/programs/acceptance_matrix.py` contain no call to `regression_check` and no import of `dtlib.regression`. The gate's nine criteria include glare consistency against a certified baseline (GATE-06), which is a different instrument.
- **In one experiment as a cross-check.** `prefix_regate_v1` (request 152, OI-02) applies the frozen check and thresholds to the pre-fix packages and, drift-free, inside its own run.
- **As a metric library.** `dtlib.lanemetrics`, `raster_tradeoff_v1` and `lane_fixtures_v1` reuse the suite's luma, tile and embedding measures for the G1-27 lane comparisons.

## 5. What Is Missing

- **Golden sets for the current releases.** The only published golden set is of JWST v1.1. JWST v2 and Roman v3 are the current releases and have none, so the suite cannot judge a change to either. A golden set rendered for a JWST v1.3 candidate is sealed under `records/runs/render_fidelity_regression/` (attempt `2cee08`, D-apmc5-186); no v1.3 scene or golden set was published.
- **The mission extension, due October 9.** Nothing on main renders or thresholds mission scenes, mission lighting or the damaged scenes for regression.
- **Gate integration.** The card's "dtkit integration" has no counterpart on main: the gate does not run or read a regression verdict, so an unintended appearance change between releases is caught only if someone runs the handoff recipe by hand.
- **Locked references for G1-13, due November 6.** These depend on golden sets of the final scene, which do not exist yet.
- **Other presets.** The thresholds were designed for `mirror_specular` only.

## 6. Records That Have Drifted

- **The handoff recipe cites retired paths.** It names `render_regression_golden_v2` and `resnet50_imagenet1k_v1_weights`, both legacy aliases in `LEGACY_PATHS.csv` with a review date of November 6, and gives the weights under the v1 name while `regression_check.py` now defaults to `resnet50_imagenet1k_weights/versions/v2`. The recipe runs as written through the aliases today: with the golden set as its own candidate it passes twelve of twelve views and exits 0 (section 9).
- **The published validation summary names a private scratch path.** `render_regression_suite_validation/versions/v2/summary.json` records nine candidate paths under an account's scratch. It was published on September 25, before the rule against private paths in published files.
- **The weekly status and the register disagree on who holds the card.** The October 8 status lists the wiring under Sarthak Baral for October 9; the wiring request was closed on September 29, and no open item or open request covers the card now.

## 7. History And Ownership

- **September 24 to 25:** suite, golden v2 and handoff built and merged by the delivery owner (request 66).
- **September 27 to 28:** per-view thresholds and tile localization added by the delivery owner.
- **September 29:** our request 107, "G1-18 Render regression gate wiring", proposed scoring the regression verdict as acceptance criteria through a stage report (D-sbaral-014, D-sbaral-015). It was closed unmerged with the comment that a different approach had converged better.
- **September 29 to October 2:** we measured what a golden re-lock on scene v2 needs: scene v2 renamed the gold material, so the v1.1 material fixture resolves to a null prim (D-sbaral-016), and a capture arm on v2 is bound by stage loading, not rendering (D-sbaral-017). That work is parked, uncommitted, on our side.
- **Since September 30:** no commit on main touches the suite's code, thresholds, notebook, protocol, design note or handoff; the last was the weights pin of September 30.

## 8. Choices For The Owner

- **Re-lock on the current releases.** Render golden and repeat sets for JWST v2 and Roman v3, freeze thresholds from their own repeat floors, and publish them as new versions. This is the precondition for everything else in section 5, and our parked measurements apply to it directly.
- **Decide the gate's relation to the suite.** Either the gate reads a regression verdict as a criterion, as request 107 proposed, or the suite stays a tool run by hand at release time; the card's acceptance reads as the first.
- **Scope the mission extension.** Name which mission scenes and presets get golden sets, since each one costs a render set and a repeat.
- **Refresh the handoff recipe** to the pinned version paths before the aliases are reviewed on November 6.

We can take the re-lock and the recipe refresh as soon as the owner confirms they are ours; the gate decision is the owner's.

## 9. The Frozen Check On JWST v2

Run on October 10 as the handoff recipe gives it, inside a two-slice interactive grant (job 12977), with the code as on main.

- **Control, the golden set as its own candidate:** twelve of twelve views pass with the embedding checked, exit code 0. The recipe and its paths work.
- **JWST v2's shipped `mirror_specular` renders as candidate:** twelve of twelve views are verdict `regression`, exit code 1. Every view breaches all four thresholds. Structural similarity runs from 0.400 to 0.958 with a median of 0.828 against a floor of 0.99992; mean absolute pixel difference has a median of 0.0839 against a ceiling of 0.000047; the worst-tile difference has a median of 0.835 against 0.00084; the embedding distance has a median of 0.239 against 0.00094. No pixel is relabelled.
- **The two render sets are comparable in geometry and not in exposure.** Both have the same twelve view names, identical camera matrices, 1920 by 1080 frames, 128 samples per pixel and the path tracer. Their exposure records differ in twelve of twelve views: the golden set was rendered at an exposure time of 0.000488 s and scene v2 at 0.000977 s, each from its own release's calibration.
- **What this does and does not show.** It shows that the published suite cannot judge scene v2: an intended new release reads as a regression in every view, and no annotation covers a whole-release change. It does not measure how much scene v2 differs from v1.1, because the differences above mix a one-stop exposure change with the scene's own changes, and this run does not separate them.
- **Consequence for a re-lock.** A golden set for a release has to be rendered under that release's calibrated exposure, and thresholds from one release's repeat floor do not carry to another.

## 10. Evidence

- **Card:** `/data/shared/docs/project_alignment.md`, G1-18.
- **Evidence index:** `docs/handoffs/group1_evidence_index.md`, section G1-18, thirteen items.
- **Published assets:** `/data/shared/assets/digital_twin/render_regression_golden/versions/v2` (`provenance.json`, `golden_thresholds_v2.json`, `expected_changes_v1.yaml`) and `/data/shared/assets/digital_twin/render_regression_suite_validation/versions/v2` (`summary.json`).
- **Callers:** a search of `src`, `notebooks`, `tools` and `sbatch` on main `08cfb901` for `regression_check` and `dtlib.regression`.
- **Status:** `docs/reports/weekly_status/2026-10-08_r2_group1_weekly_status.md`, row "G1-18 Render regression".
- **Decisions:** D-sbaral-014 to D-sbaral-017, D-apmc5-186, D-apmc5-207 in the group decision log.
- **Aliases:** `/data/shared/assets/LEGACY_PATHS.csv`, rows for `render_regression_golden_v2` and `resnet50_imagenet1k_v1_weights`.
- **Run of section 9:** Slurm job 12977; `check_report.json` and `view_verdicts.csv` for both cases under `${DT_PRIVATE_SCRATCH}/g118/v2_check_20261010T094614Z/`, not sealed. Both cases reproduce from the published assets with the recipe's command; the exposure and camera comparison reads the `*.sidecar.json` files of the two published render sets.
