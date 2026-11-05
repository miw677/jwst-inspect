# Group 1 Open Items

Status as of October 29, 2026. Generated from `docs/reports/weekly_status/assets/2026-10-29/items.yaml` by `python tools/weekly_status.py render 2026-10-29`; edit the items file, never this page. Each item names its task cards, owner, due date, the files to work in, the steps per person and the test that closes it.

## Working Rules

- **Done on publication:** a task or handoff is complete when its deliverable is published under `/data/shared/assets` (or `datasets/`, `checkpoints/`) with its manifest. No receipt, acceptance, confirmation or sign-off from Group 2 or Group 3 is ever a completion condition, a Missing item or a Next step; a recipient who finds a problem reports it, and we answer with a new published version.
- **Where to edit:** your personal clone `~/jwst_inspect/digital_twin`. `/data/groups/digital_twin` is the read-only published copy; never edit or run from it.
- **Every session:** `jwst-agent-context --require-mutable`, then `jwst-agent-log open <tool> <slug> --scope digital_twin`; close the log when you stop.
- **Notebook work:** percent-format script under `notebooks/experiments/<study>/`, `jwst-nb check` then `jwst-nb build`, executed in an attempt root from `python tools/allocate_attempt.py --study <study> --experiment <experiment>` inside a Slurm allocation, proof set collected with `python tools/collect_notebook_exports.py`.
- **Publishing:** push a topic branch `<username>/<topic>` to your fork and open a request naming study, experiment, attempt, evidence paths and the closed agent-log receipt; one non-author approval; `jwst-publish-preflight --candidate <branch>` before any merge.
- **Closing an item:** set `status: closed` and a one-line `closed:` note with its evidence path in the week's `items.yaml`, then run `python tools/weekly_status.py render <week>`.

## Changed Since Last Report

- **Dropped OI-19:** Bring the render regression check up to the current scenes
- **Dropped OI-20:** Settle the flight-reachable evaluation lighting
- **Dropped OI-21:** Make the JWST rebuild command run as written
- **Dropped OI-22:** Publish the mission scene validation set and explain the floodlight effect
- **New OI-30:** Rebuild the damaged scenes without the film-patch shading
- **OI-23 due:** Oct 23 to Nov 6
- **OI-24 assigned:** Swapnil Daingade, Seema Kavatkar to Swapnil Daingade, Sarthak Baral, Seema Kavatkar
- **OI-25 due:** Oct 23 to Nov 4
- **OI-27 due:** Oct 28 to Nov 5

## By Person

- **Arthur Perotti:** OI-26 Start the final scene assembly (due Nov 6); OI-28 Carry the fidelity limits with every release (due Nov 6); OI-29 Extend the regression check to the production settings and the mission scene (due Nov 6); OI-30 Rebuild the damaged scenes without the film-patch shading (due Nov 6).
- **Swapnil Daingade:** OI-24 Make the recorded rebuild command run as written on a member's grant (due Nov 6); OI-26 Start the final scene assembly (due Nov 6).
- **Sarthak Baral:** OI-23 Choose the evaluation exposure for the flight lighting (due Nov 6); OI-24 Make the recorded rebuild command run as written on a member's grant (due Nov 6); OI-25 Decide the licence of the measured lighting source (due Nov 4); OI-29 Extend the regression check to the production settings and the mission scene (due Nov 6).
- **Chenchen Shen:** OI-27 Record inspector flights near the inner survey zones (due Nov 5); OI-30 Rebuild the damaged scenes without the film-patch shading (due Nov 6).
- **Michal Maciejewski:** OI-23 Choose the evaluation exposure for the flight lighting (due Nov 6).
- **Seema Kavatkar:** OI-24 Make the recorded rebuild command run as written on a member's grant (due Nov 6); OI-25 Decide the licence of the measured lighting source (due Nov 4); OI-28 Carry the fidelity limits with every release (due Nov 6).

## OI-23 Choose the evaluation exposure for the flight lighting

- **Cards:** G1-27, G1-04. **Assigned:** Sarthak Baral, Michal Maciejewski. **Due:** Nov 6. **Raised:** 2026-10-21.
- **Why it matters:** Evaluation images under the flight lighting are mostly black at the calibrated exposure, so a perception or policy score on them would measure darkness rather than inspection.
- **Where it stands:** Request 233 merged Oct 25 (production settings candidate, capture defect fixed). evaluation_exposure_v1 (D-sbaral-047, jobs 28856 and 28857 on JWST v4 and Roman v5): exposure acts as a pure scale of HdrColor and the dark views are unlit; settings repinned to v4 and v5 (D-sbaral-046). Draft request 287 carries the final settings manifest; the exposure recommendation needs agreement with G1-04.
- **Files:** `config/render/production_settings_v1.yaml`; `docs/findings/g1_27_production_settings_finding.md`; `tools/frame_audit.py`; `src/programs/capture_suite.py`; `data/calibration/evaluation_lighting_jwst.json`; `data/calibration/evaluation_lighting_roman.json`.
- **Sarthak Baral:**
    1. Measure the three exposure options (per-view calibration, a longer exposure under the flight preset, HdrColor delivered beside rgb) on the 12 views of each target with tools/frame_audit.py.
    2. Record the choice in production_settings_v1.yaml and merge request 233 by Oct 23.
    3. List any published asset built from attempts dab8a4, 4e2b79 or 228b5a and republish it if its 8-bit frames are linear.
- **Michal Maciejewski:**
    1. Confirm the chosen exposure keeps no per-frame calibration that leaks scene truth to a deployed controller (G1-27 acceptance).
    2. Update the evaluation lighting notice with the exposure.
- **Done when:** The published production settings name an evaluation exposure, and tools/frame_audit.py on the flight-preset validation views of both targets shows the spacecraft no longer pure black on most of its pixels in most views.

## OI-24 Make the recorded rebuild command run as written on a member's grant

- **Cards:** G1-19, G1-29. **Assigned:** Swapnil Daingade, Sarthak Baral, Seema Kavatkar. **Due:** Nov 6. **Raised:** 2026-10-21.
- **Why it matters:** Reproducibility from a clean clone is a project done criterion; a record that needs four undocumented additions and names one commit of four does not meet it.
- **Where it stands:** group1_handoff 20261029 evidence/rebuild_drills: JWST v4 (job 28870) all 459 manifest files present, every deterministic file identical; Roman v5 (job 28871) all 453 present and identical, five of twelve views with a derived-against-source depth difference up to 0.0514 m on under 1 percent of pixels; both from their REPRODUCE.json entry points on twelve slices. The G1-13 final release does not exist yet.
- **Files:** `sbatch/run_pipeline.sbatch`; `tools/allocate_attempt.py`; `docs/guides/reproduce_shared_assets.md`; `research/studies/reuse_reproduction/protocols/jwst_replay_drill_v1.md`.
- **Swapnil Daingade:**
    1. Rebuild the G1-13 final release from its recorded entry point on a member-sized grant with tools/compare_rebuilt_package.py and add the result to the bundle's rebuild drills by Nov 6.
- **Sarthak Baral:**
    1. Explain or bound Roman v5's derived-against-source depth difference (up to 0.0514 m on under 1 percent of pixels in 5 of 12 views) and record it beside the drill by Nov 6.
- **Seema Kavatkar:**
    1. Check the G1-13 final release's REPRODUCE.json against the runbook in docs/guides/reproduce_shared_assets.md before the Nov 6 freeze.
- **Done when:** A member runs the G1-13 final release's recorded entry point unchanged on a 6-slice grant and the comparison reports it reproduced.

## OI-25 Decide the licence of the measured lighting source

- **Cards:** G1-28. **Assigned:** Seema Kavatkar, Sarthak Baral. **Due:** Nov 4. **Raised:** 2026-10-20.
- **Why it matters:** No release may be cleared for distribution while nearly every file it ships carries an undecided licence.
- **Where it stands:** Seema's source review (agent log 2026-10-29T053602-0700__skavatkar__claude-code__g1-28-licence-source-review): refractiveindex.info is CC0; the NASA SVS star maps embed a Gaia DR2 credit (CC BY-NC 3.0 IGO); TSIS-1 HSRS has no licence statement; branch skavatkar/g1-28-licence-source-review commit d2b81d7f splits env lighting provenance, no request yet. Waiting on LASP's data policy and the owner's answer on non-commercial use.
- **Files:** `config/targets/jwst/release_provenance.yaml`; `config/targets/roman/release_provenance.yaml`; `docs/findings/g1_28_listing_and_licence_checks_finding.md`.
- **Seema Kavatkar:**
    1. Review the source and terms of env_lighting at the Oct 23 source review and record its licence in both release_provenance.yaml files.
    2. Send the licence and source decision to every delivery owner.
- **Sarthak Baral:**
    1. Merge request 228 after review, then rerun the provenance check with DT_GATE_ALLOW_PENDING_LICENCE=0 on both releases.
- **Done when:** The provenance check with the release-clearance setting passes on JWST v2 and Roman v4.

## OI-26 Start the final scene assembly

- **Cards:** G1-13, G1-24, G1-25. **Assigned:** Arthur Perotti, Swapnil Daingade. **Due:** Nov 6. **Raised:** 2026-10-22.
- **Why it matters:** The other teams freeze their final data and evaluation on the November 6 scene; a late assembly leaves no room for the release check, the drills and the reference images that must follow it.
- **Where it stands:** No G1-13 assembly started. Current releases: jwst_inspect_scene v4, roman_inspect_scene v5, inspector_microsat v3, jwst_anomaly_scenes v3, fault_pack_core v2; mission_scene v3 still composes JWST v2, Roman v4 and inspector v2, all retired.
- **Files:** `plans/active/group1_digital_twin_project_plan.md`; `tools/assemble_mission_scene_v2.py`; `config/targets/jwst/release_gate_v1.yaml`; `config/targets/roman/release_gate_v1.yaml`.
- **Swapnil Daingade:**
    1. Assemble the final scene candidate from the current published releases and the Oct 23 content this week.
- **Arthur Perotti:**
    1. Fix the version lock and the list of contents for the Nov 6 freeze, and schedule the release check, the reference images and the validation set behind the assembly.
- **Done when:** A final scene candidate passes the release check, with its reference images and validation set, before Nov 6.

## OI-27 Record inspector flights near the inner survey zones

- **Cards:** G1-03. **Assigned:** Chenchen Shen. **Due:** Nov 5. **Raised:** 2026-10-14.
- **Why it matters:** The keep-out rules around the inner survey zones are part of the label and zone contract the Autonomous Inspection team flies against, and they are untested in flight.
- **Where it stands:** label_zone_contract v2 published Oct 26 (D-apmc5-733), re-derived on inspector v3 with its encounter trajectory; no recorded encounter near the inner survey zones since Oct 8.
- **Files:** `/data/shared/assets/digital_twin/label_zone_contract/versions/v1_r4`; `plans/active/group1_digital_twin_project_plan.md`.
- **Chenchen Shen:**
    1. Record two inspector encounters near the inner survey zones and judge them against the zone fixtures, or reset the date with the delivery owner by Oct 28.
- **Done when:** Two recorded encounters near the inner survey zones receive the correct inside, on and outside verdicts from the zone checks.

## OI-28 Carry the fidelity limits with every release

- **Cards:** G1-21, G1-16. **Assigned:** Arthur Perotti, Seema Kavatkar. **Due:** Nov 6. **Raised:** 2026-10-22.
- **Why it matters:** The ethics review flagged the risk that other teams treat approximate simulation assets as validated physical models; the notice only helps if every consumer meets it where they pick up an asset.
- **Where it stands:** The notice ships in group1_handoff 20261029/notices; 0 of 13 notices under docs/handoffs/notices and 0 of 7 guides under docs/guides/v2 link it on main 9940b27a; mission contract still v1.3.
- **Files:** `docs/handoffs/notices/g1_21_fidelity_and_use_limits_notice.md`; `interface/v2/mission_contract_v1_3.yaml`; `docs/handoffs/notices/`; `docs/guides/v2/`; `docs/handoffs/group1_evidence_index.md`.
- **Arthur Perotti:**
    1. Send the notice to Justin Wei, Chi Chun Siu, Yi-wei Liu and Crystal Huang and record each acknowledgement in its Recipients section.
    2. Refreeze the mission contract at the G1-13 release naming jwst_anomaly_scenes v3 and the Roman geometry decision, and cite the notice from its exclusions.
    3. Add a fidelity statement linking the notice to the final scene release README.
- **Seema Kavatkar:**
    1. Link the notice from the claim-boundary or limits section of every notice under docs/handoffs/notices/ and every guide under docs/guides/v2/ by Oct 28.
    2. Add the notice to the consolidated handoff bundle (G1-29) and to docs/handoffs/group1_evidence_index.md.
    3. Re-issue the notice with each release that changes one of its rows.
- **Done when:** Every notice under docs/handoffs/notices/ and guide under docs/guides/v2/ links the fidelity notice, the Benchmark and Autonomous Inspection owners have acknowledged it, and the final scene release README and the refrozen contract cite it.

## OI-29 Extend the regression check to the production settings and the mission scene

- **Cards:** G1-18, G1-27. **Assigned:** Sarthak Baral, Arthur Perotti. **Due:** Nov 6. **Raised:** 2026-10-22.
- **Why it matters:** The ethics review flagged incomplete image-regression validation: the check guards both released telescopes, but not under the settings the benchmark will render with, and not the mission scene.
- **Where it stands:** No re-lock this week; golden sets still captured with the firefly filter on, production settings candidate (merged Oct 25) turns it off; no golden set for a mission or final scene.
- **Files:** `notebooks/experiments/render_fidelity_regression/golden_set_design.py`; `config/experiments/golden_set_design.yaml`; `tools/package_golden_set.py`; `config/render/production_settings_v1.yaml`; `docs/findings/g1_18_golden_sets_gate10_finding.md`.
- **Sarthak Baral:**
    1. Re-lock both golden sets under the published production settings within a week of their publication with notebooks/experiments/render_fidelity_regression/golden_set_design.py, and re-run the deliberate-change fixtures through the gate.
    2. Lock a golden set for mission_scene v3 and package it with tools/package_golden_set.py.
    3. Bisect the Roman cross-job residual (driver state, shader cache, scene load order) and record its cause or its bound in the G1-18 finding.
- **Arthur Perotti:**
    1. Require the final scene's golden set in the G1-13 release gate on Nov 6.
- **Done when:** Golden sets for JWST v2, Roman v4 and the mission scene are locked under the published production settings, the release gate refuses each deliberate change and passes an unchanged scene on all three, and the Roman cross-job residual has a recorded cause or bound.

## OI-30 Rebuild the damaged scenes without the film-patch shading

- **Cards:** G1-12S, G1-24. **Assigned:** Arthur Perotti, Chenchen Shen. **Due:** Nov 6. **Raised:** 2026-10-25.
- **Why it matters:** A detector trained on scenes where the cut film shades differently from healthy film can learn the patch instead of the damage, which would inflate every detection score built on the fault pack.
- **Where it stands:** D-apmc5-685: the cut-film shading of OI-17 recurs in jwst_anomaly_scenes v3; defect_confirmation_v1 (job 26136) requires a detection to beat the patch's own windows and stay inside the footprint, which removed five perforation detections; the scenes were not rebuilt in request 239.
- **Files:** `research/studies/semantics_zones_anomalies/protocols/defect_confirmation_v1.md`; `docs/handoffs/notices/g1_21_fidelity_and_use_limits_notice.md`.
- **Arthur Perotti:**
    1. Decide by Nov 3 whether the scenes are rebuilt before the Nov 6 freeze or the limitation is recorded in the fault pack's notice.
- **Chenchen Shen:**
    1. If rebuilt, rerun the defect confirmation on the new scenes and republish the core pack's visual half; if not, add the patch-shading limit to the pack's README and the fidelity notice.
- **Done when:** Either the damaged scenes are republished with the patch shading within the healthy film's own variation, or the fault pack and fidelity notice state the limitation.

## Closed

- **None**
