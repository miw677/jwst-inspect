# G1-18 Golden Set Plan For The Current Releases

- **For:** Arthur Perotti (`apmc5`), delivery owner, and Seema Kavatkar, reviewer of the card.
- **From:** our team (Digital Twin), task card [G1-18](http://jwst-ws:3970/gittemu/task/G1-18), owner Sarthak Baral; open item OI-19, plan due October 16, golden sets and gate wiring due October 23.
- **As of:** canonical main `139a1277`, October 15, 2026.

## Contents

- [1. Goal](#1-goal)
- [2. What Exists](#2-what-exists)
- [3. Scope](#3-scope)
- [4. Steps](#4-steps)
- [5. Gate Wiring](#5-gate-wiring)
- [6. Cost And Sizing](#6-cost-and-sizing)
- [7. Risks And Dependencies](#7-risks-and-dependencies)
- [8. Questions For The Owner](#8-questions-for-the-owner)
- [9. Schedule](#9-schedule)

## 1. Goal

OI-19 is done when the release gate runs the regression check on JWST v2 and Roman v4 against published golden sets, and refuses a deliberately changed fixture. This plan says how we get there by October 23 with the suite that exists, and what the owner needs to decide first.

## 2. What Exists

- **Suite:** `src/dtlib/regression.py`, `src/programs/regression_check.py` and the design notebook `golden_set_design` (proof set `docs/notebooks/golden_set_design_full_3e2b03`). They render a golden set and a repeat of a release's declared views, freeze per-view thresholds from the repeat floor at a detection ratio of 3, and validate the check against sensitivity fixtures: a sun shift, a roughness change, a mirror segment tilt, a relabel and a missing buffer.
- **Published:** `render_regression_golden` v2 and `render_regression_suite_validation` v2, for JWST v1.1 under `mirror_specular` only (design job 7135, validation job 7142).
- **Why it cannot judge the current releases:** applied to JWST v2's shipped frames it calls all 12 views a regression, with exposure as well as scene differing (`docs/reports/g1_18_render_regression_status.md`, section 9). A golden set has to be rendered under its own release's calibrated exposure, and thresholds from one release's repeat floor do not carry to another.
- **Partly done:** a change parked on October 2 repoints the design notebook to JWST v2's pinned stage and views, and to the gold material v2 renamed from `gold_mirror` to `gold_overcoated` (D-sbaral-016).

## 3. Scope

- **Targets:** JWST v2 and Roman v4, the current releases and the two the mission scene composes.
- **Presets:** the golden set and repeat cover all three lighting presets of each release, 36 views per target, because the release gate ships all three. The sensitivity fixtures stay on `mirror_specular`, where the original suite validated them.
- **Exposure:** each view renders at its own release's calibrated exposure, read from the release's capture report, which is what the design notebook already does when it is pointed at the release.
- **Not in scope here:** golden sets for the mission scene's combinations and for the G1-13 final scene (November 6), which follow the same recipe once the release scenes are locked.

## 4. Steps

1. **Per-target knobs:** move the release stage, views directory, coated-mirror shader and relabel classes from the experiment layer into per-target overlays, so one notebook serves both targets.
   - JWST v2: `gold_overcoated`, relabel `secondary_mirror` to `primary_mirror_segment`.
   - Roman v4: `silver_overcoated`, relabel `secondary_mirror` to `primary_mirror`.
   - Both releases have `/World/PrimaryMirror/Segment_00` for the tilt fixture and `/World/Environment/Sun` for the sun fixture.
2. **All three presets:** let the design notebook render the golden set and the repeat over every preset of the release, with each preset's own exposure and calibration view, and keep the fixtures on `mirror_specular`.
3. **Run of record per target:**
   - Golden set, repeat and fixtures, then thresholds frozen from that release's own repeat floor, before any fixture is read.
   - The suite validation against its fixtures, with the same expected outcomes as v2.
4. **Publish:** `render_regression_golden` and `render_regression_suite_validation` as new versions per target, through the administrator.
5. **Gate wiring:** section 5.
6. **Handoff recipe:** replace the two legacy aliases the status report found with pinned version paths.

## 5. Gate Wiring

- **New criterion:** GATE-10 in `release_gate_v1`. The gate already renders every shipped view from the packaged root for GATE-06. GATE-10 runs `regression_check` on those renders against the target's published golden set, with the expected-change annotations, and passes only if no view is an unannotated regression.
- **Rejecting fixture:** the gate's tests add a candidate with the segment tilt fixture applied and no annotation, and require GATE-10 to refuse it, so the criterion is shown to bite.
- **A release that changes appearance on purpose:** it carries an expected-change annotation for the views it changes, and its own golden set is re-locked after publication. Which golden set a new release is judged against is the owner's decision (section 8).

## 6. Cost And Sizing

- **Original design run:** job 7135, 9 min 7 s on 21 slices of the team card, 7 capture launches for 12 views with golden, repeat, anchor and fixtures.
- **On our grant:** 6 slices of the team card, with two workers, warm shader caches per lane and target as `mission_scene_validation_v1` uses them (D-apmc5-077). A 12-view launch there took 207 to 263 s in job 15329.
  - **Per target:** 3 golden and 3 repeat launches, one 512-sample anchor launch and about 4 fixture launches on `mirror_specular`, about 11 launches.
  - **Estimate:** about an hour per target on two workers, to be replaced by a measured ladder in each run's plan.
- **Memory:** a JWST v2 capture peaks at 7,355 MiB per Kit process (release capture report); two workers fit in six slices.

## 7. Risks And Dependencies

- **Renderer settings may move on October 23:** the floodlight attribution runs (`floodlight_attribution_v1`, jobs 15329 and 15364) show that the firefly filter and the denoiser change the rendered frames of an unchanged scene measurably. If G1-27's production settings of October 23 change either, golden sets locked before then would flag every view. Either lock with today's defaults and plan a re-lock, or lock on the production settings candidate.
- **Cold shader caches move pixels** (D-apmc5-041): the golden set, the repeat and the gate's renders must all start warm, or the repeat floor and every comparison carry the cold-start difference.
- **Exposure must match:** a golden set and a candidate rendered at different exposures cannot be compared (status report, section 9). The gate renders at the candidate release's calibration, so a release that recalibrates exposure needs an expected-change annotation or a re-lock.
- **Mission scene:** a golden set of a release root does not describe frames rendered through the mission scene while the inspector's floodlights are on (`docs/findings/g1_14_mission_scene_validation_finding.md`, request 210).

## 8. Questions For The Owner

The owner answered these on October 18, recorded as decisions in `decisions.md`.

1. **What a new release is judged against:** the golden set of the release it supersedes, with expected-change annotations, or a golden set re-locked from the candidate before the gate? The first catches unintended changes between releases; the second only guards a release against itself.
   - **Decision:** the superseded release's golden set. A candidate's intentional changes carry expected-change annotations that name the region and reason, which is the G1-18 acceptance for accepted changes, and its own golden set is re-locked after publication. A set re-locked from the candidate cannot see an unintended change between releases, which is what OI-19 exists to catch.
2. **When to lock:** now, on today's renderer defaults with a planned re-lock after October 23, or after G1-27's production settings are fixed?
   - **Decision:** lock now on today's defaults, so GATE-10 and its rejecting fixture are proven on both releases by October 23. If G1-27 changes the firefly filter or the denoiser on October 23, that change is judged by GATE-10 as an annotated expected change against the locked sets and the sets are then re-locked as new versions. Waiting would leave the gate without references past its due date, and the re-lock costs about an hour per target (section 6).
3. **Required or advisory:** should GATE-10 block publication from the start, or run as advisory until one full release cycle shows its false-positive rate?
   - **Decision:** required from the start. OI-19 asks for a required criterion that refuses a deliberately changed fixture, and an advisory criterion refuses nothing. The false-positive risk is handled where the suite already handles it: thresholds frozen from each release's own repeat floor before any fixture is read, warm shader lanes for every render, and an expected-change annotation for a deliberate change.

## 9. Schedule

- **October 16:** this plan.
- **October 18:** the owner's answers to section 8, above.
- **October 17 to 19:** per-target knobs and three-preset rendering, with a test-mode run on each target.
- **October 19 to 21:** runs of record for JWST v2 and Roman v4, thresholds frozen, suite validation, and the publication requests.
- **October 21 to 23:** GATE-10 and its rejecting fixture, as a request with a gate run of record on both releases.
