# G1-18 Golden Sets And GATE-10

- **Card:** [G1-18](http://jwst-ws:3970/gittemu/task/G1-18), open item OI-19.
- **From:** our team (Digital Twin).
- **Decisions:** D-apmc5-628 (anchor floor, superseded), D-apmc5-629 (false stall verdict), D-apmc5-631 (Roman fixture preset and pooled repeat floor), D-apmc5-634 (floors from renders in separate jobs), D-apmc5-635 (pooled floor runs and label noise), D-apmc5-636 (staged provenance of a re-gate from sealed records).

## Contents

- [1. Summary](#1-summary)
- [2. What Changed](#2-what-changed)
- [3. JWST v2 Golden Set](#3-jwst-v2-golden-set)
- [4. Roman v4 Golden Set](#4-roman-v4-golden-set)
- [4a. Roman v4 Golden Set Re-Locked](#4a-roman-v4-golden-set-re-locked)
- [5. The Floor For A Deterministic Preset](#5-the-floor-for-a-deterministic-preset)
- [6. GATE-10](#6-gate-10)
- [6a. Gate Runs Of Record](#6a-gate-runs-of-record)
- [7. The Shipped Frames](#7-the-shipped-frames)
- [8. What Remains](#8-what-remains)
- [9. Evidence](#9-evidence)

## 1. Summary

We re-locked the render regression suite on the releases that ship, JWST v2 and Roman v4, under all three evaluation presets, and wired it into the release gate as GATE-10. GATE-10 passes an unchanged candidate, refuses a tilted one, and must refuse the golden set's own unannotated tilt fixture in the same run. The first Roman gate run refused an unchanged v4 on 11 of 12 `sunshield_backlit` views: repeats inside one job match bit for bit, but renders of the unchanged release in separate jobs differ by up to 6.75e-04 MAPD, so a floor measured inside one job cannot hold. We re-locked Roman with floors pooled from three jobs and a label tolerance from the same comparisons; it closes green, 10 of 10, and is published as `roman_render_regression_golden` v2. The gate runs of record are green on every criterion: JWST v2 passes GATE-10 on 36 of 36 views against v3 and Roman v4 on 36 of 36 against v2, each refusing the canary. Pointed at the frames each release shipped, the gate refuses 13 of 36 JWST views and 17 of 36 Roman views, so it renders its own regression arm with the golden set's capture parameters.

## 2. What Changed

- **Per-target configuration:** `config/targets/{jwst,roman}/golden_set_design.yaml` pin each release's stage, view set, coated mirror shader, fixture preset, label relabel and expected-change annotation; `golden_set_design` reads `DT_TARGET`.
- **Every preset:** a golden set and a repeat per preset, one calibrated exposure per preset, thresholds per preset in `regression_thresholds_<preset>.json`; the anchor at four times the samples stays on the fixture preset only, where RG-08 reads the renderer's honoured sample count.
- **Floor rule:** each preset's own repeat and, when `REGRESSION_FLOOR_RUNS` names sealed runs of the same release, their renders of the unchanged release, each view taking its worst over all of them; a preset whose comparisons reproduce at least half its views bit for bit takes the pooled floor at the worst view (section 5). A floor run is an earlier golden set or a release gate's GATE-10 regression arm, checked for samples, frame size, views and exposure, and for a gate, every render input of its package against the release (`REGRESSION_FLOOR_ACCEPTED_DIFFS` names a file that may differ). The golden index names the floor each preset used and every floor run.
- **Label noise:** each view's largest class-share move over the same floor comparisons is recorded with the thresholds as `share_noise`; the suite and the gate judge a class-share move against it (`regression.share_noise`, `regression.share_drift`). A golden set without the field keeps the earlier zero tolerance.
- **Annotations:** `expected_changes_jwst_v2.yaml` and `expected_changes_roman_v1.yaml` name the coated-mirror region by both mirror classes, since both mirrors bind the coated shader.
- **Gate:** `src/programs/golden_gate.py` runs the frozen check per preset, checks exposure equality and requires the canary refusal; `release_gate_v1` captures a regression arm of the candidate with the golden set's views, fixed exposure, sample count and buffers, judges it as GATE-10, and blocks publication unless it passes or when no golden set is pinned.
- **Packaging:** `tools/package_golden_set.py` writes the publication source with version-relative paths, the canary, REPRODUCE.json and provenance; floor runs are sealed records, so provenance cites each by the file that fixed its renders' configuration.

## 3. JWST v2 Golden Set

Run of record `golden_set_design__20261019T183649Z__apmc5__145c68` (job 23031, commit `3a6ea0d0`). Acceptance 10 of 10.

- **Inventory:** 132 views, none incomplete, no camera drift (RG-01); the repeat moves no class share and relabels no pixel (RG-02); thresholds written before the first fixture metric (RG-03).
- **Detection:** sun change 12 of 12 views, coated-mirror roughness 10 of 12, segment tilt 7 of 12 (RG-04); the missing buffer fails and the relabel is caught on 4 of 12 views (RG-05); both annotated changes land in their regions on every view that frames them (RG-06).
- **Floors:** every preset's own repeat; each repeat differed from its golden set on all 12 views, with six combined anomaly runs and the Roman golden run sharing the card.
- **grazing_relief:** exposure 0.000244 s, MAPD ceiling 3.79e-05, SSIM floor 0.999935.
- **mirror_specular:** exposure 0.000977 s, MAPD ceiling 5.21e-05, SSIM floor 0.999904.
- **sunshield_backlit:** exposure 0.000977 s, MAPD ceiling 6.81e-05, SSIM floor 0.999927.

## 4. Roman v4 Golden Set

Run of record `golden_set_design__20261020T065721Z__apmc5__676f21`: the golden, repeat and anchor captures of job 23835 (commit `ebb0fa0a`) and the fixture captures and every comparison of job 23892 (commit `3985c1b1`), which resumed the same attempt and reused the finished captures from its cache. Acceptance 10 of 10.

- **Why the fixtures moved:** in the four views that frame Roman's primary (27,086 to 124,839 pixels), its mean brightness is 0.0 of 255 under `mirror_specular` and `grazing_relief` and 1.9 to 12.4 under `sunshield_backlit`. The first full run kept the fixtures on `mirror_specular`, flagged the 1 degree tilt on 0 of 12 views and the roughness change on 1, and stopped at 8 of 10 (job 23401).
- **Detection:** sun change 12 of 12 views, roughness 4 of 12, primary tilt 4 of 12, each on the four views that frame the primary (RG-04); the missing buffer fails and the relabel is caught on 4 of 12 views (RG-05); all 8 annotated breaches localize inside their region (RG-06).
- **Floors:** every preset took the pooled repeat floor; its own repeat reproduced 11 of 12 views bit for bit under `grazing_relief`, 6 of 12 under `mirror_specular` and 10 of 12 under `sunshield_backlit`.
- **Thresholds, every preset:** MAPD ceiling 1.82e-05, SSIM floor 0.999975, worst-tile ceiling 7.36e-04, embedding ceiling 3.18e-04.
- **Exposures:** `grazing_relief` and `mirror_specular` 0.000488 s, `sunshield_backlit` 0.001953 s.

## 4a. Roman v4 Golden Set Re-Locked

Run of record `golden_set_design__20261020T183159Z__apmc5__c9fe5c`, run `20261020T194424Z_golden_set_design_full`: the captures of job 24678 (commit `e025d2f2`) and the floors, thresholds and acceptance of job 24846 (commit `457e6f0c`), which resumed the same attempt from its capture cache. Acceptance 10 of 10. Published as `roman_render_regression_golden` v2 (960 files, manifest `fa765521`).

- **Floor runs:** the golden set of job 23835 and the GATE-10 regression arm of job 24510, both renders of unchanged Roman v4 at the golden parameters. The gate's package differs from the release only in `layers/physics_v1.usda`, whose `physics:massBudgetPath` names the configuration file by path where the release names it by commit; the renderer reads no such attribute, and the other 33 render inputs match byte for byte.
- **One floor run was not enough:** with job 23835 alone (job 24678), `grazing_relief` matched it on 11 of 12 views, took the pooled worst-view floor and froze an MAPD ceiling of 2.02e-03 on every view. Adding job 24510's regression arm gives it a residual on most views, and its per-view ceilings run from 4.7e-06 to 3.82e-05.
- **The label tolerance:** the first resume with both floor runs (job 24808) stopped at RG-09: on `sunshield_closeup` job 24510's arm swaps 9 pixels between `instrument_module` and `solar_array_sunshield`, no pixel relabelled, against an in-job repeat that matches bit for bit and so tolerates no share move. With the share noise recorded from the floor comparisons (largest move 4.82e-07, on one view) the run closes green.
- **Thresholds:** per-view MAPD ceilings `grazing_relief` 4.7e-06 to 3.82e-05; `mirror_specular` 3.9e-05 on the mirror and quiet views to 2.02e-03 on `bus_detail`; `sunshield_backlit` 6.0e-05 on six views to 3.10e-04 on `secondary_instrument_side`. Exposures unchanged from v1.
- **Detection:** sun change 12 of 12 views, roughness 4 of 12, primary tilt 3 of 12 (RG-04); the tilt lands in its annotated region on every breached view (RG-06); the canary therefore stays refusable.
- **Cost of the residual:** a change smaller than three times a view's cross-job residual passes on that view. Under `sunshield_backlit`, the fixture preset, the mirror views keep ceilings of 6.0e-05 to 1.3e-04 and the 1 degree tilt is still flagged on 3 of 12 views; under `mirror_specular` the sunshield, bus and array views carry ceilings of 3.4e-04 to 2.02e-03 and see only a large change.

## 5. The Floor For A Deterministic Preset

- **The problem:** the capture harness resets accumulation per view, and a repeat often reproduces its golden views bit for bit; a floor of zero freezes zero ceilings, and the residual that appears on other launches then reads as a regression.
- **Anchor, rejected:** D-apmc5-628 took the floor from the anchor at 512 samples. On Roman `sunshield_backlit` that froze an MAPD ceiling of 0.0217, because the anchor measures convergence against the 128-sample golden set, not launch-to-launch change (job 23401).
- **Reseeding, not available:** offsetting `/rtx/externalFrameCounter` by 1,000 before the first view left three launches bit-identical on two Roman views; the renderer restarts the counter at each view (seed probe, job 23804).
- **The residual depends on load:** with five combined anomaly runs on the card (job 23401), the Roman repeats differed from their golden views on 10 of 12 views under `mirror_specular` and 11 of 12 under `grazing_relief`; on a quieter card (job 23835) on 6 and 1.
- **Pooled floor:** a preset whose repeat reproduces half its views takes the worst residual of every preset's repeat in the run, the same harness on the same cameras, held for every view. The run stops when no repeat differs at all (D-apmc5-631).
- **The residual is per job, not per launch:** launches inside one job match bit for bit, warm or cold shader cache, while another job's launches of the unchanged release differ (probe job 24632: up to 1.1e-04 MAPD on `sunshield_backlit`). Which preset moves changes from job to job: against job 23835, job 24510 moved `sunshield_backlit` (up to 1.03e-04) and left `mirror_specular` within 1.6e-05, while job 24678 moved `mirror_specular` (up to 6.75e-04 on `bus_detail`) and left `sunshield_backlit` within 1.56e-05.
- **Floors from separate jobs:** a floor that holds pools renders of the unchanged release from separate jobs (D-apmc5-634, D-apmc5-635); every sealed golden set and every gate regression arm of the same release is a candidate floor run.
- **Limit:** three jobs sample the residual; a later job can land outside it. A refusal with no relabelled pixel and no annotated region is the first thing to re-render in another job before reading it as a scene change, and its regression arm is the next floor run.

## 6. GATE-10

- **JWST functional check (jobs 23036 and 23037):** the repeats as candidate pass 3 of 3 presets with the embedding checked; a candidate whose `mirror_specular` renders carry the tilt is refused; the canary is refused in the same run.
- **Roman functional check (job 23910):** the repeats as candidate pass 3 of 3 presets with the embedding checked; a candidate whose `sunshield_backlit` renders carry the tilt is refused, 4 of 12 views regress; the canary is refused, 4 of 12 views.
- **Regression arm:** the gate captures the candidate once more per golden preset with the golden set's views, fixed exposure, sample count, frame size and buffers, and judges those renders, not the release renders of section 6.2.

## 6a. Gate Runs Of Record

Each run seeds a fresh attempt with the green upstream runs of the release's sealed run of record (JWST `b9880e`, Roman `9b9b89`), runs `release_gate_v1` alone and scores GATE-10 against the golden set pinned in `config/targets/{jwst,roman}/release_gate_v1.yaml`.

- **JWST v2 (job 24863, `target_build_v1__20261020T220148Z__apmc5__641de9`):** green on every criterion. GATE-10 passes, 0 of 12 views flagged under each preset against `render_regression_golden` v3, worst MAPD 2.31e-05 (`sunshield_backlit/bus_detail`); the canary is refused on 7 of 12 views; GATE-09 passes 5 of 5 named checks.
- **Roman v4 (job 24864, `target_build_v1__20261020T220148Z__apmc5__73fff8`):** green on every criterion. GATE-10 passes, 0 of 12 views flagged under each preset against `roman_render_regression_golden` v2, worst MAPD 1.53e-06 (`mirror_specular/sunshield_top`); the canary is refused on 3 of 12 views; GATE-09 passes 4 of 5 named checks with fault truth not judged, as in v4's own release gate.
- **GATE-10 across jobs:** against v3, JWST v2 passed in jobs 24515, 24853 and 24863; against v2, Roman v4 passed in jobs 24849, 24854 and 24864, none of them among the three jobs its floor came from. Against v1, Roman v4 was refused in job 24510 (section 5).

How the runs of record were reached:

- **Jobs 24515 (JWST) and 24510 (Roman):** red on GATE-08 because no owner approval of the look-dev run was named for the re-gate; without a standing look-dev review the gate stages nothing, so GATE-04 fails and GATE-09 is blocked. Roman also refused GATE-10 against v1, as above. Job 24509 stopped before GATE-10 because it named the v2 subtree overlay by its later `.usdc` name.
- **Job 24849 (Roman):** GATE-10 passes against v2, 36 of 36 views, canary refused on 3; red on GATE-04, GATE-08 and GATE-09 for the same missing approval.
- **Jobs 24853 (JWST) and 24854 (Roman):** with each release's recorded approval named (`20261011T052355Z_lookdev_review_v1_full` and `20261011T031833Z_lookdev_review_v1_full`, the look-dev runs their release gates approved), GATE-04, GATE-08 and GATE-10 pass; GATE-09 fails `provenance.paths_are_declared` on one line, `physics_v1.usda` naming `/data/groups/digital_twin/config/targets/<target>/mass_budget.yaml`. Sealing writes the published group root in place of a clone path, so an upstream run seeded from a sealed record names a path the gate neither rewrote nor declares; the gate now rewrites package paths under the published root to its commit, as it does clone paths, and keeps the sealed records (D-apmc5-636, commit `7e1b7924`).

## 7. The Shipped Frames

- **JWST v2 (job 23413):** refused, 13 of 36 views (grazing_relief 4, mirror_specular 3, sunshield_backlit 6), no pixel relabelled, exposures equal; the worst is `mirror_specular/mirror_face_on` at MAPD 1.36e-04 against 2.94e-05. Those frames were captured by the October harness without the per-view accumulation reset.
- **Roman v4 (job 23910):** refused, 17 of 36 views (grazing_relief 2, mirror_specular 8, sunshield_backlit 7), no pixel relabelled, exposures equal; the worst is `mirror_specular/bus_detail` at MAPD 6.75e-04 against 1.82e-05. Those frames have the reset and were captured in exposure-ladder mode; the same 6.75e-04 on the same view separates two fixed-exposure golden captures in jobs 23835 and 24678 (section 4a), so the ladder is not needed to explain it and the cross-job residual is.
- **Consequence:** a golden set is valid for the capture procedure that rendered it; the gate's regression arm repeats that procedure, a harness change is a re-lock, and the floor must carry the residual between jobs.

## 8. What Remains

- **OI-19:** closed; the release gate runs the regression check on JWST v2 and Roman v4 against published golden sets, passes the unchanged releases and refuses the canary in the same run.
- **JWST floor runs:** the JWST v3 golden set takes its floors from one job; it passed in three further jobs, and its next re-lock pools the JWST gate regression arms the same way.
- **Re-gating from sealed records:** a re-gate names its release's recorded look-dev approval (`LOOKDEV_APPROVED_RUN`), or GATE-08 stops staging.

## 9. Evidence

- **JWST run:** `records/runs/render_fidelity_regression/golden_set_design__20261019T183649Z__apmc5__145c68` (manifest `9e028f2a`), `reports/acceptance.json`, `reports/golden_index.json`, `reports/regression_thresholds_<preset>.json`.
- **Roman run:** `records/runs/render_fidelity_regression/golden_set_design__20261020T065721Z__apmc5__676f21` (manifest `e291d755`), run `20261020T082043Z_golden_set_design_full`; the stopped first attempt of the pooled rule, run `20261020T065740Z_golden_set_design_full`, keeps its logs and reports.
- **Roman re-lock:** `records/runs/render_fidelity_regression/golden_set_design__20261020T183159Z__apmc5__c9fe5c` (manifest `57675601`), run of record `20261020T194424Z_golden_set_design_full`; runs `20261020T183221Z` (one floor run), `20261020T192542Z` (RG-09 stop) and `20261020T194236Z` (stage-status error) keep their logs and reports.
- **Gate runs of record:** `records/runs/reuse_reproduction/target_build_v1__20261020T220148Z__apmc5__641de9` (JWST, job 24863, manifest `3efe7aff`) and `target_build_v1__20261020T220148Z__apmc5__73fff8` (Roman, job 24864, manifest `85597bf7`): `reports/acceptance.json`, `reports/named_checks.json`, `reports/golden_gate/gate_report.json`, each preset's `view_verdicts.csv`, and the executed notebook under `attempt/exports/release_gate_v1/`.
- **Earlier gate runs:** `target_build_v1__20261020T170017Z__apmc5__094b51` (JWST, job 24515, manifest `550a99ae`), `target_build_v1__20261020T170018Z__apmc5__b8c84f` (Roman, job 24510, manifest `ac7e69d8`), `target_build_v1__20261020T201217Z__apmc5__820646` (Roman, job 24849, manifest `34bac3cd`), `target_build_v1__20261020T205638Z__apmc5__38b635` (JWST, job 24853, manifest `ad561d82`) and `target_build_v1__20261020T205638Z__apmc5__581cf0` (Roman, job 24854, manifest `d9ce8445`).
- **Cross-job probe:** `records/runs/render_fidelity_regression/snapshots_20261020/roman_cross_job_residual_probe` (probe job 24632, manifest `16be7123`).
- **Roman first full run:** `records/runs/render_fidelity_regression/golden_set_design__20261019T231718Z__apmc5__abe48e` (job 23401, manifest `fb1544b6`), reports and logs.
- **Seed probe:** `records/runs/render_fidelity_regression/snapshots_20261020/frame_counter_seed_probe_roman` (job 23804, manifest `3c0ca726`), `out/probe_report.json`.
- **GATE-10 checks:** `records/runs/render_fidelity_regression/snapshots_20261020/gate10_functional_check_jwst` (manifest `bc1196ff`), `gate10_shipped_jwst_v2_frames` (job 23413, manifest `4afc5a67`) and `gate10_roman_v4_checks` (job 23910, manifest `3ba4a4b8`), each case's `gate_report.json` and per-preset `check_report.json`.
- **Publications:** `render_regression_golden` v3 (960 files, 5,643,113,140 bytes) and `roman_render_regression_golden` v1 (960 files, 5,651,308,845 bytes), published October 20; `roman_render_regression_golden` v2 (960 files, 5,651,291,074 bytes, manifest `fa765521`) published October 20.
- **Code:** `src/dtlib/publication.py`, `src/dtlib/regression.py`, `src/programs/regression_check.py`, `src/programs/golden_gate.py`, `tools/package_golden_set.py`, `notebooks/experiments/render_fidelity_regression/golden_set_design.py`, `notebooks/experiments/reuse_reproduction/release_gate_v1.py`.
