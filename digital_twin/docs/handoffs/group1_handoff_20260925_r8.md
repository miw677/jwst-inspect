# Group 1 Handoff Bundle, September 25 Freeze, Revision 8

The Group 1 Digital Twin handoff of September 25 after reviews 112 and 118 on request 81: revision 7 with the G1-05 materials folder re-issued from a re-execution of the same attempt, in which the Roman solar-cell lower endpoint is decided by its render check instead of the exposure probe and every noise floor includes a 512-sample anchor. Every other file of `group1_handoff_20260925_r7` is carried byte for byte; `provenance.json` names the source, branch, commit, size and sha256 of each file and whether it changed from revision 7.

## Contents

- [1. What Changed From Revision 7](#1-what-changed-from-revision-7)
- [2. What The Floors Measure](#2-what-the-floors-measure)
- [3. What Roman Measured](#3-what-roman-measured)
- [4. Approach-View Margins](#4-approach-view-margins)
- [5. Reading The Earlier READMEs](#5-reading-the-earlier-readmes)
- [6. Status](#6-status)

## 1. What Changed From Revision 7

- **Roman solar-cell roughness:** the lower bound is the rule bound 0.15 again, where revision 7 had narrowed it to the nominal 0.3. The exposure probe still cannot meter that endpoint's calibration view, so the launch rendered with the probe off, and the render check the protocol registered before the sweep passed it (section 3).
- **Draws:** `materials/sample_draws.csv` changes in 64 of its 1,344 values, all of them `roman.solar_cell_silicon.roughness`, because each parameter draws from its own stream. The sampler reproduction contract of `README_r7.md` section 2 is unchanged.
- **Adopted records and verdicts:** `materials/adopted_ranges_<target>.json` and `materials/endpoint_verdicts.csv` come from job 7555 in attempt `material_ranges_v1__20260925T130945Z__apmc5__369f17`, executed at `b16ebb5` from a clean tree. The JWST bounds are those of revision 7. Each verdict row now names the view that decides its clip check, with the nominal and endpoint clipped fractions there.
- **Evidence added:** `materials/noise_floor.json` (the repeat and anchor floors per stratum), `materials/anchor_accumulation.csv` (the sample count each anchor view reached, as the renderer read it back) and `materials/probe_off_launches.csv` (the launch rendered with the probe off, its probe failure and its liveness count).
- **Figure:** `materials/endpoint_effects.png` and its sidecar are the figure of job 7555.
- **Withdrawn:** section 3 of `README_r7.md` gave the release's `metallic_constant = 1` on the cells as the cause of the solar-cell refusal. No run varied that value, so the cause is withdrawn (D-apmc5-110).
- **Mission contract v1.1:** `interface_v2/mission_contract_v1_1.yaml` stays as frozen. Its randomized rows cite the rules of the two range specifications, which are unchanged, and the proof set `material_ranges_v1_full_369f17_r2` as the run of record; read `material_ranges_v1_full_369f17_r3` in its place.
- **Unchanged:** every other file of revision 7, including both range specifications, the frozen files and the change notices.

## 2. What The Floors Measure

- **Repeat:** a second launch of the release at the run's 128 samples. It measures run-to-run nondeterminism: 5.4e-5 stops on the JWST `grazing_relief` glare stratum and 1.6e-4 on `mirror_specular`, and nothing at all for Roman, whose repeat is pixel-identical.
- **Anchor:** a launch of the release that accumulates 512 samples, read back at 512 on all 72 of its views. Its difference from the 128-sample nominal is 0.135 stops on `grazing_relief` and 0.064 on `mirror_specular`, so both JWST glare floors are now the anchor's. That difference includes how far a 128-sample render sits from the same scene at 512 samples, so a floor set by it is conservative for two 128-sample renders of different scenes.
- **Detected:** an endpoint is detected when a glare stratum or a lit view of its own class changes by more than `RANGES_DETECT_RATIO` (3) times the larger floor there. 25 of the 30 endpoints are detected. Six of those rest on one or two views: gold-mirror roughness upper (1 of 15 lit views, with a median class change of 0.00043 stops), MLI foil table (1 of 29), truss table (1 of 28), Roman silver-mirror roughness lower (1 of 2), Roman truss table (2 of 22) and Roman antenna table (1 of 10). `class_views_detected` and `class_views_lit` in the verdicts give the count for every endpoint.
- **Certified tolerance:** the release glare gate's 0.002-stop tolerance is reported beside the floors as before. It gates a package against its certified baseline and is not a floor of this sweep.

## 3. What Roman Measured

- **Glare:** no Roman glare stratum was measurable in the repeat or in the anchor, so the Roman rows carry class luminance changes only.
- **Solar-cell lower endpoint:** the exposure probe on `mirror_specular__three_quarter_upper` read subject medians of 0.0000 at both probe exposures, as it did in revision 7. Rendered with the probe off, the launch carried a lit subject on 10 of its 11 other views, above the one the liveness check requires. No view went over Roman's 0.5 clip ceiling; the largest subject clip increase was 0.000 to 0.007. The cells render 1.94 stops darker than the nominal at the median over 16 of 17 lit views: a consumer drawing near 0.15 gets much darker cells, within the release's exposure contract.
- **Silver mirror:** its roughness effect rests on 2 lit views of the primary mirror class.

## 4. Approach-View Margins

- **View:** both JWST narrowings rest on `mirror_specular/approach`, JWST's 0.25 clip ceiling, with the nominal at 0.2230, the repeat at 0.2230 and the anchor at 0.2249.
- **Aluminised Kapton roughness:** the 0.5 endpoint reaches 0.2555 and fails; its 0.354 midpoint reaches 0.2305 and passes, so the upper bound is 0.354.
- **MLI foil roughness:** the 0.7 endpoint reaches 0.2520 and fails; its 0.495 midpoint reaches 0.2373 and passes, so the upper bound is 0.495. That crossing, 0.0020 over the ceiling, is about equal to the anchor's own 0.0020 change on this view, so this narrowing sits at the edge of sampling noise.

## 5. Reading The Earlier READMEs

- **`README_r7.md`:** the README of revision 7, for the sampler reproduction contract in its section 2. Its section 3 is superseded by sections 2 and 3 here.
- **`README_r6.md`:** the README of revision 6, for the G1-25 adapter schema and the G1-23 measurement specification.
- **`README_r5.md`:** the README of revision 5, for the material ranges, the change notices, the mission contract v1.1 and their validation, read with the corrections of `README_r7.md` and this README.
- **`README_r4.md`:** the README of revision 4, for the frozen files, the label and zone contract, the fault registry, the Roman release and the regression suite, read with the corrections `README_r6.md` names.

## 6. Status

- **Branches:** the changed files are on `apmc5/g1-05-material-ranges`, request 81, which is stacked on the Group 1 freeze branch of request 76.
- **Immutable:** this directory is a snapshot; revision 7 and the earlier bundles stay published and unaltered.
