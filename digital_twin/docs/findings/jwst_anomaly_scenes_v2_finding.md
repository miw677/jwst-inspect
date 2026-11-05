# JWST Anomaly Scenes V2 Finding

For G1-12S and G1-24 we rebuilt the anomaly release so its labels no longer carry two defects v1 named: the cut film around each tear and perforation shaded differently from the healthy film, and a label at a visibility threshold carried render noise nobody had measured. Rebuilding exposed a third defect that v1's single renders hid: light passed through the cut films in some renderer launches and not others. This finding states what changed, why, and what the v2 release and fault pack v3 now hold.

## Contents

- [1. Answer](#1-answer)
- [2. What Changed From V1](#2-what-changed-from-v1)
- [3. The Launch-To-Launch Light Leak](#3-the-launch-to-launch-light-leak)
- [4. Marginal Labels From Repeat Renders](#4-marginal-labels-from-repeat-renders)
- [5. Crater LWIR](#5-crater-lwir)
- [6. Label Ids And The Label Map](#6-label-ids-and-the-label-map)
- [7. Fault Pack V3](#7-fault-pack-v3)
- [8. Named Gaps](#8-named-gaps)
- [9. Conclusion And Path Forward](#9-conclusion-and-path-forward)
- [10. Evidence](#10-evidence)

## 1. Answer

- **The cut films no longer change the image beyond their damage.** With each host's hole faces removed from its topology rather than listed as holes, and the cut films carrying the host's normals, the release leak gate finds at most 2 pixels changed beyond any damage patch in each front-lit view of the four flagship launches, the same 4 pixels in total in every launch, against a 1,000-pixel gate.
- **Render noise moves no label.** Three launches of the flagship give the same visibility state for all 315 footprint-capture pairs; 297 have identical contrast-pixel counts, and the 18 that vary sit at least 1,939 repeat standard deviations from their threshold. The marginal rule therefore marks none, and the label map now carries `marginal` so a later release can.
- **Craters stay invisible in LWIR at either end of the thermal bracket.** With the bus and telescope side at the CP3 bracket's ends, all 14 crater footprints are measured or sampling-capped and none is observable; tears stay observable and 3 of 18 perforation footprints are observable at both ends.
- **Labels carry forward, and only onto the same damage.** v2 holds 110 damage labels over 30 labeled roots and 1,452 masks. 67 of v1's 70 ids carry to the row describing the same damage, 16 of them under a new key in the rebuilt companion scenes; the 3 retired ids are the combined scenes' not-drawn segment-figure rows. Label map v1.1 only appends the visibility states.

## 2. What Changed From V1

- **Combined scenes:** the flagship and its p50 and p90 companions are rebuilt with realized holes and the host normals (commits 221d992c and 33217cc5), and the flagship gains two repeat launches and a low-end LWIR launch, `combined_full_low`.
- **Single-damage scenes:** the five tear and perforation runs are rebuilt with the normals fix; every other single-damage scene is carried from v1 unchanged and passes the same leak gate.
- **Labels:** label map v1.1 appends the six visibility states, with `marginal` as id 6; `labels/repeat_verdicts.csv` records each repeated footprint's statuses and contrast counts.
- **LWIR:** the flagship's bus and telescope-side bodies take the high end of the CP3 bracket and the low-end launch takes the low end, so craters have a sourced LWIR verdict for the first time.

## 3. The Launch-To-Launch Light Leak

- **What we saw:** after the cut films carried the host's face-varying normals (commit 221d992c), front-lit renders of the combined scene still changed the film beyond some damage patches, but not repeatably. Of six launches of the same combined configuration under hole lists, one passed the release leak gate; the others changed up to 1,474,741 pixels beyond a patch (A0515 diagnostic, grazing relief) or 12,821 pixels (A0519 diagnostic), at different sites in different launches.
- **Same scene, different light:** between a leaked launch and a clean one of the same view, the combined render's RGB differed in 2,884,288 of 5,065,984 pixels while its instance segmentation and normals differed in none, and the healthy render was identical in all three channels. The geometry and normals the renderer saw were the same; what changed was where light reached: an occluder present for shadow rays in one launch and absent in the next, leaving straight-edged bright bands and streaks through the holes.
- **What did not fix it:** on the sealed tear_c close-ups, re-renders leaked in 1 of 4 launches at the default warm-up, 2 of 10 at 32 warm-up frames, 6 of 12 with each patch's translate baked into its points and 3 of 12 with the patch double-sided.
- **What did:** with each host's hole faces removed from its topology instead of listed in `holeIndices`, carrying the host's normals, UVs and face subsets onto the kept faces, the same close-ups rendered without a leak in 12 of 12 launches. Under the earlier rate of about one launch in three, twelve clean launches would occur by chance about once in a hundred.
- **The fix in the release:** the combined scene now writes `layers/holes_realized.usda`, which removes every declared hole face from its host (commit 33217cc5, with the root recorded by file name in 0e5092e3). The composed-isolation check accepts a host change only when it equals the healthy host with exactly its declared faces removed, and a unit test refuses removing any other face. Three full launches of the fixed flagship and its low-LWIR launch each changed at most 2 pixels beyond any patch across the 114 front-lit views, 4 pixels in total and the same in all four launches; the p50 scene changed 3 pixels in total across its 78 front-lit views, and the p90 scene's worst front-lit view changed 2 (`labels/leak_check.csv`).
- **Cost:** every combined launch made under hole lists is superseded and was rerun, and the single-damage scenes the release carries were each checked clean by the same gate.

## 4. Marginal Labels From Repeat Renders

- **The rule:** a footprint is marginal when its visibility state differs across at least three renders of the same configuration, or when its contrast-pixel count lies within two repeat standard deviations of the count the visible test needs (`G1_12S_MARGINAL_REPEATS`, `G1_12S_MARGINAL_SPREAD_K`). A marginal footprint is neither an image-only positive nor an image-only negative.
- **The repeats:** the flagship ran three times at one commit (8d5df0, e60a02, 1ad25c). Of 315 footprint-capture pairs, 195 have no contrast count because the footprint is below resolution, occluded or out of frame in that capture, and none of their states changes across launches.
- **Measured spread:** 297 pairs have identical contrast counts in all three launches. The 18 that vary (16 visible, 2 unresolved, all in the magnified diagnostic views) move by at most 27 pixels across launches and sit at least 3,606 pixels from their thresholds.
- **Where labels sit near a threshold:** the visible crater close-ups under specular or grazing light carry 3 or 4 contrast pixels against a 2-pixel floor, identical in every launch. Their state hinges on the threshold, not on render noise, and the guide tells a trainer to treat them as edge positives.
- **What the repeats do not measure:** all three launches used the renderer's default sampling sequence, so they measure launch-to-launch change, not sampling noise at a different seed.

## 5. Crater LWIR

- **What v1 left open:** the mirror and the bus had no sourced temperature in the combined LWIR scene, so every crater read `unsourced` and nothing could be said about its thermal visibility.
- **What v2 runs:** the bus and the telescope-side bodies take one end each of the bracket the CP3 thermal run of record solved (`sunshield_thermal_v1__20261004T144719Z__apmc5__3f9a3f`, `bracket.csv`). The flagship runs the high end, telescope side 55 K and bus 300 K at emittance 1.0; the low-end launch runs telescope side 0 K and bus 270 K at emittance 0.02. Both are recorded in each run's `lwir_boundary_case.json`. The cited OTIS 2019 goals for the telescope side lie inside the 0 to 55 K bracket, so the low end bounds them from outside rather than sitting on them.
- **Craters stay invisible in LWIR:** at both ends 0 of the 14 crater footprints are observable (10 measured, 4 capped by sampling). Their contrast reaches 4.8e-4 K at the high end and 44.7 K at the low end, against close-up thresholds near 154 K, so the verdict does not depend on where in the bracket the mirror sits.
- **Tears and perforations:** the 6 tear footprints are observable at both ends and 3 of the 18 perforation footprints at both ends. Three perforation footprints (A0508 survey, A0511 close-up and survey) read `measured` at the high end and `unsourced` at the low end, where bodies without a sourced temperature fill more than half of the measurement window.
- **The release reproduces the run:** the assembler rebuilds the flagship's LWIR scene from its sealed record with the boundary case the run recorded, refuses unless those boundaries are the bracket end the run names, and refuses again unless the rule the run used reproduces every recorded window (`labels/lwir_port_check.csv`).
- **Gap left:** the occluders (solar array, antenna, booms, blankets, deployment tower and secondary support) cast solar shadows but are transparent to infrared and carry no sourced temperature (`config/thermal/sunshield_thermal_v1.yaml`); they are the reason those footprints read unsourced, and a sourced value for them would settle the three.

## 6. Label Ids And The Label Map

- **What went wrong first:** carrying v1 ids by scene and key would have put the ids of four v1 perforations and tears in `combined_p50` and `combined_p90` on four craters each, because the rebuilt companion scenes drew a different set and their keys moved; the not-drawn rows of the flagship shifted their global ids by one for the same reason.
- **The rule:** a v2 row keeps a v1 id only when the v1 row describes the same damage: same family, host, location, size and centroid within `DT_LABEL_CARRY_TOL_M` for a drawn damage, or the same host conflict for a not-drawn one, preferring the same key and otherwise any unclaimed match in the scene. Every other row takes a v2 id, whose version prefix keeps it distinct from every v1 id (D-apmc5-583).
- **Result:** 67 of 70 v1 ids carry, 16 of them under a new key; 43 rows take v2 ids, 27 of them the low-end flagship's; `labels/retired_label_ids.csv` lists the 3 retired ids, the combined scenes' not-drawn segment-figure rows, which v2's combined launches lack because they ran without the figure as a source (D-apmc5-584).
- **Label map v1.1:** `interface/v2/damage_label_map_v1_1.yaml` keeps the 7 damage and 6 part ids of v1 unchanged and appends six visibility states: visible 1, occluded 2, below resolution 3, unresolved 4, out of frame 5, marginal 6. A unit test rebuilds the committed map from itself and confirms the v1 ids.
- **For Group 2:** a consumer reading v1 ids keeps working; one that reads visibility states must accept `marginal` even though v2 marks none.

## 7. Fault Pack V3

- **What follows:** fault pack v3 reads the rebuilt tear and perforation scenes and the v2 flagship, and marks a mask `marginal` exactly where this release's `labels/repeat_verdicts.csv` does, so the pack and the scenes cannot disagree on a label. Its run of record and finding follow in their own request, built on this version once it is published.

## 8. Named Gaps

- **Sampling noise:** the three flagship launches share the renderer's default sampling sequence, so the marginal rule measures launch-to-launch change only.
- **Segment figure in the combined scenes:** the v2 combined launches ran without the figure as a source; the figure keeps its own scene and id (D-apmc5-584).
- **Occluder temperatures:** the solar array, antenna, booms, blankets, tower and secondary support carry no sourced temperature, which leaves three perforation footprints unsourced at the bracket's low end.
- **Perforation envelope and crater energies:** unchanged from v1; every perforation draw lies outside the membrane model's checked range, and only two crater energies are simulated.

## 9. Conclusion And Path Forward

- **What holds:** v2's images change only where the damage is, its labels hold across launches, its crater LWIR verdict is sourced at both bracket ends, and every v1 id that names a damage v2 still carries keeps its value.
- **Next:** repeat the flagship at different sampling seeds to bound sampling noise; source occluder temperatures; give the combined launches the figure source on their next rebuild.

## 10. Evidence

- **Version:** `/data/shared/assets/digital_twin/jwst_anomaly_scenes/versions/v2/` (`labels/leak_check.csv`, `labels/repeat_verdicts.csv`, `labels/retired_label_ids.csv`, `labels/lwir_port_check.csv`, `REPRODUCE.json`).
- **Branch assembly:** job 13063 at e116f5db, sealed as `records/runs/semantics_zones_anomalies/snapshots_20261010/jwst_anomaly_scenes_v2_branch_assembly` (its log: 38 of 38 LWIR windows reproduced, 30 of 30 labeled roots pass, 0 files with private paths; its `leak_tables/` hold the per-view counts of the five combined launches); the published version is reassembled at the merge commit.
- **Light leak diagnostics:** `records/runs/semantics_zones_anomalies/snapshots_20261009/anomaly_scene_light_leak_diagnostics`.
- **Sealed scene runs:** `records/runs/semantics_zones_anomalies/anomaly_scene_combined_v1__*__{8d5df0,e60a02,1ad25c,f2a399,896af6,b950ea}` and their `snapshots_20261010/*__buffers`.
- **Decisions:** D-apmc5-561, D-apmc5-564, D-apmc5-583, D-apmc5-584.
