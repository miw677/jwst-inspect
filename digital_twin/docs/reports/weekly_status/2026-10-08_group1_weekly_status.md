# Weekly Capstone Project Status Report

<!-- weekly:meta -->
| Report Date | Capstone Project Team |
| ----- | ----- |
| **October 8, 2026** | Digital Twin and Asset Benchmark (Group 8) |
<!-- /weekly:meta -->

## Overall Status Summary

**This week we published a damaged JWST that a model can learn from: 26 true-scale anomaly scenes with complete labels, every damage built from NASA flight, test and environment data with GPU physics.** Fault pack v1 was retracted because its damage was not physical, so fault pack v2 rebuilt every family: SPH impacts for micrometeoroid craters and sunshield film perforations, bond-based peridynamics for membrane tears, a Monte Carlo sunshield thermal model, and an impact environment whose clean rerun reproduces 21 of 21 science outputs byte for byte. JWST anomaly scenes v1 composes the results onto the pinned JWST v2 scene: 55 drawn damages in 26 scenes, led by a flagship with 7 mirror craters, 9 sunshield perforations and 3 tears. Every damage carries a stable label id, its masks (885 in all), a labelled USD root that a semantic annotator reads from any camera (29 of 29 overlay checks pass) and its measured observability per camera and range. The pack behind the scenes covers 31 families and passes 179 of 182 gates; the three misses are named gaps. The pre-fix re-gate, render categories, the private-folder gate, the dynamics reference fixtures and the observatory demo fixes also closed.

**The biggest finding: most real damage is below the inspector camera's resolution, and the labels say so instead of scaling the damage up.** At the 5 m close-up an inspector pixel covers 1.08 mm, so the camera resolves the relief of 4 of the 7 flagship craters and none of the 9 perforations or 3 tears; only the magnified diagnostic views resolve all 7 craters and 8 of the 9 holes. The LWIR camera sees all three tears at 5 m under the new leaf temperature rule (19.2 to 23.4 K against thresholds near 0.12 K), while the run of record's rule leaves only two perforations observable. Group 2 can train on the observable positives and keep the rest as hard negatives, and Group 3 can choose its ranges from measured footprints. Still open: the fault pack asset waits on sealing 24.0 GB of render buffers, scene v2 is a candidate not yet requested, the G1-06 named checks stay red on GATE-09 until the mission contract and inspector specification are refrozen on the current releases, and thermal_model v1 awaits its seal. Anomaly scenes **GREEN**; fault pack **YELLOW**; scene v2 **YELLOW**; release gate **YELLOW**; thermal model **YELLOW**; overall **YELLOW**.

![](assets/2026-10-08/f01_damage_site_plans.png)

*Figure 1: Where the flagship anomaly scene's 19 drawn damages sit on JWST v2: the primary mirror seen from the front with segments by flight label (7 micrometeoroid craters and the 788 mm C3 segment figure) and the sunshield seen from the Sun side (9 film perforations and 3 tears in layer 1), each with its id, true size and host.*

![](assets/2026-10-08/f02_damage_gallery.png)

*Figure 2: One damage of each drawn family in its magnified diagnostic view at 5 m, healthy against damaged under one display stretch, with the truth mask outlined and the difference amplified eight times: a 1.25 mm crater on segment C3 (the healthy mirror reflects black space), a 2.19 mm perforation in sunshield layer 1, and a 100 mm tear whose 7.7 um opening has no pixel here, so the change around it is the cut film's shading, a named meshing gap.*

## This Week's Milestones

<!-- weekly:this_week -->
| Task | Completed | Due | Assigned To | Notes |
| ----- | :---: | :---: | ----- | ----- |
| **G1-08 Inspector validated package** | No | Oct 2 | Michal Maciejewski, Arthur Perotti | VERITAS H v6 was updated in place on Oct 2 with task-sized floodlights: 162.10 kg wet, judge 35 of 35, notebook 17 of 17, Group 3 receiving load with 0 composition errors (D-apmc5-288); inspector specification v1.1 adds the 8 to 14 um LWIR camera and re-pins the Group 2 register with 0 problems (D-apmc5-349, D-apmc5-527). **Missing:** the acceptance record against the v6 package and the v1.1 freeze. **Next:** Michal records the acceptance and freezes v1.1 by Oct 13. |
| **G1-22 frame bundle, G1-23 fixtures, G1-26 thermal pilot, physics findings** | Partially | Oct 2 | Michal Maciejewski, Arthur Perotti | G1-22 joint fixtures merged as the dynamics reference (request 147): 474 cases converge within 7.07e-13 m over 3600 s. G1-26 model selection merged with request 112, and Michal reproduced the resolving-grid run (job 10905), transient departure 2.99e-4 of the 0.01 bar. **Missing:** G1-23 camera fixtures; G1-26 seal, finding and thermal_model publication; physics findings indexed (OI-03). **Next:** thermal_model v1 and the v1.1 freeze by Oct 13. |
| **G1-24 and G1-12S fault pilot** | Yes | Oct 2 | Arthur Perotti, Chenchen Shen | Published Oct 5 as JWST anomaly scenes v1, three days after the Oct 2 date: 26 true-scale scenes over JWST v2 with 55 drawn damages, 885 masks, labelled USD roots (29 of 29 overlay checks) and the whole-telescope LWIR atlas; fault pack v2 merged with request 148 (179 of 182 gates). The fault pack asset itself waits on sealing its render buffers (task row G1-24). |
| **Scene v2 and the Roman mission pilot (G1-09, G1-25, G1-29)** | No | Oct 9 | Swapnil Daingade, Arthur Perotti | Swapnil assembled a scene v2 candidate in his clone on Oct 6 with target, scenario and lighting variant sets and the inspector at standoff, plus the OI-16 normal-map check (D-sdaingade-001). **Missing:** the request, its gate run and the publication; the Roman mission pilot. **Next:** Swapnil opens the request by Oct 9; publication Oct 13. |
| **Paired pilot, drill 1, optics report, v2 guide (G1-27, G1-19, G1-11S, G1-16)** | No | Oct 16 | Sarthak Baral, Michal Maciejewski, Seema Kavatkar | Due Oct 16; on schedule. **Missing:** the G1-27 paired pilot, G1-19 drill 1, the G1-11S optics report and the G1-16 v2 guide. **Next:** paired pilot in the Oct 14 window; drill Oct 12 to 16. |
| **G1-06 and G1-14 pre-fix re-gate (OI-02)** | Yes | Oct 9 | Sarthak Baral | Merged Oct 7 (request 152), run of record job 11451 at 11 of 11: of 11 packages certified by pre-fix code, the six sealed v1.2 copies describe their own root; v1.1 and its three replaced siblings were rendered from a stage without the bus surface layer, and Roman v0.1 cannot be rendered by a member. All five are already superseded, so no version is owed (D-sbaral-022, D-sbaral-027, D-sbaral-029). |
| **G1-04 render categories (OI-05)** | Yes | Oct 2 | Chenchen Shen, Seema Kavatkar | Merged Oct 7 (request 153): every capture is labelled mission, variation or presentation, a mission export refuses presentation light, and the gallery fill is a presentation layer, matching the baseline on all six views (job 12138, D-apmc5-531); full-mode validation 6 of 6 (D-cshen-005). |
| **G1-06 named checks in the release gate** | Partially | Oct 9 | Sarthak Baral | Five named checks (fault truth, target adapter, mission frames, telemetry schema, provenance) and their rejecting fixtures are in draft requests 167 and 168 as GATE-09; all 26 anomaly scenes pass fault truth; scene v2 passes 3 of 5 and Roman v3 2 of 4 judged (D-sbaral-032 to D-sbaral-037). **Missing:** the mission contract and inspector specification refrozen on the current releases, then the proof run. **Next:** refreeze by Oct 13, then a full gate run. |
| **G1-28 no private folders in published trees** | Yes | Oct 9 | Arthur Perotti | Merged Oct 3 and Oct 5 (requests 155 and 156): the layout gate refuses any published tree that names a private folder, and the package baseline was cleaned to zero findings. |
| **G1-29 observatory demo fixes** | Yes | Oct 2 | Arthur Perotti | Merged Oct 1 and Oct 2 (requests 139, 140, 146): transport and layout, director controls operable at launch, and in-place repair of a member's session; the anomaly scenes are listed in the demo menu once current (D-apmc5-530). |
<!-- /weekly:this_week -->

## Next Week's Milestones

<!-- weekly:next_week -->
| Task | Due Date | On Track? | Assigned To | Notes |
| ----- | :---: | :---: | ----- | ----- |
| **G1-09 scene v2 request, gate and publication** | Oct 13 | <span class="status status-partial">YELLOW</span> | Swapnil Daingade, Arthur Perotti | **Missing:** the request for the Oct 6 candidate, its release gate run and the publication. **Next:** Swapnil pushes and opens the request Oct 9; gate and publication by Oct 13. |
| **G1-06 named checks merged on refrozen contracts** | Oct 13 | <span class="status status-partial">YELLOW</span> | Sarthak Baral, Michal Maciejewski | **Missing:** mission contract and inspector specification frozen on JWST v2 and Roman v3, so GATE-09 can pass. **Next:** refreeze, then Sarthak's test-mode and full gate runs and the merge of requests 167 and 168. |
| **G1-24 fault pack v2 publication** | Oct 13 | <span class="status status-partial">YELLOW</span> | Arthur Perotti, Chenchen Shen | **Missing:** 24.0 GB of render buffers the pack reduces, unsealed because the records pool had 15.9 GB free on Oct 5. **Next:** seal the buffers once the pool has room, rerun the pack from sealed records, publish fault_pack v2. |
| **G1-12S anomaly scenes realism pass** | Oct 16 | <span class="status status-met">GREEN</span> | Arthur Perotti, Chenchen Shen | **Missing:** flagship rerun under the leaf LWIR rule, healthy film normals carried onto the cut tear film, sourced mirror temperatures for crater LWIR. **Next:** combined rerun and a v2 candidate keeping every label id. |
| **G1-26 thermal model publication** | Oct 13 | <span class="status status-met">GREEN</span> | Michal Maciejewski | **Missing:** sealed run d9e2a6, the lumped thermal finding, the claims registry repointed. **Next:** Michal requests thermal_model v1 after the seal. |
| **G1-08 acceptance record and inspector specification v1.1 freeze** | Oct 13 | <span class="status status-partial">YELLOW</span> | Michal Maciejewski, Arthur Perotti | **Missing:** the acceptance record against v6 and the camera fixtures for the v1.1 LWIR camera. **Next:** record, fixtures and freeze by Oct 13. |
| **Paired pilot, drill 1, optics report, v2 guide (G1-27, G1-19, G1-11S, G1-16)** | Oct 16 | <span class="status status-partial">YELLOW</span> | Sarthak Baral, Michal Maciejewski, Seema Kavatkar | **Missing:** all four deliverables. **Next:** paired pilot in the Oct 14 window, drill Oct 12 to 16, optics report and v2 guide Oct 16. |
<!-- /weekly:next_week -->

## Task Status

Every task card of the group plan, done ones included. Done means every deliverable of the card is delivered and only maintenance remains; an open card's notes state what is missing and the next step.

<!-- weekly:tasks -->
| Task | Status | Due | Assigned To | Notes |
| ----- | :---: | :---: | ----- | ----- |
| **G1-01 Texture conversion** | <span class="status status-met">Done</span> | Sep 18 | Swapnil Daingade | Credited; evidence-index extension merged with request 67. |
| **G1-02 Target hierarchy** | <span class="status status-met">Done</span> | Aug 28 | Swapnil Daingade | Credited; only interface updates with scene v2 remain, Oct 9. |
| **G1-03 Labels and zones** | <span class="status status-partial">Partially</span> | Oct 16 | Chenchen Shen | Contract revision 4 published; the anomaly scenes add damage labels on every damaged subtree beside the class labels, keyed to the frozen damage label map. **Missing:** flown encounters near the 22.52 m survey zones. **Next:** two recorded encounters by Oct 16; compatibility review Nov 6. |
| **G1-04 Physical-scale lighting** | <span class="status status-partial">Partially</span> | Oct 16 | Michal Maciejewski | Render categories merged Oct 7 (request 153): mission, variation and presentation captures labelled, a mission export guarded, gallery fill a presentation layer. **Missing:** mission lighting presets and the calibration handoff. **Next:** presets to Chi Chun Siu and Arturo M. Gamboa by Oct 16. |
| **G1-05 Material library** | <span class="status status-met">Done</span> | Sep 25 | Michal Maciejewski | Ranges merged (request 81, job 7555, bundle r9); audit complete. |
| **G1-06 Acceptance gate** | <span class="status status-partial">Partially</span> | Oct 13 | Sarthak Baral | Pre-fix re-gate merged (request 152); five named checks in draft requests 167 and 168 as GATE-09, scene v2 3 of 5 and Roman v3 2 of 4 judged. **Missing:** contracts refrozen on the current releases; merge and proof run. **Next:** refreeze, gate run and merge by Oct 13. |
| **G1-07 Scene release v1.1** | <span class="status status-met">Done</span> | Sep 18 | Arthur Perotti | Published as v1.1 and in bundle revision 10; our consumer-view load passes. |
| **G1-08 Inspector microsat v2** | <span class="status status-partial">Partially</span> | Oct 13 | Michal Maciejewski | v6 updated in place Oct 2 with task-sized floodlights (162.10 kg wet, judge 35 of 35); LWIR camera drafted in specification v1.1. **Missing:** the acceptance record against v6. **Next:** record it and freeze v1.1 by Oct 13. |
| **G1-09 Scene release v2** | <span class="status status-partial">Partially</span> | Oct 13 | Swapnil Daingade | A candidate with target, scenario and lighting variant sets was assembled in Swapnil's clone on Oct 6, with the normal-map check. **Missing:** request, gate run, publication. **Next:** request Oct 9; publish by Oct 13. |
| **G1-10S Epoch environment** | <span class="status status-partial">Partially</span> | Oct 9 | Michal Maciejewski | Flight stages v5 published and reproducible (run 4e2b79, 8 of 8). **Missing:** the Roman arc before Sep 5, which needs a 90 minute grid broken at six impulsive events (D-apmc5-242). **Next:** the stage revision with the Oct 9 stable package. |
| **G1-11S Measured optics v2** | <span class="status status-partial">Partially</span> | Oct 16 | Michal Maciejewski | Run and matched cost merged. **Missing:** tolerance from an accumulating anchor; report. **Next:** rerun; report Oct 16; decision Oct 23. |
| **G1-12S Anomaly variants** | <span class="status status-partial">Partially</span> | Oct 23 | Arthur Perotti, Chenchen Shen | JWST anomaly scenes v1 published Oct 5: craters, perforations, tears and a segment figure from SPH and peridynamic runs, 26 scenes, 55 drawn damages, labels, masks and atlas; UV, MLI loss and leak plumes not drawn, each with its reason. **Missing:** the realism pass and the complete visual family. **Next:** leaf-rule rerun and tear film fix by Oct 16; complete family Oct 23. |
| **G1-13 Final scene release** | <span class="status status-not-met">Not started</span> | Oct 23 | Arthur Perotti | **Missing:** the final scene package. **Next:** assembly Oct 19 to 23; freeze Nov 6. |
| **G1-14 Validation renders** | <span class="status status-partial">Partially</span> | Oct 13 | Sarthak Baral | Re-gate settled the pre-fix sets: v1.1's validation frames do not describe its package, and it is superseded, so no new set is owed. **Missing:** the v2 validation set. **Next:** v2 set with the scene v2 publication by Oct 13; cost update to Justin Wei Oct 16. |
| **G1-15S Hero renders** | <span class="status status-not-met">Not started</span> | Nov 2 | Sarthak Baral | **Missing:** shot plan and hero renders. **Next:** preparation from Nov 2; the lane film is candidate material. |
| **G1-16 Documentation** | <span class="status status-partial">Partially</span> | Oct 16 | Seema Kavatkar | Oct 8 report, open items and notebook map merged with this request. **Missing:** reader-ready v2 guide. **Next:** guide to Crystal and David Oct 16. |
| **G1-17 LOD fidelity study** | <span class="status status-partial">Partially</span> | Oct 16 | Swapnil Daingade | Baseline credited. **Missing:** diagnostic sensitivity report. **Next:** recommendation to Yi-wei, Arturo and Justin Oct 16. |
| **G1-18 Render regression** | <span class="status status-partial">Partially</span> | Oct 9 | Sarthak Baral | Suite merged (request 66); golden v2 published. **Missing:** mission extension, gate wiring. **Next:** wire into the gate by Oct 9. |
| **G1-19 Reconstruction drills** | <span class="status status-partial">Partially</span> | Oct 16 | Sarthak Baral | Historical drills credited. **Missing:** new-scope JWST replay. **Next:** drill Oct 12 to 16; Roman replay Oct 23. |
| **G1-21 Mission contract** | <span class="status status-met">Done</span> | Sep 25 | Arthur Perotti | Contract v1 and v1.1 published in bundle revision 10 (request 76); 39 of 39 quantities, 4 of 4 scenarios; the astrodynamics review gap is recorded. Complete on publication. |
| **G1-22 Frame reference** | <span class="status status-met">Done</span> | Oct 2 | Michal Maciejewski | frame_reference v1 published; the Oct 2 joint fixtures merged as the dynamics reference (request 147): 474 cases, convergence within 7.07e-13 m. |
| **G1-23 Sensor specification** | <span class="status status-partial">Partially</span> | Oct 13 | Michal Maciejewski | Range and force fixtures delivered in the dynamics reference; LWIR camera (640 by 512, 8 to 14 um) drafted in specification v1.1 with a 4.29 mm pixel at 5 m. **Missing:** camera fixtures; v1.1 freeze. **Next:** fixtures and freeze by Oct 13. |
| **G1-24 Fault pack** | <span class="status status-partial">Partially</span> | Oct 13 | Arthur Perotti, Chenchen Shen | Fault pack v2 merged Oct 5 (request 148): 31 families from NASA sources and GPU physics, 179 of 182 gates, 1,884 masks, 376 pairs, walkthrough 155 of 155 digests; its scenes are published. **Missing:** fault_pack v2 publication, held on 24.0 GB of unsealed buffers; owner reviews CP4 to CP6. **Next:** seal and publish by Oct 13; full pack Oct 23. |
| **G1-25 Target adapter** | <span class="status status-partial">Partially</span> | Oct 9 | Swapnil Daingade | Roman v3 published (release gate 8 of 8, record 03ca0f); adapter schema v1.1 in request 121. **Missing:** integrated target-swap pilot. **Next:** pilot on the frozen adapter Oct 9. |
| **G1-26 Thermal telemetry** | <span class="status status-partial">Partially</span> | Oct 13 | Michal Maciejewski | Lumped model selection merged Oct 1 (request 112); resolving-grid run reproduced by Michal (job 10905), departure 2.99e-4 of the 0.01 bar to a 16 s step. **Missing:** seal, finding, thermal_model v1. **Next:** Michal publishes by Oct 13. |
| **G1-27 Renderer alignment** | <span class="status status-partial">Partially</span> | Oct 16 | Sarthak Baral | No RTX mode rasterizes (26 of 26 lanes trace, job 8248); Storm and nvdiffrast rasterize and pass the fixtures on JWST v2 and Roman v3; rasterized_arm v1 published. **Missing:** the paired pilot. **Next:** pilot Oct 14 in the weekly large window. |
| **G1-28 Provenance and custody** | <span class="status status-partial">Partially</span> | Oct 23 | Seema Kavatkar | Private-folder gate and baseline cleanup merged (requests 155, 156); retired Roman v0.1 and flight stages v1 to v3 still compose a private layer, current versions do not. **Missing:** licence and source decision; the weeks 1 to 6 producing runs. **Next:** source review Oct 23. |
| **G1-29 Integrated handoff** | <span class="status status-partial">Partially</span> | Oct 16 | Seema Kavatkar | Observatory demo fixes merged (requests 139, 140, 146); observatory v3 is current. **Missing:** the integration bundle; reproduction records for 12 versions. **Next:** bundle with scene v2 by Oct 16. |
| **G1-30 Research evidence** | <span class="status status-partial">Partially</span> | Sep 18 | Seema Kavatkar | Claims registry merged and published (request 123). **Missing:** evidence design. **Next:** evidence design to David W. Trott Oct 23. |
<!-- /weekly:tasks -->

## Handoff Status

<!-- weekly:handoffs -->
Locations: assets/ is /data/shared/assets/ and package/ is /data/groups/digital_twin/, the published package after merge.

| Task | Handoff | Due Date | Assigned To | Location | Notes |
| ----- | :---: | :---: | ----- | ----- | ----- |
| **H-03 Instrument and observation schema, VERITAS H inspector (G1-23, G1-08)** | Partially | Sep 25, Oct 13 | Michal Maciejewski, Arthur Perotti | assets/digital_twin/inspector_microsat_v2/; package/interface/v2/inspector_spec_v1.yaml and pixel_footprint_v1.csv | v6 updated in place Oct 2 (D-apmc5-288); specification v1.1 drafted with the LWIR camera and a change notice to Groups 2 and 3. **Missing:** the v1.1 freeze with its camera fixtures. **Next:** freeze and publish with the inspector package by Oct 13. |
| **H-04 Fault taxonomy and event truth (G1-24, G1-12S)** | Partially | Sep 25, Oct 2, Oct 13 | Chenchen Shen | assets/digital_twin/jwst_anomaly_scenes/versions/v1 (published); assets/digital_twin/fault_pack/ (after its buffers are sealed) | Anomaly scenes, labels, masks and atlas published Oct 5; fault pack v2 merged with its registries v3. **Missing:** the fault_pack v2 asset. **Next:** seal the 24.0 GB of buffers, rerun from sealed records and publish by Oct 13. |
| **JWST anomaly scenes for Group 2 data generation and Group 3 inspection (G1-12S, G1-24)** | Yes | Oct 2 | Arthur Perotti, Chenchen Shen | assets/digital_twin/jwst_anomaly_scenes/versions/v1 | Published Oct 5 from sealed records at commit be51c7be: 26 scenes, 55 drawn damages, label table and 885 masks, labelled USD roots, atlas, LWIR under both rules and the detection matrix. |
| **H-02 dynamics reference fixtures for G2-03 and G3-05 (G1-22)** | Yes | Oct 2 | Arthur Perotti | package/docs/handoffs/dynamics_reference_v1 | Merged Oct 2 (request 147) on frame_reference v1: 474 reference cases, burn and attitude fixtures, a 27-line error budget. |
<!-- /weekly:handoffs -->

## Risk & Issue History

<!-- weekly:risks -->
| Task | Issue | Assigned To | Date |
| ----- | ----- | ----- | :---: |
| **G1-22, G1-26** | The G1-26 model sheet, due Sep 25, merged Oct 1 and reproduces on the resolving grid, but thermal_model v1 is not yet published; the anomaly scenes' CP3 sunshield model carries its layer 5 bracket as a named gap. | Michal Maciejewski | 2026-09-26 |
| **G1-27, G1-18** | RTX Real-Time is selectable with its launch flag and costs the same as Real-Time 2.0 (job 7746); whether it rasterizes is unproven, so naming the gap R2P is a program decision. | Sarthak Baral | Sep 12 |
| **G1-22, G1-23, G1-26** | Four physics experiments (microgravity, force and attitude, deployment, thermal optics) have no findings indexed to task cards. | Michal Maciejewski | Sep 12 |
| **G1-21, G1-29** | Transfer propulsion is outside project scope; the VERITAS mission replays archived masses as a display trajectory, not a navigation solution. | Michal Maciejewski | Sep 22 |
| **G1-25** | The Roman source is a 2015 outreach model; its deviations are in a published discrepancy card, correction decision due October 23. | Michal Maciejewski, Swapnil Daingade | Sep 08 |
| **G1-24** | The fault pack v2 asset is held: the pack reduces 24.0 GB of render buffers the sealed scene records do not carry, and the records pool had 15.9 GB free on Oct 5. | Arthur Perotti | 2026-10-05 |
| **G1-06, G1-21, G1-23** | GATE-09 is red on scene v2 and Roman v3 until the mission contract names the current releases and the inspector specification is refrozen on the current register. | Sarthak Baral, Michal Maciejewski | 2026-10-07 |
| **G1-12S, G1-24** | Path-traced renders are not bit-reproducible here (82 of 346 RGB buffers identical on a clean re-render), so a label at its contrast threshold carries render-noise uncertainty; the tear film shading change outside its mask would teach a difference-image detector the meshing defect. | Arthur Perotti, Chenchen Shen | 2026-10-05 |
<!-- /weekly:risks -->

## Additional Information

Each damage family starts from a NASA source and a physics run of record. Craters come from SPH impacts at the C3 micrometeoroid energy and at laboratory energy, calibrated against the test-condition crater; their displacement field and coating classes (intact, delaminated, exposed substrate, spall, impactor residue) become the crater geometry and its labels. Perforations come from SPH impacts on the sunshield film at the once-per-1, 10 and 100-year energies of the impact environment, and tears from a peridynamic Kapton film at its design tension, arrested between rip-stop strips. The damage is added in its own layers and never edits the base scene, and the label map is append-only, so a new version keeps every label id. A clean re-render of the flagship matched 381 of 384 scene files and agreed on all 315 observability verdicts and all 38 LWIR windows, but only 82 of 346 path-traced RGB buffers were byte-identical, so a label at its contrast threshold carries render-noise uncertainty.

The labels distinguish three states: below resolution (the footprint is smaller than the resolvable size), unresolved (large enough and in frame, but its change stays under the contrast threshold) and visible, the only observable positive for an image-only detector. Difference images are not labels: the cut film around each tear shades differently from healthy film over a patch much larger than its opening, so a detector trained on differences would learn that meshing gap, which a v2 of the scenes fixes by carrying the healthy normals onto the cut film. UV is not modelled, MLI loss is not drawn on JWST because its damage model is fitted to Hubble blankets, and the leak plume is carried as truth without an RGB or LWIR signature. The fault pack asset is held because the scene records keep each render's PNG but not the 2,599 buffers the pack reduces, so a rerun from sealed records finds no pairs.

Beside the anomaly work, the pre-fix re-gate (11 of 11) found that JWST v1.1, its three replaced siblings and Roman v0.1 do not describe the root they shipped, and all five are already superseded. Render categories now label every capture as mission, variation or presentation, and the gallery fill matches its baseline on all six views. The release gate gained five named checks: all 26 anomaly scenes pass fault truth, and scene v2 passes 3 of 5 and Roman v3 2 of 4. The dynamics reference converges within 7.07e-13 m over 474 cases, and the resolving-grid thermal run holds the transient departure at 2.99e-4 of its 0.01 bar.

This week's package carries 12 videos (four built this week from the release atlas and the fault pack's physics media, and eight SPH and peridynamic run films) and 72 alternative figures beside the five below. The week's notebook map lists every notebook by task.

![](assets/2026-10-08/f03_crater_physics.png)

*Figure 3: The physics behind a crater: SPH impact runs at the C3 micrometeoroid energy (top) and the laboratory energy (bottom) give each crater's surface displacement, its coating classes (intact, delaminated, exposed substrate, spall, impactor residue) and its radial profile, which the scene turns into geometry and labels.*

![](assets/2026-10-08/f04_crater_true_scale.png)

*Figure 4: What the inspector camera sees of crater A0501 at true scale: nothing from the 25 m survey, where a pixel spans 10.8 mm; a few pixels of relief at the 5 m close-up, where a pixel spans 1.08 mm; and the crater resolved only in the magnified diagnostic view; the labels record each view as below resolution, visible or resolved accordingly.*

![](assets/2026-10-08/f05_detection_matrix.png)

*Figure 5: Which channel shows each of the 19 flagship damages at which range: the inspector RGB camera at the 25 m survey and 5 m close-up, the magnified diagnostic view, and the LWIR camera under the run-of-record and leaf temperature rules; green is observable, amber present but below resolution or contrast, grey without a sourced temperature.*
