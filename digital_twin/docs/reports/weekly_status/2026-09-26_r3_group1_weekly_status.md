# Weekly Capstone Project Status Report

<!-- weekly:meta -->
| Report Date | Capstone Project Team |
| ----- | ----- |
| **September 26, 2026** | Digital Twin and Asset Benchmark (Group 8) |
<!-- /weekly:meta -->

## Overall Status Summary

This report describes Group 1's status as of September 26. This revision applies the owner's rule that a task or handoff is complete once its deliverable is published to the shared assets: no receipt, acceptance or sign-off from Group 2 or Group 3 is a condition any more, because the teams never wait on each other. Ten Group 1 requests merged since the September 24 report, and the headline is **the September 25 freeze is delivered**: the mission contract, sensor specification, pixel footprint, target adapter schema and label and zone contract revision 4 merged with requests 76 and 78 and are published together in handoff bundle revision 10, beside the material randomization ranges (request 81) and the regression suite. With it the G1-21 mission contract is done, and the H-01 scene and adapter, the H-01a observatory demo and the G1-03 contract handoffs are made; 5 of 29 cards are done and 3 of 7 handoffs made. The fault registry stays at taxonomy until we freeze its values with the October 2 pilot. The G1-27 render study answered half of its open question on an unshared card: RTX Real-Time is selectable once its launch flag is set, and both fast lanes deliver a frame 4.6 to 4.7 times faster than the path tracer, differing most on the gold mirror and sunshield. Whether the fast lane rasterizes is unproven, so naming the gap rasterized-to-path-traced is now a program decision.

We closed the review risk and, with this rule, the sign-off risk and its open item, and opened two. The G1-22 frame reference bundle and the G1-26 thermal model selection were due September 25 and have not started, and the four physics experiments still have no findings, so the October 2 physics fixtures are at risk. The freeze and the published handoffs are **GREEN**, the fault values **YELLOW**, the October 2 pilot is **RED** for physics and **YELLOW** for faults and sensors, and scene v2 and the October 16 studies are **GREEN** to **YELLOW** on schedule. The week's reports, figures, documents and the lane film ship as one compressed package in the shared assets. The owner of every open item and the steps to close it are in the [open items document](../open_items.md).

![](assets/2026-09-26/f01_three_render_lanes.png)

![](assets/2026-09-26/f02_three_lanes_sunshield.png)

*Figure 1 & 2: A JWST mirror close-up (top) and sunshield close-up (bottom), each rendered in the three lanes of job 7746 at identical camera, exposure and 128 samples: path tracer, RTX Real-Time and Real-Time 2.0 from left to right. The path tracer keeps the gold light bounced into shadow that both fast lanes drop; across the twelve views the fast lanes take 0.150 and 0.143 s of renderer time against 2.540 s, and differ from it by 10.54 and 7.35 of 255 at the median view.*

## This Week's Milestones

<!-- weekly:this_week -->
| Task | Completed | Due | Assigned To | Notes |
| ----- | :---: | :---: | ----- | ----- |
| **G1-21, G1-23, G1-24, G1-25 September 25 freeze** | Partially | Sep 25 | Arthur Perotti, Michal Maciejewski, Swapnil Daingade, Chenchen Shen | Merged Sep 25 (request 76) and published in bundle revision 10; the mission contract, sensor specification and adapter schema are complete on publication. **Missing:** the fault registry's values and sample budgets, still at taxonomy. **Next:** Chenchen freezes and publishes them with the Oct 2 pilot. |
| **G1-03 Label and zone contract revision 4** | Yes | Sep 25 | Chenchen Shen | Revision 4 merged Sep 25 (request 78) and published with bundle revision 10; 57 of 57 gates, 27.41 m clearance against 5.0 m. Complete on publication; the flown encounters near the survey zones continue on the task row. |
| **G1-05 Material randomization ranges** | Yes | Sep 25 | Michal Maciejewski | Merged Sep 25 (request 81); job 7555 green MR-01 to MR-09; JWST Kapton and MLI upper roughness narrowed to 0.354 and 0.495; bundle revision 9. |
| **G1-27 Render mode probe, paired lanes and lane film** | Partially | Oct 2 | Sarthak Baral | Merged Sep 26 (requests 88 and 90); job 7746 lanes and job 7770 film. **Missing:** projection and depth fixtures; proof of whether RTX Real-Time rasterizes. **Next:** fixtures to Chi Chun Siu and Justin Wei by Oct 2. |
| **G1-11S Matched cost measurement** | Partially | Oct 16 | Michal Maciejewski | Merged Sep 25 (request 79): v2 detail at 0.989 of v1 renderer time, inside the noise floor. **Missing:** the tolerance re-derived with an accumulating anchor. **Next:** rerun; comparison report Oct 16. |
| **G1-29 Observatory and VERITAS demo on main** | Yes | Oct 9 | Arthur Perotti | Requests 77, 82 and 72 merged Sep 25 and the observatory is published: Director proof, surveys, film, observatory on Roman v0.2; our receiving test passes from a non-owner account. Complete on publication. |
| **G1-28 Evidence index and close-out figures** | Yes | Sep 25 | Seema Kavatkar | Requests 67 and 80 merged Sep 25; the index was rebuilt Sep 26 with every card and build-time digests. |
| **G1-16 Weekly report, open items and notebook map** | Yes | Sep 25 | Seema Kavatkar, Arthur Perotti | Merged Sep 25 (request 83); every member reads them at the published group root. |
<!-- /weekly:this_week -->

## Next Week's Milestones

<!-- weekly:next_week -->
| Task | Due Date | On Track? | Assigned To | Notes |
| ----- | :---: | :---: | ----- | ----- |
| **G1-08 Inspector validated package** | Oct 2 | <span class="status status-met">GREEN</span> | Michal Maciejewski, Arthur Perotti | **Missing:** the Oct 2 acceptance record. **Next:** Michal records it against the published v6 package and its 5 of 5 fixtures and publishes it with the package. |
| **G1-22 frame bundle, G1-23 fixtures, G1-26 thermal pilot, physics findings** | Oct 2 | <span class="status status-not-met">RED</span> | Michal Maciejewski | **Missing:** the G1-22 bundle and G1-26 model selection (due Sep 25), all fixtures, four findings. **Next:** Michal writes the bundle and model sheet first, then fixtures by Oct 2. |
| **G1-24 and G1-12S fault pilot** | Oct 2 | <span class="status status-partial">YELLOW</span> | Chenchen Shen | **Missing:** sunshield tear and micrometeoroid injection, paired renders, frozen values and sample budgets. **Next:** Chenchen implements both, freezes the values and publishes the pilot Oct 2. |
| **Scene v2 and the Roman mission pilot (G1-09, G1-25, G1-29)** | Oct 9 | <span class="status status-partial">YELLOW</span> | Swapnil Daingade, Arthur Perotti | **Missing:** the v2 assembly and its gate run. **Next:** Swapnil assembles once the Oct 2 fault pilot and inspector acceptance land; gate by Oct 9. |
| **Paired pilot, drill 1, optics report, v2 guide (G1-27, G1-19, G1-11S, G1-16)** | Oct 16 | <span class="status status-met">GREEN</span> | Sarthak Baral, Michal Maciejewski, Seema Kavatkar | **Missing:** drill 1, the optics report, the v2 guide and the paired pilot. **Next:** drill Oct 12 to 16; guide to Crystal and David Oct 16. |
<!-- /weekly:next_week -->

## Task Status

Every task card of the group plan, done ones included. Done means every deliverable of the card is published and only maintenance remains; no card waits on another group's receipt or sign-off. An open card's notes state what is missing and the next step.

<!-- weekly:tasks -->
| Task | Status | Due | Assigned To | Notes |
| ----- | :---: | :---: | ----- | ----- |
| **G1-01 Texture conversion** | <span class="status status-met">Done</span> | Sep 18 | Swapnil Daingade | Credited; evidence-index extension merged with request 67. |
| **G1-02 Target hierarchy** | <span class="status status-met">Done</span> | Aug 28 | Swapnil Daingade | Credited; only interface updates with scene v2 remain, Oct 9. |
| **G1-03 Labels and zones** | <span class="status status-partial">Partially</span> | Oct 2 | Chenchen Shen | Contract revision 4 merged and published (request 78). **Missing:** flown encounters near the 22.52 m survey zones. **Next:** two recorded encounters by Oct 2; compatibility review Nov 6. |
| **G1-04 Physical-scale lighting** | <span class="status status-partial">Partially</span> | Oct 2 | Michal Maciejewski | Base credited. **Missing:** mission lighting presets and calibration handoff. **Next:** to Chi Chun Siu and Arturo M. Gamboa by Oct 2. |
| **G1-05 Material library** | <span class="status status-met">Done</span> | Sep 25 | Michal Maciejewski | Ranges merged (request 81, job 7555, bundle r9); audit complete. |
| **G1-06 Acceptance gate** | <span class="status status-partial">Partially</span> | Oct 9 | Sarthak Baral | Gate extensions merged (requests 63, 76). **Missing:** pre-fix releases re-gated; v2 gate. **Next:** re-gate them (OI-02) by Oct 9. |
| **G1-07 Scene release v1.1** | <span class="status status-met">Done</span> | Sep 18 | Arthur Perotti | Published as v1.1 and in bundle revision 10; our consumer-view load passes. |
| **G1-08 Inspector microsat v2** | <span class="status status-partial">Partially</span> | Oct 2 | Michal Maciejewski | v6 published Sep 24 with fixtures. **Missing:** the Oct 2 acceptance record. **Next:** record it against the v6 package. |
| **G1-09 Scene release v2** | <span class="status status-not-met">Not started</span> | Oct 9 | Swapnil Daingade | **Missing:** scene v2 assembly, gate run, pilot bundle. **Next:** assemble once the Oct 2 inputs land; publish Oct 9. |
| **G1-10S Epoch environment** | <span class="status status-partial">Partially</span> | Oct 2 | Michal Maciejewski | flight_stages_v4 composes Roman v0.2. **Missing:** epoch fixtures, validation. **Next:** fixtures to Haibin Zhang Oct 2; module Oct 9. |
| **G1-11S Measured optics v2** | <span class="status status-partial">Partially</span> | Oct 16 | Michal Maciejewski | Run and matched cost merged. **Missing:** tolerance from an accumulating anchor; report. **Next:** rerun; report Oct 16; decision Oct 23. |
| **G1-12S Anomaly variants** | <span class="status status-partial">Partially</span> | Oct 2 | Chenchen Shen | Insulation variant injects. **Missing:** tear and micrometeoroid variants; paired renders. **Next:** pilot to Yaimara and Arturo Oct 2. |
| **G1-13 Final scene release** | <span class="status status-not-met">Not started</span> | Oct 23 | Arthur Perotti | **Missing:** the final scene package. **Next:** assembly Oct 19 to 23; freeze Nov 6. |
| **G1-14 Validation renders** | <span class="status status-partial">Partially</span> | Oct 9 | Sarthak Baral | v1.1 set retained. **Missing:** v2 renders; re-gated older sets. **Next:** v2 set Oct 9; cost update to Justin Wei Oct 16. |
| **G1-15S Hero renders** | <span class="status status-not-met">Not started</span> | Nov 2 | Sarthak Baral | **Missing:** shot plan and hero renders. **Next:** preparation from Nov 2; the lane film is candidate material. |
| **G1-16 Documentation** | <span class="status status-partial">Partially</span> | Oct 16 | Seema Kavatkar | Reports, open items and notebook map merged. **Missing:** reader-ready v2 guide. **Next:** guide to Crystal and David Oct 16. |
| **G1-17 LOD fidelity study** | <span class="status status-partial">Partially</span> | Oct 16 | Swapnil Daingade | Baseline credited. **Missing:** diagnostic sensitivity report. **Next:** recommendation to Yi-wei, Arturo and Justin Oct 16. |
| **G1-18 Render regression** | <span class="status status-partial">Partially</span> | Oct 9 | Sarthak Baral | Suite merged (request 66); golden v2 published. **Missing:** mission extension, gate wiring. **Next:** wire into the gate by Oct 9. |
| **G1-19 Reconstruction drills** | <span class="status status-partial">Partially</span> | Oct 16 | Sarthak Baral | Historical drills credited. **Missing:** new-scope JWST replay. **Next:** drill Oct 12 to 16; Roman replay Oct 23. |
| **G1-21 Mission contract** | <span class="status status-met">Done</span> | Sep 25 | Arthur Perotti | Contract v1 and v1.1 published in bundle revision 10 (request 76); 39 of 39 quantities, 4 of 4 scenarios; the astrodynamics review gap is recorded. Complete on publication. |
| **G1-22 Frame reference** | <span class="status status-partial">Partially</span> | Sep 25 | Michal Maciejewski | Prior frames and star alignment reused. **Missing:** reference bundle (overdue), fixtures. **Next:** bundle to Haibin Zhang; fixtures Oct 2. |
| **G1-23 Sensor specification** | <span class="status status-partial">Partially</span> | Oct 2 | Michal Maciejewski | Specification and footprint published in bundle revision 10. **Missing:** camera, range and force fixtures. **Next:** fixtures by Oct 2. |
| **G1-24 Fault pack** | <span class="status status-partial">Partially</span> | Oct 2 | Chenchen Shen | Registry and injector merged and published at taxonomy. **Missing:** two visual families; frozen values and sample budgets; pilot. **Next:** Chenchen publishes the pilot Oct 2. |
| **G1-25 Target adapter** | <span class="status status-partial">Partially</span> | Oct 9 | Swapnil Daingade | Adapter frozen and published; Roman v0.2 published. **Missing:** mission target configurations. **Next:** configurations Oct 9. |
| **G1-26 Thermal telemetry** | <span class="status status-not-met">Not started</span> | Sep 25 | Michal Maciejewski | **Missing:** model sheet (overdue), fixtures, pilot. **Next:** write the sheet, then pilot to Chi Chun and Yaimara Oct 2. |
| **G1-27 Renderer alignment** | <span class="status status-partial">Partially</span> | Oct 2 | Sarthak Baral | Lanes and lane film merged (requests 88, 90). **Missing:** sensor fixtures; rasterization proof. **Next:** fixtures Oct 2; pilot Oct 16. |
| **G1-28 Provenance and custody** | <span class="status status-partial">Partially</span> | Oct 23 | Seema Kavatkar | Index merged and rebuilt Sep 26. **Missing:** licence and source decision; final manifest. **Next:** source review Oct 23. |
| **G1-29 Integrated handoff** | <span class="status status-partial">Partially</span> | Oct 9 | Seema Kavatkar | Observatory and bundle revision 10 published. **Missing:** the integration bundle. **Next:** publish it for Crystal and David Oct 9. |
| **G1-30 Research evidence** | <span class="status status-not-met">Not started</span> | Sep 18 | Seema Kavatkar | **Missing:** research registry (overdue) and evidence design. **Next:** registry, then evidence design to David Oct 23. |
<!-- /weekly:tasks -->

## Handoff Status

<!-- weekly:handoffs -->
Locations: assets/ is /data/shared/assets/ and package/ is /data/groups/digital_twin/, the published package after merge.

| Task | Handoff | Due Date | Assigned To | Location | Notes |
| ----- | :---: | :---: | ----- | ----- | ----- |
| **H-01 Scene and target adapter to Groups 2 and 3 (G1-07, G1-25)** | Yes | Sep 18 | Swapnil Daingade, Seema Kavatkar | assets/jwst_inspect_scene_v1_1/jwst_inspect_scene_v1_1.usda; assets/digital_twin/roman_inspect_scene_v0_2/roman_inspect_scene_v0_2.usda; assets/digital_twin/flight_stages_v4/; bundle assets/digital_twin/group1_handoff_20260925_r10/ | Published: JWST v1.1, relocatable Roman v0.2, flight_stages_v4 and the frozen adapter schema in bundle revision 10; our consumer-view load (job 7710) passes. Complete on publication. |
| **H-01a Observatory demo system to Group 3, shared with all teams (G1-29, G1-08)** | Yes | Sep 25 | Arthur Perotti | assets/digital_twin/solar_system_observatory_v1/ (the stage solar_system_observatory.usdc is linked at its root) | Published (request e688e079) and on main (requests 77, 82); our receiving test passes from a non-owner account. Complete on publication. |
| **H-02 Mission frames and physics parameters (G1-21, G1-22, G1-10S)** | Partially | Sep 25, Oct 2 | Arthur Perotti, Michal Maciejewski | package/interface/v2/mission_contract_v1.yaml; assets/digital_twin/group1_handoff_20260925_r10/interface_v2/; G1-22 bundle not yet named | Contract v1 merged and published in bundle revision 10. **Missing:** the G1-22 bundle for Haibin Zhang, due Sep 25. **Next:** Michal assembles and publishes it; fixtures Oct 2. |
| **H-03 Instrument and observation schema, VERITAS H inspector (G1-23, G1-08)** | Partially | Sep 25 | Michal Maciejewski, Arthur Perotti | assets/digital_twin/inspector_microsat_v2/; package/interface/v2/inspector_spec_v1.yaml and pixel_footprint_v1.csv | Inspector v6, specification and footprint published. **Missing:** camera, range and force fixtures. **Next:** fixtures Oct 2; tell Chi Chun Siu the published specification is e498af83, where the Group 2 reference cites abc89ed2. |
| **H-04 Fault taxonomy and event truth (G1-24, G1-12S)** | Partially | Sep 25, Oct 2 | Chenchen Shen | package/config/targets/jwst/fault_registry.yaml; assets/digital_twin/group1_handoff_20260925_r10/faults/; pilot renders not yet named | Registry published at taxonomy in bundle revision 10. **Missing:** two visual families; frozen values and sample budgets. **Next:** Chenchen freezes and publishes them with the Oct 2 pilot. |
| **G1-03 Label and zone contract** | Yes | Sep 25 | Chenchen Shen | assets/digital_twin/label_zone_contract_v1_r4/; package/interface/v2/label_zone_contract_v1.yaml | Revision 4 published Sep 25 (request 78), 57 of 57 gates. Complete on publication. |
| **G1-27 Paired render lanes and fixtures** | Partially | Oct 2 | Sarthak Baral | package/docs/findings/render_mode_naming_finding.md; package/docs/notebooks/paired_render_v1_full_5f6d2a/; package/docs/notebooks/lane_film_v1_full_0e9404/ | Finding, paired lanes and lane film merged (requests 88, 90). **Missing:** the sensor fixtures. **Next:** fixtures to Chi Chun Siu and Justin Wei by Oct 2. |
<!-- /weekly:handoffs -->

## Risk & Issue History

<!-- weekly:risks -->
| Task | Issue | Assigned To | Date |
| ----- | ----- | ----- | :---: |
| **G1-22, G1-26** | The G1-22 reference bundle and G1-26 model selection, due Sep 25, are not started; the Oct 2 fixtures depend on both. | Michal Maciejewski | 2026-09-26 |
| **G1-06, G1-14** | A September 13 release chain certified a package whose validation frames did not describe it (caught by the G1-11S pairing); the gate fixed Sep 25 renders every frame from the packaged root. | Sarthak Baral | Sep 24 |
| **G1-27, G1-18** | RTX Real-Time is selectable with its launch flag and costs the same as Real-Time 2.0 (job 7746); whether it rasterizes is unproven, so naming the gap R2P is a program decision. | Sarthak Baral | Sep 12 |
| **G1-22, G1-23, G1-26** | Four physics experiments (microgravity, force and attitude, deployment, thermal optics) have no findings indexed to task cards. | Michal Maciejewski | Sep 12 |
| **G1-04, G1-06** | Render sidecars carry no mission or presentation category; presentation fill light could reach mission data unlabelled. | Seema Kavatkar, Chenchen Shen | Sep 09 |
| **G1-21, G1-29** | Transfer propulsion is outside project scope; the VERITAS mission replays archived masses as a display trajectory, not a navigation solution. | Michal Maciejewski | Sep 22 |
| **G1-25** | The Roman source is a 2015 outreach model; its deviations are in a published discrepancy card, correction decision due October 23. | Michal Maciejewski, Swapnil Daingade | Sep 08 |
| **G1-10S, G1-22** | Flight-stage attitude is constructed, an engineering assumption in the frozen contract; the Roman arc before September 5 is unscored. | Swapnil Daingade | Sep 16 |
<!-- /weekly:risks -->

## Additional Information

The label and zone contract now states its safety verdict by distance: over the v6 JWST survey's 2,898,000 recorded solver steps the inspector's whole-body sphere keeps at least 27.41 m from every target mesh box, against the 5.0 m policy clearance, with 14.74 m of gate headroom. It covers flight outside every zone, not yet near the 22.52 m survey zones; two recorded encounters follow. Of the material ranges, two JWST upper endpoints failed their render check and were narrowed (Kapton roughness to 0.354, MLI foil to 0.495), and the fault pack injects missing insulation while sunshield tear and micrometeoroid damage are not yet representable.

The GPU numbers are measured: the paired render run held three slices of the team card with no other process on it; the flight replay renders four launches side by side at 256 samples in 92 to 96 s each (job 7526); and measured-optics v2 detail costs 0.989 of v1's renderer time, inside a 0.985 to 1.060 noise floor. Every notebook is listed by task card, with full paths, in the [notebook map](assets/2026-09-26/notebook_map.md).

![](assets/2026-09-26/f03_swept_clearance.png)

![](assets/2026-09-26/f04_material_endpoints_jwst.png)

![](assets/2026-09-26/f05_frozen_contracts.png)

*Figure 3, 4 & 5: The v6 JWST survey path with its keep-out (red) and standoff (amber) shells and clearance over every step (top); JWST material endpoints, red where the render check failed and the range was narrowed (middle); the frozen G1-21 scenarios, G1-23 footprint and G1-24 fault families (bottom).*
