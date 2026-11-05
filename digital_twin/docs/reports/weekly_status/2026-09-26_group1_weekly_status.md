# Weekly Capstone Project Status Report

<!-- weekly:meta -->
| Report Date | Capstone Project Team |
| ----- | ----- |
| **September 26, 2026** | Digital Twin and Asset Benchmark (Group 8) |
<!-- /weekly:meta -->

## Overall Status Summary

This report describes Group 1's status as of September 26. Ten Group 1 requests merged since the September 24 report, and the headline is **the September 25 freeze is on main and published**: the mission contract, sensor specification, pixel footprint, target adapter schema, label and zone contract and fault registry merged with requests 76 and 78 and travel together in handoff bundle revision 10, beside the material randomization ranges (request 81) and the regression suite. None of these files carries a recipient signature yet, and collecting them comes first, before Groups 2 and 3 build their October 2 pilots on them. The G1-27 render study answered half of its open question on an unshared card: RTX Real-Time is selectable once its launch flag is set, and both fast lanes deliver a frame 4.6 to 4.7 times faster than the path tracer, differing most on the gold mirror and sunshield. Whether the fast lane rasterizes is unproven, so naming the gap rasterized-to-path-traced is now a program decision.

We closed the review risk this week and opened two. The G1-22 frame reference bundle and the G1-26 thermal model selection were due September 25 and have not started, and the four physics experiments still have no findings, so the October 2 physics fixtures are at risk. Freeze and handoffs are **YELLOW** (merged, unsigned), the October 2 pilot is **RED** for physics and **YELLOW** for faults and sensors, and scene v2, the observatory and the October 16 studies are **GREEN** to **YELLOW** on schedule. The owner of every open item and the steps to close it are in the [open items document](../open_items.md).

![](assets/2026-09-26/f01_three_render_lanes.png)

![](assets/2026-09-26/f02_three_lanes_sunshield.png)

*Figure 1 & 2: A JWST mirror close-up (top) and sunshield close-up (bottom), each rendered in the three lanes of job 7746 at identical camera, exposure and 128 samples: path tracer, RTX Real-Time and Real-Time 2.0 from left to right. The path tracer keeps the gold light bounced into shadow that both fast lanes drop; across the twelve views the fast lanes take 0.150 and 0.143 s of renderer time against 2.540 s, and differ from it by 10.54 and 7.35 of 255 at the median view.*

## This Week's Milestones

<!-- weekly:this_week -->
| Task | Completed | Due | Assigned To | Notes |
| ----- | :---: | :---: | ----- | ----- |
| **G1-21, G1-23, G1-24, G1-25 September 25 freeze** | Partially | Sep 25 | Arthur Perotti, Michal Maciejewski, Swapnil Daingade, Chenchen Shen | Merged Sep 25 (request 76) and in bundle revision 10; contract validator 39 of 39 quantities and 4 of 4 scenarios. No recipient has signed, and the fault registry is still at taxonomy. |
| **G1-03 Label and zone contract revision 4** | Partially | Sep 25 | Chenchen Shen | Merged Sep 25 (request 78) and published as label_zone_contract_v1_r4; 57 of 57 gates; the v6 survey keeps 27.41 m from every mesh box against 5.0 m. Five signatures requested. |
| **G1-05 Material randomization ranges** | Yes | Sep 25 | Michal Maciejewski | Merged Sep 25 (request 81); job 7555 green MR-01 to MR-09; JWST Kapton and MLI upper roughness narrowed to 0.354 and 0.495; bundle revision 9. |
| **G1-27 Render mode probe and paired lanes** | Partially | Oct 2 | Sarthak Baral | Merged Sep 26 (request 88); job 7746 on an unshared card. RTX Real-Time is selectable with its launch flag; both fast modes deliver a frame 4.6 to 4.7 times faster than the path tracer. |
| **G1-11S Matched cost measurement** | Partially | Oct 16 | Michal Maciejewski | Merged Sep 25 (request 79): v2 detail renders at 0.989 of v1, inside the 0.985 to 1.060 noise floor. The four-times-sample anchor never accumulated, so the tolerance is re-derived next. |
| **G1-29 Observatory and VERITAS demo on main** | Partially | Oct 9 | Arthur Perotti | Requests 77, 82 and 72 merged Sep 25: Director proof, v6 surveys, film and the observatory package, with Roman pinned to v0.2. Group 3 has not yet recorded its receipt. |
| **G1-28 Evidence index and close-out figures** | Yes | Sep 25 | Seema Kavatkar | Requests 67 and 80 merged Sep 25; the index was rebuilt Sep 26 with every card and build-time digests. |
| **G1-16 Weekly report, open items and notebook map** | Yes | Sep 25 | Seema Kavatkar, Arthur Perotti | Merged Sep 25 (request 83); every member reads them at the published group root. |
<!-- /weekly:this_week -->

## Next Week's Milestones

<!-- weekly:next_week -->
| Task | Due Date | On Track? | Assigned To | Notes |
| ----- | :---: | :---: | ----- | ----- |
| **Recipient sign-off of the frozen contracts (G1-21, G1-23, G1-25, G1-03, G1-24)** | Oct 2 | <span class="status status-partial">YELLOW</span> | Arthur Perotti, Chenchen Shen | Requested on requests 76 and 78; no signature recorded yet. Groups 2 and 3 build their Oct 2 pilots on these files. |
| **G1-08 Inspector validated package** | Oct 2 | <span class="status status-met">GREEN</span> | Michal Maciejewski, Arthur Perotti | v6 package, fixtures and the Group 3 receiving load were published Sep 24; record the acceptance against it. |
| **G1-22 frame bundle, G1-23 fixtures, G1-26 thermal pilot, physics findings** | Oct 2 | <span class="status status-not-met">RED</span> | Michal Maciejewski | The G1-22 bundle and G1-26 model selection were due Sep 25 and are not started; no fixture has run, and the four findings are unwritten since Sep 12. |
| **G1-24 and G1-12S fault pilot** | Oct 2 | <span class="status status-partial">YELLOW</span> | Chenchen Shen | One of three visual families injects; sunshield tear and micrometeoroid damage are not yet representable. |
| **Scene v2 and the Roman mission pilot (G1-09, G1-25, G1-29)** | Oct 9 | <span class="status status-partial">YELLOW</span> | Swapnil Daingade, Arthur Perotti | Assembly not started; it needs the Oct 2 fault pilot and the validated inspector. |
| **Paired pilot, drill 1, optics report, v2 guide (G1-27, G1-19, G1-11S, G1-16)** | Oct 16 | <span class="status status-met">GREEN</span> | Sarthak Baral, Michal Maciejewski, Seema Kavatkar | Paired lanes and the matched-cost run exist; drill 1 runs Oct 12 to 16. |
<!-- /weekly:next_week -->

## Handoff Status

<!-- weekly:handoffs -->
Locations: assets/ is /data/shared/assets/ and package/ is /data/groups/digital_twin/, the published package after merge.

| Task | Handoff | Due Date | Assigned To | Location | Notes |
| ----- | :---: | :---: | ----- | ----- | ----- |
| **H-01 Scene and target adapter to Groups 2 and 3 (G1-07, G1-25)** | Partially | Sep 18 | Swapnil Daingade, Seema Kavatkar | assets/jwst_inspect_scene_v1_1/jwst_inspect_scene_v1_1.usda; assets/digital_twin/roman_inspect_scene_v0_2/roman_inspect_scene_v0_2.usda; assets/digital_twin/flight_stages_v4/; receipts in assets/digital_twin/group1_handoff_20260925_r10/telescope_packages/receipts/ | Our consumer-view receipts (job 7710) read accepted for G1-07 and G1-25 in bundle revision 10. Next, Groups 2 and 3 record their own integration receipts. |
| **H-01a Observatory demo system to Group 3, shared with all teams (G1-29, G1-08)** | Partially | Sep 25 | Arthur Perotti | assets/digital_twin/solar_system_observatory_v1/ | Group 3's base for autonomous flight. Merged with request 77 and repinned to Roman v0.2 (request 82); the receiving test passes from a non-owner account. Next, Group 3 records its receipt. |
| **H-02 Mission frames and physics parameters (G1-21, G1-22, G1-10S)** | Partially | Sep 25, Oct 2 | Arthur Perotti, Michal Maciejewski | package/interface/v2/mission_contract_v1.yaml; assets/digital_twin/group1_handoff_20260925_r10/interface_v2/; G1-22 bundle not yet named | Contract v1 merged (request 76), signatures requested. The G1-22 bundle for Haibin Zhang, due Sep 25, is not assembled; fixtures due Oct 2. |
| **H-03 Instrument and observation schema, VERITAS H inspector (G1-23, G1-08)** | Partially | Sep 25 | Michal Maciejewski, Arthur Perotti | assets/digital_twin/inspector_microsat_v2/; package/interface/v2/inspector_spec_v1.yaml and pixel_footprint_v1.csv | Inspector v6 and the frozen specification are merged; Group 2's camera reference still cites spec abc89ed2, not the current e498af83. Sensor fixtures due Oct 2. |
| **H-04 Fault taxonomy and event truth (G1-24, G1-12S)** | Partially | Sep 25, Oct 2 | Chenchen Shen | package/config/targets/jwst/fault_registry.yaml; assets/digital_twin/group1_handoff_20260925_r10/faults/; pilot renders not yet named | Registry merged (request 76), still at taxonomy with Group 2 sign-off pending. One of three visual families injects; the others are needed for the Oct 2 pilot. |
| **G1-03 Label and zone contract** | Partially | Sep 25 | Chenchen Shen | assets/digital_twin/label_zone_contract_v1_r4/; package/interface/v2/label_zone_contract_v1.yaml | Revision 4 merged Sep 25 (request 78) with 57 of 57 gates. Five signatures requested; notify Yaimara, Jonathan Cirone and Haibin Zhang. |
| **G1-27 Paired render lanes and fixtures** | Partially | Oct 2 | Sarthak Baral | package/docs/findings/render_mode_naming_finding.md; package/docs/notebooks/paired_render_v1_full_5f6d2a/ | Finding and run of record merged Sep 26 (request 88). The fixtures for Chi Chun Siu and Justin Wei are next, due Oct 2. |
<!-- /weekly:handoffs -->

## Risk & Issue History

<!-- weekly:risks -->
| Task | Issue | Assigned To | Date |
| ----- | ----- | ----- | :---: |
| **G1-21, G1-23, G1-25, G1-03, G1-24** | The frozen contracts merged with no recipient sign-off recorded; Groups 2 and 3 may build Oct 2 pilots on files they have not accepted. | Arthur Perotti, Chenchen Shen | 2026-09-26 |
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
