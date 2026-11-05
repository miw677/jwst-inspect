# Weekly Capstone Project Status Report

<!-- weekly:meta -->
| Report Date | Capstone Project Team |
| ----- | ----- |
| **September 24, 2026** | Digital Twin and Asset Benchmark (Group 8) |
<!-- /weekly:meta -->

## Overall Status Summary

This report describes Group 1's status as of the September 25 freeze. We closed three of the eight open risk items this week, and the headline is **the inspection mission now exists end to end in simulation**: **VERITAS H**, the inspector microsatellite we designed as a new vehicle, is published to Group 3 as a validated package eight days ahead of its October 2 gate, and in our Solar System Observatory in Isaac Sim it surveyed both telescopes at Sun-Earth L2 with its onboard camera, 898 photographs of JWST resolving 16 of 16 components and 713 of Roman resolving 8 of 8. Every Director scene of the demonstration passed by button in one native session (15 of 15), and the observatory is published with its demo film.

The mission contract, sensor and actuator specification and target adapter drafts are merged and published to Groups 2 and 3; their frozen September 25 versions, the label and zone contract and the material ranges are in the handoff bundle. The relocatable Roman release was published September 24, and the glare tolerance was tightened from 1.0 to 0.002 stops on measured noise. Thirteen Group 1 requests merged from September 20 to 25. Status is **GREEN** on the inspector, the observatory and the October 9 release, and **YELLOW** on the September 25 freeze, which waits on review of four requests, and on the October 2 pilot.

![](assets/2026-09-24/f01_observatory_demo_day.png) ![](assets/2026-09-24/f02_veritas_h_v6.png)

*Figure 1 & 2: The Solar System Observatory running natively in Isaac Sim (left): Earth, the Moon, and JWST and Roman on their orbits around Sun-Earth L2, with VERITAS H dwelling at Roman and the Director controls on the right. VERITAS H v6 (right), path traced from its published package: central bus and inspection camera, articulated solar wings, and four floodlights at the arm ends.*

## This Week's Milestones

<!-- weekly:this_week -->
| Task | Completed | Due | Assigned To | Notes |
| ----- | :---: | :---: | ----- | ----- |
| **G1-08 Inspector microsat v2 (VERITAS H v6)** | Yes | Oct 2 | Arthur Perotti, Michal Maciejewski | Published to Group 3 eight days early; 387 meshes, 23 materials, 144.1 kg wet; appearance judgement 35 of 35 over 23 views; physics fixtures 5 of 5; Group 3 receiving load passed. Floodlights lit JWST's shadowed side 12.1 times brighter at 25 m. |
| **G1-29 Solar System Observatory demonstration** | Partially | Oct 9 | Arthur Perotti | All 15 Director steps passed in one native session. v6 surveys, JWST 898 photographs (16 of 16 components) and Roman 713 (8 of 8). Atmosphere and glint match tabulated transmittance. Published with its film, verified 12 of 12; request 77 in review. |
| **G1-21, G1-23, G1-25 Mission contract, sensor and actuator specification, target adapter** | Partially | Sep 18, Sep 25 | Arthur Perotti, Michal Maciejewski, Swapnil Daingade | Drafts merged and published to Groups 2 and 3; frozen v1 files in the September 25 bundle, contract v1.1 with the G1-05 ranges in its revision 8; requests 76 and 81 in review. The frozen contract instantiates all four scenarios, two from main until request 76 merges; target attitude an engineering assumption. |
| **G1-07, G1-25 Telescope handoff and Roman v0.2** | Partially | Sep 18, Oct 9 | Swapnil Daingade, Seema Kavatkar | Handoff proof 7 of 7 merged. Roman v0.1 composed geometry from private paths, so the gate gained a full-composition check; relocatable v0.2 passed it 8 of 8, published Sep 24 (observatory pins on request 82). |
| **G1-24 Fault taxonomy and injection pack** | Partially | Sep 25 | Chenchen Shen | Six fault families (three visual, three temporal), a no-fault control and footprint-derived severity bands; missing insulation injects. In the September 25 bundle; Group 2 sign-off pending. |
| **G1-03 Labels and zones v2** | Partially | Sep 25 | Chenchen Shen | Frozen contract published with 57 of 57 gates, clearance swept on the v6 JWST survey encounter; request 78 in review. |
| **G1-18 Render regression suite design** | Yes | Sep 18, Sep 25 | Sarthak Baral | Design frozen at measured thresholds, four metrics per view; golden set published; run of record 9 of 9, including detection of a single tilted mirror segment. Merged Sep 25. |
| **G1-11S Measured optics and glare gate** | Partially | Oct 16 | Michal Maciejewski, Arthur Perotti | Run of record 7 of 7. Glare tolerance tightened from 1.0 to 0.002 stops on measured noise; v1.1 glare baseline re-certified from the published package; merged Sep 25. |
| **G1-27 Renderer alignment** | Partially | Oct 2 | Sarthak Baral | RTX Real-Time selectable when declared at launch. Twelve paired views, median per-view speedup 4.72 times (medians 0.76 s and 3.47 s per frame); rasterization unproven (request 75). |
| **G1-14 GPU throughput report** | Yes | Sep 18 | Sarthak Baral | Measured in one job, 3.806 s per validation frame and 7.627 s per inspector sensor frame (2.00 times the cost for 2.44 times the pixels); merged. |
<!-- /weekly:this_week -->

## Next Week's Milestones

<!-- weekly:next_week -->
| Task | Due Date | On Track? | Assigned To | Notes |
| ----- | :---: | :---: | ----- | ----- |
| **September 25 freeze of G1-21, G1-23, G1-25, G1-24, G1-03 and G1-18** | Sep 25 | <span class="status status-partial">YELLOW</span> | Arthur Perotti, Michal Maciejewski, Swapnil Daingade, Chenchen Shen, Sarthak Baral | Frozen bundle published; 66, 63 and 67 merged Sep 25; 76, 78, 81 and 72 await a non-author approval. |
| **G1-05 Material audit and G1-28 evidence index** | Sep 25 | <span class="status status-partial">YELLOW</span> | Michal Maciejewski, Seema Kavatkar | G1-28 index merged Sep 25; G1-05 ranges delivered in bundle revision 8; request 81 in review. |
| **October 2 pilot; frames (G1-22), sensor fixtures (G1-23), anomaly pilot (G1-12S, G1-24), thermal telemetry (G1-26), paired sensors (G1-27)** | Oct 2 | <span class="status status-partial">YELLOW</span> | Michal Maciejewski, Chenchen Shen, Sarthak Baral | Inspector, footprint table and paired lanes exist. Two visual fault families still need injection and G1-26 has no model record yet. |
| **Physics findings indexed to task cards (G1-22, G1-23, G1-26)** | Oct 2 | <span class="status status-partial">YELLOW</span> | Michal Maciejewski | Four green experiments still have no finding files. |
| **Scene v2 (G1-09), transfer scenario, observatory film and publication (G1-29)** | Oct 9 | <span class="status status-met">GREEN</span> | Swapnil Daingade, Arthur Perotti | Inspector v6, relocatable Roman and the observatory with its film are published; scene v2 and the transfer scenario remain. |
| **Paired rendering pilot (G1-27), reconstruction drill 1 (G1-19), measured-optics report (G1-11S)** | Oct 16 | <span class="status status-met">GREEN</span> | Sarthak Baral, Michal Maciejewski | Paired lanes and the G1-11S run of record already exist. |
<!-- /weekly:next_week -->

## Handoff Status

<!-- weekly:handoffs -->
Locations: assets/ is /data/shared/assets/ and package/ is /data/groups/digital_twin/, the published package after merge.

| Task | Handoff | Due Date | Assigned To | Location | Notes |
| ----- | :---: | :---: | ----- | ----- | ----- |
| **H-01 Scene and target adapter to Groups 2 and 3 (G1-07, G1-25)** | Partially | Sep 18 | Swapnil Daingade, Seema Kavatkar | assets/jwst_inspect_scene_v1_1/jwst_inspect_scene_v1_1.usda; assets/digital_twin/roman_inspect_scene_v0_2/roman_inspect_scene_v0_2.usda; assets/digital_twin/flight_stages_v4/; receipts in assets/digital_twin/group1_handoff_20260925/telescope_packages/receipts/ | Roman v0.2 and flight stages v4 fixed the private-path geometry; both consumer-view receipts read accepted. Next, Groups 2 and 3 record integration receipts. |
| **H-01a Observatory demo system to Group 3, shared with all teams (G1-29, G1-08)** | Partially | Sep 25 | Arthur Perotti | assets/digital_twin/solar_system_observatory_v1/ | Group 3's base for autonomous flight. Published with the v3 film, verified 12 of 12; request 77 in review. Roman pins move to v0.2 on request 82; Group 3 then records a receipt. |
| **H-02 Mission frames and physics parameters (G1-21, G1-22, G1-10S)** | Partially | Sep 25, Oct 2 | Arthur Perotti, Michal Maciejewski | assets/digital_twin/group1_handoff_20260925_r8/interface_v2/ (contract v1 and v1.1); package/interface/v2/ after request 76 merges; G1-22 bundle not yet named | v1 frozen in the September 25 bundle (request 76); v1.1 adds the G1-05 ranges (revision 8, request 81). The G1-22 bundle for Haibin Zhang is not assembled; fixtures due Oct 2. |
| **H-03 Instrument and observation schema, VERITAS H inspector (G1-23, G1-08)** | Partially | Sep 25 | Michal Maciejewski, Arthur Perotti | assets/digital_twin/inspector_microsat_v2/; frozen specification and footprint in assets/digital_twin/group1_handoff_20260925_r8/interface_v2/ | Inspector and frozen specification published; Group 3 receiving load passed. Group 2's camera reference awaits its refresh to v6. Sensor fixtures due Oct 2. |
| **H-04 Fault taxonomy and event truth (G1-24, G1-12S)** | Partially | Sep 25, Oct 2 | Chenchen Shen | assets/digital_twin/group1_handoff_20260925/faults/fault_registry.yaml and programs/fault_inject.py; pilot renders not yet named | Taxonomy and injector published in the September 25 bundle; Group 2 sign-off pending. One of three visual families injects; the two others are needed for the Oct 2 pilot. |
| **G1-03 Label and zone contract** | Partially | Sep 25 | Chenchen Shen | assets/digital_twin/label_zone_contract_v1_r3/; package/docs/notebooks/labels_and_zones_v2_full_17d4f5/ | Frozen contract published with 57 of 57 gates, clearance included; request 78 in review. Yaimara, Jonathan Cirone and Haibin Zhang are notified once it merges. |
| **G1-05 Material specification and randomization ranges** | Yes | Sep 25 | Michal Maciejewski | assets/digital_twin/group1_handoff_20260925_r8/materials/ | Delivered to Arturo M. Gamboa and Yi-wei Liu (revision 5, re-issued in 8); two JWST bounds narrowed, Roman at rule bounds; request 81 in review. |
| **G1-18 Render regression suite** | Yes | Sep 25 | Sarthak Baral | assets/digital_twin/group1_handoff_20260925/regression_suite/; assets/digital_twin/render_regression_golden_v1/; package/config/regression/ | Suite, thresholds and golden set published; request 66 merged Sep 25. |
| **G1-28 Evidence and provenance index** | Yes | Sep 18 | Seema Kavatkar | package/docs/handoffs/group1_evidence_index.md; package/docs/handoffs/group1_evidence_index.csv | Merged Sep 25 as request 67 and published at the group root for Arthur Perotti; the close-out figures follow on request 80. |
| **GPU throughput measurements for the compute windows (G1-14, G1-27)** | Yes | Sep 18 | Sarthak Baral | package/docs/reports/gpu_throughput/2026-09-22_g1_gpu_throughput.md | Measured report merged (requests 53 and 59); the GPU windows built from it are due Sep 25. |
<!-- /weekly:handoffs -->

## Risk & Issue History

<!-- weekly:risks -->
| Task | Issue | Assigned To | Date |
| ----- | ----- | ----- | :---: |
| **G1-21, G1-23, G1-24, G1-25, G1-03, G1-05** | The September 25 freeze counts only after non-author review of requests 76, 78, 81 and 72; Group 1 has no merge lane. | Arthur Perotti | Sep 24 |
| **G1-06, G1-14** | A September 13 release chain certified a package whose validation frames did not describe it (caught by the G1-11S pairing); the gate fixed Sep 25 renders every frame from the packaged root. | Sarthak Baral | Sep 24 |
| **G1-27, G1-18** | RTX Real-Time is selectable only when declared at launch; whether it rasterizes is unproven, so the study stays named fast-renderer-to-reference-renderer (request 75). | Sarthak Baral | Sep 12 |
| **G1-22, G1-23, G1-26** | Four physics experiments (microgravity, force and attitude, deployment, thermal optics) have no findings indexed to task cards. | Michal Maciejewski | Sep 12 |
| **G1-04, G1-06** | Render sidecars carry no mission or presentation category; presentation fill light could reach mission data unlabelled. | Seema Kavatkar, Chenchen Shen | Sep 09 |
| **G1-21, G1-29** | Transfer propulsion is outside project scope; the VERITAS mission replays archived masses as a display trajectory, not a navigation solution. | Michal Maciejewski | Sep 22 |
| **G1-25** | The Roman source is a 2015 outreach model; its deviations are in a published discrepancy card, correction decision due October 23. | Michal Maciejewski, Swapnil Daingade | Sep 08 |
| **G1-10S, G1-22** | Flight-stage attitude is constructed, an engineering assumption in the frozen contract; the Roman arc before September 5 is unscored. | Swapnil Daingade | Sep 16 |
<!-- /weekly:risks -->

## Additional Information

The Solar System Observatory is the core demonstration and the environment the autonomous inspection policies will fly in: the Sun, the planets, the Moon, JWST, Roman and VERITAS H at true scale in one native Isaac Sim application, positioned from NASA SPICE ephemerides. From the Director a reviewer starts a scripted survey of either telescope, in which a proximity controller holds a 25 m clearance through two passes, and every photograph is captured in the same render pass as its depth, semantic and instance buffers, so the surveys are labelled inspection data scored per component.

VERITAS H is new this week in its v6 form, rebuilt procedurally on a preserved engineering skeleton: a central bus with the inspection camera, arms carrying Sun-tracking solar wings and canted cold-gas thrusters, and four floodlights sized from the camera's exposure in shadow at 25 m. The lamps are a battery load in the physics: switched on in the live session they drew 364.7 W against 365.9 W modelled.

On the workstation's NVIDIA RTX PRO 6000 GPUs the numbers are measured: the published verification run recounts each v6 survey on the GPU (4.55 billion labelled pixels for JWST in 6.4 s, 3.61 billion for Roman in 4.4 s); CuPy synthesises the inspector textures 12.6 times faster than the host (2.16 s against 27.26 s for 95 maps); one observatory session measured 8,572 MiB on 4 slices of the shared card, and sessions were sized to their work (8 slices for the Director proof, 12 for the surveys, 32 for the film); and the Roman release gate ran nine launches concurrently across the full card in 10 minutes.

![](assets/2026-09-24/f03_veritas_at_jwst.png) ![](assets/2026-09-24/f04_onboard_jwst.png) ![](assets/2026-09-24/f05_onboard_roman.png)

*Figure 3, 4 & 5: VERITAS H at JWST, floodlights on (left); onboard camera photographs of JWST (centre) and Roman (right), each with depth, semantic and instance labels.*
