# Weekly Capstone Project Status Report

<!-- weekly:meta -->
| Report Date | Capstone Project Team |
| ----- | ----- |
| **September 30, 2026** | Digital Twin and Asset Benchmark (Group 8) |
<!-- /weekly:meta -->

## Overall Status Summary

**The three past-due cards now exist as sealed, passing runs, and every published asset was checked by a member who did not make it.** The G1-22 frame reference passes all eight criteria: 120 generated transforms hold 1.5e-12 m about a local origin, 46 epoch fixtures agree with an independent Horizons query to 2.2e-4 degrees against a 0.01 degree bar, and 542 real JWST pointings fall inside the constructed attitude window. It also finds that Roman's ephemeris carries six impulsive events no interpolation can bridge, so the arc before September 5 needs a 90 minute grid, now routed to the October 9 stage package. The G1-26 thermal model sheet passes five of five with first-order convergence inside the 1 percent bar, and the G1-30 claims registry resolves all 18 of our current claims against sealed records, the negative findings included.

What stays open is publication, which completes a card: the three requests await review and merge, and the recurring GPU windows await Arthur's adoption. A member account that published nothing loaded all 22 current shared versions: six reproduce from their records, the raster arm rebuilt byte for byte, and the target-swap benchmark re-ran exactly from sealed records; fifteen load but carry no reproduction record yet, and one reaches into unsealed scratch. Frame reference and thermal model **YELLOW** until published; render lanes **GREEN**; shared-asset reproducibility **YELLOW**; overall **YELLOW**.

![](assets/2026-09-30/f01_roman_arc_ladder.png) ![](assets/2026-09-30/f02_epoch_fixtures.png)

*Figure 1 & 2: Roman interpolant error as the grid step halves, clear of and inside the six impulsive events; the Sun direction at 46 epoch fixtures against an independent query, from the G1-22 run of record.*

## This Week's Milestones

<!-- weekly:this_week -->
| Task | Completed | Due | Assigned To | Notes |
| ----- | :---: | :---: | ----- | ----- |
| **G1-22 Frame reference bundle** | Partially | Sep 25 | Michal Maciejewski, Swapnil Daingade | Run efca6d passes 8 of 8: 120 transform cases hold 1.49e-12 m about a local origin, 46 epoch fixtures agree with Horizons to 2.2e-4 degrees, and Roman's six impulsive events are listed with a 90 minute grid adopted clear of them (request 122). **Missing:** merge and publication as frame_reference/v1. **Next:** publish with the H-02 notice to Haibin Zhang once request 122 merges. |
| **G1-26 Thermal model sheet** | Partially | Sep 25 | Michal Maciejewski | Run 8cd611 (job 8443) passes 5 of 5: energy closure, closed-form cooling, linear response, and a ledger and departure inside the 1 percent bar with first-order convergence; sealed. **Missing:** request 112 updated from main and merged, then thermal_model/v1 published. **Next:** publish with its notice to Chi Chun Siu and Yaimara Gonzalez Pineiro. |
| **G1-30 Research claims registry** | Partially | Sep 18 | Seema Kavatkar, Arthur Perotti | Six hypotheses, 13 thresholds and 18 claims, negative findings included; all 18 resolve against sealed records, three items waiting on request 122 (request 123). **Missing:** Seema's review and the merge. **Next:** merged, the registry is published at the group root. |
| **Recurring GPU windows (plan section 8.2) (X-09)** | Partially | Sep 25 | Arthur Perotti, Sarthak Baral | Drafted from a sealed week of team-card accounting: 916 jobs, 9.5 of 32 slices in use on average, quiet from midnight to 08:00 and busiest from 15:00 to 22:00 with our own work the largest load (request 124). **Missing:** Arthur's adoption. **Next:** Arthur adopts or amends the three windows by decision. |
| **Shared assets reproducible by any member (G1-28, G1-29)** | Partially | Sep 30 | Seema Kavatkar, Arthur Perotti | A member account that published nothing checked all 22 current versions from its own clone: 6 reproducible, 15 loading without a reproduction record, 1 failing on a reference into unsealed scratch; the raster arm rebuilt byte for byte and the target-swap benchmark re-ran exactly from sealed records (requests 125, 126). **Missing:** reproduction records for 15 versions, the rescan of four, and retirement decisions. **Next:** republish or rebuild each on its route. |
| **Suite green on canonical main (G1-03, G1-25, G1-27)** | Partially | Sep 30 | Arthur Perotti, Chenchen Shen | The trajectory backend is pinned and proven with and without a GPU (jobs 8714, 8715), the shape gate reads every merged script, and the target adapter moves to v1.1 (request 121). **Missing:** the lane film re-run on JWST v2 and the merge. **Next:** seal the film run and mark request 121 ready. |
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

Every task card of the group plan, done ones included. Done means every deliverable of the card is delivered and only maintenance remains; an open card's notes state what is missing and the next step.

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
| **G1-10S Epoch environment** | <span class="status status-partial">Partially</span> | Oct 9 | Michal Maciejewski | Flight stages v5 published and reproducible (run 4e2b79, 8 of 8). **Missing:** the Roman arc before Sep 5, which needs a 90 minute grid broken at six impulsive events (D-apmc5-242). **Next:** the stage revision with the Oct 9 stable package. |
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
| **G1-22 Frame reference** | <span class="status status-partial">Partially</span> | Sep 25 | Michal Maciejewski | Reference bundle passes 8 of 8 in sealed run efca6d (request 122). **Missing:** publication as frame_reference/v1. **Next:** publish with the H-02 notice to Haibin Zhang on merge. |
| **G1-23 Sensor specification** | <span class="status status-partial">Partially</span> | Oct 2 | Michal Maciejewski | Specification and footprint published in bundle revision 10. **Missing:** camera, range and force fixtures. **Next:** fixtures by Oct 2. |
| **G1-24 Fault pack** | <span class="status status-partial">Partially</span> | Oct 2 | Chenchen Shen | Registry and injector merged and published at taxonomy. **Missing:** two visual families; frozen values and sample budgets; pilot. **Next:** Chenchen publishes the pilot Oct 2. |
| **G1-25 Target adapter** | <span class="status status-partial">Partially</span> | Oct 9 | Swapnil Daingade | Roman v3 published (release gate 8 of 8, record 03ca0f); adapter schema v1.1 in request 121. **Missing:** integrated target-swap pilot. **Next:** pilot on the frozen adapter Oct 9. |
| **G1-26 Thermal telemetry** | <span class="status status-partial">Partially</span> | Sep 25 | Michal Maciejewski | Model sheet run 8cd611 passes 5 of 5 and is sealed (request 112). **Missing:** merge and publication as thermal_model/v1; the causal pilot. **Next:** publish, then pilot Oct 2. |
| **G1-27 Renderer alignment** | <span class="status status-partial">Partially</span> | Oct 16 | Sarthak Baral | No RTX mode rasterizes (26 of 26 lanes trace, job 8248); Storm and nvdiffrast rasterize and pass the fixtures on JWST v2 and Roman v3; rasterized_arm v1 published. **Missing:** the paired pilot. **Next:** pilot Oct 14 in the weekly large window. |
| **G1-28 Provenance and custody** | <span class="status status-partial">Partially</span> | Oct 23 | Seema Kavatkar | Four tracked defaults now read sealed records and a portability test guards the rest (request 125). **Missing:** licence and source decision; final manifest. **Next:** source review Oct 23. |
| **G1-29 Integrated handoff** | <span class="status status-partial">Partially</span> | Oct 9 | Seema Kavatkar | Member drill: 6 of 22 current versions reproducible, 15 loading, 1 failing (request 126). **Missing:** the integration bundle; reproduction records for 15 versions. **Next:** bundle Oct 9; republish on each route. |
| **G1-30 Research evidence** | <span class="status status-partial">Partially</span> | Sep 18 | Seema Kavatkar | Claims registry with validator; 18 of 18 claims resolve (request 123). **Missing:** review and merge; evidence design. **Next:** evidence design to David W. Trott Oct 23. |
<!-- /weekly:tasks -->

## Handoff Status

<!-- weekly:handoffs -->
Locations: assets/ is /data/shared/assets/ and package/ is /data/groups/digital_twin/, the published package after merge.

| Task | Handoff | Due Date | Assigned To | Location | Notes |
| ----- | :---: | :---: | ----- | ----- | ----- |
| **H-02 Mission frames and physics parameters (G1-21, G1-22, G1-10S)** | Partially | Sep 25, Oct 2 | Arthur Perotti, Michal Maciejewski | package/interface/v2/mission_contract_v1.yaml; assets/digital_twin/group1_handoff_20260925_r10/interface_v2/; G1-22 bundle not yet named | Contract v1 published in bundle revision 10; the G1-22 bundle passes 8 of 8 (request 122). **Missing:** publication of frame_reference/v1 for Haibin Zhang. **Next:** publish on merge. |
| **H-03 Instrument and observation schema, VERITAS H inspector (G1-23, G1-08)** | Partially | Sep 25 | Michal Maciejewski, Arthur Perotti | assets/digital_twin/inspector_microsat_v2/; package/interface/v2/inspector_spec_v1.yaml and pixel_footprint_v1.csv | Inspector v6, specification and footprint published. **Missing:** camera, range and force fixtures. **Next:** fixtures Oct 2; tell Chi Chun Siu the published specification is e498af83, where the Group 2 reference cites abc89ed2. |
| **H-04 Fault taxonomy and event truth (G1-24, G1-12S)** | Partially | Sep 25, Oct 2 | Chenchen Shen | package/config/targets/jwst/fault_registry.yaml; assets/digital_twin/group1_handoff_20260925_r10/faults/; pilot renders not yet named | Registry published at taxonomy in bundle revision 10. **Missing:** two visual families; frozen values and sample budgets. **Next:** Chenchen freezes and publishes them with the Oct 2 pilot. |
| **G1-27 Paired render lanes and fixtures** | Yes | Oct 2 | Sarthak Baral | /data/shared/assets/digital_twin/rasterized_arm/versions/v1; /data/shared/assets/digital_twin/render_lane_explainer/versions/v1 | Published: the rasterized arm with its program, pinned environment and the JWST v2 and Roman v3 fixture certificates, and the lane explainer; a member rebuilt the arm byte for byte. |
<!-- /weekly:handoffs -->

## Risk & Issue History

<!-- weekly:risks -->
| Task | Issue | Assigned To | Date |
| ----- | ----- | ----- | :---: |
| **G1-22, G1-26** | The G1-22 bundle and G1-26 model sheet, due Sep 25, pass their criteria in sealed runs but are not yet published; the Oct 2 fixtures depend on both. | Michal Maciejewski | 2026-09-26 |
| **G1-06, G1-14** | A September 13 release chain certified a package whose validation frames did not describe it (caught by the G1-11S pairing); the gate fixed Sep 25 renders every frame from the packaged root. | Sarthak Baral | Sep 24 |
| **G1-27, G1-18** | RTX Real-Time is selectable with its launch flag and costs the same as Real-Time 2.0 (job 7746); whether it rasterizes is unproven, so naming the gap R2P is a program decision. | Sarthak Baral | Sep 12 |
| **G1-22, G1-23, G1-26** | Four physics experiments (microgravity, force and attitude, deployment, thermal optics) have no findings indexed to task cards. | Michal Maciejewski | Sep 12 |
| **G1-04, G1-06** | Render sidecars carry no mission or presentation category; presentation fill light could reach mission data unlabelled. | Seema Kavatkar, Chenchen Shen | Sep 09 |
| **G1-21, G1-29** | Transfer propulsion is outside project scope; the VERITAS mission replays archived masses as a display trajectory, not a navigation solution. | Michal Maciejewski | Sep 22 |
| **G1-25** | The Roman source is a 2015 outreach model; its deviations are in a published discrepancy card, correction decision due October 23. | Michal Maciejewski, Swapnil Daingade | Sep 08 |
| **G1-10S, G1-22** | Flight-stage attitude is constructed, an engineering assumption in the frozen contract; the Roman arc before September 5 is unscored. | Swapnil Daingade | Sep 16 |
<!-- /weekly:risks -->

## Additional Information

The frame reference is a double-precision interface with a stated error budget: through an absolute heliocentric origin the round trip reaches 1.5e-5 m, the floating-point floor at the Sun-JWST distance, and a single-precision renderer loses the whole 139 m offset, so every consumer carries positions about a local origin. JWST's own ephemeris table, retrieved in July, drifts up to 607 km from today's solution after its retrieval date, while its reconstructed epochs agree within 37 m. The constructed attitude sits a median 74 degrees from where JWST actually pointed, so it is field-of-regard geometry and is described that way.

The reproducibility work is measured, not asserted. The member drill composed every scene stage (5,564 prims for JWST v2, 347 for Roman v3, 11,874 across the flight stages) and verified every published file; it also showed that a reference into the publisher's own scratch resolves for the publisher and for nobody else, which the check now fails regardless of who runs it. The GPU windows come from 916 jobs over one week on the shared card, which held 9.5 of its 32 slices on average; its busiest hours are carried mostly by our own work, so the proposed windows move long captures to the quiet hours from midnight to 08:00. The week's notebook map lists every notebook by task.

![](assets/2026-09-30/f03_thermal_convergence.png) ![](assets/2026-09-30/f04_target_swap_reproduced.png) ![](assets/2026-09-30/f05_jwst_real_pointing.png)

*Figure 3, 4 & 5: thermal ledger and departure against step size; the target-swap visual pairs re-run from sealed records; real JWST pointings against the constructed attitude window.*
