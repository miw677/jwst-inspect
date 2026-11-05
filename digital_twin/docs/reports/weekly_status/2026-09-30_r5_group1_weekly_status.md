# Weekly Capstone Project Status Report

<!-- weekly:meta -->
| Report Date | Capstone Project Team |
| ----- | ----- |
| **September 30, 2026** | Digital Twin and Asset Benchmark (Group 8) |
<!-- /weekly:meta -->

## Overall Status Summary

**This week both telescopes got new releases, the render study found which lane actually rasterizes, and G1-22 and G1-30 closed.** JWST v2 binds every mesh to one of 14 measured materials and passes its release gate 8 of 8, so the gold mirror now reflects black space instead of glowing a flat yellow. Roman moved from the v0.2 blockout to flight geometry fitted to published dimensions in v2, and v3 closes the 20 mm sun-shield slots that let one of 400 mission samples see the Sun. The Solar System Observatory v3 carries both scenes and the VERITAS H inspector v6 (144.13 kg wet, four 91.47 W floodlights) and ran its director tour 15 of 15 steps in the native Isaac Sim window. The frame reference and the claims registry are published, and main passes 1,369 tests with no failures.

**The biggest finding so far: no RTX mode on Isaac Sim 6.1.0 rasterizes.** All 26 RTX lane configurations resolve primary visibility by ray generation; of the two lanes that do rasterize, nvdiffrast is the one that casts shadows. It holds the 0.5 px geometry bar at 0.222 px on JWST v2 and Roman v3, sits 4.14 and 4.27 levels from the path-traced reference, and renders a sensor-size JWST view in 0.032 s against the path tracer's 5.20 s, so it is published as the rasterized arm and the R2P gap we report from now on is nvdiffrast against the RTX path tracer. G1-26 stays held by review until a run resolves the sunshield transient. Scenes **GREEN**; render lanes **GREEN**; frame reference **GREEN**; thermal model **RED**; shared-asset reproducibility **YELLOW** with ten of 23 versions reproducing; overall **YELLOW**.

![](assets/2026-09-30_r5/f01_scene_before_after.png)

*Figure 1: JWST v1.1 against v2 (top) and Roman v0.2 against v3 (bottom), each seen whole and front-on through one shared camera, lit by the scenes' own sun intensity from just behind the camera over the star map (stars at display brightness); JWST v2's measured gold mirror shows its segments, and Roman v3 carries flight geometry fitted to published dimensions.*

![](assets/2026-09-30_r5/f02_seven_lanes.png)

*Figure 2: One frame of the seven-lane film on JWST v2, cropped to the four lanes that decide the finding: the RTX path tracer (the reference, 4,082 ms), RTX Real-Time 2.0 (227 ms, traces), Hydra Storm (1.2 ms, rasterizes, no shadows) and nvdiffrast (96.8 ms, rasterizes with shadows); green titles rasterize.*

## This Week's Milestones

<!-- weekly:this_week -->
| Task | Completed | Due | Assigned To | Notes |
| ----- | :---: | :---: | ----- | ----- |
| **G1-22 Frame reference bundle** | Yes | Sep 25 | Michal Maciejewski, Swapnil Daingade | Published as frame_reference/v1 (merged with request 122) with the H-02 notice: run efca6d passes 8 of 8, and flight physics validation on flight stages v5 passes 9 of 9 with the live readback from our own Isaac Sim session (request 130). |
| **G1-26 Thermal model sheet** | Partially | Sep 25 | Michal Maciejewski | Run 8cd611 passes 5 of 5 at the note's 1 s step, but the review on request 112 holds: trajectories are sampled every 6400 s against a 154.9 s sunshield time constant, so the convergence ladder misses the transient and the stated margin is overstated. **Missing:** a run that scores the departure on a resolving grid, restated findings and a citable derivation note. **Next:** Michal re-runs, then the request merges and thermal_model/v1 publishes. |
| **G1-30 Research claims registry** | Yes | Sep 18 | Seema Kavatkar, Arthur Perotti | Merged with request 123 and published at the group root: six hypotheses, 13 thresholds, 19 claims resolving against sealed records, negative findings and the G1-26 limitation included. |
| **Recurring GPU windows (plan section 8.2) (X-09)** | Partially | Sep 25 | Arthur Perotti, Sarthak Baral | Merged with request 124: 916 team-card jobs over the week, 9.5 of 32 slices in use on average, quiet from midnight to 08:00. **Missing:** Arthur's adoption. **Next:** Arthur adopts or amends the three windows by decision. |
| **Shared assets reproducible by any member (G1-28, G1-29)** | Partially | Sep 30 | Seema Kavatkar, Arthur Perotti | Ten of 23 current versions now reproduce for any member (frame reference, ResNet-50 weights v2, the target-swap benchmark and the weekly status package added today), 12 load without a reproduction record and one fails on unsealed scratch; the raw tree is re-baselined with its unaudited intake recorded (requests 125, 126, 128, 129). **Missing:** reproduction records for 12 versions and two retirements the custody tool cannot perform. **Next:** each rebuild on its route and date. |
| **Suite green on canonical main (G1-03, G1-25, G1-27)** | Yes | Sep 30 | Arthur Perotti, Chenchen Shen | Merged with request 121: canonical main passes 1,369 tests with no failures; OI-15 fixed and the lane film re-run on JWST v2 (job 8717, 4 of 4). |
| **JWST inspect scene v2 (G1-05, G1-06, G1-14, G1-18)** | Yes | Sep 28 | Swapnil Daingade, Michal Maciejewski | Published as jwst_inspect_scene v2 from a clean-clone run of record (record 26d016): every mesh bound to one of 14 measured materials, release gate 8 of 8, 36 of 36 class maps; it replaces v1.1 for every consumer. |
| **Roman inspect scene v2 and v3 (G1-05, G1-25)** | Yes | Sep 29 | Swapnil Daingade | Roman v2 fitted flight geometry to published dimensions with photo-evidenced material families (record bf8882); v3 closes the 20 mm sun-shield joint slots that let one of 400 mission samples see the Sun (record 03ca0f), release gate 8 of 8. |
| **Rasterized render lane finding and rasterized arm (G1-27)** | Yes | Sep 29 | Arthur Perotti, Sarthak Baral | No RTX mode rasterizes (26 of 26 lanes trace, job 8248); nvdiffrast is the only lane that rasterizes and casts shadows, holds the 0.5 px geometry bar at 0.222 px on JWST v2 and Roman v3, and is published as rasterized_arm v1 with a consumer check of 50 of 50 buffer digests (job 8524). |
| **Solar System Observatory v3 (G1-29, G1-08)** | Yes | Sep 30 | Arthur Perotti, Seema Kavatkar | Published with JWST and Roman scenes v2 and the VERITAS H inspector v6 (verification notebook 12 of 12, job 8573; JWST survey 898 frames over 15 components); the director tour ran 15 of 15 steps in the native Isaac Sim window today on the same source. |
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
| **G1-22 Frame reference** | <span class="status status-met">Done</span> | Sep 30 | Michal Maciejewski | frame_reference/v1 published with the H-02 notice; flight physics validation on flight stages v5 passes 9 of 9 (request 130). |
| **G1-23 Sensor specification** | <span class="status status-partial">Partially</span> | Oct 2 | Michal Maciejewski | Specification and footprint published in bundle revision 10. **Missing:** camera, range and force fixtures. **Next:** fixtures by Oct 2. |
| **G1-24 Fault pack** | <span class="status status-partial">Partially</span> | Oct 2 | Chenchen Shen | Registry and injector merged and published at taxonomy. **Missing:** two visual families; frozen values and sample budgets; pilot. **Next:** Chenchen publishes the pilot Oct 2. |
| **G1-25 Target adapter** | <span class="status status-partial">Partially</span> | Oct 9 | Swapnil Daingade | Roman v3 published (release gate 8 of 8, record 03ca0f); adapter schema v1.1 in request 121. **Missing:** integrated target-swap pilot. **Next:** pilot on the frozen adapter Oct 9. |
| **G1-26 Thermal telemetry** | <span class="status status-partial">Partially</span> | Sep 25 | Michal Maciejewski | Model sheet run 8cd611 sealed; review on request 112 holds on its convergence evidence. **Missing:** a resolving-grid run, restated findings, the derivation note's home; then publication as thermal_model/v1. **Next:** Michal re-runs before the Oct 2 pilot. |
| **G1-27 Renderer alignment** | <span class="status status-partial">Partially</span> | Oct 16 | Sarthak Baral | No RTX mode rasterizes (26 of 26 lanes trace, job 8248); Storm and nvdiffrast rasterize and pass the fixtures on JWST v2 and Roman v3; rasterized_arm v1 published. **Missing:** the paired pilot. **Next:** pilot Oct 14 in the weekly large window. |
| **G1-28 Provenance and custody** | <span class="status status-partial">Partially</span> | Oct 23 | Seema Kavatkar | Portable defaults and attempt 959e27 sealed and repointed (requests 125, 128); raw tree re-baselined with the Roman ephemeris and STPSF package taken in. **Missing:** licence and source decision; the weeks 1 to 6 evidence's producing runs. **Next:** source review Oct 23. |
| **G1-29 Integrated handoff** | <span class="status status-partial">Partially</span> | Oct 9 | Seema Kavatkar | Member drill merged (request 126); ten of 23 current versions reproduce. **Missing:** the integration bundle; reproduction records for 12 versions. **Next:** bundle Oct 9; rebuilds on their routes. |
| **G1-30 Research evidence** | <span class="status status-partial">Partially</span> | Sep 18 | Seema Kavatkar | Claims registry merged and published (request 123). **Missing:** evidence design. **Next:** evidence design to David W. Trott Oct 23. |
<!-- /weekly:tasks -->

## Handoff Status

<!-- weekly:handoffs -->
Locations: assets/ is /data/shared/assets/ and package/ is /data/groups/digital_twin/, the published package after merge.

| Task | Handoff | Due Date | Assigned To | Location | Notes |
| ----- | :---: | :---: | ----- | ----- | ----- |
| **H-02 Mission frames and physics parameters (G1-21, G1-22, G1-10S)** | Yes | Sep 25, Oct 2 | Arthur Perotti, Michal Maciejewski | /data/shared/assets/digital_twin/frame_reference/versions/v1 | Published with its notice to Haibin Zhang and Chi Chun Siu: frame graph, transform cases, epoch fixtures, error budget, Roman ladder and impulsive events. |
| **H-03 Instrument and observation schema, VERITAS H inspector (G1-23, G1-08)** | Partially | Sep 25 | Michal Maciejewski, Arthur Perotti | assets/digital_twin/inspector_microsat_v2/; package/interface/v2/inspector_spec_v1.yaml and pixel_footprint_v1.csv | Inspector v6, specification and footprint published. **Missing:** camera, range and force fixtures. **Next:** fixtures Oct 2; tell Chi Chun Siu the published specification is e498af83, where the Group 2 reference cites abc89ed2. |
| **H-04 Fault taxonomy and event truth (G1-24, G1-12S)** | Partially | Sep 25, Oct 2 | Chenchen Shen | package/config/targets/jwst/fault_registry.yaml; assets/digital_twin/group1_handoff_20260925_r10/faults/; pilot renders not yet named | Registry published at taxonomy in bundle revision 10. **Missing:** two visual families; frozen values and sample budgets. **Next:** Chenchen freezes and publishes them with the Oct 2 pilot. |
| **G1-27 Paired render lanes and fixtures** | Yes | Oct 2 | Sarthak Baral | /data/shared/assets/digital_twin/rasterized_arm/versions/v1; /data/shared/assets/digital_twin/render_lane_explainer/versions/v1 | Published: the rasterized arm with its program, pinned environment and the JWST v2 and Roman v3 fixture certificates, and the lane explainer; a member rebuilt the arm byte for byte. |
<!-- /weekly:handoffs -->

## Risk & Issue History

<!-- weekly:risks -->
| Task | Issue | Assigned To | Date |
| ----- | ----- | ----- | :---: |
| **G1-22, G1-26** | The G1-26 model sheet, due Sep 25, is held by review: its convergence evidence does not resolve the sunshield transient; the Oct 2 pilot depends on it. | Michal Maciejewski | 2026-09-26 |
| **G1-06, G1-14** | A September 13 release chain certified a package whose validation frames did not describe it (caught by the G1-11S pairing); the gate fixed Sep 25 renders every frame from the packaged root. | Sarthak Baral | Sep 24 |
| **G1-27, G1-18** | RTX Real-Time is selectable with its launch flag and costs the same as Real-Time 2.0 (job 7746); whether it rasterizes is unproven, so naming the gap R2P is a program decision. | Sarthak Baral | Sep 12 |
| **G1-22, G1-23, G1-26** | Four physics experiments (microgravity, force and attitude, deployment, thermal optics) have no findings indexed to task cards. | Michal Maciejewski | Sep 12 |
| **G1-04, G1-06** | Render sidecars carry no mission or presentation category; presentation fill light could reach mission data unlabelled. | Seema Kavatkar, Chenchen Shen | Sep 09 |
| **G1-21, G1-29** | Transfer propulsion is outside project scope; the VERITAS mission replays archived masses as a display trajectory, not a navigation solution. | Michal Maciejewski | Sep 22 |
| **G1-25** | The Roman source is a 2015 outreach model; its deviations are in a published discrepancy card, correction decision due October 23. | Michal Maciejewski, Swapnil Daingade | Sep 08 |
<!-- /weekly:risks -->

## Additional Information

The before and after is rendered for comparison, not staged: every version of each telescope is seen whole and front-on through the same camera, fitted to all its versions, lit by the scenes' own sun intensity from just behind the camera and exposed to the same subject brightness, over the scenes' star map shown at display brightness. The release views could not serve, because at true scale they show only close-ups of Roman; clean-room renders of the same cameras are among the options. JWST v2 is a clean-clone rebuild whose 36 of 36 class maps and 8 of 8 release checks carry over; Roman v2 adds the solar-cell grid, the secondary support strut class and photo-evidenced material families, and v3 changes only the pixels in the former sun-shield slots, at most 0.20 percent of a frame, which show from the sun side as light lines between the v2 panels and are gone in v3. The inspector v6 adds the full-size pan-tilt floodlights and the axial thrusters embedded in the arm ends, and its captures pass 23 of 23 in the mission and alternate light. Observatory v3 carries Roman v2, not yet v3.

The render finding changes what the benchmark measures. Real-Time 2.0 is the closest fast lane to the reference (1.68 levels on JWST v2) but it traces and misses the geometry bar at 0.93 px; Hydra Storm rasterizes and holds the bar but casts no shadows on this build and falls 16.09 levels behind on Roman v3. The study therefore carries three arms: nvdiffrast as the rasterized arm, Real-Time 2.0 as the fast-to-reference arm, and the path tracer on the preview materials as the material control, because about half of the rasterized gap is the preview material model rather than the renderer. The published arm reproduces its sealed fixture captures bit for bit, 50 of 50 buffer digests.

This week's package carries 16 videos (ten built this week from the releases' own frames or whole-target renders, the seven-lane film, the nvdiffrast build-up, the RTX lane film and three assembly animations) and 111 alternative figures beside the five below.

![](assets/2026-09-30_r5/f03_raster_pareto.png)

*Figure 3: Fidelity against cost for every lane on JWST v2 over 36 frames: nvdiffrast, the rasterized arm, sits 4.14 levels from the path-traced reference at a small fraction of its cost, and the RTX fast lanes that come closer trace their primary visibility.*

![](assets/2026-09-30_r5/f04_microsat_v6.png)

*Figure 4: The VERITAS H inspector v6 path traced in the mission light: the whole vehicle, the full-size pan-tilt floodlight, the axial thrusters embedded in the arm ends and the bus optics.*

![](assets/2026-09-30_r5/f05_observatory_v3.png)

*Figure 5: Solar System Observatory v3 in the native Isaac Sim viewport during the director tour (15 of 15 steps): the VERITAS H ascent over Earth, the dwells at JWST and at Roman, and the view of Sun-Earth L2.*
