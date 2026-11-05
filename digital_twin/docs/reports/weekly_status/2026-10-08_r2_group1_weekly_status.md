# Weekly Capstone Project Status Report

<!-- weekly:meta -->
| Report Date | Capstone Project Team |
| ----- | ----- |
| **October 8, 2026** | Digital Twin and Asset Benchmark (Group 8) |
<!-- /weekly:meta -->

## Overall Status Summary

**This week we published a damaged James Webb Space Telescope that detection models can learn from: 26 scenes with 55 true-scale damages, each with labels and masks.** Every damage type was rebuilt from NASA flight, test and environment data with physics simulations: micrometeoroid craters and sunshield perforations from impact simulations, sunshield tears from a tear-propagation model of the Kapton film, and sunshield temperatures from a thermal model. The flagship scene carries 7 mirror craters, 9 sunshield perforations and 3 tears; every damage has a stable label id, pixel masks for each camera view, a label any camera placed in the scene can read, and a record of whether each camera can actually see it. Also delivered this week: the recheck of older scene releases (every affected version is already replaced), the dynamics reference trajectories for Groups 2 and 3, an automatic check that keeps personal folders out of published files, and fixes that keep the observatory demo usable by every member.

**The key finding: most real damage is smaller than what the inspector camera can resolve, and the labels say so instead of enlarging the damage.** At the 5 m close-up range one camera pixel covers 1.08 mm, so the camera sees the relief of 4 of the 7 craters and none of the perforations or tears; only magnified views resolve all 7 craters and 8 of the 9 holes. The thermal-infrared camera sees all three tears at 5 m with the improved temperature mapping. Group 2 can train on the damages that are visible and use the rest as hard examples, and Group 3 can choose inspection distances from measured sizes. Still open: the fault pack data package waits on archive space, scene v2 is assembled but not yet released, the new release checks wait on updated contracts, and the thermal model is not yet published. Anomaly scenes **GREEN**; fault pack **YELLOW**; scene v2 **YELLOW**; release checks **YELLOW**; thermal model **YELLOW**; overall **YELLOW**.

![](assets/2026-10-08/f01_damage_site_plans.png)

*Figure 1: Where the flagship damaged scene's 19 damages sit on JWST: the primary mirror from the front with segments by flight label (7 micrometeoroid craters and the 788 mm figure error on segment C3) and the sunshield from the Sun side (9 perforations and 3 tears in the outer layer), each with its id, true size and location.*

![](assets/2026-10-08/f02_damage_gallery.png)

*Figure 2: One damage of each type in a magnified view at 5 m, healthy, damaged and their difference amplified eight times, with the true outline drawn: a 1.25 mm crater on mirror segment C3 (the healthy mirror reflects black space), a 2.19 mm perforation in the outer sunshield layer, and a 100 mm tear whose 7.7 micrometre opening is too narrow to show, so the visible change is the film's shading around it, a known modelling gap.*

## This Week's Milestones

<!-- weekly:this_week -->
| Task | Completed | Due | Assigned To | Notes |
| ----- | :---: | :---: | ----- | ----- |
| **G1-08 Inspector validated package** | No | Oct 2 | Michal Maciejewski, Arthur Perotti | Validate the VERITAS H inspector spacecraft model that Groups 2 and 3 fly and image the telescope with. The model now carries task-sized floodlights (162.10 kg wet), and its sensor specification adds a thermal-infrared camera. **Missing:** the acceptance record against the published model and the frozen specification. **Next:** Michal records the acceptance and freezes the specification by Oct 13. |
| **G1-22, G1-23 and G1-26 physics references** | Partially | Oct 2 | Michal Maciejewski, Arthur Perotti | Deliver the physics references the mission is checked against: orbit and frame references, sensor and force reference cases, and the thermal model. The dynamics reference is delivered: 474 reference trajectories of the inspector around JWST and Roman. The thermal model is selected and holds on a finer time step. **Missing:** camera reference cases, the thermal model publication and the physics write-ups. **Next:** thermal model and specification freeze by Oct 13. |
| **G1-24 and G1-12S damaged JWST for the other teams** | Yes | Oct 2 | Arthur Perotti, Chenchen Shen | Give Groups 2 and 3 a damaged JWST to train detectors and plan inspections on. Published Oct 5 as JWST anomaly scenes v1: 26 scenes with 55 true-scale damages (micrometeoroid craters, sunshield perforations and tears), each with labels and masks; the fault pack's own data package follows under G1-24. |
| **G1-09 Scene v2 and the Roman mission pilot** | No | Oct 9 | Swapnil Daingade, Arthur Perotti | Release the second full JWST scene version with its options for the other teams, and fly the Roman mission pilot. A candidate with telescope, damage scenario and lighting options and the inspector in position was assembled on Oct 6. **Missing:** review, release check and publication; the Roman mission pilot. **Next:** Swapnil submits the candidate Oct 9; publication by Oct 13. |
| **Renderer comparison, rebuild drill, optics report, v2 guide (G1-27, G1-19, G1-11S, G1-16)** | No | Oct 16 | Sarthak Baral, Michal Maciejewski, Seema Kavatkar | Compare the fast and reference renderers on the same scenes, rebuild a scene from scratch as a drill, report the measured optics, and write the v2 user guide. Due Oct 16 and on schedule. **Missing:** all four deliverables. **Next:** renderer comparison Oct 14; drill Oct 12 to 16. |
| **G1-06 and G1-14 Recheck of older releases** | Yes | Oct 9 | Sarthak Baral | Recheck the scene releases approved before the release check was fixed. Five older releases do not match the scene they shipped; all five are already replaced by newer versions, so no new release is needed. |
| **G1-06 Specific release checks** | Partially | Oct 9 | Sarthak Baral | Add specific acceptance checks so a scene cannot ship with missing damage labels, adapter fields, mission frames, sensor schema or provenance. The five checks are written, and every damaged scene passes the damage-label check. **Missing:** the mission contract and sensor specification must first name the current scene versions. **Next:** update both and merge the checks by Oct 13. |
| **G1-28 No personal folders in published files** | Yes | Oct 9 | Arthur Perotti | Make every published file reproducible by any member, with no reference to a personal folder. Published files are now checked automatically for personal folder paths, and the package was cleaned to none. |
| **G1-29 Observatory demo fixes** | Yes | Oct 2 | Arthur Perotti | Keep the Solar System Observatory demo usable by every member. Playback, layout and director controls work at launch, and a member's broken session can be repaired in place. |
<!-- /weekly:this_week -->

## Next Week's Milestones

<!-- weekly:next_week -->
| Task | Due Date | On Track? | Assigned To | Notes |
| ----- | :---: | :---: | ----- | ----- |
| **G1-09 scene v2 request, gate and publication** | Oct 13 | <span class="status status-partial">YELLOW</span> | Swapnil Daingade, Arthur Perotti | Release scene v2 of the JWST digital twin. **Missing:** review, release check and publication of the Oct 6 candidate. **Next:** Swapnil submits it Oct 9; publication by Oct 13. |
| **G1-06 Release checks on updated contracts** | Oct 13 | <span class="status status-partial">YELLOW</span> | Sarthak Baral, Michal Maciejewski | Bring the mission contract and sensor specification up to the current scene versions so the new release checks can pass. **Missing:** both documents still name the previous scene versions. **Next:** Michal updates them; Sarthak runs the checks and merges them. |
| **G1-24 Fault pack data package** | Oct 13 | <span class="status status-partial">YELLOW</span> | Arthur Perotti, Chenchen Shen | Publish the fault pack data package: paired healthy and damaged renders, masks and fault timelines. **Missing:** 24.0 GB of renders must be archived first; the archive had 15.9 GB free on Oct 5. **Next:** free archive space, archive the renders, rebuild and publish. |
| **G1-12S Damaged scenes realism pass** | Oct 16 | <span class="status status-met">GREEN</span> | Arthur Perotti, Chenchen Shen | Make the damaged scenes more realistic. **Missing:** infrared results under the improved temperature mapping, a shading fix around tears, mirror temperatures for craters. **Next:** rerun the main scene and release v2 keeping every label id. |
| **G1-26 Thermal model publication** | Oct 13 | <span class="status status-met">GREEN</span> | Michal Maciejewski | Publish the thermal model behind the telescope's temperature telemetry. **Missing:** archiving the confirming run and writing up the result. **Next:** Michal publishes it by Oct 13. |
| **G1-08 Inspector acceptance and sensor specification** | Oct 13 | <span class="status status-partial">YELLOW</span> | Michal Maciejewski, Arthur Perotti | Record the inspector's acceptance and freeze its sensor specification with the new thermal camera. **Missing:** the acceptance record and the camera reference cases. **Next:** both by Oct 13. |
| **Paired pilot, drill 1, optics report, v2 guide (G1-27, G1-19, G1-11S, G1-16)** | Oct 16 | <span class="status status-partial">YELLOW</span> | Sarthak Baral, Michal Maciejewski, Seema Kavatkar | Compare the fast and reference renderers, run the rebuild drill, report the measured optics and write the v2 user guide. **Missing:** all four. **Next:** renderer comparison Oct 14; drill Oct 12 to 16; report and guide Oct 16. |
<!-- /weekly:next_week -->

## Task Status

Every task card of the group plan, done ones included. Done means every deliverable of the card is delivered and only maintenance remains; an open card's notes state what is missing and the next step.

<!-- weekly:tasks -->
| Task | Status | Due | Assigned To | Notes |
| ----- | :---: | :---: | ----- | ----- |
| **G1-01 Texture conversion** | <span class="status status-met">Done</span> | Sep 18 | Swapnil Daingade | Convert the NASA model's textures into physically based material inputs. Delivered and credited. |
| **G1-02 Target hierarchy** | <span class="status status-met">Done</span> | Aug 28 | Swapnil Daingade | Rebuild the JWST component hierarchy from the NASA model. Delivered; only interface updates with scene v2 remain. |
| **G1-03 Labels and zones** | <span class="status status-partial">Partially</span> | Oct 16 | Chenchen Shen | Label every telescope part and define the inspection zones and keep-out distances. The label and zone contract is published, and the damaged scenes add damage labels on top of the part labels. **Missing:** recorded flights near the inner survey zones. **Next:** two recorded encounters by Oct 16; compatibility review Nov 6. |
| **G1-04 Physical-scale lighting** | <span class="status status-partial">Partially</span> | Oct 16 | Michal Maciejewski | Light the scenes at true solar intensity for each mission condition. Base lighting delivered and credited. **Missing:** the lighting conditions for each mission phase and their handoff to Group 2. **Next:** deliver by Oct 16. |
| **G1-05 Material library** | <span class="status status-met">Done</span> | Sep 25 | Michal Maciejewski | Measured material library for mirror, sunshield, foil and truss. Delivered: every surface is bound to a measured material. |
| **G1-06 Acceptance gate** | <span class="status status-partial">Partially</span> | Oct 13 | Sarthak Baral | The automated release check every scene must pass before publication. Older releases rechecked; five specific new checks written. **Missing:** contracts updated to the current scenes, then the merge. **Next:** both by Oct 13. |
| **G1-07 Scene release v1.1** | <span class="status status-met">Done</span> | Sep 18 | Arthur Perotti | First public scene release. Published and loading for the other teams. |
| **G1-08 Inspector microsat v2** | <span class="status status-partial">Partially</span> | Oct 13 | Michal Maciejewski | The VERITAS H inspector spacecraft model. Updated with task-sized floodlights; a thermal-infrared camera added to its specification. **Missing:** the acceptance record. **Next:** record it and freeze the specification by Oct 13. |
| **G1-09 Scene release v2** | <span class="status status-partial">Partially</span> | Oct 13 | Swapnil Daingade | Second full scene release with telescope, damage and lighting options. Candidate assembled Oct 6. **Missing:** review, release check and publication. **Next:** submit Oct 9; publish by Oct 13. |
| **G1-10S Epoch environment** | <span class="status status-partial">Partially</span> | Oct 9 | Michal Maciejewski | Sun, Earth and ephemeris environment at real mission dates. Flight stages published and reproducible. **Missing:** the early part of Roman's transfer before Sep 5. **Next:** stage revision with the stable package Oct 9. |
| **G1-11S Measured optics v2** | <span class="status status-partial">Partially</span> | Oct 16 | Michal Maciejewski | Second material library from measured optical properties. First measurement run delivered. **Missing:** a stable tolerance and the report. **Next:** rerun; report Oct 16; inclusion decision Oct 23. |
| **G1-12S Anomaly variants** | <span class="status status-partial">Partially</span> | Oct 23 | Arthur Perotti, Chenchen Shen | Damage examples with trustworthy labels for training inspection models. Published Oct 5: 26 scenes with craters, perforations, tears and a mirror figure error, simulated from NASA data. **Missing:** the realism pass and the complete set of damage types. **Next:** realism pass Oct 16; complete set Oct 23. |
| **G1-13 Final scene release** | <span class="status status-not-met">Not started</span> | Oct 23 | Arthur Perotti | The final scene package. **Missing:** the package. **Next:** assembly Oct 19 to 23; freeze Nov 6. |
| **G1-14 Validation renders** | <span class="status status-partial">Partially</span> | Oct 13 | Sarthak Baral | Reference renders that prove each release looks and labels correctly. Older sets rechecked; none needs replacing. **Missing:** the v2 set. **Next:** with the v2 release by Oct 13; cost update to Justin Wei Oct 16. |
| **G1-15S Hero renders** | <span class="status status-not-met">Not started</span> | Nov 2 | Sarthak Baral | Showcase renders and film for the paper and video. **Missing:** shot plan and renders. **Next:** start Nov 2; the renderer film is candidate material. |
| **G1-16 Documentation** | <span class="status status-partial">Partially</span> | Oct 16 | Seema Kavatkar | Reports, guides and documentation for every release. Weekly report, open items and notebook map current. **Missing:** reader-ready v2 guide. **Next:** guide to Crystal and David Oct 16. |
| **G1-17 LOD fidelity study** | <span class="status status-partial">Partially</span> | Oct 16 | Swapnil Daingade | How much geometric detail the scene needs before results change. Baseline credited. **Missing:** the sensitivity report. **Next:** recommendation to Yi-wei, Arturo and Justin Oct 16. |
| **G1-18 Render regression** | <span class="status status-partial">Partially</span> | Oct 9 | Sarthak Baral | Automatic detection of unintended changes in rendered images between releases. Suite and reference images published. **Missing:** mission scenes and wiring into the release check. **Next:** wire it in by Oct 9. |
| **G1-19 Reconstruction drills** | <span class="status status-partial">Partially</span> | Oct 16 | Sarthak Baral | Rebuild a scene from a clean copy to prove it reproduces. Earlier drills credited. **Missing:** the JWST replay at the new scope. **Next:** drill Oct 12 to 16; Roman replay Oct 23. |
| **G1-21 Mission contract** | <span class="status status-met">Done</span> | Sep 25 | Arthur Perotti | The mission and fidelity contract all teams build against. Published; complete. |
| **G1-22 Frame reference** | <span class="status status-met">Done</span> | Oct 2 | Michal Maciejewski | Time, coordinate-frame and orbital-dynamics references. Frame reference published; dynamics reference delivered with 474 reference trajectories. |
| **G1-23 Sensor specification** | <span class="status status-partial">Partially</span> | Oct 13 | Michal Maciejewski | What the inspector's sensors and thrusters can measure and do. Range and force reference cases delivered; a thermal-infrared camera (640 by 512 pixels, 4.29 mm per pixel at 5 m) added to the draft. **Missing:** camera reference cases and the frozen specification. **Next:** both by Oct 13. |
| **G1-24 Fault pack** | <span class="status status-partial">Partially</span> | Oct 13 | Arthur Perotti, Chenchen Shen | Fault types with ground truth for visual, thermal and timeline diagnosis. Rebuilt from NASA data with physics simulations; its damaged scenes are published. **Missing:** the fault pack data package, held until 24.0 GB of renders are archived. **Next:** publish by Oct 13; full pack Oct 23. |
| **G1-25 Target adapter** | <span class="status status-partial">Partially</span> | Oct 9 | Swapnil Daingade | One interface that lets every tool swap JWST for Roman. Roman v3 published; the next adapter schema drafted. **Missing:** the integrated target-swap pilot. **Next:** pilot on the frozen adapter Oct 9. |
| **G1-26 Thermal telemetry** | <span class="status status-partial">Partially</span> | Oct 13 | Michal Maciejewski | Thermal model behind the telescope's temperature telemetry. Model selected and confirmed on a finer time step. **Missing:** publication. **Next:** Michal publishes it by Oct 13. |
| **G1-27 Renderer alignment** | <span class="status status-partial">Partially</span> | Oct 16 | Sarthak Baral | Pair a fast rasterized renderer with the path-traced reference for training and evaluation. The fast rasterized renderer is chosen and published. **Missing:** the paired comparison. **Next:** comparison Oct 14. |
| **G1-28 Provenance and custody** | <span class="status status-partial">Partially</span> | Oct 23 | Seema Kavatkar | Source, licence and custody records for every published artifact. Published files are checked for personal folder paths; current versions are clean. **Missing:** the licence and source decision; the producing runs behind the weeks 1 to 6 evidence. **Next:** source review Oct 23. |
| **G1-29 Integrated handoff** | <span class="status status-partial">Partially</span> | Oct 16 | Seema Kavatkar | One bundle and runbook that reproduce every release, plus the observatory demo. Observatory demo fixes delivered; observatory v3 current. **Missing:** the integration bundle; reproduction records for 12 versions. **Next:** bundle with scene v2 by Oct 16. |
| **G1-30 Research evidence** | <span class="status status-partial">Partially</span> | Oct 23 | Seema Kavatkar | Research claims, evidence and paper liaison. Claims registry published. **Missing:** the evidence design. **Next:** to David W. Trott Oct 23. |
<!-- /weekly:tasks -->

## Handoff Status

<!-- weekly:handoffs -->
Locations: assets/ is /data/shared/assets/ and package/ is /data/groups/digital_twin/, the published package after merge.

| Task | Handoff | Due Date | Assigned To | Location | Notes |
| ----- | :---: | :---: | ----- | ----- | ----- |
| **H-03 Instrument and observation schema, VERITAS H inspector (G1-23, G1-08)** | Partially | Sep 25, Oct 13 | Michal Maciejewski, Arthur Perotti | assets/digital_twin/inspector_microsat_v2/; package/interface/v2/inspector_spec_v1.yaml and pixel_footprint_v1.csv | Inspector model updated; thermal-infrared camera added to the draft specification. **Missing:** the frozen specification with its camera cases. **Next:** publish with the inspector package by Oct 13. |
| **H-04 Fault taxonomy and event truth (G1-24, G1-12S)** | Partially | Sep 25, Oct 2, Oct 13 | Chenchen Shen | assets/digital_twin/jwst_anomaly_scenes/versions/v1 (published); assets/digital_twin/fault_pack/ (after its buffers are sealed) | Damaged scenes, labels, masks and atlas published Oct 5. **Missing:** the fault pack data package. **Next:** archive the renders and publish by Oct 13. |
| **JWST anomaly scenes for Group 2 data generation and Group 3 inspection (G1-12S, G1-24)** | Yes | Oct 2 | Arthur Perotti, Chenchen Shen | assets/digital_twin/jwst_anomaly_scenes/versions/v1 | Published Oct 5: 26 scenes, 55 damages, label table, masks, labelled scene files, atlas and infrared views. |
| **H-02 dynamics reference fixtures for G2-03 and G3-05 (G1-22)** | Yes | Oct 2 | Arthur Perotti | package/docs/handoffs/dynamics_reference_v1 | Delivered Oct 2: 474 reference trajectories, burn and attitude cases, and an error budget. |
<!-- /weekly:handoffs -->

## Risk & Issue History

<!-- weekly:risks -->
| Task | Issue | Assigned To | Date |
| ----- | ----- | ----- | :---: |
| **G1-22, G1-26** | The thermal model is two weeks late: it is selected and confirmed but not yet published, so the thermal side of the telemetry stays provisional. | Michal Maciejewski | Sep 26 |
| **G1-22, G1-23, G1-26** | Four physics experiments (microgravity, force and attitude, deployment, thermal optics) are run but not yet written up as findings, so they cannot be cited. | Michal Maciejewski | Sep 12 |
| **G1-21, G1-29** | The observatory demo flies the VERITAS transfer as a replay of archived trajectories, not a navigation solution; the report and demo must say so before Oct 23. | Michal Maciejewski | Sep 22 |
| **G1-24** | The fault pack data package cannot be published until 24.0 GB of renders are archived; the archive had 15.9 GB free on Oct 5. | Arthur Perotti | Oct 05 |
| **G1-06, G1-21, G1-23** | The new release checks fail on the current scenes until the mission contract and sensor specification are updated to name them. | Sarthak Baral, Michal Maciejewski | Oct 07 |
| **G1-12S, G1-24** | Two label risks in the damaged scenes: repeated path-traced renders differ slightly, so a damage right at the visibility threshold can flip between visible and not; and the film around each tear shades differently from healthy film, which a detector could learn instead of the tear. | Arthur Perotti, Chenchen Shen | Oct 05 |
<!-- /weekly:risks -->

## Additional Information

Each damage type starts from NASA source data and a physics simulation. Craters come from impact simulations at the energy of the 2022 micrometeoroid strike on mirror segment C3 and at laboratory energy, calibrated against a test crater; the simulated displacement and coating damage become the crater's shape and its labels. Perforations come from impacts on the sunshield film at the energies expected once a year, once a decade and once a century, and tears from a model of the Kapton film at its design tension, stopping at the rip-stop strips. Damage is added in its own layer and never alters the base scene, and label ids never change between versions, so the other teams can swap versions without relabelling.

The labels separate three cases: below resolution (smaller than the camera can resolve at that distance), unresolved (large enough and in view, but too faint against its surroundings) and visible, the only case an image-only detector should be trained to find. Difference images are not labels: the film around each tear shades differently from healthy film over a patch much larger than the opening, so a detector trained on differences would learn that modelling gap, which the next version fixes. Ultraviolet is not modelled, insulation loss is not drawn on JWST because its damage model is fitted to Hubble blankets, and the nitrogen leak is carried as ground truth without a visible or thermal signature. The fault pack data package is held because its 24.0 GB of renders must be archived before it can be reproduced from the archive.

Beside the damage work, the recheck of older releases found five versions that do not match the scene they shipped, all already replaced. The release check gained five specific checks, for damage labels, target adapter fields, mission frames, sensor schema and provenance, which merge once the mission contract and sensor specification name the current scenes. The dynamics reference gives Groups 2 and 3 474 reference trajectories of the inspector around JWST and Roman, and the thermal model holds its accuracy on a finer time step.

This week's package carries 12 videos (four built this week from the damage atlas and the physics behind each damage type, and eight impact and tear simulation films) and 72 alternative figures beside the five below. The week's notebook map lists every notebook by task.

![](assets/2026-10-08/f03_crater_physics.png)

*Figure 3: The physics behind a crater: impact simulations at the energy of the 2022 micrometeoroid strike on segment C3 (top) and at laboratory energy (bottom) give the surface displacement, the coating damage classes (intact, delaminated, exposed substrate, spalled, impactor residue) and the radial profile that become the crater's shape and labels.*

![](assets/2026-10-08/f04_crater_true_scale.png)

*Figure 4: What the inspector camera sees of crater A0501 at true scale: nothing from the 25 m survey distance, where a pixel spans 10.8 mm; a few pixels of relief from 5 m, where a pixel spans 1.08 mm; and the full crater only in the magnified view, which is why each damage is labelled by what each view can actually show.*

![](assets/2026-10-08/f05_detection_matrix.png)

*Figure 5: Which camera shows each of the 19 flagship damages at which distance: the inspector's visible camera at the 25 m survey and the 5 m close-up, the magnified view, and the thermal-infrared camera under two temperature mappings; green is visible, amber present but too small or too faint, grey without a temperature source.*
