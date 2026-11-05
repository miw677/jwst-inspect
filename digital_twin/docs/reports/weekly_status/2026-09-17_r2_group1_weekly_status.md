# Weekly Capstone Project Status Report

| Report Date | Capstone Project Team |
|--------------------|--------------------------------------------------------------------------------|
| September 17, 2026 | Group 1, Digital Twin and Asset Benchmark. Physical AI for Autonomous Spacecraft Simulation and Inspection, NVIDIA-sponsored Harvard Extension School capstone. Arthur Perotti (delivery owner), Swapnil Daingade, Sarthak Baral, Chenchen Shen, Michal Maciejewski, Seema Kavatkar. |

## Overall Status Summary

We have met every Group 1 task due through the September 4 milestone (scene release v1.1, sealed as milestone M2) and closed a second milestone, M3, with our headline result so far: one reproducible pipeline that turns a raw NASA 3D model into a certified, physically grounded digital twin ran end to end on two telescopes. It built JWST, then rebuilt the newly launched Nancy Grace Roman Space Telescope from its raw model with no change to the code, only a target configuration, and a paired benchmark scored both twins against their delivered references under identical criteria: release gates 7 of 7 on both, geometry preserved to a few micrometres, benchmark verdict GREEN 5 of 5. Every stage of that pipeline runs on the workstation's two NVIDIA RTX PRO 6000 GPUs through Omniverse and Isaac Sim, from path-traced validation renders to physics fixtures. Since M3 we have added epoch-correct flight stages for both telescopes from JPL Horizons trajectories, calibrated body frames and inertia, a physics validation record that passes 9 of 9 independent checks, a green inspector-physics study, and true-scale flight demonstrations. The detailed Group 1 project plan (planning baseline September 12, 2026) became our active plan today; we now report by milestone and task card, not by calendar week. Status is <span class="status status-met">GREEN</span> on delivered milestones and <span class="status status-partial">YELLOW</span> on the September 18 specification handoffs, which are being written against the newly activated plan.

## This Week's Milestones

Milestones and task cards closed to date. This is the first report in the series, so the table covers the full record. Figures A1 to A15 in the appendix show the results.

| Task | Completed? | Due Date | Revised Date | Notes |
|--------------------|------------|----------|---------|-------------------------------------------------|
| G1-01 Model A texture conversion pipeline | Yes | Aug 7 | None | 13 of 13 referenced maps converted at native resolution; two independent conversions match byte for byte. |
| G1-02 Target hierarchy rebuild from NASA Model A | Yes | Aug 28 | None | JWST at metre scale with 18 of 18 posable mirror segments and 5 of 5 separate sunshield layers, structural contract 20 of 20. Roman rebuilt through the same stages under its own contract, 19 of 19, with its monolithic mirror (figures A4 to A7). |
| G1-03 Semantic label set v1 and inspection zones | Yes | Aug 21 | None | 1600 of 1600 meshes labelled; approach corridor, keep-out, standoff and survey zones authored in the target frame (figure A8). |
| G1-04 Scene lighting at physical scale | Yes | Aug 28 | None | Measured solar-spectrum sun; 36 of 36 validation renders path traced at 1920 by 1080 and 128 samples per pixel; all three lighting presets meet their histogram bar (figure A9). |
| G1-05 MDL material library v1 | Yes | Sep 4 | None | 1600 of 1600 meshes bound to materials grounded on measured optical constants; gold-to-aluminium luminance ratio 1.503 against 0.864 expected, 0.80 stops inside a 1.0 stop tolerance over 36 renders. Roman variant grounds silver, aluminium and silicon. |
| G1-06 Automated acceptance script | Yes | Sep 4 | None | Eight-dimension release gate passes 8 of 8 in the official and an independent run; 441 of 441 package files listed once with matching hashes; a deliberately broken fixture is rejected. |
| G1-07 Scene release v1.1 | Yes | Sep 4 | None | Published with a stable pointer; 10 of 10 labelled sample frames and one scripted episode pass. Milestone sealed, then reproduced twice (safe replay, clean-clone rebuild), each 39 of 39 acceptance criteria, 441 of 441 manifest files, 373 tests green. |
| G1-14 Validation renders per release | Yes | Continuous | None | 36 path-traced renders with complete sidecars per release against a floor of 12, five buffers each; both full chains re-run September 13 with 36 sidecars each. |
| G1-17 LOD fidelity study | Yes | Aug 28 | None | Fidelity-versus-compute curve and working-detail decision recorded; protected geometry declared per target (mirror, five sunshield layers and secondary support for JWST; mirror, solar-array sunshield, antenna and optical barrel for Roman). |
| G1-19 Reconstruction drills | Partially | Oct 16 | None | Historical credit: clean-clone reproduction of the JWST chain, and Roman rebuilt from raw data through the identical seven-stage chain. Target-swap benchmark GREEN 5 of 5: gate parity 7 of 7, chamfer distance 2.1 micrometres (JWST) and 6.3 micrometres (Roman) against a 0.02 m ceiling, F-score 1.0 at 5 mm, 10 of 10 scale references within tolerance (figures A1, A10). The expanded-package replay remains for October. |
| G1-25 Target adapter and Roman validation | Partially | Sep 18, Oct 23 | None | Asset build complete: Roman scene package v0.1 with a 7 of 7 release gate and 431 of 431 provenance rows; side-by-side stages (NASA-delivered beside rebuilt) and a six-angle render gallery for both telescopes (figures A2, A3, A7). Mission surfaces, safety volumes and fault mapping are open. |
| G1-10S Epoch-driven environment module | Partially | Oct 9 | None | Component exists: flight stages v3 for both telescopes from Horizons state vectors (Roman arc to October 12), calibrated body frames, star-dome alignment (29 of 30 stars matched, 0.0016 degree median residual, figure A15), mounted cameras. Physics validation 9 of 9: gravity residual 3.7e-5 (JWST) and 6.0e-6 (Roman) of the modelled acceleration, interpolant error 0.6 m and 5.9 m, attitude inside both elongation windows. The frozen sun-vector tolerance and 20 held-out epoch probes are open. |
| Inspector physics study (fixtures for G1-08, G1-22, G1-23, G1-26) | Yes | Sep 25, Oct 2 | None | Full-mode runs green: body frames and mass 5 of 5 (JWST mirror span 6.592 m against 6.6 m), microgravity 4 of 4, force and attitude 6 of 6 (30-day gravity-only residual 1262 km falls to 269 km with radiation pressure, budget 2000 km, figure A14), deployment mechanisms 4 of 4 (825 micrometeoroid impulses against a Poisson expectation of 800), thermal-optics 5 of 5 (shield stack 367.1 K hot to 72.8 K cold; point-spread width 0.0653 arcsec against 0.0641 expected). |
| Flight demonstrations (groundwork for G1-15S, X-05S) | Yes | Dec 4 | None | True-scale scenes of the Sun, Earth, Moon and both telescopes at real radii and Horizons positions in the rotating Sun-Earth frame, nothing enlarged; deterministic films for JWST, Roman and the dual scene with every frame traceable to its epoch, camera, exposure and telemetry row (figures A12, A13); a five-page physics brief accompanies them. |

## Next Week's Milestones

| Task | Due Date | On Track? | Notes |
|------------------------------------|---------|-----------|--------------------------------------------|
| September 18 gate: mission contract draft (G1-21), evidence and provenance index (G1-28), JWST and Roman package handoff (G1-07, G1-25), measurement specification draft (G1-23), regression suite design freeze (G1-18) | Sep 18 | <span class="status status-partial">YELLOW</span> | The drafts are being written against the plan activated today; the evidence they index exists (sealed milestones, Roman build, flight stages, physics study). |
| September 25 freeze: inspector design (G1-08), sensor and actuator specification (G1-23), frame and time reference contract (G1-22), fault taxonomy (G1-24), label and zone contract (G1-03), material audit (G1-05), regression suite first implementation (G1-18), target adapter (G1-25) | Sep 25 | <span class="status status-partial">YELLOW</span> | No inspector asset exists yet; the force, torque, wheel and deployment fixtures already pass, so the specification starts from measured inputs rather than assumptions. |
| October 2 pilot: validated epoch environment and dynamics fixtures (G1-10S, G1-22), sensor fixtures (G1-23), anomaly pilot (G1-12S, G1-24), thermal telemetry pilot (G1-26), validated inspector asset (G1-08) | Oct 2 | <span class="status status-met">GREEN</span> | Epoch environment and dynamics validation already exist ahead of the gate; the anomaly pilot starts September 21. |
| October 9 release: scene v2 (G1-09), stable epoch module (G1-10S), Roman mission pilot (G1-25), consumer integration bundle (G1-29) | Oct 9 | <span class="status status-met">GREEN</span> | The seven-stage build chain is green on both targets; v2 integrates the inspector, mission lighting and the anomaly pilot into that chain. |
| October 16 and 23: paired rendering pilot (G1-27), reconstruction drill 1 (G1-19), scientific content candidate (G1-13) | Oct 16, Oct 23 | <span class="status status-met">GREEN</span> | The drill reuses the proven clean-clone and Roman rebuild method; the content candidate freezes model-visible geometry, materials, sensors and faults for production data. |

## Risk And Issue History

| Issue | Assigned To | Date |
|------------------------------------------------------------------|----------------------|------------|
| The September 18 specification drafts (mission contract, sensor and actuator specification, target adapter schema, evidence index) are not yet written; a slip compresses the September 25 freeze. | Arthur Perotti, Michal Maciejewski, Swapnil Daingade, Seema Kavatkar | 2026-09-17 |
| No inspector microsat asset exists; G1-08 must reach design freeze September 25 and a validated package October 2 for Group 3's dynamics pilot. | Michal Maciejewski | 2026-09-05 |
| Microgravity, force and attitude, deployment and thermal-optics experiments are green with retained acceptance records, but the plan requires their protocols and evidence indexed to task cards before they count as complete. | Seema Kavatkar | 2026-09-12 |
| Both fast and reference RTX render modes are path-tracing based; a fast-versus-reference comparison cannot be labelled rasterized versus path traced unless the fast lane is verified to rasterize. | Sarthak Baral | 2026-09-12 |
| The Roman source is a 2015 outreach visualization; its mirror span measures 14.8 percent over the published figure and other proportions deviate. Deviations are disclosed as model deviations, not corrected. | Swapnil Daingade | 2026-09-08 |
| Flight-stage attitude is constructed geometric pointing, not recovered mission telemetry; the Roman transfer arc before September 5 exceeds the 100 m interpolation tolerance on the 6 hour ephemeris grid and is reported, not scored. | Michal Maciejewski | 2026-09-16 |
| Presentation lighting (gallery fill light, per-view exposure) is recorded in every render sidecar and must stay out of mission training and evaluation renders. | Sarthak Baral | 2026-09-09 |
| The glare consistency margin is thin: the v1.1 gold-to-aluminium ratio passes on 0.80 of its 1.0 stop allowance, so the tolerance is not tightened until the measured-optics comparison (G1-11S) reports. | Michal Maciejewski | 2026-09-05 |

## Additional Information

### Headline Milestone: One Pipeline, Two Telescopes, From Raw Data

The main deliverable so far is not a scene but a reproducible way of making scenes. Seven chained stages (calibrated environment, geometry rebuild, measured materials, labels and zones, physics overlay, validation renders, release gate) take a raw NASA 3D model and produce a certified digital twin, and the same chain built both telescopes with no code change between them, only a per-target configuration that states what the target is (18 mirror segments and five membranes for JWST, one monolithic mirror and no membranes for Roman). Each twin passes its release gate 7 of 7 with complete provenance (470 of 470 rows for JWST, 431 of 431 for Roman), and the paired benchmark that scored them returned GREEN 5 of 5. Roman was rebuilt and benchmarked within days of its raw model being converted, while the telescope itself is in transfer to L2.

Compared with the delivered models, the rebuilt twins keep the geometry (chamfer distance 2.1 micrometres for JWST and 6.3 micrometres for Roman against a 0.02 m ceiling, F-score 1.0 at 5 mm) and add what the delivered files lack: metre scale and a consistent frame (the raw Roman conversion arrives at 27 times the observatory's size), repaired topology (zero-area faces removed, normals fixed, points welded; 36 missing-normal failures caught and fixed on Roman), an addressable component hierarchy, materials grounded on measured optical constants instead of the shipped shading networks, native-resolution textures where the source has them, semantic and instance labels with depth and normal buffers, a measured solar spectrum with calibrated exposure, and a manifest that lists every file once with its hash. Figure A1 shows both telescopes before and after through the same camera and exposure, with the luminance difference beside them; figures A2 and A3 place the delivered model and the rebuild in one frame; figures A4 and A5 show the JWST rebuild stage by stage. The dimensional caveats of the Roman outreach model are disclosed as model deviations, not silently corrected. The whole chain reproduces from a clean clone, and the M2 record it produced was replayed and reproduced with 39 of 39 criteria unchanged.

### How The NVIDIA GPUs Enabled It

The twin pipeline is GPU work end to end, and every number below was measured on the workstation's two NVIDIA RTX PRO 6000 GPUs. Rendering runs through the Omniverse RTX path tracer inside Isaac Sim 6.0.1: each release produces 36 validation renders at 1920 by 1080 and 128 samples per pixel with the RTX denoiser, and every render is one pass that emits five buffers at once (colour, depth, normals, semantic class, instance identity), so a training image and its ground truth are never out of step (figure A8). A 128-sample view of Roman renders in about 10 s; the gallery and side-by-side renders in figures A2, A3, A6 and A7 use 1024 samples per pixel. The path tracer's own noise is measured, not assumed: a 64, 256 and 1024 sample-per-pixel ladder gave convergence residuals of 0.0077, 0.0042 and 0.0011 for JWST and 0.0136, 0.0078 and 0.0032 for Roman, and every visual claim in the benchmark is made against that floor.

The render stage dominates the chain (figure A11): 3463 s of the 4973 s JWST chain and 3202 s of the 4129 s Roman chain in the benchmark run, with the six other stages together taking the remainder. That cost is what the GPUs buy us in physical fidelity: measured gold, aluminium, kapton, silver and silicon appear on the twins as MDL materials evaluated by the path tracer, glare is a measured luminance ratio rather than an artistic choice, and the sunshield's shadow is physically dark. Three concurrent 1080p render workers were measured to need 34,806 MiB of device memory, which is why the render stage was tuned by measurement rather than guesswork and why the per-week processing time of the pipeline fell from 7038 s to 3633 s (1.94 times) during M2. The render stage is instrumented with NVTX ranges and profiled with Nsight Systems: the Roman run records 1009 RTX render captures totalling 686 s, 176 noise-floor sweep renders at up to 1024 samples per pixel totalling 3511 s, and 2162 device-to-host buffer copies totalling 1.6 s, so we know where the GPU time goes.

Isaac Sim's PhysX engine carries the physics: force-free motion, floating-origin rebases, constant-force parabolas, the analytic force and torque response of the calibrated inertia, a reaction-wheel slew that settles to 0.0000 degrees with exact momentum exchange, a hinged deployment on a free base, wheel imbalance tones and Poisson micrometeoroid impulses were all measured inside the scene and all passed their fixtures. Replicator's persistent render product exported 245 time-sampled frames of the flight stage in one session. The true-scale demonstration scenes, 6835 prims with the full 5582-prim JWST asset, hold 29.6 to 36.0 frames per second in all three RTX modes (ray-traced lighting, real-time path tracing, path tracing) while the timeline plays, at a peak of 3841 MiB of device memory, and moving the sub-pixel spacecraft mesh out of the per-frame transform raised the overview from 3.4 to 20.7 frames per second. OpenUSD composition is what makes the layered scenes possible at all: the JWST side-by-side stage composes 9288 prims from the delivered model, the rebuilt release and a shared epoch environment without copying any of them.

### Plan And Reporting

The Group 1 detailed project plan, planning baseline September 12, 2026, became the active plan on September 17. It retains task ids G1-01 to G1-19 with their original titles, adds G1-21 to G1-30 for the expanded mission (mission contract, frames and astrodynamics, inspector sensors and actuators, multimodal anomaly truth, target adapter, thermal telemetry, renderer alignment, provenance, integrated handoff, research evidence), and supersedes the kickoff plan on scope, tasks and dates. Weeks 1 to 6 stay sealed as history.

This is the first report on the faculty template; a report is generated and frozen with its date every week, and a superseded report is never edited. Every number above traces to an executed notebook and its acceptance record, or to a sealed milestone record, retained in the published Group 1 tree; every appendix figure carries a manifest naming its source renders and their digests. The flight physics brief and the demonstration films are available on request.

## Appendix: Figures

![](assets/2026-09-17/a01_reference_vs_rebuild_both_targets.png)

Figure A1. Before and after, both telescopes. Delivered reference (left) beside the finished rebuild (centre) through the same camera and exposure, with the absolute luminance difference (right); JWST in the top two rows, Roman in the bottom two. Mean absolute luminance differences 0.0086 and 0.0470 (JWST), 0.0304 and 0.0734 (Roman), all above the measured render noise floor of 0.0017 and 0.0019, as the measured materials and calibrated exposure intend.

![](assets/2026-09-17/a02_jwst_delivered_beside_rebuilt.png)

Figure A2. JWST in one frame: the NASA-delivered model (left) beside the twin rebuilt from raw data (right), path traced at 1024 samples per pixel with a declared presentation fill light. The rebuild shows the five separate sunshield membranes and the measured gold.

![](assets/2026-09-17/a03_roman_delivered_beside_rebuilt.png)

Figure A3. Roman in one frame: the NASA-delivered outreach model (left) beside the twin rebuilt from raw data (right), same renderer and exposure protocol as the JWST pair. The rebuild grounds the mirror on protected silver rather than the delivered tint.

![](assets/2026-09-17/a04_jwst_rebuild_ladder_geometry.png)

Figure A4. JWST rebuild ladder, geometry: the delivered export as it arrives, our raw conversion with axes and scale untouched, the model normalized to the contract frame and metre scale, and the named component hierarchy with source copies deactivated.

![](assets/2026-09-17/a05_jwst_rebuild_ladder_appearance.png)

Figure A5. JWST rebuild ladder, appearance: topology repaired (zero-area faces removed, normals fixed, points welded), measured materials bound, converted textures bound, and the release candidate at its calibrated exposure.

![](assets/2026-09-17/a06_jwst_rebuilt_six_views.png)

Figure A6. The rebuilt JWST twin from six canonical angles, path traced at 1024 samples per pixel: 18 posable mirror segments, five separate sunshield membranes, bus, solar array and deployment tower.

![](assets/2026-09-17/a07_roman_rebuilt_six_views.png)

Figure A7. The rebuilt Roman twin from the same six angles: monolithic silver primary mirror, optical barrel, solar-array sunshield and high-gain antenna, built by the same seven stages under Roman's own target contract.

![](assets/2026-09-17/a08_jwst_render_buffers.png)

Figure A8. One validation view of scene release v1.1 as four of its five buffers: colour (path traced at 128 samples per pixel), surface normals, semantic class (12 classes present) and instance identity (192 instances). Every release render carries these plus a depth buffer from one path-traced pass.

![](assets/2026-09-17/a09_jwst_lighting_presets.png)

Figure A9. The three shipped lighting presets under the measured solar spectrum, each at its own calibrated exposure: sun on the gold (glare), sun behind the membranes (backlit), and low sun (relief by shadow).

![](assets/2026-09-17/a10_geometry_fidelity_both_targets.png)

Figure A10. Geometry fidelity of both rebuilds against their delivered references: chamfer distance 2.1 micrometres (JWST) and 6.3 micrometres (Roman) against the 0.02 m ceiling, F-score 1.0 at 5, 20 and 50 mm over 20,000 surface samples.

![](assets/2026-09-17/a11_chain_wall_clock_both_targets.png)

Figure A11. Wall clock per stage for the JWST (baseline) and Roman (swap) chains: 4973 s and 4129 s in total, of which the path-traced validation render stage is 3463 s and 3202 s.

![](assets/2026-09-17/a12_flight_demo_jwst_sunward.png)

Figure A12. A frame of the true-scale flight demonstration: JWST on 2026-09-12 in the rotating Sun-Earth frame with its sunshield toward the Sun, the velocity arrow, the halo-orbit inset, and the telemetry block computed from the validated tables. The footer states that the attitude is constructed, not recovered mission telemetry.

![](assets/2026-09-17/a13_flight_demo_dual_orbit.png)

Figure A13. The dual scene at true scale on 2026-10-02: Earth at the centre of the Moon's orbit, Roman's transfer threading out to L2 and JWST's halo loop, nothing enlarged, with mission time running at a labelled rate.

![](assets/2026-09-17/a14_propagation_residuals.png)

Figure A14. Held-out propagation residuals over 30 days from 2026-08-01: point-mass gravity with indirect terms alone drifts to 1262 km; adding the documented cannonball radiation pressure holds the residual at 269 km against a 2000 km budget.

![](assets/2026-09-17/a15_stardome_alignment.png)

Figure A15. Star-dome alignment: rendered star fields identified against the Gaia catalogue, 29 of 30 matches at a 0.0016 degree median residual, a pure 180 degree spin with 0.001 degree pole tilt.
