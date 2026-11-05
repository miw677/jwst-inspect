# Weekly Capstone Project Status Report

| Report Date | Capstone Project Team |
|--------------------|--------------------------------------------------------------------------------|
| September 17, 2026 | Group 1, Digital Twin and Asset Benchmark. Physical AI for Autonomous Spacecraft Simulation and Inspection, NVIDIA-sponsored Harvard Extension School capstone. Arthur Perotti (delivery owner), Swapnil Daingade, Sarthak Baral, Chenchen Shen, Michal Maciejewski, Seema Kavatkar. |

## Overall Status Summary

We have met every Group 1 task due through the September 4 milestone (scene release v1.1, sealed as milestone M2) and closed a second milestone, M3, by rebuilding the Nancy Grace Roman Space Telescope from its raw NASA model through the same pipeline that built JWST and scoring both builds against their delivered references. Since M3 we have added epoch-correct flight stages for both telescopes from JPL Horizons trajectories, calibrated body frames and inertia, a physics validation record that passes 9 of 9 independent checks, a green inspector-physics study, and true-scale flight demonstrations. The detailed Group 1 project plan (planning baseline September 12, 2026) became our active plan today; we now report by milestone and task card, not by calendar week. Status is <span class="status status-met">GREEN</span> on delivered milestones and <span class="status status-partial">YELLOW</span> on the September 18 specification handoffs, which are being written against the newly activated plan.

## This Week's Milestones

Milestones and task cards closed to date. This is the first report in the series, so the table covers the full record.

| Task | Completed? | Due Date | Revised Date | Notes |
|--------------------|------------|----------|---------|-------------------------------------------------|
| G1-01 Model A texture conversion pipeline | Yes | Aug 7 | None | 13 of 13 referenced maps converted at native resolution; two independent conversions match byte for byte. |
| G1-02 Target hierarchy rebuild from NASA Model A | Yes | Aug 28 | None | JWST at metre scale with 18 of 18 posable mirror segments and 5 of 5 separate sunshield layers, structural contract 20 of 20. Roman rebuilt through the same stages under its own contract, 19 of 19, with its monolithic mirror. |
| G1-03 Semantic label set v1 and inspection zones | Yes | Aug 21 | None | 1600 of 1600 meshes labelled; approach corridor, keep-out, standoff and survey zones authored in the target frame. |
| G1-04 Scene lighting at physical scale | Yes | Aug 28 | None | Measured solar-spectrum sun; 36 of 36 validation renders path traced at 1920 by 1080 and 128 samples per pixel; all three lighting presets meet their histogram bar. |
| G1-05 MDL material library v1 | Yes | Sep 4 | None | 1600 of 1600 meshes bound to materials grounded on measured optical constants; gold-to-aluminium luminance ratio 1.503 against 0.864 expected, 0.80 stops inside a 1.0 stop tolerance over 36 renders. Roman variant grounds silver, aluminium and silicon. |
| G1-06 Automated acceptance script | Yes | Sep 4 | None | Eight-dimension release gate passes 8 of 8 in the official and an independent run; 441 of 441 package files listed once with matching hashes; a deliberately broken fixture is rejected. |
| G1-07 Scene release v1.1 | Yes | Sep 4 | None | Published with a stable pointer; 10 of 10 labelled sample frames and one scripted episode pass. Milestone sealed, then reproduced twice (safe replay, clean-clone rebuild), each 39 of 39 acceptance criteria, 441 of 441 manifest files, 373 tests green. |
| G1-14 Validation renders per release | Yes | Continuous | None | 36 path-traced renders with complete sidecars per release against a floor of 12; both full chains re-run September 13 with 36 sidecars each. |
| G1-17 LOD fidelity study | Yes | Aug 28 | None | Fidelity-versus-compute curve and working-detail decision recorded; protected geometry declared per target (mirror, five sunshield layers and secondary support for JWST; mirror, solar-array sunshield, antenna and optical barrel for Roman). |
| G1-19 Reconstruction drills | Partially | Oct 16 | None | Historical credit: clean-clone reproduction of the JWST chain, and Roman rebuilt from raw data through the identical seven-stage chain. Target-swap benchmark GREEN 5 of 5: gate parity 7 of 7, surface distance 0.00001 m or better against a 0.02 m ceiling over 200,000 samples per direction, 10 of 10 scale references within tolerance. The expanded-package replay remains for October. |
| G1-25 Target adapter and Roman validation | Partially | Sep 18, Oct 23 | None | Asset build complete: Roman scene package v0.1 with a 7 of 7 release gate and 431 of 431 provenance rows; side-by-side stages (NASA-delivered beside rebuilt) and a six-angle render gallery for both telescopes. Mission surfaces, safety volumes and fault mapping are open. |
| G1-10S Epoch-driven environment module | Partially | Oct 9 | None | Component exists: flight stages v3 for both telescopes from Horizons state vectors (Roman arc to October 12), calibrated body frames, star-dome alignment (29 of 30 stars matched, 0.0016 degree median residual), mounted cameras. Physics validation 9 of 9: gravity residual 3.7e-5 (JWST) and 6.0e-6 (Roman) of the modelled acceleration, interpolant error 0.6 m and 5.9 m, attitude inside both elongation windows. The frozen sun-vector tolerance and 20 held-out epoch probes are open. |
| Inspector physics study (fixtures for G1-08, G1-22, G1-23, G1-26) | Yes | Sep 25, Oct 2 | None | Full-mode runs green: body frames and mass 5 of 5 (JWST mirror span 6.592 m against 6.6 m), microgravity 4 of 4, force and attitude 6 of 6 (30-day gravity-only residual 1262 km falls to 269 km with radiation pressure, budget 2000 km), deployment mechanisms 4 of 4 (825 micrometeoroid impulses against a Poisson expectation of 800), thermal-optics 5 of 5 (shield stack 367.1 K hot to 72.8 K cold; point-spread width 0.0653 arcsec against 0.0641 expected). |
| Flight demonstrations (groundwork for G1-15S, X-05S) | Yes | Dec 4 | None | True-scale scenes of the Sun, Earth, Moon and both telescopes at real radii and Horizons positions in the rotating Sun-Earth frame, nothing enlarged; deterministic films for JWST, Roman and the dual scene with every frame traceable to its epoch, camera, exposure and telemetry row; a five-page physics brief accompanies them. |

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

The Group 1 detailed project plan, planning baseline September 12, 2026, became the active plan on September 17. It retains task ids G1-01 to G1-19 with their original titles, adds G1-21 to G1-30 for the expanded mission (mission contract, frames and astrodynamics, inspector sensors and actuators, multimodal anomaly truth, target adapter, thermal telemetry, renderer alignment, provenance, integrated handoff, research evidence), and supersedes the kickoff plan on scope, tasks and dates. Weeks 1 to 6 stay sealed as history.

This is the first report on the faculty template; a report is generated and frozen with its date every week, and a superseded report is never edited. Every number above traces to an executed notebook and its acceptance record, or to a sealed milestone record, retained in the published Group 1 tree. The flight physics brief and the demonstration films are available on request.
