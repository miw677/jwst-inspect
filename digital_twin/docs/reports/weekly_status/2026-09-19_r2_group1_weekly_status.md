# Weekly Capstone Project Status Report

| Report Date | Capstone Project Team |
|--------------------|--------------------------------------------------------------------------------|
| September 19, 2026 (revision 2) | Group 1, Digital Twin and Asset Benchmark. Physical AI for Autonomous Spacecraft Simulation and Inspection, NVIDIA-sponsored Harvard Extension School capstone. Arthur Perotti (delivery owner), Swapnil Daingade, Sarthak Baral, Chenchen Shen, Michal Maciejewski, Seema Kavatkar. |

## Overall Status Summary

This revision corrects the September 19 report issued earlier today. Between the two revisions the Solar System Observatory package was published to the shared asset tree with a recorded native application film, and that publication was withdrawn the same evening by the delivery owner. The film showed three Console errors caused by the operator's own recording sequence, was captured from the application window rather than the full display, cut between camera transitions before they completed, and rebuilt Earth terrain live on screen; no connected inspection mission was flown in it. A package that excuses errors in its own demonstration is not a handoff, so nothing from it stands as evidence and no republication happens until the demonstration passes fixed gates: zero Console errors, no cancelled transitions, a full-display recording with the Console readable and the Director fully shown, a rendered frame rate at or above the floor in every chapter, and a connected mission whose every leg is independently replayed. The observatory integration itself stands as reported this morning: the source moved into the Group 1 package, the relocated launcher opened a real native session with zero Console errors, the component suite passed in three interpreter lanes, and the verification notebook passed 10 of 10 criteria. Status is <span class="status status-met">GREEN</span> on the integration, <span class="status status-partial">YELLOW</span> on the September 25 freeze items, and <span class="status status-not-met">RED</span> on the demonstration: the connected Earth to JWST to Roman to Earth mission, the visible Sun, whole-Earth layers, the film and the publication are all open, and the earlier publication is withdrawn.

## This Week's Milestones

Cards touched since September 17. Figures A1 to A5 in the appendix show the evidence; the native application capture of the morning report is withheld until the recording layout meets the owner's contract.

| Task | Completed? | Due Date | Revised Date | Notes |
|--------------------|------------|----------|---------|-------------------------------------------------|
| G1-29 Integrated handoff, runbook and release reproduction (observatory integration) | Partially | Nov 20 | None | Observatory source integrated into the package (226 files relocated, 65 recipes and validators consolidated behind two command fronts, 70 uncited scripts retired to a hash-manifested frozen copy); operator guide, handoff record with the OBS-00 to OBS-21 ledger, warning inventory and Group 3 contract written; verification notebook 10 of 10 criteria green (figure A5). The shared-tree publication made today was withdrawn; publication waits for the demonstration gates. |
| G1-25 Target adapter and Roman mission validation | Partially | Oct 23 | None | The scene adapter composes JWST v1.1 and Roman v0.1 into the observatory stage with hashed selection receipts; the relocated launcher reproduced the retained surface on a live session. Roman sustained stationkeeping failed at its fourth correction opportunity and stays open. |
| G1-08 Inspector microsat v2 (VERITAS H) | Partially | Oct 2 | None | Exterior, engineering mass model, thruster set, propellant and battery resources and the encounter controller are in the package; a local survey and retreat have native evidence; the connected mission has no round trip. Two incompatible vehicle designs were found (a cold-gas proximity system and a separate electric-thruster transfer candidate whose power closure fails); the design is now one chemical transfer module plus the cold-gas system, and the electric candidate is retired as a rejected alternative. |
| G1-21, G1-22, G1-23 Mission contract, frames and astrodynamics reference, sensor and actuator specification | Partially | Sep 18, Sep 25 | None | The observatory protocol is the requirement record with six status axes per requirement (figure A2); SPICE ephemeris, TDB calendar, five reference frames, ERFA proper motion and aberration, and the inspector's engineering specification are code with component tests. Native acceptance of navigation, sky and the full control matrix is partial. |
| G1-27 Sensor and renderer alignment | Partially | Oct 16 | None | Scientific recorder, capture contract and HDR capture ship with a synchronous render policy enforced at launch; sustained recording under a moving inspector is open; the film recorder is being rebuilt to capture the full display and to refuse any take with a Console error. |
| G1-28 Provenance and frozen artifact custody | Partially | Sep 18 | None | Every input recipe records URL, retrieved-at, size and sha256; the legacy layout is frozen with a 732-file manifest; ERFA and the vendored connector sources carry custody records. |
| G1-14 Validation renders per release | Partially | Continuous | None | The v1.1 set stands; the observatory adds per-session native captures with sidecars (figure A1). The card runs through December 9. |
| Component and connector tests | Yes | None | None | 1094 container-lane tests, 1185 validation-lane tests and 39 connector tests with zero failures (figure A4); the residual errors are import gaps each lane covers for the others. Package gate 550 tests green. |

## Next Week's Milestones

| Task | Due Date | On Track? | Notes |
|------------------------------------|---------|-----------|--------------------------------------------|
| Merge the observatory package for Group 3 (G1-29, G1-28), with the world-reuse contract and receiving test | Sep 26 | <span class="status status-met">GREEN</span> | Request open with preflight clean; the merge carries the source, not the demonstration. |
| Publish the observatory demonstration to the shared asset tree (G1-29) | Oct 9 | <span class="status status-not-met">RED</span> | Withdrawn today. Republication is refused until the film passes its gates and the connected mission is independently replayed. |
| September 25 freeze: inspector design (G1-08), sensor and actuator specification (G1-23), frame and time reference (G1-22), fault taxonomy (G1-24), label and zone contract (G1-03), material audit (G1-05), regression suite (G1-18), target adapter (G1-25) | Sep 25 | <span class="status status-partial">YELLOW</span> | The inspector and frame specifications now start from code and receipts rather than drafts; the fault taxonomy and regression suite design are not yet written. |
| VERITAS connected mission: recorded launch and ascent, Earth to JWST rendezvous, two-pass inspection with onboard photographs and coverage, transfer to Roman, Roman inspection, return and Earth capture, each leg independently replayed (G1-08, G1-25, G1-27) | Oct 2 | <span class="status status-not-met">RED</span> | Components exist and are individually evidenced; no leg is solved yet. The mission is solved offline on the CPU partition as a checkpointed trajectory the live application replays, so a multi-month mission can be shown in minutes without faking physics. |
| Visible photosphere and whole-Earth ocean, cloud, atmosphere and night-light layers (G1-04, G1-10S) | Oct 9 | <span class="status status-partial">YELLOW</span> | The last Sun candidate failed its polar surface-detail comparison for lack of source coverage and was not adopted; the polar policy is now an explicit documented mask. |
| Continuous native application film: full display, Console readable, Director fully displayed, frame rate shown, camera always moving, zero errors, every transition completed before the next (G1-15S, X-05S) | Oct 9 | <span class="status status-not-met">RED</span> | The recorded film failed on every one of these and was withdrawn. Every future take is reviewed automatically for freezes, flicker and unplanned cuts and re-recorded on a fresh session until it passes. |

## Risk And Issue History

| Issue | Assigned To | Date |
|------------------------------------------------------------------|----------------------|------------|
| The observatory publication was withdrawn: its film carried three Console errors caused by the recording sequence, a window capture instead of the full display, camera transitions cut before completion and live terrain rebuilds. The recording sequence fired camera changes on fixed delays instead of waiting for each to complete, although a waiting mechanism already existed in the code. | Arthur Perotti | 2026-09-19 |
| Relocating the source changed the cache identity of terrain tiles, surface routes and the ocean selection, because the identity was keyed on file bytes; every cache was unreachable and terrain rebuilt live on screen. Cache identity is now keyed by an explicit contract version. | Arthur Perotti | 2026-09-19 |
| The connected VERITAS mission has no round trip; Roman sustained stationkeeping failed at its fourth correction opportunity and the commanded transfer passed only as a component. Two vehicle designs were in use; one is now chosen. | Arthur Perotti, Michal Maciejewski | 2026-09-19 |
| The visible Sun is not repaired: the retained HMI source lacks polar coverage, so the surface-detail comparison fails and realtime appearance is unresolved. | Arthur Perotti | 2026-09-19 |
| A fresh launch had no Director catalog on its capabilities readback because a transport binding overwrote it; fixed in source and applied to the live session, it shows that a same-session refresh can mask a startup defect, so every launch now reads back the catalog before any change. | Arthur Perotti | 2026-09-19 |
| No single workstation interpreter carries every observatory dependency; the suite runs in three lanes and the package gate refuses the observatory tests with a printed reason rather than silently skipping them. | Arthur Perotti | 2026-09-19 |
| The September 25 fault taxonomy (G1-24) and regression suite design (G1-18) are not yet written. | Seema Kavatkar, Sarthak Baral | 2026-09-19 |
| No inspector microsat asset was validated as a package by the October 2 gate; VERITAS H exists as source and component evidence. | Michal Maciejewski | 2026-09-05 |
| The Roman source is a 2015 outreach visualization; its proportions deviate from the published figures and are disclosed, not corrected. | Swapnil Daingade | 2026-09-08 |
| Flight-stage attitude is constructed geometric pointing, not recovered mission telemetry. | Michal Maciejewski | 2026-09-16 |

## Additional Information

### What The Observatory Is

The Solar System Observatory runs the Sun, the eight planets, the Moon, JWST, Roman and the VERITAS H inspector at true scale in one native Isaac Sim window. Positions come from SPICE ephemerides on a TDB calendar; both telescopes' published maneuvers are reconstructed from their state histories (15 burns, each fit with its endpoint velocity and interior position residual recorded); the inspector carries an engineering mass model with propellant and battery resources and a controller that has flown a local survey and retreat around a target. Presentation is separate from physics: camera motion never changes the physical state, and every Director control explains its prerequisite when it is unavailable. An agent works on the live application through a session-bound connector, reads every Console warning and error as it happens, and loads a source change through a guarded transaction that rolls back if the runtime's owners are disturbed.

### What Went Wrong With The Demonstration

The recorded film was assembled by a script that issued camera changes on fixed delays. Every camera change in the observatory is asynchronous and a new one cancels the one in flight, so the film cut between half-finished transitions, and one flyover was cancelled while its terrain was still being prepared. Three of the requests were issued against the wrong target and produced Console errors in the recording. The capture grabbed the application window, not the display, so the Console and the Director were partly hidden. None of this was a limitation of the world; the waiting mechanism, the error feed and the maximized window already existed and were not used. The correction is a film director that waits for every transition to complete, refuses to start or continue with any Console error, records the full display under a fixed screen layout, keeps the camera moving for the whole film, and is reviewed automatically for freezes and flicker before anyone else sees it.

### How The GPU Enabled It

The observatory is one persistent RTX renderer on one card: the relocated launch on September 19 ran at 77.9 frames per second at 2560 by 1440 with 3.0 GB of the 97.9 GB card in use while sixteen Earth terrain tiles were built and the sky catalog loaded. Capture is synchronous so a scientific frame is the frame that was rendered, and the same session serves the Director, the connector and the recorder without a relaunch. The CPU partition carries what does not need the card: input acquisition, maneuver reconstruction, the offline mission solution, the component suite in its three lanes and the verification notebook.

### Reporting

Every number above traces to a retained receipt: the relocated-launch record, the connector lifecycle record, the component suite results per lane, the executed verification notebook and its acceptance sheet, the handoff package manifest with hashes, and the retirement record of the withdrawn publication. The September 17 reports and the morning September 19 report stand as frozen; this revision supersedes the morning report on the demonstration and publication rows only.

## Appendix: Figures

![](assets/2026-09-19_r2/a01_earth_moon_flyover_captures.png)

Figure A1. Native Earth and Moon flyover captures from the retained check of the flyover and stop buttons, manual takeover and camera-only state isolation; the physical state was unchanged by the camera work.

![](assets/2026-09-19_r2/a02_requirement_ledger.png)

Figure A2. The OBS-00 to OBS-21 requirement ledger as six independent status axes (implemented, loaded, component, native, accepted, published) read from the handoff package: the published axis is empty again after the withdrawal and acceptance of the connected mission is open.

![](assets/2026-09-19_r2/a03_presentation_and_console.png)

Figure A3. Director controls and Console census at the closeout session: 115 declared definitions, 107 loaded, zero empty tooltips; zero Console errors and ten warnings, each triaged in the warning inventory.

![](assets/2026-09-19_r2/a04_component_suite_lanes.png)

Figure A4. Latest component suite receipt per interpreter lane: zero failures in every lane; the residual errors are the OpenEXR and connector import gaps each lane covers for the others.

![](assets/2026-09-19_r2/a05_verification_acceptance.png)

Figure A5. Acceptance sheet of the handoff verification notebook: ten criteria over source identity, scene fixity, session receipts, presentation, Console, suite lanes, ledger, manifest and agent logs, all passing. Green means the handoff package is intact, not that the mission or the demonstration is accepted.
