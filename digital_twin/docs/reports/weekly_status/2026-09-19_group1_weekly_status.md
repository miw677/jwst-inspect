# Weekly Capstone Project Status Report

| Report Date | Capstone Project Team |
|--------------------|--------------------------------------------------------------------------------|
| September 19, 2026 | Group 1, Digital Twin and Asset Benchmark. Physical AI for Autonomous Spacecraft Simulation and Inspection, NVIDIA-sponsored Harvard Extension School capstone. Arthur Perotti (delivery owner), Swapnil Daingade, Sarthak Baral, Chenchen Shen, Michal Maciejewski, Seema Kavatkar. |

## Overall Status Summary

This report follows the September 17 report by two days because the Solar System Observatory, the native true-scale world in which both telescopes fly and the VERITAS H inspector microsat will inspect them, moved from a personal development tree into the Group 1 package and was proven there. The observatory is our answer to the September 18 handoff gate: it composes the published JWST v1.1 and Roman v0.1 twins into one physical solar system driven by SPICE ephemerides, reconstructs both telescopes' published maneuvers (15 burns), carries the inspector's engineering mass model, thrusters and encounter controller, and exposes a Director panel of 115 controls plus a session-bound connector so an agent can build on the live application while reading its Console. On September 19 the relocated launcher opened a real native session on the workstation's RTX PRO 6000 (77.9 frames per second, Console zero errors and ten triaged warnings, maneuver preflight passed) whose control surface is identical to the retained closeout, a verification notebook re-hashed every retained receipt and passed 10 of 10 criteria, and the component suite passed with zero failures across three interpreter lanes. The handoff record, requirement ledger, operator guide and Group 3 world-reuse contract are in the request awaiting review. Status is <span class="status status-met">GREEN</span> on the integration and the September 18 handoff evidence, and <span class="status status-partial">YELLOW</span> on the mission itself: the connected Earth to JWST to Roman to Earth round trip, the visible Sun, whole-Earth layers, the final film and publication remain open and are stated as such in the ledger.

## This Week's Milestones

Cards touched since September 17. Figures A1 to A6 in the appendix show the evidence.

| Task | Completed? | Due Date | Revised Date | Notes |
|--------------------|------------|----------|---------|-------------------------------------------------|
| G1-29 Integrated handoff, runbook and release reproduction (observatory integration) | Partially | Nov 20 | None | Observatory source integrated into the package (226 files relocated, 65 recipes and validators consolidated behind two command fronts, 70 uncited scripts retired to a hash-manifested frozen copy); operator guide, handoff record with the OBS-00 to OBS-21 ledger, warning inventory and Group 3 contract written; verification notebook 10 of 10 criteria green (figure A6). Publication follows the merge. |
| G1-25 Target adapter and Roman mission validation | Partially | Oct 23 | None | The scene adapter composes JWST v1.1 and Roman v0.1 into the observatory stage with hashed selection receipts; the relocated launcher reproduced the retained surface on a live session (figure A1). Roman sustained stationkeeping failed at its fourth correction opportunity and stays open. |
| G1-08 Inspector microsat v2 (VERITAS H) | Partially | Oct 2 | None | Exterior, engineering mass model, thruster set, propellant and battery resources and the encounter controller are in the package; a local survey and retreat have native evidence; the connected mission has no round trip yet. Handoff mass reconciliation now compares within its declared tolerance after eight component tests exposed a bit-exact float comparison. |
| G1-21, G1-22, G1-23 Mission contract, frames and astrodynamics reference, sensor and actuator specification | Partially | Sep 18, Sep 25 | None | The observatory protocol is the requirement record with six status axes per requirement (figure A3); SPICE ephemeris, TDB calendar, five reference frames, ERFA proper motion and aberration, and the inspector's engineering specification are code with component tests. Native acceptance of navigation, sky and the full control matrix is partial. |
| G1-27 Sensor and renderer alignment | Partially | Oct 16 | None | Scientific recorder, capture contract and HDR capture ship with a synchronous render policy enforced at launch; sustained recording under a moving inspector is open. |
| G1-28 Provenance and frozen artifact custody | Partially | Sep 18 | None | Every input recipe records URL, retrieved-at, size and sha256; the legacy layout is frozen with a 732-file manifest; ERFA and the vendored connector sources carry custody records. |
| G1-14 Validation renders per release | Partially | Continuous | None | The v1.1 set stands; the observatory adds per-session native captures with sidecars (figures A1, A2). The card runs through December 9. |
| Component and connector tests | Yes | None | None | 1094 container-lane tests, 1185 validation-lane tests and 39 connector tests with zero failures (figure A5); the residual errors are import gaps each lane covers for the others. Package gate 550 tests green. |

## Next Week's Milestones

| Task | Due Date | On Track? | Notes |
|------------------------------------|---------|-----------|--------------------------------------------|
| Merge and publish the observatory package for Group 3 (G1-29, G1-28), with the world-reuse contract and receiving test | Sep 26 | <span class="status status-met">GREEN</span> | Request open with preflight clean; publication to the shared asset tree follows a non-author review. |
| September 25 freeze: inspector design (G1-08), sensor and actuator specification (G1-23), frame and time reference (G1-22), fault taxonomy (G1-24), label and zone contract (G1-03), material audit (G1-05), regression suite (G1-18), target adapter (G1-25) | Sep 25 | <span class="status status-partial">YELLOW</span> | The inspector and frame specifications now start from code and receipts rather than drafts; the fault taxonomy and regression suite design are not yet written. |
| VERITAS connected mission: Earth launch, JWST encounter, Roman transfer and encounter, Earth return, with the recorder running (G1-08, G1-25, G1-27) | Oct 2 | <span class="status status-partial">YELLOW</span> | Components exist and are individually evidenced; the round trip and Roman stationkeeping are the open work, and no headline claim is made until they pass. |
| Visible photosphere and whole-Earth ocean, cloud, atmosphere and night-light layers (G1-04, G1-10S) | Oct 9 | <span class="status status-partial">YELLOW</span> | The last Sun candidate failed its polar surface-detail comparison for lack of source coverage and was not adopted. |
| Continuous native application film with the Console visible (G1-15S, X-05S) | Oct 9 | <span class="status status-partial">YELLOW</span> | The recorder and capture path exist; the final film waits for the connected mission. |

## Risk And Issue History

| Issue | Assigned To | Date |
|------------------------------------------------------------------|----------------------|------------|
| The connected VERITAS mission has no round trip; Roman sustained stationkeeping failed at its fourth correction opportunity and the commanded transfer passed only as a component. | Arthur Perotti, Michal Maciejewski | 2026-09-19 |
| The visible Sun is not repaired: the retained HMI source lacks polar coverage, so the surface-detail comparison fails and realtime appearance is unresolved. | Arthur Perotti | 2026-09-19 |
| A fresh launch had no Director catalog on its capabilities readback because a transport binding overwrote it; fixed in source and applied to the live session, it shows that a same-session refresh can mask a startup defect, so every launch now reads back the catalog before any change. | Arthur Perotti | 2026-09-19 |
| No single workstation interpreter carries every observatory dependency; the suite runs in three lanes and the package gate refuses the observatory tests with a printed reason rather than silently skipping them. | Arthur Perotti | 2026-09-19 |
| The September 25 fault taxonomy (G1-24) and regression suite design (G1-18) are not yet written. | Seema Kavatkar, Sarthak Baral | 2026-09-19 |
| No inspector microsat asset was validated as a package by the October 2 gate; VERITAS H exists as source and component evidence. | Michal Maciejewski | 2026-09-05 |
| The Roman source is a 2015 outreach visualization; its proportions deviate from the published figures and are disclosed, not corrected. | Swapnil Daingade | 2026-09-08 |
| Flight-stage attitude is constructed geometric pointing, not recovered mission telemetry. | Michal Maciejewski | 2026-09-16 |

## Additional Information

### What The Observatory Is

The Solar System Observatory runs the Sun, the eight planets, the Moon, JWST, Roman and the VERITAS H inspector at true scale in one native Isaac Sim window. Positions come from SPICE ephemerides on a TDB calendar; both telescopes' published maneuvers are reconstructed from their state histories (15 burns, each fit with its endpoint velocity and interior position residual recorded); the inspector carries an engineering mass model with propellant and battery resources and a controller that has flown a local survey and retreat around a target. Presentation is separate from physics: camera motion never changes the physical state, and every Director control explains its prerequisite when it is unavailable. An agent works on the live application through a session-bound connector, reads every Console warning and error as it happens, and loads a source change through a guarded transaction that rolls back if the runtime's owners are disturbed. That is how the presentation surface reached 115 controls with no missing help, and how the one startup defect found this week was seen, fixed and verified on the running application.

### How The GPU Enabled It

The observatory is one persistent RTX renderer on one card: the relocated launch on September 19 ran at 77.9 frames per second at 2560 by 1440 with 3.0 GB of the 97.9 GB card in use while sixteen Earth terrain tiles were built and the sky catalog loaded (figure A1). Capture is synchronous so a scientific frame is the frame that was rendered, and the same session serves the Director, the connector and the recorder without a relaunch. The CPU partition carries what does not need the card: input acquisition, maneuver reconstruction, the component suite in its three lanes and the verification notebook.

### Reporting

Every number above traces to a retained receipt: the relocated-launch record, the connector lifecycle record, the component suite results per lane, the executed verification notebook and its acceptance sheet, and the handoff package manifest with hashes; every appendix figure carries a manifest naming its source renders and their digests. The September 17 report stands as frozen; this report supersedes nothing in it and adds the observatory integration.

## Appendix: Figures

![](assets/2026-09-19/a01_observatory_native_application.png)

Figure A1. The Solar System Observatory as the native application on September 19 after relocation into the package: true-scale heliocentric view with every planet, JWST, Roman and the Sun-Earth L2 reference, the Director panel in the approved palette (VERITAS H in Harvard crimson and disabled until an encounter is initialized, JWST in NVIDIA green, Roman in white), 77.9 frames per second on the team card.

![](assets/2026-09-19/a02_earth_moon_flyover_captures.png)

Figure A2. Native Earth and Moon flyover captures from the retained check of the flyover and stop buttons, manual takeover and camera-only state isolation; the physical state was unchanged by the camera work.

![](assets/2026-09-19/a03_requirement_ledger.png)

Figure A3. The OBS-00 to OBS-21 requirement ledger as six independent status axes (implemented, loaded, component, native, accepted, published) read from the handoff package: nothing is published and acceptance of the connected mission is open.

![](assets/2026-09-19/a04_presentation_and_console.png)

Figure A4. Director controls and Console census at the closeout session: 115 declared definitions, 107 loaded, zero empty tooltips; zero Console errors and ten warnings, each triaged in the warning inventory.

![](assets/2026-09-19/a05_component_suite_lanes.png)

Figure A5. Latest component suite receipt per interpreter lane: zero failures in every lane; the residual errors are the OpenEXR and connector import gaps each lane covers for the others.

![](assets/2026-09-19/a06_verification_acceptance.png)

Figure A6. Acceptance sheet of the handoff verification notebook: ten criteria over source identity, scene fixity, session receipts, presentation, Console, suite lanes, ledger, manifest and agent logs, all passing. Green means the handoff package is intact, not that the mission is accepted.
