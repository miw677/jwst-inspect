# Changes For October 14, 2026

## This Week's Milestones

- **Dropped NX-FAULT:** G1-24 and G1-12S damaged JWST for the other teams
- **Dropped NX-G108:** G1-08 Inspector validated package
- **Dropped NX-OCT16:** Renderer comparison, rebuild drill, optics report, v2 guide
- **Dropped NX-PHYS:** G1-22, G1-23 and G1-26 physics references
- **Dropped NX-V2:** G1-09 Scene v2 and the Roman mission pilot
- **Dropped TW-G106:** G1-06 Specific release checks
- **Dropped TW-OI02:** G1-06 and G1-14 Recheck of older releases
- **Dropped TW-PRIV:** G1-28 No personal folders in published files
- **New NW-ANOM2:** G1-12S Damaged scenes realism pass
- **New NW-G108:** G1-08 Inspector acceptance and sensor specification
- **New NW-G126:** G1-26 Thermal model publication
- **New NW-GATE09:** G1-06 Release checks on updated contracts
- **New NW-OCT16:** Renderer comparison, rebuild drill, optics report, v2 guide
- **New NW-PACK:** G1-24 Fault pack data package
- **New NW-V2:** G1-09 Mission scene release
- **New TW-G104:** G1-04 Flight-reachable lighting
- **New TW-G114:** G1-14 Mission scene validation renders
- **New TW-G118:** G1-18 Render regression status
- **New TW-PHYS:** G1-22 and G1-23 Physics findings
- **New TW-ROMAN:** G1-25 Roman rebuilt on NASA's commissioning model
- **New TW-TRANSFER:** G1-25 Roman evaluation settings
- **TW-OBS due:** Oct 2 to Oct 23

## Next Week's Milestones

- **Dropped NW-ANOM2:** G1-12S Damaged scenes realism pass
- **Dropped NW-G108:** G1-08 Inspector acceptance and sensor specification
- **Dropped NW-G126:** G1-26 Thermal model publication
- **Dropped NW-GATE09:** G1-06 Release checks on updated contracts
- **Dropped NW-OCT16:** Paired pilot, drill 1, optics report, v2 guide
- **Dropped NW-PACK:** G1-24 Fault pack data package
- **Dropped NW-V2:** G1-09 scene v2 request, gate and publication
- **New NW-DRILL:** G1-19 JWST rebuild drill handoff
- **New NW-G103:** G1-03 Recorded flights near the survey zones
- **New NW-G104:** G1-04 Evaluation lighting handoff
- **New NW-G114:** G1-14 Mission scene validation set
- **New NW-G117:** G1-17 Detail sensitivity report
- **New NW-G118:** G1-18 Regression check catch-up
- **New NW-OCT23:** October 23 science content candidate
- **New NW-OPTICS:** G1-11S Optics owner proposal and decision
- **New NW-PAIRED:** G1-27 Production renderer settings

## Task Status

- **TS-G1-06 due:** Oct 13 to Oct 11
- **TS-G1-06 status:** Partially to Done
- **TS-G1-08 due:** Oct 13 to Oct 10
- **TS-G1-08 status:** Partially to Done
- **TS-G1-09 due:** Oct 13 to Oct 11
- **TS-G1-09 status:** Partially to Done
- **TS-G1-10S due:** Oct 9 to Oct 23
- **TS-G1-11S due:** Oct 16 to Oct 23
- **TS-G1-14 due:** Oct 13 to Oct 16
- **TS-G1-16 due:** Oct 16 to Nov 6
- **TS-G1-18 due:** Oct 9 to Oct 23
- **TS-G1-19 assigned:** Sarthak Baral to Swapnil Daingade
- **TS-G1-21 due:** Sep 25 to Oct 11
- **TS-G1-22 due:** Oct 2 to Oct 8
- **TS-G1-23 due:** Oct 13 to Oct 10
- **TS-G1-23 status:** Partially to Done
- **TS-G1-24 due:** Oct 13 to Oct 23
- **TS-G1-25 due:** Oct 9 to Oct 23
- **TS-G1-26 due:** Oct 13 to Oct 23
- **TS-G1-27 due:** Oct 16 to Oct 23

## Handoff Status

- **Dropped HO-ANOM:** JWST anomaly scenes for Group 2 data generation and Group 3 inspection
- **Dropped HO-DYN:** H-02 dynamics reference fixtures for G2-03 and G3-05
- **Dropped HO-H03:** H-03 Instrument and observation schema, VERITAS H inspector
- **Dropped HO-H04:** H-04 Fault taxonomy and event truth
- **New HO-DRILL:** JWST rebuild drill result
- **New HO-DYNREF:** Dynamics reference trajectories
- **New HO-FAULT:** Fault types and event truth
- **New HO-GUIDE:** Reader-ready v2 guide
- **New HO-MISSION:** Mission scene and consumer pilot
- **New HO-OPTICS:** Measured optics comparison report
- **New HO-RENDER:** Production renderer settings
- **New HO-ROMAN:** Roman scene rebuilt on NASA's commissioning model
- **New HO-SENSOR:** Sensor specification and inspector model
- **New HO-THERMAL:** Validated thermal model
- **New HO-TRANSFER:** Roman transfer-ready package

## Risk And Issue History

- **Closed R-CONTRACTS:** The new release checks fail on the current scenes until the mission contract and sensor specification are updated to name them. (Contracts updated and the specific checks pass on both current scenes, Oct 11.)
- **Closed R-FINDINGS:** Four physics experiments (microgravity, force and attitude, deployment, thermal optics) are run but not yet written up as findings, so they cannot be cited. (Four physics experiments written up as findings Oct 8.)
- **Closed R-LABEL-NOISE:** Two label risks in the damaged scenes: repeated path-traced renders differ slightly, so a damage right at the visibility threshold can flip between visible and not; and the film around each tear shades differently from healthy film, which a detector could learn instead of the tear. (Damaged scenes v2: tear shading fixed and visibility verdicts identical across repeated renders, Oct 10.)
- **Closed R-OVERDUE:** The thermal model is two weeks late: it is selected and confirmed but not yet published, so the thermal side of the telemetry stays provisional. (Thermal model published Oct 8.)
- **Closed R-PACK-SPACE:** The fault pack data package cannot be published until 24.0 GB of renders are archived; the archive had 15.9 GB free on Oct 5. (Renders archived and the fault pack published Oct 9.)
- **Closed R-SCOPE:** The observatory demo flies the VERITAS transfer as a replay of archived trajectories, not a navigation solution; the report and demo must say so before Oct 23. (Observatory v4 states on screen and in its guide that the transfer is a replay, Oct 9.)
- **Dropped R-CATEGORY:** Closed Oct 7: render categories and the mission-export guard merged with request 153.
- **Dropped R-GATE-FRAMES:** Closed Oct 7: the re-gate (request 152) found v1.1 and three siblings do not describe their root and Roman v0.1 is unrenderable by a member; all five are superseded, so no version is owed.
- **Dropped R-RENDER:** RTX Real-Time is selectable with its launch flag and costs the same as Real-Time 2.0 (job 7746); whether it rasterizes is unproven, so naming the gap R2P is a program decision.
- **Dropped R-ROMAN:** The Roman source is a 2015 outreach model; its deviations are in a published discrepancy card, correction decision due October 23.
- **New R-FLOODLIGHT:** In the mission scene the inspector's floodlights change a median 17.7 percent of healthy JWST pixels against the release scene, and the cause is not yet explained, so validation images of the mission scene cannot yet be compared directly with the release images.
- **New R-LIGHTING:** Only one of the scenes' lighting conditions per telescope is reachable in flight, and one condition name means a different lighting situation on each telescope; the evaluation lighting must be settled before the production renderer settings of Oct 23.
- **New R-REBUILD:** A member could rebuild the JWST scene and get the published result, but only after adding steps the recorded command does not contain; until the command runs as written, reproduction from a clean copy is not documented.
- **New R-REGRESSION:** The automatic image-regression check has not followed the scene releases: it has no reference images for the current JWST and Roman scenes and the release check does not call it, so an unintended change in rendered images would go unnoticed.
- **R-CONTRACTS status:** none to closed
- **R-FINDINGS status:** none to closed
- **R-LABEL-NOISE status:** none to closed
- **R-OVERDUE status:** none to closed
- **R-PACK-SPACE status:** none to closed
- **R-SCOPE status:** none to closed

## Open Items

- **Closed OI-03:** Index the physics experiments as findings (Closed Oct 8: the four physics experiments are sealed and written up as findings under research/studies/*/findings.)
- **Closed OI-06:** Mission-scope disclosure for the observatory demo (Closed Oct 9: solar_system_observatory v4 discloses the VERITAS replay on screen and in its README; the Roman correction was done with Roman v2 and v3 and now v4.)
- **Closed OI-08:** Publish fault pack v2 (Closed Oct 9: fault_pack v2 published from archived render buffers, and v3 on Oct 10.)
- **Closed OI-10:** Thermal model selection (Closed Oct 8: thermal_model v1 published with the second-account reproduction.)
- **Closed OI-11:** Scene v2 (Closed Oct 11: mission_scene v2 and v3 published with the consumer pilot bundle; the October 6 candidate was reviewed and folded in.)
- **Closed OI-16:** Stop the preview materials wiring bump maps into normal inputs (Closed Oct 8: the release gate refuses any normal input that does not decode as a tangent-space map.)
- **Closed OI-17:** Anomaly scenes realism pass (Closed Oct 10: jwst_anomaly_scenes v2 published with the hole-face fix, repeat-stable labels and crater LWIR at both bracket ends.)
- **Closed OI-18:** Refreeze the mission contract and inspector specification on the current releases (Closed Oct 11: mission contract v1.3 and inspector specification v1.1 frozen; the named checks pass on JWST v2 and Roman v4.)
- **Dropped OI-02:** Re-verify releases certified before the gate fix
- **Dropped OI-04:** Settle what the fast render lane is
- **Dropped OI-05:** Label every render as mission, variation or presentation
- **New OI-19:** Bring the render regression check up to the current scenes
- **New OI-20:** Settle the flight-reachable evaluation lighting
- **New OI-21:** Make the JWST rebuild command run as written
- **New OI-22:** Publish the mission scene validation set and explain the floodlight effect
- **OI-03 status:** none to closed
- **OI-06 status:** none to closed
- **OI-08 status:** none to closed
- **OI-10 status:** none to closed
- **OI-11 status:** none to closed
- **OI-16 status:** none to closed
- **OI-17 status:** none to closed
- **OI-18 status:** none to closed
