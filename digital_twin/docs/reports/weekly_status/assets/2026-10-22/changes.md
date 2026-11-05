# Changes For October 22, 2026

## This Week's Milestones

- **Dropped NW-ANOM2:** G1-12S Damaged scenes realism pass
- **Dropped NW-G108:** G1-08 Inspector acceptance and sensor specification
- **Dropped NW-G126:** G1-26 Thermal model publication
- **Dropped NW-GATE09:** G1-06 Release checks on updated contracts
- **Dropped NW-OCT16:** Renderer comparison, rebuild drill, optics report, v2 guide
- **Dropped NW-PACK:** G1-24 Fault pack data package
- **Dropped NW-V2:** G1-09 Mission scene release
- **Dropped TW-G104:** G1-04 Flight-reachable lighting
- **Dropped TW-G114:** G1-14 Mission scene validation renders
- **Dropped TW-G118:** G1-18 Render regression status
- **Dropped TW-OBS:** G1-29 Observatory demo version 4
- **Dropped TW-PHYS:** G1-22 and G1-23 Physics findings
- **Dropped TW-ROMAN:** G1-25 Roman rebuilt on NASA's commissioning model
- **Dropped TW-TRANSFER:** G1-25 Roman evaluation settings
- **New NW-DRILL:** G1-19 JWST rebuild drill
- **New NW-G103:** G1-03 Recorded flights near the survey zones
- **New NW-G104:** G1-04 Evaluation lighting handoff
- **New NW-G114:** G1-14 Mission scene validation set
- **New NW-G117:** G1-17 Detail sensitivity report
- **New NW-G118:** G1-18 Regression check catch-up
- **New NW-OCT23:** October 23 science content candidate
- **New NW-OPTICS:** G1-11S Optics owner proposal and decision
- **New NW-PAIRED:** G1-27 Production renderer settings
- **New TW-ANOM3:** G1-12S and G1-24 Damaged scenes version 3
- **New TW-G128:** G1-28 Listing and licence checks
- **New TW-ROMANDRILL:** G1-19 Roman rebuild drill
- **New TW-S2R:** G1-04 Comparison with a real photograph

## Next Week's Milestones

- **Dropped NW-DRILL:** G1-19 JWST rebuild drill handoff
- **Dropped NW-G103:** G1-03 Recorded flights near the survey zones
- **Dropped NW-G104:** G1-04 Evaluation lighting handoff
- **Dropped NW-G114:** G1-14 Mission scene validation set
- **Dropped NW-G117:** G1-17 Detail sensitivity report
- **Dropped NW-G118:** G1-18 Regression check catch-up
- **Dropped NW-OCT23:** October 23 science content candidate
- **Dropped NW-OPTICS:** G1-11S Optics owner proposal and decision
- **Dropped NW-PAIRED:** G1-27 Production renderer settings
- **New NX-BUNDLE:** G1-29 Consolidated handoff bundle
- **New NX-CONTENT:** October 23 content candidate
- **New NX-EPOCH:** G1-10S Roman flight stage revision
- **New NX-EVIDENCE:** G1-30 Evidence design
- **New NX-FINAL:** G1-13 Final scene assembly
- **New NX-LICENCE:** G1-28 Licence and source review
- **New NX-OPTICS:** G1-11S Optics inclusion decision
- **New NX-RECORD:** G1-19 Recorded command that runs as written
- **New NX-RENDER:** G1-27 Production renderer settings and exposure
- **New NX-THERMAL:** G1-26 Thermal inclusion decision
- **New NX-ZONES:** G1-03 Recorded flights near the survey zones

## Task Status

- **TS-G1-03 due:** Oct 16 to Oct 28
- **TS-G1-04 due:** Oct 16 to Nov 6
- **TS-G1-13 due:** Oct 23 to Nov 6
- **TS-G1-14 due:** Oct 16 to Nov 6
- **TS-G1-17 due:** Oct 16 to Oct 19
- **TS-G1-17 status:** Partially to Done
- **TS-G1-18 assigned:** Sarthak Baral to Sarthak Baral, Arthur Perotti
- **TS-G1-18 due:** Oct 23 to Nov 6
- **TS-G1-19 assigned:** Swapnil Daingade to Swapnil Daingade, Sarthak Baral
- **TS-G1-19 due:** Oct 16 to Dec 9
- **TS-G1-29 due:** Oct 16 to Oct 28

## Handoff Status

- **Dropped HO-DYNREF:** Dynamics reference trajectories
- **Dropped HO-FAULT:** Fault types and event truth
- **Dropped HO-GUIDE:** Reader-ready v2 guide
- **Dropped HO-MISSION:** Mission scene and consumer pilot
- **Dropped HO-OPTICS:** Measured optics comparison report
- **Dropped HO-ROMAN:** Roman scene rebuilt on NASA's commissioning model
- **Dropped HO-SENSOR:** Sensor specification and inspector model
- **Dropped HO-THERMAL:** Validated thermal model
- **HO-DRILL assigned:** Swapnil Daingade to Sarthak Baral, Swapnil Daingade
- **HO-DRILL handoff:** Partially to Yes
- **HO-DRILL location:** package/docs/findings (after its review) to package/docs/findings/g1_19_jwst_replay_drill_finding.md; package/docs/handoffs/notices/h01_jwst_reconstruction_drill_notice.md
- **HO-RENDER handoff:** No to Partially
- **HO-RENDER location:** package/docs/reports (after Oct 23) to package/config/render/production_settings_v1.yaml (candidate published); package/docs/findings (reviewed settings after Oct 23)
- **New HO-ANOM3:** Damaged scenes version 3
- **New HO-BUNDLE:** Consolidated integration bundle
- **New HO-CONTENT:** October 23 science content candidate
- **New HO-DETAIL:** Detail recommendation
- **New HO-EVIDENCE:** Figure and claim design for the paper
- **New HO-GOLDEN:** Locked reference images for the current releases
- **New HO-LICENCE:** Licence and source decision
- **New HO-LIGHTING:** Flight-reachable evaluation lighting
- **New HO-MSV:** Mission scene validation set and render cost update
- **New HO-ROMANDRILL:** Roman rebuild drill result

## Risk And Issue History

- **Closed R-FLOODLIGHT:** In the mission scene the inspector's floodlights change a median 17.7 percent of healthy JWST pixels against the release scene, and the cause is not yet explained, so validation images of the mission scene cannot yet be compared directly with the release images. (Mission scene validation set published October 20 with OI-22, the floodlight effect explained in its finding.)
- **Closed R-LIGHTING:** Only one of the scenes' lighting conditions per telescope is reachable in flight, and one condition name means a different lighting situation on each telescope; the evaluation lighting must be settled before the production renderer settings of Oct 23. (Evaluation lighting settled with OI-20: one flight-reachable preset per telescope, and the production renderer settings cite the notice.)
- **Closed R-REBUILD:** A member could rebuild the JWST scene and get the published result, but only after adding steps the recorded command does not contain; until the command runs as written, reproduction from a clean copy is not documented. (JWST v2 rebuilt from the documented command with no addition and reproduced with OI-21 (job 23028).)
- **Closed R-REGRESSION:** The automatic image-regression check has not followed the scene releases: it has no reference images for the current JWST and Roman scenes and the release check does not call it, so an unintended change in rendered images would go unnoticed. (The release gate judges JWST v2 and Roman v4 renders against published golden sets with GATE-10 (jobs 24863 and 24864), closed with OI-19.)
- **Dropped R-CONTRACTS:** The new release checks fail on the current scenes until the mission contract and sensor specification are updated to name them.
- **Dropped R-FINDINGS:** Four physics experiments (microgravity, force and attitude, deployment, thermal optics) are run but not yet written up as findings, so they cannot be cited.
- **Dropped R-LABEL-NOISE:** Two label risks in the damaged scenes: repeated path-traced renders differ slightly, so a damage right at the visibility threshold can flip between visible and not; and the film around each tear shades differently from healthy film, which a detector could learn instead of the tear.
- **Dropped R-OVERDUE:** The thermal model is two weeks late: it is selected and confirmed but not yet published, so the thermal side of the telemetry stays provisional.
- **Dropped R-PACK-SPACE:** The fault pack data package cannot be published until 24.0 GB of renders are archived; the archive had 15.9 GB free on Oct 5.
- **Dropped R-SCOPE:** The observatory demo flies the VERITAS transfer as a replay of archived trajectories, not a navigation solution; the report and demo must say so before Oct 23.
- **New R-EXPOSURE:** Under the only lighting each telescope can meet in flight, at the calibrated exposure at least three quarters of the spacecraft renders pure black in 8 of JWST's 12 validation views and 7 of Roman's, so evaluation images would be mostly black unless the production settings choose an exposure for evaluation.
- **New R-FINAL:** The final scene assembly planned for October 19 to 23 has not started and the October 23 content candidate is incomplete, with the November 6 freeze the other teams build their final data and evaluation on two weeks away.
- **New R-LICENCE:** Nearly every released file inherits a licence still pending review from the measured lighting source, so neither current release can pass the November 6 release clearance until the source review decides it.
- **New R-RECORD:** Both released scenes reproduce when a second member rebuilds them, but neither release's recorded rebuild command runs as written on a member's GPU grant, and Roman's record names one of the four code versions it was built at, so a reproduction from the record alone is not yet possible.
- **New R-ZONES:** No inspector flights near the inner survey zones have been recorded for two weeks, so the keep-out rules there remain untested before the November 6 compatibility review.
- **R-FLOODLIGHT status:** none to closed
- **R-LIGHTING status:** none to closed
- **R-REBUILD status:** none to closed
- **R-REGRESSION status:** none to closed

## Open Items

- **Closed OI-19:** Bring the render regression check up to the current scenes (Release gate runs of record green with GATE-10 against published golden sets, canary refused: JWST v2 job 24863, Roman v4 job 24864, docs/findings/g1_18_golden_sets_gate10_finding.md section 6a.)
- **Closed OI-20:** Settle the flight-reachable evaluation lighting (Evaluation lighting notice and the production settings that cite it merged in request 222, docs/handoffs/notices/g1_04_evaluation_lighting_notice.md.)
- **Closed OI-21:** Make the JWST rebuild command run as written (JWST v2 rebuilt from the documented command with no addition and reproduced, job 23028, docs/findings/g1_19_jwst_reconstruction_drill.md section 8.)
- **Closed OI-22:** Publish the mission scene validation set and explain the floodlight effect (mission_scene_validation v1 published October 20, /data/shared/assets/digital_twin/mission_scene_validation/versions/v1; floodlight mechanism in docs/findings/g1_14_mission_scene_validation_finding.md section 6.)
- **Dropped OI-03:** Index the physics experiments as findings
- **Dropped OI-06:** Mission-scope disclosure for the observatory demo
- **Dropped OI-08:** Publish fault pack v2
- **Dropped OI-10:** Thermal model selection
- **Dropped OI-11:** Scene v2
- **Dropped OI-16:** Stop the preview materials wiring bump maps into normal inputs
- **Dropped OI-17:** Anomaly scenes realism pass
- **Dropped OI-18:** Refreeze the mission contract and inspector specification on the current releases
- **New OI-23:** Choose the evaluation exposure for the flight lighting
- **New OI-24:** Make the recorded rebuild command run as written on a member's grant
- **New OI-25:** Decide the licence of the measured lighting source
- **New OI-26:** Start the final scene assembly
- **New OI-27:** Record inspector flights near the inner survey zones
- **OI-19 status:** none to closed
- **OI-20 status:** none to closed
- **OI-21 status:** none to closed
- **OI-22 status:** none to closed
