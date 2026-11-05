# Changes For October 20, 2026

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
- **New NW-DRILL:** G1-19 JWST rebuild drill handoff
- **New NW-G103:** G1-03 Recorded flights near the survey zones
- **New NW-G104:** G1-04 Evaluation lighting handoff
- **New NW-G114:** G1-14 Mission scene validation set
- **New NW-G117:** G1-17 Detail sensitivity report
- **New NW-G118:** G1-18 Regression check catch-up
- **New NW-OCT23:** October 23 science content candidate
- **New NW-OPTICS:** G1-11S Optics owner proposal and decision
- **New NW-PAIRED:** G1-27 Production renderer settings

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

## Task Status

None

## Handoff Status

- **Dropped HO-DYNREF:** Dynamics reference trajectories
- **Dropped HO-FAULT:** Fault types and event truth
- **Dropped HO-GUIDE:** Reader-ready v2 guide
- **Dropped HO-MISSION:** Mission scene and consumer pilot
- **Dropped HO-OPTICS:** Measured optics comparison report
- **Dropped HO-ROMAN:** Roman scene rebuilt on NASA's commissioning model
- **Dropped HO-SENSOR:** Sensor specification and inspector model
- **Dropped HO-THERMAL:** Validated thermal model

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
- **OI-19 status:** none to closed
- **OI-20 status:** none to closed
- **OI-21 status:** none to closed
- **OI-22 status:** none to closed
