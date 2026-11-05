# Changes For October 8, 2026

## This Week's Milestones

- **Dropped TW-G122:** G1-22 Frame reference bundle
- **Dropped TW-G126:** G1-26 Thermal model sheet
- **Dropped TW-G130:** G1-30 Research claims registry
- **Dropped TW-GPUW:** Recurring GPU windows (plan section 8.2)
- **Dropped TW-JWSTV2:** JWST inspect scene v2
- **Dropped TW-OBSV3:** Solar System Observatory v3
- **Dropped TW-RASTER:** Rasterized render lane finding and rasterized arm
- **Dropped TW-REPRO:** Shared assets reproducible by any member
- **Dropped TW-ROMANV3:** Roman inspect scene v2 and v3
- **Dropped TW-SUITE:** Suite green on canonical main
- **New NX-FAULT:** G1-24 and G1-12S fault pilot
- **New NX-G108:** G1-08 Inspector validated package
- **New NX-OCT16:** Paired pilot, drill 1, optics report, v2 guide
- **New NX-PHYS:** G1-22 frame bundle, G1-23 fixtures, G1-26 thermal pilot, physics findings
- **New NX-V2:** Scene v2 and the Roman mission pilot
- **New TW-G106:** G1-06 named checks in the release gate
- **New TW-OBS:** G1-29 observatory demo fixes
- **New TW-OI02:** G1-06 and G1-14 pre-fix re-gate (OI-02)
- **New TW-OI05:** G1-04 render categories (OI-05)
- **New TW-PRIV:** G1-28 no private folders in published trees

## Next Week's Milestones

- **Dropped NX-FAULT:** G1-24 and G1-12S fault pilot
- **Dropped NX-G108:** G1-08 Inspector validated package
- **Dropped NX-OCT16:** Paired pilot, drill 1, optics report, v2 guide
- **Dropped NX-PHYS:** G1-22 frame bundle, G1-23 fixtures, G1-26 thermal pilot, physics findings
- **Dropped NX-V2:** Scene v2 and the Roman mission pilot
- **New NW-ANOM2:** G1-12S anomaly scenes realism pass
- **New NW-G108:** G1-08 acceptance record and inspector specification v1.1 freeze
- **New NW-G126:** G1-26 thermal model publication
- **New NW-GATE09:** G1-06 named checks merged on refrozen contracts
- **New NW-OCT16:** Paired pilot, drill 1, optics report, v2 guide
- **New NW-PACK:** G1-24 fault pack v2 publication
- **New NW-V2:** G1-09 scene v2 request, gate and publication

## Task Status

- **TS-G1-03 due:** Oct 2 to Oct 16
- **TS-G1-04 due:** Oct 2 to Oct 16
- **TS-G1-06 due:** Oct 9 to Oct 13
- **TS-G1-08 due:** Oct 2 to Oct 13
- **TS-G1-09 due:** Oct 9 to Oct 13
- **TS-G1-09 status:** Not started to Partially
- **TS-G1-12S assigned:** Chenchen Shen to Arthur Perotti, Chenchen Shen
- **TS-G1-12S due:** Oct 2 to Oct 23
- **TS-G1-14 due:** Oct 9 to Oct 13
- **TS-G1-22 due:** Sep 30 to Oct 2
- **TS-G1-23 due:** Oct 2 to Oct 13
- **TS-G1-24 assigned:** Chenchen Shen to Arthur Perotti, Chenchen Shen
- **TS-G1-24 due:** Oct 2 to Oct 13
- **TS-G1-26 due:** Sep 25 to Oct 13
- **TS-G1-29 due:** Oct 9 to Oct 16

## Handoff Status

- **Dropped HO-G127:** G1-27 Paired render lanes and fixtures
- **Dropped HO-H02:** H-02 Mission frames and physics parameters
- **HO-H03 due:** Sep 25 to Sep 25, Oct 13
- **HO-H04 due:** Sep 25, Oct 2 to Sep 25, Oct 2, Oct 13
- **HO-H04 location:** package/config/targets/jwst/fault_registry.yaml; assets/digital_twin/group1_handoff_20260925_r10/faults/; pilot renders not yet named to assets/digital_twin/jwst_anomaly_scenes/versions/v1 (published); assets/digital_twin/fault_pack/ (after its buffers are sealed)
- **New HO-ANOM:** JWST anomaly scenes for Group 2 data generation and Group 3 inspection
- **New HO-DYN:** H-02 dynamics reference fixtures for G2-03 and G3-05

## Risk And Issue History

- **Closed R-CATEGORY:** Closed Oct 7: render categories and the mission-export guard merged with request 153. (request 153, job 12138)
- **Closed R-GATE-FRAMES:** Closed Oct 7: the re-gate (request 152) found v1.1 and three siblings do not describe their root and Roman v0.1 is unrenderable by a member; all five are superseded, so no version is owed. (request 152, job 11451, docs/notebooks/prefix_regate_v1_full_2fbea1)
- **Dropped R-ATTITUDE:** Flight-stage attitude is constructed, an engineering assumption in the frozen contract; the Roman arc before September 5 is unscored.
- **New R-CONTRACTS:** GATE-09 is red on scene v2 and Roman v3 until the mission contract names the current releases and the inspector specification is refrozen on the current register.
- **New R-LABEL-NOISE:** Path-traced renders are not bit-reproducible here (82 of 346 RGB buffers identical on a clean re-render), so a label at its contrast threshold carries render-noise uncertainty; the tear film shading change outside its mask would teach a difference-image detector the meshing defect.
- **New R-PACK-SPACE:** The fault pack v2 asset is held: the pack reduces 24.0 GB of render buffers the sealed scene records do not carry, and the records pool had 15.9 GB free on Oct 5.
- **R-CATEGORY status:** none to closed
- **R-GATE-FRAMES status:** none to closed

## Open Items

- **Closed OI-02:** Re-verify releases certified before the gate fix (Merged Oct 7 with request 152; run of record job 11451, 11 of 11 (docs/notebooks/prefix_regate_v1_full_2fbea1).)
- **Closed OI-05:** Label every render as mission, variation or presentation (Merged Oct 7 with request 153; gallery fill layer verified on six views (job 12138).)
- **Dropped OI-07:** Early Roman arc and frame reference bundle
- **Dropped OI-15:** Make the G1-03 trajectory re-derivation independent of the array backend
- **New OI-17:** Anomaly scenes realism pass
- **New OI-18:** Refreeze the mission contract and inspector specification on the current releases
- **OI-02 status:** none to closed
- **OI-05 status:** none to closed
- **OI-08 assigned:** Chenchen Shen to Arthur Perotti, Chenchen Shen
- **OI-08 due:** Oct 2 to Oct 13
- **OI-10 due:** Sep 25 to Oct 13
- **OI-11 due:** Oct 9 to Oct 13
- **OI-16 due:** Oct 9 to Oct 13
