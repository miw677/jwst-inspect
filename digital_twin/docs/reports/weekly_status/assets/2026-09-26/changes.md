# Changes For September 26, 2026

## This Week's Milestones

- **Dropped TW-CONTRACTS:** G1-21, G1-23, G1-25 Mission contract, sensor and actuator specification, target adapter
- **Dropped TW-G1-03:** G1-03 Labels and zones v2
- **Dropped TW-G1-08:** G1-08 Inspector microsat v2 (VERITAS H v6)
- **Dropped TW-G1-11S:** G1-11S Measured optics and glare gate
- **Dropped TW-G1-18:** G1-18 Render regression suite design
- **Dropped TW-G1-24:** G1-24 Fault taxonomy and injection pack
- **Dropped TW-G1-25:** G1-07, G1-25 Telescope handoff and Roman v0.2
- **Dropped TW-G1-27:** G1-27 Renderer alignment
- **Dropped TW-OBS:** G1-29 Solar System Observatory demonstration
- **Dropped TW-THROUGHPUT:** G1-14 GPU throughput report
- **New TW-FREEZE:** G1-21, G1-23, G1-24, G1-25 September 25 freeze
- **New TW-G103:** G1-03 Label and zone contract revision 4
- **New TW-G105:** G1-05 Material randomization ranges
- **New TW-G111S:** G1-11S Matched cost measurement
- **New TW-G116:** G1-16 Weekly report, open items and notebook map
- **New TW-G127:** G1-27 Render mode probe and paired lanes
- **New TW-G128:** G1-28 Evidence index and close-out figures
- **New TW-G129:** G1-29 Observatory and VERITAS demo on main

## Next Week's Milestones

- **Dropped NW-AUDIT:** G1-05 Material audit and G1-28 evidence index
- **Dropped NW-FINDINGS:** Physics findings indexed to task cards
- **Dropped NW-FREEZE:** September 25 freeze of G1-21, G1-23, G1-25, G1-24, G1-03 and G1-18
- **Dropped NW-OCT16:** Paired rendering pilot (G1-27), reconstruction drill 1 (G1-19), measured-optics report (G1-11S)
- **Dropped NW-PILOT:** October 2 pilot; frames (G1-22), sensor fixtures (G1-23), anomaly pilot (G1-12S, G1-24), thermal telemetry (G1-26), paired sensors (G1-27)
- **Dropped NW-V2:** Scene v2 (G1-09), transfer scenario, observatory film and publication (G1-29)
- **New NX-FAULT:** G1-24 and G1-12S fault pilot
- **New NX-G108:** G1-08 Inspector validated package
- **New NX-OCT16:** Paired pilot, drill 1, optics report, v2 guide
- **New NX-PHYS:** G1-22 frame bundle, G1-23 fixtures, G1-26 thermal pilot, physics findings
- **New NX-SIGNOFF:** Recipient sign-off of the frozen contracts
- **New NX-V2:** Scene v2 and the Roman mission pilot

## Handoff Status

- **Dropped HO-G105:** G1-05 Material specification and randomization ranges
- **Dropped HO-G114:** GPU throughput measurements for the compute windows
- **Dropped HO-G118:** G1-18 Render regression suite
- **Dropped HO-G128:** G1-28 Evidence and provenance index
- **HO-G103 location:** assets/digital_twin/label_zone_contract_v1_r3/; package/docs/notebooks/labels_and_zones_v2_full_17d4f5/ to assets/digital_twin/label_zone_contract_v1_r4/; package/interface/v2/label_zone_contract_v1.yaml
- **HO-H01 location:** assets/jwst_inspect_scene_v1_1/jwst_inspect_scene_v1_1.usda; assets/digital_twin/roman_inspect_scene_v0_2/roman_inspect_scene_v0_2.usda; assets/digital_twin/flight_stages_v4/; receipts in assets/digital_twin/group1_handoff_20260925/telescope_packages/receipts/ to assets/jwst_inspect_scene_v1_1/jwst_inspect_scene_v1_1.usda; assets/digital_twin/roman_inspect_scene_v0_2/roman_inspect_scene_v0_2.usda; assets/digital_twin/flight_stages_v4/; receipts in assets/digital_twin/group1_handoff_20260925_r10/telescope_packages/receipts/
- **HO-H02 location:** assets/digital_twin/group1_handoff_20260925_r8/interface_v2/ (contract v1 and v1.1); package/interface/v2/ after request 76 merges; G1-22 bundle not yet named to package/interface/v2/mission_contract_v1.yaml; assets/digital_twin/group1_handoff_20260925_r10/interface_v2/; G1-22 bundle not yet named
- **HO-H03 location:** assets/digital_twin/inspector_microsat_v2/; frozen specification and footprint in assets/digital_twin/group1_handoff_20260925_r8/interface_v2/ to assets/digital_twin/inspector_microsat_v2/; package/interface/v2/inspector_spec_v1.yaml and pixel_footprint_v1.csv
- **HO-H04 location:** assets/digital_twin/group1_handoff_20260925/faults/fault_registry.yaml and programs/fault_inject.py; pilot renders not yet named to package/config/targets/jwst/fault_registry.yaml; assets/digital_twin/group1_handoff_20260925_r10/faults/; pilot renders not yet named
- **New HO-G127:** G1-27 Paired render lanes and fixtures

## Risk And Issue History

- **Closed R-REVIEW:** The September 25 freeze counts only after non-author review of requests 76, 78, 81 and 72; Group 1 has no merge lane. (Requests 76, 78, 81 and 72 merged Sep 25 after non-author review; the recipients' sign-off is tracked as R-SIGNOFF.)
- **Dropped R-GLARE:** The glare consistency margin was thin against a 1.0 stop tolerance.
- **Dropped R-INSPECTOR:** No inspector microsat asset existed.
- **Dropped R-SPEC-DRAFTS:** The specification drafts (mission contract, sensor and actuator specification, target adapter, evidence index) were not written.
- **New R-OVERDUE:** The G1-22 reference bundle and G1-26 model selection, due Sep 25, are not started; the Oct 2 fixtures depend on both.
- **New R-SIGNOFF:** The frozen contracts merged with no recipient sign-off recorded; Groups 2 and 3 may build Oct 2 pilots on files they have not accepted.
- **R-REVIEW status:** none to closed

## Open Items

- **Dropped OI-09:** Clear the blocked label-and-zone check
- **Dropped OI-12:** Specification drafts
- **Dropped OI-13:** Inspector microsat asset
- **Dropped OI-14:** Glare consistency margin
- **New OI-15:** Make the G1-03 trajectory re-derivation independent of the array backend
- **OI-01 assigned:** Arthur Perotti to Arthur Perotti, Chenchen Shen
- **OI-01 cards:** ['G1-21', 'G1-23', 'G1-25', 'G1-24', 'G1-03', 'G1-05'] to ['G1-21', 'G1-23', 'G1-25', 'G1-03', 'G1-24']
- **OI-01 due:** Sep 25 to Oct 2
