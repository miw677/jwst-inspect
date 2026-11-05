# G1-24 Core Fault Pack Finding

For G1-24 we rebuilt the JWST core fault pack on the physical basis: its visual half on the anomaly scenes v3 release under fault registry v3, and its temporal half from Chenchen Shen's full run under fault registry v2, the file registry v3 extends. This finding states which cells the physics fills and which it cannot, where every drawn anomaly sits, what the inspector camera detects, and what the pack holds.

## Contents

- [1. Answer](#1-answer)
- [2. Tears From Impacts](#2-tears-from-impacts)
- [3. Location And Detection](#3-location-and-detection)
- [4. Visual Core](#4-visual-core)
- [5. Temporal Core And Pack](#5-temporal-core-and-pack)
- [6. Named Gaps](#6-named-gaps)
- [7. Conclusion](#7-conclusion)
- [8. Evidence](#8-evidence)

## 1. Answer

- **The core is complete on the physical basis.** Seven visual cells, each at the four matched purposes healthy and damaged, and nine temporal cells of 100 faulted episodes each with one healthy control per episode, meet their budgets; nine visual cells the physics leaves empty are named gaps with their reasons. The pack holds 4,273 files.
- **No impact band tears the sunshield film.** In every band each perforation's Griffith stress is 354 to 1,469 times the design stress, so a band leaves its hole and no tear.
- **Every drawn anomaly sits where its label says.** 90 of 90 are located in the release's own captures, and all seven core variants in their close-ups.
- **The inspector camera detects only the C3 crater, and never resolves it.** At the 5 m minimum clearance the 1.25 mm C3 crater spans 1.16 px and is detected in 20 of its 25 copies; no laboratory microcrater, perforation, tear or segment figure is detected in any inspector view, and no core capture is an observable positive.
- **Replacement patches still shade like damage.** The cut film of perforations and tears changes pixels beyond the damage; the detection rule now refuses those changes, and the scenes keep the artefact as a named defect.

## 2. Tears From Impacts

- **Question:** registry v3 left the tear's severity open, "no run maps an impact energy band to a propagated tear length yet". `tear_energy_map_v1` asks what an impact in each band does to the sunshield film, taking each band's p50 and p90 perforation hole (0.64 to 2.73 mm) as the flaw under the film's sourced design tension at ambient, cold and hot conditions.
- **Result:** in all 18 band, percentile and condition rows the flaw does not grow; the Griffith stress of the flaw is 354 to 1,469 times the design stress, and the half-length at which a tear would run under that stress is 170 m hot to 690 m ambient, longer than the sunshield itself.
- **Check:** the peridynamic initiation stress lies within 5.4 and 8.6 percent of Griffith for the smallest and the largest flaw at the finest spacing, and moves by 1.2 and 0.9 percent between the two finest spacings; 5 of 5 gates pass.
- **Consequence:** every impact band leaves its perforation and no tear, so the tear family's impact bands are named gaps with that reason, and the core's tears are the two `pd_tear_v1` states the release draws, recorded and arrested at a rip-stop (D-apmc5-684).

## 3. Location And Detection

- **Location:** `defect_confirmation_v1` projects every drawn anomaly's mapped centre into each capture its scene run kept and finds the anomaly's own prims within its footprint there: 90 of 90 drawn anomalies are confirmed, over 813 captures.
- **Detection rule:** the change from the healthy twin inside the footprint, over the pair's own noise ring, must reach 5 sigma, exceed every window of the same size on the anomaly's own replacement patch and every seeded empty window of the frame, and stay contained in the footprint. Over 37,082 empty windows the rule would fire on 0.35 percent, against a 1 percent tolerance; a bare 5-sigma threshold would fire on 2.25 percent.
- **C3 crater:** detected in 20 of its 25 drawn copies, all at the 5 m close-up, 20 under mirror glare and 5 under grazing light (z 5.4 to 65.8), though its 1.25 mm spans 1.16 px there, so it is a detection, never a resolved observation; the five missed are the copies at the segment 6 site, whose tilt keeps the glint off the camera (z at most 2.3); the backlit sunshield preset leaves the mirror dark.
- **Smaller and thinner damage:** no inspector view detects a laboratory microcrater (0 of 10, 2 um), a perforation (0 of 36, 0.64 to 2.75 mm, at most 2.5 px), a tear (0 of 18, whose 7.7 to 21 um opening is far below a pixel although its length spans up to 268 px) or the C3 segment figure (0 of 1).
- **Patch shading:** before the containment rule, job 26124 counted five perforations as detected; their crops show a smear across the replacement patch, not the hole, and with the rule none is. The cut film still shades differently from healthy film, the artefact OI-17 closed for the v2 tears (D-apmc5-685).

## 4. Visual Core

- **Cells:** a crater sits at its physics case's energy, read from `sph_crater_cp1b`: the C3 case ran at 7.0 J, the low end of the sourced 7 to 26 J range and below the once-per-year interval of 7.62 to 13.36 J, so the crater cells are the C3 case and the laboratory microcrater case, not bands (D-apmc5-683). A perforation carries the band the release drew it in, and the core takes each band's median draw at the first site. A tear is the recorded or the arrested state.
- **Matched purposes:** the close-up (5 m) and survey (25 m) are the release scene's own cameras at the inspector lens. The below-resolution camera sits on the close-up line where the variant spans 0.5 px: 11.6 m for the C3 crater, 5.9, 11.5 and 20.3 m for the three perforations, 927 m and 2.68 km for the two tears, and the close-up range for the microcrater, which already spans 0.002 px there. The occlusion camera is the nearest of 2,048 searched directions where other geometry crosses the line to the site, the camera keeps the inspector's 5 m clearance from every surface, and the blocker also covers a ring around the site at the location tolerance plus 2 px, 3.5 to 99 px wide; the seven stand 7.0 to 9.0 m from their sites with 5.25 to 5.45 m clearance, behind thermal blankets, sunshield booms, a solar array panel and the sunshield edge.
- **Labels:** of 28 captures, 15 are below resolution, 7 occluded, 5 unresolved (the 100-year perforation's 2.03 px close-up and the tears' close-ups and surveys, whose length resolves while their 7.7 to 21 um opening does not) and 1 detected but unresolved (the C3 close-up, z 65.8 at 1.16 px). Every close-up confirms its variant's location, every below-resolution camera is below resolution, and every occlusion camera shows none of its variant at the centre, 7 of 7.
- **A refusal on the way:** the first full run, job 26141, stopped at its own acceptance because the once-per-year perforation's occlusion camera saw the boom's edge graze the hole's centre while the patch showed 1.6 px beside it; requiring the blocker to cover the ring fixed it, and the run of record, job 26165, passes (D-apmc5-688).
- **Cost:** 69 views of 2464 by 2056 pixels at 128 samples, median render 47.5 s, in 13 Kit launches over two lanes and 65 min of job time, beside other work on the same card; ECC counters unchanged from start to end.

## 5. Temporal Core And Pack

- **Temporal core:** Chenchen Shen's run `g1_24_core_fault_episodes_v1__20261022T234747Z__cshen__d31689`, job 25334, against registry v2: attitude estimate bias, thrust underperformance and power deviation at minor, moderate and severe, 100 faulted episodes each with one healthy control per episode, every command validated against the registry and every event truth derived from its command. Registry v3 names that registry's file and digest as the base it extends, and the assembly refuses a mismatch.
- **Assembly:** `g1_24_core_fault_pack_v2`, job 26353, copies both sealed sources with their relative layout, rebases their receipts, keeps the logs with the sealed records, refuses private paths, pins the encounter, gravity and release inputs in `REPRODUCE.json`, and reports the 16 cells complete with no visual problem.
- **Supersedes:** `g1_24_core_fault_pack_v1`, whose visual sources were runs of the retracted variant content; its proof sets leave this request and its publication request is superseded (D-apmc5-682). The v2 pack is ready for a publication request from its sealed record.

## 6. Named Gaps

- **Crater bands:** once per 1, 10 and 100 years; no crater run exists at those energies, and the family ships at the C3 energy only (D-apmc5-488).
- **Tear bands:** once per 1, 10 and 100 years; an impact in the band leaves its perforation and no tear, the smallest margins being 641, 464 and 354.
- **MLI damage:** the JWST and Roman blanket constructions are unsourced, so their hosts carry not-applicable records.
- **Thermal spot:** a thermal-infrared family with no camera channel in the visual core.
- **Leak plume:** no source gives a target line or valve leak location and rate, and no target-side plume has been run.
- **Patch shading:** the replacement patches of perforations and tears shade differently from healthy film; it is a defect of the scenes, recurring from OI-17, that the detection rule holds out but the release does not fix (D-apmc5-685).
- **Drawn tear basis:** the release's tears come from `pd_tear_v1` on 25 um film, while the tear energy map reads layer 1's own 50 um.

## 7. Conclusion

G1-24's core fault pack now stands on sealed physics: the three visual families fill seven cells and name every cell they cannot, the temporal families meet their frozen budget, and every label is measured from the capture it describes. The takeaway for the benchmark is that the inspector camera, at its 5 m minimum clearance, resolves none of the drawn impact damage and detects only the C3 crater as a point of glint; a detector trained on these scenes must treat film and microcrater damage as below resolution, and an image-only claim about impact damage needs a closer range or a longer lens than the mission contract allows.

## 8. Evidence

- **Tear energy map:** `records/runs/semantics_zones_anomalies/tear_energy_map_v1__20261025T195119Z__apmc5__87ad0e`, job 26120; proof set `docs/notebooks/tear_energy_map_full_87ad0e`.
- **Location and detection:** `records/runs/semantics_zones_anomalies/defect_confirmation_v1__20261025T203908Z__apmc5__c2da6e`, job 26136; proof set `docs/notebooks/defect_confirmation_full_c2da6e`; the run before the containment rule, `defect_confirmation_v1__20261025T200752Z__apmc5__93a828`, job 26124.
- **Visual core:** `records/runs/semantics_zones_anomalies/g1_24_core_visual_v3__20261025T220240Z__apmc5__5f8141`, job 26165; proof set `docs/notebooks/g1_24_core_visual_full_5f8141`; the refused run `g1_24_core_visual_v3__20261025T210834Z__apmc5__ec42b8`, job 26141; the test `g1_24_core_visual_v3__20261025T204021Z__apmc5__01b00a`, job 26138.
- **Temporal core:** `records/runs/semantics_zones_anomalies/g1_24_core_fault_episodes_v1__20261022T234747Z__cshen__d31689`, job 25334; proof set `docs/notebooks/g1_24_temporal_core_full_20261022`.
- **Pack:** `records/runs/semantics_zones_anomalies/g1_24_core_fault_pack_v2__20261026T015853Z__apmc5__44bb52`, job 26353; proof set `docs/notebooks/g1_24_core_fault_pack_v2_full_44bb52`.
- **Decisions:** D-apmc5-681 to D-apmc5-685 and D-apmc5-688 in `decisions.md`.
