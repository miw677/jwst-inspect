# G1-11S Measured-Optics Comparison Report

- **For:** Yi-wei Liu and Justin Wei, the card's report readers; Arthur Perotti (`apmc5`), who decides inclusion by October 23; Seema Kavatkar, who records that decision.
- **From:** our team (Digital Twin), task card [G1-11S](http://jwst-ws:3970/gittemu/task/G1-11S), owner Michal Maciejewski, reviewer Sarthak Baral.
- **As of:** the reopened run of record on JWST v3, job 26662 on attempt `measured_optics_jwst_v3_v1__20261026T221409Z__apmc5__56225e` (October 26, 2026), beside the v1.1 follow-up run of record, job 13130 on attempt `measured_optics_v2__20261010T130300Z__apmc5__574e4e` (October 10, 2026).

## Contents

- [1. Summary](#1-summary)
- [2. What Was Compared](#2-what-was-compared)
- [3. Noise Floor And Convergence](#3-noise-floor-and-convergence)
- [4. Glare Tolerance](#4-glare-tolerance)
- [5. What v2 Changes](#5-what-v2-changes)
- [6. Per-Material Provenance](#6-per-material-provenance)
- [7. Spectral Assumptions](#7-spectral-assumptions)
- [8. Sensitivity](#8-sensitivity)
- [9. Reproduction Of The Certified Record](#9-reproduction-of-the-certified-record)
- [10. Cost](#10-cost)
- [11. Roman](#11-roman)
- [12. What The Run Took](#12-what-the-run-took)
- [13. Owner's Proposal](#13-owners-proposal)
- [14. Reopened On JWST V3](#14-reopened-on-jwst-v3)
- [15. Evidence](#15-evidence)

## 1. Summary

The follow-up run is the first whose anchor really accumulates its 512 samples per pixel, and that changes how the September tolerance reads. Two 128-sample renders of the same scene agree on the gold-to-aluminium glare ratio to about 1e-5 stops, but a 512-sample render of it sits 0.061 to 0.121 stops away, so the 128-sample captures every release uses are not converged in that ratio. Re-derived under the protocol's rule, which takes the larger of the repeat and the anchor, the tolerance becomes 0.363 stops, where September's runs gave 2.013e-3 because their anchor stopped at 128 samples (D-apmc5-101). The v2 surface detail changes the mirror-specular ratio by -0.140 stops, far above the repeat floor and within the re-derived tolerance, and changes 12 component classes over their floors; aluminium roughness moves the ratio by up to 1.55 stops, far more than anything in v2. Acceptance passes 8 of 8. The release gate keeps 2.013e-3 stops until the October 23 decision, because it compares two 128-sample renders of the same package, the case the repeat measures (D-apmc5-593). Our proposal (section 13) keeps that gate and keeps v2 as an experiment.

Reopened on October 26 on the current release, v3 (section 14), the run carries the v2 families onto the scene through a family map that gives each class its own copy of every material it binds, 902 prims in all. The 25 nm overcoat is consistent with the published OTE throughput under the Johnson and Christy gold table (16 to 49.5 nm fit within 10 percent of the best), and v3's gold is already that colour. The rip-stop strips measure at most 4.06 cm wide in the 2019 flight-sunshield photograph, against the 5 cm v2 assumed. On v3, v2 moves the mirror-specular ratio by -0.130 stops, within the 0.170-stop tolerance v3's own anchor sets, and changes 9 labelled classes over their floors. Acceptance passes 9 of 9. v3's repeat floor in grazing relief is 2.0e-3 stops, so the rule applied to the repeat alone gives 6.0e-3 stops, three times the gate's 2.013e-3.

## 2. What Was Compared

- **Arms:** 13 arms over 432 frames: the published JWST v1.1 package as the reference, an identical repeat, the accumulating anchor at four times the samples, the sealed milestone record's stage under its own 6.0.1 container and under the pinned one, the v2 surface-detail layer, three single-parameter sensitivity arms, and the Roman v0.2 reference, repeat, anchor and v2 detail.
- **Contract:** one Kit launch per arm and lighting preset at 1920 by 1080 and 128 samples (512 for the anchors), with the exposure probe on each preset's published calibration view, one launch owner at a time (`OPTICS_CAPTURE_WORKERS` 1, protocol cost revision, D-apmc5-071).
- **Anchor:** every one of the 72 anchor views reads back 512 accumulated samples in its sidecar (`reports/anchor_accumulation.csv`, acceptance MO-08).
- **Not compared:** JWST v2 and Roman v3 do not carry the `MeasuredMaterials` families the v2 overrides target, so measured optics against the current releases needs a ported family map; the protocol reports this as a gap (section 4, revised October 9). Section 14 closes that gap for JWST v3, the current JWST release.

## 3. Noise Floor And Convergence

- **Repeat:** two identical 128-sample launches differ in the stratified paired log2 ratio by -1.29e-5 stops in grazing relief and 1.69e-5 stops in mirror specular; sunshield backlit has no lit gold and aluminium pair and is not measurable (`reports/glare_noise_floor.json`).
- **Anchor:** the 512-sample anchor differs from the 128-sample reference by -0.121 stops in grazing relief (bootstrap standard error 0.076) and -0.061 stops in mirror specular (0.020), darker in both; the context ratio of the whole frame falls from 1.971 to 1.871 against a diffuse expectation of 0.864 (`reports/glare_tolerance.json`, `reports/sensitivity.csv`).
- **Reading:** the repeat measures the instrument at a fixed sample count; the anchor measures how far that sample count sits from a converged ratio. The second is two to four orders of magnitude larger, so a comparison across sample counts carries a convergence term that a comparison at one sample count does not.

## 4. Glare Tolerance

- **Rule:** three times the largest per-stratum floor, the floor being the larger of the repeat's and the anchor's departure from the reference or its bootstrap standard error (protocol section 5).
- **This run:** 0.363 stops, set by the anchor in grazing relief; with the repeat alone it would be 2.23e-3 stops.
- **Over all runs:** `tools/derive_glare_tolerance.py` over the six September runs and this one admits six, refusing f1d4c8 for its slow shader warmup as before; this run starts every noise-arm launch normally (shader warmup at most 14.1 s against 60 s), and the largest admitted tolerance is its 0.363 stops, where the matched run 3159a2 gives 6.57e-4.
- **Adopted:** the release gate stays at 2.013e-3 stops (D-apmc5-593). Its glare check renders the candidate and the certified package at the same 128 samples in one job, and that comparison's noise is the repeat's, which this run reproduces at September's scale.

## 5. What v2 Changes

- **Glare:** v2 detail moves the ratio by -0.140 stops in mirror specular and -2.5e-3 stops in grazing relief, within the re-derived 0.363-stop tolerance, about 1,500 times the repeat floor and 2.3 times the anchor's departure in mirror specular. The repeat floor there is the protocol's, the larger of the repeat's median and its bootstrap standard error, 9.15e-5 stops (`reports/glare_tolerance.json`); an earlier version of this report divided by the median alone, 1.69e-5 stops, and gave about 8,000 times.
- **Classes:** 12 component classes change over their floor in at least one render, among them thermal blanket (median +0.068 in 14 of 29 renders), sunshield membrane (+0.013, 14 of 31), stray light baffle (-0.053, 2 of 19) and primary mirror segment (-0.029, 4 of 15); 16 coverage rows change (`reports/inclusion_record.json`, `reports/class_differences.csv`).
- **Scale limits:** the bus surface and MLI foil families are limited by texel scale at the inspector's distances and are reported as such.
- **Design assumptions:** the 25 nm gold overcoat and the Kapton seam width and strength are design values, not measurements, and the inclusion record lists each.

## 6. Per-Material Provenance

- **Gold mirror (JWST):** the Johnson and Christy 1972 table (`Au_Johnson`), the measured table v1 already grounds the mirror on, with Babar and Weaver 2015 (`Au_Babar`) as the measured-input sensitivity arm; the 100 nm gold layer and the SiO2 overcoat material come from NASA's Webb mirror page; the 25 nm overcoat thickness is a design assumption, because NASA states the material and not the thickness.
- **Aluminised Kapton (sunshield):** the base normal map is the NASA model's wrinkle map that v1.1 already binds; the 1.83 m rip-stop seam period comes from NASA's sunshield page (strips bonded about every six feet); the seam width and strength are design assumptions.
- **MLI foil:** all seven parameters (crinkle, stitch and roughness spread about the v1 mean) are design assumptions, and the family is texel-scale limited at the inspector's distances.
- **Bus surface:** the three seam parameters are design assumptions, and the family is texel-scale limited.
- **Silver mirror (Roman):** the Johnson and Christy table (`Ag_Johnson`) that v0.1 grounds the mirror on; the 400 nm coating bound, from the note on `MIRROR_TABLE` in `config/targets/roman/target.yaml` (which cites NASA's completion release), serves only the transmission check; the SiO2 overcoat material and its 25 nm thickness are design assumptions; no second measured silver table is held, so Roman has no measured-input arm.
- **Aluminium:** v2 adds no aluminium optical-constant table; aluminium enters this run only through the roughness sensitivity arm (section 8), which carries the largest effect measured.
- **Count:** 15 of the v2 parameters are design assumptions, each listed in the inclusion record (`reports/v2_parameters.csv`, `reports/inclusion_record.json`).

## 7. Spectral Assumptions

- **Method:** reflectance of the metal under one dielectric overcoat at normal incidence by the transfer-matrix method (`src/dtlib/thinfilm.py`), integrated against the CIE 1931 2-degree colour matching functions under illuminant D65 on a 1 nm grid over 360 to 830 nm, giving one linear RGB colour per coating that the v2 family carries.
- **Overcoat:** fused-silica dispersion from Malitson 1965; the colour is reported across a 0 to 100 nm thickness ladder so the assumed thickness stays visible. Under `Au_Johnson`, luminous reflectance falls from 0.768 bare to 0.708 at the 25 nm design value (0.800 to 0.747 under `Au_Babar`); Roman silver falls from 0.985 to 0.980 (`reports/coating_colours.csv`).
- **Half-space:** a single pass through 100 nm of gold transmits at most 0.0096 (at 496 nm) and through the 400 nm silver bound at most 6.1e-10, so both metals are treated as opaque half-spaces (`reports/inclusion_record.json`).
- **Not modelled:** the coating colour is computed at normal incidence only, with no angular or polarisation dependence of the film, and outside the visible band the CIE functions and the illuminant carry no weight.
- **Gold out of gamut:** the linear Rec. 709 colour is clipped to [0, 1], and gold exceeds it in red in every row of the overcoat ladder except `Au_Johnson` at 100 nm; at the 25 nm design value the clipped residue is 0.048 (`Au_Johnson`) and 0.075 (`Au_Babar`). The colour v2 carries is the clipped one, while the luminous reflectances above are read before the clip. Silver does not clip (`reports/coating_colours.csv`, `src/dtlib/thinfilm.py`).

## 8. Sensitivity

- **Aluminium roughness:** -0.611 stops in grazing relief and -1.553 in mirror specular, the largest effect in the run.
- **Gold roughness:** -4.9e-4 and -6.3e-5 stops, inside the convergence term.
- **Alternate gold table:** +0.012 and +4.4e-3 stops.
- **Reading:** the glare ratio is governed by the aluminium's roughness assumption; the gold's optical constants and roughness barely move it, which matches the protocol's note that the context gap comes from specular geometry and roughness rather than from the measured constants.

## 9. Reproduction Of The Certified Record

- **Against the re-certified record:** the v1 reference lands 3.48e-4 stops from `jwst_glare_baseline/versions/v1_1`, inside every tolerance considered (`reports/glare_reproduction.json`).
- **Sealed milestone record:** the package sits -0.0126 stops from the record, of which the record's omitted `bus_surface_v1.usda` explains -5.9e-4 and renderer drift between the 6.0.1 and pinned containers -1.1e-5, as in September.

## 10. Cost

- **Measured:** seconds per delivered frame from the capture reports, v2 detail 1.03 times the reference, the anchors 18.1 (JWST) and 22.0 (Roman) times their references for four times the samples (`reports/cost.csv`).
- **Not matched:** the arms came from two jobs, 13077 and 13130, while the power governor held the admin card between 150 and 240 W as the workstation's processor load changed; the identical repeat costs 1.29 times the reference under those conditions. The v2 figure lies well inside that spread, so this run shows no v2 cost, and it does not measure one either. The matched result stays job 7245's: v2 detail at 0.989 of the repeat in renderer time, within a 6 percent floor (D-apmc5-109).
- **Peak device memory:** each launch peaks at most 13,869 MiB above its start (gold roughness; the reference 13,720) in its capture report, on 3 slices of the admin card at one owner with 64.5 percent headroom at the preflight verdict; the 42,791 MiB device-wide sample includes the GATE-09 job that shared the card.

## 11. Roman

- **Glare:** not measurable in any stratum, because the Roman v0.2 frames carry no gold and aluminium pair (`reports/roman_glare.json`).
- **Classes and cost:** reported in the same tables; Roman v2 detail costs 1.27 times its reference under the same unmatched conditions.

## 12. What The Run Took

- **Job 13077** ended at its 3 h interactive limit in its 31st of 36 launches. The limit had been sized from job 7245's 47 minutes without the governor's cap, which made launches about three times slower (D-apmc5-592).
- **Job 13130** resumed in the same attempt: 18 launches came from the attempt's capture cache, the 12 v2 and sensitivity launches rendered again because their per-run stages name their own run folder (D-apmc5-590), and the remaining Roman anchor and v2 launches rendered fresh; the job completed in 2 h 15 min with acceptance green.

## 13. Owner's Proposal

- **Gate tolerance:** we propose keeping 2.013e-3 stops for the release gate and stating the 0.363-stop convergence term beside any claim made across sample counts. The gate compares two 128-sample renders of the same package, the case the repeat measures; adopting 0.363 stops would loosen it about 180 times for an effect the gate does not test.
- **Inclusion:** we propose keeping v2 as an experiment, with v1.1 remaining the frozen benchmark material. v2's change is measurable (-0.140 stops in mirror specular, 12 classes over their floors) but rests on the 15 design-value parameters of section 6, and two of its four JWST families are texel-scale limited at the inspector's distances. Measured overcoat thickness and seam and crinkle geometry, and a family map that carries v2 onto JWST v2 (section 2), would reopen the question; section 14 is that reopening, on v3.
- **Sample count:** the releases' 128-sample captures sit 0.06 to 0.12 stops from converged in this ratio; whether that matters to Group 2's and Group 3's metrics belongs to G1-27 and G1-18 rather than this card.
- **After the reopening:** we still propose keeping v2 as an experiment on v3. The overcoat check and the strip width put two families on measured ground, but the families that move the glare ratio and most classes are the blanket and bus families, whose 11 parameters remain design values (section 14). The sunshield rip-stop family is now the one grounded in measurement; including it alone would first need an arm that renders it alone, which this run does not have.
- **Gate on v3:** we propose re-deriving the gate tolerance on v3 before the gate next certifies a v3 candidate, because v3's repeat floor alone gives 6.0e-3 stops under the protocol's rule. We have not changed the gate.
- **Decision:** Arthur decides inclusion and Seema records it; both runs' inclusion records stand at `pending_owner`.

## 14. Reopened On JWST V3

- **Run:** experiment `measured_optics_jwst_v3_v1`, protocol `research/studies/materials_radiometry/protocols/measured_optics_jwst_v3_v1.md`, job 26662 at commit 2fd8f563: 6 arms, 16 Kit launches, 192 frames of the published v3 views at 1920 by 1080 and 128 samples (512 for the anchor), three launches at a time on their own warmed shader-cache lanes, 29 minutes on 12 admin-card slices. Acceptance passes 9 of 9 (`reports/acceptance.json`); the preflight verdict is GO at a 100 percent SM median (`outputs/reports/verdict_26662.txt`); no uncorrected ECC error before or after (`outputs/reports/probe_26662.json`).
- **Repeated run:** the first full run, `c55139` (job 26645 at 3108cfb7), rendered the same arms before the notebook gained the progress lines the shape gate requires, and gave the same verdicts: tolerance 0.171 stops, v2 on v3 -0.130 and -0.022 stops, the overcoat arms within 1e-6 stops of the values below.
- **Overcoat:** the four-mirror protected-gold model fitted to the Pandeia 2026.7 OTE throughput (Ball's Rev K end-of-life budget for PM, SM, TM and FSM, pedigree INFLIGHT 2022-04-01) puts the best fit at 33.5 nm under `Au_Johnson` over 0.6 to 1.9 um, with 16 to 49.5 nm within 10 percent of the best residual and 25 nm at 1.028 times it. Under `Au_Babar` the best is 226.5 nm and 25 nm lies outside; over 0.8 to 1.9 um the `Au_Johnson` interval spans 0 to 231.5 nm. The budget's other losses are not separable from the coating, so the fit shows 25 nm consistent with the budget and cannot fix the thickness (`reports/overcoat_throughput_fit.csv`). The 25 nm colour under `Au_Johnson` reproduces v3's gold to 1.9e-8 (`reports/coating_colours.csv`).
- **Overcoat arms:** colouring the release gold at 16 nm moves the ratio by +0.049 stops in grazing relief and +0.046 in mirror specular; at 50 nm by -0.128 and -0.122. The primary mirror's mean changes by +3.3 percent (2 renders over the floor) and -8.3 percent (7 renders) (`reports/glare_material_arms.json`, `reports/class_differences.csv`).
- **Rip-stop width:** in the October 2019 flight-sunshield photograph (CC BY 2.0 Northrop Grumman, raw tree with its provenance record), the continuous strips of four adjacent pairs in two regions measure 3.56 to 4.35 cm, median 4.06 cm, at about 6.4 mm per pixel, as the fitted width of the seam generator's raised-cosine trough scaled by the published 1.83 m spacing. The photograph's blur widens every profile, so the median bounds the strip from above; v2 assumed 5 cm (`reports/seam_width.json`, `reports/seam_pairs.csv`).
- **Family map:** 902 prims of the four families' classes rebound to 10 class-specific copies of the release materials they bind, every one resolved through composition, and no class coverage change over the bound (`reports/family_map.csv`, acceptance MJ-02). The blanket crinkle replaces v3's derived crinkle; the membrane and bus seams compose onto the release normal maps. The bus aluminium structure is texel-scale limited (`reports/uv_scale.csv`).
- **Noise floor on v3:** the repeat sits 4.9e-5 stops from the reference in grazing relief (bootstrap standard error 2.0e-3) and 1.1e-5 in mirror specular (9.1e-6); the 512-sample anchor sits 4.7e-3 (0.035) and 0.057 (0.030) stops away. The tolerance is 0.170 stops, set by the anchor in mirror specular; from the repeat alone the rule gives 6.0e-3 stops (`reports/glare_tolerance.json`). Every noise-arm launch started normally, at most 5.6 s in shader warm-up (`reports/launches.csv`).
- **What v2 changes on v3:** -0.130 stops in mirror specular and -0.022 in grazing relief, within the 0.170-stop tolerance and far beyond the gate's 2.013e-3. Nine labelled classes, the background among them, change over their floor in at least one render, including thermal blanket (median +0.056, 12 of 29 renders), sunshield membrane (+0.018, 8 of 29) and spacecraft bus (+0.010, 3 of 24). Per view the median luma difference is 9.2e-4, over the floor in all 36 views, where the anchor's is 8.9e-4 (`reports/class_differences.csv`, `reports/view_differences.csv`). In the montage the blanket difference has the patchy pattern of the v2 roughness map, and the rip-stop grid appears as thin lines on the membrane (`figures/v2_montage.png`).
- **Cost:** not matched. With three launches sharing the card, v2 on v3 reads 1.08 times the reference per delivered frame and the identical repeat 1.02 in this run, and 1.03 and 1.05 in the first full run (`reports/cost.csv` of each), so the launch-to-launch spread is as large as any v2 cost; the matched v1.1 measurement (job 7245, section 10) remains the cost evidence.
- **Still assumed:** 13 parameters: 11 of the blanket and bus families, the rip-stop trough's strength, and the overcoat thickness the fit supports (`reports/v2_parameters.csv`, `reports/inclusion_record.json`).
- **Memory:** in the first full run one launch peaked at 7,627.7 MiB against the 7,500 MiB per-worker budget the test run had set; three such launches fit the 12-slice grant, and the budget became 7,700 MiB, under which this run peaked at 7,659.7 MiB (`reports/launches.csv`).

## 15. Evidence

- **Run of record:** `records/runs/materials_radiometry/measured_optics_v2__20261010T130300Z__apmc5__574e4e`, run `20261010T205914Z_measured_optics_v2_full` (job 13130) and its first run `20261010T174426Z_measured_optics_v2_full` (job 13077), whose launches the second reused.
- **Proof set:** `docs/notebooks/measured_optics_v2_full_574e4e` (executed notebook, HTML and PDF).
- **Tolerance derivation:** `records/runs/materials_radiometry/snapshots_20261010/glare_gate_tolerance_v5_candidate/directory/glare_gate_tolerance_v5_candidate.json` (seven runs; the six-run `glare_gate_tolerance_v4_candidate` beside it omits 3159a2, which was sealed afterwards).
- **Earlier runs:** d16dc6 (job 6804), the 1826ca ladder and 3159a2 (job 7245, sealed October 10 as `records/runs/materials_radiometry/measured_optics_v2__20260925T114135Z__apmc5__3159a2`), with `records/runs/materials_radiometry/derivations/glare_gate_tolerance_v3.json`.
- **Decisions:** D-apmc5-071, D-apmc5-101, D-apmc5-109, D-apmc5-590, D-apmc5-592, D-apmc5-593; for the reopening D-apmc5-740 (run and inclusion), D-apmc5-741 (gate on v3), D-apmc5-742 (worker budget) and D-apmc5-743 (the repeated run of record).
- **V3 run of record:** `records/runs/materials_radiometry/measured_optics_jwst_v3_v1__20261026T221409Z__apmc5__56225e`, run `20261026T221429Z_measured_optics_jwst_v3_v1_full` (job 26662), proof set `docs/notebooks/measured_optics_jwst_v3_v1_full_56225e`.
- **V3 first full run:** `records/runs/materials_radiometry/measured_optics_jwst_v3_v1__20261026T200507Z__apmc5__c55139`, run `20261026T200535Z_measured_optics_jwst_v3_v1_full` (job 26645).
- **V3 test runs:** `records/runs/materials_radiometry/measured_optics_jwst_v3_v1__20261026T194802Z__apmc5__6b7d65` (job 26644, test mode, acceptance 9 of 9) and `records/runs/materials_radiometry/measured_optics_jwst_v3_v1__20261026T193301Z__apmc5__9f6e47` (job 26643, stopped at capture because the stage hash read the family map's internal references as files; fixed in `src/dtlib/renderstage.py`).
- **Sources:** `/data/shared/raw/telescope_throughput/pandeia_2026.7/` and `/data/shared/raw/telescope_photos/jwst_sunshield/`, with `provenance/telescope_throughput_g1_11s_20261026_record.json` and `provenance/telescope_photos_g1_11s_20261026_record.json`.
