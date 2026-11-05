# Complete Surface Thermal States Protocol

## Contents

- [1. Hypothesis](#1-hypothesis)
- [2. Conditions](#2-conditions)
- [3. Metrics](#3-metrics)
- [4. Acceptance](#4-acceptance)
- [5. Evidence](#5-evidence)

## 1. Hypothesis

Every visible side of the current JWST and Roman releases can carry a surface temperature and a low and high bracket an inspector LWIR camera can image, with no visible area left unknown: JWST's solar array, antenna, sunshield booms, secondary struts, the sun-side blanket and the bus and telescope-side exteriors solved around the CP3 run of record's membranes and core profile held as fixed set points (D-apmc5-372), and every Roman class solved, each coating, power and draw a value read from a public document or the bracket between two such values, so the states hold no invented number and NASA's published Roman sun shade temperatures and CP3's layer statistics stay inside their brackets.

## 2. Conditions

- **Sources:** `config/thermal/thermal_sources_v1.yaml`. Henninger 1984, Davis et al. 2021, NASA's Roman spacecraft page, Menzel et al. 2023, Rigby et al. 2023 and TFAWS 2023 are read from the sealed sources record c586d3 and checked against its manifest; Kauder 2005 (NASA/TP-2005-212792), whose table font is decoded by its fixed glyph shift, and the two 2024 Coronagraph Instrument overviews are downloaded into the attempt, or reused from a cache row whose sha256 still matches. Every fact is a pattern matched on the document's normalised text with its page and snippet kept.
- **Coatings:** per appearance class the rows `config/thermal/surface_thermal_v2.yaml` selects from Henninger 1984, Kauder 2005 and the CP3 run's Si-coated Kapton, following how the release renders the class (bare aluminium rows where it binds bare aluminium); the cold case is the lowest absorptance over emittance at the rows' range ends, the hot case the highest, the reference the lower median row.
- **Model:** a conductive class (paint, bare metal, composite, mirror coating, radiator, cells) is a sheet whose two sides share one temperature, and every conductive outward face of one closed prim shares one temperature whatever its coating (revised before the run of record: attempt 65cb5d at 65536 rays still moved the gold face of the secondary mirror, one closed prim on an M55J body, 3.07 K between 16384 and 65536 rays when its faces were split by coating); a blanket class keeps two sides, the outer coupled to its body's sourced interior through a through-thickness effective emittance between 0 and ICES-2018-35's conservative value. A side no source reaches joins an edge-adjacent unknown of the same prim, the isothermal limit of in-plane conduction. A reached side below its target's floor knob is held there and its heater power reported: Roman's default is 50 K, the owner's implausibility line for its warm telescope, and JWST's the coldest OTIS goal CP3 holds a telescope-side body at (19 K). Revised before the run of record: attempt 509920's full-resolution JWST reference left 0.63 m2 of shadowed boom wrap below 19 K, down to 0.46 K, with no floor. Prims under a configured assembly prefix whose surfaces come within its gap conduct as one part, open conductive sheets included, the conducted limit across a modelled joint; the sunshield booms' 347 segments form 83 assemblies at 0.01 m. Revised before the run of record 176f02: the per-patch solve of the booms' bare aluminium reached 788.8 K in run 3473b0 (D-apmc5-901, D-apmc5-902), which stays the comparator.
- **JWST:** `jwst_inspect_scene` v4; CP3 run 1c0ee1's membrane cells (each coated-copy triangle whose centroid overhangs its layer's cells taking the nearest cell within one CP3 patch edge) and 24 core-profile bands are fixed set points, each cell's bracket its reference scaled by its layer's coldest and hottest CP3 case statistic; the bus, propulsion, star trackers and sun-side blanket couple to the TFAWS bus temperature, the telescope-side bodies to the OTIS goals; the bus radiators dissipate the measured load to the array rating (Rigby 2023, TFAWS 2023) and the array delivers the same; the beam lies along the CP3 stack normal at CP3's irradiance.
- **Roman:** `roman_inspect_scene` v5; the mirrors and instrument carrier hold the v1 map's sourced set points; every other class is solved; the coronagraph enclosure rejects the instrument's stated operating power (both 2024 overviews), the array delivers between NASA's stated observatory power and Davis et al. 2021's generation capability; the Sun at the flight-stage epoch elongation and the two window ends, as in v1.
- **Solver:** Monte Carlo ray tracing with NVIDIA Warp mesh ray queries at 0.125 m patches, 8e6 solar rays and 65536 infrared rays per patch side, the exchange reduced on the device to a sparse matrix in sigma T^4, sides grouped into unknowns, a strongly connected group whose traced infrared never leaves it exempt as a sealed cavity, and one Jacobi-preconditioned GMRES solve with iterative refinement on the true residual per case. Revised before the run of record: attempt 9b0894 at v1's 16384 rays moved the 1.1 m2 gold secondary mirror's front and the boom wraps' back 5.6 and 5.3 K between 4096 and 16384 rays, so the production ray count is four times v1's and the ray ladder 16384 to 65536.
- **Bracket:** each target's reference case (reference coatings, the conservative leak, set points at their reference end, radiator power high, draw low), and every combination of the cold and hot coatings, both set-point ends and both leak ends (and Roman's three attitudes), the cold case with low power and high draw, the hot case with high power and low draw; each side's low and high are its coldest and hottest value over them.
- **Exemptions:** only a closed solid's inner side, a surface sealed inside another solid (its infrared rays end unresolved more often than the enclosed share) and the sides of a cavity whose traced infrared never leaves it may carry no temperature; each is listed by prim and reason.

## 3. Metrics

- **Coverage:** the visible side area without a temperature or bracket, per target, and the exempt area by reason and prim.
- **Bookkeeping:** solar ray closure, energy closure, the relative solve residual, the largest per-unknown energy imbalance over its characteristic energy, and negative solutions of every solve.
- **Convergence:** body-side area-weighted means of the reference state over a halving patch ladder and a fourfold ray ladder, and the reciprocity asymmetry over the ray ladder.
- **Identity:** the geometry and per-face material-binding digests of every top-level JWST root on v2 and v4, the CP3 patch count and body triangle counts against the run of record, and where any rebinding sits.
- **Comparison:** the hottest sunlit and coldest unlit Roman bus blanket node over every case against NASA's +102 C and -135 C, and each CP3 layer statistic's case range against the bracket of that layer's cells.
- **Preview:** unknown pixels, finiteness and frame time of the wide and zoom LWIR cameras from both sides of each state.

## 4. Acceptance

- **Coverage:** zero visible side area without a temperature and bracket on either target.
- **Bookkeeping:** ray and energy closure within 1e-9, every solve at a relative residual of at most 1e-12, every unknown's energy balance within G1-26's preregistered 1 percent of its characteristic energy, no negative solution.
- **Convergence:** v1's rule: a body side converges when it moves by at most 5 K between the two finest patches and 2 K between the two highest ray counts; the comparator body's sides converge, the unconverged sides cover at most 5 percent of the solved side area, and the asymmetry falls by at least a factor 0.65 per fourfold ray increase. Where v1 showed an unconverged side unknown, an unconverged side here carries its largest ladder change on both ends of its bracket. Revised before the run of record: attempts 65cb5d and 8a83a5 converged every side at 65536 rays except the 1.1 m2 gold face of the secondary mirror (3.07 and 2.77 K between 16384 and 65536 rays).
- **Identity:** no thermal-relevant geometry differs between v2 and v4, no CP3 membrane root's binding differs, the patch count and body counts equal the record's; the binding digests of the solved release are stored in its state so a later rebinding is flagged.
- **Comparison:** both published Roman values inside their brackets and no CP3 layer statistic outside its layer's bracket by more than 1e-9 K, the roundoff of an area-weighted mean that equals a CP3 case end by construction (attempt 9b0894 read 5.7e-14 K against a zero tolerance); nothing is tuned to meet them.
- **Preview:** all eight previews finite with zero unknown pixels, each pixel's specular path followed to 64 bounces. Revised before the run of record: attempt 5273d9, at the view's default of 8 bounces, hatched 689 JWST pixels whose first faces all carry a temperature (CP3 membrane cells and solved sides) and whose paths were still bouncing between the gold mirrors and the VDA films; at 64 bounces the same four views have none.

## 5. Evidence

- **Tables:** `outputs/tables/{sources_manifest,facts,coating_rows,coating_cases,jwst_identity,jwst_bodies,jwst_layer_scale,jwst_rebinding,jwst_classes,jwst_sealed,roman_inputs,roman_classes,roman_sealed,ladders,convergence,cases,jwst_layer_bracket,exempt_sides,gates,preview}.csv`.
- **Sources:** `outputs/raw/` with the new documents and `outputs/tables/sources_manifest.csv`.
- **States:** `outputs/states/{jwst,roman}/state.{npz,json}` and the staged `outputs/publish/digital_twin/surface_thermal_states/versions/v3`.
- **Figures:** `outputs/figures/{roman_bracket,lwir_preview,states,compute_usage}.png` with sidecars.
