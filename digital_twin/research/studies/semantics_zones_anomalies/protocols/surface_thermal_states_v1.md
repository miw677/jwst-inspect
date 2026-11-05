# Surface Thermal States Protocol

## Contents

- [1. Hypothesis](#1-hypothesis)
- [2. Conditions](#2-conditions)
- [3. Metrics](#3-metrics)
- [4. Acceptance](#4-acceptance)
- [5. Evidence](#5-evidence)

## 1. Hypothesis

The current JWST and Roman releases each carry a per-face surface thermal state an inspector LWIR camera can image: JWST from the approved sunshield run of record rebuilt unchanged on the v3 geometry, and Roman from a steady radiative equilibrium of its as-built meshes whose every coating, set point and leak is a sourced value or a sourced bound, whose bracket over those bounds contains NASA's published Lower Instrument Sun Shade temperatures, so the Roman state can be used without any value tuned to meet it.

## 2. Conditions

- **JWST:** CP3 `sunshield_thermal_v1` run of record 1c0ee1 (D-apmc5-371, D-apmc5-372) at its reference case, the hottest end of every bracket input, which its `reference_temperatures.parquet` carries; the membrane cells by the CP3 patch numbering, the bus and telescope-side boundaries and the tower and telescope-side blanket core profile of `config/thermal/sunshield_thermal_v1.yaml`; every other body unknown. The release is `jwst_inspect_scene` v3.
- **Roman geometry:** `roman_inspect_scene` v5 as built, each triangle's coating class the material the release itself binds; a closed solid's inner side carries no coating; a patch side sealed inside another solid is an occluder; a group of patch sides whose traced infrared never leaves the group (no ray escapes, reaches a boundary or another node) is a cavity sealed at the traced resolution, with no loss and so no steady state, and its sides carry no coating while each patch's other side stays live. Added before the run of record: attempt 4f6201 found 12 such back sides over 1.35 m2 at the reference and cold coatings, whose outflow was exactly zero, which left the no-leak cases without a steady state.
- **Roman coatings:** the rows of Henninger 1984 that `config/thermal/roman_thermal_v1.yaml` names per class, read from the report text; per class the coldest row (lowest absorptance over emittance), the reference row at the lower median of that ratio and the hottest row; one case takes every class at the same end.
- **Roman set points:** the primary and secondary mirrors between Davis et al. 2021's 265 K and Mirror Technology Days 2022's 267 K, the instrument carrier at Davis et al. 2021's 213 K, each with emittance between the bare-metal row and a black body.
- **Roman blanket leak:** a through-thickness effective emittance between 0 (a perfect blanket) and ICES-2018-35's conservative 0.03, coupling each blanket node to its body's sourced interior: the bus at the Roman technical repository's 298 K, the coronagraph at Davis et al. 2021's 293 K, the other instrument enclosures at the instrument carrier's 213 K and the barrel at the mirrors' temperature.
- **Roman Sun:** NASA's irradiance at 1 AU scaled to Roman's heliocentric distance at the flight-stage epoch, the beam at the epoch elongation and at the 54 and 126 degree ends of the flight-stage window.
- **Solver:** Monte Carlo ray tracing with NVIDIA Warp mesh ray queries; every patch side an adiabatic node, solar and infrared rays absorbed at each side's absorptance or emittance and reflected specularly otherwise, the exchange reduced on the device to a sparse matrix and one GMRES solve in sigma T^4; occluders cast solar shadow only.
- **Reference state:** reference coatings, the 0.03 leak, the epoch attitude and the set-point bodies at the warm end of their temperature and emittance bounds, CP3's convention for its reference; the bracket is every combination of the cold and hot coating cases, both leak ends, the three attitudes and both set-point ends, beside the reference.
- **LWIR preview:** the inspector v3 sheet's wide and zoom LWIR cameras imaging each state through `dtlib.lwir_view`, the same device path the observatory window runs, timed over a fixed frame count.

## 3. Metrics

- **JWST:** the CP3 patch count on v3 against the table, the thermal-relevant roots' geometry digests on v2 and v3, and the triangle counts of the bus, telescope-side and core-profile bodies against the run of record's `bodies.csv`.
- **Bookkeeping:** solar ray closure, energy closure and negative solutions of every Roman solve.
- **Convergence:** body area-weighted mean temperatures of the reference state over a halving patch ladder and a fourfold ray ladder, and the reciprocity asymmetry over the ray ladder.
- **Comparison:** the hottest sunlit and the coldest unlit blanket node of `/World/Bus`, where Davis et al. 2021 mount the sun shade, over every case, against NASA's +102 C and -135 C.
- **Preview:** frame time, device memory and the unknown-pixel share of each camera at each target.

## 4. Acceptance

- **JWST:** the patch count rebuilds exactly, every thermal-relevant root digest is identical on v2 and v3, and the body triangle counts equal the run of record's.
- **Bookkeeping:** solar ray closure and energy closure within 1e-9, no negative solution, every solve at a relative residual of 1e-12 by Jacobi-preconditioned GMRES. Attempt 83d116's cold no-leak residual floor of 2e-8 (moved to 1e-8 and 1e-7 before attempt 4f6201) was the unsealed cavity of the geometry rule above; with it sealed every bracket case solves near 1e-16, so the CP3 tolerances stand.
- **Convergence:** a body side converges when its area-weighted mean moves by at most 5 K between the two finest patches and 2 K between the two highest ray counts; a side that does not is unknown in the state; the comparator body's sides converge, the unconverged sides cover at most 5 percent of the solved side area, and the asymmetry falls by at least a factor 0.65 per fourfold ray increase. Revised before the run of record: attempt 7e44ab, on 0.5 and 0.25 m patches with 1024 and 4096 rays, held every body within those tolerances except the high-gain antenna, star trackers, aperture cover and the 0.3 m2 secondary-mirror struts, and its GMRES stalled at a relative residual of 6e-8 in the bracket cases, so the production moves to 0.125 m patches, 16384 rays per side and a direct sparse solve, and a side that still moves past the tolerance is shown unknown instead of at an unconverged temperature.
- **Comparison:** each published value inside the model's bracket; if either misses, the Roman state is not staged and the result is reported as it stands.
- **Preview:** both states image with every frame finite and the frame time recorded; the window's update rate is set from it.

## 5. Evidence

- **Tables:** `outputs/tables/{jwst_identity,jwst_bodies,coating_rows,coating_cases,roman_inputs,roman_network,patch_ladder,ray_ladder,cases,gates,preview}.csv`.
- **States:** `outputs/states/{jwst,roman}/state.{npz,json}` and the staged `outputs/publish/digital_twin/surface_thermal_states/versions/v1`.
- **Figures:** `outputs/figures/{jwst_state,roman_state,roman_bracket,lwir_preview,compute_usage}.png` with sidecars.
