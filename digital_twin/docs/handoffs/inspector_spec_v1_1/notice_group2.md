# G1-23 Notice To Group 2: Inspector Specification V1.1 Adds A Thermal Camera

Our Group 1 draft notice to Group 2 on `interface/v2/inspector_spec_v1_1.yaml` (task cards G1-23 and G1-26, decisions D-apmc5-349, D-apmc5-355, D-apmc5-364 and D-apmc5-365). It is a draft: nothing here is sent, and v1.1 is not frozen until its owner and reviewer approve it.

## Contents

- [1. Recipients](#1-recipients)
- [2. What Is Added](#2-what-is-added)
- [3. What Stays Valid](#3-what-stays-valid)
- [4. Allowlist And Register Changes](#4-allowlist-and-register-changes)
- [5. Gaps](#5-gaps)
- [6. What We Ask Of Group 2](#6-what-we-ask-of-group-2)
- [7. Evidence](#7-evidence)

## 1. Recipients

- **Group 2, Benchmark:** Chi Chun Siu (G1-23 measurement recipient and reviewer), Crystal Huang (author of the pinned inspector reference) and Yi-wei Liu.
- **Copy:** Group 3 receives its own notice, `notice_group3.md`, beside this one.

## 2. What Is Added

- **A separately configured LWIR camera:** `sensors.thermal_camera`, the Teledyne FLIR Boson 640 uncooled microbolometer, 8 to 14 um, 640 by 512 pixels at 12 um pitch, 60 Hz, with an 8 ms thermal time constant, all read from the datasheet catalog of lane L1 and checked value by value against its facts table.
- **The lens and the rule that chose it:** the 20640A032 lens (f/1.00, 14 mm, 92 percent transmission, 42 percent MTF at Nyquist on axis). The lens is refocused once to a fixed focus distance, `DT_LWIR_FOCUS_M` with a documented default of 8 m (D-apmc5-365), so that the 5 m minimum clearance to the 25 m survey clearance stays inside a two-pixel circle of confusion. The rule keeps the catalogued lenses for which such a focus exists, then takes the finest IFOV; AS50 and A032 survive, A032 is selected, and A032 also has the lowest lens-scaled NEDT factor of the five. The five candidates and their numbers are in the spec and in the footprint sidecar.
- **The noise model:** Gaussian temporal noise at the industrial NEDT limit of 40 mK at f/1.0, referred to the scene by the datasheet's (f/#)^2 over transmission, which gives 43.5 mK with the A032 lens. The professional and consumer limits are alternatives selectable by `DT_LWIR_NETD_GRADE`.
- **A sensor model and its fixture:** `src/dtlib/lwir_sensor.py` (NVIDIA Warp) turns per-pixel temperature and emissivity maps into band radiance, applies transmission, f-number, a Nyquist-matched MTF blur, a per-range geometric defocus disc, the time-constant lag and the temporal, column and row noise, and inverts to apparent temperature. Following D-apmc5-364, frames come from the thermal solver maps through this model. The blackbody-plate fixture passed 20 of 20 gates on the full array, including the defocus disc against the thin-lens formula at 5 m, 8 m, 25 m and infinity (section 7).
- **Mount, timing and footprint:** the thermal camera sits in the UpperMultispectral housing of the published inspector, placed by the same rule that produces the published navigation-camera mounts; latency is one frame period; `interface/v2/pixel_footprint_v1_1.csv` adds thermal IFOV, footprint, resolvable size, swath, focus flags, the configured focus distance, the defocus blur diameter in metres and pixels, and a within-circle-of-confusion flag at every v1 range.
- **The star tracker:** the Ball CT-60x block from lane L3 is included verbatim under `star_tracker.block`, every value checked against its catalog fact; it is the sourced realisation of `attitude_estimate`.

## 3. What Stays Valid

- **v1 is unchanged and stays the contract in force.** Every v1 field, value and record field is carried into v1.1 unchanged; the five v1 footprint columns of the v1.1 table are byte-identical to `pixel_footprint_v1.csv`.
- **One pin moved:** v1.1 pins the current inspector sheet (`efebf5ab`), amended in place on October 2 by D-apmc5-288; v1 still pins the earlier `e498af83`. The camera block both restate is the same, so the RGB measurements Group 2 generates do not change.

## 4. Allowlist And Register Changes

- **Observable allowlist:** adds `thermal_observation.image_asset_ref` and `temporal.channels.camera_lwir.availability`.
- **Truth only:** adds `simulator_truth.temperature_map` and `simulator_truth.emissivity_map`; the maps that drive the sensor model never reach a sensor-conditioned model.
- **Register:** measurement register v1 carries no LWIR field, so the thermal record fields are listed as a register gap; consuming the channel needs a register revision on the Group 2 side.

## 5. Gaps

- **NEDT condition and lens scaling:** read from page 134 of the raw datasheet but not yet catalogued facts.
- **Typical NEDT:** only acceptance-test upper limits are published, so modelled detectability is a lower bound.
- **Close-up focus (G-LWIR-04):** the two-pixel circle of confusion that counts 5 m to 25 m as in focus is a design assumption, not a published depth of field; the datasheet gives only the near focus as shipped and after refocus, and the through-focus MTF is not published, so the geometric disc on top of the Gaussian MTF kernel is an approximation.
- **Far-range blur (G-LWIR-15):** at the 8 m focus the geometric blur exceeds the two-pixel circle at the 60 m initial clearance and at infinity; nothing beyond the survey clearance is held to it.
- **MTF shape:** one on-axis point at Nyquist; the Gaussian form, off-axis MTF and distortion are not sourced.
- **Dynamic range:** the high-gain scene range, saturation and the low-gain state are not catalogued.
- **Spectral emissivity and response:** emissivity is grey and the band is integrated flat; neither the Boson spectral response nor per-material LWIR emissivity is sourced here.
- **Emission AOV precision:** the pinned Isaac Sim reads the `PtSelfIllumination` AOV as float16, which quantises absolute band radiance near 303 K in steps of 36 mK against the 43.5 mK NEDT, so temperatures reach the sensor model as solver maps and the AOV serves geometry and visibility only (D-apmc5-364); an emission route would need a scaled encoding.
- **Flight behaviour:** shutter flat-field events, radiation and vacuum behaviour of the commercial core are not sourced.
- **Latency:** not catalogued; one frame period by the v1 convention.

## 6. What We Ask Of Group 2

- **Review:** whether the two observable fields and the noise model fit the synthetic-data generation and the noise validation Group 2 owns.
- **Register:** whether measurement register v1 gains the thermal fields, or the channel stays outside the register until a later revision.

## 7. Evidence

- **Specification:** `interface/v2/inspector_spec_v1_1.yaml`, validated with no problems by `python -m dtlib.inspector_spec --spec interface/v2/inspector_spec_v1_1.yaml`.
- **Catalog run of record:** `damage_sources_v1__20261004T032405Z__apmc5__254b67` (Slurm job 10132), `outputs/tables/facts.csv`.
- **Fixture:** attempt `lwir_sensor_fixture_v1__20261004T155155Z__apmc5__286c16`, Slurm job 10303, `outputs/tables/gates.csv`, `defocus.csv` and `noise.csv`; it supersedes jobs 10271 (temporal noise only) and 10241 (no defocus). Chain comparison: attempt `lwir_chain_comparison_v1__20261004T160103Z__apmc5__1f7a42`, Slurm job 10310, `outputs/tables/terms.csv`.
- **Isaac Sim probe:** attempt `isaac_emission_probe_v1__20261004T143555Z__apmc5__d873c8`, Slurm job 10249, `outputs/isaac_emission_probe.json`; it supersedes job 10246, whose renderer was not woken.
