# G1-23 Notice To Group 3: Inspector Specification V1.1 Adds A Thermal Camera

Our Group 1 draft notice to Group 3 on `interface/v2/inspector_spec_v1_1.yaml` (task cards G1-23 and G1-26, decisions D-apmc5-349, D-apmc5-355, D-apmc5-364 and D-apmc5-365). It is a draft: nothing here is sent, and v1.1 is not frozen until its owner and reviewer approve it.

## Contents

- [1. Recipients](#1-recipients)
- [2. What Is Added](#2-what-is-added)
- [3. What Stays Valid](#3-what-stays-valid)
- [4. Allowlist Changes](#4-allowlist-changes)
- [5. Runtime Consequences](#5-runtime-consequences)
- [6. Gaps](#6-gaps)
- [7. What We Ask Of Group 3](#7-what-we-ask-of-group-3)
- [8. Evidence](#8-evidence)

## 1. Recipients

- **Group 3, Autonomous Inspection:** Jonathan Cirone (G1-23 actuator and safety review) and Gwen Sarapata, who hold the published inspector.
- **Copy:** Group 2 receives its own notice, `notice_group2.md`, beside this one.

## 2. What Is Added

- **A separately configured LWIR camera:** `sensors.thermal_camera`, the Teledyne FLIR Boson 640 (8 to 14 um, 640 by 512, 12 um pitch, 60 Hz, 8 ms time constant) with the 20640A032 lens (f/1.00, 14 mm, 32.0 by 25.6 degree field), every value from the lane L1 datasheet catalog and checked against its facts table.
- **Mount:** the UpperMultispectral housing of the published inspector, `position_body_m` [-0.177, 0.2915, 0.079] in the body frame, boresight +Y with the navigation-camera rotation. It is placed by the rule that produces the published navigation-camera mounts, which reproduces PortNavigation exactly; it is the multispectral housing nearest PortNavigation, 0.146 m away against 0.160 m for LowerMultispectral.
- **Timing:** device maximum 60 Hz, survey capture at the RGB survey cadence, latency one frame period (1/60 s), timestamp at frame readout; the 8 ms bolometer lag is modelled in the signal, not in the timestamp.
- **Validity flag:** `temporal.channels.camera_lwir.availability` with the v1 states available, missing, invalid, stale and not_emitted.
- **Sensor model:** `src/dtlib/lwir_sensor.py` (NVIDIA Warp) produces band radiance and apparent temperature from temperature and emissivity maps with transmission, f-number, a Nyquist-matched MTF, a per-range geometric defocus disc, the time-constant lag and temporal, column and row NEDT noise, fed from the thermal solver maps (D-apmc5-364); its fixture passed 20 of 20 gates (section 8). Under D-apmc5-370 it is the camera part of the one LWIR model: `camera_frame` takes the band-radiance image of `src/dtlib/lwir.py` (the scene part, specular reflections traced in Warp) at the frame range.
- **The star tracker:** the Ball CT-60x block from lane L3 (`config/experiments/star_tracker_spec_block_v1.yaml`, branch `apmc5/fp2-temporal`) is included verbatim under `star_tracker.block`, every value checked against its catalog fact; it is the sourced realisation of `attitude_estimate`. Its own gaps (mount, Earth and target exclusion, reset time, anomaly rate) travel inside the block.

## 3. What Stays Valid

- **v1 is unchanged and stays the contract in force.** The camera, range, inertial and attitude channels, the actuators, the timing chart rows and the record fields are carried into v1.1 unchanged, and a consumer that ignores the thermal camera and the star tracker reads exactly v1.
- **One pin moved:** v1.1 pins the current inspector sheet (`efebf5ab`, amended in place on October 2 by D-apmc5-288); v1 still pins `e498af83`. The amendment changed mass, inertia and thrusters, not the camera; Group 3 already runs the amended vehicle.

## 4. Allowlist Changes

- **Observable allowlist:** adds `thermal_observation.image_asset_ref` and `temporal.channels.camera_lwir.availability`; a policy or estimator may read them.
- **Truth only:** adds `simulator_truth.temperature_map` and `simulator_truth.emissivity_map`; they drive the sensor model and must never reach the policy or the estimator.

## 5. Runtime Consequences

- **Use rule:** a thermal frame may be used only at or after `t_received_s`, one frame period after acquisition, as for every v1 channel.
- **Close approach:** the A032 lens is refocused to a fixed distance, `DT_LWIR_FOCUS_M` with a documented default of 8 m (D-apmc5-365), so the 5 m minimum clearance, the 10 m standoff and the 25 m survey clearance all fall inside the two-pixel circle of confusion; the footprint table gives the defocus blur in metres and pixels at every range, and the sensor applies it per frame.
- **Resolution:** thermal IFOV is 0.857 mrad, so a two-pixel feature is 8.6 mm at 5 m and 42.9 mm at 25 m (`interface/v2/pixel_footprint_v1_1.csv`).

## 6. Gaps

- **Close-up focus (G-LWIR-04):** the two-pixel circle of confusion is a design assumption, not a published depth of field, and the through-focus MTF is not published, so the geometric disc is an approximation.
- **Far-range blur (G-LWIR-15):** at the 8 m focus the blur exceeds the two-pixel circle at the 60 m initial clearance and at infinity; nothing beyond the survey clearance is held to it.
- **Latency:** not catalogued; one frame period by the v1 convention.
- **Emission AOV precision:** the pinned Isaac Sim reads the `PtSelfIllumination` AOV as float16, which quantises absolute band radiance near 303 K in steps of 36 mK against the 43.5 mK NEDT, so temperatures reach the sensor model as solver maps and the AOV serves geometry and visibility only (D-apmc5-364); an emission route would need a scaled encoding.
- **Flight behaviour:** shutter flat-field events and their dropouts, radiation and vacuum behaviour of the commercial core are not sourced, so the availability flag carries no modelled outage yet.
- **Dynamic range:** the high-gain scene range and saturation are not catalogued, so hot targets are not flagged as saturated.
- **Housing fit:** the UpperMultispectral housing is geometry only and the Boson and A032 envelope is not catalogued.
- **NEDT:** modelled at the acceptance-test upper limit; the test condition and lens scaling are read from the raw datasheet but not yet catalogued.
- **Star tracker:** no catalogued mount, Earth or target exclusion, reset time or anomaly rate (the block's own gaps).

## 7. What We Ask Of Group 3

- **Review:** whether the mount, the latency convention and the availability states fit the runtime application and estimator integration Group 3 owns.
- **Close approach:** the focus distance is now the knob `DT_LWIR_FOCUS_M`; whether the close-approach phases accept the two-pixel tolerance behind G-LWIR-04, or need a different focus per phase.

## 8. Evidence

- **Specification:** `interface/v2/inspector_spec_v1_1.yaml`, validated with no problems by `python -m dtlib.inspector_spec --spec interface/v2/inspector_spec_v1_1.yaml`, which also recomputes the mount from the published USD.
- **Catalog run of record:** `damage_sources_v1__20261004T032405Z__apmc5__254b67` (Slurm job 10132), `outputs/tables/facts.csv`.
- **Fixture:** attempt `lwir_sensor_fixture_v1__20261004T155155Z__apmc5__286c16`, Slurm job 10303, `outputs/tables/gates.csv`, `defocus.csv`, `lag.csv` and `noise.csv`; it supersedes jobs 10271 (temporal noise only) and 10241 (no defocus). Chain comparison: attempt `lwir_chain_comparison_v1__20261004T160103Z__apmc5__1f7a42`, Slurm job 10310, `outputs/tables/terms.csv`.
- **Isaac Sim probe:** attempt `isaac_emission_probe_v1__20261004T143555Z__apmc5__d873c8`, Slurm job 10249, `outputs/isaac_emission_probe.json`; it supersedes job 10246, whose renderer was not woken.
