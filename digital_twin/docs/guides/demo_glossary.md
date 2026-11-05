# Demo Glossary: Epochs, Frames, Presets, Telemetry

Every term the Demo Director panel, the launchers and the physics validation use, with the definition we actually implement and the formula where a number comes from one. The physics derivations live in `docs/methods/omniverse_physics.md`; the validation that scores them is `notebooks/experiments/lighting_epochs/flight_physics_validation.py` (PV-01 to PV-09).

## Contents

- [1. Time](#1-time)
- [2. Frames And Coordinates](#2-frames-and-coordinates)
- [3. Orbital Mechanics Terms](#3-orbital-mechanics-terms)
- [4. Forces](#4-forces)
- [5. Camera Presets](#5-camera-presets)
- [6. Transport And Rates](#6-transport-and-rates)
- [7. Telemetry Fields](#7-telemetry-fields)
- [8. Rendering Terms](#8-rendering-terms)
- [9. Data Provenance Terms](#9-data-provenance-terms)

## 1. Time

- **Epoch.** One instant on the mission clock. The panel shows it as a TDB date and time and, when the telemetry table carries it, the UTC string beside it.
- **TDB (Barycentric Dynamical Time).** The uniform time scale the JPL ephemerides are tabulated in; Horizons vector tables are TDB. It runs ahead of UTC by the leap seconds plus 32.184 s plus periodic terms below two milliseconds; the tables carry `datetime_utc` computed with the offset the constants declare.
- **JD (Julian Date).** Days since noon on 1 January 4713 BC; `jd_tdb` is the JD on the TDB scale. Time code `i` of a stage is `astro:jdTdbFirst + i * astro:secondsPerTimeCode / 86400`.
- **Coverage.** The first and last epochs a stage carries (`astro:jdTdbFirst`, `astro:jdTdbLast`). The dual stage runs from the JWST launch grid start (2021-12-25 18:00 TDB, the first 6 h grid point after Horizons' 13:01 start) to the end of 2026; Roman is visible only inside its own Horizons arc (2026-08-30 12:00 to 2026-10-12 12:00 TDB, coverage probed 2026-09-17).
- **Day 1.** Coverage start. `reset` returns there.
- **Source sample.** One Horizons row, 6 h apart; `step` moves one sample.
- **Operations epoch.** JWST 2022-01-24 00:00 TDB (the MCC-2 insertion into the L2 orbit), Roman 2026-08-31 00:00 TDB: the mission-scale and attitude criteria score rows from here; the launch and transfer rows before it are drawn and reported, not scored.

## 2. Frames And Coordinates

- **J2000 ecliptic frame.** Sun-centred, x toward the J2000 equinox, z along the ecliptic pole; every Horizons vector we fetch is in it (REF_PLANE ECLIPTIC, REF_SYSTEM J2000).
- **Rotating Sun-Earth frame.** Earth at the origin, +x along the Sun-to-Earth line continued outward (toward L2), +z along Earth's orbital angular momentum, +y completing the right-handed set; it turns once per year with Earth. The true-scale stages are authored in it, so L2 and the halo orbit hold still while the Sun, the star dome and the heliocentric group turn around Earth once a year.
- **Rotating-frame axes A(t).** Columns `x = r_earth / |r_earth|`, `z = (r_earth x v_earth) / |...|`, `y = z x x`, from the Horizons Earth position and velocity; a vector in ecliptic components becomes rotating components as `A(t)^T v`.
- **Heliocentric group.** `/World/Heliocentric`: an Xform whose translate is the Sun's rotating-frame position and whose orient is `A(t)^T`, so anything authored inside it in J2000 ecliptic coordinates composes exactly onto the rotating scene. The year orbits, the planets and the ecliptic grid live there.
- **Floating origin.** The director translates `/World` by minus the focus position every frame (in double precision, the session layer) so the focus composes at the origin and float32 on the GPU never sees 1.5e9 m. The panel's `truescale.shift_m` is that translate.
- **Ecliptic grid.** Rings at declared au radii (0.1 to 5 au on the shipped stage) and spokes every 30 degrees in the ecliptic plane through the Sun; a display aid, switched with the grid buttons.

## 3. Orbital Mechanics Terms

- **L2 (Sun-Earth Lagrange point 2).** The point beyond Earth on the Sun-Earth line where the Sun's and Earth's gravity plus the centrifugal term balance for a body co-rotating with Earth. Small-mass estimate `d = r (mu/3)^(1/3)` from Earth with `mu = GM_earth / (GM_sun + GM_earth)`; the L2 marker sits there and says approximate.
- **Halo orbit.** JWST's periodic orbit around L2, roughly six months per loop; PV-03 measures the loop period from the vertical excursion's sign changes (152 days measured on the extended table) and the Earth distance band (1.20 to 1.75 million km).
- **Transfer.** The outbound arc from launch to the L2 region; Roman's arc is monotonic in Earth distance for its whole coverage (PV-03).
- **Elongation.** The angle at the spacecraft between the Sun direction and the boresight; each mission keeps it inside a window (JWST 85 to 135 degrees, Roman 54 to 126 degrees) so the sunshield shades the optics.
- **Sunward axis.** The body +X of the constructed attitude, rolled toward the Sun in the plane normal to the boresight; `shield_normal_sun_angle_deg` is its angle to the Sun.
- **Constructed attitude.** The target-constrained frame: boresight (+Z) on a fixed J2000 target (RA 270 degrees, Dec 66.56 degrees, the north ecliptic pole), +X toward the Sun, no roll. It is a construction consistent with each mission's pointing constraints, not telemetry, and the panel says so under attitude.
- **Maneuver-like event.** An epoch where the finite-difference residual against gravity exceeds 2e-6 m/s^2: a station-keeping or trajectory-correction burn. The bookmarks list them; the interpolant criterion skips the interval they sit in.
- **Indirect term.** In heliocentric coordinates a perturbing body accelerates the Sun too; the equation of motion carries `GM_b (r_b - r)/|r_b - r|^3 - GM_b r_b/|r_b|^3` per body.

## 4. Forces

- **Solar gravity** `a_sun = GM_sun / r^2` with r the Sun distance.
- **Earth gravity** `a_earth = GM_earth / r_e^2` with r_e the Earth distance; **lunar gravity** likewise with the Moon.
- **Total gravity.** The magnitude of the vector sum of the point-mass terms (Sun, Earth, Moon in the telemetry; plus the seven planets in the validation and the dynamics branch).
- **Radiation pressure (modelled).** Cannonball: `a_srp = (S_0 / c) (au / r)^2 (C_r A / m)`, away from the Sun, with `S_0 = 1361 W/m^2`, `C_r A / m` 0.0633 m^2/kg for JWST and 0.01 m^2/kg for Roman (declared knobs). PV-01 checks that the quiet residual points away from the Sun at this order.
- **Irradiance** `S = S_0 (au / r)^2` in W/m^2.
- **Sun angular diameter** `2 asin(R_sun / r)` in degrees; the Sun light's `angle` attribute carries it per sample.
- **Forward Dynamics residual.** `|r_integrated - r_horizons|` at the current epoch, in km, after integrating the equations above with DOP853 from the Horizons state at the seed epoch; the panel shows it and the inspect log records it.

## 5. Camera Presets

Every preset is a rule evaluated live, not a stored pose; the rule names the look target, the viewing direction, and the half-extent that must fit the frame width at the director's field of view (40 degrees) with a 1.25 margin.

- **solar_overview.** Target the Sun; direction (0, -0.35, 0.94) in the ecliptic frame (from above the ecliptic, slightly south); half-extent 1.08 au so Earth's orbit fills the frame. Inertial: the camera holds still against the stars while Earth circles the Sun.
- **solar_system.** Same, half-extent 1.75 au: Mercury to Mars.
- **solar_system_outer.** Same, half-extent 5.8 au: out to Jupiter. Saturn, Uranus and Neptune lie outside the renderer's 2^40 m envelope at true scale and are not in the stage (see the demo report).
- **orbit_oblique.** Target the midpoint between Earth and L2; direction (-0.55, -0.7, 0.45) in the rotating frame; half-extent half the L2 distance plus 8.5e8 m. Co-rotating: L2 geometry holds still.
- **orbit_top.** Same target and extent, viewed along the orbit normal.
- **orbit_side.** Same, viewed across the ecliptic so the halo's vertical excursion shows.
- **sunward_three_quarter.** The spacecraft framed from the sunlit side at a 45 degree offset (`alpha_deg`) from the Sun direction, 0.7 frame occupancy.
- **shield_edge.** Along the sunshield plane so the layers read as a thin edge.
- **optics_three_quarter.** From the cold side, the mirror and instruments facing the camera.
- **orbital_follow.** Behind the spacecraft along its velocity, looking forward.
- **body_inspection.** A slow orbit around the body at constant distance (12 degrees per second azimuth).
- **Flight.** A preset change is a continuous camera move: the eye interpolates in log distance about the look target over `duration_s` (default 7 s; 0 cuts). **Camera hold** freezes it.
- **Focus.** The body the floating origin follows and the close presets frame: JWST, Roman, or the Sun, Earth and Moon in the true-scale scene.

## 6. Transport And Rates

- **play, reverse, pause, stop.** Mission time runs forward or backward at the labelled rate, stops, or returns to coverage start with the camera unchanged.
- **reset.** Coverage start, paused, hold released, focus Sun, `solar_overview` cut in, sunward exposure.
- **step forward, step back.** One source sample (6 h).
- **hold epoch.** Freeze mission time while the camera keeps moving.
- **Rates.** Labelled wall-clock ratios: real time; 1 mission hour per second; 6 mission hours per second (one source sample per second); 1, 6, 15, 30 and 90 mission days per second (a year in four seconds at the last).
- **Mode.** Reference Replay (poses from Horizons), Epoch Inspection (a single-sample stage), Live Maneuver (the PhysX pilot), Recorded History (playback of a pilot history); Forward Dynamics is a branch inside Reference Replay that the panel names when it is on.

## 7. Telemetry Fields

Every field is a column of `telemetry_<craft>.csv` produced by the validation and recomputed independently there (PV-09). The panel formats them; the snapshot verb returns them raw.

- **sun_distance_km** `|r_sc,sun|`; **sun_speed_km_s** `|v_sc,sun|` (heliocentric).
- **earth_distance_km** `|r_sc,earth|`; **earth_speed_km_s** `|v_sc,earth|` (geocentric).
- **moon_distance_km** `|r_sc,earth - r_moon,earth|`.
- **l2_distance_km** distance to the approximate L2 marker.
- **rot_speed_km_s** the speed in the rotating frame, `|v_rot|` with `v_rot = A^T (v - omega x r)`.
- **rot_x_km, rot_y_km, rot_z_km** the rotating-frame position relative to L2 (the halo loop coordinates).
- **sun_sc_earth_angle_deg** the angle at the spacecraft between the Sun and Earth directions; below 90 degrees means Earth is on the sunward hemisphere, which the shield covers.
- **shield_normal_sun_angle_deg** the angle between the sunward body axis and the Sun (0.2 degrees maximum measured; ceiling 45).
- **boresight_elongation_deg** the elongation; **elongation_in_window** 1 when inside the mission window.
- **boresight_moon_angle_deg** the angle between the boresight and the Moon direction.
- **a_sun_m_s2, a_earth_m_s2, a_moon_m_s2, a_total_m_s2** the point-mass accelerations and their vector sum's magnitude.
- **srp_modeled_m_s2** the cannonball radiation pressure; **irradiance_w_m2** the solar irradiance; **sun_angular_diameter_deg** as defined above.
- **datetime_tdb, datetime_utc, jd_tdb** the epoch on both scales.
- **attitude_kind, trajectory_kind** provenance strings from the flight-stage sidecars ("constructed target-constrained frame", "Horizons vectors").
- **Dual row** (two-craft stages): **separation_km** `|r_jwst - r_roman|`, **relative_speed_km_s** `|v_jwst - v_roman|`, checked for consistency between the sun-centred and earth-centred vectors (PV-06).
- **State row** (`states_<craft>.csv`): the heliocentric position and velocity in km and km/s and the unit directions to the Sun, to Earth and along the velocity, in the ecliptic frame, forward-time convention; the overlay arrows and the dynamics seed read them.

## 8. Rendering Terms

- **Marker.** An emissive sphere the director sizes to a fixed screen radius (3 px for Earth, 4 px for a craft, 2 px for the Moon and planets) while the true body is below 4 px, then hides; `demo:markerFor` names the body.
- **Path.** A physical curve: the rotating-frame tracks under `/World/Paths` (JWST pink, Roman red, the Moon's current lunation gray) and the inertial year orbits under `/World/Heliocentric/Paths` (Earth blue, JWST pink, Roman red, planets in their own colours).
- **Width bank.** Copies `w00..wNN` of one path at widths `base * factor^k`; the director shows the copy nearest 1.5 px at the eye's distance to the nearest path point and hides the path inside its precision radius (3,000 km for rotating tracks, 200,000 km for heliocentric ones).
- **Chunk.** A path longer than half the renderer's 2^40 m envelope is cut into pieces under double-precision pivots (`c00..`), each with its own bank.
- **Renderer envelope.** RTX warns once world coordinates pass 2^40 m (1.0995e12 m) and crashed with many such instances; bodies farther than 5.685 au from the Sun (the limit minus the 1 au Earth offset) are excluded at true scale.
- **Exposure preset.** Fixed tonemapper settings (ISO, f-number, exposure time, operator): `sunward` for the lit shield and the Sun-centred views, `dark_side` for the cold optics, `overview` and `evidence` for the older stages.

## 9. Data Provenance Terms

- **Horizons.** JPL's ephemeris service (`https://ssd.jpl.nasa.gov/api/horizons.api`); every vector table is fetched with its URL, retrieval time, row count and sha256 recorded in a manifest.
- **Demo fetch.** `tools/fetch_demo_ephemerides.py`: JWST (-170) and Roman (-211) Sun- and Earth-centred, the Moon (301) Earth-centred, on the shared 6 h grid over the launch-to-arc-end windows; the validation reads it through `DT_DEMO_RAW_DIR`.
- **Validation interface.** The parquet and csv tables a green `flight_physics_validation` attempt publishes: `ephemeris_jwst`, `ephemeris_roman`, `moon_states`, `planet_states`, `telemetry_*`, `dual_geometry`, `maneuver_events`, `acceptance.json`. `tools/build_demo_stages.py` consumes only those.
- **Demo data dir.** the former shared demo folder, sealed at `/data/groups/digital_twin/records/runs/reuse_reproduction/snapshots_20260927/solar_v6_demo_stages/directory`: the built stages, the csv tables the director reads (Kit's Python has no pandas), `bodies_heliocentric.csv` for the dynamics branch, `camera_presets.json`, `validation.json` naming the green attempt.
- **Control ledger.** Every command a session receives over the control socket, appended as JSON lines (`OV_SEAT_LEDGER`, beside the Kit log of a direct session).
