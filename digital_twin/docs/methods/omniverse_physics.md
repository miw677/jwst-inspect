# Physics And Implementation Guide For JWST And Roman In NVIDIA Omniverse

This guide defines the orbital mechanics, space physics, attitude, lighting, and environment model for our JWST and Roman digital twins, and how each piece is or will be built in NVIDIA Omniverse and Isaac Sim on this workstation. Every claim about this workstation is verified against a file on it, and the first milestone is implemented: the `flight_epoch_replay` experiment under the lighting epochs study replays both observatories' real Horizons trajectories into epoch-correct flight stages with an oriented sun, an inertial starfield, a constrained attitude, and rendered evidence. Its protocol is `research/studies/lighting_epochs/protocols/flight_epoch_replay_v1.md` and its service code is `src/dtlib/flightstate.py`.

## Contents

- [1. Recommended Design](#1-recommended-design)
- [2. Scene Facts On This Workstation](#2-scene-facts-on-this-workstation)
- [3. What The Orbits Look Like](#3-what-the-orbits-look-like)
- [4. Frames, Time, Precision & State Data](#4-frames-time-precision--state-data)
- [5. Translational Physics & Microgravity](#5-translational-physics--microgravity)
- [6. Orientation, Pointing & Attitude Dynamics](#6-orientation-pointing--attitude-dynamics)
- [7. Sun, Stars, Earth & Moon](#7-sun-stars-earth--moon)
- [8. Thermal, Vacuum, Radiation & Optics](#8-thermal-vacuum-radiation--optics)
- [9. Building It In Isaac Sim On This Workstation](#9-building-it-in-isaac-sim-on-this-workstation)
- [10. The Implemented First Milestone](#10-the-implemented-first-milestone)
- [11. PhysX Integration](#11-physx-integration)
- [12. Where Cosmos 3 Fits](#12-where-cosmos-3-fits)
- [13. Execution Sequence & Acceptance](#13-execution-sequence--acceptance)
- [14. Data Still Required](#14-data-still-required)

## 1. Recommended Design

Build a double-precision astrodynamics and spacecraft-state service connected to an Omniverse scene. Use Isaac Sim and PhysX for local mechanisms, selected rigid-body experiments, sensors, and rendering. Use a separate optical model for scientific images. Cosmos 3 generates visual variations and assists scene reasoning after the physical simulation produces its reference data.

Both observatories operate in the Sun-Earth L2 region, approximately 1.5 million kilometers beyond Earth away from the Sun. Neither sits motionless at L2 nor follows a conventional circular orbit around Earth: L2 is a location in a rotating gravitational system with no mass at its center.

**Epoch matters.** Roman launched on 2026-08-30; its Horizons arc begins at 11:59:09 TDB that day and, probed on 2026-09-10, extends to 2026-10-02 18:37:09 TDB, which is transfer and commissioning, not operations. JWST operates near L2 with reconstructed and predicted vectors on disk through 2026-12-31. A simulation dated today must represent Roman in transfer; operational-constraint checks against it are labeled as design comparisons, exactly as the implemented sidecars record. [NASA Roman launch report](https://www.nasa.gov/news-release/nasas-dark-universe-seeking-nancy-grace-roman-space-telescope-launches/)

Run three distinct modes and never blur them:

1. **Mission replay:** read reference position, velocity, attitude, and events. This is the implemented starting point and the strongest way to reproduce recorded movement.
2. **Predictive simulation:** integrate forces, torques, actuators, and guidance from an initial state, then compare against independent reference data.
3. **Inspection:** side-by-side comparison stages with explanatory lighting, excluded from physical measurements. The published side-by-side stages are this mode.

```mermaid
flowchart TD
    D["Ephemerides, telemetry, catalogs"] --> S["Clock and state service"]
    F["Force, torque, thermal models"] --> S
    S --> U["Omniverse flight stage and sensors"]
    S --> O["Wave optics and detector model"]
    U --> C["Cosmos visual experiments"]
    U --> V["Reference validation"]
    O --> V
    C --> V
```

The arrows show data ownership. Any PhysX feedback enters the state service through an explicit coupling interface; two solvers must never independently integrate the same degree of freedom.

## 2. Scene Facts On This Workstation

Everything in this section was read from the workstation on 2026-09-10, replacing the earlier draft's unverifiable caveats.

### 2.1 The Side-By-Side Stages Are Inspection Mode

`/data/shared/assets/jwst_side_by_side_v1/jwst_side_by_side_v1.usda` and `/data/shared/assets/digital_twin/roman_side_by_side_v1/roman_side_by_side_v1.usda` each place the NASA-delivered model beside our rebuild, offset along Y by half the recorded separation, with bounding-box centering translations. Their sidecars record the source paths, sha256 digests, extents, and composed prim counts; treat every number there as citable through the sidecar path, not from memory.

- **Comparison offsets are not flight state.** The Y translations separate two versions of one telescope for inspection; they are not spacecraft positions and not the separation between JWST and Roman. The implemented flight stages carry no comparison offsets.
- **Bounding-box centering is not a center of mass.** The `Centered` translations negate the recorded bounding-box centers. The implemented flight stages recompute the untransformed bound live and label the alignment `bounding_box_center_recomputed` with `rotation_rba` explicitly `identity, unverified` until measured mass properties and calibrated mesh directions exist.
- **The Roman axis question is resolved by source selection.** The delivered Roman model records a Y-up source; our rebuilt package is Z-up. The flight stages reference the rebuilt packages, so no axis conversion is needed, and the delivered-model conversion stays an inspection-mode concern.
- **Never sublayer the two comparison wrappers together.** Their identical prim paths would compose onto each other.

### 2.2 The Published Packages Carry Calibrated Lighting And Physics

`/data/shared/assets/jwst_inspect_scene_v1_1/jwst_inspect_scene_v1_1.usda` and `/data/shared/assets/digital_twin/roman_inspect_scene_v0_1/roman_inspect_scene_v0_1.usda` are our published rebuilt scenes. Each sublayers its own `layers/environment_epoch.usda` and `layers/physics_v1.usda` among its composition stack.

- **The sun is already photometric.** Each environment layer authors a normalized `DistantLight` whose intensity is the illuminance integrated from the TSIS-1 solar spectrum against the CIE 1931 functions, with the derivation recorded on the prim (`sun:derivedFrom`, `sun:illuminanceLux`, `sun:bandIrradianceWattsPerSquareMetre`). Read the layer for the values; do not restate them from memory.
- **The star dome is background-only by design.** The dome uses the 16k star map from `/data/shared/raw/env_lighting/starmaps/` with diffuse and specular zeroed, because the map has no established absolute radiometric scale. It shows stars without illuminating hardware.
- **The physics layer declares free fall and measured mass.** `layers/physics_v1.usda` authors `/World/PhysicsScene` with gravity magnitude zero and carries the mass citation (Menzel et al. 2023, PASP 135 058002) plus per-component collision and mass schemas driven by `config/targets/<target>/mass_budget.yaml`.
- **What was missing was orientation.** Neither the sun nor the dome carried an epoch-dependent orientation. That is exactly what the flight stages author: the sun oriented and inverse-square scaled from the ephemeris at every sample, the dome tilted once into the ecliptic frame and never sampled in time.

### 2.3 Flight Hierarchy

The implemented flight stages author this hierarchy, one stage per telescope:

```text
/World/PhysicsScene
/World/Environment/Sun            (over: epoch orientation, angle, intensity)
/World/Environment/StarDome       (over: inertial equatorial-to-ecliptic tilt)
/World/Environment/EarthProxy
/World/Environment/MoonProxy
/World/Spacecraft/<Name>/State
/World/Spacecraft/<Name>/State/Frames/Boresight
/World/Spacecraft/<Name>/State/Frames/SunwardReference
/World/Spacecraft/<Name>/State/GeometryAlignment/Asset
```

`State` is the spacecraft pose: a double-precision translate held at the floating origin and a double-precision orient carrying the attitude, time-sampled across the replay window. `GeometryAlignment` is the fixed transform from asset coordinates into the state frame. The referenced package's own `Environment` and `PhysicsScene` are deactivated under `Asset`, so exactly one sun, one dome, and one physics scene compose; the run audit measures this rather than assuming it.

If an asset point is `p_A`, the body-coordinate point is

\[
p_B=R_{BA}(p_A-c_A),
\]

where `c_A` is the center of mass in asset coordinates and `R_BA` maps asset axes into body axes. Today `c_A` is the recomputed bounding-box center and `R_BA` is identity, both recorded as provisional on the prim and in the sidecar. Calibrating them against mission V-frame directions and a measured center of mass is the named follow-up; validate with at least two nonparallel physical directions and a measured length.

## 3. What The Orbits Look Like

### 3.1 View From The Sun

Both observatories accompany Earth around the Sun on approximately annual heliocentric trajectories. Near L2 they are farther from the Sun than Earth; Earth's gravity contributes the additional inward acceleration needed to co-rotate with the Sun-Earth line. A Sun-only Kepler orbit at that distance would have the wrong period.

### 3.2 View Rotating With The Sun-Earth Line

Freeze the Sun-Earth line in the display and the telescope traces a large three-dimensional loop near L2, moving above and below the ecliptic. A halo orbit is a periodic family of the ideal circular restricted three-body problem; a quasi-halo or Lissajous-like trajectory needs not close. Real mission trajectories are perturbed and maneuvered, so a perfect repeating ellipse is only an illustration.

JWST's loop takes approximately six months, with documented distance from L2 of about 250,000 to 832,000 km and vertical extent about plus or minus 520,000 km. The implemented run measures our replay window against exactly those numbers as a widened consistency band and publishes the measured values in the trajectory figure sidecar. Roman's operational design is its own quasi-halo; on today's date it is in transfer, and its stage sidecar says so. [JWST orbit characteristics](https://jwst-docs.stsci.edu/jwst-observatory-characteristics/jwst-orbit), [Roman mission overview](https://roman-docs.ipac.caltech.edu/roman-proposals-home/cycle-1-call-for-proposals/mission-overview)

Documented operating constraints used as checks, never as initial conditions:

- **JWST science solar elongation:** 85 to 135 degrees, with roll freedom of a few degrees varying across that range. [JWST field of regard](https://jwst-docs.stsci.edu/jwst-observatory-characteristics/jwst-target-viewing-constraints/jwst-field-of-regard-for)
- **Roman science solar elongation:** 54 to 126 degrees, with roughly plus or minus 15 degrees of roll about the maximum-power orientation. [Roman observing constraints](https://roman-docs.stsci.edu/roman-instruments/the-wide-field-instrument/observing-with-the-wfi/wfi-quick-reference)
- **Station keeping:** occasional trajectory-correction maneuvers, roughly every 42 days for JWST and planned roughly every 28 days for Roman at L2; never continuous hovering. [Roman transfer and station keeping](https://science.nasa.gov/blogs/roman/2026/08/31/nasas-roman-completes-first-mid-course-correction-burn/)

Distance to Earth and distance to L2 are different quantities; JWST's maximum Earth distance in the mission description is approximately 1.8 million kilometers.

### 3.3 How To Display The Shape

Provide three synchronized views, and keep overview scale conversion out of the physics:

1. A heliocentric overview of Sun, Earth, and both trajectories.
2. A rotating Sun-Earth view with XY, XZ, and YZ projections around L2, axes in kilometers, equal scale per projection.
3. A spacecraft-following view at physical meter scale showing attitude, sun direction, and the celestial background.

The implemented run draws views 1 and 2 in `flight_trajectories.png` with a sidecar carrying every number; the flight stages are view 3. At true solar-system scale the spacecraft is visually unresolved, so overview views use labeled tracks and the local stage carries the hardware.

An idealized loop can be written

\[
x=x_{L2}+A_x\cos(\omega t),\quad
y=A_y\sin(\omega t),\quad
z=A_z\cos(\omega_z t+\phi),
\]

but arbitrary amplitudes and frequencies do not satisfy the equations of motion. Use the flight ephemeris for replay, or a numerically corrected three-body solution for a dynamical demonstration.

### 3.4 L2 Distance And Three-Body Mechanics

For Sun-Earth separation `a` and mass ratio `mu`, the small-mass L2 distance from Earth is

\[
d_{L2}\simeq a\left(\frac{\mu}{3}\right)^{1/3}\approx1.5\times10^9\ \mathrm{m},
\]

with `mu` built from the DE440 gravitational parameters carried as knobs (`GM_SUN_M3_S2`, `GM_EARTH_M3_S2`, `GM_MOON_M3_S2`). The implemented rotating-frame plot marks that instantaneous L2 and labels it approximate; the spacecraft track always comes from the ephemeris. [JPL astrodynamic parameters](https://ssd.jpl.nasa.gov/astro_par.html)

For the circular restricted three-body problem, normalize distance by `a` and time by `1/n` with

\[
n=\sqrt{\frac{G(M_\odot+M_E)}{a^3}},\qquad
\mu=\frac{M_E}{M_\odot+M_E},
\]

place the Sun at `(-mu,0,0)` and Earth at `(1-mu,0,0)` in the rotating barycentric frame, define

\[
r_1=\sqrt{(x+\mu)^2+y^2+z^2},\quad
r_2=\sqrt{(x-1+\mu)^2+y^2+z^2},\quad
U=\tfrac12(x^2+y^2)+\frac{1-\mu}{r_1}+\frac{\mu}{r_2},
\]

and integrate

\[
\ddot x-2\dot y=U_x,\qquad
\ddot y+2\dot x=U_y,\qquad
\ddot z=U_z.
\]

The velocity terms are Coriolis terms and the quadratic part of `U` supplies the centrifugal terms. The conserved Jacobi quantity of the ideal autonomous model is `C_J=2U-(\dot x^2+\dot y^2+\dot z^2)`; it is a validation for the ideal model, not a conservation requirement for the real maneuvering spacecraft. L2 orbits have unstable directions, so small errors grow and station keeping is periodic correction. The JPL three-body catalog supplies corrected periodic initial states for `sun-earth` L2 halo families; a catalog orbit is a mathematical reference, not a flight ephemeris. [JPL three-body orbit interface](https://ssd-api.jpl.nasa.gov/doc/periodic_orbits.html)

## 4. Frames, Time, Precision & State Data

### 4.1 The Implemented Convention

The Horizons vector tables this project holds and fetches are sun-centered or earth-centered J2000 ecliptic states in AU and AU per day with TDB timestamps; the live response header names `Reference frame : Ecliptic of J2000.0`. The implemented convention follows the data:

- **Dynamics positions and velocities:** sun-centered J2000 ecliptic, 64-bit meters and meters per second, converted at the load boundary in `dtlib.flightstate.merge_states`.
- **Time:** TDB, carried as Julian date and as a labeled `datetime_tdb` column. The roughly 69 second TDB-UTC offset moves the sun direction by under a thousandth of a degree and is documented rather than silently mixed; a precision extension converts through a leap-second-aware time library.
- **Attitude:** scalar-first unit quaternion mapping adapter body axes into the ecliptic-parallel scene frame, Hamilton products, active rotations.
- **Local rendering:** floating origin following each spacecraft, axes parallel to the ecliptic frame. Scene +Z is ecliptic north, not celestial north and not the shield normal; the star dome carries the equatorial-to-ecliptic tilt explicitly.
- **Catalogs:** right ascension and declination are J2000 equatorial and convert through the obliquity knob (`OBLIQUITY_J2000_DEG`, IAU 2006 value 84381.406 arcseconds).

A future many-body integrator should move to solar-system barycentric coordinates with ephemeris-consistent gravitational parameters; that is a documented upgrade, not a silent change, because the frame identity of every artifact is recorded in its sidecar. Store quaternion convention, units, frame identifiers, epoch, provenance, and maneuver events beside every state stream. OpenUSD Euler attributes and `physics:angularVelocity` use degrees while dynamics code uses radians; convert explicitly.

### 4.2 Where Trajectories Come From

- **JWST on disk:** `/data/shared/raw/jwst_ephemeris/` holds sun-centered and earth-centered vector CSVs on one 6-hour TDB grid spanning 2022-01-01 to 2026-12-31, pinned with sha256, source URL, and retrieved-at in `/data/shared/raw/manifest.csv` (target id `-170`, source `JWST_merged`).
- **Roman and Moon fetched:** `dtlib.flightstate.fetch_horizons_vectors` queries the Horizons API (`format=text`, `EPHEM_TYPE=VECTORS`, `VEC_TABLE=3`, `OUT_UNITS=AU-D`, `REF_PLANE=ECLIPTIC`, `VEC_CORR=NONE`, `CSV_FORMAT=YES`), stores the raw response and parsed CSV in the attempt raw cache, and appends URL, retrieved-at, sha256, and row count to the run manifest. Roman resolves as spacecraft `-211`, source `RST_merged`. A cache hit prints path, retrieved-at, and age; an unreachable service blocks the product with the transport error instead of substituting invented states. [Horizons interface parameters](https://ssd-api.jpl.nasa.gov/doc/horizons.api)
- **Geometric states only.** `VEC_CORR=NONE` keeps the states Newtonian-consistent. Apparent optical corrections (light time, aberration) apply to observed directions, never to the coordinates fed into force evaluation.
- **SPICE upgrade path:** NAIF publishes `jwst_rec.bsp` and `jwst_pred.bsp`. SpiceyPy is not installed in any pinned environment on this workstation, so adopting SPICE means pinning the dependency in `environment/`, recording the decision in `decisions.md`, downloading kernels with a manifest, and reading coverage from the files rather than filenames. Until then the Horizons path is the implemented boundary. [JWST trajectory files](https://naif.jpl.nasa.gov/pub/naif/JWST/kernels/spk/aareadme.txt)

Public orbital data do not include public high-rate attitude, wheel telemetry, or calibrated mass properties; behavior built without them is labeled as modeled, exactly as the attitude sidecar field `constructed target-constrained adapter frame, not recovered mission telemetry` does. Interpolate position with velocity using a validated interpolant, interpolate quaternions on the unit sphere, and split interpolation at maneuvers.

### 4.3 Floating Origin

Keep astronomical coordinates out of PhysX and render geometry. A 32-bit float near one astronomical unit has spacing of roughly 16 kilometers. The astronomical unit is exactly 149,597,870,700 m. With reference origin `r_O(t)`,

\[
p_{local}=R_{LI}(r-r_O),\qquad
v_{local}=R_{LI}(v-v_O),
\]

subtracting in double precision before any conversion to single precision. The implemented stages set the origin on each spacecraft, so its state translate stays zero and the environment directions carry the motion. The two observatories were 541,355 km apart at the epoch state recorded in the run evidence, so they can never share one meter-precision region: each has its own stage, and the overview views live in double-precision plots. When an active physics origin shifts, update every body, joint anchor, camera, and cached state together; discrete rebasing is a coordinate translation, not an impulse.

### 4.4 Rotating-Frame Construction

Given sun-centered Earth position and velocity,

\[
e_x=\frac{r_E}{\|r_E\|},\quad
e_z=\frac{r_E\times v_E}{\|r_E\times v_E\|},\quad
e_y=e_z\times e_x,
\]

with `R_IR=[e_x\ e_y\ e_z]`, the L2 marker at `r_E(1+d_{L2}/\|r_E\|)`, and the plotted track `p_R=R_{IR}^T(r_{SC}-r_{L2})`. This is `dtlib.flightstate.l2_marker_track`, and the earth-from-sun state it needs is derived exactly as the difference of the two spacecraft-centered tables. Positions-only plotting needs no fictitious forces; integrating dynamics in a rotating frame does:

\[
v_R=R_{IR}^{T}(v-v_O)-\Omega_R\times p_R.
\]

## 5. Translational Physics & Microgravity

### 5.1 Baseline Force Model

For predictive mode, in a barycentric inertial frame with body positions `r_j(t)` and gravitational parameters `mu_j=GM_j`:

\[
\ddot r=\sum_j\mu_j\frac{r_j-r}{\|r_j-r\|^3}
+a_{SRP}+a_{thr}+a_{thermal}+a_{other}.
\]

Include Sun, Earth, and Moon first; add planets and relativistic corrections per the measured error budget; use gravitational parameters consistent with the chosen ephemeris; never count Earth, Moon, and their barycenter together. In heliocentric relative coordinates the indirect terms are mandatory:

\[
\ddot r=-\mu_\odot\frac{r}{\|r\|^3}
+\sum_{j\ne\odot}\mu_j\left[
\frac{r_j-r}{\|r_j-r\|^3}-\frac{r_j}{\|r_j\|^3}
\right]+a_{nongrav}.
\]

The leading solar relativistic correction for a test particle is

\[
a_{1PN}=\frac{\mu_\odot}{c^2r^3}
\left[\left(\frac{4\mu_\odot}{r}-v^2\right)r
+4(r\cdot v)v\right],
\]

a limited first post-Newtonian term, not the full relativistic many-body model; use a validated astrodynamics library when the accuracy budget demands it.

### 5.2 Microgravity Means Free Fall

Near L2 the solar gravitational acceleration is approximately `5.8e-3 m/s^2` and Earth's contribution approximately `1.8e-4 m/s^2`; gravity has not vanished. A freely falling spacecraft and nearby freely falling objects share nearly the same acceleration, so relative motion has almost no apparent weight. The implemented physics scenes therefore set uniform gravity magnitude to zero and record the rationale on the prim; residual relative accelerations are explicit models, not scene gravity. Setting the magnitude to zero is the reliable operation; a zero direction vector is not, because implementations can substitute the stage up axis. [OpenUSD physics-scene schema](https://openusd.org/release/api/class_usd_physics_scene.html)

For a nonrotating local origin with axes parallel to the inertial frame,

\[
\ddot p_{local}=a(r_O+p_{local},t)-\ddot r_O,
\]

and if the origin follows a gravity-only reference trajectory,

\[
\ddot p_{local}=g(r_O+p_{local})-g(r_O)+a_{nongrav}.
\]

An origin following the actual spacecraft subtracts its full acceleration including thrust and radiation pressure, so a released object with a different area-to-mass ratio drifts relative to it. A rotating origin additionally needs Coriolis, centrifugal, and Euler terms:

\[
a_{rot}=R^T(a-\ddot r_O)
-2\Omega\times v_{rot}
-\dot\Omega\times p_{rot}
-\Omega\times(\Omega\times p_{rot}).
\]

The linear gravity gradient for meter-scale dynamics is

\[
\Delta g\simeq G_g p,\qquad
G_g=\sum_j\frac{\mu_j}{d_j^3}\left(3u_ju_j^T-I_3\right),
\]

with tidal differential acceleration across a 20-meter observatory near L2 of order `1e-12` to `1e-11 m/s^2`. Float-based local physics cannot resolve that usefully; keep precision residuals in the external state service. An ideal accelerometer measures specific force, not the solar gravity it free-falls in; model lever arm, rotation, bias, and noise for a real sensor.

### 5.3 Solar Radiation Pressure

Photons carry momentum, creating force and torque, especially on Webb's shield. With `s` the unit vector from spacecraft toward the Sun, `k=-s` the photon direction, and distance `d`:

\[
S(d)=S_0\left(\frac{AU}{d}\right)^2,\quad
P(d)=\frac{S(d)}{c},\quad
S_0\approx1361\ \mathrm{W/m^2},
\]

so `P` is approximately `4.54e-6 N/m^2` at 1 AU. The coarse effective-area acceleration is

\[
a_{SRP}=\nu P(d) C_R\frac{A_{proj}}{m}k,
\]

of order `2e-7 m/s^2` for a large-shield observatory, using illustrative rather than calibrated parameters. The physically better faceted model, for outward normal `n_i`, facet area `A_i`, incidence `c_i=max(0,n_i\cdot s)`, specular `rho_s`, diffuse `rho_d`:

\[
F_i=-\nu_i P A_i c_i
\left[(1-\rho_{s,i})s+
2\left(\rho_{s,i}c_i+\frac{\rho_{d,i}}{3}\right)n_i\right],
\qquad
\tau_{SRP}=\sum_i(r_{CP,i}-r_{COM})\times F_i.
\]

It assumes opaque flat facets with Lambertian diffuse reflection and excludes thermal reradiation; compute visibility `nu_i` from occultation and self-shadowing; a renderer's visible metallic shader is not a calibrated radiation-pressure material. A normal-incidence absorber receives `PA`, a perfect mirror `2PA`; those are the implemented unit checks for any future SRP effector. Basilisk's faceted model is a suitable reference implementation. [Basilisk faceted radiation-pressure model](https://hanspeterschaub.info/basilisk/Documentation/simulation/dynamics/facetSRPDynamicEffector/facetSRPDynamicEffector.html)

### 5.4 Maneuvers And Propellant

An instantaneous maneuver updates velocity by `Delta v` with continuous position. A finite burn uses

\[
F_{thr}=\sum_k T_k\hat d_k,\quad
\tau_{thr}=\sum_k(r_k-r_{COM})\times T_k\hat d_k,\quad
\dot m=-\sum_k\frac{T_k}{I_{sp,k}g_0},
\]

where `g_0=9.80665 m/s^2` is the standard conversion constant, not local gravity. Model rise and fall time, minimum impulse, alignment error, and propellant-dependent inertia when relevant; distinguish trajectory station keeping from wheel momentum unloading; replay real events from records and use an explicit feedback law only for labeled hypothetical studies.

## 6. Orientation, Pointing & Attitude Dynamics

### 6.1 What The Sunshield Constraint Really Means

The Sun, Earth, and Moon must stay on the protected side of Webb's shield within the permitted geometry while the boresight tracks science targets. The shield normal is not constrained to point exactly at the Sun at every instant; that would conflict with target pointing. Roman has different baffle, array, and radiator geometry and gets its own constraint set, never a copy of Webb's.

Both missions define V-coordinate systems with +V1 along the boresight; JWST's +V3 points away from the sunshield, and Roman's documented origins are optical, not mass-centered. Because our meshes' body-axis directions are unverified, the implemented stages use an explicitly named adapter frame and record the mission-frame calibration as open work. [JWST coordinate system](https://jwst-docs.stsci.edu/jwst-observatory-hardware/jwst-target-observability-and-observatory-coordinate-system), [Roman coordinate systems](https://roman-docs.stsci.edu/data-handbook/wfi-data-levels-and-products/coordinate-systems)

For any telescope, with spacecraft-to-sun unit vector `s_I` and desired target direction `t_I`, solar elongation is `\epsilon=\cos^{-1}(s_I\cdot t_I)`; attitude selection must satisfy elongation, roll, avoidance, power, and thermal constraints along the whole slew path, not only at endpoints.

### 6.2 The Implemented Attitude Construction

The adapter body frame puts +Z on the boresight and +X on the sunward transverse direction:

\[
z_I=t_I,\quad
x_I=\frac{s_I-(s_I\cdot t_I)t_I}{\|s_I-(s_I\cdot t_I)t_I\|},\quad
y_I=z_I\times x_I,\qquad
R_{IB}=[x_I\ y_I\ z_I],
\]

with roll `psi` applied about the boresight. This is `dtlib.flightstate.target_frame`, unit-tested for orthonormality, sunward-side selection, roll angle, and the parallel-sun singularity guard. The scalar-first quaternion conversion is verified against `Gf` so no component ordering is ever guessed. The default target is the north ecliptic pole, which keeps elongation near 90 degrees for both craft all year; the run scores every replay sample against the documented elongation windows and publishes the series with its sidecar. When tracking an inertially fixed star, the boresight stays nearly inertially fixed; the spacecraft does not rotate once per halo loop.

### 6.3 Rigid-Body Rotation, Wheels & Flexibility

These are the predictive-mode equations for the next milestone, unchanged physics with ownership rules. For body inertia `I` and wheel momentum `h_w` in body coordinates:

\[
I\dot\omega=\tau_{ext}-\dot h_w-\omega\times(I\omega+h_w).
\]

Wheels exchange momentum internally; unloading requires external torque. With wheel axes `G`, axial inertias `D`, and relative rates `Omega_w`, `h_w=GD\Omega_w` and

\[
D\dot\Omega_w=u-DG^T\dot\omega,\qquad
(I-GDG^T)\dot\omega=\tau_{ext}-Gu-\omega\times(I\omega+GD\Omega_w).
\]

Never add wheel motor torque again as an external torque. Without wheels,

\[
I\dot\omega=\tau-\omega\times(I\omega),\qquad
\dot q_{IB}=\tfrac12 q_{IB}\otimes(0,\omega_B),
\]

normalizing the quaternion and preserving sign continuity. The leading gravity-gradient torque is

\[
\tau_{gg}=\sum_j\frac{3\mu_j}{d_j^3}\left[u_{j,B}\times(Iu_{j,B})\right];
\]

if gradient forces are already resolved across component masses, do not apply the aggregate expression again. JWST combines wheels with a fine-steering mirror; STScI documents a 64-millisecond fine-guidance interval and roughly one milliarcsecond per-axis guide stability, which is `4.848e-9` radians, far below render resolution, so sub-pixel jitter belongs in the optical state. Flexible structure enters through modal coordinates `M_f\ddot\eta+C_f\dot\eta+K_f\eta=Q_f(t)` with a calibrated reduced model; a generic cloth simulation cannot establish shield thermal shape or optical stability. Basilisk's coupled hub-and-effector dynamics is a candidate backend. [JWST attitude control](https://jwst-docs.stsci.edu/jwst-observatory-hardware/jwst-attitude-control-subsystem), [JWST fine-guide stability](https://jwst-docs.stsci.edu/jwst-observatory-characteristics/jwst-pointing-performance/jwst-fine-guide-stability), [Basilisk spacecraft dynamics](https://hanspeterschaub.info/basilisk/Documentation/simulation/dynamics/spacecraft/spacecraft.html)

## 7. Sun, Stars, Earth & Moon

### 7.1 The Sun In OpenUSD

A `UsdLux.DistantLight` emits along its local -Z, so the implemented stages rotate local +Z onto the spacecraft-to-sun vector; the translation of a distant light positions nothing. The `angle` attribute is the angular diameter in degrees,

\[
\theta_\odot=2\arcsin(R_\odot/d),
\]

authored per sample from the ephemeris distance so penumbrae stay physical. The photometric intensity composes from the published calibrated layer and is scaled by the inverse-square distance per sample, with the irradiance `S_0(AU/d)^2` carried as its own attribute; radiometric and rendering units stay separate quantities, and changing a light intensity neither exerts radiation pressure nor heats PhysX bodies. Verify shield and baffle protection with ray visibility from the finite sun disk, using disks plus margins rather than center-to-center angles. [OpenUSD distant-light specification](https://openusd.org/release/api/class_usd_lux_distant_light.html)

### 7.2 Stars In An Inertial Frame

The star dome is the published 16k star map in J2000 equatorial coordinates. A catalog direction with right ascension `alpha` and declination `delta` is

\[
u_{eq}=(\cos\delta\cos\alpha,\ \cos\delta\sin\alpha,\ \sin\delta),
\]

and the scene works in the ecliptic frame, so the implemented dome orient is the equatorial-to-ecliptic obliquity rotation composed with the measured azimuthal offset: `stardome_alignment_v1` identified the rendered stars against an all-sky Gaia cut by triangle voting and measured a pure half-turn spin, pole tilt at the milli-degree level, with twenty-nine of thirty blobs matching at a few arcseconds median, so `DT_STARDOME_RA_OFFSET_DEG` defaults to that measured value and the calibration state is written on the prim. The dome holds zero time samples and is never parented to the spacecraft or camera: the sky stays inertially fixed while the telescope rotates, which the composition audit verifies. The dome contributes no illumination because the map has no absolute radiometric scale.

For precision stars, use catalog epoch, proper motion, parallax, and observer velocity; Gaia DR3 astrometry is referenced to epoch J2016.0 and its `pmra` includes the cosine-of-declination factor. First-order annual aberration is about 20 arcseconds at Earth's orbital speed,

\[
u_{app}\simeq\operatorname{normalize}\left[
u+\frac{v_{obs}}{c}-u\left(u\cdot\frac{v_{obs}}{c}\right)\right],
\]

large against telescope pointing but far below the star-map's display resolution; apply it in the optical model through established astrometry routines (SOFA, Astropy, both pinned in the `jwst-astro` environment) and never twice. There is no atmospheric twinkling in space, and a fixed exposure chosen for sunlit hardware genuinely blacks out the stars; a simultaneously bright telescope and dense starfield is a labeled display choice, not physics. [Gaia catalog documentation](https://gea.esac.esa.int/archive/documentation/GDR3/index.html), [SOFA software](https://www.iausofa.org/current-software)

### 7.3 Earth And Moon

Both bodies come from the same epoch service: Earth directions from the earth-centered spacecraft table negated, the Moon from geocentric vectors differenced against the spacecraft's geocentric state. The implemented proxies are angularly exact, authored at a declared display distance with radius scaled so `\rho/D=R/d` exactly, true distance and angular diameter riding as attributes, and phases following automatically from the shared sun light. Near L2, Earth stays broadly sunward but never superimposed on the Sun; operational trajectories avoid deep eclipses, and occultation tests compare projected disks rather than hard-coding permanent illumination.

### 7.4 Cameras

An OpenUSD camera looks along local -Z with +Y up, which differs from the adapter boresight +Z; author fixed instrument-to-body transforms instead of negating quaternion components until an image looks right. Keep inspection cameras, star trackers, and science instruments separate; a pinhole render camera verifies pointing and occlusion but is not the wave-optical imaging model. [OpenUSD camera convention](https://openusd.org/release/api/class_usd_geom_camera.html)

## 8. Thermal, Vacuum, Radiation & Optics

### 8.1 Thermal Network

Vacuum removes convection, not conduction or radiation. Use a network:

\[
C_i\dot T_i=Q_{solar,i}+Q_{internal,i}
+\sum_jK_{ij}(T_j-T_i)+Q_{rad,in,i}
-\epsilon_i\sigma A_iT_i^4,
\]

with view factors and a radiosity treatment for reflective surfaces, separate solar absorptivity and infrared emissivity, and the single-surface equilibrium

\[
T_{eq}\simeq\left(\frac{\alpha S A_{proj}+Q_{internal}}
{\epsilon\sigma A_{emit}}\right)^{1/4}
\]

only as a sanity check. Webb's shield needs per-layer faces, radiative exchange, conduction, and instrument cooling; Roman needs its own radiator model; deep space is not an assigned temperature. Thermal expansion couples into pointing through `\Delta L\simeq\alpha_L L\Delta T`, and anisotropic emission produces recoil `2Q/(3c)` for an ideal Lambertian panel; keep internal exchanges from double-counting as external momentum.

### 8.2 Environmental Disturbances

- **Residual gas and outgassing:** transient recoil and contamination where parameters exist; drag is negligible at operational L2 and evaluated separately for Earth departure.
- **Solar wind and charging:** particle and charging models only for electrostatic questions; solar wind is not photon pressure; L2 does not justify an Earth-surface magnetic field.
- **Energetic particles:** detector events, dose, and electronics effects through a transport tool such as Geant4 with declared spectra and shielding; a random impulse process is not radiation damage. [Geant4 documentation](https://geant4.web.cern.ch/docs/)
- **Micrometeoroids:** an event model with flux, speed, direction, mass, and location; perfect absorption gives `\Delta p=m_p v_{rel}`; PhysX collision response does not simulate hypervelocity damage.
- **Jitter:** wheel imbalance, mechanisms, cryocoolers, and flexible modes through measured or justified spectral densities, never decorative shaking.

Store disturbance parameters and seeds so synthetic experiments reproduce.

### 8.3 Scientific Optical Images

Geometric ray tracing gives occlusion, reflection, and external views; science images need diffraction, wavefront error, wavelength dependence, detector sampling, and exposure integration. The diffraction scale is `\theta\simeq1.22\lambda/D`, and the monochromatic point-spread function of pupil `P` with wavefront error `W` is

\[
PSF\propto\left|\mathcal F\left\{P(x,y)
e^{i2\pi W(x,y)/\lambda}\right\}\right|^2.
\]

Use STPSF for supported JWST and Roman configurations and GalSim's Roman module for survey images; treat coronagraphy as its own wave-optical system. Expected photoelectrons for flux density `F_lambda`, area `A`, throughput `T`, quantum efficiency `QE`, and exposure `t_exp`:

\[
N_e=t_{exp}A\int F_\lambda(\lambda)T(\lambda)QE(\lambda)\frac{\lambda}{hc}\,d\lambda,
\qquad
SNR\simeq\frac{N_s}{\sqrt{N_s+N_b+N_d+\sigma_{read}^2}}.
\]

Astrophysics supplies the source scene; cosmological expansion is not a force on the spacecraft. [STPSF documentation](https://stpsf.readthedocs.io/en/stable/), [GalSim Roman module](https://galsim-developers.github.io/GalSim/_build/html/roman.html)

## 9. Building It In Isaac Sim On This Workstation

### 9.1 Installed Baseline

- **Isaac Sim 6.0.1:** the pinned container `/data/shared/containers/isaac-sim-6.0.1.sqsh` runs render and simulation steps under Slurm with Enroot and pyxis through `dtlib.container.run_step`; a native install sits at `/data/shared/env/isaac-sim` and Isaac Lab 3.0.0-beta2 at `/data/shared/env/IsaacLab-3.0.0-beta2`.
- **Python environments:** `jwst-dt` is the notebook kernel (usd-core 26.5, numpy, pandas, pyarrow, matplotlib, requests); `jwst-astro` carries astropy 8.0.0, astroquery 0.4.11, jplephem 2.24, and pyerfa for astrometry work; SpiceyPy is not installed anywhere, which is why the ephemeris boundary is the Horizons API until a pinned SPICE decision is taken.
- **GPU scheduling:** members request slices with `--gres=shard:user:N`; `/data/shared/gpu-shard.env` defines 32 slices of 2930 MiB on the shared card with a guaranteed floor of 4 per job and an elastic burst above it. The render stages assert their measured 11,602 MiB requirement and block with the deficit rather than shrinking.
- **Record the versions you ran.** Every run directory stores the resolved configuration, and the container image identity enters the render cache key, so a re-imported image invalidates stale renders. [Isaac Sim release notes](https://docs.isaacsim.omniverse.nvidia.com/latest/overview/release_notes.html)

### 9.2 One Owner Per Motion

- **Replay (implemented):** spacecraft pose from the ephemeris and constructed attitude as plain double-precision transforms with time samples; PhysX optional; nothing else writes the pose.
- **Full external dynamics:** an external integrator owns translation and attitude; PhysX handles local mechanisms through an explicit coupling interface.
- **PhysX attitude experiment:** external trajectory, PhysX rigid body integrating calibrated inertia and explicit torques in a nonrotating local frame.
- **Deployment and mechanism study:** external center-of-mass reference with a free-base articulation for momentum-true mechanism reaction; prescribed kinematic contact does not conserve momentum.

This separation makes error attribution possible: start with replay, add coupled dynamics only after transforms and timing validate.

### 9.3 The Flight Stage Recipe

The implemented builder (`dtlib.flightstate.author_flight_stage`) does, in order: create the stage with meters and Z-up; sublayer the craft's published environment layer; declare the time-code range and display rate with the TDB mapping in stage attributes; author the zero-gravity physics scene with its rationale; override the sun with per-sample orientation, angular diameter, intensity, and irradiance; tilt the star dome once; author the angularly exact body proxies; define the spacecraft state with the floating-origin convention and time-sampled attitude; reference the published scene package under `GeometryAlignment/Asset`; deactivate the package's own environment and physics scene; recompute the untransformed bound and author the provisional alignment with its provenance attributes. The composed result is audited, not assumed: exactly one active distant light, one dome, one physics scene, boresight and sun direction recomputed from the authored quaternions, and zero dome time samples.

Each craft ships as two artifacts: the replay stage spanning the window and an epoch companion stage carrying exactly one sample. USD value resolution puts time samples above defaults at any numeric time code, and the capture path renders at numeric time, so a render of the replay stage shows the window start rather than the configured epoch; the first flight render measured exactly that inversion before the companion stage existed, and the run evidence retains it. Renders and default-time consumers use the companion; timeline playback uses the replay stage.

### 9.4 Renders, Timing & Determinism

Renders run through the same capture path as the release pipeline: `dtlib.renderstage.capture` launches `programs.capture_suite` in the Isaac Sim container as a job step inside the current allocation, with a declared exposure contract, HdrColor readback whose camera response constant was measured by the light-response probe, an identity-keyed cache, and NVTX range statistics. The evidence captures use one fixed exposure for both views so their scene-referred luminances compare.

Stage `timeCodesPerSecond`, physics steps per second, and render rate are different settings; the replay stages carry a display rate knob and map time codes to TDB in attributes, so time acceleration changes which epochs display and never enlarges an integration step. For future closed-loop physics, follow the scheduler order: select the epoch, evaluate ephemerides and loads, advance each state once with its owner, combine through the declared coupling, convert to local render coordinates, sample sensors at their exposure times, then persist state and images with matching timestamps. Apply newly computed loads through a before-physics interface verified against the installed build rather than an assumed event name. PhysX does not promise bitwise identity across hardware or builds; compare runs with numerical tolerances. [Isaac Sim timing fundamentals](https://docs.isaacsim.omniverse.nvidia.com/latest/physics/simulation_fundamentals.html), [PhysX determinism scope](https://nvidia-omniverse.github.io/PhysX/physx/5.4.1/docs/API.html#determinism)

## 10. The Implemented First Milestone

The `flight_epoch_replay` experiment is the guide's first concrete milestone, run under the lighting epochs study.

- **Re-run it:** allocate with `python tools/allocate_attempt.py --study lighting_epochs --experiment flight_epoch_replay`, then `DT_ATTEMPT_ROOT=<root> sbatch sbatch/run_flight_epoch_replay.sbatch` from the personal clone. The runner refuses a device-less full run, monitors on a stall window with printed liveness evidence, and exports the executed notebook into the attempt root on green so the clone carries no run payloads.
- **Keep Roman current:** the merged Roman arc grows as Horizons extends its prediction, so periodically raise `DT_ROMAN_FETCH_STOP_TDB` past the probed coverage end and re-run; the ephemeris cache and render cache make a refresh a matter of minutes, and a materially longer arc warrants republishing the flight-stage asset as a new version rather than overwriting it.
- **What it measures:** row identity of the merged ephemeris parquet; per-axis agreement of the parquet sun direction with an independent recomputation from raw rows; elongation-window compliance and boresight round trip of the constructed attitude; single-sun, single-dome, single-physics composition with the asset's own copies deactivated; inertial dome tilt with zero time samples; the rotating-frame loop against the documented JWST amplitude ranges; and the sunward-versus-anti-sun luminance ratio under one fixed exposure.
- **Where the proof lives:** the attempt root under `/data/scratch2/<account>/digital_twin/executions/` (attempts allocated before 2026-10-30 stay under `/data/scratch/<account>/digital_twin/executions/`) holds `attempt.json`, the run directories with `reports/acceptance.json`, `reports/run_summary.json`, figures with sidecars, the flight stages and `flight_state_<craft>.json` sidecars under `usd/`, the raw fetch cache with its manifest, and the interface tree the publish step verifies byte for byte.
- **Its knobs:** epoch, window, stride, target pointing, roll, elongation windows, Horizons endpoints and fetch windows, obliquity, proxy geometry, render contract, and every tolerance live in `config/experiments/flight_epoch_replay.yaml`, all overridable with `DT_<NAME>` variables.

The stage sidecars label the attitude as constructed, the alignment with its calibration provenance, and Roman's arc as the merged reconstructed and predicted transfer, so nothing in the artifact claims more than the data supports.

The physics roadmap behind the milestone is implemented as six further experiments, each with its own protocol, attempt evidence, and acceptance sheet: `mission_frames_v1` calibrates body frames, mass properties, and the shield-shading certificate from the labeled geometry; `stardome_alignment_v1` measures the star map's orientation against Gaia; `microgravity_experiments_v1` proves free fall, impulse-free rebase, and analytic residual acceleration inside PhysX; `force_attitude_dynamics_v1` propagates a held-out Horizons arc with and without radiation pressure, evaluates faceted pressure on the labeled meshes, gates PhysX against the calibrated inertia, and slews on a wheel array inside the elongation window; `thermal_optics_v1` closes the vented shield stack's energy budget inside the documented temperature bands and gates instrument point-spread and detector-noise products; and `deployment_mechanisms_v1` plus `flight_clip_export_v1` cover free-base articulation, disturbance models, mounted cameras, and time-sampled clip export. The published `flight_stages_v2` asset carries the calibrated frames, the measured star alignment, and the mounted cameras.

## 11. PhysX Integration

PhysX enters after replay validates, in the ownership modes of section 9.2.

- **Dynamic body configuration:** one rigid-body root for a rigid observatory with the explicit mass schema (mass, center of mass, diagonalized inertia with a right-handed principal-axis quaternion satisfying the principal-moment inequalities), zero linear and angular damping, sleep and stabilization thresholds zeroed, and gyroscopic forces enabled for asymmetric free rotation. Use explicit mass properties, never density inferred from decorative meshes; the mass citation and budget already live in the published physics layer and `config/targets/<target>/mass_budget.yaml`. [OpenUSD mass schema](https://openusd.org/release/api/class_usd_physics_mass_a_p_i.html), [PhysX gyroscopic dynamics](https://nvidia-omniverse.github.io/PhysX/physx/5.4.1/docs/RigidBodyDynamics.html#gyroscopic-forces)
- **Forces and torques:** apply loads each physics step in a declared frame through the force interface; force applies at the center of mass, so off-center loads contribute to the torque sum; never multiply a force by the timestep into an impulse. [Omniverse applied force and torque](https://docs.omniverse.nvidia.com/kit/docs/omni_physics/latest/dev_guide/rigid_bodies_articulations/rigid_bodies.html#apply-force-to-a-rigid-body)
- **Kinematic versus dynamic:** replay contact geometry uses a kinematic body; plain transform replay needs no rigid-body schema at all, which is what the implemented stages use. Momentum-sensitive deployment tests need a free dynamic base, physically located joints, actuator limits, and collision proxies; solver iterations address constraint error while timestep addresses temporal error, and they are separate controls.
- **Acceptance physics:** a constant force produces `\Delta v=F\Delta t/m`; a centered force produces no torque; torque-free asymmetric rotation conserves inertial angular momentum and energy to tolerance; wheel acceleration produces the equal-and-opposite bus response. These are the gates before any PhysX result is trusted, per section 13.

## 12. Where Cosmos 3 Fits

NVIDIA's Cosmos repository identifies Cosmos 3 as released, with Super, Nano, and Edge variants, generation and reasoning interfaces, and documented failure modes including motion inconsistency and incorrect three-dimensional structure. Its roles here are appearance variation for perception research, controlled imaging-condition exploration, qualitative review, and experimental surrogates with held-out numerical validation. The numerical trajectory, attitude, sun and star geometry, energy balance, wavefront, and detector counts remain owned by the physical models: a generated video is never calibrated evidence that an orbit, temperature, force, or instrument response is correct. [NVIDIA Cosmos repository](https://github.com/NVIDIA/cosmos), [Cosmos 3 research page](https://research.nvidia.com/labs/cosmos-lab/cosmos3/)

The integration sequence:

1. Run the validated deterministic simulation for a short clip with fixed camera calibration and recorded mission timestamps.
2. Export color, depth, masks, camera pose, spacecraft pose, sun vector, and available edge controls; preserve the originals as the reference set.
3. In a separate pinned environment, select a Cosmos 3 recipe supporting those controls; retain prompt, revision, seed, and preprocessing.
4. Measure geometry, edge, star-centroid, shadow, timing, and camera-motion differences against the reference; reject or relabel clips whose changes invalidate labels.
5. Use accepted variants for the declared perception task only; final science detector images come from the optical pipeline.

Isaac Sim's `CosmosWriter` is a useful export route whose published tutorial targets earlier Cosmos Transfer generations; adapt its exported controls to the current Cosmos 3 cookbooks rather than treating the old configuration as a Cosmos 3 interface, and follow the pinned model-card installation in its own environment rather than Isaac Sim's Python. Keep sound out of exterior vacuum sensor products. [Isaac Sim CosmosWriter tutorial](https://docs.isaacsim.omniverse.nvidia.com/latest/replicator_tutorials/tutorial_replicator_cosmos.html), [Cosmos 3 cookbooks](https://github.com/NVIDIA/cosmos/tree/main/cookbooks/cosmos3)

## 13. Execution Sequence & Acceptance

Each step names its pass condition; a step that cannot run reports blocked with the measured deficit.

### Step 1: Assets Normalized

Use the published rebuilt packages as flight geometry, deactivate their embedded environment and physics under the asset prim, and recompute spacecraft-only bounds live. **Pass:** the composition audit counts exactly one active sun, dome, and physics scene, and the alignment records its provisional provenance. Implemented; measured by `flight_epoch_replay` criterion FLT-04.

### Step 2: Scenario And Error Budget

Declare mission, date range, replay versus prediction, and per-output accuracy targets with data that support them; solver tolerances are not an accuracy claim. Implemented for replay through the protocol's tolerance knobs; predictive budgets remain to be declared with their experiments.

### Step 3: Ephemeris Replay

Load and merge the Horizons states, prove row identity and grid identity, verify sun vectors independently, and plot heliocentric plus rotating-frame views with the documented amplitude bands. **Pass:** criteria FLT-01, FLT-02, FLT-06. Implemented and green in the run evidence.

### Step 4: Attitude And Illumination

Construct the constrained attitude, verify elongation windows and the boresight round trip, orient the sun from the observer-to-sun vector with per-epoch angle and intensity, hold the star dome inertial, and render sunward and anti-sun evidence under one fixed exposure. **Pass:** criteria FLT-03, FLT-05, FLT-07, FLT-08. Implemented; `mission_frames_v1` calibrated the body frames from the labeled geometry with the shield-shading sweep green on both crafts, and the flight stages author the calibrated alignment.

### Step 5: Local Microgravity Experiments

Zero uniform gravity, a force-free body holding its motion, rebasing without impulse, and a known residual acceleration matching the analytical solution. **Pass:** criteria MG-01 through MG-04. Implemented and green through `microgravity_experiments_v1`; the line gates carry a measured single-precision budget, because PhysX quantizes millimetre steps at tens-of-metres coordinates, which is the floating-origin rationale measured rather than asserted.

### Step 6: Forces And Attitude Dynamics

Gravity, faceted radiation pressure, wheels, and slew events, one frame and one solver per load, with the unit gates of section 11. **Pass:** criteria FD-01 through FD-06. Implemented and green through `force_attitude_dynamics_v1`: the held-out thirty-day propagation lands inside its budget, adding the documented cannonball radiation pressure shrinks the residual by roughly a factor of five, the facet model pushes anti-sunward at the documented order, PhysX reproduces the calibrated inertia's analytic responses, and the wheel slew settles with exact momentum exchange inside the elongation window.

### Step 7: Thermal And Optical Coupling

A small thermal network closing its energy budget, a first-order pointing coupling, and instrument point-spread functions with detector statistics. **Pass:** criteria TO-01 through TO-05. Implemented and green through `thermal_optics_v1`: the vented five-layer stack closes its budget to machine precision and lands in the documented hot-side and cold-side bands, the pinned STPSF library reproduces the diffraction scale at unit flux with quadrature jitter broadening, and the GalSim Roman stamp's measured noise variance matches its Poisson and read-noise prediction.

### Step 8: Mechanisms And Environment Events

Free-base articulations conserving momentum in isolated tests, and disturbance spectra or event models with documented distributions. Implemented through `deployment_mechanisms_v1`: a velocity-driven hinge on a floating base, wheel-imbalance spectra with the rate-squared exponent, and seeded micrometeoroid impulse walks; the first run measured that an overstiff drive destabilises the constraint solve, and the stable operating point is the recorded knob default.

### Step 9: Synchronized Datasets

Timestamped state, reference images, depth and masks, optical products, and validation diagnostics, with render rate changes leaving the physical trajectory untouched; Cosmos variants generated from copies and label-validated. Implemented through mounted state-fixed cameras in the flight stages and `flight_clip_export_v1`, which renders time-sampled clips through one persistent Replicator render product with a frame-to-epoch map and a motion gate; the world-model snapshot is cached with its manifest and the variant-generation stage stays defined with its pins to be resolved from the model card.

### Step 10: Reproducible Release

Stages, calibration, source query headers, force parameters, versions, seeds, commands, and test results frozen together, reproducing agreed residuals from a clean clone within physical tolerances. The GitTemu request flow with the sealed attempt records is this step's mechanism.

## 14. Data Still Required

Per spacecraft, the inputs now measured against the ones still labeled estimates:

- **Measured from the scenes and public sources:** body frames, boresights, sunward normals, and camera mounts from `mission_frames_v1`; centre of mass and full inertia from the cited per-mesh masses under the recorded thin-shell approximation; the star map's azimuthal offset from Gaia star identification; the shield-shading certificate across both elongation windows; and the propagation force budget from the held-out Horizons arc.
- **Labeled estimates awaiting better data:** radiation-pressure optical coefficients per facet class, propellant-dependent mass updates, wheel and thruster hardware parameters beyond the study array, thermal capacities, conductances, and view factors beyond the vented-stack estimates, structural modes and damping, and per-instrument wavefront and detector calibrations.

Every estimate is a knob whose note says so, and each subsystem upgrades in place as better data arrive. The replay milestone and the physics roadmap behind it are done: calibrated flight stages with mounted cameras replay the epoch-correct trajectory and constrained attitude over an aligned starfield, the free-fall, force, attitude, thermal, optical, mechanism, and dataset tiers each carry green acceptance evidence in sealed attempt records, and the remaining tier, world-model variant generation, is defined with its cached model artifact and conditioning contract.
