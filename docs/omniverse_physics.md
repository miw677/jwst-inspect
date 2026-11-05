# Physics and implementation guide for JWST and Roman in NVIDIA Omniverse

Prepared 10 September 2026. Scene-specific guidance for `jwst_side_by_side_v1.usda`, `roman_side_by_side_v1.usda`, and their attached sidecars.

## 1. Recommended design

Build a **double-precision astrodynamics and spacecraft-state service connected to an Omniverse scene**. Use Isaac Sim and PhysX for local mechanisms, selected rigid-body experiments, sensors, and rendering. Use a separate optical model for scientific images. Cosmos 3 can generate visual variations and assist scene reasoning after the physical simulation produces its reference data.

The James Webb Space Telescope (JWST) operates near the second Sun–Earth Lagrange point, L2, approximately 1.5 million kilometers beyond Earth in the direction away from the Sun. The Nancy Grace Roman Space Telescope is designed for the same region, on its own trajectory. They do not sit motionless at L2 or follow a conventional circular orbit around Earth. L2 is a location in a rotating gravitational system, with no object or mass at its center.

**Epoch matters:** NASA reports that Roman launched on 30 August 2026 and began an approximately three-month transfer. A simulation dated 10 September 2026 must represent transfer and commissioning. Its operational L2 orbit should be a separately dated, explicitly planned scenario until an appropriate flight ephemeris is available. Do not apply operational observation constraints indiscriminately during deployment or transfer. [NASA Roman launch report](https://www.nasa.gov/news-release/nasas-dark-universe-seeking-nancy-grace-roman-space-telescope-launches/)

Start with three distinct modes:

1. **Mission replay:** Read reference position, velocity, attitude, and events. This is the strongest starting point for reproducing recorded movement.
2. **Predictive simulation:** Integrate forces, torques, actuators, and guidance from an initial state. Compare predictions with independent reference data.
3. **Inspection:** Display assets side by side with optional explanatory lighting and exaggerated motion. Mark these settings in the user interface and exclude them from physical measurements.

An ephemeris is a time-indexed description of an object's position and often velocity. Attitude is its three-dimensional orientation. Position data do not determine attitude, instrument pointing, wheel speeds, or deployment state.

```mermaid
flowchart TD
    D["Ephemerides, telemetry, catalogs"] --> S["Clock and state service"]
    F["Force, torque, thermal models"] --> S
    S --> U["Omniverse scene and sensors"]
    S --> O["Wave optics and detector model"]
    U --> C["Cosmos visual experiments"]
    U --> V["Reference validation"]
    O --> V
    C --> V
```

The arrows show data ownership. Any PhysX feedback must enter the state service through an explicit coupling interface; two solvers must not independently integrate the same degree of freedom.

## 2. Corrections required in the attached scenes

Both attachments are small Open Universal Scene Description (OpenUSD) text layers, not self-contained telescope models. I inspected both layers and both complete JavaScript Object Notation (JSON) sidecars. All six referenced geometry/environment dependencies are unavailable in this workspace. Therefore mesh shape, actual body-axis directions, material properties, existing lights, and composed physics cannot be verified here.

### 2.1 What the wrapper files actually contain

Both stages declare `metersPerUnit = 1`, `upAxis = "Z"`, and `defaultPrim = "World"`. Each locally defines seven prims. A prim is an object or node in an OpenUSD scene.

The common reference paths are:

- `/World/NasaDelivered/Centered/Scene`.
- `/World/RebuiltFromRaw/Centered/Scene`.

The following comparison shows the differences that affect conversion into flight scenes. Bounds and source-axis labels are **reported sidecar metadata**, not measurements recomputed from the missing geometry.

| Property | JWST attachment | Roman attachment |
|---|---|---|
| Comparison branch translations, meters | Y = −12.3866817721 and +12.3866817721 | Y = −7.40714910986 and +7.40714910986 |
| Reported source axes | NASA Z-up; rebuilt Z-up | NASA Y-up; rebuilt Z-up |
| Reported NASA bounds, meters | 28.3627 × 14.7734 × 12.2459 | 12.7000 × 4.8143 × 7.6363 |
| Reported rebuilt bounds, meters | 28.3627 × 14.7734 × 12.0328 | 12.7000 × 4.8143 × 7.6363 |
| Historical composed prim count | 9,288 | 425 |

Apply these corrections:

- Remove comparison offsets from flight-state construction. They separate two versions of one telescope for inspection; they are not spacecraft positions or the separation between JWST and Roman.
- Replace bounding-box centering with a calibrated center-of-mass transform. The `Centered` translations negate the reported bounding-box centers. The center of mass depends on actual mass distribution and propellant state.
- Resolve Roman's axis discrepancy. OpenUSD axis metadata does not automatically rotate referenced geometry. If coordinates truly need Y-up to Z-up conversion, an active +90° rotation about X maps `(x,y,z)` to `(x,−z,y)`. First inspect whether that rotation was already baked into the geometry. Then define the spacecraft body axes independently of visual “up.”
- Keep the two comparison wrappers out of a shared sublayer stack: their identical prim paths would compose onto each other. Reference them into separate comparison namespaces, or build new flight namespaces from the selected source assets.
- Recompute spacecraft-only bounds. Inspection planes, guides, or unrelated geometry may affect aggregate bounds. Do not derive solar-pressure area or inertia from these reported extents.
- Persist any required anonymous session-layer edits in the original authoring environment. The sidecars name anonymous sessions but do not contain their contents.

No light, camera, mass, inertia, physics scene, astronomical epoch, or animation samples are authored directly in these wrappers. Such content may exist in their unavailable dependencies.

### 2.2 Dependencies to package on your workstation

JWST:

```text
/data/shared/raw/jwst_geometry/model_a/nasa-jwst-model-a.usdc
/data/shared/assets/jwst_inspect_scene_v1_1/jwst_inspect_scene_v1_1.usda
/data/shared/assets/jwst_inspect_scene_v1_1/layers/environment_epoch.usda
```

Roman:

```text
/data/shared/raw/roman_geometry/nasa-roman-model-a.usdc
/data/shared/assets/digital_twin/roman_inspect_scene_v0_1/roman_inspect_scene_v0_1.usda
/data/shared/assets/digital_twin/roman_inspect_scene_v0_1/layers/environment_epoch.usda
```

Package their transitive references, textures, materials, and persistent overrides with relative paths or a configured asset resolver. An `environment_epoch.usda` filename does not establish a valid astronomical epoch or correct illumination.

### 2.3 New flight hierarchy

Use these namespaces, with one verified spacecraft-only asset per telescope:

```text
/World/PhysicsScene
/World/Environment/Sun
/World/Environment/Starfield
/World/Environment/Earth
/World/Environment/Moon
/World/Spacecraft/JWST/State/GeometryAlignment/Asset
/World/Spacecraft/JWST/State/Frames/Boresight
/World/Spacecraft/JWST/State/Frames/SunwardReference
/World/Spacecraft/Roman/State/GeometryAlignment/Asset
/World/Spacecraft/Roman/State/Frames/Boresight
/World/Spacecraft/Roman/State/Frames/SunwardReference
```

`State` represents the center of mass (COM) and body orientation. `GeometryAlignment` is a fixed transform from asset coordinates into that body frame. Frame prims describe calibrated directions and instrument mounting transforms. They must not inherit arbitrary inspection offsets.

If an asset point is `p_A`, the body-coordinate point is

\[
p_B=R_{BA}(p_A-c_A),
\]

where `c_A` is the center of mass expressed in asset coordinates and `R_BA` maps asset axes into body axes. Author the corresponding transform once. Validate it using at least two nonparallel physical directions and a measured length.

## 3. What the orbits look like

### 3.1 View from the Sun

Both observatories accompany Earth around the Sun on approximately annual heliocentric trajectories. Near L2 they are farther from the Sun than Earth. Earth's gravity contributes the additional inward acceleration needed to follow the rotating Sun–Earth configuration. A Sun-only circular Kepler orbit at that distance would have the wrong period.

### 3.2 View rotating with Earth around the Sun

Freeze the Sun–Earth line in the display. L2 lies beyond Earth on that line. In this rotating frame, the telescope traces a large three-dimensional loop near L2, moving above and below the ecliptic, the approximate plane of Earth's solar orbit.

A **halo orbit** is a three-dimensional periodic family in the ideal circular restricted three-body problem. A **quasi-halo or Lissajous-like trajectory** can have multiple oscillation frequencies and need not exactly close. Real mission trajectories are perturbed and maneuvered, so a perfect repeating ellipse is only an illustration.

JWST's loop takes approximately six months. Roman's operational design is a quasi-halo trajectory; its exact flight period and amplitudes were not verified for this guide. Their individual phases, amplitudes, and maneuvers differ. Orbit around the Sun and motion relative to L2 are simultaneous descriptions of the same trajectory, using different frames. Use mission ephemerides for exact geometry; do not give L2 an artificial point-mass gravity field. [JWST orbit characteristics](https://jwst-docs.stsci.edu/jwst-observatory-characteristics/jwst-orbit), [Roman mission overview](https://roman-docs.ipac.caltech.edu/roman-proposals-home/cycle-1-call-for-proposals/mission-overview)

The comparison below separates documented JWST operating values from Roman's planned operating configuration.

| Quantity | JWST | Roman |
|---|---|---|
| State on 10 September 2026 | Operating near L2 | Transfer and commissioning |
| L2-loop geometry | Approximately six-month loop; documented distance from L2 about 250,000–832,000 km; vertical extent about ±520,000 km | Separate quasi-halo design; acquire the selected trajectory rather than reuse JWST amplitudes |
| Science solar elongation | 85°–135° | 54°–126° |
| Roll freedom | Varies with elongation, approximately ±3° near 85° to ±7° near 135° | Approximately ±15° about the maximum-power roll orientation |
| Station-keeping cadence | Nominally 42 days, with a 21-day minimum interval in the cited operating description | Planned approximately every 28 days during L2 operations |

Use these as constraint checks and descriptive scales. They are not initial position/velocity vectors, a maneuver timetable, or a complete attitude envelope. Implement the current mission constraint functions and instrument-specific restrictions for the chosen date. The JWST maximum Earth distance cited in its orbit description is approximately 1.8 million kilometers; distance to Earth and distance to L2 are different quantities. [JWST field of regard](https://jwst-docs.stsci.edu/jwst-observatory-characteristics/jwst-target-viewing-constraints/jwst-field-of-regard-for), [JWST roll geometry](https://jwst-docs.stsci.edu/jwst-observatory-hardware/jwst-target-observability-and-observatory-coordinate-system), [Roman observing constraints](https://roman-docs.stsci.edu/roman-instruments/the-wide-field-instrument/observing-with-the-wfi/wfi-quick-reference), [Roman transfer and planned station keeping](https://science.nasa.gov/blogs/roman/2026/08/31/nasas-roman-completes-first-mid-course-correction-burn/)

### 3.3 How to display the actual shape

Provide three synchronized views:

1. A heliocentric overview showing Sun, Earth, and both trajectories over a year.
2. A rotating Sun–Earth view with XY, XZ, and YZ projections around L2, with axes in kilometers and equal scale per projection.
3. A spacecraft-following view at physical meter scale, showing attitude, Sun direction, and celestial background.

Keep overview scale conversion separate from all physics. At true solar-system scale, the spacecraft is visually unresolved. Use labeled glyphs there and switch to the local view for hardware detail.

An idealized educational trajectory can be written

\[
x=x_{L2}+A_x\cos(\omega t),\quad
y=A_y\sin(\omega t),\quad
z=A_z\cos(\omega_z t+\phi).
\]

This expression shows the loop topology only. Arbitrary amplitudes and frequencies do not satisfy the equations of motion. Use a numerically corrected three-body solution for a dynamical demonstration, or flight ephemerides for mission replay.

### 3.4 L2 distance and three-body mechanics

For Sun–Earth separation `a`, the small-mass approximation gives the distance from Earth to L2:

\[
d_{L2}\simeq a\left(\frac{M_E}{3M_\odot}\right)^{1/3}
\approx1.5\times10^9\ \mathrm{m}.
\]

For the circular restricted three-body problem (CR3BP), normalize distance by `a` and time by `1/n`, where

\[
n=\sqrt{\frac{G(M_\odot+M_E)}{a^3}},\qquad
\mu=\frac{M_E}{M_\odot+M_E}.
\]

The rotating barycentric frame places the Sun at `(−μ,0,0)` and Earth at `(1−μ,0,0)`. Define

\[
r_1=\sqrt{(x+\mu)^2+y^2+z^2},\quad
r_2=\sqrt{(x-1+\mu)^2+y^2+z^2},
\]

\[
U=\tfrac12(x^2+y^2)+\frac{1-\mu}{r_1}+\frac{\mu}{r_2}.
\]

The equations are

\[
\ddot x-2\dot y=U_x,\qquad
\ddot y+2\dot x=U_y,\qquad
\ddot z=U_z.
\]

Dots here mean derivatives with respect to normalized time. The terms proportional to velocity are Coriolis terms; the quadratic part of `U` supplies centrifugal terms. The conserved Jacobi quantity for this ideal autonomous model is

\[
C_J=2U-(\dot x^2+\dot y^2+\dot z^2).
\]

L2 and its mission orbit family have unstable directions. Small errors grow without control. Station keeping means occasional trajectory-correction maneuvers, not continuous hovering. A Jacobi conservation test is useful for the ideal model, but it is not a conservation requirement for the real, time-varying, maneuvering spacecraft.

The Jet Propulsion Laboratory (JPL) provides corrected periodic-orbit initial states through its three-body catalog. Its interface supports `sun-earth`, `halo`, and L2; each response includes normalization units and field names. Select a documented solution, integrate it, and verify closure. A catalog orbit is a mathematical reference, not either telescope's flight ephemeris. [JPL three-body orbit interface](https://ssd-api.jpl.nasa.gov/doc/periodic_orbits.html)

## 4. Frames, time, precision, and state data

### 4.1 One explicit convention

Use the following conventions throughout your implementation:

- Dynamics positions and velocities: solar-system barycentric, approximately inertial J2000 axes, 64-bit floating-point meters and meters per second.
- Time: Barycentric Dynamical Time (TDB), represented as elapsed seconds from a declared epoch. Convert Coordinated Universal Time (UTC) through a time library with a leap-second table.
- Attitude: unit quaternion `q_IB = (w,x,y,z)` mapping body vectors into inertial vectors, using Hamilton quaternion multiplication and active rotations.
- Angular velocity: body relative to inertial, expressed in body coordinates, in radians per second.
- Local rendering: translated origin with axes parallel to J2000. Scene +Z is celestial north for this choice, not ecliptic north and not the shield normal.

J2000 is the conventional reference epoch/frame label; Gaia catalogs use the International Celestial Reference System (ICRS). Their practical alignment is adequate for an initial visual twin. Precision astrometry must use a library's exact frame and time transformations, rather than assuming every coordinate labeled “J2000” is identical.

Store the quaternion convention, units, frame identifiers, epoch, provenance, source coverage, and maneuver events alongside every state stream. Preserve scalar-first versus scalar-last ordering at interface boundaries. OpenUSD Euler rotation attributes and `physics:angularVelocity` use degrees, while the recommended external dynamics convention uses radians. Convert explicitly.

### 4.2 Obtain actual trajectories

Use NASA's Navigation and Ancillary Information Facility (NAIF) **SPICE**, the Spacecraft, Planet, Instrument, C-matrix, and Events information system, or JPL Horizons. SPICE separates trajectory kernels from attitude and frame information.

For replay, obtain:

1. Planetary ephemerides resolving Sun, Earth, and Moon separately.
2. A telescope position/velocity kernel or vector table covering the requested dates.
3. A leap-second kernel and any required frame/orientation kernels.
4. Attitude quaternions or a pointing schedule with an explicitly modeled control response.
5. Deployment and maneuver records where those events matter.

SPICE geometric states use correction `NONE`. Returned distances and speeds are kilometers and kilometers per second; multiply both by 1,000 at your boundary. SPICE ephemeris time is seconds past J2000 TDB. Apparent optical directions can use light-time and aberration corrections separately; these are inappropriate as the coordinates fed into Newtonian force evaluation. [NAIF state-query specification](https://naif.jpl.nasa.gov/pub/naif/toolkit_docs/C/cspice/spkezr_c.html)

Horizons vector requests should explicitly record target, center, reference plane, time scale, units, and correction. For barycentric equatorial vectors use `CENTER='500@0'`, `REF_PLANE='FRAME'`, `REF_SYSTEM='ICRF'`, `VEC_CORR='NONE'`, and a declared vector-table format. Verify the returned header and date coverage. JWST is target `-170`; resolve Roman by name in the current service and retain its returned identifier rather than inventing one. Check whether each segment is reconstructed or predicted. [Horizons manual](https://ssd.jpl.nasa.gov/horizons/manual.html), [Horizons interface parameters](https://ssd-api.jpl.nasa.gov/doc/horizons.html)

Public orbital data do not guarantee public high-rate spacecraft attitude, wheel telemetry, or calibrated mass properties. When those inputs are unavailable, label the corresponding behavior as modeled. Interpolate position together with velocity, using a validated Hermite or ephemeris-native interpolant; interpolate quaternions on the unit sphere. Split interpolation at maneuvers and other discontinuities.

For JWST specifically, NAIF publishes `jwst_rec.bsp` for reconstructed trajectory and `jwst_pred.bsp` for predicted trajectory. Its public mission collection contains trajectory information, not a corresponding public attitude-kernel archive. Read coverage from each downloaded file; filenames alone do not establish dates. [JWST trajectory files and descriptions](https://naif.jpl.nasa.gov/pub/naif/JWST/kernels/spk/aareadme.txt), [JWST kernel collection scope](https://naif.jpl.nasa.gov/pub/naif/JWST/kernels/aareadme.txt)

Roman's technical page links Earth-centered J2000 design trajectories for historical launch scenarios, sampled at one-day intervals. These are useful design references when explicitly identified as such. Their existence does not make them reconstructed data for the actual August 2026 launch, and daily samples are insufficient for detailed burn or near-Earth transfer reconstruction. [Roman technical data and example trajectories](https://science.nasa.gov/mission/roman-space-telescope/observatory-technical/)

### 4.3 Floating origin

Keep astronomical coordinates out of PhysX and detailed render geometry. A 32-bit float at a coordinate near 1 astronomical unit has spacing of roughly 16 kilometers. OpenUSD can store double-precision transforms, but that does not make every downstream renderer or physics computation double precision.

An astronomical unit (AU) is exactly 149,597,870,700 meters. Let `r_O(t)` be a selected reference origin. Then

\[
p_{local}=R_{LI}(r-r_O),\qquad
v_{local}=R_{LI}(v-v_O)
\]

for a fixed, nonrotating axis transformation `R_LI`. Subtract in double precision **before** converting local coordinates to single precision.

Use a local origin following each telescope for its close view. The two spacecraft may be hundreds of thousands of kilometers apart; they generally cannot both inhabit one meter-precision PhysX region. Use separate local simulations/views and a common double-precision overview.

When shifting an active physics origin, update every body, joint anchor, camera, and relevant cached state consistently. A continuously accelerating origin requires the fictitious acceleration described below. Discrete rebasing alone is a coordinate translation, not a physical impulse.

### 4.4 Rotating-frame orbit plot

Given inertial Sun and Earth positions and velocities, define

\[
e_x=\frac{r_E-r_\odot}{\|r_E-r_\odot\|},\quad
e_z=\frac{(r_E-r_\odot)\times(v_E-v_\odot)}{\|(r_E-r_\odot)\times(v_E-v_\odot)\|},\quad
e_y=e_z\times e_x.
\]

Let `R_IR = [e_x e_y e_z]`, with these basis vectors as columns. For a visualization, approximate `r_L2 = r_E + d_L2 e_x`; then `p_R = R_IRᵀ(r_SC − r_L2)`. Label that L2 marker as instantaneous/approximate when using this construction. The actual spacecraft track still comes from its ephemeris.

For rotating-frame velocities, include rotation:

\[
v_R=R_{IR}^{T}(v-v_O)-\Omega_R\times p_R.
\]

Positions-only plotting does not require fictitious forces. Integrating dynamics in that rotating frame does.

## 5. Translational physics and microgravity

### 5.1 Baseline force model

In a barycentric inertial frame, with celestial body positions `r_j(t)` and gravitational parameters `μ_j = GM_j`, use

\[
\ddot r=\sum_j\mu_j\frac{r_j-r}{\|r_j-r\|^3}
+a_{SRP}+a_{thr}+a_{thermal}+a_{other}.
\]

Include Sun, Earth, and Moon first. Add major planets, solar relativistic corrections, and other terms according to the measured error budget. Use gravitational parameters consistent with the selected ephemeris. Do not simultaneously count Earth and Moon individually and their combined barycenter as an additional gravitating mass. [JPL astrodynamic parameters](https://ssd.jpl.nasa.gov/astro_par.html)

If using heliocentric relative coordinates `r` and heliocentric perturber positions `r_j`, the correct Newtonian equation contains indirect terms:

\[
\ddot r=-\mu_\odot\frac{r}{\|r\|^3}
+\sum_{j\ne\odot}\mu_j\left[
\frac{r_j-r}{\|r_j-r\|^3}-\frac{r_j}{\|r_j\|^3}
\right]+a_{nongrav}.
\]

Those subtracted terms account for acceleration of the Sun-centered origin. Omitting them changes the problem.

For precision extensions, a common leading solar Schwarzschild correction for a test particle is

\[
a_{1PN}=\frac{\mu_\odot}{c^2r^3}
\left[\left(\frac{4\mu_\odot}{r}-v^2\right)r
+4(r\cdot v)v\right].
\]

Here scalar `r` in denominators means the norm of the heliocentric position vector, and `v²` means squared heliocentric speed. This is a limited heliocentric first post-Newtonian approximation, not the full relativistic many-body model. Use a validated astrodynamics library if your required accuracy warrants it. Adding terms indiscriminately can make an inconsistent force model worse.

### 5.2 Microgravity means free fall

Near L2, solar gravitational acceleration is approximately `5.8 × 10⁻³ m/s²`, and Earth's contribution at 1.5 million kilometers is approximately `1.8 × 10⁻⁴ m/s²`. Gravity remains substantial. A freely falling spacecraft and nearby freely falling objects share nearly the same acceleration, so their relative motion has very little apparent weight.

Use **zero uniform scene gravity** in the local Isaac Sim scene and explicitly supply relative forces when needed. This is a local modeling choice, not a declaration that astronomical gravity vanished.

For a nonrotating local origin with axes parallel to the inertial frame, so `R_LI = I_3`,

\[
\ddot p_{local}=a(r_O+p_{local},t)-\ddot r_O.
\]

If the origin follows a gravity-only reference trajectory,

\[
\ddot p_{local}=g(r_O+p_{local})-g(r_O)+a_{nongrav}.
\]

If the origin follows the actual spacecraft, subtract its actual acceleration, including its thrust and radiation-pressure acceleration. A released object with a different area-to-mass ratio will then drift relative to it. An origin that rotates additionally requires Coriolis, centrifugal, and Euler terms:

\[
a_{rot}=R^T(a-\ddot r_O)
-2\Omega\times v_{rot}
-\dot\Omega\times p_{rot}
-\Omega\times(\Omega\times p_{rot}).
\]

For a constant nonidentity local-axis rotation, the general nonrotating form is `p̈_local = R_LI [a(r_O + R_LIᵀ p_local,t) − r̈_O]`. Transform the gravity-gradient tensor into those same axes before using it.

In the rotating-frame expression, `R` maps rotating-frame components into inertial components, and `Ω` is that frame's angular velocity expressed in rotating coordinates. All cross products use rotating-frame coordinates.

For meter-scale dynamics, use the linear gravity gradient when appropriate:

\[
\Delta g\simeq G_g p,\qquad
G_g=\sum_j\frac{\mu_j}{d_j^3}
\left(3u_ju_j^T-I_3\right),
\]

where `u_j` points from the origin toward body `j`, `d_j` is that distance, and `I_3` is the identity matrix. Tidal differential acceleration across a 20-meter observatory near L2 is of order `10⁻¹²` to `10⁻¹¹ m/s²`, depending on geometry. Ordinary float-based local physics may not resolve it usefully; keep precision residuals external.

An ideal accelerometer measures specific force, roughly `f = a − g`, expressed in its own frame. It does not report the full solar gravitational acceleration during free fall. Model lever-arm angular acceleration, rotational acceleration, bias, and noise for an actual inertial sensor.

### 5.3 Solar radiation pressure

Photons carry momentum. This creates both force and torque, especially for Webb's large shield. Let `s` be the unit vector **from spacecraft toward the Sun**, and `k = −s` be photon travel direction. At distance `d`:

\[
S(d)=S_0\left(\frac{AU}{d}\right)^2,\quad
P(d)=\frac{S(d)}{c},\quad
S_0\approx1361\ \mathrm{W/m^2}.
\]

At 1 AU, `P ≈ 4.54 × 10⁻⁶ N/m²`. Use time-dependent irradiance if required. For a coarse effective-area model,

\[
a_{SRP}=\nu P(d) C_R\frac{A_{proj}}{m}k,
\]

where `ν` is the visible fraction of the solar disk, `C_R` is an effective momentum-transfer coefficient, and `A_proj` is projected illuminated area. For `A_proj=200 m²`, `m=6000 kg`, and `C_R=1.5`, the order of magnitude is `2.3 × 10⁻⁷ m/s²`. These are illustrative values, not calibrated Webb parameters.

For a physically better faceted model, use outward face normal `n_i`, full geometric facet area `A_i`, `c_i=max(0,n_i·s)`, specular fraction `ρ_s`, diffuse fraction `ρ_d`, and absorption `α=1−ρ_s−ρ_d`:

\[
F_i=-\nu_i P A_i c_i
\left[(1-\rho_{s,i})s+
2\left(\rho_{s,i}c_i+\frac{\rho_{d,i}}{3}\right)n_i\right].
\]

The formula assumes opaque, flat surfaces and Lambertian diffuse reflection, and excludes thermal reradiation. Compute `ν_i` from external occultation and spacecraft self-shadowing. Express every vector in the same frame. A normal-incidence absorber receives `PA` away from the Sun; a perfect specular reflector receives `2PA`. Sum forces, then

\[
\tau_{SRP}=\sum_i(r_{CP,i}-r_{COM})\times F_i.
\]

Use separate optical properties for each sunshield face and wavelength regime. A renderer's visible metallic shader is not a calibrated radiation-pressure material. Basilisk supplies a documented faceted force/torque model that can serve as a reference implementation. [Basilisk faceted radiation-pressure model](https://hanspeterschaub.info/basilisk/Documentation/simulation/dynamics/facetSRPDynamicEffector/facetSRPDynamicEffector.html)

### 5.4 Maneuvers and propellant

An instantaneous maneuver updates velocity by `Δv`; position remains continuous. A finite burn uses

\[
F_{thr}=\sum_k T_k\hat d_k,\quad
\tau_{thr}=\sum_k(r_k-r_{COM})\times T_k\hat d_k,\quad
\dot m=-\sum_k\frac{T_k}{I_{sp,k}g_0},
\]

where `I_sp` is specific impulse, a measure of propellant efficiency expressed in seconds, and `g_0=9.80665 m/s²` is the standard conversion acceleration. It is not local gravity at L2.

Model thrust rise/fall time, minimum impulse, alignment errors, mass changes, and propellant-dependent inertia when relevant. Distinguish trajectory station keeping from reaction-wheel momentum unloading, even when operations are coordinated. Replay real events from records; use an explicitly designed feedback law for hypothetical control studies.

## 6. Orientation, pointing, and attitude dynamics

### 6.1 What “sunshield faces the Sun” really means

The Sun, Earth, and Moon must stay on the protected side of Webb's shield within the permitted geometry. The optical line of sight points at science targets while the shield prevents direct heating of the cold telescope. The shield normal is **not constrained to point exactly at the Sun at every instant**. Such a constraint would generally conflict with arbitrary target pointing.

Roman has a different baffle, solar-array, radiator, and thermal geometry. Derive its body attitude from its own mission constraints. Do not copy the JWST body-axis map or shield rules onto Roman.

Both mission documents use a telescope V-coordinate system with +V1 along the optical boresight. JWST describes +V3 as pointing away from its sunshield. Roman's V-system is tied to its optical/solar-array geometry, and its documented V origin is at the primary-mirror vertex, not at the center of mass. Its observatory engineering origin is also distinct. Convert these frames explicitly into your adapter frame and mass-centered state. The missing asset geometry prevents assigning verified mission directions to your mesh's local X, Y, and Z here. [JWST coordinate system](https://jwst-docs.stsci.edu/jwst-observatory-hardware/jwst-target-observability-and-observatory-coordinate-system), [Roman coordinate systems](https://roman-docs.stsci.edu/data-handbook/wfi-data-levels-and-products/coordinate-systems)

For any telescope, compute

\[
s_I=\frac{r_\odot-r_{SC}}{\|r_\odot-r_{SC}\|},\qquad
t_I=\text{desired apparent target direction},\qquad
\epsilon=\cos^{-1}(s_I\cdot t_I).
\]

`ε` is solar elongation, the angle between target and Sun as seen from the spacecraft. Attitude selection must satisfy elongation, roll, Earth/Moon avoidance, power, communication, and thermal constraints. Check the entire slew path, not just the endpoints.

### 6.2 A usable generic attitude construction

Define an **adapter body frame**, not an asserted mission-native frame: +Z is the desired boresight; +X is the nominal transverse Sunward direction. Then

\[
z_I=t_I,\quad
x_I=\frac{s_I-(s_I\cdot t_I)t_I}{\|s_I-(s_I\cdot t_I)t_I\|},\quad
y_I=z_I\times x_I,
\]

\[
R_{IB}=[x_I\ y_I\ z_I].
\]

For a roll `ψ` about the target,

\[
x'_I=\cos\psi\,x_I+\sin\psi\,y_I,\quad
y'_I=-\sin\psi\,x_I+\cos\psi\,y_I.
\]

Convert that rotation to `q_IB`, then apply the calibrated fixed asset alignment. Guard the parallel/antiparallel singularity; operational elongation constraints usually exclude it. This construction maximizes alignment of the transverse reference axis with the Sun projection. It does not alone certify shield shading or mission-native position angle.

When tracking an inertially fixed star, the boresight remains nearly inertially fixed during an exposure. The spacecraft does not rotate once per halo period to “follow the orbit.” Slow geometric evolution, commanded roll, slews, and small closed-loop pointing corrections determine orientation.

### 6.3 Rigid-body rotation, wheels, and flexible structures

For constant body inertia `I` and wheel momentum `h_w` expressed in body coordinates,

\[
I\dot\omega=\tau_{ext}-\dot h_w
-\omega\times(I\omega+h_w).
\]

Here `h_w` is wheel momentum relative to the bus and `I` is the locked-system inertia. Its derivative is a body-coordinate derivative. Reaction wheels exchange angular momentum with the bus; they are internal actuators. They do not change total inertial angular momentum by themselves. Momentum unloading requires external torque, typically thrusters.

To connect actual wheel motor torque `u` to this equation, let `G` contain fixed unit wheel axes as columns, `D` contain wheel axial inertias on its diagonal, and `Ω_w` contain relative spin rates. Then `h_w=GDΩ_w`, and ideal wheel equations give

\[
D\dot\Omega_w=u-DG^T\dot\omega,
\]

\[
(I-GDG^T)\dot\omega=\tau_{ext}-Gu
-\omega\times(I\omega+GD\Omega_w).
\]

This formulation includes the axial body-acceleration contribution. If a simplified model treats commanded momentum rate as motor torque, document that approximation. Do not add wheel motor torque again as an external torque.

For a rigid spacecraft without modeled wheels,

\[
I\dot\omega=\tau-\omega\times(I\omega),\qquad
\dot q_{IB}=\tfrac12 q_{IB}\otimes(0,\omega_B).
\]

Normalize the quaternion and preserve sign continuity between samples. For a torque-free asymmetric body, angular velocity need not be constant, although inertial angular momentum is conserved. Validate gyroscopic behavior before using PhysX for this case.

The leading gravity-gradient torque is

\[
\tau_{gg}=\sum_j\frac{3\mu_j}{d_j^3}
\left[u_{j,B}\times(Iu_{j,B})\right].
\]

Add solar-pressure torque, thermal recoil, thruster torque, wheel imbalance, structural disturbances, and instrument mechanisms as needed. A simple attitude controller uses quaternion error and rate feedback, with wheel torque/speed saturation and a realistic slew profile. A proportional-derivative controller is a starting implementation, not a reconstruction of either mission's flight software.

If gravity-gradient forces are already resolved across component masses, their moments already create the gravity-gradient torque. Do not apply the aggregate expression again.

JWST combines reaction wheels with a fine-steering mirror and guide measurements. STScI describes a 64-millisecond fine-guide measurement interval and approximately one milliarcsecond per-axis fixed-target guide stability in representative flight performance. One milliarcsecond is `4.848 × 10⁻⁹` radians. Keep sub-pixel jitter in the scientific optical state even if the rendered scene cannot resolve it. Measured guiding products can support jitter replay. [JWST attitude control](https://jwst-docs.stsci.edu/jwst-observatory-hardware/jwst-attitude-control-subsystem), [JWST fine-guide stability](https://jwst-docs.stsci.edu/jwst-observatory-characteristics/jwst-pointing-performance/jwst-fine-guide-stability)

At high optical fidelity, represent flexible modes rather than making the entire structure perfectly rigid:

\[
M_f\ddot\eta+C_f\dot\eta+K_f\eta=Q_f(t).
\]

Here `η` contains structural modal coordinates. Couple these to wheel disturbances, mirror alignment, and line-of-sight jitter. Use a calibrated finite-element or reduced modal model for Webb's membranes and optical structure. A generic cloth simulation cannot establish sunshield thermal shape or optical stability. Basilisk supports coupled spacecraft hubs and effectors, making it a suitable dynamics backend to evaluate. [Basilisk spacecraft dynamics](https://hanspeterschaub.info/basilisk/Documentation/simulation/dynamics/spacecraft/spacecraft.html)

## 7. Sun, stars, Earth, Moon, and camera orientation

### 7.1 The Sun in OpenUSD

Create a `UsdLux.DistantLight` for local spacecraft illumination. Its rays propagate along its local **−Z** axis. Rotate local −Z into `k=−s`; equivalently, local +Z points toward the Sun. Its translation does not position a physical Sun. The `angle` attribute is angular diameter in degrees. [OpenUSD distant-light specification](https://openusd.org/release/api/class_usd_lux_distant_light.html)

Use

\[
\theta_\odot=2\arcsin(R_\odot/d),
\]

approximately 0.53° near Earth's solar distance, with the actual ephemeris distance determining the value. A zero-angle light gives unnecessarily hard shadows; a large arbitrary angle gives incorrect penumbrae.

Set the source spectrum to a solar approximation for visible rendering, with roughly 5,772 kelvin as a blackbody starting point. For thermal and sensor calculations, use wavelength-dependent irradiance and surface properties. Keep exposure fixed for comparisons and disable automatic exposure changes that obscure physical intensity differences.

**Radiometric and rendering units are separate.** Solar irradiance in watts per square meter does not automatically equal the OpenUSD light `intensity`. Calibrate the installed renderer using known illumination and sensor response, retain the physical irradiance as its own state value, and document the mapping. Changing a light intensity does not automatically exert radiation pressure or heat PhysX bodies.

Use ray visibility from the Sun disk to verify shield and baffle protection. For spacecraft Sun/Earth/Moon avoidance, account for finite disks and engineering margins, not just center-to-center angles.

### 7.2 Orient stars in an inertial frame

Use catalog stars instead of randomly oriented points if sky realism matters. For right ascension `α` and declination `δ`, in radians,

\[
u_I=(\cos\delta\cos\alpha,\ \cos\delta\sin\alpha,\ \sin\delta).
\]

Right ascension is celestial longitude measured around the equator; declination is the angle above or below that equator. Convert right ascension in hours using 15° per hour.

With local axes parallel to J2000, these directions directly orient the background. The sky remains fixed in inertial orientation while the telescope rotates. If the displayed frame rotates with Sun–Earth, rotate all star directions by `R_IRᵀ`. Do not parent the starfield's orientation to the spacecraft or camera.

A sky sphere can follow the camera's **position** to emulate infinite distance, while retaining inertial orientation. Render it as an emission-only background without collision or artificial ambient lighting. A normal dome light can illuminate the hardware; that behavior is unsuitable for a star map intended only as a background.

For precision stars, use catalog epoch, proper motion, parallax, radial velocity where available, and observer velocity. Gaia Data Release 3 supplies astrometry referenced to epoch J2016.0 and photometric data; retain catalog provenance and apply source-quality filters. Gaia's `pmra` includes the cosine-of-declination factor. [Gaia catalog documentation](https://gea.esac.esa.int/archive/documentation/GDR3/index.html)

For finite source distance, propagate the catalog position and subtract the observer's barycentric position before normalization. Negative/noisy measured parallaxes require an appropriate distance inference, not direct inversion. The first-order stellar aberration illustration is

\[
u_{app}\simeq\operatorname{normalize}\left[
u+\frac{v_{obs}}{c}-u\left(u\cdot\frac{v_{obs}}{c}\right)
\right].
\]

Here `v_obs` is the spacecraft's solar-system barycentric velocity. At Earth's orbital speed the effect is about 20 arcseconds, large compared with telescope pointing precision. Use established astrometry routines for production, including gravitational light deflection when needed. Do not apply aberration twice. The International Astronomical Union's Standards of Fundamental Astronomy (SOFA) library and Astropy provide relevant reference tools. [SOFA software](https://www.iausofa.org/current-software), [Astropy space-motion handling](https://docs.astropy.org/en/stable/coordinates/velocities.html)

There is no atmospheric twinkling or atmospheric sky glow at the spacecraft. Stars may disappear in an exposure chosen for brightly sunlit hardware. A simultaneously bright telescope and dense starfield often requires a deliberately adjusted display dynamic range; label that view accordingly. Zodiacal light and diffuse galactic emission matter for science exposures even though a local spacecraft beauty render can use a nearly black background.

### 7.3 Earth and Moon

Compute both bodies from the same epoch service. Their directions are `(r_body − r_SC)/distance`; their angular diameters are `2 asin(radius/distance)`. Near L2, Earth lies broadly on the Sunward side, but the telescope's off-axis loop means Earth and Sun are not permanently superimposed.

For close views, render angularly correct distant proxies or a separate background pass. For overview views, render real ephemeris positions with a declared display scale. Derive lit phases from Sun–body–observer geometry. Test partial and total occultation by comparing projected solar, Earth, and Moon disks. Operational L2 trajectories are designed to avoid problematic eclipses; still evaluate the geometry rather than hard-coding “always illuminated.”

### 7.4 Camera axes

An OpenUSD camera looks along local **−Z**, with +Y as camera up. This differs from the example adapter frame whose boresight is +Z. Author a fixed instrument-to-body camera transform. Do not negate random quaternion components until the image appears correct. [OpenUSD camera convention](https://openusd.org/release/api/class_usd_geom_camera.html)

Maintain separate inspection cameras, star-tracker cameras, and science instruments. A pinhole rendering camera can verify pointing and occlusion; it is not the telescope's wave-optical imaging model.

## 8. Thermal physics, vacuum, radiation, and astrophysics

### 8.1 Thermal radiation and conduction

Vacuum removes convective heat transfer with ambient air. It does not remove conduction through structures or radiation exchange. Use a thermal network:

\[
C_i\dot T_i=Q_{solar,i}+Q_{internal,i}
+\sum_jK_{ij}(T_j-T_i)+Q_{rad,in,i}
-\epsilon_i\sigma A_iT_i^4.
\]

`C_i` is heat capacity in joules per kelvin; `K_ij` is thermal conductance in watts per kelvin; `ε_i` is hemispherical emissivity; and `σ` is the Stefan–Boltzmann constant. `Q_rad,in,i` means absorbed incoming thermal radiation, not raw incident power. Evaluate radiative exchange with view factors and, for reflective surfaces, a radiosity or equivalent radiation solver. Use solar absorptivity separately from thermal infrared emissivity.

For a single isothermal isolated surface with a simplified radiating area,

\[
T_{eq}\simeq\left(\frac{\alpha S A_{proj}+Q_{internal}}
{\epsilon\sigma A_{emit}}\right)^{1/4}.
\]

This is a sanity check, not a multi-layer shield solution. Webb's shield requires separate faces/layers, radiation view factors, structural conduction, and instrument cooling. Roman requires its own radiator and instrument thermal model. Deep space is not a universal assigned spacecraft temperature; temperature follows energy balance and operating state.

Thermal expansion couples back into pointing and optical path:

\[
\Delta L\simeq\alpha_L L\Delta T.
\]

Use temperature-dependent coefficients and structural models for optical precision. Anisotropic thermal radiation also produces recoil: a Lambertian planar emitter radiating power `Q` has ideal recoil magnitude `2Q/(3c)` opposite its outward normal. Account for internal radiative exchanges consistently so they are not counted as net external momentum.

### 8.2 Environmental disturbances

Implement these according to the observable you need:

- **Residual gas, outgassing, and contamination:** Model transient recoil or deposition where supported by parameters. For ordinary operational L2 dynamics, atmospheric drag is negligible. During Earth departure, evaluate the appropriate environment for that phase.
- **Solar wind and plasma:** Use particle/charging models if investigating electrostatic potential, surface charging, or instrument interference. Solar wind is not the same as solar photon pressure. Magnetic conditions can vary; L2 proximity does not justify a constant Earth-surface magnetic field.
- **Energetic particles:** Solar energetic particles and galactic cosmic rays affect detector events, material dose, and electronics. Use a radiation transport tool such as Geant4 with a specified spectrum, geometry, and shielding for dose studies. A simple random impulse process is insufficient for radiation damage.
- **Micrometeoroids:** For an event model, specify flux, speed, direction, particle mass, and impact location. Perfect absorption gives the approximate impulse `Δp = m_p v_rel`; escaping ejecta can change momentum transfer. Damage and optical degradation require separate material/optical modeling. PhysX collision response alone does not simulate hypervelocity impact physics.
- **Jitter:** Wheel imbalance, mechanisms, cryocoolers, thermal changes, and flexible modes produce pointing disturbances. Use measured or justified power spectral densities, not arbitrary visible shaking.

Do not add large decorative drift, drag, or wobble in the physical mode. Store uncertain disturbance parameters and random seeds so synthetic experiments can be reproduced. Geant4's documentation describes its particle-transport scope. [Geant4 documentation](https://geant4.web.cern.ch/docs/)

### 8.3 Scientific optical images

Geometric ray tracing provides occlusion, reflection, illumination, and an external view of the spacecraft. Science images require diffraction, wavefront errors, wavelength dependence, detector sampling, and exposure integration.

The diffraction scale for a circular aperture is approximately

\[
\theta\simeq1.22\frac{\lambda}{D}.
\]

JWST's segmented pupil and Roman's obscured pupil require their actual pupil functions. A point-spread function (PSF) describes the image of a point source. With pupil transmission `P(x,y)` and optical path error `W(x,y)`, the monochromatic far-field form is

\[
PSF\propto\left|\mathcal F\left\{P(x,y)
e^{i2\pi W(x,y)/\lambda}\right\}\right|^2.
\]

Use the Space Telescope Science Institute's (STScI) Space Telescope Point Spread Function package, STPSF, for supported telescope/instrument configurations. Use GalSim's Roman module for appropriate Roman image simulations, checking model versions and assumptions. Treat a coronagraph as a dedicated wave-optical system with masks, deformable mirrors, aberrations, and control; an ordinary camera aperture does not reproduce its contrast. [STPSF documentation](https://stpsf.readthedocs.io/en/stable/), [GalSim Roman module](https://galsim-developers.github.io/GalSim/_build/html/roman.html)

For spectral flux density `F_λ`, collecting area `A`, throughput `T(λ)`, quantum efficiency `QE(λ)`, and exposure time `t_exp`, expected photoelectrons are

\[
N_e=t_{exp}A\int F_\lambda(\lambda)T(\lambda)QE(\lambda)
\frac{\lambda}{hc}\,d\lambda.
\]

Integrate pointing jitter and optical changes over the exposure. Add photon shot noise, dark current, read noise, nonlinearity, persistence, interpixel coupling, saturation, and cosmic-ray events as supported by the instrument model. A simple signal-to-noise ratio (SNR) estimate is

\[
SNR\simeq\frac{N_s}{\sqrt{N_s+N_b+N_d+\sigma_{read}^2}},
\]

where all terms refer to the same measurement/aperture and the read-noise variance includes its actual sampling scheme. Repeated nondestructive infrared detector reads need their own noise covariance treatment.

Astrophysics determines the source scene: spectra, stellar populations, variability, redshift, gravitational lensing, transits, and diffuse backgrounds. Cosmological expansion does not require adding a “dark-energy force” to this local spacecraft simulation. Apply those models to incoming radiation and source geometry when they are part of the science experiment.

## 9. Build the Omniverse and Isaac Sim implementation

### 9.1 Version and deployment baseline

The official release notes checked for this guide list **Isaac Sim 6.0.1**, Omniverse Kit 110.1.2, and the `omni.physx` extension 110.1.13. Record your actual installed versions and pin them for reproducible work. The `latest` documentation URLs can change after this guide's date. Match examples to the installed build rather than mixing older `omni.isaac.*` tutorials with current interfaces. [Isaac Sim release notes](https://docs.isaacsim.omniverse.nvidia.com/latest/overview/release_notes.html)

Run the simulation on the NVIDIA workstation. Use your MacBook editor to develop the code and connect to the workstation for execution. Keep the astrodynamics environment and Cosmos environment separate from Isaac Sim's bundled Python to avoid dependency conflicts. A local socket or message queue can exchange timestamped state packets; ordinary Python calls suffice for an initial in-process prototype.

The design recommendations below are not NVIDIA guarantees of spacecraft fidelity. **Isaac Sim, SPICE kernels, and the referenced telescope assets are not installed in this workspace, so the runtime integration snippets have not been executed against your scene.** They are implementation scaffolding with explicit input requirements. All eight Python blocks passed syntax checks. Independent numerical checks passed for attitude-frame orthogonality, radiation-pressure direction and torque, point-mass gravity, the L2 equilibrium, and short-arc Jacobi conservation. Those checks validate the provided helper equations, not either mission's reconstructed trajectory or your workstation integration.

### 9.2 Assign one owner to each motion

Choose one of these implementations for a given experiment:

| Mode | Spacecraft orbital state | Spacecraft attitude | PhysX role |
|---|---|---|---|
| Recommended first build | Reference ephemeris | Recorded or explicitly constructed constrained attitude | Optional; render transforms can remain plain Xforms |
| Full external dynamics | External many-body integrator | External attitude/control integrator | Local mechanisms or independent experiments with explicit coupling |
| PhysX attitude experiment | External reference trajectory | PhysX rigid-body solver in a nonrotating local frame | Integrates calibrated inertia and external/control torque |
| Deployment/mechanism study | External center-of-mass reference | Coupled multibody simulation | Free-base joints, contact and mechanism dynamics, with validated feedback |

This separation makes error attribution possible. Start with replay and constrained pointing; add coupled mechanical dynamics once transforms and timing pass validation. In a local attitude experiment, the bus may develop local translation under residual forces. Preserve that local state instead of resetting its position each frame.

A **kinematic body** has application-prescribed movement. A **dynamic body** has solver-computed movement. A plain `Xform` is sufficient for replay when contact is unnecessary. Prescribed kinematic contact does not conserve spacecraft momentum through two-way reaction, so use a free dynamic base for momentum-sensitive deployment tests.

### 9.3 Create a clean flight stage

In Isaac Sim, create a new empty stage, save it as a new simulation file, and open the Script Editor. Keep the simulation stopped while authoring. Run the following on that new stage, not on the original comparison layers.

This creates state roots and a Sun light. It deliberately leaves geometry calibration and trajectory data as required project inputs.

```python
# Isaac Sim Script Editor, on a NEW empty stage, timeline stopped.
from pxr import Gf, Sdf, UsdGeom, UsdLux, UsdPhysics, PhysxSchema
import omni.usd

stage = omni.usd.get_context().get_stage()
assert stage is not None
UsdGeom.SetStageMetersPerUnit(stage, 1.0)
UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
world = UsdGeom.Xform.Define(stage, "/World")
stage.SetDefaultPrim(world.GetPrim())
stage.SetTimeCodesPerSecond(60.0)  # USD animation time, not physics rate

scene = UsdPhysics.Scene.Define(stage, "/World/PhysicsScene")
scene.CreateGravityDirectionAttr(Gf.Vec3f(0, 0, -1))
scene.CreateGravityMagnitudeAttr(0.0)
px_scene = PhysxSchema.PhysxSceneAPI.Apply(scene.GetPrim())
px_scene.CreateTimeStepsPerSecondAttr(120)

UsdGeom.Xform.Define(stage, "/World/Environment")
UsdGeom.Xform.Define(stage, "/World/Spacecraft")
state_ops = {}
for name in ("JWST", "Roman"):
    root = f"/World/Spacecraft/{name}"
    UsdGeom.Xform.Define(stage, root)
    state = UsdGeom.Xform.Define(stage, root + "/State")
    translate = state.AddTranslateOp(UsdGeom.XformOp.PrecisionDouble)
    orient = state.AddOrientOp(UsdGeom.XformOp.PrecisionDouble)
    translate.Set(Gf.Vec3d(0, 0, 0))
    orient.Set(Gf.Quatd(1.0, Gf.Vec3d(0, 0, 0)))
    state_ops[name] = (translate, orient)
    UsdGeom.Xform.Define(stage, root + "/State/GeometryAlignment")
    UsdGeom.Xform.Define(stage, root + "/State/Frames")
    for frame in ("Boresight", "SunwardReference"):
        UsdGeom.Xform.Define(stage, root + "/State/Frames/" + frame)

sun = UsdLux.DistantLight.Define(stage, "/World/Environment/Sun")
sun.CreateAngleAttr(0.53)  # Replace from actual Sun distance each frame
sun.CreateEnableColorTemperatureAttr(True)
sun.CreateColorTemperatureAttr(5772.0)
sun.CreateIntensityAttr(1.0)  # Uncalibrated visual starting value
sun.GetPrim().CreateAttribute(
    "astro:irradianceWm2", Sdf.ValueTypeNames.Double
).Set(1361.0)
sun_orient = sun.AddOrientOp(UsdGeom.XformOp.PrecisionDouble)

# Save using File > Save on the new stage after completing calibration.
```

Setting gravity magnitude to zero is the relevant operation. A zero gravity-direction vector is not a reliable way to disable gravity because implementations can substitute the negative stage-up direction. [OpenUSD physics-scene schema](https://openusd.org/release/api/class_usd_physics_scene.html)

One shared Sun light is appropriate only when all visible local objects use the same observer context or are deliberately compared under the same illumination. Separate physically distant telescope close views need their own Sun vectors. The script creates namespaces for both; enable one close-view context at a time, or instantiate separate stages/render contexts.

### 9.4 Attach a calibrated geometry asset

Prepare a spacecraft-only asset from one selected source. Exclude inspection environments and unrelated lights. Verify all composed dependencies and schema opinions, including inherited rigid-body or collision schemas. Then reference that asset under `GeometryAlignment/Asset`:

```python
# Continue in the initialized Script Editor session.
# Inputs are project choices, and must exist before this function is called.
def attach_asset(name, geometry_file, source_prim_path):
    asset_path = (
        f"/World/Spacecraft/{name}/State/GeometryAlignment/Asset"
    )
    prim = stage.DefinePrim(asset_path, "Xform")
    prim.GetReferences().AddReference(
        geometry_file, Sdf.Path(source_prim_path)
    )
    return prim

# Example only AFTER extracting/calibrating a geometry-only asset:
# attach_asset("JWST", "/your/project/assets/jwst_geometry.usdc", "/root")
# attach_asset("Roman", "/your/project/assets/roman_geometry.usdc", "/World")
```

The referenced prim paths in these examples match the sidecars' recorded default prim names, but a new geometry export may use different names. Inspect the actual export. Apply `R_BA` and `c_A` from Section 2.3 to `GeometryAlignment`; do not assume the example boresight +Z matches the NASA mesh.

### 9.5 Optional dynamic PhysX body

For the dynamic mode only, use a single rigid-body root for a rigid observatory, explicit mass properties, and separate simplified collision geometry where contact is needed. Keep the visual hierarchy detailed. Avoid nesting independently rigid descendants under a rigid bus unless they are properly defined links/joints.

```python
# Continue in the initialized Script Editor session.
def configure_dynamic_body(name, mass_kg, principal_inertia, axes_wxyz):
    # Required measured/engineering inputs. No placeholder spacecraft values.
    assert mass_kg > 0 and min(principal_inertia) > 0
    prim = stage.GetPrimAtPath(f"/World/Spacecraft/{name}/State")
    assert prim.IsValid()
    rb = UsdPhysics.RigidBodyAPI.Apply(prim)
    rb.CreateRigidBodyEnabledAttr(True)
    rb.CreateKinematicEnabledAttr(False)

    props = UsdPhysics.MassAPI.Apply(prim)
    props.CreateMassAttr(float(mass_kg))
    props.CreateCenterOfMassAttr(Gf.Vec3f(0, 0, 0))  # State is COM
    props.CreateDiagonalInertiaAttr(Gf.Vec3f(*principal_inertia))
    w, x, y, z = axes_wxyz
    props.CreatePrincipalAxesAttr(Gf.Quatf(w, Gf.Vec3f(x, y, z)))

    px = PhysxSchema.PhysxRigidBodyAPI.Apply(prim)
    px.CreateLinearDampingAttr(0.0)
    px.CreateAngularDampingAttr(0.0)
    px.CreateSleepThresholdAttr(0.0)
    px.CreateStabilizationThresholdAttr(0.0)
    px.CreateEnableGyroscopicForcesAttr(True)
    px.CreateRetainAccelerationsAttr(False)

    loads = PhysxSchema.PhysxForceAPI.Apply(prim)
    loads.CreateModeAttr("force")
    loads.CreateWorldFrameEnabledAttr(True)
    loads.CreateForceAttr(Gf.Vec3f(0, 0, 0))
    loads.CreateTorqueAttr(Gf.Vec3f(0, 0, 0))
    return loads

def set_local_loads(loads, force_local_newtons, torque_local_newton_meters):
    loads.GetForceAttr().Set(Gf.Vec3f(*force_local_newtons))
    loads.GetTorqueAttr().Set(Gf.Vec3f(*torque_local_newton_meters))
```

Diagonalize the full symmetric inertia tensor to obtain principal values and a right-handed principal-axis rotation. An inertia tensor must also satisfy physical principal-moment inequalities, such as `I_x + I_y ≥ I_z`. Validate the rotation convention by reconstructing the body-frame tensor. Use the explicit mass schema instead of automatic density inferred from decorative meshes. [OpenUSD mass schema](https://openusd.org/release/api/class_usd_physics_mass_a_p_i.html)

Loads in this example are newtons and newton-meters in the **local physics world frame**, not astronomical barycentric coordinates. Convert body torques using the current attitude. The force interface applies force at the center of mass; include off-center moments in the torque sum. With retained acceleration disabled, supply the intended loads each physics step. Do not multiply force by the timestep; that would turn it into an impulse. [Omniverse applied force and torque](https://docs.omniverse.nvidia.com/kit/docs/omni_physics/latest/dev_guide/rigid_bodies_articulations/rigid_bodies.html#apply-force-to-a-rigid-body)

The zero-damping, sleep, stabilization, and gyroscopic settings are supported by current schema/configuration documentation. Verify their presence in your installed build. Enabling gyroscopic forces matters for asymmetric free rotation. [Isaac Lab rigid-body schema settings](https://isaac-sim.github.io/IsaacLab/main/_modules/isaaclab/sim/schemas/schemas_cfg.html), [PhysX gyroscopic dynamics](https://nvidia-omniverse.github.io/PhysX/physx/5.4.1/docs/RigidBodyDynamics.html#gyroscopic-forces)

For replay contact geometry, set `kinematicEnabled=True` instead. For plain transform replay, do not apply `RigidBodyAPI`. In dynamic mode, stop writing the body's pose through the replay setter below.

For articulated mechanisms, use free-base articulations, physically located joints, actuator limits, friction, and appropriate collision shapes. Increase solver iterations to address joint/contact constraint error, and independently reduce timestep to address temporal error. These are different controls. Use continuous collision detection only where the relative motion and geometry require it.

### 9.6 Mathematical helpers for the state service

The following functions are independent of Isaac Sim. `R_IB` maps the example adapter body frame into inertial coordinates. They implement a constrained orientation construction, a Newtonian many-body acceleration, a faceted solar-pressure load, and the normalized CR3BP equations.

```python
import numpy as np

def unit(v):
    v = np.asarray(v, dtype=np.float64)
    length = np.linalg.norm(v)
    if not np.isfinite(length) or length <= 0:
        raise ValueError("Expected a finite nonzero vector")
    return v / length

def target_frame(sun_direction, target_direction, roll_rad=0.0):
    s, z = unit(sun_direction), unit(target_direction)
    projection = s - np.dot(s, z) * z
    if np.linalg.norm(projection) < 1e-10:
        raise ValueError("Sun/target alignment makes roll undefined")
    x = unit(projection)
    y = np.cross(z, x)
    c, sn = np.cos(roll_rad), np.sin(roll_rad)
    return np.column_stack((c*x + sn*y, -sn*x + c*y, z))

def gravity_barycentric(r_m, body_positions_m, gm_m3_s2):
    r = np.asarray(r_m, dtype=np.float64)
    dr = np.asarray(body_positions_m, dtype=np.float64) - r
    d = np.linalg.norm(dr, axis=1)
    if np.any(d <= 0):
        raise ValueError("Coincident point-mass gravity singularity")
    gm = np.asarray(gm_m3_s2, dtype=np.float64)
    return np.sum(gm[:, None] * dr / d[:, None]**3, axis=0)

def srp_facet(sun_direction, outward_normal, area_m2, pressure_pa,
              specular, diffuse, arm_from_com_m, visible_fraction=1.0):
    if specular < 0 or diffuse < 0 or specular + diffuse > 1:
        raise ValueError("Invalid opaque-surface optical fractions")
    if area_m2 < 0 or pressure_pa < 0 or not 0 <= visible_fraction <= 1:
        raise ValueError("Invalid area, pressure, or visibility")
    s, n = unit(sun_direction), unit(outward_normal)
    incidence = max(0.0, float(np.dot(n, s)))
    f = -visible_fraction * pressure_pa * area_m2 * incidence * (
        (1-specular)*s + 2*(specular*incidence + diffuse/3)*n
    )
    return f, np.cross(np.asarray(arm_from_com_m, dtype=np.float64), f)

def cr3bp_rhs(t_dimensionless, state, mu):
    x, y, z, vx, vy, vz = state
    d1 = np.sqrt((x + mu)**2 + y*y + z*z)
    d2 = np.sqrt((x - 1 + mu)**2 + y*y + z*z)
    ux = x - (1-mu)*(x+mu)/d1**3 - mu*(x-1+mu)/d2**3
    uy = y - (1-mu)*y/d1**3 - mu*y/d2**3
    uz = -(1-mu)*z/d1**3 - mu*z/d2**3
    return np.array([vx, vy, vz, 2*vy+ux, -2*vx+uy, uz])
```

For a first predictive orbit integrator, use SciPy's `solve_ivp` with its high-order `DOP853` Runge–Kutta method or a validated spacecraft library. Use a declared initial state, ephemeris interpolation inside the derivative evaluation, and separate integration segments at burns. Start with strict, scaled tolerances, then validate rather than interpreting tolerance settings as achieved orbit accuracy. For example, `rtol=1e-12` at a `1e11 m` coordinate still permits a relative contribution of about `0.1 m` in the local error estimate. Relative-coordinate propagation or state scaling can improve conditioning. [SciPy integration options](https://docs.scipy.org/doc/scipy/reference/generated/scipy.integrate.solve_ivp.html)

A full predictive model must recompute attitude-dependent radiation pressure at relevant integration stages or use a demonstrably converged multirate coupling. Sparse visual frames are not adequate force sampling during a slew or burn.

### 9.7 SPICE query boundary

Run this in an astrodynamics environment with SpiceyPy, the Python wrapper for SPICE. Install it there using the project's pinned dependency specification. Download the required kernel set before execution and record file hashes and coverage.

```python
import numpy as np
import spiceypy as spice

def load_kernel_set(kernel_paths):
    # Supply actual planetary, leap-second, and mission kernel files.
    for path in kernel_paths:
        spice.furnsh(str(path))

def geometric_state_si(target_id, et_tdb):
    state_km, _ = spice.spkezr(
        str(target_id), float(et_tdb), "J2000", "NONE", "0"
    )
    state_m = np.asarray(state_km, dtype=np.float64) * 1000.0
    return state_m[:3], state_m[3:]

# After loading kernels with date coverage:
# et0 = spice.str2et("2026-09-10T00:00:00 UTC")
# r_jwst, v_jwst = geometric_state_si(-170, et0)
# r_sun, v_sun = geometric_state_si(10, et0)
# r_earth, v_earth = geometric_state_si(399, et0)
# r_moon, v_moon = geometric_state_si(301, et0)
# Resolve and validate Roman's actual target identifier before querying it.
```

Keep these queries out of per-pixel rendering. Cache validated trajectory samples or evaluate kernels at scheduled simulation epochs. Do not silently extrapolate outside coverage. Select `jwst_rec.bsp` or `jwst_pred.bsp` deliberately and retain the distinction in the output metadata. [SpiceyPy project documentation](https://spiceypy.readthedocs.io/en/stable/)

### 9.8 Apply replay state and orient the light

This bridge assumes the close-view axes remain parallel to the inertial frame, the state roots' ancestors have identity transforms, and the telescope body is a plain transform or prescribed kinematic body. `q_wxyz` must already include the calibrated body convention.

```python
# Continue in the initialized Isaac Sim Script Editor session.
import numpy as np

def set_replay_pose(name, position_m, origin_m, q_wxyz):
    p = np.asarray(position_m, dtype=np.float64)
    origin = np.asarray(origin_m, dtype=np.float64)
    local = p - origin  # Subtract before converting to lower precision
    q = np.asarray(q_wxyz, dtype=np.float64)
    qnorm = np.linalg.norm(q)
    if not np.all(np.isfinite(local)) or not np.isfinite(qnorm) or qnorm == 0:
        raise ValueError("Invalid replay state")
    q /= qnorm
    translate, orient = state_ops[name]
    translate.Set(Gf.Vec3d(*local))
    orient.Set(Gf.Quatd(float(q[0]), Gf.Vec3d(*q[1:])))

def set_sun_for_observer(sun_position_m, observer_position_m):
    delta = (np.asarray(sun_position_m, dtype=np.float64)
             - np.asarray(observer_position_m, dtype=np.float64))
    distance = np.linalg.norm(delta)
    solar_radius_m = 6.957e8  # Nominal geometric solar radius
    if not np.isfinite(distance) or distance <= solar_radius_m:
        raise ValueError("Invalid observer-to-Sun distance")
    s = delta / distance
    # Light +Z points toward the Sun; emitted rays follow local -Z.
    rotation = Gf.Rotation(Gf.Vec3d(0, 0, 1), Gf.Vec3d(*s))
    sun_orient.Set(rotation.GetQuat())
    sun.GetAngleAttr().Set(float(np.degrees(
        2*np.arcsin(solar_radius_m/distance)
    )))
    au_m = 149597870700.0
    irradiance = 1361.0 * (au_m/distance)**2
    sun.GetPrim().GetAttribute("astro:irradianceWm2").Set(float(irradiance))
    # Update renderer intensity through your separately calibrated mapping.
```

When converting the helper's NumPy rotation matrix into a quaternion using SciPy, `Rotation.from_matrix(R_IB).as_quat()` returns `(x,y,z,w)` by default. Reorder it to `(w,x,y,z)` before calling this bridge. A Gf matrix has its own row-vector conventions; avoid passing a NumPy column-vector matrix straight into a Gf transform without checking the convention.

If rendering both telescope close views, call the Sun setter in each observer's own stage/context. In a deliberately shared comparison view, define which telescope's Sun direction is used and treat that view as illustrative.

### 9.9 Synchronize mission, physics, rendering, and sensors

Use a central scheduler. A suitable initial configuration is:

- Orbital propagation: adaptive steps and validated dense output. Use 60–600 seconds as an initial maximum-step range for smooth operational arcs, then establish convergence; transfer encounters and burns need much finer event-aware integration.
- Local rigid-body control: start at 120 updates per second for basic experiments, then select a rate based on the fastest retained dynamics.
- Structural jitter: sample well above the highest retained vibration frequency. A 100-hertz mode needs substantially more than 200 samples per second for accurate integration, commonly thousands depending on method and damping.
- Thermal network: adaptive integration or a separately justified cadence based on thermal time constants and attitude changes.
- Rendering: 30 or 60 frames per second for interactive views; controlled timestamps for dataset generation.
- Science sensors: their actual exposure windows and readout cadence, integrating over the high-rate state history.

These rates are starting design choices, not mission performance guarantees. Halve relevant timesteps and tighten coupling until the quantities you care about converge. Stage `timeCodesPerSecond`, physics steps per second, and render frame rate are different settings. [Isaac Sim timing fundamentals](https://docs.isaacsim.omniverse.nvidia.com/latest/physics/simulation_fundamentals.html)

In the default graphical interface's fixed stepping, `timeCodesPerSecond` also affects timeline tick duration. The example's 60 timeline ticks and 120 physics steps per second intend two physics steps per tick. Verify the actual scheduler settings and timestamps rather than assuming render frames always correspond to timeline ticks.

The current documented post-physics callback is:

```python
from isaacsim.core.simulation_manager import SimulationManager
from isaacsim.core.simulation_manager.impl.isaac_events import IsaacEvents

def record_after_step(dt, context):
    # Read the selected body's actual physics state and log its timestamp.
    # Implement using the runtime state interface for the chosen backend.
    pass

callback_id = SimulationManager.register_callback(
    record_after_step, IsaacEvents.POST_PHYSICS_STEP
)
# On extension shutdown or reload:
# SimulationManager.deregister_callback(callback_id)
```

Update applied loads through the installed build's **before-physics** interface or an explicitly controlled stepping loop. The exact before-step event symbol is not asserted here. Inspect the installed `IsaacEvents` and stepping documentation before registering it. Do not apply a newly computed force only after the step it was intended to affect. [Isaac Sim callback and standalone examples](https://docs.isaacsim.omniverse.nvidia.com/latest/core_api_tutorials/tutorial_core_hello_world.html)

The scheduler's order should be:

```text
Select the next physical epoch and process events.
Evaluate ephemerides, controller state, and environmental loads.
Advance each state exactly once using its assigned solver.
Read and combine the resulting state using the declared coupling scheme.
Convert into local render coordinates and update lights and catalog directions.
Integrate or sample sensors at their specified exposure times.
Render and save state, commands, diagnostics, and images with matching timestamps.
```

For a standalone Isaac Sim process, create `SimulationApp` before importing Isaac-specific modules, as the official standalone example documents. Use the application's supported simulation loop. Do not equate one call to the application's update loop with exactly one high-rate physics step unless you explicitly configured and verified that scheduling.

Time acceleration changes which mission epochs are displayed. It must not enlarge a local mechanical integration step into hours. For a six-month timelapse, precompute or sample the orbit and attitude, then render selected epochs. For closed-loop physics, integrate all necessary internal steps, even if intermediate frames are skipped.

### 9.10 Practical local simulation details

Use the central processing unit for the small number of double-precision spacecraft states and the graphics processing unit (GPU) for rendering, parallel environment sampling, image generation, and large ensembles when beneficial. Two orbit states do not by themselves need GPU rigid-body acceleration. NVIDIA Warp can be evaluated for batched ray tests or force calculations, provided precision and validation are preserved. [NVIDIA Warp project](https://github.com/NVIDIA/warp)

Choose a supported PhysX backend and record it. Direct GPU and tensor interfaces can have different update/readback paths from OpenUSD attribute authoring. Test a constant-force case with the selected backend before committing to an interface. Keep graphics-memory headroom when running high-resolution rendering and Cosmos on the same machine.

Preserve deterministic input order, seeds, kernel versions, physics settings, and event ordering. Compare runs with numerical tolerances. PhysX does not promise bitwise identical results across different hardware, software builds, or all simulation feature types. [PhysX determinism scope](https://nvidia-omniverse.github.io/PhysX/physx/5.4.1/docs/API.html#determinism)

## 10. Where Cosmos 3 fits

### 10.1 Current capability

NVIDIA's official Cosmos repository identifies **Cosmos 3 as released**, with Super, Nano, and Edge variants and both generation and reasoning interfaces. It also documents possible motion inconsistencies, shape changes, and incorrect three-dimensional structure. Use the selected model's versioned card and inference recipe for exact support and hardware needs. [NVIDIA Cosmos repository](https://github.com/NVIDIA/cosmos), [Cosmos 3 research page](https://research.nvidia.com/labs/cosmos-lab/cosmos3/)

For this digital twin, its useful roles are:

- Create separately labeled appearance variations from rendered reference clips for perception research.
- Explore plausible inspection-camera imagery under controlled changes in imaging conditions.
- Assist qualitative review of rendered sequences and propose test cases that the physical simulator then evaluates.
- Train an experimental surrogate from validated simulation data, with a separate held-out numerical validation process and an explicitly limited domain.

The numerical trajectory, attitude, Sun/star geometry, energy balance, wavefront, and detector counts remain owned by their physical models. Generated videos are not calibrated evidence that an orbit, temperature, force, or instrument response is correct. A generative model can change the shape or motion while preserving a convincing appearance.

### 10.2 Concrete integration sequence

1. Run the validated deterministic simulation for a short clip with fixed camera calibration and recorded mission timestamps.
2. Export color, depth, surface/semantic masks, camera pose, spacecraft pose, Sun vector, and available edge controls.
3. Preserve the original frames and labels as the reference set.
4. In a separate environment, select a pinned Cosmos 3 transfer recipe that supports the available controls. Follow the official recipe's formats and checkpoint requirements.
5. Generate a visual variant. Retain prompt, model revision, seed, and all preprocessing parameters.
6. Measure geometry, edge, star-centroid, shadow, timing, and camera-motion differences against the reference. Reject or relabel clips whose changes invalidate the labels.
7. Use accepted variants for the declared perception task. Generate final science detector images from the optical/detector pipeline.

Isaac Sim's documented `CosmosWriter` is a useful export route, but its published tutorial currently targets Cosmos Transfer1/Transfer2.5. Its old configuration is not a Cosmos 3 inference interface. Adapt the exported controls using the current Cosmos 3 cookbooks. [Isaac Sim CosmosWriter tutorial](https://docs.isaacsim.omniverse.nvidia.com/latest/replicator_tutorials/tutorial_replicator_cosmos.html), [Cosmos 3 cookbooks](https://github.com/NVIDIA/cosmos/tree/main/cookbooks/cosmos3)

```python
# Isaac Sim, after creating an actual calibrated camera at this project path.
import omni.replicator.core as rep

product = rep.create.render_product(
    "/World/Cameras/Engineering", (1280, 720)
)
writer = rep.WriterRegistry.get("CosmosWriter")
backend = rep.backends.get("DiskBackend")
backend.initialize(output_dir="/your/project/output/cosmos_controls")
writer.initialize(backend=backend, use_instance_id=True)
writer.attach(product)
# The project scheduler captures frames at controlled physical timestamps.
# Call writer.next_clip() between clips.
# After capture: rep.orchestrator.wait_until_complete(); writer.detach()
```

The writer does not automatically provide every astronomical state or camera-calibration field required above. Save a synchronized project metadata stream alongside its output, and apply semantic labels before capture.

The current Cosmos 3 Nano model card documents a `Cosmos3OmniPipeline` interface through Diffusers. Follow its pinned installation rather than adding those dependencies to Isaac Sim's Python environment. Check actual benchmark memory requirements for the chosen mode, resolution, frame count, precision, and offload configuration. Parameter count alone is insufficient to determine whether it fits your workstation. [Cosmos 3 Nano model card](https://huggingface.co/nvidia/Cosmos3-Nano), [Cosmos inference benchmarks](https://github.com/NVIDIA/cosmos/blob/main/inference_benchmarks.md)

For exterior vacuum scenes, keep sound generation outside the physical sensor product unless a modeled structural or instrument acoustic path exists. For precision star-tracker or telescope imagery, use the original calibrated renderer/optics outputs as the authoritative dataset.

## 11. Execution sequence and acceptance criteria

### Step 1. Recover and normalize the assets

On the workstation, open each original comparison stage and resolve its dependency graph. Export persistent required overrides. Extract one spacecraft-only asset per mission. Check recognizable dimensions against mission engineering data, Roman's axis conversion, body-axis markers, and all inherited physics schemas. Save a manifest with content hashes.

**Pass:** Both assets resolve without missing files; no comparison translations remain in the flight hierarchy; two verified directions and a length confirm each frame and scale.

### Step 2. Define the scenario and error budget

Select mission, date range, transfer versus operations, replay versus prediction, instruments, and required precision. Record which inputs are flight-derived, design-derived, measured, or estimated. For Roman on the guide's date, start with transfer; for an operational study, choose a later design scenario with its provenance.

Set numerical and scientific tolerances independently. A useful initial engineering target might be orbit interpolation error below 100 meters and attitude error below one arcsecond for an external visual replay. Those are suggested project thresholds, not mission requirements. Science-pointing or guide-sensor experiments require much tighter, instrument-derived budgets.

**Pass:** Every output quantity has a declared accuracy target, and the source data support that target. Solver tolerances alone are not an accuracy claim.

### Step 3. Establish ephemeris replay

Load the kernel set or vector tables, verify coverage and time scale, and query Sun, Earth, Moon, and the telescope at shared epochs. Keep values in double precision. Plot heliocentric and rotating-frame tracks, using equal axis scale and labeled distances. For JWST, compare its dimensions/timescale with the mission description. For Roman, compare with the chosen transfer or design trajectory.

**Pass:** Position/velocity units and origins agree with an independent query at several dates; expected loop or transfer geometry appears; no interpolation crosses an unhandled maneuver.

### Step 4. Calibrate attitude and illumination

Set `R_BA`, center of mass, mission-to-adapter frame conversion, and camera mounting transforms. Load recorded attitude or construct a target-constrained attitude. Orient the distant light from the observer-to-Sun vector. Render known directions and evaluate solar-disk shading.

**Pass:** Boresight maps to the requested target; Sun rays arrive from the correct side; Earth/Moon and roll checks pass; stars remain inertially oriented while the camera slews. Test both ends of the permitted elongation range, not just one convenient target.

### Step 5. Add local microgravity experiments

Configure zero uniform gravity. Test a free particle and a rigid body with all non-gravitational loads disabled. Add an explicitly defined local-origin acceleration and differential gravity only if that experiment needs them.

**Pass:** A force-free local body maintains its expected motion; rebasing introduces no jump or impulse; a known residual acceleration agrees with the analytical solution. Tiny physical effects remain represented in the external precision state if the local engine cannot resolve them.

### Step 6. Add force and attitude dynamics

Implement gravity, radiation-pressure panels, wheel/control equations, and thruster events. Apply a force or torque in exactly one frame and one solver. Add finite burns and propellant/inertia evolution only after the simpler cases converge.

**Pass:** A constant force produces `Δv=FΔt/m`; a centered force produces no torque; a normal absorber and mirror give `PA` and `2PA`; torque-free asymmetric rotation conserves inertial angular momentum and energy to the chosen numerical tolerance. Wheel acceleration produces the expected equal-and-opposite bus response.

### Step 7. Introduce thermal and optical coupling

Start with a few thermal nodes, validate a simple equilibrium, then refine shield/radiator exchange. Couple temperatures to a reduced structural model. Feed the time-dependent wavefront and pointing history into the optical model, then the detector model.

**Pass:** The thermal model closes its energy budget; simple diffraction and photon-count tests match analytical expectations; detector noise has the expected statistics. Solar-pressure material coefficients and thermal/optical coefficients have separate calibrated provenance.

### Step 8. Configure optional mechanisms and environment events

Add free-base articulation where mechanical reaction matters. Use collision proxies and verified joint geometry. Add measured/judged disturbance spectra, impacts, or particle events with documented distributions.

**Pass:** Internal mechanism motion conserves total momentum in an isolated test; resolved gradient loads are not also duplicated by an aggregate gravity-gradient torque; event rates and effects are consistent with the declared model.

### Step 9. Generate synchronized datasets

Capture timestamped physical state, reference images, depth/masks, optical products, event records, and validation diagnostics. Keep inspection and science exposures separate. Run Cosmos on a copy of the visual reference products if the selected perception task benefits from it.

**Pass:** Changing render rate does not change the simulated physical trajectory; frame timestamps match state and exposure windows; original and generated products remain identifiable; generated variations pass task-specific label validation.

### Step 10. Freeze a reproducible release

Save the stage/layers, geometry manifests, calibration, kernels, source query headers, force-model parameters, software versions, random seeds, commands, and test results. Keep a documented reset procedure and known reference scenario.

**Pass:** A fresh run on the pinned environment reproduces agreed numerical residuals and sensor statistics. Compare within physically justified tolerances rather than requiring cross-hardware bitwise equality.

## 12. Minimum configuration and data still required

Create a configuration for each spacecraft containing:

- Simulation mode, epoch, time scale, coordinate frames, and data coverage.
- Position and velocity sources, actual/planned maneuver events, and covariance or accuracy estimates where available.
- Mission-to-body and asset-to-body transforms, calibrated boresight, Sunward surface normals, instrument frames, and camera mounting transforms.
- Total mass, center of mass, full inertia tensor, and propellant-dependent updates.
- Radiation-pressure facets, areas, centers of pressure, absorption/specular/diffuse coefficients, and occlusion geometry.
- Wheel axes/inertias/limits, thruster positions/directions/performance, controller parameters, and source of attitude history.
- Thermal nodes, capacities, conductances, emissivities, absorptivities, view factors, internal heat loads, and cooling models.
- Structural modes, damping, disturbance spectra, wavefront data, detector parameters, and source catalogs for the chosen instrument.
- Solver ownership, update rates, tolerances, numerical backend, renderer calibration, and dataset conventions.

These inputs are not contained in the four attachments. In particular, no verified mesh-to-flight-frame mapping, center of mass, inertia tensor, thermal network, or pointing history can be recovered from a bounding-box sidecar. Start with measured/publicly documented inputs, clearly label estimates, and upgrade each subsystem as better data become available.

The first concrete milestone is **a calibrated geometry-only flight stage that replays the correct epoch-dependent trajectory and constrained attitude, with a correctly oriented Sun and inertial starfield**. That establishes the foundation needed to evaluate the later mechanics, thermal physics, science optics, and Cosmos experiments.
