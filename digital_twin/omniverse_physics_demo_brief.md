# JWST and Roman at L2 in Omniverse: the physics behind the true-scale demos

Prepared 16 September 2026 as the five-page companion to `omniverse_physics_demo.md` (the full as-built report). It states what physics the demos run on, how each quantity reaches the screen, and how Omniverse was made to render the system at true scale. Every screenshot is a frame of the published `flight_demos_v2` films, recorded live from the seat.

## Contents

- [1. What The Demo Shows](#1-what-the-demo-shows)
- [2. The Physics Under Every Frame](#2-the-physics-under-every-frame)
- [3. Rendering The System At True Scale](#3-rendering-the-system-at-true-scale)
- [4. Validation In Numbers](#4-validation-in-numbers)
- [5. Where It Lives And What Is Still Open](#5-where-it-lives-and-what-is-still-open)

## 1. What The Demo Shows

One physical scene per demo: the Sun, Earth, Moon, and the telescopes at their real radii and their JPL Horizons positions for 2026, in the rotating Sun–Earth frame centred on Earth. Nothing is enlarged. The camera flies continuously from the Sun–Earth scale to a few tens of metres from the spacecraft and back, mission time runs at labelled rates (one mission hour to fifteen mission days per wall second), and the telemetry block on screen is computed from the same tables the validation passed.

![Earth at the centre of the Moon's orbit, Roman's transfer threading out to L2, JWST's halo loop; the dual scene at 2026-10-02](assets/figures/flight_demos/dual_orbit_oblique.png)

## 2. The Physics Under Every Frame

**Trajectories** are Horizons state vectors (Sun-centred J2000 ecliptic, 6 h grid), interpolated with a cubic Hermite in position and velocity. They are not integrated in the scene; the scene displays the ephemeris and the validation proves the ephemeris obeys the dynamics. The equation the tracks must satisfy is Newton's law relative to the Sun with the Earth, Moon and planets as perturbers, including the indirect term because the origin (the Sun) is itself accelerated by each perturber:

```
a_rel = - GM_sun r / |r|^3 + sum_k GM_k [ (d_k - r) / |d_k - r|^3 - d_k / |d_k|^3 ]
r: spacecraft from the Sun; d_k: perturber k from the Sun; GM from DE440
```

The validation differences the ephemeris twice (central differences, 6 h step) and compares to this acceleration; what remains is what the model omits, radiation pressure and maneuvers, and its size and direction are the checks, not a fit.

**Where L2 is.** The marker drawn on screen is the small-mass collinear point of the Sun–Earth system:

```
d_L2 = r_E (mu / 3)^(1/3),   mu = GM_earth / GM_sun,   r_E = Earth–Sun distance
```

about 1.50 million km beyond Earth on the anti-sun line, moving with Earth's distance through the year.

**The rotating frame.** The halo orbit is a loop only in the frame that turns with Earth around the Sun. Its axes come from Earth's own state:

```
e_x = r_E / |r_E|      (anti-sun, toward L2)
e_z = (r_E × v_E) / |r_E × v_E|   (Earth orbit normal)
e_y = e_z × e_x
p_rot = A^T p_ecl,  A = [e_x e_y e_z]
```

Positions, the Moon's path, the Sun direction and every attitude are re-expressed with this A each sample, so the scene, the HUD and the inset orbit plot agree by construction.

**Sunlight and radiation pressure.** The Sun in the scene is one `DistantLight` of 132,100 lux at 1 au with the 0.53° disc, scaled by the inverse square of the Earth–Sun distance per sample; irradiance and the modelled radiation-pressure acceleration on the HUD follow the same law:

```
S(r) = S_0 (1 au / r)^2,   S_0 = 1361 W/m^2
a_srp = (S / c) (1 + rho) (A / m)   (cannonball, A/m from the sidecar)
```

**Attitude** is constructed, and the footer of every frame says so: the boresight (+Z) points at the observing target, the sunshield normal (+X) is rolled toward the Sun, both subject to the mission's solar-elongation window (85°–135° for JWST, 54°–126° for Roman). It is the geometrically correct pointing for that epoch, not recovered mission telemetry.

![JWST from the sunward three-quarter view at 2026-09-12, sunshield toward the Sun, velocity arrow and the rotating-frame inset drawn from the same receipt](assets/figures/flight_demos/jwst_sunward.png)

**Every number on screen** — Sun and Earth distances and speeds, Moon distance, Sun–craft–Earth angle, sunward-axis error, elongation, the three gravitational accelerations, irradiance, radiation pressure, JWST–Roman separation and relative speed — is one row of the validated telemetry table at the frame's epoch (`dtlib.demotelemetry`), and the identity check PV-09 recomputes those columns from raw states.

## 3. Rendering The System At True Scale

**The precision problem.** A 20 m telescope 1.5 × 10⁹ m from the origin cannot be drawn in single precision: float32 quantises that position to about 128 m and the geometry collapses. Omniverse composes USD transforms in double, so the director sets a translate on `/World` equal to minus the focus spacecraft's position every frame. The spacecraft lands at the origin exactly; the Sun, Earth and Moon keep their far positions with sub-pixel error; and the camera works in small numbers. That is the whole trick that lets one scene span nine orders of magnitude.

**Sub-pixel bodies.** From the overview Earth is a few pixels and the telescopes are nothing. Emissive markers are sized every frame to a fixed screen radius and hidden the moment the true body exceeds 4 px, so the Earth disc, the Moon and the spacecraft appear exactly when they resolve.

**Thin orbit lines.** Verified on the seat by pixel-counting captures: RTX draws only the vertices of linear curves (a pinned cubic Catmull-Rom is used), ignores constant-interpolation widths, and honours per-vertex widths only when the prim is created. Each path is therefore a bank of copies at log-spaced widths; the director shows the one nearest a 1.5 px screen width for the current distance and hides paths inside 3,000 km of their owner, where float32 path points would show their 100 m jaggedness.

![The Earth–L2 system from the orbit normal with mission time running at six days per second; the Moon's current lunation and the year of JWST's halo](assets/figures/flight_demos/jwst_orbit_top.png)

**Continuous flights.** `set_preset(preset, duration_s)` interpolates the eye distance to the look target in log space, so a dive from 3 × 10¹¹ m to 60 m proceeds at a constant visual pace; the look target settles on the spacecraft in the first third of a zoom-in; orientation is always a look-at with a blended up hint, so the frame never points at empty space mid-flight. Overview framings are computed from the geometry at the current epoch, never authored cameras.

**Exposure.** Fixed camera settings per view (sunward ISO 100, f/8, 1/500 s; dark side ISO 800, f/4, 1/20 s), so brightness carries information and the anti-sun side is genuinely dark under one Sun. The star map has no radiometric scale; its level is a declared presentation choice.

![The optics side under one Sun: the sunshield's shadow, the stars, and the same telemetry](assets/figures/flight_demos/jwst_dark.png)

**Built and verified through the MCP.** Every scene was opened, probed, captured and tuned on the warm seat through the Omniverse MCP connector (`jwst_open_stage`, `execute_script`, `jwst_capture_demo_frame`, `jwst.director.*`); the renderer facts above are pixel-counted captures, and the one crash the work produced became the four-second warm-up rule.

## 4. Validation In Numbers

`flight_physics_validation`, attempt `…150752Z…4e0877`, 9 of 9 PASS:

| Check | Result |
|---|---|
| PV-01 gravity residual | JWST median 3.7 × 10⁻⁵ of the modelled acceleration, Roman 6.0 × 10⁻⁶; quiet residual 5.7° from anti-sunward at 0.77 of the cannonball SRP estimate |
| PV-02 barycentre re-query | 24 epochs re-queried and differenced reproduce the tables to 0.000 m and 2 × 10⁻¹⁰ m/s |
| PV-03 mission scale | JWST Earth distance 696,105–1,753,307 km, loop period 152 d; Roman 100 % of transfer steps outbound, 140,463 → 1,486,188 km |
| PV-04 interpolant | Hermite vs Horizons at mid-grid epochs 0.6 m (JWST), 5.9 m (Roman from 2026-09-05); three early Roman epochs at 104 m reported, not scored |
| PV-05 attitude | elongation inside both windows at every sample; sunward axis within 0.2° of the Sun |
| PV-06 dual geometry | 171 shared epochs, separation 530,570–1,445,999 km; Sun- and Earth-centred separations agree to 5 × 10⁻⁵ m |
| PV-07 live readback | the composed stage on the seat matches the provider's state and Sun orientation to 0 rad |
| PV-08 physics scene | exactly one active zero-gravity `/World/PhysicsScene` |
| PV-09 telemetry identity | 168 displayed columns recomputed from raw rows, max relative difference 3.3 × 10⁻¹⁵ |

![Roman from the sunward view during its transfer, 2026-10-05, in the dual scene](assets/figures/flight_demos/dual_roman_sunward.png)

## 5. Where It Lives And What Is Still Open

- Films: `/data/shared/assets/digital_twin/flight_demos_v2/films/<name>/<name>_demo.mp4` (JWST replay, Roman replay, dual), each with `receipts.jsonl` carrying every frame's telemetry and camera pose. Linked in `~/Desktop/JWST_Flight_Demos/`.
- Live: the five `Seat: … (true scale)` launchers, or any warm seat through `jwst-gui seat`; agents through `jwst-mcp-seat` and the `jwst_director_*` tools.
- Source and report: `digital_twin/src/dtlib/{demoscene,demotelemetry,demogeometry}.py`, `src/exts/dt.demo.director/`, `omniverse_physics_demo.md` sections 15–22.

Open: attitude remains constructed rather than recovered telemetry; Earth and Moon are untextured spheres and the Sun has no limb darkening; the two held-epoch films with the recorded maneuver branch have not yet been re-recorded from the true-scale scenes; frame capture from the seat runs at 10–20 fps, so the films are resampled to 24 fps by wall-clock stamp.
