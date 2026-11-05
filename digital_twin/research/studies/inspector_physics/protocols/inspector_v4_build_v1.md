# Inspector V4 Build V1

## Contents

- [1. Question](#1-question)
- [2. Build](#2-build)
- [3. Measurements](#3-measurements)
- [4. Records](#4-records)
- [5. Acceptance](#5-acceptance)
- [6. Limits](#6-limits)

## 1. Question

Can the inspector brake away from JWST with every exhaust outside the encounter's protected cone down to the encounter's minimum clearance, so that a ring on the standoff shell or the innermost legal ring can be flown, with the vehicle's cameras, lamps, strobes and sensors unchanged (task cards G1-03 and G1-08; D-apmc5-919 and the owner's redesign of Nov 4, 2026)?

## 2. Build

- **Builder:** the published inspector builder rebuilds the VERITAS H exterior from the supplied model and the v2 design, composes the v3 payload from the published v3 record, and adds one braking port per arm end from `config/observatory/inspector_braking_v4.json`.
- **Port:** a tailpipe out of the arm's outboard face forward of the axial exhaust, then a nozzle whose exit rim stands outboard of the lamp's swept radius. The exhaust's outboard component is the sine of the plume half-angle, so the cone's inboard edge never turns inboard of the exit; the rest lies along the arm axis and the camera axis.
- **Cant:** the smallest angle off the camera axis at which every port's exhaust clears the protected cone (plume half-angle plus the apparent radius of the design target's bounding sphere, seen from each nozzle) by the configured margin, with the target centre straight ahead at the encounter's minimum clearance. It is solved by bisection on the v3 record's wet centre of mass and inspector radius and re-measured on the finished vehicle.
- **Braking axis:** the engineering record declares the camera axis as `propulsion.braking_axis_body`; the encounter model turns that axis onto the target to brake, so the cameras stay on the target.
- **Baseline:** the same builder and inputs without the braking design give the v3 vehicle the v4 record is read against.

## 3. Measurements

- **Ports:** exit, exhaust, angle off the camera axis and margin outside the protected cone at the design distance.
- **Capacity:** the largest outward force with zero side force and zero torque about the wet centre of mass from the plume-enabled thrusters, by linear programming over their on-fractions, at each declared clearance against the encounter's braking force (`braking_acceleration_fraction` of the nominal thrust).
- **Feasibility:** the same capacity over protected angles at v3's diagonal maneuver attitude, at the declared camera axis and at the best of a Fibonacci set of attitudes, on the v3 and v4 records.
- **Plume:** the builder's strict check of every axial exhaust and braking port against the rest-pose vertices, the wings over their drive and the lamps over their pan and tilt.
- **Record:** cameras, payload parts, lamp centres, the 28 v3 thrusters and the body bounds against the published v3 record; the dry mass against the v3 build.
- **Renders:** the published v3 inspector and the v4 vehicle in the showroom under the mission Sun, path traced, from three quarters, the front and two arm ends.

## 4. Records

The flattened v4 stage with textures, `engineering_v4.json` with the braking record, the build manifest, geometry and baseline comparison, the designs, the feasibility table, the v3 comparison, `REPRODUCE.json` and `MANIFEST.csv`.

## 5. Acceptance

- **IV4-01:** the v4 stage composes without errors.
- **IV4-02:** four ports clear the protected cone by the configured margin, less the declared drift, at the minimum clearance on the design target.
- **IV4-03:** the plume-safe outward force meets the encounter's braking force at every declared clearance.
- **IV4-04:** no strict cone reaches the vehicle, a wing or a lamp.
- **IV4-05:** cameras, payload parts, lamps and the 28 v3 thrusters unchanged; body bounds unchanged.
- **IV4-06:** the dry mass adds exactly the four heads; the inertia is positive definite.
- **IV4-07:** every exterior frame path traced at its samples from its declared pose.
- **IV4-08:** the package passes the publication scan and names no private path.
- **IV4-09:** the card's uncorrected ECC count does not rise.

## 6. Limits

- **Plume model:** the protected cone is the encounter's conservative exclusion assumption (30 degree half-angle around each exhaust, target as its bounding sphere); no plume CFD or contamination measurement backs it.
- **Design target:** the cant is derived on JWST v4's bounding sphere; a target with a larger sphere at the same clearance would need a larger cant.
- **Hardware:** the ports use the same cold-gas head as every other thruster; no qualification of the canted nozzle is claimed.
- **Measurement sheet:** the v1.2 sheet's actuator block restates v3's thrusters; the v4 record is the authority for the thruster list until the sheet is revised.
