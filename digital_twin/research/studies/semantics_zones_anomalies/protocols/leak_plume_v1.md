# Leak Plume Protocol

## Contents

- [1. Hypothesis](#1-hypothesis)
- [2. Conditions](#2-conditions)
- [3. Metrics](#3-metrics)
- [4. Acceptance](#4-acceptance)
- [5. Evidence](#5-evidence)

## 1. Hypothesis

A cold-gas leak on the inspector is a physical fault: its force follows from the measured flight mass rate and the gas's own sonic exit speed, its drift and attitude response follow from the published inspector mass properties and thruster geometry, and its plume is a free jet whose far field DSMC reproduces from first principles and the published free-jet relations confirm. Its signatures are what that physics leaves in each channel and nothing more.

## 2. Conditions

- **Flight check:** the Starling SV1 leak rate and orbit-reconstructed force, with the leaking propellant's NIST saturated-vapour sound speed and specific heats at the report's coldest tested and operational temperatures, under the report's near-sonic momentum assumption and under a choked orifice with its pressure thrust.
- **Inspector leak:** at each thruster of the published inspector, exhausting along its exhaust axis, at the Starling mass rate and at the CryoSat nitrogen loss spread over two published spans, under sonic momentum, choked-orifice and nominal specific-impulse exhaust; free rigid body over the encounter approach leg at the encounter step, plus the held-attitude drift and momentum to dump.
- **Free jet:** the inspector gas at the Starling mass rate through a sonic orifice in a diffuse plate into vacuum, axisymmetric SPARTA DSMC with VSS collisions from SPARTA's data files at the pinned commit, Knudsen-driven grid refinement, and an orifice-diameter bracket because no flight leak publishes its size.
- **Signatures:** column densities normal to the jet and along the navigation cameras' optical axes to the survey clearance; the range channel from the specification; the infrared statement from the cited source.

## 3. Metrics

- **Flight check:** predicted over flight force per stagnation state and exhaust condition.
- **Dynamics:** force, torque, free drift, rotation and rate at the horizon, held drift and momentum, and the time to each encounter limit.
- **Jet:** the far-field decay exponent, near-axis DSMC over Eq. 1 density, the angular shape over Eq. 3, and the mass flow through nested control boxes and the far boundaries against the emission.
- **Throughput:** particle moves per second, wall time and valid jet cases per GPU-hour, with the co-tenants on the card.

## 4. Acceptance

- **Flight check:** sonic-momentum force within 20 percent of the flight force at both temperatures.
- **Jet:** decay exponent within 0.05 of -2, near-axis density and angular shape within 10 percent of the relation, and every mass balance within 2 percent; a case that misses is reported with its Knudsen number, not tuned.

## 5. Evidence

- **Tables:** `outputs/tables/{flight_force_check,leak_dynamics_summary,mass_balance,far_field_axis,far_field_angular,line_of_sight_columns,signatures,gates}.csv`.
- **Figures and fields:** `outputs/figures/{leak_dynamics,jet_verification}.png` and `outputs/jet/d<D>mm_<key>/`.
