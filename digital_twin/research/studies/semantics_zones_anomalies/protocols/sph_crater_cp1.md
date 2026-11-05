# SPH Crater Checkpoint Protocol

## Contents

- [1. Hypothesis](#1-hypothesis)
- [2. Conditions](#2-conditions)
- [3. Metrics](#3-metrics)
- [4. Acceptance](#4-acceptance)
- [5. Evidence](#5-evidence)

## 1. Hypothesis

A GPU hydrocode with material models built only from public shock and strength data reproduces the measured shock state of beryllium and gives a crater for the Heaney et al. latex condition and for the C3 strike energy that can be compared, number for number, with the laboratory SEM measurements and the C3 wavefront record.

## 2. Conditions

- **Solver:** miluphcuda at a pinned commit, solid mechanics with von Mises plasticity and tabulated Mie-Grueneisen materials, built by `tools/build_miluphcuda.sh crater`. The solid energy term carries a sign fix (`energy_sign.patch`), verified here.
- **Verification:** a beryllium flyer on a beryllium slab; the shocked state is compared with the Rankine-Hugoniot state of the LASL fit.
- **Test condition:** a 0.75 um latex sphere (Styrolux model) at the middle of 11.5 to 12.5 km/s, normal to a beryllium hemisphere under 120 nm gold and a 200 nm oxide, over a particle-spacing ladder.
- **C3 energy:** a fused-silica impactor carrying the JWST team's hydrocode estimate of the C3 energy at 20 km/s into a beryllium half-space.
- **Timing:** every run ends when the first release from the domain boundary returns to the impact point.

## 3. Metrics

- **Planar:** relative pressure, particle velocity, density and energy differences to Rankine-Hugoniot.
- **Craters:** depth and diameter at the original surface, rim, coating displacement diameter, oxide damage diameter against a tension threshold.
- **C3:** reflected wavefront error the crater adds over one segment, against the part of the C3 change that commanding could not remove.
- **Cost:** particles, steps, wall time and device use per run.

## 4. Acceptance

- The planar state within 2 percent in pressure and particle velocity, 1 percent in density and 10 percent in energy; every run conserving energy within 1 percent; every laboratory and flight comparison reported with its numbers. The owner decides at checkpoint CP1 whether the crater ladder proceeds.

## 5. Evidence

- Terminal attempts seal under `records/runs/semantics_zones_anomalies/<attempt_id>/`; the executed notebook, HTML and PDF form the proof set.
