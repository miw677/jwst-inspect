# Isaac Sim Emission Probe Protocol V1

We record whether the pinned Isaac Sim offers the route the fault pack plan names for the LWIR camera, temperature encoded as emission and read through the `PtSelfIllumination` AOV with a sensor processing graph, before any thermal capture is built on it.

## Contents

- [1. Hypothesis](#1-hypothesis)
- [2. Conditions](#2-conditions)
- [3. Metrics](#3-metrics)
- [4. Acceptance](#4-acceptance)
- [5. Evidence](#5-evidence)

## 1. Hypothesis

The pinned container names a self-illumination AOV, reads it out under path tracing on an emissive surface, and ships sensor processing graph nodes a thermal channel could use.

## 2. Conditions

- **Image:** the pinned Isaac Sim 6.1.0 container, run as a job step inside a GPU allocation, headless, path tracing.
- **Scene:** one emissive sphere and one camera; nothing from the target scenes.

## 3. Metrics

- **Static:** occurrences of each searched name in the shipped extension trees, and the sensor OmniGraph node files.
- **Runtime:** registered annotators, OmniGraph node types and sensor extensions, and the AOV readout (shape, range, nonzero fraction on the emitter).

## 4. Acceptance

- The probe completes and records each finding; it builds no graph. A missing or empty AOV is a recorded result, not a failure of the probe.

## 5. Evidence

- The attempt's `outputs/isaac_emission_probe.json`, the container log and the Slurm log.
