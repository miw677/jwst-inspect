# Inspector Faults Protocol

## Contents

- [1. Hypothesis](#1-hypothesis)
- [2. Conditions](#2-conditions)
- [3. Metrics](#3-metrics)
- [4. Acceptance](#4-acceptance)
- [5. Evidence](#5-evidence)

## 1. Hypothesis

The inspector's temporal faults can be stated with physical severities from flight and laboratory records: star tracker loss of track from the exclusion geometry along recorded encounters, anomaly outcomes from the in-flight review, straylight from the Aqua lightshade, valve and seal-leak thrust faults from Starling and CryoSat, and Li-ion fade from the NASA PCoE cells. Each derivation reproduces the published numbers it comes from.

## 2. Conditions

- **Encounters:** the whole recorded JWST and Roman native_observatory_v1 encounters, sampled at the tracker update rate.
- **Tracker:** the Ball CT-602 Sun and Moon exclusion as specified and as flown on Aqua, with the CT-601 field, acquisition time and tracking-rate limits; Earth and the sunlit target take the Moon's value; every direction on the sphere is evaluated and one boresight is chosen by a stated rule.
- **Anomalies:** a GPU census drawn from the Lagadec outcome fractions.
- **Leak:** the Starling mass rate times the ideal-gas sonic speed of R-236fa from the NIST heat-capacity ratio and molar mass, the paper's own exit model; the inspector's nitrogen leak at the Starling and CryoSat rates, flown open loop along the recorded attitude.
- **Valves:** closed-loop replays from a seeded survey checkpoint with one nozzle closed, one nozzle and every nozzle at the Starling fraction.
- **Battery:** per-cell power-law fits of capacity fade and resistance growth, a seeded quarter of the cells held out.

## 3. Metrics

- **Geometry:** recomputed camera solar elongation against the value the encounter recorded.
- **Tracker:** outage fraction, count and longest outage per boresight, condition and target.
- **Leak:** force from the mass rate against the published force; daily loss from the published force against the published range.
- **Census:** sampled class fractions against the Lagadec fractions, in standard errors.
- **Battery:** the share of held-out cells whose end-of-test value lies inside the envelope of same-temperature fits.

## 4. Acceptance

- **Geometry:** agreement within the CT-601 per-update angular accuracy, each body moved to its step epoch.
- **Leak:** relative force error within the half-width of the published daily-loss range over its midpoint, and the daily loss inside the range.
- **Census:** every fraction within three standard errors.
- **Battery:** held-out coverage no lower than the exchangeable expectation (m - 1) / (m + 1) minus three binomial standard errors.

## 5. Evidence

- **Tables:** `outputs/tables/{geometry_check,outage_runs,starling_leak,anomaly_census,stuck_valves,pcoe_holdout,gates}.csv`.
- **Figures:** `outputs/figures/{outage_maps,dropout_timelines,anomaly_timelines,thrust_fault_trajectory,pcoe_fade_impedance,compute_usage}.png` with sidecars.
- **Registries:** `outputs/registries/<target>/temporal_faults_v2.yaml`.
