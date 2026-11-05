# Impact Environment Protocol

## Contents

- [1. Hypothesis](#1-hypothesis)
- [2. Conditions](#2-conditions)
- [3. Metrics](#3-metrics)
- [4. Acceptance](#4-acceptance)
- [5. Evidence](#5-evidence)

## 1. Hypothesis

The Grün interplanetary flux with the TM 4527 speed and density distributions, vector-summed with the spacecraft velocity as TM 4527 prescribes and fitted to the flight record, the Moorhead et al. seventeen-month count above their to-date threshold, is correctly shaped if the largest recorded impact energy falls inside the largest-energy distribution of that many draws. The Rigby et al. count and the share of the seventeen-month count in the first six months are reported beside it; the normalisation removes the absolute flux from the test.

## 2. Conditions

- **Flux:** TM 4527 equation 7-4 below its 10 g validity, with the Earth shielding and focusing factors of equations 7-5 and 7-6 at the trajectory's distance from Earth.
- **Speed and direction:** TM 4527 equation 7-3, isotropic in an Earth-fixed frame, read as an impact-flux distribution and vector-summed with the spacecraft velocity relative to Earth from the JPL Horizons states.
- **Mass and density:** the Grün tail above the threshold energy at each relative speed, and the three TM 4527 density steps.
- **Surface:** a one-sided surface of each normal on a Fibonacci sphere in the ram frame, with the exposed area from each target's config: the measured JWST unobscured area, and the Roman full disk as an upper bound.
- **Attitude:** every pointing (the Moorhead et al. Cycle 1 statement), pointings outside the 75 degree avoidance zone for JWST, and the ram-facing and anti-ram normals as bounds.
- **Normalisation:** one scale factor on the isotropic-pointing JWST rate so that it predicts the Moorhead et al. seventeen-month count above the threshold the normalisation knob selects: their to-date threshold by default, their first-months threshold, or the energy threshold knob; the notebook prints which route it used and the exact Poisson interval of the factor.
- **Window:** the start of the seventeen-month window is not stated in the source, so it is bracketed from launch to the end of commissioning and marked unsourced; its end is a stated gap.
- **Roman:** carries the JWST scale factor on its own exposed area as a proxy, because no Roman count exists.

## 3. Metrics

- **Speed checks:** the mean of equation 7-3 and the tumbling-surface means against the values TM 4527 states.
- **Un-normalised rows:** the raw Grün prediction over the Rigby et al. window and the Moorhead et al. windows, kept as the absolute-flux record.
- **Gate A, reported:** the normalised prediction over the Rigby et al. window against the exact Poisson interval of its observed count; the window is nested in the normalisation window and the Rigby et al. threshold is unsourced, so the row does not gate.
- **Gate B, reported:** the normalised prediction over the first six months against the Moorhead et al. first-months count, read as a detection-completeness finding rather than a stationarity test; the row does not gate.
- **Gate C, gating:** the distribution of the largest energy among the seventeen-month count of impacts drawn from the normalised spectrum, with the quantile at which the largest recorded energy falls and the mass of the distribution inside the Moorhead et al. range; held out from the normalisation, which uses the count only.
- **Recurrence and bands:** normalised impacts per year above each energy, JWST on its own factor and Roman on the JWST proxy; severity bands are the energy exceeded once per each recurrence the band knob lists, with the factor interval carried through, and exposure is the chance of at least one band impact in a contract episode horizon.
- **Samples:** mass, speed, incidence, density and size of impactors above the threshold, keyed by global id.

## 4. Acceptance

- **Gate C:** the largest recorded energy falls inside the central interval of the largest-energy distribution at the confidence knob, at both ends of the window bracket; it is the only gating row.
- **Gates A and B:** reported with their intervals and never gate.
- **Misses:** a miss is reported with its numbers and never tuned.
- **Construction:** every value is a catalog fact, a target config entry or a documented knob; the window-start bracket is the one unsourced input and is named as a gap.

## 5. Evidence

- **Tables:** `outputs/tables/{gate_unnormalised,moorhead_comparison,normalisation,window,gate_a,gate_b,gate_c,max_energy_cdf,recurrence,bands,episode_exposure,exceedance_curves,speed_checks,rate_cost,sample_summary,gaps,gates,gates_reported}.csv`.
- **Figures and samples:** `outputs/figures/{gates,exceedance,pointing_map,impactors,gruen_flux,speed_distribution,trajectories,compute_usage}.png` and `outputs/samples/*.parquet`.
- **Severity:** `outputs/severity/{target}_impact_severity_v3.yaml`, proposed and copied to `config/targets/{target}/impact_severity_v3.yaml`.
