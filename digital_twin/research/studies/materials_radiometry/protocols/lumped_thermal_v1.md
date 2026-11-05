# Lumped Thermal Protocol V1

We select the G1-26 thermal model: two lumped nodes, the sunshield in sunlight and the telescope in its shadow, joined by one leak conductance and each radiating to the deep-space sink. The model follows our derivation note (heat equation, radiative boundary, lumped-capacitance reduction, two coupled ordinary differential equations) and is gated on energy balance, timestep convergence and analytic fixtures, never on reproducing the temperatures it was calibrated to.

## Contents

- [1. Hypothesis](#1-hypothesis)
- [2. Conditions](#2-conditions)
- [3. Metrics](#3-metrics)
- [4. Acceptance](#4-acceptance)
- [5. Evidence](#5-evidence)
- [6. Revisions](#6-revisions)

## 1. Hypothesis

A two-node lumped model whose sunshield absorptivity and leak conductance are derived so that the documented hot-side and cold-side operating temperatures are its exact steady state, integrated with the derivation note's explicit Euler step, conserves energy and converges to a stiff implicit reference within the G1-26 bar of 1 percent of the characteristic energy over the full settling horizon, and reproduces two analytic fixtures: isolated radiative cooling and the linearised small-signal response about equilibrium.

## 2. Conditions

- **Derivation:** lumped capacitance holds where the Biot number is small; the sunshield membranes and the conductive structure are the note's justification. Each node is spatially uniform; conduction inside a node is not modelled.
- **Inputs:** areas, emissivities and heat capacities are engineering estimates from the derivation note, labelled as such. The solar flux and the sink temperature are knobs with cited sources.
- **Calibration:** the documented hot-side and cold-side temperatures are targets. Absorptivity and leak conductance are derived from them in code, so the steady state reproduces the targets by construction. Hitting the targets is therefore not evidence; the gates below are.
- **Integration:** explicit Euler at the note's step, refused at or above its stability limit; a Radau reference at tight tolerance; a timestep ladder across the step sizes the stability limit admits.
- **Channels:** every temperature this model produces is classified against the frozen mission contract's observation-access matrix.

## 3. Metrics

- **Steady-state closure:** absorbed solar power equals total radiated power at the solved steady state.
- **Energy balance:** Euler's stored-energy change against the net exchange the reference integrates continuously, at every scored time, over the characteristic energy (each node's capacity times its temperature swing, summed). Euler's own ledger (stored energy against its summed net power) is an algebraic identity of the explicit update, so it is kept as a roundoff check and never carries the energy-balance claim.
- **Scoring grid:** every trajectory is recorded at every step (at least every `LT_DENSE_RECORD_S`) through a transient window at the start and at the long cadence after it. Each cadence must sit under `LT_RESOLVE_FRACTION` of the time constant of the node it resolves, the sunshield for the window and the hot-side run and the telescope for the long cadence, and each rung's departure at the end of the window must have fallen below `LT_WINDOW_TAIL_FRACTION` of its peak.
- **Timestep convergence:** the largest node-energy departure of each Euler step size from the reference on that grid, over two characteristic energies, the full horizon's and the transient window's own; the observed convergence order between the two finest rungs, where the method is in its asymptotic range; the local order of every rung pair, which shows where steps near the stability limit leave that range; and the step range that meets the bar under both energies.
- **Analytic fixtures:** the isolated node against its closed-form radiative cooling curve; a small offset from equilibrium against the Jacobian's exact linear response.
- **Settling:** the telescope's remaining distance from steady state at the end of the horizon.

## 4. Acceptance

- The departure through the transient (under both characteristic energies) and the energy-balance residual at the note's step lie within the preregistered 1 percent of characteristic energy, and the scoring grid resolves the sunshield transient; the finest-pair Euler order is first order within tolerance; both analytic fixtures agree within their knob tolerances; steady-state closure holds to solver precision. A failure is reported with its measured deficit, and an estimated coefficient stays labelled an estimate.

## 5. Evidence

- Terminal attempts seal under `records/runs/materials_radiometry/<attempt_id>/`; trajectories, ledgers, the convergence table, the channel table and figure sidecars ride in the run tree.

## 6. Revisions

- **September 29, 2026:** first version; attempt `lumped_thermal_v1__20260929T162447Z__mmaciejewski__8cd611` (CPU job 8443) ran under it and is sealed.
- **October 1, 2026, after review 160 on request 112:** the 8cd611 run recorded every trajectory, the ladder included, every 6400 s, while the sunshield time constant is 155 s and Euler's error peaks about 11 minutes in. Its departures (5.27e-09 at the note's step) therefore measured the slow telescope approach and missed the transient, about four orders of magnitude below the resolved value, and its 1.63 coarsest-pair order came from the same blind spot. Its energy ledger was the Euler identity, which measures roundoff. The run now scores on the resolving grid of section 3, reports departure under the full-horizon and the transient-window characteristic energies, scores energy balance against the reference's integrated exchange, and gates the grid itself as criterion LT-06; the hot-side run's cadence moves from 16 s, just above the sunshield limit, to every step. The bar, the coefficients, the fixtures and criteria LT-01 to LT-05 are unchanged in meaning; the new attempt supersedes 8cd611, whose record stays sealed.
- **October 1, 2026, run of record:** attempt `lumped_thermal_v1__20261001T083710Z__apmc5__7a6ab9` (CPU job 9172 at `a74c761a`, clean, green 6/6) is sealed with proof set `docs/notebooks/lumped_thermal_v1_full_7a6ab9`. Attempt `da52dd` (job 9169 at `c590a861`) measured the same values to every printed digit and is sealed as superseded by the transient figure's title only.
- **October 1, 2026, sources:** the derivation note and the NASA graphic behind the two targets are retained at `records/runs/materials_radiometry/derivations/lumped_thermal_derivation_note_v1.pdf` and `lumped_thermal_two_sides_of_webb.jpg`, with sha256 and retrieval in `lumped_thermal_sources_v1.json`.
