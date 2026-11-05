# Lumped Thermal Model Sheet

The G1-26 model selection: a two-node lumped thermal model of the target, its derivation, the status of every coefficient, and which of its quantities any consumer may read. The experiment that validates it is `lumped_thermal_v1` under `research/studies/materials_radiometry/protocols/lumped_thermal_v1.md`; every value lives in `config/experiments/lumped_thermal_v1.yaml` or in that run's reports, never on this page.

## Contents

- [1. Scope](#1-scope)
- [2. Derivation](#2-derivation)
- [3. Coefficients](#3-coefficients)
- [4. Numerics](#4-numerics)
- [5. Channels](#5-channels)
- [6. Limitations](#6-limitations)
- [7. Where It Lives](#7-where-it-lives)

## 1. Scope

- **Selected:** two uniform-temperature nodes, the sunshield in sunlight and the telescope assembly in its shadow, joined by one leak conductance, each radiating to the deep-space sink.
- **Purpose:** a physically causal thermal signal for the temporal fault families of G1-24, in place of random numbers attached to images.
- **Not selected:** the five-layer steady stack of `thermal_optics_v1` stays the reference for layer ordering and venting; the lumped model is its transient, two-temperature summary, not a replacement.

## 2. Derivation

- **Heat equation:** rho c_p dT/dt = div(k grad T) + q_v inside a body.
- **Radiative boundary:** q_surface = alpha G_solar minus epsilon sigma (T^4 minus T_space^4) at the exterior.
- **Lumped capacitance:** where the Biot number is small, the temperature inside a body is uniform; integrating over the volume and applying the divergence theorem turns the partial differential equation into C dT/dt = sum of inflows minus sum of outflows, with C = m c_p. The sunshield membranes and the conductive structure are the note's justification for the small Biot number.
- **Sunshield node:** C_s dT_s/dt = alpha_s A_s G_solar minus epsilon_s sigma A_s (T_s^4 minus T_space^4) minus K_leak (T_s minus T_t).
- **Telescope node:** C_t dT_t/dt = K_leak (T_s minus T_t) minus epsilon_t sigma A_t (T_t^4 minus T_space^4).
- **Source:** our derivation note, JWST Thermal Simulation Package, retained at `records/runs/materials_radiometry/derivations/lumped_thermal_derivation_note_v1.pdf` (sha256 `264f399da1d46702fcaaaa943429be3af7989a1a54099ae15008c63c7365f292`, provenance in `lumped_thermal_sources_v1.json` beside it); the equations above are its sections 1 to 5, implemented in `src/dtlib/thermal.py` as `TwoNodeParams`, `two_node_flows` and the integrators.

## 3. Coefficients

- **Solar flux:** `LT_SOLAR_FLUX_W_M2`, cited (IAU 2015 B3 at one astronomical unit). The target sits near L2, slightly farther from the Sun; because the absorptivity is fitted, a flux change moves the fitted absorptivity, not the steady temperatures.
- **Sink temperature:** `LT_SINK_K`, cited (cosmic background).
- **Areas, emissivities, capacities:** `LT_AREA_*`, `LT_EMISSIVITY_*`, `LT_CAPACITY_*`, engineering estimates from the derivation note's section 6. None is a measured JWST property.
- **Targets:** `LT_TARGET_SUNSHIELD_K` and `LT_TARGET_TELESCOPE_K`, the documented hot-side and cold-side operating temperatures stated in NASA's [How Does Webb Stay Cold?](https://science.nasa.gov/mission/webb/science-overview/science-explainers/how-does-webb-stay-cold/) and shown in NASA's [two-sides-of-Webb graphic](https://www.nasa.gov/wp-content/uploads/2016/06/image3sunshieldhotcold.jpg), which the note reproduces and which is retained beside it as `lumped_thermal_two_sides_of_webb.jpg`; calibration targets, not measurements of this model.
- **Sunshield absorptivity and leak conductance:** fitted. `calibrate_two_node` derives both in closed form so the targets are the exact steady state; the derivation note's typed tuned values are this fit rounded. Because the fit forces the targets, reproducing them is not validation; the protocol's gates are energy balance, timestep convergence and analytic fixtures.

## 4. Numerics

- **Integrator:** explicit Euler at the note's step, as a compiled ordered loop, carrying a compensated running net energy for the ledger.
- **Stability:** the step is refused at or above twice the fastest node time constant, the explicit-Euler limit read from the linearised Jacobian at the initial and steady states.
- **Reference:** Radau at tight tolerance, with absorbed, radiated and net energy integrated as extra state, integrated once on the union of every scored time.
- **Scoring grid:** Euler's error lives in the sunshield transient of the first minutes, so every trajectory is scored at every step through a transient window and at the long cadence after it; each cadence is refused above a fraction of the time constant of the node it resolves, and the window must end after the departure has decayed (criterion LT-06).
- **Energy balance:** Euler's stored energy is scored against the exchange the reference integrates continuously. Euler's own ledger is an identity of its update, the leak cancelling between the two nodes, so it measures roundoff only and is reported as such.
- **Usable steps:** the run's `reports/convergence.csv` marks each ladder step that meets the bar under both the full-horizon and the transient-window characteristic energies, and `reports/run_summary.json` carries the largest such step (`bar_max_dt_s`); a consumer stepping the model faster than that, or through a fault-driven sunshield transient on a coarser step, is outside what this run validates.
- **Time constants:** the sunshield settles in minutes and the telescope in months, so a mission episode of hours sees the telescope effectively frozen unless a fault perturbs it; the run reports both constants.

## 5. Channels

- **Quantities:** both node temperatures, absorbed solar power, both radiated powers and the leak power.
- **Access:** all are target-internal. Under the frozen mission contract's observation-access matrix, `target_internal_telemetry` is `cooperative_link`: readable only in an experiment that declares a modeled cooperative data link, and reported separately and named as such. Everywhere else they are truth only.
- **Inspector measurement:** none. No inspector-mounted sensor measures these node temperatures. Inspector specification v1.1 adds an 8 to 14 um LWIR camera as a separately configured capability; it images the radiance of the surfaces in its field of view through its own sensor model and does not read the lumped node states.

## 6. Limitations

- **Two temperatures:** the model resolves no gradient across the sunshield layers or across the optics; the five-layer stack covers layer ordering.
- **No attitude or epoch dependence:** the solar input is constant; sun angle, eclipse and epoch flux enter only when the G1-10S environment module drives the flux.
- **Fitted coefficients:** absorptivity and leak are fits to two public operating temperatures. Transient speed depends on the estimated capacities, which no measurement constrains.
- **Validity:** mission-performance claims may not rest on this channel until G1-26 records its validation and inclusion decision; the mission contract's thermal row states the same.

## 7. Where It Lives

- **Code:** `src/dtlib/thermal.py`; tests in `tests/test_thermal.py`.
- **Configuration:** `config/experiments/lumped_thermal_v1.yaml`.
- **Protocol and experiment:** `research/studies/materials_radiometry/protocols/lumped_thermal_v1.md`, `research/studies/materials_radiometry/experiments/lumped_thermal_v1.yaml`.
- **Notebook and submit path:** `notebooks/experiments/materials_radiometry/lumped_thermal_v1.py`, `sbatch/run_lumped_thermal.sbatch`.
- **Evidence:** the executed proof set under `docs/notebooks/` and the sealed record under `records/runs/materials_radiometry/`; the first proof set, `lumped_thermal_v1_full_8cd611`, is superseded because it scored on a grid that missed the transient (protocol section 6).
- **Sources:** `records/runs/materials_radiometry/derivations/lumped_thermal_sources_v1.json` and the two files it lists.
