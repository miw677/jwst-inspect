# Lumped Thermal Model Finding

G1-26 needs a thermal signal that a temporal fault can drive causally, so the fault families of G1-24 carry physics rather than random numbers. Our team selected a two-node lumped model of the sunshield and the telescope assembly and validated it against energy balance, timestep convergence and analytic fixtures. This finding records what the sealed runs establish and what they leave outside the validated envelope; every number is read from the record named beside it.

## Contents

- [1. Answer](#1-answer)
- [2. What Was Run](#2-what-was-run)
- [3. Acceptance](#3-acceptance)
- [4. Reproduction](#4-reproduction)
- [5. Validity Envelope](#5-validity-envelope)
- [6. Status](#6-status)
- [7. Evidence](#7-evidence)

## 1. Answer

- **The model closes and converges within the preregistered bar.** On a grid that resolves the sunshield transient, explicit Euler at the derivation note's 1 s step departs from the reference by 2.99e-04 of the transient window's characteristic energy, against the G1-26 bar of 0.01 (criterion LT-04, `reports/run_summary.json` key `note_departure_window_fraction`).
- **It converges at first order:** the finest step pair has observed order 1.0019 and the coarsest pair 1.2029 (`reports/convergence.csv`).
- **Steps up to 16 s meet the bar and 64 s misses it** (`bar_max_dt_s`, `first_miss_dt_s`), so a consumer stepping the model coarser than 16 s is outside what the run validates.
- **An independent reproduction agrees exactly.** Michal Maciejewski's run under his own account returns the same trajectory tables, channel table and acceptance values as the run of record (section 4).

## 2. What Was Run

- **Model:** two uniform-temperature nodes, sunshield in sunlight and telescope in its shadow, joined by one leak conductance and each radiating to the deep-space sink; derivation, coefficients and channels in `docs/methods/lumped_thermal_model_sheet.md`.
- **Protocol:** `research/studies/materials_radiometry/protocols/lumped_thermal_v1.md`; experiment record `research/studies/materials_radiometry/experiments/lumped_thermal_v1.yaml`; knobs `config/experiments/lumped_thermal_v1.yaml`; code `src/dtlib/thermal.py`.
- **Run of record:** attempt `lumped_thermal_v1__20261001T083710Z__apmc5__7a6ab9`, run `20261001T083815Z_lumped_thermal_v1_full`, Slurm job 9172 on the `cpu` partition, commit a74c761a, clean; proof set `docs/notebooks/lumped_thermal_v1_full_7a6ab9`.
- **Reproduction:** attempt `lumped_thermal_v1__20261005T210042Z__mmaciejewski__d9e2a6`, run `20261005T210147Z_lumped_thermal_v1_full`, Slurm job 10905, commit bd640c69, clean.

## 3. Acceptance

The run of record passes 6 of 6 criteria (`reports/acceptance.json`):

- **LT-01 steady state:** the derived coefficients make the documented targets an exact steady state; closure 0.00e+00 against 1e-09, fitted absorptivity 0.548419 and leak 0.010426 W/K.
- **LT-02 radiative cooling:** the isolated node matches its closed form to 2.36e-11 relative error against 1e-08.
- **LT-03 linearised response:** a small offset follows the exact linear response to 1.08e-07 K against 1e-06 K.
- **LT-04 transient bar:** departure and stored-energy exchange at the 1 s step within 0.01 under both the full-horizon and the transient-window characteristic energies; Euler converges at first order.
- **LT-05 channels:** all six thermal quantities are classified against the frozen observation-access matrix as `cooperative_link`; none is an inspector measurement (`reports/channels.csv`).
- **LT-06 resolving grid:** the dense cadence of 1 s sits under the sunshield limit of 15.49 s and the long cadence of 6400 s under the telescope limit; the window ends after the departure has decayed, with a tail ratio of 4.14e-05 against 0.01.

## 4. Reproduction

- **Byte-identical science tables:** `tables/cold_run_trajectory.csv`, `tables/transient_departure.csv` and `reports/channels.csv` of the reproduction have the same sha256 as the run of record.
- **Identical acceptance values:** every criterion of the reproduction prints the same measured string as the run of record.
- **What differs, and why:** `reports/calibration.json` and `reports/resolved_config.yaml` differ only in run id and in the config hash, which covers two path knobs (the contract path in the member's clone and the run output folder); `reports/convergence.csv` differs only in the integrator wall-time column.
- **Who checked it:** the comparison was recomputed from both sealed copies on October 8, not taken from the reproducing session's log.

## 5. Validity Envelope

- **Fitted by construction:** absorptivity and leak are fitted so the two public operating temperatures are the steady state, so reproducing those temperatures is not validation; the gates are energy balance, convergence and the analytic fixtures (claims registry C-19).
- **Engineering estimates:** areas, emissivities and capacities come from the derivation note, so transient speed rests on estimated capacities that no measurement constrains.
- **Two temperatures only:** no gradient across the sunshield layers or the optics; the five-layer stack of `thermal_optics_v1` stays the reference for layer ordering.
- **Constant solar input:** sun angle, eclipse and epoch flux enter only when the environment module drives the flux.
- **Step limit:** 16 s is the largest validated step.
- **Access:** the temperatures and powers are target-internal; a deployed policy reads them only in an experiment that declares a modeled cooperative data link. The inspector's LWIR camera, a separately configured capability, images surface radiance and does not read these node states.

## 6. Status

- **Plan label:** accepted against new bar for the G1-26 model selection and validation fixtures.
- **Not yet decided:** inclusion of the thermal channel in the scientific content candidate is the October 23 decision; until it is recorded, mission-performance claims may not rest on this channel.
- **Superseded runs:** `8cd611` scored every trajectory at 6400 s and missed the transient (protocol section 6); `da52dd` matches 7a6ab9 to every printed digit and is superseded by the transient figure's title only.

## 7. Evidence

- **Run of record:** `records/runs/materials_radiometry/lumped_thermal_v1__20261001T083710Z__apmc5__7a6ab9`, `seal.json` manifest sha256 `cd481f44`; reports and tables under `attempt/outputs/runs/20261001T083815Z_lumped_thermal_v1_full/`.
- **Reproduction:** `records/runs/materials_radiometry/lumped_thermal_v1__20261005T210042Z__mmaciejewski__d9e2a6`, manifest sha256 `c938d023`.
- **Derivation sources:** `records/runs/materials_radiometry/derivations/lumped_thermal_derivation_note_v1.pdf`, `lumped_thermal_sources_v1.json` and `lumped_thermal_two_sides_of_webb.jpg`.
- **Claims:** C-18 and C-19 in `research/claims_registry_v1.yaml`, hypothesis H-06.
- **Published package:** `/data/shared/assets/digital_twin/thermal_model/`, version v1.
