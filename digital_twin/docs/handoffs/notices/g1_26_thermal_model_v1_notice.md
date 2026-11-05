# G1-26 Notice: Thermal Model v1 Is Published

Our Group 1 notice for the G1-26 thermal model. The two-node lumped thermal model of the sunshield and the telescope assembly is published as `thermal_model/v1`. This notice says what it holds, what a consumer must do with it, and what it does not claim.

## Contents

- [1. Recipients](#1-recipients)
- [2. What Is Published](#2-what-is-published)
- [3. What A Consumer Must Do](#3-what-a-consumer-must-do)
- [4. What It Does Not Claim](#4-what-it-does-not-claim)
- [5. Evidence](#5-evidence)

## 1. Recipients

- **Group 2, Benchmark:** Chi Chun Siu, for the telemetry parameters, and Yaimara Gonzalez Pineiro, for diagnostic use in the temporal fault families.
- **Group 3, Autonomous Inspection:** Jonathan Cirone, for the validated telemetry parameters.
- **Publication completes the handoff** (D-apmc5-133); a recipient who finds a problem reports it, and we answer with a new version.

## 2. What Is Published

- **Location:** `/data/shared/assets/digital_twin/thermal_model/versions/v1/`, with `REPRODUCE.json` naming the merge commit and the sealed run of record `lumped_thermal_v1__20261001T083710Z__apmc5__7a6ab9` (job 9172, 6 of 6 criteria).
- **Contents:** the model sheet, the finding, the run of record's reports, tables and figures, the executed notebook, the model code and its knobs, the protocol and the derivation sources.

## 3. What A Consumer Must Do

- **Step at 16 s or finer.** The explicit integrator meets the 1 percent bar up to a 16 s step and misses it at 64 s.
- **Treat every channel as truth unless a cooperative link is declared.** The six thermal quantities are target-internal telemetry under the frozen observation-access matrix.
- **Keep a healthy counterfactual** on the same step when a fault perturbs the model.

## 4. What It Does Not Claim

- **No measured spacecraft property.** Areas, emissivities and capacities are engineering estimates; absorptivity and leak are fitted to two public operating temperatures, so reproducing them is not validation.
- **No layer gradients, attitude or epoch dependence.**
- **No inclusion yet.** The thermal channel's inclusion in the scientific content candidate is decided October 23.

## 5. Evidence

- **Sealed records:** `/data/groups/digital_twin/records/runs/materials_radiometry/lumped_thermal_v1__20261001T083710Z__apmc5__7a6ab9/` and its reproduction `lumped_thermal_v1__20261005T210042Z__mmaciejewski__d9e2a6/`.
- **Proof set:** `docs/notebooks/lumped_thermal_v1_full_7a6ab9/`.
- **Finding:** `research/studies/materials_radiometry/findings/lumped_thermal_v1.md`.
