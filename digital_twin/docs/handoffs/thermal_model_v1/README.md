# Thermal Model v1

The G1-26 thermal model of the JWST digital twin, published by our team (Digital Twin) so Group 2 and Group 3 can drive and read a physically causal thermal state instead of random numbers attached to images. It is a two-node lumped model of the sunshield and the telescope assembly, validated against energy balance, timestep convergence and analytic fixtures, and reproduced under a second account.

## Contents

- [1. What Is Published](#1-what-is-published)
- [2. The Model](#2-the-model)
- [3. Channels And Access](#3-channels-and-access)
- [4. Validity Envelope](#4-validity-envelope)
- [5. Using It](#5-using-it)
- [6. Reproducing It](#6-reproducing-it)

## 1. What Is Published

- **`model_sheet.md`:** the derivation, every coefficient and its status (cited, engineering estimate or fitted), the numerics and the limitations.
- **`finding.md`:** what the sealed runs establish, the reproduction and the envelope outside which the model is not validated.
- **`run_of_record/`:** the reports, tables and figures of the run of record, each verified against its sealed record's manifest: `reports/acceptance.json`, `calibration.json`, `convergence.csv`, `channels.csv`, `run_summary.json`, the trajectory and transient tables and the response figures with their sidecars.
- **`notebook/`:** the executed proof set of the run of record (`ipynb`, HTML, PDF, manifest).
- **`code/` and `config/`:** `thermal.py` (the model and integrators), the notebook source and its knob file, exactly as the commit in `REPRODUCE.json` holds them.
- **`protocol/`:** the experiment protocol, including why the first run was superseded.
- **`sources/`:** the derivation note, its source record and the NASA two-sides-of-Webb graphic the targets come from.
- **`SOURCES.csv` and `REPRODUCE.json`:** every file's origin and sha256, and the commit, entry point and sealed run of record.

## 2. The Model

- **Nodes:** the sunshield in sunlight and the telescope assembly in its shadow, each at one uniform temperature, joined by one leak conductance and each radiating to the deep-space sink.
- **Equations:** `C_s dT_s/dt = alpha_s A_s G - eps_s sigma A_s (T_s^4 - T_sink^4) - K_leak (T_s - T_t)` and `C_t dT_t/dt = K_leak (T_s - T_t) - eps_t sigma A_t (T_t^4 - T_sink^4)`.
- **Coefficients:** solar flux and sink temperature are cited; areas, emissivities and capacities are engineering estimates; absorptivity and leak are fitted so the documented operating temperatures are the exact steady state. `model_sheet.md` section 3 lists each one.
- **Integrator:** explicit Euler, refused at or above the explicit stability limit, scored against a tight Radau reference through the sunshield transient.

## 3. Channels And Access

- **Quantities:** `t_sunshield_k`, `t_telescope_k`, `q_solar_w`, `q_rad_sunshield_w`, `q_rad_telescope_w`, `q_leak_w`, as listed in `run_of_record/reports/channels.csv`.
- **Access:** every channel is target-internal telemetry. A deployed policy may read it only in an experiment that declares a modeled cooperative data link, reported separately and named as such; everywhere else it is truth only.
- **No inspector measurement:** no inspector-mounted sensor reads these node states. The inspector's LWIR camera of specification v1.1 images surface radiance through its own sensor model.

## 4. Validity Envelope

- **Validated step:** up to 16 s; 64 s is the first step that misses the 1 percent bar (`run_of_record/reports/run_summary.json`, `bar_max_dt_s` and `first_miss_dt_s`).
- **Two temperatures only:** no gradient across the sunshield layers or the optics.
- **Constant solar input:** sun angle, eclipse and epoch flux are not modeled here.
- **Transient speed** rests on estimated capacities that no measurement constrains.
- **Inclusion:** whether the thermal channel enters the scientific content candidate is decided October 23; until then no mission-performance claim rests on it.

## 5. Using It

- **Read the model from this copy:** `code/thermal.py` carries `TwoNodeParams`, `calibrate_two_node`, `two_node_flows` and the integrators; it imports only numpy, numba and scipy.
- **Drive a fault through it:** change the absorbed solar power or a node coupling for the fault's duration and integrate at a step no larger than 16 s; keep the healthy counterfactual on the same step.
- **Record what you used:** this version path, its `PUBLICATION.json` `manifest_sha256`, and the step you integrated at.

## 6. Reproducing It

- **Rerun the experiment:** the `entry_point` in `REPRODUCE.json` clones the repository at the commit, allocates an attempt and submits `sbatch/run_lumped_thermal.sbatch` on the `cpu` partition; the run takes about a minute and writes the same tables byte for byte.
- **Rebuild this bundle:** `python tools/build_thermal_model_package.py` with the arguments `REPRODUCE.json` records.
- **Compare:** the trajectory tables, `channels.csv` and every acceptance value must match `run_of_record/`; `calibration.json`, `convergence.csv` and `resolved_config.yaml` differ only in run id, the config hash of the path knobs and the integrator wall time.
