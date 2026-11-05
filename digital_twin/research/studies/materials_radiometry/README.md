# Materials And Radiometry

This study owns future experiments for one scientific question. Weeks are navigation, not payload owners.

## Contents

- [1. Question](#1-question)
- [2. Protocols](#2-protocols)
- [3. Experiments](#3-experiments)
- [4. Findings](#4-findings)

## 1. Question

State the next accepted question in a protocol before opening an attempt. Do not treat a calendar week as the question.

## 2. Protocols

Author protocols under `protocols/` as they are ratified. An empty protocol directory means no new protocol is accepted yet.

- **`protocols/measured_materials_v1.md`:** the weeks 1 to 6 measured-material method adapted as a study-owned stage of the target build; experiment `experiments/measured_materials_v1.yaml`.
- **`protocols/measured_optics_v2.md`:** G1-11S, how justified coating and surface detail change rendered appearance, and the render noise floor that sets the release-gate glare tolerance; experiment `experiments/measured_optics_v2.yaml`.
- **`protocols/measured_optics_jwst_v3_v1.md`:** G1-11S reopened, the v2 families carried onto JWST v3 through a class-to-material family map, with the overcoat checked against the published OTE throughput and the rip-stop width measured in the 2019 flight-sunshield photograph; experiment `experiments/measured_optics_jwst_v3_v1.yaml`, entrypoint `sbatch/run_measured_optics_jwst_v3.sbatch`.
- **`protocols/appearance_audit_v1.md`:** G1-05 and G1-06, the per-prim appearance integrity audit of a composed release against its target's appearance specification, each visible finding attributed to its pixels in the release's validation renders; experiment `experiments/appearance_audit_v1.yaml`, entrypoint `sbatch/run_appearance_audit.sbatch`.
- **`protocols/thermal_optics_v1.md`:** the thermal picture coupled to the optical one: the sunshield radiative network, the thermal-distortion pointing coupling and instrument point-spread functions; experiment `experiments/thermal_optics_v1.yaml`.
- **`protocols/lumped_thermal_v1.md`:** G1-26 model selection, the two-node lumped transient model of sunshield and telescope with fitted absorptivity and leak, gated on energy balance, timestep convergence and analytic fixtures; experiment `experiments/lumped_thermal_v1.yaml`, model sheet `docs/methods/lumped_thermal_model_sheet.md`.

## 3. Experiments

Private attempts live under scratch. Accepted evidence is published into records, never into this README.

## 4. Findings

Findings cite stored artifacts. This file carries no measured values and no placeholder results.

- **`findings/thermal_optics_v1.md`:** G1-26, the five-layer radiative network's closure and ordering and how far its permissive bands sit from the documented operating temperatures, plus the instrument optics checks.
- **`findings/lumped_thermal_v1.md`:** G1-26, the two-node lumped thermal model against its bar, its convergence, the second-account reproduction and the envelope outside which it is not validated; published as `digital_twin/thermal_model` v1.
