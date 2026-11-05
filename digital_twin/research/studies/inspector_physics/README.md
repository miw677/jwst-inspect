# Inspector Physics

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

- **`protocols/microgravity_experiments_v1.md`:** the zero-gravity local frame in PhysX: free hold, floating-origin rebase and constant residual force; experiment `experiments/microgravity_experiments_v1.yaml`.
- **`protocols/force_attitude_dynamics_v1.md`:** predictive propagation with and without radiation pressure, faceted radiation pressure, PhysX force and torque fixtures with their step ladder, and the wheel slew; experiment `experiments/force_attitude_dynamics_v1.yaml`.
- **`protocols/deployment_mechanisms_v1.md`:** hinged deployment on a free base, wheel imbalance and micrometeoroid impulses; experiment `experiments/deployment_mechanisms_v1.yaml`.
- **`protocols/inspector_v2_baseline_v1.md`:** the published v2 inspector camera on the shadow side of JWST and Roman from recorded survey poses, floodlights off and aimed, at the daylight and shadow exposures; experiment `experiments/inspector_v2_baseline_v1.yaml`.
- **`protocols/payload_trade_v1.md`:** the datasheet-pinned inspector v3 payload trade, sized by photon SNR, with mass, power, data and thermal budgets; experiment `experiments/payload_trade_v1.yaml`.
- **`protocols/inspector_v3_build_v1.md`:** the v3 asset over the unchanged v2 body with visible lenses, its records, the spot heads measured in RTX, the showroom, close views of each addition and the beam demonstration (Section 7 amendment); experiment `experiments/inspector_v3_build_v1.yaml`.
- **`protocols/power_validation_v1.md`:** the recorded passes re-flown with the target's shadow on the arrays, the battery scenarios, mass and heat; experiment `experiments/power_validation_v1.yaml`.
- **`protocols/shadow_proof_v1.md`:** pre-registered conditions A to F on the telephoto-frustum region with the proof rule, including Group 3's L0 lighting, and the descriptive section survey of its Section 7 amendment; experiment `experiments/shadow_proof_v1.yaml`.
- **`protocols/damage_detection_v1.md`:** the pre-registered keep-or-drop test of v3: every drawn site of the current fault pack's flagship scene seen by v2 and v3 at the recorded survey ring and the contract standoff shell, judged by the pack's own observability rule, with the LWIR channel and the vehicle sheet; experiment `experiments/damage_detection_v1.yaml`.
- **`protocols/thermal_zoom_sweep_v1.md`:** the reverse engineering of the instrument that confirms the damage v3 missed: every flagship site at fixed ranges through the Boson datasheet's VGA lenses in the pack's LWIR chain, the coarsest thermal pixel each site needs, and the pre-registered choice of lens and site range; experiment `experiments/thermal_zoom_sweep_v1.yaml`.
- **`protocols/inspector_v3_build_v2.md`:** the v3 build of revision V1 with the thermal zoom thermal_zoom_sweep_v1 selected, toed in to the port telephoto at the site range, its mass and power in the dry record and the augmented selection; experiment `experiments/inspector_v3_build_v2.yaml`.
- **`protocols/damage_detection_v2.md`:** the pre-registered keep-or-drop test of the redesigned v3: every flagship site at the site range thermal_zoom_sweep_v1 selected, v2 against v3 with the thermal zoom, judged by the pack's observability and LWIR rules, the target counting the thermal band; experiment `experiments/damage_detection_v2.yaml`.

## 3. Experiments

Private attempts live under scratch. Accepted evidence is published into records, never into this README.

## 4. Findings

Findings cite stored artifacts. This file carries no measured values and no placeholder results.

- **`findings/microgravity_experiments_v1.md`:** G1-08 and G1-22, what the zero-gravity convention fixtures establish and the float32 position envelope their line checks sit in.
- **`findings/force_attitude_dynamics_v1.md`:** G1-08, G1-22 and G1-23, the propagation and radiation-pressure checks, the PhysX force and torque fixtures against the G1-23 bar and their timestep convergence.
- **`findings/deployment_mechanisms_v1.md`:** G1-08, momentum-conserving articulation and the disturbance generators, with the readback warm-up a consumer must skip.
