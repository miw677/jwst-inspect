# Reuse And Reproduction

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

- **`protocols/closeout_evidence_v1.md`:** G1-28, the September 25 close-out evidence figures, each recomputing its check from published packages, sealed records and named gate runs; experiment `experiments/closeout_evidence_v1.yaml`.
- **`protocols/listing_licence_checks_v1.md`:** G1-28, the listing and licence rows of the provenance check on the current releases, under the release-clearance setting, and against one injected defect of each refused kind on a copy of a real release; experiment `experiments/listing_licence_checks_v1.yaml`, run script `sbatch/run_g1_28_listing_licence_checks.sbatch`.
- **`protocols/native_observatory_v1.md`:** the Solar System Observatory plan and requirement record; experiment `experiments/native_observatory_v1.yaml` and the `observatory_*`, `roman_stationkeeping_v1`, `veritas_*` and `inspector_microsat_v2` records that run under it.
- **`protocols/release_gate_v1.md`:** the weeks 1 to 6 release gate adapted as the last stage of the target build; experiment `experiments/release_gate_v1.yaml`.
- **`protocols/target_build_v1.md`:** the ordered target build chain; experiment `experiments/target_build_v1.yaml`.
- **`protocols/prefix_regate_v1.md`:** open item OI-02, every package the release gate certified before its packaged-root fix re-examined as shipped; experiment `experiments/prefix_regate_v1.yaml`, proof sets `docs/notebooks/prefix_regate_v1_full_4d57ce` (package verdicts, two repeats) `docs/notebooks/prefix_regate_v1_full_4b5a81` (class claims, four repeats) `docs/notebooks/prefix_regate_v1_full_41aa32` (knock-in arm, null controls and the wider impact search) and `docs/notebooks/prefix_regate_v1_full_2fbea1` (the run of record, with the root arms opened in their preset).
- **`protocols/reconstruction_comparison_v1.md`:** the delivered NASA model, the first rebuild and the corrected rebuild of one target side by side in one Isaac Sim stage, rendered under one calibrated exposure with the chain's reconstruction stages, both rebuilds audited and the photo-consistency evidence; experiment `experiments/reconstruction_comparison_v1.yaml`, launcher `sbatch/run_reconstruction_comparison.sbatch`.
- **`protocols/roman_transfer_configs_v1.md`:** G1-25, the untouched and limited-adaptation Roman transfer configurations derived from the frozen mission contract, the pinned releases and the published label contracts, with one environment shared by both modes; experiment `experiments/roman_transfer_configs_v1.yaml`, submitted with `sbatch/run_roman_transfer_configs.sbatch`.
- **`protocols/target_swap_benchmark.md`:** the reuse claim scored on two executed target builds without recomputing a stage; experiment `experiments/target_swap_benchmark.yaml`.
- **`protocols/telescope_package_handoff_v1.md`:** G1-07 and G1-25, the published telescope packages handed to the consuming groups with digest checks, container loads and receipts; experiment `experiments/telescope_package_handoff_v1.yaml`, whose dependency cases `tools/handoff_dependency_render.py` renders.

## 3. Experiments

Private attempts live under scratch. Accepted evidence is published into records, never into this README.

## 4. Findings

Findings cite stored artifacts. This file carries no measured values and no placeholder results.
