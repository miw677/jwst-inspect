# G1-24 Core Fault Pack V3

## Contents

- [1. Question](#1-question)
- [2. Inputs](#2-inputs)
- [3. Measures And Gates](#3-measures-and-gates)
- [4. Reproducibility](#4-reproducibility)
- [5. Completion](#5-completion)

## 1. Question

Do the sealed core visual run on JWST scene v4, with the anomaly scenes v3 damage re-based onto it, and the sealed JWST temporal episode run under the registry at its scene v4 pin, provide every cell, matched control and truth artifact that fault registry v3 asks of the visual families and fault registry v2 freezes for the temporal families, with every visual cell the physics leaves empty named as a gap?

## 2. Inputs

- **Visual:** one full-mode `g1_24_core_visual_v4` attempt, sealed, run against `config/targets/jwst/fault_registry_v3.yaml` with clean device memory and a passing visibility acceptance.
- **Temporal:** one full-mode JWST-only `g1_24_core_fault_episodes_v1` attempt, sealed, run against `config/targets/jwst/fault_registry.yaml` (registry v2, pinned to JWST scene v4) at the frozen episode count and horizon; registry v3 names that file and its digest as the registry it extends, and the notebook refuses a mismatch.
- **Assembly:** this notebook in a Slurm allocation, after allocating its own attempt with `tools/allocate_attempt.py`.

## 3. Measures And Gates

- **Visual cells:** every filled cell carries one close-up, reference, occlusion-control and below-resolution pair, healthy and damaged, with a truth record, sidecars, every buffer and the camera-model image; the occlusion control is labelled occluded and the below-resolution control below resolution or detected but unresolved; every registry v3 visual family is filled or named as a gap with its reason.
- **Temporal cells:** the frozen count of unique faulted episodes for every temporal family and band, one healthy control per episode with a matching start index, event-level truth, the command JSON validated against registry v2, and both hashed Parquet streams.
- **Sources:** reject test-mode, unsealed-commit, mismatched-registry, incomplete, escaping-path or symlinked sources.
- **Package:** copy the source data outputs preserving their relative references; rebase capture close receipts, temporal plan command paths and the temporal run summary into the packaged tree; keep operational `.log` files with the sealed sources; refuse private path mentions; hash every packaged file.
- **Thermal coupling:** pilot-only; not counted toward the core.

## 4. Reproducibility

The pack's `REPRODUCE.json` (`jwst-asset-reproduce-v1`) pins the assembly commit and Slurm job, the sealed source records with their commits and jobs, the sealed encounter manifest and seal, the `solar_system_observatory` v4 gravity inputs and the anomaly scenes release publication record; the pack fails closed if any pin changes.

## 5. Completion

The deliverable is `outputs/fault_pack_core` with its manifest, completeness and plausibility reports, and the coverage figure with its sidecar. A failed gate leaves the attempt incomplete; it is never presented as a complete pack. Publication to `/data/shared/assets` is a separate request through `jwst-asset-publish`, approved by the administrator.
