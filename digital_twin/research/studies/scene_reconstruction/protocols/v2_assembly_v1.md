# V2 Assembly Protocol V1

We integrate the rebuilt target, the bound material library, and the lighting presets into one layered stage whose interface layout stays identical to v1.1.

## Contents

- [1. Hypothesis](#1-hypothesis)
- [2. Conditions](#2-conditions)
- [3. Metrics](#3-metrics)
- [4. Acceptance](#4-acceptance)
- [5. Evidence](#5-evidence)

## 1. Hypothesis

A v2 stage assembled from the v1.1 components loads without errors and exposes the same interface file set, so a downstream swap-in needs no consumer change.

## 2. Conditions

- **Inputs:** the published v1.1 release by resolved version and digest, never through a mutable pointer.
- **Backlog:** the triaged v1.1 findings recorded in `decisions.md` with owners and windows.

## 3. Metrics

- **Load:** stage opens with zero composition errors under the pinned USD build.
- **Layout:** the interface file set equals the v1.1 set by name.

## 4. Acceptance

- Both metrics hold on the candidate stage; a layout difference is a finding routed to the backlog.

## 5. Evidence

- Sealed under `records/runs/scene_reconstruction/<attempt_id>/`.
