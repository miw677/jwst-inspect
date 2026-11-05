# Inspector V2 Geometry Protocol V1

We place sensor mounts and thruster clusters on the inspector microsat per the heritage design study and check mass and placement against the recorded budget.

## Contents

- [1. Hypothesis](#1-hypothesis)
- [2. Conditions](#2-conditions)
- [3. Metrics](#3-metrics)
- [4. Acceptance](#4-acceptance)
- [5. Evidence](#5-evidence)

## 1. Hypothesis

The blocked geometry places every mount and cluster inside the heritage envelope while the mass budget stays within its documented margin.

## 2. Conditions

- **Reference:** the heritage design study cited in the data plan.
- **Budget:** the mass budget configuration by path and digest.

## 3. Metrics

- **Placement:** each mount and cluster inside its envelope.
- **Mass:** total against the budget margin knob.

## 4. Acceptance

- All placements inside the envelope and mass within margin; a violation is a finding, not a budget edit.

## 5. Evidence

- Sealed under `records/runs/inspector_physics/<attempt_id>/`.
