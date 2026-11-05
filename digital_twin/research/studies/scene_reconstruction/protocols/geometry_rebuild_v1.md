# Geometry Rebuild Protocol V1

We adapt the proven weeks 1 to 6 method into this study-owned experiment; the frozen originals stay pinned under `archive/m2_weeks_01_06/` and the measured M2 baselines remain the reference.

## Contents

- [1. Hypothesis](#1-hypothesis)
- [2. Conditions](#2-conditions)
- [3. Metrics](#3-metrics)
- [4. Acceptance](#4-acceptance)
- [5. Evidence](#5-evidence)

## 1. Hypothesis

The target rebuilds from its rawest machine-readable source into an individually posable, component-complete hierarchy that measures within tolerance of the published dimensions, with the delivered NASA stage as the comparison reference rather than the product.

## 2. Conditions

- **Inputs:** the raw GLB, the delivered reference stage, the recovered shading network, and the target component specification, all named by the target config layer.
- **Upstream:** the environment stage's sun vector record, for the first-look renders.

## 3. Metrics

- **Corpus:** manifest coverage and a sha256 spot check over the raw tree.
- **Import:** Draco decode plus in-container conversion, aligned to the reference envelope within the alignment tolerance.
- **Rig:** the canonical camera rig derives from the measured envelope and publishes with its transforms.
- **Segments:** the configured count of individually posable mirror segment prims extracted geometrically.
- **Subtrees:** every component subtree in the specification assembles with the residual fraction under its ceiling.
- **Fidelity:** Warp chamfer and F-score between the rebuilt candidate and the raw import at the configured tolerances.
- **Scale:** measured extents against published dimensions within the scale tolerance.

## 4. Acceptance

- Every metric holds at its configured floor, the floors map to the ratified bar policy, and the rebuilt layers publish to the attempt interface.

## 5. Evidence

- Sealed under `records/runs/scene_reconstruction/<attempt_id>/`; the run's acceptance sheet and artifact manifest carry every number this protocol's verdict cites.
