# Measured Materials Protocol V1

We adapt the proven weeks 1 to 6 method into this study-owned experiment; the frozen originals stay pinned under `archive/m2_weeks_01_06/` and the measured M2 baselines remain the reference.

## Contents

- [1. Hypothesis](#1-hypothesis)
- [2. Conditions](#2-conditions)
- [3. Metrics](#3-metrics)
- [4. Acceptance](#4-acceptance)
- [5. Evidence](#5-evidence)

## 1. Hypothesis

Every appearance layer grounds in measured data: textures convert byte-reproducibly at native resolution, and the material library's optical response derives from published n and k tables rather than tuned constants.

## 2. Conditions

- **Inputs:** the recovered source textures, the shading network, and the refractiveindex.info optical constant tables named by the target config.
- **Upstream:** the geometry stage's rebuilt subtrees, for binding coverage.

## 3. Metrics

- **Conversion:** every referenced map converts at native resolution and two independent runs produce byte-identical sets.
- **Library:** the textured library binds the rebuilt meshes through the recovered role mapping at the configured bound fraction.
- **Measured optics:** each coating material derives its spectral response from its named table at the reference wavelength, with the audit confirming every required element is grounded.
- **Size:** the library carries at least the configured floor of distinct materials.

## 4. Acceptance

- Conversion fidelity, byte identity, binding coverage, and the library floor all hold, and the material layers publish to the attempt interface.

## 5. Evidence

- Sealed under `records/runs/materials_radiometry/<attempt_id>/`; the run's acceptance sheet and artifact manifest carry every number this protocol's verdict cites.
