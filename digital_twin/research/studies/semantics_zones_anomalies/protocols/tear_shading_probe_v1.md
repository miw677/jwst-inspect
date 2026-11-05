# Tear Shading Probe Protocol V1

We test whether the RGB change a tear cut makes outside its damage mask is render noise, an artefact of the film's detail normal map on the cut micro-mesh, or real displacement of the film, before any of it is labelled or hidden (G1-12S, G1-24).

## Contents

- [1. Hypothesis](#1-hypothesis)
- [2. Conditions](#2-conditions)
- [3. Metrics](#3-metrics)
- [4. Acceptance](#4-acceptance)
- [5. Evidence](#5-evidence)

## 1. Hypothesis

The cut micro-mesh carries the host film's normals, UVs and material, so an RGB change outside the opening comes from one of three causes: path-tracing noise between two renders, a tangent frame the renderer builds differently on the fine cut mesh than on the coarse host when it applies the detail normal map, or the solved out-of-plane displacement of the arrested tear, which is real geometry.

## 2. Conditions

- **Scene:** the sealed combined anomaly scene of record and its healthy root, with the recorded capture settings of its launch.
- **Renders:** the tear damages' closeup views, rendered healthy twice, damaged, and healthy and damaged with the film material's detail normal map strength set to zero by a sublayer.
- **Device:** the pinned Isaac Sim container as a step of one Slurm GPU allocation.

## 3. Metrics

- **Difference counts:** pixels whose RGB or normals change by more than the difference audit's level, inside and outside the audit's dilated mask, for each comparison: healthy against healthy (noise), healthy against damaged, the same with the map off, and healthy with and without the map.

## 4. Acceptance

- **Noise:** an outside count no larger than the healthy-against-healthy count is noise.
- **Normal-map artefact:** an outside change that the damaged pair shows with the map on and loses with the map off is a normal-map artefact of the cut mesh.
- **Real displacement:** an outside change with changed normals that survives the map off is real displacement and becomes a labelled deformation region.

## 5. Evidence

- The attempt's `outputs/tear_shading_probe.json`, its renders and stage sublayers, and the Slurm log, sealed under `records/runs/semantics_zones_anomalies/<attempt_id>/`.
