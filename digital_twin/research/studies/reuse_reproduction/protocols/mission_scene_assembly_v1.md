# Mission Scene Assembly V1

Reuse and reproduction study, task cards G1-09, G1-25 and G1-29, open items OI-11 and OI-16.

## Contents

- [1. Question](#1-question)
- [2. Inputs](#2-inputs)
- [3. Method](#3-method)
- [4. Acceptance](#4-acceptance)

## 1. Question

Can one layered root select either published target, every drawn damage scenario and every lighting preset through variant sets alone, with the inspector on the target's standoff shell, one telescope per combination and no normal input that is not a tangent-space map?

## 2. Inputs

- **Release configuration:** one file under `config/releases/`, passed as `DT_MISSION_CONFIG`; it names every input by its pinned version path. Version v2 is `mission_scene_v2.yaml` (`jwst_inspect_scene` v2, `roman_inspect_scene` v3, `jwst_anomaly_scenes` v1); version v3 is `mission_scene_v3.yaml` (`jwst_inspect_scene` v2, `roman_inspect_scene` v4, `jwst_anomaly_scenes` v2).
- **Targets:** the pinned target roots the configuration names.
- **Inspector:** the pinned `inspector_microsat` v2 root.
- **Scenarios:** the labeled roots of the pinned `jwst_anomaly_scenes` version the configuration names, chosen from its `ANOMALIES.csv` by the rule in the configuration: per drawn family, the single scene holding its largest drawn damage, and the combined scene with the most drawn damages.

## 3. Method

- **Composition:** each target and each scenario is a reference on `/World` inside its variant, so consumer paths stay `/World/Target`, `/World/Environment` and `/World/Zones`; scenarios nest inside the JWST target variant.
- **Placement:** the inspector sits on `/World/Zones/StandoffShell` along the line from the shell centre to the bound centre of `/World/PrimaryMirror`, measured on each target's own release.
- **Checks:** every combination is reopened with its selection on the session layer and scored for composition errors, a single primary-mirror root, inspector children, distance to the shell centre against the shell radius and the keep-out radius, the lighting presets, scenario layers in use, and the normal-map audit of `src/dtlib/normal_maps.py`.

## 4. Acceptance

- **MS-01:** every combination composes with no composition error and exactly one primary-mirror root.
- **MS-02:** the inspector lies on the standoff shell within a relative tolerance of one part per million and outside the keep-out shell.
- **MS-03:** every combination carries the lighting presets and every scenario uses layers from its own scene folder.
- **MS-04:** no shader normal input reads a texture that is unresolved or not a tangent-space normal map.
