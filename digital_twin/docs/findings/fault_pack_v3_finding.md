# Fault Pack V3 Finding

For G1-24 we rebuilt the fault pack on the scenes `jwst_anomaly_scenes` v2 publishes, so its tear and perforation buffers no longer carry the cut-film shading and light leak of v1's scenes, and so every mask of the repeated flagship carries the release's repeat verdict. This finding states what v3 holds and how it differs from v2.

## Contents

- [1. Answer](#1-answer)
- [2. What Changed From V2](#2-what-changed-from-v2)
- [3. Repeat Verdicts On The Masks](#3-repeat-verdicts-on-the-masks)
- [4. Gates](#4-gates)
- [5. Named Gaps](#5-named-gaps)
- [6. Conclusion](#6-conclusion)
- [7. Evidence](#7-evidence)

## 1. Answer

- **The pack is rebuilt on the fixed scenes.** v3 covers the same 31 families as v2 (11 assembled, 13 not applicable, 6 stopped, 1 with no run), 1,884 masks and 376 healthy-damaged pairs, with the tear, perforation and combined buffers read from the rebuilt runs.
- **Every flagship mask carries the release's verdict.** 1,260 combined-scene masks are marked: the 315 render masks with their own repeat status and 945 exposure variants with their render's status. None is marginal, so all 1,884 masks remain eligible as image-only positives or negatives.
- **The gates stand as in v2, less one row.** 178 of 181 gating checks pass; the three misses are the named gaps v2 carried, and the row v2 had for the segment figure in the combined scene is absent because the v2 scenes' combined launches ran without the figure as a source.

## 2. What Changed From V2

- **Stage records:** the tear stage reads `anomaly_scene_tear_v1__20261009T050729Z__apmc5__9a378c`, the perforation stage `anomaly_scene_perforation_v2__20261009T054819Z__apmc5__3efc31` and the combined stage the v2 flagship `anomaly_scene_combined_v1__20261009T210557Z__apmc5__8d5df0`, each the same site and draw as the v2 pack's run, rebuilt with the host-normal and hole-face fixes.
- **Buffers:** the pack reads masks and pairs from the buffer snapshots `snapshots_20261008` and `snapshots_20261010`, the latter holding the rebuilt runs.
- **Repeat marks:** with `DT_FAULT_PACK_RELEASE_LABELS` naming the published release's `labels/`, the pack joins each mask to the release's `repeat_verdicts.csv` and refuses a mask of a repeated scene that has no verdict.

## 3. Repeat Verdicts On The Masks

- **Renders:** a render mask takes its footprint's folded status, and a marginal one leaves image-only use with the release's reason.
- **Exposure variants:** the release folds renders, not the camera-model exposure variants made from them, so a `sensor/<stop>/` mask records its render's status as `repeat_base_status`, records no repeat status of its own, and leaves image-only use when its render is marginal. The first full run refused 945 such masks for having no verdict; the rule now names them and still refuses a variant whose render has none.
- **Scenes the release did not repeat:** the crater, figure, tear and perforation stages keep empty verdicts.

## 4. Gates

- **Gating checks:** 178 of 181 pass. The misses are the published layer 5 temperatures outside the thermal model's bracket, high and low (D-apmc5-372), and the MLI conductance sign gate (D-apmc5-379), both approved as named gaps in v2.
- **Against v2:** every gate both runs share has the same verdict; v2's one further row, the segment figure's layer isolation in the combined scene, is absent (D-apmc5-584).
- **Private paths:** no scene withheld and no finding in the pack.

## 5. Named Gaps

- **Sampling noise:** the release's three launches share one sampling sequence, so the marks bound launch-to-launch change only.
- **Thermal and MLI gates:** unchanged from v2.
- **Exposure variants:** they inherit their render's verdict rather than having one measured.

## 6. Conclusion

v3 replaces v2 for any consumer of tear, perforation or combined-scene buffers: its images come from scenes without the cut-film defects, and its masks say which labels a repeat render could move, none in this release. Its families, counts and gate verdicts otherwise match v2.

## 7. Evidence

- **Run of record:** sealed `records/runs/semantics_zones_anomalies/g1_24_fault_pack_v2__20261010T175441Z__apmc5__906257` (job 13081, commit cfa03a88), proof set `docs/notebooks/g1_24_fault_pack_v2_full_906257`; its `outputs/fault_pack/tables/validation_gates.csv` and `spatial_masks.csv` hold the counts above.
- **Release labels:** `/data/shared/assets/digital_twin/jwst_anomaly_scenes/versions/v2/labels/repeat_verdicts.csv`.
- **v2 for comparison:** `/data/shared/assets/digital_twin/fault_pack/versions/v2` and its run `g1_24_fault_pack_v2__20261009T010814Z__apmc5__27662c`.
- **Decisions:** D-apmc5-372, D-apmc5-379, D-apmc5-584.
