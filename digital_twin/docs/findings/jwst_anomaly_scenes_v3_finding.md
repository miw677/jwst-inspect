# JWST Anomaly Scenes V3 Finding

- **Cards:** [G1-24](http://jwst-ws:3970/gittemu/task/G1-24) and [G1-12S](http://jwst-ws:3970/gittemu/task/G1-12S).
- **From:** our team (Digital Twin).
- **Decisions:** D-apmc5-622, D-apmc5-630, D-apmc5-633.

## Contents

- [1. Answer](#1-answer)
- [2. What Changed From V2](#2-what-changed-from-v2)
- [3. Figure C3 Host](#3-figure-c3-host)
- [4. Tears On Both Layers](#4-tears-on-both-layers)
- [5. Realized Holes In The Tear Scenes](#5-realized-holes-in-the-tear-scenes)
- [6. Label Ids](#6-label-ids)
- [7. Named Gaps](#7-named-gaps)
- [8. Evidence](#8-evidence)

## 1. Answer

- **Figure C3 renders without the topology warning.** Its layer hides `Segment_13/Geom` instead of listing all 112 faces as holes; the v2 capture log carries Kit's invalid-topology warning, the v3 log none, and the 12 visibility verdicts are identical.
- **Every tear names both layer-1 meshes.** Each tear truth record lists the film and its coated copy and both replacement patches, and its masks are the union over both meshes; no tear status or mask size changes, because in every view the coated copy is the mesh the camera meets first.
- **The tear scenes no longer leak.** Rebuilt with hole lists, tear_c's arrested state changed 28,848 pixels beyond its patch at the release leak gate; with the patch faces removed from both hosts' topology every tear state changes 0 pixels beyond its patch.
- **Every v2 label id carries.** The assembler's carry keyed earlier rows by the tail of their id and lost 8 v2 rows to collisions; keyed by each row's own key, all 110 v2 ids carry and none retires.

## 2. What Changed From V2

- **figure_c3:** rebuilt with the host hidden (job 22012, run `d128cf`).
- **Single tears:** rebuilt twice; the second rebuild (`ecc1bf`, `7f944a`, `0ca1d2`, jobs 23855 to 23857, commit `62be048d`) composes a realized-holes layer strongest in each damaged root and reproduces the first rebuild's cut layers and masks byte for byte.
- **Combined scenes:** the flagship, two repeats, the low-end LWIR launch and the p50 and p90 companions are rebuilt (jobs 22860, 23064 to 23068, commit `199d5638`) with the two-layer tear truth; they draw their tears from the first rebuild and realize their own holes as in v2.
- **Carried from v2:** every crater and perforation scene, unchanged.
- **Labels:** 110 rows, 1,452 masks and 30 labeled roots, every v2 id kept.

## 3. Figure C3 Host

- **Defect:** v2's figure layer listed all 112 faces of `Segment_13/Geom` as holes, which Kit dropped as invalid mesh topology with a warning (D-apmc5-622).
- **Fix:** a host every one of whose faces is replaced is hidden (`visibility` invisible); the composed-isolation check accepts that change only when the declared faces cover the whole mesh, and a unit test refuses it otherwise (`tests/test_host_replacement.py`).
- **Result:** 0 warnings in the v3 capture log against 1 in v2's; the 12 verdicts of the figure's footprints match v2's exactly.

## 4. Tears On Both Layers

- **Truth:** each tear record carries `prims` with both hosts (`/World/Sunshield/Layer_000/Geom` and `Layer_001/Geom`) and `anomaly_prims` with both patches; the truth schema names both arrays.
- **Masks:** each tear mask is the union of both meshes' instance and footprint, each in its own frame, so a pixel where the film is met first would count.
- **Measured effect:** in the three single tear scenes all 18 state-view rows keep their v2 status (`unresolved`) and damage pixels, and every row's first-met mesh is the coated copy; the combined flagship's 27 tear rows keep their v2 status as well.

## 5. Realized Holes In The Tear Scenes

- **What happened:** the first v3 rebuild authored the patch faces as hole lists, as v2 did. At assembly the leak gate found tear_c's arrested state changing 28,848 pixels beyond its patch in the grazing diagnostic view, the intermittent leak v2 measured on hole lists in about one launch in three.
- **Fix:** each tear root composes `layers/holes_realized_<state>.usda` strongest, removing the declared faces from both hosts' topology with their normals, primvars and subsets carried onto the kept faces and the hole lists cleared; the root's check confirms no mesh keeps a hole list and each host lost exactly its declared faces (D-apmc5-630).
- **Result:** the second rebuild passes composed isolation and the realized check in all six states, and the release leak gate finds 0 pixels beyond any patch in every front-lit tear view; the combined scenes change at most 2 pixels beyond any patch per view.
- **Consumers:** a scene that ships hole lists can leak in any renderer's launch; the published tear roots now carry no hole list.

## 6. Label Ids

- **Defect:** v2 rows that kept a v1 id carry that id's v1 key in its tail, and a v2-new id in the same scene can end in the same key. Keyed by id tail, those 8 pairs in `combined_p50` and `combined_p90` collided; the first v3 assembly read 102 earlier rows, gave the 8 damages new ids and listed none of the 8 v2 ids as retired.
- **Fix:** earlier rows are keyed by their own key in their release, two rows sharing one refuse the load, and a test covers the collision (D-apmc5-633).
- **Result:** all 110 v2 ids carry onto the same damage and none retires; label map v1.1 is unchanged.

## 7. Named Gaps

- **Perforation scenes:** carried from v2 with hole lists; they pass the leak gate, the worst at 745 of 1,000 pixels in one grazing close-up, but a consumer launch can leak until they are rebuilt with realized holes.
- **Combined scenes' tear sources:** they cite the first tear rebuild, whose cut layers the published tear scenes reproduce byte for byte.
- **Sampling noise and occluder temperatures:** unchanged from v2.

## 8. Evidence

- **Branch assembly:** job 23894 at `3985c1b1`, sealed as `records/runs/semantics_zones_anomalies/snapshots_20261020/jwst_anomaly_scenes_v3_branch_assembly` (manifest `42a0d605`; its `assemble_v3_r2.log`: 27 scenes, 110 labels, 1,452 masks, 30 labeled roots pass, 38 of 38 LWIR windows reproduced, and the first assembly's `assemble_v3.log` with the tear_c leak); the published version is reassembled after the merge, with the label carry fix.
- **Leak gate:** the version's `labels/leak_check.csv`; the failing first assembly, job 23824, in the same snapshot.
- **Sealed scene runs:** `records/runs/semantics_zones_anomalies/anomaly_scene_tear_v1__20261020T072441Z__apmc5__{ecc1bf,7f944a,0ca1d2}`, `anomaly_scene_combined_v1__20261019T*__{a2238a,b68795,40a080,1b52fd,ba8fad,ae6bca}` with their `snapshots_20261020/*__buffers`, `c3_segment_figure_v1__20261019T084805Z__apmc5__d128cf`, and the first tear rebuild `anomaly_scene_tear_v1__20261019T08492*__{1c14b9,1dc112,104676}`.
- **Isolation records:** each tear scene's `isolation_<state>.json`, with `realized_holes`.
- **Decisions:** D-apmc5-622, D-apmc5-630, D-apmc5-633.
