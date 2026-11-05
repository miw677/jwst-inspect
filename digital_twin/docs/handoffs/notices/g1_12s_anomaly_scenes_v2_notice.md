# G1-12S Notice: JWST Anomaly Scenes v2 Is Published

Our Group 1 notice for G1-12S and G1-24. `jwst_anomaly_scenes` v2 replaces v1 as the current anomaly release. This notice says what changed for a consumer, what a consumer must do, and what v2 does not claim.

## Contents

- [1. Recipients](#1-recipients)
- [2. What Changed](#2-what-changed)
- [3. What A Consumer Must Do](#3-what-a-consumer-must-do)
- [4. What It Does Not Claim](#4-what-it-does-not-claim)
- [5. Evidence](#5-evidence)

## 1. Recipients

- **Group 2, Benchmark:** Yaimara Gonzalez Pineiro, for the diagnosis taxonomy and the visibility states; Arturo M. Gamboa and Chi Chun Siu, for training and evaluation data drawn from the scenes.
- **Group 3, Autonomous Inspection:** Gwen Sarapata and Jonathan Cirone, for inspection against the same scenes.
- **Publication completes the handoff** (D-apmc5-133); a recipient who finds a problem reports it, and we answer with a new version.

## 2. What Changed

- **Images:** the cut films around tears and perforations no longer change pixels beyond their damage in front-lit views; v1's tear and perforation frames carried that shading and, in some launches, light through the holes.
- **Label map v1.1:** `interface/v2/damage_label_map_v1_1.yaml` keeps every v1 damage and part id and appends six visibility states, `marginal` as id 6.
- **Label ids:** a v2 row keeps its v1 `label_id` when it describes the same damage, even where its key changed in the rebuilt `combined_p50` and `combined_p90`; `labels/retired_label_ids.csv` lists every v1 id v2 does not keep.
- **Repeat verdicts:** `labels/repeat_verdicts.csv` gives each flagship footprint's states and contrast counts over three launches; v2 marks no footprint marginal.
- **LWIR:** the bus and telescope side carry the CP3 bracket's ends, high in the flagship and low in the new `combined_full_low`, so crater LWIR verdicts are sourced.

## 3. What A Consumer Must Do

- **Pin v2:** record `versions/v2/` and its `manifest_sha256` in every run.
- **Join on `label_id`, not on scene and key:** keys moved in the rebuilt companion scenes; the id follows the damage.
- **Accept `marginal`:** a reader of visibility states must accept id 6 even though v2 emits none.
- **Name the LWIR rule and bracket end:** cite the rule (`leaf` is the run of record) and the boundary case with any LWIR verdict.

## 4. What It Does Not Claim

- **No sampling-noise band:** the three launches share the renderer's default sampling sequence, so they bound launch-to-launch change, not sampling noise at another seed.
- **No combined not-drawn row for the segment figure:** the figure ships in its own scene with its v1 id; the combined scenes were built without it as a source.
- **No temperature for the occluders:** windows mostly filled by the solar array, antenna, booms, blankets, tower or secondary support read unsourced.

## 5. Evidence

- **Version:** `/data/shared/assets/digital_twin/jwst_anomaly_scenes/versions/v2/`, `REPRODUCE.json` naming the merge commit and every sealed scene record.
- **Finding:** `docs/findings/jwst_anomaly_scenes_v2_finding.md`.
- **Decisions:** D-apmc5-561, D-apmc5-564, D-apmc5-583 and D-apmc5-584.
