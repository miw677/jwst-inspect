# G1-24 Core Fault Pack V3 Finding

For G1-24 we moved the JWST core fault pack onto the current JWST scene, `jwst_inspect_scene` v4. Its visual half re-renders the sealed physics of the anomaly scenes v3 release over scene v4. Its temporal half is Chenchen Shen's rerun of the frozen temporal budget under the registry pinned to v4. This finding states what the scene change did to every capture, whether the temporal truth reproduced, and what the pack holds.

## Contents

- [1. Answer](#1-answer)
- [2. Why A Re-Base](#2-why-a-re-base)
- [3. Visual Core On Scene V4](#3-visual-core-on-scene-v4)
- [4. Temporal Core Reproduced](#4-temporal-core-reproduced)
- [5. Pack](#5-pack)
- [6. What Request 303 First Proposed](#6-what-request-303-first-proposed)
- [7. Named Gaps](#7-named-gaps)
- [8. Conclusion](#8-conclusion)
- [9. Evidence](#9-evidence)

## 1. Answer

- **The core is complete on scene v4.**
  - The pack's 16 cells meet their budgets: seven visual cells at the four matched purposes, healthy and damaged, and nine temporal cells of 100 faulted episodes, each with its healthy control.
  - The nine visual cells the physics leaves empty stay named gaps.
  - The completeness report has no short cell, no missing control and no counterfactual mismatch.
- **Scene v4 changes one capture label of 28.** The arrested tear's below-resolution control is now detected, still unresolved. Every other label, every location and every camera position is the same as on the release's own scene v2.
- **The temporal truth reproduces.** In all 900 fault commands and 1,000 truth records, the only fields that differ from the October 22 run are the registry digest, which the v4 pin changed, and the episode wall time. All 579 inertial and 579 state streams are byte-identical.

## 2. Why A Re-Base

- **What changed in the scene:**
  - Scene v3 tags the MDL detail normal maps raw (D-apmc5-699).
  - Scene v4 rebinds the primary-mirror frill to black Kapton MLI (D-apmc5-826).
  - Both releases record geometry and prims unchanged from v2, so the damage layers of the anomaly scenes v3 release still apply exactly where they were drawn.
- **Method:**
  - `g1_24_core_visual_v4` copies each release stage the captures render into its attempt, with the base sublayer pointed at scene v4 and every other sublayer anchored to the release file it names.
  - A copy passes only if it exports to the release stage's own text once its sublayers and scene pin are restored, and composes the same prims with no composition error.
  - All 13 stages passed, at 7,172 to 7,197 prims each.
- **Alternatives rejected:**
  - Re-pointing the release itself would have published atlas and preview renders made on scene v2 under a v4 name.
  - Re-running the 17 scene runs the release assembles was not needed for an appearance-only change.

## 3. Visual Core On Scene V4

- **Acceptance:**
  - 7 of 7 variants pass: every purpose rendered healthy and damaged, every close-up confirms its location, every below-resolution control is below resolution, and every occlusion control is hidden by the ray test and in the instance buffer.
  - The device's memory counters are unchanged from start to end.
- **Labels:** 14 below resolution, 7 occluded, 5 unresolved and 2 detected but unresolved, against 15, 7, 5 and 1 on scene v2.
- **The one change:** the arrested tear's below-resolution camera now detects the change at 5.8 sigma, against 6.9 sigma on scene v2.
  - On v2, the change failed the rule against the patch and frame controls.
  - On v4, the rebound frill and raw-tagged normals move those control windows, and the change beats them.
  - It stays below the resolvable footprint, so it is a detection and never an observable positive.
- **C3 crater:** still the only detected close-up, at 70.4 sigma against 65.8 sigma.
- **Cameras:** every camera stands where the scene v2 run put it. The largest range difference is 3.6e-15 m, which confirms the geometry is unchanged.
- **Capture lanes:** the run used the two capture lanes the October 25 probe measured at 100 percent SM under a 232 W cap. This run's probe read a 61 percent SM median at a 454 W cap, so the next visual-core run measures three and four lanes before choosing (D-apmc5-868).

## 4. Temporal Core Reproduced

- **Source:** Chenchen Shen's run `g1_24_core_fault_episodes_v1__20261031T162606Z__cshen__025beb` ran the executed protocol against `config/targets/jwst/fault_registry.yaml` at its v4 pin (digest 55012dfd). It covers attitude estimate bias, thrust underperformance and power deviation, each at minor, moderate and severe, with 100 faulted episodes per cell, each with its healthy control.
- **Reproduction:** `g1_24_temporal_reproduction_v1` compared every command, truth record and truth stream of the two sealed runs, the October 22 run under the v2 pin (digest 0839bf9b) and the rerun, under the acceptance its protocol fixed before the run:
  - all 900 commands differ only in `registry_sha256`;
  - all 1,000 truth records differ in `elapsed_s`, the episode's own wall time, and the 900 faulted ones also in their events' `registry_sha256`;
  - all 1,158 inertial and state streams are byte-identical, and no file is on one side only.
  - The scene pin therefore does not reach the temporal truth, and the card's "same fault configuration reproduces truth" holds across the re-pin.
- **Allocation:** the run held 6 GPU slices for workers that use no GPU and was chained behind the visual jobs, although it was independent. Neither affects its truth. A rerun takes one slice and starts at once.

## 5. Pack

- **Assembly:** `g1_24_core_fault_pack_v3` assembles the sealed visual and temporal records with the v2 builder's rules:
  - it copies both sources with their relative layout;
  - it refuses private paths;
  - it pins the encounter, gravity, release and scene inputs in `REPRODUCE.json`;
  - it reports all 16 cells complete.
- **Contents:** 4,293 files.
- **Supersedes:** fault_pack_core v2, whose visual core rendered the release's own scene v2.

## 6. What Request 303 First Proposed

- **The proposal:** request 303 first re-pinned the base registry to scene v4 and assembled a pack from `g1_12s_anomaly_variants_v2` runs with the `g1_24_core_fault_pack_v1` builder.
- **Why it was not kept:**
  - Those variants are retracted (D-apmc5-300) and that builder is superseded (D-apmc5-682), so their pack is not sealed or published.
  - The re-pin alone failed the gates, because registries v3 and v4 pin the base digest. Both are regenerated by their builders here.

## 7. Named Gaps

The nine empty visual cells of fault_pack_core v2 stand unchanged in `core_completeness.json`:

- the crater bands at once per 1, 10 and 100 years, because the family ships at the C3 energy only;
- the tear bands at the same rates, where an impact leaves its perforation and no tear;
- MLI damage, whose blanket constructions are unsourced;
- the thermal spot, which has no camera channel in the visual core;
- the leak plume, which has no sourced location and rate.

The two defects of the anomaly scenes that the v2 finding named also stand, because the re-base changes only the base scene beneath them:

- replacement patches still shade differently from healthy film;
- the drawn tears still come from 25 um film while the tear energy map reads layer 1's 50 um.

## 8. Conclusion

G1-24's core pack now stands on the current JWST scene with the same sealed physics, and the scene change moves one capture label of 28. The temporal truth reproduces across the registry re-pin. For the benchmark, the takeaway of the v2 pack holds on v4: at the inspector's 5 m clearance, only the C3 crater is detected, and none of the impact damage is resolved.

## 9. Evidence

- **Visual core v4:** `records/runs/semantics_zones_anomalies/g1_24_core_visual_v4__20261102T202048Z__apmc5__3a937f`, job 36648; proof set `docs/notebooks/g1_24_core_visual_v4_full_3a937f`. The comparison is `outputs/tables/change_from_scene_v2.csv` and the re-base proof is `outputs/tables/rebased_stages.csv`.
- **Raced run:** `g1_24_core_visual_v4__20261102T193039Z__apmc5__f8521d`, job 36642, lost one launch to the Kit home race fixed in `dtlib.container` (D-apmc5-864) and is unsealed.
- **Temporal core:** `records/runs/semantics_zones_anomalies/g1_24_core_fault_episodes_v1__20261031T162606Z__cshen__025beb`, job 30012; the October 22 run it reproduces, `g1_24_core_fault_episodes_v1__20261022T234747Z__cshen__d31689`, job 25334.
- **Reproduction:** `records/runs/semantics_zones_anomalies/g1_24_temporal_reproduction_v1__20261102T232745Z__apmc5__98437b`, job 36730: `outputs/comparison/comparison.csv` per path and `outputs/comparison/comparison.json` with the census and verdict, under protocol `g1_24_temporal_reproduction_v1`.
- **Pack:** `records/runs/semantics_zones_anomalies/g1_24_core_fault_pack_v3__20261102T211912Z__apmc5__fb4a5b`, job 36670; proof set `docs/notebooks/g1_24_core_fault_pack_v3_full_fb4a5b`.
- **Decisions:** D-apmc5-863, D-apmc5-864 and D-apmc5-868 in `decisions.md`.
