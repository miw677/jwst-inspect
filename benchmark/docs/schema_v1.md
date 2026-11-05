# Synthetic dataset schema v1 (G2-01)

Design doc for `benchmark/interface/synthetic_schema_v1.json` (owner: Crystal Huang /
chuang). Draft due 2026-08-14, frozen at DP-1 2026-09-03. The JSON file is the
machine-validatable schema; this doc covers everything else it needs: the decisions
behind it, the full file manifest (schema only covers `episode_metadata.json` — this
also covers every other per-frame file), known gaps against v0, and naming/versioning
conventions. Supersedes `naming_and_versioning.md`, which this file replaces.

**Status: frozen at DP-1 (2026-09-03), stub-scene scope.** Covers the Factory's
current flat per-frame output shape as validated (see "Validation evidence" below).
Group 1 taxonomy bridging (`group2_mask`), safety-zone geometry, the `bbox_NNNN.json`
definition, and frame-padding (4-digit vs. the agreed 6-digit) are explicitly out of
freeze scope, tracked as next-iteration work, not silently dropped. Seed is not on
this list: corrected to the project seed 50 at the config level 2026-09-02, verified
against real run manifests (job 3890, jobs 3901/3902) — see `decisions.md`,
2026-09-02 and 2026-09-03. One residual item, not blocking: the Factory source's own
fallback default (`materials.py`, `lighting.py`) still reads 42 if a config ever
omits the seed key; not observed to fire against any config in current use. G2-03
and G2-04 build against this as the stable target.

## 2026-09-01: rebuilt for the Factory's shape

The team decided (see `decisions.md`) to make the Factory
(`synthetic_data_factory`, Arturo Gamboa) the canonical generation path instead of
the Generator (`replicator_generate.py`), which this whole doc up to this point was
written against. `synthetic_schema_v1.json` is rewritten accordingly, now describing
what the Factory actually writes. Frozen at DP-1 on 2026-09-03, see the status line
above and `decisions.md`. Everything below this section, up to "File manifest,"
describes the retired Generator's shape and is kept as historical record, not
current contract.

**Scope of this rewrite.** Structural only. No Group 1 taxonomy bridging
(`group2_mask`) or safety-zone geometry (`zone_classes` /
`approach_corridor`/`keep_out_shell`/`standoff_shell`) yet — every group is still
building against stub scenes, so that bridging work is deferred to a later phase
(the Semantic Contract Adapter and Safety-Zone Adapter/Evaluator, both assigned to
Crystal in `FactoryV2EndtoEnd.html`), built once there's a real published scene on
each end to bridge to.

**New file manifest** (Factory writes one flat `dataset/` directory per run, no
episode concept, all read directly from a real run this session,
`run_20260901T022250Z_dff757`):

| File | Validates against | Notes |
|---|---|---|
| `run_manifest.json` (once per run) | `#/definitions/RunManifest` | `seed` is currently hardcoded 42, not the project seed (default 50) — known gap, not this schema's job to enforce, flag separately. |
| `frame_NNNN.json` | `#/definitions/FrameRecord` | Top-level `materials`/`cameras`/`lights`/`experiment`, keyed by USD prim path/name (dynamic keys, count varies with scene). Currently 4-digit (`frame_0000.json`); 6-digit padding per the convention below is a known gap here too, not yet implemented in the Factory. |
| `counterfactual_pair_NNNN.json` | `#/definitions/CounterfactualPair` | The Factory's real upgrade over the Generator: same frozen scene state, RT and PT rendered in one process, with explicit `same_camera`/`renderer_only_difference` proof flags. No equivalent in the old schema. |
| `bbox_NNNN.json` | not yet schema'd | Native bbox rows as a flat `[class_id, x_min, y_min, x_max, y_max, confidence]` array; no header/legend for `class_id` found alongside it. Worth asking Arturo where the id→class mapping lives before writing a definition for this one. |
| `refined_bbox_NNNN.json` | `#/definitions/RefinedBBox` | Connected-component refinement over the native boxes. No equivalent in the old schema; the Factory's own upgrade. |
| `depth_NNNN.npy` | opaque, passthrough | float32 HxW meters, same as the Generator's `distance_to_camera_*.npy`. |
| `depth_statistics_NNNN.json` | `#/definitions/DepthStatistics` | Per-frame depth QA sidecar (min/max/mean/finite-pixel). No equivalent in the old schema. |
| `semantic_segmentation_NNNN.png` | opaque, passthrough | colorized RGBA PNG |
| `segmentation_classes_NNNN.json` | `#/definitions/SegmentationClasses` | color→class legend. Taxonomy is the Factory's own `path_rules` classes (`satellite`, `spacecraft_bus`, `sunshield`, `deployment_structure`, `mid_booms`, `radiators`, `communications`, `optical_telescope`, `core_covers`, `cryogenic_system`, `propulsion`, plus compound overlap classes like `satellite,solar_array`) — not bridged to Group 1's published `group2_mask` yet, see scope note above. |
| `rgb_rt_NNNN.png`, `rgb_pt_NNNN.png` | opaque, passthrough | real-time and path-traced RGB, referenced by path from `counterfactual_pair_NNNN.json`. |

**Known gaps specific to the Factory** (tracked here, not silently dropped, not
enforced by the schema this phase):

- `task_label` — no task concept exists in the Factory at all (one flat run, not
  episodes with a task each).
- Camera intrinsics in the old schema's shape (`fx, fy, cx, cy, width, height`) —
  the Factory records USD-native intrinsics instead (`focal_length`,
  `horizontal_aperture`, `vertical_aperture`, etc.) inside `cameras.*.intrinsics`;
  no pixel-space fx/fy/cx/cy conversion is computed anywhere. Needed for any
  geometry-based R2P metric, not just pixel diffing.
- `inspector_state.standoff_m` / `.in_keep_out` — the Factory has no zone-geometry
  evaluation at all; this is exactly the Safety-Zone Adapter's job, deferred per
  the scope note above.
- Anomaly fields — no anomaly concept exists in the Factory (the Generator declared
  a 5-class enum; the Factory has none).

**Validation evidence.** Ran `jsonschema.validate()` (not just visual inspection)
against every file in the real 20-frame run (`run_20260901T022250Z_dff757`): all 20
`frame_NNNN.json`, all 20 `counterfactual_pair_NNNN.json`, all 20
`refined_bbox_NNNN.json`, all 20 `depth_statistics_NNNN.json`, all 20
`segmentation_classes_NNNN.json`, and `run_manifest.json` — 100% pass after one real
fix: materials with `randomized: false` (e.g. a `lambert1` entry with
`status: "review_required"`) omit `source`/`sampled`/`allowed`/`result`/`validation`
entirely, which the first draft's schema didn't account for and the validation run
caught directly, not from memory.

## Decisions (retired Generator shape, historical record)

| Decision | Status | Rationale |
|---|---|---|
| `frames[]` embedded in `episode_metadata.json`, not separate per-frame files | Shipping | Matches actual code and Chi Chun's `csiu/scripts1` draft independently — two implementations already agree |
| `camera_intrinsics` per-episode, not per-frame | Shipping | Matches code (computed once per episode) |
| 6-digit frame-number padding (`rgb_000000.png`) | Shipping, implemented + live-tested 2026-08-10 | `frame_padding=6` added to `writer.initialize()` in `replicator_generate.py`; verified via a real 20-episode Slurm run (`runs/20260810T004609Z-g2-6digit-20ep`) — every file produced as `rgb_000000.png` etc., schema validates 100%. See "Validator compatibility" below for the one downstream effect. |
| `camera_params_*.json` / `bounding_box_2d_tight_*` | Shipping, folded into schema as documented, opaque/passthrough | Already produced every run at zero marginal cost; disabling the writer flags loses real data for no benefit |
| Canonical location for `synthetic_schema_v1.json`: `interface/` vs `src/` | Open | Chi Chun's `schema_validator.py` defaults to a `src/`-relative path; this draft lives in `interface/`, matching the project convention for published contracts. Worth a note on the MR so the validator's default path gets pointed at it. |

## Known gaps vs. v0

Fields `synthetic_schema_v0.json` declared that the code has never written. Tracked
explicitly in `synthetic_schema_v1.json`'s per-field descriptions rather than silently
dropped. Decide per field, then implement or drop for good — don't carry indefinitely:

- `episode_metadata.scene_sha256`, `.code_git_sha` — reproducibility provenance, not
  written anywhere. `benchmark/asset_audits/` already computes sha256 for a scene
  file, so wiring in is mechanical, but needs Arturo's sign-off (his pipeline).
- `frames[].camera_extrinsics.quat_wxyz`, `frames[].inspector_state.quat_wxyz` —
  redundant today (orientation is fully reconstructable from `position_xyz_m` +
  `look_at_xyz_m`); only matters if a consumer wants the explicit quaternion.
- `frames[].inspector_state.lin_vel_mps`, `.ang_vel_radps`, `.in_corridor` — no
  velocity/corridor model exists anywhere in the pipeline (poses are independently
  sampled per frame, not simulated as a trajectory). Real gap if Group 3 needs
  kinematics, not just a missing field.
- `frames[].lighting_params.variant`, `.dome_intensity`, `.exposure` — no
  lighting-variant enum; dome light is fixed and never randomized/recorded; no
  exposure knob exists.
- `frames[].material_params.specular_scale` — no specular DR knob exists.
- `frames[].anomaly.anomaly_bbox_xyxy`, anomaly mask file — no anomaly-specific bbox
  or mask is produced anywhere. **The one gap most likely to matter to Group 3** if
  anomaly localization (not just classification) is in scope.

Most likely to need Group 3 input: velocity/corridor state and anomaly bbox.
Everything else above can go async.

## Follow-ups after this MR ships

1. `scene_sha256` / `code_git_sha` — get Arturo's timeline for wiring these in.
2. `dataset_manifest.json`'s `"schema"` key is hardcoded to the literal string
   `"synthetic_schema_v0.json"` in `replicator_generate.py` — bump to v1 once this MR
   merges. Not yet done.
3. Split policy (`sha256(SEED:episode_id)`, train/val/test fractions) is documented in
   `data_card.md` but has zero implementation in `replicator_generate.py` — needs an
   owner and a decision on whether splits are computed at generation time or later
   from the manifest.
4. Group 3 sign-off that per-frame fields cover vision-policy/R2P needs — no record
   this conversation has happened at all yet.

## Folder structure

Updated 2026-09-02 for the Factory's flat per-frame layout and the new `--prod <name>`
publish convention; the block below is what actually lands on disk, checked against a
real run.

```
/data/shared/datasets/<name>/                published dataset (never in git), e.g. jwst_synth_v0.1
  dataset/
    rgb_rt_0000.png, rgb_pt_0000.png         real-time / path-traced counterfactual pair
    depth_0000.npy, depth_preview_0000.png, depth_statistics_0000.json
    bbox_0000.json, bbox_preview_0000.png
    refined_bbox_0000.json, refined_bbox_preview_0000.png
    semantic_segmentation_0000.png, segmentation_classes_0000.json
    counterfactual_pair_0000.json, frame_0000.json
  experiment_manifest.json                   experiment_id (config+scene hash), seed, checksums
  run_manifest.json                          run_id, timestamps, run provenance
  config_snapshot.yaml                       frozen copy of the config that produced this run
```

`<name>` is chosen at publish time, `generate_dataset.py configs/x.yaml --prod jwst_synth_v0.1`
(same flag on `slurm_generate_dataset.sh`). Never a content hash or a run timestamp, so
downstream code can point at a fixed path without discovering it first. `experiment_id` and
`run_id` still live inside the manifests for provenance, just not in the path.

A dev/test run (no `--prod`) nests under
`/data/groups/benchmark/runs/experiments/<experiment_id>/runs/<run_id>/dataset/` instead,
which keeps multiple runs of the same config around side by side for comparison while
iterating.

## File manifest (retired Generator shape, historical record)

Verified against two real runs: a 1-episode/1-frame smoke test
(`runs/20260810T035436Z-g2-stub-scene-bridge-pipeline-test/`) and a 20-episode run
with 6-digit padding (`runs/20260810T004609Z-g2-6digit-20ep/`, all 5 anomaly classes
observed). `episode_metadata.json`'s own structure is in `synthetic_schema_v1.json`;
everything else — the other per-frame/per-episode files the writer produces — is here.

**Per run, dataset root** — `dataset_manifest.json`: `seed`, `episodes`,
`frames_per_episode`, `renderer`, `resolution`, `scene`, `schema` (hardcoded to the v0
string, see follow-ups), `entries[]` (`episode`, `task`, `frames`, `anomaly`). Never
documented in any prior schema version.

**Per episode (`episode_{episode_id:05d}/`):**

| File | Format | Notes |
|---|---|---|
| `episode_metadata.json` | see `synthetic_schema_v1.json` | |
| `rgb_{frame:06d}.png` | RGBA uint8, HxWx4 | v0 said 3-channel; actual output always includes alpha. **Known issue:** renders pure black as of 2026-08-10 — environment-level Isaac Sim tonemap defect, not our code (see stub-scene-bridge session notes), escalation drafted not sent. |
| `distance_to_camera_{frame:06d}.npy` | float32, HxW, meters | |
| `semantic_segmentation_{frame:06d}.png` + `_labels_{frame:06d}.json` | RGBA uint8 color-coded PNG + color→class JSON sidecar | v0 said dtype `uint32`; wrong, corrected here. Colors are opaque per-run IDs, never stable across runs. |
| `instance_segmentation_{frame:06d}.png` + `_mapping_{frame:06d}.json` + `_semantics_mapping_{frame:06d}.json` | RGBA uint8 color-coded PNG + color→prim-path JSON + color→class JSON | Third sidecar (`_semantics_mapping_`) never documented before this draft. |
| `bounding_box_2d_tight_{frame:06d}.npy` + `_labels_{frame:06d}.json` + `_prim_paths_{frame:06d}.json` | structured npy (`semanticId` u32, `x_min/y_min/x_max/y_max` i32 pixels, `occlusionRatio` f32 or -1 sentinel) + semanticId→class JSON + positional prim-path array | Never in any prior schema version. Row *i* of the npy corresponds to `prim_paths[i]`. |
| `camera_params_{frame:06d}.json` | opaque object, `BasicWriter`'s own format (`cameraFocalLength`, `cameraViewTransform`, etc.) | Not our contract — Replicator/Isaac-Sim owns this shape, can change on a version bump. Treat as passthrough. |
| `metadata.txt` | JSON content despite the extension: `{"name": "BasicWriter", "version": ..., "replicator_global_seed:": ...}` | `BasicWriter`'s own per-episode boilerplate, not a Group 2 field. Documented so tooling doesn't flag it as unexpected. |

## Validator compatibility (against Chi Chun's `csiu/scripts1`, tested 2026-08-10)

- **Flat schema required.** An earlier draft nested the real JSON-Schema under an
  `episode_metadata_json_schema` key alongside file-manifest content.
  `jsonschema.validate()` silently ignores unrecognized top-level keywords, so that
  nested form passed a payload missing every required field. `synthetic_schema_v1.json`
  is now flat, pure JSON-Schema — retested, real data passes and a garbage payload
  correctly fails on `'episode_id' is a required property`.
- **`validate_sensor_suite.py`'s RGB check reads the alpha channel.**
  `np.max(np.array(img))` runs over all 4 RGBA channels; a fully-black RGB frame with
  full alpha reports `255` and passes the `min_rgb_max_intensity: 50.0` threshold. Worth
  flagging to Chi Chun (G2-03) since it means his suite isn't catching the black-RGB bug
  currently blocking Chloe's baseline — fix is `arr[..., :3]` instead of `arr`.
- **6-digit padding needs a matching update in `validate_sensor_suite.py`.** It was
  written against 4-digit filenames, from before the padding decision above existed.
  Run against the 20-episode 6-digit output: `schema_compliance_rate: 1.0`, but
  `rgb_validity_rate: 0.0` and `mean_depth_rmse_meters: 999.0` (the function's no-data
  fallback) — both checks build `f"rgb_{frame_idx:04d}.png"` /
  `f"distance_to_camera_{frame_idx:04d}.npy"`, which no longer match anything on disk.
  Expected fallout of the padding decision landing after the suite was written, not a
  bug in it — flagging so a report doesn't read "RGB and depth both failed" when the
  real cause is filename width. Fix is `04d` → `06d` in both spots.

## Seed / version scheme

- Dataset version: `<name>_v<major>.<minor>` (`jwst_synth_v0.1`, `v0.2`, `v1.0`) —
  already the convention.
- Episode id: `episode_{ep:05d}`, seed = `DATASET_SEED + ep` — already implemented,
  reproducible.
- Scene provenance: needs `scene_sha256` wired in (see known gaps above).
- Splits: needs an owner (see follow-ups above).
