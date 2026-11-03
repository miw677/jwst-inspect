# Group 1 Scene Interface

This directory owns the narrow boundary between Group 1's published digital
twin and the Group 3 runtime. Group 1 owns target geometry, materials,
lighting, semantic labels, collision meshes, and scene safety zones. Group 3
keeps ownership of the dynamic inspector, PhysX stepping, mission state,
controller, reward, recording, and evaluation.

## Scene entry

The Dashboard **Run scene** dropdown offers **Simple**, **JWST**, **Roman** and **Solar**. Choose before starting;
the selection applies to both Live WebRTC and headless and is saved in the run configuration.

| Choice | Composition | Contents |
| --- | --- | --- |
| JWST | `group1_scene/jwst_scene.usda` | Pinned JWST v2, Inspector v2 and the independent overview camera. |
| JWST evaluation (`jwst_eval`; CLI, harness and the in-flight Kit panel, not the Dashboard launch form) | `group1_scene/jwst_eval_scene.usda` | Published JWST v3 read in place under Group 1's evaluation lighting, Inspector v2 and the same overview camera. |
| Roman | `group1_scene/roman_scene.usda` | Pinned Roman v3, the same Inspector and Roman semantic regions. |
| Solar | `group1_scene/solar_scene.usda` | Published JWST, the Inspector and the solar system with orbital data. |

JWST, Roman and Solar use the complete runtime snapshot at `/data/groups/autonomous/runs/g3_runtime_20261003`
through `../runtime_assets.json`. Raw geometry, textures and stars are pinned inside it as well. The original
`asset_lock.json` content identity and Inspector physics contract remain unchanged for BC compatibility.
Their Inspector/camera assemblies are independent of Simple; JWST and Roman do not load Solar playback.
Startup verifies the selected component's copied bytes and never falls back to a newer shared release.

### JWST evaluation mode

`jwst_eval` is the scene for R2P evaluation captures. Group 1 rejected our L0 lighting (the halved Sun, the
2000-intensity star dome and the six `InspectionFill*` lights of `jwst_scene.usda`) for benchmark and R2P captures,
and its G1-04 evaluation lighting notice names `sunshield_backlit`, the only flight-reachable preset, as the
evaluation lighting for JWST. The wrapper therefore references the published JWST v3 and selects that variant
on `/World/Environment`; it adds no light, so the published Sun and star dome apply as Group 1 authored them.
The Inspector reference and the overview camera are the ones `jwst_scene.usda` uses, and the Inspector stays v2.

- **Pinned in place, not copied:** `@locked:jwst_v3@` resolves to the version path
  `/data/shared/assets/digital_twin/jwst_inspect_scene/versions/v3/jwst_inspect_scene_v3.usda`, never through
  `current/`. The pin lives in `../published_assets.json` (version path, root, closure and the sha256 of the
  version's `PUBLICATION_MANIFEST.csv` and `PUBLICATION.json`), beside `../runtime_assets.json`, which stays
  byte-identical so the snapshot modes, the BC viewpoint table and BC checkpoints keep their identity.
- **Verified before it binds:** `runtime_assets.verify_published_asset` refuses a version folder or root whose
  real path differs from the pinned one (a `current/` pointer, a candidate, a symlinked or moved folder), a
  manifest or record whose sha256 differs from the pin, a record that is a candidate or names another
  deliverable or version, any changed or missing root and `layers/` row of the manifest, and any input of the
  record outside `/data/shared/assets` and `/data/shared/raw` or with other bytes. The v3 layers reference raw
  geometry and the star map under `/data/shared/raw`; those are the record's inputs and are hashed too.
- **Every recorded input is held, composed or not:** the v3 record also lists derivation inputs the composition
  never opens (v2's `PUBLICATION_MANIFEST.csv` and the raw `shading_network_model_a.json`). The check holds them
  too, so the flight refuses a version whose record no longer reproduces; if the administrator withdraws v2's bytes
  or removes that raw file, every `jwst_eval` flight stops at bind with the missing path named, although nothing it
  composes changed, until the pin moves to a version whose record holds.
- **What changes and what does not:** v3 is v2 with five MDL normal-map inputs tagged `colorSpace="raw"`; the
  zones, labels, prims and geometry are v2's. `python -m interface.group1.scene_composition --scene-mode jwst_eval
  --compare jwst --require-equal zones geometry inspector` composes both modes through the flights' own
  `load_scene` (pxr only, a CPU job) and compares them; on 2026-10-27 UTC (Slurm jobs 27006 and 27007, both
  interpreters) zones, geometry (6,192 prims, 3,280 labelled, the same survey triangles) and the Inspector were
  equal, and only the lighting, the raw-tagged inputs (91 against 86) and the provenance differed. The exported
  `viewpoint_table_jwst_eval.json` has the same `table_sha256` as the JWST table.
- **Selection:** `--group1-scene-mode jwst_eval` on the launcher, `--scene jwst_eval` on `launchers.run_cli`,
  `GROUP1_SCENE_MODE=jwst_eval` for the batch wrapper, `R2P_GROUP1_SCENE_MODE=jwst_eval` for the R2P harness.
  The Dashboard launch form does not offer it; the in-flight Kit panel (Scene & mission) lists it and can switch
  the next flight to it. Flights record the pin under `scene.source_contract.published_assets`;
  `jwst` mode records nothing new and composes exactly what it did before.

The same selection reaches both launchers:

```bash
SCENE_SOURCE=group1 GROUP1_SCENE_MODE=jwst bash sbatch/run_webrtc.sh
SCENE_SOURCE=group1 GROUP1_SCENE_MODE=solar sbatch sbatch/run_batch.sbatch
```

Use either mode with either launcher. The Python flags are `--scene-source group1 --group1-scene-mode jwst`
or `jwst_eval` / `roman` / `solar`. `GROUP1_SCENE_USD` / `--group1-scene-usd` is an optional explicit override; leave it empty for
normal selection. Dashboard clears inherited overrides and passes the selected mode in its saved JSON.

`group1_adapter.py` mounts this composition at `/World/envs/env_0`. It retains
the published JWST geometry, materials, labels, zones and collision meshes.
The [scene folder](group1_scene/README.md) supplies its own Inspector, cameras,
background and lighting; Simple is independent. The nested Group 1
`PhysicsScene` is deactivated because Isaac Lab owns the active simulation;
the published static collision meshes remain active.

Only Solar creates the background runtime and overview controls. `group1_solar_system.py` samples the packaged orbital data at one ephemeris second per simulation second.
Its display path keeps fixed JWST-centred axes and updates background bodies, lights and guides.
Optional Solar dynamics separately consume the pinned force/ephemeris inputs; JWST/Roman remain zero-orbit modes. `interface/isaac/isaac_solar_overview.py` owns the near/solar camera presets,
logarithmic zoom and labels. See the [scene guide](group1_scene/README.md) for controls and approximation limits.

## Safety values consumed by the policy

The adapter reads the five authored sphere prims from the composed USD instead
of duplicating their values in the controller. Documented v1.1 reference values
are listed below; loading uses the actual USD attributes, not this table.

| Group 1 prim | Runtime meaning | Published radius |
| --- | --- | ---: |
| `KeepOutShell` | Group 3 `keepout_m` | 19.690 m |
| `StandoffShell` | Group 3 `standoff_m` | 27.395 m |
| `ApproachCorridor` | Group 3 outer `max_range_m` | 41.093 m |
| `MirrorSurvey` | future component coverage region | 23.115 m |
| `SunshieldSurvey` | future component coverage region | 23.115 m |

All zone centres must coincide; that point becomes the mission origin used by
the observation, safety rules, reset positions, and controller. The policy consumes those measured radii from the pinned composition. An upstream release update
does not change them; adopting a different scene is an explicit baseline change requiring validation.

Group 1's `ApproachCorridor` is currently a sphere, not Group 3's directional
corridor. It supplies only the outer range. Group 3 continues to own the
directional approach angle, velocity limit, abort success rule, controller gains,
and force/torque commands. The Group 1 downstream smoke's 0.5 m/s value was
borrowed from an older Group 3 environment and is not treated as a Group 1
interface decision.

This adapter does not generate additional display rings. Flight trails and
camera sight lines are managed separately by the Isaac camera/display interface.

## Internal flow

1. `mount_group1_scene()` validates the composition's metre/Z-up coordinates,
   mounts it, checks the Inspector/cameras, and deactivates the nested physics solver.
2. `read_group1_scene_spec()` measures the five zone spheres and returns `Group1SceneSpec`.
   It calculates the shared world-to-mount transform once and reuses it for every zone center.
   Sphere radii retain their authored metre-valued attributes and must match their derived-radius metadata.
3. `mission_config_from_group1()` delegates configuration derivation to
   `autonomous/environment/task_rules.py`; it does not duplicate the flight rules.

The private helpers resolve the scene file and validate individual zone measurements.

## Other reusable resources

The complete-scene reference includes Group 1's component hierarchy, materials,
semantic classes, LOD and static collision meshes. The documented v1.1 package also contains
`asset_manifest.csv`, `acceptance_report.json`, `coordinate_frames.md`, and
validation renders for provenance and visual QA.

The safety origin is measured from the common authored zone center. Visual camera
pointing already uses a separate center: `GROUP1_VISUAL_TARGET_CENTER_M`, currently
`(-4.460, 0.000, 5.229)` in mount-local metres. This is the documented v1.1 value,
not a bounding-box measurement made during loading. Review it when adopting a new
published asset; it does not replace the safety origin.

## Target-only compatibility path

The older `--target-usd` option is retained only for a true target-only asset
used with `--scene-source simple`. It must provide a target-centred default
prim in metres and Z-up. It must not be combined with the complete Group 1
scene.
