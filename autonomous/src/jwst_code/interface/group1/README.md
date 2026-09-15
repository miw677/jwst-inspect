# Group 1 Scene Interface

This directory owns the narrow boundary between Group 1's published digital
twin and the Group 3 runtime. Group 1 owns target geometry, materials,
lighting, semantic labels, collision meshes, and scene safety zones. Group 3
keeps ownership of the dynamic inspector, PhysX stepping, mission state,
controller, reward, recording, and evaluation.

## Published workstation resource

The implemented stable entry is:

```text
/data/shared/assets/jwst_inspect_scene_v1.usd
```

It is a complete `/World` scene rather than a target-only asset. Use it with:

```bash
python -m launchers.run_autonomous \
  --scene-source group1 \
  --group1-scene-usd /data/shared/assets/jwst_inspect_scene_v1.usd
```

For WebRTC demonstration, the launcher exposes the same selection:

```bash
SCENE_SOURCE=group1 ./sbatch/run_webrtc.sh
```

`group1_adapter.py` mounts the complete Group 1 world at
`/World/envs/env_0`, retains its JWST geometry, materials, lights, labels, and
collision meshes, and adds only Group 3's controlled Inspector and overview
camera from `autonomous/scenes/simple_scene.usd`. The nested Group 1
`PhysicsScene` is deactivated because Isaac Lab owns the active simulation;
the published static collision meshes remain active.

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
the observation, safety rules, reset positions, and controller. The policy
therefore changes automatically when a compatible versioned Group 1 scene
changes these radii.

Group 1's `ApproachCorridor` is currently a sphere, not Group 3's directional
corridor. It supplies only the outer range. Group 3 continues to own the
directional approach angle, velocity limit, abort success rule, controller gains,
and force/torque commands. The Group 1 downstream smoke's 0.5 m/s value was
borrowed from an older Group 3 environment and is not treated as a Group 1
interface decision.

This adapter does not generate additional display rings. Flight trails and
camera sight lines are managed separately by the Isaac camera/display interface.

## Internal flow

1. `mount_group1_scene()` validates both input files, references the complete world,
   adds the Inspector/camera templates, and deactivates the nested physics solver.
2. `read_group1_scene_spec()` measures the five zone spheres and returns `Group1SceneSpec`.
   It calculates the shared world-to-mount transform once and reuses it for every zone center.
   Sphere radii retain their authored metre-valued attributes and must match their derived-radius metadata.
3. `mission_config_from_group1()` delegates configuration derivation to
   `autonomous/environment/task_rules.py`; it does not duplicate the flight rules.

The private helpers resolve files, add template references and validate individual zone measurements.

## Other reusable resources

The complete-scene reference includes Group 1's component hierarchy, materials,
lighting, semantic classes, LOD and static collision meshes. The documented v1.1 package also contains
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
