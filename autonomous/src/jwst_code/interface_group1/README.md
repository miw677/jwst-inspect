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
python -m autonomous.run_autonomous \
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
camera from `scenes/simple_scene.usd`. The nested Group 1
`PhysicsScene` is deactivated because Isaac Lab owns the active simulation;
the published static collision meshes remain active.

## Safety values consumed by the policy

The adapter reads the five authored sphere prims from the composed USD instead
of duplicating their values in the controller. For the currently published
v1.1 asset they are:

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
20-degree approach angle, velocity limit, abort success rule, controller gains,
and force/torque commands. The Group 1 downstream smoke's 0.5 m/s value was
borrowed from an older Group 3 environment and is not treated as a Group 1
interface decision.

Red and green display rings are generated at the authored keep-out and
standoff radii for demonstration only; they do not participate in collision or
mission decisions.

## Other reusable resources

The complete scene automatically brings in Group 1's component hierarchy,
98 bound materials, three lighting variants, semantic classes, working LOD,
and 1,600 static collision meshes. The version package also contains
`asset_manifest.csv`, `acceptance_report.json`, `coordinate_frames.md`, and
validation renders for provenance and visual QA.

The current asset's geometric bounding-box centre is not the observatory-frame
origin. Future camera pointing and mesh-visible coverage should use the centre
documented by Group 1, while safety remains tied to the actual authored zone
centre.

## Target-only compatibility path

The older `--target-usd` option is retained only for a true target-only asset
used with `--scene-source simple`. It must provide a target-centred default
prim in metres and Z-up. It must not be combined with the complete Group 1
scene.
