# Group 2 Data Interface

This directory owns the boundary between Group 2 sensor/perception outputs and
the Group 3 mission observation. It does not own the perception model,
controller, mission rules, coverage state, abort state, or simulator dynamics.

## Per-episode flight data

New archived episodes automatically contain `flight_data.csv`, written by
`group2_export_dataset.py` through `Group2Storage`. The header is created with
the episode; each committed RGB pair adds and flushes one row. No image archive
means no CSV. Existing retention rules remove each CSV with its episode.

```text
episode_.../
|-- episode.json
|-- flight_data.csv
|-- step_00000000/
|   |-- rgb_rt.png
|   |-- rgb_pt.png
|   `-- frame.json
`-- step_00000100/
    |-- rgb_rt.png
    |-- rgb_pt.png
    `-- frame.json
```

The 17 columns are
`step,time_s,rt_path,pt_path,x,y,z,qx,qy,qz,qw,vx,vy,vz,wx,wy,wz`.
Paths are relative to the episode, and each row describes both renderers at
the same pre-action state. Positions use the mission target frame in metres;
attitude uses xyzw; linear and angular velocities use m/s and rad/s. Full camera
calibration, coordinate conventions and provenance remain in each `frame.json`.

To rebuild one episode after its writer has stopped, run from `jwst_code`:

```bash
python -m interface_group2.group2_export_dataset /path/to/episode_directory
```

This standard-library exporter checks image presence, episode identity, state
dimensions, finite values, quaternion normalization, time and capture markers.
It writes a temporary CSV and replaces the previous table only on success.
Legacy fixed-camera captures lack the required PhysX camera-follow marker and
are rejected; CSV export does not repair them or certify visual training quality.
Select and publish a stable dataset before using rolling archives for training.

## Historical workstation snapshot (2026-09-03)

Read-only inspection on 2026-09-03 found a small release at
`/data/shared/datasets/jwst_synth_v0.1`:

- 20 independent frames at 1024 x 1024;
- paired RealTimePathTracing and PathTracing RGB;
- depth, semantic segmentation, bounding boxes, and JSON sidecars;
- `randomize_each_frame: true`, so the frames are not a flight trajectory;
- no published pose/state model or checkpoint in `/data/shared/checkpoints`;
- the published RGB files are not currently readable by the Group 3 account;
- the live schema is still draft and the release still uses Group 2's private
  scene rather than the current Group 1 scene.

The present semantic-segmentation baseline cannot produce the position,
attitude, or velocity required by the controller.

## Intended three-branch comparison

The integration follows the same policy under three observation sources:

```text
Group 2 rgb_rt_####.png -> same Pmodel -> estimated RT state -> same policy -> RT action -> RT PhysX clone -> next RT state
Group 2 rgb_pt_####.png -> same Pmodel -> estimated PT state -> same policy -> PT action -> PT PhysX clone -> next PT state
Group 3 true PhysX state -------------------------------> same policy -> GT action -> GT PhysX clone -> next GT state
```

`compare_policy_actions(...)` implements this comparison through the three
actions. The caller owns three matched simulator instances and applies those
actions to obtain next states. All three instances must start from the same
physical state and use the same dynamics, seed, mission state, and policy; only
the RT/PT visual observation is different.

“Estimated position” in the short diagram means a complete policy state here.
The current 6-DoF policy also requires target-relative attitude, linear
velocity, and angular velocity. A Pmodel that returns position alone cannot
safely drive this policy.

## Implemented adapter

The interface is split into two files with separate responsibilities:

1. `group2_reader.py` owns `Group2Dataset`, which reads and cross-checks the
   current flat Factory release. It
   relocates workstation absolute RGB paths by basename so a copied release is
   portable, but requires all five paired-render controls to be true.
2. `group2_adapter.py` owns `PerceptionStateEstimate` and
   `compare_policy_actions`. It validates future state-estimator output,
   converts it to the shared 18-value observation, gives paired RT/PT inputs to
   one Pmodel, and returns RT, PT, and GT actions for three PhysX branches.

The dataset reader can be used now after the release is copied or permissions
are fixed:

```python
from interface_group2.group2_reader import Group2Dataset

dataset = Group2Dataset("/data/shared/datasets/jwst_synth_v0.1")
frame = dataset.load_frame(0)
frame.require_readable_model_inputs("realtime")
depth = frame.load_depth()
```

The future model output must be a versioned mapping like this:

```python
prediction = {
    "schema_version": "group2-perception-state-v1",
    "frame_id": 0,
    "renderer": "realtime",
    "coordinate_frame": "target",
    "units": "m-rad-s",
    "quaternion_order": "xyzw",
    "position_target_m": [25.0, 0.0, 0.0],
    "quaternion_target_xyzw": [0.0, 0.0, 0.0, 1.0],
    "linear_velocity_target_mps": [0.0, 0.0, 0.0],
    "angular_velocity_target_radps": [0.0, 0.0, 0.0],
    "confidence": 0.95,
}
```

Use `prediction_to_policy_observation(...)` after Group 3 supplies the current
`coverage_fraction`, `abort_requested`, and mission configuration. These fields
remain Group 3 state rather than perception outputs.

## Safety boundary

Camera world position is viewpoint metadata, not inspector kinematics. These
modules never substitute it for inspector position and never invent missing
attitude or velocity. They are not wired into `run_autonomous.py` yet because
no compatible Group 2 state estimator or readable published model exists. A
closed-loop integration additionally needs preprocessing and checkpoint
versions, camera-to-inspector extrinsics, target-frame conventions, confidence
handling, and synchronized temporal inputs for velocity.
