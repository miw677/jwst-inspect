# Group 2 Data Interface

This directory owns the boundary between Group 2 sensor/perception outputs and
the Group 3 mission observation. It does not own the perception model,
controller, mission rules, coverage state, abort state, or simulator dynamics.

## Live paired capture

`Group2Capture` keeps a single lifecycle for standalone and resident-seat execution:

1. Initialize the hidden sensor viewport, verified Factory renderer and storage.
2. Begin an episode, retaining stream-wide frame IDs across episodes.
3. Build the pre-action record and enter the existing Isaac physics/display guard.
4. Check the physical snapshot against the supplied truth state, synchronize the camera and prepare staging.
5. Capture RT then PT with sensor updates enabled; wait for each PNG to decode at the expected dimensions.
6. Disable sensor updates, restore guides/display and verify unchanged physics before publishing the pair.
7. Record the commanded action and next-step telemetry, finalize the episode, then release owned resources.

`capture()` and `capture_async()` drive the same `_capture_frame_steps()` generator with different application
update functions. Physics guarding and camera transforms stay in the Isaac/core interfaces; this module only
checks that the capture inputs agree. Storage continues to own publication, CSV output and retention.

The reviewed Factory source hash and existing update/file-write limits are unchanged. A completed GPU readback
future is insufficient by itself: `_write_viewport_png_steps()` also waits for the actual file to be decodable.
Errors before publication preserve a failed-frame record; a completed pair is published only after the guard
exits successfully. Cleanup attempts camera release even if widget destruction fails, and always attempts
storage close after the sensor cleanup block.

## Per-episode flight data

`group2_storage.py` keeps storage contracts first, followed by the writer lifecycle,
readers, CSV operations, filesystem protection and the offline CLI. The writer's public
order is `begin_episode` -> `prepare_frame` -> `commit_pair` -> `end_episode` -> `close`.
Its internal stages separately handle cache initialization, retention and pair publication.

Publication preserves the existing failure boundaries: stage both PNGs and metadata,
publish any archive and the live pair directory, update `latest.json`, then append the CSV.
Old live files are recycled last. A failed CSV append leaves already published images
available for reconstruction. Closing an unfinished episode marks it interrupted and
clears temporary live images while retaining archived pairs and their table.

Registered cross-run archive metadata is reused during retention instead of being read twice.
`validate_storage_path()` is the shared public path check for storage and Dashboard readers;
recursive removal still checks the entire owned subtree, including Windows junctions.

New archived episodes automatically contain `flight_data.csv`, written by
`group2_storage.py` through `Group2Storage`. The header is created with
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

The 19 columns (`group2_storage.CSV_COLUMNS`) are
`step,time_s,rt_path,pt_path,x,y,z,qx,qy,qz,qw,vx,vy,vz,wx,wy,wz,episode_id,phase`;
the original 17 are followed by the episode identity and the capture phase.
Paths are relative to the episode, and each row describes both renderers at
the same pre-action state. Positions use the mission target frame in metres;
attitude uses xyzw; linear and angular velocities use m/s and rad/s. Full camera
calibration, coordinate conventions and provenance remain in each `frame.json`.

To rebuild one episode after its writer has stopped, run from `jwst_code`:

```bash
python -m interface.group2.group2_storage /path/to/episode_directory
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

The proposed three-branch experiment is not wired into the live flight.
`predict_frame_states(frame, model)` validates paired estimated states.
The experiment caller must create equivalent independent policy histories and
execute those policies explicitly. `autonomous.evaluation.metrics.compare_actions`
compares supplied actions only; matched future trajectories require matched
physics instances and an actual compatible model.

“Estimated position” in the short diagram means a complete policy state here.
The current 6-DoF policy also requires target-relative attitude, linear
velocity, and angular velocity. A Pmodel that returns position alone cannot
safely drive this policy.

## Implemented adapter

- `group2_reader.py`: existing flat Factory releases, frame metadata and lazy model inputs; no live capture.
- `group2_adapter.py`: prediction validation, state/observation conversion and
  truth-state serialization; no policy execution or NBV state.
- `group2_capture.py`: paired live capture and transition links.
- `group2_storage.py`: cache, archives, retention and flight-data CSV generation/export.

The state adapter separates two paths:

- Predictions: `PerceptionStateEstimate.from_mapping()` validates the external contract and builds a
  single-inspector float64 `TargetRelativeState`. Observation construction delegates to the core;
  coverage and abort status come from the caller. `predict_frame_states()` processes RT then PT with the
  same model and rejects mismatched frame/renderer identities before returning estimates.
- Capture records: `copy_inspector_state()` validates and copies a NumPy-compatible single-inspector state
  into independent float32 arrays. `serialize_inspector_state()` returns the existing four JSON component
  lists in their established order. Capture uses this path without running the perception model.

The adapter verifies declared coordinates/units; it does not perform camera-to-body frame transformations.
Reported confidence is range-checked, not used as a decision threshold. Prediction component properties
read the same core state rather than storing another copy of position, orientation or velocity.

The old `group2_state.py` decision tracker was removed. The task environment
owns one phase/coverage/NBV history regardless of capture selection.
USD camera I/O is now in `interface/isaac/isaac_camera_display.py`; pose mathematics is
in `autonomous/environment/flight_math.py`. See the [package structure and runtime overview](../../README.md).

The dataset reader accepts a release root containing `run_manifest.json` and `dataset/`.
It uses this sequence:

1. `Group2Dataset` opens the manifest and discovers frame IDs in numeric order.
2. `load_frame()` reads four sidecars, then validates the pair controls, selected camera and run identity.
3. `Group2FrameBundle` retains both RGB paths and shared auxiliary paths/metadata.
   Recorded workstation RGB paths are resolved by basename in the local `dataset/` directory.
4. `model_input(renderer)` checks selected RGB read access and returns paths/metadata without decoding images.
   Depth access is optional in `require_readable_model_inputs`; `load_depth()` loads it separately,
   disallows pickle and checks `(height, width)` while preserving the saved array dtype.

The reader checks the declared pairing controls; those declarations alone do not independently prove
rendered image equivalence or visual quality. Camera viewpoint metadata remains separate from Inspector state.
This flat-release reader is not the reader for our rolling `group2_capture` episode archives.

Given an accessible release in this layout:

```python
from interface.group2.group2_reader import Group2Dataset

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

## U2 handoff fixtures (provisional)

`u2_handoff.py` produces the CP v3 U2 package for Group 2: a schema-valid
trajectory, command and event fixture plus one temporal-fault fixture
(observation dropout with a zero-order-hold controller). It drives the real
task core and scripted controller with a stand-in rigid-body integrator, so
its output is synthetic: no PhysX, scene, images or sensor model. Streams are
separated by privilege (`truth_state.csv` restricted; `observations.csv`,
`commands.csv`, `events.csv` permitted), acquisition and receipt times are
kept apart, commanded and applied actions are both recorded with the
next-state index, and dropped measurements stay blank.

```bash
# from jwst_code; generation needs NumPy and Torch
python -m interface.group2.u2_handoff generate --out ../../interface/u2_handoff/v0.1-provisional
# validation and the consumer example need the standard library only
python -m interface.group2.u2_handoff validate ../../interface/u2_handoff/v0.1-provisional
python -m interface.group2.u2_handoff consume ../../interface/u2_handoff/v0.1-provisional/fault_observation_dropout
```

The contract is provisional because no Group 2 schema, validator,
`measurement_register.yaml`, `observation_contract.json` or frozen U1 contract
exists in this repository; `manifest.json` lists what is missing. Passing the
validator is not Group 2 acceptance, and the publication destination is
recorded as pending team approval.
