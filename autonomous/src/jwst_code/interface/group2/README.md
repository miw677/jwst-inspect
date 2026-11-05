# Group 2 Data Interface

> How to produce, export, validate and read these deliveries, with both pose conventions side by side:
> [GROUP2_DELIVERIES.md](GROUP2_DELIVERIES.md) (2026-10-19), including "Run it yourself from the shared clone" for Group 2's own
> accounts; ready-made trajectory datasets for the three scenes are at `/data/groups/autonomous/runs/datasets/`.

## Option A / Option B capture output — 2026-10-15

Choose `--group2-option A`, `B` or `both` before starting a run. The shared configuration is
`capture.option=optionA|optionB|both` (the CLI also accepts `optionA` and `optionB`). The default is A,
preserving the prior pose-output purpose. Automatic capture and manual photos follow the same selection;
only the selected option directories are created. The following tree shows the `both` selection under
the executing account's output root:

```text
group2/
  optionA/
    auto_capture/<flight-id>/episode_<identity>/
      frames.csv, labels.csv, calibration.json, manifest.json
      step_<step>/rgb_rt.png, rgb_pt.png, frame.json
    manual_capture/<flight-id>/
      frames.csv, labels.csv, calibration.json, manifest.json
      step_<step>_<capture-id>/rgb_rt.png, rgb_pt.png, metadata.json
    u2_handoff/<controller>/<flight-or-learning-id>/
  optionB/
    auto_capture/<flight-id>/episode_<identity>/
      pairs.csv, calibration.json, manifest.json
      step_<step>/rgb_rt.png, rgb_pt.png, frame.json, <four GT files>
    manual_capture/<flight-id>/
      pairs.csv, calibration.json, manifest.json
      step_<step>_<capture-id>/<images, metadata and four GT files>
```

With `both`, one physical capture supplies both options; images are copied, not rendered again. A and B retain the same
capture ID, source flight ID, capture-session ID, frame number, episode and simulation time. Their archive
directory keys may differ. Both automatic archives obey the configured retention; manual photos remain
permanent. Historical folders remain readable and are not moved or deleted. Explicit A-only/B-only output
paths keep priority and use the selected compact format. The `both` selection requires the canonical
`group2/optionA/{auto_capture,manual_capture}/<run>` primary layout so its B destination is unambiguous;
an incompatible custom path is rejected before capture. Legacy storage callers without a delivery selector
retain their established format.

`frames.csv` is one row per RGB image; `labels.csv` is one row per capture, shared by its RT/PT images.
Labels contain camera position (metres), target-to-camera XYZW quaternion, camera-origin linear velocity
(m/s) and angular velocity (rad/s), with both velocities expressed in target axes. Camera linear velocity
includes the rigid offset term `v_body + omega_target cross offset_target`. Target axes are world-aligned
and translated by the recorded mission origin. These labels are not the old Inspector-body x/y/z columns.
`calibration.json` records actual intrinsics/extrinsics and their conventions. v1 consumes seven pose
labels; a temporal v2 consumer additionally uses six velocity labels and actual acquisition time gaps.
Manual images do not become continuous sequences merely by sorting filenames.

`pairs.csv` is one row per RT/PT pair with four GT references and explicit GT availability. Selecting B or
both includes semantic GT for camera-enabled JWST/Solar flights; A disables GT. Roman semantic GT remains
unsupported. The old separate `--capture-semantic-gt` setting is retained for configuration compatibility.
Historical RGB-only B captures remain readable with unavailable GT, never invented masks.
Fine-class colored GT and its mapping remain alongside the
eight-family ID mask; background 0, Inspector 9 and ignore 255 are separate. Original Total/region
coverage, gate results and full control-step telemetry stay in the numerical flight output, not these tables.
New option archives do not write the wide legacy `flight_data.csv`; legacy archives remain readable.

Use the shared CLI `--archives <flight-id>` or Dashboard archives to locate the selected outputs. Camera-disabled
headless flights and current BC flights do not create images. Enabled U2 streams belong only to A and are
available with A or both; B-only selection does not create an A U2 directory.
An output layout does not enable vision-based flight: current Scripted/BC navigation still uses truth.

For a stopped automatic episode or a manual-photo root, export an independent directory using the
existing module entry point (absolute paths below are placeholders):

```bash
python -m interface.group2.component_gt --episode-dir /SOURCE_CAPTURE_DIRECTORY \
  --output /NEW_OPTION_A_DELIVERY --option optionA --dataset-role train
python -m interface.group2.component_gt --episode-dir /SOURCE_CAPTURE_DIRECTORY \
  --output /NEW_OPTION_B_DELIVERY --option optionB --dataset-role train
```

B's non-test export requires verified GT and retains the G2 `index_factory`/`SegDS` flat filenames. Historical RGB-only B
captures remain valid saved pairs with `gt_status=not_available`, but cannot produce a labelled training export.
They can produce explicit prediction-only `--dataset-role test` exports. Each exporter reads its selected
source directory independently; A-only needs no B sibling or masks, and B-only needs no A sibling or pose labels.
The B export is not the old local
`Group2Dataset` run-manifest format. A reuses the exact pose-table conversion used during capture;
non-test A exports can include validated U2 packages with `--u2-package /U2_PACKAGE`.
Both export kinds carry their images and a sequence index with acquisition identity and time; hash
filenames are not temporal order. `development` is the default seed-grouped split and is not a registered
benchmark. Explicit `train`/`validation` exports contain answers. An explicit `test` export contains only
prediction inputs and static calibration, with no pose labels, masks, truth metadata or U2 answers;
keep the source answers privately for scoring. Entire paired flights must remain in a single partition.

Responsibilities: `capture_delivery.py` owns compact tables, identity and camera-label conversion;
`group2_storage.py` and `manual_capture.py` own paired publication/lifetime; `delivery_export.py` owns
portable stopped-data exports. Camera rendering, the pinned Factory, flight policy and physics are shared.

## Component GT extension — 2026-10-15

Selecting B/both enables `capture.semantic_gt`, adding same-frame fine semantic GT and a stable eight-family
ID mask to the RT/PT capture. Metadata is `group3-live-capture-v3` for GT captures; RGB-only capture retains v2.
The full image is labelled, independent of selected inspection regions. Background 0 and inspector 9
remain separate from the eight target families; the supplemental ID mask reserves 255 for unlabelled pixels.
Legacy `flight_data.csv` appends task/coverage context, four GT paths, taxonomy and GT verification fields;
new option directories use the compact tables above.
Automatic/manual storage publishes the entire file set atomically after physics-freeze validation.

`component_gt.py` owns the temporary USD semantic layer, mapping validation and portable Factory export.
Existing pinned Factory files and dependency hashes remain unchanged. The published Group 2 reader at
139a127 loaded four actual native frames through `index_factory`, color decoding and `SegDS`; this is
format evidence, not model or navigation qualification. Its UNLABELLED-to-background behavior remains
unchanged; the extra ID mask preserves ignore 255 for consumers that explicitly support it.

See [SEGMENT_NBV.md](../../SEGMENT_NBV.md) for filenames, taxonomy, export commands, seed-grouped splits,
coverage semantics and the separation between supervision output and truth navigation.

**Local workspace audit references:** plain paths to `outputs/` or `group2_interface_revision/`
refer to records outside this package. Those records are not included in a `jwst_code` checkout;
the package documentation and source links remain clickable.

This directory owns the boundary between Group 2 sensor/perception outputs and
the Group 3 mission observation. It does not own the perception model,
controller, mission rules, coverage state, abort state, or simulator dynamics.

## Fixed capture dependencies

The default Factory root is
`/data/groups/autonomous/runs/g3_runtime_20261003/group2/src/generation`.
The deployment manifest `../runtime_assets.json` pins only the cross-team files this adapter uses:
`factory/replicator.py` and `factory/class_labels.py` beneath that Factory root, plus
`group2/interface/synthetic_schema_v2.json` beneath the snapshot root.
The first two keep their reviewed source hashes; the schema is verified
before sensor creation and its fixed path/hash appear in image metadata. Capture uses the same renderer
and settings as before; the change removes mutable upstream file references.

The two historical default roots (`/data/groups/benchmark/source/src/generation` and
`/data/groups/benchmark/synthetic_data_factory`) resolve to the fixed copy, including old saved run
configurations. Explicit custom roots keep their meaning and remain strictly hash checked. Other
offline Factory modules are not imported by live capture.

There is **no Group 2 neural model in the active flight loop** by default. Scripted and BC still consume
truth state; BC learning does not initialize this capture adapter. The prediction adapter below is a
contract for a future supplied model, not an enabled inference pipeline. A later perception integration must
pin its weights, configuration, labels, preprocessing and inference code together. Public Isaac/Python
packages remain runtime dependencies outside this cross-team snapshot.

With `--perception-gate SPEC_JSON --perception-stream {realtime,pathtraced}` (launcher-only, off by default,
written by the R2P harness for the G3-08/G3-09 pilot) a frozen Group 2 model gates one dwell decision;
navigation stays truth. `perception_gate.py` runs the model the spec names (the harness pins DeepLabV3-R50
seed 1, `g2_squash`) through `G2_benchmark`'s own loader and preprocessing on the flight's own capture image after each frozen capture,
`perception_gate_rule.py` turns the predicted target fraction into `dwell`, `proceed` or `proceed_forced`,
and `perception_gated_controller.py` clears the Scripted law's inspection flag while an enforced dwell is in
force. The cap `max_dwell_captures` counts consecutive dwell decisions, not dwells that held. A decision holds
until the next capture whatever phase it was decided in: an enforced dwell decided outside INSPECT changes no
command on rows the environment does not inspect, overrides the INSPECT rows that follow it before the next
capture, and uses up the cap either way. The gate reads two image paths, never the frame record; it ledgers every capture in
`metrics/perception_gate.jsonl` (with mask PNGs) and every control step in `metrics/policy_inputs.jsonl`.
The U3 adapter contract below is unchanged by it.

## Live paired capture

`Group2Capture` keeps a single lifecycle for camera-enabled standalone and workstation flights:

1. Verify the schema and Factory snapshot, then initialize the hidden sensor viewport and storage.
2. Begin an episode, retaining stream-wide frame IDs across episodes.
3. Build the pre-action record and enter the existing Isaac physics/display guard.
4. Check the physical snapshot against the supplied truth state, synchronize the camera and prepare staging.
5. Capture RT then PT with sensor updates enabled; wait for each PNG to decode at the expected dimensions.
6. Disable sensor updates, restore guides/display and verify unchanged physics before publishing the pair.
7. Record the commanded action and next-step telemetry, finalize the episode, then release owned resources.

`capture()` drives the shared `_capture_frame_steps()` generator using synchronous application
update functions. Physics guarding and camera transforms stay in the Isaac/core interfaces; this module only
checks that the capture inputs agree. Storage continues to own publication, CSV output and retention.

The reviewed Factory source hash and existing update/file-write limits are unchanged. A completed GPU readback
future is insufficient by itself: `_write_viewport_png_steps()` also waits for the actual file to be decodable.
Errors before publication preserve a failed-frame record; a completed pair is published only after the guard
exits successfully. Cleanup attempts camera release even if widget destruction fails, and always attempts
storage close after the sensor cleanup block.

## Path-traced wait and render profiles (D6, G1-27)

Three run-config capture fields, all in `interface/group2/render_profiles.py`, set with `--set` or from the harness through `R2P_CONFIG_SET`. Their defaults capture exactly as before they existed, so the gate flights and every default capture are unchanged apart from the added `render_cost` keys below.

- **`capture.pt_wait`:** `frames` (default) keeps the three viewport frame notifications before each capture. `converged` follows them, on the path-traced capture only, with a wait until the sensor viewport's `frame_info["progression"]` reaches `/rtx/pathtracing/totalSpp`, and then requires the saved frame's own `progression` to have reached it too. `omni.kit.hydra_texture` 1.6.0 only types `progression` as an unsigned count; we read it as the samples accumulated in the delivered frame because `omni.kit.viewport.window` 109.0.2 (`stats/__init__.py:357`) shows it under path tracing as `<progression>/<totalSpp> spp`. A viewport that reports no `progression` fails the capture at once instead of passing it. It was meant to address D6, the bright and noisy path-traced frames of the G3-09 ladder (13 to 20 percent of PT frames), hypothesised to be saved before their samples converged. The G3-09 gate pilot J3 (five one-worker attempts with `production_v1`, 2400 steps, capture every 50) recorded `pathtraced_progression` equal to `pathtraced_total_spp` (128) on all 1440 path-traced frames, yet in its ungated attempt `r2p_20261027T182813Z_3d0fd88d` the path-traced image's mean intensity is above 1.25 times the real-time image's at 169 of 288 captures and above it at every capture (lowest ratio 1.056). The recorded `progression` reaches the requested count, but the wait is not shown to remove bright path-traced frames, and their cause (the exposure calibration, the denoiser, the renderer, or what `progression` counts) is not established; J3 changed the exposure profile together with the wait, so its bright share is not comparable with the ladder's. The unit tests of the wait drive a fake viewport.
- **`capture.pt_wait_stall_s`:** default 120 s, the converged wait's stall window: the capture fails once the reported count has not risen above its highest value since the wait began for that long, so accumulation that keeps restarting below that value fails rather than waiting forever. It is four times the slowest whole path-traced capture we measured (30.47 s under co-tenant load, job 26804, attempt `r2p_20261027T014816Z_56b95db5`). It bounds liveness, not a total duration.
- **`capture.render_profile`:** `legacy` (default) writes the settings the capture always wrote. `production_v1` adds, on the path-traced capture, the three values Group 1's G1-27 owner settled on 2026-10-21 (`/data/groups/digital_twin/config/render/production_settings_v1.yaml`, `settled_decisions`): firefly filter off, OptiX denoiser on, and 128 samples per pixel (a run config with another `capture.pt_spp` is refused). On both captures it turns auto exposure off (the candidate's `tone_mapping.histogram`) and writes the tonemap operator, film ISO, f-number, responsivity, sRGB gamma and exposure time of the scene's active lighting preset from the per-preset calibration published with JWST scene v3, `/data/shared/assets/digital_twin/jwst_inspect_scene/versions/v3/lighting_exposure_v1.json`, read at run time after the version manifest's digest matches the pin and the file's bytes and sha256 match its `PUBLICATION_MANIFEST.csv` row. That calibration is not settled: Group 1 lists evaluation exposure as an open item (`open_items: evaluation_exposure`; G1-21 notice section 4). The profile renders only JWST v3: the run config refuses it unless the scene is `group1` with a JWST composition (`group1_scene_mode` `jwst` or `jwst_<variant>`), and at capture start the composed stage must use exactly one layer named `jwst_inspect_scene_v3.usda` whose bytes match that manifest's row, because Roman v3 ships a byte-identical lighting layer with an exposure calibration up to 32 times different. The active preset is the `lighting` variant of the scene's `Environment` prim (`lighting:presetName`). Every prim under `Environment`, inactive ones included, must take its opinions from that release's own folder, except that a composition wrapper may select the lighting variant on `Environment` itself; every other light under the scene mount must carry no opinion from a wrapper, the stage root or session layer. So a scene whose lights a wrapper authored, altered or deactivated, such as our L0 lighting in `jwst_scene.usda` (Sun 66050 plus six 30000 fills), is refused: its frames would not be the preset the exposure was calibrated for. Lights outside the scene mount are recorded, not judged. Every value is read back after it is written and a difference is refused (floats within `JWST_RENDER_PROFILE_READBACK_RTOL`, default 1e-6); the display guard saves and restores these settings with the existing renderer settings, so the overview keeps its own look. A `--group2-source-export` flight refuses any profile but `legacy`, since its source reads the tone keys and the denoiser from carb and the Factory.

What each frame records, in `frame.json` and `frames.jsonl`:

- **`render_cost`, always:** the existing keys, then `pt_wait`, `pt_wait_stall_s` (null under `frames`), per renderer the `progression` of the saved frame and at the end of the wait (null when Kit reports none), the updates the wait and the capture drove (`*_wait_updates`, `*_capture_updates`, `pathtraced_converge_updates`), the accumulation restarts the converged wait saw (`pathtraced_converge_restarts`, null under `frames`), and `pathtraced_total_spp` and `pathtraced_clamp_spp` as read at the capture. `scope` names the accumulation wait only under `converged`.
- **`render_settings`, only under a non-legacy profile:** the profile, its sources, the published scene root (path, bytes, sha256, version folder), the lighting preset, Environment prim, its lights, the other lights under the mount and the lights outside it, the exposure record's path, bytes, sha256, manifest digest and preset fields, the declared settings per renderer and the read-back values per renderer. A legacy frame carries no such key.

## Legacy per-episode flight data

`group2_storage.py` keeps storage contracts first, followed by the writer lifecycle,
readers, CSV operations, filesystem protection and the offline CLI. The writer's public
order is `begin_episode` -> `prepare_frame` -> `commit_pair` -> `end_episode` -> `close`.
Its internal stages separately handle cache initialization, retention and pair publication.

Legacy publication preserves its existing failure boundaries: stage both PNGs and metadata,
publish any archive and the live pair directory, update `latest.json`, then append the CSV.
Old live files are recycled last. A failed CSV append leaves already published images
available for reconstruction. Closing an unfinished episode marks it interrupted and
clears temporary live images while retaining archived pairs and their table. New Option A/B publication
uses the atomic compact-table contract described above.

Registered cross-run archive metadata is reused during retention instead of being read twice.
`validate_storage_path()` is the shared public path check for storage and Dashboard readers;
recursive removal still checks the entire owned subtree, including Windows junctions.

The legacy archive layout below contains `flight_data.csv`, written by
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

The historical state columns begin with
`step,time_s,rt_path,pt_path,x,y,z,qx,qy,qz,qw,vx,vy,vz,wx,wy,wz`.
Current legacy exports append phase, provenance, camera, regional context and GT fields; the complete
header is `CSV_COLUMNS` in `group2_storage.py`. Read columns by name, including when rebuilding old files.
Paths are relative to the episode, and each row describes both renderers at
the same pre-action state. Positions use the mission target frame in metres;
attitude uses xyzw; linear and angular velocities use m/s and rad/s. Full camera
calibration, coordinate conventions and provenance remain in each `frame.json`. Since 2026-10-29 `frame.json`
also carries `process_memory_mb`, the capture worker's resident set and cgroup charge (MiB) at each phase of the
pair (`pair_begin`, `<renderer>_begin/_rendered/_png`, `semantic_gt`, `guard_released`); the same values print
to the worker log as `capture memory:` lines, so a worker killed for memory leaves the phase it died in. With
`JWST_CAPTURE_MEMORY_WATCHDOG=1` a thread also writes every thread's Python stack, the largest resident block's
contents and glibc's heap totals to `memory_watchdog.txt` in the capture output whenever the resident set grows by a
gigabyte between two half-second samples (this is how the 2026-10-29 stream-server run-away was traced).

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
  truth-state serialization; no policy execution or NBV state. Its public API is pinned (U3):
  `u3_contract.py`, `U3_ADAPTER_CONTRACT.md` (version policy, report schema, integration receipt, defect reports).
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

## The live wrapper and the predicted mask beside the truth — 2026-11-04

- `live_wrapper.py`: `LiveSegmenter` puts any checkpoint our loader opens (`G2_benchmark.models.checkpoints.load_checkpoint`)
  behind the observation interface Group 2's own `observation_adapter.PerceptionAdapter` documents: `observe(rgb, image_id,
  acquired_at=None, include_mask=False)` returns a status (`valid`, `low_confidence`, `invalid`, `not_available`) with a
  reason, the model's identity and checkpoint hash, the input's size and lit fraction, one hypothesis per family present
  (pixels, fraction, mean uncalibrated confidence, `bbox_xyxy_px`, core flag) and the family-id mask on request. The image is
  the only input; bad input never raises. A frame of another size is resized to the checkpoint's resolution and the logits
  brought back, as theirs does. `python -m interface.group2.live_wrapper check …` scores one delivery-format-B frame against
  its `component_ids.png`.
- `perception_gate.py`: the optional spec key `archive_masks` (absent = off) also writes each predicted mask beside the image
  it came from, in the capture archive's step folder, as `predicted_<stream>.png`; `pairs.csv` is untouched and the ledger's
  `acting`/`counterfactual` records carry `archive_mask_file`.
- The analyses that read these archives and the scorer's tables live in `autonomous/evaluation/r2p_along_path.py` and
  `autonomous/evaluation/r2p_failures.py` (HOW_TO_USE "The perception loop's tools").

## Safety boundary

Camera world position is viewpoint metadata, not inspector kinematics. These
modules never substitute it for inspector position and never invent missing
attitude or velocity. They are not wired into `run_autonomous.py` yet because
no compatible Group 2 state estimator or readable published model exists. A
closed-loop integration additionally needs preprocessing and checkpoint
versions, camera-to-inspector extrinsics, target-frame conventions, confidence
handling, and synchronized temporal inputs for velocity.

## Automatic and one-shot storage

Automatic archives and permanent manual pairs use the selected Option A/B roots and compact tables above.
`manual_capture.py` owns manual publication; `group2_capture.py` selects the destination while sharing the
frozen camera/renderer path. Legacy callers retain `flight_data.csv`; old `group2_capture` roots remain readable.
Manual-only initialization creates no automatic archive or retention eviction.

## Our runtime delivery package

With A or both selected and U2 enabled, ordinary Scripted and BC flights export a separate package after
the flight. Dashboard and CLI use the same native callbacks. Eligible BC model-selection flights,
Step 5 validation and DAgger sampling also export; teacher searches/collection and numerical training
epochs do not. Existing flight, learning, model and photo outputs remain in place.

```text
jwst_output/group2/optionA/
├─ auto_capture/<flight-id>/                  existing automatic images
├─ manual_capture/<flight-id>/                existing manual images
└─ u2_handoff/
   ├─ scripted/<flight-id>/
   └─ bc/<flight-or-learning-task-id>/         learning keeps stage/trial/round/case subdirectories
      └─ <native flight package>/
         ├─ manifest.json                    source/configuration, model hash, actual status, file hashes
         ├─ contract.json                    fields, units, timing and permitted use
         ├─ flight_records/                  original CSVs copied intact; JSON copies with host paths reduced to basenames
         ├─ photos_index.json                references to retained images; images are not embedded
         ├─ tools/                           two standalone standard-library validator modules
         └─ episode_0001/                    one directory per actual flight episode
            ├─ episode.json
            ├─ truth_state.csv               actual reset + post-step states; offline labels
            ├─ observations.csv              actual pre-step policy observation and simulation timing
            ├─ commands.csv                  requested command and actual applied actuator wrench
            ├─ events.csv                    phase, manoeuvre, safety and episode events
            ├─ controller_inputs.jsonl        navigation/context; BC also records its actual model input
            └─ teacher_labels.jsonl           DAgger only: teacher suggestions, separate from BC commands
```

Direct native launches use `group2/optionA/u2_handoff/<controller>/<run-id>/` under the selected output root
unless `--u2-handoff-root` overrides it. Managed multi-worker Headless flights create separate child packages
plus a collection manifest; no concurrent writers merge their CSVs. Missing/failed/interrupted children
stay visible in that manifest.

The recorder copies existing inputs; it never calls the controller again or rebuilds a noisy observation.
Each `controller_inputs.jsonl` row's `controller_context` therefore also carries the viewpoint guidance inputs
`region_mode`, `target_attitude_valid` and `target_attitude` (xyzw; the identity where it is not valid).
BC's optional inference snapshot comes from the same encoding and forward pass that generated the action.
The feature vector is the derived frame (53 values for a v2 model, 61 for v3) before the model's internal normalization, with the
feature schema, frame size and feature groups recorded. A DAgger label is copied from its existing teacher query, not executed as
the command. Manual/recovery rows retain their control mode and must not be mistaken for demonstrations.

Truth, teacher labels, events and full original records are for offline audit/training/evaluation with
the appropriate label split. The ordinary observation stream is still truth-derived simulation input;
this export does not install perception inference. New native v2 records set `receipt_time_s` equal to
`acquisition_time_s` for every valid observation and declare `sensor_latency_modelled=false` in the
manifest. This describes immediate simulation availability, not measured sensor/network latency.
The existing `available_at_sim_time_s` field remains. Native flights do not inject dropped packets;
synthetic dropout fixtures still use `obs_valid=0` and a blank receipt time. Legacy native v1 packages
remain readable under their original blank-receipt convention; retained evidence is not rewritten.

Only completed state transitions are committed. Stop or safety termination keeps the valid prefix and
actual result; a partial export is not a successful mission. Export failure is reported in the original
run manifest/log without disabling flight or safety. Final hashes are written on clean close; abrupt
process termination can leave an unfinalized package that the receiver must reject as final evidence.

Photos remain subject to existing retention and filesystem permissions. `photos_index.json` records
paths relative to each capture root (named by its basename) and export-time existence; copying only this package does not copy those images. BC has
no new capture support from this change, so its photo index can be empty. Checkpoints are identified by
path/hash rather than duplicated into the handoff.

Inside one completed native package, the receiving team can run without Torch or Isaac:

```bash
python tools/u2_native_validation.py .
```

From the repository, the common entry point accepts native, collection and synthetic package roots:

```bash
python -m interface.group2.u2_handoff validate /path/to/package
python -m interface.group2.u2_handoff consume /path/to/package/episode_0001 --window 10
```

New native schema is `group3-u2-native-package-v2`. Passing its checks establishes format/identity/continuity
only, not flight-gate success or Group 2 acceptance. Check the copied `gate.json` for flight quality.
The export defaults off. Before a flight, select **Export U2 handoff package** beside Dashboard's capture
switch, or use CLI `--u2-handoff`; `--no-u2-handoff` explicitly disables it. Managed flight settings also
accept `--set u2_handoff=true` / `false`. BC learning has the same choice for its eligible sampling and
validation flights. The choice is independent of image capture and works in Headless and WebRTC.
Saved explicit settings are retained, so check the switch when reusing an older run configuration.
Dashboard shows a **Flight delivery packages** list in Scripted and BC history, with paths and status.
**Saved** means finalized, including a cleanly stopped flight; it does not mean the mission passed.
See [HOW_TO_USE](../../HOW_TO_USE.md) for entry-point commands.

The original integration and October 4 default-off/native v2 timing update are synchronized to the
personal workstation's `BC_V2` checkout. The timing update has local regression coverage and server file/syntax
verification; native flight checks below predate it. The earlier workstation regression
passed 1,609 tests; 270 targeted tests checked the later lifecycle fixes. All 429 frozen-file hashes matched.
The synthetic package validator passed 127 checks with no failures and one receiving-acceptance skip.
Native WebRTC and managed CLI BC packages passed 119 and 95 checks respectively, each with no failures
and two skips. DAgger sampling/retraining, paired model comparisons and Roman recording
were exercised in separate short native runs. Finalization preserves the finished operator/capture files
and external photo links. These execution/format checks do not qualify a BC model or replace receiving-team
acceptance. See workstation evidence (`../../../outputs/u2_workstation_validation_2026-10-03/RESULTS.md`).

After correcting Solar's v3 adapter, fresh background-only and force-enabled native runs each completed
10 steps. Their packages passed 91 and 96 checks, with no failures and two skips each. Runtime metadata
confirms the ephemeris updater, and the enabled case recorded finite, nonzero external forces/torques.
These are the Solar connection checks; the earlier scene-only test did not start that updater.

## David's separate temporal fault fixtures

Adapted from David Trott's [MR !1](https://gitlab.com/gwen-sarapata/jwst_inspect-autonomous/-/merge_requests/1),
commit `dc3cf8bedb74a7bca983472346ad0c4e06ac4391`. `u2_handoff.py` retains his command interface:

```bash
python -m interface.group2.u2_handoff generate --out /path/to/new-fixture-directory
python -m interface.group2.u2_handoff validate /path/to/new-fixture-directory
python -m interface.group2.u2_handoff consume /path/to/new-fixture-directory/fault_observation_dropout --window 10
```

This generator uses a Simple stand-in integrator and deliberately injected timing faults. It is useful
for testing a temporal reader, but is not a current Inspector/PhysX flight. New fixtures are explicitly
`v0.2-provisional`, with current vocabulary and stronger file/semantic checks; the original v0.1 package
remains readable. It includes standalone receiver tools. Native exports never inject these faults.
Both formats remain provisional until the receiving team agrees and verifies its own consumer.
