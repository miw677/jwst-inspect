# Group 2 deliveries: what Group 3 can give you and how to read it

For Group 2, and for anyone (or any agent) asked to produce data for them. Three products exist today; the first two
need a camera-enabled flight on the workstation, the third comes from any flight.

| Product | What it holds | Produced by | Validate with |
| --- | --- | --- | --- |
| **Option A delivery** | RT and PT image pairs of the inspector camera, one camera pose and motion label per capture, the camera calibration, optionally the flight's U2 package | a streamed flight with `--group2-option A` (or `both`), then the exporter | `python tools/delivery_validation.py <delivery>` |
| **Option B delivery** | the same image pairs with same-frame semantic segmentation and an eight-family component-ID mask per capture | a streamed flight with `--group2-option B` (or `both`), then the exporter | `python tools/delivery_validation.py <delivery>` |
| **U2 handoff package** | the flight's per-step truth state, policy observations, commands and events (no images) | any scripted flight with `--u2-handoff` | `python tools/u2_native_validation.py .` inside the package |

Group 3's trajectory dataset for rendering (`python -m launchers.run_qualify --u2-export jwst`, see `qualify/README.md`)
is a set of U2 packages' episode files for the 100 gate seeds with a `camera.json`; it needs no camera-enabled flight.

Every level-3 qualification of the code flies this path once (the capture smoke, `qualify/capture.py`): a short streamed flight,
both exports and the three validators above. A change that would break what you receive turns the team's verdict red before it merges.

## Run it yourself from the shared clone

Every account in the `jwst` group can read Group 3's shared checkout, `/data/groups/autonomous/jwst_inspect`, which is
kept at the team's `main`. Nothing below writes into it: results land in your own scratch,
`/data/scratch/<you>/jwst_output/`. From a workstation shell:

```bash
source /data/shared/env/IsaacLab/env_isaaclab/bin/activate
cd /data/groups/autonomous/jwst_inspect/autonomous/src/jwst_code
```

- **Trajectories to render from** (no camera, no images): `python -m launchers.run_qualify --u2-export jwst --no-publish`
  flies the 100 gate seeds (80 nominal, 20 with an injected abort at step 600) with the U2 handoff on and assembles
  the dataset at `/data/scratch/<you>/jwst_output/test/<time>_qualify_<head>_<id>/dataset/` (episode files per flight,
  `camera.json` with the inspector camera's mount and intrinsics, `index.csv`, a data card). About an hour; `simple`
  and `roman` work the same way. `--no-publish` keeps the tool from copying its evidence into Group 3's team folder,
  which your account cannot write. Ready-made copies for jwst and simple: `/data/groups/autonomous/runs/datasets/`.
- **Images**: the command in section 1, with `--set capture.cadence_steps=10` for a dense set (one pair every ten
  steps; 800 pairs over 8,000 steps, allow three hours with `--gpu-time-limit 180`), then the export and the
  validators of section 2.
- **Limits that shape a run** (as the scheduler reports them): 6 GPU slices per account at once (a flight takes 2),
  12 running and 24 submitted jobs, 96 GB of memory across your running GPU jobs; `interactive` jobs up to three hours
  need no GPU plan, and the tool writes the plan its batch flights need from its own measurement flight. Run one
  100-seed dataset at a time per account. A job preempted by someone else's interactive session restarts itself.
- **If something is red**: the run's `reports/summary.md` names the flight and the reason; send Group 3 the run
  folder's path. The tool's own guide is `qualify/README.md`.

## 1. Produce the images

Images are captured only on a **streamed** flight: with streaming off the configuration switches capture off, so a
headless batch flight never writes a picture. From the workstation, with the project environment active, in
`autonomous/src/jwst_code`:

```bash
python -m launchers.run_cli --local --controller scripted --scene jwst --mode webrtc \
  --group2-option both --u2-handoff --gpu-slices 2 --gpu-time-limit 60 --max-steps 2000 --seed 50 --wait
```

What this does: submits one stream worker to the `interactive` partition (two GPU slices, one hour cap), flies the
scripted inspection for 2,000 steps (200 s of simulation), captures an RT/PT pair every 100 steps (the default
cadence; 1, 10, 50 or 100), renders the semantic ground truth for Option B after each RT frame, and writes the U2
package. Nobody needs to watch the stream. Measured on 2026-10-16: 20 pairs in 168 s of capture, about 8.8 s per pair
at 2464×2056 with 128 path-traced samples per pixel; the whole run returned after 11 minutes. With `--wait` the CLI
asks the worker to close once the flight and its deliverables (the capture archive, the U2 package) are finalized, and
returns when the worker has left; without it, or with `--keep-session`, the worker stays up for another flight until
you close it (`--cancel <run id>`) or its time limit ends.

Where it lands (`/data/scratch/<you>/jwst_output/` unless `JWST_OUTPUT_ROOT` says otherwise):

```text
group2/optionA/auto_capture/<flight-id>/episode_<key>/   frames.csv labels.csv calibration.json manifest.json step_<n>/{rgb_rt.png,rgb_pt.png,frame.json}
group2/optionB/auto_capture/<flight-id>/episode_<key>/   pairs.csv calibration.json manifest.json step_<n>/{rgb_rt.png,rgb_pt.png,semantic_segmentation.png,class_mapping.json,component_ids.png,component_labels.json}
group2/optionA/u2_handoff/scripted/<flight-id>/          the U2 package (contract.json, episode_0001/, flight_records/, tools/)
scripted/cli/webrtc/<flight-id>/metrics/                 telemetry.csv, episodes.csv, gate.json, status.json
```

These folders are the live archive: their `manifest.json` and `frame.json` files name workstation paths and are not
what you hand over. The exporter below makes the portable copy. Each `frame.json` carries the full capture record,
scene contract included; `manifest.json` links to it through `metadata_path` and names the scene contract by its
SHA-256 rather than repeating it per pair (repeating it made dense captures slower with every saved pair).

## 2. Export a portable delivery

```bash
python -m interface.group2.component_gt --episode-dir <optionA episode folder> --output <new folder>/A --option optionA --dataset-role train --u2-package <u2 package>
python -m interface.group2.component_gt --episode-dir <optionB episode folder> --output <new folder>/B --option optionB --dataset-role train
python -m interface.group2.component_gt --episode-dir <optionA episode folder> --output <new folder>/A_test --option optionA --dataset-role test
```

Dataset roles: `development` (default) splits captures into train/val/test by seed and keeps every answer; `train` and
`validation` label every pair with that role; `test` withholds pose labels, ground truth and U2 records and ships
prediction inputs only. Every export writes `manifest.json` (schema, option, role, `frames`, and the SHA-256 of every
file), `sequence_index.csv` (acquisition order), `splits.json`, the per-frame metadata and the images; Option B also
writes `pairs.csv`, Option A `frames.csv`, `labels.csv` and `calibration.json`. Exported records name no workstation
paths (identities travel as hashes: `factory_sha256`, `group2_schema_sha256`, `registry_sha256`, `manifest_sha256`).
Measured 2026-10-16: 3 to 6 s per export of 20 pairs, 160 to 190 MB each.

A copy of `tools/delivery_validation.py` ships inside every export. Run it where the delivery lands:

```bash
python tools/delivery_validation.py .
```

It checks the inventory against the hashes, the table columns, that every row's files exist, that pose labels are
finite unit quaternions, that calibrations are rigid transforms in the stated form, the component taxonomy, that a
test-role delivery carries no answers, and that no file names a workstation path. `PASS=… FAIL=0` and exit code 0 mean
the delivery is complete and self-consistent; it says nothing about image quality or Group 2 acceptance.

## 3. The two pose conventions, side by side

Both describe the same flight. Read the right one for the file you hold.

| | Option A `labels.csv` | U2 `truth_state.csv` (+ `camera.json` of the trajectory dataset) |
| --- | --- | --- |
| Point | `cam_x/y/z_m`: the camera optical centre | `position_x/y/z_m`: the vehicle body origin |
| Rotation | `cam_q*` (xyzw): **target → camera**, active rotation of column vectors; the conjugate of the camera's attitude | `quaternion_*` (xyzw): **body → target**, rotates body-frame vectors into the target frame |
| Frame | target frame: world-aligned axes translated by `scene.mission_origin_m` | target frame, same axes |
| Camera axes | USD camera: +X right, +Y up, looking down −Z | same, through the static mount in `camera.json` |
| Velocities | camera optical centre, target axes: `v_body + ω × offset_target`; `cam_w*` = body ω in target axes | body velocities in target axes |
| Matrices in `calibration.json` | **USD row-vector form, translation in row 3**: a point transforms as `p_row @ M` | `camera.json` gives column-vector matrices: `p = R @ p_cam + t` |
| Sign canon | `cam_qw ≥ 0` | as the integrator wrote it |

Conversion with the static mount (`camera_to_body_rotation` = R_cb, `position_body_m` = t_cb from `camera.json`;
the same numbers sit in `calibration.json` as the transpose/row form):

```text
cam_xyz  = p_body + R(q_body) @ t_cb
R_cam    = R(q_body) @ R_cb                  # camera → target (column vectors)
cam_q    = conj( q_body ⊗ q_cb )             # target → camera, the Option A quaternion
q_body   = conj( q_cb ⊗ cam_q )              # back to the U2 body quaternion
```

Worked example from the PortNavigation mount (the inspector's inspection camera): `t_cb = (−0.2745, −0.312, 0.025) m`,
optical axis along body −X, camera +X along body +Y, camera up along body +Z. On the 2026-10-16 flight the Option A
camera position sat 0.4163 m from the U2 body position; |t_cb| = 0.4162 m.

Two mistakes to avoid: reading `cam_q` as the camera's attitude (you get the conjugate: every frame mirrored), and
applying the row-vector matrices of `calibration.json` to column vectors (you invert the rotation).

## 4. What the records mean, and what they do not

- `frame.json` / `metadata.json`: one capture at one simulation step; `true_state` is the body truth the flight used;
  `state_source` is `truth` (no perception model in the loop). `capture_id` is the stable frame key of a delivery.
- `component_ids.png`: background 0, mirror 1, structure 2, sunshield 3, bus 4, solar_array 5, antenna 6, sensor 7,
  mli 8, inspector 9, unlabelled 255 (exclude 255 from loss and scoring). Pixel coverage is not surface coverage.
- `semantic_segmentation.png` uses Group 2's Factory colours with its `class_mapping.json`.
- Passing the validators establishes format, identity and continuity, not flight-gate success or Group 2 acceptance;
  `flight_records/gate.json` inside a U2 package carries the flight's own verdict.
- A U2 package names no workstation path: JSON copies under `flight_records/` have host paths reduced to basenames
  (the original's hash is kept as `source_sha256`), and `photos_index.json` is relative to each capture root.

## 5. Where to look in the code

`interface/group2/group2_capture.py` (capture lifecycle), `group2_storage.py` and `capture_delivery.py` (archive tables,
pose conversion, calibration), `component_gt.py` (semantic/component GT and the exporter's CLI), `delivery_export.py`
(portable exports), `delivery_validation.py` (this validator), `u2_recording.py` / `u2_native_validation.py` (the U2
package and its validator), `interface/run_config.py` (`capture.option`, `stream`, cadence), `qualify/u2_dataset.py`
(the trajectory dataset and `camera.json`). Tests: `tests/interface/group2/`.
