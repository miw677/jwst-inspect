# A3 contract design based on established robotics practice

**Current update:** the published Group 1 inspector camera reference is received. Its opt-in Factory optics/exposure integration and populated timing proposal are documented in [A3a contract guide](a3a_acceptance_and_smoke.md). References below to unavailable definitions apply only where not resolved by that source; the G2-16 v1 structure is interface-approved, while Group 3 receiver acceptance, operational integration and real timed episodes remain pending.

Reviewed 2026-09-21 against canonical Git Temu main `59f09f3` and the A3 draft branch. These choices were informed by primary sources, not dictated by one industry standard. G2-16 v1 records the measurement owner's interface decisions; Group 3 acceptance, physical accuracy, calibrated uncertainty and operational receipt still require their own evidence. A1 is accepted; repeatability remains B1.

## Completion guide and alignment references

CPA A3a remains the completion guide. Use the alignment review draft’s **G2-01 Synthetic Schema v1** and **G2-16 Mission Measurements and Observation Privilege Specification** for the fuller requirements: unambiguous field meaning, explicit sources and unavailable values, observation/label/provenance separation, timing and allowed model inputs. **G2-03 Sensor Model and Output Validation Suite** identifies Chi Chun’s expanded physical/corruption validation; **G2-18 Temporal Sensor and Telemetry Dataset** covers actual synchronized histories and loaders beyond this preparation. The alignment reference is `Physical AI Project Alignment_ Review Draft (3).pdf`, printed pages 61–62 and 67–68. See [acceptance review and smoke](a3a_acceptance_and_smoke.md) for the current CPA-to-G2 mapping, approved G2-16 interface and remaining operational integration boundary.

## Recommendation

Build three separately versioned pieces now: a source-backed field dictionary, a deny-by-default observation view, and temporal representations with executable consistency rules. Keep current independent-view data honest. Use explicit null/status/reason/owner placeholders for measurements and decisions that do not exist yet. Never promote a draft merely because its schema tests pass.

### 1. Field definitions: record what a number actually means

ROS REP 103 favors SI units, explicit right-handed coordinate conventions and documented exceptions. Its body and optical frames differ. This is a useful exchange convention, not permission to relabel existing USD records. [ROS REP 103](https://raw.githubusercontent.com/ros-infrastructure/rep/master/rep-0103.rst)

ROS Image messages specify dimensions, encoding, acquisition time and the camera optical frame. CameraInfo separates image data from calibration, including the pixel-space intrinsic matrix. These are useful examples of an explicit camera interface. [Image](https://raw.githubusercontent.com/ros2/common_interfaces/rolling/sensor_msgs/msg/Image.msg), [CameraInfo](https://raw.githubusercontent.com/ros2/common_interfaces/rolling/sensor_msgs/msg/CameraInfo.msg)

For our dictionary each row has: stable field path, type/shape or schema pointer, units, coordinate frame, producer source, provenance, conditional availability, intended use, privilege classification, definition basis, owner and unresolved decision IDs. A schema pointer makes conditional variants inspectable instead of implying every field is always required.

What we can establish from the producer now:

| Output | Definition we can record now | Remaining verification |
|---|---|---|
| RT/PT RGB | Separate display-encoded image candidates, with explicit encoding and dimensions | Selected renderer, camera/sensor realism and inference permission |
| depth NPY | `distance_to_camera` is Euclidean range from camera centre, indexed by image pixel; documented in metres | Runtime-specific background/invalid sentinel and metric fixture |
| Camera position/look_at/distance | Writer exports USD values directly; world positions are not measured navigation state | Pin source-stage metersPerUnit/upAxis; reconcile inherited schema comments saying metres |
| Focal length/aperture | Direct USD attributes in tenths of a scene unit | Explicit conversion; agreed calibrated pixel-space K and transform |
| Angles | Existing sampling azimuth/elevation use degrees | Document sampling axes; convert deliberately if receiver uses radians |
| Semantic mask/sidecar | Display colors map to stable component IDs; not a sensor prediction | Supervision/evaluation-only access |
| Material and lighting state | Simulator parameters and actual composed bindings | Physical intensity/color interpretation and any approved measurement model |
| IDs, seeds, hashes, creation time | Bookkeeping/provenance, not observation features or sensor time | Global identity/split registry where applicable |

The camera unit distinction follows OpenUSD: focal length/aperture are in tenths of a scene unit; camera coordinates look along negative Z with Y up. A ROS optical interface uses different axes. Preserve native values and document explicit conversions: the opt-in inspector camera profile now converts optics using the actual stage units; flight-body/ROS frame integration remains separate. [OpenUSD camera](https://openusd.org/release/api/class_usd_geom_camera.html)

NVIDIA documents distance-to-camera separately from distance-to-image-plane. The current generator requests the former. Exact invalid-pixel behavior must be tested against our pinned Isaac runtime rather than assumed from a different documentation version. [Replicator API](https://docs.omniverse.nvidia.com/kit/docs/omni_replicator/1.12.27/source/extensions/omni.replicator.core/docs/API.html)

The 109-entry inventory now has source-backed definitions and open-decision IDs. It is not the complete approved field dictionary. The nominal schema permits writer extensions: camera aperture offsets, clipping planes, f-stop, focus distance, target/framing diagnostics, optional depth statistics and checkpoint records need a separate inventory pass against actual retained samples. Some class constants are schema-defined but were not part of the original typed-leaf inventory. No exhaustive output-coverage claim is made.

### 2. Observation privileges: separate the pictures from the answer key

Asymmetric actor-critic research explicitly uses different inputs for the deployed policy and training critic. It supports separating observations from privileged simulator state; it does not tell us which channels Group 3 has approved. [Pinto et al., Asymmetric Actor Critic](https://arxiv.org/abs/1710.06542)

Proposed project policy:

| Role | Current treatment |
|---|---|
| Policy observation candidate | One selected RGB renderer; pending approval |
| Fixed camera calibration | Candidate only after representation and privilege agreement |
| Labels/evaluation truth | Perfect depth, masks, boxes and fault labels excluded from policy inputs |
| Hidden simulator state | True pose, materials, lights and randomization seeds excluded |
| Routing/provenance | IDs, paths, hashes and split metadata retained outside model tensors |
| Privileged teacher/critic | No permission granted automatically; separate explicit training configuration needed |
| Unknown fields | Denied by default |

The authored candidate packet puts only RGB under `model_inputs`; routing lives separately. Closed schemas reject extra keys, including a hidden pose inserted inside the RGB object. An asset reference is an instruction for a future loader, not a tensor feature. This example does not read an actual image, approve RT, or implement Group 3's loader. Operational use is explicitly blocked while agreement is pending. JSON Schema supports required properties and rejection of undeclared properties; that is structural enforcement, not proof of sensor authenticity. [JSON Schema object reference](https://json-schema.org/understanding-json-schema/reference/object)

### 3. Temporal contract: keep event time separate from bookkeeping

ROS uses acquisition time in image headers. ROS time design distinguishes simulation, system and steady clocks and allows simulated clock jumps; a timestamp without its clock context is ambiguous. Its Time message uses integer seconds plus normalized nanoseconds. We adopt that representation in the new proposal to avoid float precision loss. The same schema also represents independent views with explicit null timing. [ROS clock design](https://design.ros2.org/articles/clock_and_time.html), [Time definition](https://raw.githubusercontent.com/ros2/rcl_interfaces/rolling/builtin_interfaces/msg/Time.msg)

MCAP distinguishes publication time and recording time. This supports keeping multiple time meanings explicit; MCAP publication time is not automatically sensor acquisition or receiver arrival time. We are not requiring MCAP storage. [MCAP specification](https://mcap.dev/spec#message-op0x05)

RLDS represents real episodes as sequences of steps with boundaries and optional metadata. A collection of independent randomized views must not be declared a trajectory simply by assigning consecutive frame numbers. We are borrowing the separation of episode and step identity, not claiming RLDS compliance. [RLDS format](https://github.com/google-research/rlds#dataset-format)

Proposed fields and implemented authored-fixture rules:

- `clock`: domain, epoch and reset identity. No cross-clock subtraction without an approved mapping. A clock reset begins a separate sequence context.
- `episode_id`, `step_index`: true episode/step identity only; independent views keep both null. Scenario family and split lineage remain separate registry work.
- `acquisition_time`: when the simulated sensor acquired the observation; exact exposure start/mid/end convention remains pending.
- `arrival_time`: when that observation becomes available to the receiving policy; not when a PNG was written.
- `decision_time`: the policy decision boundary used to check causal availability.
- `latency_ns`: arrival minus acquisition in the same declared clock. Require acquisition <= arrival <= decision.
- `max_age_ns`: proposed per-channel staleness threshold; reject decision minus acquisition beyond it. Actual threshold remains an owner decision.
- `timestep_ns`: positive declared decision interval when regular; compare with successive decision times. Null may denote an unspecified/irregular interval, not a guessed rate.
- Channel `availability` and nullable `valid`: not emitted/pending are unknown, missing/invalid are false; an available input must be valid. No all-valid default. The review prototype has only RGB; added sensors need explicit definitions.
- `fault_event_ids` plus `fault_status`: null/not_emitted differs from an observed empty list/none_known. Actual event registry and identity resolution remain pending.

Zero is a legitimate time at a defined simulation epoch and zero latency may be a legitimate model choice. Neither is a substitute for unknown. Missing values stay null. The numerical examples are authored test fixtures, not measurements, agreed rates or accepted sensor outputs.

The new temporal validator tests consistency on two explicit profiles: independent views with unavailable timing, and authored temporal-sequence fixtures. It does not make the Factory temporal. It also does not implement inter-clock synchronization, physical calibration, dropped-channel recovery, fault-registry lookup or Group 3 consumption.

## Decisions to request; work not blocked on Group 3

| ID | Decision | Who supplies it |
|---|---|---|
| PRODUCER-01..06 | Stage units/axes, camera sampling geometry, light/color interpretation, bbox convention, runtime depth sentinels | Group 2 source review and Chi Chun; Group 1 published stage contract where needed |
| G3-01 | Required channels and RT/PT selection | Group 3 with Chi Chun |
| G3-02 | Calibration/transform representation and permitted policy inputs | Chi Chun and Group 3 |
| G3-03 | Clock epoch, resets, acquisition convention, rates, delay and maximum age | Chi Chun and Group 3 |
| G3-04 | Missing/stale behavior, receiver keys/loader and ten-frame test owner | Group 3 with Chi Chun |
| G2-FAULT | Event identities, taxonomy and allowed supervision | Yaimara with Chi Chun and Group 3 |

We can finish producer field coverage, write migration notes, review these examples and run rejection tests now. After agreement, version the approved contract, map actual producer outputs, integrate enforcement into the real consumer path and run the receiving-side ten-frame test. Those later steps establish A3 completion; these drafts do not.

## Review commands

Named authored examples live together in interface/fixtures/a3_draft.json. The notebook and tests read the same examples and construct invalid variants explicitly.

~~~bash
python -m unittest discover -s benchmark/tests -p 'test_a3_*.py' -v
~~~

The validator CLI still accepts an individual observation, temporal record or sequence JSON file; the fixture collection itself is not a sensor packet.

A pass explicitly reports `operational_ready: false`. The opt-in inspector preparation profile now applies sourced camera settings; the legacy default, nominal v2 schema and launch acceptance checks remain unchanged. This is a draft implementation proposal for all three A3a areas, with provenance and remaining decisions visible.
