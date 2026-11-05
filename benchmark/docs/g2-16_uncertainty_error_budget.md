# G2-16 Uncertainty & Error Budget

## Contents

- [Measurement Boundary](#measurement-boundary)
- [Clock & Timing](#clock--timing)
- [Pose Estimate](#pose-estimate)
- [Camera and Frame Alignment](#camera-and-frame-alignment)
- [Minimum Producer Output](#minimum-producer-output)
- [Damage Estimate](#damage-estimate)
- [Availability & Staleness](#availability--staleness)
- [Privileges](#privileges)
- [Validation Boundary](#validation-boundary)

## Measurement Boundary

The sensor-conditioned interface accepts an RGB camera observation with immutable image, camera, calibration and episode identities. It returns a camera pose estimate relative to `jwst_body`, plus validity and explicitly qualified uncertainty. The interface does not expose simulator truth to the perception model.

The original state-based behavior-cloning and PPO path remains a privileged baseline. Report it separately from sensor-conditioned results and never treat its simulated state as a camera-derived measurement.

## Clock & Timing

Use simulation time with a named epoch and reset identifier. Define capture time at the exposure midpoint. Record arrival when the observation becomes available to the receiver, estimate time when perception completes, and decision time at the policy boundary.

Require capture at or before arrival, arrival at or before estimate, and estimate at or before decision. Recompute delivery and inference latency from those events. Read the permitted observation age from the scenario configuration and record it in every packet. The contract does not claim measured transport latency.

The image producer records capture time and image identity. The invocation wrapper records image arrival at the perception input boundary and inference completion; Group 3 records decision time. These are events, not model predictions. Use one explicit mapping to the declared simulation clock; do not mix host wall-clock nanoseconds with simulation time. When simulation pauses for inference, record host runtime separately and explicitly document the simulated latency assumption; a frozen simulation clock does not measure zero processing cost. The camera's maximum specification rate is not a measured operating rate.

`step_index` counts contiguous policy decisions, not captured images. A sequence contains one camera, calibration and model revision; validate RT and PT streams separately using the same frozen model/configuration and retain renderer/pair identities in run metadata. An unchanged estimate may be reused at a later decision only while its original capture time passes both age limits. Keep its image ID, acquisition/arrival times, estimate ID and completion time unchanged. A new inference on an existing image uses a new estimate ID but retains the image's original times. Include unavailable packets for decisions without a usable observation. Start a new sequence at a clock/episode reset or a camera/model/calibration change.

We derive a conditional benchmark motion-staleness envelope in `sensor_operating_profile.py`. The fixed-mount camera speed bound is the declared body speed limit plus the declared angular speed limit times the mount lever arm. Divide the mission translation and pointing allowances by their respective speed bounds, round downward to integer nanoseconds and take the minimum with the pre-existing freshness cap. Every input and the derived setting are hash-bound. Using the mission standoff tolerance as a separate camera-displacement allowance is an explicit benchmark assumption. These allowances do not reserve margin for existing control or perception error, so the envelope is not a complete safety or operating error budget.

The operating validator checks a separate native run against that fixed profile. It compares exact acquisition and decision poses on CUDA, checks sampled speeds and frame bindings, and refuses absent decision poses instead of interpolating truth into observations. Restricted poses remain evaluator-only. The report distinguishes `retrospective_policy_passed` from `native_policy_executed`, detector calibration, continuous-time envelope proof and full-flight qualification. Sampled-state checks cannot establish a continuous bound between physics samples. The original controller inputs and decisions remain unchanged.

Delivery reports retain every acquired, dropped, delivered and pending sample. Camera delivery opportunities come from actual queue-advance callbacks; auxiliary telemetry also advances after native physics steps. The final physics timestamp therefore need not be a camera delivery opportunity. Report modeled delay, actual acquisition-to-arrival delay and callback rounding separately. Pending packets are right-censored at that channel's final delivery opportunity and never counted as measured drops. The effects engine's sampling grid is distinct from the achieved acquisition cadence.

## Pose Estimate

Express position in metres in `jwst_body`. Express orientation as an `xyzw` unit quaternion for the transform from `jwst_body` to the named camera optical frame. Link every estimate to exactly one source image and calibration identifier.

Let J be `jwst_body`, C the declared camera frame and p_J the optical centre expressed in J. The Hamilton quaternion `[x,y,z,w]` defines the column-vector rotation R_CJ from J to C:

```text
x_C = R_CJ (x_J - p_J)
t_CJ = -R_CJ p_J
```

`position_m` is p_J, not the extrinsic translation t_CJ. The inverse camera orientation is R_JC = transpose(R_CJ). The nonidentity fixture uses p_J = [12,-3,4] and a +90-degree Z rotation: x_J = [13,-1,7] maps to x_C = [-2,1,3], and t_CJ = [-3,-12,-4]. These are authored arithmetic examples, not measured flight poses.

Keep validity, status, confidence and covariance distinct. A confidence value identifies its interpretation as calibrated probability or uncalibrated model score. Do not populate covariance until an uncertainty estimator and its calibration evidence exist. When covariance is available, use the tangent-space order `x, y, z, rx, ry, rz` in `jwst_body` and record the calibration artifact.

Available pose and damage covariances require finite values, strictly positive marginal variances, symmetry and positive semidefiniteness. Zero marginal variance is not accepted for this estimated-observation profile; unknown uncertainty remains null and not available. Singular covariances with positive marginal variances remain valid. Normalize by marginal standard deviations before checking symmetry and pivoted Schur complements so translation and rotation units do not determine tolerance. These checks establish mathematical consistency, not calibration.

`G2_16_COV_TOL` defaults to `1e-9` on the normalized matrix. `G2_16_QUAT_NORM_TOL` defaults to `1e-6` absolute quaternion-norm error, with no relative tolerance. Both settings must be finite and nonnegative; larger requested values are clamped to their documented bounds, so overrides can only tighten validation. Retain configured values with validation evidence.

## Camera and Frame Alignment

`inspector_sensor_reference_v1.json` pins the published Inspector specification and maps `camera_id` to its mount name and optical-frame identifier through `camera_bindings`. PortNavigation and StarboardNavigation remain distinct. The current published source hash is `e498af83749e288d742cc3f4301aa94afbf957fd14cec8e837b08164feda52c1`; all six stored specification sections, including camera numbers and mounts, match that file. Only the stale source fingerprint needed refreshing. Resizing or cropping images requires a matching intrinsic calibration and reference identity; do not silently reuse the original resolution/calibration.

The Inspector's published body frame is +X right, +Y optical front and +Z up, with the supplied model origin retained. That origin is distinct from the centre of mass. It is also distinct from the target's `jwst_body` frame. Bind the target scene revision, target prim/origin, axes and world-to-target transform in the shared run configuration before consuming real poses. The v1 target-centre measurements alone do not define this binding. A receiver's internal rotation or mission-centre offset belongs in its own adapter.

The optical-frame convention for the named `*-optical` bindings is +X right, +Y down, +Z forward. USD camera-local coordinates are +X right, +Y up, -Z forward, related by D = diag(1,-1,-1). The published mount matrix numerically maps camera -Z to `optical_axis_body` (+Y) and camera +Y to `up_body` (+Z). The current Group 3 implementation uses this numeric matrix as a USD camera-to-source-body rotation, R_B_USD. That implemented interpretation is the integration baseline; use R_BC = R_B_USD D for optical coordinates. The published `frame_graph.json` calls the same source matrix +Z-forward optical, which conflicts with the numbers. Retain the numeric source and document that wording discrepancy rather than reversing the current camera installation to match it.

With the declared R_BC and mount centre p_BC, the consumer can recover the source Inspector body origin/orientation without asking the model to predict another pose:

```text
R_JB = transpose(R_CJ) transpose(R_BC)
p_JB = p_J - R_JB p_BC
```

For the existing Group 3 JWST/Solar implementation, keep the following receiver convention. In `jwst_code/interface/group1/group1_inspector.py`, S = `SOURCE_TO_BODY` rotates the source body B into the Group 3 body G. The code applies the source camera matrix to an actual USD Camera, with the transpose required by USD's row-vector storage; the formulas below use column vectors throughout:

```text
S = [[0,-1,0], [1,0,0], [0,0,1]]
R_G_USD = S R_B_USD
R_GC = S R_B_USD D
p_GC = S p_BC
R_JG = transpose(R_CJ) transpose(R_GC)
p_JG = p_J - R_JG p_GC
```

PortNavigation is the selected mount. Its offset in G is approximately [-0.2744999955, -0.3119999915, 0.02499999985] metres; camera forward is -X in G and camera up is +Z. This is the same installation used by `configure_inspector()` and the +90-degree visual Z rotation in `inspector.usda`.

The final shared policy state follows the current `TargetRelativeState` and `isaac_physx_bridge.py`: actor-origin position relative to `env_origins + mission_origin_m`, with world-aligned axes; XYZW body-to-world orientation; actor-origin linear velocity and angular velocity in world axes. The mission origin is read from the common authored safety-zone centre. It is not replaced by the separate visual-pointing centre [-4.460, 0, 5.229]. If J differs from this receiver frame, apply the pinned J-to-world transform before subtracting the mission origin. Do not silently identify `jwst_body` with USD world or change the packet's quaternion direction to match the policy input. Scripted, BC and PPO share this receiver convention; their policy-specific feature assembly remains in Group 3.

Group 3 supplied these receiver relationships in its historical receiver review; the original private locator remains in this document's git history. Our source comparison verifies the stored Inspector specification sections against the published file. Receiver implementation and end-to-end integration require their own evidence. The validator's optional calibration check resolves camera/calibration/frame identities; it does not certify native flight, the scene's J-to-world binding or physical calibration.

## Minimum Producer Output

The learned outputs required for the first pose-driven R2P integration are metric camera position, orientation and validity/status. Attach the source image ID and fixed model ID/revision. A segmentation mask or a scale-ambiguous translation alone cannot populate this pose contract. Confidence and covariance may remain null with their matching unavailable states; damage output may be empty. Do not remove the corresponding required keys.

Capture identity, episode, camera, calibration and timing are supplied by the acquisition/invocation wrappers. They are metadata rather than learned features. Group 3 derives velocity and angular velocity from causal, valid, time-linked estimates, with initialization, filtering and an explicit dropout policy. Reusing a frame does not create another motion measurement. The receiver owns mission context and control actions; simulator truth remains available only for separately labelled baseline training and evaluation. Continuous inference on flight images is needed for this receiver path; it does not require the pose model to have been trained exclusively on continuous trajectories.

From the `benchmark` directory, validate the example including its calibration identity:

```bash
python -B src/validation/validate_g2_16_contract.py packet interface/fixtures/g2_16_example_mission_packet.json --sensor-reference interface/inspector_sensor_reference_v1.json
python -B -m unittest discover -s tests -p test_g2_16_contract.py
```

The existing packet/temporal/sequence entry points remain. Without `--sensor-reference`, validation checks packet structure and semantics, and reports `calibration_identity_checked: false`. The receiver must supply its pinned reference for the additional identity check. The Python equivalents are `validate_packet(packet, sensor_reference=reference)` and `validate_sequence(packets, sensor_reference=reference)`. Source reference changes are reviewed before use; the validator never loads calibration from a packet-supplied path.

## Damage Estimate

Damage output is optional. Use continuous pixel-edge coordinates with inclusive minimum and exclusive maximum. Bounding-box corners must be finite and strictly ordered, with positive width and height; image bounds require resolved calibration. A two-dimensional detection may contain a bounding box, versioned taxonomy identifier and confidence without claiming a three-dimensional location. When three-dimensional localization is unavailable, keep location, frame, covariance and affected area null. Never encode unavailable location as a zero vector.

Require a three-dimensional location to name a nonblank reference frame and carry a validated covariance before its status becomes available. The damage taxonomy is supplied by its owning task and is not embedded as a literal label list in this contract.

## Availability & Staleness

Use separate states for available, missing, invalid, stale and not emitted. An available channel carries complete timing and has `valid=true`. Every other state has `valid=false` and carries no fabricated timing. A stale channel is present in the transport history but is not a valid policy observation. An unavailable source cannot carry a valid/low-confidence image-derived pose or damage detections. The packet may carry an invalid/not-available pose with null position/orientation and an empty damage list. Retained or predicted estimates would require a separately defined source/time contract; they are not implicitly permitted here.

The temporal schema retains a provisional draft envelope of `60000000000` nanoseconds for compatibility with the A3 draft hardening. This is a representation guard, not a measured safe latency. `G2_16_RECEIVER_MAX_AGE_NS` defaults to that schema maximum and may only tighten it. Validate age against the smaller of the packet budget and receiver limit. We choose and record the receiving limit from scenario/control evidence; this draft default cannot establish operational readiness, and another group's review is not a prerequisite for our implementation.

Missing readings do not reset episode identity, step ordering or the last observed acquisition time. A clock reset starts a new comparable sequence rather than silently continuing an existing episode.

## Privileges

The G2-19 producer inventory in [PR #142](http://jwst-ws:3970/jwst-inspect/jwst_inspect/pulls/142) contains hidden family, severity, geometry, face indices, lesion masks, detectability assessments and exact scene/camera state. These records are supervision, evaluation or generation-audit material; they grant no additional sensor-conditioned feature permissions. Fixed calibration must be separated from exact simulator pose before receiver use. RGB routing and a metadata validator do not prove that a downstream inference loader enforces this boundary; the actual model path remains an acceptance requirement.

Permit RGB pixels as the sensor-conditioned model input. Keep image identity, calibration, timestamps and routing as transport metadata. Forbid true pose, perfect depth, semantic ground truth, damage truth, fault truth, randomization seeds and future state at sensor-conditioned inference.

Use fault-event references only for supervision and evaluation unless a separately modeled observable diagnostic channel is approved. Distinguish an unavailable fault stream from an available stream reporting no known events.

## Validation Boundary

The validator establishes structural integrity, finite numbers, causality, identity linkage, availability consistency, quaternion normalization, uncertainty consistency and forbidden-field exclusion. Sequence checks also reject changes to reused image/estimate identities and mid-sequence camera/calibration/model changes. It does not establish pose accuracy, confidence calibration, physical camera error or actual end-to-end latency. Those claims require stored measurement artifacts from their owning validation tasks.

Use the published body-frame definition and pinned world-to-body transform before deriving `jwst_body` pose labels from composed USD world state. Keep stable image identities alongside artifact-manifest hashes; regeneration differences do not waive verification of handed-off bytes.
