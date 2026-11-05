# Group 2 - Synthetic Data and Perception Benchmark

## Raster Visual Review

Our [G2-24 selected Raster / RT / PT gallery](docs/g2_24_raster_visual_review.md) provides corresponding camera-diverse examples for Group 3 review, with explicit HDR display settings and source hashes. Dataset quality and perception acceptance remain separate.

## Current consumer entry point

Our [local experiment dashboard](docs/dashboard/README.md) inspects existing image counterparts, original metric reports and read-only G2-17 split membership. It also configures and launches opted-in capture jobs. Start with the [dashboard user guide](docs/dashboard/USER_GUIDE.md) for per-member access, per-frame native GT map pins, protected report provenance and CLI exports. The [terminal handoff guide](docs/dashboard/AGENT_HANDOFF.md) covers planning, progress monitoring and reconciliation without duplicate submission. Model setup is design in progress.

The next broader [retained damage-pairing audit](docs/g2_damage_pairing.md) compares complete delivered-view metadata after the scoped temporal delivery. Keep camera/clock compatibility and missing counterpart evidence separate from rendered visibility.

Start with the [current G2-16/G2-18 acceptance status](docs/g2_flight_acceptance.md#current-g2-16--g2-18-acceptance). It separates the sealed measurement/guard handoff, verified temporal pilot and clean recipient compatibility from broader trajectory and physical claims. The [observable measurement guide](docs/g2_18_observable_measurements.md) describes completed development radiation measurements, conditional damage geometry and reviewed PDF exports. Final-location recipient execution and additive sealing are complete in the [delivery record](docs/g2_18_recipient_delivery.md#current-delivery-status). Under project decision D-112, clean documented compatibility does not require execution by another account; scientific feedback and repository code review remain separate. PR143 remains WIP for its broader unfinished claims.

The [G2-16 receiving and handoff guide](docs/g2_16_handoff.md) verifies the versioned receiving map against current published metadata and packages the specification with hash-checked executed evidence and an explicit acceptance checklist. It preserves historical pin drift and frame-convention gaps. The [sealed delivery](docs/g2_16_handoff.md#sealed-delivery) now includes accepted notebook/HTML/PDF sets, direct page-review evidence and read-only custody receipts. Original native process and scheduler outcomes, source-bound telemetry and historical status labels remain unchanged.

The [G2-16 measurement register guide](docs/g2_16_measurement_register.md) describes the source-derived v2 inventory, completeness validator and executable mission-prior/target-switch declaration. It covers the existing packet and default sensor profile, keeps fixed metadata separate from model features and records unresolved cadence, physical range and calibration explicitly.

The [recorded observation-boundary audit](docs/g2_16_measurement_register.md#observation-boundary) checks the complete native model-call ledger against selected captures, including nested image fields, byte counts, observation identities and causal selection times. It separates host callback latency from simulation advancement using the original acquisition, delivery, completion and decision epochs. Its CPU notebook retains refusal evidence without rerunning inference or claiming an observation-only whole controller.

The [run-specific channel register](docs/g2_16_measurement_register.md#run-specific-channels) reconciles native and exported camera/proxy declarations and measures acquisition cadence and delivered-callback latency from the retained simulation records. It preserves missing arrivals and separates configured cadence, observed timing, temporal input permissions, actual audited RGB-model consumption and unresolved physical calibration.

Our [Group 3 integration guide](docs/g2_group3_integration.md) describes the pinned capture interface, immutable RT/PT retention and native timing callbacks for G2-16/G2-18. The bridge preserves restricted truth separately from RGB model inputs and does not grant runtime or pilot acceptance.

The [native camera and clock proof](notebooks/g2_group3_frame_timing_evidence.py) audits every retained callback and physics pulse, then batches camera/body transform residuals on the granted GPU. Its [run instructions](docs/g2_group3_integration.md#retained-camera--clock-audit) distinguish numerical consistency and causal lineage from physical calibration and frozen sensor budgets.

Our [native sensor profile](docs/g2_group3_integration.md#native-sensor-profile--timing-policy) extracts camera declarations from verified Group 3 acquisitions. The recorder and temporal loader share source-bound freshness and alignment-age checks; strict selection refuses unresolved alignment limits and keeps stale or future RGB unavailable.

Our [native projection diagnostic](docs/g2_group3_integration.md#native-projection-evidence) replays retained camera poses on the current published scene, records the renderer's effective camera parameters and measures full-resolution surface-position residuals on CUDA. Direct foreground coverage supplies geometric normalization; composited HDR alpha remains a comparison. Raw residuals must meet the declared pixel budget. The profile can retain the resulting evidence without upgrading sensor timing or flight qualification.

`src/temporal/pilot_assets.py` checks current Group 1 publication inventories; `src/temporal/prepare_group3_runtime.py` exports the pinned Group 3 source and verifies its LFS payloads in our personal checkout before execution.

`src/temporal/prepare_group3_factory.py --destination <personal-clone>/benchmark/.native-runtime/<factory-identity>` exports the exact Factory git object required by Group 3. Its source pin and private copy preserve the capture hash check without importing the frozen original tree.

Start with the [V1 development MVP consumer guide](docs/v1_consumer_handoff.md)
for current code, candidate data, fixed development splits, model checkpoints,
access details and remaining promotion work. Our published source entrance is
`/data/groups/benchmark/source/`; it contains the repository's `benchmark/`
subtree directly. The scoped MVP is bound in
[releases/scene_v1_mvp](releases/scene_v1_mvp/data_card.md), with data at
`/data/shared/datasets/benchmark_scene_v1_mvp_20261003/`. Later Group 1/Group 3
integration is separate; administrator-managed asset publication remains pending.

## G2-03 Sensor Validation

The [validation guide](docs/g2_03_sensor_validation.md) describes portable proof evidence and receipt-based policy verification. Dataset release stays permanently held until a separately reviewed acceptance-record contract exists; completed validation does not grant acceptance.

The [image suitability examples and agreement notebook](notebooks/image_suitability/README.md) records owner decisions for the selected B1 frames, with both rendering modes and fresh component measurements. V1 failures are rejected now; inspector-lighting corrections belong to the V2 handoff. Counterpart review remains pending.

We are revising the [sensor validation suite](docs/g2_03_sensor_validation.md) after review. Nominal schema and integrity checks cover every pilot frame; brightness and clipping cover a frozen stratified audit. The explicit retained V1 policy rejects failing captures without threshold relaxation. Fixture/corruption suite success is separate from pilot acceptance; release remains blocked for these rejected pilots. The standalone image-quality checker retains its existing defaults. The guide documents evidence-derived verdicts, cache identity requirements and remaining publication work.

## G2-15 recovery evidence

The [live notebook retention and review checklist](docs/live_notebook_retention.md) preserves the historical files at their existing shared paths pending individual review. This inventory is separate from sensor-validation acceptance.

Start at the [G2-15 recovery evidence index](docs/recovery_ledger.md) for the selected
source path, verified results, carried-forward inventory and remaining tests.
[Source-relocation smoke summary and hashes](docs/evidence/a1_layout_smoke_5595.md) are published
with the index. Crystal confirmed CPA A1 acceptance; downstream handoff access
and expanded-contract acceptance remain separate.

## RGB validation proposal

The [draft RGB trial](docs/rgb_validation_trial.md) explains size/framing, brightness,
clipping and repeatability checks, the initial diagnostic comparison, and the
decisions for Chi Chun. It changes no acceptance rule. Formal two-batch
repeatability is B1; it does not become an added A1/A3 prerequisite.

The [A2 real-launch rejection test](docs/a2_launch_rejection.md) pairs a valid
render with a deliberately invalid metadata case through the same launcher.
Both test receipts pass: the control succeeds and the invalid record fails as
expected.

See [fresh RGB and A2 execution](docs/rgb_200_and_a2_run.md) for the matched
200-frame run and retained evidence: generation/schema and all checkpoints pass;
provisional RGB quality is 133/200 passing, 67 flagged (overall fail).
CPA A1 acceptance is confirmed;
A3a field-reconciliation work and A3b downstream receipt remain separate historical scope. The original G2-16 v1 interfaces retain their frozen status. Current G2-16 evidence is the source-derived v2 register, strict inference guard and [sealed receiving handoff](docs/g2_16_handoff.md#sealed-delivery); historical v1 gaps do not replace that later evidence.

The [G2-16 error-budget note](docs/g2-16_uncertainty_error_budget.md) defines covariance validity, pixel-edge boxes, and the `G2_16_QUAT_NORM_TOL`, `G2_16_COV_TOL`, and `G2_16_RECEIVER_MAX_AGE_NS` validation settings. Later native guard and receiving evidence supersedes the initial fixture-only status. Source-backed conditional timing remains distinct from unresolved physical calibration.

## Split And Lineage Registry

The [split registry guide](docs/split_registry.md) covers the configuration,
generation/consumer contract, evaluation protocol and pending acceptance decisions.
[Registry settings](configs/split_registry.json) contain the real catalogue, proposed
policy, source pins and non-executable stakeholder/scenario placeholders.
The [B3 evidence notebook](notebooks/b3_split_lineage_evidence.py) presents execution
results. Merging the implementation does not itself establish B3 acceptance.

## G2-16 Review & G2-18 Temporal Loader

The [G2-16 handoff guide](docs/g2_16_handoff.md) links the completed PDF exports, page review and sealed supplement under the explicitly approved nbconvert exception. Its strict inference guard checks forbidden fields, causal capture timing and guarded cache access on retained images and newly rendered native callbacks. Delivery is complete for the recorded handoff; full-mission, physical-calibration and whole-controller acceptance remain separate.

The [native guard notebook](notebooks/g2_16_native_guard.py) executes newly rendered camera callbacks and checks the complete guard-to-model census against actual native clock epochs. Its measured diagnostic prefix preserves image fidelity and keeps full-mission, physical-calibration and whole-controller acceptance separate.

The [native target-binding diagnostic](docs/g2_16_handoff.md#native-target-binding) compares the actual mounted scene with the published asset/body rotation and centre-of-mass offset, then checks every retained camera pose on CUDA against native USD arithmetic. Its restricted output separates static frame validation from per-acquisition target readback and physical calibration.

The [acquisition target-readback path](docs/g2_16_handoff.md#acquisition-target-readback) binds each newly rendered pair to native target transforms and clock evidence through a separate capture wrapper. The full-mode proof checks the complete readback census and actual guarded model requests while retaining target poses only as restricted evaluation truth.

The [sensor configuration](configs/g2_sensor_configuration.json) pins native sources, declares camera/body/optical mappings and native periods, and exposes source-backed setting resolution. Unmeasured sensor budgets and unavailable telemetry remain explicit; the [configuration procedure](docs/g2_h05_mission_handoff.md#native-receiving--journal) verifies each supplied value against its evidence.

The [native receiving map and mission journal](docs/g2_h05_mission_handoff.md#native-receiving--journal) bind declared mounted-camera metadata to our sensor reference and record causal camera, telemetry, decision, restricted truth and native action events. Completed journals export the H-05 compiler stream; waypoint outcomes remain distinct from burn-edge commands. The real retained-sequence audit checks source mappings and exact journal replay without inventing missing sensor events.

The [mission and temporal handoff proposal](docs/g2_h05_mission_handoff.md) adds an H-02 assumption envelope, a resumable H-05 producer journal, a causal episode compiler and a mounted-camera survey audit. The later native temporal proof verifies conditional timing, modeled imperfections and prospective split enrollment. Source inventories preserve missing arrivals and historical frozen-register differences; physical sensor calibration remains separate. Group 3 may adopt the documented interface without its feedback becoming an implementation prerequisite.

The [Benchmark completion plan](docs/g2_h05_mission_handoff.md#completion-plan) covers receiving compatibility, native callbacks, sensor configuration, temporal sequences and proof. Initial reconciliation keeps proposed pin replacements and field-level differences separate from later source-bound receiving checks. The current sealed handoff and clean temporal consumer proof define verified compatibility; Group 1 review or comments are not prerequisites for PR #143.

The native camera callback recorder now retains acquisition, arrival and readiness evidence separately and exports compiler-ready camera events with exact resume. The handover reconciliation command compares the frozen register from verified git history with the current field definitions, making our receiving compatibility work concrete without waiving factual mismatches. Both interfaces are documented in the mission handoff proposal.

The PR #146/#147 update pins the rebuilt Inspector and amended observatory, preserves the historical sensor reference, and adds a versioned dynamics binding to the sealed H-02 fixtures. Force, frame, time and burn-edge declarations are checked before versioned episodes are compiled. Reference acceptance remains separate from native solver validation; archived survey captures are not recertified by a publication-manifest update.

We apply the retained Group 3 review: explicit camera/optical-frame bindings, finite-value checks, immutable reused image/estimate identities and stable stream configuration. The Inspector source hash is refreshed only after comparing every stored specification section with the current published file. Later receiving and clean consumer proofs retain their scoped compatibility; broader controller operation remains a separate claim.

The [G2-18 schema and temporal loader](docs/g2_18_temporal_dataset.md) validates episode provenance, produces past-only windows and missing-data masks, aligns declared telemetry by arrival time, and rejects cross-split lineage overlap. Native evidence includes diagnostic proxy residuals and conditional timing checks. Its [recipient review procedure](docs/g2_18_temporal_dataset.md#recipient-review) verifies the complete selected factorial collection with distinct condition streams and unchanged shared lineage, measurements and masks. The later scoped radiation measurement records detector-conditioned operational times; damage visibility remains explicitly unknown. The [sealed delivery](docs/g2_18_recipient_delivery.md#current-delivery-status) includes reviewed PDF exports and completed final-location recipient replay. This evidence does not claim a completed production dataset or physical detector calibration.

The [portable recipient loader](docs/g2_18_temporal_dataset.md#portable-recipient-loading) packages unchanged loader dependencies and resolves timing-policy evidence by hash inside the bundle. The clean scheduled recipient proof compares every retained window using an exported committed consumer, isolated Python process, verified pinned dependency versions and denied producer reads. This satisfies D-112 objective compatibility; another account is not a technical prerequisite. The completed final-location replay and member-owned read-only custody are retained separately from administrator-managed asset publication.

The [portable observation exporter](docs/g2_18_temporal_dataset.md#observation-only-inputs) prepares the full collection for observation-based studies with condition metadata and image-routing paths kept outside model records. Its scheduled proof checks every value and mask with original producer reads denied. The independent healthy validation family now supports frozen development calibration. The original full-trajectory scorer still refuses incomplete factorial horizons; the separately frozen [pilot measurement](docs/g2_18_observable_measurements.md#frozen-radiation-protocol) retains every declared development window without changing that refusal.

The [calibration family planner](docs/g2_18_temporal_dataset.md#calibration-family-preparation) prospectively registers the complete new published lighting-pair catalogue with both interventions disabled. It preserves old assignments and keeps reversed pairs together. That earlier preparation assigned only training roles and did not qualify a native launch. The [exposure catalogue](docs/g2_18_temporal_dataset.md#exposure-scenario-catalogue) extends that registry under the unchanged policy using a complete published exposure sweep; existing training assignments remain intact. The recovered independent healthy trajectory, its calibration eligibility and calibration/evaluation separation now support the frozen pilot threshold; original scheduler and monitoring outcomes remain preserved. The [native exposure adapter](docs/g2_18_temporal_dataset.md#native-exposure-admission) binds the assigned seed and exposure to the pinned parser and renderer setter, preserving source settings and requiring a verified healthy realization and matching callback adapter before full flights. The [bounded native probe](docs/g2_18_temporal_dataset.md#native-exposure-probe) verifies actual exposure readback and frame seeds with the existing inference and target-frame gates. The [healthy trajectory path](docs/g2_18_temporal_dataset.md#healthy-calibration-trajectories) prepares fresh family-seeded background counts and audits their native causal export. Its optional [capture stage timing](docs/g2_18_temporal_dataset.md#capture-stage-timing) measures where host wall and CPU time are spent while preserving the native execution order. The same timed harness retains native-PID GPU activity from startup through cleanup, with explicit counter gaps and a source-bound correlation audit. Optional selected-acquisition Nsight Systems tracing binds nested capture markers to the original stage records.

The [capture timing investigation](docs/g2_18_temporal_dataset.md#capture-stage-timing) separates native application updates from frame-wait polling, and complete scene animation scans from uncached target transforms. The optional trace preserves every acquisition gate and reports its inspected scene census. Its review proof covers composition changes, listener faults and stage replacement against the full-scan oracle.

The [change-aware scene validator](docs/g2_18_temporal_dataset.md#change-aware-scene-validation) rechecks native USD changes while retaining both live mount reads. Its optional isolated-scene edit proof compares invalidation with full scans and verifies that the live flight layers remain unchanged.

The [event-window preparation audit](docs/g2_18_temporal_dataset.md#event-window-preparation) compares retained case measurements with the intended checkout and reruns installed plan/preflight checks on copies. The launcher refuses stale source before allocating an attempt. Historical sizing remains visible while new measurements are prepared at unchanged fidelity.

The loader now consumes the compiled G2-17 registry, rejects development access to restricted families, and verifies registered scene and causal ancestry. The [Group 1 receiving check](src/validation/validate_g2_handover.py) reads [pinned handover sources](configs/g2_handover.json), retains the frozen sensor definitions, and reports compatibility drift in an immutable receipt. Benchmark's versioned receiving map and later native temporal evidence preserve those historical differences. Consult the [current acceptance status](docs/g2_flight_acceptance.md#current-g2-16--g2-18-acceptance) for the verified scope and remaining qualifications.

Handover and Inspector references use verified immutable asset-version paths. Yaimara's [PR #142](http://jwst-ws:3970/jwst-inspect/jwst_inspect/pulls/142) supplies a static anomaly-evidence inventory and proposed definitions; it supplies no timed episodes or new observation privileges. Its relation to the temporal pilot is documented in the loader guide.

## G2-19 Anomaly Specification

The first local [G2-19 specification and source audit](docs/g2_19_anomaly_benchmark.md) reconciles [Yaimara’s owner draft](interface/damage_taxonomy_v1.yaml) with the latest pinned Group 1 handoff and derives taxonomy, severity and control planning tables. The owner input stays unchanged; the export adds source-derived class, mask and G2-16 mappings. Its label validator separates hidden cause from observed symptom, requires matched healthy controls, and rejects unsupported visible positives and cross-split reuse. Measured detectability, rendered pilot masks and full-class acceptance remain pending. The audit reports the Group 1 sensor specification's stale G2-16 register pin explicitly.

The export also retains Yaimara's exact PR #142 owner proposal and a separate [producer-evidence review](docs/g2_19_anomaly_benchmark.md#owner-proposal--producer-evidence). Selected retained RGB/mask bytes and metadata are hash-verified without decoding or accepting labels. Producer unresolved observations stay outside receiver scoring; definitions and source alignment remain pending. Historical planning inputs use immutable version paths, and the accepted receiver-pilot status is distinct from later Group 1 producer evidence.

## Pipeline entry points

- **Existing verified nominal integration:** [workflow selector](notebooks/G2_04_1_README.md).
- **New layout candidate:** [pipeline walkthrough](notebooks/pipeline_walkthrough.ipynb)
  and [generation code](src/generation/README.md). This copies the advanced Factory
  into `src/generation/`; job 5595 passed the workstation nominal smoke; receiver access and promotion remain pending.
- [Milestone reports](docs/milestones/README.md) and
  [copy source map and promotion gates](docs/milestones/A1_layout.md).

## Source and artifact locations

Git Temu is our authoritative forge. Follow the [team workflow](docs/governance/gittemu.md)
and develop from a personal checkout. Merged code is published read-only at
`/data/groups/benchmark/source/`; the source-generation receipt at the group root
identifies the published commit. The older shared `jwst_inspect/` checkout and
retained Factory trees are historical references.

Run outputs belong in authorized attempt directories; retained evidence belongs
under `/data/groups/benchmark/records/`. The [consumer guide](docs/v1_consumer_handoff.md)
names the current candidate, split and checkpoint paths. Dataset/model publication
uses the administrator-reviewed workflow in `/data/shared/assets/README.md`;
historical `/data/shared/datasets/v1` examples are not evidence of a current release.

Use the [canonical generation guide](src/generation/README.md) for preparation
and the [B6 guide](docs/b6_training_budget.md) for the measured training workflow.
Read-only published source is a reference, not a member's execution checkout.

## Byte-identity and MLflow logging (Factory runs)

Three standalone tools, added for G2-02. `run_byte_identity.py` and
`log_run_to_mlflow.py` read an already-finished `synthetic_data_factory` run;
`sample_gpu_utilization.py` runs alongside a live one. None of the three
launches the Factory itself, so none costs a GPU shard on their own. Run all
three in the `jwst-base` conda env (it has `mlflow`; the Isaac Sim container
does not).

`run_byte_identity.py` scores a tiered gate, not pure sha256: Tier 1
(`depth`, `depth_preview`, `depth_statistics`, `segmentation_classes`,
`semantic_segmentation`) requires an exact match; Tier 2 (`rgb_rt`, `rgb_pt`,
`refined_bbox`) is scored by similarity tolerance (PSNR/pixel-diff for RGB,
per-class IoU for bbox); native `bbox`, `bbox_preview`,
`refined_bbox_preview`, `counterfactual_pair`, and `frame` are reported but
excluded from the gate. Tiering and the bbox exclusion are Arturo-confirmed,
`decisions.md` 2026-09-03. Thresholds are env knobs
(`BYTE_IDENTITY_RGB_PSNR_MIN_DB`, `BYTE_IDENTITY_RGB_MAX_PIXEL_DIFF_FRACTION`,
`BYTE_IDENTITY_BBOX_IOU_MIN`).

`sample_gpu_utilization.py` polls `nvidia-smi` on an interval and appends
JSONL, run in the background alongside a real job:

```bash
python src/validation/sample_gpu_utilization.py --out gpu_samples.jsonl &
SAMPLER_PID=$!
<run the actual job>
kill "$SAMPLER_PID"
```

Feed the result to `log_run_to_mlflow.py` with `--gpu-samples`; omitted means
GPU utilization is logged as not sampled, never guessed.

Source of truth is `benchmark/src/` in Git Temu. The second command group below
is retained for historical Factory-tree reproduction; current mirror equivalence
is not asserted. Use the personal-checkout commands for current development:

```bash
# from this clone (benchmark/):
python src/validation/run_byte_identity.py <run_a>/dataset <run_b>/dataset --out report.json
python src/validation/log_run_to_mlflow.py --latest --job-id <slurm job id> --gpu-samples <path>

# from the live tree (/data/groups/benchmark/synthetic_data_factory/):
python scripts/run_byte_identity.py <run_a>/dataset <run_b>/dataset --out report.json
python scripts/log_run_to_mlflow.py --latest --job-id <slurm job id> --gpu-samples <path>
```

Before the MLflow one, export your own credentials (same as your JupyterHub
login):

```bash
export MLFLOW_TRACKING_USERNAME="$USER"
export MLFLOW_TRACKING_PASSWORD="<your login password>"
```

Add `--byte-identity-report report.json` to attach a comparison's metrics to
the MLflow run too.

`--latest` resolves to the most recently finished run under
`/data/groups/benchmark/runs` (override with `--dev-output-root`); the
`--log-file` for the GPU device string is auto-derived from `--job-id` unless
passed explicitly. Absent MLflow credentials, the logger reports
`credentials_absent` and computes/prints everything anyway rather than failing
silently or faking a post.

## Historical interface plan (not a release inventory)

- `synthetic_schema_v0.json`, `data_card.md` (in `interface/`).
- `replicator_generate.py` (copied alongside the data for provenance).
- `sample_dataset_fixed_seed/` - the small fixed-seed sample.
- `dataset_manifest.json` + per-episode `episode_metadata.json`.
- `perception_baseline_report.md` + `perception_metrics.json`
  (-> /data/shared/checkpoints/perception).

## Original definition of done

The fixed-seed sample regenerates to the schema (RGB, depth, semantic +
instance segmentation, camera, inspector state, lighting, material, anomaly,
task, seed); domain randomization is parameterized code, never a hand-picked
list; a perception baseline reports metrics on documented splits; the data
card and data-quality report exist; regeneration under the same seed
reproduces the sample.

## RGB Capture Experiment

The [controlled experiment notebook](notebooks/diagnostics/rgb_capture_experiment.ipynb) tests capture settling, exposure and tone mapping on matched views. Its [percent-format source](notebooks/diagnostics/rgb_capture_experiment.py) is the editable source. See the [experiment guide](docs/rgb_capture_experiment.md) for execution and measured results. The five image-quality checks evaluate RT and PT independently; no RGB byte-equality check is added.

The [native frame evidence notebook](notebooks/g2_frame_quality_evidence.py) now evaluates the complete retained survey with batched GPU camera/body/target transforms, quaternion round trips and timing-quality reports. The [field compatibility audit](src/temporal/dynamics_compatibility.py) reads verified native declarations and distinguishes matches, conversions, different force models and unresolved numerical checks. These diagnostics preserve restricted truth and do not certify a new flight or canonical target-origin calibration.

The [compiled-episode quality report](src/temporal/episode_quality.py) records per-channel missingness, causal timing, age/alignment masks and collection leakage using the temporal loader’s own admission and selection rules. Missing, unreadable and malformed episode inputs remain explicit in the failure report, and the CLI exits unsuccessfully after saving that report. Resume binds the ordered admission results, including failures, so repaired inputs require a new output directory. Reports with no admitted decisions perform no device reductions; physical sensor residuals and pilot acceptance remain unmeasured.

Direct [receiving rejection checks](tests/test_g2_receiving_map.py) use verified retained metadata, and [compiler action checks](tests/test_g2_compiler_actions.py) verify that restricted actions cannot alter model observation windows. Both complement the full retained receiving audit without claiming new native execution or measured calibration.

The [telemetry phase recorder](src/temporal/telemetry_events.py) retains separate acquisition, arrival and explicit loss callbacks for declared channels. Pending and dropped samples never acquire invented delivery timestamps. The [mission compiler](src/temporal/handoff.py) accepts `--mission-receipt` to verify an identity-bound completed journal and its original camera/telemetry receipts before exporting causal episodes and restricted truth/actions. New mission receipts bind their recording identity; existing receipts retain their original bytes. These paths need actual sensor callbacks and source-backed sensor models before temporal-dataset acceptance.

The [channel-effects engine](src/temporal/sensor_effects.py) applies separately configured cadence, delay/jitter, dropout, bias, drift, normal noise and quantization on CUDA. Every parameter is source-bound, and acquisition-keyed randomness preserves results across batching. `G2_SENSOR_SEED` defaults to the project seed. Planned delivery remains separate from actual callbacks, and proxy outputs remain uncalibrated until physical residual evidence supports them. The [handoff guide](docs/g2_h05_mission_handoff.md) documents the parameter file and typed recorder boundary.

The [camera delivery queue](src/temporal/sensor_delivery.py) releases modeled observations at evidenced native clock callbacks, preserves pending and dropped outcomes, and selects the newest delivered acquisition under the camera timing policy. Its independent timing scheduler selects the first real acquisition per sampling interval, preserving nanosecond-rounded native timestamps without interpolation. The [delivery proof notebook](notebooks/g2_sensor_delivery_evidence.py) checks all retained native captures, restart, chunk invariance and causal selection against a batched timestamp oracle. Diagnostic replay leaves original camera receipts unchanged and does not claim live delayed-sensor execution, calibrated operating parameters or completed mission sequences. The [handoff guide](docs/g2_h05_mission_handoff.md#native-receiving--journal) documents inputs, knobs and execution.

The [live delivery adapter](src/temporal/live_sensor_delivery.py) now gates actual native pilot inference with that queue. Separate source and model journals preserve original preparation, modeled arrival and actual model completion. Missing, dropped and stale images cannot enter inference; a still-fresh completed belief can be reused. The [private harness exporter](src/temporal/prepare_live_delivery.py) binds the existing perception pilot to its pinned source commit and refuses drift. The [live proof notebook](notebooks/g2_live_delivery_evidence.py) audits every retained capture, delivery decision, model call and controller receipt. This bounded development probe exercises live causality while leaving sensor calibration, frozen alignment budgets and full temporal-dataset acceptance unresolved.

The [native timing suite](src/temporal/native_timing_suite.py) prepares sourced normal, jitter/loss, total-loss and capture-gap controls, then reuses one native scene and trained model across all cases and lighting arms. Its [proof notebook](notebooks/g2_timing_suite_evidence.py) executes the actual runtime before auditing every decision, model call and shared acquisition pose. The capture-gap control must demonstrate fresh-image reuse without repeat inference; total loss must produce no model calls. The existing freshness limit remains unchanged, and missing alignment budgets remain explicit. The [handoff guide](docs/g2_h05_mission_handoff.md#native-receiving--journal) documents the runtime, qualification boundary and source-backed settings.

The [native sensor proxy](src/temporal/native_sensor_proxy.py) adds source-bound RGB-mean telemetry at actual camera callbacks. CUDA reduces every acquired pixel; explicit bias/drift controls remain distinct from detector calibration. The [proof notebook](notebooks/g2_sensor_proxy_evidence.py) validates residuals, chunk-consistent cadence, causal delivery and observation permissions while retaining original RGB policy inputs. See the [handoff guide](docs/g2_h05_mission_handoff.md#native-receiving--journal) for profile sources, runtime configuration and unresolved operating budgets.

The [sensor operating profile](src/temporal/sensor_operating_profile.py) derives a conditional motion-staleness budget from a pinned prior native mission, fixed camera mount and existing freshness limit. The [operating proof](notebooks/g2_operating_profile_evidence.py) supports prospective native execution, verifies the policy before startup and every camera binding before inference, then audits complete receipts and restricted pose residuals on CUDA. The [temporal exporter](src/temporal/native_temporal.py) requires pre-generation family enrollment and compares every loader mask and value with native decisions. The [trajectory audit](src/temporal/native_safety_audit.py) independently recomputes recorded state metrics and distinguishes full horizons from prefixes and early termination. Detector calibration, continuous motion bounds, abort exercises and total control-error margins remain separate acceptance evidence; the [handoff guide](docs/g2_h05_mission_handoff.md#native-receiving--journal) documents the execution path.

The [independent controls](docs/g2_independent_controls.md) enroll healthy, radiation-only, damage-only and combined conditions before generation. Shared CUDA count realizations and a published visual damage patch keep the factors independent; native callbacks retain auxiliary observations while event truth stays restricted. The operating notebook audits exported radiation acquisitions and can require onset coverage with `G2_CONTROL_REQUIRE_ONSET=1`. The source component proof and full native flight acceptance remain distinct.

The [flight acceptance report](docs/g2_flight_acceptance.md) combines scheduler state and hash-bound receipts in a separate immutable snapshot. It distinguishes successful prefixes, interrupted flights, complete horizons and unresolved scientific gates without changing native source files or recomputing GPU metrics. Its CPU-only proof notebook checks actual retained attempts; full-flight and scientific acceptance remain separate verdicts.

The [operating run monitor](src/experiments/operating_run_watch.py) retains actual scheduler state, causal progress and terminal notebook checks. The batch entry refuses an interrupted native attempt and disables automatic requeue because simulator state restoration is not implemented. Preserve preemption evidence and use the documented recovery boundary; completed audit caches remain reusable.

Watcher errors retain the scheduler command, exit code, stdout and stderr. `G2_OPERATING_WATCH_MAX_ERRORS` defaults to `3` consecutive failures; a successful observation resets the count. `G2_OPERATING_WATCH_ERROR_BACKOFF` defaults to `2`, multiplying the normal poll delay after each error, capped by the measured stall window. Invalid job IDs, malformed metadata, missing files and permission errors stop immediately. Exhaustion writes `watch/watcher-stopped.json` and exits nonzero while keeping `terminal=false` and `execution_verified=false`; it neither cancels nor resubmits the workload. A stopped watcher requires inspection and an explicit restart after resolving its error.

A successful accounting query may temporarily omit a newly submitted job. Treat that absence as `AccountingPendingError`, retain its raw response and apply the same bounded transient retry budget. Keep malformed metadata failures distinct; an accounting delay does not establish job failure or permit resubmission.

Use `notebooks/g2_probe_refusal_evidence.py` to reverify retained sampler bindings, export unavailable readings and compare measured throughput with the selected sizing reference. Supply `G2_REFUSAL_REPO`, `G2_REFUSAL_ATTEMPT`, `G2_REFUSAL_REFERENCE` and a new `G2_REFUSAL_OUTPUT`. This CPU metadata audit preserves the original refusal, checks normal live accounting and verifies empty-response classification using an absent array task of its own non-array job (`G2_WATCH_ABSENT_TASK` defaults to `0`). It does not recreate the original startup race or qualify stale telemetry.

Use `notebooks/g2_watcher_error_evidence.py` for scheduled CPU metadata verification. Supply `G2_WATCH_PROOF_REPO`, `G2_WATCH_PROOF_ROOT`, `G2_WATCH_PROOF_SIZING` and `G2_WATCH_PROOF_RETIRED_JOB`. The notebook observes its real audit job and a real retired job, retaining normal status and the explicit nonretryable stop. It does not simulate a controller outage or claim transient-outage exhaustion was exercised.

The [receiving frame validator](src/temporal/validate_receiving_frames.py) reconstructs the sealed reference frames on CUDA and checks every supplied trajectory sample, including the moving-frame velocity term and quaternion round trip. Its [proof notebook](notebooks/g2_receiving_frames_evidence.py) retains per-case residuals, source-bound tolerances, exact resume and resource telemetry. The [handoff guide](docs/g2_h05_mission_handoff.md#reference-frame-conversion) distinguishes this receiving arithmetic check from native force, scene-origin, sensor and pilot acceptance.

The [native reconciliation proof](notebooks/g2_native_reconciliation_evidence.py) checks recorded COM/body-origin conversion, heliocentric origin subtraction and gravity formulas on complete retained inputs. It measures omitted angular and changing-COM terms, compares point-mass gravity with the sealed independent inventory, and isolates the native projected-area geometry. Its outputs remain restricted diagnostics; native midpoint force timing, physical model differences and live acceptance remain explicit in the [handoff guide](docs/g2_h05_mission_handoff.md#reference-frame-conversion).

The [full-flight launcher](docs/g2_flight_acceptance.md#full-flight-launcher) prepares a fresh combined-condition attempt from retained measurements, selects the recorded Python interpreter, checks immutable launch inputs and refuses duplicate submission. Preparation and repeated validation have a CPU-only proof; a future authorized flight must exercise its submission and startup-monitoring path.

The [factorial cohort report](docs/g2_flight_acceptance.md#cohort-report) verifies explicit flight selections against all enrolled radiation/damage conditions and their shared family and split. Unsubmitted conditions remain pending, and a retry cannot count as another condition. The receipt-only proof exercises all actual enrollments; complete non-combined native flights and scientific acceptance remain outstanding.

The [observation-evidence exporter](docs/g2_flight_acceptance.md#observation-evidence) prepares causal sensor windows for observability studies. It reuses the existing loader and verifies retained image bytes, keeps routing and intervention truth outside model records, and preserves original unknown observable times. Its receipt-only proof compares output with real native callbacks. The completed [pilot detector measurement](docs/g2_18_observable_measurements.md#frozen-radiation-protocol) supplies separate operational radiation times; rendered-damage visibility remains unknown.

The [calibration-admission check](docs/g2_flight_acceptance.md#calibration-admission) verifies complete, healthy validation inputs and calibration/evaluation independence before threshold fitting. The real prefix proof exercises intervention, incomplete-flight and shared-ancestry refusals. The retained healthy-family eligibility, lineage separation and development protocol freeze now support the [scoped radiation measurement](docs/g2_18_observable_measurements.md). Complete admitted evaluation histories remain required by the original full-trajectory scorer; its refusal is unchanged.

The [CUDA radiation scorer](docs/g2_flight_acceptance.md#radiation-scoring) separates healthy threshold fitting from evaluation and retains batch checkpoints, abstentions and hash-bound outputs. The completed [scoped pilot](docs/g2_18_observable_measurements.md) exercises its CUDA calculations with measured sizing, an independent healthy threshold and source-bound completed-checkpoint reuse. The original full-trajectory entry point still refuses incomplete evaluation horizons. Detector-conditioned operational times remain distinct from physical observability.

Radiation scoring serializes writers to each output directory with an exclusive process lock; the admission evidence notebook checks contention and release before GPU validation. See [flight acceptance](docs/g2_flight_acceptance.md#radiation-scoring).

Radiation score inputs and cached decision metadata are checked against admitted windows before reuse. The metadata proof requires `G2_OBSERVABILITY_CHANNEL` from the actual channel registry; numeric checkpoint recovery remains a GPU validation step.

The original full-evaluation radiation notebook prepares a completed-checkpoint reuse comparison with per-run cache counters and separate before/after receipts under `G2_RAD_VERIFICATION_ROOT`. That notebook still requires admitted complete trajectories. The separate [pilot receipt](docs/g2_18_observable_measurements.md#frozen-radiation-protocol) records actual completed score-chunk reuse under its own input and source bindings; it does not prove every interruption-recovery path.

Radiation scoring checks the CUDA UUID and live shard budget against its measured sizing record and retains per-invocation allocation, phase-progress and device/process-memory records. The [completed pilot execution](docs/g2_18_observable_measurements.md#execution--verification) binds these records to its successful measured run and preserves unavailable process-memory readings explicitly. `G2_RAD_SAMPLE_S` controls sampling.

Radiation runtime receipts preserve failed and interrupted invocations, explicit unavailable-memory counts and partial evidence hashes. Success verification requires the complete runtime file set and terminal progress. The CPU proof checks real SIGTERM unwinding; the completed pilot supplies successful GPU runtime termination. Interrupted GPU-cleanup behavior remains a separate claim.

Prepare the remaining factorial conditions with `src/experiments/factorial_preparation.py` and its `notebooks/g2_factorial_preparation.py` proof. The audit preserves enrolled factors, family and full event horizon, checks source/publication identities, and writes non-submittable requests with measurement and launcher prerequisites. See [factorial preparation](docs/g2_flight_acceptance.md#remaining-factorial-preparation).

The full-flight launcher supports `prepare --case` for each enrolled factorial condition, requiring matching onset and memory evidence and binding the native control records before preparing a submission. CPU case-admission and wrong-case refusal checks pass; the other conditions still need GPU measurements.

Use `src/experiments/factorial_probe.py` to prepare a fresh bounded native measurement for an enrolled control condition. Resource estimates are labelled bootstrap evidence; the new run must qualify its own case before onset and full-flight preparation.

Derive longer event-window probes from each accepted condition with `src/experiments/event_window_plan.py` and `notebooks/g2_event_window_sizing.py`. The reports preserve full fidelity, account for measured callback timing and total job overhead, and refuse to treat a smaller unmeasured grant as ready. See [event window sizing](docs/g2_flight_acceptance.md#event-window-sizing).

Prepare the measured event-window GPU notebooks with `src/experiments/event_window_launch.py` and verify their real preflight refusals using `notebooks/g2_event_launch_preparation.py`. Failed preflights retain diagnostic recipes without a submittable launch identity. See [event window sizing](docs/g2_flight_acceptance.md#event-window-sizing).

Diagnose a refused native operating point with `src/experiments/native_profile_probe.py`, then report its complete function and phase timings using `notebooks/g2_native_profile_report.py`. The bounded diagnostic uses an isolated harness copy and preserves captured fidelity; profiled timings do not qualify throughput. See [event window sizing](docs/g2_flight_acceptance.md#event-window-sizing).

Temporal schema setup uses exact-content check reuse controlled by `G2_SCHEMA_CACHE_ENTRIES` (default `0`; set `1` to opt in). Fresh validators preserve every instance check. Reproduce schema equivalence and matched native timings with `notebooks/g2_schema_cache_evidence.py` and `notebooks/g2_schema_cache_comparison.py`; see [event window sizing](docs/g2_flight_acceptance.md#event-window-sizing).

Schema-check caching remains opt-in until native observation equivalence is established. Faster scheduler time and matching state telemetry do not establish equivalence when rendered capture hashes differ; preserve the failed comparison and resolve image reproducibility before adopting the optimization.

Audit rendered repeatability with `src/experiments/native_image_repeatability.py` and the appended `notebooks/g2_native_image_repeatability.py` cell block. The CUDA audit compares every image channel across a baseline, cached candidate and unchanged baseline repeat, retaining per-image CSV measurements and source-bound telemetry. One repeat does not establish cache equivalence.

Trace native renderer waits with `src/experiments/native_render_probe.py` and `notebooks/g2_native_render_trace.py`. The isolated diagnostic retains actual viewport/readback update counts and renderer settings without modifying the published runtime or rendering parameters. See [event window sizing](docs/g2_flight_acceptance.md#event-window-sizing).

Test the isolated readback boundary with `src/experiments/native_boundary_probe.py`. Its capture delegate pauses sensor-viewport updates after the actual frame callback and restores them after PNG completion. The appended proof checks retained frame IDs and restoration. Compare complete repeated renderer pairs with `notebooks/g2_boundary_comparison.py`; this experimental path remains separate from production.

PR143 scientific acceptance proceeds with schema caching disabled. Renderer-repeatability and cache optimization are separate diagnostics, not prerequisites for factorial coverage, observation admission or dynamics/safety checks. Required scientific and scheduler gates still apply.

Audit complete retained actuation with `src/experiments/native_actuation_audit.py` through `notebooks/g2_native_actuation.py`. Measure all available factorial radiation phases with `src/experiments/factorial_signal_audit.py` through `notebooks/g2_factorial_signals.py`. Both use scheduled CUDA reductions and retain full CSV evidence; descriptive residuals and phase contrasts do not establish full dynamics or calibrated observability.

Measure cache-disabled CPU allocation scaling with `src/experiments/native_cpu_probe.py` and verify complete matched results using `src/experiments/native_cpu_report.py`. The native child inherits a checked CPU affinity; accepted-output throughput includes execution and audits. This CPU ladder does not automatically approve an event-window preflight. See [CPU Allocation Probes](docs/g2_flight_acceptance.md#cpu-allocation-probes).

Native renderer traces retain process and calling-thread CPU clocks alongside wall time, separating generator execution from work between yielded updates. `native_render_report.py` aggregates those clocks by renderer and phase without asserting a preflight bottleneck from elapsed time alone.

The native actuation audit also retains declared isotropic-inertia torque residuals, quaternion shortest-angle diagnostics and excitation counts. These evaluator-only measurements do not qualify native inertia, angular dynamics or continuous safety.

Prepare isolated native body-property and abort-command experiments with `src/experiments/native_abort_probe.py`. The probe reads the live rigid-body mass/inertia and composed USD physics attributes, and requests abort through the public phase eligibility contract. Approach rejection, accepted requests and completed retreats remain separate evidence claims.

Measure actual zero-input velocity decay with `src/experiments/native_decay_probe.py` and `native_free_decay.py`. This separate physical experiment retains explicit initial velocities and every native step; it does not replace flight, abort or convergence acceptance.

Use `src/experiments/native_abort_retreat_probe.py` for a normal-reset native scripted abort experiment. The controller reaches public abort eligibility through physics; the trajectory audit independently checks recorded retreat clearance, radial settling, cruise speed and the completion event. Native navigation inputs and sampled-boundary checks qualify the mechanism only, not camera-policy or continuous safety acceptance. See `docs/g2_flight_acceptance.md` for measurement and runtime controls.

Collect per-physics-step poses and composed collision-prim bounds with `src/experiments/native_collision_probe.py`. The CUDA audit checks conservative linear swept geometry at native physics resolution, while leaving continuous collision acceptance unverified. Use `src/experiments/native_camera_abort_probe.py` to bind actual camera decisions, commands and outcomes and enforce native abort authority. A prefix without an accepted abort remains explicitly unexercised.

Use `src/experiments/native_contact_probe.py` to inspect real PhysX shape statistics, collider-query responses, CCD settings and every physics-step contact report. A separate real-scene overlap control verifies the contact detector after the flight. This isolated variant requests scene CCD through the native configuration and enables body speculative CCD; retained requested/effective settings distinguish supported behavior from a requested flag.

Use `native_contact_probe.py --refinement` with `--baseline` to compare physics substeps while preserving the control interval and mission settings. Each refinement needs its own successful sizing probe. `acceptance_readiness.py` reports published receiving checks and observation-export admission; it does not fit a detector. `review_evidence.py` copies hash-verified proof artifacts to a new allowed run folder for reviewers, without claiming sealed custody. See `docs/g2_flight_acceptance.md` for the boundaries.

For a third physics resolution, add `--intermediate` to the measured contact/refinement preparation. The native comparison retains adjacent-resolution differences at every common control epoch and reports decreasing or increasing errors explicitly. Three-step results remain descriptive until numerical and physical acceptance criteria are justified.

Use `src/experiments/angular_response.py` to inspect retained physics-step orientations, first applied torque and phase-specific angular differences on CUDA. Its executed notebook distinguishes observed pose plateaus from an established engine cause; see the acceptance guide for input and output parameters.

Use `native_angular_probe.py` for an isolated native substep readback probe. It records uncached angular velocity and pose from separate tensor views plus the direct PhysX pose, with explicit availability and hash-bound evidence.

The angular probe supports opt-in `--synchronize` to compare direct pose before and after the native Fabric-forward call. It records source identity and enforces unchanged tensor state; the mode requires a fresh native proof run.

The angular probe also supports `--hold-first-action` and `--external-forces-every-iteration` for matched native solver diagnostics. The audit verifies constant commands and active torque; these experiments do not change production solver defaults.

Use `--zero-torque-source` with a retained angular readback trace and `--zero-torque-case plateau` or `motion` to isolate native unforced rotation. The probe derives initial rates from that trace, verifies the native velocity setter, and retains per-substep orientation increments with zero-wrench checks. See the acceptance guide for selection and qualification rules.

Add `--vary-physics-dt` to the zero-torque preparer and receipt comparison to measure one initial-rate case across distinct physics intervals. The comparison requires identical initial state, source selection, control period and simulated duration, and retains the measured orientation-to-angular-speed path ratio without granting convergence acceptance.

Use `--solver-type` and `--pose-roundtrip` for matched native solver/readback isolation. The pose control tests a measured-rate quaternion update without advancing physics, then requires exact pose and velocity restoration. `native_spin_report.py --vary-solver` admits only matched PGS/TGS cases with requested and authored solver settings verified.

To assess a diagnostic solver under timestep refinement, keep `--solver-type` fixed across preparations and compare using `--vary-physics-dt`. The report orders retained CUDA path summaries from coarse to fine and records whether absolute and relative rotation discrepancies decrease at each refinement. This descriptive check does not establish a physical error tolerance or qualify a production solver change.

Zero-torque probes also retain `spin-storage-precision.json` and per-interval CSV evidence. The CUDA audit compares measured native rotation with local kinematic references and isolates their final float32 storage rounding. Reference states never enter the simulator; the result cannot establish internal solver precision or physical accuracy.

Use `native_angular_probe.py --position-iterations` to pin the diagnostic scene's minimum and maximum position iterations together. The observer verifies requested and authored position and velocity bounds. `native_spin_report.py --vary-position-iterations` compares distinct explicit clamps while requiring all other native settings and inputs to match. These probes characterize iteration sensitivity without changing production fidelity or acceptance floors.

Use `native_spin_matrix.py --attempt <attempt> --attempt <attempt> --output <new-run-folder>` with every retained rate and iteration combination to bind the complete comparison. The host metadata verifier checks each row across iteration clamps and each column across angular rates, preserving the single-variable matching gates. It retains the comparison receipts and a hash-bound CSV alongside the matrix report; incomplete grids fail before comparison. Existing matched native runs can be reused without repeating GPU work.

Build `native_spin_intrinsics.py` with `jwst-nb` and execute the notebook inside a GPU allocation using the pins in `angular_response_requirements.txt`. Set `G2_INTRINSIC_REPO`, `G2_INTRINSIC_MATRIX`, `G2_INTRINSIC_UPSTREAM`, `G2_INTRINSIC_OUTPUT`, `G2_INTRINSIC_SOURCE` and `G2_INTRINSIC_UUID` to the personal clone, verified matrix, pinned upstream-source manifest folder, fresh run output, notebook source and granted device. The notebook measures fast and standard CUDA trigonometry on all retained native intervals, with endpoint and midpoint rates. Its CSV, plots, telemetry and source hashes support arithmetic diagnosis; the upstream source is not asserted to identify the installed binary, and the computed increments never replace native simulation. `RUN_MODE` defaults to `full`, `G2_SEED` defaults to the project seed and `G2_NATIVE_PROJECTION_SAMPLE_S` controls the existing sampler cadence.

The healthy capture timing probe separates renderer settings, viewport setup, capture dispatch, SDK completion updates and PNG persistence/decode using [source-checked instrumentation](src/temporal/native_capture_phases.py). The [G2-18 guide](docs/g2_18_temporal_dataset.md) explains the native readback boundary and why future completion alone does not prove a finished image.

Set `G2_NATIVE_PNG_COMPLETION=drain` only for the measured completion experiment; the default `updates` remains available. Both paths retain SDK completion updates, PNG decoding, dimensions and all native guards. Compare receipts with `benchmark/src/experiments/native_png_comparison.py` before selecting a run path. The experimental `pair_drain` mode retains both capture delegates and defers PNG completion until both renderer dispatches. It keeps the frozen physics guard, original readiness waits and image checks, and refuses publication before both images validate. Use matched native evidence before adopting it.

Complete healthy trajectory preparation inherits the verified probe's capture mode, scene-validation mode and timed harness rather than ambient shell defaults. It binds that identity in `configuration/full/capture-binding.json` and refuses profiled or scene-edit measurements. The capture binding does not waive activity attribution or long-run admission.

`G2_NATIVE_RENDER_PACING` defaults to `default`; the `unlimited` measurement disables only the installed main/rendering loop rate limits. It preserves physics stepping, frame-readiness notifications, renderer settings, output fidelity and image validation. Native receipts read back the controls at startup and before/after every callback; full preparation inherits the measured setting. Adopt only a matched improvement in accepted capture throughput, never a utilization-only increase.

Timed healthy preparation qualifies bound native-PID samples across the complete post-warmup callback interval, retaining startup, teardown and co-tenant diagnostics separately. Missing active counters, identity drift or excessive gaps refuse qualification; a qualified measurement must pass the utilization floor or the evidence-backed bottleneck route. `G2_ACTIVITY_MAX_GAP_CADENCES` defaults to `2`, `G2_ACTIVITY_MIN_STEADY_SAMPLES` to `2`, and the existing warmup and quantile knobs apply. `G2_NATIVE_TASK_THREADS` defaults to `0` for the installed task-pool settings; positive counts are constrained by the measured CPU grant and read back from Kit before capture. Compare accepted capture throughput across the task-pool ladder before selecting a count; task pools do not create additional native scene owners.

Use `healthy_full_prepare.py --bottleneck-attempt <attempt>` repeatedly to supply the complete current-source task-pool ladder. The [bottleneck auditor](src/experiments/native_bottleneck_admission.py) rechecks scheduler completion, executed notebooks, all native source bytes, scientific identity, effective thread counts, accepted end-to-end throughput and complete native activity. It reads the installed member slice policy to prove a VRAM-capacity limit on additional native owners. Only a flat ordered ladder whose selected point is the measured best can name `memory_bound`; this describes capacity, not bandwidth. The launcher retains the helper command and independently refuses memory-headroom failures, unavailable activity and any exception beyond SM utilization. The ordinary single-point path remains available and cannot claim saturation.

The native activity sampler keeps one timestamped process monitor alive across consecutive cycles, as described by the [NVIDIA process-monitoring contract](https://docs.nvidia.com/deploy/nvidia-smi/index.html#process-monitoring). Its raw stream, cleanup status and implementation hashes are verified alongside the activity receipt. Unavailable counters and an unconfirmed shutdown tail never substitute for complete active coverage.

Native admission uses direct `nvmlDeviceGetProcessUtilization` readings with retained driver timestamps, API statuses and versions. It verifies the native PID and UUID, caps driver age at the existing cadence-gap limit, and checks leading, trailing and inter-query coverage within each arm’s complete post-warmup callback window. Missing, stale, future and failed readings remain explicit and refuse admission; pmon remains a separately retained diagnostic. `G2_NVML_BUFFER_RETRIES` defaults to `3` and `G2_NVML_TEXT_BYTES` to `256`. Larger `GPU_PREFLIGHT_PROBE_ITEMS` prefixes are allowed up to the original mission horizons; bootstrap duration scales from the measured prefix and must remain below the bounded-probe threshold.

Apply the unchanged `GPU_PREFLIGHT_WARMUP_S` duration separately from each arm’s first timed callback because the native runtime initializes each arm separately. Every arm must retain the minimum number of qualified steady queries and satisfy the same age and leading/trailing/inter-query gap limits. Retain startup, transitions and teardown as diagnostics and include them in total accepted-output throughput; a short arm with no steady interval cannot qualify. The activity plot shades each arm’s excluded startup window.

### Interrupted Validation Recovery

Use `src/experiments/factorial_recovery.py --attempt <completed-native-attempt> --parent <working-root>` when a factorial job finishes capture but times out before its operating audit completes. Preparation requires a successful native exit, complete decision and camera censuses, matching source and harness, and exact agreement with the original pre-timeout native-file inventory. It builds a separate continuation from the measured notebook with the capture-launch cell removed, sizes validation from retained audit timings and process memory, and preserves the original partial notebook and HTML. Execute the prepared submission under Slurm; the continuation rechecks integrity before and after the operating, temporal, control, state, inference-guard and activity audits. Its recovery receipt keeps full-mission and calibration acceptance separate.

The recovery exporter retains the original enrollment, masks, values, lineage and validation gates while recording an explicit common `reference_root` for original native inputs and separate exports. Load its episode references against that root. If the operating audit already completed before a later recovery failure, `src/experiments/resume_factorial_recovery.py --root <recovery-root>` verifies its completed cache and prepares a new notebook and submission without overwriting the failed notebook or recomputing its sensor audit.

Resume estimates apply the measured full-audit scaling correction to the remaining prefix timings and retain the configured scheduler headroom. `G2_RECOVERY_RESUME_NAME` defaults to `resume`; select a new name to preserve an earlier unsubmitted plan while preparing another continuation.

Recovery allocation, current-probe and final recovery receipts live under `run/executions/<job-id>/`. The final receipt binds that job's allocation and proof alongside the shared scientific audit hashes. Earlier execution records remain immutable; a new scheduler job reuses only identity-verified scientific outputs, not another job's allocation record.

Use `notebooks/g2_recover_validation.py` for a completed native trajectory whose notebook was interrupted during activity validation. Set `G2_RECOVERY_REPO`, `G2_RECOVERY_ATTEMPT`, `G2_RECOVERY_OUTPUT` and `G2_RECOVERY_REFERENCE` to the personal clone, retained attempt, new recovery directory and qualifying prefix. Build with `jwst-nb`, then execute under a scheduled GPU allocation using `execute_quality_notebook.py` and the pinned notebook environment. The container PATH includes `/data/shared/bin`. This recovery notebook has no capture-launch path.

The recovery verifies original source and receipt identities, checks exact CUDA interval integration against the original scalar formula on real prefix measurements, completes the full retained activity audit, and hashes every native artifact before and after. Integer prefix integrals preserve nested interval multiplicity and unavailable counters; they replace the quadratic sample-by-span calculation without changing sampling or scientific inputs. The original interrupted notebook remains partial evidence, exported separately beside the executed continuation and its HTML. Keep both notebooks and the recovery receipt together. The original scheduler timeout remains explicit; recovery does not admit calibration or full-mission acceptance. Profiled attempts require their independent timeline audit and are refused by this scoped recovery.

Use `notebooks/g2_activity_incidents.py` to diagnose retained freshness refusals without replaying captures. Set `G2_INCIDENT_REPO`, `G2_INCIDENT_NATIVE`, `G2_INCIDENT_AUDIT` and `G2_INCIDENT_OUTPUT`; the output directory must be new. This metadata-only notebook may use the CPU partition: it reads receipts and sparse incident records, with no image, mesh, tensor or dataframe work. `G2_ACTIVITY_INCIDENT_NEIGHBORS` defaults to `2` adjacent queries on each side. The report binds native PID, device UUID, source hashes, sample age, API latency, timestamp progression, independent pmon status and active capture spans. It never upgrades the original qualification or treats a changing utilization value as a fresh timestamp.

Use `notebooks/g2_nvml_cursor_comparison.py` alongside a bounded native run to compare zero and advancing NVML cursors against the same PID and UUID. Set `G2_CURSOR_REPO`, `G2_CURSOR_NATIVE` and `G2_CURSOR_OUTPUT` before building and executing the notebook inside the native job allocation. `G2_CURSOR_SAMPLE_S` defaults to `1` second. Query order alternates; only the native PID's returned timestamp advances the cursor. Every status, timestamp and utilization value is retained. Missing/NOT_FOUND responses remain unavailable. Compare the same per-arm warmup and age bound; a short comparison does not establish that rare full-flight staleness is fixed. Production sampling remains unchanged.

Use `notebooks/g2_calibration_eligibility.py` to assess the retained healthy validation family after interrupted postprocessing. Set `G2_ELIGIBILITY_REPO`, `G2_ELIGIBILITY_ATTEMPT`, `G2_ELIGIBILITY_RECOVERY` and `G2_ELIGIBILITY_OUTPUT` to the clone, original attempt, completed recovery and fresh report directory. Build with `jwst-nb` and execute with the pinned notebook environment on the CPU partition; this stage reads receipt metadata and hashes only. The report checks prospective enrollment, healthy realization, full horizons, causal export, recovery completion and native state consistency. It also exercises the unchanged factorial admission contract, recording its refusals for unsupported healthy enrollment. This eligibility check alone never admits calibration. Later separation, healthy recovery admission and the separately frozen pilot support completed development fitting; original full-evaluation admission, driver freshness and mission acceptance remain separate recorded outcomes.

Use `notebooks/g2_state_consistency_diagnosis.py` for CUDA replay of retained state metrics. Set `G2_STATE_REPO`, `G2_STATE_ATTEMPT` and `G2_STATE_OUTPUT`, then build and execute under a measured short Slurm allocation. The notebook preserves the original `G2_NATIVE_SAFETY_ROUNDOFF_ULPS` value from the safety receipt, records every failing row, and compares double-precision reconstruction with recorded-range subtraction and single-precision CUDA standoff arithmetic. It diagnoses numerical consistency without changing a safety gate or proving physical dynamics.

Use `notebooks/g2_healthy_recovery_admission.py` with `G2_HEALTHY_REPO`, `G2_HEALTHY_ATTEMPT`, `G2_HEALTHY_RECOVERY`, `G2_HEALTHY_OUTPUT` and `G2_HEALTHY_PRIOR_ADMISSION` to verify a recovered independent healthy family. The prior-admission input names retained factorial reports for regression checking. This CPU-only metadata/hash notebook exercises `observation_evidence.py --recovery`: admission requires prospective validation enrollment, disabled interventions, exact healthy realization, complete horizons, unchanged causal checks, original source identity, the recovery proof manifest, completed continuation accounting, a fully executed continuation notebook and the complete native-file checksum census. It preserves the original scheduler outcome and driver telemetry exceptions. The original native state-consistency gate remains required. A refused export retains its admission report and emits no observation receipt. Healthy admission uses `healthy_trajectory_verified`; it never sets `full_flight_verified` or `calibration_admitted`. The observability scorer checks the healthy gates before its existing independent evaluation-lineage and detector protocol requirements. Factorial exports retain their original contract.

Use `notebooks/g2_standoff_reconciliation.py` with `G2_STATE_REPO`, `G2_STATE_ATTEMPT` and `G2_STATE_OUTPUT` under a short measured CUDA allocation to supplement an original numerical safety audit. The original audit source remains available for exact reproduction. `reconciled_native_safety.py` recomputes every state and safety predicate; only the standoff bound changes. The bound sums the measured discrepancy of the independently checked range, mission-scalar conversion error and subtraction rounding, with a double-precision arithmetic guard. It does not raise the range tolerance or change scientific thresholds. The replay requires every non-state result to remain equal to the original receipt.

Finalize the replay's executed notebook, scheduler accounting and checksum manifest before supplying its root through `G2_HEALTHY_STATE_REVIEW` or `observation_evidence.py --state-review` together with `--recovery`. `state_reconciliation_admission.py` verifies original/native identity, supported implementation hashes, unchanged non-state results, completed scheduler steps and executed notebook proof. Omit the supplement to retain the original failed verdict. A verified healthy trajectory is eligible for observation export, not automatically admitted for detector fitting or full-mission acceptance. See [G2-18 Handover Reconciliation](docs/g2_18_handover_delta.md) for the distinct PR166 runtime refresh and PR142 label-contract work.

Use `notebooks/g2_detector_protocol.py` to freeze the G2-18 development radiation reference before fitting. Set `G2_PROTOCOL_REPO`, `G2_PROTOCOL_INPUTS` (JSON lists named `calibration` and `evaluation`), `G2_PROTOCOL_OUTPUT` (new directory), and `G2_PROTOCOL_ALIGNMENT`. The CPU metadata/hash pass checks bound exports, causal ancestry and exact image-hash overlap without decoding buffers or computing scores. `G2_PROTOCOL_CHANNEL` defaults to `radiation_count_rate_proxy`; `G2_PROTOCOL_TAIL_PROBABILITY` defaults to `0.01`, a predeclared empirical development quantile, not an operational false-alert guarantee. Require the entire exported history to be valid; otherwise abstain. Freeze source hashes and the complete input receipt census. The scorer refuses changed implementations or inputs before CUDA initialization. Changing the protocol requires a new freeze and invalidates downstream threshold identity.

Keep train-assigned factorial evidence as development evidence, including incomplete-condition refusals. Shared paired roles and overlapping windows are not independent samples. Report per-decision healthy exceedances and abstentions separately; do not present them as event false alerts per mission-hour. Untouched test families, exposure-based uncertainty and operational false-alert acceptance remain separate G2-21/G2-26 work. The protocol freeze contains no fitted threshold. The additive [pilot measurement](docs/g2_18_observable_measurements.md) retains its later healthy threshold and detector-conditioned event analysis; it implements no rendered-damage detector.

Use `current_factorial_probe.py --activity` to measure factorial controls with continuous native-PID NVML sampling and callback coverage. `G2_NATIVE_TASK_THREADS` defaults to `1` and is verified against native task-pool settings; the CPU grant is sourced from the supplied recent guarded measurement. `GPU_PREFLIGHT_PROBE_ITEMS` retains its bounded-measurement default and may extend to the original horizon only while the measured estimate remains below the long-run threshold. Each arm must supply its own complete post-warmup sampling interval. The adapter preserves control decisions, imagery and enrollment, and retains partial traces on failure. Missing process memory and stale activity stay explicit.

Pass repeated `--bottleneck-attempt` paths to event or full-flight preparation for a same-condition task-pool ladder. `factorial_activity_admission.py` verifies distinct scheduler jobs and effective settings, exact native file inventories, executed notebooks, control/safety checks, matched source/fidelity and complete NVML coverage. Only a flat ladder whose selected point is best and whose measured VRAM allows one native owner can request the installed helper's memory-capacity exception. This is not a bandwidth claim. Source, memory, activity and scientific gates remain mandatory; submission rechecks the ladder. Unqualified or incomplete measurements never authorize a full flight, and completed event prefixes without physical checkpoints cannot resume simulation state.

Keep the original preflight telemetry immutable; write attributed native-PID telemetry to `factorial-preflight-probe.json`. Retained ladder measurements may precede audit-only commits when their measured commit is an ancestor and the complete native source inventory and harness still match byte for byte. Receipts record both measured and audit commits; additions, removals or changes in native source require fresh measurements.

Use `notebooks/g2_fresh_full_preparation.py` to confirm a fresh onset probe against the qualified operating point before preparing the complete trajectory. Set `G2_FULL_PREP_REPO`, `G2_FULL_PREP_ROOT`, `G2_FULL_PREP_ONSET`, `G2_FULL_PREP_LADDER` and `G2_FULL_PREP_COHORT` to the source checkout, new proof directory, fresh probe, qualified ladder receipt and enrolled cohort. This scheduled CPU metadata audit verifies native inventories, effective threads, activity, scheduler success and matched settings; only the prefix length and onset-audit requirement may differ. Refuse preparation if fresh memory or per-decision time exceeds the selected sizing. Retain the executed preparation notebook and its receipt beside the unsubmitted full-run plan; submission repeats the production checks.

Recovery control audits resolve episode paths from the checksum-bound temporal receipt. Recovery safety retains the original audit beside the supported operand-propagated standoff audit and requires every non-state finding to agree; numerical reconciliation does not establish continuous safety.

Use `notebooks/g2_factorial_recovery_close.py` only when every scientific cell completed before an explicit retained process-monitor cleanup failure. Set `G2_RECOVERY_REPO`, `G2_RECOVERY_ROOT` and `G2_RECOVERY_PREVIOUS` to the personal clone, recovery root and failed notebook stem. This metadata-only CPU notebook checks native hashes, source identity and prior outputs; it preserves the failed GPU notebook and writes a separate receipt with activity qualification false. It never substitutes measurements or establishes full-mission acceptance.

### Process Monitor Field Verification

The [NVML policy guide](docs/g2_nvml_freshness.md#independent-limits) separates prospective collector-gap, driver-age and retry-budget controls while preserving existing defaults. Probe preparation freezes those values in its environment and sizing; collection verifies that binding, and receipt validation refuses conflicting overrides. `notebooks/g2_nvml_policy_replay.py` compares original native query histories and independent diagnostic settings without retroactive admission. The production sampler change requires fresh native evidence before old sizing or source-compatibility proofs can support a full launch.

Use `notebooks/g2_nvml_policy_sensitivity.py` for an exploratory [driver-age comparison](docs/g2_nvml_freshness.md#policy-sensitivity) across a complete declared retained-run manifest. Its CSVs show affected queries, stale intervals, repeated timestamp plateaus, utilization summaries and matching operating-point ranks while preserving original collection and retry histories. The report freezes no threshold and grants no admission.

Use the [prospective verification contract](docs/g2_nvml_freshness.md#prospective-verification) to bind a candidate monitoring policy to separate normal and real collector-failure attempts. The candidate verifier records actual age-boundary observations, conflicting-override refusals and timed fault cleanup. It preserves failed activity verdicts and grants no ladder or full-trajectory admission. The collector diagnostic validates live process ownership before signalling and retains cleanup events. It calls the named libc pidfd functions because the pinned notebook Python omits their optional Python wrappers. A retained signal-zero self-check runs before native launch and refuses unsupported runtimes; real collector suspension and cleanup still require scheduled verification.

The [independent collector](docs/g2_nvml_freshness.md#independent-collection) schedules NVML queries separately from process-monitor output and records both stream counts. Its prospective normal and collector-failure notebooks retain actual process suspensions, driver responses and owner refusals. Keep one-second sampling and source-bound policy settings; changing operational tolerance never changes the original failed receipt or the causal sensor-time budget.

The process collector separates the unchanged activity coverage budget from `G2_NATIVE_PMON_STALL_S`, whose default is `18.45230811` seconds, ten times the longest confirmed interval in healthy sizing job `12524`. Output gaps and resumptions are flushed to `stream-events.jsonl` and bound through the stream and sampler receipts. Resumed collection does not waive missing or stale measurements. The collector never restarts automatically. Both factorial and timed native callbacks check sampler health at entry and exit and retain the first failed boundary in `owner-failure.jsonl`; capture stops at that boundary while keeping partial evidence. Source for the default is the retained measurement's `process-activity/samples.jsonl`, named in the verification sizing record.

Separate-arm preparation requires source compatibility backed by `G2_SEPARATE_SAMPLER_NORMAL` and `G2_SEPARATE_SAMPLER_FAULT`, naming completed native verification attempts. The compatibility audit checks bound source bytes, scheduler completion, executed notebooks, normal native inventory and fault receipts. The measured adapter path reconstructs the exact readiness, timing and arm-selection transformations, verifies warm-up and phase evidence, and compares scientific runtime dependencies. A retained fault proof can support the unchanged base sampler path while explicitly leaving the newer timing wrapper's fault cleanup unverified. Changed scientific work, counter decoding, capture completion or unmeasured instrumentation remains refused. These proofs permit fresh sizing and capture preparation, not recovery of missing measurements in an older trajectory or automatic cross-job pairing.

Use `src/experiments/prepare_sampler_intervention.py --attempt <fresh-separate-arm-probe>` before submission to attach the real collector diagnostic. It pauses only the collector identified by that attempt, first across the coverage window and then across the liveness window. `G2_SAMPLER_TEST_POLL_S`, `G2_SAMPLER_TEST_DECISIONS` and `G2_SAMPLER_TEST_PAUSE_FACTOR` default to `0.2`, `5` and `2`; they control observation cadence, callback separation and pause duration, not production acceptance. The executed notebook requires recovery after the first pause, an interrupted callback after the persistent stall, preserved partial evidence and no completed-arm claim. A successful diagnostic job means the expected native refusal was verified, not that the interrupted trajectory qualified. The normal bounded capture and fault diagnostic retain separate notebooks and receipts.

The native process sampler splits only the fixed columns before the terminal `command` field. Whitespace in a real process command no longer changes the row width; missing columns and unsupported headers still fail explicitly. `notebooks/g2_sampler_fields.py` replays original monitor bytes, checks that accepted samples remain identical, then exercises live collection around a full-resolution retained-image CUDA reduction. Set `G2_SAMPLER_REPO`, `G2_SAMPLER_OUTPUT`, `G2_SAMPLER_RETAINED` and `G2_SAMPLER_IMAGE`; `G2_SAMPLER_VERIFY_CYCLES` defaults to five confirmed samples and `G2_SAMPLER_STALL_FACTOR` defaults to ten times the longest retained interval. Run with a whitespace-bearing kernel executable name to verify the actual driver path. This diagnostic preserves earlier failed telemetry and does not qualify a long trajectory.

Use `notebooks/g2_factorial_ladder.py` to compare completed factorial probes. Set `G2_LADDER_REPO`, `G2_LADDER_POINTS` and `G2_LADDER_OUTPUT`; the points file binds each attempt, scheduler job and thread count. This CPU metadata-only assessment rechecks the retained native hashes and the existing scientific, activity, memory and flatness gates before recording an operating point. It preserves an ineligible verdict and does not authorize a full flight by itself.

Use `notebooks/g2_driver_timestamp_diagnosis.py` with `G2_TIMESTAMP_ADMISSION` and a new `G2_TIMESTAMP_OUTPUT` to investigate rejected driver readings from a completed ladder. The scheduled CPU metadata audit uses only standard-library JSON, hashing and CSV operations. It binds original streams, compares adjacent timestamps, query duration, polling gaps and host clock continuity, and exports exact rejected-reading diagnostics. It preserves the original admission and does not infer an internal driver cause or substitute counters from other processes.

Use `notebooks/g2_nvml_api_comparison.py` and `sbatch/nvml_api_comparison.sbatch` for a bounded same-process comparison of the installed legacy and versioned NVML process-utilization APIs. Set `G2_API_REPO`, `G2_API_NATIVE`, `G2_API_OUTPUT`, `G2_API_NOTEBOOK`, `G2_API_NATIVE_DONE`, `G2_API_HEADER` and `G2_API_ABI` alongside the normal operating-profile environment. Compile `src/experiments/nvml_api_abi.c` against the installed header and retain its JSON layout report; collection refuses mismatched Python layouts. `G2_API_SAMPLE_S` defaults to one second and buffer retries use the existing `G2_NVML_BUFFER_RETRIES` default. Both APIs use the same zero cursor, alternate query order and retain every returned process record and status. This diagnostic leaves production telemetry unchanged and does not qualify a full trajectory.

Use `notebooks/g2_nvml_fresh_read.py` with the same observer launcher and a `G2_FRESH_CONFIG` JSON record to measure fresh-read recovery after a stale timestamp. The record sources `cadence_s`, `retry_interval_s` and `age_limit_s` from retained measurements and binds those sources by checksum. Every initial and follow-up query survives in `cycles.jsonl`; only a genuinely available driver response within the prior fresh-query gap budget counts as diagnostic recovery. The report includes unrecovered events and candidate coverage gaps without changing production admission or qualifying a long run.

Production sampling retains every raw query in `nvml-attempts.jsonl`, each bounded selection in `nvml-cycles.jsonl`, and the final actual response in `nvml.jsonl`. The receipt binds both attempt files and the retry implementation. `G2_NVML_RETRY_INTERVAL_S` defaults to `0.198615` seconds, derived from the minimum positive timestamp advance in the paired-API measurement and exercised by the [fresh-read diagnostic](notebooks/g2_nvml_fresh_read.py). Retries apply only to stale positive ages and must fit the unchanged coverage budget. Driver errors, missing processes, future timestamps, late responses and unresolved phase-boundary attempts remain explicit refusals. Partial attempt files survive sampler failures. Fresh production qualification is required; historical failures remain unchanged.

Use `notebooks/g2_nvml_retry_qualification.py` after a fresh ladder assessment. Set `G2_RETRY_REPO`, `G2_RETRY_ADMISSION` and `G2_RETRY_OUTPUT` to the personal clone, admission receipt and new output directory. The scheduled CPU metadata audit independently verifies every attempt and selection, reports recovered and unavailable cycles separately, and preserves the original ladder verdict. Retry diagnostics use stderr so a long-running sampler cannot fill its startup stdout pipe.

Use `notebooks/g2_private_path_evidence.py` to reproduce the installed CI private-path gate on actual before/after revisions. Provide `G2_GATE_REPO`, `G2_PRIVATE_GATE`, `G2_GATE_OUTPUT`, `G2_GATE_BASE`, `G2_GATE_BEFORE`, `G2_GATE_AFTER` and `G2_GATE_SHA256`; execute in full mode on the CPU partition because this audit reads source blobs and metadata only. The notebook retains the exact refusal and corrected result without substituting for the forge CI status.

Current-source factorial probes honor `G2_CONTROL_REQUIRE_ONSET` with default `0`. Set it to `1` for a prefix sized from the enrolled intervention boundary; the native control audit then requires real onset coverage before the result can support full-flight preparation. Keep the measured task-thread operating point and original acquisition fidelity.

## Separate Arm Capture

Use `src/experiments/separate_arm_probe.py` to prepare a bounded native capture for one enrolled role. Its `--role` selects an existing protocol arm; the generated harness requires `G2_NATIVE_ARM` and writes `arm-result.json`, never a paired `result.json`. Keep original seeds, resolution, event horizon and capture settings. The ordinary paired harness remains unchanged. A completed arm records mission success separately from capture completion. Single-arm capture does not grant paired validation or long-run admission; obtain fresh arm-specific timing before sizing a complete arm, particularly for later hover phases.

Use `notebooks/g2_retained_arm_audit.py` with `G2_ARM_AUDIT_REPO`, `G2_ARM_AUDIT_NATIVE` and a new `G2_ARM_AUDIT_OUTPUT` to inventory an interrupted run in a scheduled CPU metadata job. `G2_ARM_AUDIT_HEARTBEAT_S` defaults to `30`. The inventory includes the partial counterpart and reads all original files without modification. It establishes current surviving bytes, not historical integrity before the interruption. Completed callback and control records identify candidates for independent validation; they do not override failed scheduler accounting, unavailable process telemetry or unsuccessful mission outcomes. Mid-arm simulator resume remains unimplemented; independent validation and pairing are described below.

The initial separate-arm native proof completed with its own arm receipt and sampler cleanup, while retaining no paired result. The retained-arm binding audit in `src/experiments/retained_arm_bindings.py` verifies producer-written image and camera-event references against the immutable inventory. It preserves extra captures whose following decision was interrupted. Neither audit grants mission success or waives the original sampler failure.

## Independent Arm Validation

Use `notebooks/g2_independent_arm_validation.py` with `G2_ARM_VALIDATION_REPO`, `G2_ARM_VALIDATION_ATTEMPT`, `G2_ARM_VALIDATION_INVENTORY`, `G2_ARM_VALIDATION_SOURCE_MANIFEST` and a new `G2_ARM_VALIDATION_OUTPUT`. The scheduled GPU notebook invokes the original causal-delivery and inference-guard audits per arm, audits the recorded radiation realization, applies operand-propagated sampled-state checks, verifies native driver freshness and cleanup, and rechecks the retained inventory. It never fabricates a paired native result. Mission success and continuous safety remain separate claims.

Set optional `G2_ARM_VALIDATION_ROLES` to a JSON list of unique enrolled roles when validating a separately captured arm. The default validates every enrolled role. The notebook records the explicit selection against the admission digest and preserves strict rejection of an incomplete pair.

The explicit CPU subset, `notebooks/g2_independent_arm_metadata.py`, reads hashes and timing journals without image decoding or array calculations. It records CUDA controls and state checks as pending and cannot grant acceptance. `src/experiments/independent_arm_pair.py` requires all enrolled roles, identical scientific/source identity, complete horizons and every independent check before writing `pair_ready=true`. Receipt dependencies and native bytes are reverified. A source change between an old paired capture and a new separate-arm capture is refused until independently established compatibility exists; no implicit source waiver is applied.

Use `notebooks/g2_independent_pair_recheck.py` with `G2_PAIR_REPO`, `G2_PAIR_VALIDATION`, a new `G2_PAIR_OUTPUT` and `G2_PAIR_SOURCE_SHA` to recheck existing receipts in a CPU metadata job. It exercises retained-output protection before repeating dependency and inventory verification; a refusal must leave the retained destination absent.

## Scoped Arm Recovery

Use `notebooks/g2_retained_pair_comparison.py` for a new complete arm paired with an already accepted scoped recovery. Set `G2_PAIR_REPO`, `G2_PAIR_RECOVERED`, `G2_PAIR_COUNTERPART`, `G2_PAIR_RECOVERY_PROOF`, `G2_PAIR_SOURCE_MANIFEST` and a new `G2_PAIR_OUTPUT`. The CPU notebook verifies the executed proof notebooks, source manifests and native inventories, replays the original archived recovery verifier under its recorded environment, and requires exact current source compatibility. It retains the original strict rejection and exports every producer episode-summary field in a bound comparison CSV. Original scheduler, sampler and mission failures remain explicit; monitoring-policy changes are never applied retroactively.

The archived pairing helper has separate validation-time and recovery-time versions. Verify the original bytes against the validation job's recorded Git commit and manifest, then bind the later bytes to the recovery's hashed input-check receipt. Every other archived dependency remains exact; the original manifests are preserved.

Use `notebooks/g2_scoped_arm_recovery.py` with `G2_RECOVERY_REPO`, `G2_RECOVERY_VALIDATION` and a new `G2_RECOVERY_OUTPUT` to assess completed captured arms after a scheduler interruption. Recovery requires complete scientific checks, complete callback records, fresh arm-window activity, process-memory coverage and monitoring that continued into a later interrupted arm. Preserve the original timeout and sampler failure; recovery cannot establish mission success, paired readiness or long-run admission.

Separate-arm probes now retain `run/arm-measurement/receipt.json` with causal delivery, inference guard, CUDA control/state checks, native activity and effective-thread readback. Only qualified measurements can support a subsequent full-arm launch.

Use `notebooks/g2_separate_arm_prepare.py` with `G2_SEPARATE_REPO`, `G2_SEPARATE_ATTEMPTS` (the measured attempt list), `G2_SEPARATE_RETAINED` and a new `G2_SEPARATE_OUTPUT` after every measurement completes. Source compatibility permits only supported exact transformations with bound native proof and unchanged scientific dependencies. The full launcher verifies matched thread settings, complete sampler coverage, CUDA scientific checks, memory headroom and the installed preflight. `G2_FULL_PHASE_QUANTILE` defaults to `0.95`; the scheduler estimate applies the slower retained phase quantile or fresh prefix cost to every declared decision, with `G2_OPERATING_WALL_HEADROOM` default `0.50`. The declared horizon, image fidelity and original partial captures remain unchanged. Preparation submits nothing; a completed capture still needs independent terminal-job validation and cross-job pairing.

Set `G2_SEPARATE_MONITORING_CLOSURE` to the completed eligible monitoring-closure receipt and retain every measured point in `G2_SEPARATE_ATTEMPTS`. Set `G2_SEPARATE_SAMPLER_NORMAL` and `G2_SEPARATE_SAMPLER_FAULT` to its selected normal and verified collector-failure attempts. `G2_SEPARATE_COMPATIBILITY_ORIGINAL` optionally selects the original paired source for the exact compatibility comparison; it defaults to `G2_SEPARATE_RETAINED`, which separately supplies conservative phase costs. Monitoring policy, sampler environment, native sources, executed notebooks and actual fault evidence are reverified before preparation. Prior captures retain their original qualification and policy.

The generated full attempt has both launch and probe identities, a dedicated capture notebook, a monitoring binding and a storage estimate. `G2_FULL_STORAGE_HEADROOM` defaults to `0.50` above the larger measured bytes per decision from the selected probe and retained arm. The launch check compares required storage against current free capacity without reserving it. Run `full_flight_launch.py check --attempt <attempt>` with the pinned notebook interpreter to recheck evidence, policy, compatibility, the complete ladder, the installed preflight and scheduler plan without submitting. Its existing `submit` command uses the same checks and bounded watcher; the missing arm is captured in full, while terminal scientific validation and pairing remain separate.

The preparation notebook invokes the standalone launch command so notebook-only import paths cannot hide a submission defect. Every retained phase event used for the scheduler estimate is bound and rehashed before launch. Capture-only watcher proof checks the complete enrolled arm, executed notebook, native receipt and sampler cleanup; it reports capture execution separately and leaves terminal scientific validation and pairing pending.

Full preparation builds `notebooks/g2_separate_arm_capture.py` directly and binds both its source and `src/experiments/separate_arm_capture.py` in the launch identity. Probe notebooks are never copied into full captures. Moving execution into the preparation checkout requires unchanged generation sources and native environment configuration, bound in `configuration/runtime-bindings.json` and rechecked before native startup. The dedicated notebook verifies measured allocation and sources, runs without a probe-step override, and records complete horizon and sampler cleanup separately from terminal scientific acceptance. A failed capture receipt preserves each failed check; it does not grant paired, mission or monitoring qualification. Native phase and counter evidence stays available for terminal validation without invoking prefix-only probe audits during the full capture.

Runtime relocation also materializes byte-identical measured Group 3 and Factory exports inside the operating checkout's private runtime directory. `configuration/runtime-localization.json` binds the original and local inventories; preparation and submission repeat the native private-runtime and private-factory checks. Foreign checkout paths, symlinks, extra files and altered provenance remain refusals. The original measured harness and native source pins stay unchanged.

Top-level launch identities name the active localized runtime. The hashed localization and runtime-binding receipts retain original export provenance separately, so a native source selector sees one active implementation while both copies remain verifiable.

Use `notebooks/g2_runtime_probe_recovery.py` with `G2_RUNTIME_RECOVERY_REPO`, `G2_RUNTIME_RECOVERY_ATTEMPT` and a fresh `G2_RUNTIME_RECOVERY_OUTPUT` to recover validation after a completed native prefix encounters ambiguous source metadata. Set `G2_RUNTIME_RECOVERY_ACCOUNTING` to a JSON reference containing the `path` and `sha256` of terminal `sacct --parsable2 --format=JobID,State,Elapsed,ExitCode` output collected on the host for the original job; the native container does not include scheduler clients. Its separate identity projection must equal the exact bound export relocation and may change no unrelated dependency. The GPU notebook repeats every warm-up, delivery, control, sampled-state and monitoring check against original captures, verifies original files before and after, and preserves the failed scheduler outcome. Recovery does not rerender, qualify a new ladder point or grant full-mission acceptance.

Use `src/experiments/runtime_localization_probe.py prepare --prior <selected-normal-attempt>` with the pinned notebook interpreter and `G2_RUNTIME_LOCALIZATION_FULL_ATTEMPT` set to the retained full preparation when verifying a relocated launch. It prepares a fresh enrolled prefix using the exact selected notebook, monitoring policy and measured worker setting. Its storage guard repeats private admission before the real container starts. The prefix length and scheduler estimate come from the completed selected measurement; full fidelity and the complete mission setting remain unchanged. This bounded verification grants no full-trajectory acceptance and submits nothing automatically.

The compatibility replay reads the retained container SDK capture source from the installed host copy when its container path is absent. `G2_COMPATIBILITY_SDK_ROOT` defaults to `/data/shared/env/isaac-sim`; the mapped file must match the original retained hash exactly. Both paths and the checksum remain in the receipt. This metadata mapping changes no runtime source or evidence path.

Use `notebooks/g2_full_preparation_verification.py` for scheduled CPU metadata verification. Set `G2_PREPARATION_REPO`, `G2_PREPARATION_INPUT`, `G2_PREPARATION_OUTPUT` and `G2_PREPARATION_NOTEBOOK`; the input JSON names `original`, `normal`, `fault`, `full` and `points` from real retained attempts. The proof builds the production template, exercises exact source compatibility, checks actual incomplete-horizon and sampler-failure refusals, and preserves failed-ladder admission. It opens no image buffers or numerical arrays. Its success proves these preparation paths; successful full execution still requires a qualifying native trajectory.

Use `notebooks/g2_complete_arm_validation.py` after a complete separate capture reaches a terminal scheduler state. Set `G2_COMPLETE_REPO`, `G2_COMPLETE_ATTEMPT`, `G2_COMPLETE_RECOVERED` (the original independently validated challenge receipt) and a new `G2_COMPLETE_OUTPUT`. This GPU verification retains an inventory, scientific audit, telemetry and explicit recovered-pair result. `notebooks/g2_recovered_pair_check.py` provides a metadata-only recheck of existing receipts through `G2_PAIR_REPO`, `G2_PAIR_RECOVERED`, `G2_PAIR_COUNTERPART` and `G2_PAIR_OUTPUT`. Recovery never substitutes for a missing complete counterpart; the original strict rejection is retained beside the scoped pairing result.

Use `notebooks/g2_retained_pair_diagnostic.py` when the complete counterpart retains a monitoring rejection. Set the same `G2_PAIR_REPO`, `G2_PAIR_RECOVERED`, `G2_PAIR_COUNTERPART`, `G2_PAIR_RECOVERY_PROOF`, `G2_PAIR_SOURCE_MANIFEST` and a fresh `G2_PAIR_OUTPUT` as the retained comparison, then execute the built notebook in full mode on the CPU partition. This diagnostic verifies existing proof notebooks, accounting and source bindings, requires the unchanged production pairing gate to refuse the actual failed receipt, and compares every existing episode-summary field against its bound native inventory. It reads metadata and hashes only. The receipt retains failed readings, coverage gaps, original policies and all validation checks with `pair_ready=false`; no image or tensor work is repeated. The accepted comparison pipeline remains unchanged. A factorial role named `healthy_control` is its lighting arm, distinct from the healthy-only factorial case and the independent calibration family.

Set `G2_API_COMPARISON=buffers` for a matched count-then-fetch versus persistent-buffer diagnostic; the default `apis` retains the legacy/versioned comparison. Persistent capacity comes from the real driver response and grows only on insufficient-size returns. Each call records its capacity, returned count and status; errors never expose old buffer contents. Both modes keep the zero cursor and unchanged age bound. A passing short comparison is not proof of long-run timestamp reliability.

Native timing and factorial harnesses record viewport readiness in each arm’s `warmup/events.jsonl` and `warmup/receipt.json`. `G2_NATIVE_WARMUP_FRAMES` defaults to `3` notifications and cannot reduce the imported native requirement; the initial subscription notification never counts as a newly delivered frame. `G2_NATIVE_WARMUP_STALL_S` defaults to the native `600` seconds, applied since the last delivered frame. `G2_NATIVE_WARMUP_HEARTBEAT_S` defaults to `5` seconds. Heartbeats report blocked application updates and latch a no-frame stall; any observer failure is checked before physics resumes. Heartbeats do not extend the stall window. Cold-cache probes may set a larger stall window only from retained native startup measurements, with the derivation recorded beside the attempt. The original physics-pause and exact state checks remain active. Cache inventories read the installed `/rtx/shaderDb/driverShaderCachePath` setting and refuse unresolved or nonabsolute paths; cache metadata does not establish frame readiness.

Separate-arm measurement verifies readiness against the immutable attempt inventory and bound native frame requirement before accepting a new instrumented run. Verification binds the job, native PID, source and event hashes; checks frame counts, event order, stall limits and readiness before capture; and rejects failed listeners, late frames or incomplete receipts. Historical harnesses without the warm-up instrument remain explicitly unrecorded rather than acquiring a retrospective readiness claim. Older instrumented receipts retain a cache-location limitation when they did not record the actual driver shader-cache setting. This supports G2-18 capture integrity; timestamp qualification and complete trajectories remain separate gates.

Set `G2_FACTORIAL_STAGE_TIMING=1` during factorial harness preparation to retain nested host capture, renderer-wait, persistence and observation intervals while preserving the original controls and process-sampler checks. The default `0` leaves this diagnostic disabled. Each timing binding retains its source hash. These intervals include waits and are not measurements of GPU occupancy; they never replace unavailable NVML counters. Native verification of this optional diagnostic is required before interpreting its output.

Use `src/experiments/factorial_stage_audit.py --attempt <attempt> --output <new-output>` after an instrumented separate-arm capture completes. The metadata audit binds the retained native source, factorial decisions, nested timing spans and production sampler evidence. Its CSV records classify query-time host context, preserving ambiguous boundaries and stale driver timestamps. Exclusive host durations partition the callback interval; they do not establish GPU occupancy or waive full-trajectory admission.

Set `G2_TIMELINE_CYCLES` above its default `0` with `G2_NATIVE_TIMELINE=1` and the factorial timing harness to retain complete native cycles from `G2_TIMELINE_STEP` through the following closing boundary. The default preserves the original single-callback trace. The separate loop trace records controller, physics, telemetry, persistence and checkpoint calls without additional device synchronization. The selected prefix must include its closing callback. Incomplete windows retain an interrupted receipt.

Use `src/experiments/native_cycle_gpu_audit.py --attempt <attempt> --output <new-output>` to bind selected callback and loop markers to the native PID, GPU UUID and profiler clock. CUDA execution records and Vulkan GPU workload intervals remain separate from CPU API spans. The audit retains diagnostic warnings and clock uncertainty; missing GPU events cannot establish inactivity when collection is incomplete. Profiled separate-arm measurements explicitly refuse operating-point qualification even when their scientific checks pass.

NVML receipts report `collector_coverage` and `driver_freshness` separately, with their explicit gap and age limits. Both retain the existing cadence-derived policy, and their conjunction must equal the unchanged aggregate and per-phase admission. Retry deadlines and unresolved boundary attempts belong to collection coverage; driver validity uses the original response before a collector override. The [freshness contract](docs/g2_nvml_freshness.md) distinguishes our project policy from the documented driver sampling behavior.

Use `notebooks/g2_nvml_verdict_replay.py` with `G2_NVML_REPLAY_REPO`, `G2_NVML_REPLAY_INPUTS`, `G2_NVML_REPLAY_INPUTS_SHA256` and a new `G2_NVML_REPLAY_OUTPUT`. `G2_NVML_REPLAY_RUN_MODE` defaults to `full`. The scheduled CPU metadata-only audit verifies each retained result with its original source, then checks classification parity with the new helper. It changes no historical receipt or qualification and does not replace a fresh unprofiled native confirmation.

The [independent collection contract](docs/g2_nvml_freshness.md#independent-collection) separates scheduled NVML queries from process-monitor output while preserving the sampling cadence. Normal and real collector-failure proofs qualify only their prospective monitoring policy. The terminal proof preserves original failures and prepares a delivery request; the [task acceptance status](docs/g2_18_temporal_dataset.md#status) separates G2-16 guards and G2-18 temporal pilots from observable-time measurements, full trajectories and administrative retention.

## Group 2 v2 10K dataset evidence

[Generation and recovery report](evidence/group1_v2_10k_20261006/README.md): 10,000 verified frames; schema PASS; nominal FAIL on 193 frames. Crystal independently opened four sampled RT/PT pairs with their metadata and checkpoints. A shared working evidence package is linked in the report; independent access confirmation for that package and formal records intake remain pending.

[Group 2 v2 10K operating record](docs/group1_v2_10k_operations.md): measurement scope, recovery history, finalization and read-only inspection commands.

## Scene v2 package preparation

The [v2 candidate review dossier](releases/scene_v2_candidate/README.md) records the available dataset, report hashes, loading example, model compatibility limits and remaining release work. It preserves the existing candidate and validation outcomes.
