# Group 2: Benchmark, Synthetic Data, and Learned Inspection Project Plan

**Program:** Physical Artificial Intelligence (AI) for Autonomous Spacecraft Simulation and Inspection.  
**Plan date:** September 12, 2026. **Final release:** December 10, 2026.  
**Delivery owner:** Crystal Huang. **Scope:** Group 2, including the data and trained perception interfaces consumed by Group 3.  
**Baseline:** The attached kickoff plan, expanded without retiring or renumbering its Group 2 tasks. Original titles appear verbatim below. New tasks are G2-15 through G2-28. Dates below replace the original remaining-work dates. Historical completed evidence remains valid when it satisfies the specified contract.

## 1. What this group must produce

Physical artificial intelligence (AI) uses learned models in a simulated physical environment. Group 2 turns the digital twin into a reproducible scientific benchmark: physically interpretable observations, independently evaluable labels, trained inspection models, confidence estimates, and measurements of where those models succeed or fail. Group 3 uses these learned outputs to decide where the inspector should look or fly next. The final result must allow another research team to regenerate the data, retrain the baselines, substitute a different telescope, and reproduce the reported evaluation.

A useful inspection result says which component may have an issue, what observations support that conclusion, how uncertain it is, what additional observation would resolve the uncertainty, and whether the inspector should request a revisit or abort. A rendered fly-around, generated image count, scripted impact report, or animation does not establish learned inspection performance.

The mandatory research tracks are:

1. **Scene understanding:** learn component segmentation, object detection, and geometry-related visual features from images. Establish a from-scratch baseline and a pretrained fine-tuned baseline.
2. **Damage and health diagnosis:** learn visual anomaly detection and time-dependent diagnosis from available inspector, environment, and optional target telemetry. Compare visual-only, telemetry-only, and fused models.
3. **Operational perception:** deliver timestamped detections, pose or range estimates where supported, calibrated uncertainty, evidence references, and information requests to Group 3. Demonstrate their effect in closed-loop inspection.
4. **Benchmark validity:** measure generalization to unseen episodes, damage realizations, environments, rendering conditions, and the Roman telescope morphology. Keep training, tuning, and final evaluation independent.
5. **Reproducibility:** publish dataset and model versions, licenses, manifests, configurations, run records, evaluation code, and clean-environment reproduction evidence.

The benchmark covers simulated non-contact inspection and decisions relevant to mission rehearsal. It does not establish flight certification, telescope repair capability, or validated capture and repositioning dynamics. Those claims would require additional physical models and mission evidence. The Nancy Grace Roman Space Telescope track tests transfer to a second telescope asset. The National Aeronautics and Space Administration (NASA) lists Roman’s August 30, 2026 launch event as occurred; the available simulated asset still has to be assessed independently for geometric and material fidelity. [NASA Roman launch record](https://plus.nasa.gov/scheduled-video/nancy-grace-roman-space-telescope-launch/)

## 2. Starting position and the recovery obligation

The August 31 status review found substantial Group 2 script development but no accepted shared dataset; a broken Slurm launcher; competing generator implementations; no rejecting schema validator; no end-to-end notebook; and a failed older sensor report with zero valid red-green-blue images and a placeholder-like 999 metre depth error. These findings are historical evidence, not a new September 12 audit.

The user reports that Group 2 remains disorganized. The attached `GPU_parallelism.md` also describes a later administrator-produced 10,000-frame dataset and validated throughput work. The reported generation used 1024 by 1024 output, so it does not by itself establish the inherited 1080p production floor. Recovery must inventory and reuse its code and qualifying evidence where its manifest, schema, provenance, and validation satisfy this plan, then regenerate required full-resolution acceptance data. It must not recreate a working implementation merely to change its owner, or call a reported administrator artifact a completed Group 2 release without checking the actual package.

By September 18, Crystal must publish an evidence-backed recovery ledger. Each legacy task is marked **accepted**, **in progress**, **blocked**, or **not started**, with artifact hashes and the exact remaining acceptance tests. No status is inferred from script count, screenshots, or claimed progress. Group 1 is accepted as current through weeks 1 to 6 under the user's September 12 update; Group 2 consumes its published releases and records only new integration defects.

### Working lanes and accountability

- **Crystal Huang:** delivery, schema, manifests, split registry, provenance, and release. Supports training data and storage accounting.
- **Arturo M. Gamboa:** one canonical generator, deterministic parallel execution, generation scheduling, and throughput. Supports dataset composition and experiment operations.
- **Chi Chun Siu:** sensor simulation, output validation, temporal alignment, missing-data handling, and uncertainty. Supports the operational perception interface and optional Cosmos study.
- **Chloe Seo:** trained perception models, checkpoint selection, learning curves, and comparative evaluation. Supports anomaly and telemetry models.
- **Yaimara Gonzalez Pineiro:** observable damage taxonomy, labels, event-level evaluation, and diagnosis. Supports Group 1 taxonomy alignment and Roman common classes.
- **Yi-wei Liu:** benchmark design, leakage audit, ablations, statistical analysis, and evidence quality. Supports independent checks of learning results.

A reviewer listed on a task is the scientific counterpart who checks definitions and evidence. Under project decision D-112, a second person is not an additional acceptance prerequisite for the regeneration drill or release; the same delivery owner may execute the objective clean-environment checks. This does not waive repository code-review rules or the requirement for a receiving interface to pass a compatibility test.

### First two weeks: visible recovery deliverables

- **September 14:** Arturo and Crystal inventory active sources, existing run packages, the administrator's 10,000-frame artifact, and available scheduler allocations. Arthur Perotti verifies the live graphics processing unit (GPU) configuration. Publish source and artifact mappings before consolidation.
- **September 16:** one command launches the real generator from a personal clone through Slurm; a schema-invalid sample demonstrably fails; a small integration sample includes every required output. Publish the command, configuration, failure test, and sample manifest.
- **September 18:** G2-15 recovery ledger, G2-01 contract, G2-16 measurement contract, and the first published-scene 10-frame downstream smoke are available. Give Group 3 the schema and a machine-readable sensor sample.
- **September 23:** complete two independent 1,000-frame, full-output fixed-seed runs for G2-02 and the sensor validation report for G2-03. Adopt equivalent existing runs only after checking the full contract.
- **September 25:** publish the minimum 10,000-frame v0.1 dataset, frozen development/final split protocol, ratified proposed metric settings, and measured compute plan. Chloe provides the first real training curve, checkpoint, and validation predictions, even if the performance target is not yet met.

## 3. Measurement and data contract

### 3.1 Ground truth, measured observations, and inferred outputs

Simulator ground truth is the answer key used to generate labels and score results. It includes exact geometry, true state, injected fault identity, material identity, and exact event onset. A simulated sensor produces an imperfect measurement of some of that state. A learned model receives only measurements and permitted mission priors, then predicts the answer.

Every field must carry `source_kind`, units, frame, timestamp convention, validity, uncertainty model, and intended use. Use source categories `measured_public`, `derived_reference`, `simulated_physics`, `synthetic_proxy`, and `learned_prediction`. Record confidence in each physical model separately from the model prediction confidence. An entry marked `measured_public` names its public source and retrieval version. A synthetic proxy identifies the assumptions used to generate it. Unknown data remain unavailable with a validity mask; they are never filled with apparently real telescope telemetry.

Keep three schema namespaces:

- `observations`: only the measurements an inspector could have received at that time, including instrument delays, occlusion, noise, quantization, and dropouts.
- `labels`: training or evaluation answer keys, excluded from deployed inference and controller observations.
- `provenance`: scene and sensor versions, source hashes, renderer, seed hierarchy, asset lineage, and release information. Inputs such as anomaly names, variant paths, scene IDs, and file ordering must not encode the answer to the learner.

The schema retains every kickoff field: red-green-blue images, depth, normals, motion vectors, semantic and instance segmentation, two-dimensional and three-dimensional boxes, camera intrinsics and extrinsics, inspector state, lighting and epoch metadata, material metadata, anomaly masks, task labels, and episode seeds. Availability to a deployed model is specified separately. Exact normals, masks, motion vectors, material identities, and clean poses are normally labels, not onboard observations.

### 3.2 What to measure, how, and when

Sampling settings below are **proposed starting configurations**, frozen after the September pilots. Store physical simulation time and acquisition time separately from wall-clock run time. Group 3 owns the dynamics integration step and must demonstrate its convergence; Group 2 does not turn display frame rate into a physics assumption.

- **Inspection camera:** collect full-resolution images at a proposed baseline 0.2 frames per simulated second, or one image every five seconds, for the core 30-minute evaluation mission. This produces 360 frames per mission before any paired renderer copy. Higher-rate inspection bursts are separate declared sensor/compute tiers enabled only after profiling and a safety-budget review. Store lens calibration, field of view, exposure, gain, rolling/global shutter assumption, motion blur, saturation mask, and acquisition/arrival timestamps. Score component recognition, visible anomaly localization, and how performance changes with projected feature size and glare. Preserve at least 1080p native published imagery under the kickoff floor; model input resizing is recorded as an experiment.
- **Range and depth:** choose a specified rangefinder or depth-sensor model. A ray query supplies clean simulation truth; the observable measurement includes justified range limits, beam geometry, incidence-dependent validity, noise, latency, and dropout. Proposed acquisition is 10 hertz. Report error in metres and normalized error by range; store misses as missing values. A clean depth annotator is not evidence that a flight depth sensor would work on a specular mirror.
- **Inspector inertial data:** proposed 50 to 100 hertz measurements of angular velocity and specific force, with bias, random noise, saturation, and coordinate conventions. An inertial measurement unit does not directly observe exact global position or accumulated change in velocity. Exact simulator state is a label; estimated navigation state carries its estimator covariance and age.
- **Inspector engineering telemetry:** proposed 1 to 10 hertz battery state, available power, thruster commands and actuator response, fuel estimate, temperature, and communication status. Fields require either a validated subsystem model from Group 3 or an explicitly synthetic proxy. Score drift, dropouts, bias, power limitations, and actuator fault diagnosis only within that declared model.
- **Environment observations:** proposed 1 hertz solar sensor measurements, illumination estimate, and radiation-counter proxy, with faster sampling only for a justified event. The true ephemeris-derived sun vector and irradiance are scenario ground truth or permitted mission priors as explicitly declared. Radiation spikes are not automatically evidence of impact damage. Include radiation-only events, damage without a radiation spike, and healthy solar variation.
- **Target telemetry:** optional simulated time series for optical alignment, temperature, electrical power, pointing, or health status, at a proposed 1 hertz with command/telemetry latency. Availability is a mission configuration switch. Public commissioning facts can justify fault classes; they do not supply live James Webb Space Telescope telemetry. Score `telemetry_unavailable` missions separately and keep them mandatory.
- **Events and decisions:** log event onset, first physically observable time, model detection time, alert time, controller response, revisit request, and completion. Report detection delay from first observable time and also from event onset when known. Events outside sensor observability are recorded as unobservable, with their frequency reported.

The pilot tool's existing solar, photometer, range, radiation, and state channels are useful starting implementation references. Its default time warp, clean state, impact counter, and direct anomaly reports are excluded from scientific onboard inputs. Group 3 supplies an unwarped mission-time path and independent physics-validation evidence.

### 3.3 Damage taxonomy and label policy

Start with four distinct families: visible surface/structural changes; alignment or shape changes; inspector navigation/actuation/sensor faults; and target engineering anomalies observable through optional telemetry. Group 1 authors physical variants; Group 2 specifies class definitions, severity ranges, labels, and observability conditions.

Each class needs a physical or synthetic rationale; a component; severity in units; onset and duration; positive and healthy counterfactual scenes; affected sensor channels; minimum visibility criteria; and unknown/confusable cases. Test cracks, tears, missing or displaced components, coating changes, and misalignment only when the asset and sensor resolution actually represent them. A visualized micrometeoroid scar is a synthetic observable example, not a measurement of the real C3 strike. Optical degradation smaller than camera resolution needs another validated modality or an explicit unobservable label.

Use independently sampled anomaly geometry, placement, severity, and appearance. Include healthy specular highlights, seams, shadows, compression artifacts, and geometry edges as hard negatives. Include multiple concurrent faults and nuisance changes after single-fault pilots pass. Do not make a class identifiable from a unique color, radiation spike, material filename, or known flight trajectory.

### 3.4 Split independence

Freeze a split registry before production generation. Assign complete causal scenario families to a split before rendering: base target/asset lineage, anomaly realization, damage history, mission trajectory family, environment realization, and capture session. Keep all correlated frames, crops, augmented copies, renderer pairs, and temporal windows from a family in the same split.

Use a proposed 70/15/15 division of eligible James Webb Space Telescope development families into training, validation, and final evaluation, adjusted only before September 25 when rare-class counts are known. Ratios alone do not establish independence. Hold separate stress-test families for unseen severity combinations, lighting regions, sensor faults, and dynamics regimes. Enforce no shared raw observation or anomaly realization across splits with hashes and lineage audits, not only different random seeds.

There are two explicitly named evaluation uses. **Development benchmark results** satisfy the kickoff's interim frozen-test reporting for G2-06 and G2-09 and may inform later iteration; label them development results. **Final hidden evaluation** is locked from model developers and runs only after checkpoint freeze on November 13. Final benchmark claims use this latter split. Group 2's split steward may execute final evaluation without requiring another account, but must not use the resulting labels to retune a published final model.

Roman imagery and Roman episodes remain outside all James Webb training, validation, and checkpoint selection. Group 1 may use Roman source geometry to validate the scene pipeline. Freeze a shared component ontology from supplied mission geometry without looking at Roman model performance. Report common-class zero-shot results, unsupported classes, and an optional separately named adaptation track if enough time remains. Any Roman-adapted model is scored on additional disjoint Roman episodes and never mixed into the zero-shot table.

## 4. Models, training, metrics, and resource decisions

### 4.1 Models to build

The following are proposed initial architectures, not a request for every model family in the literature.

- **Tier 1:** a compact convolutional encoder-decoder trained from scratch for component segmentation, with a small detection head if boxes are a scored task. Its purpose is a transparent baseline showing what this dataset teaches without outside pretraining.
- **Tier 2:** one licensed pretrained vision backbone, fine-tuned on identical splits and labels with a segmentation/detection head. Compare initialization, compute cost, calibration, and errors. Record pretraining source and known contamination limitations.
- **Visual anomaly baseline:** a supervised localization/classification head plus one normal-only anomaly baseline trained on healthy examples. The latter tests whether unfamiliar damage can be detected without its exact class having appeared in training.
- **Temporal telemetry baseline:** a compact temporal convolutional network or gated recurrent model over past-only observation windows, producing event class, score, and missing-data-aware uncertainty. Compare against a documented threshold/change-detection baseline.
- **Fusion model:** combine learned image features with past telemetry features and validity masks. Begin with calibrated late fusion, then test a learned fusion head. Require comparisons against image-only and telemetry-only models on the same missions. The model emits hypotheses and uncertainty, not ground-truth fault IDs.
- **Navigation features:** if the deployment observation contract requires vision-derived relative pose, use a task-appropriate pose head with observable range/inertial filtering and symmetry-aware evaluation. It must be trained and evaluated on separate episodes. Group 3 retains ownership of the navigation estimator and controller.

Every trained model has a model card, training-data hash, configuration, optimizer state, seeds, learning curves, validation-selected checkpoint, inference memory/latency measurement, and failure examples. Large language model assistance or SpaceNemotron explanations cannot replace these trained perception and control artifacts.

### 4.2 Acceptance and scientific success

The kickoff's default quality floors remain: tier 1 core-class mean intersection over union at least 0.60; tier 2 anomaly per-class F1 at least 0.70; at least three independent training seeds for Group 2 comparisons; full-resolution v1.0 data at least 200 gigabytes; two byte-identical fixed-seed regenerations under the pinned environment. Intersection over union is overlap divided by union of predicted and reference regions; F1 balances precision and recall. Report class counts and class-level results beside averages.

The supplied Digital Twin records distinguish immutable artifact hash checks from new path-traced renders, whose pixels may vary. G2 must test its exact-byte floor under the pinned generator and renderer rather than assume it transfers from Group 1. If exact rendered-byte regeneration is not attainable, retain a failed exact-byte verdict and ask the Program Director for a recorded criterion change before accepting a numerically tolerant rendering reproduction. Any such revision must preserve exact schema/state/labels where deterministic, publish the measured repeated-render variation, predeclare numerical or statistical image tolerances, and keep original source/output hashes. This plan does not itself lower that inherited floor.

These are inherited proposed/ratified project floors as recorded in the source, not measured results in this plan. Confirm the authoritative current bar policy on September 25. Additional targets below are **proposed engineering targets**, to ratify using development pilots and record with their rationale. They are neither NASA standards nor evidence of flight readiness.

- **Observable safety-relevant event recall:** at least 0.90 at no more than 0.10 false alerts per healthy simulated mission hour. Freeze alert aggregation, threshold, and what counts as an independent event. Report the operating-point precision, per-class recall, F1, and confidence intervals. For a supported target-attainment claim, use a one-sided 95% lower confidence bound of at least 0.90 for recall and a one-sided 95% upper bound no greater than 0.10 false alerts per hour. Report point estimates even when the available sample size cannot support those bounds; do not label that outcome a passed target.
- **Alert latency:** report median and 95th percentile delay from first observable evidence; initial goal for camera-visible events is a 95th percentile no greater than two acquisition periods plus declared inference latency, with the stricter scenario safety budget taking precedence. At the proposed 0.2-hertz camera rate, that starts at ten seconds plus inference latency. Telemetry faults use their own sampling and response budgets. Freeze per-class budgets after the pilot; a camera configuration that cannot meet a scenario’s safety timing is invalid for that scenario.
- **Confidence calibration:** proposed expected calibration error no greater than 0.05 on the validation-calibrated final model, with fixed bins and event-level unit; also report Brier score and reliability diagrams. Expected calibration error measures disagreement between predicted confidence and empirical correctness. Report class imbalance, uncertainty, and the exact binning because this scalar alone can hide poor rare-event performance.
- **Sensor validation:** proposed noiseless reprojection root mean square error no greater than 0.5 pixels and noiseless valid-depth error no greater than the larger of 0.001 metres or 0.1% of range on analytic fixtures, using the same shared fixture contract as Group 1. Separately validate noisy sensor residuals against configured distributions and valid-return coverage. These are fixture correctness targets, not claimed sensor hardware accuracy.
- **Runtime interface:** proposed compute latency from a complete available input packet to a perception result no greater than 200 milliseconds at the 95th percentile, measured on its allocated hardware. Total observation age additionally includes the five-second baseline camera cadence, exposure, readout, transport, and alignment delay. Group 3 determines whether the full age fits the scenario’s closed-loop safety budget; faster state estimation cannot invent intervening camera observations. Preserve camera resolution and publish any model resizing.
- **Missing modality robustness:** with target telemetry absent, issue valid predictions or calibrated abstentions and remain free of schema/runtime failures in every required mission. Quantify accuracy loss rather than asserting invariance.

A delivery can be scientifically complete with a measured negative result when the original task explicitly allows it. Mark it `completed: target missed` and retain the limitation. A negative result does not authorize claiming operational success, passing a safety gate, or claiming that a learned model improved the mission. Meeting a metric alone does not guarantee publication acceptance.

### 4.3 Evaluation statistics

Use independent missions/events as the evaluation unit, with repeated measurements clustered within mission and model seed. Confidence intervals are 95%, with at least 1,000 bootstrap resamples under the kickoff policy; record the resampling unit and seed. Use a hierarchical bootstrap or clearly separate within-checkpoint episode variation from between-training-seed variation.

Compare tier 1 and tier 2, sensor ablations, and renderers using paired differences on identical eligible missions. Retain the kickoff's legacy non-overlapping separate confidence-interval criterion as a reported diagnostic, but infer improvement from the confidence interval of the paired difference. Separate interval overlap is not the appropriate paired statistical test. Predeclare the primary endpoint and a minimum practically useful effect by September 25; exploratory endpoints are labelled accordingly.

Rare-event exposure is sized, not guessed. With zero false alerts, approximately 30 independent healthy mission hours are needed for a one-sided 95% Poisson upper bound of 0.10 alerts per hour; correlated mission hours require additional exposure or a different uncertainty model. This exposure is required separately for each target/condition or pooled population for which that bound is asserted; pooled evidence cannot certify an individual condition. Zero observed failures does not prove zero failure probability. Use exact binomial intervals for event recall where appropriate; a recall target requires enough independent positive events per claimed class. The inherited 100 episodes per policy/condition is a floor, not proof that these rare-event targets have adequate exposure. G2-26 calculates class/event counts from pilot uncertainty and G2-22 budgets any additional healthy missions and positive events before the final run matrix is frozen.

Renderer studies have two different questions. Replay the same physical trajectory under both renderers to isolate perception changes. Then let the same policy respond to each renderer separately to measure the closed-loop mission effect; actions may diverge. Preserve the pairing metadata but do not call those diverging closed-loop frames pixel-aligned counterfactuals.

### 4.4 Training long enough, with the available GPUs

The workstation has two large GPUs physically installed, but the source documents disagree on current sharing mode, and an administrative GPU is reserved in parts of the policy. Do not budget two unrestricted cards or assume a particular hardware partitioning mode. Arthur verifies the live configuration September 14; record visible devices, scheduler allocations, per-job memory limits, competing reservations, and approved sustained windows. Reserve realistic weekly capacity across rendering, Group 2 training, and Group 3 training.

G2-02 and G2-22 measure:

- Warm-up time; valid unique full-output frames per second; bytes per frame and episode; failed/retried output fraction; and read/write throughput.
- Training examples or temporal windows per second; batch size; peak GPU and host memory; data-loader stall time; checkpoint size; inference latency; and end-to-end wall time.
- One-worker and matched multi-worker results with identical input partitions, quality, output schema, and code. Use distinct output directories, deterministic global frame IDs, and validated resume markers.

Compute planning uses measured quantities: generation hours equal required valid frames divided by valid frames per second divided by 3,600; training hours equal optimizer updates times measured seconds per update divided by 3,600; campaign cost sums all seeds, ablations, pilots, reruns, calibration, and evaluation. Add a proposed 25% contingency and retain at least 20% of the remaining approved compute window for final evaluation and reproduction. Show storage for raw outputs, archives, intermediates, and checkpoints separately; do not count compression padding as training data.

By September 25, publish a capacity worksheet for the floor dataset and each model family. Recalculate on the fidelity scene October 16. The attached administrator throughput result is a useful historical baseline, but must be remeasured for the actual renderer, outputs, sensor cadence, and allocation. Its eight-worker setting is not an automatic default.

Run learning curves at roughly one-quarter, one-half, and the full training allocation using nested subsets of independent training families. Validation performance, rare-class coverage, and uncertainty determine whether more data or longer training is needed. Proposed plateau rule: after the planned minimum data exposure, the primary validation score improves by less than one percentage point across three scheduled evaluations, with no unresolved learning-rate or data-quality defect. Log evaluations by optimizer updates and examples seen. A plateau does not establish task success; it triggers a recorded data/model diagnosis when targets remain unmet.

Production runs checkpoint at least hourly and before scheduler expiry; record optimizer, scheduler, random-number states, data sampler position, and completed sample IDs. Prove controlled interruption and continuation before multi-day jobs. Final trained checkpoints freeze November 13. Months of hardware availability are an opportunity for measured learning experiments, not a substitute for a valid dataset and experiment design.

## 5. Task cards: preserved kickoff tasks

All dates are in 2026. A task's start date is the remaining-work or extension window, not a request to reset already accepted historical work. Each output has a manifest, code/configuration version, run identifiers, measurements, and a recorded verdict.

### G2-01 Synthetic Schema v1 (Baseline)

- **Owner/reviewer:** Crystal Huang / Chi Chun Siu; Yaimara supports labels. **Start/due:** September 14 / September 18. **Dependencies:** existing schema, G2-15 inventory, published Group 1 scene contract; retain a stub fixture.
- **Goal:** make every generated field unambiguous so models can train and Group 3 can consume the same sample.
- **Steps:** map all kickoff fields to real annotators or explicit unavailable values; define units/frames and transforms; add observation/label/provenance separation, temporal IDs, latency, masks, and fault-event IDs; implement a rejecting validator and documented valid/invalid examples. Extend compatibility without silently changing historical schema v1 semantics; issue a versioned additive revision where required.
- **Deliverables:** schema, field dictionary, example sample, migration notes, validator, and contract report.
- **Acceptance:** 100% of required fields have type, units, provenance and use; missing required fields, invalid labels, wrong dimensions, and inconsistent timestamps fail; Group 3 consumption smoke records no ambiguous frame or privilege mapping.
- **Handoff:** schema plus sample to Gwen Sarapata, Haibin Zhang, and Justin Wei on September 18; frozen protocol revision September 25.

### G2-02 Replicator Pipeline v1 and Throughput Measurement (Baseline)

- **Owner/reviewer:** Arturo M. Gamboa / Crystal Huang; Chi supports annotators. **Start/due:** September 14 / September 23. **Dependencies:** G2-15, G2-01; published scene or contract-compatible stub.
- **Goal:** produce correct, repeatable observations and measure the real generation budget.
- **Steps:** consolidate the generator; repair launch-root resolution; parameterize scene/config/output; run a 10-frame integration test; then two independent default 1,000-frame batches with every required field. Check restart, unique frame ownership, and output hashes. Reuse qualifying existing evidence only after matching the contract.
- **Deliverables:** canonical generator and launcher, two manifests, hash comparison, accepted batch, throughput/resource and bytes-per-frame report.
- **Acceptance:** both 1,000-frame runs complete and validate; the specified scientific payloads regenerate byte-identically in the pinned environment under the existing G2 floor; all annotators are present; no duplicate IDs or overwritten outputs. Declare the payload/log boundary before running and report both. If rendered pixels cannot reproduce exactly, this task’s inherited exact-byte gate remains unmet pending the formal bar decision described in section 4; a tolerance cannot be introduced silently.
- **Handoff:** valid samples and measured capacity to Chloe and G2-04 on September 23; config and schema smoke to Group 3 on September 18.

### G2-03 Sensor Model and Output Validation Suite (Baseline)

- **Owner/reviewer:** Chi Chun Siu / Yi-wei Liu. **Start/due:** September 14 / September 23. **Dependencies:** G2-01, G2-02 pilot, G2-16 measurement definitions.
- **Goal:** verify that sensor outputs have the expected physical and numerical meaning before learning consumes them.
- **Steps:** create analytic plane/sphere/checkerboard fixtures; verify depth conventions, masks, boxes, projection, transforms, exposure, clipping, noise, and metadata; distinguish background depth from invalid returns; test deliberately corrupted records; investigate the old failed report rather than adopting its six-metre threshold.
- **Deliverables:** sensor presets, blocking validation suite, fixture results, full batch report, known-limitations note.
- **Acceptance:** the September 23 report tests the provisional fixture thresholds in section 4; September 25 ratification freezes those definitions and any pilot-supported update, with affected checks rerun. Residual distributions match the configured noise model within documented confidence bounds; all corrupted fixtures fail; no unexplained missing outputs. Required schema and integrity checks cover every sample; expensive radiometric spot checks follow a frozen stratified audit.
- **Handoff:** presets and numerical error budget to Haibin Zhang and Justin Wei September 23; temporal extension in G2-18 by October 2.

### G2-05 Domain Randomization as Physical Parameters (Baseline)

- **Owner/reviewer:** Arturo M. Gamboa / Chi Chun Siu. **Start/due:** September 18 / October 2. **Dependencies:** G2-01, G2-03, G2-16; Group 1 materials, illumination and zones.
- **Goal:** vary the causes of visual and sensor changes so a trained model learns inspection evidence rather than scene shortcuts.
- **Steps:** configure epoch/sun geometry, exposure, optics, noise, material uncertainty, range, view, motion, damage severity, nuisance changes and modality availability. Preserve physically linked variables together. Generate marginal and important joint coverage checks, and healthy counterfactuals. Use validation errors to revise training distributions with versioned decisions.
- **Deliverables:** physical-parameter configuration, provenance/range rationale, coverage generator, shortcut-control batch, train/evaluation range maps.
- **Acceptance:** no hidden hardcoded sweep lists; declared category lists in versioned configurations are allowed; every release reports coverage and missing bins; impossible parameter combinations are rejected; held-out ranges are absent from training.
- **Handoff:** randomization package to Chloe and Christian Coffrant October 2; fidelity-scene remeasurement and coverage update October 16.

### G2-04 Dataset v0.1, Stub Scene, Fixed Seed (Baseline)

- **Owner/reviewer:** Arturo M. Gamboa / Crystal Huang. **Start/due:** September 18 / September 25. **Dependencies:** G2-01 to G2-03, G2-17 initial split registry.
- **Goal:** deliver the first accepted dataset that supports real training and reproducible review.
- **Steps:** generate or qualify at least 10,000 complete frames; record whether they use a stub or published target scene; preserve sequences where present; validate every sample; assign splits by scenario family; package the clean-clone regeneration command and execute it.
- **Deliverables:** `jwst_synth_v0.1`, manifest, field statistics, splits, draft data card, validation and regeneration record; a clean-kernel executed notebook reading the actual package.
- **Acceptance:** at least 10,000 valid frames at the agreed full output specification, complete manifests, zero split-lineage overlap, all blocking checks green, and byte-identical fixed-seed regeneration in the pinned environment. A stub release is explicitly labelled as such and cannot substantiate final telescope claims.
- **Handoff:** versioned dataset to Chloe and Yaimara September 25; machine-readable sample and loading example to Gwen the same day.

### G2-07 Dataset v0.2 on Scene v2 (Baseline)

- **Owner/reviewer:** Arturo M. Gamboa / Yaimara Gonzalez Pineiro; all members support. **Start/due:** October 5 / October 23. **Dependencies:** G2-05, G2-18, G2-19; Group 1 fidelity release October 9.
- **Goal:** train on realistic telescope scenes and observable anomaly episodes before the full campaign.
- **Steps:** load the published fidelity scene within a week; rerun all sensor tests; collect at least 100,000 frames with event labels, episode context, illumination metadata, and healthy controls. Audit physical visibility and mask alignment across anomaly classes. Remeasure path-traced cost and compression.
- **Deliverables:** `jwst_synth_v0.2`, episode tables, anomaly audit, updated data card, split manifest, throughput and coverage results.
- **Acceptance:** v0.1 gates plus artifact-backed anomaly-audit findings with owner and run provenance, usable temporal channels, no invalid labels presented as observations, and documented representation of each mandatory class. Close mask/visibility defects before promotion. A separate human signature is not an acceptance prerequisite.
- **Handoff:** training-ready rolling accepted shards to Chloe from October 9; complete package October 23 to Group 3 and the scale decision. Stub runs remain a development fallback, not final fidelity evidence.

### G2-08 Dataset v1.0 at Full Scale (Baseline Floor, Stretch Scale)

- **Owner/reviewer:** Arturo M. Gamboa / Crystal Huang; Yi-wei supports quality. **Start/due:** October 19 / November 6. **Dependencies:** G2-07 accepted rolling shards, G2-17/18/19, measured capacity and approved schedule.
- **Goal:** freeze a scientifically useful episode dataset with enough independent cases to support the final claims.
- **Steps:** size production from the measured coverage and uncertainty requirements; validate controlled interruption/resume before long generation; generate sharded multi-task missions from accepted October 9 fidelity inputs and the October 23 scientific content candidate. Record the scene-content hash for every shard. Between October 23 and November 6, a scene correction requires an impact record and regeneration or exclusion of affected samples; unchanged compatible shards retain their own version evidence. Run all-sample integrity checks and stratified physical audits, then reconcile the final scene and data manifests on November 6. Production must not wait for the November 6 custody freeze to receive its first final-science inputs.
- **Deliverables:** versioned v1.0 dataset, at least 200 gigabytes of genuine required data at at least 1080p, immutable final splits, episode and event tables, manifests, coverage report, regeneration configuration. One million or more frames and one to two terabytes remain stretch scale.
- **Acceptance:** inherited floor plus valid independent-case counts from G2-26, zero leakage, complete restart evidence, no duplicate/padded outputs, and no silent reduction of resolution, required outputs or scale. Arthur coordinates storage before total `/data` use exceeds 2.5 terabytes; if feasible capacity fails, record a formal risk/decision instead of claiming the floor met.
- **Handoff:** frozen v1.0 to all groups November 6; updated training-capacity and remaining-evaluation budget the same day.

### G2-06 Perception Baseline Tier 1, From Scratch (Baseline)

- **Owner/reviewer:** Chloe Seo / Yi-wei Liu. **Start/due:** September 21 / October 9. **Dependencies:** accepted G2-04 training samples, G2-17/26 protocol.
- **Goal:** establish what a compact learned model can recognize from this dataset alone.
- **Steps:** implement the reproducible training/evaluation path; train at least three independent seeds; choose checkpoints only on validation; measure segmentation and any scored detection task by class, range, lighting, and anomaly status. Run shuffled-label and simple-baseline checks on development data to detect leakage or trivial shortcuts.
- **Deliverables:** training code/configurations, three checkpoints, learning curves, interim frozen development-benchmark predictions, error analysis with the three largest failures, first Group 3 inference adapter.
- **Acceptance:** core-class mean intersection over union at least 0.60 under the inherited floor, complete run evidence and seed dispersion; a missed floor stays open or receives a documented rebaseline. Training progression begins September 25; a model is not called learned merely because a training script exists.
- **Handoff:** usable pilot checkpoint and observation adapter to Gwen by October 9; errors to Arturo and Group 1 material owners the same day. Final held-out scoring follows November freeze.

### G2-09 Perception Tier 2, Pretrained Fine-Tune (Baseline)

- **Owner/reviewer:** Chloe Seo / Crystal Huang. **Start/due:** October 12 / November 13. **Dependencies:** G2-06, accepted G2-07/08 shards, G2-22 campaign.
- **Goal:** quantify whether outside pretraining improves inspection at a known training and inference cost.
- **Steps:** license-check one backbone; record its training provenance; fine-tune at least three seeds; use the same class mapping, splits, data budget, and evaluation as tier 1; measure class performance and training cost; freeze calibration and checkpoint selection without final-test access.
- **Deliverables:** model card, checkpoints, same-split development comparison, paired effect intervals, cost/latency analysis, November 13 frozen final-evaluation candidates.
- **Acceptance:** retain the kickoff comparison requirement and report its separate-interval overlap diagnostic; assess improvement using the predeclared paired-difference interval. A positive or negative finding is complete if reproducible, statistically defined, and analyzed. Both tiers remain in final benchmark results; no unsupported superiority claim.
- **Handoff:** first fine-tuned adapter to Gwen October 23; frozen models to Justin and David W. Trott November 13; final results by November 30.

### G2-10 Anomaly Detection Suite (Baseline)

- **Owner/reviewer:** Yaimara Gonzalez Pineiro / Chloe Seo. **Start/due:** October 5 / November 20. **Dependencies:** G2-19 taxonomy, G2-07/08, G2-20/21, G2-26.
- **Goal:** detect and localize observable faults with measured false alarms, including normal scenes that look suspicious.
- **Steps:** train supervised and healthy-only baselines; score event alerts and localization separately; stratify by class, severity, pixel visibility, modality availability, and unseen realization. Fix thresholds on validation, then run frozen evaluation. Measure physical observability separately from model misses.
- **Deliverables:** detection suite, per-class precision/recall/F1, localization metrics, false alerts per healthy mission hour, detection-delay curves, missed-event and false-alert evidence packages.
- **Acceptance:** inherited tier 2 per-class F1 at least 0.70, or an explicit measured shortfall with iteration/limitation record; evaluate proposed recall/false-alert goals with sufficient exposure and confidence intervals. No hidden event ID, exact injected fault state, or direct simulator impact flag reaches the learner.
- **Handoff:** development anomaly outputs to Gwen October 9 and full interface October 16; frozen evaluation and taxonomy to David and Haibin November 20.

### G2-11S SPEED+ Transfer Track (Stretch)

- **Owner/reviewer:** Chloe Seo / Yaimara Gonzalez Pineiro. **Start/due:** November 2 / November 27. **Dependencies:** mandatory learned-model and Roman work on track; source dataset license/protocol audit.
- **Goal:** position the benchmark against an external spacecraft pose dataset without pretending incompatible labels are interchangeable.
- **Steps:** audit local SPEED+ version, supported image domains, pose conventions and labels; define a shared pose/feature task or a clearly separate adaptation protocol. Train/evaluate each direction only where labels and target geometry make the task valid; report domain-specific results and uncertainty.
- **Deliverables:** compatibility map, protocol, training and evaluation configurations, transfer report and confidence intervals, exclusions and license notes.
- **Acceptance:** reproducible comparison on genuinely comparable tasks; no direct telescope segmentation-class scoring against unrelated spacecraft parts; no unsupported claim of real spaceflight validation. Incompatible directions are recorded as unsupported rather than fabricated.
- **Handoff:** optional external-validity appendix to Crystal and David November 27. Skip through a recorded scope decision if it threatens baseline evidence or the December 10 release.

### G2-12 Robustness, Ablations, and Failure Modes (Baseline)

- **Owner/reviewer:** Yi-wei Liu / Chloe Seo. **Start/due:** October 19 / November 27. **Dependencies:** G2-26 predeclared matrix, G2-08, G2-22 frozen models, G2-24/25.
- **Goal:** explain which data and sensors produce useful learning and which conditions break it.
- **Steps:** execute a bounded matrix covering training randomization, image/telemetry/fusion, target telemetry unavailable, uncertainty handling, and material/noise extremes. Use at least three training seeds in every training ablation cell. Separate inference-only perturbations from training interventions. Rank paired effect sizes and retain failure clips plus records.
- **Deliverables:** ablation matrix, seed-level results, confidence intervals, effect-size ranking, failure taxonomy and Group 3 cross-reference against its published artifact.
- **Acceptance:** every planned cell resolves to valid results or an explicit missed gate; required three-seed training comparisons complete; primary comparisons are distinct from exploratory analyses; failures resolve to actual episode/event IDs.
- **Handoff:** primary findings to David and Haibin November 27; final joined taxonomy November 30. D-112 permits artifact-based cross-reference without a joint review session.

### G2-13S Cosmos Augmentation Study (Stretch)

- **Owner/reviewer:** Chi Chun Siu / Arturo M. Gamboa. **Start/due:** November 2 / November 20. **Dependencies:** approved optional compute, fixed baseline model/protocol, mandatory campaign protected.
- **Goal:** test whether generated augmentation improves measured perception without corrupting geometry or labels.
- **Steps:** use training images only; retain model version/input hashes and settings; identify label-preserving transformations or create a separately labelled weakly supervised track; keep evaluation fully physical-rendered and independent. Match the baseline training budget and run a paired comparison.
- **Deliverables:** augmentation manifest, label-consistency audit, training configuration, effect estimates and confidence intervals, positive/negative conclusion.
- **Acceptance:** no generated image is treated as exact physical ground truth without label validation; a measured positive or negative effect is acceptable; training augmentation does not enter final evaluation. All cost and provenance sidecars are complete.
- **Handoff:** optional finding to Crystal November 20. Disable through a scope record if it competes with required training, final evaluation, or reproduction.

### G2-14 Data Card, Quality Report, and Release (Baseline)

- **Owner/reviewer:** Crystal Huang / Yi-wei Liu; whole group supports. **Start/due:** November 16 / December 4, release verification December 10. **Dependencies:** frozen data/models; G2-10/12/24/25/26/28.
- **Goal:** make the benchmark usable and its claims checkable by an outside research team.
- **Steps:** document source/license, class and event composition, schema, split lineage, physical assumptions, sensor availability, calibration, metrics, training costs, limitations and intended use. Regenerate every table from frozen artifacts. Run the instruction-only sample reproduction in a clean environment without private pipeline paths; reconcile publication hashes after any repair.
- **Deliverables:** final data card, model index, quality report, results table, example notebook, regeneration/retraining/evaluation commands, release candidate and integrity manifest.
- **Acceptance:** all claims resolve to evidence; fixed-seed sample reproduces byte for byte on the pinned stack; no private paths or inaccessible dependencies; unsupported physical or real-world claims removed. Under D-112, the clean-environment drill may be performed by one user.
- **Handoff:** content-complete package to David and program release owner December 4; reproducibility corrections December 7 to 9; signed final manifest December 10.

## 6. Task cards: added work needed to complete the mission

### G2-15 Recovery, Canonical Generator, and Evidence Ledger (New baseline)

- **Owner/reviewer:** Crystal Huang / Arturo M. Gamboa. **Start/due:** September 14 / September 18. **Dependencies:** August 31 report, current team artifacts, shared platform policy.
- **Goal:** give the group one executable source of truth and a backlog tied to evidence.
- **Steps:** inventory both generators and later administrator outputs; select the canonical implementation on capability and validation; preserve unique logic/history; resolve private paths and seed 42; use canonical project seed 50 with a recorded derivation of independent training, validation, and evaluation seeds; create missing configuration, quality, documentation, decision and checklist indexes. Archive competing roots only after provenance and restore checks.
- **Deliverables:** source-map decision, task status ledger, one configuration-driven command, clean-kernel end-to-end notebook source and execution evidence, recovery run.
- **Acceptance:** every legacy task has evidence or a concrete gap; real Slurm launch succeeds from a clone; one code path serves notebook and batch; generated outputs stay outside source. Live-source ownership is unambiguous.
- **Handoff:** recovery package to all Group 2 members and program owner September 18; progress reviewed twice weekly through October 9.

### G2-16 Mission Measurements and Observation Privilege Contract (New baseline)

- **Owner/reviewer:** Chi Chun Siu / Yaimara Gonzalez Pineiro. **Start/due:** September 14 / September 18; numerical freeze September 25. **Dependencies:** G2-01 draft; Group 1 frames/zones; Group 3 mission and sensor assumptions.
- **Goal:** specify what the inspector can actually observe and what remains hidden answer-key information.
- **Steps:** turn section 3 into a field-by-field register with instrument/proxy source, units, acquisition and arrival times, sample rates, reference frames, range, error, availability and model input permissions. Define available mission priors and target telemetry switch. Test an observation-only model path using stripped records.
- **Deliverables:** `measurement_register.yaml`, `observation_contract.json`, uncertainty/error-budget note, forbidden-field test and example mission packet.
- **Acceptance:** every measured claim has an instrument or labelled proxy; every model feature has a permitted information source; zero forbidden fields reach inference; no future timestamp is consumed; the contract covers camera, inspector, environment, and optional target channels.
- **Handoff:** register to Gwen, Haibin and Jonathan Cirone September 18; fixed pilot settings September 25.

### G2-17 Leakage-Resistant Splits and Dataset Lineage (New baseline)

- **Owner/reviewer:** Crystal Huang / Yi-wei Liu. **Start/due:** September 18 / September 25. **Dependencies:** G2-01/16, pilot scenario catalogue.
- **Goal:** ensure that reported generalization comes from new missions rather than reused frames or hidden labels.
- **Steps:** assign scenario families before generation; derive split-scoped seeds; link frames, augmentations, renderer pairs and temporal windows to immutable parents; separate development reporting from final hidden evaluation; quarantine all Roman imagery; scan features and filenames for target leakage.
- **Deliverables:** split registry, lineage graph/index, hash audit, duplicate/near-duplicate audit, locked final-set protocol and Roman access rules.
- **Acceptance:** zero cross-split observation/realization lineage overlap; every output maps to one family and split; adjacent temporal windows and renderer counterparts cannot cross partitions; a deliberately leaked fixture is rejected. Public-pretraining contamination limitations are recorded.
- **Handoff:** split application programming interface and manifests to Chloe, Arturo and Group 3 training owners September 25; re-audit each release and final November 6 freeze.

### G2-18 Temporal Sensor and Telemetry Dataset (New baseline)

- **Owner/reviewer:** Chi Chun Siu / Yi-wei Liu; Arturo supports generation. **Start/due:** September 21 / October 2. **Dependencies:** G2-03/16; Group 3 sensor/dynamics pilot; G2-17.
- **Goal:** provide learnable time histories with valid synchronization and realistic imperfections.
- **Steps:** generate past-only windows and missing-data masks; model sample rate, latency, dropped packets, bias and drift separately; record event onsets and observable times; add realistic healthy nuisance sequences and decoupled radiation/damage controls. Keep synthetic target telemetry separately identifiable.
- **Deliverables:** episode/time-series schema, aligned pilot sequences, sensor residual analysis, missing-modality examples, temporal data loader and leakage tests.
- **Acceptance:** acquisition/arrival order is valid; all frame transforms and units match; causal alignment error stays within the frozen sensor timing budget; no future resampling or ground-truth interpolation enters model inputs; dynamics source and fidelity are present in every episode.
- **Handoff:** pilot sequences to Chloe and Gwen October 2; accepted sequences continuously into v0.2 and v1.0. Fidelity limitations are attached, not buried in code.

### G2-19 Damage Taxonomy, Severity, and Observability Benchmark (New baseline)

- **Owner/reviewer:** Yaimara Gonzalez Pineiro / Chi Chun Siu; Chenchen Shen is the Group 1 counterpart. **Start/due:** September 18 / October 2. **Dependencies:** G2-16; Group 1 variant and component contract.
- **Goal:** distinguish a true visual or sensor inspection task from a conspicuous scripted damage cue.
- **Steps:** define mandatory classes and physical/synthetic grounding; specify severity and observable sensor effects; author healthy matched controls and confounders; measure projected pixels/contrast across standoff and view; identify unobservable cases and unknown classes. Validate representative masks against the rendered surface.
- **Deliverables:** anomaly ontology, scenario/label specification, severity ladders, visibility envelope, labelled positive/negative pilot set, C3-related limitations note.
- **Acceptance:** every mandatory class has independent positive realizations, healthy confounders, units and an observable-mechanism rationale; minimum detectability is measured rather than assumed; ground-truth cause and observed symptom have separate labels.
- **Handoff:** taxonomy and authoring requests to Chenchen September 25; accepted observable pilots to Chloe/Gwen October 2; variant revisions versioned through final dataset freeze.

### G2-20 Learned Temporal and Multimodal Diagnosis (New baseline)

- **Owner/reviewer:** Yaimara Gonzalez Pineiro / Chloe Seo; Chi supports temporal features. **Start/due:** October 5 / November 6; final checkpoints November 13. **Dependencies:** G2-18/19, G2-06, G2-22.
- **Goal:** learn whether combining images and sensor histories improves fault identification and follow-up decisions.
- **Steps:** train a threshold reference, telemetry sequence model, image model, and calibrated late-fusion baseline; add a learned fusion head only after data validation; include modality dropout training, severity variation and simultaneous-event tests. Use three training seeds per trained comparison and matched episode splits.
- **Deliverables:** models, learning curves, modality ablations, event predictions, evidence attribution, uncertainty/missing-data behavior, recommended follow-up observation types.
- **Acceptance:** all outputs derive from permitted histories; inherited anomaly F1 and proposed recall/false-alert targets are measured; fusion improvement requires a positive predeclared paired effect or is reported as absent. Target-telemetry-unavailable missions remain executable and separately scored.
- **Handoff:** first diagnosis adapter to Gwen October 16; full development model November 6; locked trained artifacts November 13 for closed-loop final evaluation.

### G2-21 Confidence Calibration, Abstention, and Alert Policy (New baseline)

- **Owner/reviewer:** Yi-wei Liu / Chloe Seo. **Start/due:** October 12 / November 13. **Dependencies:** G2-10/20 development scores; G2-26 protocol.
- **Goal:** give the planner meaningful confidence and make alert thresholds accountable.
- **Steps:** fit temperature or other calibration on a dedicated validation subset; calibrate event alert aggregation; choose thresholds against declared false-alert/recall tradeoffs; measure uncertainty on out-of-distribution cases and missing channels; specify abstain, request another view, and insufficient-evidence outputs.
- **Deliverables:** calibration parameters, reliability diagrams, Brier and expected-calibration-error results, threshold file, alert aggregation rules, abstention and revisit interface.
- **Acceptance:** thresholds freeze without final-test labels; proposed calibration and operational false-alert targets are tested with uncertainty; every reported probability names its predicted event and horizon. Out-of-distribution scores are not advertised as guaranteed safety probabilities.
- **Handoff:** provisional alert semantics to Jonathan/Gwen October 16; final calibration and thresholds to Justin November 13.

### G2-22 Measured Training Campaign and Learning-Curve Decisions (New baseline)

- **Owner/reviewer:** Chloe Seo / Arturo M. Gamboa; Crystal owns the approved budget ledger. **Start/due:** September 21 / November 13. **Dependencies:** accepted samples, G2-02 profiling, Arthur's live allocation, G2-26.
- **Goal:** spend sustained GPU time on evidence-producing learning with clear stopping and expansion decisions.
- **Steps:** profile one complete train/evaluate/checkpoint cycle; test memory-efficient batching and matched scaling; budget all model seeds and ablations; prove resume; run nested data-size and duration curves; diagnose plateaus; schedule additional data or training only with a stated hypothesis. Freeze final checkpoints after validation selection.
- **Deliverables:** capacity worksheet September 25, updated fidelity budget October 16, checkpoint/resume proof, weekly cost/learning ledger, final seeds and checkpoint register November 13.
- **Acceptance:** at least three seeds per required Group 2 learned comparison; every run records examples/updates seen, wall time and resource use; no duplicated frame ownership or overwritten checkpoint; incomplete training is visible. Floor target misses produce recorded decisions, not silently shortened runs.
- **Handoff:** weekly compute requirements to program scheduling; usable vision pilot October 9; frozen models to Group 3 November 13.

### G2-23 Perception-to-Action Interface and Early Learned Pilot (New baseline)

- **Owner/reviewer:** Chi Chun Siu / Chloe Seo; Gwen Sarapata is the receiving owner. **Start/due:** September 25 / October 16; pilot October 9. **Dependencies:** G2-01/16, first G2-06 model, Group 3 environment/observation adapter.
- **Goal:** make trained perception influence actual inspection decisions with explicit latency and uncertainty.
- **Steps:** publish model loading and inference functions; emit acquisition and arrival timestamps, component hypotheses, event probabilities, confidence/validity, evidence locations, estimator error where available, and revisit request. Define stale/missing output behavior; time end-to-end inference; run a single scenario in which a learned observation changes the next view, followed by a healthy control.
- **Deliverables:** typed interface, model package, example observations/results, latency profile, integration test and paired pilot trajectories.
- **Acceptance:** October 9 pilot uses an actual trained checkpoint and sensor observations; no privileged labels reach actions; October 16 interface passes stale/dropout and invalid-confidence cases; Group 3 logs the received belief and resulting action. Pilot success is integration evidence, not final effectiveness proof.
- **Handoff:** pilot to Gwen/Christian October 9; full interface to Jonathan/Justin October 16; backwards-compatible final model drop November 13.

### G2-24 Paired Renderer Perception Evaluation (New baseline)

- **Owner/reviewer:** Yi-wei Liu / Chi Chun Siu; Justin Wei owns the Group 3 paired runner. **Start/due:** October 12 / November 20. **Dependencies:** G2-17/26, Group 1 renderer certification, frozen models November 13.
- **Goal:** measure how rendering fidelity changes learned perception and its consequences for inspection.
- **Steps:** implement identical-trajectory paired observations with matched physical state, sensor parameters and seeds; compare the actual renderer modes supported by the pinned simulator, recording backend names rather than assuming every real-time renderer is rasterization. Compute paired perception, alert and calibration gaps; send failures to the closed-loop analysis.
- **Deliverables:** renderer-pair manifest, development pilot October 16, final predictions and paired statistics, glare/noise/material error attribution.
- **Acceptance:** pair matching validated; no training/final overlap; final intervals use independent missions and training seeds; inference changes only by intended renderer condition; closed-loop divergences scored separately by Group 3. At least 100 episodes per policy variant and required condition in joint evaluation under the kickoff floor; for a learned Group 3 policy, balance 20 episodes across each of five training seeds. The proposed core condition set is James Webb nominal/stress and Roman zero-shot nominal/stress, subject to the October 23 frozen matrix.
- **Handoff:** pilot to Justin October 16; final perception results to David November 20; joint interpretation by November 30.

### G2-25 Held-Out Roman Telescope Transfer (New baseline)

- **Owner/reviewer:** Chloe Seo / Yaimara Gonzalez Pineiro. **Start/due:** September 25 / November 27; assets/schema pilot October 2. **Dependencies:** Group 1 published Roman asset, G2-17 common ontology, frozen James Webb models November 13.
- **Goal:** test whether the benchmark and trained inspection models generalize to a different telescope shape.
- **Steps:** validate Roman scene ingestion without using its images for learning; freeze common component and event classes; document the supplied outreach asset's geometric limitations; create disjoint Roman evaluation mission families; score zero-shot perception, event diagnosis and uncertainty, then deliver to Group 3's closed-loop transfer evaluation.
- **Deliverables:** Roman dataset adapter, common-class map, transfer protocol, independent episode set, class-aware transfer and unsupported-class report, paired uncertainty estimates.
- **Acceptance:** zero Roman images/episodes in James Webb training or checkpoint selection; no unjustified JWST-specific labels or dimensions imposed on Roman; native and transfer results reported separately; unsupported classes explicit. Transfer improvement is an empirical outcome, not an assumed consequence of target complexity.
- **Handoff:** Roman geometry/sensor-contract sample to Group 3 October 2 using the existing asset; mission-compatible pilot follows Group 1's October 9 integration and transfer validation follows its October 23 report. Frozen Roman evaluation set November 6; final zero-shot findings November 27.

### G2-26 Benchmark Specification, Metrics, and Statistical Power (New baseline)

- **Owner/reviewer:** Yi-wei Liu / Crystal Huang; David W. Trott is the Group 3 counterpart. **Start/due:** September 18 / September 25; validation addendum October 2; final evaluation matrix October 23. **Dependencies:** G2-16 measurement draft, G2-17 split draft, and G2-19's September 25 taxonomy/initial observability fixtures. G2-19's complete October 2 pilot validates the protocol before production; it is not a prerequisite for drafting the September 25 definitions.
- **Goal:** decide in advance what counts as a useful result and how much independent evidence is required.
- **Steps:** define frame, component, event, mission-hour and training-seed denominators; define alert deduplication, observability and abstention scoring; choose primary endpoints, practical effect sizes and intervals; calculate required healthy exposure and positive events from pilot uncertainty; bound the ablation matrix and include rare-event stress cases.
- **Deliverables:** benchmark protocol, metric specification and executable reference scorer, proposed/ratified target ledger, power/precision calculation, final run matrix October 23.
- **Acceptance:** every published metric has a unit, numerator, denominator, threshold-selection split, confidence method and interpretation; scores agree on hand-calculated fixtures; final evaluation cannot be altered after results are seen without a new labelled protocol.
- **Handoff:** protocol to all groups September 25; locked conditions/sample sizes to Arturo/Justin October 23; final metrics source frozen November 13.

### G2-27 Mission-Rehearsal Analysis and Useful Inspection Report (New baseline)

- **Owner/reviewer:** Yaimara Gonzalez Pineiro / Yi-wei Liu; David and Haibin are receiving counterparts. **Start/due:** October 19 / November 30. **Dependencies:** G2-20/23, frozen Group 3 joint evaluation.
- **Goal:** turn model outputs into findings an operator can use to plan observations and understand mission limitations.
- **Steps:** define an inspection report with component/evidence/uncertainty, detected and missed observable events, false alerts, delayed detections, coverage gaps, requested revisits and resource consequences. Analyze healthy, visible-damage, hidden/telemetry-only, low-observability, and sensor-degraded missions. Compare trained diagnosis-driven decisions against fixed surveys and scripted alarm rules on matched initial conditions.
- **Deliverables:** machine-readable mission report schema, generated example reports, aggregate diagnosis-to-action analysis, failure casebook.
- **Acceptance:** reports derive from learned predictions and actual rollout records; simulator answers appear only in a separate evaluation section; every operational claim cites measured evidence; safe abort, unobservable damage, and inconclusive findings are reported accurately. No success inferred from a scripted impact table.
- **Handoff:** shared report-field draft to Group 3 October 9 and compatible schema freeze with G3-24 October 16; populated template and validator examples October 23; final analysis and casebook to David November 30.

### G2-28 Evidence Packaging and Reproduction Audit (New baseline)

- **Owner/reviewer:** Crystal Huang / Arturo M. Gamboa; Yi-wei checks claim traceability. **Start/due:** November 16 / December 4; repair window December 7 to 9. **Dependencies:** frozen dataset/models, G2-14 draft.
- **Goal:** prove that a user can reproduce data, model inference and published results without the developers' working state.
- **Steps:** create a fresh environment from the published lock; regenerate the full specified 1,000-frame sample twice; run model inference and the official scorer on frozen sample episodes; regenerate report figures; verify full campaign manifests and checkpoint hashes; test restarting one short training job using the production path.
- **Deliverables:** instruction-only audit log, environment and artifact hashes, regenerated sample and metrics comparison, gap/fix ledger, final release checklist.
- **Acceptance:** byte-identical scientific sample payloads on pinned hardware/software; deterministic scoring agrees exactly or within a predeclared numerical tolerance where applicable; reported model training randomness is documented rather than promising cross-hardware bit identity; all links/paths resolve from the release. Preserve full-training evidence even when the reproduction drill reruns a bounded training sample.
- **Handoff:** audited candidate to program release owner December 4; repaired manifests December 9; final package December 10. D-112 permits single-user execution in an independent clean environment.

## 7. Handoffs, schedule, and integration gates

Each handoff is a versioned read-only artifact with a manifest, schema/contract version, example loading command, acceptance report, compatibility notes, and known limitations. The receiving party records a smoke-test result within two working days. This creates an integration gate for final combined claims while preserving the kickoff's independent development rule: a team can continue on a stub when an upstream artifact is unavailable, but final telescope results must use the accepted integrated stack.

- **September 18:** Group 1 published scene and Roman contract pilot into Group 2; Group 2 schema, measurement contract and labelled smoke sample to Group 3.
- **September 25:** Group 2 dataset v0.1, final split policy, metric definitions, targets and capacity worksheet available to all groups.
- **October 2:** validated sensor/telemetry sequences, fault observability pilot, and Roman sample to Group 3; observable anomaly requests and findings to Group 1.
- **October 9:** Group 1 fidelity scene accepted for Group 2 production; Group 2 first trained perception checkpoint used in Group 3's learned closed-loop pilot.
- **October 16:** complete inference/alert interface, sensor presets, paired renderer perception pilot, and fidelity throughput budget accepted for integrated training.
- **October 23:** dataset v0.2 complete; evaluation matrix fixed; first fine-tuned model and mission-report template published; Group 1's scientific content candidate becomes the identified production input. Accepted rolling training shards have been available since October 9.
- **November 6:** final scene and dataset manifests are reconciled and frozen, including final split manifests and Roman evaluation episodes. All changes since the October 23 scene candidate carry an impact record and any necessary data regeneration; this is the final manifest/custody lock, not first scene delivery.
- **November 13:** all final perception, diagnosis, calibration, and threshold artifacts frozen; Group 3 freezes the exact consuming policies.
- **November 16 to 27:** locked full evaluation, ablations, renderer comparisons, Roman transfer and mission report analysis. Do not tune on these results.
- **November 30:** all result tables and scientific claims frozen. Any required protocol change starts a new explicitly labelled result version.
- **December 4:** data card, quality report, model cards, benchmark documentation and release candidate content complete.
- **December 7 to 9:** clean-environment reproduction, correction of packaging defects, and integrity rechecks. A scientific change requires affected reruns and a new version, not a silent patch.
- **December 10:** final versioned Group 2 package included in the all-groups release.

### Critical path and response to misses

The critical path is: one working generator and valid schema; sensor and split validity; useful full-resolution data; actual learned checkpoints; inference integration; frozen models/data; independent evaluation; clean release. Parallelize data operations, sensor validation and learning after the shared contract is stable.

If September 18 recovery misses, Crystal publishes the remaining failing commands and owner/date for each on September 19; pause competing generator development and route the team to the canonical path. If the October 9 pilot lacks a trained perception input, use the simplest trainable accepted model to restore the evidence chain and record reduced pilot scope. If November 6 production or November 13 training is forecast to miss, program leadership reallocates approved compute or removes explicitly optional G2-11S/G2-13S work. The final deadline does not justify silently relaxing data integrity, information-access, or safety requirements.

A missed performance goal requires measured diagnosis, a bounded next experiment and an explicit claim limitation. A missing output, fake placeholder metric, leaked test set or nonreproducible run cannot be treated as an acceptable negative research finding.

## 8. Publication layout and evidence checklist

Develop in personal Git Temu clones using reviewed branches. Execute into unique private scratch attempts or authorized team run directories. Publish versioned source through the existing project process and publish datasets to `/data/shared/datasets/jwst_synth_v<version>/`; publish model packages in a documented Group 2 model subdirectory and cross-reference the Group 3 checkpoint index. Do not edit Group 1's frozen weeks 1 to 6 artifacts. Use existing project publication permissions; the paths in this plan are intended project outputs, not claims that files were created on the workstation during plan drafting.

Every accepted task links to:

- Its objective, hypothesis, input hashes, resolved configuration, random seed hierarchy and environment version.
- The reusable package/command and the authoritative notebook source, with a clean-kernel executed review artifact outside source control where project policy requires it.
- Slurm job IDs and terminal states, elapsed compute, valid output counts, failures/retries, checkpoint and resume information.
- Actual predictions and labels, units and metric definitions, acceptance thresholds, measured results and confidence intervals where appropriate.
- Output manifest, data/model cards, license/provenance, recipient compatibility test and recorded next decision.

Machine Learning flow tracking is an optional authenticated mirror under the updated kickoff and D-112-era evidence rules. Complete local run artifacts and scheduler evidence are mandatory. Lack of an optional tracking mirror does not turn a valid experiment into failure, and a tracking entry does not replace missing data or model outputs.

The renderer nomenclature requires special care. NVIDIA’s current documentation identifies both RTX Real-Time 2.0 and RTX Interactive modes as path-tracing-based. Preserve the kickoff’s rasterized-to-path-traced task identifiers, but name the actual experiment fast-to-reference rendering when no true rasterizer is present in the pinned stack. [NVIDIA renderer overview](https://docs.omniverse.nvidia.com/materials-and-rendering/latest/rtx-renderer.html)

## 9. Source traceability and interpretation

This plan is grounded in the attachments supplied on September 12:

- `implementation_plan_kickoff(20260912-201307).md`, sections 2, 4, 5, 7, 9 and 10: original task identities, named owners, schema fields, dataset and metric floors, experiment discipline and publication interfaces.
- `group_status_review_2026-08-31.pdf`, especially sections 5, 7, 8 and 10: historical Group 2 generation, schema, validation, notebook and workspace gaps. The user's September 12 update controls current priority and Group 1 completion status.
- `digital_twin_plan_original_main(5).md`, sections 1 and 2: scene contract, publish gate, level-of-detail fidelity, regression, reconstruct-from-raw and substitute-target obligations that downstream benchmarking must consume.
- `decisions(20260912-201500).md`, D-112 and D-160 through D-180: single-user acceptance changes, Roman material/geometry limitations, target-specific shape policies, and reported Roman publication. These are supplied project records, not independent verification of live artifacts.
- `README(20260912-201308).md`, sections 5 and 11 to 13; `student_README(1).md`; `GPU_parallelism.md`; `START_HERE.md`; and `CONTRIBUTING.md`: data provenance, pilot channels, explicit sensor proxies, fixed-seed and resource evidence, current source/workflow conventions, and hardware-policy conflicts requiring a live check.

Numerical targets added in this plan are proposed starting targets, not reported accomplishments. The research must report measured shortfalls and uncertainty. The final benchmark establishes reproducibility and validity within documented simulated conditions; broader mission applicability is a research question to test with additional real instrument and flight evidence.
