# Group 3: Autonomous Inspection Project Plan

**Program:** Physical Artificial Intelligence (AI) for Autonomous Spacecraft Simulation and Inspection.  
**Planning baseline:** September 12, 2026. **Recovery begins:** September 14, 2026.  
**Final policy freeze:** November 13, 2026. **Results freeze:** November 30, 2026.  
**Content complete:** December 4, 2026. **Final release:** December 10, 2026.  
**Delivery owner:** David W. Trott.  
**Companion plans:** [All groups](all_groups_project_plan.md), [Digital twin](group1_digital_twin_project_plan.md), [Benchmark](group2_benchmark_project_plan.md).

NASA refers to the National Aeronautics and Space Administration. RTX is NVIDIA's renderer product branding; actual rendering algorithms are identified in the experiment manifest.

## 1. What Group 3 must deliver

Deliver a reproducible autonomous inspection system that uses measurements to estimate its situation, chooses what to inspect next, physically flies to that observation, evaluates the resulting evidence, and changes its plan when new information warrants it. The primary study target is the James Webb Space Telescope (JWST); the Nancy Grace Roman Space Telescope is the required second-target transfer test. A target adapter must carry geometry, frames, constraints, sensors, and mission parameters so another telescope can be evaluated without rewriting the environment or scoring code.

The inspector is a simulated microsatellite with six degrees of freedom: three positions and three orientations. It must obey translational and rotational dynamics, actuator limits, sensor timing, uncertain estimates, telescope keep-out geometry, illumination restrictions, and finite resources. Inspection ends with a machine-readable report and evidence that an operator can use to plan further observations or assess mission readiness.

The required learned capability is **measurement-conditioned mission adaptation**. A trained model must turn visual evidence and telemetry into a different next viewpoint, dwell time, retreat, or reacquisition action. Learned segmentation displayed over a predetermined flight path does not meet this requirement. A successful script remains an essential reference and demonstration teacher, but it does not constitute the final autonomous result.

The release is a research benchmark and mission rehearsal package with quantified simulation validity. It supports inspection and assessment before a servicing decision. Docking, capture, contact dynamics, telescope reboost execution, and flight qualification require additional mission-specific work and are outside the December inspection release. Conclusions must distinguish simulated performance, transfer across simulated targets, external dataset transfer, and any real sensor evidence. An attractive rendered rollout is not evidence of real-world reliability.

### What is retained and what is added

All fourteen original task identifiers and titles are retained verbatim in section 8. Their existing work remains useful. Their windows, explanatory steps, evidence requirements, and interfaces are expanded. New tasks G3-15 through G3-24 fill the missing recovery, mission contract, state estimation, curriculum, learned planning, fault response, second-target evaluation, compute, reporting, and release work.

G3-10S retains its original stretch title for historical traceability. Its optional research extension is a more expensive end-to-end image policy. The minimum learned, sensor-driven closed loop is now a required deliverable under G3-17 and G3-19. It cannot be removed by deferring the stretch task.

## 2. Current status and the recovery decision

The August 31 report found useful mechanics, fourteen passing scripted/trajectory unit tests, and some checkpoint/resume evidence. It also found that the active Group 3 package lacked a completed formal gate, a shared metrics implementation, published learned checkpoints, and a rasterized-to-path-traced evaluation artifact. The scripted run reached only eight completed episodes of the required hundred before its scheduler limit, and produced no final gate record. Some useful Isaac Lab work was in an audit scratch tree rather than the active package.

The September 12 owner update is the current management status: Group 3 has not updated its task evidence and is working outside a coherent task plan. This plan therefore starts with evidence reconciliation and a concrete recovery sprint. It does not infer that nobody has written code, and it does not assign a completed status to an unverified result.

The attached September decision log records newer Digital Twin publications, including Roman assets and calibrated flight stages. Group 1 is current through weeks 1 to 6 according to the owner. Group 3 must consume the latest **published, verified** interfaces rather than assuming those assets still need to be created. Referenced workstation paths are inputs to verify when execution begins; this planning revision has not inspected the live workstation.

By September 18, every Group 3 member must have one owned deliverable, a dated next result, and an evidence path. Existing useful code is mapped into the task that needs it; unrelated exploratory work is parked as an explicitly optional study. Historical failures remain in the record. A job being submitted, a screenshot, a copied example, or an unexecuted notebook cannot close a task.

Decision D-112 in the attached decisions log removes mandatory multi-person acceptance for report review and reproduction. The reviewers named below provide technical feedback; completion is determined by the artifact checks. Review assignments do not create a new approval gate or reinstate reciprocal cross-group audits. Optional MLflow tracking also cannot invalidate otherwise complete local run evidence.

## 3. Team responsibilities and working rhythm

- **David W. Trott** owns delivery, experiment design, statistics, the failure report, and Group 3 contributions to the paper. He resolves priority conflicts and maintains the critical path.
- **Jonathan Cirone** owns the scripted reference, safety controller, operations constraints, and the controller-to-actuator boundary. He maintains the credibility gate.
- **Haibin Zhang** owns motion, coordinate frames, independent dynamics comparisons, trajectory metrics, and the resource accounting analysis.
- **Gwen Sarapata** owns behavior cloning, the observation-to-belief adapter, learned adaptive inspection, and exported mission rollouts.
- **Christian Coffrant** owns Isaac Lab training, Proximal Policy Optimization, reward and curriculum experiments, training operations, and resource profiling.
- **Justin Wei** owns paired evaluation, observation timing evidence, evaluation manifests, condition matrices, and raw result exports.

Each owner posts a short task record every working Tuesday and Friday: completed artifact, current metric, next artifact/date, dependency, and blocker. David checks the record against the task cards. A blocked owner switches to the named support activity: analytic tests, frozen-schema adapters, demonstration processing, failure analysis, or documentation. A prototype may run on bounding geometry or schema-valid fixtures while its producer works, but final mission acceptance uses the converged assets and trained perception package.

On September 14 to 18, the group holds a fifteen-minute daily recovery check. From September 21 onward, keep one integration review and one scientific results review each week. Demonstrate a causal observation-to-action change at integration reviews, and inspect learning curves or paired results at scientific reviews. Logs record findings rather than meeting attendance.

## 4. The system to build, explained for data scientists

### 4.1 The observation, belief, decision, and control layers

An observation is what the spacecraft could measure at a particular time. A belief is its current estimate plus uncertainty, assembled from those imperfect measurements. A mission policy chooses the next useful inspection action from that belief. A controller converts the chosen action into forces and torques the vehicle can execute.

1. **Observe.** Read camera frames, range measurements, inertial measurements, attitude estimates, and available spacecraft health telemetry. Each record has acquisition time, delivery time, unit, frame, validity, uncertainty, and provenance. Cooperative telescope telemetry is included only in scenarios that explicitly provide it.
2. **Estimate.** Fuse visual relative pose and range with an inertial motion estimate. Maintain a surface inspection map containing observed areas, damage hypotheses, uncertainty, age of evidence, and the next useful viewing directions. Missing channels remain missing.
3. **Choose.** A learned policy chooses a reachable next viewpoint, sensor pointing, dwell, revisit, or retreat. It consumes estimated state, uncertainty, available telemetry, evidence history, and the remaining resource budget.
4. **Constrain and execute.** A deterministic safety layer checks the requested maneuver against geometry, braking distance, uncertainty margin, pointing restrictions, actuator capability, and fuel reserve. A low-level controller tracks the accepted maneuver using estimated state. Every alteration or rejection of a learned action is logged.
5. **Assess.** Record whether the new measurement confirmed, contradicted, or failed to resolve a hypothesis. Update the belief and generate an evidence-linked operator report.

The safety layer is part of the deployed architecture, but its intervention rate must be reported. A policy that proposes unsafe actions at every step while the controller continually rescues it has not learned successful inspection.

### 4.2 Model choices and why they are here

- **Perception models, supplied by Group 2:** trained component segmentation, relative pose, visual damage detection, and a temporal anomaly model for supported telemetry. Group 3 integrates their outputs and evaluates their consequences for flight. It does not silently substitute true masks, true damage locations, or perfect poses.
- **State estimator, built by Group 3:** begin with an error-state extended Kalman filter. This is a recursive model that predicts motion and corrects the prediction using noisy measurements while tracking covariance, a numerical description of uncertainty. A recurrent learned residual or learned observation encoder may be added only if its value is measured against the filter baseline.
- **Behavior cloning:** supervised learning from accepted expert demonstrations. The inputs are the same deployable observations or beliefs the learner will receive; the target is the teacher's next action. Training loss is diagnostic; held-out mission performance decides whether it works.
- **Dataset Aggregation:** when the cloned policy drifts into states missing from its original demonstrations, run the learner behind the safety controller, ask the expert what should be done in those states, add those examples, and retrain. This addresses the distribution shift created by the learner's own actions. The method is grounded in the [original Dataset Aggregation study](https://proceedings.mlr.press/v15/ross11a.html).
- **Proximal Policy Optimization:** reinforcement learning that repeatedly collects rollouts and updates the policy using a clipped objective. First reproduce the retained state-observation task; then use it to improve the learned next-view policy. Compare a cloned warm start with random initialization at matched environment steps and compute. The algorithm choice follows the [original Proximal Policy Optimization paper](https://arxiv.org/abs/1707.06347), while architecture and budgets are project design decisions.
- **Optional richer image policy:** compare a compact recurrent image encoder against the feature-based policy only after the core learned closed loop works and rendering throughput is measured. A large language model or a foundation-model adapter is not a prerequisite for flight control or publication.

The deployable actor is the model selecting actions during evaluation. The training critic estimates the value of actions while learning. Ground-truth simulator state may supervise labels, a privileged teacher, or an explicitly documented training critic. Those channels must be absent from the deployed actor and its estimator. Report a separate oracle track when testing perfect information.

### 4.3 Physics and demonstration code need different validity labels

The source Pilot example is useful for learning the software. Its accelerated time, bouncing collisions, idealized inertial outputs, and illustrative radiation or impact events are not the research configuration. The research runner must use a physical simulation clock with no arbitrary time warp, terminate and score contact, calibrate measurements, and disclose environmental model validity. Faster-than-wall-clock simulation is desirable; changing the physical passage of time inside force, sensor, exposure, and controller equations is a different operation.

JWST proximity motion must be tied to a suitable Sun-Earth second Lagrange point (L2) reference trajectory, consistent with [NASA's description of Webb's orbit](https://science.nasa.gov/mission/webb/orbit/). The old Clohessy-Wiltshire formulation is a useful circular-orbit teaching approximation. Agreement between PhysX and fourth-order Runge-Kutta integration of those same equations verifies numerical implementation, not suitability for JWST's environment.

G3-05 therefore adds a double-precision, ephemeris-driven Sun-Earth-Moon reference calculation, appropriate differential gravitational acceleration, and a solar radiation pressure sensitivity study. Compare the fast local environment to that independent reference over the declared separation, duration, and epoch envelope. A validated local linearization may be used for fast training; its error envelope and omitted forces must be published. Treat uncalibrated mass, inertia, reflectivity, thrust, thermal, and radiation values as scenario assumptions with ranges, not measured telescope or microsatellite truth.

Use a local origin for the rendered and rigid-body scene so small relative motion is not lost in astronomical coordinate magnitudes. Pin the reference frame, reference center, quaternion convention, epoch, and time scale at every interface. Transform position and velocity correctly when frames rotate; a velocity transform needs the frame-rate terms. The implementation reference is the Jet Propulsion Laboratory SPICE toolkit, named for Spacecraft, Planet, Instrument, C-matrix, and Events, particularly its [reference-frame documentation](https://naif.jpl.nasa.gov/pub/naif/toolkit_docs/C/req/frames.html), with time conversion governed by the [SPICE time documentation](https://naif.jpl.nasa.gov/pub/naif/toolkit_docs/C/req/time.html).

## 5. Mission, measurement, and acceptance contract

### 5.1 Proposed research mission envelope

The values below are **proposed research settings**, not flight-certified limits. David, Jonathan, Haibin, and the Group 1 and Group 2 contract owners must reconcile them in the September development pilot and freeze the chosen configuration on September 25. Every limit must carry its source or assumption, unit, scope, and uncertainty. Mission conditions are selected for observability and physical feasibility, not to make a trained policy pass.

- Start outside the target's authored keep-out volume; approach through an allowed corridor; acquire relative navigation; survey reachable mirror, shield, structure, and bus regions; select uncertain or suspect regions for closer inspection; retreat to a declared safe terminal condition.
- Use an initial thirty-minute nominal mission horizon and a fifteen- to sixty-minute duration sensitivity range. Freeze the scored horizon before confirmatory experiments. Count all phases, failed approaches, aborts, and timeouts in mission outcomes.
- Propose survey stand-off of 10 to 30 metres from the relevant target surface, a 5-metre minimum geometric clearance plus estimation and stopping margins, and a 0.1-metre-per-second relative speed ceiling in the inspection region. Actual defaults depend on the inspector dimensions, force capability, target zones, field of view, and smallest resolvable defect.
- Propose a 1-metre-per-second mission delta-v allocation with 20 percent reserved for retreat. Delta-v is accumulated change in velocity due to propulsion, not the absolute velocity change between start and finish. Derive propellant use from the selected thruster model and specific impulse. Publish the selected vehicle mass, inertia, thrust, minimum impulse, torque capability, and uncertainty distributions.
- Propose physics integration at 100 hertz, control at 10 hertz, inertial measurements at 100 hertz, range at 10 hertz, attitude updates at 1 hertz, and visual survey updates at 0.2 hertz with timestamped additional close-up requests. A hertz is one update per second. Pilot tests must show this visual cadence is adequate for the allowed motion and observability. If it is inadequate, raise it and include the render cost before the freeze.
- Separate onboard compute delay from Earth communication delay. Onboard inspection cannot wait for a ground command at each control step. Derive ground link light time from the epoch distance; model command acknowledgement, buffering, and outages separately. A telemetry or communication fault cannot reveal its hidden injection label to the actor.
- Encode telescope attitude, sun avoidance, thermal pointing, occlusion, sensitive surfaces, and thruster plume exclusion in the target contract. A complete 360-degree photographic tour is not assumed possible or desirable. Score against the predeclared inspectable surface set and also report the inaccessible area.

### 5.2 What must be measured, with what, and when

Every sample carries `episode_id`, `target_id`, `sensor_id`, `t_acquired_s`, `t_received_s`, `frame_id`, units, validity, and a sensor/configuration digest. `t_received_s` must be no later than the action time when the actor first uses that measurement. The episode epoch also carries Coordinated Universal Time and the ephemeris time scale needed by the propagator.

- **Relative position and attitude:** camera-based pose with range support, fused with inertial prediction; score translation error in metres, rotation error in degrees, uncertainty calibration, track loss, and reacquisition time at each delivered update. Truth is an offline scorer input.
- **Inspector acceleration and angular rate:** a calibrated inertial measurement unit with bias, noise, saturation, and misalignment. Acceleration output is specific force in the sensor frame; an ideal free-falling accelerometer does not directly output gravitational acceleration. Preserve actuator command and realized force separately for fault diagnosis.
- **Visible structure and damage:** RGB means red, green, and blue image channels. Store RGB images, exposure, camera calibration, learned masks/pose/damage confidence, and the surface projection of each observation. Depth or lidar, meaning light detection and ranging, is available only when the scenario includes a physical sensing model and range/intensity limits. Renderer depth is a label in the truth store unless an explicit sensor converts it to a measurement.
- **Spacecraft health:** sample supported bus voltage, current, battery charge, component temperature, thruster command/response, and fuel estimate at their modeled sensor cadence. Group 2 supplies temporal anomaly scores and uncertainty. Score event detection and decision consequences, including false retreats and wasted revisits.
- **Environment:** sun direction comes from the physical scenario and becomes actor input only through a declared onboard estimate or known ephemeris. Radiation counts or dose estimates require a declared detector response and a documented environmental model. An illustrative Poisson counter is tagged as an injection test and cannot support a radiation-risk finding.
- **Telescope telemetry:** use a separate cooperative channel with a clear availability mask, clock, delay, and units. An uncooperative target has no magically accessible internal temperature, health, or fault state. Report cooperative and uncooperative results separately.
- **Flight and resource safety:** record signed clearance, relative speed, stopping margin, attitude restrictions, plume intersections, fuel reserve, controller interventions, contact, and termination cause at every physics/control step, with full-rate safety records retained even if images are sparse.

The exact schema must distinguish `measurement`, `estimate`, `known_prior`, and `truth_label`. An automated firewall test removes or perturbs truth-only channels and proves that the actor's action is unchanged when all allowed observations are held fixed.

### 5.3 Definitions and proposed targets

The historical floors below remain minimum engineering gates. New model-quality targets are provisional through September 25; later feasibility tuning uses development data, never the locked test set. A failed target is reported as failed with its effect on mission claims. A measured negative result may be published, but it does not satisfy a promised successful autonomy outcome.

- **Scripted credibility:** at least 100 complete multi-seed episodes on the current scene; zero observed contact or keep-out entries; zero relative speed violations; 100 percent correct abort behavior on injected triggers; stand-off mean absolute error no more than 5 percent of commanded stand-off during the declared hold/survey intervals. Approach and retreat errors are reported separately rather than discarded.
- **Learned coverage floor:** at least 90 percent of matched scripted useful coverage, with at least five independent training seeds, held-out episode seeds, zero observed keep-out/contact entries, and 100 percent correct abort response. Evaluate behavior cloning, the state-observation policy, and the required learned sensor-conditioned policy. Do not report only the best seed.
- **Useful coverage:** area-weighted coverage of the frozen inspectable surface set, requiring line of sight, sufficient projected defect size, acceptable incidence angle, exposure/blur quality, and minimum dwell. Repeated frames of the same area cannot increase coverage indefinitely. Report geometric coverage, image-qualified coverage, and correctly interpreted damage coverage separately.
- **Learned benefit target:** at least 10 percent relative improvement over the matched scripted policy in **confirmed actionable anomaly events per fixed thirty-minute mission with a 1-metre-per-second total delta-v budget and 20 percent retreat reserve**, with the paired 95 percent confidence interval for the difference above zero. Score this primary endpoint on anomaly-present scenarios with identical eligible event sets, sensors, controller, and budgets. Report the absolute event counts and baseline denominator; a zero-baseline case uses an absolute difference rather than an undefined percentage. Correctly resolved events per actual expended delta-v is a secondary efficiency measure, with both numerator and denominator shown. The historical coverage and safety floors still apply.
- **Damage interpretation:** proposed lower 95 percent confidence bound for event recall at least 0.90 on declared resolvable damage cases, per-class F1 score at least 0.70, and upper 95 percent confidence bound for false alerts at most 0.10 per healthy mission-hour. F1 is the harmonic mean of precision and recall. Score individual defect events after a frozen duplicate-merging rule, not each frame as an independent defect. Report performance by class, size, contrast, and target component, plus the actual independent event count and healthy exposure duration. Insufficient exposure to establish the bound remains unproven.
- **Confidence:** proposed expected calibration error no more than 0.05 for reported anomaly probabilities, with a reliability plot, binning rule, and sample counts. Expected calibration error measures how closely predicted confidence matches empirical correctness. Unknown and unresolved cases must be visible in the report.
- **Pose and estimation:** provisional 95th-percentile translation error no more than 0.20 metres and rotation error no more than 2 degrees within the nominal survey envelope; monitor covariance consistency and missing-data behavior. Tighten or revise these values from the actual pointing and clearance error budget on September 25.
- **Dynamics implementation:** provisional 95th-percentile fast-versus-reference position discrepancy at most 0.10 metres and velocity discrepancy at most 0.001 metres per second over a thirty-minute mission within the declared envelope. A stricter sub-budget for integration error must be shown by step-halving convergence. Numerical agreement is separated from force-model uncertainty.
- **Responsiveness:** a valid emergency trigger reaches the safety controller within the next 0.1-second control tick plus declared sensor delivery delay. Successful retreat means reaching the safe terminal set without a constraint violation and within the reserved fuel. Invalid/stale data may require a hold, not an automatic blind approach.
- **Evaluation:** at least 100 episodes per scored policy and condition, identical initial scenario seeds across render conditions, at least five training seeds for learned policies, 95 percent confidence intervals using at least 1,000 bootstrap resamples, and paired differences computed at the mission level. Section 7 specifies the seed hierarchy and compute decision.

The hundred-episode floor alone does not establish the event-recall and false-alert confidence targets. Budget a separate healthy-exposure panel and enough positive events per asserted class/condition. With zero false alerts, a one-sided 95 percent Poisson upper bound requires approximately thirty healthy mission-hours to establish a rate below 0.10 per hour, under the stated rate-model assumptions. Mixed anomaly/healthy missions cannot contribute their entire duration to a healthy denominator. Publish positive counts, healthy exposure, clustering assumptions, and the chosen confidence procedure; increase exposure when the bounds require it.

Zero observed failures over a finite test campaign does not establish zero flight risk. Alongside the count and denominator, report a binomial confidence bound when its assumptions hold; for example, zero failures in 100 independent episodes leaves an approximate 95 percent upper bound of 3 percent. Repeated frames or correlated replicas cannot inflate that episode denominator.

## 6. Training curriculum and data plan

### 6.1 Curriculum stages

The curriculum increases difficulty when a validation condition is met, not when a calendar week ends. Retain a fixed easy-case validation set so progress on hard cases cannot hide regression.

1. **C0, verified stabilization, September 21 to October 2:** start in safe geometry with accurate but timestamped estimated-state fixtures, bounded velocity, and simple lighting. Learn stop, hold, attitude alignment, and retreat. Require the scripted gate and a stable cloned hold before expanding.
2. **C1, complete nominal survey, September 28 to October 9:** add target surfaces, occlusion, coverage memory, and sensor-derived relative pose. Train complete approach-survey-retreat episodes. Demonstrate the first learned sensor-to-action change by October 9.
3. **C2, anomaly-directed inspection, October 5 to 16:** randomize defect location, size, visibility, and normal confounders; add calibrated visual uncertainty and timestamped health signals. Learn when a revisit is useful and when a damage hypothesis is unsupported.
4. **C3, imperfect operation, October 12 to 30:** introduce sensor outages, glare, bias, latency, thrust uncertainty, partial actuator failure, and fuel reserve. Progress from isolated faults to the selected plausible combinations. Test the fallback controller after each addition.
5. **C4, robust JWST policy, October 26 to November 13:** train the selected configuration across the predeclared JWST development distributions and five seeds. Use the final November 6 scene/dataset release to check compatibility and finish training. Select checkpoints on validation data only.
6. **C5, locked transfer and evaluation, November 16 to 27:** run the frozen policies on held-out JWST scenarios and Roman target cases. The zero-shot Roman track receives no Roman training examples or threshold tuning; an optional adaptation track reports its separate budget and split.

### 6.2 Demonstrations and training examples

Use G3-18 to begin with at least 1,000 unique expert missions and expand toward 5,000 if validation coverage and rare-state representation require it. These are proposed counts for the data plan, not substitutes for a quality bar. At minimum, include nominal surveys, uncertain/ambiguous views, safe anomaly close-ups, sensor-loss recovery, and required aborts. Store failed and unsafe teacher rollouts for diagnostics, but exclude them from positive action labels unless explicitly training an avoidance or failure model.

Store the acquired measurement, delivered observation, estimated belief, teacher action, executed action, safety override, reward components, end state, and termination reason. A scenario manifest connects each mission to its scene, sensor, actuator, epoch, defect, and randomization parameters. Training targets must be computable from the intended policy's allowed information, except for explicitly declared oracle-teacher supervision whose deployment consequences are then tested.

Split by mission scenario family, physical defect instance, trajectory/epoch block, and target. A train/test split made by adjacent video frames leaks near-identical observations. Group 2 owns the cross-program split registry; Group 3 stores the registry digest in every rollout and checkpoint. Models, normalization statistics, confidence calibration, thresholds, and hyperparameter selection must use training or validation partitions only.

### 6.3 Reward design and learning evidence

Log individual reward terms: newly qualified surface coverage, correctly resolved damage, information gain, time, fuel, pointing quality, unsafe proposal, intervention, and terminal outcome. An information-gain reward measures reduced uncertainty, not merely increased model confidence. False confident damage, endlessly revisiting the same surface, early termination that avoids penalties, and oscillation to collect coverage rewards each need a counterexample test.

Use damage ground truth to score training reward only through a protected training/scorer boundary. The actor sees the model's belief, not the hidden reward labels. Keep success metrics independently implemented or cross-validated against the reward function so a reward bug cannot certify its own outcome.

At each checkpoint report environment transitions, unique episodes, optimizer updates, demonstration count, seed, elapsed graphics processing unit hours, model parameters, inference memory, and validation performance. Stop or redesign a run when predeclared validation learning curves plateau, collapse, or reveal reward exploitation. A long run without new learning is not evidence that the correct model has been trained sufficiently.

## 7. Evaluation and compute execution

### 7.1 Required comparison tracks

Evaluate the following at matched initial conditions and budgets: the scripted safety reference; behavior cloning; the retained state-observation Proximal Policy Optimization policy; and the learned sensor-conditioned adaptive mission policy. If the state policy consumes truth, label it as an oracle reference. If it consumes estimated state, label it accordingly and retain an oracle ablation. The optional mid-tier controller and end-to-end vision policy join only when their evidence and compute fit.

The required ablations are: learned planner versus fixed survey; visual information removed; supported telemetry removed; uncertainty removed; behavior cloning alone versus reinforcement learning refinement; nominal-only versus physical randomization training; estimated state versus oracle state; and safety intervention accounting. Run each ablation with a predeclared budget and multiple training seeds where retraining is required. A diagnostic unsafe-policy run remains in simulation, terminates on the first violation, and cannot be presented as an accepted operational policy.

The historical rasterized-to-path-traced (R2P) task name is retained, but the paper must name the renderer modes actually used. Current NVIDIA documentation describes both RTX Real-Time 2.0 and RTX Interactive modes as based on path tracing. Verify the modes exposed by the pinned project version and their settings; a mode-to-mode fidelity comparison must not be mislabeled as rasterization versus path tracing merely because the old task used that name. See [NVIDIA's RTX renderer documentation](https://docs.omniverse.nvidia.com/materials-and-rendering/latest/rtx-renderer.html).

For the paired renderer evaluation, distinguish two experiments:

- **Fixed-trajectory perception replay** renders the exact same poses under each condition to measure visual/perception sensitivity. It does not establish closed-loop flight behavior.
- **Closed-loop paired missions** start from the same scene state and exogenous scenario random streams, then let each renderer feed the actual observation pipeline and policy. Once images change actions, trajectories may diverge. Store the point of divergence, inputs, belief, actions, and metrics. Do not force later trajectories to match and then call the result closed loop.

A state-only oracle policy should have no causal renderer-induced gap when other inputs and timing are identical. Use it as a null control to detect accidental coupling. A gap caused by inference or render latency must be explicitly assigned to the timing condition; offline path tracing can be slower than real time without implying the spacecraft physically waits for the workstation to render.

Freeze an evaluation registry by October 23: primary endpoints, policy families, checkpoint selection rule, target tracks, condition cells, minimum episodes, training-seed aggregation, bootstrap unit, fault families, eligible surfaces, random streams, and exclusions. The minimum is **100 distinct held-out mission episodes per policy variant per condition**, balanced as 20 episodes for each of five independently trained seeds for a learned variant. This explicitly clarifies the kickoff's ambiguous policy unit. Pair scenario IDs across render conditions and matched policy comparisons; retain training-seed identity and compute a hierarchical mission/seed interval. One hundred episodes per individual checkpoint is an optional precision extension if the measured budget supports it. Do not multiply the apparent sample count by video frames or reuse a scenario under five checkpoints as five independent physical scenarios. Five training seeds still provide limited precision on between-training variability, which must be reported.

The core confirmatory cells are JWST nominal, JWST combined stress, Roman zero-shot nominal, and Roman zero-shot stress. Freeze the composition and physical bounds of the combined stress condition from the pilot. Wider factor sweeps remain separately labeled exploratory work unless their budget was reserved. A narrower renderer verification panel for the image-independent scripted/oracle-state controls may be preregistered, while the full primary paired matrix retains the actual perception-driven variants; report the distinction explicitly. Fixed-trajectory perception replay can cover a larger visual grid without presenting it as full closed-loop evaluation. Final test data remains closed until the November 16 run. A post-freeze repair requires a new version, disclosure, and rerun of the affected registered cells.

### 7.2 Two GPUs are capacity to schedule, not unlimited simultaneous training

Arthur verifies the actual device configuration on September 14. The supplied guides conflict on whether Multi-Instance GPU partitioning is available and active, and the current documentation reserves the second physical card for administrative work except granted windows. Capture scheduler mode, visible devices, renderer capability, per-job memory, current reservations, and actual grant windows. Two physical graphics processing units (GPUs) cannot be budgeted as continuously available until that capacity is assigned.

G3-22 measures separate rates for physics-only environment steps, observation rendering, estimator/perception inference, learner updates, trajectory storage, and path-traced episodes. Use one valid-output baseline before vectorizing environments, increasing batch size, or adding workers. Each worker owns distinct episode/seed/configuration ranges and output roots. No two jobs write the same checkpoint or repeat the same seed range unknowingly.

The October 23 forecast must include:

`evaluation GPU hours = sum over registered cells(checkpoints × episodes per checkpoint × requested frames per episode × measured seconds per frame + simulation/inference seconds) / 3600`,

with paired conditions and all five training seeds counted according to the actual registry allocation. For scale, four policy variants × four condition cells × 100 episodes × 360 visual observations would require 576,000 images in the higher-cost renderer alone for thirty-minute missions at 0.2 hertz, before extra close-ups. This is an estimate to measure, not a promised affordable workload. Add initialization, writes, uncertainty, and a 20 percent recovery reserve. Report frames actually requested by the closed-loop policy, because repeated anomaly close-ups can increase the cost. Training uses its own measured transition-rate and convergence forecast.

Plan the lanes as follows: September 14 to October 2 for recovery and pilots; October 5 to November 13 for checkpointed learning and deliberate ablations; November 16 to 27 for priority confirmatory evaluation; November 30 for analysis; December 7 to 9 for reproduction and bounded reruns. Group 1 and Group 2 supply the October 23 content candidate used for full generation, with formal compatible scene/data manifest freeze November 6. A scene change that affects generated data must trigger the corresponding regeneration and a new manifest; a November scene must not silently invalidate the dataset. Generation and training windows are coordinated with Group 2. Evaluation takes priority over optional cinematic work.

Every long job has a unique run root, periodic checkpoint, heartbeat, resumed optimizer and random-state test, failure diagnosis, and terminal scheduler record. Monitoring owners are Christian for training and Justin for evaluation; Jonathan and Gwen are the respective backups. November 23 to 27 requires named unattended-run checks and an explicit Thanksgiving coverage rota. If the measured campaign does not fit, David and Arthur settle compute windows and the uncommitted exploratory matrix before October 23. Do not shrink committed episode counts, image resolution, or safety evidence silently.

## 8. Original tasks, preserved and expanded

Each card gives an accountable owner, support, technical reviewer, dates, dependencies, goal, method, deliverables, completion test, and dated handoff. All dates are in 2026. Reviewers are advisory under D-112; artifact evidence closes the task. Task windows include verification and handoff, not just code completion.

### G3-01 Isaac Lab Task Port and Throughput (Baseline)

**Owner:** Christian Coffrant. **Support:** Gwen Sarapata. **Reviewer:** Justin Wei.  
**Revised window:** September 14 to 25; preliminary usable port September 18. **Dependencies:** G3-15 code reconciliation, G3-16 contract, Arthur's September 14 device verification.

**Goal:** turn the existing free-flyer work into an actual registered, trainable Isaac Lab task in the active published source package.

**Work:** identify which audited code executes actual PhysX versus a numerical stub; retain both with explicit names. Implement deterministic reset, action scaling, measurement delivery, reward, termination, and truncation. Register the task and configuration. Disable arbitrary Pilot time warp in research mode. Run headless through Slurm, save a learner checkpoint, interrupt at a controlled point, resume, and prove that optimizer, normalization, random state, and episode assignment were restored. Measure 1, 8, and the highest feasible vectorized environment count without changing task physics or output requirements.

**Deliverables:** active task module, environment/schema documentation, smoke checkpoint, restart evidence, throughput/resource report, and source/environment digests. The report separates startup, warm-up, environment steps, observation frames, and learner updates.

**Completion:** a fresh documented launch trains the inspection task, not just Cartpole; all declared state/action units and reset/terminal cases pass; a resumed run completes without duplicated output; measured rates and peak memory size G3-07. Full local evidence is sufficient if MLflow is unavailable.

**Handoff:** usable task and config to Jonathan, Haibin, and Gwen by September 18; validated training and resume package to G3-07/G3-22 and David by September 25.

### G3-02 Scripted Mission Baseline and Credibility Gate (Baseline)

**Owner:** Jonathan Cirone. **Support:** Haibin Zhang. **Reviewer:** David W. Trott.  
**Revised window:** September 14 to 25; maintenance through November 13. **Dependencies:** G3-01, G3-03, G3-16, current published scene/zone contract.

**Goal:** prove that the environment can execute a complete physically feasible inspection safely before interpreting learned-policy performance.

**Work:** preserve the existing mission phases and tests. Repair the timed-out gate runner with per-episode checkpoints and a batch allocation sized from measured duration. Implement approach, hold, survey, evidence-driven scripted close-up reference, and retreat. Use surface-based clearance and braking margins rather than an arbitrary target center radius. Add collision, near-miss, fuel reserve, stale-navigation, and actuator-loss cases. The scripted reference receives the same noisy observations as the learned policy in fair comparisons; a separate oracle teacher is clearly labeled.

**Deliverables:** controller configuration, scenario/trigger manifest, at least 100 completed episode records, final gate machine-readable report, summary plots, and failed-case evidence.

**Completion:** all historical scripted gate bars in section 5.3 pass, including zero contact/keep-out/speed violations. The September 25 result is the recovered gate on its recorded current scene/configuration and provisional dynamics; it establishes no L2 physical-validity claim. After the October 2 validated dynamics, operations constraints, inspector, and sensor interfaces are adopted, rerun the full hundred-episode gate before the October 9 learned integration milestone. A timeout or missing final gate record fails. Re-run the gate after each subsequent scene, dynamics, sensor, or actuator upgrade, within five working days of adoption, with the final-scene regression completed by November 13. Each gate records all adopted interface versions.

**Handoff:** first recovered controller and partial measurements to Gwen by September 18; recovered configuration gate and explicitly provisional demonstration teacher to G3-18/G3-06 by September 25; physically validated current-configuration gate after October 2 and before October 9. Provisional demonstrations carry their dynamics version and must be regenerated or qualified against the validated environment before supporting physical-validity claims. No learned headline claim precedes the applicable current-scene gate.

### G3-03 Trajectory Analytics and Coverage Metrics (Baseline)

**Owner:** Haibin Zhang. **Support:** Justin Wei. **Reviewer:** Jonathan Cirone.  
**Revised window:** September 14 to 25; maintained through November 30. **Dependencies:** G3-16 mission surfaces, existing fourteen tests, G3-02 rollout format.

**Goal:** make “the inspector completed its job” a precise, shared calculation.

**Work:** define surface-weighted geometric, image-qualified, and correctly interpreted coverage; visibility, incidence, projected resolution, dwell, revisit, stand-off, clearance, relative-speed, path length, and delta-v metrics. Add analytic fixtures for full visibility, half occlusion, repeated views, glare-disqualified views, timeouts, and changing targets. Use the same versioned metric definitions in training diagnostics and evaluation while independently checking key calculations against simple known cases. Report mission phases and inaccessible surface denominator explicitly.

**Deliverables:** importable metrics package, schema, metric dictionary with units/denominators, fixtures and validation report, and an executed trajectory analysis notebook/source with linked run evidence.

**Completion:** known-geometry coverage cases agree with expected area within a proposed 1 percent discretization tolerance; fuel/clearance/speed checks resolve injected violations; repeated observations cannot manufacture extra unique coverage; G3-02 and G3-08 produce the same metrics for the same rollout.

**Handoff:** draft metric contract to Group 2's Crystal Huang and Yi-wei Liu on September 18; frozen v1 to all Group 3 owners and Group 2 by September 25. Changes thereafter require versioned recomputation of affected results.

### G3-04 Operations Constraints Module (Baseline)

**Owner:** Jonathan Cirone. **Support:** Christian Coffrant. **Reviewer:** Haibin Zhang.  
**Revised window:** September 21 to October 2; stress evidence through October 23. **Dependencies:** G3-01, G3-16, Group 1 inspector mass/thruster/zone parameters, Group 2 timing presets.

**Goal:** make every policy operate a finite, imperfect spacecraft instead of an unconstrained force generator.

**Work:** map commanded wrench, meaning force and torque, to feasible individual thruster commands using the mounted actuator geometry. Add saturation, minimum impulse, actuation delay, dead bands, fuel depletion, and configurable failures. Separate reaction-wheel torque, if modeled, from translational thrusters and include momentum limits. Model ground communication independently from onboard sensing and compute. Enforce plume exclusion, target sun/thermal pointing rules, braking clearance, and reserve-fuel retreat. Add one constraint at a time and keep before/after metrics.

**Deliverables:** actuator/resource/timing module, vehicle parameter card, constraint configuration, analytic single-burn and paired-thruster tests, control intervention log, and gate regressions.

**Completion:** integrated impulse and delta-v agree with analytic constant-mass cases within a proposed 1 percent; variable-mass cases use the declared propulsion model; no command exceeds actuator limits; observation delay never reveals future samples; the scripted credibility gate remains green within the feasible envelope. Infeasible mission configurations fail preflight with a reason.

**Handoff:** prototype actuator/latency interface to G3-06/G3-07 on September 25; validated module to all policy owners and Group 2 temporal-fault owners by October 2; stress condition report to Justin by October 23.

### G3-05 Relative Dynamics in the Ephemeris Frame (Baseline)

**Owner:** Haibin Zhang. **Support:** Jonathan Cirone; Michal Maciejewski as Group 1 interface contact. **Reviewer:** David W. Trott, with an orbital-dynamics specialist role unassigned if specialist review is needed.  
**Revised window:** September 14 to October 2; final-scene regression November 9 to 13. **Dependencies:** G3-16, ephemeris source manifest, published Group 1 mission frames/flight-stage interfaces.

**Goal:** retain the relative-dynamics task while correcting the old assumption that circular-orbit Clohessy-Wiltshire motion automatically models JWST L2 operations.

**Work:** verify the actual epoch, trajectory coverage, origin, time scale, frame orientation, and interpolation of supplied ephemerides. Implement an independent double-precision reference for local relative motion from suitable Sun, Earth, and Moon gravitational contributions; include differential solar radiation pressure or document its bounded sensitivity. Compare local linearized and full-reference dynamics over the separation/duration grid. Use calibrated body/sensor frames and declared inertias. Separate frame-adapter, numerical-integration, ephemeris-interpolation, and omitted-force errors. Keep the old circular-orbit formulation as a labeled teaching/ablation mode.

**Deliverables:** reference propagator, fast-environment adapter, frame/time guide, force-model inventory, convergence and sensitivity notebook, validity envelope, and regression fixtures.

**Completion:** section 5.3 discrepancy targets pass within the declared envelope; out-of-envelope use is rejected or explicitly scored separately; frame round trips, force/torque signs, free drift, and known burns pass; a second integrator of identical approximate equations is not the sole validity evidence. All approximation parameters and uncertainties are published.

**Handoff:** frame/time proposal to Michal and Group 2 by September 18; validated adapter and error budget to Christian/Gwen/Justin by October 2; final compatibility record November 13.

### G3-06 Behavior Cloning Baseline (Baseline)

**Owner:** Gwen Sarapata. **Support:** Haibin Zhang. **Reviewer:** Christian Coffrant.  
**Revised window:** September 28 to October 16; final compatible checkpoints by November 13. **Dependencies:** gate-green G3-02, demonstration dataset G3-18, observation contract G3-17.

**Goal:** train the first learned policy from good demonstrations and establish where imitation succeeds or compounds errors.

**Work:** train a compact multilayer perceptron on estimated-state features first, then a recurrent belief-based next-view policy using the same deployed observation boundary. Normalize from training data only. Compare action prediction loss with actual mission outcomes. Stratify by mission phase so easy holding samples do not dominate. Include recovery actions and rare abort examples. Run a Dataset Aggregation iteration if the learner repeatedly leaves the demonstration distribution; log the number of new expert labels and their provenance.

**Deliverables:** demonstration manifest/digest, architecture and configuration, five-seed checkpoints, training/validation curves, inference adapter, held-out rollout comparison, and model card.

**Completion:** at least 90 percent of matched scripted qualified coverage, zero observed keep-out/contact entries, and 100 percent correct abort behavior on held-out scenarios. Failed seeds remain reported. The learned actor passes the truth firewall, and final evaluation inputs match its training observation schema.

**Handoff:** small cloned pilot to G3-19/G3-09 by October 9; five-seed baseline package and error analysis to Christian/Justin by October 16; final checkpoint hashes to evaluation registry by November 13.

### G3-07 PPO on State Observations, Multi-Seed (Baseline)

**Owner:** Christian Coffrant. **Support:** Gwen Sarapata. **Reviewer:** David W. Trott.  
**Revised window:** September 28 to November 13; physics-correct sweeps start after October 2. **Dependencies:** G3-01/03/04/05, G3-17 estimated-state adapter, G3-22 compute forecast.

**Goal:** retain the planned Proximal Policy Optimization baseline and measure whether interaction improves behavior beyond imitation.

**Work:** reproduce a short pilot, then tune only on development scenarios. Compare cloned and random starts at matched transition budgets. Use the curriculum in section 6 and log every reward component. Train at least five independent seeds for the selected configuration. Separate oracle-state training/evaluation from noisy estimated-state training/evaluation. Evaluate held-out validation missions at fixed intervals, save best-by-validation and final checkpoints, and stop or redesign collapsed runs using the predeclared rule.

**Deliverables:** training/reward configurations, multi-seed launch matrix, transitions and compute ledger, checkpoints with normalization/optimizer state, learning curves, safety-intervention curves, reward exploitation tests, and model cards.

**Completion:** the historical learned-policy floors pass on held-out scenarios for the declared observation track; all seeds and confidence intervals are reported; checkpoint/resume and inference export work. An oracle-state result cannot serve as the final sensor-driven autonomy result, and additional GPU time without convergence evidence cannot close the task.

**Handoff:** pilot and reward diagnosis to Justin/Gwen on October 9; selected architecture and training budget on October 23; candidate policies November 6; frozen five-seed checkpoints to G3-12 on November 13.

### G3-10S Vision-in-the-Loop Policies (Stretch)

**Owner:** Gwen Sarapata. **Support:** Christian Coffrant; Chi Chun Siu for sensor interface. **Reviewer:** Justin Wei.  
**Revised window:** October 12 to November 13; go/defer decision October 23. **Dependencies:** mandatory G3-17/G3-19 closed loop, validated Group 2 sensor presets, G3-22 render throughput.

**Goal:** extend the required feature-based learned mission policy with a stronger end-to-end or jointly fine-tuned visual policy if evidence and compute justify it.

**Work:** measure image acquisition, encoder, learner, and storage costs before any sweep. Compare frozen Group 2 image features with a compact recurrent image encoder and, if justified, partial encoder fine-tuning. Retain temporal context, sensor masks, latency, and uncertainty. Record visual input resolution and how it relates to the full-resolution benchmark products. This experimental input choice must be frozen and disclosed; it cannot silently change the required dataset resolution.

**Deliverables:** throughput study, architecture/feature interface, comparable multi-seed learning curves, selected checkpoints, and an ablation against the required feature-based policy.

**Completion:** throughput is measured before scheduling; the vision policy meets the same mission safety and coverage floor on held-out cases; it uses actual rendered measurements in the loop; the comparison reports its additional compute and uncertainty. If deferred, publish the decision and completed throughput study. G3-19 remains required.

**Handoff:** costed proposal to David/Arthur by October 16; inclusion decision to Justin by October 23; accepted checkpoints to G3-12 by November 13.

### G3-11S Mid-Tier Baseline: MPC or Visual Servoing (Stretch)

**Owner:** Jonathan Cirone. **Support:** David W. Trott. **Reviewer:** Haibin Zhang.  
**Revised window:** October 5 to 23; optional final compatibility through November 13. **Dependencies:** G3-02/04/05/17; pilot failure evidence.

**Goal:** add a meaningful stronger conventional controller between the fixed scripted reference and the learned policy when it answers a concrete research question.

**Work:** choose either model predictive control, which optimizes a short future motion plan repeatedly under constraints, or visual servoing, which adjusts motion from visual alignment error. Record the choice by October 9 and why observed failure modes justify it. Use the same vehicle, sensor estimates, scene, resource limits, and metrics. Make infeasible optimization or lost visual tracking fall back to the existing safe hold/retreat path. Keep solver cost and iterations in the timing record.

**Deliverables:** controller implementation/configuration, choice memo, solver/inference timing, paired validation rollouts, and inclusion/defer decision.

**Completion:** pass the same current-scene scripted credibility gate and produce a distinct comparison point. A nominal gain obtained by giving this controller perfect state while another receives noisy images is reported only as an oracle comparison. If the optional baseline is skipped, explain which question remains unanswered.

**Handoff:** method choice to David/Justin October 9; comparable controller and evidence October 23; final frozen controller digest, if included, November 13.

### G3-08 R2P Paired Harness v1 (Baseline)

**Owner:** Justin Wei. **Support:** David W. Trott. **Reviewer:** Haibin Zhang.  
**Revised window:** September 14 to October 16; initial harness September 25. **Dependencies:** G3-03 metrics, G3-16 scenario schema, published render sidecar conventions.

**Goal:** produce a trustworthy comparison in which renderer changes can affect observations and learned decisions, with every other intended factor controlled.

**Work:** implement both fixed-trajectory perception replay and independent closed-loop paired missions. Partition random streams into initial conditions, faults, sensing noise, and policy sampling. Pin renderer, materials, exposure, sampling, denoiser, hardware, and sensor pipeline. Store frame requests and delivery times. Check that the state-only null control matches when timing and observations are identical. Once a visual policy changes its action, allow trajectories to diverge and preserve the causal trace.

**Deliverables:** batch runner, pair manifest, stable episode/step/observation/decision exports, renderer sidecars, schema validation, null-control test, and a sample result package.

**Completion:** the same-seed pair has matching initial state and exogenous conditions; replay and closed-loop outputs are distinguishable; the first action divergence traces to a documented observation/timing difference; no hidden actor access to ground truth exists; a clean headless run exports complete metrics and terminal state.

**Handoff:** schema-valid runner to all policy owners September 25; perception-only paired pilot to Group 2 October 9; genuine perception-action paired pilot to David and Group 2 by October 16.

### G3-09 R2P Pilot Study (Baseline)

**Owner:** Justin Wei. **Support:** David W. Trott. **Reviewer:** Yi-wei Liu as Group 2 methods contact.  
**Revised window:** October 5 to 23. **Dependencies:** G3-08, G3-06/07 pilots, G3-19 learned pilot, Group 2 early/final perception interfaces.

**Goal:** learn which physically meaningful conditions change results and how much the confirmatory campaign will cost.

**Work:** run at least 100 episodes per included pilot policy/condition, initially on development scenarios. Include the state-only null control and the learned sensor-conditioned policy. Test a manageable selection of glare/material, sensor noise/delay, occlusion, anomaly, and actuator/health conditions. Compute paired mission-level confidence intervals; compare effect sizes and failure mechanisms; measure seconds per observation and completed episode. Freeze the primary result, comparison policies, condition matrix, sample allocation, and capacity by October 23.

**Deliverables:** pilot report, raw paired records, confidence-interval code, effect-size ranking, cost forecast with recovery reserve, and the Decision Point 4 evaluation registry.

**Completion:** at least one real observation-to-action path is tested; the null control is explained; David verifies interval construction and sampling unit; every proposed final matrix cell has a budget and a reason. A measured null gap is a valid pilot result and must not be replaced with a scripted claim of robustness.

**Handoff:** integration pilot findings to all groups October 16; locked evaluation matrix and compute reservation request to David/Arthur/Crystal October 23.

### G3-12 Full R2P Evaluation (Baseline)

**Owner:** Justin Wei. **Support:** David W. Trott and Christian Coffrant. **Reviewer:** Haibin Zhang.  
**Revised window:** November 16 to 30; execution complete November 27. **Dependencies:** November 6 scene/dataset freezes, November 13 checkpoint freeze, current-scene gate, G3-09 registry, G3-21 Roman adapter.

**Goal:** deliver the locked quantitative comparison of learned inspection, scripts, renderer fidelity, and second-target transfer.

**Work:** execute the registered policy/condition/seed matrix on held-out scenarios. Preserve failed starts, safety terminations, timeouts, and incomplete artifact reasons. Run required ablations and Roman cases under their declared protocols. Monitor unique completed missions and retained data, not just active jobs. Aggregate confidence intervals hierarchically over training seeds and mission scenarios; report per-condition denominators, paired effects, absolute mission quality, false alerts, intervention rate, latency, and fuel.

**Deliverables:** complete episode and step records, policy/scene/sensor digests, machine-readable result tables, comparison figures, confidence intervals, failures inventory, and a registry completeness report.

**Completion:** every registered cell meets its episode floor or is explicitly marked incomplete; all required mission outcomes and renderer conditions are represented; training/test separation is verified; every figure/table cell can be regenerated from retained records. Claim scope is limited by any failed safety, learned-benefit, perception, physics, or transfer gate. Missing or failed cells are never replaced with successful-looking example clips.

**Handoff:** execution records to David and Group 2 failure analysis by November 27; frozen result tables, statistics, and evidence catalog to all-group publication tasks by November 30.

### G3-13 Failure Taxonomy and Policy Comparison Report (Baseline)

**Owner:** David W. Trott. **Support:** whole Group 3. **Reviewer:** Justin Wei for traceability; Group 2 published failure report supplies the cross-reference.  
**Revised window:** November 16 to December 4. **Dependencies:** G3-12, G3-20, G3-24, Group 2 robustness report.

**Goal:** explain the physical and statistical causes behind the results so another team can use the benchmark to improve a mission.

**Work:** define failure categories from observed evidence, including pose loss, glare/blur, unobservable damage, delayed telemetry, estimator inconsistency, unsafe action proposal, actuator limits, fuel-limited coverage, incorrect alert, and inability to reacquire. Distinguish proximate symptom from plausible cause and experimentally supported cause. Use matched counterfactual replays for strong causal claims. Quantify policy comparisons, training-data efficiency, compute, target transfer, and material limitations.

**Deliverables:** report, taxonomy schema, counted examples, evidence-linked clips, tables/figures with source queries, and a claims-to-artifacts register.

**Completion:** every reported class has a quantitative signature and example records; every number resolves to retained data; the report states missed targets and uncertainty; cross-reference to Group 2 resolves to their published artifact. D-112 permits a single-user artifact audit and does not require a joint meeting or non-author sign-off.

**Handoff:** report outline with preliminary categories to the paper editor November 20; final numbers November 30; complete Group 3 methods/results/failure narrative and clips to all-group paper/video tasks December 4.

### G3-14S Coverage-vs-Fuel Pareto (Stretch)

**Owner:** Haibin Zhang. **Support:** David W. Trott. **Reviewer:** Justin Wei.  
**Revised window:** November 16 to 27; analysis by November 30. **Dependencies:** frozen metrics, G3-12 registered resource conditions; added runs require October 23 inclusion.

**Goal:** show an operator the tradeoff between useful inspection, duration, reserve, and propellant cost.

**Work:** use comparable episode records under multiple predeclared fuel budgets. Compute the nondominated frontier: outcomes for which another evaluated policy cannot increase inspection quality without increasing resource use. Include confidence intervals, safety failures, reserve violations, and the same eligible-surface denominator. Compare learned efficiency against scripted and optional conventional control without mixing different mission durations or target difficulty unnoticed.

**Deliverables:** resource-conditioned outcome data, frontier calculation, annotated plots, uncertainty estimates, and an explanation of which operating points are admissible.

**Completion:** all points trace to stored episodes; infeasible or unsafe points are visibly identified; confidence intervals prevent treating noisy point estimates as exact engineering optima. If no extra budget is approved, derive a descriptive plot from existing records and label it observational rather than a controlled fuel-budget experiment.

**Handoff:** figures and interpretation to G3-13/G3-24 and all-group paper tasks by November 30.

## 9. Added tasks needed to complete the mission

### G3-15 Recovery, Evidence Reconciliation, and Owned Backlog

**Owner:** David W. Trott. **Support:** all Group 3 members. **Reviewer:** Jonathan Cirone.  
**Window:** September 14 to 18. **Dependencies:** supplied audit, current group source and run records.

**Goal:** turn scattered work into a single executable recovery plan without discarding useful implementations.

**Work:** inventory active source, scratch experiments, notebooks, environments, checkpoints, and final gate records. Map each artifact to a task, owner, validity label, and next acceptance check. Reconcile the August 31 findings with current evidence and newer source decisions. Assign one primary deliverable and backup activity per person. Retain useful audited mechanics in reviewed active source, with provenance; keep failed attempts and historical artifacts intact. Update the group progress checklist and decision log.

**Deliverables:** evidence inventory, task/status register, September 14 to 25 recovery board, active package entrypoint, and issue list ordered by effect on the credibility and learned-integration gates.

**Completion:** every original and added task has an owner, due date, dependency, and evidence destination; no completion claim relies solely on job submission or a demo; at least one usable active-source inspection launch exists; overdue first-handoff items have dated repairs.

**Handoff:** register and recovery plan to all members and program leadership September 18. David refreshes status twice weekly thereafter under this standing operating record.

### G3-16 Mission Scenario, Frame, and Observation Contract

**Owner:** Haibin Zhang. **Support:** Jonathan Cirone and Gwen Sarapata. **Reviewer:** David W. Trott; Michal Maciejewski and Chi Chun Siu are producer-interface contacts.  
**Window:** September 14 to 25; draft September 18. **Dependencies:** published scene, inspector, frames, sensor and taxonomy metadata.

**Goal:** define exactly what the mission is allowed to do, what it knows, and what constitutes success.

**Work:** implement a target-agnostic scenario schema containing target, epoch, coordinate frames, uncertainty, mission phases, duration, inspectable surfaces, damage resolvability, allowed approach corridors, stand-off, speed, pointing, plume, fuel, and communications assumptions. Define actor measurements, estimates, prior maps, hidden truth, actions, and time semantics. Provide a JWST configuration and a Roman schema-valid adapter fixture. Require source/assumption fields for every physical parameter. Validate observability and feasibility using an analytic short mission and the first recovery rollout.

**Deliverables:** `mission_contract_v1`, scenario configuration files, frame graph and transform tests, measurement/actor schema, physical-parameter register, and mission acceptance configuration.

**Completion:** a consumer can determine units, frames, clocks, missing channels, allowed geometry, actor knowledge, scoring surface denominator, and terminal success without guessing; invalid geometry/time/parameter combinations fail preflight; pilot-selected values are frozen September 25.

**Handoff:** draft to Group 1/Group 2 and all policy owners September 18; frozen contract and pilot decisions September 25. Later changes are versioned and notify affected consumers through the artifact record.

### G3-17 Timestamped Sensor Fusion and Deployment Observation Firewall

**Owner:** Gwen Sarapata. **Support:** Haibin Zhang; Chi Chun Siu and Chloe Seo supply Group 2 sensor/perception interfaces. **Reviewer:** Jonathan Cirone.  
**Window:** September 21 to October 16; temporal pilot October 2, learned interface pilot October 9. **Dependencies:** G3-16; Group 2 early sensor/perception releases; G3-05 dynamics.

**Goal:** make the policy act on a defensible estimate of the spacecraft and target from available measurements.

**Work:** build measurement queues and timestamp-aware fusion. Begin with an error-state filter for relative motion and attitude, then integrate learned pose/segmentation, range, inertial and declared health features. Preserve estimate covariance, observation age, confidence, invalid flags, and dropouts. Track surface evidence across views using estimated pose, accounting for map uncertainty. Implement the four-way separation of measurements, estimates, known priors, and truth labels. Quantify cross-frame and delayed-measurement errors. Compare actual calibrated sensors with ideal fixtures only as a named ablation.

By September 25, Gwen and Chloe Seo must name the concrete visual relative-pose provider in the shared observation contract. If Group 2's learned pose head is selected, Chloe owns the trained provider and Gwen owns integration; provide a schema-valid fixture October 2 and the first trained result October 9. If that head is not selected, Haibin owns a declared geometric image-based solver using detected features, camera calibration, and permitted target geometry, with the same October 2 fixture and October 9 measured result. The actor must never receive substituted true relative pose. The required learned inspection/planning component remains under G3-19 whichever navigation provider is selected, and provider uncertainty and failure rates must be measured.

**Deliverables:** estimator and adapter, traceable observation schema, temporal tests, calibration/consistency report, truth-firewall tests, and a live-to-recorded replay example.

**Completion:** pose/latency targets meet the frozen envelope; future measurements cannot be consumed; camera/world/body transforms are validated; unavailable telescope telemetry is masked; no perfect depth/pose/damage truth reaches the actor; deleting truth-only channels preserves actor outputs at fixed observations. Track loss produces bounded uncertainty and a defined safe response.

**Handoff:** timing and synthetic-measurement pilot to Jonathan/Christian October 2; early learned perception-to-belief output to G3-19 October 9; complete Group 2 integration and R2P-ready adapter to Justin October 16.

### G3-18 Demonstration Corpus, Scenario Splits, and Curriculum Builder

**Owner:** Gwen Sarapata. **Support:** Christian Coffrant and Haibin Zhang. **Reviewer:** David W. Trott; Crystal Huang owns cross-program split compatibility.  
**Window:** September 21 to October 16; frozen-source expansion through November 6. **Dependencies:** G3-02 gate, G3-03 metrics, G3-16/17 schema, Group 2 split registry.

**Goal:** provide enough varied, valid training experience for learned decisions and recovery, with a clear answer to what was learned from which data.

**Work:** generate the staged curriculum and expert corpus described in section 6. Separate nominal competence from fault response. Balance rare emergency/uncertainty states and record the teacher's success/failure. Test teacher bias by evaluating scripts and learned policies on withheld start states, anomaly placements, parameter ranges, and clutter/lighting confounders. Add learner-visited states through Dataset Aggregation when justified. Split at mission/fault-instance/epoch-family level and reserve Roman for the zero-shot track.

**Deliverables:** demonstration schema, generator, episode manifests, split digests, per-stage counts, teacher-quality report, coverage/imbalance analysis, and reproducible fixed-seed sample.

**Completion:** every accepted expert mission passed the relevant safety/teacher gate; all inputs and targets are timestamped and provenance-linked; no adjacent-frame or defect-instance leakage; at least the initial 1,000 unique missions exist or a pilot-ratified equivalent count and distribution is documented; hard cases and deficits are visible rather than buried in aggregate sample counts.

**Handoff:** first usable training shard to G3-06 October 2; complete first corpus and curriculum package October 16; final training-source manifest to Christian/Justin/Crystal November 6.

### G3-19 Learned Adaptive Inspection and Information-Gathering Policy

**Owner:** Gwen Sarapata. **Support:** Christian Coffrant and Jonathan Cirone. **Reviewer:** David W. Trott.  
**Window:** September 28 to November 13; mandatory first learned sensor-action pilot October 9, paired integrated pilot October 16. **Dependencies:** G3-17 belief adapter, G3-18 demonstrations, G3-02/04 controller, Group 2 perception/telemetry models.

**Goal:** make learned evidence change the actual inspection flight and produce a measurable advantage over fixed surveying.

**Work:** build a recurrent policy over the belief and coverage map. Its action selects an admissible surface region/viewpoint, stand-off, pointing, dwell, or retreat request. Train first by behavior cloning, then compare reinforcement-learning refinement. Candidate views come from geometry/constraints; selection and revisiting priorities are learned from data. Feed predicted damage/health uncertainty, remaining time/fuel, prior evidence, and estimated vehicle state. Verify that an identical initial scene with different delivered evidence produces different appropriate actions and physical trajectories. Log why the safety controller changed a request, using structured fields rather than invented natural-language explanations.

**Deliverables:** deployable learned planner, observation/action contract, five-seed training evidence, evidence-conditioned action tests, closed-loop mission records, inference latency/memory measurements, and a model card.

**Completion:** meet the historical learned floor and truth firewall; demonstrate actual anomaly-directed/recovery flight in the October pilots; final results quantify the preregistered learned benefit, intervention rate, and damage/false-alarm metrics. A learned score that never influences motion or sensor allocation fails this task. If the advantage target fails, report the failure and the unsatisfied goal explicitly.

**Handoff:** learned action-to-controller pilot to David/Justin October 9; full perception-action pair and missing-capability list to all groups October 16; selected architecture October 23; frozen checkpoints/configurations to G3-12 November 13.

### G3-20 Fault Injection, Abort, Reacquisition, and Degraded Operation

**Owner:** Jonathan Cirone. **Support:** Haibin Zhang and Gwen Sarapata; Group 2 temporal-anomaly owners provide model outputs. **Reviewer:** Justin Wei.  
**Window:** September 21 to October 23; final policy compatibility November 9 to 13. **Dependencies:** G3-04/16/17, Group 1 damage/zone assets, Group 2 temporal-fault scenarios.

**Goal:** train and evaluate what the inspector should do when observations or hardware become unreliable.

**Work:** define fault onset, duration, affected subsystem, physical effect, expected measurements, hidden truth label, and desired operational response. Include glare/occlusion pose loss, stale or dropped camera/range, inertial bias, thrust shortfall, fuel-reserve threshold, thermal/power limits when modeled, and missing cooperative telescope telemetry. Add no-fault confounders so the model cannot equate every transient with danger. Train targeted revisit, hold, controlled reacquisition, and retreat. Use terminal contact; a bouncing impact followed by successful coverage is a mission failure.

**Deliverables:** fault catalog, scenario generator, fault-observation causal diagrams/records, controller response specification, detection/response metrics, recovery demonstrations, and regression suite.

**Completion:** every required trigger reaches the controller inside the frozen timing bound; required abort cases retreat safely with reserved fuel; reacquisition succeeds on at least 90 percent of declared recoverable development cases as a provisional target; false aborts are reported per healthy mission-hour. Impossible recovery conditions terminate with an explicit reason. Fault labels remain scorer-only.

**Handoff:** temporal fault pilot to Group 2 and Christian October 2; fault/recovery corpus and sweep conditions to G3-09 October 16; frozen fault catalog to Justin October 23; final regressions November 13.

### G3-21 Roman Transfer and Telescope Adapter Acceptance

**Owner:** Haibin Zhang. **Support:** Justin Wei and Gwen Sarapata; Group 1 supplies Roman assets/frames. **Reviewer:** David W. Trott.  
**Window:** October 5 to November 27; adapter smoke October 16, protocol freeze October 23. **Dependencies:** published Roman scene, G3-16 target contract, Group 2 held-out target split, frozen November 13 policy.

**Goal:** test actual portability to a second telescope and make the limits of that transfer measurable.

**Work:** consume the published Roman scene and its calibrated target-specific configuration. Verify geometry, scale, attitude, source trajectory, sensor mounts, inspection zones, and component taxonomy. Distinguish actual available trajectory/attitude data from a designed future operational L2 scenario; a newly launched telescope's transfer/commissioning state cannot be assumed to match its final operational orbit. Build a smoke mission through the same environment and metrics entrypoints. Freeze Roman conditions without training or threshold tuning on their locked outputs.

**Deliverables:** Roman target adapter, source/assumption manifest, script gate, zero-shot evaluation protocol, paired results, target-swap run guide, and optional separately budgeted adaptation result.

**Completion:** target selection is a configuration change without JWST-specific branching in core metrics/control; the same frozen policy completes a real closed-loop Roman evaluation using sensor observations; target-specific uncertainty, damage resolvability, safety, and coverage are scored. Report transfer gaps and failed floors rather than claiming universal telescope generalization from two targets.

**Handoff:** adapter smoke and fixes to Group 1/Group 2 October 16; locked protocol to Justin October 23; final compatible adapter November 6; Roman execution/evidence to G3-12/G3-13 by November 27.

### G3-22 Measured Training, Rendering, and Recovery Operations

**Owner:** Christian Coffrant. **Support:** Justin Wei; Arthur Perotti controls resource grants. **Reviewer:** David W. Trott.  
**Window:** September 14 to November 30; capacity verification September 14, initial forecast September 25, final campaign booking October 23. **Dependencies:** actual scheduler/device state, G3-01/08 throughput and Group 2 capacity needs.

**Goal:** use available compute for enough valid learning and evaluation while making delivery by December 10 feasible.

**Work:** execute the profiling, sizing, phase separation, worker ownership, checkpoint, and monitoring plan in section 7. Capture rates and memory for state policies, perception features, end-to-end vision, and each renderer. Measure matched scaling instead of assuming more requested slices create more devices. Track cumulative compute and validated outputs per study, model seed, and curriculum stage. Reserve evaluation and reproduction windows explicitly and maintain the holiday monitoring rota.

**Deliverables:** capability record, one-worker and scaling benchmarks, capacity calendar, per-run cost forecasts, learning progress dashboard/export, restart/stall drill, terminal job evidence, and compute statement for the paper.

**Completion:** every long run has a measured budget, unique outputs, a restartable checkpoint, and an accountable monitor; the October 23 matrix fits granted windows with recovery reserve; training duration is tied to validation evidence; resource conflicts are resolved through Arthur's documented allocation, not concurrent duplicate jobs.

**Handoff:** capability record to all owners September 14; initial training capacity plan to David/Crystal September 25; booked evaluation plan October 23; complete compute ledger to publication tasks November 30.

### G3-23 Clean Reproduction, Packaging, and Final Autonomous Release

**Owner:** David W. Trott. **Support:** Justin Wei and Christian Coffrant; Jonathan/Gwen own controller/model corrections. **Reviewer:** Haibin Zhang for metric consistency.  
**Window:** November 30 to December 10; documentation candidate December 4; clean reproduction December 7 to 9. **Dependencies:** G3-12/13/24 and all frozen model/scene/dataset interfaces.

**Goal:** allow a new operator to reproduce the published autonomous benchmark from the provided instructions and retained artifacts.

**Work:** package source locks, containers/environment identifiers, target adapters, sensor/constraint configs, model weights, split/scenario manifests, commands, representative raw episodes, complete result records, and evidence licenses/provenance. Write a short smoke command and a full-evaluation command with measured requirements. Reproduce a fixed-seed sample and headline table calculation in a clean environment from the published instructions. Compare exact identities/hashes where deterministic; where hardware rendering or GPU numerics is nondeterministic, freeze measured tolerances and report the source before the test. Repair versioned defects and rerun only affected checks.

**Deliverables:** autonomous release candidate, reuse guide, model/data interface cards, clean-run transcript, reproduction comparison, unresolved limitations, complete manifest, and release record.

**Completion:** the documentation alone recreates the required sample and tables with declared equivalence; all artifact identities resolve; required policies, Roman adapter, failure records, and model-input firewall checks are included; no unresolved critical safety/data-leakage/schema defect is hidden. D-112 allows this clean reproduction to be performed within the owning group.

**Handoff:** candidate to all-group content assembly December 4; reproduction record and repaired release candidate December 9; final versioned Group 3 package to all-group X-07 by December 10.

### G3-24 Evidence-Linked Mission Assessment and Operator Handoff

**Owner:** David W. Trott. **Support:** Gwen Sarapata and Justin Wei; Yaimara Gonzalez Pineiro supplies anomaly-taxonomy alignment. **Reviewer:** Jonathan Cirone.  
**Window:** October 5 to November 30; joint schema draft and early example October 9, shared schema freeze October 16, compatible filled example October 23. **Dependencies:** G3-03/17/19, Group 2 calibrated anomaly outputs, Group 1 component identifiers.

**Goal:** turn the inspection mission into usable findings with enough evidence to assess what was seen, what remains unknown, and what the next observation should be.

**Work:** define an inspection report for each mission with target/component IDs, geometry-localized suspected issue, type/severity hypothesis, confidence, supporting image/telemetry windows, observation times, sensor conditions, uncertainty, and decision history. Include covered/uncovered areas, unresolved hypotheses, false alerts discovered by evaluation, fuel/time, controller overrides, mission termination, and recommended next observations. Use structured evidence links for each claim. The report may flag a component for further inspection; it must not infer unobserved structural integrity or authorize a reboost from a visual score alone.

**Deliverables:** machine-readable report schema, readable report renderer, complete sample missions, belief-to-action-to-evidence trace, localization/duplicate-merging logic, and report completeness validator.

**Completion:** 100 percent of material report claims resolve to retained observations/estimates and model versions; repeated detections merge under the frozen event rule; missing telemetry and unresolved damage remain explicit; model confidence is calibrated/evaluated; a changed observation can be followed through to a changed mission decision. Group 2 event metrics and Group 3 operational metrics agree on defect IDs and time windows.

**Handoff:** joint Group 2/Group 3 report-schema draft and early end-to-end example October 9; shared reporting schema frozen October 16; Group 2's October 23 report-template deliverable supplies a compatible filled example, not a late incompatible schema. Frozen mission reports and operator examples reach G3-13/all-group publication tasks November 30.

## 10. Dated integration and handoff checklist

Handoffs are versioned, checkable artifacts. The producer publishes a manifest, configuration/schema version, units/frames, source and validity notes, a tiny runnable sample, acceptance result, known issues, and a compatibility range. The consumer records the version consumed, a smoke/gate result, and any finding. A consumer can develop against a fixture while waiting, but the required final integrated release cannot substitute the fixture for a missing trained model or physical scene.

- **September 14:** Arthur provides actual device/scheduler capability to Christian and Justin. David assigns recovery work and the active evidence register.
- **September 18:** Haibin shares the draft mission/frame/observation contract with Michal, Chi Chun, Crystal, and all Group 3 owners. Christian supplies the usable active task; Jonathan supplies the recovered controller interface.
- **September 25:** Group 3 closes the first hundred-episode scripted gate on the recovered current configuration with provisional-dynamics labeling, metrics v1, scenario/actor schema, split-compatible training inputs, and initial compute forecast. Gwen/Chloe name the visual pose provider and accountable owner. Any unresolved recovery item is escalated as a dated critical-path defect.
- **October 2:** Haibin/Jonathan deliver validated dynamics and operations constraints; Gwen supplies the sensor timing/estimation and first training-shard pilot. Group 2 receives physically consistent temporal-fault examples and required measurement fields. Jonathan reruns the full hundred-episode gate after adopting these validated interfaces and closes it before October 9.
- **October 9:** Group 2 early trained outputs enter the learned observation path. Gwen demonstrates a learned observation-conditioned change in actual flight; David/Justin produce the matching mission report. Group 1 fidelity package adoption is logged.
- **October 16:** Group 2's stable perception/sensor interface enters the full paired closed loop. Justin delivers the R2P integration pilot; Haibin delivers the Roman adapter smoke. Any remaining incompatibility gets an owner and a repair due before October 23.
- **October 23:** David freezes the confirmatory policy/condition/split/metric matrix; Christian and Arthur settle capacity; Jonathan/Gwen finalize fault/action interfaces and optional baseline decisions.
- **November 6:** Group 3 consumes frozen scene, target adapters, and dataset/model-input contracts, then runs compatibility and safety regressions. Changes after this date require traceable impact review.
- **November 13:** Christian/Gwen publish frozen five-seed policy checkpoints, observation adapters, normalization state, safety controller, model cards, and selection evidence to Justin. The current-scene credibility gate is green.
- **November 16 to 27:** Justin runs locked JWST and Roman evaluation and required ablations. David/Group 2 receive failure records as they close; only development artifacts may be used for fixes that would require a new confirmatory version.
- **November 30:** Justin/David freeze results, report tables, operator mission records, uncertainty, and compute evidence for all-group publication work.
- **December 4:** complete Group 3 methods/results/failure text, clips, package candidate, and reuse instructions reach all-group content assembly.
- **December 7 to 9:** Group 3 performs clean reproduction and repairs; final evidence record is handed to the release owner on December 9.
- **December 10:** publish the autonomous package and its contribution to the converged project release. No task in this plan depends on a December 19 finish.

## 11. Release acceptance and honest failure handling

The Group 3 release checklist must show separate states for engineering delivery, scientific target achievement, and demonstrated transfer. A pipeline can be reproducible while a learned policy fails to outperform a script. Both facts must remain visible.

- [ ] The active environment has validated physical dynamics, source/assumption bounds, time semantics, and calibrated sensor interfaces.
- [ ] The current-scene hundred-episode scripted credibility gate passes, including final-scene regression.
- [ ] Behavior cloning and Proximal Policy Optimization have complete multi-seed learning, checkpoint, compute, and held-out evidence.
- [ ] A required learned sensor-conditioned planner changes real closed-loop trajectories or observation allocation from visual and supported telemetry evidence.
- [ ] Truth-only state, labels, future data, and unprovided telescope telemetry are absent from deployment observations.
- [ ] Mandatory fault/abort/reacquisition cases and safety intervention rates are recorded.
- [ ] The R2P results distinguish replay from closed-loop behavior, pass the null control, and contain valid confidence intervals.
- [ ] Roman uses the same target-agnostic pipeline and a clean zero-shot evaluation track, with assumptions and gaps disclosed.
- [ ] Damage event metrics, calibrated confidence, mission coverage, fuel, time, and false-alert denominators match the frozen registry.
- [ ] Every report claim, figure, and table resolves to retained evidence and reproducible analysis.
- [ ] Clean reproduction passes from the published instructions; critical defects are fixed or the affected deliverable is explicitly incomplete.
- [ ] The final versioned package and all-group handoff are complete by December 10.

If a required gate fails, David records the failure, affected claim, next controlled experiment, owner, and deadline. Use the available development period for data quality, sensor observability, curriculum, estimator, architecture, or controller fixes identified by evidence. Do not move the safety bar, leak held-out data into training, or hide failed seeds to obtain a passing result. Optional image-policy scale, extra controller families, wider factor sweeps, and cinematic work are the first candidates for deferral; the learned closed loop, physical validity, reproducibility, and declared final evaluation remain the core work.

## 12. Source and decision traceability

This plan expands the attached `implementation_plan_kickoff(20260912-201307).md`, retaining all original Group 3 identifiers/titles/owners and baseline floors. Recovery findings come from `group_status_review_2026-08-31.pdf`, interpreted with the owner's September 12 status update. `student_README(1).md`, `README(20260912-201308).md`, and `GPU_parallelism.md` supply execution patterns and the capability conflict that Arthur must resolve. `digital_twin_plan_original_main(5).md`, `START_HERE.md`, `README(20260912-201501).md`, `CONTRIBUTING.md`, and `decisions(20260912-201500).md` supply asset/interface, evidence, publication, and active-source practices. The Pilot/Omniverse control guide is an implementation aid; its demonstration behavior is not a scientific acceptance authority.

The specific source conflicts resolved here are the obsolete December 19 finish, stale August 31 status used as if current, optional visual control used as if sufficient for a learned autonomous mission, circular-orbit approximation presented as L2 validation, example truth-state observations used as deployable sensing, same-equation integration agreement used as physical-model validation, and inconsistent GPU capability documentation. Existing artifacts and historical tasks are preserved; new work and revised validity conditions are explicit.

All numeric limits introduced by this revision are proposed benchmark targets or engineering assumptions until the September 25 development-pilot freeze, except retained historical floors. Method references are linked beside the associated design explanations. External mission and source-data facts must carry primary-source provenance in the scenario manifest at execution; no new claim of trained performance is made by this plan.
