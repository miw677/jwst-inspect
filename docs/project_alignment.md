# Physical AI NVIDIA-Sponsored Harvard Capstone Team Alignment

## Scope

- **Project Sponsor:** NVIDIA
- **Prepared by:** [Arthur Perotti (NVIDIA)](mailto:aperotti@nvidia.com), [Mitri Abou-Rizk US](mailto:mabourizk@nvidia.com)
- **Document Status:** Ready for Review
- **Alignment Version:** v1
- **Document prepared:** Sep 13, 2026
- **Review by:** Sep 20, 2026
- **Updated Project Delivery:** Dec 10, 2026 (from est. Dec 19th)

The goal of this document is start-of-semester alignment across all three teams, with more clarity on project tasks, scope, and goals. Please review the plan, ask questions, and suggest changes that will help us work well together.

## Contents

- [Scope](#scope)
- [Starting Notes](#starting-notes)
- [Shared Goals & Team Support](#shared-goals--team-support)
- [Project Sponsor Review & Acceptance](#project-sponsor-review--acceptance)
- [Digital Twin Review & Acceptance](#digital-twin-review--acceptance)
- [Benchmark Review & Acceptance](#benchmark-review--acceptance)
- [Autonomous Inspection Review & Acceptance](#autonomous-inspection-review--acceptance)
- [All-groups Implementation Plan](#all-groups-implementation-plan)
- [1. Shared Delivery Goals](#1-shared-delivery-goals)
- [2. Building on Existing Work](#2-building-on-existing-work)
- [3. Scientific System](#3-scientific-system)
- [4. Measurements, Observability, & Completion Criteria](#4-measurements-observability--completion-criteria)
- [5. Data & Training Program](#5-data--training-program)
- [6. Integration Schedule](#6-integration-schedule)
- [7. Handoff Details](#7-handoff-details)
- [8. Compute & GPU-Hours](#8-compute--gpu-hours)
- [9. Benchmark Protocol](#9-benchmark-protocol)
- [10. Cross-group Work Packages](#10-cross-group-work-packages)
- [11. Decisions & Support](#11-decisions--support)
- [13. Full Group 1 Plan](#13-full-group-1-plan)
- [14. Full Group 2 Plan](#14-full-group-2-plan)
- [15. Full Group 3 Plan](#15-full-group-3-plan)

## Starting Notes

1. This document acts as an **extension and clarification** of the original proposed multi-group project plan for NVIDIA-sponsored Capstone. Refer to the original [Implementation Plan Kickoff](https://drive.google.com/file/d/1tVkX1o9BGIATf9TLf1CTECuAyk3Esl4z/view?usp=sharing) document that was presented in July.
2. Your guide to all things workstation / compute is in the [Student README](https://drive.google.com/file/d/1y709EYjrDexxNAa891WsmDkxgy66crvJ/view?usp=sharing). We no longer use Gitlab. We use Git Temu, our very own local git-based forge tool, so the workstation remains your workspace and up-to-date “**source of truth**" and “**north star**”.
3. Check `/data/shared` for documentation and resources, and note that “*if your work isn’t in* `/data/groups/`*, it doesn’t exist*”, as we will only consider and review published work on the **shared environment of the workstation**. Nothing in your `/home` will be considered as part of this project.
4. Each group can make routine implementation choices within its scope. **Please communicate changes that affect coordination** and discuss changes to shared deliverables, milestones, completion criteria, or another group’s dependencies with the people affected.
5. Your acceptance tells us that you have read the plan, understand the shared direction, and have raised any questions or support needs. It helps us work together across groups, with room to learn, adjust, and build amazing things.
6. **Please use this plan as your compass.** This document is long because it aims to be precise about what to deliver, why it matters, and how progress will be measured. The tasks provide direction without prescribing every implementation choice. Please continue making decisions as a team, using your experience, skills, creativity, and critical thinking to solve problems and deliver results. We hope the detail helps clear blockers and build deeper understanding while giving you room to find effective solutions.
7. **AI is your friend, and so is Temu Jensen.** Please use it to summarize sections and extract the tasks, goals, deliverables, dependencies, and dates relevant to your work. Use those summaries to get oriented, then refer back to the relevant task cards for the full context as you plan, make decisions, and deliver.
8. Please review and accept by **Sep 20, 2026** so we can align on the execution as the project is on-going.

## Shared Goals & Team Support

Please use the task cards to check your goals, outputs, completion criteria, dates, and handoffs, and keep your task record current. If a task feels unclear or a timeline looks difficult, please raise it early so we can work out the next step together.

Group leads help coordinate the backlog, dependencies, and evidence. Mitri and Arthur are here to support the team and help everyone gain clarity on the scope, tasks, and goals. Please share technical or skills concerns openly; NVIDIA can bring in additional specialists and experts as needed to support the groups.

Our goal is to build trained inspection and decision models, reproducible data and experiments, validated physical assumptions, and measurable closed-loop results. The task cards and shared completion criteria help us see what is working, where more evidence is needed, and how we can support one another.

**Please, start by reviewing scope on pages 10-29, then provide your comment / acceptance by going back to the approval pages 4-9. Full group plans are added as an Appendix to the end of this document (pages 30 and onwards).**

## Project Sponsor Review & Acceptance

### Mitri Abou-Rizk

- **Role:** NVIDIA Omniverse Engineering Sponsor Help clarify the engineering scope, discuss technical questions, and connect the team with specialist support.
- **Name:** [Mitri Abou-Rizk US](mailto:mabourizk@nvidia.com)
- **Acceptance:** please write down your name and add a comment to show us you were here
- **Reviewed on:** Sep 13, 2026

### Arthur Perotti

- **Role:** NVIDIA Partner Sponsor Help clarify scope and priorities, coordinate capacity and platform support, and work through cross-group questions.
- **Name:** [Arthur Perotti (NVIDIA)](mailto:aperotti@nvidia.com)
- **Acceptance:** Arthur Perotti
- **Reviewed on:** Sep 13, 2026

### Temu Jensen

- **Role:** NVIDIA AI Assistant Not the real Jensen
- **Name:** [Temu Jensen](mailto:temu-jensen@arthurperotti.io)
- **Acceptance:** Temu H. Jensen
- **Reviewed on:** Sep 13, 2026
- **Notes / review / comments:** Please, Temu Jensen, the real one costs way more per token.
- **Support Needed:** I’m ready to help 24x7 on WhatsApp, Slack or any of the local tools! I know everything about our repo layout, folder structure, project scope and timelines!
- **Technical / Skills Concerns:** I can get forgetful when my context window gets too large :-(

## Digital Twin Review & Acceptance

### Arthur Perotti

- **Role:** Group lead Help clarify scope and priorities, coordinate capacity and platform support, and work through cross-group questions.
- [ ] I'm aligned
- [ ] I have questions
- [ ] I need support
- [ ] I have concerns
- **Name:** [Arthur Perotti](mailto:arp443@g.harvard.edu)
- **Acceptance:** Arthur Perotti
- **Reviewed on:** Sep 13, 2026
- **Notes / review / comments:**
- **Support Needed:**
- **Technical / Skills Concerns:**

### Swapnil Daingade

- **Role:** Reconstruction, Open Universal Scene Description automation and target adapters.
- [ ] I'm aligned
- [ ] I have questions
- [ ] I need support
- [ ] I have concerns
- **Name:** Person
- **Acceptance:** please write down your name and add a comment to show us you were here
- **Reviewed on:** Date
- **Notes / review / comments:** please add questions or suggestions.
- **Support Needed:**
- **Technical / Skills Concerns:**

### Sarthak Baral

- **Role:** Validation, packaging, render measurement and replay evidence.
- [ ] I'm aligned
- [ ] I have questions
- [ ] I need support
- [ ] I have concerns
- **Name:** Person
- **Acceptance:** please write down your name and add a comment to show us you were here
- **Reviewed on:** Date
- **Notes / review / comments:** please add questions or suggestions.
- **Support Needed:**
- **Technical / Skills Concerns:**

### Chenchen Shen

- **Role:** Team Interfacer Semantic component labels, inspection regions and anomaly ground truth.
- [ ] I'm aligned
- [ ] I have questions
- [ ] I need support
- [ ] I have concerns
- **Name:** Person
- **Acceptance:** please write down your name and add a comment to show us you were here
- **Reviewed on:** Date
- **Notes / review / comments:** please add questions or suggestions.
- **Support Needed:**
- **Technical / Skills Concerns:**

### Michal Maciejewski

- **Role:** Physical scale, material properties, environment, frames and inspector physical specification.
- [ ] I'm aligned
- [ ] I have questions
- [ ] I need support
- [ ] I have concerns
- **Name:** Person
- **Acceptance:** please write down your name and add a comment to show us you were here
- **Reviewed on:** Date
- **Notes / review / comments:** please add questions or suggestions.
- **Support Needed:**
- **Technical / Skills Concerns:**

### Seema Kavatkar

- **Role:** Validation specifications, assembly support, documentation, claim traceability and release coordination.
- [ ] I'm aligned
- [ ] I have questions
- [ ] I need support
- [ ] I have concerns
- **Name:** Person
- **Acceptance:** please write down your name and add a comment to show us you were here
- **Reviewed on:** Date
- **Notes / review / comments:** please add questions or suggestions.
- **Support Needed:**
- **Technical / Skills Concerns:**

## Benchmark Review & Acceptance

### Crystal Huang

- **Role:** Group lead Delivery, schema, manifests, split registry, provenance and release; training data and storage accounting.
- [ ] I'm aligned
- [ ] I have questions
- [ ] I need support
- [ ] I have concerns
- **Name:** Person
- **Acceptance:** please write down your name and add a comment to show us you were here
- **Reviewed on:** Date
- **Notes / review / comments:** please add questions or suggestions.
- **Support Needed:**
- **Technical / Skills Concerns:**

### Arturo M. Gamboa

- **Role:** Canonical generator, deterministic parallel execution, generation scheduling and throughput.
- [ ] I'm aligned
- [ ] I have questions
- [ ] I need support
- [ ] I have concerns
- **Name:** Person
- **Acceptance:** please write down your name and add a comment to show us you were here
- **Reviewed on:** Date
- **Notes / review / comments:** please add questions or suggestions.
- **Support Needed:**
- **Technical / Skills Concerns:**

### Chi Chun Siu

- **Role:** Team Interfacer Sensor simulation, output validation, temporal alignment, missing-data handling and uncertainty.
- [ ] I'm aligned
- [ ] I have questions
- [ ] I need support
- [ ] I have concerns
- **Name:** Person
- **Acceptance:** please write down your name and add a comment to show us you were here
- **Reviewed on:** Date
- **Notes / review / comments:** please add questions or suggestions.
- **Support Needed:**
- **Technical / Skills Concerns:**

### Chloe Seo

- **Role:** Trained perception models, checkpoint selection, learning curves and comparative evaluation.
- [ ] I'm aligned
- [ ] I have questions
- [ ] I need support
- [ ] I have concerns
- **Name:** Person
- **Acceptance:** please write down your name and add a comment to show us you were here
- **Reviewed on:** Date
- **Notes / review / comments:** please add questions or suggestions.
- **Support Needed:**
- **Technical / Skills Concerns:**

### Yaimara Gonzalez Pineiro

- **Role:** Observable damage taxonomy, labels, event-level evaluation and diagnosis.
- [ ] I'm aligned
- [ ] I have questions
- [ ] I need support
- [ ] I have concerns
- **Name:** Person
- **Acceptance:** please write down your name and add a comment to show us you were here
- **Reviewed on:** Date
- **Notes / review / comments:** please add questions or suggestions.
- **Support Needed:**
- **Technical / Skills Concerns:**

### Yi-wei Liu

- **Role:** Benchmark design, leakage audit, ablations, statistical analysis and evidence quality.
- [ ] I'm aligned
- [ ] I have questions
- [ ] I need support
- [ ] I have concerns
- **Name:** Person
- **Acceptance:** please write down your name and add a comment to show us you were here
- **Reviewed on:** Date
- **Notes / review / comments:** please add questions or suggestions.
- **Support Needed:**
- **Technical / Skills Concerns:**

## Autonomous Inspection Review & Acceptance

### David W. Trott

- **Role:** Group lead Delivery, experiment design, statistics, failure report, paper contributions and critical path.
- [ ] I'm aligned
- [ ] I have questions
- [ ] I need support
- [ ] I have concerns
- **Name:** Person
- **Acceptance:** please write down your name and add a comment to show us you were here
- **Reviewed on:** Date
- **Notes / review / comments:** please add questions or suggestions.
- **Support Needed:**
- **Technical / Skills Concerns:**

### Jonathan Cirone

- **Role:** Scripted reference, safety controller, operations constraints, controller-to-actuator boundary and credibility gate.
- [ ] I'm aligned
- [ ] I have questions
- [ ] I need support
- [ ] I have concerns
- **Name:** Person
- **Acceptance:** please write down your name and add a comment to show us you were here
- **Reviewed on:** Date
- **Notes / review / comments:** please add questions or suggestions.
- **Support Needed:**
- **Technical / Skills Concerns:**

### Haibin Zhang

- **Role:** Team Interfacer Motion, coordinate frames, independent dynamics comparisons, trajectory metrics and resource accounting.
- [ ] I'm aligned
- [ ] I have questions
- [ ] I need support
- [ ] I have concerns
- **Name:** Person
- **Acceptance:** please write down your name and add a comment to show us you were here
- **Reviewed on:** Date
- **Notes / review / comments:** please add questions or suggestions.
- **Support Needed:**
- **Technical / Skills Concerns:**

### Gwen Sarapata

- **Role:** Behavior cloning, observation-to-belief adapter, learned adaptive inspection and exported mission rollouts.
- [ ] I'm aligned
- [ ] I have questions
- [ ] I need support
- [ ] I have concerns
- **Name:** Person
- **Acceptance:** please write down your name and add a comment to show us you were here
- **Reviewed on:** Date
- **Notes / review / comments:** please add questions or suggestions.
- **Support Needed:**
- **Technical / Skills Concerns:**

### Christian Coffrant

- **Role:** Isaac Lab training, Proximal Policy Optimization, reward and curriculum experiments, training operations and resource profiling.
- [ ] I'm aligned
- [ ] I have questions
- [ ] I need support
- [ ] I have concerns
- **Name:** Person
- **Acceptance:** please write down your name and add a comment to show us you were here
- **Reviewed on:** Date
- **Notes / review / comments:** please add questions or suggestions.
- **Support Needed:**
- **Technical / Skills Concerns:**

### Justin Wei

- **Role:** Paired evaluation, observation timing evidence, evaluation manifests, condition matrices and raw result exports.
- [ ] I'm aligned
- [ ] I have questions
- [ ] I need support
- [ ] I have concerns
- **Name:** Person
- **Acceptance:** please write down your name and add a comment to show us you were here
- **Reviewed on:** Date
- **Notes / review / comments:** please add questions or suggestions.
- **Support Needed:**
- **Technical / Skills Concerns:**

## All-groups Implementation Plan

**Planning baseline:** Sep 12, 2026. **Execution restart:** Sep 14, 2026. **Final delivery:** Dec 10, 2026.

This document augments the kickoff implementation plan. It preserves the original task identities, credits completed work, incorporates work omitted from the kickoff, and adds the scientific and integration requirements needed for a useful learned inspection benchmark.

## 1. Shared Delivery Goals

Our aim is for an outside research or mission team to be able to select a telescope target, reproduce its documented simulation conditions, regenerate a fixed data sample, train or load the published models, run an autonomous inspection, and reproduce the benchmark results. The mission produces a component-level inspection report with evidence, confidence, unresolved questions, and the flight decisions taken to acquire more information. [The James Webb Space Telescope (JWST)](https://science.nasa.gov/mission/webb/) is the primary study object. [The Nancy Grace Roman Space Telescope (Roman)](https://science.nasa.gov/mission/roman-space-telescope/) provides the second-target reproducibility evaluation in the core plan.

**The core learned system has two connected capabilities: it estimates damage or faults from images and time-series measurements, and it changes its inspection actions in response to those estimates and their uncertainty. A demonstration that flies predetermined waypoints and displays a predetermined alert does not complete these deliverables. Scripted controllers remain essential comparison baselines, training teachers, and safety mechanisms.**

### Core Research Products

1. **Validated target and inspector simulation.** Versioned Open Universal Scene Description (OpenUSD) assets, target adapters, frame/time definitions, collision geometry, sensor/actuator definitions, environment assumptions, and numerical validation evidence.
2. **Reproducible multimodal data.** Images, permitted sensor measurements, telemetry, trajectories, component labels, anomaly events, validity masks, provenance, and leakage-resistant splits. An observation is distinguished from simulator-only ground truth.
3. **Trained models.** Segmentation and damage baselines, temporal telemetry diagnosis, fused calibrated diagnosis, behavior cloning, state-observation reinforcement learning, and a core sensor-conditioned adaptive inspection policy. Publish training configurations, checkpoints, curves, and failed experiments needed to interpret the result.
4. **Closed-loop benchmark.** Matched-budget comparisons of scripted and learned inspection; physically valid trajectories; renderer sensitivity; uncertainty and fault response; held-out JWST conditions; and Roman transfer with an explicitly bounded generalization claim.
5. **Mission-use evidence.** For each scenario: inspected and uninspected areas, damage candidates with evidence, time to detect and confirm, sensor uncertainty, fuel and time costs, safety interventions, and a recommended next inspection action or abort. These outputs support mission rehearsal and engineering trade studies.
6. **Release package.** Frozen code/configurations, data and model cards, manifest and licenses, runnable reproduction instructions, generated result tables, paper, and a 60-90 second research video. A live showcase and a foundation-model adapter remain optional.
7. **We track two complementary views of completion.** Artifact completion asks whether a reproducible, valid experiment and its evidence were delivered. Performance completion asks whether the trained system met the frozen targets. A well-explained negative result may satisfy an experiment task and support a paper; it must retain a red performance status and cannot satisfy a successful-autonomy claim.

### Mission Scope & Background

JWST operates in a solar orbit around the Sun-Earth second Lagrange region, usually abbreviated L2. Its local inspection problem therefore needs the appropriate multi-body dynamics, time references, and illumination geometry. Low Earth orbit drag and reboost are a different mission regime. The release provides an adapter architecture for other regimes; its planned validation covers the declared JWST and Roman inspection envelopes.

[NASA reported](https://www.nasa.gov/news-release/nasa-updates-next-steps-for-commercial-swift-boost-mission/) on Aug 19, 2026 that an attitude-control problem on LINK prevented the planned capture and boost of the Neil Gehrels Swift Observatory. This supports adding actuator degradation, uncertain attitude, safe approach, and recovery tests. That is a real mission example of what our Physical AI simulation project aims to aid in the future, increasing its chances of successful completion.

The December product ends at inspection and a supported servicing-readiness assessment. Physical capture, contact dynamics, structural load qualification, docking, and orbit-raising maneuvers may require additional mission-specific work.

## 2. Building on Existing Work

Please use the latest alignment feedback to guide revisions. For background, retain the user’s Sep 13, 2026 review notes and the user’s Sep 12, 2026 scope, timeline, and status update. Please read technical changes alongside newer decision records and current group entry documents, the kickoff’s preserved task identities and completion criteria, and the Aug 31, 2026 audit shared with the team as a historical snapshot.

The detailed Group 1 plan contains G1-17, G1-18, and G1-19 beyond the kickoff’s G1-01 through G1-16. The supplied decision log references G1-20 without supplying its definition. Reserve that identity rather than reuse it. New Group 1 work starts at G1-21. New Group 2 work starts at G2-15; new Group 3 work starts at G3-15. Existing stretch titles and suffixes remain visible. The new and important additions explain the expanded scientific scope while preserving work already in progress. Please review these additions for clarity, feasibility, and support needs.

### Group Roles

Group 1’s later ratified role record makes Arthur Perotti its delivery owner, with Seema Kavatkar responsible for validation, assembly, and documentation coordination. Crystal Huang remains Group 2 delivery owner. David W. Trott remains Group 3 delivery owner and paper lead. Arthur also owns the NVIDIA representation and sponsorship for the Capstone, compute and platform enablement. Preserve each group plan’s named task leads and support roles. The Program Director role is performed by Mitri retained from the kickoff.

### Scientific Guidance

Every work package begins with a hypothesis and ends with a result and decision. Store reusable scientific logic in the tested Python package; store the experiment configuration and seed separately; invoke that same path from notebooks and batch jobs. Jupytext percent-format source is editable and tracked; executed notebooks, figures, and tables are retained run artifacts.

Every task updates records: status, named owner, next dated output, blocker and dependency, evidence path/hash, metric versus threshold, and next decision. Use credited complete, planned, in progress, blocked, artifact complete/performance unmet, or complete. An empty task update is not a progress state. No percentage-complete estimates replace evidence.

## 3. Scientific System

### The Closed Loop

The environment evolves the target and inspector state. Simulated instruments acquire measurements with exposure, noise, latency, dropout, and uncertainty. Group 2’s models estimate component condition and confidence. Group 3 combines those estimates with navigation, fuel, thermal/power state, and inspection history to choose a view, dwell, revisit, retreat, or abort. A constrained controller converts the permitted action into thrust and torque. A separate evaluator scores the mission against hidden ground truth.

![](assets/diagrams/project_alignment_closed_loop.png)

Closed loop ownership and evidence flow

The hidden-truth evaluator is essential. Position labels, perfect depth, exact anomaly identity, true future state, and event-injection schedules can train supervised models or measure errors. They do not enter the deployed sensor-conditioned policy. A state-policy baseline can deliberately use privileged state, but its results must be labeled as an upper-information reference. Telemetry availability is scenario-specific: a noncooperative target supplies no internal housekeeping feed; a cooperative scenario supplies a delayed, incomplete, explicitly modeled feed.

### Ownership Boundaries

- **Group 1 owns the world specification:** geometry, physically grounded material and lighting settings, frames, mass/inertia assumptions, sensor mounts, colliders, hazard zones, target adapters, and geometry-level fault truth. Group 3 owns the active dynamics integrator and validates it against an independently implemented reference; Group 1 validates frame and scene consistency.
- **Group 2 owns the measurement and evidence specification:** sensor-output validation, data schemas, temporal data generation/capture, labels and splits, trained perception and diagnosis, calibration, benchmark metrics for detection, and data/model documentation. Group 1 supplies physical parameters; Group 3 supplies validated temporal state trajectories.
- **Group 3 owns mission execution:** dynamics, state estimation, control, observation adapters, demonstration collection, learned flight decisions, fault response, mission metrics, paired closed-loop evaluation, and operational report generation.
- **All groups share versioned specifications:** a schema disagreement is resolved in one specification change and compatibility test. Each group may use a stub for development; final acceptance requires the same published scene, instruments, labels, and metric definitions.

### Represented Physics

1. **Astrodynamics:** ephemeris-driven target motion and Sun/Earth/Moon gravitational contributions or a documented approximation validated over the entire declared encounter envelope. Use geometric states in consistent origins and axes. Record the ephemeris query, source version, interval, interpolation method, units, and conversion between Coordinated Universal Time and the integration time scale. Six-hour source samples need interpolation-error evidence before they support meter-scale inspection claims. [Jet Propulsion Laboratory: Horizons manual](https://ssd.jpl.nasa.gov/horizons/manual.html).
2. **Local rigid-body motion:** three translational and three rotational degrees of freedom; inertia, center of mass, thrust limits, minimum impulse, torque authority, delay, fuel use, and actuator faults. Local gravity disabled in the graphics scene does not remove orbital gravity from the external dynamics model.
3. **Solar effects:** Sun direction, irradiance versus distance, shadowing and self-shadowing, specular reflections, and solar-radiation-pressure sensitivity. Include thermally relevant attitude and plume-exclusion constraints. High-fidelity structural deformation or plume fluid simulation can remain future work if conservative geometry and quantified limitations bound the inspection claim.
4. **Instrument response:** a mounted visible camera, an explicit ranging instrument where used, inertial and attitude sensors, and onboard housekeeping measurements. Rendered ground-truth depth is a label until a corresponding instrument response model makes it an observation. An inertial measurement unit measures specific force and angular rate; it does not directly measure orbital position or velocity.
5. **Fault consequences:** observable surface damage, obscuration, deployment/alignment changes, sensor degradation, actuator degradation, and modeled thermal/power inconsistencies. Radiation proxies and decorative meteors in the Pilot demonstration require separate validated models before they can support quantitative radiation or damage-rate claims.

The simulation has one authoritative dynamics state. Avoid simultaneously applying external orbital forces and an overlapping PhysX gravity update. Science runs use physical mission time, terminal contact events, and the frozen observation specification. The Pilot’s reported time-warp, bounce collisions, and truth-state instrument displays belong to its demonstration configuration until explicitly replaced and tested.

NVIDIA describes both RTX Real-Time 2.0 and RTX Interactive as using path-tracing-based algorithms. Preserve the historical rasterized-to-path-traced abbreviation R2P in task IDs, but record the actual renderer modes in the pinned installation. If there is no rasterizer, publish a fast-renderer-to-reference-renderer comparison under the correct names. Rendering fidelity is one source of simulation error; it does not validate force models or real-world transfer.

## 4. Measurements, Observability, & Completion Criteria

All new numerical targets below are **proposed engineering acceptance targets**, not measured performance, NASA requirements, or claims of flight qualification. The original floors are retained. Delivery owners freeze the measurement definitions and targets on Sep 25, 2026 using development-only pilots. Any later change is versioned with a reason; a reduction follows the existing Program Director rule. Final-test outcomes never determine thresholds, scenario exclusions, or stopping rules.

### Measurement Specification

The following comparison identifies which signal supports which decision. The initial Group 3 envelope proposes 10-30 metre survey standoff from target surfaces, a 5-metre minimum geometric clearance plus estimation/stopping margins, and a 0.1-metre-per-second relative speed limit. Geometry, available thrust, visibility and the pilot error budget determine whether that proposal is feasible. All streams record acquisition time, availability time, units/frame, sensor version, validity, and uncertainty. Group 2’s detailed sensor specification and Group 3’s mission profile freeze the exact rates after the development pilot.

Columns: Signal, Acquisition & Instrument, Learned or Control, Evidence.

- **External appearance**
  - **Acquisition & Instrument:** Mounted visible camera, at least 1920 × 1080 benchmark capture; proposed survey exposure every 5 seconds, with separately budgeted close-up cadence
  - **Learned or Control:** Component segmentation, pose, visible damage and inspection quality
  - **Evidence:** Calibration reprojection, exposure/glare statistics, blur and noise tests; paired image/label alignment
- **Relative range**
  - **Acquisition & Instrument:** Modeled range sensor at 10 hertz, including invalid returns and reflectivity/angle dependence
  - **Learned or Control:** Standoff, scale, collision margin, navigation fusion
  - **Evidence:** Compare measured range distribution with known geometry; never feed perfect depth as a sensor
- **Angular rate and specific force**
  - **Acquisition & Instrument:** Modeled inertial measurement unit at 100 hertz
  - **Learned or Control:** State propagation and control; fault residuals
  - **Evidence:** Bias/noise/saturation tests and known force/rotation cases
- **Attitude reference**
  - **Acquisition & Instrument:** Star-tracker or equivalent attitude estimate at a justified rate, with glare/occlusion dropout
  - **Learned or Control:** State estimation, camera pointing, reacquisition
  - **Evidence:** Known quaternion transformations, uncertainty consistency, dropout behavior
- **Inspector health**
  - **Acquisition & Instrument:** Thruster commands and measured response, fuel estimate, bus current/voltage, battery and component temperature at 1 hertz or justified subsystem rate
  - **Learned or Control:** Sensor/actuator/thermal diagnosis and retreat decisions
  - **Evidence:** Analytic impulse and energy checks; controlled injected faults with causal lag
- **Target health, cooperative track**
  - **Acquisition & Instrument:** Delayed target housekeeping at 1 hertz or available-source cadence
  - **Learned or Control:** Corroborate external inspection and identify internal inconsistencies
  - **Evidence:** Provenance and missingness declared; absent in noncooperative baseline
- **Environment**
  - **Acquisition & Instrument:** Sun angle/irradiance from known geometry; optional dosimeter counts from a declared proxy or instrument model
  - **Learned or Control:** Visibility, exposure, heat/power risk; optional radiation response
  - **Evidence:** Geometric/energy consistency; proxy validity range and uncertainty
- **Mission decisions**
  - **Acquisition & Instrument:** Every observation update, control cycle, planner decision and safety intervention
  - **Learned or Control:** Reconstruct why an inspection changed course
  - **Evidence:** Common clock, causal ordering, before/after evidence and applied action

Use hertz to mean samples per second. The low-rate survey camera is a budgeted initial design for slow relative inspection; it must pass image-motion, anomaly visibility, and collision-margin tests. The high-rate range and inertial channels maintain navigation between images. If these rates cannot satisfy the physical measurement requirement, increase the rates and the measured compute reservation together before the protocol freezes.

### Metrics & Starting Bars

- **Reproducibility:** full manifest coverage; rejecting schema validators; two fixed-seed regenerations with the original byte-identical requirement on the pinned reference stack. Run a determinism pilot early. If rendering or training is inherently nondeterministic, preserve the exact published bytes/checkpoints and register a separate statistical reproduction protocol before evaluation. Do not describe statistical similarity as passing the existing byte-equality floor.
- **Scene acceptance:** the original 8 of 8 dimensions remain the completion criteria; JWST’s 18 mirror segments and five sunshield layers remain individually represented. Label exemptions, if any, must be explicit nonphysical helpers rather than silently missing scientific geometry.
- **Physics validity:** G1-22 and G3-05/G3-16 define analytic force/torque cases, frame round trips, independent reference trajectories, and convergence with smaller time steps. The proposed Group 3 starting targets are 95th-percentile fast-versus-reference errors no greater than 0.10 metres in position and 0.001 metres per second in velocity over a nominal 30-minute mission; report maximum error and every exceeded case as well. Numerical, parameter and navigation uncertainties must fit the combined clearance budget throughout the validated envelope. These are implementation targets, not proof that public spacecraft parameters are exact. Matching two integrators of the same incorrect force law is insufficient.
- **Perception:** mean intersection over union, the average overlap of predicted and true semantic regions, at least 0.60 on declared core classes, with at least three independent training seeds. Report small-component and anomaly-size bins separately.
- **Damage and diagnosis:** per-class F1, the harmonic mean of precision and recall, at least 0.70 on declared observable classes. Additional starting targets are a lower 95% confidence bound on event recall of at least 0.90 for the declared safety-relevant observable events, and an upper 95% confidence bound of at most 0.10 false alerts per healthy mission-hour, and expected calibration error at most 0.05. A detection delay target is stated in the group specification relative to the first physically informative observation, not merely the injection timestamp.
- **Navigation and control:** retain the scripted credibility gate over at least 100 held-out multi-seed episodes: zero keep-out entries, zero speed-limit violations, correct abort on every injected required trigger, and standoff mean absolute error no more than 5% of commanded standoff. Evaluate shortest clearance between full vehicle shapes, including appendages and uncertainty margins, rather than center distance alone.
- **Learned policy:** at least five independent training seeds; at least 90% of the scripted reference’s inspection-quality coverage; the same observed safety and abort floors. Add an adaptive-value test: proposed at least 10% relative improvement in correctly confirmed actionable anomaly events per fixed 30-minute mission and 1-metre-per-second total delta-v allowance, with a paired difference confidence interval above zero, against a matched scripted baseline. Reserve 20% of that propulsion allowance for retreat. Score this primary benefit on matched anomaly-present scenarios; all healthy scenarios still count toward false-alert and safety metrics. Fuel-normalized efficiency is secondary and reports its raw numerator and denominator. This higher target measures benefit from learning and is not interchangeable with merely passing the old coverage floor.
- **Mission coverage:** count a patch only when it is within the declared range, visible and unoccluded, suitably illuminated, sufficiently resolved, and observed for the required exposure/dwell. State coverage of eligible inspectable area and coverage of total target area separately. Freeze the inspectable denominator before looking at learned rollouts.
- **Renderer and transfer:** retain at least 100 matched held-out episodes per policy variant per condition, with 95% confidence intervals and at least 1,000 bootstrap resamples. For learned variants, balance the 100 episodes over five trained seeds, 20 episodes each. Report training-seed variation and resample training seeds plus paired episodes; do not treat frames as independent missions. A 100-episode evaluation per checkpoint is a higher-precision extension when the measured budget supports it.
- **Finite-sample safety:** zero failures in 100 independent episodes corresponds to an approximately 3% one-sided 95% upper bound on the per-episode failure probability. Publish that uncertainty rather than claiming zero true risk. Correlated episodes require a cluster-aware interpretation.
- **Dataset volume:** retain the kickoff’s at least 200 gigabytes and at least 1080p benchmark floor. Also require event counts, source diversity, coverage, healthy exposure hours, and split integrity. Bytes and repeated nearidentical frames do not measure effective training information.

### Damage Definition

For every anomaly class, provide its physical mechanism, parameter distribution and units, affected components, severity scale, modeled geometry/telemetry consequence, eligible sensors, expected delay, and label rule. Include negative controls that look similar but are healthy, such as specular glare, occlusion, and exposure changes. Include physically unobservable cases labeled unknown or unsupported; these must not be scored as visible-damage misses.

Tie minimum detectable damage to the instrument. For example, a camera with focal length expressed in pixels produces an approximate projected defect size of focal_length_pixels × defect_size_metres / range_metres, before viewing angle, blur, and occlusion. A defect only one pixel wide cannot justify a reliable structural diagnosis. Freeze size/range/angle bins and the minimum number of resolved pixels from synthetic calibration targets, then report performance by bin. A render cannot establish hidden cracks, subsurface material strength, or optical wavefront performance without a corresponding model and evidence.

## 5. Data & Training Program

### Data Sources

Keep the staged raw corpus and its manifest as immutable inputs. NASA geometry anchors shape but an outreach mesh is not certified engineering geometry. Horizons states anchor ephemeris and illumination with validated interpolation. Measured solar spectra and optical constants inform material and sensor models. Telescope astronomy images and spectral cubes are background/context material; they are not exterior telescope damage photographs or spacecraft health telemetry. SPEED+ supports a separately defined spacecraft pose transfer study; its target and label semantics differ from JWST. Synthetic faults remain synthetic even when the class is motivated by a real commissioning event.

Record the provenance category for each parameter and example: measured public data; published reference value; calibrated approximation; or assumed synthetic stress case. Record license and redistribution permission for raw assets, textures, datasets, and pretrained weights. Real flight data, if subsequently obtained, receives its own held-out validation track rather than being silently mixed into the synthetic test set.

### Split Design

Generate temporal episodes, not only shuffled still images. Sample target/component, geometry variant, epoch/attitude, camera properties, defect family/severity, sensor biases, actuator uncertainty, and permitted environmental conditions. Couple variables through their physical causes. A thruster fault changes motion, residuals, and potentially fuel use; its label must not be deterministically encoded in a renderer style or random seed.

Use the documented project seed 50 as the root of a reproducible seed registry. Derive independent training, validation, event, sensor and renderer streams from stable identifiers, never worker order or a language runtime hash. Keep all frames from an episode, all renderer twins, related source assets, and all descendants of one defect realization in a single split. Freeze deterministic split manifests before training. Separate training, development, locked JWST tests, Roman zero-shot tests, and any explicitly budgeted Roman adaptation set. Roman test labels do not select models or thresholds. Support for Roman in code does not by itself demonstrate transfer.

The sequence rollout store is distinct from the publication still-image benchmark. Its sampling rate, compression, healthy exposure duration, event balance, and label synchronization are budgeted separately. Use uncertainty and error analysis on development data to target additional generation. Record acquisition decisions and keep final tests locked. Group 2 owns the data selection; Group 3 supplies physically valid trajectories.

### Model Progression

1. **Sep 14, 2026-Sep 25, 2026:** repair the generation and rollout paths, establish the observation schema, and run small full-path pilots. Fit simple supervised baselines and deterministic sensor/physics tests. Learning experiments may run on development data while the gate is repaired, but learned-policy headline claims wait for the scripted gate.
2. **Sep 28, 2026-Oct 9, 2026:** train the from-scratch segmentation baseline; produce a first temporal fault model and a behavior-cloning policy. A temporal convolutional network is a useful first time-series model because it learns patterns across a fixed history window. Compare it with simple residual thresholds. Run a learned sensor-conditioned mission pilot by Oct 9, 2026.
3. **Oct 12, 2026-Nov 6, 2026:** fine-tune a pretrained visual backbone; compare a temporal convolutional model with a gated recurrent model if development errors justify it; fuse image features and sensor histories with missingness and uncertainty. Train behavior cloning and Proximal Policy Optimization (PPO), a reinforcement-learning method that updates a policy while limiting update size. Use a constrained controller beneath the learned mission policy. Measure any benefit of demonstration warm starts.
4. **Nov 2, 2026-Nov 13, 2026:** finish the prescribed seed campaigns, data-scaling checks, calibration and ablations, and finalize checkpoints. Evaluate resource-matched model candidates using development data only. Save the exact chosen checkpoint, preprocessing, label map, normalizer, calibration parameters, and inference runtime.
5. **Nov 16, 2026-Nov 27, 2026:** execute frozen test matrices. No additional training on final-test feedback. Reruns correct documented execution faults; scientific changes create a new version and an explicitly separate evaluation.

The core learned contribution is image/telemetry diagnosis and a learned adaptive mission decision. Solver-verified language-model training may consume released artifacts later as a stretch track without displacing these models.

### Training Regime

Groups 2 and 3 publish a scaling pilot by Oct 9, 2026 that reports data count or environment steps, wall time, device memory, validation metric, seed spread, and failure cases. Allocate larger budgets only when the pilot identifies a plausible gain from more data or optimization. Use staged budgets, for example small/medium/large runs at 1×, 3×, and 10× samples or steps, with the actual counts set from observed throughput. Save learning curves at fixed intervals and keep identical validation scenarios across budgets.

Each production run specifies maximum steps/epochs, validation cadence, stopping rule, checkpoint cadence, numerical-failure criteria, and restart behavior. Group 2’s final comparisons use at least three training seeds; Group 3’s learned policies use at least five. Stop a converged run when its prespecified development criterion is met, not because a single lucky evaluation passes. Conversely, training time does not substitute for data validity, observable labels, or a causal task design. Report the number of independent trajectories and defects as well as frames and updates.

## 6. Integration Schedule

The following comparison shows how the three groups converge. Earlier completed milestone evidence remains historical. The new dates move scientific freezes earlier and protect the final release window.

Columns: Date, Group 1 planned output, Group 2 planned output, Group 3 planned output, Integrated gate.

- **-Sep 18, 2026**
  - **Group 1 planned output:** Existing scene/Roman evidence indexed; specification inputs
  - **Group 2 planned output:** One generator path, working launcher, rejecting schema, fixed sample
  - **Group 3 planned output:** One active environment, valid smoke and recovery ledger
  - **Integrated gate:** Recovery and interface leads identified; live compute map recorded
- **Sep 25, 2026**
  - **Group 1 planned output:** Sensor/actuator/frame/physics assumptions frozen
  - **Group 2 planned output:** Metric, split, sensor and observability protocol frozen
  - **Group 3 planned output:** Scripted credibility gate; mission envelope and time model frozen
  - **Integrated gate:** No ambiguous truth/observation or unit/frame specification
- **Oct 2, 2026**
  - **Group 1 planned output:** Fault geometry and validated physical inputs
  - **Group 2 planned output:** Temporal sensor/fault pilot data
  - **Group 3 planned output:** Independent dynamics validation and sensor-state pilot
  - **Integrated gate:** Physics and measurement evidence complete for production pilot
- **Oct 9, 2026, M3**
  - **Group 1 planned output:** Fidelity scene release
  - **Group 2 planned output:** Tier 1 results and early learned feaSep 14, 2026tures
  - **Group 3 planned output:** Learned sensor-conditioned inspection pilot
  - **Integrated gate:** An image/telemetry-driven model changes a permitted inspection action
- **Oct 16, 2026**
  - **Group 1 planned output:** Stable renderer/sensor settings
  - **Group 2 planned output:** Full perception-to-action adapter and development error analysis
  - **Group 3 planned output:** Paired-renderer pilot and rollout evidence
  - **Integrated gate:** Same specification works through all groups
- **Oct 23, 2026, M4**
  - **Group 1 planned output:** Scientific content candidate fixed
  - **Group 2 planned output:** Production generation on the same content candidate
  - **Group 3 planned output:** Evaluation cell matrix and compute plan
  - **Integrated gate:** Model-visible content/settings fixed; full generation and seed campaigns underway
- **Nov 6, 2026**
  - **Group 1 planned output:** Final science scene and Roman adapter frozen
  - **Group 2 planned output:** Final dataset, splits and quality evidence frozen
  - **Group 3 planned output:** Training continues on frozen inputs
  - **Integrated gate:** Late scene/data changes are critical fixes only
- **Nov 13, 2026, M5**
  - **Group 1 planned output:** Evaluation support only
  - **Group 2 planned output:** Final model/calibration package
  - **Group 3 planned output:** Final policies and inference adapters
  - **Integrated gate:** Checkpoints and benchmark protocol frozen
- **Nov 16, 2026-Nov 27, 2026**
  - **Group 1 planned output:** Diagnose reproducible scene failures
  - **Group 2 planned output:** Locked perception, fusion and transfer evaluation
  - **Group 3 planned output:** Locked closed-loop and paired evaluation
  - **Integrated gate:** Checkpointed jobs span Thanksgiving; no manual dependency on the holiday
- **Nov 30, 2026, M6**
  - **Group 1 planned output:** Final evidence references
  - **Group 2 planned output:** Final benchmark/data findings
  - **Group 3 planned output:** Final policy/mission findings
  - **Integrated gate:** Results and claims freeze
- **Dec 4, 2026, M7**
  - **Group 1 planned output:** Reuse and fidelity reports complete
  - **Group 2 planned output:** Data/model cards complete
  - **Group 3 planned output:** Mission report and taxonomy complete
  - **Integrated gate:** Paper, video, documentation content complete
- **Dec 7, 2026-Dec 9, 2026**
  - **Group 1 planned output:** Clean reproduction
  - **Group 2 planned output:** Clean sample regeneration and metric reproduction
  - **Group 3 planned output:** Checkpoint replay and table reproduction
  - **Integrated gate:** X-06 passes or remaining failed criteria are explicitly recorded
- **Dec 10, 2026**
  - **Group 1 planned output:** Published asset package
  - **Group 2 planned output:** Published dataset/model package
  - **Group 3 planned output:** Published autonomy/evaluation package
  - **Integrated gate:** X-07 final versioned release by 17:00 Pacific

### Critical Path

The critical path is specifications → validated physical/sensor pilot → learned diagnosis and sensor-conditioned action → frozen scene/data → final checkpoints → locked evaluation → reproduction → release. Development stubs keep teams productive before each input arrives. They do not replace the final integrated gate.

Fix model-visible geometry, materials, sensors and fault distributions in a scientific content candidate by Oct 23, 2026. Production data references its exact hashes. Nov 6, 2026 is the final validated manifest/custody seal, not permission to introduce new appearance on the day data generation finishes. Any critical content repair triggers regeneration and retraining/re-evaluation impact review for affected shards/models. Protect the Nov 13, 2026 checkpoint freeze and Dec 7, 2026-Dec 9, 2026 reproduction window. By Oct 23, 2026, reserve the full evaluation budget. If capacity is insufficient, remove optional experimental factors before the matrix freezes, book additional approved capacity, or record an unmet scope item. Please preserve the stated core models, data floor, seed counts, and learned integration. Report incomplete performance honestly on Dec 10, 2026.

## 7. Handoff Details

Every handoff includes a versioned artifact path, manifest and hashes, schema/version, source revision, resolved configuration, known limitations, acceptance result, and a minimal consumer example. Dependencies refer to the dated draft, pilot, candidate or final subartifact named in the task card, not automatically to completion of an entire multi-month task. The sender records publication, and publication under the shared trees with its manifest completes the handoff. No receipt, acceptance, confirmation or sign-off from the receiving group is a completion condition for either group, and no task waits on another group's confirmation; the teams are independent. The publisher ships the specification test as the minimal consumer example; a receiving group that finds a problem reports it with the failure output, and the publisher answers with a new published version. Please use the individual review sections for feedback and support needs.

Columns: Handoff, Publisher → consumer, First usable version, Frozen production version, Contents and specification test.

- **H-01 Scene and target adapter**
  - **Publisher → consumer:** G1 → G2/G3
  - **First usable version:** Sep 18, 2026, existing releases reused
  - **Frozen production version:** Nov 6, 2026
  - **Contents and specification test:** Load target; verify labels, frames, colliders, cameras and manifest; swap JWST/Roman through configuration
- **H-01a Solar System Observatory demo system**
  - **Publisher → consumer:** G1 → G3, shared with all groups
  - **First usable version:** Sep 25, 2026, published at `/data/shared/assets/digital_twin/solar_system_observatory_v1`
  - **Frozen production version:** Nov 6, 2026, with the H-01 scene seal
  - **Contents and specification test:** The native Isaac Sim observatory at true scale (Sun, planets, Moon, Earth, JWST and Roman) with the VERITAS H inspector, its Director controls, the connected Earth to JWST to Roman to Earth mission archive and both target surveys. Group 3 extends it to autonomous flight, and every group may build on it as a shared asset. Hydrate the publication into a private attempt and launch to first frame with a clean Console; read the control catalog over the connector; replay the recorded mission and fly one encounter; consume state through `interface/v2/observatory_state_provider_v0.md`
- **H-02 Mission frames and physics parameters**
  - **Publisher → consumer:** G1/G3 → G2/evaluator
  - **First usable version:** Sep 25, 2026 assumptions; Oct 2, 2026 validation
  - **Frozen production version:** Oct 9, 2026
  - **Contents and specification test:** Epoch, origins, axes, mass/inertia, force model, time conversions, tolerances; same test state transforms correctly
- **H-03 Instrument and observation schema**
  - **Publisher → consumer:** G1/G2 → G3
  - **First usable version:** Sep 25, 2026
  - **Frozen production version:** Oct 2, 2026 pilot; compatible schema thereafter
  - **Contents and specification test:** Calibration, rates, timing, noise, validity, allowed observations; reject truth fields in deployment adapter
- **H-04 Fault taxonomy and event truth**
  - **Publisher → consumer:** G1/G2 → G3/evaluator
  - **First usable version:** Oct 2, 2026
  - **Frozen production version:** Oct 9, 2026
  - **Contents and specification test:** Mechanism, severity, component, masks and temporal effects; injected event matches geometry and sensor sequence
- **H-05 Temporal trajectories**
  - **Publisher → consumer:** G3 → G2
  - **First usable version:** Oct 2, 2026
  - **Frozen production version:** Nov 6, 2026
  - **Contents and specification test:** State truth in restricted label stream; permitted observations; commands and event timestamps; alignment and causal-order tests
- **H-06 Learned perception and diagnosis**
  - **Publisher → consumer:** G2 → G3
  - **First usable version:** Oct 9, 2026 pilot; Oct 16, 2026 full adapter
  - **Frozen production version:** Nov 13, 2026 checkpoint
  - **Contents and specification test:** Features, component probabilities, uncertainty, validity, normalizers and runtime; same saved input produces same prediction within frozen tolerance
- **H-07 Data/splits**
  - **Publisher → consumer:** G2 → G3/release
  - **First usable version:** Oct 9, 2026 accepted rolling training shards; full v0.2 Oct 23, 2026
  - **Frozen production version:** Nov 6, 2026 v1.0
  - **Contents and specification test:** Immutable split manifest and provenance; model training cannot open locked test labels
- **H-08 Policy and mission report**
  - **Publisher → consumer:** G3 → all groups
  - **First usable version:** Oct 16, 2026 pilot
  - **Frozen production version:** Nov 13, 2026 model; Nov 30, 2026 results
  - **Contents and specification test:** Checkpoints, decision trace, estimated/true state separation, metrics, case reports, constraints and evidence links
- **H-09 Failure feedback**
  - **Publisher → consumer:** G2/G3 → G1 and each other
  - **First usable version:** Oct 16, 2026
  - **Frozen production version:** Weekly through Nov 6, 2026
  - **Contents and specification test:** Reproducible failed case, proposed causal factor, metric effect; development-only prioritization, no test-driven tuning
- **H-10 Release evidence**
  - **Publisher → consumer:** All → X-03/X-06/X-07
  - **First usable version:** Nov 30, 2026
  - **Frozen production version:** Dec 4, 2026 content; Dec 9, 2026 audit
  - **Contents and specification test:** Tables generated from frozen run records, cards and instructions, hashes and reproduction receipts

Publish assets under `/data/shared/assets`, data under `/data/shared/datasets` and checkpoints/evaluations under `/data/shared/checkpoints`. Discover the current read-only source generation through each group’s entry document. Use writable personal development checkouts and retained run directories for work; do not make downstream groups depend on private home paths, another group’s active source tree, or unretained scratch. Scheduled cleanup must not remove release evidence. The later workstation guide says scratch is not deleted automatically by age, superseding the kickoff’s fourteen-day description; verify current retention policy and retain release evidence through manifests and managed custody regardless.

## 8. Compute & GPU-Hours

Two fully dedicated cards are made available for this project, which would provide an upper bound of ~4,000 card-hours before overhead, maintenance, other users and reservation policy. Allocate at most 80% of measured available capacity to planned work and reserve 20% for retries, evaluation variance and fixes. Work with Arthur for multi-hour jobs and always schedule resources using Slurm. Verify you have an adequate number of workers for optimum parallelized processing of GPU workloads.

### Capacity Model by Oct 9, 2026

- Generation hours = number_of_frames × measured_seconds_per_frame / 3600, calculated separately for each renderer, resolution and annotator set.
- Storage bytes = frames × measured_bytes_per_frame + temporal_streams + checkpoints + retained_replication_copies. Include temporary shards and sample regeneration headroom.
- Supervised training hours = epochs × training_examples / measured_examples_per_second / 3600, summed across candidates, seeds and ablations.
- Policy training hours = environment_steps / measured_environment_steps_per_second / 3600, summed across seeds and methods. Benchmark the actual sensor-conditioned environment; cartpole throughput is not a substitute.
- Evaluation hours = policy_variants × conditions × episodes_per_variant_condition × observations_per_episode × measured_render_seconds / 3600, plus state integration, inference, output and restarts. Use actual totals if seed-specific cells have different sizes.
- Completion date = queued start plus measured runtime at the allocated resources, with explicit retry reserve. Long-run schedules need checkpoint/resume and a terminal success marker.

For scale intuition only, one million frames at one frame per second costs about 278 card-hours before overhead. A 30-minute mission with one survey image every five seconds has 360 images. Four policy variants × four conditions × 100 episodes × 360 reference images require 576,000 reference images; at three seconds per image that is 480 card-hours for that renderer alone. These are arithmetic examples, not measured estimates. They show why the paired evaluation must be budgeted before November.

### Resource Priority

- **Sep 14, 2026-Oct 2, 2026:** short diagnostic jobs, scene/sensor validation, generator recovery, physics and controller gates. Parallelize CPU analysis and small model pilots; publish actual shared-device contention.
- **Oct 5, 2026-Nov 6, 2026:** concurrent dataset production and model/policy campaigns in explicit booked windows. Prefer independent jobs on the two cards when efficient. Use distributed training only if a measured batch/throughput benefit offsets communication and simulator constraints.
- **Nov 9, 2026-Nov 13, 2026:** finish the planned seeds, calibration and chosen ablations. Core models take priority over optional graphics or language-model training.
- **Nov 16, 2026-Nov 27, 2026:** locked evaluation owns the required rendering windows. Holiday runs are checkpointed and have automated failure recording; a named on-call owner is assigned by Nov 20, 2026.
- **Nov 30, 2026-Dec 9, 2026:** reserve retries, reproducibility, table regeneration, and final video rendering from existing evidence.

All GPU work uses Slurm, the shared workload scheduler. Use its current local policy, not stale command assumptions copied between attachments. Preserve local run metadata and terminal scheduler status; MLflow is an optional tracking mirror. Expensive runs checkpoint at a declared interval no longer than one hour of recomputation, emit heartbeats, and pass a kill/resume drill before production.

## 9. Benchmark Protocol

### Core Comparisons

Compare scripted inspection, learned behavior cloning, state-observation PPO, and the core learned sensor-conditioned adaptive inspector. Every comparison reports sensor privileges, controller, safety filter, mission time, available fuel, target, renderer, and training compute. Match these factors where they are not the experimental variable. The state-only PPO renderer pair is a negative control: changing pixels cannot demonstrate a perception gap when the actor never receives pixels or pixel-derived features.

The minimum primary matrix contains JWST nominal, JWST combined stress, Roman zero-shot nominal, and Roman zero-shot stress. Freeze exact stress ranges and whether cooperative telemetry is permitted. Add single-factor diagnostic panels for lighting/glare, sensor dropout/latency, actuator uncertainty, damage size and material changes. Larger factorial grids, additional external datasets, target adaptation and generative augmentation follow only after the primary matrix fits the budget. Keep adaptation results separately labeled.

Use two distinct renderer experiments: fixed-trajectory paired images isolate perception sensitivity; closed-loop paired missions allow trajectories to diverge after image-dependent decisions. Pair starting states, event definitions, random-number substreams, mission budgets, and checkpoints. Keep nominal sensor timing the same across renderer modes for the fidelity experiment; measure wall-clock runtime separately. A separate latency experiment models actual compute delay. This prevents slow offline reference rendering from masquerading as a physical control failure.

### Statistical Guidance

Predeclare primary outcomes, minimum useful effects, comparison families, and treatment of crashes/aborts. Preserve all started evaluation episodes in the ledger; report censoring and execution failures. Estimate paired differences rather than relying solely on whether two marginal confidence intervals overlap. Use seed-level and episode-level uncertainty and report the limited precision of five trained seeds. For large exploratory comparisons, distinguish corrected confirmatory results from exploratory findings.

The 100-episode requirement is a floor, not a precision guarantee. Before the Oct 23, 2026 booking, G2-26 sizes independent positive events per claimed fault class and healthy exposure per reported condition. With zero false alerts, approximately 30 healthy mission-hours are needed for a one-sided 95% Poisson upper rate bound of 0.10 per hour; correlated episodes need a different model or more exposure. Supplement the core matrix when it cannot support the claimed recall/rate bounds, and include those extra missions in X-09.

The main claim should answer: **Does learned multimodal diagnosis improve information gathered by safe autonomous inspection under fixed mission resources, and how does that benefit change under renderer and target shifts?** A secondary claim can quantify which fidelity or sensing improvements materially change outcomes. Roman plus JWST demonstrate a pipeline and a measured two-target transfer study; they do not establish performance on every telescope.

### Core Ablations

1. Images only versus telemetry only versus fused diagnosis, with missing-data tests.
2. Frozen survey path versus learned next-view selection, with matched controller and sensors.
3. Behavior cloning versus reinforcement learning, with documented demonstration and step budgets.
4. Domain randomization removed or restricted versus the full physically justified distribution.
5. Confidence-aware response versus uncalibrated scores, including unknown and unobservable cases.
6. Nominal actuator/sensor model versus realistic latency, noise, minimum impulse and degradation.

Primary models retain the prescribed training seed counts. Lower-cost exploratory ablations must be labeled exploratory; they cannot be presented with the evidential strength of the primary campaign.

## 10. Cross-group Work Packages

The original X-01 through X-07 identities are retained. New X-08 through X-15 make shared work explicit. Task owners may allocate implementation to the named support roles; the owner helps keep the evidence complete and easy to find.

### X-01 Kickoff Artifact Gate

- **Owner:** delivery owners with Program Director coordination. **Window:** historical Jul 25, 2026-Jul 31, 2026 preserved; Sep 14, 2026-Sep 18, 2026 reconciliation only. **Dependencies:** source plans and current decisions.
- **Goal and work:** preserve completed items; align each group’s decision log, progress register, role record and acceptance targets. Resolve G1-20’s missing definition without renumbering other work.
- **Deliverables:** versioned implementation baseline, source-to-task crosswalk, owner/status register and deadline-change record.
- **Completion:** every preserved and new task appears once in the register with owner, due date, dependency, output and deciding bar; all release work finishes by Dec 10, 2026; contradictory historical decisions are identified. No historical attendance record is required.
- **Handoff:** usable backlog to all three group leads Sep 18, 2026. Later weekly updates are maintenance of this record.

### X-02 Team Execution Verification

- **Owner:** Arthur Perotti with each delivery owner. **Window:** preserve original Aug 7, 2026 evidence; check unresolved Group 2/3 execution Sep 14, 2026-Sep 16, 2026. **Dependencies:** active scheduler and canonical source generation.
- **Goal and work:** demonstrate that each group can execute its actual package through Slurm and retain evidence. Reuse valid existing authorized-member runs. Repair source-root/launcher and environment mismatches, then run the same package used by notebooks and batch execution.
- **Deliverables:** one valid execution record per group with configuration, source/input hashes, logs, output manifest and terminal scheduler state; current device/runtime identity.
- **Completion:** all three packages execute successfully from their documented roots; unresolved environment issues have a dated fix owner. Optional MLflow authentication does not determine the pass.
- **Handoff:** device/environment evidence to G2-15 and G3-15 by Sep 16, 2026; Group 1 completed execution is retained.

### X-03 Paper

- **Owner:** David W. Trott. **Support:** Seema Kavatkar, Crystal Huang, Yi-wei Liu and task authors. **Window:** Oct 16, 2026 outline; Nov 2, 2026 methods draft; Nov 30, 2026 results; Dec 4, 2026 content complete. **Dependencies:** X-11, group evidence and frozen evaluation.
- **Goal and work:** formulate hypotheses, document data and physics limitations, compare baselines fairly, and write results from generated tables. Keep introduction and methods moving while experiments run. Document negative results and uncertainty rather than only successful clips.
- **Deliverables:** conference-style manuscript, references, generated figures/tables with sidecars, reproducibility appendix, limitations, and claim-to-artifact index.
- **Completion:** every quantitative statement resolves to a frozen artifact or cited source; every performance claim names the test population and confidence interval; methods reproduce the reported evaluation; no unverified novelty or flight-readiness statement.
- **Handoff:** full content to X-06 Dec 4, 2026, corrected final to X-07 Dec 9, 2026. Venue selection follows the evidence; submission acceptance is outside this deadline.

### X-04 Research Video

- **Owner:** Sarthak Baral for assembly. **Support:** Gwen Sarapata for rollouts, Arturo M. Gamboa for dataset visuals. **Window:** Nov 23, 2026-Dec 4, 2026; final encoding by Dec 9, 2026. **Dependencies:** accepted mission evidence and X-03 claims.
- **Goal and work:** explain the research question, input measurements, learned decision, outcome, and benchmark comparison in 60-90 seconds. Use actual recorded model rollouts and overlays generated from their time-aligned metrics.
- **Deliverables:** video, captions, source-shot manifest, associated run IDs and a still-image fallback.
- **Completion:** all displayed metrics agree with result sidecars; the learned action is visibly tied to measurements; synthetic and real source material are labeled; duration and encoding play in a clean environment.
- **Handoff:** content Dec 4, 2026 and verified final media to X-07 Dec 9, 2026. A 4K mission film is optional only after the baseline cut is complete.

### X-05S Mission Rehearsal Demo (Stretch)

- **Owners:** Gwen Sarapata and Jonathan Cirone, with Gwen coordinating delivery; Seema Kavatkar supports the scene. **Window:** Nov 30, 2026-Dec 4, 2026, repair by Dec 9, 2026. **Dependencies:** frozen integrated policy and mission-report path.
- **Goal and work:** replay or run the actual inspection from approach through diagnosis and retreat in the viewport, showing model uncertainty and interventions. Package a deterministic recorded replay if a live run is unsuitable for presentation.
- **Deliverables:** documented launch configuration, replay, fallback video and resource needs.
- **Completion:** the displayed run resolves to a valid checkpoint/configuration and result; it starts from documented instructions; successful presentation is recorded. Failure does not change the required research release status.
- **Handoff:** optional showcase to X-07 by Dec 9, 2026. No public event submission or external communication is performed by this plan.

### X-06 Reproducibility Audit

- **Owner:** delivery owners, with David coordinating the consolidated checklist and Arthur the environment. **Window:** preflight Nov 16, 2026-Nov 20, 2026; final Dec 7, 2026-Dec 9, 2026. **Dependencies:** frozen packages and Dec 4, 2026 documents.
- **Goal and work:** in clean environments, execute each package from its published instructions; load both targets, regenerate the fixed sample, load checkpoints, rerun specified evaluation cases, and regenerate the full result tables from frozen records. A second person is useful but not required by D-112.
- **Deliverables:** environment manifest, exact commands, outputs/hashes, sample byte comparisons, checkpoint predictions, reproduced metrics, issue log and final audit receipt.
- **Completion:** no private source-tree or author-memory dependency; all required steps succeed; regenerated tables match frozen metrics within the prespecified numerical tolerances. Distinguish replaying a checkpoint, retraining a model, regenerating data, and reproducing a published table. The December drill need not rerun months of training; representative retraining evidence and full training recipes must already exist.
- **Handoff:** pass/fail evidence for each release criterion to X-07 by Dec 9, 2026. Corrections preserve original failed records.

### X-07 Final Release

- **Owner:** Arthur Perotti, with the three group leads coordinating their packages. **Window:** Dec 9, 2026-Dec 10, 2026. **Dependencies:** X-03, X-04, X-06, and all required group release tasks.
- **Goal and work:** assemble a versioned benchmark with release notes, stable manifests, pinned code/runtime, schemas, data/model cards, results, report templates, and reconstruction instructions. Verify that all release paths resolve and that published references do not point into unretained scratch.
- **Deliverables:** the versioned research release and master release manifest, paper/video, evidence index and status of every acceptance criterion.
- **Completion:** all artifact gates pass; performance gates are reported with their actual pass/fail state; release contents reproduce the declared claims; no unresolved critical scientific-validity defect is hidden. A partial or negative-result release is labeled accordingly.
- **Handoff:** completed project package by Dec 10, 2026. This plan’s document delivery does not itself publish code, send messages, or release project assets externally.

### X-08 Mission Envelope & Evidence Authority (New and Important!)

- **Owner:** David W. Trott. **Support:** Michal Maciejewski, Haibin Zhang, Chi Chun Siu, Yaimara Gonzalez Pineiro. **Window:** Sep 14, 2026-Sep 25, 2026. **Dependencies:** G1-21, G2-16, G3-16.
- **Goal and work:** define the exact mission being simulated: target configuration, encounter region, nominal 30-minute duration, start-state ranges, target attitude/rates, inspectable components, cooperative versus noncooperative observations, disturbance bounds, abort thresholds, and supported fault classes. Derive speed and clearance from stopping distance and uncertainty. Assign one owner per physical parameter.
- **Deliverables:** mission profile, fidelity/assumption register, measurement specification, error budget and observability matrix.
- **Completion:** every actor input has a physically plausible acquisition path; every scored fault is observable under its declared conditions; every approximation has a validity interval and a test. No target-specific operational limit is invented as a NASA requirement.
- **Handoff:** frozen profile to all generation, training and evaluation tasks Sep 25, 2026; validated pilot addendum Oct 2, 2026.

### X-09 Measured Compute & Storage Plan (New but Optional)

- **Owner:** Arthur Perotti. **Support:** Arturo M. Gamboa, Christian Coffrant, Justin Wei. **Window:** Sep 14, 2026 initial map; Oct 9, 2026 capacity plan; Oct 23, 2026 evaluation reservations. **Dependencies:** actual hardware/scheduler and group throughput pilots.
- **Goal and work:** measure real renderer and sensor-policy throughput under actual allocations, account for generation, seed sweeps and evaluation, and assign booked windows and retry reserve. Confirm retained storage and cleanup exceptions.
- **Deliverables:** dated resource map, benchmark records, executable job matrix, capacity-versus-demand calculation, storage projection and named run monitoring.
- **Completion:** planned core jobs fit before freezes at no more than 80% of available measured capacity; all expensive paths pass resume tests; renderer compatibility is proven on assigned devices; optional work has no unbudgeted claim on the critical path.
- **Handoff:** generation/training plan Oct 9, 2026 and locked evaluation schedule Oct 23, 2026; update weekly from actual consumption.

### X-10 Cross-Package Interface Implementation (New and Important!)

- **Owner:** Crystal Huang. **Support:** Swapnil Daingade, Chi Chun Siu, Gwen Sarapata, Justin Wei. **Window:** Sep 14, 2026-Oct 16, 2026. **Dependencies:** H-01 through H-06.
- **Goal and work:** implement one versioned specification for target, frame/time, observations, anomaly belief and action/report. Write rejecting fixtures for wrong units, stale measurements, unknown versions, missing modalities and unauthorized truth fields. Run the complete path using published packages.
- **Deliverables:** schema files, compatibility fixtures, consumer examples and H-01 through H-06 integration receipts.
- **Completion:** both JWST and Roman can be selected through target configuration; all consumers agree on labels/units/time; stale or missing data produces explicit invalidity/uncertainty rather than an invented valid value; first learned integration by Oct 9, 2026 and complete adapter by Oct 16, 2026.
- **Handoff:** stable adapter package to all production jobs Oct 16, 2026.

### X-11 Benchmark Registration & Claim Rules (New and Important!)

- **Owner:** David W. Trott. **Support:** Yi-wei Liu, Crystal Huang, Justin Wei. **Window:** Sep 18, 2026-Sep 25, 2026 definitions; Oct 23, 2026 final costed cell matrix; Nov 30, 2026 final claims. **Dependencies:** G2-17/G2-26 and G3-08/G3-09.
- **Goal and work:** register primary outcomes, splits, seed policy, policy-information privileges, sample units, controlled renderer comparison, statistical method, effect-size target and claim boundaries before locked test execution.
- **Deliverables:** protocol version, split hash, seed registry, condition list, table schema and decision-point records.
- **Completion:** no sample leakage across episodes/renderer pairs/defect families; all result cells have a defined denominator and confidence interval; dataset scale and evaluation size fit X-09; Roman zero-shot and adapted evaluations are separate.
- **Handoff:** frozen definitions Sep 25, 2026; final matrix to Justin Oct 23, 2026; claim-to-evidence list to X-03 Nov 30, 2026.

### X-12 Learned Integrated Mission Gates (New and Important!)

- **Owner:** David W. Trott. **Support:** Chloe Seo, Yaimara Gonzalez Pineiro, Gwen Sarapata, Jonathan Cirone. **Window:** Oct 2, 2026-Nov 13, 2026, followed by locked evaluation. **Dependencies:** validated world, G2-06/G2-23 early trained visual outputs for Oct 9, 2026 and G3-19/G3-20; G2-20 adds the multimodal diagnosis adapter for Oct 16, 2026 and final fusion training.
- **Goal and work:** prove that learned visual/telemetry evidence changes a mission decision without privileged truth. Use a controlled pair with the same initial state and budget but different sensor evidence; record belief, candidate action, applied action, and reason for any safety override. Compare learned next-view selection with a fixed survey policy.
- **Deliverables:** Oct 9, 2026 pilot, Oct 16, 2026 integrated report, Nov 13, 2026 model-ready receipt, plus final evaluated mission records.
- **Completion:** the causal observation-to-decision path is exercised; same-controller/same-sensor comparisons are reproducible; no inspection success is claimed solely from scripts or state-only policies; final performance is assessed against frozen coverage, safety, diagnosis and adaptive-benefit bars.
- **Handoff:** checkpoint and inference package to full evaluation Nov 13, 2026; evaluated learned benefit to X-03 Nov 30, 2026.

### X-13 Group Coordination & Weekly Progress (New but Optional)

- **Owner:** Crystal Huang for Group 2 and David W. Trott for Group 3; each owns their recovery ledger. **Window:** Sep 14, 2026-Sep 25, 2026 recovery; weekly maintenance through Dec 10, 2026. **Dependencies:** X-01/X-02.
- **Goal and work:** inventory useful current implementations, choose one production path, relocate accepted code out of audit scratch, repair known failures, and assign each member a primary deliverable and a secondary unblock task. Relate every active experiment to a task hypothesis and metric.
- **Deliverables:** Sep 16, 2026 source/execution inventory; Sep 18, 2026 runnable package and progress ledger; Sep 25, 2026 recovery-gate evidence.
- **Completion:** no competing unnamed production path; Group 2 publishes a validated fixed sample; Group 3 publishes a full scripted-gate archive; each member has one active primary output and a next due date. Preserve valid older work rather than rebuilding it merely to create activity.
- **Handoff:** recovery evidence to all-hands Sep 26, 2026. Thereafter owners update results before the Saturday 08:00 Pacific meeting; blockers older than one working day have an owner and a concrete next action.

### X-14 Operator Adoption & Servicing-Inspection Report (New and Important!)

- **Owner:** Seema Kavatkar for adoption documentation. **Support:** David W. Trott for mission findings, Crystal Huang for data, Gwen Sarapata for execution. **Window:** Oct 16, 2026 report specification; Nov 16, 2026-Dec 4, 2026 worked examples. **Dependencies:** G1 target adapter/reuse, G2 diagnosis and G3 report interface.
- **Goal and work:** document how a new mission team supplies a target mesh and reference properties, defines sensor/actuator assumptions, chooses inspection regions, runs the benchmark, and reads the results. Provide one JWST and one Roman mission case with condition estimates, uncertainty, uninspected area and next-data needs.
- **Deliverables:** onboarding guide, target-adapter template, machine-readable and human-readable mission reports, reference case configurations and an assumption checklist embedded in the template.
- **Completion:** the guide executes without private knowledge; each recommendation points to observations and a validated model scope; unsupported hidden damage remains unknown; reports quantify the data needed before any capture/reboost study.
- **Handoff:** complete operator-facing package to X-06 Dec 4, 2026.

### X-15 Scientific Freeze & Change Impact (New and Important!)

- **Owner:** Arthur Perotti for artifact custody; delivery owners for scientific impact. **Window:** Oct 23, 2026-Dec 10, 2026. **Dependencies:** X-09/X-11 and group freezes.
- **Goal and work:** create immutable release candidates; fix model-visible scientific content Oct 23, 2026, seal scene/data manifests Nov 6, 2026 and freeze models Nov 13, 2026; record every later fix with affected hashes, split/metric impact and required reruns. Protect test data and retained evidence from scratch cleanup.
- **Deliverables:** freeze manifests, compatibility lock, correction ledger, license inventory and result provenance graph.
- **Completion:** every final figure traces through metrics → episodes → policy/data/scene/configuration/runtime; all corrections preserve old records; no figure mixes incompatible releases; all mandatory assets can be redistributed or regenerated under documented terms.
- **Handoff:** evidence index Nov 30, 2026, content freeze Dec 4, 2026, final custody/manifest to X-07 Dec 10, 2026.

## 11. Decisions & Support

- **DP-1, schema freeze:** preserve the original Sep 4, 2026 v1 record. Crystal completes recovery and versioned extensions by Sep 25, 2026; consumers test the compatible schema by Oct 2, 2026.
- **DP-2, mid-tier baseline:** Jonathan and David decide by Oct 9, 2026 whether Model Predictive Control (MPC), which optimizes future control actions over a moving horizon, or visual servoing adds a distinct scientific comparison. This optional controller experiment must not absorb the core learned mission planner.
- **DP-3, dataset scale:** Crystal and Arturo confirm the planned production count, event coverage, storage and time on Oct 9, 2026, earlier than the original Oct 23, 2026 decision; review actual throughput Oct 23, 2026. Retain the original data floor and disclose every changed scope dimension.
- **DP-4, evaluation matrix:** Justin and David use the Oct 16, 2026 development pilot to freeze the costed primary and diagnostic cells by Oct 23, 2026. Keep the four primary target/condition cells and core policy comparisons visible.
- **DP-5, claims:** David and delivery owners choose supported claims Nov 30, 2026, after all required evaluations. Failed targets remain visible in the release scorecard.

Escalate a physical-validity or observation-leakage defect immediately to the relevant model owner and David; stop claims and affected production jobs until its impact is bounded. Escalate a compute/access blocker lasting more than one hour to Arthur under the existing infrastructure rule. Escalate a handoff more than two working days late to the delivery owners with the failing consumer test and proposed recovery date. After three failed scientific iterations, review data, model, and objective instead of repeating the same run for longer.

### Main Risks & Response

- **Insufficient validated spacecraft parameters:** use declared uncertainty ranges and sensitivity tests; rank where real engineering data would materially change the conclusion. Assign the source and validity gap to G1-21/G1-26.
- **Glare or low-resolution damage makes labels unobservable:** strengthen G2-19 detectability bins and G3 close-up planning; retain unknown cases and report conditional recall.
- **Renderer comparison has no causal route into the actor:** use the core G3-19 learned sensor path and a state-only negative control; publish the actual renderer names.
- **Two-target transfer fails:** retain Roman results and error decomposition; a separately budgeted adaptation experiment may explain the gap without replacing zero-shot results.
- **Training overlaps the evaluation window: please protect the** Oct 23, 2026 capacity plan and Nov 13, 2026 checkpoint freeze; stop optional sweeps first.
- **A good synthetic model overstates real applicability:** publish a reality-gap inventory covering mesh accuracy, material properties, unknown fault distributions, unmodeled instruments and real telemetry gaps. A benchmark result supports the declared synthetic envelope.
- **Reproduction discovers hidden dependencies:** conduct the November preflight, then fix package paths and preserve sample fixtures before December’s final drill.

**You made it to the end of the most important alignment stuff!**

**Now you review your group’s full plan below:**

- Next page for Group 1;
- Page 51 for Group 2;
- Page 72 for Group 3.

## 13. Full Group 1 Plan

### Group 1 Digital Twin Project Plan

#### 1. Group 1 Goals and Deliverables

Group 1 builds the physical world in which the other groups collect data, train models and measure autonomous inspection. A digital twin here is a versioned model of target geometry, appearance, motion, environmental conditions and observable signals, with an explicit account of what has and has not been validated. A visually convincing telescope is only one part of that model.

The deliverable is a reproducible, configurable scene and physical interface for the James Webb Space Telescope (JWST), plus an exercised adapter for the Nancy Grace Roman Space Telescope. Group 2 uses these assets to generate synchronized images and telemetry and train perception and diagnosis models. Group 3 uses the same physical parameters and sensor interfaces to train an inspector that changes its observation plan in response to measured evidence. Group 1 makes those observations physically interpretable and provides ground truth for evaluation.

NASA means the National Aeronautics and Space Administration. NASA-sourced visualization assets provide public reference inputs; their detailed physical accuracy is established only to the extent supported by the validation records below.

The package helps us answer four questions:

1. What physical component, condition and damage state generated an observation?
2. What could an inspector with the declared sensors actually observe from this distance, direction, exposure and time?
3. How do geometry, illumination, sensor uncertainty and physical disturbances change learned inspection performance?
4. Can another team reconstruct the assets and replace the telescope through documented configuration, then reproduce the benchmark?

The December release is a research benchmark and mission simulation tool. Flight qualification, capture, docking and orbit raising are separate future validation programs. This boundary does not reduce the requirement for real measurements, learned decisions and useful inspection results in the simulator.

#### 2. Preserve Current Work and Reconcile the Source Plans

##### 2.1 Status Authority

The user’s Sep 12, 2026 update establishes that Group 1 meets its week 1 through week 6 targets. Those tasks remain completed. The Aug 31, 2026 audit is a historical diagnosis, not the current Group 1 backlog. No member should rerun or modify the sealed milestone merely to satisfy an old audit row.

The supplied Group 1 README, START_HERE and decision log additionally report:

- The milestone M2 record is sealed, with later safe replay, clean-clone reproduction and custody addenda. Decision D-151 reports clean-clone reproduction; the current plan cites this as supplied evidence, not a run performed while preparing this plan.
- Roman reconstruction and the target_swap_benchmark were published in September under D-160 through D-180. That is completed asset reuse evidence. It is not yet evidence that a learned inspector transfers successfully to Roman.
- Epoch flight stages for both telescopes exist; flight_stages_v2 adds calibrated frames, measured star-map alignment and mounted cameras under D-183 through D-189. Replaying prescribed trajectories is an existing asset capability. Closed-loop force integration and sensor-fed autonomous inspection require separate validation.
- microgravity_experiments_v1, force_attitude_dynamics_v1, deployment_mechanisms_v1 and thermal_optics_v1 are named in the current README. The attachments do not establish complete acceptance results for all of them. Their protocols and retained evidence must be indexed before claiming them as complete.

Use status labels **completed per supplied record**, **existing component requiring new-scope validation**, **planned extension**, **blocked with dated reason**, and **accepted against new bar**. A proposed threshold is never a measured result.

##### 2.2 Ownership and Operating Decisions

The detailed twin plan’s ratified Jul 27, 2026 role rotation and D-116 make Arthur Perotti Group 1 delivery owner, superseding the older kickoff table that listed Seema Kavatkar. Seema remains responsible for validation, assembly support and documentation. Existing named task leads remain responsible for their technical work.

- **Arthur Perotti: scope clarity, delivery coordination, capacity, and platform support. Helps review release evidence and work through cross-group questions.**
- **Swapnil Daingade:** reconstruction, OpenUSD automation and target adapters. OpenUSD means Open Universal Scene Description, the layered scene format used throughout the project.
- **Sarthak Baral:** validation, packaging, render measurement and replay evidence.
- **Chenchen Shen:** semantic component labels, inspection regions and anomaly ground truth.
- **Michal Maciejewski:** physical scale, material properties, environment, frames and inspector physical specification.
- **Seema Kavatkar:** validation specifications, assembly co-build, documentation, claim traceability and release coordination.

D-109 through D-112 replaced named-user repetitions and reciprocal audits with checks against artifacts and clean documented execution. These technical execution practices still apply. Each handoff names its recipients and a target date, and it is complete when it is published under the shared trees with its manifest. No receipt, acceptance or sign-off from another group is a completion condition, the recipient need not execute the command, and a second human execution is not a technical acceptance criterion. Please add your review and support needs in the Group 1 review section. Source review continues under the current GitTemu contribution rules.

##### 2.3 Task Identities and Scope Additions

All kickoff task identifiers G1-01 through G1-16, including the S suffixes, are retained with their original titles. The detailed twin plan’s G1-17, G1-18 and G1-19 are incorporated explicitly. Decision D-025 references a G1-20 in an unavailable revision 5; its identity is reserved rather than overwritten. Arthur indexes that historical identity by Sep 18, 2026. New tasks start at G1-21.

The original Stretch wording is preserved for task continuity. G1-21 through G1-27 add new and important epoch, physical anomaly, and observation capabilities for the expanded mission. Please review how these tasks connect to your existing work and flag any help needed. Anomaly data are central to the inspection benchmark; cinematic work and additional material realism remain optional.

#### 3. Physical and Scientific Specification

##### 3.1 Mission Model and Fidelity Boundaries

JWST operates around the Sun-Earth second Lagrange point, commonly called L2. A Lagrange point is a location in a rotating gravitational system; the observatory follows a trajectory around that region. Its inspection problem is not modeled as a spacecraft in low Earth orbit. [NASA’s Webb orbit description](https://science.nasa.gov/mission/webb/orbit/) grounds this mission choice. Roman is a second L2 mission target, with its own shape, surface properties, attitude restrictions and mission data.

The shared flight model must use an explicitly declared inertial frame and time scale, target reference trajectory, target attitude, relative inspector state and applicable perturbations. The [Jet Propulsion Laboratory Horizons manual](https://ssd.jpl.nasa.gov/horizons/manual.html) is the reference for interpreting retrieved frame, time and ephemeris fields. Group 3 owns the active dynamics and controller implementation. Group 1 supplies the target trajectory, physical parameters, coordinate mappings, environment and verification fixtures. Rendering an ephemeris replay is not validation of an inspector’s dynamics.

The Clohessy-Wiltshire equations describe linear relative motion around a circular two-body reference orbit. They may remain a teaching or comparison case, but they do not become the JWST L2 truth model by relabeling axes. The JWST production configuration needs an appropriate reference propagation and a documented validity envelope for any simplified training dynamics.

Separate these simulation products in every manifest:

- **Mission physics:** epoch-correct illumination, justified attitude, declared gravity and disturbances, calibrated sensor and actuator models.
- **Controlled scientific variations:** deliberately varied materials, faults, sensor settings or dynamics, with values and reason recorded.
- **Presentation images:** fill lights, camera-facing lighting and artistic exposure changes used for explanation. D-074 and D-182 describe such historical choices; these cannot silently enter mission training or evaluation.

Retain the existing rasterized-to-path-traced (R2P) task identifiers for continuity, but verify the actual renderer modes in the pinned installation. NVIDIA currently describes both RTX Real-Time 2.0 and RTX Interactive rendering as path-tracing-based. A comparison using those two modes measures a fast-renderer-to-reference-renderer gap; it must not claim to isolate rasterization versus path tracing unless the fast lane really uses rasterization. [NVIDIA renderer documentation](https://docs.omniverse.nvidia.com/materials-and-rendering/latest/rtx-renderer.html)

##### 3.2 Proposed Starting Validation Bars

These are proposed engineering checks for the Sep 25, 2026 protocol freeze, not claims of telescope hardware accuracy. Arthur and Michal confirm them using pilot evidence and publish them for the receiving measurement owners. Existing accepted historical bars remain attached to their historical releases.

- **Structural completeness:** all eight established acceptance dimensions pass. For JWST, preserve 18 independently posable primary segments and five separate sunshield layers. Roman uses its target-specific specification, including its monolithic primary mirror. All evaluable geometry has stable class and instance identifiers; intentional residual structure is explicitly labeled.
- **Frame consistency:** at least 100 transform cases, including axis, sign and quaternion edge cases; position round-trip residual at most 1 micrometer and rotation round-trip residual at most 0.000001 radians in the double-precision mathematical interface. Rendering precision is reported separately. The two tolerances test software consistency, not knowledge of the actual spacecraft pose.
- **Epoch environment:** at least three epochs including span endpoints and an interior epoch; additional interpolation checks at at least 20 held-out times. Proposed sun-direction discrepancy at most 0.01 degrees relative to independently computed vectors using the same declared inputs. Missing or out-of-range epochs fail visibly.
- **Geometry accuracy:** report component-specific dimensions and symmetric surface-distance distributions. D-164’s Roman outreach-model deviations and D-044’s JWST membrane-outline ambiguity remain explicit. A corrected model is a new version, never a retroactive claim that the original was dimensionally exact.
- **Radiometry:** calibrated diffuse-plate response within 5% of the analytic expectation over at least three nonsaturating settings; sensor saturation, shadow and specular cases are then reported separately. Uncalibrated background maps contribute no assumed physical irradiance.
- **Sensor geometry:** noiseless point-projection error at most 0.5 pixels over the field of view; depth error at most the larger of 1 millimeter and 0.1% of range on the declared geometric fixtures. Actual noisy-sensor accuracy is a separate modeled distribution with a cited or explicitly assumed parameter set.
- **Fault integrity:** every generated fault has a valid component, onset, type, magnitude, physical unit, visibility rule and seed; all no-fault controls carry explicit negative labels. Truth-only fields must be absent from the policy observation interface.
- **Reproduction:** deterministic metadata, labels and configurations reproduce exactly where the implementation guarantees it. Stochastic rendered pixels use frozen numerical tolerances derived from repeated same-configuration renders. Bitwise image identity across drivers or hardware is not asserted.

##### 3.3 Information the Simulation Provides

The target adapter must identify the target, source release, component taxonomy, geometry, physical mass and inertia assumptions, frames, reference trajectory and attitude, observable surfaces, safety regions and supported faults. A mass inferred by distributing a reference total over mesh volumes is a simulation assumption, not a measured spacecraft mass distribution.

Each sample or episode must be able to record:

- Time and time scale; camera exposure start, midpoint and duration; simulator and sensor sampling intervals; reference trajectory and attitude version.
- Target and inspector position, velocity, attitude and angular velocity as truth; sensor-estimated values in a separate observable record.
- Inspector thrust commands and modeled achieved thrust, propellant or velocity-change proxy, attitude-control demand and actuator limits.
- Red, green and blue camera images, depth or range where the selected sensor supports it, segmentation and instance truth, occlusion and target visibility.
- Inertial measurement unit output, attitude or star-tracker estimates, range measurements, modeled temperature and power state where supported, validity flags and sensor uncertainty.
- Target telemetry only in experiments with an explicitly modeled cooperative data link. An external inspector cannot directly read a telescope’s internal temperatures or mechanism status simply because the simulator knows them.
- Fault truth and severity, including when an anomaly is physically present but not resolvable at the current distance or exposure.

Group 1 supplies this truth and measurement specification. Group 2 implements and validates the data products and detection models. Group 3 consumes only the declared observable fields during flight.

#### 4. Schedule and Handoff Gates

All dates are in 2026. Due dates mean evidence and package available by 17:00 Pacific Time. Final release is Dec 10, 2026. Dates attached to already completed work are historical, not reopened deadlines.

- **Sep 14, 2026:** Arthur verifies actual graphics processing unit (GPU) availability, graphics capability and scheduler policy. The supplied infrastructure documents disagree about Multi-Instance GPU (MIG) partitioning; no render or training budget assumes a whole card until the live inventory confirms it.
- **Sep 18, 2026:** current JWST and Roman packages indexed; mission, frame, target adapter and measurement specification drafts delivered; task owners and historical evidence linked.
- **Sep 25, 2026:** inspector specification, safety-region semantics, measurement definitions, physics configuration, fault taxonomy and split protocol frozen after pilots.
- **Oct 2, 2026:** validated environment, dynamics fixtures, sensor fixtures and anomaly pilot delivered. Group 2 produces synchronized temporal samples; Group 3 exercises them in its physics pilot.
- **Oct 9, 2026:** scene v2 and core learned closed-loop integration pilot. Group 1 supports real observation paths and does not wait for visual polish to unblock training.
- **Oct 16, 2026:** paired rendering and perception-to-action pilot support complete; reconstruction drill 1 complete.
- **Oct 23, 2026:** full evaluation condition matrix fixed; material inclusion and target transfer conditions chosen from pilot evidence; publish the scientific content candidate for production generation. Subsequent content changes require an impact record and regeneration or exclusion of affected data.
- **Nov 6, 2026:** final scene, anomaly, target-adapter and sensor manifests are reconciled and frozen in retained custody with the dataset v1 manifest. This confirms accepted Oct 23, 2026 content and compatible, impact-assessed corrections; it is not the first delivery of inputs needed to generate the dataset.
- **Nov 13, 2026:** Group 3 final checkpoint freeze. Group 1 resolves only critical scene/interface defects, with explicit impact review on affected data and models.
- **Nov 16, 2026 to 27:** frozen evaluation. Thanksgiving-week jobs are checkpointed and monitored under a named rota; no new human delivery gate falls in that holiday week.
- **Nov 30, 2026:** result and claim inventory freeze. All Group 1 evidence needed for final scientific tables is available.
- **Dec 4, 2026:** documentation, paper inputs and baseline video content complete.
- **Dec 7, 2026 to 9:** clean documented reproduction, repairs and release verification. A repair carries an impact assessment and reruns affected checks.
- **Dec 10, 2026:** final reviewed package, findings and reproducibility record released.

Development may proceed on compatible fixtures while a dependency is unfinished. Final integrated claims must use the published scientific package and accepted specifications. Stubs support parallel work; they do not count as final mission evidence.

#### 5. Existing Task Cards, Expanded

##### G1-01 Model A Texture Conversion Pipeline (Baseline)

- **Owner / reviewer:** Swapnil Daingade / Sarthak Baral. Support: Seema Kavatkar for provenance.
- **Status and dates:** completed per week 1 through 6 record; original Jul 27, 2026 to Aug 7, 2026. Evidence-index extension Sep 14, 2026 to 18; source updates only when a new input is introduced.
- **Dependencies:** raw source manifest; G1-28 for updated release provenance.
- **Goal:** convert usable image maps while preserving the physical information and source identity needed for reproducible material authoring.
- **Work:** resolve every asset reference through OpenUSD; classify referenced, intentionally unused and missing maps; record native size, channels and color space; convert using the pinned image tools; bind converted maps through parameterized paths; retain the raw-to-derived relationship. Roman’s no-texture case must pass honestly with an empty inventory rather than fabricated maps.
- **Deliverables:** conversion command and configuration, texture inventory, hashes, color-space notes, conversion comparison and retained evidence link.
- **Acceptance:** 100% of referenced supported textures convert at native resolution; missing references fail; a second deterministic conversion matches the expected digests; no hidden local path is required. Preserve the original conversion result rather than rerunning the sealed milestone.
- **Handoff:** refreshed index to Michal for G1-05/G1-11S and Seema for G1-28 by Sep 18, 2026; new maps arrive with the same specification before their scene release.

##### G1-02 Target Hierarchy Rebuild from NASA Model A (Baseline)

- **Owner / reviewer:** Swapnil Daingade / Chenchen Shen. Support: Michal Maciejewski, Seema Kavatkar.
- **Status and dates:** completed per week 1 through 6 record; original Aug 3, 2026 to 28. Additive maintenance Sep 14, 2026 to Oct 9, 2026.
- **Dependencies:** G1-01, G1-03, G1-06; target generalization in G1-25.
- **Goal:** make actual components individually addressable for labels, damage, viewpoints and safety checks.
- **Work:** preserve the accepted 18-segment and five-layer hierarchy; document how source material groups and geometry identify components; keep source copies deactivated after extraction; run mesh repair with explicit seam exceptions; preserve normals, material subsets and transforms; measure each cited dimension on the intended component rather than the whole bounding box. Add sensor-facing inspection surfaces without restructuring the frozen source.
- **Deliverables:** versioned target layer, hierarchy dictionary, component source map, dimension and repair report, collision/render surface comparison.
- **Acceptance:** hierarchy counts and identifiers preserved; zero unresolved references or unexplained duplicate geometry; every stated dimension has a measurement method and source; documented model deviations remain visible. New geometry passes G1-18 regression.
- **Handoff:** component map and current target to Chenchen, Chi Chun Siu and Haibin Zhang by Sep 18, 2026; v2 changes to their published interfaces Oct 9, 2026.

##### G1-03 Semantic Label Set v1 and Inspection Zones (Baseline)

- **Owner / reviewer:** Chenchen Shen / Seema Kavatkar. Technical consumers: Yaimara Gonzalez Pineiro and Jonathan Cirone.
- **Status and dates:** completed base; original Jul 27, 2026 to Aug 21, 2026. Extension Sep 14, 2026 to 25; final compatibility review Nov 6, 2026.
- **Dependencies:** G1-02, G1-21, G1-23, G1-24.
- **Goal:** give the same physical meaning to training masks, anomaly reports, coverage and collision checks.
- **Work:** preserve stable class identifiers; add instance and component identifiers as versioned fields; distinguish surfaces that can be inspected from safety volumes; express approach corridors, exclusion volumes and survey regions in the declared target frame; record where a zone is a conservative benchmark assumption. Derive minimum clearance from the full telescope and inspector geometry, not only target-origin distance. Add thin-structure and swept-body checks.
- **Deliverables:** taxonomy and migration map, zone configuration, surface-of-interest registry, zone visualization and label/zone checks.
- **Acceptance:** complete geometry label coverage; zero unknown classes in sample masks; region transforms reproduce under frame changes; fixtures inside, on and outside each boundary receive correct verdicts. Safety dimensions and optical visibility criteria are separately documented.
- **Handoff:** draft Sep 18, 2026 and frozen specification Sep 25, 2026 to Yaimara for G2-10 and Jonathan/Haibin for G3-02/G3-03/G3-04; technical compatibility evidence is recorded without reopening historical reviewer requirements.

##### G1-04 Scene Lighting at Physical Scale (Baseline)

- **Owner / reviewer:** Michal Maciejewski / Sarthak Baral. Support: Swapnil Daingade.
- **Status and dates:** completed base; original Aug 10, 2026 to 28. Mission-lighting extension Sep 14, 2026 to Oct 2, 2026.
- **Dependencies:** G1-10S, G1-21, G1-22, G1-27.
- **Goal:** make illumination a known cause of image difficulty, rather than an uncontrolled rendering choice.
- **Work:** preserve the measured solar-spectrum integration; document the conversion from irradiance to the renderer’s photometric settings; confirm scene-referred linear buffers and exposure treatment; keep the star dome radiometrically uncalibrated unless supported by a calibration; generate physically lit sunlit, shadowed and glancing-angle cases. Split the historical camera-facing validation lighting and gallery fill into clearly marked diagnostic presets.
- **Deliverables:** mission lighting presets, calibration notebook, intensity/unit derivation, exposure and saturation summaries, background provenance.
- **Acceptance:** proposed 5% diffuse-plate calibration bar met; at least three exposure settings checked; mission render sidecars identify time, sun vector, intensity, tone mapping and exposure; no undeclared fill light enters a mission case. Black shadows may be valid physical observations and cannot be “fixed” by altering the mission sun.
- **Handoff:** calibration and allowable physical variations to Chi Chun Siu and Arturo M. Gamboa Oct 2, 2026; immutable evaluation presets to Justin Wei Oct 16, 2026, finalized Nov 6, 2026.

##### G1-05 MDL Material Library v1 (Baseline)

- **Owner / reviewer:** Michal Maciejewski / Seema Kavatkar. Support: Swapnil Daingade.
- **Status and dates:** completed base; original Aug 10, 2026 to Sep 4, 2026. Target-specific audit Sep 14, 2026 to 25.
- **Dependencies:** G1-01, G1-02, G1-04; G1-11S for additional measured appearance.
- **Goal:** make surface appearance a reproducible parameter with a physical explanation. MDL means Material Definition Language.
- **Work:** retain accepted MDL variants and their interchange fallback; index each material’s optical source, spectral interval, reflectance conversion and roughness assumptions; use target-specific material specifications already introduced by D-168. Preserve Roman’s silver mirror model rather than inheriting JWST’s gold. Audit thin-film and membrane approximations and ensure that renderer-specific material fallbacks are visible in metadata.
- **Deliverables:** material dictionary, source tables, library binding report, supported renderer notes and roughness-parameter distribution.
- **Acceptance:** every evaluable mesh resolves to a declared material; all numerical parameters have units where applicable, provenance or an explicit modeled assumption; material family and target agree; archived glare comparisons remain traceable. No claim of measured bidirectional reflectance follows from optical constants alone.
- **Handoff:** material specification and allowed randomization ranges to Arturo and Yi-wei Liu by Sep 25, 2026; change notices accompany G1-09 and G1-13.

##### G1-06 Automated Acceptance Script (Baseline)

- **Owner / reviewer:** Sarthak Baral / Seema Kavatkar. Arthur signs releases; Swapnil supports integration.
- **Status and dates:** completed base; original Aug 3, 2026 to Sep 4, 2026. Extensions Sep 14, 2026 to Oct 9, 2026; maintenance through Dec 9, 2026.
- **Dependencies:** accepted scene specification; G1-18; new specification checks from G1-21 through G1-28.
- **Goal:** make release acceptance an executable measurement of the documented specification.
- **Work:** retain the dtkit pack, structural validation, render validation, report and publish sequence. Preserve all eight dimensions and add separately named checks for target adapter, telemetry schema, fault truth, frames and mission lighting. Check source/derived provenance and undeclared absolute paths. Add deliberate broken fixtures for missing labels, invalid frames, absent provenance, hidden truth leakage and incorrect target dimensions.
- **Deliverables:** machine-readable specification, validator commands, rejecting fixtures, reports with expected/measured/threshold/status fields and release manifest.
- **Acceptance:** all declared checks run; failed or skipped required checks block publication; corrupt fixtures actually fail; successful renderer buffers and local artifacts agree with terminal scheduler state. Optional MLflow tracking is not the acceptance authority, per D-116.
- **Handoff:** specification extension to Crystal Huang and David W. Trott Sep 25, 2026; executable gate with scene v2 Oct 9, 2026; frozen release gate Nov 6, 2026; audit report to Arthur Dec 9, 2026.

##### G1-07 Scene Release v1.1 (Baseline)

- **Owner / reviewer:** Arthur Perotti, delivery owner / Seema Kavatkar, technical package review. Assembly: Swapnil; gate: Sarthak.
- **Status and dates:** completed, original due Sep 4, 2026. Current handoff-index work Sep 14, 2026 to 18.
- **Dependencies:** completed G1-01 through G1-06, G1-14.
- **Goal:** preserve the first accepted scene as a stable comparison and bootstrapping asset.
- **Work:** link the actual published package and its sealed M2 evidence; record source-generation and release digests; provide current downstream teams a minimal consumption recipe; point new experiments at immutable versions instead of relying on a mutable convenience pointer. Archive findings as a v2 backlog rather than altering v1.1.
- **Deliverables:** release pointer record, dependency lock, original acceptance link, 10-frame labeled sample and scripted-load evidence references, compatibility note.
- **Acceptance:** references resolve in the current published index; historical release checksums remain unchanged; documentation states the old asset’s physical limitations. Existing closed evidence satisfies historical completion; current teams’ missing integration is tracked as their new work.
- **Handoff:** Seema sends the indexed scene recipe to Crystal and David by Sep 18, 2026; it remains available as a regression baseline throughout the project.

##### G1-08 Inspector Microsat v2 (Baseline)

- **Owner / reviewer:** Michal Maciejewski / Swapnil Daingade. Support: Chenchen for labels; Haibin for physical-interface checks.
- **Status and dates:** original work window Aug 31, 2026 to Sep 25, 2026; current completion evidence not supplied. Design freeze Sep 25, 2026; validated package Oct 2, 2026.
- **Dependencies:** G1-05, G1-21 mission draft and G1-23 sensor/actuator draft for the Sep 25, 2026 joint specification; Group 3 actuator and controller needs. G1-08 geometry and G1-23 specification develop together, followed by their Oct 2, 2026 validation fixtures.
- **Goal:** define a physically coherent inspector whose sensors and actuators can produce the proposed observations and maneuvers.
- **Work:** choose a documented reference design and clearly mark assumed parameters; author body, solar-array articulation, sensor mounts and thruster directions; specify total mass, center of mass and symmetric positive-definite inertia tensor; record plume and field-of-view exclusions. Define actuation limits, minimum impulse, response delay, fuel accounting and power assumptions in a sidecar shared with Group 3. Do not invent heritage-certified values when references are incomplete.
- **Deliverables:** inspector_microsat_v2.usd, frame graph, mass/inertia sidecar, actuator/sensor design sheet and standalone validation notebook.
- **Acceptance:** standalone load passes; no sensor mount lies unintentionally inside geometry; all forces and torques have correct frame and sign; inertia is physically admissible; zero-gravity, constant-force and torque fixtures agree with analytic expectations under G1-23.
- **Handoff:** specification to Jonathan, Haibin and Chi Chun Sep 25, 2026; validated asset Oct 2, 2026 for G3-04/G3-05 and G2-03.

##### G1-09 Scene Release v2 (Baseline)

- **Owner / reviewer:** Swapnil Daingade, assembly lead / Seema Kavatkar, package review. Arthur is release owner; Sarthak operates the gate.
- **Status and dates:** original Sep 7, 2026 to Oct 9, 2026; current integration Sep 14, 2026 to Oct 9, 2026. Pilot bundle published Oct 9, 2026, consolidation by Oct 16, 2026.
- **Dependencies:** G1-02 through G1-06, G1-08’s Oct 2, 2026 asset, G1-10S’s validated environment candidate, G1-18’s Sep 25, 2026 suite, and the Sep 25, 2026 specifications/Oct 2, 2026 pilot outputs from G1-21 through G1-25. Later Oct 23, 2026 full-fault and transfer reports are not prerequisites for this pilot release.
- **Goal:** deliver one layered scene that supports the first learned closed-loop inspector experiment.
- **Work:** integrate target, inspector, mission lighting, semantic surfaces, conservative safety geometry and anomaly pilot; package generic interfaces so consumers select target and scenario through configuration. Include a compatibility changelog from v1.1 and explicit approved differences in regression images. Run the same physical scene through the documented dataset and flight consumer examples.
- **Deliverables:** jwst_inspect_scene_v2.usd, compatible Roman pilot pointer, schema versions, release manifest, render and physics reports, consumer pilot bundle.
- **Acceptance:** all required checks pass; complete hierarchy preserved; the published scene produces synchronized image/telemetry samples and a sensor-fed replay through the documented consumer examples, run by Group 1 from the published package. The Group 2 samples and the Group 3 learned pilot of the Oct 9, 2026 program milestone are their own tasks and never conditions of this card.
- **Handoff:** publish Oct 9, 2026 to Crystal, Arturo, David and Jonathan; incompatibilities receive owner and disposition within two working days, consolidated Oct 16, 2026.

##### G1-10S Epoch-Driven Environment Module (Stretch)

- **Owner / reviewer:** Michal Maciejewski / Seema Kavatkar. Support: Swapnil Daingade; Haibin Zhang is dynamics recipient.
- **Status and dates:** existing flight_stages_v2 and loader documented; original Sep 7, 2026 to Oct 9, 2026. Specification Sep 18, 2026, validation Oct 2, 2026, stable package Oct 9, 2026.
- **Dependencies:** G1-04, G1-21’s mission draft, G1-22’s Sep 25, 2026 frame/time reference specification, and G1-25’s existing target references/Sep 25, 2026 adapter. G1-22 may validate the existing flight-stage inputs before this module’s Oct 9, 2026 publication.
- **Goal:** generate the scene environment at a specified physical time with consistent target attitude, sun, background and reference trajectory.
- **Work:** reuse the existing loader and calibrated frame/star-alignment work; inspect source target identifiers, centers, time scales and row counts; reconcile conflicting historical 7,301 versus 14,602 state counts by file and target rather than guessing. Record interpolation method and supported epoch span. Keep the single-sample epoch companion introduced by D-184 and test both default-time and time-sampled consumers.
- **Deliverables:** orbital_frames_v1-compatible package, ephemeris manifest, time/frame guide, environment generator, epoch fixtures and validation notebook.
- **Acceptance:** no unexplained row loss or unit mismatch; at least three documented epochs and 20 interpolation probes pass the frozen sun-vector tolerance; out-of-span requests fail; replay and single-epoch stages show the same requested epoch.
- **Handoff:** fixtures to Haibin and Chi Chun Oct 2, 2026; versioned module to Arturo and Justin Oct 9, 2026. Minimum mission capability is important work under G1-22, independent of the historical stretch label.

##### G1-11S Measured-Optics MDL Library v2 (Stretch)

- **Owner / reviewer:** Michal Maciejewski / Sarthak Baral. Seema records the inclusion decision.
- **Status and dates:** original Sep 21, 2026 to Oct 23, 2026; retained Sep 21, 2026 to Oct 23, 2026.
- **Dependencies:** G1-05, G1-18, G1-27.
- **Goal:** measure how justified surface-detail improvements affect image fidelity and learned inspection robustness.
- **Work:** preserve measured optical constants already used in v1; add justified wrinkle, seam or coating detail without counting existing n/k grounding as new work. The symbols n and k represent the real refractive index and extinction coefficient. Render paired materials with identical cameras, light, exposure, random seeds and hardware. Include gold, aluminum and the Roman silver model where supported; distinguish measured inputs from fitted appearance parameters.
- **Deliverables:** v1/v2 comparison set, per-material provenance, spectral assumptions, performance cost and proposed inclusion record.
- **Acceptance:** complete sidecars; no structural/material-resolution regression; repeated reference renders establish the noise floor; reported differences exceed that floor where claimed. Qualitative reference-image similarity does not establish calibrated optical accuracy.
- **Handoff:** comparison report to Yi-wei and Justin Oct 16, 2026; Arthur decides inclusion by Oct 23, 2026. An unaccepted improvement is retained as an experiment and cannot silently replace the frozen benchmark material.

##### G1-12S Anomaly Variants (Stretch)

- **Owner / reviewer:** Chenchen Shen / Seema Kavatkar. Yaimara Gonzalez Pineiro owns downstream diagnosis taxonomy.
- **Status and dates:** original Sep 28, 2026 to Nov 6, 2026. Additive pilot Sep 21, 2026 to Oct 2, 2026; complete original visual family by Oct 23, 2026; final pack Nov 6, 2026.
- **Dependencies:** G1-02, G1-03, G1-24, G1-27.
- **Goal:** provide physically interpretable damage examples and trustworthy labels for learned inspection.
- **Work:** retain planned C3 micrometeoroid damage, sunshield tear/deformation and missing/degraded multilayer insulation variants. Separate a publicly reported event from the synthetic geometry used to represent it; the real C3 event does not establish a visible crater size or exterior-camera detectability. Author each damage as an isolated parameterized variant with class, component, physical size, severity and source/assumption status. Include intact, damaged but occluded, and damaged but below-resolution controls.
- **Deliverables:** variant layers, taxonomy, truth records, matched healthy/damaged renders, detectability notes and sample masks.
- **Acceptance:** every supported variant loads with complete labels; no unintended changes outside its subtree; G1-24 truth checks pass; the published sampling example draws each minimum required class. Visually unresolved damage cannot be labeled as an observable positive for an image-only performance claim.
- **Handoff:** first pilot to Yaimara and Arturo Oct 2, 2026; complete visual family Oct 23, 2026; frozen pack Nov 6, 2026. Core diagnostic coverage is important work under G1-24.

##### G1-13 Final Scene Release (Baseline)

- **Owner / reviewer:** Arthur Perotti, delivery / Seema Kavatkar, package review. Assembly: Swapnil; gate: Sarthak; all technical owners support.
- **Status and dates:** planned; original Oct 26, 2026 to Nov 13, 2026. Revised assembly Oct 19, 2026 to 23, scientific content candidate Oct 23, 2026, final manifest and custody freeze Nov 6, 2026.
- **Dependencies:** G1-09, G1-18, G1-19, G1-21 through G1-28; accepted G1-11S modules; core anomaly subset from G1-24.
- **Goal:** freeze the physical inputs early enough for final data generation, checkpoint selection and independent evaluation.
- **Work:** assemble accepted geometry, materials, epoch environment, inspector specification, sensor fixtures and fault variants into an Oct 23, 2026 scientific content candidate. Group 2 begins or continues production only from identified accepted content hashes. Run the full matrix, regression and reuse recipe; complete the license/provenance review. From Oct 23, 2026 to Nov 6, 2026, every content correction records affected samples and the required regeneration or exclusion; unchanged compatible shards remain valid. Document every omitted capability and its consequence for allowable claims. Nov 6, 2026 reconciles the final scene and dataset manifests rather than introducing a new scene at the dataset deadline.
- **Deliverables:** immutable final scientific asset package, version lock, complete manifest, acceptance reports, validation renders, model limitations and release notes.
- **Acceptance:** all required checks pass on three consecutive configured gate runs as retained from the detailed plan; full manifest including provenance and licensing disposition; documented load/render/rebuild procedure passes. A post-freeze critical repair requires version increment and an explicit list of affected datasets, checkpoints and evaluation cells.
- **Handoff:** production scientific content candidate to Crystal, Arturo, David, Christian Coffrant and Justin Oct 23, 2026; reconciled final manifest and retained package Nov 6, 2026. Final training data and evaluation identify their compatible scene versions, with the declared final candidate used for the primary evaluation.

##### G1-14 Validation Renders per Release (Baseline, Continuous)

- **Owner / reviewer:** Sarthak Baral / Seema Kavatkar. Michal validates physical settings.
- **Status and dates:** completed v1.1 set retained; continuous Sep 14, 2026 to Dec 9, 2026 for accepted changes.
- **Dependencies:** each release candidate, G1-04, G1-18, G1-27.
- **Goal:** provide consistent visual evidence and measured renderer behavior for every published scientific scene.
- **Work:** render at least 12 declared views per release at 1920 by 1080 or higher; cover both sunlit and shadowed inspection regions; retain raw linear outputs where used for radiometry, display images, segmentation and metadata; record renderer, samples per pixel, hardware, timing and peak memory. Keep paired comparisons on the same declared hardware/configuration.
- **Deliverables:** render set, sidecars, per-view quality metrics, failure dispositions and throughput report.
- **Acceptance:** zero missing sidecars or undeclared settings; every required output buffer is valid; physical darkness is distinguished from an unrendered all-zero buffer using geometry and auxiliary evidence; all stochastic regressions use the frozen repeatability tolerance.
- **Handoff:** accompany Sep 18, 2026 pilot pointers, Oct 9, 2026 v2, Nov 6, 2026 final scene and any December repair; Justin receives scientific render-cost and configuration updates by Oct 16, 2026.

##### G1-15S Hero Renders and Cinematics (Stretch)

- **Owner / reviewer:** Sarthak Baral / Seema Kavatkar. Support: Swapnil and Michal. Media recipients: Gwen Sarapata and Arturo M. Gamboa.
- **Status and dates:** planned; original Nov 16, 2026 to Dec 11, 2026. Revised preparation Nov 2, 2026 to 13; renders Nov 16, 2026 to Dec 2, 2026; delivery Dec 4, 2026.
- **Dependencies:** G1-13, G1-14, available evaluation-priority capacity; X-04 shot requirements.
- **Goal:** explain the measured research results with reproducible images and camera paths.
- **Work:** create a shot list tied to scientific findings; estimate render time from measured throughput; render 4K shots in checkpointed jobs; test interruption and resume; distinguish scientific captures from presentation fill/exposure. Optional 8K frames require spare capacity and a logged feasibility result.
- **Deliverables:** shot configurations, 4K stills and sequences, captions, sidecars, progress/health log and delivered/dropped shot record.
- **Acceptance:** every delivered frame has a sidecar and stated render category; restart loses at most one declared checkpoint interval; the needed shots are published by Dec 4, 2026. A missed optional shot never delays learned evaluation or final release.
- **Handoff:** baseline video frames to Gwen and Arturo Nov 20, 2026; final optional media published Dec 4, 2026.

##### G1-16 Documentation and Reuse Guide (Baseline, Continuous; Final by Dec 8, 2026)

- **Owner / reviewer:** Seema Kavatkar / Chenchen Shen. Support: every component owner.
- **Status and dates:** current docs retained; original final Dec 8, 2026 superseded by Dec 4, 2026. Draft Sep 18, 2026, executable v2 guide Oct 16, 2026, final-scene guide Nov 6, 2026, final content Dec 4, 2026.
- **Dependencies:** G1-19, G1-21 through G1-29.
- **Goal:** let a data scientist load, inspect, regenerate and replace the target without relying on undocumented author knowledge.
- **Work:** explain scene layers, geometry/physics differences, time and frames, sensor observability, fault provenance and limitations; show one small end-to-end experiment with visible parameters, outputs and acceptance results. Include source acquisition, target configuration, environment setup, failed-check interpretation and estimate of compute/storage. Keep callable scientific logic in packages and notebook sources as the explanatory interface.
- **Deliverables:** hierarchy guide, mission-physics guide, runbook, target-adapter tutorial, anomaly/sensor guide, source/release map and executed reproduction record.
- **Acceptance:** the guide’s own commands run with no private team-tree search paths or undocumented steps; all referenced fields and files exist; every numerical result resolves to retained evidence. A different user is not required by D-111.
- **Handoff:** reader-ready guide to Crystal and David Oct 16, 2026; final content to David for X-03 Dec 4, 2026; repair log to Arthur Dec 9, 2026.

##### G1-17 LOD Fidelity Study

- **Owner / reviewer:** Swapnil Daingade / Michal Maciejewski. Render harness: Sarthak; metrics: Seema.
- **Status and dates:** completed original baseline, Aug 10, 2026 to 28. Evidence indexing Sep 14, 2026 to 18; new-scope diagnostic audit Sep 21, 2026 to Oct 16, 2026.
- **Dependencies:** G1-02, G1-14, G1-18, G1-24.
- **Goal:** choose level of detail (LOD) from measured geometric, visual and computational error, including its effect on anomaly visibility.
- **Work:** preserve the accepted fidelity-versus-compute curve and decision DP-G1-A; avoid treating the adaptive sample-count rung as a fixed historical number. For diagnostic scenes, compare at least three relevant detail configurations while protecting mirrors, supports and thin membranes. Measure two-way surface distance, image error, render cost, memory and anomaly mask/visibility changes. Include target-specific protected geometry introduced for Roman.
- **Deliverables:** historical evidence pointer, new diagnostic sensitivity report, curve and recommended consumer configurations.
- **Acceptance:** protected component counts hold at every tested detail; noise floor measured before image comparison; no chosen detail level deletes a required resolvable fault; a changed default has measured justification and versioned configuration. Failure to find a smaller acceptable asset validly retains full detail.
- **Handoff:** inherited decision to Arturo and Justin Sep 18, 2026; diagnostic detail recommendation to Yi-wei, Arturo and Justin Oct 16, 2026.

##### G1-18 Render Regression Suite

- **Owner / reviewer:** Sarthak Baral / Seema Kavatkar. Support: Michal for physical interpretation.
- **Status and dates:** existing detailed-plan baseline; original Sep 7, 2026 to 25. Design freeze Sep 18, 2026, first implementation Sep 25, 2026, mission extension Oct 9, 2026.
- **Dependencies:** G1-06, G1-14, G1-17; G1-27 for sensor pairing.
- **Goal:** detect unintended scene changes while recognizing expected changes and rendering noise.
- **Work:** define fixed reference cameras, seeds, materials and hardware context; repeat references to estimate noise; compare structural similarity index, mean absolute pixel difference and embedding root mean square error. An embedding is a model-derived image feature vector; it supplements direct geometry and pixel checks rather than defining physical truth. Inject controlled sun, material, geometry and label changes to demonstrate sensitivity.
- **Deliverables:** golden sets, threshold configuration, comparison notebook, sensitivity fixtures, expected-change annotations and dtkit integration.
- **Acceptance:** unchanged repetitions pass the preregistered noise envelope; required perturbations are detected; missing buffers and semantic drift fail; accepted intentional changes identify the expected region and reason. Thresholds are chosen before inspecting final evaluation outcomes.
- **Handoff:** suite to Swapnil and Seema Sep 25, 2026; paired rendering evidence to Justin Oct 16, 2026; locked references with G1-13 Nov 6, 2026.

##### G1-19 Reconstruction Drills

- **Owner / reviewer:** Sarthak Baral / Seema Kavatkar. Support: Swapnil; Arthur owns disposition.
- **Status and dates:** historical clean-clone and Roman reconstruction reported in supplied current records. Original drill windows Oct 12, 2026 to 16 and Oct 26, 2026 to 30. Retain credit; new-scope replay Oct 12, 2026 to 16 and Oct 19, 2026 to 23.
- **Dependencies:** G1-01 through G1-06, G1-18, G1-25, G1-28.
- **Goal:** prove the expanded pipeline rebuilds both targets through declared inputs and configuration.
- **Work:** index completed M2 and Roman reproduction evidence; replay the expanded scientific package from raw assets and documented conversion where available; compare to the delivered reference and current reconstructed release. A NASA-delivered conversion may be a documented input, but cannot be described as a raw reconstruction stage that was never run. Reuse the existing Roman adapter and report any new configuration keys or shared code changes.
- **Deliverables:** clean-environment commands, stage timings, hashes, specification and regression results, source-conversion provenance, defect list and target-swap report.
- **Acceptance:** no private path or manual repair remains; generic specification succeeds for both targets using target configuration; all model deviations are disclosed; same-workstation numerical reproduction is distinguished from a not-yet-tested second-machine claim.
- **Handoff:** JWST expanded replay to Seema Oct 16, 2026; Roman expanded replay to Crystal and David Oct 23, 2026; final rerun to Arthur Dec 9, 2026.

#### 6. New and Important Tasks for the Expanded Research Mission

##### G1-21 Mission Applicability and Fidelity Specification

- **Owner / reviewer:** Arthur Perotti / Michal Maciejewski. Supports: Seema, David W. Trott, Crystal Huang. A specialist astrodynamics reviewer is an unassigned role; Arthur identifies a named reviewer or records the review gap by Sep 18, 2026.
- **Dates:** Sep 14, 2026 to 18 draft; Sep 25, 2026 frozen after physics and data pilots.
- **Dependencies:** current target/replay evidence; G1-22/G1-23 pilot findings; all-groups mission specification.
- **Goal:** define what mission the benchmark simulates and what evidence would make its results applicable.
- **Work:** specify target configuration, reference epoch span, inspection duration, distance and speed envelope, sensor suite, resources, cooperative telemetry mode, allowable attitudes and disturbance model. Define nominal, degraded-sensor, damaged-target and transfer scenarios. For each physical process, state modeled equation or approximation, inputs, uncertainty, verification method and implication if omitted. Classify real reference, engineering assumption and deliberately randomized value separately.
- **Deliverables:** mission_contract.yaml, fidelity/assumption register, observation-access matrix and mission acceptance scenarios.
- **Acceptance:** every required scenario can be instantiated from configuration; all numerical quantities have units/frame/time context; no physical parameter is labeled measured without supporting evidence; exclusions are tied to limited claims rather than hidden in prose.
- **Handoff:** draft to Crystal and David Sep 18, 2026; frozen mission specification to all task leads Sep 25, 2026. This specification governs G2 scenario/split work and G3 dynamics, safety and learned-policy evaluation.

##### G1-22 Time, coordinate-frame and Astrodynamics Reference Validation

- **Owner / reviewer:** Michal Maciejewski / Haibin Zhang, Group 3 technical recipient. Sarthak reviews independent fixtures; specialist review status is recorded under G1-21.
- **Dates:** Sep 14, 2026 to 25 reference specification; Oct 2, 2026 published validation bundle.
- **Dependencies:** existing flight-stage and ephemeris inputs indexed under G1-10S, G1-21’s mission draft, G1-25’s existing Roman/JWST references, and Group 3 G3-05 reference-pilot implementation. The Sep 25, 2026 reference specification precedes G1-10S’s completed publication.
- **Goal:** ensure a rendered telescope, a measured sensor ray and a propagated inspector describe the same physical event.
- **Work:** define inertial, rotating, target-body, inspector-body and sensor frames; specify quaternion order, active/passive rotations, origin, units and time conversion. Reuse calibrated mission frames from D-186 and star alignment from D-187. Export target states and independent fixtures for gravity, relative motion, force and attitude tests. Group 3 compares its active solver with an independent reference using tighter numerical settings. Check long-range ephemeris coordinates are converted to a local render origin without destroying precision.
- **Deliverables:** frame graph, transformation functions, state/epoch fixtures, unit/sign tests, ephemeris comparison and numerical error budget.
- **Acceptance:** transform and epoch bars in section 3 pass; independent reference agreement and timestep convergence are measured for the entire declared episode horizon; all solver deviations have bounds and causes. A replay alone cannot pass the active-dynamics criterion.
- **Handoff:** reference bundle to Haibin Sep 25, 2026; joint fixture results to David and Chi Chun Oct 2, 2026 for G3-05 and G2-03.

##### G1-23 Inspector Sensor, Actuator and Observability Specification

- **Owner / reviewer:** Michal Maciejewski / Chi Chun Siu, Group 2 measurement recipient. Jonathan Cirone reviews actuator and safety compatibility; Seema reviews completeness.
- **Dates:** Sep 14, 2026 to 25 specification; Oct 2, 2026 physical fixtures.
- **Dependencies:** G1-08’s inspector design draft, G1-21’s mission draft and G1-22’s frame/time reference fixtures. Final sensor/actuator specification and inspector geometry are jointly frozen Sep 25, 2026; neither waits for the other’s Oct 2, 2026 accepted package.
- **Goal:** define exactly which measurements the inspector receives and which physical actions it can produce.
- **Work:** select a minimal primary suite: optical inspection camera, range measurement and inertial/attitude estimates. Additional thermal camera or cooperative telescope telemetry is a separately configured capability. Specify camera focal length, sensor size, resolution, exposure, read noise, photon noise, dynamic range, latency and field of view; range error/dropout and reflective-surface limitations; inertial bias, noise and sample rate. Specify thrust/torque limits, minimum command increment, delay and resource accounting. Derive pixel footprint versus range so defect dimensions have an observability test.
- **Deliverables:** inspector_spec.yaml, sensor mount transforms, sampling/latency chart, uncertainty models, analytic camera/range/force fixtures and observable-field allowlist.
- **Acceptance:** each sensor has units, calibration source or assumption, noise model, validity flag and timestamp; image/range fixture bars pass; proposed constant-force and constant-torque fixture error is at most 1% in nonzero velocity/angular-velocity change against the analytic solution, with timestep convergence reported and absolute tolerances separately specified for zero-input tests. These are component fixtures; G3-05 owns the stricter mission-horizon error budget. Unavailable telescope telemetry is explicitly masked.
- **Handoff:** specification to Chi Chun, Yaimara, Jonathan and Gwen Sep 25, 2026; fixtures Oct 2, 2026. Group 2 owns generation/noise validation; Group 3 owns runtime application and estimator integration.

##### G1-24 Multimodal Anomaly Ground Truth and fault-injection Pack

- **Owner / reviewer:** Chenchen Shen / Yaimara Gonzalez Pineiro, Group 2 diagnosis recipient. Michal reviews physical causality; Seema reviews provenance.
- **Dates:** Sep 14, 2026 to 25 taxonomy; Oct 2, 2026 pilot; Oct 23, 2026 full core pack; Nov 6, 2026 freeze.
- **Dependencies:** G1-03, variant authoring developed with G1-12S, G1-21/G1-23 Sep 25, 2026 specifications, and G1-26’s Oct 2, 2026 causal telemetry pilot. The Oct 23, 2026 full pack consumes G1-26’s Oct 16, 2026 validation; an unvalidated thermal class remains pilot-only until then.
- **Goal:** create learnable fault families whose truth can support visual, temporal-sensor and fused diagnosis.
- **Work:** define at least three visual families from G1-12S and three temporal families, initially attitude-estimation bias/dropout, inspector thrust underperformance and modeled thermal/power deviation. Distinguish target damage from inspector faults and environmental disturbances. Specify causal parameter changes, onset, severity, duration, affected measurements and counterfactual healthy controls. Include confounders such as specular glare, shadow and exposure changes. A joint visual/thermal anomaly must have a declared causal model; do not correlate two random labels and call it physics.
- **Deliverables:** fault registry, injection commands, event-level truth, spatial masks, per-channel observability labels, healthy/anomalous paired episodes and plausibility report.
- **Acceptance:** at least three core visual and three core temporal families can be generated with three proposed severity bands and an explicit no-fault state; all fields validate; same fault configuration reproduces truth; below-resolution/occluded positives are labeled accordingly; truth fields are inaccessible to deployed policy inputs. Group 1 freezes and publishes the final values and sample budgets; Group 2's comments arrive as issues against the published version, never as a sign-off.
- **Handoff:** taxonomy to Yaimara Sep 25, 2026; complete pilot to Arturo, Chi Chun, Gwen and Jonathan Oct 2, 2026; full pack Oct 23, 2026; frozen version Nov 6, 2026.

##### G1-25 Target Adapter and Roman Mission Validation

- **Owner / reviewer:** Swapnil Daingade / Seema Kavatkar. Michal owns target physics; Chenchen owns target taxonomy.
- **Dates:** Sep 14, 2026 to 18 existing-release handoff; Sep 25, 2026 adapter freeze; Oct 9, 2026 integrated pilot; Oct 23, 2026 transfer-ready validation.
- **Dependencies:** existing September Roman build and G1-19 reuse evidence; Sep 25, 2026 specifications and Oct 2, 2026 pilot outputs from G1-21 through G1-24. The Oct 9, 2026 mission pilot precedes the expanded Oct 23, 2026 reconstruction and transfer-validation reports.
- **Goal:** extend already proven geometric reuse into a valid second-target mission benchmark.
- **Work:** inventory the published Roman scene, source conversion and target-swap result; retain per-target mass, materials, dimensions, protected geometry and acceptance overlays introduced by D-160 through D-175. Add observation surfaces, safety volumes, mission trajectory and fault mapping. Ensure no model input encodes a hidden JWST component count. Provide separate untouched Roman evaluation configurations and limited-adaptation configurations to Group 2/3; they own the training/test isolation.
- **Deliverables:** versioned target adapter schema, JWST/Roman configurations, source/model discrepancy cards, mission integration checks and adapter tutorial.
- **Acceptance:** both targets run through the same shared interfaces using configuration; target-specific shape checks pass without requiring 18 Roman mirror segments or five membranes; dimension/material caveats remain explicit; sensor/episode schemas are unchanged. A successful Roman asset build is reported separately from learned-model transfer performance.
- **Handoff:** existing Roman asset to Arturo and Justin Sep 18, 2026; mission-compatible target configurations Oct 9, 2026; held-out transfer-ready version to Crystal, Chloe Seo and David Oct 23, 2026.

##### G1-26 Thermal, Optical and Environmental Telemetry Validation

- **Owner / reviewer:** Michal Maciejewski / Chi Chun Siu. Yaimara reviews diagnostic usefulness; Sarthak reviews fixture reproducibility.
- **Dates:** Sep 21, 2026 to 25 model selection; Oct 2, 2026 pilot; Oct 16, 2026 validation; Oct 23, 2026 inclusion decision.
- **Dependencies:** G1-04, G1-21 through G1-24; existing thermal_optics_v1 evidence where available.
- **Goal:** make additional telemetry a physically justified learning signal instead of random numbers attached to images.
- **Work:** inspect existing thermal/optics runs before adding implementation. Specify a minimum lumped thermal model with heat capacity, absorbed solar power, emissive radiation and optional conductance; identify which temperatures are inspector-mounted measurements, cooperative telemetry or truth-only. Check equilibrium and transient response on analytic fixtures. Keep science-instrument point-spread functions from STPSF and GalSim separate from the external inspector camera model unless an experiment actually uses telescope instrument data. Validate environmental variations within the declared model envelope.
- **Deliverables:** thermal/power model sheet, source and assumption records, fixture notebook, response curves, channel validity and inclusion decision.
- **Acceptance:** energy-balance and timestep convergence residuals are within the preregistered tolerance, proposed 1% of characteristic energy over the fixture; fault effects are directionally and dimensionally coherent; unvalidated instrument or thermal products cannot support mission-performance claims. A simplified model’s limited validity is reported with its results.
- **Handoff:** causal pilot to Chi Chun and Yaimara Oct 2, 2026; validated telemetry parameters to Group 2 and Jonathan Oct 16, 2026; inclusion recorded Oct 23, 2026.

##### G1-27 Sensor and Renderer Alignment for Training and Evaluation

- **Owner / reviewer:** Sarthak Baral / Justin Wei. Michal and Chi Chun support physical/sensor interpretation.
- **Dates:** Sep 21, 2026 to Oct 2, 2026 fixtures; Oct 16, 2026 paired pilot; Oct 23, 2026 production settings candidate; Nov 6, 2026 final settings manifest freeze.
- **Dependencies:** G1-04, G1-18, G1-22, G1-23, G1-24; Group 3 G3-08/G3-09.
- **Goal:** isolate how render fidelity changes perception and decisions while keeping the underlying mission comparable.
- **Work:** align camera intrinsics/extrinsics, exposure timing, distortion, depth convention and observable channels between the fast and path-traced render paths. Validate a fixed trajectory replay separately from a closed-loop paired test. In a replay, trajectories and scenes match frame by frame. In closed loop, initial states and random disturbances match, while different observations may lead to different actions and paths. Record rolling/global shutter assumptions, motion blur and sensor delays. Measure valid output per GPU-hour and peak memory for actual sensor bundles.
- **Deliverables:** paired sensor fixtures, settings lock, render-cost report, reproducibility tolerances and difference-attribution guide.
- **Acceptance:** noiseless projection and depth fixture bars pass; fixed-replay labels and physical state agree; differences are attributable to declared rendering/sensor changes; closed-loop comparisons do not falsely require identical trajectories after policy actions diverge; no automatic per-frame exposure calibration leaks scene truth to a deployed controller.
- **Handoff:** fixtures to Chi Chun and Justin Oct 2, 2026; pilot evidence Oct 16, 2026; production scientific settings and cost envelope Oct 23, 2026; reconciled final settings manifest Nov 6, 2026. Changes after Oct 23, 2026 identify affected data and required regeneration.

##### G1-28 Provenance, Licensing and Frozen Artifact Custody

- **Owner / reviewer:** Seema Kavatkar / Arthur Perotti. Sarthak implements validation; Swapnil supports source links.
- **Dates:** Sep 14, 2026 to 18 inventory; Oct 23, 2026 source review; Nov 6, 2026 release clearance; Dec 9, 2026 final fixity check.
- **Dependencies:** all asset-producing tasks, G1-06, current contribution and records workflow.
- **Goal:** preserve an auditable source-to-result chain while making the release reconstructible and distributable.
- **Work:** distinguish source identity from scientific validity; record original URL, retrieved date, version, bytes, cryptographic hash, license terms, intended use and derived relationship. Index current M2, Roman and flight-stage closures without changing them. Resolve license unknowns before bundling; where redistribution is unavailable, provide a lawful acquisition recipe with pinned identity and disclose the extra reproduction requirement. Keep source, run artifacts and immutable published releases in their existing governed locations.
- **Deliverables:** complete asset/dependency manifest, licensing disposition, source-generation record, custody/fixity report and release inventory.
- **Acceptance:** every distributed non-manifest file appears once; no unknown license is silently treated as public domain; checks reject missing/extra/path-escaping artifacts; frozen source and evidence hashes remain unchanged. Administrative publication is performed through the current authorized workflow, not by editing published paths.
- **Handoff:** evidence index to Arthur Sep 18, 2026; license/source decision to all delivery owners Oct 23, 2026; final manifest to Crystal and David Nov 6, 2026; integrity report Dec 9, 2026.

##### G1-29 Integrated Handoff, Runbook and Release Reproduction

- **Owner / reviewer:** Seema Kavatkar / Sarthak Baral. Arthur owns final release disposition; Crystal and David are consumer owners.
- **Dates:** Sep 18, 2026 baseline recipe; Oct 9, 2026/16 integration gates; Nov 6, 2026 freeze; Dec 7, 2026 to 9 clean reproduction; Dec 10, 2026 release support.
- **Dependencies:** G1-06, G1-09, G1-13, G1-16, G1-19, G1-28; published Group 2/3 consumer specifications.
- **Goal:** prove that packages meet at the interface and can be reproduced without hidden setup.
- **Work:** maintain a publication record for each cross-group exchange naming the published path, version, manifest and hashes, source revision, command, Group 1's own consumer-view load result and known limitations. Reproduce scene load, one fixed-seed labeled sample, one synchronized fault sequence and one real sensor-fed inspection replay using the published commands. Group 2/3 own full training reproduction and scientific metrics; Group 1 verifies the scene’s contribution and answers any reported incompatibility with a new published version.
- **Deliverables:** handoff publication records, smoke/replay records, dependency lock, clean-environment reproduction log and critical-repair impact register.
- **Acceptance:** each required handoff is published under the shared trees with its manifest by the scheduled gate, and no receipt, acceptance or sign-off from another group is a condition; no unresolved critical scene, label, frame or observation-specification defect at release; replay outputs satisfy the declared exact/numerical checks. The single-user procedure respects D-112 while keeping clear ownership.
- **Handoff:** integration bundle to Crystal and David Oct 9, 2026, consolidated Oct 16, 2026; frozen publication record Nov 6, 2026; audit result to Arthur Dec 9, 2026; release support complete Dec 10, 2026.

##### G1-30 Research Evidence, Paper and SpaceNemotron Liaison

- **Owner / reviewer:** Seema Kavatkar / Arthur Perotti. Sarthak and Swapnil maintain optional SpaceNemotron corpus visibility; David W. Trott owns the program paper.
- **Dates:** Sep 18, 2026 research registry; Oct 23, 2026 evidence design; Nov 2, 2026 outline input; Nov 30, 2026 results freeze; Dec 4, 2026 final text/figures.
- **Dependencies:** G1-17 through G1-29 and X-03/X-04.
- **Goal:** turn measured twin construction, validation and transfer findings into publishable evidence.
- **Work:** register hypotheses and metrics before final runs; maintain a claim-to-run map for geometry reconstruction, render fidelity, physical validation, fault observability and target reuse. Include negative findings and model limitations. Supply paper methodology, plots and data references directly from frozen artifacts. Curate optional SpaceNemotron training inputs only from approved published assets and record ingestion status; assistant critique is advisory. Text-model adaptation and generated video cannot substitute for learned inspector evidence.
- **Deliverables:** research registry, methods and limitations text, generated figures with sidecars, result/claim inventory, corpus feed record and short retrospective.
- **Acceptance:** every quantitative sentence resolves to a retained run and metric definition; plotted error bars and sample counts are supplied by the owning analysis; no proposal is phrased as a result; no synthetic reference is described as flight truth. Optional corpus ingestion has no impact on core delivery gates.
- **Handoff:** figure/claim design to David Oct 23, 2026; outline Nov 2, 2026; frozen Group 1 evidence Nov 30, 2026; publication-ready contribution Dec 4, 2026.

#### 7. Detailed-plan Traceability and Revised Weekly Execution

The following mapping carries forward the work that was explicit in the detailed twin plan but missing or too compressed in kickoff. Historical weeks remain navigation; new work belongs to the current study and experiment registry, not new week_NN source folders.

- **Week 1, Jul 27, 2026 to Aug 2, 2026, completed:** texture census and resolver work are G1-01; scene-specification-first design and dtkit skeleton are G1-06; taxonomy is G1-03; measured-data audit is G1-05; access/current-plan records are G1-28 and X-01/X-02. Preserve the sealed sources and criteria.
- **Week 2, Aug 3, 2026 to 9, completed:** conversion and material rebinding are G1-01/G1-05; structural rejection fixtures and throughput baseline are G1-06/G1-14; hierarchy extraction and scale/frame design are G1-02; label alignment is G1-03. Optional tracking rules follow D-116.
- **Week 3, Aug 10, 2026 to 16, completed:** the LOD study, noise-floor measurement, protected meshes and fidelity/cost curve are G1-17; physical-lighting calibration is G1-04; authored zones are G1-03; specification freeze and render-validator wiring are G1-06.
- **Week 4, Aug 17, 2026 to 23, completed:** sunshield separation and component subtrees are G1-02; material binding is G1-05; label coverage and agreed semantics are G1-03; headless render/sidecar checks are G1-06/G1-14; LOD close-out is G1-17.
- **Week 5, Aug 24, 2026 to 30, completed:** scale/frame measurement, hierarchy repair and reconstruction ladder are G1-02/G1-19; working-detail decision DP-G1-A is G1-17; zone provenance is G1-03; candidate gate and render set are G1-06/G1-14.
- **Week 6, Aug 31, 2026 to Sep 6, 2026, completed:** v1.1 package, manifest, gate and consumer evidence are G1-07/G1-28/G1-29; material close-out is G1-05; inspector design continuation is G1-08; first corpus feed is G1-30.
- **Week 7, Sep 7, 2026 to 13, current record:** existing Roman target reuse and flight-stage advances are credited in G1-10S/G1-19/G1-25. The old abandoned week 7 scaffold stays archived. Backlog triage, regression design and reuse skeleton continue as G1-09/G1-18/G1-16.
- **Week 8, Sep 14, 2026 to 20:** mission specification, evidence indexing, current target handoff and measurement specification take priority in G1-21/G1-28/G1-25/G1-23. Preserve the original epoch-generator, regression-sensitivity and v2 assembly work under G1-10S/G1-18/G1-09.
- **Week 9, Sep 21, 2026 to 27:** finish inspector/frame/specification freeze G1-08/G1-23, regression implementation G1-18 and fault taxonomy G1-24; start the original measured-optics comparison G1-11S. The original taxonomy session’s purpose is met by a compatible documented schema and sample checks.
- **Week 10, Sep 28, 2026 to Oct 4, 2026:** original C3 variant and epoch validation become the core fault/environment pilot G1-12S/G1-24/G1-22; camera/range/force and telemetry fixtures arrive G1-23/G1-26/G1-27; v2 gate preparation continues G1-09.
- **Week 11, Oct 5, 2026 to 11:** publish scene v2 and epoch module G1-09/G1-10S; publish compatible Roman mission pilot G1-25; support core learned closed-loop integration G1-29; continue tear and insulation variants G1-12S.
- **Week 12, Oct 12, 2026 to 18:** original reconstruction drill 1 remains G1-19; swap-in support becomes G1-29; measured optics, thermal and renderer-pairing evidence arrive G1-11S/G1-26/G1-27; render-cost contribution to scale decisions is G1-14/G1-27.
- **Week 13, Oct 19, 2026 to 25:** decide measured-material inclusion, fix reconstruction defects and close core fault pack G1-11S/G1-19/G1-24; complete extended Roman validation G1-25. Final evaluation matrix and scale sizing consume measured costs, not the old inconsistent DP-3 date.
- **Week 14, Oct 26, 2026 to Nov 1, 2026:** final-scene assembly and module inclusion G1-13; final sensor/fault acceptance G1-23/G1-24/G1-26; manifest review G1-28; original substitute-target work has moved forward to Oct 23, 2026 and reuses the completed Roman pipeline.
- **Week 15, Nov 2, 2026 to 8:** original final hardening, three consecutive green gates, provenance/license review and paper outline remain G1-13/G1-28/G1-30. Final scientific scene moves from Nov 13, 2026 to Nov 6, 2026 to give training a stable input.
- **Week 16, Nov 9, 2026 to 15:** final checkpoint support, frozen settings verification and reuse-guide execution G1-27/G1-29/G1-16; optional shot preparation G1-15S. Do not introduce unversioned physical changes after the scene lock.
- **Week 17, Nov 16, 2026 to 22:** prioritize scientific evaluation support; original hero-farm sizing, resume drill and documentation sprint remain G1-15S/G1-16; Arthur schedules named monitoring before the holiday.
- **Week 18, Nov 23, 2026 to 29:** checkpointed unattended runs only; at least midweek and week-end progress checks compare elapsed/expected time and record interruptions. Arthur owns platform escalation; Sarthak owns render health. Scientific evaluation takes priority over optional imagery.
- **Week 19, Nov 30, 2026 to Dec 6, 2026:** result freeze, failure-example renders, frozen render-provenance checks and evidence inventory are G1-27/G1-30; final docs and media land Dec 4, 2026 via G1-16/G1-15S. Original demo support is optional X-05S through G1-29 and uses a learned-policy run.
- **Week 20, Dec 7, 2026 to 10:** original weeks 20 and 21 audit, final packaging, sidecar completeness, documentation-versus-scene check, final review, retrospective and corpus record consolidate into G1-28/G1-29/G1-30. Audit runs Dec 7, 2026 to 9; final release is Dec 10, 2026. No task remains due Dec 11, 2026 to 19.

## 14. Full Group 2 Plan

### Group 2: Benchmark, Synthetic Data, and Learned Inspection Project Plan

#### 1. Group 2 Goals and Deliverables

Physical artificial intelligence (AI) uses learned models in a simulated physical environment. Group 2 turns the digital twin into a reproducible scientific benchmark: physically interpretable observations, independently evaluable labels, trained inspection models, confidence estimates, and measurements of where those models succeed or fail. Group 3 uses these learned outputs to decide where the inspector should look or fly next. The final result aims to allow another research team to regenerate the data, retrain the baselines, substitute a different telescope, and reproduce the reported evaluation.

A useful inspection result says which component may have an issue, what observations support that conclusion, how uncertain it is, what additional observation would resolve the uncertainty, and whether the inspector should request a revisit or abort. A rendered fly-around, generated image count, scripted impact report, or animation does not establish learned inspection performance.

The core research tracks are:

1. **Scene understanding:** learn component segmentation, object detection, and geometry-related visual features from images. Establish a from-scratch baseline and a pretrained fine-tuned baseline.
2. **Damage and health diagnosis:** learn visual anomaly detection and time-dependent diagnosis from available inspector, environment, and optional target telemetry. Compare visual-only, telemetry-only, and fused models.
3. **Operational perception:** deliver timestamped detections, pose or range estimates where supported, calibrated uncertainty, evidence references, and information requests to Group 3. Demonstrate their effect in closed-loop inspection.
4. **Benchmark validity:** measure generalization to unseen episodes, damage realizations, environments, rendering conditions, and the Roman telescope morphology. Keep training, tuning, and final evaluation independent.
5. **Reproducibility:** publish dataset and model versions, licenses, manifests, configurations, run records, evaluation code, and clean-environment reproduction evidence.

The benchmark covers simulated non-contact inspection and decisions relevant to mission rehearsal. It does not establish flight certification, telescope repair capability, or validated capture and repositioning dynamics. Those claims would require additional physical models and mission evidence. The Nancy Grace Roman Space Telescope track tests transfer to a second telescope asset. The National Aeronautics and Space Administration (NASA) lists Roman’s [Aug 30, 2026](https://plus.nasa.gov/scheduled-video/nancy-grace-roman-space-telescope-launch/) launch event as occurred; the available simulated asset still has to be assessed independently for geometric and material fidelity. [NASA Roman launch record](https://plus.nasa.gov/scheduled-video/nancy-grace-roman-space-telescope-launch/)

#### 2. Starting Position and Next Steps

The Aug 31, 2026 status review found substantial Group 2 script development but no accepted shared dataset; a broken Slurm launcher; competing generator implementations; no rejecting schema validator; no end-to-end notebook; and a failed older sensor report with zero valid red-green-blue images and a placeholder-like 999 metre depth error. These findings are historical evidence, not a new Sep 12, 2026 audit.

Group 2 would benefit from a clearer shared backlog and a consistent view of current progress. The attached GPU_parallelism.md also describes a later administrator-produced 10,000-frame dataset and validated throughput work. The reported generation used 1024 by 1024 output, so it does not by itself establish the inherited 1080p production floor. Please inventory and reuse the existing code and qualifying evidence where the manifest, schema, provenance, and validation match this plan, then generate the remaining full-resolution completion evidence. This helps the group build on working implementations and confirm what is ready for release.

By Sep 18, 2026, please publish an evidence-backed recovery ledger with Crystal coordinating. Each legacy task is marked **accepted**, **in progress**, **blocked**, or **not started**, with artifact hashes and the exact remaining acceptance tests. No status is inferred from script count, screenshots, or claimed progress. Group 1 is accepted as current through weeks 1 to 6 under the user’s Sep 12, 2026 update; Group 2 consumes its published releases and records only new integration defects.

##### Working Lanes and Support

- **Crystal Huang:** delivery, schema, manifests, split registry, provenance, and release. Supports training data and storage accounting.
- **Arturo M. Gamboa:** one canonical generator, deterministic parallel execution, generation scheduling, and throughput. Supports dataset composition and experiment operations.
- **Chi Chun Siu:** sensor simulation, output validation, temporal alignment, missing-data handling, and uncertainty. Supports the operational perception interface and optional Cosmos study.
- **Chloe Seo:** trained perception models, checkpoint selection, learning curves, and comparative evaluation. Supports anomaly and telemetry models.
- **Yaimara Gonzalez Pineiro:** observable damage taxonomy, labels, event-level evaluation, and diagnosis. Supports Group 1 taxonomy alignment and Roman common classes.
- **Yi-wei Liu:** benchmark design, leakage audit, ablations, statistical analysis, and evidence quality. Supports independent checks of learning results.

A reviewer listed on a task is the scientific counterpart who checks definitions and evidence. Under project decision D-112, a second person is not an additional acceptance prerequisite for the regeneration drill or release; the same delivery owner may execute the objective clean-environment checks. This does not waive repository code-review rules or the requirement for a receiving interface to pass a compatibility test. Please add your review, acceptance, and support needs in the Group 2 review section. This feedback is separate from the technical regeneration and release checks.

##### First Two Weeks: Visible Recovery Deliverables

- **Sep 14, 2026:** Arturo and Crystal inventory active sources, existing run packages, the administrator’s 10,000-frame artifact, and available scheduler allocations. Arthur Perotti verifies the live graphics processing unit (GPU) configuration. Publish source and artifact mappings before consolidation.
- **Sep 16, 2026:** one command launches the real generator from a personal clone through Slurm; a schema-invalid sample demonstrably fails; a small integration sample includes every required output. Publish the command, configuration, failure test, and sample manifest.
- **Sep 18, 2026:** G2-15 recovery ledger, G2-01 specification, G2-16 measurement specification, and the first published-scene 10-frame downstream smoke are available. Give Group 3 the schema and a machine-readable sensor sample.
- **Sep 23, 2026:** complete two independent 1,000-frame, full-output fixed-seed runs for G2-02 and the sensor validation report for G2-03. Adopt equivalent existing runs only after checking the full specification.
- **Sep 25, 2026:** publish the minimum 10,000-frame v0.1 dataset, frozen development/final split protocol, confirmed metric settings, and measured compute plan. Chloe provides the first real training curve, checkpoint, and validation predictions, even if the performance target is not yet met.

#### 3. Measurement and Data Specification

##### 3.1 Ground Truth, Measured Observations, and Inferred Outputs

Simulator ground truth is the answer key used to generate labels and score results. It includes exact geometry, true state, injected fault identity, material identity, and exact event onset. A simulated sensor produces an imperfect measurement of some of that state. A learned model receives only measurements and permitted mission priors, then predicts the answer.

Every field must carry source_kind, units, frame, timestamp convention, validity, uncertainty model, and intended use. Use source categories measured_public, derived_reference, simulated_physics, synthetic_proxy, and learned_prediction. Record confidence in each physical model separately from the model prediction confidence. An entry marked measured_public names its public source and retrieval version. A synthetic proxy identifies the assumptions used to generate it. Unknown data remain unavailable with a validity mask; they are never filled with apparently real telescope telemetry.

Keep three schema namespaces:

- observations: only the measurements an inspector could have received at that time, including instrument delays, occlusion, noise, quantization, and dropouts.
- labels: training or evaluation answer keys, excluded from deployed inference and controller observations.
- provenance: scene and sensor versions, source hashes, renderer, seed hierarchy, asset lineage, and release information. Inputs such as anomaly names, variant paths, scene IDs, and file ordering must not encode the answer to the learner.

The schema retains every kickoff field: red-green-blue images, depth, normals, motion vectors, semantic and instance segmentation, two-dimensional and three-dimensional boxes, camera intrinsics and extrinsics, inspector state, lighting and epoch metadata, material metadata, anomaly masks, task labels, and episode seeds. Availability to a deployed model is specified separately. Exact normals, masks, motion vectors, material identities, and clean poses are normally labels, not onboard observations.

##### 3.2 What to Measure, How, and When

Sampling settings below are **proposed starting configurations**, frozen after the September pilots. Store physical simulation time and acquisition time separately from wall-clock run time. Group 3 owns the dynamics integration step and must demonstrate its convergence; Group 2 does not turn display frame rate into a physics assumption.

- **Inspection camera:** collect full-resolution images at a proposed baseline 0.2 frames per simulated second, or one image every five seconds, for the core 30-minute evaluation mission. This produces 360 frames per mission before any paired renderer copy. Higher-rate inspection bursts are separate declared sensor/compute tiers enabled only after profiling and a safety-budget review. Store lens calibration, field of view, exposure, gain, rolling/global shutter assumption, motion blur, saturation mask, and acquisition/arrival timestamps. Score component recognition, visible anomaly localization, and how performance changes with projected feature size and glare. Preserve at least 1080p native published imagery under the kickoff floor; model input resizing is recorded as an experiment.
- **Range and depth:** choose a specified rangefinder or depth-sensor model. A ray query supplies clean simulation truth; the observable measurement includes justified range limits, beam geometry, incidence-dependent validity, noise, latency, and dropout. Proposed acquisition is 10 hertz. Report error in metres and normalized error by range; store misses as missing values. A clean depth annotator is not evidence that a flight depth sensor would work on a specular mirror.
- **Inspector inertial data:** proposed 50 to 100 hertz measurements of angular velocity and specific force, with bias, random noise, saturation, and coordinate conventions. An inertial measurement unit does not directly observe exact global position or accumulated change in velocity. Exact simulator state is a label; estimated navigation state carries its estimator covariance and age.
- **Inspector engineering telemetry:** proposed 1 to 10 hertz battery state, available power, thruster commands and actuator response, fuel estimate, temperature, and communication status. Fields require either a validated subsystem model from Group 3 or an explicitly synthetic proxy. Score drift, dropouts, bias, power limitations, and actuator fault diagnosis only within that declared model.
- **Environment observations:** proposed 1 hertz solar sensor measurements, illumination estimate, and radiation-counter proxy, with faster sampling only for a justified event. The true ephemeris-derived sun vector and irradiance are scenario ground truth or permitted mission priors as explicitly declared. Radiation spikes are not automatically evidence of impact damage. Include radiation-only events, damage without a radiation spike, and healthy solar variation.
- **Target telemetry:** optional simulated time series for optical alignment, temperature, electrical power, pointing, or health status, at a proposed 1 hertz with command/telemetry latency. Availability is a mission configuration switch. Public commissioning facts can justify fault classes; they do not supply live James Webb Space Telescope telemetry. Please score telemetry_unavailable missions separately and include them in the core evaluation.
- **Events and decisions:** log event onset, first physically observable time, model detection time, alert time, controller response, revisit request, and completion. Report detection delay from first observable time and also from event onset when known. Events outside sensor observability are recorded as unobservable, with their frequency reported.

The pilot tool’s existing solar, photometer, range, radiation, and state channels are useful starting implementation references. Its default time warp, clean state, impact counter, and direct anomaly reports are excluded from scientific onboard inputs. Group 3 supplies an unwarped mission-time path and independent physics-validation evidence.

##### 3.3 Damage Taxonomy and Label Policy

Start with four distinct families: visible surface/structural changes; alignment or shape changes; inspector navigation/actuation/sensor faults; and target engineering anomalies observable through optional telemetry. Group 1 authors physical variants; Group 2 specifies class definitions, severity ranges, labels, and observability conditions.

Each class needs a physical or synthetic rationale; a component; severity in units; onset and duration; positive and healthy counterfactual scenes; affected sensor channels; minimum visibility criteria; and unknown/confusable cases. Test cracks, tears, missing or displaced components, coating changes, and misalignment only when the asset and sensor resolution actually represent them. A visualized micrometeoroid scar is a synthetic observable example, not a measurement of the real C3 strike. Optical degradation smaller than camera resolution needs another validated modality or an explicit unobservable label.

Use independently sampled anomaly geometry, placement, severity, and appearance. Include healthy specular highlights, seams, shadows, compression artifacts, and geometry edges as hard negatives. Include multiple concurrent faults and nuisance changes after single-fault pilots pass. Do not make a class identifiable from a unique color, radiation spike, material filename, or known flight trajectory.

##### 3.4 Split Independence

Freeze a split registry before production generation. Assign complete causal scenario families to a split before rendering: base target/asset lineage, anomaly realization, damage history, mission trajectory family, environment realization, and capture session. Keep all correlated frames, crops, augmented copies, renderer pairs, and temporal windows from a family in the same split.

Use a proposed 70/15/15 division of eligible James Webb Space Telescope development families into training, validation, and final evaluation, adjusted only before Sep 25, 2026 when rare-class counts are known. Ratios alone do not establish independence. Hold separate stress-test families for unseen severity combinations, lighting regions, sensor faults, and dynamics regimes. Enforce no shared raw observation or anomaly realization across splits with hashes and lineage audits, not only different random seeds.

There are two explicitly named evaluation uses. **Development benchmark results** satisfy the kickoff’s interim frozen-test reporting for G2-06 and G2-09 and may inform later iteration; label them development results. **Final hidden evaluation** is locked from model developers and runs only after checkpoint freeze on Nov 13, 2026. Final benchmark claims use this latter split. Group 2’s split steward may execute final evaluation without requiring another account, but must not use the resulting labels to retune a published final model.

Roman imagery and Roman episodes remain outside all James Webb training, validation, and checkpoint selection. Group 1 may use Roman source geometry to validate the scene pipeline. Freeze a shared component ontology from supplied mission geometry without looking at Roman model performance. Report common-class zero-shot results, unsupported classes, and an optional separately named adaptation track if enough time remains. Any Roman-adapted model is scored on additional disjoint Roman episodes and never mixed into the zero-shot table.

#### 4. Models, Training, Metrics, and Resource Decisions

##### 4.1 Models to Build

The following are proposed initial architectures, not a request for every model family in the literature.

- **Tier 1:** a compact convolutional encoder-decoder trained from scratch for component segmentation, with a small detection head if boxes are a scored task. Its purpose is a transparent baseline showing what this dataset teaches without outside pretraining.
- **Tier 2:** one licensed pretrained vision backbone, fine-tuned on identical splits and labels with a segmentation/detection head. Compare initialization, compute cost, calibration, and errors. Record pretraining source and known contamination limitations.
- **Visual anomaly baseline:** a supervised localization/classification head plus one normal-only anomaly baseline trained on healthy examples. The latter tests whether unfamiliar damage can be detected without its exact class having appeared in training.
- **Temporal telemetry baseline:** a compact temporal convolutional network or gated recurrent model over past-only observation windows, producing event class, score, and missing-data-aware uncertainty. Compare against a documented threshold/change-detection baseline.
- **Fusion model:** combine learned image features with past telemetry features and validity masks. Begin with calibrated late fusion, then test a learned fusion head. Require comparisons against image-only and telemetry-only models on the same missions. The model emits hypotheses and uncertainty, not ground-truth fault IDs.
- **Navigation features:** if the deployment observation specification requires vision-derived relative pose, use a task-appropriate pose head with observable range/inertial filtering and symmetry-aware evaluation. It must be trained and evaluated on separate episodes. Group 3 retains ownership of the navigation estimator and controller.

Every trained model has a model card, training-data hash, configuration, optimizer state, seeds, learning curves, validation-selected checkpoint, inference memory/latency measurement, and failure examples. Large language model assistance or SpaceNemotron explanations cannot replace these trained perception and control artifacts.

##### 4.2 Acceptance and Scientific Success

The kickoff’s default quality floors remain: tier 1 core-class mean intersection over union at least 0.60; tier 2 anomaly per-class F1 at least 0.70; at least three independent training seeds for Group 2 comparisons; full-resolution v1.0 data at least 200 gigabytes; two byte-identical fixed-seed regenerations under the pinned environment. Intersection over union is overlap divided by union of predicted and reference regions; F1 balances precision and recall. Report class counts and class-level results beside averages.

The supplied Digital Twin records distinguish immutable artifact hash checks from new path-traced renders, whose pixels may vary. G2 must test its exact-byte floor under the pinned generator and renderer rather than assume it transfers from Group 1. If exact rendered-byte regeneration is not attainable, retain a failed exact-byte verdict and ask the Program Director for a recorded criterion change before accepting a numerically tolerant rendering reproduction. Any such revision must preserve exact schema/state/labels where deterministic, publish the measured repeated-render variation, predeclare numerical or statistical image tolerances, and keep original source/output hashes. This plan does not itself lower that inherited floor.

These are inherited proposed/confirmed project floors as recorded in the source, not measured results in this plan. Confirm the authoritative current bar policy on Sep 25, 2026. Additional targets below are **proposed engineering targets**, to confirm using development pilots and record with their rationale. They are neither NASA standards nor evidence of flight readiness.

- **Observable safety-relevant event recall:** at least 0.90 at no more than 0.10 false alerts per healthy simulated mission hour. Freeze alert aggregation, threshold, and what counts as an independent event. Report the operating-point precision, per-class recall, F1, and confidence intervals. For a supported target-attainment claim, use a one-sided 95% lower confidence bound of at least 0.90 for recall and a one-sided 95% upper bound no greater than 0.10 false alerts per hour. Report point estimates even when the available sample size cannot support those bounds; do not label that outcome a passed target.
- **Alert latency:** report median and 95th percentile delay from first observable evidence; initial goal for camera-visible events is a 95th percentile no greater than two acquisition periods plus declared inference latency, with the stricter scenario safety budget taking precedence. At the proposed 0.2-hertz camera rate, that starts at ten seconds plus inference latency. Telemetry faults use their own sampling and response budgets. Freeze per-class budgets after the pilot; a camera configuration that cannot meet a scenario’s safety timing is invalid for that scenario.
- **Confidence calibration:** proposed expected calibration error no greater than 0.05 on the validation-calibrated final model, with fixed bins and event-level unit; also report Brier score and reliability diagrams. Expected calibration error measures disagreement between predicted confidence and empirical correctness. Report class imbalance, uncertainty, and the exact binning because this scalar alone can hide poor rare-event performance.
- **Sensor validation:** proposed noiseless reprojection root mean square error no greater than 0.5 pixels and noiseless valid-depth error no greater than the larger of 0.001 metres or 0.1% of range on analytic fixtures, using the same shared fixture specification as Group 1. Separately validate noisy sensor residuals against configured distributions and valid-return coverage. These are fixture correctness targets, not claimed sensor hardware accuracy.
- **Runtime interface:** proposed compute latency from a complete available input packet to a perception result no greater than 200 milliseconds at the 95th percentile, measured on its allocated hardware. Total observation age additionally includes the five-second baseline camera cadence, exposure, readout, transport, and alignment delay. Group 3 determines whether the full age fits the scenario’s closed-loop safety budget; faster state estimation cannot invent intervening camera observations. Preserve camera resolution and publish any model resizing.
- **Missing modality robustness:** with target telemetry absent, issue valid predictions or calibrated abstentions and remain free of schema/runtime failures in every required mission. Quantify accuracy loss rather than asserting invariance.

A delivery can be scientifically complete with a measured negative result when the original task explicitly allows it. Mark it completed: target missed and retain the limitation. A negative result does not authorize claiming operational success, passing a safety gate, or claiming that a learned model improved the mission. Meeting a metric alone does not guarantee publication acceptance.

##### 4.3 Evaluation Statistics

Use independent missions/events as the evaluation unit, with repeated measurements clustered within mission and model seed. Confidence intervals are 95%, with at least 1,000 bootstrap resamples under the kickoff policy; record the resampling unit and seed. Use a hierarchical bootstrap or clearly separate within-checkpoint episode variation from between-training-seed variation.

Compare tier 1 and tier 2, sensor ablations, and renderers using paired differences on identical eligible missions. Retain the kickoff’s legacy non-overlapping separate confidence-interval criterion as a reported diagnostic, but infer improvement from the confidence interval of the paired difference. Separate interval overlap is not the appropriate paired statistical test. Predeclare the primary endpoint and a minimum practically useful effect by Sep 25, 2026; exploratory endpoints are labelled accordingly.

Rare-event exposure is sized, not guessed. With zero false alerts, approximately 30 independent healthy mission hours are needed for a one-sided 95% Poisson upper bound of 0.10 alerts per hour; correlated mission hours require additional exposure or a different uncertainty model. This exposure is required separately for each target/condition or pooled population for which that bound is asserted; pooled evidence cannot certify an individual condition. Zero observed failures does not prove zero failure probability. Use exact binomial intervals for event recall where appropriate; a recall target requires enough independent positive events per claimed class. The inherited 100 episodes per policy/condition is a floor, not proof that these rare-event targets have adequate exposure. G2-26 calculates class/event counts from pilot uncertainty and G2-22 budgets any additional healthy missions and positive events before the final run matrix is frozen.

Renderer studies have two different questions. Replay the same physical trajectory under both renderers to isolate perception changes. Then let the same policy respond to each renderer separately to measure the closed-loop mission effect; actions may diverge. Preserve the pairing metadata but do not call those diverging closed-loop frames pixel-aligned counterfactuals.

##### 4.4 Training Long Enough, with the Available GPUs

The workstation has two large GPUs physically installed, but the source documents disagree on current sharing mode, and an administrative GPU is reserved in parts of the policy. Do not budget two unrestricted cards or assume a particular hardware partitioning mode. Arthur verifies the live configuration Sep 14, 2026; record visible devices, scheduler allocations, per-job memory limits, competing reservations, and approved sustained windows. Reserve realistic weekly capacity across rendering, Group 2 training, and Group 3 training.

G2-02 and G2-22 measure:

- Warm-up time; valid unique full-output frames per second; bytes per frame and episode; failed/retried output fraction; and read/write throughput.
- Training examples or temporal windows per second; batch size; peak GPU and host memory; data-loader stall time; checkpoint size; inference latency; and end-to-end wall time.
- One-worker and matched multi-worker results with identical input partitions, quality, output schema, and code. Use distinct output directories, deterministic global frame IDs, and validated resume markers.

Compute planning uses measured quantities: generation hours equal required valid frames divided by valid frames per second divided by 3,600; training hours equal optimizer updates times measured seconds per update divided by 3,600; campaign cost sums all seeds, ablations, pilots, reruns, calibration, and evaluation. Add a proposed 25% contingency and retain at least 20% of the remaining approved compute window for final evaluation and reproduction. Show storage for raw outputs, archives, intermediates, and checkpoints separately; do not count compression padding as training data.

By Sep 25, 2026, publish a capacity worksheet for the floor dataset and each model family. Recalculate on the fidelity scene Oct 16, 2026. The attached administrator throughput result is a useful historical baseline, but must be remeasured for the actual renderer, outputs, sensor cadence, and allocation. Its eight-worker setting is not an automatic default.

Run learning curves at roughly one-quarter, one-half, and the full training allocation using nested subsets of independent training families. Validation performance, rare-class coverage, and uncertainty determine whether more data or longer training is needed. Proposed plateau rule: after the planned minimum data exposure, the primary validation score improves by less than one percentage point across three scheduled evaluations, with no unresolved learning-rate or data-quality defect. Log evaluations by optimizer updates and examples seen. A plateau does not establish task success; it triggers a recorded data/model diagnosis when targets remain unmet.

Production runs checkpoint at least hourly and before scheduler expiry; record optimizer, scheduler, random-number states, data sampler position, and completed sample IDs. Prove controlled interruption and continuation before multi-day jobs. Final trained checkpoints freeze Nov 13, 2026. Months of hardware availability are an opportunity for measured learning experiments, not a substitute for a valid dataset and experiment design.

#### 5. Task Cards: Preserved Kickoff Tasks

All dates are in 2026. A task’s start date is the remaining-work or extension window, not a request to reset already accepted historical work. Each output has a manifest, code/configuration version, run identifiers, measurements, and a recorded verdict.

##### G2-01 Synthetic Schema v1 (Baseline)

- **Owner/reviewer:** Crystal Huang / Chi Chun Siu; Yaimara supports labels. **Start/due:** Sep 14, 2026 / Sep 18, 2026. **Dependencies:** existing schema, G2-15 inventory, published Group 1 scene specification; retain a stub fixture.
- **Goal:** make every generated field unambiguous so models can train and Group 3 can consume the same sample.
- **Steps:** map all kickoff fields to real annotators or explicit unavailable values; define units/frames and transforms; add observation/label/provenance separation, temporal IDs, latency, masks, and fault-event IDs; implement a rejecting validator and documented valid/invalid examples. Extend compatibility without silently changing historical schema v1 semantics; issue a versioned additive revision where required.
- **Deliverables:** schema, field dictionary, example sample, migration notes, validator, and specification report.
- **Acceptance:** 100% of required fields have type, units, provenance and use; missing required fields, invalid labels, wrong dimensions, and inconsistent timestamps fail; Group 3 consumption smoke records no ambiguous frame or privilege mapping.
- **Handoff:** schema plus sample to Gwen Sarapata, Haibin Zhang, and Justin Wei on Sep 18, 2026; frozen protocol revision Sep 25, 2026.

##### G2-02 Replicator Pipeline v1 and Throughput Measurement (Baseline)

- **Owner/reviewer:** Arturo M. Gamboa / Crystal Huang; Chi supports annotators. **Start/due:** Sep 14, 2026 / Sep 23, 2026. **Dependencies:** G2-15, G2-01; published scene or specification-compatible stub.
- **Goal:** produce correct, repeatable observations and measure the real generation budget.
- **Steps:** consolidate the generator; repair launch-root resolution; parameterize scene/config/output; run a 10-frame integration test; then two independent default 1,000-frame batches with every required field. Check restart, unique frame ownership, and output hashes. Reuse qualifying existing evidence only after matching the specification.
- **Deliverables:** canonical generator and launcher, two manifests, hash comparison, accepted batch, throughput/resource and bytes-per-frame report.
- **Acceptance:** both 1,000-frame runs complete and validate; the specified scientific payloads regenerate byte-identically in the pinned environment under the existing G2 floor; all annotators are present; no duplicate IDs or overwritten outputs. Declare the payload/log boundary before running and report both. If rendered pixels cannot reproduce exactly, this task’s inherited exact-byte gate remains unmet pending the formal bar decision described in section 4; a tolerance cannot be introduced silently.
- **Handoff:** valid samples and measured capacity to Chloe and G2-04 on Sep 23, 2026; config and schema smoke to Group 3 on Sep 18, 2026.

##### G2-03 Sensor Model and Output Validation Suite (Baseline)

- **Owner/reviewer:** Chi Chun Siu / Yi-wei Liu. **Start/due:** Sep 14, 2026 / Sep 23, 2026. **Dependencies:** G2-01, G2-02 pilot, G2-16 measurement definitions.
- **Goal:** verify that sensor outputs have the expected physical and numerical meaning before learning consumes them.
- **Steps:** create analytic plane/sphere/checkerboard fixtures; verify depth conventions, masks, boxes, projection, transforms, exposure, clipping, noise, and metadata; distinguish background depth from invalid returns; test deliberately corrupted records; investigate the old failed report rather than adopting its six-metre threshold.
- **Deliverables:** sensor presets, blocking validation suite, fixture results, full batch report, known-limitations note.
- **Acceptance:** the Sep 23, 2026 report tests the provisional fixture thresholds in section 4; Sep 25, 2026 review confirms those definitions and any pilot-supported update, with affected checks rerun. Residual distributions match the configured noise model within documented confidence bounds; all corrupted fixtures fail; no unexplained missing outputs. Required schema and integrity checks cover every sample; expensive radiometric spot checks follow a frozen stratified audit.
- **Handoff:** presets and numerical error budget to Haibin Zhang and Justin Wei Sep 23, 2026; temporal extension in G2-18 by Oct 2, 2026.

##### G2-05 Domain Randomization as Physical Parameters (Baseline)

- **Owner/reviewer:** Arturo M. Gamboa / Chi Chun Siu. **Start/due:** Sep 18, 2026 / Oct 2, 2026. **Dependencies:** G2-01, G2-03, G2-16; Group 1 materials, illumination and zones.
- **Goal:** vary the causes of visual and sensor changes so a trained model learns inspection evidence rather than scene shortcuts.
- **Steps:** configure epoch/sun geometry, exposure, optics, noise, material uncertainty, range, view, motion, damage severity, nuisance changes and modality availability. Preserve physically linked variables together. Generate marginal and important joint coverage checks, and healthy counterfactuals. Use validation errors to revise training distributions with versioned decisions.
- **Deliverables:** physical-parameter configuration, provenance/range rationale, coverage generator, shortcut-control batch, train/evaluation range maps.
- **Acceptance:** no hidden hardcoded sweep lists; declared category lists in versioned configurations are allowed; every release reports coverage and missing bins; impossible parameter combinations are rejected; held-out ranges are absent from training.
- **Handoff:** randomization package to Chloe and Christian Coffrant Oct 2, 2026; fidelity-scene remeasurement and coverage update Oct 16, 2026.

##### G2-04 Dataset v0.1, Stub Scene, Fixed Seed (Baseline)

- **Owner/reviewer:** Arturo M. Gamboa / Crystal Huang. **Start/due:** Sep 18, 2026 / Sep 25, 2026. **Dependencies:** G2-01 to G2-03, G2-17 initial split registry.
- **Goal:** deliver the first accepted dataset that supports real training and reproducible review.
- **Steps:** generate or qualify at least 10,000 complete frames; record whether they use a stub or published target scene; preserve sequences where present; validate every sample; assign splits by scenario family; package the clean-clone regeneration command and execute it.
- **Deliverables:** jwst_synth_v0.1, manifest, field statistics, splits, draft data card, validation and regeneration record; a clean-kernel executed notebook reading the actual package.
- **Acceptance:** at least 10,000 valid frames at the agreed full output specification, complete manifests, zero split-lineage overlap, all blocking checks green, and byte-identical fixed-seed regeneration in the pinned environment. A stub release is explicitly labelled as such and cannot substantiate final telescope claims.
- **Handoff:** versioned dataset to Chloe and Yaimara Sep 25, 2026; machine-readable sample and loading example to Gwen the same day.

##### G2-07 Dataset v0.2 on Scene v2 (Baseline)

- **Owner/reviewer:** Arturo M. Gamboa / Yaimara Gonzalez Pineiro; all members support. **Start/due:** Oct 5, 2026 / Oct 23, 2026. **Dependencies:** G2-05, G2-18, G2-19; Group 1 fidelity release Oct 9, 2026.
- **Goal:** train on realistic telescope scenes and observable anomaly episodes before the full campaign.
- **Steps:** load the published fidelity scene within a week; rerun all sensor tests; collect at least 100,000 frames with event labels, episode context, illumination metadata, and healthy controls. Audit physical visibility and mask alignment across anomaly classes. Remeasure path-traced cost and compression.
- **Deliverables:** jwst_synth_v0.2, episode tables, anomaly audit, updated data card, split manifest, throughput and coverage results.
- **Acceptance:** v0.1 gates plus artifact-backed anomaly-audit findings with owner and run provenance, usable temporal channels, no invalid labels presented as observations, and documented representation of each core class. Close mask/visibility defects before promotion. The technical checks determine artifact completion. Please record plan feedback, acceptance, and support needs separately in the review section.
- **Handoff:** training-ready rolling accepted shards to Chloe from Oct 9, 2026; complete package Oct 23, 2026 to Group 3 and the scale decision. Stub runs remain a development fallback, not final fidelity evidence.

##### G2-08 Dataset v1.0 at Full Scale (Baseline Floor, Stretch Scale)

- **Owner/reviewer:** Arturo M. Gamboa / Crystal Huang; Yi-wei supports quality. **Start/due:** Oct 19, 2026 / Nov 6, 2026. **Dependencies:** G2-07 accepted rolling shards, G2-17/18/19, measured capacity and approved schedule.
- **Goal:** freeze a scientifically useful episode dataset with enough independent cases to support the final claims.
- **Steps:** size production from the measured coverage and uncertainty requirements; validate controlled interruption/resume before long generation; generate sharded multi-task missions from accepted Oct 9, 2026 fidelity inputs and the Oct 23, 2026 scientific content candidate. Record the scene-content hash for every shard. Between Oct 23, 2026 and Nov 6, 2026, a scene correction requires an impact record and regeneration or exclusion of affected samples; unchanged compatible shards retain their own version evidence. Run all-sample integrity checks and stratified physical audits, then reconcile the final scene and data manifests on Nov 6, 2026. Production must not wait for the Nov 6, 2026 custody freeze to receive its first final-science inputs.
- **Deliverables:** versioned v1.0 dataset, at least 200 gigabytes of genuine required data at at least 1080p, immutable final splits, episode and event tables, manifests, coverage report, regeneration configuration. One million or more frames and one to two terabytes remain stretch scale.
- **Acceptance:** inherited floor plus valid independent-case counts from G2-26, zero leakage, complete restart evidence, no duplicate/padded outputs, and no silent reduction of resolution, required outputs or scale. Arthur coordinates storage before total /data use exceeds 2.5 terabytes; if feasible capacity fails, record a formal risk/decision instead of claiming the floor met.
- **Handoff:** frozen v1.0 to all groups Nov 6, 2026; updated training-capacity and remaining-evaluation budget the same day.

##### G2-06 Perception Baseline Tier 1, From Scratch (Baseline)

- **Owner/reviewer:** Chloe Seo / Yi-wei Liu. **Start/due:** Sep 21, 2026 / Oct 9, 2026. **Dependencies:** accepted G2-04 training samples, G2-17/26 protocol.
- **Goal:** establish what a compact learned model can recognize from this dataset alone.
- **Steps:** implement the reproducible training/evaluation path; train at least three independent seeds; choose checkpoints only on validation; measure segmentation and any scored detection task by class, range, lighting, and anomaly status. Run shuffled-label and simple-baseline checks on development data to detect leakage or trivial shortcuts.
- **Deliverables:** training code/configurations, three checkpoints, learning curves, interim frozen development-benchmark predictions, error analysis with the three largest failures, first Group 3 inference adapter.
- **Acceptance:** core-class mean intersection over union at least 0.60 under the inherited floor, complete run evidence and seed dispersion; a missed floor stays open or receives a documented rebaseline. Training progression begins Sep 25, 2026; a model is not called learned merely because a training script exists.
- **Handoff:** usable pilot checkpoint and observation adapter to Gwen by Oct 9, 2026; errors to Arturo and Group 1 material owners the same day. Final held-out scoring follows November freeze.

##### G2-09 Perception Tier 2, Pretrained Fine-Tune (Baseline)

- **Owner/reviewer:** Chloe Seo / Crystal Huang. **Start/due:** Oct 12, 2026 / Nov 13, 2026. **Dependencies:** G2-06, accepted G2-07/08 shards, G2-22 campaign.
- **Goal:** quantify whether outside pretraining improves inspection at a known training and inference cost.
- **Steps:** license-check one backbone; record its training provenance; fine-tune at least three seeds; use the same class mapping, splits, data budget, and evaluation as tier 1; measure class performance and training cost; freeze calibration and checkpoint selection without final-test access.
- **Deliverables:** model card, checkpoints, same-split development comparison, paired effect intervals, cost/latency analysis, Nov 13, 2026 frozen final-evaluation candidates.
- **Acceptance:** retain the kickoff comparison requirement and report its separate-interval overlap diagnostic; assess improvement using the predeclared paired-difference interval. A positive or negative finding is complete if reproducible, statistically defined, and analyzed. Both tiers remain in final benchmark results; no unsupported superiority claim.
- **Handoff:** first fine-tuned adapter to Gwen Oct 23, 2026; frozen models to Justin and David W. Trott Nov 13, 2026; final results by Nov 30, 2026.

##### G2-10 Anomaly Detection Suite (Baseline)

- **Owner/reviewer:** Yaimara Gonzalez Pineiro / Chloe Seo. **Start/due:** Oct 5, 2026 / Nov 20, 2026. **Dependencies:** G2-19 taxonomy, G2-07/08, G2-20/21, G2-26.
- **Goal:** detect and localize observable faults with measured false alarms, including normal scenes that look suspicious.
- **Steps:** train supervised and healthy-only baselines; score event alerts and localization separately; stratify by class, severity, pixel visibility, modality availability, and unseen realization. Fix thresholds on validation, then run frozen evaluation. Measure physical observability separately from model misses.
- **Deliverables:** detection suite, per-class precision/recall/F1, localization metrics, false alerts per healthy mission hour, detection-delay curves, missed-event and false-alert evidence packages.
- **Acceptance:** inherited tier 2 per-class F1 at least 0.70, or an explicit measured shortfall with iteration/limitation record; evaluate proposed recall/false-alert goals with sufficient exposure and confidence intervals. No hidden event ID, exact injected fault state, or direct simulator impact flag reaches the learner.
- **Handoff:** development anomaly outputs to Gwen Oct 9, 2026 and full interface Oct 16, 2026; frozen evaluation and taxonomy to David and Haibin Nov 20, 2026.

##### G2-11S SPEED+ Transfer Track (Stretch)

- **Owner/reviewer:** Chloe Seo / Yaimara Gonzalez Pineiro. **Start/due:** Nov 2, 2026 / Nov 27, 2026. **Dependencies:** mandatory learned-model and Roman work on track; source dataset license/protocol audit.
- **Goal:** position the benchmark against an external spacecraft pose dataset without pretending incompatible labels are interchangeable.
- **Steps:** audit local SPEED+ version, supported image domains, pose conventions and labels; define a shared pose/feature task or a clearly separate adaptation protocol. Train/evaluate each direction only where labels and target geometry make the task valid; report domain-specific results and uncertainty.
- **Deliverables:** compatibility map, protocol, training and evaluation configurations, transfer report and confidence intervals, exclusions and license notes.
- **Acceptance:** reproducible comparison on genuinely comparable tasks; no direct telescope segmentation-class scoring against unrelated spacecraft parts; no unsupported claim of real spaceflight validation. Incompatible directions are recorded as unsupported rather than fabricated.
- **Handoff:** optional external-validity appendix to Crystal and David Nov 27, 2026. Skip through a recorded scope decision if it threatens baseline evidence or the Dec 10, 2026 release.

##### G2-12 Robustness, Ablations, and Failure Modes (Baseline)

- **Owner/reviewer:** Yi-wei Liu / Chloe Seo. **Start/due:** Oct 19, 2026 / Nov 27, 2026. **Dependencies:** G2-26 predeclared matrix, G2-08, G2-22 frozen models, G2-24/25.
- **Goal:** explain which data and sensors produce useful learning and which conditions break it.
- **Steps:** execute a bounded matrix covering training randomization, image/telemetry/fusion, target telemetry unavailable, uncertainty handling, and material/noise extremes. Use at least three training seeds in every training ablation cell. Separate inference-only perturbations from training interventions. Rank paired effect sizes and retain failure clips plus records.
- **Deliverables:** ablation matrix, seed-level results, confidence intervals, effect-size ranking, failure taxonomy and Group 3 cross-reference against its published artifact.
- **Acceptance:** every planned cell resolves to valid results or an explicit missed gate; required three-seed training comparisons complete; primary comparisons are distinct from exploratory analyses; failures resolve to actual episode/event IDs.
- **Handoff:** primary findings to David and Haibin Nov 27, 2026; final joined taxonomy Nov 30, 2026. D-112 permits artifact-based cross-reference without a joint review session.

##### G2-13S Cosmos Augmentation Study (Stretch)

- **Owner/reviewer:** Chi Chun Siu / Arturo M. Gamboa. **Start/due:** Nov 2, 2026 / Nov 20, 2026. **Dependencies:** approved optional compute, fixed baseline model/protocol, core campaign protected.
- **Goal:** test whether generated augmentation improves measured perception without corrupting geometry or labels.
- **Steps:** use training images only; retain model version/input hashes and settings; identify label-preserving transformations or create a separately labelled weakly supervised track; keep evaluation fully physical-rendered and independent. Match the baseline training budget and run a paired comparison.
- **Deliverables:** augmentation manifest, label-consistency audit, training configuration, effect estimates and confidence intervals, positive/negative conclusion.
- **Acceptance:** no generated image is treated as exact physical ground truth without label validation; a measured positive or negative effect is acceptable; training augmentation does not enter final evaluation. All cost and provenance sidecars are complete.
- **Handoff:** optional finding to Crystal Nov 20, 2026. Disable through a scope record if it competes with core training, final evaluation, or reproduction.

##### G2-14 Data Card, Quality Report, and Release (Baseline)

- **Owner/reviewer:** Crystal Huang / Yi-wei Liu; whole group supports. **Start/due:** Nov 16, 2026 / Dec 4, 2026, release verification Dec 10, 2026. **Dependencies:** frozen data/models; G2-10/12/24/25/26/28.
- **Goal:** make the benchmark usable and its claims checkable by an outside research team.
- **Steps:** document source/license, class and event composition, schema, split lineage, physical assumptions, sensor availability, calibration, metrics, training costs, limitations and intended use. Regenerate every table from frozen artifacts. Run the instruction-only sample reproduction in a clean environment without private pipeline paths; reconcile publication hashes after any repair.
- **Deliverables:** final data card, model index, quality report, results table, example notebook, regeneration/retraining/evaluation commands, release candidate and integrity manifest.
- **Acceptance:** all claims resolve to evidence; fixed-seed sample reproduces byte for byte on the pinned stack; no private paths or inaccessible dependencies; unsupported physical or real-world claims removed. Under D-112, the clean-environment drill may be performed by one user.
- **Handoff:** content-complete package to David and program release owner Dec 4, 2026; reproducibility corrections Dec 7, 2026 to 9; final reviewed manifest Dec 10, 2026.

#### 6. Task Cards: New and Important Work for the Mission

##### G2-15 Recovery, Canonical Generator, and Evidence Ledger (New Baseline)

- **Owner/reviewer:** Crystal Huang / Arturo M. Gamboa. **Start/due:** Sep 14, 2026 / Sep 18, 2026. **Dependencies:** Aug 31, 2026 report, current team artifacts, shared platform policy.
- **Goal:** give the group one executable source of truth and a backlog tied to evidence.
- **Steps:** inventory both generators and later administrator outputs; select the canonical implementation on capability and validation; preserve unique logic/history; resolve private paths and seed 42; use canonical project seed 50 with a recorded derivation of independent training, validation, and evaluation seeds; create missing configuration, quality, documentation, decision and checklist indexes. Archive competing roots only after provenance and restore checks.
- **Deliverables:** source-map decision, task status ledger, one configuration-driven command, clean-kernel end-to-end notebook source and execution evidence, recovery run.
- **Acceptance:** every legacy task has evidence or a concrete gap; real Slurm launch succeeds from a clone; one code path serves notebook and batch; generated outputs stay outside source. Live-source ownership is unambiguous.
- **Handoff:** recovery package to all Group 2 members and program owner Sep 18, 2026; progress reviewed twice weekly through Oct 9, 2026.

##### G2-16 Mission Measurements and Observation Privilege Specification (New Baseline)

- **Owner/reviewer:** Chi Chun Siu / Yaimara Gonzalez Pineiro. **Start/due:** Sep 14, 2026 / Sep 18, 2026; numerical freeze Sep 25, 2026. **Dependencies:** G2-01 draft; Group 1 frames/zones; Group 3 mission and sensor assumptions.
- **Goal:** specify what the inspector can actually observe and what remains hidden answer-key information.
- **Steps:** turn section 3 into a field-by-field register with instrument/proxy source, units, acquisition and arrival times, sample rates, reference frames, range, error, availability and model input permissions. Define available mission priors and target telemetry switch. Test an observation-only model path using stripped records.
- **Deliverables:** measurement_register.yaml, observation_contract.json, uncertainty/error-budget note, forbidden-field test and example mission packet.
- **Acceptance:** every measured claim has an instrument or labelled proxy; every model feature has a permitted information source; zero forbidden fields reach inference; no future timestamp is consumed; the specification covers camera, inspector, environment, and optional target channels.
- **Handoff:** register to Gwen, Haibin and Jonathan Cirone Sep 18, 2026; fixed pilot settings Sep 25, 2026.

##### G2-17 Leakage-Resistant Splits and Dataset Lineage (New Baseline)

- **Owner/reviewer:** Crystal Huang / Yi-wei Liu. **Start/due:** Sep 18, 2026 / Sep 25, 2026. **Dependencies:** G2-01/16, pilot scenario catalogue.
- **Goal:** ensure that reported generalization comes from new missions rather than reused frames or hidden labels.
- **Steps:** assign scenario families before generation; derive split-scoped seeds; link frames, augmentations, renderer pairs and temporal windows to immutable parents; separate development reporting from final hidden evaluation; quarantine all Roman imagery; scan features and filenames for target leakage.
- **Deliverables:** split registry, lineage graph/index, hash audit, duplicate/near-duplicate audit, locked final-set protocol and Roman access rules.
- **Acceptance:** zero cross-split observation/realization lineage overlap; every output maps to one family and split; adjacent temporal windows and renderer counterparts cannot cross partitions; a deliberately leaked fixture is rejected. Public-pretraining contamination limitations are recorded.
- **Handoff:** split application programming interface and manifests to Chloe, Arturo and Group 3 training owners Sep 25, 2026; re-audit each release and final Nov 6, 2026 freeze.

##### G2-18 Temporal Sensor and Telemetry Dataset (New Baseline)

- **Owner/reviewer:** Chi Chun Siu / Yi-wei Liu; Arturo supports generation. **Start/due:** Sep 21, 2026 / Oct 2, 2026. **Dependencies:** G2-03/16; Group 3 sensor/dynamics pilot; G2-17.
- **Goal:** provide learnable time histories with valid synchronization and realistic imperfections.
- **Steps:** generate past-only windows and missing-data masks; model sample rate, latency, dropped packets, bias and drift separately; record event onsets and observable times; add realistic healthy nuisance sequences and decoupled radiation/damage controls. Keep synthetic target telemetry separately identifiable.
- **Deliverables:** episode/time-series schema, aligned pilot sequences, sensor residual analysis, missing-modality examples, temporal data loader and leakage tests.
- **Acceptance:** acquisition/arrival order is valid; all frame transforms and units match; causal alignment error stays within the frozen sensor timing budget; no future resampling or ground-truth interpolation enters model inputs; dynamics source and fidelity are present in every episode.
- **Handoff:** pilot sequences to Chloe and Gwen Oct 2, 2026; accepted sequences continuously into v0.2 and v1.0. Fidelity limitations are attached, not buried in code.

##### G2-19 Damage Taxonomy, Severity, and Observability Benchmark (New Baseline)

- **Owner/reviewer:** Yaimara Gonzalez Pineiro / Chi Chun Siu; Chenchen Shen is the Group 1 counterpart. **Start/due:** Sep 18, 2026 / Oct 2, 2026. **Dependencies:** G2-16; Group 1 variant and component specification.
- **Goal:** distinguish a true visual or sensor inspection task from a conspicuous scripted damage cue.
- **Steps:** define core classes and physical/synthetic grounding; specify severity and observable sensor effects; author healthy matched controls and confounders; measure projected pixels/contrast across standoff and view; identify unobservable cases and unknown classes. Validate representative masks against the rendered surface.
- **Deliverables:** anomaly ontology, scenario/label specification, severity ladders, visibility envelope, labelled positive/negative pilot set, C3-related limitations note.
- **Acceptance:** every core class has independent positive realizations, healthy confounders, units and an observable-mechanism rationale; minimum detectability is measured rather than assumed; ground-truth cause and observed symptom have separate labels.
- **Handoff:** taxonomy and authoring requests to Chenchen Sep 25, 2026; accepted observable pilots to Chloe/Gwen Oct 2, 2026; variant revisions versioned through final dataset freeze.

##### G2-20 Learned Temporal and Multimodal Diagnosis (New Baseline)

- **Owner/reviewer:** Yaimara Gonzalez Pineiro / Chloe Seo; Chi supports temporal features. **Start/due:** Oct 5, 2026 / Nov 6, 2026; final checkpoints Nov 13, 2026. **Dependencies:** G2-18/19, G2-06, G2-22.
- **Goal:** learn whether combining images and sensor histories improves fault identification and follow-up decisions.
- **Steps:** train a threshold reference, telemetry sequence model, image model, and calibrated late-fusion baseline; add a learned fusion head only after data validation; include modality dropout training, severity variation and simultaneous-event tests. Use three training seeds per trained comparison and matched episode splits.
- **Deliverables:** models, learning curves, modality ablations, event predictions, evidence attribution, uncertainty/missing-data behavior, recommended follow-up observation types.
- **Acceptance:** all outputs derive from permitted histories; inherited anomaly F1 and proposed recall/false-alert targets are measured; fusion improvement requires a positive predeclared paired effect or is reported as absent. Target-telemetry-unavailable missions remain executable and separately scored.
- **Handoff:** first diagnosis adapter to Gwen Oct 16, 2026; full development model Nov 6, 2026; locked trained artifacts Nov 13, 2026 for closed-loop final evaluation.

##### G2-21 Confidence Calibration, Abstention, and Alert Policy (New Baseline)

- **Owner/reviewer:** Yi-wei Liu / Chloe Seo. **Start/due:** Oct 12, 2026 / Nov 13, 2026. **Dependencies:** G2-10/20 development scores; G2-26 protocol.
- **Goal:** give the planner meaningful confidence and make alert thresholds accountable.
- **Steps:** fit temperature or other calibration on a dedicated validation subset; calibrate event alert aggregation; choose thresholds against declared false-alert/recall tradeoffs; measure uncertainty on out-of-distribution cases and missing channels; specify abstain, request another view, and insufficient-evidence outputs.
- **Deliverables:** calibration parameters, reliability diagrams, Brier and expected-calibration-error results, threshold file, alert aggregation rules, abstention and revisit interface.
- **Acceptance:** thresholds freeze without final-test labels; proposed calibration and operational false-alert targets are tested with uncertainty; every reported probability names its predicted event and horizon. Out-of-distribution scores are not advertised as guaranteed safety probabilities.
- **Handoff:** provisional alert semantics to Jonathan/Gwen Oct 16, 2026; final calibration and thresholds to Justin Nov 13, 2026.

##### G2-22 Measured Training Campaign and Learning-Curve Decisions (New Baseline)

- **Owner/reviewer:** Chloe Seo / Arturo M. Gamboa; Crystal owns the approved budget ledger. **Start/due:** Sep 21, 2026 / Nov 13, 2026. **Dependencies:** accepted samples, G2-02 profiling, Arthur’s live allocation, G2-26.
- **Goal:** spend sustained GPU time on evidence-producing learning with clear stopping and expansion decisions.
- **Steps:** profile one complete train/evaluate/checkpoint cycle; test memory-efficient batching and matched scaling; budget all model seeds and ablations; prove resume; run nested data-size and duration curves; diagnose plateaus; schedule additional data or training only with a stated hypothesis. Freeze final checkpoints after validation selection.
- **Deliverables:** capacity worksheet Sep 25, 2026, updated fidelity budget Oct 16, 2026, checkpoint/resume proof, weekly cost/learning ledger, final seeds and checkpoint register Nov 13, 2026.
- **Acceptance:** at least three seeds per required Group 2 learned comparison; every run records examples/updates seen, wall time and resource use; no duplicated frame ownership or overwritten checkpoint; incomplete training is visible. Floor target misses produce recorded decisions, not silently shortened runs.
- **Handoff:** weekly compute requirements to program scheduling; usable vision pilot Oct 9, 2026; frozen models to Group 3 Nov 13, 2026.

##### G2-23 Perception-to-Action Interface and Early Learned Pilot (New Baseline)

- **Owner/reviewer:** Chi Chun Siu / Chloe Seo; Gwen Sarapata is the receiving owner. **Start/due:** Sep 25, 2026 / Oct 16, 2026; pilot Oct 9, 2026. **Dependencies:** G2-01/16, first G2-06 model, Group 3 environment/observation adapter.
- **Goal:** make trained perception influence actual inspection decisions with explicit latency and uncertainty.
- **Steps:** publish model loading and inference functions; emit acquisition and arrival timestamps, component hypotheses, event probabilities, confidence/validity, evidence locations, estimator error where available, and revisit request. Define stale/missing output behavior; time end-to-end inference; run a single scenario in which a learned observation changes the next view, followed by a healthy control.
- **Deliverables:** typed interface, model package, example observations/results, latency profile, integration test and paired pilot trajectories.
- **Acceptance:** Oct 9, 2026 pilot uses an actual trained checkpoint and sensor observations; no privileged labels reach actions; Oct 16, 2026 interface passes stale/dropout and invalid-confidence cases; Group 3 logs the received belief and resulting action. Pilot success is integration evidence, not final effectiveness proof.
- **Handoff:** pilot to Gwen/Christian Oct 9, 2026; full interface to Jonathan/Justin Oct 16, 2026; backwards-compatible final model drop Nov 13, 2026.

##### G2-24 Paired Renderer Perception Evaluation (New Baseline)

- **Owner/reviewer:** Yi-wei Liu / Chi Chun Siu; Justin Wei owns the Group 3 paired runner. **Start/due:** Oct 12, 2026 / Nov 20, 2026. **Dependencies:** G2-17/26, Group 1 renderer certification, frozen models Nov 13, 2026.
- **Goal:** measure how rendering fidelity changes learned perception and its consequences for inspection.
- **Steps:** implement identical-trajectory paired observations with matched physical state, sensor parameters and seeds; compare the actual renderer modes supported by the pinned simulator, recording backend names rather than assuming every real-time renderer is rasterization. Compute paired perception, alert and calibration gaps; send failures to the closed-loop analysis.
- **Deliverables:** renderer-pair manifest, development pilot Oct 16, 2026, final predictions and paired statistics, glare/noise/material error attribution.
- **Acceptance:** pair matching validated; no training/final overlap; final intervals use independent missions and training seeds; inference changes only by intended renderer condition; closed-loop divergences scored separately by Group 3. At least 100 episodes per policy variant and required condition in joint evaluation under the kickoff floor; for a learned Group 3 policy, balance 20 episodes across each of five training seeds. The proposed core condition set is James Webb nominal/stress and Roman zero-shot nominal/stress, subject to the Oct 23, 2026 frozen matrix.
- **Handoff:** pilot to Justin Oct 16, 2026; final perception results to David Nov 20, 2026; joint interpretation by Nov 30, 2026.

##### G2-25 Held-Out Roman Telescope Transfer (New Baseline)

- **Owner/reviewer:** Chloe Seo / Yaimara Gonzalez Pineiro. **Start/due:** Sep 25, 2026 / Nov 27, 2026; assets/schema pilot Oct 2, 2026. **Dependencies:** Group 1 published Roman asset, G2-17 common ontology, frozen James Webb models Nov 13, 2026.
- **Goal:** test whether the benchmark and trained inspection models generalize to a different telescope shape.
- **Steps:** validate Roman scene ingestion without using its images for learning; freeze common component and event classes; document the supplied outreach asset’s geometric limitations; create disjoint Roman evaluation mission families; score zero-shot perception, event diagnosis and uncertainty, then deliver to Group 3’s closed-loop transfer evaluation.
- **Deliverables:** Roman dataset adapter, common-class map, transfer protocol, independent episode set, class-aware transfer and unsupported-class report, paired uncertainty estimates.
- **Acceptance:** zero Roman images/episodes in James Webb training or checkpoint selection; no unjustified JWST-specific labels or dimensions imposed on Roman; native and transfer results reported separately; unsupported classes explicit. Transfer improvement is an empirical outcome, not an assumed consequence of target complexity.
- **Handoff:** Roman geometry/sensor-specification sample to Group 3 Oct 2, 2026 using the existing asset; mission-compatible pilot follows Group 1’s Oct 9, 2026 integration and transfer validation follows its Oct 23, 2026 report. Frozen Roman evaluation set Nov 6, 2026; final zero-shot findings Nov 27, 2026.

##### G2-26 Benchmark Specification, Metrics, and Statistical Power (New Baseline)

- **Owner/reviewer:** Yi-wei Liu / Crystal Huang; David W. Trott is the Group 3 counterpart. **Start/due:** Sep 18, 2026 / Sep 25, 2026; validation addendum Oct 2, 2026; final evaluation matrix Oct 23, 2026. **Dependencies:** G2-16 measurement draft, G2-17 split draft, and G2-19’s Sep 25, 2026 taxonomy/initial observability fixtures. G2-19’s complete Oct 2, 2026 pilot validates the protocol before production; it is not a prerequisite for drafting the Sep 25, 2026 definitions.
- **Goal:** decide in advance what counts as a useful result and how much independent evidence is required.
- **Steps:** define frame, component, event, mission-hour and training-seed denominators; define alert deduplication, observability and abstention scoring; choose primary endpoints, practical effect sizes and intervals; calculate required healthy exposure and positive events from pilot uncertainty; bound the ablation matrix and include rare-event stress cases.
- **Deliverables:** benchmark protocol, metric specification and executable reference scorer, proposed/ratified target ledger, power/precision calculation, final run matrix Oct 23, 2026.
- **Acceptance:** every published metric has a unit, numerator, denominator, threshold-selection split, confidence method and interpretation; scores agree on hand-calculated fixtures; final evaluation cannot be altered after results are seen without a new labelled protocol.
- **Handoff:** protocol to all groups Sep 25, 2026; locked conditions/sample sizes to Arturo/Justin Oct 23, 2026; final metrics source frozen Nov 13, 2026.

##### G2-27 Mission-Rehearsal Analysis and Useful Inspection Report (New Baseline)

- **Owner/reviewer:** Yaimara Gonzalez Pineiro / Yi-wei Liu; David and Haibin are receiving counterparts. **Start/due:** Oct 19, 2026 / Nov 30, 2026. **Dependencies:** G2-20/23, frozen Group 3 joint evaluation.
- **Goal:** turn model outputs into findings an operator can use to plan observations and understand mission limitations.
- **Steps:** define an inspection report with component/evidence/uncertainty, detected and missed observable events, false alerts, delayed detections, coverage gaps, requested revisits and resource consequences. Analyze healthy, visible-damage, hidden/telemetry-only, low-observability, and sensor-degraded missions. Compare trained diagnosis-driven decisions against fixed surveys and scripted alarm rules on matched initial conditions.
- **Deliverables:** machine-readable mission report schema, generated example reports, aggregate diagnosis-to-action analysis, failure casebook.
- **Acceptance:** reports derive from learned predictions and actual rollout records; simulator answers appear only in a separate evaluation section; every operational claim cites measured evidence; safe abort, unobservable damage, and inconclusive findings are reported accurately. No success inferred from a scripted impact table.
- **Handoff:** shared report-field draft to Group 3 Oct 9, 2026 and compatible schema freeze with G3-24 Oct 16, 2026; populated template and validator examples Oct 23, 2026; final analysis and casebook to David Nov 30, 2026.

##### G2-28 Evidence Packaging and Reproduction Audit (New Baseline)

- **Owner/reviewer:** Crystal Huang / Arturo M. Gamboa; Yi-wei checks claim traceability. **Start/due:** Nov 16, 2026 / Dec 4, 2026; repair window Dec 7, 2026 to 9. **Dependencies:** frozen dataset/models, G2-14 draft.
- **Goal:** prove that a user can reproduce data, model inference and published results without the developers’ working state.
- **Steps:** create a fresh environment from the published lock; regenerate the full specified 1,000-frame sample twice; run model inference and the official scorer on frozen sample episodes; regenerate report figures; verify full campaign manifests and checkpoint hashes; test restarting one short training job using the production path.
- **Deliverables:** instruction-only audit log, environment and artifact hashes, regenerated sample and metrics comparison, gap/fix ledger, final release checklist.
- **Acceptance:** byte-identical scientific sample payloads on pinned hardware/software; deterministic scoring agrees exactly or within a predeclared numerical tolerance where applicable; reported model training randomness is documented rather than promising cross-hardware bit identity; all links/paths resolve from the release. Preserve full-training evidence even when the reproduction drill reruns a bounded training sample.
- **Handoff:** audited candidate to program release owner Dec 4, 2026; repaired manifests Dec 9, 2026; final package Dec 10, 2026. D-112 permits single-user execution in an independent clean environment.

#### 7. Handoffs, Schedule, and Integration Gates

Each handoff is a versioned read-only artifact with a manifest, schema/specification version, example loading command, acceptance report, compatibility notes, and known limitations. Publication completes the handoff; a smoke-test result the receiving party records is integration evidence for final combined claims, never a completion condition of the publisher's task. This preserves the kickoff’s independent development rule: a team can continue on a stub when an upstream artifact is unavailable, but final telescope results must use the accepted integrated stack.

- **Sep 18, 2026:** Group 1 published scene and Roman specification pilot into Group 2; Group 2 schema, measurement specification and labelled smoke sample to Group 3.
- **Sep 25, 2026:** Group 2 dataset v0.1, final split policy, metric definitions, targets and capacity worksheet available to all groups.
- **Oct 2, 2026:** validated sensor/telemetry sequences, fault observability pilot, and Roman sample to Group 3; observable anomaly requests and findings to Group 1.
- **Oct 9, 2026:** Group 1 fidelity scene accepted for Group 2 production; Group 2 first trained perception checkpoint used in Group 3’s learned closed-loop pilot.
- **Oct 16, 2026:** complete inference/alert interface, sensor presets, paired renderer perception pilot, and fidelity throughput budget accepted for integrated training.
- **Oct 23, 2026:** dataset v0.2 complete; evaluation matrix fixed; first fine-tuned model and mission-report template published; Group 1’s scientific content candidate becomes the identified production input. Accepted rolling training shards have been available since Oct 9, 2026.
- **Nov 6, 2026:** final scene and dataset manifests are reconciled and frozen, including final split manifests and Roman evaluation episodes. All changes since the Oct 23, 2026 scene candidate carry an impact record and any necessary data regeneration; this is the final manifest/custody lock, not first scene delivery.
- **Nov 13, 2026:** all final perception, diagnosis, calibration, and threshold artifacts frozen; Group 3 freezes the exact consuming policies.
- **Nov 16, 2026 to 27:** locked full evaluation, ablations, renderer comparisons, Roman transfer and mission report analysis. Do not tune on these results.
- **Nov 30, 2026:** all result tables and scientific claims frozen. Any required protocol change starts a new explicitly labelled result version.
- **Dec 4, 2026:** data card, quality report, model cards, benchmark documentation and release candidate content complete.
- **Dec 7, 2026 to 9:** clean-environment reproduction, correction of packaging defects, and integrity rechecks. A scientific change requires affected reruns and a new version, not a silent patch.
- **Dec 10, 2026:** final versioned Group 2 package included in the all-groups release.

##### Critical Path and Response to Misses

The critical path is: one working generator and valid schema; sensor and split validity; useful full-resolution data; actual learned checkpoints; inference integration; frozen models/data; independent evaluation; clean release. Parallelize data operations, sensor validation and learning after the shared specification is stable.

If Sep 18, 2026 recovery misses, Crystal publishes the remaining failing commands and owner/date for each on Sep 19, 2026; pause competing generator development and route the team to the canonical path. If the Oct 9, 2026 pilot lacks a trained perception input, use the simplest trainable accepted model to restore the evidence chain and record reduced pilot scope. If Nov 6, 2026 production or Nov 13, 2026 training is forecast to miss, program leadership reallocates approved compute or removes explicitly optional G2-11S/G2-13S work. The final deadline does not justify silently relaxing data integrity, information-access, or safety requirements.

A missed performance goal requires measured diagnosis, a bounded next experiment and an explicit claim limitation. A missing output, fake placeholder metric, leaked test set or nonreproducible run cannot be treated as an acceptable negative research finding.

#### 8. Publication Layout and Evidence Checklist

Develop in personal Git Temu clones using reviewed branches. Execute into unique private scratch attempts or authorized team run directories. Publish versioned source through the existing project process and publish datasets to /data/shared/datasets/jwst_synth_v<version>/; publish model packages in a documented Group 2 model subdirectory and cross-reference the Group 3 checkpoint index. Do not edit Group 1’s frozen weeks 1 to 6 artifacts. Use existing project publication permissions; the paths in this plan are intended project outputs, not claims that files were created on the workstation during plan drafting.

Every accepted task links to:

- Its objective, hypothesis, input hashes, resolved configuration, random seed hierarchy and environment version.
- The reusable package/command and the authoritative notebook source, with a clean-kernel executed review artifact outside source control where project policy requires it.
- Slurm job IDs and terminal states, elapsed compute, valid output counts, failures/retries, checkpoint and resume information.
- Actual predictions and labels, units and metric definitions, acceptance thresholds, measured results and confidence intervals where appropriate.
- Output manifest, data/model cards, license/provenance, consumer compatibility test run by the producer and recorded next decision.

Machine Learning flow tracking is an optional authenticated mirror under the updated kickoff and D-112-era evidence rules. Complete local run artifacts and scheduler evidence remain the basis for technical completion. Lack of an optional tracking mirror does not turn a valid experiment into failure, and a tracking entry does not replace missing data or model outputs.

The renderer nomenclature requires special care. NVIDIA’s current documentation identifies both RTX Real-Time 2.0 and RTX Interactive modes as path-tracing-based. Preserve the kickoff’s rasterized-to-path-traced task identifiers, but name the actual experiment fast-to-reference rendering when no true rasterizer is present in the pinned stack.

## 15. Full Group 3 Plan

### Group 3: Autonomous Inspection Project Plan

#### 1. Group 3 Goals and Deliverables

Deliver a reproducible autonomous inspection system that uses measurements to estimate its situation, chooses what to inspect next, physically flies to that observation, evaluates the resulting evidence, and changes its plan when new information warrants it. The primary study target is the James Webb Space Telescope (JWST); the Nancy Grace Roman Space Telescope provides the second-target transfer test in the core plan. A target adapter must carry geometry, frames, constraints, sensors, and mission parameters so another telescope can be evaluated without rewriting the environment or scoring code.

The inspector is a simulated microsatellite with six degrees of freedom: three positions and three orientations. It must obey translational and rotational dynamics, actuator limits, sensor timing, uncertain estimates, telescope keep-out geometry, illumination restrictions, and finite resources. Inspection ends with a machine-readable report and evidence that an operator can use to plan further observations or assess mission readiness.

The core learned capability is **measurement-conditioned mission adaptation**. A trained model must turn visual evidence and telemetry into a different next viewpoint, dwell time, retreat, or reacquisition action. Learned segmentation displayed over a predetermined flight path does not meet this requirement. A successful script remains an essential reference and demonstration teacher, but it does not constitute the final autonomous result.

The release is a research benchmark and mission rehearsal package with quantified simulation validity. It supports inspection and assessment before a servicing decision. Docking, capture, contact dynamics, telescope reboost execution, and flight qualification require additional mission-specific work and are outside the December inspection release. Conclusions must distinguish simulated performance, transfer across simulated targets, external dataset transfer, and any real sensor evidence. An attractive rendered rollout is not evidence of real-world reliability.

##### What Is Retained and What Is Added

All fourteen original task identifiers and titles are retained verbatim in section 8. Their existing work remains useful. Their windows, explanatory steps, evidence requirements, and interfaces are expanded. New tasks G3-15 through G3-24 fill the missing recovery, mission specification, state estimation, curriculum, learned planning, fault response, second-target evaluation, compute, reporting, and release work.

G3-10S retains its original stretch title for historical traceability. Its optional research extension is a more expensive end-to-end image policy. The learned, sensor-driven closed loop is new and important work under G3-17 and G3-19, central to the mission goals. Please keep it in the core plan even if the more expensive stretch extension is deferred.

#### 2. Current Status and Next Steps

The Aug 31, 2026 report found useful mechanics, fourteen passing scripted/trajectory unit tests, and some checkpoint/resume evidence. It also found that the active Group 3 package lacked a completed formal gate, a shared metrics implementation, published learned checkpoints, and a rasterized-to-path-traced evaluation artifact. The scripted run reached only eight completed episodes of the required hundred before its scheduler limit, and produced no final gate record. Some useful Isaac Lab work was in an audit scratch tree rather than the active package.

The Sep 12, 2026 owner update is the current management status: Group 3 has not updated its task evidence and is working outside a coherent task plan. This plan therefore starts with evidence reconciliation and a concrete recovery sprint. It does not infer that nobody has written code, and it does not assign a completed status to an unverified result.

The attached September decision log records newer Digital Twin publications, including Roman assets and calibrated flight stages. Group 1 is current through weeks 1 to 6 according to the owner. Please build on the latest published, verified interfaces so Group 3 can reuse the assets already available. Referenced workstation paths are inputs to verify when execution begins; this planning revision has not inspected the live workstation.

By Sep 18, 2026, please identify one deliverable, a next-result date, and an evidence path for each person in Group 3. Please map useful existing code to the tasks it supports and label other exploration as optional. Retain earlier failures as learning evidence, and use executed results to show task completion.

Decision D-112 in the attached decisions log allows reports and reproduction checks to be completed without repeated execution or review by multiple people. The reviewers named below provide technical feedback; task completion is determined by the artifact checks. Those technical review assignments do not reinstate reciprocal cross-group audits. Please add your review, acceptance, and support needs in the Group 3 review section. Optional MLflow tracking also cannot invalidate otherwise complete local run evidence.

#### 3. Team Responsibilities and Working Rhythm

- **David W. Trott** owns delivery, experiment design, statistics, the failure report, and Group 3 contributions to the paper. He resolves priority conflicts and maintains the critical path.
- **Jonathan Cirone** owns the scripted reference, safety controller, operations constraints, and the controller-to-actuator boundary. He maintains the credibility gate.
- **Haibin Zhang** owns motion, coordinate frames, independent dynamics comparisons, trajectory metrics, and the resource accounting analysis.
- **Gwen Sarapata** owns behavior cloning, the observation-to-belief adapter, learned adaptive inspection, and exported mission rollouts.
- **Christian Coffrant** owns Isaac Lab training, Proximal Policy Optimization, reward and curriculum experiments, training operations, and resource profiling.
- **Justin Wei** owns paired evaluation, observation timing evidence, evaluation manifests, condition matrices, and raw result exports.

Each owner posts a short task record every working Tuesday and Friday: completed artifact, current metric, next artifact/date, dependency, and blocker. David checks the record against the task cards. A blocked owner switches to the named support activity: analytic tests, frozen-schema adapters, demonstration processing, failure analysis, or documentation. A prototype may run on bounding geometry or schema-valid fixtures while its producer works, but final mission acceptance uses the converged assets and trained perception package.

On Sep 14, 2026 to 18, the group holds a fifteen-minute daily recovery check. From Sep 21, 2026 onward, keep one integration review and one scientific results review each week. Demonstrate a causal observation-to-action change at integration reviews, and inspect learning curves or paired results at scientific reviews. Logs record findings rather than meeting attendance.

#### 4. The System to Build, Explained for Data Scientists

##### 4.1 The Observation, Belief, Decision, and Control Layers

An observation is what the spacecraft could measure at a particular time. A belief is its current estimate plus uncertainty, assembled from those imperfect measurements. A mission policy chooses the next useful inspection action from that belief. A controller converts the chosen action into forces and torques the vehicle can execute.

1. **Observe.** Read camera frames, range measurements, inertial measurements, attitude estimates, and available spacecraft health telemetry. Each record has acquisition time, delivery time, unit, frame, validity, uncertainty, and provenance. Cooperative telescope telemetry is included only in scenarios that explicitly provide it.
2. **Estimate.** Fuse visual relative pose and range with an inertial motion estimate. Maintain a surface inspection map containing observed areas, damage hypotheses, uncertainty, age of evidence, and the next useful viewing directions. Missing channels remain missing.
3. **Choose.** A learned policy chooses a reachable next viewpoint, sensor pointing, dwell, revisit, or retreat. It consumes estimated state, uncertainty, available telemetry, evidence history, and the remaining resource budget.
4. **Constrain and execute.** A deterministic safety layer checks the requested maneuver against geometry, braking distance, uncertainty margin, pointing restrictions, actuator capability, and fuel reserve. A low-level controller tracks the accepted maneuver using estimated state. Every alteration or rejection of a learned action is logged.
5. **Assess.** Record whether the new measurement confirmed, contradicted, or failed to resolve a hypothesis. Update the belief and generate an evidence-linked operator report.

The safety layer is part of the deployed architecture, but its intervention rate must be reported. A policy that proposes unsafe actions at every step while the controller continually rescues it has not learned successful inspection.

##### 4.2 Model Choices and Why They Are Here

- **Perception models, supplied by Group 2:** trained component segmentation, relative pose, visual damage detection, and a temporal anomaly model for supported telemetry. Group 3 integrates their outputs and evaluates their consequences for flight. It does not silently substitute true masks, true damage locations, or perfect poses.
- **State estimator, built by Group 3:** begin with an error-state extended Kalman filter. This is a recursive model that predicts motion and corrects the prediction using noisy measurements while tracking covariance, a numerical description of uncertainty. A recurrent learned residual or learned observation encoder may be added only if its value is measured against the filter baseline.
- **Behavior cloning:** supervised learning from accepted expert demonstrations. The inputs are the same deployable observations or beliefs the learner will receive; the target is the teacher’s next action. Training loss is diagnostic; held-out mission performance decides whether it works.
- **Dataset Aggregation:** when the cloned policy drifts into states missing from its original demonstrations, run the learner behind the safety controller, ask the expert what should be done in those states, add those examples, and retrain. This addresses the distribution shift created by the learner’s own actions. The method is grounded in the [original Dataset Aggregation study](https://proceedings.mlr.press/v15/ross11a.html).
- **Proximal Policy Optimization:** reinforcement learning that repeatedly collects rollouts and updates the policy using a clipped objective. First reproduce the retained state-observation task; then use it to improve the learned next-view policy. Compare a cloned warm start with random initialization at matched environment steps and compute. The algorithm choice follows the [original Proximal Policy Optimization paper](https://arxiv.org/abs/1707.06347), while architecture and budgets are project design decisions.
- **Optional richer image policy:** compare a compact recurrent image encoder against the feature-based policy only after the core learned closed loop works and rendering throughput is measured. A large language model or a foundation-model adapter is not a prerequisite for flight control or publication.

The deployable actor is the model selecting actions during evaluation. The training critic estimates the value of actions while learning. Ground-truth simulator state may supervise labels, a privileged teacher, or an explicitly documented training critic. Those channels must be absent from the deployed actor and its estimator. Report a separate oracle track when testing perfect information.

##### 4.3 Physics and Demonstration Code Need Different Validity Labels

The source Pilot example is useful for learning the software. Its accelerated time, bouncing collisions, idealized inertial outputs, and illustrative radiation or impact events are not the research configuration. The research runner must use a physical simulation clock with no arbitrary time warp, terminate and score contact, calibrate measurements, and disclose environmental model validity. Faster-than-wall-clock simulation is desirable; changing the physical passage of time inside force, sensor, exposure, and controller equations is a different operation.

JWST proximity motion must be tied to a suitable Sun-Earth second Lagrange point (L2) reference trajectory, consistent with [NASA’s description of Webb’s orbit](https://science.nasa.gov/mission/webb/orbit/). The old Clohessy-Wiltshire formulation is a useful circular-orbit teaching approximation. Agreement between PhysX and fourth-order Runge-Kutta integration of those same equations verifies numerical implementation, not suitability for JWST’s environment.

G3-05 therefore adds a double-precision, ephemeris-driven Sun-Earth-Moon reference calculation, appropriate differential gravitational acceleration, and a solar radiation pressure sensitivity study. Compare the fast local environment to that independent reference over the declared separation, duration, and epoch envelope. A validated local linearization may be used for fast training; its error envelope and omitted forces must be published. Treat uncalibrated mass, inertia, reflectivity, thrust, thermal, and radiation values as scenario assumptions with ranges, not measured telescope or microsatellite truth.

Use a local origin for the rendered and rigid-body scene so small relative motion is not lost in astronomical coordinate magnitudes. Pin the reference frame, reference center, quaternion convention, epoch, and time scale at every interface. Transform position and velocity correctly when frames rotate; a velocity transform needs the frame-rate terms. The implementation reference is the Jet Propulsion Laboratory SPICE toolkit, named for Spacecraft, Planet, Instrument, C-matrix, and Events, particularly its [reference-frame documentation](https://naif.jpl.nasa.gov/pub/naif/toolkit_docs/C/req/frames.html), with time conversion governed by the [SPICE time documentation](https://naif.jpl.nasa.gov/pub/naif/toolkit_docs/C/req/time.html).

#### 5. Mission, Measurement, and Acceptance Specification

##### 5.1 Proposed Research Mission Envelope

The values below are **proposed research settings**, not flight-certified limits. David, Jonathan, Haibin, and the Group 1 and Group 2 specification owners work together to align them in the September development pilot and freeze the chosen configuration on Sep 25, 2026. Every limit must carry its source or assumption, unit, scope, and uncertainty. Mission conditions are selected for observability and physical feasibility, not to make a trained policy pass.

- Start outside the target’s authored keep-out volume; approach through an allowed corridor; acquire relative navigation; survey reachable mirror, shield, structure, and bus regions; select uncertain or suspect regions for closer inspection; retreat to a declared safe terminal condition.
- Use an initial thirty-minute nominal mission horizon and a fifteen- to sixty-minute duration sensitivity range. Freeze the scored horizon before confirmatory experiments. Count all phases, failed approaches, aborts, and timeouts in mission outcomes.
- Propose survey stand-off of 10 to 30 metres from the relevant target surface, a 5-metre minimum geometric clearance plus estimation and stopping margins, and a 0.1-metre-per-second relative speed ceiling in the inspection region. Actual defaults depend on the inspector dimensions, force capability, target zones, field of view, and smallest resolvable defect.
- Propose a 1-metre-per-second mission delta-v allocation with 20 percent reserved for retreat. Delta-v is accumulated change in velocity due to propulsion, not the absolute velocity change between start and finish. Derive propellant use from the selected thruster model and specific impulse. Publish the selected vehicle mass, inertia, thrust, minimum impulse, torque capability, and uncertainty distributions.
- Propose physics integration at 100 hertz, control at 10 hertz, inertial measurements at 100 hertz, range at 10 hertz, attitude updates at 1 hertz, and visual survey updates at 0.2 hertz with timestamped additional close-up requests. A hertz is one update per second. Pilot tests must show this visual cadence is adequate for the allowed motion and observability. If it is inadequate, raise it and include the render cost before the freeze.
- Separate onboard compute delay from Earth communication delay. Onboard inspection cannot wait for a ground command at each control step. Derive ground link light time from the epoch distance; model command acknowledgement, buffering, and outages separately. A telemetry or communication fault cannot reveal its hidden injection label to the actor.
- Encode telescope attitude, sun avoidance, thermal pointing, occlusion, sensitive surfaces, and thruster plume exclusion in the target specification. A complete 360-degree photographic tour is not assumed possible or desirable. Score against the predeclared inspectable surface set and also report the inaccessible area.

##### 5.2 What We Measure, with What, and When

Every sample carries episode_id, target_id, sensor_id, t_acquired_s, t_received_s, frame_id, units, validity, and a sensor/configuration digest. t_received_s must be no later than the action time when the actor first uses that measurement. The episode epoch also carries Coordinated Universal Time and the ephemeris time scale needed by the propagator.

- **Relative position and attitude:** camera-based pose with range support, fused with inertial prediction; score translation error in metres, rotation error in degrees, uncertainty calibration, track loss, and reacquisition time at each delivered update. Truth is an offline scorer input.
- **Inspector acceleration and angular rate:** a calibrated inertial measurement unit with bias, noise, saturation, and misalignment. Acceleration output is specific force in the sensor frame; an ideal free-falling accelerometer does not directly output gravitational acceleration. Preserve actuator command and realized force separately for fault diagnosis.
- **Visible structure and damage:** RGB means red, green, and blue image channels. Store RGB images, exposure, camera calibration, learned masks/pose/damage confidence, and the surface projection of each observation. Depth or lidar, meaning light detection and ranging, is available only when the scenario includes a physical sensing model and range/intensity limits. Renderer depth is a label in the truth store unless an explicit sensor converts it to a measurement.
- **Spacecraft health:** sample supported bus voltage, current, battery charge, component temperature, thruster command/response, and fuel estimate at their modeled sensor cadence. Group 2 supplies temporal anomaly scores and uncertainty. Score event detection and decision consequences, including false retreats and wasted revisits.
- **Environment:** sun direction comes from the physical scenario and becomes actor input only through a declared onboard estimate or known ephemeris. Radiation counts or dose estimates require a declared detector response and a documented environmental model. An illustrative Poisson counter is tagged as an injection test and cannot support a radiation-risk finding.
- **Telescope telemetry:** use a separate cooperative channel with a clear availability mask, clock, delay, and units. An uncooperative target has no magically accessible internal temperature, health, or fault state. Report cooperative and uncooperative results separately.
- **Flight and resource safety:** record signed clearance, relative speed, stopping margin, attitude restrictions, plume intersections, fuel reserve, controller interventions, contact, and termination cause at every physics/control step, with full-rate safety records retained even if images are sparse.

The exact schema must distinguish measurement, estimate, known_prior, and truth_label. An automated firewall test removes or perturbs truth-only channels and proves that the actor’s action is unchanged when all allowed observations are held fixed.

##### 5.3 Definitions and Proposed Targets

The historical floors below remain minimum engineering gates. New model-quality targets are provisional through Sep 25, 2026; later feasibility tuning uses development data, never the locked test set. A failed target is reported as failed with its effect on mission claims. A measured negative result may be published, but it does not satisfy a promised successful autonomy outcome.

- **Scripted credibility:** at least 100 complete multi-seed episodes on the current scene; zero observed contact or keep-out entries; zero relative speed violations; 100 percent correct abort behavior on injected triggers; stand-off mean absolute error no more than 5 percent of commanded stand-off during the declared hold/survey intervals. Approach and retreat errors are reported separately rather than discarded.
- **Learned coverage floor:** at least 90 percent of matched scripted useful coverage, with at least five independent training seeds, held-out episode seeds, zero observed keep-out/contact entries, and 100 percent correct abort response. Evaluate behavior cloning, the state-observation policy, and the required learned sensor-conditioned policy. Do not report only the best seed.
- **Useful coverage:** area-weighted coverage of the frozen inspectable surface set, requiring line of sight, sufficient projected defect size, acceptable incidence angle, exposure/blur quality, and minimum dwell. Repeated frames of the same area cannot increase coverage indefinitely. Report geometric coverage, image-qualified coverage, and correctly interpreted damage coverage separately.
- **Learned benefit target:** at least 10 percent relative improvement over the matched scripted policy in **confirmed actionable anomaly events per fixed thirty-minute mission with a 1-metre-per-second total delta-v budget and 20 percent retreat reserve**, with the paired 95 percent confidence interval for the difference above zero. Score this primary endpoint on anomaly-present scenarios with identical eligible event sets, sensors, controller, and budgets. Report the absolute event counts and baseline denominator; a zero-baseline case uses an absolute difference rather than an undefined percentage. Correctly resolved events per actual expended delta-v is a secondary efficiency measure, with both numerator and denominator shown. The historical coverage and safety floors still apply.
- **Damage interpretation:** proposed lower 95 percent confidence bound for event recall at least 0.90 on declared resolvable damage cases, per-class F1 score at least 0.70, and upper 95 percent confidence bound for false alerts at most 0.10 per healthy mission-hour. F1 is the harmonic mean of precision and recall. Score individual defect events after a frozen duplicate-merging rule, not each frame as an independent defect. Report performance by class, size, contrast, and target component, plus the actual independent event count and healthy exposure duration. Insufficient exposure to establish the bound remains unproven.
- **Confidence:** proposed expected calibration error no more than 0.05 for reported anomaly probabilities, with a reliability plot, binning rule, and sample counts. Expected calibration error measures how closely predicted confidence matches empirical correctness. Unknown and unresolved cases must be visible in the report.
- **Pose and estimation:** provisional 95th-percentile translation error no more than 0.20 metres and rotation error no more than 2 degrees within the nominal survey envelope; monitor covariance consistency and missing-data behavior. Tighten or revise these values from the actual pointing and clearance error budget on Sep 25, 2026.
- **Dynamics implementation:** provisional 95th-percentile fast-versus-reference position discrepancy at most 0.10 metres and velocity discrepancy at most 0.001 metres per second over a thirty-minute mission within the declared envelope. A stricter sub-budget for integration error must be shown by step-halving convergence. Numerical agreement is separated from force-model uncertainty.
- **Responsiveness:** a valid emergency trigger reaches the safety controller within the next 0.1-second control tick plus declared sensor delivery delay. Successful retreat means reaching the safe terminal set without a constraint violation and within the reserved fuel. Invalid/stale data may require a hold, not an automatic blind approach.
- **Evaluation:** at least 100 episodes per scored policy and condition, identical initial scenario seeds across render conditions, at least five training seeds for learned policies, 95 percent confidence intervals using at least 1,000 bootstrap resamples, and paired differences computed at the mission level. Section 7 specifies the seed hierarchy and compute decision.

The hundred-episode floor alone does not establish the event-recall and false-alert confidence targets. Budget a separate healthy-exposure panel and enough positive events per asserted class/condition. With zero false alerts, a one-sided 95 percent Poisson upper bound requires approximately thirty healthy mission-hours to establish a rate below 0.10 per hour, under the stated rate-model assumptions. Mixed anomaly/healthy missions cannot contribute their entire duration to a healthy denominator. Publish positive counts, healthy exposure, clustering assumptions, and the chosen confidence procedure; increase exposure when the bounds require it.

Zero observed failures over a finite test campaign does not establish zero flight risk. Alongside the count and denominator, report a binomial confidence bound when its assumptions hold; for example, zero failures in 100 independent episodes leaves an approximate 95 percent upper bound of 3 percent. Repeated frames or correlated replicas cannot inflate that episode denominator.

#### 6. Training Curriculum and Data Plan

##### 6.1 Curriculum Stages

The curriculum increases difficulty when a validation condition is met, not when a calendar week ends. Retain a fixed easy-case validation set so progress on hard cases cannot hide regression.

1. **C0, verified stabilization, Sep 21, 2026 to Oct 2, 2026:** start in safe geometry with accurate but timestamped estimated-state fixtures, bounded velocity, and simple lighting. Learn stop, hold, attitude alignment, and retreat. Require the scripted gate and a stable cloned hold before expanding.
2. **C1, complete nominal survey, Sep 28, 2026 to Oct 9, 2026:** add target surfaces, occlusion, coverage memory, and sensor-derived relative pose. Train complete approach-survey-retreat episodes. Demonstrate the first learned sensor-to-action change by Oct 9, 2026.
3. **C2, anomaly-directed inspection, Oct 5, 2026 to 16:** randomize defect location, size, visibility, and normal confounders; add calibrated visual uncertainty and timestamped health signals. Learn when a revisit is useful and when a damage hypothesis is unsupported.
4. **C3, imperfect operation, Oct 12, 2026 to 30:** introduce sensor outages, glare, bias, latency, thrust uncertainty, partial actuator failure, and fuel reserve. Progress from isolated faults to the selected plausible combinations. Test the fallback controller after each addition.
5. **C4, robust JWST policy, Oct 26, 2026 to Nov 13, 2026:** train the selected configuration across the predeclared JWST development distributions and five seeds. Use the final Nov 6, 2026 scene/dataset release to check compatibility and finish training. Select checkpoints on validation data only.
6. **C5, locked transfer and evaluation, Nov 16, 2026 to 27:** run the frozen policies on held-out JWST scenarios and Roman target cases. The zero-shot Roman track receives no Roman training examples or threshold tuning; an optional adaptation track reports its separate budget and split.

##### 6.2 Demonstrations and Training Examples

Use G3-18 to begin with at least 1,000 unique expert missions and expand toward 5,000 if validation coverage and rare-state representation require it. These are proposed counts for the data plan, not substitutes for a quality bar. At minimum, include nominal surveys, uncertain/ambiguous views, safe anomaly close-ups, sensor-loss recovery, and required aborts. Store failed and unsafe teacher rollouts for diagnostics, but exclude them from positive action labels unless explicitly training an avoidance or failure model.

Store the acquired measurement, delivered observation, estimated belief, teacher action, executed action, safety override, reward components, end state, and termination reason. A scenario manifest connects each mission to its scene, sensor, actuator, epoch, defect, and randomization parameters. Training targets must be computable from the intended policy’s allowed information, except for explicitly declared oracle-teacher supervision whose deployment consequences are then tested.

Split by mission scenario family, physical defect instance, trajectory/epoch block, and target. A train/test split made by adjacent video frames leaks near-identical observations. Group 2 owns the cross-program split registry; Group 3 stores the registry digest in every rollout and checkpoint. Models, normalization statistics, confidence calibration, thresholds, and hyperparameter selection must use training or validation partitions only.

##### 6.3 Reward Design and Learning Evidence

Log individual reward terms: newly qualified surface coverage, correctly resolved damage, information gain, time, fuel, pointing quality, unsafe proposal, intervention, and terminal outcome. An information-gain reward measures reduced uncertainty, not merely increased model confidence. False confident damage, endlessly revisiting the same surface, early termination that avoids penalties, and oscillation to collect coverage rewards each need a counterexample test.

Use damage ground truth to score training reward only through a protected training/scorer boundary. The actor sees the model’s belief, not the hidden reward labels. Keep success metrics independently implemented or cross-validated against the reward function so a reward bug cannot certify its own outcome.

At each checkpoint report environment transitions, unique episodes, optimizer updates, demonstration count, seed, elapsed graphics processing unit hours, model parameters, inference memory, and validation performance. Stop or redesign a run when predeclared validation learning curves plateau, collapse, or reveal reward exploitation. A long run without new learning is not evidence that the correct model has been trained sufficiently.

#### 7. Evaluation and Compute Execution

##### 7.1 Core Comparison Tracks

Evaluate the following at matched initial conditions and budgets: the scripted safety reference; behavior cloning; the retained state-observation Proximal Policy Optimization policy; and the learned sensor-conditioned adaptive mission policy. If the state policy consumes truth, label it as an oracle reference. If it consumes estimated state, label it accordingly and retain an oracle ablation. The optional mid-tier controller and end-to-end vision policy join only when their evidence and compute fit.

The core ablations are: learned planner versus fixed survey; visual information removed; supported telemetry removed; uncertainty removed; behavior cloning alone versus reinforcement learning refinement; nominal-only versus physical randomization training; estimated state versus oracle state; and safety intervention accounting. Run each ablation with a predeclared budget and multiple training seeds where retraining is required. A diagnostic unsafe-policy run remains in simulation, terminates on the first violation, and cannot be presented as an accepted operational policy.

The historical rasterized-to-path-traced (R2P) task name is retained, but the paper must name the renderer modes actually used. Current NVIDIA documentation describes both RTX Real-Time 2.0 and RTX Interactive modes as based on path tracing. Verify the modes exposed by the pinned project version and their settings; a mode-to-mode fidelity comparison must not be mislabeled as rasterization versus path tracing merely because the old task used that name. See [NVIDIA’s RTX renderer documentation](https://docs.omniverse.nvidia.com/materials-and-rendering/latest/rtx-renderer.html).

For the paired renderer evaluation, distinguish two experiments:

- **Fixed-trajectory perception replay** renders the exact same poses under each condition to measure visual/perception sensitivity. It does not establish closed-loop flight behavior.
- **Closed-loop paired missions** start from the same scene state and exogenous scenario random streams, then let each renderer feed the actual observation pipeline and policy. Once images change actions, trajectories may diverge. Store the point of divergence, inputs, belief, actions, and metrics. Do not force later trajectories to match and then call the result closed loop.

A state-only oracle policy should have no causal renderer-induced gap when other inputs and timing are identical. Use it as a null control to detect accidental coupling. A gap caused by inference or render latency must be explicitly assigned to the timing condition; offline path tracing can be slower than real time without implying the spacecraft physically waits for the workstation to render.

Freeze an evaluation registry by Oct 23, 2026: primary endpoints, policy families, checkpoint selection rule, target tracks, condition cells, minimum episodes, training-seed aggregation, bootstrap unit, fault families, eligible surfaces, random streams, and exclusions. The minimum is **100 distinct held-out mission episodes per policy variant per condition**, balanced as 20 episodes for each of five independently trained seeds for a learned variant. This explicitly clarifies the kickoff’s ambiguous policy unit. Pair scenario IDs across render conditions and matched policy comparisons; retain training-seed identity and compute a hierarchical mission/seed interval. One hundred episodes per individual checkpoint is an optional precision extension if the measured budget supports it. Do not multiply the apparent sample count by video frames or reuse a scenario under five checkpoints as five independent physical scenarios. Five training seeds still provide limited precision on between-training variability, which must be reported.

The core confirmatory cells are JWST nominal, JWST combined stress, Roman zero-shot nominal, and Roman zero-shot stress. Freeze the composition and physical bounds of the combined stress condition from the pilot. Wider factor sweeps remain separately labeled exploratory work unless their budget was reserved. A narrower renderer verification panel for the image-independent scripted/oracle-state controls may be preregistered, while the full primary paired matrix retains the actual perception-driven variants; report the distinction explicitly. Fixed-trajectory perception replay can cover a larger visual grid without presenting it as full closed-loop evaluation. Final test data remains closed until the Nov 16, 2026 run. A post-freeze repair requires a new version, disclosure, and rerun of the affected registered cells.

##### 7.2 Two GPUs Are Capacity to Schedule, Not Unlimited Simultaneous Training

Arthur verifies the actual device configuration on Sep 14, 2026. The supplied guides conflict on whether Multi-Instance GPU partitioning is available and active, and the current documentation reserves the second physical card for administrative work except granted windows. Capture scheduler mode, visible devices, renderer capability, per-job memory, current reservations, and actual grant windows. Two physical graphics processing units (GPUs) cannot be budgeted as continuously available until that capacity is assigned.

G3-22 measures separate rates for physics-only environment steps, observation rendering, estimator/perception inference, learner updates, trajectory storage, and path-traced episodes. Use one valid-output baseline before vectorizing environments, increasing batch size, or adding workers. Each worker owns distinct episode/seed/configuration ranges and output roots. No two jobs write the same checkpoint or repeat the same seed range unknowingly.

The Oct 23, 2026 forecast must include:

evaluation GPU hours = sum over registered cells(checkpoints × episodes per checkpoint × requested frames per episode × measured seconds per frame + simulation/inference seconds) / 3600,

with paired conditions and all five training seeds counted according to the actual registry allocation. For scale, four policy variants × four condition cells × 100 episodes × 360 visual observations would require 576,000 images in the higher-cost renderer alone for thirty-minute missions at 0.2 hertz, before extra close-ups. This is an estimate to measure, not a promised affordable workload. Add initialization, writes, uncertainty, and a 20 percent recovery reserve. Report frames actually requested by the closed-loop policy, because repeated anomaly close-ups can increase the cost. Training uses its own measured transition-rate and convergence forecast.

Plan the lanes as follows: Sep 14, 2026 to Oct 2, 2026 for recovery and pilots; Oct 5, 2026 to Nov 13, 2026 for checkpointed learning and deliberate ablations; Nov 16, 2026 to 27 for priority confirmatory evaluation; Nov 30, 2026 for analysis; Dec 7, 2026 to 9 for reproduction and bounded reruns. Group 1 and Group 2 supply the Oct 23, 2026 content candidate used for full generation, with formal compatible scene/data manifest freeze Nov 6, 2026. A scene change that affects generated data must trigger the corresponding regeneration and a new manifest; a November scene must not silently invalidate the dataset. Generation and training windows are coordinated with Group 2. Evaluation takes priority over optional cinematic work.

Every long job has a unique run root, periodic checkpoint, heartbeat, resumed optimizer and random-state test, failure diagnosis, and terminal scheduler record. Monitoring owners are Christian for training and Justin for evaluation; Jonathan and Gwen are the respective backups. Nov 23, 2026 to 27 requires named unattended-run checks and an explicit Thanksgiving coverage rota. If the measured campaign does not fit, David and Arthur settle compute windows and the remaining exploratory matrix before Oct 23, 2026. Please discuss and document any proposed changes to planned episode counts, image resolution, or safety evidence before changing the plan.

#### 8. Original Tasks, Preserved and Expanded

Each card identifies a lead, support, technical reviewer, dates, dependencies, goal, method, deliverables, completion test, and dated handoff. All dates are in 2026. Technical task reviewers are advisory under D-112; artifact evidence closes the task. Please use your review entry to share feedback, acceptance, and any help you need. Task windows include verification and handoff, not just code completion.

##### G3-01 Isaac Lab Task Port and Throughput (Baseline)

- **Owner:** Christian Coffrant. **Support:** Gwen Sarapata. **Reviewer:** Justin Wei.
- **Revised window:** Sep 14, 2026 to 25; preliminary usable port Sep 18, 2026. **Dependencies:** G3-15 code reconciliation, G3-16 specification, Arthur’s Sep 14, 2026 device verification.
- **Goal:** turn the existing free-flyer work into an actual registered, trainable Isaac Lab task in the active published source package.
- **Work:** identify which audited code executes actual PhysX versus a numerical stub; retain both with explicit names. Implement deterministic reset, action scaling, measurement delivery, reward, termination, and truncation. Register the task and configuration. Disable arbitrary Pilot time warp in research mode. Run headless through Slurm, save a learner checkpoint, interrupt at a controlled point, resume, and prove that optimizer, normalization, random state, and episode assignment were restored. Measure 1, 8, and the highest feasible vectorized environment count without changing task physics or output requirements.
- **Deliverables:** active task module, environment/schema documentation, smoke checkpoint, restart evidence, throughput/resource report, and source/environment digests. The report separates startup, warm-up, environment steps, observation frames, and learner updates.
- **Completion:** a fresh documented launch trains the inspection task, not just Cartpole; all declared state/action units and reset/terminal cases pass; a resumed run completes without duplicated output; measured rates and peak memory size G3-07. Full local evidence is sufficient if MLflow is unavailable.
- **Handoff:** usable task and config to Jonathan, Haibin, and Gwen by Sep 18, 2026; validated training and resume package to G3-07/G3-22 and David by Sep 25, 2026.

##### G3-02 Scripted Mission Baseline and Credibility Gate (Baseline)

- **Owner:** Jonathan Cirone. **Support:** Haibin Zhang. **Reviewer:** David W. Trott.
- **Revised window:** Sep 14, 2026 to 25; maintenance through Nov 13, 2026. **Dependencies:** G3-01, G3-03, G3-16, current published scene/zone specification.
- **Goal:** prove that the environment can execute a complete physically feasible inspection safely before interpreting learned-policy performance.
- **Work:** preserve the existing mission phases and tests. Repair the timed-out gate runner with per-episode checkpoints and a batch allocation sized from measured duration. Implement approach, hold, survey, evidence-driven scripted close-up reference, and retreat. Use surface-based clearance and braking margins rather than an arbitrary target center radius. Add collision, near-miss, fuel reserve, stale-navigation, and actuator-loss cases. The scripted reference receives the same noisy observations as the learned policy in fair comparisons; a separate oracle teacher is clearly labeled.
- **Deliverables:** controller configuration, scenario/trigger manifest, at least 100 completed episode records, final gate machine-readable report, summary plots, and failed-case evidence.
- **Completion:** all historical scripted gate bars in section 5.3 pass, including zero contact/keep-out/speed violations. The Sep 25, 2026 result is the recovered gate on its recorded current scene/configuration and provisional dynamics; it establishes no L2 physical-validity claim. After the Oct 2, 2026 validated dynamics, operations constraints, inspector, and sensor interfaces are adopted, rerun the full hundred-episode gate before the Oct 9, 2026 learned integration milestone. A timeout or missing final gate record fails. Re-run the gate after each subsequent scene, dynamics, sensor, or actuator upgrade, within five working days of adoption, with the final-scene regression completed by Nov 13, 2026. Each gate records all adopted interface versions.
- **Handoff:** first recovered controller and partial measurements to Gwen by Sep 18, 2026; recovered configuration gate and explicitly provisional demonstration teacher to G3-18/G3-06 by Sep 25, 2026; physically validated current-configuration gate after Oct 2, 2026 and before Oct 9, 2026. Provisional demonstrations carry their dynamics version and must be regenerated or qualified against the validated environment before supporting physical-validity claims. No learned headline claim precedes the applicable current-scene gate.

##### G3-03 Trajectory Analytics and Coverage Metrics (Baseline)

- **Owner:** Haibin Zhang. **Support:** Justin Wei. **Reviewer:** Jonathan Cirone.
- **Revised window:** Sep 14, 2026 to 25; maintained through Nov 30, 2026. **Dependencies:** G3-16 mission surfaces, existing fourteen tests, G3-02 rollout format.
- **Goal:** make “the inspector completed its job” a precise, shared calculation.
- **Work:** define surface-weighted geometric, image-qualified, and correctly interpreted coverage; visibility, incidence, projected resolution, dwell, revisit, stand-off, clearance, relative-speed, path length, and delta-v metrics. Add analytic fixtures for full visibility, half occlusion, repeated views, glare-disqualified views, timeouts, and changing targets. Use the same versioned metric definitions in training diagnostics and evaluation while independently checking key calculations against simple known cases. Report mission phases and inaccessible surface denominator explicitly.
- **Deliverables:** importable metrics package, schema, metric dictionary with units/denominators, fixtures and validation report, and an executed trajectory analysis notebook/source with linked run evidence.
- **Completion:** known-geometry coverage cases agree with expected area within a proposed 1 percent discretization tolerance; fuel/clearance/speed checks resolve injected violations; repeated observations cannot manufacture extra unique coverage; G3-02 and G3-08 produce the same metrics for the same rollout.
- **Handoff:** draft metric specification to Group 2’s Crystal Huang and Yi-wei Liu on Sep 18, 2026; frozen v1 to all Group 3 owners and Group 2 by Sep 25, 2026. Changes thereafter require versioned recomputation of affected results.

##### G3-04 Operations Constraints Module (Baseline)

- **Owner:** Jonathan Cirone. **Support:** Christian Coffrant. **Reviewer:** Haibin Zhang.
- **Revised window:** Sep 21, 2026 to Oct 2, 2026; stress evidence through Oct 23, 2026. **Dependencies:** G3-01, G3-16, Group 1 inspector mass/thruster/zone parameters, Group 2 timing presets.
- **Goal:** make every policy operate a finite, imperfect spacecraft instead of an unconstrained force generator.
- **Work:** map commanded wrench, meaning force and torque, to feasible individual thruster commands using the mounted actuator geometry. Add saturation, minimum impulse, actuation delay, dead bands, fuel depletion, and configurable failures. Separate reaction-wheel torque, if modeled, from translational thrusters and include momentum limits. Model ground communication independently from onboard sensing and compute. Enforce plume exclusion, target sun/thermal pointing rules, braking clearance, and reserve-fuel retreat. Add one constraint at a time and keep before/after metrics.
- **Deliverables:** actuator/resource/timing module, vehicle parameter card, constraint configuration, analytic single-burn and paired-thruster tests, control intervention log, and gate regressions.
- **Completion:** integrated impulse and delta-v agree with analytic constant-mass cases within a proposed 1 percent; variable-mass cases use the declared propulsion model; no command exceeds actuator limits; observation delay never reveals future samples; the scripted credibility gate remains green within the feasible envelope. Infeasible mission configurations fail preflight with a reason.
- **Handoff:** prototype actuator/latency interface to G3-06/G3-07 on Sep 25, 2026; validated module to all policy owners and Group 2 temporal-fault owners by Oct 2, 2026; stress condition report to Justin by Oct 23, 2026.

##### G3-05 Relative Dynamics in the Ephemeris Frame (Baseline)

- **Owner:** Haibin Zhang. **Support:** Jonathan Cirone; Michal Maciejewski as Group 1 interface contact. **Reviewer:** David W. Trott, with an orbital-dynamics specialist role unassigned if specialist review is needed.
- **Revised window:** Sep 14, 2026 to Oct 2, 2026; final-scene regression Nov 9, 2026 to 13. **Dependencies:** G3-16, ephemeris source manifest, published Group 1 mission frames/flight-stage interfaces.
- **Goal:** retain the relative-dynamics task while correcting the old assumption that circular-orbit Clohessy-Wiltshire motion automatically models JWST L2 operations.
- **Work:** verify the actual epoch, trajectory coverage, origin, time scale, frame orientation, and interpolation of supplied ephemerides. Implement an independent double-precision reference for local relative motion from suitable Sun, Earth, and Moon gravitational contributions; include differential solar radiation pressure or document its bounded sensitivity. Compare local linearized and full-reference dynamics over the separation/duration grid. Use calibrated body/sensor frames and declared inertias. Separate frame-adapter, numerical-integration, ephemeris-interpolation, and omitted-force errors. Keep the old circular-orbit formulation as a labeled teaching/ablation mode.
- **Deliverables:** reference propagator, fast-environment adapter, frame/time guide, force-model inventory, convergence and sensitivity notebook, validity envelope, and regression fixtures.
- **Completion:** section 5.3 discrepancy targets pass within the declared envelope; out-of-envelope use is rejected or explicitly scored separately; frame round trips, force/torque signs, free drift, and known burns pass; a second integrator of identical approximate equations is not the sole validity evidence. All approximation parameters and uncertainties are published.
- **Handoff:** frame/time proposal to Michal and Group 2 by Sep 18, 2026; validated adapter and error budget to Christian/Gwen/Justin by Oct 2, 2026; final compatibility record Nov 13, 2026.

##### G3-06 Behavior Cloning Baseline (Baseline)

- **Owner:** Gwen Sarapata. **Support:** Haibin Zhang. **Reviewer:** Christian Coffrant.
- **Revised window:** Sep 28, 2026 to Oct 16, 2026; final compatible checkpoints by Nov 13, 2026. **Dependencies:** gate-green G3-02, demonstration dataset G3-18, observation specification G3-17.
- **Goal:** train the first learned policy from good demonstrations and establish where imitation succeeds or compounds errors.
- **Work:** train a compact multilayer perceptron on estimated-state features first, then a recurrent belief-based next-view policy using the same deployed observation boundary. Normalize from training data only. Compare action prediction loss with actual mission outcomes. Stratify by mission phase so easy holding samples do not dominate. Include recovery actions and rare abort examples. Run a Dataset Aggregation iteration if the learner repeatedly leaves the demonstration distribution; log the number of new expert labels and their provenance.
- **Deliverables:** demonstration manifest/digest, architecture and configuration, five-seed checkpoints, training/validation curves, inference adapter, held-out rollout comparison, and model card.
- **Completion:** at least 90 percent of matched scripted qualified coverage, zero observed keep-out/contact entries, and 100 percent correct abort behavior on held-out scenarios. Failed seeds remain reported. The learned actor passes the truth firewall, and final evaluation inputs match its training observation schema.
- **Handoff:** small cloned pilot to G3-19/G3-09 by Oct 9, 2026; five-seed baseline package and error analysis to Christian/Justin by Oct 16, 2026; final checkpoint hashes to evaluation registry by Nov 13, 2026.

##### G3-07 PPO on State Observations, Multi-Seed (Baseline)

- **Owner:** Christian Coffrant. **Support:** Gwen Sarapata. **Reviewer:** David W. Trott.
- **Revised window:** Sep 28, 2026 to Nov 13, 2026; physics-correct sweeps start after Oct 2, 2026. **Dependencies:** G3-01/03/04/05, G3-17 estimated-state adapter, G3-22 compute forecast.
- **Goal:** retain the planned Proximal Policy Optimization baseline and measure whether interaction improves behavior beyond imitation.
- **Work:** reproduce a short pilot, then tune only on development scenarios. Compare cloned and random starts at matched transition budgets. Use the curriculum in section 6 and log every reward component. Train at least five independent seeds for the selected configuration. Separate oracle-state training/evaluation from noisy estimated-state training/evaluation. Evaluate held-out validation missions at fixed intervals, save best-by-validation and final checkpoints, and stop or redesign collapsed runs using the predeclared rule.
- **Deliverables:** training/reward configurations, multi-seed launch matrix, transitions and compute ledger, checkpoints with normalization/optimizer state, learning curves, safety-intervention curves, reward exploitation tests, and model cards.
- **Completion:** the historical learned-policy floors pass on held-out scenarios for the declared observation track; all seeds and confidence intervals are reported; checkpoint/resume and inference export work. An oracle-state result cannot serve as the final sensor-driven autonomy result, and additional GPU time without convergence evidence cannot close the task.
- **Handoff:** pilot and reward diagnosis to Justin/Gwen on Oct 9, 2026; selected architecture and training budget on Oct 23, 2026; candidate policies Nov 6, 2026; frozen five-seed checkpoints to G3-12 on Nov 13, 2026.

##### G3-10S Vision-in-the-Loop Policies (Stretch)

- **Owner:** Gwen Sarapata. **Support:** Christian Coffrant; Chi Chun Siu for sensor interface. **Reviewer:** Justin Wei.
- **Revised window:** Oct 12, 2026 to Nov 13, 2026; go/defer decision Oct 23, 2026. **Dependencies:** core G3-17/G3-19 closed loop, validated Group 2 sensor presets, G3-22 render throughput.
- **Goal:** extend the core feature-based learned mission policy with a stronger end-to-end or jointly fine-tuned visual policy if evidence and compute justify it.
- **Work:** measure image acquisition, encoder, learner, and storage costs before any sweep. Compare frozen Group 2 image features with a compact recurrent image encoder and, if justified, partial encoder fine-tuning. Retain temporal context, sensor masks, latency, and uncertainty. Record visual input resolution and how it relates to the full-resolution benchmark products. This experimental input choice must be frozen and disclosed; it cannot silently change the required dataset resolution.
- **Deliverables:** throughput study, architecture/feature interface, comparable multi-seed learning curves, selected checkpoints, and an ablation against the core feature-based policy.
- **Completion:** throughput is measured before scheduling; the vision policy meets the same mission safety and coverage floor on held-out cases; it uses actual rendered measurements in the loop; the comparison reports its additional compute and uncertainty. If deferred, publish the decision and completed throughput study. G3-19 remains important to the core mission.
- **Handoff:** costed proposal to David/Arthur by Oct 16, 2026; inclusion decision to Justin by Oct 23, 2026; accepted checkpoints to G3-12 by Nov 13, 2026.

##### G3-11S Mid-Tier Baseline: MPC or Visual Servoing (Stretch)

- **Owner:** Jonathan Cirone. **Support:** David W. Trott. **Reviewer:** Haibin Zhang.
- **Revised window:** Oct 5, 2026 to 23; optional final compatibility through Nov 13, 2026. **Dependencies:** G3-02/04/05/17; pilot failure evidence.
- **Goal:** add a meaningful stronger conventional controller between the fixed scripted reference and the learned policy when it answers a concrete research question.
- **Work:** choose either model predictive control, which optimizes a short future motion plan repeatedly under constraints, or visual servoing, which adjusts motion from visual alignment error. Record the choice by Oct 9, 2026 and why observed failure modes justify it. Use the same vehicle, sensor estimates, scene, resource limits, and metrics. Make infeasible optimization or lost visual tracking fall back to the existing safe hold/retreat path. Keep solver cost and iterations in the timing record.
- **Deliverables:** controller implementation/configuration, choice memo, solver/inference timing, paired validation rollouts, and inclusion/defer decision.
- **Completion:** pass the same current-scene scripted credibility gate and produce a distinct comparison point. A nominal gain obtained by giving this controller perfect state while another receives noisy images is reported only as an oracle comparison. If the optional baseline is skipped, explain which question remains unanswered.
- **Handoff:** method choice to David/Justin Oct 9, 2026; comparable controller and evidence Oct 23, 2026; final frozen controller digest, if included, Nov 13, 2026.

##### G3-08 R2P Paired Harness v1 (Baseline)

- **Owner:** Justin Wei. **Support:** David W. Trott. **Reviewer:** Haibin Zhang.
- **Revised window:** Sep 14, 2026 to Oct 16, 2026; initial harness Sep 25, 2026. **Dependencies:** G3-03 metrics, G3-16 scenario schema, published render sidecar conventions.
- **Goal:** produce a trustworthy comparison in which renderer changes can affect observations and learned decisions, with every other intended factor controlled.
- **Work:** implement both fixed-trajectory perception replay and independent closed-loop paired missions. Partition random streams into initial conditions, faults, sensing noise, and policy sampling. Pin renderer, materials, exposure, sampling, denoiser, hardware, and sensor pipeline. Store frame requests and delivery times. Check that the state-only null control matches when timing and observations are identical. Once a visual policy changes its action, allow trajectories to diverge and preserve the causal trace.
- **Deliverables:** batch runner, pair manifest, stable episode/step/observation/decision exports, renderer sidecars, schema validation, null-control test, and a sample result package.
- **Completion:** the same-seed pair has matching initial state and exogenous conditions; replay and closed-loop outputs are distinguishable; the first action divergence traces to a documented observation/timing difference; no hidden actor access to ground truth exists; a clean headless run exports complete metrics and terminal state.
- **Handoff:** schema-valid runner to all policy owners Sep 25, 2026; perception-only paired pilot to Group 2 Oct 9, 2026; genuine perception-action paired pilot to David and Group 2 by Oct 16, 2026.

##### G3-09 R2P Pilot Study (Baseline)

- **Owner:** Justin Wei. **Support:** David W. Trott. **Reviewer:** Yi-wei Liu as Group 2 methods contact.
- **Revised window:** Oct 5, 2026 to 23. **Dependencies:** G3-08, G3-06/07 pilots, G3-19 learned pilot, Group 2 early/final perception interfaces.
- **Goal:** learn which physically meaningful conditions change results and how much the confirmatory campaign will cost.
- **Work:** run at least 100 episodes per included pilot policy/condition, initially on development scenarios. Include the state-only null control and the learned sensor-conditioned policy. Test a manageable selection of glare/material, sensor noise/delay, occlusion, anomaly, and actuator/health conditions. Compute paired mission-level confidence intervals; compare effect sizes and failure mechanisms; measure seconds per observation and completed episode. Freeze the primary result, comparison policies, condition matrix, sample allocation, and capacity by Oct 23, 2026.
- **Deliverables:** pilot report, raw paired records, confidence-interval code, effect-size ranking, cost forecast with recovery reserve, and the Decision Point 4 evaluation registry.
- **Completion:** at least one real observation-to-action path is tested; the null control is explained; David verifies interval construction and sampling unit; every proposed final matrix cell has a budget and a reason. A measured null gap is a valid pilot result and must not be replaced with a scripted claim of robustness.
- **Handoff:** integration pilot findings to all groups Oct 16, 2026; locked evaluation matrix and compute reservation request to David/Arthur/Crystal Oct 23, 2026.

##### G3-12 Full R2P Evaluation (Baseline)

- **Owner:** Justin Wei. **Support:** David W. Trott and Christian Coffrant. **Reviewer:** Haibin Zhang.
- **Revised window:** Nov 16, 2026 to 30; execution complete Nov 27, 2026. **Dependencies:** Nov 6, 2026 scene/dataset freezes, Nov 13, 2026 checkpoint freeze, current-scene gate, G3-09 registry, G3-21 Roman adapter.
- **Goal:** deliver the locked quantitative comparison of learned inspection, scripts, renderer fidelity, and second-target transfer.
- **Work:** execute the registered policy/condition/seed matrix on held-out scenarios. Preserve failed starts, safety terminations, timeouts, and incomplete artifact reasons. Run required ablations and Roman cases under their declared protocols. Monitor unique completed missions and retained data, not just active jobs. Aggregate confidence intervals hierarchically over training seeds and mission scenarios; report per-condition denominators, paired effects, absolute mission quality, false alerts, intervention rate, latency, and fuel.
- **Deliverables:** complete episode and step records, policy/scene/sensor digests, machine-readable result tables, comparison figures, confidence intervals, failures inventory, and a registry completeness report.
- **Completion:** every registered cell meets its episode floor or is explicitly marked incomplete; all required mission outcomes and renderer conditions are represented; training/test separation is verified; every figure/table cell can be regenerated from retained records. Claim scope is limited by any failed safety, learned-benefit, perception, physics, or transfer gate. Missing or failed cells are never replaced with successful-looking example clips.
- **Handoff:** execution records to David and Group 2 failure analysis by Nov 27, 2026; frozen result tables, statistics, and evidence catalog to all-group publication tasks by Nov 30, 2026.

##### G3-13 Failure Taxonomy and Policy Comparison Report (Baseline)

- **Owner:** David W. Trott. **Support:** whole Group 3. **Reviewer:** Justin Wei for traceability; Group 2 published failure report supplies the cross-reference.
- **Revised window:** Nov 16, 2026 to Dec 4, 2026. **Dependencies:** G3-12, G3-20, G3-24, Group 2 robustness report.
- **Goal:** explain the physical and statistical causes behind the results so another team can use the benchmark to improve a mission.
- **Work:** define failure categories from observed evidence, including pose loss, glare/blur, unobservable damage, delayed telemetry, estimator inconsistency, unsafe action proposal, actuator limits, fuel-limited coverage, incorrect alert, and inability to reacquire. Distinguish proximate symptom from plausible cause and experimentally supported cause. Use matched counterfactual replays for strong causal claims. Quantify policy comparisons, training-data efficiency, compute, target transfer, and material limitations.
- **Deliverables:** report, taxonomy schema, counted examples, evidence-linked clips, tables/figures with source queries, and a claims-to-artifacts register.
- **Completion:** every reported class has a quantitative signature and example records; every number resolves to retained data; the report states missed targets and uncertainty; cross-reference to Group 2 resolves to their published artifact. D-112 permits a single-user artifact audit and does not require a joint meeting or additional review by another person.
- **Handoff:** report outline with preliminary categories to the paper editor Nov 20, 2026; final numbers Nov 30, 2026; complete Group 3 methods/results/failure narrative and clips to all-group paper/video tasks Dec 4, 2026.

##### G3-14S Coverage-vs-Fuel Pareto (Stretch)

- **Owner:** Haibin Zhang. **Support:** David W. Trott. **Reviewer:** Justin Wei.
- **Revised window:** Nov 16, 2026 to 27; analysis by Nov 30, 2026. **Dependencies:** frozen metrics, G3-12 registered resource conditions; added runs require Oct 23, 2026 inclusion.
- **Goal:** show an operator the tradeoff between useful inspection, duration, reserve, and propellant cost.
- **Work:** use comparable episode records under multiple predeclared fuel budgets. Compute the nondominated frontier: outcomes for which another evaluated policy cannot increase inspection quality without increasing resource use. Include confidence intervals, safety failures, reserve violations, and the same eligible-surface denominator. Compare learned efficiency against scripted and optional conventional control without mixing different mission durations or target difficulty unnoticed.
- **Deliverables:** resource-conditioned outcome data, frontier calculation, annotated plots, uncertainty estimates, and an explanation of which operating points are admissible.
- **Completion:** all points trace to stored episodes; infeasible or unsafe points are visibly identified; confidence intervals prevent treating noisy point estimates as exact engineering optima. If no extra budget is approved, derive a descriptive plot from existing records and label it observational rather than a controlled fuel-budget experiment.
- **Handoff:** figures and interpretation to G3-13/G3-24 and all-group paper tasks by Nov 30, 2026.

#### 9. New and Important Tasks for the Mission

##### G3-15 Recovery, Evidence Reconciliation, and Owned Backlog

- **Owner:** David W. Trott. **Support:** all Group 3 members. **Reviewer:** Jonathan Cirone.
- **Window:** Sep 14, 2026 to 18. **Dependencies:** supplied audit, current group source and run records.
- **Goal:** turn scattered work into a single executable recovery plan without discarding useful implementations.
- **Work:** inventory active source, scratch experiments, notebooks, environments, checkpoints, and final gate records. Map each artifact to a task, owner, validity label, and next acceptance check. Reconcile the Aug 31, 2026 findings with current evidence and newer source decisions. Assign one primary deliverable and backup activity per person. Retain useful audited mechanics in reviewed active source, with provenance; keep failed attempts and historical artifacts intact. Update the group progress checklist and decision log.
- **Deliverables:** evidence inventory, task/status register, Sep 14, 2026 to 25 recovery board, active package entrypoint, and issue list ordered by effect on the credibility and learned-integration gates.
- **Completion:** every original and added task has an owner, due date, dependency, and evidence destination; no completion claim relies solely on job submission or a demo; at least one usable active-source inspection launch exists; overdue first-handoff items have dated repairs.
- **Handoff:** register and recovery plan to all members and program leadership Sep 18, 2026. David refreshes status twice weekly thereafter under this standing operating record.

##### G3-16 Mission Scenario, Frame, and Observation Specification

- **Owner:** Haibin Zhang. **Support:** Jonathan Cirone and Gwen Sarapata. **Reviewer:** David W. Trott; Michal Maciejewski and Chi Chun Siu are producer-interface contacts.
- **Window:** Sep 14, 2026 to 25; draft Sep 18, 2026. **Dependencies:** published scene, inspector, frames, sensor and taxonomy metadata.
- **Goal:** define exactly what the mission is allowed to do, what it knows, and what constitutes success.
- **Work:** implement a target-agnostic scenario schema containing target, epoch, coordinate frames, uncertainty, mission phases, duration, inspectable surfaces, damage resolvability, allowed approach corridors, stand-off, speed, pointing, plume, fuel, and communications assumptions. Define actor measurements, estimates, prior maps, hidden truth, actions, and time semantics. Provide a JWST configuration and a Roman schema-valid adapter fixture. Require source/assumption fields for every physical parameter. Validate observability and feasibility using an analytic short mission and the first recovery rollout.
- **Deliverables:** mission_contract_v1, scenario configuration files, frame graph and transform tests, measurement/actor schema, physical-parameter register, and mission acceptance configuration.
- **Completion:** a consumer can determine units, frames, clocks, missing channels, allowed geometry, actor knowledge, scoring surface denominator, and terminal success without guessing; invalid geometry/time/parameter combinations fail preflight; pilot-selected values are frozen Sep 25, 2026.
- **Handoff:** draft to Group 1/Group 2 and all policy owners Sep 18, 2026; frozen specification and pilot decisions Sep 25, 2026. Later changes are versioned and notify affected consumers through the artifact record.

##### G3-17 Timestamped Sensor Fusion and Deployment Observation Firewall

- **Owner:** Gwen Sarapata. **Support:** Haibin Zhang; Chi Chun Siu and Chloe Seo supply Group 2 sensor/perception interfaces. **Reviewer:** Jonathan Cirone.
- **Window:** Sep 21, 2026 to Oct 16, 2026; temporal pilot Oct 2, 2026, learned interface pilot Oct 9, 2026. **Dependencies:** G3-16; Group 2 early sensor/perception releases; G3-05 dynamics.
- **Goal:** make the policy act on a defensible estimate of the spacecraft and target from available measurements.
- **Work:** build measurement queues and timestamp-aware fusion. Begin with an error-state filter for relative motion and attitude, then integrate learned pose/segmentation, range, inertial and declared health features. Preserve estimate covariance, observation age, confidence, invalid flags, and dropouts. Track surface evidence across views using estimated pose, accounting for map uncertainty. Implement the four-way separation of measurements, estimates, known priors, and truth labels. Quantify cross-frame and delayed-measurement errors. Compare actual calibrated sensors with ideal fixtures only as a named ablation.

By Sep 25, 2026, please have Gwen and Chloe Seo identify the concrete visual relative-pose provider in the shared observation specification. If Group 2’s learned pose head is selected, Chloe owns the trained provider and Gwen owns integration; provide a schema-valid fixture Oct 2, 2026 and the first trained result Oct 9, 2026. If that head is not selected, Haibin owns a declared geometric image-based solver using detected features, camera calibration, and permitted target geometry, with the same Oct 2, 2026 fixture and Oct 9, 2026 measured result. The actor must never receive substituted true relative pose. The core learned inspection/planning component remains under G3-19 whichever navigation provider is selected, and provider uncertainty and failure rates must be measured.

- **Deliverables:** estimator and adapter, traceable observation schema, temporal tests, calibration/consistency report, truth-firewall tests, and a live-to-recorded replay example.
- **Completion:** pose/latency targets meet the frozen envelope; future measurements cannot be consumed; camera/world/body transforms are validated; unavailable telescope telemetry is masked; no perfect depth/pose/damage truth reaches the actor; deleting truth-only channels preserves actor outputs at fixed observations. Track loss produces bounded uncertainty and a defined safe response.
- **Handoff:** timing and synthetic-measurement pilot to Jonathan/Christian Oct 2, 2026; early learned perception-to-belief output to G3-19 Oct 9, 2026; complete Group 2 integration and R2P-ready adapter to Justin Oct 16, 2026.

##### G3-18 Demonstration Corpus, Scenario Splits, and Curriculum Builder

- **Owner:** Gwen Sarapata. **Support:** Christian Coffrant and Haibin Zhang. **Reviewer:** David W. Trott; Crystal Huang owns cross-program split compatibility.
- **Window:** Sep 21, 2026 to Oct 16, 2026; frozen-source expansion through Nov 6, 2026. **Dependencies:** G3-02 gate, G3-03 metrics, G3-16/17 schema, Group 2 split registry.
- **Goal:** provide enough varied, valid training experience for learned decisions and recovery, with a clear answer to what was learned from which data.
- **Work:** generate the staged curriculum and expert corpus described in section 6. Separate nominal competence from fault response. Balance rare emergency/uncertainty states and record the teacher’s success/failure. Test teacher bias by evaluating scripts and learned policies on withheld start states, anomaly placements, parameter ranges, and clutter/lighting confounders. Add learner-visited states through Dataset Aggregation when justified. Split at mission/fault-instance/epoch-family level and reserve Roman for the zero-shot track.
- **Deliverables:** demonstration schema, generator, episode manifests, split digests, per-stage counts, teacher-quality report, coverage/imbalance analysis, and reproducible fixed-seed sample.
- **Completion:** every accepted expert mission passed the relevant safety/teacher gate; all inputs and targets are timestamped and provenance-linked; no adjacent-frame or defect-instance leakage; at least the initial 1,000 unique missions exist or a pilot-ratified equivalent count and distribution is documented; hard cases and deficits are visible rather than buried in aggregate sample counts.
- **Handoff:** first usable training shard to G3-06 Oct 2, 2026; complete first corpus and curriculum package Oct 16, 2026; final training-source manifest to Christian/Justin/Crystal Nov 6, 2026.

##### G3-19 Learned Adaptive Inspection and Information-Gathering Policy

- **Owner:** Gwen Sarapata. **Support:** Christian Coffrant and Jonathan Cirone. **Reviewer:** David W. Trott.
- **Window:** Sep 28, 2026 to Nov 13, 2026; important first learned sensor-action pilot Oct 9, 2026, paired integrated pilot Oct 16, 2026. **Dependencies:** G3-17 belief adapter, G3-18 demonstrations, G3-02/04 controller, Group 2 perception/telemetry models.
- **Goal:** make learned evidence change the actual inspection flight and produce a measurable advantage over fixed surveying.
- **Work:** build a recurrent policy over the belief and coverage map. Its action selects an admissible surface region/viewpoint, stand-off, pointing, dwell, or retreat request. Train first by behavior cloning, then compare reinforcement-learning refinement. Candidate views come from geometry/constraints; selection and revisiting priorities are learned from data. Feed predicted damage/health uncertainty, remaining time/fuel, prior evidence, and estimated vehicle state. Verify that an identical initial scene with different delivered evidence produces different appropriate actions and physical trajectories. Log why the safety controller changed a request, using structured fields rather than invented natural-language explanations.
- **Deliverables:** deployable learned planner, observation/action specification, five-seed training evidence, evidence-conditioned action tests, closed-loop mission records, inference latency/memory measurements, and a model card.
- **Completion:** meet the historical learned floor and truth firewall; demonstrate actual anomaly-directed/recovery flight in the October pilots; final results quantify the preregistered learned benefit, intervention rate, and damage/false-alarm metrics. A learned score that never influences motion or sensor allocation fails this task. If the advantage target fails, report the failure and the unsatisfied goal explicitly.
- **Handoff:** learned action-to-controller pilot to David/Justin Oct 9, 2026; full perception-action pair and missing-capability list to all groups Oct 16, 2026; selected architecture Oct 23, 2026; frozen checkpoints/configurations to G3-12 Nov 13, 2026.

##### G3-20 Fault Injection, Abort, Reacquisition, and Degraded Operation

- **Owner:** Jonathan Cirone. **Support:** Haibin Zhang and Gwen Sarapata; Group 2 temporal-anomaly owners provide model outputs. **Reviewer:** Justin Wei.
- **Window:** Sep 21, 2026 to Oct 23, 2026; final policy compatibility Nov 9, 2026 to 13. **Dependencies:** G3-04/16/17, Group 1 damage/zone assets, Group 2 temporal-fault scenarios.
- **Goal:** train and evaluate what the inspector should do when observations or hardware become unreliable.
- **Work:** define fault onset, duration, affected subsystem, physical effect, expected measurements, hidden truth label, and desired operational response. Include glare/occlusion pose loss, stale or dropped camera/range, inertial bias, thrust shortfall, fuel-reserve threshold, thermal/power limits when modeled, and missing cooperative telescope telemetry. Add no-fault confounders so the model cannot equate every transient with danger. Train targeted revisit, hold, controlled reacquisition, and retreat. Use terminal contact; a bouncing impact followed by successful coverage is a mission failure.
- **Deliverables:** fault catalog, scenario generator, fault-observation causal diagrams/records, controller response specification, detection/response metrics, recovery demonstrations, and regression suite.
- **Completion:** every required trigger reaches the controller inside the frozen timing bound; required abort cases retreat safely with reserved fuel; reacquisition succeeds on at least 90 percent of declared recoverable development cases as a provisional target; false aborts are reported per healthy mission-hour. Impossible recovery conditions terminate with an explicit reason. Fault labels remain scorer-only.
- **Handoff:** temporal fault pilot to Group 2 and Christian Oct 2, 2026; fault/recovery corpus and sweep conditions to G3-09 Oct 16, 2026; frozen fault catalog to Justin Oct 23, 2026; final regressions Nov 13, 2026.

##### G3-21 Roman Transfer and Telescope Adapter Acceptance

- **Owner:** Haibin Zhang. **Support:** Justin Wei and Gwen Sarapata; Group 1 supplies Roman assets/frames. **Reviewer:** David W. Trott.
- **Window:** Oct 5, 2026 to Nov 27, 2026; adapter smoke Oct 16, 2026, protocol freeze Oct 23, 2026. **Dependencies:** published Roman scene, G3-16 target specification, Group 2 held-out target split, frozen Nov 13, 2026 policy.
- **Goal:** test actual portability to a second telescope and make the limits of that transfer measurable.
- **Work:** consume the published Roman scene and its calibrated target-specific configuration. Verify geometry, scale, attitude, source trajectory, sensor mounts, inspection zones, and component taxonomy. Distinguish actual available trajectory/attitude data from a designed future operational L2 scenario; a newly launched telescope’s transfer/commissioning state cannot be assumed to match its final operational orbit. Build a smoke mission through the same environment and metrics entrypoints. Freeze Roman conditions without training or threshold tuning on their locked outputs.
- **Deliverables:** Roman target adapter, source/assumption manifest, script gate, zero-shot evaluation protocol, paired results, target-swap run guide, and optional separately budgeted adaptation result.
- **Completion:** target selection is a configuration change without JWST-specific branching in core metrics/control; the same frozen policy completes a real closed-loop Roman evaluation using sensor observations; target-specific uncertainty, damage resolvability, safety, and coverage are scored. Report transfer gaps and failed floors rather than claiming universal telescope generalization from two targets.
- **Handoff:** adapter smoke and fixes to Group 1/Group 2 Oct 16, 2026; locked protocol to Justin Oct 23, 2026; final compatible adapter Nov 6, 2026; Roman execution/evidence to G3-12/G3-13 by Nov 27, 2026.

##### G3-22 Measured Training, Rendering, and Recovery Operations

- **Owner:** Christian Coffrant. **Support:** Justin Wei; Arthur Perotti controls resource grants. **Reviewer:** David W. Trott.
- **Window:** Sep 14, 2026 to Nov 30, 2026; capacity verification Sep 14, 2026, initial forecast Sep 25, 2026, final campaign booking Oct 23, 2026. **Dependencies:** actual scheduler/device state, G3-01/08 throughput and Group 2 capacity needs.
- **Goal:** use available compute for enough valid learning and evaluation while making delivery by Dec 10, 2026 feasible.
- **Work:** execute the profiling, sizing, phase separation, worker ownership, checkpoint, and monitoring plan in section 7. Capture rates and memory for state policies, perception features, end-to-end vision, and each renderer. Measure matched scaling instead of assuming more requested slices create more devices. Track cumulative compute and validated outputs per study, model seed, and curriculum stage. Reserve evaluation and reproduction windows explicitly and maintain the holiday monitoring rota.
- **Deliverables:** capability record, one-worker and scaling benchmarks, capacity calendar, per-run cost forecasts, learning progress dashboard/export, restart/stall drill, terminal job evidence, and compute statement for the paper.
- **Completion:** every long run has a measured budget, unique outputs, a restartable checkpoint, and a named monitor; the Oct 23, 2026 matrix fits granted windows with recovery reserve; training duration is tied to validation evidence; resource conflicts are resolved through Arthur’s documented allocation, not concurrent duplicate jobs.
- **Handoff:** capability record to all owners Sep 14, 2026; initial training capacity plan to David/Crystal Sep 25, 2026; booked evaluation plan Oct 23, 2026; complete compute ledger to publication tasks Nov 30, 2026.

##### G3-23 Clean Reproduction, Packaging, and Final Autonomous Release

- **Owner:** David W. Trott. **Support:** Justin Wei and Christian Coffrant; Jonathan/Gwen own controller/model corrections. **Reviewer:** Haibin Zhang for metric consistency.
- **Window:** Nov 30, 2026 to Dec 10, 2026; documentation candidate Dec 4, 2026; clean reproduction Dec 7, 2026 to 9. **Dependencies:** G3-12/13/24 and all frozen model/scene/dataset interfaces.
- **Goal:** allow a new operator to reproduce the published autonomous benchmark from the provided instructions and retained artifacts.
- **Work:** package source locks, containers/environment identifiers, target adapters, sensor/constraint configs, model weights, split/scenario manifests, commands, representative raw episodes, complete result records, and evidence licenses/provenance. Write a short smoke command and a full-evaluation command with measured requirements. Reproduce a fixed-seed sample and headline table calculation in a clean environment from the published instructions. Compare exact identities/hashes where deterministic; where hardware rendering or GPU numerics is nondeterministic, freeze measured tolerances and report the source before the test. Repair versioned defects and rerun only affected checks.
- **Deliverables:** autonomous release candidate, reuse guide, model/data interface cards, clean-run transcript, reproduction comparison, unresolved limitations, complete manifest, and release record.
- **Completion:** the documentation alone recreates the required sample and tables with declared equivalence; all artifact identities resolve; required policies, Roman adapter, failure records, and model-input firewall checks are included; no unresolved critical safety/data-leakage/schema defect is hidden. D-112 allows this clean reproduction to be performed within the owning group.
- **Handoff:** candidate to all-group content assembly Dec 4, 2026; reproduction record and repaired release candidate Dec 9, 2026; final versioned Group 3 package to all-group X-07 by Dec 10, 2026.

##### G3-24 Evidence-Linked Mission Assessment and Operator Handoff

- **Owner:** David W. Trott. **Support:** Gwen Sarapata and Justin Wei; Yaimara Gonzalez Pineiro supplies anomaly-taxonomy alignment. **Reviewer:** Jonathan Cirone.
- **Window:** Oct 5, 2026 to Nov 30, 2026; joint schema draft and early example Oct 9, 2026, shared schema freeze Oct 16, 2026, compatible filled example Oct 23, 2026. **Dependencies:** G3-03/17/19, Group 2 calibrated anomaly outputs, Group 1 component identifiers.
- **Goal:** turn the inspection mission into usable findings with enough evidence to assess what was seen, what remains unknown, and what the next observation should be.
- **Work:** define an inspection report for each mission with target/component IDs, geometry-localized suspected issue, type/severity hypothesis, confidence, supporting image/telemetry windows, observation times, sensor conditions, uncertainty, and decision history. Include covered/uncovered areas, unresolved hypotheses, false alerts discovered by evaluation, fuel/time, controller overrides, mission termination, and recommended next observations. Use structured evidence links for each claim. The report may flag a component for further inspection; it must not infer unobserved structural integrity or authorize a reboost from a visual score alone.
- **Deliverables:** machine-readable report schema, readable report renderer, complete sample missions, belief-to-action-to-evidence trace, localization/duplicate-merging logic, and report completeness validator.
- **Completion:** 100 percent of material report claims resolve to retained observations/estimates and model versions; repeated detections merge under the frozen event rule; missing telemetry and unresolved damage remain explicit; model confidence is calibrated/evaluated; a changed observation can be followed through to a changed mission decision. Group 2 event metrics and Group 3 operational metrics agree on defect IDs and time windows.
- **Handoff:** joint Group 2/Group 3 report-schema draft and early end-to-end example Oct 9, 2026; shared reporting schema frozen Oct 16, 2026; Group 2’s Oct 23, 2026 report-template deliverable supplies a compatible filled example, not a late incompatible schema. Frozen mission reports and operator examples reach G3-13/all-group publication tasks Nov 30, 2026.

#### 10. Dated Integration and Handoff Checklist

Handoffs are versioned, checkable artifacts. The producer publishes a manifest, configuration/schema version, units/frames, source and validity notes, a tiny runnable sample, acceptance result, known issues, and a compatibility range. The consumer records the version consumed, a smoke/gate result, and any finding. A consumer can develop against a fixture while waiting, but the required final integrated release cannot substitute the fixture for a missing trained model or physical scene.

- **Sep 14, 2026:** Arthur provides actual device/scheduler capability to Christian and Justin. David assigns recovery work and the active evidence register.
- **Sep 18, 2026:** Haibin shares the draft mission/frame/observation specification with Michal, Chi Chun, Crystal, and all Group 3 owners. Christian supplies the usable active task; Jonathan supplies the recovered controller interface.
- **Sep 25, 2026:** Group 3 closes the first hundred-episode scripted gate on the recovered current configuration with provisional-dynamics labeling, metrics v1, scenario/actor schema, split-compatible training inputs, and initial compute forecast. Gwen/Chloe name the visual pose provider and named owner. Please bring unresolved recovery items to the group leads and sponsors with the schedule impact and support needed.
- **Oct 2, 2026:** Haibin/Jonathan deliver validated dynamics and operations constraints; Gwen supplies the sensor timing/estimation and first training-shard pilot. Group 2 receives physically consistent temporal-fault examples and required measurement fields. Jonathan reruns the full hundred-episode gate after adopting these validated interfaces and closes it before Oct 9, 2026.
- **Oct 9, 2026:** Group 2 early trained outputs enter the learned observation path. Gwen demonstrates a learned observation-conditioned change in actual flight; David/Justin produce the matching mission report. Group 1 fidelity package adoption is logged.
- **Oct 16, 2026:** Group 2’s stable perception/sensor interface enters the full paired closed loop. Justin delivers the R2P integration pilot; Haibin delivers the Roman adapter smoke. Any remaining incompatibility gets an owner and a repair due before Oct 23, 2026.
- **Oct 23, 2026:** David freezes the confirmatory policy/condition/split/metric matrix; Christian and Arthur settle capacity; Jonathan/Gwen finalize fault/action interfaces and optional baseline decisions.
- **Nov 6, 2026:** Group 3 consumes frozen scene, target adapters, and dataset/model-input specifications, then runs compatibility and safety regressions. Changes after this date require traceable impact review.
- **Nov 13, 2026:** Christian/Gwen publish frozen five-seed policy checkpoints, observation adapters, normalization state, safety controller, model cards, and selection evidence to Justin. The current-scene credibility gate is green.
- **Nov 16, 2026 to 27:** Justin runs locked JWST and Roman evaluation and required ablations. David/Group 2 receive failure records as they close; only development artifacts may be used for fixes that would require a new confirmatory version.
- **Nov 30, 2026:** Justin/David freeze results, report tables, operator mission records, uncertainty, and compute evidence for all-group publication work.
- **Dec 4, 2026:** complete Group 3 methods/results/failure text, clips, package candidate, and reuse instructions reach all-group content assembly.
- **Dec 7, 2026 to 9:** Group 3 performs clean reproduction and repairs; final evidence record is handed to the release owner on Dec 9, 2026.
- **Dec 10, 2026:** publish the autonomous package and its contribution to the converged project release. No task in this plan depends on a Dec 19, 2026 finish.

#### 11. Release Acceptance and Honest Failure Handling

The Group 3 release checklist must show separate states for engineering delivery, scientific target achievement, and demonstrated transfer. A pipeline can be reproducible while a learned policy fails to outperform a script. Both facts must remain visible.

- ☐ The active environment has validated physical dynamics, source/assumption bounds, time semantics, and calibrated sensor interfaces.
- ☐ The current-scene hundred-episode scripted credibility gate passes, including final-scene regression.
- ☐ Behavior cloning and Proximal Policy Optimization have complete multi-seed learning, checkpoint, compute, and held-out evidence.
- ☐ A core learned sensor-conditioned planner changes real closed-loop trajectories or observation allocation from visual and supported telemetry evidence.
- ☐ Truth-only state, labels, future data, and unprovided telescope telemetry are absent from deployment observations.
- ☐ Core fault/abort/reacquisition cases and safety intervention rates are recorded.
- ☐ The R2P results distinguish replay from closed-loop behavior, pass the null control, and contain valid confidence intervals.
- ☐ Roman uses the same target-agnostic pipeline and a clean zero-shot evaluation track, with assumptions and gaps disclosed.
- ☐ Damage event metrics, calibrated confidence, mission coverage, fuel, time, and false-alert denominators match the frozen registry.
- ☐ Every report claim, figure, and table resolves to retained evidence and reproducible analysis.
- ☐ Clean reproduction passes from the published instructions; critical defects are fixed or the affected deliverable is explicitly incomplete.
- ☐ The final versioned package and all-group handoff are complete by Dec 10, 2026.

If a required gate fails, David records the failure, affected claim, next controlled experiment, owner, and deadline. Use the available development period for data quality, sensor observability, curriculum, estimator, architecture, or controller fixes identified by evidence. Do not move the safety bar, leak held-out data into training, or hide failed seeds to obtain a passing result. Optional image-policy scale, extra controller families, wider factor sweeps, and cinematic work are the first candidates for deferral; the learned closed loop, physical validity, reproducibility, and declared final evaluation remain the core work.
