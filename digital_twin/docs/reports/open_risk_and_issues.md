# Open Risk And Issues Register

Working register of the eight open items Group 1 carries as of September 20, 2026, with the task cards each one serves, the files it touches, the current state we verified in the tree, and the steps each assignee takes to close it. The frozen weekly reports carry the history; this file carries the work. It is a living document in the personal clone and the request that publishes it; a superseded weekly report is never edited to match it.

- **Register source:** the Risk and Issue History as assigned on September 20, 2026, reconciled against `docs/reports/weekly_status/2026-09-17_r2_group1_weekly_status.md` and `docs/reports/weekly_status/2026-09-19_r2_group1_weekly_status.md`.
- **Updated October 8, 2026:** section 9 closed with request 153 (OI-05), and sections 11 to 13 added for the fault pack publication, the anomaly scene label gaps and the release gate contracts; the week's items file `docs/reports/weekly_status/assets/2026-10-08/items.yaml` carries every open item.
- **Updated October 11, 2026:** section 13 closed (OI-18) on the JWST GATE-09 run of record; the closure record carries the line.
- **Updated October 14, 2026:** section 6 closed on the paired renderer pilot; sections 7, 8 and 10 carry this week's state; sections 14 to 17 open for the regression check, the flight-reachable lighting, the rebuild command and the floodlight effect; the week's items file `docs/reports/weekly_status/assets/2026-10-14/items.yaml` carries every open item.
- **Updated October 22, 2026:** sections 14 to 17 closed on the golden sets and release gate, the evaluation lighting notice, the rebuild from the documented command and the published mission scene validation set; sections 7, 8 and 10 carry this week's state; sections 18 to 22 open for the evaluation exposure, the recorded rebuild command, the pending lighting licence, the final scene assembly and the survey-zone flights; the week's items file `docs/reports/weekly_status/assets/2026-10-22/items.yaml` and the open-items document carry the same state.
- **Updated October 29, 2026:** sections 8 and 18 to 24 carry this week's state, none closed; section 25 opens for the cut-film patch shading in the damaged scenes; the week's items file `docs/reports/weekly_status/assets/2026-10-29/items.yaml` carries every open item.
- **Plan of record:** `plans/active/group1_digital_twin_project_plan.md`, planning baseline September 12, 2026, active since September 17.
- **Next hard gates:** September 25 freeze, October 2 pilot, October 9 scene v2, October 16 paired rendering pilot, October 23 scientific content candidate (plan section 4).

## Contents

- [1. How To Use This Register](#1-how-to-use-this-register)
- [2. Assignment Reconciliation](#2-assignment-reconciliation)
- [3. Specification Drafts Not Yet Written](#3-specification-drafts-not-yet-written)
- [4. No Inspector Microsat Asset](#4-no-inspector-microsat-asset)
- [5. Physics Experiments Not Indexed To Task Cards](#5-physics-experiments-not-indexed-to-task-cards)
- [6. Fast And Reference Render Modes Are Both Path Traced](#6-fast-and-reference-render-modes-are-both-path-traced)
- [6.3 Measured Outcome, September 25](#63-measured-outcome-september-25)
- [7. Roman Source Is A 2015 Outreach Visualization](#7-roman-source-is-a-2015-outreach-visualization)
- [8. Flight-Stage Attitude Is Constructed And The Early Roman Arc Is Unscored](#8-flight-stage-attitude-is-constructed-and-the-early-roman-arc-is-unscored)
- [9. Presentation Lighting Must Stay Out Of Mission Renders](#9-presentation-lighting-must-stay-out-of-mission-renders)
- [10. Glare Consistency Margin Is Thin](#10-glare-consistency-margin-is-thin)
- [11. Fault Pack Asset Waits On Sealed Render Buffers](#11-fault-pack-asset-waits-on-sealed-render-buffers)
- [12. Anomaly Labels Carry Render Noise And A Tear Shading Gap](#12-anomaly-labels-carry-render-noise-and-a-tear-shading-gap)
- [13. Release Gate Contracts Name Superseded Releases](#13-release-gate-contracts-name-superseded-releases)
- [14. Render Regression Check Has Not Followed The Releases](#14-render-regression-check-has-not-followed-the-releases)
- [15. Only One Lighting Condition Per Telescope Is Reachable In Flight](#15-only-one-lighting-condition-per-telescope-is-reachable-in-flight)
- [16. The JWST Rebuild Command Does Not Run As Written](#16-the-jwst-rebuild-command-does-not-run-as-written)
- [17. Inspector Floodlights Change The Mission Scene's Validation Images](#17-inspector-floodlights-change-the-mission-scenes-validation-images)
- [18. Evaluation Images Are Mostly Black Under The Flight Lighting](#18-evaluation-images-are-mostly-black-under-the-flight-lighting)
- [19. The Recorded Rebuild Command Does Not Run As Written On A Member's Grant](#19-the-recorded-rebuild-command-does-not-run-as-written-on-a-members-grant)
- [20. The Measured Lighting Source's Licence Is Undecided](#20-the-measured-lighting-sources-licence-is-undecided)
- [21. Final Scene Assembly Has Not Started](#21-final-scene-assembly-has-not-started)
- [22. No Flights Recorded Near The Inner Survey Zones](#22-no-flights-recorded-near-the-inner-survey-zones)
- [23. Downstream Teams Could Treat Approximate Assets As Validated](#23-downstream-teams-could-treat-approximate-assets-as-validated)
- [24. Regression Check Not Yet Under Production Settings Or On The Mission Scene](#24-regression-check-not-yet-under-production-settings-or-on-the-mission-scene)
- [25. Damaged Scenes Still Shade The Cut Film Differently](#25-damaged-scenes-still-shade-the-cut-film-differently)
- [26. Work By Assignee](#26-work-by-assignee)
- [27. Closure Record](#27-closure-record)

## 1. How To Use This Register

- **Paths.** Package-relative paths (`config/...`, `interface/...`, `notebooks/...`) resolve inside the personal clone `~/jwst_inspect/digital_twin`, which is where every edit happens. The same paths can be read at the published group root `/data/groups/digital_twin`, which nobody edits or executes from; `SOURCE_GENERATION.json` there names the commit it reflects. Published assets live under `/data/shared/assets/`, run outputs under `/data/scratch/<account>/digital_twin/`, and the group decision log at `/data/groups/digital_twin/decisions.md`.
- **Before any edit.** Run `jwst-agent-context --require-mutable` in the clone, open a session log with `jwst-agent-log open <tool> <slug> --scope digital_twin`, and close it when the session ends. An ownership, scope, pin, or bar change gets one dated line in `decisions.md`.
- **Notebook work.** New experiments are percent-format scripts under `notebooks/experiments/<study>/`, checked with `jwst-nb check` and built with `jwst-nb build`, executed in an allocated attempt root (`python tools/allocate_attempt.py --study <study> --experiment <experiment>`) under Slurm, and landed as an `ipynb`, HTML and PDF proof set under `docs/notebooks/` with `python tools/collect_notebook_exports.py`. The operator guide is `docs/guides/run_pipeline.md`.
- **Publishing.** Work reaches the group root only through a topic branch `<username>/<topic>`, a request against canonical `main` that names its study, experiment, attempt, evidence paths and closed agent-log receipt, one non-author approval, and `jwst-publish-preflight --candidate <branch>` before the merge (`CONTRIBUTING.md`, `docs/governance/gittemu.md`).
- **Closing an item.** Record the closure in the closure record (section 27) with the evidence path, carry it into the next dated weekly report as a closed row, and leave the row here so the history stays readable. A row leaves this file only when the next weekly report has carried its closure.
- **Status vocabulary.** Plan section 2.1 fixes the labels: completed per supplied record, existing component requiring new-scope validation, planned extension, blocked with dated reason, accepted against new bar. A proposed threshold is never a measured result.
- **Complete on publication.** A task or handoff is complete when its deliverable is published under the shared trees with its manifest. No receipt, acceptance, confirmation or sign-off from Group 2 or Group 3 is a completion condition or an item on this register (plan section 2.2, D-apmc5-133).

## 2. Assignment Reconciliation

The register we work from assigns several rows differently from the frozen reports. The register governs the work; the plan card still names the accountable technical owner; the next weekly report carries the register's assignments. Where a reassignment is durable (a struck-through name), the delivery owner records it in `decisions.md` so the plan card and the register stop disagreeing.

- **Specification drafts.** Register: Chenchen Shen, Seema Kavatkar. September 17 r2 report: Arthur Perotti, Michal Maciejewski, Swapnil Daingade, Seema Kavatkar. Plan card owners: Arthur (G1-21), Michal (G1-23), Swapnil (G1-25), Seema (G1-28). We read the register as naming the coordinators of the writing; the card owners supply their content.
- **Inspector microsat.** Register: Arthur Perotti, reassigned from Michal Maciejewski. Both frozen reports: Michal. Plan card G1-08 owner: Michal, reviewer Swapnil.
- **Physics experiments indexed.** Register: Michal Maciejewski. September 17 r2 report: Seema Kavatkar.
- **Render modes.** Register and report agree: Sarthak Baral.
- **Roman source.** Register: Michal Maciejewski, Swapnil Daingade. Both reports: Swapnil.
- **Flight-stage attitude.** Register: Swapnil Daingade. Both reports: Michal.
- **Presentation lighting.** Register: Seema Kavatkar, Chenchen Shen. September 17 r2 report: Sarthak Baral. Plan card G1-04 owner: Michal, reviewer Sarthak.
- **Glare margin.** Register: Arthur Perotti, reassigned from Michal Maciejewski. September 17 r2 report: Michal. Plan cards G1-05 and G1-11S owner: Michal.
- **Not on this register.** The September 19 r2 report adds two September 25 items with no row here: the fault taxonomy (G1-24, Chenchen Shen owner, Seema Kavatkar named on the report row) and the regression suite design (G1-18, Sarthak Baral). Both gate the same freeze as section 3 and are listed there under related work.

## 3. Specification Drafts Not Yet Written

- **Issue.** The specification drafts (mission contract, sensor and actuator specification, target adapter schema, evidence index) are not yet written. Raised September 17.
- **Assigned.** Chenchen Shen, Seema Kavatkar.
- **Task cards.** G1-21 mission applicability and fidelity contract (owner Arthur Perotti, reviewer Michal Maciejewski; draft was due September 18, frozen September 25). G1-23 inspector sensor, actuator and observability specification (owner Michal, reviewer Chi Chun Siu; specification September 25, fixtures October 2). G1-25 target adapter (owner Swapnil Daingade, reviewer Seema; adapter freeze September 25). G1-28 provenance and custody (owner Seema, reviewer Arthur; evidence index was due September 18). The September 18 gate has passed; the September 25 freeze is the recovery date, and the register row is the slip the report warned about.
- **Current state.** No `mission_contract*.yaml`, `inspector_spec*.yaml`, adapter schema document, or evidence index exists in the package. What exists to build from: `config/targets/jwst/target.yaml` and `config/targets/roman/target.yaml` are the de facto target adapter (a `layer: target` knob file with `DT_<NAME>` overrides, pointing at the per-target `scene_components.yaml`, `taxonomy.yaml`, `reference_dimensions.yaml`, `mass_budget.yaml`, `measured_materials.yaml`, `lighting_presets.yaml`, `owners.yaml`, `validator_allowlist.yaml`, `release_provenance.yaml`); `interface/v2/scene_contract_v2_proposal.yaml` already moves component and zone tables into the target layer; `interface/v2/README.md` states that nothing under `interface/v2/` is published until a release gate accepts it, which is the right home for drafts; `config/targets/jwst/release_provenance.yaml` (schema `release_provenance_v1`, `license_review_status: pending`, owed for `env_lighting`) is the provenance seed for G1-28; every proof set under `docs/notebooks/<set>/manifest.json` (schema `dt-notebook-proof-set-v1`) records attempt root, Slurm job id and sha256 per file; `research/registry.yaml` and `docs/methods/pipeline_stages.md` map experiments to studies; `config/observatory/veritas_engineering.json` carries the VERITAS H camera, propulsion, safety and radiation-pressure inputs the sensor specification can start from; `config/experiments/flight_physics_validation.yaml` and `config/experiments/flight_epoch_replay.yaml` carry the frame, epoch and attitude knobs the mission contract must declare.
- **Where the drafts land.** `interface/v2/mission_contract_v0.yaml` (G1-21), `interface/v2/inspector_spec_v0.yaml` (G1-23), `interface/v2/target_adapter_schema_v0.yaml` (G1-25), each listed in `interface/v2/README.md` with status proposed; `docs/handoffs/group1_evidence_index.md` (G1-28) beside the existing `docs/handoffs/solar_system_observatory/`. A frozen September 25 version is a new file with the frozen suffix, never an edit of the draft.
- **State on September 24, evening.** All four drafts are written. The three contract drafts merged with request 64 at 17:18: the mission contract resolves every quantity to a cited source key through `src/dtlib/mission_contract.py`, the inspector specification extends the published v6 sheet by digest and generates `interface/v2/pixel_footprint_v0.csv` through `src/dtlib/inspector_spec.py`, and the adapter schema is checked against both target layers by `tests/test_target_adapter_schema.py`; section 12 closes them. Their frozen versions (`mission_contract_v1.yaml`, `inspector_spec_v1.yaml` with `pixel_footprint_v1.csv`, `target_adapter_schema_v1.yaml`) merge with request 76 and are published for Groups 2 and 3 in the handoff bundle section 12 names, which puts them in force (D-apmc5-134). The evidence index is generated by `tools/build_evidence_index.py` from `config/evidence/task_card_map.yaml` and carries the `env_lighting` licence as owed and the inspector's supplied-input licence basis; it merged with request 67 on September 25. The G1-24 fault taxonomy (`config/targets/jwst/fault_registry.yaml`, with its validator and injector) merges with request 76; it is not part of this section's closure.

### 3.1 Steps For Chenchen Shen

- **Coordinate the four drafts.** Open one tracking line per draft naming the card owner who supplies content (Arthur for G1-21, Michal for G1-23, Swapnil for G1-25, Seema for G1-28) and the date each draft lands in `interface/v2/`.
- **Author the G1-25 schema with Swapnil.** Derive `interface/v2/target_adapter_schema_v0.yaml` from the keys both `config/targets/*/target.yaml` files share: target identity, source release, component taxonomy path, geometry references, mass and inertia assumptions, frames, reference trajectory and attitude, observable surfaces, safety regions, supported faults (plan section 3.3). Mark every mass distributed by mesh volume as a simulation assumption, not a measured mass distribution. The acceptance is that both targets run through the same interfaces by configuration and no input encodes a hidden JWST component count.
- **Supply the taxonomy inputs to G1-21 and G1-23.** The observation-access matrix in the mission contract and the observable-field allowlist in the inspector specification both need the class ids from `interface/v1/semantic_labels_v1.json` and the zone ids 101 to 105, so the same vocabulary appears in every draft.
- **Related September 25 item.** The G1-24 fault taxonomy (owner Chenchen) is due the same day and is not yet written; its home is `research/studies/semantics_zones_anomalies/protocols/` for the protocol and `config/targets/<target>/` for the fault registry, following the pattern `taxonomy.yaml` already sets.

### 3.2 Steps For Seema Kavatkar

- **Write the G1-28 evidence index.** `docs/handoffs/group1_evidence_index.md` lists, per task card G1-01 to G1-30, the retained evidence: proof sets under `docs/notebooks/` with their manifest sha256 values, sealed milestones under `records/milestones/m2_weeks_01_06/` and `records/milestones/m3_target_reuse/`, published assets under `/data/shared/assets/` (`jwst_inspect_scene_v1_1`, `digital_twin/roman_inspect_scene_v0_1`, `digital_twin/flight_stages_v3`), and the decision entries that govern them. Index; do not re-run or alter sealed records.
- **Review completeness of G1-23.** Every sensor line in `inspector_spec_v0.yaml` carries units, calibration source or explicit assumption, noise model, validity flag and timestamp; unavailable telescope telemetry is explicitly masked. A line without a source is a finding, not a placeholder.
- **Carry the licence gap forward.** `release_provenance.yaml` records `env_lighting` as pending review; the index states the same, names the sources, and points at the October 23 source review rather than treating the gap as resolved.
- **Package review of G1-25.** Confirm the schema draft is consistent with `interface/v2/scene_contract_v2_proposal.yaml` and with the Roman discrepancy disclosure in section 7.

### 3.3 Done When

- **G1-21.** `mission_contract_v0.yaml` instantiates nominal, degraded-sensor, damaged-target and transfer scenarios from configuration; every numerical quantity has units, frame and time context; every physical process states its model, inputs, uncertainty, verification method and the implication if omitted; the fidelity and assumption register classifies each value as real reference, engineering assumption or randomized value.
- **G1-23.** Each sensor and actuator has units, source or assumption, noise model, validity flag and timestamp; the pixel footprint versus range derivation exists so a defect dimension has an observability test.
- **G1-25.** Both targets pass their target-specific shape checks through the shared interface using configuration only.
- **G1-28.** Every distributed non-manifest file appears once in the index; no unknown licence is treated as public domain.

## 4. No Inspector Microsat Asset

- **Issue.** No inspector microsat asset exists; G1-08 must reach design freeze September 25 and a validated package October 2. Raised September 5.
- **Assigned.** Arthur Perotti, reassigned from Michal Maciejewski.
- **Task cards.** G1-08 inspector microsat v2 (plan owner Michal, reviewer Swapnil; support Chenchen for labels, Haibin Zhang for physical-interface checks). Joint freeze with G1-23 on September 25; validated asset October 2 for G3-04, G3-05 and G2-03. Consumers of the class: `inspector_body` is id 11 in `interface/v1/semantic_labels_v1.json` and `config/targets/jwst/taxonomy.yaml`, authored by us and absent from the NASA export, which is why the frozen labels report 16 of 17 classes present; `config/targets/jwst/scene_components.yaml` already lists `inspector` under `extra_required_subtrees`.
- **Current state.** The only inspector experiment record is `research/studies/inspector_physics/experiments/inspector_v2_blocking.yaml` with `status: defined_not_executed`, protocol `research/studies/inspector_physics/protocols/inspector_v2_geometry_v1.md`. Its declared input `config/mass_budget.yaml` does not exist in the package; the file that does exist, `config/targets/jwst/mass_budget.yaml`, is the observatory's cited mass budget, not the inspector's, so the record needs a real inspector mass source before it can run. VERITAS H exists as source and component evidence in the Solar System Observatory: `config/observatory/veritas_engineering.json` (mass model, proximity propulsion, transfer propulsion, camera, safety, radiation pressure), governed by decisions D-245 (one vehicle, monopropellant transfer module plus the 25 mN cold-gas proximity system) and D-246 (recorded launch profile). The physics fixtures the card's acceptance needs already pass on the observatory: `notebooks/experiments/inspector_physics/microgravity_experiments_v1.py`, `force_attitude_dynamics_v1.py`, `deployment_mechanisms_v1.py` with proof sets under `docs/notebooks/`. The September 19 r2 report states the same: no validated package, VERITAS H as component evidence.

- **State on September 24.** The inspector exists and is published; section 12 records the closure. `/data/shared/assets/digital_twin/inspector_microsat_v2/` carries the v6 package (candidate_09, request `20260924T214203Z-digital_twin-inspector_microsat_v2-0367f447`, D-apmc5-037, merged with request 61): VERITAS H rebuilt on the preserved engineering skeleton with engineering v6, the sensor and actuator sheet, frame graph, physics fixtures, path-traced renders and its own executed notebook. The superseded v4 publication (candidate_05) has the proof set `docs/notebooks/inspector_microsat_v2_full_fb2b17_v4` (job 6322), and the superseded candidate_04 publication (D-327) has `docs/notebooks/inspector_microsat_v2_full_fb2b17_r4` (job 6820), merged with request 58. The contract `interface/v2/inspector_microsat_v2.json` and the method page `docs/methods/observatory/inspector_microsat_v2.md` record all three publications, the D-360 and D-apmc5-029 fuel rulings, and the benchmark group's stale sheet pin; their publication records were updated with request 65, merged September 24. The reference-design choice resolved to VERITAS H; the work ran as the `inspector_microsat_v2` experiment in the reuse and reproduction study, whose executed runs are the proof sets above, so `inspector_v2_blocking.yaml` was never repaired and stays as the unexecuted historical record. What stays open is the scene v2 integration: the inspector subtree enters the v2 candidate under G1-09.

### 4.1 Steps For Arthur Perotti

- **Settle ownership.** Record in `decisions.md` whether Arthur now owns G1-08 or is the escalation owner while Michal keeps the technical work; the plan card and the register currently disagree.
- **Choose the reference design.** Decide between adopting VERITAS H as the G1-08 inspector (its engineering record already exists) and the heritage design study the geometry protocol cites. Record the choice and the marked assumed parameters as one decision line; the card forbids inventing heritage-certified values where references are incomplete.
- **Repair the experiment record.** Point `inspector_v2_blocking.yaml` at the inspector mass source the decision names (a new `config/targets/jwst/inspector_mass_budget.yaml`, or the VERITAS mass model), keep the budget margin as the `DT_MASS_MARGIN_FRACTION` knob, and move the status from `defined_not_executed` when the run lands.
- **Author the asset in notebook form.** `notebooks/experiments/inspector_physics/inspector_v2_geometry_v1.py` authors `inspector_microsat_v2.usd` with body, solar-array articulation, sensor mounts, thruster directions, mass, centre of mass and a symmetric positive-definite inertia tensor, and writes the frame graph, the mass and inertia sidecar and the actuator and sensor design sheet. Execute it in an attempt root (`python tools/allocate_attempt.py --study inspector_physics --experiment inspector_v2_geometry_v1`) under Slurm and collect the proof set.
- **Run the acceptance fixtures on the asset.** Standalone load; no sensor mount inside geometry; forces and torques in the correct frame and sign; zero-gravity, constant-force and torque fixtures against the analytic expectations, reusing the three green inspector-physics experiments with the new asset as input.
- **Hand off.** Specification to Jonathan Cirone, Haibin Zhang and Chi Chun Siu September 25 together with `inspector_spec_v0.yaml` (section 3); validated asset October 2.

### 4.2 Done When

- **September 25.** Design sheet, frame graph and the mass and inertia sidecar frozen jointly with G1-23; the reference design and its assumed parameters recorded.
- **October 2.** `inspector_microsat_v2.usd` loads standalone, passes the mount, frame, inertia and fixture checks, and lands as a proof set with a manifest; the `inspector` subtree appears in the scene v2 candidate so the label set reaches 17 of 17 classes present.

## 5. Physics Experiments Not Indexed To Task Cards

- **Issue.** Microgravity, force and attitude, deployment and thermal-optics experiments are green with retained acceptance records, but the plan requires their protocols and evidence indexed to task cards before they count as complete. Raised September 12.
- **Assigned.** Michal Maciejewski.
- **Task cards.** The report credits these runs as fixtures for G1-08, G1-22, G1-23 and G1-26; plan section 2.1 requires their protocols and retained evidence indexed before claiming them complete. G1-28 owns the index format (section 3).
- **Current state.** Protocols exist: `research/studies/inspector_physics/protocols/microgravity_experiments_v1.md`, `force_attitude_dynamics_v1.md`, `deployment_mechanisms_v1.md`, and `research/studies/materials_radiometry/protocols/thermal_optics_v1.md`. Experiment records exist under `research/studies/<study>/experiments/` with knobs in `config/experiments/<experiment>.yaml`. Proof sets exist: `docs/notebooks/microgravity_experiments_v1_full_72e94e/`, `force_attitude_dynamics_v1_full_41ed19/`, `deployment_mechanisms_v1_full_e08afa/`, `thermal_optics_v1_full_d086db/`, each with a `manifest.json` naming the attempt root under `${DT_PRIVATE_SCRATCH}/digital_twin/executions/` and the Slurm job id. Two things are missing. Every `research/studies/<study>/findings/` directory holds only `.gitkeep`, so no finding links protocol, proof set, task card and acceptance bar. And `records/runs/` does not exist at the group root (records holds `archive`, `catalog`, `milestones`, `replays`, `stewardship`), while every protocol's Evidence section and `CONTRIBUTING.md` section 3 say terminal attempts are sealed under `records/runs/<study>/<attempt_id>/`; the layout gate `tests/test_layout_gates.py::test_findings_cite_sealed_records_only` refuses a finding that cites no `records/` path.

### 5.1 Steps For Michal Maciejewski

- **Request the sealing.** Ask the delivery owner to seal the four terminal attempts (and `flight_physics_validation__20260916T150752Z__apmc5__4e0877`, which section 8 also cites) into `records/runs/<study>/<attempt_id>/` through the authorized publication workflow; the records tree is custodian-owned and is never written by hand. Until the seal lands, a finding cannot pass the layout gate, so this is the first step, not the last.
- **Write one finding per experiment.** `research/studies/inspector_physics/findings/microgravity_experiments_v1.md`, `force_attitude_dynamics_v1.md`, `deployment_mechanisms_v1.md`, and `research/studies/materials_radiometry/findings/thermal_optics_v1.md`. Each names the task cards it serves, the protocol path, the experiment yaml, the config yaml, the proof set path with the sha256 values from its manifest, the attempt root and job id, the acceptance rows as the executed notebook recorded them, the sealed records path, and the plan status label (existing component requiring new-scope validation until G1-22, G1-23 and G1-26 accept them against the new bars).
- **Do not restate numbers in prose.** The finding cites the acceptance record; the weekly report already quotes the measured values with their figures.
- **Link the findings.** Add the finding paths to section 4 of `research/studies/inspector_physics/README.md` and `research/studies/materials_radiometry/README.md`, and to the G1-28 evidence index (section 3.2).
- **Bind to the new bars.** For G1-23, the constant-force and constant-torque fixture bar in the plan (proposed 1 percent of the nonzero velocity or angular-velocity change, with timestep convergence reported) must be checked against what `force_attitude_dynamics_v1` measured; if the existing run does not report timestep convergence, that is a new-scope validation gap to schedule before October 2, not a reason to relabel the run.

### 5.2 Done When

- **Findings exist** for all four experiments, cite sealed records, pass `python -m pytest tests/test_layout_gates.py -q`, and are listed in the evidence index.
- **Status labels** on the report and the register move from "green with retained acceptance records" to the plan vocabulary, with the October 2 fixtures named as the acceptance against the new bars.

## 6. Fast And Reference Render Modes Are Both Path Traced

- **Issue.** Both fast and reference RTX render modes are path-tracing based; a fast-versus-reference comparison cannot be labelled rasterized versus path traced unless the fast lane is verified to rasterize. Raised September 12.
- **Assigned.** Arthur Perotti from September 28 (D-apmc5-194); Sarthak Baral before.
- **Task cards.** G1-27 sensor and renderer alignment (owner Sarthak, reviewer Justin Wei; fixtures October 2, paired pilot October 16, production settings October 23). G1-18 render regression suite (owner Sarthak; design freeze was September 18, first implementation September 25). G1-14 validation renders. Plan section 3.1 is the governing rule: retain the R2P identifiers, verify the actual renderer modes in the pinned installation, and call the comparison fast-renderer-to-reference-renderer unless the fast lane really rasterizes; the NVIDIA renderer documentation the plan links describes RTX Real-Time 2.0 and RTX Interactive as path-tracing based.
- **Current state.** The reference lane is pinned and verified: `src/dtlib/kitcontract.py` sets `RENDERER = "PathTracing"` and declares `/rtx/rendermode` for startup readback, and every v1.1 sidecar under `/data/shared/assets/jwst_inspect_scene_v1_1/validation_renders/` records `renderer: PathTracing`. No fast lane exists in the pipeline: `config/experiments/validation_renders_v1.yaml` has no render-mode knob, and `research/studies/render_fidelity_regression/experiments/golden_set_design.yaml` is `defined_not_executed`. The three modes the build offers are enumerated only in the demo director, `src/exts/dt.demo.director/dt_demo_director/director.py` (`RaytracedLighting` as RTX Real-Time, `RealTimePathTracing` as RTX Real-Time 2.0, `PathTracing` as RTX Interactive), and were timed together in `docs/methods/truescale_perf_sizing.json`. `docs/guides/isaac_sim_primer.md` section 7 currently asserts that the project's R2P comparison is between the rasterised mode and the path tracer, a statement no pipeline lane yet backs. Two constraints matter for the fix: `src/programs/kit_app.py` notes that the `/rtx-defaults` branch overrides `/rtx`, so a render mode written after startup is discarded without a diagnostic and the mode must be set at launch through the contract; and decision D-251 records that a Kit 107 session's settings widget offered only the real-time path tracer as its real-time mode, so mode availability must be verified per pinned build rather than assumed.
- **Status on October 14.** Closed. The paired pilot (`docs/findings/g1_27_paired_pilot_finding.md`, proof set `docs/notebooks/paired_replay_v1_full_65eb46`) flies one survey flight through a true rasterizer (`nvdiffrast_preview`), RTX Real-Time and the RTX path tracer, twice each: labels agree on at least 99.98 percent of pixels between the rasterizer and the path tracer and depth within 6 micrometres, so a fast-versus-reference comparison can now be labelled rasterized versus path traced. RTX Real-Time is reported as real-time, not as rasterized. The production settings and cost envelope stay with G1-27, due October 23.

### 6.1 Steps For Sarthak Baral

- **Verify the fast lane in the pinned container.** Launch the pipeline's Kit contract with `/rtx/rendermode` set to `RaytracedLighting` at startup, read it back, and record whether the mode is honoured on the pinned Isaac Sim build. Then establish that the lane rasterizes rather than accumulates: the `/rtx/pathtracing/spp` and `totalSpp` knobs must have no effect on the output, and a repeated identical frame must show no sample accumulation between frames. Keep the probe frames and their sidecars as the evidence.
- **Author the paired experiment.** `notebooks/experiments/render_fidelity_regression/paired_render_v1.py` with protocol `research/studies/render_fidelity_regression/protocols/paired_render_v1.md` and experiment record beside `golden_set_design.yaml`. The fast mode is a knob (`DT_FAST_RENDER_MODE`, documented default the verified rasterizing mode or, if none verifies, `RealTimePathTracing` with the comparison relabelled) recorded in every sidecar next to `renderer`, and the reference stays `PathTracing`. Same cameras, seeds, exposure, materials and hardware on both lanes, per G1-27 and G1-18.
- **Fix the prose now.** Until the verification lands, `docs/guides/isaac_sim_primer.md` section 7 reads fast-renderer-to-reference-renderer, and every report row, figure caption and G1-27 difference-attribution guide uses the same words. The R2P task identifiers stay.
- **Record the decision.** One `decisions.md` line naming the verified fast lane mode and what the comparison may be called.
- **Deliver on the card dates.** Paired sensor fixtures to Chi Chun Siu and Justin Wei October 2; pilot evidence October 16; production settings and cost envelope October 23.

### 6.2 Done When

- **Verified.** A retained probe shows the fast lane's mode as read back at startup and its behaviour under the sample knobs; the finding states rasterizes or does not.
- **Named.** The comparison label in prose matches the finding, and the sidecar schema carries the fast lane mode.

### 6.3 Measured Outcome, September 25

- **RTX Real-Time is selectable; an earlier entry here said it was not.** Writing `/rtx/rendermode` at launch is not enough on this build: with `/persistent/rtx/modes/rt/enabled` absent or declared false the live branch reports `RealTimePathTracing`, silently, however the mode is requested and whichever binding surface is used. Declared true at launch, the mode is held. The flag-absent row is job 6337's (proof set `paired_render_v1_full_784d72`), and the declared-false and declared-true rows are the run of record's, job 7746 (proof set `paired_render_v1_full_5f6d2a`), as they were in job 7737; the flag reads back as declared in every case, so it is honoured either way and simply decides whether the mode is offered.
- **What was wrong before.** The September 22 entry concluded the mode could not be selected. That rested on writing the setting alone, and it survived writing both carb branches and calling the build's own binding surfaces, which is why it looked like a build refusal rather than a missing flag. Recorded rather than dropped, because the register is where the reasoning lives.
- **The naming question is now answerable rather than answered.** The fast lane of the study is `RaytracedLighting` and the reference is `PathTracing`, and the contract declares the flag that lane needs. Under the two tests section 6.1 specifies, RTX Real-Time behaves like Real-Time 2.0: it moves its bytes across the sample ladder and differs between repeats, while at launch 128 the reference repeats byte for byte. Neither test can separate a rasterizer from a path tracer drawing one sample per pixel, so the comparison stays named fast-renderer-to-reference-renderer until something can.
- **Cost to know.** On a fresh shader cache every mode pays its first use: 392.7 s for the first RTX Real-Time probe, 256.5 s for Real-Time 2.0 and 261.0 s for the path tracer, against 29.8 to 38.9 s once warm (job 7746; 427.2, 275.9 and 280.0 s in job 7737).
- **Paired lanes measured in one job, on an unshared card.** Over the twelve retained validation views, job 7746, with no other process beside any lane: RTX Real-Time differs from the reference by a median of 10.54 of 255 over the colour channels, with 76.6 percent of pixels changed, and Real-Time 2.0 by 7.35 with 76.1 percent. In renderer time RTX Real-Time takes 0.150 s per view, Real-Time 2.0 0.143 s and the reference 2.540 s, so the two fast modes cost about the same; delivered frames take 0.68, 0.67 and 3.07 s. The difference concentrates on the mirror views and the sunshield close-up and nearly vanishes on `bus_detail`. Job 7737 ran on a shared card whose census differed between the two fast lanes, so its reading of RTX Real-Time as the faster fast mode is withdrawn, and its difference, averaged over the rgba buffer with a constant alpha, read a quarter low (8.01 and 5.62).
- **A build behaviour to pass on.** Replicator's `set_render_rtx_realtime()` moves the live mode to `RealTimePathTracing` even when RTX Real-Time is held; the viewport engine binding restores it. Anything selecting the lane through that helper alone gets Real-Time 2.0 silently.
- **Full finding:** `docs/findings/render_mode_naming_finding.md`, with the paired lane evidence that G1-27 and G1-18 consume.

### 6.4 Measured Outcome, September 28

- **Reassigned.** G1-27 render-lane and fixture work moved to Arthur Perotti on September 28 (D-apmc5-194); request 97 is superseded.
- **The issue's title holds for every RTX mode.** `raster_verdict_v1` read each lane's primary visibility from its GPU work under Nsight Systems, with the path tracer, Hydra Storm and nvdiffrast as controls that held. All four RTX modes the build offers (Real-Time Legacy, Real-Time 2.0, Interactive and Minimal), in 26 configurations of reconstruction, effects and shading, resolve primary visibility by ray generation; the RTX rasterizing plugin compiles only overlay shaders, and no renderer setting selects a rasterized G-buffer (Slurm job 8248, attempt `raster_verdict_v1__20260928T205909Z__apmc5__5db077`).
- **A raster lane exists outside Kit's RTX renderer.** Hydra Storm from the image's USD build and nvdiffrast in a pinned environment rasterize by their GPU work, so the R2P comparison the project names has one of them as its fast lane. `lane_fixtures_v1` certifies their geometry against the sensor contract and `raster_tradeoff_v1` measures their fidelity and cost against the path tracer.
- **Full finding:** `docs/findings/rasterized_lane_finding.md`.

## 7. Roman Source Is A 2015 Outreach Visualization

- **Issue.** The Roman source is a 2015 outreach visualization; its mirror span measures 14.8 percent over the published figure and other proportions deviate. Raised September 8.
- **Assigned.** Michal Maciejewski, Swapnil Daingade.
- **Task cards.** G1-25 target adapter and Roman mission validation (owner Swapnil, reviewer Seema; Michal owns target physics, Chenchen target taxonomy); G1-19 reconstruction drills; G1-02 for the dimension and repair report. Decision D-164 set the rule: normalise to the published deployed length, score each proportion gap through a `model_deviation` row with a measured expectation, and never uniformly rescale to hide it. Plan section 3.2 adds that a corrected model is a new version, never a retroactive claim that the original was exact.
- **Current state.** This is a disclosed limitation, not an open defect. `config/targets/roman/reference_dimensions.yaml` carries three `model_deviation` blocks (barrel front element over the published aperture, cross-axis width over the published deployed width, rear dish over the published diameter), each with `expected_m` and an explanation; `src/dtlib/dimensions.py` refuses a deviation block without both fields and excludes explained deviations from the best-fit scale. `config/targets/roman/validator_allowlist.yaml` records the converter artefacts carried as delivered. The package consumers use is `/data/shared/assets/digital_twin/roman_inspect_scene_v0_2/` (request `20260925T030128Z-digital_twin-roman_inspect_scene_v0_2-6663356b`, the relocatable release, in review on request 76), the same geometry as `/data/shared/assets/digital_twin/roman_inspect_scene_v0_1/`, which stays published and is superseded for consumers; each carries its `coordinate_frames.md`, and the deviations are unchanged. The proof sets are `docs/notebooks/roman_full_efc781/` and `docs/notebooks/target_swap_benchmark_full_efc781/`; the protocol is `research/studies/reuse_reproduction/protocols/target_swap_benchmark.md`. The source and model discrepancy card exists at `docs/findings/roman_source_discrepancy_card.md` (merged with request 65), ships in `/data/shared/assets/digital_twin/group1_handoff_20260925_r3/`, and is cited by `interface/v2/target_adapter_schema_v0.yaml`, merged with request 64.
- **Status on October 14.** The 2015 outreach source is retired. `roman_inspect_scene` v4 is built on the commissioning model NASA released in December 2025, converted as published (`roman_reference_model` v1) and scaled to the median of its published dimensions; its outline matches NASA's own animation by about 93 percent over a full turn (proof set `docs/notebooks/roman_release_gallery_v1_full_123731`). At that one scale two references still deviate and are reported, not rescaled (`docs/findings/roman_source_discrepancy_card.md`): the primary mirror at 2.12 m against the published 2.4 m, and the deployed width at 6.77 m against 4.4 m. The open question is narrower than before: whether the pixel-footprint and fault-severity bounds that depend on the mirror size need a corrected geometry, which Michal records by October 23.
- **Status on October 22.** A second account rebuilt Roman v4 and it reproduces (`docs/findings/g1_19_roman_replay_drill_finding.md`). The corrected-geometry decision on the 2.12 m mirror and 6.77 m deployed width against the published 2.4 m and 4.4 m is still Michal's, due October 23; no record of it exists yet.

### 7.1 Steps For Swapnil Daingade

- **Write the discrepancy card.** `docs/findings/roman_source_discrepancy_card.md`, generated from `reference_dimensions.yaml` and the scale validation the release gate wrote, listing each published figure, the measured model value, the gap and its explanation, with the artifact paths. Cite it from the G1-25 adapter tutorial and from the target adapter schema (section 3.1) so every consumer of Roman sees the deviations before using the asset.
- **Keep the disclosure on every surface.** Roman validation renders, the weekly report rows, the Group 2 data handoff and the Group 3 configurations all state that Roman proportions deviate from flight figures and are scored against the model's own measured extent.
- **Version, never patch.** If a corrected Roman geometry is ever built, it is `roman_inspect_scene_v0_2` with an impact record naming the affected renders, samples and checks; `v0_1` and its gate result stay as they are.

### 7.2 Steps For Michal Maciejewski

- **Decide whether correction is warranted.** The mirror span drives the pixel footprint versus range derivation in G1-23 and the observability rules in G1-24; measure the effect of the 14.8 percent gap on those derivations and record by October 23 (the G1-25 transfer-ready date) whether a corrected geometry version is needed for the mission benchmark or the disclosure is sufficient.
- **Look for a better source through G1-28.** A newer NASA Roman model is an acceptable input only with licence, retrieval date, bytes and hash recorded in the data plan and `release_provenance.yaml`; an unlicensed download is not.

### 7.3 Done When

- **The card exists** and is cited by the adapter tutorial, the schema and the handoffs.
- **The correction decision** is recorded in `decisions.md` with its measured basis.

## 8. Flight-Stage Attitude Is Constructed And The Early Roman Arc Is Unscored

- **Issue.** Flight-stage attitude is constructed geometric pointing, not recovered mission telemetry; the Roman transfer arc before September 5 exceeds the 100 m interpolation tolerance on the 6 hour ephemeris grid and is reported, not scored. Raised September 16.
- **Assigned.** Swapnil Daingade.
- **Task cards.** G1-10S epoch-driven environment module (owner Michal, reviewer Seema; Swapnil support; contract September 18, validation October 2, stable package October 9). G1-22 time, frame and astrodynamics reference validation (owner Michal, reviewer Haibin Zhang; reference contract September 25, accepted bundle October 2). G1-21 must classify the attitude as an engineering assumption. Decisions D-205 (flight physics validation gates every demo) and D-206 (Roman scored from September 5; finer fetch is the fix) govern.
- **Current state.** Both halves are knobs with evidence. Attitude: `config/experiments/flight_epoch_replay.yaml` constructs pointing from `TARGET_RA_DEG`, `TARGET_DEC_DEG` and `ROLL_DEG` inside the elongation windows `JWST_ELONGATION_MIN_DEG` to `MAX` and `ROMAN_ELONGATION_MIN_DEG` to `MAX`; `config/experiments/flight_physics_validation.yaml` checks it under PV-05 (`SHIELD_SUN_ANGLE_MAX_DEG`). Interpolation: PV-04 uses `INTERPOLANT_TOLERANCE_M` (100 m) and `ROMAN_INTERPOLANT_FROM_TDB` (2026-09-05), whose note records the measured early-arc miss and names the finer Roman fetch as the fix. The protocol is `research/studies/lighting_epochs/protocols/flight_physics_validation_v1.md`; the proof set is `docs/notebooks/flight_physics_validation_full_4e0877/`; the ephemeris inputs are described by `research/studies/lighting_epochs/protocols/ephemeris_loader_v1.md` and live under the `EPHEMERIS_DIR` knob of `config/targets/jwst/target.yaml` at 6 hour cadence; the published stages are `/data/shared/assets/digital_twin/flight_stages_v3/`. The films already disclose the constructed attitude in their footer (report figure A12).
- **Status on October 14.** Roman now carries its real post-launch trajectory from NASA's flight solution in the commissioning model sources, with a nominal attitude; attitude is still constructed, not recovered telemetry. The flight-stage revision that uses the new trajectory is due October 23 under G1-10S.
- **Status on October 22.** No change this week: the flight-stage revision that uses Roman's real post-launch trajectory is due October 23 and no work on it is recorded; attitude remains constructed.
- **Status on October 29.** Flight stages v6 (`flight_stages/versions/v6`, published Oct 26) rebuild both stages on JWST v3 and Roman v5 from Horizons reconstructed and predicted vectors; attitude is still constructed, and the Roman revision on the commissioning model's flight solution is owed by Nov 6 under G1-10S.

### 8.1 Steps For Swapnil Daingade

- **Classify the attitude in the contracts.** In `mission_contract_v0.yaml` (section 3) the attitude is an engineering assumption with its construction rule stated: sunward transverse axis, boresight at the configured target inside the mission elongation window, roll knob. The G1-22 frame contract carries the same statement and the PV-05 check as its verification method. Nothing relabels constructed as recovered.
- **Survey recovered sources.** Record whether a recovered attitude source exists for either mission over the declared epoch span (JWST observing schedules would give pointing; Roman in transfer has none). If one is adopted later, it is a new `flight_stages` version with a new validation run, not an edit of v3.
- **Fetch the finer Roman arc when the early arc is needed.** Re-run the ephemeris fetch for Roman at a step finer than 6 hours over the pre-September-5 transfer, print the source URL and retrieval time, record bytes and sha256 in the manifest, and re-run `notebooks/experiments/lighting_epochs/flight_physics_validation.py` in a new attempt so PV-04 scores from the arc start. Decide by October 2 (the G1-22 bundle) whether any consumer needs the early arc; if none does, the "reported, not scored" wording stays and the decision says so.
- **Keep the wording.** Every artifact that shows the early Roman arc or the attitude carries the disclosure until the validation run says otherwise.

### 8.2 Done When

- **The contracts** classify the attitude as an assumption with its rule and check.
- **PV-04** either scores the full Roman arc from a finer fetch with a proof set, or a dated decision records that no consumer needs it before the next fetch.

## 9. Presentation Lighting Must Stay Out Of Mission Renders

- **Issue.** Presentation lighting (gallery fill light, per-view exposure) is recorded in every render sidecar and must stay out of mission training and evaluation renders. Raised September 9.
- **Assigned.** Seema Kavatkar, Chenchen Shen.
- **Task cards.** G1-04 mission-lighting extension (owner Michal, reviewer Sarthak): split the historical camera-facing validation lighting and gallery fill into clearly marked diagnostic presets; acceptance says no undeclared fill light enters a mission case. G1-06 must add a separately named mission-lighting check with a deliberately broken fixture; G1-14 and G1-27 consume the result. Plan section 3.1 separates mission physics, controlled scientific variations and presentation images in every manifest; decisions D-074 (per-view `validationSun` variants and per-view exposure) and D-182 (camera-invisible gallery dome fill, `DT_GALLERY_FILL_INTENSITY`, recorded in every sidecar, radiometric renders untouched) describe the two presentation choices.
- **Current state.** The three physical presets are data in `config/targets/jwst/lighting_presets.yaml` and `config/targets/roman/lighting_presets.yaml`; their calibrated exposures are in `interface/v1/lighting_exposure_v1.json`. Each release sidecar (`capture_sidecar_v2`) records `renderer`, `variant` and an `exposure` block with `mode`, `scope`, `ladder`, `tonemap_op` and the auto-exposure flag, which is how the per-view choices are visible today. The gallery renders behind report figures A2, A3, A6 and A7 record `gallery_fill_intensity` in `docs/reports/weekly_status/assets/2026-09-17/figures_manifest.json`. Two gaps: no sidecar field names the render category, so a consumer must infer presentation from the presence of a fill or a variant; and no tracked source in the package defines `DT_GALLERY_FILL_INTENSITY` (searched `src/`, `tools/`, `notebooks/`, `config/`, `sbatch/`), so the gallery fill was authored outside the tracked package and its knob has no auditable call site.

- **Status on October 8.** Closed with request 153, merged October 7: `render_category` is in the capture sidecar contract with mission, variation and presentation values, a mission export refuses presentation light, and the gallery fill is authored by `capture_suite` as a presentation layer that matches the layer-fill baseline on all six views (job 12138, D-apmc5-531; full-mode validation 6 of 6, D-cshen-005). The separately named mission-lighting acceptance check is left to the G1-06 named checks of requests 167 and 168.

### 9.1 Steps For Chenchen Shen

- **Add the category to the contract.** Propose `render_category` in the sidecar schema (`capture_sidecar_v3`) and in `interface/v2/`, with the plan's three values: `mission_physics`, `controlled_variation`, `presentation`. Any render with a fill light, a per-view sun variant or a per-view exposure is `presentation`; a mission render carries time, sun vector, intensity, tone mapping and exposure per the G1-04 acceptance.
- **Categorize the presets.** Each preset in `config/targets/<target>/lighting_presets.yaml` gains a `category`; the `validationSun` variants and the gallery fill are declared as diagnostic presets rather than living only in decision entries.
- **Hand the rule to consumers.** Group 2 (Chi Chun Siu, Arturo M. Gamboa) receives the category rule with the G1-04 October 2 handoff; Justin Wei receives the immutable evaluation presets October 16.

### 9.2 Steps For Seema Kavatkar

- **Gate it.** With Sarthak, add a named check to the release gate (`notebooks/experiments/reuse_reproduction/release_gate_v1.py`, knobs in `config/experiments/release_gate_v1.yaml`) that refuses a mission-category render carrying a fill light, a sun variant or per-view exposure, and a deliberately broken fixture that must fail. Under G1-06 a skipped required check blocks publication.
- **Track the gallery fill.** Locate the code that authored the gallery renders, bring it into the package (`tools/` or `src/programs/`) with `DT_GALLERY_FILL_INTENSITY` read at its call site with its documented default, and record the move in `decisions.md`; until then the figure manifest is the only record of the knob.
- **Audit existing handoffs.** Confirm that no sample handed to Group 2 or Group 3 to date was rendered under the gallery fill or a per-view variant without being labelled presentation; list any such sample in the finding.

### 9.3 Done When

- **Every sidecar** carries `render_category`; the gate refuses a mislabelled mission render and its broken fixture fails.
- **The gallery fill knob** has a tracked call site.

## 10. Glare Consistency Margin Is Thin

- **Issue.** The glare consistency margin is thin: the v1.1 gold-to-aluminium ratio passes on 0.80 of its 1.0 stop allowance, so the tolerance is not tightened until the measured-optics comparison (G1-11S) reports. Raised September 5.
- **Assigned.** Arthur Perotti, reassigned from Michal Maciejewski.
- **Task cards.** G1-05 MDL material library (owner Michal, reviewer Seema; target-specific audit September 25). G1-11S measured-optics library v2 (owner Michal, reviewer Sarthak; Seema records the inclusion decision; September 21 to October 23; comparison report to Yi-wei Liu and Justin Wei October 16; Arthur decides inclusion October 23). G1-06 release gate. The scripted-baseline and safety gates are not touched by this item, but the glare check is a release-gate dimension, so any tolerance change re-runs the gate.
- **Current state.** The tolerance is the knob `GLARE_RATIO_TOL_STOPS` (1.0 stop) with `GLARE_HIGHLIGHT_LEVEL` and `GLARE_REVIEWERS_MIN` in `config/experiments/release_gate_v1.yaml`; the classes are `GLARE_NUMERATOR_CLASSES` and `GLARE_DENOMINATOR_CLASSES` in `config/targets/jwst/target.yaml`; the measurement is `src/dtlib/glare.py` (schema `glare_review_record_v1`, linear-light means only under the Linear tonemap) run by section 10 of `notebooks/experiments/reuse_reproduction/release_gate_v1.py`. The ratified expectation is the sealed v1.1 record at `records/milestones/m2_weeks_01_06/execution/interface/glare_review_record.json`, which `target.yaml` names as `GLARE_BASELINE_RECORD`; the measured ratio and its margin are quoted in the September 17 r2 report's G1-05 row from that record. The material grounding is `config/targets/jwst/measured_materials.yaml` (gold from the `Au_Johnson` table, aluminium from `Al_McPeak` and `Al_Mathewson`, roughness knobs). Two loose ends: the notebook's inline default for `GLARE_BASELINE_RECORD` points at `config/targets/<target>/glare_baseline_record.json`, which exists for neither target, so the check works only through the JWST target-layer override; and `config/targets/roman/target.yaml` declares the glare classes but no baseline record, so the Roman gate reports the ratio as not measurable until a certified Roman release ratifies one. G1-11S has no protocol or experiment record yet under `research/studies/materials_radiometry/`.

- **Status on September 25.** The thin margin was an artefact of the instrument, not of the materials. Four findings, each with its evidence, merged with request 63 on September 25:
  - **Estimator.** The gate compared a median of per-render ratios spanning about 19 stops across presets; it now pairs each lit render with the same render of the baseline within its lighting preset (`GLARE_ESTIMATOR=stratified_paired_log2`, `src/dtlib/glare.py`), the median per-render ratio reported beside it.
  - **Tolerance.** The 1.0-stop bar had passed a 0.57-stop change, so `GLARE_RATIO_TOL_STOPS` is to tighten to three times the largest stratum noise floor the G1-11S runs measure (D-apmc5-017 and D-apmc5-019; derivation `tools/derive_glare_tolerance.py`). It settled at 2.013e-3 stops, the largest over the runs a validity rule in code admits: every noise-arm launch on record and none started degraded (D-apmc5-034, corrected by D-apmc5-041; `records/runs/materials_radiometry/derivations/glare_gate_tolerance_v3.json`). The tolerance moved from 1.0 stop to 2.013e-3 stops on measured noise.
  - **Renders.** The September 13 chain (`jwst_full_df5f3d`) shipped validation frames composed without `topology_repairs.usdc`, `mli_and_truss_v1.usda`, `bus_surface_v1.usda` and `physics_v1.usda`, which its own package composes. `validation_renders_v1` now composes the measured layers, and `release_gate_v1` renders every shipped frame from the packaged root and checks every sidecar names it (D-apmc5-016). The wall-clock of that chain is recorded as lost to an undetected failure (D-apmc5-018).
  - **Baseline.** The sealed v1.1 record's renders came from the week 5 candidate, which omits `bus_surface_v1.usda` while the record carries the v1.1 root digest; rendering that exact stage under its own 6.0.1 container still missed the record by 0.017 stops, with the spacecraft bus a median 0.70 stops brighter at equal pixel counts. The record is retired as a reproduction target and the baseline re-certified from the published package measured in its own job (D-apmc5-015, asset request `20260924T142556Z-digital_twin-jwst_glare_baseline_v1_1-3f68cf44`). The gate now renders the certified package twice beside the candidate in the same job (`GLARE_BASELINE_PACKAGE`), so the baseline cannot go stale. The published v1.1 `validation_renders/` are the week 5 frames and do not describe the v1.1 root; they stay as sealed history.
  - **Result.** The re-run chain (attempt `target_build_v1__20260924T031004Z__apmc5__959e27`, jobs 6626, 6629, 6678, proof set `docs/notebooks/jwst_full_959e27_r2`) is green 7/7; GATE-06 pairs v1.2 with the certified v1.1 package at -7.8e-5 stops with the package's own repeat at -1.6e-4, both inside the 2.013e-3 stops tolerance, and the sealed record stage at -8.08e-3 falls outside it. Roman now names its certified package the same way, so the pending `roman_glare_baseline_v1` request is no longer needed.
  - **G1-11S.** The run of record (job 6804, acceptance 7/7, proof set `docs/notebooks/measured_optics_v2_full_d16dc6`) merged with request 63 with the tolerance it derives; the proposed inclusion record awaits the October 23 decision, and this section stays open until then.
- **Status on October 10.** The follow-up run with an accumulating anchor (job 13130, request 189, `docs/reports/g1_11s_measured_optics_comparison.md`) measures the repeat at about 1e-5 stops and the 512-sample anchor 0.061 to 0.121 stops from the 128-sample reference, so the protocol's rule re-derives 0.363 stops (`records/runs/materials_radiometry/snapshots_20261010/glare_gate_tolerance_v5_candidate`). The gate keeps 2.013e-3 stops for its same-sample comparison until the October 23 decision (D-apmc5-593); the choices are set out in the report.
- **Status on October 14.** The comparison report is with the Benchmark team. The owner proposal on adopting the measured-optics library and the re-derived tolerance is due October 16 and the decision October 23; until then the gate keeps its same-sample tolerance.
- **Status on October 22.** The owner proposal merged with request 209 on October 14 (`docs/reports/g1_11s_measured_optics_comparison.md` section 13): keep the gate at 2.013e-3 stops and state the 0.363-stop convergence term beside any cross-sample claim, and keep v2 as an experiment with v1.1 the frozen benchmark material. The inclusion decision is Arthur's on October 23; the run's inclusion record stays `pending_owner` until Seema records it.

### 10.1 Steps For Arthur Perotti

- **Record the hold.** One `decisions.md` line: the glare tolerance stays at its knob default until G1-11S reports; a tolerance change is a versioned bar change that re-runs the release gate.
- **Start G1-11S on schedule.** Michal authors `research/studies/materials_radiometry/protocols/measured_optics_v2.md`, the experiment record beside `measured_materials_v1.yaml`, and `notebooks/experiments/materials_radiometry/measured_optics_v2.py`: paired renders of v1 and v2 materials with identical cameras, light, exposure, seeds and hardware; repeated reference renders to establish the noise floor; gold, aluminium and the Roman silver model where supported; measured inputs distinguished from fitted parameters.
- **Decide inclusion October 23.** From the October 16 comparison report, record whether v2 materials enter the frozen benchmark; an unaccepted improvement stays an experiment and never silently replaces the frozen material. If the comparison justifies a tighter glare tolerance, change the knob default in `release_gate_v1.yaml`, record the decision, and re-run the gate on the release candidate.
- **Close the loose ends.** Have the notebook's inline default for `GLARE_BASELINE_RECORD` point at the same sealed record the target layer names, or make the target layer the only source; ratify a Roman glare baseline at the first certified Roman release and add `GLARE_BASELINE_RECORD` to `config/targets/roman/target.yaml`.
- **Bound the frame-equivalence repeat.** `dtlib.glare.frame_equivalence` passes a frame when its worst-pixel difference from the baseline is no larger than the certified repeat's, and nothing bounds the repeat, so a noisier repeat would widen the band against the protocol's rule that a noisier instrument fails. The gate's baseline record likewise sets `within_tol` whenever every frame has a repeat. Add a knob bounding the repeat's worst pixel, with its default from measured repeats (Roman 211a9a exact at 0.0, JWST 959e27 at most 10 eight-bit levels), and a test of the baseline-record branch, which no run has taken yet. Both change the gate's logic, so they land with the October 9 Roman run, which re-gates Roman; until then the Roman verdict is unaffected, because its repeat is exact, and JWST's rests on its estimator.

### 10.2 Done When

- **The hold** is a recorded decision, and G1-11S has a protocol, an experiment record and a proof set.
- **The inclusion decision** is recorded October 23 and the gate has re-run under whatever tolerance it names.
- **The repeat bound** is a knob with a measured default, the baseline-record branch has a test, and the October 9 Roman gate runs under both.

## 11. Fault Pack Asset Waits On Sealed Render Buffers

- **Issue.** Fault pack v2 merged with request 148 and its scenes are published as `jwst_anomaly_scenes` v1, but the `fault_pack` v2 asset is held: the pack reduces 2,599 render buffers (24.0 GB) that the sealed scene records do not carry, and the records pool had 15.9 GB free on October 5, so a rerun from sealed records (job 10892) finds no pairs (D-apmc5-524). Raised October 5; open item OI-08.
- **Assigned.** Arthur Perotti, Chenchen Shen.
- **Task cards.** G1-24 (October 23 full pack, November 6 freeze), G1-12S.
- **Current state.** The pack run of record `g1_24_fault_pack_v2__20261005T152350Z__apmc5__e9d130` is sealed under `records/runs/semantics_zones_anomalies/` with the sha256 of every buffer it read; its stage card is `config/fault_pack_v2/stages/pack.yaml`.

### 11.1 Steps For Arthur Perotti

- **Seal the buffers.** Obtain records-pool room for 24.0 GB, seal the render buffers with the scene records through `tools/seal_attempts.py`, rerun the pack from sealed records and confirm it reproduces the pairs of e9d130.
- **Publish.** Request `digital_twin/fault_pack` v2 with `REPRODUCE.json` naming the sealed records.

### 11.2 Steps For Chenchen Shen

- **Review.** Check the pack's family table and gates against the published scenes and file issues before the request.

### 11.3 Done When

- **`fault_pack` v2** is current under `/data/shared/assets/digital_twin/fault_pack/` and a rerun from sealed records reproduces its pair count.

## 12. Anomaly Labels Carry Render Noise And A Tear Shading Gap

- **Issue.** Path-traced renders are not bit-reproducible on this build: a clean re-render of the flagship matched 82 of 346 RGB buffers byte for byte while agreeing on 315 of 315 observability verdicts (D-apmc5-519), so a label at its contrast threshold carries render-noise uncertainty. The cut film around each tear shades differently from healthy film over a patch larger than its opening, so a detector trained on difference images would learn the meshing defect. The flagship's LWIR run of record predates the leaf rule, and craters have no sourced mirror temperature. Raised October 5; open item OI-17.
- **Assigned.** Arthur Perotti, Chenchen Shen.
- **Task cards.** G1-12S, G1-24.
- **Current state.** The gaps are named in `docs/findings/fault_pack_v2_anomaly_scenes_finding.md` section 6 and measured in the release's `labels/difference_audit.csv` and `labels/lwir_port_check.csv`.

### 12.1 Steps For Arthur Perotti

- **Leaf rule of record.** Rerun the combined flagship under the leaf rule so its LWIR verdicts become the run of record.
- **Tear shading.** Carry the healthy film normals onto the cut film, re-render the tear scenes and repeat the difference audit.
- **Version.** Assemble `jwst_anomaly_scenes` v2 keeping every v1 label id.

### 12.2 Steps For Chenchen Shen

- **Mirror temperatures.** Source mirror and bus temperatures for crater LWIR, or record the gap with its reason.

### 12.3 Done When

- **A v2 release** passes its overlay, difference and LWIR port checks with the leaf rule as the run of record and keeps every v1 label id.

## 13. Release Gate Contracts Name Superseded Releases

- **Issue.** The G1-06 named checks judge a release against the frozen mission contract and inspector specification. Mission contract v1.1 names JWST v1.1 and Roman v0.2, and inspector specification v1 is frozen on a Group 2 register that changed after the freeze, so GATE-09 is red on scene v2 and Roman v3 (D-sbaral-034, D-sbaral-035, D-sbaral-037). Raised October 7; open item OI-18.
- **Assigned.** Michal Maciejewski, Sarthak Baral.
- **Task cards.** G1-06, G1-21, G1-23.
- **Current state.** Draft requests 167 (gate wiring) and 168 (fixtures and checks) carry the checks; scene v2 passes 3 of 5 and Roman v3 2 of 4 judged, failing telemetry schema and mission frames in both.
- **Status on October 10.** The refreeze landed with request 176 and the gate and its proof with request 190 (`docs/findings/gate09_proof_finding.md`). Roman v3's full-mode run of record (job 12719) passes 4 of 4 judged checks; JWST v2's (job 13041) passes 4 of 5, `mission_frames` failing because main writes the component subtree overlay in crate encoding since a5755698, so its rebuilt root names `component_subtrees.usdc` where the published root names `component_subtrees.usda`, with identical USD content. Published v2 judged directly passes 5 of 5 (D-apmc5-594). The done-when holds for Roman; for JWST the section stays open until the G1-19 drill at 1472c82f, the commit v2 names, is judged by the named checks.
- **Status on October 11.** JWST v2 rebuilt at canonical main 4e3c3bc7 with the overlay in the text encoding v2 was built with (`DT_SUBTREE_OVERLAY_FILE=component_subtrees.usda`) passes 5 of 5 named checks and 9 of 9 gate criteria, its rebuilt root byte identical to the published root (jobs 13249 and 13285, attempt b9880e, D-apmc5-602). The done-when holds for both targets and the section is closed.

### 13.1 Steps For Michal Maciejewski

- **Refreeze.** Freeze `interface/v2/inspector_spec_v1_1.yaml` on the current register with its camera fixtures, and issue the mission contract revision naming JWST v2 and Roman v3.

### 13.2 Steps For Sarthak Baral

- **Prove the gate.** Rerun the named checks on scene v2 and Roman v3, run the gate in test mode and full mode, and merge requests 167 and 168 with the proof run.

### 13.3 Done When

- **GATE-09** passes on scene v2 and Roman v3 in a full-mode gate run of record.

## 14. Render Regression Check Has Not Followed The Releases

- **Issue.** The automatic image-regression check works on the twelve JWST v1.1 views it was built for, but it has no reference images for the current JWST v2 and Roman v4 scenes and the release gate does not call it, so an unintended change in rendered images would reach the other teams unnoticed. Applied to JWST v2 it flags every view, because exposure differs as well as scene. Raised October 10.
- **Assigned.** Sarthak Baral.
- **Task cards.** G1-18 render regression suite.
- **Current state.** `docs/reports/g1_18_render_regression_status.md` records the finding; the check is `src/dtlib/regression.py` with `src/programs/regression_check.py` and `config/regression/golden_thresholds_v2.json`.
- **Status on October 22.** Closed October 20 (OI-19). Golden sets for JWST v2 (`render_regression_golden` v3) and Roman v4 (`roman_render_regression_golden` v2, re-locked with floors pooled across jobs) are published, and GATE-10 in `release_gate_v1` renders a regression arm of the candidate and refuses the canary; the gate runs of record pass on both releases (`docs/findings/g1_18_golden_sets_gate10_finding.md` section 6a).

### 14.1 Steps For Sarthak Baral

- **Plan.** Write the plan for reference sets on JWST v2 and Roman v4 at matched exposure by October 16.
- **Reference sets.** Build and publish them by October 23.
- **Wire.** Make the check a required release gate criterion with a rejecting fixture.

### 14.2 Done When

- **Gate.** The release gate runs the regression check on JWST v2 and Roman v4 against published reference sets and refuses a deliberately changed fixture.

## 15. Only One Lighting Condition Per Telescope Is Reachable In Flight

- **Issue.** Measured against the mission contract's shield-to-Sun limit, one lighting preset per telescope is reachable in flight (JWST `sunshield_backlit`, Roman `grazing_relief`). The same Sun azimuth and elevation were authored for both telescopes, so one preset name means a different lighting situation on each. Evaluation lighting must be settled before the production renderer settings of October 23. Raised October 14.
- **Assigned.** Michal Maciejewski.
- **Task cards.** G1-04 scene lighting, G1-27 renderer alignment.
- **Current state.** The measurement is recorded in Michal's October 14 session log `agent_logs/2026-10-14T110916-0700__mmaciejewski__claude-code__preset-sun-geometry-check.md`; the presets are `config/targets/jwst/lighting_presets.yaml` and `config/targets/roman/lighting_presets.yaml`, the limit `interface/v2/mission_contract_v1_3.yaml`.
- **Status on October 22.** Closed October 20 (OI-20) with `docs/handoffs/notices/g1_04_evaluation_lighting_notice.md` and the per-target regime records `data/calibration/evaluation_lighting_jwst.json` and `_roman.json`; the production settings candidate `config/render/production_settings_v1.yaml` cites it. The exposure question it raised continues in section 18.

### 15.1 Steps For Michal Maciejewski

- **Handoff.** Share the measurement with Justin and the delivery owner and draft the evaluation-lighting handoff by October 16.
- **Naming.** Name each telescope's presets by the lighting situation they produce, per telescope.

### 15.2 Done When

- **Handoff.** A published evaluation-lighting handoff names the flight-reachable conditions per telescope, and the G1-27 production settings cite it.

## 16. The JWST Rebuild Command Does Not Run As Written

- **Issue.** A member rebuilt JWST v2 from its code and got the published result, 15 of 16 deterministic files identical and `physics_v1.usda` differing only in two declared provenance lines, but only after adding five steps the recorded command does not contain. Until the command runs as written, reproduction from a clean copy is not documented. Raised October 11.
- **Assigned.** Swapnil Daingade (G1-19 owner from October 14).
- **Task cards.** G1-19 reconstruction drills, G1-29 runbook and release reproduction.
- **Current state.** The drill protocol is `research/studies/reuse_reproduction/protocols/jwst_replay_drill_v1.md` and the comparison tool `tools/compare_rebuilt_package.py`; the drill finding is a draft and the handoff is under review.
- **Status on October 22.** Closed October 20 (OI-21): JWST v2 rebuilt from the documented command of `docs/findings/g1_19_jwst_reconstruction_drill.md` section 7 with no addition and reproduced (job 23028); a second account's expanded replay followed with request 200 and the Roman replay with request 231. The release records' own entry points still need four additions; that continues in section 19.

### 16.1 Steps For Swapnil Daingade

- **Command.** Fold the five additions into the recorded command or `docs/guides/reproduce_shared_assets.md`, and rerun the comparison on the sealed copy.
- **Handoff.** Complete the review and hand the result to Seema by October 16; the Roman rebuild follows October 23.

### 16.2 Done When

- **Rebuild.** A member rebuilds JWST v2 from the documented command with no addition, and the comparison reports it reproduced.

## 17. Inspector Floodlights Change The Mission Scene's Validation Images

- **Issue.** In the mission scene the inspector's floodlights change a median 17.7 percent of healthy JWST pixels against the release scene, and the cause is not yet explained, so the mission scene's validation images cannot yet be compared directly with the release images. Raised October 13.
- **Assigned.** Sarthak Baral.
- **Task cards.** G1-14 validation renders, G1-08 inspector.
- **Current state.** A validation set of `mission_scene` v3 (144 frames over every telescope and damage combination at 12 views) is built on Sarthak's branch from `notebooks/experiments/reuse_reproduction/mission_scene_validation_v1.py`; it is not yet requested.
- **Status on October 22.** Closed October 20 (OI-22): `mission_scene_validation` v1 is published and `docs/findings/g1_14_mission_scene_validation_finding.md` section 6 explains the effect as a sampling bias of the default 128-sample render (-3.8 percent of the lit surface at 128 samples, -0.6 percent at 512, -0.1 percent with the firefly filter and denoiser off), not light the lamps take away.

### 17.1 Steps For Sarthak Baral

- **Publish.** Push the branch and open the request with its proof set by October 16.
- **Explain.** Render the same views with the floodlights off to isolate their effect, and state the mechanism in the finding.

### 17.2 Done When

- **Published.** The mission scene validation set is published and its finding explains the floodlight effect.

## 18. Evaluation Images Are Mostly Black Under The Flight Lighting

- **Issue.** Under each telescope's only flight-reachable preset at the calibrated exposure, at least 75 percent of the spacecraft pixels are exactly zero in 8 of 12 JWST views and 7 of 12 Roman views of the shipped validation renders (7 and 7 of the golden sets), so an evaluation split rendered this way carries many near-black views. Roman's `mirror_closeup` is black in every arm.
- **Assigned.** Sarthak Baral, with Michal Maciejewski.
- **Task cards.** G1-27 renderer alignment, G1-04 scene lighting.
- **Current state.** Request 233 (draft): `docs/findings/g1_27_production_settings_finding.md` sets the firefly filter off, the denoiser on and 128 samples, records exposure as open, and fixes the `HdrColor` capture defect in `src/programs/capture_suite.py`; `tools/frame_audit.py` reads every frame's spacecraft pixels. Sealed attempts `dab8a4` and `4e2b79` (`flight_epoch_replay`) and `228b5a` (`lane_explainer_v1`) captured `HdrColor` beside rgb, so their 8-bit frames may be linear.
- **Status on October 29.** Request 233 merged Oct 25 with the capture defect fixed. `evaluation_exposure_v1` (D-sbaral-047, jobs 28856 JWST v4 and 28857 Roman v5, both green) shows exposure acting as a pure scale of `HdrColor`: the dark views are unlit, not underexposed. Settings and evaluation lighting records repinned to v4 and v5 (D-sbaral-046); draft request 287 carries the final settings manifest. The choice among the three options is still open; due Nov 6.

### 18.1 Steps For Sarthak Baral

- **Measure.** Compare per-view calibration, a longer exposure for the flight preset and `HdrColor` delivered beside rgb on the 12 views of each target with `tools/frame_audit.py`.
- **Publish.** Record the choice in `config/render/production_settings_v1.yaml` and merge request 233 by October 23.
- **Audit.** List any published asset built from attempts `dab8a4`, `4e2b79` or `228b5a` and republish it if its 8-bit frames are linear.

### 18.2 Steps For Michal Maciejewski

- **Contract.** Confirm the chosen exposure leaks no scene truth to a deployed controller (G1-27 acceptance) and add it to the evaluation lighting notice.

### 18.3 Done When

- **Exposure.** The published production settings name an evaluation exposure, and `tools/frame_audit.py` on the flight-preset validation views of both targets shows the spacecraft no longer pure black on most of its pixels in most views.

## 19. The Recorded Rebuild Command Does Not Run As Written On A Member's Grant

- **Issue.** Both releases reproduce when a second account rebuilds them, but each `REPRODUCE.json` entry point needs four additions on a member's 6-slice grant: 6 slices where the launcher requests 4, `DT_LOOKDEV_RENDER_WORKERS=2`, `DT_RELEASE_CAPTURE_WORKERS=1` and a sizing plan in place of the `<plan.json>` placeholder. Roman v4's record names commit `7ff0fc93` while its stages ran at `d39a6555`, `fe647c6b`, `92a37e98` and `7ff0fc93`.
- **Assigned.** Swapnil Daingade and Seema Kavatkar.
- **Task cards.** G1-19 reconstruction drills, G1-29 runbook and release reproduction.
- **Current state.** `docs/findings/g1_19_jwst_replay_drill_finding.md` and `docs/findings/g1_19_roman_replay_drill_finding.md` section 7 list the defects; the launcher is `sbatch/run_pipeline.sbatch`.
- **Status on October 29.** The consolidated bundle `group1_handoff/versions/20261029` (Swapnil Daingade, published Oct 29) carries rebuild drills of JWST v4 (job 28870) and Roman v5 (job 28871) from their `REPRODUCE.json` entry points unchanged on twelve slices: every deterministic file identical; Roman shows a derived-against-source depth difference up to 0.0514 m on under 1 percent of pixels in 5 of 12 views, to be explained by Sarthak Baral. Open until the G1-13 final release's entry point runs the same way; due Nov 6.

### 19.1 Steps For Swapnil Daingade

- **Launcher.** Make the slice request and worker defaults fit a member's 6-slice grant and write the sizing plan beside the attempt.
- **Record.** Record every stage's commit in the release's `REPRODUCE.json`.

### 19.2 Steps For Seema Kavatkar

- **Runbook.** Fold the corrected command into `docs/guides/reproduce_shared_assets.md` and the consolidated bundle, and check the G1-13 release record against it before November 6.

### 19.3 Done When

- **Rebuild.** A member runs the G1-13 final release's recorded entry point unchanged on a 6-slice grant and the comparison reports it reproduced.

## 20. The Measured Lighting Source's Licence Is Undecided

- **Issue.** Every file derived from `env_lighting` carries "pending license review": 455 of 456 files in JWST v2 and 452 of 453 in Roman v4. With the release-clearance setting both releases fail `licences_are_disposed` and nothing else.
- **Assigned.** Seema Kavatkar, with Sarthak Baral.
- **Task cards.** G1-28 provenance, licensing and custody.
- **Current state.** Request 228 (draft): `docs/findings/g1_28_listing_and_licence_checks_finding.md` adds `manifest_lists_each_file_once` and `licences_are_disposed` to GATE-09; `DT_GATE_ALLOW_PENDING_LICENCE` defaults to 1 and is set to 0 at release clearance.
- **Status on October 29.** Request 228 merged Oct 24. Seema Kavatkar's review on Oct 29: refractiveindex.info is CC0; the NASA SVS star maps embed a Gaia DR2 credit under CC BY-NC 3.0 IGO; TSIS-1 HSRS carries no licence statement; branch `skavatkar/g1-28-licence-source-review` splits the environment-lighting provenance, no request yet. Waiting on LASP's data policy and the owner's answer on whether the planned uses are non-commercial; decisions by Nov 4.

### 20.1 Steps For Seema Kavatkar

- **Decide.** Review the source and terms of `env_lighting` at the October 23 source review, record the licence in both `release_provenance.yaml` files and send the decision to every delivery owner.

### 20.2 Steps For Sarthak Baral

- **Verify.** Merge request 228 after review and rerun the provenance check with `DT_GATE_ALLOW_PENDING_LICENCE=0` on both releases.

### 20.3 Done When

- **Clearance.** The provenance check with the release-clearance setting passes on JWST v2 and Roman v4.

## 21. Final Scene Assembly Has Not Started

- **Issue.** G1-13's assembly was planned for October 19 to 23 and has not started, and the October 23 content candidate lacks the full fault pack, the complete damage set and the Roman transfer-ready package, with the November 6 freeze two weeks away.
- **Assigned.** Arthur Perotti and Swapnil Daingade.
- **Task cards.** G1-13 final scene release, G1-24 fault pack, G1-25 target adapter.
- **Current state.** The current releases (JWST v2, Roman v4, `mission_scene` v3, `jwst_anomaly_scenes` v3) are published and pass their checks; no final scene candidate exists.
- **Status on October 29.** Still not started one week before the freeze. The current inputs are JWST v4, Roman v5, inspector v3, damaged scenes v3 and the core fault pack v2; `mission_scene` v3 composes JWST v2, Roman v4 and inspector v2, all retired this week, so the other teams' final data depend on G1-13 landing Nov 6.

### 21.1 Steps For Swapnil Daingade

- **Assemble.** Build the final scene candidate from the current published releases and the October 23 content this week.

### 21.2 Steps For Arthur Perotti

- **Freeze plan.** Fix the version lock and contents list for November 6 and schedule the release check, golden set and validation set behind the assembly.

### 21.3 Done When

- **Candidate.** A final scene candidate passes the release check, with its golden set and validation set, before November 6.

## 22. No Flights Recorded Near The Inner Survey Zones

- **Issue.** No inspector encounter near the inner survey zones has been recorded since the October 8 report, so the keep-out rules there are untested before the November 6 compatibility review.
- **Assigned.** Chenchen Shen.
- **Task cards.** G1-03 labels and zones.
- **Current state.** `label_zone_contract` v1_r4 is published with its zone fixtures.
- **Status on October 29.** Label and zone contract version 2 published Oct 26 (D-apmc5-733), re-derived on inspector v3; still no recorded encounter near the inner survey zones; due Nov 5.

### 22.1 Steps For Chenchen Shen

- **Record.** Record two encounters near the inner survey zones and judge them against the zone fixtures, or reset the date with the delivery owner by October 28.

### 22.2 Done When

- **Flights.** Two recorded encounters near the inner survey zones receive the correct inside, on and outside verdicts from the zone checks.

## 23. Downstream Teams Could Treat Approximate Assets As Validated

- **Issue.** The faculty ethics review flagged that other teams may treat our approximate simulation assets as validated physical models. Of the mission contract's 12 modelled processes, 3 rest on real reference data, 7 are engineering assumptions and 2 are drawn from stated ranges; of its 42 quantities, 5 are real references, 23 engineering assumptions, 3 randomized and 11 configuration. No process is validated against flight data, and the scenes look realistic.
- **Assigned.** Arthur Perotti, with Seema Kavatkar.
- **Task cards.** G1-21 mission and fidelity contract, G1-16 documentation.
- **Current state.** `docs/handoffs/notices/g1_21_fidelity_and_use_limits_notice.md` (October 22) states, per current release, the basis and check of every modelled process, every open or explained rendering effect, the geometry and material deviations and the contract's ten exclusions, and asks every result to name release, renderer settings and lighting regime. It is not yet linked from the existing notices or guides. The frozen contract's `damaged_target` scenario still names `jwst_anomaly_scenes` v1 while v3 is current.
- **Status on October 29.** The notice ships inside `group1_handoff/versions/20261029/notices`; on main 9940b27a none of the 13 notices under `docs/handoffs/notices` nor the 7 guides under `docs/guides/v2` links it, and the mission contract is still v1.3; links by Nov 2, refreeze with G1-13 Nov 6.

### 23.1 Steps For Arthur Perotti

- **Send.** Send the notice to Justin Wei, Chi Chun Siu, Yi-wei Liu and Crystal Huang and record each acknowledgement in its Recipients section.
- **Refreeze.** Refreeze the mission contract at the G1-13 release naming `jwst_anomaly_scenes` v3 and the Roman geometry decision, and cite the notice from its exclusions.
- **Release.** Add a fidelity statement linking the notice to the final scene release README.

### 23.2 Steps For Seema Kavatkar

- **Link.** Link the notice from the claim-boundary or limits section of every notice under `docs/handoffs/notices/` and every guide under `docs/guides/v2/` by October 28.
- **Bundle.** Add it to the consolidated handoff bundle (G1-29) and `docs/handoffs/group1_evidence_index.md`, and re-issue it with each release that changes one of its rows.

### 23.3 Done When

- **Carried.** Every notice and v2 guide links the fidelity notice, the Benchmark and Autonomous Inspection owners have acknowledged it, and the final scene release README and the refrozen contract cite it.

## 24. Regression Check Not Yet Under Production Settings Or On The Mission Scene

- **Issue.** The faculty ethics review flagged incomplete image-regression validation. `render_regression_golden` v3 (JWST v2) and `roman_render_regression_golden` v2 (Roman v4) guard the released telescopes in the release gate, but were captured with the firefly filter on, which `config/render/production_settings_v1.yaml` turns off; `mission_scene` v3 and the final scene have no golden set. Separately, renders of unchanged Roman v4 in separate jobs differ by up to 6.75e-04 MAPD on `mirror_specular/bus_detail` (up to 40 levels on 26.5 percent of pixels between the golden captures of jobs 23835 and 24678) while in-job repeats differ by at most one level on 0.45 percent of pixels; the pooled floors absorb it and its cause is unidentified.
- **Assigned.** Sarthak Baral, with Arthur Perotti.
- **Task cards.** G1-18 render regression, G1-27 renderer alignment.
- **Current state.** `docs/findings/g1_18_golden_sets_gate10_finding.md` section 4a records the per-job residual; the golden set notebook is `notebooks/experiments/render_fidelity_regression/golden_set_design.py` with knobs `config/experiments/golden_set_design.yaml`, packaged by `tools/package_golden_set.py`.
- **Status on October 29.** No re-lock this week; the golden sets still carry the firefly filter the merged settings candidate turns off, and no final or mission scene has a golden set; due Nov 6.

### 24.1 Steps For Sarthak Baral

- **Re-lock.** Re-lock both golden sets under the published production settings within a week of their publication and re-run the deliberate-change fixtures through the gate.
- **Mission scene.** Lock and package a golden set for `mission_scene` v3.
- **Residual.** Bisect the Roman cross-job residual (driver state, shader cache, scene load order) and record its cause or bound in the G1-18 finding.

### 24.2 Steps For Arthur Perotti

- **Final scene.** Require the final scene's golden set in the G1-13 release gate on November 6.

### 24.3 Done When

- **Covered.** Golden sets for JWST v2, Roman v4 and the mission scene are locked under the published production settings, the gate refuses each deliberate change and passes an unchanged scene on all three, and the Roman cross-job residual has a recorded cause or bound.

## 25. Damaged Scenes Still Shade The Cut Film Differently

- **Issue.** In `jwst_anomaly_scenes` v3 the replacement patch cut around each perforation and tear still shades differently from healthy film, the OI-17 gap of October 10 recurring, so a detector trained on the scenes could learn the patch instead of the damage. Raised October 25 (D-apmc5-685).
- **Assigned.** Arthur Perotti, Chenchen Shen.
- **Task cards.** G1-12S anomaly variants, G1-24 fault pack.
- **Current state.** `defect_confirmation_v1` (job 26136, record `records/runs/semantics_zones_anomalies/defect_confirmation_v1__20261025T203908Z__apmc5__c2da6e`) requires a detection to beat the patch's own windows and stay inside the footprint, which removed five perforation detections a looser rule had counted; the scenes were not rebuilt for the core fault pack v2.

### 25.1 Steps For Arthur Perotti

- **Decide.** By November 3, decide whether the damaged scenes are rebuilt before the November 6 freeze or the limitation is recorded in the fault pack's notice.

### 25.2 Steps For Chenchen Shen

- **Rebuild or record.** If rebuilt, rerun the defect confirmation on the new scenes and republish the core pack's visual half; otherwise add the patch-shading limit to the pack README and the fidelity notice.

### 25.3 Done When

- **Patch.** Either the damaged scenes are republished with the patch shading within the healthy film's own variation, or the fault pack and the fidelity notice state the limitation.

## 26. Work By Assignee

- **Arthur Perotti.** Sections 4 and 10: settle G1-08 ownership and reference design, repair and execute the inspector experiment, hand off the specification September 25 and the validated asset October 2; record the glare hold, start G1-11S, decide inclusion October 23. Also approves the sealing request in section 5 and the ownership lines section 2 asks for.
- **Chenchen Shen.** Sections 3 and 9: coordinate the four specification drafts and author the adapter schema with Swapnil; the G1-24 fault taxonomy by September 25; the `render_category` contract and preset categories.
- **Seema Kavatkar.** Sections 3 and 9: the G1-28 evidence index, G1-23 completeness review, G1-25 package review; the mission-lighting gate check and fixture with Sarthak, the tracked gallery fill knob, the handoff audit.
- **Michal Maciejewski.** Sections 5 and 7: sealing request and four findings that pass the layout gate; the Roman correction decision by October 23 and any better source through G1-28. Supplies the G1-23 content to section 3 and the G1-11S work to section 10.
- **Sarthak Baral.** Section 6: verify the fast lane in the pinned container, author the paired render experiment, fix the R2P prose, deliver fixtures October 2. Co-owns the gate check in section 9.2 and the G1-18 regression suite the September 19 report lists as unwritten.
- **Sections 11 to 13 (October 8).** Arthur Perotti and Chenchen Shen: the fault pack publication and the anomaly scene realism pass; Michal Maciejewski and Sarthak Baral: the contract refreeze and the GATE-09 proof run.
- **Sections 14 to 17 (October 14).** Sarthak Baral: the regression check catch-up and the mission scene validation set with the floodlight explanation; Michal Maciejewski: the evaluation-lighting handoff and the Roman corrected-geometry decision in section 7; Swapnil Daingade: the rebuild command and the drill handoff.
- **Sections 18 to 22 (October 22).** Sarthak Baral and Michal Maciejewski: the evaluation exposure; Swapnil Daingade and Seema Kavatkar: the recorded rebuild command; Seema Kavatkar and Sarthak Baral: the lighting licence; Arthur Perotti and Swapnil Daingade: the final scene assembly; Chenchen Shen: the survey-zone flights.
- **Sections 23 and 24 (October 22 revision 2, ethics review).** Arthur Perotti and Seema Kavatkar: carrying the fidelity and use limits notice with every release; Sarthak Baral and Arthur Perotti: the regression check under production settings, on the mission scene and the final scene, and the Roman cross-job residual.
- **Swapnil Daingade.** Sections 7 and 8: the Roman discrepancy card and versioning rule; the attitude classification in the contracts, the recovered-source survey, the finer Roman fetch decision by October 2. Supplies the G1-25 content to section 3.
- **Section 25 (October 29).** Arthur Perotti decides rebuild or record by Nov 3; Chenchen Shen reruns the defect confirmation or records the limit. Sections 18 to 24 keep their owners, with Sarthak Baral added to section 19 for the Roman depth difference and Swapnil Daingade owning section 19's final-release drill as the new G1-29 owner.


## 27. Closure Record

Section 9 closed on October 7, 2026. A closure line reads: date, section, evidence path, weekly report that carried it.

The G1-18 design freeze landed with request 66 and the G1-11S run of record with request 63, both on September 25. The G1-07 and G1-25 handoff landed with request 65 on September 24. Its bundles supersede one another in turn: the first bundle `/data/shared/assets/digital_twin/group1_handoff_20260924/` (request `20260924T180254Z-digital_twin-group1_handoff_20260924-19a31da3`), whose receipts describe the publisher's load of the Roman stages; `group1_handoff_20260924_r2/` (request `20260924T222550Z-digital_twin-group1_handoff_20260924_r2-073728c6`); `group1_handoff_20260924_r3/` (request `20260924T232816Z-digital_twin-group1_handoff_20260924_r3-182bf9f3`, published 16:28); `group1_handoff_20260925/` (request `20260925T032850Z-digital_twin-group1_handoff_20260925-b49b2b0e`, published 20:28), which carries the accepted receipts; its revision 2, `group1_handoff_20260925_r2/` (request `20260925T114837Z-digital_twin-group1_handoff_20260925_r2-220f247c`), with the frozen files as they stand after the review round; revision 3, `group1_handoff_20260925_r3/` (request `20260925T122155Z-digital_twin-group1_handoff_20260925_r3-17173649`), the same files with the G1-03 contract after its second review; revision 4, `group1_handoff_20260925_r4/` (request `20260925T132623Z-digital_twin-group1_handoff_20260925_r4-44e01a63`), the same files with the G1-03 contract after its third review, which states its clearance in the gate's own terms, and each companion's publication request recorded; revision 5, `group1_handoff_20260925_r5/` (request `20260925T165843Z-digital_twin-group1_handoff_20260925_r5-6c0a856c`), which adds the G1-05 material ranges and the H-01 and H-03 change notices of request 81; and revision 6, `group1_handoff_20260925_r6/` (request `20260925T173014Z-digital_twin-group1_handoff_20260925_r6-c3f112b5`), with the G1-25 adapter schema pointing at the G1-03 contract on request 78 and the G1-25 and G1-23 sign-off rules; and revision 7, `group1_handoff_20260925_r7/` (request `20260925T182731Z-digital_twin-group1_handoff_20260925_r7-6b37cb6a`), with the G1-05 draws from per-parameter streams, the re-issued adopted records and the mission contract v1.1 citing the re-executed proof set of request 81; and revision 8, `group1_handoff_20260925_r8/` (request `20260925T235331Z-digital_twin-group1_handoff_20260925_r8-2c5c3eea`), with the G1-05 materials of job 7555, the Roman solar-cell lower bound decided by its render check and every floor including a 512-sample anchor. Section 7 stays open until the correction decision is recorded (October 23); the schema citing the Roman card merged with request 64.

- **2026-10-20, section 14, OI-19 render regression (G1-18):** `/data/shared/assets/digital_twin/render_regression_golden/versions/v3` and `/data/shared/assets/digital_twin/roman_render_regression_golden/versions/v2`, with GATE-10 gate runs of record green on JWST v2 and Roman v4 and the canary refused (`docs/findings/g1_18_golden_sets_gate10_finding.md` section 6a, requests 222, 229 and 230). Weekly report: `docs/reports/weekly_status/2026-10-22_group1_weekly_status.md`.
- **2026-10-20, section 15, OI-20 evaluation lighting (G1-04, G1-27):** `docs/handoffs/notices/g1_04_evaluation_lighting_notice.md` with `data/calibration/evaluation_lighting_jwst.json` and `_roman.json`, merged with request 222. Weekly report: `docs/reports/weekly_status/2026-10-22_group1_weekly_status.md`.
- **2026-10-20, section 16, OI-21 rebuild command (G1-19, G1-29):** JWST v2 rebuilt from the documented command with no addition (job 23028, `docs/findings/g1_19_jwst_reconstruction_drill.md` section 8); the second-account replays followed with requests 200 and 231. Weekly report: `docs/reports/weekly_status/2026-10-22_group1_weekly_status.md`.
- **2026-10-20, section 17, OI-22 floodlight effect (G1-14, G1-08):** `/data/shared/assets/digital_twin/mission_scene_validation/versions/v1` with `docs/findings/g1_14_mission_scene_validation_finding.md` section 6, merged with request 210. Weekly report: `docs/reports/weekly_status/2026-10-22_group1_weekly_status.md`.
- **2026-10-14, section 6, fast and reference render modes (G1-27, G1-18):** `docs/findings/g1_27_paired_pilot_finding.md` with the proof set `docs/notebooks/paired_replay_v1_full_65eb46`: a true rasterizer, RTX Real-Time and the path tracer give the same labels and depth on one survey flight. Weekly report: `docs/reports/weekly_status/2026-10-14_group1_weekly_status.md`.
- **2026-10-11, section 13, OI-18 release gate contracts (G1-06, G1-21, G1-23):** the contract refreeze merged with request 176, the gate and its Roman proof with request 190, and the JWST run of record with request 195 (`docs/findings/gate09_proof_finding.md`). Roman v3 (job 12719, attempt 4e69be) passes 4 of 4 judged named checks and 9 of 9 criteria; JWST v2 (jobs 13249 and 13285, attempt b9880e, proof set `docs/notebooks/jwst_full_b9880e`) passes 5 of 5 and 9 of 9; each rebuilt root is the published root byte for byte (D-apmc5-594, D-apmc5-599, D-apmc5-602). Section 13 is closed. Weekly report: pending.
- **2026-10-10, section 12, OI-17 anomaly label realism (G1-12S, G1-24):** `/data/shared/assets/digital_twin/jwst_anomaly_scenes/versions/v2`, published 2026-10-10 17:46 UTC (request `20261010T174610Z-digital_twin-jwst_anomaly_scenes-v2-701c16bd`, merged with request 185), and `/data/shared/assets/digital_twin/fault_pack/versions/v3` on its scenes, published 18:03 UTC (request `20261010T180318Z-digital_twin-fault_pack-v3-3b1ea849`, merged with request 186). The tear and perforation films carry the host normals and pass the leak gate, the flagship's labels carry a repeat verdict across launches, the leaf rule is the LWIR run of record with 38 of 38 windows reproduced, and crater LWIR is sourced at both ends of the CP3 bracket (`docs/findings/jwst_anomaly_scenes_v2_finding.md`, `docs/findings/fault_pack_v3_finding.md`). The done-when asked for every v1 label id: 67 of 70 carry to the same damage and the 3 retired ids are the combined scenes' not-drawn segment-figure rows, listed in `labels/retired_label_ids.csv` (D-apmc5-583, D-apmc5-584). Section 12 is closed. Weekly report: pending.
- **2026-10-08, section 11, OI-08 fault pack asset (G1-24):** `/data/shared/assets/digital_twin/fault_pack/versions/v2`, published 2026-10-09 01:28 UTC (request `20261009T012809Z-digital_twin-fault_pack-v2-b72ab57c`, merged with request 174). The 2,599 render buffers are sealed as five snapshots under `records/runs/semantics_zones_anomalies/snapshots_20261008/<run>__buffers`, and the rerun from sealed records (job 12546, attempt 27662c) reproduces e9d130's 376 pairs with every buffer digest matching (`docs/findings/fault_pack_v2_anomaly_scenes_finding.md` section 5). Section 11 is closed. Weekly report: pending.
- **2026-10-08, section 5, OI-03 physics experiments (G1-08, G1-22, G1-23, G1-26):** findings for microgravity, force and attitude with the step ladder, deployment and thermal optics under `research/studies/inspector_physics/findings/` and `research/studies/materials_radiometry/findings/`, citing sealed records and listed in `docs/handoffs/group1_evidence_index.md`, merged with request 172. Section 5 is closed. Weekly report: pending.
- **2026-10-08, section 4, G1-08 October 2 half:** `docs/findings/inspector_microsat_v2_v6_acceptance.md` accepts the published inspector (candidate 10, `inspector_microsat/versions/v2`) on all five G1-08 items, merged with request 176; the inspector subtree is composed at the contract standoff in every combination of `mission_scene/versions/v2` (request 175, `docs/findings/mission_scene_v2_finding.md`). Section 4 is closed. Weekly report: pending.
- **2026-10-07, section 9, OI-05 render categories:** request 153, gallery fill job 12138 (D-apmc5-531). Weekly report: `docs/reports/weekly_status/2026-10-08_group1_weekly_status.md`.
- **2026-10-07, OI-02 pre-fix re-gate (G1-06, G1-14):** request 152, run of record job 11451 at 11 of 11, proof set `docs/notebooks/prefix_regate_v1_full_2fbea1`; all five flagged packages are superseded, so no version is owed (D-sbaral-022, D-sbaral-027). Weekly report: `docs/reports/weekly_status/2026-10-08_group1_weekly_status.md`.
- **2026-10-05, G1-12S and G1-24 anomaly scenes:** `/data/shared/assets/digital_twin/jwst_anomaly_scenes/versions/v1`, published from sealed records at commit be51c7be (request 148, D-apmc5-520); the `fault_pack` v2 asset stays open in section 11. Weekly report: `docs/reports/weekly_status/2026-10-08_group1_weekly_status.md`.
- **2026-09-26, recipient sign-off and consumer receipts:** removed as completion conditions by the owner rule that publication completes a task or handoff (D-apmc5-133); the frozen contracts' recipient rows record distribution only (D-apmc5-134). This closes risk R-SIGNOFF and open item OI-01 and moves the published G1-21 contract, the G1-03 contract revision 4, the observatory demo (H-01a) and the H-01 scene and adapter to done. Weekly report: `docs/reports/weekly_status/2026-09-26_r3_group1_weekly_status.md`.
- **2026-09-25, section 3, G1-21, G1-23 and G1-25 frozen versions, and the G1-24 taxonomy:** `interface/v2/mission_contract_v1.yaml`, `interface/v2/inspector_spec_v1.yaml` with `interface/v2/pixel_footprint_v1.csv`, and `interface/v2/target_adapter_schema_v1.yaml`, merged with request 76. The G1-24 taxonomy, `config/targets/jwst/fault_registry.yaml` with `src/dtlib/fault_registry.py` and `src/programs/fault_inject.py`, is handed off with the same request; its status is `taxonomy` until we freeze and publish its values with the October 2 pilot. All of them are published for Groups 2 and 3 in `/data/shared/assets/digital_twin/group1_handoff_20260925_r6/`. With them the JWST gate at the package self-containment definition, green 7 of 7 (job 7234, proof set `docs/notebooks/jwst_full_959e27_r3`, D-apmc5-066). Section 3 is closed. Weekly report: pending.
- **2026-09-25, section 3, G1-28 evidence index:** `docs/handoffs/group1_evidence_index.md` and `.csv`, generated by `tools/build_evidence_index.py` from `config/evidence/task_card_map.yaml` with `tests/test_evidence_index.py`, merged with request 67 at 04:27. Weekly report: pending.
- **2026-09-25, G1-18 design freeze and first implementation:** `docs/methods/render_regression_design_v1.md`, `config/regression/golden_thresholds_v2.json`, `src/dtlib/regression.py`, `src/programs/regression_check.py` and `docs/handoffs/render_regression_suite/README.md`, with the run of record `docs/notebooks/golden_set_design_full_3e2b03` (job 7135, acceptance 9 of 9, D-apmc5-058), merged with request 66 at 02:20. Published beside it: `/data/shared/assets/digital_twin/render_regression_golden_v2`, `resnet50_imagenet1k_v1_weights` and `render_regression_suite_validation_v2` (job 7142, eight cases as designed); sealing the validation under the records tree is the custodian's step. Weekly report: pending.
- **2026-09-25, section 10 tolerance finding (G1-06, G1-11S):** the glare gate tolerance of 2.013e-3 stops, `records/runs/materials_radiometry/derivations/glare_gate_tolerance_v3.json`, with the run of record `docs/notebooks/measured_optics_v2_full_d16dc6` (job 6804, acceptance 7/7) and the gate proof sets `docs/notebooks/jwst_full_959e27` and `jwst_full_959e27_r2`, merged with request 63 at 02:55. Section 10 itself stays open until the October 23 inclusion decision. Weekly report: pending.
- **2026-09-24, section 3, G1-21, G1-23 and G1-25 drafts:** `interface/v2/mission_contract_v0.yaml`, `interface/v2/inspector_spec_v0.yaml` with `interface/v2/pixel_footprint_v0.csv`, and `interface/v2/target_adapter_schema_v0.yaml`, with `src/dtlib/mission_contract.py`, `src/dtlib/inspector_spec.py` and their tests, merged with request 64 at 17:18. The frozen versions follow on request 76. Weekly report: pending.
- **2026-09-24, section 4, G1-08:** `/data/shared/assets/digital_twin/inspector_microsat_v2/` at v6 (request `20260924T214203Z-digital_twin-inspector_microsat_v2-0367f447`) with the proof set `docs/notebooks/inspector_microsat_v2_full_fb2b17_v6`, merged with request 61 (the notebook ran in job 6867, whose receiving-load step stopped on the container interpreter, so `sacct` records it FAILED; job 6870 re-ran that load through `/isaac-sim/python.sh` and wrote the final package), and the superseded candidate_04 proof set `docs/notebooks/inspector_microsat_v2_full_fb2b17_r4`, merged with request 58; contract and method page updated with request 65, merged September 24. This closes the issue that no inspector asset exists. The section 4.2 criteria are carried forward: the September 25 half, frozen jointly with G1-23, closes with request 76's `inspector_spec_v1.yaml`, and the October 2 half stays open under G1-08 and G1-09. Weekly report: pending.
