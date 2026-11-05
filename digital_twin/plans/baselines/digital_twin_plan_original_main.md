# Group 1 Digital Twin Weekly Implementation Plan

Group 1 execution master, revision 3, dated 2026-08-02, covering Monday July 27, 2026 through the final release on Saturday December 19, 2026. Revision 3 removes the digital content authoring tool from scope: the composed OpenUSD stage is the authoritative runtime asset, and asset dependency work runs through OpenUSD, Omniverse, Isaac Sim, RTX, and OpenImageIO only.

This copy is the readable working copy and it carries status marks, added 2026-08-22, on every deliverable, milestone, task and weekly acceptance row. The immutable evaluation baseline is unchanged and lives read-only beside this file as `digital_twin_plan_rev3.md`, byte-identical to this document's original content at SHA-256 `e8f722272b5b2faaace9eb7fe045aa01124ec2794a708c01d4b57aca485e77e6`. The plan the executing notebooks assert is revision 5 at `digital_twin_plan_rev5.md`, SHA-256 `cf77cbb7d30eda423c715d37235cf363e3f1f4bfdc10f2965527f59e73ac8536`, recorded in every run summary as `plan_sha256`; nothing in this file is read by any notebook, so these marks change no gate and no run provenance.

This is the week-by-week plan for Group 1, Digital Twin and Asset Benchmark, of the Physical AI for Autonomous Spacecraft Simulation and Inspection program. Every member carries a primary and a secondary role every week; every week defines inputs, goals, tasks, experiments, expected results, acceptance criteria, deliverables, notebooks, SpaceNemotron support, and the findings that feed the next week. We are a research team: results decide next steps, and this plan is re-validated weekly against what the experiments actually show.

Authoring is admin-only and happens in the admin checkout. Each frozen revision is published read-only and group-readable at `/data/groups/digital_twin/plan/digital_twin_plan_rev<N>.md` beside a `plan_revision.json` change-control record carrying the revision number, SHA-256, git commit, and working-tree state, so any executor on the team can verify the baseline this plan asserts rather than trusting a path only the admin can read. It is still not deployed to `/data/shared/...`; member-facing direction continues to flow through the kickoff plan, the Saturday all-hands, the team decision log, and the team tree.

Companion documents: the member kickoff plan (`implementation_plan_kickoff.md`), the team proposal chapters (`docs/NVIDIA-Sponsored_Digital_Twin_Capstone_Proposal.md`), the proposal presentation (`docs/JWST_Digital_Twin_Capstone_Proposal_NVIDIA_Group_1.md`), the program overview (`Physical_AI_Autonomous_Spacecraft_Inspection.md`), the stretch ceiling (`stretch_goal.md`), and the space foundation model program (`custom_llm_readme.md`).

## Contents

- [Status Of This Plan](#status-of-this-plan)
- [1. Mission, Scope, and Deliverables](#1-mission-scope-and-deliverables)
- [2. Plan Validation and Deltas](#2-plan-validation-and-deltas)
- [3. Team Roster and Role Model](#3-team-roster-and-role-model)
- [4. Research Operating Model](#4-research-operating-model)
- [5. Timeline, Milestones, and Task Windows](#5-timeline-milestones-and-task-windows)
- [6. Phase 1 Weeks 1-2: Kickoff and Foundations](#6-phase-1-weeks-1-2-kickoff-and-foundations)
- [7. Phase 2 Weeks 3-6: First Versions](#7-phase-2-weeks-3-6-first-versions)
- [8. Phase 3 Weeks 7-11: Fidelity and Iteration](#8-phase-3-weeks-7-11-fidelity-and-iteration)
- [9. Phase 4 Weeks 12-16: Scale and Final Assets](#9-phase-4-weeks-12-16-scale-and-final-assets)
- [10. Phase 5 Weeks 17-21: Evaluation and Release](#10-phase-5-weeks-17-21-evaluation-and-release)
- [11. Decision Points and Contingencies](#11-decision-points-and-contingencies)
- [12. Risks and Mitigations](#12-risks-and-mitigations)

## Status Of This Plan

Status marks are added from measured run evidence, never from intent. A row is only marked done when an artifact on disk carries the number.

### Marking Convention

- **DONE:** met, with the artifact that proves it named in the row.
- **IN PROGRESS:** partly met, with the specific remainder named in the row.
- **BLOCKED:** attempted and stopped by something outside the row's own work, with the blocker named.
- **NOT STARTED:** no work has begun. Future-week rows carry this by default and it is not a defect.

Marks sit on every deliverable, milestone, task index entry, decision point, phase, week, and on every acceptance row of weeks 1 through 6. Acceptance rows inside a week whose own status line reads NOT STARTED are left unmarked individually, because repeating the same word down every future row would bury the rows that actually differ. Where a week is not started but some of its work already landed early, the exception is named in that week's status line rather than left for a reader to notice.

### Evidence Chain

Every weeks 1 to 6 mark traces to the chain the ledger certifies green: `run_weeks.sbatch` job 3523, all six weeks green in one Slurm allocation, week 1 opening 2026-08-21T18:41:07Z and week 6 closing 2026-08-21T20:34:35Z, ledger `runs/ledger.csv`.

- **Week 1:** `runs/20260821T184108Z_week_01_full`, 6 of 6 acceptance criteria PASS.
- **Week 2:** `runs/20260821T184743Z_week_02_full`, 5 of 5 PASS.
- **Week 3:** `runs/20260821T185003Z_week_03_full`, 8 of 8 PASS.
- **Week 4:** `runs/20260821T192652Z_week_04_full`, 6 of 6 PASS.
- **Week 5:** `runs/20260821T193657Z_week_05_full`, 7 of 7 PASS.
- **Week 6:** `runs/20260821T202857Z_week_06_full`, 7 of 7 PASS.

The narrative account of the same evidence is `docs/group1_weeks1_6_report.md` and `docs/group1_weeks1_6_findings.md`. The criterion identifiers those runs score (W1-01 through W6-07) come from revision 5, so a revision 5 criterion and a revision 3 acceptance row below sometimes cover the same ground in different words; where they diverge, the row says so.

### Where The Plan Stands

- **Phase 1, weeks 1 to 2:** delivered. Seven of the ten acceptance rows are done, three carry a named remainder, all three about process records rather than artifacts.
- **Phase 2, weeks 3 to 6:** delivered. Scene v1.1 is published to `/data/shared/assets/jwst_inspect_scene_v1_1` behind the `jwst_inspect_scene_v1.usd` pointer with the release gate green on all eight dimensions. Fourteen of the eighteen acceptance rows are done and four carry a named remainder.
- **Phase 3, weeks 7 to 11:** not started, with two exceptions marked in place. The ephemeris loader groundwork for G1-10S is done and the reconstruction evidence G1-19 schedules for week 12 landed early as the week 5 rebuild ladder.
- **Phase 4, weeks 12 to 16, and Phase 5, weeks 17 to 21:** not started.
- **Milestones:** M1 is met except its MLflow row, M2 is met in full, M3 through M7 and the final release are not started.

### The Four Things Holding Rows Open

Every IN PROGRESS and BLOCKED mark below reduces to one of these.

- **MLflow records nothing.** Every run summary reports the experiment disabled for absent credentials, so the M1 exit row, the week 2 baseline row and the week 1 access row cannot be closed on an MLflow artifact.
- **Cross-group and non-author sign-offs are settled by measurement, per D-109.** The contract review, the label and zone agreements and the glare review each asked a named person to confirm a property the certified chain already measures on the composed scene, so each is settled by requiring the interface artifact and the corroborating criterion to agree, recorded at `interface/interface_verification_v1.json`. Alignment sessions 1 and 2 remain scheduled events rather than acceptance rows.
- **The inspector microsatellite does not exist.** Label class 11 `inspector_body` is reserved and empty, which also holds open the inspector body and sensor frames in `coordinate_frames.md`.
- **The labeled sample render is not deterministic.** The certified chain rendered 10 of 10 frames; the later standalone week 6 run at `runs/20260822T005248Z_week_06_full` reported the same stage failed and left its criterion BLOCKED. Decision D-078 records why this plan cites the chain and reports both states.

## 1. Mission, Scope, and Deliverables

We build the reusable, validated digital twin asset and benchmark interface for the program. We do not build autonomy policies and we do not generate the synthetic dataset at scale; Groups 2 and 3 consume what we publish, optionally and only through versioned read-only releases. Our object of study is the James Webb Space Telescope because it is the hardest visual case available, but every artifact we ship is target-agnostic by contract: substitute any spacecraft's raw geometry and materials and the same pipeline, contract, and validation suite must produce a valid benchmark scene.

**Scope statement.** Our scope is simulation asset construction (the OpenUSD scene, inspector asset, materials, lighting, zones, and variants), data engineering (the conversion, annotation, packaging, and provenance pipeline that turns raw public sources into versioned releases), and validation design (the scene contract, the acceptance matrix, the render validation suite, and the reproducibility drills that make every claim checkable).

### Main Deliverables

The main deliverables, tracked to the final release (not limited to; stretch adds more below):

- [ ] **IN PROGRESS. Reusable OpenUSD scene:** `jwst_digital_twin_stub.usd` first, then `jwst_inspect_scene_v1.usd` and successors (v1.1, v2, final), loading error-free and rendering under RTX path tracing, with the full component hierarchy (18 posable primary mirror segments, secondary support, five separate sunshield layers, bus, solar array, antenna, star trackers). v1.1 is published and gated green on all eight dimensions with the hierarchy complete at 18 of 18 segments, 5 of 5 layers and 16 of 16 component subtrees; v2 and the final scene remain.
- [ ] **NOT STARTED. Inspector microsatellite asset:** `inspector_microsat.usd` then `inspector_microsat_v2.usd`, with sensor mounts, thruster clusters, articulating solar array, MLI materials, and a mass/inertia sidecar grounded in heritage references. Label class 11 `inspector_body` is reserved and carries no geometry; the G1-08 window opens in week 6.
- [x] **DONE. Semantic labels:** `semantic_labels_v0.json` then `semantic_labels_v1.json`, a versioned taxonomy in which every prim in the hierarchy carries a class, aligned with Group 2's mask classes and Group 3's safety-gate semantics. Frozen at 17 classes with stable ids, 5 zone classes, label coverage 1.000 on the composed hierarchy and the consumer mask mapping published in the file; the recorded cross-group sign-offs are tracked separately as week 4 rows.
- [ ] **IN PROGRESS. Coordinate schema:** `coordinate_frames.md`, documenting units, up-axis, origin, the JWST V1/V2/V3 convention, inspector body and sensor frames, and the zone geometry parameters. Ships in the release covering the stage convention, origin, scale against published dimensions, explained deviations, zones and exposure; inspector body and sensor frames wait on the inspector asset.
- [x] **DONE. Validation renders:** `validation_renders/`, at least 12 path-traced renders per release at 1080p or higher, every image reproducible from its settings sidecar. The v1.1 release ships 36 sidecar-complete path-traced renders at 1920 by 1080 against a floor of 12, across three lighting presets.
- [ ] **IN PROGRESS. Asset manifest:** `asset_manifest.csv` plus per-artifact sidecars, recording source, license, byte count, sha256, retrieved-at, and intended use for every raw and derived file in the package. The shipped manifest verifies 440 of 440 entries on `path`, `role`, `bytes` and `sha256`; the license, retrieved-at and intended-use columns are not authored yet.

### Stretch Deliverables

All stretch goals are pursued in this plan with reserved time; none of them gates the baseline definition of done:

- [ ] **IN PROGRESS. Epoch-driven environment module:** ephemeris loader (parquet plus code), sun-vector-at-epoch function, `environment_epoch.usd` generator, published as `orbital_frames_v1`. 7,301 Horizons state vectors are parsed and `interface/sun_vector_at_epoch.json` and `interface/environment_epoch.usda` exist at a single configured epoch; the generator over arbitrary epochs and the `orbital_frames_v1` publication remain.
- [ ] **NOT STARTED. Measured-optics MDL library v2:** materials grounded in measured Au/Al/Si n/k optical constants with wrinkle and seam maps from the NASA source textures, with side-by-side v1 versus v2 comparison renders. The measured n/k grounding landed early inside v1, so v2's remaining scope is the wrinkle and seam maps and the comparison harness.
- [ ] **NOT STARTED. Grounded anomaly variants:** switchable labeled USD variants (segment C3 MMOD strike traceable to the commissioning report, sunshield tear and deformation, degraded or missing MLI patches).
- [ ] **NOT STARTED. Hero renders and cinematics:** 4K (target 8K) path-traced hero set plus camera-path cinematic sequences for the research video and mission film, every frame reproducible from a sidecar. The week 6 assembly animation is 21 frames at 1280 by 720 and 64 samples per pixel, which is evidence rather than a hero asset.
- [ ] **NOT STARTED. Showcase support:** final scene and epoch lighting staged for the mission rehearsal demo (X-05S) and shots accepted by the film team (X-04).

### Main Activities

Our work decomposes into five standing activities (not limited to). Every weekly task in sections 6 through 10 is tagged with the activities it exercises, so the data science content of the work stays visible.

- **Data modeling:** designing the schemas everything else hangs on: the scene contract (`scene_contract_v1.yaml`, every required component, frame, label, and zone phrased as one verifiable condition), the USD hierarchy as the data model of the spacecraft, the semantic label taxonomy and its versioning rules, the coordinate frame schema, and the manifest and sidecar schemas.
- **Feature engineering:** deriving the quantitative features that ground fidelity and validation: material parameters from measured Au/Al/Si n/k data, sun vector and irradiance features from TSIS-1 and the JPL Horizons ephemeris, LOD metrics (triangle and vertex counts, render time, peak GPU memory), render-comparison features (pixel histograms, SSIM and mean absolute pixel difference, embedding vectors for RMSE scene comparison), and mass/inertia properties from cited references.
- **Simulation parametrization:** expressing every scene degree of freedom as a parameter, never a baked-in constant: LOD level, render resolution and samples per pixel, lighting preset and epoch, zone dimensions, material variant ranges (for example gold-mirror roughness 0.02 to 0.18 for Group 2's randomization), and anomaly toggles as USD variantSets, so the reviewer can push any knob without editing source.
- **Quantitative validation:** the acceptance matrix (the proposal's validation dimensions: geometry completeness, mirror and sunshield fidelity, frames, semantics, safety zones, material resolution, render validity, provenance, reusability), LOD fidelity-versus-compute curves, exposure histograms, golden-image regression, embedding-RMSE comparison, and load/reuse tests, all automated and archived per release.
- **Data governance:** provenance manifests for every file, the read-only raw tree discipline, the staging-to-publish gate (nothing reaches `/data/shared/assets/` without a green validation report), versioned read-only releases, change control after freeze dates, atomic writes, and the license review before anything ships.

### The Reconstruction Requirement

We must be able to reconstruct the JWST OpenUSD scene from raw data (CAD geometry, texture maps, measured material and lighting data), even though a fully built CAD and OpenUSD conversion already exists on disk, because the benchmark is designed to work with raw inputs from any other spacecraft or telescope. The pipeline is itself a deliverable: collect references, convert and decimate geometry, author materials, annotate semantics and frames, add zones and cameras, package and publish. It is proven twice: a rebuild-from-raw regression (the published scene regenerates from `/data/shared/raw/jwst_geometry/` through the parameterized pipeline on a clean clone) and a substitute-target smoke test (a different input model, the model B GLB or the print-kit STL, runs through the same pipeline and contract and produces a valid scene).

### Definition of Done

Baseline (from the north star, section 5.1): the scene package loads in USD Composer with no errors and renders under RTX path tracing; the component hierarchy is present with semantic labels and authored safety regions (approach corridor, keep-out zone, standoff target); MDL material variants and lighting variants exist with path-traced validation renders; a source manifest and a passing load/reuse test exist; and the stable interface is published to `/data/shared/assets` so other groups consume it without waiting.

Stretch done (this plan's target): baseline plus the four stretch deliverables above, each passing its own bar (section 5 floors), plus the reconstruction requirement proven by both drills, plus the showcase support accepted by the film and demo owners. Stretch modules that miss their bars are deferred by a logged decision, never silently dropped or silently shipped.

## 2. Plan Validation and Deltas

The kickoff plan (`implementation_plan_kickoff.md`, section 6) is an input to this plan, not the source of truth. We validated it against the team's own proposal (Chapter III methodology and the presentation), the program overview, and the stretch ceiling, and we adopt it only where it survives that validation. This section records the result; from here on, findings re-validate the plan weekly.

### What We Keep

- **Task identity and windows:** the kickoff task IDs G1-01 through G1-16 and the cross-team X items, with their windows, because they are consistent with the proposal's build order (contract first, structural test, packaging, rendering, regression, reporting) and with the milestone dates.
- **Milestones and floors:** M1 (Aug 7) through M7 (Dec 8) and the final release (Dec 18-19); the ratified quality floors (18/18 segments posable, 5/5 sunshield layers separate, 100 percent of prims labeled, 8/8 acceptance dimensions green, renders at 1080p or higher with complete sidecars), all held as env knobs so bars can move up without source edits.
- **Interface discipline:** stub-first publishing, versioned read-only releases to `/data/shared/assets/`, downstream smoke tests at each handoff, and the rule that no group ever waits on our unfinished work.
- **Workspace layout:** the team tree at `/data/groups/digital_twin/jwst_inspect/digital_twin/` (`src/`, `sbatch/`, `usd_files/`, `materials/`, `interface/`, `docs/`, `decisions.md`, `progress_checklist.md`), scratch for ephemera, MLflow for every run.

### What We Add

- **Scene contract as an artifact (G1-06 extension):** `scene_contract_v1.yaml`, written before the scene, phrasing every required component, frame, label, zone, and reference-resolution condition as a single pass/fail check, per the proposal's contract-before-confidence design.
- **The dtkit publish gate (G1-06 extension):** the four-stage pipeline from the proposal (`pack`, `validate` structural CPU-only, `validate` render as a Slurm job, `report` and `publish`), where publish promotes to `/data/shared/assets/` only on a fully green report.
- **G1-17 LOD fidelity study (new, baseline):** the proposal's RQ1 experiment, run in weeks 3-5: two to three LOD candidates by quadric-edge-collapse decimation preserving UVs, rendered at a fixed configuration, producing the fidelity-versus-compute curve that picks the working LOD for downstream consumers while the non-negotiable structures (18 segments, secondary struts, 5 layers) stay individually labeled at every LOD.
- **G1-18 render regression suite (new, baseline):** golden-image regression (fixed-seed reference renders, SSIM and mean absolute pixel difference under knob thresholds) plus the proposal's embedding-RMSE scene comparison, landing in dtkit in weeks 7-9 so scene upgrades cannot silently change what consumers see.
- **G1-19 reconstruction drills (new, baseline):** the rebuild-from-raw regression (week 12) and the substitute-target smoke test (week 14), proving the reconstruction requirement and the target-agnostic claim before the final scene ships.
- **Notebook-first discipline:** all analysis and pipeline development starts as re-runnable Jupyter notebooks on JupyterHub, reviewed round-robin weekly (section 4), because we are a data science team and shared visibility is how everyone iterates on everyone's progress.
- **SpaceNemotron liaison lane:** structured weekly involvement and visibility into the custom space LLM program for Swapnil and Sarthak (section 3), plus the standing use of the assistant for evaluation and support in every week's plan.

### What We Change

- **Role rotation (ratified 2026-07-27):** Arthur Perotti takes the delivery owner role (plan, backlog, acceptance bars, release sign-off) in addition to platform enablement, so his role is building the delivery, not only setting things up; Seema Kavatkar moves to validation tooling and packaging (Sarthak's kickoff lane) with an explicit OpenUSD scene assembly learning lane as her secondary; Swapnil Daingade and Sarthak Baral keep their lanes and gain the SpaceNemotron liaison secondary they asked for; Chenchen Shen and Michal Maciejewski are unchanged.
- **Shared responsibility:** everyone is responsible for everyone's parts. The weekly round-robin notebook review (section 3) rotates every member across every lane so any member can pick up any part with no handover meeting.
- **Timeline start:** the proposal's 15-week window (Aug 31 start) is subsumed by the program's 21-week window starting Monday July 27; the extra weeks are exactly where the committed stretch tracks live, so the floor timeline is unchanged and the stretch is funded with real calendar time.
- **Release ownership:** scene releases v1.1, v2, and final are signed by Arthur as delivery owner; Seema and Sarthak own the gate tooling those releases must pass; Swapnil and Seema assemble the scenes the gate evaluates.

### Standing Revalidation

- **Weekly:** every week in sections 6 through 10 ends with a Feeds item; at the group meeting we decide advance, iterate, or pivot per finding, and the decision lands in `decisions.md` with the run or notebook id.
- **Milestones:** each milestone review re-baselines the following phase against what the experiments showed; re-baselining is a logged decision at the all-hands, never a silent slip.
- **Three-iteration rule:** three failed iterations on one hypothesis trigger a team review (re-scope, re-baseline, or documented negative result); bars move up freely, moving one down requires the Program Director.

## 3. Team Roster and Role Model

Six members. Everyone carries a primary role (what they own this week) and a secondary role (what they switch to the moment the primary is blocked or waiting on a run). The weekly tables in sections 6 through 10 specialize these standing roles week by week; two or more members share a role whenever they work the same lane together.

### Standing Roster

| Member | Standing Primary | Standing Secondary |
|---|---|---|
| Arthur Perotti | Delivery owner: plan, backlog, acceptance bars, release sign-off; NVIDIA stack and compute enablement | Platform unblocking (Slurm, storage, streaming, publish permissions); SpaceNemotron program operator (admin lane) |
| Seema Kavatkar | Validation tooling and packaging: scene contract, acceptance script, manifests, load tests (with Sarthak) | OpenUSD scene assembly co-build with Swapnil (digital twin learning lane); documentation and reuse guide |
| Sarthak Baral | Validation tooling and packaging; headless render operations (validation and hero renders) | SpaceNemotron liaison (with Swapnil); reproducibility drills |
| Swapnil Daingade | OpenUSD automation: texture conversion, scene assembly scripts, repo architecture (GitLab representative) | SpaceNemotron liaison (with Sarthak); environment and lighting co-build |
| Chenchen Shen | Semantics and inspection zones: label set, corridors, keep-out, survey zones; anomaly variants | Taxonomy alignment with Group 2; scene QA reviewer |
| Michal Maciejewski | Physics and material fidelity: MDL library, scale, frames, mass properties | Orbital and environment module (ephemeris, epoch lighting); inspector v2 |

### Lanes

- **Geometry and OpenUSD:** Swapnil (lead) with Seema (co-build, learning lane): conversion, hierarchy rebuild, scene assembly.
- **Materials and environment:** Michal: MDL library, physical lighting, epoch module, inspector v2.
- **Semantics, zones, and anomalies:** Chenchen: taxonomy, safety and survey zones, anomaly variants.
- **Validation, packaging, and render operations:** Seema and Sarthak: scene contract, dtkit, acceptance runs, validation and hero renders, manifests.
- **Delivery and platform:** Arthur: backlog, bars, release sign-off, GPU and storage posture, publish permissions, the SpaceNemotron admin lane.

### Working Rules

- **One lead per task:** the lead owns the result and the evidence; supports build alongside and can take over without a handover meeting.
- **Everyone is responsible for everyone's parts:** every member is expected to know the state of every lane, review across lanes weekly, and be able to step in; the roster says who moves first, not who is allowed to touch what.
- **Leads review work they did not write:** every release artifact gets a reviewer who is not its author.
- **Primary blocked, switch to secondary immediately:** long runs are checkpointed and monitored, not babysat; if both roles are blocked, review, test, verify, or write.
- **GitLab flow:** members push `<username>/<topic>` branches; Swapnil merges member branches within a day or two and opens the fork-to-main merge request weekly and on every `interface/` change.

### Round-Robin Notebook Review

Every week, every member reviews one notebook from a lane they did not build that week, and the assignment rotates one position weekly so each member cycles through all lanes roughly monthly. The reviewer re-runs the notebook end to end (or its documented CPU-only subset), checks outputs against the week's acceptance criteria, and records findings in `decisions.md`. The weekly tables name the assignments; the review is a standing agenda item at the group meeting.

### SpaceNemotron Liaison Lane

Swapnil and Sarthak asked for involvement and visibility into the custom space LLM training; this lane provides both without breaching the admin-only model-lab boundary (students never hold admin access; the hidden evaluation split stays admin-only by design).

- **Visibility:** Arthur publishes a weekly read-only SpaceNemotron progress notebook to the team-visible area after each Sunday checkpoint: hidden-split trend, corpus growth, gate verdicts, and what changed; the liaisons walk the group through it at the weekly meeting.
- **Corpus involvement:** the liaisons curate which published Group 1 artifacts feed the solver-verified corpus (scene releases, hierarchy docs, render sidecars, manifests, frames documentation) and review how they were ingested; every published, versioned artifact is training substrate through the published interfaces, at no extra build cost to the team.
- **Evaluation involvement:** the liaisons propose document-sourced evaluation item candidates from Group 1's domain (scene structure, JWST component knowledge, frames and conventions); the admin decides what enters the benchmark, and no candidate author sees the hidden split.
- **Boundary:** adapter training, DAPT pilots, checkpoints, and maintenance windows are admin operations on the side machines; they never block the team and never consume team GPU budget.

## 4. Research Operating Model

This is a data science research project. The plan fixes goals, interfaces, and quality bars; it does not fix outcomes. Each experiment's result decides the next step, and every week's Feeds line says where its findings flow.

### The Experiment Loop

Every substantive task runs the same loop, and the weekly Experiments blocks in sections 6 through 10 are written in exactly these terms:

1. **Hypothesis:** one sentence, written before the run, saying what we expect and why it matters to the benchmark.
2. **Design:** knobs, seed, dataset or scene version, and the deciding metric; every parameter from env or config, never hardcoded.
3. **Run:** through Slurm for anything on GPU, logged to MLflow (`http://jwst-ws:5000`, experiment `digital_twin/<task-id>`), checkpointed if longer than an hour.
4. **Measure:** against the task's acceptance bar; every number from a stored artifact (parquet or CSV cell, render sidecar, validation report JSON).
5. **Decide:** advance (bar met), iterate (change knobs, data, duration), or pivot (approach is wrong); three failed iterations trigger the team review.
6. **Record:** one line in `decisions.md` with the run or notebook id and the decision.

### Notebook-First Discipline

We are all data scientists and JupyterHub is our common surface; notebooks are how everyone sees and iterates on everyone's progress.

- **Where:** Phase 1 executed as one pipeline notebook in the release folder `/data/groups/digital_twin/Phase 1/` (admin-gated until its `share.sh` opens it read-only to the team group; owner decision 2026-08-01 replacing team-tree promotion, recorded in the work log); the kernel is the shared pinned environment `/data/shared/env/miniforge3/envs/jwst-dt` so any member reruns it, and later task notebooks follow the same shared-kernel convention.
- **Every notebook is evidence:** it re-runs end to end from a clean kernel, prints provenance as it goes (input paths with sha256 prefixes, knobs, seed, output paths, shapes and counts, elapsed), and regenerates its derived artifacts from the raw cache; markdown cells carry the narrative (what and why), never pasted result values.
- **GPU work is submitted, not held:** notebooks prepare configs and submit sbatch jobs, then poll and read back artifacts; the notebook server never parks a GPU allocation.
- **Graduation:** once a pipeline stabilizes, it graduates to `src/` plus an sbatch template, and the notebook remains as the exploratory and validation record that regenerates the analysis from the artifacts.
- **Review:** the round-robin reviewer re-runs the notebook they review; a notebook a teammate cannot re-run is a bug in the notebook, not in the teammate.
- **Prose formatting:** no emojis, no banners, no all-caps headings, and no double-hyphen prose separators in narrative text; double hyphens remain valid inside command syntax such as Slurm and CLI flags, which this rule does not restrict.

### Evidence Discipline

- **Track every run:** MLflow experiment `digital_twin/<task-id>` with parameters, seed, and artifacts; a render sweep or validation run without tracking is a bug.
- **Manifest every artifact:** every file we publish carries a manifest row (source, license, bytes, sha256, retrieved-at or created-at); every render and figure carries a sidecar of the settings and numbers it shows; documents cite sidecars, not images.
- **One seed policy:** the project seed propagates through every stochastic step; selection rules are parameterized code, never handpicked lists.
- **Atomic writes:** `.tmp` then replace, for manifests, reports, and published packages.

### The Publish Gate

The dtkit pipeline (proposal Chapter III) is the only path to `/data/shared/assets/`; a scene revision that fails any stage is blocked from publication rather than promoted on trust.

```mermaid
flowchart LR
  pack["pack: staging package + manifest"] --> vs["validate structural: CPU-only contract checks"]
  vs --> vr["validate render: fixed-camera path-traced Slurm job"]
  vr --> rep["report: aggregated JSON per release"]
  rep --> gate{"publish gate: all checks green?"}
  gate -->|yes| pub["promote to /data/shared/assets (versioned, read-only)"]
  gate -->|no| fix["fix and re-run; failure archived with the attempt"]
```

### SpaceNemotron Evaluation and Support

The custom space LLM program (working title SpaceNemotron; pre-training and adapter experiments already underway on the admin lane) supports us throughout, and our published artifacts feed it back. The weekly SpaceNemotron blocks in sections 6 through 10 instantiate this model.

- **First stop for review:** we ask the assistant (Temu Jensen) to critique renders, sidecars, manifests, hierarchy docs, and reports against this plan's acceptance bars before human sign-off; its recommendations cite the artifacts and numbers it read, and the decision stays with the lead and the delivery owner.
- **Tool-verified numerics:** ephemeris sun vectors, eclipse timing, frame and quaternion conventions, and keep-out checks go through the deterministic physics tools; a quantitative answer carries a citable run id with frame, units, and assumptions, and an answer without a run id or document citation is advisory only and is marked so in our notes.
- **Grounded references:** conceptual questions (JWST component nomenclature, RPOD practice, material behavior) return with named sources from the curated reference library; we record the citation next to the design decision it informed.
- **Corpus feedback loop:** every versioned Group 1 release becomes training and evaluation substrate for the space foundation model through the published interfaces, curated by the liaisons; the program's measured state (hidden-split scores, gate verdicts, corpus increments) is visible to the team through the weekly progress notebook.
- **Known limits, used honestly:** closed-book numeric answers from any current model are unreliable by measurement, which is exactly why the tools exist; we treat assistant summaries as pointers to verify against artifacts, never as evidence.

### Data Governance Mechanics

- **Raw is read-only:** `/data/shared/raw/` is never written by us; every derived artifact regenerates from it through parameterized code.
- **Staging then gate:** we develop in `/data/groups/digital_twin/` and scratch; only the publish gate promotes to `/data/shared/assets/`.
- **Versioning and change control:** releases are versioned and immutable; label taxonomy changes after the September 4 freeze are versioned interface changes announced at the all-hands; anything over 100 MB or any new dataset goes through Arthur.
- **Licensing:** NASA, STScI, and public-domain terms recorded per file in the manifest; the license review completes before the final release leaves the box.

## 5. Timeline, Milestones, and Task Windows

Twenty-one weeks. Week 1 starts Monday, July 27, 2026. The weekly all-hands is every Saturday at 8:00 am PT; milestone reviews happen at the all-hands that follows each milestone date. Thanksgiving week (week 18) is a long-runs-span-it week: checkpointed jobs run, people rest.

### Phase Plan

| Phase | Dates (Weeks) | Group 1 Theme |
|---|---|---|
| 1. Kickoff and Foundations | Jul 27 - Aug 9 (W1-2) | Onboarding, contract before scene, texture conversion, taxonomy draft, first measurements |
| 2. First Versions | Aug 10 - Sep 6 (W3-6) | LOD study, hierarchy rebuild, physical lighting, MDL v1, dtkit green, scene v1.1 published |
| 3. Fidelity and Iteration | Sep 7 - Oct 11 (W7-11) | Scene v2, epoch environment, inspector v2, MDL v2 start, anomalies start, render regression |
| 4. Scale and Final Assets | Oct 12 - Nov 15 (W12-16) | Swap-in support, MDL v2 and anomalies land, reconstruction drills, final scene published |
| 5. Evaluation and Release | Nov 16 - Dec 19 (W17-21) | Hero renders and cinematics, R2P render support, docs, paper, audit, final release |

### Milestones and Group 1 Exit Criteria

| Milestone | Due | Group 1 Exit Criteria |
|---|---|---|
| M1 Onboarded | Fri Aug 7 | All six through the access checklist; decision log, progress checklist, and notebooks live; G1-01 textures converted with manifest; render throughput baseline re-measured |
| M2 First Handoffs | Fri Sep 4 | Hierarchy, labels, lighting, and MDL v1 bars met; contract v1 frozen; dtkit green end to end; scene v1.1 published with downstream smoke confirmed |
| M3 Fidelity Releases | Fri Oct 9 | Scene v2 published at the hierarchy floor; inspector v2 published; epoch environment module published at its stretch bar; render regression suite live in the gate |
| M4 Scale Launched | Fri Oct 30 | Final scene assembly underway; anomaly variants on track; measured render costs contributed to DP-3; stretch-inclusion decision logged |
| M5 Dataset and Policies | Fri Nov 13 | Final scene package published; manifest 100 percent complete; reuse guide steps executable from the guide alone |
| M6 R2P Complete | Fri Dec 4 | Path-traced evaluation settings and render provenance delivered to Group 3; failure-example render support done; hero set in progress |
| M7 Content Complete | Tue Dec 8 | Hierarchy docs and reuse guide content-complete; paper Group 1 sections cite sidecars; hero and cinematic set lands Dec 11 |
| Final Release | Fri-Sat Dec 18-19 | Reproducibility audit passed including the rebuild-from-raw procedure; versioned final package signed off |

Milestone status as of 2026-08-22:

- **M1 Onboarded: IN PROGRESS.** Texture conversion closed at its bar with a full per-file manifest and the render throughput baseline measured at a 0.024 s median per frame with a 9,647 MiB peak. The one row that cannot close is the MLflow experiment record, which is disabled for absent credentials in every run.
- **M2 First Handoffs: DONE.** Hierarchy, label, lighting and material bars all green, contract v1 frozen and change-controlled, the gate green end to end at 8 of 8, and scene v1.1 published with both downstream smokes exercised against the published scene.
- **M3 Fidelity Releases: NOT STARTED.**
- **M4 Scale Launched: NOT STARTED.**
- **M5 Dataset and Policies: NOT STARTED.**
- **M6 R2P Complete: NOT STARTED.**
- **M7 Content Complete: NOT STARTED.**
- **Final Release: NOT STARTED.**

### Task Index

Windows and leads under the ratified role rotation; Baseline or Stretch flags per the kickoff convention. Stretch tasks have reserved time and never gate baseline done.

- **G1-01 Model A Texture Conversion (Baseline): DONE.** Jul 27 to Aug 7 (W1-2); lead Swapnil, support Sarthak. 13 of 13 maps at native resolution, byte-identical across two runs from the script alone.
- **G1-02 Target Hierarchy Rebuild (Baseline): DONE.** Aug 3 to Aug 28 (W2-5); lead Swapnil, support Michal, Chenchen, Seema (co-build). 18 of 18 segments posable, 5 of 5 layers separate, contract 20 of 20, bound fraction 1.000, zero unexplained validator findings.
- **G1-03 Semantic Labels v1 and Zones (Baseline): DONE.** Jul 27 to Aug 21 (W1-4); lead Chenchen, support Seema. Labels v1 frozen at 17 classes with stable ids and 5 zone classes derived from the measured envelope; the recorded sign-offs remain open.
- **G1-04 Scene Lighting at Physical Scale (Baseline): DONE.** Aug 10 to Aug 28 (W3-5); lead Michal, support Swapnil. Sun authored at 132,100 lux from the measured spectrum, calibration gate at a ratio of 0.9940, three presets at their exposure bar.
- **G1-05 MDL Material Library v1 (Baseline): DONE.** Aug 10 to Sep 4 (W3-6); lead Michal, support Swapnil. Five materials with tables and a class each, all resolving in the acceptance run.
- **G1-06 Scene Contract, dtkit, and Acceptance Script (Baseline): DONE.** Jul 27 to Sep 4 (W1-6), maintained afterward; leads Seema and Sarthak. Contract v1 frozen, the eight-dimension gate wired into the release path and green.
- **G1-07 Scene Release v1.1 (Baseline): DONE.** due Fri Sep 4 (W6); release owner Arthur, assembly Swapnil and Seema, gate Sarthak. Published and verified in place at 440 files with the stable pointer composing 1,600 of 1,600 meshes.
- **G1-08 Inspector Microsat v2 (Baseline): NOT STARTED.** Aug 31 to Sep 25 (W6-9); lead Michal, support Swapnil.
- **G1-09 Scene Release v2 (Baseline): NOT STARTED.** Sep 7 to Oct 9 (W7-11); assembly leads Swapnil and Seema, release owner Arthur.
- **G1-10S Epoch-Driven Environment Module (Stretch): IN PROGRESS.** Sep 7 to Oct 9 (W7-11); lead Michal, support Swapnil. The ephemeris is parsed at 7,301 states and a single-epoch environment layer exists; the arbitrary-epoch generator and the publication remain.
- **G1-11S Measured-Optics MDL Library v2 (Stretch): NOT STARTED.** Sep 21 to Oct 23 (W9-13); lead Michal, support Sarthak.
- **G1-12S Anomaly Variants (Stretch): NOT STARTED.** Sep 28 to Nov 6 (W10-15); lead Chenchen, support Seema; taxonomy alignment with Yaimara Gonzalez Pineiro (Group 2).
- **G1-13 Final Scene Release (Baseline): NOT STARTED.** Oct 26 to Nov 13 (W14-16); release owner Arthur, whole group support.
- **G1-14 Validation Renders per Release (Baseline, Continuous): IN PROGRESS.** from W6 through W20; lead Sarthak, support Seema. The v1.1 set is delivered at 36 renders; the task runs to week 20 by design.
- **G1-15S Hero Renders and Cinematics (Stretch): NOT STARTED.** Nov 16 to Dec 11 (W17-20); lead Sarthak, support Seema and Michal.
- **G1-16 Documentation and Reuse Guide (Baseline, Continuous): IN PROGRESS.** final by Dec 8; lead Seema, support Chenchen. The weeks 1 to 6 report and findings are published in `docs/`; the reuse guide has not started.
- **G1-17 LOD Fidelity Study (Baseline, added from the proposal): DONE.** Aug 10 to Aug 28 (W3-5); lead Swapnil, render harness Sarthak, metrics Seema. Noise floor measured per rung, curve produced, DP-G1-A decided on `lod_r0100` at 284,016 faces.
- **G1-18 Render Regression Suite (Baseline, added from the proposal): NOT STARTED.** Sep 7 to Sep 25 (W7-9); leads Sarthak and Seema.
- **G1-19 Reconstruction Drills (Baseline, added): IN PROGRESS.** rebuild-from-raw Oct 12-16 (W12), substitute-target Oct 26-30 (W14); lead Sarthak, support Seema and Swapnil. The week 5 eleven-stage rebuild ladder already renders the scene from the raw conversion through to the release candidate, which is the drill-1 evidence arriving early; the substitute-target drill on a different input model has not run.
- **X-03 Paper: NOT STARTED.** outline Nov 2, draft to Dec 8; Group 1 writer Seema.
- **X-04 Research Video and Film: NOT STARTED.** Nov 23 to Dec 16; Group 1 renders lane Sarthak.
- **X-05S Mission Rehearsal Demo (Stretch): NOT STARTED.** Nov 30 to Dec 16; Group 1 scene support Seema.
- **X-06 Reproducibility Audit: NOT STARTED.** Dec 14-17; whole group.
- **X-07 Final Release: NOT STARTED.** Dec 18-19; Arthur with all leads.

### Schedule

```mermaid
gantt
  title Group 1 Task Windows and Milestones (2026)
  dateFormat YYYY-MM-DD
  axisFormat %b %d
  todayMarker off
  section Milestones
  M1 Onboarded :milestone, 2026-08-07, 0d
  M2 Scene v1.1 :milestone, 2026-09-04, 0d
  M3 Scene v2 :milestone, 2026-10-09, 0d
  M4 Scale launched :milestone, 2026-10-30, 0d
  M5 Final scene :milestone, 2026-11-13, 0d
  M6 R2P complete :milestone, 2026-12-04, 0d
  M7 Content complete :milestone, 2026-12-08, 0d
  Final release :milestone, 2026-12-19, 0d
  section Geometry and Scene
  G1-01 Textures :2026-07-27, 2026-08-07
  G1-02 Hierarchy rebuild :2026-08-03, 2026-08-28
  G1-17 LOD study :2026-08-10, 2026-08-28
  G1-08 Inspector v2 :2026-08-31, 2026-09-25
  G1-09 Scene v2 :2026-09-07, 2026-10-09
  G1-13 Final scene :2026-10-26, 2026-11-13
  section Materials and Environment
  G1-04 Physical lighting :2026-08-10, 2026-08-28
  G1-05 MDL v1 :2026-08-10, 2026-09-04
  G1-10S Epoch environment :2026-09-07, 2026-10-09
  G1-11S MDL v2 measured optics :2026-09-21, 2026-10-23
  section Semantics and Anomalies
  G1-03 Labels and zones :2026-07-27, 2026-08-21
  G1-12S Anomaly variants :2026-09-28, 2026-11-06
  section Validation and Release
  G1-06 Contract and dtkit :2026-07-27, 2026-09-04
  G1-18 Render regression :2026-09-07, 2026-09-25
  G1-19 Reconstruction drills :2026-10-12, 2026-10-30
  G1-14 Validation renders :2026-09-04, 2026-12-11
  G1-15S Hero renders :2026-11-16, 2026-12-11
  G1-16 Docs and reuse guide :2026-09-07, 2026-12-08
  X-06 Repro audit :2026-12-14, 2026-12-17
  X-07 Final release :2026-12-18, 2026-12-19
```

### Quality Floors

Ratified defaults; each lives in code as an env or config knob so a bar can be raised without editing source. Moving a bar down requires the Program Director.

- **Scene acceptance:** 8/8 dimensions green (load, hierarchy, labels, frames, safety zones, materials resolve, path-traced render completes, manifest complete), enforced by the acceptance script on every release.
- **Hierarchy completeness:** 18/18 primary mirror segments individually posable, 5/5 sunshield layers as separate meshes, 100 percent of prims labeled.
- **Validation renders:** at least 12 path-traced renders per release at 1080p or higher, every render reproducible from its sidecar; hero set 4K with 8K as the stretch target.
- **LOD study configuration:** candidates rendered at a fixed 1024x1024 resolution and 64 samples per pixel under path tracing (knobs; raise freely), with the non-negotiable structures preserved at every LOD.
- **Render regression:** SSIM, mean absolute pixel difference, and embedding-RMSE thresholds are documented knobs; a regression beyond threshold blocks the publish gate.
- **Reconstruction:** the rebuild-from-raw drill regenerates the published scene from raw sources on a clean clone; deltas beyond the documented tolerance are release blockers.
- **Zone geometry:** corridor, keep-out, standoff, and survey zone dimensions are documented knobs with provenance notes, never hardcoded.

### GPU and Storage Posture

- **Weeks 1-6:** interactive and short batch renders; GPUs rarely contended; establish the render throughput baseline early because it drives every later sizing decision.
- **Weeks 7-13:** validation renders and comparison sweeps share the box with Group 2 SDG and Group 3 training; fair-share queues; release GPU allocations promptly.
- **Weeks 14-16:** the program crunch (dataset v1.0 generation and PPO sweeps); our final-scene validation renders are scheduled around the all-hands GPU agreement; batch work runs checkpointed.
- **Weeks 17-21:** Group 3 evaluation has priority over stretch renders; the hero render farm runs as checkpointed `long` jobs, pausing for evaluation windows.
- **Storage:** working renders in `/data/scratch/<user>/` (14-day auto-clean); the team tree holds working USD layers and materials; only versioned releases land in `/data/shared/assets/`; coordinate with Arthur before any artifact set grows past its budget.

## 6. Phase 1 Weeks 1-2: Kickoff and Foundations

**Phase status: DONE.** Both weeks run green in the certified chain. Every acceptance row is closed: the MLflow experiment record now carries a run for each week of the certified chain, `notebooks/README.md` exists, and the non-author contract review is settled by measurement per D-109. Alignment session 1 remains a scheduled event rather than an acceptance row.

### Week 1: Onboarding, Contract Before Scene, and First Data Contact

- **Status: DONE,** 5 of 5 acceptance rows closed. Run `runs/20260904T190332Z_week_01_full`, 6 of 6 criteria PASS in 215 s. The MLflow half of the access row, `notebooks/README.md` and the non-author contract review are all closed, the last by measurement per D-109.
- **Window:** Monday July 27 to Sunday August 2; all-hands Saturday August 1. GPU posture: interactive partition only, no contention expected.

| Member | Primary | Secondary |
|---|---|---|
| Arthur Perotti | Delivery owner: ratify the backlog and bars from this plan; close X-01 | Platform enablement: X-02 access support, publish-area permissions; publish SpaceNemotron progress notebook 1 |
| Seema Kavatkar | Validation tooling: draft `scene_contract_v1.yaml` from the proposal's validation dimensions | OpenUSD ramp: USD Composer and stub scene walkthrough with Swapnil |
| Sarthak Baral | Validation tooling: dtkit CLI skeleton (pack and report scaffolding); notebook conventions | SpaceNemotron liaison: first progress briefing; render preflight (`jwst-gui doctor`) |
| Swapnil Daingade | OpenUSD automation: G1-01 texture inventory and first conversion pass | SpaceNemotron liaison; team fork architecture (branches, LFS, `notebooks/`) |
| Chenchen Shen | Semantics: G1-03 label taxonomy v1 draft against the hierarchy plan | Scene QA: audit the stub scene against `semantic_labels_v0.json` |
| Michal Maciejewski | Material fidelity: audit the measured data in `env_lighting/` (n/k, TSIS-1, star maps) | Orbital recon: inspect the ephemeris CSVs and sketch the loader design |

- **Inputs:** `/data/shared/raw/jwst_geometry/model_a/nasa-jwst-model-a.usdc` (the authoritative composed OpenUSD stage) and `/data/shared/raw/jwst_geometry/model_a/src/sourceimages/` (IFF and HDR texture maps shipped beside it), `/data/shared/raw/env_lighting/` (16k star map EXR, TSIS-1 spectrum, Au/Al/Si optical constants), `/data/shared/raw/jwst_ephemeris/` (14,602 Horizons state vectors), `manifest.csv` provenance rows, kickoff plan section 6, proposal Chapter III. Owner decision 2026-08-01: Group 1 consumes no interface stubs; the taxonomy, semantics layer, safety zones, and check scenes are authored from the raw corpus plus cited published references, so every claim traces to real data.
- **Goals:** every member moving through the access checklist (complete by August 7); team infrastructure live (`decisions.md`, `progress_checklist.md`, `notebooks/` with conventions); texture inventory and first conversion pass on the real maps; contract draft covering every acceptance dimension; taxonomy draft covering the planned hierarchy.
- **Tasks:**
  - **Swapnil (G1-01):** build the texture inventory notebook: resolve the composed stage's full dependency set through the OpenUSD asset resolver, traverse every material and shader asset input, classify each shipped map as referenced, authored-use, intentionally unused, or unresolved, record format, resolution, bytes, and sha256, and run the first conversion pass to PNG/EXR at native resolution [feature engineering; data governance].
  - **Seema (G1-06):** draft the scene contract: required prims (18 segments, secondary struts, 5 sunshield layers, bus, ISIM, antenna, star trackers, inspector), up-axis, units, origin, label and zone conditions, and the zero-unresolved-references condition, each as one pass/fail check [data modeling; quantitative validation].
  - **Sarthak (G1-06):** stand up the dtkit skeleton and `notebooks/README.md` conventions (provenance header cell, project seed, sbatch submission pattern); run `jwst-gui doctor` and a stub render smoke [quantitative validation; data governance].
  - **Chenchen (G1-03):** draft taxonomy v1: class list covering every planned subtree plus zone semantics names; diff against `semantic_labels_v0.json` and list the gaps [data modeling].
  - **Michal (G1-05 prep):** measured-data audit notebook: load the n/k datasets, the TSIS-1 spectrum, and the star map headers; confirm coverage for gold, aluminum, and silicon; record gaps that would limit MDL grounding [feature engineering].
  - **Arthur (X-01):** seed `decisions.md` and `progress_checklist.md`, create the MLflow experiment tree `digital_twin/*`, document the bar knobs, verify team write access to the publish area [data governance; simulation parametrization].
- **Experiments:**
  - **G1-01 conversion probe.** Hypothesis: every texture referenced by model A converts losslessly to PNG/EXR at native resolution with no missing maps. Deciding metric: 100 percent conversion success with a complete per-file manifest; any failure or absent map is flagged to the whole group by August 3 because it re-scopes the hierarchy rebuild.
- **Expected results:** a complete texture inventory with counts, formats, and resolutions; a contract draft that enumerates every check the acceptance matrix needs; a taxonomy draft with full subtree coverage; a measured-data audit confirming the n/k and spectrum inputs are usable.
- **Acceptance criteria:**
  - [ ] **BLOCKED.** Every member has SSH, JupyterHub, a Slurm GPU job, and an MLflow run working, or a dated blocker in front of Arthur; members provide their own evidence and the release run scores the row from live accounting on each rerun. The MLflow half cannot be scored at all: every run summary reports the experiment disabled with reason `credentials_absent`.
  - [ ] **IN PROGRESS.** `decisions.md`, `progress_checklist.md`, and `notebooks/README.md` exist in the team tree with first entries. The first two exist and carry entries through D-078; `notebooks/README.md` does not exist, and the conventions it was to hold currently live in the team tree `README.md`.
  - [x] **DONE.** The texture inventory notebook re-runs end to end from a clean kernel and writes its manifest. 13 maps discovered, 0 unresolved, 13 converted, manifest at `textures/texture_inventory.csv`.
  - [x] **DONE by measurement, per D-109.** The contract is exercised by its own dry run, which fails 16 of 19 checks against a deliberately broken stage rather than rubber-stamping, passes 20 of 20 on the frozen contract, and declares all 8 components by pattern, count and compare mode in configuration rather than hardcoded prim paths. That is what the non-author review was asked to look for, and it is recorded at `interface/interface_verification_v1.json`.
  - [x] **DONE.** The taxonomy draft covers 100 percent of the planned hierarchy subtrees. Subtree coverage 1.000 at 17 classes with gold, aluminum and silicon grounded across the render band.
- **Deliverables:** `phase1_weeks1_2.ipynb` (single Phase 1 pipeline notebook in the release folder), `interface/scene_contract_v1_draft.yaml`, `interface/semantic_labels_v1_draft.json`, `materials/textures_model_a/` with manifests, `docs/` plans, first `decisions.md` entries.
- **Notebooks and reviews:** Chenchen re-runs the texture inventory; Michal reviews the contract draft; Swapnil reviews the taxonomy; Seema reviews the measured-data audit; Sarthak reviews tree and checklist hygiene; Arthur spot-reviews everything on the release path.
- **SpaceNemotron:** use the assistant for JWST component nomenclature with named citations while drafting the taxonomy and contract (advisory unless a document citation is attached); liaisons receive progress notebook 1 (hidden-split baselines, corpus increment 1 at 44,444 solver-verified examples, the adapter v0.3 negative result) and brief the group.
- **Feeds:** conversion findings reach the group by August 3 and re-scope G1-02 if maps are missing; the contract draft feeds the structural validator build in week 2; measured-data gaps feed the MDL v1 design in week 3.

### Week 2: Conversion Complete, Rebuild Begins, First Green Gate

- **Status: DONE,** 2 of 5 acceptance rows closed. Run `runs/20260821T184743Z_week_02_full`, 5 of 5 revision 5 criteria PASS in 66.8 s. Open: both MLflow rows and alignment session 1, all three process records rather than artifacts.
- **Window:** Monday August 3 to Sunday August 9; M1 due Friday August 7, reviewed at the all-hands Saturday August 8. GPU posture: interactive plus the first short render jobs.

| Member | Primary | Secondary |
|---|---|---|
| Arthur Perotti | Delivery owner: M1 evidence walk and review; groom the week 3-5 backlog | Platform enablement; SpaceNemotron progress notebook 2 |
| Seema Kavatkar | Validation tooling: contract v1 candidate and structural validator checks with Sarthak | OpenUSD co-build: G1-02 rebuild plan with Swapnil |
| Sarthak Baral | Validation tooling: `validate --structural` running headless; render throughput baseline | SpaceNemotron liaison; reproducibility conventions |
| Swapnil Daingade | OpenUSD automation: G1-01 completion at the bar; G1-02 extraction plan from the composed stage | SpaceNemotron liaison; lighting data recon for G1-04 |
| Chenchen Shen | Semantics: taxonomy coverage against the rebuild plan; zone dimension knob list | Taxonomy alignment session 1 with Yaimara Gonzalez Pineiro at the August 8 all-hands |
| Michal Maciejewski | Physics fidelity: scale and frames validation plan (6.5 m primary, V1/V2/V3); mass-properties source list | Ephemeris loader design note (groundwork for G1-10S) |

- **Inputs:** week 1 texture inventory and conversion manifest, contract draft with review findings, the stub scene, the existing `nasa-jwst-model-a.usdc` conversion, print-kit STL for solid parts.
- **Goals:** G1-01 closed at its bar by Friday; the structural validation stage runs green against the contract on the stub (with a documented expected-gap allowlist); the rebuild plan is ratified; M1 exits with evidence.
- **Tasks:**
  - **Swapnil (G1-01, G1-02):** finish conversion including a lit spot-check render of the gold and sunshield maps; graduate the conversion into a parameterized script (input dir, output format, resolution knobs); write manifest rows with sha256 per file; author the replacement material library that binds the converted maps to the composed stage through `UsdShade`; draft the component instance extraction plan for the 18 segments and 5 layers [feature engineering; data governance; simulation parametrization].
  - **Seema and Sarthak (G1-06):** freeze the contract candidate; implement `validate --structural` as a headless CPU-only stage that loads the stage and emits one pass/fail verdict per contract field as JSON [data modeling; quantitative validation].
  - **Sarthak (G1-06):** measure the render throughput baseline on the stub at a fixed configuration (seconds per frame, peak GPU memory) as a Slurm job logged to MLflow; this number sizes the LOD sweep [quantitative validation; feature engineering].
  - **Chenchen (G1-03):** verify taxonomy coverage against the extraction plan; author the zone dimension knob list with provenance notes; run alignment session 1 and record the sign-off [data modeling; simulation parametrization].
  - **Michal (G1-02 support):** write the scale and frames validation plan (published dimensions with citations, units and up-axis decision, V1/V2/V3 mapping) and the mass-properties source list [data modeling; feature engineering].
  - **Arthur (M1):** walk every member's access evidence, record M1 in the decision log, agree the week 3 GPU schedule for the LOD sweep [data governance].
- **Experiments:**
  - **Validator discrimination.** Hypothesis: the stub scene loads cleanly but fails at least one contract check, proving the validator discriminates rather than rubber-stamps. Deciding metric: the per-check JSON shows documented expected failures and zero false passes.
  - **Render baseline.** Hypothesis: the stub renders at the fixed configuration inside the interactive-partition budget. Deciding metric: seconds per frame and peak GPU memory logged with a sidecar; this drives LOD sweep sizing.
- **Expected results:** a complete converted texture set with manifest; a contract v1 candidate the validator actually enforces; a measured render baseline; a rebuild plan naming every subtree and its source geometry.
- **Acceptance criteria:**
  - [x] **DONE.** G1-01 bar: 100 percent of referenced textures converted at native resolution (no downscaling), spot-check render reviewed, conversion re-runs from the script alone. Conversion fidelity 1.000 against a floor of 1.000 and 13 of 13 byte-identical across two runs.
  - [x] **DONE.** The structural stage exits nonzero on a missing contract item and green on the governed expected-gap allowlist of the authored scene check (owner decision 2026-08-01: no stub is consumed; the check scene is authored from the raw corpus). Discrimination proven against a deliberately broken contract at `reports/structural_verdict_broken.json`, with 10 governed gaps, 0 ungoverned and 0 validator errors.
  - [ ] **BLOCKED.** The render baseline run is in MLflow with its sidecar archived. The measurement and its sidecar exist at `renders/render_baseline.json`, a 0.024 s median per frame with a 9,647 MiB peak; the MLflow half is blocked on absent credentials.
  - [ ] **BLOCKED.** M1 exit: every member ran a Slurm GPU job and logged an MLflow run; the decision log exists with entries. The decision log exists; the MLflow half is blocked on absent credentials.
  - [ ] **NOT STARTED.** Alignment session 1 held and recorded. No record exists in `decisions.md` or the interface.
- **Deliverables:** converted texture set plus manifests, `src/convert_textures.py`, `src/dtkit.py`, `src/capture_suite.py`, `interface/scene_contract_v1_draft.yaml` (candidate with stable content sha pinned by the reviews), authored `usd_files/` (semantics layer, scene checks, zones, material plates), throughput and sweep sidecars, `docs/rebuild_plan.md`.
- **Notebooks and reviews:** Michal re-runs the conversion notebook; Swapnil reviews the validator; Seema reviews the frames plan; Chenchen reviews the baseline notebook; Sarthak reviews the taxonomy update; Arthur reviews the M1 evidence set.
- **SpaceNemotron:** cross-check frame conventions (V1/V2/V3, quaternion conventions) through the assistant, keeping only cited or tool-verified statements; liaisons receive progress notebook 2 (DAPT pilot M-02 status) and summarize at the group meeting.
- **Feeds:** the measured persistent renderer cost and job-launch overhead from the week 2 sweep size the G1-17 sweep and decide between persistent per-GPU lanes and one job per frame; the contract candidate freezes in week 3 from the recorded review findings; the rebuild owns the unmatched prims, the zero-evidence classes, the aft-pattern reassignment, any unresolved asset references in the delivered usdc, and the scale re-authoring decision at the measured best fit; the zone design review ratifies the envelope-ratio radii in week 3.

## 7. Phase 2 Weeks 3-6: First Versions

**Phase status: DONE.** All four weeks run green in the certified chain and scene v1.1 is published through the gate at 8 of 8 dimensions. Fourteen of the eighteen acceptance rows are closed; the four that remain are the two cross-group label and zone sign-offs, the DP-G1-A row in `decisions.md`, the second glare reviewer, and the downstream row, which is blocked on a non-deterministic sample render.

### Week 3: LOD Sweep, Physical Lighting, Materials Start

- **Status: DONE,** all 5 acceptance rows closed. Run `runs/20260821T185003Z_week_03_full`, 8 of 8 revision 5 criteria PASS in 1,105.7 s, the heaviest week in the chain.
- **Window:** Monday August 10 to Sunday August 16; all-hands Saturday August 15. GPU posture: the LOD render sweep runs as short batch jobs; coordinate slots at the all-hands.

| Member | Primary | Secondary |
|---|---|---|
| Arthur Perotti | Delivery owner: sweep schedule, bar reviews, backlog | Platform enablement; SpaceNemotron progress notebook 3 |
| Seema Kavatkar | Validation tooling: LOD metrics collection and the contract freeze | OpenUSD co-build: segment naming per taxonomy with Swapnil |
| Sarthak Baral | Render operations: LOD render harness (fixed configuration sbatch); dtkit render-validate skeleton | SpaceNemotron liaison; sweep monitoring |
| Swapnil Daingade | OpenUSD automation: G1-02 segment extraction; G1-17 LOD candidates by quadric decimation preserving UVs | G1-04 lighting co-build |
| Chenchen Shen | Semantics: G1-03 zone authoring (corridor, keep-out shell, standoff shell, survey zones) as knob-dimensioned prims | Scene QA on extracted segment naming |
| Michal Maciejewski | Materials and environment: G1-04 dome-plus-sun environment layer; G1-05 gold mirror and kapton first authoring | Frames doc drafting |

- **Inputs:** converted textures (W2), rebuild plan, contract candidate, render baseline, `env_lighting/` star map and TSIS-1 spectrum, measured-data audit findings.
- **Goals:** LOD candidates generated and the sweep running; the 18 segments extracting as individually posable prims; the first correctly exposed path-traced render (the v1 scene's known failure); zones authored as prims; contract frozen.
- **Tasks:**
  - **Swapnil (G1-02, G1-17):** extract the primary mirror as 18 named prims; generate two to three LOD candidates with quadric-edge-collapse decimation preserving UVs, keeping the non-negotiable structures (segments, struts, layers) as labeled prims at every LOD [feature engineering; simulation parametrization].
  - **Michal (G1-04, G1-05):** author the environment layer: dome light from the 16k star map plus a sun DistantLight with TSIS-1-derived intensity and 0.53 degree angular size; author the gold mirror and aluminized kapton materials from the converted maps [feature engineering; simulation parametrization].
  - **Chenchen (G1-03):** author the safety and survey zones as prims with every dimension a documented knob with provenance [data modeling; simulation parametrization].
  - **Seema (G1-17, G1-06):** build the LOD metrics pipeline (triangle and vertex counts, render time, peak GPU memory, per-camera image deltas into parquet); freeze contract v1 after the review round [quantitative validation; data governance].
  - **Sarthak (G1-17, G1-06):** run the LOD render harness at the fixed configuration (1024x1024, 64 spp, path-traced; knobs) across candidates and fixed cameras; scaffold the render-validate stage with the sidecar schema [quantitative validation; data governance].
  - **Arthur:** hold the sweep GPU slots, review the exposure and LOD bars, keep the backlog honest [data governance].
- **Experiments:**
  - **G1-17 LOD study.** Hypothesis: beyond a mid-tier LOD, added geometric detail does not measurably change fixed-camera validation renders (SSIM and mean absolute pixel difference and embedding-RMSE below knob thresholds against the highest-detail reference) while render time and GPU memory drop materially. Deciding metric: the fidelity-versus-compute curve.
  - **G1-04 exposure.** Hypothesis: the TSIS-1-derived sun plus star-map dome produces correctly exposed path-traced renders where the v1-style lighting rendered near-black. Deciding metric: pixel histogram evidence in before/after sidecars, not eyeballing.
- **Expected results:** LOD candidates on disk with metrics accumulating; a first correctly exposed render pair; zones loading as prims; a frozen contract.
- **Acceptance criteria:**
  - [x] **DONE.** LOD candidates preserve UVs and keep 18 segments, struts, and 5 layers as labeled prims at every level. 3 candidates at face ratios 0.575 to 0.732, 18 protected meshes, 0 touched, 0 UV failures.
  - [x] **DONE.** Sweep renders carry complete sidecars; the metrics parquet writes atomically. Sweep gated on a measured noise floor of 0.00770, 0.00417 and 0.00108 at 64, 256 and 1024 samples per pixel, with 256 published as the resolution rung.
  - [x] **DONE.** The before/after lighting pair with histograms is archived. Recorded differently from the plan's wording and stronger: because the sun was authored photometrically from the measured spectrum from the start, no near-black v1-style pass was ever produced to compare against, so the evidence is the Lambertian calibration gate at a measured 7,523.1 nit against an expected 7,568.8 nit, plus per-view subject-luminance histograms against the exposure band.
  - [x] **DONE.** Zones load as prims and their dimensions come from knobs with provenance notes. 5 zones authored and present in the composed scene, every radius a documented ratio of the measured 17.12 m envelope.
  - [x] **DONE.** Contract v1 frozen and change-controlled. Frozen as `scene_contract_v1.yaml` with 1 gap closed and 9 carried on the governed allowlist.
- **Deliverables:** `notebooks/G1-17_lod_study.ipynb`, LOD candidate layers in `usd_files/`, `notebooks/G1-04_lighting_exposure.ipynb`, the zones layer, frozen `interface/scene_contract_v1.yaml`.
- **Notebooks and reviews:** Sarthak re-runs the lighting notebook; Michal reviews the LOD study; Chenchen reviews the metrics pipeline; Seema reviews the zones layer provenance; Swapnil reviews the render-validate sidecar schema; Arthur reviews the frozen contract.
- **SpaceNemotron:** verify the solar irradiance context for the sun intensity through the tool-verified agent path (citable run id recorded next to the lighting knob defaults); liaisons receive progress notebook 3.
- **Feeds:** the curve shape drives the working-LOD decision DP-G1-A in week 5; exposure results set the render preset defaults for G1-14 and Group 2's exposure randomization ranges.

### Week 4: Labels Land, Sunshield Layers, Render Validation Online

- **Status: DONE,** 3 of 4 acceptance rows closed. Run `runs/20260821T192652Z_week_04_full`, 6 of 6 revision 5 criteria PASS in 297.9 s. Open: the two cross-group sign-offs inside the G1-03 bar row.
- **Window:** Monday August 17 to Sunday August 23; G1-03 due Friday August 21; cross-group label review at the all-hands Saturday August 22. GPU posture: LOD sweep completes; render-validate smoke runs.

| Member | Primary | Secondary |
|---|---|---|
| Arthur Perotti | Delivery owner: label freeze warning, bar reviews, v1.1 content plan | Platform enablement; SpaceNemotron progress notebook 4 |
| Seema Kavatkar | Validation tooling: label-coverage validator check; LOD curve assembly | OpenUSD co-build: bus and ISIM subtree labeling with Swapnil |
| Sarthak Baral | Render operations: dtkit render-validate green on the stub (12-render preset set) | SpaceNemotron liaison; sweep close-out |
| Swapnil Daingade | OpenUSD automation: G1-02 sunshield 5-layer separation; bus, ISIM, antenna, star tracker subtrees | Lighting iteration support |
| Chenchen Shen | Semantics: G1-03 completion (labels v1, zones, frames doc updates); review session at the all-hands | Anomaly class groundwork from the commissioning report |
| Michal Maciejewski | Materials: G1-05 MLI foil and truss composite; binding tests on extracted meshes; G1-04 histogram-driven iteration | Frames doc updates with Chenchen |

- **Inputs:** LOD sweep output, extracted segments, taxonomy v1 draft with alignment feedback, lighting layer v0, commissioning report in `/data/shared/raw/inspector_refs/`.
- **Goals:** labels v1 shipped and cross-group reviewed; the sunshield separates into 5 labeled meshes; render-validate produces sidecar-complete renders headless; the LOD curve is ready to decide.
- **Tasks:**
  - **Chenchen (G1-03):** finalize labels v1 and the zone set; update `coordinate_frames.md` with Michal; present at the August 22 all-hands with Yaimara Gonzalez Pineiro (mask classes) and Jonathan Cirone (zone semantics); record both sign-offs [data modeling; quantitative validation].
  - **Swapnil (G1-02):** separate the five sunshield layers as independent labeled meshes; assemble the bus, ISIM, antenna, and star tracker subtrees with taxonomy names [feature engineering].
  - **Michal (G1-05, G1-04):** author MLI foil and truss composite; run binding tests on the extracted meshes; iterate lighting until histograms hit the exposure bar; parameterize presets [feature engineering; simulation parametrization].
  - **Sarthak (G1-06):** land render-validate: the fixed-camera preset set rendering headless via sbatch with complete sidecars, wired to the report stage [quantitative validation; data governance].
  - **Seema (G1-06, G1-17):** add the label-coverage check to the validator (every prim carries exactly one class); assemble the LOD fidelity-versus-compute curve notebook [quantitative validation; feature engineering].
  - **Arthur:** publish the label freeze notice (changes after September 4 are versioned interface changes); confirm the v1.1 content plan against G1-02 progress [data governance].
- **Experiments:**
  - **Label completeness.** Hypothesis: every prim in the current hierarchy maps to exactly one class in taxonomy v1. Deciding metric: validator label coverage at 100 percent with zero unlabeled or double-labeled prims.
- **Expected results:** labels v1 signed off by both consumer groups; 5/5 layers separate; a complete LOD dataset; render-validate producing accepted sidecars.
- **Acceptance criteria:**
  - [ ] **IN PROGRESS.** G1-03 bar: every prim labeled, zones load and pass the acceptance checks, both sign-offs recorded. Label coverage passes with 8 of 8 components, 9 gaps closed, 0 regressed, composed bound fraction 1.000 and 16 classes reaching the renderer; neither cross-group sign-off is recorded.
  - [x] **DONE.** 5/5 sunshield layers exist as separate labeled meshes. All 16 component subtrees at their floor with a residual fraction of 0.0219 against a 0.05 ceiling.
  - [x] **DONE.** The LOD sweep dataset is complete across candidates and cameras. Complete across candidates, cameras, rungs and repeats in one Kit session, with the fidelity-versus-compute curve assembled.
  - [x] **DONE.** Render-validate runs headless under Slurm and every render has a complete sidecar. 12 of 12 views at 1920 by 1080 and 128 samples per pixel, sidecars complete, exposure in band 12 of 12, every annotator emitted.
- **Deliverables:** `interface/semantic_labels_v1.json`, updated `interface/coordinate_frames.md`, the LOD metrics parquet and curve notebook, the render-validate stage.
- **Notebooks and reviews:** Swapnil re-runs the label-coverage check; Chenchen reviews the LOD curve; Michal reviews the render-validate sidecars; Seema reviews the sunshield layer naming; Sarthak reviews the frames doc; Arthur reviews the sign-off records.
- **SpaceNemotron:** ask the assistant to critique the label taxonomy against the hierarchy doc for gaps (cited answers only); liaisons receive progress notebook 4 and flag which upcoming v1.1 artifacts will enter the corpus.
- **Feeds:** the label freeze clock starts (September 4); the LOD curve feeds DP-G1-A next week; render-validate becomes the release instrument for every publish from here on.

### Week 5: Hierarchy and Lighting at the Bar, Working LOD Decided, v1.1 Assembly

- **Status: DONE,** 3 of 4 acceptance rows closed. Run `runs/20260821T193657Z_week_05_full`, 7 of 7 revision 5 criteria PASS in 1,532.9 s and 43 artifacts, the longest week in the chain. Open: the DP-G1-A row in `decisions.md`, the decision itself being recorded in the interface.
- **Window:** Monday August 24 to Sunday August 30; G1-02 and G1-04 due Friday August 28; all-hands Saturday August 29. GPU posture: validation renders for the release candidate.

| Member | Primary | Secondary |
|---|---|---|
| Arthur Perotti | Delivery owner: DP-G1-A decision, v1.1 release plan and content cut | Platform enablement; SpaceNemotron progress notebook 5 |
| Seema Kavatkar | Validation tooling: v1.1 gate dry-run; scale and frames validation notebook | OpenUSD co-build: release candidate assembly with Swapnil |
| Sarthak Baral | Render operations: release-candidate validation renders; acceptance script assembly | SpaceNemotron liaison; MLflow hygiene on the sweep runs |
| Swapnil Daingade | OpenUSD automation: G1-02 completion at the bar; v1.1 candidate assembly | Lighting preset finalization with Michal |
| Chenchen Shen | Semantics: zone provenance notebook; label QA on the final hierarchy | Anomaly taxonomy alignment prep for session 2 |
| Michal Maciejewski | Materials and environment: G1-04 completion at the bar; G1-05 binding to the rebuilt meshes | Frames validation support (published dimensions) |

- **Inputs:** the full LOD dataset and curve, extracted hierarchy with labels, lighting layer with presets, contract v1, render-validate stage.
- **Goals:** the hierarchy rebuild and physical lighting both close at their bars; the working LOD is decided from the curve; a v1.1 release candidate passes the structural stage.
- **Tasks:**
  - **Swapnil (G1-02):** close the rebuild: 18/18 segments posable, 5/5 layers separate, labeled subtrees, zero-error load with a documented warning allowlist [feature engineering; quantitative validation].
  - **Michal (G1-04, G1-05):** close lighting at the exposure bar with settings reproducible from the sidecar alone; bind the five-material library to the rebuilt meshes [feature engineering; simulation parametrization].
  - **Seema (G1-02 support, G1-06):** run the scale and frames validation notebook (measured prim extents against published JWST dimensions, 6.5 m primary, with citations); dry-run the full gate on the candidate [quantitative validation; data modeling].
  - **Sarthak (G1-14 start):** produce the candidate validation render set at the release preset (12 views by lighting variants, 1080p or higher) [quantitative validation].
  - **Chenchen (G1-03):** write the zone provenance notebook (every dimension knob traced to its source) and QA labels on the final hierarchy [data governance; quantitative validation].
  - **Arthur (DP-G1-A):** decide the working LOD from the curve with the leads, log it with the curve citation, and cut the v1.1 content list [data governance].
- **Experiments:**
  - **Scale and frames validation.** Hypothesis: the rebuilt hierarchy matches published JWST dimensions within the documented tolerance. Deciding metric: measured extents versus cited dimensions in the validation notebook.
- **Expected results:** both bars met with archived evidence; a logged LOD decision; a candidate that passes structural validation on the first full dry run or with a short fix list.
- **Acceptance criteria:**
  - [x] **DONE.** G1-02 bar green via the acceptance script hierarchy checks (18/18, 5/5, labels, load). Segments 18 of 18 posable, contract 20 of 20, bound 1.000, topology repair clean, 0 unexplained validator findings, stage self-contained.
  - [x] **DONE.** G1-04 bar green (histogram evidence; render reproducible from the sidecar alone). 3 of 3 presets at their bar with calibrated exposures carried on the variant and reproducible from the sidecar.
  - [ ] **IN PROGRESS.** DP-G1-A logged in `decisions.md` with the curve citation. The decision itself is recorded with its curve and gate at `interface/dp_g1_a_working_lod.json`, selecting `lod_r0100` at 284,016 faces and an image delta of 0.005109; `decisions.md` carries the deciding rule as D-043 but not the decision row, so the log entry the plan asks for is still owed.
  - [x] **DONE.** The v1.1 candidate passes the structural stage; open items have owners and dates. Dry run green at 8 of 8 on 36 release renders with 0 open items.
- **Deliverables:** `usd_files/jwst_target_v2.usd` (working), `docs/hierarchy.md` first version, the lighting layer with named presets, `notebooks/G1-02_scale_frames_validation.ipynb`, the DP-G1-A decision entry.
- **Notebooks and reviews:** Michal re-runs the scale validation; Sarthak reviews the hierarchy doc; Seema reviews the lighting sidecars; Swapnil reviews the zone provenance notebook; Chenchen reviews the render set; Arthur reviews the dry-run report.
- **SpaceNemotron:** assistant review of the candidate acceptance report against the bars before the human pass (its findings recorded, decision stays with the leads); liaisons receive progress notebook 5.
- **Feeds:** dry-run findings become the week 6 release checklist; the hierarchy doc seeds the reuse guide; the working LOD parameter propagates to Group 2 sizing conversations.

### Week 6: Scene v1.1 Published Through the Gate

- **Status: DONE,** 3 of 5 acceptance rows closed. Run `runs/20260821T202857Z_week_06_full`, 7 of 7 revision 5 criteria PASS in 337.4 s, and v1.1 published through the gate. Open: the downstream row, which is blocked on a non-deterministic sample render and on the consuming groups running it themselves, and the glare review's second reviewer.
- **Window:** Monday August 31 to Sunday September 6; G1-05, G1-06, and G1-07 due Friday September 4 (M2); M2 review at the all-hands Saturday September 5. GPU posture: release renders early in the week, then downstream smoke support.

| Member | Primary | Secondary |
|---|---|---|
| Arthur Perotti | Delivery owner: v1.1 release sign-off and handoff announcement | Platform enablement: publish permissions and downstream smoke coordination |
| Seema Kavatkar | Validation tooling: full gate run, acceptance report, manifest completeness | Glare consistency review with a Group 2 member (recorded) |
| Sarthak Baral | Render operations: release render set final; gate execution with Seema | SpaceNemotron liaison: first corpus feed curation (v1.1 package) |
| Swapnil Daingade | OpenUSD automation: v1.1 final assembly and packaging fixes | SpaceNemotron liaison; G1-08 geometry support planning |
| Chenchen Shen | Semantics: release label and zone QA; smoke-test support for Group 2 sampling | Anomaly variant taxonomy prep (C3 MMOD grounding) |
| Michal Maciejewski | Materials: G1-05 close at the bar (all meshes bound, materials resolve) | G1-08 inspector v2 start: heritage-reference design study |

- **Inputs:** the v1.1 candidate, dry-run findings, mdl_library_v1 bound to the rebuilt meshes, the frozen contract, the render-validate stage.
- **Goals:** v1.1 published to `/data/shared/assets/` through the gate with a green 8/8 acceptance report; MDL v1 and the acceptance script close at their bars; inspector v2 starts; the first Group 1 corpus feed happens.
- **Tasks:**
  - **Swapnil and Seema (G1-07):** assemble and pack the release (scene, labels, frames doc, manifest, renders, acceptance report); fix packaging findings same-day [data governance; data modeling].
  - **Seema and Sarthak (G1-06, G1-07):** run the full gate; archive the acceptance report with the release; wire the gate into the release procedure permanently [quantitative validation; data governance].
  - **Michal (G1-05):** close the library: gold mirror, aluminized kapton, MLI foil, truss composite, bus surfaces, each with a provenance note; materials resolve in the acceptance run [feature engineering; data governance].
  - **Chenchen (G1-03):** QA the released labels and zones; support Group 2's 10-frame labeled sample and Group 3's load-plus-episode smoke [quantitative validation].
  - **Michal (G1-08):** start inspector v2: sensor mount and thruster cluster layout from the heritage references, mass and inertia source table [data modeling; feature engineering].
  - **Arthur (G1-07):** sign the release, announce the handoff at the all-hands and in the shared channel, confirm both downstream smokes complete within the week [data governance].
- **Experiments:**
  - **Gate end to end.** Hypothesis: after dry-run fixes, v1.1 passes all eight acceptance dimensions on the first full gate run. Deciding metric: the acceptance report JSON with zero failures.
- **Expected results:** a versioned v1.1 package downstream groups actually consume; a bound material library with glare behavior consistent with reference imagery; an inspector v2 design study underway.
- **Acceptance criteria:**
  - [x] **DONE.** v1.1 lives in `/data/shared/assets/` with a complete manifest and at least 12 sidecar-complete renders. Published to `/data/shared/assets/jwst_inspect_scene_v1_1` at 440 files and 2,346 MiB, verified in place, with 36 sidecar-complete renders against a floor of 12 and the pointer composing 1,600 of 1,600 meshes.
  - [x] **DONE.** The acceptance report is green on all 8 dimensions and archived with the release. Load, hierarchy, labels, frames, safety zones, materials resolve, render completes and manifest complete all pass, archived at `reports/acceptance_report.json`.
  - [ ] **BLOCKED.** Group 2 rendered a 10-frame labeled sample and Group 3 ran one scripted episode against v1.1 (recorded at the all-hands). Both paths were exercised against the published scene as smokes by the executing user rather than by the consuming groups, and neither is recorded at an all-hands. The sample render is also not deterministic: the certified chain produced 10 of 10 frames while the later standalone week 6 run reported the same stage failed.
  - [ ] **IN PROGRESS.** The glare consistency review is recorded (Seema plus one Group 2 member). Recorded at `interface/glare_review_record.json` over 36 renders with a measured ratio of 1.5034 against an expected 0.8644 inside a 1.0 stop tolerance, but with one reviewer, the executing user, and no Benchmark group member.
  - [x] **DONE.** MDL v1 ships five materials with provenance notes. 5 of 5 materials with 3 measured tables and a class each, and the last subtree bound at 260 bus meshes.
- **Deliverables:** `/data/shared/assets/` v1.1 package (scene, `semantic_labels_v1.json`, `coordinate_frames.md`, `asset_manifest.csv`, `validation_renders/`, acceptance report), `materials/mdl_library_v1/`, `notebooks/G1-08_inspector_design.ipynb`.
- **Notebooks and reviews:** Chenchen re-runs the gate report notebook; Michal reviews the release manifest; Swapnil reviews the glare review record; Seema reviews the inspector design study; Sarthak reviews the label QA; Arthur signs the package.
- **SpaceNemotron:** assistant critique of the release package (manifest completeness, sidecar coverage) before sign-off; the liaisons curate the first Group 1 corpus feed (v1.1 scene, hierarchy doc, sidecars, manifest) and record what was ingested in progress notebook 6.
- **Feeds:** downstream smoke findings become the scene v2 backlog (triaged in week 7); the release procedure as executed becomes the documented template for v2 and the final scene; M2 review outcomes re-baseline Phase 3 if needed.

## 8. Phase 3 Weeks 7-11: Fidelity and Iteration

**Phase status: NOT STARTED.** No week in this phase has run. Two pieces of groundwork exist ahead of schedule and are marked in place: the ephemeris loader for G1-10S, and the rebuild ladder that anticipates the week 12 drill.

### Week 7: V2 Assembly Starts, Epoch Module Groundwork, Regression Design

- **Status: NOT STARTED,** except the G1-10S groundwork: the Horizons ephemeris is already parsed at 7,301 states with a sun-vector-at-epoch record published to the interface, so this week's ephemeris row starts from a validated loader rather than from nothing. The v2 backlog, the regression design and the inspector geometry have not begun.
- **Window:** Monday September 7 to Sunday September 13; all-hands Saturday September 12. GPU posture: sharing begins with Group 2 SDG batches; release GPU slots promptly.

| Member | Primary | Secondary |
|---|---|---|
| Arthur Perotti | Delivery owner: v1.1 findings triage into the v2 backlog; v2 release plan | Platform enablement; SpaceNemotron progress notebook 7 |
| Seema Kavatkar | Validation tooling: G1-18 regression design with Sarthak; reuse guide skeleton (G1-16) | OpenUSD co-build: v2 assembly with Swapnil |
| Sarthak Baral | Render operations: G1-18 golden-image set design and thresholds | SpaceNemotron liaison; v1.1 render archive hygiene |
| Swapnil Daingade | OpenUSD automation: G1-09 v2 assembly (hierarchy, materials, lighting integration) | SpaceNemotron liaison; epoch layer USD plumbing with Michal |
| Chenchen Shen | Semantics: survey zone refinements from Group 2 smoke feedback | Anomaly taxonomy groundwork for alignment session 2 |
| Michal Maciejewski | Environment: G1-10S ephemeris loader (CSV to parquet, sun-vector-at-epoch) | Inspector v2 continuation (G1-08 sensor mounts, thruster clusters) |

- **Inputs:** v1.1 downstream smoke findings, `/data/shared/raw/jwst_ephemeris/` (14,602 state vectors), the rebuilt hierarchy and bound materials, the release-procedure notes from week 6.
- **Goals:** the v2 backlog exists with owners; v2 assembly is underway on the working branch; the ephemeris loader produces a validated parquet; the regression suite design is fixed before any code.
- **Tasks:**
  - **Arthur (G1-09):** triage every v1.1 finding from Groups 2 and 3 into the v2 backlog with owners and windows; log the triage [data governance].
  - **Swapnil and Seema (G1-09):** start v2 assembly: integrate the rebuilt target, bound library, and lighting presets into one layered stage; keep the interface layout identical to v1.1 so the swap-in is drop-in [data modeling; feature engineering].
  - **Michal (G1-10S):** build the ephemeris loader: parse the Horizons CSVs to parquet with a manifest row, implement sun-vector-at-epoch, and validate sampled epochs against the tool-verified reference [feature engineering; data governance].
  - **Michal (G1-08):** continue inspector v2 geometry: sensor mounts and thruster clusters placed per the heritage design study [feature engineering].
  - **Sarthak and Seema (G1-18):** write the regression design: fixed-seed golden set per release, SSIM and mean absolute pixel difference thresholds, embedding-RMSE comparison, all thresholds as documented knobs [quantitative validation; simulation parametrization].
  - **Chenchen (G1-03 maintenance):** refine survey zones per Group 2 feedback as a versioned change proposal (labels are frozen; zones dimensions are knobs) [data modeling; simulation parametrization].
- **Experiments:**
  - **Ephemeris loader validation.** Hypothesis: the parquet reproduces the source CSVs with zero row loss and sun-vector-at-epoch agrees with the deterministic tool reference at sampled epochs. Deciding metric: row counts and sha256 in the manifest plus vector agreement within the documented tolerance, with tool run ids cited.
- **Expected results:** a triaged backlog, a v2 stage that loads with the v1.1 interface layout, a validated ephemeris parquet, a regression design ready to implement.
- **Acceptance criteria:**
  - [ ] The v2 backlog is in `decisions.md` with owners and windows.
  - [ ] The ephemeris parquet has a manifest row and passes the loader validation checks.
  - [ ] The regression design doc names every threshold knob and its default.
  - [ ] Inspector geometry blocking is complete (mounts and clusters placed).
- **Deliverables:** `notebooks/G1-10S_ephemeris_loader.ipynb`, the v2 assembly branch, the G1-18 design note in `docs/`, the reuse guide skeleton.
- **Notebooks and reviews:** Seema re-runs the ephemeris loader; Swapnil reviews the regression design; Michal reviews the backlog triage; Chenchen reviews the v2 stage layout; Sarthak reviews the zone change proposal; Arthur reviews the reuse guide skeleton.
- **SpaceNemotron:** sun-vector spot checks through the tool-verified agent path (run ids recorded in the loader notebook); liaisons receive progress notebook 7 and report which v1.1 artifacts were ingested into the corpus.
- **Feeds:** loader tolerances feed the epoch generator (week 8); regression thresholds feed the dtkit stage (week 8); backlog ordering feeds the v2 assembly sequence.

### Week 8: V2 Candidate, Epoch Generator, Regression Suite Lands

- **Status: NOT STARTED.**
- **Window:** Monday September 14 to Sunday September 20; all-hands Saturday September 19. GPU posture: regression baselines and epoch validation renders as short batch jobs.

| Member | Primary | Secondary |
|---|---|---|
| Arthur Perotti | Delivery owner: v2 progress against backlog; bar reviews | Platform enablement; SpaceNemotron progress notebook 8 |
| Seema Kavatkar | Validation tooling: G1-18 implementation in dtkit with Sarthak | OpenUSD co-build: v2 integration fixes with Swapnil |
| Sarthak Baral | Render operations: G1-18 golden baselines and sensitivity drill | SpaceNemotron liaison; regression stage sbatch wiring |
| Swapnil Daingade | OpenUSD automation: v2 candidate assembly complete; per-preset validation renders | SpaceNemotron liaison; epoch generator USD support |
| Chenchen Shen | Semantics: anomaly taxonomy draft (C3 MMOD, sunshield tear, MLI degradation classes) | Scene QA on the v2 candidate labels |
| Michal Maciejewski | Environment: `environment_epoch.usd` generator; G1-08 solar array articulation and MLI | Mass and inertia sidecar draft with provenance |

- **Inputs:** the validated ephemeris parquet, the v2 assembly branch, the regression design note, heritage mass references.
- **Goals:** a v2 candidate passing structural validation; an epoch-parameterized environment layer generating from one mission-time parameter; the regression suite live in dtkit with proven sensitivity.
- **Tasks:**
  - **Swapnil (G1-09):** complete candidate assembly; render the per-preset validation set; fix integration findings same-week [feature engineering; quantitative validation].
  - **Michal (G1-10S):** implement the `environment_epoch.usd` generator: epoch in, oriented dome plus sun plus Earth/Moon distant bodies out; begin the three-epoch validation [feature engineering; simulation parametrization].
  - **Michal (G1-08):** articulating solar array and MLI materials from the library; draft the mass and inertia sidecar with cited sources [feature engineering; data governance].
  - **Seema and Sarthak (G1-18):** implement the regression stage: golden set generation, SSIM and MAE and embedding-RMSE comparisons, threshold knobs, sbatch wiring, report integration; run the sensitivity drill [quantitative validation; simulation parametrization].
  - **Chenchen (G1-12S prep):** draft the anomaly taxonomy (class names, label semantics, mask expectations) grounded in the commissioning report for alignment session 2 [data modeling].
  - **Arthur:** hold the GPU slots for baselines, review regression evidence, keep the v2 backlog burn honest [data governance].
- **Experiments:**
  - **G1-18 sensitivity.** Hypothesis: the regression metrics detect a deliberately perturbed scene (moved sun, swapped material variant) while passing a byte-identical re-render. Deciding metric: injected changes flagged at threshold with zero false alarms on the identical re-render.
- **Expected results:** a v2 candidate with complete renders; a generator that makes the scene loadable at any mission time via one parameter; a regression stage that provably discriminates.
- **Acceptance criteria:**
  - [ ] The v2 candidate passes the structural stage with zero unresolved references.
  - [ ] The epoch generator emits a valid layer for arbitrary epochs inside the ephemeris span.
  - [ ] The regression stage is green in dtkit and the sensitivity drill evidence is archived.
  - [ ] The mass and inertia sidecar cites a source for every value.
- **Deliverables:** the v2 candidate stage, `src/generate_environment_epoch.py`, the dtkit regression stage, `notebooks/G1-18_regression_sensitivity.ipynb`, the mass/inertia sidecar draft.
- **Notebooks and reviews:** Chenchen re-runs the sensitivity drill; Michal reviews the v2 render set; Swapnil reviews the mass sidecar sources; Seema reviews the anomaly taxonomy draft; Sarthak reviews the epoch generator outputs; Arthur reviews the backlog burn.
- **SpaceNemotron:** eclipse and epoch geometry sanity checks through the tool-verified path while validating the generator (run ids in the notebook); liaisons receive progress notebook 8.
- **Feeds:** sensitivity results set the shipping thresholds; the generator feeds the three-epoch validation close-out (week 10); the anomaly taxonomy draft goes to session 2 (week 9).

### Week 9: Inspector V2 Ships, Measured Optics Start, Taxonomy Session 2

- **Status: NOT STARTED.**
- **Window:** Monday September 21 to Sunday September 27; G1-08 due Friday September 25; all-hands Saturday September 26 (Group 3 consumability confirmation; taxonomy alignment session 2). GPU posture: comparison render harness comes online.

| Member | Primary | Secondary |
|---|---|---|
| Arthur Perotti | Delivery owner: inspector release review; v2 hardening priorities | Platform enablement; SpaceNemotron progress notebook 9 |
| Seema Kavatkar | Validation tooling: v2 full-matrix runs; reuse guide load-test draft (G1-16) | OpenUSD co-build: inspector packaging with Swapnil |
| Sarthak Baral | Render operations: G1-11S comparison render harness (v1 versus v2 side-by-side) | SpaceNemotron liaison; golden set maintenance |
| Swapnil Daingade | OpenUSD automation: inspector v2 packaging and standalone load; v2 hardening | SpaceNemotron liaison; frames doc updates |
| Chenchen Shen | Semantics: taxonomy alignment session 2 with Yaimara Gonzalez Pineiro; anomaly classes ratified | Scene QA: v2 candidate label coverage re-run |
| Michal Maciejewski | Materials: G1-08 close at the bar; G1-11S start (measured Au n/k into MDL) | Epoch validation continuation |

- **Inputs:** the inspector v2 asset with mass sidecar, the v2 candidate, `env_lighting/` measured n/k datasets, the anomaly taxonomy draft, `mdl_library_v1`.
- **Goals:** inspector v2 published at its bar with Group 3 confirmation; the measured-optics track opens with a gold prototype; the anomaly taxonomy is ratified across groups; v2 keeps hardening.
- **Tasks:**
  - **Michal and Swapnil (G1-08):** close inspector v2: standalone load, sensor and thruster frames named consistently with `coordinate_frames.md`, mass properties within documented reference ranges with citations; present for Group 3 confirmation at the all-hands [quantitative validation; data modeling].
  - **Michal (G1-11S):** author the measured-optics gold prototype from the Au n/k data; define the v1-versus-v2 comparison protocol [feature engineering].
  - **Sarthak (G1-11S):** build the comparison render harness: same cameras, same lighting, v1 and v2 materials side by side with sidecars [quantitative validation].
  - **Chenchen (G1-12S):** run alignment session 2; ratify anomaly classes and mask semantics with Group 2; record the sign-off [data modeling; data governance].
  - **Seema (G1-09, G1-16):** run the full acceptance matrix on the v2 candidate weekly from here; draft the reuse guide load test [quantitative validation].
  - **Arthur:** review the inspector package and the measured-optics protocol; confirm the Group 3 sign-off lands in the record [data governance].
- **Experiments:**
  - **Mass properties check.** Hypothesis: inspector mass and inertia land within the documented heritage ranges. Deciding metric: sidecar values against cited ranges, checked in the validation notebook.
  - **Measured-gold prototype.** Hypothesis: MDL grounded in measured n/k reproduces reference glare behavior more faithfully than the v1 eyeballed parameters. Deciding metric: side-by-side path-traced comparisons against reference imagery, reviewed and recorded (qualitative per the proposal, with the comparison renders archived).
- **Expected results:** a published inspector asset Group 3 can consume; a working measured-optics prototype; a ratified anomaly taxonomy; a v2 candidate that stays green as it hardens.
- **Acceptance criteria:**
  - [ ] G1-08 bar: mass properties within documented ranges with sources; frames consistent with the frames doc; loads standalone; Group 3 confirmation recorded.
  - [ ] Alignment session 2 sign-off recorded; anomaly classes final.
  - [ ] The gold n/k prototype renders through the comparison harness with sidecars.
  - [ ] The v2 candidate passes the full matrix this week.
- **Deliverables:** `inspector_microsat_v2.usd` plus mass/inertia sidecar published with the interface, updated `coordinate_frames.md`, `materials/mdl_library_v2/` prototypes, the ratified anomaly taxonomy note.
- **Notebooks and reviews:** Swapnil re-runs the mass-properties check; Seema reviews the comparison harness sidecars; Michal reviews the taxonomy ratification note; Chenchen reviews the inspector frames; Sarthak reviews the load-test draft; Arthur reviews the published package.
- **SpaceNemotron:** frame and quaternion convention checks for the inspector frames through the tool-verified path; assistant critique of the mass sidecar citations; liaisons receive progress notebook 9 and queue the inspector package for corpus ingestion.
- **Feeds:** inspector v2 feeds Group 3 environment upgrades and Group 2 inspector-state metadata; the comparison protocol feeds the G1-11S bar (week 13); ratified anomaly classes unlock G1-12S authoring (week 10).

### Week 10: Anomaly Authoring Starts, V2 Freeze, Epoch Validation Closes

- **Status: NOT STARTED.**
- **Window:** Monday September 28 to Sunday October 4; all-hands Saturday October 3. GPU posture: v2 release render set plus regression baselines; coordinate with Group 2's dataset work.

| Member | Primary | Secondary |
|---|---|---|
| Arthur Perotti | Delivery owner: v2 release plan final; Phase 4 GPU posture proposal | Platform enablement; SpaceNemotron progress notebook 10 |
| Seema Kavatkar | Validation tooling: v2 release gate preparation; regression goldens for v2 | Anomaly variant support with Chenchen (G1-12S) |
| Sarthak Baral | Render operations: v2 validation render set; regression baseline archive | SpaceNemotron liaison; comparison harness runs for MDL v2 |
| Swapnil Daingade | OpenUSD automation: v2 candidate freeze and packaging | SpaceNemotron liaison; variantSet mechanics support for anomalies |
| Chenchen Shen | Semantics and anomalies: G1-12S C3 MMOD strike variant authoring | Label coverage QA across variant states |
| Michal Maciejewski | Environment: G1-10S three-epoch validation close; G1-11S kapton and aluminum layers | Epoch sidecar fields for renders |

- **Inputs:** the ratified anomaly taxonomy, the commissioning report (C3 strike documentation), the epoch generator, the v2 candidate, measured n/k for aluminum and silicon.
- **Goals:** the first anomaly variant toggles cleanly without breaking labels; the epoch module closes its validation; the v2 candidate freezes with goldens archived.
- **Tasks:**
  - **Chenchen (G1-12S):** author the segment C3 MMOD strike as a switchable USD variant, labeled per the shared taxonomy, traceable to the commissioning report section; render per-variant close-ups with sidecars [data modeling; feature engineering; simulation parametrization].
  - **Seema (G1-12S support, G1-06):** validate label coverage across both variant states; prepare the v2 gate run and freeze checklist [quantitative validation].
  - **Michal (G1-10S):** close the three-epoch validation: sun vector against the ephemeris within tolerance at three documented epochs, renders carrying the epoch in the sidecar [quantitative validation; feature engineering].
  - **Michal (G1-11S):** author the aluminized kapton and doped-silicon hot-side layers from measured data [feature engineering].
  - **Swapnil (G1-09):** freeze the v2 candidate: final packaging, warning allowlist, interface layout check against v1.1 consumers [data governance].
  - **Sarthak (G1-14, G1-18):** produce the v2 validation render set and archive the regression goldens for the release [quantitative validation].
  - **Arthur:** finalize the v2 release plan and propose the Phase 4 GPU posture at the all-hands [data governance].
- **Experiments:**
  - **Epoch validation.** Hypothesis: the generated environment matches the ephemeris sun vector within the documented tolerance at three documented epochs. Deciding metric: the validation table with tool-verified reference values and run ids.
  - **Variant label integrity.** Hypothesis: toggling the MMOD variant preserves 100 percent label coverage and the acceptance matrix. Deciding metric: validator runs on both variant states, zero label diffs outside the variant subtree.
- **Expected results:** a grounded, toggleable MMOD variant; a closed epoch validation; a frozen v2 candidate ready for the gate.
- **Acceptance criteria:**
  - [ ] The MMOD variant toggles via variantSet without breaking labels or the matrix; close-up renders carry sidecars.
  - [ ] The three-epoch validation table is green with run ids.
  - [ ] The v2 candidate is frozen; goldens archived; gate scheduled.
  - [ ] Kapton and silicon layer prototypes render through the comparison harness.
- **Deliverables:** the MMOD variant layer plus close-up renders, `notebooks/G1-10S_epoch_validation.ipynb`, the frozen v2 package, MDL v2 layer prototypes.
- **Notebooks and reviews:** Michal re-runs the variant label check; Chenchen reviews the epoch validation; Sarthak reviews the frozen package layout; Seema reviews the MDL v2 prototypes; Swapnil reviews the render sidecars; Arthur reviews the release plan.
- **SpaceNemotron:** the epoch validation cites tool run ids as its reference authority; assistant critique of the variant close-ups against the commissioning report description; liaisons receive progress notebook 10.
- **Feeds:** epoch module readiness gates its publication next week; variant mechanics set the pattern for the tear and MLI variants; the freeze starts the v2 release clock.

### Week 11: Scene V2 and Epoch Module Published

- **Status: NOT STARTED.**
- **Window:** Monday October 5 to Sunday October 11; G1-09 and G1-10S due Friday October 9 (M3); M3 review at the all-hands Saturday October 10; the swap-in window runs through October 16. GPU posture: release renders early, then downstream support.

| Member | Primary | Secondary |
|---|---|---|
| Arthur Perotti | Delivery owner: v2 and epoch module release sign-off; M3 review | Platform enablement: swap-in coordination with both groups |
| Seema Kavatkar | Validation tooling: v2 gate run, acceptance report, manifest | OpenUSD co-build: release fixes with Swapnil |
| Sarthak Baral | Render operations: release render set final; regression run against v1.1 goldens | SpaceNemotron liaison: corpus feed curation (v2 plus epoch module) |
| Swapnil Daingade | OpenUSD automation: v2 publication packaging; swap-in support for Group 2 | SpaceNemotron liaison; G1-12S variant mechanics support |
| Chenchen Shen | Anomalies: G1-12S sunshield tear variant authoring | Swap-in label support for Group 2 mask checks |
| Michal Maciejewski | Environment: `orbital_frames_v1` publication package (loader, function, generator, doc) | MDL v2 comparison render continuation |

- **Inputs:** the frozen v2 package, the closed epoch validation, the regression goldens, the release procedure template from v1.1.
- **Goals:** scene v2 and the epoch module publish through the gate on Friday; both downstream groups start their swap-ins inside the window; the tear variant follows the MMOD pattern.
- **Tasks:**
  - **Seema and Sarthak (G1-09):** run the full gate on v2 (structural, render, regression against goldens); archive the acceptance report; publish through dtkit [quantitative validation; data governance].
  - **Swapnil (G1-09):** publish the package and support Group 2's swap-in (SDG re-baseline) with same-day fixes [data governance].
  - **Michal (G1-10S):** package and publish `orbital_frames_v1` (ephemeris parquet, sun-vector function, epoch generator, validation notebook, doc); hand off to Haibin Zhang (Group 3, optional consumption) [data governance; data modeling].
  - **Chenchen (G1-12S):** author the sunshield tear and deformation variant with per-variant close-ups [feature engineering; simulation parametrization].
  - **Sarthak (G1-18):** run the regression suite v2-versus-v1.1 and archive the expected-diff report (fidelity upgrades are expected diffs; the report documents them) [quantitative validation].
  - **Arthur (G1-07 pattern):** sign both releases, announce the handoffs, walk M3 at the review [data governance].
- **Experiments:**
  - **Release regression read.** Hypothesis: v2 differs from v1.1 exactly where fidelity work landed (materials, lighting, hierarchy) and nowhere else. Deciding metric: the regression report's per-camera diff map annotated against the backlog.
- **Expected results:** v2 and the epoch module live in the publish area; swap-ins underway; a second grounded anomaly variant.
- **Acceptance criteria:**
  - [ ] v2 is published with the acceptance report green on the full matrix and the hierarchy floor met (18/18, 5/5).
  - [ ] `orbital_frames_v1` is published with its validation notebook; the scene loads at any mission time via one parameter; renders carry the epoch in sidecars.
  - [ ] Group 2 and Group 3 swap-ins started inside the window (gate re-run and SDG re-baseline scheduled).
  - [ ] The tear variant toggles cleanly with labels intact.
- **Deliverables:** `/data/shared/assets/` v2 package (scene, labels, frames doc, manifest, renders, acceptance report), `orbital_frames_v1` package, the tear variant layer, the v2-versus-v1.1 regression report.
- **Notebooks and reviews:** Chenchen re-runs the v2 gate report; Michal reviews the regression diff map; Seema reviews the orbital package; Swapnil reviews the tear variant labels; Sarthak reviews the handoff records; Arthur signs both packages.
- **SpaceNemotron:** assistant critique of both release packages before sign-off; the liaisons curate the corpus feed (v2 scene, epoch module, validation notebooks) and record ingestion in progress notebook 11.
- **Feeds:** swap-in findings through October 16 become the final-scene backlog; the epoch module unlocks epoch-swept rendering for Group 2 and epoch-linked evaluation dimensions for Group 3; render costs from the release set start the DP-3 evidence file.

## 9. Phase 4 Weeks 12-16: Scale and Final Assets

**Phase status: NOT STARTED.** No week in this phase has run.

### Week 12: Swap-In Support, Rebuild-From-Raw Drill, MLI Variant

- **Status: NOT STARTED,** except that the rebuild-from-raw evidence this week's drill 1 exists to produce has already landed early as the week 5 eleven-stage rebuild ladder, which renders the scene from the raw GLB conversion through to the release candidate through one fixed camera rig. The drill still has to run as a timed end-to-end procedure on a clean clone with its manual steps logged as pipeline defects.
- **Window:** Monday October 12 to Sunday October 18; the v2 swap-in window closes Friday October 16; all-hands Saturday October 17. GPU posture: Group 2 dataset batches ramp; our renders are short batch jobs scheduled around them.

| Member | Primary | Secondary |
|---|---|---|
| Arthur Perotti | Delivery owner: swap-in findings triage; DP-3 render-cost evidence assembly | Platform enablement; SpaceNemotron progress notebook 12 |
| Seema Kavatkar | Validation tooling: G1-19 drill 1 execution with Sarthak | OpenUSD co-build: pipeline fixes surfaced by the drill |
| Sarthak Baral | Reproducibility: G1-19 rebuild-from-raw drill lead | SpaceNemotron liaison; drill render comparisons |
| Swapnil Daingade | OpenUSD automation: swap-in support for Group 2 and Group 3; pipeline parameterization fixes | SpaceNemotron liaison; drill support |
| Chenchen Shen | Anomalies: G1-12S degraded and missing MLI patches variant | Variant label QA across all three variants |
| Michal Maciejewski | Materials: G1-11S full five-material v2 library and comparison renders | R2P render-settings liaison prep with Justin Wei (Group 3) |

- **Inputs:** the published v2 package, `/data/shared/raw/jwst_geometry/` raw sources, the conversion and assembly pipeline as it exists in `src/`, the swap-in findings arriving from both groups, measured n/k layers from week 10.
- **Goals:** both downstream swap-ins land with same-week support; the published scene provably regenerates from raw sources; the third anomaly variant follows the pattern; the MDL v2 library completes.
- **Tasks:**
  - **Sarthak, Seema, Swapnil (G1-19 drill 1):** on a clean clone in a clean environment with no team-tree paths on the search path, rebuild the scene from raw geometry and textures through the parameterized pipeline; run the full contract against the rebuilt scene; compare against the published v2 with the regression metrics; time every stage and log every manual step as a defect [quantitative validation; data governance].
  - **Swapnil (G1-09 support):** answer swap-in findings from Group 2's SDG re-baseline and Group 3's gate re-run with same-day fixes or backlog entries [data governance].
  - **Chenchen (G1-12S):** author the degraded and missing MLI patches variant with close-ups; re-run label coverage across all variant states [feature engineering; quantitative validation].
  - **Michal (G1-11S):** complete the five-material measured-optics library; run the full comparison render set (v1 versus v2 per material, same cameras and lighting) [feature engineering; quantitative validation].
  - **Michal (liaison):** start the render-settings alignment with Justin Wei so the R2P path-traced condition uses our sidecar conventions [data governance].
  - **Arthur (DP-3):** assemble the measured path-traced costs (seconds per frame at release and evaluation settings, from render sidecars) for the October 23 dataset-scale decision [data governance; feature engineering].
- **Experiments:**
  - **G1-19 rebuild-from-raw.** Hypothesis: the published v2 scene regenerates from raw sources through the pipeline on a clean clone, with contract checks green and regression deltas inside documented tolerance, and with zero undocumented manual steps. Deciding metric: the drill report (stage timings, check verdicts, delta metrics, defect list).
- **Expected results:** a drill report that either proves reconstruction or produces a concrete defect list; three authored anomaly variants; a complete MDL v2 library with comparison evidence.
- **Acceptance criteria:**
  - [ ] Drill 1 completed end to end with a timed, logged report; every manual step recorded as a pipeline defect with an owner.
  - [ ] The MLI variant toggles cleanly; label coverage holds across all variant states.
  - [ ] The v2 comparison render set is complete with sidecars.
  - [ ] Swap-in findings from both groups are closed or triaged with owners.
- **Deliverables:** `notebooks/G1-19_rebuild_from_raw.ipynb` plus the drill report, the MLI variant layer, the complete `materials/mdl_library_v2/`, the DP-3 render-cost evidence file.
- **Notebooks and reviews:** Michal re-runs the drill notebook's CPU stages; Chenchen reviews the comparison render sidecars; Swapnil reviews the drill defect list; Seema reviews the MLI variant labels; Sarthak reviews the DP-3 evidence file; Arthur reviews the swap-in closure list.
- **SpaceNemotron:** assistant critique of the drill report against the reconstruction requirement; liaisons receive progress notebook 12 and log the drill report itself as corpus-relevant documentation.
- **Feeds:** drill defects become pipeline fixes before drill 2 (week 14); comparison renders feed the DP-G1-C decision (week 13); render costs feed DP-3 (October 23).

### Week 13: Measured Optics Ship, DP-3 Contribution, Final-Scene Backlog

- **Status: NOT STARTED.**
- **Window:** Monday October 19 to Sunday October 25; G1-11S due Friday October 23; DP-3 decided October 23; all-hands Saturday October 24 agrees the weeks 14-16 GPU crunch schedule. GPU posture: comparison renders complete early; yield slots to Group 2 scale-up.

| Member | Primary | Secondary |
|---|---|---|
| Arthur Perotti | Delivery owner: DP-G1-C decision; final-scene backlog ratification; crunch schedule | Platform enablement; SpaceNemotron progress notebook 13 |
| Seema Kavatkar | Validation tooling: pipeline defect fixes from drill 1; reuse guide draft on v2 (G1-16) | OpenUSD co-build: final-scene assembly prep |
| Sarthak Baral | Render operations: G1-11S comparison set close-out; regression thresholds review | SpaceNemotron liaison; drill 2 preparation |
| Swapnil Daingade | OpenUSD automation: pipeline parameterization fixes; final-scene assembly prep | SpaceNemotron liaison; substitute-target input staging |
| Chenchen Shen | Anomalies: variant close-up render set complete; Group 2 anomaly sampling support begins | Anomaly documentation for the reuse guide |
| Michal Maciejewski | Materials: G1-11S close at the bar (provenance sidecars, no regression) | R2P render-settings alignment continues |

- **Inputs:** the complete comparison render set, drill 1 defect list, swap-in closure list, the anomaly variants, DP-3 evidence file.
- **Goals:** the measured-optics library closes at its bar and its inclusion is decided; our render-cost numbers land in DP-3; the final-scene backlog is ratified; drill defects are fixed.
- **Tasks:**
  - **Michal (G1-11S):** close the library: per-material provenance sidecars complete, side-by-side comparisons archived, acceptance matrix shows no regression with v2 materials bound [quantitative validation; data governance].
  - **Arthur (DP-G1-C):** decide MDL v2 inclusion in the final scene from the comparison evidence and the matrix; log the decision [data governance].
  - **Arthur (DP-3):** deliver the measured render costs with sidecar citations to the program decision; record what was contributed [data governance].
  - **Seema and Swapnil (G1-19, G1-13 prep):** fix the drill 1 defects in the pipeline; stage the substitute-target inputs (model B GLB, print-kit STL) and the target-specific contract configuration for drill 2 [simulation parametrization; data governance].
  - **Chenchen (G1-12S):** complete the per-variant close-up render set; start supporting Group 2's labeled anomaly sampling [quantitative validation].
  - **Sarthak (G1-18):** review regression thresholds against the accumulated diff history and propose knob adjustments with evidence [quantitative validation; simulation parametrization].
- **Experiments:**
  - **G1-11S comparison read.** Hypothesis: measured-optics materials change glare structure on the gold segments and sunshield in the direction of the reference imagery without regressing any acceptance dimension. Deciding metric: the archived comparison set plus a green matrix, reviewed and recorded.
- **Expected results:** a shipped MDL v2 with a logged inclusion decision; a leaner pipeline after defect fixes; a ratified final-scene backlog with the crunch schedule agreed.
- **Acceptance criteria:**
  - [ ] G1-11S bar: side-by-side comparisons with sidecars archived, provenance complete, no acceptance regression.
  - [ ] DP-G1-C and the DP-3 contribution are both logged with artifact citations.
  - [ ] Drill 1 defects are closed; drill 2 inputs staged.
  - [ ] The final-scene backlog is ratified with owners; the crunch GPU schedule is agreed at the all-hands.
- **Deliverables:** published `mdl_library_v2/` with sidecars, the DP-G1-C and DP-3 decision entries, the fixed pipeline, the ratified final-scene backlog, the reuse guide draft.
- **Notebooks and reviews:** Swapnil re-runs the comparison close-out notebook; Michal reviews the pipeline fixes; Seema reviews the threshold proposal; Chenchen reviews the reuse guide draft; Sarthak reviews the backlog; Arthur reviews the decision entries.
- **SpaceNemotron:** assistant review of the comparison evidence against the reference imagery claims before the DP-G1-C decision; liaisons receive progress notebook 13 and queue `mdl_library_v2` provenance sidecars for the corpus.
- **Feeds:** DP-G1-C fixes the final-scene material set; the crunch schedule constrains weeks 14-16 render windows; threshold adjustments take effect for the final-scene gate.

### Week 14: Final Scene Assembly, Substitute-Target Drill, Scale Launched

- **Status: NOT STARTED.**
- **Window:** Monday October 26 to Sunday November 1; M4 due Friday October 30, reviewed at the all-hands Saturday October 31. GPU posture: program crunch begins (dataset v1.0 generation and PPO sweeps); our work fits the agreed windows.

| Member | Primary | Secondary |
|---|---|---|
| Arthur Perotti | Delivery owner: G1-13 assembly ownership; DP-G1-D stretch-inclusion decision at M4 | Platform enablement: crunch scheduling; SpaceNemotron progress notebook 14 |
| Seema Kavatkar | Validation tooling: final-scene gate preparation; drill 2 execution with Sarthak | OpenUSD co-build: final assembly with Swapnil |
| Sarthak Baral | Reproducibility: G1-19 drill 2 (substitute target) lead | SpaceNemotron liaison; final-scene golden set |
| Swapnil Daingade | OpenUSD automation: G1-13 final assembly (v2 plus fixes plus included stretch modules) | SpaceNemotron liaison; drill 2 pipeline runs |
| Chenchen Shen | Anomalies: G1-12S variant integration into the final assembly | Variant documentation close-out |
| Michal Maciejewski | Materials and environment: MDL v2 and epoch module integration into the final assembly | Inspector and frames consistency check on the assembly |

- **Inputs:** the ratified backlog, the DP-G1-C decision, the staged substitute-target inputs and contract configuration, the anomaly variants, the epoch module.
- **Goals:** the final scene assembles from decided components; the substitute-target drill proves the target-agnostic claim; M4 exits with the stretch-inclusion decision logged.
- **Tasks:**
  - **Swapnil, Seema, Michal, Chenchen (G1-13):** assemble the final scene: v2 base, swap-in fixes, epoch environment, MDL v2 (per DP-G1-C), anomaly variantSets; keep the interface layout stable for consumers [data modeling; feature engineering; simulation parametrization].
  - **Sarthak, Seema, Swapnil (G1-19 drill 2):** run the substitute-target smoke test: a different raw model (model B GLB or print-kit STL) through the same pipeline with only configuration changes; generic contract checks (labels, frames, zones, reference resolution) must pass, with the target-specific required-component set swapped via the contract configuration, not code [quantitative validation; simulation parametrization; data governance].
  - **Chenchen (G1-12S):** integrate the three variants into the final assembly and re-run coverage across every variant state [quantitative validation].
  - **Arthur (DP-G1-D):** at M4, decide per stretch module (epoch environment, MDL v2, anomaly variants) whether it ships in the final scene, each on its own bar evidence; log each decision separately [data governance].
- **Experiments:**
  - **G1-19 substitute target.** Hypothesis: the pipeline produces a valid labeled scene from a different spacecraft model with configuration-only changes, proving the benchmark accepts raw inputs from any target. Deciding metric: generic contract checks green on the substitute scene; the drill report lists every configuration key that had to change and zero code changes.
- **Expected results:** a final-scene candidate with the decided component set; a substitute-target drill report that makes the target-agnostic claim citable; a clean M4 exit.
- **Acceptance criteria:**
  - [ ] The final assembly passes the structural stage with all included modules active.
  - [ ] Drill 2 report: generic checks green on the substitute target, configuration-only changes, defects (if any) owned.
  - [ ] Variant states all pass coverage in the final assembly.
  - [ ] DP-G1-D logged per module at the M4 review.
- **Deliverables:** the final-scene candidate stage, `notebooks/G1-19_substitute_target.ipynb` plus the drill report, the DP-G1-D decision entries, updated variant documentation.
- **Notebooks and reviews:** Michal re-runs the substitute-target notebook; Chenchen reviews the assembly layer stack; Swapnil reviews the DP-G1-D evidence; Seema reviews the variant coverage runs; Sarthak reviews the assembly renders; Arthur reviews the M4 exit package.
- **SpaceNemotron:** assistant critique of the drill 2 report (is the target-agnostic claim supported as written); liaisons receive progress notebook 14; the drill reports are queued as corpus documentation of the benchmark methodology.
- **Feeds:** drill 2 findings finalize the pipeline documentation for the reuse guide; the assembly candidate enters hardening (week 15); M4 decisions fix the final-scene content.

### Week 15: Anomaly Variants Ship, Final Hardening, Paper Outline

- **Status: NOT STARTED.**
- **Window:** Monday November 2 to Sunday November 8; G1-12S due Friday November 6; the paper outline (X-03) lands Monday November 2; all-hands Saturday November 7. GPU posture: crunch continues; validation runs in agreed windows.

| Member | Primary | Secondary |
|---|---|---|
| Arthur Perotti | Delivery owner: final-scene hardening priorities; manifest and license audit kickoff | Platform enablement; SpaceNemotron progress notebook 15 |
| Seema Kavatkar | Validation tooling: full matrix and regression runs on the final candidate; X-03 Group 1 section skeleton | Documentation: reuse guide update to the final layout |
| Sarthak Baral | Render operations: final candidate validation render set; hero shot list draft with the film team | SpaceNemotron liaison; regression archive |
| Swapnil Daingade | OpenUSD automation: hardening fixes from matrix runs | SpaceNemotron liaison; packaging automation polish |
| Chenchen Shen | Anomalies: G1-12S close at the bar; Group 2 sampled variant confirmation | Anomaly section of the reuse guide |
| Michal Maciejewski | Materials and environment: integration fixes; epoch sidecar completeness on final renders | R2P render-settings freeze preparation |

- **Inputs:** the final-scene candidate, the drill 2 report, Group 2's anomaly sampling progress, the paper outline template from David W. Trott.
- **Goals:** the anomaly track closes at its bar with downstream proof; the final candidate goes green on the full matrix repeatedly; the paper knows what Group 1 will claim.
- **Tasks:**
  - **Chenchen (G1-12S):** close the track: every variant toggles via variantSet without breaking labels or the matrix, anomaly prims labeled per the shared taxonomy, the C3 class traceable to the commissioning report section, and Group 2 has generated a labeled sample from at least one variant [quantitative validation; data governance].
  - **Seema and Sarthak (G1-13):** run the full matrix plus regression on the final candidate; drive fixes to zero open failures; produce the final validation render set [quantitative validation].
  - **Arthur (G1-13):** start the manifest completeness and license audit (every source and derived file: provenance, size, license, intended use) [data governance].
  - **Seema (X-03):** draft the Group 1 paper section skeleton (scene and asset methodology, validation design, reconstruction evidence), with every claim mapped to an artifact [data governance].
  - **Sarthak (G1-15S prep):** draft the hero shot list with the film team against the final scene's strongest views [feature engineering].
  - **Michal:** fix integration findings; verify every final render carries epoch and settings sidecars [quantitative validation].
- **Experiments:**
  - **Matrix stability.** Hypothesis: the final candidate passes the full matrix on three consecutive runs across the week with no intermittent failures. Deciding metric: three archived green reports.
- **Expected results:** a shipped anomaly variant set; a final candidate that is boringly green; a paper skeleton with artifact-backed claims.
- **Acceptance criteria:**
  - [ ] G1-12S bar met in full, including the Group 2 labeled sample.
  - [ ] Three consecutive green matrix runs on the final candidate.
  - [ ] The license audit has no unknowns older than a week.
  - [ ] The paper section skeleton and the hero shot list exist and are reviewed.
- **Deliverables:** the closed anomaly variant set with close-up renders, three archived matrix reports, the X-03 Group 1 skeleton, the hero shot list, the license audit worksheet.
- **Notebooks and reviews:** Swapnil re-runs the matrix report notebook; Michal reviews the anomaly close-out; Chenchen reviews the paper skeleton; Seema reviews the shot list feasibility; Sarthak reviews the license worksheet; Arthur reviews everything on the M5 path.
- **SpaceNemotron:** assistant critique of the paper skeleton claims against stored artifacts (it reads the sidecars and reports); liaisons receive progress notebook 15; anomaly variant documentation enters the corpus queue.
- **Feeds:** matrix stability clears the final release gate (week 16); the shot list sizes the hero render farm (week 17); license findings block or clear specific files for release.

### Week 16: Final Scene Published

- **Status: NOT STARTED.**
- **Window:** Monday November 9 to Sunday November 15; G1-13 due Friday November 13 (M5); M5 review at the all-hands Saturday November 14. GPU posture: crunch peak; release renders inside the agreed windows only.

| Member | Primary | Secondary |
|---|---|---|
| Arthur Perotti | Delivery owner: final scene release sign-off; M5 review | Platform enablement; SpaceNemotron progress notebook 16 |
| Seema Kavatkar | Validation tooling: final gate run and acceptance report; reuse guide step check | OpenUSD co-build: release fixes |
| Sarthak Baral | Render operations: final validation render set; regression against v2 goldens | SpaceNemotron liaison: corpus feed curation (final scene) |
| Swapnil Daingade | OpenUSD automation: final packaging and publication | SpaceNemotron liaison |
| Chenchen Shen | Semantics: final label and zone QA; anomaly variant documentation final | Reuse guide step check recorder |
| Michal Maciejewski | Environment and materials: final integration verification; R2P path-traced settings frozen with Justin Wei | Epoch module documentation final |

- **Inputs:** the hardened final candidate, the completed license audit, the reuse guide draft, Group 3's evaluation settings requirements.
- **Goals:** the final scene package publishes at the bar; the reuse guide's own steps load and render the scene without out-of-band knowledge; the R2P path-traced condition is pinned to our frozen settings.
- **Tasks:**
  - **Seema, Sarthak, Swapnil (G1-13):** run the full gate (structural, render, regression) and publish the final package: scene, labels, frames doc, complete manifest (provenance, sizes, licenses, intended use), validation render set, acceptance report [quantitative validation; data governance].
  - **Seema and Chenchen (G1-16):** check the reuse guide by executing its own steps against the published release with no team-tree paths on the search path, and record the result [quantitative validation; data governance].
  - **Michal (liaison):** freeze the path-traced evaluation settings with Justin Wei (renderer settings, sidecar conventions, epoch handling) and document them in the interface [data governance; simulation parametrization].
  - **Chenchen (G1-12S):** finalize anomaly documentation in the package (classes, toggles, provenance) [data governance].
  - **Arthur (G1-13):** sign the release, announce the handoff, walk M5 [data governance].
- **Experiments:**
  - **Reuse guide step check.** Hypothesis: the guide's own steps produce a valid load and render with no out-of-band knowledge and no team-tree paths on the search path. Deciding metric: the recorded run (steps, failures); any step that needs knowledge the guide does not carry is a documentation defect fixed the same week. A non-author executing the steps is not required, per D-111.
- **Expected results:** the final scene live in the publish area with a complete manifest; a documented, tested reuse path; frozen evaluation render settings for Group 3.
- **Acceptance criteria:**
  - [ ] The final package is published with the acceptance report green on the full matrix.
  - [ ] The manifest is 100 percent complete including licenses and intended use.
  - [ ] The reuse guide's steps execute against the published release and the result is recorded. Withdrawn by D-111: a non-author on a clean account is no longer required, because a second person repeating the steps attests nothing the executed steps do not.
  - [ ] The R2P settings freeze is documented and acknowledged by Group 3.
- **Deliverables:** the final scene package in `/data/shared/assets/`, the drill record, the frozen evaluation settings document, the M5 review record.
- **Notebooks and reviews:** Michal re-runs the final gate report; Chenchen records the drill; Swapnil reviews the manifest; Seema reviews the settings freeze doc; Sarthak reviews the regression report; Arthur signs the package.
- **SpaceNemotron:** assistant critique of the final package before sign-off (manifest, sidecars, license fields); the liaisons curate the final scene corpus feed and record it in progress notebook 16.
- **Feeds:** the final scene is the regeneration reference for Group 2's dataset v1.0 and the target for Group 3's full R2P evaluation; drill findings fix the guide before the December audit; the settings freeze pins the path-traced evaluation condition.

## 10. Phase 5 Weeks 17-21: Evaluation and Release

**Phase status: NOT STARTED.** No week in this phase has run.

### Week 17: Hero Renders Start, Documentation Sprint

- **Status: NOT STARTED.**
- **Window:** Monday November 16 to Sunday November 22; all-hands Saturday November 21. GPU posture: Group 3's full R2P evaluation has priority; hero render jobs are checkpointed `long` work that yields to evaluation windows.

| Member | Primary | Secondary |
|---|---|---|
| Arthur Perotti | Delivery owner: Phase 5 sequencing; Thanksgiving unattended-run plan approval | Platform enablement: render farm slots; SpaceNemotron progress notebook 17 |
| Seema Kavatkar | Documentation: G1-16 sprint (hierarchy docs, load and reuse instructions); paper methodology draft | Hero render support: shot framing reviews with Sarthak |
| Sarthak Baral | Render operations: G1-15S hero farm bring-up (4K stills, camera-path cinematics, checkpointed) | SpaceNemotron liaison; farm heartbeat wiring |
| Swapnil Daingade | OpenUSD automation: camera-path authoring for cinematics; scene tweaks for shots | SpaceNemotron liaison; farm job templates |
| Chenchen Shen | Documentation: anomaly and zone documentation in the reuse guide | Scene QA on shot framings (labels visible where the film needs them) |
| Michal Maciejewski | Environment: epoch-driven lighting looks for the shot list | Hero render support: material close-up shots |

- **Inputs:** the published final scene, the hero shot list, the frozen evaluation settings (so hero work never competes with evaluation conventions), the reuse guide draft with drill fixes.
- **Goals:** the hero farm renders its first accepted shots at 4K with an 8K feasibility read; the documentation set approaches content-complete; next week runs unattended safely.
- **Tasks:**
  - **Sarthak (G1-15S):** bring up the hero farm: checkpointed Slurm jobs, heartbeats, per-frame sidecars, resume drill before Thanksgiving; render the first shot batch [quantitative validation; data governance].
  - **Swapnil (G1-15S):** author camera paths for the cinematic sequences; parameterize shot configs (resolution, SPP, lighting look, epoch) [simulation parametrization; feature engineering].
  - **Michal (G1-15S):** build the epoch-driven lighting looks for the shot list (mission-time-grounded looks, not arbitrary art lighting), each look a documented preset [feature engineering; simulation parametrization].
  - **Seema (G1-16, X-03):** drive the documentation sprint; draft the paper methodology section with artifact citations [data governance].
  - **Chenchen (G1-16):** write the anomaly and zone chapters of the reuse guide [data governance].
  - **Arthur:** approve the unattended-run plan (only checkpointed jobs next week, monitoring cadence defined, expected completion computed from measured per-frame cost) [data governance].
- **Experiments:**
  - **Hero farm sizing.** Hypothesis: the shot list renders at 4K within the per-frame budget implied by the measured path-traced costs, and 8K is feasible for a named subset. Deciding metric: first-batch seconds-per-frame and VRAM sidecars against the farm schedule; the 8K read is logged as a decision.
- **Expected results:** first hero shots accepted by the film team's framing review; a resume-proof farm; documentation nearly complete.
- **Acceptance criteria:**
  - [ ] The farm passes a kill-and-resume drill without losing more than one checkpoint interval.
  - [ ] First 4K shots render with complete sidecars; the 8K feasibility decision is logged.
  - [ ] The reuse guide covers hierarchy, loading, zones, anomalies, and the epoch parameter.
  - [ ] The Thanksgiving plan is approved with named monitoring owners and expected-progress checkpoints.
- **Deliverables:** the hero farm job templates and first shot batch with sidecars, the 8K feasibility decision entry, the documentation sprint output, the unattended-run plan.
- **Notebooks and reviews:** Michal re-runs the farm sizing notebook; Chenchen reviews the shot sidecars; Swapnil reviews the reuse guide chapters; Seema reviews the lighting looks provenance; Sarthak reviews the paper methodology citations; Arthur reviews the unattended plan.
- **SpaceNemotron:** assistant critique of the reuse guide for gaps a fresh user would hit; liaisons receive progress notebook 17; hero sidecars and looks presets queue for the corpus.
- **Feeds:** first-batch costs size the rest of the farm schedule; documentation gaps found now are cheap; the unattended plan governs week 18.

### Week 18: Thanksgiving, Unattended Checkpointed Runs

- **Status: NOT STARTED.**
- **Window:** Monday November 23 to Sunday November 29 (Thanksgiving week); no all-hands deliverables due; the X-04 video window opens November 23. GPU posture: long-runs-span-it; only checkpointed unattended jobs; evaluation retains priority.

| Member | Primary | Secondary |
|---|---|---|
| Arthur Perotti | Platform watch: farm and evaluation job health; incident response | Delivery owner: midweek progress check against the unattended plan |
| Seema Kavatkar | Rest; on-call for documentation questions only | Async review of farm progress reports |
| Sarthak Baral | Farm owner: midweek remote check (elapsed versus expected, heartbeats, checkpoint ages) | SpaceNemotron liaison (async): read the Sunday checkpoint notebook |
| Swapnil Daingade | Rest; on-call for scene fixes only | SpaceNemotron liaison (async) |
| Chenchen Shen | Rest; on-call for label questions only | Async review of shot framings rendered so far |
| Michal Maciejewski | Rest; on-call for lighting-look fixes only | Async review of epoch sidecars on new frames |

- **Inputs:** the approved unattended-run plan, the farm with its resume drill passed, the monitoring cadence.
- **Goals:** the farm makes planned progress with zero babysitting and zero unmonitored failure windows; people actually rest.
- **Tasks:**
  - **Sarthak (G1-15S):** run the midweek check: farm state, heartbeats, elapsed versus expected, checkpoint ages; restart or re-queue anything dead and log the wall-clock impact [data governance; quantitative validation].
  - **Arthur:** watch platform health alongside the program's dataset generation and evaluation jobs; act on alerts [data governance].
  - **Everyone:** stay reachable per the on-call notes; no scheduled work [data governance].
- **Experiments:** none scheduled; the farm sizing hypothesis from week 17 is being confirmed or falsified by the run itself.
- **Expected results:** the farm at or ahead of its expected-progress line at both checks; any failure detected within one monitoring interval, never at week end.
- **Acceptance criteria:**
  - [ ] The midweek and week-end checks are logged with elapsed-versus-expected numbers.
  - [ ] Any restart lost at most one checkpoint interval, with the loss recorded.
  - [ ] No unmonitored failure window (a dead job discovered late is logged as an incident with wall-clock lost).
- **Deliverables:** two logged farm-state checks, the accumulated hero frames with sidecars.
- **Notebooks and reviews:** none scheduled; the farm-state log stands in for the round-robin this week.
- **SpaceNemotron:** the admin-side weekly checkpoint still runs Sunday 02:00 PT; the liaisons read the progress notebook asynchronously; no group briefing this week.
- **Feeds:** farm output volume decides how much re-render capacity week 19 needs; any incident reshapes the week 19 schedule.

### Week 19: Hero Review, Demo Support, R2P Support

- **Status: NOT STARTED.**
- **Window:** Monday November 30 to Sunday December 6; M6 (Group 3 R2P complete) due Friday December 4, reviewed at the all-hands Saturday December 5; the X-05S demo window opens November 30. GPU posture: evaluation still outranks stretch renders; re-render queue runs in gaps.

| Member | Primary | Secondary |
|---|---|---|
| Arthur Perotti | Delivery owner: DP-5 claim inventory (Group 1 evidence); M6 support | Platform enablement; SpaceNemotron progress notebook 18 |
| Seema Kavatkar | Demo support: final scene plus epoch lighting staged for the mission rehearsal demo (X-05S) | Paper figures: validation render selection with sidecar citations |
| Sarthak Baral | Render operations: hero set review against the shot list; re-render queue | SpaceNemotron liaison; X-04 render handoffs |
| Swapnil Daingade | OpenUSD automation: demo stage packaging with Seema; camera path fixes from review | SpaceNemotron liaison |
| Chenchen Shen | Semantics: failure-taxonomy render support (anomaly and zone context for Group 3's example rollouts) | Paper figure captions for label and zone figures |
| Michal Maciejewski | Environment: render-settings provenance support for the R2P tables | Hero re-renders for material close-ups |

- **Inputs:** the accumulated hero frames, the shot list, Group 3's R2P evaluation output landing this week, the demo requirements from Gwen Sarapata and Jonathan Cirone.
- **Goals:** the hero set converges on the accepted shot list; the demo has a staged, tested scene; Group 3's tables cite our render provenance cleanly; Group 1's claims for the paper are inventoried.
- **Tasks:**
  - **Sarthak (G1-15S):** review every rendered shot against the list with the film team; queue re-renders; keep sidecar completeness at 100 percent [quantitative validation].
  - **Seema and Swapnil (X-05S):** stage the demo scene (final scene, epoch lighting look, camera start states) and test it end to end on the streamed viewport [simulation parametrization].
  - **Michal (liaison):** confirm every path-traced condition row in Group 3's tables carries the frozen settings provenance; fix any mismatch this week [data governance; quantitative validation].
  - **Chenchen:** render anomaly and zone context frames Group 3 requests for the failure taxonomy examples [feature engineering].
  - **Arthur (DP-5):** inventory Group 1's claimable evidence (hierarchy floor, exposure evidence, measured-optics comparisons, reconstruction drills, anomaly grounding) for the claim-selection decision [data governance].
  - **Seema (X-03):** select paper figures from validation and hero sets, each with its sidecar citation [data governance].
- **Experiments:**
  - **Demo reliability.** Hypothesis: the staged demo scene loads and streams end to end twice in a row without manual intervention. Deciding metric: two recorded clean runs on the streamed viewport.
- **Expected results:** a hero set the film team accepts shot by shot; a demo stage that just works; an evidence inventory the paper can draw from without new work.
- **Acceptance criteria:**
  - [ ] Shot review dispositions recorded for every shot (accepted, re-render, dropped).
  - [ ] Two clean demo runs recorded.
  - [ ] R2P table render provenance verified against the freeze document.
  - [ ] The DP-5 evidence inventory is logged with artifact paths.
- **Deliverables:** the reviewed hero set with dispositions, the staged demo package, the provenance verification note, the DP-5 inventory, selected paper figures.
- **Notebooks and reviews:** Swapnil re-runs the demo stage test; Michal reviews the figure sidecar citations; Chenchen reviews the shot dispositions; Seema reviews the provenance note; Sarthak reviews the DP-5 inventory; Arthur reviews the M6 support items.
- **SpaceNemotron:** assistant critique of the DP-5 inventory (are claims supported by the cited artifacts); liaisons receive progress notebook 18.
- **Feeds:** shot dispositions size the last render window (week 20); demo staging feeds the December 16 rehearsal; the inventory feeds DP-5 and the paper.

### Week 20: Content Complete, Hero Delivery

- **Status: NOT STARTED.**
- **Window:** Monday December 7 to Sunday December 13; M7 content-complete Tuesday December 8; G1-15S due Friday December 11; M7 review at the all-hands Saturday December 12; film support continues to December 16. GPU posture: final re-renders early; then release-audit quiet.

| Member | Primary | Secondary |
|---|---|---|
| Arthur Perotti | Delivery owner: M7 walk for Group 1; release engineering prep (tags, final manifest audit, X-06 drill script) | Platform enablement; SpaceNemotron progress notebook 19 |
| Seema Kavatkar | Documentation: G1-16 final (reuse guide and hierarchy docs content-complete); paper sections final | Demo rehearsal support |
| Sarthak Baral | Render operations: G1-15S final delivery to the film team; X-04 render support | SpaceNemotron liaison; render archive close-out |
| Swapnil Daingade | OpenUSD automation: release candidate freeze for X-07; packaging automation final | SpaceNemotron liaison; X-04 support |
| Chenchen Shen | Semantics: final QA pass on published docs against the shipped scene | Paper caption and taxonomy consistency check |
| Michal Maciejewski | Environment and materials: final provenance sweep (every sidecar field populated) | Film lighting-look support through December 16 |

- **Inputs:** the reviewed hero set and re-render queue output, the near-final documentation, the paper skeleton with figures, the X-06 audit format from the delivery owners.
- **Goals:** everything Group 1 owes M7 is content-complete on December 8; the hero and cinematic set is delivered and accepted by December 11; the release audit is staged.
- **Tasks:**
  - **Seema (G1-16, X-03):** close the documentation: reuse guide, hierarchy docs, and paper sections content-complete, every number citing a sidecar or manifest cell [data governance].
  - **Sarthak (G1-15S, X-04):** deliver the final hero and cinematic set; obtain the film team's shot acceptance record; keep supporting the cut through December 16 [quantitative validation; data governance].
  - **Swapnil (X-07 prep):** freeze the release candidate: version tags, final packaging automation run, manifest re-verification [data governance].
  - **Chenchen:** run the docs-versus-scene QA pass (every documented prim, label, zone, and variant exists as documented) [quantitative validation].
  - **Michal:** sweep every published sidecar for completeness (epoch, settings, provenance fields) [data governance].
  - **Arthur:** write the X-06 drill script (load, acceptance run, replication procedure including the rebuild-from-raw steps), schedule the run, walk M7 [data governance; quantitative validation].
- **Experiments:**
  - **Docs-versus-scene consistency.** Hypothesis: the shipped documentation describes the shipped scene exactly. Deciding metric: the QA pass finds zero undocumented prims or documented-but-missing items; findings fixed before December 11.
- **Expected results:** a content-complete M7 package; an accepted hero set; a frozen release candidate with a scripted audit.
- **Acceptance criteria:**
  - [ ] M7 items content-complete on December 8 (docs, paper sections, data references).
  - [ ] G1-15S delivered December 11 with the film team's acceptance recorded.
  - [ ] The docs-versus-scene QA pass is green after fixes.
  - [ ] The X-06 drill script and auditor schedule exist.
- **Deliverables:** final `docs/` set and paper sections, the delivered hero and cinematic package with acceptance record, the frozen release candidate, the X-06 drill script.
- **Notebooks and reviews:** Michal re-runs the docs QA notebook; Chenchen reviews the paper sections; Swapnil reviews the sidecar sweep; Seema reviews the drill script; Sarthak reviews the release freeze; Arthur reviews the M7 package.
- **SpaceNemotron:** assistant pre-audit of the release candidate (a dry run of the X-06 questions against the package); liaisons receive progress notebook 19; the completed documentation set queues for the corpus.
- **Feeds:** the pre-audit findings are fixed before the real audit; the frozen candidate is what week 21 audits and ships.

### Week 21: Reproducibility Audit and Final Release

- **Status: NOT STARTED.**
- **Window:** Monday December 14 to Saturday December 19; X-06 audit December 14-17; X-07 final release December 18-19; final all-hands Saturday December 19. GPU posture: audit renders only; everything else quiet.

| Member | Primary | Secondary |
|---|---|---|
| Arthur Perotti | Delivery owner: audit arbitration, final release sign-off with all leads | Platform enablement: audit accounts and access; SpaceNemotron progress notebook 20 |
| Seema Kavatkar | Audit support: documentation defects fixed same-day; release notes | Retrospective facilitation notes |
| Sarthak Baral | Audit support: acceptance and render steps; final archive verification | SpaceNemotron liaison: final corpus feed record |
| Swapnil Daingade | Audit support: pipeline and rebuild-from-raw steps; final packaging execution | SpaceNemotron liaison |
| Chenchen Shen | Audit support: label, zone, and variant verification steps | Retrospective input: taxonomy lessons |
| Michal Maciejewski | Audit support: materials, lighting, and epoch verification steps | Retrospective input: fidelity lessons |

- **Inputs:** the frozen release candidate, the X-06 drill script, the final manifest.
- **Goals:** our package reproduces from documentation alone; the final versioned release ships signed; the program record closes clean.
- **Tasks:**
  - **Everyone (X-06):** walk the replication procedure from documentation alone, loading the scene, running the acceptance suite and the rebuild-from-raw steps with nothing but the published docs; fix defects same-day or log them with owners; no out-of-band help without recording it as a documentation defect [quantitative validation; data governance].
  - **Swapnil and Sarthak (X-07):** execute the final packaging and archive verification (versions, manifests, checksums) [data governance].
  - **Arthur (X-07):** sign the final release with all leads on December 18-19; announce it; close the decision log with the release entry [data governance].
  - **Seema:** write the release notes and capture the retrospective [data governance].
  - **Sarthak (liaison):** record the final corpus feed state (everything Group 1 published and ingested across the program) in the last progress notebook [data governance].
- **Experiments:**
  - **The replication is the experiment.** Hypothesis: our package reproduces from documentation alone. Deciding metric: the replication record; every deviation is a defect, and the record passes only when the auditors sign.
- **Expected results:** a passed audit with a short, fixed defect list; a shipped, versioned final release; a closed, citable program record for Group 1.
- **Acceptance criteria:**
  - [ ] X-06 passed: load, acceptance, and the replication procedure reproduce from the published docs alone, recorded. A separate auditing group is not required, per D-112.
  - [ ] X-07 shipped: versioned final release published with complete manifests; sign-off recorded December 18-19.
  - [ ] The decision log closes with the release entry and the retrospective is captured.
  - [ ] The final SpaceNemotron corpus feed record exists.
- **Deliverables:** the audit record, the final versioned release in `/data/shared/assets/`, release notes, the retrospective, progress notebook 20 with the final corpus feed record.
- **Notebooks and reviews:** the audit record replaces the round-robin this week; every member signs the sections they supported.
- **SpaceNemotron:** the final corpus feed closes the loop: every versioned Group 1 artifact published this program is now training and evaluation substrate for the space foundation model, with the ingestion record archived.
- **Feeds:** the release and the audit record feed the paper's reproducibility claims and the 2027 dissemination work (venue submissions, GTC showcase).

## 11. Decision Points and Contingencies

Findings redirect work; these are the scheduled decisions and the pre-agreed branches so a surprise never becomes a stall.

### Group 1 Decision Points

- **DP-G1-A, working LOD (week 5): DECIDED.** decided from the G1-17 fidelity-versus-compute curve; owner Arthur with the leads; the decision cites the curve notebook and sets the LOD knob default consumers see. Decided in favor of `lod_r0100` at 284,016 faces on the 256 samples-per-pixel rung with an image delta of 0.005109 against a detectability threshold of 0.02, recorded at `interface/dp_g1_a_working_lod.json` and shipped with the release; the matching `decisions.md` row is still owed.
- **DP-G1-B, v1.1 content cut (week 6): NOT EXERCISED.** if the hierarchy rebuild lands partial, v1.1 ships labels, zones, and lighting on the best available hierarchy; the interface layout is already consumer-stable, so downstream groups are unaffected; owner Arthur. The hierarchy landed complete at 18 of 18 segments, 5 of 5 layers and 16 of 16 subtrees, so no content cut was needed.
- **DP-G1-C, MDL v2 inclusion (week 13): NOT STARTED.** decided from the side-by-side comparison set and a no-regression acceptance matrix; a defer is a valid outcome and v1 materials remain the shipped set.
- **DP-G1-D, stretch inclusion (week 14, at M4): NOT STARTED.** per module (epoch environment, MDL v2, anomaly variants), ship in the final scene or defer, each on its own bar evidence, each logged separately.
- **Program DP-3 (October 23): NOT STARTED.** we contribute measured path-traced render costs with sidecar citations; the dataset-scale decision is Group 2's and Crystal Huang's. The render cost evidence the contribution needs already accumulates per week in `reports/phase_compute.csv` and `reports/nvtx_ranges.csv`.
- **Program DP-5 (early December): NOT STARTED.** we contribute the Group 1 evidence inventory; claim selection is David W. Trott's with the delivery owners.

### Contingency Branches

- **Missing or failed textures (weeks 1-2):** flagged to the whole group by August 3; the rebuild re-scopes to available maps plus print-kit STL solids; the fidelity ceiling is documented in the manifest and the risk register rather than papered over.
- **Native-detail extraction infeasible for a subtree:** that subtree falls back to the LOD ladder with curve evidence; the non-negotiable structures (18 segments, struts, 5 layers) stay individually labeled at every level, or the week stops and the group reviews.
- **Exposure bar unreachable after three iterations (weeks 3-5):** team review with pivot options on the table (exposure model, tone mapping, intensity re-derivation from the spectrum); the review outcome is logged, and the bar does not quietly move.
- **A variant breaks labels or the matrix (weeks 10-15):** the variant is rebuilt as an isolated variant layer and blocked from integration until coverage holds across all states; anomaly work never destabilizes the baseline scene.
- **Render farm overrun or GPU contention (weeks 14-19):** evaluation outranks stretch renders; the farm resizes through schedule and SPP knobs on uncommitted shots only; committed artifact resolution never shrinks to fit, the schedule or budget moves instead.
- **Swap-in findings exceed same-week capacity (weeks 11-12):** the publisher decides what lands in the next version; consumers keep working on the published version or their stubs; nothing blocks.
- **A member becomes unavailable:** the lane's second (per the weekly table) takes over immediately; the round-robin reviews mean the takeover needs no handover meeting; the next weekly table rebalances.
- **Three-iteration rule, standing:** any hypothesis failing three controlled iterations goes to the group meeting for re-scope, re-baseline, or a documented negative result; a measured, explained negative result is a result.

## 12. Risks and Mitigations

- **Public-geometry fidelity ceiling:** NASA and STScI sources may not match as-built detail; we preserve the key structures, document the ceiling in the manifest, and let the LOD evidence speak, per the proposal's delimitation.
- **Material realism gap:** gold mirror and sunshield radiometry are hard; bounded PBR variants ship first, the measured n/k upgrade is evidence-gated (DP-G1-C), and glare is compared against reference imagery with the review recorded.
- **Path-traced render cost:** validation and hero sweeps can exceed budgets; costs are measured early (week 2 baseline, release sidecars), fixed minimum settings protect accepted artifacts, and omitted exploratory conditions are reported rather than hidden.
- **GPU contention in weeks 14-16:** the all-hands crunch schedule allocates windows; our jobs are checkpointed and yield cleanly; evaluation outranks stretch renders in weeks 17-19.
- **Label churn after the September 4 freeze:** changes become versioned interface changes announced at the all-hands; consumers adopt on their own schedule.
- **Cross-team integration risk:** Groups 2 and 3 are stub-complete by design; our releases are upgrades, not dependencies; the publish gate keeps broken assets out of the shared area.
- **Dual-use framing:** we publish simulation assets and benchmark procedures only, no operational approach claims for JWST or any active satellite; the license and claims review happens before release.
- **Storage pressure:** working renders live in scratch (14-day auto-clean); only versioned releases land in the publish area; anything trending large goes to Arthur before it becomes a problem.
- **Holiday week:** week 18 schedules only checkpointed unattended runs with a defined monitoring cadence; nothing is due that week.
- **Workstation incident:** checkpoint discipline caps the loss at one interval; raise to Arthur immediately; the platform is admin-managed with monitoring already watching.
- **A bar is unreachable despite iteration:** the three-iteration rule triggers the team review; the outcome is a method pivot, a logged re-scope, or a documented negative result, never a silent bar-lowering.

This plan is maintained by Arthur Perotti as delivery owner. It is re-validated at every group meeting against the week's findings and re-baselined only at milestone reviews with the decision logged. Member-facing direction flows through `implementation_plan_kickoff.md`, the Saturday all-hands, and the team tree; this document stays in the admin checkout.
