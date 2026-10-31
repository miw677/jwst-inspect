# G3-08 R2P Paired Harness Design

This document is the construction plan for task card G3-08 in `project_alignment.md` section 15, covering harness version 1, its version 1.1 move onto the in-tree base code and the version 1.2 pins of section 12. It states what we build, what we reuse, how the two renderer arms stay comparable, which files we export, and which questions block us. It is a design, not a result: it cites runs by Slurm job id and quotes no measured value, and nothing here is evidence for any benchmark claim; the evidence lives in each attempt's exports. The implementation contract is `autonomous/src/r2p_harness/README.md`.

## Contents

- [1. Purpose & Scope](#1-purpose--scope)
- [2. Inputs & Dependencies](#2-inputs--dependencies)
- [3. Experiment Designs](#3-experiment-designs)
- [4. Pairs & Random Streams](#4-pairs--random-streams)
- [5. Renderer Arms](#5-renderer-arms)
- [6. Data Contracts](#6-data-contracts)
- [7. Harness Architecture](#7-harness-architecture)
- [8. Execution & Resources](#8-execution--resources)
- [9. Validation & Acceptance](#9-validation--acceptance)
- [10. Build Order & Handoffs](#10-build-order--handoffs)
- [11. Risks & Open Questions](#11-risks--open-questions)
- [12. Version 1.2](#12-version-12)
- [13. Version 1.3](#13-version-13)
- [14. Version 1.5](#14-version-15)

## 1. Purpose & Scope

The harness produces a trustworthy comparison in which the renderer can change what a policy observes and decides, while every other intended factor is held fixed. Its output is raw, schema-valid, per-episode and per-step records that G3-09 and G3-12 analyze.

- **In scope:** pair construction, random stream partition, two renderer arms, fixed-trajectory perception replay, closed-loop paired missions, a state-only null control, divergence tracing, exports, sidecars, schema validation, and a sample result package.
- **Out of scope:** confidence intervals and effect sizes (G3-09), the condition matrix (G3-09), the full campaign (G3-12), the scripted gate (G3-02), policy training (G3-06, G3-07, G3-19), and the perception model (Group 2).
- **Claim boundary:** a state-only policy never receives pixels, so a renderer pair on it is a negative control and cannot show a perception gap. A perception gap is claimable only for an actor that consumes pixels or pixel-derived features.

## 2. Inputs & Dependencies

We build on the Group 3 package `jwst_code`. We drive it as an external program through its own launcher, and at plan time we ask it about itself through a probe that imports its modules in the Isaac Lab interpreter without starting Kit; the harness process itself imports nothing from it. We do not edit it; changes we need are requested from its owner.

- **Base code:** since version 1.1 the harness runs against the in-tree `autonomous/src/jwst_code` of this repository, on GitLab main the team's code as merged, and stays compatible through `R2P_BASE_ROOT` with the GitLab base that version 1 ran on. Every fact the harness relies on about a base lives in one adapter module (section 7).
- **Simulation core:** the inspection environment, scripted and PPO controllers, action delay, safety rules, and episode loop in `jwst_code`.
- **Recorder and metrics:** the telemetry and episode-metrics writers, which share one accumulator between live recording and offline recomputation. G3-03 and G3-08 must produce identical metrics for the same rollout, so we pass the launcher's own tables through and never reimplement the accumulator.
- **Paired capture:** the existing Group 2 capture path that renders the real-time and path-traced image at the same pre-action physical state. Both bases enable it only for a visualized launch, so the harness launches visualized: by default the portless `viz_kit` launch since version 1.3 (D-jwei-016), or livestream with no client connected.
- **Observation contract:** the versioned policy observation and the versioned telemetry and episode schemas defined in `jwst_code`. We record their version strings in every manifest.
- **Scene:** the group gates on the pinned JWST v2 composition (group decision log, 2026-10-04). On the in-tree base the scene entry names its assets by `@locked:NAME@` tokens that the base's runtime inventory binds to the team runtime snapshot `/data/groups/autonomous/runs/g3_runtime_20261003`, which holds copies of the frozen asset baseline `g3_assets_20261002_162kg`. The base's lock documents name the published version each file was copied from, and the harness follows that chain to record the published version path under `/data/shared/assets` and its manifest digest, never the `current` pointer. The harness scrubs the scene override variables from every arm's environment, so each arm composes the pinned scene of the mode it names. On the GitLab base the scene resolves through the legacy pointer as in version 1.
- **Group 2 Factory:** the base pins the Factory source by hash and, on the in-tree base, rewrites the published alias to the copy inside the runtime snapshot. The harness records the requested and the effective root and hashes the files at the effective root.
- **Scenario fields:** until G3-16 freezes `mission_contract_v1`, we reference only what the core already defines. Schema-valid fixtures may exercise validators but are never exported as results.

Blocking dependencies are listed in section 11.

## 3. Experiment Designs

Three modes share one pair manifest and one export layout. The `mode` field distinguishes them in every table.

### 3.1 Fixed-Trajectory Perception Replay

This mode isolates perception sensitivity to the renderer.

- **Source trajectory:** one recorded closed-loop rollout per pair, produced once with the state observation.
- **Replay:** for each logged pre-action state we render both arms at the identical camera pose and pass each image through the same perception model. Dynamics do not run, so the arms cannot diverge.
- **Output:** per-frame perception outputs and image digests for both arms, keyed by pair, step, and arm.
- **Replay mechanism:** from version 1 through version 1.3, replay is one flight with a policy that ignores images, capturing both renderers at the same pre-action state, which the existing capture path already does. Placing the inspector at logged poses, or replaying logged actions, is deferred until a case needs trajectories that no live flight produces.
- **Relation to closed loop:** before the first divergence the two closed-loop arms share one trajectory, so replay data and the shared prefix of a closed-loop pair are the same kind of evidence. Replay stays a separate mode because it keeps producing same-state pairs after any divergence and needs no image-driven policy.

### 3.2 Closed-Loop Paired Missions

This mode lets trajectories diverge once an image-dependent decision differs.

- **Pairing:** both arms start from the same initial state and share the fault schedule, mission budget (since version 1.5 a cap when the plan asks each arm to stop at its coverage target, so the two arms of a pair may end at different steps, section 14), nominal sensor timing, controller, safety layer, and checkpoint.
- **Divergence:** after the first differing action the arms are allowed to separate. We preserve the causal trace instead of forcing the arms back together.
- **Availability:** a genuine perception-action pair needs an actor that consumes pixels. Until Group 2 publishes a compatible model, this mode runs only with the state observation, where it equals the null control by construction.

### 3.3 State-Only Null Control

- **Purpose:** show that with identical observations and identical timing the two arms produce identical actions and states, so any later divergence is attributable to the renderer-dependent observation.
- **Noise floor:** the null control and a same-renderer repeat measure how much two runs that should be identical still differ. A renderer gap is only reported when it exceeds that floor.
- **What it exposes:** nondeterminism in physics, seeding, timing, or in the capture step itself, before any of it contaminates a result. Every same-configuration repeat measured so far, on the older snapshot and in a matched capture-on against capture-off pair, was byte-identical over every telemetry row, so the default tolerance for the state-only null control is zero.
- **Label:** every row of this mode is labeled as a negative control in the manifest and in every downstream table.

## 4. Pairs & Random Streams

A pair is the unit of comparison: one scenario, one policy checkpoint, one pair seed, two arms.

- **Pair identifier:** derived deterministically from the scenario identifier, policy digest, and pair index. It never depends on worker order, process identity or the base code, so one scenario keeps its pair identifiers across bases.
- **Four substreams:** initial conditions, faults, sensing noise, and policy sampling. Each is seeded from the project seed, the pair identifier, and the stream name.
- **Derivation rule:** a cryptographic digest of a canonical string, never a language runtime hash, so the derivation is stable across processes and machines. Version 1.1 reduces each digest into the seed range the base reports, because both bases refuse a launcher seed above it before Kit starts.
- **Arm invariance:** both arms of a pair use identical substream seeds. The arm label never enters a seed.
- **Core coupling:** the existing core draws from the global Torch generator. Isolating the four streams needs either explicit per-stream generators in the core or a re-seed protocol at every draw site. This is an open question for the core owner.
- **Seed record:** the project seed, the four derived seeds and the derivation version are stored per pair, and the seed ceiling with the plan, so any pair can be rerun alone.

## 5. Renderer Arms

The two arms differ only in renderer mode. Everything else is pinned and recorded.

- **Arm labels:** the protocol calls the arms rasterized and path-traced. The existing capture code names them real-time and path-traced. We keep the protocol labels in exports and store the code's names in the sidecar. The real-time mode is recorded as `RealTimePathTracing`, and results name that token beside the label. Group 1's rasterized lane finding (claims C-10 and C-11) measured on Isaac Sim 6.1.0 that every RTX mode traces primary visibility and that Hydra Storm and nvdiffrast rasterize; our base flies Isaac Sim 6.0.1, where neither the mode identity nor its primary visibility has been checked by a run of ours (D-jwei-022).
- **Pinned per run:** scene version path and digest, camera preset, resolution, exposure, materials, lighting, path-tracing samples per pixel, bounce limit, denoiser setting, single-GPU rendering, container tag, and hardware identity read at run time.
- **Timing rule:** nominal sensor timing is identical in both arms. Wall-clock render cost is measured and stored separately and never injected into the physics or control clock. A latency study is a separate experiment.
- **Capture pairing:** both images of a pair observe the same pre-action state. The capture module already checks the physical snapshot against the supplied truth state, and the harness stores that check result per frame.
- **Sidecar per frame:** a JSON file records scene path, camera preset, lighting, renderer settings, run identifier, and the image digest.

## 6. Data Contracts

All tables are parquet or CSV with a sha256 manifest. Writes are atomic: write a temporary file, then replace. A versioned schema file rejects missing columns, unknown columns, wrong types, and duplicate keys. Every started episode appears in the ledger, including failures, timeouts, and aborts.

- **Pair manifest:** one row per pair and arm with pair identifier, mode, scenario identifier, policy identifier and checkpoint digest, the four substream seeds, derivation version, observation version, telemetry and episode schema versions, scene digest, renderer settings digest, code revision, container tag, run identifier, scheduler job identifier, and terminal status. Version 1.1 adds the base identity, the resolved flight configuration, the digest of each pass-through header, the session lifecycle and the control ownership of every arm.
- **Step records:** the launcher's telemetry header carried verbatim after a harness prefix of pair identifier, arm, mode, action digest, and state digest, so each base's own columns pass through and consumers read them by column name.
- **Episode records:** the launcher's episode-metrics header carried verbatim after pair identifier, arm, and mode.
- **Frame records:** pair identifier, arm, step, requested and delivered simulation times, wall-clock render time, image digest and size, the snapshot check result, and the sidecar path. The in-tree base writes the wall-clock request start and the capture kind; no base writes a delivery time yet.
- **Divergence table:** per pair, the first step where the arms' actions differ beyond a tolerance, the observation or timing fields that differ at that step, and a flag when no divergence occurs.
- **Perception outputs:** replay mode only, per frame and arm, keyed to the frame records.
- **Run receipt:** scheduler accounting, worker counts requested and effective, device identity, session lifecycle per arm, and output digests.

## 7. Harness Architecture

We add one sibling package, `autonomous/src/r2p_harness/`, beside `jwst_code`. We avoid placing code inside `jwst_code` so its owner is never blocked by us and our history stays separate. Version 1.1 adds a compatibility layer, so that a change in the base costs a data edit in one module rather than a rewrite across many.

- **`base` and `base_probe`:** the facts about `jwst_code` the harness checks or discovers, from module names and flags to file names, column roles, session states and environment variables, live in `base` with their evidence lines in both bases; a few file-format constants stay beside their only reader with the same evidence. `base_probe` runs in the base's interpreter at plan time and reports what the real base answers without Kit: parser flags, recorder columns, storage intervals, capture pins, inspector profile, scene table, seed range, runtime inventory, its own validator's verdict on every planned arm, and the capture folder names its storage guard accepts.
- **`streams`:** substream derivation and the seed record.
- **`pairs`:** pair identifiers and the plan with its base block and dry validation, from a parameterized selection rule, never from a literal list.
- **`schema`:** the versioned schema file and the validator.
- **`identity`:** code identity of the harness and the base, hashes of every pinned and composed input, the published provenance of the scene, and the renderer settings.
- **`arms`:** run one arm of one pair through the `jwst_code` launcher with the renderer settings for that arm, supervise it, close its session, and verify its outputs.
- **`records`:** read each arm's own tables and capture records, located through the arm's own manifest.
- **`divergence`:** first-divergence detection and the causal trace.
- **`export`:** atomic writers and the digest manifest.
- **`validate`:** the acceptance checks in section 9 against real run outputs.
- **`slurm`:** job identity, GPU sampling, and scheduler accounting.
- **`cli` and a batch script:** one entry point driven entirely by environment knobs, with a `doctor` command that checks any base against everything the harness relies on, in seconds and without a GPU, and optionally against a real prior arm.

Replay needs no module of its own: every flight already renders both images at each capture step, so replay records are built from the arm a knob names (section 3.1).

Five rules keep the harness tolerant of base changes.

- **Ask the base before declaring:** whatever the real base can answer without Kit is discovered at plan time and recorded in the attempt.
- **Trust the run's own record after the flight:** outputs are located and conditions compared through each arm's own manifest and status files.
- **Tolerant to additions, strict on removals:** new columns and keys pass through and are reported; a missing role, a refused launch, a pin mismatch or a disabled capture refuses loudly with detected and expected values side by side.
- **Capability, not version:** behaviour switches on what the probe shows, never on a commit or version string.
- **Harness identities never depend on the base:** pair identifiers, seeds and check names come from harness knobs only.

Every limit is an environment variable with a documented default at the call site: pair count, episode step budget, path-tracing samples per pixel, resolution, capture cadence, seed ceiling, divergence tolerance, worker count, stall windows, and run root. No limit is baked into source; the bounce limit and the denoiser are code constants of the base, recorded rather than set.

```mermaid
flowchart LR
    P[Base probe and dry validation] --> B[Pair manifest and seeds]
    A[Pair selection rule] --> B
    B --> C1[Arm rasterized]
    B --> C2[Arm path traced]
    C1 --> D[Step and frame records]
    C2 --> D
    D --> E[Divergence trace]
    D --> F[Schema validation]
    E --> G[Sample result package]
    F --> G
```

## 8. Execution & Resources

- **Scheduler:** all GPU work runs under Slurm. A batch job carries a measured GPU plan, produced from a bounded probe on the same code path before any long run; an interactive allocation within the exempt limit still writes a sizing record, a probe and a verdict.
- **Parallel units:** pairs and arms are independent, while within one episode time steps are ordered and one process owns one native scene. Versions 1.1 and 1.2 ran one arm at a time because every arm bound the same stream ports; version 1.3 runs several workers inside one allocation on the portless default launch and gives each livestream worker its own ports (section 13), while the ladder of concurrent arms is still to be measured. With Kit cache isolation each concurrent worker flies on its own Kit cache slot (D-jwei-025), and `matching_start` reads the Kit cache base and the livestream ports as tokens, since neither is a flight condition (D-jwei-026, D-jwei-027).
- **Worker counts:** chosen from a measured ladder of accepted-pair throughput, not copied from another workload. Requested and effective workers are recorded.
- **Disjoint work:** each arm owns its own run directory, retention root and receipt, and writes isolated atomic outputs.
- **Resume:** rerunning skips arms whose receipt says accepted. A flight cannot resume mid-trajectory, so an arm that did not finish is refused until its run directory is moved aside, and then flies again from its start.
- **Liveness:** the supervisor treats the newest change among the launcher log, the status file and the image archive as progress, bounds every wait by a stall window, and prints a liveness probe before anything is terminated.
- **Session lifecycle:** the in-tree base keeps a streamed launch open after its flight in an idle session that keeps publishing heartbeats. Once the flight is terminal and the session idle, the harness sends the base's own close command once, records the command and its outcome, and keeps supervising. The heartbeat never counts as progress, a requested close is not a termination, and a failed close is recorded and never retried. The GitLab base exits after its flight, so no close is sent there.
- **Operator guard:** the in-tree base attaches manual controls and a photo command to Scripted flights, which a stream viewer could use. An arm whose telemetry shows any step outside automatic flight is rejected with the first manual step named, and a manual photo is reported rather than exported. A bounded real run that sends the base's own photo and manual-control commands to one arm proves this branch (section 10).

## 9. Validation & Acceptance

Acceptance comes from real runs on the real environment. Unit tests may cover pure functions such as seed derivation and schema checks, but they never substitute for a run.

- **Matching start:** the same-seed pair has identical step-zero state, identical fault schedule digests, and equal arm manifests once per-arm paths, identifiers and timestamps are normalized away.
- **Distinguishable modes:** replay and closed-loop outputs are separable by the `mode` field and by their export keys.
- **Divergence trace:** the first action divergence maps to a documented observation or timing difference in the divergence table.
- **Null control:** with identical observations and timing the arms match, and the check is recorded.
- **No hidden truth access:** a firewall test perturbs or removes truth-only channels with allowed observations held fixed and shows the action is unchanged. It applies to the pixel-consuming path; the state-only track is the declared oracle track.
- **Clean export:** a headless Slurm run exports complete metrics and terminal state for every started episode, confirmed by scheduler accounting and non-empty outputs.

## 10. Build Order & Handoffs

The order below gates each step on evidence from the previous one. Dates come from the task card.

- **Step 1:** design review with the reviewer and the group lead, and resolution of the blocking questions in section 11.
- **Step 2, done:** the pure parts, which depend on nobody: stream derivation, pair manifest, schema, exports, validators.
- **Step 3, done:** bounded real probes under Slurm showed that the existing launcher runs headless, that paired capture through the live viewport launcher works at the member slice ceiling and failed below it, that a launcher can exit with success after a fatal error and no outputs, and that the code pins input hashes whose upstream versions had moved.
- **Step 3b, headless capture, done:** on the older snapshot the official camera-enable launch flag alone produced paired images headless. On both later bases the configuration layer disables capture unless the launch is visualized, as its own tests assert; the run-verified headless form there is the livestream launch with no client connected. Versions 1.1 and 1.2 launched that way by default and version 1.3 defaults to the portless `viz_kit` launch (D-jwei-016); the harness records the launch mode per arm and refuses at plan time a launch mode the base would run without capture. A change that lets a plain headless launch keep capture is requested from the base owner, not made here.
- **Step 4, done:** the null-control pair ran on the GitLab base inside one six-slice allocation (Slurm job 10435) with both arms accepted by the output checks, telemetry byte-identical between the arms at tolerance zero, and every capture pair different between renderers; the cross-allocation repeat (Slurm job 10451) passed all nine checks.
- **Step 5:** the replay mode and its mechanism decision.
- **Step 6, version 1 delivered:** the sample result package is the `exports/` directory of each attempt, and GitTemu pull request 157 carries both version 1 attempts.
- **Step 7, version 1.1:** the unchanged harness stopped on the in-tree base before any flight (Slurm job 11099), and GPU probes on that base (Slurm job 11103 with the livestream launch, Slurm job 11109 with the headless camera launch) showed the idle session after the flight, the renamed capture folder and the grown tables. The change plan splits the move into the work items below, each with its own files and tests.
- **W01 base adapter and probe:** the base fact module, the plan-time probe and the shared test fixtures.
- **W02 seed derivation v2:** seeds reduced into the seed range the base reports.
- **W03 record schema v2:** pass-through step and episode tables and the new manifest, frame and plan fields.
- **W04 plan construction:** the base block, the configuration edits knob and the seed ceiling in the plan.
- **W05 identity v2:** pins from the probe, `@locked:NAME@` references, and provenance through the lock chain.
- **W06 arm launch, session lifecycle and acceptance:** launch from the base adapter, the session close and the new rejection reasons.
- **W07 record readers:** outputs located through each arm's own manifest and tables read by column role.
- **W08 divergence groups:** the observation rule for the new coverage columns.
- **W09 validation checks:** manifest equality in `matching_start` and the lock chain in `inputs_pinned`.
- **W10 CLI orchestration and doctor:** the plan, run and collect flows and the `doctor` command.
- **W11 job script:** the planned base root and the allocated GRES entry in the sizing record.
- **W12 contract documents and decisions:** this document, the package README and decisions D-jwei-001 to D-jwei-009.
- **W13 proof run on the in-tree base:** three pairs of the version 1 scenario from a committed, clean tree, with every arm closed by the harness and all nine checks passing.
- **W14 operator guard probe:** a bounded real run that sends the base's own photo and manual-control commands to one arm and shows the arm rejected with the first manual step named.
- **Step 7 status:** W01 to W12 are done on the CPU. The full test suite passes on the in-tree base and again with the GitLab base added, `doctor` passes on both bases and against a version 1 arm and a version 1.1 probe arm, and the three plan-time refusals exit with named reasons. W13 and W14 need a committed tree and a GPU allocation.
- **Handoff, perception-only paired pilot to Group 2:** Oct 9, 2026.
- **Handoff, perception-action paired pilot to the group lead and Group 2:** Oct 16, 2026, available only if Group 2 publishes a compatible perception model. Otherwise we report the null-control pair and mark the perception-action pilot blocked, with the reason.
- **Handoff, schema-valid runner to all policy owners:** the card date of Sep 25, 2026 has passed, so we agree a new date with the group lead.

## 11. Risks & Open Questions

- **Headless capture:** the capture module needs a viewport, and on both later bases the configuration layer additionally turns capture off for a non-visualized launch. The livestream launch without a client is the verified route; the camera-enable flag alone works only on the older snapshot. The minimum slice count on the current base code is not yet measured: every successful capture run used six slices, and the per-arm GPU peak recorded in the version 1 run receipt and in the in-tree probe (Slurm job 11103) fits a four-slice budget with the standard headroom, so a four-slice run is the next measurement.
- **Path-traced repeat noise:** across two allocations with identical seeds (Slurm jobs 10435 and 10451) telemetry was byte-identical while every path-traced image differed and the real-time images differed negligibly. The image-level renderer gap is therefore reported against this measured repeat floor, the floor is not yet measured on the in-tree base, and the capture path's frame-count wait is a request to the base owner.
- **Silent failure:** a failed launch on the GitLab base can exit with success and no outputs, so the runner judges a run by its exit status and its verified outputs together.
- **Pinned input hashes:** the base pins the inspector specification and the Factory source by hash. The runner reads the pins through the probe, records every version and hash it uses in the pair manifest, and stops with a clear message when an input is not the one the code expects.
- **Observation gate:** the batch launcher currently refuses every observation source except physical truth, because no compatible Group 2 perception interface exists. Owner: Group 2, tracked under X-10.
- **Random stream isolation:** see section 4. Owner: Haibin Zhang for the core, with us implementing the harness side.
- **Replay mechanism:** pose placement versus action replay. Resolved by a probe that also measures physics determinism.
- **Arm label mapping:** confirmation that real-time equals rasterized for the benchmark. Owner: Group 2.
- **Specification dependency:** G3-16 freezes the scenario and observation contract. We adopt its fields when frozen and version the change.
- **Metric parity:** we must confirm that the G3-03 accumulator in `jwst_code` is the frozen version-one metric definition. Owner: Haibin Zhang.
- **Overdue initial harness:** the Sep 25, 2026 initial-harness date passed. We record a revised date with the group lead.
- **Survey mode comparability:** the in-tree base defaults to the regional survey while the team's gate flies the directional one, and the base default is an open team decision. Version 1.2 pins the survey mode through `R2P_SURVEY_MODE`, directional by default, superseding decision D-jwei-007 under which version 1.1 followed the base default (decision D-jwei-011); version 1.1 in-tree flights with the default digest are regional flights and are compared knowingly, never as the same flight (section 12).
- **Snapshot provenance:** the in-tree base composes the scene from a group-writable team snapshot in which some files were rewritten on copy. The lock chain names the published version, so the pinned version path is met through that chain rather than by loading the published files directly. Publishing the snapshot as a versioned asset is a request to its owner, Haibin Zhang.
- **Decision-log permission:** the group `decisions.md` belongs to another member inside a sticky directory, so the decision helper is refused there; the harness decisions sit in `autonomous/src/r2p_harness/decisions.md` until the owner, Haibin Zhang, restores append access.
- **Consumer column reading:** step and episode tables now carry each base's own header, so their columns differ between bases. G3-09 and G3-12 must read them by column name and check the header digest in the pair manifest.
- **Unseen per-arm manifest fields:** only one in-tree arm per launch route has been observed. A legitimate per-arm manifest field outside the arm root would fail the matching-start comparison; the fix is one entry in the volatile-key list, and the version 1.1 proof run is the first test.
- **Session close generality:** the close was verified once, with no stream client connected; the behaviour with a connected viewer is unknown, and a viewer that takes manual control is rejected by the operator guard.
- **Policies beyond Scripted:** BC flights capture nothing on the in-tree base and PPO has no verified run, so version 1.1 plans Scripted only.

## 12. Version 1.2

Version 1.2 keeps the version 1.1 architecture and changes what every arm is pinned to and how attempts are read back.

- **Survey pin:** every arm flies the survey mode `R2P_SURVEY_MODE` names, directional by default, the gate's navigation and the one version 1 flew on a base without the field. It is passed as a run-config edit when the probed run-config defaults carry the field, so the base's own validator judges it at plan time, and it is recorded as the inherent directional navigation on a base without it, where any other value is refused. The scenario digest names it only when it is not directional, so the version 1 digest and pair identifiers hold.
- **Operational-condition pins:** the observation and command delays, the relative-motion model with its orbit rate or period and the published-thruster switch merged on main are passed explicitly at their neutral values whenever the probed parser offers the flag, omitted and recorded as not offered otherwise, and refused at plan time when a non-neutral value meets a base without the flag. Non-neutral values join the scenario digest and pass the base's parser, run-config validator, relative-motion translation and mission dataclass checks at plan time, but no arm has flown them yet.
- **Post-flight checks:** each arm's manifest is held to the planned survey mode and condition fields; a recorded value other than the plan's fails, and so does a pinned item the manifest does not record, while an item neither passed nor written is recorded as such. The pair manifest carries the planned values beside the recorded survey mode.
- **Cross-clone reading:** an attempt collected or validated from another clone, or one whose identity was hashed from another checkout, compares the scene entry relative to the base root each side used, by suffix only when the arm recorded no root, and holds the per-file source hashes each arm's own manifest recorded to the plan-time base tree, so a moved checkout passes while a different entry or different code fails by name. Validation also repeats the post-flight survey and condition comparison for every arm, so an arm accepted without it is still caught.
- **Tests in any clone:** the tests that need a Git LFS pointer or the version 1 harness source find them in the clone they run in, by the attribute file and by the module digest the version 1 identity recorded.

## 13. Version 1.3

Version 1.3 keeps the architecture, adds a tenth check for clean memory, makes the plan the record of every value that shapes a launch, opens concurrent arms and makes clean memory part of acceptance.

- **The plan seals the launch:** the argv the base validates at plan time depends on the scenario settings and on a few launch knobs: the launch mode, the Factory root, the stream address, ports and size, the worker count and the port stride. The run and the job script take those knobs from the plan's knob snapshot, so a job whose environment leaves them unset flies what was validated; an environment that sets another value is refused naming both. A run of version 1.2 was refused at its argv gate because the job environment defaulted the launch mode while the plan had sealed another (Slurm job 26421).
- **Portless default:** the default launch mode is `viz_kit`, Kit with its viewport and no stream, which binds no port. It passed all nine checks with telemetry byte-identical to the streamed launch on the same head (Slurm jobs 26422 and 26417). The streamed launch stays available.
- **Concurrent arms:** with more than one worker, the run starts one thread per worker and worker `w` flies the arms at plan positions `p` with `p mod workers = w`, each with its own launcher, arm root, receipt, supervision, session close and stall window. Because the assignment is fixed at plan time, a streamed arm's ports are part of its validated argv: worker `w` binds the base ports plus `w` times a stride, and a port table that repeats a port is refused. The run summary records the workers requested, started and effective, the workers whose capture windows overlapped, the assignment and the code path. A first functional run with two workers (Slurm job 26431, one 600-step pair on 12 slices) accepted both arms with clean ECC snapshots, but the second Kit process waited after selecting its viewport until the first launcher exited, so the two capture windows did not overlap. Two and three flights have flown at once since: every later multi-worker job (26433, 26437, 26444, 26460, 26469, 26555, 26567 and 26804) recorded `workers_capturing` equal to its worker count. The worker ladder of 2026-10-26 (three 2400-step pairs capturing every 50 steps, 12 slices, jobs 26539, 26555 and 26567) accepted 9.164, 10.998 and 12.580 arms per wall hour at 1, 2 and 3 workers, but other members' jobs shared the card at every point and more of it at 2 and 3 workers, so these numbers are uncontrolled; a ladder at the G3-09 operating point on a card without co-tenants is still to be measured (README section 12).
- **Worker guards and interruption:** in Slurm job 26431 the second `viz_kit` arm wrote nothing until the first launcher exited, while in jobs 26433, 26437 and 26444 the two arms captured at once, as did the arms of the slot jobs 26460, 26469, 26555, 26567 and 26804; the cause is open, and since those three runs shared one Kit cache, slots are not shown to prevent it. A waiting arm that sits silent past the stall window would be ended as stalled while healthy, so with Kit cache isolation off plan and run refuse a second worker when the serialized wait at the measured wall per step reaches the stall window; with isolation on, the default, they do not, on the evidence of the slot runs 26460 and 26469 (D-jwei-025), and a recurrence ends the waiting arm as stalled, to fly again once its run directory is moved aside (Resume above); and run refuses workers whose measured per-arm peak exceeds the grant. SIGINT reaches only the main thread, so the run sets a stop event that every worker checks on its poll window, ending its own launcher with a rejecting receipt; jobs 26444 and 26443 proved it with two workers and one (D-jwei-024).
- **Clean memory:** the granted card's ECC state is read at the start and end of the run and around every arm. A run does not start, and an arm does not launch, on a card whose snapshot is unreadable, not enabled or shows a pending or failed row remap; an arm whose uncorrected count or uncorrectable remapped rows rose is rejected; and the tenth check, `clean_memory`, fails by name on such a fault or on missing snapshots, since a run with no snapshots cannot claim clean memory. It stands apart from the accounting check because the G3-09 campaign driver re-flies a cell whose only failure is the accounting check, which would have hidden a memory fault (D-jwei-023).
- **Run-config dimensions:** the base now offers optional capabilities that change the capture layout or the flight (delivery option and ground truth, archive, inspection mode, regional history, scheduled close-up, Solar dynamics, the Scripted coasting and deadband settings). The harness passes none of them; it reads each base default through the probe and holds the resolved config to the neutral value, so a base whose default moves is refused at plan time rather than silently flown, and a member asks for another value through a run-config edit of that exact path, which names it in the scenario digest. Couplings the base applies, such as ground truth turning the delivery option to both, are caught by the same comparison. Default scenarios keep their digests and pair identifiers.
- **Tests on a moving base:** facts the base changes with every merge are read from the live probe and held to a real run of the same head, and the GitLab base of version 1 is kept as a historical lane that names the Group 2 Factory republish instead of passing.

## 14. Version 1.5

Version 1.5 keeps the architecture and lets a plan ask each arm to end its flight at the step its mission succeeds, so a long mission no longer flies the steps after it reaches the coverage target (decision D-jwei-109).

- **One more run-config dimension:** the in-tree base offers `stop_on_coverage_target`, off by default, which ends a flight at the step where unique coverage first lies above the target with no violation, every accepted abort completed, the craft on station with no maneuver, component task, scheduled abort or close-up still to come, and automatic control; the episode records `mission_success`. The harness adds it to the run-config dimensions and passes nothing for it, so a plan asks for it only through `R2P_CONFIG_SET='stop_on_coverage_target=true'`, the base's own validator judges it at plan time, `verify_arm` and `inputs_pinned` hold every arm's resolved config to it, a plan built before it holds it off, and a base that lacks the field refuses a plan that asks for it. A dedicated knob would be a second spelling of the same edit, and a condition flag would break every sealed plan.
- **Flown steps:** with the stop on, each episode is held to its own flown steps: its steps when it ended `mission_success` below `max_steps` with a finite time to the target no later than its duration, and `max_steps` otherwise. The arm's saved rows, its telemetry rows per episode, its frame pairs (the archived steps below the flown steps), the gate ledgers, F5 of `truth_firewall`, `modes_distinguishable` and the sole-channel rows of an ungated arm in `cli gate-report` all follow them. Every other early end stays unaccepted, as decisions D-jwei-080 and D-jwei-085 fixed, and so do a `mission_success` end under a plan with the stop off, one at or past `max_steps` and one without a finite time.
- **Outcomes:** nothing before the stop changes, so an arm that reaches the target records the time it would record without the stop, never censored, and an arm that never does flies to the planned end and is censored there as before; the primary outcome is unchanged. Each arm's secondary metrics, safety counts and gate override counts now cover its own exposure, which differs within a pair where an arm stopped; `cli intervals` notes on those rows how many missions per arm stopped, and the effect only when some did. A default plan's argvs, digests, pair ids and seeds are unchanged; its `pair_manifest.csv` gains the stop column, reading false, and `intervals.json` records the setting. A calibration leaves the stop out of its conditions, like the mission length.
- **Identity:** with the stop on, the scenario digest and so the pair ids and seeds differ from the same scenario without it, and the five attempts of one gate pilot must all carry the same edit. The claim that a stopped flight equals the first steps of the unstopped flight on the same seed is proven by the base's qualification smoke, not by the harness.
- **What still needs a flight:** the capture lifecycle at an episode that ends at its target, and collect, validate and intervals on those outputs, are proven only by one ungated attempt flown with the stop on; a gated pilot under the stop needs its own five-role run.
