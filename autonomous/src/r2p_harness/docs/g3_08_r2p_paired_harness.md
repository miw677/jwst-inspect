# G3-08 R2P Paired Harness v1 Design

This document is the construction plan for task card G3-08 in `project_alignment.md` section 15. It states what we build, what we reuse, how the two renderer arms stay comparable, which files we export, and which questions block us. It is a design, not a result: it contains no measurements, and nothing here is evidence for any benchmark claim.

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

## 1. Purpose & Scope

The harness produces a trustworthy comparison in which the renderer can change what a policy observes and decides, while every other intended factor is held fixed. Its output is raw, schema-valid, per-episode and per-step records that G3-09 and G3-12 analyze.

- **In scope:** pair construction, random stream partition, two renderer arms, fixed-trajectory perception replay, closed-loop paired missions, a state-only null control, divergence tracing, exports, sidecars, schema validation, and a sample result package.
- **Out of scope:** confidence intervals and effect sizes (G3-09), the condition matrix (G3-09), the full campaign (G3-12), the scripted gate (G3-02), policy training (G3-06, G3-07, G3-19), and the perception model (Group 2).
- **Claim boundary:** a state-only policy never receives pixels, so a renderer pair on it is a negative control and cannot show a perception gap. A perception gap is claimable only for an actor that consumes pixels or pixel-derived features.

## 2. Inputs & Dependencies

We build on the Group 3 package `jwst_code` and consume it as a library. We do not edit it; changes we need are requested from its owner.

- **Simulation core:** the inspection environment, scripted and PPO controllers, action delay, safety rules, and episode loop in `jwst_code`.
- **Recorder and metrics:** the telemetry and episode-metrics writers, which share one accumulator between live recording and offline recomputation. G3-03 and G3-08 must produce identical metrics for the same rollout, so we call this accumulator and never reimplement it.
- **Paired capture:** the existing Group 2 capture path that renders the real-time and path-traced image at the same pre-action physical state.
- **Observation contract:** the versioned policy observation and the versioned telemetry and episode schemas defined in `jwst_code`. We record their version strings in every manifest.
- **Scene:** a pinned version path under `/data/shared/assets` with its manifest digest, never the `current` pointer.
- **Scenario fields:** until G3-16 freezes `mission_contract_v1`, we reference only what the core already defines. Schema-valid fixtures may exercise validators but are never exported as results.

Blocking dependencies are listed in section 11.

## 3. Experiment Designs

Three modes share one pair manifest and one export layout. The `mode` field distinguishes them in every table.

### 3.1 Fixed-Trajectory Perception Replay

This mode isolates perception sensitivity to the renderer.

- **Source trajectory:** one recorded closed-loop rollout per pair, produced once with the state observation.
- **Replay:** for each logged pre-action state we render both arms at the identical camera pose and pass each image through the same perception model. Dynamics do not run, so the arms cannot diverge.
- **Output:** per-frame perception outputs and image digests for both arms, keyed by pair, step, and arm.
- **Replay mechanism:** version one is one flight with a policy that ignores images, capturing both renderers at the same pre-action state, which the existing capture path already does. Placing the inspector at logged poses, or replaying logged actions, is deferred until a case needs trajectories that no live flight produces.
- **Relation to closed loop:** before the first divergence the two closed-loop arms share one trajectory, so replay data and the shared prefix of a closed-loop pair are the same kind of evidence. Replay stays a separate mode because it keeps producing same-state pairs after any divergence and needs no image-driven policy.

### 3.2 Closed-Loop Paired Missions

This mode lets trajectories diverge once an image-dependent decision differs.

- **Pairing:** both arms start from the same initial state and share the fault schedule, mission budget, nominal sensor timing, controller, safety layer, and checkpoint.
- **Divergence:** after the first differing action the arms are allowed to separate. We preserve the causal trace instead of forcing the arms back together.
- **Availability:** a genuine perception-action pair needs an actor that consumes pixels. Until Group 2 publishes a compatible model, this mode runs only with the state observation, where it equals the null control by construction.

### 3.3 State-Only Null Control

- **Purpose:** show that with identical observations and identical timing the two arms produce identical actions and states, so any later divergence is attributable to the renderer-dependent observation.
- **Noise floor:** the null control and a same-renderer repeat measure how much two runs that should be identical still differ. A renderer gap is only reported when it exceeds that floor.
- **What it exposes:** nondeterminism in physics, seeding, timing, or in the capture step itself, before any of it contaminates a result. Measured so far: four same-configuration runs of the older snapshot were byte-identical over every telemetry row, and a matched capture-on against capture-off pair on one scene was byte-identical too, so the default tolerance for the state-only null control is zero.
- **Label:** every row of this mode is labeled as a negative control in the manifest and in every downstream table.

## 4. Pairs & Random Streams

A pair is the unit of comparison: one scenario, one policy checkpoint, one pair seed, two arms.

- **Pair identifier:** derived deterministically from the scenario identifier, policy digest, and pair index. It never depends on worker order or process identity.
- **Four substreams:** initial conditions, faults, sensing noise, and policy sampling. Each is seeded from the project seed, the pair identifier, and the stream name.
- **Derivation rule:** a cryptographic digest of a canonical string, never a language runtime hash, so the derivation is stable across processes and machines.
- **Arm invariance:** both arms of a pair use identical substream seeds. The arm label never enters a seed.
- **Core coupling:** the existing core draws from the global Torch generator. Isolating the four streams needs either explicit per-stream generators in the core or a re-seed protocol at every draw site. This is an open question for the core owner.
- **Seed record:** the project seed, the four derived seeds, and the derivation version are stored per pair so any pair can be rerun alone.

## 5. Renderer Arms

The two arms differ only in renderer mode. Everything else is pinned and recorded.

- **Arm labels:** the protocol calls the arms rasterized and path-traced. The existing capture code names them real-time and path-traced. We keep the protocol labels in exports and store the code's names in the sidecar. Group 2 confirms that the real-time mode is the intended rasterized arm.
- **Pinned per run:** scene version path and digest, camera preset, resolution, exposure, materials, lighting, path-tracing samples per pixel, bounce limit, denoiser setting, single-GPU rendering, container tag, and hardware identity read at run time.
- **Timing rule:** nominal sensor timing is identical in both arms. Wall-clock render cost is measured and stored separately and never injected into the physics or control clock. A latency study is a separate experiment.
- **Capture pairing:** both images of a pair observe the same pre-action state. The capture module already checks the physical snapshot against the supplied truth state, and the harness stores that check result per frame.
- **Sidecar per frame:** a JSON file records scene path, camera preset, lighting, renderer settings, run identifier, and the image digest.

## 6. Data Contracts

All tables are parquet or CSV with a sha256 manifest. Writes are atomic: write a temporary file, then replace. A versioned schema file rejects missing columns, unknown columns, wrong types, and duplicate keys. Every started episode appears in the ledger, including failures, timeouts, and aborts.

- **Pair manifest:** one row per pair and arm with pair identifier, mode, scenario identifier, policy identifier and checkpoint digest, the four substream seeds, derivation version, observation version, telemetry and episode schema versions, scene digest, renderer settings digest, code revision, container tag, run identifier, scheduler job identifier, and terminal status.
- **Step records:** the existing telemetry columns plus pair identifier, arm, action digest, and observation digest.
- **Episode records:** the existing episode-metrics columns plus pair identifier and arm.
- **Frame records:** pair identifier, arm, step, requested and delivered simulation times, wall-clock render time, image digest and size, the snapshot check result, and the sidecar path.
- **Divergence table:** per pair, the first step where the arms' actions differ beyond a tolerance, the observation or timing fields that differ at that step, and a flag when no divergence occurs.
- **Perception outputs:** replay mode only, per frame and arm, keyed to the frame records.
- **Run receipt:** scheduler accounting, worker counts requested and effective, device identity, and output digests.

## 7. Harness Architecture

We add one sibling package, `autonomous/src/r2p_harness/`, with thin adapters over `jwst_code`. We avoid placing code inside `jwst_code` so its owner is never blocked by us and our history stays separate.

- **`streams`:** substream derivation and the seed record.
- **`pairs`:** pair identifiers and manifest construction from a parameterized selection rule, never from a literal list.
- **`schema`:** the versioned schema file and the validator.
- **`arms`:** run one arm of one pair through the `jwst_code` launcher with the renderer settings for that arm.
- **`replay`:** the fixed-trajectory replay path.
- **`divergence`:** first-divergence detection and the causal trace.
- **`export`:** atomic writers and the digest manifest.
- **`validate`:** the acceptance checks in section 9 against real run outputs.
- **`cli` and a batch script:** one entry point driven entirely by environment knobs.

Every limit is an environment variable with a documented default at the call site: pair count, episode step budget, path-tracing samples per pixel, bounce limit, denoiser, resolution, capture cadence, divergence tolerance, worker count, stall window, and run root. No limit is baked into source.

```mermaid
flowchart LR
    A[Pair selection rule] --> B[Pair manifest and seeds]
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

- **Scheduler:** all GPU work runs under Slurm. A batch job carries a measured GPU plan, produced from a bounded probe on the same code path before any long run.
- **Parallel units:** independent pairs and arms run in separate processes. Within one episode, time steps are ordered and one process owns one native scene.
- **Worker counts:** chosen from a measured ladder of accepted-pair throughput, not copied from another workload. Requested and effective workers are recorded.
- **Disjoint work:** each process owns disjoint pair identifiers and writes isolated atomic outputs.
- **Resume:** rerunning skips completed pair identifiers and resumes partial ones from checkpoints. A rerun that recomputes finished pairs is a defect.
- **Liveness:** each worker appends heartbeats. Waits are bounded by a stall window, and a probe runs before anything is terminated.

## 9. Validation & Acceptance

Acceptance comes from real runs on the real environment. Unit tests may cover pure functions such as seed derivation and schema checks, but they never substitute for a run.

- **Matching start:** the same-seed pair has identical step-zero state and identical fault schedule digests in both arms.
- **Distinguishable modes:** replay and closed-loop outputs are separable by the `mode` field and by their export keys.
- **Divergence trace:** the first action divergence maps to a documented observation or timing difference in the divergence table.
- **Null control:** with identical observations and timing the arms match, and the check is recorded.
- **No hidden truth access:** a firewall test perturbs or removes truth-only channels with allowed observations held fixed and shows the action is unchanged. It applies to the pixel-consuming path; the state-only track is the declared oracle track.
- **Clean export:** a headless Slurm run exports complete metrics and terminal state for every started episode, confirmed by scheduler accounting and non-empty outputs.

## 10. Build Order & Handoffs

The order below gates each step on evidence from the previous one. Dates come from the task card.

- **Step 1:** design review with the reviewer and the group lead, and resolution of the blocking questions in section 11.
- **Step 2:** the pure parts, which depend on nobody: stream derivation, pair manifest, schema, exports, validators.
- **Step 3, done:** bounded real probes under Slurm showed that the existing launcher runs headless, that paired capture through the live viewport launcher works at the member slice ceiling and failed below it, that a launcher can exit with success after a fatal error and no outputs, and that the code pins input hashes whose upstream versions had moved.
- **Step 3b, headless capture:** make the paired RT and PT capture of the inspector camera run in a headless Slurm job so capture behaves like any other sensor output. Result: on the older snapshot the official camera-enable launch flag alone was enough and produced RT and PT pairs headless. On the current base code the configuration layer disables capture unless the launch is visualized (livestream above 0 or the kit visualizer), as its own tests assert; the run-verified headless form there is the livestream launch with no client connected. The harness launches that way by default and records the launch mode per arm. A change that lets a plain headless launch keep capture is requested from the base owner, not made here.
- **Step 4, done:** the null-control pair ran on the current base code inside one six-slice allocation (Slurm job 10435): 2400 steps per arm, 24 capture steps per arm, both arms accepted by the output checks, telemetry byte-identical between the arms at tolerance zero, every capture pair different between renderers. The job's own exit code propagated a provisional verdict, so the accounting check failed on that attempt by construction; the script was corrected and a cross-allocation repeat was started as Slurm job 10451.
- **Step 5:** the replay mode and its mechanism decision.
- **Step 6, in progress:** the sample result package is the `exports/` directory of each attempt; the draft request is GitTemu pull request 157 and stays WIP until the repeat attempt supplies a clean accounting record.
- **Handoff, perception-only paired pilot to Group 2:** Oct 9, 2026.
- **Handoff, perception-action paired pilot to the group lead and Group 2:** Oct 16, 2026, available only if Group 2 publishes a compatible perception model. Otherwise we report the null-control pair and mark the perception-action pilot blocked, with the reason.
- **Handoff, schema-valid runner to all policy owners:** the card date of Sep 25, 2026 has passed, so we agree a new date with the group lead.

## 11. Risks & Open Questions

- **Source location:** `jwst_code` is not on canonical `main`; the newest team version is not on the forge. We need its owner to merge it before our branch can depend on it. Owner: Haibin Zhang.
- **Headless capture:** the capture module needs a viewport, and on the current base code the configuration layer additionally turns capture off for a non-visualized launch. The livestream launch without a client is the verified route; the camera-enable flag alone works only on the older snapshot. The minimum slice count on the current base code is not yet measured: every successful capture run used 6 slices, and the 4 slice run on that code failed on a pinned-input check before any memory pressure. The first harness attempt measured a per-process GPU peak of 9220 MiB for a capturing arm, which fits four slices with the ten percent headroom, so a four-slice run is the next measurement.
- **Path-traced repeat noise:** across two allocations with identical seeds (Slurm jobs 10435 and 10451) telemetry was byte-identical while every path-traced image differed, 10 of 48 by more than 1.0 in mean intensity and one by 8.91; real-time images differed by 0.07 at the median. The image-level renderer gap is therefore reported against this measured repeat floor, and the capture path's frame-count wait is a request to the base owner.
- **Silent failure:** a failed launch can exit with success and no outputs, so the runner judges a run only by its verified outputs.
- **Pinned input hashes:** the code pins the inspector specification and the Factory source by hash. The runner records every version and hash it uses in the pair manifest, and stops with a clear message when an input is not the one the code expects.
- **Observation gate:** the batch launcher currently refuses every observation source except physical truth, because no compatible Group 2 perception interface exists. Owner: Group 2, tracked under X-10.
- **Random stream isolation:** see section 4. Owner: Haibin Zhang for the core, with us implementing the harness side.
- **Replay mechanism:** pose placement versus action replay. Resolved by a probe that also measures physics determinism.
- **Arm label mapping:** confirmation that real-time equals rasterized for the benchmark. Owner: Group 2.
- **Specification dependency:** G3-16 freezes the scenario and observation contract. We adopt its fields when frozen and version the change.
- **Metric parity:** we must confirm that the G3-03 accumulator in `jwst_code` is the frozen version-one metric definition. Owner: Haibin Zhang.
- **Overdue initial harness:** the Sep 25, 2026 initial-harness date passed. We record a revised date with the group lead.
