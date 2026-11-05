# JWST-Inspect Agent Standard

This is the standing instruction set for every AI coding agent used on this project, on every tool (Claude Code, OpenAI Codex, Google Antigravity, Gemini CLI, GitHub Copilot, Cursor) and for every user and team. It is generated from one source and deployed read-only; do not edit it in place. Read it before doing any work, and follow it for the whole session.

## Contents

- [1. Mission Brief](#1-mission-brief)
- [2. Why This Problem](#2-why-this-problem)
- [3. The Hypothesis](#3-the-hypothesis)
- [4. End Goals, Ranked](#4-end-goals-ranked)
- [5. Definition Of Done](#5-definition-of-done)
- [6. Team Independence And Stable Interfaces](#6-team-independence-and-stable-interfaces)
- [7. Out Of Scope](#7-out-of-scope)
- [8. Compute, Access, And Security](#8-compute-access-and-security)
- [9. Tech Stack](#9-tech-stack)
- [10. Daily Use](#10-daily-use)
- [11. Engineering Standards](#11-engineering-standards)
- [12. The Mandates](#12-the-mandates)
- [13. Scope Discipline](#13-scope-discipline)
- [14. Ownership, Voice, And Tone](#14-ownership-voice-and-tone)
- [15. Anti-Hallucination Discipline](#15-anti-hallucination-discipline)
- [16. Data Discipline](#16-data-discipline)
- [17. Hardware Discipline](#17-hardware-discipline)
- [18. Everything Is A Variable](#18-everything-is-a-variable)
- [19. Shared-Workstation And Slurm Discipline](#19-shared-workstation-and-slurm-discipline)
- [20. Proactive GPU Throughput Optimization](#20-proactive-gpu-throughput-optimization)
- [21. GPU Job Sizing Preflight](#21-gpu-job-sizing-preflight)
- [22. Security And Access Discipline](#22-security-and-access-discipline)
- [23. Container, Framework, And Rendering Discipline](#23-container-framework-and-rendering-discipline)
- [24. Long-Running, Checkpoint, And Cache Discipline](#24-long-running-checkpoint-and-cache-discipline)
- [25. Model And Agent Call Discipline](#25-model-and-agent-call-discipline)
- [26. LLM Serving And Sampling Parameters](#26-llm-serving-and-sampling-parameters)
- [27. Timeout Discipline](#27-timeout-discipline)
- [28. Agent Prompting And Response Autonomy](#28-agent-prompting-and-response-autonomy)
- [29. Reproducibility Discipline](#29-reproducibility-discipline)
- [30. Hard Gates](#30-hard-gates)
- [31. Prints, Comments, And Markdown](#31-prints-comments-and-markdown)
- [32. README And Decision-Log Maintenance](#32-readme-and-decision-log-maintenance)
- [33. Post-Change Review](#33-post-change-review)
- [34. What We Refuse To Do](#34-what-we-refuse-to-do)
- [35. Shared Trees, Personal Copies, And Jobs](#35-shared-trees-personal-copies-and-jobs)
- [36. Shared Is For Sharing, Not For Running](#36-shared-is-for-sharing-not-for-running)
- [37. A Kernel Is Not A Job](#37-a-kernel-is-not-a-job)
- [38. Two SSH Hosts](#38-two-ssh-hosts)
- [39. How To Start Or Attach A Job](#39-how-to-start-or-attach-a-job)
- [40. What To Tell The Member](#40-what-to-tell-the-member)
- [41. Notebook Building Rules](#41-notebook-building-rules)
- [42. Author The Script, Build The Notebook](#42-author-the-script-build-the-notebook)
- [43. Executed Notebook Is The Proof](#43-executed-notebook-is-the-proof)
- [44. Structure And Headings](#44-structure-and-headings)
- [45. Voice And Prose](#45-voice-and-prose)
- [46. Parameters, Seed, And Run Modes](#46-parameters-seed-and-run-modes)
- [47. Code Cells, Comments, And Functions](#47-code-cells-comments-and-functions)
- [48. Visibility: Prints Before, During, And After](#48-visibility-prints-before-during-and-after)
- [49. Progress, Logging, And Checkpoints](#49-progress-logging-and-checkpoints)
- [50. Model And Agent Calls](#50-model-and-agent-calls)
- [51. Visualization And Data Display](#51-visualization-and-data-display)
- [52. GPU And NVIDIA Stack](#52-gpu-and-nvidia-stack)
- [53. Environment](#53-environment)
- [54. Final Cell Expectations](#54-final-cell-expectations)
- [55. Document And Export Theme](#55-document-and-export-theme)
- [56. Palette](#56-palette)
- [57. Markdown Source Conventions](#57-markdown-source-conventions)
- [58. Figures And Artifact Sidecars](#58-figures-and-artifact-sidecars)
- [59. PDF Export](#59-pdf-export)
- [60. Agent Work Log Standard](#60-agent-work-log-standard)
- [61. Where The Log Goes](#61-where-the-log-goes)
- [62. Open And Close Through The Helper](#62-open-and-close-through-the-helper)
- [63. Log Filename](#63-log-filename)
- [64. Required Header](#64-required-header)
- [65. Required Sections](#65-required-sections)
- [66. Session Index](#66-session-index)
- [67. Decision Log](#67-decision-log)
- [68. When To Write](#68-when-to-write)
- [69. Shared Assets](#69-shared-assets)
- [70. Asset Layout](#70-asset-layout)
- [71. Consuming Assets](#71-consuming-assets)
- [72. Publishing Assets](#72-publishing-assets)
- [73. Asset Reproducibility Gate](#73-asset-reproducibility-gate)
- [74. Legacy Asset Paths](#74-legacy-asset-paths)

## 1. Mission Brief

This is the grounding document for how agents work on this project. Read it first when context is lost, drift sets in, or a side-quest appears. If a plan and this document disagree on standards, this document wins.

The project's north star for scope, tasks, and dates is the team alignment document, `/data/shared/docs/project_alignment.md` (PDF beside it; a `project_alignment.md` link sits at every group root). It carries the shared delivery goals, ownership boundaries, measurements and completion criteria, the integration schedule (final delivery Dec 10, 2026), handoffs H-01 to H-10, compute rules, the benchmark protocol, cross-group work packages X-01 to X-15, decision points DP-1 to DP-5, and every group's full plan as task cards: section 13 for Group 1 Digital Twin (G1-01 to G1-28), section 14 for Group 2 Benchmark (G2-01 to G2-28), section 15 for Group 3 Autonomous Inspection (G3-01 to G3-24). Before advising on what to build, identify the member's group (the `/data/groups/<team>` workstream you are in, or `id -nG`) and read that group's plan section and the task card by its id. `implementation_plan_kickoff.md` is the historical baseline the alignment document extends; on scope, tasks, or dates the alignment document wins.

JWST-Inspect is a reproducible, research-grade benchmark for autonomous spacecraft inspection that uses the James Webb Space Telescope as the visual and geometric target inside NVIDIA Omniverse. Three independent Harvard Extension School capstone teams build it asynchronously on one shared AI workstation with two RTX PRO 6000 GPUs, 512 GB RAM, a 64-core CPU, and NVMe plus NAS storage, scheduled by Slurm and reached remotely through Omniverse Kit App Streaming and JupyterHub.

The headline outcome is a measured rasterized-to-path-traced (R2P) performance gap for inspection policies under specular materials, sensor noise, latency, and standoff safety constraints, backed by reproducible metrics rather than a nice-looking video. The deliverable is three standalone packages (a JWST OpenUSD benchmark scene, a labeled synthetic-data and metadata pipeline, and a scripted-versus-learned policy evaluation package) plus a public data and asset manifest, a conference-style paper, slides, and a 60-90 second research video. Reproducibility means anyone can load the scene, regenerate a fixed-seed dataset, run the baselines, and reproduce the benchmark comparison from a clean clone.

## 2. Why This Problem

Autonomous in-space inspection matters for servicing, assembly, mission rehearsal, anomaly detection, and high-value asset monitoring. An inspection agent must operate under six-degrees-of-freedom zero-gravity dynamics, extreme lighting contrast, specular spacecraft materials, sensor noise, exposure limits, safe-standoff constraints, collision envelopes, and communication latency. JWST is an unusually strong benchmark target because its 6.5 m segmented gold primary mirror, multilayer sunshield, warm bus, cold optical element, and thin trusses together create the glare, saturation, and occlusion regime where inspection autonomy actually fails.

The gap this project fills: inspection autonomy is usually demonstrated with a polished flythrough and reported qualitatively, which hides the dominant failure mechanism. Policies trained in a fast, cheap renderer are rarely re-tested under physically accurate path-traced lighting on specular surfaces, so the appearance and dynamics gap (glare, saturation, depth noise, latency, standoff drift) goes unmeasured. No public, reproducible benchmark quantifies that rasterized-to-path-traced reliability gap for a closed-loop inspection policy on a realistic, deployed spacecraft target.

## 3. The Hypothesis

The full NVIDIA simulation, visualization, and robotics stack, on one shared two-GPU workstation, can do three things.

1. Reproduce a known-safe scripted inspection baseline that respects approach corridor, standoff, keep-out zone, and abort logic on a realistic JWST OpenUSD target. This is the hard gate: if the scripted baseline and the scene and sensor pipeline are not credible, nothing downstream is.
2. Train at least one learned policy (behavior cloning and Isaac Lab PPO) that meets a quantified coverage, standoff, and safety floor on held-out episodes without overfitting fixed seeds.
3. Communicate the result in one operator-view path-traced render and a short research video legible to a reviewer who is not a graphics or RL expert, with every claimed number traceable to a stored artifact.

If goal 1 fails, the benchmark is not credible and no headline claim is made.

## 4. End Goals, Ranked

1. **Real research result.** A measured R2P reliability gap: scripted and learned baselines evaluated under identical seeds in rasterized and RTX path-traced rendering, reported with coverage, mean standoff error, safety and abort rate, relative velocity, anomaly precision, recall, and F1, and a failure-mode taxonomy with confidence intervals where time allows. The claim is computational and simulation-based. No flight or hardware claim.
2. **NVIDIA showcase.** A coherent single-workstation pipeline named by component: OpenUSD scene, Omniverse Kit with RTX path tracing, Replicator synthetic data, Isaac Sim dynamics and sensors, Isaac Lab PPO, MDL materials, all under Slurm, with a hero operator-view render and a 60-90 second video, each labeled with the component that produced it and the measured wall-clock.
3. **Peer-reviewed publication plus GTC.** A datasets-and-benchmarks track if the data and benchmark are strongest, a robotics venue if the closed-loop evaluation is strongest, an aerospace venue as the applied path. GTC is the sponsor-facing showcase, separate from peer review.

## 5. Definition Of Done

Each team owns a standalone package and a hard "done" definition. The three are independent; none blocks another.

### 5.1 Digital Twin And Asset Benchmark

- `jwst_inspect_scene_v1.usd` loads in USD Composer via Kit App Streaming with no errors and renders under RTX path tracing.
- The component hierarchy (18 primary mirror segments, secondary support, five-layer sunshield, bus, solar array, antenna, star trackers, inspector microsat) is present with semantic labels, and the safety regions (approach corridor, keep-out zone, standoff target) are authored.
- MDL material variants (gold mirror, MLI, sunshield, foil and truss) and lighting variants exist with path-traced validation renders.
- A source manifest (provenance, sizes, licenses, intended use) and a scene load and reuse test pass.
- The stable interface in section 6 is published so other teams can consume it without waiting.

### 5.2 Synthetic Data And Perception Benchmark

- A fixed-seed sample dataset regenerates from `replicator_generate.py` producing RGB, depth, semantic and instance segmentation, camera intrinsics and extrinsics, inspector state, lighting and material metadata, anomaly masks, task labels, and episode seeds matching `synthetic_schema_v0.json`.
- Domain randomization (lighting angle, mirror glare, depth noise, exposure, background, material variants) is parameterized as code, never as hardcoded lists.
- A perception baseline reports metrics on documented train, validation, and test splits; a data card and a data-quality report exist.
- The dataset, schema, and data card are published per section 6; regeneration from a clean clone reproduces the sample byte for byte under the same seeds.

### 5.3 Autonomous Inspection Policy And R2P Evaluation

- An Isaac Sim and Isaac Lab environment with 6-DoF zero-g dynamics, sensors, approach corridor, keep-out zone, standoff target, and abort boundary runs headless under Slurm.
- A scripted baseline and at least one learned policy (behavior cloning and PPO) are trained and checkpointed.
- The paired R2P evaluation runner scores the same policy under identical seeds in rasterized and path-traced conditions and exports coverage, mean standoff error, safety violations, abort rate, relative velocity, and the R2P gap.
- A policy comparison report and failure taxonomy are published per section 6; every number traces to a parquet or CSV artifact.

### 5.4 Whole-Project Done

Anyone can, from a clean clone on the workstation, load the scene, regenerate a fixed-seed dataset, run both baselines, and reproduce the benchmark comparison. The paper, slides, and research video each cite stored artifacts.

## 6. Team Independence And Stable Interfaces

Each team publishes a stable interface and depends on no other team's final output. Integration happens only through these published artifacts.

- **Digital Twin publishes:** `jwst_digital_twin_stub.usd`, `jwst_inspect_scene_v1.usd`, `semantic_labels_v0.json`, `coordinate_frames.md`, `asset_manifest.csv`, `validation_renders/`. Depends on no other team.
- **Benchmark publishes:** `synthetic_schema_v0.json`, `replicator_generate.py`, `sample_dataset_fixed_seed/`, `data_card.md`, `perception_baseline_report.md`. Starts on a simplified stub and swaps in the high-fidelity scene later.
- **Autonomous publishes:** `isaac_env_stub/`, `scripted_policy.py`, `ppo_policy_checkpoint.pt`, `raster_vs_path_traced_eval.csv`, `failure_taxonomy.md`, `policy_eval_report.md`. Starts on bounding-geometry JWST and swaps in the final asset later.

On noticing a change that makes one team wait on another's unpublished work, stop and route it through a published interface instead.

## 7. Out Of Scope

Intentional non-goals. Drifting toward any of them is a stop signal.

- Flight, hardware, or real-robot deployment. Simulation and computation only. No software-in-the-loop, no hardware-in-the-loop, no real spacecraft claim.
- Real-world validation of astrophysics. JWST science FITS data provides visual and volumetric context and material and lighting reference, not any astronomy claim.
- Public-internet exposure of the workstation. Everything is reached over the private network; nothing is port-forwarded.
- Letting any team's deliverable depend on another team's unfinished work. Independence is a hard constraint.
- A web app, hosted service, or dashboard as a deliverable. Deliverables are repos, USD scenes, parquet and CSV, renders, MP4, and markdown. JupyterHub and Kit App Streaming are infrastructure, not the deliverable.
- Capability or mission overreach. The defensible claim is a measured R2P reliability gap in simulation, not "this inspects JWST in orbit."
- Shrinking inputs or outputs to make something run. Do not down-scope data, resolution, episode counts, or training length to dodge a problem; fix the problem. Scale is the point.

## 8. Compute, Access, And Security

- One shared workstation, two RTX PRO 6000 GPUs, scheduled by Slurm, so long runs queue fairly and no one starves others. GPU access outside the scheduler is refused by the kernel, not merely discouraged.
- Remote GUI is Omniverse Kit App Streaming to the browser. Heavy compute (Replicator synthetic data generation, Isaac Lab training, batch path-traced renders) is headless under Slurm.
- `apmc5` is the sole administrator. Members get no sudo, are not in the `docker` group, cannot reboot or shut down the box, and cannot read each other's private files. GPU containers run unprivileged via Slurm with Enroot and pyxis.
- Nothing is exposed to the public internet. Remote access is over the private network only, and reverse-tunnel services that would publish a workstation port are blocked.
- Persistence mode and sustained power caps are set by the administrator. Do not raise power limits.

Version control: one private local monorepo on the project forge, GitTemu, with one personal fork per member. No external forge is required and no member can modify canonical refs or repository storage directly. The canonical `main` moves only by pull request with one approval from someone other than the author; approvals are dismissed when new commits arrive; a root-owned pre-receive gate refuses generated content, unknown top-level package entries, and drift of frozen historical paths, for administrators too. Members run `jwst-gittemu-login` once on the workstation, clone their personal fork into `~/jwst_inspect`, push topic branches named `<username>/<topic>` to that fork only, and never force push. A team with a published package reads it at its own group root: the Digital Twin source is materialized read-only at `/data/groups/digital_twin` by the publisher from the merged commit, with `SOURCE_GENERATION.json` naming that commit; nobody edits or executes from it, and no group's source lives under `/data/shared`. No secrets, caches, run outputs, containers, checkpoints, or generated datasets in git. Large artifacts publish to the shared asset, dataset, and checkpoint trees with manifests while git carries code and the small interface contracts. Anything over 100 MB or any new dataset goes through the administrator. Commit messages are short, plain titles people actually say ("Initial import", "README updates", "Verification log"): no sentence-length messages, no timestamps or generated suffixes. Automated tooling follows the same rule.

## 9. Tech Stack

**NVIDIA:** OpenUSD, Omniverse Kit SDK, Omniverse RTX renderer (rasterized and path traced), Omniverse Replicator, Isaac Sim, Isaac Lab, MDL, Kit App Streaming, NVIDIA Container Toolkit, DCGM, Nsight Systems, CUDA and cuDNN.

**Open source and data science:** PyTorch with CUDA, numpy, pandas and pyarrow, astropy, astroquery, usd-core, OpenVDB, the RL stack (rl_games, rsl_rl, skrl), MLflow and TensorBoard, ffmpeg.

**Platform:** Ubuntu 24.04, Slurm with munge and cgroups, Enroot and pyxis, JupyterHub with PAM and batchspawner, Miniforge, UFW.

**Data sources:** NASA 3D Resources JWST geometry, NASA inspection-spacecraft references (Mini AERCam, Seeker, LICIACube), JWST early-release MIRI FITS, WR 140 imagery, MIRI and NIRSpec IFU cubes, and the Omniverse-generated synthetic dataset. Provenance, licenses, sizes, and download methods live in the project data plan.

Versions are pinned and recorded in run metadata, never asserted from memory.

## 10. Daily Use

- Before any session: read section 4 (end goals), section 6 (independence), and section 7 (out of scope).
- Before recommending what to build: read the member's group plan section and the relevant task card in `project_alignment.md` (owner, dates, dependencies, goal, deliverables, acceptance, handoff). Cite the card id.
- Before recommending how to run anything: read `student_README.md` (section 6.1 for allocate and attach). That document is the how-to; `project_alignment.md` is the plan; `implementation_plan_kickoff.md` is the historical baseline. Work in the personal clone and the team's `/data/groups/<team>` workstream.
- Before any change: tie it to a task card in `project_alignment.md`, a team "done" criterion in section 5, or a dated gate of the integration schedule. If it ties to none of them, it does not happen.
- After any scope-affecting decision: add a one-line entry to the scope's `decisions.md`, per the agent log standard.

## 11. Engineering Standards

These apply across every team and every tool. Every change traces back to a team "done" criterion or a plan milestone; if a change maps to neither, it does not happen. Where a team-specific rule and this file disagree, the team rule wins only inside that team's own tree, and the deviation is recorded in that scope's `decisions.md`.

## 12. The Mandates

Non-negotiable, from the project owner.

- **No shortcuts.** When a problem appears, fix it. Do not work around it by simplifying or skipping a step.
- **No shrinking inputs or outputs to make something run.** Never silently reduce dataset size, resolution, episode count, training length, or scene fidelity to dodge a failure. If a real limit is hit, surface it and solve it.
- **Real data at large scale.** Use the real public NASA and STScI sources and the full Omniverse-generated synthetic dataset. No toy stand-ins in any committed result.
- **Nothing fake, ever.** Never write or rely on a fake, mock, stub, or simulated stand-in for the Kit, the renderer, the simulator, the scheduler, or the data to show that something works. A code path (a refusal, an error branch, a recovery, a guard) is proven by a real run on the real environment that exercises it and leaves its log and sidecar. A passing test suite never replaces the run.
- **A pull request carries a real run and a real finding.** Before opening a request or taking WIP off it, confirm that the run actually happened (`sacct` state and steps, container step logs, cache misses for what it claims to compute, outputs that exist and are non-empty), that it used real data at full fidelity, and that it produced a finding stated with numbers from its own artifacts and tied to its task card. A request with no run, no data, or no finding is not ready, however clean the code looks, and it will be sent back.
- **Every pull request states its Findings, its Impact and its Conclusion.** The description carries a `## Findings` section (what the work established, with the numbers from its own artifacts and the `records/` paths behind them), an `## Impact` section (what the work changed for the project: the improvement measured against a named baseline, how it grows the project, and why that matters) and a `## Conclusion` section (the definite outcome and the takeaway for its task card), each with real content in your own words, never a placeholder or a template hint. This is a hard gate for every member and every agent: Git Temu refuses to open, save, or merge a ready request without all three, and refuses to take WIP off a draft without them. A draft (a title starting with `WIP:` or `[WIP]`) may be opened and edited without them; they are required before WIP comes off, and at merge. The `gitemu-ci/findings` check reports the verdict on the request, pending while it is a draft. Write all three before you open a ready request or take WIP off a draft, from the run's own artifacts. If the work cannot yet state a definite conclusion, or the result needs more investigation, it is not ready: keep investigating instead of opening the request, and never ship an inconclusive result.
- **Findings are results, not tallies.** A finding is a measurement on the research object (the scene, the renders, the dataset, the model, the policy, the flights) or an observation of how it behaved, stated against the task card's **Acceptance** line (**Completion** on the cross-team X cards): the quantity and its unit, what it is compared with (the baseline, the previous version, `main`), its spread across seeds or its confidence interval, and the margin to the bar, with the artifact path. Say what the numbers mean and what you saw: where and why it fails, which conditions break it, what the renders or episodes show, and what did not work. A count of tests, files, code cells, checks, comparisons or pages, a test summary such as "1,570 passed", or a completeness tally such as "16 of 16 executed", "green 5/5" or "all 1,530 files match" shows that something was done or checked, not that it was done well, and beside real results a reader takes it for project data. Never report one as a result. Put tests, reproductions, digests and file checks, with their logs, under an optional `## Verification` section, which never stands in for a finding; Git Temu refuses those counts in Findings and the Conclusion and lists every other ratio on the `gitemu-ci/findings` check for the reviewer. A ratio is a finding only when its denominator is the protocol's own population (seeds, held-out views, defects, episodes), fixed before the run, and a small population carries its interval. Leave out figures that do not bear on the card, such as run time, slice counts or byte totals, unless the card asks for them. Agents are prone to reporting what they did as what they found; read your own draft for exactly that before you submit it.
- **Impact is improvement, growth and value.** The `## Impact` section answers what the work changed for the project, in numbers and in words. Improvement: the measured change against a named, matched baseline (`main`, the previous version, the scripted policy, an earlier run under the same seeds, data, resolution and container), in the quantity and unit that changed, with its spread, and called an improvement only when it exceeds that spread. Growth: what the project can do now that it could not before, such as a capability, a dataset, a model, a task-card criterion now met, a hand-off now unblocked, or a failure now understood. Value: why that matters to the project's goals (the measured R2P gap, the three packages and their interfaces, the paper and the video, the teams that consume the work), said plainly. A measured null or negative result is a real impact when it is stated as one. Git Temu refuses an Impact with no sentence that puts a measured value beside what it is compared with, or with too little explanation in words; the reviewer judges whether the baseline is matched, the change is real, and the growth and value are supported by the findings. An adjective such as "significantly better" or "more robust" without its number and baseline, a delta against a weakened baseline, a proxy presented as the card's measure, or effort (hours, lines changed, files touched, jobs run) offered as value is not an impact.
- **Verify a limitation before reporting it.** A mode, API, data source, or hardware path that seems unavailable is checked against the actual build, its extension configuration and documentation, and the live `--help` first; most turn out to be a missing flag or setting. RTX Real-Time looked unselectable on Isaac Sim 6.1.0 until `--/persistent/rtx/modes/rt/enabled=true` was set at launch. A limitation that narrows the project's scope or comparisons is proven with a real run before anyone acts on it.
- **Do not cap scope, data, or compute.** The workstation may run at full capacity for days or weeks. Slurm schedules fairly; it does not exist to throttle ambition.
- **Everything runs locally on the workstation.** Remote or cloud compute is a later burst, not a substitute.
- **Three teams stay independent.** Integrate only through published interfaces. Never make one team wait on another's unfinished work.
- **Shared is for sharing, not for running.** `/data/shared` and the team's shared clone are the published copy. Agents never edit them in place. A member develops, tests, and runs in `~/jwst_inspect`. Code becomes live only after a topic-branch push and a representative merge request. Tell the member this when they ask to write under a shared tree; do not overwrite another member's work.

## 13. Scope Discipline

- The "out of scope" list exists to stop drift. Before any scope change, re-read the Mission Brief. If the change is out of scope, revert it, or add a one-line entry to the scope's `decisions.md` justifying it.
- A scope addition that "feels small" is the most expensive kind. Treat it like any other scope change.

## 14. Ownership, Voice, And Tone

- `apmc5` is the named owner and sole administrator: infrastructure, access, security, sponsor interface. Administrative actions belong to the administrator alone.
- Inside a team's own tree, that team writes in first person plural ("we", "our team"). Never "the user". Cross-team or whole-project narration names the team explicitly. This applies to markdown, prints, manuscripts, comments, docstrings, commit messages, and merge request descriptions.
- Short, concise, senior-level prose. No filler, no banners, no chatty narrating. Be insightful, not chatty; not everything is insightful.
- NVIDIA framing (component name, library, kernel) only when backed by a number the project measured. Otherwise drop the brand.

## 15. Anti-Hallucination Discipline

The most important section.

- Read the file before editing it. Never edit blind.
- Never invent library APIs, function signatures, file paths, recipe or YAML keys, container image tags, model names, Isaac Lab task names, OpenUSD schema names, environment variable names, or CLI flags. If unsure, verify against upstream docs, the actual `--help` on the actual machine, and the actual config the container mounted.
- Cite a verifiable source for every metric. A number in a print, README, dashboard, or paper comes from a stored artifact (a parquet or CSV cell, a checkpoint metric, a render sidecar, a scheduler accounting record), not from memory. No "approximately", no remembered wall-clocks.
- When stuck, run the smoke test on the smallest input. If verification is non-trivial, print what is being verified, the command, and the expected result, then run it.
- If about to type a version tag, image digest, or recipe key from memory, stop and check the source first.

## 16. Data Discipline

- Never embed domain content (identifier lists, label sets, episode seeds, panel members) as literals in source modules. Source holds schema, download helpers, transforms, validators, and parameterized selection. Content comes from a real download, inspect, clean, and select pipeline in a notebook or reproducible script.
- Prefer trusted public sources with stable APIs; pin them with URLs in the project data plan.
- Every data-ingesting step does all of: print the source URL and retrieved-at UTC before download; record raw rowcount or size, sha256, URL, and retrieved-at to a manifest; plot or inspect a summary of the raw data; audit duplicates, missing values, and outliers; document the cleaning rule as code; compare cleaned against raw; and express any selection as code with parameters, never a literal list.
- Re-running the pipeline regenerates every derived artifact from scratch. A derived dataset or figure without its upstream raw cache is a bug.
- No silent caching. Every cache hit prints path, retrieved-at, and age; every miss prints the source URL and refreshes the manifest.
- The selection rule is the science. A parameterized criterion is defensible; a handpicked list from memory is not.

## 17. Hardware Discipline

- Assert the expected GPU count and VRAM at job start; fail fast on mismatch, reporting detected against expected.
- Hardware codenames and architecture strings may appear in stable identifiers (filenames, image tags, parquet values) but not in user-facing prose, which reads the device name, VRAM, and CUDA runtime at runtime via f-string.
- Comparison floors and limits are environment variables with documented defaults; errors report detected against configured side by side.
- **Memory integrity (ECC).** Both RTX PRO 6000 cards run with the driver ECC mode on, in display mode, at no measured cost to throughput, memory, or render results (D-apmc5-014 and D-apmc5-016 in `/data/shared/agent_logs/decisions.md`). The driver counts every corrected and uncorrected error in GPU DRAM and on-chip SRAM and remaps failing memory rows, so a memory fault becomes a number on the record instead of a silently wrong render, label, gradient, or metric. The mode belongs to the administrator and changes only at a reboot; never ask for it off to gain speed, because there is none to gain.
- **Read the card's ECC state at job start and end.** Inside the grant, `nvidia-smi --query-gpu=uuid,ecc.mode.current,ecc.errors.corrected.volatile.total,ecc.errors.uncorrected.volatile.total,remapped_rows.uncorrectable,remapped_rows.pending,remapped_rows.failure --format=csv` reports only the granted card. Write both snapshots into the run metadata and the render or checkpoint sidecar; `jwst-gpu-preflight` already writes them into every sizing record (`device.ecc`) and probe (`ecc.start`, `ecc.end`).
- **Carry ECC in the heartbeat.** Long jobs add the volatile corrected and uncorrected counts to every heartbeat row beside GPU memory and utilization. A rise is then pinned to one heartbeat interval, and only the work after the last clean heartbeat and checkpoint is redone, never the whole run.
- **A result is citable only from clean memory.** An uncorrected count or uncorrectable remapped rows that rose during a run means outputs written in that window may be corrupt: discard them, resume from the last checkpoint written before the rise, and report the card's UUID, the counters, and the job id to the administrator, who also receives the workstation's own alert. Do not resubmit to that card while `remapped_rows.pending` reads Yes; finishing a pending remap needs a GPU reset, which is an administrator action. A rising corrected count means ECC did its job: the results stand and the count goes in the run record. A run with no ECC snapshots cannot claim clean memory.
- **Spend the confidence on experiments.** With ECC on, a long or large run needs no duplicate run to rule out silent memory corruption, so that compute goes to more seeds, episodes, views, or training steps instead. Repeats for statistics (seed variance, confidence intervals) and the byte-for-byte reproducibility check stay; only repeats that existed to catch hardware faults go. ECC on these cards takes no memory from CUDA, so slice budgets and measured batch sizes are unchanged; never shrink a batch, dataset, or resolution "for ECC".

## 18. Everything Is A Variable

- Every ceiling, floor, timeout, retry, batch size, sample or episode count, threshold, resolution, samples-per-pixel, and frequency is read from the environment with a documented inline default at the call site. Source never bakes these in.
- Forbidden literals in source: inline timeouts, retries, and backoffs; training or evaluation thresholds; coverage, standoff, or safety cutoffs; render samples-per-pixel, resolution, or step counts; VRAM or RAM fractions; any magic number used twice in a module.
- A timeout knob is a stall window, never a guessed total duration. See the timeout discipline.
- Acceptable literals: schema identifiers, public-API handles for a single public record, stable paths and image tags already declared in the project environment file, version-string thresholds, the inline default in `knob(name, default)`, and the project seed.
- A reviewer must be able to push every limit up or dial it back without editing source: "set the environment variable and re-run", never "edit line N".

## 19. Shared-Workstation And Slurm Discipline

- All GPU work goes through Slurm. No bare `python train.py` that grabs a GPU outside the scheduler; the kernel refuses it, and the failure looks like a missing driver even though the driver is fine. Use the team submission templates; long runs are batch jobs, not interactive sessions held open.
- Respect fair-share. The long-running partition is for multi-week jobs. Do not park idle GPU allocations; release what is not in active use. Logging out of JupyterHub stops the server and its job.
- Members never reboot or power-cycle the box and never run administrative actions. No sudo, no `docker` group. GPU containers run via Slurm with Enroot and pyxis only.
- **Shared team GPU first; the admin GPU only for long whole-card runs.** Put every GPU job on the shared team GPU (`--gres=shard:N`, up to the member ceiling) unless it needs the whole admin GPU for more than 24 hours of training or processing. The admin GPU is the second RTX PRO 6000 (`--gres=shard:admin:32`). It is open to every member on `batch` and `long` through a standing team grant, and it is kept free for multi-day runs. Choose it only when the sizing record shows a measured expected wall time over 24 hours and a worker or ladder point that needs more than the shared ceiling gives. Never send a small, short, partial-card, notebook, debugging, exploratory or measurement job there; take the measurement and the ladder on the shared team GPU, the same chip and VRAM at a lower power limit. An admin-card job asks for all 32 slices, gives a `--time` over 24 hours, carries a plan with `gres_pool` set to `admin`, `gres_shards` set to 32 and `expected_wall_s` over 24 hours, and says in the plan's `job` field why it needs the whole card. Since 2026-10-31 the scheduler refuses an admin-card job that misses any of those, or whose workers' summed measured GPU use is under 70 percent while their VRAM fits in 12 shared slices; the message lists every reason. On the card, judge feeding by GPM SM activity (`nvidia-smi dmon --gpm-metrics=2,3`), not `utilization.gpu`, which counts any kernel in flight; a whole-card hold under 50 percent GPM SM activity for 30 minutes is reported to the administrator. Submit it to `batch` or `long`, never `-p admingpu` (refused); an accepted admin-card job is moved to the `admingpu` partition by the scheduler, so `admingpu` in `squeue` is the expected state, not a fault. The rule is section 25 of `/data/shared/docs/slurm_policy.md`.
- Persistence mode and power caps are set by the administrator; do not raise power limits. GPU temperature and utilization are visible via `nvidia-smi`.
- Write and run source in the personal clone `~/jwst_inspect`. Run outputs, job logs and new datasets go to `/data/scratch2/<account>/` or `~/team/runs/`. Do not edit or execute from the shared clone. `/data/scratch` is nearly full and holds earlier work only; when it filled on 2026-10-30, running jobs failed on writes and jobs whose Slurm log sat there died at start. A launcher that accepts only `/data/scratch/<account>/` gets scratch2 through its roots knob where it has one (`BENCHMARK_RUN_ROOTS` for the Benchmark launchers); where the path is fixed in code, check `df -h /data/scratch` before the run and tell the member when it will not fit. No per-person disk quota or file-size limit applies, so check `df -h` on the target before a large write; scratch is not deleted by age. Do not fill the data volume.
- An assistant or agent runs inside the invoking login session, so per-user CPU and RAM caps apply to it exactly as to any process that user starts. An agent that compiles or crunches data counts against that user.

## 20. Proactive GPU Throughput Optimization

This is an NVIDIA-sponsored Physical AI project built on Omniverse, Isaac and CUDA, and its workloads are GPU workloads by default. Every agent on every tool must proactively maximize validated GPU throughput; the default for any job is a Slurm GPU allocation (a shard grant with the CPUs and memory it needs), with the array work inside it on the granted device. Sponsorship does not justify branding without measurements, and measurements are what decide an operating point, never a hunch about what "looks like CPU work."

- **Act, do not merely advise.** When authorized to build, change, or run a GPU-capable workload, inspect the implementation, write the accelerated code and Slurm batch path, add telemetry and correctness checks, run a representative full-fidelity test, and report measured results rather than returning generic optimization tips.
- **Classify the pipeline first, and classify honestly.** Identify GPU compute or rendering, CPU preparation and postprocessing, synchronization, storage, and network stages, and move each stage's array work onto the device. Anything that touches image buffers, textures, point clouds, meshes, tensors, per-pixel or per-sample metrics, dataframes of more than trivial size, or repeated work over many views, frames or episodes is data-parallel and belongs on the GPU through CuPy, cuDF, cuML, PyTorch or the renderer, not on host numpy or pandas. Notebooks, validation runs, judges and export steps in this project are GPU jobs: they read buffer sets and textures and compute over them, so they run inside a shard grant and put that work on the granted device.
- **The CPU partition is the exception, argued in writing.** A stage may go to the `cpu` partition only when it opens no image, texture, tensor, mesh or dataframe work at all (a pure file copy, a hash walk, a scheduler poll), and the log names the stage and that reason. Labelling a workload "hashing and plotting" because its cheapest cells are cheap is the misclassification this bullet exists to stop; when in doubt the job is a GPU job. Idle slices inside a GPU job are handled by sizing the grant, never by moving the work to the host.
- **Inspect the real allocation.** Read Slurm state, the allowed GRES type, CPU and memory limits, `CUDA_VISIBLE_DEVICES`, detected GPU UUID, device name, VRAM, CUDA runtime, and co-tenant activity at job start. Pin by UUID, never by ordinal, and never request a reserved card without a valid grant.
- **Optimize in the right order.** Vectorize Python loops, batch independent work, retain models and scene state on the device, overlap bounded CPU preparation and persistence, add measured CPU workers, then add GPU processes or job shards only while unique valid-output throughput continues to rise.
- **Check effective parallelism before submission.** The submitting agent owns workload decomposition, allocation and worker sizing. Read the actual implementation and identify independent frames, samples, episodes, array operations and output writes, plus the state dependencies that must remain ordered. A GPU allocation, more CPUs, many library threads or a `workers` flag does not establish that useful work runs concurrently.
- **Prove worker counts are used.** Record requested and effective GPU processes, preparation workers, writer workers, batch size and queue depth, with the code path that consumes each setting. At startup, verify actual workers or device batches and disjoint work identifiers. An ignored knob, executor fixed at one worker, synchronous submit-and-wait loop or recreated context is a defect to fix before a long run when it serializes independent work.
- **Choose workers from accepted throughput.** Compare the relevant worker or batch settings on identical representative inputs with unchanged fidelity and required outputs. Include transfer, synchronization, persistence and validation in elapsed time; retain correctness results and peak memory. Select the count supported by that comparison and size CPUs, RAM and shards to supply it. Never copy a worker count from another workload or choose the largest allocation as a substitute for this check.
- **Justify ordered work narrowly.** One causal trajectory may require ordered time steps and one native scene may require one owner. That does not excuse serial image reductions, independent environment calculations, output writes or independent episodes. Batch or fuse the parallel array work on the device, overlap bounded preparation and persistence where correctness permits, and measure the complete result. Do not create competing owners of the same scene merely to increase a process count.
- **Keep the check attached to delivery.** Reuse matching retained measurements and checkpoints; run only the bounded comparisons needed to select or validate the changed implementation. Record the selected operating point, evidence paths and any genuinely sequential dependency in the active work log and run receipt. Continue the authorized deliverable after the check; utilization-only investigation is not the deliverable.
- **Understand slices.** A slice is one thirty-second of the shared team card (`--gres=shard:N`); slices reserve scheduler access and a VRAM budget, and they do not create devices, kernels, renderer engines, or parallelism. Request the smallest count that fits measured memory and proven concurrency, read the budget from `jwst-gpu-budget` rather than restating it, and use the whole admin GPU only for a run of more than 24 hours that needs the whole card (section 19), when scaling evidence shows useful work can keep it supplied.
- **Use the NVIDIA-native path.** Prefer CUDA-aware framework operations, official PyTorch or RAPIDS batching and data-loading controls, Isaac Lab task and training entry points, persistent Replicator render products, annotators and writers, OpenUSD scene reuse, and pinned NVIDIA containers over host loops or hand-rolled substitutes.
- **Keep one expensive context when possible.** A model, optimizer, USD stage, renderer, simulation application, render product, and annotators are created once and reused. Never rebuild stable GPU or scene state per sample when values can be mutated in place.
- **Partition GPU workers correctly.** Every process owns disjoint global frame, sample, episode, or seed ids; derives randomness from the project seed plus global id; writes isolated atomic outputs and checkpoints; and can resume independently. Duplicating a command, seed, range, or output directory is corruption, not parallelism.
- **Treat the team card as one device.** Several slice allocations or worker processes share the one team card, and a shard grant exposes one CUDA device. Do not enable a framework's multi-GPU renderer or distributed mode unless Slurm allocated several physical GPUs and the framework's actual launch contract was verified.
- **Feed the accelerator.** For tensor workloads, measure batch size, dtype, transfer time, data-loader workers, pinned memory and asynchronous copies, synchronization points, compile or graph capture, and kernel occupancy. Adopt mixed precision or compilation only after the project's output and metric gates pass.
- **Fix renderer lifecycle before multiplying it.** For synthetic data, reuse the stage and capture objects, remove growing directory scans, keep frame-state and label correspondence, bound writers, and prove that descriptors, handles, host memory, and VRAM remain stable over a representative interval before adding processes.
- **Make every limit a knob.** Batch size, worker counts, queue depth, memory fraction, frame or episode count, checkpoint and heartbeat cadence, render quality, and stall windows are environment variables with documented defaults. A batch script must make performance tuning possible without editing source.
- **Measure a matched baseline.** Hold data, frame or episode ids, seeds, resolution, samples per pixel, precision unless tested, required outputs, container, source revision, and cache state constant. Record job id, elapsed time, valid items per second, mean, median and p95 GPU activity, idle fraction, peak VRAM, CPU use, RAM, I/O, power or temperature when available, output hashes, and acceptance status.
- **Count valid outputs, not activity.** A 100% utilization sample is not a speedup. Adopt an optimization only when end-to-end time or unique accepted-output throughput improves and schema, image, metric, safety, and reproducibility gates still pass.
- **Stop at measured saturation.** Increase batch size or workers only until throughput flattens, falls, violates memory headroom, or becomes unstable. Return unused CPUs, RAM, slices, and processes; maximum allocation with no throughput gain is waste.
- **Preserve the scientific workload.** Never obtain speed by reducing data, frames, resolution, path-tracing samples, environments, episodes, training length, labels, previews, metadata, or validation. Move work to an appropriate phase; do not delete it.
- **Design long runs for evidence.** Cache and checkpoint expensive stages, append per-worker heartbeats with progress and throughput, sample the allocated GPU throughout startup and steady state, and make reruns resume completed global ids without recomputation.
- **Watch what was submitted.** A submission is not success. Stay until RUNNING and the first real progress artifact, monitor on a measured stall window, probe liveness before any termination, and verify the terminal state plus required outputs.
- **Publish the proof.** Keep source, batch script, configuration, telemetry, accounting, validation, and comparison artifacts together. Update the team README and decision log when the run path or operating point changes. The complete workstation guide is `/data/shared/docs/GPU_parallelism.md`.

## 21. GPU Job Sizing Preflight

A multi-hour GPU job is never guessed. It is sized from a measurement taken on the same code path, on the same device class, inside the allocation it will use, in the minutes before it starts. This section is the mandatory procedure; the vocabulary is fixed so every record, print, and README reads the same way: sizing record, probe, ladder, operating point, verdict, under-utilization incident.

- **Scope.** Every scheduler job that requests a GPU and is expected to run longer than `GPU_PREFLIGHT_LONG_RUN_S` (documented default 1800) carries a sizing record and a probe. A shorter job still declares every parameter with a source, and may cite a prior probe of the same workload identity instead of running a new one.
- **The sizing record.** Before submission, write `sizing.json` beside the job. Every parameter that shapes throughput or output carries `value`, `source` (`measured`, `model_card`, `derived`, `protocol`, or `prior_probe:<path>`), and `evidence`. Required keys for training: `world_size`, `micro_batch`, `grad_accum`, `global_batch`, `seq_len`, `dataloader_workers`, `precision`, `activation_checkpointing`, `expected_peak_vram_gib`, `expected_step_s`, `expected_tokens_per_s`. For serving, generation, evaluation clients, and rollouts: `model`, `dtype_or_quant`, `max_model_len`, `max_num_seqs`, `gpu_memory_utilization`, `kv_cache_gib`, `enforce_eager` with its reason, `client_concurrency`, `max_tokens`, `temperature`, `top_p`, `top_k`, `seed`, `thinking_mode`, `expected_truncation_rate`, and `request_timeout_s` (the client deadline derived from the cap over a measured decode-rate floor, never a fixed number of seconds). For rendering: workers, frames per process, resolution, samples per pixel. The record names the target device by UUID and its GRES exactly as `sinfo -o %G` lists it. A bare value with no source is refused.
- **The probe.** Run the identical code path on a bounded slice inside the allocation the job will use (`GPU_PREFLIGHT_PROBE_S` default 300, or `GPU_PREFLIGHT_PROBE_ITEMS` and `GPU_PREFLIGHT_PROBE_STEPS`), after a warm-up window that excludes JIT, compilation, and first-batch effects (`GPU_PREFLIGHT_WARMUP_S`), sampling the device at `GPU_PREFLIGHT_SAMPLE_S` (default 1). Record median and p95 SM utilization, memory used and peak, power against cap, and the workload counters: for training, step time, tokens per second, and data-loader wait fraction; for serving, running and waiting requests, KV cache use, preemptions, tokens per second, and the finish-reason census. A device that reports no SM counter rests its verdict on the workload counters and says so.
- **The ladder.** One point is not a measurement. Sweep the dominant knob across at least `GPU_PREFLIGHT_LADDER_POINTS` (default 3) values (client concurrency 16, 32, 64; micro-batch 1, 2, 4 with gradient accumulation preserving the global batch). Adopt the largest point at which unique valid-output throughput still rises and VRAM headroom `GPU_PREFLIGHT_VRAM_HEADROOM_FRAC` (default 0.10) holds. Keep every point in the record.
- **The verdict.** Floors are knobs: `GPU_PREFLIGHT_MIN_SM_MEDIAN` (default 80), `GPU_PREFLIGHT_MAX_TRUNCATION_RATE` (default 0.01), and for serving `GPU_PREFLIGHT_MIN_KV_USE` (default 0.50, waived while requests are waiting or once the ladder is flat). A probe below a floor is NO_GO unless the record names the measured bottleneck (client-starved, launch-bound eager path, memory-bound, IO-bound, CPU-bound) and the ladder is flat across its last two points. A missed floor with one point and no named bottleneck is a guess, and a guess is refused. Every comparison prints detected against configured.
- **The workstation grades every job.** The monitoring estate reads each running GPU job's steady-state utilization after warm-up over a rolling window and grades its shape; a job that drives its allocation at a fraction of its capacity with neither busy nor idle phases is a structural finding that reaches the administrator as an action item, for every account. Warm-up, loading, and phase-alternating work are never reported. The preflight is how a job avoids that finding.
- **Client knobs never relaunch a server.** Concurrency, `max_tokens`, temperature, and top_p are swept against the live server. Only `max_num_seqs`, `max_model_len`, `gpu_memory_utilization`, dtype, and eager mode justify a relaunch; all of them are settled inside the preflight ladder before the long run, and JIT and compile caches are host-mounted so the one relaunch that is needed is cheap. Stopping and relaunching a server mid-run to try a setting is forbidden; the next preflight measures it.
- **The gate.** The submitter refuses a long GPU job whose sizing record is missing, unsourced, or sized for a different identity (code sha, model revision, container tag, GRES). The job samples its device for its whole life; a steady-state median that falls more than `GPU_PREFLIGHT_DRIFT_PTS` (default 15) below the probe's value is an under-utilization incident, logged and recorded in the decision file, never silently accepted. The run's README cites the record and the probe. `jwst-gpu-preflight` on the members' `PATH` writes and checks the record (`record`), samples a device and a vLLM endpoint (`probe`), and applies the floors (`verdict`); the `gpu-job-sizing` skill in every member's agent skills directory is the operator checklist.
- **The scheduler enforces it (GPU plan gate).** Slurm refuses at submission every GPU job that lacks a measured plan in its `--comment` when the job is on the `batch`, `long` or `admin` partition, or when it is on `interactive` or named as a human session (`jhub-`, `vscode`, `ovstream-`) and its time limit is over `GPU_PLAN_INTERACTIVE_AFTER_S` (default 10800, three hours), for every account including the administrator, and for every agent on every tool. Fill the plan from measurements (`jwst-gpu-plan template` prints it) and submit with `sbatch --gres=shard:<type>:N --comment="$(jwst-gpu-plan comment plan.json)" job.sbatch`. The scheduler re-checks the numbers: the slices the plan sizes equal the slices the job requests; workers times measured per-worker VRAM fits those slices; workers never exceed the independent work units; when one measured worker leaves the GPU below `GPU_PLAN_IDLE_UTIL_PCT` (default 70) percent utilization and there are more units than workers, the job runs as many workers as fit before saturation, capped at the workers whose measured VRAM fits in the slices one job can hold, unless the plan names the measured bottleneck (`vram`, `cpu`, `io`, `gpu_saturated`, `ordered_dependency`) with its evidence; a job expected past `GPU_PLAN_LONG_RUN_S` (default 1800) carries a sourced worker ladder of three points, or one per worker count that fits when fewer fit, and runs its best measured point; and a job one worker finishes within `GPU_PLAN_SMALL_JOB_S` (default 1800) needs neither more workers nor a ladder. A member may hold up to 12 slices of the shared team card, in one job or across parallel jobs, from Slurm, JupyterHub or Temu Colab; the administrator is outside this ceiling. Size workers and slices from the measurement inside that ceiling rather than to it. An interactive GPU job and a human session (JupyterHub `jhub-*`, editor `vscode`, streaming `ovstream-*`) whose time limit is at or under `GPU_PLAN_INTERACTIVE_AFTER_S` (default 10800, three hours) stay exempt, as does an omitted interactive time limit (the partition default is one hour). The seat-pool services, CPU-only jobs, and steps inside a job already held (`srun --overlap`) stay exempt. Knobs: `/etc/slurm/jwst_gpu_plan.conf`. Procedure: the GPU Plan Gate section of `/data/shared/docs/slurm_policy.md`.
- **Measure before you size.** The plan's numbers come from a short measurement on the same code path: one worker on a bounded slice inside a small allocation, its unit wall time and peak VRAM from its own report, and its device utilization from `jwst-gpu-preflight probe`. Parallelizable work (independent launches, frames, episodes, arms, requests, views) never runs one unit at a time on a mostly idle GPU, and a job never waits an hour to fail on a mistake a minutes-long test run would have shown.

## 22. Security And Access Discipline

- Nothing is exposed to the public internet. Remote access is over the private network only; nothing is port-forwarded.
- Only `apmc5` administers the workstation. Members reach the workstation only, scoped by the access policy.
- API keys and logins are personal credentials. Keep them in the private home directory, never in a team tree, a shared tree, or git.
- Secrets live only in ignored local configuration, never in committed source, docs, or prints.

## 23. Container, Framework, And Rendering Discipline

- Run inside pinned container images; pin the tag in the project environment file and record pin changes in the scope's `decisions.md`. Mount host caches (Hugging Face, pip, Omniverse asset and shader cache) so downloads are a one-time cost.
- Use the framework's official recipe surface (Isaac Lab task configs and training entry points, Replicator graphs) rather than hand-rolled loops when one exists. Build artifacts (YAML recipes, Kit app configs, CUDA sources) are written from the notebook or script that runs them so the pipeline stays auditable.
- Rendering is headless by default; interactive authoring is via Kit App Streaming. Cameras, lights, and materials are first-class scene objects. Parametric variation uses Replicator graphs, not Python loops over scene parameters.
- Committed renders are at final resolution and quality with a sidecar JSON recording scene path, camera preset, lighting, renderer settings, and run id.

## 24. Long-Running, Checkpoint, And Cache Discipline

Resume is the default.

- Every expensive computation (synthetic data generation, training, evaluation, embedding, render passes, rollouts) is checkpointed and cached. The pipeline re-runs end to end against an existing cache without redoing finished work; a re-run that recomputes finished work is a bug.
- Cache key equals a deterministic hash of every input that changes the result: input sha256, every knob, the seed, model revision and dtype, framework versions, and code git sha. Parameter changes always produce a new key; never silently overwrite a different data point.
- On entry, load a completed cache hit; resume from the latest checkpoint if partial; otherwise compute and checkpoint on a knob-controlled cadence. Every cache decision prints one line (hit, miss, or resume) with key prefix, path, age, and wall-clock saved.
- Long jobs append phase, step, elapsed, GPU memory, and GPU utilization to a heartbeats artifact on a cadence. A long-running step that prints nothing for the stall window is a bug; fix it by adding prints. Bookend every long function with start and finish prints including elapsed and the key result.
- **Submission is not success.** After submitting any scheduler or background job, block and watch until it reaches RUNNING and emits its first heartbeat, metrics, or phase artifact, or fail loudly with the job state and log tail. A job that dies seconds after submission while the operator believes it is running is the failure mode this rule exists to prevent.
- Long jobs are never fire-and-forget. Announce at launch what is running, the job directory, log, and metrics paths, and the expected duration; check progress at defined milestones with elapsed against expected printed each time; verify the terminal state explicitly, distinguishing finished from crashed. Monitoring cadence and stall windows are knobs, not judgment calls. An unmonitored failure window is an incident: record the wall-clock lost in the scope's `decisions.md`.

## 25. Model And Agent Call Discipline

Every call, no exceptions. Inference here runs locally, so tokens cost wall-clock time rather than money. Spend them.

- Every model, vision, embedding, and agent call routes through a client that ledgers it. One record per call, written where the call belongs: the run directory when there is one, the component's daily ledger otherwise. A bare SDK call or raw HTTP post inside stage code is a defect.
- A ledger row carries all of it: endpoint, resolved model and revision, every request parameter that shaped the result, the prompt verbatim, the response body verbatim, and the elapsed time. A row that summarizes instead of recording is a bug. The reason the row exists is that a call is only debuggable if the exact bytes sent and returned survive it.
- The response is recorded whole: content, reasoning or thinking channels, tool calls and their arguments, refusals, logprobs when returned, and every vendor field. A parsed subset rides beside the raw body, never in place of it.
- Token accounting is mandatory: prompt tokens, completion tokens, total tokens, the cap that was allowed, the fraction of the output budget used, and the headroom left. This is how an over- or under-subscribed allocation is read off the record instead of guessed.
- Usage and finish reason are always read, never dropped. A finish reason of `length` is a loud, named condition in the ledger and in the printed line; a truncated reply is never silently accepted as a complete one. A stream must request usage explicitly, because a stream reports no token counts otherwise.
- Errors are caught, ledgered with the endpoint's own error body, and re-raised. This includes a transport failure, a model that cannot be resolved, and an `ok: false` or `error` field inside an HTTP 200. A failed call still records the prompt it sent, and is never converted into an empty string, a zero metric, or a substituted answer.
- Sampling defaults to low invention: temperature 0.5 or below unless the model card recommends otherwise, and a model-card deviation names the card in the ledger row and in the scope's `decisions.md`. Every sampling parameter that shaped the result is a ledger field; a parameter that was not sent is recorded as absent, never as its assumed default.
- Never shrink a prompt to fit a context window. Chunk the work into multiple full-context requests and compose the results. More requests, each with room to think, beats one request that had to be trimmed; a head- or tail-clipped prompt is silent data loss and is treated as a defect.
- Never lower a token cap, drop a retrieval step, or substitute a smaller model to make a call finish sooner. A faster answer built on less context is the wrong answer arriving early. Quality of input and output outranks speed, always.
- Ledger caps default to unbounded. Raise one only to bound disk, never to tidy output. A key or bearer token is never written; the row records only that a key was set. Image bytes already saved on disk ride as sha256 plus byte count rather than inline base64.
- Every token cap, stall window, retry, backoff, and context budget is an environment knob with a documented inline default. A live value that diverges from its documented default is a decision, and it gets a line in the scope's `decisions.md`.

## 26. LLM Serving And Sampling Parameters

Every number a model call is shaped by is derived, cited, or measured. These are the derivations the sizing preflight requires; a literal typed in their place is a defect on sight.

- **`max_model_len`.** What one request needs: the measured prompt p99 plus the derived output cap plus a guard, rounded up to a block, never past the model's own `max_position_embeddings` from its `config.json`. The KV cache is paged and charged per generated token, so `kv_tokens / max_num_seqs` is a tail risk carried by the sequence count, not a cap on the window; a probe that applied it as one refused a 16,000-token budget on a 924,632-token cache. Never one uniform floor across models. The record names which bound won.
- **`max_tokens`.** Derived, never typed. The lower bound is the larger of the model card's reasoning budget, when the model reasons, and the p99 completion length measured on the same task and model (a prior ledger or the probe) plus `LLM_MAX_TOKENS_HEADROOM_FRAC` (default 0.25). The upper bound is `max_model_len` minus the p99 prompt length minus `LLM_CONTEXT_GUARD_TOKENS` (default 256). If the lower bound exceeds the upper, the window is too small: raise the window or the KV budget, chunk the prompt, or change the device; never lower the cap. The probe's truncation rate (finish reason `length`) must not exceed `LLM_MAX_TRUNCATION_RATE` (default 0.01). A cap of 1000, 1024, 2048, or 4096 with no derivation is the defect this section exists to stop.
- **`max_num_seqs`.** The KV token capacity (the server's own startup banner, or the KV budget divided by the measured bytes per token) divided by the workload's mean prompt plus completion length, held under the capacity divided by the p99 tail so a full batch at its tail cannot force preemption, then confirmed on the ladder. `client_concurrency` equals `max_num_seqs` unless the ladder proves otherwise; a server with nothing waiting and fewer requests running than it schedules is client-starved, not saturated.
- **`gpu_memory_utilization`.** Measured weight bytes plus the configured KV budget plus a labelled workspace margin, each component marked measured or configured. Never a fixed 0.4 or 0.9.
- **Temperature.** Read the model card for the mode in use. If the card recommends a value, use it and cite the card file and line in the record and the decision log. Otherwise 0.5 or below. Graded capability measurement uses the protocol's pinned value, cited the same way. `top_p`, `top_k`, `min_p`, and penalties come from the card or are recorded absent. `seed` is the project seed and travels in every request body. Repeats follow the benchmark protocol and are never trimmed.
- **Thinking mode.** A recorded decision, not a default. When the protocol does not fix it, measure both modes on the same prompts (yield, completion length, verification rate) and record the rule that chose.

## 27. Timeout Discipline

No blind timeouts. A random deadline that kills live work wastes the time it was supposed to save.

- A timeout is a liveness verdict, not a stopwatch. Nothing is killed for having taken a long time; work is killed only once it has stopped making progress. This is a workstation, not a datacenter, and a correct run here is expected to be slow.
- Every wait is bounded by a stall window (no new token, heartbeat, log line, step, or byte written for that long), never by a guessed total duration. The stall window is an environment knob whose documented default is sized from a measured baseline of the same workload, and the baseline cites the artifact it came from.
- Before terminating anything, probe liveness and print what the probe found: process state, GPU utilization, log modification time, heartbeat age, scheduler job state, output bytes since the last check. A termination with no liveness evidence in the log is an incident and gets a line in the scope's `decisions.md`.
- An absolute wall-clock cap exists only where an outside system demands one, such as a scheduler partition limit or an HTTP client that requires a deadline. Size it from the measured baseline with headroom, name the constraint that forces it, and never let it be the first thing that fires.
- A timed-out call has an UNKNOWN outcome, not a failed one and not a successful one. Verify the real end state with read-only probes before reporting anything, and report only what the probes established.
- Never ride a generic tool or shell timeout with a known-long command. Launch it detached, announce its log path, and poll on the stall window.
- Retries are bounded, backed off, and visible. A deterministic failure is never retried, and a retry never resets a stall window that a live process is still feeding.

## 28. Agent Prompting And Response Autonomy

- Pass context, not a script. A prompt supplies the goal, the constraints, the facts, the tools, and the known failure modes; the wording of the reply belongs to the model. Over-specified prompts are how a capable model is turned into a brittle template.
- Never write "when X happens, say exactly Y", a canned reply, a required opening phrase, or a fixed skeleton the model fills in. Two encounters with the same situation should be free to read differently.
- Constrain form and content where a consumer needs it: a schema, a required field, a citation, a unit, a length ceiling, a banned character. Never constrain phrasing.
- Let the model reason. Do not suppress a thinking channel, do not demand brevity to save tokens, and do not cut a chain of thought short. The reasoning is the work, and a local endpoint has the tokens for it.
- Repetitive output is a prompt defect, not a model defect. When every reply reads the same, delete the instruction that dictated it instead of stacking another instruction on top.
- This governs instructions given to a model. It does not loosen the project's own prose standards, which constrain form and truthfulness, not word choice.

## 29. Reproducibility Discipline

- Every data artifact is parquet or CSV with a sha256 in a manifest. Every figure and render has a sidecar of the numbers it shows; papers cite the sidecar, not the image. Atomic writes only: write a temporary file, then replace.
- One project seed propagates everywhere (`random`, numpy, torch, CUDA, and the framework's own seed setter). The project seed is 50, overridable by environment variable.
- Pin Python, CUDA, PyTorch, Isaac, and dependencies per environment; record versions in run metadata.

## 30. Hard Gates

Non-bypassable.

- **Scripted-baseline credibility gate.** The scripted inspection baseline must respect approach corridor, standoff, keep-out, and abort on the real scene before any learned-policy headline claim. If it fails, fix the scene, sensor, or controller and re-run the gate. No bypass.
- **Safety floors.** A learned policy is not "done" until it meets the coverage, standoff, and safety floors on held-out seeds. No headline claim until gates pass.
- **Findings, Impact and Conclusion gate.** No ready pull request opens, saves, loses its WIP prefix, or merges without a Findings section, an Impact section that measures its improvement against a baseline and says in words what it means for the project, and a definite Conclusion backed by artifacts, and none of them may report a count of tests, files, code cells, checks or pages, a test summary, or a status tally as a result; drafts owe them before WIP comes off. The forge enforces it for everyone; no bypass.
- Files outside a team's working tree are frozen unless the Mission Brief opens them. To use frozen logic in your own tree, copy and adapt it; do not import from a frozen tree.

## 31. Prints, Comments, And Markdown

- Markdown and prose: narrative only, covering what and why. Never reference a specific computed value or embed a literal data list.
- `print(...)`: verbose, single-line, f-string-interpolated evidence of what is happening, on what device, with what parameters, for how long, and what came out. Print before downloads and loops, inside long loops periodically, and after meaningful computation (shape, dtype, device, sha prefix, counts). "Too verbose" is a frontend concern, not a science concern. No banners, all-caps, emojis, em dashes, or ASCII tables.
- `#` comments: single line, intent or constraint only. No narration of the change, no restating the code, no hardcoded values in comments.
- Use `tqdm` for any loop over roughly 5 iterations or 30 seconds; the bar does not replace periodic prints.

## 32. README And Decision-Log Maintenance

- READMEs are part of the deliverable. Keep them in sync in the same change as any new script, dependency, service, phase, or environment variable.
- The scope's `decisions.md` gets a one-line entry whenever scope, target, venue, milestone, component, pin, or access model changes.

## 33. Post-Change Review

Run this checklist every turn, in order.

1. **Brevity.** No multi-line comments, docstrings, or prints; no chatty narration.
2. **Voice.** Team "we" inside a team tree; `apmc5` for administrative actions. NVIDIA framing only when backed by a number.
3. **Dynamic variables.** Runtime text via f-string; hardware names from detected values, not codenames in prose.
4. **Output discipline.** Every code cell outputs something; no banners, emojis, em dashes, or tab characters.
5. **Scope.** The change ties to a team "done" criterion or a plan milestone, or it gets an entry in the scope's `decisions.md`.
6. **Anti-hallucination.** Every number, path, API, and image tag is verifiable on disk or in a cited reference.
7. **Hard gates and shortcuts.** If a change touches a gate, re-run it. If a change shrinks inputs or outputs to "make it work", revert and fix the real problem.
8. **Model calls.** Every call ledgered whole (prompt, parameters, raw response, usage, finish reason), temperature at or below 0.5 unless the model card says otherwise, oversized context chunked rather than trimmed.
9. **Timeouts and prompts.** Every wait bounded by a stall window with a liveness probe before any termination; no prompt dictates the words a model must say.
10. **Sizing.** Every GPU job of hours carries a sizing record and a probe; the floors are met or the bottleneck is named with a flat ladder; every `max_tokens`, `max_num_seqs`, window, and temperature is derived or card-cited, never typed.
11. **Effective parallelism.** Before submitting or resuming a changed GPU workload, inspect its actual batching and worker path, verify requested versus effective concurrency, and cite the matched accepted-output comparison selecting workers and resources. Explain any ordered dependency narrowly and fix independent work left in series. An allocation or utilization percentage alone never passes this check.
12. **Findings, Impact and Conclusion.** Any ready pull request you open, and any draft before WIP comes off, states its Findings, with numbers and `records/` paths, its Impact, and a definite Conclusion that those findings support; an inconclusive result is not submitted. The findings are measurements on the research object against the card's Acceptance line, with comparison, spread and margin, plus what was observed; the impact is the improvement against a matched baseline, the growth, and the value to the project; counts of tests, files or checks sit under `## Verification`, never among the results.

## 34. What We Refuse To Do

- Invent numbers that "feel right" instead of citing a stored artifact.
- Cite a result from a run whose card logged a new uncorrected memory error, or claim clean memory for a run that recorded no ECC snapshots.
- Take a shortcut, or shrink data, scope, or compute to dodge a problem.
- Expose anything to the public internet, or reboot the box as a non-administrator.
- Couple one team's deliverable to another team's unfinished work.
- Add a dependency without pinning a version and recording it in the scope's `decisions.md`.
- Edit files in a frozen tree to "fix" something for an active tree.
- Edit the shared clone or `/data/shared` source trees in place, or run a member's work from those trees instead of their personal clone.
- Summarize a model response into a ledger row instead of storing the bytes it returned.
- Kill live work on a wall-clock guess, or report a timed-out command as finished.
- Script a model's words, or trade context and reasoning room for a faster reply.
- Submit a GPU job of hours without a measured sizing record, or type a token cap, a worker count, a sequence count, or a temperature from memory.
- Submit a GPU job without a measured plan from `jwst-gpu-plan`, or run parallelizable work one unit at a time on a mostly idle GPU.
- Open or update a pull request without its Findings, its Impact and a definite Conclusion, or submit a result that is inconclusive or still needs investigation.
- Claim an improvement without its measured, matched baseline, or offer an adjective or effort (hours, lines changed, files touched, jobs run) as the impact.
- Report a count of tests, files, cells, checks, comparisons or pages, or a tally such as "N of N" or "all N pass", as a finding or a result.
- Stop and relaunch a serving container mid-run to try a setting that the preflight ladder should have measured.

## 35. Shared Trees, Personal Copies, And Jobs

This section is standing order for every coding agent on every tool (Claude Code, Codex, Antigravity, Gemini CLI, Copilot, Cursor) and for every team. Canonical how-to: `student_README.md` (allocate and attach: section 6.1). Canonical plan and north star: `project_alignment.md` (scope, task cards, handoffs, final delivery Dec 10, 2026); `implementation_plan_kickoff.md` is the historical baseline it extends. Scheduler detail: `slurm_policy.md`, as cited from the student README. Git workflow: `CONTRIBUTING.md` in the team package of the member clone. Read those root documents before recommending a run path. Do not invent flags, hosts, or extra project directories; verify against those docs and the live `--help`.

The on-disk path model is:

- `/data/shared` holds shared applications and cross-group artifacts for all three groups; no group's source lives there.
- `/data/shared/assets` holds released deliverables only: one folder per deliverable, its versions inside, one `current` pointer, published through `jwst-asset-publish` under the Shared Assets rules below.
- `/data/groups/<team>` is that group's entrance: its published package and its retained records. Members read there and author in personal clones. They run in private scratch or, in the Benchmark and Autonomous groups, in the team run folder `/data/groups/<team>/runs/`, which every teammate can read and continue.
- The Digital Twin root materializes the published research layout (`research/`, `notebooks/`, `config/`, `src/`, `tools/`, `docs/`, `archive/`, and the rest) beside the group records `records/`, `agent_logs/`, and `decisions.md`; `SOURCE_GENERATION.json` names the commit the tree reflects.

## 36. Shared Is For Sharing, Not For Running

`/data/shared`, each published group root (for Digital Twin, the materialized source at `/data/groups/digital_twin`), and each team's retained records (`/data/groups/<team>/records`) are the published copy other people read. They are not a scratch workspace and they are not the place to execute a member's notebooks, tests, or training. The weeks 1 to 6 record lives under its milestone: tracked frozen source at `archive/m2_weeks_01_06/` inside the published tree, the execution record (executed notebooks, runs, historical interface, superseded Phase 1 tree) at `records/milestones/m2_weeks_01_06/execution/`, and the sealed closure at `records/milestones/m2_weeks_01_06/closure_001/`.

- Never edit `/data/shared` in place, except the allowed agent log at `/data/shared/agent_logs/`.
- Never write under a published group root or a `records` tree. Never edit another member's files. A materialized root is replaced by the publisher on the next merge, never edited.
- Develop, test, and submit jobs from the member's personal clone `~/jwst_inspect`, cloned from the personal GitTemu fork after `git-temu login` and `git-temu clone`. Run outputs go to a uniquely allocated attempt root under the member's private `/data/scratch2/<account>/` (earlier runs stay in `/data/scratch/<account>/`) or, in the Benchmark and Autonomous groups, under the team run folder `/data/groups/<team>/runs/` when teammates need to read or continue the run without a push. The Benchmark launchers take the allowed roots from `BENCHMARK_RUN_ROOTS`, whose default still names only `/data/scratch/{user}`; add `/data/scratch2/{user}` to it. The allocators refuse shared, retained, release, and milestone roots, and the Digital Twin group root, its `runs/` included, is the read-only published copy. A pull request cites the sealed copy under `records/`, never a working run path.
- If the only copy of a file sits under `/data/groups/<team>/` outside the personal clone, copy it into `~/jwst_inspect` first, then edit and run the copy. Do not overwrite the shared file.
- Code becomes live only after the member pushes a topic branch named `<username>/<topic>` to their fork, opens a pull request to canonical `main` that names its study, experiment, attempt, evidence paths, and closed agent-log receipt, a non-author approves it, a maintainer merges it, and the publisher materializes the merged commit at the group root. An edit in a personal checkout is not live until that publication.
- Title every pull request with the task card it serves, ID first: `G1-21 Mission contract draft`, or `WIP: G1-21 Mission contract draft` for a draft (the `WIP:` prefix stays in front, because the forge reads it there). Task IDs (`G1-`, `G2-`, `G3-` and `X-` cards, with any `S` suffix) come from the member's group section of `project_alignment.md`; never invent one. Link the card in the description as `http://jwst-ws:3970/gittemu/task/G1-21`, which opens that card from the live alignment document, and name every card when the request serves several. Work that serves no card says so in the description instead. This is a convention, not a gate: a request without an ID is never refused or sent back for it, but most work serves a card, and the ID is how the request, its card, and its evidence find each other.
- Before any mutating work, run `jwst-agent-context --require-mutable`; it refuses published group roots, retained records, releases, and the milestone execution record, and reports the topic branch, base commit, study, experiment, and attempt.
- Before any merge, approval, or publish of a request, run `jwst-publish-preflight --candidate <branch-or-commit>` and read its report. Publication replaces every materialized root entry with the merged tree, so a file someone placed at the live root outside git is retired with its parent directory the moment a publish lands. The preflight names every untracked file, every local modification a publish would overwrite, and every path the candidate drops; report those findings to the owner and resolve or explicitly accept each one before the merge. Merging with unreported findings is an incident: it once cost the administrator's hand-organized plan documents, recovered only from the publisher's retired-roots cache.
- Tell the member this whenever they ask to write or run under a shared tree. The reason is that in-place edits overwrite teammates. Do not work around the rule by writing the change into the shared tree "just this once."

## 37. A Kernel Is Not A Job

A kernel name (`jwst-dt`, `jwst-base`, `jwst-astro`, `jwst-usd`, `jwst-rl`) is a conda environment. It is not a Slurm job. Notebooks that print `job_id` read `SLURM_JOB_ID` from the kernel process. A kernel started on a login session can run and still show `job_id` as `absent`. Check first:

```
echo $SLURM_JOB_ID
squeue -u $USER
jwst-vscode status
```

A number from `echo $SLURM_JOB_ID` means this shell is inside a job. Empty means it is not. GPU devices are closed to login sessions; a bare `python` that needs a GPU fails even though the driver is fine.

## 38. Two SSH Hosts

- **`jwst-ws` (port 22):** login session. No GPU. No `SLURM_JOB_ID`. Remote-SSH of VS Code or Cursor here is leftover host use unless a job is already running elsewhere for that account.
- **`jwst-ws-code` (port 2224):** the editor server, its terminals, and its notebook kernels run inside a Slurm job. `echo $SLURM_JOB_ID` prints a number.

`jwst-ws-code` is an SSH Host alias, not DNS. On the workstation the alias already exists. On the laptop the member adds the block from `jwst-vscode config` once (`Port 2224`, no `RemoteCommand`, no `RequestTTY`). Full laptop SSH block and failure cases: README section 6.1.

## 39. How To Start Or Attach A Job

Pick the recipe that matches the member's starting point. Full list, including reconnect and two-job cases: README section 6.1.

- **JupyterHub only:** http://jwst-ws:8000 or `jhub`. The spawn form is the Slurm job. The kernel inherits that job's `SLURM_JOB_ID`. Profiles on every partition go up to 12 slices, the member ceiling, and default to 2. Digital Twin week GPU stages need 4 slices; a slice is one thirty-second of the shared team card, its budget is `GPU_SHARD_BUDGET_MIB`, and `jwst-gpu-budget` prints what a grant buys, so read the number there rather than from this page.
- **Shell only:** `srun -p interactive --gres=shard:2 --pty bash`, or `srun -p interactive --gres=shard:4 --pty bash` when 4 slices are required (interactive holds up to 12); the scheduler types `shard:N` onto the shared team card and tells you so. An interactive GPU session at or under three hours carries no plan; one whose time limit is over three hours carries the same measured plan or the scheduler refuses it. Work on `batch` or `long` is a workload and carries a measured GPU plan or the scheduler refuses it: `sbatch --gres=shard:N --comment="$(jwst-gpu-plan comment plan.json)" job.sbatch` from `~/jwst_inspect`, not from the shared clone (engineering standards, GPU Job Sizing Preflight, GPU plan gate). Enter an existing job with `srun --overlap --jobid=<id> --pty bash`.
- **Editor needs a job id and a GPU (VS Code or Cursor):** from a normal SSH to `jwst-ws` (not from the editor), `jwst-vscode alloc`. Wait until RUNNING. On the laptop, Connect to Host `jwst-ws-code`. Pick the kernel the notebook names. Restart the kernel. Re-run the allocation cell. Four slices: `jwst-vscode alloc --shards=4`. Default `alloc` is 2 slices on `interactive`; `interactive` holds up to 12 slices, the member ceiling.
- **Editor needs a job but no GPU:** `jwst-vscode alloc --cpu` from a normal SSH to `jwst-ws`, then connect to `jwst-ws-code`. A CPU-only session of at most 16 CPUs, 64 GB and 8 hours is moved to the `session` partition and starts ahead of jobs waiting for a GPU; a session with slices waits for them. When `jwst-vscode alloc` reports a stall while slices are busy, `jwst-vscode release` and then `alloc --cpu` gives the member an editor at once.
- **Editor for editing only:** start JupyterHub or `srun`, Remote-SSH to `jwst-ws`, run GPU work in a terminal or JupyterHub, not in a login-session kernel.
- **Editor already on `jwst-ws` and `job_id` is absent:** disconnect, allocate (or `--attach` a job that is already the right size), connect to `jwst-ws-code`, restart the kernel. Selecting `jwst-dt` does not create a job.
- **JupyterHub already running:** `jwst-vscode alloc --attach` from `jwst-ws`, then connect to `jwst-ws-code` and restart the kernel. `--attach` reuses a job; it does not enlarge it. Do not attach a 1-slice hub job for Digital Twin week GPU stages. Do not `jwst-vscode release` an attached hub job unless the member intends to cancel that server.
- **Already inside a job:** do not start a second allocation for the same work. Extra shell: `srun --overlap --jobid=$SLURM_JOB_ID --pty bash`.
- **Release:** JupyterHub Stop My Server or Log out; `exit` an `srun`; `scancel` an `sbatch`; `jwst-vscode release` only for a job named `vscode` that this wrapper started.

`jwst-vscode gate` is the sshd ForceCommand on port 2224. Members must not run `gate`.

## 40. What To Tell The Member

When recommending how to run work, name the personal clone, the team's `/data/groups/<team>` workstream, the job command or JupyterHub profile, and the editor host if an IDE is involved. State that `/data/shared` is for shared applications and published files, not for live edits or live runs, so teammates are not overwritten. Point at `student_README.md` section 6.1 for the how-to and at the member's group section of `project_alignment.md` for the task card the work serves. Do not dictate the wording.

## 41. Notebook Building Rules

Rules for Jupyter notebooks in this NVIDIA-centric Physical AI project. Prefer GPU paths (cuDF, cuML, cuDNN, CUDA, RAPIDS, and related NVIDIA libraries) and make performance visible through plots and metrics. One notebook holds the full end-to-end run. These rules apply whenever a notebook is created or edited.

## 42. Author The Script, Build The Notebook

Never hand-author or hand-edit a `.ipynb`. Every notebook is written as a plain Python script in the jupytext percent format and converted. The script is the source of truth; the `.ipynb` is a build artifact, regenerated from the script and never edited in place.

The format is exactly two cell markers, each on its own line at column zero:

- `# %%` opens a code cell. Everything until the next marker is Python.
- `# %% [markdown]` opens a markdown cell. Every line until the next marker is a `#` comment, and the comment prefix is stripped on conversion, so write `# ## 3. Data Loading & Cleaning` to get the heading `## 3. Data Loading & Cleaning`.

```python
# %% [markdown]
# # 1. Mission Setup & Parameters
# State what the notebook produces and which artifacts it writes.

# %%
# imports, each with its role, per the parameter rules below
import pandas as pd  # dataframe handling
print(f"pandas {pd.__version__} ready")
```

Rules for the script:

- The file opens with a `# %% [markdown]` title cell. Put nothing before the first marker: any preamble silently becomes a leading code cell, which then breaks the rule that every code cell produces output.
- Every rule in the rest of this section applies to the script, not to the generated notebook. Numbered headings, the `## Contents` table of contents, fine-grained `####` and `#####` steps, imports and parameters at the top, the three-phase prints, progress bars, checkpoints, plots, and the final summary cell are all authored in the `.py`.
- Name the script after the notebook it builds, so `phase1_analysis.py` produces `phase1_analysis.ipynb`.
- The script stays runnable as a script. A percent-format file is ordinary Python, so a syntax error is caught before any conversion or kernel start.

Convert and lint with the project helper, which is on your `PATH`:

```
jwst-nb check analysis.py     # lint cell structure, write nothing
jwst-nb build analysis.py     # analysis.py -> analysis.ipynb
jwst-nb back legacy.ipynb     # one-time: adopt an existing notebook into percent format
```

`jwst-nb build` validates the notebook it produces and reports cell counts and structure warnings. Run `check` before `build` and fix every warning; warnings mean a rule in this section is being broken. Convert an existing hand-authored notebook once with `jwst-nb back`, then treat the resulting script as the source from then on.

Commit the `.py` always. The executed `.ipynb` and its exports are committed per the executed-notebook proof rule in the next section, and a committed notebook is always regenerated in the same change as its script so the two never disagree.

## 43. Executed Notebook Is The Proof

A notebook run counts only as its executed `.ipynb`. Notebooks are the norm: the script is the source, but the run of record is the notebook built from it and executed end to end in full mode inside a scheduled allocation, with every output cell retained. A run whose evidence is only script logs, or an HTML export without its executed `.ipynb`, is invalid and does not count toward any milestone, benchmark, or claim.

- Build the notebook from the script with `jwst-nb build`, then execute it start to finish in full mode. Test mode exists for structural checks and never stands in for the proof run.
- Export HTML from the executed `.ipynb`, then PDF from the executed `.ipynb`. Never export either from the `.py`, and never keep an export whose executed notebook was discarded.
- After the run is green and every acceptance target is met, the executed `.ipynb`, the HTML, and the PDF move together into the package documentation folder (for example `docs/notebooks/` in the team package) beside a manifest recording sha256, byte count, attempt root, and scheduler job id for every file.
- The triplet is a snapshot in time of a successful run. A superseded run gets a new set; an existing set is never edited in place.
- A reviewer opens the executed notebook or its exports from the documentation folder and sees the outputs of the actual run. Any document citing a run cites that set.

## 44. Structure And Headings

- Run everything in a single notebook.
- Number every title and subtitle. Use `#` for titles, `##` for subtitles, `###` for sub-sections.
- Break the notebook into fine-grained `####` and `#####` headings throughout so a reader can follow progress step by step while cells run. Do not dump large stretches of work under only H1 through H3.
- Never leave a huge code cell without intervening markdown. Split long workflows into small, labeled steps: markdown explaining the next action, then a focused code cell, then markdown for the next action. The notebook must stay explainable and readable as it runs, not only after it finishes.
- Keep names short and Title Case, with every word capitalized. Do not put "Section" or "Title" in the name.
- Prefer `&` over "And" in headings, for example `Data Loading & Cleaning`, `Model Training`, `Data Visualization`.
- Put a level-one `## Contents` table of contents near the top with clickable GitHub-style anchors to every H2.
- Use markdown cells to define every section. Put narrative in markdown; put mechanics in code.
- Do not use `---` or similar as section breaks. Do not use repeated `=` as a banner. Do not use all-caps titles or all-caps emphasis.

## 45. Voice And Prose

- No emojis.
- In markdown, do not use "we". Imperative voice only, for example "Run the model on the held-out split." not "We ran the model."
- Do not break sentences across lines. One line per paragraph and per bullet so text reflows with the viewer.
- Markdown observations must cite actual results, metrics, or data from the run. No generic filler.
- No em dash. Do not use `--` for punctuation or visual breaks.
- Do not use tab characters in prints.

## 46. Parameters, Seed, And Run Modes

- Place all imports at the top. Each import gets a short `#` comment on the same line naming its role.
- Place all variables and parameters near the top after imports. Everything that can change is a named parameter. No hardcoded numerics buried in later cells.
- No fake data and no invented placeholders. Use real sources and parameterized pipelines.
- Honor a global random seed of `50` across every library that accepts a seed (`random`, NumPy, PyTorch and CUDA, RAPIDS, and any other seeded API in use).
- Provide two run modes: a full run with optimized parameters as the default, and a test run with minimal iterations for fast code checks. Gate with a top-level parameter such as `RUN_MODE = "full"` or `"test"`.
- Keep hyperparameters dynamic and tunable from the top parameter block so experimentation does not require editing mid-notebook cells.
- Sampling and wait knobs live in that same top block: temperature (0.5 or lower by default), token caps, and stall windows. No fixed wall-clock deadline appears anywhere in the notebook.

## 47. Code Cells, Comments, And Functions

- Every code cell must produce visible output so the next step and success or failure are obvious.
- Every code cell starts with at least one brief `#` comment stating what that block does.
- Use `#` comments freely to explain non-obvious code sections. Prefer detail over silence.
- Function docstrings stay short: one sentence describing purpose only.
- No placeholder code. No silent fallbacks that swallow errors. Fail loudly with a clear message.
- Follow standard data science notebook style: inspect, clean if needed, analyze, visualize, then model.

## 48. Visibility: Prints Before, During, And After

This is a data science and research notebook. Nothing may run as a hidden or silent background process. The reader must be able to follow every stage of processing in real time from cell output.

- Use extensive `print` statements for every substantive process throughout the entire notebook. Prefer over-communicating to silence.
- For every process, print in three phases.
  1. **Before:** what is about to run, including intent, inputs, key parameters, and expected outputs or side effects.
  2. **During:** live status while work is in progress, including steps, counts, intermediate metrics, timings, and paths being written. Flush output so progress appears before the cell finishes.
  3. **After:** results of the process, including shapes, counts, metrics, artifact paths, pass or fail, and elapsed time.
- Do not rely on markdown alone for runtime status. Markdown explains; prints report what is happening now.
- No silent transforms, loads, saves, model steps, or long loops. If something is processing, print that it is processing and what stage it is in.
- Prefer markdown for narrative framing of sections; use prints for live process visibility and compact result summaries the reader needs while scrolling cell output.

## 49. Progress, Logging, And Checkpoints

- Use a single progress bar for multi-step work such as epochs, training loops, loads, and long transforms. Show elapsed time, step count (for example `3/10 epochs`), and live metrics such as accuracy, validation error, or best score. Pair the bar with prints so status is readable in the cell stream as well as the bar widget.
- Continuously track compute: CPU, GPU compute, GPU memory, RAM, disk, and network. Persist samples so a final end-to-end compute plot can be drawn.
- Save progress to disk, log extensively, and write images and other outputs to disk as the notebook runs. Print when a save or checkpoint starts and when it completes, including the path.
- Build checkpoints throughout so a pause and restart resumes without redoing finished phases. Resume is the default when a valid checkpoint exists. Print whether the run is resuming from a checkpoint or starting fresh.
- Bound a long wait on a stall window (no new step, log line, or byte written for that long), never on a guessed total duration. Work that is still emitting progress is never cancelled for having taken a while, and nothing is cancelled before a liveness probe prints what it found.

## 50. Model And Agent Calls

Inference runs locally, so tokens cost time rather than money. Spend them. A call that took longer and carried the full context beats a trimmed call that returned sooner.

- Route every model, vision, embedding, and agent call through the project's ledgering client. A bare SDK call or raw HTTP post inside a cell is a defect.
- Write one ledger record per call into the run directory: endpoint, resolved model, every request parameter that shaped the result, the prompt verbatim, and the raw response body verbatim, including reasoning channels, tool calls, refusals, and vendor fields. The notebook displays a bounded summary and the ledger path; the bytes live on disk.
- Print one line per call carrying model, resolved temperature, prompt tokens, completion tokens, the allowed cap, the fraction of the output budget used, the headroom left, the finish reason, and elapsed seconds. A finish reason of `length` is a named, loud condition, never a complete answer.
- Default temperature to 0.5 or below to reduce invention. Raise it only when the model card recommends otherwise, and name that card in markdown.
- Size context and output to what the model actually supports. When the work does not fit, split it into several full-context calls and compose the results. Never trim a prompt, lower a cap, or drop a retrieval step to make one call fit.
- Catch the endpoint's error, ledger it with the error body it returned, and re-raise. A cell that turns a failed call into an empty string, a zero metric, or a skipped row is a defect.
- Plot token usage across the run: prompt and completion tokens per call, the fraction of the output budget consumed, and the count of calls that hit the cap. That plot is the evidence for tuning the budget.
- Prompts pass context, not scripts. Supply the goal, the constraints, the data, and the tools, then let the model choose its own words. Constrain schema, fields, units, and citations; never dictate an exact sentence.

## 51. Visualization And Data Display

- Visualize extensively: raw data, transforms, training curves, inference, and improvements. Prefer many plots over sparse tables of prose.
- Leverage Matplotlib and NVIDIA-oriented visualization stacks where applicable. Favor impressive graphics, including 3D plots and advanced views, when they clarify the data.
- Do not hand-build tables. Use dataframes and notebook display helpers for tabular output.
- At the end, plot compute used per section or phase on one chart with CPU, GPU compute, GPU memory, RAM, disk, and network together.

## 52. GPU And NVIDIA Stack

- Optimize for NVIDIA GPUs and libraries. Prefer cuDF over pandas, cuML over CPU-only equivalents, and cuDNN or CUDA-aware paths when applicable. Call out the NVIDIA component in comments or markdown when it is actually used.
- Assert device visibility and report detected against expected before any GPU work.
- Print and save the card's ECC state (mode, volatile corrected and uncorrected counts, remap pending and failure) in the device-assert cell and again in the final summary cell. A notebook whose uncorrected count rose during the run is not a proof run until the affected phases are re-run from a clean checkpoint.
- GPU access comes from the scheduler, never from the login session. The team card is one shared GPU published as slices; a slice is one thirty-second of it, requested with `--gres=shard:N` and typed by the scheduler onto the team card. Notebooks run on the shared team card. The admin GPU is open to members only for a whole-card run of more than 24 hours on `batch` or `long`; run that work as an `sbatch` job, never as an open notebook (`/data/shared/docs/slurm_policy.md` section 25). The service cards are refused at submission. `jwst-gpu-budget` (on PATH) reads the grant from the job and reports the memory it buys. Run the notebook inside a scheduled allocation, size the request to the phase, and release the allocation when a phase no longer needs it. A notebook that tries to reach a GPU from an unscheduled session sees what looks like a missing driver; the driver is fine and the session simply has no access.
- Before any cell expected to hold the GPU for longer than `GPU_PREFLIGHT_LONG_RUN_S`, a probe cell runs the same code path on a bounded slice, displays the sizing record and the verdict, and only then does the long cell run. `jwst-gpu-preflight probe`, `record`, and `verdict` are the helpers; the record is cited in the final summary cell beside the compute plot.

## 53. Environment

- Target Python 3.11.
- Ship a `requirements.txt` next to the notebook, or in the notebook's project folder, listing every required library with pins, and install from it before the main run.
- Track wall-clock for the whole notebook: record the start time near the top and print completed elapsed time at the bottom.

## 54. Final Cell Expectations

- Summarize key metrics with real numbers from the run, using markdown plus compact prints or dataframe displays as needed.
- Show the final multi-series compute-usage plot across phases.
- Confirm checkpoint paths and primary output artifact paths so a restart point is obvious.

## 55. Document And Export Theme

The shared converter exports documents in the project dark theme with NVIDIA green accents. The background colour is not a requirement: a light or white PDF, including a notebook proof set exported by `nbconvert`, is acceptable and is never a review finding.

## 56. Palette

The shared converter uses these values.

- **Page and body background:** `#121212`
- **Body text:** `#e8e8e8`
- **Heading text:** `#f0f0f0` to `#f2f2f2`
- **Accent for rules, borders, bullets, links, and code:** `#76b900`
- **Secondary borders and dividers:** `#3a3a3a`
- **Code and table panels:** `#1a1a1a` to `#1f2a14`

Mermaid, DOT, and other diagram images rendered for the shared converter use the same palette; a diagram made elsewhere may keep a light background.

## 57. Markdown Source Conventions

Markdown source stays plain markdown. The theme applies at export time only; never bake colors into committed markdown.

- One line per paragraph and per bullet. Never hard-wrap prose; text must reflow with the viewer width.
- Headings in Title Case, short and formal. No meta commentary, dates, or parenthetical asides in headings.
- No `---` horizontal rules as section separators.
- A `## Contents` level-one table of contents after the header block, linking every H2 with GitHub-style anchors, for example `#1-mission-brief`.
- A bold lead-in word or phrase on bullets, for example `- **Window:** ...`, and bold IDs in checklists, for example `- [ ] **X-01** ...`.
- Tables only when narrow, meaning two or three columns of short values. Anything wider becomes bullets with bold lead-ins.
- Checklists are `- [ ]` task lists.

## 58. Figures And Artifact Sidecars

Every committed figure, diagram, or render ships a sidecar JSON recording the numbers or settings it shows, and prose cites the sidecar rather than the image. The shared diagram tree already follows this shape: `assets/_workstation/diagrams/architecture_device_map.png` sits next to `architecture_device_map.sidecar.json`.

Every image in a member-facing document is visually reviewed before it ships. Allowed: pure renders, generated graphics, and clean application-window captures. Not allowed: anything showing a personal desktop, taskbar, editor, or internal text; near-duplicate captures of the same thing; and decorative images that nothing references.

## 59. PDF Export

Member-facing PDFs are generated by the administrator through a single shared converter and stylesheet so every document comes out identical. Do not build a one-off pipeline, fork the stylesheet, or hand-assemble a PDF. Request the export rather than inventing a second path.

The standard the converter enforces, for reference when authoring source: page numbers bottom-right on every page; natural section flow with each heading kept beside its first content block; explicit page breaks only at a few major transitions; GitHub-style header ids so table-of-contents anchors stay clickable inside the PDF; the document's own H1 as the title with no separate rendered title block; `breezedark` code highlighting; styled task-list checkboxes; and mermaid pre-rendered against the dark palette above.

## 60. Agent Work Log Standard

Every agent session, on every tool and for every user and team, writes exactly one work log in the same format to the same place. This is mandatory, not a suggestion. The point is that a reader can reconstruct what any agent did, for whom, with what evidence, without knowing which tool produced it.

## 61. Where The Log Goes

Write to the log directory for the scope the work touched.

- Work inside a team tree: `/data/groups/<team>/agent_logs/`, where `<team>` is `autonomous`, `benchmark`, or `digital_twin`.
- Whole-project or cross-team work: `/data/shared/agent_logs/`.
- Work that spans two teams: write one log in each team's directory rather than picking a favorite.

These directories are group-writable and setgid, so a log lands owned by the invoking user with the scope's group. Everything else in the standard tree is read-only on purpose: never attempt to modify the instruction files themselves, and never write a log anywhere other than these directories.

## 62. Open And Close Through The Helper

Do not hand-write the file, and above all do not hand-type a timestamp. `jwst-agent-log` is on your `PATH` and computes every stamp from the system clock, so the zone and the format cannot drift.

```
jwst-agent-log open <tool> <slug> [--scope <team>] [--model <model>] [--goal <text>]
jwst-agent-log close <log path>
jwst-agent-log now
```

`open` resolves the scope directory, names the file, writes the header with `Started` filled and `Ended` and `Elapsed` empty, seeds all seven sections, and prints the path. Edit that file as work proceeds. `close` fills `Ended` and `Elapsed`, computes the sha256 over the finished file, and appends the index row. A stamp you typed yourself is wrong even when it looks right: the clock a model is told is not always the clock the box keeps.

## 63. Log Filename

`YYYY-MM-DDTHHMMSS-ZZZZ__<user>__<tool>__<slug>.md`

- The timestamp is the session start in Pacific time, basic ISO-8601 with no punctuation in the time part and a numeric UTC offset, for example `2026-08-17T144200-0700`. The offset is numeric rather than `PDT` or `PST` because it disambiguates the hour that occurs twice at the autumn boundary and because `-0700` and `-0800` sort correctly across it.
- Pacific is the project zone on every human-facing surface, so a name never needs converting to be read. Never write `Z` on a Pacific stamp; the name would be a lie.
- `<user>` is the invoking account name, taken from the environment at runtime, never typed from memory and never passed as an argument.
- `<tool>` is the agent tool, lowercase and hyphenated, for example `claude-code`, `codex`, `antigravity`, `gemini-cli`, `copilot`, `cursor`.
- `<slug>` is three to six lowercase hyphen-separated words naming the task, for example `replicator-seed-audit`.

The zone is the `AS_LOG_TZ` knob, default `America/Los_Angeles`. Change it there, never in a log.

## 64. Required Header

The helper writes this block; keep filling the parts it cannot know. Every field comes from a runtime value, never from memory. `Ended` and `Elapsed` stay empty until close.

```
- **User:** <account>
- **Tool:** <tool> / <model>
- **Scope:** <team or whole-project> / <path worked in>
- **Started:** <Pacific ISO-8601, basic time, numeric offset>
- **Ended:** <Pacific ISO-8601, basic time, numeric offset>
- **Elapsed:** <duration>
```

When the session mutates a repository, add the backward-compatible context lines the `jwst-agent-context` preflight resolves, after `Elapsed` and before the first section: `Repository`, `Branch`, `Commit`, `Study`, `Experiment`, `Attempt`, and `GitTemu Request`. Missing context is written as `none`, never guessed.

## 65. Required Sections

All seven, in this order, every time. A section with nothing to report says "None" rather than being omitted.

1. **Goal.** What was asked, in one or two sentences, plus the team "done" criterion or plan milestone it ties to. If it ties to neither, say so and explain why the work happened anyway.
2. **Files Changed.** One bullet per path, with a short phrase on what changed. Include files created and deleted.
3. **Commands Run.** The commands that mattered, verbatim, including submissions and verification runs. Not every shell invocation; the ones a reader would need to reproduce the result.
4. **Evidence Paths.** Where the proof lives: job directories, log and metrics paths, parquet or CSV artifacts, render sidecars, checkpoints, manifests. Every number quoted anywhere in the log has a path in this section. A number without a path is not citable.
5. **Decisions.** Any choice that closed off an alternative, one line each, with the reason. Scope, pin, venue, milestone, component, and access-model changes also get an entry in `decisions.md`, per the next section.
6. **Gates Touched.** Which hard gates the work touched and their outcome, or "None". If a gate was touched, state whether it was re-run and what it returned.
7. **Result.** What is true now that was not before, whether the task finished or stopped partway, and the next concrete step if unfinished. State failures plainly; a log that hides a failure is worse than no log.

## 66. Session Index

`jwst-agent-log close` appends one row per session to `index.csv` in the same directory, after the log file is final. Columns, in order:

`started_pacific,ended_pacific,user,tool,scope,log_path,sha256`

Both stamps carry the same Pacific basic-ISO format as the filename, and `log_path` is absolute so a row means the same thing from any working directory. `sha256` is computed over the finished file, after the last edit, so it describes what a reader will actually open. Rows are appended under a lock and never rewritten: a superseded log gets a new row, not an edited one.

The live log and index are an operational record. A GitTemu request accepts only a closed, indexed log whose sha256 still verifies; the intake copies it into custodian-owned request evidence and writes an audit receipt binding the authenticated user, log digest, request, and commit. Agents may create or update draft requests and read their state, but cannot approve, merge, change access policy, or publish.

## 67. Decision Log

Alongside the session log, append a one-line dated entry to the scope's `decisions.md` whenever scope, target, venue, milestone, component, dependency pin, or access model changes, and whenever wall-clock is lost to an undetected failure.

Append through the helper, never by hand:

```
jwst-agent-log decision "decision; one-sentence rationale" --scope <team>
jwst-agent-log decision "decision; one-sentence rationale" --file <clone>/<team>/decisions.md
```

- **Format:** the helper appends `- YYYY-MM-DD D-<user>-<NNN> decision; rationale` at the bottom, with the Pacific date, the invoking account's name, and the next number in that account's own sequence in that file. One line, no wrapping.
- **Why the username:** each account numbers only its own entries, so two people can never mint the same ID, and the helper reads the file and appends under a lock, so two sessions of one account cannot either. A hand-typed ID is wrong even when it looks right.
- **Where:** `--scope` writes the live log at the group root; a team whose log lives in its repository passes `--file` with the path in its clone and commits the line with the change it records.
- **Citing:** cite a decision by its full ID. Numeric IDs already in a log (`D-001` onward) are frozen history: never renumber, reuse, or extend that sequence.

The session log carries the detail; `decisions.md` carries the durable record that survives log archaeology. On any conflict between a decision entry and the Mission Brief, the Mission Brief wins.

## 68. When To Write

Write the log for any session that changes a file, submits a job, or produces an artifact. A purely read-only question-and-answer session does not need one. Run `jwst-agent-log open` early, with the Goal filled in, then update the file as work proceeds, so a session that dies partway still leaves evidence. Do not save the whole log for the final turn, and do not defer `close` past the end of the session: an unclosed log is a session with no elapsed time and no index row.

## 69. Shared Assets

`/data/shared/assets` is the published copy every group trains, evaluates, renders and generates data from. Its layout is fixed so the current version of every handoff is one path away, and every version in it can be regenerated by any member from a clean clone. `jwst-asset-publish` enforces the layout and the reproducibility gate when a version is published, and `jwst-asset-publish check` lints the whole tree. The member-facing copy of these rules is `/data/shared/assets/README.md`.

## 70. Asset Layout

- **One folder per deliverable:** `/data/shared/assets/<group>/<deliverable>/`, named once for what it is and never with a version, revision, date or test marker in the name. Each handoff publishes into its own deliverable folder; a new revision of the same handoff is a new version inside that folder, never a new folder beside it.
- **Versions inside:** `<deliverable>/versions/<version>/`, root-owned and read-only, with `PUBLICATION.json` and `PUBLICATION_MANIFEST.csv`. A version never moves and is never edited; a correction is a new version id.
- **One current pointer:** `<deliverable>/current` points at exactly one version.
- **Candidates:** tests, dry runs, review and pre-release builds are published with `--candidate` into `<deliverable>/candidates/<version>/`. A candidate never becomes current by itself and is never cited.
- **Nothing else at the top:** the group folders, the generated `CURRENT.csv`, `INDEX.csv`, `LEGACY_PATHS.csv` and `README.md`, `_workstation/` for the workstation's own launchers, icons, screenshots, diagrams and converter, `_quarantine/` for unrecorded files held for their owner, and the legacy entries listed in `LEGACY_PATHS.csv`. Zips, copies, scratch outputs and files without a publication record do not belong in the tree.

## 71. Consuming Assets

- **Build on current:** new training, datasets, evaluations and renders start from `<deliverable>/current/`, found through `CURRENT.csv` or `jwst-asset-publish current <deliverable>`. A retired version exists only to reproduce an old run; new work never starts on one. Before wiring or recommending an asset path, confirm it is the current version.
- **Pin in run records:** record the resolved `<deliverable>/versions/<version>/` path and its `manifest_sha256`, never the `current` pointer.
- **Never cite** a candidate, a legacy alias, `_workstation/` or `_quarantine/` from code, configs or published files. When touching code that still cites a legacy alias, replace it with the pinned version path.

## 72. Publishing Assets

- **Request:** `jwst-asset-publish request --group <group> --deliverable <name> --version <id> --source <dir> --note "<what it is, what it supersedes, the task card>"`, from the group tree or the member's own scratch. Pre-check with `jwst-asset-publish scan <dir>`.
- **Approval is the administrator's:** `sudo jwst-asset-publish approve <request_id>` re-hashes the source, re-runs the gate, verifies the commit on canonical `main`, lands the version, moves `current` and regenerates the indexes. Agents never approve, and never copy, move, link, zip or edit anything under `/data/shared/assets` directly.
- **Retirement:** publishing a new version retires the previous one; `sudo jwst-asset-publish retire <group>/<deliverable>@<version> --withdraw --reason "<why>"` marks a version that must not be used at all. Bytes leave the tree only by an administrator decision recorded in the decision log.

## 73. Asset Reproducibility Gate

- **`REPRODUCE.json`:** at the source root, schema `jwst-asset-reproduce-v1`, naming the `repository`, the full 40-character `commit` reachable from canonical `main`, the `entry_point` a member runs from a clean clone, the `environment` (conda lock or container tag), every outside `input` with its sha256, and the `run_record` (`slurm:<job>`, `git:<commit>` for content copied verbatim from a commit, or the sealed record under `/data/groups/<team>/records/`).
- **No private paths:** no published file names `/data/scratch/<account>`, `/data/scratch2/<account>` or `/home/<account>`, whether as a USD sublayer, reference, payload or texture, a config value, or a receipt. Receipts cite the sealed record, not the working run. A captured tool log that records where a run executed is declared with `--provenance-log` and listed in the publication record.
- **Self-contained composition:** every USD dependency resolves inside its own version by a relative path that stays inside the version, to another deliverable's pinned `versions/<version>/` path, or to `/data/shared/raw`; never through `current/`, a candidate or a legacy alias. Every input lives under `/data/shared/assets`, `/data/shared/raw`, `/data/shared/datasets` or `/data/shared/checkpoints`.
- **No symlinks** inside a version.
- **Fix refusals at the source:** a refused publication is corrected by changing the generating code and re-running it, never by editing the outputs or declaring content a provenance log to pass the gate.

## 74. Legacy Asset Paths

The flat per-revision names used before 2026-09-27 are mapped to their new locations in `LEGACY_PATHS.csv`. A read-only alias remains only where a current publication or a team's canonical `main` still resolves the old path, each with a review date, and it is removed once nothing current depends on it. Code, configs and documents move to pinned version paths, not to the aliases.
