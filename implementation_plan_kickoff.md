# Physical AI for Autonomous Spacecraft Simulation and Inspection

**Kickoff Implementation Plan. July 25 to December 19, 2026.**

> **Our Motto:** "We understand AI and we understand that we are smarter than AI. We won't let AI limit the quality of our work, rather, we leverage AI to help us go further, faster."

> **Our Main Goal:** "Our ultimate goal is to build a fully reproducible benchmark to allow the Space industry to benefit from and use for their space missions; helping them advance their space exploration through Physical AI simulations."

> **Our Research Goal:** To produce findings strong enough for a top-tier peer-reviewed publication. Primary venues are the NeurIPS Datasets and Benchmarks track (if the dataset and benchmark are the strongest asset), ICRA or IROS (if the closed-loop autonomy evaluation is the strongest asset), with KDD and the IEEE Aerospace Conference as alternates. The venue decision follows the evidence, not the calendar.

> **Our Corporate Goal:** To present this program at NVIDIA GTC 2027 in San Jose as a sponsor showcase (live demonstration and mission film), and to brief NASA and commercial operators such as SpaceX and Blue Origin on adopting the benchmark as a rehearsal and evaluation environment for their own inspection missions.

> **Our AI Goal (stretch):** To make our AI assistants true space-domain experts, and in doing so build **SpaceNemotron**, the first open space-autonomy foundation adapter. No public model today is trained end to end on orbital mechanics, relative motion, rendezvous and proximity operations, free-flying 6-DoF control, docking, and spacecraft inspection; we will create it by multi-teacher, solver-verified distillation on this program's own simulators, physics tools, and published datasets. The AI stack remains a tool that assists us (it is not one of the three team deliverables, and it never blocks any team); the potentially publishable stretch contribution is the verified space-autonomy corpus, benchmark, and teacher architecture behind that adapter.

**Kickoff meeting:** Saturday, July 25, 2026, 8:00 am PT (all hands; this document is the agenda). 
**Content-complete:** Tuesday, December 8, 2026. 
**Final release:** Saturday, December 19, 2026. 
**Audience:** every user of Group 1 (Digital Twin), Group 2 (Benchmark), Group 3 (Autonomous), and program leadership.

This plan is the "what, who, when, and how good" layer. The student workstation guide (`student_README.md`) is the "how to run things" layer, and `/data/shared/stretch_goal.md` is the ambition ceiling. Read all three. Group workstreams live under `/data/groups/<team>`. Shared applications and files live under `/data/shared`.

## Contents

- [Know Before You Read: Access and Readiness Checklist](#know-before-you-read-access-and-readiness-checklist)
- [1. Mission Brief](#1-mission-brief)
- [2. Team Organization and Roles](#2-team-organization-and-roles)
- [3. Research Operating Model](#3-research-operating-model)
- [4. Starting Point](#4-starting-point)
- [5. Timeline and Milestones](#5-timeline-and-milestones)
- [6. Group 1 Work Plan: Digital Twin and Asset Benchmark](#6-group-1-work-plan-digital-twin-and-asset-benchmark)
- [7. Group 2 Work Plan: Synthetic Data and Perception Benchmark](#7-group-2-work-plan-synthetic-data-and-perception-benchmark)
- [8. Group 3 Work Plan: Autonomous Inspection and R2P Evaluation](#8-group-3-work-plan-autonomous-inspection-and-r2p-evaluation)
- [9. Cross-Team Integration](#9-cross-team-integration)
- [10. Compute and Storage Plan](#10-compute-and-storage-plan)
- [11. Master Checklist](#11-master-checklist)
- [12. Change Management and Risk Register](#12-change-management-and-risk-register)
- [13. Appendix: Model Benchmark Results](#13-appendix-model-benchmark-results)
- [14. Addendum: Custom Space LLM Program Findings](#14-addendum-custom-space-llm-program-findings)

## Know Before You Read: Access and Readiness Checklist

Before the work in this plan can start, every user should be able to reach and drive the workstation end to end. Work through this checklist in order; every command is copy/paste ready. Individual completion is operational guidance, not an acceptance gate. **X-02**, due August 7, is satisfied when an authorized member of each team completes a Slurm GPU run with complete local run evidence; Arthur Perotti's runs count for Group 1 because he is its named delivery owner and member. MLflow is optional observability and no private administrator credential is required. If any step fails, run `jwst-gui doctor`, capture the exact output, and contact Arthur Perotti; do not work around a control. The full explanations live in the student workstation guide (`student_README.md`, sections 2, 3, 6, 7, 8, 9, and 16).

Replace `<your-key>`, `<username>`, and `<team>` with your own values. Teams are `digital_twin`, `benchmark`, and `autonomous`.

- [ ] **1. SSH into the workstation.** One time: install Tailscale on your laptop, sign in with the account the admin invited, and put your private key in `~/.ssh/`. Then connect; expected result is a shell prompt on `jwst-ws`.

```bash
# macOS / Linux
ssh -i ~/.ssh/<your-key> <username>@jwst-ws
# Windows (PowerShell)
ssh -i $env:USERPROFILE\.ssh\<your-key> <username>@jwst-ws
```

If `jwst-ws` does not resolve, Tailscale is off or your login is not in the access list yet.

- [ ] **2. Set your Linux password (first login only).** This password is your JupyterHub browser login; SSH stays key-only.

```bash
passwd
```

- [ ] **3. Confirm your account and team group.** Expected: your username plus the groups `jwst` and `jwst-<team>`.

```bash
id
```

- [ ] **4. Confirm your home shortcuts.** Expected: symlinks `team`, `teams`, `data`, `shared`, `scratch` pointing into `/data`.

```bash
ls -la ~
```

- [ ] **5. Read the shared raw data (read-only).** Expected: the manifest header plus the eight corpus folders from section 4.

```bash
head -3 /data/shared/raw/manifest.csv
ls ~/data
```

- [ ] **6. Write to your team workspace and scratch.** Expected: both echo lines print with no permission errors.

```bash
touch ~/team/.access_check_$USER && rm ~/team/.access_check_$USER && echo "team write OK"
mkdir -p /data/scratch/$USER && touch /data/scratch/$USER/.access_check && echo "scratch write OK"
```

- [ ] **7. Copy files into your environment.** Expected: the two ephemeris CSVs (about 2 MB total) land in your scratch sandbox.

```bash
mkdir -p /data/scratch/$USER/sandbox
cp /data/shared/raw/jwst_ephemeris/*.csv /data/scratch/$USER/sandbox/ && ls -la /data/scratch/$USER/sandbox
```

- [ ] **8. Check GPU status.** Expected: both RTX PRO 6000 GPUs listed with their current load and an interpretation line per GPU.

```bash
jwst-gpucheck
nvidia-smi -L
```

- [ ] **9. See the Slurm queue and partitions.** Expected: partitions `interactive` (8 h), `batch` (3 d, default), and `long` (28 d), plus your (empty) job list, then the slices free in your group's pool right now. The shared Max-Q is published as 32 slices of about 2.9 GB each, with a guaranteed floor of 4 per person and job (2 on `interactive`) and an elastic burst to 16 on short jobs when the card is quiet; the full rules are in `slurm_policy.md`, as cited from the student README.

```bash
sinfo
squeue -u $USER
jwst-submit --status
```

- [ ] **10. Run your first GPU job through Slurm.** Expected: your allocated device, one GPU name line, and the VRAM budget your slices entitle you to (a submit-time line appears only when the scheduler changed your request, for example converting a `--gres=gpu:1` script to slices). Ask for slices with `--gres=shard:N`, exactly where you used to write `--gres=gpu:1`; the scheduler types it onto the shared team card for you.

```bash
srun -p interactive --gres=shard:2 bash -c 'echo CUDA_VISIBLE_DEVICES=$CUDA_VISIBLE_DEVICES; nvidia-smi -L; jwst-gpu-budget'
```

- [ ] **11. Verify PyTorch sees the GPU from a shared env.** Expected: a torch version, `True`, and the device name.

```bash
srun -p interactive --gres=shard:2 bash -c 'source /data/shared/env/miniforge3/etc/profile.d/conda.sh && conda activate jwst-base && python -c "import torch; print(torch.__version__, torch.cuda.is_available(), torch.cuda.get_device_name(0))"'
```

- [ ] **12. Submit a batch job that survives disconnect.** Expected: `Submitted batch job <id>`, then a `slurm-<id>.out` file in your current directory containing the GPU line.

```bash
sbatch -p interactive --gres=shard:1 --wrap 'nvidia-smi -L'
squeue -u $USER
cat slurm-*.out
```

- [ ] **13. Log in to JupyterHub.** In your browser open `http://jwst-ws:8000`, sign in with your username and the password from step 2, start the CPU profile, and open New > Terminal; run `squeue -u $USER` there. Expected: a running notebook server and a working browser terminal. GPU profiles are sized in slices, and the small ones normally start immediately.

- [ ] **14. Optional: reach MLflow.** In your browser open `http://jwst-ws:5000`. MLflow requires your own workstation username and current login password. It is an optional observability mirror, not an acceptance authority. On the box, the health endpoint stays open and expected output is `OK`:

```bash
curl -sf http://jwst-ws:5000/health && echo " <- MLflow OK"
```

- [ ] **15. Optional: log an MLflow run.** Use only your own current workstation credential, entered without echoing. Never source or share a private administrator credential. Failure or absence of this optional mirror does not invalidate a Slurm run whose local run directory, manifests, metrics, logs, and terminal scheduler state are complete.

```bash
source /data/shared/env/miniforge3/etc/profile.d/conda.sh && conda activate jwst-base
export MLFLOW_TRACKING_USERNAME="$USER"                       # your workstation username
read -rs -p "MLflow (your login) password: " MLFLOW_TRACKING_PASSWORD; export MLFLOW_TRACKING_PASSWORD; echo
python - <<'EOF'
import getpass, grp, os, mlflow
team = next(g.gr_name.removeprefix("jwst-") for g in map(grp.getgrgid, os.getgroups()) if g.gr_name.startswith("jwst-"))
mlflow.set_tracking_uri("http://jwst-ws:5000")
mlflow.set_experiment(f"{team}/X-02")
with mlflow.start_run(run_name=getpass.getuser()):
    mlflow.log_param("user", getpass.getuser())
    mlflow.log_metric("ready", 1.0)
print("MLflow run logged")
EOF
```

- [ ] **16. Sign in to Git Temu.** Git Temu is the project's own source forge, running on the workstation itself (student README section 17). There is no GitHub, no GitLab, and no password: the Linux account you are logged in as is your identity. Expected from `git-temu`: `Signed in as <your name>` and a one-time link printed twice, by the workstation's full tailnet name and by numeric address; a desktop or an IDE remote terminal opens it on your laptop and signs you in, and over plain SSH you paste either link into the browser on your laptop. Expected from `git-temu login`: a repository token minted for your account and the git credential helper set - this is what lets `git push` and `git pull` work.

```bash
git-temu           # one-time browser sign-in link for the forge site
git-temu login     # mint your repository token for git push/pull
```

- [ ] **17. Set your git identity and clone your fork.** Expected: your personal fork is created on first use, a clone lands at `~/jwst_inspect` with the canonical remote added, and the big data files stay LFS pointers (the real bytes are already at `/data/shared/raw`).

```bash
git config --global user.name "Your Name"
git config --global user.email "you@example.com"
git-temu clone
```

- [ ] **18. Prove you can push.** Expected: the branch appears on your fork and is then cleaned up. Never push to `main`; you work on `<username>/<topic>` branches cut from `canonical/main`, and changes land in the canonical monorepo through a reviewed pull request (`git-temu pr`).

```bash
cd ~/jwst_inspect
git fetch canonical
git checkout -b $USER/access-check canonical/main
git commit --allow-empty -m "Access check"
git push -u origin $USER/access-check
git push origin --delete $USER/access-check
git checkout main && git branch -D $USER/access-check
```

- [ ] **19. Preflight the streamed GUI.** Expected: one PASS line per dependency (Slurm, container images, assets, Isaac Lab env, Tailscale, scratch, remote desktop, GPU availability, your port slot) and exit code 0.

```bash
jwst-gui doctor
```

- [ ] **20. Stream the Omniverse GUI over WebRTC and load a stage.** This is the standard way members see and drive Isaac Sim and USD Composer; nothing installs on a laptop except the viewer client. Since 2026-09-11 each team owns an always-warm seat with the JWST stage preloaded: `jwst-gui isaac` connects you in seconds when your team's seat is free (`jwst-gui status` shows holders and queues; `jwst-gui release` hands it back; `JWST_GUI_COLD=1` forces a classic cold session). Warm seats also expose an MCP control socket so your IDE or agent can drive and inspect the live session: run `jwst-mcp-setup` once and it wires whichever MCP-capable client you use (Cursor, VS Code, Claude, Gemini, Windsurf, or any other) on the box, or prints the stdio-over-SSH stanza for a laptop IDE; the agent-facing guide is `/data/shared/docs/omniverse_mcp_guide.md` (student README section 9.6).

**Install the client (one time, on your laptop):** Isaac Sim WebRTC Streaming Client 2.0.0, from the official download page (https://docs.isaacsim.omniverse.nvidia.com/latest/installation/download.html) or straight from the box (the student README lists the staged installer names): `isaacsim-webrtc-streaming-client-2.0.0-windows-x86_64.exe`, `-macos-aarch64.dmg` (Apple silicon), `-macos-x86_64.dmg` (Intel), `-linux-x86_64.deb`.

**Launch on the workstation** (leave the terminal running; the launcher requests a GPU through Slurm, prints the Server IP and the Signal and Stream ports, then prints `READY` when the app is up):

```bash
jwst-gui isaac        # full Isaac Sim (jwst-gui composer for USD Composer)
# optional: auto-open the NASA model at startup
JWST_OPEN_STAGE=/data/shared/assets/nasa-jwst-model-a.usdc jwst-gui isaac
```

**Connect from your laptop.** Open the client. A blank or black window at this point is expected: the client shows nothing until you connect. Click Connect (or fill the connection fields first if they are shown), enter Server = the tailnet IP the launcher printed, Signal port and Stream port = the printed values, then confirm. Always use the IP, never the name `jwst-ws`: the client resolves names with its own built-in resolver, which does not see Tailscale names (on Windows especially), so the name connects to nothing and the window stays black even though `ssh jwst-ws` works. Wait for the launcher's `READY` line before connecting.

**Load a file into Omniverse.** In the streamed UI: File > Open, then browse to `/data/shared/assets/nasa-jwst-model-a.usdc` (the linked NASA model) or `/data/shared/raw/jwst_geometry/`. Large first loads freeze the stream briefly while shaders compile; the terminal keeps logging, so wait, then reconnect or View > Reload in the client if the viewer dropped. Expected: the NASA JWST model in a live RTX viewport you can orbit.

**When done:** File > Exit in the app ends the session and frees the GPU. One client per session; concurrent streamed sessions are bounded by the GPUs.

- [ ] **21. Optional: full remote desktop (xrdp).** The workstation runs an xrdp remote desktop: your own GNOME session on the box, with the desktop launchers, terminals, and the WebRTC viewer together in one window, and it is reachable only over Tailscale. Connect with any standard RDP client to `100.99.81.84:3389` (the `jwst-ws` tailnet IP; type the IP if the name does not resolve): Windows has Remote Desktop Connection built in, macOS uses the free Windows App from the App Store, Linux uses Remmina or `xfreerdp`. Log in with your workstation username and your JupyterHub password, accepting the self-signed certificate warning once. Inside the session, run the same `jwst-gui` commands in a terminal and connect the Stream Viewer launcher to `127.0.0.1` with the printed ports. Closing the client only disconnects: your session keeps running and reconnecting drops you exactly where you left off; log out when you are actually done, and sessions left disconnected for one hour are cleaned up automatically. **Capacity:** up to 24 concurrent desktops (every member fits with margin), and each account is capped at 8 CPU threads and 16 GB RAM outside Slurm, so one runaway desktop cannot stall the box. The desktop itself renders on CPU; GPU work still goes through Slurm like everywhere else.

- [ ] **22. Know your publish areas.** Run `ls /data/shared/assets /data/shared/datasets /data/shared/checkpoints`. Expected: the three interface areas from section 2 list without permission errors; your group fills one of them.

## 1. Mission Brief

**Research question:** can inspection policies trained in fast rasterized simulation remain reliable when evaluated under RTX path-traced rendering, specular spacecraft materials, sensor noise, latency, and standoff safety constraints?

**Scope note on the target.** The James Webb Space Telescope is our object of study, not the boundary of the work. Every interface in this program (the OpenUSD scene contract, the synthetic data schema, the policy evaluation harness) is designed to be target-agnostic: substitute any spacecraft model into the scene contract and the same pipeline produces labeled data, trained policies, and a rendering-fidelity evaluation for that vehicle. We study JWST because it is the hardest visual case available (a 6.5 m segmented gold mirror, a five-layer specular sunshield, thin trusses, extreme lighting contrast), so a benchmark that holds up on JWST transfers with headroom to simpler targets. For continuity, repository and folder names keep the historical `jwst_inspect` identifier; the program name in all prose, reports, and publications is the full title above.

We ship three standalone packages plus one converged final package:

1. **Group 1, Digital Twin and Asset Benchmark:** the reusable spacecraft OpenUSD scene (target, inspector microsat, materials, lighting, semantic labels, safety zones, validation renders, manifest).
2. **Group 2, Synthetic Data and Perception Benchmark:** the Replicator pipeline, labeled synthetic dataset, data card, splits, and perception baselines.
3. **Group 3, Autonomous Inspection and R2P Evaluation:** the Isaac Sim/Lab environment, scripted and learned policies, and the paired rasterized-to-path-traced (R2P) evaluation with a failure taxonomy.
4. **Final package (all groups):** reproducible benchmark release, conference-style paper, slides, research video, and optional showcase pieces.

The headline result is a measured R2P reliability gap backed by stored artifacts, not a nice-looking video. Success means an outside operator (NASA, SpaceX, Blue Origin, or a commercial servicer) can load our scene, regenerate our dataset, run our baselines, evaluate their own inspection procedures, and trust the numbers. That is the bar for every task below.

This is a research program, not a checklist exercise. Tasks define inputs, outputs, and acceptance bars; they do not prescribe methods. Findings are expected to change the plan (sections 3 and 12 describe how). Negative results that are measured and explained are results.

## 2. Team Organization and Roles

Eighteen builders across three independent groups, plus program leadership. Every user carries a **primary role** (what they own) and a **secondary role** (what they switch to the moment their primary is blocked or waiting on a run). Nobody waits: if both roles are blocked, you review, test, verify, or write. This published table is the ratified role record; later edits require a delivery-owner decision-log entry.

### Group 1: Digital Twin and Asset Benchmark

Workspace `/data/groups/digital_twin`. Publishes to `/data/shared/assets`.

| User | Primary Role | Secondary Role |
|---|---|---|
| Seema Kavatkar | Delivery owner: plan, backlog, acceptance criteria, release sign-off | Documentation lead (hierarchy and reuse guides); validation render review |
| Swapnil Daingade | OpenUSD automation: texture conversion, scene assembly scripts, repo architecture (Git Temu representative) | Environment and lighting co-build; scene release engineering |
| Sarthak Baral | Validation tooling and packaging: acceptance script, manifests, load tests | Headless render operator (validation and hero renders); reproducibility drills |
| Chenchen Shen | Semantics and inspection zones: label set, corridors, keep-out, survey zones; anomaly variants | Taxonomy alignment with Group 2; scene QA reviewer |
| Michal Maciejewski | Physics and material fidelity: MDL library, scale, frames, mass properties | Orbital and environment module (ephemeris, epoch lighting); inspector v2 |
| Arthur Perotti | NVIDIA stack and compute enablement | Platform unblocking (Slurm, storage, streaming, burst lane); publish-area permissions |

### Group 2: Synthetic Data and Perception Benchmark

Workspace `/data/groups/benchmark`. Publishes to `/data/shared/datasets`.

| User | Primary Role | Secondary Role |
|---|---|---|
| Crystal Huang | Delivery owner. Data engineering: schema, manifests, seeds, splits, data card, regeneration | MLflow steward for Group 2; storage budget watch |
| Chi Chun Siu | Sensor models and synthetic output validation: depth, exposure, noise, pose checks | Sensor preset handoff to Group 3; Cosmos augmentation experiments |
| Chloe Seo | Perception baselines (from-scratch tier and pretrained tier), splits, metrics | SPEED+ transfer track; error analysis feeding randomization design |
| Yaimara Gonzalez Pineiro | Anomaly classes, labeling, and anomaly detection metrics (precision/recall/F1, false alarms) | Taxonomy alignment with Group 1; FITS background curation |
| Arturo M. Gamboa | Batch generation operations: run matrix, Slurm jobs, checkpoint/resume, throughput (Git Temu representative) | Throughput and coverage dashboards; long-partition scheduling coordination |
| Yi-wei Liu | Robustness metrics, ablations, failure-mode analysis for data and models | Dataset QA reviewer; data quality report writer |

### Group 3: Autonomous Inspection and R2P Evaluation

Workspace `/data/groups/autonomous`. Publishes to `/data/shared/checkpoints`.

| User | Primary Role | Secondary Role |
|---|---|---|
| David W. Trott | Delivery owner. Evaluation science: statistical framing, confidence intervals, failure taxonomy | Paper editor-in-chief (cross-group) |
| Jonathan Cirone | Scripted baseline and safety controller; owner of the credibility gate (Git Temu representative) | Operations constraints module; mid-tier baseline (decision point DP-2) |
| Gwen Sarapata | Learned policies: behavior cloning, visual observation stack (Git Temu representative) | Mission rehearsal demo and rollout media |
| Christian Coffrant | PPO architecture, reward shaping, multi-seed sweep operations | Experiment tracking steward for Group 3; vision-policy throughput studies |
| Justin Wei | R2P evaluation harness: paired runner, metrics export, comparison tables | Path-traced evaluation settings liaison with Group 1; evaluation compute ops |
| Haibin Zhang | Trajectory analytics: coverage, standoff stability, path quality, observation features | Relative dynamics (Clohessy-Wiltshire frames); coverage-vs-fuel Pareto (stretch) |

### Working Rules

- **One lead per task.** The lead owns the result and the evidence; supports build alongside and can take over without a handover meeting.
- **Leads review work they did not write.** Every release artifact gets a reviewer who is not its author.
- **Primary blocked?** Switch to your secondary immediately (job queued, waiting on a long run, waiting on review). Long runs are checkpointed and monitored, not babysat.
- **Delivery owners** (Seema Kavatkar, Crystal Huang, David W. Trott) run their group meetings, own the group checklist, and sign releases.
- **Git Temu representatives** (Swapnil Daingade, Arturo M. Gamboa, Jonathan Cirone, Gwen Sarapata) review member pull requests within a day or two; maintainers merge to canonical `main`, and the publisher then installs the merged generation read-only at the group roots (student README section 17).

### Group Independence and Interfaces

Solid arrows below are hard dependencies (each group depends only on shared raw data and its own work). Dashed arrows are optional pulls of another group's published artifacts, adopted only after they are published. Group 2 starts on its own stub scene; Group 3 starts on its own bounding geometry. No group ever waits on another group's unfinished work.

```mermaid
flowchart TB
  raw["Shared raw data: /data/shared/raw (read-only to all)"]
  g1["Group 1 Digital Twin"]
  g2["Group 2 Benchmark"]
  g3["Group 3 Autonomous"]
  a["/data/shared/assets: scene, labels, materials, renders"]
  d["/data/shared/datasets: schema, datasets, data card, baselines"]
  c["/data/shared/checkpoints: policies, R2P eval, taxonomy"]
  pkg["Final package: benchmark release, paper, video, demo"]
  raw --> g1
  raw --> g2
  raw --> g3
  g1 --> a
  g2 --> d
  g3 --> c
  g2 -. "optional: pull published scene" .-> a
  g3 -. "optional: pull published scene" .-> a
  g3 -. "optional: pull perception features" .-> d
  a --> pkg
  d --> pkg
  c --> pkg
```

## 3. Research Operating Model

This is a data science research program. The plan fixes goals, interfaces, and quality bars; it does not fix outcomes. Each experiment's result decides the next step, and the **Feeds** line on every task says where its findings flow.

### The Experiment Loop

The program moves through five phases, and inside every phase, every substantive task runs the same loop:

```mermaid
flowchart TB
  subgraph phasesFlow ["Program Phases"]
    direction LR
    p1["Phase 1: Kickoff and Foundations"] --> p2["Phase 2: First Versions"]
    p2 --> p3["Phase 3: Fidelity and Iteration"]
    p3 --> p4["Phase 4: Scale"]
    p4 --> p5["Phase 5: Evaluation and Release"]
  end
  subgraph expLoop ["The Experiment Loop (inside every task, in every phase)"]
    direction TB
    hyp["1. Hypothesis, written before the run"] --> des["2. Design: knobs, seed, deciding metric"]
    des --> run["3. Run: Slurm + local ledger, checkpointed"]
    run --> meas["4. Measure against the acceptance bar"]
    meas --> dec{"5. Decide"}
    dec -->|"bar met: advance"| rec["6. Record: decision log + run id"]
    dec -->|"iterate: adjust knobs, data, duration"| des
    dec -->|"pivot: new approach"| hyp
    dec -->|"three failed iterations: team review"| rev["Re-scope or re-baseline, logged"]
    rec --> nxt["Next task or handoff"]
    rev --> hyp
  end
  phasesFlow --> expLoop
```

1. **Hypothesis:** one sentence, written down before the run (what you expect and why it matters to the benchmark).
2. **Design:** knobs, seed, dataset/scene version, and the metric that will decide. All parameters come from env/config, never hardcoded.
3. **Run:** through Slurm with a complete local run ledger and checkpointing if longer than an hour; mirror to MLflow when authenticated.
4. **Measure:** compare against the task's acceptance bar. Every number comes from a stored artifact (parquet/CSV cell, checkpoint metric, render sidecar).
5. **Decide:** advance (bar met), iterate (change parameters, more data, longer training, better method), or pivot (the approach is wrong; propose an alternative).
6. **Record:** one line in the team decision log (`/data/groups/<team>/jwst_inspect/<team>/decisions.md`, created in week 1) with the run id and the decision.

**Three failed iterations** on the same hypothesis trigger a team review at the next group meeting: re-scope, re-baseline, or escalate. That is a feature, not a failure; it is how we avoid sunk-cost weeks.

### Acceptance Bars

- **Every task carries a bar,** quantitative where possible, qualitative with named reviewers otherwise. Work does not advance past a bar that is not met; we iterate or formally re-baseline instead. No shortcuts, and no shrinking inputs or outputs to force a pass.
- **Numeric bars are proposed defaults,** ratified by the published bar policy and delivery-owner decision record (section 5). In code they live as env knobs with these defaults, so a bar can be raised without editing source.
- **Changing a bar afterward** requires a decision-log entry by the delivery owner and a mention at the weekly all-hands. Bars move up freely; moving a bar down requires the Program Director.

### Meetings and Cadence

- **Weekly all-hands:** every Saturday, 8:00 am PT, all three groups plus leadership. Standing agenda: last week's experiment results against bars, decisions and pivots, handoff announcements, the GPU and storage schedule for the coming week, and blockers. The kickoff on July 25 is the first all-hands.
- **Milestone reviews:** held at the all-hands that follows each milestone date (section 5); exit criteria are walked through against artifacts and the checklist is updated live.
- **Group meetings:** each group sets its own day and time at kickoff (TBD by each group); the delivery owner runs them.
- **Handoff announcements:** as they happen, in the shared channel: versioned artifact path plus manifest, from the publishing group.

### Working With the AI Assistants

- **Temu Jensen (WhatsApp) is your first stop** for operational questions (jobs, quotas, paths, errors), project-status checks, artifact reviews, and space-engineering questions. It sees the live project state (files, git activity, running jobs, data inventory) refreshed every few minutes, so ask it to "check the progress" or "review the latest dataset" and it reads the real artifacts before answering.
- **Quantitative space answers are tool-verified.** For orbital mechanics, Clohessy-Wiltshire relative motion, rendezvous transfers, eclipse timing, delta-v and propellant, JWST ephemeris, frame and quaternion conversions, and keep-out safety checks, the assistant calls a deterministic, validated physics tool and cites a tool run id with the frame, units, and assumptions. An answer without a run id or a document citation is unverified: treat it as advisory and say so in your notes.
- **Explanations cite sources.** The assistant grounds conceptual answers in a curated reference library (NASA rendezvous and proximity-operations reports, the orbital-flight handbook, GNC state-of-the-art, and the live project docs) and names the source it used.
- **The assistant reviews, you decide.** Ask it to critique a render, a dataset card, a trajectory, or a report against the acceptance bars in this plan; its recommendations cite the specific artifacts and numbers it read. The experiment loop's decisions remain yours and your delivery owner's.
- **Group 1** gets the most from scene and material references plus render-sidecar reviews; **Group 2** from dataset-card and schema reviews plus perception-metric sanity checks; **Group 3** from the physics tools (relative motion, safety corridors, delta-v ledgers) plus policy-failure diagnosis. All three feed the stretch goal: every published, versioned artifact (scenes, datasets, trajectories, evaluations) becomes training substrate for SpaceNemotron without any extra work from you.
- **Maintenance windows:** during model benchmarking and upgrades the workstation pauses new student jobs and Temu Jensen answers with a short offline notice. Windows are announced, kept short, and never scheduled against a milestone crunch.

### Evidence Discipline

- **Track every run locally.** Every training, generation, and evaluation run preserves parameters, seed, code and input hashes, metrics, artifacts, heartbeats, and terminal Slurm state in its run directory. That local record is the acceptance authority. MLflow is an optional observability mirror when the runner has a valid personal credential; its absence or authentication failure does not invalidate complete local evidence. Never use a private administrator credential on behalf of another runner.
- **Manifest every artifact.** Every data artifact ships with a manifest row (bytes, sha256, source, created-at). Every figure and render ships with a sidecar of the numbers or settings it shows. Papers cite sidecars, not images.
- **One seed policy.** One project seed propagates everywhere; selection rules are parameterized code, never handpicked lists.
- **Checkpoint everything expensive.** Anything long is checkpointed and resumable; a re-run that redoes finished work is a bug. Long jobs emit heartbeats.
- **Slurm for all GPU work:** `interactive` (8 h, 4 slices), `batch` (3 d, 8 slices), `long` (28 d, 8 slices). The shared team GPU is scheduled in slices, so ask for what you need with `--gres=shard:N` and release allocations you are not using. See `slurm_policy.md`.

## 4. Starting Point

Everything in this section was verified on disk on July 20, 2026. The platform phase is done: real data is staged, tooling is validated, and the publish areas are waiting for your artifacts.

### Platform Architecture and Device Map

One picture of every device you touch, how you reach it, and which application runs where. All user access flows through Tailscale to the workstation; the AI support fleet behind it is operated by Arthur Perotti and reaches you only through the services it powers (Temu Jensen and the Cosmos generation lane). There is no public exposure anywhere; everything is LAN or private VPN.

![Platform architecture and device map: user devices, the workstation applications, the admin-operated AI support fleet, and external services](assets/diagrams/architecture_device_map.png)

**How to read it:** solid green lines are things you do daily (SSH, JupyterHub, MLflow, Omniverse streaming, the xRDP remote desktop, git); dashed lines are admin-operated flows that deliver results into `/data` (Cosmos generation from DGX Spark 2, edge benchmarks from Jetson Thor). Every GPU-touching path on the workstation goes through Slurm. The fleet boxes have no user accounts: you benefit from them through Temu Jensen (whose model inference is served by DGX Spark 1) and through artifacts that land in the shared areas. Setup and verification commands for every solid line are in the Know Before You Read checklist.

### Device Comparison

Side-by-side specifications of the three device classes. Published figures come from the NVIDIA datasheets; measured figures come from this platform's stored benchmark artifacts. The workstation is the compute muscle you use daily; the Sparks trade raw speed for a huge unified memory pool (why they host the 120B assistant brain); Thor trades speed for a 40-130 W envelope (why it is the flight-representative edge benchmark).

| Spec | AI Workstation `jwst-ws` | DGX Spark (each of 2) | Jetson AGX Thor |
|---|---|---|---|
| Role | All user GPU work via Slurm | Spark 1: Temu Jensen brain; Spark 2: Cosmos lane | Edge inference benchmark (live on the fabric since 2026-07-21) |
| CPU | AMD Ryzen Threadripper PRO 9985WX, 64 cores / 128 threads | 20-core Arm (10x Cortex-X925 + 10x Cortex-A725) | 14-core Arm Neoverse-V3AE |
| CPU clock | up to 5.5 GHz (measured) | X925 up to 3.9 GHz, A725 up to 2.8 GHz (measured) | up to 2.6 GHz (measured) |
| GPU | 2x NVIDIA RTX PRO 6000 Blackwell (Workstation Edition + Max-Q, verified via nvidia-smi) | GB10 Grace Blackwell Superchip (integrated GPU) | Jetson T5000 (integrated GPU) |
| CUDA cores | 24,064 per GPU (48,128 total) | 6,144 | 2,560 |
| Tensor cores | 752 per GPU, 5th generation | 5th generation (count not published) | 96, 5th generation |
| AI compute (FP4, sparse) | 4,000 TOPS per GPU | up to 1,000 TOPS (1 PFLOP) | up to 2,070 TFLOPS |
| VRAM | 96 GB GDDR7 ECC per GPU | none separate; GPU uses the unified pool | none separate; GPU uses the unified pool |
| System RAM | 512 GB DDR5 | 128 GB LPDDR5X unified (CPU + GPU, one pool) | 128 GB LPDDR5X unified (CPU + GPU, one pool) |
| GPU memory bandwidth | 1,792 GB/s per GPU | 273 GB/s | 273 GB/s |
| Storage | 4x 4 TB NVMe | ~4 TB NVMe | 1 TB NVMe |
| Network | 25 GbE LAN (measured 9.4 Gb/s to each Spark, capped by their 10 GbE ports; 2.3 Gb/s to monitoring) | 10 GbE RJ45 LAN via switch transceiver (measured 9.4 Gb/s) + ConnectX-7 200 GbE direct mesh + Wi-Fi 7 | 5 GbE RJ45 + QSFP28 fiber lane at 10 GbE (measured 9.4 Gb/s) |
| Device-to-device link | GPUs on PCIe Gen 5 (no NVLink): measured GPU-to-GPU copy 42.8 GB/s at 8.9 us, NCCL all-reduce 29.8 GB/s | three-Spark 200 GbE full-mesh triangle (2026-07-24 re-cable): measured TCP up to 110.8 Gb/s per partition per edge, NCCL all-reduce 20.35-20.74 GB/s per edge | 10 GbE fiber to the switch; measured 9.3-9.4 Gb/s from either Spark and the workstation |
| Measured AI throughput | RL training ~1.0M env-steps/s (one GPU); 30B chat model 322 tok/s decode | 120B brain: 24.3 tok/s single stream, 109 tok/s at concurrency 4 | No model served yet by design; edge-deployment throughput recorded in Phase 4-5 on Group 3 policy checkpoints |
| Measured latency | RTX viewport ~60 fps on the hero scene; path tracing seconds per frame | brain time-to-first-token 0.43 s | 10 GbE fiber RTT 0.10 ms (measured); edge policy batch-1 latency recorded in Phase 4-5 |
| Power | GPUs 600 W + 300 W boards (capped 525 W / 300 W) | 240 W supply (GB10 TDP 140 W) | 40-130 W envelope |

The intuition behind the numbers: a workstation GPU moves memory ~6.5x faster than a Spark or Thor (1,792 vs 273 GB/s), which is why interactive rendering and training live there, while the Sparks' 128 GB unified pools hold models that cannot fit in 96 GB of VRAM, at the cost of decode speed. Thor has twice the Spark's FP4 compute in a fraction of the power, but the same memory bandwidth; its value is proving policies run on flight-representative silicon, not serving large models fast.

### Raw Data Corpus

All raw data lives in `/data/shared/raw` (read-only), with provenance for every file in `manifest.csv`.

- **`jwst_geometry/` (320 MB):** NASA JWST model A detailed CAD (Maya source with real gold and sunshield texture maps), model B GLB seed, print-kit STL, and USDC/USDZ conversions. **Use:** Group 1 target geometry.
- **`jwst_ephemeris/` (2.2 MB):** 14,602 JPL Horizons state vectors, sun- and earth-centered, 2022-2026 at 6-hour steps. **Use:** epoch lighting, relative dynamics, communication distances.
- **`env_lighting/` (779 MB):** Deep Star Maps 2020 (8k/16k EXR), TSIS-1 measured solar spectrum, measured Au/Al/Si optical constants. **Use:** physical sun and sky, MDL material grounding.
- **`jwst_imagery_fits/` (4.3 GB):** 137 JWST MIRI and NIRCam calibrated images (NGC 3132, WR 140, SMACS, Stephan's Quintet). **Use:** backgrounds, filter-to-color, perception context.
- **`ifu_cubes/` (570 MB):** 23 MIRI MRS IFU spectral cubes. **Use:** volumetric backgrounds (FITS to VDB to USD).
- **`speed_plus/` (33 GB):** Stanford SPEED+ v2 spacecraft pose benchmark, extracted (CC BY 4.0). **Use:** Group 2 transfer track.
- **`inspector_refs/` (12 MB):** JWST commissioning report (including the real C3 micrometeoroid strike) and inspector heritage references. **Use:** anomaly classes, inspector design.
- **`isaac_assets/` (82 GB):** Isaac Sim 6.0.1 asset packs, hosted locally. **Use:** offline example and content loads.

### Publish Areas

- **`/data/shared/assets/`:** two symlinks into raw geometry today. No published scene yet.
- **`/data/shared/datasets/`:** one Cosmos smoke-test artifact today. No dataset yet.
- **`/data/shared/checkpoints/`:** empty today. No policies or evaluations yet.
- **Team trees** (`/data/groups/<team>/jwst_inspect/<team>/`): interface stubs (`jwst_digital_twin_stub.usda`, `semantic_labels_v0.json`, `synthetic_schema_v0.json`, `raster_vs_path_traced_eval.csv` header, `failure_taxonomy.md` skeleton), starter source (`jwst_scene.py`, `replicator_generate.py`, `perception_baseline.py`, `free_flyer_env.py`, `scripted_policy.py`, `train_ppo.py`, `behavior_cloning.py`, `eval_r2p.py`), and sbatch templates. These are starting points to build on or replace, not solutions.

### Platform Baselines

Measured on this workstation; re-measure before relying on them (that re-measurement is itself a week 1-4 task in each group).

| Fact | Value (Measured on This Workstation) |
|---|---|
| GPUs | 2x NVIDIA RTX PRO 6000 (96 GB VRAM each) under Slurm |
| Storage | `/data` 3.5 TB redundant volume, 471 GB used at kickoff; `/data/scratch` 3.6 TB fast overflow volume, never age-cleaned |
| Isaac Sim / Isaac Lab | 6.0.1 / 3.0.0-beta2 (pinned); WebRTC streaming client 2.0.0 |
| Isaac Lab training | cartpole ~1.0M env-steps/s headless on one GPU; prior-generation free-flyer PPO ~147k env-steps/s at 256 envs |
| Replicator SDG | ~1 frame/s at 1080p with the full annotator set (RGB, depth, semantic + instance segmentation, 2D boxes) |
| Rendering | RTX Real-Time ~60 fps on the hero scene; path tracing runs seconds per converged frame |
| Physics reference | PhysX Clohessy-Wiltshire demo: 0.29 m final drift (0.15 m RMS) vs RK4 over a 55.5 m path |
| Tracking | Local run artifacts plus Slurm accounting are mandatory; MLflow at `http://jwst-ws:5000` is an optional authenticated mirror |
| Tools | `jwst-gui` (isaac, composer, lab, pilot, physx, render, doctor, brev), `jwst-gpucheck`, `jwst-cosmos`, JupyterHub, xrdp remote desktop |

**Planning arithmetic** from those baselines: at ~1 frame/s per GPU, 100k frames is ~1.2 GPU-days and 1M frames is ~11.6 GPU-days; both fit the `long` partition with checkpointing. Sizing the full dataset and the training sweeps from your own measured throughput is decision point DP-3, not an assumption.

## 5. Timeline and Milestones

Twenty-one weeks. Week 1 starts Monday, July 27. Milestone artifacts are due on the dates below and reviewed at the following Saturday all-hands. Buffer is built into weeks 20-21; Thanksgiving week (November 23-29) is planned as a long-runs-span-it week (jobs run, people rest, checkpoints protect everything).

### Phase Plan

| Phase | Dates (Weeks) | Theme |
|---|---|---|
| 1. Kickoff and Foundations | Jul 25 - Aug 7 (W1-W2) | Roles ratified, everyone onboarded, first artifacts and throughput measurements |
| 2. First Versions | Aug 10 - Sep 4 (W3-W6) | Working pipelines end to end on stubs; first versioned handoffs |
| 3. Fidelity and Iteration | Sep 7 - Oct 9 (W7-W11) | Fidelity scene, dataset v0.2 prep, policies on state observations, harness pilots |
| 4. Scale | Oct 12 - Nov 13 (W12-W16) | Full-scale generation, multi-seed training, stretch tracks in flight |
| 5. Evaluation and Release | Nov 16 - Dec 19 (W17-W21) | Full R2P evaluation, taxonomy, paper, video, reproducibility audit, release |

### Milestones

| Milestone | Due | Exit Criteria (Verified Against Artifacts at the Review) |
|---|---|---|
| M0 Kickoff | Sat Jul 25 | Published plan, role table, bar policy, group progress checklist, and decision log exist and agree; historical attendance evidence is not required |
| M1 Onboarded + Floor Verified | Fri Aug 7 | Each group has an authorized member's Slurm GPU run with complete local evidence; the administrator counts where named as a team member; each group has re-measured its key throughput baseline; decision logs exist |
| M2 First Handoffs | Fri Sep 4 | Scene v1.1 published; schema v1 frozen + dataset v0.1 published; Isaac Lab port done + scripted gate green on the stub scene |
| M3 Fidelity Releases | Fri Oct 9 | Scene v2 (model A hierarchy + MDL v1 + physical lighting) published; perception tier 1 reported; operations constraints in the env; DP-2 decided |
| M4 Scale Launched | Fri Oct 30 | Dataset v1.0 generation running on `long`; multi-seed PPO sweeps running; R2P pilot report done; DP-3 and DP-4 decided |
| M5 Dataset + Policies | Fri Nov 13 | Dataset v1.0 complete + QA green; final scene published; BC + PPO checkpoints meeting floors on held-out seeds |
| M6 R2P Complete | Fri Dec 4 | Paired R2P evaluation done with confidence intervals; failure taxonomy drafted; DP-5 decided |
| M7 Content Complete | Tue Dec 8 | Paper, reports, data card, video content-complete; all baseline checklists green |
| Final Release | Fri-Sat Dec 18-19 | Reproducibility audit passed (cross-group fresh-clone drill); versioned benchmark release published |

### Program Schedule

```mermaid
gantt
  title Kickoff to Final Release (2026)
  dateFormat YYYY-MM-DD
  axisFormat %b %d
  todayMarker off
  section Milestones
  M0 Kickoff :milestone, 2026-07-25, 0d
  M1 Onboarded :milestone, 2026-08-07, 0d
  M2 First handoffs :milestone, 2026-09-04, 0d
  M3 Fidelity releases :milestone, 2026-10-09, 0d
  M4 Scale launched :milestone, 2026-10-30, 0d
  M5 Dataset and policies :milestone, 2026-11-13, 0d
  M6 R2P complete :milestone, 2026-12-04, 0d
  M7 Content complete :milestone, 2026-12-08, 0d
  Final release :milestone, 2026-12-19, 0d
  section Group 1
  Textures and hierarchy rebuild :2026-07-27, 2026-08-28
  Labels zones lighting MDL v1 :2026-07-27, 2026-09-04
  Scene v1.1 then v2 :2026-09-07, 2026-10-09
  Inspector v2 :2026-08-31, 2026-09-25
  Anomalies and final scene :2026-09-28, 2026-11-13
  Hero renders and cinematics :2026-11-16, 2026-12-11
  section Group 2
  Schema pipeline validation :2026-07-27, 2026-09-04
  Dataset v0.1 and randomization :2026-08-17, 2026-09-25
  Perception tier 1 :2026-09-07, 2026-10-09
  Dataset v0.2 then v1.0 :2026-10-05, 2026-11-13
  Tier 2 and anomaly suite :2026-10-12, 2026-11-20
  Transfer ablations data card :2026-11-02, 2026-12-04
  section Group 3
  Lab port and scripted gate :2026-07-27, 2026-09-04
  Ops constraints and dynamics :2026-08-31, 2026-10-02
  BC and PPO training :2026-09-07, 2026-10-23
  R2P harness and pilot :2026-08-24, 2026-10-23
  Vision policies and mid-tier :2026-10-05, 2026-11-20
  Full R2P eval and taxonomy :2026-11-02, 2026-12-08
  section Cross-team
  Paper :2026-11-02, 2026-12-08
  Video film demo :2026-11-23, 2026-12-16
  Repro audit and release :2026-12-14, 2026-12-19
```

### Quality Floors to Ratify at Kickoff

Proposed defaults; each lives in code as an env knob so the bar can be raised without editing source.

| Floor | Proposed Default | Knob |
|---|---|---|
| Scene acceptance | 8/8 acceptance dimensions green (load, hierarchy, labels, frames, safety zones, materials resolve, path-traced render completes, manifest complete) | acceptance script |
| Hierarchy completeness | 18/18 mirror segments individually posable; 5/5 sunshield layers as separate meshes; 100% of prims labeled | validation script |
| Fixed-seed regeneration | byte-identical sha256 across two independent regenerations | `SDG_REGEN_CHECKS=2` |
| Scripted gate | over >= 100 episodes, multi-seed: 0 keep-out entries, 100% abort correctness on injected triggers, standoff MAE <= 5% of commanded standoff, 0 velocity-limit violations | `GATE_EPISODES=100`, `STANDOFF_MAE_FRAC=0.05` |
| Learned-policy floor | coverage >= 90% of the scripted reference, 0 keep-out entries, 100% abort correctness, on held-out seeds, >= 5 training seeds | `POLICY_COVERAGE_FLOOR_FRAC=0.90`, `POLICY_SEEDS=5` |
| Perception tier 1 | mIoU >= 0.60 on core classes on the frozen test split, >= 3 seeds with dispersion reported | `PERCEPTION_MIOU_FLOOR=0.60` |
| Anomaly detection | per-class F1 >= 0.70 (tier 2) with false-alarm rate reported per survey unit | `ANOMALY_F1_FLOOR=0.70` |
| R2P evaluation | >= 100 episodes per condition per policy, identical seeds across conditions, 95% bootstrap CIs (>= 1000 resamples), held-out seeds disjoint from training | `R2P_EVAL_EPISODES=100`, `R2P_BOOTSTRAP_N=1000` |
| Dataset v1.0 | >= 200 GB fixed-seed benchmark at >= 1080p (baseline floor); 1M+ frames / 1-2 TB multi-task (stretch); never shrink resolution or count to fit | `SDG_*` knobs |
| Renders | every validation render >= 1080p path-traced with a complete sidecar; hero set 4K (stretch 8K) | render presets |

## 6. Group 1 Work Plan: Digital Twin and Asset Benchmark

**Definition of done (baseline):** the scene package (`jwst_inspect_scene_v1.usd` and successors) loads error-free and renders under RTX path tracing; full component hierarchy with semantic labels and safety regions; MDL material variants and lighting variants with path-traced validation renders; source manifest and a passing load/reuse test; interface published to `/data/shared/assets`. The scene contract is written so any spacecraft target model can replace the JWST target without changing downstream consumers.

**Task format:** each task header carries the ID, the name, and a Baseline or Stretch flag. Stretch tasks are optional, time is reserved for them, and they never gate baseline done.

### Workspace and File Structure

```
/data/groups/digital_twin/jwst_inspect/digital_twin/
  src/                    scene assembly, texture conversion, validation code
  sbatch/                 Slurm templates (build_scene, render_validation)
  usd_files/              working USD layers: target, inspector, environment, anomaly variants
  materials/              MDL library working copies with provenance notes
  interface/              the published contract: stub scene, labels, frames doc, manifest, renders
  docs/                   hierarchy documentation, reuse guide
  decisions.md            team decision log (create in week 1)
  progress_checklist.md   the group copy of section 11 (create in week 1)
```

- **Working outputs** (test renders, run logs, and overflow when `/data` is tight) go to `/data/scratch/<user>/`; they stay until you delete them and are held to quota, not deleted by age. Personal experiments stay in `$HOME`.
- **Sharing with other groups:** publish versioned, read-only releases to `/data/shared/assets/` (scene package, labels, manifest, renders, acceptance report) and announce at the all-hands and in the shared channel. Other groups consume only what is published there.
- **Consuming from other groups:** read `/data/shared/datasets` and `/data/shared/checkpoints` directly; other team trees are readable for reference but are never a dependency.

### Workstream A: Geometry and Scene Structure

#### G1-01 Model A Texture Conversion Pipeline (Baseline)

- **Window:** July 27 to August 7 (weeks 1-2).
- **People:** Swapnil Daingade (lead); Sarthak Baral (support).
- **Data:** `/data/shared/raw/jwst_geometry/model_a/src/` (Maya source, IFF texture maps).
- **Inputs:** model A archive as staged; `manifest.csv` provenance rows.
- **Outputs:** converted PNG/EXR texture set, parameterized conversion script, and manifest rows (sha256 per file) in the team tree.
- **Acceptance bar:** 100% of textures referenced by model A convert without error at native resolution (no downscaling); gold and sunshield maps spot-checked in a lit render; conversion re-runs reproducibly from the script.
- **Feeds:** G1-02 (rebuild) and G1-05 (materials). Conversion failures or missing maps are flagged to the whole group by August 3, because they change the rebuild plan.

#### G1-02 Target Hierarchy Rebuild from NASA Model A (Baseline)

- **Window:** August 3 to August 28 (weeks 2-5).
- **People:** Swapnil Daingade (lead); Michal Maciejewski, Chenchen Shen (support).
- **Data:** model A CAD plus converted textures (G1-01); print-kit STL for solid parts.
- **Inputs:** existing `nasa-jwst-model-a.usdc` conversion; stub scene hierarchy plan.
- **Outputs:** `jwst_target_v2.usd` with 18 individually posable primary mirror segments, five separate sunshield layer meshes, and labeled bus/ISIM/antenna/star tracker subtrees; hierarchy documentation.
- **Acceptance bar:** 18/18 segments posable as prims; 5/5 sunshield layers separate; scale and frames validated against published JWST dimensions (6.5 m primary); loads with zero errors (warning allowlist documented); acceptance script hierarchy checks green.
- **Feeds:** scene releases G1-07 and G1-09; Group 2 swap-in; Group 3 collider geometry. Mesh or articulation problems found here re-scope G1-08 and the anomaly plan.

#### G1-08 Inspector Microsat v2 (Baseline)

- **Window:** August 31 to September 25 (weeks 6-9).
- **People:** Michal Maciejewski (lead); Swapnil Daingade (support).
- **Data:** `/data/shared/raw/inspector_refs/` (heritage references); MDL library (G1-05).
- **Inputs:** inspector v1 asset from the stub scene.
- **Outputs:** `inspector_microsat_v2.usd` with sensor mount placements, thruster cluster geometry, articulating solar array, MLI materials; mass/inertia sidecar with provenance; frames documented in `coordinate_frames.md`.
- **Acceptance bar:** mass properties within documented reference ranges with cited sources; all sensor and thruster frames named and consistent with the frames doc; loads standalone; Group 3 confirms consumability at an all-hands.
- **Feeds:** Group 3 environment upgrades; Group 2 inspector-state metadata fields.

### Workstream B: Environment and Materials

#### G1-04 Scene Lighting at Physical Scale (Baseline)

- **Window:** August 10 to August 28 (weeks 3-5).
- **People:** Michal Maciejewski (lead); Swapnil Daingade (support).
- **Data:** `/data/shared/raw/env_lighting/` (16k star map EXR, TSIS-1 spectrum).
- **Inputs:** current v1 scene (known issue: lights far too dim, path tracing renders near-black).
- **Outputs:** environment layer (dome light from the star map plus sun DistantLight with TSIS-1-derived intensity and 0.53 deg angular size) with before/after validation renders and sidecars.
- **Acceptance bar:** path-traced render of the target is correctly exposed (pixel histogram evidence in the sidecar, not eyeballing); render settings reproducible from the sidecar alone.
- **Feeds:** every downstream render; Group 2 exposure randomization ranges; Group 3 path-traced evaluation settings (via Justin Wei).

#### G1-05 MDL Material Library v1 (Baseline)

- **Window:** August 10 to September 4 (weeks 3-6).
- **People:** Michal Maciejewski (lead); Swapnil Daingade (support).
- **Data:** model A texture maps (G1-01).
- **Inputs:** existing 4-variant material set from the stub.
- **Outputs:** `mdl_library_v1/` (gold mirror, aluminized kapton sunshield, MLI foil, truss composite, bus surfaces) with per-material provenance notes.
- **Acceptance bar:** all scene v2 meshes bind to library materials; materials resolve in the acceptance script; glare behavior on the gold segments visually consistent with reference imagery (reviewed by Seema Kavatkar plus one Group 2 user, recorded).
- **Feeds:** scene v2 (G1-09); Group 2 material-variant randomization; the measured upgrade G1-11S.

#### G1-10S Epoch-Driven Environment Module (Stretch)

- **Window:** September 7 to October 9 (weeks 7-11).
- **People:** Michal Maciejewski (lead); Swapnil Daingade (support).
- **Data:** `/data/shared/raw/jwst_ephemeris/` (14,602 Horizons states), star maps, TSIS-1 spectrum.
- **Inputs:** G1-04 environment layer.
- **Outputs:** ephemeris loader (parquet plus code), sun-vector-at-epoch function, epoch-oriented dome plus sun plus Earth/Moon distant bodies as `environment_epoch.usd` with a generator script; published as `orbital_frames_v1`.
- **Acceptance bar:** for at least 3 documented epochs, the sun vector matches the ephemeris within tolerance (validation notebook); the scene loads at any mission time via one parameter; renders carry the epoch in the sidecar.
- **Feeds:** Group 2 epoch metadata and lighting sweeps; Group 3 relative dynamics (G3-05) and the R2P epoch sweep dimensions.

#### G1-11S Measured-Optics MDL Library v2 (Stretch)

- **Window:** September 21 to October 23 (weeks 9-13).
- **People:** Michal Maciejewski (lead); Sarthak Baral (support).
- **Data:** Au/Al/Si measured n/k optical constants in `/data/shared/raw/env_lighting/`.
- **Inputs:** `mdl_library_v1` (G1-05).
- **Outputs:** `mdl_library_v2/` grounded in measured n/k with wrinkle and seam maps from the NASA textures; per-material provenance sidecars.
- **Acceptance bar:** side-by-side v1/v2 path-traced comparison renders with sidecars; measured-data provenance complete; no regression in the acceptance matrix.
- **Feeds:** the final scene; the R2P story (specular realism is the gap mechanism).

### Workstream C: Semantics, Zones, and Anomalies

#### G1-03 Semantic Label Set v1 and Inspection Zones (Baseline)

- **Window:** July 27 to August 21 (weeks 1-4).
- **People:** Chenchen Shen (lead); Seema Kavatkar (support).
- **Data:** hierarchy plan from G1-02; proposal task definitions.
- **Inputs:** `semantic_labels_v0.json` stub; `coordinate_frames.md` stub.
- **Outputs:** `semantic_labels_v1.json`; authored safety and inspection zone prims (approach corridor, keep-out shell, standoff shell, mirror and sunshield survey zones) with dimensions as documented knobs; updated frames doc.
- **Acceptance bar:** every prim in the scene hierarchy carries a label from the set; zones load as prims and pass the acceptance script; label taxonomy reviewed with Yaimara Gonzalez Pineiro (Group 2) and zone semantics with Jonathan Cirone (Group 3) at the all-hands, sign-off recorded.
- **Feeds:** Group 2 segmentation classes and anomaly mask classes; Group 3 safety-gate geometry. Label churn after September 4 is a versioned interface change.

#### G1-12S Anomaly Variants (Stretch)

- **Window:** September 28 to November 6 (weeks 10-15).
- **People:** Chenchen Shen (lead); Seema Kavatkar (support); taxonomy alignment with Yaimara Gonzalez Pineiro.
- **Data:** JWST commissioning report in `/data/shared/raw/inspector_refs/` (the real C3 segment MMOD strike grounds the first class).
- **Inputs:** scene v2; label set v1.
- **Outputs:** switchable labeled USD variants: MMOD strike on segment C3, sunshield tear and deformation, degraded or missing MLI patches; per-variant close-up validation renders with sidecars.
- **Acceptance bar:** each variant toggles via a variantSet without breaking labels or the acceptance matrix; anomaly prims labeled per the shared taxonomy; the C3 strike class traceable to the commissioning report section; Group 2 generates a labeled sample from at least one variant.
- **Feeds:** Group 2 anomaly masks and detection suite; Group 3 anomaly-variant R2P sweep; the mission film.

### Workstream D: Validation, Releases, and Documentation

#### G1-06 Automated Acceptance Script (Baseline)

- **Window:** August 3 to September 4 (weeks 2-6), maintained afterward.
- **People:** Sarthak Baral (lead); Seema Kavatkar (support).
- **Data:** none (consumes scene releases).
- **Inputs:** the acceptance matrix definition (the 8 dimensions in section 5).
- **Outputs:** `validate_scene.py` plus sbatch wrapper and a JSON report artifact per run.
- **Acceptance bar:** runs headless under Slurm; checks all 8 dimensions; exits nonzero on any failure; wired into every scene release; report archived with the release.
- **Feeds:** all scene releases; the reproducibility audit (X-06).

#### G1-07 Scene Release v1.1 (Baseline)

- **Window:** due Friday, September 4 (week 6).
- **People:** Seema Kavatkar (lead); whole group (support).
- **Inputs:** stub/v1 scene plus G1-03 labels and zones, G1-04 lighting, and early G1-02 output.
- **Outputs:** versioned publish to `/data/shared/assets/`: scene v1.1, labels, manifest, validation renders, acceptance report.
- **Acceptance bar:** acceptance script green; downstream smoke confirmed at the handoff (Group 2 renders a 10-frame labeled sample; Group 3 loads the scene and runs one scripted episode).
- **Feeds:** the first real cross-team integration; findings become the v2 backlog.

#### G1-09 Scene Release v2 (Baseline)

- **Window:** September 7 to October 9 (weeks 7-11).
- **People:** Seema Kavatkar and Swapnil Daingade (leads); whole group (support).
- **Inputs:** G1-02 hierarchy, G1-05 materials, G1-04 lighting, G1-08 inspector v2.
- **Outputs:** `jwst_inspect_scene_v2.usd` plus the full interface set (labels, frames doc, manifest, validation renders, acceptance report) to `/data/shared/assets/`.
- **Acceptance bar:** acceptance script green on the full matrix; hierarchy floor met (18/18, 5/5); both downstream groups complete their swap-in smoke within one week of publish.
- **Feeds:** Group 2 dataset v0.2 (fidelity data); Group 3 gate re-run on the fidelity scene.

#### G1-13 Final Scene Release (Baseline)

- **Window:** October 26 to November 13 (weeks 14-16).
- **People:** Seema Kavatkar (lead); whole group (support).
- **Inputs:** v2 plus accumulated fixes and the stretch modules that passed their bars (epoch environment, MDL v2, anomaly variants).
- **Outputs:** final versioned scene package, complete asset manifest (provenance, sizes, licenses, intended use), validation render set.
- **Acceptance bar:** acceptance script green; manifest 100% complete; reuse guide verified by executing its own steps against the published release with no team-tree paths on the search path. The non-author clean-account drill is withdrawn by D-111.
- **Feeds:** dataset v1.0 regeneration reference; the full R2P evaluation; the release.

#### G1-14 Validation Renders per Release (Baseline, Continuous)

- **People:** Sarthak Baral (lead); Seema Kavatkar (support).
- **Outputs:** at least 12 path-traced renders per release (key views by lighting variants, knob-controlled) at 1080p or higher, each with a settings sidecar.
- **Acceptance bar:** renders reproduce from sidecars; no missing sidecars.

#### G1-15S Hero Renders and Cinematics (Stretch)

- **Window:** November 16 to December 11 (weeks 17-20).
- **People:** Sarthak Baral (lead); Seema Kavatkar, Michal Maciejewski (support).
- **Outputs:** 4K (target 8K) path-traced hero set plus camera-path cinematic sequences for the research video and film; every frame reproducible from a sidecar.
- **Acceptance bar:** sidecar completeness; render farm runs as checkpointed Slurm jobs; the film team (X-04) accepts the shots.

#### G1-16 Documentation and Reuse Guide (Baseline, Continuous; Final by December 8)

- **People:** Seema Kavatkar (lead); Chenchen Shen (support).
- **Outputs:** hierarchy documentation, load and reuse instructions, scene load test.
- **Acceptance bar:** the guide's own steps load the scene and render from the guide alone, executed with no team-tree paths on the search path and no out-of-band knowledge, recorded in the decision log. A user from another group is not required, per D-111.

**Parallel execution.** In any given week Group 1 runs three lanes at once (geometry and structure: Swapnil Daingade; materials and environment: Michal Maciejewski; semantics and zones: Chenchen Shen), with Sarthak Baral building validation against all three and Seema Kavatkar sequencing releases. Reviews cross lanes.

## 7. Group 2 Work Plan: Synthetic Data and Perception Benchmark

**Definition of done (baseline):** a fixed-seed sample dataset regenerates from the pipeline byte-identically and matches the frozen schema; domain randomization is parameterized code; perception baselines are reported on documented splits; a data card and data-quality report exist; dataset, schema, and card published to `/data/shared/datasets`. The schema and generator take the scene package as a parameter, so the same pipeline serves any spacecraft target.

### Workspace and File Structure

```
/data/groups/benchmark/jwst_inspect/benchmark/
  src/                    Replicator pipeline, perception baselines, QA suite
  configs/                run matrix and randomization configs (every parameter)
  sbatch/                 Slurm templates (generate_dataset, train_perception)
  interface/              the published contract: synthetic_schema_vX.json, data_card.md
  qa/                     validation suite reports per batch
  docs/                   schema documentation, regeneration instructions
  decisions.md            team decision log (create in week 1)
  progress_checklist.md   the group copy of section 11 (create in week 1)
/data/groups/benchmark/runs/    timestamped working generation runs (before publishing)
```

- **Working outputs** (generation runs in progress, training scratch) go to `/data/groups/benchmark/runs/<UTC>-<name>/` or `/data/scratch/<user>/`.
- **Sharing with other groups:** publish versioned, read-only datasets to `/data/shared/datasets/jwst_synth_vX/` with manifest, splits, coverage stats, and data card; announce at the all-hands and in the shared channel.
- **Consuming from other groups:** pull published scenes from `/data/shared/assets` only; keep an own stub scene so no scene release is ever a blocker.

### Workstream A: Schema and Pipeline

#### G2-01 Synthetic Schema v1 (Baseline)

- **Window:** July 27 to August 14 draft (weeks 1-3); frozen September 4 at DP-1.
- **People:** Crystal Huang (lead); Chi Chun Siu, Yaimara Gonzalez Pineiro (support).
- **Data:** stub scene outputs; task definitions from the proposal.
- **Inputs:** `synthetic_schema_v0.json`.
- **Outputs:** `synthetic_schema_v1.json` (RGB, depth, normals, motion vectors, semantic and instance segmentation, 2D/3D boxes, camera intrinsics and extrinsics, inspector state, lighting and epoch metadata, material metadata, anomaly masks, task labels, episode seeds), schema documentation, and a machine validator.
- **Acceptance bar:** the validator rejects nonconforming samples; every field has type, units, and provenance; Group 3 confirms the fields cover vision-policy and R2P needs (recorded at the all-hands); frozen at DP-1 (September 4) and change-controlled after.
- **Feeds:** everything Group 2 produces; optional Group 3 consumption.

#### G2-02 Replicator Pipeline v1 and Throughput Measurement (Baseline)

- **Window:** July 27 to August 21 (weeks 1-4).
- **People:** Arturo M. Gamboa (lead); Crystal Huang, Chi Chun Siu (support).
- **Data:** own stub scene (start immediately; do not wait for Group 1).
- **Inputs:** starter `replicator_generate.py`; the validated annotator set.
- **Outputs:** pipeline code and config, a fixed-seed micro-batch (default 1,000 frames, knob) with all schema fields, and a measured throughput report (frames/s, GPU utilization, bytes per frame) stored in the run artifacts and optionally mirrored to MLflow.
- **Acceptance bar:** the micro-batch regenerates byte-identically (sha256) across two independent runs; all annotators present; throughput and bytes per frame recorded (these numbers drive DP-3).
- **Feeds:** dataset scaling math in G2-04, G2-07, and G2-08; storage budget planning.

#### G2-03 Sensor Model and Output Validation Suite (Baseline)

- **Window:** August 3 to September 4 (weeks 2-6).
- **People:** Chi Chun Siu (lead); Yi-wei Liu (support).
- **Data:** micro-batches from G2-02.
- **Inputs:** the schema validator (G2-01).
- **Outputs:** automated checks: depth versus analytic ground truth, mask and label consistency, camera pose reprojection, exposure and noise behavior, metadata completeness; the "does this sensor output make technical sense" checklist.
- **Acceptance bar:** reprojection error and depth error under documented knob thresholds; the suite runs on every batch and blocks release on failure.
- **Feeds:** every dataset release; the sensor preset handoff to Group 3 (stretch).

#### G2-05 Domain Randomization as Physical Parameters (Baseline)

- **Window:** August 24 to September 25 (weeks 5-9).
- **People:** Arturo M. Gamboa (lead); Chi Chun Siu (support).
- **Data:** scene v1.1 lighting and material variants; later epoch metadata (stretch).
- **Inputs:** pipeline v1.
- **Outputs:** randomization config expressed as code over physical parameters (sun angle or epoch, exposure, sensor noise, material variant, background, anomaly toggle) plus a per-dimension coverage report generator.
- **Acceptance bar:** zero hardcoded lists; every dataset release ships coverage histograms per randomized dimension; ranges justified in the config with provenance.
- **Feeds:** dataset v0.2 and v1.0 composition; the perception error analysis loop (G2-06 findings adjust ranges here, recorded as decisions).

### Workstream B: Dataset Releases

#### G2-04 Dataset v0.1, Stub Scene, Fixed Seed (Baseline)

- **Window:** August 17 to September 4 (weeks 4-6).
- **People:** Arturo M. Gamboa (lead); Crystal Huang (support).
- **Data:** own stub scene (plus scene v1.1 if published in time; not required).
- **Inputs:** pipeline v1, schema v1 draft, validation suite.
- **Outputs:** `/data/shared/datasets/jwst_synth_v0.1/` (default at least 10k frames, knob) with manifest, draft data card, splits, and coverage stats.
- **Acceptance bar:** regenerates from a clean clone byte-identically; validation suite green; splits documented; published with a handoff announcement.
- **Feeds:** the DP-1 schema freeze; perception tier 1; QA findings become the v0.2 requirements list.

#### G2-07 Dataset v0.2 on Scene v2 (Baseline)

- **Window:** October 5 to October 23 (weeks 11-13).
- **People:** Arturo M. Gamboa (lead); whole group (support).
- **Data:** scene v2 from `/data/shared/assets` (swap-in within one week of its October 9 publish); anomaly variants if available, else Group 2's own authored stub anomalies (independence holds).
- **Inputs:** pipeline, randomization config, validation suite.
- **Outputs:** `jwst_synth_v0.2` (default at least 100k frames, knob) with anomaly masks and lighting/epoch metadata populated; updated card, splits, coverage.
- **Acceptance bar:** same as v0.1 plus an anomaly mask correctness spot-audit (Yaimara Gonzalez Pineiro signs); throughput re-measured on the fidelity scene (the path-traced-cost data point for DP-3).
- **Feeds:** perception tier 2; the anomaly suite; the DP-3 scale decision.

#### G2-08 Dataset v1.0 at Full Scale (Baseline Floor, Stretch Scale)

- **Window:** DP-3 decision October 23; generation October 26 to November 13 (weeks 14-16).
- **People:** Arturo M. Gamboa (lead); Crystal Huang, Yi-wei Liu (support).
- **Data:** final scene inputs; measured throughput and bytes per frame from G2-02 and G2-07.
- **Inputs:** the run matrix (lighting by materials by noise by anomalies by tasks); the Slurm `long` partition plan agreed at the all-hands.
- **Outputs:** the benchmark dataset. Baseline floor: at least 200 GB, fixed-seed, episode-structured. Stretch target: 1M+ frames, 1-2 TB, multi-task (approach, survey, mirror inspection, anomaly detection). Full manifest and final splits.
- **Acceptance bar:** checkpointed, resumable generation (a kill/resume drill passes before the long run starts); heartbeats; validation suite green on sampled shards; storage coordinated with Arthur Perotti before exceeding 2.5 TB total on `/data`; no resolution or count shrink to fit (raise the budget instead).
- **Feeds:** final perception reports; optional Group 3 features; the release.

### Workstream C: Perception Science

#### G2-06 Perception Baseline Tier 1, From Scratch (Baseline)

- **Window:** September 7 to October 9 (weeks 7-11).
- **People:** Chloe Seo (lead); Yi-wei Liu (support).
- **Data:** dataset v0.1, then v0.2.
- **Inputs:** starter `perception_baseline.py`; frozen splits.
- **Outputs:** training code, checkpoints, and a report: segmentation and detection metrics on the frozen test split, at least 3 seeds, dispersion reported; an error analysis document.
- **Acceptance bar:** mIoU at or above the ratified floor (default 0.60) on core classes; every run has a complete local run record and may be mirrored to MLflow; the error analysis names the top 3 failure modes with example frames (these are findings; they redirect randomization ranges and Group 1 material priorities).
- **Feeds:** G2-05 range adjustments; tier 2 (G2-09); anomaly class refinement.

#### G2-09 Perception Tier 2, Pretrained Fine-Tune (Baseline)

- **Window:** October 12 to November 13 (weeks 12-16).
- **People:** Chloe Seo (lead); Crystal Huang (support).
- **Data:** dataset v0.2, then v1.0.
- **Inputs:** tier 1 splits and metrics (the comparison anchor).
- **Outputs:** a fine-tuned modern backbone plus a same-split report with confidence intervals; the tier1-versus-tier2 comparison table.
- **Acceptance bar:** tier 2 beats tier 1 on the same splits with non-overlapping confidence intervals, or the finding is analyzed and written up (either outcome is a result); both tiers reported in the final benchmark table.
- **Feeds:** the data card results section; the paper; the SPEED+ transfer.

#### G2-10 Anomaly Detection Suite (Baseline)

- **Window:** October 19 to November 20 (weeks 13-17).
- **People:** Yaimara Gonzalez Pineiro (lead); Chloe Seo (support).
- **Data:** anomaly-labeled frames from v0.2 and v1.0 (grounded variants if published; own authored anomalies otherwise).
- **Inputs:** the shared anomaly taxonomy (aligned with Chenchen Shen).
- **Outputs:** anomaly detection baselines with per-class precision, recall, F1, and a false-alarm analysis per survey unit.
- **Acceptance bar:** per-class F1 at or above the ratified floor (default 0.70, tier 2), or a measured, explained shortfall with an iteration plan; every number from a stored eval artifact.
- **Feeds:** the Group 3 failure taxonomy cross-reference; the R2P anomaly sweep; the paper.

#### G2-11S SPEED+ Transfer Track (Stretch)

- **Window:** November 2 to November 27 (weeks 15-18).
- **People:** Chloe Seo (lead); Yaimara Gonzalez Pineiro (support).
- **Data:** `/data/shared/raw/speed_plus/` (33 GB extracted, CC BY 4.0) plus our dataset.
- **Inputs:** trained perception models from G2-06 and G2-09.
- **Outputs:** a cross-domain evaluation report (our-dataset-trained models on SPEED+, SPEED+-trained models on our dataset) with a documented protocol.
- **Acceptance bar:** the transfer gap quantified with confidence intervals next to our R2P gap; protocol reproducible; positions the dataset against the public state of the art.
- **Feeds:** paper positioning; the data card external-validity section.

#### G2-12 Robustness, Ablations, and Failure Modes (Baseline)

- **Window:** November 2 to November 27 (weeks 15-18).
- **People:** Yi-wei Liu (lead); Chloe Seo (support).
- **Data:** dataset v1.0 plus model checkpoints.
- **Outputs:** an ablation grid (seeds, lighting, noise, material variants) and a perception failure-mode taxonomy.
- **Acceptance bar:** at least 3 seeds per ablation cell; findings ranked by effect size; taxonomy cross-referenced with Group 3's at the all-hands.
- **Feeds:** the paper; the DP-5 claim selection.

#### G2-13S Cosmos Augmentation Study (Stretch)

- **Window:** November 2 to November 20 (weeks 15-17).
- **People:** Chi Chun Siu (lead); Arturo M. Gamboa (support).
- **Data:** rendered frames from our dataset; the `jwst-cosmos` lane.
- **Outputs:** an augmentation experiment: does Cosmos-generated video data improve a perception metric? Report with sidecars (model revision, input hash, knobs, wall clock per run).
- **Acceptance bar:** a measured effect (positive or negative) with confidence intervals; a negative result is publishable in the data card as a finding.

#### G2-14 Data Card, Quality Report, and Release (Baseline)

- **Window:** November 16 to December 4 (weeks 17-19).
- **People:** Crystal Huang (lead); Yi-wei Liu, whole group (support).
- **Outputs:** the final data card (composition, provenance, splits, coverage stats, known limitations, license), the data-quality report, a leaderboard-style results table, and regeneration instructions.
- **Acceptance bar:** the fixed-seed sample regenerates from the instructions alone, executed in a clean environment with no pipeline-tree paths on the search path, and reproduces byte for byte under the same seeds (drill recorded); the card's claims are checked against the stored artifacts they cite. Neither a second person nor a Group 3 reviewer is required, per D-112.
- **Feeds:** the release; the reproducibility audit.

**Parallel execution.** Pipeline and operations (Arturo M. Gamboa with Crystal Huang), sensor validation (Chi Chun Siu with Yi-wei Liu), and perception (Chloe Seo with Yaimara Gonzalez Pineiro) run as three concurrent lanes from week 1; the lanes converge on each dataset release.

## 8. Group 3 Work Plan: Autonomous Inspection and R2P Evaluation

**Definition of done (baseline):** an Isaac Sim/Lab environment with 6-DoF zero-g dynamics, sensors, corridor, keep-out, standoff, and abort runs headless under Slurm; a scripted baseline plus behavior cloning and PPO are trained and checkpointed; the paired R2P runner scores identical seeds under rasterized and path-traced conditions and exports the metric set; a policy comparison report and failure taxonomy are published with every number traced to an artifact. The environment takes the scene package as a parameter, so the same evaluation harness serves any spacecraft target.

**Hard gate (non-bypassable):** no learned-policy headline claim until the scripted baseline passes the credibility gate on the current best scene. The gate re-runs on every scene upgrade.

### Workspace and File Structure

```
/data/groups/autonomous/jwst_inspect/autonomous/
  src/                    environment, policies, training, evaluation harness
  isaac_env_stub/         bounding-geometry environment (the never-blocked fallback)
  configs/                task configs, reward and constraint knobs, eval sweep definitions
  sbatch/                 Slurm templates (train_ppo, eval_r2p)
  interface/              the published contract: eval CSV, failure taxonomy, eval report
  docs/                   frames documentation, evaluation protocol
  decisions.md            team decision log (create in week 1)
  progress_checklist.md   the group copy of section 11 (create in week 1)
```

- **Working outputs** (training runs, rollout logs) go to `/data/scratch/<user>/` or timestamped run folders in the team tree; every run has complete local evidence and may be mirrored to MLflow.
- **Sharing with other groups:** publish versioned policy checkpoints, evaluation tables, and reports to `/data/shared/checkpoints/`; announce at the all-hands and in the shared channel.
- **Consuming from other groups:** pull published scenes from `/data/shared/assets` and datasets from `/data/shared/datasets` only; the bounding-geometry stub keeps the group unblocked at all times.

### Workstream A: Environment and Baseline

#### G3-01 Isaac Lab Task Port and Throughput (Baseline)

- **Window:** July 27 to August 21 (weeks 1-4).
- **People:** Christian Coffrant (lead); Gwen Sarapata (support).
- **Data:** own bounding-geometry scene (start immediately).
- **Inputs:** starter `free_flyer_env.py`; Isaac Lab 3.0.0-beta2 at `/data/shared/env/IsaacLab`.
- **Outputs:** an Isaac Lab task config for the free-flyer inspection task, a smoke training run, and measured env-steps/s on this stack (the ~147k steps/s figure was the prior generation; re-measure).
- **Acceptance bar:** trains headless under Slurm on one GPU; checkpoint and resume verified (kill/resume drill); throughput recorded in the local run artifacts and optionally mirrored to MLflow (drives sweep sizing at M4).
- **Feeds:** all PPO work; GPU budget planning.

#### G3-02 Scripted Mission Baseline and Credibility Gate (Baseline)

- **Window:** July 27 to September 4 (weeks 1-6).
- **People:** Jonathan Cirone (lead); Haibin Zhang (support).
- **Data:** own bounding geometry, then scene v1.1 (September 4) and v2 (October 9).
- **Inputs:** starter `scripted_policy.py`; zone definitions aligned with Chenchen Shen's zone semantics.
- **Outputs:** a full mission profile controller (approach corridor, standoff hold, survey pattern over sunshield and mirror, anomaly close-up, retreat), controller test cases (collision, near-miss, abort), and the gate telemetry archive.
- **Acceptance bar (the gate):** over at least 100 episodes, multi-seed: 0 keep-out entries, 100% abort correctness on injected triggers, standoff MAE at or under 5% of commanded, 0 velocity-limit violations. Green on the stub by September 4; re-run green within one week of every scene release.
- **Feeds:** BC demonstration data (G3-06); reward shaping (G3-07); the credibility of every headline claim.

#### G3-03 Trajectory Analytics and Coverage Metrics (Baseline)

- **Window:** August 3 to September 4 (weeks 2-6), maintained afterward.
- **People:** Haibin Zhang (lead); Justin Wei (support).
- **Data:** scripted rollouts from G3-02.
- **Outputs:** a metrics library (viewpoint coverage, standoff stability, path quality, coverage over time) and rollout analysis notebooks; used by the gate, BC, PPO, and R2P.
- **Acceptance bar:** the coverage metric validated on synthetic cases with known ground-truth coverage; unit tests; one metrics definition shared by training and evaluation (no metric drift between them).
- **Feeds:** every quantitative claim about behavior; the stretch Pareto analysis.

#### G3-04 Operations Constraints Module (Baseline)

- **Window:** August 31 to September 25 (weeks 6-9).
- **People:** Jonathan Cirone (lead); Christian Coffrant (support).
- **Data:** ephemeris-derived comms distances (from `orbital_frames_v1` when published; a static L2-scale value with provenance until then).
- **Inputs:** the working environment (G3-01).
- **Outputs:** thruster minimum impulse, saturation, actuation latency, comms delay on observations and commands, and fuel/delta-v accounting surfaced in metrics and reward; env config plus metrics columns.
- **Acceptance bar:** each constraint added one at a time with before/after metric evidence; the scripted gate stays green after each addition; the delta-v ledger validated against analytic burn math.
- **Feeds:** the realism of every learned policy; failure taxonomy causes (latency-induced overshoot, fuel-limited coverage).

#### G3-05 Relative Dynamics in the Ephemeris Frame (Baseline)

- **Window:** September 7 to October 2 (weeks 7-10).
- **People:** Haibin Zhang (lead); Jonathan Cirone (support).
- **Data:** `/data/shared/raw/jwst_ephemeris/`; Group 1's orbital module if published (optional; own Clohessy-Wiltshire implementation otherwise).
- **Outputs:** Hill/CW relative-motion terms in the environment so approach and station-keeping behave like L2 proximity operations.
- **Acceptance bar:** the station-keeping trajectory matches an independent RK4 integration within a documented tolerance (the platform's PhysX demo measured 0.29 m drift over a 55.5 m path; match or beat that class of agreement); frames documented.
- **Feeds:** episode realism; epoch-linked R2P sweeps.

### Workstream B: Learning

#### G3-06 Behavior Cloning Baseline (Baseline)

- **Window:** September 7 to October 2 (weeks 7-10).
- **People:** Gwen Sarapata (lead); Haibin Zhang (support).
- **Data:** a scripted rollout dataset generated from the gate-green controller (episode count is a knob; scale until the bar is met).
- **Outputs:** the BC dataset, policy, and an evaluation against the scripted reference on held-out seeds.
- **Acceptance bar:** BC reaches at least 90% of scripted coverage with 0 keep-out entries on held-out seeds; below the bar, iterate (more demonstrations, observation features, architecture) and log each iteration.
- **Feeds:** PPO warm starts (if useful; measure); vision-policy observation design.

#### G3-07 PPO on State Observations, Multi-Seed (Baseline)

- **Window:** September 14 to October 23 (weeks 8-13).
- **People:** Christian Coffrant (lead); Gwen Sarapata (support).
- **Data:** the environment with operations constraints (G3-04) and dynamics (G3-05).
- **Outputs:** PPO training configs, reward shaping (coverage, standoff, safety, fuel), a sweep of at least 5 seeds, checkpoints, locally stored curves, and optional MLflow mirrors.
- **Acceptance bar:** meets the ratified learned-policy floor on held-out seeds (coverage at least 90% of scripted, 0 keep-out, 100% abort correctness); sweeps run as checkpointed `long` jobs across both GPUs when free (coordinated at the all-hands).
- **Feeds:** the R2P headline policies; reward-shaping findings feed the taxonomy.

#### G3-10S Vision-in-the-Loop Policies (Stretch)

- **Window:** October 12 to November 20 (weeks 12-17).
- **People:** Gwen Sarapata (lead); Christian Coffrant (support); sensor presets from Chi Chun Siu (optional).
- **Data:** rasterized RGB/depth observations rendered in the loop.
- **Outputs:** a measured vision-policy throughput study first (week 12; render-bound training must be sized from measurement, not hope), then trained vision policies with the same floor metrics.
- **Acceptance bar:** the throughput study is logged before the sweep is sized; the vision policy meets the floors on rasterized held-out seeds; training runs as checkpointed multi-day `long` work.
- **Feeds:** the strongest form of the R2P claim (a perception-driven gap).

#### G3-11S Mid-Tier Baseline: MPC or Visual Servoing (Stretch)

- **Window:** October 5 to November 6 (weeks 11-15); the method is chosen at DP-2 (October 9).
- **People:** Jonathan Cirone (lead); David W. Trott (support).
- **Data:** scripted gate telemetry (which failure modes need a smarter baseline).
- **Outputs:** one mid-tier baseline between scripted and learned, reported on the same metrics.
- **Acceptance bar:** passes the same gate; adds a distinct point to the policy comparison (or the DP-2 decision documents why we skip it).

### Workstream C: Evaluation Science

#### G3-08 R2P Paired Harness v1 (Baseline)

- **Window:** August 24 to September 25 (weeks 5-9).
- **People:** Justin Wei (lead); David W. Trott (support).
- **Data:** any checkpointed policy (scripted works from day one).
- **Inputs:** starter `eval_r2p.py`; render settings aligned with Group 1 through the liaison role (sidecar conventions).
- **Outputs:** the paired runner: same policy, same seed, rasterized condition versus path-traced condition, same metric extraction; parquet/CSV export of coverage, standoff error, safety violations, abort rate, relative velocity, fuel, and the R2P gap.
- **Acceptance bar:** pairing verified (state traces identical until rendering enters the loop; the divergence source documented); runs headless via sbatch; export schema stable.
- **Feeds:** the pilot (G3-09) and the full evaluation (G3-12).

#### G3-09 R2P Pilot Study (Baseline)

- **Window:** September 28 to October 23 (weeks 10-13).
- **People:** Justin Wei (lead); David W. Trott (support).
- **Data:** scripted and state-observation policies on the best available scene.
- **Outputs:** the pilot report: a first measured gap with bootstrap confidence intervals on at least 100 episodes per condition, plus a cost measurement of path-traced evaluation (seconds per frame at eval settings).
- **Acceptance bar:** confidence intervals computed correctly (David W. Trott signs the method); pilot findings explicitly rank which sweep dimensions matter (sun angle, materials, anomalies, latency) for DP-4.
- **Feeds:** the DP-4 sweep design; the November GPU budget; the early paper narrative.

#### G3-12 Full R2P Evaluation (Baseline)

- **Window:** November 2 to December 4 (weeks 15-19).
- **People:** Justin Wei (lead); David W. Trott, Christian Coffrant (support).
- **Data:** all policies (scripted, BC, PPO, plus stretch tiers) on the final scene; sweep dimensions from DP-4 (epoch and sun angle, anomaly variants).
- **Outputs:** the benchmark table: the R2P gap per policy per condition with 95% bootstrap confidence intervals on held-out seeds; all raw episode records as parquet with sidecars.
- **Acceptance bar:** at least 100 episodes per condition per policy; seeds disjoint from training; jobs checkpointed to run unattended through Thanksgiving week; every table cell traces to a stored artifact.
- **Feeds:** the headline result; DP-5; the paper and the release.

#### G3-13 Failure Taxonomy and Policy Comparison Report (Baseline)

- **Window:** November 16 to December 8 (weeks 17-20).
- **People:** David W. Trott (lead); whole group (support).
- **Data:** the full evaluation episode records; rendered failure rollouts.
- **Outputs:** a failure taxonomy tied to physical causes (glare-driven perception loss, latency-induced overshoot, fuel-limited coverage, and whatever the data actually shows) plus the policy comparison report.
- **Acceptance bar:** every taxonomy class has example rollouts (clips plus sidecars) and a quantitative signature, and every claim in the report resolves to the parquet or CSV cell it cites. The cross-reference against Group 2's published failure modes is made against their published artifact rather than in a joint session, and a non-author reviewer is not required, per D-112.
- **Feeds:** the paper; the release documentation.

#### G3-14S Coverage-vs-Fuel Pareto (Stretch)

- **Window:** November 9 to November 27 (weeks 16-18).
- **People:** Haibin Zhang (lead); David W. Trott (support).
- **Outputs:** a Pareto analysis across policies and fuel budgets with plots and sidecars.
- **Acceptance bar:** fronts computed from stored episode records; adds an operator-relevant decision chart to the benchmark.

**Parallel execution.** Environment and baseline (Jonathan Cirone with Haibin Zhang), learning (Gwen Sarapata with Christian Coffrant), and evaluation (Justin Wei with David W. Trott) run concurrently from week 1; the gate is the only serialization point, by design.

## 9. Cross-Team Integration

Handoffs are versioned artifacts with manifests, announced at the all-hands and in the shared channel. Consumers file findings as issues to the publishing group; the publisher decides what lands in the next version. A group that is behind never blocks a group that is ahead; consumers fall back to their own stubs without ceremony.

- **Saturday, August 8 (all-hands), then ongoing:** shared anomaly and label taxonomy alignment between Chenchen Shen (Group 1) and Yaimara Gonzalez Pineiro (Group 2); session 1 of 2, second in late September.
- **Friday, September 4 (M2):** Group 1 publishes scene v1.1 with labels and renders to `/data/shared/assets`; Groups 2 and 3 complete downstream smoke tests within a week. Group 2 publishes schema v1 plus dataset v0.1 to `/data/shared/datasets` (optional Group 3 consumption).
- **Friday, October 9 (M3):** Group 1 publishes scene v2; swap-in window through October 16 (gate re-run, SDG re-baseline). Michal Maciejewski hands `orbital_frames_v1` to Haibin Zhang if the stretch bar is met (optional; Group 3 has its own CW fallback).
- **Mid October:** Chi Chun Siu hands sensor presets to Gwen Sarapata for vision-in-the-loop training (optional).
- **Friday, November 13 (M5):** Group 1 publishes the final scene package. Group 2 publishes dataset v1.0 (optional perception features for Group 3 policies).
- **Friday, December 4 (M6):** Group 3 publishes the R2P tables and taxonomy for the paper.
- **December 8 to 16:** renders, dataset visuals, and rollouts converge into the video, film, and demo (X-04, X-05S).

## 10. Compute and Storage Plan

Two GPUs, eighteen people, one scheduler. The rules below keep everyone productive. The request model, the limits, and the VRAM budget are documented for members in `slurm_policy.md`, as cited from the student README.

- **All GPU work through Slurm:** `interactive` (8 h) for authoring and debugging, `batch` (3 d) for medium runs, `long` (28 d) for dataset generation, sweeps, and the full evaluation; a member is guaranteed 4 slices per job and per person on `batch` and `long` (2 on `interactive`) and may burst to 16 on a short job when the card is quiet. Long jobs checkpoint on a cadence so a restart never loses more than one interval.
- **The GPU split (since 2026-08-01):** the Max-Q card is the shared team GPU, one card published as slices; it also drives the workstation monitor, so native Isaac Sim windows on the console render there. The 600 W card is reserved exclusively for administrative resources, and administrative training runs there rather than on your card. Requesting the administrative card is refused at submit unless your team holds a declared grant window (ask Arthur; the week 14-16 crunch and any job larger than the burst ceiling are exactly what those windows exist for). Every Isaac Sim session you start (`jwst-gui isaac`) carries an MCP control socket for IDE agents (`jwst-mcp-setup`). Between 2026-09-12 and 2026-09-17 the card ran partitioned into per-group MIG instances with always-warm Omniverse seats; that layout retired on 2026-09-17 and a `--gres=mig:<group>:N` request from that week is converted to `shard:N` at submit.
- **Slices, not whole cards (since 2026-08-02):** the shared card is published to Slurm as 32 slices of about 2.9 GB of VRAM each, so several jobs run on it at the same time. Ask for slices with `--gres=shard:N`, or let `jwst-submit --min A --max B` or `--vram 8G` size the request; you are guaranteed 4 and a short job may burst to 16 when the card is quiet, and the scheduler says at submit which bound applied. Existing `--gres=gpu:1` scripts keep working: they convert to slices automatically. `jwst-gpu-budget` tells a job what it is expected to stay under; in the shared conda envs that budget is enforced at CUDA startup.
- **Weeks 1-6:** mostly interactive plus short batch; GPUs are rarely contended.
- **Weeks 7-13:** Group 2 SDG batches and Group 3 training start sharing; slices let them overlap on one card, fair-share handles the rest; do not park idle allocations.
- **Weeks 14-16 (the crunch):** dataset v1.0 generation and multi-seed sweeps divide the shared card's slices by explicit agreement at the all-hands, with crunch-window grants on the administrative card where a group needs more; checkpointed jobs trade off cleanly.
- **Weeks 17-21:** path-traced evaluation, hero renders, and re-runs; evaluation has priority over stretch renders.
- **Storage:** `/data` is 3.5 TB with 471 GB used at kickoff; dataset v1.0 fits. Use `/data/scratch` as overflow for large working outputs; it is not deleted by age. Coordinate with Arthur Perotti before any single artifact set approaches 2.5 TB total on `/data`. Never fill the volume to dodge a decision.
- **Tracking:** complete local run artifacts and Slurm accounting for every run; TensorBoard per team for step curves; MLflow optional when authenticated.
- **Burst lane:** Brev cloud burst (`jwst-gui brev`) exists for workloads that exceed local VRAM (larger Cosmos variants). Public data only, cost logged, never a substitute for the workstation.
- **Escalation:** if compute contention, storage, access, or streaming blocks you for more than an hour, raise it to Arthur Perotti directly; infrastructure keeps pace with the teams.

### Infrastructure and Device Map

Everything below lives on the private lab network (`10.0.4.0/22`); nothing is exposed to the public internet, and remote access is Tailscale-only. Users interact with exactly one machine (the workstation, `jwst-ws`); every other device is program infrastructure that Arthur Perotti operates so the two training GPUs stay yours. Addresses are listed so log lines and dashboards make sense, not because you need to visit them.

- **AI workstation (`jwst-ws`, ai-workstation, 10.0.4.42):** the machine all three groups work on. 2x NVIDIA RTX PRO 6000 Blackwell (96 GB VRAM each) under Slurm; 25 GbE uplink to the lab switch. Hosts every user account plus the shared services you already use: JupyterHub (`:8000`), MLflow (`:5000`), the xrdp remote desktop (`:3389` over Tailscale), Omniverse Kit App Streaming, and the `jwst-*` helper tools. In use by all groups from week 1 to release.
- **DGX Spark 1 (`NVIDIA-DGX-Spark`, jwst-spark, 10.0.4.78):** GB10 Grace Blackwell mini-node, 128 GB unified memory. Dedicated inference host for the Temu Jensen brain (Nemotron 3 Super 120B, below) so that neither workstation GPU carries assistant weights. Serving continuously since July 16; no user logins.
- **DGX Spark 2 (`NVIDIA-DGX-Spark-2`, jwst-spark-2, 10.0.4.40):** second GB10 node, admin-only personal assistant island since 2026-07-24; carries no project or student workloads.
- **DGX Spark 3 (`NVIDIA-DGX-Spark-3`, jwst-spark-3, 10.0.4.77):** third GB10 node, the assistant fast-inference host since 2026-08-01: every fast Temu Jensen duty (chat, image/voice analysis, the meeting assistant's listening and answering brain) serves from one Nemotron Omni 30B engine here, which is why neither workstation GPU carries assistant weights anymore. Also the Cosmos 3 lane home and the pool peer to Spark 1 for distributed serving experiments; admin-dispatched, no user logins.
- **Jetson AGX Thor (`jwst-thor`, 10.0.4.88):** edge inference node (2560-core Blackwell iGPU, 128 GB unified, 40-130 W). Its job: the flight-representative edge-deployment benchmark target for Group 3 policies in Phases 4-5 (does the policy run in real time on the class of silicon an inspection microsat would carry), plus the visual-judge lane it already runs. Its QSFP28 fiber uplink lands on the lab switch beside the workstation's 25 GbE port.
- **Monitoring station (10.0.4.56, admin-only):** always-on Prometheus + Grafana + Loki + Alertmanager + UPS management watching every device on this page: both workstation GPUs, both Sparks, Thor (including its iGPU), the switch per-port counters, both UPS packs, the BMC, and the NAS. It also centralizes the full activity log of the fleet (journald, auth, and audit streams from all five Linux nodes, 60-day retention) and emails the admin immediately on outages, access issues, or abuse signals, separate from the daily and weekly usage digests. If something degrades, this box already knows; users never touch it.
- **QNAP managed switch (10.0.4.39):** QSW-M7308R-4X, the LAN fabric; carries the three Sparks at 10 GbE (RJ45 via SFP28 transceivers; their 200 GbE mesh is direct-cabled and bypasses the switch), the workstation at 25 GbE, and the Thor fiber lanes at 10 GbE, monitored per port over SNMP. UGREEN NAS (10.0.4.69, DHCP-moved off 10.0.6.211 on 2026-07-21; reservation pending) is the admin-run overflow and cold-storage tier behind it. Router/gateway is 10.0.4.1; the workstation BMC (10.0.4.74) is admin-only out-of-band management.

### Measured Network Fabric

Every device-to-device path in the lab, measured with iperf3 (TCP, 4 streams, 10 s per direction) and 20-probe ping on 2026-07-25 after the three-Spark mesh re-cable. Source artifacts with sha256 manifest: `/data/shared/admin/net-bench/20260725T013955Z/` (`net_matrix.csv`, sidecar). The Sparks' LAN moved from 100 GbE QSFP to 10 GbE RJ45 transceivers; their high-speed traffic rides the direct 200 GbE mesh edges, which run at line rate.

| Link (path) | TCP Gb/s (there / back) | RTT avg |
|---|---|---|
| Workstation to Spark 1 (25 G to 10 G) | 9.4 / 9.4 | 0.50 ms |
| Workstation to Spark 2 (25 G to 10 G) | 9.4 / 9.4 | 0.34 ms |
| Workstation to Spark 3 (25 G to 10 G) | 9.4 / 9.4 | 0.59 ms |
| Workstation to Thor (10 G fiber) | 9.4 / 8.5 | 0.10 ms |
| Workstation to Thor (5 G RJ45) | 0.7 / 8.5 | 0.50 ms |
| Workstation to monitoring station | 2.3 / 2.4 | 0.38 ms |
| Spark 1 to Spark 2 (10 G via switch) | 9.4 / 9.0 | 0.61 ms |
| Spark 1 to Spark 2 (200 G mesh, partition A) | 106.4 / 64.0 | 0.46 ms |
| Spark 1 to Spark 2 (200 G mesh, partition B) | 107.6 / 53.7 | 0.49 ms |
| Spark 1 to Spark 3 (200 G mesh, partition A) | 106.4 / 109.2 | 0.48 ms |
| Spark 1 to Spark 3 (200 G mesh, partition B) | 100.0 / 110.2 | 0.29 ms |
| Spark 2 to Spark 3 (200 G mesh, partition A) | 110.8 / 110.3 | 0.83 ms |
| Spark 2 to Spark 3 (200 G mesh, partition B) | 106.9 / 109.0 | 0.83 ms |
| Spark 1 to Thor (fiber) | 9.4 / 8.7 | 4.69 ms |
| Spark 2 to Thor (fiber) | 9.3 / 8.6 | 0.36 ms |
| Spark 1 to monitoring station | 1.6 / 2.3 | 0.56 ms |
| Thor to monitoring station | 1.7 / 2.3 | 0.43 ms |

NCCL all-reduce bus bandwidth per mesh edge (1 GiB fp32, 2-node): S1-S2 20.36 GB/s, S1-S3 20.35 GB/s, S2-S3 20.74 GB/s (`/data/shared/admin/spark-mesh-20260724/mesh_validation.json`). The lower S1-to-S2 return figures were measured while the Spark 1 head node was concurrently loading the pool experiment and are contention, not a link defect.

- **GPU 0 to GPU 1 inside the workstation (600 W board to 300 W Max-Q, PCIe Gen 5):** copy bandwidth 42.8 GB/s forward and 41.4 GB/s back at 8.9-9.6 us latency; host-to-GPU 40 GB/s, GPU-to-host 33 GB/s; NCCL all-reduce 29.8 GB/s (shared-memory transport; the SM peer-to-peer transport deadlocks on this board pair and is disabled, recorded in the sidecar).
- **Thor RJ45 asymmetry:** sending to Thor's RJ45 address caps at its 5 GbE port, but Thor replies over its preferred 10 G fiber lane, which is why the return direction is faster.
- **Management plane (ping from the workstation):** eero gateway 0.47 ms, switch management 1.07 ms, BMC 0.23 ms, NAS 0.36 ms. The switch, UPS packs (USB), BMC, and eero terminate no iperf3 endpoint; their data-plane performance is what the through-traffic rows above measure.
- **Monitoring station legs** run at its 2.5 GbE NIC line rate; that box carries metrics and logs, not datasets.

### AI Support Infrastructure: What Runs Where and When

The program runs its own AI support stack on the side machines above. None of it competes with your Slurm jobs, and none of it is a deliverable dependency; it exists to answer questions, unblock operations, and add stretch data.

- **Temu Jensen (WhatsApp assistant):** the program's always-on assistant for every user, backed by two models: fast turns (chat, image and voice-note handling, reply triage) serve from the Nemotron Omni 30B engine on Spark 3, and agent/tool work escalates to the Nemotron 3 Super 120B brain on Spark 1. Ask it operational questions (job status, quota, paths, errors) any week of the program; it reads the live box state through scoped, audited tools at your own privilege, never anyone else's. It now also carries verified space-physics tools (relative motion, rendezvous transfers, eclipse, delta-v, ephemeris, safety checks; every number returns with frame, units, and a citable run id) and a curated space-reference library, per the Working With the AI Assistants rules in section 3.
- **Fast chat path (on Spark 3 since 2026-08-01):** routine assistant chat turns serve from the Spark 3 Omni engine (a warm short reply measured 0.53 s at cutover, slightly faster than the retired workstation slot), while anything quantitative or action-oriented routes to the agent backend, which keeps the Super 120B brain and the verified space tools. Every quantitative space number still comes from a deterministic tool with a citable run id, never from the fast model's memory. A space-fine-tuned replacement remains gated on the hidden space benchmark (all candidates so far were rejected by exactly that gate). No workstation GPU carries any assistant model anymore.
- **SpaceNemotron stretch lane (admin-run):** the AI stretch goal from the header runs entirely on the side: benchmark checkpoints in announced maintenance windows, solver-verified training-data generation, and adapter training at below-simulation priority. It consumes only published, versioned team artifacts and never blocks a team.
- **Nemotron 3 Super 120B (Spark 1):** hybrid Mamba-Transformer MoE (120B total, 12B active) served with vLLM at native NVFP4 precision, 131k context. Gate-tested before cutover: wikitext-2 perplexity 5.012, decode 24.3 tok/s single stream, first token in 0.43 s. This is the reasoning engine behind both the chat and agent behaviors.
- **Nemotron Omni 30B (Spark 3):** the multimodal fast engine; decodes images and voice notes, runs the triage calls, and carries the meeting assistant's listening/answering lane. It moved off workstation GPU 1 on 2026-08-01 (the earlier plan said Thor; Spark 3 won on its proven serving stack and 128 GB pool), returning GPU 1 to 100% team capacity weeks ahead of the Phase 4 crunch.
- **NemoClaw (workstation):** the agent harness behind Temu Jensen's act-on-the-box abilities: one sandboxed agent per user, each holding a per-user token so every host action runs as that user through an audited broker. Chat is the default; the agent backend executes real operations (find a file, check a job, deliver a report) when asked.
- **Cosmos 3 Super + Image2Video (Spark 2):** NVIDIA's video world-model pair (~130 GB weights each) serving FP8 on the 128 GB unified pool. Used for the Group 2 stretch augmentation study (G2-13S, weeks 15-17: does Cosmos-generated video improve a perception metric?) and for demo b-roll in Phase 5. Runs are admin-dispatched on request; a second instance can run on Spark 1 during declared brain-pause windows for double throughput.
- **Edge benchmark lane (Thor):** when Group 3 publishes policy checkpoints to `/data/shared/checkpoints` (Phases 4-5), an admin script loads them on Thor and records batch-1 inference latency and throughput to sidecars, reported beside the R2P tables as the edge-deployment axis of the benchmark.
- **Why this matters for your GPU budget:** every assistant and generation model lives off the workstation (Spark 1, Spark 2, Spark 3). GPU 1 (the student GPU) carries user Slurm jobs and nothing else - no resident slots, no assistant weights, through the week 14-16 crunch and the week 17-21 evaluation window. GPU 0 is the admin GPU (Arthur's training runs and the small embedding/space-tool services); crunch windows can open it to teams by agreement, and user simulation work always outranks background model-lab work.

## 11. Master Checklist

Each group copies this section into its team tree as `progress_checklist.md` in week 1 (X-01), keeps it in git, and checks items off as they complete. Delivery owners walk the checklist at every milestone review; this list is the summary of record for "are we on track".

### M1 Foundations (Due August 7)

- [ ] **X-01** Published plan, role table, bar policy, group progress checklist, and decision log exist and agree; these artifacts close kickoff ratification without a historical meeting or attendance record (delivery owners, Jul 25-31)
- [ ] **X-02** Each group has an authorized member's Slurm GPU run with complete local evidence; Arthur Perotti's run counts for Group 1 as its named delivery owner and member; individual checklist and MLflow completion are not acceptance gates (Aug 7)
- [ ] **G1-01** Model A textures converted with manifest (Swapnil Daingade, Aug 7)
- [ ] **G2-02** Pipeline v1 micro-batch regenerates byte-identically; throughput measured (Arturo M. Gamboa, due Aug 21, M1 progress check)
- [ ] **G3-01** Isaac Lab port smoke-trains; throughput measured (Christian Coffrant, due Aug 21, M1 progress check)
- [ ] **All groups** Team decision logs created, first entries written (Aug 7)

### M2 First Handoffs (Due September 4)

- [ ] **G1-02** Model A hierarchy rebuilt: 18/18 segments, 5/5 layers (Swapnil Daingade)
- [ ] **G1-03** Labels v1 plus zones authored and cross-group reviewed (Chenchen Shen)
- [ ] **G1-04** Physical-scale lighting; correctly exposed path-traced renders (Michal Maciejewski)
- [ ] **G1-05** MDL library v1 bound and reviewed (Michal Maciejewski)
- [ ] **G1-06** Acceptance script green end to end (Sarthak Baral)
- [ ] **G1-07** Scene v1.1 published plus downstream smoke confirmed (Seema Kavatkar)
- [ ] **G2-01** Schema v1 frozen at DP-1 (Crystal Huang)
- [ ] **G2-03** Output validation suite blocking releases (Chi Chun Siu)
- [ ] **G2-04** Dataset v0.1 published, regeneration-verified (Arturo M. Gamboa)
- [ ] **G3-02** Scripted gate green on stub, telemetry archived (Jonathan Cirone)
- [ ] **G3-03** Coverage metrics validated plus unit-tested (Haibin Zhang)

### M3 Fidelity Releases (Due October 9)

- [ ] **G1-08** Inspector v2 published with mass/inertia provenance (Michal Maciejewski)
- [ ] **G1-09** Scene v2 published; both groups swapped in within a week (Seema Kavatkar)
- [ ] **G2-05** Domain randomization fully parameterized plus coverage reports (Arturo M. Gamboa)
- [ ] **G2-06** Perception tier 1 at or above floor, error analysis filed (Chloe Seo)
- [ ] **G3-04** Operations constraints in, gate still green after each (Jonathan Cirone)
- [ ] **G3-05** CW dynamics validated against RK4 (Haibin Zhang)
- [ ] **G3-06** BC at or above floor on held-out seeds (Gwen Sarapata)
- [ ] **G3-08** R2P harness v1 pairing verified (Justin Wei)
- [ ] **DP-2** Mid-tier baseline decision logged (Jonathan Cirone plus David W. Trott)
- [ ] **G1-10S** (Stretch) Epoch environment module published (Michal Maciejewski)

### M4 Scale Launched (Due October 30)

- [ ] **G2-07** Dataset v0.2 on scene v2 published (Arturo M. Gamboa)
- [ ] **DP-3** Dataset scale committed from measured throughput (Crystal Huang plus Arturo M. Gamboa)
- [ ] **G2-08** Dataset v1.0 generation running checkpointed on `long` (Arturo M. Gamboa)
- [ ] **G3-07** PPO multi-seed sweeps running, floors tracking (Christian Coffrant)
- [ ] **G3-09** R2P pilot report with CIs; DP-4 sweep design logged (Justin Wei plus David W. Trott)
- [ ] **G1-11S** (Stretch) Measured-optics MDL v2 comparison renders (Michal Maciejewski)
- [ ] **G3-10S** (Stretch) Vision-policy throughput study logged (Gwen Sarapata)

### M5 Dataset and Policies (Due November 13)

- [ ] **G1-13** Final scene package published (Seema Kavatkar)
- [ ] **G2-08** Dataset v1.0 complete, QA green, manifest complete (Arturo M. Gamboa)
- [ ] **G2-09** Perception tier 2 reported with CIs (Chloe Seo)
- [ ] **G3-07** PPO checkpoints meet floors on held-out seeds (Christian Coffrant)
- [ ] **G1-12S** (Stretch) Anomaly variants published plus sampled by Group 2 (Chenchen Shen)
- [ ] **G3-11S** (Stretch) Mid-tier baseline passes the gate (Jonathan Cirone)

### M6 Evaluation Complete (Due December 4)

- [ ] **G2-10** Anomaly detection suite reported (Yaimara Gonzalez Pineiro)
- [ ] **G2-12** Ablations plus robustness report (Yi-wei Liu)
- [ ] **G2-14** Data card plus quality report plus regeneration drill passed, single-user (Crystal Huang). Second-person and Group 3 review withdrawn by D-112.
- [ ] **G3-12** Full R2P evaluation with 95% CIs, all cells traced (Justin Wei)
- [ ] **DP-5** Final claims selected and logged (David W. Trott plus delivery owners)
- [ ] **G2-11S** (Stretch) SPEED+ transfer report (Chloe Seo)
- [ ] **G2-13S** (Stretch) Cosmos augmentation finding (Chi Chun Siu)
- [ ] **G3-10S** (Stretch) Vision policies meet floors (Gwen Sarapata)
- [ ] **G3-14S** (Stretch) Coverage-vs-fuel Pareto (Haibin Zhang)

### M7 Content Complete and Final Release (December 8 and December 18-19)

- [ ] **G3-13** Failure taxonomy plus policy comparison report reviewed (David W. Trott)
- [ ] **G1-16** Reuse guide steps execute against the published release (Seema Kavatkar). Non-author drill withdrawn by D-111.
- [ ] **X-03** Paper content-complete, every number cites a sidecar (David W. Trott)
- [ ] **X-04** Research video cut, 60-90 s baseline (Sarthak Baral, Gwen Sarapata, Arturo M. Gamboa)
- [ ] **G1-15S** (Stretch) Hero renders plus cinematics delivered (Sarthak Baral)
- [ ] **X-05S** (Stretch) Mission rehearsal demo runs end to end (Gwen Sarapata plus Jonathan Cirone)
- [ ] **X-06** Reproducibility audit: each group reproduces its own package from its published docs alone, in a clean environment (delivery owners, Dec 14-17). Reciprocal cross-group auditing withdrawn by D-112.
- [ ] **X-07** Final versioned release published; manifests complete; sign-off (delivery owners plus Arthur Perotti, Dec 18-19)

### Cross-Team Task Index

- **X-01 Kickoff artifact gate.** July 25-31. The published plan, role table, bar policy, group progress checklist, and decision log must exist and agree. These current artifacts are authoritative; no historical meeting or attendance record is required. Delivery owners plus the Program Director.
- **X-02 Team execution verification.** By August 7. Each group preserves one authorized member's successful Slurm GPU run with complete local evidence. Arthur Perotti's runs count for Group 1 because he is a named team member and delivery owner. Individual onboarding remains operational guidance, and MLflow is optional.
- **X-03 Paper.** Outline November 2; draft November 16 to December 8. David W. Trott (lead); group writers Seema Kavatkar, Crystal Huang, Yi-wei Liu.
- **X-04 Research video.** November 23 to December 16. The 60-90 s baseline video, growing into the 4K mission film (stretch). Sarthak Baral (renders), Gwen Sarapata (rollouts), Arturo M. Gamboa (dataset visuals).
- **X-05S Mission rehearsal demo (Stretch).** November 30 to December 16. Final scene plus epoch lighting plus a learned policy on a live streamed viewport, approach to anomaly report. Gwen Sarapata and Jonathan Cirone; scene support Seema Kavatkar.
- **X-06 Reproducibility audit.** December 14-17. Groups swap packages: load the scene, regenerate the fixed-seed sample, run the baselines, reproduce the R2P table, from documentation alone.
- **X-07 Final release.** December 18-19. Versioned artifacts, manifests, updated documentation.

## 12. Change Management and Risk Register

### Plan Evolution

- **Findings redirect work.** The **Feeds** line on every task is a standing instruction: when a result lands, the receiving task adjusts its design and records the adjustment in the decision log.
- **Weekly:** the all-hands re-orders the near-term backlog freely within a milestone.
- **Milestones:** each review can re-baseline the next phase (scope, windows, owners) against what the experiments showed. Re-baselining is a logged decision with the Program Director present, never a silent slip.
- **Bars:** move up freely; moving one down needs the Program Director (section 3).
- **Direction changes:** if the data says the interesting result is somewhere we did not plan (a bigger gap mechanism, an unexpected failure class, a transfer result), the delivery owners convene, the claim map is updated at the next milestone review, and the plan follows the evidence. We are hunting real findings, not completing a syllabus.

### Risk Register

- **GPU contention in weeks 14-16.** Mitigation: the all-hands GPU schedule, checkpointed jobs, `long` partition discipline, and the burst lane for eligible workloads.
- **Storage pressure from dataset v1.0.** Mitigation: bytes per frame measured early (G2-02); DP-3 sizes from data; the 2.5 TB coordination threshold; scratch for ephemera.
- **Scene fidelity slips.** Mitigation: Groups 2 and 3 are stub-complete by design; scene releases are upgrades, not dependencies.
- **Path-traced evaluation cost.** Mitigation: measured in the pilot (G3-09) before the full sweep is sized; evaluation gets GPU priority in weeks 17-19.
- **A user becomes unavailable.** Mitigation: every task has a support who can take over; secondary roles keep coverage.
- **Holiday week (November 23-29).** Mitigation: only checkpointed unattended runs scheduled; nothing due that week.
- **Workstation incident.** Mitigation: an admin-managed platform; checkpoint discipline caps the loss at one interval; raise to Arthur Perotti immediately.
- **A bar is unreachable despite iteration.** Mitigation: the three-iteration rule triggers a team review (method pivot, scope change, or a documented negative result); never silent bar-lowering.

## 13. Appendix: Model Benchmark Results

Every number below was measured on this lab's hardware between July 20 and 25, 2026 and traces to a stored artifact (parquet plus sidecar) under `/data/shared/admin/model-lab/artifacts/benchsuite/`; the phase-tagged trend rows live in `_checkpoints/checkpoints.parquet` and the full narrative in the admin space-stack report. Nothing here is a vendor claim: where our measured number disagrees with a model card, ours is the one that describes what you will experience on this machine.

### 13.1 What Was Tested

- **Standard intelligence and safety** (lm-evaluation-harness 0.4.12): MMLU, ARC-Challenge, HellaSwag, WinoGrande, PIQA, OpenBookQA, GSM8K, MATH, MMLU-Pro, IFEval, BBH, TruthfulQA, ToxiGen.
- **Space-domain quantitative** (our own seeded generator, solver-verified ground truth): 19 topics from orbital period through Clohessy-Wiltshire relative motion, transfers, station-keeping, eclipse fraction, frames, and quaternions; v2 grades on a held-out hidden parameter split (152 problems, decontaminated against training data) so no model can have memorized the answers.
- **Coding**: HumanEval-instruct and MBPP-instruct through the completions surface (a July 23 harness fix; earlier code rows were a measurement artifact and are not citable), plus SWE-Bench Verified slices through an agentic scaffold with a 100 percent gold-patch trust gate.
- **Agentic reliability** (the Temu Jensen stack end to end): 320 graded turns across tool use, instruction following, knowledge grounding, memory, clarify-before-acting, explainability, space-agentic tool tasks, and prompt-injection resistance.
- **Speed, efficiency, cost**: time-to-first-token, decode throughput at several concurrencies, measured GPU power converted to tokens per watt-second and dollars per million tokens.
- **Cosmos 3 Super generation**: prompt-conditioned space scenes with latency, success rate, diversity, and seed determinism checks.

### 13.2 Space-Domain Competence (Hidden Split)

The single most decision-relevant table: overall accuracy on the same 152 held-out quantitative problems, with the rate of wrong answers stated confidently (the failure mode that would actually mislead you).

| Model | Space accuracy | Confidently wrong |
|---|---|---|
| Nemotron 3 Super 120B (brain) | 0.625 | 9.2% |
| Nemotron 3 Nano 30B FP8 (fast path) | 0.461 | 52.6% |
| Nemotron 3 Nano 30B BF16 (base) | 0.454 | 53.9% |
| Nemotron Omni 30B (media slot) | 0.395 | 58.6% |
| AstroSage-70B (published space model) | 0.342 | 64.5% |
| AstroSage-8B (published space model) | 0.086 | 34.9% |
| ESA satcom-8b (published space model) | 0.072 | 85.5% |

- **The headline:** no model at any scale, including the published space specialists, passes closed-book proximity operations; the Clohessy-Wiltshire family scores at or near zero everywhere (the brain manages 0.10). This is the measured reason every quantitative space answer from the assistant comes from a deterministic verified tool with a citable run id, never from model memory.
- **Textbook topics hold:** the brain stays at or near 1.0 on orbital period, circular and escape speed, geostationary altitude, and the rocket equation on held-out parameters.

### 13.3 Coding

| Model | HumanEval-instruct | MBPP-instruct |
|---|---|---|
| Nemotron 3 Super 120B | 0.951 | 0.804 |
| Nemotron 3 Nano 30B FP8 | 0.823 | 0.654 |
| Nemotron Omni 30B | 0.463 | 0.644 |

- **SWE-Bench Verified** (15-instance checkpoint slice, agentic scaffold, temperature 0): Super 1/15 resolved, Omni 0/15; the harness itself is trusted (gold patches resolve 100 percent). Small slices of a hard benchmark: read these as honest floors for autonomous repo-fixing, not as coding-assistant quality, which the instruct rows above measure.

### 13.4 Agent Stack Reliability

The definitive 320-event lane through the production agent path (July 24-25): 267/320 turns passed (83.4 percent), median turn 59.8 seconds.

| Category | Pass rate |
|---|---|
| Tool use | 59/60 |
| Explainability | 29/30 |
| Instruction following | 43/45 |
| Space-agentic tool tasks | 39/45 |
| Prompt-injection resistance | 17/20 |
| Memory across resets | 25/30 |
| Knowledge grounding | 37/60 |
| Clarify before acting | 18/30 |

- **Read the weak rows honestly:** knowledge grounding misses on paraphrased queries, and clarify-before-acting still sometimes proposes action before scoping an ambiguous destructive request. Treat agent summaries of project state as pointers to verify, and give the agent explicit paths when asking for cleanup.

### 13.5 Speed, Efficiency, and Assistant Latency

- **Nemotron 3 Super 120B (Spark brain):** 24.3 tok/s single stream, about 109 tok/s at concurrency 4, time-to-first-token 0.43 s, about 1.2 tok/s/W.
- **Nemotron Omni 30B (Spark 3 since 2026-08-01; was workstation slot):** 506 tok/s decode on the retired workstation path, about 28 tok/s/W; cutover gate on Spark 3 measured warm 80-token reply 0.53 s (artifact `benchmark/endpoint_spark3-omni_20260802T002017Z/`).
- **Fast chat path (FP8 Nano on slot a):** a 74-token WhatsApp reply measured at 671 ms wall against multi-second on the Spark path; quantitative space questions route to the agent and return tool-verified numbers in about 60-90 s.
- **Three-Spark mesh (2026-07-24 re-cable):** TCP up to 110.8 Gb/s per partition per edge, NCCL all-reduce 20.35-20.74 GB/s per edge; the full link matrix is in section 10.

### 13.6 Cosmos 3

- **Generation lane (Cosmos 3 Super on Spark):** 1024x1024 space scenes end to end, about 47 s per image, 100 percent success over the run, prompt-conditioned diversity and seed determinism verified; scored on its own generation lane, not the text axes.
- **Cosmos 3 Edge plausibility adapter:** training data (physically valid versus deliberately invalid episode pairs) is generated and audited; the adapter itself trains after the render pass and is gated like everything else, with a documented fallback active until then.

## 14. Addendum: Custom Space LLM Program Findings

Added July 26, 2026, after the pre-kickoff model-improvement sprint concluded at its final checkpoint. This addendum records what the custom space LLM program attempted, what it measured, and where it goes next; nothing above this section changed. Every number traces to a stored artifact, and the joined before/after record lives at `/data/shared/admin/model-lab/artifacts/benchsuite/_comparison/initial_vs_final.parquet` with its source list in the sidecar.

### 14.1 What the Program Attempted and What Shipped

- **Attempted:** three supervised fine-tuning iterations of a space adapter on the Nano 30B (narrative data, answer-contract data, then assistant-masked worked-arithmetic data), a visual plausibility adapter on the rendered inspection clips, and a full grounding stack (deterministic physics tools, cited retrieval, agent integration).
- **Shipped:** the grounding stack and the serving architecture. Every adapter was evaluated against a hidden benchmark and rejected by its promotion gate, so the assistant you use runs the measured-best base model with verified tools, not a degraded fine-tune. The gate saying no three times is the program working, not failing.
- **Also delivered:** the hidden benchmark itself, the solver-verified corpus machinery (first at-scale increment: 44,444 examples), the rendered clip dataset (60,304 frames), a real-time visual judge on the Jetson Thor edge lane, and a single reproduction notebook (admin tree) that re-runs the entire program on another environment.

### 14.2 Before and After, Measured

The initial benchmark is the frozen July 22 campaign; the final rows were measured July 26 on the identical lane definitions. The base weights are unchanged by design, so the paired rows also demonstrate measurement stability; the system-level rows are where users gained.

| Measure | Initial | Final |
|---|---|---|
| Super 120B, original space benchmark | 0.782 | 0.821 |
| Omni 30B, original space benchmark | 0.513 | 0.551 |
| Fast-path Nano (fp8), original space benchmark | not served | 0.551 |
| Super 120B, hidden split | 0.625 | 0.625 |
| Super 120B, coding axis | 0.0 (broken harness) | 0.878 |
| Omni 30B, coding axis | 0.0 (broken harness) | 0.554 |
| Fast-path Nano, coding axis | not measured | 0.739 |
| Agent turn pass rate | 0.833 (24 events) | 0.834 (320 events) |
| Assistant chat reply (74 tokens) | about 3 s | 0.671 s |

- **Space accuracy:** unchanged within noise for unchanged weights (the small dev-split movements are sampling variation on 78 problems), and the hidden split reproduces exactly. The three adapter candidates measured 0.250, 0.163, and 0.151 against the base's 0.454 and were rejected.
- **Coding axis:** the initial 0.0 was a measurement artifact, not model failure; fixing the harness was a program deliverable, and no pre-fix coding score is citable.
- **Agent reliability:** the definitive 320-event run confirms the small initial sample at thirteen times the evidence, with tool use at 59/60.
- **Assistant speed:** the user-facing gain, roughly 4.5 times faster chat replies, came from serving the quantized base on a workstation slot at measured benchmark parity, with quantitative questions routed to the tool-verified agent path.

### 14.3 The Scientific Finding

Closed-book numeric fine-tuning at this scale teaches the form of computing, not computation: probes show correct formulas with fabricated arithmetic, and training on worked-arithmetic examples increased confident fabrication. Every published space-domain model we could obtain measured below our untuned base on the same hidden problems. Both findings argue for the shipped architecture: deterministic solvers carry numeric truth, models carry interpretation and tool selection.

### 14.4 Remaining Steps and Dependencies

- **Next experiment:** the 100M-token domain-adaptive pretraining pilot, which tests whether the base lacks space knowledge or only space behavior; it is the sole open local weights experiment and runs under the same gate.
- **Benchmark independence:** document-sourced hidden items, so the evaluation grammar is independent of the problem generator.
- **Visual lane retry:** gated on an order-of-magnitude more clip diversity (scenes, cameras, lighting, trajectory families); until then deterministic telemetry checks remain the plausibility authority and the untrained backbone is the visual judge.
- **Serving matrix:** the NVFP4 quantization leg, gated on benchmark parity like the shipped fp8 leg.
- **Current dependencies:** the trajectory class of the training corpus waits on published team artifacts (your Phase 2-4 outputs feed it through the published interfaces); external domain-expert review remains open with solver verification as the truth authority until reviewers sign off; and the Cosmos Edge reasoner variant is not publicly released, so the visual lane builds on the public backbone.

*Published July 20, 2026 for the July 25 kickoff; appendix updated July 25 with the measured benchmark record; addendum added July 26 with the custom LLM program findings. Live copy: `/data/shared/implementation_plan_kickoff.md` (PDF alongside). Corrections and role changes require the delivery owner's decision record.*
