# JWST-Inspect

A reproducible, research-grade benchmark for autonomous spacecraft inspection,
built in NVIDIA Omniverse with the James Webb Space Telescope as the target.
NVIDIA-sponsored Harvard Extension School graduate capstone; three independent
teams; one shared AI workstation built around two RTX PRO 6000 Blackwell GPUs,
one of which is the shared team card every member job runs on.

![JWST and inspector microsat, RTX path-traced](assets/_workstation/screenshots/hero_render_4k_pathtraced.png)

*Above: the detailed NASA JWST model and the inspector microsat over a real
16k all-sky star map, rendered with RTX path tracing on this workstation
(3840x2160, Omniverse RTX renderer). Everything in this README was run on the
box and is reproducible by you.*

This README is the whole practical guide: where everything is, which tool to
use when, and how to run and see it - on the command line and in the GUI.

---

## 1. What you are building

The research question: can inspection policies trained in fast rasterized
simulation stay reliable when evaluated under RTX path-traced rendering,
specular spacecraft materials, sensor noise, latency, and standoff safety
constraints? Three standalone deliverables, one per team, integrated only
through published interfaces so no team waits on another:

- Group 1 - Digital Twin and Asset Benchmark: the reusable JWST OpenUSD scene,
  inspector microsat, materials, semantic labels, safety zones, validation
  renders.
- Group 2 - Synthetic Data and Perception Benchmark: the Replicator data
  pipeline, labeled dataset, data card, perception baselines.
- Group 3 - Autonomous Inspection and R2P Evaluation: the Isaac Sim/Lab
  environment, scripted + learned policies, and the rasterized-to-path-traced
  evaluation.

The full picture - what each team consumes from the shared raw data, what it
builds, what it publishes read-only for the others, and where the optional
integrations and the showcase convergence sit:

![Team independence and workflow: shared data in, published artifacts out](assets/_workstation/diagrams/teams_independant_workflow.png)

Solid arrows are hard dependencies (each team only depends on the shared data
and its own work); dashed arrows are optional pluggable upgrades another team
can adopt when published. No dashed arrow ever blocks a deliverable.

### Timeline and deadlines

The schedule authority is the team alignment document, `/data/shared/docs/project_alignment.md` (PDF beside it; a `project_alignment.md` link sits at your group root). It is the north star for scope, task cards, handoffs, and dates for all three groups; where any earlier plan disagrees on dates, it wins. Review and accept it by **Sep 20, 2026**.

FINAL DELIVERY: the published asset, dataset/model, and autonomy/evaluation packages plus paper, video, and documentation ship by **Dec 10, 2026** (X-07, 17:00 Pacific). Nothing is scheduled into 2027.

The dated integration gates (section 6 of the alignment document):

- Sep 25, 2026: specifications, protocols, and the scripted credibility gate frozen.
- Oct 2, 2026: physics and measurement evidence complete for the production pilot.
- Oct 9, 2026 (M3): fidelity scene release and the learned sensor-conditioned inspection pilot.
- Oct 16, 2026: the same specification works through all groups.
- Oct 23, 2026 (M4): scientific content candidate fixed; full generation and seed campaigns underway.
- Nov 6, 2026: final scene, dataset, and splits frozen; later changes are critical fixes only.
- Nov 13, 2026 (M5): checkpoints and benchmark protocol frozen.
- Nov 16 to 27, 2026: locked evaluation, checkpointed across Thanksgiving.
- Nov 30, 2026 (M6): results and claims freeze.
- Dec 4, 2026 (M7): paper, video, and documentation content complete.
- Dec 7 to 9, 2026: clean reproduction and release verification.
- Dec 10, 2026: final versioned release.

Your own work is in your group's plan section of the alignment document (section 13 Group 1, section 14 Group 2, section 15 Group 3) as task cards with owner, dates, dependencies, goal, deliverables, acceptance, and handoff; Temu Notion mirrors them.

---

## 2. Connect to the workstation

You reach exactly one machine, `jwst-ws`, over Tailscale. You get SSH,
JupyterHub, Temu Colab, Omniverse streaming, the MLflow dashboard, and Temu
Notion - nothing else.

One time: install Tailscale and sign in with the account the admin invited to
the tailnet; put the SSH private key the admin gave you in `~/.ssh/`. Then:

```bash
# macOS / Linux
ssh -i ~/.ssh/<your-key> <username>@jwst-ws
# Windows (PowerShell)
ssh -i $env:USERPROFILE\.ssh\<your-key> <username>@jwst-ws
passwd            # on first login, set your JupyterHub password
```

- JupyterHub (browser): http://jwst-ws:8000 (or run `jhub` on the workstation)
- Temu Colab (shared notebooks, live cursors, Temu Jensen): double-click the Temu Colab desktop icon, or run `temu-colab` (section 7.2)
- Git Temu (the project's source forge): double-click the Git Temu desktop icon, or run `git-temu`; the site is http://jwst-ws.tail95855c.ts.net:3970 (section 17)
- MLflow experiment tracking (browser): http://jwst-ws:5000
- Temu Notion (project boards, timelines, Temu Jensen): double-click the Temu Notion desktop icon, or run `temu-notion`; the site is http://jwst-ws:8800 (section 15)
- Omniverse GUI: streamed over WebRTC (section 9)
- Digital Twin demo (the Demo Day scenes): double-click the Digital Twin Demo desktop icon, or run `digital-twin-demo` (section 9.7)

Git Temu, Temu Colab, and Temu Notion all sign you in as the Linux account you are already using. There is no second password. Each command prints a one-time link; a desktop session opens it, a VS Code / Cursor / JetBrains remote terminal opens it on your laptop, and over plain SSH you paste it into the browser on your laptop. `git-temu` prints the link with the workstation's full tailnet name and repeats it by numeric address underneath, so one of the two opens in any browser signed into the tailnet. Sections 7.2, 15, and 17 show what each app looks like and the first things to click.

That one password is your JupyterHub, MLflow and remote-desktop password. SSH
does not use it at all; SSH is key-only.

**Forgot it, or never set one?** You have two ways to fix it yourself, no admin
needed. On the workstation (SSH is key-only, so you can always log in by key even
without the password), run `sudo jwst-passwd`: it resets the login password for
your own account only, either one you choose at the prompt or a strong one with
`sudo jwst-passwd --random`. `passwd` cannot help here because it asks for the
password you lost; `jwst-passwd` does not. Or, send Temu Jensen a direct message
on WhatsApp and ask him to reset it: he verifies who you are from your phone
number, sets a new one for your own account, and gives it to you in that chat.
Ask him in a direct message, never in the group: he refuses to put a password
where other people can read it. Either way, once you are back in you can run
`passwd` to pick your own. Both only ever touch your own account; anything else
about accounts or access is still the admin's.

If `jwst-ws` does not resolve, Tailscale is off or your login is not in the ACL
yet - ask the admin. Browsers are stricter than SSH about short names: some skip
the tailnet search domain, so a `http://jwst-ws:<port>` address that works in a
terminal can fail in a browser tab. The full name
`http://jwst-ws.tail95855c.ts.net:<port>` resolves anywhere Tailscale is signed
in and works for every port on this page. No SSH client at all? You can do almost everything from a
browser: open JupyterHub (http://jwst-ws:8000), then New > Terminal for a full
shell on the box. Section 9 shows how to launch the GUI that way too.

**Laptop VS Code or Cursor:** do not Remote-SSH straight at `jwst-ws` and expect that session to hold a GPU, a notebook `job_id`, or to stay up with no job. A kernel name such as `jwst-dt` is a conda environment, not a Slurm job. Start or attach a job from the starting point you are actually in (JupyterHub, a shell, or the editor): section 6.1.

---

## 3. Project structure: where everything lives and what goes where

Everything you use is under `/data`. Your home has shortcuts to it, so `ls ~`
already shows the shared areas. The tree below also says what each folder is for
and what you should put there as you start building.

```
/data/
  shared/                     shared applications and files for all three groups
    raw/                      public NASA/STScI data (read-only) - see section 5
    assets/                   Group 1 PUBLISHES here: jwst_inspect_scene_v1.usd,
                              materials (MDL), semantic_labels.json, validation_renders/
    datasets/                 Group 2 PUBLISHES here: synthetic dataset, data_card.md, schema
    checkpoints/              Group 3 PUBLISHES here: policy checkpoints (.pt), R2P eval CSVs
    containers/               the 3 GPU container images (Isaac Sim, Isaac Lab, Composer)
    env/                      shared conda envs + the Isaac Lab source tree
  groups/
    digital_twin/  benchmark/  autonomous/     one per team; YOUR team's entrance
      <your team's published source>          read-only, installed by the publisher when a
                              pull request merges (section 17); Digital Twin materializes it
                              at this root, the other two reach it through source/
      SOURCE_GENERATION.json  the exact canonical commit this published copy reflects
      records/  agent_logs/  decisions.md     retained evidence and live group logs
      runs/ + caches          runtime output beside the source, never in git
  scratch/                    overflow for large working outputs; kept until you delete it, held to your quota, never age-cleaned
/home/<you>/                  your private home (0700) - notebooks, keys, your clone ~/jwst_inspect
```

Group work lives under `/data/groups/<your team>`. Shared applications and published files live under `/data/shared`. Helper commands (`jhub`, `jwst-gui`, `jwst-gpucheck`, `jwst-vscode`, `temu-notion`, `git-temu`) are on your `PATH`.

What goes where when you build:

- Your day-to-day code and notebooks: your personal clone `~/jwst_inspect`
  under `<your team>/src/`, pushed as topic branches and merged through a
  reviewed pull request (section 17). Private scratch work can live anywhere
  in `~`.
- Anything another team needs from you: publish a stable copy into your
  `<team>/interface/` in git and, for the big artifacts, into the matching
  `/data/shared/` area (`assets/`, `datasets/`, `checkpoints/`) - the shared
  assets tree through `jwst-asset-publish` (17.6). Others read those, never
  your working `src/`.
- Large intermediate files (renders in progress, raw rollouts, dataset shards
  mid-generation): `/data/scratch/<you>/` - overflow when `/data` is tight, held to your quota, not deleted by age.
- Run outputs (training state, TensorBoard, rollouts): `~/team/runs/` - beside
  the published source, never inside your clone.
- Never put big outputs in your home or in git; respect the quotas.

Home shortcuts (created for you):

| Shortcut | Points to | Use for |
|---|---|---|
| `~/team` | `/data/groups/<your team>` | your group's workstreams |
| `~/teams` | `/data/groups` | read other teams' work |
| `~/data` | `/data/shared/raw` | the public datasets |
| `~/shared` | `/data/shared` | shared applications and published files |
| `~/scratch` | `/data/scratch` | overflow for large working outputs |

Write source and run jobs from `~/jwst_inspect` (your clone) plus your `~` and `/data/scratch`. `~/team` is your group's entrance: the published source there is read-only, so read it, do not edit it, and do not run over it. Run outputs may go in `~/team/runs/`. You can read every other team's work but not overwrite it. Raw data is read-only for everyone.

---

## 4. The NVIDIA stack: which tool when

Four NVIDIA technologies sit in one stack. You rarely pick just one - they
compose - but each has a job, and knowing which one you are in keeps you from
fighting the wrong tool.

![NVIDIA simulation stack](assets/_workstation/screenshots/nvidia_stack_comparison.png)

| Tool | What it is | Reach for it when | Team | CLI or UI |
|---|---|---|---|---|
| OpenUSD | The scene file format (`.usd/.usdc/.usdz`) that describes geometry, materials, cameras, lights | You are defining or inspecting the scene, labels, coordinate frames | G1 (all read) | both (`jwst-usd` env; Composer UI) |
| Omniverse RTX | The renderer (rasterized + path-traced) and the streaming layer that shows any of the below | You need pixels: validation renders, hero images, the live viewport | all | UI (streamed) + headless renders |
| PhysX | The physics engine inside Isaac Sim (rigid bodies, forces, collisions, zero-g) | You need real dynamics: 6-DoF motion, thrusters, keep-out collisions, orbital relative motion | G3 (G1 for mass props) | both |
| Isaac Sim | The robotics simulator: loads USD, runs PhysX, simulates sensors (RGB/depth/LiDAR/IMU), hosts Replicator | You are building the environment, sensors, or generating data | G2, G3 | both |
| Isaac Lab | The reinforcement-learning framework built on Isaac Sim (task configs, vectorized envs, RL algorithms) | You are training or evaluating a learned policy | G3 | CLI (view live in UI) |
| Cosmos 3 | NVIDIA's world foundation model; Nano runs locally on GPU slices | You want generated inspection video / SDG augmentation from a rendered frame (`jwst-cosmos`, section 13.5) | G2 | CLI |
| Brev | NVIDIA's GPU cloud burst lane | The local GPUs are not enough (e.g. Cosmos Super); see `jwst-gui brev` (section 6) | all (logged) | CLI |

How they stack, and how work flows through them:

```mermaid
flowchart TB
  usd["OpenUSD scene (.usd) - Group 1"]
  physx["PhysX physics - dynamics"]
  isaac["Isaac Sim - sensors + Replicator"]
  lab["Isaac Lab - RL training - Group 3"]
  rtx["Omniverse RTX - render + stream"]
  data["Synthetic dataset - Group 2"]
  usd --> physx --> isaac --> lab
  isaac --> data
  usd --> rtx
  isaac --> rtx
  lab --> rtx
```

Rule of thumb: author and inspect scenes in Omniverse USD Composer; build
environments, sensors, and synthetic data in Isaac Sim; train policies with
Isaac Lab; let PhysX handle the physics inside Isaac Sim; and use the Omniverse
RTX renderer (real-time to author, path-traced for final images) whenever you
need to see or export pixels.

---

## 5. The data (all in `/data/shared/raw`, every file in `manifest.csv`)

`manifest.csv` records bytes, sha256, source URL, and retrieved-at for every
file. Sizes below are what is on the box now.

The tree is frozen and read-only to everyone, including the admin's own login: root owns it, directories are `0555` and files `0444`, a sha256 of every file in it is kept outside the tree, and a daily job re-hashes the whole 150 GB against that baseline and fails loudly on any difference. Read it, copy from it, never plan to write into it. If you need something added or corrected, ask Arthur; the change goes through an audited unlock, re-download and re-freeze so the manifest and the baseline stay true. Write your own outputs to your team directory or `$HOME`, and copy a raw file to your scratch space before you modify it.

| Folder | What it is | Size | How to use it |
|---|---|---|---|
| `jwst_geometry/` | NASA JWST CAD: detailed model A (`model_a/`, Maya source + real gold/sunshield textures + the recovered shading network JSON, plus a ready `nasa-jwst-model-a.usdc` and its `textures/` sidecar), light model B GLB seed, 3D-print STL/USDZ kit | 540 MB | Group 1 target geometry; open the `.usdc` directly in Isaac Sim / Composer |
| `jwst_ephemeris/` | Real JPL Horizons JWST state vectors (sun- and earth-centered, 2022-2026, 6 h steps) | 4 MB | Orbital mechanics: L2 halo, sun vector per epoch, comms distance. Load with pandas |
| `env_lighting/` | Deep Star Maps 2020 (8k/16k EXR), TSIS-1 solar spectrum, measured Au/Al/Si optical constants | 820 MB | Dome/star backgrounds, physical sun, MDL material grounding |
| `jwst_imagery_fits/` | 137 JWST MIRI + NIRCam calibrated images (NGC 3132, WR 140, SMACS, Stephan's Quintet) | 6.0 GB | Background layers, filter-to-color, perception context. Load with astropy |
| `ifu_cubes/` | 23 MIRI MRS IFU spectral cubes | 3.0 GB | Volumetric backgrounds (FITS to VDB to USD) |
| `speed_plus/` | Stanford SPEED+ spacecraft pose benchmark (synthetic + hardware-in-the-loop), CC BY 4.0 | 16 GB (33 GB extracted) | Group 2 synthetic-to-real domain-gap transfer track |
| `inspector_refs/` | JWST commissioning report (incl. the real C3 micrometeoroid strike) + inspector heritage refs | 13 MB | Anomaly classes, inspector design |

Loading examples:

```python
# FITS image (env: jwst-astro)
from astropy.io import fits
hdul = fits.open("/data/shared/raw/jwst_imagery_fits/ngc3132/"
                 "hlsp_jwst-ero_jwst_miri_ngc3132_f770w_v1_i2d.fits")
sci = hdul["SCI"].data                      # 2D calibrated image, MJy/sr

# Ephemeris (env: jwst-base or jwst-astro)
import pandas as pd
eph = pd.read_csv("/data/shared/raw/jwst_ephemeris/"
                  "jwst_horizons_vectors_sun_2022-01-01_2026-12-31_6h.csv")
# columns: datetime_jd, datetime_str, x,y,z (au), vx,vy,vz, range, ...

# USD stage (env: jwst-usd, or inside the Isaac Sim container)
from pxr import Usd
stage = Usd.Stage.Open("/data/shared/raw/jwst_geometry/model_a/nasa-jwst-model-a.usdc")
```

Copy that stage somewhere and take its `textures/` folder with it: the world background is a `DomeLight` at `/root/env_light` pointing at `./textures/color_0C0C0C.exr`, a 1x1 solid-color EXR the Blender exporter writes so Hydra renderers resolve cleanly, and leaving it behind makes every consumer log an unresolved asset. `UsdUtils.ComputeAllDependencies` on the stage should report 1 resolved asset and 0 unresolved. That name is the scene-linear value scaled by 255 and truncated, so `0C` is 12/255 and not an sRGB swatch.

The real gold and sunshield maps are the Maya IFF files in `model_a/src/sourceimages/`. Which map belongs on which surface is not a guessing game: `model_a/shading_network_model_a.json` holds the assignment read straight out of the Maya scene, 46 shading groups with their images per shader input and their 1,541 mesh memberships, and the exporter kept the Maya names so materials and meshes join to the stage by prim name. Read that before inferring anything from a file name. Both artifacts regenerate from the NASA sources alone: `data/rebuild_jwst_model_a_usd.py` rebuilds the stage plus its sidecar from the GLB, and `data/recover_maya_shading_network.py` rebuilds the JSON from the Maya scene.

The synthetic benchmark dataset is generated by Group 2 with Replicator (not
downloaded); it lands in `/data/shared/datasets/`.

The same raw data (except the two largest sets, SPEED+ and the IFU cubes,
which exceed the git budget) is mirrored in `data/` of the canonical monorepo
together with `manifest.csv` and a fetch script for the excluded sets, so the
full data picture travels with the repo. On the box, always read from
`/data/shared/raw`. Details: [data/README.md](data/README.md).

---

## 6. Slurm: how to run GPU work, and which partition when

All GPU work goes through Slurm, and this is no longer a request: **the GPU
devices are closed to login sessions by the kernel**, so a bare `python
train.py` in your terminal or your IDE fails immediately with a CUDA error
instead of quietly competing with scheduled jobs. Everything else about your
session is untouched - editors, CPU work, the desktop. `srun` runs now and
attaches to your terminal; `sbatch` submits a script that keeps running after
you disconnect. If you hit that CUDA error, run `jwst-gpucheck`: it says in
plain language what happened and how to get an allocation.

The team GPU is scheduled in **slices**, not whole cards. The shared card is
published as 32 slices of about 2.9 GB each; you ask for slices with
`--gres=shard:N`, `jwst-submit --status` prints the live slice budget, and
`jwst-gpu-budget` prints what your grant buys, so read the numbers there.
Several people's jobs run at the same time, so you are no longer waiting for
someone else's run to finish before yours starts. The other RTX PRO 6000 is
reserved for administrative work; anyone who needs it for long training can ask Arthur for a GPU pass ([section 6.7](#67-borrowing-the-admin-gpu-with-a-pass)). A job that will hold the
GPU for hours carries a sizing record first (`jwst-gpu-preflight --help`; GPU
parallelism guide, section 13).

**You may hold up to 6 slices, in one job or across parallel jobs,** on every member partition (`interactive`, `batch`, `long`), from `sbatch`, `srun`, `jwst-submit`, JupyterHub and Temu Colab. Any count from 1 to 6 is valid (3 or 5 slices is a perfectly normal request), a job asking for 6 or fewer gets them as soon as they are free with no burst conditions and no approval step, and your running jobs together hold at most 6, so a job that would take you past 6 waits for one of yours to finish. The default when you do not name a count is 2 slices. You may run up to 12 jobs at once and queue up to 24 per partition. `jwst-submit --vram 8G` converts gigabytes into slices for you. Full rules in `slurm_policy.md` section 5.

Your existing `--gres=gpu:1` scripts still work: they are converted to slices
automatically and tell you so at submit time. The card is one shared 32-slice
pool and drives the workstation monitor, so native Isaac Sim windows on the
console run there.

**The approval gate is in observe mode.** It records the verdict it would give a request outside the everyday envelope (2 slices or fewer, 8 CPUs or fewer, 32 GB or less, 8 hours or less, on `interactive` or `batch`) and holds nothing; you will be told before it starts enforcing. Full details in section 6 of `slurm_policy.md`.

The full reference, including the limits, the VRAM budget, leftover host-process reset, and what to do when a job will not start, is `slurm_policy.md`.

The full implementation guide for batching, data-loader workers, single-job task parallelism, job arrays, Replicator pipelines, measured bottleneck diagnosis, the September 3 incident, and evidence required for more slices is [GPU_parallelism.md](GPU_parallelism.md). Read it before adding a worker, launching a second job, or assuming low GPU memory means unused compute capacity.

**Leftover processes without a Slurm job are reset after 60 minutes.** A VS Code or Cursor remote server, a kernel started outside JupyterHub, or an idle editor SSH session is stopped, and your laptop is not allowed to bring it back until you have a Slurm job or the hold expires. SFTP and WinSCP stay. A running job (JupyterHub counts) is enough to stay connected; it is not enough to give the editor a GPU. Use `jwst-vscode` when the editor session itself needs slices (section 6.1). Details in sections 16 and 17 of `slurm_policy.md`.

| Partition | Limit | Use it for |
|---|---|---|
| `interactive` | <= 8 h, up to 6 slices | debugging, a quick render, a GPU shell, JupyterHub GPU notebooks |
| `batch` (default) | <= 3 days, up to 6 slices | a full dataset shard, a medium training run, validation renders |
| `long` | <= 28 days, up to 6 slices | multi-week training, the full synthetic dataset, big sweeps |

Every member partition allows up to 6 slices per job, and a person's running jobs hold at most 6 slices between them. JupyterHub, Temu Colab and `jwst-vscode alloc` default to 2 slices (sections 9 and 17 of `slurm_policy.md`).

```bash
sinfo                                            # partitions + node state
squeue                                           # the whole queue
squeue -u $USER                                  # just your jobs
jwst-submit --status                             # slices free right now, and your holdings
srun -p interactive --gres=shard:2 nvidia-smi -L # grab 2 slices, list the GPU, exit
srun -p interactive --gres=shard:2 --pty bash    # interactive GPU shell (exit releases it)
jwst-submit --min 1 --max 4 sbatch job.sbatch    # size the request to what is free
jwst-submit --vram 8G sbatch job.sbatch          # ask in gigabytes; it picks the slices
jwst-gpu-budget                                  # this job's VRAM budget and torch fraction
jwst-gpucheck                                    # can I see the GPU, and if not, why not
sbatch ~/jwst_inspect/<team>/sbatch/<job>.sbatch   # submit a long job (survives disconnect)
jwst-vscode alloc                                # hold a 2-slice interactive job for the editor
jwst-vscode alloc --shards=4 --partition=batch   # 4 slices (Digital Twin week GPU stages)
jwst-vscode alloc --attach                       # reuse JupyterHub or another running job
jwst-vscode config                               # print the laptop Host jwst-ws-code block
jwst-vscode release                              # free a job named vscode
scancel <jobid>                                  # cancel your job
sacct -j <jobid> --format=JobID,Elapsed,MaxRSS,State,AllocTRES   # what a finished job used
```

When to use which: debugging or a one-off < a few hours -> `interactive`; a run
you will wait on but that fits in a few days -> `batch`; anything multi-day or
that must survive a disconnect -> `sbatch` on `long`. Do not hold an
`interactive` GPU shell open for days; submit it instead.

Ask for the slices your job actually needs. A smaller request starts sooner, goes
through without review, and leaves room for your teammates. Size your cores and
memory honestly too - that is where nearly all the measured waste is, and a job
asking for 24 cores it will not use is the one that gets right-sized.

Your VRAM budget is now enforced rather than merely documented: in the shared
conda envs, PyTorch is capped at your slice budget automatically, so a job that
overruns gets a clean `OutOfMemoryError` of its own instead of starving a
teammate's job. Ask for more slices when you need more memory; that is the
correct response, not something to avoid.

**The card is one shared pool, and the scheduler does the routing.** `jwst-gui status` names the device mode in its header (`device mode shard`). You never name a GPU: `--gres=shard:N`, `--gres=gpu:1`, or `jwst-submit --vram ...` all land on the shared team card, `CUDA_VISIBLE_DEVICES` is set for you on every launch path including containers and notebooks, and `nvidia-smi -L` inside a job lists every card in the box while your compute and memory budget are the slices you were granted. CPU jobs (`--partition=cpu`) are unaffected by any of this. A job bigger than the burst allows is a window: `bigslice` or `wholegpu` on the shared card, all granted by the admin (`slurm_policy.md` section 12), or the whole admin card with a GPU pass ([section 6.7](#67-borrowing-the-admin-gpu-with-a-pass)).

You may see a harmless `gres_devices ... none were set` line in a GPU job's output; it is a known cosmetic artifact of the slice accounting and does not affect your job.

### 6.1 Start and Attach a Job

A kernel name (`jwst-dt`, `jwst-base`, `jwst-astro`, `jwst-usd`, `jwst-rl`) is a conda environment. It is not a Slurm job. Notebooks that print `job_id` read `SLURM_JOB_ID` from the kernel process. If that process started on a login session, the kernel runs and `job_id` is still `absent`. Cursor and VS Code follow the same Remote-SSH steps.

**Check first, from any shell:**

```bash
echo $SLURM_JOB_ID          # a number means this shell is inside a job; empty means it is not
squeue -u $USER             # every job you hold right now
jwst-vscode status          # the vscode-named allocation, if any
jwst-vscode                 # status plus the laptop SSH block
```

**Two SSH hosts, two different processes:**

- **`jwst-ws` (port 22):** login session. No GPU. No `SLURM_JOB_ID`. A VS Code or Cursor Remote-SSH server started here is leftover host use. After an hour with no Slurm job on your account it is reset, which the laptop reports as a disconnect. Reconnect without a job is refused for another hour. Typing in the editor does not count as activity.
- **`jwst-ws-code` (port 2224):** every remote command, including the editor server, its terminals, and its notebook kernels, runs inside a Slurm job. `echo $SLURM_JOB_ID` prints a number. The leftover reaper does not treat that server as leftover.

`jwst-ws-code` is an SSH Host alias, not DNS. `ping jwst-ws-code` fails. On the workstation the alias already exists. On the laptop you must add the block below once.

#### Pick Your Starting Point

Jump to the recipe that matches where you are now. You do not have to read them in order.

- **Browser only, no SSH:** [JupyterHub Only](#jupyterhub-only)
- **SSH or a JupyterHub terminal, no editor:** [Shell Only](#shell-only)
- **VS Code or Cursor, nothing running, notebook must show `job_id`:** [Editor Needs a Job ID and GPU](#editor-needs-a-job-id-and-gpu)
- **VS Code or Cursor, edit files, GPU work in a terminal or JupyterHub:** [Editor for Editing Only](#editor-for-editing-only)
- **Editor already on `jwst-ws`, `job_id` absent:** [Editor Already on jwst-ws](#editor-already-on-jwst-ws)
- **JupyterHub already running, open that job in the editor:** [Attach the Editor to JupyterHub](#attach-the-editor-to-jupyterhub)
- **JupyterHub already running, extra shell:** [Attach a Shell to JupyterHub](#attach-a-shell-to-jupyterhub)
- **`srun` or `sbatch` already running, open it in the editor:** [Attach the Editor to Srun or Sbatch](#attach-the-editor-to-srun-or-sbatch)
- **This shell already has `SLURM_JOB_ID`:** [Already Inside a Job](#already-inside-a-job)
- **Editor already on `jwst-ws-code`:** [Already on jwst-ws-code](#already-on-jwst-ws-code)
- **Laptop dropped or leftover reset:** [After a Disconnect](#after-a-disconnect)
- **`squeue` shows more than one job:** [Two Jobs Already Running](#two-jobs-already-running)
- **Cells print BLOCKED for VRAM:** [The Grant Is Too Small](#the-grant-is-too-small)
- **Isaac Sim, Composer, or a streamed GUI:** [Streamed GUI Apps](#streamed-gui-apps)
- **WinSCP or SFTP only:** [File Transfer Only](#file-transfer-only)
- **Done for the day:** [Release](#release)

#### One-Time Laptop SSH Block

Keep `Host jwst-ws`. Replace only `Host jwst-ws-code`. A `jwst-ws-code` block that contains `RemoteCommand` or `RequestTTY` is the old broken one.

Edit `~/.ssh/config` (Windows OpenSSH: `C:\Users\<you>\.ssh\config`):

```
Host jwst-ws
  HostName jwst-ws
  User <your-username>
  IdentityFile ~/.ssh/<your-key>
  ServerAliveInterval 30
  ServerAliveCountMax 12

Host jwst-ws-code
  HostName jwst-ws
  User <your-username>
  Port 2224
  IdentityFile ~/.ssh/<your-key>
  ServerAliveInterval 30
  ServerAliveCountMax 12
```

`Port 2224` is required on `jwst-ws-code` only. Do not add `RemoteCommand`. Do not add `RequestTTY force`. `jwst-ws` stays on port 22 and does not get a Port line. Laptop editor User setting: `"remote.SSH.useLocalServer": true`. Print the same block from a workstation shell with `jwst-vscode config`.

Before opening the editor, from the laptop (PowerShell or Terminal), not from an already-open workstation shell:

```bash
ssh jwst-ws-code
echo $SLURM_JOB_ID
```

Expected: `jwst-vscode: reusing job ... state=RUNNING`, then a number. If this fails, fix the laptop SSH config before Connect to Host.

On the workstation the alias is already defined. After `jwst-vscode alloc`, `ssh jwst-ws-code` from a normal `jwst-ws` login drops you into that job. That hop does not configure the laptop.

#### Size the Grant

Default `jwst-vscode alloc` is 2 slices, 4 CPUs, 16 GB, 4 hours on `interactive`. JupyterHub profiles on every tier default to 2 slices and go up to 6 (`GPU_SHARD_MAX_PER_JOB`), as far as the card has free. One slice is 2930 MiB (`GPU_SHARD_BUDGET_MIB` in `gpu-shard.env`).

`jwst-vscode alloc --shards=4` works on the default `interactive` partition (4 is the interactive ceiling). Anything above 4 per job needs `--partition=batch` and a short `--time` for the burst.

Read the notebook allocation cell before you pick a size. Digital Twin week GPU stages (raw import, first-look, render, LOD, validation) set `*_REQUIRED_MIB` to 11602 MiB, which is **4 slices**. A 1-slice or 2-slice job will print a `job_id` and still report BLOCKED on those cells.

```bash
jwst-vscode alloc --shards=4 --partition=batch   # 4 slices (Digital Twin week GPU stages)
jwst-vscode alloc --cpu                          # CPU only, no slices
jwst-vscode alloc --time=8:00:00                 # keep the default 2 slices, longer wall clock
jwst-submit --status                             # what the card can spare right now
```

A 4-slice request sits above the review-free envelope (2 slices); while the approval gate is in observe mode it starts as soon as the slices are free.

`--attach` reuses a job you already hold. It does not enlarge that job. If the running job is too small, stop it and start a larger one. Do not hold two GPU jobs for the same work.

`jwst-vscode alloc` without `--attach` reuses a job named `vscode` if you have one, otherwise it submits a new `vscode` job. `--attach` prefers a running `vscode` job, then the first other running job `squeue` lists (a JupyterHub server counts). Check `squeue -u $USER` before attaching if you have more than one job.

#### JupyterHub Only

1. Open http://jwst-ws:8000 (or run `jhub`). No SSH is required.
2. Pick a profile that covers the notebook. Every tier offers 1 to 6 slices and starts at 2. For Digital Twin week GPU stages pick a **4-slice** profile, not the 2-slice default.
3. After the server starts, pick the kernel (`jwst-dt` for Digital Twin week notebooks, or the env the notebook names).
4. Re-run the allocation cell. `job_id` is the JupyterHub Slurm job. `echo $SLURM_JOB_ID` in New > Terminal prints the same number.
5. File > New opens another notebook on the **same** job. Hub Home > Start notebook 2 starts a **second** Slurm job (section 7).
6. A CPU-only profile is enough for host-side cells and has no GPU. Do not pick it for render or import stages.
7. Stop My Server or Log out when done. That cancels the Slurm job.

#### Shell Only

Interactive GPU shell (exit releases the slices):

```bash
srun -p interactive --gres=shard:2 --pty bash
echo $SLURM_JOB_ID
```

Four-slice interactive shell (the interactive partition holds up to 6 slices, and an interactive session over 3 hours carries a measured GPU plan):

```bash
srun -p interactive --gres=shard:4 --pty bash
```

One-shot command, then the allocation ends:

```bash
srun -p interactive --gres=shard:2 nvidia-smi -L
```

Longer work that survives disconnect:

```bash
jwst-submit --min 1 --max 4 sbatch ~/jwst_inspect/<team>/sbatch/<job>.sbatch
squeue -u $USER
```

Enter a job you already have (JupyterHub or `vscode` or any running id):

```bash
squeue -u $USER
srun --overlap --jobid=<jobid> --pty bash
```

Or:

```bash
jwst-vscode shell --attach
```

`jwst-vscode shell` without `--attach` starts or reuses only a job named `vscode`. `jwst-vscode gate` is the sshd ForceCommand on port 2224. Do not run `gate` yourself.

#### Editor Needs a Job ID and GPU

This is the path when a notebook must print `job_id` and run GPU stages inside VS Code or Cursor.

1. From a normal SSH to `jwst-ws` (not from the editor): `jwst-vscode alloc --shards=4 --partition=batch` (or `--shards=N` and the partition that can hold N). Wait until it says RUNNING.
2. On the laptop, confirm `ssh jwst-ws-code` prints `SLURM_JOB_ID`.
3. In VS Code or Cursor: Connect to Host, pick **`jwst-ws-code`** (not `jwst-ws`).
4. Open the notebook, pick the kernel the notebook names (`jwst-dt` for Digital Twin week notebooks).
5. **Restart the kernel.** A kernel started on `jwst-ws` does not gain a job id by selecting the env again.
6. Re-run the allocation cell. `job_id` is a number and `source` is `slurm`.

Integrated terminals on `jwst-ws-code` inherit the GPU and the same `SLURM_JOB_ID`.

#### Editor for Editing Only

1. Start JupyterHub, or from SSH run `srun -p interactive --gres=shard:2 --pty bash`.
2. On the laptop, Remote-SSH to **`jwst-ws`**.
3. Edit files in the editor. Run GPU work with `srun` / `sbatch` in a terminal, or in JupyterHub, not in a login-session kernel.
4. A `jwst-dt` kernel on this host still has no `job_id`. That is expected.

The leftover reaper leaves this editor alone while any Slurm job of yours is running. Integrated terminals on `jwst-ws` still have no GPU.

#### Editor Already on jwst-ws

You are on the login host. Selecting `jwst-dt` will not fix a missing `job_id`.

1. Disconnect the editor from `jwst-ws`.
2. Follow [Editor Needs a Job ID and GPU](#editor-needs-a-job-id-and-gpu) (alloc, then connect to `jwst-ws-code`).
3. Restart the kernel and re-run the allocation cell.

If JupyterHub is already running at the size you need, use [Attach the Editor to JupyterHub](#attach-the-editor-to-jupyterhub) instead of submitting a second job.

#### Attach the Editor to JupyterHub

1. Confirm size: `squeue -u $USER`. A 1-slice `jhub-*` job is enough for host-side cells and not enough for Digital Twin week GPU stages.
2. If the grant is too small: Stop My Server, spawn the larger profile, then continue.
3. From a normal SSH to `jwst-ws`: `jwst-vscode alloc --attach`. Wait until it says it is reusing that job and the state is RUNNING.
4. On the laptop: Connect to Host, pick **`jwst-ws-code`**.
5. Pick the kernel, **restart it**, re-run the allocation cell. `job_id` matches the JupyterHub job.

Do not run `jwst-vscode release` on an attached JupyterHub job unless you mean to cancel that hub server. Stop the hub from the JupyterHub page instead. `jwst-vscode release --attach` can `scancel` the first running job it finds, including JupyterHub.

#### Attach a Shell to JupyterHub

```bash
squeue -u $USER
srun --overlap --jobid=<jhub-jobid> --pty bash
echo $SLURM_JOB_ID
```

Or `jwst-vscode shell --attach`. New > Terminal inside JupyterHub is already inside that job.

#### Attach the Editor to Srun or Sbatch

1. `squeue -u $USER`. Note the job id.
2. If that job is the one you want and no leftover `vscode` job is running: `jwst-vscode alloc --attach`.
3. If a leftover `vscode` job is running and you want the other job instead: `scancel` the leftover `vscode` job, or enter the other job with `srun --overlap --jobid=<jobid> --pty bash` and do not use `--attach`.
4. Connect the laptop to **`jwst-ws-code`**, restart the kernel.

`--attach` cannot retarget a running `vscode` job to a different id. It reuses `vscode` first.

#### Already Inside a Job

If `echo $SLURM_JOB_ID` already prints a number, do not start a second allocation for the same work.

- Extra shell: `srun --overlap --jobid=$SLURM_JOB_ID --pty bash`
- Extra notebook on the same JupyterHub server: File > New (same job). A second hub server is Start notebook 2 (a second job).
- VS Code or Cursor kernels on `jwst-ws-code` inherit this job after a kernel restart.

#### Already on jwst-ws-code

1. In an integrated terminal: `echo $SLURM_JOB_ID`.
2. A number and a notebook `job_id` of `absent` means the kernel predates the hop. Restart the kernel and re-run the allocation cell.
3. An empty `SLURM_JOB_ID` means this window is not inside the job. Disconnect, run `jwst-vscode alloc` (or `--attach`) from a normal `jwst-ws` SSH, then connect to `jwst-ws-code` again.
4. Confirm size with `squeue -u $USER` before assuming GPU stages will fit.

#### After a Disconnect

1. `squeue -u $USER` from a normal SSH to `jwst-ws`.
2. If the job is still RUNNING: reconnect the editor to the same host you were using (`jwst-ws-code` if the editor was inside the job, `jwst-ws` if it was edit-only). Restart the kernel.
3. If a leftover reset bounced the editor and you have no job: start JupyterHub or `jwst-vscode alloc` first, then reconnect. Reopening the editor during the hold without a job is refused.
4. If idle reclaim cancelled a `vscode` job (`~/.jwst-idle-reclaim-notice`): `jwst-vscode alloc` again, then reconnect to `jwst-ws-code`.

#### Two Jobs Already Running

1. `squeue -u $USER`. Read the name (`jhub-*` vs `vscode` vs your `sbatch` name) and the slice count.
2. `jwst-vscode alloc --attach` reuses a running `vscode` job if one exists, otherwise the first RUNNING id `squeue` lists. It will not pick the job you meant if a leftover `vscode` job is first.
3. Do not submit a second GPU job for the same notebook. Stop the extra one, or attach to the one that is already the right size.

#### The Grant Is Too Small

`--attach` cannot grow a job. A 1-slice JupyterHub server that already prints `job_id` still BLOCKS Digital Twin week GPU stages (required 11602 MiB, one slice is 2930 MiB).

1. Stop the small job (Stop My Server, `jwst-vscode release` for a `vscode` job, or `scancel` / `exit`).
2. Start a 4-slice grant: a JupyterHub 4-slice profile, or `jwst-vscode alloc --shards=4`.
3. Reconnect and restart the kernel.

#### Streamed GUI Apps

`jwst-gui isaac`, `jwst-gui composer`, `jwst-gui lab`, and the other streamed apps start their own Slurm job. That is a different path from a notebook kernel. See section 9. You can still edit on `jwst-ws` while a GUI job is running.

#### File Transfer Only

WinSCP, `sftp`, and `scp` copy files. They do not start a job and they do not give you a GPU. Connect as `<you>@jwst-ws` on port 22. Do not use `jwst-ws-code` or port 2224 for file transfer.

#### Release

- **JupyterHub:** Stop My Server or Log out.
- **`srun` shell:** `exit`.
- **`sbatch`:** `scancel <jobid>`.
- **`vscode` job you started with `jwst-vscode alloc`:** `jwst-vscode release` or `scancel <jobid>`.
- **Editor attached to JupyterHub:** stop the hub server, not `jwst-vscode release`, unless you passed `--attach` on purpose and intend to cancel that job.
- **`jwst-gui` app:** exit the GUI or `scancel` its job (section 9).

Unused interactive slices are taken back: a notice in `~/.jwst-idle-reclaim-notice` at 30 minutes with no real GPU or CPU work, then cancel at 60 minutes. Typing in the editor does not count. A running training or render does. JupyterHub has its own idle stop. Details in section 18 of `slurm_policy.md`.

#### If the Editor Fails

- **"Could not resolve hostname jwst-ws-code"** means the laptop has no Host block. Add the block above. This name is not in `tailscale status`.
- **"Could not establish connection to 'jwst-ws-code'"** after a one-second close usually means a leftover `RemoteCommand` line. Delete that line, keep `Port 2224`, retry. Confirm with `ssh jwst-ws-code` from the laptop first.
- **Allocate before the first editor connect.** A queued job can outlive VS Code's connect window. `jwst-vscode alloc` from a normal SSH waits until RUNNING.
- **Do not type `ssh jwst-ws-code` on the workstation as a substitute for the laptop config.** The workstation already has the alias. The laptop does not until you add the block.
- **`job_id` still absent after connect** means the kernel predates the hop. Restart the kernel. If the editor is still on `jwst-ws`, disconnect and connect to `jwst-ws-code`.

Shared conda envs (already built; also appear as JupyterHub kernels):

| Env | For |
|---|---|
| `jwst-base` | general Python + PyTorch (CUDA 13 / Blackwell sm_120) |
| `jwst-dt` | Digital Twin week notebooks (the team's shared Python stack) |
| `jwst-astro` | FITS / astropy / astroquery |
| `jwst-usd` | OpenUSD (usd-core) authoring and inspection |
| `jwst-rl` | reinforcement learning (PyTorch + RL libs) |

```bash
source /data/shared/env/miniforge3/etc/profile.d/conda.sh
conda activate jwst-rl
```

GPU container images in `/data/shared/containers/` (run via Slurm + Enroot/pyxis;
no Docker for students):

| Image | Has | Use for |
|---|---|---|
| `isaac-sim-6.1.0.sqsh` | Isaac Sim 6.1.0 (Kit 110.3) + RTX + Replicator, the default every launcher uses | scene work, SDG, rendering |
| `isaac-sim-6.0.1.sqsh` | Isaac Sim 6.0.1, the previous pin, kept for reruns (`KIT_STREAM_IMAGE`, `DT_CONTAINER_IMAGE`) | reproducing older runs |
| `IsaacLab` env (host) | Isaac Lab 3.0.0-beta2 + RL frameworks (`/data/shared/env/IsaacLab`, uv venv) | policy training |
| `usd-composer.sqsh` | Omniverse USD Composer | scene authoring GUI |

Run a headless script in the Isaac Sim container under Slurm. A GPU job on `batch` carries its measured plan ([section 6.6](#66-the-gpu-plan-gate)):

```bash
srun -p batch --gres=shard:4 --cpus-per-task=8 --mem=64G \
  --comment="$(jwst-gpu-plan comment plan.json)" \
  --container-image=/data/shared/containers/isaac-sim-6.1.0.sqsh \
  --no-container-entrypoint --container-writable \
  --container-mounts=/data:/data,/data/shared/ov-cache/kit-6.0/$USER:/isaac-sim/kit/cache,/usr/share/nvidia/nvoptix.bin:/usr/share/nvidia/nvoptix.bin \
  bash -c '/isaac-sim/python.sh ~/jwst_inspect/<team>/src/my_script.py'
```

Isaac Lab training under Slurm (host env, Isaac Lab 3.0):

```bash
srun -p batch --gres=shard:4 --cpus-per-task=16 --mem=64G \
  --comment="$(jwst-gpu-plan comment plan.json)" \
  bash -c 'cd /data/shared/env/IsaacLab && source env_isaaclab/bin/activate && \
    ./isaaclab.sh -p scripts/reinforcement_learning/rl_games/train.py \
    --task Isaac-Cartpole-v0 --headless'
```

Below: dozens of Isaac Lab environments training in parallel under RTX with the
live rl_games PPO throughput log. `LAB_GUI=1 jwst-gui lab` is the streamed
version of the same run.

![Isaac Lab parallel RL training with live FPS](assets/_workstation/screenshots/isaaclab_training_fps.png)

### 6.5 Cloud burst lane: Brev

When the local GPUs are genuinely too small for a job (for example Cosmos 3
Super), the project can burst to NVIDIA Brev cloud GPUs. The student entry
point is:

```bash
jwst-gui brev              # preflight + your current instances + the cost rules
jwst-gui brev create ...   # passthrough to the brev CLI (create/shell/exec/copy/stop/delete/ls)
```

Rules: public data only (nothing leaves the box that is not already public),
instances bill by the minute so delete them when done, and every
create/stop/delete is logged with your username to the admin usage log. If
you are not logged in, the command stops with the exact fix (`brev login`).
Ask the admin before your first create - bursts cost real money.

---

### 6.6 The GPU Plan Gate

**Every GPU job on `batch`, `long` or `admin` carries a measured plan, or the scheduler refuses it at submission.** This holds for every account, the administrator included, and for every AI agent you use (Claude Code, Codex, Gemini CLI, Cursor, Copilot). The plan says how many independent units of work the job has, how many workers run them at once, and what one worker measured: seconds per unit, GPU utilization and peak VRAM. A job expected past 30 minutes also carries a measured worker ladder. An interactive session (the `interactive` partition, JupyterHub, `jwst-vscode`, streaming) whose time limit is over 3 hours carries that same plan. A session at or under 3 hours, and a CPU job, need no plan.

- **Measure first:** run one worker on a few units in an interactive session (`srun -p interactive --gres=shard:4 --pty bash`) or a short job, reading seconds per unit and peak VRAM from its own report and GPU utilization from `jwst-gpu-preflight probe` while it runs. For a long job, repeat at two or three worker counts.
- **Write the plan:** `jwst-gpu-plan template > plan.json`, then fill every measured number with the path it came from.
- **Check it:** `jwst-gpu-plan check plan.json` gives the scheduler's verdict in seconds.
- **Submit:** `sbatch --gres=shard:N --comment="$(jwst-gpu-plan comment plan.json)" job.sbatch`, or put the same line in the script as `#SBATCH --comment=...`.
- **If it refuses:** the message names each failed check. The usual one is one worker on an idle GPU over many independent units: raise workers and slices until the GPU is busy, or name the measured bottleneck in the plan.

The full rule is section 23 of `slurm_policy.md` and section 21 of the agent standard.

### 6.7 Borrowing the Admin GPU With a Pass

**Anyone who needs the administrative RTX PRO 6000 can ask for it.** A GPU pass lends you that whole card (95.6 GB, all 32 of its slices) for long training such as behavior cloning or PPO, runs of many hours or days that do not fit in your 6 slices of the shared team card. Your 6 shared slices stay yours while you hold a pass.

**You cannot create a pass yourself; ask Arthur (`apmc5`).** Tell him what you plan to run and roughly how long it takes, and he sends you a pass that looks like `ABC123-XXXXX-XXXXX-XXXXX-XXXXX`. It works only for your own account, is used once, and expires if you have not redeemed it within a week. Do not share it: a pass typed in by anyone else is refused and revoked.

- **Open your window:** run `jwst-gpu-unlock` in a workstation terminal (SSH or JupyterHub) and paste the pass. It prints the card, the partitions, the time until which new jobs are accepted, and the latest time a run may continue to.
- **Submit:** ask for the admin card with `--gres=shard:admin:N` (up to 32) and always give an explicit `--time`. Jobs on `batch` and `long` still carry a measured plan ([section 6.6](#66-the-gpu-plan-gate)), whose slice ceiling becomes 32 under your window.
- **One day to submit, as long as the run needs:** new jobs are accepted for one day after you redeem; a job accepted in that day runs to its own `--time`, even many days later, within the `long` partition limit.
- **Use it or it goes back:** if the card does no GPU work for an hour, it returns to the administrator, your jobs on it are cancelled, and the pass stops working. You get a warning at 30 minutes, and a notice if utilization stays low.
- **One member at a time:** the card is exclusive while your window is open. If someone else holds it or administrative work is running on it, redemption is refused with the reason and your pass stays valid for later.
- **Check it:** `jwst-gpu-unlock --status` shows your window, its time left, and the card's live utilization and idle clock.

```bash
jwst-gpu-unlock                                                    # paste your pass
srun -p interactive --gres=shard:admin:32 -t 2:00:00 --pty bash    # measure first
sbatch -p long --gres=shard:admin:32 -t 5-00:00:00 \
  --comment="$(jwst-gpu-plan comment plan.json)" train_ppo.sbatch  # the long run
jwst-gpu-unlock --status                                           # time left, idle clock
```

The full rules, including what is recorded while your window is open, are section 24 of `slurm_policy.md`.

## 7. JupyterHub: notebooks in your browser

JupyterHub is the easiest way in - just a browser and Tailscale, no SSH, no
local install. Open http://jwst-ws:8000 (or run `jhub` in any workstation
terminal to print the link, and open it when a desktop is available) and log
in with your workstation account.

- You can run two notebooks at once. Notebook 1 is the default server; Hub Home has Start notebook 2 for a second, separate Slurm job so two files can run in parallel.
- The spawn form only lists sizes this box can spare right now. It reads live RAM (MemAvailable), CPU load, nvidia-smi VRAM and swap, not Slurm reservations. If the box is already paging, large CPU and memory options disappear until pressure drops.
- Member notebooks are capped at 8 CPUs and 32 GB (the review-free envelope). The usual start is 4 CPUs, 16 GB, and 1 GPU slice. That 1-slice start is enough for host-side cells and not enough for Digital Twin week GPU stages (those need a 4-slice profile; section 6.1). Your recent allocations appear at the top of the form so you do not re-enter the same size every time; a recent that no longer fits is hidden.
- Pick a GPU profile when your server starts: CPU-only, or 1 to 6 slices of the shared team GPU on any tier, starting at 2, as far as the card has free. Each option shows its VRAM and launches as a Slurm job, and its slices count toward the same 6 as your other running jobs.
- Notebooks were the single worst source of waste in the measurements - sessions holding 16 cores while using 0.002 CPU-hours - which is why CPU and memory are capped and idle notebooks are stopped. Use a notebook for editing, exploring and debugging; put a training run in `batch` or `long` where its allocation is judged once and then left alone.
- Pick a kernel per notebook: `jwst-base`, `jwst-dt`, `jwst-astro`, `jwst-usd`, or
  `jwst-rl` (the same envs as the CLI). The kernel is the environment. The spawn form is the Slurm job. A kernel started here inherits that job's `SLURM_JOB_ID`. To attach VS Code, Cursor, or an extra shell to the same job, section 6.1.
- Use it for: exploring the data (FITS, ephemeris), analysis and plots,
  perception model training, reading results, and viewing rendered images
  inline. New > Terminal is a shell inside that same JupyterHub job (`echo $SLURM_JOB_ID` prints the job). Streamed GUI apps are section 9.
- Logging out stops your notebook server and cancels its Slurm job (releases GPU slices). Prefer Log out or Stop My Server when you are done; do not leave a GPU profile running unused.
- Idle servers stop after 1 hour with nobody using them, and an idle kernel shuts
  down after 2 hours without running a cell so its GPU memory goes back to the
  pool. A running cell is never interrupted. You are warned in the page at 30, 10
  and 5 minutes first, with a button to keep the session. Save your work; your
  files persist in `~` and `~/team`. Full rules: section 9 of
  `slurm_policy.md`.
- Your notebook keeps running if the hub restarts for maintenance, and the hub
  reattaches to it. The tab may error for a few seconds during a restart; reload
  it. Logout is different: it stops the server on purpose.
- For a notebook several people edit at the same time, use Temu Colab instead (section 7.2).

When to use JupyterHub vs a plain SSH + `srun`: use JupyterHub for interactive,
exploratory, visual work (notebooks, plots, inline images) and to get on the box
without SSH; use SSH + `srun`/`sbatch` for launching long jobs, the streamed
GUI apps, and anything you script.

### 7.1 Write notebooks as Python scripts, then build them

Every notebook on this project is authored as a plain `.py` file and converted.
Do not hand-edit a `.ipynb`. The script is what you commit and review; the
notebook is a build artifact you can regenerate at any time. This keeps diffs
readable, avoids merge conflicts in JSON, and means a syntax error shows up
before a kernel ever starts.

Two cell markers, each on its own line at the left margin:

- `# %%` starts a code cell.
- `# %% [markdown]` starts a markdown cell, where every following line is a
  `#` comment. The `# ` is stripped on conversion, so `# ## 3. Data Loading`
  becomes the heading `## 3. Data Loading`.

```python
# %% [markdown]
# # 1. Mission Setup & Parameters
# State what this notebook produces and which artifacts it writes.

# %%
# imports, each with its role
import pandas as pd  # dataframe handling
print(f"pandas {pd.__version__} ready")
```

Start the file with a `# %% [markdown]` title cell and put nothing above it.
Build and lint with `jwst-nb`, already on your `PATH`:

```
jwst-nb check analysis.py     # lint the cell structure, writes nothing
jwst-nb build analysis.py     # analysis.py -> analysis.ipynb
jwst-nb back old.ipynb        # one-time: turn an existing notebook into a script
```

Fix every warning `check` reports before you build; a warning means one of the
notebook rules is being broken. If you already have a hand-written notebook,
run `jwst-nb back` once and work from the script after that. The full notebook
rules (numbered sections, imports and parameters at the top, prints before,
during and after every step, progress bars, checkpoints, plots, the compute
summary at the end) live in `AGENTS.md` and apply to the script, not to the
generated notebook. Your agent already has them (section 18.6).

### 7.2 Temu Colab: shared notebooks

Temu Colab is the project's shared notebook: several people edit the same cells at once, with live cursors, a colour on the text each person typed, and Temu Jensen in the right-hand panel. Use JupyterHub (above) when you are working alone. Use Temu Colab when the notebook is a group working document.

Launch it the same way as the other Temu apps: double-click the **Temu Colab** icon on your desktop, or run `temu-colab` in any workstation terminal. It prints a one-time link and opens it when you have a desktop. Over SSH, run `temu-colab --url` and paste the printed link into the browser on your laptop (Tailscale has to be up). There is no password; the command proves who you are from the account that ran it. The browser stays signed in for a month.

![The Temu Colab workspace: NVIDIA wordmark and your name on the left, notebook tabs across the top, cells in the center, Temu's rail on the right.](assets/_workstation/screenshots/temu-colab/01-workspace.png)

What that screen is: the left rail is Files, Notebooks, Contents, and History; the foot of the rail is Compute and Settings. The center is tabs (Compute and Settings always, plus every notebook you open). The right rail is Temu, live GPUs, Changes, and Comments. The yellow banner under the toolbar is the session state: **Start a session** when this notebook has no job, or **Switch to it** when one is already running.

Code runs in a **session**, which is a Slurm job holding a kernel. Start one from the Compute tab: pick slices on the shared team card, partition, wall clock, kernel, and working directory, then **Start session**. Each person can start their own session, or a group can share one job and run cells in it together.

![Compute: start now or schedule later, pick slices on the shared team card, partition, wall clock, kernel, working directory, then Start session.](assets/_workstation/screenshots/temu-colab/02-compute.png)

Invite teammates from **Collaborate > Invite** (a whole team in one click, or named people). Temu Jensen is the photo and the Temu rail: ask about the open notebook, or invite him in as a coding buddy who edits cells the way a teammate would.

The full member guide is `temu-colab-readme.md` in the shared tree.

---

## 8. Tie work to the GPU and monitor it

How a job gets a GPU: Slurm's `--gres=shard:N` allocates N slices of your
shared team GPU and sets `CUDA_VISIBLE_DEVICES` for your
job, so your container and app see it as an ordinary GPU. Inside a job you can
confirm it:

```bash
srun -p interactive --gres=shard:2 bash -c 'echo $CUDA_VISIBLE_DEVICES; nvidia-smi -L; jwst-gpu-budget'
# CUDA_VISIBLE_DEVICES shows your allocated index, nvidia-smi -L lists the card,
# and jwst-gpu-budget prints the VRAM your slices entitle you to
```

The NVIDIA apps pick up that GPU automatically: PyTorch uses `cuda:0` (the first
visible device), and Isaac Sim/Lab render and simulate on it (Isaac uses
`--/physics/cudaDevice=0` for PhysX, which maps to your allocated GPU). You do
not set device IDs by hand inside a single-GPU allocation.

Note that `cuda:0` means the card Slurm gave you, not a fixed piece of hardware.
The machine holds four cards, only one of which is yours, and the numbering is
not the same in every tool: `nvidia-smi` orders by PCI slot while PyTorch orders
by capability unless told otherwise. Inside your allocation this never matters,
because you can only see what you were allocated. It matters if you ever hardcode
a device number in a script that runs outside one, so do not.

Outside a job there is no GPU to see, by design. `nvidia-smi` and
`torch.cuda.init()` in a plain login shell fail with a permission or
"no CUDA-capable device" error, because the devices are only opened inside a
Slurm allocation. That is the mechanism that makes the scheduler the only way to
the GPU, and it replaces the old arrangement where unscheduled GPU use was
merely reported to the admin after the fact.

Monitor it. A helper is provided that snapshots the GPUs and interprets the
numbers for you, and it also diagnoses that no-GPU case for you:

```bash
jwst-gpucheck            # one snapshot + plain-language interpretation and flags
jwst-gpucheck watch      # live view (Ctrl-C to stop)
```

Under the hood it uses the standard tools, which you can also run directly:

```bash
nvidia-smi                      # instant status: util, memory, temp, power, processes
nvidia-smi dmon -s pucm         # live per-second: power, util, clocks, memory
nvtop                           # interactive live view (like htop for GPUs)
```

Baseline metrics - what a healthy, performant run looks like on this hardware
(RTX PRO 6000 Blackwell, 96 GB; the shared team card is capped at 300 W; measured
on this box on an otherwise idle GPU, so expect less when others hold slices):

| Workload | GPU util | Power | Memory | Throughput seen here |
|---|---|---|---|---|
| Isaac Lab RL training | 80-100% | near the cap | steady, a few GB+ | cartpole ~155k, Ant ~120k env-steps/s |
| RTX Real-Time viewport | bursty, high | high in bursts | scene-dependent | ~60 fps on the hero JWST scene |
| RTX Path Tracing | ~100% until converged | near the cap | scene-dependent | seconds per final frame; HUD shows spp climbing |
| Replicator SDG | high in bursts | high | a few GB | ~1 frame/s at 1080p with full annotators |
| Idle / queued | 0% | ~15-40 W | near 0 | nothing running (or your job is waiting) |

Raise a flag when:

- Temperature reaches ~84 C (the alert threshold): thermal pressure. Tell the
  admin. Do not change power caps (you cannot, by design).
- Memory is held (hundreds of MB or more) at ~0% util and it is not your job,
  with nothing in `squeue`: likely a stale process. Ask the admin to clear it.
- Your training shows high util but low power, or throughput far below the
  baselines above: you are probably input/data-loading bound, not compute bound
  - check your data pipeline, batch size, and number of workers before blaming
  the GPU.
- `nvidia-smi` reports "out of memory" but nobody is training: same stale-process
  situation - ask the admin.

Track experiments across the team on the shared MLflow server so multi-week runs
are visible to everyone without holding a terminal open. MLflow requires a login,
but it is the SAME one you already use: your workstation username and your
JupyterHub/login password (there is no separate MLflow account). Set them in your
shell/job environment so your code and the browser authenticate; everyone can read
every team's experiments, but only your own team can write to a team's experiments
(name them `<your team>/<experiment>`).

```bash
export MLFLOW_TRACKING_USERNAME="$USER"                 # your workstation username
export MLFLOW_TRACKING_PASSWORD="<your login password>" # same password as JupyterHub
```

Forgotten that password locks you out of MLflow too. DM Temu Jensen on WhatsApp
and he resets it for you (section 2).

```python
import mlflow
mlflow.set_tracking_uri("http://jwst-ws:5000")
mlflow.set_experiment("<your team>/<experiment>")   # your team can write; others read
with mlflow.start_run():
    mlflow.log_metric("reward", r)
# browse from your laptop at http://jwst-ws:5000 (the browser prompts for the same login)
```

---

## 9. See the UI and run experiments visually

You never install Omniverse locally; the RTX viewport streams to your laptop.
There are four ways to see things, in order of preference: the WebRTC viewer
(9.1), a full remote desktop over RDP (9.5), render-to-image (9.3), and
the desktop launchers if you are already in a graphical session (9.4).

For the Demo Day scenes (the Solar System Observatory, the JWST and Roman digital twins, VERITAS H, and the side-by-side comparisons), `digital-twin-demo` does the launch, the slice sizing, and the connect block in one command from any of these channels (9.7).

### 9.1 Live GUI over WebRTC (best for authoring and interaction)

`jwst-gui isaac` starts **your own Isaac Sim session** on slices of the
shared team card and streams it to your laptop over WebRTC; it takes a couple
of minutes to load and is yours until you close it (File > Exit frees the
slices). `jwst-gui status` shows the card's live slice budget and who holds
what. Every session also carries a control socket for agents and IDEs
(section 9.6), so an assistant can drive and inspect the same session you are
watching. A session is per person and started on demand.

0. Any time something seems off, run `jwst-gui doctor` first. It prints one
   PASS/ERROR line per dependency (Slurm, container images, assets, Isaac Lab
   env, Tailscale, scratch, remote desktop, GPU availability, your next
   port slot)
   with the exact fix per failure, and exits non-zero if anything is broken.
1. One time, install the Isaac Sim WebRTC Streaming Client 2.0.0 (Windows/
   macOS/Linux) from
   https://docs.isaacsim.omniverse.nvidia.com/latest/installation/download.html
   (installers for every OS are on the box at
   the shared workstation helper tree).
2. On the workstation, run `jwst-gui isaac`. It schedules a GPU session for
   you and prints a connect block - fill the three fields into the WebRTC
   client and you are in once the app prints its loaded line:
   ```bash
   jwst-gui isaac        # full Isaac Sim app
   jwst-gui composer     # USD Composer (scene authoring)
   jwst-gui pilot        # fly the inspector microsat (section 12)
   jwst-gui physx        # hands-off PhysX orbital-mechanics demo (section 11)
   jwst-gui lab          # Isaac Lab RL training demo, live fps in the terminal
   LAB_GUI=1 jwst-gui lab   # same, with the training viewport streamed to the client
   ```
   (The first two wrap `jwst-stream isaac|composer`, which you can also call
   directly.) Every launcher checks its dependencies before touching Slurm
   and stops with a one-line `ERROR: ... FIX: ...` if something is missing.
   The kit application's full output goes to `/data/scratch/$USER/logs/`;
   your terminal shows only the milestones: the connect block, a READY line
   when the app is up, and any real error verbatim. Wait for READY before
   clicking Connect. To auto-open a stage on startup, set
   `JWST_OPEN_STAGE=/data/shared/assets/nasa-jwst-model-a.usdc` before the
   command (works for `isaac` and `composer`).
3. In the client: fill the three fields exactly as your launch printed them -
   Server = the workstation's tailnet IP, Signal port, Stream port - then
   Connect. Every session gets its own port pair, so several people can
   stream at once (bounded by GPUs, one each). Use the IP, not the name
   `jwst-ws`: the client resolves names with its own built-in resolver, which
   on Windows does not see Tailscale MagicDNS names - the name connects to
   nothing and the window stays black even though `ssh jwst-ws` works. Open a
   stage with File > Open from `/data/shared/assets/` (the NASA model is
   linked there as `nasa-jwst-model-a.usdc`) or
   `/data/shared/raw/jwst_geometry/`. Drive the viewport, move the camera,
   run the simulation, switch RTX Real-Time vs Path Tracing. One client per
   session; File > Exit ends it and frees the GPU.
4. Stages and the Robotics Examples now load from the workstation's local
   asset store (`/data/shared/raw/isaac_assets/`), so first loads no longer
   depend on the internet. Very large stages still freeze the stream briefly
   while shaders compile - the terminal keeps logging; wait, then reconnect
   (or View > Reload in the client) if the viewer dropped.

Isaac Sim, RTX Real-Time viewport, the JWST scene with the inspector and star
field (live FPS/frame-time HUD, top-right). Switching the renderer to RTX Path
Tracing in the viewport toolbar gives physically accurate glare and soft
shadows and the HUD counts accumulated samples-per-pixel; the hero render at
the top of this README is that mode's output:

![Isaac Sim RTX Real-Time viewport](assets/_workstation/screenshots/isaacsim_realtime_hud.png)

### 9.2 Launch the GUI without an SSH client

You still need Tailscale and the WebRTC viewer, but not an SSH client: open
JupyterHub (http://jwst-ws:8000) in your browser, choose New > Terminal, and run
`jwst-gui isaac` there. Then connect the WebRTC client to the tailnet IP as
above.

### 9.3 No viewer at all: render to an image (browser only)

If you cannot install the streaming client, render a stage to a PNG on a GPU and
open it in a JupyterHub notebook - only a browser required:

```bash
jwst-gui render /data/shared/raw/jwst_geometry/model_a/nasa-jwst-model-a.usdc \
                ~/scratch/preview.png
```

Then in a notebook:

```python
from IPython.display import Image
Image("/data/scratch/<you>/preview.png")
```

This is a quick preview/visual-check path; for interactive work use 9.1. To
generate labeled data at scale, use Replicator (section 13), not this.

### 9.4 One-click desktop launchers

Every account has app launchers with icons in `~/Desktop` and in the
application menu (they also live in the shared desktop-launcher tree).

![Project app launchers](assets/_workstation/screenshots/launcher_icons_grid.png)

In any graphical session on the workstation, double-click them; over SSH they
map to the commands you already know:

| Icon | What it does | Same as |
| --- | --- | --- |
| Omniverse Composer | USD scene authoring, streamed | `jwst-gui composer` |
| Isaac Sim | full simulator, streamed | `jwst-gui isaac` |
| Isaac Lab Training | RL training demo, live throughput | `jwst-gui lab` (add `LAB_GUI=1` to stream the training viewport) |
| PhysX Orbital Demo | zero-g orbital mechanics, streamed | `jwst-gui physx` |
| Pilot the Microsat | fly the inspector yourself | `jwst-gui pilot` |
| Isaac Sim Stream Viewer | the WebRTC client on the box | `jwst-gui viewer` |
| Digital Twin Demo | the Demo Day scenes: observatory, JWST, Roman, VERITAS H, side by side | `digital-twin-demo` (section 9.7) |
| Ask Jensen | the conversational avatar (section 14) | `ask-jensen` |
| GPU Monitor | live utilization/memory/temps | `nvtop` |
| GPU Health Check | one-shot snapshot + interpretation | `jwst-gpucheck` |
| JupyterHub | notebooks in the browser | http://jwst-ws:8000 |
| Temu Colab | shared notebooks with Temu, live cursors, GPU sessions | `temu-colab` (section 7.2) |
| Git Temu | the source forge: your fork, pull requests, gates, Temu Jensen | `git-temu` (section 17) |
| Temu Notion | project boards, timelines, meeting notes, Temu Jensen | `temu-notion` (section 15) |
| MLflow Experiments | experiment tracking dashboard | http://jwst-ws:5000 |

GNOME asks "Allow Launching" the first time you double-click one; accept once.
The streamed apps (Composer, Isaac Sim, PhysX, Pilot) open a terminal that
requests a GPU through Slurm and prints when to hit Connect in the viewer.

### 9.5 Remote desktop (xrdp): a full desktop on the workstation

The workstation runs an xrdp remote desktop: your own GNOME session on the
box, with the app launchers (9.4), terminals, and the WebRTC viewer all in
one window. Use it when you want the whole workflow in one place, or when
you cannot install the streaming client. Your session persists across
disconnects: closing the client leaves everything running and reconnecting
drops you exactly where you left off (log out to actually end it; sessions
left disconnected for one hour are cleaned up automatically).

Connect with any standard RDP client, over Tailscale only:

1. Windows: Remote Desktop Connection is built in. Computer =
   `100.99.81.84` (the `jwst-ws` tailnet IP; type the IP if the name does
   not resolve).
2. macOS: install the free Windows App from the App Store and add a PC with
   the same address.
3. Linux: Remmina (RDP plugin), or `xfreerdp /v:100.99.81.84 /u:<you>`.

Log in with your workstation username and your JupyterHub password, and
accept the self-signed certificate warning once.

Inside the session everything works like sitting at the machine: double-click
the desktop launchers or run `jwst-gui isaac|composer|pilot|physx|lab` in a
terminal, then open the Isaac Sim Stream Viewer launcher (`jwst-gui viewer`)
and connect it to `127.0.0.1`. The desktop itself renders on CPU -
GPU work still goes through Slurm like everywhere else. Each WebRTC app uses
the port pair printed by its launcher, with concurrency bounded by available GPU allocations.

Capacity: up to 24 concurrent desktops, so every member fits with margin,
and each account is capped at 8 CPU threads and 16 GB RAM outside Slurm, so
one runaway desktop cannot stall the box for everyone else.

One caution for interactive work: viewing a streamed viewport inside the
remote desktop encodes the pixels twice (WebRTC into the desktop, RDP to your
laptop). For real navigation and debugging, run the WebRTC viewer directly on
your laptop; keep the in-desktop viewer for quick checks.

### 9.6 Drive Isaac Sim from your IDE or agent (no log-digging)

Every Isaac Sim session you start carries a control socket (Model Context
Protocol), so Cursor, VS Code, Claude Code, or any MCP-capable agent can run
code inside your live Isaac Sim, inspect prims/joints/physics, step the
simulation and observe the result, capture viewport images, and hot-reload
controllers - while you watch the same session in the WebRTC viewer. No more
launching Isaac Sim and hoping something shows up in a log.

1. Start a session first: `jwst-gui isaac` and wait for the loaded line. The
   session records itself (port, job, stage) under `~/.local/state/jwst-gui/`,
   and the `jwst-seat` MCP server your IDE launches connects to that record.
   Nothing to lease and nobody to queue behind: the session is yours. If no
   session of yours is running the server says so and exits, which is the
   message an IDE shows instead of a dead server.
2. Wire your AI IDE the easy way: run `jwst-mcp-setup` on the workstation. It
   finds your Cursor, Claude, Gemini, Windsurf, or VS Code config and adds the
   `jwst-seat` server for you (with a backup, safe to re-run). There is nothing
   to name. Then prove the link before you open the IDE: `jwst-mcp-setup
   --verify` starts the very same server, lists its tools, and calls
   `get_scene_info` and `jwst_get_demo_state` against your session, printing
   PASS lines or the exact fix. For a VS Code workspace file:
   `jwst-mcp-setup --vscode /path/to/checkout`.
   - **Off the workstation** (your own laptop IDE, any AI): run
     `jwst-mcp-setup --ssh` to print the stdio-over-SSH stanza, or add it by
     hand - it works with any MCP-capable client:

     ```json
     { "mcpServers": { "jwst-seat": {
         "command": "ssh", "args": ["jwst-ws", "/data/shared/bin/jwst-mcp-seat"] } } }
     ```

     You need SSH to `jwst-ws` (Tailscale or LAN) and a running session of
     your own. On the box itself the command is just
     `/data/shared/bin/jwst-mcp-seat` with no args.
   - The full agent guide (rules, tools, the debug loop) is at
     `/data/shared/docs/omniverse_mcp_guide.md` - point your AI at it.
3. Ask the agent to start with `get_scene_info`, then use the purpose-built
   tools before `execute_script`. The debug loop is step-and-observe:
   `step_simulation` with `observe_prims`/`observe_joints` refuses a running
   timeline on purpose - press play only for a final continuous run.
4. Project commands are registered alongside the standard 42 tools:
   `jwst.get_demo_state` (stage, timeline, physics scenes and the physics
   manager's registry, readiness milestones, cameras, renderer),
   `jwst.open_stage` (the one supported way to change the session's stage:
   timeline stopped, result verified, `STAGE_READY` / `PHYSICS_READY` /
   `DEMO_READY` published), `jwst.set_demo_camera` (overview / sunshield /
   optics / orbit presets), `jwst.capture_demo_frame` (PNG plus a sidecar
   json under `/data/scratch/ov-pool/captures/`), `jwst.seek_epoch`,
   `jwst.set_replay_rate`, and bounded `jwst.command_thruster` /
   `jwst.command_attitude_target` (delta-v clamped by the workstation, so an
   agent cannot fling the inspector). `load_usd` references an asset into the
   current stage; it does not open a stage.
5. Every control command is recorded to your session's ledger (what ran, how
   long it took) - that record is the debugging trail. The `jwst_director_*`
   tools appear only in sessions started with the demo director loaded.

### 9.7 Digital Twin Demo: the Demo Day scenes in one command

`digital-twin-demo` opens the current Digital Twin deliverables on the shared team card: the Solar System Observatory on Demo Day (`observatory`), the JWST and Roman digital twins (`jwst`, `roman`), the VERITAS H inspector (`veritas`), and JWST or Roman side by side across every published rebuild (`jwst-compare`, `roman-compare`). It resolves the current published version of each asset at launch, sizes its slices from a measured ladder (they count toward your 12), opens warm from the shared caches, and prints a **Where to look** block when the session is ready. The full guide, with every channel step by step, is `/data/shared/docs/digital-twin-demo.md` (PDF beside it).

One time: Tailscale signed in, and the WebRTC Streaming Client 2.0 on the laptop you present from. The installers for every OS are in `/data/shared/tools`; copy yours down from the laptop:

```bash
# macOS, Apple silicon (Intel Macs: macos-x86_64.dmg)
scp -i ~/.ssh/<your-key> <username>@jwst-ws:/data/shared/tools/isaacsim-webrtc-streaming-client-2.0.0-macos-aarch64.dmg ~/Downloads/
# Linux (Ubuntu or Debian), then: sudo apt install ~/Downloads/isaacsim-webrtc-streaming-client-2.0.0-linux-x86_64.deb
scp -i ~/.ssh/<your-key> <username>@jwst-ws:/data/shared/tools/isaacsim-webrtc-streaming-client-2.0.0-linux-x86_64.deb ~/Downloads/
# Windows (PowerShell), then run the .exe
scp -i $env:USERPROFILE\.ssh\<your-key> <username>@jwst-ws:/data/shared/tools/isaacsim-webrtc-streaming-client-2.0.0-windows-x86_64.exe $env:USERPROFILE\Downloads\
```

Launch it from whichever channel you are in; every channel runs the same command and produces the same session:

- **SSH from macOS or Linux:** `ssh -i ~/.ssh/<your-key> <username>@jwst-ws`, then `digital-twin-demo` for the menu, or name the option, for example `digital-twin-demo observatory`.
- **SSH from Windows:** in PowerShell, `ssh -i $env:USERPROFILE\.ssh\<your-key> <username>@jwst-ws`, then `digital-twin-demo`.
- **Browser only:** JupyterHub (http://jwst-ws:8000), pick the CPU-only profile (the demo takes its own slices), New > Terminal, then `digital-twin-demo`. Use a terminal, not a notebook cell.
- **VS Code or Cursor:** Remote-SSH to `jwst-ws` or `jwst-ws-code`, open the integrated terminal, then `digital-twin-demo`. The demo starts its own Slurm job from either host.
- **Remote desktop (9.5):** double-click the **Digital Twin Demo** icon, or run `digital-twin-demo` in a terminal; then connect the **Isaac Sim Stream Viewer** (`jwst-gui viewer`) to `127.0.0.1` with the printed ports.
- **At the workstation console:** the same icon or command opens a native window when the card can present on that display, and streams otherwise.

Connect when **Where to look** appears: in the WebRTC client, enter Server, Signal port, and Stream port exactly as printed (the numeric Server address, never the name `jwst-ws`, which shows a black window on Windows), set the Resolution menu to the printed size, then Connect. Every session gets its own port pair.

The observatory opens on Demo Day with VERITAS H live at the Roman station and every Director control ready from the first frame; a control that needs an earlier step performs it and logs a one-line note. To end, press Ctrl-C in the launching terminal and answer Y, wait for the session record, and only then close the client. If your terminal closes mid-demo, the session keeps running; from any shell, `digital-twin-demo --status` lists your sessions and `digital-twin-demo --stop` ends them. Logs and the session record land in `/data/shared/ov-cache/logs/<username>/`.

```bash
digital-twin-demo                 # menu
digital-twin-demo jwst-compare    # skip the menu
digital-twin-demo jwst --stream   # stream even where a native window is possible
digital-twin-demo --check         # preflight only
digital-twin-demo --status        # your demo sessions
digital-twin-demo --stop          # end them and free the slices
digital-twin-demo --help          # every option
```

---

## 10. Hands-on basics: drive each tool once

Ten minutes per tool. Each walkthrough ends with something you can see. Do
these once and the rest of the stack stops being abstract.

### 10.1 Omniverse USD Composer: navigate, move things, edit a light

Composer is the scene-authoring app - use it to inspect and edit USD stages.

1. `jwst-gui composer`, wait for the RTX-ready lines, connect the WebRTC
   client (section 9.1).
2. File > Open > `/data/shared/raw/jwst_geometry/model_a/nasa-jwst-model-a.usdc`.
3. Navigate: hold right-mouse and use WASD to fly; Alt + left-mouse orbits;
   middle-mouse pans; scroll zooms; select a prim and press F to frame it.
4. Move something: click a mirror segment in the viewport (or pick any prim in
   the Stage panel on the right), press W for the move gizmo, drag an axis.
   E rotates, R scales, Q goes back to select.
5. Edit a light: in the Stage panel find a light prim (or create one:
   Create > Light > Distant Light), select it, and in the Property panel drag
   Intensity - the viewport relights live.
6. Save your edited copy with File > Save As to `~/scratch/` (never overwrite
   the shared source). Close with File > Exit so the GPU frees.

### 10.2 Isaac Sim: open a stage and run physics

Isaac Sim is Composer plus robotics: PhysX physics, sensors, Replicator.

1. `jwst-gui isaac`, wait for `Isaac Sim Full Streaming App is loaded.`,
   connect the client.
2. File > Open the same model A stage. Navigation is identical to Composer.
3. Press the Play button (left toolbar) - the timeline runs and PhysX steps.
   This stage has no physics authored, so nothing moves yet: physics comes
   from applying `RigidBodyAPI`/`CollisionAPI` to prims (section 11 shows a
   full working example you can fly).
4. Select any prim: the Property panel shows its transform and, on physics
   prims, mass and collider settings.
5. Switch the renderer (viewport top-left dropdown): RTX Real-Time for speed,
   RTX Path Tracing to watch samples accumulate into a physically accurate
   frame.
6. File > Exit to free the GPU.

### 10.3 Isaac Lab: train a policy and watch the throughput

Isaac Lab is the RL layer on top of Isaac Sim. Run the validated cartpole
smoke (same command as section 6, host Isaac Lab 3.0 env):

```bash
srun -p interactive --gres=shard:4 --cpus-per-task=16 --mem=64G \
  bash -c 'cd /data/shared/env/IsaacLab && source env_isaaclab/bin/activate && \
    ./isaaclab.sh -p scripts/reinforcement_learning/rl_games/train.py \
    --task Isaac-Cartpole-v0 --headless'
```

Watch the rl_games log: `fps step:` around 155k env-steps/s is the healthy
baseline on an otherwise idle card (section 8); expect less when other jobs hold
slices on the same GPU. Ctrl-C when you have seen it learn (reward
climbs within a minute); checkpoints land under `IsaacLab/logs/`.

To watch the parallel envs train live in the viewport, use the streamed
variant and connect the WebRTC client like any other GUI session (section
9.1). Rendering costs some throughput versus headless; the fps line in the
terminal shows exactly how much:

```bash
LAB_GUI=1 jwst-gui lab          # cartpole with the training viewport streamed
LAB_TASK=Isaac-Ant-v0 LAB_ITER=300 LAB_GUI=1 jwst-gui lab   # any task, same knobs
```

---

## 11. Space physics and orbital mechanics (PhysX)

Isaac Sim's physics engine is NVIDIA PhysX. The reference demonstration below
shows it doing real work, not a canned animation:

- Zero-gravity PhysX scene; the inspector is a PhysX rigid body with real mass
  and inertia; JWST carries a keep-out sphere collider.
- The inspector flies a Clohessy-Wiltshire relative-orbit trajectory around the
  telescope, applied as per-step PhysX forces plus discrete thruster burns.
- The sun direction and JWST position come from the real JPL Horizons ephemeris
  for a chosen date, so the lighting matches a real mission epoch.
- A debris field of extra rigid bodies orbits on crossing relative loops.

The demo logs the PhysX-integrated trajectory and compares it against an
independent RK4 integration of the same equations. Measured on the box: over a
55.5 m inspection path with two thruster burns, the PhysX trajectory tracked the
analytic solution to a final drift of 0.29 m (RMS 0.15 m) - the physics engine
and the closed-form orbital mechanics agree.

An animated version (`assets/_workstation/screenshots/physx_orbital_demo.gif` / `.mp4`) shows
the full fly-around. To watch this physics run live, `jwst-gui physx` (or the
PhysX Orbital Demo desktop icon) streams the same scenario to the WebRTC viewer
with a chase camera and prints the PhysX-vs-analytic drift as it flies; knobs:
`DEMO_SIM_S`, `DEMO_TIME_WARP`, `DEMO_BURNS`, `DEMO_DEBRIS_N` (see
`_physx_demo.py` on the helper `PATH`).

![PhysX orbital demo streamed live in the WebRTC client](assets/_workstation/screenshots/physx_stream_live.png)

The building blocks are all on the box for Group 3 to build
this in the Isaac Sim container: a zero-gravity `UsdPhysics.Scene`, the inspector
as a `RigidBodyAPI` with `MassAPI`, per-step forces via `PhysxForceAPI` for the
Clohessy-Wiltshire terms and thruster burns, a keep-out `CollisionAPI` sphere,
and the ephemeris CSVs for the epoch sun vector. Validate it the same way this
demo did: integrate the same equations with RK4 and compare the drift.

Section 12 puts you inside this exact physics: the pilot tool applies the same
CW terms as per-step PhysX forces and logs the same PhysX-vs-RK4 drift column,
except you command the thrusters.

---

## 12. Fly the inspector microsat (pilot mode)

`jwst-gui pilot` puts you in manual command of the inspector in zero-g around
the full NASA JWST model: real PhysX rigid-body dynamics, Clohessy-Wiltshire
orbital mechanics, a first-person navigation camera, a working sensor suite,
photo documentation, and an optional micrometeoroid-shower damage event you
inspect and report on. Everything you do is logged as analyzable CSV/JSON.

![Pilot mode streamed over WebRTC: FPV viewport + HUD](assets/_workstation/screenshots/pilot_fpv_streamed.png)

Launch it like any streamed session (section 9.1):

```bash
jwst-gui pilot            # free flight
jwst-gui pilot shower     # same, with the meteor shower armed from the start
```

Wait for `Isaac Sim Full Streaming App is loaded.`, connect the WebRTC client,
then click once inside the viewport so it receives your keyboard.

### 12.1 Controls and HUD

RCS thrusters in the body frame; the FPV camera looks along the boresight.

| Key | Action |
|---|---|
| W / S | thrust forward / back (boresight axis) |
| A / D | thrust left / right |
| R / F | thrust up / down |
| UP / DOWN | pitch; LEFT / RIGHT yaw; Q / E roll |
| SPACE (hold) | brake: damp velocity and rotation with the same thrusters |
| T | auto rate-damp on/off (kills residual spin when you release the keys) |
| [ / ] | halve / double thrust authority |
| V | toggle FPV / chase camera |
| P | photo + JSON state sidecar |
| G | sensor sweep (Replicator rgb + depth + semantic segmentation) |
| M | arm the meteor shower |
| ENTER | write the inspection report |
| ESC | quit (frees the GPU) |

The "Pilot HUD" panel shows range to the telescope, closing rate, speed, body
rates, thrust scale, the delta-v budget, keep-out margin, the live sensor
readouts, and the shower/impact status. The same numbers stream to the logs.

The physics is the section 11 demo with you in the loop: zero-g PhysX, CW
terms applied as per-step forces at a time-warped mean motion (the warp prints
at start; default `PILOT_TIME_WARP=1e5` makes L2-scale orbital curvature
visible in minutes). Let go of the keys and you drift on the relative orbit -
station-keeping costs delta-v, exactly like the real proximity-ops problem.
The delta-v budget (`PILOT_DV_BUDGET_MPS`, default 20 m/s) depletes as you
thrust; at zero the RCS cuts out and you coast. The telescope meshes and an
invisible keep-out shell are solid colliders - you bounce, the mission does not
end. `flight_log.csv` carries an RK4 reference of the same dynamics next to
the PhysX trajectory (`drift_m`), the same validation as section 11.

### 12.2 The sensor suite and its data

Every channel is measured from the live scene (never canned), sampled at
`PILOT_SENSOR_HZ` (default 10) into `sensor_log.csv`:

| Channel | What it measures | How it is grounded |
|---|---|---|
| rangefinder | distance along the boresight + which telescope part it hits | PhysX scene-query ray against the real mesh colliders |
| clearance | distance to the structure toward the telescope center | second PhysX ray |
| photometer | mean/max luminance the FPV camera actually sees (8-bit) | Replicator rgb annotator on the FPV render product |
| solar exposure | W/m2 of sunlight on the craft, 0 when eclipsed | TSIS-1 measured solar spectrum integrated to TSI, scaled by the epoch sun range from the JPL Horizons ephemeris, gated by a sun-occlusion ray |
| radiation proxy | counts/s, background + solar term, spikes in the shower | seeded Poisson model (a documented proxy, not a physics claim; its formula prints at start) |
| IMU | body rates and accumulated delta-v | the same rigid-body state the physics integrates |

Outputs land in `$PILOT_OUT` (default `/data/scratch/<you>/pilot_<utc>/`):
`flight_log.csv` (60 Hz trajectory, commands, drift), `sensor_log.csv`,
`photos/NNN.png` + `NNN.png.json` (full state + sensor snapshot per photo),
`sweeps/NNN/` (rgb + depth + semantic segmentation + sidecar - the same
annotator family as section 13). Analyze them in JupyterHub:

```python
import pandas as pd
log = pd.read_csv("/data/scratch/<you>/pilot_<utc>/sensor_log.csv")
log.plot(x="t_s", y="rad_cps")          # radiation spike during the shower
log.plot(x="t_s", y=["range_m", "dv_mps"])
```

### 12.3 Exercise: meteor-shower damage inspection

The event is grounded in the real strike class JWST lives with: the C3 mirror
segment micrometeoroid hit documented in the commissioning report
(`/data/shared/raw/inspector_refs/`). Rates, sizes, and speeds here are
visual-scale knobs, printed at start - a training scenario, not a flux model.

1. Fly to a safe standoff (30-50 m works) and press M (or launch with
   `jwst-gui pilot shower`). A seeded stream of meteoroids (default
   `PILOT_SHOWER_N=24` over `PILOT_SHOWER_DURATION_S=20`) crosses the scene;
   a seeded fraction strikes the telescope.
2. Ride it out and watch the HUD: the radiation channel spikes while the
   shower is active, and IMPACTS counts up as hits land. Every impact is
   detected by sweeping each meteoroid's path against the real mesh colliders;
   the hit authors a visible crater scar on the struck part, labeled
   `anomaly_mmod` with the hit prim, energy, and crater size recorded in
   `impacts.csv`.
3. Survey the damage: fly the structure, put the boresight on each scar (the
   HUD rangefinder names the part you are pointing at), press P for photos and
   G for a labeled sweep. Sweeps taken after the shower include the scars in
   the semantic segmentation under class `anomaly_mmod`.
4. Press ENTER. The tool writes `inspection_report.md`: the impact table, the
   radiation-spike window extracted from your sensor log, delta-v spent, and,
   per impact, the photos/sweeps whose boresight was on the damaged part -
   with impacts you failed to document flagged `NOT PHOTOGRAPHED`. Coverage
   is your score; fly back and close the gaps, then press ENTER again.
5. The damaged scene saves to `stage_damaged.usd` on exit - reload it in
   Composer/Isaac Sim (section 10) to re-inspect the same damage, or use it
   as a labeled anomaly scene for perception work.

![A crater scar photographed during a survey](assets/_workstation/screenshots/pilot_scar_closeup.png)

Useful knobs (all env vars, defaults inline in
`_pilot_microsat.py` on the helper `PATH`): `PILOT_START` (spawn point),
`PILOT_THRUST_N`, `PILOT_DV_BUDGET_MPS`, `PILOT_TIME_WARP`, `PILOT_EPOCH`
(any date in the 2022-2026 ephemeris window - the sun moves accordingly),
`PILOT_SHOWER_N`, `PILOT_SHOWER_VMPS`, `SEED` (same seed, same shower).
Example: `PILOT_EPOCH=2025-12-25 PILOT_SHOWER_N=48 jwst-gui pilot shower`.

### 12.4 Policy hook (load a Python controller)

Pilot can drive thrusters from a team policy module instead of the keyboard.
Set `PILOT_POLICY` to `path/or.module:attr` pointing at a factory; optional
`PILOT_POLICY_PATH` is prepended to `sys.path`. While a policy is loaded,
keyboard RCS is skipped (ESC still quits). `jwst-gui` mounts your `$HOME` into
the container when either policy knob is set.

- **Contract:** `create(knobs: dict) -> policy` with `reset(state)` and
  `act(state) -> action` (shape `(6,)`, world-frame normalized
  `[Fx,Fy,Fz,Tx,Ty,Tz]` in `[-1, 1]`). `act` may return `(action, info)` with
  `info["terminated"]` / `info["truncated"]` to end an episode.
- **State keys:** `t_s`, `dt`, `position_m`, `quaternion_xyzw`,
  `linear_velocity_mps`, `angular_velocity_radps`, `sensors`.
- **Knobs:** `PILOT_CONTROL_DT` (default `0.1` s command period),
  `PILOT_POLICY_EPISODES` (default `1`), `PILOT_POLICY_MAX_STEPS` (`0` = none),
  `PILOT_HIDE_UI=1` for headless-style UI hiding.
- **Scale:** Pilot multiplies the action by `PILOT_THRUST_N` /
  `PILOT_TORQUE_NM` and applies world-frame PhysX force/torque.

Example (shared station-keep demo):

```bash
PILOT_POLICY=_pilot_policy_example.py:create \
  PILOT_POLICY_MAX_STEPS=60 PILOT_HIDE_UI=1 jwst-gui pilot
```

Mission rules, observation layout, coverage proxy, and gate CSV/JSON stay in
your team tree; Pilot only owns the scene, PhysX, sensors, WebRTC, and logs.
The credibility hard gate remains your published Isaac/env scripted baseline,
not this hook.

---

## 13. Synthetic data (Replicator)

Omniverse Replicator renders labeled data from a USD scene. One SDG pass over
the JWST scene produces, per frame, RGB + depth + semantic segmentation +
instance segmentation + 2D bounding boxes (all shown below from a real run):

![Replicator SDG outputs: RGB, depth, semantic, instance](assets/_workstation/screenshots/replicator_hero_montage.png)

Group 2 owns the full pipeline and schema; this is the annotator set it builds
on. Generation runs as a `long` Slurm job and writes to `/data/shared/datasets/`.

Try the GUI path once to see what an annotator produces - the Synthetic Data
Recorder is Replicator's point-and-click front end, inside Isaac Sim:

1. `jwst-gui isaac`, connect the viewer, File > Open a stage (section 10.2).
2. Tools > Replicator > Synthetic Data Recorder.
3. In the recorder panel set the output directory to
   `/data/scratch/<you>/sdrec_demo`, set a small number of frames (for
   example 20), and enable the RGB and distance-to-camera annotators. The
   semantic and instance annotators only produce output once prims carry
   semantic labels - that labeling is part of Group 2's pipeline, so on the
   raw NASA model leave them off.
4. Start. The recorder steps the timeline and writes numbered frames; open
   the PNGs from JupyterHub (`~/scratch/<you>/sdrec_demo`).

The scripted equivalent of that panel (annotators + writer on a render
product) is what the real SDG jobs run at scale.

### 13.5 Cosmos 3: generated inspection video from a single frame

NVIDIA Cosmos 3 Nano (the local variant of the Cosmos world foundation model)
runs on one workstation GPU and turns a rendered JWST frame into a short
photorealistic inspection video - the benchmark team's SDG augmentation lane.
It has its own command with the same fail-fast conventions as `jwst-gui`:

```bash
jwst-cosmos test    # checks the whole lane (venv, weights, input, GPU) - no GPU used
jwst-cosmos run     # image2video on one Slurm GPU, about 21 min at default steps
jwst-cosmos run /path/to/frame.png /path/to/prompt.txt   # your own input
```

Defaults are the validated JWST SDG frame and inspection prompt; knobs:
`COSMOS_INPUT`, `COSMOS_PROMPT_FILE`, `COSMOS_STEPS` (default 35),
`COSMOS_OUT` (default `/data/scratch/$USER/cosmos_<utc>`). Each run writes
`vision.mp4` plus a `sidecar.json` (model revision, input sha256, knobs, wall
clock) next to it. A reference output lives at
`/data/shared/datasets/cosmos3_smoke/out/jwst_i2v/vision.mp4`. Larger Cosmos
variants (Super) do not fit the local GPUs; that is what the Brev burst lane
is for (section 6).

---

## 14. Ask Jensen: a real-time NVIDIA insider you can talk to

Ask Jensen puts a photorealistic, low-latency conversational avatar on your
screen - a funny, quick-witted NVIDIA-insider character who insists his name
is Temu Jensen (call him Jensen and he will correct you) and who knows this
project (the project brief and docs are part of his context), NVIDIA products,
and the NASA/JWST side. Talk to him like a person: he listens, watches,
interrupts naturally, explains things with analogies, and answers in speech
with full facial animation. Use him to sanity-check a plan, prep for a
review, or as an extra voice in a team meeting. Measured on this box: he
starts answering about half a second after you stop talking (439-530 ms
across the validation calls).

Honesty note: he is an AI character with a synthetic face and voice - not the
real Jensen Huang (hence the name) - and he will say so if you ask.

### Run it on your laptop (best: floating torso over your desktop)

Linux: copy the AppImage once and run it (needs `libfuse2`, a mic, and
Tailscale up):

```bash
scp <you>@jwst-ws:/data/shared/tools/AskJensen-x86_64.AppImage ~/
chmod +x ~/AskJensen-x86_64.AppImage
~/AskJensen-x86_64.AppImage
```

Jensen appears as a floating torso over your apps: drag the top edge to move
him, hover for controls (Mute, CC captions, End). Closing the window ends the
call and releases the session.

You do not have to speak: the text box at the bottom takes typed questions -
write one, press Enter, and Jensen answers out loud (about 1.2 s from Enter to
speech on the validation calls). Voice and typing mix freely in one
conversation; Mute the mic if you only want to type.

### Any OS: browser fallback

```bash
curl -X POST http://jwst-ws:8600/conversation
```

Open the returned `conversation_url` in any browser (Chrome recommended) and
allow the microphone. Same conversation, in a tab. `End` = close the tab; the
session auto-ends shortly after you leave.

### Meetings

The room admits multiple participants: one person starts a session (app or
browser), shares the link with the room, and Jensen joins the discussion -
he can help scope work, poke holes in plans, and answer stack questions live.

### Budget and manners

Jensen runs on a metered external service (Tavus CVI): one conversation at a
time, calls cap at 30 minutes, and there is a shared daily minutes budget. If
you get "Jensen is in another conversation" or "budget spent", that is the
cap working - try later. End your call when you are done; do not park him in
a corner listening to nothing.

### Temu Jensen in chat: WhatsApp and Slack

The same character answers in text on WhatsApp (DM him, or tag him in the project group) and on Slack (DM, or mention him in a project channel; replies land in the thread and he reads the earlier thread messages for context).

He acts with your own permissions, not just chats: he can read your files and job logs, check your queue and GPU budget, look up tasks and boards on Temu Notion, check your notebooks on Temu Colab, and reset your workstation password after confirming it is you. Anything an admin can do stays with the admin.

Send images and voice notes as part of your question: a screenshot of a Slurm error or a photo of a whiteboard is read by a local multimodal model, and he answers about its exact content. Nothing you send leaves the project's own machines.

- **WhatsApp:** message from the phone number on the roster; in the group he answers only when tagged, named, or replied to.
- **Slack:** your Slack account must be linked to your workstation account (ask the admin once); in channels he answers only when mentioned.
- **Answers in a group or channel:** kept to what any member may see; ask privately for anything about your own account.

---

## 15. Temu Notion: project management in your browser

Temu Notion is the project's planning app, running on the workstation only (Tailscale, no cloud, no separate account): the shared teamspace with every team's tasks, boards, and timelines (rolling up to one master timeline on the HQ page), program milestones with countdowns, meeting notes, a team directory, full-text search, and Temu Jensen built in. He answers project questions and can create or update tasks, pages, and timelines, acting with your own permissions.

Launch it from the **Temu Notion** icon on your desktop, or run `temu-notion` in any workstation terminal (SSH or JupyterHub New > Terminal). It prints a one-time link; a desktop session opens it, and over SSH you paste it into the browser on your laptop. The site is http://jwst-ws:8800. There is no password. Sign out from the bottom of the sidebar when you want that browser to need a fresh link.

![Temu Notion HQ Home: teamspace sidebar, countdown cards, and the program milestone timeline.](assets/_workstation/screenshots/temu-notion/temu-notion-hq.png)

HQ Home is the landing page: countdowns, the program milestone timeline, and links into each group. The left sidebar is Search, HQ Home, Temu Jensen, Meeting Notes, then the teamspace pages (each group, Program Milestones, Team Tasks, Team Directory). Ctrl+K searches every page you can read.

Each group page carries a live board, timeline, and table filtered to that team's tasks. Drag a card between status columns to update it. Click a card to open the task as a page. The same rows appear on the master timeline, so an edit in one place shows up everywhere.

![A group board in Temu Notion: Not Started and Done columns for that team's tasks.](assets/_workstation/screenshots/temu-notion/temu-notion-group.png)

Type `/` on a page for headings, to-dos, boards, and the rest of the block types. The TJ button at the bottom right opens Temu Jensen on any page; ask him to update a task or summarize a meeting, and he works as you.

The same content is scriptable from the shell with `temu-notion-ctl` (run it with `help`). The full guide is `temu_notion.md` in the shared tree.

---

## 16. Lessons learned (so your runs work the first time)

Every item below is a real failure hit while validating this stack, with the
fix. Following them avoids the same dead ends.

- GPU PyTorch: use the shared envs. A stock `torch` wheel is built for older
  GPUs and dies on this Blackwell card with "no kernel image is available for
  execution on the device". The shared `jwst-base`/`jwst-rl` carry a Blackwell
  build (sm_120); do not `pip install torch` over them.
- Isaac Sim / Composer containers need the EULA accepted or they exit at
  startup: `jwst-gui`/`jwst-stream` set `ACCEPT_EULA=Y` and `PRIVACY_CONSENT=Y`
  for you; if you launch the container by hand, pass them too.
- When you launch the container yourself, add `--no-container-entrypoint`
  (otherwise the image auto-starts the streaming app and appears to hang) and
  `--container-writable` plus the ov-cache mount (so Kit can write its shader
  cache; without it the first RTX frame is extremely slow or fails).
- Isaac Lab's `./isaaclab.sh` needs a real terminal type and a clean env: run
  with `TERM=xterm-256color` and `unset VIRTUAL_ENV` first. A leftover
  `VIRTUAL_ENV` makes it look for the wrong Python and error out.
- rl_games requires the batch size to divide evenly: if you override
  `--num_envs`, keep `num_envs * horizon` a multiple of the minibatch size, or
  training asserts immediately. The task defaults are safe.
- Anything broken on the workstation side shows up in `jwst-gui doctor` - run
  it before debugging by hand; every launcher also preflights its own
  dependencies and stops with the exact fix instead of burying the error in
  kit log noise (full logs land in `/data/scratch/$USER/logs/`).
- Streaming: enter the Server IP and BOTH ports exactly as your launch printed
  them (each session gets its own signal/stream port pair), and wait for the
  READY line before you click Connect. A black client usually means you
  connected too early, typed the wrong port pair, or (on Windows) typed
  `jwst-ws` as the server: the client app does not resolve MagicDNS names, so
  use the tailnet IP from `tailscale ip -4 jwst-ws`.
- A stream that goes black right after opening a very large stage is shader
  compilation stalling the render loop, not a crash (assets themselves load
  from the local store now). Wait for the terminal log to settle, then
  reconnect or View > Reload. Second loads are fast.
- Path-traced captures: dome lights black out path tracing on Isaac Sim 6.0.1
  (found on this box 2026-07-07). Light PT scenes with distant/sphere lights;
  keep dome lights for the realtime viewport. `jwst-gui render` handles this
  automatically (sun-only by default, `RENDER_DOME` opt-in).
- Rendering a converted GLB/USDZ that has no lights gives a black frame. Author
  a sun/dome light (and keep textures next to the converted USD) before you
  render or capture. For Replicator, let the scene warm up a few hundred updates
  and set RT subframes before writing, or early frames are noisy/black.
- The path-traced viewport may log an OptiX denoiser
  `OPTIX_ERROR_INTERNAL_ERROR` on the current driver; it is cosmetic - frames
  still accumulate and export correctly.
- Replicator on-demand captures: `rep.orchestrator.step()` already waits for
  completion - calling `rep.orchestrator.wait_until_complete()` after it in a
  running app deadlocks the whole session (hit while building the pilot's G
  sweep). Call `step()` alone.
- A PhysX `raycast_closest` cannot skip a collider (an invisible keep-out
  shell blocks the ray even though you cannot see it). To measure through
  ignorable colliders use `raycast_all` and take the closest hit whose prim
  you do not ignore - that is how the pilot's rangefinder works.
- In an interactive Isaac Sim app, SPACE is the play/pause hotkey: if your
  script binds SPACE (the pilot uses it as the brake), force the timeline to
  keep playing every frame or the first SPACE press silently freezes physics.

---

## 17. Version control: Git Temu

Git Temu is the project's own source forge, running on this workstation and reachable only over the private network: one canonical monorepo, one personal fork per member, pull requests, reviews, protected branches, and commit statuses. There is no GitHub, no GitLab, and no password - the Linux account you are already logged in as is your identity, attested by the kernel when `git-temu` signs you in.

Open it from the **Git Temu** icon on your desktop, or run `git-temu` in any workstation terminal (including your IDE's remote terminal): it prints a one-time link and opens it on a desktop or in the browser on your laptop when you are in VS Code, Cursor, or JetBrains over SSH. In an IDE it also prints a loopback link and opens that through the editor's SSH tunnel, so sign-in works even if the tailnet name times out. Over plain SSH, paste either printed public link into the browser on your laptop; the command prints it twice, by the workstation's full tailnet name and by numeric address, so one of the two opens wherever Tailscale is signed in. The site is http://jwst-ws.tail95855c.ts.net:3970. Signing in lands you on your own page.

![Git Temu home: left sidebar, the live-update pill, open pull requests split into Needs Your Action, Drafts, and Other Groups, then your fork and daily loop.](assets/_workstation/screenshots/git-temu/git-temu-home.png)

That home page is yours, and it sorts open pull requests by who has to act. **Needs Your Action** holds your own requests, the ones where the next step is yours (a review requested from you, or a request in your team's lane that is ready for you to merge), and the rest of your scope with the person the next step belongs to. Your scope is your team's merge lane (Groups 2 and 3) or your team package (Group 1). Drafts (a `WIP:` title) never count as needing action; yours and those in your scope sit in a separate **Drafts** card until the author takes `WIP:` out of the title. **Other Groups** lists every other open request by group for visibility, each row naming who merges it and who acts next. The page keeps itself current while it is open: the pill beside your name shows when it last updated, new or changed rows flash green, and it pauses while the tab is hidden and catches up when you come back. Below that come your fork and the four-command daily loop, your recent activity, the repositories you can reach, and the published source generations at each group root. The left sidebar is on every page: Home, Projects, Groups, Pull Requests, Issues, Milestones, Notifications, Activity, and Temu Jensen at the bottom. On a wide screen, drag its right edge to resize it (double-click to reset) or press the panel button at its top right to fold it to a slim rail that keeps a Temu Jensen button; on a phone it sits on top, folded to one line until you press **Menu**. On a pull request or issue, **Hide side panel** above the conversation removes the reviewers and labels column for a full-width conversation. Your browser remembers these choices on every page. Click Temu Jensen to open the chat drawer; he already has your forge context (section 17.8).

Open a repository from Projects or from a card on the home page. The repo view is the familiar code / issues / pull-requests layout, with **New pull request** on the request list.

![Git Temu pull requests for the canonical repository: open and closed requests, labels, and New pull request.](assets/_workstation/screenshots/git-temu/git-temu-pulls.png)

The full member guide is `/data/shared/admin/gittemu/git-temu_readme.md`; your team package carries `CONTRIBUTING.md` and `docs/governance/gittemu.md`.

### 17.1 First-time setup

Run these once on the workstation:

```bash
git-temu login    # mints a repository token bound to your account; no password anywhere
git-temu clone    # clones your personal fork into ~/jwst_inspect, adds the canonical remote
```

Set `git config --global user.name` and `user.email` if you have not; commits carry your own name and email. If you still have a clone from the GitLab era, move it aside - that history is preserved inside the canonical repository and the old clone will show spurious modified `.usda` files from the old LFS filter.

### 17.2 The daily loop

```bash
cd ~/jwst_inspect
git fetch canonical
git checkout -b <you>/<topic> canonical/main
# work and test in your clone; run in your private scratch or your team's runs/ folder
git push origin <you>/<topic>
git-temu pr
```

`git-temu pr` opens the compare page for your branch against canonical `main`. Fill the request body with the study, experiment, attempt, and evidence paths it belongs to (17.7), then ask a teammate to review. `git-temu status` prints your account, fork, current branch, and open requests.

**Name the task in the title.** Start the title with the task card the work serves, such as `G1-21 Mission contract draft`, or `WIP: G1-21 Mission contract draft` while it is a draft (keep `WIP:` first). Take the ID from your group's section of `project_alignment.md`, and link the card in the description as `http://jwst-ws:3970/gittemu/task/G1-21`, which opens that card from the live alignment document. Name each card when the request serves several. When the work serves no card, say so in the description. Nothing is refused for a missing ID, but most work serves a card, and the ID is what ties a request to its card and its evidence.

**State the Findings and the Conclusion.** Every pull request carries a `## Findings` section (what the work established, with the numbers from its own artifacts and the `records/` paths behind them) and a `## Conclusion` section (the definite outcome and what it means for the task card), each with real content in your own words. This is a hard rule for every member and every agent: Git Temu refuses to open, save, or merge a ready request without both. A draft (a title starting with `WIP:`) may be opened and edited without them, but WIP cannot come off until both are there. The `gitemu-ci/findings` check shows the verdict on the request page, and a refusal names what is missing while keeping what you typed. Write them before you submit a ready request or take WIP off. If the result is still inconclusive or needs more investigation, it is not ready for a pull request: keep working until the conclusion is definite. The Git Temu member guide, section 5, Findings And Conclusion, has the details.

**Sharing a branch with a teammate (Groups 2 and 3).** Every member of your team has write on every teammate's personal fork, so two of you commit to the same branch with nothing to grant and no second fork. Add the teammate's fork as a remote and push to the branch directly:

```bash
git remote add <fork owner> http://127.0.0.1:3970/<fork owner>/jwst_inspect.git
git fetch <fork owner>
git checkout -b <topic> <fork owner>/<topic>
# commit, then push back onto the same branch
git push <fork owner> <topic>
```

- **Access follows the roster.** A fork is shared with the rest of its owner's team within two minutes of `git-temu clone` creating it, and someone who leaves the team loses it on the same cadence. The grants show under the fork's Settings, Collaborators and are kept in step with the roster, so ask Arthur rather than removing a teammate there.
- **"Repository not found" on fetch.** The teammate has not run `git-temu clone` yet, the fork is younger than two minutes, or the account is not on your team. Do not fork their fork.
- **Who merges.** Either of you can open the request; in your team lane the author or any teammate merges it once the gate is green, with no separate approval (17.3).
- **Use a team fork for whole-team work.** Fork the canonical repository once into your team organization (`benchmark` or `autonomous`) and every member of the team has write on every branch of it through the team's `members` group. This suits work that more than two people touch:

```bash
git remote add team http://127.0.0.1:3970/<your team>/jwst_inspect.git
git fetch team
git checkout -b <topic> canonical/main   # or: team/<topic> to join one
git push team <topic>
```

`git-temu pr` follows the branch: it reads the remote you pushed to and opens the compare from that fork, whether it is your own, a teammate's, or the team fork, and tells you when the fork is not yours. A branch that was never pushed falls back to your own account. You can always open the compare page directly instead:

```
http://jwst-ws.tail95855c.ts.net:3970/jwst-inspect/jwst_inspect/compare/main...<fork owner>:<branch>
```

Nothing else changes. The gate still runs on the prospective merge, and the merge lane is still decided by who presses Merge and which paths the request changes, never by which fork the branch came from.

**Group 1 (Digital Twin) does not have this.** Digital Twin forks are not shared automatically, and branch sharing on the Digital Twin package stays under the administrator, so arrange it with Arthur rather than granting it yourselves. Digital Twin members neither search for teammates nor appear in another group's search, and the Digital Twin organization does not allow members to create repositories in it.

### 17.3 Review and gates

Every request to canonical `main` goes through three things, all visible on the request page:

- **Review and merge lanes:** who may press Merge depends on the paths the request changes. A request whose every changed path is under `benchmark/` is in the benchmark lane, and one confined to `autonomous/` is in the autonomous lane: any member of the owning team's Unix group (`jwst-benchmark`, `jwst-autonomous`), the author included, merges it once the gate is green, with no separate approval; the forge refuses the literal self-approve click for everyone, so in a lane the merge itself is the team's approval and a teammate's review is advisory. Every other request (anything touching `digital_twin/`, the repository root, a path outside your lane, or both lanes at once) is reviewed and merged by the administrator (`apmc5`); a request that mixes lane paths with other paths waits for the administrator or gets split. Merge when checks succeed is not available in a lane. Pushing a new commit dismisses earlier approvals, so a reviewer approves the commit they actually read. The full rule is `/data/shared/docs/gittemu_merge_lanes.md`.
- **Gate check:** `gitemu-ci/gates` runs on the prospective merge, under Slurm, as a credential-free CI account: the frozen-path check, the layout and hygiene tests, and a compile pass. The status is bound to your exact head commit, so a new push gets a new run.
- **Pre-receive gate:** when the merge lands, a root-owned hook re-checks the tree and refuses generated content, unknown top-level entries, executed notebook payloads, and any drift of frozen historical paths. It refuses administrators too.

Direct pushes to `main` and to every other canonical branch are rejected for everyone but the administrator; a lane merge that reaches outside its lane is refused by the gateway and by the root-owned pre-receive gate. A merge changes nothing on disk by itself - the publisher then writes the merged commit as a new read-only generation and installs it at your group root, so "live" means "readable at `/data/groups/<your team>`".

### 17.4 Your team's own space

Each team also has its own private organization on the forge, named after the team (`digital_twin`, `benchmark`, `autonomous`). Create repositories there with whatever layout your team wants; the other teams cannot see them. Reach yours from Projects or Groups in the left sidebar.

**You do not have to use Git Temu for your team's internal work.** Use it where it helps and keep your own arrangement where that works better. What does go through the forge is anything crossing a team boundary: the canonical monorepo, the `interface/` contracts other groups consume, and anything published for another group to read. That is the part someone outside your team has to be able to review and reproduce.

### 17.5 What git carries, and what it does not

- **Git carries** code, notebook scripts, authored configuration, `interface/` contracts, `sbatch/` scripts, analysis recipes, protocols, and documentation.
- **Git never carries** run outputs, executed notebooks with payloads, caches, checkpoints, datasets, renders, or secrets. The gate refuses them and `.gitignore` keeps most of it out for you.
- **Large artifacts** publish to the shared trees instead (`/data/shared/assets`, `datasets/`, `checkpoints/`) with a manifest. Anything over 100 MB, or any new dataset, goes through the admin first.
- **Runs** happen in a unique attempt root, never inside the clone: your private `/data/scratch/<you>/`, or, in Groups 2 and 3, the team run folder `/data/groups/<team>/runs/`, which every teammate can read and continue without a push. Group 1's `runs/` belongs to its read-only published root, so Group 1 runs stay in scratch.
- Read-only git works for everyone everywhere on the box (`git log`, `git status`, `git diff`).

### 17.6 Publishing something the other groups will use

`/data/shared/assets` is where a group publishes a deliverable another group consumes, and nothing lands there without the administrator approving it:

```bash
jwst-asset-publish request --group <your team> --source <path> --name <asset> --note "what this is"
jwst-asset-publish list          # pending requests
```

The request records a sha256 manifest of every file at the moment you ask. The administrator re-verifies those hashes and either approves - which copies the artifact in root-owned and read-only with its manifest and a sidecar naming requester, approver, and time - or refuses with a recorded reason. Your source must sit under your own group tree or your scratch, and you can only request for a group you belong to. Work inside your own group tree needs no approval; only the shared cross-group tree does.

### 17.7 Recommended repo layout

**This is a recommendation, not a rule.** Your team owns its tree and can lay it out however it likes. What is strongly encouraged is that the layout be *research-focused* rather than calendar-focused, because the deliverable is a reproducible benchmark and every number in the paper has to trace back to the run that produced it.

The Digital Twin group runs the reference version of this scheme, having moved off week-numbered folders after M2. The real thing is readable at `/data/groups/digital_twin`, and its `README.md` section 2 explains it:

```text
<team>/
  README.md  CONTRIBUTING.md      what the team owns; how to work in the tree
  research/                       registry.yaml, questions/, studies/<study>/, timeline/
  notebooks/                      jupytext sources: experiments/<study>/, syntheses/<milestone>/
  config/                         common/, studies/, experiments/, releases/
  src/                            the importable library plus programs/ entrypoints
  analysis/                       metric definitions and cross-run analysis
  interface/                      v1/ frozen contracts other groups consume, v2/ proposals
  data/                           citations, licenses, dependency identities, reference data
  assets/                         small authored sources and descriptors only
  environment/                    dependency locks and platform descriptors
  sbatch/                         Slurm entrypoints
  tests/                          gates: schema, integration, layout, preservation
  tools/                          attempt allocation, freeze, and catalog tooling
  docs/                           methods, guides, findings, publications, governance
  plans/                          baselines/ immutable revisions, active/ the current plan
  releases/                       small release records pointing at retained payloads
  archive/                        frozen historical source, kept tracked
```

Beside that tracked source, at your group root and outside git, sit `records/` (sealed milestone closures and retained run records), `agent_logs/`, and `decisions.md`. The publisher never touches those.

**The idea that makes it research-focused is study, experiment, attempt.**

- A **study** is a standing research question that outlives any one week - "how faithful is the reconstructed scene", "how do the materials behave radiometrically". It owns a README, its protocols, its experiments, its analysis, and its findings.
- An **experiment** is one planned comparison inside a study, with a protocol and a configuration that names every knob it varies.
- An **attempt** is a single execution of an experiment, in a unique root under your scratch or your team's `runs/` folder. When an attempt reaches a terminal state you seal it into `records/` with a manifest; a correction is an addendum, never an edit.

A pull request then cites the study, the experiment, the attempt, and the evidence path, so a reviewer can walk from a claim straight to the bytes behind it. That traceability is the point, and it is what week-numbered folders lose: weeks close, questions do not, and a result filed under `week_04/` is orphaned the moment its question outlives the week.

Two smaller conventions are worth copying whatever else you do. Keep configuration out of code, so running a variant is a config change rather than an edit. And write notebooks as jupytext scripts (section 7.1), so diffs stay readable and a syntax error surfaces before a kernel ever starts.

### 17.8 Temu Jensen inside the forge

Temu Jensen is built into Git Temu: open the panel from the bottom of the left sidebar on any page. He signs in as you, and the forge hands him your context before you type anything - who you are and which team, your fork and clone state, your open requests and their gate states, the canonical repository layout, and the published generations. You do not have to explain the setup.

Ask him to read a pull request diff, summarize what changed, check why a gate is red, find the request that touched a file, or draft a request body for a branch you already pushed. He works through your own account, so he sees exactly what you can see and nothing more.

What he cannot do is approve, merge, or publish. Those need a human, and the forge refuses them for agent credentials no matter how the question is phrased. The same restricted surface is available in a terminal as `gittemu-agent` (run it with `--help`).

---

## 18. Rules that keep one shared GPU usable by 18 people

- **Parallelize unique work:** Before adding workers or a second job, define non-overlapping inputs, deterministic per-item seeds, distinct output paths, aggregate VRAM, checkpoints, and a matched throughput test. `GPU_parallelism.md` contains the code patterns and the decision rule. More slices do not parallelize serial code, and two identical commands writing the same directory are duplicated work.
- All GPU work through Slurm - enforced by the kernel, not by trust. Long runs
  are `sbatch` on the `long` partition, not interactive sessions held open for
  days.
- Ask for the slices you need, not the ceiling: `--gres=shard:N`, or let
  `jwst-submit --min A --max B` or `--vram 8G` size the request against what is
  free. Everyone's jobs share the one 32-slice card, so an oversized request
  crowds all three groups. Staying inside your VRAM budget
  (`jwst-gpu-budget`) is what keeps other
  people's jobs from failing to allocate memory, and in the shared envs that
  budget is now enforced for you. Full rules: `slurm_policy.md`.
- Size cores and memory as carefully as slices. Nothing is killed for asking too much: a slice request above 12 is clamped to 12 at submit, and you are told why.
- Need more than 6 slices? That is an administrative window: ask the admin with the job, the reason, and the duration. It is a normal request, not a favour.
- Release slices you are not using; logging out of JupyterHub stops the server and its Slurm job; an idle server also stops after 1 h and an idle kernel after 2 h, both with warnings in the page first; exit streaming
  sessions when done.
- No `sudo`, no Docker group, no reboot/power-off. GPU containers run
  unprivileged via Slurm + Enroot. Do not raise GPU power limits.
- Keep large working outputs in `/data/scratch`; it is overflow storage and is not deleted by age. Respect
  quotas; do not fill `/data`.
- Disk limits per person are 200 GB on `/data`, 100 GB in your home and 500 GB on
  `/data/scratch`, plus a ceiling on any single file. They are being applied
  filesystem by filesystem, so treat them as the budget you are held to rather
  than as something that will stop you at the moment you cross it.
- Never copy a shared tree into your own space. Read shared data where it lives.
  A nightly report hashes large files across every tree and names duplicated
  content with its owner and its size. A copy it proves identical, byte for byte,
  to one that already exists elsewhere can be removed by the admin; it goes to a
  quarantine for 30 days first, so ask if you still need it.
- Which of those files anybody actually uses is observed, not guessed, and you
  should know that it is. Two of the three filesystems here are mounted so that
  access times never move, so the only honest way to tell a working copy from an
  abandoned one is to watch. A service records opens, reads and writes against
  the specific large and duplicated files the report already named, together
  with the account, the process and the Slurm job behind each one. It watches
  only those files, it never reads their content, and it watches nothing else on
  the box. The point is to avoid deleting something you are still using: a copy
  the admin can see you working with is not treated as waste, and a duplicate
  nobody has touched is not deleted on that basis until there has been enough
  tracking for the silence to mean anything.
- Your login session gets no swap. A process that hits its memory ceiling fails
  to allocate instead of paging the whole machine out, which is the trade that
  keeps the box usable for everybody. Ask for more `--mem` rather than working
  around it.
- Up to 12 running and 24 queued jobs per partition, with your running jobs holding at most 6 slices between them. If you split work across jobs, make the split explicit on the command line (a shard index, a frame range, a distinct output path) so `squeue` shows jobs doing different things.
- CPU-only work belongs on the `cpu` partition: 64 CPUs, 192 GB, seven days, no
  GPU. The box uses a tiny fraction of its 128 threads, so this is the fastest
  way to get your GPU work started sooner. See section 20 of the GPU policy.
- If a GPU shows "out of memory" but nobody is training, a process may be stale
  - ask the admin. Anything blocked that you legitimately need - ask, do not
  work around it.

### 18.5 Your own AI coding tools

You may use the AI coding assistant of your choice on the workstation - Claude
Code, OpenAI Codex, Google Antigravity, Gemini CLI, GitHub Copilot, and
similar all work from your account. The ground rules:

- Install into your own home (npm prefix, pipx, or a tarball under `~`), not
  system-wide; none of these tools need sudo for a user install. The system
  Cursor install stays admin-only.
- Your API keys and logins are personal credentials. Keep them in `~` (your
  home is private), never in `~/team`, `/data/shared`, or git.
- Assistants and their agents run inside your login session, so your per-user
  caps apply (8 CPU threads, 16 GB RAM outside Slurm). An agent that compiles
  or crunches data counts against you like any process you run yourself.
- GPU work an agent triggers goes through Slurm like everything else
  (section 6). GPU use outside the scheduler is not flagged after the fact any
  more - it is refused by the kernel. An agent that runs `python train.py`
  directly will see something like:

  ```
  RuntimeError: Found no NVIDIA driver on your system
  CUDA_ERROR_NO_DEVICE: no CUDA-capable device is detected
  ```

  The driver is fine and the card is there; your login session simply has no
  access to it. Have the agent submit the work instead
  (`srun -p interactive --gres=shard:2 --pty bash`, or `sbatch`), and tell it
  that in your instructions file so it stops retrying. `jwst-gpucheck` prints
  the same diagnosis in one line if you are unsure which case you are in.
- The box stays private: your tools get outbound internet, but the home LAN
  is unreachable, name resolution stays on the workstation's resolver, and
  reverse-tunnel services that would publish a workstation port to the public
  internet (ngrok, cloudflared tunnels, serveo, and similar) are blocked.
  Never expose a workstation service; if you think you need to, ask the admin.
- You own what your account does. Review the commands an agent proposes
  before letting it run them, especially anything that writes to `~/team` or
  shared paths.

### 18.6 The project agent standard

Every agent on this box works from one shared instruction set, so a Claude Code
session, a Codex session, and an Antigravity session all follow the same project
brief, engineering standards, notebook rules, and logging format. You do not
have to configure anything; it is already in place.

- `AGENTS.md` sits at `/data`, `/data/shared`, `/data/groups`, and in your own
  team folder, with `CLAUDE.md` and `GEMINI.md` as identical copies. Every tool
  reads the nearest one automatically.
- Your home already has a global copy for each tool family:
  `~/.claude/CLAUDE.md`, `~/.codex/AGENTS.md`, and `~/.gemini/GEMINI.md`, so the
  standard applies from any directory, including outside `/data`.
- Claude Code also loads a machine-wide copy that individual settings cannot
  switch off.

These files are owned by root and are read-only. Do not edit or delete them and
do not copy an edited version over one. If something in the standard is wrong or
blocks real work, ask the admin to change it at the source; a local edit would
be reverted on the next deploy. Personal preferences belong in your tool's own
settings or in a `CLAUDE.local.md` inside your working directory, never in the
shared files.

The standard tells every agent the same two operating rules. Shared trees
(`/data/shared` and the published source at `~/team`) are for shared
applications and published copies after merge, not for live edits or live
runs; author in `~/jwst_inspect`. Group work
happens in `/data/groups/<your team>`. Allocate and
attach a job from the starting point you are in (JupyterHub, a shell, or the
editor): section 6.1. Point the agent at this README (`student_README.md`) and
at `implementation_plan_kickoff.md`.

Every agent session writes one log. If a session changes a file, submits a job,
or produces an artifact, it writes a single markdown log plus one row in
`index.csv`, under the folder for the scope it touched:

```
/data/groups/<your team>/agent_logs/     # team work
/data/shared/agent_logs/                 # cross-team or whole-project work
```

The filename convention, header fields, and the seven required sections (goal,
files changed, commands run, evidence paths, decisions, gates touched, result)
are specified in the standard itself, so pointing your agent at `AGENTS.md` is
enough. You can add logs and edit your own but not other people's. A scope,
pin, or access change also gets a one-line entry in that scope's `decisions.md`.

---

## 19. Where to go next

- The GPU optimization and concurrency guide: [GPU_parallelism.md](GPU_parallelism.md).
- Your team's `README.md` and `interface/` at your group entrance `~/team/`
  (Digital Twin also has a `START_HERE.md` reviewer path) - start there.
- The Git Temu member guide, with every command and every refusal explained:
  `/data/shared/admin/gittemu/git-temu_readme.md` (section 17).
- A compact guided tour of the whole visual stack (Composer, Isaac Sim +
  the Replicator recorder, Isaac Lab GUI training, all via the commands
  above): `readme_demo.md` in the shared tree.
- The ambitious version of the project (optional, beyond the baseline):
  [stretch_goal.md](stretch_goal.md).
- Every dataset's source, size, and checksum: `/data/shared/raw/manifest.csv`
  (mirrored with the data itself in `data/` of the canonical monorepo; see
  [data/README.md](data/README.md)).
- Helper commands on your `PATH`: `jhub` (print or open JupyterHub, section 7), `temu-colab` (sign in to shared notebooks, section 7.2; guide `temu-colab-readme.md`), `jwst-gui` (launch a UI, fly the microsat, run the PhysX or Isaac Lab demos, or render a preview), `jwst-gpucheck` (GPU health + baselines), `jwst-stream` (raw streaming launcher), `ask-jensen` (the conversational avatar, section 14), `temu-notion` (sign in to the project management app, section 15), `git-temu` (sign in to the forge; `login`, `clone`, `status`, `pr`, section 17), `jwst-asset-publish` (request a cross-group publication, 17.6). Run any of them with no arguments for usage. The same launchers sit on your `~/Desktop` as one-click icons (section 9.4).
- The helper scripts themselves are on your `PATH` if you want to see exactly what they do - the pilot (`_pilot_microsat.py`, `_pilot_event_mmod.py`) is a complete worked example of PhysX forces, scene-query sensors, Replicator captures, and USD authoring in one app.
- Questions, blocked access, or a GPU that looks stuck: ask the admin. Do not
  work around a control.
