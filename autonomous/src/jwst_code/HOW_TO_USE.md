# How to Use JWST Autonomous

Restart the API after updating the package so new flights use the current code and flight controls.

**Runtime:** Flights use the Isaac Sim and compatible Isaac Lab packages in the selected Python environment.
The scripts activate `<ISAACLAB_ROOT>/env_isaaclab/bin/activate`; the default root is `/data/shared/env/IsaacLab`.
The current workstation environment has Sim **6.0.1.0** and Lab **6.1.11**; these are separate package versions.
The launcher records those versions without requiring Sim 6.1 or switching environments automatically.
If the platform provides a different compatible installation, set `ISAACLAB_ROOT` before starting the Dashboard
or a worker. Installing a container alone does not change this Python environment; new runtimes need native testing.

All modes use one Kit cache rule: `~/.cache/jwst_inspect/isaac-sim-<installed-version>/<scene>/`.
For the current workstation, the version folder is `isaac-sim-6.0.1.0`.
To choose another writable base, set `KIT_PORTABLE_ROOT`; version and scene are appended automatically.
Use a path without spaces and do not also pass `--portable-root` through `--kit_args`.
The worker log and `manifest.json` record the selected Sim/Lab versions and final cache path.
Flight results still use `/data/scratch/<user>/jwst_dashboard/<run-id>/`; the Kit cache is separate.

## 1. Start and stop the Dashboard on the workstation

Use your own workstation username in place of `name`. Run these commands in **PowerShell on the computer where you will open the browser**.

### 1.1 Personal repository

**Start:**

```powershell
$ws = "name@jwst-ws"
$dashboard = "~/jwst_inspect/autonomous/src/jwst_code/sbatch/run_dashboard.sh"
$apiPort = ssh $ws "bash $dashboard"
ssh -N -o ExitOnForwardFailure=yes -L "8089:127.0.0.1:$apiPort" $ws
```

Open **http://localhost:8089/** and keep PowerShell open. Select **Simple** or **Group 1**, then **Start run**. **Live WebRTC** starts your own streamed GPU Slurm job; otherwise it starts a headless GPU Slurm job.

**Stop:** first click **Stop & keep results** and wait for the flight to finish. Press **Ctrl+C** in PowerShell to close the tunnel, then run:

```powershell
ssh $ws "bash $dashboard --stop"
```

### 1.2 Shared `/data` repository — other teams

The shared launcher exists at the path below. **Use this route only after the administrator deploys the current package and authorizes running from this shared checkout.** Current workstation policy directs members to run personal copies; until that changes, obtain the shared code in your personal repository and use 1.1.

**Start, when authorized:**

```powershell
$ws = "name@jwst-ws"
$dashboard = "/data/groups/autonomous/jwst_inspect/autonomous/src/jwst_code/sbatch/run_dashboard.sh"
$apiPort = ssh $ws "bash $dashboard"
ssh -N -o ExitOnForwardFailure=yes -L "8089:127.0.0.1:$apiPort" $ws
```

Open **http://localhost:8089/**. Your workstation account owns the jobs and personal output directory. No team-specific GPU identifiers are needed.

**Stop:** click **Stop & keep results**, wait, press **Ctrl+C** in PowerShell, then run:

```powershell
ssh $ws "bash $dashboard --stop"
```

For both routes, keep the same account and launcher path for start/stop. Stop the old API before switching repository paths. Closing the browser or tunnel alone does not stop the API.

Above Pause / Stop, **Abort** and **Hover** each have one button. Their labels follow the actual flight phase:

| Control | Available when | Result |
| --- | --- | --- |
| **Abort now** | Inspecting or hovering | Retreat outward from the current position, then circle at the outer radius. |
| **Return to inspect** | Retreat complete; circling outside | Return inward from the current position and resume inspection. |
| **Hover** | Inspecting | Save the current position, brake and return to that point, keeping the camera aimed at JWST. |
| **Continue inspection** | Hovering | Release position hold and resume inspection in the same episode. |

Commands apply at the next control-step boundary; Hover saves the physical position at that boundary, not the eventual braking endpoint. The Abort button shows disabled **Retreating…** or **Returning…** during transit. Both maneuver buttons are disabled while paused. Hover is available again after inspection resumes; repeated hover and retreat sequences preserve episode history.

**Hover keeps physics, camera pointing, step count, evaluation and capture running. Pause suspends the simulation.** Hover holds the existing NBV goal; a completed coverage cycle restarts only after inspection resumes. Capture stays active in every phase at the selected cadence; the Dashboard default is **100 steps per RT/PT pair**. Success does not end the flight early.

## 2. Direct launch on the workstation — administrator

Open `launchers/run_dashboard.py` in VS Code or another Python IDE, select the workstation's existing **Isaac Lab Python environment**, and click **Run Python File**. Open **http://localhost:8088/** on that workstation.

The streamed worker detects the workstation Tailscale address. Set `JWST_STREAM_PUBLIC_IP` only to override that address.

Equivalent command in a **workstation terminal**, with an explicit personal output directory:

```bash
code="$HOME/jwst_inspect/autonomous/src/jwst_code"
/data/shared/env/IsaacLab/env_isaaclab/bin/python "$code/launchers/run_dashboard.py" \
  --port 8088 --out-dir "/data/scratch/$USER/jwst_dashboard"
```

**Stop:** stop the flight in the Dashboard, then press **Ctrl+C** in the terminal/IDE.

This directly starts the API. The Dashboard's flight buttons still use Slurm. IDE Run is supported; an OS double-click launcher and automatic browser opening are not implemented. Without `--out-dir`, Linux uses personal scratch; Windows local preview uses `<jwst_code>/output`.

## 3. Standalone WebRTC

Enter the workstation from PowerShell:

```powershell
ssh name@jwst-ws
```

Then run this **Bash** example: one Group 1 episode, 300 steps, with no image capture.

```bash
code="$HOME/jwst_inspect/autonomous/src/jwst_code"
INSPECTION_ROOT="$code" SCENE_SOURCE=group1 CONTROLLER=scripted \
  EPISODES=1 MAX_STEPS=300 ABORT_EVERY=0 REQUIRE_GREEN=0 \
  bash "$code/sbatch/run_webrtc.sh"
```

This starts a standalone Slurm GPU job. Wait for **VIEWPORT READY**, then enter the printed **Server IP**, **Signal port** and **Stream port** in the Isaac Sim WebRTC client. **Stop with Ctrl+C** in the launch terminal.

| Setting | Default | Selection / purpose |
| --- | --- | --- |
| `INSPECTION_ROOT` | `/home/$USER/jwst_inspect/autonomous/src/jwst_code` | Set to the actual code directory when it differs. |
| `SCENE_SOURCE` | `simple` | `simple` or `group1`. |
| `CONTROLLER` | `scripted` | `scripted` or `ppo`; BC is not available yet. |
| `POLICY_CHECKPOINT` | Empty | PPO model path; requires sibling `params/agent.yaml`. Existing `PPO_CHECKPOINT` is also accepted. |
| `EPISODES` / `MAX_STEPS` | `3` / `2400` | Number of episodes / maximum control steps per episode. |
| `SEED` | `20260904` | Reproducible initial-state seed. |
| `ABORT_EVERY` / `ABORT_TRIGGER_STEP` | `0` / `600` | Optional legacy test injection; disabled by default. Use manual controls below for interactive flights. |
| `REQUIRE_GREEN` | `0` | `1` requires the legacy benchmark gate. That gate is not applicable to the default continuous-inspection mode. |
| `DISPLAY_SPEED` | `4` | Render every N control steps; `1` updates the display each step. |
| `STREAM_PARTITION` / `TIME_LIMIT` | `interactive` / `01:00:00` | Slurm partition and allocation time limit. |
| `GPU_SHARDS` | Simple: `2`; Group 1: `8` | Requested slices; Slurm maps the request to your team's resource allocation. |
| `JWST_STREAM_PUBLIC_IP` | Auto-detected Tailscale IPv4 | Override only if automatic detection is wrong. |
| `JWST_STREAM_SIGNAL_PORT` / `JWST_STREAM_UDP_PORT` | `49100` / `47998` | Choose unused, permitted ports when another stream uses the defaults. |
| `STREAM_WIDTH` / `STREAM_HEIGHT` | `1920` / `1080` | WebRTC display resolution. |
| `RUN_CONFIG` | Empty | Saved Dashboard JSON; its overlapping settings override command-line values. |

**Example with RT/PT capture every 100 steps:**

```bash
INSPECTION_ROOT="$code" SCENE_SOURCE=group1 CONTROLLER=scripted \
  EPISODES=1 MAX_STEPS=300 ABORT_EVERY=0 REQUIRE_GREEN=0 \
  GROUP2_FACTORY_ROOT=/data/groups/benchmark/synthetic_data_factory \
  GROUP2_CAPTURE_EVERY=100 GROUP2_SAVE_MODE=3 GROUP2_KEEP_EPISODES=1 \
  bash "$code/sbatch/run_webrtc.sh"
```

| Capture setting | Default | Selection / purpose |
| --- | --- | --- |
| `GROUP2_FACTORY_ROOT` | Empty: capture off | Path to the readable Group 2 Factory. |
| `GROUP2_CAPTURE_EVERY` | `1` | Capture interval in control steps. Use `100` for short tests. |
| `GROUP2_SAVE_MODE` | `0` | `0`: no image archive; `1`: every step; `2`: every 10 steps; `3`: every 100 steps. |
| `GROUP2_KEEP_EPISODES` | `3` | Retain `1`–`5` image episodes per save mode. |
| `GROUP2_WIDTH` / `GROUP2_HEIGHT` | `1920` / `1080` | Saved image resolution. |
| `GROUP2_PT_SPP` | `128` | Path-tracing samples per pixel. |

**Flight controls during standalone WebRTC:** open another workstation terminal. Set `metrics` to the running flight's actual `metrics/` directory, printed by the launcher, then send the relevant command:

```bash
code="$HOME/jwst_inspect/autonomous/src/jwst_code"
metrics="/data/scratch/$USER/jwst_dashboard/ACTUAL_RUN_ID/metrics"
python="/data/shared/env/IsaacLab/env_isaaclab/bin/python"
# While inspecting:
"$python" "$code/launchers/run_autonomous.py" --control-dir "$metrics" --command hover
# To leave hover:
"$python" "$code/launchers/run_autonomous.py" --control-dir "$metrics" --command continue_inspection
# While inspecting or hovering:
"$python" "$code/launchers/run_autonomous.py" --control-dir "$metrics" --command abort
# After retreat completes:
"$python" "$code/launchers/run_autonomous.py" --control-dir "$metrics" --command return_to_inspect
```

These commands control the existing flight; they do not launch another Isaac instance. The same phase restrictions and repeatable maneuvers apply. `--command pause`, `resume` and `stop` use this interface too. `resume` releases Pause; `continue_inspection` releases Hover. For PPO playback, manual hover/retreat/orbit/return uses the shared Scripted maneuver controller; inspection resumes the loaded PPO actor.

## 4. Headless batch with sbatch

Run in **Bash on the workstation**. This example runs one 300-step Group 1 episode without WebRTC or image capture:

```bash
code="$HOME/jwst_inspect/autonomous/src/jwst_code"
INSPECTION_ROOT="$code" SCENE_SOURCE=group1 CONTROLLER=scripted \
  EPISODES=1 MAX_STEPS=300 ABORT_EVERY=0 REQUIRE_GREEN=0 \
  sbatch --partition=batch --gres=shard:8 --cpus-per-task=8 --mem=32G \
  --time=00:30:00 "$code/sbatch/run_batch.sbatch"
```

**Check or stop** using the job ID printed by `sbatch`:

```bash
squeue -u "$USER"
scancel JOB_ID
```

| Setting | Script default | Selection / purpose |
| --- | --- | --- |
| `--partition` | `batch` | Select the permitted queue, such as `batch` or `long`. |
| `--gres` | `shard:4` | GPU slices; the example requests `shard:8` for Group 1. The scheduler assigns the allocation. |
| `--cpus-per-task` / `--mem` | `8` / `32G` | CPU cores and host RAM. |
| `--time` | `01:00:00` | Job time limit. |
| `INSPECTION_ROOT` | Personal code directory, as in section 3 | Set explicitly when submitting from another checkout. |
| `SCENE_SOURCE` / `CONTROLLER` | `simple` / `scripted` | `simple` or `group1`; `scripted` or `ppo`. |
| `POLICY_CHECKPOINT` | Empty | Required for PPO, with sibling `params/agent.yaml`. |
| `EPISODES` / `MAX_STEPS` | `2` / `2400` | Episode count / maximum steps per episode. |
| `SEED` | `20260904` | Initial-state seed. |
| `ABORT_EVERY` / `ABORT_TRIGGER_STEP` | `0` / `600` | Optional test injection; disabled by default. |
| `REQUIRE_GREEN` / `GATE_MIN_EPISODES` | `0` / `EPISODES` | Optional legacy benchmark gate / minimum episode count; not applicable in continuous mode. |
| `RUN_CONFIG` | Empty | Saved Dashboard JSON; controls additional mission/capture settings and overrides overlapping CLI values. |

Both standalone scripts currently use **truth** observations and execute an existing policy; they do not train BC/PPO. For batch capture, supply a Dashboard `RUN_CONFIG` with capture enabled and cadence **100 steps**; the batch script does not forward the standalone WebRTC capture environment variables.

## 5. Saved results

**Maneuver scoring:** the Dashboard's Reward & Scoring panel has four paired rows (Hover, Hover → Inspection,
Abort, Abort → Inspection). Failure amounts range from -50 to 0; success amounts range from 0 to 50; defaults
are -10 / +10. Each accepted request settles once. An unfinished request fails at the step limit or a flight
safety termination; manual cancellation is neutral. Normal maneuver steps do not incur inspection-distance or
effort deductions, but all safety checks and effort measurements remain active.

Hover completes at distance **< 0.2 m** from its saved point and total speed **< 0.1 m/s**. Other maneuver
completions require actual cruising on the target orbit, not just changing phase. The fixed thresholds and
event/CSV mapping are documented in [the execution reference](code_explain/EXECUTION_FLOW_AI_read_V2.md#27-one-time-maneuver-outcomes-and-scoring).
Headless and Live consume the same reward configuration. The manifest records the scoring version and weights.

Everyone uses the same directory pattern, **with their own username and run ID**. Starting from shared code does not make all users write to one shared run.

| Launch route | Default run directory |
| --- | --- |
| Dashboard, Live WebRTC | `/data/scratch/<user>/jwst_dashboard/<run-id>/` |
| Dashboard, headless | `/data/scratch/<user>/jwst_dashboard/<run-id>/` |
| Standalone WebRTC | `/data/scratch/<user>/jwst_dashboard/<run-id>/` |
| `sbatch` | `/data/scratch/<user>/jwst_dashboard/<run-id>/` |
| Direct API | `<--out-dir>/<run-id>/`; default Linux scratch as above, or `<jwst_code>/output/<run-id>/` for Windows preview. |

Inside a new run:

- **`metrics/telemetry.csv`** — one row per recorded control step, including `episode_id`, phase, motion, safety and maneuver events.
- **`metrics/episodes.csv`** — one row per episode, updated while it runs and finalized when it ends. Includes `hover_count`, `hover_steps`, `abort_count` and `abort_steps`; all fields can be recomputed from `telemetry.csv`. Hover count measures entries into Hover; step counts use the recorded `hover` or `abort` phase, excluding outer orbit and return from `abort_steps`.
- **`group2_capture/`** — archived RT/PT PNG pairs, frame metadata and each saved episode's `flight_data.csv`, including episode and phase. Capture covers approach, inspection, hover, retreat, outer orbit and return.
- **`worker.log`** — Dashboard Slurm diagnostic output at the run root when applicable; new runs do not create a separate flight `logs/` directory. The standalone batch log defaults to `/data/scratch/<user>/autonomous_batch_<job-id>.log`.

`metrics/` also contains configuration, status/control JSON, the live JSONL stream and an internal quantile database. These support operation; the two CSVs are the numerical flight records. Success requires **cumulative unique coverage >95%**, **no safety violations anywhere in the episode**, and **completion of every requested retreat**. Success can change if a later violation or new unfinished retreat occurs; it does not stop the episode.

CSV columns are grouped by purpose, with coverage, control effort, maneuvers and lifecycle fields together.
Use column names when reading them: telemetry v5 and episode v6 reorder the existing 64 and 38 columns without
changing their values or units. Existing files keep their original order.

The managed API's session/log records stay in `/data/scratch/<user>/jwst_dashboard/.service/`. Its `comparison.json` points to the actual flight results. Older server runs may use `group1/` or `simple/` instead of `metrics/`. Use the Dashboard's downloads or the printed output path to locate the exact run; `JWST_DASHBOARD_ROOT`, `RUN_OUTPUT_ROOT` or an explicit `OUT_DIR` can override defaults.
