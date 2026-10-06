# How to Use JWST Autonomous

Choose one of two user entry points:

| Entry | Use it for |
| --- | --- |
| [Dashboard](#1-dashboard) | Configure and observe flights, run the BC workbench, inspect results and use live controls. |
| [Unified CLI](#2-unified-cli) | Run the same flights and BC stages from PowerShell or automation, without starting the Dashboard. |

Both entries use the same configuration validation, task managers, Slurm submission and result layout.
Headless and WebRTC are flight modes within either entry. You do not need to submit `sbatch` jobs manually.
The `.sh` / `.sbatch` files and native Python workers remain internal runtime dependencies.

Use the checkout containing this version on both your computer and the workstation. The CLI does not
upload source, assets, datasets or models. Restart an existing Dashboard API after deploying changes.
Local checks do not establish that the workstation checkout is synchronized or that native flights pass.

New Scripted flights default to **JWST / Group 1, one episode, 8,000 steps, continuous inspection on,
seed 20260904 and display stride 4**. Physics/control steps are 0.1 seconds; 8,000 steps represent
13 minutes 20 seconds of simulation, not a guaranteed wall-clock duration. Explicit saved settings
and BC teacher/model lineage can supply different values.

## 1. Dashboard

### 1.1 Open and close the page

Run this complete block in **PowerShell on the computer where you will open the browser**.
Replace `name` with your workstation username and set `$project` to your deployed package directory:

```powershell
$ws = "name@jwst-ws"
$project = "~/jwst_inspect/autonomous/src/jwst_code"
$dashboard = "$project/sbatch/run_dashboard.sh"
$apiPort = ssh $ws "bash $dashboard"
ssh -N -o ExitOnForwardFailure=yes -L "8089:127.0.0.1:$apiPort" $ws
```

If using an authorized shared deployment, replace `$project` in this same block with
`/data/groups/autonomous/jwst_inspect/autonomous/src/jwst_code`. The selected directory must contain
`launchers/`, `interface/`, `autonomous/`, `gpu/` and `sbatch/` from the deployed version.

Open **http://localhost:8089/** and keep the tunnel window open. If local port 8089 is occupied, change
that port in both the tunnel command and the browser URL. This starts/reuses the CPU API; a GPU task
starts only when you submit a flight or learning stage.

After an API restart, the page automatically refreshes a rejected request token and retries once without
resetting your settings. This requires a reachable API; if it is stopped, reopen it with the block above.
Network failures are not automatically resubmitted.

Choose GPU slices and the optional time limit **on the Dashboard** before starting a task.
The shared backend prepares any required GPU plan automatically. A first Headless/BC batch may
show **Preparing** or **Measuring** before the production GPU job starts; no plan path is needed.

The backend uses the existing workstation Isaac environment, normally `/data/shared/env/IsaacLab`.
If a different compatible installation is configured, set `ISAACLAB_ROOT` in the remote launch environment.

To close everything, stop active flights with **Stop & keep results** and stop any active learning job
first. Wait for their recorded status, then press **Ctrl+C** in the tunnel window and run:

```powershell
$ws = "name@jwst-ws"
$project = "~/jwst_inspect/autonomous/src/jwst_code"
$dashboard = "$project/sbatch/run_dashboard.sh"
ssh $ws "bash $dashboard --stop"
```

Closing the browser or tunnel alone does not stop a flight or learning job.

### 1.2 Scripted flight

1. Select **Scripted** and the scene: **JWST** (default), **Solar** or **Simple**.
2. Set GPU slices and, optionally, a manual GPU time limit at the top.
3. Adjust episode count, steps, controller settings, scoring and capture settings as needed.
4. Enable **Live WebRTC** for a streamed flight, or leave it off for Headless, then click **Start run**.
5. Watch the recorded status and results. Scene/settings changes apply to a new run; the active scene is locked.

JWST and Solar use the Group 1 scene integration; Simple uses the basic scene. Solar adds the supplied
solar-system overview. See the [scene reference](interface/group1/group1_scene/README.md) for asset details.
The default Group 1 control mode uses ideal independent force/torque limits. Selecting thrust and torque
does not activate the optional published-valve allocator.

| Live control | Behavior |
| --- | --- |
| Hover / Continue inspection | During Inspection, save the current physical position, settle back to it while facing the target, then resume inspection when requested. |
| Abort now / Return to inspect | Retreat from Inspection or Hover; Return becomes available after retreat completes. |
| Pause / Resume | Pause and resume execution; this is different from the Hover maneuver. |
| Stop & keep results | End the run and retain recorded/partial results. |

Manual maneuvers may repeat within an episode. Commands are accepted only in legal phases; unavailable
manual commands are not queued. Steps, telemetry and configured capture continue during Hover.
With continuous inspection enabled, a completed coverage cycle restarts the NBV planning cycle while
cumulative coverage is retained. Reaching the coverage target does not end the episode.

In the Solar live overview, use **JWST nearby**, **Solar system** and **Zoom** to change the view.
Native camera/lighting controls affect the overview; inspection-camera capture retains its own settings.
The streamed overview and saved RT/PT images are separate outputs.

<a id="bc-dashboard-workbench"></a>
### 1.3 BC workbench

Select **BC**, or open **http://localhost:8089/?policy=bc**. Each stage runs independently with a saved
input artifact. **Run remaining steps** starts at the chosen stage and proceeds only when each required
predecessor produces a usable result. Opening the page starts no experiments.

| Stage | What you choose | What it does / shows |
| --- | --- | --- |
| 1. Optimize parameters | Scene, mission scenarios, Parameter sets to test, episode steps | TPE searches the 14 shared flight parameters. Shows initial values, ranges, measured selection, qualification and evaluation curves. |
| 2. Collect demonstrations | Qualified teacher, Demonstration episodes | Flies the fixed teacher on varied cases. Shows the teacher parameters, scenario allocation, collection progress and exclusions. |
| 3. Train model | Dataset, Training trials, Candidates for flight selection, Maximum epochs | AutoML trains MLP candidates. Shows loss curves and a read-only selected training configuration. |
| 4. Validate flight | Model, Assessment episodes | Compares Teacher/BC on paired cases, selects a qualified candidate and runs a separate final assessment. Shows flight metrics, curves and candidate results. |

All teacher parameters and six neural training parameters participate in search. Mass/inertia,
qualification thresholds and reward coefficients are fixed experiment conditions. There are no
Search/Fixed switches or manual search sliders in the workbench.

**Step 1: fixed comparison cases.** Parameter sets to test is a total number of configurations,
not training epochs. It ranges from 1 to 500 and defaults to 1. One set measures and validates the
starting configuration; it cannot establish an improvement over alternatives. Initial exploration
is automatic and included in that total. Each set flies each selected family as a separate episode.

| Family | Commands for base step budget N |
| --- | --- |
| Inspection | No inserted maneuver. |
| Hover / Continue | Hover at 0.5N; Continue after physical completion and stable hold. |
| Abort / Return | Abort at 0.5N; Return after completed retreat. |
| Combined | Hover at 0.3N, Continue, then Abort at 0.7N and Return. |

N defaults to 12,000 steps. The Dashboard slider covers 6,000–24,000 in 1,000-step increments.
Stages 1, 2 and 4 use N as a base allowance for Approach and ordinary inspection. Hover/Continue and
Abort/Return pause this base clock until inspection resumes; their actual steps are added automatically.
For example, 6,000 base steps plus a 2,000-step Abort/Return means 8,000 actual steps. Triggers use the
base clock and wait for legal phases and required prior completion. The monitor shows base progress
and added maneuver steps separately. CSV step/time always means actual elapsed simulation steps/time.

Cycle timeouts and a total cap of min(3*N, 864,000) still apply. A timed-out or unfinished case fails;
extra time does not relax safety, pointing or coverage requirements. Selecting all four families means
four search flights per set, plus baseline/winner validation flights.

Every case must pass fixed safety, tracking, pointing, coverage and maneuver requirements. Completion
times are compared against the same baseline cases. The evaluation is **50% worst-family time ratio +
50% mean-family time ratio**, lower being better. Near ties use tracking/pointing error and effort.
Policy reward is displayed separately and does not rank new selections. Qualification uses a frozen
coverage reference angle, so changing the searched Coverage angle cannot simply inflate acceptance.
An unqualified baseline stops the study; the winner must pass independent validation before collection.

**Step 2: varied demonstrations.** Demonstration episodes defaults to 40, with a range of 4–100 in
increments of four. Only families qualified by the teacher's search and validation are used. With all
four families, 40 means ten episodes per family.

| Family | Collection plan |
| --- | --- |
| Inspection | No inserted maneuvers. |
| Hover / Continue | Random 1–3 complete cycles. |
| Abort / Return | Random 1–2 complete cycles. |
| Combined | Random 1–2 of each cycle type, in varied order. |

Saved seeds determine the counts, order and spaced trigger positions within the teacher's N base steps.
Actual maneuver steps are credited during the flight, with no separate maneuver-timing calibration.
Every planned cycle and the full base allowance must finish. Different episode lengths are supported;
failed attempts are saved and excluded. Stage 4 gives Teacher and BC the same base allowance, with each
policy's actual maneuver time added separately. This does not remove the separate GPU resource measurement.

Low coverage alone does not reject a demonstration. Unsafe flight, tracking/pointing failures or
failed/incomplete issued maneuvers are excluded and missing quotas retried internally. Data integrity
or recording errors stop the job. A good teacher does not guarantee every new scene succeeds.

**Step 3: train the MLP.** Training trials defaults to 12; each is one network/training configuration.
Maximum epochs defaults to 100 per trial. Early stopping retains the best epoch and stops after
15 epochs without validation improvement. Candidates for flight selection defaults to 3 and cannot
exceed Training trials.

| Parameter | Initial value | AutoML candidates |
| --- | ---: | --- |
| Learning rate | 0.0003 | 0.0001–0.001 in increments of 0.0001 |
| Hidden layer width | 128 | 32, 64, 128, 256, 512 |
| Hidden layers | 2 | 1, 2, 3, 4, 5 |
| Batch size | 256 | 32, 64, 128, 256, 512 |
| Causal history frames | 4 | 4, 8, 16, 32 |
| Weight decay | 0.0001 | 0, 0.0001, 0.001 |

All candidates share one seed-disjoint train/validation/test split. Normalization uses training data
only; causal history never crosses an episode boundary. Validation action error produces the shortlist;
the test split does not guide AutoML. CUDA is required for the normal workflow. TPE proposals run on CPU,
and independent trials may run concurrently when the measured resource plan selects multiple workers.
The four workflow stages still run in dependency order.

**Step 4: assess flight.** Assessment episodes defaults to 8 and means the case count **per policy,
per assessment batch**. With four families, 4/8/16 episodes allocate 1/2/4 cases per family. Each candidate
flies a paired Teacher/BC development batch. A qualified winner is selected using matched flight-time
ratios, then tested on separate final cases. Both policies use the same teacher study budget, even if
collection extended some episodes. A standalone imported model skips candidate selection.

| Main result | Interpretation |
| --- | --- |
| Safety violations | Must be zero. |
| Unique coverage | Minimum episode qualification coverage must exceed the recorded threshold. |
| Standoff MAE | Worst episode mean absolute distance error must meet the recorded limit. |
| Pointing error (95th percentile) | Worst episode P95 must meet the degree limit; this is not a confidence interval. |
| Hover / Continue; Abort / Return | Pass / Fail / N/A for the complete requested cycles. |
| Translation effort | Sum of resultant applied force magnitude × step duration, in N·s. |

Use the saved criteria in each result; missing historical measurements display Not recorded.
Translation effort is an impulse measure, not energy or fuel mass. **Open BC live flight** runs a separate
exploratory WebRTC flight with shared controls; it does not replace the reproducible assessment.

Use **Artifact locations & reuse** to select a complete teacher, dataset or model directory on the
Dashboard host. Keep `learning_context.json` and the full AutoML candidate tree at their original paths.
Their identities and teacher lineage are checked at submission. Earlier completed artifacts and partial
attempts remain available if a later stage fails. Training loss alone does not establish flight quality.

**Monitor and cancel.** Each step has Start, Cancel job and a status panel. The top Cancel job controls
the same active workflow, even when you view another step or an older result. Submitting locks Start
immediately. Queued, GPU measurement, worker startup, Running and failures are shown separately.
Cancellation stays at Cancelling until the server confirms; a multi-step run also stops its later steps.
Saved results are retained. Closing the page or SSH tunnel does not cancel a job.

The monitors show completed parameter sets and scenario steps, saved demonstrations, training trials
and epochs, or paired assessment cases. A paired case counts only after both Teacher and BC finish it.
Parallel work shows an active count with expandable Details. Job elapsed includes preparation and queue
time. View log includes the coordinator and current stage worker, so dependency errors are visible.

<a id="0-unified-powershell--workstation-cli"></a>
## 2. Unified CLI

### 2.1 Copy a complete command block

Each remote example below includes the local interpreter, workstation account and deployed package path.
Replace `name@jwst-ws` and `$project` in the block you use. To use the shared deployment, replace the
project path with `/data/groups/autonomous/jwst_inspect/autonomous/src/jwst_code` when authorized.
Run one example at a time. You do not need to execute a separate setup block first.

The local Python process forwards argument data over SSH. The workstation runs the shared task managers
and submits Slurm automatically. No Dashboard API is required. You can override the destination with
`--host`, `--project` and `--remote-python`; the default remote interpreter is
`/data/shared/env/IsaacLab/env_isaaclab/bin/python` (`JWST_CLI_PYTHON` can override it).

Inspect help and a configuration **locally**, without submitting or creating results:

```powershell
Set-Location F:\Harvard\Capstone\jwst_code
$python = "E:\anaconda\envs\harvard\python.exe"
& $python -m launchers.run_cli --local --help
& $python -m launchers.run_cli --local --controller scripted --mode headless --dry-run
```

`--local` disables SSH forwarding; on Windows use it for help/configuration checks, not native GPU flights.
Without `--local`, a dry-run resolves on the workstation. On the workstation, activate its existing project
environment and enter the package directory; use `python -m launchers.run_cli --local ...` with the same
options. This is the same CLI entry, and GPU allocation checks still apply.

### 2.2 Scripted: Headless or WebRTC

**Headless with the shared defaults.**

```powershell
Set-Location F:\Harvard\Capstone\jwst_code
$python = "E:\anaconda\envs\harvard\python.exe"
$ws = "name@jwst-ws"
$project = "~/jwst_inspect/autonomous/src/jwst_code"
& $python -m launchers.run_cli --host $ws --project $project --controller scripted --mode headless
```

**Headless with explicit flight settings.**

```powershell
Set-Location F:\Harvard\Capstone\jwst_code
$python = "E:\anaconda\envs\harvard\python.exe"
$ws = "name@jwst-ws"
$project = "~/jwst_inspect/autonomous/src/jwst_code"
& $python -m launchers.run_cli --host $ws --project $project --controller scripted --mode headless --max-steps 8000 --available-thrust 8 --available-torque 4
```

**Live WebRTC with a manual 120-minute limit.**

```powershell
Set-Location F:\Harvard\Capstone\jwst_code
$python = "E:\anaconda\envs\harvard\python.exe"
$ws = "name@jwst-ws"
$project = "~/jwst_inspect/autonomous/src/jwst_code"
& $python -m launchers.run_cli --host $ws --project $project --controller scripted --mode webrtc --gpu-slices 4 --gpu-time-limit 120 --wait
```

The CLI uses the same automatic [GPU preparation](#gpu-plan-for-batch-submissions) as Dashboard.
`--gpu-plan` is an optional expert override for an already measured, matching plan.
Select scenes with `--scene jwst`, `solar` or `simple`.
`--wait` prints status and available connection details. WebRTC needs a compatible client using the
reported host/signalling/media ports; the CLI does not open a browser or create an SSH tunnel. You can
also view the run in a Dashboard using the same results root.

<a id="parameter-optimization-and-bc"></a>
### 2.3 BC: four stages or saved-model playback

**Run all four stages with Dashboard defaults.**

```powershell
Set-Location F:\Harvard\Capstone\jwst_code
$python = "E:\anaconda\envs\harvard\python.exe"
$ws = "name@jwst-ws"
$project = "~/jwst_inspect/autonomous/src/jwst_code"
& $python -m launchers.run_cli --host $ws --project $project --controller bc --stage all
```

**Optimize the teacher.**

```powershell
Set-Location F:\Harvard\Capstone\jwst_code
$python = "E:\anaconda\envs\harvard\python.exe"
$ws = "name@jwst-ws"
$project = "~/jwst_inspect/autonomous/src/jwst_code"
& $python -m launchers.run_cli --host $ws --project $project --stage optimize --trials 20 --steps 12000
```

**Collect demonstrations from an existing qualified teacher.**

```powershell
Set-Location F:\Harvard\Capstone\jwst_code
$python = "E:\anaconda\envs\harvard\python.exe"
$ws = "name@jwst-ws"
$project = "~/jwst_inspect/autonomous/src/jwst_code"
& $python -m launchers.run_cli --host $ws --project $project --stage collect --teacher "/path/to/teacher" --episodes 40
```

**Train from an existing dataset.**

```powershell
Set-Location F:\Harvard\Capstone\jwst_code
$python = "E:\anaconda\envs\harvard\python.exe"
$ws = "name@jwst-ws"
$project = "~/jwst_inspect/autonomous/src/jwst_code"
& $python -m launchers.run_cli --host $ws --project $project --stage train --dataset "/path/to/dataset" --training-trials 12 --epochs 100
```

**Assess an existing model against its teacher.**

```powershell
Set-Location F:\Harvard\Capstone\jwst_code
$python = "E:\anaconda\envs\harvard\python.exe"
$ws = "name@jwst-ws"
$project = "~/jwst_inspect/autonomous/src/jwst_code"
& $python -m launchers.run_cli --host $ws --project $project --stage validate --model "/path/to/model" --validation-episodes 8
```

**Start at collection and run the remaining stages.**

```powershell
Set-Location F:\Harvard\Capstone\jwst_code
$python = "E:\anaconda\envs\harvard\python.exe"
$ws = "name@jwst-ws"
$project = "~/jwst_inspect/autonomous/src/jwst_code"
& $python -m launchers.run_cli --host $ws --project $project --stage collect --teacher "/path/to/teacher" --episodes 40 --run-remaining
```

**Fly a saved model; omit --stage for playback.**

```powershell
Set-Location F:\Harvard\Capstone\jwst_code
$python = "E:\anaconda\envs\harvard\python.exe"
$ws = "name@jwst-ws"
$project = "~/jwst_inspect/autonomous/src/jwst_code"
& $python -m launchers.run_cli --host $ws --project $project --controller bc --model "/path/to/model" --mode headless
```

```powershell
Set-Location F:\Harvard\Capstone\jwst_code
$python = "E:\anaconda\envs\harvard\python.exe"
$ws = "name@jwst-ws"
$project = "~/jwst_inspect/autonomous/src/jwst_code"
& $python -m launchers.run_cli --host $ws --project $project --controller bc --model "/path/to/model" --mode webrtc --wait
```

All artifact paths above are **workstation directories**, not laptop paths. Use the artifact paths printed
by the preceding task, especially the final selected model after validation. `--stage all` starts at
optimize; `--run-remaining` starts at the selected stage. Later stages inherit teacher/model conditions.
BC playback restores and verifies the trained dynamics/planning contract; changing arbitrary flight
parameters does not retrain a model.

| CLI option | Meaning / default |
| --- | --- |
| `--trials` | Teacher configurations, 1–500; default 1. |
| `--steps` | Teacher search base step budget; default 12,000, plus actual maneuver steps. |
| `--scenarios nominal hover abort_return combined` | Selected teacher case families; default all four. |
| `--episodes` | Collection count, 4–100 in multiples of four; default 40. For ordinary flights this means flight episodes. |
| `--training-trials` | Network configurations; default 12. |
| `--shortlist` | Candidates for flight selection; default 3, no more than training trials. |
| `--epochs` | Maximum epochs per candidate; default 100. |
| `--validation-episodes` | Cases per policy per assessment batch; default 8. |
| `--teacher`, `--dataset`, `--model` | Saved input artifact directories. |

The [BC workbench explanation](#bc-dashboard-workbench) describes the same case generation, selection,
collection and training logic. Using CLI does not create a second BC implementation.

### 2.4 Inspect, control and stop tasks

Each submission prints its managed task ID, Slurm job ID and paths. Choose one operation below
and replace the **managed task ID**,
and use the same `--output` root if you changed it when submitting:

**Read flight status.**

```powershell
Set-Location F:\Harvard\Capstone\jwst_code
$python = "E:\anaconda\envs\harvard\python.exe"
$ws = "name@jwst-ws"
$project = "~/jwst_inspect/autonomous/src/jwst_code"
& $python -m launchers.run_cli --host $ws --project $project --status "FLIGHT_RUN_ID"
```

**Read BC task status.**

```powershell
Set-Location F:\Harvard\Capstone\jwst_code
$python = "E:\anaconda\envs\harvard\python.exe"
$ws = "name@jwst-ws"
$project = "~/jwst_inspect/autonomous/src/jwst_code"
& $python -m launchers.run_cli --host $ws --project $project --task-type learning --status "LEARNING_RUN_ID"
```

**Request Hover during Inspection.**

```powershell
Set-Location F:\Harvard\Capstone\jwst_code
$python = "E:\anaconda\envs\harvard\python.exe"
$ws = "name@jwst-ws"
$project = "~/jwst_inspect/autonomous/src/jwst_code"
& $python -m launchers.run_cli --host $ws --project $project --command hover --run-id "FLIGHT_RUN_ID"
```

**Continue inspection from Hover.**

```powershell
Set-Location F:\Harvard\Capstone\jwst_code
$python = "E:\anaconda\envs\harvard\python.exe"
$ws = "name@jwst-ws"
$project = "~/jwst_inspect/autonomous/src/jwst_code"
& $python -m launchers.run_cli --host $ws --project $project --command continue_inspection --run-id "FLIGHT_RUN_ID"
```

**Request Abort during Inspection or Hover.**

```powershell
Set-Location F:\Harvard\Capstone\jwst_code
$python = "E:\anaconda\envs\harvard\python.exe"
$ws = "name@jwst-ws"
$project = "~/jwst_inspect/autonomous/src/jwst_code"
& $python -m launchers.run_cli --host $ws --project $project --command abort --run-id "FLIGHT_RUN_ID"
```

**Return after retreat completes.**

```powershell
Set-Location F:\Harvard\Capstone\jwst_code
$python = "E:\anaconda\envs\harvard\python.exe"
$ws = "name@jwst-ws"
$project = "~/jwst_inspect/autonomous/src/jwst_code"
& $python -m launchers.run_cli --host $ws --project $project --command return_to_inspect --run-id "FLIGHT_RUN_ID"
```

**Stop a flight and keep results.**

```powershell
Set-Location F:\Harvard\Capstone\jwst_code
$python = "E:\anaconda\envs\harvard\python.exe"
$ws = "name@jwst-ws"
$project = "~/jwst_inspect/autonomous/src/jwst_code"
& $python -m launchers.run_cli --host $ws --project $project --cancel "FLIGHT_RUN_ID"
```

**Cancel a BC task.**

```powershell
Set-Location F:\Harvard\Capstone\jwst_code
$python = "E:\anaconda\envs\harvard\python.exe"
$ws = "name@jwst-ws"
$project = "~/jwst_inspect/autonomous/src/jwst_code"
& $python -m launchers.run_cli --host $ws --project $project --task-type learning --cancel "LEARNING_RUN_ID"
```

`--command` also accepts `pause`, `resume` and `stop`. The same phase rules apply in Dashboard and CLI.
After a new Slurm submission, **Ctrl+C** during `--wait` stops watching, not the job. Use `--cancel` to
stop it. When reusing an existing allocation, the worker runs in the foreground: Ctrl+C interrupts the
worker, but the CLI does not cancel the borrowed parent allocation. Inspect status before resubmitting
after an interruption or an uncertain submission response.

<a id="41-terminal-parameter-options"></a>
### 2.5 Shared flight parameters

Use these options with `run_cli` for either flight mode. Defaults, bounds and validation match Dashboard.
The table describes the current ideal Group 1 profile; other scenes use their own resolved limits.
For BC teacher search, these are the searched controls rather than separate manual flight settings.

| Control | CLI option | Group 1 bounds / increment |
| --- | --- | --- |
| Distance recovery | `--distance-recovery` | 0.10–0.70 s⁻¹ / 0.01 |
| Speed response | `--speed-response` | 0.30–1.50 s⁻¹ / 0.05 |
| Camera alignment | `--camera-alignment` | 0.30–1.50 s⁻² / 0.05 |
| Turn braking | `--turn-braking` | 0.60–2.40 s⁻¹ / 0.05 |
| Approach speed | `--approach-speed` | 0.05–0.80 m/s / 0.01 |
| Inspection speed | `--inspection-speed` | 0.05–0.80 m/s / 0.01 |
| Abort speed | `--abort-speed` | 0.05–0.80 m/s / 0.01 |
| Available thrust | `--available-thrust` | 3.00–12.00 N / 0.05; default 6.00 |
| Available torque | `--available-torque` | 1.50–6.00 N·m / 0.05; default 3.00 |
| Speed limit | `--speed-limit` | 0.40–0.80 m/s / 0.01; default 0.80 |
| Angular speed limit | `--angular-speed-limit` | 5.00–10.00 °/s / 0.01; default 10.00 |
| Coverage angle | `--coverage-angle` | 20–60° / 1 |
| Travel penalty | `--travel-penalty` | 0–0.10 / 0.005 |
| Waypoint tolerance | `--waypoint-tolerance` | 2–8° / 0.5 |

The native alternative `--angular-velocity-limit-radps` takes radians/second; choose one angular unit.
Long-form aliases are listed by `--help`. Braking distance and angle are derived from the selected
physical limits. Coverage angle is the spherical coverage/NBV half-angle, not camera optical field of view.

| Other control | CLI options |
| --- | --- |
| Run | `--episodes`, `--max-steps`, `--seed`, `--display-speed` |
| Continuous inspection | `--continuous 1` (new-run default) or `--no-continuous` |
| Ordinary score weights | `--reward-coverage`, `--reward-standoff`, `--reward-effort`, `--reward-attitude-effort`, `--reward-safety`, `--reward-speed` |
| Maneuver score weights | `--reward-hover-failure`, `--reward-hover-success`, `--reward-hover-inspect-failure`, `--reward-hover-inspect-success`, and the corresponding `abort` / `abort-inspect` flags |
| Capture | `--capture` / `--no-capture`; `--capture-archive` / `--no-capture-archive` |
| Capture cadence / retention | `--group2-capture-every 100`; repeat `--keep-capture 100=5` for supported cadences 1, 10, 50, 100 |
| Factory / image settings | `--group2-factory-root`, `--group2-resolution WIDTH HEIGHT`, `--group2-pt-spp` |

Score settings affect reported reward, not the controller's flight decisions. Headless disables viewport
image capture while retaining numerical records. The active capture path uses physical ground truth;
capturing images does not make the flight perception-driven.

**Comms delay (D.3).** The native worker `launchers.run_autonomous` accepts `--observation-delay-steps N`
(the policy's 18-value observation arrives N control steps late) and `--command-delay-steps N` (Hover, Abort,
Return and Continue take effect N steps after they are sent, and are re-checked against the flight phase on
arrival). Both default to 0, are independent of actuation latency, and are recorded in `manifest.json` under
`mission`. The Dashboard and unified CLI do not expose them yet. Every controller receives the delayed
observation (Scripted uses it for attitude, angular rate and position); the navigation goal and pointing
direction passed alongside it are computed from the current state and are not delayed.

**Published valves (D.1).** `--published-thrusters` (Group 1 only) flies the published cold-gas valves:
minimum impulse, saturation, valve delay and finite propellant. Force and torque then come from the valve
envelope, and requested speed limits are capped at what it can brake from. The deadband is visible in
`telemetry.csv`: a non-zero `commanded_*` column with a zero `applied_*` column on the same step.

**Propellant and delta-v ledger (D.4).** Every run writes `metrics/propellant_ledger.csv`, one row per episode:
`thruster_impulse_ns`, `propellant_used_kg`, `propellant_remaining_kg`, `delta_v_used_mps`, `propellant_exhausted`.
`telemetry.jsonl` carries the same running values per step, and `manifest.json` describes them under
`propellant_ledger` with their units. Propellant fields are empty under ideal actuation, which has no tank.
The ledger lives in its own file so `telemetry.csv` / `episodes.csv` keep the exact column sets the R2P
harness checks. Delta-v divides each step's impulse by the mass at the start of the step; it matches the
rocket equation to about 1e-8 relative (D.5). PhysX keeps the wet mass, so flown velocity change is
`impulse / wet mass`, slightly below the rocket equation.

**Relative motion (E.1) and drift check (E.3).** `--relative-motion cw` with `--cw-mean-motion-radps N` or
`--cw-orbit-period-s T` adds Clohessy-Wiltshire forces about the target. `--hill-radial-axis X Y Z` and
`--hill-along-track-axis X Y Z` place the Hill frame in world axes (defaults +X, +Y). The settings are recorded in
`manifest.json` under `mission`; the force is environmental, so effort, recorded actions and the ledger
exclude it. `python -m launchers.run_drift_check --run <flight> --out drift.json` replays the flight's applied
thrust through the RK4 reference and reports final drift, RMS, maximum error and path length against the 0.29 m /
~55 m class (exit code 0 when met, 1 when not).

### 2.6 Saved settings and reproducible searches

`--config` accepts a saved flight config, or BC settings/workflow JSON when a learning stage is selected:

**Preview a saved flight config.**

```powershell
Set-Location F:\Harvard\Capstone\jwst_code
$python = "E:\anaconda\envs\harvard\python.exe"
$ws = "name@jwst-ws"
$project = "~/jwst_inspect/autonomous/src/jwst_code"
& $python -m launchers.run_cli --host $ws --project $project --config "F:\path\flight.json" --mode headless --max-steps 8000 --dry-run
```

**Preview saved BC settings.**

```powershell
Set-Location F:\Harvard\Capstone\jwst_code
$python = "E:\anaconda\envs\harvard\python.exe"
$ws = "name@jwst-ws"
$project = "~/jwst_inspect/autonomous/src/jwst_code"
& $python -m launchers.run_cli --host $ws --project $project --stage all --config "F:\path\learning.json" --dry-run
```

A local JSON file is sent as data over SSH. Explicit CLI options override saved settings; omitted values
retain saved values or the shared defaults. `--set FIELD=JSON` applies validated flight-field edits last;
`--learning-set FIELD=JSON` applies BC settings edits, including authored parameter/training search spaces.
Unknown fields, invalid bounds/grids and nonfinite values are rejected. Explicit saved `continuous=false`
is retained unless changed for a new flight/search. Collection and validation retain their frozen lineage.

To author or resume a teacher study through the same CLI:

**Create settings on the workstation without submitting a flight.**

```powershell
Set-Location F:\Harvard\Capstone\jwst_code
$python = "E:\anaconda\envs\harvard\python.exe"
$ws = "name@jwst-ws"
$project = "~/jwst_inspect/autonomous/src/jwst_code"
& $python -m launchers.run_cli --host $ws --project $project --init-study "/data/scratch/YOUR_USER/teacher-study" --scene jwst --trials 20
```

**Review/edit settings.json, then execute it.**

```powershell
Set-Location F:\Harvard\Capstone\jwst_code
$python = "E:\anaconda\envs\harvard\python.exe"
$ws = "name@jwst-ws"
$project = "~/jwst_inspect/autonomous/src/jwst_code"
& $python -m launchers.run_cli --host $ws --project $project --stage optimize --study-settings "/data/scratch/YOUR_USER/teacher-study/settings.json"
```

**Resume the optimize artifact directory printed by the earlier job.**

```powershell
Set-Location F:\Harvard\Capstone\jwst_code
$python = "E:\anaconda\envs\harvard\python.exe"
$ws = "name@jwst-ws"
$project = "~/jwst_inspect/autonomous/src/jwst_code"
& $python -m launchers.run_cli --host $ws --project $project --stage optimize --resume-study "/path/to/learning/TASK_ID/optimize"
```

Resume requires identical frozen settings and source fingerprints. Ordinary Dashboard/CLI submissions
create new task directories; selecting an earlier dataset means reuse, not continuing its old training
job. Interrupted neural trials, when resumed by the search implementation, restart from their initial
weights; no general CLI epoch-resume option is exposed.

<a id="webrtc-and-resource-controls"></a>
### 2.7 GPU resources — shared with Dashboard

| Setting | Dashboard | CLI |
| --- | --- | --- |
| GPU share request | Requested GPU slices; account/partition maximum, default 4 | `--gpu-slices 4` |
| Automatic time | GPU time limit unchecked | Omit the limit, or `--auto-gpu-time` to clear a saved override |
| Manual time | Check GPU time limit and enter minutes | `--gpu-time-limit 120` |
| Results root | API environment `JWST_DASHBOARD_ROOT` | `--output /data/scratch/YOUR_USER/cli` (or `JWST_CLI_ROOT`) |

Slices are the total GPU share requested by a job, including its parallel workers; they are not a
count of independent GPUs or a guarantee of speed. Both entry points read the same effective account
limits and pass slices/time to Slurm. Requests above the allowed limit fail with the reason.

New Headless/BC batches on the workstation use measurement-derived time plus startup/reserve when no
manual override is set. Live WebRTC keeps its 60-minute default. A BC manual limit is the cumulative
production GPU runtime budget across the requested stages; queueing and bounded resource measurements
are separate. Each child submission records its actual requested minutes in `gpu/<stage>/worker_request.json`.
The initial `request.json/time_budget` remains a preliminary estimate. Simulation steps are a separate budget.

A compatible running GPU allocation can be reused after ownership, awarded-slice and remaining-time
checks. That route does not create another plan or resize the existing allocation. Installations without
the workstation checker retain their direct Slurm route and existing default time estimates.

<a id="gpu-plan-for-batch-submissions"></a>
**Automatic GPU preparation**

Normally, choose the task, slices and optional time limit, then start it:

1. A small CPU coordinator checks BC dependencies first, then looks for fresh measurements matching
   the code, runtime, workload and slices. Missing packages stop the task before GPU measurement.
2. If none match, it submits a bounded interactive GPU measurement using real simulation/training work.
   This is preparation, not an accepted demonstration, trained candidate or flight result.
3. It saves measured process memory, official utilization-probe samples and worker throughput, creates
   the plan, and asks the workstation's `jwst-gpu-plan` checker to validate it.
4. It submits the production batch with the validated concurrency. BC prepares each selected stage
   after its preceding teacher/dataset/model artifact exists; one task ID still represents the pipeline.

Measurements run for at most 30 minutes, within a 35-minute interactive allocation. Full-workload time
is an estimate scaled from measured control steps or training epochs, not a completed long-run timing.
Fresh compatible evidence is reused without changing its measurement timestamp (the inspected site
default is 12 hours). The cache is `/data/scratch/<user>/gpu/profiles/`; each task's `gpu/` folder contains
its preparation status, plan, submission receipts and stage logs. Stop/cancel applies during preparation too.

The measurement key includes execution code, runtime packages, the current stage's workload and slices.
Dashboard text/styles and settings used only by other stages do not change it. For example, changing BC
training epochs does not repeat the teacher-search measurement; changing teacher-search steps does.
Only this account's effective resource limits enter the policy part of the key; another account's policy
update does not invalidate it. Plans are still checked against the current site rules before submission.
API source detection remains separate so a changed page can still require an API restart. A changed
measurement-key format requires one new measurement; existing timestamps are never refreshed to bypass expiry.

The backend never raises the requested slices automatically. If the budget cannot fit one worker or
the worker-count measurements required by the site, the task stops with the reason and keeps evidence.
Actual queue availability, native Isaac startup and successful flight qualification are still required.

Expert overrides remain available through `--gpu-plan /absolute/server/plan.json` or the API launch
environment `JWST_GPU_PLAN`. Such a file must already contain valid measurements and match the stage's
slices, independent work units and supported workers. One file will generally not match every BC stage.
Normal Dashboard and CLI startup requires neither this option nor an API restart to supply a missing plan.

<a id="learning-dependencies"></a>
**BC worker dependencies (one-time setup)**

The API needs no Optuna import. The learning worker uses the existing Isaac Python. The direct dependency
is `optuna==4.5.0`; its installed metadata defines compatible versions of its dependencies. Compatible
administrator-installed packages work without a personal installation. Keep Isaac, CUDA, Torch and NumPy
in their existing environment.
Both Dashboard and CLI automatically look for extra packages in
`/data/scratch/<user>/python/learning-py312/` on Python 3.12 (the suffix follows the running Python).
`JWST_LEARNING_PACKAGES` can select another directory. This directory is appended after existing
Python packages; it does not replace the shared environment or execute `.pth` files.

If these packages are missing, the optional one-time personal setup, from this package directory, is:

```bash
worker=/data/shared/env/IsaacLab/env_isaaclab/bin/python
packages="/data/scratch/$USER/python/learning-py312"
uv pip install --python "$worker" --target "$packages" -r requirements-learning.txt
"$worker" -B -c 'from autonomous.behavior_cloning.runtime_dependencies import check_learning_dependencies; print(check_learning_dependencies(["optimize", "collect", "train", "validate"]))'
```

The installer resolves Optuna's dependencies into the personal directory. Shared packages still take
precedence. Preflight validates their actual requirements, including required transitive packages;
it does not force compatible Alembic, SQLAlchemy or Mako versions back to an older snapshot. If the check
fails, resolve the named conflict before submitting BC work. Do not upgrade the shared runtime to make
an installation command pass. Normal runs never install packages automatically.

Successful coordinator/worker checks save `runtime_dependencies.json` with actual package versions and
locations. Import checks run on CPU; they do not prove CUDA training or flight quality.

### 2.8 Saved results and task IDs

CLI defaults to **`/data/scratch/<user>/cli/`**, using the workstation account automatically.
Windows SSH launches leave results on the workstation; they do not download into local `output/`.
`--output` overrides the CLI root while retaining its mode/policy subfolders; `JWST_CLI_ROOT` sets
the default root on the execution host. Explicit local Windows runs use `jwst_code/output/cli/`.
Dashboard keeps **`/data/scratch/<user>/jwst_dashboard/`** and its existing flat flight / `learning/` layout.

```text
/data/scratch/<user>/
├─ gpu/profiles/                         # reusable resource measurements
├─ jwst_dashboard/
│  ├─ <flight-id>/
│  └─ learning/<learning-id>/
└─ cli/
   ├─ headless/
   │  ├─ scripted/<flight-id>/
   │  └─ bc/<flight-or-learning-id>/
   └─ webrtc/
      ├─ scripted/<flight-id>/
      └─ bc/<flight-id>/
```

Saved PPO playback uses the same mode folders with policy name `ppo`. BC workflow stages are
headless; BC model playback is an ordinary flight. Only executed stages create stage directories.
Each submission/status response includes its absolute `directory`; follow that path and the artifact references.

New Dashboard and CLI IDs use `YYYYMMDD_HHMM_policy_operation_NNNN`, with America/New_York time,
four random digits and an atomic collision check. Examples: `20261001_2130_scripted_headless_4827`,
`20261001_2140_bc_train_6193`. Multiple BC stages use `bc_pipeline`. Seconds are omitted from names;
precise creation timestamps remain in metadata. Slurm job numbers are separate and unchanged.

Existing 32-character IDs and directories are not renamed. CLI status/control can find old tasks in
the former default Dashboard root; pass `--output` for any other historical root. Both layouts remain
readable within a root. Default CLI and Dashboard histories are now separate; pointing both at the same
root shares history and the existing active-job checks. Teachers, datasets and models can still be
reused across roots via their absolute artifact paths.

Paths below are relative to the individual flight or learning task directory:

| Output | Contents |
| --- | --- |
| `metrics/telemetry.csv` | One row per recorded control step: episode, phase, motion, safety and events. |
| `metrics/episodes.csv` | Episode summaries, updated during flight and finalized at the end; includes Hover/Abort counts and steps. |
| `group2_capture/` | Saved RT/PT pairs, camera/frame metadata and per-episode `flight_data.csv` when capture is enabled. |
| `worker.log` | Managed worker diagnostics. |
| `gpu/` | Preparation status, checked plans, coordinator/child job receipts and per-stage worker logs. |
| `request.json`, `progress.json` | Learning inputs/settings, resource budget, stage status and artifact references. |
| `optimize/` | Study settings, measured trials, persistent search and qualified teacher export. |
| `collect/` | Native attempts, collection progress and combined `dataset/` episode shards. |
| `train/` | AutoML receipts, candidates, loss reports and provisional `policy.pt`. |
| `validate/` | Candidate comparisons, selected `model/`, final paired flights and `comparison.json`. |

BC demonstration arrays are NPZ shards with a manifest; they are not just the ordinary flight CSVs.
Model weights are saved as `policy.pt` in result directories, not in `bc_model.py`. Keep the complete
artifact directory, including lineage, configuration and AutoML candidates. Moving only a checkpoint
does not preserve a reusable four-stage result. Failed/stopped jobs retain completed and partial evidence.

Ordinary flight success requires cumulative unique coverage above 95%, no episode safety violations
and completion of every requested retreat. Success does not stop the flight and can change after a later
violation or unfinished maneuver. BC collection admission and formal flight qualification have different
purposes, as described in the workbench section.

Read CSV fields by name. The numerical CSVs and Group 2 image metadata have distinct contracts; image
capture adds no learned perception estimates. Historical layouts remain readable. For detailed file
responsibilities and metric formulas, use the [package overview](README.md),
[function guide](code_explain/FUNCTION_GUIDE_AI_read.md) and
[execution reference](code_explain/EXECUTION_FLOW_AI_read.md).

If BC reports an Isaac startup timeout, inspect the affected `worker.log`. Startup has a 180-second limit before any
flight status is published; it does not shorten a flight that has started. Completed artifacts and partial records
remain saved. Reuse the saved teacher or dataset when restarting a later stage.


## BC saved results and recovery demonstrations

Each of the four result areas has its own **History** selector. Pick a dated Dashboard or CLI record to see
its saved parameters, dataset summary, learning curves or Teacher/BC comparison. Selecting one step does
not change the other steps. Reloading the page restores those selections. **View log** shows the selected
job's diagnostic log. History selection does not launch a GPU job or a live stream.

On the workstation, the API reads this account's `/data/scratch/<user>/jwst_dashboard` and
`/data/scratch/<user>/cli` roots. Custom `--output` roots are included only when explicitly listed in the API
startup environment variable `JWST_LEARNING_HISTORY_ROOTS` (colon-separated on Linux). Existing output
files are read in place. The Windows preview cannot read remote results without using the workstation API.
A rejected candidate's recorded development flights remain available even when no final test was run.

Collect demonstrations uses the same fixed recovery rules from Dashboard and CLI. Approximately half the
flights are clean and half include small force perturbations, balanced within scenario families. Each burst
lasts 20 steps and requests 5% of the total thrust budget; perturbed steps cannot exceed 5% of Inspection
steps. Bursts start only after stable inspection, with at least 100 clean steps between them; none are added
during Hover or Abort. Short or unstable flights may receive fewer bursts, which is recorded honestly.
The training labels remain the teacher's clean commands, while history contains the commands actually sent
to the actuator. Dataset manifests record the mode, seed and measured burst counts/steps. These initial
settings need flight validation; they are not a guarantee of improved BC performance.
