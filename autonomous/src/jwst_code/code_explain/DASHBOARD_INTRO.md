# JWST Autonomous — Dashboard Guide

Choose Image delivery A, B or both before starting; CLI uses `--group2-option A|B|both`
and the shared setting is `capture.option=optionA|optionB|both`. A is the default. Automatic and manual
captures use the same selection and create only the selected `group2/optionA` / `group2/optionB` roots.
A saves `frames.csv` plus camera `labels.csv`; B saves `pairs.csv` plus semantic GT (JWST/Solar).
With both, one capture supplies both image directories. Enabled U2 records belong only to A.
Managed manual photos use `step_<step>_<capture-id>/`. Older `flight_data.csv` archives remain readable;
their wide CSV descriptions below are legacy contracts, not files created in the new option roots.
See [the Group 2 contract](../interface/group2/README.md) for portable exports and test-input separation.

## Component inspection controls — 2026-10-15

**Initial inspection mode** selects original Total NBV or Segment NBV. Regional inspection exposes eight
checkboxes and a target percentage; each chosen region receives a fresh visit, starting at zero, and must
reach the threshold before the next region. Historical coverage never skips a selected visit. The native
Isaac panel uses the same validated command (target as a 0–1 fraction). During legal automatic Inspect/Hover,
**Start regional inspection** and **Switch to Total NBV** allow repeated switching in either direction,
including before a visit finishes. Position, episode and original direction coverage remain continuous.
All selected visits complete then Hover; starting another regional task creates new visit IDs and zero
progress. Pause/Resume and unfinished Hover/Continue preserve progress. The worker acknowledgement owns
the displayed active mode; edited form selections do not change flight ownership.

The coverage card has display-only **Total coverage / Regional inspection** buttons. Total displays the
original current-cycle direction curve and unique episode direction coverage. Regional follows the latest
visit or the selected historical visit, with region, visit number, zero baseline and target line. Different
visits are not connected across their 95%/0% boundary. Changing the graph or history selector sends no command;
manual view selection survives polling. Historical eight-family coverage is listed separately. Archived
global/aggregate task results retain their historical interpretation; those options cannot start a new run.
Total-only direction angle/tolerance controls remain initial-flight settings. Unsupported scene/policy
combinations are rejected: runtime regional inspection is for single-Inspector Scripted JWST/Solar flights.

**Save semantic GT** in Camera & capture adds labels to same-frame RT/PT output on JWST/Solar. New task/visit
metadata accompanies images without changing the Group 2 taxonomy or mask meanings. Normal flight and image
output remains beneath the executing account's `/data/scratch/<account>/jwst_output/` root.
Full formulas, output fields, migration and capture limits: [Segment NBV guide](../SEGMENT_NBV.md).

Dashboard and native Isaac share Manual flight & camera direction, Lighting and Camera & capture groups.
They sit after Scene and before Controller. Both send the same commands to the active worker.
Start/Pause/Resume follows session state. Stop saves one flight and leaves Live Isaac open;
Close session & release GPU closes Isaac and releases its GPU job, while the Dashboard API stays open. Since 2026-10-19 a session that is still flying is not cancelled: the flight stops at its next control boundary, the capture archive and the U2 package are closed, and the worker exits by itself; an idle worker's job is released at once.
Start can launch another session without logging in again. Each subsequent Start creates a new saved run.
Automated BC batches remain separate and reject manual takeover. See HOW_TO_USE for CLI control.

Move buttons keep their positions. Forward/Back and Left/Right follow the target-relative tangent plane;
**Up = Closer** moves inward and **Down = Farther** moves outward. Click once to keep moving until Brake.
Hold a turn button to rotate and release it to stop turning. Losing focus or an expired input lease stops
motion. The panel shows the worker's actual mode and direction, with a separate pending-request or rejection
message. After an expired or rejected input, click again to retry.

**Resume automatic** starts retreat and return recovery. During recovery, movement and mode buttons are
disabled; Pause and Stop remain available. Recovery completion does not erase an earlier **Safety failed**
result. Automatic steps consume the configured budget; manual steps, total actual steps and actual simulation
time are shown separately. Saved records without these counters show unknown values.

The progress block and main coverage curve follow the selected target. Whole shows its direction-coverage
cycle and completed-cycle count. Mirror and Sunshield show their cumulative surface coverage across cycles.
Missing historical regional measurements are shown as unknown, never replaced with Whole coverage.

## 1. Start and stop

**GPU resources:** Scripted and BC share top-row slices/time controls. Slices default to 4; the page
shows the current account/partition maximum. An unchecked time limit uses automatic batch estimates
or the Live WebRTC 60-minute default. Check it to enter minutes manually. Slurm remains authoritative.

Scripted/BC flight simulation and policy inference default to CPU. Rendering still uses the GPU;
PPO playback and BC/PPO training keep CUDA. The same Slurm resource controls still apply.

Headless/BC submissions automatically prepare a measured GPU plan when the workstation requires one.
The task may show Preparing, Measuring or Queued before Running. Fresh matching evidence is reused;
otherwise a bounded real workload is measured in an interactive GPU allocation. No manual JSON path
is required for ordinary use. The task's `gpu/` folder retains status, plans, logs and submission receipts;
resource evidence is cached in `/data/scratch/<user>/jwst_output/gpu/profiles/`. Cancel works during preparation.

Open **Windows PowerShell** and first run
[Select the source once](../HOW_TO_USE.md#select-the-source-once) in that window. It sets your workstation
account and `$project`, defaulting to the shared source. The API and submitted workers execute the selected
package under your account. Run these lines without resetting the source selection:

```powershell
$dashboard = "$project/sbatch/run_dashboard.sh"
$apiPort = ssh $ws "bash $dashboard"
$apiExit = $LASTEXITCODE
$apiPort = "$apiPort".Trim()
if ($apiExit -ne 0 -or $apiPort -notmatch '^\d+$') {
    throw "Dashboard API is not ready. Check the startup message and retry before opening the tunnel."
}
ssh -N -o ExitOnForwardFailure=yes -L "8089:127.0.0.1:$apiPort" $ws
```

Open **[http://localhost:8089/](http://localhost:8089/)** and leave PowerShell open. Pick your policy, scene and settings, then click **Start run**. The flight won't start until you click it.

For personal development testing, explicitly set `$project` to your own workstation package before
starting its Dashboard, after stopping your existing API. For CLI commands forwarded over SSH,
`--project` or `JWST_CLI_PROJECT` selects the remote source; explicit `--project` takes priority.
When already on the workstation, enter your development package and use `run_cli --local` instead.
Normal team use keeps the shared path in the common selection block. A new PowerShell window needs
that block again. Code selection does not change the pinned resource snapshot or your output root.

The CLI provides saved-task history, telemetry/chart data, photo archives and file exports through the
same readers, plus BC artifact import and Live model playback. The matching commands are documented
in [Saved history, results and model playback](../HOW_TO_USE.md#saved-history-results-and-model-playback).

- **Live WebRTC on:** start your own GPU job through Slurm and watch the flight live. Group 1 runs can also capture RT/PT images.
- **Live WebRTC off:** start a headless GPU job through Slurm. You still get the flight data, but Dashboard camera capture isn't available in this mode.

Both modes may wait for a GPU allocation before the flight starts.

### Stop

**Stop & keep results** ends and saves the current flight. In Live mode, Isaac stays open so you can
click **Start run** again. It does not release that live session's GPU or stop the Dashboard API.

To close everything:

1. Click **Close session & release GPU** for a live flight, and **Cancel job** for active learning jobs.
   Wait for their recorded status. You can use Close session even before pressing Stop: the flight then stops
   cooperatively, its deliverables are closed, and the worker exits.
2. Press **Ctrl+C** in PowerShell to close the tunnel.
3. In the same window, run this to shut down the separate Dashboard API:

   ```powershell
   $dashboard = "$project/sbatch/run_dashboard.sh"
   ssh $ws "bash $dashboard --stop"
   ```

Closing the browser or tunnel alone stops neither the API nor remote jobs. Reopen the page to close/cancel
them, or follow [If you already closed the browser](../HOW_TO_USE.md#if-you-already-closed-the-browser)
to stop the API and cancel the selected Slurm jobs. Use the same account and code path. After updating
the code, restart the API. If you're switching code folders, stop the old API first.

## 2. What we can see and save

Here's what you'll see, from top to bottom:

| Area                           | What you can see or do                                                                                                                                                                                 |
| ------------------------------ | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ |
| **Saved run / Episode**  | Look at an earlier run. **Use run settings** copies its settings, so you can use them again. It doesn't start a new flight.                                                                       |
| **Inspection workspace** | Check the policy, episode, step, simulation time and coverage cycles. **View results** chooses which scene's results you see. **Run scene** in the sidebar chooses the scene you'll fly in. |
| **Overview**             | Watch the scene and flight path with Live WebRTC on. In Solar, use **JWST nearby**, **Solar system** and **Zoom** in the bottom-right panel to change the view; distant bodies have labels and orbit lines.                                                                                                                                                   |
| **Mission telemetry**    | See six charts: step score, total score, distance error, relative speed, cycle coverage and camera pointing error. Total episode coverage is shown below the coverage chart.                           |
| **Inspector camera**     | See matching **RT / Real-time** and **PT / Path-traced** images from the same capture step. You'll need **Group 1 + Live WebRTC** and the Group 2 Factory.                            |
| **Run recording**        | Check how many data rows and image pairs have been saved, plus the last save time. Download links appear as results are saved.                                                                         |
| **R2P evaluation**       | This section is for future comparison work. It doesn't show real evaluation results yet.                                                                                                               |

Overview brightness uses Isaac's own **Property** panel: select `OverviewCamera` for **Exposure**, or `/World/FlightVisuals/OverviewLighting/Fill` for the fill light's **Intensity/Exposure**. Keep **Stage Lights** to show the star background. The fill follows your view and is hidden during RT/PT capture.

**Coverage and success:** whole-target coverage tracks viewing directions; regional coverage uses the selected surface samples. With continuous inspection on, completed cycles restart while total episode coverage retains each unique observation. With it off, inspection still continues after 100%, but the completed cycle is not reset or incremented again. Step limits, safety stops and operator Stop still apply.

`task_success` is true when total coverage is **above 95%**, there have been no safety violations in the episode, and every accepted abort has finished successfully. The flight keeps going even after success, until the step limit, a manual stop or a safety stop.

### Recorded files

| Saved file / location                     | What's in it                                                                                                                               |
| ----------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------ |
| `metrics/telemetry.csv` | The full flight record, one row per step: movement, actions, coverage, safety, control effort, scores and maneuver outcomes. |
| `metrics/episodes.csv` | One summary per episode: coverage, safety, flight quality, maneuver counts and total scores. It updates during the flight and keeps the final result. |
| `group2/optionA/auto_capture/<flight-id>/episode_<id>/` | `frames.csv` links RT/PT images; `labels.csv` holds their shared camera pose/motion. Calibration and full capture metadata are retained. |
| `group2/optionB/auto_capture/<flight-id>/episode_<id>/` | `pairs.csv` links RT/PT images and same-frame GT. Calibration and full capture metadata are retained. |
| `group2/{optionA,optionB}/auto_capture/<flight-id>/episode_<id>/step_<index>/` | Saved `rgb_rt.png`, `rgb_pt.png`, `frame.json`; B also has four GT files. Only selected options exist. |
| `group2/{optionA,optionB}/manual_capture/<flight-id>/` | Permanent `step_<step>_<capture-id>/` photos and the selected option's tables; automatic retention does not remove them. |

Download **telemetry.csv** and **episodes.csv** from the Dashboard. The `metrics/` paths above are inside
the flight directory; the `group2/` paths are under the common output root. `manifest.json` tells you where
the data came from and where it's saved. `gate.json` has separate run checks; it isn't the episode's
`task_success`. `worker.log`, if present, is for troubleshooting.

Dashboard and CLI share `/data/scratch/<user>/jwst_output/` by default. These paths are relative to that root:

| Results | Folder |
| --- | --- |
| Scripted flights | `scripted/{dashboard,cli}/{headless,webrtc}/<flight-id>/` |
| BC learning and reusable models | `bc/learning/<task-id>/` and `bc/model/<model-id>/` |
| BC / PPO playback | `{bc,ppo}/flights/{dashboard,cli}/{headless,webrtc}/<flight-id>/` |
| Scripted pictures | Selected `group2/{optionA,optionB}/auto_capture/<flight-id>/` and `manual_capture/<flight-id>/` roots |
| Scripted / BC delivery packages | `group2/optionA/u2_handoff/{scripted,bc}/<flight-or-learning-id>/` |
| GPU measurements / API logs | `gpu/profiles/` and `service/api/` |

Both flight modes save CSVs in `metrics/` inside their flight directory. Managed pictures use the separate
Group 2 folders above; new BC flights keep numerical/model records and do not create Group 2 pictures.
Choose Simple, JWST, Roman or Solar before starting. JWST, Roman and Solar share the Group 1 recording format and all support Live WebRTC or headless. Each run gets its own ID.
The workstation writes to personal scratch; no link in the source folder's `output/` is needed.
Use `metrics/manifest.json` to find exact CSV paths. Older runs remain at their original locations.
New task IDs use `YYYYMMDD_HHMM_policy_operation_NNNN` (America/New_York time and four random digits).
Directory creation retries collisions. Both flight and BC learning records retain precise creation times
and separate Slurm job numbers. Older 32-character IDs still work. `JWST_OUTPUT_ROOT` or an explicit output
root can change the shared root. History still reads this account's older `jwst_dashboard/` and `cli/`
locations without moving their files.

Scripted records and BC history show **Flight delivery packages** when the selected run produced them.
Expand the list to see each package's actual path and status. **Recording** means it is still being written;
**Saved** means finalized, including a cleanly stopped run. An incomplete package or a package finalized
with errors shows its error for follow-up. This status is separate from flight success and the gate result.
Opening the list starts no job and does not copy or delete records.

A live Stop finalizes the flight's records and delivery package while the Isaac session returns to idle.
Close session can then release the GPU without deleting those files. The October 3 native checks covered
Pause/Resume, manual photo capture, stopping and closing, and opening a new flight from an existing page
after an API restart. These are session/recording checks, separate from a full autonomous flight gate.

When opening an active CLI flight, the page loads that flight's submitted settings into its form. Shared
angular-speed limits display rounded values such as 10 degrees/s, rather than floating-point artifacts.
Saved runs include both CLI and Dashboard flights for the selected policy. The BC playback area does
not display a Scripted history result as a BC flight. Failed launches preserve the actual exception and
return failure status so a clean Isaac shutdown does not hide a startup error.
Twelve browser-code tests passed after these fixes; the live BC page was also checked against its actual
saved 100-step CLI flight and delivery path. This confirms the displayed result's identity, not BC flight quality.

The charts show fewer points to keep the page fast, but **telemetry.csv keeps every recorded step**. Removing old images doesn't remove the flight CSVs. For all CSV columns, see [EXECUTION_FLOW_AI_read.md, Section 4](EXECUTION_FLOW_AI_read.md#4-output-locations-and-csv-reference).

**Step policy score** opens in **Detail range**, fixed at **-20 to +20**, to make small changes and
maneuver rewards easier to see. Triangles mark points outside this range. Choose **Full range** to show the full score range. Hover over the plot or a triangle to see
the recorded step, time and score; when the plot is focused, the arrow keys move between displayed points.
These controls only change the view. Scores, CSVs and cumulative totals stay the same.

Ordinary scoring starts when the flight first enters Inspection. Initial Approach/Hold steps give no points;
safety violations still deduct points. Hover, Abort and their returns keep their one-time outcome scores.

## 3. Settings and controls — in page order

Choose your settings **before Start run**. You can't change them during a flight, even when paused. Stop and start a new run to use different settings. Click **?** for more help. **Reset defaults** resets the settings, not your saved results.

### 01 / Policy & scene

| Setting                          | What it's for                                                                                                                           |
| -------------------------------- | --------------------------------------------------------------------------------------------------------------------------------------- |
| **Policy**                 | Start with **Scripted**. **PPO** plays a compatible saved model. **BC** plays a checkpoint from our offline BC trainer; it learns actions in every phase, including requested maneuvers. |
| **Checkpoint** — PPO | Enter the model's workstation path and keep adjacent `params/agent.yaml`. BC uses the model selector in its own workbench. |
| **Run scene**              | Choose **JWST** for JWST + published Inspector, **Roman** for Roman + published Inspector, **Solar** for JWST + solar system, or **Simple** for the basic test scene. JWST is the Dashboard default; selection is locked during a run.                                           |
| **Live WebRTC**            | On by default. Turn it on to watch the flight live.                                                                                     |
| **Seed**                   | Default **20260904**. Use the same seed and settings to repeat the starting conditions.                                            |

### 02 / Steps per episode

Choosing **BC** replaces the long flight-parameter sidebar with the learning workbench described below.
Scripted/PPO retain their existing forms. BC supplies requested maneuver actions as well as ordinary flight;
a saved checkpoint still needs physical flight validation.

| Setting                               | Default               | What it does                                                                                                                                      |
| ------------------------------------- | --------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------- |
| **Step limit**                  | **8,000**       | Steps per episode. Each step is **0.1 simulation seconds**, so 8,000 steps is 13 minutes 20 seconds in the simulation. It may take longer in real time. |
| **Episodes**                    | **1**           | How many episodes to run. Each gets its own summary.                                                                                              |
| **100% → 0%: Keep inspecting** | Continuous inspection | Start another coverage cycle in the same episode. Keep the episode totals and continue flying.                                                    |

### 03 / NBV & coverage

NBV means **next best view**: where to fly next to get more coverage.

| Setting                      | Default         | What it does                                                                                                              |
| ---------------------------- | --------------- | ------------------------------------------------------------------------------------------------------------------------- |
| **Coverage angle**     | **40°**  | How far to each side of the viewing direction we count as covered. This doesn't change the camera's actual field of view. |
| **Travel penalty**     | **0.050** | Higher values favor closer goals over longer trips for more coverage.                                                     |
| **Waypoint tolerance** | **5°**   | How close your direction around JWST needs to be to the goal direction to count as reached.                               |

Travel penalty and waypoint tolerance are only adjustable for Scripted.

### 04 / Propulsion & motion

| Setting                            | Default              | What it does                                                                                         |
| ---------------------------------- | -------------------- | ---------------------------------------------------------------------------------------------------- |
| **Available thrust**         | **8 N (Group 1)**     | Ideal force limit on each world axis, measured with the frozen Inspector.                                                                       |
| **Available torque**         | **6 N·m (Group 1)** | Ideal torque limit on each world axis. Manual controls and AutoML can adjust both independently. |
| **Speed limit**              | **0.8 m/s**   | The flight speed limit.                                                                              |
| **Angular speed limit**      | **10°/s**     | How fast the inspector is allowed to turn.                                                           |
| **Braking distance / angle** | Calculated           | How much distance or rotation is needed to stop. Updates when you change the motion settings.        |

### 05 / Scripted only

| Setting                     | Default             | What it does                                                          |
| --------------------------- | ------------------- | --------------------------------------------------------------------- |
| **Distance recovery** | **0.35 /s**   | How strongly it moves back toward the right inspection distance.      |
| **Speed response**    | **0.80 /s**   | How strongly it speeds up or slows down to match the requested speed. |
| **Camera alignment**  | **1.50 /s²** | How strongly it turns to point the camera at JWST.                    |
| **Turn braking**      | **0.80 /s**   | How strongly it slows down its rotation.                              |

If you choose PPO, this section shows information about the saved model instead.

### 06 / Speed commands

| Setting                    | Default            | When it's used                        |
| -------------------------- | ------------------ | ------------------------------------- |
| **Approach speed**   | **0.6 m/s** | Flying toward the inspection area.    |
| **Inspection speed** | **0.5 m/s** | Flying around JWST during inspection. |
| **Abort speed**      | **0.8 m/s** | Moving out to the farther orbit.      |

These are target speeds for Scripted. Inspector uses 0.1 m/s increments: Approach/Abort start at 0.1,
Inspection starts at 0.4, and all stop at the selected Speed limit rounded down to that grid. Lowering
the limit also lowers commands that no longer fit. Thrust still limits how quickly actual speed changes.

### 07 / Reward & scoring

| Setting                           | Default        | What it scores                                                                                                          |
| --------------------------------- | -------------- | ----------------------------------------------------------------------------------------------------------------------- |
| **Coverage reward**         | **10.0** | Adds points for newly covered directions.                                                                               |
| **Distance penalty**        | **0.50** | Takes off points for being too close or too far from the inspection distance.                                           |
| **Thrust effort penalty**   | **0.05** | Takes off points for using thrust.                                                                                      |
| **Attitude effort penalty** | **0.50** | Takes off points for using torque to turn.                                                                              |
| **Safety penalty** | **50** | Takes off points for entering the keep-out zone, breaking the approach-corridor rule, going beyond the allowed range or turning too fast. |
| **Overspeed penalty**       | **0.50** | Takes off points for flying too fast.                                                                                   |

These change the score, not how Scripted flies. They also don't retrain PPO.

The four maneuver rows are **Hover**, **Hover → Inspection**, **Abort**, and **Abort → Inspection**.
They are at the bottom of **07 / Reward & Scoring**. Click **?** beside a row title to see its success conditions.
Each row has two separate sliders: **Failure (-50 to 0)** on the left and **Success (0 to 50)** on the right.
Defaults are **-10 / +10**. Each request gets one outcome score. Waiting for completion, staying at a completed
hover point and user cancellation do not add another outcome score. An unfinished request gets its failure
score at the step limit or a safety stop.

| Action | When it earns its success score |
| --- | --- |
| **Hover** | Return within **0.2 m** of the saved point and slow to **below the scene settling-speed tolerance**. Both limits are strict. |
| **Hover → Inspection** | Resume inspection and meet the orbit checks below. |
| **Abort** | Reach the outer orbit and meet the orbit checks below. |
| **Abort → Inspection** | Return to the inspection orbit and meet the orbit checks below. |

The orbit checks are: within the inspection-distance tolerance (**1 m** by default) of the target radius,
inward/outward speed **below the scene settling-speed tolerance**, and speed along the orbit at least **half the configured cruise target**
after its speed limit is applied. Success also requires no safety violation on that step.

During maneuvers, only outcome scores and safety penalties apply. Coverage, distance error and effort are still
recorded. `maneuver_reward` shows the outcome score and is already included in the total score.

### 08 / Abort, 09 / Hover, and the bottom flight controls

The Abort and Hover buttons **change their labels depending on what the inspector is doing**.

| Button                               | When you can use it                         | What happens                                                                                                                                 |
| ------------------------------------ | ------------------------------------------- | -------------------------------------------------------------------------------------------------------------------------------------------- |
| **Abort now**                  | Inspecting or hovering                      | Fly straight outward from the current position, then circle farther away from JWST. This outer circle doesn't use NBV.                       |
| **Return to inspect** | After reaching the outer orbit | Fly inward from the current position and go back to inspection. The button is disabled while **Retreating…** or **Returning…**. |
| **Hover**                      | Inspecting                                  | Save the current position, slow down, return to that point and stay there while watching JWST.                                               |
| **Continue inspection**        | Hovering                                    | Leave the hover point and continue the same episode.                                                                                         |
| **Start run / Pause / Resume** | Depends on the run state                    | Start the flight, pause the simulation or carry on.                                                                                          |
| **Stop & keep results**        | During a flight                             | Save and end this flight. Live Isaac stays ready for another Start; the API stays open. |
| **Close session & release GPU** | While a live session exists | Ask Isaac to close: an idle worker's job is released at once; a flying one stops cooperatively and exits once its capture archive and U2 package are closed. The Dashboard API stays open; Start can launch another session. |

**Hover holds the inspector in place while time, steps, pictures and scores keep going. Pause freezes the simulation.** You can't use Hover or Abort while paused. Once you're inspecting again, you can use them again without losing the episode history.

Button requests take effect at the **next control-step boundary**. A step or picture capture already in progress finishes first. Hover saves the actual position when the request is accepted, then brakes and returns to that point. With PPO, manual Hover and Abort use Scripted control; PPO takes over again for normal inspection.

### Imaging controls — below Inspector camera

Keep **External Group 2 Factory directory** at its pinned default, then turn on **RT / PT capture**.
You'll need a Scripted Group 1 flight with Live WebRTC. Pictures are taken throughout the flight,
including while approaching, hovering, retreating and returning.

| How often to take pictures      | Steps per pair | Pairs in 8,000 steps | Episodes kept by default |
| ------------------------------- | -------------- | -------------------- | ------------------------ |
| Every step                      | 1              | 8,000                | 1                        |
| Every 1 s                       | 10             | 800                  | 3                        |
| Every 5 s                       | 50             | 160                  | 3                        |
| **Every 10 s — default** | **100**  | **80**         | **5**              |

Each pair has one RT and one PT image. The default gives up to **160 images in an 8,000-step episode**. The times above are simulation time.

Choose **Image delivery** A, B or both before starting; A is the default and manual photos use the same
choice. A saves camera pose/motion tables; B/both includes GT for JWST/Solar. Turn on **Save every capture**
to retain all pairs and the selected option's tables (`frames.csv` / `labels.csv` for A, `pairs.csv` for B).
With Save off, you can still see the latest pair, but you will not keep every picture.

**Keep separately** lets you keep pictures from 1–5 episodes for each capture interval, including the current episode. Once that limit is reached, a new episode replaces the oldest episode's pictures at that interval. The flight CSVs are kept separately.

## Inspector profile and capture fields (2026-09-23)

The active snapshot is `/data/groups/autonomous/runs/g3_runtime_20261003`. It keeps **JWST v2, Roman v3
and Inspector v2**, including their geometry, textures and star maps. Solar's data/code and the three
Group 2 capture files are pinned there too. No runtime asset still relies on the old external raw files.
`interface/runtime_assets.json` names and hashes the copied files; `asset_lock.json` keeps the original
vehicle identity for existing BC contracts. Startup rejects missing or changed files instead of following
an upstream `current` link. This is our retained consumer copy; the shared Python/Isaac environment and
platform services are not frozen by it.

The Inspector uses **162.098477 kg initial wet mass**, the matching COM/full inertia tensor, collision
box and PortNavigation camera. Source +Y maps to body -X; camera up maps to body +Z. The conservative
body collision box is **0.745 x 1.944 x 2.6595 m**, centred at body **(-0.0495, 0, 0) m**.
Our adapter disables nested bodies, colliders and joints before authoring one PhysX rigid body.

Group 3 owns the default ideal, independent world-axis limits: **8 N force and 6 N m torque**.
These are simulation control limits, not the tiny published cold-gas nozzle capabilities. Full-tensor
attitude dynamics remain active. New Approach / inspection / Abort defaults are **0.6 / 0.5 / 0.8 m/s**;
gain defaults are **0.35 / 0.8 / 1.5 / 0.8**. Safety limits stay **0.8 m/s and 10 deg/s**.
Braking is recomputed from the selected mass, force and speed:
`m*v^2/(2*F) + v*delay + 0.1`, giving **6.744 m at the 0.8 m/s limit** with **0.2 s** delay.
This is a conservative planning distance; instantaneous braking uses the actual flight state.
Dashboard, CLI, native Isaac and BC's teacher-search starting point consume the same defaults.
Explicit saved settings retain their choices. Simple retains its original body and controller defaults.

The four camera-facing lamps have a pinned **4000 K / 22-degree cone / 87,951.39 lm per lamp** baseline.
This owned simulation preset is four times the recorded source flux (21,987.85 lm), not a hardware claim.
The consumer enables `PhotometricAreaLightAPI`, which the source's numeric power attribute alone lacked.
Brightness controls scale that photometric power; zero switches off and Reset restores the baseline.
The environment owns one lighting adapter, shared by both control panels. After each physical state read,
it updates renderer-only lamp transforms from the actual body pose: Fabric does not reliably update the
USD parent transform. Local mounts are restored on close; headless runs skip this render work.
The fixed 16 mm camera, 2464 x 2056 sensor, 5 ms exposure, ISO 100 and f/8 are retained. Lighting changes
do not alter the force model or camera geometry. Renderer reference:
[NVIDIA physical lighting](https://docs.omniverse.nvidia.com/materials-and-rendering/latest/lighting.html#physical-lighting).

The 28-valve cold-gas model remains an explicit programmatic reference through
`inspector_mission(base, use_published_thrusters=True)`; only that mode uses valve allocation, delay,
minimum pulses and finite nitrogen. Flights, datasets and checkpoints record the asset baseline and
physical contract. Existing 144 kg models/teachers remain on disk but must be regenerated for this body;
they are not relabelled as compatible. The earlier native evidence in the workspace's
`outputs/asset_baseline_2026-10-02/RESULTS.md` used the prior **0.45 m/s** inspection default;
it does not establish qualification of the new 0.50 m/s setting. Qualification limits remain unchanged.

Group 2 capture loads the reviewed `replicator.py` and `class_labels.py` from
`/data/groups/autonomous/runs/g3_runtime_20261003/group2/src/generation`, with both hashes checked before execution.
The copied schema is checked too. Known old default paths migrate to this snapshot. Its private
dependency is isolated from other installed `factory` packages. Default saved images are **2464 x 2056**;
the WebRTC overview remains 1920 x 1080. The reviewed Factory hash is `e5826747...`; schema v2 and
class-label bytes are unchanged. The live adapter explicitly selects viewport capture and retains its
own physics freeze, actual-camera validation and isolated sensor product. Upstream offline annotator
orchestration is not used to advance a live flight. No trained perception model is included.

The legacy `auto_capture/episode_*/flight_data.csv` format preserves its original state columns in order and
appends camera/provenance, regional context and GT fields. `group2_storage.py` defines the current header;
read columns by name. New Option A/B archives use the compact tables described in the
[Group 2 interface](../interface/group2/README.md). Structured cells in legacy CSVs contain JSON.
Image paths are relative to the episode folder. Camera positions are in world metres;
old x/y/z remain target-relative body-origin truth.
USD matrices use row vectors, translation in row 3, camera -Z forward and +Y up. `look_at` is a point on
the actual optical axis at target-centre range, not an estimated target pose. Offline CSV rebuild uses
the same serializer; historical records leave unavailable added fields empty.

Capture preserves schema-v2 **camera metadata and CounterfactualPair**; B/both additionally provides verified
semantic and component GT for supported camera-enabled scenes. Live capture does not generate randomized
materials or learned pose estimates. Read **telemetry.csv** and **episodes.csv** by their named headers;
the manifest identifies their schema, including current regional/manual-control fields. See the execution
reference for column meanings. Perception PRs are not runtime dependencies for ground-truth BC.


## BC learning workspace

Choose **BC**, or open `?policy=bc`. All labels are English. Each stage can run independently using a
saved result. **Run remaining steps** starts at the selected stage and advances only after its predecessor
produces the required reusable artifact. A trained model is not flight-qualified until validation passes.
Opening the page never starts an experiment. The five stages are Optimize, Collect, Train, DAgger and Validate.
**Include DAgger** defaults off; its top-toolbar checkbox and Step 4 checkbox stay synchronized.
Remaining-step runs skip DAgger while it is off. Starting Step 4 directly still runs DAgger.

| Stage | Normal controls | Additional settings and results |
| --- | --- | --- |
| Optimize parameters | Scene, mission scenarios, total parameter sets; automatic exploration/TPE | All 14 controls are searched, including inspection speed starting at 0.5 m/s. The table shows initial values, bounds and selections. Curves and matrices show the time-and-impulse score (lower is better), qualification and separate coverage/quality results; the circled ? explains selection. |
| Collect demonstrations | Teacher source, target qualified episode count | Read-only teacher summary: saved scene, scenarios and all 14 effective parameter values. Quotas use the teacher's tested scenarios; collection history and retry limits remain shared internal settings. |
| Train model | Dataset, AutoML switch (on by default), model trials, shortlist size, maximum epochs | AutoML searches five parameters (learning rate, hidden layer width, hidden layers, batch size, weight decay). Turning it off trains one configuration using the displayed initial values and disables trial/shortlist controls. **Selected training configuration** shows recorded values; early stopping is fixed at 15 epochs. |
| Improve with DAgger | Starting model, pipeline inclusion switch, rounds (1-10, default 1), episodes per round (multiples of its scenario count N, default N), maximum epochs per round (1-500, default 100) | Inherits the model's teacher and dataset, collects teacher-labelled BC states, then retrains on accumulated examples. Flights are balanced across inherited scenarios. DAgger epochs are independent of Step 3. Shows round, collection/training phase, sample count, saved model, cancel and independent history. |
| Validate flight | Model and assessment episodes per policy/batch | An AutoML shortlist first flies development seeds, then the chosen model and teacher fly separate final seeds. Single/refined models use final validation directly. A DAgger result additionally flies its original BC model on the same final cases, displaying Teacher, Refined BC and Original BC in metrics and curves. Qualification applies to the refined BC result. |

All fourteen teacher controls, including inspection speed, participate in teacher search. When training
AutoML is enabled, all five BC hyperparameters participate; there are no per-parameter Search/Fixed switches.
Acceptance criteria, spacecraft mass/inertia and reward
coefficients remain fixed. Starting values must lie inside their ranges; a conditional range with only
one legal grid value is recorded as such. Initial exploration stays inside the total budget.

The selected parameter table describes one measured configuration, not independent maxima or a
guaranteed global optimum. A feasible search winner remains provisional until independent validation
passes. Constraint margins must all be <=0. Step 2 reads the verified teacher export, including its
actual thrust and torque; editing Step 1 cannot change that saved teacher. Missing historical scores
remain blank. Older qualified artifacts are readable, but old GP/fixed-mode study settings must be
re-created as a new v9 study with current scene grids and conditional speed bounds. Browser preferences use storage v14 and
history v1; obsolete parameter overrides are discarded without changing saved artifact summaries.

When viewing a recorded collection, **Teacher used by displayed dataset** retains that run's original
teacher summary independently of the source selected for the next collection.

All BC candidates use the same seed-based train/validation/test split and normalization from the train split
(recorded rows and relabelled copies).
AutoML never ranks models by test loss. Median pruning can stop unpromising trials after warmup; early
stopping limits an individual model. Each training row is one 53-value feature frame derived at load time from
the stored 38 policy inputs of that control step (`FeatureEncoder.frame()`); there is no history window, so one
v3 dataset (or a v1/v2 dataset sliced to its stored inputs) serves every candidate unchanged. Each candidate also
learns from expert-relabelled copies of a seeded 25 % sample of the train rows and of the validation rows outside
the gate's probe set (perturbed and labelled by the memoryless teacher); the feedback gate probes recorded rows
kept out of those copies with the same perturbation kinds at smaller magnitudes, so it checks the learned gains,
not flight. The network's force head reads only the translation blocks and its torque head only the rotation
blocks.
The shortlist is ranked by validation loss (component-scaled action MSE); final selection additionally requires native flight
qualification. If no candidate qualifies, final tests are not evaluated. Final results cannot be reused
as tuning data while continuing to claim that the same seeds are held out.

The normal training path requires CUDA and never silently falls back to CPU. Optuna proposal logic runs
on CPU; native flights and neural-network training use GPU jobs. **Requested GPU slices** is a Slurm
resource request, not a promise of an entire dedicated GPU. Stages follow their data dependencies, and
the shared scheduler prepares a measured plan/allocation for each stage. Independent flights or model
candidates can run in parallel when that plan allows it. The selected time limit applies to the submitted
GPU worker job; the whole pipeline is not one permanent allocation.

Under **Artifact locations & reuse**, import a complete result directory on the Dashboard host. Results
are referenced in place; metadata and weights are pinned by hash at submission. Keep `learning_context.json`
with the dataset/model to retain teacher lineage and excluded seeds. Keep the entire AutoML result tree,
including its candidates and receipts. Candidate paths currently refer to the original location; moving
only the top-level checkpoint does not preserve shortlist validation. Single-model imports remain supported.
Each Dashboard submission creates a new result directory. Low-level teacher/AutoML search resume requires
identical frozen settings and source hashes; an unfinished neural trial restarts from its initial weights,
not its last epoch. Completed and pruned trials are retained.

Each of the five stages has an independent History selector and preserves its original artifact reference.
The model selectors include published models under `<output-root>/bc/model/` and registered historical models.
Labels distinguish Training, DAgger, Flight selection and older saved models, with separate unvalidated,
qualified or failed validation status. A low training loss alone never changes that status.
Dashboard and CLI share `/data/scratch/<user>/jwst_output` by default; `JWST_OUTPUT_ROOT` or an explicit
output root overrides it. Existing old-root records remain readable without moving them.

| Output beneath `<output-root>/bc/learning/<job-id>/` | Meaning |
| --- | --- |
| `optimize/search.json`, `search.sqlite3` | Search settings, persistent Optuna study, measured trials and estimated importance |
| `collect/batch_*/`, `collect/dataset/`, `collection_progress.json` | Native attempts, immutable combined episode shards, per-scenario qualification quotas |
| `train/automl_search.json`, `training.sqlite3`, `candidates/` | Trial settings, epoch progress, hashes, completed/pruned candidates and shortlist |
| `train/policy.pt`, `training_report.json`, `bc_run_config.json` | Best validation-loss checkpoint, awaiting flight selection; AutoML test errors are still reserved |
| `dagger/dagger_progress.json`, `round_*/flights`, `round_*/dataset`, `round_*/round_model`, `result.json` | Real BC rollout records, aggregated teacher labels, retrained round models and refinement progress |
| `validate/candidate_selection.json`, `candidate_*/` | Paired development flight results and the frozen candidate choice |
| `validate/model/`, `final/`, `comparison.json` | Selected model, reserved action test, separate final paired flights and comparison curves |

Complete reusable model bundles are also published separately to
`<output-root>/bc/model/<job-id>_<train|dagger|validate>/`. Their `model_info.json` records source stage and
validation status without changing the original checkpoint or training report.

Failed/cancelled jobs retain prior completed artifacts and partial attempt files. They are never shown as
successful flights. The final flight receipt remains separate from the original immutable checkpoint.
An independent single-model validation uses the paired final flight path without candidate search.

**Open BC live flight** uses the selected model with the shared WebRTC viewer and Hover/Continue,
Abort/Return, Pause and Stop controls. This exploratory flight is separate from reproducible qualification.
Windows supports configuration and layout preview; GPU launch buttons require the workstation. Local
tests validate orchestration, actual small numerical training and UI behavior, not native PhysX/WebRTC performance.

Both BC optimization scenes use 0.1 m/s settling tolerance and default to 12,000 steps.
The training search starts at **0.0003**, with **0.0001-0.001** in **0.0001** increments.

### Shared Scripted and BC controls (2026-10-02)

Scripted and BC use the same 14-control registry in `autonomous/environment/parameter_settings.py`.
Scripted exposes scene-specific ranges; BC searches all 14 controls. Inspection speed starts at
**0.5 m/s** and remains a search dimension, bounded by the selected safety speed ceiling.
The four primary Inspector controls agree across Dashboard, CLI and native Isaac:

| Parameter | Permitted range | Increment | Default |
| --- | --- | --- | --- |
| Available thrust | 3.00-12.00 N | 0.05 N | 8.00 N |
| Available torque | 1.50-8.00 N m | 0.05 N m | 6.00 N m |
| Speed limit | 0.40-0.80 m/s | 0.01 m/s | 0.80 m/s |
| Angular speed limit | 5.00-10.00 deg/s | 0.01 deg/s | 10.00 deg/s |

Thrust and torque are independent inputs. Braking distance uses the selected force and linear limit;
braking angle uses selected torque and angular limit, with the existing mass/inertia and delay formulas.
All four fields show two decimals. Scripted sliders and AutoML proposals obey the same grids; angular
flight configuration stays in rad/s. The Simple scene retains its own 0.50-1.00 N / 0.05-0.10 N m scale.

Inspector gain bounds are 0.10-0.70, 0.30-1.50, 0.30-2.50 and 0.60-2.40, using
0.01 / 0.05 / 0.05 / 0.05 increments. Approach and Abort use 0.10-0.80 m/s; Inspection uses
0.40-0.80 m/s, default 0.50. All three Inspector speed commands use 0.10 m/s increments and must fit
the selected Speed limit. The UI clamps to the greatest allowed grid value: a 0.55 m/s ceiling allows
at most 0.50 m/s. CLI/API reject explicitly contradictory settings; omitted defaults fit the selected ceiling.
Simple retains its 0.05-0.80 m/s command range, 0.01 increments and 1.50 camera-alignment upper bound.
Travel penalty uses 0-0.10 in 0.005 increments; Waypoint tolerance uses 2-8 degrees in 0.5 increments.

Speed request margin is absent from the search: current configurations fix `safety_speed_fraction=1`.
Coverage angle is searched in BC (default 40 degrees), using 20-60 degrees in 1-degree increments.
Mass/inertia, reward weights and acceptance thresholds remain fixed. BC first selects a safety speed
ceiling within 0.40-0.80 m/s and the frozen study ceiling, then samples Approach, Inspection and Abort
within that selected ceiling. Inspector inspection may vary from 0.40 m/s upward on its 0.10 grid; at a
0.40 ceiling it has only the one legal value. The selected inspection speed is recorded with each candidate.
Collection and model playback use the selected teacher's actual stored cruise context. Older 0.45 m/s
teachers remain readable and reusable under their original settings and physical compatibility checks;
new defaults do not rewrite historical artifacts or change their reported speed.

All five workbench stages show their settings directly. There is no Advanced settings section and the
training result table is read-only; enabled searches use registered choices. Run scene defaults to **JWST · Group 1**. The single
**Parameter sets to test** control spans **1-500**, default **1**. One set measures starting values and
independently validates them; it cannot establish an improvement over other combinations. Larger
budgets compare additional proposals. Initial exploration is derived within the total budget by
`min(total, max(2, min(16, ceil(total / 3))))`; there is no manual exploration editor.

Every set flies each selected scenario as a separate episode; four selected scenarios and 500 sets
therefore mean 2,000 search episodes, with additional qualification flights. Inspection has no scheduled
maneuver; Hover and Abort trigger at 0.5N, while Combined triggers Hover at 0.3N and Abort at 0.7N.
Continue/Return wait for completion and phase eligibility; every trial reuses the same frozen cases.

BC optimization defaults to 12,000 steps (20 simulation minutes), with 6,000-24,000 slider bounds in
1,000-step increments. New runs use `jwst-run-config-v9`; new authored teacher studies use
`jwst-scripted-tuning-v9`, with all 14 registered controls and scene-specific conditional speed ranges.
Changed studies require a fresh output directory; old study schemas cannot resume as v9. Saved v7 run settings retain their exact values,
including 0.45 m/s and historically independent commands; omitted v7 Inspector fields retain the old
0.45 / 1.5 / 0.8 speed/alignment/damping and 8 N / 6 N m defaults. Saved files and summaries are not rewritten.
Earlier physical-schema migrations keep their existing compatibility path. Browser settings use
`jwst-bc-workbench-v14`; drafts saved under earlier keys are discarded with their obsolete settings.
The shared 18-D observation, 6-D action, flight/capture CSV, GPU scheduling and native runtime remain.

### Teacher evaluation and fixed optimization cases (2026-09-30)

Step 1 searches all 14 registered controls, including Inspection speed with a 0.50 m/s starting value.
The read-only result table retains initial values, conditional bounds and the selected measured parameter
set. Inspection speed stays within the selected ceiling. The controller search editor remains removed.
Coverage angle uses automatic 1-degree search without a manual BC editor.
Training search controls in Step 3 remain available. The circled **?** beside Search performance explains
qualification, ratios and a worked example. The main Step 1 curve shows best qualified evaluation,
where lower is better; Policy reward remains auxiliary. Historical reward receipts are labelled explicitly.

For episode budget N, each parameter set flies one episode per selected family:

| Family | Planned commands | Timing metric |
| --- | --- | --- |
| Inspection | No inserted maneuver | First time unique coverage exceeds 95% |
| Hover / Continue | Hover at 0.5N; Continue after completion and sustained stable hold | Hover start to confirmed stable hold |
| Abort / Return | Abort at 0.5N; Return after completed retreat | Abort start to completed Return |
| Combined | Hover at 0.3N, then Continue; Abort at 0.7N, then Return | Mean of the three matched metric ratios |

Steps are absolute whole-episode control steps, including Approach and maneuvers. An unavailable command
waits for its legal phase and prior completion event. Plans record both planned and actual trigger steps.
Hover uses physical tolerances plus a continuous 5 s hold, rather than a fixed-duration completion assumption.
Abort and Return use existing phase completion conditions. The episode budget remains a hard timeout;
unexecuted or incomplete requests fail qualification. Demonstration collection retains varied seeded timings.

First qualify safety, distance/pointing accuracy (standoff MAE <= 1 m, pointing p95 <= 2.5 deg), coverage
and all requested maneuvers in every case.
Teacher speeds stay below the sampled speed limit (inspection at most 80%, approach and abort at most
90%), and every teacher flight's measured peak speed and angular rate stay under 95% of their limits.
Coverage below target indicates an incomplete task within the budget and is shown separately from quality.
The first parameter set freezes the measured baseline. Missing or unqualified baseline timings stop the
study without exporting a teacher; increasing the budget alone does not waive safety or accuracy requirements.

For each identical scenario name/seed, T = candidate time / baseline time (the family's time metrics) and
I = candidate / baseline estimated impulse up to task completion, the later of reaching coverage and the last
scheduled maneuver completing. Impulse = translation impulse + attitude impulse / lever arm (Group 1: 0.89 m,
the mean arm of the 28 published valves; Simple: 0.1 m, its default torque/thrust ratio). It is a ranking
estimate, not metered propellant; Scripted control and physics never use this lever arm.
Repeated cases are averaged within their family. Each selected family has equal weight:

`S_k = 0.5 * T_k + 0.5 * I_k`, `score = mean(S_k)` (lower is better; the baseline is 1). Only the mean ranks sets.

Example: T 0.80 and I 0.90 in every family give 0.85. A set whose Hover family scores 1.40 can still rank first
when the other families gain more. Search flights end once the task is complete; held-out validation flies
the full budget.
Values rounded to 0.001 tie by tracking/pointing error, then impulse ratio.
Extra safe steps after first completion do not change the recorded completion times. The initial baseline and
up to five top search sets fly matching new seeds; the lowest validated qualifying score becomes the teacher,
and only a qualified winner can be used by Step 2.

New authored teacher studies use `jwst-scripted-tuning-v9` and require a fresh output directory.
Browser settings use `jwst-bc-workbench-v14`, discarding drafts saved under earlier keys.
The shared flight dynamics, reward calculation, CSV schemas and 18-D/6-D layout are unchanged.
Step 5's BC candidate selection remains separate from Step 1 teacher scoring.

### Coverage angle search and gain units (2026-09-30)

Coverage angle (`coverage_half_angle_deg`) remains a searched member of the 14-control registry. Scripted and BC
use 20-60 degrees, default 40, in 1-degree increments. BC has no manual Coverage angle editor;
AutoML searches its default range like the other controls. The removed Controller search space
editor stays removed. The selected angle appears in the parameter table and the Step 2 teacher
summary. Previously saved manual BC angle overrides are discarded; other workflow choices survive.
A one-set budget measures the default starting values.

The circled ? beside Mission scenarios explains the four independent episode types. Inspection has
no inserted maneuver; Hover / Continue and Abort / Return each trigger once at 0.5N. Combined uses
Hover at 0.3N and Abort at 0.7N after inspection has resumed, where N is the whole episode budget.
At N = 10,000 these are 5,000 / 3,000 / 7,000. Continue requires a continuous stable hold (default 5 s);
Return follows completed retreat. Requests wait for legal phases and required prior completion.
All parameter sets reuse the same cases; selecting all four means four flights per set.

The angle describes the spherical coverage/NBV planning half-angle, not the optical camera field of view.
AutoML changes planning coverage, while qualification uses the study's frozen reference half-angle
(`coverage_reference_half_angle_deg`, normally 40). FlightAssessment reuses the core sphere sampling and
visibility formula on actual target-relative positions and eligible phases. Its fixed-angle >95%
coverage requirement and first completion time prevent a larger searched angle from simply inflating
the score. Raw telemetry, Policy reward and flight CSV coverage remain the core's original measurements.
Assessment JSON separately records `qualification_coverage`; optimization/final comparison matrices
show this value. Historical assessments without a reference angle retain their previous semantics.

The selected angle is stored with existing planning metadata in demonstrations and checkpoints;
BC playback restores it and rejects a conflicting experiment override. The BC architecture, feature
layout and physics contract are unchanged; historical checkpoints remain readable.

Scripted gain labels now use **s⁻¹** for Distance recovery, Speed response and Turn braking, and
**s⁻²** for Camera alignment. These are equivalent to 1/s and 1/s²; values and equations are unchanged.
The same units appear in BC results. New teacher settings use tuning-v9 and browser storage v14.


## Adaptive demonstration collection - 2026-09-30

Step 2 exposes Teacher source and one collection setting: **Demonstration episodes**, in increments
of the teacher's actual scenario count N (default 10N, at most 100, at least three seed episodes).
It inherits the selected teacher's actual parameters and baseline
step budget N. Only families present in both that teacher's search and held-out validation are used.
The validated families receive equal quotas: all four and 40 demonstrations means 10 per family.

| Collection family | Seeded episode plan |
| --- | --- |
| Inspection | No inserted maneuvers; retain the baseline N steps. |
| Hover / Continue | Random 1-3 complete Hover -> stable hold -> Continue cycles. |
| Abort / Return | Random 1-2 complete Abort -> retreat completion -> Return cycles. |
| Combined | Random 1-2 of each cycle type, with shuffled cycle order. |

Cycle starts wait for a random 30-90 seconds of eligible INSPECT steps and the previous complete
resume event. Temporary HOLD phases do not erase accumulated INSPECT dwell. Continue requires
the existing positional/speed conditions and continuous stable hold (default five seconds); Return
requires retreat completion. The shared environment owns every physical transition. Saved seeds,
commands and per-episode budgets reproduce the plan. Counts can reduce to fit the hard cap.

Complete-cycle durations come from the final teacher's qualified native validation receipts or
contiguous telemetry. Hover timing includes Continue and resumed inspection; Abort timing includes
Return and resumed inspection. Missing timings trigger separate calibration flights on new seeds
before collection. Calibration failures stop collection; durations are never invented.

Each maneuver episode uses **N + sum of measured cycle steps + 30% maneuver reserve**, with reserve
and total rounded up to 1,000 steps. For N = 12,000 and one measured 2,000-step Abort/Return cycle,
the budget is 15,000 steps (12,000 + 2,000 + 1,000 rounded reserve). The hard cap is min(3*N, 864,000).
Identical budgets share one native batch; each shard may have a different number of rows. Before
starting another cycle, the scheduler checks remaining time against its measured cost plus reserve.
It may cancel unstarted remaining cycles, but never cancel an already issued maneuver. The requested
family must still contain at least one completed cycle of each required type to enter training.

**Demonstration admission is separate from full task qualification.** Low coverage alone is retained,
including safe Inspection flights. Safety violations, distance/pointing failures, unstable Hover,
failed/incomplete issued cycles, excessive Abort response time and interrupted runs are excluded.
Ordinary braking or low speed alone is not a rejection. The original coverage/flight assessment is
saved alongside this admission decision; Stages 1 and 5 still require their fixed coverage threshold.
More time helps preserve inspection opportunities but does not guarantee high coverage or BC success.

Only missing family quotas are retried, for at most three rounds internally. Earlier excluded shards
and reasons remain saved. Native/recording/hash/shape failures stop the job rather than triggering
random replacement flights. Collection stores the 38 policy inputs of each control step (state, phase and
planner guidance); Step 3 derives the model's 53-value feature frame from them. Old manual collection-round
preferences are ignored.
The page shows saved counts, family quotas, current episode/step/phase, automatic budget and exclusions.

New manifests use **jwst-bc-demonstrations-v3** (stored policy inputs), `admission_policy: safe_demonstrations`,
separate strict `assessment.feasible` and `assessment.demonstration`, per-episode plans/budgets and rejection
reasons. Earlier v1/v2 datasets remain readable: their stored frames are sliced to the policy inputs. Physics/action contracts omit episode duration, so unequal
shard lengths are compatible. Pre-action recording, seed-separated splits, phase-balanced training,
shared 18-D state/6-D action, CSV schemas and camera/runtime lifecycle remain intact; the MLP now reads the
53-value frame through a force head and a torque head, and earlier checkpoints are refused.


### Automatic BC training configuration (2026-09-30)

Step 3 exposes Dataset source, **Search training configurations with AutoML** (on by default),
Training trials, Candidates for flight selection and Maximum epochs. Turning AutoML off trains one model
using the table's initial values; trial and shortlist controls are disabled and the table says Fixed value.
The manual training search editor is removed. Old browser search overrides are discarded while other
workflow preferences survive migration. Early stopping is internal and fixed at 15 epochs; Maximum
epochs remains a shared adjustable upper bound (default 100), not an AutoML search parameter.

| Training parameter | Initial value | Automatic candidates |
| --- | ---: | --- |
| Learning rate | 0.0003 | 0.0001-0.001, increment 0.0001 (ten values) |
| Hidden layer width | 128 | 32, 64, 128, 256, 512 |
| Hidden layers | 2 | 1, 2, 3, 4, 5 |
| Batch size | 256 | 32, 64, 128, 256, 512 |
| Weight decay | 0.0001 | 0, 0.0001, 0.001 |

Learning-rate proposals use the exact discrete grid, not logarithmic sampling or epoch-by-epoch
increments. All other choices are categorical, including numeric zero weight decay. TPE tries the
requested number of configurations without exhausting the Cartesian product. The network and strict
checkpoint reader support five hidden layers; existing smaller checkpoints remain readable.

The read-only Selected training configuration table uses actual saved receipts. It shows dashes before
a completed candidate exists, a provisional leader during search, the validation-error selection after
training, and the development-flight winner during Step 5. Final flight pass/fail remains explicit.
Recorded ranges stay attached to old searches and final model reports; imported older models without
search metadata show their actual model values and Not recorded ranges. Selected means observed
selection, not a proven global optimum. Loss curves and candidate ranking remain available.

## Validate flight: assessment allocation and results

Assessment episodes is the number of scenarios per policy in one assessment batch. The dynamic
Scenario allocation table uses the selected model's pinned teacher scenarios, not new Step 1 checkbox
choices. With all four families, counts 4/8/16 allocate 1/2/4 episodes per family. Combined is one
episode containing both maneuver cycles. Each candidate has its own paired Teacher/BC batch;
the selected candidate then has a separate final batch. An unsaved four-family preview is labeled
as a preview; unavailable or changed lineage is not replaced with a fabricated saved plan.

| Main flight metric | Result / criterion |
| --- | --- |
| Safety violations | All five violation counts and collision steps must be zero; `safety_failed` must remain false |
| Unique coverage | Lowest episode coverage, above the recorded minimum |
| Standoff MAE | Worst episode MAE, within the recorded limit |
| Pointing error (95th percentile) | Largest episode P95, within the recorded degree limit |
| Hover / Continue | Pass / Fail / N/A |
| Abort / Return | Pass / Fail / N/A |
| Translation effort | Total resultant-force impulse, N*s, descriptive only |

Pass requires every requested cycle to finish, including Continue or Return. Hover retains its
settle/continuous-hold checks; Abort retains its response-time limit. Requested but unexecuted cycles
fail. Unrequested cycles display N/A; insufficient historical records display Not recorded. Counts
stay in the underlying receipts. Maneuver details is collapsed initially and contains Abort response,
Hover settle time and Hover terminal hold with the actual saved criteria.

Translation effort here is sum(norm(actual applied force XYZ) * dt) across all control steps and all
assessment episodes. Assessment JSON stores this separately as `translation_impulse_ns`. The existing
per-axis absolute effort fields, reward/selection formulas and CSV schemas are unchanged. Old results
without this separate resultant-force record display Not recorded instead of reinterpreting the
historical per-axis effort. It is an impulse measure, not energy or a fuel-mass estimate.

Candidate flight comparison is the renamed shortlist result table. Qualification, offline candidate
shortlisting, development-flight ranking, untouched final tests, curves and live flight controls keep
their existing roles.

## BC stage source layout - 2026-09-30

BC stage implementations now reside in `autonomous/behavior_cloning/`, with p1/p2/p3/p4 prefixes.
`workflow.py` dispatches stages and supplies native/reference services. `run_cli.py` is the unified
public command entry; `run_bc_workflow.py` remains its allocated stage worker. Teacher ranking
belongs to p1, demonstration admission to p2, and model comparison/selection to p4. Shared cases,
metric calculations and the feature/model contract have one owner each. `environment/parameter_settings.py` owns shared Scripted/BC flight-control rules.
`behavior_cloning/automl_settings.py` owns BC training choices and TPE helpers.
`environment/thruster_actuation.py` remains the independent optional valve-physics module.

Output layouts are unchanged: learning/<task-id>/{optimize,collect,train,validate}, collection NPZs,
policy.pt checkpoints and per-flight metrics CSVs. Independent stages keep their existing result references.
This source reorganization does not change environment dynamics, scoring, data schemas, dashboard controls
or the Slurm/GPU route. Source fingerprints naturally change; resumed in-progress studies still require
their frozen source identity, while completed compatible datasets/checkpoints remain readable.

## BC Dashboard presentation - 2026-09-30

The five stage cards omit their former AutoML/PhysX/CUDA badges. Optimize shows a short maximum-step
description and automatically updated 50% / 30% / 70% trigger steps. Collect demonstrations shows a
dynamic scenario/episode table from the selected teacher's tested and validated families, balanced in
the same order as collection. Without a teacher, the table previews the current Step 1 selection.
Its circled help lists no Inspection maneuvers, 1-3 Hover cycles, 1-2 Abort/Return cycles and 1-2 of each
for Combined. Validate's circled help explains paired candidate batches and the separate final test.
Training's early-stop/resume paragraphs and Validate's long inline explanations are removed.

These are presentation changes. The API adds `collection_families` to its summary from frozen teacher
metadata; no flight, collection, scoring, training, recording or output-path rules change. Scripted gain
units remain s^-1 / s^-2, as confirmed against the existing controller equations.

## Command-line parity

The workstation CLI uses the same settings, validation, artifact references, resource/time rules and
task managers as this page. See [unified CLI usage](../HOW_TO_USE.md#0-unified-powershell--workstation-cli).
CLI and Dashboard share the result-root active-job guard; each keeps one role in the common worker lifecycle.
`--training-automl` / `--no-training-automl` match the Step 3 switch. `--dagger` / `--no-dagger`,
`--dagger-rounds`, `--dagger-episodes` and `--dagger-epochs` match the pipeline and Step 4 controls. `--stage dagger`
runs refinement explicitly even when the pipeline switch is off. `--dry-run` shows the effective stage
list and inherited settings without starting a job.

### Scenario-dependent counts (2026-10-03)

Collection, DAgger and assessment totals increase by the effective scenario count N. One family uses
1/2/3/...; three use 3/6/9/...; four use 4/8/12/.... Collection additionally needs at least three seed
episodes, so its minimum for one/two/three/four families is 3/4/3/4. The largest total is the largest
multiple of N at or below 100. Defaults are 10, 1 and 2 flights per family respectively.

Number fields and sliders update together and display the equal allocation. Standalone stages follow
their saved teacher/model; unrelated Optimize selections cannot replace that lineage. Before **Run
remaining steps**, the pipeline preview shows the entering source and actual counts for later stages,
including future artifacts. Missing saved sources are shown as unavailable. CLI reports the same
allocation, leaves stdout as JSON and rejects explicit counts outside the actual range or increment.
DAgger rounds and epochs are independent training controls; their increments remain one.

### BC execution and selection consistency (2026-09-30)

- Shared flight ranges and parameter application live in `autonomous/environment/parameter_settings.py`;
  training choices and TPE helpers live in `autonomous/behavior_cloning/automl_settings.py`.
  `thruster_actuation.py` remains separate: it implements optional valve allocation/actuation physics.
- Collection retains variable episode lengths. Assessment uses the teacher's study budget for both policies,
  records the original model budget in `comparison.json`, and still rejects scene/physics/planning mismatches.
- Stage 1 ranks teachers with `compare_teacher_cost()` (mean of the family time-and-impulse scores, no
  per-family bound); stage 5 compares BC with its teacher by `compare_flight_times()` (worst-family and mean-family time
  ratios). Both use `candidate_rank()` in `flight_evaluation.py`, after the fixed safety/quality/maneuver gates.
  Lower error/effort break near ties. Policy reward remains display-only for new selection;
  historical reward receipts remain readable and are labelled separately. Final test seeds remain untouched until selection.
- BC worker setup reads one checkpoint payload on CPU, restores mission limits, then creates one network on
  the execution device. The temporary payload is released after controller construction; contract checks remain strict.
- One AutoML job loads/checks demonstration shards, derives the immutable 53-value feature frames from the
  stored policy inputs and fixes seed-disjoint splits once. Split tensors are materialized lazily (the test
  split only for the final evaluation). Each candidate has fresh weights, optimizer, normalization and
  sampling seed. Complete resume skips data preparation when no candidate needs training.
- CLI flags, output folders, raw CSV schemas and native Slurm/PhysX execution routes are unchanged.
  Source fingerprints change after this refactor; in-progress studies keep their existing identity guard.

### BC internal call direction

Dashboard and CLI still use the same workflow. Stage 1 receives its flight runner from the workflow.
Stage 3 uses `run_training_search()` in `p3_automl_search.py` to check CUDA, run optional TPE and record dataset lineage;
`train_candidate()` in `p3_train.py` trains one configuration. Stage 4 uses `p4_dagger.py` for model-driven
rollouts and aggregated teacher labels; Stage 5 uses `p5_validate_flight.py` for independent flight validation.
Flight parameters are built by
`environment/parameter_settings.build_scripted_config()` before controller construction.
This cleanup changes no Dashboard controls, CLI arguments, output schemas or selection rules.

### Scripted inspection and coverage views — 2026-10-15

Choose original **Total NBV**, or regional inspection with one or more of the eight component families.
Regional inspection currently supports single-Inspector Scripted JWST/Solar flights. During legal
Inspect/Hover, Start regional inspection creates fresh visits from zero; Switch to Total NBV resumes the
original planner. CLI and native Isaac controls submit the same acknowledged commands.

The coverage card offers Total coverage, Regional history and Regional inspection. These are display
choices only: original directional coverage, all eight historical component curves, or one fresh visit
with its requested target and history selector. Missing component measurements stay unavailable.
The results show the saved Common, Total and Regional gate sections and each task/visit outcome.
Formal qualification and individual visit completion remain distinct. Downloads list only available files.

## Take photo

Click Take photo in the imaging section to save one RT/PT pair during a live flight. It works even when
automatic capture is off. Wait while the button says Capturing; the saved ID appears beside it.
The same button is in Isaac. The run's A/B/both selection also applies to manual photos. Saved pairs use
`<output-root>/group2/{optionA,optionB}/manual_capture/<flight-id>/step_<step>_<capture-id>/` for each selected
option. A saves `frames.csv` / `labels.csv`; B saves `pairs.csv` / GT. Manual photos survive automatic
retention. Automatic pictures use the selected option's `auto_capture/<flight-id>/` root; older
`group2_capture` and wide `flight_data.csv` archives remain readable. Explicit native output paths follow
that run's recorded capture paths. Opening a saved run can show its latest
manual picture after the worker has stopped. A photo does not change who controls the spacecraft.
