# JWST Autonomous — Dashboard Guide

## 1. Start and stop

Open **Windows PowerShell** and choose the path you want to use:

| Where your code is | Copy this line                                                                                           |
| ------------------ | -------------------------------------------------------------------------------------------------------- |
| Your own folder    | `$dashboard = "~/jwst_inspect/autonomous/src/jwst_code/sbatch/run_dashboard.sh"`                       |
| The shared folder  | `$dashboard = "/data/groups/autonomous/jwst_inspect/autonomous/src/jwst_code/sbatch/run_dashboard.sh"` |

Then run these lines. Change `name` to your workstation username:

```powershell
$ws = "name@jwst-ws"
$apiPort = ssh $ws "bash $dashboard"
ssh -N -o ExitOnForwardFailure=yes -L "8089:127.0.0.1:$apiPort" $ws
```

Open **[http://localhost:8089/](http://localhost:8089/)** and leave PowerShell open. Pick your policy, scene and settings, then click **Start run**. The flight won't start until you click it.

- **Live WebRTC on:** start your own GPU job through Slurm and watch the flight live. Group 1 runs can also capture RT/PT images.
- **Live WebRTC off:** start a headless GPU job through Slurm. You still get the flight data, but Dashboard camera capture isn't available in this mode.

Both modes may wait for a GPU allocation before the flight starts.

### Stop

1. Click **Stop & keep results** and wait for saving to finish.
2. Press **Ctrl+C** in PowerShell to close the connection.
3. In the same window, run this to shut down the Dashboard API too:

   ```powershell
   ssh $ws "bash $dashboard --stop"
   ```

Closing the browser or connection doesn't shut down the API. Use the same account and path to stop it. After updating the code, restart the API. If you're switching code folders, stop the old API first.

## 2. What we can see and save

Here's what you'll see, from top to bottom:

| Area                           | What you can see or do                                                                                                                                                                                 |
| ------------------------------ | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ |
| **Saved run / Episode**  | Look at an earlier run. **Use run settings** copies its settings, so you can use them again. It doesn't start a new flight.                                                                       |
| **Inspection workspace** | Check the policy, episode, step, simulation time and coverage cycles. **View results** chooses which scene's results you see. **Run scene** in the sidebar chooses the scene you'll fly in. |
| **Overview**             | Watch the scene and flight path with Live WebRTC on.                                                                                                                                                   |
| **Mission telemetry**    | See six charts: step score, total score, distance error, relative speed, cycle coverage and camera pointing error. Total episode coverage is shown below the coverage chart.                           |
| **Inspector camera**     | See matching **RT / Real-time** and **PT / Path-traced** images from the same capture step. You'll need **Group 1 + Live WebRTC** and the Group 2 Factory.                            |
| **Run recording**        | Check how many data rows and image pairs have been saved, plus the last save time. Download links appear as results are saved.                                                                         |
| **R2P evaluation**       | This section is for future comparison work. It doesn't show real evaluation results yet.                                                                                                               |

**Coverage and success:** coverage tracks which directions we've viewed JWST from, rather than the exact surface area seen. Cycle coverage starts again at 0% after reaching 100%, but total episode coverage keeps its history without counting the same direction twice.

`task_success` is true when total coverage is **above 95%**, there have been no safety violations in the episode, and every accepted abort has finished successfully. The flight keeps going even after success, until the step limit, a manual stop or a safety stop.

### Recorded files

| File inside your run folder                     | What's in it                                                                                                                               |
| ----------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------ |
| `metrics/telemetry.csv` | The full flight record, one row per step: movement, actions, coverage, safety, control effort, scores and maneuver outcomes. |
| `metrics/episodes.csv` | One summary per episode: coverage, safety, flight quality, maneuver counts and total scores. It updates during the flight and keeps the final result. |
| `group2_capture/episode_<id>/flight_data.csv` | One row per saved capture, with the image's actual simulation state, episode and phase.                                                    |
| `group2_capture/episode_<id>/step_<index>/`   | The saved images, `rgb_rt.png` and `rgb_pt.png`, plus information about that capture.                                                   |

Download **telemetry.csv** and **episodes.csv** from the Dashboard. Find the images and `flight_data.csv` in your run folder. `manifest.json` tells you where the data came from and where it's saved. `gate.json` has separate run checks; it isn't the episode's `task_success`. `worker.log`, if present, is for troubleshooting.

These paths are for flights started from the Dashboard using the startup commands above.

| Dashboard setting | Flight results on the workstation |
| --- | --- |
| Live WebRTC on or off | `/data/scratch/<user>/jwst_dashboard/<run-id>/` |

Both modes save CSVs in `metrics/`. When camera capture and image saving are enabled, pictures go in `group2_capture/`.
Simple and Group 1 remain separate scene selections. Each run gets its own ID.
The workstation writes to personal scratch; no link in the source folder's `output/` is needed.
Use `metrics/manifest.json` to find exact CSV paths. Older runs remain at their original locations.

The charts show fewer points to keep the page fast, but **telemetry.csv keeps every recorded step**. Removing old images doesn't remove the flight CSVs. For all CSV columns, see [EXECUTION_FLOW_AI_read_V2.md, Section 4](EXECUTION_FLOW_AI_read_V2.md#4-output-locations-and-csv-reference).

**Step policy score** opens in **Detail range** to make ordinary changes easier to see. It uses the central
95% of the latest 1,000 recorded scores, once at least 40 scores are available. Triangles mark points outside
the displayed range. Choose **Full range** to show the full score range. Hover over the plot or a triangle to see
the recorded step, time and score; when the plot is focused, the arrow keys move between displayed points.
These controls only change the view. Scores, CSVs and cumulative totals stay the same.

## 3. Settings and controls — in page order

Choose your settings **before Start run**. You can't change them during a flight, even when paused. Stop and start a new run to use different settings. Click **?** for more help. **Reset defaults** resets the settings, not your saved results.

### 01 / Policy & scene

| Setting                          | What it's for                                                                                                                           |
| -------------------------------- | --------------------------------------------------------------------------------------------------------------------------------------- |
| **Policy**                 | Start with **Scripted**. **PPO** runs a compatible saved model; it doesn't train one here. **BC** isn't available yet. |
| **Checkpoint** — PPO only | Enter the model's workstation path. For `/models/policy.pt`, you'll also need `/models/params/agent.yaml`.                           |
| **Run scene**              | Choose **Group 1** for the published scene or **Simple** for the basic test scene.                                           |
| **Live WebRTC**            | On by default. Turn it on to watch the flight live.                                                                                     |
| **Seed**                   | Default **20260904**. Use the same seed and settings to repeat the starting conditions.                                            |

### 02 / Steps per episode

| Setting                               | Default               | What it does                                                                                                                                      |
| ------------------------------------- | --------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------- |
| **Step limit**                  | **6,000**       | Steps per episode. Each step is **0.1 simulation seconds**, so 6,000 steps is 10 minutes in the simulation. It may take longer in real time. |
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
| **Available thrust**         | **0.50 N**     | Maximum force along each axis.                                                                       |
| **Available torque**         | **0.050 N·m** | Maximum turning force around each axis. Calculated as thrust × 0.10 m; you don't set it separately. |
| **Speed limit**              | **0.80 m/s**   | The flight speed limit.                                                                              |
| **Angular speed limit**      | **10°/s**     | How fast the inspector is allowed to turn.                                                           |
| **Braking distance / angle** | Calculated           | How much distance or rotation is needed to stop. Updates when you change the motion settings.        |

### 05 / Scripted only

| Setting                     | Default             | What it does                                                          |
| --------------------------- | ------------------- | --------------------------------------------------------------------- |
| **Distance recovery** | **0.35 /s**   | How strongly it moves back toward the right inspection distance.      |
| **Speed response**    | **0.80 /s**   | How strongly it speeds up or slows down to match the requested speed. |
| **Camera alignment**  | **0.80 /s²** | How strongly it turns to point the camera at JWST.                    |
| **Turn braking**      | **1.20 /s**   | How strongly it slows down its rotation.                              |

If you choose PPO, this section shows information about the saved model instead.

### 06 / Speed commands

| Setting                    | Default            | When it's used                        |
| -------------------------- | ------------------ | ------------------------------------- |
| **Approach speed**   | **0.60 m/s** | Flying toward the inspection area.    |
| **Inspection speed** | **0.50 m/s** | Flying around JWST during inspection. |
| **Abort speed**      | **0.80 m/s** | Moving out to the farther orbit.      |

These are target speeds for Scripted. The speed limit and thrust still apply, so the inspector takes time to speed up or slow down.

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
| **Hover** | Return within **0.2 m** of the saved point and slow to **below 0.1 m/s**. Both limits are strict. |
| **Hover → Inspection** | Resume inspection and meet the orbit checks below. |
| **Abort** | Reach the outer orbit and meet the orbit checks below. |
| **Abort → Inspection** | Return to the inspection orbit and meet the orbit checks below. |

The orbit checks are: within the inspection-distance tolerance (**1 m** by default) of the target radius,
inward/outward speed **below 0.1 m/s**, and speed along the orbit at least **half the configured cruise target**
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
| **Stop & keep results**        | During a flight                             | Stop the flight and keep what's been recorded so far. The API stays open.                                                                    |

**Hover holds the inspector in place while time, steps, pictures and scores keep going. Pause freezes the simulation.** You can't use Hover or Abort while paused. Once you're inspecting again, you can use them again without losing the episode history.

Button requests take effect at the **next control-step boundary**. A step or picture capture already in progress finishes first. Hover saves the actual position when the request is accepted, then brakes and returns to that point. With PPO, manual Hover and Abort use Scripted control; PPO takes over again for normal inspection.

### Imaging controls — below Inspector camera

Set **External Group 2 Factory directory** to the Factory folder on the workstation, then turn on **RT / PT capture**. You'll need Group 1 and Live WebRTC. Pictures are taken throughout the flight, including while approaching, hovering, retreating and returning.

| How often to take pictures      | Steps per pair | Pairs in 6,000 steps | Episodes kept by default |
| ------------------------------- | -------------- | -------------------- | ------------------------ |
| Every step                      | 1              | 6,000                | 1                        |
| Every 1 s                       | 10             | 600                  | 3                        |
| Every 5 s                       | 50             | 120                  | 3                        |
| **Every 10 s — default** | **100**  | **60**         | **5**              |

Each pair has one RT and one PT image. The default gives up to **120 images in a 6,000-step episode**. The times above are simulation time.

Turn on **Save every capture** to keep all pairs and their `flight_data.csv`. With it off, you can still see the latest pair, but you won't keep every picture.

**Keep separately** lets you keep pictures from 1–5 episodes for each capture interval, including the current episode. Once that limit is reached, a new episode replaces the oldest episode's pictures at that interval. The flight CSVs are kept separately.
