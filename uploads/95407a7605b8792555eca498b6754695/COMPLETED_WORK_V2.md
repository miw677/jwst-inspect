# Group 3 — Work Completed So Far

We've built a Scripted inspection system, along with the tools to run it, watch it and save its results. This note explains what works, where the code lives and what we've checked so far.

```text
jwst_code/
├─ autonomous/                 # Group 3's flight and task logic
│  ├─ environment/             # State, math, coverage, NBV, task history and episode/step flow
│  ├─ controllers/             # Scripted control and saved PPO model playback
│  ├─ evaluation/              # Flight records, episode metrics and benchmark checks
│  └─ scenes/                  # Our own simple_scene.usd test scene
├─ interface/
│  ├─ policy_registry.py       # Connect each policy to its Dashboard and Isaac modules
│  ├─ isaac/                   # Physics, scene setup, cameras, display and runtime setup
│  │  └─ isaac_policy/         # Create Scripted/PPO controllers through the common runtime
│  ├─ group1/                  # Read Group 1's published scene and safety zones
│  ├─ group2/                  # Read/convert data, capture RT/PT and save images with CSVs
│  ├─ dashboard/               # Page/API, settings, flight controls and workstation jobs
│  │  ├─ dashboard_policy/     # Policy-specific settings and controls
│  │  └─ dashboard_static/     # Shared page, charts and WebRTC client
├─ launchers/                  # Python entry points
├─ sbatch/                     # Workstation startup and Slurm scripts
├─ output/                     # Default local results; workstation routes use other folders
```

## 1. What we can show now

<table width="100%" style="width: 100%; display: table; table-layout: fixed;">
<thead>
<tr>
<th width="22%" style="width: 22%; text-align: left;">Completed part</th>
<th style="text-align: left;">What it gives us</th>
</tr>
</thead>
<tbody>
<tr>
<td style="vertical-align: top;"><strong>Base environment</strong></td>
<td>18-value observations with position, attitude, velocities and task information; 6-DOF motion; camera geometry, coverage and safety rules; Hover, Abort/Return and shared episode history.</td>
</tr>
<tr>
<td style="vertical-align: top;"><strong>Scripted flight</strong></td>
<td>Follow NBV viewing goals, approach JWST, keep the inspection distance and point the camera at the target. Calculate force and torque for inspection, Hover, retreat, outer orbit and return.</td>
</tr>
<tr>
<td style="vertical-align: top;"><strong>Metrics and evaluation</strong></td>
<td>Save every flight step and one summary per episode. Calculate coverage, task success, safety violations, distance/pointing errors, speed, path length, scores and control effort. See the <a href="EXECUTION_FLOW_AI_read.md#4-output-locations-and-csv-reference">output reference in EXECUTION_FLOW_AI_read</a> for details.</td>
</tr>
<tr>
<td style="vertical-align: top;"><strong>Dashboard and launch</strong></td>
<td>Start and stop runs, watch the live trajectory and scene, control Hover/Continue and Abort/Return, pause/resume, monitor key metrics and view new RT/PT captures during the flight.</td>
</tr>
<tr>
<td style="vertical-align: top;"><strong>Group 1 and Group 2 integration</strong></td>
<td>Load Group 1's JWST scene and use Group 2's Factory for paired RT/PT images every <strong>1, 10, 50 or 100 steps</strong>. Each control step is <strong>0.1 s of simulation time</strong>.</td>
</tr>
</tbody>
</table>

### What the recorded tests show

On **15 September**, a real workstation run used **Group 1 + Scripted**, one episode, seed `20260904`, and a capture every 100 steps.

| Result                | Recorded value                                                                                                                    |
| --------------------- | --------------------------------------------------------------------------------------------------------------------------------- |
| Flight length         | **6,000 consecutive steps**, about **600 seconds of simulation time**.                                                |
| Final unique coverage | **95.3125%**; first above 95% at **step 5,424**.                                                                      |
| Safety                | **Zero** keep-out, approach-corridor, linear-speed, angular-speed and maximum-range violations.                             |
| Navigation            | **34 NBV goals reached**.                                                                                                   |
| Inspection distance   | Average absolute distance error:**0.0592 m**.                                                                               |
| Camera pointing       | 95th-percentile pointing error:**1.93°**.                                                                                  |
| Images                | **60 RT/PT pairs** at **1920 × 1080**. All 60 capture metadata records and five image pairs were downloaded locally. |
| Flight end            | Reached the configured step limit, recorded as`timeout`.                                                                        |
| Task result           | **Successful under the current task rules:** coverage above 95%, no safety violations and no aborts requested.              |

Sources: the saved [episode summary](../output/175e263d234c4affa9e5f7e8cceac15f/metrics/episodes.csv), [full flight record](../output/175e263d234c4affa9e5f7e8cceac15f/metrics/telemetry.csv) and [workstation test report](../../outputs/workstation_reorganization_2026-09-15/RESULTS.md).

We checked the saved flight against the current success rules below: **it meets all the requirements**. A cleanup error after saving the flight data was fixed and checked in a later 100-step run.

Later checks covered startup, real motion, approach-phase capture and CSV output in a [100-step workstation smoke test](../../outputs/workstation_latest_sync_2026-09-15/RESULTS.md). Local tests also checked repeated maneuvers, partial saves and matching online/offline metrics. These are separate checks, not one complete mission test.

### How task success works now

The current default rule is in `task_rules.episode_success()`, using history kept by `InspectionEnvironment`:

```text
task_success = unique episode coverage > 95%
               AND no safety violations anywhere in the episode
               AND every accepted abort has completed successfully
```

With no aborts, only coverage and safety are required. If Abort is used, the inspector must reach the outer holding circle safely and settle there for that retreat to count as complete. Clicking Return is a separate action.

Success **doesn't stop the flight**. It keeps going to the chosen step limit unless stopped manually or by a safety condition. A later violation or a new unfinished abort can make success false again. Starting another coverage cycle doesn't erase the episode's total unique coverage.

Our coverage currently counts **viewing directions around JWST**. It doesn't yet measure the exact visible area of the mirror or sunshield from the pictures.

## 2. Our main task code: autonomous/environment/

This is where we keep Group 3's shared flight state and task rules. If we're changing coverage, navigation goals, safety or episode behavior, this is the place to start. Policy algorithms belong in `controllers/`; result calculations belong in `evaluation/`.

| File                                                                            | What we've built                                                                                                                                            | Key entries                                                                                                       |
| ------------------------------------------------------------------------------- | ----------------------------------------------------------------------------------------------------------------------------------------------------------- | ----------------------------------------------------------------------------------------------------------------- |
| [definitions.py](../autonomous/environment/definitions.py)                       | Common parameters, units, phases and state. Builds the**18-value observation** used by policies and defines the **6-value action** layout.      | `FreeFlyerConfig`, `TargetRelativeState`, `build_observation()`                                             |
| [flight_math.py](../autonomous/environment/flight_math.py)                       | Shared math for distance, speed, rotations, camera position/pointing, braking and circular motion.                                                          | `relative_motion_geometry()`, `camera_world_transform()`, `compute_camera_pointing()`                       |
| [task_rules.py](../autonomous/environment/task_rules.py)                         | Decides what counts as covered, which phase we're in, whether motion is safe, the reward and whether the task is successful.                                | `visible_patch_mask()`, `update_mission_progress()`, `evaluate_safety_and_outcome()`, `episode_success()` |
| [nbv_planner.py](../autonomous/environment/nbv_planner.py)                       | Chooses the next viewing direction based on new coverage and travel cost. Keeps that goal until we reach it or it has no new coverage left.                 | `select_next_view()`, `NBVPlanner.select_and_lock_goal()`, `update_locked_goal()`                           |
| [inspection_environment.py](../autonomous/environment/inspection_environment.py) | Keeps coverage and maneuver history, starts each episode, prepares actions and updates the task after each physics step. Also owns the shared episode loop. | `InspectionEnvironment.reset()`, `prepare_action()`, `step()`, `run_inspection()`                         |

The split is simple: **coverage tells us what we've seen; NBV chooses where to look next; Scripted decides how to get there; the environment remembers what has happened.**

`reset()` starts a fresh episode. `prepare_action()` limits and delays a command. The core `step()` evaluates the new state after physics has moved the inspector. It doesn't run PhysX itself—that connection belongs to `isaac_physx_bridge.py`. `run_inspection()` ties the steps together and handles episode start/end and recording.

## 3. What Scripted can do

Scripted uses the actual simulated state, rather than estimating the state from images. Its main action entry is `ScriptedFlightController.act()`.

```text
True PhysX state → environment reads the state and accepts flight commands
                                ↓
                  Choose what to do in the current stage
                  ├─ Inspection → NBV keeps or picks a viewing goal
                  ├─ Hover → save point once → brake → return to point → hold
                  │            Continue inspection → back to inspection
                  └─ Abort → fly outward → circle outside → Return → inspection
                                ↓
                  Scripted chooses force and torque commands
                                ↓
           Environment limits/delays actions → PhysX moves the body
                                ↓
         Update coverage, safety, score and whether the action succeeded
                                ↓
                   Record the step → repeat with the new state
```

NBV keeps its viewing goal until a new one is needed. Hover holds the saved point, and Abort follows the outer circle without NBV. All stages keep the same episode history.

| File                                                                            | Completed behavior                                                                                                                                         |
| ------------------------------------------------------------------------------- | ---------------------------------------------------------------------------------------------------------------------------------------------------------- |
| [scripted_controller.py](../autonomous/controllers/scripted_controller.py)       | Computes approach, inspection, hover, retreat, outer-circle and return motion. Converts the desired velocity into thrust, and camera pointing into torque. |
| [nbv_planner.py](../autonomous/environment/nbv_planner.py)                       | Selects useful inspection directions and records goal arrivals; it doesn't calculate thrust or torque.                                                     |
| [inspection_environment.py](../autonomous/environment/inspection_environment.py) | Accepts valid flight commands, saves the hover point, tracks each abort/return and keeps the same episode history throughout.                              |
| [flight_math.py](../autonomous/environment/flight_math.py)                       | Supplies camera/rotation math, braking calculations and the fixed plane and velocity for the outer circle.                                                 |
| [task_rules.py](../autonomous/environment/task_rules.py)                         | Checks command availability, coverage and safety. Keep-out or maximum-range breaches stop the flight; other violations still count against success.        |

### How the flight is scored

These are the **scores for one step**, using the default weights. The amounts can be changed in Dashboard **07 / Reward & Scoring**.

```text
Inspection score = 10 × new directions − 0.5 × distance error
                 − 0.05 × thrust effort − 0.5 × turning effort − safety penalties

Hover score      = Hover or Continue result − safety penalties
Abort score      = Abort or Return result − safety penalties
```

**New directions** is a count, not a percentage. Distance error is in metres; thrust and turning effort measure force/torque used during this step (N·s / N·m·s).

**Safety penalties:** take off **50** for entering the keep-out zone, going too far away, leaving the allowed approach direction or turning too fast. Take off another **0.5** for flying too fast. Each deduction applies at most once per step; both can apply together.

**Hover / Abort results:** each of the four requests has its own success and failure settings, defaulting to **+10 / −10**.

| Request | When it earns its success points |
| --- | --- |
| **Hover** | Distance from the saved point **<0.2 m** and speed **<0.1 m/s**. |
| **Continue inspection** | Back in inspection and cruising around JWST. |
| **Abort** | On the outer orbit and cruising around JWST. |
| **Return to inspect** | Back in inspection and cruising around JWST. |

Here, **cruising** means staying close to the target orbit (**within 1 m** by default), moving inward/outward at **<0.1 m/s**, and moving around JWST at least **half the requested cruise speed**, after applying the speed limit. No safety rule can be broken on the success step.

Award success **once**, not every step spent hovering or circling. Apply failure **once** if the request is unfinished at the step limit or a safety stop. Waiting or user cancellation gives **0 outcome points**; safety penalties still apply. During these maneuvers and their return, coverage, distance and effort are recorded but do not add or subtract points. Normal inspection scoring resumes after the return is confirmed.

## 4. What we record, monitor and evaluate

Dashboard results are saved on the workstation:

| Dashboard mode | Run folder |
| --- | --- |
| Live WebRTC on | `/data/scratch/<user>/jwst_dashboard/<run-id>/` |
| Live WebRTC off — headless Slurm | `/data/scratch/<user>/jwst_dashboard/<run-id>/` |

Replace `<user>` with your workstation username. Both folders contain the flight CSVs in `metrics/` and captured images in `group2_capture/` when capture is enabled.

| File                                                               | Completed function                                                                                                                                                    |
| ------------------------------------------------------------------ | --------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| [recorder.py](../autonomous/evaluation/recorder.py)                 | `FlightRunRecorder` saves each step, refreshes episode summaries and keeps partial results after Stop. It also saves run settings, state and file locations.        |
| [metrics.py](../autonomous/evaluation/metrics.py)                   | `OnlineEpisodeMetrics` calculates results while flying. `recompute_episode_metrics()` uses the same calculations to rebuild summaries from a saved telemetry CSV. |
| [dashboard_flights.py](../interface/dashboard/dashboard_flights.py) | Reads the saved flight state, summaries, telemetry and image paths for the page.                                                                                      |
| [dashboard_web.py](../interface/dashboard/dashboard_web.py)         | Makes those results available to the charts, image panels and download links.                                                                                         |

The two main numerical files are:

| Output                    | What it contains                                                                                                                                                                                                                                  |
| ------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `metrics/telemetry.csv` | **One row per real flight step**, with `episode_id`. Current layout: **64 columns**, grouped by episode/phase, motion, actions, effort, navigation, coverage, pointing, score, maneuvers and safety.                                |
| `metrics/episodes.csv`  | **One row per episode**, updated while running and finalized at the end. Current layout: **38 columns**, including coverage, success, score, distance/pointing errors, speed, path length, effort, Hover/Abort totals and violations. |

For example, 10 complete 6,000-step episodes give **60,000 telemetry rows and 10 summary rows**. The full column descriptions are in [EXECUTION_FLOW_AI_read.md, Section 4](EXECUTION_FLOW_AI_read.md#4-output-locations-and-csv-reference).

Thrust effort is recorded in **N·s** and turning effort in **N·m·s**. These let us compare control effort; they aren't fuel use or energy consumption without an engine model.

`metrics.py` also provides `compute_gate_summary()` for configured benchmark checks and `compare_actions()` for supplied RT/PT/truth action comparisons. Having these functions doesn't mean an R2P experiment has been completed. The current recorder marks the benchmark gate **not applicable** for continuous inspection; that is separate from `task_success`.

The [CSV checks on 15 September](../../outputs/csv_grouping_2026-09-15/RESULTS.md) passed **277 tests**, with five skips, and confirmed matching saved/rebuilt values across repeated maneuvers, coverage resets, a violation and manual stop. These were local checks, not a new workstation flight.

## 5. Simple and Group 1 use the same flight system

**Simple** is our basic test scene. **Group 1** loads the published JWST scene and its zones. Both connect to the same task environment and controller code.

| File                                                                         | Completed function                                                                                                                       |
| ---------------------------------------------------------------------------- | ---------------------------------------------------------------------------------------------------------------------------------------- |
| [isaac_scene_loader.py](../interface/isaac/isaac_scene_loader.py)             | `load_scene()` selects the scene and sets up the Inspector and camera paths. Simple comes from `autonomous/scenes/simple_scene.usd`. |
| [group1_adapter.py](../interface/group1/group1_adapter.py)                    | Reads and mounts Group 1's published USD scene. Reads its zone sizes and passes them to the shared task-distance rules.                  |
| [isaac_physx_bridge.py](../interface/isaac/isaac_physx_bridge.py)             | Connects the Inspector to Isaac Lab/PhysX, reads its real position, orientation and velocities, and applies force/torque actions.        |
| [isaac_simulation_adapter.py](../interface/isaac/isaac_simulation_adapter.py) | Sets up the environment, controller, recorder and capture callbacks, then enters the shared flight loop.                                 |

Group 1 provides the scene and zone information. Our core still owns the flight decisions, coverage and safety rules. Camera aiming can use the visual center of JWST while safety distances use the task center.

## 6. Cameras and matching RT/PT images

There are two views: the **overview camera** shows the flight from outside, while the **Inspector camera** provides the close-up images used for capture.

**RT** uses the Factory's real-time RTX rendering mode. **PT** uses path tracing. We capture both from the **same camera pose and physical state**, so they can be compared fairly. The current Dashboard capture route uses **Group 1 + Live WebRTC**.

| File                                                                 | Completed function                                                                                                                                                  |
| -------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| [isaac_camera_display.py](../interface/isaac/isaac_camera_display.py) | Connects the cameras to the body pose, draws overview guides and restores the display after capture. It also guards the paused physics state.                       |
| [group2_capture.py](../interface/group2/group2_capture.py)            | Calls the external Group 2 Factory, captures RT/PT while physics is paused, checks that the state hasn't moved and connects each pair to its action and next state. |
| [group2_storage.py](../interface/group2/group2_storage.py)            | Saves image pairs and metadata, manages how many episodes' images to keep, and writes`flight_data.csv`.                                                           |
| [group2_reader.py](../interface/group2/group2_reader.py)              | Reads existing Factory pairs and checks that their frame/camera information matches.                                                                                |
| [group2_adapter.py](../interface/group2/group2_adapter.py)            | Builds shared capture records and converts complete supplied predictions into Group 3's state/observation format.                                                   |

Capture can run throughout the flight, including Hover and Abort. The default Dashboard interval is **100 steps**: up to **60 pairs in 6,000 steps**. Each pair is saved with camera transforms, actual flight state, episode and phase. `flight_data.csv` is one row per saved capture, while `telemetry.csv` is one row per flight step.

Pictures are currently for viewing, recording and data exchange. They don't yet drive the controller. The brief WebRTC black flashes during capture also remain an open issue; display restoration has been organized and tested locally, but we haven't verified a complete native fix.

## 7. Dashboard: one place to run and watch a flight

We can choose the scene and policy, set the episode length and motion parameters, watch WebRTC, follow six telemetry charts, inspect RT/PT pairs and download results. Pause/Resume, Stop, Hover/Continue and Abort/Return share the same flight-control path.

| File or folder                                                                                                                                                                              | Completed function                                                                         |
| ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ------------------------------------------------------------------------------------------ |
| [dashboard_web.py](../interface/dashboard/dashboard_web.py)                                                                                                                                  | Serves the page and handles requests for controls, state, telemetry, images and downloads. |
| [dashboard_config.py](../interface/dashboard/dashboard_config.py)                                                                                                                            | Provides defaults, checks settings and passes them to the flight.                          |
| [dashboard_flights.py](../interface/dashboard/dashboard_flights.py)                                                                                                                          | Creates and tracks runs, reads results and sends flight-control requests.                  |
| [dashboard_workstation.py](../interface/dashboard/dashboard_workstation.py)                                                                                                                  | Starts/reuses/stops the API and submits a live or headless GPU Slurm job.          |
| `dashboard_policy/` — [dashboard_scripted.py](../interface/dashboard/dashboard_policy/dashboard_scripted.py), [dashboard_ppo.py](../interface/dashboard/dashboard_policy/dashboard_ppo.py) | Describes the settings that differ between Scripted and PPO.                               |
| `dashboard_static/`                                                                                                                                                                       | Provides one shared page, parameter controls, charts and WebRTC client.                    |

The page/API and the flight are separate: opening the page doesn't start physics. **Hover keeps the flight running at a fixed position; Pause freezes it.** Stop saves what has been recorded so far.

For screenshots, buttons and everyday use, see [DASHBOARD_INTRO.md](DASHBOARD_INTRO.md).

## 8. Where it runs and how the entry points fit together

The workstation code locations are:

| Copy             | Package location                                                   |
| ---------------- | ------------------------------------------------------------------ |
| Personal         | `/name/jwst_inspect/autonomous/src/jwst_code/`                   |
| Shared team copy | `/data/groups/autonomous/jwst_inspect/autonomous/src/jwst_code/` |

`main` package at `b95f866`. This confirms the source and resources matched at that check; it doesn't test every teammate's account or prove the services are currently running. 

| Entry / file                                                                                      | What we've connected                                                                           |
| ------------------------------------------------------------------------------------------------- | ---------------------------------------------------------------------------------------------- |
| [launchers/run_dashboard.py](../launchers/run_dashboard.py)                                        | Starts the Dashboard page/API. Flight requests still use the workstation's Slurm setup.   |
| [launchers/run_autonomous.py](../launchers/run_autonomous.py)                                      | Starts Isaac and runs the selected policy through the common simulation setup.                 |
| [sbatch/run_dashboard.sh](../sbatch/run_dashboard.sh)                                              | Starts, reuses or stops the workstation CPU API job.                                           |
| [sbatch/run_webrtc.sh](../sbatch/run_webrtc.sh)                                                    | Starts a standalone streamed flight through Slurm.                                             |
| [sbatch/run_batch.sbatch](../sbatch/run_batch.sbatch)                                              | Starts a flight without a live window through Slurm.                                           |

The entry points all lead to the same core task logic. Source folders and output folders are separate: live Dashboard flights save under `/data/scratch/<user>/jwst_dashboard/<run-id>/`; standard headless Dashboard runs use `/data/scratch/<user>/jwst_dashboard/<run-id>/`.

## 9. What is ready for more policy work

The saved flight data can also help us train **behavior cloning** models. The full flight records provide state and action data, and saved RT/PT images add visual examples at each capture point. Before training, we need to select suitable demonstrations, match each input to the action it should predict, and split the data into training and validation sets. The data collection is in place; the BC dataset preparation and training code still need to be added.

| File or folder                                                  | What is already in place                                                                                                                  |
| --------------------------------------------------------------- | ----------------------------------------------------------------------------------------------------------------------------------------- |
| [ppo_controller.py](../autonomous/controllers/ppo_controller.py) | Loads a compatible saved PPO model and produces actions. Manual Hover/Abort uses Scripted control, then normal inspection returns to PPO. |
| [policy_registry.py](../interface/policy_registry.py)            | Connects a selected policy to its Dashboard and Isaac modules.                                                                            |
| `interface/isaac/isaac_policy/`                               | Scripted and PPO setup code calls the core controllers while sharing scene, physics, recording and capture.                               |

For new Group 3 work, we can focus on **environment, controllers and evaluation**. Most interface code can stay shared; it only needs changes when a policy requires different settings, model loading or input data. PPO training, BC and image-based flight decisions are still future work in this package.
