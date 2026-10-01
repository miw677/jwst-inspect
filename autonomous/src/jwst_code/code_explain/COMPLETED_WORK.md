# Group 3 — Work Completed So Far

*Updated 1 October 2026*

We've built the Scripted flight system and added a four-step BC workflow: find a good teacher, collect its flights, train a model and test how it flies. We can use the Dashboard or one CLI command entry for both Scripted and BC.

**The BC workflow has now been tested on the workstation.** We selected a teacher, collected its flights, trained a small model and tested it against the teacher. The teacher passed all four flight cases; the BC model passed none. So we have a working workflow, but **we don't yet have a BC model that passes our flight checks**.

We then added small disturbances to some teacher flights, so the data also shows how to recover. The new collection test produced four accepted flights and **34,056 training samples**. We have not yet trained and flight-tested a new model using this recovery data.

```text
jwst_code/
├─ autonomous/                 # Our flight rules and policies
│  ├─ environment/             # State, safety, coverage and shared flight settings
│  ├─ controllers/             # Scripted, BC and saved PPO model playback
│  ├─ behavior_cloning/        # The four BC steps, model code and flight comparisons
│  ├─ evaluation/              # Common CSV recording and flight metrics
│  └─ scenes/                  # The simple test scene
├─ interface/                  # Connections to Isaac, other groups and the page
│  ├─ isaac/                   # Physics, scene setup, cameras and policy loading
│  ├─ group1/                  # Published scene and Inspector settings
│  ├─ group2/                  # Factory capture and image/flight-data exchange
│  ├─ dashboard/               # Shared page, controls, charts and BC workbench
│  ├─ cli_runtime.py           # Sends CLI requests through the same backend
│  └─ task_storage.py          # Readable task names and output folders
├─ gpu/                        # GPU limits, resource measurements and Slurm jobs
├─ launchers/                  # Dashboard/CLI entry points and internal workers
├─ sbatch/                     # Scripts used by the workstation backend
└─ output/                     # Local results; workstation results stay in scratch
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
<td>Start, monitor and cancel jobs. Watch live flights, use Hover/Continue and Abort/Return, and review saved results. Each BC step has its own history list, including results from CLI jobs.</td>
</tr>
<tr>
<td style="vertical-align: top;"><strong>Group 1 and Group 2 integration</strong></td>
<td>Use the published Inspector model, mass, inertia and camera settings. Use the reviewed Group 2 Factory for paired RT/PT images and add its matching fields to the capture export. Our flight CSVs stay separate.</td>
</tr>
<tr>
<td style="vertical-align: top;"><strong>BC learning workflow</strong></td>
<td>Search Scripted settings, collect clean and recovery examples, train small networks and compare their flights with the teacher. All four steps have run on the workstation; model quality still needs work.</td>
</tr>
<tr>
<td style="vertical-align: top;"><strong>Shared CLI and GPU setup</strong></td>
<td>Use the same settings and checks from the page or terminal. Batch jobs reuse matching GPU measurements or measure first, then submit through Slurm. Real workstation jobs have tested both measurement and reuse.</td>
</tr>
</tbody>
</table>

### What we checked in the latest update

| Check | What actually happened |
| --- | --- |
| BC teacher search | A teacher passed the four search cases and four new check cases. For this small test, camera alignment was set to 1.2; the default 0.8 missed the 2° pointing check. We kept the defaults and pass rules unchanged. |
| First collection and training | Four accepted teacher flights gave 35,806 samples. One model trained for 21 epochs; epoch 6 was kept as the best. |
| Teacher versus BC flights | Teacher passed 4/4; BC passed 0/4 and flew outside the allowed range. The model was rejected, so the separate final test was not used. |
| New recovery examples | A later collection gave four accepted flights and 34,056 samples: two clean flights and two with small disturbances. Labels and action history matched the flight records. This data has not yet been used for a new model test. |
| Dashboard history | A real browser showed saved CLI and Dashboard results, restored each step's selection after reload, and displayed the rejected BC comparison. |
| JWST pictures and WebRTC | A 2,500-step flight saved 25 RT/PT pairs with the new lighting. A separate normal CLI check saved 5 pairs in 500 steps. Live WebRTC was also checked. |

The recovery/history update passed **215 distinct local tests and 11 server tests**. One of those
server checks covered a case that Windows skipped. These are tests of the feature, not proof that
BC now flies well. All flight records, datasets, models and failed attempts were kept.

Details: [four-step BC test](../../outputs/bc_full_workflow_2026-10-01/RESULTS.md),
[recovery and history checks](../../outputs/bc_recovery_history_2026-10-01/RESULTS.md),
[lighting and CLI capture](../../outputs/jwst_lighting_2026-10-01/RESULTS.md).

### What the earlier recorded flight shows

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
| Task result           | **Successful for that recorded run:** coverage above 95%, no safety violations and no aborts requested.              |

Sources: the saved [episode summary](../output/175e263d234c4affa9e5f7e8cceac15f/metrics/episodes.csv), [full flight record](../output/175e263d234c4affa9e5f7e8cceac15f/metrics/telemetry.csv) and [workstation test report](../../outputs/workstation_reorganization_2026-09-15/RESULTS.md).

This saved flight met the task-success rules described below. It is an earlier Scripted result, not a test of the current Inspector setup or BC workflow. A cleanup error after saving the flight data was fixed and checked in a later 100-step run.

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

This is where we keep Group 3's shared flight state and task rules. If we're changing coverage, navigation goals, safety or episode behavior, this is the place to start. Flight policies belong in `controllers/`; shared flight records belong in `evaluation/`. BC search, training and its comparison rules live in `behavior_cloning/`.

| File                                                                            | What we've built                                                                                                                                            | Key entries                                                                                                       |
| ------------------------------------------------------------------------------- | ----------------------------------------------------------------------------------------------------------------------------------------------------------- | ----------------------------------------------------------------------------------------------------------------- |
| [parameter_settings.py](../autonomous/environment/parameter_settings.py) | Keeps the same flight parameter names, ranges, units and checks for Scripted and BC. | `CONTROL_PARAMETERS`, `CONTROL_GRIDS` |
| [thruster_actuation.py](../autonomous/environment/thruster_actuation.py) | Optional individual-thruster commands, pulse limits and fuel tracking. This is separate from the default ideal force/torque mode. | `ThrusterActuation` |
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

Ordinary scoring starts when the flight first enters Inspection. Initial Approach/Hold steps give **0 points**
unless a safety rule is broken. Coverage and flight records still update throughout.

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

Flights started through the workstation Dashboard save their results here. CLI and BC workflow folders are listed in Section 8:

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
| `metrics/telemetry.csv` | **One row per real flight step**, with `episode_id`. Fields cover episode/phase, motion, actions, effort, navigation, coverage, pointing, score, maneuvers and safety.                                |
| `metrics/episodes.csv`  | **One row per episode**, updated while running and finalized at the end. Fields include coverage, success, score, distance/pointing errors, speed, path length, effort, Hover/Abort totals and violations. |

For example, 10 complete 6,000-step episodes give **60,000 telemetry rows and 10 summary rows**. The full column descriptions are in [EXECUTION_FLOW_AI_read.md, Section 4](EXECUTION_FLOW_AI_read.md#4-output-locations-and-csv-reference).

Thrust effort is recorded in **N·s** and turning effort in **N·m·s**. These let us compare control effort; they aren't fuel use or energy consumption without an engine model.

`metrics.py` also provides `compute_gate_summary()` for configured benchmark checks and `compare_actions()` for supplied RT/PT/truth action comparisons. Having these functions doesn't mean an R2P experiment has been completed. The current recorder marks the benchmark gate **not applicable** for continuous inspection; that is separate from `task_success`.

The [CSV checks on 15 September](../../outputs/csv_grouping_2026-09-15/RESULTS.md) passed **277 tests**, with five skips, and confirmed matching saved/rebuilt values across repeated maneuvers, coverage resets, a violation and manual stop. These were local checks, not a new workstation flight.

## 5. Simple and Group 1 use the same flight system

**Simple** is our small test scene. **JWST** uses the published JWST scene and Inspector. **Solar** adds the solar-system background. All three use the same flight rules and policy interfaces.

The Group 1 adapter now reads the Inspector specification, including mass, inertia, camera and coordinate settings. The current default still uses adjustable ideal force and torque limits. It does not claim to match the real capacity of every published thruster. The individual-thruster option is kept separate.

For the **JWST scene**, we added steady fill light to make dark surfaces easier to see and kept a dim
star background. The Inspector's original lamps stay in place. Front, side and rear RT/PT views were
checked on the workstation, followed by real flights. These are display settings, not a calibrated
space-lighting model. See the [lighting test](../../outputs/jwst_lighting_2026-10-01/RESULTS.md).

The **Solar scene** keeps its separate overview controls: **JWST nearby**, **Solar system** and **Zoom**.
Its guides and overview fill are hidden from capture. The latest lighting test covered JWST, not Solar.

| File                                                                         | Completed function                                                                                                                       |
| ---------------------------------------------------------------------------- | ---------------------------------------------------------------------------------------------------------------------------------------- |
| [isaac_scene_loader.py](../interface/isaac/isaac_scene_loader.py)             | `load_scene()` selects the scene and sets up the Inspector and camera paths. Simple comes from `autonomous/scenes/simple_scene.usd`. |
| [group1_adapter.py](../interface/group1/group1_adapter.py)                    | Loads the Group 1 composition, checks its units and objects, and passes the zone sizes to the shared task-distance rules.                  |
| [jwst_scene.usda](../interface/group1/group1_scene/jwst_scene.usda) | Combines the original JWST background and overview with the published Inspector. |
| [group1_scene.usda](../interface/group1/group1_scene/group1_scene.usda) | Combines JWST, the Inspector, cameras and the solar-system background. |
| [group1_inspector.py](../interface/group1/group1_inspector.py) | Reads the reviewed Inspector specification and applies its physical and camera settings. |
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

Pictures are currently for viewing, recording and data exchange. They don't yet drive the controller.
The new JWST lighting was checked in saved RT/PT pictures and a live stream. Capture still pauses the
simulation and switches rendering modes, so WebRTC can pause during capture. The lighting change
does not solve that delay.

The capture adapter loads Group 2's `factory/replicator.py` and its `ReplicatorManager` class. It checks
the reviewed file hashes before loading it. This is the image renderer, not a trained perception model.
Group 2 camera, pairing and schema fields are added to its capture output, while our existing export
fields stay available. These are image records, not estimated poses from a perception model.

We also prepared a [Group 2 interface revision](../../group2_interface_revision/README.md). It explains
which pose, image ID, timestamps and camera/frame information Group 2 should send, and adds checks for
bad or inconsistent packets. Group 3 still needs to connect real perception output to our flight state.
The revised contract alone does not complete image-based flight or an RT/PT policy comparison.

## 7. Dashboard: one place to run and watch a flight

We can choose the scene and policy, set the episode length and motion parameters, watch WebRTC, follow six telemetry charts, inspect RT/PT pairs and download results. Pause/Resume, Stop, Hover/Continue and Abort/Return share the same flight-control path.

| File or folder                                                                                                                                                                              | Completed function                                                                         |
| ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ------------------------------------------------------------------------------------------ |
| [dashboard_web.py](../interface/dashboard/dashboard_web.py)                                                                                                                                  | Serves the page and handles requests for controls, state, telemetry, images and downloads. |
| [dashboard_config.py](../interface/dashboard/dashboard_config.py)                                                                                                                            | Provides defaults, checks settings and passes them to the flight.                          |
| [dashboard_flights.py](../interface/dashboard/dashboard_flights.py)                                                                                                                          | Creates and tracks runs, reads results and sends flight-control requests.                  |
| [dashboard_workstation.py](../interface/dashboard/dashboard_workstation.py)                                                                                                                  | Manages the page/API and stream ports; uses `gpu/` for GPU job handling.          |
| `dashboard_policy/` — [dashboard_scripted.py](../interface/dashboard/dashboard_policy/dashboard_scripted.py), [dashboard_ppo.py](../interface/dashboard/dashboard_policy/dashboard_ppo.py) | Describes policy-specific controls. BC also has its own model-loading settings and workbench.                               |
| `dashboard_static/`                                                                                                                                                                       | Provides one shared page, parameter controls, charts and WebRTC client.                    |

Each BC step has a **Start button, Cancel job button and progress box**. The box shows whether the
job is queued, measuring GPU use, running or finished. It also shows the current parameter set,
episode or training epoch when that information is available.

Each result panel has its own **History** list. We can reopen the teacher's parameters, a dataset,
training curves or a flight comparison. Failed and partial runs are kept too. The page remembers our
four selections after reload. Viewing a past result does not change the inputs for the next job.

The workstation Dashboard reads this account's usual **Dashboard and CLI result folders**. Other
output locations need to be registered. A local Windows preview cannot read server folders on its own.
The first-step parameter table also stays visible before any result is available.

**Open BC live flight** starts a separate WebRTC flight with the selected saved model. Reviewing
history does not start a stream or rerun a flight. Live flight is separate from the paired Teacher/BC test.

If an API restart makes the page's request token out of date, the page can refresh it and retry a
request that the server rejected before starting work. It does not blindly resubmit a running job.

The page/API and the flight are separate: opening the page doesn't start physics. **Hover keeps the flight running at a fixed position; Pause freezes it.** Stop saves what has been recorded so far.

For screenshots, buttons and everyday use, see [DASHBOARD_INTRO.md](DASHBOARD_INTRO.md).

## 8. Two ways to run it, with the same settings

Use the **Dashboard** for buttons and charts, or **`python -m launchers.run_cli`** from the terminal.
The CLI can launch Scripted flights, the four BC steps or a saved BC model. From Windows it sends the
job to the workstation over SSH. Teammates do not need a separate manual `sbatch` command for each mode.
The shell scripts still run behind these two entry points.

New Scripted runs default to **JWST / Group 1, one episode, 8,000 steps and continuous inspection**.
Continuous inspection starts a fresh coverage cycle after a full pass while keeping the episode's total
coverage record. An explicitly loaded old setting keeps its saved value. BC also keeps the settings
saved with its teacher and model.

We moved common flight settings into `environment/parameter_settings.py` so the Dashboard, CLI and
Scripted teacher search use the same definitions. BC-specific training choices stay in `behavior_cloning/`.

| File | What it does |
| --- | --- |
| [run_cli.py](../launchers/run_cli.py) | One command entry for flight and BC jobs, including status and stop commands. |
| [cli_runtime.py](../interface/cli_runtime.py) | Sends those options to the same backend used by the Dashboard. |
| [gpu_limits.py](../gpu/gpu_limits.py) | Reads the account limits and checks the requested slices and time. |
| [gpu_plan.py](../gpu/gpu_plan.py) | Reuses matching resource measurements, or runs a short measurement and prepares the required plan. |
| [slurm_jobs.py](../gpu/slurm_jobs.py) | Submits, tracks and cancels GPU jobs, or checks whether an existing allocation can be reused. |

For a new Headless or BC batch, choose the task, GPU slices and an optional time limit. The new backend
handles the measurement and plan steps before submission. You normally do not need to supply a GPU-plan
JSON file. Live WebRTC uses the interactive job route. Slurm still decides when resources are available;
asking for more slices does not guarantee a faster run. This route has now submitted real workstation
jobs, and a repeated matching job reused the measurement without another short test.

Changing page text or an unrelated BC step does not require a new GPU measurement. Changing the
actual workload, slices or relevant runtime code can require one. Measurements must also stay within
the server's allowed age; this was **12 hours** in the recorded test. Reuse skips the measurement,
but it does not skip the Slurm queue or Isaac startup.

The four BC steps still run in order. Within a step, independent flights or model candidates can run
at the same time when the measured resource budget allows it. Stop also works during GPU preparation
and stops the jobs started for that task. Completed results and partial records stay saved.

Results stay on the workstation, including jobs launched from Windows:

```text
/data/scratch/<user>/
├─ jwst_dashboard/
│  ├─ <flight-id>/                      # Dashboard flights
│  └─ learning/<task-id>/               # Dashboard BC workflow
├─ cli/
│  ├─ headless/scripted/<task-id>/
│  ├─ headless/bc/<task-id>/            # BC workflow or Headless BC flight
│  ├─ webrtc/scripted/<task-id>/
│  └─ webrtc/bc/<task-id>/
└─ gpu/profiles/                        # Reusable resource measurements
```

Each flight keeps its CSVs in `metrics/` and any captured pictures in `group2_capture/`.
A BC workflow adds `optimize/`, `collect/`, `train/` and `validate/` for the steps it actually runs.
Its dataset is saved as episode arrays (`.npz`) with a file list and checks; trained weights are saved
as `policy.pt`. Keep the full result folder so the model, settings and teacher/data references stay together.

New task names include the date, minute, policy, operation and four random digits, for example
`20261001_2130_bc_train_4827`. Old folders are still readable. `--output` can choose another CLI root.

See [HOW_TO_USE](../HOW_TO_USE.md) for copyable Dashboard and PowerShell commands. Use the deployed
workstation path for your account; a local edit does not update a personal or shared server checkout.

## 9. BC: what the four steps now do

**BC means learning to copy the teacher's control actions.** Our teacher is Scripted with a chosen
set of flight parameters. The learner is an MLP: a small neural network that takes numbers and predicts
six commands, three for force and three for torque. It does not take pictures directly.

| Step | In plain English | What it saves |
| --- | --- | --- |
| **1. Optimize parameters** | AutoML tries different Scripted settings on the same test cases. Each set includes the four gains, speeds, force/torque limits and planning settings. Only a teacher that passes the checks can move on. | Tested settings, flight results and the selected teacher. |
| **2. Collect demonstrations** | Keep that teacher fixed and let it fly new examples. Some flights include small disturbances so it also shows how to recover. | Teacher answers, actual action history and original flight records. |
| **3. Train model** | AutoML tries different small networks and training settings. Keep a few with low prediction error for flight testing. | Model candidates, training curves and settings. |
| **4. Validate flight** | Let the teacher and BC fly the same cases. If a model passes, test the selected model on a separate new batch. If none pass, keep the failure results and stop. | Flight comparisons; a selected model and final test only if it passes selection. |

AutoML here uses **Optuna TPE**, which suggests the next settings from earlier results. Step 1 searches
flight settings; Step 3 searches neural-network settings. Steps 2 and 4 collect data and test flights.
You can run each step separately and reuse a saved teacher, dataset or model.

### How we compare teachers and models

First check safety, coverage, distance, camera pointing and requested maneuvers. A failed required case
cannot be hidden by a good average. For those that pass, compare completion times with the reference
flight in the **same scenario**. The ranking gives half the weight to the worst scenario type and half
to the average. Lower is better; close results use tracking error and control effort to break the tie.
The Policy score stays visible, but it does not choose the winner.

This avoids comparing a pure inspection flight directly with a longer flight that also has Hover or
Abort. Testing one parameter set only checks that set; it does not prove it is the best possible set.

### How the examples cover inspection and maneuvers

For teacher search, all parameter sets use the same schedule. Hover or Abort is requested halfway
through the **base steps**; Combined requests Hover at 30% and Abort at 70%. Approach counts toward
base steps. Time spent completing a requested maneuver does not. Commands wait for a legal flight phase.

**Steps 1, 2 and 4 all add the actual maneuver time.** If the base budget is 8,000 steps and a complete
Abort/Return takes 600 steps, that flight gets 8,600 steps. We count from the accepted command until
inspection resumes. Teacher and BC get the same base budget, but their total lengths can differ.
There are still maneuver timeouts and an overall cap, so a failed maneuver cannot run forever.

For collection, we vary the starting conditions and use new seeds. Only scenario types passed by the
teacher are used. With all four types selected, 40 demonstrations gives ten of each:

| Scenario | What happens during collection |
| --- | --- |
| Inspection | Normal inspection, with no added maneuvers. |
| Hover / Continue | 1–3 complete Hover/Continue cycles. |
| Abort / Return | 1–2 complete Abort/Return cycles. |
| Combined | 1–2 of each cycle type, with different orders and gaps. |

The collector uses the same actual-time rule; it no longer needs a separate flight just to estimate
maneuver length. Low coverage alone does not discard an example. Unsafe flights, poor tracking or
pointing, and unfinished maneuvers are excluded from training and retried within a limit. Their original
records stay saved. Corrupt data stops collection so it cannot silently enter training.

### How we added recovery examples

About half the demonstrations are clean, and half allow small disturbances. In the four-flight test,
that meant two clean and two disturbed flights. We spread them across the scenario types.

- Disturbances happen only during stable Inspection, not during Hover or Abort.
- Each short push lasts **20 steps**, using up to **5% of the configured thrust**. We do not disturb torque.
- Disturbed steps take up at most **5% of Inspection steps** in that flight. The teacher must recover
  before another push, with at least 100 clean steps between pushes. Fewer pushes are fine.
- The training answer is still the teacher's clean command. The input history records the command
  actually sent, including the disturbance. We do not teach the random push as the correct answer.

This lets the teacher show how to correct a small error. It is **not DAgger**: we have not added a loop
where BC flies, the teacher labels BC's mistakes, and the model is trained again. Whether these new
examples make BC fly better still needs a training and flight test.

### What the network learns from

Each input includes our 18-value state observation, the current flight phase, the navigation/camera
guidance and the previous command actually sent to the actuator. We stack the most recent **4, 8, 16 or 32 control steps** so the model
can see recent motion. History resets at each new episode. These extra guidance values come from our
mission code; Group 2 does not need to predict them all.

Step 3 searches learning rate, layer width, layer count, batch size, history length and weight decay.
It stops a candidate after 15 epochs with no validation improvement and keeps its best saved epoch.
Training, validation and test episodes are kept separate. A small prediction error earns a place in
the flight shortlist; it does not by itself mean the model flies well.

### Where the BC code lives

All paths below are in `autonomous/behavior_cloning/`, except the final controller row.

| File | Its job |
| --- | --- |
| [workflow.py](../autonomous/behavior_cloning/workflow.py) | Connect the steps and check that the saved teacher, data and model match. |
| [p1_automl_search.py](../autonomous/behavior_cloning/p1_automl_search.py) | Search the teacher's flight parameters. |
| [p2_collect_demonstrations.py](../autonomous/behavior_cloning/p2_collect_demonstrations.py) | Plan clean/recovery examples, add small pushes and check the teacher's flights. |
| [p2_dataset.py](../autonomous/behavior_cloning/p2_dataset.py) | Save clean teacher answers separately from the command history used as input. |
| [p3_automl_search.py](../autonomous/behavior_cloning/p3_automl_search.py) | Try training configurations and choose the flight shortlist. |
| [p3_train.py](../autonomous/behavior_cloning/p3_train.py) | Train and check one model candidate. |
| [p4_validate_flight.py](../autonomous/behavior_cloning/p4_validate_flight.py) | Run the Teacher/BC flight comparisons and final tests. |
| [bc_model.py](../autonomous/behavior_cloning/bc_model.py) | Define the network, input history and model loading. The weights live in result folders. |
| [flight_cases.py](../autonomous/behavior_cloning/flight_cases.py), [flight_evaluation.py](../autonomous/behavior_cloning/flight_evaluation.py) | Share scenario schedules and comparison rules across the four steps. |
| [automl_settings.py](../autonomous/behavior_cloning/automl_settings.py) | Define the training choices used by AutoML. |
| [controllers/bc_controller.py](../autonomous/controllers/bc_controller.py) | Use a saved BC model to choose each flight action. |

We also cleaned up the calls between these files. Training one model no longer calls back into the
search code. BC loads a checkpoint once, and each training worker reuses its checked dataset. Teacher
and BC use the same base assessment budget, with actual maneuver time added for each flight.

## 10. What still needs to happen

- Train with the new recovery examples and repeat the paired flights. The first small BC model did not pass.
- Check more seeds and training settings before sharing a qualified BC model.
- Investigate the occasional Isaac startup stall and WebRTC pauses during capture. A startup timeout
  now reports a stuck BC launch instead of waiting forever; it does not fix the underlying cause.
- Connect actual Group 2 perception output before claiming image-based control or RT/PT policy results.
- Complete PPO training and the broader multi-seed acceptance experiments. Saved PPO playback is already supported.

The changes above were implemented locally and tested in the personal workstation checkout. This is
not a shared release or a completed acceptance campaign. The [task mapping](COMPLETED_WORK_TASK_MAPPING.md)
shows which A–K items the code and saved results support.
