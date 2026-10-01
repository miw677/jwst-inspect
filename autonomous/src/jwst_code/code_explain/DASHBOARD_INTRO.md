# JWST Autonomous — Dashboard Guide

## 1. Start and stop

**GPU resources:** Scripted and BC share top-row slices/time controls. Slices default to 4; the page
shows the current account/partition maximum. An unchecked time limit uses automatic batch estimates
or the Live WebRTC 60-minute default. Check it to enter minutes manually. Slurm remains authoritative.

Headless/BC submissions automatically prepare a measured GPU plan when the workstation requires one.
The task may show Preparing, Measuring or Queued before Running. Fresh matching evidence is reused;
otherwise a bounded real workload is measured in an interactive GPU allocation. No manual JSON path
is required for ordinary use. The task's `gpu/` folder retains status, plans, logs and submission receipts;
resource evidence is cached in `/data/scratch/<user>/gpu/profiles/`. Cancel works during preparation.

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
| **Overview**             | Watch the scene and flight path with Live WebRTC on. In Solar, use **JWST nearby**, **Solar system** and **Zoom** in the bottom-right panel to change the view; distant bodies have labels and orbit lines.                                                                                                                                                   |
| **Mission telemetry**    | See six charts: step score, total score, distance error, relative speed, cycle coverage and camera pointing error. Total episode coverage is shown below the coverage chart.                           |
| **Inspector camera**     | See matching **RT / Real-time** and **PT / Path-traced** images from the same capture step. You'll need **Group 1 + Live WebRTC** and the Group 2 Factory.                            |
| **Run recording**        | Check how many data rows and image pairs have been saved, plus the last save time. Download links appear as results are saved.                                                                         |
| **R2P evaluation**       | This section is for future comparison work. It doesn't show real evaluation results yet.                                                                                                               |

Overview brightness uses Isaac's own **Property** panel: select `OverviewCamera` for **Exposure**, or `/World/FlightVisuals/OverviewLighting/Fill` for the fill light's **Intensity/Exposure**. Keep **Stage Lights** to show the star background. The fill follows your view and is hidden during RT/PT capture.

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
Choose Simple, JWST or Solar before starting. JWST and Solar share the Group 1 recording format and both support Live WebRTC or headless. Each run gets its own ID.
The workstation writes to personal scratch; no link in the source folder's `output/` is needed.
Use `metrics/manifest.json` to find exact CSV paths. Older runs remain at their original locations.
New task IDs use `YYYYMMDD_HHMM_policy_operation_NNNN` (America/New_York time and four random digits).
Directory creation retries collisions. Both flight and BC learning records retain precise creation times
and separate Slurm job numbers. Older 32-character IDs still work. Unified CLI results are separate by
default under `/data/scratch/<user>/cli/<mode>/<policy>/`; BC learning uses `headless/bc/`.

The charts show fewer points to keep the page fast, but **telemetry.csv keeps every recorded step**. Removing old images doesn't remove the flight CSVs. For all CSV columns, see [EXECUTION_FLOW_AI_read_V2.md, Section 4](EXECUTION_FLOW_AI_read_V2.md#4-output-locations-and-csv-reference).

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
| **Run scene**              | Choose **JWST** for JWST + published Inspector, **Solar** for JWST + solar system + the new satellite, or **Simple** for the basic test scene. JWST is the Dashboard default; selection is locked during a run.                                           |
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
| **Available thrust**         | **6.005299 N (Group 1)**     | Ideal force limit on each world axis, scaled from the original acceleration.                                                                       |
| **Available torque**         | **2.978508 N·m (Group 1)** | Ideal torque limit on each world axis. The manual form links fractions; AutoML searches both independently. |
| **Speed limit**              | **0.8 m/s**   | The flight speed limit.                                                                              |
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
| **Approach speed**   | **0.6 m/s** | Flying toward the inspection area.    |
| **Inspection speed** | **0.5 m/s** | Flying around JWST during inspection. |
| **Abort speed**      | **0.8 m/s** | Moving out to the farther orbit.      |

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
| **Stop & keep results**        | During a flight                             | Stop the flight and keep what's been recorded so far. The API stays open.                                                                    |

**Hover holds the inspector in place while time, steps, pictures and scores keep going. Pause freezes the simulation.** You can't use Hover or Abort while paused. Once you're inspecting again, you can use them again without losing the episode history.

Button requests take effect at the **next control-step boundary**. A step or picture capture already in progress finishes first. Hover saves the actual position when the request is accepted, then brakes and returns to that point. With PPO, manual Hover and Abort use Scripted control; PPO takes over again for normal inspection.

### Imaging controls — below Inspector camera

Set **External Group 2 Factory directory** to the Factory folder on the workstation, then turn on **RT / PT capture**. You'll need Group 1 and Live WebRTC. Pictures are taken throughout the flight, including while approaching, hovering, retreating and returning.

| How often to take pictures      | Steps per pair | Pairs in 8,000 steps | Episodes kept by default |
| ------------------------------- | -------------- | -------------------- | ------------------------ |
| Every step                      | 1              | 8,000                | 1                        |
| Every 1 s                       | 10             | 800                  | 3                        |
| Every 5 s                       | 50             | 160                  | 3                        |
| **Every 10 s — default** | **100**  | **80**         | **5**              |

Each pair has one RT and one PT image. The default gives up to **160 images in an 8,000-step episode**. The times above are simulation time.

Turn on **Save every capture** to keep all pairs and their `flight_data.csv`. With it off, you can still see the latest pair, but you won't keep every picture.

**Keep separately** lets you keep pictures from 1–5 episodes for each capture interval, including the current episode. Once that limit is reached, a new episode replaces the oldest episode's pictures at that interval. The flight CSVs are kept separately.

## Inspector profile and capture fields (2026-09-23)

The published Inspector integration pins deliverable **v2 / engineering v6**, with **144.127184 kg
initial wet mass**, its matching COM/full inertia tensor and the unchanged PortNavigation camera.
Source +Y maps to Group 3 body -X; camera up maps to body +Z. The asset and specification use the
immutable `/data/shared/assets/digital_twin/inspector_microsat/versions/v2/` directory.

The default uses **ideal independent world-axis force/torque limits**. Force scales from 0.5 N at
12 kg to **6.005299 N**; torque scales from 0.05 N m at 0.8 kg m2 to **2.978508 N m**, using the
largest principal inertia. These are experimental control limits, not published nozzle capabilities.
X/Y/Z have equal command authority and attitude remains camera-facing. Full-tensor attitude dynamics
are retained, so equal torque limits do not imply identical angular acceleration about every body axis.

Dashboard speed limit is **0.8 m/s** and angular limit **10 deg/s**. Original Scripted approach,
inspection and Abort requests are **0.6 / 0.5 / 0.8 m/s**; these are requests, not guaranteed actual
speeds. The four gain starting values remain **0.35 / 0.8 / 0.8 / 1.2**. Braking uses
`m*v^2/(2*F) + v*delay + 0.1`, with **0.2 s** planning delay and **7.94 m** at Dashboard defaults.
Changing searched force recalculates braking. Hover/arrival speed tolerance remains **0.1 m/s**.

The published 28-valve model remains an explicit programmatic reference via
`inspector_mission(base, use_published_thrusters=True)`. Only that mode uses 0.025 N valve ratings,
bounded allocation, valve delays, minimum pulses and finite nitrogen. Default flights do not activate
those constraints. Metadata, study identity and BC physics contracts distinguish the two modes.
Simple retains its original ideal model. Native flight qualification is still required.

Group 2 capture loads the reviewed `replicator.py` and `class_labels.py` from
`/data/groups/benchmark/source/src/generation`, with both hashes checked before execution. Its private
dependency is isolated from other installed `factory` packages. Default saved images are **2464 x 2056**;
the WebRTC overview remains 1920 x 1080. The reviewed Factory hash is `e5826747...`; schema v2 and
class-label bytes are unchanged. The live adapter explicitly selects viewport capture and retains its
own physics freeze, actual-camera validation and isolated sensor product. Upstream offline annotator
orchestration is not used to advance a live flight. No trained perception model is included.

`group2_capture/episode_*/flight_data.csv` preserves its original **19 columns** in order and appends
**26 fields**. The additions include schema reference/hash and scope, frame ID/seed/dt, truth/frame/unit
markers, `cameras`, `resolution`, `realtime`, `pathtraced`, `controls`, pixel intrinsics, Inspector/Factory
provenance, and body/camera transforms. Structured cells contain JSON. Image paths are relative to the
episode folder. Camera positions are in world metres; old x/y/z remain target-relative body-origin truth.
USD matrices use row vectors, translation in row 3, camera -Z forward and +Y up. `look_at` is a point on
the actual optical axis at target-centre range, not an estimated target pose. Offline CSV rebuild uses
the same serializer; historical records leave unavailable added fields empty.

The supported schema-v2 portions are **camera metadata and CounterfactualPair**. Randomized materials,
semantic labels, dataset-contract hashes and learned pose estimates are not fabricated, so this is
explicitly a continuous-flight RGB subset. Our **telemetry.csv (72 columns)** and **episodes.csv
(45 columns)** retain their current layouts and calculations. Perception PRs are not runtime dependencies for ground-truth BC.


## BC learning workspace

Choose **BC**, or open `?policy=bc`. All labels are English. Each stage can run independently using a
saved result. **Run remaining steps** starts at the selected stage and advances only after its predecessor
produces a qualified reusable artifact. Opening the page never starts an experiment.

| Stage | Normal controls | Additional settings and results |
| --- | --- | --- |
| Optimize parameters | Scene, mission scenarios, total parameter sets; automatic exploration/TPE | All 14 parameters use automatic registered ranges. The read-only result table shows initial values, bounds and selected values. The curve and matrices show time-ratio evaluation, qualification and separate coverage/quality results; the circled ? explains selection. |
| Collect demonstrations | Teacher source, target qualified episode count | Read-only teacher summary: saved scene, scenarios and all 14 effective parameter values. History length and collection rounds remain configurable; quotas use the teacher's tested scenarios. |
| Train model | Dataset, model trials, shortlist size, maximum epochs; always AutoML | All six training parameters use automatic candidates. **Selected training configuration** is read-only: initial values, recorded ranges/candidates and selected values. Early stopping is fixed at 15 epochs. |
| Validate flight | Model and assessment episodes per policy/batch | AutoML first flies the shortlist on development seeds, selects by qualified matched-scenario time ratios, and then tests that winner against its teacher on a separate final seed set. Matrix/curves show final flight results; the candidate table shows selection results. |

All fourteen teacher parameters and all six BC hyperparameters participate in search; there are no
Search/Fixed switches. Acceptance criteria, spacecraft mass/inertia and reward coefficients remain
fixed experiment conditions. Each starting value must lie inside its range or candidate list; discrete
lists require at least two candidates. Initial exploration is automatic and included in the total budget.

The selected parameter table describes one measured configuration, not independent maxima or a
guaranteed global optimum. A feasible search winner remains provisional until independent validation
passes. Constraint margins must all be <=0. Step 2 reads the verified teacher export, including its
actual thrust and torque; editing Step 1 cannot change that saved teacher. Missing historical scores
remain blank. Older qualified artifacts are readable, but old GP/fixed-mode study settings must be
re-created as a new all-parameter study. Browser settings use a new storage version to discard obsolete modes.

When viewing a recorded collection, **Teacher used by displayed dataset** retains that run's original
teacher summary independently of the source selected for the next collection.

All BC candidates use the same seed-based train/validation/test split and training-only normalization.
AutoML never ranks models by test loss. Median pruning can stop unpromising trials after warmup; early
stopping limits an individual model. Histories are rebuilt causally from dense episode shards, with zero
padding at each episode boundary, so an existing dataset can be reused for different history lengths.
The shortlist is ranked by validation action MSE; final selection additionally requires native flight
qualification. If no candidate qualifies, final tests are not evaluated. Final results cannot be reused
as tuning data while continuing to claim that the same seeds are held out.

The normal training path requires CUDA and never silently falls back to CPU. Optuna proposal logic runs
on CPU; native flights and neural-network training use the GPU allocation. **Requested GPU slices** is a
Slurm resource request, not a promise of an entire dedicated GPU. This version executes trials
sequentially within one allocation. The wall-time limit covers every stage in the submitted job.

Under **Artifact locations & reuse**, import a complete result directory on the Dashboard host. Results
are referenced in place; metadata and weights are pinned by hash at submission. Keep `learning_context.json`
with the dataset/model to retain teacher lineage and excluded seeds. Keep the entire AutoML result tree,
including its candidates and receipts. Candidate paths currently refer to the original location; moving
only the top-level checkpoint does not preserve shortlist validation. Single-model imports remain supported.
Each Dashboard submission creates a new result directory. Low-level teacher/AutoML search resume requires
identical frozen settings and source hashes; an unfinished neural trial restarts from its initial weights,
not its last epoch. Completed and pruned trials are retained.

| Output beneath `<dashboard-root>/learning/<job-id>/` | Meaning |
| --- | --- |
| `optimize/search.json`, `search.sqlite3` | Search settings, persistent Optuna study, measured trials and estimated importance |
| `collect/batch_*/`, `collect/dataset/`, `collection_progress.json` | Native attempts, immutable combined episode shards, per-scenario qualification quotas |
| `train/automl_search.json`, `training.sqlite3`, `candidates/` | Trial settings, epoch progress, hashes, completed/pruned candidates and shortlist |
| `train/policy.pt`, `training_report.json`, `bc_run_config.json` | Best validation-loss checkpoint, awaiting flight selection; AutoML test errors are still reserved |
| `validate/candidate_selection.json`, `candidate_*/` | Paired development flight results and the frozen candidate choice |
| `validate/model/`, `final/`, `comparison.json` | Selected model, reserved action test, separate final paired flights and comparison curves |

Failed/cancelled jobs retain prior completed artifacts and partial attempt files. They are never shown as
successful flights. The final flight receipt remains separate from the original immutable checkpoint.
An independent single-model validation uses the paired final flight path without candidate search.

**Open BC live flight** uses the selected model with the shared WebRTC viewer and Hover/Continue,
Abort/Return, Pause and Stop controls. This exploratory flight is separate from reproducible qualification.
Windows supports configuration and layout preview; GPU launch buttons require the workstation. Local
tests validate orchestration, actual small numerical training and UI behavior, not native PhysX/WebRTC performance.

Both BC optimization scenes use 0.1 m/s settling tolerance and default to 12,000 steps.
The training search starts at **0.0003**, with **0.0001-0.001** in **0.0001** increments.

### Shared Scripted and BC controls (2026-09-30)

Scripted and the BC teacher search use `autonomous/environment/parameter_settings.py` for the same 14
control names, units, permitted bounds and command grids. Scripted selects a value; BC automatically
searches its registered default intervals. The four primary Inspector controls now agree:

| Parameter | Permitted range | Increment | Default |
| --- | --- | --- | --- |
| Available thrust | 3.00-12.00 N | 0.05 N | 6.00 N |
| Available torque | 1.50-6.00 N m | 0.05 N m | 3.00 N m |
| Speed limit | 0.40-0.80 m/s | 0.01 m/s | 0.80 m/s |
| Angular speed limit | 5.00-10.00 deg/s | 0.01 deg/s | 10.00 deg/s |

Thrust and torque are independent inputs. Braking distance uses the selected force and linear limit;
braking angle uses selected torque and angular limit, with the existing mass/inertia and delay formulas.
All four fields show two decimals. Scripted sliders and AutoML proposals obey the same grids; angular
flight configuration stays in rad/s. The Simple scene retains its own 0.50-1.00 N / 0.05-0.10 N m scale.

Gain bounds are 0.10-0.70, 0.30-1.50, 0.30-1.50 and 0.60-2.40, using 0.01 / 0.05 / 0.05 / 0.05
increments respectively. The three speed requests use 0.05-0.80 m/s in 0.01 increments, further limited
by the selected total speed cap. Travel penalty uses 0-0.10 in 0.005 increments; Waypoint tolerance uses
2-8 degrees in 0.5 increments. Their effects on planning remain active.

Speed request margin is absent from the search: current configurations fix `safety_speed_fraction=1`.
Coverage angle is searched in BC (default 40 degrees), using 20-60 degrees in 1-degree increments.
Mass/inertia, reward weights and acceptance thresholds remain fixed. Teacher cruise context uses the
same full speed fraction as its controller, including reduced speed limits. BC playback retains its
teacher cruise context. Search cannot relax the frozen study safety ceilings.

All four workbench stages show their settings directly. There is no Advanced settings section and the
training search editor stays expanded; controller search settings are automatic. Run scene defaults to **JWST · Group 1**. The single
**Parameter sets to test** control spans **1-500**, default **1**. One set measures starting values and
independently validates them; it cannot establish an improvement over other combinations. Larger
budgets compare additional proposals. Initial exploration is derived within the total budget by
`min(total, max(2, min(16, ceil(total / 3))))`; there is no manual exploration editor.

Every set flies each selected scenario as a separate episode; four selected scenarios and 500 sets
therefore mean 2,000 search episodes, with additional qualification flights. Inspection has no scheduled
maneuver; Hover and Abort trigger at 0.5N, while Combined triggers Hover at 0.3N and Abort at 0.7N.
Continue/Return wait for completion and phase eligibility; every trial reuses the same frozen cases.

BC optimization defaults to 12,000 steps (20 simulation minutes), with 6,000-24,000 slider bounds in
1,000-step increments. New runs use `jwst-run-config-v7`; authored teacher studies use
`jwst-scripted-tuning-v7` and all 14 bounds. Prior linked configurations migrate to bounded, snapped,
independent command values when loaded; saved files are not rewritten. Qualified historical summaries
remain readable, including explicit older speed fractions in experiment receipts. Changed studies need
a fresh output directory. Browser settings use `jwst-bc-workbench-v10` rather than obsolete search ranges.
The shared 18-D observation, 6-D action, flight/capture CSV, GPU scheduling and native runtime remain.

### Teacher evaluation and fixed optimization cases (2026-09-30)

Step 1 searches all 14 registered controls automatically. The controller search editor has been removed;
the read-only result table retains initial values, frozen bounds and the selected measured parameter set.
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

First qualify safety, distance/pointing accuracy, coverage and all requested maneuvers in every case.
Coverage below target indicates an incomplete task within the budget and is shown separately from quality.
The first parameter set freezes the measured baseline. Missing or unqualified baseline timings stop the
study without exporting a teacher; increasing the budget alone does not waive safety or accuracy requirements.

For each identical scenario name/seed, ratio = candidate completion time / baseline completion time.
Repeated cases are averaged within their family. Each selected family has equal weight:

`evaluation = 0.5 * worst family ratio + 0.5 * mean family ratio` (lower is better).

Example for three selected families: A ratios 0.80 / 1.40 / 0.70 give 1.183; B ratios
0.90 / 1.10 / 0.90 give 1.033. If both qualify, B wins because its weakest family regresses less.
Values rounded to 0.001 tie by tracking/pointing error, then normalized force/torque effort.
Extra safe steps after first completion do not change the recorded completion times. The selected teacher
and initial baseline are tested on matching new seeds; only a qualified winner can be used by Step 2.

New authored teacher studies use `jwst-scripted-tuning-v7` and require a fresh output directory.
Browser settings use `jwst-bc-workbench-v10`, discarding hidden obsolete controller-range overrides.
The shared flight dynamics, reward calculation, CSV schemas, 18-D/6-D layout, BC network and training
search are unchanged. Step 4's existing BC candidate selection remains separate from Step 1 teacher scoring.

### Coverage angle search and gain units (2026-09-30)

Coverage angle (`coverage_half_angle_deg`) is now the 14th teacher search parameter. Scripted and BC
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
The same units appear in BC results. New teacher settings use tuning-v7 and browser storage v10.


## Adaptive demonstration collection - 2026-09-30

Step 2 exposes Teacher source and one collection setting: **Demonstration episodes**, 4-100 in
increments of four (default 40). It inherits the selected teacher's actual parameters and baseline
step budget N. Only families present in both that teacher's search and held-out validation are used.
All four validated families receive equal quotas: 40 requested demonstrations means 10 per family.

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
saved alongside this admission decision; Stage 1/4 still require their fixed coverage threshold.
More time helps preserve inspection opportunities but does not guarantee high coverage or BC success.

Only missing family quotas are retried, for at most three rounds internally. Earlier excluded shards
and reasons remain saved. Native/recording/hash/shape failures stop the job rather than triggering
random replacement flights. Collection records four causal frames internally; Step 3 can still search
history lengths by rebuilding windows. Old manual collection-round/history preferences are ignored.
The page shows saved counts, family quotas, current episode/step/phase, automatic budget and exclusions.

New manifests use **jwst-bc-demonstrations-v2**, `admission_policy: safe_demonstrations`, separate strict
`assessment.feasible` and `assessment.demonstration`, per-episode plans/budgets and rejection reasons.
Historical v1 datasets remain readable. Physics/action contracts omit episode duration, so unequal
shard lengths are compatible. Pre-action recording, seed-separated splits, phase-balanced training,
MLP architecture, shared 18-D state/6-D action, CSV schemas and camera/runtime lifecycle remain intact.


### Automatic BC training configuration (2026-09-30)

Step 3 exposes Dataset source, Training trials, Candidates for flight selection and Maximum epochs.
The manual training search editor is removed. Old browser search overrides are discarded while other
workflow preferences survive migration. Early stopping is internal and fixed at 15 epochs; Maximum
epochs remains a shared adjustable upper bound (default 100), not an AutoML search parameter.

| Training parameter | Initial value | Automatic candidates |
| --- | ---: | --- |
| Learning rate | 0.0003 | 0.0001-0.001, increment 0.0001 (ten values) |
| Hidden layer width | 128 | 32, 64, 128, 256, 512 |
| Hidden layers | 2 | 1, 2, 3, 4, 5 |
| Batch size | 256 | 32, 64, 128, 256, 512 |
| Causal history frames | 4 | 4, 8, 16, 32 |
| Weight decay | 0.0001 | 0, 0.0001, 0.001 |

Learning-rate proposals use the exact discrete grid, not logarithmic sampling or epoch-by-epoch
increments. All other choices are categorical, including numeric zero weight decay. TPE tries the
requested number of configurations without exhausting the Cartesian product. The network and strict
checkpoint reader support five hidden layers; existing smaller checkpoints remain readable.

The read-only Selected training configuration table uses actual saved receipts. It shows dashes before
a completed candidate exists, a provisional leader during search, the validation-error selection after
training, and the development-flight winner during Step 4. Final flight pass/fail remains explicit.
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
| Safety violations | Zero required |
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

The four stage cards omit their former AutoML/PhysX/CUDA badges. Optimize shows a short maximum-step
description and automatically updated 50% / 30% / 70% trigger steps. Collect demonstrations shows a
dynamic scenario/episode table from the selected teacher's tested and validated families, balanced in
the same order as collection. Without a teacher, the four-family table is explicitly a preview.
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
No frontend controls or flight/model algorithms were changed by the CLI integration.

### BC execution and selection consistency (2026-09-30)

- Shared flight ranges and parameter application live in `autonomous/environment/parameter_settings.py`;
  training choices and TPE helpers live in `autonomous/behavior_cloning/automl_settings.py`.
  `thruster_actuation.py` remains separate: it implements optional valve allocation/actuation physics.
- Collection retains variable episode lengths. Assessment uses the teacher's study budget for both policies,
  records the original model budget in `comparison.json`, and still rejects scene/physics/planning mismatches.
- Stage 1 and stage 4 share `compare_flight_times()` and `candidate_rank()` in `flight_evaluation.py`.
  Fixed safety/quality/maneuver gates come first; ranking uses equal weights for worst-family and mean-family
  matched time ratios. Lower error/effort break near ties. Policy reward remains display-only for new selection;
  historical reward receipts remain readable and are labelled separately. Final test seeds remain untouched until selection.
- BC worker setup reads one checkpoint payload on CPU, restores mission limits, then creates one network on
  the execution device. The temporary payload is released after controller construction; contract checks remain strict.
- One AutoML job loads/checks demonstration shards and fixes seed-disjoint splits once. It keeps immutable
  current frames and lazily caches only the current history length. Each candidate has fresh weights, optimizer,
  normalization and sampling seed. Complete resume skips data preparation when no candidate needs training.
- CLI flags, output folders, raw CSV schemas and native Slurm/PhysX execution routes are unchanged.
  Source fingerprints change after this refactor; in-progress studies keep their existing identity guard.

### BC internal call direction

Dashboard and CLI still use the same workflow. Stage 1 receives its flight runner from the workflow.
Stage 3 uses `run_training_search()` in `p3_automl_search.py` to check CUDA, run TPE and record dataset lineage;
`train_candidate()` in `p3_train.py` trains one configuration. Flight parameters are built by
`environment/parameter_settings.build_scripted_config()` before controller construction.
This cleanup changes no Dashboard controls, CLI arguments, output schemas or selection rules.
