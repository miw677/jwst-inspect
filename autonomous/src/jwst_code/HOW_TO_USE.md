# How to Use JWST Autonomous

Choose Image delivery A, B or both before starting; CLI uses `--group2-option A|B|both`
and the shared setting is `capture.option=optionA|optionB|both`. A is the default. Automatic and manual
captures use the same selection and create only the selected `group2/optionA` / `group2/optionB` roots.
A saves `frames.csv` plus camera `labels.csv`; B saves `pairs.csv` plus semantic GT (JWST/Solar).
With both, one capture supplies both image directories. Enabled U2 records belong only to A.
Managed manual photos use `step_<step>_<capture-id>/`. Older `flight_data.csv` archives remain readable;
their wide CSV descriptions below are legacy contracts, not files created in the new option roots.
See [the Group 2 contract](interface/group2/README.md) for portable exports and test-input separation.

**Personal guide for hzhang — GitLab package.**

[Start Dashboard](#11-start-dashboard) | [Stop Dashboard](#stop-dashboard) | [Use CLI](#2-unified-cli)

## 1. Dashboard

<a id="11-open-and-close-the-page"></a>
### 1.1 Start Dashboard

In **Windows PowerShell**, run these three lines first. `$project` defaults to your personal
**server directory**; change that line when needed. Use an absolute Linux path, not a Windows path.

```powershell
$ws = "hzhang@jwst-ws"
$project = "/home/hzhang/jwst_inspect/autonomous/src/jwst_code"
$port = ssh $ws "bash '$project/sbatch/run_dashboard.sh'"
```

For the shared GitLab version, set `$project` to
`/data/groups/autonomous/jwst_inspect/autonomous/src/jwst_code`.
Stop the current API using its original project before changing `$project`.

The server displays its progress and the browser address:

```text
Waiting for API job <job-id>: PENDING
Ready. Keep the SSH tunnel open, then open http://localhost:8089/
```

**PENDING means queued: keep waiting, without pressing Ctrl+C.** It can take several minutes.
**After `Ready` appears and the PowerShell prompt returns**, run this in the **same window**:

```powershell
ssh -N -o ExitOnForwardFailure=yes -L "8089:127.0.0.1:$port" $ws
```

Open **http://localhost:8089/** and keep PowerShell open. No further tunnel output is normal.
Choose the policy and **Headless / Live WebRTC**, then click **Start run**.

If startup reports an error, times out, or was interrupted, repeat the first block and wait for `Ready`
before running the tunnel command. Do not reuse a previous session's remote port.

### Stop Dashboard

**Finish your tasks first:**

| Running task | What to click |
| --- | --- |
| Flight | **Stop & keep results**; wait until saving has finished. |
| Live WebRTC session | After saving the flight, **Close session & release GPU**. |
| BC or another learning job | **Cancel job**; wait until cancellation is confirmed. |

Then press **Ctrl+C** in the tunnel window and run this command in the **same PowerShell window**.
It uses the same `$ws` and `$project` as startup:

```powershell
ssh $ws "bash '$project/sbatch/run_dashboard.sh' --stop"
```

In a new PowerShell window, first copy the two variable-setting lines from **Start Dashboard**,
using the project you actually started, then run the stop command above.

**This command stops only the Dashboard API.** Closing the browser or tunnel alone does not stop remote tasks.
Saved results are kept. For another flight in the same Live session, use **Stop & keep results** and
then **Start run**; use **Close session & release GPU** when finished with the session.

#### If you already closed the browser

Reopen the page with the startup commands and follow **Stop Dashboard** above.
If the page cannot be opened, use a new PowerShell window. First set `$ws` and `$project`
as described above, then run:

```powershell
# Find the numeric JOBID of the flight or learning job you want to stop.
ssh hzhang@jwst-ws "squeue -u hzhang"
# Replace JOB_ID. Cancel only the intended job; repeat for other intended jobs.
ssh hzhang@jwst-ws "scancel JOB_ID"
# Stop the page backend and check the remaining jobs.
ssh $ws "bash '$project/sbatch/run_dashboard.sh' --stop"
ssh hzhang@jwst-ws "squeue -u hzhang"
```

**JOBID** is the numeric Slurm ID, not the Dashboard's timestamp-based run ID. Direct cancellation may
interrupt the last save. Prefer [CLI cancellation](#24-inspect-control-and-stop-tasks) for a managed workflow.
If a tunnel window is still open, press **Ctrl+C** there too.

### 1.2 Scripted flight

1. Select **Scripted** and the scene: **JWST** (default), **Roman**, **Solar** or **Simple**.
2. Set GPU slices and, optionally, a manual GPU time limit at the top.
3. Adjust episode count, steps, controller settings, scoring and capture settings as needed.
4. Enable **Live WebRTC** for a streamed flight, or leave it off for Headless, then click **Start run**.
5. Watch the recorded status and results. Scene/settings changes apply to a new run; the active scene is locked.

JWST, Roman and Solar use the Group 1 scene integration; Simple uses the basic scene. Solar adds the supplied
solar-system overview. See the [scene reference](interface/group1/group1_scene/README.md) for asset details.
The default Group 1 control mode uses ideal independent force/torque limits. Selecting thrust and torque
does not activate the optional published-valve allocator.

| Live control | Behavior |
| --- | --- |
| Hover / Continue inspection | During Inspection, save the current physical position, settle back to it while facing the target, then resume inspection when requested. |
| Abort now / Return to inspect | Retreat from Inspection or Hover; Return becomes available after retreat completes. |
| Start run / Pause / Resume | One button follows the current session state. The first launch starts flying when ready. |
| Stop & keep results | End and save this flight. A live Isaac session stays open; Start creates a new flight record. Headless still exits. |
| Close session & release GPU | End the live session, close Isaac and release its owned Slurm allocation. Saved files remain. |

Manual maneuvers may repeat within an episode. Commands are accepted only in legal phases; unavailable
manual commands are not queued. Steps, telemetry and configured capture continue during Hover.
With continuous inspection enabled, a completed coverage cycle restarts the NBV planning cycle while
cumulative coverage is retained. Reaching the coverage target does not end the episode.
With `--continuous 0` / `--no-continuous`, full coverage stays at 100% and the mission cycle does not restart.
NBV continues inspecting using a separate navigation revisit map; full coverage does not request Hover or Abort.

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
| 1. Optimize parameters | Scene, mission scenarios, Parameter sets to test, episode steps | TPE searches all 14 controls, including inspection speed starting at 0.5 m/s. Shows ranges, measured selection, qualification and evaluation curves. |
| 2. Collect demonstrations | Qualified teacher, Demonstration episodes | Flies the selected teacher on varied cases. Shows the teacher parameters, scenario allocation, collection progress and exclusions. |
| 3. Train model | Dataset, AutoML (on by default), trials, epochs | Search training configurations, or turn AutoML off to train one configuration. |
| 4. DAgger (optional) | Model, rounds, episodes per round, maximum epochs per round | Let BC fly, label its visited states with the memoryless teacher, aggregate training data and retrain. On by default. Once Stage 5 has validated the refined model, the page shows DAgger's effect on the same paired seeds: a before / after table (qualified seeds, time and impulse gaps to the teacher, margins, peaks) and per-case time and impulse gap charts, with the cases of each family in a labelled band. A per-round summary (BC flights qualified, samples, validation error) is shown below it. |
| 5. Validate flight | Model, Assessment episodes | Compares Teacher/BC on paired cases, selects a qualified candidate (Total inspection passed) and runs a separate final assessment. Shows the verdict, the model's capability tags, per-seed coverage and effort curves (plus viewpoint-goal curves), BC − teacher differences and the flight checks for Teacher and BC. **Region checks on CPU physics** checks the published model on the component planner. |
| 6. Live flight | Policy (BC or teacher), model, seed, steps, U2 export, 8-region coverage, Total NBV or regional inspection | Its controls sit in the sidebar above Abort and Hover. Flies one seed live through WebRTC and draws six charts from the recorded telemetry: Total coverage (with a Total / 8 regions view), the latest regional inspection (each selected region from 0 % against the 95 % target), standoff error, camera pointing error, cumulative translation effort and relative speed (dashed line: the flight's speed limit). Shows the Stage 5 numbers for that seed (for a regional start, the region-check results) as references. The eight region choices are always shown and are disabled only in a scene without regions; for a BC model a note lists each control's verification status. A view, not a pipeline step. |

All 14 teacher controls participate in search. Inspection speed starts at **0.5 m/s** and can be optimized:
Inspector uses 0.1 m/s increments from 0.4 m/s to the selected safety ceiling. Each proposal selects the
0.4-0.8 m/s ceiling before sampling all three speed commands within it. The six neural training parameters
are searched when Stage 3 AutoML is enabled; otherwise their displayed starting values are used. Mass/inertia, qualification thresholds and reward coefficients are fixed experiment
conditions. There are no Search/Fixed switches or manual search sliders in the workbench.

**Step 1: fixed comparison cases.** Parameter sets to test is a total number of configurations,
not training epochs. It ranges from 1 to 500 and defaults to 200. A single set only measures and validates the
starting configuration; it cannot establish an improvement over alternatives. Initial exploration
is automatic and included in that total. Each set flies each selected family as a separate episode.
**Mission scenarios** shows one chip per family (Inspection, Hover / Abort, Viewpoints); by default every family
the scene can fly is selected. Viewpoints needs the scene's exported [viewpoint table](#viewpoint-table).

New BC tasks use **GPU batch flights** throughout search, teacher qualification, collection, DAgger,
candidate comparison and final held-out assessment. Network training uses CUDA; AutoML is on by default.
**Batch environments** controls simultaneous physical cases (1–256, default 32), independently of the
advanced **Parameter batch size** (1–8, default 8). One proposal can still fly multiple cases together.
For example, two proposals with three families need six rows if capacity permits. Each case retains
independent state, metrics and checkpoints; each trajectory advances in causal step order.

GPU BC requires headless operation, capture and U2 handoff off, ideal actuation, no Solar forces or CW,
zero sensor noise and no command delay. Unsupported combinations fail before submission and in the worker.
Ordinary flight settings remain separate. The resource profiler measures the requested batch capacity;
larger capacities require evidence that they fit the allocation and improve throughput.

After selecting a trained model, the advanced **CPU compatibility check** runs a separate frozen-model
comparison on ordinary process physics. Its report cannot reselect the model or replace GPU qualification.
CPU and GPU results are distinct experiments; neither backend is claimed numerically equivalent.
Viewpoint goals fly only in GPU batches, so this check skips the Viewpoints family and lists it in
`families_skipped`; the other families keep their share of the assessment count.

| Family | Commands for base step budget N |
| --- | --- |
| Inspection (`nominal`) | No commands; whole-vehicle Total inspection. |
| Hover / Abort (`maneuvers`) | Step 1: a Hover continued 5–30 steps later, then an Abort from a settled Hover and Return after a 100–300-step outer-orbit stay. Later stages: 1–2 Hover and 1–2 Abort cycles in random order and at random base-clock times; each case adds one special in turn (an early Continue, an Abort 5–30 steps into a Hover, an Abort after the stable hold, an outer-orbit stay before Return). |
| Viewpoints (`viewpoint`) | Goals from the JWST viewpoint table, each after the previous one completes: near shell arcs of 2–12 m, neighbour cones of 10° or 25°, at most one far arc of 15–40 m. Step 1: 3–4 goals and a final Hover. Later stages: 3–6 goals, optionally a final Hover and one goal replaced before it completes; every fourth case is mixed (1–2 near goals inside Total inspection). |

A goal is reached after 2 s within 1 m of its view with the camera aligned on a measured step; a goal not
completed within 120 s of Inspection ends the case. A final goal is followed by Hover and, after the stable
hold, a return to Total inspection. Pure viewpoint cases need no 95 % coverage; mixed cases still do. A
request replaced by a planned later command (an interrupt) counts as user-interrupted, not as a failure.

N defaults to 12,000 steps and may be 1,000–24,000; the Dashboard slider moves in 1,000-step increments.
Stages 1, 2, 4 and 5 use N as a base allowance for Approach and ordinary inspection. Hover/Continue and
Abort/Return pause this base clock until inspection resumes; their actual steps are added automatically.
For example, 6,000 base steps plus a 2,000-step Abort/Return means 8,000 actual steps. Triggers use the
base clock and wait for legal phases and required prior completion. The monitor shows base progress
and added maneuver steps separately. CSV step/time always means actual elapsed simulation steps/time.
Viewpoint goals run on the base clock; they add no steps.

Cycle timeouts and a total cap of min(3*N, 864,000) still apply. A timed-out or unfinished case fails;
extra time does not relax safety, pointing or coverage requirements. Selecting all three families means
three search flights per set, plus held-out validation flights (Assessment episodes, default 48 = 16 per
family) for the baseline and the top five search candidates; the best validated candidate becomes the
teacher (`result.json` lists all five).

Every case must pass fixed requirements (zero safety violations, coverage above 95% except in pure viewpoint
cases, standoff MAE <= 1 m, pointing p95 <= 2.5 deg, maneuvers within their time limits, every goal reached or
replaced as planned). Each family then scores **S = 0.5 x time ratio + 0.5 x estimated impulse ratio** against
the same baseline cases. Inspection times the 95 % coverage; Hover / Abort averages the ratios of its coverage,
stable-Hover and Abort-to-Return times; Viewpoints times its completed goals (mixed cases also the coverage).
Requests replaced by a planned interrupt are not timed. The set's score is the mean over families, lower being
better (baseline 1); only this mean ranks sets. The impulse counts translation plus attitude / lever arm (0.89 m
for the Inspector, 0.1 m for Simple) up to task completion; it ranks candidates and is not measured propellant.
Search flights stop once the task is complete (coverage where required, every scheduled maneuver and goal);
held-out validation, collection and ordinary flights keep their full budget.
Near ties use tracking/pointing error, then impulse ratio.
Teacher speeds stay below the sampled speed limit (inspection at most 80%, approach and abort at most
90%), and every teacher flight's measured peak speed and angular rate stay under 95% of their limits.
Policy reward is displayed separately and does not rank new selections. Qualification uses a frozen
coverage reference angle, so changing the searched Coverage angle cannot simply inflate acceptance.
An unqualified baseline stops the study; the winner must pass independent validation before collection.

**Step 2: varied demonstrations.** Demonstration episodes defaults to 192 with all three families. Viewpoints
count twice, so 192 flights are 48 Inspection, 48 Hover / Abort and 96 Viewpoints, 24 of them mixed (every
fourth viewpoint case). The total moves in steps of the family weight sum (4 for all three families), needs at
least three independent seed episodes for train/validation/test and stops at 256. With fewer families the
default keeps 48 flights per weight unit (96 for Inspection and Hover / Abort).
Only families qualified by the teacher's search and validation are used. Collection uses the selected teacher's actual saved
parameters. Older 0.45 m/s teachers remain readable and reusable under their original settings and
physical compatibility checks; a new default never relabels or rewrites those artifacts.

| Family | Collection plan |
| --- | --- |
| Inspection | No commands. |
| Hover / Abort | 1–2 Hover and 1–2 Abort cycles in random order; the four specials take turns case by case. |
| Viewpoints | Mixed cases first (1–2 near goals inside Total inspection), then pure cases of 3–6 goals. |

Saved seeds determine the counts, order, goals and spaced trigger positions within the teacher's N base steps.
Actual maneuver steps are credited during the flight, with no separate maneuver-timing calibration.
Every planned cycle and goal and the full base allowance must finish; a request replaced by a planned
interrupt counts as finished. Different episode lengths are supported;
failed attempts are saved and excluded. Stage 5 gives Teacher and BC the same base allowance, with each
policy's actual maneuver time added separately. This does not remove the separate GPU resource measurement.

Low coverage alone does not reject a demonstration. Unsafe flight, tracking/pointing failures or
failed/incomplete issued maneuvers or goals are excluded and missing quotas retried internally. Data integrity
or recording errors stop the job. A good teacher does not guarantee every new scene succeeds.

**Step 3: train the MLP.** AutoML is on by default. Turn it off to train one MLP with the configured
starting values; trials and shortlist size then do not apply. This training path does not require Optuna.
Training trials defaults to 24; each is one network/training configuration.
Maximum epochs ranges from 1 to 500 and defaults to 100 per trial. Early stopping retains the best epoch and stops after
15 epochs without validation improvement. Candidates for flight selection defaults to 3 and cannot
exceed Training trials.

| Parameter | Initial value | AutoML candidates |
| --- | ---: | --- |
| Learning rate | 0.0003 | 0.0001–0.001 in increments of 0.0001 |
| Hidden layer width | 128 | 32, 64, 128, 256, 512 |
| Hidden layers | 2 | 1, 2, 3, 4, 5 |
| Batch size | 256 | 32, 64, 128, 256, 512 |
| Weight decay | 0.0001 | 0, 0.0001, 0.001 |

All candidates share one seed-disjoint train/validation/test split. Feature normalization statistics come
from the train split as it is trained on, the recorded rows plus their relabelled copies (below); the action
error scale, the per-axis data-support figures and the feedback gate use recorded rows only. The model reads one
61-value frame (`jwst-bc-state-error-v3`) per control step, derived from the 44 stored policy inputs
(`jwst-bc-policy-inputs-v2`: state, phase, planner guidance and the viewpoint guidance: region mode,
target-attitude flag and target attitude) as world-axis directions, errors and inertia-weighted terms; it never
sees its own previous command or a history window. On viewpoint rows the attitude terms follow the target
attitude, and eight columns carry the region flag, the goal-arc and braking tangents and the target-attitude
flag. The network has two heads: the force head reads the translation blocks (position, speed, planner goal,
regional braking), the torque head the rotation blocks (attitude, rates, sightline, target-attitude flag), as
the teacher's own laws do, so a camera-only change cannot move the thrust. Models with the earlier 53-value
frame still fly Total flights and refuse viewpoint rows. Training also learns from
expert-relabelled copies: 25 % of each split's recorded rows (train and validation, every recorded phase) is
requested as copies, perturbed off the teacher's own trajectory (velocity, attitude about the boresight plane,
body rate, pointing, which turns the target attitude instead on viewpoint rows, and the goal's remaining arc on
regional Inspect rows; continuous random amounts; pole-cap rows are never turned in attitude) and labelled by
the recorded teacher run memorylessly (`expert_relabel.py`). Every Hover row also adds four range-only copies
(+-0.15 m along the radial): the hover point is stored relative to the vehicle, so the teacher's Hover command does
not follow the standoff range, and the few recorded Hover rows never show it. That teacher is the guided Scripted law
(`guided_scripted_controller.py`): plain Scripted on Total rows, regional arc braking and the supplied target
attitude on viewpoint rows. Validation copies descend only from rows outside the gate's probe set (up to 2048
rows per probe stratum), so a small validation split yields few or no copies there. Copies
left identical to their parent and copies whose teacher label saturates (|a| >= 0.9 on any axis) are dropped:
with a 0.55 1/s velocity gain the force saturates at about 0.06 m/s of velocity error, the end of the velocity
range, so roughly 70-75 % of the requested copies survive. Nothing is written to the dataset, and the counts
(recorded, excluded, requested, kept, unchanged, saturated) are recorded in the training report. On the teacher's flights attitude error and body rate move together, so without these copies the gains
cannot be told apart. Validation action error over the recorded rows plus their copies ranks the candidates
(the recorded-row figure is reported beside it and is the one comparable with models trained before the copies
existed), and each candidate must also pass the feedback-sensitivity
gate: on held-out recorded Inspect and Hover rows the model's response to fixed velocity, attitude, angular-rate,
pointing, roll, roll-rate, range and goal perturbations is compared with the memoryless teacher's response
(gain ratio bands where the teacher responds, a quiet band where it does not; `feedback_probes.py`), separately
in four strata: Total and viewpoint rows, each in Inspect and Hover (viewpoint strata judge roll as attitude and
add goal-arc probes in Inspect; pole-cap rows are left out). The gate's
rows are recorded rows kept out of the training copies, but its velocity, attitude, angular-rate, pointing and
roll-rate probes use the same perturbation primitives at magnitudes inside the trained ranges, so a pass shows
that the learned gains match the teacher's static law on that family; closed-loop behaviour is shown only by
flights (the smoke flight and DAgger round 1). A candidate that fails is excluded from the shortlist and from
publication.
A stratum with fewer than 500 rows is recorded as not evaluated; the gate fails when any stratum fails and
passes when at least one passes. A probe that leaves fewer than 100 unsaturated rows is skipped and listed,
not judged.
The gate result, the copy counts and the recorded-row validation loss are shown in the training summary of the
Dashboard and `--list --task-type learning`. Before a passed candidate flies, read its margin in the training
report (`feedback_sensitivity.strata.<stratum>`: `probes`, `damping_balance`): torque-gain medians at the 0.3 deg attitude and
pointing probes at or above about 0.8 and a damping balance at or below about 1.15; a balance near the 1.5 band
edge means a steady pointing lag 1.5 times the teacher's, at the stage 5 limit.
The test split does not guide AutoML. CUDA is required for the normal workflow. TPE proposals run on CPU,
and independent trials may run concurrently when the measured resource plan selects multiple workers.
The selected workflow stages run in dependency order. Stage 4 is skipped unless enabled.

The learning chart compares the **training loss** and **validation loss**: the average squared difference
between BC's six normalized action outputs and the teacher's six action labels (three force, three torque),
with each component divided by its typical size (RMS) in the training data, floor 0.005. The small attitude
torques, about 1% of full scale, therefore count as much as the forces. Raw force, torque and per-phase errors
stay in the training report. Rare strata (flight phase, split into Total and viewpoint rows) such as approach,
hold or viewpoint Inspect are sampled more often than their share of the rows, in proportion to the inverse
square root of their row count, so Total inspection still keeps most of the training. The loss measures action imitation, not distance from the orbit or coverage. All selected scenarios train one
model. A low loss still needs the flight test in Step 5.

**Step 4: optional DAgger.** The top **Run remaining steps** bar and this stage share the same DAgger
checkbox, on by default. Clear it to skip refinement between training and assessment. An independent
DAgger job can also use a saved model. Its three independent controls are:

| Control | Range and default | Meaning |
| --- | --- | --- |
| DAgger rounds | 1–10; default 3 | Repeat the complete collect-label-retrain cycle. |
| Episodes per round | Multiples of the family count N up to 256 (255 for three families); default 96 (32 per family) | Fly the current BC model this many times, equally across its saved scenario families, before retraining. |
| Maximum epochs per round | 1–500; default 100 | Maximum passes over the aggregated training data in each round; early stopping may finish sooner. Separate from Step 3 epochs. |

For example, the default 3 rounds × 96 flights means 96 flights (32 per family), retraining, then twice more
96 flights with the updated model and another retraining. These are sampling flights, not the final assessment.
Each round flies
that BC model, asks the original teacher for labels on those same states, adds the samples to training,
and trains the next model. The teacher does not take over control. Safety termination stays active;
valid samples before termination are retained even from failed flights. Human manual flights are excluded.
The original validation/test seeds stay frozen and are not added to training. Intermediate models remain
in `dagger/round_XX/round_model/`; the final round is exported separately to `bc/model/`. Training completion
is not a flight qualification: Stage 5 must still pass. The original model is kept for comparison.

**Step 5: assess flight.** Assessment episodes defaults to 48 with all three families (16 per family) and means
the case count **per policy, per assessment batch**. Counts increase by the family count N, from N up to 256
(255 for three families); fewer families keep 16 cases per family by default. Each candidate
flies a paired Teacher/BC development batch. A candidate qualifies when its Total inspection (Inspection
capability) passed; the other capabilities never block it. Among qualified candidates the winner has the most
passed capabilities, then the best matched flight-time ratios, then the lower validation error; it is then
tested on separate final cases, where the same Total inspection rule decides the final qualification. Both
policies use the same teacher study budget, even if collection extended some episodes. Models without AutoML
search metadata skip candidate selection and go directly to final assessment. A complete AutoML bundle still
compares its saved shortlist, even when loaded independently; incomplete search metadata is rejected rather than
silently skipped.
After DAgger, the original BC model still flies those final cases and its records are saved (the running job's
monitor counts its cases), but the results show Teacher and refined BC only; finishing refinement alone does not
mean that flight improved.

**Capabilities.** The final assessment also records the model's capabilities (`capabilities` in
`training_report.json` and `comparison.json`): Inspection, Hover, Abort / Return and Viewpoints. A capability
passes when BC is feasible on that family's cases alone and every BC case of the family passes its requests (a
request replaced by a planned interrupt counts as passed); Hover and Abort / Return share the Hover / Abort
cases, and a family that was not flown is not checked. A model saved before these records counts as Inspection
passed when its final assessment qualified. Only Inspection decides qualification (the model's `qualified`
validation status); Hover, Abort / Return, Viewpoints and the two region checks are labels. The final result
shows them as tags, with the two region checks: Passed, Not passed or Not checked. Step 6 and the CLI show them
as each BC control's verification status; they never lock a command.

**Region checks.** **Region checks on CPU physics**, under the Step 5 result, checks a published model (under
`bc/model/`) on the real component planner. **Check regions** (`region_static`) and **Check region commands**
(`region_dynamic`) each start a separate task that flies ordinary Live configurations on CPU physics, 16,000
steps per flight at seeds 50 and 51 (shifted together until neither the model nor its teacher used them): the
teacher first, BC only where its teacher passed. Check regions starts Segment NBV on each of the eight
component regions (16 cases); a case passes when the flight completes with no safety event, the Common and
Regional gate sections pass and its one task visits only that region. Check region commands flies four flows
on Mirror (Total → Mirror; Hover → Continue; Abort → Return; completion Hover → Solar Array), 8 cases; every
command must be accepted and every task must pass with a settled completion Hover. Either check runs on any
published JWST or Solar model. Its receipt records the model's capability states when the check began
(`capabilities_at_check`) and which of the capabilities the check builds on had not passed then
(`prerequisites_not_passed`; Check regions builds on Viewpoint goals, Check region commands also on Hover,
Abort / Return and the region check); this background never changes the judgement. A check passes only when
every case passes, so a teacher failure also leaves it not passed. The tables list each region or flow by
Teacher/BC and seed: Pass with coverage, Fail with the failed checks, or Not flown · teacher failed. The
receipt is `validate/region_static_check.json` or `validate/region_dynamic_check.json` in the check task, each
flight is under `validate/<teacher|bc>/<case>/`, and the model's `model_info.json` records the result under
`validations`. A region check never changes the Stage 5 result.

The Dashboard updates these number fields and sliders together. Their bounds come from the server (the same
limits the CLI checks); the three episode counts follow their family plan and are disabled while no plan is
available (no family selected, or its source cannot be read). Standalone stages use the selected
saved artifact's scenarios. **Run remaining steps** shows the effective entering source and allocations
before launch, including results that preceding stages will create. Changing unrelated Step 1 selections
does not change an independently selected historical model. Existing saved results are not rewritten.

| Main result | Interpretation |
| --- | --- |
| Safety violations | All five violation counts and collision steps must be zero, with no latched `safety_failed` state. |
| Coverage (qualification) | Minimum episode qualification coverage must exceed the recorded threshold. |
| Standoff MAE | Worst episode mean absolute distance error must meet the recorded limit. |
| Pointing error (95th percentile) | Worst episode P95 must meet the degree limit; this is not a confidence interval. |
| Hover / Continue; Abort / Return | Pass / Fail / N/A for the complete requested cycles; shown only when the assessment scheduled them. |
| Viewpoint goals | Pass / Fail / N/A: every planned goal reached or replaced as planned; shown only when scheduled. |
| User-interrupted requests | Requests replaced by a planned interrupt; counted separately, not a failure. |
| Translation impulse | Sum of resultant applied force magnitude × step duration, in N·s. |

Use the saved criteria in each result; missing historical measurements display Not recorded.
Translation impulse is an impulse measure, not energy or fuel mass. Above the table, a seed selector drives
the per-seed charts (one button per paired seed up to 24; above that one list grouped by family, which marks the
seeds where BC did not qualify): recorded unique coverage for the other paired seeds of the selected seed's family
(thin) with the selected seed bold, the 95 % target and each policy's qualification time; the selected seed's
cumulative recorded translation effort; and
BC − teacher differences of standoff, speed and pointing. For a viewpoint case two more charts show the arc to
the goal and the viewpoint attitude error; letters on the charts of Hover / Abort and viewpoint cases mark the
recorded events (H Hover settled, C inspection resumed, A retreat completed, R Return completed, V goal
completed, V! goal timeout, V→ / H→ request replaced, × failure). Older results without recorded flight
directories fall back to the stored first-episode curves.

**Step 6: live flight.** **Watch seed live** opens Step 6 with the assessed model, the selected seed and the
case budget. Choose BC or its teacher (the Scripted controller with the teacher's exported parameters), a
paired or custom seed and the steps, then **Start live flight**; scheduled maneuvers and viewpoint goals are not
replayed. The shared WebRTC viewer and Pause/Stop
controls apply. Six charts stay on the page and fill from the flight's recorded telemetry, with or without the
video:
- **Total coverage**, with a **Total / 8 regions** switch. The 8 regions view shows each component's cumulative
  coverage while **Record 8-region coverage** is on. The box is on by default for a model whose scene has the
  component regions (JWST or Solar); it can be turned off before takeoff or toggled during a legal automatic
  Inspect/Hover. A flight that records none keeps the view locked.
- **Regional inspection**: the latest regional inspection, each selected region from 0 % on a clock that starts
  with that inspection, against the 95 % target. A region's line begins when its turn comes; its completion is
  marked and the legend gives each region's state. A new Start draws a new inspection; Switch to Total NBV
  leaves the last one on screen.
- **Standoff error**, **camera pointing error**, **cumulative translation effort**, and **relative speed** with
  the flight's speed limit as a dashed line.

Recording the eight-region coverage only measures. In a flight without a regional inspection the BC model's
inputs and actions are the same with or without it. During a regional inspection, the measurement timing
depends on it.

**Component inspection** sets Inspection to Total NBV or **Regional inspection** with the eight region boxes. A
regional start inspects the selected regions from takeoff, each from 0 % to the checked 95 % and ending with a
Hover, and starts with 8-region recording on; the reference tiles then show the model's passed region-check
flights for those regions. During a flight, **Start regional inspection** and **Switch to Total NBV** change the
task in automatic Inspect or Hover, and the status line shows the worker's answer. Teacher and BC model alike
receive these commands wherever the flight phase and the model's scene allow (Segment NBV only in JWST and
Solar), on the Dashboard, the CLI and the Isaac panel. For a BC model the note under the controls lists each
command's verification status, Passed, Not passed or Not checked, combined from these capabilities (Passed when
all passed, Not passed when one failed):

| BC command | Status combines |
| --- | --- |
| Hover | Hover |
| Abort / Return | Abort / Return |
| Component inspection (regional start) | Viewpoint goals and Region check |
| Component inspection in flight (component task or 8-region recording toggle) | Viewpoint goals, Region check and Region command check |

The status is information only: it never disables a command and the flight carries no extra mark. The CLI
prints the same states under `maneuver_support` in the flight status (`--playback`, `--status`). A timed
close-up is never offered to BC.
One live session runs at a time: close it before switching between teacher
and BC or to another model. A live flight uses single-environment CPU physics, so its numbers are close to,
but not the same as, the Stage 5 assessment; it does not replace the reproducible assessment.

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
and epochs, paired assessment cases, or region-check flights. A paired case counts only after both Teacher and BC finish it.
Parallel work shows an active count with expandable Details, whose list of active flights scrolls in a
fixed-height box. Job elapsed includes preparation and queue time. View log includes the coordinator and
current stage worker, so dependency errors are visible. Result tables longer than 12 rows (the candidate
rankings, and Step 1's time and impulse comparisons, whose rows name the seed) show 12 rows, the latest ones
for a ranking, and a **Show all N rows** link.

<a id="0-unified-powershell--workstation-cli"></a>
## 2. Unified CLI

### 2.1 Start using the CLI

Run this setup once in a new **PowerShell** window. These paths are for this computer and your
personal workstation checkout. Dashboard startup is not needed.

```powershell
Set-Location F:/Harvard/Capstone/jwst_code
$python = "E:/anaconda/envs/harvard/python.exe"
$ws = "hzhang@jwst-ws"
$project = "/home/hzhang/jwst_inspect/autonomous/src/jwst_code"
```

Then run one flight or learning command below in this window. Repeat this CLI setup in a new window.
The local CLI forwards the request over SSH and manages its own Slurm jobs; it does not upload files.

Inspect help and a configuration **locally**, without submitting or creating results:

```powershell
& $python -m launchers.run_cli --local --help
& $python -m launchers.run_cli --local --controller scripted --mode headless --dry-run
```

`--local` disables SSH forwarding; on Windows use it for help/configuration checks, not native GPU flights.
On Windows, without `--local`, a dry-run resolves on the workstation. On the workstation, activate its existing project
environment and enter the package directory; use `python -m launchers.run_cli --local ...` with the same
options. This is the same CLI entry, and GPU allocation checks still apply.

### 2.2 Scripted: Headless or WebRTC

**Headless with the shared defaults.**

```powershell
& $python -m launchers.run_cli --host $ws --project $project --controller scripted --mode headless
```

**Headless with explicit flight settings.**

```powershell
& $python -m launchers.run_cli --host $ws --project $project --controller scripted --mode headless --max-steps 8000 --available-thrust 8 --available-torque 4
```

**Live WebRTC with a manual 120-minute limit.**

```powershell
& $python -m launchers.run_cli --host $ws --project $project --controller scripted --mode webrtc --gpu-slices 4 --gpu-time-limit 120 --wait
```

The CLI uses the same automatic [GPU preparation](#gpu-plan-for-batch-submissions) as Dashboard.
`--gpu-plan` is an optional expert override for an already measured, matching plan.
Select scenes with `--scene jwst`, `jwst_eval`, `roman`, `solar` or `simple` (`jwst_eval` is JWST v3 read in place under Group 1's evaluation lighting, for R2P evaluation; [Group 1 interface](interface/group1/README.md)).
`--wait` prints status and available connection details. WebRTC needs a compatible client using the
reported host/signalling/media ports; the CLI does not open a browser or create an SSH tunnel. You can
also view the run in a Dashboard using the same results root.

<a id="parameter-optimization-and-bc"></a>
### 2.3 BC: five stages or saved-model playback

**Run the pipeline with Dashboard defaults (AutoML and DAgger on).**

```powershell
& $python -m launchers.run_cli --host $ws --project $project --controller bc --stage all
```

**Use Roman.** Select **Roman** under Run scene in the Dashboard, or run this command in the configured PowerShell window:

```powershell
& $python -m launchers.run_cli --host $ws --project $project --controller bc --stage all --scene roman
```

For a Scripted Roman flight, replace `--controller bc --stage all` with
`--controller scripted --mode headless` (or `--mode webrtc`). This requires the updated code on the
workstation too. Later standalone BC stages inherit the scene from the selected teacher/dataset/model;
select Roman artifacts for Roman. Existing JWST models are not qualified Roman models. A scene without an
exported [viewpoint table](#viewpoint-table) (only JWST has one) trains Inspection and Hover / Abort only.

**Optimize the teacher.**

```powershell
& $python -m launchers.run_cli --host $ws --project $project --stage optimize --trials 20 --steps 12000 --search-batch-size 2
```

**Collect demonstrations from an existing qualified teacher.**

```powershell
& $python -m launchers.run_cli --host $ws --project $project --stage collect --teacher "/path/to/teacher" --episodes 48
```

**Train from an existing dataset.**

```powershell
& $python -m launchers.run_cli --host $ws --project $project --stage train --dataset "/path/to/dataset" --training-trials 12 --epochs 100
```

**Optional training and DAgger switches.** Add these to the same CLI command above:

```powershell
# Keep AutoML, and include one DAgger round before final validation.
& $python -m launchers.run_cli --host $ws --project $project --stage all --dagger --dagger-rounds 1 --dagger-episodes 6 --dagger-epochs 100
# Train one configuration from a saved dataset; no training search.
& $python -m launchers.run_cli --host $ws --project $project --stage train --dataset "/path/to/dataset" --no-training-automl
# Refine a saved model independently. --stage dagger explicitly runs this step.
& $python -m launchers.run_cli --host $ws --project $project --stage dagger --model "/path/to/model" --dagger-rounds 1 --dagger-episodes 6 --dagger-epochs 100
```

**Assess an existing model against its teacher.**

```powershell
& $python -m launchers.run_cli --host $ws --project $project --stage validate --model "/path/to/model" --validation-episodes 12
```

**Check a published model on the component planner** (CPU physics; see [Step 5](#bc-dashboard-workbench)).

```powershell
& $python -m launchers.run_cli --host $ws --project $project --region-check "/path/to/model"
& $python -m launchers.run_cli --host $ws --project $project --region-dynamic-check "/path/to/model"
```

`--region-check` flies the eight regions (`region_static`); `--region-dynamic-check` flies the four command flows
(`region_dynamic`). Neither needs a passed capability; the receipt records the model's capability states and the
prerequisites that had not passed. One check per command, on a model published under `bc/model/`. `--dry-run`
prints the effective configuration of the first component check flight.

**Start at collection and run the remaining stages.**

```powershell
& $python -m launchers.run_cli --host $ws --project $project --stage collect --teacher "/path/to/teacher" --episodes 48 --run-remaining
```

**Fly a saved model; omit --stage for playback.**

```powershell
& $python -m launchers.run_cli --host $ws --project $project --controller bc --model "/path/to/model" --mode headless
```

```powershell
& $python -m launchers.run_cli --host $ws --project $project --controller bc --model "/path/to/model" --mode webrtc --wait
```

All artifact paths above are **workstation directories**, not laptop paths. Use the artifact paths printed
by the preceding task, especially the final selected model after validation. Omitting `--teacher`, `--dataset`
or `--model` uses the newest saved one of that kind, in the Dashboard's **Use latest** order: the CLI prints
`Using the newest saved KIND: PATH` to stderr, records it under `latest_inputs` in the preview JSON and stops
when none is saved. `--stage all` starts at
optimize; `--run-remaining` starts at the selected stage. Later stages inherit teacher/model conditions.
BC playback restores and verifies the trained dynamics/planning contract; changing arbitrary flight
parameters does not retrain a model.

**A note on every job (operator setting, 2026-11-03).** `JWST_JOB_NOTE`, when set in the shell that runs the CLI or the
qualification tool, is stored verbatim in each submitted job's `Extra` field (`scontrol show job <id>` shows it), for
whoever reads a job's record before acting on it: an administrator, another member, an agent. Our text names the
account's notice file and asks for a suspension rather than a requeue. Unset, nothing is added.

**The QOS of every job, and the qualification tool's lanes (operator settings, 2026-11-04).** `JWST_JOB_QOS`, when set
in the shell that runs the CLI or the qualification tool, is the QOS every submitted job runs under (`--qos`); on this box
`interactive` is weighted above `normal` in the queue. The CLI strips `SBATCH_*` from the environment it hands the
scheduler, so the shell's own `SBATCH_QOS` cannot do this. `JWST_QUALIFY_BATCH_PARTITION` and `JWST_QUALIFY_TESTS_PARTITION`
move the qualification tool's gate flights (default `batch`) and its tests job and CPU steps (default `cpu`) to another
lane; the lead's runs since 2026-11-02 set both to `interactive` (an interactive job of any account requeues `batch`
flights, administrator-QOS jobs requeue `cpu` jobs, and the site plugin routes a CPU-only interactive job to `session`,
which nothing preempts), which until this setting took a hand-edited checkout of the tool. Unset, the defaults apply.

**Which Slurm lane the pipeline's jobs use (operator setting, 2026-10-28).** By default the pipeline's
coordinator (`jwst-gpu-prepare`) runs on `cpu` and each GPU stage job on `batch` with a measured plan. Three
environment variables in the shell that runs `run_cli` (the CLI passes its environment to the jobs it submits)
move them: `JWST_BC_COORDINATOR_PARTITION` (the coordinator's lane; a lane named in
`JWST_CPU_ONLY_PARTITIONS` accepts a zero-slice job), `JWST_BC_STAGE_PARTITION` (the stage jobs' lane) and
`JWST_BC_STAGE_MAX_MINUTES` (a cap on each stage job's wall when the lane is not `batch`; a stage that needs
longer times out with its receipts and checkpoints kept and continues on the next `--resume-learning`).
Unset, nothing changes. The site's policy on what each lane is for applies to the operator who sets them.

**A requeued coordinator continues (2026-11-03).** Slurm can requeue the coordinator itself (a preemption of its
lane, an administrator's requeue). The restarted coordinator runs the same request in the same folder, finds the
stage folder of its earlier attempt and continues there: a stage job that is still running or has completed is
re-attached to, not duplicated; a stage job that ended without success is submitted again as an explicit resume of
the stage's committed checkpoints, and the earlier attempt's job records stay beside the new ones as
`production_job_<id>.json` and `measurement_job_<id>.json`. Before this the restarted coordinator died on its own
stage folder (`FileExistsError`) and the pipeline needed a human `--resume-learning`.

**Whole-card stages on the admin card (operator setting, 2026-10-30).** Since 2026-10-29 the workstation's second
card is open to every member for a job that takes all of its 32 slices for more than 24 hours on `batch` or `long`,
with an explicit time and a measured plan naming the pool (policy section 25). `JWST_BC_ADMIN_STAGES` (a comma list,
e.g. `dagger`) sends those stages there as one job each: partition `JWST_BC_ADMIN_PARTITION` (default `long`), pool
`JWST_BC_ADMIN_POOL` (default `admin`), `JWST_BC_ADMIN_SLICES` (default 32), the time from the plan's expected wall,
no `JWST_BC_STAGE_MAX_MINUTES` cap. The measurement still runs on the shared card with the task's own slices; the plan
is sized for the pool and the site checker verifies it against the account's published grant
(`/data/shared/docs/slurm-policy.json`, `grants`). Stages not named keep their lane. Since 2026-10-31 the site refuses
an admin-card job whose plan is under 24 hours, lacks `expected_wall_s` over 24 hours, or whose workers' summed measured
GPU use is under 70 percent while their VRAM fits in 12 shared slices, so name only a stage that needs the whole card for
more than a day.

| CLI option | Meaning / default |
| --- | --- |
| `--trials` | Teacher configurations, 1–500; default 200. |
| `--search-batch-size` | Stage 1 parameter proposals per batch, 1–8; default 8. All new BC tasks already use GPU case batching. |
| `--cpu-compatibility MODEL_DIRECTORY` | Run a separate CPU physics comparison of one frozen model. Does not retrain or replace its GPU result. |
| `--region-check MODEL_DIRECTORY` | Fly the eight component regions on CPU physics (`region_static`). |
| `--region-dynamic-check MODEL_DIRECTORY` | Fly the four in-flight command flows (`region_dynamic`) on CPU physics. |
| `--batch-environments` | Physical GPU environment capacity, 1–256; default 32, subject to measurement. |
| `--training-data-device auto\|cpu\|cuda` | Training data placement; auto uses available awarded GPU memory or bounded transfers. |
| `--checkpoint-every` | Commit every N complete epochs, 1–100; default 1. A partial epoch is replayed. |
| `--continue-from` | Start Train with an existing dataset and compatible parent weights; reset optimizer and RNG. Requires AutoML off; parent architecture, mission contract and hash are checked. |
| `--check-recovery RUN_ID` | Verify saved progress and report the recoverable stage, cases and training epoch without submitting a job. |
| `--resume-learning RUN_ID` | Resume one stopped managed workflow using its saved settings and verified checkpoints, including AutoML. |
| `--steps` | Teacher search base step budget, 1,000–24,000; default 12,000, plus actual maneuver steps. |
| `--scenarios nominal maneuvers viewpoint` | Selected teacher case families; default: those the scene can fly (all three on JWST). |
| `--episodes` | Collection total in steps of the family weight sum (Viewpoints count twice), at least 3 seed episodes and at most 256; default 192 = 48 nominal / 48 maneuvers / 96 viewpoint. For ordinary flights this means flight episodes. |
| `--training-trials` | Network configurations, 1–100; default 24. |
| `--shortlist` | Candidates for flight selection, 1–10; default 3, no more than training trials. |
| `--epochs` | Step 3 maximum epochs per candidate, 1–500; default 100. |
| `--dagger-rounds` | Collect-label-retrain cycles, 1–10; default 3. |
| `--dagger-episodes` | BC sampling flights before each round's retraining: multiples of the family count N up to 256; default 96 (32 per family). |
| `--dagger-epochs` | Independent maximum training epochs per DAgger round, 1–500; default 100. |
| `--validation-episodes` | Cases per policy per assessment batch: multiples of N up to 256; default 48 (16 per family). Stage 1 teacher validation uses the same count. |
| `--teacher`, `--dataset`, `--model` | Saved input artifact directories. Omitted: the newest saved one of the kind the stage starts from, as the Dashboard's **Use latest** picks it (printed to stderr). |

Omit episode-count flags to use defaults derived from the actual selected scenarios or saved artifact.
The defaults belong to all three families (192 / 96 / 48) and keep their count per family weight unit for
fewer: Inspection plus Hover / Abort gives 96 collection flights, 64 DAgger flights per round and 32 assessment
cases per policy/batch. CLI prints the
actual families, totals, per-family allocation and permitted increment before submission. `--dry-run`
prints that plan without launching a job; hints go to stderr and the result stays JSON on stdout.
Explicit counts off the increment are rejected with an example of valid values and the reason for the
increment; every count must also lie within 1–256, even for a stage the request does not run. Authored/resumed
studies retain
their frozen historical case list and report its actual allocation rather than rewriting it.

The [BC workbench explanation](#bc-dashboard-workbench) describes the same case generation, selection,
collection and training logic. Using CLI does not create a second BC implementation.

<a id="viewpoint-table"></a>
**Viewpoint table.** GPU batches fly viewpoint goals from `interface/group1/viewpoint_table_jwst.json`, the real
component planner's candidate views exported as data (301 views for JWST). Every viewpoint case names the
table's `table_sha256`, and the batch verifies the table against the loaded scene (camera mount, standoff,
target triangles, runtime asset snapshot) before it flies. As the module docstring states, "Building needs
pxr and the pinned runtime assets (a workstation CPU job, no Kit or GPU); reading and verifying need
neither." Regenerate it when the runtime asset snapshot, the scene or the component planner changes, inside a
CPU Slurm job with the Isaac Lab Python, from the package directory on the workstation:

```bash
sbatch --wait -p cpu -c 4 --mem=8G -t 00:40:00 --wrap "source /data/shared/env/IsaacLab/env_isaaclab/bin/activate && python -B -m interface.group1.viewpoint_table --scene-mode jwst"
```

It writes the repository file (`--output PATH` writes elsewhere); `--check` rebuilds and compares without
writing and exits 1 on a difference. A new table changes the BC source identity, so running BC tasks cannot
resume across it, and cases planned with the old table are refused: optimize a new teacher.

### 2.4 Inspect, control and stop tasks

Each submission prints its managed task ID, Slurm job ID and paths. Choose one operation below
and replace the **managed task ID**,
and use the same `--output` root if you changed it when submitting:

**Read flight status.**

```powershell
& $python -m launchers.run_cli --host $ws --project $project --status "FLIGHT_RUN_ID"
```

**Read BC task status.**

```powershell
& $python -m launchers.run_cli --host $ws --project $project --task-type learning --status "LEARNING_RUN_ID"
```

**Request Hover during Inspection.**

```powershell
& $python -m launchers.run_cli --host $ws --project $project --command hover --run-id "FLIGHT_RUN_ID"
```

**Continue inspection from Hover.**

```powershell
& $python -m launchers.run_cli --host $ws --project $project --command continue_inspection --run-id "FLIGHT_RUN_ID"
```

**Request Abort during Inspection or Hover.**

```powershell
& $python -m launchers.run_cli --host $ws --project $project --command abort --run-id "FLIGHT_RUN_ID"
```

**Return after retreat completes.**

```powershell
& $python -m launchers.run_cli --host $ws --project $project --command return_to_inspect --run-id "FLIGHT_RUN_ID"
```

**Close a flight session and release its GPU.**

```powershell
& $python -m launchers.run_cli --host $ws --project $project --cancel "FLIGHT_RUN_ID"
```

**Cancel a BC task.**

```powershell
& $python -m launchers.run_cli --host $ws --project $project --task-type learning --cancel "LEARNING_RUN_ID"
```

`--command` accepts `pause`, `resume`, `stop`, `start` and `close_session`. With a live session,
`--command stop --run-id "FLIGHT_RUN_ID"` saves the flight and keeps Isaac open;
`--command start --run-id "FLIGHT_RUN_ID"` starts a fresh flight using the last settings.
Use `--command-arg config=JSON` with Start to supply a complete validated run configuration.
Inspect `session.current_run_id` in `--status` after restarting; use that new ID for subsequent flight commands.
`--cancel` closes/releases the entire flight session. The same phase rules apply in Dashboard and CLI.
After a new Slurm submission, **Ctrl+C** during `--wait` stops watching, not the job. Use `--cancel` to
stop it. When reusing an existing allocation, the worker runs in the foreground: Ctrl+C interrupts the
worker, but the CLI does not cancel the borrowed parent allocation. Inspect status before resubmitting
after an interruption or an uncertain submission response.

#### Saved history, results and model playback

The CLI reads the same saved tasks, telemetry, photo records and learning artifacts as the Dashboard.
Use the same account and `--output` root as the task. For example, list saved flights:

```powershell
& $python -m launchers.run_cli --host $ws --project $project --list
```

To read the numerical records that feed Dashboard charts:

```powershell
& $python -m launchers.run_cli --host $ws --project $project --telemetry "FLIGHT_RUN_ID" --cursor 0
```

Replace the final operation in either command with one of these argument groups:

| Dashboard operation | CLI arguments |
| --- | --- |
| Available runtime and GPU capabilities | `--capabilities` |
| Saved flights | `--list` |
| BC history, teachers, datasets and models | `--task-type learning --list` |
| Import a saved BC artifact | `--import-artifact teacher /absolute/teacher/directory` (also `dataset` or `model`) |
| Learning worker log | `--learning-log LEARNING_RUN_ID` |
| Live flight (Step 6) | `--playback /absolute/model/directory` (optional `--playback-policy teacher`, `--seed N`, `--max-steps N`, `--u2-handoff`, `--no-region-history` (8-region recording is on by default in JWST/Solar), `--inspection-mode segment_total_nbv --segment-regions mirror bus`, `--wait` and `--keep-session`) |
| Stage 5 per-seed traces | `--task-type learning --validation-traces LEARNING_RUN_ID` (optional `--validation-batch INDEX` for a development candidate) |
| Flight chart/telemetry records | `--telemetry FLIGHT_RUN_ID --cursor 0` (optional `--episode N`) |
| Retained photo archive | `--archives FLIGHT_RUN_ID` |
| Current matching RT/PT photo pair | `--images FLIGHT_RUN_ID` |
| Saved numerical file or worker log | `--artifact FLIGHT_RUN_ID --result-file telemetry.csv` |

Playback submits the same one-episode Live flight as the Dashboard, with capture disabled: the BC model, or with
`--playback-policy teacher` the model's teacher, on the saved seed unless `--seed` is given and with the Stage 5
case budget unless `--max-steps` is given. Eight-region coverage is recorded by default for either policy where the
model's scene has the component regions, as the Dashboard box is; `--no-region-history` turns it off, and
`--command region_history --command-arg enabled=true|false` toggles it in flight. `--inspection-mode segment_total_nbv --segment-regions mirror bus` starts a regional
inspection at the checked 95 % with region history on, for the teacher or the BC model in a JWST or Solar
scene; `--segment-coverage-target` is not accepted. A BC flight's status lists the model's verification states
under `maneuver_support`; they lock no command. With `--wait` the session is closed when the flight ends, as for
a streamed flight, unless `--keep-session` is given.
Queries and imports do not launch a flight. For multi-scene historical results, add `--result-scene SCENE`
to telemetry or artifact requests; it can be omitted when the selected task has one scene.
Artifact names include `telemetry.csv`, `telemetry.jsonl`, `episodes.csv`, `gate.json`, `manifest.json`,
`inspection_tasks.json`, `surface_samples.json`, `surface_samples.npz`, `propellant_ledger.csv`, `solar_dynamics.csv` and `worker.log`.
The saved run reports `available_artifacts`; optional files appear only when that run produced them.

Image and artifact queries return verified server paths by default. Add `--include-data` to include
file bytes as base64 in the JSON response over SSH: `data_base64` for an artifact, or
`images.realtime_rgb.data_base64` / `images.pathtraced_rgb.data_base64` for a photo pair.
Inline exports have a 32 MiB limit; larger files can be copied separately from the returned path.
This reads existing results without changing their directories. `--dry-run` validates the requested
operation without reading task data, importing artifacts, creating output directories or submitting work.


#### Manual flight and lighting in Isaac

For an ordinary Scripted WebRTC/GUI flight, use the **Flight controls** window inside Isaac or the
Dashboard's matching left-side groups. Click **Manual takeover**, then click a translation direction
to keep moving at the selected speed; **Brake** stops translation. Hold a rotation arrow to turn and release
it to stop turning. **Up** moves closer to the target and **Down** moves farther away. Forward/Back and
Left/Right move along the target's tangent plane, holding the current distance. Their reference is fixed at
takeover; turning the camera does not rotate these movement directions. **Resume automatic** first brakes
and converges on the outer observation orbit at the selected Abort speed, then returns to inspection. The
spacecraft moves physically through that sequence; it is not reset or teleported. Losing focus, hiding the
panel or losing the input heartbeat clears movement. A two-second lease bounds stale requests. The rate sliders
change requested speed, not the spacecraft's velocity instantly. **Look at target** points the real inspection
camera by rotating Inspector. Hover/Continue and Abort/Return retain their existing flight meanings.
Takeover is allowed during Approach, Hold and Inspection, not during an automated maneuver or a BC batch.
During recovery, direction and takeover controls are unavailable; Pause and Stop still work. Recovery uses
the automatic step allowance. Increase that allowance before a long flight if the return sequence needs it.

While under manual control, crossing the keep-out boundary is recorded but does not force an automatic
takeover or reset. Resume automatic starts recovery only when you request it. Earlier violations remain in
CSV and the safety result stays failed even after a successful return. Actual physical contact is recorded
separately when the native contact monitor is available; keep-out entry alone is not labelled a collision.
Exceeding the maximum range, an invalid physical state or failed/timed-out recovery still stops the run
and preserves its records. A deeply intersecting or damaged physical state is not guaranteed to recover.

Inspector lights and Scene fill have an On/Off button and brightness multiplier. **Restore default lighting**
restores startup appearance. Scene fill controls the six JWST inspection fills together; Sun/stars are retained.
An unavailable lamp/fill control is disabled. Headless can receive the same commands, without rendering a panel.

From PowerShell, address an already running Scripted flight; these commands do not submit another Slurm job:

```powershell
$run = "YOUR_FLIGHT_RUN_ID"
& $python -m launchers.run_cli --host $ws --project $project --run-id $run --command manual
```

In the same terminal, after `operator_status.json` reports `active: true`, these are separate examples.
Run one at a time; do not paste all of them as a movement sequence:

```powershell
# Set the rates. Braking/turning remains subject to actual force and torque limits.
& $python -m launchers.run_cli --host $ws --project $project --run-id $run --command manual_speed --command-arg speed_mps=0.1 --command-arg turn_degps=2
# Forward for up to 0.5 wall-clock seconds, then brake. Run again for another short command.
& $python -m launchers.run_cli --host $ws --project $project --run-id $run --command manual_input --command-arg move=1,0,0 --command-arg duration_s=0.5
# Point the actual camera at the target.
& $python -m launchers.run_cli --host $ws --project $project --run-id $run --command look_at_target
# Change Inspector lamp brightness; 0 = off, 1 = pinned startup brightness.
& $python -m launchers.run_cli --host $ws --project $project --run-id $run --command lighting --command-arg lamp_brightness=1
# Recover to the outer orbit, then return to Scripted inspection without resetting the flight.
& $python -m launchers.run_cli --host $ws --project $project --run-id $run --command automatic
```

`--command-arg` accepts one numeric `KEY=VALUE` per flag; use comma-separated components for `move` and `turn`.
`--command-params` also accepts a JSON object for programmatic callers. Do not supply the same field twice.
`move` is `[tangent forward, tangent right, toward target]`; negative components reverse those directions.
`turn` is `[pitch up, yaw left, roll right]`, relative to the current inspection camera. Every component is
in [-1, 1]. CLI input expires after `duration_s` (default 0.4,
maximum 2 seconds); resending renews it. Other commands are `brake`, `turn_stop`, `reset_lighting`.
`lighting` also accepts `fill_brightness` (0–2); `lamp_brightness` permits 0–4. Lights without a usable
startup brightness are reported unavailable. Manual input sessions change after Brake/Pause/takeover, so
old motion requests cannot restart movement. A queued command may expire if the simulator stalls.

CLI and Dashboard both support all-fill and independent directional brightness. Each factor is relative
to that light's authored reference intensity, not its current value. New CLI and Dashboard flights
use the same directional preset (1x = 30000): **+X 1.75x, -X 1x, +Y 2x, -Y 1.75x, +Z 1.75x, -Z 2x**.
Reset restores each direction's preset; Inspector lamps keep their pinned startup setting.
Use any number of directional fields together:
`fill_positive_x_brightness`, `fill_negative_x_brightness`, `fill_positive_y_brightness`,
`fill_negative_y_brightness`, `fill_positive_z_brightness`, `fill_negative_z_brightness` (each 0–2).
Unspecified lights keep their current values. `fill_brightness` sets all six to the same factor;
if one command also contains directional fields, those override the common setting regardless of flag order.

```powershell
# Set all six to 1.75x; this replaces the directional mix until reset.
& $python -m launchers.run_cli --host $ws --project $project --run-id $run --command lighting --command-arg fill_brightness=1.75
# Adjust any subset; these two settings leave the other four unchanged.
& $python -m launchers.run_cli --host $ws --project $project --run-id $run --command lighting `
  --command-arg fill_positive_x_brightness=1.5 --command-arg fill_negative_z_brightness=0.5
```

Dashboard **Lighting** has an **All fill lights** slider and six sliders under **Individual fill lights**.
Each slider changes only its named setting. The all-fill slider shows `mixed` when directional factors
differ; its position is their mean until moved, when it sets all six. **Restore default lighting** resets
both fill and Inspector lamps. Lighting changes are per-run and do not make the hidden fill disks visible.

Dashboard and CLI now share the default output root. For a custom output root, pass its original `--output`. Locate the selected flight's existing `metrics/`
folder: `operator_status.json` shows actual mode, episode, phase and last command result;
`operator_events.jsonl` records accepted/rejected discrete actions. `run_cli --status` also includes the worker's
`operator` state in the selected child status. Requested does not mean applied.
Both numerical CSVs include cumulative `manual_steps` and `automatic_steps`; telemetry also records
`control_mode`, and `manual_assisted` stays true after takeover. Manual steps advance physics and simulation
time but do not consume the automatic flight budget. Automatic recovery does consume that budget. Pause
adds neither kind of step; Slurm wall-time continues. Telemetry also records `recovery_state`, `recovery_id`,
`recovery_event`, `recovery_failure`, `collision_detected`, `collision_monitor_available` and sticky
`safety_failed`. Blank collision evidence means unavailable, not a verified absence of contact.
The worker confirms native contact reporting at startup. If that initialization fails, collision
evidence stays unavailable; a zero counter in an older CPU run alone does not confirm contact detection worked.
Automated BC does not accept manual takeover or silently train on these assisted flights.

<a id="41-terminal-parameter-options"></a>
### 2.5 Shared flight parameters

Use these options with `run_cli` for either flight mode. Defaults, bounds and validation match Dashboard.
The table describes the current ideal Group 1 profile; other scenes use their own resolved limits.
BC uses the same registry and searches all 14 controls, including Inspection speed starting at 0.5 m/s.

| Control | CLI option | Group 1 bounds / increment |
| --- | --- | --- |
| Distance recovery | `--distance-recovery` | 0.10–0.70 s⁻¹ / 0.01 |
| Speed response | `--speed-response` | 0.30–1.50 s⁻¹ / 0.05 |
| Camera alignment | `--camera-alignment` | 0.30–2.50 s⁻² / 0.05; default 1.50 |
| Turn braking | `--turn-braking` | 0.60–2.40 s⁻¹ / 0.05 |
| Approach speed | `--approach-speed` | 0.10–selected Speed limit / 0.10; default 0.60 m/s |
| Inspection speed | `--inspection-speed` | 0.40–selected Speed limit / 0.10; default 0.50 m/s |
| Abort speed | `--abort-speed` | 0.10–selected Speed limit / 0.10; default 0.80 m/s |
| Available thrust | `--available-thrust` | 3.00–12.00 N / 0.05; default 8.00 |
| Available torque | `--available-torque` | 1.50–8.00 N·m / 0.05; default 6.00 |
| Speed limit | `--speed-limit` | 0.40–0.80 m/s / 0.01; default 0.80 |
| Angular speed limit | `--angular-speed-limit` | 5.00–10.00 °/s / 0.01; default 10.00 |
| Coverage angle | `--coverage-angle` | 20–60° / 1 |
| Travel penalty | `--travel-penalty` | 0–0.10 / 0.005 |
| Waypoint tolerance | `--waypoint-tolerance` | 2–8° / 0.5 |

The native alternative `--angular-velocity-limit-radps` takes radians/second; choose one angular unit.
Long-form aliases are listed by `--help`. Braking distance and angle are derived from the selected
physical limits. Coverage angle is the spherical coverage/NBV half-angle, not camera optical field of view.
The 0.8 m/s safety default is unchanged. Dashboard and native Isaac clamp speed commands when this ceiling
is reduced; at a 0.55 m/s ceiling, the greatest Inspector command is 0.50 m/s. New CLI/API configs reject
an explicit command above the selected ceiling or off its grid, while omitted speed defaults fit the ceiling.
Simple retains its original 0.05–0.80 m/s speed range, 0.01 m/s grid and 1.50 camera-alignment upper bound.
BC searches the safety ceiling from 0.40 m/s to its frozen maximum; all three speed commands are sampled
within that ceiling. Inspection speed is optimized, with 0.50 m/s as its starting value.

| Other control | CLI options |
| --- | --- |
| Run | `--episodes`, `--max-steps`, `--seed`, `--display-speed` |
| Continuous inspection | `--continuous` or `--continuous 1` / `true` enables it; `--continuous 0` / `false` or `--no-continuous` disables it; new-run default on |
| Ordinary score weights | `--reward-coverage`, `--reward-standoff`, `--reward-effort`, `--reward-attitude-effort`, `--reward-safety`, `--reward-speed` |
| Maneuver score weights | `--reward-hover-failure`, `--reward-hover-success`, `--reward-hover-inspect-failure`, `--reward-hover-inspect-success`, and the corresponding `abort` / `abort-inspect` flags |
| Capture | `--capture` / `--no-capture`; `--capture-archive` / `--no-capture-archive` |
| Image delivery | `--group2-option A\|B\|both`; default A; automatic and manual photos share this setting; B/both includes GT for JWST/Solar |
| Passive U2 flight records | Default off; `--u2-handoff` enables and `--no-u2-handoff` disables; managed flight settings also accept `--set u2_handoff=true` / `false` |
| Stop on the coverage target | Default off; `--stop-on-coverage-target` ends the flight at the step the mission succeeds, `--no-stop-on-coverage-target` flies the full budget; also `--set stop_on_coverage_target=true` / `false` |
| Capture cadence / retention | `--group2-capture-every 100`; repeat `--keep-capture 100=5` for supported cadences 1, 10, 50, 100 |
| Factory / image settings | `--group2-factory-root`, `--group2-resolution WIDTH HEIGHT`, `--group2-pt-spp` |

Score settings affect reported reward, not the controller's flight decisions. Headless disables viewport
image capture while retaining numerical records. The active capture path uses physical ground truth;
capturing images does not make the flight perception-driven.

U2 delivery recording defaults off; ordinary flight CSVs and image-capture settings remain available.
Before starting, select **Export U2 handoff package** beside Dashboard's automatic-capture switch, or
use CLI `--u2-handoff`. BC learning accepts it only for the CPU compatibility check (`--cpu-compatibility`); its
training stages fly GPU batches and the region checks (`--region-check`, `--region-dynamic-check`) fly headless
check flights without U2, so both reject it.
U2 works independently of image capture, in both Headless and WebRTC, with A or both selected.
B-only plus enabled U2 is rejected; choose A/both or disable U2. Saved explicit `u2_handoff`
settings are retained; the visible switch or CLI flags can override them. When enabled, BC validation,
model-selection flights and DAgger sampling retain their context. Training epochs and internal Scripted
teacher flights produce no U2 package. Native `run_autonomous --u2-handoff --u2-handoff-root PATH`
chooses a separate destination; the default is `group2/optionA/u2_handoff/<controller>/<run-id>/`
under the selected output root. A destination path alone does not enable recording.

New native packages use schema v2: valid observations have `receipt_time_s = acquisition_time_s`, and
the manifest says `sensor_latency_modelled=false`. These are simulation times, not measured network
latency. Synthetic dropped-packet rows still have `obs_valid=0` and a blank receipt time; ordinary native
recording does not inject drops. Existing native v1 packages remain readable without rewriting them.

**Stop on the coverage target.** By default a flight flies its whole `--max-steps` budget even after it has met
the coverage target. `--stop-on-coverage-target` (run configuration `stop_on_coverage_target`, schema still v11)
ends it at the step its whole-target mission succeeds: unique coverage strictly above the 0.95 target, no safety
violation in the episode, every accepted abort completed, the inspector on station (INSPECT or HOLD) under
automatic control, and no Hover, Continue or Return request, component task (`inspection_task`, active until Total
inspection is resumed), scheduled abort or close-up still to come. A gate-style
abort at step 600 is therefore flown and completed first. That step's row records `termination_reason`
`mission_success`, `time_out` false and `episode_status` `completed`; `episodes.csv` records `steps` below the
budget, `task_success` true and, in the normal case, `time_to_coverage_target_s` equal to `duration_s`. Every
cumulative metric covers the flown steps only. The flight ends on station: no retreat or holding-orbit transfer is
flown (unlike the propellant reserve), and a success on the budget's last step still ends as `timeout`.
Segment NBV, a regional (non-whole) target and a scheduled close-up (`--close-up-at-step`) are refused with it,
because none of them ends in whole-target success. The Dashboard always flies with it off, even after loading a
saved configuration that has it on; `run_cli` accepts the flag and `--set`. BC learning (teacher studies, stage
flights and check flights) and PPO training refuse it: their episodes fly the full budget. With it off,
`telemetry.csv` and `episodes.csv` are byte-identical to before; `manifest.json` records the key under `mission`
and `config`. A PPO training run started before the key existed cannot be resumed after it, because resume compares
the whole recorded mission. Qualification flies it as `smoke-stop-on-target` (seed 50 on JWST), whose rows must
equal the same session's `jwst-050` up to the stop step (`qualify/README.md`).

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
& $python -m launchers.run_cli --host $ws --project $project --config "F:\path\flight.json" --mode headless --max-steps 8000 --dry-run
```

**Preview saved BC settings.**

```powershell
& $python -m launchers.run_cli --host $ws --project $project --stage all --config "F:\path\learning.json" --dry-run
```

A local JSON file is sent as data over SSH. Explicit CLI options override saved settings; omitted values
retain saved values or the shared defaults. `--set FIELD=JSON` applies validated flight-field edits last;
`--learning-set FIELD=JSON` applies BC settings edits, including authored parameter/training search spaces.
Unknown fields, invalid bounds/grids and nonfinite values are rejected, and so is a `patience`,
`collection_rounds` or `startup_trials` value other than the one the server fixes. Explicit saved `continuous=false`
is retained unless changed for a new flight/search. Collection and validation retain their frozen lineage.
New flight configs use `jwst-run-config-v11`; v7 files keep their exact stored values, including 0.45 m/s.
Omitted v7 Inspector fields use that version's 0.45 m/s inspection, 1.5/0.8 alignment/damping and 8 N/6 N·m
defaults. Historical independently configured commands remain readable with their original semantics.
Explicit CLI speed edits use current ranges/grids even on v7; lowering its safety ceiling clamps inherited
commands above it while preserving lower values such as 0.45. Loading does not rewrite saved files or model contracts.

The native launcher uses `--run-config`. Explicit `--episodes`, `--seed`, `--max-steps` and continuous
options override that JSON too; omitted options retain its values, and `--set` applies last. Both native
and managed CLI use the same continuous boolean parser. The two shell wrappers accept `CONTINUOUS=0|1`.
Omitted `EPISODES`, `SEED`, `MAX_STEPS` and `CONTINUOUS` stay omitted; native configuration supplies saved
values or shared defaults. This also applies when JSON is passed as a terminal `--run-config` argument.
Explicit terminal flags follow environment-derived flags and take precedence.

To author or resume a teacher study through the same CLI:

**Create settings on the workstation without submitting a flight.**

```powershell
& $python -m launchers.run_cli --host $ws --project $project --init-study "/data/scratch/YOUR_USER/teacher-study" --scene jwst --trials 20
```

**Review/edit settings.json, then execute it.**

```powershell
& $python -m launchers.run_cli --host $ws --project $project --stage optimize --study-settings "/data/scratch/YOUR_USER/teacher-study/settings.json"
```

**Resume the optimize artifact directory printed by the earlier job.**

```powershell
& $python -m launchers.run_cli --host $ws --project $project --stage optimize --resume-study "/path/to/learning/TASK_ID/optimize"
```

New teacher studies use `jwst-scripted-tuning-v10` and all 14 registered controls, and record the scene's
viewpoint table identity (`viewpoint_table`). Sampling uses the scene's
command grids and makes all three speed ranges conditional on the sampled safety ceiling. A range with
one legal grid value is represented honestly as that single value. Older study schemas require a new
study directory; they cannot resume as v10. Resume otherwise requires
identical frozen settings and source fingerprints. Ordinary Dashboard/CLI submissions
create new task directories; selecting an earlier dataset means reuse, not continuing its old training
job. To recover a stopped run, select it in Dashboard history, inspect **Saved progress**, then choose
**Resume saved run**. Selection verifies the checkpoint on the server; polling only reads lightweight metadata.
The display separates live/current epoch from the saved epoch. If the newest generation is damaged and an
older valid generation is available, it shows that actual recovery point. Incompatible or missing files
disable Resume with a reason. Historical runs and model records remain saved; clearing a form draft does
not delete them. AutoML tasks resume the same study/trials rather than starting a new search.

CLI inspection and recovery use the same checks:

```powershell
& $python -m launchers.run_cli --host $ws --project $project --check-recovery "RUN_ID"
```

Then submit the verified saved run:

```powershell
& $python -m launchers.run_cli --host $ws --project $project --resume-learning "RUN_ID"
```

Recovery retains completed stages, committed flight cases and the last complete saved training epoch.
Model, Adam, sampling/RNG, early stopping and best weights are restored together. Unfinished physical
cases restart from their original seed; no arbitrary intermediate PhysX state is restored. The latest
two valid checkpoint generations and the best generation are retained. Source, runtime, input and
scientific-setting mismatches are rejected. Historical runs created without recovery checkpoints need
a new run. Cancellation does not automatically resubmit. Recovery requires the original files to remain
available; it cannot recover data removed from scratch storage.

To change the training recipe, use a new single-model run with `--continue-from` and AutoML disabled.
This records the parent weights and starts a new optimizer/sampler; it is distinct from exact recovery.
The parent identity and normalization are recorded before epoch zero. If only the initial epoch file was
written before interruption, recovery can rebuild that same initialization; it cannot silently restart a
run whose committed history is missing. A committed continuation restores its saved state even if the original
parent files later move. Training statistics use the same CPU reduction for every data-placement mode and
are reused on recovery. The actual placement and numerical settings are recorded; automatic placement on
resume retains the saved choice rather than choosing a new numerical path from current free memory.
AutoML child workers also handle USR1/TERM cooperatively. A forced stop can still lose the current partial epoch.
Stage 5 reuses a teacher assessment only for an identical teacher and complete case plan within the same
development or final scope, including the physical backend. Final GPU assessment never becomes
candidate-selection feedback; a final failure remains a failure. Optional CPU compatibility reports have
their own task purpose and validation record. To run one:

```powershell
& $python -m launchers.run_cli --host $ws --project $project --cpu-compatibility "/path/to/model"
```

Stop requests save completed epochs and cases cooperatively. Wait until the old allocation has ended
before Resume; a hard kill can lose the partial epoch/case. Saved tasks keep their original backend and
scientific identity. A source mismatch requires the matching source version or a new task, not silent migration.

<a id="native-bounded-mission-gate"></a>
#### Native bounded mission gate

`run_cli` reserves `--abort-every`, `--abort-trigger-step`, `--gate-min-episodes` and `--require-green`
for the native launcher. Run this example from the shared package root **inside an existing GPU
Slurm allocation approved for this workload**, after satisfying the current required GPU-plan checks
described [below](#gpu-plan-for-batch-submissions). The command reuses that allocation; it does not
prepare a plan or submit a job. A login shell or CPU-only job cannot run the batch worker.
This is a separate Linux/Bash shell: first enter the intended package directory in that shell.
For development tests, enter your personal package; the command uses `$PWD`, not PowerShell's `$project`.

```bash
INSPECTION_ROOT="$PWD" RUN_CONFIG="" \
CONTROLLER=scripted SCENE_SOURCE=group1 GROUP1_SCENE_MODE=jwst \
CONTINUOUS=0 EPISODES=100 SEED=50 MAX_STEPS=8000 \
ABORT_EVERY=5 ABORT_TRIGGER_STEP=600 GATE_MIN_EPISODES=100 REQUIRE_GREEN=1 \
bash sbatch/run_batch.sbatch
```

This requests 100 episodes with seeds 50–149 and an abort trigger in every fifth episode. The worker
prints its metrics directory; inspect `telemetry.csv`, `episodes.csv` and `gate.json`. A completed green
gate returns exit code 0; a non-green or inapplicable gate returns 2. `CONTINUOUS=0` makes a completed
run eligible for the existing mission gate; it does not guarantee acceptance. The current Group 1
assets, physical parameters, controller and gate rules apply, so matching these historical command
settings does not reproduce an older result exactly.

To use a saved configuration, set `RUN_CONFIG=/absolute/path/run.json`; the explicitly supplied values
above still override its episode/seed/step/continuous settings. Saved JSON does not clear the abort
schedule or `REQUIRE_GREEN=1`. A positive `ABORT_EVERY` cannot be combined with `--flight-experiment`,
because the experiment plan owns maneuver timing.

Inside an appropriate existing GPU allocation, `bash sbatch/run_webrtc.sh` accepts the same settings.

The launcher builds `sbatch/eintr_shim.c` beside the run's metrics and preloads it into the Isaac worker.
The workstation's power governor applies a GPU share to every job on the shared card by freezing and
thawing the job's step cgroups once a second; each thaw interrupts every blocked wait of every thread, and
NVIDIA's stream server doubled its poll buffer on each interruption until the worker was killed at its
memory limit (2026-10-29, 22 diagnostic flights). The shim restarts interrupted epoll waits on worker
threads; `JWST_EINTR_SHIM=0` runs without it. Three diagnostic hooks stay available: `JWST_KIT_EXTRA_ARGS`
appends Kit settings to the worker, `JWST_WORKER_PREFIX` prefixes its command (an `env LD_PRELOAD=...`
for example), and `JWST_CAPTURE_MEMORY_WATCHDOG=1` makes a Group 2 capture write every thread's stack and
the largest resident block to `memory_watchdog.txt` whenever the worker's memory jumps by a gigabyte.
With `REQUIRE_GREEN=1`, WebRTC renders the bounded batch, disables manual takeover and closes Isaac
after the gate result, without waiting for another Start. Ordinary Dashboard/CLI Live flights retain
their reusable session and next-flight controls.

<a id="webrtc-and-resource-controls"></a>
### 2.7 GPU resources — shared with Dashboard

| Setting | Dashboard | CLI |
| --- | --- | --- |
| GPU share request | Requested GPU slices; account/partition maximum, default 4 (BC 6) | `--gpu-slices 4` |
| Automatic time | GPU time limit unchecked | Omit the limit, or `--auto-gpu-time` to clear a saved override |
| Manual time | Check GPU time limit and enter minutes | `--gpu-time-limit 120` |
| Results root | API environment `JWST_OUTPUT_ROOT` | `--output /data/scratch/YOUR_USER/jwst_output` (or `JWST_OUTPUT_ROOT`) |

Slices are the total GPU share requested by a job, including its parallel workers; they are not a
count of independent GPUs or a guarantee of speed. Both entry points read the same effective account
limits and pass slices/time to Slurm. Requests above the allowed limit fail with the reason.

New Headless/BC batches on the workstation use measurement-derived time plus startup/reserve when no
manual override is set. Live WebRTC keeps its 60-minute default. A BC manual limit is the cumulative
production GPU runtime budget across the requested stages; queueing and bounded resource measurements
are separate. Each child submission records its actual requested minutes in `gpu/<stage>/worker_request.json`.
The initial `request.json/time_budget` remains a preliminary estimate. Simulation steps are a separate budget.

BC's preliminary estimate (`time_budget`, schema `jwst-learning-time-budget-v2`) plans each stage from its native
launches (200 s of Isaac startup each; a GPU batch holds up to `batch_environments` cases and lasts as long as its
longest one), the planned control steps of every case (base steps plus a planned maneuver allowance) at measured
per-step rates, Stage 3's sample-epochs and DAgger's retraining each round. Collection plans one full round of
flights; its replacement rounds add only their launch startup. Completed tasks with the same slices, purpose,
flight backend, batch size and scene whose budget recorded this plan scale a stage by the median of their
measured/planned ratios (up to the ten newest). The budget gives each stage its estimate × 1.5
(`stages.<stage>.wall_minutes`) and the task their sum rounded up to 15 minutes, at least 30. Without
matching history the defaults currently estimate about 470 / 340 / 340 / 435 / 70 minutes for optimize /
collect / train / DAgger / validate (1,665 in total). With automatic GPU preparation each stage is its own batch
job: each stage's estimate must fit the batch partition's time limit (4,320 minutes on the inspected
workstation), and the job itself is then sized from that stage's measured GPU plan. With a manual limit or an
existing allocation the whole task must fit. A request over the limit is refused before anything is submitted,
naming the stage and both numbers (`Stage optimize is estimated at N minutes, but batch allows 4320.`).
`--dry-run` runs the same slice, time-limit and account-policy checks and prints each stage's estimated
minutes (`resources.stage_minutes` in the JSON).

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
BC flight profiles (stages 1, 2, 4, 5) fly 500-base-step copies of the real plans without scheduled maneuvers
and scale to the full base budget, so the profile also finishes on a busy shared card.
Fresh compatible evidence is reused without changing its measurement timestamp (the inspected site
default is 12 hours). New profiles use `<output-root>/gpu/profiles/`, normally
`/data/scratch/<user>/jwst_output/gpu/profiles/`. The former `/data/scratch/<user>/gpu/profiles/`
cache remains readable. Each task's `gpu/` folder contains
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

The API does not import the training packages. The learning worker uses the existing Isaac Python.
The complete AutoML setup in `requirements-learning.txt` pins `optuna==4.5.0` for search and
`scikit-learn==1.9.1` for parameter-importance analysis. Installed metadata defines compatible versions
of their transitive dependencies; each run records the versions actually used. Compatible administrator-installed
packages work without a personal installation. Keep Isaac, CUDA, Torch and NumPy in their existing environment.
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

The installer resolves both packages' dependencies into the personal directory. Shared packages still take
precedence. Before any GPU measurement, preflight checks the declared versions and transitive requirements,
then imports Optuna and scikit-learn to catch broken or incompatible native modules. It does not force
compatible Alembic, SQLAlchemy, Mako, SciPy or joblib versions back to an older snapshot. If the check fails,
resolve the named conflict before submitting BC work. Do not upgrade the shared runtime to make an
installation command pass. Normal runs never install packages automatically. Fixed training with AutoML
disabled, DAgger, demonstration collection and validation do not require these search/analysis packages.

Successful coordinator/worker checks save `runtime_dependencies.json` with actual package versions and
locations. Import checks run on CPU; they do not prove CUDA training or flight quality.

After eight or more teacher trials, parameter-importance analysis uses scikit-learn. Optuna alone does
not install that extra, so use the complete requirements file above. If this summary calculation fails
at runtime, the search still saves its measured winner and records `importance_error` in `study.json`;
only the importance summary is empty. This recovery does not replace the startup dependency check.
Do not add another Python environment's `site-packages` (for example Python 3.11) to Isaac Python 3.12.

Three scheduler facts (2026-10-19). The plan gate exempts `interactive` GPU requests up to 180 minutes; longer ones need a
measured plan in `--comment`. The CLI started inside a non-`cpu` Slurm allocation without GPU shards refuses to start
("Current allocation has no verified GPU shard budget"): run it from a login shell, or unset the `SLURM_*` variables
in a driver script. A streamed flight cannot start while a learning job (a BC pipeline) runs on the same account.

### 2.8 Saved results and task IDs

Dashboard and CLI share **`/data/scratch/<user>/jwst_output/`**. Windows SSH launches keep results on the
workstation; they do not download into local `output/`. `--output` or `JWST_OUTPUT_ROOT` selects a different
root. Existing `JWST_DASHBOARD_ROOT`/`JWST_CLI_ROOT` overrides remain supported. Local Windows uses
`jwst_code/output/`. Off the workstation (no `/data/scratch`), Linux also uses `jwst_code/output/` unless
`JWST_OUTPUT_ROOT` is set. The entrypoint and rendering mode stay in the flight path and task metadata.

Direct Linux `python -m launchers.run_autonomous` uses the same personal root when `--out-dir` is
omitted, including output-root environment overrides. It retains its native layout:
`<output-root>/<run-id>/metrics/` with capture/handoff files beside `metrics/`. An explicit `--out-dir`
retains its existing meaning; managed CLI/Dashboard workers still receive their specific task directories.

```text
/data/scratch/<user>/jwst_output/
├─ scripted/
│  ├─ dashboard/{headless,webrtc}/<flight-id>/metrics/
│  ├─ cli/{headless,webrtc}/<flight-id>/metrics/
│  └─ validation/<run-id>/              independent CPU metric checks and plots
├─ ppo/
│  ├─ training/<run-id>/                model_*.pt, params/, training logs and progress
│  ├─ recovery_tests/<run-id>/          phase1/, resume_source/, resume/, recovery evidence
│  └─ flights/{dashboard,cli}/{headless,webrtc}/<flight-id>/metrics/
├─ bc/
│  ├─ learning/<task-id>/
│  │  ├─ optimize/                       teacher search and qualified parameters
│  │  ├─ collect/dataset/                teacher demonstrations
│  │  ├─ train/candidates/               AutoML intermediate models, when enabled
│  │  ├─ dagger/                        created only when executed
│  │  │  └─ round_01/
│  │  │     ├─ flights/                 BC rollout CSVs
│  │  │     ├─ dataset/                 new teacher-labelled samples
│  │  │     ├─ training_dataset/        original + accumulated training samples
│  │  │     └─ round_model/             this round's weights and loss report
│  │  └─ validate/                      paired flight assessment
│  ├─ model/<model-id>/                 reusable bundles, with validation status
│  └─ flights/{dashboard,cli}/{headless,webrtc}/<flight-id>/metrics/
├─ group2/                             only selected option roots are created
│  ├─ optionA/                         default A: RGB + camera pose/motion
│  │  ├─ auto_capture/<scripted-flight-id>/
│  │  ├─ manual_capture/<scripted-flight-id>/
│  │  └─ u2_handoff/
│  │     ├─ scripted/<flight-id>/       enabled Scripted handoff packages
│  │     └─ bc/<flight-or-learning-id>/ enabled BC flight/validation/DAgger packages
│  └─ optionB/                         B/both: RGB + semantic GT
│     ├─ auto_capture/<scripted-flight-id>/
│     └─ manual_capture/<scripted-flight-id>/
├─ gpu/profiles/                        reusable measured resource evidence
└─ service/api/                         API service metadata and logs
```

Each selected `group2/{optionA,optionB}` root contains Scripted `auto_capture/` and `manual_capture/`
directories without a policy subfolder. A uses `frames.csv` / `labels.csv`; B uses `pairs.csv` / GT.
Enabled U2 packages separately use `group2/optionA/u2_handoff/{scripted,bc}/`.
BC retains CSVs, datasets and models; it does not create new automatic/manual image captures. Historical
BC images remain readable. Each task response includes its absolute `directory`; use that path and its
artifact references. Failed/cancelled tasks retain completed and partial results.

U2 is independent of photo retention. Concurrent Headless flights keep one package per
`u2_handoff/<policy>/<flight-id>/episode_00001/`, `episode_00002/`, and so on; the parent `manifest.json` lists
generated, missing and failed packages. A single worker writes one ordinary package. Resource samples
keep any U2 records inside `gpu/profiles/.../sample_000/u2_handoff/`, away from the real flight outputs;
Scripted and BC flight profiling includes this recording cost. Teacher-only and numerical training samples
do not create U2 records. Managed BC learning preserves its stage/trial/scenario subfolders under
`group2/optionA/u2_handoff/bc/<learning-id>/`; the original learning results stay in `bc/learning/`.

Open **Flight delivery packages** in the Scripted recording area or the selected BC history result to
see the actual package paths and statuses. **Recording** means the package is still being written;
**Saved** means it was finalized. **Incomplete**, **Finalized with errors** or **Unavailable** require
checking the displayed error and run log. A saved stopped flight is still a stopped flight, not a pass.

Finalization finishes the original numerical, operator and capture records before copying and hashing
them into the package. A live **Stop & keep results** can therefore leave a saved package while Isaac
waits for another Start. Closing the session later does not remove that package or its photo references.
The October 3 workstation checks exercised WebRTC photos, managed CLI BC, short DAgger retraining and
paired model flights. Their passing package checks confirm the records, not a flight-qualified BC model;
see workstation evidence (`../outputs/u2_workstation_validation_2026-10-03/RESULTS.md`).

New Dashboard and CLI IDs use `YYYYMMDD_HHMM_policy_operation_NNNN`, with America/New_York time,
four random digits and an atomic collision check. Examples: `20261001_2130_scripted_headless_4827`,
`20261001_2140_bc_train_6193`. Multiple BC stages use `bc_pipeline`. Seconds are omitted from names;
precise creation timestamps remain in metadata. Slurm job numbers are separate and unchanged.

Existing IDs and directories are not renamed or deleted. The default history also reads the former
`jwst_dashboard/` and `cli/` roots for this account. For custom historical roots, use `--output` or configure
`JWST_LEARNING_HISTORY_ROOTS`. Teachers, datasets and models remain reusable through their artifact paths.

Paths below are relative to the individual flight or learning task directory:

| Output | Contents |
| --- | --- |
| `metrics/telemetry.csv` | One row per recorded control step: episode, phase, motion, safety and events. |
| `metrics/episodes.csv` | Episode summaries, updated during flight and finalized at the end; includes Hover/Abort counts and steps. |
| Root `group2/optionA/auto_capture/<flight-id>/` | Scripted RT/PT pairs and per-episode `frames.csv`, camera `labels.csv`, calibration and metadata. |
| Root `group2/optionB/auto_capture/<flight-id>/` | Scripted RT/PT pairs, per-episode `pairs.csv`, calibration and same-frame GT. |
| Root `group2/{optionA,optionB}/manual_capture/<flight-id>/` | Permanent `step_<step>_<capture-id>/` photos; A has `frames.csv` / `labels.csv`, B has `pairs.csv` / GT. Excluded from automatic retention. |
| Root `group2/optionA/u2_handoff/{scripted,bc}/<run-id>/` | Passive native truth, observations, requested/applied actions and events; stopped/failed flights retain partial records. |
| `worker.log` | Managed worker diagnostics. |
| `gpu/` | Preparation status, checked plans, coordinator/child job receipts and per-stage worker logs. |
| `request.json`, `progress.json` | Learning inputs/settings, resource budget, stage status and artifact references. |
| `optimize/` | Study settings, measured trials, persistent search and qualified teacher export. |
| `collect/` | Native attempts, collection progress and combined `dataset/` episode shards. |
| `train/` | AutoML receipts, candidates, loss reports and provisional `policy.pt`. |
| `dagger/` | Round flights, teacher labels, aggregate training datasets and `round_model/` bundles. |
| `validate/` | Candidate comparisons, selected assessment bundle, final paired flights and `comparison.json`. A region-check task holds `region_static_check.json` or `region_dynamic_check.json` and its `teacher/` and `bc/` case flights. |
| Root `bc/model/<model-id>/` | Complete exported model, config, training curves/report, lineage and `model_info.json`. |

BC demonstration arrays are NPZ shards with a manifest; they are not just the ordinary flight CSVs.
Model weights are saved as `policy.pt` in result directories, not in `bc_model.py`. Keep the complete
artifact directory, including lineage, configuration and AutoML candidates. Moving only a checkpoint
does not preserve a reusable learning result. Failed/stopped jobs retain completed and partial evidence.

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


### Test output folders

Normal Scripted, BC, PPO and Group 2 outputs keep their existing structure. New development tests use
`/data/scratch/<account>/jwst_output/test/<UTC date_time>_<purpose>_<id>/`; `JWST_OUTPUT_ROOT` still
selects the personal root. Windows defaults to this package's `output/test/`.

- `reports/`: test summaries, JUnit XML, verification receipts and qualification plans.
- `runs/`: generated flight, model and capture fixtures, preserving each producer's internal format.
- `logs/`: pytest logging and test-command console output.
- `tmp/`: pytest fixtures, caches and generated job scripts.

Ordinary pytest automatically uses this layout. The purpose defaults to `unit`; qualification uses
`qualify_<head>` (plus the campaign name). An optional short label describes a focused check:

```bash
python -B -m pytest -q tests/interface/test_task_storage.py --test-purpose cli_dashboard
```

For an ad-hoc CPU command, this wrapper captures its console and exit status. The child sees the test's
`runs/` as `JWST_OUTPUT_ROOT`, and its temporary environment variables point to `tmp/`:

```bash
python -B -m launchers.run_test --purpose cli_dashboard -- python -B -m launchers.run_cli --local --list
```

Native/GPU tests still need the usual Slurm allocation; this wrapper does not allocate hardware.
Scripts requiring `--output`/`--out-dir` must explicitly use the test's `runs/` path. Explicit pytest
`--basetemp`, `--junitxml`, `--log-file`, cache settings and qualification `--scratch` remain authoritative.
The wrapper's `--output-root` selects the parent of test sessions; pytest's `--test-run-root` joins an
existing session. Each default invocation has its own suffix; previous results are never cleared.

Existing useful test/flight records stay where they are, including older validation folders. Only confirmed
obsolete uploads and disposable working files are archived under `old_output/`, retaining original relative
names and a move receipt. Runtime dependencies and active files are not archive candidates.

### 2.9 Safety reports and the R2P gap

`launchers.run_report` turns saved flights into a report. It reads only `metrics/episodes.csv`,
`manifest.json` and, when present, `telemetry.csv`; it needs no GPU, Isaac or Slurm. Label each run with
its policy (`bc`, `ppo`, or `scripted` as the coverage-floor reference) and render condition
(`rasterized` or `path_traced`). Runs are not auto-labelled by condition because flights do not yet record it.
A policy label that contradicts the manifest's controller, or a condition that contradicts a recorded
`render_condition`, is refused. Repeat `--run` with several checkpoints of one policy in one condition to get a
consistency-across-training-seeds table; their R2P gap is then pooled and unpaired.

```bash
# One policy, one environment:
python -m launchers.run_report --run bc rasterized /data/scratch/$USER/cli/headless/bc/<flight-id> \
  --out /data/scratch/$USER/reports/bc_raster
# R2P for both policies (adds the path-traced − rasterized gap section):
python -m launchers.run_report \
  --run bc rasterized <bc-raster> --run bc path_traced <bc-pt> \
  --run ppo rasterized <ppo-raster> --run ppo path_traced <ppo-pt> \
  --out /data/scratch/$USER/reports/r2p_bc_ppo
```

| Output | Contents |
| --- | --- |
| `report.md` | At-a-glance table, training environment and seed hygiene, R2P gap per policy (overall and per mission phase), consistency across checkpoints, per-run detail, score method and provenance. |
| `run_summary.csv` | One row per run with bootstrap CI columns, tail, near-miss and training-relation fields. |
| `episode_scores.csv` | One row per episode: safety score, its four components, distance, near misses, time to contact, standoff, coverage and abort fields. |
| `r2p_gap.csv` | Per policy and metric: rasterized, path-traced, gap, 95% CI, pairing and reading. |
| `r2p_phase_gap.csv` | Per policy and mission phase: step share, standoff MAE, violations and coverage gained in each condition (needs telemetry). |
| `checkpoint_consistency.csv` | Spread of per-checkpoint means when one policy/condition has several runs. |
| `r2p_eval_rows.csv` | Rows in the `interface/raster_vs_path_traced_eval.csv` layout. |
| `report.json` | Settings, input SHA-256 hashes and every summary. |

The **safety score** (0–100) is zero for any episode that enters the keep-out sphere or leaves an abort
unfinished. Otherwise it is a weighted mean of coverage (0.50), clearance from the keep-out sphere (0.20),
standoff MAE against the 5% bar (0.15) and speed/spin/corridor/range violations (0.15). Weights and bars are
environment knobs: `REPORT_COVERAGE_WEIGHT`, `REPORT_CLEARANCE_WEIGHT`, `REPORT_STANDOFF_WEIGHT`,
`REPORT_MOTION_WEIGHT`, `REPORT_MOTION_VIOLATION_SCALE_STEPS`, `STANDOFF_MAE_FRAC`, `POLICY_COVERAGE_FLOOR_FRAC`,
`R2P_BOOTSTRAP_N` (≥1000), `REPORT_BOOTSTRAP_LEVEL` and `REPORT_BOOTSTRAP_SEED`. Coverage must keep the largest weight.
Gaps use the interface convention path-traced − rasterized, are paired by seed when both runs flew the same
seeds, and are read as degraded/improved only when the 95% bootstrap CI excludes zero. A keep-out entry that
appears only under path tracing is always marked degraded. With `telemetry.csv` the report adds near misses
(`REPORT_NEAR_MISS_MARGIN_M`, default 2 m outside keep-out), lowest time to contact, steps at
`REPORT_NEAR_SPEED_FRAC` of the speed limit, a per-phase breakdown, and the worst-`REPORT_TAIL_FRACTION` tail.

**Training environment.** Flights copy the policy's training record into `manifest.json` (`runtime.training_env`):
render condition seen in training, observation type, scene, source and train/validation/test seeds. The report
labels each run in-distribution, transfer, state-only or unknown, and flags evaluation seeds reused from training.
BC writes the record automatically (inside `policy.pt` and as `training_env.json` beside it; older checkpoints
derive it from their stored splits). BC and PPO currently read state only, so their record says `not_in_loop`.
PPO trains outside this package; record each checkpoint once, or its runs show *unknown*:

```bash
python -m launchers.record_training_env --checkpoint <ppo-run>/model_1500.pt --render-condition not_in_loop \
  --scene jwst --train-seeds 1 2 3 4 5 --source "Isaac Lab rsl_rl PPO, <commit>, <run id>"
```

### 2.10 Qualify a checkout against the baseline

`launchers.run_qualify` runs the team's acceptance recipe on the checkout you are in and compares the result
with the baseline recorded in `qualify/baseline.json`. Run it on the workstation, under your own account,
inside the Isaac Lab environment; GPU work goes through Slurm.

```bash
python -m launchers.run_qualify --level 1            # the package test suite on the CPU lane (3 min)
python -m launchers.run_qualify --level 3            # + CLI checks, nine gate flights against baseline hashes, twelve capability smokes, the capture smoke (about 25 min)
python -m launchers.run_qualify --level 3 --dry-run  # print every command, submit nothing
python -m launchers.run_qualify --level 3 --full     # + the 100-seed gate on both scenes (about 2 h)
python -m launchers.run_qualify --campaign valves    # one capability on the gate's 100 seeds against the reference runs (see qualify/README.md for the seventeen names)
python -m launchers.run_qualify --u2-export jwst     # the gate's seeds with the U2 handoff on, assembled as a trajectory dataset for Group 2
```

Outputs land in `/data/scratch/<you>/jwst_output/test/<UTC time>_qualify_<head>_<id>/`.
`reports/` holds `latest.json`, `summary.md` and plans; `runs/` holds flights and CLI results;
`logs/` holds console logs; `tmp/` holds wrappers and pytest working files; the small files are copied to `/data/groups/autonomous/runs/qualify/<head>/` unless `--no-publish`.
The verdict is GREEN, RED or INCOMPLETE (exit code 0, 1, 2). Open a merge request only with a green run of its
head, and link the published folder. Details and the baseline rule: `qualify/README.md`.

## Independent coverage and trajectory checks

Run this in a Linux/Bash shell from the intended package directory using the project's Python environment.
It needs no GPU or Slurm job and uses that shell's current directory, not PowerShell's `$project`:

```bash
python -m autonomous.evaluation.coverage_validation
# Christian's existing explicit-directory command still works:
python -m autonomous.evaluation.coverage_validation --out /path/to/new-or-empty-validation-directory
```

Without `--out`, results go to `<output-root>/scripted/validation/<run-id>/`, using the shared output-root
rules above: normally `/data/scratch/<user>/jwst_output/` on the workstation or `jwst_code/output/` on
Windows, unless an output-root environment override is set. Every run keeps its own
CSV, validation JSON, source hashes and manifest. Matplotlib/Pillow provide the optional PNG and GIF;
`--no-plots` selects numerical evidence only. A nonempty explicit directory is rejected to protect earlier results.
These ten analytical checks validate whole-target direction coverage and trajectory statistics; they do
not run a spacecraft flight or prove mirror/sunshield image quality.

## PPO training and interruption recovery

These are advanced commands in a separate workstation Linux/Bash shell. First enter the intended
package directory in that shell: the shared source for normal use, or your personal package for a
development test. They use that directory and the existing Isaac Python environment, not PowerShell's `$project`:

```bash
source /data/shared/env/IsaacLab/env_isaaclab/bin/activate

# New training. The CLI submits a GPU job and prints its output directory and job ID.
python -m launchers.run_ppo_training --scene jwst --iterations 400 --num-envs 1 --gpu-slices 4 --gpu-time-limit 60

# Continue a trusted saved model for 100 additional PPO updates, into a new run directory.
# Keep the model's params/agent.yaml and training_manifest.json beside it.
python -m launchers.run_ppo_training --checkpoint /path/to/training-run/model_399.pt --iterations 100

# Test recovery: train, interrupt an owned worker after a saved update, then restart from that checkpoint.
python -m launchers.run_ppo_training --mode recovery --iterations 40 --interrupt-iteration 8 --resume-iterations 4
```

The October 3 workstation check completed two PPO updates, then two more from the saved checkpoint.
Deliberate interruption/recovery and trained-policy flight quality still need verification.
These commands do not require the Dashboard. `--dry-run` prints resolved settings without
writing files or submitting a job. `--output` selects the common result root; `--out` selects a new/empty
individual run directory. `--config` accepts saved training settings; `--run-config` selects the shared
scene/mission JSON. Explicit CLI options override saved settings.

One **iteration** collects `num-envs × steps-per-env` transitions, then updates the PPO actor/critic.
`--steps-per-env` defaults to 16; `--save-interval` defaults to 10 updates. Christian's recipe retains
128/128 hidden layers, learning rate 0.0003 and four minibatches. Other recipe settings are available in
`autonomous/ppo/training_config.py` and through `--config`; legacy `PPO_*` defaults remain supported.
Training uses the shared 18-number true-state input and six normalized force/torque actions, not BC's
supervised demonstration dataset. No AutoML is added to PPO.

The worker uses current pinned assets and task physics. This initial trainer supports Whole target in
Simple/JWST/Roman and Solar background mode. Regional-only inspection and Solar orbital dynamics are
rejected explicitly. A saved environment contract must match when available. Resume restores the saved
actor, critic, normalizers and optimizer, while starting new simulation episodes; it is not an exact replay
of the interrupted spacecraft trajectory. The checkpoint's network and optimizer recipe stay authoritative.

Results:

- `ppo/training/<run-id>/`: `model_*.pt`, `params/agent.yaml`, shared run/environment JSON, TensorBoard
  event files, `progress.json`, `training_manifest.json` and worker logs.
- `ppo/recovery_tests/<run-id>/`: the initial `phase1/`, immutable `resume_source/`, continued `resume/`,
  child logs, interruption receipt and `recovery_evidence.json` with explicit checks.
- `gpu/profiles/`: the common measured resource cache. PPO is one dependent learner; its vector environments
  are not launched as separate independent trainers. Fresh matching measurements are reused and checked.

Recovery checks require a real interruption, the exact saved checkpoint, restored optimizer, additional
transitions/updates and changed actor weights. Failed checks retain their evidence. Recovery completion
proves restart plumbing, not successful inspection. Qualify the resulting model through the existing PPO
flight entry with a checkpoint path before treating it as a flight-ready policy.

The requested GPU time applies to the job. Closing the terminal after queued submission does not cancel
it; stop the printed owned Slurm job with `scancel <job-id>`. Completed checkpoints remain on disk.
For a preparation coordinator, its cleanup also cancels its owned measurement/worker jobs. Dependencies
are checked in the selected environment; this launcher never installs or upgrades packages.

## BC saved results and recovery demonstrations

Each of the five result areas has its own **History** selector. Pick a dated Dashboard or CLI record to see
its saved parameters, dataset summary, learning curves or Teacher/BC comparison. Selecting one step does
not change the other steps. Reloading the page restores those selections. **View log** shows the selected
job's diagnostic log. History selection does not launch a GPU job or a live stream.

On the workstation, the API reads the common `jwst_output/` root plus this account's legacy
`jwst_dashboard/` and `cli/` roots. Custom `--output` roots are included only when explicitly listed in the API
startup environment variable `JWST_LEARNING_HISTORY_ROOTS` (colon-separated on Linux). Existing output
files are read in place. The Windows preview cannot read remote results without using the workstation API.
A rejected candidate's recorded development flights remain available even when no final test was run.

BC history also lists any **Flight delivery packages** from that stage. Pure training and teacher-only
stages do not create these packages. When viewing an active CLI flight, Dashboard loads that flight's
submitted settings into its form, so the controls describe the job actually running.
**Saved runs** also includes recorded CLI flights for the selected policy. A BC page no longer shows a
Scripted flight as its BC playback result; switching policy keeps these histories separate.

Collect demonstrations uses the same fixed recovery rules from Dashboard and CLI. Approximately half the
flights are clean and half include small force perturbations, balanced within scenario families. Each burst
lasts 20 steps and requests 5% of the total thrust budget; perturbed steps cannot exceed 5% of Inspection
steps. Bursts start only after stable inspection, with at least 100 clean steps between them; none are added
during Hover or Abort. Short or unstable flights may receive fewer bursts, which is recorded honestly.
The training labels remain the teacher's clean commands; the command actually sent to the actuator is
recorded in telemetry, not in the dataset. Dataset manifests record the mode, seed and measured burst counts/steps. These initial
settings need flight validation; they are not a guarantee of improved BC performance.

### Total NBV and fresh regional inspection

Select **Total NBV** for the original whole-direction inspection. **Segment NBV** on JWST or Solar checks
one/multiple/all of eight component families, one at a time. Each new regional command starts a fresh visit
at zero even when historical coverage is already 100%. Each selected region must reach the threshold
(95% by default). Clear views count while travelling to the selected part. At the target percentage,
**Moving to final component view** means the vehicle is still moving to a valid view of that part; it does
not Hover somewhere along the route. The view must be reached within 1 m and its assigned regional sample seen in a
current optical measurement before the visit completes. The last completed visit then enters Hover.
The stored mode token remains `segment_total_nbv`.

Regional replanning compares nearby and distributed-shell views by new coverage against travel and
pointing cost. Normals determine the inspectable side; they do not mandate a flight along the normal.
The safe inspection distance stays fixed. Regional visibility requires true occlusion, camera frame,
incidence within 75 degrees and projected surface resolution of at most 2 cm per pixel.
Manual Hover keeps the requested fixed position; passing a valid view while braking does not complete
the visit unless the final Hover position is also valid and the vehicle has settled there.
These local refinements still require native flight validation; no new CLI or Dashboard setting is needed.

When the existing useful views run out, the planner makes up to three bounded repair searches and allows
limited useful retries. It keeps the same 512 points and 95% threshold. A failed search remains incomplete;
these changes do not guarantee every part can reach 95%. A completed task returning from Abort must
rejoin its visible component view before Hover resumes.

**Record regional history** is a separate option, off by default for Scripted flights (Step 6 Live flights,
teacher or BC, and `--playback` record it by default in JWST/Solar). Total with this option off loads no
eight-family observer or planner. Enable it with `--region-history` to collect historical component
coverage during either mode. A fresh regional inspection works with history off. Disabling history
freezes its bitmap and leaves historical output cells blank; re-enabling measures future views only.

During legal automatic Inspect/Hover, Dashboard and native Isaac provide **Start regional inspection**
and **Switch to Total NBV**. Switch in either direction repeatedly, including before a regional task finishes.
The old task keeps its completion/interruption outcome. Position, time, episode, fuel and original directional
coverage are retained. Pause/Resume and an unfinished visit's Hover/Continue do not start a new visit.

```powershell
& $python -m launchers.run_cli --host $ws --project $project --controller scripted --scene jwst --mode headless --inspection-mode segment_total_nbv --segment-regions mirror bus --segment-coverage-target 0.95

# Existing flight: repeat these commands to switch in either direction.
$run = "YOUR_FLIGHT_RUN_ID"
& $python -m launchers.run_cli --host $ws --project $project --run-id $run --command inspection_task --command-arg mode=segment_total_nbv --command-arg regions=mirror,bus --command-arg coverage_target=0.95
& $python -m launchers.run_cli --host $ws --project $project --run-id $run --command inspection_task --command-arg mode=total_nbv
# Toggle future historical measurements independently of the navigation task.
& $python -m launchers.run_cli --host $ws --project $project --run-id $run --command region_history --command-arg enabled=true
& $python -m launchers.run_cli --host $ws --project $project --run-id $run --command region_history --command-arg enabled=false
```

Set `$run` to the running flight ID. Use `--inspection-mode total_nbv` to start with the original planner.
Omitting `--segment-regions` selects all eight for a new regional flight. Global/aggregate Segment tasks are
retired; new launches reject those saved settings instead of silently changing their meaning.
The Dashboard chart's **Total coverage / Regional history / Current inspection** buttons only change the view.
Total shows the original direction cycle and episode unique coverage. Regional history plots all eight
cumulative component curves while recording is enabled, including during Total flights; disabled periods
are gaps, not zero coverage. Regional inspection shows one fresh visit,
with a history selector and a zero baseline. Historical coverage does not complete a revisit.
The result panel and CLI share `gate.json` with Common, Total and Regional sections. Per-visit completion
is separate from formal batch qualification; missing evidence and interrupted tasks never appear passed.

Add `--capture-semantic-gt` to a camera-enabled `--mode webrtc` flight for same-frame label output.
The original two-region selector is retired; saved named selections migrate explicitly. Segment PPO,
Roman and Simple are not supported; any BC model flies Segment NBV, its region checks shown as verification
status (BC workbench Step 6). The optional eight-family policy
The optional policy `jwst-component-clear-exterior-v3` defines the region as its clear, externally
inspectable surface population. It keeps raw points with a qualifying camera witness and replaces the
others using deterministic area-distributed proposals on original triangles of the same eight-family
region. Hidden membrane layers may therefore move to an exposed layer without changing the target asset
or a triangle's semantic label. Points are never moved off a real mesh face or duplicated to fill a quota.
Each region retains 512 distinct points, and 95% still requires 487 actual observations.

`interface/group1/component_surface_scope.json` pins the target triangles, mesh/semantic spans and registry.
`group1_survey.apply_component_surface_scope` delegates to `surface_exposure.sample_inspectable_exterior`.
Confirmed enclosure and installation contacts are vetoed before camera tests, including surfaces
closer than the optical ray endpoint tolerance. Uncertain cases still require a real clear witness.
The sampler tests 96 distributed shell sites plus six axes per family, using the configured mission
standoff radius and the area-weighted family centroid as camera aim. Every retained/replacement point
has a witness that passes the same calibrated angle, resolution, field-of-view and full-mesh ray tests
as observations. Missing a finite witness defines exclusion from this declared inspection scope; it does
not establish that the point is physically internal or invisible from every possible position.

This population is frozen before flight and never changes in response to coverage, elapsed time or gate
results. `inspection_witnesses` records camera body positions, aim points, body rotations and per-sample
view IDs. `inspection_scope` records sampling parameters, radius, source/camera hashes, old/new triangle
and barycentric identities, replacement counts and witness hash. Exhausted proposals fail configuration
instead of reducing the denominator. Older scope contracts/results retain their original identities.

Coverage is `eligible_sample_count_fraction`. Original labelled-area weights remain normalization only;
`eligible_area_m2=null` states that an exact exterior area has not been integrated. A witnessed point is
visible from at least one declared view, not from all directions. Full original opaque occlusion triangles,
G1 assets, G2 semantic labels/GT, original Total, Roman and BC remain unchanged. Asset fingerprint mismatch
records `inspection_scope_status.applied=false`; it cannot claim the v3 exterior guarantee.

Normal flight/image output remains under `/data/scratch/<account>/jwst_output/`;
visit metadata extends the output without changing Group 2 image labels. See [the full guide](SEGMENT_NBV.md)
for formulas, task commands, schemas and GT export. This implementation is not a native 95% qualification.

Solar continues using the pinned v3 background; optional external orbital forces remain separate.

## Producing a Group 2 delivery

Images are captured only on a streamed flight. One command flies, captures both options and the U2 package, asks the
worker to close once the flight's deliverables are finalised and returns when it has left; the exporter then makes the
portable copy and ships a validator with it (every level-3 qualification flies this path once as the capture smoke,
giving the CLI an output root of its own so a running learning job does not block the flight):

```bash
python -m launchers.run_cli --local --controller scripted --scene jwst --mode webrtc --group2-option both --u2-handoff --gpu-slices 2 --gpu-time-limit 60 --max-steps 2000 --seed 50 --wait
python -m interface.group2.component_gt --episode-dir <optionA episode folder> --output <new>/A --option optionA --dataset-role train
python tools/delivery_validation.py <new>/A
```

The folder layout, the dataset roles, the two pose conventions and the conversion between them are in
[Group 2 deliveries](interface/group2/GROUP2_DELIVERIES.md), which also tells Group 2's own accounts how to run the export and the capture
from the shared clone ("Run it yourself").

## Segmentation capture flights

`G2_benchmark/sbatch/capture_flight.sbatch` flies one Scripted JWST collection flight per Slurm job and publishes its
capture source; usage, the step budget, the A/B check and the per-source QA are in `G2_benchmark/README.md`
("Collection flights"). It starts `launchers/run_autonomous.py` with two launcher-only flags, which the Dashboard and
`run_cli` do not offer (no run-config field; both off by default):

- `--exit-after-flight`: a visualized run (`--livestream 2 --viz kit`) flies its configured episodes once and closes
  Isaac, with no reusable session and no manual controls, as a gate run (`--require-green`) does.
- `--group2-source-export DIR` (requires `--exit-after-flight`): after each automatic Option B frame, append the
  capture source rows to `DIR/<capture run>/`; the first frame also writes the flattened scene and the lights, tone and
  exposure manifest. Refused in seconds, before Kit starts, unless capture is on and archived, Option B, JWST,
  Scripted, one episode, `--run-id` set and `--group2-storage-root <captures>/raw/<run id>/captures` with no retention
  root.

## Perception-gated dwell flights (R2P harness)

Two more launcher-only flags, off by default and absent from the Dashboard, `run_cli` and the run configuration, let a
frozen Group 2 segmenter read the flight's own capture image and gate one Scripted dwell decision. They exist for the
G3-08/G3-09 perception-gated dwell pilot; the R2P harness writes the spec and passes both flags to each arm
(`autonomous/src/r2p_harness/README.md` sections 1, 8 and 9), so a member rarely types them:

- `--perception-gate SPEC_JSON`: the `group3-perception-gate-spec-v1` file the harness writes as `gate_spec.json` (model,
  checkpoint and its sha256, class table, target families, theta from a calibration, dwell cap, enforce, device).
- `--perception-stream {realtime,pathtraced}`: the capture image the gate acts on; required with `--perception-gate`.

Refused in seconds, before Kit starts, and again for every later flight of a streamed session: either flag without the
other, a controller other than Scripted, no automatic capture (a visualized group1 flight), capture option other than
A or `semantic_gt` on, a cadence the archive does not keep, observation or command delays, the U2 handoff, a spec whose
class table breaks Group 2's taxonomy rules or whose checkpoint no longer hashes to its sha256, and, once `--run-id`
fixes the folder, an output folder that already holds a gate ledger. Only the device and the model load fail after Kit.
A gated flight writes `metrics/perception_gate.jsonl` (one header, then one row per capture with both images' digests,
class pixels, mask digest and PNG under `metrics/perception_gate_masks/`, target fraction and decision) and
`metrics/policy_inputs.jsonl` (one row per control step: the law's inputs by name, the decision in force, the
inspection flag in and out, the action); the manifest records `runtime.perception_gate` and
`runtime.group2_capture.model_inference` true. Navigation stays truth.
Qualification level 3 flies one gated shadow flight (`smoke-perception-gate`) and the same flight ungated, whose
`telemetry.csv` and `episodes.csv` the shadow flight must equal byte for byte (`qualify/README.md`); `run_cli` refuses
both flags.

## The perception loop's tools: the gap along the path, the failures folder, the live wrapper (2026-11-04)

Three CPU tools close the Option B loop on data that already exists; none re-flies or re-scores anything, and each
writes a folder another group's people and agents can read without our code (`README.md`, `DELIVERY.json`, one
`<table>.columns.json` per table naming every column, `MANIFEST.sha256`; `autonomous/evaluation/delivery.py`).

- **The recognition gap along the flight path** (`autonomous/evaluation/r2p_along_path.py`): from Group 2's per-capture
  counts (`per_capture_stats.npz`), our capture archive's `pairs.csv` (capture id to control step and time) and each
  flight's `telemetry.csv` (distance flown, mission phase), one table and one figure per flight: the core score (mean
  IoU over sunshield, mirror and bus) at every capture under the fast-rendered and the path-traced image, the gap
  between them, and the gap summed from take-off; `summary.csv` across flights. `--per-frame CSV=LABEL` adds a model
  from our scorer's `per_frame.csv` (its `seen` flag marks views that were in the model's training set, ticked in the
  figure and counted in the summary). Numbers are per-capture means, not Group 2's pooled scores.
  ```bash
  python -m autonomous.evaluation.r2p_along_path --stats <records>/flight_eval_aspect/per_capture_stats.npz \
    --summary-json <records>/flight_eval_aspect/summary.json \
    --captures-root <run>/group2/optionB/auto_capture --telemetry-root <run>/scripted/cli/webrtc \
    --per-frame "<eval>/deeplabv3plus/optionb/per_frame.csv=our fine-tuned DeepLabV3+" --out <folder> --code-head <head>
  ```
- **Failures back to Group 2** (`autonomous/evaluation/r2p_failures.py`): from one model's `per_frame.csv` (truth,
  predicted, true-positive, false-positive and false-negative pixels and the IoU per family and frame, with the paths of
  the image, the truth and the predicted mask) and the flights' telemetry: every (frame, renderer, family) with enough
  truth pixels ranked by IoU, the camera's azimuth and elevation binned as Group 2's coverage report bins them,
  `by_view_bin.csv`, `worst_frames.csv`, and a panel per worst frame (image | truth | prediction | difference).
  ```bash
  python -m autonomous.evaluation.r2p_failures --per-frame <eval>/deeplabv3plus/optionb/per_frame.csv \
    --telemetry-root <run>/scripted/cli/webrtc --out <folder> --model-label "our fine-tuned DeepLabV3+" --worst 5
  ```
- **The live wrapper** (`interface/group2/live_wrapper.py`): `LiveSegmenter.from_checkpoint(path).observe(rgb, image_id)`
  returns the record shape Group 2's own `observation_adapter.PerceptionAdapter.observe` returns (status, model identity,
  input size and lit fraction, one hypothesis per family present with area, confidence and box, the mask on request)
  over any checkpoint our loader opens, so their models and ours swap behind one interface. The five-line check:
  ```bash
  python -m interface.group2.live_wrapper check --checkpoint <best.pt> --frame <step>/rgb_rt.png \
    --truth <step>/component_ids.png --mask out.png --device cpu
  ```
- **Predicted masks beside the truth in a capture archive:** a perception-gate spec with `"archive_masks": true` (optional
  key, absent means off) makes the gate also write each predicted mask into the capture archive's step folder as
  `predicted_<stream>.png`; `pairs.csv` is unchanged, the ledger row records the path.

Team deliveries of these folders go under `/data/groups/autonomous/runs/r2p_perception/<date>_<head>/` with a `latest`
pointer; every project member can read that folder.

## One-shot photos and automatic image folders

In a running camera-enabled flight, click **Take photo · RT / PT** in the Dashboard imaging section or
the native Isaac **Flight controls** window. One click saves one RT image and one PT image at the same
physical state. The button is disabled while a pair is rendering and shows the saved photo ID afterward.
Automatic capture can stay off: the camera/Factory is initialized on the first manual request.
The first photo can therefore take longer. Subsequent photos reuse the same camera.

Both entry points use the same command as CLI. This addresses an existing task and submits no new job:

```powershell
$run = "YOUR_FLIGHT_RUN_ID"
& $python -m launchers.run_cli --host $ws --project $project --run-id $run --command take_photo
& $python -m launchers.run_cli --host $ws --project $project --status $run
```

For tasks using a custom root, add the same `--output` to both CLI commands.
Worker feedback appears under `children[].status.capture` and in `metrics/capture_status.json`.
Request acceptance is not capture completion; wait for `last_photo` or an error.

```text
<output root>/group2/             only selected option roots are created
├─ optionA/manual_capture/<scripted-flight-id>/
│  ├─ frames.csv, labels.csv       one image row per renderer; one camera label row per capture
│  ├─ calibration.json, manifest.json, latest.json
│  └─ step_<step>_<capture-id>/
│     └─ rgb_rt.png, rgb_pt.png, metadata.json
└─ optionB/manual_capture/<scripted-flight-id>/
   ├─ pairs.csv                   one RT/PT/GT row per capture
   ├─ calibration.json, manifest.json, latest.json
   └─ step_<step>_<capture-id>/
      └─ rgb_rt.png, rgb_pt.png, metadata.json, four GT files
```

Select Image delivery A, B or both before starting; the default A and automatic/manual selection are shared.
Managed folders include the control step and capture ID; RT/PT and both selected options share that ID.
`captured_at` includes the timezone. `control_step`, `sim_time_s`, episode and phase describe the actual
pre-action capture, not the click time. A's tables use relative image paths plus camera position,
target-to-camera XYZW attitude and camera-origin linear/angular velocity. B's table links the same-frame
GT. Metadata retains calibration/transforms, scene and run/telemetry references; images contain no text
overlay. Historical date-named folders and their wide `flight_data.csv` remain readable in place.

Manual photos survive Stop and are excluded from automatic episode retention. Old `group2_capture/`
archives remain readable in place; new automatic writers use the selected option's `auto_capture/`. Explicit storage-root
overrides are respected. Ordinary capture/physics-only headless limitations still apply: use a running
WebRTC/GUI camera-enabled flight, not a headless worker without a viewport. BC flights, collection and assessment do not create new photos. A photo alone does not mark a flight as manually assisted.

Automatic/manual A, B and both captures have passed bounded native Isaac checks on the workstation,
including same-step photos and pinned Group 2 reader loading. These checks do not establish perception
accuracy or interactive browser/native-panel click coverage.

### Reuse a Live session

In Dashboard, **Controller** sits directly below **Run configuration**. **Scene & mission** is followed
by the collapsed **Manual flight & camera direction** and **Lighting** groups. Photo controls, automatic
capture cadence and retention remain in the full-width panel below the RT/PT images, above **Run recording**.
BC shows its numerical recording section on **Validate flight**; new BC photo capture is disabled.
Native Isaac keeps **Camera & capture** in **Flight controls**, docked as a separate tab alongside
**Property** in the existing right-hand area. Select either tab to switch panels; Property remains available.
Native Scene, steps, gains, speeds, force/torque,
coverage, scoring and capture fields use the shared configuration. Edit them between flights.
The next Start also applies the newly selected regional-history switch. Roman keeps original Total NBV
with regional history off and Option A; its own labels do not enable the JWST eight-region contract.
CLI can replace a saved JWST/B selection with `--scene roman --group2-option A` in one request;
explicit `--set` edits apply last and the final combination must still be valid.
For native `run_autonomous` with a saved `--run-config`, change its scene with
`--set group1_scene_mode="roman"`; ordinary native scene flags select a fresh configuration.

The main button is **Start run**, **Pause**, or **Resume**, depending on worker state. First launch flies
automatically when ready. **Stop & keep results** saves this flight and keeps Live Isaac/GPU open.
Start again uses a new task ID and result folder in the same Dashboard or CLI root; earlier CSVs/photos
remain untouched. A short scene initialization still occurs between flights; the application/allocation
and WebRTC connection are reused. Close and reopen the session to change GPU resources or controller/model.

The separate red **Close session & release GPU** button ends the application and cancels its owned job.
It can be used without Stop first; already saved files remain, but immediate cancellation can interrupt an
in-progress capture. Isaac also has a red Close session button. Closing its application ends the worker.
Closing only the browser does not stop anything. Headless and BC batches exit after finishing as before.

### Optional Solar orbital dynamics

Select **Solar**, then **Solar orbital dynamics**. It is off by default. Its short native startup/recording
test passed, but a full orbital inspection mission has not been qualified.
The same choice is available in the BC Optimize stage; collect/train/validate inherit the selected teacher.
It adds published orbital gravity, Earth harmonics and solar radiation pressure, with Earth/Moon eclipse,
while retaining our Inspector mass, inertia, propulsion and speed limits. Control always uses target-relative
position/velocity. JWST and Roman standalone scenes do not receive these forces.

The CLI options below can be added to the PowerShell launch commands above after the CLI setup:

```text
--controller scripted --scene solar --mode headless --set solar_dynamics=true
--controller scripted --scene solar --mode webrtc --set solar_dynamics=true
--controller bc --stage optimize --scene solar --learning-set solar_dynamics=true
```

The runtime uses the published Solar v3 scientific package and data. If SpiceyPy is absent from Isaac,
it reuses the verified `attempt/runtime_deps/spiceypy` shipped in that asset (8.2.0 on the inspected server).
It installs nothing and does not replace Isaac's NumPy/SciPy. Missing or altered required inputs cause an
explicit error. Run metadata records the actual force model, epoch and input hashes; `metrics/solar_dynamics.csv`
adds external force/torque and the ephemeris sample epoch beside ordinary telemetry. SRP uses the Inspector's
actual visual body box and published reflectivity, not Group 1's separate vehicle or articulated-wing model.

A zero-orbit BC checkpoint is incompatible with an orbital flight. Train a new teacher/dataset/model with
the switch enabled; the model also checks the epoch and asset identity. Local force mathematics and a real
workstation CPU data probe passed. After fixing the adapter's v3 asset check, fresh native background-only
and orbital-force runs both completed 10 steps. Runtime metadata confirms the ephemeris updater, and
the enabled run saved 10 finite, nonzero force/torque rows in `solar_dynamics.csv`. Their delivery packages
passed 91 and 96 checks, with no failures and two skips each. This replaces the earlier scene-only check
that had not started the updater. Failed launches now expose the underlying exception and return a
nonzero status. Longer controller stability and PhysX-versus-RK4 station keeping remain unverified;
do not treat this short test as completed G3-05 acceptance.

<a id="shared-source-and-personal-outputs"></a>
## Runtime and output notes

Regional inspection uses 512 unique samples per family and requires 487 observations for the default
95% target. Its `component_clear_v2` profile requires an unobstructed authored face, camera
frame inclusion, incidence within 75 degrees and projected surface resolution <=2 cm/pixel.
The v3 scope stores a verified camera witness for every point; the regional planner and controller
share its calibrated pose, including camera roll and mounting offset. G1 assets and G2 labels stay intact.
Controls and command semantics stay shared across CLI, Dashboard and the Isaac panel. Original Total
keeps its existing navigation and measurement rules. See [regional details](SEGMENT_NBV.md).


This local guide runs the existing personal package at
/home/hzhang/jwst_inspect/autonomous/src/jwst_code. Dashboard and CLI use the same package.
After updating its code, stop and restart an existing Dashboard API.
Keep any custom output-root setting the same for startup, stop and later task commands.

New results belong to the executing account: `/data/scratch/<account>/jwst_output` by default.
Dashboard and CLI use this same root. Numerical flight results are under
`scripted/<dashboard|cli>/<headless|webrtc>/<task-id>/metrics`, or
`<policy>/flights/<dashboard|cli>/<headless|webrtc>/<task-id>/metrics` for learned policies.
BC learning stages use `bc/learning`, reusable models use `bc/model`, resource profiles use
`gpu/profiles`, and Group 2 images/handoffs use `group2/`. All are below the selected output root.
The API session remains private to its owner under `service/api`; common source does not share
another account's live controls or private history. Existing saved results remain in their original
locations. To share results, explicitly select a team-readable per-account or per-run directory owned by your
account with `--output` (or `JWST_OUTPUT_ROOT` for both entries); use that same root for later
status/history/control commands. Dashboard requires its output root to be owned by the executing account.
Saved dataset, teacher and model paths must also be readable by the executing account.

Both entries use the same configuration validation, task managers, Slurm submission and result layout.
Headless and WebRTC are flight modes within either entry. You do not need to submit `sbatch` jobs manually.
The `.sh` / `.sbatch` files and native Python workers remain internal runtime dependencies.

Shared settings live in `interface/run_config.py` and `interface/learning_requests.py`; BC training
uses the unified CLI below. `p3_train.py` provides training functions rather than a separate command.
Both entries call `interface/flight_tasks.py` and `interface/learning_tasks.py`. Use CLI named options
or `--set FIELD=JSON` for run settings, and named BC options or `--learning-set FIELD=JSON` for learning
settings; these go through the same validation as the Dashboard. `--dry-run` prints the resolved request
without submitting a job.

Use the matching package version on your computer and the workstation. The CLI does not upload source,
assets, datasets or models. Flight qualification still depends on each saved flight's result, not its
code or package checks.

The workstation also needs the fixed runtime snapshot at
`/data/groups/autonomous/runs/g3_runtime_20261003`. Dashboard and CLI select it automatically through
`interface/runtime_assets.json`; do not point normal runs back to an upstream `current` release.
It holds the JWST, Roman and Inspector assets, complete Solar inputs, and the three Group 2 capture
files (Factory renderer, label helper and schema). It does not enable a Group 2 neural perception model.
The snapshot contains 429 files, about 3.94 GB, and stays outside the Git source tree. Other accounts
on this workstation can use the same readable snapshot. Another workstation needs the matching snapshot
installed as well as the code and Python dependencies. Missing or changed files stop startup clearly.
The vehicle baseline in `interface/group1/asset_lock.json` stays unchanged for existing BC contracts;
this resource lock does not freeze the shared Isaac/Python environment or other platform services.

New Scripted flights default to **JWST / Group 1, one episode, 8,000 steps, continuous inspection on,
seed 20260904 and display stride 4**. Physics/control steps are 0.1 seconds; 8,000 steps represent
13 minutes 20 seconds of simulation, not a guaranteed wall-clock duration. Explicit saved settings
and BC teacher/model lineage can supply different values.

Ordinary single-environment Scripted and BC flights use CPU simulation and policy inference by default.
GPU rendering and the
Slurm allocation remain in place; PPO playback and BC/PPO model training still use CUDA. The commands
below select the flight default automatically. Actual devices are saved in `metrics/manifest.json`
as `runtime.simulation_device` and `runtime.policy_device`.
