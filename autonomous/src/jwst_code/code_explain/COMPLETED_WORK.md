# Group 3 — Work Completed So Far

**Local workspace audit references:** plain paths to `outputs/` or `group2_interface_revision/`
refer to records outside this package. Those records are not included in a `jwst_code` checkout;
the package documentation and source links remain clickable.

*Updated 3 October 2026*

We now have a shared flight system for Scripted, BC and PPO. Dashboard and CLI use the same flight
rules, settings, recording and GPU submission code. BC now has **five steps**, including optional
DAgger correction training.

**Scripted has passed the recorded flight checks. The small BC model has not.** The earlier full-pipeline
test ran all five BC steps, but both the original and corrected BC models flew outside the allowed
range. Later short tests checked execution and saved records, not full-flight quality. We still need
to improve the learned policy.

The current U2 integration and frozen assets are now deployed to the personal workstation on branch
`BC_V2`. Full workstation regression job 10028 after the contact-reporting fix passed 1,636 tests; earlier lifecycle fixes passed 270 targeted
checks, and the earlier Solar/launcher checks passed 170. These suites overlap and should not be added
together. Native recording and WebRTC checks are
described below. Deployment to this checkout does not mean the changes have been pushed or merged.

A short JWST WebRTC device diagnostic measured about **0.019 seconds per step** with `--device cpu`,
versus **0.464 seconds** in the earlier CUDA run. These used 100 and 200 steps respectively, with capture
off and no browser client; the CPU run also enabled profiling. This is an approximate comparison,
not an equal-length performance test. Local audit:
`../../outputs/premerge_audit_2026-10-03/read_policy_timings_compact.stdout`.

After enabling contact reporting, fresh 100-step CPU checks measured **0.00883 seconds per step**
in Headless and **0.02613 seconds per step** in WebRTC; both exited successfully. These are short
measurements under their recorded conditions, not a promised frame rate or fixed speedup.
Local audit: `../../outputs/premerge_audit_2026-10-03/read_final_profile.stdout`.

CPU is now the deployed default for Scripted/BC flight simulation and policy inference. GPU rendering,
PPO playback and BC/PPO training keep their GPU paths. The actual simulation and policy devices are
saved in `metrics/manifest.json` under `runtime`.
Dashboard-driven native job **10012** verified Pause/Resume, manual steps with the automatic counter
held fixed, a saved RT/PT manual photo, recovery back to Inspection and Stop back to an idle session.
The manual safety breach stayed recorded after recovery. Local audit:
`../../outputs/premerge_audit_2026-10-03/postfix_live/summary.json`.

Managed CLI job **10015** completed a Roman flight with **8,000 steps, 100% coverage, zero safety
violations and 0.136859 m standoff MAE**. CLI commands then started a new flight in the same Isaac
session, paused it with the step count unchanged, resumed, stopped to idle and closed the session.
Native BC/DAgger/Solar smoke checks also exited successfully; their U2 collection checks reported
**1,061 pass, 0 fail and 28 skips**. These execution checks did not change or qualify the existing BC model.
Local audits: `../../outputs/premerge_audit_2026-10-03/cli_controls/summary.json` and
`../../outputs/premerge_audit_2026-10-03/read_final_status.stdout`.

Current commands are in [How to use](../HOW_TO_USE.md). The retained integration records explain
Jonathan's command compatibility (`../../outputs/jon_command_compat_2026-10-03/RESULTS.md`),
Christian's metrics and training tools (`../../outputs/christian_integration_2026-10-03/RESULTS.md`)
and David's U2 delivery tools (`../../outputs/david_u2_integration_2026-10-03/RESULTS.md`).

A later contact-reporting fix is now deployed: Isaac Lab's CPU default disabled contact processing,
so subscribing alone could miss reports. Startup now enables it, checks the value and only then subscribes.
Failure leaves collision evidence unknown. Earlier zero collision counters do not prove the sensor worked.
Native job **10027** verified a real mesh-contact report and collision termination at row 51 after
50 normal rows. Manual/recovery checks recorded **30 contact rows and 500 native contact headers**;
safety stayed failed after returning to automatic control. A keep-out case terminated at row 548,
while a 1,600-step near-miss returned to Inspection with **1.3731 m minimum clearance** and all five
violation counts zero. These checks used actual contacts without fabricating collision flags or changing geometry.
Full regression job **10028** passed **1,636 tests** in **125.03 seconds**, with 13 Optuna warnings.
Final job **10029 passed all eight native CPU Headless cases**: JWST and Roman each with Inspection,
Hover, Abort/Return and combined maneuvers, using seeds 75–78 and 8,000 base steps plus maneuver allowances.
All **66,905 CSV rows** had contact monitoring available, with no violations, collisions, safety failures
or step gaps. JWST coverage was **97.66–98.44%**, Roman **100%**, and standoff MAE **0.048–0.126 m**.
Every requested maneuver finished. Roman kept recording coverage for **15,903 steps after reaching 100%**
with `CONTINUOUS=0`, without corridor flags or a coverage reset. This is a finite test, not an all-seed guarantee.
Local audit: `../../outputs/premerge_audit_2026-10-03/core/CONTACT_ENABLED_RESULTS.md`.

The saved Dashboard and CLI packages also passed independent U2 integrity checks: **129/0/2** and
**106/0/2** pass/fail/skip respectively. The Dashboard package includes one manual RT/PT pair.

## Team contributions in this version

The commits below credit the original work. We adapted it to the current package and shared runtime;
this does not mean the old branches or their old environments were copied over unchanged.
Output paths below are relative to `/data/scratch/<user>/jwst_output/` unless explicitly supplied.

**Jon — repeatable Scripted acceptance runs.** Source: `de836f30e82a95a77ae8e52b8066d9b52896f3d2`
(`jcirone/gate-bounded-switch`). Jon added bounded episodes and the continuous-inspection switch for
repeatable gate tests. His command style now works through [run_autonomous.py](../launchers/run_autonomous.py)
and the [batch](../sbatch/run_batch.sbatch) / [WebRTC](../sbatch/run_webrtc.sh) wrappers, using our current
physics and settings. Use the [bounded gate command](../HOW_TO_USE.md#native-bounded-mission-gate)
inside an approved GPU allocation; `CONTINUOUS=0`, `EPISODES`, `SEED`, `MAX_STEPS` and `REQUIRE_GREEN=1`
control the batch. The worker prints the output path; managed runs use `scripted/cli/` or
`scripted/dashboard/`, with `telemetry.csv`, `episodes.csv` and `gate.json` in `metrics/`. Command compatibility
passed 399 local checks; later native runs verified bounded completion and reusable ordinary sessions.
The separate completed-survey planner fix keeps coverage recording active at `CONTINUOUS=0` without
restarting the official coverage cycle. The new eight-case suite passed, including 15,903 Roman steps
after full coverage; this is not a new 100-seed reproduction of Jon's historical campaign.

**David — U2 test fixtures and readers.** Source: `dc3cf8bedb74a7bca983472346ad0c4e06ac4391`
(`u2-handoff-provisional`, [Gwen's MR !1](https://gitlab.com/gwen-sarapata/jwst_inspect-autonomous/-/merge_requests/1)).
David supplied synthetic trajectories, events and timing-fault examples for testing the Group 2 handoff.
His tool is now [u2_handoff.py](../interface/group2/u2_handoff.py), with shared checks in
[u2_validation.py](../interface/group2/u2_validation.py). From the package root,
`python -m interface.group2.u2_handoff generate --out /path/to/new-fixtures` saves those examples;
the same module's `validate` and `consume` commands check and read them. We retained that workflow and
adapted the format, then added the separate [u2_recording.py](../interface/group2/u2_recording.py)
actual-flight exporter. Its packages go under `group2/u2_handoff/scripted/` or `group2/u2_handoff/bc/`;
synthetic examples stay in the explicit `--out` folder. David's fixture suite passed 127 checks with
no failures and one receiving-acceptance skip. Native package checks also passed, but Group 2 receiving
acceptance is still open. Synthetic fault cases are never presented as actual recorded flights.

**Christian — independent metrics and PPO tools.** Sources: `f1d7360ae25cd5246d589cd8c9915a4840a90e8e`
(`ccoffrant/ab-completion`) and `216961fc60b1931952a6c3e14d14691f26ed95ba` (`ccoffrant/ppo-recovery`).
Christian supplied independent metric checks and PPO playback/training/recovery work. We adapted them
to the current environment, frozen vehicle and output layout. Run
`python -m autonomous.evaluation.coverage_validation` for the ten analytical checks; `--out` still
selects a custom folder. The code is [coverage_validation.py](../autonomous/evaluation/coverage_validation.py),
and default CSV/JSON and optional plots go to `scripted/validation/<run-id>/`.
PPO recipes/recovery live in [autonomous/ppo/](../autonomous/ppo/), with
[run_ppo_training.py](../launchers/run_ppo_training.py) for training, checkpoint continuation and a
controlled recovery test; see the [PPO commands](../HOW_TO_USE.md#ppo-training-and-interruption-recovery).
Outputs go to `ppo/training/` and `ppo/recovery_tests/`. All ten analytical checks passed; native PPO
completed two training updates and two more after explicit checkpoint resume. Forced interruption and
PPO flight quality are still unverified. His earlier `8db07b304a7957fdf62d177c067f96869f33cfcd` was
reviewed as an Isaac/PPO reference; its old environment stub was not restored.

## 1. What we can show now

| Completed part | What it gives us |
| --- | --- |
| Shared flight environment | Position, attitude, velocity, camera pointing, coverage, safety, Hover and Abort/Return. The same rules are used by the different launch methods. |
| Scripted flight | Approach the target, inspect it, hold position, retreat and return. Whole-target, mirror-only and sunshield-only inspection are available for supported Group 1 scenes. |
| Manual control | Take over a Scripted flight, move or turn the Inspector, adjust lighting, take pictures, then ask it to return to automatic inspection. |
| Records and history | Keep flight CSVs, summaries, pictures, learning curves, datasets, models and failed attempts. Dashboard can show this account's saved CLI and Dashboard results. |
| BC workflow | Search teacher settings, collect demonstrations, train, optionally run DAgger, then compare actual flights. Low training loss alone does not count as a pass. |
| PPO training | Start a training run and continue from a saved checkpoint. A small native training-and-resume test passed; flight quality is not qualified yet. |
| Cross-team integration | Use pinned Group 1 assets and Group 2 capture code. U2 adds separate synthetic fixtures and packages made from our actual flight records; these tools are now deployed. |

### Saved flight and training evidence

| Check | What actually happened |
| --- | --- |
| Scripted CLI | Completed 8,000 steps with a green gate: 97.27% whole-target coverage, 99.80% mirror coverage and 23.83% sunshield coverage. All five safety counters and the collision counter were zero. These coverage measures mean different things; see section 3. |
| BC teacher and data | The small Inspection-only test qualified its teacher and collected three accepted flights, giving 24,000 samples. |
| BC training | One model trained with early stopping. Its best validation loss was about 0.00432. |
| DAgger | One sampling flight ended at step 600 because BC left the permitted range. Its 600 valid samples were used for one retraining round. |
| Final comparison | On the same held-out seed, the teacher completed 8,000 steps with 98.44% coverage. Original BC failed at step 508; DAgger BC failed at step 652. **Neither model passed, and this trial did not show an improvement from DAgger.** |
| WebRTC controls | Pause/Resume, manual movement, return to automatic flight, manual RT/PT photos, Stop, and another Start in the same Isaac session were checked. Manual steps were counted separately; earlier records survived restart. |
| PPO continuation | Two short native training updates were followed by two more updates from the saved checkpoint. The optimizer and normalization state were restored. A forced interruption and good PPO flight performance were not tested. |
| Regression | The latest workstation suite after the contact-reporting fix passed 1,636 tests. This checks the code; it does not make a failed BC flight successful. |

Earlier checks also qualified 12 native flights covering JWST, Roman and repeated maneuvers with the
0.5 m/s inspection default. These are useful recorded cases, not a promise that every seed or every
slider setting will succeed.

The records, models and failed attempts were retained.
See workstation results and exact paths (`../../outputs/workstation_bc_v2_2026-10-03/RESULTS.md`) and
Scripted speed and maneuver checks (`../../outputs/fixed_teacher_speed_2026-10-02/RESULTS.md`).

The later U2 deployment check also verified all 429 frozen file hashes and David's synthetic fixture
package: 127 checks passed, none failed, and receiving-team acceptance was skipped because it has not
happened yet. A new Scripted headless flight saved 544 steps before we deliberately cancelled it while
checking slow execution. Its U2 package was finalized; this partial run is not a new green gate.

The new WebRTC checks displayed JWST and the starfield, accepted Pause/Resume and manual movement,
and saved manual RT/PT pairs that were opened and checked. During manual flight, its manual counter
advanced while the automatic counter stayed fixed. The final session stopped cleanly at 1,820 recorded
steps with zero safety violations, returned to idle, and then closed. Its delivery package passed
119 checks with no failures and two skips. Original operator/capture records and photo links were kept.
Starting from the already-open page also worked after an API restart.

A new managed CLI BC flight completed 100 steps; its package passed 95 checks with no failures and
two skips. Separate native checks exercised BC playback, DAgger with 100 teacher-labeled samples and
one retraining epoch, and 100-step teacher/original/corrected model comparisons. Roman flights
also saved valid packages. **These short runs check that the code and recording
work. They do not qualify a BC model or show that it completes an inspection.** See the
U2 workstation check (`../../outputs/u2_workstation_validation_2026-10-03/RESULTS.md`) for exact paths.

## 2. Where the code lives

```text
jwst_code/
├─ autonomous/
│  ├─ environment/          State, motion rules, safety, coverage and shared settings
│  ├─ controllers/          Scripted, BC and PPO actions
│  ├─ behavior_cloning/     The five BC steps, datasets, models and comparisons
│  ├─ ppo/                  PPO training settings and checkpoint recovery
│  ├─ evaluation/           CSV recording, flight metrics and independent checks
│  └─ flight_loop.py        The shared order of controls, physics and recording
├─ interface/
│  ├─ isaac/                PhysX, cameras, live controls and policy connections
│  ├─ group1/               Scene assets and Inspector settings
│  ├─ group2/               RT/PT capture, image records and U2 delivery tools
│  ├─ dashboard/            Page, API, charts and learning history
│  ├─ runtime_assets.py     Resolve and verify the frozen cross-team files
│  ├─ learning_requests.py  Shared BC request settings and checks
│  └─ task_storage.py       Shared output paths and task names
├─ gpu/                     GPU limits, measurements, reuse and Slurm jobs
├─ launchers/               CLI/API entry points and workers
├─ sbatch/                  Workstation launch scripts
└─ tests/                   Checks for the shared code and interfaces
```

The flight decisions stay in `autonomous/`. Interface modules connect those decisions to Isaac,
the page and other groups. We do not maintain a separate flight algorithm for Dashboard and CLI.

For file and function details, use [the package README](../README.md) and
[the execution guide](EXECUTION_FLOW_AI_read.md).

## 3. Scripted flight and manual control

Scripted chooses the next useful viewing position, flies there, and points the camera at the target.
The usual flow is approach → hold the inspection distance → inspect. Hover holds a real position;
Continue resumes inspection. Abort moves outward to an observation orbit; Return brings it back.

The current default speeds are **0.6 m/s approach, 0.5 m/s inspection and 0.8 m/s Abort**, with a
0.8 m/s speed ceiling. Shared checks keep the commanded speeds within the chosen ceiling.
The 0.5 m/s inspection value is a default; it is still allowed to change during teacher search.

After coverage fills up, a bounded run can continue safely until its requested budget ends.
The earlier `continue=0` planner fallback problem was addressed. Continuous mode can start another
coverage cycle while the record keeps the accumulated coverage.

### Coverage is now split clearly

| Measure | What it means |
| --- | --- |
| Whole-target coverage | How many planned viewing directions around the target have been covered. |
| Mirror coverage | How much of the labeled mirror surface has been viewed according to our geometry and visibility checks. |
| Sunshield coverage | The same surface check for the labeled sunshield. |

All three can be saved together. They are **not interchangeable**, so 97% whole-target coverage does
not mean that 97% of each surface was inspected. They are also not coverage measured by a trained
image model.

The chosen inspection target controls the main coverage display and curve. The CSV retains
`unique_coverage_fraction`, `mirror_coverage_fraction` and `sunshield_coverage_fraction`,
along with the selected target. BC currently uses whole-target inspection.

The established whole-target success rule checks more than 95% accumulated coverage, no safety
violations, and completion of all accepted Abort maneuvers. A score alone is not a pass.
Mirror-only and sunshield-only runs do not yet have a separate agreed pass threshold; their
formal gate is marked not applicable.

### Manual control

- A movement click keeps that direction active until another command or Brake. Turning uses hold
  and release. Losing control focus or the command heartbeat clears the movement.
- Up moves closer to the target; Down moves farther away. Forward/back and left/right use the
  plane set when control is taken over. Turning the camera does not silently change those axes.
- The Inspector and its mounted camera turn together. Lighting and one-shot capture are also available.
- Manual steps go into the CSV and their own counter. They do not use up the automatic step budget.
  The automatic recovery flight does use that budget.
- Entering the keep-out area or making contact during manual control is recorded as a safety failure.
  The system does not erase that failure when automatic control resumes.
- Resume automatic first brakes and returns toward the observation orbit, then resumes inspection.
  It moves through physics rather than teleporting. Recovery from every possible deep collision is
  not guaranteed, and hard range/invalid-state limits still apply.

Manual assistance is marked in the record. It is not silently admitted as a normal Scripted teacher
demonstration. BC collection and DAgger sampling remain automatic.

## 4. What the flight records tell us

`telemetry.csv` keeps the step-by-step record. `episodes.csv` summarizes each flight.
The output also keeps parameters, events, logs and gate results where applicable.

The records cover position and velocity, distance and pointing errors, coverage, safety flags,
Hover/Abort activity, manual/automatic steps, scores and control effort. Collision information is
recorded when the native physics path provides it; unavailable information is not invented.

Stopping saves the completed part of the flight. A stopped or manually assisted flight is not
automatically labeled a successful autonomous run. Failed flights remain available for diagnosis.

Christian's independent coverage and trajectory checks have also been adapted. They save a separate
report and plots under `scripted/validation/`. These are useful checks of the calculations,
not replacement flight evidence or an extra green gate.

## 5. Scenes, Inspector and frozen assets

We support the Simple test scene and Group 1's JWST, Roman and Solar scenes.
**JWST v2, Roman v3 and the current Inspector are pinned**, so a later upstream update does not
silently replace the files used by our project.

The Inspector now uses the reviewed **162.10 kg** asset, including its mass, inertia, center of mass,
collision geometry and camera settings. Our controller keeps its own force/torque limits and safety
rules; the current limits are 8 N and 6 N·m. The defaults were retuned and flight-tested for this setup.

The freeze now includes the consumed geometry, textures, starfield, Solar inputs and Group 2
Factory/label/schema files. The workstation snapshot is:

```text
/data/groups/autonomous/runs/g3_runtime_20261003/
```

The snapshot contains 429 pinned files; all 429 passed the latest workstation hash check.
Hash checks catch changes or missing files.
Moving the same assets into this snapshot preserves the existing physical identity used to check
BC teachers and models. Deliberately changing the assets later still requires review and validation.

JWST and Roman keep our existing zero-orbital-gravity flight setup. Solar has an optional adapter
for the reviewed Group 1 orbital inputs and forces; it is off by default. This does **not** mean
the G3-05 independent RK4 comparison and its full acceptance criteria are complete.
The Solar adapter was still checking an old asset field. We fixed it, then ran two fresh native checks:
10 steps with the background updater and 10 with orbital forces enabled. Both completed; only the second
saved external force/torque values, and those values were finite and nonzero. Their delivery checks passed.
The earlier scene-only test was not proof of working star-system playback. These new short checks verify
the connection; they do not prove a stable full orbital mission or finish G3-05.

Details: runtime asset freeze (`../../outputs/runtime_asset_freeze_2026-10-03/RESULTS.md`).

## 6. Pictures and Group 2 delivery

Automatic capture saves paired RT/PT pictures at the chosen cadence. Manual capture saves one pair
when requested, together with its time, pose and flight information. The two archives are separate.
JWST lighting and the starfield were adjusted so the target can be seen; the tested low-sample PT
preview can still look noisy.

Pictures and numerical flight CSVs have different jobs. The pictures go to Group 2; our CSVs describe
what the vehicle actually did. Current Scripted and BC control still use simulator state.
We have **not** connected a camera-derived pose estimate to the flight controller.

### U2: two different kinds of package

David's tool creates **synthetic examples** for testing trajectory, event and timing readers.
We kept its `generate`, `validate` and `consume` commands and tightened its checks.
New synthetic packages are v0.2-provisional; the original v0.1 fixtures remain readable.
They use a simple stand-in simulation and are not evidence of a real Isaac flight.

Our new recorder instead packages **the actual flight**: original numerical records, configuration,
true states, controller inputs, requested/applied actions, events and source metadata.
BC also records the real model input. DAgger teacher labels are kept separately from the actions BC
actually executed. The recorder watches the existing loop; it does not choose a second action or
change the physics.

Packages include file hashes and standalone validation/reading tools. Photo and model references point
to their original files; pictures and model weights are not copied into every package. Access to those
files and normal image-retention rules still matter.

**U2 is now deployed and has recorded native Scripted, BC and DAgger flights.** Cleanly stopped flights
keep their valid prefix; BC packages keep model inputs, and DAgger keeps teacher labels in their own file.
Finalization now waits for the original flight, operator and capture records to finish before copying and
hashing them. David's synthetic checks passed too. These checks do not mean Group 2 has accepted the
delivery or that a stopped flight passed its mission. See
integration details (`../../outputs/david_u2_integration_2026-10-03/RESULTS.md`)
and workstation checks (`../../outputs/u2_workstation_validation_2026-10-03/RESULTS.md`).

## 7. Dashboard, Isaac and CLI controls

Dashboard and Isaac use the same live control state. Start, Pause/Resume, Hover/Continue,
Abort/Return, manual control and capture act on the same flight.

For an ordinary live session, **Stop & keep results ends the flight and saves it while Isaac stays
open**. Another Start can begin a new flight. **Close session & release GPU** ends the session and
releases its GPU job. Closing a browser tab by itself does not do that.

Headless jobs and automated learning stages exit after their work. Jonathan's bounded WebRTC gate
commands also exit after their report; that special acceptance-test behavior does not change the
ordinary live Dashboard session.

Each BC stage has a start button, Cancel job, progress and history. Saved CLI results are visible too,
when Dashboard is connected to the same account's result root. A previous teacher, dataset or model
can be selected as the input to a later step. Running stages separately does not discard their records.

Scripted and BC history now show **Flight delivery packages** with their actual paths and status.
“Saved” means the package was finalized, not that the flight passed. When an active CLI flight is opened,
the page also loads its submitted settings. The angular-speed control now rounds its display properly
instead of showing a floating-point value just below 10.
Saved runs now include CLI flights for the selected policy. Opening BC no longer labels a Scripted
history result as a BC flight. Failed launches also show the real error and report failure to the caller.
Twelve browser-code tests passed, and the live BC page showed the correct saved 100-step CLI flight.

The page can recover its request token after an API restart. Token recovery is a page/API connection
issue; it does not mean a completed GPU measurement must be repeated.

## 8. Launching, GPU jobs and output folders

Dashboard and CLI share GPU preparation and Slurm submission. A suitable measurement is reused while
valid. Changes to the actual workload, GPU request or relevant runtime code/assets can require another
measurement; a wording-only page change should not. Reuse still leaves queue time and Isaac startup.

Both Scripted and BC use the workstation's Isaac Python 3.12 environment. In the latest check Optuna
was already there; missing learning packages were installed in Haibin's personal Python 3.12 package
directory. That personal install does not install them for every teammate. The documented dependency
setup or an administrator's shared install is needed for another account.

The default workstation layout is:

```text
/data/scratch/<user>/jwst_output/
├─ scripted/
│  ├─ dashboard/{headless,webrtc}/<flight-id>/metrics/
│  ├─ cli/{headless,webrtc}/<flight-id>/metrics/
│  └─ validation/<check-id>/             Independent metric checks
├─ bc/
│  ├─ learning/<task-id>/
│  │  ├─ optimize/
│  │  ├─ collect/dataset/
│  │  ├─ train/candidates/
│  │  ├─ dagger/round_01/
│  │  │  ├─ flights/
│  │  │  ├─ dataset/                    New teacher-labeled samples
│  │  │  ├─ training_dataset/           Combined data used for retraining
│  │  │  └─ round_model/
│  │  └─ validate/
│  ├─ model/<model-id>/                 Saved final model bundles
│  └─ flights/{dashboard,cli}/{headless,webrtc}/<flight-id>/metrics/
├─ ppo/
│  ├─ training/<task-id>/
│  ├─ recovery_tests/<task-id>/
│  └─ flights/{dashboard,cli}/{headless,webrtc}/<flight-id>/metrics/
├─ group2/
│  ├─ auto_capture/<scripted-flight-id>/
│  ├─ manual_capture/<scripted-flight-id>/
│  └─ u2_handoff/{scripted,bc}/<task-id>/  Actual flight delivery packages
├─ gpu/profiles/
└─ service/api/
```

A saved model bundle includes weights and the configuration/teacher/data references needed to use it.
Keep the whole bundle. **Being saved in `bc/model/` does not mean the model passed flight validation.**
Older result directories remain readable; this layout did not delete them.

Jonathan's historical bounded-flight command style is supported through the shared launcher.
Christian's metric checker and PPO train/resume tools have separate entry points. These additions
reuse the current environment rather than creating another Scripted implementation.

Use [HOW_TO_USE](../HOW_TO_USE.md) for commands, dependencies, stopping jobs and finding results.

## 9. BC: what the five steps do

BC means learning to copy a teacher's actions. Our teacher is the current Scripted controller.
The four flight scenarios are Inspection, Hover/Continue, Abort/Return and Combined.
They share one trained policy; they are not four separate networks.

| Step | What happens |
| --- | --- |
| 1. Optimize parameters | Optuna tries joint settings for the 14 Scripted search parameters. One set contains all of them and is tested on every selected scenario. A teacher must pass the fixed checks before its flight time is compared. One requested set only checks the starting values. |
| 2. Collect demonstrations | Freeze the chosen teacher settings and fly fresh seeds. Keep admitted teacher flights for the dataset, with balanced scenario counts. Some flights include small force disturbances to collect recovery examples. |
| 3. Train | Train a small neural network to copy the teacher. AutoML is on by default and searches learning rate, network width/depth, batch size, history length and weight decay. It can be turned off to train one configured model. |
| 4. DAgger — optional | Let BC visit its own states, ask Scripted what action it would take there, add those labeled samples, and retrain. This is off by default. |
| 5. Validate flight | Fly the teacher and candidate models on matching fresh cases. After model selection, use separate held-out assessment seeds. Reject unsafe or unqualified models even if their training loss is low. |

Teacher search compares completion times only among qualified candidates, balancing the worst case
and the average across selected scenarios. It also checks the chosen teacher on fresh seeds.
It does not choose four unrelated best teachers and mix their commands.

Collection disturbances are deliberately small: up to 5% of force capacity, in short 20-step bursts,
with clean recovery gaps and a cap on affected inspection steps. The training label is always the
teacher's correct action; action history reflects what was actually commanded, including the disturbance.

### What are X, Y and loss?

**X is what the BC model knows when it chooses an action.** One time frame has 44 values:

| Part | Values | Meaning |
| --- | ---: | --- |
| Current observation | 18 | Relative position, attitude, linear/angular velocity and task information such as distance, speed, coverage and Abort state. |
| Mission phase | 8 | Which phase is active. These are phase indicators, not eight scenario types. |
| Guidance | 12 | Where to move, where to point, the orbit-plane direction and the error from a requested Hover position. |
| Previous command | 6 | The previous command sent to physics, including any collection disturbance. |
| Total per frame | **44** | Several recent frames can be joined into one input. Four frames give 176 values. |

**Y is the teacher's six action values:** three forces and three torques, scaled to the model's
normalized action range. They do not directly set the next position. The physics engine applies
the force/torque limits and advances the vehicle.

The training loss is **MSE**, the average squared difference between the model's six predicted actions
and the teacher's six labels. A small loss means the actions match well on those samples.
It does not prove the model will stay on its route when its own small errors add up.

The previous-command input is not the measured force after the actuator applies its limits.
The training data is stored as prepared arrays, not made by giving the network every CSV column.
Whole flights/seeds are split between training, validation and testing, and normalization is learned
from training data only. The current teacher action is not included in X.

Hover and Abort are explicit mission commands in both collection and validation. The network learns
how to respond to those commands; it does not guess when damage happens or invent an Abort request.

### Why DAgger, and where does Scripted enter?

Ordinary BC can drift into a position or velocity it rarely saw in the teacher demonstrations.
DAgger adds examples from **those states BC actually reaches**.

At each sampling step, BC chooses the action that moves the vehicle. At that same state, Scripted
provides a separate answer: “This is the action I would use here.” That answer is saved as the training
label. **Scripted does not take control of the sampling flight.**

After the assigned sampling flights finish, the new valid samples are combined with the existing
training data and the model is trained again. Validation and test flights stay separate.

For example, **2 rounds, 4 episodes per round, 20 epochs** means:

1. BC flies four episodes. During each flight, Scripted supplies labels for the states BC visits.
2. Add those examples and retrain for up to 20 passes through the training data.
3. The updated BC flies four more episodes, again with Scripted labeling its visited states.
4. Add the new examples and retrain again. Then continue to Step 5.

A round is one sampling-and-retraining cycle. Episodes per round is the number of sampling flights
before that retraining. Epochs controls the passes through the training data, not more flights.

If a flight hits a safety limit early, its valid pre-termination samples may still be used.
The next episode restarts normally. A crash with no valid data is not counted as a useful demonstration.
DAgger stops after the requested rounds; it does not retry forever or promise improvement.
The original BC and the last completed corrected model are both kept.

### Counts stay aligned with the selected scenarios

If N scenarios are selected, collection, DAgger sampling and assessment totals use multiples of N:
1, 2, 3… for one scenario; 4, 8, 12… for all four. Dashboard adjusts the controls and CLI checks the
same rule. Later stages use the scenarios stored with their selected input artifact.

DAgger has separate controls for rounds, episodes per round and training epochs. The default is one
round and one sampling flight per selected scenario, with up to 100 retraining epochs.
The small workstation test deliberately used only one Inspection flight and 20 epochs.

## 10. What is still unfinished

- **A BC model that passes the flight checks.** More data, better training and further measured DAgger
  trials may help. That full-pipeline test gives us a working loop and useful failure records, not a qualified model.
- **PPO flight quality and interruption recovery evidence.** Small training and explicit checkpoint
  continuation work; a controlled interruption test and a well-trained flight policy still need validation.
- **Group 2 receiving acceptance.** The U2 tools are deployed and native recording has been exercised.
  The receiving team still needs to check that the delivered records meet its needs.
- **Perception-driven control and anomaly targeting.** Current flights use simulator state; camera-based
  pose/velocity, damage localization and the resulting closed-loop behavior are not complete.
- **Agreed region-only acceptance and G3-05 dynamics evidence.** Region metrics and an optional Solar
  force adapter exist, and Solar passed short native checks in both modes. Longer controller stability,
  the full dynamics comparison and regional acceptance remain separate from the whole-target gate.

For ticket-by-ticket status, use [Completed work task mapping](COMPLETED_WORK_TASK_MAPPING.md).
