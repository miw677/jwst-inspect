# JWST Autonomous Inspection

**Group 2 outputs:** choose A, B or both before the run (`--group2-option A|B|both`, shared
`capture.option=optionA|optionB|both`); A is the default. Automatic and manual images follow the selection.
Only selected `group2/optionA` / `group2/optionB` roots are created. A contains `frames.csv`, camera
`labels.csv` and enabled U2 handoffs; B contains `pairs.csv` and semantic GT for JWST/Solar. With both,
one capture supplies both directories. Manual photos use `step_<step>_<capture-id>/` in each selected root.
Older wide `flight_data.csv` archives remain readable; their descriptions below are legacy contracts.
Output organization does not enable neural navigation. See [the delivery contract](interface/group2/README.md) and, for producing and reading Option A/B deliveries and the pose conventions, [Group 2 deliveries](interface/group2/GROUP2_DELIVERIES.md).

**Inspection modes:** original **Total NBV** is retained. **Segment NBV** checks selected components
one at a time, with every new command starting fresh regional coverage at zero. Eligible single-Inspector
Scripted flights can switch repeatedly in either direction without resetting episode or overall coverage.
Eight-family historical statistics are separately opt-in. With both regional tasks and history disabled,
Total loads no regional geometry or candidates. `autonomous/environment/regional_inspection.py` owns
the optional observer/planner lifecycle; `autonomous/evaluation/regional_metrics.py` owns regional
evidence and gate evaluation. Original Total navigation, safety and evaluation remain shared.
See [mode controls, output columns and Factory GT](SEGMENT_NBV.md) for the current contract and limits.
Regional inspection uses 512 distinct same-family exterior samples, each with a verified clear
camera witness. The angle limit is 75 degrees and the projected resolution limit is 2 cm/pixel.
NBV uses those witnesses and the regional controller executes the same calibrated camera pose.
Near the fixed-up pointing singularity, regional guidance uses the actual camera attitude as a stable
roll reference. View ranking caps gain at the observations still needed for the requested threshold;
the actual coverage ledger continues to count every distinct visible sample.
Full occlusion geometry, original Total, motion limits and the 95% target are unchanged.
Roman retains original Total NBV; its separate semantic labels are not the JWST eight-family contract.
A new Live Start uses the new regional-history selection. CLI scene and image-delivery overrides are
resolved together before final compatibility checks; explicit saved physical values remain validated.

**GitLab team edition:** the local `jwst_code` folder has its own source and startup guide.

**Local workspace audit references:** plain paths to `outputs/` or `group2_interface_revision/`
refer to records outside this package. Those records are not included in a `jwst_code` checkout;
the package documentation and source links remain clickable.

The CLI fallback source remains /data/groups/autonomous/jwst_inspect/autonomous/src/jwst_code.
This local [startup guide](HOW_TO_USE.md#11-start-dashboard) explicitly uses hzhang's personal
workstation checkout by default; edit `$project` to select a different server code directory.
Use direct SSH commands in Windows PowerShell. The existing [server launcher](sbatch/run_dashboard.sh)
displays queue progress and the browser URL; connect the SSH tunnel after it reports Ready.
Startup and [shutdown](HOW_TO_USE.md#stop-dashboard) are complete copyable blocks;
[CLI setup](HOW_TO_USE.md#21-start-using-the-cli) is beside the CLI commands.
Results still belong to the executing account under /data/scratch/<account>/jwst_output.
See [runtime and output notes](HOW_TO_USE.md#runtime-and-output-notes) for the remaining details.

Group 3's autonomous spacecraft inspection package. It brings together the inspection environment,
flight policies, Isaac simulation, other teams' assets and a Dashboard for running and observing flights.

For a short teammate summary, see [Completed work](code_explain/COMPLETED_WORK.md).
Current commands are in [How to use](HOW_TO_USE.md); the [execution guide](code_explain/EXECUTION_FLOW_AI_read.md)
and [Group 2 interface guide](interface/group2/README.md) explain the shared runtime and delivery files.

Native boundary and recovery evidence lives in [tests/native_c5](tests/native_c5/README.md).
Its test-only runner injects paired velocity faults during Approach and Inspection without changing
the production controller or safety limits; shared flight records and the test scope are linked there.

Dashboard, standalone headless and WebRTC share Scripted defaults: JWST / Group 1, 8,000 control steps,
one episode and the same flight/scoring parameters. `run_autonomous.py` exposes all editable flight controls
and validates them through `run_config.apply_to_args()` before Isaac starts. Both shell wrappers
forward terminal options; GPU resources are selected at the Slurm allocation boundary. Headless forces
display off and preserves numerical output. Shared `gpu/` management prepares measured plans
automatically for new workstation batch jobs; scheduler refusals retain their reason. See
[terminal arguments](HOW_TO_USE.md#41-terminal-parameter-options) for PowerShell examples and units.

Single-environment Scripted and BC flights now default to CPU simulation and policy inference in both
Headless and WebRTC. Rendering still uses the GPU, and managed launches still use Slurm GPU allocations.
PPO playback and BC/PPO training retain CUDA. An explicit native device choice is respected.
`metrics/manifest.json` records the actual `runtime.simulation_device` and `runtime.policy_device`.

Native and managed CLI share `--continuous [1|0|true|false]` and `--no-continuous`. Explicit
`--episodes`, `--seed`, `--max-steps` and continuous options override saved JSON; omitted values retain
the saved settings, and `--set` edits apply last. Both shell wrappers support `CONTINUOUS=0|1` and
preserve saved episode/seed/step settings when the corresponding environment variables are omitted.
Native `--require-green` preserves its gate request with saved JSON, finishes the episode batch and
closes Isaac, including WebRTC; manual takeover is disabled for that gate. Ordinary Live sessions
remain reusable. See the [bounded gate example](HOW_TO_USE.md#native-bounded-mission-gate) for the
allocation prerequisites and native diagnostic options. This restores command compatibility with
Jonathan's workflow while using the current scene, physics and controller settings.

JWST has a static inspection lighting preset in `interface/group1/group1_scene/jwst_scene.usda`:
six soft fill directions with authored reference intensity 30000, the existing Sun at 66050 and the star dome at 2000.
CLI and Dashboard share directional defaults: **+X 1.75x, -X 1x, +Y 2x, -Y 1.75x, +Z 1.75x, -Z 2x**.
Restore default lighting restores this mix; the all-fill control sets a common factor relative to 30000.
The six fill emitters use `visibleInPrimaryRay = false`: they illuminate JWST without drawing disks
in RT/PT camera backgrounds. The brighter default keeps their original shadow softness.
CLI and Dashboard support one common fill setting plus independent values for any subset of the six
directions. Uniform changes set all six; directional fields override that baseline when supplied together.
The Dashboard shows mixed values and individual brightness, and Reset restores the startup preset.
The stars are visible but contribute no diffuse/specular illumination; the Inspector lamps use our pinned photometric baseline.
These are renderer settings for visual inspection, not a calibrated space-lighting model. They apply only to
JWST, with shared flight physics and camera geometry unchanged. Native RT/PT and WebRTC checks are recorded in
`outputs/jwst_lighting_2026-10-01/RESULTS.md` at the workspace root.

CLI and Dashboard use the same selected `group2/{optionA,optionB}/auto_capture/<run-id>/` layout
in the output root. Retention counts archived episodes across runs, separately for each capture cadence.

GPU resource samples use an explicit run ID so the native launcher's output and the completion check
both use the sample's `metrics/status.json`. Sample recordings stay separate from production results.

Scripted and BC share the browser request helper. An explicit token-denial response refreshes the token
and retries the request once; network failures and other errors are not automatically resubmitted.

BC dependencies are checked before resource measurements and again at the standalone workflow entry.
The complete AutoML setup declares Optuna 4.5.0 and scikit-learn 1.9.1, including compatible dependencies
from the shared environment or optional personal scratch loaded after the existing Isaac packages.
Scripted and BC use the same Isaac Python; another Python minor version's packages are not interchangeable.
Dashboard and CLI record actual runtime versions. GPU
measurements track execution sources and current-stage settings, independently of page text/styles
and unrelated-stage settings. Only effective account limits, not the shared policy revision, affect reuse;
fresh matching evidence still passes the live plan checker before submission. See
[one-time learning dependency setup](HOW_TO_USE.md#learning-dependencies).

Ordinary flight scoring starts on the first Inspection step. Initial Approach/Hold steps score zero unless
a safety rule is broken; coverage, effort, images and telemetry are still recorded. Scoring stays enabled
after inspection starts, including later drift, and resets for each new episode.

Maneuver scoring is shared by Dashboard Live and headless runs. Hover, Hover → Inspection, Abort and
Abort → Inspection each have an independent failure amount (-50 to 0) and success amount (0 to 50),
defaulting to -10 / +10. The core settles each accepted request once; ordinary maneuver steps score only
safety violations while retaining coverage and effort measurements. See the
[execution guide](code_explain/EXECUTION_FLOW_AI_read.md#27-one-time-maneuver-outcomes-and-scoring) for completion rules.

Dashboard score plots use a fixed -20 to +20 Detail range, plus Full range and step-value readouts. Display scaling does not change
rewards, CSV values or cumulative scores; the shared chart renderer lives in `dashboard_static/charts.js`.

BC collection balances clean and recovery demonstrations within each scenario family (rounded across families
for small episode counts). Recovery flights use seeded 20-step force bursts during stable Inspection only:
5% of the available thrust norm, at most 5% of inspection steps, at least 100 clean steps between bursts.
The teacher action remains the supervised label; the command actually sent to the actuator stays in telemetry.
Episode metadata records actual bursts, including zero-burst cases. Flight admission rules are unchanged.
This is perturbed teacher collection. Optional DAgger is a separate stage, described below.

Each BC result panel has its own persistent history selector. The workstation API reads the account's
Dashboard and CLI default roots, marks their source, and preserves task/teacher/dataset/model provenance.
Viewing results or logs starts no flight. Failed development comparisons remain readable and are labelled
separately from final assessments. Additional roots can be registered through `JWST_LEARNING_HISTORY_ROOTS`
(OS path separator); only account-owned managed records are read. Original outputs stay in place.

## BC five-stage workflow and output layout (2026-10-03)

Both Dashboard and CLI use optimize → collect → train → optional DAgger → validate. Stage 3 AutoML is
on by default; disabling it trains one configuration. DAgger is on by default (3 rounds × 96 flights). The pipeline toggle and
Stage 4 toggle share one setting; independently launching Stage 4 always executes it.

Flight counts follow the effective families: collection weights Viewpoints twice (default 192 = 48 Inspection /
48 Hover / Abort / 96 Viewpoints, 24 of them mixed), DAgger sampling (default 96 per round) and assessment
(default 48) weight each family once, and totals move in steps of the weight sum up to 256. Saved
teacher/dataset/model lineage controls independent later stages. Collection needs at least three seed episodes
for the data split. Fewer families keep the default count per weight unit. Dashboard shows the actual
remaining-pipeline allocation before submission; CLI prints the same plan and rejects counts off the step.
DAgger has independent rounds (1–10), flights per round, and maximum epochs per round (1–500,
default 100, `--dagger-epochs`). Stage 3 `--epochs` does not set DAgger's training budget.

`p4_dagger.py` collects teacher-labelled states from actual BC rollouts and retrains one chosen model per
round. Its labels come from the memoryless teacher; the BC command that flew stays in telemetry. It
preserves finite pre-termination samples from failed flights,
and leaves safety termination active. New seeds go only into training; original validation/test splits
remain frozen. Stage 5 still flies the original BC, corrected BC and teacher on identical fresh cases when
DAgger lineage exists; the Dashboard shows the teacher and corrected BC. Training/refinement completion alone never means the model passed flight gates.

`TaskStorage` owns the new common `jwst_output/` root: Scripted CSVs under `scripted/<entrypoint>/<mode>`,
BC stages under `bc/learning`, saved model bundles under `bc/model`, BC playback under `bc/flights`,
Scripted images under selected `group2/{optionA,optionB}/auto_capture` and `manual_capture` roots, resource profiles under
`gpu/profiles`, API metadata under `service/api`. Historical roots are read in place; no result migration
or deletion is performed. See HOW_TO_USE for expanded paths, CLI flags and qualification status.

## Flight delivery packages for Group 2 (2026-10-03)

U2 recording is optional and defaults off. Select **Export U2 handoff package** in Dashboard or pass
`--u2-handoff` in CLI before starting. When enabled, ordinary Scripted and BC flights write a package under
`group2/optionA/u2_handoff/{scripted,bc}/<run-id>/` with A or both selected. BC validation, model-selection flights and DAgger sampling
retain their stage/round/case folders beneath the learning task's BC delivery root. Each package contains
the original flight CSV/configuration/result copies, continuous state/input/action/event streams, source
identity, and a photo index. BC adds checkpoint identity and the actual encoded model inputs; DAgger stores
the Scripted teacher's labels separately from the BC actions that actually flew. Training epochs and
internal Scripted teacher searches/collection do not create additional delivery packages.

New native v2 packages fill valid `receipt_time_s` values with their acquisition time and declare
`sensor_latency_modelled=false`; no sensor delay or dropout is added to the flight. Legacy native v1
packages remain readable. The October 4 opt-in/timing validation below records the personal workstation's
`BC_V2` checkout at that time; it is historical evidence rather than current Git submission status.

This is passive recording shared by Dashboard and CLI. It does not change policy, safety, timing budgets,
training data selection or original output locations. Images are external references, not copied into the
package; flights without capture are marked accordingly. Group 2 must have access to those image paths.
Raw truth and teacher labels are offline labels, not permission to feed ground truth to a perception model.

David Trott's [MR !1](https://gitlab.com/gwen-sarapata/jwst_inspect-autonomous/-/merge_requests/1),
commit `dc3cf8bedb74a7bca983472346ad0c4e06ac4391`, supplies the separate synthetic temporal-fixture
workflow. Its `generate`, `validate` and `consume` commands remain available; native flight packages use
their own schema and validator. Synthetic faults are never injected into ordinary flights by this export.
See [Group 2 interface guide](interface/group2/README.md) for files and receiver commands. This integration
was validated in the then-current personal workstation checkout on `BC_V2`. The workstation regression passed 1,609 tests;
David's synthetic fixture validator reported 127 passes, no failures and one receiving-acceptance skip.
All 429 frozen runtime files passed their hash checks. Follow-up lifecycle fixes passed 270 targeted
workstation tests; the final Solar/launcher checks passed 170 targeted tests. Native WebRTC recording now
passes the package validator with the original operator,
capture and photo references intact. Managed CLI BC, ordinary native BC, one short DAgger collection and
retraining round, paired model comparisons, and Roman runs also passed their delivery
checks. These 100-step checks verify execution and records, not BC flight qualification or full coverage.
Group 2 receiving acceptance is still pending.

The Dashboard's Scripted and BC history views show **Flight delivery packages**, including each package's
actual path and recording/finalization status. Saved means the package was finalized; it does not mean
the flight passed its gate. See workstation delivery checks (`../outputs/u2_workstation_validation_2026-10-03/RESULTS.md`)
for the separate format and native runtime results.

## Qualify a change before a merge request

`python -m launchers.run_qualify --level 3` runs the team's acceptance recipe on this checkout (the test suite,
the unified CLI driven as a member would, the nine gate flights compared with the recorded baseline hashes in
`qualify/baseline.json`, one smoke per optional capability or alternative configuration, and the capture smoke that
flies the Group 2 image path once under an output root of its own, so a running learning job does not block it) and
writes `latest.json` and a summary; the small files are published to
`/data/groups/autonomous/runs/qualify/<head>/`. A merge request links that folder. `--campaign <name>` measures one
capability at the gate's scale and `--u2-export <scene>` assembles a trajectory dataset for Group 2.
See `qualify/README.md` and HOW_TO_USE.md section 2.10. The lanes and QOS of the tool's jobs are operator settings
(`JWST_QUALIFY_BATCH_PARTITION`, `JWST_QUALIFY_TESTS_PARTITION`, `JWST_JOB_QOS`, 2026-11-04; `qualify/README.md` "Lanes and QOS").

## Qualification and the Group 2 path (2026-10-16 to 2026-10-19)

Fourteen merge requests landed on `main` between `3ad89ae` and `8f0e083`, each qualified GREEN on its own head before the
merge. The baseline moved to `baseline-2026-10-16` on `3ad89ae`. The qualification tool gained `--u2-export <scene>`
(the gate's seeds as a trajectory dataset for Group 2), nine regional campaigns (`segment-all`, `segment-<family>`)
with regional metrics, a submit-cap retry, a flight wrapper that restarts a requeued flight clean, one recorded re-fly
after an Isaac startup abort, and the capture smoke at the end of level 3 (a streamed flight through the CLI, both
delivery exports and the three shipped validators). On the Group 2 side the live archive's `manifest.json` names the
scene contract by digest (dense captures no longer slow down with every saved pair), `portable_paths` also reduces
paths embedded in strings and keys, the U2 package copies flight records path-portable with `source_sha256`, and a
session close on a running worker is latched and stopped cooperatively instead of cancelled, with the CLI's `--wait`
returning when the worker has left. `default_output_root` falls back to `output/` on a Linux machine without
`/data/scratch`. `interface/group2/GROUP2_DELIVERIES.md` gained "Run it yourself from the shared clone".

**Baseline of record, 2026-10-21.** Phase 4 re-flew everything merged since 2026-10-06 on the final head `8f0e083`: the full
100-seed gate on both scenes byte-identical to `baseline-2026-10-16` for all 200 flights with every smoke green (driver 22129),
the eight capability campaigns, the nine regional campaigns and the three trajectory datasets matching their earlier
measurements. The baseline moved to `baseline-2026-10-20` on `8f0e083` (`decisions.md`, 2026-10-21); `qualify/baseline.json`
points at `/data/groups/autonomous/runs/qualify/8f0e083/`, which is also the campaigns' reference-run folder.

## New version contributions

This version adapts the following teammates' work to the current package. These are their original
source commits, not new integration commits or a claim that their branches were merged unchanged.

| Contributor | Source commits | What was brought into this version |
| --- | --- | --- |
| Jonathan Cirone (Jon) | `de836f3` | Bounded Scripted gate runs, `CONTINUOUS` command compatibility, and exit after an automated gate run. Ordinary interactive sessions still allow another Start. |
| David Trott | `dc3cf8be` | Synthetic U2 trajectory/event and timing-fault fixtures, with generate/validate/consume commands. The actual-flight exporter is a separate extension added during integration. |
| Christian Coffrant | `f1d7360`, `216961f`; earlier reference `8db07b3` | Independent coverage/trajectory checks and adapted PPO playback, training and checkpoint recovery. The older Isaac task stub was not copied back. |

See [Team contributions in this version](code_explain/COMPLETED_WORK.md#team-contributions-in-this-version)
for code locations, commands, output folders and what has actually been tested.

## 1. What the package currently does

| Area       | Current capability                                                                                                                      |
| ---------- | --------------------------------------------------------------------------------------------------------------------------------------- |
| Inspection | Approach, standoff inspection, next-best-view (NBV) planning, 6-Dof, attitude control, safety checks and abort handling.                |
| Policies   | Scripted control, compatible saved PPO inference, and BC inference with a checkpoint trained by this package. |
| Learning   | Optuna TPE teacher search, safe varied demonstrations, BC AutoML and separate final flight tests. |
| Scenes     | Simple, JWST, Roman v3 or Solar (JWST plus solar system), using the same inspection environment.                                        |
| Dashboard  | Shared flight controls/telemetry/WebRTC, plus a five-stage BC workbench with independent jobs, artifact reuse, visible progress and cancellation. |
| Imaging    | Capture paired real-time (RT) and path-traced (PT) images through Group 2's Factory integration; save images and state/camera metadata. |
| Evaluation | Record step telemetry, episode metrics, coverage cycles, safety events and configured benchmark checks.                                 |

**Current boundaries:** policy observations come from physical ground truth. Capturing images does not yet
make flight decisions image-driven. Whole-target coverage uses sampled viewing directions. Mirror/sunshield metrics additionally measure
sampled geometric visibility with occlusion; they do not establish image quality or perception accuracy.
PPO training and explicit checkpoint continuation passed a small native GPU check; controlled interruption
and trained-policy flight quality remain separate checks. The October 3 native BC run qualified its teacher,
collected demonstrations, trained and completed one DAgger round. Its final BC flights failed the safety/coverage
qualification: low action-prediction loss did not produce a stable closed-loop policy. This retained smoke-test
model must not be described as flight-qualified. See [parameter optimization and BC usage](HOW_TO_USE.md#parameter-optimization-and-bc).

## Independent validation and PPO training

Christian's analytical validator runs with `python -m autonomous.evaluation.coverage_validation`;
`--out` retains his explicit output-directory interface. Results default to
`jwst_output/scripted/validation/<run-id>/`, including numerical evidence and optional plots.
It checks direction coverage and trajectory arithmetic, not native flight success or region-image quality.

`launchers/run_ppo_training.py` submits new PPO training, continuation from an explicit checkpoint,
or a controlled interruption/resume check through the existing Slurm/GPU-plan manager.
`autonomous/ppo/training_config.py` owns the recipe, `autonomous/ppo/recovery.py` owns recovery evidence,
and `interface/isaac/isaac_ppo_training.py` connects the installed RSL-RL trainer to the current PhysX task.
The original `controllers/ppo_controller.py` remains the flight inference owner.

Outputs stay under `ppo/training/<run-id>/` and `ppo/recovery_tests/<run-id>/` in the common result root.
Keep checkpoints beside `params/agent.yaml`; this is also the existing PPO flight-loading contract.
Training uses 18 true-state observations and six normalized force/torque actions. Current training supports
Whole-target inspection in Simple, JWST, Roman and the Solar background; Solar orbital dynamics and
regional-only PPO training are explicitly rejected. Local tests are not native GPU flight qualification.
See [training and recovery commands](HOW_TO_USE.md#ppo-training-and-interruption-recovery).

## Roman scene

Choose **Roman** in either Dashboard scene selector, or use `run_cli --scene roman` for a flight
or `run_cli --stage all --scene roman` for BC. Both Headless and WebRTC use the same selection.
The independent [roman_scene.usda](interface/group1/group1_scene/roman_scene.usda) references published
Roman v3. It uses Roman's target bounds, safety zones, lighting and semantic labels, with the shared Inspector.
No JWST/Solar asset or orbital playback is inserted into the Roman composition.

Roman's current keep-out/standoff/outer radii are approximately **8.96 / 12.47 / 18.70 m**. These are read
from USD, not duplicated as controller constants. Its regional `mirror` includes primary/secondary mirrors;
`sunshield` means the **Solar Array Sunshield**, using Roman's own published semantic registry.
CSV columns stay shared; configuration and scene/survey metadata record the actual target and source files.
BC collection, training and validation retain their selected teacher/dataset/model lineage. Train and
qualify a Roman teacher/model separately; a JWST checkpoint with different physical normalization is rejected.

The integration has local tests and a read-only server CPU composition/visibility check. Roman native
flight, RT/PT brightness, WebRTC performance and closed-loop BC qualification remain unverified.
Fuel accounting is unchanged.

## JWST evaluation scene (2026-10-27)

`--group1-scene-mode jwst_eval` (`run_cli --scene jwst_eval`, `R2P_GROUP1_SCENE_MODE=jwst_eval` in the R2P
harness) flies [jwst_eval_scene.usda](interface/group1/group1_scene/jwst_eval_scene.usda): published JWST v3 read
in place from its version folder under the lighting variant Group 1 names for JWST evaluation, with Inspector v2
and the JWST overview camera. The version is pinned in `interface/published_assets.json` and verified before it
binds; `jwst` and every other mode, `interface/runtime_assets.json` and the gate baseline are unchanged. Zones,
geometry, labels and the Inspector compose equal to `jwst` (`python -m interface.group1.scene_composition`), so
flight telemetry should match `jwst` for the same seed, but no Kit flight has shown it yet: the `smoke-jwst_eval`
qualification smoke and a `cmp` of `jwst_eval-050` against `jwst-050` decide it. Only lighting and five normal-map
inputs differ in images. The Dashboard launch form does not offer the mode; the in-flight Kit panel can switch the
next flight to it. Details: [Group 1 interface](interface/group1/README.md).

## Stop on the coverage target (2026-10-30)

Every flight used to fly its full step budget after reaching the coverage target, because success never ended a
flight. `--stop-on-coverage-target` (top-level `stop_on_coverage_target` in the run configuration, `--set` and
`run_cli` too; off by default) ends it at the step where the whole-target mission succeeds, on station under
automatic control with no request, component task, scheduled abort or close-up still to come, as `mission_success`; no retreat is
flown. Segment NBV, a regional target and a scheduled close-up are refused with it; the Dashboard always flies it
off; BC learning and PPO training refuse it. With it off the flight CSVs are byte-identical to before (the schema
stays `jwst-run-config-v11`; the manifest records the new key). Qualification flies it as `smoke-stop-on-target`
against the same session's `jwst-050`. Details: [HOW_TO_USE.md](HOW_TO_USE.md) section 2.5.

## 2. Code structure and responsibilities

### Native Flight controls (local implementation, 2026-10-02)

Standalone Scripted flights expose a native Isaac `Flight controls` window and matching Dashboard sidebar
groups. CLI and both interfaces share `interface/flight_control.py`; session Start/Close goes through
`interface/flight_session.py`. The window is present in Scripted WebRTC/GUI runs; headless
uses live CLI commands. BC collection and assessments reject manual takeover.

Dashboard puts Controller first and keeps capture settings below the paired RT/PT images, above Run
recording. Isaac's Flight controls docks as a tab alongside Property, without a floating viewport overlay.
The browser viewer releases its previous client before reconnecting, reports SDK error details and stops
connecting when the owning session closes. Closing a browser connection does not release the GPU session.

The panel provides target-relative translation, camera-relative pitch/yaw/roll, Brake, Look at target, Resume automatic,
speed controls, mounted Inspector lights and scene fill brightness. Translation clicks latch until Brake;
rotation is held and stops on release. Lost focus or an expired heartbeat lease commands finite-force braking. The inspection camera is fixed to the vehicle: turning
the camera uses body torque. Up/Down move inward/outward; Forward/Back and Left/Right follow a tangent
reference captured at takeover and maintain radius. Resume automatic brakes to the outer observation orbit,
then returns to inspection using physical forces, preserving the episode, real state, coverage and output.

Manual rates default to 0.10 m/s and 2 deg/s, capped by each mission's limits. Active UI motion renews a
two-second lease; movement stops after lost focus, hidden controls or an expired heartbeat.
These are wall-clock input deadlines, independent of the 0.1-second simulation step. Lamps use 0–4 times
their startup photometric power (or intensity for non-photometric lights) and fills 0–2 times; 0 is off. Missing/zero-intensity lamps are unavailable.
The six JWST fills, Sun and star preset remain at startup; light edits are session-only and resettable.

Telemetry records `control_mode` and sticky `manual_assisted`; both numerical CSVs include cumulative
`manual_steps` and `automatic_steps`. Manual physics steps do not consume the automatic episode budget. An assisted episode cannot qualify the autonomous gate, even after returning to automatic.
`operator_status.json` shows actual worker state and `operator_events.jsonl` records discrete command outcomes
beside the CSVs. Keep-out entry/contact during manual flight is recorded without forcing a reset or takeover;
only explicit Resume automatic starts recovery. Violation history remains failed after recovery. Maximum-range
and invalid-state termination remain active; pure autonomous and BC runs keep strict safety termination.
Native `isaac_contact_monitor.py` observes actual Inspector/target contact separately from distance violations.
Isaac Lab's CPU startup disables contact processing by default. The monitor now enables it through
`settings_manager`, confirms the value, then subscribes to reports. A failed setting or subscription
leaves contact unavailable; a zero counter from an earlier CPU run does not prove reporting was active.
Unavailable contact evidence is null. Recovery steps count as automatic; timeout or exhausted allowance fails
with records retained. Actuator limits, capture and result-preserving stop still run.
Local CPU/protocol tests do not establish native button rendering, RT/PT brightness or WebRTC responsiveness.


`autonomous/` owns Group 3's task and policy logic. `interface/` connects that logic to the simulator,
other teams' data, the Dashboard and workstation services.

```text
jwst_code/
├─ autonomous/                              # Group 3 task, policy and learning core
│  ├─ environment/
│  │  ├─ flight_loop.py                    # Shared episode execution and control-step command boundary
│  │  ├─ parameter_settings.py             # Shared flight controls, ranges, units and application
│  │  ├─ definitions.py                    # State/configuration and observation/action contracts
│  │  ├─ flight_math.py                    # Geometry, camera transforms and braking calculations
│  │  ├─ orbital_dynamics.py               # Target-relative gravity and Solar force/torque math
│  │  ├─ thruster_actuation.py             # Optional published-valve allocation and fuel accounting
│  │  ├─ task_rules.py                     # Flight phases, safety, coverage, rewards and termination
│  │  ├─ nbv_planner.py                    # Original Total NBV scoring and goal retention
│  │  ├─ segment_nbv_planner.py            # Component tasks, view scoring and measured completion
│  │  ├─ viewpoint_goals.py                # Batched exported viewpoint goals: guidance, arrival, dwell and timeout
│  │  ├─ surface_survey.py                 # Optical visibility and cumulative surface measurements
│  │  ├─ surface_exposure.py               # Component enclosure/contact scope and deterministic surface sampling
│  │  ├─ surface_visibility_gpu.py   # Optional Stage 1 device traversal of the shared visibility BVH
│  │  └─ inspection_environment.py         # Authoritative task state, physical-step evaluation and reset
│  ├─ controllers/
│  │  ├─ scripted_controller.py
│  │  ├─ guided_scripted_controller.py     # Learning teacher: Scripted plus per-row viewpoint guidance inputs
│  │  ├─ manual_controller.py              # Temporary physical control, braking and attitude hold
│  │  ├─ bc_controller.py                 # Stateless BC inference for every mission phase
│  │  └─ ppo_controller.py
│  ├─ ppo/
│  │  ├─ training_config.py               # Validated training recipe and dependency metadata
│  │  └─ recovery.py                      # Owned-process interruption and checkpoint recovery evidence
│  ├─ behavior_cloning/
│  │  ├─ runtime_dependencies.py           # Personal search add-ons and worker dependency preflight
│  │  ├─ automl_settings.py                # BC training choices and TPE sampling helpers
│  │  ├─ workflow.py                      # Stage dispatch and verified artifact identity; injected flight runner
│  │  ├─ p1_automl_search.py               # Teacher TPE search, baseline comparison and qualification
│  │  ├─ batch_flight.py             # Shared BC batched flight loop and buffered flight records
│  │  ├─ batch_hooks.py              # Device-side policy inputs, same-state teacher labels and recovery perturbations
│  │  ├─ workflow_checkpoint.py      # Stable case/stage plans, hashes, writer locks and stop requests
│  │  ├─ training_checkpoint.py      # Atomic epoch generations, optimizer/RNG and best-state recovery
│  │  ├─ training_data.py            # GPU-resident data or bounded pinned transfers with unchanged sampling
│  │  ├─ p2_collect_demonstrations.py      # Case plans, actual maneuver budgets, safe collection and replacement
│  │  ├─ p2_dataset.py                    # Paired pre-action samples and verified episode shards
│  │  ├─ p3_automl_search.py               # Stage 3 dispatch, TPE search, pruning and candidate shortlist
│  │  ├─ p3_train.py                      # One-model training, relabelled copies, feedback probes, held-out action test
│  │  ├─ feedback_probes.py               # Feedback-sensitivity probes against the memoryless teacher (publication gate)
│  │  ├─ expert_relabel.py                # Perturb stored inputs off the teacher's trajectory; memoryless teacher labels
│  │  ├─ p4_dagger.py                     # Optional BC rollout, teacher labels and aggregate retraining
│  │  ├─ p5_validate_flight.py             # Candidate selection, final paired assessment and capability status
│  │  ├─ p5_region_checks.py               # Post-publication component launch and command-flow checks
│  │  ├─ bc_model.py                      # Input contract, feature frame, two-head MLP and checkpoint loading
│  │  ├─ flight_cases.py                  # Shared experiment validation and maneuver scheduling
│  │  └─ flight_evaluation.py             # Shared flight metrics and fixed acceptance conditions
│  ├─ evaluation/
│  │  ├─ artifact_io.py                   # Atomic result JSON and explicit non-finite value handling
│  │  ├─ coverage_validation.py           # Independent CPU geometry/trajectory checks and artifacts
│  │  ├─ metrics.py                       # All-policy episode statistics and gate checks
│  │  └─ recorder.py                      # All-policy CSV/manifest recording and one shared run gate
│  └─ scenes/
│     └─ simple_scene.usd
│
├─ interface/                               # Engine, data, UI and workstation connections
│  ├─ flight_tasks.py                     # Shared flight submission, controls and saved results
│  ├─ learning_tasks.py                   # Learning jobs, ownership checks and registered history
│  ├─ learning_results.py                 # Shared saved-result readers for CLI and Dashboard
│  ├─ workstation_backend.py              # GPU worker dispatch and stream-port ownership
│  ├─ run_config.py                         # Shared run defaults, validation and launcher conversion
│  ├─ flight_control.py                    # Shared durable commands and expiring manual input
│  ├─ flight_session.py                    # Durable Start/Close protocol and independent flight records
│  ├─ learning_requests.py                  # Shared BC settings, input selection and time budgets
│  ├─ policy_registry.py                    # Register policy names and their integration modules
│  ├─ task_storage.py                       # Minute task IDs, CLI folders and safe legacy result lookup
│  ├─ runtime_assets.py                     # Resolve and verify pinned cross-team runtime copies
│  ├─ runtime_assets.json                   # Complete deployment inventory; original BC baseline stays separate
│  ├─ isaac/
│  │  ├─ isaac_scene_loader.py              # Assemble the selected scene, Inspector and camera paths
│  │  ├─ isaac_physx_bridge.py              # Shared native environment config, rigid-body state and PhysX steps
│  │  ├─ isaac_contact_monitor.py           # Session-only native contact evidence; unknown when unavailable
│  │  ├─ isaac_camera_display.py            # Manage cameras, guides, display restoration and physics guards
│  │  ├─ isaac_flight_controls.py           # Native Flight controls panel and input callbacks
│  │  ├─ isaac_lighting.py                  # Session-only Inspector lamp and scene-fill brightness
│  │  ├─ isaac_solar_overview.py            # Near/solar views, bottom-right controls, native fill and labels
│  │  ├─ native_flight_runner.py          # Isolated BC native child processes and bounded cleanup
│  │  ├─ region_flow_driver.py            # Deliver a region check flow's commands inside one native flight
│  │  ├─ bc_search_runner.py         # BC search/collection/DAgger/validation batches and case receipts
│  │  ├─ isaac_bc_search.py          # Shared BC GPU scene assembly and independent contact observations
│  │  ├─ isaac_bc_cases.py           # Complete-case receipts from the original native episode lifecycle
│  │  ├─ isaac_learning.py                # BC/DAgger sample and assessment callbacks
│  │  ├─ isaac_ppo_training.py            # Native PPO training environment and runner adaptation
│  │  ├─ isaac_simulation_adapter.py        # Shared flight assembly, callbacks and reusable native sessions
│  │  ├─ runtime_bootstrap.py               # Shared Isaac versions/cache setup without early Torch or Kit imports
│  │  └─ isaac_policy/
│  │     ├─ isaac_scripted.py               # Construct the core Scripted controller
│  │     ├─ isaac_ppo.py                    # Connect the Isaac environment to core PPO inference
│  │     └─ isaac_bc.py                     # Restore checkpoint actuator scaling and attach core BC
│  ├─ group1/
│  │  ├─ group1_adapter.py                  # Load the Group 1 composition and read its scene/zone contract
│  │  ├─ asset_baseline.py                  # Verify frozen hashes and resolve in-memory USD references
│  │  ├─ asset_lock.json                    # Original vehicle/content identity for BC compatibility
│  │  ├─ group1_inspector.py                # Pinned mass, inertia, COM, optics and owned wrench and lighting adaptation
│  │  ├─ group1_survey.py                   # Semantic mesh remapping and optical calibration
│  │  ├─ group1_solar_system.py             # Validated Solar v3 reference paths and background
│  │  ├─ group1_solar_dynamics.py           # Read published Solar inputs and sample forces in the relative frame
│  │  ├─ viewpoint_table.py                 # Build, read and verify a scene's exported viewpoint table
│  │  ├─ viewpoint_table_jwst.json          # Generated JWST viewpoint table (301 candidate views)
│  │  └─ group1_scene/
│  │     ├─ jwst_scene.usda                 # Published JWST plus published Inspector and the original overview camera
│  │     ├─ roman_scene.usda                # Independent Roman v3 target composition
│  │     ├─ inspector.usda                  # Published visual reference; runtime authors physics and optics
│  │     ├─ solar_scene.usda               # Compose published JWST, our satellite, cameras and background
│  │     ├─ inspector_profile.json          # Reviewed published specification values and source hash
│  │     └─ solar_system.usda               # Background bodies and lighting
│  ├─ group2/
│  │  ├─ group2_reader.py                   # Read Factory datasets and validate paired frame metadata
│  │  ├─ group2_adapter.py                  # Convert supplied predictions/snapshots to the shared state contract
│  │  ├─ group2_capture.py                  # Capture RT/PT pairs at the Inspector's physical pose
│  │  ├─ manual_capture.py                 # Permanent manual photos and image-linked flight CSV
│  │  ├─ group2_storage.py                  # Store/retain paired images and export flight_data.csv
│  │  ├─ u2_recording.py                    # Passive actual-flight streams, original records and photo index
│  │  ├─ u2_native_validation.py            # Standard-library native flight validation and causal reading
│  │  ├─ u2_handoff.py                      # David's synthetic fixture generator and generate/validate/consume CLI
│  │  └─ u2_validation.py                   # Shared provisional contracts and synthetic/collection validation
│  ├─ cli_runtime.py                       # Map terminal options to shared flight/learning task managers
│  ├─ dashboard/
│  │  ├─ dashboard_web.py                   # Serve the page, HTTP controls, telemetry, images and downloads
│  │  ├─ dashboard_workstation.py           # CPU API session startup, ownership, reuse and shutdown
│  │  ├─ dashboard_policy/
│  │  │  ├─ dashboard_scripted.py           # Describe Scripted controls and their parameter ranges
│  │  │  ├─ dashboard_ppo.py                # Describe PPO checkpoint input and available controls
│  │  │  └─ dashboard_bc.py                 # Register the BC policy; the workbench owns its workflow controls
│  │  └─ dashboard_static/                  # Shared HTML/CSS/JS, charts, branding and WebRTC client
│
├─ gpu/                                    # Shared resource preparation and scheduler lifecycle
│  ├─ gpu_limits.py                       # Effective account policy and slices/time validation
│  ├─ gpu_plan.py                         # Real bounded measurements, evidence reuse and checked plans
│  └─ slurm_jobs.py                       # Submit/query/cancel jobs and verify allocation reuse
│
├─ launchers/
│  ├─ run_autonomous.py                     # Start Isaac and launch the selected inspection policy
│  ├─ run_ppo_training.py                 # Managed PPO training, continuation and recovery-test CLI
│  ├─ run_bc_workflow.py                    # Run selected learning stages inside one GPU Slurm allocation
│  ├─ run_gpu_task.py                      # Internal coordinator, resource samples and allocated workers
│  ├─ run_cli.py                            # Unified SSH/local CLI using shared configuration and Slurm
│  └─ run_dashboard.py                      # Start the Dashboard HTTP API
├─ sbatch/
│  ├─ run_gpu.sh                            # Internal CPU/GPU resource worker environment
│  ├─ run_dashboard.sh                      # Start/reuse/stop the workstation CPU API job
│  ├─ run_webrtc.sh                         # Launch a standalone streamed flight in a Slurm allocation
│  ├─ eintr_shim.c                          # Preloaded into the stream worker: restart epoll waits the GPU share governor interrupts
│  └─ run_batch.sbatch                      # Launch a headless Slurm flight
├─ output/                                  # Default local results; workstation launchers select other roots
├─ tests/                                   # Tests organized by source folder/module, plus integration checks
├─ code_explain/                            # Detailed team reference notes
├─ HOW_TO_USE.md                            # Start, stop, options and saved-result locations
└─ README.md                                # Package overview and development map
```

Package marker files and supporting documentation are omitted from this tree.

Dashboard and CLI share `interface/run_config.py`, `learning_requests.py`, `flight_tasks.py`,
`learning_tasks.py`, `learning_results.py` and `workstation_backend.py`. HTTP code translates browser requests; CLI code
translates terminal arguments. Parameter defaults, ranges, submission and result lookup have one owner.
CLI supports named options plus `--set` for run settings and `--learning-set` for BC settings.
The native panel uses that same validated run configuration. `flight_session.py` holds durable session
requests; the native session loop lives with the simulator adapter.

`learning_tasks.py` checks owned history and job state before submitting, cancelling or opening results.
`learning_results.py` reads saved teacher parameters, training summaries and recorded flight progress.
Reading results does not start training, and active-job checks do not load old curves or comparisons.

BC owns stage order, labels and training; its launcher injects the isolated native flight runner.
`isaac_learning.py` attaches those core rules to real simulation callbacks. The PPO and flight adapters
share `isaac_physx_bridge.build_environment_config()` after Isaac starts. Neither learning adapter
defines a second set of task rules.

Result JSON lives in `artifact_io.py`: telemetry converts unavailable values to null, while training
metadata rejects non-finite numbers explicitly. The recorder retains the CSV contract and common gate.
Independent validation and native-panel layout changes do not invalidate headless GPU measurements;
actual flight-loop, recorder and relevant workload changes still do.

`autonomous/environment/flight_loop.py` keeps episode execution beside the environment's task state,
in a separate file. The Isaac adapter's `_IsaacFlightRun` owns resources and callbacks for one flight;
it prepares them, calls the shared loop, saves partial results on failure and closes them in order.
Group 2's synthetic U2 validator keeps its metadata/truth, observation, command and event/fault checks
in separate functions in `u2_validation.py`. These boundaries do not change CSV columns or output folders.

The core keeps one set of task rules and task state. Group 1 supplies the scene; Group 2 supplies imaging
and data interfaces. Neither group interface implements a second flight policy, coverage history or NBV planner.

For RT/PT capture, Group 2 selects the two capture renderers; Isaac's `PausedRenderState` owns saved display
restoration. Normal frame refresh and error cleanup use the same restore method, which writes only changed
settings. Physics remains paused through the overview wait and state checks. This does not guarantee flicker-free video.

The resource modules own account limits, measurement evidence and Slurm lifecycle. BC still owns its
stage order, independent flight cases and candidate training. Isaac still owns physics/rendering and
CUDA remains in the model/training code. Parallel workers keep isolated outputs; shared recorders merge
CSV/episode data and BC shard manifests without changing their columns or action/state contracts.
Native GPU measurements and generated-plan acceptance require workstation validation after deployment.

## 3. How the Dashboard starts and runs a flight

### Start the Dashboard API

| Entry | What happens |
| --- | --- |
| `sbatch/run_dashboard.sh` | Starts or reuses your workstation CPU API job and returns its port for the SSH tunnel. Use `--stop` to close that API. |
| `launchers/run_dashboard.py` | Starts the HTTP API directly with the selected Python environment; useful for an administrator running on the workstation. |

Starting the API opens access to the page and saved results. A flight starts only after **Start run**.
The API and flight have separate lifecycles: stop the active flight with **Stop & keep results** before closing the API.
Complete start/stop commands are in HOW_TO_USE.md.

### Start a flight from the Dashboard

| Dashboard setting | Execution path |
| --- | --- |
| **Live WebRTC enabled** | Submit an interactive Slurm job → `stream_worker()` → `run_webrtc.sh` → `run_autonomous.py` → shared simulation adapter. |
| **Live WebRTC disabled** | Prepare/reuse measured resources, then submit a headless Slurm job → run `launchers/run_autonomous.py` → run the shared simulation adapter. |

**User and resource ownership:** Each member starts the API under their own workstation account.
New batch tasks use a CPU coordinator, bounded GPU preparation and recorded production jobs. The operator may move the BC
pipeline's coordinator and stage jobs to other Slurm lanes, or send its long stages to the granted admin pool as whole-card
jobs, through environment settings (HOW_TO_USE, "Which Slurm lane the pipeline's jobs use"). A coordinator that Slurm
requeues continues in its stage folder and re-attaches to a stage job that is still running (HOW_TO_USE, "A requeued
coordinator continues").
Live workers reserve their stream ports and publish connection metadata;
the page connects after overview frames are ready. Stop saves the Live flight; Close session releases its allocation.
New results use `/data/scratch/<user>/jwst_output/`: numerical Scripted flights are separated by entrypoint/mode;
Scripted photos use selected `group2/{optionA,optionB}/auto_capture` and `manual_capture` roots;
BC learning and models live under `bc/`. Historical results remain readable at their original locations.

Both routes enter `isaac_simulation_adapter.py`, then the shared `run_inspection()` loop in
`autonomous/environment/flight_loop.py`. Execution is synchronous: capture finishes before the action, and its
transition metadata is recorded after physics advances. Direct API launch keeps the same Slurm flight backends.
Standalone `launchers/run_autonomous.py`, WebRTC and batch entry points also use this shared simulation flow.
The launcher prepares configuration once and records the actual Sim/Lab versions from the selected Python.
`ISAACLAB_ROOT` selects the installation used by the scripts; its current workstation default contains
Sim **6.0.1.0** and Lab **6.1.11**. A separately installed container does not change that environment.
There is no Sim 6.1-only gate or automatic runtime switch. A different environment still needs native validation.
Kit caches are personal and separate from flight output:
`~/.cache/jwst_inspect/isaac-sim-<installed-version>/<scene>/` by default.
`KIT_PORTABLE_ROOT` overrides the cache base; the launcher appends the version and scene exactly once for all modes.

### The shared control loop

1. **Reset:** initialize the physical scene state, task history, policy and recorder for the episode.
2. **Prepare the next step:** honor pause/stop, consume an eligible flight maneuver once, service capture callbacks and obtain policy inputs.
3. **Choose an action:** the selected controller returns six normalized force/torque commands.
4. **Execute:** the core applies action limits and delay; the Isaac bridge applies forces/torques and advances PhysX.
5. **Evaluate:** the core updates phases and coverage, settles pending maneuver outcomes, calculates rewards and checks cumulative safety/success.
6. **Record and continue:** link any captured image to the action/result, append telemetry and update the episode summary before the next step.

The core assembles each complete telemetry snapshot in one place before clearing one-step events or starting a new
coverage cycle. UI availability and execution checks read the same maneuver rules. Episode success uses cumulative
history; current-cycle coverage alone does not define success or end the flight.

Manual maneuvers follow **Inspect → retreat outward → fixed outer circle → return inward → Inspect**.
Abort is accepted while inspecting or hovering; Return is accepted after retreat completes. The circle uses the
mission center and a fixed plane chosen from the arrival direction and previous tangential motion, with a
deterministic fallback. Return starts from the current position. NBV resumes during inspection; it does
not choose outer-orbit targets. A single episode can repeat this sequence without clearing its history.

With continuous inspection disabled, a full survey remains recorded at 100% without a mission-cycle reset.
NBV keeps a private revisit map for subsequent inspection goals, avoiding the zero-gain nearest-goal fallback.
This map advances only during Inspection and resets with the episode; it does not change measured coverage,
automatically trigger Hover/Abort, or relax safety rules. Dashboard and CLI use the same core planner.

**Inspect → Hover → Continue inspection** is a separate repeatable maneuver. The core saves the physical
position when the command is accepted at a control boundary. Scripted brakes and returns to that fixed point
while tracking JWST; it does not hold the eventual braking endpoint. Time, safety checks, coverage and capture
continue. The NBV goal stays locked, and coverage-cycle rollover waits for inspection to resume. Pause remains
the separate simulation pause. The Dashboard exposes two phase-dependent buttons: Abort / Return and
Hover / Continue inspection. The standalone command interface uses the same core rules.

The roles are distinct: **NBV chooses a viewing direction; Scripted chooses how to move and turn toward it;
the environment maintains the task and evaluates the outcome.** The current PPO actor consumes the shared
18-D observation and does not consume Scripted's optional NBV/pointing hints.

Explicit user maneuvers during PPO playback use the common Scripted hover/retreat/orbit/return controller;
normal inspection continues with the loaded PPO actor. This is manual control, not a claim that the PPO
model has learned these maneuvers. Dashboard and standalone terminal commands enter the same core path.

The core's `step(state)` evaluates the task after physics. The Isaac environment's `step(action)` advances
physics and calls that task evaluation. Camera/file operations are supplied as callbacks to the shared loop.
Capture does not replace policy observations or overwrite the physical state. A manual stop saves partial results.

## 4. Where to make future changes

| Change                                                 | Main location                                                                 | Check alongside it                                                                     |
| ------------------------------------------------------ | ----------------------------------------------------------------------------- | -------------------------------------------------------------------------------------- |
| Scripted, PPO or BC inference | `autonomous/controllers/` | Observation/action compatibility, history reset and controller tests. |
| Parameter optimization / BC training | `autonomous/environment/parameter_settings.py`, `autonomous/behavior_cloning/` | Fixed experiment identity, causal pairs, split isolation and native closed-loop validation. |
| State, observations or action definitions              | `autonomous/environment/definitions.py`                                     | Environment, controllers, physics bridge and Group 2 state conversion.                 |
| Flight/camera mathematics                              | `autonomous/environment/flight_math.py`                                     | Environment, Scripted control and camera adaptation.                                   |
| Rewards, safety, coverage or episode behavior          | `autonomous/environment/task_rules.py` and `inspection_environment.py`    | Evaluation metrics, tests and any exposed Dashboard settings.                          |
| NBV candidate scoring or goal selection                | `autonomous/environment/nbv_planner.py`                                     | Environment task state and Scripted inputs.                                            |
| Metrics or recorded numerical results                  | `autonomous/evaluation/`                                                    | Output consumers and export tests.                                                     |
| New policy selection and integration                   | `interface/policy_registry.py`, `isaac_policy/` and `dashboard_policy/` | Add only policy-specific construction/form details; reuse the common runtime and page. |
| Group 1 assets or Group 2 data/capture                 | Corresponding`interface/group1/` or `interface/group2/`                   | Asset paths, coordinates, image metadata and shared contracts.                         |

Group 3 members can focus primarily on `autonomous/` for algorithms, environments and future learning work.
BC and PPO training have their own modules under `autonomous/`. Changes to model inputs, actions or engine requirements
also need matching interface checks; adding a policy should not require copying the Dashboard or Isaac runtime.

Tests follow the source structure under `tests/autonomous/`, `tests/interface/`, `tests/launchers/` and
`tests/sbatch/`, with cross-module checks in `tests/integration/`.
New pytest and qualification artifacts use `jwst_output/test/<UTC time>_<purpose>_<id>/`, split into
`reports/`, `runs/`, `logs/` and `tmp/`. `interface/test_output.py` owns the layout; `tests/conftest.py`
configures pytest defaults; `launchers/run_test.py` wraps ad-hoc commands. See HOW_TO_USE for overrides.
Useful historical records remain in place; `old_output/` is only for confirmed obsolete artifacts.

## 5. Start and use the package

See **[HOW_TO_USE.md](HOW_TO_USE.md)** for personal/shared workstation startup, shutdown, direct API launch,
standalone WebRTC, batch options and output locations. Run commands and path examples are maintained there.

Simulation requires a compatible Isaac Sim / Isaac Lab environment, Torch and the required scene assets.
The Dashboard's HTTP service and native simulation have different runtime requirements; starting the page
alone does not verify GPU access, rendering or a policy checkpoint.

New runs use `metrics/telemetry.csv` for complete step records and `metrics/episodes.csv` for one live-updated
summary per episode. The offline reader and live recorder share the same metric accumulator; every summary
can be reconstructed from the step CSV. Operational JSON/JSONL and quantile storage remain separate from
those numerical exports. Selected `group2/{optionA,optionB}/auto_capture/<run-id>/` roots hold images
and camera/state metadata for all flight phases;
Dashboard capture defaults to every 100 steps. A Dashboard Slurm diagnostic log, when present, is
`worker.log` at the run root. The actual run root depends on the launcher and execution backend.

Episode summaries include `hover_count`, `hover_steps`, `abort_count` and `abort_steps`. Each contiguous
`hover` segment counts once; step totals count recorded `hover` or `abort` rows. Outer orbit and return are
excluded from `abort_steps`. These totals are not repeated as columns in `telemetry.csv`.

CSV columns are grouped entirely by purpose, including coverage cycles, effort, maneuver history and episode
status. `recorder.py` defines each complete header once; there is no separate trailing-field list. New files use
telemetry schema `jwst-telemetry-v13` and episode schema `jwst-episode-metrics-v14`.
Fresh regional visit identities, progress and counts are separate from historical surface coverage;
`inspection_tasks.json` v2 preserves task/visit outcomes across runtime mode changes.
Recovery identity/events, actual contact availability and sticky safety failure are explicit fields. Episode
summaries count recovery outcomes and observed contact segments; contact segments are not exact impact counts.
Telemetry includes the Hover position error, one-step success/failure events for all four maneuvers, and the
signed `maneuver_reward`. Episode summaries contain the corresponding outcome counts and total maneuver score.
That score is already included in `reward` / `episode_return`; do not add it again. Read columns by name;
existing result files retain their original schemas. See the
[output reference](code_explain/EXECUTION_FLOW_AI_read.md#4-output-locations-and-csv-reference) for each field and unit.

Original Total NBV episode success requires **cumulative unique direction coverage >95%**, no keep-out, corridor, linear-speed,
angular-speed or maximum-range violation anywhere in the episode, and successful completion of every
accepted retreat. Success and termination are separate: the flight continues to its step limit, manual stop
or safety termination. A later violation or new unfinished retreat can change the current success result.

For module responsibilities and function entries, see the [function guide](code_explain/FUNCTION_GUIDE_AI_read.md).
For execution order and recording contracts, see the [execution guide](code_explain/EXECUTION_FLOW_AI_read.md).
The [Dashboard guide](code_explain/DASHBOARD_INTRO.md) covers startup, controls and saved results.

## Frozen Inspector and runtime dependencies (2026-10-03)

The active runtime snapshot is **`/data/groups/autonomous/runs/g3_runtime_20261003`**. It contains **429 files,
about 3.94 GB**: 161 Group 1 files, 265 Solar files and 3 Group 2 files. JWST v2, Roman v3,
Inspector v2 and all their runtime geometry, textures and star maps now resolve inside this snapshot.
Solar's referenced data and dynamics source are pinned there too; upstream release pointers are not followed.

`interface/runtime_assets.json` records deployment paths, source identities and actual copied-file hashes;
`interface/runtime_assets.py` resolves and checks them before use. `interface/group1/asset_lock.json`
remains the original vehicle/content baseline. Its hash and the Inspector physics contract are preserved
so relocation alone does not invalidate or relabel existing BC datasets/models. A missing or changed
snapshot file raises an error; there is no fallback to the latest shared file.

This freezes our cross-team runtime inputs, not Git branches, the public Isaac/Python environment,
drivers or platform services. The snapshot is a retained Group 3 consumer copy, not a new platform release.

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
The third pinned Group 2 file is `group2/interface/synthetic_schema_v2.json`; its bytes are verified before
camera resources are created and its fixed path/hash are recorded with each pair. Known old default
Factory paths migrate to this copy in saved configurations, CLI and Dashboard. Explicit custom paths
remain available but still require the reviewed executable hashes. Its private
dependency is isolated from other installed `factory` packages. Default saved images are **2464 x 2056**;
the WebRTC overview remains 1920 x 1080. The reviewed Factory hash is `e5826747...`; schema v2 and
class-label bytes are unchanged. The live adapter explicitly selects viewport capture and retains its
own physics freeze, actual-camera validation and isolated sensor product. Upstream offline annotator
orchestration is not used to advance a live flight. No trained perception model is included.

The legacy `auto_capture/episode_*/flight_data.csv` format preserves its original state columns in order and
appends camera/provenance, regional context and GT fields. `group2_storage.py` defines the current header;
read columns by name. New Option A/B archives use the compact tables described in the
[Group 2 interface](interface/group2/README.md). Structured cells in legacy CSVs contain JSON. Image paths are relative to the
episode folder. Camera positions are in world metres; old x/y/z remain target-relative body-origin truth.
USD matrices use row vectors, translation in row 3, camera -Z forward and +Y up. `look_at` is a point on
the actual optical axis at target-centre range, not an estimated target pose. Offline CSV rebuild uses
the same serializer; historical records leave unavailable added fields empty.

Capture preserves schema-v2 **camera metadata and CounterfactualPair**; B/both additionally provides verified
semantic and component GT for supported camera-enabled scenes. Live capture does not generate randomized
materials or learned pose estimates. Our `telemetry.csv` and `episodes.csv` retain flight metrics and optional
regional coverage under their declared schemas. Perception PRs are not runtime dependencies for ground-truth BC.

## AutoML workbench

The BC Dashboard retains five independent stages and a sequential pipeline with optional DAgger. Teacher search exposes
all 14 control/planning/actuator parameters as bounded searches. Mass/inertia, baseline safety ceilings, qualification coverage geometry
and reward coefficients are fixed. Inspector BC thrust/torque searches use 3-12 N and 1.5-6 N m,
both in 0.05 increments. Initial exploration is derived from the total budget. Collection fills safe demonstration quotas
by the teacher's validated scenario types with adaptive budgets.

BC AutoML searches five training choices with Optuna TPE, fixed seed splits and epoch pruning.
Learning rate searches **0.0001-0.001** in **0.0001** increments, starting at **0.0003**. It reserves
the action test split, then exports a candidate shortlist. The five training choices are automatic;
the page shows a read-only configuration/result table and keeps early stopping at 15 epochs. Validation selects among qualified candidates
(Total inspection passed) on paired development flights before evaluating the winner on separate final
scenarios. Saved reports and checkpoints keep the shared 18-D state, 6-D action and existing flight/capture CSV
interfaces.

The worker needs `requirements-learning.txt` in its approved environment. The CPU API imports neither
Torch nor Optuna. Teacher trials remain sequential; their independent cases can use measured concurrency.
BC candidates can train concurrently in isolated processes, with one search dispatcher. Each stage has
its own measured resource plan. This does not learn an online mission-to-parameter selector. Local Windows preview
does not submit GPU jobs. Usage and result files: [HOW_TO_USE.md](HOW_TO_USE.md#bc-dashboard-workbench).

### Shared Scripted and BC controls (2026-10-02)

GPU resources appear at the top of Scripted and BC with the same layout. **Requested GPU slices**
uses the account/partition maximum, default 4 (BC 6). **GPU time limit** is optional: unchecked uses measured
automatic batch estimates or Live WebRTC's 60-minute default; checked uses the entered minutes.
The initial BC `request.json/time_budget` is preliminary; each stage's submitted slices, workers and
minutes are recorded under `gpu/`. Resource measurements and the official checker precede gated batch
submissions. Actual workstation timing and scheduler acceptance still require native validation.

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
training result table is read-only; both searches use automatic registered choices. Run scene defaults to **JWST · Group 1**. The single
**Parameter sets to test** control spans **1-500**, default **200**. A single set measures starting values and
independently validates them; it cannot establish an improvement over other combinations. Larger
budgets compare additional proposals. Initial exploration is derived within the total budget by
`min(total, max(2, min(16, ceil(total / 3))))`; there is no manual exploration editor.

**Stage 1 parameter batches:** `search_batch_size` (Dashboard: **Parameter batch size**;
CLI: `--search-batch-size`) defaults to **8**. Values **2-8** propose that many candidates before feeding
their measured results back to TPE; **1** proposes one parameter set at a time.
New BC tasks use **GPU batch** flights; parameter batch size controls proposals, not the backend.
The starting parameter set must qualify first. Each candidate/scenario has independent task state,
seed, maneuver scheduler, contact monitor and recordings. A single Isaac process batches the Scripted
controller, task/safety rules, NBV, regional visibility and PhysX on CUDA. Search proposals, native contact
callbacks and buffered recording/assessment remain on CPU. Managed teacher qualification, candidate
development and final held-out model assessment all use the same selected GPU physics backend.
Failures leave the proposals pending for explicit resume; no failure is turned into
an invented flight score. Search trajectories can differ from sequential TPE.

The BC GPU path supports ideal actuation without solar dynamics, CW, sensor noise or ground-command
delay. Unsupported settings fail explicitly. The same executor serves collection, DAgger and all BC
validation flights. A separate CPU compatibility task evaluates one frozen model without changing its
training result or selecting another candidate. `batch_environments` controls physical capacity
separately from search proposals. Ordinary flights and PPO keep their existing execution. Case outputs
use stable identities and immutable attempts, with compatible aggregate metrics at the original stage paths.
The resource profiler measures the actual GPU batch. Throughput depends on the scene and batch size;
resource requests are based on this implementation's own measured unit. Small validation flights do not
qualify a teacher. This replaces the earlier CPU-coroutine experiment; ordinary calls still use scalar
configuration and the CPU survey unless the BC tensor backend is explicitly selected.

**BC recovery and training data:** `workflow_checkpoint.py` commits hash-verified cases/stages and keeps
single-writer ownership. `training_checkpoint.py` persists model, Adam, RNG/sampler, best state and epoch
history together; `training_data.py` supplies the same sampled rows from VRAM or bounded pinned transfers.
`p3_train.py` owns loss/validation reductions and final inference export. Stage/round orchestration remains
in the existing p1–p5 modules; p5 caches matching teacher flights separately for development and final tests.
CLI `--check-recovery` / `--resume-learning` and Dashboard history selection / **Resume saved run**
share `LearningTasks.recovery()` and the managed recovery path. Saved-progress metadata stays cheap to
poll; explicit selection verifies files and reports any fallback generation before submission.
Changed training recipes require a new single-model run with explicit `--continue-from`; old data/source
identities cannot silently pass as the same experiment. See HOW_TO_USE for supported settings and limits.

Case receipts preserve the original process lifecycle: equal-budget cases with one worker still reuse one
environment through ordinary episode reset. They do not select a separate per-case stage-construction path.
Training initialization records parent identity and fixed CPU normalization before epoch zero, allowing an
interrupted first index publication to recover safely. Exact recovery reuses normalization and the recorded
data placement/numerical settings; missing committed history is rejected. AutoML workers handle stop signals
at complete epoch boundaries. GPU memory grants are supplied by launchers, not imported into the training core.
Shared scenario/step-budget and surface-observation definitions serve scalar and tensor execution; completed
batch rows are retired through the shared physics bridge. These guarantees require the corresponding native
and default-flight qualification checks; unit tests alone do not establish flight quality or CPU/GPU equivalence.

Every set flies each selected scenario as a separate episode; three selected scenarios and 500 sets
therefore mean 1,500 search episodes, with additional qualification flights. Inspection has no commands;
Hover / Abort flies an early Continue, then an Abort from a settled Hover; Viewpoints flies 3-4 goals and a
final Hover. Commands wait for completion and phase eligibility; every trial reuses the same frozen cases.

BC optimization defaults to 12,000 steps (20 simulation minutes), with 1,000-24,000 slider bounds (the server's
`INTEGER_RANGES`) in 1,000-step increments. New runs use `jwst-run-config-v11`; new authored teacher studies use
`jwst-scripted-tuning-v10`, with all 14 registered controls and scene-specific conditional speed ranges.
Changed studies require a fresh output directory; old study schemas cannot resume as v10. Saved v7 run settings retain their exact values,
including 0.45 m/s and historically independent commands; omitted v7 Inspector fields retain the old
0.45 / 1.5 / 0.8 speed/alignment/damping and 8 N / 6 N m defaults. Saved files and summaries are not rewritten.
Earlier physical-schema migrations keep their existing compatibility path. Browser settings use
`jwst-bc-workbench-v15`; drafts saved under earlier keys are discarded with their obsolete settings.
The shared 18-D observation, 6-D action, flight/capture CSV, GPU scheduling and native runtime remain.

### Teacher evaluation and fixed optimization cases (2026-09-30)

Step 1 searches all 14 registered controls, including Inspection speed starting at 0.50 m/s.
The read-only table retains initial values, conditional bounds and the selected measured parameter set;
the controller search editor remains removed.
Coverage angle uses automatic 1-degree search without a manual BC editor.
Training search controls in Step 3 remain available. The circled **?** beside Search performance explains
qualification, ratios and a worked example. The main Step 1 curve shows best qualified evaluation,
where lower is better; Policy reward remains auxiliary. Historical reward receipts are labelled explicitly.

For base step budget N, each parameter set flies one episode per selected family:

| Family | Planned commands | Timing metric |
| --- | --- | --- |
| Inspection | No commands | First time unique coverage exceeds 95% |
| Hover / Abort | A Hover continued 5-30 steps later, then an Abort from a settled Hover and Return after a 100-300-step outer-orbit stay | Mean of the coverage, Hover-to-stable-hold and Abort-to-Return ratios |
| Viewpoints | 3-4 goals from the JWST viewpoint table (near arcs, at most one far), a final Hover, then back to Total | Summed time to complete the goals; no coverage requirement |

Stages 1, 2 and 4 share one actual-maneuver budget rule in `ScenarioScheduler`. N covers Approach and
ordinary inspection. The base clock pauses from an accepted Hover or Abort until its full Continue/Return
cycle resumes INSPECT. Every physical step in that cycle is added to the total, including braking and
recovery. With N = 6,000 and a 2,000-step Abort/Return, the episode runs 8,000 actual steps.

Trigger fractions use the base clock, so an earlier maneuver cannot consume the later inspection interval.
Commands still wait for legal phases and prior completion. Receipts retain planned base steps, actual
trigger steps, base steps used and credited maneuver steps. Hover retains its physical tolerances and
continuous 5 s hold; Abort/Return retain physical completion conditions. Whole-cycle timeouts and a total
cap of min(3*N, 864,000) prevent indefinite extensions. Unfinished budgets or maneuvers fail qualification.

First qualify safety, distance/pointing accuracy (standoff MAE <= 1 m, pointing p95 <= 2.5 deg), coverage
(except in pure viewpoint cases) and all requested maneuvers and viewpoint goals in every case.
Teacher speeds stay below the sampled speed limit (inspection at most 80%, approach and abort at most
90%), and every teacher flight's measured peak speed and angular rate stay under 95% of their limits.
Coverage below target indicates an incomplete task within the budget and is shown separately from quality.
The first parameter set freezes the measured baseline. Missing or unqualified baseline timings stop the
study without exporting a teacher; increasing the budget alone does not waive safety or accuracy requirements.

For each identical scenario name/seed, T = candidate time / baseline time (the family's time metrics) and
I = candidate / baseline estimated impulse up to task completion, the later of reaching coverage (where
required) and the last scheduled maneuver or viewpoint goal completing. Impulse = translation impulse + attitude impulse / lever arm (Group 1: 0.89 m,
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

New authored teacher studies use `jwst-scripted-tuning-v10` and require a fresh output directory.
Browser settings use `jwst-bc-workbench-v15`, discarding drafts saved under earlier keys.
The shared flight dynamics, reward calculation, CSV schemas and 18-D/6-D layout are unchanged.
Step 5's BC candidate selection remains separate from Step 1 teacher scoring.

### Coverage angle search and gain units (2026-09-30)

Coverage angle (`coverage_half_angle_deg`) remains a searched member of the 14-control registry. Scripted and BC
use 20-60 degrees, default 40, in 1-degree increments. BC has no manual Coverage angle editor;
AutoML searches its default range like the other controls. The removed Controller search space
editor stays removed. The selected angle appears in the parameter table and the Step 2 teacher
summary. Previously saved manual BC angle overrides are discarded; other workflow choices survive.
A one-set budget measures the default starting values.

The circled ? beside Mission scenarios explains the three families. Inspection has no commands. In Step 1 every
Hover / Abort case flies one fixed shape at random base-clock times: a Hover with an early Continue, then an Abort
from a settled Hover with a 100-300-step outer-orbit stay before Return. Held-out and later cases fly 1-2 Hover
and 1-2 Abort requests in random order and at random times, one of them varied: a Continue before the brake has
settled, an Abort during or after a Hover, or an outer-orbit stay before Return. Viewpoints flies consecutive
goals, each reached after 2 s within 1 m with the camera aligned, and a goal not reached within 120 s ends the
case.
Continue requires a continuous stable hold (default 5 s); Return follows completed retreat. Requests wait for
legal phases and required prior completion. A request replaced by a planned later command counts as
user-interrupted, not as a failure. All parameter sets reuse the same cases; selecting all three means three
flights per set.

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
The same units appear in BC results. New teacher settings use tuning-v10 and browser storage v15.


## Adaptive demonstration collection - 2026-09-30

Step 2 exposes Teacher source and one collection setting: **Demonstration episodes**, in steps of the family
weight sum (Viewpoints count twice; default 192 = 48/48/96, at most 256, at least three seed episodes).
It inherits the selected teacher's actual parameters and baseline
step budget N. Only families present in both that teacher's search and held-out validation are used.
Every fourth viewpoint case is mixed: 192 requested demonstrations include 24 mixed viewpoint cases.

| Collection family | Seeded episode plan |
| --- | --- |
| Inspection | No commands; retain the baseline N steps. |
| Hover / Abort | 1-2 Hover and 1-2 Abort cycles in random order; one special per case in turn: early Continue, Abort during the Hover, Abort after the stable hold, outer-orbit stay before Return. |
| Viewpoints | Mixed cases first (1-2 near goals inside Total inspection), then pure cases of 3-6 goals with an optional final Hover. |

Saved seeds choose the cycle counts, order and spaced trigger positions within the base budget.
Starts wait for INSPECT and the previous full-cycle completion. Continue requires the existing
positional/speed conditions and continuous stable hold (default five seconds); Return waits for retreat
completion. The shared environment still owns physical transitions.

The collection uses **N + actual steps spent in complete maneuver cycles**, using the same scheduler
as stages 1, 4 and 5. No historical duration estimate, extra calibration flight, reserve multiplier or
1,000-step rounding is needed. For N = 12,000 and a 2,000-step Abort/Return, the actual length is 14,000.
Cases share one base-budget batch and may produce different shard lengths. All planned cycles, viewpoint goals
and the base budget must finish. Cycle timeouts, a 120 s goal timeout or the total cap min(3*N, 864,000) reject
the attempt instead of silently accepting fewer cycles. Hover cycles are bounded by twice the settle limit plus
hold time; Abort/Return cycles by twice the Abort limit plus any planned outer-orbit stay.

**Demonstration admission is separate from full task qualification.** Low coverage alone is retained,
including safe Inspection flights. Safety violations, distance/pointing failures, unstable Hover,
failed/incomplete cycles or base budgets, excessive Abort response time and interrupted runs are excluded.
Ordinary braking or low speed alone is not a rejection. The original coverage/flight assessment is
saved alongside this admission decision; Stages 1 and 5 still require their fixed coverage threshold.
More time helps preserve inspection opportunities but does not guarantee high coverage or BC success.

Only missing family quotas are retried, for at most three rounds internally. Earlier excluded shards
and reasons remain saved. Native/recording/hash/shape failures stop the job rather than triggering
random replacement flights. Collection stores the 44 policy inputs of each control step (state, phase, planner
and viewpoint guidance) and a per-row pole-cap flag; Step 3 derives the model's 61-value feature frame from them.
Old manual collection-round
preferences are ignored.
The page shows saved counts, family quotas, current episode/phase, base steps, actual maneuver steps and exclusions.

New manifests use **jwst-bc-demonstrations-v3** (stored policy inputs), `admission_policy: safe_demonstrations`,
separate strict `assessment.feasible` and `assessment.demonstration`, per-episode plans/budgets and rejection
reasons. Earlier v1/v2 datasets remain readable: their stored frames are sliced to the policy inputs, and
38-input rows load as Total rows. Physics/action
contracts omit episode duration, so unequal shard lengths are compatible. Pre-action recording, seed-separated
splits, phase-balanced training, shared 18-D state/6-D action, CSV schemas and camera/runtime lifecycle remain intact; the MLP now reads the
61-value frame through a force head and a torque head; 53-value two-head checkpoints still load and earlier ones
are refused.

Step 5 shows five fixed rows (safety, coverage, standoff and pointing checks, and the translation impulse comparison), the paired
Hover/Continue, Abort/Return and Viewpoint goal outcomes when they were scheduled, user-interrupted requests when
any occurred, collapsed maneuver timing and dynamic per-policy scenario allocation. Recorded resultant impulse
is separate from historical per-axis effort; CSV, reward and controller rules are unchanged.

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

## BC Dashboard presentation

Step 1 shows one chip per server family (`scenario_families`) with a short hint; a family the scene cannot fly
is disabled. The pipeline line shows each stage's allocation per family, for example "Inspection 48 · Hover /
Abort 48 · Viewpoints 96 (24 mixed)", the teacher validation and, from Step 1, the search flights (sets x
families). Collect demonstrations shows a dynamic scenario/episode table from the selected teacher's tested and
validated families, split as collection splits them. Without a teacher, the table previews the current Step 1
selection. The circled help of Mission scenarios, Demonstration scenarios and Search performance explains the
three families, goal arrival and interrupts. Validate's circled help explains paired candidate batches and the
separate final test.

These are presentation changes. The API adds `collection_families` to its summary from frozen teacher
metadata; no flight, collection, scoring, training, recording or output-path rules change. Scripted gain
units remain s^-1 / s^-2, as confirmed against the existing controller equations.

## Unified command entry

[run_cli.py](launchers/run_cli.py) forwards Windows arguments over SSH or dispatches locally on Linux.
[cli_runtime.py](interface/cli_runtime.py) resolves saved/explicit settings and calls the same configuration,
learning and Slurm managers as Dashboard. There is no separate CLI flight loop or BC implementation.
CLI and Dashboard results share `/data/scratch/<user>/jwst_output/`. Scripted flights use
`scripted/<cli|dashboard>/<headless|webrtc>/<task-id>/`; BC learning uses `bc/learning/`.
`interface/task_storage.py` owns these layouts and generates `YYYYMMDD_HHMM_policy_operation_NNNN` IDs in America/New_York time,
with collision retries and safe legacy lookup. Slurm IDs, old result directories and artifact paths stay intact.
`--output` / `JWST_OUTPUT_ROOT` override the root; older root overrides remain accepted and responses print the absolute task `directory`.
CLI history, telemetry, photo archives, allowed result files, BC artifact imports and model playback
use the same managers/readers as Dashboard. Use `--list`, `--telemetry`, `--archives`, `--images`,
`--artifact`, `--import-artifact` and `--playback`; [result commands](HOW_TO_USE.md#saved-history-results-and-model-playback)
also cover learning logs and optional file bytes over SSH.
See [PowerShell and workstation commands](HOW_TO_USE.md#2-unified-cli).
Fresh continuous inspection is enabled; old explicit choices and teacher/model lineage remain visible.
`--dry-run` is read-only. Native GPU execution still requires deployment, valid inputs and scheduler approval.

### BC execution and selection consistency (2026-09-30)

- Shared flight ranges and parameter application live in `autonomous/environment/parameter_settings.py`;
  training choices and TPE helpers live in `autonomous/behavior_cloning/automl_settings.py`.
  `thruster_actuation.py` remains separate: it implements optional valve allocation/actuation physics.
- Collection retains variable episode lengths. Assessment uses the teacher's study budget for both policies,
  records the original model budget in `comparison.json`, and still rejects scene/physics/planning mismatches.
- Stage 1 ranks teachers with `compare_teacher_cost()` (mean of the family time-and-impulse scores, no
  per-family bound); stage 5 compares BC with its teacher by `compare_flight_times()` (worst-family and mean-family time
  ratios). Both use `candidate_rank()` in `flight_evaluation.py`: stage 1 after the fixed safety/quality/maneuver
  gates, stage 5 among candidates whose Total inspection passed, after the count of passed capabilities.
  Lower error/effort break near ties. Policy reward remains display-only for new selection;
  historical reward receipts remain readable and are labelled separately. Final test seeds remain untouched until selection.
- BC worker setup reads one checkpoint payload on CPU, restores mission limits, then creates one network on
  the execution device. The temporary payload is released after controller construction; contract checks remain strict.
- One AutoML job loads/checks demonstration shards, derives the immutable 61-value feature frames from the
  stored policy inputs and fixes seed-disjoint splits once. Split tensors are materialized lazily (the test
  split only for the final evaluation). Each candidate has fresh weights, optimizer, normalization and
  sampling seed. Complete resume skips data preparation when no candidate needs training.
- CLI flags, output folders, raw CSV schemas and native Slurm/PhysX execution routes are unchanged.
  Source fingerprints change after this refactor; in-progress studies keep their existing identity guard.

Native BC flight startup is bounded separately from its simulation budget: no status receipt within 180 seconds
fails the batch and retains all outputs. The launcher writes a Python traceback every 60 seconds during Isaac
initialization; this diagnostic stops once initialization returns. Normal flight time still uses the job budget.

Resource samples retain normal early safety terminations as measured execution, without accepting the policy.
They scale from actual saved control steps and repeat short episodes through the measurement window.
Missing, stopped, partial or zero-row samples remain errors; the flight qualification gates are unchanged.

## Regional survey and current assets (2026-10-02)

Both Group 1 scene wrappers reference the immutable JWST v2 asset. Target render bounds now determine the
visual centre; authored safety radii are unchanged. `group1_survey.py` uses `label_zone_contract/v1_r4` class
names and remaps current v2 meshes by inherited `semantic:class`. Old v1.1 mesh coordinates and candidate
zone radii are not reused. Current extraction finds 19 mirror meshes and 354 sunshield-related meshes.

`unique_coverage_fraction` remains whole-target directional coverage and the gate's floor. Immediately after
it, both `telemetry.csv` and `episodes.csv` contain `mirror_coverage_fraction` and `sunshield_coverage_fraction`.
Each estimates area seen from 512 deterministic, area-stratified surface samples. All labelled area remains
in the denominator, including internally hidden surfaces; the two regions need not reach 100% together.
Observations require the actual optical frustum, incidence at most 75 degrees, no intervening target triangle,
and at most 2 cm per physical sensor pixel. Double-sided meshes allow either face. Measurement runs once per
simulation second in INSPECT/HOVER; coverage accumulates for the episode. These are Group 3 geometric settings,
not a published optical acceptance claim. They do not prove illumination, recognition or defect detection.
Old records and Simple leave regional cells blank (unavailable), not zero.

New runs default to `inspection_mode=total_nbv`, `survey_mode=directional`.
The original 256-direction planner remains unchanged. Segment mode uses a separate component planner
and 4096 stable samples, with thresholds, task history and automatic completion Hover.
The old hybrid regional navigation is retired; specific legacy mirror/sunshield selections migrate to
Segment tasks. Any BC model may fly Segment mode in JWST/Solar; its region checks are shown as verification
status only (HOW_TO_USE, BC workbench Step 6). See [Segment NBV](SEGMENT_NBV.md).

Solar now reads the snapshot's hash-verified `solar/attempt/outputs/reference_paths.json` and
referenced NPZ, copied from `solar_system_observatory/versions/v3`. Positions are SSB ECLIPJ2000 metres, sampled at epoch TDB plus simulation seconds without
extrapolation. Fixed display axes have +Z away from the epoch Sun and +X projected ecliptic north; positions
are translated relative to JWST. Our overview controls, sphere visuals, lighting and capture guards remain.
The observatory controller is not launched. Optional Solar dynamics load the pinned environment-force
implementation through our adapter; G3-05 qualification remains separate.
The replaced local Solar binary is archived in this task's `before.zip`, outside the runtime package.

### Scripted inspection mode and component selection

CLI, Dashboard and native Isaac share Total NBV / Segment NBV. The component task supports
mirror, structure, sunshield, bus, solar_array, antenna, sensor and mli on JWST/Solar.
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

Every new command starts fresh visits at zero, uses sequential/per-region completion and must reach
`segment_coverage_target` separately in each region. Original Total direction coverage and all eight
historical surface ledgers continue independently. Both directions of runtime mode switching are supported
during legal automatic Inspect/Hover, without restarting the flight; historical coverage cannot pre-complete
a fresh visit. Valid current-region observations count during travel after the command/selection boundary.
Reaching the target enters `finishing`: the vehicle still reaches a component view within 1 m and confirms
its aim sample is visible in a fresh measurement before completing the visit. The last completed visit
then enters physical Hover at that part; Abort/Return also requires rejoining that visible view.
Regional replanning also tests the current shell direction and nearby 10/25-degree arcs, aiming at
unobserved surface samples. Nearby and distributed-shell views compete by new gain against travel and
pointing cost. Regional clear-view optics require sidedness, FOV, incidence within 75 degrees,
projected resolution and actual occlusion. The original Total optical rule is unchanged. Actual transit observations can retire an already
satisfied goal. Arrival alone cannot retire a goal before an actual target observation or its timeout.
Manual Hover keeps its fixed anchor and completes a visit only after settling at a valid component view.
When useful goals run out, up to three repair passes add at most 24 optical/ray-validated oblique views
each; at most four useful attempted views receive one retry. Neither predicted views nor arrival add
coverage. Global/aggregate settings are retired for new launches; exhausted searches remain incomplete.
The nearby-view and Hover refinements are local experiments, not native 95% qualification for all regions.
Dashboard total/regional/history chart
choices only change the display. Full usage, compatibility limits and output
examples are in [SEGMENT_NBV.md](SEGMENT_NBV.md).

The shared recorder writes one `jwst-gate-v2` result with Common, Total and Regional sections.
`metrics.py` owns those checks and visit evidence; `FlightTasks` exposes the same saved result and available
downloads to CLI and Dashboard. `dashboard_static/gate_view.js` renders the verdict without recalculating it.
Task ledgers and sampling geometry travel with qualification reports and episode exports. The qualification
tool distinguishes byte identity from strict, hash-authenticated comparison of legacy CSV fields.

## Manual photos (implemented October 2; workstation checked October 3)

Dashboard and native Isaac share the `take_photo` CLI/worker command. It saves one synchronized RT/PT pair
in each selected `group2/{optionA,optionB}/manual_capture/<flight-id>/step_<step>_<capture-id>/` folder.
A has camera pose/motion `frames.csv` / `labels.csv`; B has `pairs.csv` / GT. Both retain capture timing
and metadata. The camera is initialized on demand when automatic capture is off. Manual photos are never
evicted by automatic retention and remain visible after Stop. Automatic images use each selected option's
`auto_capture/`; historical date-named manual folders and `group2_capture/` roots remain readable.
`interface/group2/manual_capture.py` owns permanent one-shot storage; `group2_capture.py` shares the same
physics guard and renderer with automatic images. Control/status is in `interface/flight_control.py`.
See HOW_TO_USE for commands, directory layout and native validation limits.

## Interactive sessions and optional Solar forces (2026-10-02)

`interface/flight_session.py` owns one live Isaac application and a succession of independent flight
records. `flight_control.py` carries Start/Stop/Close; Dashboard, native UI and live CLI share the rules.
Stop saves a flight; Close ends the owned GPU allocation. Headless and automated BC jobs still exit.
Native fields come from `run_config.native_form_fields`; browser edits use that same validated configuration.
Scene, manual flight/camera, lighting and capture precede controller settings in both interfaces.

`autonomous/environment/orbital_dynamics.py` owns stable differential point-mass gravity. The optional
`interface/group1/group1_solar_dynamics.py` adapter loads verified Solar v3 ephemerides, GMs, Earth harmonics,
solar pressure and eclipse rules. `isaac_physx_bridge.py` adds the resulting force/torque to the actuator
wrench at each physics substep. PhysX remains the only Inspector integrator; mass, inertia, propulsion
and relative speed limits stay unchanged. The model uses fixed-orientation axes with a translating JWST
origin; it subtracts the published target acceleration. It does not run the Group 1 proximity controller.

`solar_dynamics` defaults to false and is rejected outside Solar. BC optimization accepts the same switch;
later stages inherit the teacher's setting. Checkpoints pin the force model, epoch, geometry and data hashes.
JWST/Roman and existing BC contracts retain their previous dynamics. See HOW_TO_USE for controls and limits.
The initial local checks and workstation CPU force probe are recorded in
`outputs/interactive_sessions_solar_2026-10-02/RESULTS.md` at the workspace root. Later native session,
capture and recording checks are in
October 3 workstation evidence (`../outputs/u2_workstation_validation_2026-10-03/RESULTS.md`).
The Solar adapter now recognizes the frozen v3 schema. Fresh native tests completed 10 steps each in
background-only and orbital-force modes. Both recorded the v3 ephemeris metadata; only the latter enabled
`solar-v3-relative-physx-v1` and saved finite, nonzero external forces/torques. Their delivery packages passed
91 and 96 checks respectively, with no failures and two skips each. The earlier 100-step Solar check had
loaded the scene without starting its ephemeris updater and is not playback evidence. Longer controller
stability, station-keeping versus RK4 and full G3-05 acceptance remain unverified. Launcher errors now print
the real exception and return a nonzero exit status.
