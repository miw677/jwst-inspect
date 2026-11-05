# Total NBV and fresh regional inspection

This feature is implemented on `hzhang/scripted_bc_label_segmentation_g2_gt_integration`, starting at
`aa9a2801c43a7a9049b53bd76fdc5d6b36a0afdb`. It is opt-in. Thrust, speed limits, safety radii, external
asset pins and the executing account's output roots are unchanged.

## Choose the inspection task

| Setting | Navigation and completion |
| --- | --- |
| **Total NBV** (default) | Original 256-direction NBV and original Scripted controller. Directional cycles and cumulative unique coverage retain their existing behavior. |
| **Segment NBV / regional inspection** | Select one, several or all eight component families. Each selected region receives a fresh visit from zero. Choose the initial region using its best predicted view from the current position; keep it until fresh coverage reaches the threshold and a current measurement verifies arrival at its component view, then score the remaining regions from the actual position. Every selected region must pass before Hover. |

Only these two flight modes remain. The internal regional mode token is still `segment_total_nbv`.
Sequential/per-region is the only regional planning/completion behavior. Old global/aggregate results
remain readable, but those settings are rejected for new flights rather than silently reinterpreted.

Segment mode supports single-Inspector Scripted flights in JWST and Solar, including a BC model's teacher in
the Step 6 Live flight, and any BC model in Step 6 Live flights at the checked 95 % target (its Viewpoint goals
and region-check states are shown as verification status only); the region checks themselves fly Segment NBV as
ordinary Live flights. Roman, Simple, PPO, BC teacher optimization and GPU batch flights (demonstration
collection, DAgger and Stage 5 assessment) reject this mode explicitly.
Roman has its own semantic label registry (15 declared classes, 14 present on the pinned visible target
meshes); its combined solar-array/sunshield class differs from the JWST taxonomy. It retains original
Total NBV, with no new eight-family regional history, regional tasks or Option B component GT.
The branch name does not imply that a segment BC model has been trained or qualified.

The old `mirror`/`sunshield` inspection selectors migrate to a single-region Segment task at the saved
threshold (95% when omitted). The old hybrid `survey_mode=regions` with whole-target intent is retired:
choose Total or Segment explicitly. Historical results remain readable. Old directional configurations
retain their stored motion values. Configuration schema is `jwst-run-config-v11`; new flights declare
`inspection_task_semantics=fresh_region_visit_v1` to distinguish fresh visits from historical cumulative tasks.

## Labels and surface samples

Group 1 mesh labels identify physical surfaces. Group 2's semantic families provide the shared grouping.
The eight inspection regions are not eight different spacecraft or eight fixed flight paths.

| Region | Fine semantic classes | Component mask ID |
| --- | --- | --- |
| mirror | primary_mirror_segment, secondary_mirror | 1 |
| structure | secondary_support_strut, unclassified_structure, mirror_backplane_support, deployment_tower, stray_light_baffle | 2 |
| sunshield | sunshield_membrane, sunshield_boom | 3 |
| bus | spacecraft_bus, isim_enclosure, propulsion_component | 4 |
| solar_array | solar_array_panel | 5 |
| antenna | antenna_dish | 6 |
| sensor | star_tracker | 7 |
| mli | thermal_blanket | 8 |

Each family starts with 512 deterministic, area-stratified mesh samples: 4096 in total. They are coverage evidence,
not 4096 flight destinations. `surface_samples.npz` records sample ID, region ID, local position, normal,
triangle ID, barycentric coordinates, area weight and double-sided status. `surface_samples.json` records
the geometry/taxonomy provenance and NPZ SHA-256. Samples are stable within the pinned geometry and sampler.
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

The regional planner initializes from the saved camera witnesses, preserving every sample's usable
view. It validates the shell radius, camera rotations, runtime aim agreement and actual visibility of
assigned samples before accepting them. Shared views can cover many points; the 4096 samples are not
4096 flight destinations. Gain is ranked against travel and pointing cost, with bounded nearby/full-shell
search and useful retries available for actual residuals. Candidate IDs stay append-only.

`component_clear_v2` requires incidence at most 75 degrees and projected surface resolution at most
0.02 m/pixel: distance / (minimum focal pixels * incidence cosine). Authored sidedness, camera FOV and
full original-mesh occlusion still apply. The legacy `surface_detail_v1` retains its original calculation.
`SurveyGeometry.visible_samples` and `visible_sample_pairs` share the scalar optical predicate;
`TensorSurfaceSurvey` implements the same rule for tensor observations.

`surface_survey.aim_camera_rotation` includes the rotated camera mounting offset and fixed goal optical
up. Predictions and normal regional guidance retain this calibrated attitude. Near its pointing pole,
`SegmentNBVPlanner.attitude_guidance` uses the current real camera up for a smooth local roll correction;
the candidate endpoint still restores the verified pose. `SegmentScriptedFlightController` supplies the
current quaternion through the same controller call. Only active regional Inspect/Hover rows use this
logic; other phases and Total delegate to the original controller. Existing
torque limits, braking, speed, safe radius and episode length are unchanged. Predicted visibility never
adds coverage; actual camera observations and final arrival/Hover evidence remain necessary.

At each regional replan, `_nearby_candidates()` additionally aims from the current shell direction and
10/25-degree neighbouring arcs. This search is independent of the target normal direction; every proposed
view must still pass the existing calibrated optical/occlusion checks. It considers at most 24 distributed
and nearest remaining sample targets, adds at most 12 views per search and permits 32 searches per region
per command. All useful views compete using the same gain/cost score, with ranked gain capped at the
number of samples still needed for this visit's threshold. Once one sample is missing, a distant
four-point view gets no extra completion benefit over a valid one-point view. Actual observations still
record every distinct visible sample, even beyond the threshold. Candidate IDs remain append-only. The visit
history reports `nearby_searches`; no CSV column, sample identity or gate threshold changes.

Actual transit observations retire a goal when all of its predicted missing samples have been measured.
A reached goal otherwise needs an actual aim-sample observation before the two-second dwell can retire it;
an unverified pose waits until its existing timeout. The wider repair/retry search remains bounded.
At that timeout, a reached pose with real camera measurements but no new coverage is remembered for this
visit. A candidate within 0.25 m and 2 degrees of its aim direction cannot repeat the same failed
prediction; a different position, direction or newly predicted sample remains eligible. This handles
prediction/actual-camera differences without crediting predictions or discarding surface samples.
Non-measurement steps cannot mark a view failed, and a new command clears this failure history.
This is a local implementation experiment, not native all-family 95% flight qualification.

Only the actual camera pose can add coverage, once per simulation second during Inspect/Hover. Valid
active-region observations count during travel as well as at a waypoint, after the task/region selection
boundary; the image used to choose a new region cannot also count for that visit. A sample
must be in the optical frustum, face the camera on an authored inspectable side, have no intervening
target triangle, meet the 75-degree incidence bound and projected surface scale of 2 cm per pixel. Double-sided
surfaces accept either face. These geometric clarity criteria do not establish lighting or defect recognition.
Predicted visibility, visiting a waypoint and timeout never count as observation. Lighting, recognition
and defect detection are not established by these geometric tests.

## Three independent coverage records

1. **Original direction coverage:** `coverage_fraction` is the current Total NBV cycle;
   `unique_coverage_fraction` is episode-wide unique direction coverage. Actual regional flight continues
   updating both under the original rules. The current cycle can restart under the original full-cycle rule;
   starting a regional task does not clear either record or add regional percentages to it.
2. **Historical surface coverage (separate opt-in):** `region_history_enabled` defaults to false (BC Live flights,
   Step 6 and CLI `--playback`, default it on in JWST/Solar).
   When enabled, each sample has one episode-wide observed bit and all eight families can accumulate
   incidental observations. While disabled, historical CSV cells are blank and charts show gaps; the bitmap
   is frozen. Re-enabling resumes future measurements without crediting images from the disabled period. Per-family fraction is distinct historical samples / 512;
   `selected_sample_coverage` uses 512 Ã— selected families and `whole_sample_coverage` uses 4096.
   These are auxiliary records, not new regional task completion criteria or square-metre percentages.
3. **Fresh regional visit coverage:** `region_visit_coverage` is distinct valid observations during this
   visit / 512. Every new regional command creates new visits at zero. A sample can count in each separate
   visit, but only once within one visit. Previously recorded images and historical sample bits do not count.

For example, Mirror may have historical surface coverage 100% while original unique direction coverage
is 80%. Requesting Mirror creates a new visit at 0%; observing 180 samples makes this visit 35.16% while
the historical Mirror value stays 100%. At least **487/512 = 95.12%** fresh samples are needed for a 95%
target. Direction coverage changes only when the original rule detects valid direction coverage.

Default Total with history off does not load the eight-family geometry, observer or candidates.
Enabling history loads only the optional observer. The first regional task loads its planner on demand;
returning to Total restores the original navigation. The ordinary two-family surface survey and original
256-direction planner remain separate. Legacy area-weighted fields are not fresh-visit metrics.
A regional task works with history off: requested fresh observations still count toward its own target.

## Runtime switching and Hover

The shared command is `inspection_task`. `mode=segment_total_nbv` requests a new regional task;
`mode=total_nbv` resumes original Total NBV from the actual position. Either direction is available repeatedly
during legal automatic Inspect/Hover, including before a regional task completes. Switching does not reset
run/episode, physical state, time, fuel, safety history or original directional coverage. An unfinished
replaced task is retained as superseded; returning to Total retains an unfinished task as interrupted.

For multiple regions, every selected region must undergo its own visit. Incidental Bus observations while
checking Mirror update Bus history but do not pre-complete its pending fresh visit. A region must reach a
valid observation position and acquire new optical measurements; being already at a suitable position does
not require a deliberate departure/return. Selection scores fresh missing samples, not historical gaps.

Reaching the coverage target while travelling sets `region_visit_status=finishing` and retains the
component goal. Completion additionally requires the vehicle within 1 m of that goal and its specific
`candidate_sample_id` visible in the current optical measurement. The observer requests this aim sample
even when it was already covered. If a reached/timed-out goal cannot verify the aim point, the planner
tries another valid component view with the same bounded search/retry limits. Coverage is retained.

After every selected visit meets both conditions, the existing physical Hover holds the last verified
component-view position: braking and time/capture continue. After Abort/Return, a completed task must
rejoin that view and verify it again before re-entering Hover; recorded completion history stays frozen.
A new regional command starts fresh visits; switching to Total resumes the old planner. Pause/Resume and manual Hover/Continue during an unfinished visit preserve its progress.
During manual Hover, completion additionally checks the fixed Hover anchor is within 1 m of the component
view and the vehicle has settled at that anchor under the existing position/speed tolerances. Sliding past
a valid view cannot qualify a different final anchor. The regional gate may reuse a real settling event
that preceded coverage completion only within the same uninterrupted Hover/task and only for the new
`reached_visible_target_v1` contract. Total and historical gate behavior remain unchanged.
Abort/Return, automatic recovery, fuel protection and manual ownership retain priority. Commands are bound
to the episode and applied at a control-step boundary; queued is not applied. Retrying the same durable
request does not create a second visit; sending a new operator command does.

Every retained or replacement sample has a verified clear view before entering the fixed 512-per-family
denominator. Actual flight must still reach enough usable views within its budget; 95% or 100% is a
requested threshold, not a guarantee for every seed. Exhausting useful candidates plus the bounded repairs/retries reports `no_valid_view`; the episode
can also reach its step/time budget without completion. Neither case silently removes difficult samples or
claims success. An unfinished region is not skipped to declare the task complete. No valid view enters
safe Hover and leaves the reason available to the operator; a new task or Total command can be requested.
Candidate predictions and current sensor geometry still require actual-flight and multi-seed qualification.
The optional adapter audits sampled closed, consistently wound mesh components using signed volume and
corrects inward measurement normals. That orientation operation preserves sample positions/IDs and render
topology; the exterior policy above replaces excluded or unwitnessed slots within the same family.
Open or ambiguous components retain their authored normals. Shared exact-component analysis lives in
`surface_exposure.closed_mesh_normal_signs`; provenance records every correction.
Antenna Omni meshes were already inward in the pinned USD; positive transforms and the adapter did not
create that inversion. Normal correction, contact sampling and additional views require actual-flight
validation; none guarantees that every family reaches 95% for every seed or episode budget.

## Shared controls and CLI examples

Dashboard and the native Isaac Flight controls panel use the same validated configuration as CLI:
**Initial inspection mode**, eight region checkboxes, a coverage target and **Record regional history**.
The history checkbox is independent of navigation mode, both before flight and at legal runtime boundaries. Dashboard shows the target as
percent; native/CLI use a fraction in (0, 1]. The two running-flight buttons are **Start regional inspection**
and **Switch to Total NBV**. Old Total-only coverage angle and angular waypoint tolerance are disabled in Segment mode.
Task controls can update the running task only during a legal Inspect/Hover state; other fields remain
next-flight settings. Scene/policy changes do not turn a saved BC model into a segment controller.

After the existing PowerShell setup in [HOW_TO_USE](HOW_TO_USE.md#21-start-using-the-cli):

```powershell
# Original inspection, unchanged planner.
& $python -m launchers.run_cli --host $ws --project $project --controller scripted --scene jwst --mode headless --inspection-mode total_nbv

# Original inspection with optional historical surface measurements.
& $python -m launchers.run_cli --host $ws --project $project --controller scripted --scene jwst --mode headless --region-history

# Two components, each must reach 95% before task completion.
& $python -m launchers.run_cli --host $ws --project $project --controller scripted --scene jwst --mode headless --inspection-mode segment_total_nbv --segment-regions mirror bus --segment-coverage-target 0.95

# All eight (the default selection), each inspected afresh, with same-frame labels.
& $python -m launchers.run_cli --host $ws --project $project --controller scripted --scene solar --mode webrtc --inspection-mode segment_total_nbv --segment-coverage-target 0.95 --capture-semantic-gt

# An existing flight: start/restart a fresh visit, then return to Total at any eligible boundary.
$run = "YOUR_FLIGHT_RUN_ID"
& $python -m launchers.run_cli --host $ws --project $project --run-id $run --command inspection_task --command-arg mode=segment_total_nbv --command-arg regions=mirror,bus --command-arg coverage_target=0.95
& $python -m launchers.run_cli --host $ws --project $project --run-id $run --command inspection_task --command-arg mode=total_nbv
& $python -m launchers.run_cli --host $ws --project $project --run-id $run --command region_history --command-arg enabled=true
& $python -m launchers.run_cli --host $ws --project $project --run-id $run --command region_history --command-arg enabled=false
```

Keep the existing Slurm resources and account output settings. Add `--dry-run` to inspect the resolved
configuration before launching. Direct native commands use `launchers.run_autonomous` and
`--scene-source group1 --group1-scene-mode jwst`; native flight execution still belongs inside Slurm.

For an existing flight, the native command interface is:

```bash
python -m launchers.run_autonomous --control-dir /path/to/active/metrics --command inspection_task \
  --command-arg mode=segment_total_nbv --command-arg regions=bus,solar_array --command-arg coverage_target=0.95
python -m launchers.run_autonomous --control-dir /path/to/active/metrics --command inspection_task \
  --command-arg mode=total_nbv
```

This command only writes the existing flight-control request; it does not launch another simulator.
Check the authoritative `last_flight_command` and task ID in recorded status/manifest for acknowledgement.

The Dashboard coverage card has **Total coverage / Regional history / Current inspection** view buttons.
They send no flight command. Total always shows the original direction curve plus episode unique coverage.
Regional history plots all eight sample fractions measured while history is enabled, including during Total flights. Regional inspection follows
the latest visit or a selected historical visit, with its own zero baseline, target line, region and visit
number. Different visits are never joined into a 95% â†’ 0% line. Manual chart selection survives polling;
unavailable measurements remain gaps instead of becoming zero. Old Segment archives are labelled as
cumulative surface results, not fresh visits.

## Output contract

Normal results use `/data/scratch/<account>/jwst_output/`; hzhang uses `/data/scratch2/<member>/jwst_output/`.
Policy/entry-point flight records retain their existing layout. Selected A/B deliveries use
`group2/optionA/auto_capture/<run-id>` or `group2/optionB/auto_capture/<run-id>`, with matching
`manual_capture/<run-id>` roots. U2 belongs to optionA. Explicit output overrides remain supported;
historical capture and test roots are not moved.

`telemetry.csv` uses `jwst-telemetry-v13`; `episodes.csv` uses `jwst-episode-metrics-v14`.
Existing column meanings are retained and fresh-visit fields are appended. Blank component measurements
when history is disabled or unsupported mean unavailable, not zero. Fresh visit fields remain available
when a regional task is active with history disabled. Online and offline summaries share
the same accumulator. A single `gate.json` separates common, Total and regional checks.

| New fields | Meaning |
| --- | --- |
| inspection_mode, inspection_task_id | Planner mode and current task identity |
| selected_regions, active_region | Pipe-separated task selection and the current visit's component |
| segment_planning_mode, segment_completion_rule, segment_coverage_target | Sequential, per-region and requested fraction for new tasks; old values remain readable in archives |
| inspection_task_status, inspection_task_completed_event, region_switch_event | State and one-step transition events |
| selected_sample_coverage, whole_sample_coverage | Cumulative sample fractions with the denominators above |
| observed_sample_count, total_sample_count, coverage_as_of_step | Whole observed count, 4096 and measurement-state control step |
| mirror_sample_coverage, structure_sample_coverage, sunshield_sample_coverage, bus_sample_coverage, solar_array_sample_coverage, antenna_sample_coverage, sensor_sample_coverage, mli_sample_coverage | All eight per-family fractions, including incidental observations |
| inspection_task_semantics | `fresh_region_visit_v1`; never interpret an older cumulative task as a fresh visit |
| region_visit_id, region_visit_status, region_visit_start_step | Identity, lifecycle and recorded start of this visit |
| region_visit_observed_count, region_visit_sample_count, region_visit_coverage | Fresh observed count, 512 denominator and fraction for this visit |
| region_visit_completed_event, region_inspection_available | Completion boundary and runtime regional-task capability |

The episode summary also records task and visit counts, including completed counts. `inspection_tasks.json`
uses `jwst-inspection-tasks-v2`, preserving each task's selection, threshold, visits and final outcomes
instead of overwriting earlier tasks. New tasks declare
`completion_view_rule=reached_visible_target_v1`. Each completed visit records `completion_view` with
`step`, `candidate_index`, `target_sample_index`, `distance_m` and `target_visible=true`; unfinished visits
keep it null. Per-visit `adaptive_passes` and `retried_views` expose the bounded search actually used.
These fields extend the JSON sidecar without adding CSV columns or changing fresh-visit sample semantics. `task_success` also requires
the existing episode safety and accepted-abort completion conditions; coverage completion alone does not
erase a violation. RGB frame metadata retains the pre-action task context. The compact A/B tables identify the captured
images for joining with run/episode/step records; historical wide archives use `flight_data.csv`.
A post-action telemetry row must not be assumed to describe the same camera state.

Keep `telemetry.csv`, `inspection_tasks.json` and `manifest.json` together when replaying results offline.
The task sidecar carries run identity and commands/visits that can begin and end between recorded steps.
CSV alone can reconstruct only visits represented by its real telemetry rows; it cannot recover unrecorded
command boundaries. The recorder does not invent extra physics rows to represent those commands.

### Gate and result access

`gate.json` uses `jwst-gate-v2` and `sections.common`, `sections.total`, `sections.regional`.
Common retains the existing safety, standoff, abort and formal episode-count checks; `safety_passed`
distinguishes safe records from a complete qualification batch. Total retains the original directional
coverage criterion and applies only when Total inspection was actually exercised. Regional checks each
accepted task and fresh visit against its own threshold, counts and completion/Hover evidence. Tasks that
declare the new completion-view rule also require valid recorded arrival/visibility evidence; legacy
histories retain their original declared contract. Pure regional
tasks do not need 95% whole-target directional coverage. Historical component coverage cannot pass a fresh visit.
Interrupted, superseded, unfinished or unsupported task evidence stays visible and cannot become a pass
by selecting Total later. A continuous single flight may complete its requested visits without qualifying
the formal multi-seed mission gate. Existing pure Total verdicts and legacy check names remain available.

CLI status and Dashboard read the same saved gate and task ledger through `FlightTasks`. Both expose only
files actually available for the selected run. Downloads include `telemetry.csv`, `telemetry.jsonl`,
`episodes.csv`, `gate.json`, `manifest.json`, `inspection_tasks.json`, `surface_samples.json`,
`surface_samples.npz`, `propellant_ledger.csv`, `solar_dynamics.csv` when produced, and `worker.log`. Image/GT files remain in the
existing Group 2 image archives and handoff manifest; they are not duplicated into numerical telemetry.

Qualification copies the task ledger and geometry provenance with its small result bundle. It validates
fresh regional records separately from the original Total baseline. An additive CSV schema comparison
reconstructs the original CSV columns with the original UTF-8/CRLF format and requires both resulting
SHA-256 values to match the canonical baseline. It reports legacy-field equivalence, never byte-identical
full output. No private reference files are needed, and the canonical baseline pointer is unchanged.

## Factory GT and the Group 2 boundary

Enable **Save semantic GT** / `--capture-semantic-gt` in a camera-enabled JWST/Solar flight. Headless physics
does not create viewport images. Capture retains the pinned Factory renderer and class helper; it does not
run Group 2's random scene factory or alter the flight. A temporary USD session layer translates inherited
mesh labels for the Replicator semantic annotator and is removed when capture closes.

One successful frozen physical state publishes these files together:

| File | Consumer meaning |
| --- | --- |
| rgb_rt.png, rgb_pt.png | Same optical camera, pose and resolution, different renderers |
| semantic_segmentation.png | Factory-compatible colorized fine-class GT, captured with RT |
| class_mapping.json | Exact color-to-fine-class mapping plus family and component ID |
| component_ids.png | Additional uint8 family mask: background 0, eight components 1â€“8, inspector 9, unlabelled/ignore 255 |
| component_labels.json | Taxonomy/version, IDs, resolution and visible pixel counts |

Metadata declares `group3-live-capture-v3`, GT verification, render product, camera calibration, truth pose,
same-state freeze result, frame identity and inspection task/visit context. Fresh-visit metadata is carried
through `frame.json`, image-linked `flight_data.csv`, manual photos and U2 records; it does not add semantic
classes or change masks/mappings. RT/PT/GT are committed atomically for automatic
archives and manual photos. GT includes the full image, including unselected parts; image pixel counts are
not surface coverage. GT remains supervision/evaluation output and never replaces truth navigation inputs.

Export a finished archived episode from the existing workstation Python environment:

```bash
python -m interface.group2.component_gt --episode-dir /path/to/retained/episode --output /path/to/new/factory_export
```

Pass multiple episode directories after one `--episode-dir` option. The destination must be new. Export verifies completed capture
metadata, all paired files, image dimensions, mapping and freeze evidence; it writes hashes and provenance.
It supplies the existing Group 2 filenames (`rgb_rt_f*.png`, `rgb_pt_f*.png`,
`semantic_segmentation_f*.png`, `segmentation_classes_f*.json`) plus `splits.json`, additional family masks
and frame metadata. Splits group initial seeds so a trajectory and its RT/PT twin cannot cross partitions.
Very small exports can have empty validation/test partitions; these are development datasets, not registered
benchmark/B3 evaluation sets.

The earlier GT integration check used Group 2 `perception_baseline.py` at published source `139a127` to index
and load four native RT/PT frames and decode all eight component IDs. This is previous format evidence,
not a new native fresh-visit qualification. Its existing UNLABELLED handling maps
to background; the extra 255 ID mask preserves the distinction for an explicitly agreed future consumer.
No Group 2 files or pinned dependency versions were changed. This validates format compatibility, not model
training, image-to-pose navigation, defect localization or R2P performance.

## Measured at the gate's scale (2026-10-19)

The qualification tool flies the regional module on the gate's 100 seeds: `python -m launchers.run_qualify --campaign segment-all`
and `--campaign segment-<family>` for each of the eight families (continuous flights with the family selected), reporting the
regional metrics (visits requested and completed, visit coverage, per-family sample coverage, pointing) against the reference
runs with bootstrap intervals. Evidence folders: `/data/groups/autonomous/runs/qualify/<head>_campaign-segment-<name>/`; the
first complete set is on `95e3abc` and `28bcdf6` (2026-10-17 to 10-19): zero safety events and every abort complete in all nine,
a single family completes its fresh visit on nominal flights, the eight-family tour reaches about two families in the episode
budget. Level 3 also flies one `smoke-segment`. The tool's guide: `qualify/README.md`; the index entry: `code_explain/WHERE_TO_LOOK_AI_read.md`
"Optional regional module".

## Code ownership

| Owner | Files and reuse |
| --- | --- |
| Core planning | `autonomous/environment/regional_inspection.py` owns optional activation/history; `segment_nbv_planner.py` owns fresh tasks/visits and sequential selection; `surface_survey.py` measures history and requested repeat observations; original `nbv_planner.py` keeps direction planning |
| Flight control | `autonomous/controllers/segment_scripted_controller.py` dispatches by active mode and reuses Scripted maneuver rules; `inspection_environment.py` owns switching/completion/Hover; `flight_loop.py` consumes commands |
| Geometry adapter | `interface/group1/group1_survey.py` extracts labelled triangles from the pinned asset; no planner moves to Group 1/2 |
| Shared configuration | `interface/run_config.py`, `launchers/run_autonomous.py`, existing unified CLI forwarding and `interface/flight_control.py` |
| User interfaces | Dashboard `app.js`, `telemetry.js`, `charts.js`, `index.html`; Isaac `isaac_flight_controls.py`, `isaac_scripted.py`, scene/runtime adapters |
| Recording | `autonomous/evaluation/recorder.py`, `metrics.py`, `regional_metrics.py`; optional region evidence is separate from original common/Total formulas |
| GT capture/export | New `interface/group2/component_gt.py`; existing `group2_capture.py`, `group2_storage.py`, `manual_capture.py`, `u2_recording.py` retain capture/storage ownership |
| Compatibility guards | BC model/evaluation/search and learning request validation reject unsupported Segment workflows; `qualify` has a bounded Segment smoke, not a new coverage gate |

Original thrust/speed models and external pin manifest are reused. Regression results and native evidence
are recorded separately from coverage qualification. Feature-branch publication does not qualify a
mission or update the shared runtime; deployment and merging remain separate operations.
The previous eight-family 95% native campaign did not complete. Fresh-visit semantics and low-threshold
switching tests must not be presented as evidence that all eight families can reach 95% or 100%.
