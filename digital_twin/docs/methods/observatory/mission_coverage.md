# Mission Coverage & Transfer Prerequisites

## Contents

- [Purpose](#purpose)
- [Reproducible Audit](#reproducible-audit)
- [Source Boundary](#source-boundary)
- [Arrival Event Validation](#arrival-event-validation)
- [Finite-Burn Continuation](#finite-burn-continuation)
- [Finite Stationkeeping](#finite-stationkeeping)
- [Current Scientific State](#current-scientific-state)
- [Next Computational Step](#next-computational-step)

## Purpose

We audit target coverage before solving the VERITAS round trip under G1-21, G1-22 and G1-23. A shared date does not establish that Roman has arrived, that an insertion candidate maintains an L2 orbit, or that VERITAS can reach it with its declared resources. The [current execution sequence](../../../research/studies/reuse_reproduction/protocols/native_observatory_v1.md) retains those gates.

The maintained `src/observatory/cli/data/fetch_mission_states.py` now provides an independent coverage mode. It checks every retained numerical sample against the original Horizons response, verifies source and CSV hashes, enforces target, origin, frame, correction, units and time scale, rejects missing or duplicate epochs, and checks sidecar bounds and sample cadence. Coverage union preserves source gaps. Common-target intersection never connects independently dated design curves.

## Reproducible Audit

Run the existing tool with the private attempt and a fresh output directory:

```bash
python tools/fetch_mission_states.py \
  --attempt "$OBS_ATTEMPT" \
  --audit-coverage \
  --output-directory "$OBS_COVERAGE_OUTPUT" \
  --refresh-headers \
  --boundary-states
```

Add `--mission-start-utc` and `--mission-end-utc` to audit a specific candidate interval. The output identifies uncovered intervals for each spacecraft. A missing interval is a prerequisite failure; it never triggers implicit extrapolation. Without `--refresh-headers`, only retained coverage is asserted. Fresh headers are cached only inside that evidence directory, with retrieval timestamps, URLs, bytes and checksums. New date evidence requires a fresh output directory.

The tool uses the attempt's configured leap-second kernel and records its hash. `OBS_HORIZONS_TIME_AUDIT_S` retains the existing documented default of `0.001` seconds for printed-epoch/cadence rounding; it does not bridge missing samples. Source-file classification is retained separately for definitive reconstruction, prediction and unclassified segment names. A source header's minute-precision boundary is verified by an actual vector request before its numerical state is retained.

`result.json` reports `input_audit=passed` separately from `status=prerequisites_unresolved`. Successful command execution means the audit ran and retained its evidence; it never means the mission is accepted. Original fetching behavior remains available without `--audit-coverage`.

## Source Boundary

Boundary acquisition requests two exact source epochs per target through the documented [Horizons vector API](https://ssd-api.jpl.nasa.gov/doc/horizons.html): the start of the source segment containing the last common epoch, and that common epoch itself. Output preserves the raw reply, all returned vector values, a CSV, the source segment identity and a six-state receipt in SI units, heliocentric ECLIPJ2000 and TDB. The segment header in the vector response must agree with discovery. The two endpoint samples are not promoted to an interpolated trajectory.

This supplies an exact position and velocity from which an explicitly qualified engineering continuation can begin. Convert its heliocentric state to the solver's SSB origin using the pinned Sun state at the same epoch. Never add a render origin or apply a camera-frame transform to this state. Current official predictions retain that label even when their epoch is in the past; the date alone does not make a predicted state reconstructed tracking.

The independently dated NASA MEM example remains separate. An unaccepted propagated candidate does not extend official coverage. The historical Roman insertion-time interval from the configured design paper is a planning comparison, not a measured arrival or an accepted mission event.

## Arrival Event Validation

The maintained preparation tool accepts the verified boundary receipt directly. It checks the source files and exact six-state, converts the origin at the same epoch, and propagates to the first Sun–Earth rotating-plane crossing. Event-only mode stops before insertion optimization:

```bash
python tools/prepare_design_trajectories.py \
  --attempt "$OBS_ATTEMPT" \
  --arrival-only \
  --boundary-receipt "$OBS_ROMAN_BOUNDARY_RECEIPT" \
  --output-directory "$OBS_ARRIVAL_OUTPUT"
```

The resulting branch retains daily atomic integration checkpoints, source and configuration hashes, the solved crossing, a refined integration and an `arrival_result.json` receipt. Resume the same frozen source, parameters and output directory after interruption; changed source or parameters create a separate branch. The receipt explicitly leaves insertion, finite thrust, stationkeeping and complete-mission acceptance unset. The historical arrival-age check is an engineering planning constraint, not evidence that the physical spacecraft will arrive on that date.

Run the independent validation across the entire source-to-arrival interval:

```bash
python tools/validate_design_trajectories.py \
  --attempt "$OBS_ATTEMPT" \
  --controlled-result "$OBS_ARRIVAL_RESULT" \
  --full-arc \
  --output-directory "$OBS_ARRIVAL_VALIDATION"
```

The independent RK45 integration calls the existing physical force service separately and compares every retained sample, with complete-horizon and independent frame checks. Its daily checkpoints preserve source hashes, initial state and solver settings; an interrupted validation can resume before its final result is written. A completed validation requires a fresh output directory for a rerun. Existing independent position, velocity and event-plane acceptance thresholds remain unchanged. `OBS_ROMAN_CHECKPOINT_S` controls checkpoint cadence, while `OBS_ROMAN_INDEPENDENT_RTOL`, `OBS_ROMAN_INDEPENDENT_POSITION_ATOL_M`, `OBS_ROMAN_INDEPENDENT_VELOCITY_ATOL_M_S` and `OBS_ROMAN_INDEPENDENT_STEP_S` control numerical accuracy independently of acceptance limits. Full-arc mode supersedes the short component-check interval without reducing sample coverage.

Arrival-only full-arc validation also solves the first RK45 rotating-plane crossing independently. It reports each event's timestamp and plane residual, the difference between their six-states at their own event times, and the RK45 plane offset evaluated at the original event time. Reconstructing a retained event in a second frame routine is a separate check and cannot establish independent event-location acceptance. If numerical error places the RK45 root just after the original endpoint, the validator may search one configured maximum integration step beyond that endpoint solely to locate the event; it reports the search and does not present it as a new mission leg. The event criterion uses the existing plane, position and velocity limits, with time difference reported explicitly. Failed earlier checks remain retained when numerical tolerances are tightened.

Run substantial integrations in the CPU partition through the pinned runtime with `tools/observatory/cpu_lane.py` (`--module` or `--script`); they do not open a renderer or require a GPU. Retain scheduler accounting, command arguments, frozen sources, progress, diagnostic plots and their sidecars with each private attempt. Analytic tests cover interrupted-chunk resume and corrupt checkpoint rejection; retained-source tests also reject changed frame, origin, time scale, six-state or source bytes.

## Finite-Burn Continuation

Run the maintained preparation entry point with the accepted independent event-validation receipt. The command checks the exact retained canonical arrival state and its source frame before extending it; an independently recomputed nearby event is validation evidence, not a replacement seed.

```bash
python tools/prepare_design_trajectories.py \
  --attempt "$OBS_ATTEMPT" \
  --finite-burn \
  --arrival-validation "$OBS_ARRIVAL_VALIDATION/result.json" \
  --output-directory "$OBS_FINITE_BURN_OUTPUT"
```

The engineering proxy in `config/observatory/design_trajectories.json` uses one internally consistent dated GSFC spacecraft dry-mass/propellant-load record and compatible Aerojet Rocketdyne manufacturer engine limits. The original manufacturer catalog is retained through its identified public mirror. It is not evidence that Roman flies that precise engine model. We keep the conflicting later flight-weight report separate and do not combine it with the older dry mass. The assumed inventory at the source boundary, absence of a known operational reserve, ideal torque-balanced bank, fixed inertial direction, midpoint specific impulse and unvalidated pressure/thermal/power/attitude constraints are explicit in every result.

The maneuver integrates position, velocity and propellant mass continuously with gravity, Earth harmonics, shadowed solar radiation pressure and a finite thrust resultant. Mass flow follows thrust divided by effective exhaust velocity; solar radiation acceleration changes with the declining mass while the optical area coefficient is held fixed. Engine count, thrust, duration, total impulse, specific impulse, dry mass, inventory and reserve are checked before propagation. A resource failure is not repaired by clamping negative fuel or inventing a maneuver.

The initial command reduces the arrival radial-rate and vertical-rate discrepancy. It is deliberately labeled an untargeted insertion seed. Separate adaptive DOP853 and RK45 runs compare the full seven-state arc at identical sample epochs, and closed-form mass balance is checked independently. The two numerical integrations share the declared physical acceleration implementation, so agreement is not advertised as independent force-model validation. Source-range corner cases keep the same command duration and report position, velocity and resource sensitivity; their rectangular parameter combinations are engineering scenarios, not measured joint engine performance or navigation covariance. The result cannot mark insertion optimization, attitude feasibility, stationkeeping or the complete mission accepted.

Numerical controls are `OBS_ROMAN_BURN_SAMPLE_S`, `OBS_ROMAN_BURN_STEP_S`, `OBS_ROMAN_BURN_RTOL`, `OBS_ROMAN_BURN_POSITION_ATOL_M`, `OBS_ROMAN_BURN_VELOCITY_ATOL_M_S`, `OBS_ROMAN_BURN_MASS_ATOL_KG`, `OBS_ROMAN_BURN_REFINEMENT` and `OBS_ROMAN_BURN_HEARTBEAT_S`. Acceptance uses the existing event convergence limits plus `OBS_ROMAN_BURN_MASS_TOL_KG`; `OBS_BURN_DIRECTION_TOL` controls unit-direction validation. Completed maneuver/scenario outputs are cached with the complete force/source/configuration identity. Changed inputs produce another branch. Retain failed preparation logs alongside successful results.

For constrained engineering targeting, use `--finite-burn-target` with the same arrival-validation and output arguments. Each trial integrates the complete finite burn, carries its final mass and optical area into a no-thrust coast, and solves the next rotating-plane crossing. The target is zero radial and vertical libration-frame rates at that crossing, subject to the historical insertion budget and post-burn vertical-rate bound. Duration is bounded by the sourced single-firing limit, remaining inventory and historical delta-v allocation; the optimizer cannot silently add engines. Steering uses a seed-centered stereographic chart that preserves the initial inertial direction exactly and passes smoothly through spherical-coordinate poles. Its excluded antipodal direction is recorded, and the local optimizer does not establish global optimality. This single-crossing result is distinct from sustained L2, stationkeeping, navigation covariance and mission-horizon acceptance.

The maintained solver now separates physical feasibility from fuel minimization. Feasibility correction uses an integrated-thrust vector, converts it to a finite firing duration through the rocket equation, and reduces the next-crossing rates plus any active post-burn vertical-rate violation. Backtracking rejects out-of-limit vectors before propagation and retains unsuccessful searches. At the duration boundary, permitted curved tangent probes retain the full vector displacement when estimating the Jacobian. A feasible result recenters the steering chart before fuel optimization begins; a failed feasibility result prevents that stage. Fuel optimization writes its actual iteration history and terminal solver status independently of candidate-evaluation counts. `OBS_ROMAN_FEASIBILITY_MAX_ITERATIONS` defaults to the existing optimizer iteration ceiling, `OBS_ROMAN_FEASIBILITY_DIFFERENCE_M_S` derives its default from the permitted thrust integral and configured difference fraction, and `OBS_ROMAN_FEASIBILITY_BACKTRACK_STEPS` and `OBS_ROMAN_FEASIBILITY_STEP_FRACTION` bound the correction search. The [pinned regression log](/data/groups/digital_twin/records/runs/reuse_reproduction/native_observatory_v1__20260918T014101Z__apmc5__c3fe99/attempt/outputs/validation/roman_finite_burn/07fee709fb89498a8ddace8378bf6355/pinned_tests_v8.log) and bounded independent source review cover the physical-boundary repair. The separate [trajectory submission receipt](/data/groups/digital_twin/records/runs/reuse_reproduction/native_observatory_v1__20260918T014101Z__apmc5__c3fe99/attempt/outputs/validation/roman_finite_burn/07fee709fb89498a8ddace8378bf6355/target_v8_submission.json) identifies the monitored numerical run, not an accepted insertion.

We retained complete candidate traces and fresh process/checkpoint evidence before retiring the spherical-pole search as an unsuccessful numerical search. Its repeated angular probes could not supply an independent physical steering direction. We did not infer physical infeasibility from this coordinate defect. The [retirement decision](/data/groups/digital_twin/records/runs/reuse_reproduction/native_observatory_v1__20260918T014101Z__apmc5__c3fe99/attempt/outputs/validation/roman_finite_burn/07fee709fb89498a8ddace8378bf6355/search_retirement_decision.json) preserves a different stereographic search because its latest candidates still showed small numerical improvement; elapsed time alone did not justify retirement.

`OBS_ROMAN_FINITE_TARGET_MAX_ITERATIONS`, `OBS_ROMAN_FINITE_TARGET_DIFFERENCE`, `OBS_ROMAN_BURN_MIN_DURATION_S`, `OBS_ROMAN_SHOOT_FTOL` and `OBS_ROMAN_TARGET_VELOCITY_M_S` configure the optimizer and its explicit acceptance. Every physical trial has a hashed burn/coast receipt and daily coast checkpoints. Completed trials are reused when the same frozen optimizer resumes. Retain the original untargeted coast, failed trials and terminal optimizer status. The complete target arc still requires independent propagation before any mission adoption.

Validate a retained target or complete candidate receipt with `tools/validate_design_trajectories.py --attempt "$OBS_ATTEMPT" --finite-burn-result "$OBS_FINITE_BURN_TARGET_RESULT" --output-directory "$OBS_FINITE_BURN_VALIDATION"`. This route independently propagates the complete finite burn and subsequent coast with RK45 through the separate physical force implementation, preserving the same declared mass-dependent solar-radiation model. It checks the exact accepted arrival, burn-to-coast position/velocity/mass continuity, every retained sample, and a separately solved next crossing. Its output preserves the targeting receipt's acceptance status; an accurately integrated unsuccessful design remains unsuccessful, and a candidate receipt carries no target acceptance. Daily checkpoints and the same independent numerical/acceptance controls support resume without loosening thresholds. This new validation route must be executed before its result can be cited.

We executed this check on a retained unsuccessful candidate. The [independent result](/data/groups/digital_twin/records/runs/reuse_reproduction/native_observatory_v1__20260918T014101Z__apmc5__c3fe99/attempt/outputs/validation/roman_finite_burn/07fee709fb89498a8ddace8378bf6355/candidate_independent_validation_v6/result.json) preserves full-arc errors, independently located crossing residuals and the separate original-timestamp plane diagnostic. The adjacent identity records the actual mission-force signature, resolved gravity settings and numerical runtime. The [pinned regression log](/data/groups/digital_twin/records/runs/reuse_reproduction/native_observatory_v1__20260918T014101Z__apmc5__c3fe99/attempt/outputs/validation/roman_finite_burn/07fee709fb89498a8ddace8378bf6355/pinned_tests_v6.log) includes near-section event tests and steering-chart continuity. These establish component integration and event-location evidence; the retained candidate still fails insertion targeting and supplies no sustained L2 acceptance.

Generate a diagnostic figure without rerunning the solver using `tools/validate_design_trajectories.py --attempt "$OBS_ATTEMPT" --finite-burn-plot "$OBS_FINITE_BURN_VALIDATION/result.json" --output-directory "$OBS_FINITE_BURN_PLOT_OUTPUT"`. The maintained route verifies the retained candidate, state arrays, numerical-error CSV and frame kernels before plotting the rotating-frame coast, finite-burn propellant use and independent errors relative to their existing limits. Its CSV and sidecar preserve plotted data and hashes, and the figure states target acceptance separately from numerical validation. The original-event-time plane diagnostic remains visible. Use a new private output directory to preserve earlier evidence.

## Finite Stationkeeping

We continue the exact accepted post-insertion state with a separately qualified engineering controller. The sourced five-calendar-year horizon is the full nominal target, with the elapsed-year checkpoint retained as intermediate evidence. Calendar anniversaries include leap days; the day-of-year UI does not constrain the mission. The source mission horizon cannot be shortened through the preparation entrypoint.

```bash
python tools/prepare_design_trajectories.py \
  --attempt "$OBS_ATTEMPT" \
  --stationkeeping \
  --insertion-feasibility "$OBS_INSERTION_FEASIBILITY" \
  --insertion-independent "$OBS_INSERTION_INDEPENDENT" \
  --output-directory "$OBS_STATIONKEEPING_OUTPUT"
```

The controller uses the sourced stationkeeping cadence, predicts the next rotating-plane crossing, and commands a finite burn only when its declared crossing and sampled visibility criteria fail. It never adopts preview states as actual motion. Corrections reuse the bounded physical-vector solver; the insertion-only vertical-speed bound is disabled at arbitrary orbital phases. The next-crossing vertical bound and ideal thrust orientation remain explicit engineering assumptions. Fuel minimization is not a prerequisite for testing this feedback law.

The same assumed engine pair carries cumulative per-engine impulse, on-time, firing count and fuel, including insertion. The on-time ceiling is conservatively derived from the manufacturer's lifetime impulse and the declared constant thrust; it is not a separately measured hardware lifetime. Available fuel never resets at an arc boundary. The original optical cross-section is preserved while SRP acceleration changes with remaining mass. Actual gravity expansion settings must match the independently validated insertion and are included in the branch identity. The manufacturer table's conflicting minimum-impulse unit entries are not adopted as a verified operating point.

Daily propagation caches and accepted control-interval checkpoints preserve progress. Resume reconstructs the cursor, exact physical state, mass, resource ledger, calendar cadence and intermediate checkpoints from the retained coast and firing artifacts before accepting saved state. Changed inputs require a new branch. Numerical interruptions retain the last accepted checkpoint; a scientific constraint failure remains a failed branch.

The first nominal continuation retained complete coast intervals, then failed at a correction search on the maximum single-firing boundary. This was a numerical search failure, not proof that no feasible physical correction exists. The repaired search projects trial directions onto the permitted norm interval and accepts them only after an actual propagated residual improvement. All firing, cumulative engine and fuel limits remain unchanged. A fresh branch may use `--stationkeeping-prefix "$OBS_FAILED_STATIONKEEPING_RESULT"` to reuse only the verified complete pre-correction coasts. Source routines, force dependencies, runtime versions, solver settings, policy, exact state and resource seams must match; previously commanded corrections cannot be imported across a controller change. Failed receipts are preserved. Prefix selection stops before any failed visibility envelope, and every retained no-correction preview must have passed with its trajectory hash intact. The final-coast regression prevents a failed last interval from being promoted to a completed horizon.

A change to any fingerprinted propagation routine, including a finite-burn input guard, rejects an older prefix even when the retained intervals contain no firing. The shared tests check current-implementation reuse and changed-implementation rejection separately; an externally supplied historical fixture does not override that rule. Continue an existing branch with its frozen source or start a new branch under the changed implementation without rewriting earlier receipts.

The subsequent branch also stopped at its first required correction. Its [retained search diagnosis](/data/groups/digital_twin/records/runs/reuse_reproduction/native_observatory_v1__20260918T014101Z__apmc5__c3fe99/attempt/outputs/validation/roman_stationkeeping/bd008f49003948168b2347b4737715ab/search_diagnosis_5511.json) reconstructs the local Jacobian from cached finite-burn probe trajectories and shows that projection turned the unconstrained Newton direction uphill. The next source branch tries tangent Gauss-Newton and projected-gradient alternatives only after that direction fails, with the same physical bounds and strict propagated merit improvement. The nonlinear boundary regression performs actual finite burns; a nonimproving fixture remains failed. The [review receipt](/data/groups/digital_twin/records/runs/reuse_reproduction/native_observatory_v1__20260918T014101Z__apmc5__c3fe99/attempt/outputs/validation/roman_stationkeeping/bd008f49003948168b2347b4737715ab/source_review_v7.json) records the independent bounded code review. This numerical repair is not evidence that a full-horizon physical solution exists.

The [run contract](/data/groups/digital_twin/records/runs/reuse_reproduction/native_observatory_v1__20260918T014101Z__apmc5__c3fe99/attempt/outputs/validation/roman_stationkeeping/bd008f49003948168b2347b4737715ab/run_contract_v6.json) retains primary-source hashes, measured coast timing, the forecast and its uncertainty, CPU allocation parameters and the external scheduler limit. The [pinned tests](/data/groups/digital_twin/records/runs/reuse_reproduction/native_observatory_v1__20260918T014101Z__apmc5__c3fe99/attempt/outputs/validation/roman_stationkeeping/bd008f49003948168b2347b4737715ab/pinned_tests_v6.log) include actual finite-burn resource continuity, corruption rejection and the changed-gravity source fixture. These are component results, not a completed stationkeeping horizon. The [stationkeeping monitoring handoff](/data/groups/digital_twin/records/runs/reuse_reproduction/native_observatory_v1__20260918T014101Z__apmc5__c3fe99/attempt/outputs/validation/roman_stationkeeping/bd008f49003948168b2347b4737715ab/handoff_status.json) names the current CPU job, frozen source, configuration, live log, accepted checkpoint and exact resume command. The earlier startup failure remains retained alongside its calendar-parser regression.

After nominal completion, use `tools/validate_design_trajectories.py --attempt "$OBS_ATTEMPT" --stationkeeping-result "$OBS_STATIONKEEPING_OUTPUT/result.json" --output-directory "$OBS_STATIONKEEPING_INDEPENDENT"`. This separate mode replays the same feedback policy with RK45 and the independent force service, carrying its own state throughout the full horizon. It never resets to nominal truth between control intervals. Position, velocity and mass differences retain the existing independent tolerances. Before integration, the validator requires the identical controller implementation and resolved policy, validates the nominal final state and resources against retained arcs, and checks actual control epochs and firing decisions rather than opportunity counts alone. The mode requires a completed nominal result before execution and review of its resulting evidence. Shared controller/frame code, sampled rather than continuous LEV bounds, operational pointing, navigation uncertainty and momentum-unload modeling remain declared limitations.

`OBS_ROMAN_STATIONKEEPING_YEARS` defaults to the sourced mission duration and may extend it. `OBS_ROMAN_STATIONKEEPING_CADENCE_DAYS` defaults to the configured source cadence. `OBS_ROMAN_STATIONKEEPING_BURN_REFINEMENT` defaults to `0.1` for the independent numerical replay. Existing propagation, feasibility, heartbeat and resource-tolerance knobs retain their definitions. All resolved source and runtime identities are retained with the attempt.

## Current Scientific State

The exact official source boundary and independently located arrival remain the sole starting state. The finite-burn feasibility correction now has a [passed one-crossing result](/data/groups/digital_twin/records/runs/reuse_reproduction/native_observatory_v1__20260918T014101Z__apmc5__c3fe99/attempt/outputs/validation/roman_finite_burn/07fee709fb89498a8ddace8378bf6355/feasibility_first/4ba2d7503c8a179a74bfd4dbfb85245499f72672a98a24926b2f69a4f0d19a02/targeting/feasibility/result.json). That receipt retains each accepted physical-vector correction, the unchanged next-crossing and vertical-rate criteria, the finite burn, coast, consumed fuel and all source assumptions. Fuel optimization is a subsequent computation and cannot retroactively establish sustained L2 feasibility.

The separate [independent full-arc result](/data/groups/digital_twin/records/runs/reuse_reproduction/native_observatory_v1__20260918T014101Z__apmc5__c3fe99/attempt/outputs/validation/roman_finite_burn/07fee709fb89498a8ddace8378bf6355/feasible_independent_validation_v9/result.json) passed the retained position, velocity, mass and independently located crossing checks for this feasible candidate. It records the complete sample count, resolved numerical settings, event-time difference and original-event-time plane diagnostic. Its `candidate_only_not_accepted` field means the input is a candidate receipt without a terminal fuel-optimization result; the separately linked feasibility receipt is the authority for the one-crossing design condition. Neither receipt accepts sustained L2 operation. The [older candidate figure sidecar](/data/groups/digital_twin/records/runs/reuse_reproduction/native_observatory_v1__20260918T014101Z__apmc5__c3fe99/attempt/outputs/validation/roman_finite_burn/07fee709fb89498a8ddace8378bf6355/candidate_diagnostics_v9/finite_burn_diagnostics.sidecar.json) remains explicitly tied to the unsuccessful candidate whose numerical integration was checked earlier; it is not the new feasibility trajectory.

No generated candidate has been loaded into the native scene by this offline work. Stationkeeping across the mission horizon, navigation sensitivity, mission-horizon resource feasibility, attitude/plume/power/thermal feasibility and the complete Earth–JWST–Roman–Earth VERITAS mission remain open. This distinction preserves the approved mission gate and the Group 3 truth/controller boundary.

The [current candidate figure sidecar](/data/groups/digital_twin/records/runs/reuse_reproduction/native_observatory_v1__20260918T014101Z__apmc5__c3fe99/attempt/outputs/validation/roman_finite_burn/07fee709fb89498a8ddace8378bf6355/feasible_diagnostics_v9/finite_burn_diagnostics.sidecar.json) records the independently checked feasible trajectory, fuel and numerical-error curves. The [explicit monitoring handoff](/data/groups/digital_twin/records/runs/reuse_reproduction/native_observatory_v1__20260918T014101Z__apmc5__c3fe99/attempt/outputs/validation/roman_finite_burn/07fee709fb89498a8ddace8378bf6355/handoff_status.json) retains the live comparison and fuel-optimization job identities, logs and latest checkpoints. Both local optimizers now have terminal receipts. Their locally targeted commands remain distinct from the independently accepted feasible command; a lower fuel objective alone does not establish independent arc agreement or sustained stationkeeping.

## Next Computational Step

The next Roman result is the full-horizon stationkeeping continuation and its independent closed-loop validation from the exact accepted finite insertion. The retained common-epoch source receipt remains its ancestry. The earlier impulsive optimizer remains an intermediate; the maintained finite-thrust controller now carries continuous state and cumulative resources across the required horizon. Failed convergence and maneuver results remain failures. Do not patch those results by fitting or shifting the MEM curve.

The VERITAS engineering specification currently describes proximity propulsion. A complete transfer solution additionally needs sourced finite-burn transfer propulsion, tank capacity, mass distribution, power and attitude constraints, launch/upper-stage injection and Earth capture boundary states, and inspection dwell/resource carryover. These are explicit missing inputs; the audit does not infer them from the cold-gas encounter controls. Complete-target coverage, planetary force/rotation kernel coverage, finite-burn feasibility, navigation uncertainty and independent mission-horizon validation remain separate checks.

Run `tests/observatory/test_mission_coverage.py` with `PYTHONPATH=src`, `OBS_MISSION_COVERAGE_TEST_LSK` pointing to the retained leap-second kernel, and `OBS_MISSION_COVERAGE_TEST_ROOT` inside private scratch. Analytic test fixtures verify gap handling, source integrity, date/frame rejection and UTC/TDB interpretation; they are not mission data.
