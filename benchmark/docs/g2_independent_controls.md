# Independent Radiation & Damage Controls

## Contents

- [Scope](#scope)
- [Factorial Admission](#factorial-admission)
- [Realization](#realization)
- [Native Execution](#native-execution)
- [Observation Boundary](#observation-boundary)
- [Verification & Limits](#verification--limits)

## Scope

We implement the independent radiation/damage controls required by [G2-18](http://jwst-ws:3970/gittemu/task/G2-18), preserving the [G2-16](http://jwst-ws:3970/gittemu/task/G2-16) observation boundary. Healthy, radiation-only, damage-only and combined conditions share the same scene, native protocol, camera settings and causal family. The radiation factor never triggers damage, and the damage factor never chooses a radiation stream.

The count channel is an explicitly synthetic background-plus-excess Poisson model. Its rates and event duration are read from the inspected workstation pilot source and pinned by file hash; the solar term and the demo's damage-shower coupling are absent from this diagnostic model. We make no physical radiation, incident-flux or impact-causation claim. The damage factor uses an implemented published visual family and severity band; the current adapter supports the face-hole representation. A future physical detector or damage model needs its own evidence and versioned configuration.

## Factorial Admission

Run `src/temporal/independent_controls.py --help` from the isolated personal worktree. Supply `--profile`, `--protocol`, `--registry`, `--family`, `--severity`, `--sensor-source`, `--event-source`, `--horizon-ns`, `--onset-ns`, `--policy` and a new `--output` directory under an allowed private run root. The source registry and scene must be pinned published inputs. The explicit onset is an experimental setting; preserve it in the plan before generation. The horizon must equal the complete native mission horizon and contain the whole sourced radiation event.

Planning opens no image or geometry arrays and may run on the CPU. It reads and hashes actual sources, creates all factorial cases, and enrolls every case before geometry, count generation or native capture. The existing G2-17 policy assigns one shared causal family; final-hidden or quarantined allocation is refused for development without seed rerolls. Each case retains both native lighting arms and renderer ancestry. The plan rejects missing, duplicated or coupled factors, altered sourced rates, changed damage definitions and events outside the declared horizon.

`G2_CONTROL_SEED` defaults to the project seed. Damage and radiation use independently derived generators. Case names and factor flags are restricted experiment routing, never model features. To recover an interrupted case, enroll a new native attempt under that case's directory with the same `controls` binding through `native_temporal.enroll`; completed shared realization bytes remain reusable. This does not restore simulator state or turn a partial flight into a complete one.

## Realization

Run `src/temporal/control_realization.py --plan <plan>` inside a measured Slurm allocation using the pinned environment in `configs/g2_native_projection_environment.json`. The component proof notebook provides the same path with allocation checks and telemetry. The generator requires every case enrollment before creating a realization and refuses to generate after native capture has started. Completed matching artifacts verify their hashes before reuse; changed source or parameters require a new realization.

The radiation generator batches the entire declared acquisition lattice on CUDA. Background counts are shared across all cases; independently generated excess counts are added only for the radiation factor and only over the interval's overlap with the event. Native acquisition selects a completed integration interval, never a future interval. Missed intervals remain absent instead of being replayed or backfilled into observations.

The damage generator reads the complete published USD geometry and performs polygon centroid, area, distance and patch-selection arithmetic on CUDA. USD buffer transfer is CPU preparation; it performs no host geometry reductions. A seeded patch must fit the published semantic class and severity band. Existing hole faces are excluded. Failure to find a representable patch is a retained failure, not permission to enlarge the defect. `G2_CONTROL_MIN_PATCH_FACES` and `G2_CONTROL_PATCH_ATTEMPTS` default to the selected registry entry; the former cannot weaken the published minimum. Both settings enter the realization cache identity.

The realization retains `damage.json`, `radiation.csv`, stage completion hashes and a final receipt. It is a synthetic control realization, not a temporal episode, detector calibration or proof that damage is visible in a render.

## Native Execution

Export a new private harness with `prepare_live_delivery.py --controls --output <worktree>/benchmark/.native-runtime/<new-export>`. This includes the strict operating and temporal adapters. Verified Group 3 and factory dependency copies must live under that same worktree's private runtime directory. Do not edit the checkout or dependency copies used by another run.

Use the [operating notebook and launch path](g2_h05_mission_handoff.md#native-receiving--journal) with `G2_TEMPORAL_ENROLLMENT` pointing to the selected case's enrollment. Preserve its operating profile, source protocol and original full-resolution paired capture settings. Measure the changed path with a bounded native probe before submitting complete controlled flights. The source component proof alone does not size a renderer or qualify a full trajectory.

For a complete flight, use `native_full_plan.py` with a matching accepted prefix and independent state audit, retain the worst verified matching process-memory footprint, and leave the sizing record's `probe_steps.value` null. Read both the live partition and account QoS limits before submission; an unlimited partition does not override a finite QoS maximum. Where QoS requires a finite wall limit, derive it from the slower matching prefix with `G2_OPERATING_WALL_HEADROOM` (default `0.50`) and verify that it fits the enforced maximum. An estimate is not a liveness deadline. Run `src/experiments/operating_run_watch.py` against the attempt, job id and sizing record to retain progress and the terminal result. The monitor reports stalls without terminating the simulator. Keep the original scene, native dependency copies and source files fixed for the whole run.

`ControlCallbacks` verifies enrollment and realization before use. It maps the prepared source mesh through the native scene's declared mounted-world prim, verifies the original face/hole census, and applies only a session-layer override. Each arm closes by removing that layer and verifying restoration. Shared published USD bytes remain unchanged. This verifies an authored visual override; collision changes and rendered observability are separate checks.

At each real native decision callback, the auxiliary radiation recorder selects only a completed integration interval and records actual acquisition/arrival callbacks. The initial missing interval stays unavailable. This control channel uses immediate callback delivery with unmodeled detector imperfections, explicitly distinct from the existing camera and RGB-proxy latency/loss/bias/drift experiments. The existing perception model and controller continue to consume their original RGB interface; auxiliary radiation is retained for the temporal dataset, not silently added to that model.

## Observation Boundary

The generated channel registry declares `radiation_count_rate_proxy` as an environment-scoped synthetic proxy in counts per second, with scalar frame, source hash, sampling period, age budget, masks and model-input permission. It supplements the optional G2-18 telemetry namespace without changing the frozen camera packet. Numeric observations, validity and age may enter temporal windows; source descriptions and routing remain outside model tensors.

Factor flags, seed, planned rates, latent background/excess counts, damage family/severity, face indices, intervention schedule and event labels remain in restricted provenance. The exporter retains only actual native telemetry samples and compares each window selection with the corresponding control callback. Damage and radiation labels have separate onset records. Their `observable_ns` stays null until an independent observation-based analysis establishes observability; an event onset or authored hole is not substituted for that analysis.

## Verification & Limits

Build `notebooks/g2_independent_control_evidence.py` with `jwst-nb` and execute the generated notebook under Slurm using the existing notebook executor and pinned notebook requirements. Set `G2_CONTROL_REPO`, `G2_CONTROL_PLAN`, `G2_CONTROL_OUTPUT`, `G2_CONTROL_NATIVE_PYTHON` and `RUN_MODE=full`. The native child applies all conditions to the actual source USD, verifies restoration, regenerates the complete count table and checks independence. The notebook retains HTML, count and compute figures, numerical sidecars and explicit qualification flags. The standard PDF and sealed custody remain release requirements.

The component probe distinguishes actual source-stage checks from native callback execution. The native operating notebook separately verifies real camera/control callbacks, causal export and recorded-state safety. Admission regression tests require a real plan through `G2_CONTROL_TEST_PLAN`; the existing native tests use `G2_OPERATING_TEST_PROFILE`. Tests do not replace either real run.

The operating notebook also runs `validate_native_controls.py` whenever a native arm contains controls. It matches every exported radiation sample to the latest completed enrolled integration interval, checks actual acquisition and immediate arrival epochs, and retains per-sample CSV residuals with a summary of samples before, during and after the event. Set `G2_CONTROL_REQUIRE_ONSET=1` to require native acquisitions on both sides of onset in every lighting arm; its default is disabled so earlier bounded component-integration probes remain usable. Onset coverage does not establish statistical detectability or rendered damage observability. Size the prefix from the planned onset and native step period, preserving the complete underlying mission protocol.

Complete controlled trajectories, radiation-event observability, rendered damage observability, abort/dynamics qualification and final proof retention remain necessary before claiming scientific dataset acceptance. Keep PR143 WIP until the task acceptance evidence exists. No receiving-group review or unpublished implementation is required to build these controls.

The combined-condition onset validation passed in job10556. Its executed notebook, per-sample control audit, causal export and recorded-state safety evidence are attached to [PR143](http://jwst-ws:3970/jwst-inspect/jwst_inspect/pulls/143). This establishes native samples on both sides of onset with exact realization agreement; it does not establish event-end behavior, rendered observability or a complete trajectory. The next combined-condition run preserves every declared mission step and both lighting arms using the same measured renderer/model path.
