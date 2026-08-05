# JWST Scripted Pilot Baseline

This package connects a deterministic six-degree-of-freedom inspection
controller directly to the workstation's native Pilot scene and PhysX loop.
It uses the detailed Model A JWST asset and the Pilot Inspector; it does not
contain a second NumPy spacecraft simulator or a separate Isaac Lab scene.

Headless and WebRTC runs execute the same scene, physics, policy, mission
rules, telemetry, and benchmark code. WebRTC only enables streaming and can
hold the final rendered frame for inspection.

## 1. Python module call flow

```text
run_headless.sbatch / run_webrtc.sh
                  |
                  v
       benchmark/run_scripted.py
                  |
                  v
      environment/pilot_runtime.py
      (native Pilot scene + PhysX)
                  |
                  v
Pilot state -> pilot_policy_adapter.py -> scripted_policy.py
     ^                    |                     |
     |                    v                     |
     |             mission_common.py            |
     |          (mission rules/telemetry)        |
     |                                          |
     +--------- PhysX force/torque <-------------+
                  |
                  v
      trajectory_metrics.py -> benchmark_common.py
      (episode/gate values)     (CSV/JSON files)
```

## 2. Python module responsibilities and key functions

### `environment/mission_common.py`

Purpose: the simulator-independent mission contract. This file is the single
source of truth for the 18-value observation layout, 6-value action size,
mission phases, safety rules, coverage proxy, reward, termination codes, and
telemetry fields. It does not create USD objects or step PhysX.

Important definitions and functions:

- `FreeFlyerConfig`: mission geometry, safety limits, timing, coverage, and
  default dynamics values.
- `update_mission_progress(...)`: advances approach/hold/inspect/abort state,
  counts stable hold steps, and marks newly covered proxy patches.
- `evaluate_mission(...)`: applies corridor, keep-out, velocity, range,
  mission-success, and abort-success rules.
- `build_observation(...)` and `make_telemetry(...)`: define the policy input
  and benchmark-record contracts.

Most likely future adjustments:

- Change `FreeFlyerConfig` for the commonly tuned mission values: standoff,
  keep-out, abort clearance, speed limit, hold duration, and coverage target.
- Change `update_mission_progress(...)` for phase/coverage behavior and
  `evaluate_mission(...)` for success or safety rules.

Important current limitation: coverage is a Fibonacci-sphere directional
proxy. It is not mesh-surface visibility, camera framing, occlusion, or
renderer-in-the-loop coverage. Likewise, mission keep-out success currently
uses target-center distance even though native Pilot also provides mesh
colliders and a raycast clearance sensor.

### `policy/scripted_policy.py`

Purpose: the deterministic autopilot. It converts one or more normalized
observations into normalized world-frame `[force_xyz, torque_xyz]` actions.

Important definitions and functions:

- `ScriptedPolicyConfig`: controller speed commands and feedback gains.
- `ScriptedPolicy.act(...)`: the top-level control function. It decodes the
  observation and produces force/torque actions.
- `ScriptedPolicy._desired_velocity(...)`: the main translation logic for
  approach, five-metre braking, standoff correction, inspection orbit, abort,
  emergency retreat, and final speed limiting.
- `ScriptedPolicy._attitude_action(...)`: the rotational feedback controller.
  It currently holds the episode's initial Pilot camera orientation.

Most likely future adjustments:

- Change `ScriptedPolicyConfig` for approach/orbit/abort speed, braking
  distance, and control gains. This is the most common controller tuning point.
- Change `_desired_velocity(...)` only for a different approach/orbit/abort
  path, and `_attitude_action(...)` for camera-to-JWST pointing behavior.

The small `_norm`, `_clip`, `_where`, `_stack`, and `_zeros` helpers only keep
the same policy math compatible with NumPy and future PyTorch tensors. They are
not separate control algorithms.

### `policy/pilot_policy_adapter.py`

Purpose: the boundary between native Pilot/PhysX and simulator-independent
mission logic. This file deliberately has no Isaac Sim imports.

Important definitions and functions:

- `PilotKinematicState`: target-relative position, XYZW quaternion, linear
  velocity, and angular velocity read from the native rigid body.
- `reset(...)` and `observation(...)`: establish the initial attitude reference
  and convert native state into the shared policy input.
- `queue_action(...)`: clips actions and applies configured command latency.
- `advance(...)`: the main adapter function. It reads the new state, updates
  coverage and phase, evaluates safety/success, computes reward/termination,
  creates telemetry, and returns the next observation.

This adapter should not own USD, PhysX, rendering, or controller gains.

### `environment/pilot_runtime.py`

Purpose: the native workstation runtime. This is the only large integration
file and is adapted from
`/data/shared/project/bin/_pilot_microsat.py`. It preserves native Pilot's
Model A JWST composition, Inspector rigid body, PhysX scene, lighting,
cameras, HUD, keyboard controls, range/clearance sensors, photometer,
radiation proxy, CW dynamics, MMOD event, captures, and inspection report.
It also inserts the adapter/policy/benchmark cycle into Pilot's main loop.

Unlike the other modules, this file executes its scene setup and main loop at
module entry rather than exposing a conventional environment class.

Important functions and locations:

- `knob(...)`: reads an environment variable with a typed default. Most Pilot
  runtime parameters are exposed through these knobs.
- `read_policy_state()`: converts the native USD/PhysX state into the policy's
  target-relative XYZW/radian contract.
- The main `while sim.is_running()` loop: calls the policy, applies forces and
  torques, advances PhysX, samples sensors, writes native logs, advances the
  adapter, and detects episode completion.
- The shutdown block: writes final benchmark artifacts before Isaac closes.

Prefer mission-rule changes in `mission_common.py` and controller changes in
`scripted_policy.py`. Keep direct edits here limited to Pilot scene, physics,
sensor, rendering, and integration behavior so future platform Pilot changes
remain easier to compare and rebase.

The companion platform module `_pilot_event_mmod.py` remains a runtime
dependency under `/data/shared/project/bin`; it is not copied into this package.

### `metrics/trajectory_metrics.py`

Purpose: converts control-step telemetry into one-row episode summaries and
then aggregates episodes into the scripted credibility gate.

Important functions:

- `compute_episode_metrics(...)`: converts one episode's telemetry into the
  coverage, standoff, speed, path, fuel, success, and violation summary.
- `compute_gate_summary(...)`: aggregates episodes and applies the final safety
  and success gate.

`<run-id>_episodes.csv` has one row per episode:

```text
[
  episode_id, seed, steps, duration_s, termination_reason,
  task_success, abort_injected, abort_success,
  final_coverage, max_coverage, coverage_gain,
  standoff_sample_count, standoff_mae_m, standoff_rmse_m,
  standoff_max_error_m,
  mean_speed_mps, max_speed_mps, velocity_margin_mps,
  path_length_m, direct_displacement_m, path_efficiency,
  fuel_proxy_ns,
  keepout_violation_count, corridor_violation_count,
  velocity_violation_count
]
```

`<run-id>_gate.json` contains the aggregate ratios and checks:

```text
{
  gate_green, checks,
  episode_count, required_episode_count,
  nominal_episode_count, abort_episode_count,
  nominal_success_rate, abort_success_rate,
  mean_standoff_mae_m, standoff_limit_m,
  min_nominal_coverage, coverage_target,
  keepout_violation_count,
  corridor_violation_count,
  velocity_violation_count
}
```

### `benchmark/benchmark_common.py`

Purpose: creates the stable, backend-independent benchmark artifact schema and
writes final files before Isaac Sim shuts down.

Important definitions and functions:

- `telemetry_row(...)` and the field lists: define the flattened telemetry CSV.
- `finalize_benchmark(...)`: calls `compute_gate_summary(...)`, constructs the
  run ID, and writes telemetry CSV, episode CSV, and gate JSON.

The telemetry CSV has one row per policy control step. Its columns are grouped
as follows:

```text
identity:
  [backend, episode_id, seed, step, dt_s,
   phase_id, phase, termination_reason, observation_version]

state:
  [position_x_m, position_y_m, position_z_m,
   quaternion_x, quaternion_y, quaternion_z, quaternion_w,
   linear_velocity_x_mps, linear_velocity_y_mps,
   linear_velocity_z_mps,
   angular_velocity_x_radps, angular_velocity_y_radps,
   angular_velocity_z_radps]

action:
  [commanded_force_x/y/z_normalized,
   commanded_torque_x/y/z_normalized,
   applied_force_x/y/z_normalized,
   applied_torque_x/y/z_normalized]

mission and outcome:
  [range_m, standoff_error_m, speed_mps, corridor_angle_deg,
   corridor_violation, keepout_violation, velocity_violation,
   abort_requested, abort_trigger_event, abort_success,
   coverage_fraction, new_coverage, fuel_proxy_ns, reward,
   task_success, outside_range, time_out]
```

### `benchmark/run_scripted.py`

Purpose: the common command-line entry point for both Headless and WebRTC.
It validates arguments, translates them into `SCRIPTED_*`/`PILOT_*` knobs, and
starts `environment.pilot_runtime` with `runpy`.

Important functions:

- `build_parser()`: defines supported command-line arguments.
- `run(...)`: validates values, prepares output paths/environment variables,
  and launches the native runtime.

### Package `__init__.py` files

`benchmark/__init__.py`, `environment/__init__.py`, `metrics/__init__.py`, and
`policy/__init__.py` are package markers. They currently contain no mission or
runtime behavior and normally require no tuning.

### Test modules

- `tests/test_pilot_policy_adapter.py`: protects action latency, native-state
  observation construction, and initial-attitude reference behavior.
- `tests/test_scripted_mission.py`: protects approach/abort direction,
  mission/abort success rules, attitude stabilization, and smooth braking.
- `tests/test_shared_contracts.py`: protects the 18-value observation layout,
  telemetry flattening, and strict JSON conversion.
- `tests/test_trajectory_metrics.py`: protects episode metric calculations and
  the full safety/abort gate.

When changing a contract or assumption above, update the corresponding tests
to describe the new intended behavior. Do not weaken tests solely to make an
unintended behavior pass.

## Runtime artifacts

Every normally completed Headless or WebRTC run writes:

```text
<out-dir>/
  telemetry/
    <run-id>.csv                 one row per policy control step
  metrics/
    <run-id>_episodes.csv        one row per episode
    <run-id>_gate.json           aggregate ratios and gate checks
  pilot_native/
    flight_log.csv               native flight/control/RK4 log
    sensor_log.csv               native pose/range/clearance/sensor log
    photos/                      requested viewport captures
    sweeps/                      requested Replicator sensor sweeps
```

Native `flight_log.csv` and `sensor_log.csv` are streamed during execution.
The final telemetry, episode metrics, and gate files are written at normal
benchmark shutdown. Force-cancelling a run can therefore leave native partial
logs without final benchmark artifacts.

## Current defaults

Mission defaults:

- 20 m center-distance keep-out proxy;
- 25 m standoff with 1 m tolerance;
- 32 m abort clearance;
- 50 m maximum range;
- 35--40 m intended approach-start band;
- 1.0 m/s mission velocity limit;
- 64-direction coverage proxy with a 0.35 target.

Controller defaults:

- 0.60 m/s approach;
- 0.50 m/s inspection orbit;
- 0.80 m/s abort;
- five-metre linear braking region.

Native Pilot currently authors the fixed start
`PILOT_START=27.6,-3.2,25.2`, uses 60 Hz PhysX, and uses 6 N per-axis RCS
authority for the 12 kg Inspector. WebRTC disables the continuously rendered
photometer by default and creates the 1920x1080 Replicator sweep product only
when a sweep is requested.

## Workstation commands

Connect and enter the project:

```bash
ssh jwst-ws
cd ~/jwst_inspect/autonomous
```

Submit Headless:

```bash
sbatch sbatch/scripted/run_headless.sbatch
```

Start WebRTC:

```bash
bash sbatch/scripted/run_webrtc.sh
```

Example one-episode WebRTC smoke run:

```bash
EPISODES=1 GATE_MIN_EPISODES=1 REQUIRE_GREEN=0 LINGER_SECONDS=300 \
  bash sbatch/scripted/run_webrtc.sh
```

Both launchers enter the writable Isaac Sim 6.0.1 container used by Pilot and
invoke the same Python entry point. Do not launch `pilot_runtime.py` directly
from the host Isaac Lab virtual environment; the launchers provide the native
Pilot streaming experience, mounts, and writable Kit cache.

## Validation boundary

The current result is a runnable, demonstrable, artifact-producing scripted
Pilot MVP. Local deterministic tests and workstation Pilot/PhysX runtime tests
have passed. It is not a flight-qualified system. Formal next-stage work still
includes mesh/contact-aware safety gating, real camera/mesh coverage,
camera-pointing behavior during inspection, full multi-seed nominal/abort
validation under the latest tuning, and later learned-policy/R2P evaluation.
