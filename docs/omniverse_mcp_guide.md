# Driving Omniverse With Your AI Agent

This guide is written for any AI coding agent (Cursor, Claude, Gemini, Windsurf, VS Code Copilot, or a local model) connected to a JWST-Inspect Omniverse session through the Model Context Protocol. Read it before acting.

## What You Are Connected To

Your human's own Isaac Sim session: the one they started with `jwst-gui isaac` (a WebRTC session on slices of the shared team card) or, on the workstation console, a native direct session from a `Seat:` desktop entry. Every such session loads the MCP extension and the project tools on a loopback port and records itself under `~/.local/state/jwst-gui/`; the `jwst-seat` MCP server (`/data/shared/bin/jwst-mcp-seat`) reads that record and bridges your IDE to the live instance. There is no lease and no queue: the session belongs to the person who started it. You run code inside a running simulation, inspect its real state, and see results in the same viewport or window the operator is watching. You are not launching a batch job and reading logs afterward. (Until 2026-09-17 each team shared one always-warm seat on a MIG partition of the card; that pool retired with the MIG exit.)

## The Rules

- **A running session is required, and only your human can start one.** If the server exits with `no running session of yours`, the human has not started `jwst-gui isaac` (or its Kit has not finished loading): report that and stop. Do not retry in a loop, and do not try to start a session yourself. A session ends when the human closes it, and the record it left behind is then reported as stale, not reused.
- **Change stages only with `jwst_open_stage`.** It stops the timeline, opens the file, verifies the root layer, and publishes `STAGE_READY`, `PHYSICS_READY`, `DEMO_READY`. `load_usd` references an asset into the current stage; `execute_script` with `open_stage` bypasses the verification.
- **Debug with step-and-observe, never free-run.** Use `step_simulation` with `observe_prims` / `observe_joints` to advance a few frames and read state. `play_simulation` is only for a final continuous run and is refused while stepping.
- **Never call play on an empty or freshly-loaded stage.** Confirm the stage and physics first with `get_scene_info` and `jwst_get_demo_state` (read `readiness` and `physics_manager.registered_scenes`).
- **Prefer the purpose-built tools over `execute_script`.** Raw scripting is the escape hatch, not the default. A print inside a coroutine that finishes after `execute_script` returns is not captured; log through `carb.log_warn` and read it back with `get_isaac_logs`.
- **Every call is ledgered.** Your commands, arguments, and results are recorded per session. Write as if the transcript will be read, because it will.

## Start Here

1. `get_scene_info` - confirm the connection and the loaded stage.
2. `jwst_get_demo_state` - spacecraft, epoch, timeline, cameras, physics readiness, renderer, in one call.
3. Inspect before you change: `get_prim_info`, `list_prims`, `get_physics_state`.

The human can prove the link before opening the IDE with `jwst-mcp-setup --verify`, which starts the same server and calls the first two tools.

## The Tool Surface

42 standard Isaac Sim tools (scene, objects, lighting, robots, sensors, materials, assets, Action Graphs, simulation) plus the JWST project tools:

- `jwst_get_demo_state` - full mission/scene state, including `readiness` milestones and the physics manager registry.
- `jwst_open_stage` - lifecycle-safe stage open; `force=True` reloads the current stage.
- `jwst_set_demo_camera` - calibrated presets: overview, sunshield, optics, orbit.
- `jwst_capture_demo_frame` - PNG plus a sidecar json (stage, camera, resolution, renderer) under `/data/scratch/ov-pool/captures`.
- `jwst_seek_epoch` / `jwst_set_replay_rate` - mission-clock playback.
- `jwst_command_thruster` / `jwst_command_attitude_target` - bounded delta-v / delta-omega on the inspector body. You issue goals; the local controller owns each physics step. Commands beyond the safety clamp are refused, not silently saturated.
- `jwst_director_*` (present only in a session started with the demo director loaded: the admin's direct sessions and `JWST_DIRECTOR=1` streams): `state`, `configure`, `set_preset` (overview and close-view cameras), `transport` (labelled mission rates, reverse, step, hold), `seek` (epoch, code, bookmark), `focus_craft`, `telemetry_snapshot` (every displayed number from the validated tables), `exposure` (fixed presets), `viewport`, `rehearse` (scripted sequences), `capture` (deterministic frames with receipts), `pilot` (the Live Maneuver branch: arm, thrust, attitude, checkpoint, history, restore, release). The operator guide is `digital_twin/docs/guides/flight_demos.md`.

## A Good First Loop

Connect, read state, choose a director camera, capture, step three frames while observing the spacecraft state root, capture again, and compare. That proves live control and visual feedback without touching the running physics loop.

## When Something Fails

Read the returned error verbatim and report it. A validation error (bad prim path, wrong array length) is a your-input problem; a missing-session or connection error is a human-action problem. Do not invent a workaround by scripting around a refused tool.
