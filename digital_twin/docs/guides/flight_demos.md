# Flight Demos On The Warm Seat

We show where each observatory is, how it moves, how it holds its shield toward the Sun and its optics away from it, and what forces act on it, from the real Horizons trajectories and the validated telemetry tables, inside the live Isaac Sim seat that an agent drives over MCP. This guide is the operator path; `docs/methods/omniverse_physics.md` is the physics, `omniverse_physics_demo.md` at the package root is the demo specification and the as-built report (plan, build, physics with formulas, validation, gaps), with `omniverse_physics_demo.pdf` beside it.

## Contents

- [1. What Runs Where](#1-what-runs-where)
- [2. Prove The Physics First](#2-prove-the-physics-first)
- [3. Build The Overview Stages](#3-build-the-overview-stages)
- [4. Drive The Seat](#4-drive-the-seat)
- [5. The Five Launchers](#5-the-five-launchers)
- [6. Films And Proof Clips](#6-films-and-proof-clips)
- [7. Pilot Mode](#7-pilot-mode)
- [8. Acceptance](#8-acceptance)
- [9. True-Scale Scenes (16 September 2026)](#9-true-scale-scenes-16-september-2026)
- [10. Direct Sessions (17 September 2026)](#10-direct-sessions-17-september-2026)
- [11. The Solar System Scene](#11-the-solar-system-scene)
- [12. Forward Dynamics And Inspection](#12-forward-dynamics-and-inspection)

## 1. What Runs Where

- The runtime is a direct session: one Isaac Sim process in a native window on the workstation console, on slices of the shared team card (`shard:user`), started by a `Seat:` desktop entry or `JWST_GUI_SEAT=direct jwst-gui seat`. Every command reaches it through the `jwst-seat` MCP server (`/data/shared/bin/jwst-mcp-seat`, which follows the session's `direct.json`), is ledgered in the session's control ledger, and shows in the same window the operator watches.
- Stages change only through `jwst_open_stage`: the timeline stops, the file opens, the root layer is verified, and `STAGE_READY`, `PHYSICS_READY`, `DEMO_READY` are published under the carb setting `/jwst/readiness` (read them with `jwst_get_demo_state`). The pool manager returns an unleased seat to its team stage, so the lease is held for the whole session.
- The flight stages are `/data/shared/assets/digital_twin/flight_stages_v3/`; the overview stages, telemetry csvs, sidecars, maneuver list, pilot histories, and camera preset catalogue live under `${DT_PRIVATE_SCRATCH}/demo_data/` (the director's data dir, `DT_DEMO_DATA_DIR`).
- The director extension `src/exts/dt.demo.director` is loaded into the seat by the pool knobs `OV_SEAT_spare_EXTRA_EXT_FOLDERS` / `OV_SEAT_spare_EXTRA_ENABLE` at seat start, or during development with `execute_script` (`extension manager add_path` + enable).

## 2. Prove The Physics First

```
ROOT=$(python tools/allocate_attempt.py --study lighting_epochs --experiment flight_physics_validation | tail -1)
DT_ATTEMPT_ROOT="$ROOT" sbatch sbatch/run_flight_physics_validation.sbatch
```

Green means PV-01 to PV-09 passed: the second finite difference of the Horizons positions equals Sun, Earth, Moon, and planet gravity to the radiation-pressure order with the quiet residual pointing away from the Sun; a barycentre re-query reproduces the tables; the interpolant meets its tolerance where the grid supports it; the L2 loop and the transfer hold their documented scales; the constructed attitude stays inside its windows with the shield toward the Sun; both crafts share one grid; the live seat reads back the provider's state; the telemetry columns match an independent recomputation. The interface directory of the green attempt feeds the next step.

## 3. Build The Overview Stages

```
python tools/build_demo_stages.py --validation-interface "$ROOT/outputs/interface"
```

This writes `overview_jwst.usda`, `overview_roman.usda`, `overview_dual.usda` (heliocentric group at the Sun, rotating Sun-Earth group at the L2 marker, mesh-tube trails from every sample, time-sampled markers on the flight-stage grid, four context cameras, a black sky), `camera_presets.json`, the telemetry and state csvs, `dual_geometry.csv`, `maneuver_events.csv`, the flight-state sidecars, and `validation.json`, and mirrors them into the director's data dir. Display scale is one stage metre per 1,000 km; glyph radii are enlarged and say so.

## 4. Drive The Seat

From Cursor (or any MCP client wired by `jwst-mcp-setup`): `get_scene_info` and `jwst_get_demo_state` first; `jwst_open_stage` to choose a stage; `jwst_director_state` for the mission clock and coverage; `jwst_director_set_preset` for cameras (`solar_overview`, `orbit_oblique`, `orbit_top`, `orbit_side` on an overview stage; `sunward_three_quarter`, `shield_edge`, `optics_three_quarter`, `orbital_follow`, `body_inspection` on a flight stage, computed live from the spacecraft-only bound, the current Sun direction, and the calibrated body axes); `jwst_director_transport` (`play`, `reverse`, `pause`, `stop`, `step_forward`, `step_back`, `hold`, rates `real_time`, `1h_per_s`, `6h_per_s`, `1d_per_s`, `6d_per_s`, `15d_per_s`, always labelled); `jwst_director_seek` by TDB epoch, time code, or bookmark (coverage ends, the configured epoch, the largest vertical excursion, dated maneuver-like events); `jwst_director_exposure` (`sunward`, `dark_side`, `overview`, `evidence`; auto exposure stays off); `jwst_director_telemetry_snapshot` for every displayed number; `jwst_capture_demo_frame` for a PNG with its sidecar. The HUD window "Demo Director" in the streamed UI shows the same clock, transport, presets, and telemetry block.

## 5. The Five Launchers

`~/Desktop/jwst-seat-flight-{jwst-replay,jwst-epoch,roman-replay,roman-epoch,dual}.desktop` (sources in `student_tools/desktop-admin/`) run `jwst-gui seat` with `JWST_GUI_SEAT=spare`, `JWST_OPEN_STAGE`, `JWST_DEMO_PRESET`, and `JWST_DEMO_EXPOSURE`: the seat is checked out, the stage opens through the broker's `open_stage` verb, the director selects the first camera and hides the editor grid, the connect values are printed and notified, and the WebRTC client starts (enter the server and ports once; the client remembers them). The four older `jwst-isaacsim-flight-*.desktop` cold GUI launchers are unchanged.

## 6. Films And Proof Clips

```
python tools/make_demo_film.py pilot_clip
python tools/make_demo_film.py jwst_flight_replay
python tools/make_demo_film.py jwst_flight_epoch --pilot-history ${DT_PRIVATE_SCRATCH}/demo_data/pilot/history_jwst.json
```

The tool builds the frame manifest from the shot plans (presentation seconds, mission epoch per frame with an explicit rate label, stage, preset, focus, exposure, overlay flags), runs `jwst_director_capture` in the seat (timeline and mission clock frozen, renderer settled with `rt_subframes`, one receipt per frame with the camera pose and the telemetry row), composites the overlay from the receipts (clock in TDB and UTC, mode, camera, frame, rate, telemetry block, Sun, velocity, and Earth arrows, orbit inset, scale note, provenance footer) onto copies of the clean frames, encodes with `libx264 -crf 18`, and writes `acceptance.json` (frame counts, gap-free numbering, clock receipts, encoded duration and resolution). The maneuver chapter of an epoch film replays a recorded Live Maneuver history (`jwst_director_pilot export_history`); without one it renders the held epoch and is marked pending.

Proof clips record the streaming client window on the workstation display with `ffmpeg -f x11grab` while `jwst_director_rehearse` drives the launcher sequence; `tools/record_proof_clip.sh` wraps both.

## 7. Pilot Mode

`jwst_director_pilot arm` creates the Live Maneuver branch on the focus craft: a session-layer rigid body with the calibrated mass and inertia, the same geometry asset, the reference pose at arm time, colliders disabled (the branch spawns on the ghost), the reference kept visible as a guide-purpose ghost. `thrust` (body or inertial frame, newtons, seconds) and `attitude` (a body-rate target through wheel couples) act through the PhysX force API in a physics-step callback; requests beyond the clamps (`DT_PILOT_MAX_FORCE_N`, `DT_PILOT_MAX_TORQUE_NM`, `DT_PILOT_MAX_RATE_DEG_S`) are refused. `checkpoint`, `history` (view-only playback of recorded states), `restore`, `release`, and `export_history` complete the loop. Physics runs at the seat's frame pace, so a second of physics can take many wall seconds under path tracing; the state reports both clocks.

## 8. Acceptance

- Seat lifecycle: `python tools/seat_lifecycle_acceptance.py --seat spare` must pass every stage (open, play, pause, resume, stop, play again, reload, capture; zero tensor-view failures).
- Physics: the `flight_physics_validation` attempt cited by `validation.json` is green.
- Films: each `acceptance.json` reports `green: true`; encoded duration and resolution match the manifest.
- Every number on screen has a path: the telemetry csv row the receipt carries.

## 9. True-Scale Scenes (16 September 2026)

The overview map stages of section 3 are superseded for live demos by one physical scene per demo: `truescale_jwst.usdc`, `truescale_roman.usdc`, `truescale_dual.usdc`, built by the same `tools/build_demo_stages.py` run. Sun, Earth, Moon and the telescopes are at their physical radii and positions in the rotating Sun–Earth frame centred on Earth; the director renders camera-relative (root shift = minus the focus position) and flies the camera between presets in log distance. Details, including what RTX does with curve widths and why paths are banks of copies, are in `omniverse_physics_demo.md` section 22.

Director verbs that matter here:

- `jwst.director.set_preset {preset, duration_s}`: every overview and close preset applies; `duration_s` is the flight time (default `DT_DEMO_FLY_S` = 7 s, `0` cuts).
- `jwst.director.hold {hold}`: freeze the camera where it is; markers and paths keep updating.
- `jwst.director.rehearse {script: truescale_jwst | truescale_roman | truescale_dual}`: the continuous shows.
- `jwst.director.state` carries a `truescale` block: the shift, the active flight, and the per-frame presentation report (marker visibility and body pixel radius, path copy and width, dome intensity).

Launchers: the five `jwst-seat-flight-*.desktop` entries run `jwst-gui seat` with `JWST_OPEN_STAGE`, `JWST_DEMO_PRESET`, `JWST_DEMO_EXPOSURE`, `JWST_DEMO_EPOCH` and, for the replay and dual demos, `JWST_DEMO_SCRIPT`. The terminal stays open until Enter and everything is logged under `~/.local/state/jwst-gui/`. On the console they open a native window and never stream; `JWST_GUI_SEAT=cold JWST_GUI_GRES=<type:pool:count>` is the explicit admin path for a WebRTC session viewed from a laptop, with the MCP and director extensions on any GPU.


## 10. Direct Sessions (17 September 2026)

The warm seats are drained (D-211) and the console demos run as direct sessions: one Kit process under Slurm in a native Isaac Sim window on the workstation desktop, with the MCP and director extensions loaded, the live Kit log in the terminal, and the same MCP surface for the agent through `jwst-mcp-seat --direct` (the `jwst-seat-direct` entry of `~/.cursor/mcp.json`). A direct session never streams (D-220).

- Which GPU can open a window is measured, not assumed: the launcher runs `vulkaninfo` on the console display and reads, per device, whether any queue family reports present support. Only the GPU the X server owns reports it; that is the team card (the RTX PRO 6000 Max-Q at PCI F1:00.0, in physical display mode with the monitor on it), and it is false for the Workstation Edition, the L4 and the A2. Kit needs exactly that property to open a window (`omni.rtx: Failed to find a graphics and/or presenting queue` otherwise), which is why a partitioned card could never host a native window and why nothing streams from a direct session (D-220, D-221).
- `JWST_GUI_SEAT=direct JWST_GUI_DEVICE=auto jwst-gui seat` takes the first card in `JWST_GUI_DIRECT_CARDS` order (the team card first, then the Workstation Edition, L4, A2) that presents, has free `shard:<type>` slices and clears `JWST_GUI_VRAM_MIN_MIB`; `JWST_GUI_CARD_SLICES` (default 4) is the share it asks for, and the placement menu prompts for card and slice count. `JWST_GUI_DEVICE=user|display|admin|l4|a2` names a card and is refused rather than substituted. `JWST_GUI_MIG` is the pre-D-220 name of the same knob and is still read.
- When nothing qualifies the launcher stops and names the blocker for every card: the holder of the display card's slices (`squeue`), the VRAM floor, or the missing present support. `JWST_GUI_WAIT=1` instead queues the session in Slurm behind the holder and opens the window when the slices free; the launcher reports the queue reason every minute and the stall window does not run while the job is pending. `JWST_GUI_DRY_RUN=1` resolves the device and prints the `srun` command without launching.
- The launcher waits for `STAGE_READY`, configures the director, waits for the renderer to settle, applies the preset, exposure, epoch and optional show script, prints the card VRAM, and keeps the terminal open with the log until the window closes or Ctrl-C. `direct.json` beside the Kit log carries the MCP port and the job id; `~/.local/state/jwst-gui/direct_<type>_<stamp>.log` is the Kit log and `.ledger.jsonl` the control ledger.
- Desktop entries: the five `jwst-seat-flight-*.desktop` launchers run with `JWST_GUI_SEAT=direct JWST_GUI_DEVICE=auto JWST_GUI_LIVE_LOG=1`; the `*-choose.desktop` variants stop at the placement menu, which prints the measured device table (present flag, live VRAM, free slices, holders) and asks for the card and the slice count, or the queue, never a stream.
- The same measurement gates the other console launchers: `jwst-gui isaac|composer|physx|pilot|lab` with `JWST_GUI_TRANSPORT=local` mark devices that cannot present in the picker and refuse them before Slurm; `jwst-gui gpus` shows `presents_window` per type.
- Knobs: `JWST_GUI_DEVICE`, `JWST_GUI_DIRECT_CARDS` (card preference order), `JWST_GUI_CARD_SLICES` (default 4), `JWST_GUI_VRAM_MIN_MIB` (default 11000), `JWST_GUI_WAIT`, `JWST_GUI_DRY_RUN`, `JWST_GUI_PRESENT_PROBE_S` (cap on the vulkaninfo probe, default 60; measured 4 s), `JWST_DIRECT_WINDOW_W/H`, `JWST_DIRECT_CONTAINER_NAME` (the reused unpacked container).

## 11. The Solar System Scene

The true-scale stages carry `/World/Heliocentric`: an inertial group at the Sun (rotating-frame translate plus the transpose of the rotating axes each sample) holding the Sun-centred Earth marker, the year orbits (Earth blue, JWST pink, Roman red, Mercury to Jupiter in their own colours), the planets as physical spheres from the Horizons planet table, and the ecliptic grid (rings at declared au radii, spokes every 30 degrees). Coverage runs from the JWST launch grid start to the end of 2026 with Roman visible inside its own arc; bodies beyond the renderer's 2^40 m envelope are excluded and the build log names them. Paths longer than half that envelope are chunked under double-precision pivots.

- Presets: `solar_overview` (Earth's orbit fills the frame, inertial camera), `solar_system` (to Mars), `solar_system_outer` (to Jupiter), plus the rotating-frame `orbit_*` and the close presets.
- Transport: `reset` returns to day 1 with the Sun centred, paused; rates up to 90 mission days per second.
- View: grid on and off, gizmos on and off, camera hold, renderer mode (`RaytracedLighting`, `RealTimePathTracing`, `PathTracing`), all through `jwst_director_viewport` and the panel.
- Focus: `jwst_director_focus_craft` accepts JWST, Roman, Sun, Earth, Moon; the floating origin follows the focus.
- Lines stay thin at every zoom: orbit paths are a viewport overlay of constant pixel width (`DT_DEMO_PATH_MODE=overlay`, the default; `DT_DEMO_PATH_MIN_PX` is the line weight) drawn for the camera alone, so they never light or shadow a body and never dash at sub-pixel widths; samples are decimated to `DT_DEMO_OVERLAY_SEGMENT_PX` on screen and resent only when a path has slid `DT_DEMO_OVERLAY_RESEND_PX` across the frame. `DT_DEMO_PATH_MODE=curves` restores the authored width banks, which also carry `primvars:invisibleToSecondaryRays` and `primvars:doNotCastShadows` so an emissive path cannot reflect on the spacecraft.
- The mouse owns the camera whenever it moves it: the director drives the viewport's own camera (`DT_DEMO_CAMERA_PATH`), a wheel or drag is adopted as the current pose and follows the focus, the header reads `camera mouse (free, following ...)`, and the next preset flies from that pose. The wheel cannot leave the renderer's envelope about the focus (`DT_DEMO_EYE_MAX_M`, `DT_DEMO_EYE_MIN_M`).
- Stage lights stay on: Kit 110 starts in Camera Light mode and carries it across stage opens, which hid the Sun and the star dome; the director resets the lighting menu to stage lights on every configure and once a second (`DT_DEMO_LIGHTING_CHECK_S`).
- The floating origin is rewritten only when the focus drifts past `DT_DEMO_SHIFT_DRIFT_FRAC` viewing distances from the origin; between rewrites the camera follows the focus, so playback no longer moves six thousand prims every frame. A spacecraft shown after such a rewrite is nudged (`DT_DEMO_NUDGE_DELAY_FRAMES`, `DT_DEMO_NUDGE_PERIOD_S`) because RTX keeps the transform a hidden prim had.

## 12. Forward Dynamics And Inspection

- `jwst_director_dynamics {action: on|off|reseed|status}` seeds the focus craft from the Horizons state at the current epoch and integrates Sun, Earth, Moon and planet point-mass gravity with the indirect terms plus cannonball radiation pressure with DOP853 in double precision, poses the craft from the integrated state, draws the integrated track, and reports the residual against Horizons on the panel; the seed, the tolerances and the SRP coefficients are knobs (`DT_DYN_*`).
- `jwst_director_inspect {action: open|close|record|snapshot|status, tools: [...]}` opens the Physics Debug, Physics Inspector, Semantics Schema Editor, Synthetic Data Recorder and Script Editor windows, applies the semantic labels, loads the diagnostic script, records a Replicator BasicWriter capture from the director camera, and appends `inspect_log.jsonl` (fps, instance VRAM, PhysX statistics, renderer, epoch, camera, visibility counts, dynamics residual) under `DT_DEMO_INSPECT_DIR`.
- Definitions: `docs/guides/isaac_sim_primer.md` (stage, layers, prims, materials, graphs, PhysX, rendering modes, navigation, the inspection tools) and `docs/guides/demo_glossary.md` (time scales, frames, orbital terms, forces, presets, transport, every telemetry field, rendering and provenance terms).
