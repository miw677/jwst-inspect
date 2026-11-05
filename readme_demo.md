# Demo runbook: Omniverse, Composer, Replicator, Isaac Sim, Isaac Lab

This demo uses only the standard student workflow - the same commands, menus,
and viewer every account uses for project work. Nothing here needs sudo or an
admin. The point of each segment is: how to launch it, how to navigate it, and
how to verify it is really running.

The stack is the Isaac Sim 6.0 generation: apps stream over WebRTC with a
per-session port pair (several sessions run at once, each on slices of the
shared team GPU), the
NVIDIA asset library is served from the workstation's local store, and the
viewer is the WebRTC Streaming Client 2.0 with Server + Signal/Stream port
fields.

Fallback access path: the xrdp remote desktop on the workstation (kickoff
plan step 21) - any standard RDP client to `100.99.81.84:3389` over
Tailscale (Windows: Remote Desktop Connection, macOS: Windows App, Linux:
Remmina/xfreerdp), username + JupyterHub password. Inside it, run the same
`jwst-gui` commands and connect the on-box viewer to `127.0.0.1` with the
printed ports.

## One-time setup on the presenter laptop

1. Tailscale on, signed into the invited account.
2. Isaac Sim WebRTC Streaming Client 2.0.0 installed:
   https://docs.isaacsim.omniverse.nvidia.com/latest/installation/download.html
   (installers for every OS also at `/data/shared/project/assets/tools/`).
3. Terminal: `ssh <user>@jwst-ws` (or use a JupyterHub terminal at
   http://jwst-ws:8000, New > Terminal - no SSH client needed).
4. In the viewer, fill Server + Signal port + Stream port exactly as the
   `jwst-gui` launch prints them. Type the IP, not `jwst-ws` - the viewer app
   resolves names itself and misses Tailscale MagicDNS names (black window
   otherwise).

Rules that shape the flow: each visual session takes 4 slices of the shared
team GPU on the `interactive` partition (`JWST_GUI_SHARDS=2` for a smaller
one), so several people stream at the same time. Sessions no longer fight over
one port - each launch prints its own port pair. File > Exit inside the
streamed app (or Ctrl-C in the terminal) ends the session and releases the
slices. One viewer connection per session.

## Segment 1 - Omniverse USD Composer (scene authoring)

Launch (on the workstation):

```bash
jwst-gui composer
```

Wait for the RTX-ready lines, connect the viewer, then:

1. File > Open > `/data/shared/assets/nasa-jwst-model-a.usdc` (the NASA JWST
   model; `/data/shared/assets/` also links the full geometry folder).
2. Navigate: right-mouse hold + WASD flies, Alt + left-mouse orbits,
   middle-mouse pans, scroll zooms, F frames the selected prim.
3. Edit: click a mirror segment (or pick a prim in the Stage panel), W moves,
   E rotates, R scales. Create > Light > Distant Light, then drag Intensity
   in the Property panel - the viewport relights live.
4. Save a copy with File > Save As to `~/scratch/` (never overwrite the
   shared source).

Test: the viewport relights while dragging Intensity, and the saved stage
appears under `~/scratch/`.

Exit: File > Exit, confirm the terminal returns and `squeue -u $USER` is
empty.

## Segment 2 - Isaac Sim (simulation) + Replicator (synthetic data)

Launch:

```bash
jwst-gui isaac
```

Wait for `Isaac Sim Full Streaming App is loaded.`, connect the viewer.

Isaac Sim part:

1. File > Open the same model A stage. Navigation is identical to Composer -
   that is the point: same USD, same viewport, plus robotics.
2. Press Play (left toolbar): the timeline runs and PhysX steps. This stage
   has no rigid bodies authored, so nothing moves - physics behavior comes
   from applying physics APIs to prims, which is exactly what the project
   scene does.
3. Optional, if asked about examples: the Robotics Examples menu items
   download assets from NVIDIA's public server on first use; the stream
   freezes for a minute or two while that happens (the terminal keeps
   logging - it is a load, not a hang). The presenter account already cached
   the UR10 bin-stacking example, so that one reopens fast.

Replicator part (same session, no relaunch):

1. Tools > Replicator > Synthetic Data Recorder.
2. In the recorder panel set the output directory to
   `/data/scratch/<user>/sdrec_demo`, number of frames to 20, and enable the
   RGB and distance-to-camera (depth) annotators. Semantic and instance
   segmentation stay off here: they need semantically labeled prims, which is
   part of the benchmark team's labeling pipeline, not this raw model.
3. Start. The recorder steps the timeline and writes numbered frames.

Test: open JupyterHub (http://jwst-ws:8000) in a browser, navigate to
`~/scratch/<user>/sdrec_demo` (the home `scratch` link points at
`/data/scratch`), and open an RGB PNG and a depth image.

Exit: File > Exit, slices freed.

## Segment 3 - Isaac Lab (RL training with live viewport)

Launch:

```bash
LAB_GUI=1 jwst-gui lab
```

This is the standard training quick-start with the streamed viewport enabled
(`LAB_GUI=1`); it prints the same connect instructions, then trains cartpole
with rl_games. Give it about a minute, connect the viewer, and the parallel
cartpole environments are visible training live while the terminal prints
throughput:

```text
fps step: 167128 fps step and policy inference: 159917 fps total: 120724 epoch: 3/3 frames: 131072
```

(That line is from the Isaac Lab 3.0 validation run of this exact command on
this box on an otherwise idle GPU, `LAB_ITER=3`; headless mode reaches ~1.0M
env-steps/s. The
demo default is 150 iterations.)

Talking points while it runs: each `fps step` is simulated environment steps
per second across all parallel envs; headless training (`jwst-gui lab`
without `LAB_GUI`) is faster still - the GUI costs rendering. Longer runs and
other tasks: `LAB_TASK=<task> LAB_ITER=<n>`, same command.

Test: rising reward in the terminal output and moving carts in the viewport.

Exit: Ctrl-C in the terminal (training checkpoints land under
`/data/shared/env/IsaacLab/logs/rl_games/cartpole/`).

## Optional encore - pilot the inspector microsat

Same student tooling, most memorable segment: `jwst-gui pilot` flies a
PhysX-based inspector around the JWST model with keyboard RCS control, FPV
camera, sensors, and photo capture (controls print at launch; section 12 of
the project README covers it fully). `jwst-gui physx` is the hands-off
version of the same physics.

## If something goes wrong

- Black viewer: (1) server value must be the IP, (2) the app must have
  printed its loaded/RTX-ready line before connecting, (3) first-time asset
  loads freeze the stream for a minute - wait and reconnect (View > Reload).
- "Waiting for resources" from srun: the slices this session asked for are not
  free yet. Check `jwst-submit --status`, ask for fewer with
  `JWST_GUI_SHARDS=2`, or free your own (`squeue -u $USER`, then File > Exit or
  `scancel`).
- "streaming signaling port 49100 is already in use": someone else has a
  streamed session live (the launcher prints who). One streamed session per
  workstation - the viewer only connects to port 49100. Have them File > Exit
  or wait for their session to end.
- A dead session: relaunch the same `jwst-gui` command; warm starts are the
  timings in the table above.

## Pre-demo warmup (what "pre-loaded" means here)

Run each launch once before the audience arrives and exit it: this fills the
container/page caches and the shared RTX shader cache, and (per user) the
Omniverse asset cache. It is the same three student commands above, nothing
special. The morning prep also verified the full chain end-to-end - launch,
stream, train, exit - with the logs kept in `/data/scratch/apmc5/demo_prewarm/`.
