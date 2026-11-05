# Isaac Sim Primer For The Flight Demos

What we mean by every Isaac Sim and OpenUSD word the demo director, the launcher and the physics guide use, and how to find our way around a loaded scene. This is the short course; the demo glossary (`demo_glossary.md`) defines the astronomy and the telemetry, and `flight_demos.md` is the operator path.

## Contents

- [1. Stage, Layers, Prims](#1-stage-layers-prims)
- [2. Prim Types We Use](#2-prim-types-we-use)
- [3. Materials](#3-materials)
- [4. Graphs](#4-graphs)
- [5. PhysX](#5-physx)
- [6. Robots And Environments](#6-robots-and-environments)
- [7. Rendering Modes](#7-rendering-modes)
- [8. Navigating A Loaded Scene](#8-navigating-a-loaded-scene)
- [9. The Inspection Tools](#9-the-inspection-tools)
- [10. Sessions, Jobs, And The Display](#10-sessions-jobs-and-the-display)

## 1. Stage, Layers, Prims

- **Stage.** The composed scene Isaac Sim has open: one tree of prims with one time axis. `jwst_open_stage` replaces it. Exactly one stage is open per Kit process, which is why the launcher opens the demo file and why the director reclassifies itself on every open.
- **Layer.** One USD file's worth of opinions. A stage composes a layer stack: the root layer (our `truescale_*.usdc`), its sublayers (the environment layer with the Sun light and the star dome), the layers pulled in by references (the flight stage that carries the telescope geometry), and the session layer.
- **Session layer.** An in-memory layer on top of everything, never saved. Every per-frame edit the director makes (the floating-origin translate on `/World`, marker radii, which width copy of a path is visible, the integrated marker of the dynamics branch, the pilot's rigid body) lives there, so the published file is never touched and a fresh open starts clean. In the Layer window it is the entry named Session Layer.
- **Opinion strength.** When two layers set the same attribute, the stronger layer wins entirely. A session-layer default outranks the root layer's time samples, which is how forward dynamics takes over the craft's position and how a stale session opinion can hide an authored coverage window (the director honours the window itself for that reason).
- **Prim.** A node of the tree, addressed by path (`/World/Spacecraft/JWST/State`). A prim has a type (Xform, Mesh, Sphere, BasisCurves, Camera, DistantLight, Material, Scene), attributes (`xformOp:translate`, `radius`, `points`), relationships (a material binding) and metadata (references, active, kind).
- **Time samples and time codes.** An attribute can hold one value per time code. Our stages map time code `i` to the TDB epoch `astro:jdTdbFirst + i * astro:secondsPerTimeCode / 86400`; the director drives the timeline to the code that matches the mission clock and reads the composed value there. The timeline itself stays paused; mission time is the director's clock, not Kit's.
- **Xform and xformOps.** An Xform prim carries an ordered list of transform operations (translate, orient, scale, or a full matrix) that compose child-to-parent. Double precision ops (`PrecisionDouble`) are what let a 20 m telescope sit at 1.5e9 m from the origin without float32 snapping; the floating origin is a double translate on `/World`.

## 2. Prim Types We Use

- **Xform.** A transform node with no geometry: `/World`, `/World/Spacecraft/<craft>`, `/World/Heliocentric`, every path bank and chunk pivot.
- **Mesh.** Polygonal geometry (points, face counts, face indices, normals): the telescope models under `GeometryAlignment/Asset`, the mesh tubes of the superseded overview stages.
- **Shape.** Analytic geometry: our spheres (`UsdGeom.Sphere` with `radius`) for the Sun, Earth, Moon, the planets and every constant-pixel marker. A sphere renders exactly at any radius, which matters at 6.957e8 m.
- **BasisCurves.** Curve geometry with `points`, `curveVertexCounts`, `type` (linear or cubic), `basis` (we use Catmull-Rom, which passes through every sample), `wrap` (pinned, so the ends are on the first and last sample) and per-vertex `widths`. Our orbit paths are curves; a straight-line spoke is a linear curve.
- **Camera.** `focalLength`, `horizontalAperture`, `clippingRange`, and the transform; the director drives the viewport's own session camera (`/OmniverseKit_Persp` by default), the same prim the mouse manipulator edits, so a preset and a wheel zoom share one opinion; the flight stages carry authored cameras of their own.
- **Lights.** `DistantLight` (the Sun: a direction, an intensity in lux, an angular diameter) and `DomeLight` (the star dome: a texture on the sky sphere). The Sun's orientation and intensity are time-sampled from the Horizons Earth state, so the terminator and the irradiance are physical.
- **Scope.** A grouping prim with no transform: `/World/Looks`.
- **Material and Shader.** See the next section.
- **PhysicsScene.** See the PhysX section.

## 3. Materials

- **UsdPreviewSurface.** The portable shader we author (diffuse, emissive, roughness, metallic). Our paths and markers are black-diffuse, emissive-coloured, so they are visible without depending on the Sun; the emissive value is a display choice recorded in the stage, never a radiometric claim.
- **MDL.** NVIDIA's material definition language, the renderer's native material system. The telescope asset carries MDL materials (gold mirror, MLI, sunshield membrane, foil and truss variants) that the RTX renderer evaluates physically; the Digital Twin material library documents each one.
- **Binding.** A relationship from a geometry prim to a material prim (`material:binding`). The Looks scope holds the materials; the geometry binds them. Changing a material changes every prim bound to it.

## 4. Graphs

- **OmniGraph.** Kit's dataflow graph system. A graph is a prim tree of nodes with typed attributes and connections, evaluated by the framework each frame.
- **Action Graph.** An OmniGraph that executes on events (playback tick, keyboard, a message) and runs node chains such as "on tick, read a prim's transform, write a sensor". Controllers written for the Isaac Sim MCP `create_action_graph` tool run inside a ScriptNode of such a graph.
- **Replicator graphs.** OmniGraph nodes that randomise a scene and write annotator outputs. The Synthetic Data Recorder builds one around a render product and a writer.

## 5. PhysX

- **What PhysX does.** It advances rigid bodies, articulations and colliders in time: it reads mass, inertia, forces and torques, integrates velocities and poses, detects and resolves contacts, and writes the new poses back to the stage every physics step. Nothing in a stage moves under PhysX unless it carries a `RigidBodyAPI` (or is jointed to something that does).
- **PhysicsScene.** `/World/PhysicsScene`: gravity direction and magnitude, the step rate, the solver. Our demo scenes author zero gravity because every body is in free fall together; the point-mass gravity of the Sun, Earth and Moon is applied explicitly by the branches that need it.
- **Rigid body, collider, mass.** `RigidBodyAPI` (dynamic or kinematic), `CollisionAPI` (a shape PhysX collides), `MassAPI` (mass, centre of mass, inertia). The pilot branch arms one rigid body per craft with the calibrated mass and inertia tensor, colliders disabled so the branch spawns exactly on the reference ghost without a contact kick.
- **Articulation and robot.** A tree of rigid bodies joined by joints with drives; a robot is an articulation with a root. The demo has no articulations; the MCP tool set (`create_robot`, `set_joint_positions`) exists for the inspection-robot work.
- **Replay versus simulation.** In the reference replay the crafts are posed from time-sampled attributes (Horizons states) and the timeline stays paused: PhysX is loaded but idle, which is what the panel's status line reports. The two branches that are simulation are Forward Dynamics (DOP853 integration of the equations of motion on the CPU in double precision, posing the craft from the integrated state) and the PhysX pilot (a live rigid body driven by thrust and wheel torques).
- **Physics Debug and Statistics.** The Physics Debug window (Window > Physics) toggles collider, mass and joint visualisation and shows contacts; the Statistics window and the `IPhysxStatistics` interface report active bodies, shapes, constraints and GPU heap use per scene. The director's inspect verb opens both and logs the statistics.

## 6. Robots And Environments

- **Robot.** In Isaac Sim, a USD articulation with a robot schema (joints, drives, sensors) loaded from the asset library or imported from URDF. The MCP tools `list_available_robots`, `create_robot`, `import_urdf` manage them; the flight demos use none.
- **Environment.** A ready-made stage fragment (a room, a warehouse, a ground plane with a collision floor) loaded under the scene. Our environment layer is the space one: a black sky, the star dome and the calibrated Sun.

## 7. Rendering Modes

- **RTX Real-Time** (`/rtx/rendermode = RaytracedLighting`). The pinned build holds it only when `/persistent/rtx/modes/rt/enabled` is true at launch and otherwise reports `RealTimePathTracing` without a diagnostic; the Kit contract declares that flag with the lane. It does not rasterize primary visibility on this build: its G-buffer is written every frame by the ray-generation shader `Gbuffer.rgs.hlsl`, and DLSS with Ray Reconstruction runs on every frame (`raster_verdict_v1`, `docs/findings/rasterized_lane_finding.md`). Its anti-aliasing stays on DLSS until `/rtx-transient/post/aa/limitedOps` is false.
- **RTX Minimal** (`MinimalRendering`). Shading modes named by the build's settings widget: 0 No Rendering (black, for the other buffers alone), 1 Constant Diffuse, 2 Texture Diffuse, 3 Diffuse/Glossy/Emission. Its visibility is ray generated by the annotator pass, not rasterized.
- **Rasterizing lanes.** Hydra Storm (from the image's USD build, outside Kit's RTX renderer) and nvdiffrast (a pinned CUDA environment) are the lanes that rasterize; `lane_fixtures_v1` and `raster_tradeoff_v1` measure them against the path tracer, and `docs/guides/render_lanes_explained.md` shows each lane's visibility work in its own buffers and traces.
- **RTX Real-Time 2.0** (`RealTimePathTracing`). The build's default in the streaming app: a real-time path tracer with denoising, one sample per pixel per frame. `paired_render_v1` renders it as a second candidate lane beside RTX Real-Time and the reference, so both fast modes are timed in one job. Replicator's `set_render_rtx_realtime()` selects this mode even when RTX Real-Time is held, so a lane is chosen through the contract's launch settings rather than that helper.
- **RTX Interactive (Path Tracing)** (`PathTracing`). The reference lane: `spp` samples per frame accumulate toward `totalSpp`; the image converges over frames and every specular and shadow effect is physical. A comparison between an RTX fast lane and this one is fast-renderer-to-reference-renderer, per section 3.1 of the Group 1 plan; a rasterized-to-path-traced comparison has Storm or nvdiffrast as its fast lane. The R2P task identifiers stay; they name the work, not a claim about which algorithm the fast lane runs.
- **Which lane a frame came from.** Every capture sidecar records the render mode it was rendered in beside the fast lane the study declares, so a frame is attributable to its lane without reading the job that produced it.
- **Exposure.** The tonemapper is fixed per shot (`jwst_director_exposure`): auto exposure off, ISO, f-number and exposure time recorded, so a dark side stays dark and the sunlit shield is not clipped by an adapting camera.
- **Width and pixels.** RTX draws a curve at the width it loaded, and a thin emissive curve flickers and dashes under the real-time denoiser; the demo therefore draws orbit paths as a viewport overlay of constant pixel width (the debug-draw pass, which renders nothing beyond about 1e10 m from the eye, so farther samples are slid along their line of sight). The authored curve banks remain in the stage for `DT_DEMO_PATH_MODE=curves`.

## 8. Navigating A Loaded Scene

- **Stage window.** The prim tree. Type in its search field to filter by name (`JWST`, `Markers`, `Heliocentric`); click a prim to select it; the eye icon toggles visibility (a session edit); right-click for Copy Path.
- **Layer window.** The layer stack. The Session Layer entry shows every director edit; the root layer is the demo file; expanding a layer lists the prims it holds opinions on. Muting a layer is how to see what the file looks like without the director's overlay.
- **Property window.** Every attribute of the selected prim with its resolved value at the current time code; expand Raw USD Properties to see `astro:*` and `demo:*` attributes, which carry the frame, the grid, the coverage codes and the width bank parameters.
- **Viewport.** `F` frames the selection; the camera menu at the top selects the director camera or an authored one; the render menu switches modes and debug views; the hamburger menu toggles the grid and gizmos. The director's viewport verb does the same for presentation.
- **Finding a body.** `/World/Bodies/{Sun,Earth,Moon}`, `/World/Heliocentric/Bodies/<planet>`; markers under `/World/Markers` and `/World/Heliocentric/Markers`; paths under `/World/Paths` (rotating frame) and `/World/Heliocentric/Paths` (inertial); the grid under `/World/Heliocentric/Grid`; the crafts under `/World/Spacecraft/<craft>/State/GeometryAlignment`.
- **Timeline.** The timeline widget shows the time code; leave it paused. Mission time is the director's clock (panel, `jwst_director_seek`, `jwst_director_transport`); scrubbing the timeline by hand desynchronises the two until the next transport action.
- **Script Editor.** Window > Script Editor runs Python inside Kit with `omni.usd`, `pxr`, `omni.physx` available; the inspect verb loads a script that prints PhysX statistics and the telemetry snapshot. Everything an MCP `execute_script` call does can be typed here.

## 9. The Inspection Tools

- **Physics Inspector** (`omni.physx.inspector`, enabled on demand). Browses articulations and joints with live values; useful for the robot work, informative but sparse on the demo scenes, which carry no articulation.
- **Physics Debug.** Collider and mass visualisation, contact display, simulation controls.
- **Semantics Schema Editor.** Applies `UsdSemantics.LabelsAPI` class labels to prims; the inspect verb applies the published label set by subtree rule before recording, so segmentation masks carry the component classes.
- **Synthetic Data Recorder.** Drives Replicator: a render product on a camera, a writer (BasicWriter) with its annotators (rgb, distance to camera, semantic and instance segmentation, 2D boxes, camera parameters), a backend (disk), a frame count. The inspect verb records from the director camera into the inspect root.
- **inspect_log.jsonl.** The director's own record: one line per cadence with fps, instance VRAM, PhysX statistics, renderer mode, epoch, camera, marker and path visibility counts and the dynamics residual.

## 10. Sessions, Jobs, And The Display

- **Direct session.** `jwst-gui seat` with `JWST_GUI_SEAT=direct`: one Kit process under Slurm in a native window on the console, on a card the X server can present from, with the MCP and director extensions loaded, the live log in the terminal, and `jwst-mcp-seat --direct` for the agent. It never streams (D-220).
- **Which GPU can open a window.** Vulkan can present only from a device the running X server owns; the launcher measures this with `vulkaninfo` (per-device present support) before it asks Slurm for anything. On this box that is the team card: the X server is pinned to the RTX PRO 6000 Max-Q (`AutoAddGPU false`, the monitor on it), while the Workstation Edition, the L4 and the A2 are not registered with it and cannot present. A card that cannot present is refused before Slurm; a card whose slices are all held is refused with the holder named, or queued behind it with `JWST_GUI_WAIT=1`. WebRTC exists for laptops (`JWST_GUI_SEAT=cold`, the members' `jwst-gui isaac`), not for the console.
- **Warm seats.** Drained since 2026-09-16 (D-211); the broker still serves members' WebRTC sessions through the cold path.
