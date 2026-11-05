# Omniverse flight demonstrations: implementation and recording plan

Prepared 11 September 2026 for the JWST and Roman `flight_stages_v2` desktop launchers as the implementation plan (sections 1 to 14, kept as written). Sections 15 to 21 were added on 16 September 2026 after the demos were built on the administrator's warm Isaac Sim seat: how they were built, the physics behind every number on screen with its formulas, the validation results, what is not yet in motion, and where to improve.

## Contents

- [1. The next deliverable](#1-the-next-deliverable)
- [2. Four demos with distinct behavior](#2-four-demos-with-distinct-behavior)
- [3. Resolve “no active physics scene found” first](#3-resolve-no-active-physics-scene-found-first)
- [4. Remove the giant camera without disturbing the telescope](#4-remove-the-giant-camera-without-disturbing-the-telescope)
- [5. View architecture: solar context, orbital map, spacecraft detail](#5-view-architecture-solar-context-orbital-map-spacecraft-detail)
- [6. Camera presets and placement](#6-camera-presets-and-placement)
- [7. Orbit and reference overlays](#7-orbit-and-reference-overlays)
- [8. Fix readability through camera and exposure settings](#8-fix-readability-through-camera-and-exposure-settings)
- [9. Time controls: forward, backward, pause, and seek](#9-time-controls-forward-backward-pause-and-seek)
- [10. Physical telescope controls](#10-physical-telescope-controls)
- [11. Shot plans for the four recordings](#11-shot-plans-for-the-four-recordings)
- [12. Deterministic capture and video export](#12-deterministic-capture-and-video-export)
- [13. Implementation work packages](#13-implementation-work-packages)
- [14. Acceptance evidence before calling the demos complete](#14-acceptance-evidence-before-calling-the-demos-complete)
- [15. How The Demos Were Built](#15-how-the-demos-were-built)
- [16. Physics In The Demos And The Formulas Behind The Numbers](#16-physics-in-the-demos-and-the-formulas-behind-the-numbers)
- [17. Validation Results](#17-validation-results)
- [18. What Each Film Shows](#18-what-each-film-shows)
- [19. What Is Not Yet In Motion](#19-what-is-not-yet-in-motion)
- [20. Areas To Improve](#20-areas-to-improve)
- [21. Evidence Index](#21-evidence-index)
- [22. The True-Scale Rebuild](#22-the-true-scale-rebuild)

## 1. The next deliverable

Build a **Demo Director inside the existing Isaac Sim application** that presents the validated spacecraft state through coordinated orbital maps, close cameras, playback controls, and a separate maneuver mode. Produce one reproducible demonstration for each of the four launchers, plus short desktop recordings that prove the launchers and controls work in the real application.

The work should proceed in this order:

1. Resolve the live physics initialization failure and prove all four launcher lifecycles.
2. Remove the obstructing camera representation from the presentation and select a known starting camera explicitly.
3. Add an orbital overview and a controlled transition to the meter-scale spacecraft view.
4. Add synchronized orbit overlays, readable lighting/exposure presets, and camera selections.
5. Add forward/reverse replay and a separately initialized physical maneuver branch.
6. Rehearse, record, validate, and publish the four demonstrations with their state and capture manifests.

The main visual recommendation is **a scaled context view followed by a matched transition into a physical close view**. A literal single-scale camera flight from the Sun to a telescope only tens of meters across would be numerically awkward and visually unreadable. The existing Earth and Moon proxies, placed 50 kilometers away to preserve angular appearance, are especially unsuitable as the geometry for that solar-system fly-through.

### Scope and evidence

This document is an implementation plan, not a report that the host launchers have been fixed or tested. I inspected the supplied four-panel render image and the pasted traceback. The workstation's desktop entries, revised repository guide, published v2 stages, and full application log are not mounted in this conversation's workspace. The detailed v2 phase results below are therefore treated as your reported baseline, to be verified against their manifests on the workstation.

Use `digital_twin/docs/methods/omniverse_physics.md` on the current project branch as the physics authority. The earlier document produced in this conversation predates your revisions. Preserve the calibrated mission frames, measured star-map half-turn, calibrated solar illumination, Horizons boundary, and published assets from v2. This plan does not recommend returning to provisional bounding-box alignment or repeating the completed physics roadmap.

Your reported green experiments establish useful regression evidence. They do not by themselves establish that every desktop entry loads the intended composition, initializes the live backend, connects the correct controller, or records synchronized frames. The reported 269-kilometer residual over a 30-day predictive arc is a measured error for that validation case, not a general forecast error bound. Disclose it when describing the tested predictor. A demonstration should distinguish reference replay, constructed attitude, and predicted dynamics.

The National Aeronautics and Space Administration (NASA) mission names, James Webb Space Telescope (JWST), Nancy Grace Roman Space Telescope (Roman), and second Sun–Earth Lagrange point (L2) follow the physics guide. Open Universal Scene Description (OpenUSD) supplies the scene data; Isaac Sim supplies the application, rendering, and supported PhysX integration. Barycentric Dynamical Time (TDB) is the reported ephemeris time scale. Display Coordinated Universal Time (UTC) only through an explicit time conversion.

## 2. Four demos with distinct behavior

The table compares the required deliverables. Start with 1920 × 1080 pixels at 30 frames per second. A 3840 × 2160 version can follow once a short pilot establishes render cost and quality.

| Launcher | Core story | Mission-time behavior | Suggested film |
|---|---|---|---|
| JWST Flight Replay | Earth's solar orbit, Webb's L2 loop, then shield and attitude during replay | Advances through the exact source coverage; seek and reverse are available | `jwst_flight_replay_demo.mp4`, about 120 seconds |
| JWST Flight Epoch | Where Webb is at the configured epoch and how its shield/boresight are oriented | Epoch held during the camera tour; optional explicitly labeled maneuver branch afterward | `jwst_flight_epoch_demo.mp4`, about 90 seconds |
| Roman Flight Replay | Actual post-launch transfer geometry, its relation to Earth/Moon/L2, then spacecraft orientation | Advances over the available transfer arc; no invented completed L2 orbit | `roman_flight_replay_demo.mp4`, about 120 seconds |
| Roman Flight Epoch | Roman's position and orientation during transfer at the configured epoch | Epoch held during the camera tour; optional explicitly labeled maneuver branch afterward | `roman_flight_epoch_demo.mp4`, about 90 seconds |

A single-sample epoch stage cannot become an orbital replay merely by pressing Play. Its camera can move while physical time remains held. If that launcher should also advance mission time, connect it explicitly to the ephemeris provider or initialize a predictive branch at its epoch. Show the resulting mode change on screen.

The four desktop entries to inspect are:

```text
${HOME}/Desktop/jwst-isaacsim-flight-jwst-replay.desktop
${HOME}/Desktop/jwst-isaacsim-flight-jwst-epoch.desktop
${HOME}/Desktop/jwst-isaacsim-flight-roman-replay.desktop
${HOME}/Desktop/jwst-isaacsim-flight-roman-epoch.desktop
```

Their exact `Exec` commands, wrappers, arguments, working directories, environment variables, container mounts, and final stage paths must be read before editing. Preserve the established pinned container, Slurm execution, logging, and asset-publication workflow. Do not infer a new command-line interface from the desktop filenames.

## 3. Resolve “no active physics scene found” first

### 3.1 What the traceback establishes

The failure happens in `SimulationManager._on_play` while it tries to initialize a PhysX tensor simulation view. The decisive message is:

```text
Failed to create simulation view: no active physics scene found
Exception: Failed to create simulation view with backend 'physx'
```

This establishes that the tensor backend did not have an active usable scene at that point. It does **not** establish that the published OpenUSD file contains no `PhysicsScene`. A correct offline composition audit and a failed runtime initialization can both be true.

The log's `READY` line establishes that an application window opened. It precedes the failure by several minutes and should not be interpreted as successful physics initialization. Split readiness reporting into `STAGE_READY`, `PHYSICS_READY`, and `DEMO_READY`.

NVIDIA documents that Play initializes the physics scene and its tensor view, while Stop invalidates that view. A subsequent Play requires a fresh valid lifecycle. The current public readback is `SimulationManager.get_physics_simulation_view()`. User setup should use the documented simulation-start event, not compete with internal initialization. Check these interfaces against the pinned 6.0.1 build before using them. [NVIDIA SimulationManager lifecycle and interfaces](https://docs.isaacsim.omniverse.nvidia.com/latest/py/source/extensions/isaacsim.core.simulation_manager/docs/index.html)

### 3.2 Diagnostic sequence

1. **Reproduce one launcher without changing it.** Save its resolved command chain, process identifier, container digest, application/extension versions, actual stage root-layer identifier, OpenUSD context name, timeline state, and full log. Compare the launched root file and hashes to `flight_stages_v2`.
2. **Hold the timeline stopped during loading.** Await the supported stage-open operation and check its success/error result. Wait for required references, payloads, and streaming with a bounded timeout. Reacquire the stage object after opening or replacing a stage.
3. **Audit the scene that is actually active immediately before Play.** Record all active and loaded `UsdPhysics.Scene` prims, their paths, gravity magnitude, layer stacks, muted layers, and unresolved dependencies. Confirm exactly the expected physical scene in the designated simulation context.
4. **Compare composition with runtime registration.** Use the installed manager's public scene/view diagnostics. If a scene composes but the backend scene registry is empty, trace stage-open/close events, physics extension startup, default callback state, context selection, and stale World/SimulationContext instances.
5. **Assign a single owner to startup.** Let the existing application controller initialize through one documented route. Avoid a manual `initialize_physics()` call racing with Play, repeated stage opens, or a second controller replacing the stage after initialization.
6. **Handle the actual finding.** If the intended scene is absent, correct the demo layer composition or add exactly one zero-gravity scene there. If it already exists, reuse it and fix lifecycle/context ordering. Adding another scene or a ground plane is not a general repair.
7. **Verify live initialization.** After the successful start event, confirm a usable tensor view and finite readback from the intended body in dynamic mode. In pure replay, verify the view lifecycle and replay state provider without fabricating a dummy spacecraft solely for the tensor test.
8. **If the failure remains, minimize under the same environment.** Test an empty zero-gravity scene, then add the mission layers and demo controller incrementally. Investigate device/backend settings only when this comparison implicates them.

Loading should be event-driven. The current context documentation distinguishes loading progress from streaming status; do not copy an old loop that interprets `get_stage_loading_status()[2]` as “files remaining” without checking its actual return contract. A fixed sleep does not prove readiness. [NVIDIA OpenUSD context operations](https://docs.omniverse.nvidia.com/kit/docs/omni.usd/latest/omni.usd/omni.usd.UsdContext.html)

A useful read-only audit, run inside the affected Isaac Sim process after loading, is:

```python
from pxr import UsdPhysics
import omni.usd

def audit_loaded_physics(context_name=""):
    context = omni.usd.get_context(context_name)
    stage = context.get_stage()
    if stage is None:
        raise RuntimeError("No stage in the requested simulation context")
    scenes = [p for p in stage.Traverse() if p.IsA(UsdPhysics.Scene)]
    return {
        "context": context_name,
        "root_layer": stage.GetRootLayer().identifier,
        "muted_layers": stage.GetMutedLayers(),
        "physics_scenes": [
            {
                "path": str(p.GetPath()),
                "active": p.IsActive(),
                "loaded": p.IsLoaded(),
                "gravity": UsdPhysics.Scene(p).GetGravityMagnitudeAttr().Get(),
            }
            for p in scenes
        ],
    }
```

This checks composition, not backend readiness. The default traversal selects active, loaded composed prims; inspect inactive ancestors and unloaded payloads separately if the expected scene is absent. Pair the audit with runtime readback after successful initialization. Use the simulation context explicitly; the currently focused viewport may later be an overview view with a different render-only context.

### 3.3 Launcher acceptance

For **each** desktop entry, exercise cold open, Play, Pause, Resume, Stop, Play again, stage reload, and close/reopen. Confirm the requested stage, epoch, initial camera, and control mode every time. Require zero recurrence of this exception, no duplicate callbacks, and no stale physics handles.

`DEMO_READY` should mean that the correct asset manifest is loaded, the designated backend lifecycle passed, the first camera is selected, and a known first frame was rendered. Separate replay readiness from availability of the optional maneuver controller. Keep maneuver controls unavailable until their body handles and initial state have passed their own readiness check.

## 4. Remove the giant camera without disturbing the telescope

### 4.1 Identify what is actually visible

The camera obstruction is not visible in the supplied four-panel image, so its cause cannot be identified from that image. Diagnose it in the running viewport:

1. Clear the current selection.
2. In viewport **Interface Visibility**, turn off **Show By Type > Cameras** and the selection outline.
3. Capture a clean camera render product and compare it with the editor viewport.
4. If the obstruction disappears from the viewport and never appears in the render, it was a camera icon/frustum or other editor representation. Preserve the actual camera prim.
5. If it remains in the render, identify its mesh prim, referenced housing, proxy geometry, inherited scale, and parent transforms. Hide or remove only that identified visualization in the demo override layer.

NVIDIA documents camera, light, physics, and purpose visibility filters independently. Use them to isolate the problem before changing geometry. [Viewport interface visibility](https://docs.omniverse.nvidia.com/extensions/latest/ext_core/ext_viewport/controls/interface-visibility.html)

Do not frame the camera view using the entire stage's bounds. Those bounds can include the star dome, Earth/Moon proxies, cameras, orbit annotations, and inspection geometry. Compute bounds from the selected spacecraft's render geometry only.

### 4.2 Separate director cameras from instrument cameras

Create the presentation cameras below an identity root such as `/Demo/Cameras`, outside the spacecraft's body and asset-alignment hierarchy. Set each director camera's world pose from the chosen reference frame.

Keep existing body-mounted cameras for instrument and engineering uses. A body-mounted camera intentionally inherits spacecraft rotation; it is generally a poor default for explaining orbital motion. An unexpected scale or frame alignment inherited through that hierarchy can also make its viewport representation appear huge or skewed.

Virtual director cameras need no mesh housing, collision geometry, mass, or articulation. Their movement changes the observer, not the spacecraft state. Assign camera control to either the Demo Director or a cinematic sequencer for a shot, so two systems do not overwrite the view.

Choose an initial camera explicitly after stage loading. Saving a camera prim in the asset is not sufficient to guarantee the launcher's active viewport uses it. NVIDIA's viewport camera menu provides camera selection, **Create from View**, and locking; these are useful for manually composing presets before storing them. [Viewport camera controls](https://docs.omniverse.nvidia.com/extensions/latest/ext_core/ext_viewport/controls/selected-camera.html)

```python
from omni.kit.viewport.utility import get_active_viewport
from pxr import UsdGeom

def select_demo_camera(camera_path, context_name=""):
    viewport = get_active_viewport(usd_context_name=context_name)
    if viewport is None or viewport.stage is None:
        raise RuntimeError("Requested demo viewport is not ready")
    prim = viewport.stage.GetPrimAtPath(camera_path)
    if not prim or not prim.IsA(UsdGeom.Camera):
        raise RuntimeError(f"Missing camera: {camera_path}")
    viewport.camera_path = camera_path
    return viewport
```

The render product used for export has its own camera selection. Switching `viewport.camera_path` does not necessarily retarget an already-created render product. The Director must update both through supported interfaces and wait for the new frame before capture. [Active viewport utility](https://docs.omniverse.nvidia.com/kit/docs/omni.kit.viewport.utility/latest/omni.kit.viewport.utility/omni.kit.viewport.utility.get_active_viewport.html), [Viewport camera and rendering interfaces](https://docs.omniverse.nvidia.com/kit/docs/omni.kit.viewport.docs/latest/viewport_api.html)

## 5. View architecture: solar context, orbital map, spacecraft detail

### 5.1 One physical state, three display contexts

Retain the existing double-precision state provider as the authority. At a requested epoch it supplies the Sun, Earth, Moon, telescope position/velocity, calibrated attitude, and applicable environmental values.

Use three coordinated displays:

- **Solar context:** A heliocentric overview with an explicit scale and labeled Sun/Earth/Moon/spacecraft locations. Planet and spacecraft glyphs can be enlarged for visibility, with the size exaggeration identified. A Moon inset makes the Earth–Moon relationship readable without falsifying its separation.
- **Orbital map:** An Earth/L2-centered map in a declared rotating frame, with the JWST loop or Roman transfer arc and a moving current-position marker. Offer top, side, and oblique views.
- **Spacecraft detail:** A meter-scale floating-origin view using the existing physical hardware, calibrated lighting, star orientation, and angular Earth/Moon proxies.

First fix startup with one simulation context. Then add read-only overview rendering. If separate OpenUSD contexts are used, keep the physics manager bound to its supported designated simulation context. An overview camera gaining focus must not redirect physics initialization or state writes.

A useful implementation topology is:

```mermaid
flowchart TD
    C["Demo clock and commands"] --> D["Demo Director"]
    D --> R["Reference replay provider"]
    D --> P["Forward dynamics branch"]
    R --> S["Selected timestamped state"]
    P --> S
    S --> V["Context map and close view"]
    S --> H["Telemetry and orbit overlays"]
    V --> O["Captured frames"]
    H --> O
```

Only one selected provider owns a spacecraft's state at a time. Rendering and camera motion do not integrate physics.

### 5.2 Preserve scale honestly

For an overview with display scale `k`, reference origin `r_O`, and frame rotation `R_FI`, use

\[
p_{display}=kR_{FI}(r-r_O).
\]

Positions remain physically derived. Enlarging a glyph affects its drawn radius, not the numerical trajectory, force model, angular-size calculations, or collision model. Display true distances in kilometers independently of the graphic size.

For the local spacecraft view, subtract the floating origin in double precision before passing small coordinates to the renderer/PhysX. Do not put a literal solar-system radius into a single-precision local body position.

The 50-kilometer Earth/Moon proxies reproduce directions and angular sizes from a designated observer. They are not true body locations. For a director camera moving tens or hundreds of meters, rebuild the proxies from that camera's physical observer state or render them in an observer-dependent background pass. A 100-meter camera displacement against a proxy only 50 kilometers away can create about 0.11° of artificial parallax, much larger than the real parallax of Earth from L2.

For multiple simultaneous close cameras, each needs its own observer-dependent background treatment. Do not move one shared proxy per camera in a nondeterministic order. Physical Sun direction for forces and spacecraft shading remains tied to the spacecraft state, while the background's apparent direction is tied to the observing camera.

### 5.3 The overview-to-close transition

Use a five-to-eight-second transition, initially with the mission epoch held:

1. Center the context view on the selected spacecraft marker while retaining the orbit and Earth/Sun labels.
2. Move into an L2/transfer oblique map so the spacecraft location and flight-path tangent are obvious.
3. Match the viewing direction of that map camera to the upcoming close camera.
4. Crossfade or perform a bounded scale transition into the physical close render. Keep a small orbit inset visible.
5. Replace the overview's enlarged spacecraft glyph with the actual geometry. Fade graphic labels and scales at the transition boundary.
6. Resume mission-time playback only when the new view, epoch, lighting, and overlay agree.

Show a brief `Scale transition` indicator and the current reference frame. The transition is presentation, not a camera or spacecraft physically traveling across the solar system. Do not change telescope scale inside the physics scene.

## 6. Camera presets and placement

### 6.1 Presets to implement

These cameras answer different visual questions. Distances are derived from spacecraft bounds and field of view, not hard-coded equally for both telescopes.

| Preset | Reference and placement | What it reveals |
|---|---|---|
| Solar Overview | Heliocentric, looking toward the Sun–Earth region from above the ecliptic | Annual context, actual body positions, and where the selected spacecraft lies |
| Orbit Oblique | Earth/L2 rotating map, elevated oblique angle | Three-dimensional loop or transfer geometry |
| Orbit Top | Same map, looking along ecliptic north | In-plane path and current-position motion |
| Orbit Side | Same map, looking across the ecliptic | Vertical excursions and the nonplanar path |
| Sunward Three-Quarter | Local camera on the Sunward hemisphere, oblique to the shield normal | Shield layers, illuminated face, spacecraft silhouette, Sun direction |
| Shield Edge | Local camera near a side-on viewing direction, with safe geometric clearance | Sun rays, shielding relationship, boresight, and projected motion direction |
| Optics Three-Quarter | Local view of the mirror/aperture side, with a deliberately chosen exposure | Optical hardware and target-pointing geometry; some surfaces remain very dark |
| Orbital Follow | Camera follows translation but uses a declared inertial or orbital orientation | Spacecraft attitude independently of the orbital path |
| Body Inspection | Camera orbit in the calibrated body frame, mission epoch optionally held | Hardware detail; on-screen label identifies camera motion |

Assign optional number-key shortcuts 1–9 only after checking existing application bindings. Make every preset available through named buttons so the demo is usable without memorizing keys.

### 6.2 Fit the telescope with a margin

Compute a bounding sphere around spacecraft-only render geometry. Let its center be `c`, radius `R`, and the camera's limiting half field of view be `θ`, the smaller of horizontal and vertical half-angles. For a desired screen occupancy fraction `η`, a conservative sphere-fit distance is

\[
d\ge\frac{R}{\sin[\arctan(\eta\tan\theta)]}.
\]

Start with `η=0.65–0.75`, then assess the actual silhouette and room for labels. For example, `R=15 m`, full limiting field of view 40°, and `η=0.70` give a distance of approximately 61 meters. This is illustrative framing, not a measured JWST radius.

Use spacecraft-only bounds for both distance and clipping decisions. Keep the near plane well in front of the nearest geometry without slicing shield layers, and the far plane appropriate to the selected render context. A local background pass avoids extending the detailed hardware depth buffer to astronomical distances.

### 6.3 Compute stable camera orientation

OpenUSD cameras look along local −Z with +Y up. Given eye `e`, target `c`, and an intended up direction `u`, construct

\[
f=\operatorname{normalize}(c-e),\quad
x=\operatorname{normalize}(f\times u),\quad
y=x\times f,\quad
R_{IC}=[x\ y\ -f].
\]

If `f` is nearly parallel to `u`, select a fallback based on the previous camera orientation or another stable basis. Maintain quaternion sign continuity and avoid a roll flip while crossing poles. Smooth camera paths in presentation time, not by altering physical attitude. [OpenUSD camera convention](https://openusd.org/release/api/class_usd_geom_camera.html)

For the Sunward preset, define `s` as the spacecraft-to-Sun unit vector and `b` as the calibrated boresight. Let `a` be the normalized projection of `b` perpendicular to `s`. A candidate eye direction is

\[
\hat e=\cos\alpha\,s+\sin\alpha\,a,
\]

with an initial `α` around 35°–55°. Place the camera at `c+d ê` and aim at `c`. If the projection degenerates, use another calibrated transverse axis. Choose the final preset through silhouette, collision-clearance, and visibility checks for each spacecraft. A similar construction near `α=90°` supplies a starting shield-edge view.

The Sunward direction and the shield normal are not identical constraints. Use the calibrated v2 geometry and its finite-Sun occlusion tests to verify which surface the camera is seeing. Do not rotate the spacecraft to produce a better-looking shot.

### 6.4 Intrinsics and unit traps

Use plain `UsdGeom.Camera` for director views. A sensor wrapper is needed only when the camera requires its particular runtime sensor/annotator functionality. NVIDIA's current camera documentation has changed around the 6.0 transition, so check wrappers against the pinned container instead of introducing a legacy import into this feature.

OpenUSD focal length and aperture attributes use tenths of a stage unit. In a meter stage, a physical 50-millimeter focal length corresponds to raw `focalLength=0.5`, and a 36-millimeter sensor width corresponds to raw horizontal aperture `0.36`. Equal accidental scaling of both can preserve field of view while still corrupting physical camera parameters. Match aperture aspect ratio to the output image. [NVIDIA camera authoring and units](https://docs.isaacsim.omniverse.nvidia.com/latest/sensors/isaacsim_sensors_camera.html)

Start with moderate perspective, no depth of field, and no cinematic motion blur. Use a lens-equivalent framing around 35–70 millimeters where suitable, with each actual aperture and field of view recorded in the preset. Orthographic top/side orbital maps are useful because they make distances and path shapes easier to compare.

## 7. Orbit and reference overlays

### 7.1 Draw the trajectory actually represented by the data

Build trails from the same timestamped ephemeris provider used to position the current marker. Reuse the fetched source and hash manifest; do not independently approximate the orbit with an ellipse.

Display:

- A historical/reference trail, current marker, and optional future reference segment.
- A separate predicted trajectory only when the predictive model is selected.
- The Sun–Earth line, L2 marker, ecliptic reference plane, and optional Earth/Moon orbital context.
- A Sunward arrow, photon-travel arrow when teaching shading, calibrated boresight, and velocity arrow in the declared view frame.
- A scale bar, mission date/time, replay direction/rate, camera name, state source, and reference-frame label.

Distinguish curves with both labels and line style. For example: solid reference history, dashed future ephemeris, and a differently styled predicted maneuver branch. A future Horizons segment is not automatically reconstructed flight truth. Read the source coverage and prediction/reconstruction metadata before choosing its label.

Keep an orbit inset visible in the close view. At the floating origin the telescope can remain centered while its physical position changes by thousands of kilometers; the moving map marker, changing epoch, and telemetry make that movement understandable.

### 7.2 Frame-consistent trails and velocity arrows

Let `R_FI(t)` map inertial vectors into the chosen rotating frame, with moving origin `r_O(t)`. A rotating-frame history uses each sample's own basis:

\[
p_F(t_i)=R_{FI}(t_i)[r_{SC}(t_i)-r_O(t_i)].
\]

A tangent velocity in that frame is

\[
v_F=R_{FI}(v_{SC}-v_O)-\Omega_F\times p_F.
\]

The second term accounts for rotation of the axes. Merely rotating the inertial velocity vector will generally not produce the tangent to the plotted rotating trajectory.

For an inertial-history display rebased at the current display epoch `t*`, use the same display origin and orientation for all historical points: `p(t_i)=R_fixed[r_SC(t_i)−r_O(t*)]`. Do not subtract each historical point's own spacecraft position, which would collapse the trail to zero. Do not mix this inertial-history convention with the rotating-frame history in one unlabeled curve.

If the map origin is an approximate instantaneous L2 point, derive its velocity consistently or use the differentiated transformed path for the tangent. A finite-difference cross-check against adjacent trajectory samples is an effective sign/frame test.

The spacecraft boresight should follow its attitude/pointing model, not the trajectory tangent. A telescope does not need to face the direction of travel. During reverse playback, the physical velocity arrow still represents forward-time velocity; add a separate rewind indicator rather than silently negating the physical velocity.

### 7.3 Overlay implementation in Omniverse

Use a dedicated overlay layer or render pass for arrows, labels, and trails. These graphics must not contribute to solar-pressure area, thermal occlusion, collision geometry, scene illumination, or reflections in the hardware.

For interactive views, `omni.ui.scene` supplies world-linked lines, labels, and manipulators. Bind its view/projection matrices to the viewport through the documented `SceneView` mechanism. Use ordinary `omni.ui` widgets for the control panel and telemetry. [NVIDIA scene-overlay example](https://docs.omniverse.nvidia.com/kit/docs/omni.ui.scene/latest/Example.html), [Omniverse user-interface framework](https://docs.omniverse.nvidia.com/kit/docs/omni.ui/latest/index.html)

For exported video, drive a deterministic overlay compositor from the same frame manifest and camera matrices. Interactive widgets and editor overlays are not guaranteed to appear in a Replicator render product. This compositor can draw projected paths, labels, inset maps, and telemetry after the clean physical render. It preserves the physical lighting pass and avoids annotation geometry interfering with the telescope.

OpenUSD `BasisCurves` can also represent persistent paths, especially in the separate overview scene. Use explicit points, curve type, and widths; verify they appear in the chosen capture route. Debug drawing is useful for development but should not be assumed to survive every render-product or export path. [OpenUSD curve schema](https://openusd.org/release/api/class_usd_geom_basis_curves.html), [Isaac Sim debug drawing](https://docs.isaacsim.omniverse.nvidia.com/latest/utilities/debugging/ext_isaacsim_util_debug_draw.html)

Decimate dense trajectories using a screen-space error budget, initially below half a pixel in the exported view, while retaining all maneuver boundaries and extremal points. In the hardware close view, avoid drawing an enormous full orbit through the local depth buffer; use the map inset or a limited projected tangent segment.

## 8. Fix readability through camera and exposure settings

The supplied image shows large featureless bright areas on the Sunward views and very little detail in the anti-Sunward views. It demonstrates a strong contrast difference, but it is not suitable as the final demo framing. It also cannot by itself certify the calibrated irradiance, body-frame alignment, or shield occlusion. The v2 finite-Sun and frame-calibration evidence should remain the source for those claims.

The image's displayed luminance metrics need their original definition and normalization before numerical interpretation. A label above 255 does not mean that an eight-bit screenshot pixel contains that value. Do quantitative checks on the appropriate linear render output and masks, not on the encoded display image.

Preserve the existing Total and Spectral Solar Irradiance Sensor-1 (TSIS-1) calibrated Sun and background-only star treatment. Improve the demonstration with:

1. **Oblique views.** Show foil layers, edges, bus features, and silhouette rather than looking directly at the brightest normal-incidence face.
2. **Exposure presets.** Choose fixed exposure per continuous shot. Reduce the Sunward exposure enough to retain surface structure; use a separately declared dark-side exposure where useful.
3. **A recorded tone-mapping transform.** Use the installed renderer's documented exposure and tone-mapping controls. Disable automatic exposure in comparison/evidence shots.
4. **A separate inspection option.** Use labeled edge outlines, wireframe, or false-color geometry when the physically shaded side is too dark to explain. This changes the visual explanation, not solar power or heating.
5. **A useful background policy.** Accept that stars can be faint or absent in a sunlit-hardware exposure. If a star map is enhanced for orientation, label that display treatment and keep the physical source direction unchanged.

NVIDIA documents tone-mapping operators, exposure, automatic exposure, and motion-blur controls in its rendering documentation. Record the exact settings and color pipeline with each capture. [Omniverse rendering post-processing](https://docs.omniverse.nvidia.com/materials-and-rendering/latest/rtx_post-processing.html)

For quality checks, use a spacecraft mask and inspect clipped-pixel fraction, bright foil detail, shield-edge continuity, silhouette clearance, and label readability. As an initial visual target, seek less than about one percent fully clipped spacecraft pixels in a hero shot, excluding deliberately saturated solar disks and isolated glints. Adjust this target based on physical material behavior; it is a production target, not a radiometric law.

Save selected scene-linear high-dynamic-range diagnostic frames, verifying the actual render buffer and color transforms. An OpenEXR filename alone does not guarantee unclipped linear radiance. Preserve the clean image alongside the annotated delivery frame.

Turn off motion blur for the initial accelerated orbit films. A shutter interpreted across six mission hours produces a different measurement from a normal camera exposure, and a cinematic blur can hide timing errors. Add physically defined exposure integration only after mission-time mapping is proven. Clear or settle temporal rendering history after camera cuts and large time jumps to avoid ghosted shield edges and stars.

## 9. Time controls: forward, backward, pause, and seek

### 9.1 Separate the four notions of time

The Director needs explicit mappings among:

- Mission epoch, used by ephemerides, attitude, and environment.
- Physics integration time, advanced in positive validated substeps for a dynamic branch.
- OpenUSD evaluation time, used to sample authored animation.
- Presentation time, used by camera tours and the output video.

For output frame `n` at frame rate `f_out`, presentation time is `τ=n/f_out`. The shot specifies a mission-time mapping `T(τ)`. A held epoch has constant `T`; a replay shot can have positive or negative slope.

For the reported six-hour-per-time-code replay mapping,

\[
T=T_0+21600(u-u_0),\qquad
t_{Kit}=u/f_{USD},
\]

where `u` is the OpenUSD time code and `f_USD` is the stage's `timeCodesPerSecond`. Read this mapping from each stage's actual sidecar; do not impose it on an epoch companion.

At 60 OpenUSD time codes per timeline second, normal timeline playback with six hours per code advances **15 mission days per second**. Thus a generic “1×” Play button can be extremely misleading. Show mission rate explicitly, such as `1 mission day / second`, and reserve `1× real time` for one mission second per presentation second.

For desired mission speed `β=dT/dτ`, drive `du/dτ=β/21600`, or the equivalent explicit state sampler. If a shot spans `[T_a,T_b]` in `N` output frames and includes both endpoints, use

\[
T_n=T_a+\frac{n}{N-1}(T_b-T_a),\quad n=0,\ldots,N-1.
\]

Your reported 1,457 JWST samples at six-hour spacing span 364 days between the first and last sample. The Roman 129-sample arc at the same spacing spans 32 days. Derive actual first/last epochs from the data and label the coverage accurately instead of assuming an exact 365-day loop.

NVIDIA distinguishes timeline, physics, and rendering rates. Configure them deliberately and verify the observed step counts. A render frame is not inherently one physics step or one ephemeris sample. [Isaac Sim simulation timing](https://docs.isaacsim.omniverse.nvidia.com/latest/physics/simulation_fundamentals.html)

### 9.2 Playback controls

Implement a compact transport panel:

- Play forward, pause, and play backward for replay/history modes.
- Signed speed presets with explicit units, plus a rate slider.
- Previous/next source sample and previous/next presentation frame as separate commands.
- Date/time entry, a coverage-bounded scrubber, and bookmarks for the initial epoch, a useful shield view, a trajectory extremum, and any known maneuver.
- `Hold epoch while moving camera` for inspection and transitions.
- `Return to reference` and `Restore initial view` as distinct actions.

For replay, use a validated position/velocity interpolant and spherical linear interpolation for quaternions, or the established project's attitude evaluator. Check attitude and Sun constraints between authored samples, not only at the knots. Preserve maneuver discontinuities and dataset gaps; do not bridge them with an unqualified smooth curve.

Update the telescope, Sun direction/intensity/diameter, Earth/Moon direction/phase/size, relevant star-frame transform, orbit marker, overlays, and timestamp as one consistent frame request. Reject an out-of-coverage request with a visible coverage state. Do not silently extrapolate Roman beyond its published transfer arc.

### 9.3 Protect the numeric-time companion fix

The earlier bug came from OpenUSD time samples taking precedence over defaults at numeric evaluation times. Preserve that lesson in the Director:

1. Choose either authored replay sampling or the project's explicit state evaluator for a shot.
2. In epoch mode, use the verified single-sample companion at its supported numeric time.
3. In a live branch, isolate the dynamic root from the reference animation writer through the existing mode adapter or a dedicated composition variant. Keep a reference ghost separately if needed.
4. Read back the composed transform and light direction at the exact numeric time used to render.
5. Never assume writing a default value over a time-sampled property updates the numeric-time image.

If a runtime layer changes transform operations or blocks time samples, implement that as a deliberate tested ownership change, including the transform stack. Do not indiscriminately clear the calibrated asset transforms. The recording gate must compare evaluated state, not merely the values requested by a setter.

### 9.4 Reverse is history playback

Reference ephemerides can be sampled in descending time order. A controlled physical simulation with actuators, damping, fuel use, thermal state, or random events cannot be safely treated as a negative-timestep movie.

For a dynamic branch, implement backward inspection as recorded-state playback. To resume controllable simulation from an earlier point:

1. Restore a checkpoint at or before the requested epoch.
2. Replay recorded commands forward with positive integration steps to the requested point.
3. Pause and verify complete subsystem state.
4. Fork a new branch if the next commands differ from the recorded future.

Checkpoint position, velocity, attitude, angular velocity, propellant, mass/inertia, wheel states, mechanism states, controller integrators, actuator states, thermal state if coupled, random-number state, model parameters, and source identities. For PhysX, also account for backend state that may not be serialized by OpenUSD alone. Saving a `.usd` file is not automatically a full physics checkpoint.

If exact backend restoration is unsupported, provide a view-only recorded history and a separately initialized restart with a disclosed tolerance. The user should know whether they are inspecting history or continuing the exact simulated branch.

## 10. Physical telescope controls

### 10.1 Four explicit modes

Use **Reference Replay**, **Epoch Inspection**, **Live Maneuver**, and **Recorded History**. The active mode must remain visible. Camera navigation remains available in every mode and has its own input focus.

Reference Replay follows the ephemeris and the chosen attitude provider. Live Maneuver initializes from a selected epoch, then the force/torque solver owns subsequent state. Recorded History plays an already executed branch. Epoch Inspection holds the physical state while cameras and overlays change.

The supplied reference trajectory is a baseline after a maneuver, not the new spacecraft's future. Render reference, executed, and predicted trajectories separately. Initialize wheel and control state from the best available data or an explicitly declared assumption; an orbital vector alone does not provide that internal state.

### 10.2 Pilot controls to expose

Provide these controls through a clearly labeled panel:

- **Translation:** Command frame, direction, thrust or requested change in velocity, and burn duration. Show applied thrust, accumulated change in velocity, elapsed burn time, and remaining modeled propellant.
- **Attitude:** Target orientation/boresight or body-rate command, commanded slew rate, actual angular rate, pointing error, and wheel momentum/saturation state.
- **Command frame:** Body axes, inertial axes, or Sun-relative radial/transverse/normal axes. Label the selected frame beside every vector entry.
- **Constraint mode:** Science-constrained pointing by default, plus an explicitly labeled engineering exploration mode that reports illumination/power/thermal-envelope violations.
- **Run management:** Begin maneuver branch, release/cancel command, checkpoint, restore, return to reference, save command log, and record history.

Use a “hold to thrust” interaction for manual translation with an optional precisely timed burn command. On key release, window focus loss, pause, stage close, or controller unload, cancel latched manual input. A stop-thrust button sets commanded thrust to zero; it does not erase existing velocity. A hold-attitude command uses the controller rather than zeroing angular velocity.

Bind spacecraft keys only when the pilot panel has explicit command focus. A common camera-navigation key must not secretly fire a thruster while the user is moving the viewpoint. Display `Camera navigation` versus `Spacecraft control` prominently.

### 10.3 Apply real modeled forces and torques

Commands must flow through the implemented actuators and dynamics:

\[
F_I=R_{IB}\sum_k T_k d_{k,B},\qquad
\tau_B=\sum_k(r_k-r_{COM})\times T_kd_{k,B}+\tau_{other,B}.
\]

Reaction wheels exchange angular momentum with the bus. Thrusters consume propellant according to the modeled performance. Use the existing force, inertia, wheel, and thermal implementations; do not implement piloting by editing the telescope's position or orientation transform every frame.

For a small constant-force maneuver with approximately fixed mass and direction,

\[
\Delta v\simeq F\Delta t/m.
\]

Use this as a local unit/sign sanity check, then compare the integrated result with the full force model. A requested change in velocity should be allocated to achievable actuator commands or clearly labeled as an idealized actuator experiment. Restrict the available controls to actually implemented capabilities; do not invent mission thruster locations or wheel torque limits.

A body-frame burn follows the spacecraft's attitude during the burn. An inertial-direction request requires the controller/allocation to maintain that direction within actuator constraints. Do not silently treat these as identical. For the Sun-relative command basis, define `r=r_SC−r_Sun`, `v=v_SC−v_Sun`, `e_R=r/|r|`, `e_N=(r×v)/|r×v|`, and `e_T=e_N×e_R`. Handle a near-zero angular-momentum singularity explicitly. The transverse axis is generally not parallel to the actual velocity during transfer. A velocity-aligned command frame needs its own separate definition and label. Derive all these vectors from physical states, not display proxy locations.

In a floating-origin dynamic mode, keep the physical local axes inertially fixed while rebasing or advancing the origin, and include the correct origin-acceleration subtraction. A physically rotating local frame would additionally require Coriolis, centrifugal, and Euler terms. Keep the rotating orbital map as a presentation transform. Keep the precision trajectory in the existing external state model, and use the calibrated PhysX attitude/mechanism integration only for the degrees of freedom it owns. Do not apply full orbital gravity twice or combine an ephemeris pose writer with dynamic integration of the same pose.

Validate pointing constraints through command feasibility and actual state monitoring. Silently clamping a quaternion would bypass the torque dynamics. In engineering exploration, show violations and their modeled consequences rather than asserting the telescope is still in a valid science attitude.

### 10.4 Make small maneuvers visible without falsifying them

A physically reasonable short burn will not visibly move a telescope across an L2-scale map. Show the result through:

- A local inertially oriented follow camera for attitude slews, so the camera does not rotate with the bus and hide the maneuver.
- A reference ghost at the same epoch and a numeric position/velocity difference.
- A maneuver inset with its own scale and an optional, prominently labeled displacement magnification.
- Actual and requested torque/thrust traces, wheel momentum, pointing error, and predicted path divergence.

Use a small, bounded slew and burn chosen from the implemented actuator envelope. Establish the command profile in a rehearsal and record it, then reuse it for deterministic capture. The whole observatory must still obey its control and environmental constraints in science mode.

The 30-day propagation residual reported in your evidence is a regression result for that configuration. Display a prediction horizon and model identity; do not portray the forecast as a mission-certified trajectory or extend the result beyond its tested domain. Reference replay remains the preferred source for the orbital tour.

## 11. Shot plans for the four recordings

These timings are a starting production plan. Holds, seeks, and mode changes must appear in the frame manifest and on screen. All films retain a readable mission timestamp, source/mode label, and current camera name.

### 11.1 JWST Flight Replay, approximately 120 seconds

1. **0–12 seconds, Solar Overview:** Establish Sun, Earth, Moon inset, Webb marker, and the selected coverage. Display the source frame and enlarged-glyph label. Hold at the first epoch while the camera settles.
2. **12–35 seconds, Orbit Oblique:** Transition into the Earth/L2 map. Advance the current marker along the actual sampled loop, showing the Sun–Earth line and vertical extent. Choose the time rate from the desired covered interval, not from native timeline Play.
3. **35–45 seconds, Orbit Top and Side:** Show the same epoch in both projections. Briefly hold mission time during each camera change so differences are attributable to viewing direction.
4. **45–55 seconds, Seek and transition:** Explicitly seek to the configured September epoch, hold it, and make the matched transition into the meter-scale view. Keep the orbit inset.
5. **55–75 seconds, Sunward Three-Quarter:** Show shield structure, Sunward/photon arrows, calibrated boresight, and the current point on the orbit. Resume a moderate displayed replay rate after the camera arrives.
6. **75–90 seconds, Shield Edge:** Show the shield-versus-target geometry without turning the spacecraft toward its velocity vector. Keep the physical velocity arrow and its reference label.
7. **90–105 seconds, Optics Three-Quarter:** Use the declared dark-side exposure or inspection overlay to reveal structure. Do not add an unlabeled fill light.
8. **105–115 seconds, Controls demonstration:** Pause, reverse through a short selected interval, and switch to the inertial follow view. Show rewind and the unchanged forward-time physical velocity convention.
9. **115–120 seconds, Final reference view:** Return to a selected epoch with the orbit inset, camera, mode, and data coverage readable.

### 11.2 Roman Flight Replay, approximately 120 seconds

1. **0–12 seconds, Solar/Earth context:** Identify Roman as being on the post-launch transfer arc. Show Earth/Moon context and the L2 destination marker with the source interval.
2. **12–40 seconds, Transfer map:** Advance from the first to the last available transfer sample over a controlled duration. Distinguish reconstructed and predicted source segments if the metadata requires it. Do not close the path into a halo orbit that the dataset does not contain.
3. **40–50 seconds, Top and side views:** Make the transfer's three-dimensional geometry and its relationship to the Sun–Earth line clear.
4. **50–60 seconds, Selected-epoch transition:** Seek visibly to the configured epoch, hold it, and transition to the local spacecraft view.
5. **60–80 seconds, Sunward Three-Quarter:** Show the solar-array/sunshade/baffle orientation appropriate to Roman's calibrated model. Use Roman's own body frame and pointing constraints.
6. **80–95 seconds, Shield Edge and aperture view:** Show the protected optical aperture, Sun direction, and evaluated constructed attitude. Use a flight-attitude label only if its provenance establishes telemetry. Retain the moving/held-state label and map inset.
7. **95–110 seconds, Transport controls:** Pause, step one source sample, rewind several samples, and return. Show exact dates and coverage stops.
8. **110–120 seconds, Final context:** Finish with a transfer-map inset and the local model. If an operational L2 design path is offered as context, make it a separate optional labeled design layer.

### 11.3 JWST Flight Epoch, approximately 90 seconds

1. **0–12 seconds:** Establish the configured epoch and Webb's location in the solar/L2 context. Display `Epoch held`.
2. **12–22 seconds:** Perform the scale transition into the Sunward Three-Quarter view.
3. **22–45 seconds:** Tour the shield, edge, and optical side using camera motion only. Keep the epoch fixed and display boresight/Sun references.
4. **45–50 seconds:** Create a labeled Live Maneuver branch from this state and its complete configured subsystem initialization.
5. **50–65 seconds:** Execute the rehearsed small attitude slew with an inertially oriented camera. Show wheel momentum and pointing error.
6. **65–78 seconds:** Execute the rehearsed short burn. Show change in velocity and the reference-relative displacement inset.
7. **78–86 seconds:** Replay the recorded branch backward as history, then restore the initial checkpoint using the supported restoration path.
8. **86–90 seconds:** Finish at the original held epoch and camera, with the restored mode visible.

If live maneuver readiness is not yet green for that launcher, record the frozen inspection tour as its own completed artifact and retain the maneuver chapter as pending. Do not substitute direct transform animation for a physics demonstration.

### 11.4 Roman Flight Epoch, approximately 90 seconds

Use the same overall structure as the Webb epoch film, with Roman's transfer location, calibrated geometry, mass/inertia, actuator configuration, and constraints. Select a maneuver profile independently for Roman; do not reuse Webb's raw torque or burn settings merely to obtain similar-looking motion.

During the context sequence, show the actual transfer arc around the held epoch. During the maneuver sequence, display the simulated branch and its reference difference. End by restoring the original epoch state. A static epoch film and a post-epoch simulated branch have different claims and must remain labeled throughout.

### 11.5 Record the real application too

For each launcher, make a separate short desktop capture showing:

- The desktop entry being opened and the application's `DEMO_READY` state.
- A useful initial camera with no obstructing camera glyph or mesh.
- Play/Pause and a camera change.
- Reverse/seek for replay, or a held-time camera tour for epoch mode.
- Maneuver mode controls when their integration is accepted.

These clips prove interactive operation. The clean deterministic films explain the physics more clearly. Save both types; an offline beauty render alone does not prove the desktop entry works.

## 12. Deterministic capture and video export

### 12.1 Use a frame manifest as the recording authority

Before rendering, resolve every output frame into presentation time, mission epoch, selected state provider, camera, display context, scale, overlay flags, and exposure. All scene and overlay updates consume that same request.

During reference/epoch capture, suspend autonomous mission-clock and force-integration callbacks. Apply the requested state, evaluate the intended OpenUSD time, and capture without advancing mission or physics time. Render settling is not a physical time advance.

NVIDIA's versioned Replicator workflow documents explicit capture, `delta_time=0.0`, render settling subframes, and waiting for frame/write completion. The public page cited here is 6.0.0; verify exact signatures in your pinned 6.0.1 container. [Isaac Sim Replicator capture workflow](https://docs.isaacsim.omniverse.nvidia.com/6.0.0/replicator_tutorials/tutorial_replicator_sdg_workflows.html)

```python
# Planned Kit-extension coroutine. The 'demo' adapter is project code
# to implement; this is not a standalone working recorder.
import omni.replicator.core as rep
import omni.timeline

async def capture_demo(rows, demo):
    timeline = omni.timeline.get_timeline_interface()
    timeline.pause()
    rep.orchestrator.set_capture_on_play(False)
    demo.suspend_autonomous_drivers()
    try:
        try:
            for row in rows:
                # Includes state, numeric USD evaluation time, camera/render
                # product, context-map state, and exposure. Await readiness.
                await demo.apply_frame_and_wait(row)
                before = demo.clock_snapshot()
                await rep.orchestrator.step_async(
                    delta_time=0.0,
                    pause_timeline=True,
                    rt_subframes=8,
                    wait_for_render=True,
                )
                if demo.clock_snapshot() != before:
                    raise RuntimeError("Physical time advanced during capture")
                demo.append_capture_receipt(row, demo.readback_state())
        finally:
            # Flush queued images even if a frame or assertion fails.
            await rep.orchestrator.wait_until_complete_async()
    except Exception:
        demo.mark_capture_failed()
        raise
    finally:
        demo.finish_capture_session()
```

The `demo` methods are proposed project interfaces, not NVIDIA application programming interfaces. Cleanup must leave the timeline paused and manual actuator commands released; it must not unexpectedly resume a burn. The recorder must also create the supported render product and writer, attach them, warm the materials, and validate captured outputs. Attach writers after warm-up or explicitly exclude warm-up frames from numbering and manifests. Test eight render subframes as a starting point; tune based on image convergence and renderer mode.

In a standalone process, use the documented synchronous capture variant where appropriate. Inside the running Kit application, use asynchronous operations so the application loop can progress. `delta_time=0.0` controls the Replicator time advance; it cannot stop a separate custom callback from advancing its own mission clock. The ownership rule and clock assertion are both necessary.

For Live Maneuver footage, first execute and log the branch with normal positive physics substeps. Then replay its sampled state for expensive deterministic image capture. This makes recording independent of transient rendering performance. Verify that the playback includes all modeled visible mechanisms and attitude motion, not only the center-of-mass transform.

### 12.2 Two reliable capture routes

**Preferred:** Use Replicator or a controlled render-product sequence, save clean numbered images, draw overlays from the frame manifest, and encode the resulting delivery frames. Reuse the already verified project writer/backend integration where possible.

**Optional operator route:** Enable `omni.kit.window.movie_maker` through the Extensions Manager and use **Rendering > Movie Capture** if available in the pinned build. Select the camera, output range, resolution, renderer, and format. Use it after the Director's shot has been baked to presentation-time animation, or after its timeline ownership is explicitly tested. Its motion-blur subframes are not the same concept as Replicator's settling subframes. [NVIDIA Movie Capture](https://docs.omniverse.nvidia.com/extensions/latest/ext_core/ext_movie-capture.html)

For a single-frame diagnostic, the viewport capture utility can save the selected render buffer and return an asynchronous completion handle. Confirm the camera and rendered frame have actually updated before saving. A renderer frame identifier is not a mission epoch. [Viewport capture utility](https://docs.omniverse.nvidia.com/kit/docs/omni.kit.viewport.utility/latest/omni.kit.viewport.utility/omni.kit.viewport.utility.capture_viewport_to_file.html)

Keep desktop recording separate from these clean scene captures. Use the workstation's supported screen-recording tool for the launcher/control proof clips. Preserve cursor and control-panel visibility there; exclude unrelated desktop content.

### 12.3 Output bundle

For each of the four films, save:

- Delivery video with readable orbit/telemetry overlays.
- Clean numbered Portable Network Graphics (PNG) frames, at least until the review is accepted.
- Selected verified scene-linear OpenEXR diagnostic frames and spacecraft masks.
- A per-frame manifest and capture receipts.
- Shot/camera configuration, software/container identity, source/asset hashes, acceptance report, and full execution log.
- The short desktop launcher/control proof clip.

The manifest should include output index, presentation seconds, mission epoch/time scale, state mode/source/branch, source hashes, inertial state and calibrated quaternion, camera extrinsics/intrinsics, display frame/origin/scale, exposure/color settings, overlay choices, requested versus evaluated state, timeline before/after, physics step count before/after, and output filename/hash.

Encode the final ordered frames only after validation. For an installed FFmpeg build with the software H.264 encoder, an example is:

```bash
ffmpeg -framerate 30 -start_number 0 -i 'frames/frame_%06d.png' \
  -c:v libx264 -crf 18 -preset slow -pix_fmt yuv420p \
  -movflags +faststart jwst_flight_replay_demo.mp4
```

Select a pinned supported encoder if that one is unavailable. Ensure numbering is gap-free, image dimensions are constant, and color handling is defined before encoding. Input frame rate defines video timing; mission timing remains in the manifest. [FFmpeg image-sequence input documentation](https://ffmpeg.org/ffmpeg-formats.html#image2)

### 12.4 Cosmos is optional after the real demo

The requested physics demonstrations should be native Isaac Sim footage. Your existing CosmosWriter exports and cached Cosmos 3 model can remain available for a later, separately labeled visual-variation experiment. The Demo Director, camera repair, orbit maps, controls, and four recordings do not depend on running Cosmos generation.

Preserve decision D-190's recorded status until that branch is actually executed and validated. If generation is later performed, retain native reference frames and test for changed geometry, stars, shadows, and motion. A generated variant must not replace the native evidence video or its physical state labels. The documented CosmosWriter is a data export path, not proof of compatibility with every model recipe. [NVIDIA CosmosWriter example](https://docs.isaacsim.omniverse.nvidia.com/6.0.0/replicator_tutorials/tutorial_replicator_isaac_snippets.html#cosmos-writer-example)

## 13. Implementation work packages

### Package A. Runtime and launcher repair

Inspect the four launchers and the full failing log on the workstation. Establish the actual root cause, correct it in the application/launcher integration, and add readiness markers and a lifecycle regression. Keep the pinned runtime and existing publication process. Produce a launcher-to-stage-to-manifest report and successful lifecycle evidence for all four entries.

**Exit condition:** All four entries open the intended v2-based scene, pass the Play/Stop/reload sequence, and select a usable initial camera. No active-scene exception remains.

### Package B. Demo composition and camera rig

Create a dedicated demo layer/configuration, separate from immutable published physical assets. Implement spacecraft-only bounds, camera presets, explicit active-camera selection, editor-glyph visibility settings, and any narrowly identified mesh-visibility override.

**Exit condition:** Each craft is framed with clearance in every required close camera; the giant-camera obstruction is absent from both viewport presentation and final renders; camera movement never changes the physical body transform.

### Package C. Orbital views and overlays

Implement the solar overview, Earth/L2 map, source-derived trails, current-position marker, rotating-frame tangent, Sun/boresight references, and close-view orbit inset. Implement observer-correct background rendering for camera moves and the matched scale transition.

**Exit condition:** All views show the same epoch; map coordinates and trail tangents match independent calculations; Earth/Moon proxies introduce no measurable false parallax beyond the declared tolerance; capture contains the intended overlays.

### Package D. Demo clock and transport

Implement the explicit mission/presentation/time-code mapping, speed units, pause, seek, sample stepping, reverse history, coverage stops, and epoch holds. Regress the numeric-time/default precedence bug using the actual render time.

**Exit condition:** Forward then reverse replay returns to the same sampled physical state; a frozen epoch remains frozen through camera tours and render warm-up; source endpoints and labels agree.

### Package E. Pilot controls and branch history

Connect the existing dynamics/wheel/mechanism models to the control panel through a single selected state owner. Add commands, input focus, limits, cancel behavior, branch creation, command recording, and supported checkpoint/history behavior.

**Exit condition:** Integrated forces/torques produce the expected changes with documented tolerances; camera keys cannot issue spacecraft commands; live physics is never stepped backward; reference and simulated trajectories remain distinct.

### Package F. Capture pilot and four productions

Record a 10–15-second pilot containing a scale transition, bright shield detail, a dark-side view, an orbit overlay, and accelerated motion. Check pacing and frames before rendering all films. Then execute the four shot plans and desktop proof clips with a shared Director and manifests.

**Exit condition:** Complete frame counts and receipts, acceptable readability, correct timestamps/cameras/overlays, and no accidental physics advancement during render-only capture.

### Package G. Review and publication

Integrate the changes through the project's existing review, gate, and agent-log workflow. Verify the status of pull request 18 and the merged baseline before branching or composing new changes. Preserve calibrated v2 inputs and publish a new immutable demo artifact/configuration through the existing asset publisher when accepted. Update launcher targets only after testing the final published paths and hashes.

**Exit condition:** The four desktop entries reproduce the approved demos from the published artifacts, and the film/manifest bundle identifies the exact code and asset revisions. No new result is represented as part of the older sealed execution evidence.

### Suggested module responsibilities

Map these logical responsibilities into the repository's existing structure after inspection; these names are proposals, not assertions that files already exist:

- `launch_preflight`: stage/context identity, readiness, and lifecycle diagnostics.
- `demo_state_adapter`: one interface over existing ephemeris and dynamic-state providers.
- `demo_clock`: mission/presentation/time-code mapping and coverage validation.
- `demo_director`: shot execution and atomic view-state updates.
- `demo_cameras`: calibrated presets, framing, interpolation, and observer background.
- `demo_orbit_overlay`: reference frames, trajectories, labels, and inset rendering.
- `demo_controls`: transport, pilot focus, actuator commands, and mode transitions.
- `demo_history`: command log, checkpoint/restore, and view-only history playback.
- `demo_capture`: frame manifests, render products, receipts, and movie preparation.

Use a shared configuration per craft/mode rather than four copies of application logic. All four launchers should select configurations through the existing launcher mechanism once its supported arguments are established.

## 14. Acceptance evidence before calling the demos complete

Use the existing numerical tests as regression coverage and add only tests that address new integration, visual, clock, or control risks. The following are completion criteria for this feature:

1. **Launcher identity and lifecycle:** All four desktop entries load the intended published stage, context, epoch, camera, and model versions; Play/Pause/Stop/reload work without the tensor-view exception.
2. **Physical state ownership:** Exactly one provider owns each degree of freedom. Switching between replay and dynamic mode neither doubles gravity nor leaves a competing animation writer.
3. **Trajectory identity:** At selected first/middle/last and transition epochs, the displayed position/velocity agrees with the source provider. The rendered map marker matches its projection to a declared screen-space tolerance, initially one pixel.
4. **Frame correctness:** Rotating-frame paths use per-sample frames; velocity arrows match differentiated displayed paths. Boresight direction is not substituted for velocity direction.
5. **Attitude and lighting:** The v2 mission-frame transform and finite-Sun protection tests remain green. Sun direction, angular diameter, and irradiance agree at the exact rendered numeric time. The star half-turn/obliquity corrections are applied once, not duplicated by the demo layer.
6. **View correctness:** Camera glyphs and housing geometry do not obstruct the telescope; bounds exclude background proxies; camera paths have clearance; body dimensions are unchanged.
7. **Background correctness:** Earth/Moon phase, direction, and angular size remain correct for each camera context. Any overview marker size or displacement magnification is labeled and excluded from physics.
8. **Clock behavior:** Pause holds physical time; camera motion can continue independently; render rate does not alter the chosen mission mapping. Seeking updates every visible subsystem coherently and respects source coverage.
9. **Reverse behavior:** Reference reverse playback reproduces the same state at the same epoch. Live-history reverse uses recorded states or supported checkpoint restoration, with no negative physics steps.
10. **Actuator behavior:** A known small thrust impulse and wheel slew match expected momentum exchange within the existing numerical budgets. Commands cancel on release/focus loss, and restoring a state is visibly a restore operation.
11. **Visual quality:** The physical-light shots retain useful detail and silhouette; exposure is fixed within each comparison shot; intended overlays and labels survive export and remain readable.
12. **Capture synchronization:** Every delivered frame has one matching manifest row and a successful receipt. Requested/evaluated state, camera, exposure, and overlay agree. Rendering-only operations leave physics-step counters unchanged.
13. **Recording integrity:** Frame sequences have no gaps or unintended duplicates, first/final epochs match the shot plan, and the encoded movies preserve ordering, resolution, and duration. The desktop clips visibly demonstrate real launcher/control operation.
14. **Reproducibility:** A repeat run reproduces state and camera values within declared tolerances on the pinned environment. Do not equate this with bit-identical graphics across different drivers or graphics processing units.

For numerical comparisons involving Julian dates, continue using absolute epoch tolerances rather than default relative tolerances at large date magnitudes. The previously discovered multi-day `np.isclose` match window must remain covered by a regression test.

The feature is complete when the viewer can see where each telescope is, identify the frame and time rate, inspect its Sun protection and pointing, reverse the reference history, execute a clearly labeled physical maneuver, and reproduce each recording from its manifest. The next action is Package A: diagnose the active-stage/backend lifecycle in the actual launcher process, then build the Director on that verified runtime.

## 15. How The Demos Were Built

The plan above was executed on 16 September 2026 entirely on the administrator's warm Isaac Sim seat (then the fourth MIG instance of the team card, seat `spare`; the MIG layout and the seat pool retired on 2026-09-17, and the same demos now run as native direct sessions on team-card slices) driven from an IDE over the `jwst-seat` MCP connector, not by cold GUI launches. Every command was ledgered in the seat's `control_ledger.jsonl`, and every stage change went through one lifecycle-safe route so the physics scene registered before anything played. The work followed the packages of section 13 in order, with a physics-validation package inserted before any film was rendered.

- **Seat and connector (Phase 0).** The `spare` instance was returned to the warm pool as the admin seat (`OV_POOL_SEATS=dt,bench,auto,spare`; `apmc5` was granted the `ovpool` Slurm QoS the seat job requests). `~/.cursor/mcp.json` gained `jwst-seat-spare` and `jwst-seat-dt`; the gate loop (scene info, demo state, awaited stage open, physics audit, three frozen-timeline steps, captures, logs, ledger) passed before any code changed. Members wire their own seat with `jwst-mcp-setup` and prove it with `jwst-mcp-setup --verify`; starting the server checks the team seat out for a caller with no lease.
- **Runtime repair (Package A).** The "no active physics scene found" failure of section 3 was diagnosed live: on the seat both the awaited and the synchronous open registered `/World/PhysicsScene` with the simulation manager and Play, Pause, Resume, Stop, Play produced a fresh `SimulationView` each time with zero tensor-view errors, so the launcher failure is a startup-ordering race, not a composition fault. The delayed opener `_open_stage.py` is now idempotent and awaited and publishes `STAGE_READY`, `PHYSICS_READY`, `DEMO_READY`; the seat tools gained `jwst.open_stage` (timeline stopped, root layer verified, physics registry returned); `tools/seat_lifecycle_acceptance.py` is the regression and passes 4 of 4 stages on `flight_stages_v3`.
- **Camera repair and v3 (Package A).** The giant camera of section 4 was the intrinsics: `focalLength` and the apertures were authored in millimetres into a metre stage, where UsdGeom reads tenths of a stage unit, so a 24 mm lens became a 2.4 m gizmo on the hull. `flightstate` now authors `24 mm` as raw `0.24` with the millimetre values kept as attributes, mounts `BoresightCam` 4 m beyond the body bound along the boresight, and `flight_epoch_replay` was rerun (FLT-01 to FLT-08 pass) and published as `flight_stages_v3` with the Roman Horizons arc extended to 2026-10-12 12:00 TDB (171 samples).
- **Physics validation (inserted package).** `flight_physics_validation` (protocol `flight_physics_validation_v1`, criteria PV-01 to PV-09) proves the stages carry real astrodynamics independently of the authoring code; section 17 lists the numbers. Its interface tables (per-epoch telemetry, states, dual geometry, maneuver events) are the only source of every number shown on screen.
- **Overview stages and camera geometry (Packages B and C).** `dtlib.demoscene` authors the display-scaled overview stages of section 5: a heliocentric group at the Sun and a rotating Sun-Earth group at the L2 marker, one stage metre per 1,000 km, mesh-tube trails from every sample, markers time-sampled on the flight-stage grid, four context cameras, a black sky. Trails are meshes because RTX on this seat drew neither linear nor cubic `BasisCurves`. `dtlib.demogeometry` holds the close-view preset constructions of section 6 as pure numpy so the director can evaluate them live from the spacecraft-only bound.
- **Demo director (Packages D and E).** The Kit extension `dt.demo.director` runs inside the seat: a mission clock on wall time with labelled rates, seek and bookmarks, presets from the calibrated body frame, fixed exposure presets, an `omni.ui` HUD, rehearsal scripts, deterministic capture with one receipt per frame, and the Live Maneuver branch of section 10 (a session-layer rigid body with the calibrated mass and inertia, loads through the PhysX force API in the physics-step callback, clamps refused rather than saturated, checkpoint, view-only history, restore). Every control is a `jwst.director.*` command and a `jwst_director_*` MCP tool.
- **Films, proof clips, publication (Packages F and G).** `dtlib.demofilm` and `tools/make_demo_film.py` turned the shot plans of section 11 into frame manifests, captured them in the seat at 0.27 to 0.39 s per 1080p frame, composited the overlays from the receipts, and encoded five films; `tools/record_proof_clip.sh` recorded the streaming client while the director drove each launcher. Everything is published as `flight_demos_v1`; the digital-twin source is on branch `apmc5/flight-demos` (request 21) with nine per-package commits, and the administrative edits are deployed and diff-verified.

## 16. Physics In The Demos And The Formulas Behind The Numbers

Every quantity on screen is computed in double precision by `dtlib.demotelemetry` from the Horizons states and checked by `flight_physics_validation`; the renderer never invents a number. Formulas are written in plain notation so they read the same in this file and in the PDF. Vectors are bold in meaning, not in type: `r` is a position vector, `|r|` its length, `r_hat = r / |r|` its direction, `x . y` a dot product, `x cross y` a cross product.

### 16.1 Frames, Time, And Units

- **Source states:** JPL Horizons vector tables (JWST `-170`, Roman `-211`) on a 6 h grid, sun-centred and earth-centred, in the J2000 ecliptic frame, timestamps in TDB. Positions arrive in au and velocities in au per day and are converted once: `1 au = 149,597,870,700 m`, `1 au/day = 149,597,870,700 / 86,400 m/s`.
- **Stage frame:** the flight stages keep their axes parallel to that ecliptic frame and place the origin on the spacecraft (a floating origin), so a 6 m telescope and a 1.5e9 m distance to Earth never share one float. Everything far away is represented by direction and true distance, and the Earth and Moon proxies ride at a declared display distance with an angularly exact radius.
- **Time code mapping:** the replay stage stores `astro:jdTdbFirst`, `astro:jdTdbLast`, and `astro:sampleCount`; time code `i` is the epoch `jd_first + i * 21,600 s / 86,400`. The director's mission clock advances `jd += direction * rate * dt_wall / 86,400`, where `rate` is the labelled mission seconds per wall second, and it writes `timeline time = code / 24` each frame so the USD samples, the HUD, and the film overlay always agree.
- **Clocks:** TDB is the ephemeris scale; the UTC label subtracts the documented `69.184 s` (TT minus UTC of `32.184 s` plus 37 leap seconds), a fixed offset that moves the Sun by under a thousandth of a degree.

### 16.2 Gravity, The Sun-Relative Equation, And The L2 Marker

Newton's law for the spacecraft relative to the Sun, with the Earth and the Moon (and in the validation the seven planets) as perturbers, is the equation the tracks must obey:

```
a_rel = - GM_sun * r / |r|^3
        + sum over bodies k of GM_k * [ (d_k - r) / |d_k - r|^3  -  d_k / |d_k|^3 ]

r    sun-centred position of the spacecraft
d_k  sun-centred position of perturber k (Earth, Moon, Mercury ... Neptune)
GM   DE440 gravitational parameters: Sun 1.32712440041e20, Earth 3.98600435507e14, Moon 4.902800118e12 m^3/s^2
```

The first term is the Sun pulling the spacecraft. Each bracket is a direct term (the perturber pulling the spacecraft) minus an indirect term (the same perturber pulling the Sun, which is the origin of the coordinates); without the indirect term the sun-relative coordinate would appear to accelerate for no reason. Near L2 the numbers at the configured epoch are `5.76e-3 m/s^2` from the Sun, `2.66e-4 m/s^2` from the Earth, and `1.9e-6 m/s^2` from the Moon, and the HUD shows all three so a viewer sees that gravity has not vanished: the spacecraft is in free fall, which is why its own physics scene declares zero gravity for local bodies.

The L2 marker uses the small-mass approximation of the collinear Lagrange point:

```
d_L2 = |r_earth| * ( mu / 3 )^(1/3),      mu = (GM_earth + GM_moon) / GM_sun
```

It comes from balancing the Sun's pull, the Earth's pull, and the centrifugal term of a body co-rotating with the Earth at distance `d` beyond it, expanded to first order in `d / |r_earth|`. It places the marker about `1.5e6 km` beyond the Earth along the Sun-Earth line and is labelled approximate, because the instantaneous marker of the real eccentric orbit differs from the true libration point by a few thousand kilometres.

### 16.3 The Rotating Frame Of The Orbital Map

The orbital map of section 5 shows the spacecraft in the frame that rotates with the Earth about the Sun, where a halo orbit closes into a loop:

```
e_x = r_earth / |r_earth|                     from the Sun toward the Earth (anti-sun direction at L2)
e_z = (r_earth cross v_earth) / |r_earth cross v_earth|     orbit normal, ecliptic north
e_y = e_z cross e_x                            along-track
R_IR = [ e_x  e_y  e_z ]                       columns are the rotating axes in the inertial frame

r_L2   = r_earth + d_L2 * e_x
p_R    = R_IR^T * ( r_sc - r_L2 )              spacecraft position in the map, origin at the marker
omega  = (r_earth cross v_earth) / |r_earth|^2 angular velocity of the frame
v_L2   = v_earth + omega cross (d_L2 * e_x) + e_x * (d_L2 / 3) * (r_earth . v_earth) / |r_earth|^2
v_R    = R_IR^T * ( v_sc - v_L2 ) - (R_IR^T * omega) cross p_R
```

The velocity subtracts the marker's own motion, including how `d_L2` slides along the line as the Earth's distance changes, and then removes the rotation of the frame; the validation of this step is a unit test that puts a body exactly on L2 of a circular orbit and requires its rotating-frame velocity to be zero (an early version that subtracted the Earth's velocity instead of the marker's left exactly `omega * d_L2`, which the test caught). The JWST loop drawn in the map has a vertical excursion period of `152 days` measured from twenty zero crossings, and the Earth distance runs from `696,105 km` to `1,753,307 km`, the documented amplitude of a JWST halo orbit.

### 16.4 Radiation Pressure And Station Keeping, Read Out Of The Track

The strongest physical evidence in the package comes from differentiating the Horizons positions twice and subtracting gravity. The measured acceleration is the second central difference on the 6 h grid:

```
a_meas(i) = 2 * [ (p(i+1) - p(i)) / h2  -  (p(i) - p(i-1)) / h1 ] / (h1 + h2),   h1 = h2 = 21,600 s
residual  = a_meas - a_rel
```

For a one-year orbit the truncation error of that difference is of order `(omega * h)^2 / 12`, below `1e-8 m/s^2`, so what remains is real. On the 1,441 quiet JWST epochs of 2026 the residual has a median of `2.18e-7 m/s^2`, which is `3.7e-5` of the modelled acceleration, and it points `5.7 degrees` from the anti-sun direction. The cannonball estimate of solar radiation pressure is

```
a_srp = ( S / c ) * ( au / |r| )^2 * C_R * A / m
S = 1,361 W/m^2 at 1 au,  c = 299,792,458 m/s,  C_R A / m = 0.0633 m^2/kg (C_R 1.3, 300 m^2 sunward area, 6,161 kg)
```

which gives `2.82e-7 m/s^2`; the measured residual is `0.77` of it. The sunshield is being pushed by light and the ephemeris shows it. Fourteen epochs stand above a `2e-6 m/s^2` threshold and are listed with their dates instead of being smoothed; they cluster on eight days three to six weeks apart, JWST's station-keeping cadence, and a spike of `1.2e-5 m/s^2` over one 6 h step is a velocity change of about `0.26 m/s`. Roman's near-Earth epochs also exceed the threshold, but there the cause is the grid (section 19).

### 16.5 Irradiance, The Sun's Size, And The Light In The Stage

```
E(r)     = S * ( au / |r| )^2                 inverse-square irradiance, 1,321 W/m^2 at the configured epoch
theta(r) = 2 * asin( R_sun / |r| )            apparent solar diameter, 0.525 degrees, R_sun = 6.957e8 m
```

The stage's distant light is oriented along the observer-to-Sun unit vector at every sample, its angular size follows `theta`, and its intensity scales the published calibrated illuminance by the same inverse square, so shading and exposure change with the epoch for a physical reason. There is one Sun and no fill light, so the anti-sun side is genuinely dark, and the films say so on screen.

### 16.6 The Constructed Attitude And The Sun Angles

The attitude is constructed, not recovered telemetry, and the stage sidecars say so. With `s` the unit vector to the Sun and `z` the unit vector to the science target (the north ecliptic pole by default), the body frame is

```
x = ( s - (s . z) * z ) / | s - (s . z) * z |     sunward transverse axis: the Sun's direction with its boresight component removed
y = z cross x
R_IB = [ x  y  z ]                                 body +Z is the boresight, body +X faces the Sun side
elongation = acos( s . z )                         angle between the Sun and the boresight
shield angle = acos( s . x ) = | elongation - 90 |  angle between the sunward axis and the Sun
```

The elongation stays inside the mission window (85 to 135 degrees for JWST, 54 to 126 for Roman) at every one of the 1,457 samples, measuring `89.8` to `90.1` degrees for JWST and `89.9` to `90.0` for Roman, and the sunward axis stays within `0.2` degrees of the Sun; the Sun-spacecraft-Earth angle never exceeds `31.2` degrees, so the Earth and Moon sit on the shielded hemisphere. The calibrated body axes come from `mission_frames_v1`, whose occlusion sweep proved the cold side shaded across the window; the `R_IB` matrix is stored as a scalar-first quaternion on the state prim, and the live seat read back the composed orientation at three time codes to `0.00e+00 rad` of the provider.

### 16.7 Camera Geometry

```
d = R / sin( atan( occupancy * tan( fov / 2 ) ) )      distance that puts a sphere of radius R at the chosen screen fraction
fov = 2 * atan( aperture / ( 2 * focal ) )             the field of view is a ratio, so it survives the unit fix
raw = mm / ( 100 * metersPerUnit )                     UsdGeom camera intrinsics are tenths of a stage unit
```

The close presets take `R` and the centre from the spacecraft-only body bound (JWST's is 15 by 12 by 28 m), place the eye 45 degrees off the Sun line toward the boresight for the sunward three-quarter view, along `s cross z` for the shield edge, on the anti-sun side for the optics view, behind the velocity vector for the orbital follow, and on a slow azimuth sweep for the body inspection; the director recomputes them every time the epoch, the focus craft, or the preset changes.

### 16.8 The Live Maneuver Branch

The Live Maneuver branch is a PhysX rigid body with the calibrated mass and principal inertia, spawned on the reference pose, in a zero-gravity local scene:

```
F = m * a,     delta_v = F * t / m                   a 20 N burn for 3 s on 6,161 kg gives 0.00974 m/s
tau = I * alpha,  tau = clip( K * ( w_target - w ), tau_max )    wheel couple as a rate controller
h_wheels = - integral of tau dt                       the momentum the wheels absorb
```

Measured live on the seat: the burn gave `0.00968 m/s` in a direction `0.10 degrees` from the Sun line (body +X), the roll reached `0.0205 deg/s` against a `0.02 deg/s` target with the wheel momentum bookkeeping at `17 N m s`, a force-free body coasted with zero drift, and a `500 N` request was refused by the `50 N` clamp. Loads are handed to the engine in the world frame after rotating the body-frame command by the live attitude, inside the physics-step callback, because the update tick and the solver run at different cadences and the engine's local frame is not the prim frame. History is a view-only replay of recorded states; there are no negative physics steps.

## 17. Validation Results

`flight_physics_validation` attempt `flight_physics_validation__20260916T150752Z__apmc5__4e0877`, 9 of 9 PASS; the first attempt failed three criteria and each miss was a finding recorded rather than a threshold change (PV-03 carried a wrong Earth-distance floor, PV-07 indexed the wrong window, PV-04 exposed the Roman grid limitation below).

- **PV-01 Gravity residual:** JWST median residual `3.68e-5` of the modelled acceleration, Roman `5.95e-6`; quiet residual `5.7 degrees` from anti-sunward and `0.77` of the cannonball SRP estimate; 31 dated maneuver-like epochs.
- **PV-02 Barycentre re-query:** 24 seeded epochs re-queried from the solar-system barycentre and differenced against the Sun reproduce the tables to `0.000 m` and `2.1e-10 m/s`.
- **PV-03 Mission scale:** JWST Earth distance `696,105` to `1,753,307 km`, loop period `152 days`; Roman `100 percent` of transfer steps outbound from `140,463` to `1,486,188 km`.
- **PV-04 Interpolant:** cubic Hermite against Horizons at mid-grid epochs, `0.6 m` for JWST and `5.9 m` for Roman from 2026-09-05; three Roman near-Earth epochs reach `103.9 m` and are reported, not scored.
- **PV-05 Attitude:** elongation inside both windows at every sample, sunward axis within `0.2 degrees` of the Sun, Earth within `31.2 degrees` of the Sun, calibration shading verdict PASS.
- **PV-06 Dual geometry:** 171 shared epochs from 2026-08-31 to 2026-10-12, separation `530,570` to `1,445,999 km`, sun-centred and earth-centred separations agree to `0.00005 m`.
- **PV-07 Live readback:** the composed stage on the seat matches the provider's state orientation, sun orientation, and sun angular diameter at three time codes to `0.00e+00 rad`, with the state at the floating origin.
- **PV-08 Physics scene:** exactly one active zero-gravity `/World/PhysicsScene`, registered with the simulation manager.
- **PV-09 Telemetry identity:** 168 checks of displayed columns against an independent recomputation from raw rows, maximum relative difference `3.3e-15`.

## 18. What Each Film Shows

Five films at 1920 by 1080, 30 frames per second, every frame captured with the mission clock and the timeline frozen and a receipt proving it, every overlay drawn from that receipt's telemetry row.

- **JWST Flight Replay (120 s, 3,600 frames):** the year 2026 in the heliocentric view, the loop about L2 advancing at 15.8 mission days per second, top and side views of the vertical excursion, a seek to the configured epoch, then the sunward, shield-edge, optics, reversed, and final close views with the telemetry block, the orbit inset, and the Sun, velocity, and Earth arrows.
- **Roman Flight Replay (120 s):** the transfer from `140,463 km` to `1,486,188 km` from Earth over 42 days, the same context and close-view structure, a transport chapter that pauses, steps, and rewinds.
- **JWST Flight Epoch and Roman Flight Epoch (90 s each):** the configured epoch held, the scale transition into the sunward view, the shield tour, the optical side, a 120 degree body inspection sweep, then the Live Maneuver chapter replayed from the recorded branch with its own numbers (physics time, accumulated delta-v, speed against the reference, body rates, wheel momentum, clamps), and the restored epoch and camera.
- **Dual Observatory (150 s, 4,500 frames):** both observatories on one grid in the heliocentric view and the Earth-L2 map with both paths, the JWST-Roman separation and relative speed in the block, each craft's sunward and optics views, and a fast-forward return to the map.

## 19. What Is Not Yet In Motion

- **Attitude is constructed.** The state carries the target-constrained frame of section 16.6, not recovered mission telemetry; slews, roll steering, and momentum dumps of the real missions are absent. The sidecars, the HUD, and the film footer say so.
- **Roman's early transfer is under-sampled.** The 6 h Horizons grid holds the 100 m interpolant target only from 2026-09-05; in the first days after launch the mid-grid error reaches 104 m and the finite-difference spikes there are grid effects, not burns (decision D-206). The replay and the display use knot states and are unaffected; predictive work needs a finer fetch.
- **No fill light.** There is one Sun and no Earthshine, zodiacal light, or thermal glow, so the anti-sun side renders dark; the optics shots are honest but show little structure.
- **The live branch models only what it applies.** Thrust is a point force at the centre of mass and the wheel couple is a torque with a clamp; there are no thruster locations, plume geometry, wheel speeds, saturation, or momentum dumping, and radiation pressure and gravity gradient torques do not act on the branch. Roll about the boresight keeps the pointing error at zero by construction; a pointing slew would leave the elongation window and is not scripted.
- **Physics time runs slower than wall time on the seat.** Path tracing at 1080p on a quarter of the card leaves the engine stepping every few frames, so a 3 s burn takes about 37 wall seconds; the state reports both clocks and the films replay recorded states instead.
- **The maneuver chapter of the films is a replay.** Frames pose the branch from its recorded history, so the second law acts only in the live session, not during capture.
- **Overview bodies are glyphs.** The Earth, Moon, Sun, and L2 marker are enlarged spheres lit by a display light; there are no planets in the heliocentric group, the Moon is only in the map group, and the L2 marker is the small-mass approximation.
- **Star dome azimuth is uncalibrated.** The dome carries the obliquity tilt; the rotation about the celestial pole still awaits the star-identification calibration named in the physics guide.
- **The HUD is not in the clean frames.** The `omni.ui` panel appears in the streamed application and the proof clips; the films carry the same rows through the compositor instead.
- **Two manual steps remain in the desktop path.** The streaming client needs its server and ports typed once (it remembers them), and the director extension loads from the development clone until request 21 merges and the publisher materializes `src/exts` at the group root.

## 20. Areas To Improve

- **Finer Roman arc.** Fetch the first two weeks after launch at a 1 h step and author a second time grid, so the interpolant meets 100 m everywhere and the early spikes vanish from the maneuver list.
- **Forces on the live branch.** Add the faceted radiation-pressure force from the calibration mesh (`dynamics.faceted_srp`) and the gravity-gradient torque, so the branch drifts the way the ephemeris says it should and the residual of section 16.4 becomes a live demonstration.
- **A wheel model with speeds.** Replace the torque clamp with wheel states (`dynamics.wheel_bus_step`), saturation, and a momentum-dump maneuver, and show wheel speeds on the HUD.
- **Thruster geometry.** Place the thrusters where the mass model puts them, apply forces at those points, and show the cross-coupled torque the controller cancels.
- **Recovered attitude.** When mission pointing timelines are available, replace the constructed frame with them and keep the constructed frame as a labelled fallback.
- **Fill light and exposure.** Add Earthshine and zodiacal contributions as measured, dim sources so the optics side shows structure without inventing light; calibrate the exposure presets against the scene-referred luminance the render stage already measures.
- **Planets and texture in the overview.** Draw the inner planets on their Horizons paths, texture the Earth and Moon, and light the glyphs from the real Sun direction.
- **Live HUD in the frames.** Render the telemetry rows into the captured frames on the seat so the clean frames and the stream agree without a compositor.
- **Capture through a Replicator writer.** Move from viewport capture to a render product and writer, keeping the same receipts, so the frame path matches the rest of the pipeline.
- **Publish the extension.** Merge request 21, let the publisher materialize `src/exts`, and point `OV_SEAT_spare_EXTRA_EXT_FOLDERS` at the group root; then load the director into the three member seats behind a knob.
- **Client connection.** Pre-fill the streaming client's stored server and ports from the launcher, or replace the manual step with the Kit livestream page, so a launcher opens straight into the stream.
- **Longer films at higher sampling.** The render budget was `0.27 to 0.39 s` per frame at 8 subframes; 32 subframes and a 60 fps master are within an evening on the same seat.

## 21. Evidence Index

- **Published assets:** `/data/shared/assets/digital_twin/flight_stages_v3/` (stages, sidecars, ephemeris parquet, acceptance) and `/data/shared/assets/digital_twin/flight_demos_v1/` (films with manifests, receipts, and acceptance; proof clips; overview stages and tables; pilot histories; validation record; README).
- **Validation attempt:** `${DT_PRIVATE_SCRATCH}/digital_twin/executions/flight_physics_validation__20260916T150752Z__apmc5__4e0877/` and the proof set `docs/notebooks/flight_physics_validation_full_4e0877/`.
- **Replay attempt:** `${DT_PRIVATE_SCRATCH}/digital_twin/executions/flight_epoch_replay__20260916T143620Z__apmc5__254abc/` and the proof set `docs/notebooks/flight_epoch_replay_full_254abc/`.
- **Seat evidence:** `${HOME}/seat/5035/kit.log`, `${HOME}/seat/5035/control_ledger.jsonl`, lifecycle reports under `${DT_PRIVATE_SCRATCH}/digital_twin/demo_diag/`, captures under `${DT_PRIVATE_SCRATCH}/captures/`.
- **Source:** `digital_twin` branch `apmc5/flight-demos` (request 21): `src/dtlib/{seatcontrol,demotelemetry,demoscene,demogeometry,demofilm}.py`, `src/exts/dt.demo.director/`, `tools/{seat_lifecycle_acceptance,build_demo_stages,make_demo_film}.py`, `tools/record_proof_clip.sh`, `notebooks/experiments/lighting_epochs/flight_physics_validation.py`, `docs/guides/flight_demos.md`.
- **Records:** `/data/groups/digital_twin/decisions.md` entries D-203 to D-207; agent log `/data/groups/digital_twin/agent_logs/2026-09-16T072540-0700__apmc5__cursor__seat-driven-flight-demos.md`.

## 22. The True-Scale Rebuild

Added the evening of 16 September 2026 after review of the overview films. The display-scaled overview map of section 15 was rejected, and rightly so: Earth and Moon glyphs many times their true size, the telescopes drawn as spheres, orbit tubes thousands of kilometres thick, and hard cuts between an overview stage and a separate close-up stage. Positions were physical, but the picture read as a diagram, not as the system it was meant to show. This section records what replaced it and what was verified live on the seat through the MCP connector.

### 22.1 One physical scene per demo

`dtlib.demoscene.build_truescale_stage` authors `truescale_jwst.usdc`, `truescale_roman.usdc`, and `truescale_dual.usdc` in the rotating Sun–Earth frame centred on Earth (+x anti-sun toward L2, +z along the Earth orbit normal, metres). Nothing in it is enlarged:

| Body | Representation | Source |
|---|---|---|
| Sun | sphere, R = 695,700 km, emissive, at the Horizons Earth–Sun distance on −x; the calibrated `DistantLight` (132,100 lux at 1 au, 1/r² per sample) points along the same direction | environment layer + Horizons |
| Earth | sphere, R = 6,371 km at the origin, diffuse | IAU 2015 nominal |
| Moon | sphere, R = 1,737.4 km on its ephemeris path | validation interface `moon_states` |
| JWST, Roman | the calibrated models referenced from the flight stages (`/World/Spacecraft/<name>/State/GeometryAlignment`), translated to the physical Earth-centred position and oriented with the flight-stage attitude re-expressed in the rotating frame, \(M_{rot} = A^{\mathsf T} M_{ecl}\) | flight_stages_v3 |
| Paths | the year of JWST's halo orbit, Roman's transfer, and the single lunation of the Moon centred on the current epoch (time-sampled points, constant topology) | ephemeris |
| Star dome | the equatorial star map, inertially fixed, so it turns once a year in this frame | environment layer |

Bodies smaller than a pixel carry emissive markers under `/World/Markers` that the director sizes to a fixed screen radius each frame and hides the moment the true body exceeds 4 px radius. The L2 marker is the small-mass approximation \(d = r(\mu/3)^{1/3}\) and is labelled as such.

### 22.2 Rendering a 20 m telescope 1.5 million kilometres from the origin

Single-precision GPU transforms quantise positions of order \(1.5\times10^{9}\) m to about 128 m, which would destroy the spacecraft geometry. The director therefore applies camera-relative rendering: every frame it sets a translate on `/World` equal to minus the focus craft's position. USD composes the transform stack in double precision, so the focus lands at the origin exactly and the camera works in small numbers; distant bodies keep their far positions with sub-pixel error. The pilot branch freezes the shift while its PhysX body is armed. Verified: the JWST model at 60 m renders without snapping, with the sunward axis within 0.24° of the composed sun direction.

### 22.3 What the renderer will and will not do with thin lines

Tested on the seat with captures read back and pixel-counted:

- RTX draws only the vertices of `linear` BasisCurves; a pinned cubic Catmull-Rom renders as a continuous line.
- RTX ignores `widths` with `constant` interpolation entirely and draws a hairline. Per-vertex widths are honoured, but only at the moment the prim is (re)created; later edits do not reach the renderer.
- Therefore each path is a bank of identical copies at log-spaced widths (2 km × 2ᵏ, 18 copies for the craft paths; 500 km × 2ᵏ, 10 copies for the Moon). The director shows the copy nearest a 1.5 px screen width for the current camera distance and re-syncs it by an active toggle three frames apart. Re-syncs are suppressed for four seconds after a stage opens: toggling curve prims while RTX was still loading a freshly opened stage segfaulted the seat (`librtx.scenedb`, job 5035, exit 139), which is how the warm-up rule came to exist.
- Paths are orbital-scale context. They are hidden inside 3,000 km of their owner and in every close view of the focus: float32 path points at 1.2 × 10⁹ m are jagged at the 100 m scale, and a 1 px line 1.5 million km away reads as an artifact.

### 22.4 Continuous camera flights

`jwst.director.set_preset(preset, duration_s)` in a true-scale scene starts a flight instead of a cut. The eye distance to the look target is interpolated in log space, so one motion carries from 3 × 10¹¹ m (Sun–Earth scale) to 60 m without a visible change of pace; the look target settles onto the spacecraft in the first third of a zoom-in and leaves it in the last third of a zoom-out; orientation is always a look-at with the up hint blended, so the frame never points at empty space mid-flight (the first implementation slerped the orientation independently and did exactly that). Every overview framing is computed from the scene geometry at the current epoch rather than read from an authored camera: `solar_overview` frames the Sun and Earth, the `orbit_*` presets frame Earth, the Moon's orbit and the halo about the Earth–L2 midpoint. The star dome intensity follows the camera distance from 300 (close) to 6,000 (wide) between 10⁵ and 10⁸ m; that is a declared presentation choice, since the star map has no radiometric scale.

### 22.5 What the rebuilt show does

The `truescale_*` rehearsal scripts run the demo as a single continuous piece: Sun–Earth scale, flight to the Earth–L2 system, time running at one and six mission days per second from the orbit-normal and edge-on angles, a twelve-second dive onto the spacecraft, the sunward, shield-edge and dark-side views with their exposures, an inspection orbit, and the pull-back. The five desktop launchers open the true-scale scenes and start these shows once the client is connected. The launcher itself now holds its terminal, logs to `~/.local/state/jwst-gui/`, shows every warm seat with its holder and every GPU or MIG pool with its free slices, and, as admin, will start a cold session with the director loaded on any typed GRES (`mig:<pool>:N`, `shard:<type>:N`, `gpu:<type>:1`) when the spare seat is busy. A first cold start on a GPU model the cache has never rendered on compiles shaders for about five minutes; the launcher says so while it waits.

### 22.6 Still open after the rebuild

- Films: the published `flight_demos_v1` films were rendered from the display-scaled stages and are superseded by the live true-scale show; re-rendering the five films through `make_demo_film.py` against the true-scale scenes is the next capture job.
- Earth and Moon surfaces are untextured diffuse spheres; a day-side texture and a terminator-aware exposure would improve the Earth disc seen from L2 (about 0.5° across, the same as the Moon from Earth).
- The Sun disc is a uniform emissive sphere; limb darkening and a bloom pass are presentation work.
- Attitude remains the constructed target-constrained frame of section 16.9, not recovered telemetry; the rebuild changes how it is displayed, not what it is.

