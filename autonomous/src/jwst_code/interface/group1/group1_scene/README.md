# Group 1 scene

Choose **JWST** for the original JWST scene with the published Inspector or **Solar** for JWST + solar system + the new satellite. Choose before starting; both Live WebRTC and headless use that choice. Solar is the default. Simple keeps its own scene and satellite.

| File | What it does |
| --- | --- |
| `jwst_scene.usda` | Published JWST with the shared published Inspector and the original overview camera; no solar-system runtime. |
| `group1_scene.usda` | Combines Group 1's JWST and safety zones, our satellite, cameras and space background. |
| `inspector.usda` | Shared published visual reference and consumer-owned body/collision/camera. Referenced by both scene entries. |
| `inspector_profile.json` | Reviewed wet mass, COM, inertia, PortNavigation optics and specification hash. |
| `solar_system.usda` | Sun, Earth, Moon, Mercury, Venus, Mars and Jupiter, with space lighting. |
| `solar_system_data.usdc` | Packaged Group 1 orbital positions, orbit lines, reference grid and markers, sampled by `group1_solar_system.py`. |

Both modes use `inspector.usda` to reference `/data/shared/assets/digital_twin/inspector_microsat/versions/v2/inspector_microsat_v2.usd` at `/World/VeritasH`. `../group1_inspector.py` verifies the sibling `inspector_spec.yaml` hash and authors physical properties, current visual bounds and camera calibration into the consumer stage before PhysX starts. It disables nested physical bodies/colliders/joints and retains one consumer rigid body. The old bundled USDZ is removed; its rollback copy is in the task before.zip. JWST is not scaled.

The Solar overview starts near JWST. Use **JWST nearby** to return there, **Solar system** to frame all the supplied orbits, or the **Zoom** slider to move between scales. Distant bodies get readable markers and names; their actual sizes stay unchanged. Orbit lines and the grid appear beyond 100 km from JWST and are hidden from Group 2's RT/PT captures.

Background time starts at **September 19, 2026, 00:00 TDB**. One simulation second advances it by one second; each episode resets to that date. A short flight therefore shows only a small part of JWST's revolution. The supplied data covers the Sun through Jupiter; it does not add missing outer planets.

The inspection environment keeps JWST in one place with a fixed orientation. The background moves around this local frame, so the large orbit appears in the overview without changing policy inputs, Hover points or flight scores. JWST does not spin. This is a local-flight approximation, without differential orbital gravity or orbit-correction burns.

Solar uses overview exposure +1 and inspection exposure -1. A native camera-facing fill under `/World/FlightVisuals/OverviewLighting/Fill` lights the overview; capture hides it with the orbit guides. Adjust native light/camera properties in Isaac; no custom brightness slider is added. JWST retains its original environment lights and overview camera; the inspection camera is shared with Solar. The star map is brightened for viewing without adding light to the spacecraft. Opening the USDA by itself shows its initial background; orbit playback and view controls are added by our runtime. Local USD and control-flow checks pass; actual brightness, video and viewport navigation still need a workstation rendering check.

The workstation must provide Group 1's JWST at `/data/shared/assets/jwst_inspect_scene_v1.usd` and the star map at `/data/shared/raw/env_lighting/starmaps/starmap_2020_16k.exr`. Edit this folder's USDA files to change the composition. Flight control stays in `autonomous/`.

The published Inspector integration pins deliverable **v2 / engineering v6**, with **144.127184 kg
initial wet mass**, its matching COM/full inertia tensor and the unchanged PortNavigation camera.
Source +Y maps to Group 3 body -X; camera up maps to body +Z. The asset and specification use the
immutable `/data/shared/assets/digital_twin/inspector_microsat/versions/v2/` directory.

The default uses **ideal independent world-axis force/torque limits**. Force scales from 0.5 N at
12 kg to **6.005299 N**; torque scales from 0.05 N m at 0.8 kg m2 to **2.978508 N m**, using the
largest principal inertia. These are experimental control limits, not published nozzle capabilities.
X/Y/Z have equal command authority and attitude remains camera-facing. Full-tensor attitude dynamics
are retained, so equal torque limits do not imply identical angular acceleration about every body axis.

Dashboard speed limit is **0.8 m/s** and angular limit **10 deg/s**. Original Scripted approach,
inspection and Abort requests are **0.6 / 0.5 / 0.8 m/s**; these are requests, not guaranteed actual
speeds. The four gain starting values remain **0.35 / 0.8 / 0.8 / 1.2**. Braking uses
`m*v^2/(2*F) + v*delay + 0.1`, with **0.2 s** planning delay and **7.94 m** at Dashboard defaults.
Changing searched force recalculates braking. Hover/arrival speed tolerance remains **0.1 m/s**.

The published 28-valve model remains an explicit programmatic reference via
`inspector_mission(base, use_published_thrusters=True)`. Only that mode uses 0.025 N valve ratings,
bounded allocation, valve delays, minimum pulses and finite nitrogen. Default flights do not activate
those constraints. Metadata, study identity and BC physics contracts distinguish the two modes.
Simple retains its original ideal model. Native flight qualification is still required.

