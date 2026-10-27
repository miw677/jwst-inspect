# Group 1 scene

Choose **JWST** for the JWST target, **Roman** for the Roman target, or **Solar** for JWST + solar system; the CLI, the R2P harness and the in-flight Kit panel also offer `jwst_eval`, JWST v3 under Group 1's evaluation lighting (the Dashboard launch form does not). All use the published Inspector. Choose before starting; both Live WebRTC and headless use that choice. Dashboard and CLI default to JWST. Simple keeps its own scene and satellite.

| File | What it does |
| --- | --- |
| `jwst_scene.usda` | Published JWST with the shared published Inspector and the original overview camera; no solar-system runtime. |
| `jwst_eval_scene.usda` | The R2P evaluation mode `jwst_eval`: published JWST v3 read in place through `@locked:jwst_v3@`, the `sunshield_backlit` lighting variant Group 1 names for JWST evaluation, the same Inspector reference and overview camera as `jwst_scene.usda`, and no Group 3 light. |
| `roman_scene.usda` | Published Roman v3 target, lighting, labels and zones, shared Inspector and independent overview camera; no Solar playback. |
| `solar_scene.usda` | Combines Group 1's JWST and safety zones, our satellite, cameras and space background. |
| `inspector.usda` | Shared published visual reference and consumer-owned body/collision/camera. Referenced by all four scene entries. |
| `inspector_profile.json` | Reviewed wet mass, COM, inertia, PortNavigation optics and specification hash. |
| `solar_system.usda` | Sun, Earth, Moon, Mercury, Venus, Mars and Jupiter, with space lighting. |

All modes reference the frozen Inspector through `@locked:inspector@`. The Group 3 loader resolves
these tokens in memory using `../asset_baseline.py`; open the scenes through the launcher, not as standalone
unresolved USD files. A token left after the snapshot names must be a published version pinned in
`../../published_assets.json`; the loader verifies that version (real version path, manifest and record sha256,
every root and `layers/` row, every recorded input) before it binds the token to the version path, and the
snapshot wrappers never read that file (`published_scene_assets` drops the snapshot tokens before it looks). `jwst_eval_scene.usda` is the only such wrapper today
([interface README](../README.md), "JWST evaluation mode"). `../group1_inspector.py` verifies the profile and authors our physical/camera/light
properties before PhysX starts. Published assets are never edited. JWST is not scaled.

The Solar overview starts near JWST. Use **JWST nearby** to return there, **Solar system** to frame all the supplied orbits, or the **Zoom** slider to move between scales. Distant bodies get readable markers and names; their actual sizes stay unchanged. Orbit lines and the grid appear beyond 100 km from JWST and are hidden from Group 2's RT/PT captures.

Background time starts at **September 19, 2026, 00:00 TDB**. One simulation second advances it by one second; each episode resets to that date. A short flight therefore shows only a small part of JWST's revolution. Solar v3 reference paths supply the available outer planets too; missing bodies are not invented.

The inspection environment keeps JWST in one place with a fixed orientation. The background moves around this local frame, so the large orbit appears in the overview without changing policy inputs, Hover points or flight scores. JWST does not spin. This is the default local-flight approximation. Optional Solar dynamics add target-relative external forces;
JWST/Roman keep their zero-orbit dynamics. The optional mode has not passed G3-05 qualification.

Solar uses overview exposure +1 and inspection exposure -1. A native camera-facing fill under `/World/FlightVisuals/OverviewLighting/Fill` lights the overview; capture hides it with the orbit guides. The shared Flight controls offer mounted-lamp and authored scene-fill brightness sliders. JWST retains its original environment lights and overview camera; the inspection camera is shared with Solar. `jwst_eval` has no authored scene fill, so the fill slider has nothing to scale there; the mounted lamps behave as in JWST. The star map is brightened for viewing without adding light to the spacecraft. Opening the USDA by itself shows its initial background; orbit playback and view controls are added by our runtime. JWST/Roman front, side and rear RT/PT rendering was checked on the workstation for this baseline.
The checks do not certify streaming latency or long-duration Solar dynamics.

The workstation must provide the complete snapshot named in `../../runtime_assets.json`. For JWST, Roman and Solar the star map, raw geometry and textures are inside that snapshot too. `jwst_eval` takes only the Inspector from the snapshot: it reads the v3 layers and their textures in place from `/data/shared/assets/digital_twin/jwst_inspect_scene/versions/v3/layers/`, and the raw JWST geometry (`/data/shared/raw/jwst_geometry/model_a/`) and star map (`/data/shared/raw/env_lighting/starmaps/`) that the version's publication record lists as inputs. Edit this folder's USDA files to change the composition; locked paths are resolved in memory. Flight control stays in `autonomous/`.

The active runtime snapshot is **`/data/groups/autonomous/runs/g3_runtime_20261003`**. It contains **429 files,
about 3.94 GB**: 161 Group 1 files, 265 Solar files and 3 Group 2 files. JWST v2, Roman v3,
Inspector v2 and all their runtime geometry, textures and star maps now resolve inside this snapshot.
Solar's referenced data and dynamics source are pinned there too; upstream release pointers are not followed.

`interface/runtime_assets.json` records deployment paths, source identities and actual copied-file hashes;
`interface/runtime_assets.py` resolves and checks them before use. `interface/group1/asset_lock.json`
remains the original vehicle/content baseline. Its hash and the Inspector physics contract are preserved
so relocation alone does not invalidate or relabel existing BC datasets/models. A missing or changed
snapshot file raises an error; there is no fallback to the latest shared file.

This freezes our cross-team runtime inputs, not Git branches, the public Isaac/Python environment,
drivers or platform services. The snapshot is a retained Group 3 consumer copy, not a new platform release.

The Inspector uses **162.098477 kg initial wet mass**, the matching COM/full inertia tensor, collision
box and PortNavigation camera. Source +Y maps to body -X; camera up maps to body +Z. The conservative
body collision box is **0.745 x 1.944 x 2.6595 m**, centred at body **(-0.0495, 0, 0) m**.
Our adapter disables nested bodies, colliders and joints before authoring one PhysX rigid body.

Group 3 owns the default ideal, independent world-axis limits: **8 N force and 6 N m torque**.
These are simulation control limits, not the tiny published cold-gas nozzle capabilities. Full-tensor
attitude dynamics remain active. New Approach / inspection / Abort defaults are **0.6 / 0.5 / 0.8 m/s**;
gain defaults are **0.35 / 0.8 / 1.5 / 0.8**. Safety limits stay **0.8 m/s and 10 deg/s**.
Braking is recomputed from the selected mass, force and speed:
`m*v^2/(2*F) + v*delay + 0.1`, giving **6.744 m at the 0.8 m/s limit** with **0.2 s** delay.
This is a conservative planning distance; instantaneous braking uses the actual flight state.
Dashboard, CLI, native Isaac and BC's teacher-search starting point consume the same defaults.
Inspector's Approach/Abort minimum is 0.1 m/s and Inspection minimum is 0.4 m/s; all use 0.1 m/s steps
up to the selected safety limit. Camera alignment permits 0.3–2.5 s⁻²; force/torque permit 3–12 N / 1.5–8 N·m.
New v8 configs reject explicit speeds above the selected ceiling; UI limit edits clamp dependent commands.
BC teacher search starts at 0.5 m/s but optimizes inspection along with the other controls; its minimum
Inspector inspection speed and safety ceiling are 0.4 m/s. Every sampled command fits the sampled ceiling.
Saved v7 settings retain their exact choices and old omitted-field defaults. Simple retains its original body,
controller defaults and finer speed grid. Existing models are never relabelled with the new cruise setting.

The four camera-facing lamps have a pinned **4000 K / 22-degree cone / 87,951.39 lm per lamp** baseline.
This owned simulation preset is four times the recorded source flux (21,987.85 lm), not a hardware claim.
The consumer enables `PhotometricAreaLightAPI`, which the source's numeric power attribute alone lacked.
Brightness controls scale that photometric power; zero switches off and Reset restores the baseline.
The environment owns one lighting adapter, shared by both control panels. After each physical state read,
it updates renderer-only lamp transforms from the actual body pose: Fabric does not reliably update the
USD parent transform. Local mounts are restored on close; headless runs skip this render work.
The fixed 16 mm camera, 2464 x 2056 sensor, 5 ms exposure, ISO 100 and f/8 are retained. Lighting changes
do not alter the force model or camera geometry. Renderer reference:
[NVIDIA physical lighting](https://docs.omniverse.nvidia.com/materials-and-rendering/latest/lighting.html#physical-lighting).

The 28-valve cold-gas model remains an explicit programmatic reference through
`inspector_mission(base, use_published_thrusters=True)`; only that mode uses valve allocation, delay,
minimum pulses and finite nitrogen. Flights, datasets and checkpoints record the asset baseline and
physical contract. Existing 144 kg models/teachers remain on disk but must be regenerated for this body;
they are not relabelled as compatible. The earlier native evidence in the workspace's
`outputs/asset_baseline_2026-10-02/RESULTS.md` used the prior **0.45 m/s** inspection default;
it does not establish qualification of the new 0.50 m/s setting. Qualification limits remain unchanged.


Solar consumes the snapshot's `solar/attempt/outputs/reference_paths.json` and its hash-verified NPZ,
copied from `solar_system_observatory/versions/v3`. The display adapter keeps our sphere visuals and adds the remaining outer planets;
it does not launch the observatory controller. The separate optional Solar dynamics adapter supplies external forces. Regional mesh extraction uses the
`jwst_regions` entry in `../../runtime_assets.json`, with the original baseline class mapping reconciled with JWST v2.
See the package README for the sampled-area denominator and visibility criteria.


Roman uses the `roman` and `roman_regions` entries of `../../runtime_assets.json`. `group1_survey.py` validates the Roman class contract separately:
primary/secondary mirrors populate `mirror_coverage_fraction`, and `solar_array_sunshield` populates
`sunshield_coverage_fraction`. All target triangles remain occluders. The common denominator is labelled
surface area; inaccessible or occluded surfaces are not silently excluded to improve coverage.
The composed target centre and zone radii are measured at load time. Inspector physical properties still
come from `inspector_profile.json`; target selection does not replace the spacecraft's mass or inertia.
Native control and lighting validation is recorded with the frozen-baseline evidence above.
