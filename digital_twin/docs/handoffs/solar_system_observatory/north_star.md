# Observatory North Star

We build a native, responsive, true-scale physical simulation for the Digital Twin group, with realistic celestial bodies, reconstructed JWST and Roman targets, an astronomically aligned sky, reliable controls, and reproducible evidence. We keep the original request below so an implementation detail cannot quietly replace the requested outcome. The [consolidated protocol](../../../research/studies/reuse_reproduction/protocols/native_observatory_v1.md) assigns stable requirement identifiers and tracks acceptance; the [README](../../guides/solar_system_observatory.md) identifies current work and results. The [complete handoff](handoff.md) is the successor entry point and separates implemented, loaded, component-tested, native-tested, accepted and published scope.

## Contents

- [Original Request](#original-request)
- [Later Clarifications](#later-clarifications)
- [Final Closeout Steering](#final-closeout-steering)
- [Current Defaults](#current-defaults)
- [Project Context](#project-context)
- [Session Grounding](#session-grounding)

## Original Request

The following quotation preserves the initial project request, including its wording and spelling. Markdown transport escapes and trailing encoded spaces are normalized for readability. It is a project-request record, not a dump of the conversation or private authentication material.

> I need you to get access to the isaac sim 6.1.0 / omniverse via connector / MCP so you can build, control and run things directly on the isaac sim environment in realtime. I'm using the launcher attached to launch the app and start the demop in [the demo folder, now sealed at /data/groups/digital_twin/records/runs/reuse_reproduction/snapshots_20260927/solar_v6_demo_stages/directory/]truescale_dual.usdc
>
> This demo has the entire solar system showcasing the earth, moon, JWST and Roman telescope's orbits around the sun in true scale using real physics and real astrodynamics, astrophysics and orbital mechanics.
>
> I want you to create a new scene under the correct folder / directory for this group as this is a group project under /data/groups/digital_twin and fix a bunch of issues with this demo
>
> I need an integration of the orbits in all views, when I'm seeing the earth / moon and satellites orbit, I also need to see their orbits around the sun. Right now, all the sun orbits are gone.
>
> I also need the roman telescope to show the complete path that's expected for it to have so you can see where it is right now and where it's going to orbit once it reaches its destination.
>
> We have built a demo director with in the tool with a bunch of buttons that do not work.
>
> Most of the buttons are not working correctly. Especially the focus ones, they don't really move. You need to properly build error reporting to all these buttons so you can get feedback when you click on them, everything needs to log information on the omniverse / isaac sim console so you can see what's happening and you can get button activity. Every button needs to show activity and properly report errors and warnings.
>
> I want to the simulation to show the view of the entire solar system showing where earth, moon, and telescopes sit in the universe showing the sun in the middle and not only the telescopes' own orbits around earth but also around the sun in a 365 period, showing the right position of all objects in space at any given day, including launch to orbit. Sun's orbit is yellow, earth's orbit blue, moon's orbit gray, JWST's orbit pink, Roman's orbit red. When I zoom in the telescopes, I can't see a giant orbit marker, the orbit marker needs to stay thin and not enlarge as if it had a real depth / dimension. Theses orbits cannot impact the telescopes and cannot omit / trasmit light so the telescope don't reflect their orbit colors. The orbit path cannot flicker, and they cannot ommit light as they are reflecting on the objects. They need to be representative only, and not affect the scene as they are not real!
>
> I need the physics inspector to be used (if applicable) with information of it being displayed or logged as well as output from the semantics scheme editor and synthetic data recorder, physics debugger, when applicable. I need you to use and make sure the script editor is populating and displaying information, if applicable. I basically need to collect as much data as I can and utilize as many features as possible to learn, test and expand on these things.
>
> It's really important that this demo is performant, grounded on data, and following all the applicable laws of physics, astrodynamics, astrophysics, gravity, lighting, obrital mechanics, etc.
>
> I need the launcher to keep the terminal window open showing the live isaac sim logs so I can track everything and check for errors. The launcher needs to give me the option to choose which GPU and how much of the GPU to use, if not all. I don't need to schedule / allocate slices as I'm the admin and I'd prefer to run this outside of slurm.
>
> Rules:
>
> Not an animation, this needs to be a real physical AI simulation.
> This needs to be performant and educative.
>
> It needs to be performant and optimized for the GPU available
> blindly try to figure it out.
>
> With all that said, come up with your plan to create a new launcher and a new directory in the right path. You can copy all the existing files so you don't have to start from scratch, but do not work in the current directory. I need this end to end process to work, from launching the omniverse directly (not via WebRTC), to choosing the GPU, to logging and tracking progress and performance, to run a smooth demo with all the buttons from the demo director working with all the multiple views, angles, with zoom in / out at any view / position, being able move toaround the screen and see the real path of these telescopes and their position in our solar system with the right scale. The demo needs to transition smoothly from solar system to earth to moon, to JWST to Roman, all of that with the ability to see their place in their orbits in their own context / view and the solar position / context / view, at any given day of the year going from day 0 to day 365.
>
> Make sure you can connect and read from Isaac Sim directly so you can actually build things for it with realtime connectivity and feedback from the tool with UI view / access.
>
> This demo is part of a larger project from the Digital Twin group on a Physical AI project in partnership with NVIDIA and Harvard. So this needs to be done in an academic way with a high-bar with correct physics and impressive graphics.

## Later Clarifications

These changes are ordered by their appearance in the conversation. They supplement the original request unless a supersession is stated explicitly.

1. **Realistic bodies:** Replace placeholder Sun, Earth, and Moon objects. Make every object zoomable and include approaches and departures that establish its position, orbit, and references to the other objects.
2. **Astronomical background:** Keep stars and galaxies correctly placed as the observer moves. This became the accepted catalog-backed sky plan, with geometric free navigation, apparent sensor directions, registered extended objects, physical exposure, and labeled educational enhancement.
3. **Accepted complete scope:** Implement one viewport, active dynamics with labeled reference replay, calendar and launch history, measured Earth/Moon flyovers, solar close-ups, all planets, mission prediction, constant-pixel annotations, comprehensive controls, synchronized scientific recording, performance measurements, and clean reproduction. The protocol retains every unfinished item.
4. **Water data:** The temporary instruction to skip Earthdata access was superseded by the explicit request to use the water data. NASA access and source preparation now have retained evidence; native wind-dependent ocean reflection remains an acceptance item. Private credentials are not part of this document, source control, or shared logs.
5. **Unobtrusive native operation, full-display film:** For interactive work, do not open Isaac fullscreen and do not repeatedly open and close it; use a normal window, do not raise it automatically, and work through the identified live connector. For the demonstration film the owner reversed the capture policy on 2026-09-19 (D-243): a film session starts with the native window maximized to the measured display (`OBS_WINDOW_MAXIMIZED=1`, still never fullscreen), the recorder captures the whole display with the Console docked and readable, the Content tab hidden, the Director fully displayed and the FPS readout visible, and any Console error fails the take. The earlier window-only recording rule protected a presentation receipt, not the demo.
6. **Reconstructed targets:** Use the existing high-fidelity JWST and Roman scenes produced by the project from raw data. Reuse versioned published assets and preserve their materials, semantics, physical dimensions, source discrepancies, and integration contracts.
7. **Cross-group foundation:** Group 3 will use this demo as a starting point. Make world specification, target adapters, state-provider ownership, scientific outputs, and consumer examples reusable through published interfaces; do not depend on unfinished Group 3 training or policy work.
8. **No lost scope:** Merge all remaining steps of the earlier plans into one implementation plan rather than replacing difficult unfinished work with a smaller plan.
9. **Documentation:** Maintain agent logs, decisions, changes, and results continuously. Keep this original request linked to working context. Consolidate the workflow rather than accumulating unexplained scripts.
10. **Launcher repair first:** The reported six-allocation launch failed before Isaac started because the launcher required a performance verdict that no complete workflow produced. Repair first-run operation and its evidence lifecycle before adding demo features. Retain the failure and test the reported case; a fabricated approval file is not a repair.

11. **Error-first debugging:** Monitor the native Isaac console through the session-bound connector. Fix actual startup, action and runtime errors before performance work; reproduce each affected action in the connected native application and retain the before/after evidence.

12. **Authoring access:** apmc5 clarified that the training-job sizing gate does not apply to this interactive authoring work. Start and retain the native session without mandatory performance profiling; measure performance separately after errors are repaired.

13. **VERITAS mission:** The central demonstration is now solar-system overview, Earth launch, VERITAS H departure, JWST rendezvous and inspection, Roman rendezvous and inspection, return, and capture into Earth orbit. Follow the inspector, show its controlled inspection paths, acquire onboard images, and display measurements and processing. Preserve every existing OBS requirement and the educational planetary, terrain, sky, and launch-history chapters.
14. **Supplied inspector:** Use `/data/groups/digital_twin/records/runs/reuse_reproduction/native_observatory_v1__20260918T014101Z__apmc5__c3fe99/attempt/inputs/veritas/vendor/VERITAS_H_Full_Scene.usdz` as the inspector visual asset. Preserve the supplied geometry and materials; its own metadata identifies inferred exterior dimensions. Develop a sourced engineering design for mass, inertia, propulsion, resources, sensors, and safety rather than treating studio animation as physical validation.
15. **Settled mission choices:** Return to a captured Earth orbit, without atmospheric landing. Select a physically feasible mission interval rather than forcing the round trip into one calendar year. Provide aligned JWST/Roman sky visualizations and calibrated VERITAS inspection imagery, without claiming complete science-instrument detector simulation.
16. **Transport and context:** Native Isaac Play, Director, MCP, tour, and recorder must share one transport coordinator. Start paused in solar overview with manual playback at one physical second per wall second. Preserve slow control, visible UTC/TDB and calendar, complete planetary paths independent of calendar-year clipping, local L2 context, and coherent snapshots without clock runaway.
17. **Visible data integration:** Bind the retained NASA ocean reflectance and wind data to Earth materials, with explicit observation dates; render an opaque physical Sun and astronomically aligned stars and galaxies with physical exposure. Prepared files alone do not establish a working visual feature.
18. **Final recording:** Deliver an MP4 of the actual native Isaac application showing the complete mission, Director, compact telemetry, onboard photographs, telescope viewing directions, and live console. Preserve its source capture and sidecar; distinguish cuts, acceleration, and reference playback from active simulation.
19. **Pragmatic order:** Verify one persistent MCP session, repair transport/navigation, demonstrate a real VERITAS encounter, solve and run the whole mission, complete the retained observatory features, and then perform full acceptance, optimization, recording, and reviewed delivery. Judge progress by native results instead of an expanding collection of scripts or unrelated warning investigations.

## Final Closeout Steering

We retain both accepted plans: the physical observatory/astronomical-sky plan and the later VERITAS mission plan. The [handoff scope record](handoff.md#accepted-plans--final-steering) links the exact archived [astronomical-sky plan](/data/groups/digital_twin/records/runs/reuse_reproduction/native_observatory_v1__20260918T014101Z__apmc5__c3fe99/attempt/outputs/handoff/d6e2cfc9f0c34285a1dd2ffe833bf9eb/documentation/requests/accepted_astronomical_sky_plan.md), [VERITAS mission message](/data/groups/digital_twin/records/runs/reuse_reproduction/native_observatory_v1__20260918T014101Z__apmc5__c3fe99/attempt/outputs/handoff/d6e2cfc9f0c34285a1dd2ffe833bf9eb/documentation/requests/accepted_veritas_plan_message.md), and [final closeout plan](/data/groups/digital_twin/records/runs/reuse_reproduction/native_observatory_v1__20260918T014101Z__apmc5__c3fe99/attempt/outputs/handoff/d6e2cfc9f0c34285a1dd2ffe833bf9eb/documentation/requests/accepted_closeout_plan.md), with [conversation source offsets and hashes](/data/groups/digital_twin/records/runs/reuse_reproduction/native_observatory_v1__20260918T014101Z__apmc5__c3fe99/attempt/outputs/handoff/d6e2cfc9f0c34285a1dd2ffe833bf9eb/documentation/requests/conversation_manifest.json). The [complete request history](/data/groups/digital_twin/records/runs/reuse_reproduction/native_observatory_v1__20260918T014101Z__apmc5__c3fe99/attempt/outputs/handoff/d6e2cfc9f0c34285a1dd2ffe833bf9eb/documentation/requests/request_history.md) preserves original wording and later steering; its [manifest](/data/groups/digital_twin/records/runs/reuse_reproduction/native_observatory_v1__20260918T014101Z__apmc5__c3fe99/attempt/outputs/handoff/d6e2cfc9f0c34285a1dd2ffe833bf9eb/documentation/requests/request_history_manifest.json) records the authentication-message omission without copying credentials. The supplied [mission-plan attachment](/data/groups/digital_twin/records/runs/reuse_reproduction/native_observatory_v1__20260918T014101Z__apmc5__c3fe99/attempt/outputs/handoff/d6e2cfc9f0c34285a1dd2ffe833bf9eb/documentation/requests/accepted_veritas_mission_plan.md) preserves the full later plan; its [byte-identical private retained copy](/data/groups/digital_twin/records/runs/reuse_reproduction/native_observatory_v1__20260918T014101Z__apmc5__c3fe99/attempt/outputs/handoff/d6e2cfc9f0c34285a1dd2ffe833bf9eb/documentation/requests/accepted_veritas_mission_plan.md) and source hash accompany the handoff. Neither is superseded by the bounded closeout.

The final presentation request supersedes the original historical orbit colors with VERITAS `#A51C30`, JWST `#76B900`, Roman `#FFFFFF`, Sun `#FFD166`, Mercury `#9A9A9A`, Venus `#D6B98C`, Earth `#3D8BFF`, Moon `#B8BCC2`, Mars `#C65A3A`, Jupiter `#B98768`, Saturn `#C9B77D`, Uranus `#79D4D8`, and Neptune `#496DDF`. Preserve the original quotation above; new presentation policy belongs outside force configuration. Keep a Main Focus VERITAS H control visible, targeting VERITAS/body, disabled with a useful prerequisite before accepted initialization. It must not create a vehicle, reset time, or change physics.

Use Title Case visible buttons while preserving acronyms and stable action identifiers, category colors, and universal help plus current blocking reasons. Leave the current native application open and unmoved; do not maximize, raise or restart it for presentation. Pause the follow-up automation and retain its receipt. The requested startup solar-system camera fit is still unimplemented, and the visible Sun requires native appearance evidence. A UI/source change does not close either gate.

The final output is a complete handoff with file and control inventories, source/load distinctions, all OBS-00 through OBS-21 outcomes, failed and cancelled experiments, source-linked evidence, every remaining mission/visual requirement, and precise next steps. It must not contain authentication material. The full mission, scientific acceptance, final film, executed reproduction notebook and reviewed group publication remain required.

## Current Defaults

- **Launch:** Native Isaac Sim through the new desktop entry, with a retained live-log terminal, one viewport, and a normal window. No automatic fullscreen, maximization, raising, or repeated relaunching.
- **Allocation:** The later accepted plan retains Slurm, full eligible GPU selection by default, and explicit smaller allocations. This supersedes the initial preference for an unscheduled run. Allocation counts describe access and memory reservation, not a guaranteed share of rendering throughput.
- **Workspace:** Develop in the personal clone and execute in private scratch; publish reviewed source through GitTemu. This implements the requested group destination without editing the shared materialized source in place.
- **Science:** Active spacecraft dynamics, explicit solver ownership, true physical dimensions, physical exposure, and visible provenance and uncertainty. Reference replay, prediction, reconstruction, observation dates, and educational enhancements remain distinguishable.
- **Delivery:** A usable launcher and a visually convincing sequence do not establish scientific acceptance. Component validation, native end-to-end operation, mission validation, performance acceptance, and reviewed publication are separate outcomes.

## Project Context

We serve Group 1 Digital Twin task cards **G1-04**, **G1-21**, **G1-22**, **G1-25**, **G1-27**, and **G1-29**, with provenance and release custody under **G1-28**. The canonical [project alignment](/data/shared/docs/project_alignment.md) defines task ownership, applicable interfaces, acceptance, and delivery dates. The supplied [all-groups plan](/data/groups/digital_twin/plans/future/all_groups_project_plan.md) supplies broader context; it does not turn every attached instruction into a direct request or silently expand this study into policy training.

The reconstructed assets are [JWST v1.1](/data/shared/assets/jwst_inspect_scene_v1_1/jwst_inspect_scene_v1_1.usda) and [Roman v0.2](/data/shared/assets/digital_twin/roman_inspect_scene_v0_2/roman_inspect_scene_v0_2.usda). Preserve their release manifests and dependency graph rather than assuming a file with a newer-looking name is an accepted replacement. Group 1 publishes world and asset contracts; Group 2 owns its measurement pipeline; Group 3 owns its autonomous dynamics/controller integration and evaluation.

## Session Grounding

- **Before work:** Read the deployed agent standard, this brief, the current README, the consolidated protocol, and the latest relevant agent log. Repeat after context compaction and before changing the active requirement.
- **Execution context:** Resolve `JWST_STUDY_ID=solar_system_observatory`, `JWST_EXPERIMENT_ID=native_observatory_v1`, and `JWST_ATTEMPT_ID` from the actual allocated attempt, then run `jwst-agent-context --require-mutable` in the personal checkout. Do not write a known study or attempt as `none` in the log.
- **During work:** Tie each change to a requirement identifier. Keep the session log current with precise paths, actual commands, observed results, failed checks, and next steps. Add scope, source, model, access, and operating-point decisions to the study decision history.
- **Before completion:** Update the requirement status and evidence links, preserve failed artifacts, and close the session through `jwst-agent-log`. Do not edit a closed indexed log; use a new corrective entry. Read-only question-and-answer work follows the standard's no-log exception.
- **Handoff:** Carry the brief, protocol, README, active requirement, actual attempt, current session identity if any, and latest log into the handoff. A memory summary alone is not the project record.
