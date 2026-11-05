# Physical AI for Autonomous Spacecraft Inspection in NVIDIA Omniverse

Executive brief of the Physical AI Autonomous Microsatellite Inspector program: a reproducible simulation benchmark for the close-range autonomous inspection of high-value spacecraft, built on OpenUSD, Omniverse, Isaac Sim and RTX on a single workstation and evaluated on digital twins of the James Webb and Nancy Grace Roman space telescopes.

## Contents

- [Executive Summary](#executive-summary)
- [Photographic Validation Of The Digital Twins](#photographic-validation-of-the-digital-twins)
- [Scene Construction And Release](#scene-construction-and-release)
- [Inspector Vehicle And Payload](#inspector-vehicle-and-payload)
- [Thermal Detection Of Surface Damage](#thermal-detection-of-surface-damage)
- [Closed-Loop Inspection In The Live Observatory](#closed-loop-inspection-in-the-live-observatory)
- [Flight Dynamics, Thermal State And Damage Models](#flight-dynamics-thermal-state-and-damage-models)
- [Rasterized-To-Path-Traced Perception Gap](#rasterized-to-path-traced-perception-gap)
- [Scripted Baseline And Learned Policies](#scripted-baseline-and-learned-policies)
- [Platform Implementation And Measured Performance](#platform-implementation-and-measured-performance)
- [Applications And Roadmap](#applications-and-roadmap)

## Executive Summary

Close-range inspection precedes every servicing, assembly, life-extension and anomaly-response operation, and it is the phase in which a spacecraft is most exposed to its visitor. The program delivers a benchmark in which such an inspection is rehearsed, measured and repeated before it is flown: a labelled digital twin of the target with authored safety envelopes, a microsatellite inspector with a flight-representative sensor suite and cold-gas propulsion, a live closed-loop encounter at the target's true orbit, a fixed-seed synthetic dataset rendered in both RTX Real-Time and RTX path tracing, and a scripted baseline and learned policies scored against one safety gate. The same scene contract, inspector and benchmark serve both telescopes, and a further target enters through the same recipe.

![The Director during a live JWST inspection: the RTX viewport with the inspector inside its safety envelopes, beside the Sensor Wall streaming every inspector camera and thermal sensor](assets/hero_director.png)

- **Geometric fidelity:** placed by one fitted camera beside four integration photographs, the current twins' rendered outlines overlap the photographed outlines at an intersection over union of 0.87 to 0.94 for JWST and 0.79 for Roman.
- **Thermal damage detection:** at a 22 m range the thermal zoom confirms 5 of 9 sunshield perforations one to three millimetres across, against one for the wide thermal camera; both confirm all three membrane tears.
- **Renderer gap:** a segmentation model trained on rasterized images reaches 0.751 core-component mIoU on rasterized test views and 0.450 on path-traced views of the same scenes; trained on RTX Real-Time images it reaches 0.733 on the path-traced views.
- **Safety baseline:** on each of two targets the scripted inspector flew 80 gated surveys and 20 commanded aborts with no safety event, a surface coverage of at least 0.988 and a mean standoff error of 5 to 6 cm against limits above 1.2 m; a policy cloned from it flies all 48 validation scenarios within every limit.
- **Single-GPU throughput:** the synthetic-data factory produces paired real-time and path-traced frames 7.1 times faster with eight workers on the full card than with one, at 94 % GPU utilization.

## Photographic Validation Of The Digital Twins

Each comparison places one camera from an integration photograph. The lens comes from the photograph's EXIF record where it survives, or from a field of view fitted over a ladder of focal lengths where it does not, and the pose is fitted on the GPU to the photographed outline and to named keypoints. NASA's reference model and the current twin are then rendered from that camera, in the configuration the photograph shows, under the same white lights carried with the camera and at one exposure set on the twin, so each row compares the three at one scale, direction and angle without any colour adjustment to the photograph. The score is the intersection over union of the photographed and rendered outlines, counted only over pixels the photograph shows: ground equipment, personnel and the twin's own struts in front of the mirror are excluded rather than allowed to conceal a poor fit.

![JWST after its cryogenic test in Chamber A at Johnson Space Center: the photograph, NASA's reference model and the current twin from one fitted camera](assets/triptych_jwst_chamber_a_2017.png)

![The JWST primary mirror upright above the deployed sunshield: the photograph, NASA's reference model and the current twin](assets/triptych_jwst_upright_owner.png)

![JWST with its sunshield and booms deployed at Northrop Grumman: the photograph, NASA's reference model and the current twin](assets/triptych_jwst_northrop_owner.png)

![Roman seen from a gallery above, with its aperture cover and sun shield deployed: the photograph, NASA's reference model and the current twin](assets/triptych_roman_top_cover_owner.png)

- **Agreement:** the current twin's rendered outline overlaps the photographed outline at 0.90 for JWST in Chamber A, 0.87 for the upright mirror and 0.94 at Northrop Grumman, and at 0.79 for Roman seen from above.
- **What bounds the scores:** the view of Roman from above is limited by its photographed outline, which the hall's window grid and the lifts cut into ragged edges, rather than by the camera, whose fit reached 0.93.
- **Photographs not shown:** three Roman photographs do not constrain the camera and are withheld rather than shown misaligned: the deployed sun shield, for which the fit could not place the twin at the photograph's angle; Roman stowed at Goddard, where the folded sun shield and closed cover, which the twin cannot stow, leave too little of the outline to fix the scale; and Roman on its rotation fixture, whose outline neither brightness nor colour separates from the fixture.

## Scene Construction And Release

Each twin is rebuilt from NASA's source geometry into one scene contract: a component hierarchy with semantic labels, the safety regions the inspector must respect, measured materials, and reference frames that tie the scene to the real orbit. A twin is released only when every acceptance dimension passes: it loads, its hierarchy, labels, frames and five safety zones check out, every material resolves, its validation renders complete, and its manifest verifies. The current JWST release passes all nine dimensions with 1,600 meshes bound to 107 materials; it corrects its predecessor by binding the blankets of the mirror wings, the upper and lower frills and the centre wrap to black Kapton, so that the black covering surrounds the whole primary mirror as it does on the flight hardware.

The exploded views separate each released twin into its assemblies without editing it: they are session layers over the published stages, in which the optical elements spread across the top, the sunshield layers or the lower modules stack beneath, and equipment mounted on a module travels with it; structure outside the contract's component list, such as the JWST mirror backplane, stays at its assembled position. Each assembly is lowered until its surface clears every assembly above it, as recomposed and checked on the exploded stage: no two assemblies overlap, and the closest pair keeps 1.09 m on JWST, between the first two sunshield layers, and 0.70 m on Roman, between the solar array sun shield and the high gain antenna. The same layers drive the explode-and-assemble films.

![The current JWST twin separated into its assemblies: the primary mirror, the secondary support and the instrument module across the top around the mirror backplane, the five sunshield layers, and the spacecraft bus with its solar array, star trackers and antenna below](assets/explode_jwst.png)

![The current Roman twin separated into its assemblies: the optical elements across the top and the solar array sun shield, high gain antenna, instrument module, spacecraft bus and star tracker below](assets/explode_roman.png)

Every published release remains reproducible. The strips below render successive releases from one camera under one lighting, so the progression in geometry and material fidelity can be read directly.

![Successive JWST releases from one camera](assets/version_strip_jwst.png)

![Successive Roman releases from one camera](assets/version_strip_roman.png)

## Inspector Vehicle And Payload

The inspector is a microsatellite sized and budgeted as a servicer: two navigation cameras, a telephoto pair for detail, a wide-field thermal pair, a thermal zoom, gimballed floodlights and strobe heads synchronised to the telephoto exposure, and cold-gas valves that deliver force and torque from their true lever arms. Its mass, power and propellant budgets carry every payload it flies.

![The current inspector from the front, where the two telephoto and two thermal cameras look along +Y, and from the back, at one camera scale](assets/inspector_views.png)

- **Illumination by purpose:** the inspector selects its illumination from the sensor in use and the lighting of the tracked area. A telephoto view of an area in shadow fires the strobes, a navigation view of the target in shadow uses the floodlights aimed along the boresight, and a thermal sensor or a sunlit area receives no illumination. Across the two recorded inspections the strobes fired 50 times, 34 on JWST and 16 on Roman, each time for the telephoto on an area in shadow, and switched off each time the tracked area returned to sunlight; the floodlights were used once, for a navigation view of JWST in shadow.

The views below were path traced from inspector poses recorded in the publishing session. For each named area the pose is the one with the smallest boresight error among those in which the area falls inside the telephoto camera's tracking window, lit by the Sun from its recorded direction and by the inspector's strobes where they fired. Three areas that no recorded pose showed, the JWST thermal blanket and the Roman star tracker and wide field instrument, are omitted rather than represented by a view that misses them.

![Telephoto views of four JWST areas from inspector poses in the publishing session](assets/stills_jwst.png)

![Telephoto views of three Roman areas from inspector poses in the publishing session](assets/stills_roman.png)

## Thermal Detection Of Surface Damage

Damage that is invisible in the visible band can still alter a surface's temperature. The inspector was placed at a fixed 22 m range from every mapped damage site, each site was rendered healthy and damaged from an identical camera, and the fault pack's own rules decided whether the thermal change is confirmed.

![Sites each thermal lens confirms at 22 m, by damage family](assets/thermal_confirmation.png)

- **Resolution decides detection:** at 3.6 mm per pixel the thermal zoom confirms 5 of the 9 sunshield perforations, which are one to three millimetres across; the wide thermal camera, at 18.6 mm per pixel, confirms one. Both confirm all three tears. Neither detects the craters on the cryogenic mirror, which is why the inspector also carries visible cameras and illumination.

![The wide thermal camera beside the thermal zoom around three perforations only the zoom confirms, with a tear for scale](assets/thermal_windows.png)

The same thermal model runs live. In the recorded inspections the inspector slews its thermal zoom onto the tracked area, waits until the tracker holds it there, and only then records its snapshot: on JWST the zoom images the sunshield boom from 41 m with 278,855 of its 327,680 pixels on the telescope, and on Roman the high gain antenna from 34 m.

![Live thermal zoom snapshots from the recorded inspections, coloured over the temperatures in view](assets/thermal_live.png)

## Closed-Loop Inspection In The Live Observatory

The observatory runs each encounter live: the ephemeris places the telescope and the inspector, the inspector's controller flies the approach inside the safety envelopes and the survey around the target, and the Director shows the RTX viewport beside the Sensor Wall. Each demonstration film is one continuous recorded inspection of the whole Director window, from the handover and approach through the tracked survey, close passes on named areas and the thermal zoom to the complete survey orbit around the telescope. The JWST film plays the inspection at a constant 4.5 times real time with the motion of the picture evened out: each frame the renderer drew takes film time in proportion to how far the viewport moves against the motion around it, the frames between are interpolated along the viewport's optical flow while the panels beside it show the nearest rendered frame, and the sudden shifts of the view that recur through the recording play as short glides of the part of the picture that moved. The one switch of view stays a cut, and a frame drawn with the wrong overlays at that switch is left out. The Roman film is edited only by dropping near-static frames and playing the frames the renderer drew at 30 frames per second.

- **Tracking:** in the publishing session the tracker held the area inside the central half of the sensor's field in every one of 9,340 steady intervals on JWST and 7,847 on Roman, with a median offset from the boresight of 33 and 68 pixels; every interval in which the area left the field is explained by a slew, a maneuver or a hold against the Sun.
- **Safety:** the closest approach of the inspector to either telescope's surface in the session was 23.6 m, against a 5 m minimum and a 25 m survey clearance.
- **Films:** the JWST film plays 298.4 s at 30 frames per second over the 21.7-minute inspection, built from 9,695 of the 9,696 frames the renderer drew; against the previous edit, its largest jump between consecutive frames falls from 204 to 48 pixels, at the switch of view, and the frames that jump more than 20 pixels from 48 to 6. The Roman film plays 241.5 s from 7,245 of 7,677 rendered frames over 16.8 minutes. The Roman film starts 3 s into its recording, after a single-frame flash that follows the switch between targets, and one further single-frame overlay flicker was removed by the edit.

![Approach: the inspector closes on JWST inside the drawn keep-out and survey envelopes](assets/live_approach.png)

![A close pass on the JWST sunshield membrane](assets/live_area.png)

![The same inspection on Roman: a close pass on its solar array sun shield](assets/live_roman.png)

![Frame rate, Sensor Wall stages and GPU load across the recorded inspections](assets/performance.png)

![Distance of the tracked area from the boresight in every steady interval of the publishing session](assets/tracking_error.png)

## Flight Dynamics, Thermal State And Damage Models

- **Astrodynamics:** JWST follows its JPL Horizons trajectory in its halo orbit about the Sun-Earth L2 point, Roman follows its Horizons transfer state toward the same point, the planets and the Moon move on their ephemerides, and the inspector's relative motion is integrated in the target's frame with six-degree-of-freedom dynamics in microgravity. Every maneuver comes from on/off cold-gas valves with a minimum impulse, a command delay and a plume exclusion that keeps exhaust off the telescope, never from an assigned velocity or attitude.
- **Thermal state:** every surface triangle of the JWST twin carries a temperature from a radiative model of the sunshield; across its 492,930 triangles the state spans 44 K on the cold side to 392 K on the sun-facing layer, and this field is what the thermal sensors image.
- **Damage:** the fault pack places physically sized damage on the twin, each family built and gated from its own physics: micrometeoroid craters on mirror segments, sunshield perforations, membrane tears and thermal hot spots.

![Three damage families as the inspector's cameras observe them](assets/damage_families.png)

## Rasterized-To-Path-Traced Perception Gap

The benchmark measures how much a perception model trained on a fast renderer loses under physically based light transport. The synthetic-data factory renders every view twice, in RTX Real-Time and in RTX path tracing, with semantic labels, depth and camera metadata from the same seed.

![Core-component segmentation mIoU of a model trained on rasterized images and of one trained on RTX Real-Time images, each scored on the same held-out views in each renderer](assets/perception_transfer.png)

- **The gap:** the rasterized-trained model scores 0.751 on rasterized views and 0.450 on path-traced views. The model trained on RTX Real-Time scores 0.841 on its own renderer and retains 0.733 under path tracing.
- **The dataset:** 10,000 paired real-time and path-traced views with their labels, 47.9 GB, regenerated from fixed seeds.

![Paired frames per second of the synthetic-data factory against worker count and GPU share](assets/factory_throughput.png)

- **Throughput:** eight workers on the full card produce 0.883 paired frames per second at 94 % GPU utilization, 7.1 times the rate of one worker on a sixteenth of the card.

## Scripted Baseline And Learned Policies

No learned policy is credited before a scripted inspector has flown the real scene safely. The gate flies it repeatedly on the JWST twin and on a simple reference target, through the approach corridor, around the survey ring at the standoff distance and through commanded aborts.

![Surface coverage and standoff error of every scripted flight](assets/autonomy_gate.png)

- **Gate result:** per target, 80 surveys pass the gate and all 20 commanded aborts complete, with no keep-out, corridor, velocity, range or collision event across the 100 flights; every survey covers at least 0.988 of the surface, and the mean standoff error on the JWST twin is 5.1 cm against a 1.37 m limit.

![Validation scenarios each policy flew within every limit](assets/behaviour_cloning.png)

- **Imitation learning:** a policy cloned from the scripted teacher flew 46 of 48 validation scenarios within every limit; after DAgger, which adds the teacher's corrections on the states the student visits, it flies all 48.
- **Reinforcement learning:** a first PPO policy and a U-Net perception model are trained and packaged with their checkpoints, and the paired harness already flies a scripted inspection under the rasterizer and the path tracer from identical seeds and passes all nine of its validation checks. Measuring the learned policy's closed-loop renderer gap with that harness is the next milestone.

## Platform Implementation And Measured Performance

Each component below is named for a measurement taken on this workstation.

- **OpenUSD:** both twins are layered OpenUSD stages under one scene contract, released only with every acceptance dimension passing; the JWST twin binds 1,600 meshes to 107 materials. The exploded views are session layers over the published stages that never edit them.
- **RTX Real-Time and DLSS:** the Director's viewport renders at 2560 by 1440 in RTX's real-time path-tracing mode with DLSS Super Resolution in Performance mode and frame generation off, as the session's render receipt records. Over the two recorded inspections the session drew a median 8.1 frames per second with the GPU at a median 19 % utilization and 122 W, so the renderer does not set the live frame rate.
- **Warp:** the thermal sensors are Warp kernels that trace the thermal zoom's 327,680 rays against the 492,930-triangle JWST thermal state each live frame and run the radiometric sensor chain of lens blur, bolometer lag and noise.
- **Replicator:** the Sensor Wall's navigation and telephoto pairs are four Replicator render products with colour annotators, read every frame beside the thermal sensors; the whole wall took a median 16.7 ms a frame, 11.6 ms for the four cameras and 4.3 ms for the thermal sensors.
- **Isaac Sim and Kit:** the observatory is a Kit application in the Isaac Sim container: the Director, the Sensor Wall, the safety envelopes and the inspector's controller run in one session, which every release proves through its own controls.
- **Slurm on RTX PRO 6000:** every render, fit and session ran in a scheduler grant on the workstation's GPU with its ECC counters read at start and end; none recorded an uncorrected memory error.
- **RTX path tracing:** the exploded films are path traced at 3240 by 3240 pixels with 64 samples per pixel, one process per telescope sharing the card with the other brief renders; a steady JWST frame took 6.7 s and a Roman frame 4.6 s.

## Applications And Roadmap

- **Mission rehearsal:** a team can fly an inspection of its own spacecraft before launch or before a servicing mission, observe what each sensor would record, locate where the plan fails under physically based light, and train and test autonomy against a benchmark rather than a demonstration.
- **Platform reference:** an end-to-end Physical AI reference on Omniverse, OpenUSD, Isaac Sim and RTX for in-space servicing, assembly and manufacturing and for space situational awareness, where a failed approach costs a spacecraft and where simulation fidelity, not compute price, determines adoption.
- **Adoption path:** bring the spacecraft as OpenUSD with its materials; run the twin recipe and its acceptance gates; fly the scripted baseline and its safety gates; regenerate the paired dataset; train and score the learned policies in both renderers.
- **Through December 2026:** the learned policy's closed-loop renderer gap with confidence intervals, a failure-mode taxonomy, the public data and asset manifest, the paper and the research video.
