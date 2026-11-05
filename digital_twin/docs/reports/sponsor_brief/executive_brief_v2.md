# Autonomous Spacecraft Inspection In Simulation

An executive brief for NVIDIA from the Physical AI Autonomous Microsat Satellite Inspector team: a reproducible, benchmarkable blueprint for rehearsing the autonomous inspection of high-value spacecraft, built on Omniverse, OpenUSD, Isaac Sim and RTX on one workstation, and demonstrated on the James Webb and Nancy Grace Roman space telescopes.

## Contents

- [Executive Summary](#executive-summary)
- [Why This Matters](#why-this-matters)
- [The Digital Twins Against Reality](#the-digital-twins-against-reality)
- [How The Twins Are Built](#how-the-twins-are-built)
- [The Inspector](#the-inspector)
- [Seeing Damage In The Thermal Band](#seeing-damage-in-the-thermal-band)
- [Flying The Inspection Live](#flying-the-inspection-live)
- [Physics And Realism](#physics-and-realism)
- [Data And Perception Benchmark](#data-and-perception-benchmark)
- [Autonomous Inspection](#autonomous-inspection)
- [NVIDIA Technology At Work](#nvidia-technology-at-work)
- [Business Case And Roadmap](#business-case-and-roadmap)

## Executive Summary

We built a Physical AI project for spacecraft autonomous inspection simulation that is not tied to one telescope: the same scene contract, inspector, sensors, safety logic and benchmark run on the James Webb Space Telescope and on the Nancy Grace Roman Space Telescope, and a third target enters by the same recipe. A microsatellite inspector flies six-degree-of-freedom encounters around each telescope at its real orbit, tracks the area it is asked to inspect, switches its own lights for the shadowed side, sees damage in visible and thermal bands, and stays inside drawn safety shells, all live in Omniverse on one RTX PRO 6000 card.

![The live Director during a JWST inspection: the RTX viewport with the inspector inside its safety shells, and the Sensor Wall with every inspector camera and thermal sensor streaming](assets/hero_director.png)

- **Twins that match photographs:** from a camera fitted to NASA's photograph of Webb leaving its cryogenic test chamber, our twin's rendered outline overlaps the photographed mirror at 0.913, and a second, oblique photograph at 0.728.
- **Damage the sensors can find:** our thermal zoom confirms 5 of 9 millimetre-scale sunshield perforations at 22 m that the wide thermal camera misses all but one of, and every sunshield tear in both.
- **A measured renderer gap:** a segmentation model trained on fast rasterized images scores 0.751 mIoU on rasterized test views and falls to 0.450 on path-traced views of the same scenes; trained on RTX Real-Time images it holds 0.733 on path-traced views.
- **A credible autonomy baseline:** on each of two targets the scripted inspector flew 80 gated surveys and 20 commanded aborts with zero safety events, surface coverage of at least 0.988 and a mean standoff error of 5 to 6 cm against limits above 1.2 m, and every abort completed; a behaviour-cloned policy then flew all 48 validation scenarios within every limit.
- **Throughput on one card:** the synthetic-data factory produces paired real-time and path-traced frames 7.1 times faster with eight workers on the full card than with one, at 94 % GPU utilization.

## Why This Matters

Servicing, assembly, life extension and anomaly response all start with an inspection, and every inspection of a high-value spacecraft is a close approach to something that cannot be replaced. Mission teams at NASA, Blue Origin, SpaceX and the servicing companies rehearse those approaches before they fly them, and the hard cases are exactly where cheap simulation fails: gold mirrors and multilayer insulation that glare and saturate, deep shadows next to full sunlight, millimetre damage on a twenty-metre structure, thermal signatures that only show at the right range, and an orbit that keeps moving the lighting.

- **The gap we fill:** inspection autonomy is usually shown as a polished flythrough. Nobody publishes how much a policy trained in a fast renderer loses when the light becomes physically correct, so the dominant failure goes unmeasured. We measure it, with identical seeds, in both renderers.
- **The blueprint:** a mission team brings its spacecraft as OpenUSD, and the same pipeline gives it a labelled twin with safety zones, a live inspection rehearsal, a fixed-seed synthetic dataset, a scripted baseline with safety gates, a learned policy and a renderer-gap benchmark, all reproducible from a clean clone.
- **What it covers:** astrodynamics at the Sun-Earth L2 point, microgravity six-degree-of-freedom flight on cold-gas thrusters, the thermal state of every surface, and damage from micrometeoroid craters and collisions, sunshield tears, film perforations and overheating.

## The Digital Twins Against Reality

A twin is only useful if it looks like the spacecraft. We fit a camera to NASA photographs from the lens data and the silhouette of the photographed hardware, light the scene like the clean room, and render NASA's own reference model and our twin from that camera in the configuration the photograph shows.

The score is the overlap of the photographed outline and the twin's rendered outline from the fitted camera, counted only over pixels the photograph actually shows: the twin's own struts and baffle in front of the mirror and the ground equipment around it are left out of the count rather than allowed to hide a poor fit.

![Webb out of its cryogenic test in Chamber A: the photograph, NASA's reference model and our twin from the fitted camera](assets/triptych_jwst_chamber_a.png)

![The mirror wings unfolded in the clean room: the photograph, NASA's reference model and our twin](assets/triptych_jwst_wings.png)

![Roman stowed for launch at Kennedy Space Center: the photograph and our twin in its stowed configuration](assets/triptych_roman_stowed.png)

- **Chamber A:** the twin's rendered outline overlaps the photographed mirror at 0.913, with the secondary mirror keypoint within a hundredth of a pixel.
- **Mirror wings:** 0.728; the lower segments in the photograph sit behind the ground fixture's blanketed frame, hardware the twin does not carry.
- **Roman stowed:** 0.552 against a photograph of the observatory folded for launch. The twin models Roman deployed: we leave the folded sun shield and antenna out and turn the aperture cover shut about its hinge, and because the twin's cover is a deployed hood rather than a flat lid, the shut cover sits lower in the barrel than the real one. A stowed articulation of the Roman twin is the next step for this comparison.

## How The Twins Are Built

Each twin is rebuilt from NASA's source geometry into one scene contract: a component hierarchy with semantic labels, the safety regions the inspector must respect, measured materials, and reference frames that tie the scene to the real orbit. A twin is released only when every acceptance dimension is green: it loads, its hierarchy, labels, frames and five safety zones check out, every material resolves, its renders complete, and its manifest verifies.

![The JWST twin exploded in contract order: the optics blown out above, the five sunshield layers, the bus, the solar array, the antenna and the star trackers stacked below, path traced at 4K under camera lights](assets/explode_jwst.png)

![The Roman twin exploded the same way: aperture cover, optical barrel, support truss and mirrors above, the solar array sun shield, high gain antenna, instrument module, star tracker and bus below](assets/explode_roman.png)

The exploded views spread each twin's hierarchy as a layer over the published scene, so the scene itself never changes, and a placement check proves that no two components overlap: the closest JWST sunshield layers clear each other by 1.07 m and the closest Roman parts by 0.70 m. The same layer animates as a frame-locked explode-and-assemble film for each telescope.

- **JWST:** 1,600 meshes bound to 107 physically based materials: the gold beryllium mirror segments, the five-layer sunshield, multilayer insulation, foil and truss.
- **Roman:** 49 meshes bound to 38 materials, with its own aperture cover, solar array sun shield and high-gain antenna, built and gated by the same recipe.

Each twin was refined release by release, and every published version stays reproducible; the strips below show each release from one camera under the same light, so the gain in geometry and material fidelity is visible at a glance.

![Every published JWST twin from one camera](assets/version_strip_jwst.png)

![Every published Roman twin from one camera](assets/version_strip_roman.png)

## The Inspector

The inspector is a microsatellite sized and budgeted like a real servicer: navigation cameras, a telephoto pair for detail, a wide thermal pair, a thermal zoom, floodlights on gimbals and strobe heads synchronised to the telephoto exposure, and cold-gas valves that deliver both force and torque from their real lever arms. Its mass, power and propellant budgets carry every payload it flies.

- **Lights by purpose:** the inspector chooses its own light from what it is looking at. A narrow-field telephoto inspecting an area in shadow fires the strobes; a navigation view of the whole target uses the floodlights aimed at the boresight; a thermal sensor or a sunlit surface gets no light at all. Across the two recorded inspections the strobes came on 29 times, 18 on JWST and 11 on Roman, every time for the telephoto on an area in shadow, and went off every time the tracked area came back into sunlight; the navigation views in these films stayed sunlit, so the floodlights were never called.

![The inspector's releases from one camera: the later vehicle adds the telephoto pair, the thermal pair, the thermal zoom and the strobe heads](assets/version_strip_inspector.png)

The stills below show what the inspector's telephoto camera sees at five areas of each telescope. Each re-renders a moment the live session tracked, path traced at 4K from the telephoto's recorded pose and optics, from 40 to 45 m on JWST and 31 to 35 m on Roman. Six areas were in shadow and are lit by the strobes exactly as the inspector fired them; the other four were sunlit.

- **Pointing is not seeing:** before choosing a moment we render every candidate pose, the best-centred one and a dozen spread over the session, as a label image and check what lies under the boresight. Seven of the ten areas sit under it, two of them only from a later pose than the best-centred one. Three never do: JWST's thermal blanket stays behind the deployment tower in all seven poses the tracker held, and Roman's star tracker and wide field instrument stay behind the observatory's own optical barrel, support truss, bus and sun shield in all thirteen. The tracker counted all three as tracked because it scores pointing, and the next step is a visibility check in the tracker itself.

![What the inspector's telephoto camera sees at five JWST areas, path traced from the recorded pose with the lights the inspector chose for it](assets/stills_jwst.png)

![The same view of five Roman areas](assets/stills_roman.png)

## Seeing Damage In The Thermal Band

Damage that is invisible in the visible band can still change a surface's temperature. We flew the inspector to a fixed 22 m range from every mapped damage site, rendered each site healthy and damaged with an identical camera, and let the fault pack's own rules decide whether the thermal change is confirmed.

![Sites each thermal lens confirms at 22 m, by damage family](assets/thermal_confirmation.png)

- **The thermal zoom earns its place:** at 3.6 mm per pixel it confirms 5 of the 9 sunshield perforations, which are one to three millimetres across; the wide thermal camera, at 18.6 mm per pixel, confirms one. Both confirm all three tears. Neither sees the craters on the cold mirror, which is why the inspector carries visible cameras and lights as well.

![The wide thermal camera beside the thermal zoom around three perforations only the zoom confirms, and a tear for scale](assets/thermal_windows.png)

The same thermal model runs live. In the recorded inspections the inspector slews its thermal zoom onto the tracked area, waits until the tracker holds it there, and only then takes its snapshot: on JWST the zoom images the sunshield edge and its boom from 41 m with 279,361 of its 327,680 pixels on the telescope, and on Roman the high gain antenna boom against the sun-facing shade from 34 m.

![Live thermal zoom snapshots from the recorded inspections, coloured over the temperatures in view](assets/thermal_live.png)

## Flying The Inspection Live

The observatory runs the encounter live: the real ephemeris places the telescope and the inspector, the inspector's controller flies the approach inside the safety shells and the survey around the target, and the Director window shows the RTX viewport beside the Sensor Wall with every camera and thermal sensor streaming.

Each demo film is one continuous live inspection with no cuts: the handover and approach inside the safety shells, the tracked survey, close passes on three named areas, the thermal zoom, and a tour of the whole telescope.

- **Tracking:** in the publishing session the tracker held the area inside the central half of the sensor's field in every one of 6,545 steady intervals on JWST and 5,379 on Roman, with a median offset from the boresight of 33 and 47 pixels; every interval where the area left the field is explained by a slew, a maneuver or a hold against the Sun.
- **Safety:** the closest the inspector came to either telescope's surface in the session was 23.8 m, against a 5 m minimum and a 25 m survey clearance.
- **Steady picture:** the JWST film shows no single-frame flicker in any of the 3,210 frames the renderer drew. The Roman recording shows one, 2.3 seconds after the switch from JWST, and its film begins after it; finding its cause in the renderer is open work.

![Approach: the inspector closes on JWST inside the drawn keep-out and survey shells](assets/live_approach.png)

![A close pass on the JWST sunshield membrane: the telephoto tile is the strobe-lit view in shadow](assets/live_area.png)

![The same inspection on Roman: a close pass on its solar array sun shield](assets/live_roman.png)

![Frame rate, Sensor Wall stages and card load across the recorded inspections](assets/performance.png)

![How far the tracked area sat from the boresight in every steady interval of the publishing session](assets/tracking_error.png)

## Physics And Realism

- **Astrodynamics:** JWST flies its JPL Horizons trajectory in its halo orbit about the Sun-Earth L2 point, Roman follows its Horizons transfer state toward the same point, the planets and the Moon move on their ephemerides, and the inspector's relative motion is integrated in the target's frame with microgravity six-degree-of-freedom dynamics; every maneuver comes from on/off cold-gas valves with minimum impulse, command delay and a plume exclusion that keeps exhaust off the telescope, never from an assigned velocity or attitude.
- **Thermal state:** every surface triangle of the JWST twin carries a temperature from a radiative model of the sunshield; across its 492,930 triangles the state spans 44 K on the cold side to 392 K on the sun-facing layer, which is what the thermal sensors image.
- **Damage:** the fault pack places physically sized damage on the twin, each family built and gated from its own physics: micrometeoroid craters on mirror segments, sunshield perforations, membrane tears and thermal hot spots.

![Three damage families as the inspector's cameras see them](assets/damage_families.png)

## Data And Perception Benchmark

The benchmark asks how much a perception model learns from a fast renderer that it cannot use under physically correct light. The synthetic-data factory renders every view twice, in RTX Real-Time and RTX path tracing, with semantic labels, depth and camera metadata from the same seed.

![Core-component segmentation mIoU of a model trained on rasterized images and one trained on RTX Real-Time images, scored on the same held-out views in each renderer](assets/perception_transfer.png)

- **The renderer gap is real and large:** the rasterized-trained model scores 0.751 on rasterized views and 0.450 on path-traced views. The RTX Real-Time model scores 0.841 on its own renderer and keeps 0.733 under path tracing.
- **The dataset:** 10,000 paired real-time and path-traced views with their labels, 47.9 GB, regenerated from fixed seeds.

![Paired frames per second of the synthetic-data factory against its worker count and card share](assets/factory_throughput.png)

- **Throughput:** eight workers on the full card produce 0.883 paired frames per second at 94 % GPU utilization, 7.1 times one worker on a sixteenth of the card.

## Autonomous Inspection

Before any learned policy can claim anything, a scripted inspector has to fly the real scene safely. Our gate flies it repeatedly on the JWST twin and on a simple reference target, through the approach corridor, around the survey ring at the standoff distance, and through commanded aborts.

![Surface coverage and standoff error of every scripted flight](assets/autonomy_gate.png)

- **The gate is green:** per target, 80 surveys pass the gate and all 20 commanded aborts complete, with zero keep-out, corridor, velocity, range or collision events across the 100 flights; every survey covers at least 0.988 of the surface; the mean standoff error is 5.1 cm on the JWST twin against a 1.37 m limit.

![Validation scenarios each policy flew within every limit](assets/behaviour_cloning.png)

- **Learning from the expert:** a policy cloned from the scripted teacher flew 46 of 48 validation scenarios within every limit; after DAgger, which adds the teacher's corrections on the states the student visits, it flies all 48.
- **Reinforcement learning:** a first PPO policy and a U-net perception model are trained and packaged with their checkpoints, and the paired harness already flies a scripted inspection under the rasterizer and the path tracer from identical seeds and passes all nine of its validation checks. Measuring the learned policy's closed-loop renderer gap with that harness is the next milestone.

## NVIDIA Technology At Work

Each component is named because a run on this workstation measured it.

- **OpenUSD:** both twins are layered OpenUSD stages under one scene contract, released only with every acceptance dimension green; the JWST twin binds 1,600 meshes to 107 materials. The exploded views are session layers over the published stages that never edit them, and their placement check finds zero overlaps with 1.07 m of clearance between the closest JWST sunshield layers.
- **RTX path tracing:** the exploded sequences render at 3840 by 2160 and 64 samples per pixel in 5.3 s a frame per renderer process, two processes sharing the card at 0.376 frames per second, for both telescopes' explode-and-assemble films.
- **RTX Real-Time and DLSS:** the Director's viewport renders at 2560 by 1440 in RTX's real-time path-tracing mode with DLSS Super Resolution in Performance mode and frame generation off, as the session's own render receipt records. Over the 15 minutes of the two recorded inspections the session drew a median 8.9 frames per second with the card at a median 17 % utilization and 123 W, so the renderer is not what sets the live frame rate.
- **Warp:** the thermal sensors are Warp kernels: each live frame traces the thermal zoom's 327,680 rays against the 492,930-triangle JWST thermal state and runs the radiometric sensor chain, lens blur, bolometer lag and noise in 0.11 s.
- **Replicator:** the Sensor Wall's navigation and telephoto pairs are four Replicator render products with colour annotators, read every frame beside the thermal sensors; the whole wall took a median 15.4 ms a frame, 10.6 ms for the four cameras and 4.1 ms for the thermal sensors.
- **CUDA, PyTorch and NVENC:** the demo films are rebuilt from the live screen to a steady 30 frames per second on the card: repeated screen frames collapse to the frames the renderer drew, RAFT optical flow interpolates the viewport between them, and NVENC encodes. The 496-second Roman film, 14,878 frames at 30 per second from 4,432 rendered ones, took 532 s on the card using under 1 GB of its memory.
- **Isaac Sim and Kit:** the observatory is a Kit application in the Isaac Sim container: the Director, the Sensor Wall, the safety shells and the inspector's controller all run in one session, which every release proves through its own controls.
- **Slurm on RTX PRO 6000:** every render, fit and session ran in a scheduler grant on the workstation card with its ECC counters read at start and end; none recorded an uncorrected memory error.

## Business Case And Roadmap

- **For mission teams:** a rehearsal environment where a team can fly an inspection of its own spacecraft before launch or before a servicing mission, see what each sensor would see, find where the plan fails under real light, and train and test autonomy against a benchmark instead of a demo.
- **For NVIDIA:** an end-to-end Physical AI reference on Omniverse, OpenUSD, Isaac Sim and RTX for a market (in-space servicing, assembly and manufacturing, space situational awareness) where the cost of a failed approach is a lost spacecraft, and where simulation fidelity, not compute price, decides adoption.
- **Adoption path:** bring the spacecraft as OpenUSD with its materials; run the twin recipe and its acceptance gates; fly the scripted baseline and its safety gates; regenerate the paired dataset; train and score the learned policies in both renderers.
- **Through December:** the learned policy's closed-loop renderer gap with confidence intervals, a failure-mode taxonomy, the public data and asset manifest, the paper and the research video.
