# Figure Options For October 22, 2026

Every figure built for this week from `figures_spec.json`. To use an option in the report, replace the image path in the report markdown and its caption, keep the report at five figures, then run `render`, `pdf` and `check`. Sources and the numbers each figure shows are in `figures_manifest.json`.

## f21_observatory_replay.png

![](f21_observatory_replay.png)

- **Status:** in the report. **Size:** 1113 by 530 px. **Sources:** 2.
- **Caption:** What the observatory demonstration tells its viewer on screen, captured from its control panel in two segments of the mission: the cruise leg to JWST, paused (top), and the launch ascent while the film plays (bottom). Every segment states that the VERITAS transfer is a replay of archived trajectories, not a navigation solution, labels the inspector's segments and fuel figures as recorded, and says the survey segments replay recorded development encounters rather than a flown mission profile.
- **Purpose:** Shows that a viewer of the observatory demonstration is told it replays recorded trajectories and is not an autonomous navigation result.

## f22_damage_leak_check.png

![](f22_damage_leak_check.png)

- **Status:** in the report. **Size:** 1600 by 768 px. **Sources:** 1.
- **Caption:** The release check that a damaged scene changes the telescope only where its damage is, over every scene of the third damaged-scene release: each green dot is one checked render (number per damage family in brackets), placed by how many pixels outside its damage patch differ from the undamaged telescope in its worst view, on a logarithmic axis; the dashed line is the allowance and the red cross is the tear scene before this week's fix. 26 of the 32 renders change at most 2 pixels beyond their damage, the six renders of one perforation site change 745, within the allowance, and the tear that leaked light through 28,848 pixels now changes none.
- **Purpose:** Shows that the damage-rendering artifacts found earlier are corrected: every released damage stays inside the area its label marks.

## f23_lighting_differences.png

![](f23_lighting_differences.png)

- **Status:** in the report. **Size:** 1600 by 680 px. **Sources:** 9.
- **Caption:** Two lighting differences in our rendered images, each with its control. Top, explained: healthy JWST's sunshield close-up with the inspector's floodlights on (left) and off (centre) and their difference amplified 4 times (right); switching the lights on darkens a median 17.7 percent of pixels, a sampling bias of the default render that shrinks with more samples. Bottom, not yet explained: one Roman validation render (left), its difference from a repeat in the same job (centre, at most one level on 0.45 percent of pixels) and from the same unchanged scene rendered in a separate job (right, up to 40 levels on 26 percent of pixels), both amplified 120 times.
- **Purpose:** Shows which lighting differences in the rendered images we have explained and which one remains open, so readers know where pixel comparisons can be trusted.

## Videos

### rebuild_drills

- **Title:** Both telescopes rebuilt by another member and compared with the published releases (35.6 s)
- **File:** `/data/groups/digital_twin/records/runs/reuse_reproduction/weekly_media_v1__20261022T201054Z__apmc5__ba6254/attempt/outputs/videos/rebuild_drills/rebuild_drills.mp4`
- **Caption:** Twelve validation views of JWST and Roman, each showing the published release, the scene a second team member rebuilt from its recorded sources, and their difference amplified 200 times; black means identical, and the faint specks are pixels one or two brightness levels apart.
- **Purpose:** Lets a viewer see on many views that the rebuilt telescopes match the published ones, the reproducibility result of the week.

### regression_check

- **Title:** The release check refuses an unintended change: three deliberate changes per telescope (23.5 s)
- **File:** `/data/groups/digital_twin/records/runs/reuse_reproduction/weekly_media_v1__20261022T201054Z__apmc5__ba6254/attempt/outputs/videos/regression_check/regression_check.mp4`
- **Caption:** The regression check now built into every JWST and Roman release, shown three deliberate changes on each telescope (the Sun turned by 2 degrees, the mirror coating made twice as rough, one mirror tilted by 1 degree): the locked reference image, the changed render and the difference the check measures; every change is flagged.
- **Purpose:** Shows what kind of unintended change the release check now catches before a scene reaches the other teams.

### sim_to_real

- **Title:** Our JWST render against a real NASA clean-room photograph, from the same fitted camera (22.3 s)
- **File:** `/data/groups/digital_twin/records/runs/reuse_reproduction/weekly_media_v1__20261022T201054Z__apmc5__ba6254/attempt/outputs/videos/sim_to_real/sim_to_real.mp4`
- **Caption:** A NASA photograph of JWST's mirror in its clean room beside our render from a camera fitted to it: under the release's mirror lighting, under the best clean-room lighting a search found and with the gold coating tuned, each with its distance to the photograph as an image-recognition network sees it (0 is identical); then the camera fit itself.
- **Purpose:** Shows how close the rendered telescope is to the real one, and that most of the remaining gap is geometry and room content rather than lighting or gold.

### flight_lighting

- **Title:** The three lighting conditions of each release; only the left one is reachable in flight (27.5 s)
- **File:** `/data/groups/digital_twin/records/runs/reuse_reproduction/weekly_media_v1__20261022T201054Z__apmc5__ba6254/attempt/outputs/videos/flight_lighting/flight_lighting.mp4`
- **Caption:** Four validation views per telescope under the three lighting conditions each release ships, the flight-reachable one on the left: JWST with the Sun on the far side of its sunshield, Roman with the Sun 9 degrees off its sunward axis; the sunlit side renders well while the shaded optics render black at the calibrated exposure.
- **Purpose:** Shows the lighting every evaluation now uses, what the stress-case lighting looks like, and why the evaluation exposure is still open.

### floodlights

- **Title:** The inspector's floodlights in the mission scene: on, off and the difference (17.6 s)
- **File:** `/data/groups/digital_twin/records/runs/reuse_reproduction/weekly_media_v1__20261022T201054Z__apmc5__ba6254/attempt/outputs/videos/floodlights/floodlights.mp4`
- **Caption:** Six validation views of healthy JWST in the mission scene with the inspector's floodlights on and off and their difference amplified 4 times; the lights darken a median 17.7 percent of the pixels, a sampling bias of the default render that shrinks in converged renders rather than real light taken away.
- **Purpose:** Shows the effect that made mission scene images differ from the release images, and where on the telescope it appears.

### detail_study

- **Title:** Simplifying the JWST model: what it removes, what it keeps and what it costs (16.2 s)
- **File:** `/data/groups/digital_twin/records/runs/reuse_reproduction/weekly_media_v1__20261022T201054Z__apmc5__ba6254/attempt/outputs/videos/detail_study/detail_study.mp4`
- **Caption:** The detail study in three charts: the polygons each simplification level removes and how the spacecraft bus changes, the damage masks that stay pixel-identical at every level over 27 damaged scenes, and the render time and memory that do not fall.
- **Purpose:** Explains why the benchmark keeps the full-detail telescope even though damage labels would survive a simplified one.

### damaged_scenes_v3

- **Title:** Damaged JWST scenes, version 3: every damage site, each type up close, and who can see it (16.2 s)
- **File:** `/data/groups/digital_twin/records/runs/reuse_reproduction/weekly_media_v1__20261022T201054Z__apmc5__ba6254/attempt/outputs/videos/damaged_scenes_v3/damaged_scenes_v3.mp4`
- **Caption:** The damaged-scene release published this week: every damage site on the whole observatory with its size, one damage of each type magnified against the healthy surface, and the table of which camera can see each damage at which distance.
- **Purpose:** Shows the damage content the other teams now train and evaluate inspection on, and what each sensor can be expected to find.

### ethics_evidence

- **Title:** What our simulation shows, what it assumes and what is still open (40.1 s)
- **File:** `/data/groups/digital_twin/records/runs/reuse_reproduction/weekly_media_v1__20261022T210717Z__apmc5__7fbfcd/attempt/outputs/videos/ethics_evidence/ethics_evidence.mp4`
- **Caption:** Evidence for the ethics review in eight slides: the observatory's on-screen statement that its transfer is a replay, our render against a real clean-room photograph, flight lighting that leaves the optics black, the explained floodlight bias, the unexplained difference between Roman renders made in separate jobs, and the release check catching a 1-degree mirror tilt.
- **Purpose:** Lets a reviewer see, without the report, where the simulation is grounded, where it differs from reality and what remains open.
