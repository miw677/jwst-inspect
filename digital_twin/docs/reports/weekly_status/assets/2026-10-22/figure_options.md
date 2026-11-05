# Figure Options For October 22, 2026

Every figure built for this week from `figures_spec.json`. To use an option in the report, replace the image path in the report markdown and its caption, keep the report at five figures, then run `render`, `pdf` and `check`. Sources and the numbers each figure shows are in `figures_manifest.json`.

## f01_rebuild_drills.png

![](f01_rebuild_drills.png)

- **Status:** in the report. **Size:** 1600 by 673 px. **Sources:** 8.
- **Caption:** Both telescopes rebuilt from their sources by a team member who did not publish them, seen through the same validation camera as the published release: JWST's mirror from an oblique angle (top) and Roman's aperture (bottom); the published frame (left), the rebuilt frame (centre) and their difference amplified 200 times (right), where black means identical and each speck is a pixel one brightness level apart. The rebuilt frames differ by at most one level out of 255 on about 0.2 percent of pixels, render noise well inside the regression check's limits, and every scene file but one, which differs only in two provenance lines, is byte-identical.
- **Purpose:** Shows that a member other than the publisher can rebuild each released scene from its recorded sources and get the same scene, the reproducibility the benchmark promises.

## f02_regression_check.png

![](f02_regression_check.png)

- **Status:** in the report. **Size:** 1600 by 1010 px. **Sources:** 12.
- **Caption:** The release check now compares every new JWST or Roman release with locked reference images and refuses one that changed unintentionally, shown here on three deliberate changes to JWST: the Sun turned by 2 degrees, seen from the instrument side (top); the gold mirror coating made twice as rough, in a mirror close-up (middle); and a single mirror segment tilted by 1 degree, magnified around that segment (bottom). Each row shows the reference (left), the changed render (centre) and the difference the check measures (right); all three are flagged, and an unchanged re-render passes.
- **Purpose:** Shows that an unintended change in how a released scene renders is now caught before publication, down to one mirror segment tilted by 1 degree.

## f03_sim_to_real.png

![](f03_sim_to_real.png)

- **Status:** in the report. **Size:** 1600 by 635 px. **Sources:** 4.
- **Caption:** Our JWST model against a real NASA photograph of the telescope in its clean room, rendered through a camera fitted to the photograph so every panel shares one viewpoint: the photograph (left), our render under the release's mirror lighting (second), under the clean-room lighting found by search (third) and with the gold coating tuned as well (right). The number in each label is the distance to the photograph as an image-recognition network sees it, 0 meaning identical; lighting closes about a quarter of the gap and the gold a further 3.6 percent, and the 71 percent that remains comes from what the scene does not model, the folded secondary mirror tower and the clean-room floor and equipment around the telescope.
- **Purpose:** Shows how close our rendered telescope is to the real one and which part of the remaining difference lighting and materials can and cannot explain.

## f04_flight_lighting.png

![](f04_flight_lighting.png)

- **Status:** in the report. **Size:** 1600 by 673 px. **Sources:** 6.
- **Caption:** What each telescope looks like under the only lighting it can meet in flight, through the release's own validation cameras: JWST with the Sun on the far side of its sunshield, 40 degrees off the sunward axis (top), and Roman with the Sun 9 degrees off its sunward axis (bottom). The sunlit spacecraft side renders well (left and centre), but the telescope optics are shaded by design and render black at the calibrated exposure (right); at least three quarters of the spacecraft is black in 8 of JWST's 12 views and 7 of Roman's, so choosing the evaluation exposure is the open part of the production renderer settings.
- **Purpose:** Shows the lighting every evaluation now uses and why the exposure for evaluation images is still an open decision.

## f05_detail_levels.png

![](f05_detail_levels.png)

- **Status:** in the report. **Size:** 1516 by 572 px. **Sources:** 2.
- **Caption:** What simplifying the JWST model does to the benchmark, over all 27 damaged scenes: the full model (reference) and three simplified levels keeping 83, 77 and 74 percent of its polygons, with mirrors and sunshield layers never simplified. Left, the overlap of every damage mask with the full-detail mask for the damage's main and relief areas (1.0 means pixel-identical, dashed line the acceptance floor): no level moves a single damage pixel. Right, mean render time per launch: every level costs the same within 2 percent, so the full model stays the reference for path-traced work.
- **Purpose:** Shows that damage labels survive a simplified telescope model, and why the benchmark keeps the full-detail model anyway.

## f06_drill_more_views.png

![](f06_drill_more_views.png)

- **Status:** option. **Size:** 1600 by 673 px. **Sources:** 8.
- **Caption:** Two more views of the rebuild drills, through the same validation cameras as the published releases: JWST from above at three quarters (top) and Roman's solar array under its flight lighting (bottom); published frame (left), rebuilt frame (centre) and difference amplified 200 times (right). Black means identical; the scattered specks are pixels one or two brightness levels apart, render noise.
- **Purpose:** Lets a reviewer check on further views that the rebuilt scenes match the published ones, not only on the two shown in the report.

## f07_roman_regression_check.png

![](f07_roman_regression_check.png)

- **Status:** option. **Size:** 1600 by 1010 px. **Sources:** 12.
- **Caption:** The same three deliberate changes applied to Roman, under the lighting that lights its primary mirror: the Sun turned by 2 degrees, seen from below at three quarters (top); the mirror coating made twice as rough, in a close-up of the aperture (middle); and the primary mirror tilted by 1 degree, magnified around the mirror (bottom). Reference (left), changed render (centre) and the difference the check measures (right); all three are flagged.
- **Purpose:** Shows that the release check catches unintended changes on Roman as well as on JWST.

## f08_regression_thresholds.png

![](f08_regression_thresholds.png)

- **Status:** option. **Size:** 1600 by 352 px. **Sources:** 1.
- **Caption:** How the JWST regression check separates noise from real change, on four image measures (one per panel, logarithmic vertical axis, larger means more different): each dot is one of the 12 validation views; green dots are an unchanged re-render and a high-sample reference, which must pass, red dots are the deliberate changes, which must be caught; the grey band and dashed line are the per-view and worst-view alarm thresholds. Green dots sit below the line and the Sun, roughness and tilt changes sit above it on the views that see them.
- **Purpose:** Shows the margins the regression check works with, for a reader who wants to know how its alarm thresholds were set.

## f09_camera_fit.png

![](f09_camera_fit.png)

- **Status:** option. **Size:** 840 by 1260 px. **Sources:** 1.
- **Caption:** How the camera for the photograph comparison was fitted: the outline of our rendered primary mirror (green where it overlaps the photographed mirror, red and blue where only one of them is) laid over the NASA clean-room photograph; the outlines overlap by 96 percent. The yellow cross and circle mark where the secondary mirror is in the photograph and where the fitted model puts it: in the photograph the support tower is folded, in our scene it is deployed.
- **Purpose:** Shows that the photograph comparison uses the same viewpoint as the photograph, and the one geometry difference it cannot remove.

## f10_mission_validation_views.png

![](f10_mission_validation_views.png)

- **Status:** option. **Size:** 1600 by 743 px. **Sources:** 1.
- **Caption:** The 12 views every mission scene validation set renders, here healthy JWST under the mirror lighting with the inspector's floodlights on: from the full approach (bottom right) to close-ups of the mirror, sunshield, bus and instruments. The published set covers every telescope and damage combination of the mission scene at these views; the near-black bus and antenna views are physically dark, not missing renders.
- **Purpose:** Shows what the published mission scene validation set contains and which camera views every combination is checked from.

## f11_floodlights.png

![](f11_floodlights.png)

- **Status:** option. **Size:** 1600 by 337 px. **Sources:** 4.
- **Caption:** The inspector's floodlights explained, on one of the views they change most, the sunshield close-up of healthy JWST in the mission scene: floodlights on (left), floodlights off (centre) and the difference amplified 4 times (right), brightest on the sunlit membrane. Across the 12 views the lights change a median 17.7 percent of the pixels, almost all slightly darker; read on the unclipped colour this is a bias of the default 128-sample render that shrinks at 512 samples and disappears with the noise filters off, not light the lamps take away.
- **Purpose:** Shows the cause of the floodlight effect that made mission scene images look different from the release images last week.

## f12_floodlight_attribution.png

![](f12_floodlight_attribution.png)

- **Status:** option. **Size:** 1600 by 533 px. **Sources:** 1.
- **Caption:** Share of pixels the inspector's floodlights change (left) and darken (right) on each of the 12 validation views of healthy JWST in the mission scene, under four render settings: the default 128-sample render (green), the same with the noise filters off (orange), a converged 512-sample render (blue) and a repeat with the lights unchanged (red, at zero). Converging the render shrinks the effect on every view, and turning the noise filters off enlarges this pixel count only because the render gets noisier; measured instead on the mean brightness of the lit surface, the darkening falls from 3.8 percent at the default settings to 0.6 percent at 512 samples, which is how it was traced to a sampling bias rather than to the lights.
- **Purpose:** Gives the measurement behind the floodlight explanation for a reader who wants to see it view by view.

## f13_damage_changes.png

![](f13_damage_changes.png)

- **Status:** option. **Size:** 1600 by 615 px. **Sources:** 1.
- **Caption:** How much each damage scenario of the mission scene changes JWST's validation views against the undamaged scene (logarithmic vertical axis: share of the view's pixels that change), one bar colour per scenario and pink for an unchanged repeat. Most damages change less than one pixel in ten thousand at these views, which is why inspection needs close-up cameras to see them.
- **Purpose:** Shows how small the damages are in the standard validation views, and so what an inspection camera has to resolve.

## f14_detail_cost.png

![](f14_detail_cost.png)

- **Status:** option. **Size:** 1419 by 573 px. **Sources:** 1.
- **Caption:** Render time (left, mean seconds per render launch) and peak GPU memory (right, per worker, with the dashed line the per-worker memory budget) for the full JWST model and its three simplified levels over the damaged scenes. All four cost the same within 2 percent, so simplifying the model buys no path-tracing time or memory.
- **Purpose:** Shows the cost side of the detail study: why the simplified models are not worth adopting for path-traced work.

## f15_detail_labels.png

![](f15_detail_labels.png)

- **Status:** option. **Size:** 1515 by 1231 px. **Sources:** 1.
- **Caption:** The label side of the detail study over all 27 damaged scenes: overlap of each damage mask with the full-detail mask at every simplification level (top left, 1.0 is identical, dashed line the acceptance floor), faults lost per level (top right, none), visible damage views by family (bottom left) and mask size at full detail against the simplified levels (bottom right, every point on the identity line).
- **Purpose:** Shows that no simplification level changes any damage label, the result the detail study had to establish.

## f16_anomaly_v3_sites.png

![](f16_anomaly_v3_sites.png)

- **Status:** option. **Size:** 1600 by 773 px. **Sources:** 1.
- **Caption:** Every damage site of this week's damaged-scene release on one whole-observatory view under the mirror lighting: craters on the mirror segments (green), perforations in the sunshield (blue) and tears in the sunshield (orange), each labelled with its size and the part it sits on.
- **Purpose:** Shows where the damages of the new damaged-scene release are on the telescope and how large each is.

## f17_anomaly_v3_gallery.png

![](f17_anomaly_v3_gallery.png)

- **Status:** option. **Size:** 1600 by 1176 px. **Sources:** 1.
- **Caption:** One damage of each type in this week's damaged-scene release, magnified: the healthy surface, the damaged surface and their difference for a crater, a perforation, a tear and a mirror segment figure error, rendered as the inspector's camera sees them.
- **Purpose:** Shows what each damage type looks like up close in the scenes the other teams train and evaluate on.

## f18_anomaly_v3_detection.png

![](f18_anomaly_v3_detection.png)

- **Status:** option. **Size:** 1600 by 910 px. **Sources:** 1.
- **Caption:** Which camera can see each damage at which distance, for every damage of the combined scenario: one row per damage (type and size), one column per camera and range, visible-light survey, close-up and magnified views first, then the thermal camera; green means observable, ochre present but below the camera's resolution, contrast or threshold, purple limited by sampling and grey without a source temperature.
- **Purpose:** Shows which damages an inspection can be expected to find with which sensor, the ground truth behind any detection score.

## f20_detail_geometry.png

![](f20_detail_geometry.png)

- **Status:** option. **Size:** 1583 by 591 px. **Sources:** 1.
- **Caption:** What the simplification removes: polygon counts of the full JWST model and its three simplified levels, down to 74 percent at the most simplified (left), and the spacecraft bus at full detail and at that level, where its surface shading visibly changes (right). Mirrors and sunshield layers are protected and never simplified.
- **Purpose:** Shows what a simplified telescope model looks like, for a reader weighing whether one could ever replace the full model.

## f19_lighting_regimes.png

![](f19_lighting_regimes.png)

- **Status:** option. **Size:** 1600 by 673 px. **Sources:** 6.
- **Caption:** The three lighting conditions each release ships, on one view per telescope: JWST's approach view (top) and Roman's solar array (bottom), with the flight lighting on the left. Only that condition is reachable in flight; the others put the Sun on the cold side or light the optics, which the spacecraft never allows, and stay as stress cases. The same condition name gives a different situation on each telescope, so each is named by what it does per telescope.
- **Purpose:** Shows why only one lighting condition per telescope is used for evaluation, and what the other two look like.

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
