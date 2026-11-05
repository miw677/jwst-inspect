# Inspector V3 Build V2

## Contents

- [1. Question](#1-question)
- [2. Build](#2-build)
- [3. Measurements](#3-measurements)
- [4. Records](#4-records)
- [5. Acceptance](#5-acceptance)
- [6. Limits](#6-limits)
- [7. Amendment: Visible Lenses & Demonstrations](#7-amendment-visible-lenses--demonstrations)
- [8. Thermal Zoom](#8-thermal-zoom)

## 1. Question

Does the v3 inspector with the thermal zoom, the published v2 body with the trade's payload and the lens and range thermal_zoom_sweep_v1 selected added, compose, sit where its records say, clear the v2 vehicle, cover the telephoto frame with its spot beams and render its spots at their target intensity (inspector v3 plan, Phase 2; task cards G1-23, G1-08 and G1-27)?

## 2. Build

- **Asset:** `inspector_microsat_v3.usda` references the published v2 `/World/VeritasH` and adds, under the bus, camera prims for the navigation, telephoto and LWIR pairs, two star trackers, temperature points and four fixed spot heads toed in to cross the telephoto boresight at the inspection standoff. No new semantic class.
- **Spot power:** authored first at the hard-cone flux of the target intensity, measured in RTX on the Lambert fixture beside the mission Sun, then re-authored at the target intensity over the measured candela per lumen.

## 3. Measurements

- **Cameras:** world pose, focal length and aperture of every camera prim against its record.
- **Clearance:** bounds of every new head and tracker against every v2 mesh and every floodlight keep sphere.
- **Coverage:** share of the telephoto frame inside each beam at the declared ranges.
- **Mass:** dry mass, centre of mass and inertia with the added lumps.
- **Photometry:** in-run camera gain, on-axis intensity per authored lumen at two ranges, the beam profile, and the final heads' on-axis intensity.

## 4. Records

The engineering record, measurement sheet v1.2 (draft, v1.1 keys unchanged), mission contract v1.4 draft, v3 fault families, the design delta, the RTX calibration record with the spot cone, and the package manifest.

## 5. Acceptance

- **IV3-01:** composition without errors.
- **IV3-02:** every camera prim matches its record.
- **IV3-03:** every spot emits along its toe-in axis; every new part clears the v2 meshes and keep spheres.
- **IV3-04:** every beam covers the declared share of the telephoto frame at every declared range.
- **IV3-05:** admissible inertia and an exact mass sum.
- **IV3-06:** the in-run gain reproduces the published gain in both launches.
- **IV3-07:** the final heads render at their target intensity.
- **IV3-08:** every fixture capture is path traced at its declared samples.
- **IV3-09:** sheet v1.2 keeps every v1.1 key and the fault families name existing prims.
- **IV3-10:** the package passes the publication scan with no defect and carries its `REPRODUCE.json`; every record cites sealed attempt records and the target publication path, never a private folder.
- **IV3-11:** every visible lens sits behind its camera prim along the optical axis (Section 7).
- **IV3-12:** the strobes' boresight illuminance on the panel matches the measured profile's prediction within the declared tolerance at every demonstration range (Section 7).
- **IV3-13:** every demonstration frame is path traced at its declared samples from its declared pose (Section 7).

## 6. Limits

- Clearance is a bounds test, conservative for curved parts; articulated sweeps of the v2 wings are not re-tested because no new part lies near them.
- Spot head mass is the trade's assumed budget; the processor is a mass-only lump.

## 7. Amendment: Visible Lenses & Demonstrations

Added on 2026-10-24 after the first full build (`inspector_v3_build_v1__20261024T222326Z__apmc5__e901f2`), whose telephoto and LWIR cameras were camera prims with no visible hardware.

- **Visible lenses:** each telephoto is drawn at the VA-LCM 150 mm f/4 lens's 42 mm by 69.28 mm and each LWIR camera at the Boson A032 lens's 26.0 mm diameter and 35 mm length, with a front element at the entrance pupil, inside the v2 telescope barrel and the former multispectral housings. They are visual only: their mass is already in the payload lumps, and they stay out of the clearance test because they sit inside v2 parts by design; IV3-11 checks instead that none reaches its camera's view.
- **Close views:** each addition (the telephoto pair, the LWIR pair, one spot head, the star tracker pair and the payload face) in the mission Sun from in front of and above its own axis.
- **Beam demonstration:** the v3 inspector in darkness with its floodlights off and a Lambert panel ahead at each declared range; the port telephoto and port navigation camera image the panel; the panel's illuminance through the in-run gain is checked at the telephoto boresight against the four heads' intensities read off the measured beam profile (IV3-12), and the share of the telephoto frame above the declared fraction of that value is reported.
- **Sensor geometry and strobe timing:** fields of view, beam cones, tracker boresights with the Sagitta Sun exclusion and the strobe cycle, drawn from the engineering record and the selection.

## 8. Thermal Zoom

Added for revision V2 after damage_detection_v1 (job 25912) missed its pre-registered target in the tear family and confirmed only 3 of 9 perforations, and thermal_zoom_sweep_v1 measured which Boson lens and site range confirm the damage v3 missed (D-apmc5-678). Everything in Sections 1 to 7 is unchanged; this section adds one camera.

- **Camera:** one Boson 640 core, the same core as the LWIR pair, behind the lens the sweep selected (`V3_ZOOM_SELECTION`), focused once on the ground to the selected site range. Its focal length, f-number, transmission, Nyquist MTF and refocused near focus are the sealed catalog facts the sweep read; its camera weight, lens diameter and camera length are the datasheet Table 12 row quoted in `config/observatory/inspector_payload_candidates_v3.yaml`, and its power is the Boson core's quoted maximum.
- **Mount:** on the bus front panel at the design's `cameras.thermal_zoom` mount, toed in so its axis crosses the port telephoto's boresight at the site range; the visible lens is drawn at its Table 12 diameter and camera length behind the camera prim.
- **Budgets:** the zoom enters the dry mass as a lump at its mount and enters the selection budget as one more item with the trade's mass margin; the package carries that augmented selection so the power validation and the observatory adapter read the zoom's load.

Acceptance adds:

- **IV3-14:** the zoom camera prim matches its record, its axis crosses the port telephoto boresight at the site range within `V3_ZOOM_CONVERGENCE_TOL_M`, and its focus distance is the selected site range.
- **IV3-15:** the zoom's lens body clears every v2 mesh, every other payload part and every floodlight keep sphere by the clearance margin, and sits behind its camera prim (IV3-11).
- **IV3-16:** the zoom's mass, power and optics equal their datasheet quotes and catalog facts, and the augmented selection's totals equal the trade's totals plus the zoom with the trade's mass margin.
