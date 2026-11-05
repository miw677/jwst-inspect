# Lamp Photometry V1

Render fidelity and regression study, task cards G1-14, G1-08, G1-23 and G1-27.

## Contents

- [1. Question](#1-question)
- [2. Inputs](#2-inputs)
- [3. Method](#3-method)
- [4. Acceptance](#4-acceptance)
- [5. Reading](#5-reading)

## 1. Question

What illuminance does each light the inspection scenes use actually deliver under the RTX path tracer? The inspector's floodlights make no visible difference in mission renders, decision D-mmaciejewski-019 reports them about eleven stops brighter than their 21,988 lm rating predicts, and Group 3 flies with a Sun at half the mission value, six fill lights it converts at 0.854 times their intensity and a 4x lamp it fitted at 82,342 cd. No inspector-exposure or lighting-policy claim stands until these numbers are measured on one fixture.

## 2. Inputs

- **Lights:** cloned from their published prims with their applied schemas and every authored input: the mission scene v3 Sun, the inspector_microsat v2 floodlight, Group 3's `InspectionFillNegativeX` (session multiplier 1.0) and Group 3's Sun opinion, read from their scene layer.
- **Expectations:** the mission Sun's documented illuminance; Group 1's claimed on-axis intensity (beam flux over the hard cone times the profile factor of `config/observatory/photometric_units.json`); Group 3's reported fill factor and lamp fit.
- **Camera gain:** Group 1's published RTX gain ratio from the rasterized arm's JWST fixture certificate.
- **Mirror:** the release material library's gold-mirror reflectance and roughness.

## 3. Method

- **Fixture:** a Lambert panel of known albedo and a gold-mirror panel, with one variant per light case holding exactly one light. Distant lights shine straight down; lamps hang on the panel normal at 5, 10 and 25 m, Group 3's lamp at 25 m, and the mirror case puts the lamp beside the camera at 25 m.
- **Views:** straight down at each target point on the inspector's own sensor and lens, the camera beside the lamp so the lamp never sits in its frame; a wide view at 10 m frames the whole cone. Each exposure aims the expected panel radiance at a declared level through the published gain, and the Sun view is repeated at a longer exposure.
- **Rendering:** one launch, path traced, the firefly filter and denoiser off, accumulated to the declared samples, reading HdrColor beside the eight-bit rgb.
- **Readings:** the Sun panel's gain ratio and HdrColor's response to exposure; every case's panel illuminance through the measured gain, against its expectation; the lamp's on-axis intensity at each range; the beam profile from every pixel's illuminance, range and incidence, and the flux it integrates to; the mirror's glint against the Lambert level of the same lamp and exposure.

## 4. Acceptance

- **LP-01:** every view path traced at the declared samples with the declared settings held.
- **LP-02:** the Sun panel reproduces the published camera gain ratio within tolerance.
- **LP-03:** the lamp's on-axis intensity agrees across the three ranges within tolerance.
- **LP-04:** the panel reads dark with no light.
- **LP-05:** every case, the profile and the glint have a reading.

## 5. Reading

The measured over expected ratio of each light is the finding: whether the floodlight delivers its claimed intensity, whether a specular glint explains the eleven-stop reading, whether Group 3's fill factor and lamp fit hold, and how many stops the four lamps sit below the Sun at the survey standoff.
