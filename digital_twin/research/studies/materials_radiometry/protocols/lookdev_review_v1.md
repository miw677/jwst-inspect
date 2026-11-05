# Look-Dev Review Protocol V1

A release candidate can pass every structural check and still render wrong. The v1.3 attempt recessed the primary-mirror faces behind the segment bodies instead of the bodies behind the faces; composition, topology, the appearance audit and the release gate all passed while the mirror rendered as grey composite. This protocol renders the candidate the release gate would ship, the way a reviewer looks at it, and turns the pixels into verdicts before any long stage runs.

## Contents

- [1. Hypothesis](#1-hypothesis)
- [2. Conditions](#2-conditions)
- [3. Metrics](#3-metrics)
- [4. Acceptance](#4-acceptance)
- [5. Evidence](#5-evidence)
- [6. Approval](#6-approval)
- [7. Revisions](#7-revisions)

## 1. Hypothesis

The candidate's optical faces are the surfaces a camera sees, every component's rendered colour agrees with a white-balanced crop of its reference photograph once the light's colour is divided out, every black surface is as dark as its photographed diffuse floor, no frame is blank, and no coincident pair fights for depth.

## 2. Conditions

- **Candidate:** composed, repaired and fixed through `dtlib.candidate`, whose steps and layer order are the release gate's, from the newest green runs of the calibrated environment, geometry rebuild, measured materials, labels and physics stages of one target build attempt.
- **Cameras:** every view of the published camera rig, plus one close-up per entry of the target's `lookdev.yaml`, placed outside its class's world bounds along the declared azimuth and elevation.
- **Neutral plate:** per lighting preset, one diffuse grey square of the declared reflectance facing that preset's sun, sunward of the target and offset past its envelope, with its own class label and a camera that sees only the plate.
- **Rendering:** one fresh capture launch per preset with that preset's lighting variant selected; the exposure ladder meters the rig view closest to the sun direction, and every view and the plate render at that one exposure with the RGB, semantic and instance buffers.
- **Clean-room preset:** a review light beside the flight presets, not a flight regime: every light of the presets layer switched off and a uniform white dome in their place, the light the reference photographs were taken in. Its plate faces the declared key direction and is itself the metering view, bracketed on a finer ladder until the grey card reads its own reflectance, so white reads white as in a photograph balanced on its white crop.
- **Photographs:** the crops of `lookdev.yaml`, each balanced on a neutral crop of the same photograph and scaled by the declared white reflectance. A crop marked non-gating is measured and shown and decides nothing.
- **Black floors:** the floors of `lookdev.yaml`, each naming one black family and crops of a photographed component that renders in it, measured at full resolution with no dark cut.

## 3. Metrics

- **Plate:** per preset, the median linear colour of the plate's unclipped pixels and its clipped fraction.
- **Optical visibility:** per declared view, the optical class's share of its own and its rivals' pixels, and the frame's dominant class.
- **Class colour:** per preset, view and class, the median linear colour of unclipped, non-black class pixels divided by the plate's and scaled by its reflectance, with hue, saturation, chroma and reflectance.
- **Colour evidence:** per crop and named material family, the pixel-weighted plate-balanced colour over every view of the evidence presets (the clean-room preset by default), or of the presets a crop names where the uniform surround cannot stand in for the photographed room (a glossy cover glass mirrors the white shell where the photograph shows the body behind it), against the balanced crop colour. Both neutral, or both chromatic with hue within tolerance and saturation within the larger of an absolute allowance and a fraction of the photograph's saturation, is consistent; one chromatic and the other neutral is inconsistent. A render colour is chromatic when its saturation clears the floor; a photograph's must also clear the absolute chroma floor, because room light tints a dark surface.
- **Black floor:** per floor, the declared percentile of the crops' white-balanced luminance (the diffuse floor, where a glossy black mirrors dark surroundings), the median beside it, the family's declared reflectance, their ratio, and the family's rendered clean-room reflectance for reading.
- **Blank frames:** per view, the labelled-pixel fraction and the 99th-percentile luma of labelled pixels.
- **Depth fighting:** per separated pair and view where both members show, the fraction of their pixels in connected islands smaller than the declared size.

## 4. Acceptance

- **LD-01:** the candidate composes, repairs and fixes with zero exit codes, full binding, no source copy active and no unresolved coincident pair.
- **LD-02:** every preset renders every rig view, close-up and plate.
- **LD-03:** every plate is measured with its clipped fraction at or below the limit.
- **LD-04:** every optical-visibility rule passes in every preset.
- **LD-05:** every family named by a gating crop is consistent with its photograph, and every black family's declared reflectance lies within the declared ratio of its photographed floor, either way.
- **LD-06:** every view shows its subject under at least one preset; a view dark under one preset can be the physics of the lighting, a view blank under all of them is a framing defect.
- **LD-07:** no separated pair's island fraction exceeds the limit.
- **LD-08:** the contact sheets, the crop proof and the photograph-beside-render figure are published with sidecars.

## 5. Evidence

The run writes the candidate and its layers, one scene per preset, the renders with sidecars, a contact sheet per preset, the crop proof, the photograph-beside-render figure, the class colour, colour evidence, black floor, depth-fight and acceptance tables, and the executed notebook proof set.

## 6. Approval

A green run means the pictures passed the automatic checks. The validation renders, the release gate, the golden set, the comparison, the clean-clone reproduction, sealing and publication of a release wait until a person has seen that run's contact sheets and approved them in writing; the approval is recorded in the team decision log with the run id.

## 7. Revisions

- **v1, 2026-09-27:** first version; colour evidence per material family with the render and photograph chromatic rules above, and LD-06 judged across presets, both before any run of record.
- **v1, 2026-09-28:** per-crop presets for crops the uniform surround cannot judge (D-apmc5-182); the clean-room review preset, colour evidence on the evidence presets, and the black-floor comparison in LD-05, after the owner withdrew approval of run 20260928T025805Z because sunlit black surfaces rendered grey against optics mirroring black space (D-apmc5-179, D-apmc5-180).
