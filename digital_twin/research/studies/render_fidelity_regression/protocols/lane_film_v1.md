# Lane Film Protocol V1

The paired render of request 88 compares the three RTX lanes on twelve still views. A still view hides what a reader sees first in a moving shot: how shadow, bounced gold light and specular highlights change as the camera travels. This stage renders one continuous camera move over the published JWST v1.1 scene in each lane and composes the three into one film, side by side and frame for frame, so the lane differences are seen in motion.

## Contents

- [1. Hypothesis](#1-hypothesis)
- [2. Conditions](#2-conditions)
- [3. Metrics](#3-metrics)
- [4. Acceptance](#4-acceptance)
- [5. Evidence](#5-evidence)
- [6. Revisions](#6-revisions)

## 1. Hypothesis

The appearance differences the paired render measured on still views (largest on the gold mirror and the sunshield) persist along a continuous camera move, and their size varies with viewpoint in a way the twelve stills cannot show.

## 2. Conditions

- **Same everything but the lane.** Each lane renders the published release scene through the Kit lane contract of `paired_render_v1`: identical stage, cameras, frame size, sample count, calibrated exposure, materials and device, with the render mode the only declared difference.
- **Camera path from retained cameras.** The keyframes are views of the retained validation set named by `DT_FILM_KEYFRAMES`, so the path passes through cameras the paired render measured. Positions and look-at points are interpolated with a centripetal Catmull-Rom spline, which passes through every keyframe, and sampled by path length under a trapezoidal speed profile that accelerates and decelerates over `DT_FILM_EASE_FRACTION` of the film at each end, into `DT_FILM_FPS` times `DT_FILM_SECONDS` frames.
- **Each frame converged at rest.** Each frame is a still capture at its pose with the lane's own accumulation, as in the paired render; no lane receives motion blur or temporal history from a previous frame.
- **One launch at a time.** The lanes render one after another on one device, so their per-frame times are lane readings, not a shared-card reading.
- **Blocked rather than shrunk.** A granted budget below the configured requirement blocks the stage; frame size, sample count and frame count are never reduced to fit.

## 3. Metrics

- **Per-frame difference:** the mean absolute difference over the three colour channels, alpha premultiplied, as `dtlib.regression` defines it for G1-18, of each fast lane from the path tracer, in eight-bit levels, per frame.
- **Per-frame cost:** renderer time and delivered-frame time per frame and lane, read from each capture report.
- **Film identity:** the composed film's frame count, frame rate, pixel size, codec, byte count and sha256.

## 4. Acceptance

- **LF-01:** every lane renders every frame of the path, and the frame counts of the three lanes agree.
- **LF-02:** each lane's sidecars record the renderer it was rendered in, and it matches the lane requested.
- **LF-03:** every keyframe camera lies within one frame's travel of the nearest rendered frame, so the film passes through the paired render's cameras.
- **LF-04:** the composed film decodes back to the planned frame count at the planned frame rate.

## 5. Evidence

The run writes the camera path, the per-frame difference and cost table, the path and difference figures, the composed film with a sidecar JSON of every setting and source, and the executed notebook proof set. Cost readings compare lanes only when the device census lists no other process beside the lane.

## 6. Revisions

- **v1, 2026-09-26:** first version.
