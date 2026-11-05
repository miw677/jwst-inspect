# Floodlight Attribution V1

Render fidelity and regression study, task cards G1-14 and G1-08; reused for G1-27's production settings from October 20 (section 5).

## Contents

- [1. Question](#1-question)
- [2. Inputs](#2-inputs)
- [3. Method](#3-method)
- [4. Acceptance](#4-acceptance)
- [5. Revisions](#5-revisions)
- [6. Reading](#6-reading)

## 1. Question

Why do the inspector's four floodlights darken healthy JWST frames in the mission scene, when added light can only brighten a physical scene? The mission scene validation run of record (job 14800) measured a median 17.7 percent of pixels changed with the lights on against off, mostly darker, and the lit share of labelled surface falling.

## 2. Inputs

- **Package:** `mission_scene` v3, pinned, healthy JWST under `mirror_specular`.
- **Views:** the 12 declared views of the JWST release for that preset, with their calibrated exposure.
- **Settings:** the path tracer's firefly filter, many-light sampling and OptiX denoiser, the settings of the pinned image (`omni.rtx.settings.core` 0.7.1 in `isaac-sim-6.1.0.sqsh`) that can lose or redistribute energy.

## 3. Method

- **Arms:** each setting arm of `FA_ARM_SETTINGS` renders the views twice, with the inspector's lights on and with every light under `/World/Inspector` deactivated. The reference arm, with no setting changed, renders lights on a second time as this run's repeat.
- **Settings held:** launch settings are read back after the stage opens and a launch whose settings did not hold fails; the denoiser state is read back from the renderer.
- **Warm starts:** every arm warms its own shader cache per worker lane, and a launch over the warm-up ceiling is rendered again (D-apmc5-041, D-apmc5-077).
- **Readings:** for each arm and view, the lights-on minus lights-off luma: the changed share, the darker share, and the signed mean over labelled surface relative to the lights-off mean. When the annotators include `HdrColor`, every reading is also taken on that unclipped colour.
- **Sample count per arm:** an arm may set its own sample count; above one Kit iteration it accumulates with `--accumulate-total` and must reach its count as read back from iterations and limits.

## 4. Acceptance

- **FA-01:** every launch held its declared settings and read back its declared denoiser state.
- **FA-02:** every launch rendered in the run started normally.
- **FA-03:** every frame is at its declared pose under path tracing at the declared samples.
- **FA-04:** the reading exists for every arm and view, with the repeat.
- **What the repeat proves:** it renders the reference arm again in the same run, which replays the same random sequence, so it shows the render is deterministic and is not a noise floor; two runs of the same arm differ by up to 11 percent on near-black views (section 5).

## 5. Revisions

- **October 15, before the third run:** jobs 15329 and 15364 found the darkening under every setting arm, including the firefly filter and the denoiser both off, while all their readings came from the eight-bit rgb, which clips at full white. The unclipped `HdrColor` readings and a 512-sample arm were added to separate a clipping or sampling artifact from a change in the rendered radiance.

- **October 20, for G1-27:** the same notebook, with `FA_TARGET` and `FA_PRESET` set to each target's flight-reachable preset (JWST `sunshield_backlit`, Roman `grazing_relief`) and the arms reference, firefly filter off, firefly filter and denoiser off, 512 samples and firefly filter off at 512 samples, answers the two decisions the production settings candidate leaves to G1-27; the lights-off readings of each arm against the reference are the measure.
- **October 21, after a capture defect:** a launch that also captured `HdrColor` delivered a linear eight-bit rgb, because `HdrColor` on the rgb render product turns its rgb linear while the gamma setting still reads back on (jobs 24982 to 24985). `capture_suite` now renders `HdrColor` on its own render product and records the rgb encoding of every frame that carries both. Readings on `HdrColor` are unaffected (its frames agree within 6.3e-05); eight-bit readings of the October 15 and October 20 runs are on linear bytes and are superseded by the October 21 reruns.

## 6. Reading

The setting whose arm removes the darkening, so that turning the lights on no longer lowers the lit surface, is the mechanism. If no arm removes it, the finding says so and names what the arms exclude. Which arm removes it is the finding, not an acceptance criterion.
