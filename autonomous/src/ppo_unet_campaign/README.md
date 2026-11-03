# JWST inspection: PPO, rendering and component recognition

This package contains the completed October 2026 inspection mission and the
corrected rasterization-to-path-tracing (R2P) study. It brings together PPO
training and flight control, paired rendering, U-Net training and evaluation,
decision replay, and the final presentation.

**Start with the [first-iteration handoff](../../docs/ppo_unet_campaign/README.md).**
It links the final report and video, explains the results, and separates the
current study from earlier experiments.

| Task | Entry point |
|---|---|
| Read the report or watch the recorded mission | [Public delivery](../../docs/ppo_unet_campaign/first-iteration/README.md) |
| Understand the whole pipeline | [Architecture and source map](../../docs/ppo_unet_campaign/README.md#pipeline-and-source-map) |
| Inspect the PPO training and flown controller | [PPO source guide](ppo/README.md) |
| Reproduce the corrected raster/PT study or use its four frozen U-Nets | [Corrected-study guide](../../docs/ppo_unet_campaign/methodology_correction.md) |
| Audit saved predictions, cameras, training or decision replay | [PPO audit and reproduction guide](../../docs/ppo_unet_campaign/ppo_methodology_correction014/REPRODUCTION-014.md) |
| Rebuild the final briefing | [Presentation instructions](../../docs/ppo_unet_campaign/first-iteration/README.md#rebuild-the-report) |
| Recompose the recorded-flight movie | [Movie compositor](ppo/presentation/README.md) |
| Use the earlier deployed U-Net bundle | [Historical perception guide](../../docs/ppo_unet_campaign/perception.md) |
| Understand publication and retained data | [Publication scope](../../docs/ppo_unet_campaign/publication.md) |

## Current result

The recorded PPO mission collected 63 images, travelled 548.5 m, recorded zero
contacts, and returned within 0.09 m of its start. PPO chose inspection actions;
a separate controller executed physical motion.

The corrected study compares genuine nvdiffrast rasterization with path tracing.
It trained four fresh U-Nets: two matched runs in each training domain, with
65 training, 20 development and 20 held-out test views per domain. Mean core IoU
on path-traced test images was 16.47% for raster-trained models and 33.19% for
path-tracing-trained models. Full four-way results and component limitations are
in the report. Fixed-route replay changed proposed actions; those alternative
actions were not flown.

Earlier RTPT/PT128 work compared two path tracers. Its implementations and
evidence remain historical records, not the current raster/PT result.

## Check source without simulation

Run from the repository root with Python 3.11 or later:

```sh
python -B autonomous/src/ppo_unet_campaign/perception/verify_sources.py
python -B autonomous/src/ppo_unet_campaign/ppo/tools/verify_source.py
python -B -m unittest discover -s autonomous/src/ppo_unet_campaign/perception/tests -v
```

For the corrected U-Net source manifest:

```sh
cd autonomous/src/ppo_unet_campaign/perception/methodology_correction
python -B verify_source181.py --manifest SOURCE-MANIFEST.json
```

These checks do not train, render, load a model, start a flight or use a GPU.
Scientific implementations remain byte-preserved under their source manifests.
The final presentation uses separate portable inputs and does not rescore data.
