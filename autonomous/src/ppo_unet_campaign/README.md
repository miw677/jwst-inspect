# PPO inspection and U-net perception campaign

This package collects the source behind a completed JWST inspection simulation and
its component-segmentation comparison. It provides readable usage guides and small
CPU entry points while preserving the exact scientific implementations and hashes.
It adds a self-contained research package; it does not change the shared Group 3
runtime, default flight configuration or baseline.

Start with the module that matches your task:

| Task | Guide |
|---|---|
| Verify a model bundle or segment an RGB image | [Perception guide](../../docs/ppo_unet_campaign/perception.md) |
| Understand PPO training, the flown controller and semantic feedback | [PPO guide](ppo/README.md) |
| Recompose the presentation from retained flight data | [Presentation guide](ppo/presentation/README.md) |
| Review release identities and component IDs | [Perception contract](../../interface/ppo_unet_campaign/perception-contract.json) |
| Understand the GitLab publication scope | [Publication notes](../../docs/ppo_unet_campaign/publication.md) |

## Check the source without simulation

From the repository root, with Python 3.11 or later:

```sh
python autonomous/src/ppo_unet_campaign/perception/verify_sources.py
python autonomous/src/ppo_unet_campaign/ppo/tools/verify_source.py
python -m unittest discover -s autonomous/src/ppo_unet_campaign/perception/tests -v
```

These checks verify source identities, parse Python and test release-file handling.
They do not load a model, train, render images, launch a mission or access a GPU.
Inference needs the complete external bundle plus PyTorch, NumPy and Pillow.
Presentation needs retained flight inputs, NumPy, Pillow and an existing FFmpeg
executable. Model weights, scene assets, datasets, photos, videos and PDFs are not
stored in this source tree.

## What the demonstration establishes

The frozen PPO actor selects viewpoints and capture/return actions. Classical
motion control and safety execute them using known geometry and simulator state.
U-net supplies predicted component/foreground information; ground truth is used
only for evaluation. Presentation consumes the recorded trace and images.

The updated U-net improves measured component IoU on both a separate fresh-view
evaluation and the completed flight. The renderer gap also widens. The flight has
substantial overlap with development locations, and feedback changed no selected
same-state actions. Successful operation and recognition gains therefore do not
establish causal navigation benefit, PPO superiority or physical transfer. Both
compared renderers use path tracing. The photographic video backdrop is illustrative
and leaves recorded camera observations unchanged.

Historical algorithms are kept byte-for-byte in each module's source catalog. Do
not edit a frozen source, relax a model/scene/gate hash or rerun the consumed test
while continuing to claim its old identity. Follow the guides for the required
external artifacts and the precise scope of the retained results.
