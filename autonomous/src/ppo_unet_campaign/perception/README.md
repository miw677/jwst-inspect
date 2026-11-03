# Frozen U-net campaign source

Start with the [usage and reproducibility guide](../../../docs/ppo_unet_campaign/perception.md).
The [stable release contract](../../../interface/ppo_unet_campaign/perception-contract.json)
identifies the selected model and complete external bundle. Git contains source and
contracts; checkpoints, images, logs and run results remain in retained artifact sets.

From the repository root, these checks use only Python 3.11+ and the standard library:

```sh
python autonomous/src/ppo_unet_campaign/perception/verify_sources.py
python -m unittest discover -s autonomous/src/ppo_unet_campaign/perception/tests -v
python autonomous/src/ppo_unet_campaign/perception/bundle_tools.py verify --bundle /path/to/complete/bundle
```

The first command validates all 25 byte-preserved historical source files. The third
validates all eight manifest members without loading tensors or running inference.
No command downloads artifacts, launches training or uses a GPU.

`frozen/` preserves the algorithms that produced the research. Their hashes are
scientific inputs: reformatting them would invalidate the recorded source pins.
The readable entry points around them are new, small, CPU-only orchestration tools.
They do not alter the architecture, preprocessing, training, class mapping or scores.
