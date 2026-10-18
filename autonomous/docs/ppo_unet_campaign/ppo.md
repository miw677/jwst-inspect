# PPO inspection source

This source-only contribution accompanies the qualified 63-capture JWST simulation. It separates the executed native controller, PPO training collector/update, inspection assessment, semantic-feedback adapter, presentation compositor and reproducibility tools. Checkpoints, images, scene/atlas data, movies, PDFs and credentials are deliberately external.

## Responsibilities and file map

- `native/capsule/code/campaign/task/`: viewpoint/action policy, environment, geometry and image-feature state.
- `native/capsule/code/campaign/native/`: actual native physics runner, physical movement/attitude control and synchronous camera/semantic hook.
- `native/capsule/code/campaign/feedback/`: RGB/depth detail proxy and fixed quality rules.
- `native/capsule/code/source/`: native scene, physics, collision and geometry support.
- `native/capsule/work/ppo-unet-integration-20h/ppo/semantic-adapter/`: conservative predicted-foreground support. Ground truth and renderer labels never enter the controller.
- `training/`: byte-pinned executed collector, generalized advantage estimation / clipped PPO update and its complete local Python import closure.
- `presentation/`: documented CPU-only movie composition from recorded trace and retained camera predictions. Its backdrop is illustrative; it does not change observations or inspection credit.
- `tools/verify_source.py`: standard-library source hash and syntax verification, with no model, simulator or network execution.

The `native/capsule` and `training` scientific implementations are kept byte-for-byte, rather than reformatted after the experiment. Organization, documentation and presentation entry points are the cleanup. `SOURCE_MAP.json` records logical paths and original hashes; the local integration manifest additionally pins publish destinations. U-net model/preprocessing code belongs to the separate perception contribution.

## What was trained and what flew

The selected PPO checkpoint is SHA256 `5ef0bfa87c957cf8e1d98958e0cac323424f398635dd88279bad4c3b874d70e8`. It follows 32 fresh updates / 24,576 collected decisions on a cached actual RGB/depth approximation, with earlier image-PPO and imitation/recovery work as its warm start. This is not training from scratch, native-physics training throughout, or camera-only navigation.

PPO selects inspection viewpoints, captures/revisits and return actions. A separate physical controller executes motion using known geometry and ideal simulator state. The demonstrated flight ran the saved PPO on CPU and perception on CUDA FP32, with no executed-action substitutions. It completed 63 captures / 127 decisions, zero contacts and return within 8.9 cm. Camera feedback changed 105 same-state input vectors but none of the 127 chosen actions; no navigation benefit is established.

The U-net weights used during that flight are SHA256 `5eb346a8df1013a319d7eacef62c4b02be38e2f34e4b2688d80098dd29753dee`, manifest `626e3f3920924b360b56d0a353a79e40abdc5fe6276767bcd09a669cdc9ccce9`. Historical relative model-folder names are not model identity; hashes determine the executed model. Models are excluded from Git.

## Verify and reproduce

From this source directory:

```text
python -B tools/verify_source.py
python -B presentation/compose.py --help
```

The source verifier needs only Python 3.11 or later. It parses all Python files and verifies their checked-in hashes without importing Isaac Sim, Torch or CUDA. Presentation needs NumPy, Pillow and an existing FFmpeg executable; its CLI takes explicit paths to a retained packet, canonical mesh/metadata, material textures and a fresh output folder. See `presentation/README.md` for the exact recorded-input command and optional licensed photographic background. No raw image or sky photograph is committed.

For a new native mission, restore the complete external runtime from the delivered evidence package, verify its 64-file capsule / 127 scene assets / complete 14-file perception bundle, and follow its `runtime/README.md` and saved scientific argv. Runtime: Isaac Sim6.1 / Kit Python3.12.13, Torch2.11.0+cu128, NumPy2.3.1; original qualification used RTX5090 / driver595.91.07. Never launch the archived expired operational wrapper unchanged. A fresh run needs new paths, actual scene/physics/camera qualification, a bounded resource lease and a new output identity. The source export itself starts no jobs or rentals.

The training collector also requires the original frozen task/cache manifests and RGB/depth assessments, external atlas, starting checkpoint and bound experiment configuration. The included training modules do not recreate those data from source code. Importing or parsing them does not demonstrate training, a new successful flight, numerical parity or physical transfer.

## Limits

Inspection acceptance is a declared external-surface/detail proxy, not defect detection or semantic correctness. The new flight's recognition comparison contains substantial prior-location overlap. Recognition improves while the paired renderer gap widens; the separate 12-view confirmation remains separate. Both RTPT and PT128 are path tracers. One independently visible sample was conservatively uncredited; no unsupported sample was credited. Two earlier startup failures remain in the external evidence.

The old verified63 and fully rehearsed57 deliveries remain immutable. New video presentation changes preserve their exact trace, camera images, masks and scientific scope. Browser policy blocked local-file rehearsal of the newer viewer; source/decode checks are not described as a browser playback pass.
