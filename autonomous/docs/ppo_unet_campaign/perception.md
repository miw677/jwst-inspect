# U-net perception tools

These modules provide component segmentation, release-integrity checks and a small
viewer for completed evaluation results. The repository contains source code and
stable contracts. Model weights, images, training outputs and videos are separate
retained artifacts.

The code is organized under `autonomous/src/ppo_unet_campaign/perception/`:

| Module | What it does |
|---|---|
| `bundle_tools.py` | Verifies a complete external model bundle and delegates inference to its pinned CLI |
| `evidence_summary.py` | Displays a hash-pinned completed results file without recomputing scores |
| `verify_sources.py` | Checks that the historical research files match their recorded source hashes |
| `frozen/portable/` | Exact model constructor, inference implementation and CLI used by the release |
| `frozen/full_training/` | Training, validation replay, model freeze, one-time test and reporting tools |
| `frozen/native_adaptation/` | The executed adaptation runner and same-flight evaluation controller |
| `frozen/replay/` | Camera-matched rendering, segmentation scoring, lighting checks and evaluation gates |

## Quick start

Python 3.11 or later is required. Source and bundle byte verification use only the
standard library. Inference additionally requires PyTorch, NumPy and Pillow already
installed in the chosen environment. These tools do not download dependencies,
weights or data.

From the repository root, check the source and run the small CPU-only tests:

```sh
python autonomous/src/ppo_unet_campaign/perception/verify_sources.py
python -m unittest discover -s autonomous/src/ppo_unet_campaign/perception/tests -v
```

Obtain the complete approved model archive from the authorized artifact owner or
custodian. Its retained location and identities are listed below. After extracting
it into an empty artifact directory, keep the complete `bundle/` subtree together:

```sh
python autonomous/src/ppo_unet_campaign/perception/bundle_tools.py verify \
  --bundle /path/to/complete/bundle

python autonomous/src/ppo_unet_campaign/perception/bundle_tools.py infer \
  --bundle /path/to/complete/bundle \
  --image /path/to/RGB.png --output /path/to/NEW-output --device cpu
```

Verification checks bytes; it does not load tensors or establish numerical parity.
Inference executes the external bundle's own hash-checked CLI. Existing output
paths are refused. Outputs are `component_ids.png` and `observation.json`, including
input/output hashes, model and manifest identities, dimensions, class counts and
runtime. `--device cuda` requires a separately authorized owned CUDA environment;
no GPU work is needed for source verification.

For an already loaded application, the complete bundle exposes
`Segmenter(manifest_path, manifest_sha256, device).observe(rgb)`. The input is a
nonempty `H × W × 3` NumPy uint8 RGB array. The result contains native-resolution
class IDs, counts and provenance. No trainer, ground truth, geometry or policy
state enters the portable inference API.

All eight manifest members are mandatory: weights, historical trainer source,
taxonomy, selection record, model code, inference code, CLI and parity record.
Copying only the weights and Python entry point is insufficient. In particular,
do not substitute a current trainer for `provenance/trainer_source.py`; that file
is the specific historical source named by the manifest.

## Input and output contract

The stable contract is
`autonomous/interface/ppo_unet_campaign/perception-contract.json`. It defines the
ten component IDs and the approved architecture and file identities.

Preprocessing is fixed: RGB is resized to 1,920 × 1,080 using PIL's default RGB
bicubic interpolation, converted to float32 and divided by 255. The HWC-derived
NCHW tensor layout is preserved. Automatic mixed precision and TF32 are disabled.
Logits are resized to the source image dimensions using bilinear interpolation
with `align_corners=False`, then argmax produces IDs 0–9. ID 255 is reserved for
ignored ground-truth pixels and is never a model prediction. These settings are
part of the model contract, not per-image tuning options.

Recorded environments include PyTorch 2.11.0+cu128, NumPy 2.3.1 and Pillow 12.3 for
CUDA research; and PyTorch 2.7.1+cpu, NumPy 1.26.4 and Pillow 12.2 for portable CPU
verification. Exact Python, Isaac, container and driver versions are in retained
run manifests. CPU and CUDA synthetic CLI checks at full input resolution passed
during the campaign. A different runtime is not assumed numerically identical.
The source-wrap checks do not repeat inference.

## Reading completed results

Use a retained `ACTUAL-RESULTS.json` and its externally recorded SHA256:

```sh
python autonomous/src/ppo_unet_campaign/perception/evidence_summary.py \
  --results /path/to/ACTUAL-RESULTS.json --sha256 EXTERNAL-RESULT-SHA256
```

The command prints stored measurements and their scope. It does not score pixels,
run inference, render views, select a model or qualify a flight.

Core intersection-over-union (IoU) is the macro mean of mirror, sunshield and bus
IoUs calculated from pooled integer confusion matrices. Rows are ground truth,
columns are predictions, and ground-truth ID 255 is ignored. This differs from
pixel accuracy and from averaging per-image IoUs. Bus IoU is reported separately.

The rendering comparison uses real-time path tracing (RTPT) and path tracing at
128 samples (PT128). Both are path tracers. The signed renderer gap is RTPT minus
PT128 on the same cameras and reference labels.

## Results and limits

The updated model was selected at development epoch 19, before fresh evaluation.
Three studies have different scopes:

- **Training stability:** matched runs used 7,038 training images, 1,455 validation
  images and 30 epochs. Group normalization with eight groups (GN8) reduced late
  validation fluctuations relative to batch normalization (BN). This GN8 model
  had lower flight-image accuracy than the earlier legacy model; it is separate
  from the updated native-appearance model.
- **Fresh-view confirmation:** 12 location groups were selected using geometry
  before new images, labels or scores. Previous-to-updated core IoU increased
  from 0.328 to 0.461 in RTPT and 0.412 to 0.633 in PT128. Bus IoU increased from
  0.161 to 0.348 and 0.170 to 0.358 respectively. Both declared accuracy gates
  passed. This is a same-object simulator evaluation, not an unseen-object study.
- **Completed flight:** all 63 actual captures were included. Core IoU increased
  from 0.490 to 0.613 and bus IoU from 0.156 to 0.338. Updated predictions are the
  exact cached masks deployed during the flight; the previous model was inferred
  once on each retained RGB image. Locations overlap prior data: 40 training,
  eight development-only, one fresh-view, 12 other consumed and two disjoint.
  This is descriptive evidence from one flight, not a wholly untouched test.

Accuracy improves while the renderer gap widens: its signed value changes from
−0.031 to −0.084 on the flight comparison and −0.085 to −0.172 on fresh views.
Do not claim general renderer-gap closure, literal raster comparison or physical
transfer. Reference labels are simulator-derived, not physical hand annotations.
Additional optimization and appearance correction were not causally isolated.

The native flight completed with zero contacts and an 8.9 cm return error. It uses
a frozen PPO actor with classical motion control, safety and known geometry/state.
Successful operation does not establish camera-only navigation, complete surface
inspection, causal control improvement or PPO superiority. Geometry qualification
found zero unsupported credited samples and one independently visible but
uncredited sunshield sample; cross-backend visibility masks were not identical.
Ground truth never enters the actor or foreground gate.

## Reproduction and provenance

`SOURCE-CATALOG.json` maps all 25 frozen files to original campaign paths, sizes
and SHA256 hashes. Their bytes are preserved; reformatting them would invalidate
recorded scientific source pins. The new readable wrappers do not change the
architecture, preprocessing, recipe, data splits or measured results.

Historical training and replay require the matching retained data, source/config,
pose/split and runtime identities. The frozen native runner keeps its historical
isolated container layout; it is an exact research source, not a generic launcher
for today's filesystem. Restore the declared artifact layout only for a separately
authorized reproduction. The paired scorer accepts explicit input and gate paths;
do not relax its guards to accommodate an incomplete deployment.

The native adaptation used 50 training viewpoints and 12 development viewpoints,
with both rendering modes. Initialization, loss and preprocessing stayed fixed;
BN statistics were frozen. Training used batch size 1, AdamW with learning rate
and weight decay of 0.0001, seed 50, at most 20 epochs and patience 5. Selection
used development ranking only. Each mode had to gain at least 0.02 absolute core
IoU with no bus regression. The model and complete bundle froze before fresh
views were opened. All 20 checkpoints, protocols, metrics and learning curves
remain retained.

Historical full-training reproduction is documented in the frozen
`unet_stability.md` and `frozen_test_protocol.md`. Validation replay and a model
freeze preceded the once-only 1,480-image TEST. **Do not rerun that consumed TEST.**
Population standard deviation across epochs is distinct from sample standard
deviation across seeds; the repeatability run did not change the frozen primary.

| Item | Immutable identity or retained location |
|---|---|
| Updated weights | `5eb346a8df1013a319d7eacef62c4b02be38e2f34e4b2688d80098dd29753dee` |
| Complete bundle manifest | `626e3f3920924b360b56d0a353a79e40abdc5fe6276767bcd09a669cdc9ccce9` |
| Complete bundle archive | `699f901350b6de8eb19f31d8aa541181ba317327395c4cbbe3b3157e36b94ae0` |
| Model archive name | `portable-native020-001.tar.gz` |
| Bundle, checkpoints and fresh-view evidence | `native-development-and-fresh12-028/` |
| Full flight replay evidence and image/metric joins | `qualified-native63-perception-040/` |
| Final report, log and resource handoff | `qualified-native63-closeout-045/` |

Retained sets are under
`/data/scratch/ccoffrant/ppo-unet-integration-20h/retained/`. Owned retention is not
canonical benchmark deposition; the benchmark writer ACL is a separate custodian
dependency. Git does not carry weights, images, run results, parity receipts,
checkpoints, videos or PDFs. The final source/image/metric join binds every capture;
visual examples use fixed chronological first, middle and last indices, rather
than selection by model outcome.

The source tests use temporary synthetic byte fixtures to check missing historical
provenance, tampered files, unsafe paths and incomplete inventories. They do not
consume TEST or access real images. Local duplicate deletion belongs to Root and
requires a retained canonical replacement and a check of final-package references.
