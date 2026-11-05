# Model card: scene v2 DeepLabV3-R50 pilot (`scene_v2_deeplab_20261015`)

Development-only Tier 2 component-segmentation model for the Group 3 inference adapter. It is the
"best available" v2 model under D-cseo-008, not a v2 release acceptance, and it is the licensed-pretrained
pilot that E2 of the CPA asks for. Tier 1 (the from-scratch UNet) is reported separately and must not be
compared with it in one claim (alignment G2 plan, Tier 1 vs Tier 2 kept separate).

## What it is

| | |
| --- | --- |
| Network | torchvision DeepLabV3-ResNet50, ASPP image-pool BatchNorm replaced by GroupNorm(32); output stride 8; logits upsampled to the input inside torchvision |
| Backbone init | shared ImageNet ResNet-50 (`resnet50-0676ba61.pth`, SHA-256 `0676ba61…fb8a`), checked before use, no download; head and classifier from scratch |
| Input | one RGB frame, HxWx3 uint8, native 1920x1080 (other sizes are bilinearly resized to 1920x1080 for inference and the mask is returned at the input size); values scaled to [0, 1], no mean/std normalisation |
| Output | 9-class logits over `semantic_labels_v1.json` (group2 taxonomy, digest `58feaa1e7f8a`): background, mirror, structure, sunshield, bus, solar_array, antenna, sensor, mli |
| Core classes | sunshield, mirror, bus (headline mIoU_core) |
| Checkpoint file | `frozen/seed_<k>_checkpoint/unet_best.pt` (the trainer names every best checkpoint this way), full-network state dict, ~159 MB |
| Latency | 44 to 48 ms per 1920x1080 frame, bf16 autocast, one GPU shard (32-frame timing in each seed's `throughput.json`) |

## Recipe (identical for the three seeds)

30 epochs, batch 1, AdamW lr 1e-3 cosine schedule with 1 warm-up epoch, median-frequency class weights
(background weight 0.1), no augmentation, bf16 autocast, channels-last, TF32 off. Checkpoint selection by
maximum validation mIoU_core. Trained on the scene v2 10K candidate at 1920x1080 RT with the D-chuang-010
split membership (7,038 / 1,455 / 1,480 frames; the 27 nominal-failing frames of that split are excluded).
The data-size curve on this recipe is flat (D-cseo-009): half the frames give the same floor.

## Scores on the 1,480-frame test split

| Seed | mIoU_core | 95% CI | mIoU_all | best val core | sunshield | mirror | bus | solar_array | antenna | sensor | mli |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1 (recommended) | 0.841 | 0.834–0.848 | 0.618 | 0.844 | 0.837 | 0.949 | 0.738 | 0.390 | 0.243 | 0.218 | 0.738 |
| 2 | 0.806 | 0.799–0.812 | 0.531 | 0.806 | 0.763 | 0.968 | 0.686 | 0.064 | 0.106 | 0.157 | 0.664 |
| 3 | 0.801 | 0.794–0.807 | 0.474 | 0.800 | 0.785 | 0.963 | 0.655 | 0.095 | 0.104 | 0.135 | 0.238 |
| mean (sd) | 0.816 (0.022) | | 0.541 (0.073) | | | | | | | | |

Seed 1 is recommended because it has the highest best-validation mIoU_core; test scores did not select it.
Core classes clear the 0.60 perception floor on every seed. The non-core classes do not.

## Known limitations (read before using any output)

- **Hot-side components are unlit in nearly every frame.** Labelled pixels with max RGB < 12/255 on the test
  split: antenna 95%, sensor 100%, solar_array 100%, bus 87%, sunshield 58%, mirror 33%. Predictions for
  antenna, sensor and solar_array are therefore pose-and-context guesses, not observations of the component;
  solar_array precision is 0.90 but recall is below 0.10. Treat these three families as unsupported until
  the lighting fix from Group 1 lands and E1 settles how unobservable classes are scored (G2-26).
- **Seed instability.** Seeds 2 and 3 oscillate after epoch 10 (validation dips to 0.21 and 0.23) and seed 3
  loses mli (IoU 0.238, precision 0.26). Use the per-seed scores, not the mean, when choosing a checkpoint.
- **Rear-low views are under-represented** (elevation -40 to -20 deg with |azimuth| > 135 deg: 12 to 18 train
  frames per bin against about 98 for a uniform bin) and every class collapses there
  (records/g2_v2_coverage_report_14891).
- **No light or material randomisation** in the training data (`lights: {}`, authored materials preserved on
  all frames). Expect brittleness under any lighting change.
- Confidence is the softmax maximum, `uncalibrated_model_score`, not a probability.
- Scored with the frozen B6 development scorer only: no family-held-out evaluation, no anomaly or mission
  protocol, no Roman frames (G2-25 quarantine; do not run this model on Roman renders).

## Loading

```python
from observation_adapter import PerceptionAdapter          # benchmark/src/perception
adapter = PerceptionAdapter("<package root>", seed=1)       # reads model=deeplabv3_r50 and the checkpoint pin from release.json
obs = adapter.observe(rgb_uint8_hxwx3, image_id="rgb_rt_0042", acquired_at=t_capture, include_mask=True)
```

`obs["model"]` is `deeplabv3_r50`, `obs["model_id"]` is `g2-06-deeplabv3-r50-group2-rt-seed1`, `obs["model_revision"]`
is `scene_v2_deeplab_20261015:<12-char checkpoint sha>`, and the full `checkpoint_sha256` travels in every
observation. Dependencies: torch, torchvision (the trainer's versions are recorded in each `throughput.json`
environment), numpy, Pillow; the shared `jwst-base` environment on the workstation has them.

## Provenance

`release.json` pins (SHA-256 and bytes) the three checkpoints, their metrics and throughput records, the
scoring profile, semantic contract, class alias map, dataset schema, split file, and the trainer and scorer at
the training commit. `MANIFEST.sha256` covers every file in the package. Seeds 2 and 3 come from
records/g2_v2_required_15195 (job 15195); seed 1 from records/g2_v2_recipe_13725_13875 (job 13875, the recipe
sweep that selected this recipe, D-cseo-007). The `dataset` entry is a link to the shared v2 candidate delivery.
Decisions: D-cseo-007 (recipe), D-cseo-008 (best available), D-cseo-009 (data-size curve), D-cseo-010 (this package).
