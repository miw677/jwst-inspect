# UNet stability controls

This trainer includes the recipe prerequisite from PR187 head `ef756010d2ef9de8eda5308c72dae6ace8fd937d`. Base main `47474ccad43cffe4907e594fa20eefd34bc83688` lacks the cosine/accumulation/class-weight recipe; do not describe its defaults as the reference baseline. All paths below are supplied through the environment.

## Run contract

| Environment variable | Behavior |
| --- | --- |
| `DATASET`, `SPLITS`, `OUT` | Explicit data, authoritative split file, isolated output directory. |
| `RUN_STAGE=screen`, `FINAL_EVAL_SPLIT=val` | Default: validation only; no test image/label/provenance reads, including audits or frame dumps. Index metadata may discover test file names/counts. |
| `SCREEN_MANIFEST` | JSON `train`/`val` ID arrays; provenance keys allowed. Empty/duplicate/wrong-split/overlapping IDs or a `test` array are rejected. Cannot combine with `TRAIN_FRACTION`. |
| `EMA_DECAY=0` | Disabled by default. Positive values below 1 update a detached copy after successful optimizer steps. |
| `SELECT_WEIGHTS=raw` | Prespecified raw or EMA validation-best weights populate `unet_best.pt`; both views save separate best artifacts when EMA is enabled. |
| `UNET_NORM=batch`, `GN_GROUPS=8` | Default BatchNorm unchanged. `UNET_NORM=group` swaps UNet normalization; GN checkpoints require a GN consumer. |
| `ACCUM_STEPS=1` | Actual microbatch-window denominator, including the final short window. BATCH1 equals sample-mean weighting. Accumulation changes optimizer counts and does not repair BatchNorm statistics. |

EMA averages floating parameters **and floating buffers**, including BatchNorm running means/variances; integer buffers copy raw values. No recalibration or warmup occurs. Raw ACCUM1 training is unchanged by enabling EMA. Validation uses fp32 logits against native labels; only model input is resized. Device integer confusion counts feed the unchanged shared metric summarizer. Core classes are sunshield, mirror and bus; structure is excluded.

For the exploratory launcher use `JWST_REPO`, `JWST_PYTHON`, `DATASET`, `SPLITS`, `OUT`, `SCREEN_MANIFEST`. It requests one user shard, matching the measured 512x288/BATCH1 screen, and sources the official GPU budget helper. It refuses other resolutions/batches. It does not size or launch a native-input full run.

Finalists require the exact full reference: 7038 train/1455 validation/1480 test frame split, split SHA256 `5db78ca4dac899739acae856d61b264964f5f2fabba490ddfa4bf9bba29490fd`, `MODEL=unet EPOCHS=30 BATCH=1 IMG_W=1920 IMG_H=1080 AMP=bf16 LR_SCHEDULE=cosine WARMUP_EPOCHS=1 CLASS_WEIGHTS=median_freq DATASET_SEED=50`, unchanged frames/augmentation. Test evaluation requires explicit `RUN_STAGE=final FINAL_EVAL_SPLIT=test`, full training fraction and no screen manifest. It occurs once after validation checkpoint selection; keep that switch off throughout screening.

## Measured exploratory screen

One shared seed-1 training path, fixed 256 train/64 validation IDs, 512x288 input with native 1920x1080 validation, 30 epochs, BATCH1/ACCUM1, EMA decay 0.99. Compare epochs **11–30** only:

| Core validation mIoU | Raw | EMA |
| --- | ---: | ---: |
| Minimum | 0.48456 | 0.53919 |
| Range | 0.09330 | 0.04871 |
| Mean | 0.54419 | 0.55188 |
| Population standard deviation | 0.02561 | 0.01011 |
| Bus minimum IoU | 0.08871 | 0.15488 |
| Bus mean IoU | 0.18434 | 0.18168 |

EMA improved the observed floor and reduced oscillation; bus mean did not improve. Mean core mIoU increased by 0.00769. This is one exploratory subset/downsampled result, **not full-recipe confirmation or multi-seed evidence**. Test was not evaluated. Source: campaign `screen-stability-summary.json`, derived from `epoch_metrics.jsonl`. Recorded runtime was 209.92 seconds end to end, 7680 optimizer updates, and 0.336 GB peak reserved VRAM; these do not predict native-input resource needs.

## Artifacts and checks

Keep `unet_best.pt`, separate raw/EMA best state dicts, `selection.json`, `run_manifest.json`, `epoch_metrics.jsonl`, `perception_metrics.json`, `throughput.json`, `ckpt_last.pt` and logs. Epoch records include full raw/EMA per-class/core summaries, confusion matrices, LR and optimizer counts. Resume includes model/optimizer/RNG/EMA/scaler state and rejects changed epochs/schedule/subset/norm/EMA/source/data identity. Heartbeats cover training batches; validation is silent. Completed epochs are checkpoint boundaries; partial epochs are discarded on interruption.

`python -m unittest discover -s benchmark/tests -p test_unet_stability.py -v` runs six synthetic CPU software tests: uneven accumulation, exact raw/EMA training parity, EMA buffer/counter semantics, no-test end-to-end screen plus strict inference loading/resume, GroupNorm/fingerprint changes, and device/shared confusion equivalence including ignored/invalid labels. These checks do not score real test data.

Precision qualification: the historical source records `TF32=False` but only explicitly enables backend flags when the knob is true. It therefore inherits the cuDNN default. A fresh Torch2.11+cu128 source probe confirmed CUDA matmul TF32 false, cuDNN TF32 true and benchmark false with no NVIDIA override. Historical validation should not be described as fully TF32-disabled. Frozen checkpoint verification replays the observed backend contract; a final no-TF32 test uses a separate predeclared contract.
