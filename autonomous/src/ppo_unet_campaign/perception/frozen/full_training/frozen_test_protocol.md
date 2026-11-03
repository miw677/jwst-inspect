# Validation freeze and one-time test protocol

These standalone tools consume plain UNet inference state dictionaries. They never resume a run or change its fingerprint. The live trainer remains unchanged at SHA256 `5b7dab53b58d1e60bfb8794ba29d5179876e83899ead76a74fb111acbf564310`. No actual model was selected, no real validation/test payload was read, and no CUDA execution was performed while preparing this implementation.

## Two distinct validation decisions

Recipe stability uses the predeclared **epochs 11–30** minimum, range, mean and population SD, plus bus values. Checkpoint bookkeeping follows the existing trainer: highest core validation mIoU over **epochs 1–30**, with the earliest strictly improving maximum retained. These windows are separate fields in the freeze. Explicit unit IDs and a previously recorded, hashed recipe-selection rule are required; the tools do not choose recipe winners. Supported units are BN raw, BN EMA and GN with eight groups/raw. Core is sunshield, mirror and bus.

Only completed, full-data, 30-epoch native-input runs qualify. The tools check the exact reference split SHA256 `5db78ca4dac899739acae856d61b264964f5f2fabba490ddfa4bf9bba29490fd`, its 7038/1455/1480 counts, exact train/validation filenames, native 1920x1080 input, BATCH1/bf16 training, cosine/warmup/median-frequency/no-augmentation metadata, and unopened test flags. This rejects the exploratory subset/downsampled screens.

## Bind a bare checkpoint to its validation epoch

A bare state dict has no reliable epoch tag. An owner attestation is insufficient. `verify_checkpoint_validation.py` repeats **validation only**, using the checkpoint and the exact frozen source/semantic/preprocessing contract. It derives all 1455 validation IDs directly from the published split metadata and never selects payloads from the test list. It emits a checkpoint-binding record only when the pooled integer confusion matrix exactly equals the logged best epoch/view matrix. A one-count difference fails without a binding or tolerance relaxation. Runtime versions, model memory format, source/split/checkpoint/log hashes and the full confusion are retained.

The trained **model**'s `channels_last` setting is preserved because reconstructing contiguous weights can change fp32 kernels and tie decisions. The **input batch** remains contiguous NCHW: source `SegDS` returns a noncontiguous CHW sample, then DataLoader `default_collate` performs `torch.stack` before `evaluate()` calls `x.to(device)`. The standalone scorer explicitly stacks its batch1 sample to match that source layout. It does not use the HWC-derived `permute(...)[None]` strides of the separate paired-development evaluator; that evaluator and its declared contract remain unchanged.

Both phases use CUDA, float32, no AMP, the exact PIL RGB conversion/default resize then `np.asarray(...).astype(np.float32)/255.0` path and untouched native GT. Their backend contracts are deliberately separate. Historical validation replay explicitly uses CUDA matmul TF32 **false**, cuDNN TF32 **true**, benchmark **false**, matching the fresh source/backend probe with the nominal recipe knob `TF32=False`. The one-time final test explicitly sets **both** TF32 flags false. The final-test precision policy is fixed before test use; it is a documented numerical difference from historical validation, not an exact replay claim. Runtime library/GPU identity is compared separately from these backend flags.

Strict semantic checks reject unknown tokens, ambiguous families and unmapped mask colors. Any permitted parent-only token such as `jwst` must be listed explicitly in the reviewed declaration; it cannot silently create background. `NVIDIA_TF32_OVERRIDE` must remain unset, matching the probe; another override fails before payload reads.

## Files and invocation

Stage the four tools together on one evaluation host, plus selected checkpoints, completed run metadata and pinned trainer/metrics/alias/semantic sources. Intended repository locations are `benchmark/src/perception/` for the four modules, `benchmark/tests/test_frozen_test.py` for the tests, and `benchmark/docs/frozen_test_protocol.md` for this guide. The test adds that source directory conditionally and also runs from the standalone campaign tool folder. Create parent directories before freezing. Inject all paths; no user-specific paths are built into these scripts.

`prepare_validation_declaration.py --spec SPEC.json --output PLAN.json` prepares bindings for an **explicit** unit list. `SPEC.json` contains:

```json
{
  "policy_record": "/ABS/predeclared-validation-selection.md",
  "recipe_rule": "Exact previously recorded validation-only recipe selection rule",
  "sources": {
    "trainer": "/ABS/repo/benchmark/src/perception/perception_baseline.py",
    "metrics": "/ABS/repo/benchmark/src/perception/metrics.py",
    "aliases": "/ABS/repo/benchmark/interface/class_alias_map.json",
    "contract": "/ABS/semantic_labels_v1.json"
  },
  "data": {"dataset_root": "/ABS/frozen-dataset", "splits": "/ABS/splits.json"},
  "allowed_parent_tokens": ["jwst"],
  "units": [{
    "unit_id": "bn-raw", "run_id": "EXPLICIT-COMPLETED-RUN", "seed": 1,
    "normalization": "batch", "view": "raw", "gn_groups": 8, "channels_last": true,
    "output": "/ABS/fresh-test-bn-raw",
    "checkpoint": "/ABS/run/unet_best_raw.pt",
    "run_manifest": "/ABS/run/run_manifest.json",
    "throughput": "/ABS/run/throughput.json",
    "perception_metrics": "/ABS/run/perception_metrics.json",
    "training_log": "/ABS/run/training.log",
    "backend_probe": "/ABS/backend-default-probe.json",
    "validation_log": "/ABS/run/epoch_metrics.jsonl",
    "checkpoint_binding": "/ABS/fresh-bn-raw-validation-binding.json"
  }]
}
```

Repeat unit records only for the explicitly selected BN EMA (`view=ema`, checkpoint `unet_best_ema.pt`) or GN8 (`normalization=group`, `view=raw`) units. The prepared plan computes validation-best epoch bookkeeping and prints a SHA anchor; this is not a recipe choice.

1. Run `verify_checkpoint_validation.py --plan PLAN.json --plan-sha256 SHA --unit UNIT` for each declared unit inside its owned CUDA allocation. A verification attempt is recorded. Repeating validation is allowed using a fresh explicit verification-record path; a successful binding is never overwritten.
2. Re-run declaration preparation to a **new** plan filename so it includes the successful binding hashes. Inspect that concrete plan and the original policy record.
3. Run `freeze_validation.py --declaration FINAL-PLAN.json --output FREEZE.json`. It creates the file exclusively, fsyncs it, marks it read-only and prints its SHA256. Retain that hash independently. It binds source, verifier/evaluator code, split, taxonomy, preprocessing, views, checkpoint hashes, separate observed-validation/final-test backend contracts, validation evidence and canonical outputs. `dataset_seed=50` is checked in the actual `perception_metrics.json`, where the source writes it; it is not invented in throughput. LR 0.001 and ACCUM1 are checked in throughput, GN groups8 in the run manifest, and the sampled class-weight frame count300 in the hashed source training log.
4. Run `evaluate_frozen_test.py --freeze FREEZE.json --freeze-sha256 SHA --unit UNIT` once per selected unit in an owned CUDA allocation. There is no output override and no CPU/scientific dry-run mode. Torch/NumPy/Pillow/CUDA/GPU identity must match the exact validation replay; final-test backend flags are independently asserted and recorded. Missing freeze, changed hashes and an existing output/receipt fail before dataset reads.

The test evaluator exclusively creates the frozen output directory and a durable consumed receipt **before the first test payload read**. It opens each RGB, GT and label file once for that unit, records payload hashes at first use, and scores each of the 1480 fixed test IDs in a single pass. Shared device confusion counts feed the unchanged shared per-class/core metric summarizer. It writes per-frame metadata, pooled `test_metrics.json` and a completed receipt. An exception leaves a failed/consumed receipt; there is no automatic test retry or cleanup path. Do not delete consumed outputs or create replacement freezes to repeat test selection.

## Verification and limits

`test_frozen_test.py` uses only generated metadata and small synthetic images/masks. It checks missing freeze, wrong checkpoint SHA, changed freeze anchor, repeated output, selected-epoch inconsistency, exact confusion mismatch, strict taxonomy/color failure, CUDA refusal before data reads, validation-only ID routing, and bit-exact RGB/dtype/stride/native-GT parity against the actual source `SegDS` plus default DataLoader collation. The latter covers native-size and resized RGB, RGBA and grayscale inputs; no real data is read. The fixture substitutes the reference-split constant only inside the software test; production exposes no override.

Actual CUDA validation replay remains necessary. Source `configure_device()` enables TF32 when requested but does not explicitly disable backend flags for `TF32=False`. The fresh Torch2.11+cu128 worker probe confirmed matmul false/cuDNN true/benchmark false before and after that source call, with no NVIDIA override. The hashed probe is required per unit and must match trainer SHA and replay runtime. Replay follows those observed settings; final test follows its separately frozen all-false backend flags. Do not change the live trainer or relax equality. Other intentional stricter differences are rejection of unknown/ambiguous labels or unmapped colors that the source could send to background or resolve by its fallback policy.

Exact confusion replay may fail across PyTorch/cuDNN/runtime/kernel differences; a mismatch must be reported and investigated using validation, never relaxed because of a test score. Matching aggregate confusion strongly checks the recorded checkpoint behavior but is not a unique cryptographic proof of its original training epoch. The immutable anchor is tamper-evident, not protection against a host owner who deliberately rewrites files or deletes receipts; retain freeze hashes and outputs in protected campaign custody. Test payload hashes are recorded on first use rather than pre-reading test files. Dataset release identity therefore also relies on the reviewed frozen root and authoritative release/split provenance. These tools do not make an R2P, PPO superiority or physical transfer claim.
