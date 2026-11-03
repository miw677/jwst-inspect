# Full confirmation reporter

`report_full_confirmation.py` is prepared and CPU fixture-tested. No actual full-run
archive has been analyzed by this workstream, no model has been selected, and no
dataset/test payload has been opened. The live trainer is unchanged.

After the owner retains a terminal run and `verify_full_recovery.py` verifies its
local archive, invoke from the campaign directory (Python needs matplotlib):

```text
python trainer/report_full_confirmation.py \
  --verified trainer/full-evidence/full-bn-ema-seed1-001-v1.verified.json \
  --archives downloads \
  --policy selection-policy/predeclared-master-plan.md \
  --policy-snapshot selection-policy/snapshot.json \
  --output trainer/full-report-bn-001
```

For a later combined report, add another `--verified` for
`full-gn-seed1-001-v1.verified.json` and choose a new output directory. Either full
seed1 unit may be reported alone; the other is explicitly pending evidence.
“Pending” means no verified completed archive was supplied, not a live-job status
query. Seed 2/3 units require a later explicit extension; they are currently refused.

The CLI refuses existing output. It verifies inputs before creating the output
directory. Outputs are `full_confirmation.json`, `epochs.csv`, `late_window.csv`,
`report.md`, and unsmoothed `epoch_curves.png`/`.pdf`. JSON and CSV contain exact
stored/derived values; Markdown rounds to six decimals. Fixed inputs produce
deterministic outputs in a fixed Python/matplotlib environment. Plots show core
and bus over all 30 epochs and the fixed 11–30 window, without pending placeholders.

The verifier requires exact 7038 TRAIN / 1455 VAL, all 30 epochs, native 1920×1080 input,
dataset seed 50 / model seed 1, RT Group2, batch 1 / ACCUM1, LR 0.001 cosine / warmup 1,
median-frequency weights from 300 TRAIN frames, no augmentation, bf16 training,
channels-last model, no resume, validation-only completion, and exact published
frame IDs. `RUN_STAGE=screen` is the pinned source's authorization mode even for
full confirmations; subset screens are rejected by full IDs/counts/resolution
and the empty screen-manifest requirement.

Source pins are trainer
`5b7dab53b58d1e60bfb8794ba29d5179876e83899ead76a74fb111acbf564310`,
metrics `ca0274b8654876d510a3ac5f8b9a0e5533d96f3c2f9a59603f55298fd33655d9`,
aliases `06151e6a215797bfd628a93179955749248dfdd1346bc51f069c043aca58b852`,
v1 semantic contract `58feaa1e7f8aa4f2cd492dcc7df38e5661e5e09b466c7dc8f888cd89d34ed2f0`,
and splits `5db78ca4dac899739acae856d61b264964f5f2fabba490ddfa4bf9bba29490fd`.
The trainer declares PR187 prerequisite
`ef756010d2ef9de8eda5308c72dae6ace8fd937d`. Every archive member is size/hash-checked,
including opaque checkpoint bytes. Archive code is never executed, checkpoints
are never deserialized, and no archive images/arrays are accepted or extracted.
Receipts preserve owned custody, not an independent custodian seal or author
authentication. Hash integrity does not independently establish historical truth.

A small independent arithmetic verifier checks all logged per-class summaries,
core/all-object means, background IoU, pixel accuracy and selection score against
each 10×10 integer confusion. It implements shared metrics semantics: truth rows,
prediction columns; union-zero classes omitted; FP-only classes scored at zero;
background excluded from object means. Counts/support are exact, ratio tolerance
is absolute 1e-12, and rounded epoch headlines are checked separately. JSONL and
throughput histories, optimizer/EMA counters, raw selection bookkeeping and final
raw validation summaries must agree. Valid pixels may be below native pixel
count because of ignored labels; GT row supports must match exactly across every
epoch/view and supplied BN/GN run. Equal support does not prove per-pixel GT
identity; frozen frame/source hashes and run provenance remain essential.

Late statistics are minimum, maximum, range, mean and **population** SD over
epochs 11–30, plus bus minimum/mean. Raw+EMA comparisons share one training path;
same-seed GN comparisons verify recipe/split/source/weights/support parity.
Across-epoch SD includes learning trends and is not across-seed uncertainty.
No confidence interval, automatic winner, promotion, checkpoint replay proof or
final-test result is inferred. Existing earliest-max checkpoint bookkeeping uses
epochs1–30 and is distinct from the recipe stability window. Checkpoint hashes
identify retained files without claiming their tensors match a logged epoch;
the separate exact validation replay/freezer establishes that binding.

Interpretation is bound to policy SHA256
`70b404eebcf46cd43d7d44c3a8bd5aa8d13d4f1cddcaff44fa8666716709b6bd`, captured
2026-10-17 04:09:57 UTC while confirmations were incomplete. Review minimum/spread,
mean and bus jointly; the 0.01 absolute late-mean-loss tolerance versus paired raw
is provisional. The reporter emits descriptive signed deltas and no decision.

Precision qualification is explicit: validation follows the source fp32 path
without AMP. Nominal `TF32=0` left matmul allowance false, cuDNN allowance true,
benchmark false in hash-bound fresh Torch2.11.0+cu128/CUDA12.8 probes. These are
not live-process instrumentation or proof that individual convolutions used
TF32. Model channels-last and default-collate contiguous NCHW input are separate
contracts. Future final-test evaluation disables both TF32 flags under its own
freeze and must not be substituted into validation selection.

Run software tests with:

```text
python -B -m unittest discover -s trainer -p test_full_confirmation_report.py -v
```

Fixtures contain synthetic full-sized ID tables and small hand-constructed
confusions, with the canonical metrics module as an independent oracle. They use
opaque fake checkpoint bytes, not models/data. Test-only monkeypatches replace
synthetic source/split hash pins; there is no production CLI bypass. Tests cover
known late statistics, absent/FP-only classes, allowed ignored pixels, complete
BN-only/GN-only/combined reports, outer/member corruption, pinned-source changes,
subset/partial/wrong-recipe rejection, wrong metric/support, wrong policy,
unverified receipt, unsafe/image members, fresh output and byte-identical JSON,
CSV, Markdown, PNG and PDF. Any retained visual QA fixture is prominently marked
“SYNTHETIC SOFTWARE FIXTURE — NOT RESULTS.”
