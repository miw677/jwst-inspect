# A2 actual-launch rejection test

We exercise the prepared Group 1 launcher under Slurm with a fresh nominal render.
The test has a valid control and a deliberately invalid metadata case. It changes
no production launcher, schema or image-quality threshold.

## Procedure

Prepare a private bundle with `prepare_group1_shared_run.py`. Run
`benchmark/tests/run_launch_rejection_smoke.py` inside a GPU Slurm allocation with
`--config <bundle>/group1_smoke.yaml`, a fresh `--report <scratch>/result.json`, and
`--fault none` for the valid control or `--fault missing-frame-id` for the rejection.
Do not set a resume run ID. Test outputs and reports must remain in our scratch.

The harness calls the real launcher and delegates every subprocess to the real
implementation, including the `srun` container render and both validators. A
test-only wrapper runs after rendering returns successfully. It verifies that the
fresh output passes schema validation before removing `frame_id` from its first
frame record. The original record and before/after hashes are saved separately.
It never edits existing datasets or changes a return code supplied by a subprocess.

The rejection is successful only when nominal validation passes, schema validation
fails specifically because that required field is missing, and the actual launcher
records a failed run and raises an error. We preserve exit code 1 for this expected
negative case, so Slurm shows FAILED while the separate test receipt says pass.
Unexpected errors return 2 and do not count as successful rejection. The control
must finish with nominal and schema success and no launcher exception.

## Acceptance scope

This proves rejection for the tested nominal Group 1 output profile. It does not
prove the expanded A3 sensor/temporal contract, RGB acceptance or repeatability.
The full-output profile still needs the accountable A2 owner to confirm it matches
the deadline requirement. A1 acceptance is already confirmed by Crystal; A3a and
A3b will be handled in separate PRs.

## Recorded execution

Both test receipts pass on the prepared PR44 runtime at `1151810`:

| Job | Injected fault | Renderer / nominal / schema exits | Slurm result | Test verdict |
|---|---|---|---|---|
| 5951 | None, valid one-frame control | 0 / 0 / 0 | COMPLETED, 0:0 | Pass |
| 5952 | Remove required `frame_id` after a valid fresh render | 0 / 0 / 1 | FAILED, 1:0 (expected) | Pass |

Both fresh outputs passed schema validation before any fault. The negative
receipt records exactly one schema failure, identifying `frame_0000.json` and
`frame_id` as required. The real launcher wrote status `fail` and raised
`RuntimeError: Incomplete or invalid run`.

The control took 8m36s with a prolonged CPU-active initialization while the RGB
study was running. It completed without cancellation or a retry. The negative
job took 59s. This is acceptance evidence, not a throughput benchmark.

Receipts, original/modified records, complete one-frame test outputs, source
snapshot, hashes and logs are retained under
`/data/groups/benchmark/runs/rgb_a2_20260920T223604Z`.
The summary and RGB study are indexed in [fresh RGB and A2 execution](rgb_200_and_a2_run.md).
