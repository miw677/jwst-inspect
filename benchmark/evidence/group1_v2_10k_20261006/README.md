# Group 2: 10K dataset generation and recovery using the Group 1 v2 scene

## Review status

Draft progress report. Generation is complete, but dataset acceptance
remains FAIL. Retained evidence intake remains pending. Crystal independently
confirmed access to four sampled RT/PT pairs, metadata and checkpoints.

This evidence-only branch does not include the production integration
code changes. The executed source commit is `bd039e6ea722d8144106d7856c63c3af35a2f6f8`.

Group 2 / Benchmark performed dataset generation, recovery and validation using the Group 1 v2 USD scene. Historical run IDs, directory names and job names containing `group1` or `g1` are retained as provenance; they do not identify the dataset-producing team.

## Run identity

- Run ID: `run_bd039e6_v2_w2_10k_20261005T132257Z`
- Experiment ID: `scene_check_9993c758957a`
- Scene: Group1 v2
- Frames: 10,000 at 1920 x 1080; seed 50
- Capture: viewport RT/PT
- PT: 128 samples per pixel, denoiser off, max bounces 4
- Advanced material randomization: off
- Execution: two workers, six GPU slices, chunk size 128
- GPU jobs: 10842, 11019, 11173
- Final CPU job: 11174

## Findings

| Check | Result |
| --- | --- |
| Final checkpoint verification | 10,000/10,000; no incomplete frames |
| Refined bbox outputs | 10,000/10,000 |
| Schema v2 validation | PASS |
| Nominal validation | FAIL: 193 unique frames, 1.93% |
| Reported nominal failure category | RT RGB below the inherited 0.5% content floor |
| Other reported failure categories | None |
| Overall launch result | FAIL, preserved |

The nominal validator stops subsequent checks for each affected frame
after the RT failure. No additional reported failure does not establish
that those 193 frames passed the remaining nominal checks.
No frames were removed to change the outcome.

## Interruption and recovery

| GPU job | Retained verified frames at milestone | Outcome |
| --- | ---: | --- |
| 10842 | 2,634 | Requeued attempt failed because the pinned container was unavailable |
| 11019 | 4,169 | Interrupted; final active renderer steps received SIGTERM |
| 11173 | 10,000 | Completed successfully using the same run ID |

The operator reported workstation restarts during the interrupted runs.
Recovery audits verified existing checkpoints against artifact bytes.
The final resume quarantined the incomplete native capture
`rgb_pt_38911_LdrColor.png`.

## Final attempt measurement: job 11173

- Newly completed frames: 5,831
- Attempt wall time: 31753.049 seconds
- Effective rate: 661.09 frames/hour
- Sampled peak job GPU memory: 12,037 MiB
- Active telemetry samples: 14,779
- Telemetry sample errors: 0
- Local wedge retry messages: 18
- Whole-job restart count: 0
- Launcher exit: 0

These measurements cover only the final attempt, including its resume
traversal and local retries. They are not campaign-wide throughput.
Job GPU memory is aggregate sampled usage, not a per-worker peak.

## CPU finalization

Job 11174 finished in 01:51:57 with exit 1.
Refined bboxes and schema validation completed; nominal validation
failed as described above.

## Artifact read access

The post-run audit found 20,000 RGB PNGs and the run manifest at 0660
under the producer's personal group. Seven dataset-path directories were
0774 without Benchmark-specific access entries. Thus both file read
permissions and directory traversal needed repair.

A recorded post-run repair added access ACLs for `jwst-benchmark`:

- Traverse permission on five intermediate directories.
- Read and traverse permission on the run and dataset directories.
- Read permission on 20,000 RGB files and the run manifest.

Verification checked the added ACLs and preservation of owner, group,
mode, size and mtime. Default ACLs and source were not modified.
Artifact bytes were not rewritten; a full content rehash was not
performed as part of the permission repair.

Crystal (chuang) confirmed, using her own account, that she could open
the RT/PT pairs for frames `0000`, `0022`, `5000` and `9999`, together
with their metadata and checkpoints.

Source: [PR #162 teammate access confirmation](http://100.99.81.84:3970/jwst-inspect/jwst_inspect/pulls/162#issuecomment-1878).

This confirms access to those sampled artifacts, not an exhaustive
read test of all frames. Crystal also reported Permission denied on
the original supporting evidence folders referenced in the work log.
A shared working copy is now available at the location below; independent
reader confirmation for that copy and formal records intake remain open.

The frozen writers still explicitly used 0660. PR #119 describes a
related writer fix, but this run does not claim to have executed that
fix or to resolve directory inheritance for future runs.

Closed access-repair work log:

`/data/groups/benchmark/agent_logs/2026-10-06T082832-0700__yliu__codex__group1-v2-artifact-read-access.md`

Log SHA256: `b84c726c5afc400129a916f3b85966828368419fb888bb0cef004b0ee00fde23`

## Shared dataset candidate

Dataset: `/data/groups/benchmark/runs/group1_v2_10k_11173_candidate/dataset`

Group 2 copied the completed run's dataset and four run-level reports into
this shared candidate location. Copy job 12857 completed successfully.
Verification job 12859 compared source and destination SHA256 for all
120,004 selected files, totaling 94,754,658,788 bytes, with no mismatches.

Copy receipt: `/data/groups/benchmark/runs/group1_v2_10k_11173_candidate/COPY_VERIFICATION.json`

File manifest: `/data/groups/benchmark/runs/group1_v2_10k_11173_candidate/copy_verification/SHA256SUMS`

Manifest SHA256: `6bee943fab5c1c6f180d4c461cf7988140c0e99ff6be01c0a65bec8808f6b5cd`

This establishes byte identity of the copy, not dataset quality acceptance.
The copied reports retain schema PASS, nominal FAIL and launch FAIL.
The original dataset remains unchanged.

Crystal's earlier four-frame access confirmation applies to the original
dataset location. Independent teammate access to this shared copy remains
pending. This candidate is under `runs/`, not a sealed `records/` package
or a promoted dataset release.

## Evidence retention

Supporting evidence is staged at:

`/data/groups/benchmark/runs/group1_v2_10k_11173_evidence/`

The recorded copy operation verified 417 supporting files against their
sources by SHA256, totaling 136,859,191 bytes. This count describes the
supporting evidence package, not the dataset's finalized artifacts.

`COPY_MANIFEST.json` records source-to-copy mappings and file hashes.
Its SHA256 is `5b570e157d46477793a9552e4c602e5c0771b8c49ff18eb718625eee8688dcd9`.

Package locations:

- `production_10000/run/`: run manifest and validation/launch reports.
- `production_10000/evidence/`: recovery, performance and access-repair records.
- `w1/`, `w2/`, `pilot_1024/`: measurement-stage supporting records.

The package was prepared with Benchmark group read/traversal access.
Independent teammate opening of this new evidence package remains pending.
Crystal's confirmed four-frame dataset access is a separate check.

This is a shared working evidence copy under `runs/`. Formal intake into
`/data/groups/benchmark/records/` remains pending; no sealed destination
is claimed. The original dataset was not moved or rewritten.

## Operating record

The [operating record](../../docs/group1_v2_10k_operations.md) documents the measurement stages, interruption recovery, finalization and read-only inspection commands. It is retrospective documentation; the executed production source is unchanged.

## Conclusion

Group 2 completed 10K generation and checkpoint recovery using the Group 1 v2 scene.
Schema validation passed; nominal acceptance remains FAIL due to 193
reported RT content-floor failures. Benchmark access ACL repair passed
its recorded checks, and Crystal independently opened the four sampled
RT/PT pairs with their metadata and checkpoints. Supporting evidence
has been copied and hash-verified into the shared working location;
independent access confirmation for that copy and formal records intake
remain open.

This report does not claim dataset promotion, accepted split binding,
downstream training results, or completed quality acceptance.
