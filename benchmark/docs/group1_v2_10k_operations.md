# Group 2 v2 10K dataset operating record

We record the operating history behind the
[result report](../evidence/group1_v2_10k_20261006/README.md).
This supports Benchmark reproducibility and data-quality reporting in
AGENTS section 5.2. Task-card mapping remains open.

This is retrospective documentation. It adds no executable monitoring
tool and changes no production source, dataset or validation threshold.
The command reference is assembled from the inspection commands used
during the work; it is not an exact execution transcript.

Group 2 / Benchmark performed dataset generation, recovery and validation using the Group 1 v2 USD scene. Historical run IDs, directory names and job names containing `group1` or `g1` are retained as provenance; they do not identify the dataset-producing team.

## Production identity

- Executed source: `bd039e6ea722d8144106d7856c63c3af35a2f6f8`.
- Run: `run_bd039e6_v2_w2_10k_20261005T132257Z`.
- Experiment: `scene_check_9993c758957a`.
- Group1 scene v2; 10,000 frames; 1920 x 1080; seed 50.
- Viewport RT/PT capture; PT 128 samples per pixel, denoiser off,
  maximum four bounces; advanced material randomization off.
- Two workers, six GPU slices, chunk size 128.
- Each worker requested three slices, eight CPUs and 16 GiB host memory.

Source and submission hashes, configuration and GPU plans remain the
authoritative execution records. This guide does not replace them.

## Measurement and scale-up

| Stage | Jobs | Measured execution scope |
| --- | --- | --- |
| W1, 128 frames | 10611 | 278.78 frames/hour; GPU sampling covered only a late window. |
| W2, 256 frames | 10664 and 10731 | 345.16 frames/hour over combined execution periods, excluding the idle gap and CPU finalize. |
| W2, 1,024 frames | 10752 | 434.54 frames/hour, including local renderer recovery. |
| Final 10K resume | 11173 | 661.09 frames/hour for 5,831 newly completed frames in that attempt. |

W1's summary and sampling-scope record are under `w1_measure_10611`.
W2's original and resume records are under `w2_measure_10664` and
`w2_resume_10731`; their calculation was retained in the 1K bundle's
`evidence/w1_w2_measurements.json`. The 1K summary and
`render-10752.log` record that larger measurement.
The final resume uses `evidence/job_11173_r0/summary.json`.

These are checkpoint-completion rates, not accepted dataset throughput.
W2 required recovery after its original execution stopped at 243 frames.
Its resumed total was 256. The measurements span different execution
periods and co-tenant conditions; they do not isolate why rates differed.

We retained W2 for production. Permission to request more slices did
not establish a measured W4 operating point for this scene.

## Preparation and submission

The 10K bundle was prepared separately and checked against the measured
1K inputs, fidelity, source and chunk launcher. Source and submission
checks passed before submission.

The GPU plan used the measured W2 throughput and the 1K per-process VRAM
observation. The initial render job was 10842, with dependent finalizer
10843. The GPU allocation requested a 36-hour limit.

Storage was estimated from the actual 1K output footprint with allowance.
Filesystem free space was checked. The quota query returned no usable
result, so it was not recorded as a quota pass.

Future submissions must inspect current scheduler policy, account limits,
wrapper arguments and the measured plan. Historical allocations do not
establish current entitlement.

## Interruption and recovery

| Milestone | Verified frames retained | Outcome |
| --- | ---: | --- |
| GPU 10842 interruption | 2,634 | Its requeued attempt failed while the pinned container was unavailable. |
| GPU 11019 interruption | 4,169 | Active renderer steps received SIGTERM during the next operator-reported restart. |
| GPU 11173 completion | 10,000 | The original run ID was retained and the remaining 5,831 frames completed. |

Before resubmission we checked for existing writers, verified source and
submission hashes, inspected restored container readability and pinned
metadata, and verified checkpoints against their artifact bytes.

Matching container size and timestamp established the launcher's
metadata check, not a full container-content hash verification.

The final resume quarantined `rgb_pt_38911_LdrColor.png`, an incomplete
native capture. Completed frames and the run identity were retained.
The highest frame number was not used as a resume boundary: two lanes
could leave disjoint incomplete ranges.

The recovery audit files were
`recovery_audit_20261005T234934Z.json` and
`recovery_audit_20261006T040436Z.json`.
Each replacement submission retained its own resume evidence directory.

New finalizers depended on replacement render jobs. Obsolete blocked
finalizers 10843 and 11020 were cancelled after replacements were submitted.
The final dependent CPU job was 11174.

The final attempt recorded 18 local wedge retry messages and zero
whole-job restarts. Its final `rc=0 wedged=0 infra=0` line did not mean
there were no recovered wedge events.

## Monitoring lessons

W1 telemetry initially failed to see the GPU from the login context.
Sampling was repaired through an overlapping step inside the existing
allocation. The initial sampling gap remained part of the record.

Shared-device utilization included co-tenants; it was not our job's
utilization alone. Job memory came from attributed process samples.
Old CSV rows remained after job completion, so sample age mattered.

Checkpoint filenames provided progress indicators. Completed-frame
claims came from byte verification. A native capture PNG alone did not
establish frame completion.

The final resume rate included its traversal and local retries but
excluded prior attempts and outage gaps. It was not a campaign average.

## Finalization and acceptance

CPU job 11174 verified all checkpoints and produced refined bboxes for
all 10,000 frames. It ended in 01:51:57 with exit 1.

The nominal validator remained quiet for a long interval while cumulative
CPU time continued increasing. Log age alone was not treated as proof
of a stall.

The historical finalizer used host-only processing. Review current
compute policy before selecting a partition for future image processing;
this history does not grant a standing CPU-partition exception.

Schema validation passed. Nominal validation reported 193 unique frames
below the inherited RT 0.5% content floor. The overall launch result
remained FAIL. No frames were deleted and no threshold was lowered.

The nominal validator stops subsequent checks within an affected frame
after the RT failure. Those later checks cannot be inferred to have passed.

## Read-only command reference

Set the job IDs for the intended run before inspection:

```bash
TASK_GPU_JOB=11173
TASK_CPU_JOB=11174

squeue -j "$TASK_GPU_JOB,$TASK_CPU_JOB" \
  -o "%.18i %.24j %.10T %.12M %.12L %R"

sacct -j "$TASK_GPU_JOB,$TASK_CPU_JOB" \
  --format=JobID,JobName,State,Elapsed,ExitCode -P
```

Inspect both allocation and step states. An allocation can complete while
its render steps are cancelled.

After setting `TASK_EVID` to the selected bundle's evidence directory,
this loop refreshes status and log tails every minute:

```bash
: "${TASK_EVID:?}" "${TASK_GPU_JOB:?}" "${TASK_CPU_JOB:?}"

while true; do
  date -u
  squeue -j "$TASK_GPU_JOB,$TASK_CPU_JOB" \
    -o "%.18i %.24j %.10T %.12M %.12L %R" || true
  for TASK_LOG in \
    "$TASK_EVID/render-$TASK_GPU_JOB.log" \
    "$TASK_EVID/finalize-$TASK_CPU_JOB.log"
  do
    if [ -f "$TASK_LOG" ]; then
      stat -c '%y | %s bytes | %n' "$TASK_LOG"
      tail -n 12 "$TASK_LOG"
    fi
  done
  sleep 60
done
```

Ctrl+C stops this observation loop only. It continues after job completion
until stopped. It does not calculate frames/hour or verify checkpoint bytes.
Use `sacct` above when jobs leave the queue.

While the CPU job is running:

```bash
sstat -j "${TASK_CPU_JOB}.batch" \
  --format=JobID,AveCPU,AveRSS,MaxRSS -P
```

AveCPU is cumulative CPU time, not a percentage. Accounting may lag.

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

## Access and remaining handoff

The ACL repair covered dataset-path traversal, RGB files and the run
manifest. It did not change the frozen writers or default ACLs.

Crystal independently opened RT/PT pairs for frames `0000`, `0022`,
`5000` and `9999`, together with their metadata and checkpoints.
The result report links her PR confirmation. She also reported denied
access to the original supporting evidence folders. A shared working
copy is now staged at `/data/groups/benchmark/runs/group1_v2_10k_11173_evidence/`.
Its recorded copy operation verified 417 supporting files by SHA256;
see the result report for its manifest identity and review locations.
Independent teammate access confirmation for this copy remains pending.

The next handoff must retain validation, recovery, performance and
access-check records through the established records intake process,
then link the actual retained paths. No sealed destination is claimed yet.

The official receipt helper's `ended_pacific`/`ended_utc` incompatibility
remains an infrastructure follow-up. Closed logs and the shared index
are preserved; no bypass is part of this work.

This PR reports generation and recovery. Dataset quality acceptance,
promotion, split acceptance and downstream training readiness are separate.
