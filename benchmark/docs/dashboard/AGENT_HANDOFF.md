# Group 2 capture CLI: agent handoff

Use this companion from your own workstation account and personal checkout. It reuses the dashboard's settings and capture adapters for randomized views or flight captures, including Raster (nvdiffrast), Real-Time Path Tracing (RT) and Path Tracing (PT). No browser or dashboard server is required. Model training is outside this workflow.

## Setup

Obtain the PR branch in a personal checkout following CONTRIBUTING.md; after merge use canonical/main. Keep that checkout unchanged between planning and completion. Follow the workstation resource policy. Python needs the dashboard requirements; the Isaac and Raster runtimes are separate.

```bash
ssh <your-workstation-alias>
cd ~/jwst_inspect
export PYTHONDONTWRITEBYTECODE=1
export PYTHONPATH="$PWD/benchmark/src"
capture_root="/data/scratch/$(id -un)/benchmark/capture-cli"
python3 -m dashboard.capture_cli setup --directory "$capture_root"
```

Setup writes config.json and settings.json without overwriting existing files. Its flight default is a small two-capture scripted pilot: seed 50, 100 steps, capture every 50 steps, 1920 × 1080, all three renderers, source lighting and exposure. Outputs use your own scratch account. A dashboard-exported settings JSON can replace the settings input.

If you lack a personal Raster environment, export the published pinned builder:

```bash
python3 -m dashboard.capture_cli runtime --directory "$capture_root/runtime-build"
```

Inspect and execute the printed sbatch command, then wait for successful completion and inspect build.log. It builds under your own scratch account, refuses an existing environment, and does not modify shared dependencies. This is an explicit environment installation, not part of a capture dry-run. An already qualified personal runtime can be selected with setup --raster-python /absolute/path/to/bin/python.

## Choose settings and preview

```bash
python3 -m dashboard.capture_cli choices --directory "$capture_root" --config "$capture_root/config.json"
python3 -m dashboard.capture_cli plan --directory "$capture_root/pilot-plan" --config "$capture_root/config.json" --settings "$capture_root/settings.json" --seeds 50
```

Flight wall time includes the larger of `flight_capture.timing.startup_seconds` and `cold_start_seconds` (default 180 seconds), capture and simulation estimates, then workload headroom. It adds `scheduler_reserve_seconds` (default 120 seconds) before rounding up to minutes: Group 3 requests USR1 60 seconds before the limit, and Slurm may deliver it up to another 60 seconds early. These defaults also apply when an existing personal config lacks the new keys. The cold allowance covers the physics/scene preparation still active around 107 seconds in job 25690; a warm-cache run cannot qualify a new account. Inspect `flight.json` timing_basis and time_limit_minutes. Increase the timing knobs for a slower measured workload and create a fresh plan; existing plans and failed submission markers remain immutable.

Review plan.json and each seed folder's dry-run.log before running. Planning invokes the underlying launcher dry-run, checks dependencies and scene pins, and freezes settings, launchers and source hashes. It submits no capture jobs. A dry-run does not prove GPU runtime success.

The settings file controls resolution, renderer selection, seed, lighting and supported fill multipliers. Flight settings additionally include policy, playbook, episode_steps and capture_interval_steps. Use choices and dashboard exports for supported values; unsupported settings fail rather than being ignored. Non-scripted policies require their checkpoint. The scene remains pinned. An existing-flight selection starts a new flight from its recorded configuration; it is not exact historical-pose replay.

For five flights comparable in scale to the previous CLI workflow, set episode_steps to 11000 and capture_interval_steps to 50, then plan with --seeds 50 51 52 53 54. This targets approximately 220 matched captures per flight, not a guaranteed count. Run the small pilot first.

Randomized views support an optional camera radius in metres from the centre of the rendered target bounding box. In the dashboard choose **Set range in metres**, then enter minimum and maximum; **Use template distance** preserves the template's relative-distance policy. In the CLI use `--camera-distance 20 45` with `setup --source randomized` or with `plan` for randomized settings, or set `"camera_distance_m": {"min": 20, "max": 45}` in settings.json. Values must be finite, positive and ordered. The option is rejected for flights; it does not change flight policies, safety distances or fixed lighting-preview poses. No new range is applied unless requested.

The selected range is frozen in each request/export and resolved into Factory `randomization.cameras.distance` using `mode: absolute_m`. Per-frame camera randomization metadata retains the requested policy, target centre, sampled radius and actual position. Distances are centre radii, not surface clearances. Camera sampling does not assign or change splits. Distance and framing flags apply only to setup and plan; existing plans remain immutable.

For close inspection-style randomized views use `--camera-distance 20 45 --camera-framing partial_target`, or set `"camera_framing": "partial_target"` alongside the distance in settings.json. In the dashboard choose **Allow partial target · close views**. This explicit mode permits the target to extend outside the image and visible bounding-box occupancy up to the full image. It preserves the template's positive minimum occupancy, enabled clipping, validation, near/far margins, camera optics, distance bounds and sampling attempt limit. Disabled or unsupported validators are rejected. Native per-frame framing reports retain fully-visible status, occupancy and pass/fail results. The default `template` policy retains the previous whole-object framing; that policy rejected 20–45 m in the historical pilot retained at `/data/groups/benchmark/records/g2_camera_distance_25808/`. It does not silently switch modes or widen a requested range.

Close-view endpoint and mixed-range proof is retained at `/data/groups/benchmark/records/g2_close_range_capture_25811_25813/`; `attempt/contract-review.json` contains actual radii, framing/clipping verdicts and observed per-family GT pixels. A successful close-view contract check is not evidence of rare-component coverage or model performance. Inspect actual GT pixel coverage, camera radii and counterpart alignment before a team pilot; preserve source background and label meanings. Partial views can omit components. The historical report's fine-tuning, calibrated Raster implementation and fitted light constants are not imported by this option.

For randomized views, use setup --source randomized and set image_count. Configure the reviewed reference fixture and its original hash pins through --config /path/to/deployment-config.json or setup --reference-root /path/to/held-triplet-reference. Do not fabricate pins. Large randomized requests are chunked; chunk seeds increment, so campaign seeds must be spaced to avoid overlap. Flight capture does not require this randomized reference fixture.

## Run and verify

```bash
python3 -m dashboard.capture_cli run --directory "$capture_root/pilot-plan"
python3 -m dashboard.capture_cli status --directory "$capture_root/pilot-plan"
python3 -m dashboard.capture_cli verify --directory "$capture_root/pilot-plan"
```

Run the coordinator in a durable workstation session or a CPU Slurm job according to workstation policy; rendering is submitted to Slurm by the existing launcher. For a long campaign, give the coordinator enough wall time for the whole sequence. `--stall-timeout` bounds time without meaningful progress. The existing `--wait-timeout` flag is a compatibility alias for this stall window; it no longer imposes a total seed duration or kills the launcher. `G2_CAPTURE_STALL_S` supplies the default, retaining the previous conservative value of 86400 seconds. That compatibility value is not a workload measurement: select a stall window from retained startup and progress intervals for the intended workload. `G2_CAPTURE_POLL_S` controls observation cadence, default 20 seconds.

Progress includes changed work counters or phases, growing telemetry, new frame records and meaningful native log messages. Rewriting polling timestamps, repeating an unchanged scheduler state or merely keeping a process alive does not renew the stall window. Queued time with no state change counts toward that window; a queue stall stops the observer without cancelling the queued job. Log parsing reads at most `G2_CAPTURE_LOG_READ_BYTES` bytes per poll, default 262144, and bounds incomplete lines to that size. Oversized unparsed lines are reported in the interruption evidence and do not count as progress; the original log remains complete.

When an outside client imposes a total observation limit, explicitly set `--client-deadline SECONDS --deadline-reason 'external constraint'`. The deadline spans the entire coordinator invocation; the default is disabled. Its environment equivalents are `G2_CAPTURE_CLIENT_DEADLINE_S` (default 0) and `G2_CAPTURE_DEADLINE_REASON` (default empty). This limit stops observation only, even when work is progressing. It neither imposes a scheduler limit nor terminates a launcher. Stall windows and polling intervals must be positive and finite; an enabled client deadline requires its reason.

Seeds run sequentially. The next seed starts only after the preceding launcher exits successfully and its outputs pass integrity checks. `started.json` and submission markers prevent duplicate execution. Failed, interrupted or uncertain runs stop the sequence; the CLI never automatically retries or deletes older datasets. Each detached launcher has a `launcher.json` identity with PID, process start identity and the configured limits. A stall, client deadline, Ctrl+C, SIGTERM or SIGHUP writes `interruption.json` with outcome `UNKNOWN`, observed progress, process state and recorded native task/job identities. Read-only scheduler probes supplement that receipt where a job ID is available; a probe failure remains explicit and cannot erase the initial receipt. The observer never cancels jobs or kills the launcher, which can still finish and write its normal exit receipt. A forced kill or machine failure cannot guarantee a final interruption receipt; the earlier launch and submission identities remain available.

After observation stops, use `status` and `verify` on the same plan to reconcile later terminal receipts and output integrity. These commands retain the original interruption evidence and report whether the current outcome is reconciled. An incomplete or unknown operation remains non-successful; a later successful receipt and valid outputs can establish completion. Reconciliation does not resume the remaining seeds or resubmit anything. Inspect `run.log`, the saved identities and Slurm before further action. Do not delete markers to bypass duplicate protection.

verification.json reports exact destinations, flight run IDs where available, counts and integrity results. verify exits nonzero for incomplete results. Flight validation checks matched outputs, GT and Raster receipts/buffers; randomized Raster validation also verifies packet buffers and paired RGB hashes. These checks do not establish visual quality or semantic alignment. Spot-check images against masks, lighting and unexpected visible emitters separately. Preserve whole-flight and renderer-counterpart grouping when assigning splits.

## Chichun: review the CLI on your own account

Use your personal checkout of PR #235 and a new capture_root. Follow Setup and Choose settings above, keeping the two-capture defaults for the first test. No dashboard server is required.

- Confirm choices resolves the fixed scene and playbooks. Check plan.json and dry-run.log: your own output path, seed 50, 100 steps, cadence 50, 1920 × 1080, RT/PT/Raster, and source lighting. No capture job should have been submitted by plan.
- Apply the output permissions below, then run the pilot in a durable session or CPU coordinator job. Check status and verify: expect two valid matched captures, GT, no errors, and complete=true.
- Open RT/PT images and GT, inspect the retained Raster HDR/buffers, and spot-check alignment and lighting. Integrity success does not certify image quality.
- Ask Chloe or Yiwei to read an image and its metadata using their own account. Record the exact path and any permission error. Check both file ACLs and parent directory traversal.
- In a separate settings file and fresh plan directory, change a supported resolution or lighting option and confirm it reaches the exported flight.json controls. Start with dry-run; do not launch a large campaign for this review.
- Running the same completed plan again must refuse duplication. Do not delete markers or automatically retry failed jobs. Report the commit, commands, Slurm IDs, output paths, verification.json and any errors.

Our Group 2 adapter, settings and CLI are maintained in benchmark/. Chloe and Yiwei do not need Group 3 to change its published CLI for supported Group 2 capture settings or Raster integration. We still reuse pinned Group 3 flight/policy code and shared assets/runtimes; adding a new policy or changing that upstream runtime remains separate work.

## Output permissions: share with Group 2

A readable image is insufficient if a parent directory blocks traversal. The team group is jwst-benchmark. Use named group ACLs, which work even when the owning group is your personal group. Do not use chmod -R 777 or change your entire scratch tree.

For each entry in plan.json, copy its exact output path (flight) or output_parent (randomized) into capture_output below. Before running, create only that planned output directory and apply this block. Repeat it after completion to cover any writer that explicitly restricts file modes. This is an explicit operator step; the CLI does not automatically change sharing permissions.

```bash
(
set -eu
capture_output='/data/scratch/<your-username>/benchmark/scene_check/<exact-planned-output>'
team_group=jwst-benchmark
# Validate ownership/location before touching ACLs.
export capture_output team_group
python3 - <<'CHECK'
import os
from pathlib import Path
root=Path(os.environ['capture_output']).resolve()
base=Path('/data/scratch')/os.environ['USER']/'benchmark/scene_check'
assert root.is_relative_to(base) and root != base, 'Use the exact personal planned output'
root.mkdir(parents=True,exist_ok=True)
for path in [root,*root.parents]:
    if path == Path('/data/scratch'):break
    assert path.stat().st_uid == os.getuid(), f'Not owned by you: {path}'
CHECK
parent="$capture_output"
while [ "$parent" != "/data/scratch" ]; do
  setfacl -m "g:$team_group:--x" "$parent"
  parent=$(dirname "$parent")
done
find -P "$capture_output" -type d -exec setfacl -m "g:$team_group:r-x,d:g:$team_group:r-x" {} +
find -P "$capture_output" -type f -exec setfacl -m "g:$team_group:r--" {} +
)
```

This grants the team read/traverse access to that output and default read/traverse inheritance for new children, with no team write grant. Ancestors receive traversal only. Symlinks are not followed; referenced assets outside the output require their own access. Do not change shared asset permissions.

Check getfacl -p on an image, frame.json and every parent shown by namei -l. From the recipient's own account, test -r /exact/path/rgb_rt.png and open/read it, then read frame.json. An owner-side ACL inspection is not a substitute for that recipient check. Sharing scratch outputs does not promote them into retained/accepted records.

## Copyable instruction for a teammate's agent

Use my own Group 2 workstation account and personal checkout to run the Group 2 capture CLI. Read this guide and the workstation instructions. Set up a personal configuration; do not modify shared code or environments. If Raster runtime installation is needed, report that separately before proceeding. Start with the two-capture RT/PT/Raster pilot. Preview the plan and report the exact output destination, scene pins, renderer choices, policy, resolution and lighting. Run the pilot, verify complete matched outputs and GT, and spot-check alignment. For an explicitly requested larger campaign, run seeds sequentially with the agreed settings. Preserve existing datasets. Stop on failure or uncertain status and report logs; do not automatically resubmit. Report run IDs, exact paths, complete counts and limitations.

## Source map

- benchmark/src/dashboard/capture_cli.py: personal setup, planning, sequential orchestration and reports.
- benchmark/src/dashboard/flight_capture.py: Group 2 flight adapter export and launch.
- benchmark/src/dashboard/slurm_export.py: randomized capture jobs and chunking.
- benchmark/src/dashboard/flight_validation.py and benchmark/src/generation/factory/raster_integrity.py: output integrity.
- benchmark/configs/g2_dashboard.json: shared defaults and source references.
- benchmark/tests/dashboard/test_capture_cli.py: orchestration regression tests.

See USER_GUIDE.md for dashboard operation, configuration enrollment and the wider source map. Recipient account permissions and runtime readiness must be checked on that account; another user's successful run does not prove yours is configured.
