#!/usr/bin/env python3
"""W39: the Nsight lane asked for hardware counters this driver only gives root, and died instead of tracing.

The profiled launch never started. `nsys` rejected its own command line before executing anything:

    Illegal --gpu-metrics-devices usage.
    None of the installed GPUs are supported:
        Blackwell GB202 | NVIDIA RTX PRO 6000 Blackwell Max-Q Workstation Edition PCI[0000:f1:00.0]
            - Insufficient privilege, see https://developer.nvidia.com/ERR_NVGPUCTRPERM

"None of the installed GPUs are supported" reads like a hardware statement and is not one. The condition is
`RmProfilingAdminOnly: 1` in `/proc/driver/nvidia/params`, the NVIDIA driver's default since 418: GPU
performance counters are readable only by root. Nothing about the card, the container, the Nsight version or
the shard allocation is involved, and no amount of retrying changes it. Nsight treats an unusable
`--gpu-metrics-devices` as a usage error rather than a warning, so the flag did not degrade the capture, it
prevented it: no trace, no report, no profiled probe record, and a step that had been dead on this workstation
for as long as the flag has been there.

The counters were never what this lane is for. Its stated evidence is the NVTX correlation — every timed frame
of the profiled launch matched to its own range in the trace — plus the CUDA API, kernel and Vulkan timelines,
and all of that comes from tracing, which needs no privilege. The hardware counters would have added occupancy
and memory-throughput sampling on top. So the lane now asks whether it may have them before asking for them:

  `gpu_counters_admin_only()` reads the driver parameter, which is the actual condition, rather than trying the
  capture and parsing an error message that says something else. It is a host file and reads the same from
  inside the container, where the profiled child runs.

  When counters are unavailable the two `--gpu-metrics-*` flags are dropped and everything else is unchanged.
  The capture, its summaries, the correlation and its bar all proceed on the trace.

  What was and was not collected is recorded in the artifact and printed, with the reason and the driver
  parameter that decided it. A profile that quietly lacked counter data would be worse than one that failed,
  because a reader would take the absence for a measurement.

The knob keeps its value. `NSYS_GPU_METRICS` still says which devices to sample when sampling is permitted,
and a run on a host with `RmProfilingAdminOnly: 0` collects them without any change here. What the run may not
do is claim them, so the flag is now a request the driver answers rather than an assumption.
"""

# The privilege is a fact about the host, so it is read where the other environment facts are read rather than
# guessed at the call site.
PROBE_OLD = '''def image_content_metrics('''

PROBE_NEW = '''def gpu_counters_admin_only(params=Path("/proc/driver/nvidia/params")):
    """Whether this driver reserves GPU performance counters for root, and how that was determined.

    `RmProfilingAdminOnly` has defaulted to 1 since driver 418, which makes hardware counter sampling
    unavailable to an ordinary user. Nsight reports the condition as "None of the installed GPUs are supported"
    and exits on a usage error, which names the wrong thing and is why this is read directly instead of
    inferred from a failed capture. An unreadable parameter file is reported as restricted: assuming permission
    costs the whole capture, while assuming its absence costs the counters alone.
    """
    try:
        line = next((l for l in params.read_text().splitlines() if l.startswith("RmProfilingAdminOnly:")), None)
    except OSError as exc:
        return True, f"{params} could not be read ({exc.__class__.__name__}), so counter access is assumed restricted"
    if line is None:
        return True, f"{params} does not report RmProfilingAdminOnly, so counter access is assumed restricted"
    restricted = line.split(":", 1)[1].strip() != "0"
    return restricted, f"{line.strip()} in {params}" + ("" if restricted else ", so counters are readable by an ordinary user")


def image_content_metrics('''

# The flags are assembled from what the driver permits instead of being pasted in unconditionally.
CMD_OLD = '''    note(f"nsys trace domains {NSYS_TRACE} with hardware counters on {NSYS_GPU_METRICS} at {NSYS_GPU_METRICS_HZ} Hz")'''

CMD_NEW = '''    counters_restricted, counters_reason = gpu_counters_admin_only()
    gpu_metrics_flags = "" if counters_restricted else f" --gpu-metrics-devices={NSYS_GPU_METRICS} --gpu-metrics-frequency={NSYS_GPU_METRICS_HZ}"
    nsys_gpu_metrics = {"requested": NSYS_GPU_METRICS, "frequency_hz": NSYS_GPU_METRICS_HZ,
                        "collected": not counters_restricted, "reason": counters_reason,
                        "consequence": "the capture carries the CUDA API, kernel, Vulkan and NVTX timelines, which need no privilege, and no hardware counter samples. Occupancy and memory-throughput figures are therefore absent from this profile rather than zero" if counters_restricted else "hardware counters sampled alongside the trace"}
    note(f"nsys trace domains {NSYS_TRACE}" + (f" with hardware counters on {NSYS_GPU_METRICS} at {NSYS_GPU_METRICS_HZ} Hz" if not counters_restricted else f"; hardware counters are not collected because {counters_reason}, and nsys rejects the request outright rather than degrading it"))'''

INNER_OLD = '''    inner = f'/opt/nsys-host/target-linux-x64/nsys profile --force-overwrite=true --trace={NSYS_TRACE} --gpu-metrics-devices={NSYS_GPU_METRICS} --gpu-metrics-frequency={NSYS_GPU_METRICS_HZ} --sample=none --duration={NSYS_DURATION_S} --kill=sigkill -o "{nsys_dir}/cold_persistent" /isaac-sim/python.sh "{LATENCY_PROBE_PATH}"' '''.rstrip() + "\n"

INNER_NEW = '''    inner = f'/opt/nsys-host/target-linux-x64/nsys profile --force-overwrite=true --trace={NSYS_TRACE}{gpu_metrics_flags} --sample=none --duration={NSYS_DURATION_S} --kill=sigkill -o "{nsys_dir}/cold_persistent" /isaac-sim/python.sh "{LATENCY_PROBE_PATH}"' '''.rstrip() + "\n"

# The failure message can now separate a capture that could not run from one that ran and produced nothing.
ASSERT_OLD = '''    assert not timed_out_p and rep_path.exists() and Path(nsys_spec["record_path"]).exists(), f"nsys profile incomplete (exit {code_p}, timed out {timed_out_p}, rep {rep_path.exists()}, probe record {Path(nsys_spec['record_path']).exists()}); tail: " + " | ".join(lines_p[-4:])'''

ASSERT_NEW = '''    _usage_error = any("usage: nsys profile" in line for line in lines_p)
    assert not timed_out_p and rep_path.exists() and Path(nsys_spec["record_path"]).exists(), (
        f"nsys profile incomplete (exit {code_p}, timed out {timed_out_p}, rep {rep_path.exists()}, probe record {Path(nsys_spec['record_path']).exists()}"
        + (f"); nsys rejected its command line before profiling anything, so this is the profiler's arguments rather than the target: hardware counters were {'not requested because ' + counters_reason if counters_restricted else 'requested on ' + NSYS_GPU_METRICS}"
           if _usage_error else "); the target ran under the profiler but the capture did not finalize")
        + ". tail: " + " | ".join(lines_p[-4:]))'''

CORRELATION_OLD = '''    nsys_correlation = {"enabled": bool(NSYS_NVTX_CORRELATE)}'''
CORRELATION_NEW = '''    nsys_correlation = {"enabled": bool(NSYS_NVTX_CORRELATE), "gpu_metrics": nsys_gpu_metrics}'''

DONE_OLD = '''    step_done("nsys_profile", rep_mb=round(rep_path.stat().st_size / 1024**2, 1), target_exit=code_p, window_s=NSYS_DURATION_S,
              correlated_ranges=nsys_correlation.get("ranges_in_trace", 0))
    print(f"nsys lane: cold-launch-plus-persistent-render capture archived at {rep_path.name} with {len(NSYS_STATS_REPORTS.split(','))} summaries; the multi-annotator capture path profiles in the owner's full run where its wall clock is representative")'''

DONE_NEW = '''    step_done("nsys_profile", rep_mb=round(rep_path.stat().st_size / 1024**2, 1), target_exit=code_p, window_s=NSYS_DURATION_S,
              correlated_ranges=nsys_correlation.get("ranges_in_trace", 0), gpu_counters=nsys_gpu_metrics["collected"])
    print(f"nsys lane: cold-launch-plus-persistent-render capture archived at {rep_path.name} with {len(NSYS_STATS_REPORTS.split(','))} summaries; the multi-annotator capture path profiles in the owner's full run where its wall clock is representative")
    print("nsys hardware counters: " + ("sampled on " + NSYS_GPU_METRICS if nsys_gpu_metrics["collected"] else f"not collected, because {counters_reason}. The trace, its summaries and the frame correlation are unaffected; occupancy and memory-throughput sampling is absent from this profile and must not be read as zero"))'''


def apply(nbk):
    nbk.sub(PROBE_OLD, PROBE_NEW)
    nbk.sub(CMD_OLD, CMD_NEW)
    nbk.sub(INNER_OLD, INNER_NEW)
    nbk.sub(ASSERT_OLD, ASSERT_NEW)
    nbk.sub(CORRELATION_OLD, CORRELATION_NEW)
    nbk.sub(DONE_OLD, DONE_NEW)
