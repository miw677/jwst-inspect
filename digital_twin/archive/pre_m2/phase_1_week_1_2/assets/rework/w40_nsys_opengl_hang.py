#!/usr/bin/env python3
"""W40: tracing OpenGL hangs this Kit build during startup, and the lane had been blaming the window for it.

With the counter-privilege defect out of the way (`w39`) the profiled launch ran, produced a finalized report,
and still failed: no probe record. Kit's own log stopped mid-line at 27.8s of its startup, inside the extension
list, and stayed there until the capture window closed and the profiler killed it. The exit code was 137, which
the step's own comment described as the expected signature of a target that does not exit — so a hang during
startup and an orderly kill at the end of a completed capture looked identical from outside, and the obvious
reading was that the window was too short.

The window was not too short. `assets/nsys_domain_probe.sh` ran the run's own probe five times against the run's
own warm cache, changing only `--trace`, with a 200s window against a launch that takes 50s unprofiled:

    full       cuda,cuda-hw,nvtx,vulkan,vulkan-annotations,opengl   exit 137  no record   Kit stopped at 28.2s in omni.graph.ui_nodes
    no_opengl  cuda,cuda-hw,nvtx,vulkan,vulkan-annotations          exit   0  record      Kit completed startup at 38.5s
    no_vulkan  cuda,cuda-hw,nvtx                                    exit   0  record      Kit completed startup at 39.9s
    nvtx_only  nvtx                                                 exit   0  record      Kit completed startup at 36.6s
    unprofiled  (no profiler)                                       exit   0  record      Kit completed startup at 34.3s

One domain separates the failure from every success. `opengl` is dropped and nothing else about the lane
changes: CUDA, its hardware timeline, NVTX and both Vulkan domains are all traced as before, which is the whole
of what the lane's evidence rests on. Nothing is lost with it. The renderer is Vulkan-backed and its ray tracing
runs through OptiX on CUDA, so the OpenGL domain was never carrying a measurement of this application; it was in
the list because it is cheap to ask for, and it turned out not to be.

The same table corrects a claim the lane had been making about itself. Its window and `--kill=sigkill` were
justified by Kit not exiting under the profiler, observed in two runs last week; every attempt above that was
not tracing OpenGL exited on its own with status 0, including one tracing everything else. The non-exiting
target was this hang seen from outside. The bounded window stays, because it is a reasonable bound on a
profiled launch and costs nothing when the target exits first, but the success signature is now the probe's own
record, and the step says which of the two happened rather than asserting that a kill was expected.
"""

TRACE_OLD = '''NSYS_TRACE = knob("NSYS_TRACE", "cuda,cuda-hw,nvtx,vulkan,vulkan-annotations,opengl", source_note="the renderer is Vulkan-backed and its ray tracing runs through OptiX on top of CUDA, so cuda alone shows the compute launches and none of the graphics submission that a path-traced frame actually spends its time in; cuda-hw adds the hardware work behind those launches and the vulkan and opengl domains add the submission and present path, with vulkan-annotations picking up the debug labels the renderer attaches to its own passes.'''

TRACE_NEW = '''NSYS_TRACE = knob("NSYS_TRACE", "cuda,cuda-hw,nvtx,vulkan,vulkan-annotations", source_note="the renderer is Vulkan-backed and its ray tracing runs through OptiX on top of CUDA, so cuda alone shows the compute launches and none of the graphics submission that a path-traced frame actually spends its time in; cuda-hw adds the hardware work behind those launches and the vulkan domain adds the submission and present path, with vulkan-annotations picking up the debug labels the renderer attaches to its own passes. The opengl domain is absent by measurement: tracing it hangs this Kit build partway through extension startup, and the profiled lane then wrote no probe record on any run. One job settled it (assets/nsys_domain_probe.sh, five launches of the run's own probe against its own warm cache, changing only --trace, 200s window against a 50s unprofiled launch): with opengl the target stopped at 28.2s inside omni.graph.ui_nodes and was killed at the window edge, and without it every set from nvtx alone up to everything else here completed startup and exited with status 0. Nothing measurable is lost, since this application does not submit through OpenGL.'''

WINDOW_NOTE_OLD = '''    note(f"nsys profile: bounded {NSYS_DURATION_S}s Nsight Systems capture of one cache-warm launch plus persistent frames on device 0; the profiler sigkills the non-exiting Kit target at the window edge by design, so a nonzero child exit alongside a finalized .nsys-rep is the success signature here")'''

WINDOW_NOTE_NEW = '''    note(f"nsys profile: bounded {NSYS_DURATION_S}s Nsight Systems capture of one cache-warm launch plus persistent frames on device 0. The window bounds a target that may not exit; measured on this build (assets/nsys_domain_probe.sh) the probe exits on its own with status 0 under every traced domain set that omits opengl, so the success signature is the probe's own record rather than any particular exit code")'''

# A target killed at the window edge and a target that finished are no longer the same observation.
OUTCOME_OLD = '''    rep_path = nsys_dir / "cold_persistent.nsys-rep"'''
OUTCOME_NEW = '''    rep_path = nsys_dir / "cold_persistent.nsys-rep"
    # Whether the target finished or was killed at the window edge, which used to be indistinguishable: the
    # lane treated a nonzero exit as expected, so a startup hang and a completed capture read the same from
    # outside and the missing record looked like a window that was too short. It never was.
    nsys_target = {"exit": code_p, "window_s": NSYS_DURATION_S, "trace": NSYS_TRACE,
                   "exited_on_its_own": code_p == 0,
                   "killed_at_window_edge": code_p == 137 or any("Waiting for termination of re-parented" in l for l in lines_p),
                   "last_kit_startup_line": next((l for l in reversed(lines_p) if "[ext:" in l), None)}'''

ASSERT_OLD = '''        + (f"); nsys rejected its command line before profiling anything, so this is the profiler's arguments rather than the target: hardware counters were {'not requested because ' + counters_reason if counters_restricted else 'requested on ' + NSYS_GPU_METRICS}"
           if _usage_error else "); the target ran under the profiler but the capture did not finalize")
        + ". tail: " + " | ".join(lines_p[-4:]))'''

ASSERT_NEW = '''        + (f"); nsys rejected its command line before profiling anything, so this is the profiler's arguments rather than the target: hardware counters were {'not requested because ' + counters_reason if counters_restricted else 'requested on ' + NSYS_GPU_METRICS}"
           if _usage_error else
           f"); the target was killed at the {NSYS_DURATION_S}s window edge having reached {nsys_target['last_kit_startup_line']}, which is a target that stopped rather than a window that was too short if that line is short of the application's own extension: tracing opengl hangs this build there, measured by assets/nsys_domain_probe.sh, and the trace domains are {NSYS_TRACE}"
           if nsys_target["killed_at_window_edge"] else
           "); the target exited on its own but wrote no record, so the probe failed inside a launch the profiler completed and its own output is the evidence")
        + ". tail: " + " | ".join(lines_p[-4:]))'''

CORRELATION_OLD = '''    nsys_correlation = {"enabled": bool(NSYS_NVTX_CORRELATE), "gpu_metrics": nsys_gpu_metrics}'''
CORRELATION_NEW = '''    nsys_correlation = {"enabled": bool(NSYS_NVTX_CORRELATE), "gpu_metrics": nsys_gpu_metrics, "target": nsys_target}'''


def apply(nbk):
    nbk.sub(TRACE_OLD, TRACE_NEW)
    nbk.sub(WINDOW_NOTE_OLD, WINDOW_NOTE_NEW)
    nbk.sub(OUTCOME_OLD, OUTCOME_NEW)
    nbk.sub(ASSERT_OLD, ASSERT_NEW)
    nbk.sub(CORRELATION_OLD, CORRELATION_NEW)
