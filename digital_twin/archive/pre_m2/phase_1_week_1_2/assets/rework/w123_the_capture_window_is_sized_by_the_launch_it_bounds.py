"""The Nsight capture window is sized from the launch this run measured, because a fixed window fits one profile only.

The full run died at the profiling lane: exit 137, the report written, the probe's own record absent, and the
target killed at the 300 second window edge having reached `[25.629s] [ext: dt_p1_phase1-1.0.0] startup`. The
assertion says how to read that -- a target that stopped rather than a window too short "if that line is short of
the application's own extension" -- and `dt_p1_phase1` is the application's own extension. It got up. It was still
working when the window closed.

The arithmetic is in this run's own records. Its unprofiled cache-warm launch of the same stage takes 114.6 seconds
from container to first written frame and then renders 64 persistent frames totalling 138.7 more at a 2.16 second
median: 253 seconds of work inside a 300 second window, before Nsight traces a thing. Tracing cuda, cuda-hw, nvtx,
vulkan and vulkan-annotations costs more than the eighteen percent that leaves.

The reduced profile is nowhere near it -- 32 frames at 16 samples and a quarter of the pixels, inside a 150 second
window -- which is why a fix-and-rerun loop conducted entirely in test mode never met this. A window that fits one
profile and not the other is not bounding the launch, it is bounding the profile it was written for.

So the window is derived from the launch it bounds. The baseline lane has already run that launch unprofiled and
written down what it cost, milestone by milestone and frame by frame, so the profiled launch is that span times an
allowance for the instrumentation. The ratified value stays as the floor, since a derived window must never be
shorter than the one that already worked.

The allowance is an allowance and is labelled as one. What this run establishes is a lower bound: the profiled
launch was still working at 300 seconds against 253 unprofiled, so tracing costs at least a fifth. It cannot
establish an upper bound, because the run that would have measured it is the one that was killed. Double is chosen
against that lower bound, is bounded above by the step timeout it must stay inside, and the next completed profile
replaces it with a measurement.
"""
from __future__ import annotations

from nbedit import Notebook

KNOB_CELL = 'NSYS_DURATION_S = knob("NSYS_DURATION_S"'
NSYS_CELL = "inner = f'/opt/nsys-host/target-linux-x64/nsys profile"


def _the_allowance_is_a_ratified_knob(nb: Notebook) -> None:
    nb.sub(
        'NSYS_DURATION_S = knob("NSYS_DURATION_S"',
        'NSYS_PROFILING_ALLOWANCE = knob("NSYS_PROFILING_ALLOWANCE", 2.0, float, units="multiple of the unprofiled launch", '
        'valid=">1", '
        'source_note="how much longer the same launch is expected to take under Nsight than without it, used to size '
        "the capture window from what this run measured the unprofiled launch to cost. An allowance rather than a "
        "measurement: run 20260812T114102Z established the lower bound by being killed at a 300s window while its "
        "unprofiled twin took 253s, so tracing costs at least a fifth, and the run that would have measured the upper "
        "bound is the one that was killed. Double sits well above that floor and well inside NSYS_TIMEOUT_S; a "
        'completed profile replaces it with a number")\n'
        'NSYS_DURATION_S = knob("NSYS_DURATION_S"',
        cell=KNOB_CELL,
    )


def _the_window_is_sized_from_the_measured_launch(nb: Notebook) -> None:
    nb.sub(
        "    inner = f'/opt/nsys-host/target-linux-x64/nsys profile --force-overwrite=true --trace={NSYS_TRACE}{gpu_metrics_flags} --sample=none --duration={NSYS_DURATION_S} --kill=sigkill -o \"{nsys_dir}/cold_persistent\" /isaac-sim/python.sh \"{LATENCY_PROBE_PATH}\"'\n",
        "    # The window is sized by the launch it bounds, which this run has already made once without the profiler\n"
        "    # and written down: the milestones to the first written frame, plus every timed frame after it. A fixed\n"
        "    # window fits one profile only, and the one it was written for is the reduced one -- the full launch of\n"
        "    # this stage costs 253s against a 300s window before Nsight traces anything, and was killed at the edge\n"
        "    # having done nearly all of it. The ratified value stays as the floor, because a derived window must\n"
        "    # never be shorter than one already known to work.\n"
        "    warm_record_path = DIR_REPORTS / f\"latency_{stage_list[0]}_cache_warm_launch.json\"\n"
        "    warm_record = json.loads(warm_record_path.read_text())\n"
        "    _warm_ms = warm_record[\"milestones\"]\n"
        "    unprofiled_s = ((_warm_ms[\"file_write_completes\"] - _warm_ms[\"container_ready\"])\n"
        "                    + sum(float(f.get(\"frame_s\", 0.0)) for f in warm_record[\"frames\"]))\n"
        "    nsys_window_s = int(max(float(NSYS_DURATION_S), round(unprofiled_s * NSYS_PROFILING_ALLOWANCE)))\n"
        "    assert nsys_window_s < NSYS_TIMEOUT_S, (\n"
        "        f\"the capture window solves to {nsys_window_s}s from a {unprofiled_s:.0f}s unprofiled launch and an \"\n"
        "        f\"allowance of {NSYS_PROFILING_ALLOWANCE}, which is not inside the {NSYS_TIMEOUT_S}s this step waits: \"\n"
        "        \"the host would give up on the profiler before the profiler gave up on the target\")\n"
        "    note(f\"nsys window {nsys_window_s}s: this run's own unprofiled cache-warm launch of {stage_list[0]} cost \"\n"
        "         f\"{unprofiled_s:.0f}s ({_warm_ms['file_write_completes'] - _warm_ms['container_ready']:.0f}s to its first \"\n"
        "         f\"written frame and {sum(float(f.get('frame_s', 0.0)) for f in warm_record['frames']):.0f}s of timed \"\n"
        "         f\"frames), and the allowance for instrumentation is {NSYS_PROFILING_ALLOWANCE}x, floored at the \"\n"
        "         f\"ratified {NSYS_DURATION_S}s\")\n"
        "    inner = f'/opt/nsys-host/target-linux-x64/nsys profile --force-overwrite=true --trace={NSYS_TRACE}{gpu_metrics_flags} --sample=none --duration={nsys_window_s} --kill=sigkill -o \"{nsys_dir}/cold_persistent\" /isaac-sim/python.sh \"{LATENCY_PROBE_PATH}\"'\n",
        cell=NSYS_CELL,
    )


def _the_record_and_the_message_name_the_window_that_ran(nb: Notebook) -> None:
    nb.sub(
        '    nsys_target = {"exit": code_p, "window_s": NSYS_DURATION_S, "trace": NSYS_TRACE,\n',
        '    nsys_target = {"exit": code_p, "window_s": nsys_window_s, "window_floor_s": NSYS_DURATION_S,\n'
        '                   "unprofiled_launch_s": round(unprofiled_s, 1), "allowance": NSYS_PROFILING_ALLOWANCE,\n'
        '                   "trace": NSYS_TRACE,\n',
        cell=NSYS_CELL,
    )
    nb.sub(
        '           f"); the target was killed at the {NSYS_DURATION_S}s window edge having reached {nsys_target[\'last_kit_startup_line\']}',
        '           f"); the target was killed at the {nsys_window_s}s window edge, sized from a {unprofiled_s:.0f}s unprofiled launch, having reached {nsys_target[\'last_kit_startup_line\']}',
        cell=NSYS_CELL,
    )
    nb.sub(
        '    step_done("nsys_profile", rep_mb=round(rep_path.stat().st_size / 1024**2, 1), target_exit=code_p, window_s=NSYS_DURATION_S,\n',
        '    step_done("nsys_profile", rep_mb=round(rep_path.stat().st_size / 1024**2, 1), target_exit=code_p, window_s=nsys_window_s,\n',
        cell=NSYS_CELL,
    )


def apply(nb: Notebook) -> None:
    _the_allowance_is_a_ratified_knob(nb)
    _the_window_is_sized_from_the_measured_launch(nb)
    _the_record_and_the_message_name_the_window_that_ran(nb)
