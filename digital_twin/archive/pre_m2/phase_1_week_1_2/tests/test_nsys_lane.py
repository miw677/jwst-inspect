"""What the Nsight Systems lane may ask a driver for, and what it must say when the answer is no.

The lane had been dead on this workstation for as long as it had existed, and not for a reason any retry could
reach. It passed `--gpu-metrics-devices` unconditionally, GPU performance counters here are root-only
(`RmProfilingAdminOnly: 1`, the NVIDIA default since driver 418), and `nsys` treats a counter request it cannot
honour as a usage error: it exits before profiling anything, so the flag cost the whole capture rather than the
counters. Worse for a reader, it announces the condition as "None of the installed GPUs are supported", which
is a sentence about hardware and this is not a fact about hardware.

Two things are pinned. The privilege is read from the driver rather than inferred from a failed capture, and it
fails safe when it cannot be read, because guessing permission costs the trace while guessing its absence costs
only the counters. And the lane never keeps quiet about what it did not collect: a profile silently missing
counter data is worse than one that failed, since absence would read as measurement.
"""
from __future__ import annotations

from pathlib import Path

import nbsource

PARAMS = Path("/proc/driver/nvidia/params")


def probe():
    """The notebook's own privilege probe."""
    return nbsource.load_function("gpu_counters_admin_only", {"Path": Path})


def counters(tmp_path, text):
    """The probe against a parameter file this test wrote."""
    params = tmp_path / "params"
    params.write_text(text)
    return probe()(params)


def test_the_driver_parameter_decides_and_an_unreadable_one_decides_against_the_counters(tmp_path):
    """Every answer the file can give, including not being there."""
    restricted, why = counters(tmp_path, "RmProfilingAdminOnly: 1\nRegistryDwords: \n")
    assert restricted and "RmProfilingAdminOnly: 1" in why, f"a restricted driver was read as permissive: {why}"

    restricted, why = counters(tmp_path, "ResmanDebugLevel: -1\nRmProfilingAdminOnly: 0\n")
    assert not restricted and "readable by an ordinary user" in why, f"a permissive driver was read as restricted: {why}"

    restricted, why = counters(tmp_path, "ResmanDebugLevel: -1\n")
    assert restricted and "does not report" in why, "a parameter file without the setting has to fail safe"

    restricted, why = probe()(tmp_path / "no-such-directory" / "params")
    assert restricted, "an unreadable parameter file has to fail safe, or the lane loses the capture instead of the counters"
    assert "could not be read" in why, f"the reason has to name what went wrong, read {why!r}"


def test_the_probe_agrees_with_this_workstations_driver():
    """The measurement the fix was built on, checked against the machine rather than a fixture.

    If this host is ever configured to allow counter access, this test says so and the lane will collect them
    without any change; what it must never do is disagree with the driver.
    """
    if not PARAMS.exists():
        import pytest
        pytest.skip(f"{PARAMS} is absent, so there is no driver state to agree with")
    expected = next((l.split(":", 1)[1].strip() != "0" for l in PARAMS.read_text().splitlines()
                     if l.startswith("RmProfilingAdminOnly:")), True)
    restricted, why = probe()()
    assert restricted == expected, f"the probe says restricted={restricted} while the driver says {expected}: {why}"


def test_the_capture_requests_counters_only_when_it_may_have_them():
    """Static, because the command line is built in a step no test can run without a GPU and a container."""
    _, cell = nbsource.cell_containing("inner = f'/opt/nsys-host/target-linux-x64/nsys profile")
    assert "gpu_counters_admin_only()" in cell, "the lane no longer asks the driver before requesting counters"
    assert "{gpu_metrics_flags}" in cell, "the counter flags are pasted into the command line unconditionally again"
    assert "--gpu-metrics-devices" not in cell.split("inner = f'", 1)[1].split("'", 1)[0], \
        "the profile command hard-codes --gpu-metrics-devices, which nsys rejects outright where counters are root-only"
    assert 'gpu_metrics_flags = "" if counters_restricted' in cell, \
        "the flags are not withheld when the driver restricts counters"


def test_a_profile_without_counters_says_so_where_a_reader_will_find_it():
    """In the artifact and in the run log, with the reason, because absent data must not read as measured zero."""
    _, cell = nbsource.cell_containing("inner = f'/opt/nsys-host/target-linux-x64/nsys profile")
    assert '"gpu_metrics": nsys_gpu_metrics' in cell, "the correlation artifact does not record whether counters were collected"
    assert '"collected": not counters_restricted' in cell and '"reason": counters_reason' in cell, \
        "the record does not carry both what was collected and why"
    assert "must not be read as zero" in cell, "nothing warns the reader that absent counter data is absent rather than zero"
    assert "gpu_counters=nsys_gpu_metrics[\"collected\"]" in cell, "the step's own record does not carry whether counters were collected"


def test_the_trace_domains_omit_the_one_that_hangs_this_build():
    """Measured, not preferred: with `opengl` the target stopped at 28.2s inside extension startup and was
    killed at the window edge on every attempt, and without it every other domain set completed and exited 0
    (`assets/nsys_domain_probe.sh`, five launches of the run's own probe against its own warm cache). The
    domain is cheap to ask for and easy to add back by someone reading the list rather than the note, which is
    why the absence is a test and not only a comment.
    """
    domains = [d.strip() for d in nbsource.knob_default("NSYS_TRACE").split(",")]
    assert "opengl" not in domains, "tracing opengl hangs this Kit build partway through extension startup, and the lane then captures nothing"
    for required in ("cuda", "cuda-hw", "nvtx", "vulkan"):
        assert required in domains, f"{required} is what the lane's evidence rests on and it is no longer traced"


def test_a_target_that_stopped_is_not_reported_as_a_window_that_was_too_short():
    """The two were indistinguishable, which is what sent the first investigation after the window."""
    _, cell = nbsource.cell_containing("inner = f'/opt/nsys-host/target-linux-x64/nsys profile")
    assert '"killed_at_window_edge"' in cell and '"exited_on_its_own"' in cell, \
        "the step does not record which of the two outcomes the profiled launch had"
    assert '"last_kit_startup_line"' in cell, "a target killed mid-startup does not say where it stopped, which is the whole diagnosis"
    assert "assets/nsys_domain_probe.sh" in cell, "the failure does not point at the experiment that settles this class"


def test_a_rejected_command_line_is_reported_as_one():
    """The old message blamed the target for the profiler's arguments, which is where the day went."""
    _, cell = nbsource.cell_containing("inner = f'/opt/nsys-host/target-linux-x64/nsys profile")
    assert '"usage: nsys profile" in line' in cell, "nothing distinguishes a rejected command line from a capture that failed"
    assert "rather than the target" in cell, "the failure does not tell the reader which of the two failed"


def test_a_recaptured_report_does_not_inherit_the_previous_attempts_export():
    """`nsys stats` derives a SQLite export once and refuses one older than its report rather than refreshing it.

    A resumed run recaptures into the run directory it is resuming, so the report is new and the export is the
    previous attempt's: the exact case the tool stops on. The export is dropped with the report it belongs to,
    ahead of every summary, rather than re-derived four times over by `--force-export`.
    """
    _, cell = nbsource.cell_containing("inner = f'/opt/nsys-host/target-linux-x64/nsys profile")
    assert 'glob("cold_persistent.sqlite*")' in cell, "a stale export from an earlier attempt is left beside the new report"
    assert "stale.unlink()" in cell, "the stale export is found and not removed"
    assert cell.index("stale.unlink()") < cell.index('"stats", "--report"'), \
        "the export is removed after the summaries that would have read it"
    assert '"--force-export' not in cell, \
        "a summary passes --force-export, re-exporting the trace once per report to work around a file that should not be there"


def test_every_summary_of_the_trace_is_checked_and_kept():
    """Three of the four calls wrote the tool's error into a file named like a report and carried on.

    They ran first, failed on the stale export, and were recorded as artifacts; the run stopped only when it
    reached the one call that checks its exit status. The output is still written when a call fails, because
    what nsys said is the evidence, and the assertion follows the write.
    """
    _, cell = nbsource.cell_containing("inner = f'/opt/nsys-host/target-linux-x64/nsys profile")
    body = cell[cell.index("for report_name in"):]
    write = body.index("atomic_write_text(stats_out")
    check = body.index("assert stats_proc.returncode == 0")
    assert write < check, "the summary is checked before its output is written, so a failed summary leaves no evidence"
    assert "rather than a summary" in body[check:], \
        "the failure does not say that the artifact holds the tool's message rather than a summary"
