"""The run asks for memory and lets the site say how many slices that is.

At 2026-08-10T18:50Z the shared card was republished from 16 slices to 32. No hardware changed and no line of
this repository changed, but every `--gres=shard:user:8` in it went from meaning 45.8 GiB to meaning 22.9 GiB,
and from sitting at the site per-job ceiling to sitting at twice it. The class of defect is a slice count
written down as though it were an amount of memory: it is a fraction of a card, and what the fraction is worth
is a site knob nobody here controls.

These are the properties that keep that from happening twice: the amount is what the run states, the count is
derived from it against the site's own published budget, the default is inside the ceiling so a member needs no
privilege to reproduce the run, and anything above the ceiling names who allowed it.
"""
from __future__ import annotations

import ast
import math
import re
from pathlib import Path

import nbsource

P1_ROOT = Path(nbsource.NB_PATH).parent
SITE = Path("/data/shared/project/gpu-shard.env")


def knob_text(name):
    """The `knob(...)` call for one knob, as source, so a test can read how its default is computed."""
    _index, node = nbsource.knob_call(name)
    return ast.unparse(node)


def site_numbers():
    return dict(line.split("=", 1) for line in SITE.read_text().splitlines()
                if "=" in line and not line.lstrip().startswith("#"))


def test_the_slice_count_is_derived_from_the_amount_and_not_written_down():
    """TEAM_SHARDS is a quotient, not a literal. A literal is what silently halved."""
    source = knob_text("TEAM_SHARDS")
    assert "RUN_GPU_MEM_MIB" in source and "_slice_mib" in source, (
        f"TEAM_SHARDS no longer derives from an amount and a site budget: {source.strip()[:200]}")
    assert not re.search(r'knob\("TEAM_SHARDS",\s*\d+\s*,', source), (
        "TEAM_SHARDS is a written-down slice count again, which is the shape that went from meaning 45.8 GiB "
        f"to meaning 22.9 GiB without being edited: {source.strip()[:200]}")


def test_the_amount_cites_a_job_scoped_measurement_and_not_a_device_reading():
    """The old sizing came from a 27.1 GiB device reading that included the desktop session and every co-tenant.

    That is the same conflation the per-phase accounting split into job, device and co-tenant columns, and it
    is why the run reserved 45.8 GiB to use under 8. The knob has to say which kind of reading it is.
    """
    measured = nbsource.knob_default("RUN_GPU_MEM_MEASURED_MIB")
    assert 6000 < measured < 12000, (
        f"the measured peak is {measured} MiB; the largest launch in run 20260809T191423Z was 7735 MiB "
        "process-scoped, and a number far off that is either a device reading or a stale one")
    _index, node = nbsource.knob_call("RUN_GPU_MEM_MEASURED_MIB")
    note = next(kw.value.value for kw in node.keywords if kw.arg == "source_note")
    assert "process-scoped" in note and "20260809T191423Z" in note, note
    assert "device" in note, "the note has to say what the reading it replaced was, or it gets replaced back"


def test_the_default_request_stays_inside_the_site_ceiling():
    """A member reproducing this run holds no grant and no elevated qos, so the default has to fit without one."""
    numbers = site_numbers()
    slice_mib, ceiling = int(numbers["GPU_SHARD_BUDGET_MIB"]), int(numbers["GPU_SHARD_MAX_PER_JOB"])
    measured = nbsource.knob_default("RUN_GPU_MEM_MEASURED_MIB")
    headroom = nbsource.knob_default("GPU_MEM_HEADROOM")
    slices = math.ceil(round(measured * headroom) / slice_mib)
    assert slices <= ceiling, (
        f"the default asks for {round(measured * headroom)} MiB, which is {slices} of today's {slice_mib} MiB "
        f"slices against a ceiling of {ceiling}. A member submitting it has it clamped or denied, so the run "
        "stops being reproducible by anyone without an admin grant")
    assert slices * slice_mib > measured, (
        f"{slices} slice(s) budget {slices * slice_mib} MiB against a measured {measured} MiB peak, which is "
        "not headroom, it is a coin toss")


def test_the_headroom_is_more_than_none_and_less_than_a_reservation():
    headroom = nbsource.knob_default("GPU_MEM_HEADROOM")
    assert 1.0 < headroom <= 3.0, (
        f"a headroom of {headroom} is either no allowance for a scene the run has not rendered before, or it is "
        "the 5.9x over-reservation this replaced")


def test_going_above_the_ceiling_requires_a_recorded_grant():
    """Not because the scheduler will refuse it here: the owner's uid is exempt from the submit filter's clamp.

    Because an allocation nobody has to justify is how eight slices sized from a device reading survived four
    months. The dual-GPU profile already works this way and this follows it.
    """
    _, cell = nbsource.cell_containing("assert TEAM_SHARDS <= GPU_SHARD_MAX_PER_JOB")
    guard = next(line for line in cell.split("\n") if "assert TEAM_SHARDS <= GPU_SHARD_MAX_PER_JOB" in line)
    assert "SHARD_CEILING_GRANT" in guard, (
        f"nothing but the site ceiling stands between this run and half the shared card: {guard.strip()}")
    assert nbsource.knob_default("SHARD_CEILING_GRANT") == "", \
        "the grant defaults to non-empty, so the ceiling is not a ceiling"


def test_the_elevated_qos_follows_the_grant_rather_than_being_the_default():
    """The normal qos denies an over-ceiling request rather than clamping it, so a grant without the qos is dead.

    Equally, an elevated qos without a grant is what an earlier revision removed: SLURM_STEP_QOS defaulted to
    admin, which no member reproducing the run would hold.
    """
    source = knob_text("SLURM_STEP_QOS")
    assert "SHARD_CEILING_GRANT" in source, f"the qos does not follow the grant: {source.strip()[:200]}"
    assert re.search(r"""['"]normal['"] if not SHARD_CEILING_GRANT""", source), (
        f"ordinary qos is no longer the ungranted default: {source.strip()[:200]}")


def test_the_submission_script_states_the_amount_and_checks_its_own_directive():
    """The `#SBATCH --gres=` line is a literal that sbatch reads before the script runs, so it cannot be derived.

    What it can do is say what it believes that literal is worth and refuse to run when the site disagrees,
    which is the check tonight's re-slicing needed and nothing had.
    """
    sbatch = (P1_ROOT / "run_full.sbatch").read_text()
    amount = int(re.search(r"DT_P1_RUN_GPU_MEM_MIB:-(\d+)", sbatch).group(1))
    slices = int(re.search(r"--gres=shard:user:(\d+)", sbatch).group(1))
    slice_mib = int(site_numbers()["GPU_SHARD_BUDGET_MIB"])
    assert math.ceil(amount / slice_mib) == slices, (
        f"the script asks the scheduler for {slices} slice(s) and tells the notebook to expect {amount} MiB, "
        f"which is {math.ceil(amount / slice_mib)} of today's {slice_mib} MiB slices")
    assert "GPU_SHARD_BUDGET_MIB" in sbatch, \
        "the script never reads what a slice is worth, so it cannot notice the next re-slicing"
    assert "DT_P1_SHARD_CEILING_GRANT" in sbatch, \
        "the script asks for more than a member may hold and records no grant"


def test_the_run_records_what_it_asked_for_beside_what_it_held():
    """The record is what a reviewer reads a month later, and it is where the 27.1 GiB claim should have died."""
    _, cell = nbsource.cell_containing('"team_shards_requested": TEAM_SHARDS')
    for field in ("gpu_mem_requested_mib", "gpu_mem_measured_mib", "site_slice_budget_mib",
                  "site_shard_ceiling", "shard_ceiling_grant", "step_qos"):
        assert f'"{field}"' in cell, f"the allocation record does not carry {field}"


def test_the_standalone_step_asks_for_what_the_parent_holds():
    """A step that requests its own resources and the job around it must agree, whatever the ladder is that day."""
    source = knob_text("STANDALONE_GRES")
    assert "TEAM_SHARDS" in source, (
        f"the standalone request no longer follows the derived count: {source.strip()[:200]}")
