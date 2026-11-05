"""Where a device scope has to be removed when the launcher puts it back.

The notebook removed CUDA_VISIBLE_DEVICES from the environment it handed the diagnostic and asserted on the
tool's own complaint about the variable, and the run still failed on that assertion. srun writes the variable
into the step it launches from the job's allocation, so the removal happened one process too early.
"""
from __future__ import annotations

import shlex

import nbsource

# What dcgmi said, from the run log of job 2646.
THE_TOOLS_COMPLAINT = ("WARNING: CUDA_VISIBLE_DEVICES is set to 0 on dcgmi process. This does not affect which "
                       "GPUs are selected for diagnostics")


def test_the_removal_happens_inside_the_step():
    _, cell = nbsource.cell_containing("def dcgm_diag_cmd(dcgm_id):")
    body = cell[cell.index("def dcgm_diag_cmd(dcgm_id):"):cell.index("if DCGM_DIAG:")]
    assert '"unset CUDA_VISIBLE_DEVICES; exec "' in body, \
        "the step still inherits the device scope srun writes into it"
    assert body.index('"srun"') < body.index("unset CUDA_VISIBLE_DEVICES"), \
        "the unset is outside the srun command, which is where it already was and did not work"


def test_the_scope_is_still_the_gpu_list_and_still_the_allocated_cards():
    """Removing the variable must not be mistaken for widening the scope."""
    _, cell = nbsource.cell_containing("def dcgm_diag_cmd(dcgm_id):")
    assert '"--gpuList", str(dcgm_id)' in cell, "the real scope, the DCGM id list, is gone"
    assert 'any(g["uuid"] in line for g in RUN_GPUS)' in cell, \
        "the id list is no longer built from the UUIDs of the cards this run may use, so it could name any card"
    assert "none of the UUIDs this run may use appear in dcgmi discovery" in cell, \
        "an empty id list would run the diagnostic with no scope at all"


def test_the_tools_own_complaint_is_still_a_failure():
    _, cell = nbsource.cell_containing("ignoring a device scope it was given")
    assert '_ignored = [l for l in lines if "CUDA_VISIBLE_DEVICES" in l]' in cell
    assert "assert not _ignored" in cell, "the tool can say it is ignoring its scope again without the run stopping"
    # The bar is exactly the line the run produced.
    assert [line for line in [THE_TOOLS_COMPLAINT] if "CUDA_VISIBLE_DEVICES" in line], \
        "the recorded complaint would not be caught by the check that exists to catch it"


def test_the_command_is_quoted_for_the_shell_it_now_goes_through():
    """A shell between the launcher and the tool needs the argv quoted; the notebook builds it with shlex."""
    _, cell = nbsource.cell_containing("def dcgm_diag_cmd(dcgm_id):")
    assert 'shlex.quote(a) for a in inner' in cell, "the argv is pasted into a shell command unquoted"
    inner = ["dcgmi", "diag", "-r", "3", "--gpuList", "1"]
    rebuilt = "unset CUDA_VISIBLE_DEVICES; exec " + " ".join(shlex.quote(a) for a in inner)
    assert shlex.split(rebuilt)[3:] == inner, "the quoted command does not reconstruct the diagnostic's argv"
    assert "import shlex" in "\n".join(source for _index, source in nbsource.code_cells()), "shlex is used and never imported"


def test_running_in_the_notebook_process_is_left_alone():
    """With DCGM_SEPARATE_STEP off there is no launcher to put the variable back, and no shell to add."""
    _, cell = nbsource.cell_containing("def dcgm_diag_cmd(dcgm_id):")
    body = cell[cell.index("def dcgm_diag_cmd(dcgm_id):"):cell.index("if DCGM_DIAG:")]
    assert body.index("if not DCGM_SEPARATE_STEP:\n        return inner") < body.index("unset CUDA_VISIBLE_DEVICES"), \
        "the in-process path now goes through a shell it does not need"
    assert '_dcgm_env = {k: v for k, v in os.environ.items() if k != "CUDA_VISIBLE_DEVICES"}' in \
        nbsource.cell_containing("ignoring a device scope it was given")[1], \
        "the in-process path lost the environment scrub that is the only removal it gets"


def test_the_diagnostic_walks_the_allowed_cards_and_not_the_visible_ones():
    """This node enumerates the administrative card first, so the two lists differ off a Slurm allocation.

    NVML index 0 is the administrative card at PCI C1, minor 1; the shared team card is index 1, minor 0, which
    is the /dev/nvidia0 the site file publishes in slices. A diagnostic over the visible list stress-tests both.
    """
    _, cell = nbsource.cell_containing("dcgm_gpu_ids")
    assert "for g in _gpus" not in cell, "the diagnostic is scoped by what is visible rather than by what is allowed"


def test_the_allowed_list_comes_from_the_site_file_and_not_from_an_enumeration_order():
    _, cell = nbsource.cell_containing("RUN_GPUS = _gpus if")
    assert '_shard_site["GPU_SHARD_DEVICE"]' in cell, \
        "the team card is identified by something other than the site's own definition of it"
    assert 'g["minor"] == GPU_SHARD_MINOR' in cell, \
        "the card is matched by an enumeration index, which NVML and DCGM number differently"
    assert 'GPU_PROFILE == "dual" and DUAL_GPU_GRANT.strip()' in cell, \
        "the recorded grant no longer opens the second card, or opens it without being recorded"


def test_a_lane_cannot_index_past_the_allowed_cards():
    _, cell = nbsource.cell_containing("def gpu_step_cmd(")
    assert 'device_uuid = RUN_GPUS[device_index]["uuid"]' in cell, \
        "a lane index still selects from every visible card, so lane 0 names whichever card enumerates first"
    _, guard = nbsource.cell_containing("RUN_GPUS = _gpus if")
    assert "assert 1 <= GPU_LANES <= len(RUN_GPUS)" in guard, "lanes are bounded by the visible count again"
