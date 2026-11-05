"""The card this run places work on is named by identity, and named before anything can hold the wrong one.

This workstation gives its two cards two conflicting enumerations. The site publishes the shared Max-Q as
/dev/nvidia0, so NVML minor 0 is the shared card; CUDA orders the administrative Workstation Edition first, so
CUDA ordinal 0 is the other one. Slurm writes the CUDA ordinal into CUDA_VISIBLE_DEVICES for a shard
allocation, and the previous full run's banner recorded exactly that: `gres/shard:user=8 ... visible 0`.

These tests hold the three properties that make the scope real: it is a UUID, it is exported before any CUDA
context can exist, and every launch either states it or is asserted against it.
"""
from __future__ import annotations

import re

import nbsource

MAXQ_UUID = "GPU-0663d34b-8e26-1cbf-1839-95829593d38c"
SBATCH = nbsource.P1_ROOT / "run_full.sbatch"
# What the previous full run's own banner said it was given, which is the defect in one line.
THE_BANNER_SLURM_WROTE = ("p1 run start 2026-08-09T17:48:17Z job 2672 mode test profile single "
                          "alloc gres/shard:user=8 visible 0")


def test_the_scope_is_set_before_any_cuda_module_is_imported():
    index, cell = nbsource.cell_containing("DT_P1_RUN_GPU_UUID = os.environ.setdefault")
    assert cell.index('os.environ["CUDA_VISIBLE_DEVICES"] = DT_P1_RUN_GPU_UUID') < cell.index("import cupy as cp"), \
        "CuPy is imported before the scope is set, and a CUDA context binds the ordinal it was created with"
    for module in ("import cupy as cp", "import warp as wp", "import cudf", "import cuml", "import rmm"):
        assert cell.index('os.environ["CUDA_VISIBLE_DEVICES"]') < cell.index(module), \
            f"{module} is imported before the device scope is set"
    earlier = [i for i, source in nbsource.code_cells() if i < index and "cupy" in source]
    assert not earlier, f"a cell before the scope cell already touches CuPy: {earlier}"


def test_the_scope_is_a_uuid_because_the_two_indices_disagree():
    _, cell = nbsource.cell_containing("DT_P1_RUN_GPU_UUID = os.environ.setdefault")
    assert MAXQ_UUID in cell, "the shared team card is no longer named by UUID in the scope cell"
    assert re.search(r'os\.environ\["CUDA_VISIBLE_DEVICES"\]\s*=\s*DT_P1_RUN_GPU_UUID', cell), \
        "the scope is set from something other than the UUID variable"
    # An index would be ambiguous on this host, which is the whole point.
    assert "visible 0" in THE_BANNER_SLURM_WROTE and not THE_BANNER_SLURM_WROTE.endswith(MAXQ_UUID), \
        "the recorded defect no longer describes an index, so this test is guarding nothing"


def test_the_frozen_configuration_and_the_live_process_cannot_disagree():
    """The knob reads the same environment variable section 3.1 read, and asserts the live scope against it."""
    assert nbsource.knob_default("RUN_GPU_UUID") == "DT_P1_RUN_GPU_UUID", \
        "RUN_GPU_UUID no longer defaults to the variable the scope was actually set from"
    _, cell = nbsource.cell_containing('RUN_GPU_UUID = knob("RUN_GPU_UUID"')
    assert 'assert os.environ.get("CUDA_VISIBLE_DEVICES") == RUN_GPU_UUID' in cell, \
        "the frozen configuration can now claim a card the process is not scoped to"


def test_warp_proves_the_scope_against_the_hardware():
    _, cell = nbsource.cell_containing("_warp_dev = wp.get_device(WARP_DEVICE)")
    assert "_warp_dev.uuid == DT_P1_RUN_GPU_UUID" in cell, \
        "the resolved Warp device's identity is no longer checked against the scoped card"
    assert "str(_warp_dev.pci_bus_id).upper() == _scoped_bus" in cell, \
        "the PCI address check is gone, so an ordinal is trusted again"
    assert cell.index("_scoped_bus = ") < cell.index("assert _warp_dev.uuid"), \
        "the comparison reads a name bound after it"


def test_the_allowed_cards_are_exactly_the_visible_ones():
    _, cell = nbsource.cell_containing("RUN_GPUS = _gpus if")
    assert "assert len(RUN_GPUS) == GPU_COUNT_EXPECTED" in cell, \
        "the card count is an inequality again, which a two-card host satisfies whatever the run is scoped to"
    assert 'sorted(g["uuid"] for g in RUN_GPUS) == sorted(CUDA_SCOPE_UUIDS)' in cell, \
        "site policy and the CUDA scope are no longer required to describe the same set of cards"


def test_the_sampler_reads_only_the_cards_this_run_may_use():
    _, cell = nbsource.cell_containing("class ComputeTelemetry:")
    assert '_sampled_uuids = {g["uuid"] for g in RUN_GPUS}' in cell, \
        "telemetry samples every card NVML enumerates, including ones this run holds no claim on"
    assert "for i, h in self._handles:" in cell, "the sample loop renumbers the handles it kept"
    assert "assert len(self._handles) == len(RUN_GPUS)" in cell, \
        "a card that cannot be sampled would leave its cost unrecorded"
    # The NVML index has to survive into the column name, because the per-phase summary indexes device
    # totals by that integer.
    assert 'row[f"gpu{i}_util_pct"]' in cell and 'row[f"job_gpu{i}_mem_gb"]' in cell, \
        "the column names no longer carry the NVML index the summary reads them back by"


def test_every_gpu_launch_names_its_card():
    _, step = nbsource.cell_containing("def gpu_step_cmd(")
    assert "export CUDA_VISIBLE_DEVICES={device_uuid or device_index}" in step
    _, lane = nbsource.cell_containing("def run_capture_lane(")
    assert "export CUDA_VISIBLE_DEVICES={lane_device}" in lane, \
        "the capture lane inherits whatever scope srun writes into its step"
    assert 'lane_device = RUN_GPUS[lane_idx % len(RUN_GPUS)]["uuid"] if isinstance(lane_idx, int) else RUN_GPUS[0]["uuid"]' in lane, \
        ("the device is chosen from the lane label, and the label is a number for a device lane and a word for a "
         "single-lane study: indexing with it unconditionally made the factorial study raise before it launched")
    _, tool = nbsource.cell_containing("RENDER_TOOL_PATH_CHECK:")
    assert 'tool_env["CUDA_VISIBLE_DEVICES"] = RUN_GPUS[0]["uuid"]' in tool, \
        "the deployed render command runs on an inherited scope"


def test_the_diagnostic_discovery_runs_without_a_scope_the_tool_ignores():
    _, cell = nbsource.cell_containing('subprocess.run(["dcgmi", "discovery", "-l"]')
    assert 'subprocess.run(["dcgmi", "discovery", "-l"], capture_output=True, text=True, env=_dcgm_env)' in cell, \
        "discovery inherits CUDA_VISIBLE_DEVICES, which dcgmi answers with a warning paragraph"


def test_the_submission_script_overrides_what_slurm_wrote():
    text = SBATCH.read_text()
    assert f'export DT_P1_RUN_GPU_UUID="${{DT_P1_RUN_GPU_UUID:-{MAXQ_UUID}}}"' in text, \
        "the submission script does not pin the shared card"
    assert 'export CUDA_VISIBLE_DEVICES="$DT_P1_RUN_GPU_UUID"' in text
    assert text.index("export CUDA_VISIBLE_DEVICES") < text.index("nbconvert"), \
        "the scope is exported after the notebook has already started"
