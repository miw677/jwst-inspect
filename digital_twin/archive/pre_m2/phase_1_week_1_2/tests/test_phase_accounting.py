"""A per-phase resource row is charged to whoever incurred it, over the time it actually took.

Every one of the four defects this guards against made the numbers larger than the truth, which is why none of
them looked wrong in review. The bars here are the run that produced them: a 917-second render phase that
reported 1,221 GPU-active seconds and a 95.59 GB peak, on a job whose own footprint was 27.1 GiB.
"""
from __future__ import annotations

import nbsource

# reports/phase_summary.csv, run 20260809T191423Z_full_scientific, the "8.3 render baseline" row.
THE_ROW_THAT_WAS_WRONG = {"wall_s": 917.0, "gpu_active_s": 1221.0, "peak_gpu_mem_gb": 95.59}


def test_wall_time_is_a_clock_and_not_a_sample_count():
    _, cell = nbsource.cell_containing("phase_summary_rows = []")
    assert "wall_s = len(grp) * TELEMETRY_INTERVAL_S" not in cell, \
        "a phase is charged one interval per sample again, including the extra sample each transition takes"
    assert "wall_s = _phase_walls[phase_name]" in cell
    assert "_phase_walls = {name: max((_phase_starts[i + 1] if i + 1 < len(_phase_starts) else _run_end_ts) - start, 0.0)" in cell, \
        "a phase's wall clock is no longer the span to the next phase's first sample"
    # The span form is only exact while each phase is one contiguous block, so that has to be checked.
    assert 'assert len(_phase_names) == int(tel_pdf["phase"].ne(tel_pdf["phase"].shift()).sum())' in cell


def test_a_transition_takes_one_sample_and_not_two():
    _, cell = nbsource.cell_containing("def set_phase(self, name):")
    body = cell[cell.index("def set_phase(self, name):"):cell.index("def _sample(self):")]
    assert body.count("self.rows.append(self._sample())") == 1, \
        "the transition samples twice again, which puts two seconds of phantom wall clock into every phase"
    assert body.index("self.phase = name") < body.index("self.rows.append"), \
        "the one sample is taken under the outgoing name, so a phase shorter than the interval has no row"


def test_memory_is_reported_by_scope_and_never_pooled():
    _, cell = nbsource.cell_containing("phase_summary_rows = []")
    for column in ("job_peak_gpu_mem_gb", "device_peak_gpu_mem_gb", "cotenant_peak_gpu_mem_gb", "cotenant_procs_max"):
        assert f'"{column}"' in cell, f"the summary no longer separates {column} from the other memory scopes"
    assert '"peak_gpu_mem_gb":' not in cell, \
        "the unscoped memory column is back, and on a shared card it reports whoever else is on it"
    assert THE_ROW_THAT_WAS_WRONG["peak_gpu_mem_gb"] > 90.0, \
        "the recorded defect no longer describes a whole-device reading, so this test guards nothing"


def test_an_aggregate_across_cards_is_named_as_one():
    _, cell = nbsource.cell_containing("phase_summary_rows = []")
    assert "gpu_active_device_s" in cell and "gpu_energy_device_kj" in cell, \
        "a sum across cards is presented as a job metric again"
    assert '"gpu_active_s"' not in cell and '"gpu_energy_kj"' not in cell
    # Active time is now a fraction of the phase's own wall clock, so it cannot exceed it per card.
    assert 'float(sum((grp[f"gpu{g}_util_pct"] > 5).mean() for g in tel_gpu_ids)) * wall_s' in cell


def test_bytes_are_summed_as_bytes():
    _, sampler = nbsource.cell_containing("class ComputeTelemetry:")
    for column in ("disk_read_mb", "disk_write_mb", "net_sent_mb", "net_recv_mb", "sample_span_s"):
        assert f'"{column}":' in sampler, f"the sampler no longer records the absolute {column} delta"
    _, summary = nbsource.cell_containing("phase_summary_rows = []")
    assert 'io_mb = float((grp["disk_read_mb"] + grp["disk_write_mb"]).sum())' in summary, \
        "the byte total is a mean of rates times a nominal interval again, which the transition samples break"


def test_a_contained_child_is_this_jobs_child():
    _, cell = nbsource.cell_containing("class ComputeTelemetry:")
    assert 'self._job_cgroup_tag = f"job_{SLURM_PARENT_JOB}/" if SLURM_PARENT_JOB else ""' in cell, \
        "ownership is a process-tree question again, and every Kit render runs outside this process's tree"
    assert "def _owns(self, pid, tree_pids):" in cell
    assert "if pid in tree_pids:" in cell, "a direct child is no longer owned"
    assert "self._pid_owned[pid] = False" in cell, \
        "a process this host will not describe is claimed rather than left to the co-tenant column"
    assert "self.attribution_scope" in cell, "the run no longer records which scope its attribution had"


def test_the_processes_that_are_not_ours_are_recorded_rather_than_discarded():
    _, cell = nbsource.cell_containing("class ComputeTelemetry:")
    assert 'row[f"cotenant_gpu{i}_mem_gb"] = cotenant_bytes / 1024**3' in cell
    assert 'row[f"cotenant_gpu{i}_procs"] = cotenant_procs' in cell
    _, fig = nbsource.cell_containing("ax_norm.set_ylabel(\"capacity-normalized pressure (%)\")")
    assert 'tel_host[f"cotenant_gpu{g}_mem_gb"]' in fig, \
        "the figure draws a job line against a device line with nothing to explain the gap"


def test_the_job_is_held_to_the_slices_it_asked_for():
    _, cell = nbsource.cell_containing("RUN_JOB_PEAK_GPU_MEM_GB = ")
    assert "assert RUN_JOB_PEAK_GPU_MEM_GB <= GPU_SLICE_BUDGET_GB * PHASE_MEM_HEADROOM" in cell
    assert "assert RUN_JOB_PEAK_GPU_MEM_GB > 0.0 or not SLURM_PARENT_JOB" in cell, \
        "a run inside an allocation may attribute nothing to itself and still pass"
    assert nbsource.knob_default("PHASE_MEM_HEADROOM") == 1.15


def test_the_energy_axis_says_whose_energy_it_is():
    _, cell = nbsource.cell_containing("ax_e.set_title(\"Quality against energy\"")
    assert "whole-device energy counter, shared card" in cell, \
        "the energy axis no longer says it is a whole-card reading"
    assert "nvmlDeviceGetTotalEnergyConsumption differenced across a block on the device the block named by UUID" in cell, \
        "the figure no longer records how its energy was attributed, which is the part that is right about it"
