"""w77: the per-phase resource table charges this job for what this job used.

Four separate defects made `reports/phase_summary.csv` unreadable as a resource record, and each of them made
the numbers larger than the truth rather than smaller, so nothing looked wrong:

  peak_gpu_mem_gb  read whole-device memory and reported 89 to 95 GB in every row of a run whose own peak was
                   27.1 GiB. On a shared workstation that column is a reading of whoever else was on the card.
  gpu_active_s     and gpu_energy_kj summed across devices, so a 917-second phase reported 1,221 GPU-active
                   seconds. A sum across cards is aggregate device-seconds; it is not a job metric and must
                   not be named as one.
  wall_s           was a sample count multiplied by the sampling interval, which counts the two extra samples
                   set_phase() takes at each transition as two whole seconds of work.
  job_gpu1_mem_gb  the column that was actually job-scoped read 0.00 for all 3,511 samples, because every Kit
                   render runs in an srun child outside the parent's process tree and the attribution asked
                   psutil for children it could never see.

The last one is the interesting one, and its fix is the one the rest hang off. A contained render is not this
process's child, but it is this job's: Slurm puts it in a cgroup named after the job, and the notebook already
reads exactly that path in pid_slurm_step() to attribute the latency probe's memory. Ownership therefore
becomes a question the sampler can answer for every process on the card, this run's or anyone else's, and the
processes that answer no are the co-tenants. Recording them is free, and it is the only honest way to read a
whole-device column on a card the run does not hold alone.

Bytes moved are accumulated as bytes rather than averaged as rates. A phase's io_mb was a mean of per-sample
rates multiplied by the interval, which is only the true total when every sample spans exactly one interval,
and the samples set_phase() takes back to back span microseconds.
"""

# ---------------------------------------------------------------- 5.3, ownership is a cgroup question
DOC_OLD = '''    """Background sampler recording whole-host CPU, RAM, disk, network, and per-GPU state plus job-attributed columns (this process tree's CPU time, resident memory, and per-process GPU memory; cgroup CPU when the kernel runs inside a Slurm cgroup), tagged by pipeline phase with NVTX ranges for Nsight sessions."""'''
DOC_NEW = '''    """Background sampler recording whole-host CPU, RAM, disk, network and per-GPU state beside job-scoped columns, tagged by pipeline phase with NVTX ranges for Nsight sessions.

    Job-scoped means this Slurm job rather than this process tree. A contained Kit render is not a child of the
    kernel, so a process-tree attribution reports zero for every GPU step the run actually spends its time in;
    it is a member of the job's cgroup, which is the same thing pid_slurm_step() reads to attribute the latency
    probe's memory. Every compute process on the card is classified once by that question, and the ones that
    answer no are recorded as co-tenants instead of being discarded, because a whole-device column on a shared
    card cannot be read without knowing who else was on it.
    """'''

OWNER_OLD = '''        self._prev_cg_usec = self._cgroup_cpu_usec()
        self._thread = threading.Thread(target=self._loop, daemon=True)'''
OWNER_NEW = '''        self._prev_cg_usec = self._cgroup_cpu_usec()
        # Membership of this job's cgroup, which is what a contained srun child shares with the kernel and a
        # co-tenant does not. The mechanism is the one pid_slurm_step() already uses to attribute the latency
        # probe's memory, and the last full run proved it reaches inside the container: every launch in
        # render_baseline_sidecar.json carries the job.step its Kit process was found in.
        #
        # Outside an allocation there is no such cgroup: the notebook's steps become standalone jobs of their
        # own and share nothing with the kernel but a user id, which is not evidence of anything on a
        # workstation this user also has a desktop session on. That case is recorded as the narrower scope it
        # is rather than guessed at, and the closing assertion in 13.3 is scoped to match.
        self.attribution_scope = "this Slurm job's cgroup and this process tree" if SLURM_PARENT_JOB else "this process tree only"
        self._job_cgroup_tag = f"job_{SLURM_PARENT_JOB}/" if SLURM_PARENT_JOB else ""
        self._pid_owned = {}
        self._thread = threading.Thread(target=self._loop, daemon=True)
    def _owns(self, pid, tree_pids):
        """Whether one GPU process belongs to this run: this process tree, or this job's cgroup.

        The answer is cached per pid because it cannot change for the life of a process and the sampler asks it
        of every process on the card once a second for hours.
        """
        if pid in tree_pids:
            return True
        if not self._job_cgroup_tag:
            return False
        if pid not in self._pid_owned:
            try:
                self._pid_owned[pid] = self._job_cgroup_tag in Path(f"/proc/{pid}/cgroup").read_text()
            except (PermissionError, FileNotFoundError, ProcessLookupError):
                # A process this host will not describe cannot be claimed. Claiming it would move a
                # co-tenant's memory into this job's column, which is the direction this whole section exists
                # to stop being wrong in.
                self._pid_owned[pid] = False
        return self._pid_owned[pid]'''

# One sample per transition, taken after the name changes so the new phase always has a row of its own. The
# old phase's end is the new phase's first sample, which section 13.3 now reads directly.
PHASE_OLD = '''    def set_phase(self, name):
        self.rows.append(self._sample())
        self.phase = name
        self.rows.append(self._sample())'''
PHASE_NEW = '''    def set_phase(self, name):
        # One sample, taken after the name changes, so a phase shorter than the sampling interval still has a
        # row and no pair of rows is taken microseconds apart. The previous form took one under each name at
        # every transition, which put two samples of phantom time into every phase's wall clock and divided a
        # near-zero byte delta by a near-zero interval to produce the rate columns.
        self.phase = name
        self.rows.append(self._sample())'''

SAMPLE_OLD = '''        row = {
            "ts": now, "phase": self.phase,
            "cpu_pct": psutil.cpu_percent(None),
            "ram_gb": psutil.virtual_memory().used / 1024**3,
            "disk_read_mb_s": (disk.read_bytes - self._prev_disk.read_bytes) / span / 1024**2,
            "disk_write_mb_s": (disk.write_bytes - self._prev_disk.write_bytes) / span / 1024**2,
            "net_sent_mb_s": (net.bytes_sent - self._prev_net.bytes_sent) / span / 1024**2,
            "net_recv_mb_s": (net.bytes_recv - self._prev_net.bytes_recv) / span / 1024**2,
            "job_cpu_pct": max(tree_cpu_s - self._prev_tree_cpu_s, 0.0) / span * 100.0,
        }'''
SAMPLE_NEW = '''        # Both forms of every moved-bytes column: the rate, which is what a time series is drawn from, and the
        # absolute delta, which is what a total is summed from. A per-phase total built by averaging rates and
        # multiplying by the nominal interval is only correct when every sample spans exactly that interval,
        # and the transition samples do not.
        row = {
            "ts": now, "phase": self.phase, "sample_span_s": span,
            "cpu_pct": psutil.cpu_percent(None),
            "ram_gb": psutil.virtual_memory().used / 1024**3,
            "disk_read_mb": (disk.read_bytes - self._prev_disk.read_bytes) / 1024**2,
            "disk_write_mb": (disk.write_bytes - self._prev_disk.write_bytes) / 1024**2,
            "net_sent_mb": (net.bytes_sent - self._prev_net.bytes_sent) / 1024**2,
            "net_recv_mb": (net.bytes_recv - self._prev_net.bytes_recv) / 1024**2,
            "disk_read_mb_s": (disk.read_bytes - self._prev_disk.read_bytes) / span / 1024**2,
            "disk_write_mb_s": (disk.write_bytes - self._prev_disk.write_bytes) / span / 1024**2,
            "net_sent_mb_s": (net.bytes_sent - self._prev_net.bytes_sent) / span / 1024**2,
            "net_recv_mb_s": (net.bytes_recv - self._prev_net.bytes_recv) / span / 1024**2,
            "job_cpu_pct": max(tree_cpu_s - self._prev_tree_cpu_s, 0.0) / span * 100.0,
        }'''

GPU_OLD = '''            try:
                procs = pynvml.nvmlDeviceGetComputeRunningProcesses(h)
            except pynvml.NVMLError:
                procs = []
            row[f"job_gpu{i}_mem_gb"] = sum(p.usedGpuMemory or 0 for p in procs if p.pid in tree_pids) / 1024**3'''
GPU_NEW = '''            try:
                procs = pynvml.nvmlDeviceGetComputeRunningProcesses(h)
            except pynvml.NVMLError:
                procs = []
            job_bytes = cotenant_bytes = cotenant_procs = 0
            for p in procs:
                used = p.usedGpuMemory or 0
                if self._owns(p.pid, tree_pids):
                    job_bytes += used
                else:
                    cotenant_bytes += used
                    cotenant_procs += 1
            row[f"job_gpu{i}_mem_gb"] = job_bytes / 1024**3
            # The co-tenant sentinel. These processes were already enumerated and thrown away, and they are the
            # difference between the device column and the job column: without them a reader has no way to tell
            # a card this run filled from a card someone else did.
            row[f"cotenant_gpu{i}_mem_gb"] = cotenant_bytes / 1024**3
            row[f"cotenant_gpu{i}_procs"] = cotenant_procs'''

# ---------------------------------------------------------------- 13.2, the figure draws the co-tenancy too
FIGURE_OLD = '''for g in tel_gpu_ids:
    ax_abs.plot(t_axis, [v * 100.0 / gpu_totals_gb[g] for v in tel_host[f"job_gpu{g}_mem_gb"]], color=util_colors[g % len(util_colors)], linewidth=0.9, label=f"job GPU{g} mem (% of device)")'''
FIGURE_NEW = '''for g in tel_gpu_ids:
    ax_abs.plot(t_axis, [v * 100.0 / gpu_totals_gb[g] for v in tel_host[f"job_gpu{g}_mem_gb"]], color=util_colors[g % len(util_colors)], linewidth=0.9, label=f"job GPU{g} mem (% of device)")
    # Drawn beside the job's own line rather than folded into it: this is a shared card, and the distance
    # between the two lines is the reason a whole-device reading cannot be quoted as a run's peak.
    ax_abs.plot(t_axis, [v * 100.0 / gpu_totals_gb[g] for v in tel_host[f"cotenant_gpu{g}_mem_gb"]], color="#d62728",
                linewidth=0.7, linestyle=":", label=f"co-tenant GPU{g} mem (% of device)")'''

FIGURE_DATA_OLD = '''save_fig(fig, "compute_usage_timeseries.png", data={"samples": len(telemetry_df), "phases": int(telemetry_df["phase"].nunique()), "job_columns": [c for c in tel_host if c.startswith("job_")]}, kind="plot",
         decides="what this job itself consumed over the run, drawn apart from the whole-host pressure a shared workstation's other tenants also shape.",'''
FIGURE_DATA_NEW = '''save_fig(fig, "compute_usage_timeseries.png", data={"samples": len(telemetry_df), "phases": int(telemetry_df["phase"].nunique()),
                                                   "job_columns": [c for c in tel_host if c.startswith("job_")],
                                                   "cotenant_peak_gb": {f"gpu{g}": round(max(tel_host[f"cotenant_gpu{g}_mem_gb"]), 2) for g in tel_gpu_ids},
                                                   "cotenant_peak_procs": {f"gpu{g}": int(max(tel_host[f"cotenant_gpu{g}_procs"])) for g in tel_gpu_ids}}, kind="plot",
         decides="what this job itself consumed over the run, drawn apart from both the whole-host pressure and the co-tenant memory a shared card's other holders account for.",'''

TIMESERIES_PRINT_OLD = '''print(f"telemetry so far: {len(telemetry_df)} samples across {telemetry_df['phase'].nunique()} sections; sampler stays alive through close-out and the packaging script records its own segment")'''
TIMESERIES_PRINT_NEW = '''COTENANT_PEAK_GB = {g: max(tel_host[f"cotenant_gpu{g}_mem_gb"]) for g in tel_gpu_ids}
COTENANT_PEAK_PROCS = {g: int(max(tel_host[f"cotenant_gpu{g}_procs"])) for g in tel_gpu_ids}
JOB_PEAK_GPU_MEM_GB = max(max(tel_host[f"job_gpu{g}_mem_gb"]) for g in tel_gpu_ids)
print(f"telemetry so far: {len(telemetry_df)} samples across {telemetry_df['phase'].nunique()} sections; this job peaked at "
      f"{JOB_PEAK_GPU_MEM_GB:.2f} GB of GPU memory across the card(s) it holds, beside a co-tenant peak of "
      + ", ".join(f"{v:.2f} GB in {COTENANT_PEAK_PROCS[g]} process(es) on GPU{g}" for g, v in COTENANT_PEAK_GB.items())
      + "; sampler stays alive through close-out and the packaging script records its own segment")'''

# ---------------------------------------------------------------- 13.3, the per-phase table
SUMMARY_OLD = '''# Compact per-phase summary (review finding 23): wall time, GPU-active time, GPU energy, peak memory, moved bytes, and artifact count, in execution order.
phase_summary_rows = []
registry_producers = [row["producer"] for row in ARTIFACT_REGISTRY]
tel_pdf = telemetry_df.to_pandas()
for phase_name, grp in tel_pdf.groupby("phase"):
    wall_s = len(grp) * TELEMETRY_INTERVAL_S
    gpu_active_s = float(sum((grp[f"gpu{g}_util_pct"] > 5).sum() for g in tel_gpu_ids)) * TELEMETRY_INTERVAL_S
    gpu_energy_j = float(sum(grp[f"gpu{g}_power_w"].sum() for g in tel_gpu_ids)) * TELEMETRY_INTERVAL_S
    io_mb = float((grp["disk_read_mb_s"] + grp["disk_write_mb_s"]).sum()) * TELEMETRY_INTERVAL_S
    peak_mem_gb = float(max(grp[f"gpu{g}_mem_gb"].max() for g in tel_gpu_ids))
    artifacts = sum(1 for producer in registry_producers if str(producer).startswith(phase_name.split(" ")[0]))
    phase_summary_rows.append({"phase": phase_name, "start_ts": float(grp["ts"].min()), "wall_s": round(wall_s, 1), "gpu_active_s": round(gpu_active_s, 1),
                               "gpu_energy_kj": round(gpu_energy_j / 1000.0, 2), "peak_gpu_mem_gb": round(peak_mem_gb, 2),
                               "io_mb": round(io_mb, 1), "artifacts": artifacts,
                               "mb_per_s": round(io_mb / wall_s, 2) if wall_s else 0.0})
phase_summary_df = dframe("phase summary", sorted(phase_summary_rows, key=lambda r: r["start_ts"]))
phase_summary_path = DIR_REPORTS / "phase_summary.csv"
phase_summary_df.to_csv(str(phase_summary_path) + ".tmp", index=False)
os.replace(str(phase_summary_path) + ".tmp", phase_summary_path)
record_artifact(phase_summary_path, note="per-phase wall, GPU-active, energy, memory, IO, and artifact summary in execution order")'''
SUMMARY_NEW = '''# Compact per-phase summary: wall time, GPU-active device-seconds, GPU energy, this job's own peak memory
# beside the device's and its co-tenants', moved bytes, and artifact count, in execution order.
#
# Every column here is named for the scope it is measured over, because the previous version of this table was
# read as a record of what the run cost and three of its columns were not that. Memory was whole-device on a
# shared card, so it reported 89 to 95 GB for a run whose own peak was 27.1 GiB; GPU-active time and energy
# were summed across cards, so a 917-second phase reported 1,221 GPU-active seconds; and wall time was a count
# of samples, which charges each phase for the extra sample every transition used to take.
phase_summary_rows = []
registry_producers = [row["producer"] for row in ARTIFACT_REGISTRY]
tel_pdf = telemetry_df.to_pandas().sort_values("ts").reset_index(drop=True)
# A phase runs from its own first sample to the first sample of the phase that follows it. That is exact and
# assumes nothing about the sampling cadence, which is what a sample count could not avoid assuming. It holds
# only because a phase is one contiguous block of samples, so that is asserted rather than trusted.
_phase_first = tel_pdf.drop_duplicates("phase", keep="first")
_phase_names = _phase_first["phase"].tolist()
_phase_starts = [float(v) for v in _phase_first["ts"].tolist()]
assert len(_phase_names) == int(tel_pdf["phase"].ne(tel_pdf["phase"].shift()).sum()), (
    "a pipeline phase appears in more than one block of telemetry samples, so its wall clock cannot be read as "
    "the span between its first sample and the next phase's; set_phase() is being called twice with one name")
_run_end_ts = float(tel_pdf["ts"].max())
_phase_walls = {name: max((_phase_starts[i + 1] if i + 1 < len(_phase_starts) else _run_end_ts) - start, 0.0)
                for i, (name, start) in enumerate(zip(_phase_names, _phase_starts))}
for phase_name, grp in tel_pdf.groupby("phase"):
    wall_s = _phase_walls[phase_name]
    # Named aggregate device-seconds, not a job metric: with two cards busy for one second this is two, and
    # calling that "GPU active seconds" of a one-second phase is what the previous column did.
    gpu_active_device_s = float(sum((grp[f"gpu{g}_util_pct"] > 5).mean() for g in tel_gpu_ids)) * wall_s
    gpu_energy_device_j = float(sum(grp[f"gpu{g}_power_w"].mean() for g in tel_gpu_ids)) * wall_s
    # Bytes summed as bytes. Averaging per-sample rates and multiplying by a nominal interval is only the true
    # total when every sample spans that interval.
    io_mb = float((grp["disk_read_mb"] + grp["disk_write_mb"]).sum())
    job_peak_mem_gb = float(max(grp[f"job_gpu{g}_mem_gb"].max() for g in tel_gpu_ids))
    device_peak_mem_gb = float(max(grp[f"gpu{g}_mem_gb"].max() for g in tel_gpu_ids))
    cotenant_peak_mem_gb = float(max(grp[f"cotenant_gpu{g}_mem_gb"].max() for g in tel_gpu_ids))
    cotenant_procs_max = int(max(grp[f"cotenant_gpu{g}_procs"].max() for g in tel_gpu_ids))
    artifacts = sum(1 for producer in registry_producers if str(producer).startswith(phase_name.split(" ")[0]))
    phase_summary_rows.append({"phase": phase_name, "start_ts": float(grp["ts"].min()), "wall_s": round(wall_s, 1),
                               "gpu_active_device_s": round(gpu_active_device_s, 1),
                               "gpu_energy_device_kj": round(gpu_energy_device_j / 1000.0, 2),
                               "job_peak_gpu_mem_gb": round(job_peak_mem_gb, 2),
                               "device_peak_gpu_mem_gb": round(device_peak_mem_gb, 2),
                               "cotenant_peak_gpu_mem_gb": round(cotenant_peak_mem_gb, 2),
                               "cotenant_procs_max": cotenant_procs_max,
                               "io_mb": round(io_mb, 1), "artifacts": artifacts, "samples": int(len(grp)),
                               "mb_per_s": round(io_mb / wall_s, 2) if wall_s else 0.0})
phase_summary_df = dframe("phase summary", sorted(phase_summary_rows, key=lambda r: r["start_ts"]))
phase_summary_path = DIR_REPORTS / "phase_summary.csv"
phase_summary_df.to_csv(str(phase_summary_path) + ".tmp", index=False)
os.replace(str(phase_summary_path) + ".tmp", phase_summary_path)
record_artifact(phase_summary_path, note="per-phase wall clock, aggregate GPU-active device-seconds and device energy, this job's own peak GPU memory beside the whole device's and its co-tenants', bytes moved, and artifact count, in execution order")
# The whole run's own footprint, which is the number a budget or a slice request is sized from. It is
# separate from the device column on purpose: every device reading on this workstation includes whoever else
# holds the card, and the two were the same column until this revision.
RUN_JOB_PEAK_GPU_MEM_GB = max(r["job_peak_gpu_mem_gb"] for r in phase_summary_rows)
RUN_DEVICE_PEAK_GPU_MEM_GB = max(r["device_peak_gpu_mem_gb"] for r in phase_summary_rows)
RUN_COTENANT_PEAK_GPU_MEM_GB = max(r["cotenant_peak_gpu_mem_gb"] for r in phase_summary_rows)
GPU_ATTRIBUTION_SCOPE = TEL.attribution_scope
GPU_SLICE_BUDGET_GB = TEAM_SHARDS * GPU_SHARD_BUDGET_MIB / 1024.0
# Inside an allocation every contained render shares this job's cgroup, so a run that path-traces for hours and
# attributes nothing to itself has a broken attribution rather than an idle GPU. Outside one the steps are
# standalone jobs sharing nothing with the kernel, and the scope says so instead of the bar pretending.
assert RUN_JOB_PEAK_GPU_MEM_GB > 0.0 or not SLURM_PARENT_JOB, (
    f"no phase attributed a single byte of GPU memory to this job, whose steps overlap allocation {SLURM_PARENT_JOB}. "
    "Ownership is membership of that job's cgroup, read from /proc, which is the same mechanism pid_slurm_step() "
    "uses and which reached inside the container on every launch of the previous run")
assert RUN_JOB_PEAK_GPU_MEM_GB <= GPU_SLICE_BUDGET_GB * PHASE_MEM_HEADROOM, (
    f"this job peaked at {RUN_JOB_PEAK_GPU_MEM_GB:.1f} GB of GPU memory against the {GPU_SLICE_BUDGET_GB:.1f} GiB its "
    f"{TEAM_SHARDS} slice(s) budget, times a {PHASE_MEM_HEADROOM:.2f} allowance for readings taken while one step is "
    "tearing down as the next starts. A job over its slice budget is taking capacity the site published to the team")
print(f"per-phase accounting over {len(phase_summary_rows)} section(s), attributed by {GPU_ATTRIBUTION_SCOPE}: this job peaked at "
      f"{RUN_JOB_PEAK_GPU_MEM_GB:.2f} GB of GPU memory against a {GPU_SLICE_BUDGET_GB:.1f} GiB slice budget; the card(s) it ran on "
      f"peaked at {RUN_DEVICE_PEAK_GPU_MEM_GB:.2f} GB with up to {RUN_COTENANT_PEAK_GPU_MEM_GB:.2f} GB of that held by co-tenants, "
      "which is why the device column is reported beside the job column rather than in place of it")'''

# The aggregate table the figure is drawn from keeps its rate columns, and gains the job and co-tenant memory
# it never carried.
AGG_OLD = '''for g in tel_gpu_ids:
    agg_spec[f"gpu{g}_util_pct"] = (f"gpu{g}_util_pct", "mean")
    agg_spec[f"gpu{g}_mem_gb"] = (f"gpu{g}_mem_gb", "max")'''
AGG_NEW = '''for g in tel_gpu_ids:
    agg_spec[f"gpu{g}_util_pct"] = (f"gpu{g}_util_pct", "mean")
    agg_spec[f"gpu{g}_mem_gb"] = (f"gpu{g}_mem_gb", "max")
    agg_spec[f"job_gpu{g}_mem_gb"] = (f"job_gpu{g}_mem_gb", "max")
    agg_spec[f"cotenant_gpu{g}_mem_gb"] = (f"cotenant_gpu{g}_mem_gb", "max")'''

# The capacity-normalised bars read the job's memory rather than the device's, for the same reason.
CAP_OLD = '''agg["seconds"] = agg["samples"] * TELEMETRY_INTERVAL_S
for g in tel_gpu_ids:
    agg[f"gpu{g}_mem_pct"] = agg[f"gpu{g}_mem_gb"] / gpu_total_gb[g] * 100'''
CAP_NEW = '''agg["seconds"] = [_phase_walls[_name] for _name in agg["phase"].to_arrow().to_pylist()]
for g in tel_gpu_ids:
    agg[f"gpu{g}_mem_pct"] = agg[f"job_gpu{g}_mem_gb"] / gpu_total_gb[g] * 100
    agg[f"gpu{g}_device_mem_pct"] = agg[f"gpu{g}_mem_gb"] / gpu_total_gb[g] * 100'''

CAP_LABEL_OLD = '''for g in tel_gpu_ids:
    cap_metrics.append((f"gpu{g}_util_pct", f"GPU{g} util %"))
    cap_metrics.append((f"gpu{g}_mem_pct", f"GPU{g} mem % of {gpu_total_gb[g]:.0f} GB"))'''
CAP_LABEL_NEW = '''for g in tel_gpu_ids:
    cap_metrics.append((f"gpu{g}_util_pct", f"GPU{g} util % (whole device)"))
    cap_metrics.append((f"gpu{g}_mem_pct", f"job GPU{g} mem % of {gpu_total_gb[g]:.0f} GB"))
    cap_metrics.append((f"gpu{g}_device_mem_pct", f"device GPU{g} mem % of {gpu_total_gb[g]:.0f} GB"))'''

CAP_COLS_OLD = '''agg_cols = ["phase", "seconds", "cpu_pct"] + [c for g in tel_gpu_ids for c in (f"gpu{g}_util_pct", f"gpu{g}_mem_gb")] + ["ram_gb", "disk_write_mb_s", "net_recv_mb_s"]'''
CAP_COLS_NEW = '''agg_cols = ["phase", "seconds", "cpu_pct"] + [c for g in tel_gpu_ids for c in (f"gpu{g}_util_pct", f"job_gpu{g}_mem_gb", f"gpu{g}_mem_gb", f"cotenant_gpu{g}_mem_gb")] + ["ram_gb", "disk_write_mb_s", "net_recv_mb_s"]'''

CAP_SAVE_OLD = '''save_fig(fig, "compute_usage_per_section.png", data={"phases": phases_list, "gpu_total_gb": gpu_total_gb, "ram_total_gb": ram_total_gb}, kind="plot",
         decides="what each pipeline section cost in capacity-normalized terms and in bytes moved, in execution order, which is the row a budget or a scheduling decision reads.",
         bar="none: an accounting record; the per-section wall, energy and artifact counts ship beside it as phase_summary.csv",'''
CAP_SAVE_NEW = '''save_fig(fig, "compute_usage_per_section.png", data={"phases": phases_list, "gpu_total_gb": gpu_total_gb, "ram_total_gb": ram_total_gb,
                                                    "job_peak_gpu_mem_gb": RUN_JOB_PEAK_GPU_MEM_GB, "device_peak_gpu_mem_gb": RUN_DEVICE_PEAK_GPU_MEM_GB,
                                                    "cotenant_peak_gpu_mem_gb": RUN_COTENANT_PEAK_GPU_MEM_GB}, kind="plot",
         decides="what each pipeline section cost in capacity-normalized terms and in bytes moved, in execution order, which is the row a budget or a scheduling decision reads. The GPU memory bar a budget is sized from is this job's own; the device bar beside it includes every other holder of a shared card.",
         bar="none: an accounting record; the per-section wall, aggregate device-seconds, energy and artifact counts ship beside it as phase_summary.csv",'''


# ---------------------------------------------------------------- 4.5, the one new bar this section needs
HEADROOM_OLD = '''# Member-reproducible GPU profile: single'''
HEADROOM_NEW = '''PHASE_MEM_HEADROOM = knob("PHASE_MEM_HEADROOM", 1.15, float, units="multiple of the slice budget", source_note="how far above its own slice budget this job's peak GPU memory may read before the run fails. It is not 1.0 because the peak is sampled once a second across the whole run and the sampler will catch a moment when a finishing step has not yet released its allocation and the next has already reserved, which is a scheduling overlap rather than a job that took more than it was given; fifteen percent of 45.8 GiB is 6.9 GiB, about one render context. It is a ceiling and not a target: the last full run's own footprint was 27.1 GiB, well inside the budget, and it took a job-scoped column to see that, because the whole-device column this replaces read 95.59 GB and was mostly somebody else")

# Member-reproducible GPU profile: single'''

# ---------------------------------------------------------------- 9.2.5, the energy figure keeps its caveat
ENERGY_OLD = '''ax_e.set_xlabel("joules per frame (NVML energy counter)", fontsize=FONT_MED)'''
ENERGY_NEW = '''ax_e.set_xlabel("joules per frame (NVML whole-device energy counter, shared card)", fontsize=FONT_MED)'''

ENERGY_BAR_OLD = '''         decides="what a frame costs at each sample count, and where more samples stop buying accuracy per second and per joule.",'''
ENERGY_BAR_NEW = '''         decides="what a frame costs at each sample count, and where more samples stop buying accuracy per second and per joule. The energy axis is nvmlDeviceGetTotalEnergyConsumption differenced across a block on the device the block named by UUID, so it is attributed to the right card but it is the whole card's draw: this is a shared workstation, and a co-tenant active during a block adds to the counter. It is read as an upper bound on the frame's own energy, and the per-phase co-tenant columns in reports/phase_summary.csv are what say how much of one.",'''


def apply(nbk):
    nbk.sub(HEADROOM_OLD, HEADROOM_NEW)
    nbk.sub(ENERGY_OLD, ENERGY_NEW)
    nbk.sub(ENERGY_BAR_OLD, ENERGY_BAR_NEW)
    nbk.sub(DOC_OLD, DOC_NEW)
    nbk.sub(OWNER_OLD, OWNER_NEW)
    nbk.sub(PHASE_OLD, PHASE_NEW)
    nbk.sub(SAMPLE_OLD, SAMPLE_NEW)
    nbk.sub(GPU_OLD, GPU_NEW)
    nbk.sub(FIGURE_OLD, FIGURE_NEW)
    nbk.sub(FIGURE_DATA_OLD, FIGURE_DATA_NEW)
    nbk.sub(TIMESERIES_PRINT_OLD, TIMESERIES_PRINT_NEW)
    nbk.sub(SUMMARY_OLD, SUMMARY_NEW)
    nbk.sub(AGG_OLD, AGG_NEW)
    nbk.sub(CAP_OLD, CAP_NEW)
    nbk.sub(CAP_LABEL_OLD, CAP_LABEL_NEW)
    nbk.sub(CAP_COLS_OLD, CAP_COLS_NEW)
    nbk.sub(CAP_SAVE_OLD, CAP_SAVE_NEW)
