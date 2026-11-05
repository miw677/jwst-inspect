"""w76: every workload names the card it runs on by identity rather than by enumeration order.

This workstation carries two RTX PRO 6000 Blackwell cards: a Workstation Edition held for administration and a
Max-Q Edition the site publishes to the team in sixteen slices. The site names the shared one by device node,
/dev/nvidia0, and Slurm hands a shard allocation `CUDA_VISIBLE_DEVICES=0`. Those two zeros are different
numbers. NVML's minor number is the card; CUDA's ordinal is an enumeration order, and CUDA orders the
Workstation Edition first. The last full run's own banner recorded it: `alloc gres/shard:user=8 visible 0`,
and its telemetry then showed `job_gpu0_mem_gb` peaking at 2.34 GB on the administrative card while
`job_gpu1_mem_gb`, the shared card the job actually held slices of, stayed at 0.00 for all 3,511 samples.

A UUID is the same string in NVML, in CUDA, in Warp and in DCGM, so that is what every launch names here. The
scope is set in section 3.1 before CuPy or Warp can create a context, because a context binds the ordinal it
was created with and nothing later can move it, and the registry that would normally own such a value does not
exist for another seven cells. Section 4.5 registers it as RUN_GPU_UUID reading the same DT_P1_RUN_GPU_UUID
variable section 3.1 read, so the frozen configuration cannot disagree with the live process, and section 4.9
requires the cards this run may place work on to be exactly the cards CUDA can see.

The three launches that never named their device now do: the capture lanes, the deployed render tool, and the
telemetry sampler, which was reading every card on the host and labelling an administrative card's memory as
this job's.
"""

MAXQ_UUID = "GPU-0663d34b-8e26-1cbf-1839-95829593d38c"

# ---------------------------------------------------------------- 3.1, before any CUDA context exists
SCOPE_OLD = """import os                                          # environment knob overrides, paths, process environment
"""
SCOPE_NEW = f"""import os                                          # environment knob overrides, paths, process environment
# The one card this run may place work on, scoped before CuPy, Warp or RAPIDS can create a context. A CUDA
# context binds the ordinal it was created with, so this has to happen above the imports below and cannot wait
# for the knob registry in section 4; section 4.5 registers RUN_GPU_UUID from this same variable and asserts
# the two agree, which is what keeps a frozen configuration honest about where the run ran.
# It is a UUID and not an index because the two indices this workstation offers disagree: the site publishes
# the shared Max-Q as /dev/nvidia0 (NVML minor 0, PCI F1:00.0) while CUDA enumerates the administrative
# Workstation Edition as ordinal 0, and Slurm writes that ordinal into CUDA_VISIBLE_DEVICES for a shard
# allocation. A run that trusted it measured itself on the card it was meant to leave alone.
DT_P1_RUN_GPU_UUID = os.environ.setdefault("DT_P1_RUN_GPU_UUID", "{MAXQ_UUID}")
os.environ["CUDA_VISIBLE_DEVICES"] = DT_P1_RUN_GPU_UUID
"""

# ---------------------------------------------------------------- 3.2, prove the scope took
WARP_OLD = """WARP_DEVICE = _warp_cuda[0]
"""
WARP_NEW = """WARP_DEVICE = _warp_cuda[0]
# Which physical card the CUDA runtime actually handed this process, checked rather than assumed. Warp reports
# the device UUID and PCI address of the ordinal it resolved, and NVML reports the same two for every card on
# the host, so the scope set in 3.1 is provable here against an independent reading of the hardware. This is
# the first line of the run that touches a GPU, and it is where a mis-scoped kernel now stops.
_scoped = [g for g in _gpus if g["uuid"] == DT_P1_RUN_GPU_UUID]
assert _scoped, (f"this run is scoped to {DT_P1_RUN_GPU_UUID} and NVML sees no such card among the {len(_gpus)} on this host: "
                 + ", ".join(f"{g['name']} minor {g['minor']} at {g['pci_bus_id']} ({g['uuid']})" for g in _gpus)
                 + ". Either the card was replaced or DT_P1_RUN_GPU_UUID names a card that is not in this machine")
_warp_dev = wp.get_device(WARP_DEVICE)
# Warp formats the PCI address as domain:bus:device and NVML appends the function, so the comparison is made
# on the part both of them report.
_scoped_bus = str(_scoped[0]["pci_bus_id"]).rsplit(".", 1)[0].upper()
assert _warp_dev.uuid == DT_P1_RUN_GPU_UUID and str(_warp_dev.pci_bus_id).upper() == _scoped_bus, (
    f"NVIDIA Warp resolved {WARP_DEVICE} to {_warp_dev.name} at PCI {_warp_dev.pci_bus_id} ({_warp_dev.uuid}), which is not "
    f"the card this run is scoped to: {_scoped[0]['name']} at PCI {_scoped_bus} ({DT_P1_RUN_GPU_UUID}). "
    f"CUDA_VISIBLE_DEVICES is {os.environ.get('CUDA_VISIBLE_DEVICES')!r} and every device ordinal in this kernel is "
    "relative to it, so a disagreement here means the whole kernel is measuring the wrong card")
"""

WARP_PRINT_OLD = '''print(f"NVIDIA Warp {wp.config.version} initialised on {WARP_DEVICE} with kernel cache {wp.config.kernel_cache_dir}; the pinned Isaac Sim container carries omni.warp.core {_warp_container_version} separately")'''
WARP_PRINT_NEW = '''print(f"NVIDIA Warp {wp.config.version} initialised on {WARP_DEVICE} = {_warp_dev.name} at PCI {_warp_dev.pci_bus_id} ({_warp_dev.uuid}), "
      f"the one card CUDA_VISIBLE_DEVICES scopes this kernel to; kernel cache {wp.config.kernel_cache_dir}; the pinned Isaac Sim "
      f"container carries omni.warp.core {_warp_container_version} separately")'''

# ---------------------------------------------------------------- 4.5, the knob the live process is held to
KNOB_OLD = '''# Member-reproducible GPU profile: single (default, one device, any member reproduces the principal findings) or dual (both devices, requires an explicitly recorded grant). Lanes derive from the profile and never exceed detected devices.
GPU_PROFILE = knob("GPU_PROFILE", "single", valid="single|dual")'''
KNOB_NEW = '''# The card or cards this run may place work on, by UUID, which is the one name NVML, CUDA, Warp and DCGM all
# spell the same way. Section 3.1 exported it into CUDA_VISIBLE_DEVICES before any CUDA context existed and
# read it from this same DT_P1_RUN_GPU_UUID variable, so the frozen configuration and the live process cannot
# describe different hardware; the assertion below is what makes that a fact rather than an intention.
RUN_GPU_UUID = knob("RUN_GPU_UUID", DT_P1_RUN_GPU_UUID, units="uuid", source_note="comma-separated NVML UUID(s) of the card(s) this kernel and every child it launches may use. The default is the shared team Max-Q at PCI F1:00.0, which is the card the site publishes in slices and the only one a member request can reach. It is a UUID rather than an index because this workstation offers two conflicting indices for it: NVML minor 0 and CUDA ordinal 1, and Slurm writes the CUDA ordinal of a shard allocation as 0, which names the administrative card instead. A previous full run took that at face value and did every kernel-side measurement on the card it was meant to leave untouched")
CUDA_SCOPE_UUIDS = [_u.strip() for _u in RUN_GPU_UUID.split(",") if _u.strip()]
assert os.environ.get("CUDA_VISIBLE_DEVICES") == RUN_GPU_UUID, (
    f"the frozen configuration says this run uses {RUN_GPU_UUID} but the live process is scoped to "
    f"{os.environ.get('CUDA_VISIBLE_DEVICES')!r}. Section 3.1 sets both from DT_P1_RUN_GPU_UUID, so they can only differ "
    "if something between the two cells rewrote the variable, and every ordinal recorded after that point would be "
    "relative to a scope the configuration does not describe")

# Member-reproducible GPU profile: single (default, one device, any member reproduces the principal findings) or dual (both devices, requires an explicitly recorded grant). Lanes derive from the profile and never exceed detected devices.
GPU_PROFILE = knob("GPU_PROFILE", "single", valid="single|dual")'''

WARP_NOTE_OLD = '''WARP_DEVICE = knob("WARP_DEVICE", "cuda:0", source_note="Warp device the geometry kernels launch on; cuda:0 is the device this process already holds through CUDA_VISIBLE_DEVICES, so the index is process-local and follows the Slurm allocation")'''
WARP_NOTE_NEW = '''WARP_DEVICE = knob("WARP_DEVICE", "cuda:0", source_note="Warp device the geometry kernels launch on. The ordinal is process-local to the CUDA_VISIBLE_DEVICES scope section 3.1 sets from RUN_GPU_UUID, so cuda:0 is the first card of that scope and, in the single profile, the only one. It does not follow the Slurm allocation and must not be read as doing so: Slurm sets CUDA_VISIBLE_DEVICES to the CUDA ordinal of a shard allocation, which on this workstation is the administrative card, and section 3.2 asserts the resolved device's UUID and PCI address against the scoped card precisely because that ordinal cannot be trusted")'''

# ---------------------------------------------------------------- 4.9, the cards it may use are the cards it can see
COUNT_OLD = '''assert len(_gpus) >= GPU_COUNT_EXPECTED, f"detected {len(_gpus)} GPUs but the {GPU_PROFILE} profile expects {GPU_COUNT_EXPECTED}; align the allocation with the profile"'''
COUNT_NEW = '''assert len(_gpus) >= GPU_COUNT_EXPECTED, f"NVML sees {len(_gpus)} card(s) on this host and the {GPU_PROFILE} profile expects at least {GPU_COUNT_EXPECTED}; align the allocation with the profile"'''

EQUALITY_OLD = '''assert 1 <= GPU_LANES <= len(RUN_GPUS), (
    f"GPU_LANES {GPU_LANES} against {len(RUN_GPUS)} card(s) this run may use of {len(_gpus)} visible; a lane above that "
    "count would index into a card the run holds no claim on")'''
EQUALITY_NEW = '''# The cards this run may place work on and the cards CUDA can see are the same set, exactly. The old form of
# this check was an inequality against the host's whole card count, which is satisfied by a two-card
# workstation whatever the run is scoped to, and it is what let a kernel on the administrative card, a
# telemetry sampler reading both cards, and a per-phase summary adding their memory together all pass.
assert len(RUN_GPUS) == GPU_COUNT_EXPECTED, (
    f"the {GPU_PROFILE} profile expects {GPU_COUNT_EXPECTED} card(s) and this run may place work on {len(RUN_GPUS)} of the "
    f"{len(_gpus)} NVML sees: " + ", ".join(f"{g['name']} minor {g['minor']} ({g['uuid']})" for g in RUN_GPUS))
assert sorted(g["uuid"] for g in RUN_GPUS) == sorted(CUDA_SCOPE_UUIDS), (
    "the cards this run may place work on and the cards CUDA can see are different sets. Site policy says "
    + ", ".join(g["uuid"] for g in RUN_GPUS) + " and CUDA_VISIBLE_DEVICES says " + ", ".join(CUDA_SCOPE_UUIDS)
    + ". Every kernel-side measurement would then be taken on a card the policy did not grant, which is exactly "
      "what happened when this was an inequality against the host's card count")
assert 1 <= GPU_LANES <= len(RUN_GPUS), (
    f"GPU_LANES {GPU_LANES} against {len(RUN_GPUS)} card(s) this run may use of {len(_gpus)} visible; a lane above that "
    "count would index into a card the run holds no claim on")'''

# ---------------------------------------------------------------- 5.3, the sampler reads the run's own cards
TELEMETRY_OLD = '''        self._handles = [pynvml.nvmlDeviceGetHandleByIndex(i) for i in range(pynvml.nvmlDeviceGetCount())]'''
TELEMETRY_NEW = '''        # Only the cards this run may place work on, each keeping its NVML index in its column name so the
        # per-phase summary and the compute figure still identify a column with a card. NVML enumerates every
        # card on the host whatever CUDA_VISIBLE_DEVICES says, so sampling all of them wrote an administrative
        # card's memory, power and utilisation into columns the summary then treated as this job's.
        _sampled_uuids = {g["uuid"] for g in RUN_GPUS}
        self._handles = [(i, h) for i, h in enumerate(pynvml.nvmlDeviceGetHandleByIndex(j) for j in range(pynvml.nvmlDeviceGetCount()))
                         if pynvml.nvmlDeviceGetUUID(h) in _sampled_uuids]
        assert len(self._handles) == len(RUN_GPUS), (
            f"telemetry resolved {len(self._handles)} of the {len(RUN_GPUS)} card(s) this run may use; a card that cannot be "
            "sampled is a card whose cost would go unrecorded")'''

TELEMETRY_LOOP_OLD = '''        for i, h in enumerate(self._handles):'''
TELEMETRY_LOOP_NEW = '''        for i, h in self._handles:'''

# ---------------------------------------------------------------- 8.4, the capture lanes name their card
LANE_OLD = '''        "bash", "-c", f\'unset CONDA_PREFIX CONDA_DEFAULT_ENV PYTHONPATH LD_LIBRARY_PATH VIRTUAL_ENV MPLBACKEND MPLCONFIGDIR; export DT_P1_KIT_CONTRACT="{KIT_CONTRACT_PATH}"; /isaac-sim/python.sh "{capture_script_path}"\','''
LANE_NEW = '''        # The one GPU launch of this run that never named its device. srun rewrites CUDA_VISIBLE_DEVICES into
        # every step it starts from the job's own allocation, so the parent's scope does not survive into the
        # container and the lane inherited the CUDA ordinal Slurm writes, which on this workstation is the
        # administrative card. gpu_step_cmd has always exported the UUID here; this lane is built inline and did not.
        "bash", "-c", f\'unset CONDA_PREFIX CONDA_DEFAULT_ENV PYTHONPATH LD_LIBRARY_PATH VIRTUAL_ENV MPLBACKEND MPLCONFIGDIR; export CUDA_VISIBLE_DEVICES={RUN_GPUS[lane_idx % len(RUN_GPUS)]["uuid"]}; export DT_P1_KIT_CONTRACT="{KIT_CONTRACT_PATH}"; /isaac-sim/python.sh "{capture_script_path}"\','''

# ---------------------------------------------------------------- 8.3, the deployed tool names its card
TOOL_OLD = '''    tool_env = dict(os.environ)
    tool_env.update({"RENDER_W": str(RENDER_W), "RENDER_H": str(RENDER_H), "RENDER_SPP": str(RENDER_SPP), "RENDER_STEPS": str(RENDER_STEPS), "RENDER_ZOOM": str(RENDER_ZOOM), "RENDER_SUN": str(SUN_INTENSITY_PHYSICAL)})'''
TOOL_NEW = '''    tool_env = dict(os.environ)
    tool_env.update({"RENDER_W": str(RENDER_W), "RENDER_H": str(RENDER_H), "RENDER_SPP": str(RENDER_SPP), "RENDER_STEPS": str(RENDER_STEPS), "RENDER_ZOOM": str(RENDER_ZOOM), "RENDER_SUN": str(SUN_INTENSITY_PHYSICAL)})
    # The tool is a deployed command this notebook does not configure, so the scope is stated in the environment
    # it is handed rather than assumed from the parent's. It inherits the kernel's scope today, and an inherited
    # scope is one submission away from being the wrong one.
    tool_env["CUDA_VISIBLE_DEVICES"] = RUN_GPUS[0]["uuid"]'''

# ---------------------------------------------------------------- 9.2.4, discovery runs under the client environment
DCGM_OLD = '''    discovery = subprocess.run(["dcgmi", "discovery", "-l"], capture_output=True, text=True)'''
DCGM_NEW = '''    # The same client environment the diagnostic itself runs under. dcgmi prints a paragraph announcing that it
    # ignores CUDA_VISIBLE_DEVICES whenever it sees one, and discovery inherited it while every other call in
    # this section was already careful not to pass it.
    discovery = subprocess.run(["dcgmi", "discovery", "-l"], capture_output=True, text=True, env=_dcgm_env)'''


def apply(nbk):
    nbk.sub(SCOPE_OLD, SCOPE_NEW)
    nbk.sub(WARP_OLD, WARP_NEW)
    nbk.sub(WARP_PRINT_OLD, WARP_PRINT_NEW)
    nbk.sub(KNOB_OLD, KNOB_NEW)
    nbk.sub(WARP_NOTE_OLD, WARP_NOTE_NEW)
    nbk.sub(COUNT_OLD, COUNT_NEW)
    nbk.sub(EQUALITY_OLD, EQUALITY_NEW)
    nbk.sub(TELEMETRY_OLD, TELEMETRY_NEW)
    nbk.sub(TELEMETRY_LOOP_OLD, TELEMETRY_LOOP_NEW)
    nbk.sub(LANE_OLD, LANE_NEW)
    nbk.sub(TOOL_OLD, TOOL_NEW)
    nbk.sub(DCGM_OLD, DCGM_NEW)
