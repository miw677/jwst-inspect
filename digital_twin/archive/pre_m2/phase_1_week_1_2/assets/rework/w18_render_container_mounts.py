#!/usr/bin/env python3
"""W18: one root for the shader cache, one builder for a render container's mounts, one preflight on the weights.

Eight steps launch a Kit container and each wrote its own `--container-mounts` string. Two of them (the BRDF
calibration and the radiometric one) mounted no shader cache at all, so every launch compiled the material and
ray-tracing pipelines from nothing and threw the result away on exit. Five hard-coded the denoiser weights path
instead of reading the knob that exists for it, so `OPTIX_CACHE_BIN` was a knob only three call sites obeyed.
And nothing checked that the weights are actually on the host before mounting them: a bind of a missing source
yields a denoiser that cannot load, which is 295 error records and black path-traced frames in a step that
otherwise reports success. `render_mounts()` is the single place all three are decided.
"""
CACHE_ROOT_OLD = '''VALIDATOR_KIT_CACHE = knob("VALIDATOR_KIT_CACHE", f"/data/shared/ov-cache/kit-6.0/{getpass.getuser()}/asset_validator", source_note="per-user shader and extension cache for the validator app, kept warm across runs")'''

CACHE_ROOT_NEW = '''OV_CACHE_ROOT = knob("OV_CACHE_ROOT", Path(f"/data/shared/ov-cache/kit-6.0/{getpass.getuser()}"), Path, source_note="per-user root for every Kit shader, pipeline and extension cache this run mounts; one root so a step cannot quietly launch without one and pay a cold compile it never keeps")
VALIDATOR_KIT_CACHE = knob("VALIDATOR_KIT_CACHE", str(OV_CACHE_ROOT / "asset_validator"), source_note="per-user shader and extension cache for the validator app, kept warm across runs")'''

MOUNTS_OLD = '''OPTIX_CACHE_BIN = knob("OPTIX_CACHE_BIN", Path("/usr/share/nvidia/nvoptix.bin"), Path, source_note="ray tracing denoiser weights mounted into every render container")'''

MOUNTS_NEW = '''OPTIX_CACHE_BIN = knob("OPTIX_CACHE_BIN", Path("/usr/share/nvidia/nvoptix.bin"), Path, source_note="ray tracing denoiser weights mounted into every render container")
# The weights are checked here rather than at each launch because a bind mount of a missing source does not fail:
# the container starts, the denoiser cannot load, and the step reports frames that are black wherever the path
# tracer was supposed to resolve them. That failure reads as a lighting or a material problem for a long time.
assert OPTIX_CACHE_BIN.is_file() and OPTIX_CACHE_BIN.stat().st_size > (1 << 20), \\
    (f"the OptiX denoiser weights are not on this host at {OPTIX_CACHE_BIN}; every contained render mounts them and "
     "the path tracer produces black frames without them. Point OPTIX_CACHE_BIN at the host copy (the driver "
     "installs it under /usr/share/nvidia) before running any render step")

def render_mounts(cache, extra=""):
    """The mounts a contained Kit render needs, so no step has to remember all three.

    Three things are always true of a render container and were previously true of it only per call site: the
    data tree is visible, the shader and pipeline cache lives on a host path that outlives the container, and the
    denoiser weights are bound in. The cache is created here because an absent directory is bound as an empty one
    and a cold compile is then paid on every launch forever, which looks like a slow renderer rather than a
    missing mount.
    """
    cache = Path(cache)
    cache.mkdir(parents=True, exist_ok=True)
    mounts = f"/data:/data,{cache}:/isaac-sim/kit/cache,{OPTIX_CACHE_BIN}:{OPTIX_CACHE_BIN}"
    return f"{mounts},{extra}" if extra else mounts'''

BRDF_OLD = '''_brdf_cmd = gpu_step_cmd(0, PROBE_CPUS, PROBE_MEM, SPECULAR_PROBE_TIME_LIMIT,
                         "/data:/data,/usr/share/nvidia/nvoptix.bin:/usr/share/nvidia/nvoptix.bin",'''

BRDF_NEW = '''_brdf_cmd = gpu_step_cmd(0, PROBE_CPUS, PROBE_MEM, SPECULAR_PROBE_TIME_LIMIT,
                         render_mounts(OV_CACHE_ROOT / "brdf_calibration"),'''

RADIOMETRY_OLD = '''_radiometry_cmd = gpu_step_cmd(0, PROBE_CPUS, PROBE_MEM, RADIOMETRY_TIME_LIMIT,
                               "/data:/data,/usr/share/nvidia/nvoptix.bin:/usr/share/nvidia/nvoptix.bin",'''

RADIOMETRY_NEW = '''_radiometry_cmd = gpu_step_cmd(0, PROBE_CPUS, PROBE_MEM, RADIOMETRY_TIME_LIMIT,
                               render_mounts(OV_CACHE_ROOT / "radiometric_calibration"),'''

PHYSICS_OLD = '''physics_cache = Path(VALIDATOR_KIT_CACHE).parent / "physics_smoke"
physics_cache.mkdir(parents=True, exist_ok=True)
physics_cmd = gpu_step_cmd(
    device_index=0, cpus=PHYSICS_CPUS, mem=PHYSICS_MEM, time_limit=PHYSICS_TIME_LIMIT,
    container_mounts=f"/data:/data,{physics_cache}:/isaac-sim/kit/cache,{OPTIX_CACHE_BIN}:{OPTIX_CACHE_BIN}",'''

PHYSICS_NEW = '''physics_cache = OV_CACHE_ROOT / "physics_smoke"
physics_cmd = gpu_step_cmd(
    device_index=0, cpus=PHYSICS_CPUS, mem=PHYSICS_MEM, time_limit=PHYSICS_TIME_LIMIT,
    container_mounts=render_mounts(physics_cache),'''

VALIDATOR_OLD = '''    validator_cache = Path(VALIDATOR_KIT_CACHE)
    validator_cache.mkdir(parents=True, exist_ok=True)
    validator_env = dict(os.environ)'''

VALIDATOR_NEW = '''    validator_cache = Path(VALIDATOR_KIT_CACHE)
    validator_env = dict(os.environ)'''

VALIDATOR_MOUNT_OLD = '''        container_mounts=f"/data:/data,{validator_cache}:/isaac-sim/kit/cache,{OPTIX_CACHE_BIN}:{OPTIX_CACHE_BIN}",'''

VALIDATOR_MOUNT_NEW = '''        container_mounts=render_mounts(validator_cache),'''

LATENCY_OLD = '''    mounts = f"/data:/data,{cache_dir}:/isaac-sim/kit/cache,/usr/share/nvidia/nvoptix.bin:/usr/share/nvidia/nvoptix.bin"'''

LATENCY_NEW = '''    mounts = render_mounts(cache_dir)'''

BASELINE_LANE_OLD = '''    cache_dir = Path(f"/data/shared/ov-cache/kit-6.0/{getpass.getuser()}/latency_{RUN_ID}_{stage_name}")'''

BASELINE_LANE_NEW = '''    cache_dir = OV_CACHE_ROOT / f"latency_{RUN_ID}_{stage_name}"'''

NSYS_OLD = '''    warm_cache_dir = Path(f"/data/shared/ov-cache/kit-6.0/{getpass.getuser()}/latency_{RUN_ID}_{stage_list[0]}")
    assert warm_cache_dir.exists(), f"the baseline lane's shader cache is missing at {warm_cache_dir}; the profiled launch must ride a warmed cache"
    cmd = gpu_step_cmd(device_index=0, cpus=VALIDATOR_CPUS, mem=VALIDATOR_MEM, time_limit=VALIDATOR_TIME_LIMIT,
                       container_mounts=f"/data:/data,{warm_cache_dir}:/isaac-sim/kit/cache,{OPTIX_CACHE_BIN}:{OPTIX_CACHE_BIN},{host_nsys_root}:/opt/nsys-host",'''

NSYS_NEW = '''    warm_cache_dir = OV_CACHE_ROOT / f"latency_{RUN_ID}_{stage_list[0]}"
    assert warm_cache_dir.is_dir() and any(warm_cache_dir.iterdir()), \\
        (f"the baseline lane's shader cache is missing or empty at {warm_cache_dir}; the profiled launch must ride a "
         "warmed cache or the trace is a measurement of shader compilation")
    cmd = gpu_step_cmd(device_index=0, cpus=VALIDATOR_CPUS, mem=VALIDATOR_MEM, time_limit=VALIDATOR_TIME_LIMIT,
                       container_mounts=render_mounts(warm_cache_dir, extra=f"{host_nsys_root}:/opt/nsys-host"),'''

CAPTURE_LANE_OLD = '''    lane_cache = Path(f"/data/shared/ov-cache/kit-6.0/{getpass.getuser()}/capture_lane{lane_idx}")
    lane_cache.mkdir(parents=True, exist_ok=True)
    defaults = dict(CAPTURE_DEFAULTS)'''

CAPTURE_LANE_NEW = '''    lane_mounts = render_mounts(OV_CACHE_ROOT / f"capture_lane{lane_idx}")
    defaults = dict(CAPTURE_DEFAULTS)'''

CAPTURE_MOUNT_OLD = '''        f"--container-mounts=/data:/data,{lane_cache}:/isaac-sim/kit/cache,/usr/share/nvidia/nvoptix.bin:/usr/share/nvidia/nvoptix.bin",'''

CAPTURE_MOUNT_NEW = '''        f"--container-mounts={lane_mounts}",'''

SWEEP_OLD = '''    lane_cache = Path(f"/data/shared/ov-cache/kit-6.0/{getpass.getuser()}/sweep_device{device_index}")
    lane_cache.mkdir(parents=True, exist_ok=True)
    mounts = f"/data:/data,{lane_cache}:/isaac-sim/kit/cache,/usr/share/nvidia/nvoptix.bin:/usr/share/nvidia/nvoptix.bin"'''

SWEEP_NEW = '''    mounts = render_mounts(OV_CACHE_ROOT / f"sweep_device{device_index}")'''

PROSE_OLD = '''The bar is that the count is zero outside a declared source allowlist which is itself empty.'''

PROSE_NEW = '''The bar is that the count is zero outside a declared source allowlist which is itself empty. Two of the records the bar refuses are records about what a launch was given rather than about what it did: a render container that cannot find the ray-tracing denoiser weights reports several hundred error records per launch and resolves the path-traced part of every frame to black, and one that is handed no shader cache reports nothing at all and merely recompiles the whole pipeline on each start. Both are decided in one place now, `render_mounts()`, which binds the data tree, a shader and pipeline cache under one per-user root that outlives the container, and the weights whose presence on the host is asserted at configuration time rather than discovered from a black frame.'''


def apply(nbk):
    nbk.sub(PROSE_OLD, PROSE_NEW)
    nbk.sub(CACHE_ROOT_OLD, CACHE_ROOT_NEW)
    nbk.sub(MOUNTS_OLD, MOUNTS_NEW)
    nbk.sub(BRDF_OLD, BRDF_NEW)
    nbk.sub(RADIOMETRY_OLD, RADIOMETRY_NEW)
    nbk.sub(PHYSICS_OLD, PHYSICS_NEW)
    nbk.sub(VALIDATOR_OLD, VALIDATOR_NEW)
    nbk.sub(VALIDATOR_MOUNT_OLD, VALIDATOR_MOUNT_NEW)
    nbk.sub(LATENCY_OLD, LATENCY_NEW)
    nbk.sub(BASELINE_LANE_OLD, BASELINE_LANE_NEW)
    nbk.sub(NSYS_OLD, NSYS_NEW)
    nbk.sub(CAPTURE_LANE_OLD, CAPTURE_LANE_NEW)
    nbk.sub(CAPTURE_MOUNT_OLD, CAPTURE_MOUNT_NEW)
    nbk.sub(SWEEP_OLD, SWEEP_NEW)
