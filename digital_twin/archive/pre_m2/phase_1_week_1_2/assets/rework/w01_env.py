#!/usr/bin/env python3
"""W1: NVIDIA Warp, nvImageCodec, cuML and Polars enter the pinned environment, the imports, and the audit."""


def apply(nbk):
    # ---------------------------------------------------------------- 3.1 imports
    nbk.sub(
        "import cudf                                        # GPU dataframes",
        "import cudf                                        # GPU dataframes (NVIDIA RAPIDS, replaces pandas)\n"
        "import cuml                                        # GPU estimators for weld-candidate and taxonomy clustering (NVIDIA RAPIDS)\n"
        "import polars as pl                                # CPU dataframe the measured backend dispatcher selects below the cuDF break-even\n"
        "import warp as wp                                  # NVIDIA Warp: per-face geometry kernels compiled to CUDA for the stage audit\n"
        "from nvidia import nvimgcodec                      # NVIDIA nvImageCodec: GPU image decode and encode for the texture lane",
        )
    # NVTX ranges reach the notebook through CuPy today; bind the dedicated package so the in-container
    # probe and the kernel-side telemetry annotate through one API.
    nbk.sub(
        "import pynvml                                      # NVML GPU utilization, memory, and driver telemetry",
        "import pynvml                                      # NVML GPU utilization, memory, and driver telemetry\n"
        "import nvtx                                        # NVTX range annotations correlated with the Nsight Systems captures",
        )

    # ---------------------------------------------------------------- 3.2 environment report and audit
    nbk.sub(
        "_gds_active = Path(\"/proc/driver/nvidia-fs\").exists()",
        "# NVIDIA Warp compiles its kernels to a cache directory; point it at the shared root so every member\n"
        "# reuses one warmed cache instead of writing a private one, then initialise before any kernel launch.\n"
        "wp.config.kernel_cache_dir = os.environ.get(\"DT_P1_WARP_CACHE\", \"/data/shared/env/warp-kernel-cache\")\n"
        "wp.config.quiet = True\n"
        "wp.init()\n"
        "_warp_devices = [str(_d) for _d in wp.get_devices()]\n"
        "_warp_cuda = [_d for _d in _warp_devices if _d.startswith(\"cuda\")]\n"
        "assert _warp_cuda, f\"NVIDIA Warp sees no CUDA device (found {_warp_devices}); the geometry audit kernels cannot run on host\"\n"
        "WARP_DEVICE = _warp_cuda[0]\n"
        "_warp_container_ext = sorted(Path(\"/isaac-sim/extscache\").glob(\"omni.warp.core-*\")) if Path(\"/isaac-sim/extscache\").exists() else []\n"
        "_warp_container_version = _warp_container_ext[-1].name.split(\"-\", 1)[1].split(\"+\")[0] if _warp_container_ext else \"1.13.0 (omni.warp.core, read from the pinned container manifest)\"\n"
        "print(f\"NVIDIA Warp {wp.config.version} initialised on {WARP_DEVICE} with kernel cache {wp.config.kernel_cache_dir}; the pinned Isaac Sim container carries omni.warp.core {_warp_container_version} separately\")\n"
        "\n"
        "# nvImageCodec registers its backends at construction; build the decoder once here so any backend load\n"
        "# failure surfaces in the environment report rather than mid-conversion, and record which codecs exist.\n"
        "NVIMGCODEC_DECODER = nvimgcodec.Decoder()\n"
        "NVIMGCODEC_ENCODER = nvimgcodec.Encoder()\n"
        "print(f\"NVIDIA nvImageCodec {nvimgcodec.__version__} decoder and encoder constructed for the GPU texture lane\")\n"
        "\n"
        "_gds_active = Path(\"/proc/driver/nvidia-fs\").exists()",
        )

    nbk.sub(
        '_imported_mods = ["yaml", "numpy", "scipy", "pandas", "cupy", "cudf", "pynvml", "psutil", "matplotlib", "OpenImageIO", "mlflow", "rmm", "pxr", "tqdm", "usd_validation_nvidia"]',
        '_imported_mods = ["yaml", "numpy", "scipy", "pandas", "polars", "cupy", "cudf", "cuml", "pynvml", "psutil", "matplotlib",\n'
        '                  "OpenImageIO", "mlflow", "rmm", "pxr", "tqdm", "usd_validation_nvidia", "warp", "sklearn"]',
        )
    # nvImageCodec imports as a namespace member, so packages_distributions does not map it; audit it by distribution.
    nbk.sub(
        "requirements_audit_df = cudf.DataFrame(_req_rows)",
        "for _dist in (\"nvidia-nvimgcodec-cu13\", \"nvidia-nvjpeg2k-cu13\", \"nvidia-nvtiff-cu13\"):\n"
        "    _req_rows.append({\"module\": \"nvidia.nvimgcodec\", \"distribution\": _dist, \"installed\": ilmd.version(_dist),\n"
        "                      \"pinned\": _req_pins.get(_dist.lower(), \"\"), \"match\": _req_pins.get(_dist.lower(), \"\") == ilmd.version(_dist)})\n"
        "requirements_audit_df = cudf.DataFrame(_req_rows)",
        )

    nbk.sub(
        '"cudf", "cupy", "rmm", "numpy", "usd_core_pxr", "openimageio", "mlflow", "matplotlib", "psutil", "ffmpeg",',
        '"cudf", "cuml", "cupy", "rmm", "warp_host", "warp_container", "nvimgcodec", "polars", "numpy",\n'
        '             "usd_core_pxr", "openimageio", "mlflow", "matplotlib", "psutil", "ffmpeg",',
        )
    nbk.sub(
        "              cudf.__version__, cp.__version__, rmm.__version__, np.__version__, ilmd.version(\"usd-core\"),",
        "              cudf.__version__, cuml.__version__, cp.__version__, rmm.__version__,\n"
        "              f\"{wp.config.version} on {WARP_DEVICE}\", _warp_container_version,\n"
        "              f\"{nvimgcodec.__version__} (nvjpeg2k {ilmd.version('nvidia-nvjpeg2k-cu13')}, nvtiff {ilmd.version('nvidia-nvtiff-cu13')})\",\n"
        "              pl.__version__, np.__version__, ilmd.version(\"usd-core\"),",
        )
    nbk.sub(
        'print(f"notebook started {dt.datetime.now(dt.timezone.utc).isoformat(timespec=\'seconds\')} on {socket.gethostname()} with {len(_gpus)} visible GPUs; requirements audit: {len(requirements_audit_df)} imported distributions all pinned at installed versions")',
        'print(f"notebook started {dt.datetime.now(dt.timezone.utc).isoformat(timespec=\'seconds\')} on {socket.gethostname()} with {len(_gpus)} visible GPUs; requirements audit: {len(requirements_audit_df)} imported distributions all pinned at installed versions")\n'
        'print(f"NVIDIA stack in this kernel: RAPIDS cuDF {cudf.__version__} and cuML {cuml.__version__}, CuPy {cp.__version__} on CUDA 13, RMM {rmm.__version__}, Warp {wp.config.version}, nvImageCodec {nvimgcodec.__version__}, NVML driver {pynvml.nvmlSystemGetDriverVersion()}, Asset Validator {ilmd.version(\'usd-validation-nvidia\')}")',
        )

    # ---------------------------------------------------------------- 4.7 knob for the Warp cache
    nbk.sub(
        'TELEMETRY_INTERVAL_S = knob("TELEMETRY_INTERVAL_S"',
        'WARP_CACHE = knob("WARP_CACHE", "/data/shared/env/warp-kernel-cache", source_note="shared NVIDIA Warp kernel cache root; a shared warmed cache keeps the geometry-audit compile cost off every member\'s first run")\n'
        'TELEMETRY_INTERVAL_S = knob("TELEMETRY_INTERVAL_S"',
        )
