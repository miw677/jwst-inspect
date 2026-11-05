# %% [markdown]
# # Measured Optics On JWST V3
#
# Materials and radiometry study, experiment `measured_optics_jwst_v3_v1`, task card G1-11S, reopened. The run carries the measured-optics v2 families onto the current JWST release v3 through a class-to-material family map, with three inputs measured rather than assumed where a public source allows: the overcoat thickness is checked against the published OTE throughput, the rip-stop strip width is measured in a photograph of the deployed flight sunshield, and every family reaches only the prims of its own class.
#
# The run renders the published v3 validation views under their release camera poses and exposures: a reference, a second launch, a four-times-sample anchor, the v2 families over the untouched release, and two overcoat sensitivity arms on the presets that light the mirror. It writes the noise floor and tolerance before any comparison that depends on them. Protocol `research/studies/materials_radiometry/protocols/measured_optics_jwst_v3_v1.md`.

# %% [markdown]
# ## Contents
#
# - [1. Setup & Provenance](#1-setup--provenance)
# - [2. Parameters](#2-parameters)
# - [3. Inputs & Provenance](#3-inputs--provenance)
# - [4. Overcoat Thickness](#4-overcoat-thickness)
# - [5. Rip-Stop Width](#5-rip-stop-width)
# - [6. Family Map & V2 Layers](#6-family-map--v2-layers)
# - [7. Renders](#7-renders)
# - [8. Noise Floor & Tolerance](#8-noise-floor--tolerance)
# - [9. V2 Comparison](#9-v2-comparison)
# - [10. Cost](#10-cost)
# - [11. Acceptance & Close-Out](#11-acceptance--close-out)

# %% [markdown]
# ## 1. Setup & Provenance
#
# ### 1.1 Imports & Environment
#
# The pinned kernel and the package harness. CuPy carries the per-pixel work, the photograph measurement and the image metrics on the granted device.

# %%
# imports
import json  # reports, sidecars and records
import math  # angles for the strip overlay
import os  # environment knobs and attempt binding
import platform  # runtime identity
import sys  # interpreter identity
import time  # wall-clock per phase
from concurrent.futures import ThreadPoolExecutor  # one warm-up launch per cache lane at once
from pathlib import Path  # every path in this run
from types import SimpleNamespace  # one capture result per arm gathered from its preset launches

import matplotlib.pyplot as plt  # figures
import numpy as np  # host arrays
import pandas as pd  # tables
from IPython.display import display  # dataframe display
from PIL import Image, ImageDraw  # the sunshield photograph and its strip overlay
from pxr import Usd  # release shader inputs read through composition

import dtlib  # package root
from dtlib import (  # harness
    acceptance,
    allocation,
    cache,
    config,
    container,
    figures,
    glare,
    imagecompare,
    optics_v2,
    ote_fit,
    perf,
    renders,
    renderstage,
    report,
    run,
    seam_width,
    spectral,
    telemetry,
    thinfilm,
)

try:
    import cupy as cp  # device arrays for per-pixel statistics
    from cupyx.scipy import ndimage as cp_ndimage  # device filters for structural similarity
except ImportError:
    cp = None
    cp_ndimage = None

NOTEBOOK_STARTED = time.perf_counter()
EXPERIMENT = "measured_optics_jwst_v3_v1"
STUDY = "materials_radiometry"
TEAM_ROOT = Path(dtlib.__file__).resolve().parents[2]
REC709_LUMA = np.array([0.2126, 0.7152, 0.0722], dtype=np.float32)
report.defined("ENV", experiment=EXPERIMENT, study=STUDY, python=platform.python_version(), executable=sys.executable, numpy=np.__version__, pandas=pd.__version__, cupy=(cp.__version__ if cp else "absent"), team_root=TEAM_ROOT)

# %% [markdown]
# ### 1.2 Allocation
#
# The captures run as container steps inside this allocation and the notebook's own array work runs on the same granted device. A missing device stops the run here rather than moving per-pixel work to the host.

# %%
# read the granted allocation and pin the array module to the granted device
GRANTED = allocation.detect()
display(pd.DataFrame([{"job_id": GRANTED.job_id or "absent", "source": GRANTED.source, "shards": GRANTED.shards, "slice_mib": GRANTED.slice_mib, "budget_mib": GRANTED.budget_mib, "cpus": GRANTED.cpus, "device_uuid": (GRANTED.device_uuids[0] if GRANTED.device_uuids else "absent"), "helper_says": allocation.budget_from_helper()}]).T.rename(columns={0: "value"}))
DEVICE = bool(GRANTED.in_allocation and GRANTED.device_uuids and cp is not None)
if not DEVICE:
    raise RuntimeError(f"this run needs a granted device for its per-pixel work: in_allocation={GRANTED.in_allocation} devices={len(GRANTED.device_uuids)} cupy={cp is not None}")
xp = cp
report.defined("ALLOC", in_allocation=GRANTED.in_allocation, budget_mib=GRANTED.budget_mib, device=DEVICE, array_module=xp.__name__)

# %% [markdown]
# ### 1.3 Attempt Binding & Seed
#
# The run binds to the attempt `tools/allocate_attempt.py` allocated for this experiment and seeds every library that takes a seed from the project seed.

# %%
# bind the run to its allocated attempt
ATTEMPT_ROOT = Path(os.environ["DT_ATTEMPT_ROOT"])
ATTEMPT = json.loads((ATTEMPT_ROOT / "attempt.json").read_text(encoding="utf-8"))
if ATTEMPT["experiment"] != EXPERIMENT:
    raise ValueError(f"attempt {ATTEMPT['attempt_id']} was allocated for {ATTEMPT['experiment']}, not {EXPERIMENT}")
WORKSPACE = ATTEMPT_ROOT / "outputs"
WORKSPACE.mkdir(parents=True, exist_ok=True)
SEEDED = run.seed_everything()
cp.random.seed(run.PROJECT_SEED)
GIT = run.git_identity(TEAM_ROOT)
report.defined("ATTEMPT", attempt=ATTEMPT["attempt_id"], protocol_sha256=ATTEMPT["protocol_sha256"][:16], seed=run.PROJECT_SEED, seeded=",".join(f"{k}:{v}" for k, v in SEEDED.items()), code_commit=GIT["commit"][:12], worktree=GIT["state"])

# %% [markdown]
# ### 1.4 Telemetry
#
# Compute sampling starts here and runs to the close-out cell.

# %%
# start the compute sampler bound to the granted device
TELEMETRY_INTERVAL_S = float(os.environ.get("DT_TELEMETRY_INTERVAL_S", "5"))
SAMPLER = telemetry.Sampler(interval_s=TELEMETRY_INTERVAL_S, device_uuid=GRANTED.device_uuids[0]).start()
SAMPLER.set_phase("setup")
print(f"[TELEMETRY start] interval_s={SAMPLER.interval_s} device={SAMPLER.device_uuid} phase=setup")

# %% [markdown]
# ## 2. Parameters
#
# Every tunable, resolved from the common pipeline layer, the JWST target layer and this experiment's layer, then frozen. A reviewer changes any of them with a `DT_<NAME>` variable and re-runs.

# %%
# resolve and freeze the configuration
K = config.Registry(EXPERIMENT, [TEAM_ROOT / "config" / "common" / "pipeline.yaml", TEAM_ROOT / "config" / "targets" / "jwst" / "target.yaml", TEAM_ROOT / "config" / "experiments" / f"{EXPERIMENT}.yaml"])
PKG_PATH = config.path_resolver(TEAM_ROOT)
RUN_MODE = K.run_mode
SPEC_PATH = K("OPTICS_SPEC", "config/targets/jwst/measured_optics_v2_on_v3.yaml", PKG_PATH)
VIEWS_DIR = K("OPTICS_VIEWS_DIR", "/data/shared/assets/digital_twin/jwst_inspect_scene/versions/v3/validation_renders", config.as_path)
SOURCE_SCOPE = K("OPTICS_SOURCE_SCOPE", "/World/Looks/MeasuredMaterials")
COPY_SCOPE = K("OPTICS_COPY_SCOPE", "/World/Looks/MeasuredOpticsV2")
CLASS_ATTR = K("OPTICS_CLASS_ATTR", "semantic:class")
OPTICAL_CONSTANTS_DIR = K("OPTICS_OPTICAL_CONSTANTS_DIR", "/data/shared/raw/env_lighting/optical_constants", config.as_path)
OTE_ARCHIVE = K("OPTICS_OTE_ARCHIVE", "/data/shared/raw/telescope_throughput/pandeia_2026.7/pandeia_data-2026.7-jwst.tar.gz", config.as_path)
OTE_MEMBER = K("OPTICS_OTE_MEMBER", "pandeia_data-2026.7-jwst/jwst/telescope/jwst_telescope_ote_thruput_20221006094019.fits")
OTE_WINDOWS_UM = K("OPTICS_OTE_WINDOWS_UM", "0.6-1.9,0.8-1.9", config.as_str_list)
OTE_GRID_NM = K("OPTICS_OTE_GRID_NM", "0,300,0.5", config.as_float_list, units="nm")
OTE_MIRRORS = K("OPTICS_OTE_MIRRORS", 4, int, units="reflections")
OTE_REFERENCE_UM = K("OPTICS_OTE_REFERENCE_UM", 0.6, float, units="um")
OTE_INTERVAL_FACTOR = K("OPTICS_OTE_INTERVAL_FACTOR", 1.1, float, units="ratio")
PHOTO_PATH = K("SEAM_PHOTO", "/data/shared/raw/telescope_photos/jwst_sunshield/sunshield_test_2019_50218709482.jpg", config.as_path)
SEAM_PERIOD_M = K("SEAM_PERIOD_M", 1.83, float, units="m")
SEAM_REGIONS = K("SEAM_REGIONS", "0.0:0.50:0.248:0.398;0.0:0.36:0.10:0.248")
SEAM_KNOBS = {
    "ridge_sigma_px": K("SEAM_RIDGE_SIGMA_PX", 1.5, float, units="px"),
    "ridge_percentile": K("SEAM_RIDGE_PERCENTILE", 95.0, float, units="percentile"),
    "polarity": K("SEAM_POLARITY", "bright"),
    "theta_band_deg": K("SEAM_THETA_BAND_DEG", "80,100", config.as_float_list, units="deg"),
    "theta_step_deg": K("SEAM_THETA_STEP_DEG", 0.1, float, units="deg"),
    "rho_step_px": K("SEAM_RHO_STEP_PX", 1.0, float, units="px"),
    "max_lines": K("SEAM_MAX_LINES", 40, int, units="lines"),
    "nms_theta_bins": K("SEAM_NMS_THETA_BINS", 10, int, units="bins"),
    "nms_rho_bins": K("SEAM_NMS_RHO_BINS", 10, int, units="bins"),
    "min_votes": K("SEAM_MIN_VOTES", 120, int, units="pixels"),
    "band_px": K("SEAM_BAND_PX", 2.0, float, units="px"),
    "gap_px": K("SEAM_GAP_PX", 60.0, float, units="px"),
    "min_run_px": K("SEAM_MIN_RUN_PX", 400.0, float, units="px"),
    "profile_half_width_px": K("SEAM_PROFILE_HALF_WIDTH_PX", 16.0, float, units="px"),
    "profile_step_px": K("SEAM_PROFILE_STEP_PX", 0.25, float, units="px"),
    "profile_samples": K("SEAM_PROFILE_SAMPLES", 600, int, units="samples"),
    "flank_fraction": K("SEAM_FLANK_FRACTION", 0.2, float, units="fraction"),
    "initial_width_px": K("SEAM_INITIAL_WIDTH_PX", 6.0, float, units="px"),
    "min_snr": K("SEAM_MIN_SNR", 3.0, float, units="ratio"),
    "min_r2": K("SEAM_MIN_R2", 0.5, float, units="fraction"),
    "max_width_px": K("SEAM_MAX_WIDTH_PX", 20.0, float, units="px"),
    "merge_px": K("SEAM_MERGE_PX", 6.0, float, units="px"),
    "min_relative_amplitude": K("SEAM_MIN_RELATIVE_AMPLITUDE", 0.4, float, units="fraction"),
    "min_overlap_px": K("SEAM_MIN_OVERLAP_PX", 300.0, float, units="px"),
    "spacing_ratio_min": K("SEAM_SPACING_RATIO_MIN", 0.6, float, units="ratio"),
    "spacing_ratio_max": K("SEAM_SPACING_RATIO_MAX", 1.6, float, units="ratio"),
    "max_angle_between_deg": K("SEAM_MAX_ANGLE_BETWEEN_DEG", 6.0, float, units="deg"),
    "resolved_width_px": K("SEAM_RESOLVED_WIDTH_PX", 4.0, float, units="px"),
}
SEAM_MIN_PAIRS = K("SEAM_MIN_PAIRS", 3, int, units="pairs")
VARIANT_PRIM = K("OPTICS_VARIANT_PRIM", "/World/Environment")
VARIANT_SET = K("OPTICS_VARIANT_SET", "lighting")
VIEW_NAMES = K("OPTICS_VIEW_NAMES", "", config.as_str_list, test=K("OPTICS_VIEW_NAMES_TEST", "mirror_face_on,three_quarter_upper,sunshield_top", config.as_str_list))
WIDTH = K("OPTICS_WIDTH", 1920, int, units="px")
HEIGHT = K("OPTICS_HEIGHT", 1080, int, units="px")
TOTAL_SPP = K("OPTICS_TOTAL_SPP", 128, int, test=K("OPTICS_TOTAL_SPP_TEST", 16, int), units="samples")
ANCHOR_FACTOR = K("OPTICS_ANCHOR_FACTOR", 4, int, units="ratio")
SENSITIVITY_PRESETS = K("OPTICS_SENSITIVITY_PRESETS", "grazing_relief,mirror_specular", config.as_str_list)
OVERCOAT_LADDER_NM = K("OPTICS_OVERCOAT_LADDER_NM", "0,10,16,25,50,100", config.as_float_list, units="nm")
OVERCOAT_ARMS_NM = K("OPTICS_OVERCOAT_ARMS_NM", "16,50", config.as_float_list, units="nm")
COLOUR_RESIDUAL_MAX = K("OPTICS_COLOUR_RESIDUAL_MAX", 1e-4, float, units="linear")
TEXTURE_PX = K("OPTICS_TEXTURE_PX", 2048, int, test=K("OPTICS_TEXTURE_PX_TEST", 512, int), units="px")
DETECT_RATIO = K("OPTICS_DETECT_RATIO", 3.0, float, units="ratio")
CAPTURE_WORKERS = K("OPTICS_CAPTURE_WORKERS", 3, int, units="workers")
REQUIRED_MIB = K("OPTICS_REQUIRED_MIB", 7000, int, units="MiB")
CAPTURE_TIMEOUT_S = K("OPTICS_CAPTURE_TIMEOUT_S", 7200.0, float, units="s")
CACHE_FAMILY = K("OPTICS_CACHE_FAMILY", "optics_jwst_v3")
ANNOTATORS = K("OPTICS_ANNOTATORS", "rgb,distance_to_camera,normals,semantic_segmentation,instance_segmentation")
CACHE_ENABLED = K("OPTICS_CACHE_ENABLED", True, config.as_bool)
GLARE_MIN_GROUP_PIXELS = K("GLARE_MIN_GROUP_PIXELS", 1, int, units="pixels")
GLARE_UNLIT_QUANTA = K("GLARE_UNLIT_QUANTA", 1.0, float, units="quanta")
GLARE_MIN_PAIRS = K("GLARE_MIN_PAIRS_PER_STRATUM", 3, int, units="pairs")
GLARE_TOL_MULTIPLIER = K("GLARE_TOL_NOISE_MULTIPLIER", 3.0, float, units="ratio")
GLARE_TOL_BOOTSTRAP_DRAWS = K("GLARE_TOL_BOOTSTRAP_DRAWS", 20000, int, units="draws")
GLARE_MAX_SHADER_WARMUP_S = K("GLARE_TOL_MAX_SHADER_WARMUP_S", 60.0, float, units="s")
GLARE_NUMERATOR = K("GLARE_NUMERATOR_CLASSES", "primary_mirror_segment", config.as_str_list)
GLARE_DENOMINATOR = K("GLARE_DENOMINATOR_CLASSES", "thermal_blanket,spacecraft_bus", config.as_str_list)
CIE_CMF_CSV = K("OPTICS_CIE_CMF_CSV", "data/cie/CIE_xyz_1931_2deg.csv", PKG_PATH)
CIE_ILLUMINANT_CSV = K("OPTICS_CIE_ILLUMINANT_CSV", "data/cie/CIE_std_illum_D65.csv", PKG_PATH)
# the exposure contract the release captures declared; the per-view time comes from each published capture
EXPOSURE_TONEMAP_OP = K("EXPOSURE_TONEMAP_OP", 1, int)
EXPOSURE_FILM_ISO = K("EXPOSURE_FILM_ISO", 100.0, float, units="ISO")
EXPOSURE_F_NUMBER = K("EXPOSURE_F_NUMBER", 5.0, float)
EXPOSURE_RESPONSIVITY = K("EXPOSURE_RESPONSIVITY", 1.0, float)
EXPOSURE_SRGB_TO_GAMMA = K("EXPOSURE_SRGB_TO_GAMMA", True, config.as_bool)
EXPOSURE_LADDER = K("EXPOSURE_LADDER", "2.0,2e-9,1")
EXPOSURE_LADDER_SPP = K("EXPOSURE_LADDER_SPP", 32, int, units="samples")
EXPOSURE_BAND_LOW = K("EXPOSURE_BAND_LOW", 0.05, float, units="fraction")
EXPOSURE_BAND_HIGH = K("EXPOSURE_BAND_HIGH", 0.90, float, units="fraction")
EXPOSURE_TARGET_MEDIAN = K("EXPOSURE_TARGET_MEDIAN", 0.2121, float, units="fraction")
EXPOSURE_CLIPPED_MAX = K("EXPOSURE_CLIPPED_MAX", 0.25, float, units="fraction")
EXPOSURE_SUBJECT_MIN_FRACTION = K("EXPOSURE_SUBJECT_MIN_FRACTION", 0.02, float, units="fraction")
EXPOSURE_DEPTH_BACKGROUND_FACTOR = K("EXPOSURE_DEPTH_BACKGROUND_FACTOR", 3.0, float)
EXPOSURE_PROBE_STOPS = K("EXPOSURE_PROBE_STOPS", 2.0, float, units="stops")
EXPOSURE_SETTLE_STEPS = K("EXPOSURE_SETTLE_STEPS", 1, int, units="steps")
RENDER_DENOISER = K("RENDER_DENOISER", True, config.as_bool)
KIT_EXPERIENCE = K("KIT_EXPERIENCE", "/isaac-sim/apps/isaacsim.exp.base.kit")
KIT_WARMUP_STEPS = K("KIT_WARMUP_STEPS", 2, int, units="steps")
GATE_TOL_STOPS = K("GLARE_RATIO_TOL_STOPS", 0.002013304800287266, float, units="stops")
CONFIG_HASH = K.freeze()
display(pd.DataFrame(K.rows()))
UNLIT_FLOOR = GLARE_UNLIT_QUANTA * glare.linear_quantum()
JWST_GROUPS = {"gold": GLARE_NUMERATOR, "aluminium": GLARE_DENOMINATOR}
SEAM_KNOBS["regions"] = [{"roi": [float(v) for v in region.split(":")]} for region in SEAM_REGIONS.split(";") if region.strip()]
SEAM_KNOBS["luma_weights"] = REC709_LUMA.tolist()
print(f"[PARAMS frozen] run_mode={RUN_MODE} config_sha256={CONFIG_HASH[:16]} knobs={len(K.rows())} spp={TOTAL_SPP} anchor_spp={TOTAL_SPP * ANCHOR_FACTOR} workers={CAPTURE_WORKERS} texture_px={TEXTURE_PX} seam_regions={len(SEAM_KNOBS['regions'])} gate_tol_stops={GATE_TOL_STOPS:.4g}")

# %% [markdown]
# ### 2.1 Run Identity
#
# The run opens its own directory under the attempt so every table, figure, layer and render registers against one run id.

# %%
# open the run this experiment writes through
RUN = run.Run.open(EXPERIMENT, WORKSPACE / "runs", CONFIG_HASH, run_mode=RUN_MODE, subdirs=("renders", "usd", "textures", "sources"), resolved_config_yaml=K.to_yaml())
ACCEPT = acceptance.Sheet(EXPERIMENT)
display(pd.DataFrame([RUN.identity()]).T.rename(columns={0: "value"}))
print(f"[RUN open] run_id={RUN.run_id} root={RUN.root} job={os.environ.get('SLURM_JOB_ID', 'absent')}")

# %% [markdown]
# ## 3. Inputs & Provenance
#
# ### 3.1 Family Specification
#
# Every parameter with its basis. A measured or public-source value names its source; a design assumption says so; the strip width is marked as measured in this run. The loader refuses any parameter without a value and a recognised basis.

# %%
# load the v3 family specification and show the provenance of every parameter
SAMPLER.set_phase("inputs")
stage = report.start("SPEC", spec=str(SPEC_PATH))
SPEC = optics_v2.load_spec(SPEC_PATH)
RELEASE = Path(SPEC["release_stage"])
PARAMETERS = pd.DataFrame(optics_v2.parameter_rows(SPEC))
display(PARAMETERS[["family", "parameter", "value", "basis", "source"]])
PARAMETERS_PATH = RUN.write_text(RUN.dir("reports") / "v2_parameters.csv", PARAMETERS.to_csv(index=False), role="table")
stage.done("MEASURED", parameters=len(PARAMETERS), by_basis=",".join(f"{k}:{v}" for k, v in PARAMETERS["basis"].value_counts().items()), release=RELEASE.name, release_sha256=run.sha256_file(RELEASE)[:16], table=PARAMETERS_PATH.name)

# %% [markdown]
# ### 3.2 Release Views & Exposure
#
# The published v3 capture reports supply every camera pose and the calibrated exposure time of each preset. The exposure contract of each report is checked against the frozen knobs before anything renders.

# %%
# read the published views and check their exposure contract matches this run's knobs
def release_views(views_dir: Path, names: list[str], stage) -> tuple[list[dict], pd.DataFrame, dict[str, str]]:
    """The published views of every preset, named preset__view, with their pose, exposure and variant, and the view each preset's exposure was calibrated on."""
    views, rows, calibration = [], [], {}
    for report_path in sorted(views_dir.glob("*/capture_report.json")):
        preset = report_path.parent.name
        payload = renders.read_capture_report(report_path)
        calibration[preset] = f"{preset}__{payload['exposure']['calibration_view']}"
        for capture in payload["captures"]:
            # the calibration view always renders, because the exposure probe meters it
            if names and capture["view"] not in names and capture["view"] != payload["exposure"]["calibration_view"]:
                continue
            exposure_block = capture["exposure"]
            mismatch = {key: (exposure_block[key], expected) for key, expected in (("tonemap_op", EXPOSURE_TONEMAP_OP), ("film_iso", EXPOSURE_FILM_ISO), ("f_number", EXPOSURE_F_NUMBER), ("responsivity", EXPOSURE_RESPONSIVITY), ("srgb_to_gamma", EXPOSURE_SRGB_TO_GAMMA)) if exposure_block[key] != expected}
            if mismatch or bool(capture["denoiser"]) != RENDER_DENOISER or capture["renderer"] != "PathTracing":
                raise RuntimeError(f"{report_path} view {capture['view']} was rendered under a different contract: {mismatch} denoiser={capture['denoiser']} renderer={capture['renderer']}")
            # the lens travels with the pose
            view = {"name": f"{preset}__{capture['view']}", "position": capture["position"], "look_at": capture["look_at"], "exposure_time_s": float(exposure_block["exposure_time_s"]), "focal_length_mm": float(capture["focal_length_mm"]), "horizontal_aperture_mm": float(capture["horizontal_aperture_mm"]), "variant": {"set": VARIANT_SET, "selection": preset}}
            if capture.get("up"):
                view["up"] = capture["up"]
            views.append(view)
            rows.append({"preset": preset, "view": capture["view"], "exposure_time_s": view["exposure_time_s"], "focal_length_mm": view["focal_length_mm"], "total_spp": capture["total_spp"], "px": f"{capture['width']}x{capture['height']}", "report": str(report_path)})
        stage.step(preset=preset, views=sum(1 for v in views if v["variant"]["selection"] == preset), report_sha256=run.sha256_file(report_path)[:16])
    if not views:
        raise RuntimeError(f"no published views under {views_dir} match {names or 'all'}")
    return views, pd.DataFrame(rows), calibration

stage = report.start("VIEWS", views_dir=str(VIEWS_DIR), names=",".join(VIEW_NAMES) or "all")
VIEWS, VIEW_TABLE, CALIBRATION_VIEWS = release_views(VIEWS_DIR, VIEW_NAMES, stage)
display(VIEW_TABLE.groupby("preset", as_index=False).agg(views=("view", "count"), exposure_time_s=("exposure_time_s", "first"), total_spp=("total_spp", "first"), px=("px", "first")))
stage.done("MEASURED", views=len(VIEWS), presets=VIEW_TABLE["preset"].nunique(), calibration=CALIBRATION_VIEWS, published_spp=sorted(set(VIEW_TABLE["total_spp"])), run_spp=TOTAL_SPP)

# %% [markdown]
# ### 3.3 Optical Constants & Overcoat Dispersion
#
# The gold tables are the measured files the release library grounds on. The silica dispersion is fetched once into the attempt with its source URL, retrieval time, size and sha256 recorded in the attempt manifest.

# %%
# load the metal tables and fetch the overcoat dispersion into the attempt
stage = report.start("OPTICAL CONSTANTS", directory=str(OPTICAL_CONSTANTS_DIR))
GOLD_BODY = SPEC["families"]["gold_mirror"]
SOURCES_MANIFEST = RUN.dir("sources") / "manifest.json"
OVERCOAT_URL = optics_v2.value(GOLD_BODY, "overcoat_table_url")
print(f"[FETCH before] url={OVERCOAT_URL} retrieved_at_utc={run.utc_stamp()} dest={RUN.dir('sources')}")
OVERCOAT_ENTRY = spectral.fetch(OVERCOAT_URL, RUN.dir("sources") / "SiO2_Malitson.yml", SOURCES_MANIFEST)
RUN.register(RUN.dir("sources") / "SiO2_Malitson.yml", role="input", origin="downloaded")
OVERCOAT_INDEX = thinfilm.read_index(RUN.dir("sources") / "SiO2_Malitson.yml")
GOLD_TABLES = [optics_v2.value(GOLD_BODY, "metal_table"), optics_v2.value(GOLD_BODY, "metal_table_alternate")]
TABLE_FILES = {name: OPTICAL_CONSTANTS_DIR / f"{name}.yml" for name in GOLD_TABLES}
TABLES = {name: thinfilm.read_index(path) for name, path in TABLE_FILES.items()}
display(pd.DataFrame([{"source": name, "path": str(path), "sha256": run.sha256_file(path)[:16], "type": TABLES[name]["type"], "rows": len(TABLES[name]["table"]) if TABLES[name]["type"] == "tabulated" else 0} for name, path in TABLE_FILES.items()] + [{"source": "SiO2_Malitson", "path": OVERCOAT_URL, "sha256": OVERCOAT_ENTRY["sha256"][:16], "type": OVERCOAT_INDEX["type"], "rows": 0}]))
CMF = spectral.load_cmf(CIE_CMF_CSV)
ILLUMINANT = spectral.load_illuminant(CIE_ILLUMINANT_CSV)
GRID_NM = thinfilm.integration_grid(CMF, ILLUMINANT)
stage.done("MEASURED", tables=len(TABLES), overcoat_sha256=OVERCOAT_ENTRY["sha256"][:16], overcoat_bytes=OVERCOAT_ENTRY["bytes"], grid_nm=f"{GRID_NM[0]:.0f}-{GRID_NM[-1]:.0f}")

# %% [markdown]
# ### 3.4 Published OTE Throughput
#
# The OTE throughput table is read from the STScI Pandeia reference-data archive in the shared raw tree, without extracting it. Its header names the budget it came from; the run prints that pedigree so the fit below is read as a check against a budget, not against a measurement of the coating alone.

# %%
# read the OTE throughput table and its pedigree from the archive
stage = report.start("OTE TABLE", archive=str(OTE_ARCHIVE), member=OTE_MEMBER)
OTE_ARCHIVE_SHA = run.sha256_file(OTE_ARCHIVE)
OTE = ote_fit.read_table(OTE_ARCHIVE, OTE_MEMBER)
display(pd.DataFrame([OTE["header"]]).T.rename(columns={0: "value"}))
print(f"[OTE] archive_sha256={OTE_ARCHIVE_SHA[:16]} bytes={OTE_ARCHIVE.stat().st_size:,} rows={OTE['rows']} wavelength_um={OTE['wavelength_um'].min():.2f}-{OTE['wavelength_um'].max():.1f} throughput={OTE['throughput'].min():.4f}-{OTE['throughput'].max():.4f} pedigree={OTE['header']['PEDIGREE']!r} verified={OTE['header']['VERIFIED']!r}")
stage.done("MEASURED", rows=OTE["rows"], archive_sha256=OTE_ARCHIVE_SHA[:16])

# %% [markdown]
# ### 3.5 Sunshield Photograph
#
# The October 2019 flight-sunshield deployment photograph, the one public view whose original resolves the rip-stop grid, read from the shared raw tree with its sha256.

# %%
# read the photograph and show it beside its declared measurement regions
stage = report.start("PHOTO", path=str(PHOTO_PATH))
PHOTO_SHA = run.sha256_file(PHOTO_PATH)
PHOTO = np.asarray(Image.open(PHOTO_PATH).convert("RGB"))
fig, ax = plt.subplots(figsize=(15, 5.4))
ax.imshow(PHOTO)
for index, region in enumerate(SEAM_KNOBS["regions"]):
    y0, y1, x0, x1 = region["roi"]
    h, w = PHOTO.shape[:2]
    ax.add_patch(plt.Rectangle((x0 * w, y0 * h), (x1 - x0) * w, (y1 - y0) * h, fill=False, edgecolor=figures.ACCENT, linewidth=2))
    ax.text(x0 * w + 20, y0 * h + 60, f"region {index}", color=figures.ACCENT, fontsize=10)
ax.set_title("Flight sunshield deployment, October 2019, with the strip measurement regions")
ax.axis("off")
fig.tight_layout()
FIGURE_PHOTO = figures.publish(fig, RUN.dir("figures") / "seam_photo_regions.png", subject="the flight sunshield deployment photograph with the regions the strip width is measured in", sidecar={"photo": str(PHOTO_PATH), "sha256": PHOTO_SHA, "shape": list(PHOTO.shape), "regions": SEAM_KNOBS["regions"]})
stage.done("MEASURED", shape=list(PHOTO.shape), sha256=PHOTO_SHA[:16], figure=FIGURE_PHOTO.name)

# %% [markdown]
# ## 4. Overcoat Thickness
#
# ### 4.1 Half-Space Check
#
# The coating model treats the gold as a half-space. That holds only where one pass through the published gold thickness transmits a negligible fraction, so the transmission is computed from the same measured tables.

# %%
# single-pass transmission through the published metal thickness
SAMPLER.set_phase("overcoat")
HALF_SPACE = []
stage = report.start("HALF SPACE", tables=len(TABLES), grid_points=len(GRID_NM))
for name in report.track(stage, GOLD_TABLES, total=len(GOLD_TABLES)):
    metal, _ = thinfilm.complex_index(TABLES[name], GRID_NM)
    trans = thinfilm.film_transmission(metal, float(optics_v2.value(GOLD_BODY, "metal_thickness_nm")), GRID_NM)
    HALF_SPACE.append({"table": name, "thickness_nm": optics_v2.value(GOLD_BODY, "metal_thickness_nm"), "max_transmission": float(trans.max()), "at_nm": float(GRID_NM[int(np.argmax(trans))]), "median_transmission": float(np.median(trans))})
HALF_SPACE = pd.DataFrame(HALF_SPACE)
display(HALF_SPACE)
stage.done("MEASURED", rows=len(HALF_SPACE), max_transmission=float(HALF_SPACE["max_transmission"].max()))

# %% [markdown]
# ### 4.2 Colour Across The Overcoat Ladder
#
# Linear Rec. 709 colour and luminous reflectance of the coated gold across the overcoat ladder, for both measured gold tables. The design-thickness row of the primary table must reproduce the gold colour the v3 release authored, which checks the whole spectral chain against the published scene.

# %%
# coated gold colours and the check against the release's authored gold
COATING_ROWS = []
stage = report.start("COATINGS", tables=len(GOLD_TABLES), ladder_nm=",".join(f"{t:g}" for t in OVERCOAT_LADDER_NM), device=DEVICE)
for table_name in report.track(stage, GOLD_TABLES, total=len(GOLD_TABLES)):
    for row in optics_v2.coating_colours(TABLES[table_name], OVERCOAT_INDEX, OVERCOAT_LADDER_NM, GRID_NM, CMF, ILLUMINANT, device=DEVICE):
        COATING_ROWS.append({"coating": f"gold_{table_name}", **row})
COATINGS = pd.DataFrame(COATING_ROWS)
display(COATINGS)
COATINGS_PATH = RUN.write_text(RUN.dir("reports") / "coating_colours.csv", COATINGS.to_csv(index=False), role="table")

def colour_at(coating: str, thickness_nm: float) -> tuple[float, float, float]:
    """The coated colour at one ladder thickness; a thickness off the ladder is an error."""
    row = COATINGS[(COATINGS["coating"] == coating) & (COATINGS["overcoat_nm"] == float(thickness_nm))]
    if row.empty:
        raise ValueError(f"overcoat {thickness_nm} nm is not on the ladder {OVERCOAT_LADDER_NM}")
    return (float(row.iloc[0]["r"]), float(row.iloc[0]["g"]), float(row.iloc[0]["b"]))

RELEASE_STAGE = Usd.Stage.Open(str(RELEASE))
GOLD_SHADER = f"{SOURCE_SCOPE}/gold_overcoated/MdlSurface"
RELEASE_GOLD = tuple(float(v) for v in RELEASE_STAGE.GetPrimAtPath(GOLD_SHADER).GetAttribute("inputs:diffuse_color_constant").Get())
DESIGN_NM = float(optics_v2.value(GOLD_BODY, "overcoat_thickness_nm"))
PRIMARY_COATING = f"gold_{optics_v2.value(GOLD_BODY, 'metal_table')}"
DESIGN_COLOUR = colour_at(PRIMARY_COATING, DESIGN_NM)
RELEASE_RESIDUAL = float(np.max(np.abs(np.array(DESIGN_COLOUR) - np.array(RELEASE_GOLD))))
fig, axes = plt.subplots(1, 2, figsize=(13, 4.2))
for label, group in COATINGS.groupby("coating"):
    axes[0].plot(group["overcoat_nm"], group["luminous_reflectance"], marker="o", label=label)
    axes[1].scatter(group["overcoat_nm"], np.full(len(group), list(COATINGS["coating"].unique()).index(label)), c=np.clip(group[["r", "g", "b"]].to_numpy(), 0, 1) ** (1 / 2.2), s=500, marker="s")
axes[0].axvline(DESIGN_NM, color=figures.ACCENT, linestyle="--", label=f"design {DESIGN_NM:g} nm")
axes[0].set_xlabel("overcoat thickness (nm)")
axes[0].set_ylabel("luminous reflectance (D65, CIE 1931)")
axes[0].set_title("Protected gold against overcoat thickness")
axes[0].legend(fontsize=8)
axes[0].grid(alpha=0.3)
axes[1].set_yticks(range(COATINGS["coating"].nunique()))
axes[1].set_yticklabels(list(COATINGS["coating"].unique()))
axes[1].set_xlabel("overcoat thickness (nm)")
axes[1].set_title("Display swatches of the coated colour")
fig.tight_layout()
FIGURE_COATING = figures.publish(fig, RUN.dir("figures") / "coating_colours.png", subject="luminous reflectance and colour swatches of protected gold across the overcoat ladder for both measured gold tables", sidecar={"coatings": COATINGS.to_dict(orient="records"), "release_gold": RELEASE_GOLD, "design_nm": DESIGN_NM, "design_colour": DESIGN_COLOUR, "release_residual": RELEASE_RESIDUAL})
stage.done("MEASURED", rows=len(COATINGS), release_gold=tuple(round(v, 6) for v in RELEASE_GOLD), design_colour=tuple(round(v, 6) for v in DESIGN_COLOUR), release_residual=f"{RELEASE_RESIDUAL:.2e}", limit=COLOUR_RESIDUAL_MAX, figure=FIGURE_COATING.name)

# %% [markdown]
# ### 4.3 Throughput Fit
#
# At every thickness on the grid, the four-reflection product of the coated-gold reflectance is fitted to the published OTE throughput by linear least squares in a flat scale and a short-wavelength term falling as the fourth power of wavelength, for both gold tables and every declared window, inside the gold tables' measured range. The interval is every thickness whose residual lies within the declared factor of the best. The budget folds in contamination and other losses the coating model does not separate, so the fit can show the design thickness consistent with the budget; it cannot measure the thickness.

# %%
# fit the throughput model across the thickness grid for every table, window and model
stage = report.start("OTE FIT", tables=len(GOLD_TABLES), windows=",".join(OTE_WINDOWS_UM), grid_nm=",".join(f"{v:g}" for v in OTE_GRID_NM), mirrors=OTE_MIRRORS, factor=OTE_INTERVAL_FACTOR)
FIT_GRID = np.arange(OTE_GRID_NM[0], OTE_GRID_NM[1] + OTE_GRID_NM[2] / 2, OTE_GRID_NM[2])
FIT_ROWS, FIT_CURVES = [], {}
for table_name in report.track(stage, GOLD_TABLES, total=len(GOLD_TABLES)):
    for window in OTE_WINDOWS_UM:
        lo, hi = (float(v) for v in window.split("-"))
        selected = (OTE["wavelength_um"] >= lo) & (OTE["wavelength_um"] <= hi)
        for short_term in (True, False):
            rows = ote_fit.fit(OTE["wavelength_um"][selected], OTE["throughput"][selected], TABLES[table_name], OVERCOAT_INDEX, FIT_GRID, mirrors=OTE_MIRRORS, reference_um=OTE_REFERENCE_UM, short_wavelength_term=short_term, device=DEVICE)
            span = ote_fit.interval(rows, OTE_INTERVAL_FACTOR)
            FIT_CURVES[(table_name, window, short_term)] = rows
            FIT_ROWS.append({"table": table_name, "window_um": window, "points": int(selected.sum()), "short_wavelength_term": short_term, **span, "design_nm": DESIGN_NM, "design_rms_ratio": ote_fit.rms_at(rows, DESIGN_NM) / span["best_rms"], "design_inside": span["low_nm"] <= DESIGN_NM <= span["high_nm"]})
            stage.step(table=table_name, window=window, short_term=short_term, best_nm=span["best_nm"], low_nm=span["low_nm"], high_nm=span["high_nm"], design_inside=FIT_ROWS[-1]["design_inside"])
FIT = pd.DataFrame(FIT_ROWS)
display(FIT)
FIT_PATH = RUN.write_text(RUN.dir("reports") / "overcoat_throughput_fit.csv", FIT.to_csv(index=False), role="table")
PRIMARY_FIT = FIT[(FIT["table"] == GOLD_TABLES[0]) & (FIT["window_um"] == OTE_WINDOWS_UM[0]) & FIT["short_wavelength_term"]].iloc[0]
fig, axes = plt.subplots(1, 2, figsize=(14, 4.4))
for (table_name, window, short_term), rows in FIT_CURVES.items():
    if short_term:
        axes[0].plot([r["thickness_nm"] for r in rows], [r["rms"] for r in rows], label=f"{table_name} {window} um")
axes[0].axvline(DESIGN_NM, color=figures.ACCENT, linestyle="--", label=f"design {DESIGN_NM:g} nm")
axes[0].axvspan(PRIMARY_FIT["low_nm"], PRIMARY_FIT["high_nm"], color=figures.ACCENT, alpha=0.12, label=f"{GOLD_TABLES[0]} {OTE_WINDOWS_UM[0]} um within {OTE_INTERVAL_FACTOR:g}x")
axes[0].set_xlabel("overcoat thickness (nm)")
axes[0].set_ylabel("rms residual against the OTE throughput")
axes[0].set_title("Throughput fit residual across the thickness grid")
axes[0].legend(fontsize=7)
axes[0].grid(alpha=0.3)
lo, hi = (float(v) for v in OTE_WINDOWS_UM[0].split("-"))
selected = (OTE["wavelength_um"] >= lo) & (OTE["wavelength_um"] <= hi)
best_row = min(FIT_CURVES[(GOLD_TABLES[0], OTE_WINDOWS_UM[0], True)], key=lambda r: r["rms"])
design_row = next(r for r in FIT_CURVES[(GOLD_TABLES[0], OTE_WINDOWS_UM[0], True)] if abs(r["thickness_nm"] - DESIGN_NM) < 1e-9)
wl = OTE["wavelength_um"][selected]
for row, label in ((best_row, f"best {best_row['thickness_nm']:g} nm"), (design_row, f"design {DESIGN_NM:g} nm")):
    product = thinfilm.overcoated_reflectance(thinfilm.complex_index(TABLES[GOLD_TABLES[0]], wl * 1000)[0], thinfilm.complex_index(OVERCOAT_INDEX, wl * 1000)[0], row["thickness_nm"], wl * 1000, device=DEVICE) ** OTE_MIRRORS
    axes[1].plot(wl, row["flat_scale"] * product + row["short_wavelength_scale"] * product * (OTE_REFERENCE_UM / wl) ** 4, label=label)
axes[1].plot(wl, OTE["throughput"][selected], color=figures.SERIES_COLORS[3], linewidth=1.5, linestyle="--", label="published OTE throughput")
axes[1].set_xlabel("wavelength (um)")
axes[1].set_ylabel("throughput")
axes[1].set_title(f"{GOLD_TABLES[0]} model against the published table")
axes[1].legend(fontsize=8)
axes[1].grid(alpha=0.3)
fig.tight_layout()
FIGURE_FIT = figures.publish(fig, RUN.dir("figures") / "overcoat_throughput_fit.png", subject="overcoat throughput fit residual across thickness and the primary model against the published OTE table", sidecar={"fit": FIT.to_dict(orient="records"), "ote_header": OTE["header"], "archive_sha256": OTE_ARCHIVE_SHA})
stage.done("MEASURED", rows=len(FIT), primary_best_nm=PRIMARY_FIT["best_nm"], primary_interval_nm=f"{PRIMARY_FIT['low_nm']:g}-{PRIMARY_FIT['high_nm']:g}", design_inside=bool(PRIMARY_FIT["design_inside"]), design_rms_ratio=round(float(PRIMARY_FIT["design_rms_ratio"]), 3), figure=FIGURE_FIT.name, table=FIT_PATH.name)

# %% [markdown]
# ## 5. Rip-Stop Width
#
# ### 5.1 Strip Detection On The Device
#
# In each declared region, a Hessian ridge filter finds thin bright lines, a Hough transform restricted to the continuous strip direction finds long straight ones, duplicate detections of one strip are merged, and a strip counts as a rip-stop when its fitted contrast is at least the declared fraction of the strongest in its region, which separates the strips from the fainter fold creases between them. The cross-strip direction is not used, because its segments stop at every strip and are offset from row to row.

# %%
# measure every strip in the declared regions on the granted device
SAMPLER.set_phase("seam_width")
stage = report.start("SEAM WIDTH", regions=len(SEAM_KNOBS["regions"]), period_m=SEAM_PERIOD_M, band_deg=SEAM_KNOBS["theta_band_deg"], polarity=SEAM_KNOBS["polarity"], device=DEVICE)
SEAM = seam_width.measure(PHOTO, SEAM_PERIOD_M, {**SEAM_KNOBS, "theta_band_deg": tuple(SEAM_KNOBS["theta_band_deg"])}, device=DEVICE)
LINE_ROWS, PAIR_ROWS = [], []
for region in SEAM["regions"]:
    y0, y1, x0, x1 = region["roi_px"]
    for index, line in enumerate(region["lines"]):
        LINE_ROWS.append({"region": region["region"], "line": index, **{k: v for k, v in line.items() if k not in ("profile", "offsets_px")}})
    PAIR_ROWS.extend({"region": region["region"], **pair} for pair in region["pairs"])
    stage.step(region=region["region"], roi_px=region["roi_px"], ridge_pixels=region["ridge_pixels"], lines=len(region["lines"]), accepted=sum(line["accepted"] for line in region["lines"]), pairs_kept=sum(p["kept"] for p in region["pairs"]))
LINES = pd.DataFrame(LINE_ROWS)
PAIRS = pd.DataFrame(PAIR_ROWS)
display(LINES[["region", "line", "theta_deg", "run_length_px", "accepted", "width_px", "fwhm_px", "polarity", "snr", "r2", "relative_amplitude", "duplicate_of"]])
display(PAIRS)
LINES_PATH = RUN.write_text(RUN.dir("reports") / "seam_lines.csv", LINES.to_csv(index=False), role="table")
PAIRS_PATH = RUN.write_text(RUN.dir("reports") / "seam_pairs.csv", PAIRS.to_csv(index=False), role="table")
SEAM_PATH = RUN.write_json(RUN.dir("reports") / "seam_width.json", {"photo": str(PHOTO_PATH), "photo_sha256": PHOTO_SHA, "knobs": SEAM_KNOBS, **SEAM}, role="report")
stage.done("MEASURED", **SEAM["summary"], record=SEAM_PATH.name)

# %% [markdown]
# ### 5.2 Strips, Profiles & The Measured Width
#
# The overlay shows every detection, accepted or not, so the reader can see which lines the rule took as rip-stops. The contrast distribution shows the gap the relative-amplitude rule sits in. The width is the median over adjacent-strip pairs of the fitted raised-cosine width scaled by the local strip spacing. The photograph's own blur widens every profile, so the width bounds the strip from above.

# %%
# overlay, contrast distribution, accepted profiles and the width the families use
kept = PAIRS[PAIRS["kept"]] if len(PAIRS) else PAIRS
if len(kept) < SEAM_MIN_PAIRS:
    raise RuntimeError(f"the rip-stop width rests on {len(kept)} adjacent-strip pairs, fewer than SEAM_MIN_PAIRS={SEAM_MIN_PAIRS}; widen the regions or revisit the detection rule, the width is not assumed in their place")
SEAM_WIDTH_M = float(SEAM["summary"]["width_m_median"])
stage = report.start("SEAM FIGURE", regions=len(SEAM["regions"]), pairs=len(kept), width_m=round(SEAM_WIDTH_M, 4))
fig = plt.figure(figsize=(16, 9))
grid = fig.add_gridspec(2, 3, height_ratios=[1.3, 1.0])
ax_overlay = fig.add_subplot(grid[0, :])
canvas = Image.fromarray(PHOTO).copy()
draw = ImageDraw.Draw(canvas)
for region in report.track(stage, SEAM["regions"], total=len(SEAM["regions"])):
    y0, y1, x0, x1 = region["roi_px"]
    draw.rectangle([x0, y0, x1, y1], outline=(0, 120, 255), width=6)
    cy, cx = (y1 - y0 - 1) / 2.0, (x1 - x0 - 1) / 2.0
    for line in region["lines"]:
        theta = math.radians(line["theta_deg"])
        ends = [(x0 + cx + line["rho_px"] * math.cos(theta) - s * math.sin(theta), y0 + cy + line["rho_px"] * math.sin(theta) + s * math.cos(theta)) for s in (line["run_start"], line["run_end"])]
        draw.line(ends, fill=(118, 185, 0) if line["accepted"] else (230, 40, 40), width=5)
crop_x = max(r["roi_px"][3] for r in SEAM["regions"])
crop_y = max(r["roi_px"][1] for r in SEAM["regions"])
ax_overlay.imshow(np.asarray(canvas)[:crop_y, :crop_x])
ax_overlay.set_title("Detected strips: accepted rip-stops green, rejected lines red, regions blue")
ax_overlay.axis("off")
ax_amp = fig.add_subplot(grid[1, 0])
candidates = LINES[LINES["candidate"]]
ax_amp.hist(candidates["relative_amplitude"], bins=20, color=figures.ACCENT)
ax_amp.axvline(SEAM_KNOBS["min_relative_amplitude"], color=figures.SERIES_COLORS[2], linestyle="--", label=f"rule {SEAM_KNOBS['min_relative_amplitude']:g}")
ax_amp.set_xlabel("strip contrast relative to the region's strongest")
ax_amp.set_ylabel("candidate lines")
ax_amp.set_title("Rip-stops against fainter creases")
ax_amp.legend(fontsize=8)
ax_prof = fig.add_subplot(grid[1, 1])
for region in SEAM["regions"]:
    for line in region["lines"]:
        if line["accepted"]:
            values = np.array(line["profile"])
            ax_prof.plot(line["offsets_px"], (values - line["baseline"]) / line["amplitude"], alpha=0.6)
ax_prof.set_xlabel("offset across the strip (px)")
ax_prof.set_ylabel("normalised profile")
ax_prof.set_title("Accepted strip profiles, median along each run")
ax_prof.grid(alpha=0.3)
ax_width = fig.add_subplot(grid[1, 2])
ax_width.scatter(kept["metres_per_px"] * 1000, kept["width_m"] * 100, color=figures.ACCENT, s=40)
ax_width.axhline(SEAM_WIDTH_M * 100, color=figures.SERIES_COLORS[2], linestyle="--", label=f"median {SEAM_WIDTH_M * 100:.2f} cm")
ax_width.set_xlabel("local scale (mm per px)")
ax_width.set_ylabel("strip width (cm)")
ax_width.set_title("Width of each adjacent-strip pair")
ax_width.legend(fontsize=8)
ax_width.grid(alpha=0.3)
fig.tight_layout()
FIGURE_SEAM = figures.publish(fig, RUN.dir("figures") / "seam_width.png", subject="detected sunshield strips, the contrast rule, the accepted strip profiles and the width of each adjacent-strip pair", sidecar={"summary": SEAM["summary"], "pairs": kept.to_dict(orient="records"), "photo_sha256": PHOTO_SHA, "knobs": SEAM_KNOBS})
stage.done("MEASURED", figure=FIGURE_SEAM.name)
print(f"[SEAM width] width_m={SEAM_WIDTH_M:.4f} p25={SEAM['summary']['width_m_p25']:.4f} p75={SEAM['summary']['width_m_p75']:.4f} pairs_kept={len(kept)} resolution_limited={SEAM['summary']['resolution_limited_pairs']} narrowest_fwhm_px={LINES.loc[LINES['accepted'], 'fwhm_px'].min():.2f} metres_per_px_median={SEAM['summary']['metres_per_px_median']:.4f} figure={FIGURE_SEAM.name}")

# %% [markdown]
# ## 6. Family Map & V2 Layers
#
# ### 6.1 Family Map
#
# Every geometry prim of a family's class is grouped by the release material it is bound to. Each group gets its own copy of that material by internal reference, and each prim is rebound to its copy, so a family's detail reaches only its own class even where classes share a material. Every rebinding is read back through composition.

# %%
# group the family classes' prims by release material, author the copies and rebindings, and read them back
SAMPLER.set_phase("v2_layers")
stage = report.start("FAMILY MAP", families=len(SPEC["families"]), class_attr=CLASS_ATTR, copy_scope=COPY_SCOPE)
GROUPS = optics_v2.family_targets(RELEASE, SPEC, class_attr=CLASS_ATTR)
MAP_LAYER, COPIES = optics_v2.author_map_layer(RUN.dir("usd") / "family_map_v3.usda", GROUPS, SOURCE_SCOPE, COPY_SCOPE, documentation=f"measured optics v2 family map on JWST v3, run {RUN.run_id}; composes over {RELEASE}")
MAPPED_STAGE = optics_v2.compose_stage(RUN.dir("usd") / "jwst_v3_mapped.usda", RELEASE, [MAP_LAYER])
MAP_ROWS = pd.DataFrame(optics_v2.verify_map(MAPPED_STAGE, GROUPS, COPIES))
display(MAP_ROWS)
RUN.register(MAP_LAYER, role="usd")
RUN.register(MAPPED_STAGE, role="usd")
MAP_PATH = RUN.write_text(RUN.dir("reports") / "family_map.csv", MAP_ROWS.to_csv(index=False), role="table")
stage.done("MEASURED", groups=len(GROUPS), prims=int(MAP_ROWS["prims"].sum()), rebound=int(MAP_ROWS["rebound"].sum()), resolved=int(MAP_ROWS["resolved"].sum()), layer=MAP_LAYER.name, table=MAP_PATH.name)

# %% [markdown]
# ### 6.2 Surface Detail At Physical Scale
#
# Each copy measures the metres one texture unit spans on its own prims, then draws its family's detail at the specified physical scale. The membrane rip-stops take the width measured in section 5. Where the release binds a normal map on the source material, the seams compose onto it, read through composition; the blanket crinkle and stitch map replaces the release crinkle, as the specification records.

# %%
# build every copy's surface-detail textures on the device
MAPPED = Usd.Stage.Open(str(MAPPED_STAGE))
NORMAL_INPUT = {"OmniSurface": "inputs:geometry_normal_image", "OmniPBR": "inputs:normalmap_texture"}
SHADER_MODELS = {(family, m["material"]): m["shader_model"] for family, body in SPEC["families"].items() for m in body["maps_to"]}


def release_input(material: str, name: str):
    """One input of a release material's surface shader, read through composition."""
    attr = RELEASE_STAGE.GetPrimAtPath(f"{SOURCE_SCOPE}/{material}/MdlSurface").GetAttribute(name)
    return attr.Get() if attr and attr.HasAuthoredValue() else None


def copy_body(family: str, material: str) -> dict:
    """The family's specification as one copy's body: its copy path, shader model, measured width and release base normal."""
    body = {key: entry for key, entry in SPEC["families"][family].items() if key not in ("maps_to", "base_normal_map", "seam_width_m")}
    body.update(material=COPIES[(family, material)], shader_model=SHADER_MODELS[(family, material)])
    family_spec = SPEC["families"][family]
    if "seam_width_m" in family_spec:
        measured = optics_v2.value(family_spec, "seam_width_m") == "measured_in_run"
        body["seam_width_m"] = {"value": SEAM_WIDTH_M, "basis": "measured", "source": str(SEAM_PATH)} if measured else family_spec["seam_width_m"]
    if "base_normal_map" in family_spec and optics_v2.value(family_spec, "base_normal_map") == "release_bound":
        asset = release_input(material, NORMAL_INPUT[SHADER_MODELS[(family, material)]])
        if asset is not None:
            path = Path(asset.resolvedPath or asset.path)
            if not path.is_file():
                raise FileNotFoundError(f"{material} binds {asset} which does not resolve to a file")
            body["base_normal_map"] = {"value": str(path), "basis": "derived", "source": f"the normal map {material} binds in the release, read through composition"}
    return body


stage = report.start("SURFACE DETAIL", texture_px=TEXTURE_PX, copies=len(COPIES), device=DEVICE)
BUILDS, SCALE_ROWS = [], []
for index, (family, material) in enumerate(report.track(stage, sorted(COPIES), total=len(COPIES))):
    detail = SPEC["families"][family]["detail"]
    body = copy_body(family, material)
    name = f"{family}__{material}"
    if detail in ("rip_stop_grid", "panel_seams"):
        build = optics_v2.seam_family(MAPPED, name, body, RUN.dir("textures"), TEXTURE_PX, device=DEVICE)
        period = build.measurements["seam_period"]
    elif detail == "crinkle_and_stitch":
        roughness = float(release_input(material, "inputs:reflection_roughness_constant"))
        build = optics_v2.crinkle_family(MAPPED, name, body, RUN.dir("textures"), TEXTURE_PX, run.PROJECT_SEED + index, roughness, device=DEVICE)
        period = build.measurements["stitch_period"]
    elif detail == "protected_coating":
        build = optics_v2.colour_family(body, name, DESIGN_COLOUR, {"overcoat_nm": DESIGN_NM, "release_rgb": RELEASE_GOLD, "v2_rgb": DESIGN_COLOUR})
        period = {}
    else:
        raise ValueError(f"family {family} declares detail {detail!r}, which no builder carries")
    BUILDS.append(build)
    scale = build.measurements.get("uv_scale") or {}
    SCALE_ROWS.append({"copy": name, "detail": detail, "base_normal": Path(body["base_normal_map"]["value"]).name if "base_normal_map" in body else "", **{f"uv_{k}": v for k, v in scale.items() if k != "material"}, **{f"period_{k}": v for k, v in period.items()}, **({"width_px": build.measurements["width_px"]} if "width_px" in build.measurements else {})})
    for texture in build.textures:
        RUN.register(texture, role="texture")
SCALE_TABLE = pd.DataFrame(SCALE_ROWS)
display(SCALE_TABLE)
SCALE_PATH = RUN.write_text(RUN.dir("reports") / "uv_scale.csv", SCALE_TABLE.to_csv(index=False), role="table")
textures = [t for b in BUILDS for t in b.textures]
columns = min(5, len(textures))
fig, axes = plt.subplots(math.ceil(len(textures) / columns), columns, figsize=(3.2 * columns, 3.2 * math.ceil(len(textures) / columns)), squeeze=False)
for ax, texture in zip(axes.ravel(), textures, strict=False):
    image = np.asarray(plt.imread(texture))
    ax.imshow(image[: TEXTURE_PX // 2, : TEXTURE_PX // 2], cmap="gray" if image.ndim == 2 else None)
    ax.set_title(texture.stem, fontsize=7)
for ax in axes.ravel():
    ax.axis("off")
fig.tight_layout()
FIGURE_TEXTURES = figures.publish(fig, RUN.dir("figures") / "v2_textures.png", subject="upper-left quarter of every class-specific v2 surface-detail map on JWST v3", sidecar={"scale": SCALE_TABLE.to_dict(orient="records"), "textures": [str(t) for t in textures]})
stage.done("MEASURED", copies=len(BUILDS), textures=len(textures), scale_limited=",".join(r["copy"] for r in SCALE_ROWS if r.get("period_scale_limited")) or "none", figure=FIGURE_TEXTURES.name)

# %% [markdown]
# ### 6.3 V2 Layer & Composed Stage
#
# The detail layer holds only `over` opinions on the copies' shaders; the composed stage sublayers it and the family map over the untouched release. Every override and every rebinding is read back through composition before anything renders.

# %%
# author the v2 detail layer, compose it with the family map over the release and read everything back
OVERRIDES = [o for b in BUILDS for o in b.overrides]
V2_LAYER = optics_v2.author_layer(RUN.dir("usd") / "measured_optics_v2_on_v3.usda", OVERRIDES, documentation=f"measured optics v2 detail on the JWST v3 family copies, run {RUN.run_id}; composes over {MAP_LAYER.name} and {RELEASE}")
V2_STAGE = optics_v2.compose_stage(RUN.dir("usd") / "jwst_v3_v2.usda", RELEASE, [V2_LAYER, MAP_LAYER])
V2_VERIFY = pd.DataFrame(optics_v2.verify(V2_STAGE, OVERRIDES))
V2_MAP_VERIFY = pd.DataFrame(optics_v2.verify_map(V2_STAGE, GROUPS, COPIES))
display(V2_VERIFY)
RUN.register(V2_LAYER, role="usd")
RUN.register(V2_STAGE, role="usd")
print(f"[V2 STAGE] layer={V2_LAYER} stage={V2_STAGE} overrides={len(OVERRIDES)} resolved={int(V2_VERIFY['resolved'].sum())} map_groups_resolved={int(V2_MAP_VERIFY['resolved'].sum())}/{len(V2_MAP_VERIFY)} gold_release={tuple(round(v, 4) for v in RELEASE_GOLD)} gold_v2={tuple(round(v, 4) for v in DESIGN_COLOUR)}")

# %% [markdown]
# ### 6.4 Overcoat Sensitivity Layers
#
# One layer per sensitivity thickness, each colouring the release gold, which every gold-coated optic shares, from the primary gold table at that thickness and changing nothing else.

# %%
# author one overcoat sensitivity layer per arm thickness and compose each over the release
OVERCOAT_STAGES, rows = {}, []
stage = report.start("OVERCOAT LAYERS", arms=len(OVERCOAT_ARMS_NM), table=PRIMARY_COATING)
for thickness in report.track(stage, OVERCOAT_ARMS_NM, total=len(OVERCOAT_ARMS_NM)):
    arm = f"overcoat_{thickness:g}nm"
    overrides = optics_v2.colour_family({"material": f"{SOURCE_SCOPE}/gold_overcoated", "detail": "protected_coating"}, arm, colour_at(PRIMARY_COATING, thickness), {}).overrides
    layer = optics_v2.author_layer(RUN.dir("usd") / f"{arm}.usda", overrides, documentation=f"measured optics JWST v3 overcoat sensitivity arm {arm}, run {RUN.run_id}")
    OVERCOAT_STAGES[arm] = optics_v2.compose_stage(RUN.dir("usd") / f"jwst_v3_{arm}.usda", RELEASE, [layer])
    RUN.register(layer, role="usd")
    RUN.register(OVERCOAT_STAGES[arm], role="usd")
    rows.extend({"arm": arm, "thickness_nm": thickness, **row} for row in optics_v2.verify(OVERCOAT_STAGES[arm], overrides))
display(pd.DataFrame(rows))
stage.done("MEASURED", arms=len(OVERCOAT_STAGES), overrides=len(rows))

# %% [markdown]
# ## 7. Renders
#
# ### 7.1 Arms, Plan & Budget
#
# Every arm renders the same named views at the same exposure on the same device. The budget is asserted before the first capture; a shortfall blocks this section and never trims views, samples or resolution.

# %%
# declare every arm and assert the allocation carries the configured concurrency
SAMPLER.set_phase("render_plan")
SENSITIVITY_VIEWS = [v for v in VIEWS if v["variant"]["selection"] in SENSITIVITY_PRESETS]
ARMS = {
    "v3_reference": {"stage": RELEASE, "views": VIEWS, "spp": TOTAL_SPP},
    "v3_repeat": {"stage": RELEASE, "views": VIEWS, "spp": TOTAL_SPP},
    "v3_anchor": {"stage": RELEASE, "views": VIEWS, "spp": TOTAL_SPP * ANCHOR_FACTOR, "accumulate": True},
    "v2_on_v3": {"stage": V2_STAGE, "views": VIEWS, "spp": TOTAL_SPP},
    **{arm: {"stage": path, "views": SENSITIVITY_VIEWS, "spp": TOTAL_SPP} for arm, path in OVERCOAT_STAGES.items()},
}
NOISE_ARMS = ("v3_reference", "v3_repeat", "v3_anchor")
PLAN = pd.DataFrame([{"arm": arm, "views": len(spec["views"]), "spp": spec["spp"], "frame_equivalents": len(spec["views"]) * spec["spp"] / TOTAL_SPP, "presets": len({v["variant"]["selection"] for v in spec["views"]}), "stage": spec["stage"].name} for arm, spec in ARMS.items()])
display(PLAN)
RENDER_BLOCKER = ""
try:
    allocation.require(GRANTED, REQUIRED_MIB * CAPTURE_WORKERS, what=f"{CAPTURE_WORKERS} concurrent measured-optics captures at {WIDTH}x{HEIGHT}")
except allocation.AllocationError as exc:
    RENDER_BLOCKER = str(exc)
print(f"[PLAN] arms={len(ARMS)} launches={int(PLAN['presets'].sum())} frames={int(PLAN['views'].sum())} frame_equivalents={PLAN['frame_equivalents'].sum():.0f} workers={CAPTURE_WORKERS} required_mib={REQUIRED_MIB * CAPTURE_WORKERS} granted_mib={GRANTED.budget_mib} blocker={RENDER_BLOCKER or 'none'}")

# %% [markdown]
# ### 7.2 Shader Cache Lanes
#
# Each worker renders on its own Kit shader-cache lane, so two concurrent launches never write one cache. A cold lane is warmed first with one view, because a launch that compiles its shaders inside the run spends far longer in shader warm-up than a normal start, and a noise-arm launch that does so cannot set the floor.

# %%
# warm every cold cache lane with one view before the arms render
SAMPLER.set_phase("lane_warmup")


def lane_cold(lane: int) -> bool:
    """A lane is cold when its cache directory is absent or empty."""
    directory = container.OV_CACHE_ROOT / f"capture_suite_{CACHE_FAMILY}_lane{lane}"
    return not directory.exists() or not any(directory.iterdir())


WARM_PRESET = SENSITIVITY_PRESETS[0]
WARM_VIEW = next(v for v in VIEWS if v["name"] == CALIBRATION_VIEWS[WARM_PRESET])
COLD_LANES = [lane for lane in range(CAPTURE_WORKERS) if lane_cold(lane)]
stage = report.start("LANES", lanes=CAPTURE_WORKERS, cold=COLD_LANES, family=CACHE_FAMILY, view=WARM_VIEW["name"], cache_root=str(container.OV_CACHE_ROOT))


def warm(lane: int):
    """One one-view launch on one lane, never cached, so its shaders compile into the lane."""
    return renderstage.capture(name=f"optics_v3_warmup_lane{lane}", stage_path=RELEASE, views=[WARM_VIEW], out_dir=RUN.dir("renders") / "warmup" / f"lane{lane}", log_path=RUN.dir("logs") / f"warmup_lane{lane}.log",
                               width=WIDTH, height=HEIGHT, total_spp=TOTAL_SPP, knobs=K.values(), exposure_mode="fixed", exposure_time_s=float(WARM_VIEW["exposure_time_s"]), calibration_view=WARM_VIEW["name"],
                               annotators=ANNOTATORS, timeout_s=CAPTURE_TIMEOUT_S, cache=None, extra_flags=["--variant-prim", VARIANT_PRIM], cache_family=CACHE_FAMILY, cache_lane=lane)


WARM_ROWS = []
if COLD_LANES and not RENDER_BLOCKER:
    with ThreadPoolExecutor(max_workers=len(COLD_LANES), thread_name_prefix="warmup") as pool:
        for lane, result in zip(COLD_LANES, pool.map(warm, COLD_LANES), strict=True):
            if not result.ok:
                raise RuntimeError(f"warm-up of cache lane {lane} failed: {result.reason} log={result.log_path}")
            warmup_s = sum(float(n["total_s"]) for n in result.report.get("nvtx") or [] if n.get("range") == "shader_warmup")
            WARM_ROWS.append({"lane": lane, "elapsed_s": round(result.elapsed_s, 1), "shader_warmup_s": round(warmup_s, 1), "warm_after": not lane_cold(lane)})
            stage.step(lane=lane, elapsed_s=round(result.elapsed_s, 1), shader_warmup_s=round(warmup_s, 1), warm_after=not lane_cold(lane))
display(pd.DataFrame(WARM_ROWS) if WARM_ROWS else pd.DataFrame([{"cold_lanes": 0}]))
stage.done("MEASURED", warmed=len(WARM_ROWS), still_cold=[lane for lane in range(CAPTURE_WORKERS) if lane_cold(lane)])

# %% [markdown]
# ### 7.3 Capture
#
# One Kit launch per arm and lighting preset, with the exposure probe on the view each preset's published capture metered. The launches are ordered preset by preset with the arms interleaved inside each preset, so slow drift across the run cannot line up with one arm. The capture cache lives inside this attempt, so a resumed run reuses finished launches and reports them as cached.

# %%
# render every arm as an in-allocation container step, interleaved by preset
SAMPLER.set_phase("capture")
RESULTS = {}
CACHE = cache.Cache(WORKSPACE / "cache", enabled=CACHE_ENABLED)
if RENDER_BLOCKER:
    report.blocked("CAPTURE", "admission_failed", detail=RENDER_BLOCKER)
else:
    requests, owners = {}, {}
    presets = sorted({view["variant"]["selection"] for view in VIEWS})
    for preset in presets:
        for arm, spec in ARMS.items():
            views = [view for view in spec["views"] if view["variant"]["selection"] == preset]
            if not views:
                continue
            calibration = CALIBRATION_VIEWS[preset]
            if calibration not in {view["name"] for view in views}:
                raise RuntimeError(f"arm {arm} preset {preset} does not carry its calibration view {calibration}")
            owners[f"{arm}__{preset}"] = arm
            requests[f"{arm}__{preset}"] = {
                "name": f"optics_v3_{arm}_{preset}", "stage_path": spec["stage"], "views": views, "out_dir": RUN.dir("renders") / "launches" / f"{arm}__{preset}", "log_path": RUN.dir("logs") / f"capture_{arm}_{preset}.log",
                "width": WIDTH, "height": HEIGHT, "total_spp": spec["spp"], "knobs": K.values(), "exposure_mode": "fixed", "exposure_time_s": float(views[0]["exposure_time_s"]), "calibration_view": calibration,
                "annotators": ANNOTATORS, "timeout_s": CAPTURE_TIMEOUT_S, "cache": CACHE, "extra_flags": ["--variant-prim", VARIANT_PRIM, *(["--accumulate-total"] if spec.get("accumulate") else [])], "cache_family": CACHE_FAMILY,
            }
    print("[CAPTURE order] " + " ".join(requests), flush=True)
    LAUNCHES = renderstage.capture_many(requests, workers=CAPTURE_WORKERS)
    stage = report.start("GATHER", arms=len(ARMS), launches=len(LAUNCHES))
    for arm in report.track(stage, list(ARMS), total=len(ARMS)):
        # link every view file of the arm's launches into one root, so each later cell reads one directory per arm
        merged = RUN.dir("renders") / arm
        merged.mkdir(parents=True, exist_ok=True)
        launches = [LAUNCHES[key] for key, owner in owners.items() if owner == arm]
        for launch in launches:
            for artifact in launch.out_dir.iterdir():
                if artifact.name not in ("capture_report.json", "views.json", "kit_contract.json") and not (merged / artifact.name).exists():
                    (merged / artifact.name).symlink_to(artifact)
        failed = [launch for launch in launches if not launch.ok]
        RESULTS[arm] = SimpleNamespace(
            status="MEASURED" if not failed else "FAILED", ok=not failed, out_dir=merged, elapsed_s=sum(launch.elapsed_s for launch in launches),
            reason="; ".join(str(launch.reason) for launch in failed) or None, log_path=(failed[0] if failed else launches[0]).log_path,
            report={"views": sum(launch.report.get("views", 0) for launch in launches), "launches": len(launches), "captures": [c for launch in launches for c in launch.report.get("captures", [])], "memory_peak": {"peak_process_mib": max(float((launch.report.get("memory_peak") or {}).get("peak_process_mib", float("nan"))) for launch in launches)}},
        )
        print(f"[CAPTURE arm] arm={arm} launches={len(launches)} views={RESULTS[arm].report['views']} ok={RESULTS[arm].ok} elapsed_s={RESULTS[arm].elapsed_s:.1f}", flush=True)
    stage.done("MEASURED", arms=len(RESULTS), failed=",".join(arm for arm, res in RESULTS.items() if not res.ok) or "none")
CAPTURE_TABLE = pd.DataFrame([{"arm": arm, "status": res.status, "views": res.report.get("views", 0), "elapsed_s": round(res.elapsed_s, 1), "reason": res.reason or "", "log": str(res.log_path or "")} for arm, res in RESULTS.items()])
display(CAPTURE_TABLE)
FAILED_ARMS = [arm for arm, res in RESULTS.items() if not res.ok]
print(f"[CAPTURE] arms={len(RESULTS)} ok={sum(r.ok for r in RESULTS.values())} failed={FAILED_ARMS or 'none'}")
if RENDER_BLOCKER or FAILED_ARMS:
    raise RuntimeError(f"measured-optics captures did not complete: blocker={RENDER_BLOCKER or 'none'} failed={FAILED_ARMS}; see the capture logs above")

# %% [markdown]
# #### 7.3.1 Launch Starts & Anchor Accumulation
#
# Every launch's time in shader warm-up and cache status is read from its capture report; the noise arms must all have started normally to set the floor. The anchors render through `--accumulate-total`, so each view's sidecar reads back how many samples the renderer actually accumulated.

# %%
# read every launch's start and every anchor view's accumulated samples
LAUNCH_ROWS = []
stage = report.start("LAUNCH STARTS", launches=len(LAUNCHES), noise_arms=",".join(NOISE_ARMS), limit_s=GLARE_MAX_SHADER_WARMUP_S)
for key, launch in report.track(stage, list(LAUNCHES.items()), total=len(LAUNCHES)):
    warmup = [float(n["total_s"]) for n in launch.report.get("nvtx") or [] if n.get("range") == "shader_warmup"]
    LAUNCH_ROWS.append({"launch": key, "arm": owners[key], "status": launch.status, "elapsed_s": round(launch.elapsed_s, 1), "shader_warmup_s": round(sum(warmup), 1) if warmup else float("nan"), "peak_process_mib": float((launch.report.get("memory_peak") or {}).get("peak_process_mib", float("nan")))})
LAUNCH_TABLE = pd.DataFrame(LAUNCH_ROWS)
LAUNCH_PATH = RUN.write_text(RUN.dir("reports") / "launches.csv", LAUNCH_TABLE.to_csv(index=False), role="table")
display(LAUNCH_TABLE)
NOISE_LAUNCHES = LAUNCH_TABLE[LAUNCH_TABLE["arm"].isin(NOISE_ARMS)]
NOISE_VALID = bool(len(NOISE_LAUNCHES)) and bool(NOISE_LAUNCHES["shader_warmup_s"].notna().all()) and bool((NOISE_LAUNCHES["shader_warmup_s"] <= GLARE_MAX_SHADER_WARMUP_S).all())
ANCHOR_SPP = TOTAL_SPP * ANCHOR_FACTOR
ANCHOR_ACCUMULATION = pd.DataFrame([{"view": view["name"], **{key: json.loads((RESULTS["v3_anchor"].out_dir / f"{view['name']}.sidecar.json").read_text(encoding="utf-8")).get("accumulation", {}).get(key) for key in ("requested_spp", "per_iteration_spp", "total_spp_limit", "clamp_spp_limit", "effective_spp")}} for view in ARMS["v3_anchor"]["views"]])
ANCHOR_EFFECTIVE_SPP = int(ANCHOR_ACCUMULATION["effective_spp"].min()) if len(ANCHOR_ACCUMULATION) and ANCHOR_ACCUMULATION["effective_spp"].notna().all() else 0
ANCHOR_ACCUMULATION_PATH = RUN.write_text(RUN.dir("reports") / "anchor_accumulation.csv", ANCHOR_ACCUMULATION.to_csv(index=False), role="table")
stage.done("MEASURED", launches=len(LAUNCH_TABLE), noise_valid=NOISE_VALID, anchor_effective_spp_min=ANCHOR_EFFECTIVE_SPP)
print(f"[LAUNCHES] launches={len(LAUNCH_TABLE)} noise_valid={NOISE_VALID} noise_max_shader_warmup_s={NOISE_LAUNCHES['shader_warmup_s'].max():.1f} limit_s={GLARE_MAX_SHADER_WARMUP_S} peak_process_mib={LAUNCH_TABLE['peak_process_mib'].max():.1f} anchor_requested_spp={ANCHOR_SPP} anchor_effective_spp_min={ANCHOR_EFFECTIVE_SPP} table={LAUNCH_PATH.name}", flush=True)

# %% [markdown]
# ### 7.4 Buffers & Per-Class Statistics
#
# Every view of every arm must carry its sidecar and every requested buffer, rendered with the published camera. The per-class pixel counts and linear-light means are computed on the device from the rgb and semantic buffers.

# %%
# load every view, check its buffers and camera, and compute per-class statistics on the device
SAMPLER.set_phase("statistics")
REQUIRED_BUFFERS = set(ANNOTATORS.split(","))
stat_rows, completeness, camera_drift = [], [], []
LUMA = {}
weights = xp.asarray(REC709_LUMA)
stage = report.start("STATISTICS", arms=len(ARMS), device=DEVICE)
for arm, spec in report.track(stage, list(ARMS.items()), total=len(ARMS)):
    for view in spec["views"]:
        loaded = renders.load_view(RESULTS[arm].out_dir, view["name"])
        rendered = loaded["sidecar"]
        drift = {key: (rendered.get(key), view[key]) for key in ("focal_length_mm", "horizontal_aperture_mm") if not np.isclose(float(rendered.get(key, np.nan)), view[key])}
        drift.update({key: (rendered.get(key), view[key]) for key in ("position", "look_at") if not np.allclose(rendered.get(key), view[key])})
        if drift:
            camera_drift.append({"arm": arm, "view": view["name"], **{k: str(v) for k, v in drift.items()}})
        present = set(loaded["arrays"])
        completeness.append({"arm": arm, "view": view["name"], "buffers": len(present), "missing": ",".join(sorted(REQUIRED_BUFFERS - present))})
        labels = ((loaded["labels"] or {}).get("annotators") or {}).get("semantic_segmentation") or {}
        linear_valid = int(loaded["sidecar"]["exposure"]["tonemap_op"]) == 1
        preset, name = view["name"].split("__", 1)
        rgb_device = xp.asarray(loaded["arrays"]["rgb"])
        for row in glare.class_means(rgb_device, xp.asarray(loaded["arrays"]["semantic_segmentation"]), labels.get("idToLabels", {}), linear_valid=linear_valid, xp=xp):
            stat_rows.append({"arm": arm, "render": f"{preset}/{name}", **row})
        LUMA[(arm, view["name"])] = (rgb_device[..., :3].astype(xp.float32) / 255.0) @ weights
if camera_drift:
    display(pd.DataFrame(camera_drift))
    raise RuntimeError(f"{len(camera_drift)} rendered views do not carry the published camera; the comparison would mix fields of view")
STATS = pd.DataFrame(stat_rows)
COMPLETENESS = pd.DataFrame(completeness)
display(COMPLETENESS.groupby("arm", as_index=False).agg(views=("view", "count"), incomplete=("missing", lambda s: int((s != "").sum()))))
STATS_PATH = RUN.write_text(RUN.dir("reports") / "class_statistics.csv", STATS.to_csv(index=False), role="table")
stage.done("MEASURED", rows=len(STATS), views=len(COMPLETENESS), incomplete=int((COMPLETENESS["missing"] != "").sum()), camera="published pose and lens", table=STATS_PATH.name)


def arm_stats(arm: str, presets: list[str] | None = None) -> list[dict]:
    """The per-class rows of one arm in the shape the glare estimator reads, optionally restricted to some presets."""
    rows = STATS[STATS["arm"] == arm][["render", "class", "pixels", "mean_linear", "mean_display"]].to_dict(orient="records")
    return [r for r in rows if presets is None or r["render"].split("/")[0] in presets]

# %% [markdown]
# ## 8. Noise Floor & Tolerance
#
# ### 8.1 Glare Strata For The Noise Arms
#
# The repeat and the anchor are each paired render by render against the v3 reference under the stratified estimator. Their stratum medians are the render noise of the instrument; nothing from the v2 or overcoat arms has been compared yet.

# %%
# stratified paired statistics of the repeat and the anchor against the reference
SAMPLER.set_phase("noise_floor")


def strata_table(result: dict, label: str) -> pd.DataFrame:
    """The strata of one estimator result as rows labelled with the comparison."""
    return pd.DataFrame([{"comparison": label, **s} for s in result["strata"]])


GLARE_KW = {"unlit_floor": UNLIT_FLOOR, "min_group_pixels": GLARE_MIN_GROUP_PIXELS, "min_pairs_per_stratum": GLARE_MIN_PAIRS}
NOISE_REPEAT = glare.stratified_ratio_check(arm_stats("v3_repeat"), JWST_GROUPS, arm_stats("v3_reference"), tolerance_stops=GATE_TOL_STOPS, **GLARE_KW)
NOISE_ANCHOR = glare.stratified_ratio_check(arm_stats("v3_anchor"), JWST_GROUPS, arm_stats("v3_reference"), tolerance_stops=GATE_TOL_STOPS, **GLARE_KW)
NOISE_TABLE = pd.concat([strata_table(NOISE_REPEAT, "repeat_vs_reference"), strata_table(NOISE_ANCHOR, "anchor_vs_reference")], ignore_index=True)
display(NOISE_TABLE[["comparison", "stratum", "renders", "pairs", "measurable", "median_log2_diff", "reason"]])
REPEAT_IDENTICAL = all(p["log2_diff"] == 0.0 for p in NOISE_REPEAT["pairs"] if p["paired"])
print(f"[NOISE] repeat_pairs={sum(p['paired'] for p in NOISE_REPEAT['pairs'])} repeat_identical={REPEAT_IDENTICAL} anchor_pairs={sum(p['paired'] for p in NOISE_ANCHOR['pairs'])} strata_measurable={NOISE_ANCHOR['strata_measurable']} launches_valid={NOISE_VALID}")

# %% [markdown]
# ### 8.2 Floor & Derived Tolerance
#
# Per measurable stratum and noise comparison, the floor is the larger of the absolute stratum median and the bootstrap standard error of that median over views; the stratum floor is the larger over the repeat and the anchor, and the tolerance is the declared multiple of the largest stratum floor. The record says whether every noise-arm launch started normally, and it is written now, before any v2 or overcoat comparison is read against it.

# %%
# derive the floor per stratum and the tolerance, and write the tolerance record before any comparison uses it
FLOORS, FLOOR_PARTS = {}, {}
stage = report.start("FLOOR", strata=NOISE_TABLE["stratum"].nunique(), multiplier=GLARE_TOL_MULTIPLIER, draws=GLARE_TOL_BOOTSTRAP_DRAWS, seed=run.PROJECT_SEED)
NOISE_FLOORS = {name: glare.stratum_floors(result, draws=GLARE_TOL_BOOTSTRAP_DRAWS, seed=run.PROJECT_SEED, xp=xp) for name, result in (("repeat", NOISE_REPEAT), ("anchor", NOISE_ANCHOR))}
for stratum in report.track(stage, sorted(set(NOISE_TABLE["stratum"])), total=NOISE_TABLE["stratum"].nunique()):
    # a stratum carries a floor only where both noise comparisons measure it
    if all(stratum in NOISE_FLOORS[name] for name in NOISE_FLOORS):
        FLOOR_PARTS[stratum] = {name: NOISE_FLOORS[name][stratum] for name in NOISE_FLOORS}
        FLOORS[stratum] = max(part["floor"] for part in FLOOR_PARTS[stratum].values())
display(pd.DataFrame([{"stratum": stratum, "comparison": name, **part} for stratum, parts in FLOOR_PARTS.items() for name, part in parts.items()]))
TOLERANCE = glare.tolerance_from_floors(FLOORS, GLARE_TOL_MULTIPLIER)
TOLERANCE_RECORD = {
    "schema": "glare_tolerance_v1",
    "run_id": RUN.run_id,
    "attempt": ATTEMPT["attempt_id"],
    "release": str(RELEASE),
    "release_sha256": run.sha256_file(RELEASE),
    "estimator": "stratified_paired_log2",
    "rule": "GLARE_TOL_NOISE_MULTIPLIER times the largest per-stratum floor; per noise comparison the floor is max(|stratum median|, bootstrap standard error of the stratum median over views), and the stratum floor is the larger over the repeat and the anchor against the v3 reference (protocol measured_optics_jwst_v3_v1 section 5)",
    "floors_stops": FLOORS,
    "floor_parts": FLOOR_PARTS,
    "bootstrap_draws": GLARE_TOL_BOOTSTRAP_DRAWS,
    "bootstrap_seed": run.PROJECT_SEED,
    "multiplier": GLARE_TOL_MULTIPLIER,
    "tolerance_stops": TOLERANCE["tolerance_stops"],
    "worst_stratum": TOLERANCE["worst_stratum"],
    "repeat_identical": REPEAT_IDENTICAL,
    "noise_launches_valid": NOISE_VALID,
    "noise_launch_max_shader_warmup_s": float(NOISE_LAUNCHES["shader_warmup_s"].max()),
    "max_shader_warmup_s": GLARE_MAX_SHADER_WARMUP_S,
    "unlit_floor_linear": UNLIT_FLOOR,
    "min_pairs_per_stratum": GLARE_MIN_PAIRS,
    "spp": TOTAL_SPP,
    "anchor_spp": ANCHOR_SPP,
    "gate_tolerance_stops": GATE_TOL_STOPS,
    "written_utc": run.utc_stamp(),
    "run_mode": RUN_MODE,
}
TOLERANCE_PATH = RUN.write_json(RUN.dir("reports") / "glare_tolerance.json", TOLERANCE_RECORD, role="report")
NOISE_PATH = RUN.write_json(RUN.dir("reports") / "glare_noise_floor.json", {"repeat": NOISE_REPEAT, "anchor": NOISE_ANCHOR}, role="report")
display(pd.DataFrame([{"stratum": k, "floor_stops": v} for k, v in FLOORS.items()]))
stage.done("MEASURED", strata_with_floor=len(FLOORS), tolerance_stops=round(TOLERANCE["tolerance_stops"], 6), worst=TOLERANCE["worst_stratum"], launches_valid=NOISE_VALID, gate_tol_stops=GATE_TOL_STOPS, record=TOLERANCE_PATH.name)

# %% [markdown]
# ### 8.3 Strata Figure
#
# Per-render gold-to-aluminium ratios of the reference by preset, and the paired differences of the noise arms, against the derived tolerance.

# %%
# plot the per-render ratio spread and the paired noise differences against the tolerance
stage = report.start("STRATA FIGURE", tolerance_stops=round(TOLERANCE["tolerance_stops"], 6))
fig, axes = plt.subplots(1, 2, figsize=(14, 4.6))
reference_means = glare.lit_group_means(arm_stats("v3_reference"), JWST_GROUPS, unlit_floor=UNLIT_FLOOR, min_group_pixels=GLARE_MIN_GROUP_PIXELS)
strata = sorted({v["stratum"] for v in reference_means.values()})
for index, stratum in enumerate(strata):
    lit_ratios = [v["ratio"] for v in reference_means.values() if v["stratum"] == stratum and v["lit"]]
    axes[0].scatter(np.full(len(lit_ratios), index), np.log2(lit_ratios) if lit_ratios else [], s=40, color=figures.ACCENT)
axes[0].set_xticks(range(len(strata)))
axes[0].set_xticklabels(strata, rotation=15)
axes[0].set_ylabel("log2 gold / aluminium, per lit render")
axes[0].set_title("Between-view spread the pairing cancels")
for label, result in (("repeat", NOISE_REPEAT), ("anchor", NOISE_ANCHOR)):
    pairs = [p for p in result["pairs"] if p["paired"]]
    axes[1].scatter([p["stratum"] for p in pairs], [p["log2_diff"] for p in pairs], s=25, label=label, alpha=0.8)
axes[1].axhspan(-TOLERANCE["tolerance_stops"], TOLERANCE["tolerance_stops"], alpha=0.15, color=figures.ACCENT, label=f"derived tolerance {TOLERANCE['tolerance_stops']:.2e}")
axes[1].set_ylabel("paired log2 difference, candidate over reference")
axes[1].set_title("Noise arms paired by render")
axes[1].legend(fontsize=8)
axes[1].grid(alpha=0.3)
fig.tight_layout()
FIGURE_STRATA = figures.publish(fig, RUN.dir("figures") / "glare_strata.png", subject="per-render glare ratios by preset on JWST v3 and the paired differences of the noise arms against the derived tolerance", sidecar={"tolerance": TOLERANCE_RECORD})
stage.done("MEASURED", figure=FIGURE_STRATA.name)

# %% [markdown]
# ## 9. V2 Comparison
#
# ### 9.1 Label Coverage
#
# A v2 or overcoat render must label the pixels its v3 reference labels, class by class, or the comparison measures a label change rather than an optical one. A coverage change counts only when its share of the class could move the class mean by a detectable fraction of the measured glare floor.

# %%
# compare per-class pixel coverage between every material arm and the reference
SAMPLER.set_phase("v2_comparison")
MATERIAL_ARMS = ["v2_on_v3", *OVERCOAT_STAGES]


def coverage_delta(arm: str, reference: str) -> pd.DataFrame:
    """Per render and class, the pixel count difference of an arm against its reference."""
    a = STATS[STATS["arm"] == arm].set_index(["render", "class"])["pixels"]
    b = STATS[STATS["arm"] == reference].set_index(["render", "class"])["pixels"]
    joined = pd.concat([a.rename("arm_pixels"), b.rename("reference_pixels")], axis=1, join="inner").fillna(0).astype(int)
    joined["delta"] = joined["arm_pixels"] - joined["reference_pixels"]
    return joined.reset_index().assign(arm=arm)


COVERAGE = pd.concat([coverage_delta(arm, "v3_reference") for arm in MATERIAL_ARMS], ignore_index=True)
COVERAGE["share"] = COVERAGE["delta"].abs() / COVERAGE["reference_pixels"].clip(lower=1)
# a flipped pixel share below the relative glare floor over the detection ratio cannot reach a detectable class-mean change
COVERAGE_BOUND = (2.0 ** max(FLOORS.values()) - 1.0) / DETECT_RATIO
COVERAGE_OVER = COVERAGE[COVERAGE["share"] > COVERAGE_BOUND]
display(COVERAGE[COVERAGE["delta"] != 0].head(20) if (COVERAGE["delta"] != 0).any() else pd.DataFrame([{"changed_rows": 0}]))
print(f"[COVERAGE] rows={len(COVERAGE)} changed_rows={int((COVERAGE['delta'] != 0).sum())} max_share={COVERAGE['share'].max():.3g} bound={COVERAGE_BOUND:.3g} rows_over_bound={len(COVERAGE_OVER)}")

# %% [markdown]
# ### 9.2 Per-Class Luminance Change Against The Floor
#
# The relative change of each class's mean linear luminance in every material arm against the reference. The floor of each render and class is the larger change the repeat and the anchor show there, and a change counts as detected at the detection ratio over that floor.

# %%
# per-class relative change of every material arm against the floor the noise arms set
def class_change(arm: str) -> pd.DataFrame:
    """Relative change of each render-class mean against the reference, with the noise floor and the detection verdict."""
    def means(name: str) -> pd.Series:
        return STATS[STATS["arm"] == name].set_index(["render", "class"])["mean_linear"].astype(float)
    joined = pd.concat([means(arm).rename("arm"), means("v3_reference").rename("reference"), means("v3_repeat").rename("repeat"), means("v3_anchor").rename("anchor")], axis=1, join="inner")
    joined = joined[joined["reference"] > UNLIT_FLOOR]
    joined["change"] = joined["arm"] / joined["reference"] - 1.0
    joined["floor"] = np.maximum((joined["repeat"] / joined["reference"] - 1.0).abs(), (joined["anchor"] / joined["reference"] - 1.0).abs())
    joined["detected"] = np.where(joined["floor"] > 0.0, joined["change"].abs() >= DETECT_RATIO * joined["floor"], joined["change"].abs() > 0.0)
    joined["floor_zero"] = joined["floor"] <= 0.0
    return joined.reset_index().assign(arm_name=arm)


CHANGES = pd.concat([class_change(arm) for arm in MATERIAL_ARMS], ignore_index=True)
CHANGE_SUMMARY = CHANGES.groupby(["arm_name", "class"], as_index=False).agg(renders=("render", "count"), median_change=("change", "median"), median_floor=("floor", "median"), detected=("detected", "sum"), floor_zero=("floor_zero", "sum"))
display(CHANGE_SUMMARY[CHANGE_SUMMARY["arm_name"] == "v2_on_v3"])
display(CHANGE_SUMMARY[(CHANGE_SUMMARY["arm_name"] != "v2_on_v3") & (CHANGE_SUMMARY["detected"] > 0)])
CHANGES_PATH = RUN.write_text(RUN.dir("reports") / "class_differences.csv", CHANGES.to_csv(index=False), role="table")
print(f"[CLASS CHANGE] rows={len(CHANGES)} detected={int(CHANGES['detected'].sum())} " + " ".join(f"{arm}:{int(CHANGES.loc[CHANGES['arm_name'] == arm, 'detected'].sum())}" for arm in MATERIAL_ARMS) + f" detect_ratio={DETECT_RATIO} table={CHANGES_PATH.name}")

# %% [markdown]
# ### 9.3 Per-View Image Difference On The Device
#
# Mean absolute luma difference and structural similarity of every arm against the reference, computed on the granted device and checked once against the host implementation in `src/dtlib/imagecompare.py`. The per-view floor is the repeat difference unless the repeat is identical, then the anchor residual.

# %%
# device image metrics with a host cross-check and the per-view detection verdict
def device_ssim(a: object, b: object, sigma: float = 1.5, truncate: float = 3.5, k1: float = 0.01, k2: float = 0.03) -> float:
    """Structural similarity on luma with the same Gaussian window as the host implementation."""
    filt = lambda x: cp_ndimage.gaussian_filter(x, sigma=sigma, truncate=truncate, mode="reflect")  # noqa: E731
    c1, c2 = k1**2, k2**2
    mu_a, mu_b = filt(a), filt(b)
    var_a, var_b, cov = filt(a * a) - mu_a * mu_a, filt(b * b) - mu_b * mu_b, filt(a * b) - mu_a * mu_b
    return float((((2 * mu_a * mu_b + c1) * (2 * cov + c2)) / ((mu_a * mu_a + mu_b * mu_b + c1) * (var_a + var_b + c2))).mean())


def view_metrics(arm: str) -> list[dict]:
    """Device MAD and SSIM of every shared view of an arm against the reference."""
    return [{"arm": arm, "view": view, "mad": float(xp.abs(luma - LUMA[("v3_reference", view)]).mean()), "ssim": device_ssim(luma, LUMA[("v3_reference", view)])} for (name, view), luma in LUMA.items() if name == arm and ("v3_reference", view) in LUMA]


first_view = ARMS["v3_reference"]["views"][0]["name"]
host_a, host_b = (np.asarray(renders.load_view(RESULTS[a].out_dir, first_view)["arrays"]["rgb"]) for a in ("v2_on_v3", "v3_reference"))
CROSS_CHECK = {"view": first_view, "device_mad": view_metrics("v2_on_v3")[0]["mad"], "host_mad": imagecompare.mad(host_a, host_b), "device_ssim": device_ssim(LUMA[("v2_on_v3", first_view)], LUMA[("v3_reference", first_view)]), "host_ssim": imagecompare.ssim(host_a, host_b)}
VIEW_ROWS = []
stage = report.start("VIEW METRICS", arms=len(ARMS) - 1, device=DEVICE)
for arm in report.track(stage, [a for a in ARMS if a != "v3_reference"], total=len(ARMS) - 1):
    VIEW_ROWS.extend(view_metrics(arm))
VIEWS_METRICS = pd.DataFrame(VIEW_ROWS)
repeat_mad = VIEWS_METRICS[VIEWS_METRICS["arm"] == "v3_repeat"].set_index("view")["mad"]
anchor_mad = VIEWS_METRICS[VIEWS_METRICS["arm"] == "v3_anchor"].set_index("view")["mad"]
VIEWS_METRICS = VIEWS_METRICS.merge(repeat_mad.where(repeat_mad > 0.0, anchor_mad).rename("floor").reset_index(), on="view", how="left", validate="many_to_one")
VIEWS_METRICS["ratio"] = VIEWS_METRICS["mad"] / VIEWS_METRICS["floor"]
VIEWS_METRICS["detected"] = VIEWS_METRICS["ratio"] >= DETECT_RATIO
display(VIEWS_METRICS.groupby("arm", as_index=False).agg(views=("view", "count"), median_mad=("mad", "median"), median_ssim=("ssim", "median"), median_ratio=("ratio", "median"), detected=("detected", "sum")))
VIEWS_PATH = RUN.write_text(RUN.dir("reports") / "view_differences.csv", VIEWS_METRICS.to_csv(index=False), role="table")
stage.done("MEASURED", rows=len(VIEWS_METRICS), detected=int(VIEWS_METRICS["detected"].sum()), cross_check={k: (round(v, 8) if isinstance(v, float) else v) for k, v in CROSS_CHECK.items()}, table=VIEWS_PATH.name)

# %% [markdown]
# ### 9.4 Reference, V2 & Difference Montage
#
# Three views per row: the v3 reference, the v2 render and their absolute luma difference, for the views the v2 families changed most.

# %%
# montage of the views the v2 families changed most
top = VIEWS_METRICS[VIEWS_METRICS["arm"] == "v2_on_v3"].sort_values("mad", ascending=False).head(3)["view"].tolist()
stage = report.start("MONTAGE", views=len(top))
fig, axes = plt.subplots(len(top), 3, figsize=(15, 3.1 * len(top)), squeeze=False)
for row, view in report.track(stage, list(enumerate(top)), total=len(top)):
    v3 = renders.load_view(RESULTS["v3_reference"].out_dir, view)["arrays"]["rgb"][..., :3]
    v2 = renders.load_view(RESULTS["v2_on_v3"].out_dir, view)["arrays"]["rgb"][..., :3]
    diff = np.abs(imagecompare.luma(v2) - imagecompare.luma(v3))
    for col, (image, title) in enumerate(((v3, f"v3 {view}"), (v2, "v2 on v3"), (diff, f"|luma diff| max {diff.max():.3f}"))):
        axes[row][col].imshow(image, cmap="magma" if col == 2 else None)
        axes[row][col].set_title(title, fontsize=8)
        axes[row][col].axis("off")
fig.tight_layout()
FIGURE_MONTAGE = figures.publish(fig, RUN.dir("figures") / "v2_montage.png", subject="v3 reference, v2 on v3 and absolute luma difference for the three views the v2 families changed most", sidecar={"views": top, "metrics": VIEWS_METRICS[VIEWS_METRICS["view"].isin(top)].to_dict(orient="records")})
stage.done("MEASURED", figure=FIGURE_MONTAGE.name, views=top)

# %% [markdown]
# ### 9.5 Glare Under V2 & The Overcoat Arms
#
# The v2 arm paired against the reference on every preset, and each overcoat arm on the presets that light the mirror, under the derived tolerance and beside the release gate's current tolerance. A layer that moves the glare ratio beyond the tolerance would need a new certified baseline if it were included.

# %%
# glare of every material arm against the reference under the derived and the gate tolerance
GLARE_ROWS, GLARE_RESULTS = [], {}
stage = report.start("GLARE ARMS", arms=len(MATERIAL_ARMS), tolerance_stops=round(TOLERANCE["tolerance_stops"], 6), gate_stops=GATE_TOL_STOPS)
for arm in report.track(stage, MATERIAL_ARMS, total=len(MATERIAL_ARMS)):
    presets = None if arm == "v2_on_v3" else SENSITIVITY_PRESETS
    result = glare.stratified_ratio_check(arm_stats(arm, presets), JWST_GROUPS, arm_stats("v3_reference", presets), tolerance_stops=TOLERANCE["tolerance_stops"], **GLARE_KW)
    GLARE_RESULTS[arm] = result
    for s in result["strata"]:
        GLARE_ROWS.append({"arm": arm, **{k: s.get(k) for k in ("stratum", "pairs", "measurable", "median_log2_diff", "within_tol")}, "within_gate": (abs(s["median_log2_diff"]) <= GATE_TOL_STOPS) if s.get("measurable") else None})
GLARE_TABLE = pd.DataFrame(GLARE_ROWS)
display(GLARE_TABLE)
GLARE_PATH = RUN.write_json(RUN.dir("reports") / "glare_material_arms.json", {arm: dict(result) for arm, result in GLARE_RESULTS.items()} | {"tolerance_stops": TOLERANCE["tolerance_stops"], "gate_tolerance_stops": GATE_TOL_STOPS}, role="report")
V2_GLARE = GLARE_RESULTS["v2_on_v3"]
stage.done("MEASURED", arms=len(GLARE_RESULTS), record=GLARE_PATH.name)
print("[GLARE] " + " ".join(f"{arm}:worst={r['worst_stratum']}:{r['log2_error']}:within={r['within_tol']}" for arm, r in GLARE_RESULTS.items()) + f" tolerance={TOLERANCE['tolerance_stops']:.4g} gate={GATE_TOL_STOPS:.4g} record={GLARE_PATH.name}")

# %% [markdown]
# ## 10. Cost
#
# ### 10.1 Seconds Per Frame & Peak Memory By Arm
#
# Read from each arm's capture reports, so the v2 cost is measured on the same device and view set as the reference.

# %%
# render cost per arm from the capture reports
SAMPLER.set_phase("cost")
COST = pd.DataFrame([{
    "arm": arm,
    "views": len(res.report.get("captures", [])),
    "spp": ARMS[arm]["spp"],
    "s_per_frame_median": float(np.median([c["timing"]["view_total_s"] for c in res.report["captures"]])),
    "peak_process_mib": float(res.report["memory_peak"]["peak_process_mib"]),
    "capture_elapsed_s": round(res.elapsed_s, 1),
} for arm, res in RESULTS.items()])
COST["cost_vs_reference"] = COST["s_per_frame_median"] / float(COST.loc[COST["arm"] == "v3_reference", "s_per_frame_median"].iloc[0])
display(COST)
COST_PATH = RUN.write_text(RUN.dir("reports") / "cost.csv", COST.to_csv(index=False), role="table")
fig, ax = plt.subplots(figsize=(11, 3.8))
ax.barh(COST["arm"], COST["s_per_frame_median"], color=figures.ACCENT)
ax.set_xlabel("seconds per delivered frame, median")
ax.set_title("Render cost by arm on the granted device")
ax.grid(alpha=0.3, axis="x")
fig.tight_layout()
FIGURE_COST = figures.publish(fig, RUN.dir("figures") / "cost.png", subject="median seconds per delivered frame for every arm on JWST v3", sidecar={"cost": COST.to_dict(orient="records")})
print(f"[COST] v2_vs_reference={float(COST.loc[COST['arm'] == 'v2_on_v3', 'cost_vs_reference'].iloc[0]):.3f} repeat_vs_reference={float(COST.loc[COST['arm'] == 'v3_repeat', 'cost_vs_reference'].iloc[0]):.3f} table={COST_PATH.name} figure={FIGURE_COST.name}")

# %% [markdown]
# ## 11. Acceptance & Close-Out
#
# ### 11.1 Inclusion Record
#
# The run proposes; the delivery owner decides. The record states what the v2 families changed over the floor on v3, what they cost, which parameters were measured in this run and which remain assumptions, and whether they would move the certified glare baseline.

# %%
# write the proposed inclusion record from the measured facts
V2_CLASS = CHANGE_SUMMARY[CHANGE_SUMMARY["arm_name"] == "v2_on_v3"]
INCLUSION = {
    "schema": "measured_optics_inclusion_v1",
    "run_id": RUN.run_id,
    "attempt": ATTEMPT["attempt_id"],
    "release": str(RELEASE),
    "decision": "pending_owner",
    "decision_rule": "the benchmark material changes only by the delivery owner's recorded decision (G1-11S card)",
    "layers": {"family_map": str(MAP_LAYER), "detail": str(V2_LAYER)},
    "family_map": MAP_ROWS[["family", "release_material", "prims", "rebound", "resolved"]].to_dict(orient="records"),
    "classes_changed_over_floor": V2_CLASS[V2_CLASS["detected"] > 0][["class", "detected", "renders", "median_change"]].to_dict(orient="records"),
    "coverage_rows_over_bound": len(COVERAGE_OVER),
    "glare_v2_within_derived_tolerance": V2_GLARE["within_tol"],
    "glare_v2_worst_log2": V2_GLARE["log2_error"],
    "glare_v2_within_gate": bool(GLARE_TABLE[(GLARE_TABLE["arm"] == "v2_on_v3") & GLARE_TABLE["measurable"].astype(bool)]["within_gate"].all()),
    "overcoat_arms": {arm: {"worst_log2": GLARE_RESULTS[arm]["log2_error"], "within_tol": GLARE_RESULTS[arm]["within_tol"], "classes_detected": int(CHANGES.loc[CHANGES["arm_name"] == arm, "detected"].sum())} for arm in OVERCOAT_STAGES},
    "overcoat_fit": {"design_nm": DESIGN_NM, "primary": json.loads(PRIMARY_FIT.to_json()), "release_colour_residual": RELEASE_RESIDUAL},
    "seam_width_m": SEAM_WIDTH_M,
    "seam_width_upper_bound": True,
    "seam_pairs": len(kept),
    "cost_v2_vs_reference": float(COST.loc[COST["arm"] == "v2_on_v3", "cost_vs_reference"].iloc[0]),
    "scale_limited_copies": [r["copy"] for r in SCALE_ROWS if r.get("period_scale_limited")],
    "design_assumptions": PARAMETERS[PARAMETERS["basis"] == "design_assumption"][["family", "parameter", "value"]].to_dict(orient="records"),
    "half_space": HALF_SPACE.to_dict(orient="records"),
}
INCLUSION_PATH = RUN.write_json(RUN.dir("reports") / "inclusion_record.json", INCLUSION, role="report")
display(pd.DataFrame([{k: v for k, v in INCLUSION.items() if not isinstance(v, list | dict)}]).T.rename(columns={0: "value"}))
print(f"[INCLUSION] decision={INCLUSION['decision']} classes_over_floor={len(INCLUSION['classes_changed_over_floor'])} glare_within={V2_GLARE['within_tol']} glare_worst={V2_GLARE['log2_error']} seam_width_m={SEAM_WIDTH_M:.4f} cost={INCLUSION['cost_v2_vs_reference']:.3f} record={INCLUSION_PATH}")

# %% [markdown]
# ### 11.2 Acceptance Sheet
#
# The protocol's acceptance criteria, each decided by a measurement above.

# %%
# record every acceptance criterion against its measurement
TOLERANCE_WRITTEN_BEFORE = TOLERANCE_PATH.stat().st_mtime <= GLARE_PATH.stat().st_mtime
FIT_COMPLETE = len(FIT) == len(GOLD_TABLES) * len(OTE_WINDOWS_UM) * 2 and not bool(PRIMARY_FIT["at_grid_edge"])
ACCEPT.record("MJ-01", "Every render of every arm carries its sidecar and every requested buffer, rendered with the published camera", passed=bool(len(COMPLETENESS)) and bool((COMPLETENESS["missing"] == "").all()), measured=f"views={len(COMPLETENESS)} incomplete={int((COMPLETENESS['missing'] != '').sum())}", evidence=str(STATS_PATH))
ACCEPT.record("MJ-02", "Every family prim resolves to its class copy, every override resolves through composition, and no material-arm coverage change can move a class mean by a detectable fraction of the floor", passed=bool(V2_MAP_VERIFY["resolved"].all()) and bool(V2_VERIFY["resolved"].all()) and len(COVERAGE_OVER) == 0, measured=f"map_groups={int(V2_MAP_VERIFY['resolved'].sum())}/{len(V2_MAP_VERIFY)} prims={int(V2_MAP_VERIFY['rebound'].sum())} overrides={int(V2_VERIFY['resolved'].sum())}/{len(V2_VERIFY)} coverage_rows_over_bound={len(COVERAGE_OVER)} bound={COVERAGE_BOUND:.3g}", evidence=str(MAP_PATH))
ACCEPT.record("MJ-03", "Every noise-arm launch started normally and the floor and tolerance were recorded before any material comparison read them", passed=NOISE_VALID and bool(FLOORS) and TOLERANCE_WRITTEN_BEFORE, measured=f"noise_max_shader_warmup_s={NOISE_LAUNCHES['shader_warmup_s'].max():.1f} limit={GLARE_MAX_SHADER_WARMUP_S} floors={ {k: round(v, 6) for k, v in FLOORS.items()} } tolerance={TOLERANCE['tolerance_stops']:.5g} written_before={TOLERANCE_WRITTEN_BEFORE}", evidence=str(TOLERANCE_PATH))
ACCEPT.record("MJ-04", "The design-thickness colour from the primary measured gold table reproduces the gold the v3 release authored", passed=RELEASE_RESIDUAL <= COLOUR_RESIDUAL_MAX, measured=f"residual={RELEASE_RESIDUAL:.2e} limit={COLOUR_RESIDUAL_MAX:g} design_nm={DESIGN_NM:g}", evidence=str(COATINGS_PATH))
ACCEPT.record("MJ-05", "Every reported detected difference reaches the detection ratio over its measured floor", passed=bool((CHANGES.loc[CHANGES["detected"] & ~CHANGES["floor_zero"], "change"].abs() >= DETECT_RATIO * CHANGES.loc[CHANGES["detected"] & ~CHANGES["floor_zero"], "floor"]).all()), measured=f"detected_class_rows={int(CHANGES['detected'].sum())} floor_zero_rows={int(CHANGES['floor_zero'].sum())} detect_ratio={DETECT_RATIO}", evidence=str(CHANGES_PATH))
ACCEPT.record("MJ-06", "The rip-stop width rests on at least the declared number of adjacent-strip pairs measured in the photograph", passed=len(kept) >= SEAM_MIN_PAIRS, measured=f"pairs={len(kept)} min={SEAM_MIN_PAIRS} width_m={SEAM_WIDTH_M:.4f} p25={SEAM['summary']['width_m_p25']:.4f} p75={SEAM['summary']['width_m_p75']:.4f}", evidence=str(SEAM_PATH))
ACCEPT.record("MJ-07", "The throughput fit covers both gold tables, every declared window and both models, and the primary interval lies inside the thickness grid", passed=FIT_COMPLETE, measured=f"rows={len(FIT)} primary_best_nm={PRIMARY_FIT['best_nm']:g} interval_nm={PRIMARY_FIT['low_nm']:g}-{PRIMARY_FIT['high_nm']:g} design_inside={bool(PRIMARY_FIT['design_inside'])} at_grid_edge={bool(PRIMARY_FIT['at_grid_edge'])}", evidence=str(FIT_PATH))
ACCEPT.record("MJ-08", "Every anchor view accumulates the anchor's requested samples, as the renderer reads it back", passed=bool(len(ANCHOR_ACCUMULATION)) and ANCHOR_EFFECTIVE_SPP >= ANCHOR_SPP, measured=f"requested_spp={ANCHOR_SPP} effective_spp_min={ANCHOR_EFFECTIVE_SPP} views={len(ANCHOR_ACCUMULATION)}", evidence=str(ANCHOR_ACCUMULATION_PATH))
ACCEPT.record("MJ-09", "The run writes a proposed inclusion record for the delivery owner's decision", passed=INCLUSION_PATH.is_file(), measured=f"decision={INCLUSION['decision']}", evidence=str(INCLUSION_PATH))
display(ACCEPT.frame())
ACCEPT_PATH = RUN.write_json(RUN.dir("reports") / "acceptance.json", ACCEPT.payload(), role="report")
print(f"[ACCEPTANCE] green={ACCEPT.green} counts={ACCEPT.counts} sheet={ACCEPT_PATH}")

# %% [markdown]
# ### 11.3 Compute Used
#
# Processor, device, device memory, host memory, disk and network across every phase.

# %%
# stop the sampler and plot compute across the phases
SAMPLES = SAMPLER.stop()
TELEMETRY_PATH = SAMPLER.write(RUN.dir("reports") / "telemetry.csv")
PHASES = perf.phase_table(SAMPLES)
display(PHASES)
FIGURE_COMPUTE = figures.publish(figures.compute_plot(SAMPLES, title=f"Compute across {EXPERIMENT} phases"), RUN.dir("figures") / "compute_usage.png", subject="processor, device, device memory, host memory, disk and network across every phase of this run", sidecar={"phases": PHASES.to_dict(orient="records"), "samples": int(len(SAMPLES)), "peak_gpu_mib": round(SAMPLER.peak_gpu_mib(), 1)})
print(f"[TELEMETRY] samples={len(SAMPLES)} phases={len(PHASES)} peak_gpu_mib={SAMPLER.peak_gpu_mib():,.0f} csv={TELEMETRY_PATH} figure={FIGURE_COMPUTE}")

# %% [markdown]
# ### 11.4 Close-Out
#
# The headline numbers and the artifact paths a restart or a reviewer needs.

# %%
# close the run with the headline numbers and artifact paths
ELAPSED_S = time.perf_counter() - NOTEBOOK_STARTED
SUMMARY = {
    **RUN.identity(),
    "attempt": ATTEMPT["attempt_id"],
    "protocol_sha256": ATTEMPT["protocol_sha256"],
    "release": str(RELEASE),
    "arms": len(ARMS),
    "launches": len(LAUNCH_TABLE),
    "frames": int(PLAN["views"].sum()),
    "tolerance_stops": TOLERANCE["tolerance_stops"],
    "floors_stops": FLOORS,
    "noise_launches_valid": NOISE_VALID,
    "v2_glare_worst_log2": V2_GLARE["log2_error"],
    "v2_glare_within_tol": V2_GLARE["within_tol"],
    "overcoat_primary_interval_nm": [PRIMARY_FIT["low_nm"], PRIMARY_FIT["high_nm"]],
    "overcoat_design_inside": bool(PRIMARY_FIT["design_inside"]),
    "seam_width_m": SEAM_WIDTH_M,
    "family_map_prims": int(V2_MAP_VERIFY["rebound"].sum()),
    "acceptance_green": ACCEPT.green,
    "acceptance_counts": ACCEPT.counts,
    "device_uuid": GRANTED.device_uuids[0],
    "peak_gpu_mib_sampled": round(SAMPLER.peak_gpu_mib(), 1),
    "elapsed_s": round(ELAPSED_S, 1),
}
SUMMARY_PATH = RUN.write_json(RUN.dir("reports") / "run_summary.json", SUMMARY, role="report")
display(pd.DataFrame([SUMMARY]).T.rename(columns={0: "value"}))
print(f"[CLOSE artifacts] tolerance={TOLERANCE_PATH} noise={NOISE_PATH} glare={GLARE_PATH} inclusion={INCLUSION_PATH} fit={FIT_PATH} seam={SEAM_PATH} map={MAP_PATH} changes={CHANGES_PATH} views={VIEWS_PATH} cost={COST_PATH} layers={MAP_LAYER},{V2_LAYER}")
print(f"[{EXPERIMENT} done] green={ACCEPT.green} tolerance_stops={TOLERANCE['tolerance_stops']:.5g} v2_glare_worst={V2_GLARE['log2_error']} seam_width_m={SEAM_WIDTH_M:.4f} artifacts={len(RUN.artifacts)} root={RUN.root} elapsed_s={ELAPSED_S:,.1f}")
