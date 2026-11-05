# %% [markdown]
# # Measured Optics V2
#
# Materials and radiometry study, experiment `measured_optics_v2`, task card G1-11S. This run answers two questions on the published scenes. First, how large is the render noise floor of the glare consistency instrument, and what release-gate tolerance does that floor support under the preregistered rule? Second, do justified coating and surface-detail changes move rendered appearance by more than that floor, and at what cost?
#
# The run renders the published JWST v1.1 and Roman v0.1 views under the release camera poses and exposures. It covers a reference, a second launch, a four-times-sample anchor, a v2 detail layer composed over the untouched release, and sensitivity arms for roughness and for the alternate measured gold table. It writes the tolerance before it reads any comparison that depends on it. Protocol `research/studies/materials_radiometry/protocols/measured_optics_v2.md`.

# %% [markdown]
# ## Contents
#
# - [1. Setup & Provenance](#1-setup--provenance)
# - [2. Parameters](#2-parameters)
# - [3. Inputs & Provenance](#3-inputs--provenance)
# - [4. Coating Colours](#4-coating-colours)
# - [5. V2 Layers](#5-v2-layers)
# - [6. Renders](#6-renders)
# - [7. Noise Floor & Tolerance](#7-noise-floor--tolerance)
# - [8. V2 Comparison](#8-v2-comparison)
# - [9. Context Gap & Sensitivity](#9-context-gap--sensitivity)
# - [10. Roman](#10-roman)
# - [11. Cost](#11-cost)
# - [12. Acceptance & Close-Out](#12-acceptance--close-out)

# %% [markdown]
# ## 1. Setup & Provenance
#
# ### 1.1 Imports & Environment
#
# The pinned kernel and the package harness. CuPy carries the per-pixel work on the granted device.

# %%
# imports
import json  # reports, sidecars and records
import math  # log ratios
import os  # environment knobs and attempt binding
import platform  # runtime identity
import sys  # interpreter identity
import time  # wall-clock per phase
from types import SimpleNamespace  # one capture result per arm gathered from its preset launches
from pathlib import Path  # every path in this run

import matplotlib.pyplot as plt  # figures
import numpy as np  # host arrays
import pandas as pd  # tables
from IPython.display import display  # dataframe display
from pxr import Sdf, Usd  # stage reads for the v2 layers and the record stage root

import dtlib  # package root
from dtlib import acceptance, allocation, cache, config, figures, glare, imagecompare, optics_v2, perf, renders, renderstage, report, run, spectral, surface_detail, telemetry, thinfilm  # harness

try:
    import cupy as cp  # device arrays for per-pixel statistics
    from cupyx.scipy import ndimage as cp_ndimage  # device filters for structural similarity
except ImportError:
    cp = None
    cp_ndimage = None

NOTEBOOK_STARTED = time.perf_counter()
EXPERIMENT = "measured_optics_v2"
STUDY = "materials_radiometry"
TEAM_ROOT = Path(dtlib.__file__).resolve().parents[2]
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
xp = cp if DEVICE else np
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
if DEVICE:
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
SAMPLER = telemetry.Sampler(interval_s=TELEMETRY_INTERVAL_S, device_uuid=GRANTED.device_uuids[0] if GRANTED.device_uuids else "").start()
SAMPLER.set_phase("setup")
print(f"[TELEMETRY start] interval_s={SAMPLER.interval_s} device={SAMPLER.device_uuid or 'host only'} phase=setup")

# %% [markdown]
# ## 2. Parameters
#
# Every tunable, resolved from the common pipeline layer, the JWST target layer and this experiment's layer, then frozen. A reviewer changes any of them with a `DT_<NAME>` variable and re-runs.

# %%
# resolve and freeze the configuration
K = config.Registry(EXPERIMENT, [TEAM_ROOT / "config" / "common" / "pipeline.yaml", TEAM_ROOT / "config" / "targets" / "jwst" / "target.yaml", TEAM_ROOT / "config" / "experiments" / f"{EXPERIMENT}.yaml"])
PKG_PATH = config.path_resolver(TEAM_ROOT)
RUN_MODE = K.run_mode
JWST_SPEC_PATH = K("OPTICS_JWST_SPEC", "config/targets/jwst/measured_optics_v2.yaml", PKG_PATH)
ROMAN_SPEC_PATH = K("OPTICS_ROMAN_SPEC", "config/targets/roman/measured_optics_v2.yaml", PKG_PATH)
JWST_VIEWS_DIR = K("OPTICS_JWST_VIEWS_DIR", "/data/shared/assets/digital_twin/jwst_inspect_scene/versions/v1_1/validation_renders", config.as_path)
ROMAN_VIEWS_DIR = K("OPTICS_ROMAN_VIEWS_DIR", "/data/shared/assets/digital_twin/roman_inspect_scene/versions/v0_2/validation_renders", config.as_path)
BASELINE_RECORD = K("OPTICS_BASELINE_RECORD", "/data/groups/digital_twin/records/milestones/m2_weeks_01_06/execution/interface/glare_review_record.json", config.as_path, note="the sealed milestone record, retired as a reproduction target and reported beside because its renders cannot be reproduced from preserved inputs")
RECERTIFIED_RECORD = K("OPTICS_RECERTIFIED_RECORD", "/data/shared/assets/digital_twin/jwst_glare_baseline/versions/v1_1/glare_review_record.json", config.as_path, note="the re-certified v1.1 glare record: the published package measured by the release gate in a job of its own, with the package digest, container identity and commit it ran under")
RECORD_RUNS_ROOT = K("OPTICS_RECORD_RUNS_ROOT", "/data/groups/digital_twin/records/milestones/m2_weeks_01_06/closure_001/runs", config.as_path, note="the sealed milestone run tree that retains the render sidecars and stages the certified record names")
RECORD_RENDERER_EVIDENCE = K("OPTICS_RECORD_RENDERER_EVIDENCE", "/data/groups/digital_twin/records/milestones/m2_weeks_01_06/execution/interface/assembly_animation_v1/assembly_animation.sidecar.json", config.as_path, note="a render sidecar from the milestone run that executed the certified record, whose image field names the container identity the record's renders ran under")
OPTICAL_CONSTANTS_DIR = K("OPTICS_OPTICAL_CONSTANTS_DIR", "/data/shared/raw/env_lighting/optical_constants", config.as_path)
VARIANT_PRIM = K("OPTICS_VARIANT_PRIM", "/World/Environment")
VARIANT_SET = K("OPTICS_VARIANT_SET", "lighting")
VIEW_NAMES = K("OPTICS_VIEW_NAMES", "", config.as_str_list, test=K("OPTICS_VIEW_NAMES_TEST", "mirror_face_on,three_quarter_upper,sunshield_top", config.as_str_list))
WIDTH = K("OPTICS_WIDTH", 1920, int, units="px")
HEIGHT = K("OPTICS_HEIGHT", 1080, int, units="px")
TOTAL_SPP = K("OPTICS_TOTAL_SPP", 128, int, test=K("OPTICS_TOTAL_SPP_TEST", 16, int), units="samples")
ANCHOR_FACTOR = K("OPTICS_ANCHOR_FACTOR", 4, int, units="ratio")
ROUGHNESS_FACTOR = K("OPTICS_ROUGHNESS_FACTOR", 2.0, float, units="ratio")
SENSITIVITY_PRESETS = K("OPTICS_SENSITIVITY_PRESETS", "grazing_relief,mirror_specular", config.as_str_list)
OVERCOAT_LADDER_NM = K("OPTICS_OVERCOAT_LADDER_NM", "0,10,25,50,100", config.as_float_list, units="nm")
TEXTURE_PX = K("OPTICS_TEXTURE_PX", 2048, int, test=K("OPTICS_TEXTURE_PX_TEST", 512, int), units="px")
DETECT_RATIO = K("OPTICS_DETECT_RATIO", 3.0, float, units="ratio")
CAPTURE_WORKERS = K("OPTICS_CAPTURE_WORKERS", 1, int, units="workers")
REQUIRED_MIB = K("OPTICS_REQUIRED_MIB", 6300, int, units="MiB")
CAPTURE_TIMEOUT_S = K("OPTICS_CAPTURE_TIMEOUT_S", 7200.0, float, units="s")
ANNOTATORS = K("OPTICS_ANNOTATORS", "rgb,distance_to_camera,normals,semantic_segmentation,instance_segmentation")
CACHE_ENABLED = K("OPTICS_CACHE_ENABLED", True, config.as_bool, note="attempt-scoped capture cache so a resumed run reuses finished arms; each arm keys on its own output directory, so the repeat never hits the reference")
GLARE_MIN_GROUP_PIXELS = K("GLARE_MIN_GROUP_PIXELS", 1, int, units="pixels")
GLARE_UNLIT_QUANTA = K("GLARE_UNLIT_QUANTA", 1.0, float, units="quanta")
GLARE_MIN_PAIRS = K("GLARE_MIN_PAIRS_PER_STRATUM", 3, int, units="pairs")
GLARE_TOL_MULTIPLIER = K("GLARE_TOL_NOISE_MULTIPLIER", 3.0, float, units="ratio")
GLARE_TOL_BOOTSTRAP_DRAWS = K("GLARE_TOL_BOOTSTRAP_DRAWS", 20000, int, units="draws", note="bootstrap resamples over views for the standard error of each stratum median, under the project seed")
GLARE_NUMERATOR = K("GLARE_NUMERATOR_CLASSES", "primary_mirror_segment", config.as_str_list)
GLARE_DENOMINATOR = K("GLARE_DENOMINATOR_CLASSES", "thermal_blanket,spacecraft_bus", config.as_str_list)
ROMAN_NUMERATOR = K("GLARE_ROMAN_NUMERATOR_CLASSES", "primary_mirror", config.as_str_list)
ROMAN_DENOMINATOR = K("GLARE_ROMAN_DENOMINATOR_CLASSES", "spacecraft_bus,optical_barrel", config.as_str_list)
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
GLARE_CURRENT_TOL_STOPS = K("GLARE_RATIO_TOL_STOPS", 1.0, float, units="stops", note="the release gate's tolerance before this run, reported beside the derived one")
CONFIG_HASH = K.freeze()
display(pd.DataFrame(K.rows()))
UNLIT_FLOOR = GLARE_UNLIT_QUANTA * glare.linear_quantum()
JWST_GROUPS = {"gold": GLARE_NUMERATOR, "aluminium": GLARE_DENOMINATOR}
ROMAN_GROUPS = {"silver": ROMAN_NUMERATOR, "aluminium": ROMAN_DENOMINATOR}
print(f"[PARAMS frozen] run_mode={RUN_MODE} config_sha256={CONFIG_HASH[:16]} knobs={len(K.rows())} spp={TOTAL_SPP} anchor_spp={TOTAL_SPP * ANCHOR_FACTOR} unlit_floor={UNLIT_FLOOR:.4g} tol_multiplier={GLARE_TOL_MULTIPLIER} texture_px={TEXTURE_PX}")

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
# ### 3.1 V2 Specification
#
# Every v2 parameter with its basis. A measured or public-source value names its source; a design assumption says so. The loader refuses any parameter without a value and a recognised basis.

# %%
# load both target specifications and show the provenance of every parameter
SAMPLER.set_phase("inputs")
stage = report.start("SPEC", jwst=str(JWST_SPEC_PATH), roman=str(ROMAN_SPEC_PATH))
JWST_SPEC = optics_v2.load_spec(JWST_SPEC_PATH)
ROMAN_SPEC = optics_v2.load_spec(ROMAN_SPEC_PATH)
PARAMETERS = pd.DataFrame(optics_v2.parameter_rows(JWST_SPEC) + optics_v2.parameter_rows(ROMAN_SPEC))
display(PARAMETERS[["target", "family", "parameter", "value", "basis", "source"]])
PARAMETERS_PATH = RUN.write_text(RUN.dir("reports") / "v2_parameters.csv", PARAMETERS.to_csv(index=False), role="table")
stage.done("MEASURED", parameters=len(PARAMETERS), by_basis=",".join(f"{k}:{v}" for k, v in PARAMETERS["basis"].value_counts().items()), table=PARAMETERS_PATH.name)

# %% [markdown]
# ### 3.2 Release Views & Exposure
#
# The published capture reports supply every camera pose and the calibrated exposure time of each preset. Each view selects its preset through the lighting variant, so one launch renders every preset. The exposure contract of each report is checked against the frozen knobs before anything renders.

# %%
# read the published views and check their exposure contract matches this run's knobs
def release_views(views_dir: Path, names: list[str], stage) -> tuple[list[dict], pd.DataFrame, dict[str, str]]:
    """The published views of every preset under a validation directory, named preset__view, with their pose, exposure and variant, and the view each preset's exposure was calibrated on."""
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
            # the lens travels with the pose: the capture default differs from the published camera
            view = {"name": f"{preset}__{capture['view']}", "position": capture["position"], "look_at": capture["look_at"], "exposure_time_s": float(exposure_block["exposure_time_s"]), "focal_length_mm": float(capture["focal_length_mm"]), "horizontal_aperture_mm": float(capture["horizontal_aperture_mm"]), "variant": {"set": VARIANT_SET, "selection": preset}}
            if capture.get("up"):
                view["up"] = capture["up"]
            views.append(view)
            rows.append({"preset": preset, "view": capture["view"], "exposure_time_s": view["exposure_time_s"], "focal_length_mm": view["focal_length_mm"], "horizontal_aperture_mm": view["horizontal_aperture_mm"], "total_spp": capture["total_spp"], "px": f"{capture['width']}x{capture['height']}", "report": str(report_path)})
        stage.step(root=views_dir.parent.name, preset=preset, views=sum(1 for v in views if v["variant"]["selection"] == preset))
    if not views:
        raise RuntimeError(f"no published views under {views_dir} match {names or 'all'}")
    return views, pd.DataFrame(rows), calibration

stage = report.start("VIEWS", jwst=str(JWST_VIEWS_DIR), roman=str(ROMAN_VIEWS_DIR), names=",".join(VIEW_NAMES) or "all")
JWST_VIEWS, JWST_VIEW_TABLE, JWST_CALIBRATION_VIEWS = release_views(JWST_VIEWS_DIR, VIEW_NAMES, stage)
ROMAN_VIEWS, ROMAN_VIEW_TABLE, ROMAN_CALIBRATION_VIEWS = release_views(ROMAN_VIEWS_DIR, VIEW_NAMES, stage)
CALIBRATION_VIEWS = {"jwst": JWST_CALIBRATION_VIEWS, "roman": ROMAN_CALIBRATION_VIEWS}
print(f"[VIEWS calibration] jwst={JWST_CALIBRATION_VIEWS} roman={ROMAN_CALIBRATION_VIEWS}")
display(JWST_VIEW_TABLE.groupby("preset", as_index=False).agg(views=("view", "count"), exposure_time_s=("exposure_time_s", "first"), total_spp=("total_spp", "first"), px=("px", "first")))
display(ROMAN_VIEW_TABLE.groupby("preset", as_index=False).agg(views=("view", "count"), exposure_time_s=("exposure_time_s", "first"), total_spp=("total_spp", "first"), px=("px", "first")))
PUBLISHED_SPP = sorted(set(JWST_VIEW_TABLE["total_spp"]) | set(ROMAN_VIEW_TABLE["total_spp"]))
stage.done("MEASURED", jwst_views=len(JWST_VIEWS), roman_views=len(ROMAN_VIEWS), published_spp=PUBLISHED_SPP, run_spp=TOTAL_SPP)

# %% [markdown]
# ### 3.3 Optical Constants & Overcoat Source
#
# The metal tables are the measured files the v1 library already grounds on. The silica dispersion is fetched once into the attempt with its source URL, retrieval time, size and sha256 recorded in the attempt manifest.

# %%
# load the metal tables and fetch the overcoat dispersion into the attempt
stage = report.start("OPTICAL CONSTANTS", directory=str(OPTICAL_CONSTANTS_DIR))
SOURCES_MANIFEST = RUN.dir("sources") / "manifest.json"
OVERCOAT_URL = optics_v2.value(JWST_SPEC["families"]["gold_mirror"], "overcoat_table_url")
print(f"[FETCH before] url={OVERCOAT_URL} retrieved_at_utc={run.utc_stamp()} dest={RUN.dir('sources')}")
OVERCOAT_ENTRY = spectral.fetch(OVERCOAT_URL, RUN.dir("sources") / "SiO2_Malitson.yml", SOURCES_MANIFEST)
RUN.register(RUN.dir("sources") / "SiO2_Malitson.yml", role="input", origin="downloaded")
OVERCOAT_INDEX = thinfilm.read_index(RUN.dir("sources") / "SiO2_Malitson.yml")
TABLE_FILES = {name: OPTICAL_CONSTANTS_DIR / f"{name}.yml" for name in ("Au_Johnson", "Au_Babar", "Ag_Johnson")}
TABLES = {name: thinfilm.read_index(path) for name, path in TABLE_FILES.items()}
display(pd.DataFrame([{"source": name, "path": str(path), "sha256": run.sha256_file(path)[:16], "type": TABLES[name]["type"], "rows": len(TABLES[name]["table"]) if TABLES[name]["type"] == "tabulated" else 0} for name, path in TABLE_FILES.items()] + [{"source": "SiO2_Malitson", "path": OVERCOAT_URL, "sha256": OVERCOAT_ENTRY["sha256"][:16], "type": OVERCOAT_INDEX["type"], "rows": 0}]))
CMF = spectral.load_cmf(CIE_CMF_CSV)
ILLUMINANT = spectral.load_illuminant(CIE_ILLUMINANT_CSV)
GRID_NM = thinfilm.integration_grid(CMF, ILLUMINANT)
stage.done("MEASURED", tables=len(TABLES), overcoat_sha256=OVERCOAT_ENTRY["sha256"][:16], overcoat_bytes=OVERCOAT_ENTRY["bytes"], grid_nm=f"{GRID_NM[0]:.0f}-{GRID_NM[-1]:.0f}")

# %% [markdown]
# ### 3.4 Certified Glare Records
#
# The certified expectation is the re-certified v1.1 record: the published package measured by the release gate in its own job, carrying the package digest, the container identity and the commit it ran under, so every input it depends on is preserved. It must name the package root this run renders. The sealed milestone record is read beside it; it is retired as a reproduction target because its renders were made from state no preserved input reproduces. Both are read only.

# %%
# read the re-certified record, check it describes the package this run renders, and read the sealed record beside it
BASELINE = json.loads(BASELINE_RECORD.read_text(encoding="utf-8"))
BASELINE_STATS = BASELINE["per_class"]
RECERT = json.loads(RECERTIFIED_RECORD.read_text(encoding="utf-8"))
RECERT_STATS = RECERT["per_class"]
RECERT_PACKAGE_SHA = run.sha256_file(Path(JWST_SPEC["release_stage"]))
if RECERT["scene_sha256"] != RECERT_PACKAGE_SHA or RECERT["ratio"].get("kind") != "certified_package_measured_in_job":
    raise RuntimeError(f"{RECERTIFIED_RECORD} names scene {RECERT['scene_sha256'][:16]} ({RECERT['ratio'].get('kind')}) but this run renders {JWST_SPEC['release_stage']} at {RECERT_PACKAGE_SHA[:16]}; it cannot stand as the certified expectation")
print(f"[RECERTIFIED] record={RECERTIFIED_RECORD} sha256={run.sha256_file(RECERTIFIED_RECORD)[:16]} scene_sha256={RECERT['scene_sha256'][:16]} image={RECERT['ratio'].get('image')} code={RECERT['ratio'].get('code')} renders={len(RECERT['renders'])} per_class_rows={len(RECERT_STATS)} executed_at={RECERT['executed_at_utc']}")
print(f"[SEALED] record={BASELINE_RECORD} sha256={run.sha256_file(BASELINE_RECORD)[:16]} scene_sha256={BASELINE['scene_sha256'][:16]} renders={len(BASELINE['renders'])} per_class_rows={len(BASELINE_STATS)} executed_at={BASELINE['executed_at_utc']}")

# %% [markdown]
# ## 4. Coating Colours
#
# ### 4.1 Half-Space Check
#
# The coating model treats the metal as a half-space. That holds only where one pass through the published metal thickness transmits a negligible fraction, so the transmission is computed from the same measured table.

# %%
# single-pass transmission through the published metal thickness
SAMPLER.set_phase("coatings")
HALF_SPACE = []
stage = report.start("HALF SPACE", families=2, grid_points=len(GRID_NM))
for family_key, spec in report.track(stage, (("gold_mirror", JWST_SPEC), ("silver_mirror", ROMAN_SPEC)), total=2):
    body = spec["families"][family_key]
    metal, _ = thinfilm.complex_index(TABLES[optics_v2.value(body, "metal_table")], GRID_NM)
    trans = thinfilm.film_transmission(metal, float(optics_v2.value(body, "metal_thickness_nm")), GRID_NM)
    HALF_SPACE.append({"family": family_key, "table": optics_v2.value(body, "metal_table"), "thickness_nm": optics_v2.value(body, "metal_thickness_nm"), "thickness_basis": body["metal_thickness_nm"]["basis"], "max_transmission": float(trans.max()), "at_nm": float(GRID_NM[int(np.argmax(trans))]), "median_transmission": float(np.median(trans))})
HALF_SPACE = pd.DataFrame(HALF_SPACE)
display(HALF_SPACE)
stage.done("MEASURED", rows=len(HALF_SPACE))
print(f"[HALF SPACE] rows={len(HALF_SPACE)} " + " ".join(f"{r.family}:max_T={r.max_transmission:.3g}@{r.at_nm:.0f}nm" for r in HALF_SPACE.itertuples()))

# %% [markdown]
# ### 4.2 Colour Across The Overcoat Ladder
#
# Linear Rec. 709 colour and luminous reflectance of each coated mirror across the overcoat ladder. The bare-metal row must reproduce the colour the v1 library authored from the same table, which checks the whole spectral chain.

# %%
# coated colours for the gold mirror, the alternate gold table and the Roman silver mirror
COATING_ROWS = []
stage = report.start("COATINGS", coatings=3, ladder_nm=",".join(f"{t:g}" for t in OVERCOAT_LADDER_NM), device=DEVICE)
for label, table_name in report.track(stage, (("gold_Au_Johnson", "Au_Johnson"), ("gold_Au_Babar", "Au_Babar"), ("silver_Ag_Johnson", "Ag_Johnson")), total=3):
    for row in optics_v2.coating_colours(TABLES[table_name], OVERCOAT_INDEX, OVERCOAT_LADDER_NM, GRID_NM, CMF, ILLUMINANT, device=DEVICE):
        COATING_ROWS.append({"coating": label, **row})
COATINGS = pd.DataFrame(COATING_ROWS)
display(COATINGS)
COATINGS_PATH = RUN.write_text(RUN.dir("reports") / "coating_colours.csv", COATINGS.to_csv(index=False), role="table")
V1_COLOURS = {}
for name, path in (("gold_mirror", JWST_SPEC["release_stage"]), ("silver_mirror", ROMAN_SPEC["release_stage"])):
    probe_stage = Usd.Stage.Open(path)
    shader = probe_stage.GetPrimAtPath(f"/World/Looks/MeasuredMaterials/{name}/MdlSurface")
    V1_COLOURS[name] = tuple(float(v) for v in shader.GetAttribute("inputs:diffuse_color_constant").Get())
BARE = {"gold_mirror": COATINGS[(COATINGS["coating"] == "gold_Au_Johnson") & (COATINGS["overcoat_nm"] == 0.0)].iloc[0], "silver_mirror": COATINGS[(COATINGS["coating"] == "silver_Ag_Johnson") & (COATINGS["overcoat_nm"] == 0.0)].iloc[0]}
BARE_RESIDUAL = {name: float(np.max(np.abs(np.array([BARE[name]["r"], BARE[name]["g"], BARE[name]["b"]]) - np.array(V1_COLOURS[name])))) for name in BARE}
fig, axes = plt.subplots(1, 2, figsize=(13, 4.2))
for label, group in COATINGS.groupby("coating"):
    axes[0].plot(group["overcoat_nm"], group["luminous_reflectance"], marker="o", label=label)
    axes[1].scatter(group["overcoat_nm"], np.full(len(group), list(COATINGS["coating"].unique()).index(label)), c=np.clip(group[["r", "g", "b"]].to_numpy(), 0, 1) ** (1 / 2.2), s=500, marker="s")
axes[0].set_xlabel("overcoat thickness (nm)")
axes[0].set_ylabel("luminous reflectance (D65, CIE 1931)")
axes[0].set_title("Coated mirror reflectance against overcoat")
axes[0].legend(fontsize=8)
axes[0].grid(alpha=0.3)
axes[1].set_yticks(range(COATINGS["coating"].nunique()))
axes[1].set_yticklabels(list(COATINGS["coating"].unique()))
axes[1].set_xlabel("overcoat thickness (nm)")
axes[1].set_title("Display swatches of the coated colour")
fig.tight_layout()
stage.done("MEASURED", rows=len(COATINGS), bare_residual_max=max(BARE_RESIDUAL.values()))
FIGURE_COATING = figures.publish(fig, RUN.dir("figures") / "coating_colours.png", subject="luminous reflectance and colour swatches of the coated mirrors across the overcoat ladder", sidecar={"coatings": COATINGS.to_dict(orient="records"), "v1_colours": V1_COLOURS, "bare_residual": BARE_RESIDUAL})
print(f"[COATING] rows={len(COATINGS)} bare_residual_vs_v1={BARE_RESIDUAL} figure={FIGURE_COATING} table={COATINGS_PATH.name}")

# %% [markdown]
# ## 5. V2 Layers
#
# ### 5.1 Surface Detail At Physical Scale
#
# Each detail family measures the metres one texture unit spans on its own meshes, then draws its seams, stitches and crinkle at the specified physical period. A period longer than one texture unit cannot repeat inside the tile, so it is snapped to one per tile and flagged as scale limited.

# %%
# build the JWST surface-detail textures on the device
SAMPLER.set_phase("v2_layers")
stage = report.start("SURFACE DETAIL", texture_px=TEXTURE_PX, device=DEVICE)
JWST_STAGE_OPEN = Usd.Stage.Open(JWST_SPEC["release_stage"])
V1_ROUGHNESS = {name: float(JWST_STAGE_OPEN.GetPrimAtPath(f"/World/Looks/MeasuredMaterials/{name}/MdlSurface").GetAttribute("inputs:reflection_roughness_constant").Get()) for name in ("gold_mirror", "mli_foil", "bus_surface")}
JWST_BUILDS = []
for family_key in ("aluminised_kapton", "bus_surface"):
    JWST_BUILDS.append(optics_v2.seam_family(JWST_STAGE_OPEN, family_key, JWST_SPEC["families"][family_key], RUN.dir("textures"), TEXTURE_PX, device=DEVICE))
    stage.step(family=family_key, uv_median_m=round(JWST_BUILDS[-1].measurements["uv_scale"]["median_m"], 4), **{f"period_{k}": v for k, v in JWST_BUILDS[-1].measurements["seam_period"].items()})
JWST_BUILDS.append(optics_v2.crinkle_family(JWST_STAGE_OPEN, "mli_foil", JWST_SPEC["families"]["mli_foil"], RUN.dir("textures"), TEXTURE_PX, run.PROJECT_SEED, V1_ROUGHNESS["mli_foil"], device=DEVICE))
stage.step(family="mli_foil", uv_median_m=round(JWST_BUILDS[-1].measurements["uv_scale"]["median_m"], 4), crinkle_px=round(JWST_BUILDS[-1].measurements["crinkle_px"], 1), **{f"stitch_{k}": v for k, v in JWST_BUILDS[-1].measurements["stitch_period"].items()})
SCALE_TABLE = pd.DataFrame([{"family": b.family, **{f"uv_{k}": v for k, v in b.measurements["uv_scale"].items() if k != "material"}, **{f"period_{k}": v for k, v in (b.measurements.get("seam_period") or b.measurements.get("stitch_period")).items()}} for b in JWST_BUILDS])
display(SCALE_TABLE)
SCALE_PATH = RUN.write_text(RUN.dir("reports") / "uv_scale.csv", SCALE_TABLE.to_csv(index=False), role="table")
for build in JWST_BUILDS:
    for texture in build.textures:
        RUN.register(texture, role="texture")
fig, axes = plt.subplots(1, len([t for b in JWST_BUILDS for t in b.textures]), figsize=(16, 3.6))
for ax, texture in zip(axes, [t for b in JWST_BUILDS for t in b.textures]):
    image = np.asarray(plt.imread(texture))
    ax.imshow(image[: TEXTURE_PX // 2, : TEXTURE_PX // 2], cmap="gray" if image.ndim == 2 else None)
    ax.set_title(texture.stem, fontsize=8)
    ax.axis("off")
fig.tight_layout()
FIGURE_TEXTURES = figures.publish(fig, RUN.dir("figures") / "v2_textures.png", subject="upper-left quarter of every v2 surface-detail map", sidecar={"scale": SCALE_TABLE.to_dict(orient="records"), "textures": [str(t) for b in JWST_BUILDS for t in b.textures]})
stage.done("MEASURED", families=len(JWST_BUILDS), textures=sum(len(b.textures) for b in JWST_BUILDS), scale_limited=",".join(r.family for r in SCALE_TABLE.itertuples() if r.period_scale_limited) or "none", figure=FIGURE_TEXTURES.name)

# %% [markdown]
# ### 5.2 JWST V2 Layer & Composed Stage
#
# The gold mirror takes the colour of its configured overcoat; the detail families take their maps. The layer holds only `over` opinions and the composed stage sublayers it over the untouched release. Every override is read back through composition before anything renders.

# %%
# author the JWST v2 layer, compose it over the release and read every override back
def colour_at(coating: str, thickness_nm: float) -> tuple[float, float, float]:
    """The coated colour at one ladder thickness."""
    row = COATINGS[(COATINGS["coating"] == coating) & (COATINGS["overcoat_nm"] == float(thickness_nm))]
    if row.empty:
        raise ValueError(f"overcoat {thickness_nm} nm is not on the ladder {OVERCOAT_LADDER_NM}; the configured thickness must be a ladder point")
    return (float(row.iloc[0]["r"]), float(row.iloc[0]["g"]), float(row.iloc[0]["b"]))

GOLD_BODY = JWST_SPEC["families"]["gold_mirror"]
GOLD_V2 = colour_at("gold_Au_Johnson", optics_v2.value(GOLD_BODY, "overcoat_thickness_nm"))
JWST_BUILDS.append(optics_v2.colour_family(GOLD_BODY, "gold_mirror", GOLD_V2, {"overcoat_nm": optics_v2.value(GOLD_BODY, "overcoat_thickness_nm"), "v1_rgb": V1_COLOURS["gold_mirror"], "v2_rgb": GOLD_V2}))
JWST_OVERRIDES = [o for b in JWST_BUILDS for o in b.overrides]
JWST_V2_LAYER = optics_v2.author_layer(RUN.dir("usd") / "measured_optics_v2_jwst.usda", JWST_OVERRIDES, documentation=f"measured_optics_v2 JWST override layer, run {RUN.run_id}; composes over {JWST_SPEC['release_stage']}")
JWST_V2_STAGE = optics_v2.compose_stage(RUN.dir("usd") / "jwst_v2.usda", Path(JWST_SPEC["release_stage"]), [JWST_V2_LAYER])
JWST_VERIFY = pd.DataFrame(optics_v2.verify(JWST_V2_STAGE, JWST_OVERRIDES))
display(JWST_VERIFY)
RUN.register(JWST_V2_LAYER, role="usd")
RUN.register(JWST_V2_STAGE, role="usd")
print(f"[V2 JWST] layer={JWST_V2_LAYER} stage={JWST_V2_STAGE} overrides={len(JWST_OVERRIDES)} resolved={int(JWST_VERIFY['resolved'].sum())} gold_v1={tuple(round(v, 4) for v in V1_COLOURS['gold_mirror'])} gold_v2={tuple(round(v, 4) for v in GOLD_V2)}")

# %% [markdown]
# ### 5.3 Sensitivity Layers
#
# One layer per sensitivity arm, each changing one thing: the gold roughness, the aluminium-coated glare roughness, or the gold colour from the alternate measured table.

# %%
# author the sensitivity layers and compose each over the release
SENSITIVITY_OVERRIDES = {
    "gold_roughness": [optics_v2.roughness_override("/World/Looks/MeasuredMaterials/gold_mirror", min(1.0, V1_ROUGHNESS["gold_mirror"] * ROUGHNESS_FACTOR))],
    "aluminium_roughness": [optics_v2.roughness_override(f"/World/Looks/MeasuredMaterials/{name}", min(1.0, V1_ROUGHNESS[name] * ROUGHNESS_FACTOR)) for name in ("mli_foil", "bus_surface")],
    "gold_alternate_table": optics_v2.colour_family(GOLD_BODY, "gold_mirror", colour_at("gold_Au_Babar", 0.0), {}).overrides,
}
SENSITIVITY_STAGES = {}
rows = []
stage = report.start("SENSITIVITY LAYERS", arms=len(SENSITIVITY_OVERRIDES), roughness_factor=ROUGHNESS_FACTOR)
for arm, overrides in report.track(stage, list(SENSITIVITY_OVERRIDES.items()), total=len(SENSITIVITY_OVERRIDES)):
    layer = optics_v2.author_layer(RUN.dir("usd") / f"sensitivity_{arm}.usda", overrides, documentation=f"measured_optics_v2 sensitivity arm {arm}, run {RUN.run_id}")
    SENSITIVITY_STAGES[arm] = optics_v2.compose_stage(RUN.dir("usd") / f"jwst_{arm}.usda", Path(JWST_SPEC["release_stage"]), [layer])
    checked = optics_v2.verify(SENSITIVITY_STAGES[arm], overrides)
    RUN.register(layer, role="usd")
    RUN.register(SENSITIVITY_STAGES[arm], role="usd")
    rows.extend({"arm": arm, **row} for row in checked)
display(pd.DataFrame(rows))
stage.done("MEASURED", arms=len(SENSITIVITY_STAGES), overrides=len(rows))
print(f"[SENSITIVITY] arms={len(SENSITIVITY_STAGES)} overrides={len(rows)} roughness_factor={ROUGHNESS_FACTOR} v1_roughness={V1_ROUGHNESS}")

# %% [markdown]
# ### 5.4 Roman V2 Layer
#
# Roman takes the protected-silver colour only; no Roman surface detail has a public source.

# %%
# author the Roman v2 layer over the published Roman package
SILVER_BODY = ROMAN_SPEC["families"]["silver_mirror"]
SILVER_V2 = colour_at("silver_Ag_Johnson", optics_v2.value(SILVER_BODY, "overcoat_thickness_nm"))
ROMAN_BUILD = optics_v2.colour_family(SILVER_BODY, "silver_mirror", SILVER_V2, {"v1_rgb": V1_COLOURS["silver_mirror"], "v2_rgb": SILVER_V2})
ROMAN_V2_LAYER = optics_v2.author_layer(RUN.dir("usd") / "measured_optics_v2_roman.usda", ROMAN_BUILD.overrides, documentation=f"measured_optics_v2 Roman override layer, run {RUN.run_id}")
ROMAN_V2_STAGE = optics_v2.compose_stage(RUN.dir("usd") / "roman_v2.usda", Path(ROMAN_SPEC["release_stage"]), [ROMAN_V2_LAYER])
ROMAN_VERIFY = optics_v2.verify(ROMAN_V2_STAGE, ROMAN_BUILD.overrides)
RUN.register(ROMAN_V2_LAYER, role="usd")
RUN.register(ROMAN_V2_STAGE, role="usd")
display(pd.DataFrame(ROMAN_VERIFY))
print(f"[V2 ROMAN] layer={ROMAN_V2_LAYER} overrides={len(ROMAN_VERIFY)} resolved={sum(r['resolved'] for r in ROMAN_VERIFY)} silver_v1={tuple(round(v, 4) for v in V1_COLOURS['silver_mirror'])} silver_v2={tuple(round(v, 4) for v in SILVER_V2)}")

# %% [markdown]
# ### 5.5 The Certified Record's Own Stage
#
# The sealed v1.1 glare record was measured on validation renders whose sidecars each name the lighting stage they were rendered from. Resolve those stages in the sealed milestone runs, collect every layer they compose, and compose the published v1.1 package down to exactly that layer set, so the reproduction check pairs the record with the scene its renders describe. Package layers the record's renders never composed are named, not hidden.

# %%
# resolve the stages the record's renders name and compose the v1.1 package down to their layer set
def sealed_path(recorded: str) -> Path:
    """Map a path recorded under the retired live runs tree onto the sealed milestone runs tree."""
    parts = Path(recorded).parts
    if "runs" not in parts:
        raise ValueError(f"{recorded} is not under a runs tree")
    return RECORD_RUNS_ROOT.joinpath(*parts[parts.index("runs") + 1:])


def composed_layer_names(root: Path) -> set[str]:
    """Every content layer file name a stage root composes, following sublayers that survive beside it; composition roots are not content."""
    names, roots, pending = set(), set(), [root]
    while pending:
        path = pending.pop()
        layer = Sdf.Layer.FindOrOpen(str(path))
        if layer is None:
            raise FileNotFoundError(f"{path} does not open as a layer")
        if layer.subLayerPaths:
            roots.add(path.name)
        for sub in layer.subLayerPaths:
            name = Path(sub).name
            names.add(name)
            beside = path.parent / name
            if beside.is_file() and beside.suffix == ".usda":
                pending.append(beside)
    return names - roots


stage = report.start("RECORD STAGE", record=BASELINE_RECORD.name, renders=len(BASELINE["renders"]), runs_root=str(RECORD_RUNS_ROOT))
RECORD_RENDER_STAGES = {}
for row in report.track(stage, BASELINE["renders"], total=len(BASELINE["renders"]), every=12):
    sidecar = json.loads(sealed_path(row["sidecar"]).read_text(encoding="utf-8"))
    RECORD_RENDER_STAGES.setdefault(sealed_path(sidecar["stage"]), []).append(row["render"])
RECORD_LAYERS = set().union(*(composed_layer_names(path) for path in RECORD_RENDER_STAGES))
RELEASE_ROOT = Path(JWST_SPEC["release_stage"])
release_root_layer = Sdf.Layer.FindOrOpen(str(RELEASE_ROOT))
PACKAGE_LAYERS = {Path(p).name: str((RELEASE_ROOT.parent / p).resolve()) for p in release_root_layer.subLayerPaths}
RECORD_ONLY = sorted(RECORD_LAYERS - set(PACKAGE_LAYERS))
if RECORD_ONLY:
    raise RuntimeError(f"the record's renders composed layers the v1.1 package does not ship: {RECORD_ONLY}; the record cannot be reproduced from the package")
RECORD_OMITTED = sorted(set(PACKAGE_LAYERS) - RECORD_LAYERS)
RECORD_STAGE = RUN.dir("usd") / "jwst_v1_1_record_stage.usda"
record_root = Sdf.Layer.CreateNew(str(RECORD_STAGE)) if not RECORD_STAGE.exists() else Sdf.Layer.FindOrOpen(str(RECORD_STAGE))
record_root.TransferContent(release_root_layer)
record_root.subLayerPaths = [PACKAGE_LAYERS[Path(p).name] for p in release_root_layer.subLayerPaths if Path(p).name in RECORD_LAYERS]
record_root.Save()
RUN.register(RECORD_STAGE, role="usd")
# the record's renderer is the container identity its milestone run recorded; it must still be the same bytes by size and mtime
RECORD_IMAGE_IDENTITY = str(json.loads(RECORD_RENDERER_EVIDENCE.read_text(encoding="utf-8"))["image"])
RECORD_IMAGE = Path(RECORD_IMAGE_IDENTITY.split(":", 1)[0])
if not RECORD_IMAGE.is_file() or renderstage.image_identity(RECORD_IMAGE) != RECORD_IMAGE_IDENTITY:
    raise RuntimeError(f"the record's container {RECORD_IMAGE_IDENTITY} is absent or changed on disk ({renderstage.image_identity(RECORD_IMAGE) if RECORD_IMAGE.is_file() else 'absent'}); the record cannot be reproduced under its own renderer")
CURRENT_IMAGE_IDENTITY = renderstage.image_identity()
stage.step(record_image=RECORD_IMAGE.name, current_image=Path(CURRENT_IMAGE_IDENTITY.split(":", 1)[0]).name, identity_verified=True)
RECORD_PROVENANCE = {"record": str(BASELINE_RECORD), "record_scene_sha256": BASELINE["scene_sha256"], "package_root": str(RELEASE_ROOT), "package_root_sha256": run.sha256_file(RELEASE_ROOT), "render_stages": {str(k): len(v) for k, v in RECORD_RENDER_STAGES.items()}, "record_layers": sorted(RECORD_LAYERS), "package_layers_omitted_by_record": RECORD_OMITTED, "record_stage": str(RECORD_STAGE), "record_image": RECORD_IMAGE_IDENTITY, "record_image_evidence": str(RECORD_RENDERER_EVIDENCE), "current_image": CURRENT_IMAGE_IDENTITY}
RECORD_PROVENANCE_PATH = RUN.write_json(RUN.dir("reports") / "record_provenance.json", RECORD_PROVENANCE, role="report")
display(pd.DataFrame([{"layer": name, "in_package": name in PACKAGE_LAYERS, "in_record_renders": name in RECORD_LAYERS} for name in sorted(set(PACKAGE_LAYERS) | RECORD_LAYERS)]))
stage.done("MEASURED", render_stages=len(RECORD_RENDER_STAGES), record_layers=len(RECORD_LAYERS), omitted=",".join(RECORD_OMITTED) or "none", record_names_package_sha=BASELINE["scene_sha256"] == RECORD_PROVENANCE["package_root_sha256"], stage_file=RECORD_STAGE.name)

# %% [markdown]
# ## 6. Renders
#
# ### 6.1 Arms, Plan & Budget
#
# Every arm renders the same named views at the same exposure on the same device, with the capture cache off so each arm is a fresh render. The budget is asserted before the first capture; a shortfall blocks this section and never trims views, samples or resolution.

# %%
# declare every arm and assert the allocation carries the configured concurrency
SAMPLER.set_phase("render_plan")
SENSITIVITY_VIEWS = [v for v in JWST_VIEWS if v["variant"]["selection"] in SENSITIVITY_PRESETS]
ARMS = {
    "v1_reference": {"target": "jwst", "stage": Path(JWST_SPEC["release_stage"]), "views": JWST_VIEWS, "spp": TOTAL_SPP},
    "v1_repeat": {"target": "jwst", "stage": Path(JWST_SPEC["release_stage"]), "views": JWST_VIEWS, "spp": TOTAL_SPP},
    "v1_anchor": {"target": "jwst", "stage": Path(JWST_SPEC["release_stage"]), "views": JWST_VIEWS, "spp": TOTAL_SPP * ANCHOR_FACTOR, "accumulate": True},
    "record_stage": {"target": "jwst", "stage": RECORD_STAGE, "views": JWST_VIEWS, "spp": TOTAL_SPP, "image": RECORD_IMAGE},
    "record_stage_current": {"target": "jwst", "stage": RECORD_STAGE, "views": JWST_VIEWS, "spp": TOTAL_SPP},
    "v2_detail": {"target": "jwst", "stage": JWST_V2_STAGE, "views": JWST_VIEWS, "spp": TOTAL_SPP},
    "gold_roughness": {"target": "jwst", "stage": SENSITIVITY_STAGES["gold_roughness"], "views": SENSITIVITY_VIEWS, "spp": TOTAL_SPP},
    "aluminium_roughness": {"target": "jwst", "stage": SENSITIVITY_STAGES["aluminium_roughness"], "views": SENSITIVITY_VIEWS, "spp": TOTAL_SPP},
    "gold_alternate_table": {"target": "jwst", "stage": SENSITIVITY_STAGES["gold_alternate_table"], "views": SENSITIVITY_VIEWS, "spp": TOTAL_SPP},
    "roman_v1_reference": {"target": "roman", "stage": Path(ROMAN_SPEC["release_stage"]), "views": ROMAN_VIEWS, "spp": TOTAL_SPP},
    "roman_v1_repeat": {"target": "roman", "stage": Path(ROMAN_SPEC["release_stage"]), "views": ROMAN_VIEWS, "spp": TOTAL_SPP},
    "roman_v1_anchor": {"target": "roman", "stage": Path(ROMAN_SPEC["release_stage"]), "views": ROMAN_VIEWS, "spp": TOTAL_SPP * ANCHOR_FACTOR, "accumulate": True},
    "roman_v2_detail": {"target": "roman", "stage": ROMAN_V2_STAGE, "views": ROMAN_VIEWS, "spp": TOTAL_SPP},
}
PLAN = pd.DataFrame([{"arm": arm, "target": spec["target"], "views": len(spec["views"]), "spp": spec["spp"], "frame_equivalents": len(spec["views"]) * spec["spp"] / TOTAL_SPP, "stage": spec["stage"].name, "image": Path(spec.get("image") or CURRENT_IMAGE_IDENTITY.split(":", 1)[0]).name} for arm, spec in ARMS.items()])
display(PLAN)
RENDER_BLOCKER = ""
try:
    allocation.require(GRANTED, REQUIRED_MIB * CAPTURE_WORKERS, what=f"{CAPTURE_WORKERS} concurrent measured-optics capture(s) at {WIDTH}x{HEIGHT}")
except allocation.AllocationError as exc:
    RENDER_BLOCKER = str(exc)
print(f"[PLAN] arms={len(ARMS)} frames={int(PLAN['views'].sum())} frame_equivalents={PLAN['frame_equivalents'].sum():.0f} workers={CAPTURE_WORKERS} required_mib={REQUIRED_MIB * CAPTURE_WORKERS} granted_mib={GRANTED.budget_mib} blocker={RENDER_BLOCKER or 'none'}")

# %% [markdown]
# ### 6.2 Capture
#
# One Kit launch per arm and lighting preset, with the exposure probe on the view each preset's published capture metered: the capture contract the release captures and the re-certified record use, so an arm differs from the certified renders only by its scene. A single launch across presets, probing its first view, rendered some views of an unchanged scene systematically differently from the per-preset release launches. Each arm's preset launches are gathered into one directory by link. The repeat arm is a separate launch of the identical configuration. The capture cache lives inside this attempt, so a resumed run reuses finished launches and reports them as cached rather than rendered.

# %%
# render every arm as an in-allocation container step
SAMPLER.set_phase("capture")
RESULTS = {}
CACHE = cache.Cache(WORKSPACE / "cache", enabled=CACHE_ENABLED)
if RENDER_BLOCKER:
    report.blocked("CAPTURE", "admission_failed", detail=RENDER_BLOCKER)
else:
    requests, owners = {}, {}
    for arm, spec in ARMS.items():
        for preset in sorted({view["variant"]["selection"] for view in spec["views"]}):
            views = [view for view in spec["views"] if view["variant"]["selection"] == preset]
            calibration = CALIBRATION_VIEWS[spec["target"]][preset]
            if calibration not in {view["name"] for view in views}:
                raise RuntimeError(f"arm {arm} preset {preset} does not carry its calibration view {calibration}")
            # the launch directory's basename names arm and preset, because the capture cache keys output paths by basename
            owners[f"{arm}__{preset}"] = arm
            requests[f"{arm}__{preset}"] = {
                "name": f"optics_{arm}_{preset}", "stage_path": spec["stage"], "views": views, "out_dir": RUN.dir("renders") / "launches" / f"{arm}__{preset}", "log_path": RUN.dir("logs") / f"capture_{arm}_{preset}.log",
                "width": WIDTH, "height": HEIGHT, "total_spp": spec["spp"], "knobs": K.values(), "exposure_mode": "fixed", "exposure_time_s": float(views[0]["exposure_time_s"]), "calibration_view": calibration,
                "annotators": ANNOTATORS, "timeout_s": CAPTURE_TIMEOUT_S, "cache": CACHE, "extra_flags": ["--variant-prim", VARIANT_PRIM, *(["--accumulate-total"] if spec.get("accumulate") else [])], "image": spec.get("image"),
            }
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
            report={"views": sum(launch.report.get("views", 0) for launch in launches), "launches": len(launches), "captures": [c for launch in launches for c in launch.report.get("captures", [])], "memory_peak": {"peak_delta_since_start_mib": max(float((launch.report.get("memory_peak") or {}).get("peak_delta_since_start_mib", float("nan"))) for launch in launches)}},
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
# ##### Anchor Accumulation
#
# The anchors render through `--accumulate-total`, so each view's sidecar reads back how many samples the renderer actually accumulated; the noise floor it sets is only an anchor floor when that count is the anchor's.

# %%
# read back every anchor view's accumulated samples
ANCHOR_SPP = TOTAL_SPP * ANCHOR_FACTOR
ANCHOR_ACCUMULATION = pd.DataFrame([{"arm": name, "view": view["name"], **{key: json.loads((RESULTS[name].out_dir / f"{view['name']}.sidecar.json").read_text(encoding="utf-8")).get("accumulation", {}).get(key) for key in ("requested_spp", "per_iteration_spp", "total_spp_limit", "clamp_spp_limit", "effective_spp")}}
                                    for name in ARMS if ARMS[name].get("accumulate") and name in RESULTS and RESULTS[name].ok for view in ARMS[name]["views"]])
ANCHOR_EFFECTIVE_SPP = int(ANCHOR_ACCUMULATION["effective_spp"].min()) if len(ANCHOR_ACCUMULATION) and ANCHOR_ACCUMULATION["effective_spp"].notna().all() else 0
ANCHOR_ACCUMULATION_PATH = RUN.write_text(RUN.dir("reports") / "anchor_accumulation.csv", ANCHOR_ACCUMULATION.to_csv(index=False), role="table")
display(ANCHOR_ACCUMULATION.head(8))
print(f"[ANCHOR samples] requested_spp={ANCHOR_SPP} effective_spp_min={ANCHOR_EFFECTIVE_SPP} views={len(ANCHOR_ACCUMULATION)} table={ANCHOR_ACCUMULATION_PATH.name}", flush=True)

# %% [markdown]
# ### 6.3 Buffers & Per-Class Statistics
#
# Every view of every arm must carry its sidecar and every requested buffer. The per-class pixel counts and linear-light means are computed on the device from the rgb and semantic buffers.

# %%
# load every view, check its buffers and compute per-class statistics on the device
SAMPLER.set_phase("statistics")
REQUIRED_BUFFERS = set(ANNOTATORS.split(","))
stat_rows, completeness, camera_drift = [], [], []
LUMA = {}
stage = report.start("STATISTICS", arms=len(ARMS), device=DEVICE)
for arm, spec in report.track(stage, list(ARMS.items()), total=len(ARMS)):
    out_dir = RESULTS[arm].out_dir
    for view in spec["views"]:
        loaded = renders.load_view(out_dir, view["name"])
        # the rendered camera must be the published camera, or the arms compare different pictures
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
            stat_rows.append({"arm": arm, "target": spec["target"], "render": f"{preset}/{name}", **row})
        weights = xp.asarray(np.array([0.2126, 0.7152, 0.0722], dtype=np.float32))
        LUMA[(arm, view["name"])] = (rgb_device[..., :3].astype(xp.float32) / 255.0) @ weights
if camera_drift:
    display(pd.DataFrame(camera_drift))
    raise RuntimeError(f"{len(camera_drift)} rendered views do not carry the published camera; the comparison would mix fields of view")
print(f"[CAMERA] views={len(completeness)} rendered with the published pose and lens")
STATS = pd.DataFrame(stat_rows)
COMPLETENESS = pd.DataFrame(completeness)
display(COMPLETENESS.groupby("arm", as_index=False).agg(views=("view", "count"), incomplete=("missing", lambda s: int((s != "").sum()))))
STATS_PATH = RUN.write_text(RUN.dir("reports") / "class_statistics.csv", STATS.to_csv(index=False), role="table")
stage.done("MEASURED", rows=len(STATS), views=len(COMPLETENESS), incomplete=int((COMPLETENESS["missing"] != "").sum()), table=STATS_PATH.name)

def arm_stats(arm: str) -> list[dict]:
    """The per-class rows of one arm in the shape the glare estimator reads."""
    return STATS[STATS["arm"] == arm][["render", "class", "pixels", "mean_linear", "mean_display"]].to_dict(orient="records")

# %% [markdown]
# ## 7. Noise Floor & Tolerance
#
# ### 7.1 Glare Strata For The Noise Arms
#
# The repeat and the anchor are each paired render by render against the v1 reference under the section 4 estimator. Their stratum medians are the render noise of the instrument; nothing from the v2 arm, the reproduction check or any release record has been compared yet.

# %%
# stratified paired statistics of the repeat and the anchor against the reference
SAMPLER.set_phase("noise_floor")
def strata_table(result: dict, label: str) -> pd.DataFrame:
    """The strata of one estimator result as rows labelled with the comparison."""
    return pd.DataFrame([{"comparison": label, **s} for s in result["strata"]])

GLARE_KW = {"unlit_floor": UNLIT_FLOOR, "min_group_pixels": GLARE_MIN_GROUP_PIXELS, "min_pairs_per_stratum": GLARE_MIN_PAIRS}
NOISE_REPEAT = glare.stratified_ratio_check(arm_stats("v1_repeat"), JWST_GROUPS, arm_stats("v1_reference"), tolerance_stops=GLARE_CURRENT_TOL_STOPS, **GLARE_KW)
NOISE_ANCHOR = glare.stratified_ratio_check(arm_stats("v1_anchor"), JWST_GROUPS, arm_stats("v1_reference"), tolerance_stops=GLARE_CURRENT_TOL_STOPS, **GLARE_KW)
NOISE_TABLE = pd.concat([strata_table(NOISE_REPEAT, "repeat_vs_reference"), strata_table(NOISE_ANCHOR, "anchor_vs_reference")], ignore_index=True)
display(NOISE_TABLE[["comparison", "stratum", "renders", "pairs", "measurable", "median_log2_diff", "reason"]])
REPEAT_IDENTICAL = all(p["log2_diff"] == 0.0 for p in NOISE_REPEAT["pairs"] if p["paired"])
print(f"[NOISE] repeat_pairs={sum(p['paired'] for p in NOISE_REPEAT['pairs'])} repeat_identical={REPEAT_IDENTICAL} anchor_pairs={sum(p['paired'] for p in NOISE_ANCHOR['pairs'])} strata_measurable={NOISE_ANCHOR['strata_measurable']}")

# %% [markdown]
# ### 7.2 Floor & Derived Tolerance
#
# Per measurable stratum and noise comparison, the floor is the larger of the absolute stratum median and the bootstrap standard error of that median over views, because a median of a few heavy-tailed paired differences can land near zero by chance while its sampling spread stays large. The stratum floor is the larger over the repeat and the anchor, and the tolerance is the preregistered multiple of the largest stratum floor. The tolerance record is written now, before the reproduction check, the v2 arm or any release record is read against it.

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
    "estimator": "stratified_paired_log2",
    "rule": "GLARE_TOL_NOISE_MULTIPLIER times the largest per-stratum floor; per noise comparison the floor is max(|stratum median|, bootstrap standard error of the stratum median over views), and the stratum floor is the larger over the repeat and the anchor against the v1 reference (protocol measured_optics_v2 section 5)",
    "floors_stops": FLOORS,
    "floor_parts": FLOOR_PARTS,
    "bootstrap_draws": GLARE_TOL_BOOTSTRAP_DRAWS,
    "bootstrap_seed": run.PROJECT_SEED,
    "multiplier": GLARE_TOL_MULTIPLIER,
    "tolerance_stops": TOLERANCE["tolerance_stops"],
    "worst_stratum": TOLERANCE["worst_stratum"],
    "repeat_identical": REPEAT_IDENTICAL,
    "unlit_floor_linear": UNLIT_FLOOR,
    "min_pairs_per_stratum": GLARE_MIN_PAIRS,
    "spp": TOTAL_SPP,
    "anchor_spp": TOTAL_SPP * ANCHOR_FACTOR,
    "previous_tolerance_stops": GLARE_CURRENT_TOL_STOPS,
    "written_utc": run.utc_stamp(),
    "run_mode": RUN_MODE,
}
TOLERANCE_PATH = RUN.write_json(RUN.dir("reports") / "glare_tolerance.json", TOLERANCE_RECORD, role="report")
NOISE_PATH = RUN.write_json(RUN.dir("reports") / "glare_noise_floor.json", {"repeat": NOISE_REPEAT, "anchor": NOISE_ANCHOR}, role="report")
display(pd.DataFrame([{"stratum": k, "floor_stops": v} for k, v in FLOORS.items()]))
stage.done("MEASURED", strata_with_floor=len(FLOORS), tolerance_stops=round(TOLERANCE["tolerance_stops"], 6), record=TOLERANCE_PATH.name)
print(f"[TOLERANCE] floors={ {k: round(v, 4) for k, v in FLOORS.items()} } multiplier={GLARE_TOL_MULTIPLIER} tolerance_stops={TOLERANCE['tolerance_stops']:.4f} worst={TOLERANCE['worst_stratum']} previous={GLARE_CURRENT_TOL_STOPS} record={TOLERANCE_PATH}")

# %% [markdown]
# ### 7.3 Reproduction Against The Certified Record
#
# Today's v1 reference, rendered from the published package in this run, is paired against the re-certified v1.1 record, which the release gate measured from the same package in a job of its own: that is the reproduction, across launches, under the derived tolerance. The sealed milestone record is paired beside it for the record: the stage its renders name under the container its milestone run recorded, the same stage under the current container (renderer drift), and the package against the record stage (the effect of the layers section 5.5 names). A miss is a finding for a baseline decision, never a reason to widen the tolerance.

# %%
# pair today's package render against the re-certified record, and report the sealed record's comparisons beside it
REPRO = glare.stratified_ratio_check(arm_stats("v1_reference"), JWST_GROUPS, RECERT_STATS, tolerance_stops=TOLERANCE["tolerance_stops"], **GLARE_KW)
SEALED_RECORD_STAGE = glare.stratified_ratio_check(arm_stats("record_stage"), JWST_GROUPS, BASELINE_STATS, tolerance_stops=TOLERANCE["tolerance_stops"], **GLARE_KW)
PACKAGE_VS_RECORD = glare.stratified_ratio_check(arm_stats("v1_reference"), JWST_GROUPS, BASELINE_STATS, tolerance_stops=TOLERANCE["tolerance_stops"], **GLARE_KW)
OMITTED_LAYER_EFFECT = glare.stratified_ratio_check(arm_stats("v1_reference"), JWST_GROUPS, arm_stats("record_stage_current"), tolerance_stops=TOLERANCE["tolerance_stops"], **GLARE_KW)
RENDERER_DRIFT = glare.stratified_ratio_check(arm_stats("record_stage_current"), JWST_GROUPS, arm_stats("record_stage"), tolerance_stops=TOLERANCE["tolerance_stops"], **GLARE_KW)
CURRENT_VS_RECORD = glare.stratified_ratio_check(arm_stats("record_stage_current"), JWST_GROUPS, BASELINE_STATS, tolerance_stops=TOLERANCE["tolerance_stops"], **GLARE_KW)
REPRO_TABLE = pd.concat([strata_table(REPRO, "package_vs_recertified"), strata_table(SEALED_RECORD_STAGE, "sealed_stage_record_renderer_vs_sealed"), strata_table(CURRENT_VS_RECORD, "sealed_stage_current_renderer_vs_sealed"), strata_table(RENDERER_DRIFT, "current_vs_record_renderer"), strata_table(PACKAGE_VS_RECORD, "package_vs_sealed"), strata_table(OMITTED_LAYER_EFFECT, "package_vs_sealed_stage")], ignore_index=True)
display(REPRO_TABLE[["comparison", "stratum", "renders", "pairs", "measurable", "median_log2_diff", "within_tol", "reason"]])
REPRO_PAIRS = pd.DataFrame(REPRO["pairs"])
display(REPRO_PAIRS[REPRO_PAIRS["paired"]][["render", "candidate_ratio", "baseline_ratio", "log2_diff"]])
def brief(result: dict) -> dict:
    """An estimator result without its per-pair rows."""
    return {k: v for k, v in result.items() if k != "pairs"}


REPRO_PATH = RUN.write_json(RUN.dir("reports") / "glare_reproduction.json", {**REPRO, "recertified_record": str(RECERTIFIED_RECORD), "recertified_sha256": run.sha256_file(RECERTIFIED_RECORD), "sealed": {"provenance": RECORD_PROVENANCE, "sealed_stage_record_renderer": brief(SEALED_RECORD_STAGE), "sealed_stage_current_renderer": brief(CURRENT_VS_RECORD), "renderer_drift": brief(RENDERER_DRIFT), "package_vs_sealed": brief(PACKAGE_VS_RECORD), "omitted_layer_effect": brief(OMITTED_LAYER_EFFECT)}}, role="report")
print(f"[REPRODUCTION] package_vs_recertified within_tol={REPRO['within_tol']} worst_stratum={REPRO['worst_stratum']} worst_log2={REPRO['log2_error']} tolerance={TOLERANCE['tolerance_stops']:.6f} sealed_stage_record_renderer_log2={SEALED_RECORD_STAGE['log2_error']} renderer_drift_log2={RENDERER_DRIFT['log2_error']} package_vs_sealed_log2={PACKAGE_VS_RECORD['log2_error']} omitted_layer_effect_log2={OMITTED_LAYER_EFFECT['log2_error']} record={REPRO_PATH}")

# %% [markdown]
# ### 7.4 Strata Figure
#
# Per-render gold-to-aluminium ratios of the reference by preset, and the paired differences of every comparison, against the derived tolerance.

# %%
# plot the per-render ratio spread and the paired differences against the tolerance
stage = report.start("STRATA FIGURE", comparisons=3, tolerance_stops=round(TOLERANCE["tolerance_stops"], 6))
fig, axes = plt.subplots(1, 2, figsize=(14, 4.6))
reference_means = glare.lit_group_means(arm_stats("v1_reference"), JWST_GROUPS, unlit_floor=UNLIT_FLOOR, min_group_pixels=GLARE_MIN_GROUP_PIXELS)
for index, stratum in enumerate(sorted({v["stratum"] for v in reference_means.values()})):
    lit_ratios = [v["ratio"] for v in reference_means.values() if v["stratum"] == stratum and v["lit"]]
    unlit_count = sum(1 for v in reference_means.values() if v["stratum"] == stratum and not v["lit"])
    axes[0].scatter(np.full(len(lit_ratios), index), np.log2(lit_ratios) if lit_ratios else [], s=40, color=figures.ACCENT)
    axes[0].text(index, axes[0].get_ylim()[0] if lit_ratios else 0, f"unlit {unlit_count}", ha="center", fontsize=8)
axes[0].set_xticks(range(len({v["stratum"] for v in reference_means.values()})))
axes[0].set_xticklabels(sorted({v["stratum"] for v in reference_means.values()}), rotation=15)
axes[0].set_ylabel("log2 gold / aluminium, per lit render")
axes[0].set_title("Between-view spread the pairing cancels")
for label, result in (("repeat", NOISE_REPEAT), ("anchor", NOISE_ANCHOR), ("recertified", REPRO), ("sealed stage", SEALED_RECORD_STAGE)):
    pairs = [p for p in result["pairs"] if p["paired"]]
    axes[1].scatter([p["stratum"] for p in pairs], [p["log2_diff"] for p in pairs], s=25, label=label, alpha=0.8)
axes[1].axhspan(-TOLERANCE["tolerance_stops"], TOLERANCE["tolerance_stops"], alpha=0.15, color=figures.ACCENT, label=f"derived tolerance {TOLERANCE['tolerance_stops']:.2e}")
axes[1].set_ylabel("paired log2 difference, candidate over baseline")
axes[1].set_title("Noise arms and the certified records, paired by render")
axes[1].legend(fontsize=8)
axes[1].grid(alpha=0.3)
fig.tight_layout()
FIGURE_STRATA = figures.publish(fig, RUN.dir("figures") / "glare_strata.png", subject="per-render glare ratios by preset and the paired differences of the noise arms, the re-certified record and the sealed record stage against the derived tolerance", sidecar={"tolerance": TOLERANCE_RECORD, "reproduction": {k: v for k, v in REPRO.items() if k != "pairs"}})
stage.done("MEASURED", figure=FIGURE_STRATA.name)
print(f"[FIGURE strata] path={FIGURE_STRATA}")

# %% [markdown]
# ## 8. V2 Comparison
#
# ### 8.1 Label Coverage
#
# A v2 render must label the pixels its v1 reference labels, class by class, or the comparison is measuring a geometry or label change rather than an optical one. A material change can flip a boundary pixel through the sampling sequence, so a coverage change counts only when its share of the class could move the class mean by a detectable fraction of the measured glare floor.

# %%
# compare per-class pixel coverage between the v2 arm and the v1 reference
SAMPLER.set_phase("v2_comparison")
def coverage_delta(arm: str, reference: str) -> pd.DataFrame:
    """Per render and class, the pixel count difference of an arm against its reference."""
    a = STATS[STATS["arm"] == arm].set_index(["render", "class"])["pixels"]
    b = STATS[STATS["arm"] == reference].set_index(["render", "class"])["pixels"]
    joined = pd.concat([a.rename("arm_pixels"), b.rename("reference_pixels")], axis=1).fillna(0).astype(int)
    joined["delta"] = joined["arm_pixels"] - joined["reference_pixels"]
    return joined.reset_index()

COVERAGE = coverage_delta("v2_detail", "v1_reference")
ROMAN_COVERAGE = coverage_delta("roman_v2_detail", "roman_v1_reference")
COVERAGE_CHANGED = int((COVERAGE["delta"] != 0).sum()) + int((ROMAN_COVERAGE["delta"] != 0).sum())
# a flipped pixel share below the relative glare floor over the detection ratio cannot reach a detectable class-mean change
COVERAGE_BOUND = (2.0 ** max(FLOORS.values()) - 1.0) / DETECT_RATIO
COVERAGE_ALL = pd.concat([COVERAGE.assign(target="jwst"), ROMAN_COVERAGE.assign(target="roman")], ignore_index=True)
COVERAGE_ALL["share"] = COVERAGE_ALL["delta"].abs() / COVERAGE_ALL["reference_pixels"].clip(lower=1)
COVERAGE_OVER = COVERAGE_ALL[COVERAGE_ALL["share"] > COVERAGE_BOUND]
display(COVERAGE_ALL[COVERAGE_ALL["delta"] != 0].head(20) if COVERAGE_CHANGED else pd.DataFrame([{"changed_rows": 0}]))
print(f"[COVERAGE] jwst_rows={len(COVERAGE)} roman_rows={len(ROMAN_COVERAGE)} changed_rows={COVERAGE_CHANGED} max_share={COVERAGE_ALL['share'].max():.3g} bound={COVERAGE_BOUND:.3g} rows_over_bound={len(COVERAGE_OVER)}")

# %% [markdown]
# ### 8.2 Per-Class Luminance Change Against The Floor
#
# The relative change of each class's mean linear luminance in every arm against the reference. The floor of each render and class is the larger change the repeat and the anchor show there, and a change counts as detected at the detection ratio over that floor.

# %%
# per-class relative change of every arm against the floor the noise arms set
def class_change(arm: str, reference: str, repeat: str, anchor: str) -> pd.DataFrame:
    """Relative change of each render-class mean against the reference, with the noise floor and the detection verdict."""
    def means(name: str) -> pd.Series:
        frame = STATS[STATS["arm"] == name].set_index(["render", "class"])["mean_linear"]
        return frame.astype(float)
    ref = means(reference)
    joined = pd.concat([means(arm).rename("arm"), ref.rename("reference"), means(repeat).rename("repeat"), means(anchor).rename("anchor")], axis=1, join="inner")
    joined = joined[joined["reference"] > UNLIT_FLOOR]
    joined["change"] = joined["arm"] / joined["reference"] - 1.0
    joined["floor"] = np.maximum((joined["repeat"] / joined["reference"] - 1.0).abs(), (joined["anchor"] / joined["reference"] - 1.0).abs())
    joined["detected"] = np.where(joined["floor"] > 0.0, joined["change"].abs() >= DETECT_RATIO * joined["floor"], joined["change"].abs() > 0.0)
    joined["floor_zero"] = joined["floor"] <= 0.0
    return joined.reset_index().assign(arm_name=arm)

CHANGE_ROWS = [class_change(arm, "v1_reference", "v1_repeat", "v1_anchor") for arm in ("v2_detail", "gold_roughness", "aluminium_roughness", "gold_alternate_table")]
CHANGE_ROWS.append(class_change("roman_v2_detail", "roman_v1_reference", "roman_v1_repeat", "roman_v1_anchor"))
CHANGES = pd.concat(CHANGE_ROWS, ignore_index=True)
CHANGE_SUMMARY = CHANGES.groupby(["arm_name", "class"], as_index=False).agg(renders=("render", "count"), median_change=("change", "median"), median_floor=("floor", "median"), detected=("detected", "sum"), floor_zero=("floor_zero", "sum"))
display(CHANGE_SUMMARY[CHANGE_SUMMARY["arm_name"] == "v2_detail"])
CHANGES_PATH = RUN.write_text(RUN.dir("reports") / "class_differences.csv", CHANGES.to_csv(index=False), role="table")
print(f"[CLASS CHANGE] rows={len(CHANGES)} detected={int(CHANGES['detected'].sum())} floor_zero_rows={int(CHANGES['floor_zero'].sum())} detect_ratio={DETECT_RATIO} table={CHANGES_PATH.name}")

# %% [markdown]
# ### 8.3 Per-View Image Difference On The Device
#
# Mean absolute luma difference and structural similarity of every arm against the reference, computed on the granted device and checked once against the host implementation in `src/dtlib/imagecompare.py`. The per-view floor follows the project rule: the repeat spread unless the repeat is identical, then the anchor residual.

# %%
# device image metrics with a host cross-check and the per-view detection verdict
def device_ssim(a: object, b: object, sigma: float = 1.5, truncate: float = 3.5, k1: float = 0.01, k2: float = 0.03) -> float:
    """Structural similarity on luma with the same Gaussian window as the host implementation."""
    filt = (lambda x: cp_ndimage.gaussian_filter(x, sigma=sigma, truncate=truncate, mode="reflect")) if DEVICE else (lambda x: imagecompare.gaussian_filter(x, sigma=sigma, truncate=truncate, mode="reflect"))
    c1, c2 = k1**2, k2**2
    mu_a, mu_b = filt(a), filt(b)
    var_a, var_b, cov = filt(a * a) - mu_a * mu_a, filt(b * b) - mu_b * mu_b, filt(a * b) - mu_a * mu_b
    return float((((2 * mu_a * mu_b + c1) * (2 * cov + c2)) / ((mu_a * mu_a + mu_b * mu_b + c1) * (var_a + var_b + c2))).mean())

def view_metrics(arm: str, reference: str) -> list[dict]:
    """Device MAD and SSIM of every shared view of an arm against its reference."""
    out = []
    for (name_arm, view), luma in LUMA.items():
        if name_arm != arm or (reference, view) not in LUMA:
            continue
        ref = LUMA[(reference, view)]
        out.append({"arm": arm, "view": view, "mad": float(xp.abs(luma - ref).mean()), "ssim": device_ssim(luma, ref)})
    return out

first_view = ARMS["v1_reference"]["views"][0]["name"]
host_a, host_b = (np.asarray(renders.load_view(RESULTS[a].out_dir, first_view)["arrays"]["rgb"]) for a in ("v2_detail", "v1_reference"))
CROSS_CHECK = {"view": first_view, "device_mad": view_metrics("v2_detail", "v1_reference")[0]["mad"], "host_mad": imagecompare.mad(host_a, host_b), "device_ssim": device_ssim(LUMA[("v2_detail", first_view)], LUMA[("v1_reference", first_view)]), "host_ssim": imagecompare.ssim(host_a, host_b)}
VIEW_PAIRS = (("v1_repeat", "v1_reference"), ("v1_anchor", "v1_reference"), ("v2_detail", "v1_reference"), ("gold_roughness", "v1_reference"), ("aluminium_roughness", "v1_reference"), ("gold_alternate_table", "v1_reference"), ("roman_v1_repeat", "roman_v1_reference"), ("roman_v1_anchor", "roman_v1_reference"), ("roman_v2_detail", "roman_v1_reference"))
VIEW_ROWS = []
stage = report.start("VIEW METRICS", comparisons=len(VIEW_PAIRS), device=DEVICE)
for arm, reference in report.track(stage, VIEW_PAIRS, total=len(VIEW_PAIRS)):
    VIEW_ROWS.extend(view_metrics(arm, reference))
VIEWS_METRICS = pd.DataFrame(VIEW_ROWS)
def view_floor(prefix: str) -> pd.Series:
    """The per-view floor: repeat MAD unless zero, then the anchor MAD."""
    repeat = VIEWS_METRICS[VIEWS_METRICS["arm"] == f"{prefix}v1_repeat"].set_index("view")["mad"]
    anchor = VIEWS_METRICS[VIEWS_METRICS["arm"] == f"{prefix}v1_anchor"].set_index("view")["mad"]
    return repeat.where(repeat > 0.0, anchor)
# JWST and Roman share preset and view names, so the floor is keyed by target and view together
VIEWS_METRICS["target"] = np.where(VIEWS_METRICS["arm"].str.startswith("roman_"), "roman", "jwst")
FLOOR_FRAME = pd.concat([view_floor(prefix).rename("floor").reset_index().assign(target=target) for prefix, target in (("", "jwst"), ("roman_", "roman"))], ignore_index=True)
VIEWS_METRICS = VIEWS_METRICS.merge(FLOOR_FRAME, on=["target", "view"], how="left", validate="many_to_one")
VIEWS_METRICS["ratio"] = VIEWS_METRICS["mad"] / VIEWS_METRICS["floor"]
VIEWS_METRICS["detected"] = VIEWS_METRICS["ratio"] >= DETECT_RATIO
display(VIEWS_METRICS.groupby("arm", as_index=False).agg(views=("view", "count"), median_mad=("mad", "median"), median_ssim=("ssim", "median"), median_ratio=("ratio", "median"), detected=("detected", "sum")))
VIEWS_PATH = RUN.write_text(RUN.dir("reports") / "view_differences.csv", VIEWS_METRICS.to_csv(index=False), role="table")
stage.done("MEASURED", rows=len(VIEWS_METRICS), detected=int(VIEWS_METRICS["detected"].sum()), table=VIEWS_PATH.name)
print(f"[VIEW METRICS] rows={len(VIEWS_METRICS)} cross_check={ {k: (round(v, 8) if isinstance(v, float) else v) for k, v in CROSS_CHECK.items()} } table={VIEWS_PATH.name}")

# %% [markdown]
# ### 8.4 V1, V2 & Difference Montage
#
# Three views per row: the v1 reference, the v2 render and their absolute luma difference, for the views with the largest v2 difference.

# %%
# montage of the views the v2 layer changed most
top = VIEWS_METRICS[VIEWS_METRICS["arm"] == "v2_detail"].sort_values("mad", ascending=False).head(3)["view"].tolist()
stage = report.start("MONTAGE", views=len(top))
fig, axes = plt.subplots(len(top), 3, figsize=(15, 3.1 * len(top)), squeeze=False)
for row, view in report.track(stage, list(enumerate(top)), total=len(top)):
    v1 = renders.load_view(RESULTS["v1_reference"].out_dir, view)["arrays"]["rgb"][..., :3]
    v2 = renders.load_view(RESULTS["v2_detail"].out_dir, view)["arrays"]["rgb"][..., :3]
    diff = np.abs(imagecompare.luma(v2) - imagecompare.luma(v1))
    for col, (image, title) in enumerate(((v1, f"v1 {view}"), (v2, "v2 detail"), (diff, f"|luma diff| max {diff.max():.3f}"))):
        axes[row][col].imshow(image, cmap="magma" if col == 2 else None)
        axes[row][col].set_title(title, fontsize=8)
        axes[row][col].axis("off")
fig.tight_layout()
FIGURE_MONTAGE = figures.publish(fig, RUN.dir("figures") / "v2_montage.png", subject="v1 reference, v2 detail and absolute luma difference for the three views the v2 layer changed most", sidecar={"views": top, "metrics": VIEWS_METRICS[VIEWS_METRICS["view"].isin(top)].to_dict(orient="records")})
stage.done("MEASURED", figure=FIGURE_MONTAGE.name)
print(f"[FIGURE montage] path={FIGURE_MONTAGE} views={top}")

# %% [markdown]
# ### 8.5 Glare Under V2
#
# The v2 arm paired against the v1 reference under the derived tolerance. A v2 layer that moves the glare ratio beyond the tolerance would need a new certified baseline if it were included.

# %%
# glare of the v2 arm against the reference under the derived tolerance
V2_GLARE = glare.stratified_ratio_check(arm_stats("v2_detail"), JWST_GROUPS, arm_stats("v1_reference"), tolerance_stops=TOLERANCE["tolerance_stops"], **GLARE_KW)
display(strata_table(V2_GLARE, "v2_vs_reference")[["stratum", "pairs", "measurable", "median_log2_diff", "within_tol"]])
print(f"[V2 GLARE] within_tol={V2_GLARE['within_tol']} worst={V2_GLARE['worst_stratum']} log2={V2_GLARE['log2_error']} tolerance={TOLERANCE['tolerance_stops']:.4f}")

# %% [markdown]
# ## 9. Context Gap & Sensitivity
#
# ### 9.1 Reflectance Context Ratio By Arm
#
# The diffuse reflectance ratio the release gate reports as context, measured on the reference and on each sensitivity arm. An arm that changes only a roughness assumption and moves the context ratio by stops shows that the gap is set by specular geometry and roughness, not by the measured constants.

# %%
# reflectance context ratio and stratified glare change for each sensitivity arm
LIBRARY = pd.DataFrame(json.loads(Path(JWST_SPEC["release_stage"]).with_name("material_library_v1.json").read_text(encoding="utf-8"))["materials"])
EXPECTED_CONTEXT = float(LIBRARY[LIBRARY["applies_to_class"].isin(GLARE_NUMERATOR)]["reflectance"].mean() / LIBRARY[LIBRARY["applies_to_class"].isin(GLARE_DENOMINATOR)]["reflectance"].mean())
SENSITIVITY_ROWS = []
CONTEXT_ARMS = ("v1_reference", "v1_repeat", "v1_anchor", "gold_roughness", "aluminium_roughness", "gold_alternate_table", "v2_detail")
stage = report.start("CONTEXT", arms=len(CONTEXT_ARMS), presets=",".join(SENSITIVITY_PRESETS))
for arm in report.track(stage, CONTEXT_ARMS, total=len(CONTEXT_ARMS)):
    rows_arm = [r for r in arm_stats(arm) if r["render"].split("/")[0] in SENSITIVITY_PRESETS]
    context = glare.reflectance_ratio_check(rows_arm, JWST_GROUPS, EXPECTED_CONTEXT, tolerance_stops=GLARE_CURRENT_TOL_STOPS)
    paired = glare.stratified_ratio_check(rows_arm, JWST_GROUPS, [r for r in arm_stats("v1_reference") if r["render"].split("/")[0] in SENSITIVITY_PRESETS], tolerance_stops=TOLERANCE["tolerance_stops"], **GLARE_KW)
    SENSITIVITY_ROWS.append({"arm": arm, "context_measured": context["measured"], "context_expected": EXPECTED_CONTEXT, "context_log2": context["log2_error"], **{f"paired_{s['stratum']}": s["median_log2_diff"] for s in paired["strata"]}})
SENSITIVITY = pd.DataFrame(SENSITIVITY_ROWS)
display(SENSITIVITY)
SENSITIVITY_PATH = RUN.write_text(RUN.dir("reports") / "sensitivity.csv", SENSITIVITY.to_csv(index=False), role="table")
stage.done("MEASURED", arms=len(SENSITIVITY), table=SENSITIVITY_PATH.name)
print(f"[CONTEXT] expected={EXPECTED_CONTEXT:.4f} " + " ".join(f"{r.arm}:{r.context_log2:+.3f}" for r in SENSITIVITY.itertuples() if r.context_log2 is not None) + f" table={SENSITIVITY_PATH.name}")

# %% [markdown]
# ## 10. Roman
#
# ### 10.1 Roman Floor & V2 Glare
#
# The same estimator on the Roman preset: the repeat and anchor floors, and the protected-silver arm against the reference.

# %%
# Roman noise strata and the silver coating arm
ROMAN_REPEAT = glare.stratified_ratio_check(arm_stats("roman_v1_repeat"), ROMAN_GROUPS, arm_stats("roman_v1_reference"), tolerance_stops=GLARE_CURRENT_TOL_STOPS, **GLARE_KW)
ROMAN_ANCHOR = glare.stratified_ratio_check(arm_stats("roman_v1_anchor"), ROMAN_GROUPS, arm_stats("roman_v1_reference"), tolerance_stops=GLARE_CURRENT_TOL_STOPS, **GLARE_KW)
ROMAN_V2_GLARE = glare.stratified_ratio_check(arm_stats("roman_v2_detail"), ROMAN_GROUPS, arm_stats("roman_v1_reference"), tolerance_stops=TOLERANCE["tolerance_stops"], **GLARE_KW)
ROMAN_TABLE = pd.concat([strata_table(ROMAN_REPEAT, "repeat_vs_reference"), strata_table(ROMAN_ANCHOR, "anchor_vs_reference"), strata_table(ROMAN_V2_GLARE, "v2_vs_reference")], ignore_index=True)
display(ROMAN_TABLE[["comparison", "stratum", "pairs", "measurable", "median_log2_diff", "reason"]])
ROMAN_PATH = RUN.write_json(RUN.dir("reports") / "roman_glare.json", {"repeat": ROMAN_REPEAT, "anchor": ROMAN_ANCHOR, "v2": ROMAN_V2_GLARE}, role="report")
print(f"[ROMAN] measurable={ROMAN_ANCHOR['strata_measurable']} repeat_worst={ROMAN_REPEAT['log2_error']} anchor_worst={ROMAN_ANCHOR['log2_error']} v2_worst={ROMAN_V2_GLARE['log2_error']} record={ROMAN_PATH.name}")

# %% [markdown]
# ## 11. Cost
#
# ### 11.1 Seconds Per Frame & Peak Memory By Arm
#
# Read from each arm's capture report, so the v2 cost is measured on the same device and view set as the reference.

# %%
# render cost per arm from the capture reports
SAMPLER.set_phase("cost")
COST = pd.DataFrame([{
    "arm": arm,
    "views": len(res.report.get("captures", [])),
    "spp": ARMS[arm]["spp"],
    "s_per_frame_median": float(np.median([c["timing"]["view_total_s"] for c in res.report["captures"]])),
    "peak_delta_mib": float((res.report.get("memory_peak") or {}).get("peak_delta_since_start_mib", float("nan"))),
    "capture_elapsed_s": round(res.elapsed_s, 1),
} for arm, res in RESULTS.items()])
COST["cost_vs_reference"] = COST["s_per_frame_median"] / float(COST.loc[COST["arm"] == "v1_reference", "s_per_frame_median"].iloc[0])
display(COST)
COST_PATH = RUN.write_text(RUN.dir("reports") / "cost.csv", COST.to_csv(index=False), role="table")
fig, ax = plt.subplots(figsize=(11, 3.8))
ax.barh(COST["arm"], COST["s_per_frame_median"], color=figures.ACCENT)
ax.set_xlabel("seconds per delivered frame, median")
ax.set_title("Render cost by arm on the granted device")
ax.grid(alpha=0.3, axis="x")
fig.tight_layout()
FIGURE_COST = figures.publish(fig, RUN.dir("figures") / "cost.png", subject="median seconds per delivered frame for every arm", sidecar={"cost": COST.to_dict(orient="records")})
print(f"[COST] v2_vs_reference={float(COST.loc[COST['arm'] == 'v2_detail', 'cost_vs_reference'].iloc[0]):.3f} anchor_vs_reference={float(COST.loc[COST['arm'] == 'v1_anchor', 'cost_vs_reference'].iloc[0]):.3f} table={COST_PATH.name} figure={FIGURE_COST.name}")

# %% [markdown]
# ## 12. Acceptance & Close-Out
#
# ### 12.1 Inclusion Record
#
# The run proposes; the delivery owner decides. The record states what the v2 layer changed over the floor, what it costs, which parameters are assumptions, and whether it would move the certified glare baseline.

# %%
# write the proposed inclusion record from the measured facts
V2_CLASS = CHANGE_SUMMARY[CHANGE_SUMMARY["arm_name"] == "v2_detail"]
INCLUSION = {
    "schema": "measured_optics_inclusion_v1",
    "run_id": RUN.run_id,
    "attempt": ATTEMPT["attempt_id"],
    "decision": "pending_owner",
    "decision_rule": "the benchmark material changes only by the delivery owner's recorded decision (G1-11S card)",
    "v2_layers": {"jwst": str(JWST_V2_LAYER), "roman": str(ROMAN_V2_LAYER)},
    "classes_changed_over_floor": V2_CLASS[V2_CLASS["detected"] > 0][["class", "detected", "renders", "median_change"]].to_dict(orient="records"),
    "coverage_changed_rows": COVERAGE_CHANGED,
    "glare_v2_within_derived_tolerance": V2_GLARE["within_tol"],
    "glare_v2_worst_log2": V2_GLARE["log2_error"],
    "cost_v2_vs_reference": float(COST.loc[COST["arm"] == "v2_detail", "cost_vs_reference"].iloc[0]),
    "scale_limited_families": [r.family for r in SCALE_TABLE.itertuples() if r.period_scale_limited],
    "design_assumptions": PARAMETERS[PARAMETERS["basis"] == "design_assumption"][["target", "family", "parameter", "value"]].to_dict(orient="records"),
    "half_space": HALF_SPACE.to_dict(orient="records"),
}
INCLUSION_PATH = RUN.write_json(RUN.dir("reports") / "inclusion_record.json", INCLUSION, role="report")
display(pd.DataFrame([{k: v for k, v in INCLUSION.items() if not isinstance(v, (list, dict))}]).T.rename(columns={0: "value"}))
print(f"[INCLUSION] decision={INCLUSION['decision']} classes_over_floor={len(INCLUSION['classes_changed_over_floor'])} coverage_changed={COVERAGE_CHANGED} glare_within={V2_GLARE['within_tol']} cost={INCLUSION['cost_v2_vs_reference']:.3f} record={INCLUSION_PATH}")

# %% [markdown]
# ### 12.2 Acceptance Sheet
#
# The protocol's acceptance criteria, each decided by a measurement above.

# %%
# record every acceptance criterion against its measurement
TOLERANCE_WRITTEN_BEFORE = TOLERANCE_PATH.stat().st_mtime <= REPRO_PATH.stat().st_mtime
ACCEPT.record("MO-01", "Every render of every arm carries its sidecar and every requested buffer", passed=bool(len(COMPLETENESS)) and bool((COMPLETENESS["missing"] == "").all()), measured=f"views={len(COMPLETENESS)} incomplete={int((COMPLETENESS['missing'] != '').sum())}", evidence=str(STATS_PATH))
ACCEPT.record("MO-02", "Every v2 override resolves through composition and no v2 per-class coverage change is large enough to move a class mean by a detectable fraction of the glare floor", passed=bool(JWST_VERIFY["resolved"].all()) and all(r["resolved"] for r in ROMAN_VERIFY) and len(COVERAGE_OVER) == 0, measured=f"jwst_resolved={int(JWST_VERIFY['resolved'].sum())}/{len(JWST_VERIFY)} roman_resolved={sum(r['resolved'] for r in ROMAN_VERIFY)}/{len(ROMAN_VERIFY)} coverage_changed_rows={COVERAGE_CHANGED} max_share={COVERAGE_ALL['share'].max():.3g} bound={COVERAGE_BOUND:.3g} rows_over_bound={len(COVERAGE_OVER)}", evidence=str(JWST_V2_LAYER))
ACCEPT.record("MO-03", "The glare noise floor is measured and the derived tolerance is recorded before any comparison uses it", passed=bool(FLOORS) and TOLERANCE_WRITTEN_BEFORE, measured=f"floors={ {k: round(v, 5) for k, v in FLOORS.items()} } tolerance={TOLERANCE['tolerance_stops']:.5f} written_before_reproduction={TOLERANCE_WRITTEN_BEFORE}", evidence=str(TOLERANCE_PATH))
ACCEPT.record("MO-04", "Today's render of the published v1.1 package reproduces the re-certified glare record, measured from the same package in a job of its own, within the derived tolerance", passed=REPRO["within_tol"], measured=f"worst_stratum={REPRO['worst_stratum']} worst_log2={REPRO['log2_error']} tolerance={TOLERANCE['tolerance_stops']:.6f} strata_measurable={REPRO['strata_measurable']} recertified_image={RECERT['ratio'].get('image')} sealed_stage_record_renderer_log2={SEALED_RECORD_STAGE['log2_error']} renderer_drift_log2={RENDERER_DRIFT['log2_error']} package_vs_sealed_log2={PACKAGE_VS_RECORD['log2_error']}", evidence=str(REPRO_PATH))
ACCEPT.record("MO-05", "Every reported detected difference reaches the detection ratio over its measured floor", passed=bool((CHANGES.loc[CHANGES["detected"] & ~CHANGES["floor_zero"], "change"].abs() >= DETECT_RATIO * CHANGES.loc[CHANGES["detected"] & ~CHANGES["floor_zero"], "floor"]).all()), measured=f"detected_class_rows={int(CHANGES['detected'].sum())} floor_zero_rows={int(CHANGES['floor_zero'].sum())} detect_ratio={DETECT_RATIO}", evidence=str(CHANGES_PATH))
ACCEPT.record("MO-06", "The bare-metal coating colour reproduces the colour the v1 library authored from the same table", passed=max(BARE_RESIDUAL.values()) <= 1e-4, measured=f"residual={ {k: f'{v:.2e}' for k, v in BARE_RESIDUAL.items()} }", evidence=str(COATINGS_PATH))
ACCEPT.record("MO-08", "Every anchor view accumulates the anchor's requested samples, as the renderer reads it back", passed=bool(len(ANCHOR_ACCUMULATION)) and ANCHOR_EFFECTIVE_SPP >= ANCHOR_SPP, measured=f"requested_spp={ANCHOR_SPP} effective_spp_min={ANCHOR_EFFECTIVE_SPP} views={len(ANCHOR_ACCUMULATION)}", evidence="reports/anchor_accumulation.csv")
ACCEPT.record("MO-07", "The run writes a proposed inclusion record for the delivery owner's decision", passed=INCLUSION_PATH.is_file(), measured=f"decision={INCLUSION['decision']}", evidence=str(INCLUSION_PATH))
display(ACCEPT.frame())
ACCEPT_PATH = RUN.write_json(RUN.dir("reports") / "acceptance.json", ACCEPT.payload(), role="report")
print(f"[ACCEPTANCE] green={ACCEPT.green} counts={ACCEPT.counts} sheet={ACCEPT_PATH}")

# %% [markdown]
# ### 12.3 Compute Used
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
# ### 12.4 Close-Out
#
# The headline numbers and the artifact paths a restart or a reviewer needs.

# %%
# close the run with the headline numbers and artifact paths
ELAPSED_S = time.perf_counter() - NOTEBOOK_STARTED
SUMMARY = {
    **RUN.identity(),
    "attempt": ATTEMPT["attempt_id"],
    "protocol_sha256": ATTEMPT["protocol_sha256"],
    "arms": len(ARMS),
    "frames": int(PLAN["views"].sum()),
    "tolerance_stops": TOLERANCE["tolerance_stops"],
    "floors_stops": FLOORS,
    "reproduction_within_tol": REPRO["within_tol"],
    "reproduction_worst_log2": REPRO["log2_error"],
    "record_stage_omits": RECORD_OMITTED,
    "package_vs_record_log2": PACKAGE_VS_RECORD["log2_error"],
    "omitted_layer_effect_log2": OMITTED_LAYER_EFFECT["log2_error"],
    "renderer_drift_log2": RENDERER_DRIFT["log2_error"],
    "sealed_stage_record_renderer_log2": SEALED_RECORD_STAGE["log2_error"],
    "recertified_record": str(RECERTIFIED_RECORD),
    "record_image": RECORD_IMAGE_IDENTITY,
    "v2_glare_within_tol": V2_GLARE["within_tol"],
    "acceptance_green": ACCEPT.green,
    "acceptance_counts": ACCEPT.counts,
    "device_uuid": GRANTED.device_uuids[0] if GRANTED.device_uuids else "absent",
    "peak_gpu_mib_sampled": round(SAMPLER.peak_gpu_mib(), 1),
    "elapsed_s": round(ELAPSED_S, 1),
}
SUMMARY_PATH = RUN.write_json(RUN.dir("reports") / "run_summary.json", SUMMARY, role="report")
display(pd.DataFrame([SUMMARY]).T.rename(columns={0: "value"}))
print(f"[CLOSE artifacts] tolerance={TOLERANCE_PATH} noise={NOISE_PATH} reproduction={REPRO_PATH} inclusion={INCLUSION_PATH} coatings={COATINGS_PATH} changes={CHANGES_PATH} views={VIEWS_PATH} cost={COST_PATH} layers={JWST_V2_LAYER},{ROMAN_V2_LAYER}")
print(f"[{EXPERIMENT} done] green={ACCEPT.green} tolerance_stops={TOLERANCE['tolerance_stops']:.5f} reproduction_within={REPRO['within_tol']} artifacts={len(RUN.artifacts)} root={RUN.root} elapsed_s={ELAPSED_S:,.1f}")
