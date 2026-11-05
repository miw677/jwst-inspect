# %% [markdown]
# # Roman Commissioning Model V1
#
# Scene reconstruction study, experiment `roman_commissioning_model_v1`, protocol `research/studies/scene_reconstruction/protocols/roman_commissioning_model_v1.md`, task cards G1-25 and G1-28.
#
# NASA's commissioning page hosts a newer Roman model than the 2015 outreach model every earlier Roman version was rebuilt from. This notebook converts it to OpenUSD through the Omniverse Asset Converter without editing its geometry, measures it against the cited 2026 mission state, assembles a layered reference scene (geometry, technical metadata, flight state), matches its silhouette against NASA's February 2026 final-configuration animation, renders it beside every earlier Roman version through shared cameras, and records two orbit loops.

# %% [markdown]
# ## Contents
#
# - [1. Setup & Provenance](#1-setup--provenance)
# - [2. Parameters](#2-parameters)
# - [3. Sources & Mission State](#3-sources--mission-state)
# - [4. Conversion & Material Fidelity](#4-conversion--material-fidelity)
# - [5. Census, Scale & Alignment](#5-census-scale--alignment)
# - [6. Layers](#6-layers)
# - [7. Package Assembly](#7-package-assembly)
# - [8. Final Configuration Match](#8-final-configuration-match)
# - [9. Comparison Stills](#9-comparison-stills)
# - [10. Orbit Loops](#10-orbit-loops)
# - [11. Acceptance & Close-Out](#11-acceptance--close-out)

# %% [markdown]
# ## 1. Setup & Provenance
#
# ### 1.1 Imports & Environment

# %%
# imports, each with its role
import csv  # raw manifest rows
import html  # text of the cited page snapshots
import json  # reports and sidecars
import os  # knobs and links
import platform  # environment report
import re  # quote normalisation and record parsing
import shutil  # package assembly copies
import subprocess  # comparison and orbit tools inside the allocation
import sys  # interpreter path for the tools
import time  # wall-clock bookends
from datetime import UTC, datetime  # epochs and stamps
from pathlib import Path  # paths

import cupy as cp  # GPU silhouette rasteriser and image composites
import matplotlib.pyplot as plt  # figures
import numpy as np  # geometry algebra
import pandas as pd  # tables
import yaml  # configuration files
from IPython.display import Image as DisplayImage  # inline figures from disk
from IPython.display import display  # tables
from PIL import Image, ImageDraw, ImageFont  # frames, composites and their label bars
from pxr import Sdf, Usd, UsdGeom, UsdShade  # OpenUSD inspection
from tqdm.auto import tqdm  # progress for multi-step loops

import dtlib
from dtlib import acceptance, allocation, cache, candidate, config, container, figures, flightstate, gltf_inventory, kitcontract, lookdev, mlflow_run, perf, publication, renderstage, report, run, silhouette, spectral, telemetry
from dtlib import roman_commissioning as rc

NOTEBOOK_STARTED = time.perf_counter()
EXPERIMENT = "roman_commissioning_model_v1"
STUDY = "scene_reconstruction"
TEAM_ROOT = Path(dtlib.__file__).resolve().parents[2]
TARGET = "roman"
report.defined("ENV", experiment=EXPERIMENT, study=STUDY, python=platform.python_version(), executable=sys.executable, platform=platform.platform(terse=True), numpy=np.__version__, pandas=pd.__version__, cupy=cp.__version__, usd=".".join(str(v) for v in Usd.GetVersion()), team_root=TEAM_ROOT)

# %% [markdown]
# ### 1.2 Allocation & Attempt Binding
#
# Conversion, renders and the silhouette rasteriser run on the granted device, so the cell asserts a GPU grant, binds the run to the attempt allocated for this experiment, and seeds every seeded library from the project seed.

# %%
# assert the GPU grant, bind the attempt, and seed
GRANTED = allocation.detect()
if not GRANTED.job_id or not GRANTED.device_uuids:
    raise RuntimeError(f"this notebook needs a GPU grant inside a Slurm job; detected job={GRANTED.job_id or 'absent'} devices={GRANTED.device_uuids}")
ATTEMPT_ROOT = Path(os.environ["DT_ATTEMPT_ROOT"])
ATTEMPT = json.loads((ATTEMPT_ROOT / "attempt.json").read_text(encoding="utf-8"))
if ATTEMPT["experiment"] != EXPERIMENT:
    raise ValueError(f"attempt {ATTEMPT['attempt_id']} was allocated for {ATTEMPT['experiment']}, not {EXPERIMENT}")
WORKSPACE = ATTEMPT_ROOT / "outputs"
SEEDED = run.seed_everything()
cp.random.seed(run.PROJECT_SEED)
GIT = run.git_identity(TEAM_ROOT)
DEVICE = cp.cuda.runtime.getDeviceProperties(0)
report.defined("ATTEMPT", attempt=ATTEMPT["attempt_id"], protocol_sha256=ATTEMPT["protocol_sha256"][:16], job=GRANTED.job_id, devices=",".join(GRANTED.device_uuids), device=DEVICE["name"].decode(), vram_gib=round(DEVICE["totalGlobalMem"] / 2**30, 1), budget_gib=round(GRANTED.budget_mib / 1024, 1), seed=run.PROJECT_SEED, seeded=",".join(f"{k}:{v}" for k, v in SEEDED.items()), code_commit=GIT["commit"][:12], worktree=GIT["state"])

# %% [markdown]
# ## 2. Parameters
#
# Every tunable resolves from the layered configuration and the environment, then freezes: source locations, the scale rule and tolerance, the nominal attitude, the silhouette search, and the render and loop settings. Test mode keeps every code path with fewer frames and samples.

# %%
# resolve every parameter from the layered config, then freeze the registry
LAYERS = [TEAM_ROOT / "config/common/pipeline.yaml", TEAM_ROOT / f"config/targets/{TARGET}/target.yaml", TEAM_ROOT / f"config/experiments/{EXPERIMENT}.yaml"]
K = config.Registry(EXPERIMENT, LAYERS)
RUNS_ROOT = K("RUNS_ROOT", WORKSPACE / "runs", config.as_path)
RAW_ROOT = K("ROMAN_RAW_ROOT", Path("/data/shared/raw"), config.as_path, note="the installed raw tree; an intake root is accepted in test mode only")
SOURCES_FILE = K("ROMAN_SOURCES", TEAM_ROOT / "config/targets/roman/commissioning_sources.yaml", config.as_path)
MISSION_STATE_FILE = K("ROMAN_MISSION_STATE", TEAM_ROOT / "config/targets/roman/mission_state_2026.yaml", config.as_path)
MODEL_FILE = K("ROMAN_COMMISSIONING_MODEL", TEAM_ROOT / "config/targets/roman/commissioning_model.yaml", config.as_path)
SOLAR_SPECTRUM_CSV = K("SOLAR_SPECTRUM_CSV", Path("/data/shared/raw/env_lighting/solar/tsis1_hsrs.csv"), config.as_path)
STARMAP = K("ROMAN_STARMAP", Path("/data/shared/raw/env_lighting/starmaps/starmap_2020_16k.exr"), config.as_path)
CIE_CMF_CSV = K("CIE_CMF_CSV", TEAM_ROOT / "data/cie/CIE_xyz_1931_2deg.csv", config.as_path)
ENVIRONMENT_BAND_NM = (K("ENVIRONMENT_BAND_NM_LOW", 400.0, float, units="nm"), K("ENVIRONMENT_BAND_NM_HIGH", 700.0, float, units="nm"))
SUN_ANGULAR_DIAMETER_DEG = K("SUN_ANGULAR_DIAMETER_DEG", 0.53, float, units="deg")
AU_IN_METRES = K("AU_IN_METRES", 149597870700.0, float, units="m")
EARTH_SUN_MASS_RATIO = K("ROMAN_EARTH_MOON_SUN_MASS_RATIO", 3.0404e-6, float, note="(Earth plus Moon) over Sun mass ratio for the collinear L2 distance")
PACKAGE_NAME = K("ROMAN_PACKAGE_NAME", "roman_reference_model_v1")
SCALE_RULE = K("ROMAN_SCALE_RULE", "median", valid="median|anchor", note="median of the fit references' implied scales, or the anchor reference alone")
SCALE_ANCHOR = K("ROMAN_SCALE_ANCHOR", "primary_mirror_diameter")
SCALE_TOLERANCE = K("ROMAN_SCALE_TOLERANCE", 0.05, float, units="fraction")
SCALE_MIN_FIT_SHARE = K("ROMAN_SCALE_MIN_FIT_SHARE", 0.75, float, units="fraction", note="share of fit references that must sit within tolerance at the adopted scale")
AXIS_SNAP_DEG = K("ROMAN_AXIS_SNAP_DEG", 1.0, float, units="deg")
WELD_DECIMALS = K("ROMAN_WELD_DECIMALS", 4, int)
PANEL_GAP_MARGIN = K("ROMAN_PANEL_GAP_MARGIN", 0.25, float, note="a panel boundary is a step between cell centres longer than the cell pitch plus this many cell sizes")
CONVERTER_FACTOR_TOLERANCE = K("ROMAN_CONVERTER_FACTOR_TOLERANCE", 1e-4, float, units="fraction")
CENTRE_TOLERANCE_M = K("ROMAN_CENTRE_TOLERANCE_M", 1e-3, float, units="m")
NOMINAL_PITCH_DEG = K("ROMAN_NOMINAL_PITCH_DEG", 0.0, float, units="deg", note="Sun pitch from the sun-shield normal toward the boresight; 0 is the centre of the field of regard")
NOMINAL_REFERENCE = K("ROMAN_NOMINAL_REFERENCE", "0,0,1", config.as_float_list, note="inertial direction (J2000 ecliptic) the boresight leans toward in the nominal attitude; ecliptic north by default")
EPOCH_UTC = K("ROMAN_EPOCH_UTC", "", note="default Sun epoch; empty selects the last tracking-based sample")
STAR_DISPLAY_GAIN = K("ROMAN_STAR_DISPLAY_GAIN", 1.0e5, float, note="display-only star gain for the space loop, so the background reads at a sunlit exposure; not a radiometric value")
RAW_IMPORT_TIMEOUT_S = K("RAW_IMPORT_TIMEOUT_S", 1800.0, float, units="s", note="client deadline for the converter step, far above the 43 s probe (scratch probes roman_v004_convert)")
KIT_EXPERIENCE = K("KIT_EXPERIENCE", "/isaac-sim/apps/isaacsim.exp.base.kit")
CLEANROOM_RADIANCE = K("LOOKDEV_CLEANROOM_RADIANCE", 1000.0, float, note="the clean-room dome radiance the comparison tool uses")
RENDER_KNOBS = {
    "KIT_EXPERIENCE": KIT_EXPERIENCE,
    "RENDER_DENOISER": K("RENDER_DENOISER", True, config.as_bool),
    "KIT_WARMUP_STEPS": K("KIT_WARMUP_STEPS", 2, int),
    "EXPOSURE_LADDER": K("EXPOSURE_LADDER", "2.0,2e-9,1"),
    "EXPOSURE_LADDER_SPP": K("EXPOSURE_LADDER_SPP", 32, int),
    "EXPOSURE_BAND_LOW": K("EXPOSURE_BAND_LOW", 0.05, float),
    "EXPOSURE_BAND_HIGH": K("EXPOSURE_BAND_HIGH", 0.90, float),
    "EXPOSURE_TARGET_MEDIAN": K("EXPOSURE_TARGET_MEDIAN", 0.2121, float),
    "EXPOSURE_CLIPPED_MAX": K("EXPOSURE_CLIPPED_MAX", 0.25, float),
    "EXPOSURE_SUBJECT_MIN_FRACTION": K("EXPOSURE_SUBJECT_MIN_FRACTION", 0.02, float),
    "EXPOSURE_DEPTH_BACKGROUND_FACTOR": K("EXPOSURE_DEPTH_BACKGROUND_FACTOR", 3.0, float),
    "EXPOSURE_PROBE_STOPS": K("EXPOSURE_PROBE_STOPS", 2.0, float),
    "EXPOSURE_SETTLE_STEPS": K("EXPOSURE_SETTLE_STEPS", 1, int),
    "EXPOSURE_TONEMAP_OP": K("EXPOSURE_TONEMAP_OP", 1, int),
    "EXPOSURE_FILM_ISO": K("EXPOSURE_FILM_ISO", 100.0, float),
    "EXPOSURE_F_NUMBER": K("EXPOSURE_F_NUMBER", 5.0, float),
    "EXPOSURE_RESPONSIVITY": K("EXPOSURE_RESPONSIVITY", 1.0, float),
    "EXPOSURE_SRGB_TO_GAMMA": K("EXPOSURE_SRGB_TO_GAMMA", True, config.as_bool),
}
SVS_SAMPLES = K("ROMAN_SVS_SAMPLES", 24, int, test=K("ROMAN_SVS_SAMPLES_TEST", 3, int))
SVS_FIT_WIDTH = K("ROMAN_SVS_FIT_WIDTH", 960, int)
SVS_FIT_HEIGHT = K("ROMAN_SVS_FIT_HEIGHT", 540, int)
SVS_FOCAL_MM = K("ROMAN_SVS_FOCAL_MM", 50.0, float, units="mm")
SVS_APERTURE_MM = K("ROMAN_SVS_APERTURE_MM", 36.0, float, units="mm")
SVS_ALPHA_THRESHOLD = K("ROMAN_SVS_ALPHA_THRESHOLD", 0.5, float)
SVS_SPIN_AXIS = K("ROMAN_SVS_SPIN_AXIS", "0,1,0", config.as_float_list, note="scene axis the SVS spin turns about; the first frame looks down the aperture with the sun shield up")
SVS_AZ_STEP = K("ROMAN_SVS_AZ_STEP_DEG", 15.0, float, units="deg")
SVS_EL_RANGE = tuple(K("ROMAN_SVS_EL_RANGE_DEG", "-30,30,15", config.as_float_list))
SVS_ROLL_RANGE = tuple(K("ROMAN_SVS_ROLL_RANGE_DEG", "-20,20,10", config.as_float_list))
SVS_REFINE_STARTS = K("ROMAN_SVS_REFINE_STARTS", 3, int)
SVS_REFINE_ITERS = K("ROMAN_SVS_REFINE_ITERS", 200, int)
SVS_RASTER_BLOCK = K("ROMAN_SVS_RASTER_BLOCK", 128, int)
SVS_RASTER_BATCH = K("ROMAN_SVS_RASTER_BATCH", 16, int, note="silhouette views rasterised per kernel launch; the grid search and every spin-camera evaluation render independent views; 16 is where a 600-view grid saturates on V004 at 960x540 (101 views/s per view, 829 batched at 16, flat at 32 to 128 for 2 to 7 times the memory; probe of job 13059)")
SVS_PROGRESS_S = K("ROMAN_SVS_PROGRESS_S", 30.0, float, units="s", note="cadence of the fit progress record on disk, which the stall watcher reads as liveness")
SVS_RENDER_WIDTH = K("ROMAN_SVS_RENDER_WIDTH", 1920, int, test=K("ROMAN_SVS_RENDER_WIDTH_TEST", 640, int))
SVS_RENDER_HEIGHT = K("ROMAN_SVS_RENDER_HEIGHT", 1080, int, test=K("ROMAN_SVS_RENDER_HEIGHT_TEST", 360, int))
LOOKDEV_EXPOSURE_REPORT = K("ROMAN_LOOKDEV_EXPOSURE_REPORT", Path("/data/groups/digital_twin/records/runs/reuse_reproduction/target_build_v1__20260929T053342Z__apmc5__03ca0f/attempt/outputs/runs/20260929T054539Z_lookdev_review_v1_full/renders/lookdev/cleanroom/capture_report.json"), config.as_path, note="the sealed clean-room capture the v3 comparison used, so every version shares one exposure")
COMPARISON_SPEC_TEMPLATE = K("ROMAN_COMPARISON_SPEC", TEAM_ROOT / "config/targets/roman/version_comparison_spec_v004.json", config.as_path)
COMPARE_WIDTH = K("COMPARE_WIDTH", 1920, int, test=K("COMPARE_WIDTH_TEST", 640, int))
COMPARE_HEIGHT = K("COMPARE_HEIGHT", 1080, int, test=K("COMPARE_HEIGHT_TEST", 360, int))
COMPARE_SPP = K("COMPARE_TOTAL_SPP", 64, int, test=K("COMPARE_TOTAL_SPP_TEST", 8, int))
COMPARE_WORKERS = K("COMPARE_WORKERS", 3, int, test=K("COMPARE_WORKERS_TEST", 2, int))
ORBIT_FRAMES = K("ORBIT_FRAMES", 360, int, test=K("ORBIT_FRAMES_TEST", 6, int))
ORBIT_FPS = K("ORBIT_FPS", 30, int)
ORBIT_ELEVATION_DEG = K("ORBIT_ELEVATION_DEG", 20.0, float, units="deg")
ORBIT_START_AZIMUTH_DEG = K("ORBIT_START_AZIMUTH_DEG", 135.0, float, units="deg", note="first frame azimuth from +X toward +Y; 135 is the aperture three-quarter view from the sun side, so the poster shows the telescope rather than its end")
ORBIT_WIDTH = K("ORBIT_WIDTH", 1920, int, test=K("ORBIT_WIDTH_TEST", 640, int))
ORBIT_HEIGHT = K("ORBIT_HEIGHT", 1080, int, test=K("ORBIT_HEIGHT_TEST", 360, int))
ORBIT_SPP = K("ORBIT_TOTAL_SPP", 64, int, test=K("ORBIT_TOTAL_SPP_TEST", 8, int))
ORBIT_WORKERS = K("ORBIT_WORKERS", 3, int, test=K("ORBIT_WORKERS_TEST", 2, int))
PUBLICATION_REPOSITORY = K("PUBLICATION_REPOSITORY", "jwst-inspect/jwst_inspect", note="the forge repository the reproduction records name, as the release gate names it")
TOOL_STALL_S = K("ROMAN_TOOL_STALL_S", 1800.0, float, units="s", note="a tool subprocess is ended only after its log and outputs stop growing for this window")
TOOL_POLL_S = K("ROMAN_TOOL_POLL_S", 30.0, float, units="s")
CACHE_ROOT = K("CACHE_ROOT", Path(f"/data/scratch/{os.environ.get('USER', 'unknown')}/digital_twin/cache"), config.as_path)
CACHE_ENABLED = K("CACHE_ENABLED", True, config.as_bool)
CACHE_REFRESH = K("CACHE_REFRESH", False, config.as_bool)
FIGURE_DPI = K("FIGURE_DPI", 140, int, units="dpi")
TELEMETRY_INTERVAL_S = K("TELEMETRY_INTERVAL_S", 5.0, float, units="s")
CONFIG_HASH = K.freeze()
SOURCES = yaml.safe_load(SOURCES_FILE.read_text(encoding="utf-8"))
MISSION_STATE = yaml.safe_load(MISSION_STATE_FILE.read_text(encoding="utf-8"))
MODEL = yaml.safe_load(MODEL_FILE.read_text(encoding="utf-8"))
display(pd.DataFrame(K.rows())[["knob", "value", "source", "units"]])
report.defined("CONFIG", stage=EXPERIMENT, run_mode=K.run_mode, knobs=len(K), config_hash=CONFIG_HASH[:16], raw_root=RAW_ROOT, scale_rule=SCALE_RULE, pitch_deg=NOMINAL_PITCH_DEG)

# %% [markdown]
# ### 2.1 Run Directory & Telemetry

# %%
# open the run tree, apply the figure theme, start sampling compute and open the cache
RUN = run.Run.open(EXPERIMENT, RUNS_ROOT, CONFIG_HASH, run_mode=K.run_mode, subdirs=("conversion", "package", "side_by_side", "svs", "tools"), resolved_config_yaml=K.to_yaml())
RUN.plan_sha256 = ATTEMPT["protocol_sha256"]
THEME = figures.use_project_theme()
TEL = telemetry.Sampler(interval_s=TELEMETRY_INTERVAL_S, device_uuid=GRANTED.device_uuids[0]).start()
TEL.set_phase("setup")
ACCEPT = acceptance.Sheet(EXPERIMENT)
TRACKER = mlflow_run.Tracker.open(EXPERIMENT, tags={"stage": EXPERIMENT, "run_id": RUN.run_id, "run_mode": K.run_mode, "target": TARGET})
CACHE = cache.Cache(CACHE_ROOT, enabled=CACHE_ENABLED, refresh=CACHE_REFRESH)
PACKAGE = RUN.dir("package") / PACKAGE_NAME
SIDE = RUN.dir("side_by_side")
for sub in ("layers", "source", "validation_renders", "reports", "discrepancy_cards"):
    (PACKAGE / sub).mkdir(parents=True, exist_ok=True)
report.defined("RUN", run_id=RUN.run_id, root=RUN.root, package=PACKAGE, side_by_side=SIDE, mlflow=TRACKER.reason, cache=CACHE_ROOT)

# %% [markdown]
# ## 3. Sources & Mission State
#
# ### 3.1 Resolve & Verify Every Raw Source
#
# Every source is read from the installed raw tree and re-hashed against the raw manifest row the administrator installed with it; a digest that differs stops the run. The release run reads only `/data/shared/raw`; an intake root is accepted for test runs so the code paths are exercised before the install.

# %%
# resolve the raw sources and verify each digest against its manifest row
TEL.set_phase("sources")
stage = report.start("SOURCES", raw_root=RAW_ROOT)
INTAKE_DOC = RAW_ROOT / "intake.json"
if INTAKE_DOC.is_file():
    if K.run_mode == "full":
        raise RuntimeError(f"full mode reads the installed raw tree, not the intake {RAW_ROOT}")
    _intake = json.loads(INTAKE_DOC.read_text(encoding="utf-8"))
    RAW_ROWS = [{"dataset": f["dataset"], "relpath": f["raw_relpath"], "bytes": str(f["bytes"]), "sha256": f["sha256"], "source_url": f["source_url"], "retrieved_at_utc": f["retrieved_at_utc"], "_path": str(RAW_ROOT / f["file"])} for f in _intake["files"]]
else:
    RAW_ROWS = [dict(row, _path=str(RAW_ROOT / row["relpath"])) for row in csv.DictReader((RAW_ROOT / "manifest.csv").open(encoding="utf-8"))]


def raw_rows(predicate) -> list[dict]:
    """Manifest rows matching a predicate, newest retrieval last."""
    return sorted((r for r in RAW_ROWS if predicate(r)), key=lambda r: r["retrieved_at_utc"])


def verified(row: dict) -> Path:
    """The raw file a row names, re-hashed against the row."""
    path = Path(row["_path"])
    digest = gltf_inventory.sha256_file(path)
    if digest != row["sha256"] or path.stat().st_size != int(row["bytes"]):
        raise RuntimeError(f"raw source {row['relpath']} differs from its manifest row: sha256={digest[:16]} expected={row['sha256'][:16]}")
    return path


GLB_ROW = raw_rows(lambda r: r["relpath"] == SOURCES["geometry"]["raw_relpath"])[-1]
TECH_ROW = raw_rows(lambda r: r["dataset"] == SOURCES["technical_information"]["raw_dataset"] and r["relpath"].endswith(".tar.gz"))[-1]
SVS_ROWS = {name: raw_rows(lambda r, n=name: r["relpath"] == SOURCES["final_configuration_animation"]["raw_relpath_template"].format(filename=n))[-1] for name in SOURCES["final_configuration_animation"]["files"]}
_ephem = raw_rows(lambda r: r["relpath"].startswith("roman_ephemeris/commissioning_"))
EPHEM_DIR_REL = sorted({r["relpath"].rsplit("/", 1)[0] for r in _ephem})[-1]
EPHEM_ROWS = {Path(r["relpath"]).name: r for r in _ephem if r["relpath"].startswith(EPHEM_DIR_REL + "/")}
CITED_URLS = sorted({s["url"] for row in MISSION_STATE["attributes"].values() for s in row["sources"]})
CITATION_ROWS = {url: raw_rows(lambda r, u=url: r["source_url"] == u and "/citations_" in r["relpath"])[-1] for url in CITED_URLS}
RECORD_DIR = RAW_ROOT if INTAKE_DOC.is_file() else RAW_ROOT / "provenance"
GEOMETRY_RECORD_PATH = sorted(RECORD_DIR.glob(f"{SOURCES['geometry']['raw_dataset']}_commissioning_*_record.json"))[-1]
GLB_HEADERS = json.loads(GEOMETRY_RECORD_PATH.read_text(encoding="utf-8"))["file_details"][GLB_ROW["relpath"]]["headers"]
SOURCE_TABLE = []
for role, row in [("geometry", GLB_ROW), ("technical_information", TECH_ROW)] + [(f"svs:{n}", r) for n, r in SVS_ROWS.items()] + [(f"ephemeris:{n}", r) for n, r in EPHEM_ROWS.items()] + [(f"citation:{Path(r['relpath']).name[:40]}", r) for r in CITATION_ROWS.values()]:
    path = verified(row)
    SOURCE_TABLE.append({"role": role, "relpath": row["relpath"], "bytes": int(row["bytes"]), "sha256": row["sha256"], "source_url": row["source_url"], "retrieved_at_utc": row["retrieved_at_utc"], "path": str(path)})
    stage.step(role=role, bytes=int(row["bytes"]), sha256=row["sha256"][:16])
SOURCE_TABLE = pd.DataFrame(SOURCE_TABLE)
GLB = Path(GLB_ROW["_path"])
SPECTRUM_SHA = gltf_inventory.sha256_file(SOLAR_SPECTRUM_CSV)
display(SOURCE_TABLE[["role", "bytes", "sha256", "retrieved_at_utc", "source_url"]])
RUN.write_text(RUN.dir("reports") / "sources.csv", SOURCE_TABLE.to_csv(index=False), role="table")
stage.done("MEASURED", files=len(SOURCE_TABLE), bytes=int(SOURCE_TABLE["bytes"].sum()), glb_sha=GLB_ROW["sha256"][:16], technical_commit=Path(TECH_ROW["relpath"]).parent.name[:12], ephemeris=EPHEM_DIR_REL)

# %% [markdown]
# ### 3.2 Check Every Mission-State Quote
#
# Each mission-state row cites one or more pages. The quote is searched in the text of the snapshot installed with the sources, after normalising typographic quotes and whitespace; a quote that is not found fails the row.

# %%
# search every cited quote in its installed snapshot and tabulate the mission state


def page_text(path: Path) -> str:
    """Readable text of a snapshot: PDF through pdftotext, HTML with scripts and tags removed."""
    if path.suffix == ".pdf":
        raw = subprocess.run(["pdftotext", "-layout", str(path), "-"], capture_output=True, text=True, check=True).stdout
    else:
        raw = re.sub(r"<script.*?</script>|<style.*?</style>", " ", path.read_text(encoding="utf-8", errors="replace"), flags=re.S)
        raw = html.unescape(re.sub(r"<[^>]+>", " ", raw))
    return normalise(raw)


def normalise(text: str) -> str:
    """Typographic quotes, non-breaking spaces and runs of whitespace folded to plain forms."""
    for a, b in (("\u2019", "'"), ("\u2018", "'"), ("\u201c", '"'), ("\u201d", '"'), ("\u00a0", " "), ("\u2011", "-")):
        text = text.replace(a, b)
    return re.sub(r"\s+", " ", text)


stage = report.start("MISSION STATE", attributes=len(MISSION_STATE["attributes"]), pages=len(CITATION_ROWS))
TEXTS = {url: page_text(Path(row["_path"])) for url, row in CITATION_ROWS.items()}
RETRIEVED = {url: row["retrieved_at_utc"] for url, row in CITATION_ROWS.items()}
QUOTE_ROWS = []
for name, row in MISSION_STATE["attributes"].items():
    for src in row["sources"]:
        found = normalise(src["quote"]) in TEXTS[src["url"]]
        QUOTE_ROWS.append({"attribute": name, "value": json.dumps(row["value"]), "units": row.get("units", ""), "state": row.get("state", ""), "model_check": row["model_check"], "citation_class": src["citation_class"], "quote_found": found, "retrieved_at_utc": RETRIEVED[src["url"]], "url": src["url"], "quote": src["quote"]})
        stage.step(attribute=name, source=src["url"], quote_found=found)
QUOTES = pd.DataFrame(QUOTE_ROWS)
display(QUOTES[["attribute", "value", "units", "state", "model_check", "citation_class", "quote_found", "retrieved_at_utc"]])
QUOTES_OK = bool(QUOTES["quote_found"].all())
RUN.write_text(RUN.dir("reports") / "mission_state_quotes.csv", QUOTES.to_csv(index=False), role="table")
stage.done("MEASURED" if QUOTES_OK else "FAILED", rows=len(QUOTES), found=int(QUOTES["quote_found"].sum()), secondary=int((QUOTES["citation_class"] == "secondary").sum()))

# %% [markdown]
# ## 4. Conversion & Material Fidelity
#
# ### 4.1 glTF Inventory
#
# Before converting, read the GLB's own hierarchy, materials, textures and vertex positions, so every later claim about the converted stage compares against what the source file holds.

# %%
# read the GLB inventory: counts, materials and per-instance geometry in the glTF frame
TEL.set_phase("conversion")
stage = report.start("INVENTORY", glb=GLB.name, bytes=GLB.stat().st_size)
GLTF, GLB_BIN = gltf_inventory.read_glb(GLB)
INVENTORY = gltf_inventory.inventory(GLB)
INSTANCES = INVENTORY["instances"]
INSTANCE_TABLE = pd.DataFrame([{"node": r["node"], "node_name": r["node_name"], "mesh_name": r["mesh_name"], "materials": ",".join(r["materials"]), "triangles": r["triangles"], "extent_x": round(r["extent"][0], 2), "extent_y": round(r["extent"][1], 2), "extent_z": round(r["extent"][2], 2), "centroid": np.round(r["centroid"], 2).tolist()} for r in INSTANCES]).sort_values("triangles", ascending=False)
display(pd.DataFrame([INVENTORY["counts"] | {"triangles": INVENTORY["triangles"], "extensions_used": ",".join(INVENTORY["extensions_used"]), "draco": "KHR_draco_mesh_compression" in INVENTORY["extensions_used"]}]))
display(INSTANCE_TABLE.head(20))
INVENTORY_PATH = RUN.write_json(PACKAGE / "reports" / "gltf_inventory.json", {**INVENTORY, "source": f"/data/shared/raw/{GLB_ROW['relpath']}", "source_sha256": GLB_ROW["sha256"]}, role="report")
stage.done("MEASURED", instances=len(INSTANCES), triangles=INVENTORY["triangles"], materials=INVENTORY["counts"]["materials"], images=INVENTORY["counts"]["images"])

# %% [markdown]
# ### 4.2 Convert Through The Omniverse Asset Converter
#
# The GLB declares no Draco compression, so it converts directly through `omni.kit.asset_converter` in the pinned Isaac Sim container with textures written beside the stage. A finished conversion with identical inputs is reused from the identity-keyed cache.

# %%
# convert the GLB inside the container, reusing an identical finished conversion
CONVERSION_DIR = RUN.dir("conversion")
RAW_USD = CONVERSION_DIR / "RST_Model_V004.usd"
RAW_REPORT_PATH = CONVERSION_DIR / "import_report.json"
RAW_CONTRACT_PATH = CONVERSION_DIR / "kit_contract.json"
PROGRAMS = TEAM_ROOT / "src" / "programs"
RAW_ARGV = [container.PYTHON, "-m", "programs.import_raw", "--source", str(GLB), "--out-usd", str(RAW_USD), "--report", str(RAW_REPORT_PATH), "--ignore-animations", "--ignore-camera", "--ignore-light", "--no-use-meter-as-world-unit", "--create-world-root", "--no-merge-all-meshes", "--no-embed-textures", "--keep-all-materials"]
RAW_KEY = cache.cache_key(inputs=[GLB], knobs={"argv": cache.argv_identity(RAW_ARGV[3:])}, image=renderstage.image_identity(), code=[PROGRAMS / "import_raw.py", PROGRAMS / "kit_app.py"])
stage = report.start("CONVERT", source=GLB.name, out=RAW_USD.name, extension="omni.kit.asset_converter", key=RAW_KEY[:16])
hit = CACHE.lookup(RAW_KEY)
if hit is not None:
    print(f"[CONVERT cache hit] key={RAW_KEY[:16]} age_h={hit.age_s / 3600:.2f} path={hit.path if hasattr(hit, 'path') else CACHE_ROOT}", flush=True)
    cache.Cache.materialise(hit, CONVERSION_DIR)
    (CONVERSION_DIR / "textures").mkdir(exist_ok=True)
    for p in list(CONVERSION_DIR.glob("textures__*")):
        p.replace(CONVERSION_DIR / "textures" / p.name.split("__", 1)[1])
    RAW_IMPORT = json.loads(RAW_REPORT_PATH.read_text(encoding="utf-8"))
    CONVERT_STATUS = "CACHED"
else:
    print(f"[CONVERT cache miss] key={RAW_KEY[:16]} source={GLB} sha256={GLB_ROW['sha256'][:16]}", flush=True)
    contract = kitcontract.build(exposure=renderstage.exposure_from_knobs(RENDER_KNOBS, exposure_time_s=float(str(RENDER_KNOBS["EXPOSURE_LADDER"]).split(",")[0])), denoiser=bool(RENDER_KNOBS["RENDER_DENOISER"]), experience=KIT_EXPERIENCE, required=("omni.kit.asset_converter",))
    RAW_CONTRACT_PATH.write_text(json.dumps(contract, indent=2) + "\n", encoding="utf-8")
    step = container.run_step(RAW_ARGV, log_path=CONVERSION_DIR / "import_raw.log", timeout_s=RAW_IMPORT_TIMEOUT_S, env={"DT_KIT_CONTRACT": str(RAW_CONTRACT_PATH)}, check=False, cache_name="import_raw")
    RAW_IMPORT = json.loads(RAW_REPORT_PATH.read_text(encoding="utf-8")) if RAW_REPORT_PATH.exists() else {"status": "FAILED", "failure": f"no report, returncode={step.returncode}"}
    CONVERT_STATUS = RAW_IMPORT["status"]
    if CONVERT_STATUS == "MEASURED":
        flat = []
        for f in tqdm(RAW_IMPORT["produced_files"], desc="cache conversion outputs"):
            src = CONVERSION_DIR / f["path"]
            if "/" in f["path"]:
                alias = CONVERSION_DIR / f["path"].replace("/", "__")
                shutil.copy2(src, alias)
                flat.append(alias)
            else:
                flat.append(src)
        CACHE.store(RAW_KEY, flat + [RAW_REPORT_PATH], meta={"source": str(GLB), "producer": "import_raw"}, elapsed_s=step.elapsed_s)
        for alias in [p for p in flat if "__" in p.name]:
            alias.unlink()
if CONVERT_STATUS not in ("MEASURED", "CACHED"):
    raise RuntimeError(f"conversion failed: {RAW_IMPORT.get('failure')}")
MEASURED_STAGE = RAW_IMPORT["stage"]
COUNTS_MATCH = MEASURED_STAGE["meshes"] == len(INSTANCES) and MEASURED_STAGE["faces"] == INVENTORY["triangles"]
CONVERTER_FACTOR = (np.array(MEASURED_STAGE["bound_max"]) - np.array(MEASURED_STAGE["bound_min"])) / np.array(INVENTORY["world_extent"])
FACTOR_OK = bool(np.all(np.abs(CONVERTER_FACTOR / CONVERTER_FACTOR.mean() - 1.0) <= CONVERTER_FACTOR_TOLERANCE))
CONVERTER_UNITS_PER_GLTF = float(CONVERTER_FACTOR.mean())
TEXTURES = sorted((CONVERSION_DIR / "textures").glob("*"))
display(pd.DataFrame([{**{k: MEASURED_STAGE[k] for k in ("meshes", "faces", "points", "up_axis", "meters_per_unit", "default_prim")}, "inventory_meshes": len(INSTANCES), "inventory_triangles": INVENTORY["triangles"], "counts_match": COUNTS_MATCH, "converter_units_per_gltf_unit": np.round(CONVERTER_FACTOR, 6).tolist(), "textures": len(TEXTURES), "status": CONVERT_STATUS}]))
RUN.register(RAW_USD, role="layer")
RUN.register(RAW_REPORT_PATH, role="report")
stage.done("MEASURED" if COUNTS_MATCH and FACTOR_OK else "FAILED", convert_status=CONVERT_STATUS, meshes=MEASURED_STAGE["meshes"], faces=MEASURED_STAGE["faces"], factor=round(CONVERTER_UNITS_PER_GLTF, 6), textures=len(TEXTURES), usd_sha=gltf_inventory.sha256_file(RAW_USD)[:16])

# %% [markdown]
# ### 4.3 Material Fidelity
#
# Each glTF material is compared, parameter by parameter, with the shader the converter wrote: factors within a small tolerance are carried, an omitted input that held its glTF default is recorded as such, other missing inputs are dropped, and every texture slot is matched to the file the converted shader graph reads. Nothing is repaired here; a dropped parameter is reported.

# %%
# compare every glTF material factor and texture slot with the converted shader inputs
stage = report.start("MATERIALS", gltf_materials=len(INVENTORY["materials"]))
SRC_STAGE = Usd.Stage.Open(str(RAW_USD))
USD_MATERIALS = {p.GetName(): p for p in SRC_STAGE.Traverse() if p.IsA(UsdShade.Material)}
PARAM_MAP = (("baseColorFactor", "base_color_factor", lambda v: v[:3]), ("baseColorFactor", "base_alpha", lambda v: v[3]), ("metallicFactor", "metallic_factor", None), ("roughnessFactor", "roughness_factor", None), ("emissiveFactor", "emissive_factor", None), ("specularFactor", "specular_factor", None), ("specularColorFactor", "specular_color_factor", None))
TEXTURE_SLOTS = ("baseColorTexture", "metallicRoughnessTexture", "normalTexture", "occlusionTexture", "emissiveTexture", "specularTexture", "specularColorTexture")
# the glTF 2.0 specification defaults; a converter that omits an input holding its default loses nothing
GLTF_DEFAULTS = {"baseColorFactor": [1.0, 1.0, 1.0, 1.0], "metallicFactor": 1.0, "roughnessFactor": 1.0, "emissiveFactor": [0.0, 0.0, 0.0], "specularFactor": 1.0, "specularColorFactor": [1.0, 1.0, 1.0]}
FIDELITY = []
for mat in tqdm(INVENTORY["materials"], desc="material fidelity"):
    usd_name = re.sub(r"[^A-Za-z0-9_]", "_", mat["name"])
    prim = USD_MATERIALS.get(usd_name)
    inputs, textures_read = {}, set()
    if prim is not None:
        for child in Usd.PrimRange(prim):
            if child.IsA(UsdShade.Shader):
                for inp in UsdShade.Shader(child).GetInputs():
                    value = inp.Get()
                    if isinstance(value, Sdf.AssetPath):
                        if value.path:
                            textures_read.add(Path(value.path).stem)
                    elif child.GetName() == prim.GetName() or "texture" not in inp.GetBaseName():
                        inputs.setdefault(inp.GetBaseName(), value)
    for gltf_key, usd_key, pick in PARAM_MAP:
        source = mat.get(gltf_key)
        if source is None:
            continue
        source = pick(source) if pick else source
        target = inputs.get(usd_key)
        default = GLTF_DEFAULTS.get(gltf_key)
        default = pick(default) if pick and default is not None else default
        if target is None:
            status = "default_omitted" if default is not None and np.allclose(np.atleast_1d(np.asarray(source, dtype=float)), np.atleast_1d(np.asarray(default, dtype=float))) else "dropped"
            delta = None
        else:
            delta = float(np.max(np.abs(np.atleast_1d(np.asarray(target, dtype=float)) - np.atleast_1d(np.asarray(source, dtype=float)))))
            status = "carried" if delta <= 1e-5 else "differs"
        FIDELITY.append({"material": mat["name"], "kind": "factor", "gltf": gltf_key, "usd": usd_key, "gltf_value": json.dumps(source), "usd_value": json.dumps(np.asarray(target).tolist() if target is not None else None), "max_abs_delta": delta, "status": status if prim is not None else "material_missing"})
    for slot in TEXTURE_SLOTS:
        image = mat.get(slot)
        if image is None:
            continue
        status = "carried" if image in textures_read else "dropped"
        FIDELITY.append({"material": mat["name"], "kind": "texture", "gltf": slot, "usd": image if status == "carried" else "", "gltf_value": image, "usd_value": image if status == "carried" else None, "max_abs_delta": None, "status": status if prim is not None else "material_missing"})
FIDELITY = pd.DataFrame(FIDELITY)
FIDELITY_SUMMARY = FIDELITY.groupby(["kind", "status"]).size().unstack(fill_value=0)
display(FIDELITY_SUMMARY)
display(FIDELITY[~FIDELITY["status"].isin(["carried", "default_omitted"])])
FIDELITY_PATH = RUN.write_text(PACKAGE / "reports" / "material_fidelity.csv", FIDELITY.to_csv(index=False), role="table")
MATERIALS_COMPLETE = bool((FIDELITY["status"] != "material_missing").all()) and len(USD_MATERIALS) == len(INVENTORY["materials"])
stage.done("MEASURED" if MATERIALS_COMPLETE else "FAILED", usd_materials=len(USD_MATERIALS), rows=len(FIDELITY), carried=int((FIDELITY["status"] == "carried").sum()), dropped=int((FIDELITY["status"] == "dropped").sum()), default_omitted=int((FIDELITY["status"] == "default_omitted").sum()), differs=int((FIDELITY["status"] == "differs").sum()))

# %% [markdown]
# ## 5. Census, Scale & Alignment
#
# ### 5.1 Alignment From Measured Axes
#
# The boresight is the primary-mirror disk normal, signed from the mirror toward the deployable aperture cover; the sun axis is the solar-cell plane normal, signed from the observatory centroid toward the cells. The rotation takes them onto the Roman body frame every earlier version uses, and snaps to an exact signed axis permutation when the measured axes sit within the snap tolerance.

# %%
# derive the boresight and sun axes from the selected meshes and the rotation onto the scene frame
TEL.set_phase("census_scale_alignment")
stage = report.start("ALIGNMENT", boresight_from=MODEL["alignment"]["boresight"]["selection"], sun_from=MODEL["alignment"]["sun_normal"]["selection"])
SELECTED = {name: rc.select_instances(INSTANCES, rule) for name, rule in MODEL["selections"].items()}
GEOMETRY = {name: rc.instance_geometry(GLTF, GLB_BIN, [r["node"] for r in rows]) for name, rows in SELECTED.items()}
mirror_pts = GEOMETRY[MODEL["alignment"]["boresight"]["selection"]][0]
toward_pts = GEOMETRY[MODEL["alignment"]["boresight"]["signed_toward"]][0]
_, mirror_axes, _ = rc.principal_frame(mirror_pts)
BORESIGHT = mirror_axes[2] * np.sign(np.dot(mirror_axes[2], toward_pts.mean(axis=0) - mirror_pts.mean(axis=0)))
cell_pts = GEOMETRY[MODEL["alignment"]["sun_normal"]["selection"]][0]
whole_pts = GEOMETRY[MODEL["alignment"]["sun_normal"]["signed_from"]][0]
_, cell_axes, _ = rc.principal_frame(cell_pts)
SUN_NORMAL = cell_axes[2] * np.sign(np.dot(cell_axes[2], cell_pts.mean(axis=0) - whole_pts.mean(axis=0)))
ALIGN = rc.alignment_rotation(BORESIGHT, SUN_NORMAL, np.array(MODEL["scene_frame"]["boresight_axis"]), np.array(MODEL["scene_frame"]["sun_axis"]), AXIS_SNAP_DEG)
ROTATION = np.array(ALIGN["adopted"])
display(pd.DataFrame([{"boresight_gltf": np.round(BORESIGHT, 5).tolist(), "sun_normal_gltf": np.round(SUN_NORMAL, 5).tolist(), "axes_angle_deg": round(ALIGN["orthogonality_deg"], 3), "snap_error_deg": None if ALIGN["snap_error_deg"] is None else round(ALIGN["snap_error_deg"], 4), "snapped": ALIGN["snapped"] is not None, "rotation": np.round(ROTATION, 6).tolist()}]))
stage.done("MEASURED", snapped=ALIGN["snapped"] is not None, snap_error_deg=ALIGN["snap_error_deg"], axes_angle_deg=round(ALIGN["orthogonality_deg"], 3))

# %% [markdown]
# ### 5.2 Measures Against Published Dimensions
#
# Each configured measure reads its selection in the aligned frame: disk diameters from the two largest principal extents, the solar-array panel grid from the cell islands split at the gaps between panels, and the observatory length and width from the ranked extents. Every measure stays in source units until the scale rule below.

# %%
# measure every configured reference in source units, including the panel grid and the cell islands
stage = report.start("MEASURES", measures=len(MODEL["measures"]))
whole_aligned = whole_pts @ ROTATION.T
WHOLE_EXTENTS = np.sort(whole_aligned.max(axis=0) - whole_aligned.min(axis=0))[::-1]
bore_scene = np.array(MODEL["scene_frame"]["boresight_axis"], dtype=float)
sun_scene_axis = np.array(MODEL["scene_frame"]["sun_axis"], dtype=float)
PANEL_AXES = np.vstack([ROTATION.T @ bore_scene, ROTATION.T @ np.cross(sun_scene_axis, bore_scene)])
PANEL = rc.panel_grid(*GEOMETRY["solar_cells"], axes_uv=PANEL_AXES, weld_decimals=WELD_DECIMALS, gap_margin=PANEL_GAP_MARGIN)
MEASURED = {}
for name, m in MODEL["measures"].items():
    pts = GEOMETRY[m["selection"]][0]
    if m["statistic"] == "in_plane_diameter":
        d = rc.in_plane_diameter(pts)
        value, detail = d["diameter_units"], {"extents_units": d["extents_units"]}
    elif m["statistic"] == "panel_extents":
        spans = np.array([[min(p["extent_u_units"], p["extent_v_units"]), max(p["extent_u_units"], p["extent_v_units"])] for p in PANEL["panels"]])
        value, detail = np.median(spans, axis=0).tolist(), {"panels": len(PANEL["panels"]), "spans_units": spans.tolist()}
    elif m["statistic"].startswith("extent_rank_"):
        value, detail = float(WHOLE_EXTENTS[int(m["statistic"].rsplit("_", 1)[1])]), {"extents_units": WHOLE_EXTENTS.tolist()}
    else:
        raise ValueError(f"unknown statistic {m['statistic']}")
    MEASURED[name] = {"reference": m["reference"], "measured_units": value, "fit": bool(m["fit"]), "statistic": m["statistic"], **detail}
    stage.step(measure=name, statistic=m["statistic"], measured_units=np.round(value, 3).tolist(), fit=m["fit"])
display(pd.DataFrame([{"measure": k, "statistic": v["statistic"], "measured_units": np.round(v["measured_units"], 3).tolist(), "reference": v["reference"], "fit": v["fit"]} for k, v in MEASURED.items()]))
display(pd.DataFrame([{"cell_islands": PANEL["cell_islands"], "cell_size_units": round(PANEL["cell_size_units"], 3), "columns_along_boresight": PANEL["columns_u"], "rows_across": PANEL["rows_v"], "panels_found": len(PANEL["panels"]), "pitch_u": PANEL["split_u"]["pitch"], "boundary_gaps_u": np.round(PANEL["split_u"]["boundary_gaps"], 2).tolist(), "pitch_v": PANEL["split_v"]["pitch"], "boundary_gaps_v": np.round(PANEL["split_v"]["boundary_gaps"], 2).tolist()}]))
display(pd.DataFrame(PANEL["panels"]))
PANEL_PATH = RUN.write_json(PACKAGE / "reports" / "panel_grid.json", PANEL, role="report")
stage.done("MEASURED", panels=len(PANEL["panels"]), cell_islands=PANEL["cell_islands"])

# %% [markdown]
# ### 5.3 Scale Rule & Residuals
#
# Each fit reference implies a metres-per-source-unit. The declared rule adopts one uniform scale (the median across the fit references by default, the convention the release gate's scale check uses) and reports every reference's residual at that scale and at the mirror anchor the scale check was asked to start from. No non-uniform stretch is ever applied.

# %%
# compute implied scales, adopt one by the rule, and plot the residuals at the adopted and anchor scales
stage = report.start("SCALE", rule=SCALE_RULE, anchor=SCALE_ANCHOR, tolerance=SCALE_TOLERANCE)
IMPLIED = rc.implied_scales(MEASURED, MISSION_STATE["attributes"])
SCALE = rc.choose_scale(IMPLIED, rule=SCALE_RULE, anchor=SCALE_ANCHOR, tolerance=SCALE_TOLERANCE)
M_PER_GLTF = SCALE["adopted_m_per_unit"]
SCALE_TABLE = pd.DataFrame(SCALE["residuals"])
display(SCALE_TABLE[["measure", "published_m", "measured_units", "implied_m_per_unit", "model_m", "residual_frac", "within_tolerance", "fit"]])
SCALE_FIT_SHARE = SCALE["fit_within"] / SCALE["fit_count"]
SCALE_OK = SCALE_FIT_SHARE >= SCALE_MIN_FIT_SHARE
fig, ax = plt.subplots(figsize=(11, 4.2))
x = np.arange(len(SCALE_TABLE))
ax.bar(x - 0.2, SCALE_TABLE["residual_frac"] * 100, width=0.4, color=figures.ACCENT, label=f"adopted ({SCALE_RULE}) {M_PER_GLTF:.5f} m/unit")
if SCALE["residuals_at_anchor"]:
    ax.bar(x + 0.2, pd.DataFrame(SCALE["residuals_at_anchor"])["residual_frac"] * 100, width=0.4, color="#ff8c42", label=f"mirror anchor {SCALE['anchor_m_per_unit']:.5f} m/unit")
ax.axhspan(-SCALE_TOLERANCE * 100, SCALE_TOLERANCE * 100, color="#3a3a3a", alpha=0.6, label=f"tolerance {SCALE_TOLERANCE:.0%}")
ax.set_xticks(x, [f"{m}{'' if f else ' (reported)'}" for m, f in zip(SCALE_TABLE["measure"], SCALE_TABLE["fit"], strict=True)], rotation=20, ha="right")
ax.set_ylabel("model minus published (%)")
ax.set_title("Published Roman dimensions against the commissioning model at one uniform scale")
ax.legend(fontsize=8)
SCALE_FIG = figures.publish(fig, RUN.dir("figures") / "scale_residuals.png", subject="residual of every published dimension at the adopted and mirror-anchor scales", sidecar={"run_id": RUN.run_id, "scale": SCALE}, dpi=FIGURE_DPI)
SCALE_PATH = RUN.write_text(PACKAGE / "reports" / "scale_validation.csv", SCALE_TABLE.to_csv(index=False), role="table")
stage.done("MEASURED" if SCALE_OK else "FAILED", adopted=round(M_PER_GLTF, 6), median=round(SCALE["median_m_per_unit"], 6), anchor=SCALE["anchor_m_per_unit"], fit_within=f"{SCALE['fit_within']}/{SCALE['fit_count']}", anchor_fit_within=SCALE["anchor_fit_within"])

# %% [markdown]
# ### 5.4 Deployment Indicators & Attribute Checks
#
# Deployment states are judged on renders (sections 8 to 10); the geometry gives two indicators first: how far the antenna dish sits above the solar-cell plane along the sun axis, and how far the aperture cover reaches past the mirror along the boresight. Each mission-state row then gets its model check.

# %%
# compute deployment indicators in metres and assemble the attribute check table with discrepancy cards
stage = report.start("ATTRIBUTES", rows=len(MISSION_STATE["attributes"]))
to_scene = lambda pts: (pts @ ROTATION.T) * M_PER_GLTF  # noqa: E731
sun_axis = np.array(MODEL["scene_frame"]["sun_axis"], dtype=float)
bore_axis = np.array(MODEL["scene_frame"]["boresight_axis"], dtype=float)
dish = to_scene(GEOMETRY["high_gain_antenna_dish"][0])
cells = to_scene(GEOMETRY["solar_cells"][0])
cover = to_scene(GEOMETRY["aperture_cover"][0])
mirror = to_scene(GEOMETRY["primary_mirror"][0])
INDICATORS = {
    "high_gain_antenna_dish_height_above_cell_plane_m": float((dish.mean(axis=0) - cells.mean(axis=0)) @ sun_axis),
    "aperture_cover_reach_beyond_mirror_m": float(np.max((cover - mirror.mean(axis=0)) @ bore_axis)),
    "solar_cell_plane_tilt_from_sun_axis_deg": float(np.degrees(np.arccos(abs(np.dot(ROTATION @ SUN_NORMAL, sun_axis))))),
}
residual_by_ref = {}
for r in SCALE["residuals"]:
    residual_by_ref.setdefault(r["reference"], []).append(r)
CHECKS, CARDS = [], []
for name, row in MISSION_STATE["attributes"].items():
    kind = row["model_check"]
    entry = {"attribute": name, "published": json.dumps(row["value"]), "units": row.get("units", ""), "model_check": kind, "model_value": "", "status": "", "evidence": ""}
    if name in residual_by_ref:
        res = residual_by_ref[name]
        entry["model_value"] = json.dumps([round(r["model_m"], 3) for r in res])
        entry["status"] = "within_tolerance" if all(r["within_tolerance"] for r in res) else "outside_tolerance"
        entry["evidence"] = "reports/scale_validation.csv"
    elif name == MODEL["panel_count_reference"]:
        entry["model_value"] = str(len(PANEL["panels"]))
        entry["status"] = "matches" if len(PANEL["panels"]) == int(row["value"]) else "differs"
        entry["evidence"] = "reports/panel_grid.json"
    elif name == "solar_cells":
        entry["model_value"] = f"{PANEL['cell_islands']} cell islands in the SP_Cell mesh"
        entry["status"] = "not_representable" if PANEL["cell_islands"] not in (int(row["value"]), int(row["value"]) * int(MISSION_STATE["attributes"][MODEL["panel_count_reference"]]["value"])) else "matches"
        entry["evidence"] = "reports/panel_grid.json"
    elif kind == "visual":
        entry["model_value"] = json.dumps({k: round(v, 3) for k, v in INDICATORS.items()})
        entry["status"] = "rendered_for_review"
        entry["evidence"] = "validation_renders/, side_by_side svs_match sheet"
    else:
        entry["status"] = "metadata_layer"
        entry["evidence"] = "layers/technical_metadata_v1.usda"
    CHECKS.append(entry)
    stage.step(attribute=name, check=kind, status=entry["status"])
    if entry["status"] in ("outside_tolerance", "differs", "not_representable"):
        CARDS.append({"id": f"RCM-{len(CARDS) + 1:02d}", "attribute": name, "published": entry["published"], "units": entry["units"], "model": entry["model_value"], "status": entry["status"], "sources": [s["url"] for s in row["sources"]], "note": row.get("note", "")})
CARDS.append({"id": f"RCM-{len(CARDS) + 1:02d}", "attribute": "geometry_epoch", "published": f"launched {MISSION_STATE['attributes']['launch_epoch']['value']}, in-flight commissioning", "units": "date", "model": f"GLB served with Last-Modified {GLB_HEADERS.get('Last-Modified', 'absent')} (retrieved {GLB_ROW['retrieved_at_utc']}, record {GEOMETRY_RECORD_PATH.name})", "status": "predates_launch", "sources": [SOURCES["geometry"]["url"]], "note": "the model file predates launch; deployment states are checked on renders and against the SVS final-configuration animation rather than assumed"})
CHECK_TABLE = pd.DataFrame(CHECKS)
display(pd.DataFrame([INDICATORS]))
display(CHECK_TABLE)
display(pd.DataFrame(CARDS)[["id", "attribute", "published", "model", "status"]])
CHECKS_PATH = RUN.write_text(PACKAGE / "reports" / "attribute_checks.csv", CHECK_TABLE.to_csv(index=False), role="table")
stage.done("MEASURED", checks=len(CHECK_TABLE), cards=len(CARDS), **{k: round(v, 3) for k, v in INDICATORS.items()})

# %% [markdown]
# ## 6. Layers
#
# ### 6.1 Geometry Layer
#
# The converter's stage is referenced untouched under `/World/RomanObservatory`; one transform carries the adopted uniform scale (converted from glTF units to the converter's units), the rotation, and the centring that puts the target's bounds centre at the origin. The composed bounds are measured back and must match the expected centred extents.

# %%
# author the geometry layer and verify the composed bounds are centred at the adopted scale
TEL.set_phase("layers")
stage = report.start("GEOMETRY LAYER", scale_m_per_gltf=round(M_PER_GLTF, 6), converter_units_per_gltf=round(CONVERTER_UNITS_PER_GLTF, 4))
M_PER_CONVERTER_UNIT = M_PER_GLTF / CONVERTER_UNITS_PER_GLTF
scaled = whole_aligned * M_PER_GLTF
CENTRE = (scaled.max(axis=0) + scaled.min(axis=0)) / 2.0
MATRIX = np.eye(4)
MATRIX[:3, :3] = ROTATION * M_PER_CONVERTER_UNIT
MATRIX[:3, 3] = -CENTRE
ALIGNMENT_RECORD = {"rotation": ROTATION.tolist(), "snapped": ALIGN["snapped"] is not None, "snap_error_deg": ALIGN["snap_error_deg"], "m_per_gltf_unit": M_PER_GLTF, "m_per_converter_unit": M_PER_CONVERTER_UNIT, "converter_units_per_gltf_unit": CONVERTER_UNITS_PER_GLTF, "centre_removed_m": CENTRE.tolist(), "scale_rule": SCALE_RULE, "scale_anchor": SCALE_ANCHOR, "boresight_gltf": BORESIGHT.tolist(), "sun_normal_gltf": SUN_NORMAL.tolist(), "scene_frame": MODEL["scene_frame"], "source_sha256": GLB_ROW["sha256"]}
shutil.copy2(RAW_USD, PACKAGE / "source" / RAW_USD.name)
if (PACKAGE / "source" / "textures").exists():
    shutil.rmtree(PACKAGE / "source" / "textures")
shutil.copytree(CONVERSION_DIR / "textures", PACKAGE / "source" / "textures")
GEOMETRY_LAYER = rc.author_geometry_layer(PACKAGE / "layers" / "geometry_v004.usda", source_rel="../source/RST_Model_V004.usd", matrix=MATRIX, record=ALIGNMENT_RECORD)
geo_stage = Usd.Stage.Open(str(GEOMETRY_LAYER))
box = UsdGeom.BBoxCache(Usd.TimeCode.Default(), [UsdGeom.Tokens.default_, UsdGeom.Tokens.render]).ComputeWorldBound(geo_stage.GetPrimAtPath("/World")).ComputeAlignedRange()
COMPOSED_MIN, COMPOSED_MAX = np.array(box.GetMin()), np.array(box.GetMax())
COMPOSED_EXTENT = COMPOSED_MAX - COMPOSED_MIN
EXPECTED_EXTENT = scaled.max(axis=0) - scaled.min(axis=0)
GEOMETRY_OK = bool(np.all(np.abs(COMPOSED_EXTENT - EXPECTED_EXTENT) <= CENTRE_TOLERANCE_M * 10) and np.all(np.abs((COMPOSED_MAX + COMPOSED_MIN) / 2) <= CENTRE_TOLERANCE_M * 10))
display(pd.DataFrame([{"composed_min_m": np.round(COMPOSED_MIN, 4).tolist(), "composed_max_m": np.round(COMPOSED_MAX, 4).tolist(), "composed_extent_m": np.round(COMPOSED_EXTENT, 4).tolist(), "expected_extent_m": np.round(EXPECTED_EXTENT, 4).tolist(), "centred": GEOMETRY_OK}]))
RUN.register(GEOMETRY_LAYER, role="layer")
stage.done("MEASURED" if GEOMETRY_OK else "FAILED", extent_m=np.round(COMPOSED_EXTENT, 3).tolist(), centre_m=np.round((COMPOSED_MAX + COMPOSED_MIN) / 2, 4).tolist())

# %% [markdown]
# ### 6.2 Technical Metadata Layer
#
# The repository snapshot's mission overview and WFI overview, the verified 2026 attributes with each citation and retrieval time, the corrections the 2026 sources impose on the repository, and the measured checks go on `/World` as custom data, with the numeric attributes also as typed `dt:mission:*` attributes.

# %%
# author the technical metadata layer from the repository snapshot, the mission state and the measured checks
stage = report.start("METADATA LAYER", repository_commit=Path(TECH_ROW["relpath"]).parent.name[:12])
TECHNICAL = rc.technical_repository(Path(TECH_ROW["_path"]))
TECHNICAL_RECORD = {"repository": SOURCES["technical_information"]["repository"], "commit": Path(TECH_ROW["relpath"]).parent.name, "tarball_sha256": TECH_ROW["sha256"], "retrieved_at_utc": TECH_ROW["retrieved_at_utc"], "license": SOURCES["technical_information"]["license"], "version": TECHNICAL.get("VERSION", ""), "MissionandObservatory": TECHNICAL.get("MissionandObservatory", {}), "WFI_overview": TECHNICAL.get("WFI_overview", {}), "files": len(TECHNICAL["files"])}
MEASURED_CHECKS = {"scale": {k: v for k, v in SCALE.items() if k not in ("residuals", "residuals_at_anchor")}, "indicators": INDICATORS, "panel_grid": {k: v for k, v in PANEL.items() if k != "panels"}, "checks": {c["attribute"]: {"status": c["status"], "model_value": c["model_value"]} for c in CHECKS}, "cards": [c["id"] for c in CARDS]}
METADATA_LAYER = rc.author_metadata_layer(PACKAGE / "layers" / "technical_metadata_v1.usda", mission_state=MISSION_STATE, retrieved=RETRIEVED, technical=TECHNICAL_RECORD, measured=MEASURED_CHECKS)
RUN.write_json(PACKAGE / "reports" / "technical_information.json", {**TECHNICAL_RECORD, "file_index": TECHNICAL["files"]}, role="report")
display(pd.DataFrame([{"field": c["field"], "repository": c["repository_value"], "corrected": c["corrected_value"]} for c in MISSION_STATE["corrections"]]))
RUN.register(METADATA_LAYER, role="layer")
stage.done("MEASURED", corrections=len(MISSION_STATE["corrections"]), attributes=len(MISSION_STATE["attributes"]), repository_files=len(TECHNICAL["files"]), version=TECHNICAL_RECORD["version"])

# %% [markdown]
# ### 6.3 Flight State Layer
#
# #### 6.3.1 Trajectory From Horizons
#
# Horizons -211 sun-centred and earth-centred vectors (J2000 ecliptic) give Roman's position from the coverage start; the object record names the trajectory solution and the last tracking date, so each sample is flagged as tracking-based or prediction. The Earth table checks the derived Earth position.

# %%
# load the Horizons tables, convert TDB to UTC, flag each sample's source, and check the Earth position
stage = report.start("TRAJECTORY", tables=len(EPHEM_ROWS))
roman_sun = flightstate.load_horizons_csv(Path(EPHEM_ROWS["roman_vectors_sun.csv"]["_path"]))
roman_earth = flightstate.load_horizons_csv(Path(EPHEM_ROWS["roman_vectors_earth.csv"]["_path"]))
earth_sun = flightstate.load_horizons_csv(Path(EPHEM_ROWS["earth_vectors_sun.csv"]["_path"]))
STATES = flightstate.merge_states(roman_sun, roman_earth, AU_IN_METRES)
earth_check = np.abs(flightstate.positions(STATES, "earth_sun") - earth_sun[["x", "y", "z"]].to_numpy() * AU_IN_METRES).max()
RECORD_TEXT = Path(EPHEM_ROWS["roman_object_record.txt"]["_path"]).read_text(encoding="utf-8")
solution = re.search(r"Post-launch trajectory from (.+?) on (\d{4})-([A-Za-z]{3})-(\d{2})", RECORD_TEXT)
tracking = re.search(r"Last tracking data was\s+([A-Za-z]+) (\d+)", RECORD_TEXT)
LAST_TRACKING_UTC = datetime.strptime(f"{solution.group(2)} {tracking.group(1)} {tracking.group(2)}", "%Y %B %d").replace(tzinfo=UTC)
TRAJECTORY_FILES = re.findall(r"^\s*(RST_\S+)\s+(\d{4}-\w{3}-\d{2} \d{2}:\d{2})\s+(\d{4}-\w{3}-\d{2} \d{2}:\d{2})", RECORD_TEXT, flags=re.M)
UTC_TIMES = rc.tdb_to_utc(roman_sun["datetime_jd"].to_numpy())
LAUNCH_UTC = datetime.strptime(MISSION_STATE["attributes"]["launch_epoch"]["value"], "%Y-%m-%dT%H:%M:%SZ").replace(tzinfo=UTC)
SECONDS = np.array([(t - LAUNCH_UTC).total_seconds() for t in UTC_TIMES])
SAMPLE_SOURCE = np.where(np.array(UTC_TIMES) < LAST_TRACKING_UTC, "tracking_solution", "prediction")
display(pd.DataFrame([{"samples": len(STATES), "first_utc": UTC_TIMES[0].isoformat(), "last_utc": UTC_TIMES[-1].isoformat(), "solution": solution.group(0), "last_tracking_utc": LAST_TRACKING_UTC.date().isoformat(), "tracking_samples": int((SAMPLE_SOURCE == "tracking_solution").sum()), "prediction_samples": int((SAMPLE_SOURCE == "prediction").sum()), "earth_position_max_diff_m": float(earth_check), "trajectory_files": len(TRAJECTORY_FILES)}]))
display(pd.DataFrame(TRAJECTORY_FILES, columns=["file", "start_tdb", "end_tdb"]))
stage.done("MEASURED", samples=len(STATES), tracking=int((SAMPLE_SOURCE == "tracking_solution").sum()), prediction=int((SAMPLE_SOURCE == "prediction").sum()), earth_check_m=round(float(earth_check), 3))

# %% [markdown]
# #### 6.3.2 Nominal Attitude & Sun
#
# No attitude telemetry is public. The repository's roll tables hold the Sun in the body X-Z plane (`y2sun` is 90 degrees in every row) with the field of regard bounding the Sun's angle from the boresight; the nominal attitude puts the Sun at the declared pitch from the sun-shield normal, inside that band, and leans the boresight toward the declared reference. The Sun's illuminance at 1 AU integrates the TSIS-1 spectrum against the CIE photopic function over the render band and scales with the inverse square of the Horizons solar distance.

# %%
# derive the roll-table band, the nominal attitude series, the scene-frame Sun and Earth, and the Sun illuminance
stage = report.start("ATTITUDE", pitch_deg=NOMINAL_PITCH_DEG, reference=NOMINAL_REFERENCE)
TECH_DIR = RUN.dir("tools") / "technical_repository"
if TECH_DIR.exists():
    shutil.rmtree(TECH_DIR)
TECH_DIR.mkdir(parents=True)
subprocess.run(["tar", "-xzf", TECH_ROW["_path"], "-C", str(TECH_DIR)], check=True)
ROLL_DIR = next(TECH_DIR.glob("*/roman_technical_information/data/Observatory/RollAngles"))
BAND = rc.roll_table_band(ROLL_DIR)
if abs(NOMINAL_PITCH_DEG) > BAND["pitch_band_deg"]:
    raise ValueError(f"nominal pitch {NOMINAL_PITCH_DEG} deg lies outside the field-of-regard band {BAND['pitch_band_deg']:.1f} deg the roll tables imply")
sc_sun = flightstate.positions(STATES, "sc_sun")
sc_earth = flightstate.positions(STATES, "sc_earth")
SUN_DIR_I = rc.unit(-sc_sun)
EARTH_DIR_I = rc.unit(-sc_earth)
R_IB = rc.nominal_attitude(SUN_DIR_I, np.asarray(NOMINAL_REFERENCE, dtype=float), NOMINAL_PITCH_DEG)
M_OBS_SCENE = rc.obs_to_scene(MODEL["scene_frame"])
R_I_SCENE = np.einsum("nij,kj->nik", R_IB, M_OBS_SCENE)
SUN_SCENE = np.einsum("ij,njk,nk->ni", M_OBS_SCENE, np.transpose(R_IB, (0, 2, 1)), SUN_DIR_I)
EARTH_SCENE = np.einsum("ij,njk,nk->ni", M_OBS_SCENE, np.transpose(R_IB, (0, 2, 1)), EARTH_DIR_I)
QUATS = np.array([flightstate.quat_wxyz_from_matrix(m) for m in R_I_SCENE])
SOLAR_AU = np.linalg.norm(sc_sun, axis=1) / AU_IN_METRES
spectrum = pd.read_csv(SOLAR_SPECTRUM_CSV)
spectrum.columns = ["wavelength_nm", "irradiance_w_m2_nm", "uncertainty_w_m2_nm"]
PHOTOMETRY = spectral.irradiance_to_illuminance(spectrum, spectral.load_cmf(CIE_CMF_CSV), band_nm=ENVIRONMENT_BAND_NM)
ILLUMINANCE = PHOTOMETRY["illuminance_lux"] / SOLAR_AU**2
x2sun = np.degrees(np.arccos(np.clip(np.einsum("ni,ni->n", R_IB[:, :, 0], SUN_DIR_I), -1, 1)))
y2sun = np.degrees(np.arccos(np.clip(np.einsum("ni,ni->n", R_IB[:, :, 1], SUN_DIR_I), -1, 1)))
ATTITUDE_OK = bool(np.allclose(y2sun, 90.0, atol=1e-6) and np.allclose(x2sun, 90.0 - NOMINAL_PITCH_DEG, atol=1e-6))
display(pd.DataFrame([{**{k: v for k, v in BAND.items() if k != "files"}, "tables": len(BAND["files"]), "x2sun_nominal_deg": float(x2sun.mean()), "y2sun_nominal_deg": float(y2sun.mean()), "sun_direction_scene": np.round(SUN_SCENE[0], 6).tolist(), "illuminance_1au_lux": round(PHOTOMETRY["illuminance_lux"], 1), "solar_distance_au_range": [round(float(SOLAR_AU.min()), 5), round(float(SOLAR_AU.max()), 5)], "attitude_rule_holds": ATTITUDE_OK}]))
stage.done("MEASURED" if ATTITUDE_OK else "FAILED", pitch_band_deg=round(BAND["pitch_band_deg"], 2), illuminance_1au_lux=round(PHOTOMETRY["illuminance_lux"], 1), au_min=round(float(SOLAR_AU.min()), 5), au_max=round(float(SOLAR_AU.max()), 5))

# %% [markdown]
# #### 6.3.3 Milestones, Default Epoch & Layer
#
# Milestones carry the UTC times NASA reported; the L2 insertion is a projection without a time. A second layer carries the same track without lights, for a consumer that brings its own environment. The Sun light is fixed at the default epoch (the last tracking-based sample unless a knob names another), and every epoch's Sun and Earth direction, distance and illuminance ride as time samples on `/World/FlightState`.

# %%
# assemble milestones, pick the default epoch, author the flight-state layer, and plot the trajectory
stage = report.start("FLIGHT STATE LAYER", samples=len(SECONDS))
MILESTONES = []
for name, row in MISSION_STATE["attributes"].items():
    stamp = row["value"] if isinstance(row["value"], str) and row["value"].endswith("Z") else None
    dated = {k: v for k, v in row.items() if k.endswith(("_utc_date", "utc_dates")) or k == "propellant_used_kg"}
    if stamp or dated or row.get("state") == "projected":
        t = datetime.strptime(stamp, "%Y-%m-%dT%H:%M:%SZ").replace(tzinfo=UTC) if stamp else None
        MILESTONES.append({"name": name, "utc": stamp or "", "seconds_since_launch": (t - LAUNCH_UTC).total_seconds() if t else "", "state": row.get("state", ""), "dated": json.dumps(dated), "value": json.dumps(row["value"]), "source": row["sources"][0]["url"]})
        stage.step(milestone=name, utc=stamp or "undated", state=row.get("state", ""))
if EPOCH_UTC:
    target = datetime.strptime(EPOCH_UTC, "%Y-%m-%dT%H:%M:%SZ").replace(tzinfo=UTC)
    DEFAULT_INDEX = int(np.argmin([abs((t - target).total_seconds()) for t in UTC_TIMES]))
else:
    DEFAULT_INDEX = int(np.where(SAMPLE_SOURCE == "tracking_solution")[0][-1])
SAMPLES = {"seconds_since_launch": SECONDS.tolist(), "utc": [t.strftime("%Y-%m-%dT%H:%M:%SZ") for t in UTC_TIMES], "position_heliocentric_m": sc_sun.tolist(), "position_geocentric_m": sc_earth.tolist(), "attitude_quat_wxyz": QUATS.tolist(), "sun_direction_scene": SUN_SCENE.tolist(), "earth_direction_scene": EARTH_SCENE.tolist(), "solar_distance_au": SOLAR_AU.tolist(), "sun_illuminance_lux": ILLUMINANCE.tolist(), "sample_source": SAMPLE_SOURCE.tolist()}
SUN_SPEC = {"angle_deg": SUN_ANGULAR_DIAMETER_DEG, "rgb_linear_luma1": list(PHOTOMETRY["rgb_linear_luma1"]), "illuminance_lux_1au": PHOTOMETRY["illuminance_lux"], "band_nm": list(ENVIRONMENT_BAND_NM), "derived_from": f"TSIS-1 HSRS ({SOLAR_SPECTRUM_CSV.name}, sha256 {SPECTRUM_SHA[:16]}) against CIE 1931 ybar over {ENVIRONMENT_BAND_NM[0]:.0f}-{ENVIRONMENT_BAND_NM[1]:.0f} nm at {spectral.LUMINOUS_EFFICACY_LM_PER_W} lm/W, scaled by the inverse square of the Horizons solar distance"}
STARS = {"texture": str(STARMAP), "intensity": 1.0, "rationale": "the star map has no established absolute radiometric scale and its orientation is not registered to the inertial frame, so it stays camera-visible and lights nothing"}
FLIGHT_RECORD = {"horizons": {"command": SOURCES["trajectory"]["command"], "solution": solution.group(0), "last_tracking_utc_date": LAST_TRACKING_UTC.date().isoformat(), "trajectory_files": [list(f) for f in TRAJECTORY_FILES], "tables": {n: {"sha256": r["sha256"], "retrieved_at_utc": r["retrieved_at_utc"]} for n, r in EPHEM_ROWS.items()}}, "frame": "positions in metres on the J2000 ecliptic; orient takes the scene frame to that inertial frame", "attitude": {"source": "nominal_roll_table", "pitch_deg": NOMINAL_PITCH_DEG, "reference_direction_ecliptic": list(NOMINAL_REFERENCE), "band": {k: v for k, v in BAND.items() if k != "files"}, "observatory_axes": MODEL["observatory_axes"]}, "time_codes": "seconds since launch_epoch, timeCodesPerSecond 1", "default_epoch_utc": SAMPLES["utc"][DEFAULT_INDEX], "sample_counts": {"tracking_solution": int((SAMPLE_SOURCE == "tracking_solution").sum()), "prediction": int((SAMPLE_SOURCE == "prediction").sum())}}
FLIGHT_LAYER = rc.author_flight_state_layer(PACKAGE / "layers" / "flight_state_v1.usda", launch_utc=LAUNCH_UTC, samples=SAMPLES, default_index=DEFAULT_INDEX, sun=SUN_SPEC, stars=STARS, milestones=MILESTONES, record=FLIGHT_RECORD)
# the same track without lights, for a consumer that brings its own environment (the roman_inspect_scene rebuild carries this one)
FLIGHT_TRACK_LAYER = rc.author_flight_state_layer(PACKAGE / "layers" / "flight_track_v1.usda", launch_utc=LAUNCH_UTC, samples=SAMPLES, default_index=DEFAULT_INDEX, sun=SUN_SPEC, stars=None, milestones=MILESTONES, record=FLIGHT_RECORD, environment=False)
SERIES = pd.DataFrame({k: v for k, v in SAMPLES.items() if k in ("seconds_since_launch", "utc", "solar_distance_au", "sun_illuminance_lux", "sample_source")})
for i, axis in enumerate("xyz"):
    SERIES[f"helio_{axis}_m"] = sc_sun[:, i]
    SERIES[f"geo_{axis}_m"] = sc_earth[:, i]
    SERIES[f"earth_dir_scene_{axis}"] = EARTH_SCENE[:, i]
SERIES_PATH = PACKAGE / "reports" / "flight_state_samples.parquet"
SERIES.to_parquet(SERIES_PATH, index=False)
RUN.register(SERIES_PATH, role="table")
# plot range from Earth and distance to the collinear L2 point with the prediction span shaded
earth_helio = flightstate.positions(STATES, "earth_sun")
l2 = earth_helio * (1.0 + (EARTH_SUN_MASS_RATIO / 3.0) ** (1.0 / 3.0))
days = SECONDS / 86400.0
fig, axes = plt.subplots(1, 2, figsize=(13, 4.4))
axes[0].plot(days, np.linalg.norm(sc_earth, axis=1) / 1e6, color=figures.ACCENT, label="range from Earth")
axes[0].plot(days, np.linalg.norm(sc_sun - l2, axis=1) / 1e6, color="#4da3ff", label="distance to collinear L2")
pred = SAMPLE_SOURCE == "prediction"
if pred.any():
    axes[0].axvspan(days[pred][0], days[-1], color="#3a3a3a", alpha=0.5, label="Horizons prediction")
for m in MILESTONES:
    if m["seconds_since_launch"] != "":
        axes[0].axvline(float(m["seconds_since_launch"]) / 86400.0, color="#e5c07b", lw=0.6, alpha=0.7)
axes[0].axvline(days[DEFAULT_INDEX], color="#ff8c42", lw=1.2, label="default Sun epoch")
axes[0].set_xlabel("days since launch")
axes[0].set_ylabel("thousand km")
axes[0].set_title("Roman range from Earth and from the collinear L2 point")
axes[0].legend(fontsize=7)
axes[1].plot(days, ILLUMINANCE / 1e3, color=figures.ACCENT)
axes[1].set_xlabel("days since launch")
axes[1].set_ylabel("klux")
axes[1].set_title("Sun illuminance at Roman (400-700 nm)")
TRAJ_FIG = figures.publish(fig, RUN.dir("figures") / "flight_state.png", subject="Roman range from Earth and L2 and the Sun illuminance from the Horizons tables", sidecar={"run_id": RUN.run_id, "default_epoch_utc": SAMPLES["utc"][DEFAULT_INDEX], "samples": len(SECONDS), "flight_record": FLIGHT_RECORD["sample_counts"]}, dpi=FIGURE_DPI)
display(pd.DataFrame(MILESTONES)[["name", "utc", "state", "dated"]])
RUN.register(FLIGHT_LAYER, role="layer")
RUN.register(FLIGHT_TRACK_LAYER, role="layer")
stage.done("MEASURED", default_epoch=SAMPLES["utc"][DEFAULT_INDEX], milestones=len(MILESTONES), layer_bytes=FLIGHT_LAYER.stat().st_size, track_layer_bytes=FLIGHT_TRACK_LAYER.stat().st_size)

# %% [markdown]
# ## 7. Package Assembly
#
# ### 7.1 Root, Frames Note, Manifest & Composition Check
#
# The root composes the three layers strongest first, and the material network (every glTF material with its factors and textures, joined to the package source) rides beside it for the v4 rebuild. The package must open with no unresolved layer or asset (the converter's `gltf/pbr.mdl` resolves through the renderer's MDL search path, which the composition check allows by name), and no file may name a private folder.

# %%
# author the root, the coordinate-frames note and the asset manifest, then check composition and private paths
TEL.set_phase("package")
stage = report.start("PACKAGE", root=PACKAGE / f"{PACKAGE_NAME}.usda")
ROOT_LAYER = rc.author_root(PACKAGE / f"{PACKAGE_NAME}.usda", sublayers=["./layers/flight_state_v1.usda", "./layers/technical_metadata_v1.usda", "./layers/geometry_v004.usda"], record={"name": PACKAGE_NAME, "run_id": RUN.run_id, "code_commit": GIT["commit"], "source_glb_sha256": GLB_ROW["sha256"], "task_cards": ["G1-25", "G1-28"]})
# the material network the v4 rebuild's subtree, materials and look-dev stages read: every glTF material with its factors and textures, joined to the package source by exact name
NETWORK_PATH = PACKAGE / "reports" / "shading_network_v004.json"
# run from the package root so the network names its stage by the package-relative path the published version keeps
network_run = subprocess.run([sys.executable, "-m", "programs.gltf_network", "--glb", str(GLB), "--stage", f"source/{RAW_USD.name}", "--out", str(NETWORK_PATH)], cwd=PACKAGE, env={**os.environ, "PYTHONPATH": str(TEAM_ROOT / "src")}, capture_output=True, text=True)
print("\n".join(line for line in network_run.stdout.splitlines() if line.startswith("[")), flush=True)
if network_run.returncode != 0:
    raise RuntimeError(f"shading network derivation failed: {network_run.stderr[-1500:]}")
NETWORK = json.loads(NETWORK_PATH.read_text(encoding="utf-8"))
if NETWORK["stage_join"]["materials_unresolved"]:
    raise RuntimeError(f"materials absent from the package source: {NETWORK['stage_join']['materials_unresolved']}")
RUN.register(NETWORK_PATH, role="report")
root_stage = Usd.Stage.Open(str(ROOT_LAYER))
UNRESOLVED = candidate.unresolved_assets(ROOT_LAYER)
root_box = UsdGeom.BBoxCache(Usd.TimeCode.Default(), [UsdGeom.Tokens.default_, UsdGeom.Tokens.render]).ComputeWorldBound(root_stage.GetPrimAtPath("/World")).ComputeAlignedRange()
ROOT_EXTENT = np.array(root_box.GetMax()) - np.array(root_box.GetMin())
FRAMES_MD = PACKAGE / "coordinate_frames.md"
FRAMES_MD.write_text("\n".join([
    "# Coordinate Frames",
    "",
    f"Measured on the composed package by run {RUN.run_id}. Values are read from the stage, not declared.",
    "",
    "## Stage Convention",
    "",
    f"- **up_axis:** {UsdGeom.GetStageUpAxis(root_stage)}",
    f"- **meters_per_unit:** {UsdGeom.GetStageMetersPerUnit(root_stage):g}",
    "- **default_prim:** World",
    f"- **target_extent_m:** {', '.join(f'{v:.3f}' for v in ROOT_EXTENT)}",
    "- **origin:** the centre of the target's axis-aligned bounds",
    "",
    "## Body Axes",
    "",
    f"- **scene frame:** boresight (toward the aperture) {MODEL['scene_frame']['boresight_axis']}, sun-shield normal {MODEL['scene_frame']['sun_axis']}; the frame every earlier Roman version uses",
    f"- **observatory frame of the technical repository:** +X boresight, +Z sun-shield normal; scene = M x observatory with M columns {np.round(M_OBS_SCENE, 3).T.tolist()}",
    "",
    "## Scale",
    "",
    f"- **rule:** {SCALE_RULE}, {M_PER_GLTF:.6f} m per glTF unit; reports/scale_validation.csv lists every reference's residual at this scale and at the mirror anchor",
    "",
    "## Flight State",
    "",
    f"- **time codes:** seconds since launch {MISSION_STATE['attributes']['launch_epoch']['value']}, one per second",
    "- **position:** /World/FlightState translate is heliocentric, J2000 ecliptic, metres; dt:position_geocentric_m is geocentric",
    "- **orient:** takes the scene frame to the J2000 ecliptic under the nominal attitude (no telemetry)",
    f"- **default Sun epoch:** {SAMPLES['utc'][DEFAULT_INDEX]}",
    "",
]) + "\n", encoding="utf-8")
PRIVATE_PATTERN = re.compile(rb"/data/scratch2?/|/home/")
PRIVATE_HITS = [str(p.relative_to(PACKAGE)) for p in PACKAGE.rglob("*") if p.is_file() and PRIVATE_PATTERN.search(p.read_bytes())]
PROVENANCE = {"layers": "derived: authored by this run from the measured source", "source": "verbatim omni.kit.asset_converter output of the NASA GLB", "reports": "derived: measurements and checks of this run", "validation_renders": "derived: RTX path-traced renders of this run", "discrepancy_cards": "derived: findings of this run"}
COMPOSITION_OK = not UNRESOLVED and not PRIVATE_HITS
display(pd.DataFrame([{"unresolved": len(UNRESOLVED), "private_path_files": len(PRIVATE_HITS), "root_extent_m": np.round(ROOT_EXTENT, 3).tolist(), "files": sum(1 for p in PACKAGE.rglob('*') if p.is_file())}]))
if UNRESOLVED or PRIVATE_HITS:
    display(pd.DataFrame({"unresolved": pd.Series(UNRESOLVED, dtype=str), "private": pd.Series(PRIVATE_HITS, dtype=str)}))
stage.done("MEASURED" if COMPOSITION_OK else "FAILED", unresolved=len(UNRESOLVED), private=len(PRIVATE_HITS), extent_m=np.round(ROOT_EXTENT, 3).tolist())

# %% [markdown]
# ## 8. Final Configuration Match
#
# ### 8.1 SVS Frames & Silhouette Fit
#
# The SVS 14971 ProRes 4444 spin carries alpha, so each sampled frame gives an exact silhouette. The package mesh, at the adopted scale and alignment, is rasterised on the GPU; each frame's camera is fitted by a coarse search over view angles about the spin axis with distance and offset solved from silhouette moments, then refined by Nelder-Mead on intersection over union. Because the animation is one spin in front of a fixed camera, the reported match is a single camera whose azimuth advances with the spin, seeded from the free fits and refined on the mean IoU over all frames; the independent per-frame search is kept beside it; where the joint camera scores higher, the single-frame search stopped at a local optimum. Independent views (the search grid, every frame of one spin-camera evaluation) are rasterised together in one kernel launch per batch; the fit writes a progress record and a per-frame result as it goes, and a finished fit is cached under a key of everything that changes it.

# %%
# extract SVS frames, fit a camera per frame on the GPU, and tabulate silhouette intersection over union
TEL.set_phase("final_configuration")
stage = report.start("SVS MATCH", samples=SVS_SAMPLES, fit_px=f"{SVS_FIT_WIDTH}x{SVS_FIT_HEIGHT}")
SVS_VIDEO = Path(SVS_ROWS["Roman2025_360Spin_ProRes4444Alpha_3840x2160_30.mov"]["_path"])
VIDEO_INFO = silhouette.probe_video(SVS_VIDEO)
FRAME_IDS = [int(round(k * VIDEO_INFO["frames"] / SVS_SAMPLES)) for k in range(SVS_SAMPLES)]
SVS_DIR = RUN.dir("svs")
SVS_FRAMES = silhouette.extract_frames(SVS_VIDEO, SVS_DIR / "frames", frame_indices=FRAME_IDS, fps=VIDEO_INFO["fps"], width=SVS_FIT_WIDTH, height=SVS_FIT_HEIGHT)
all_nodes = [r["node"] for r in INSTANCES]
mesh_pts, mesh_faces = rc.instance_geometry(GLTF, GLB_BIN, all_nodes)
mesh_scene = (mesh_pts @ ROTATION.T) * M_PER_GLTF - CENTRE
RASTER = silhouette.Rasteriser(mesh_scene, mesh_faces, width=SVS_FIT_WIDTH, height=SVS_FIT_HEIGHT, focal_mm=SVS_FOCAL_MM, aperture_mm=SVS_APERTURE_MM, block=SVS_RASTER_BLOCK, batch=SVS_RASTER_BATCH)
RADIUS = float(np.linalg.norm(mesh_scene.max(axis=0) - mesh_scene.min(axis=0)) / 2.0)
print(f"[SVS raster] device={cp.cuda.runtime.getDeviceProperties(cp.cuda.Device().id)['name'].decode()} vertices={RASTER.nv:,} faces={RASTER.nf:,} px={RASTER.w}x{RASTER.h} batch={RASTER.batch} block={RASTER.block}", flush=True)
FIT_DIR = SVS_DIR / "fits"
FIT_DIR.mkdir(parents=True, exist_ok=True)
FIT_PROGRESS = SVS_DIR / "fit_progress.json"
_last_progress = [0.0]

def fit_progress(event: dict, frame: int | None = None) -> None:
    """Record the fit's latest step on disk at the progress cadence, so a silent GPU fit still shows liveness."""
    now = time.monotonic()
    if now - _last_progress[0] < SVS_PROGRESS_S and not str(event.get("phase", "")).endswith(("done", "grid", "starts")):
        return
    _last_progress[0] = now
    record = {"frame": frame, **event, "launches": RASTER.launches, "utc": datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")}
    tmp = FIT_PROGRESS.with_suffix(".tmp")
    tmp.write_text(json.dumps(record) + "\n", encoding="utf-8")
    tmp.replace(FIT_PROGRESS)
    print(f"[SVS progress] {' '.join(f'{k}={v:.4f}' if isinstance(v, float) else f'{k}={v}' for k, v in record.items())}", flush=True)

# the fit is keyed by everything that changes it, so a rerun of this experiment reuses a finished fit instead of repeating it
SVS_FIT_KEY = cache.cache_key(knobs={"samples": SVS_SAMPLES, "frames": FRAME_IDS, "px": f"{SVS_FIT_WIDTH}x{SVS_FIT_HEIGHT}", "focal_mm": SVS_FOCAL_MM, "aperture_mm": SVS_APERTURE_MM, "alpha_threshold": SVS_ALPHA_THRESHOLD, "spin_axis": SVS_SPIN_AXIS, "az_step": SVS_AZ_STEP, "el_range": SVS_EL_RANGE, "roll_range": SVS_ROLL_RANGE, "refine_starts": SVS_REFINE_STARTS, "refine_iters": SVS_REFINE_ITERS},
                              code=[TEAM_ROOT / "src/dtlib/silhouette.py", TEAM_ROOT / "src/dtlib/roman_commissioning.py"],
                              extra={"video_sha256": SVS_ROWS["Roman2025_360Spin_ProRes4444Alpha_3840x2160_30.mov"]["sha256"], "glb_sha256": GLB_ROW["sha256"], "rotation": np.round(ROTATION, 12).tolist(), "m_per_gltf": repr(M_PER_GLTF), "centre": np.round(CENTRE, 12).tolist()})
svs_hit = CACHE.lookup(SVS_FIT_KEY)
FITS = []
if svs_hit is not None:
    cached = json.loads(svs_hit.path("svs_fit.json").read_text(encoding="utf-8"))
    by_frame = {row["frame"]: row for row in SVS_FRAMES}
    FITS = [{**f, "alpha": by_frame[f["frame"]]["alpha"], "rgb": by_frame[f["frame"]]["rgb"]} for f in cached["fits"]]
    SPIN, spin_s = cached["spin"], 0.0
    print(f"[SVS fit cached] key={SVS_FIT_KEY[:16]} frames={len(FITS)} spin_mean_iou={SPIN['mean_iou']:.4f} saved_s={cached['elapsed_s']:.0f}", flush=True)
else:
    fit_t0 = time.monotonic()
    for row in tqdm(SVS_FRAMES, desc="svs frames"):
        ref = silhouette.load_mask(Path(row["alpha"]), SVS_ALPHA_THRESHOLD)
        fit, seconds = silhouette.timed(silhouette.fit_frame, RASTER, ref, centre=np.zeros(3), radius=RADIUS, world_up=np.asarray(SVS_SPIN_AXIS, dtype=float), az_step=SVS_AZ_STEP, el_range=SVS_EL_RANGE, roll_range=SVS_ROLL_RANGE, refine_starts=SVS_REFINE_STARTS, refine_iters=SVS_REFINE_ITERS, progress=lambda e, fr=row["frame"]: fit_progress(e, fr))
        FITS.append({"frame": row["frame"], "spin_deg": 360.0 * row["frame"] / VIDEO_INFO["frames"], "free_iou": fit["iou"], "coarse_iou": fit["coarse_best_iou"], **fit["params"], "fit_s": round(seconds, 1), "free_fit": fit, "alpha": row["alpha"], "rgb": row["rgb"]})
        (FIT_DIR / f"frame_{row['frame']:05d}.json").write_text(json.dumps({k: v for k, v in FITS[-1].items() if k not in ("alpha", "rgb")}) + "\n", encoding="utf-8")
        print(f"[SVS frame] frame={row['frame']} spin_deg={FITS[-1]['spin_deg']:.1f} free_iou={fit['iou']:.4f} coarse={fit['coarse_best_iou']:.4f} az={fit['params']['azimuth_deg']:.1f} el={fit['params']['elevation_deg']:.1f} roll={fit['params']['roll_deg']:.1f} s={seconds:.1f} renders={RASTER.renders} launches={RASTER.launches}", flush=True)
    # the animation is one spin in front of a fixed camera, so a single camera with azimuth advancing by the spin is the honest match
    REFS = [silhouette.load_mask(Path(f["alpha"]), SVS_ALPHA_THRESHOLD) for f in FITS]
    print(f"[SVS spin fit] frames={len(FITS)} starts={2 * len(FITS)} refine_starts={SVS_REFINE_STARTS} refine_iters={SVS_REFINE_ITERS}", flush=True)
    SPIN, spin_s = silhouette.timed(silhouette.fit_spin, RASTER, REFS, [f["spin_deg"] for f in FITS], [f["free_fit"] for f in FITS], centre=np.zeros(3), world_up=np.asarray(SVS_SPIN_AXIS, dtype=float), refine_starts=SVS_REFINE_STARTS, refine_iters=SVS_REFINE_ITERS, progress=fit_progress)
    fit_record = RUN.write_json(SVS_DIR / "svs_fit.json", {"key": SVS_FIT_KEY, "elapsed_s": time.monotonic() - fit_t0, "renders": RASTER.renders, "launches": RASTER.launches, "fits": [{k: v for k, v in f.items() if k not in ("alpha", "rgb")} for f in FITS], "spin": SPIN}, role="report")
    CACHE.store(SVS_FIT_KEY, [fit_record], meta={"producer": "svs_silhouette_fit", "frames": len(FITS)}, elapsed_s=time.monotonic() - fit_t0)
REFS = [silhouette.load_mask(Path(f["alpha"]), SVS_ALPHA_THRESHOLD) for f in FITS]
for f, joint, ref in zip(FITS, SPIN["frames"], REFS, strict=True):
    fitted = RASTER.mask(np.array(joint["position"]), np.array(joint["look_at"]), np.array(joint["up"]))
    f["overlay"] = str(SVS_DIR / f"overlay_{f['frame']:05d}.png")
    Image.fromarray(silhouette.overlay(ref, fitted)).save(f["overlay"])
    f.update({"iou": joint["iou"], "position": joint["position"], "look_at": joint["look_at"], "up": joint["up"]})
print(f"[SVS spin fit] mean_iou={SPIN['mean_iou']:.4f} best_start={SPIN['best_start_mean_iou']:.4f} sign={SPIN['spin_sign']:+.0f} params={ {k: round(v, 3) for k, v in SPIN['params'].items()} } s={spin_s:.1f} renders={RASTER.renders}", flush=True)
FIT_TABLE = pd.DataFrame([{k: v for k, v in f.items() if k != "free_fit"} for f in FITS])
display(FIT_TABLE[["frame", "spin_deg", "iou", "free_iou", "coarse_iou", "azimuth_deg", "elevation_deg", "roll_deg", "distance_m", "fit_s"]])
display(pd.DataFrame([{"spin_camera_mean_iou": SPIN["mean_iou"], "spin_sign": SPIN["spin_sign"], **SPIN["params"], "fit_s": round(spin_s, 1)}]))
SVS_CSV = RUN.write_text(PACKAGE / "reports" / "svs_match.csv", FIT_TABLE.drop(columns=["alpha", "rgb", "overlay"]).to_csv(index=False), role="table")
RUN.write_json(PACKAGE / "reports" / "svs_spin_camera.json", {"video": VIDEO_INFO, "video_sha256": SVS_ROWS["Roman2025_360Spin_ProRes4444Alpha_3840x2160_30.mov"]["sha256"], "frames": FRAME_IDS, "spin_camera": SPIN, "free_fits": [{"frame": f["frame"], "iou": f["free_iou"], "params": f["free_fit"]["params"]} for f in FITS]}, role="report")
fig, ax = plt.subplots(figsize=(11, 3.8))
ax.plot(FIT_TABLE["spin_deg"], FIT_TABLE["iou"], "o-", color=figures.ACCENT, label="one camera for the whole spin")
ax.plot(FIT_TABLE["spin_deg"], FIT_TABLE["free_iou"], "s--", color="#4da3ff", lw=0.8, label="independent search per frame")
ax.set_xlabel("SVS spin position (deg)")
ax.set_ylabel("silhouette IoU")
ax.set_ylim(0, 1)
ax.legend(fontsize=8)
ax.set_title(f"Commissioning model against the SVS 14971 final configuration, spin-camera mean IoU {SPIN['mean_iou']:.3f}")
SVS_FIG = figures.publish(fig, RUN.dir("figures") / "svs_iou.png", subject="silhouette intersection over union per sampled SVS spin frame under one spin camera and under an independent search per frame", sidecar={"run_id": RUN.run_id, "video": VIDEO_INFO, "frames": FRAME_IDS, "iou": FIT_TABLE["iou"].round(5).tolist(), "free_iou": FIT_TABLE["free_iou"].round(5).tolist(), "spin_camera": SPIN["params"], "spin_sign": SPIN["spin_sign"]}, dpi=FIGURE_DPI)
stage.done("MEASURED", frames=len(FIT_TABLE), spin_mean_iou=round(SPIN["mean_iou"], 4), iou_min=round(float(FIT_TABLE["iou"].min()), 4), free_iou_median=round(float(FIT_TABLE["free_iou"].median()), 4), renders=RASTER.renders, launches=RASTER.launches, cached=svs_hit is not None)

# %% [markdown]
# ### 8.2 Path-Traced Renders At The Fitted Cameras
#
# Each fitted camera renders the package in the look-dev clean room under RTX path tracing at the shared clean-room exposure, and a sheet places the SVS frame, the render, and the silhouette overlay side by side.

# %%
# render the package at every fitted camera and compose the SVS match sheet
stage = report.start("SVS RENDERS", views=len(FITS), px=f"{SVS_RENDER_WIDTH}x{SVS_RENDER_HEIGHT}")
SVS_SPEC = RUN.dir("svs") / "svs_render_spec.json"
cleanroom_layer = lookdev.author_cleanroom(RUN.dir("svs") / "cleanroom_light.usda", radiance=CLEANROOM_RADIANCE)
svs_stage_path = RUN.dir("svs") / "svs_package_cleanroom.usda"
_s = Usd.Stage.CreateNew(str(svs_stage_path))
UsdGeom.SetStageUpAxis(_s, UsdGeom.Tokens.z)
UsdGeom.SetStageMetersPerUnit(_s, 1.0)
_s.GetRootLayer().subLayerPaths = [str(cleanroom_layer), str(ROOT_LAYER)]
for light in [p for p in _s.Traverse() if p.GetTypeName() in ("DistantLight", "DomeLight") and not str(p.GetPath()).startswith("/World/LookdevCleanroom")]:
    _s.OverridePrim(light.GetPath()).SetActive(False)
_s.SetDefaultPrim(_s.GetPrimAtPath("/World"))
_s.GetRootLayer().Save()
lookdev_report = json.loads(LOOKDEV_EXPOSURE_REPORT.read_text(encoding="utf-8"))
if lookdev_report.get("status") != "MEASURED":
    raise RuntimeError(f"{LOOKDEV_EXPOSURE_REPORT} is not a measured capture report")
CLEANROOM_EXPOSURE_S = float(lookdev_report["exposure"]["base"]["exposure_time_s"])
svs_views = [{"name": f"svs_{f['frame']:05d}", "position": f["position"], "look_at": f["look_at"], "up": f["up"], "focal_length_mm": SVS_FOCAL_MM, "horizontal_aperture_mm": SVS_APERTURE_MM, "vertical_aperture_mm": SVS_APERTURE_MM * SVS_RENDER_HEIGHT / SVS_RENDER_WIDTH} for f in FITS]
if abs(SVS_RENDER_HEIGHT / SVS_RENDER_WIDTH - SVS_FIT_HEIGHT / SVS_FIT_WIDTH) > 1e-9:
    raise ValueError("the SVS render and fit resolutions must share one aspect so the fitted cameras frame identically")
SVS_CAPTURE = renderstage.capture(name="svs_match", stage_path=svs_stage_path, views=svs_views, out_dir=RUN.dir("svs") / "renders", log_path=RUN.dir("logs") / "svs_capture.log", width=SVS_RENDER_WIDTH, height=SVS_RENDER_HEIGHT, total_spp=COMPARE_SPP, knobs=RENDER_KNOBS, exposure_mode="fixed", exposure_time_s=CLEANROOM_EXPOSURE_S, annotators="rgb,distance_to_camera", require_semantic_classes=0, max_unlabelled_fraction=1.0, timeout_s=RAW_IMPORT_TIMEOUT_S * 4, cache=CACHE)
if not SVS_CAPTURE.ok:
    raise RuntimeError(f"SVS-camera renders failed: {SVS_CAPTURE.reason}")
tile_w = SVS_RENDER_WIDTH // 2
tile_h = SVS_RENDER_HEIGHT // 2
sheet = cp.zeros((tile_h * len(FITS), tile_w * 3, 3), dtype=cp.uint8)
for i, f in enumerate(tqdm(FITS, desc="svs sheet rows")):
    tiles = [Image.open(f["rgb"]).convert("RGB"), Image.open(RUN.dir("svs") / "renders" / f"svs_{f['frame']:05d}__rgb.png").convert("RGB"), Image.open(f["overlay"]).convert("RGB")]
    for j, tile in enumerate(tiles):
        sheet[i * tile_h:(i + 1) * tile_h, j * tile_w:(j + 1) * tile_w] = cp.asarray(np.asarray(tile.resize((tile_w, tile_h), Image.LANCZOS)))
SVS_SHEET = SIDE / "svs_match_sheet.png"
Image.fromarray(cp.asnumpy(sheet)).save(SVS_SHEET)
(SIDE / "svs_match_sheet.sidecar.json").write_text(json.dumps({"schema": "dt-figure-sidecar-v1", "run_id": RUN.run_id, "columns": ["SVS 14971 frame (NASA GSFC Conceptual Image Lab)", "commissioning model, RTX path traced, clean room, fitted camera", "silhouette overlay: white both, red SVS only, cyan model only"], "rows": [{k: f[k] for k in ("frame", "spin_deg", "iou", "free_iou")} for f in FITS], "spin_camera": SPIN["params"], "spin_sign": SPIN["spin_sign"], "exposure_time_s": CLEANROOM_EXPOSURE_S, "exposure_from": str(LOOKDEV_EXPOSURE_REPORT), "total_spp": COMPARE_SPP, "video": VIDEO_INFO, "video_sha256": SVS_ROWS["Roman2025_360Spin_ProRes4444Alpha_3840x2160_30.mov"]["sha256"]}, indent=1) + "\n", encoding="utf-8")
RUN.register(SVS_SHEET, role="figure")
display(DisplayImage(filename=str(SVS_SHEET), width=900))
stage.done("MEASURED", views=len(svs_views), capture_status=SVS_CAPTURE.status, sheet=SVS_SHEET.name)

# %% [markdown]
# ## 9. Comparison Stills
#
# ### 9.1 Every Roman Version Through Shared Cameras
#
# The comparison tool renders NASA's 2015 model A conversion, every published Roman version and the new reference model through the same six whole-target cameras in the look-dev clean room at the shared exposure. Unlabelled source conversions carry no semantic classes, so their semantic floor is zero. A version whose stage does not compose is left out and named, never replaced silently.

# %%
# check each earlier version composes, write the run's comparison spec, and run the tool under a stall window
TEL.set_phase("comparison")
stage = report.start("COMPARISON", spec=COMPARISON_SPEC_TEMPLATE.name, workers=COMPARE_WORKERS)
spec = json.loads(COMPARISON_SPEC_TEMPLATE.read_text(encoding="utf-8"))
spec["exposure_from"] = str(LOOKDEV_EXPOSURE_REPORT)
spec["scenes"][PACKAGE_NAME] = {"path": str(ROOT_LAYER), "root": "/World", "require_semantic_classes": 0, "max_unlabelled_fraction": 1.0, "annotators": "rgb,distance_to_camera,normals,instance_segmentation"}
COMPOSE_ROWS = []
for name, entry in list(spec["scenes"].items()):
    path = Path(entry if isinstance(entry, str) else entry["path"])
    missing = candidate.unresolved_assets(path)
    version_stage = Usd.Stage.Open(str(path))
    used = [layer.realPath or layer.identifier for layer in version_stage.GetUsedLayers()]
    # the package under construction lives in the attempt until sealing; section 7.1 checks its own files
    private = [] if name == PACKAGE_NAME else [p for p in used if PRIVATE_PATTERN.search(p.encode())]
    del version_stage
    COMPOSE_ROWS.append({"version": name, "path": str(path), "unresolved": len(missing), "private_layers": len(private), "first_issue": (missing or private or [""])[0], "rendered": not missing and not private})
    stage.step(version=name, unresolved=len(missing), private_layers=len(private), rendered=COMPOSE_ROWS[-1]["rendered"])
    if missing or private:
        spec["scenes"].pop(name)
COMPOSE_TABLE = pd.DataFrame(COMPOSE_ROWS)
display(COMPOSE_TABLE)
COMPARE_SPEC = RUN.dir("tools") / "roman_comparison_spec.json"
COMPARE_SPEC.write_text(json.dumps(spec, indent=1) + "\n", encoding="utf-8")
COMPARE_OUT = RUN.dir("tools") / "comparison"


def run_tool(argv: list[str], *, log: Path, watch: Path, env: dict) -> int:
    """Run a tool inside the allocation under a stall window on its log and outputs, printing liveness evidence before any termination."""
    log.parent.mkdir(parents=True, exist_ok=True)
    with log.open("w", encoding="utf-8") as handle:
        proc = subprocess.Popen(argv, stdout=handle, stderr=subprocess.STDOUT, env={**os.environ, **env}, start_new_session=True)
        # liveness is the newest write under the tool's log and outputs, timed on a monotonic clock
        last_mtime, last_size, last_change = -1.0, -1, time.monotonic()
        while proc.poll() is None:
            time.sleep(TOOL_POLL_S)
            newest = max([log.stat().st_mtime] + ([p.stat().st_mtime for p in watch.rglob("*") if p.is_file()] if watch.exists() else []))
            size = log.stat().st_size
            if newest > last_mtime or size != last_size:
                last_mtime, last_size, last_change = newest, size, time.monotonic()
            stalled = time.monotonic() - last_change
            print(f"[TOOL heartbeat] {Path(argv[2]).name} log_bytes={size:,} stalled_s={stalled:.0f}", flush=True)
            if stalled > TOOL_STALL_S:
                print(f"[TOOL stall verdict] pid={proc.pid} state={subprocess.run(['ps', '-o', 'stat=', '-p', str(proc.pid)], capture_output=True, text=True).stdout.strip()} log_bytes={size} stalled_s={stalled:.0f} window_s={TOOL_STALL_S}: terminating", flush=True)
                os.killpg(proc.pid, 15)
                proc.wait()
                return 124
    print(log.read_text(encoding="utf-8")[-1500:], flush=True)
    return proc.returncode


COMPARE_CODE = run_tool([sys.executable, "-u", str(TEAM_ROOT / "tools/render_version_comparison.py"), str(COMPARE_SPEC), "--out-dir", str(COMPARE_OUT)], log=RUN.dir("logs") / "comparison.log", watch=COMPARE_OUT, env={"DT_COMPARE_WIDTH": str(COMPARE_WIDTH), "DT_COMPARE_HEIGHT": str(COMPARE_HEIGHT), "DT_COMPARE_TOTAL_SPP": str(COMPARE_SPP), "DT_COMPARE_WORKERS": str(COMPARE_WORKERS), "DT_RUN_MODE": K.run_mode})
if COMPARE_CODE != 0:
    raise RuntimeError(f"comparison tool exited {COMPARE_CODE}; see {RUN.dir('logs') / 'comparison.log'}")
COMPARE_MANIFEST = json.loads((COMPARE_OUT / "comparison_manifest.json").read_text(encoding="utf-8"))
display(pd.DataFrame([{"version": n, "status": c["status"], "elapsed_s": c["elapsed_s"]} for n, c in COMPARE_MANIFEST["captures"].items()]))
stage.done("MEASURED", versions=len(COMPARE_MANIFEST["captures"]), views=len(COMPARE_MANIFEST["views"]), left_out=int((~COMPOSE_TABLE["rendered"]).sum()), left_out_names=",".join(COMPOSE_TABLE.loc[~COMPOSE_TABLE["rendered"], "version"]) or "none")

# %% [markdown]
# ### 9.2 Side-By-Side Composites & Validation Renders
#
# For each view the versions are laid side by side in release order with a label bar, on the GPU; the reference model's own renders and sidecars become the package's validation renders.

# %%
# compose one labelled side-by-side image per view and a contact sheet, and copy the package's validation renders
stage = report.start("COMPOSITES", views=len(COMPARE_MANIFEST["views"]))
ORDER = [n for n in spec["scenes"]]
VIEW_NAMES = [v["name"] for v in COMPARE_MANIFEST["views"]]
LABEL_H = max(24, COMPARE_HEIGHT // 24)
COMPOSITES = []
LABELS = spec.get("labels", {})
LABEL_FONT = ImageFont.load_default(size=int(LABEL_H * 0.6))
for view in tqdm(VIEW_NAMES, desc="composites"):
    tiles = [np.asarray(Image.open(COMPARE_OUT / "renders" / name / f"{view}__rgb.png").convert("RGB")) for name in ORDER]
    h, w = tiles[0].shape[:2]
    canvas = cp.full((h + LABEL_H, w * len(tiles), 3), 18, dtype=cp.uint8)
    for i, tile in enumerate(tiles):
        canvas[LABEL_H:, i * w:(i + 1) * w] = cp.asarray(tile)
    img = Image.fromarray(cp.asnumpy(canvas))
    draw = ImageDraw.Draw(img)
    for i, name in enumerate(ORDER):
        draw.text((i * w + 8, int(LABEL_H * 0.15)), LABELS.get(name, name), fill=(118, 185, 0), font=LABEL_FONT)
    out = SIDE / f"roman_versions_{view}.png"
    img.save(out)
    (SIDE / f"roman_versions_{view}.sidecar.json").write_text(json.dumps({"schema": "dt-figure-sidecar-v1", "run_id": RUN.run_id, "view": next(v for v in COMPARE_MANIFEST["views"] if v["name"] == view), "versions": {n: COMPARE_MANIFEST["scenes"][n] for n in ORDER}, "exposure_time_s": COMPARE_MANIFEST["captures"][ORDER[0]]["exposure_time_s"].get(view), "total_spp": COMPARE_SPP, "width": COMPARE_WIDTH, "height": COMPARE_HEIGHT, "renders": {n: str(COMPARE_OUT / "renders" / n / f"{view}__rgb.png") for n in ORDER}}, indent=1, default=str) + "\n", encoding="utf-8")
    COMPOSITES.append(out)
    RUN.register(out, role="figure")
thumbs = [np.asarray(Image.open(p).convert("RGB").resize((Image.open(p).width // 3, Image.open(p).height // 3), Image.LANCZOS)) for p in COMPOSITES]
CONTACT = SIDE / "roman_versions_contact_sheet.png"
Image.fromarray(np.vstack(thumbs)).save(CONTACT)
LEFT_OUT = [{"version": r["version"], "published_root": r["path"], "reason": "an unresolved asset" if r["unresolved"] else "composes only through a layer in a private folder"} for r in COMPOSE_ROWS if not r["rendered"]]
(SIDE / "roman_versions_contact_sheet.sidecar.json").write_text(json.dumps({"schema": "dt-figure-sidecar-v1", "run_id": RUN.run_id, "rows": VIEW_NAMES, "columns": ORDER, "composites": [p.name for p in COMPOSITES], "left_out": LEFT_OUT}, indent=1) + "\n", encoding="utf-8")
for p in (COMPARE_OUT / "renders" / PACKAGE_NAME).glob("*"):
    if p.suffix in (".png", ".json"):
        shutil.copy2(p, PACKAGE / "validation_renders" / p.name)
display(DisplayImage(filename=str(CONTACT), width=1100))
stage.done("MEASURED", composites=len(COMPOSITES), contact=CONTACT.name, validation_files=sum(1 for _ in (PACKAGE / "validation_renders").iterdir()))

# %% [markdown]
# ## 10. Orbit Loops
#
# ### 10.1 Clean-Room & Space Loops
#
# Two seamless loops orbit the reference model at evenly spaced azimuths and one distance. The clean-room loop holds the shared clean-room exposure; the space loop uses the flight-state Sun fixed at the default epoch and the star map as background (display gain recorded), metered once on its first frame and held. Frames split across capture owners by disjoint frame ids and encode with NVENC.

# %%
# run the orbit tool for both lightings under a stall window and display each poster
TEL.set_phase("orbit_loops")
stage = report.start("ORBITS", frames=ORBIT_FRAMES, workers=ORBIT_WORKERS, px=f"{ORBIT_WIDTH}x{ORBIT_HEIGHT}", spp=ORBIT_SPP)
LOOPS = {}
# the sun shield shades most of the observatory, so the space loop meters once on the frame facing the Sun's azimuth
SUN_AZIMUTH_DEG = float(np.degrees(np.arctan2(SUN_SCENE[DEFAULT_INDEX][1], SUN_SCENE[DEFAULT_INDEX][0])) % 360.0)
print(f"[ORBITS sun] default_epoch={SAMPLES['utc'][DEFAULT_INDEX]} sun_direction_scene={np.round(SUN_SCENE[DEFAULT_INDEX], 4).tolist()} sun_azimuth_deg={SUN_AZIMUTH_DEG:.2f} meter_on=space loop frame nearest this azimuth", flush=True)
for lighting in ("cleanroom", "space"):
    name = f"{PACKAGE_NAME}_orbit_{lighting}"
    loop_spec = {"name": name, "target": TARGET, "scene": str(ROOT_LAYER), "root": "/World", "up": [0.0, 0.0, 1.0], "elevation_deg": ORBIT_ELEVATION_DEG, "start_azimuth_deg": ORBIT_START_AZIMUTH_DEG, "annotators": "rgb,distance_to_camera", "require_semantic_classes": 0}
    if lighting == "cleanroom":
        loop_spec["lighting"] = {"kind": "cleanroom", "exposure": {"mode": "fixed", "from": str(LOOKDEV_EXPOSURE_REPORT)}}
    else:
        loop_spec["lighting"] = {"kind": "scene", "exposure": {"mode": "meter_once", "calibration_azimuth_deg": SUN_AZIMUTH_DEG}, "overrides": [{"prim": "/World/Environment/StarDome", "attribute": "inputs:intensity", "value": STARS["intensity"] * STAR_DISPLAY_GAIN, "note": "display-only star gain"}]}
    spec_path = RUN.dir("tools") / f"{name}.json"
    spec_path.write_text(json.dumps(loop_spec, indent=1) + "\n", encoding="utf-8")
    out_dir = RUN.dir("tools") / name
    code = run_tool([sys.executable, "-u", str(TEAM_ROOT / "tools/render_orbit_loop.py"), str(spec_path), "--out-dir", str(out_dir)], log=RUN.dir("logs") / f"{name}.log", watch=out_dir, env={"DT_ORBIT_FRAMES": str(ORBIT_FRAMES), "DT_ORBIT_FPS": str(ORBIT_FPS), "DT_ORBIT_WIDTH": str(ORBIT_WIDTH), "DT_ORBIT_HEIGHT": str(ORBIT_HEIGHT), "DT_ORBIT_TOTAL_SPP": str(ORBIT_SPP), "DT_ORBIT_WORKERS": str(ORBIT_WORKERS), "DT_RUN_MODE": K.run_mode})
    if code != 0:
        raise RuntimeError(f"orbit tool {name} exited {code}; see {RUN.dir('logs') / f'{name}.log'}")
    sidecar = json.loads((out_dir / f"{name}.sidecar.json").read_text(encoding="utf-8"))
    for suffix in (".mp4", "_poster.png", ".sidecar.json"):
        shutil.copy2(out_dir / f"{name}{suffix}", SIDE / f"{name}{suffix}")
    LOOPS[lighting] = sidecar
    RUN.register(SIDE / f"{name}.mp4", role="video")
    display(DisplayImage(filename=str(SIDE / f"{name}_poster.png"), width=640))
    stage.step(loop=name, frames=sidecar["frames"], duration_s=sidecar["duration_s"], exposure_time_s=sidecar["exposure_time_s"], bytes=sidecar["video_bytes"], render_s=sidecar["render_elapsed_s"])
display(pd.DataFrame([{"loop": k, "frames": v["frames"], "fps": v["fps"], "duration_s": v["duration_s"], "exposure_time_s": v["exposure_time_s"], "owners": v["owners"], "render_s": v["render_elapsed_s"], "video_sha256": v["video_sha256"][:16]} for k, v in LOOPS.items()]))
stage.done("MEASURED", loops=len(LOOPS))

# %% [markdown]
# ## 11. Acceptance & Close-Out
#
# ### 11.1 Discrepancy Cards & Reproduction Records

# %%
# write discrepancy cards and both reproduction records, then point every receipt in the published folders at the sealed record
TEL.set_phase("close-out")
stage = report.start("RECORDS", cards=len(CARDS))
for card in CARDS:
    (PACKAGE / "discrepancy_cards" / f"{card['id']}_{card['attribute']}.md").write_text("\n".join([f"# {card['id']} {card['attribute'].replace('_', ' ').title()}", "", f"- **Published:** {card['published']} {card['units']}", f"- **Model:** {card['model']}", f"- **Status:** {card['status']}", f"- **Sources:** {', '.join(card['sources'])}", f"- **Note:** {card['note'] or 'none'}", f"- **Evidence:** run {RUN.run_id}, reports/attribute_checks.csv and reports/scale_validation.csv", ""]) + "\n", encoding="utf-8")
pd.DataFrame(CARDS).assign(sources=lambda d: d["sources"].map(" ".join)).to_csv(PACKAGE / "discrepancy_cards" / "discrepancy_cards.csv", index=False)
# the conversion is cached on content, so its report names the path the bytes had at conversion; the package cites the installed raw file
# a cached conversion report names the folder of the attempt that first converted, so the package report points at its own copy
RUN.write_json(PACKAGE / "reports" / "conversion_report.json", {**RAW_IMPORT, "source": f"/data/shared/raw/{GLB_ROW['relpath']}", "out_usd": f"source/{RAW_USD.name}", "conversion_status": CONVERT_STATUS, "cache_key": RAW_KEY}, role="report")
RUN.write_json(PACKAGE / "reports" / "mission_state_resolved.json", {"attributes": {n: {**{k: v for k, v in r.items() if k != "sources"}, "sources": [{**s, "retrieved_at_utc": RETRIEVED[s["url"]]} for s in r["sources"]]} for n, r in MISSION_STATE["attributes"].items()}, "corrections": MISSION_STATE["corrections"]}, role="report")
INPUTS = [Path("/data/shared/raw") / r["relpath"] for r in [GLB_ROW, TECH_ROW, *SVS_ROWS.values(), *EPHEM_ROWS.values(), *CITATION_ROWS.values()]] + [SOLAR_SPECTRUM_CSV, STARMAP]
for root_dir in (PACKAGE, SIDE):
    publication.write_reproduce(
        root_dir, repository=PUBLICATION_REPOSITORY, commit=GIT["commit"],
        entry_point=(f"git-temu clone && cd jwst_inspect/digital_twin && git checkout {GIT['commit']} && ROOT=$(python tools/allocate_attempt.py --study {STUDY} --experiment {EXPERIMENT} | tail -1) && "
                     f"DT_ATTEMPT_ROOT=\"$ROOT\" sbatch --gres=shard:user:<N> --comment=\"$(jwst-gpu-plan comment <plan.json>)\" sbatch/run_roman_commissioning_model.sbatch"),
        environment="kernel jwst-dt from the shared Miniforge with the pins in environment/jwst-dt.requirements.lock at the commit; Isaac Sim container /data/shared/containers/isaac-sim-6.1.0.sqsh",
        run_record=f"/data/groups/digital_twin/records/runs/{STUDY}/{ATTEMPT['attempt_id']}", inputs=INPUTS,
        note=f"built by attempt {ATTEMPT['attempt_id']} ({EXPERIMENT}), run {RUN.run_id}, slurm job {GRANTED.job_id}; worktree {GIT['state']}")
    stage.step(reproduce=root_dir / "REPRODUCE.json", inputs=len(INPUTS))
# receipts in the published folders cite the sealed record of this attempt, never the working run
RECORD_ATTEMPT = Path(f"/data/groups/digital_twin/records/runs/{STUDY}/{ATTEMPT['attempt_id']}/attempt")
RELOCATE = [(str(root).encode(), str(RECORD_ATTEMPT).encode()) for root in dict.fromkeys([ATTEMPT_ROOT.resolve(), ATTEMPT_ROOT])]
RELOCATED = []
for root_dir in (PACKAGE, SIDE):
    for p in root_dir.rglob("*"):
        if p.is_file() and p.suffix in (".json", ".csv", ".md", ".usda", ".txt"):
            data = p.read_bytes()
            new = data
            for old, record in RELOCATE:
                new = new.replace(old, record)
            if new != data:
                p.write_bytes(new)
                RELOCATED.append(str(p.relative_to(root_dir.parent)))
print(f"[RECORDS relocate] files={len(RELOCATED)} attempt_root={ATTEMPT_ROOT} record={RECORD_ATTEMPT}", flush=True)
PRIVATE_HITS_FINAL = [str(p) for d in (PACKAGE, SIDE) for p in d.rglob("*") if p.is_file() and PRIVATE_PATTERN.search(p.read_bytes())]
display(pd.DataFrame([{"relocated_to_record": len(RELOCATED), "private_path_files": len(PRIVATE_HITS_FINAL), "inputs": len(INPUTS), "cards": len(CARDS)}]))
if PRIVATE_HITS_FINAL:
    display(pd.DataFrame({"private_path_file": PRIVATE_HITS_FINAL}))
stage.done("MEASURED" if not PRIVATE_HITS_FINAL else "FAILED", relocated=len(RELOCATED), private=len(PRIVATE_HITS_FINAL), record=RECORD_ATTEMPT)

# %% [markdown]
# ### 11.2 Acceptance

# %%
# score the protocol's acceptance criteria against this run's measurements, with evidence cited at the sealed record
stage = report.start("ACCEPTANCE")


def on_record(path) -> str:
    """A working-run path as it will read in the sealed record of this attempt."""
    return str(path).replace(str(ATTEMPT_ROOT), str(RECORD_ATTEMPT))


ACCEPT.record("RCM-01", "Conversion complete: mesh and face counts equal the glTF inventory and every material reaches the converted stage", passed=COUNTS_MATCH and FACTOR_OK and MATERIALS_COMPLETE, measured=f"meshes={MEASURED_STAGE['meshes']}/{len(INSTANCES)} faces={MEASURED_STAGE['faces']}/{INVENTORY['triangles']} materials={len(USD_MATERIALS)}/{len(INVENTORY['materials'])} dropped={int((FIDELITY['status'] == 'dropped').sum())} factor={CONVERTER_UNITS_PER_GLTF:.4f}", evidence=on_record(FIDELITY_PATH))
ACCEPT.record("RCM-02", "Scale honest: the configured share of fit references sits within tolerance at the adopted uniform scale", passed=SCALE_OK, measured=f"rule={SCALE_RULE} adopted={M_PER_GLTF:.6f} m/unit within={SCALE['fit_within']}/{SCALE['fit_count']} anchor_within={SCALE['anchor_fit_within']} tolerance={SCALE_TOLERANCE:.0%}", evidence=on_record(SCALE_PATH))
ACCEPT.record("RCM-03", "Layers compose with no unresolved asset and no private path, centred at the adopted scale", passed=COMPOSITION_OK and GEOMETRY_OK and not PRIVATE_HITS_FINAL, measured=f"unresolved={len(UNRESOLVED)} private={len(PRIVATE_HITS_FINAL)} extent_m={np.round(ROOT_EXTENT, 3).tolist()}", evidence=on_record(ROOT_LAYER))
ACCEPT.record("RCM-04", "Mission state cited: every attribute's quote is found in its installed snapshot", passed=QUOTES_OK, measured=f"found={int(QUOTES['quote_found'].sum())}/{len(QUOTES)} secondary={int((QUOTES['citation_class'] == 'secondary').sum())}", evidence=on_record(RUN.dir('reports') / 'mission_state_quotes.csv'))
ACCEPT.record("RCM-05", "Flight state follows the roll-table rule at the declared pitch inside the field-of-regard band", passed=ATTITUDE_OK, measured=f"pitch={NOMINAL_PITCH_DEG} band={BAND['pitch_band_deg']:.2f} samples={len(SECONDS)} tracking={int((SAMPLE_SOURCE == 'tracking_solution').sum())} prediction={int((SAMPLE_SOURCE == 'prediction').sum())}", evidence=on_record(FLIGHT_LAYER))
ACCEPT.record("RCM-06", "Renders complete: every composing version renders every view, every loop frame exists and each stream holds its frame count", passed=all(c["status"] in ("MEASURED", "CACHED") for c in COMPARE_MANIFEST["captures"].values()) and all(int(v["encoded_stream"]["nb_read_frames"]) == v["frames"] for v in LOOPS.values()) and SVS_CAPTURE.ok, measured=f"versions={len(COMPARE_MANIFEST['captures'])} views={len(VIEW_NAMES)} left_out={','.join(COMPOSE_TABLE.loc[~COMPOSE_TABLE['rendered'], 'version']) or 'none'} loops={[v['frames'] for v in LOOPS.values()]} svs_views={len(FITS)}", evidence=on_record(SIDE))
ACCEPT.record("RCM-07", "Final configuration measured: silhouette IoU recorded for every sampled SVS frame under one spin camera", passed=len(FIT_TABLE) == SVS_SAMPLES and bool(FIT_TABLE["iou"].notna().all()), measured=f"frames={len(FIT_TABLE)} spin_mean_iou={SPIN['mean_iou']:.4f} iou_min={FIT_TABLE['iou'].min():.4f} iou_max={FIT_TABLE['iou'].max():.4f} free_iou_median={FIT_TABLE['free_iou'].median():.4f}", evidence=on_record(SVS_CSV))
display(ACCEPT.frame())
ACCEPTANCE_PATH = RUN.write_json(PACKAGE / "reports" / "acceptance.json", ACCEPT.payload(), role="report")
stage.done("MEASURED" if ACCEPT.green else "FAILED", green=ACCEPT.green, **ACCEPT.counts)

# %% [markdown]
# ### 11.3 Package & Side-By-Side Manifests
#
# The manifests are hashed last, after the acceptance record joined the package, so every file the publication carries is listed with the bytes it holds; a private path found now would mean a receipt escaped the relocation, and the cell stops.

# %%
# hash every published file into the package asset manifest and the side-by-side manifest, then re-check for private paths
stage = report.start("MANIFESTS", package=PACKAGE.name, side=SIDE.name)
for old, record in RELOCATE:
    ACCEPTANCE_PATH.write_bytes(ACCEPTANCE_PATH.read_bytes().replace(old, record))
manifest_rows = []
for p in tqdm(sorted(PACKAGE.rglob("*")), desc="package manifest"):
    if p.is_file() and p.name != "asset_manifest.csv":
        role = p.relative_to(PACKAGE).parts[0] if len(p.relative_to(PACKAGE).parts) > 1 else "root"
        manifest_rows.append({"path": str(p.relative_to(PACKAGE)), "bytes": p.stat().st_size, "sha256": gltf_inventory.sha256_file(p), "role": role, "provenance": PROVENANCE.get(role, "derived: package root, notes and records of this run"), "license": "NASA media usage guidelines (geometry, SVS frames); CC0 1.0 (technical repository values); JPL Horizons (trajectory)", "intended_use": "Roman reference scene for the three groups' benchmark target and the roman_inspect_scene v4 rebuild"})
pd.DataFrame(manifest_rows).to_csv(PACKAGE / "asset_manifest.csv", index=False)
side_rows = [{"path": str(p.relative_to(SIDE)), "bytes": p.stat().st_size, "sha256": gltf_inventory.sha256_file(p)} for p in sorted(SIDE.rglob("*")) if p.is_file() and p.name != "MANIFEST.csv"]
pd.DataFrame(side_rows).to_csv(SIDE / "MANIFEST.csv", index=False)
LATE_PRIVATE = [str(p) for d in (PACKAGE, SIDE) for p in d.rglob("*") if p.is_file() and PRIVATE_PATTERN.search(p.read_bytes())]
display(pd.DataFrame([{"package_files": len(manifest_rows), "package_bytes": int(sum(r["bytes"] for r in manifest_rows)), "side_by_side_files": len(side_rows), "side_by_side_bytes": int(sum(r["bytes"] for r in side_rows)), "private_path_files": len(LATE_PRIVATE)}]))
if LATE_PRIVATE:
    raise RuntimeError(f"published files name a private folder after the acceptance record: {LATE_PRIVATE}")
stage.done("MEASURED", package_files=len(manifest_rows), side_files=len(side_rows), private=0)

# %% [markdown]
# ### 11.4 Run Manifest & Compute

# %%
# write the artifact manifest, stop sampling, and plot what the run consumed
stage = report.start("CLOSE", artifacts=len(RUN.artifacts))
MANIFEST_ROWS = pd.DataFrame(RUN.manifest_rows())
RUN.write_text(RUN.dir("reports") / "artifact_manifest.csv", MANIFEST_ROWS.to_csv(index=False), role="manifest", register=False)
COMPUTE = TEL.stop()
COMPUTE_PARQUET = TEL.write(RUN.dir("reports") / "compute_samples.parquet")
RUN.register(COMPUTE_PARQUET, role="telemetry")
if not COMPUTE.empty:
    fig = figures.compute_plot(COMPUTE, title=f"Compute usage across {EXPERIMENT}, {len(COMPUTE)} samples")
    figures.publish(fig, RUN.dir("figures") / "compute_usage.png", subject="CPU, GPU, RAM, disk and network across the whole notebook by phase", sidecar={"run_id": RUN.run_id, "samples": len(COMPUTE), "phases": sorted(COMPUTE["phase"].astype(str).unique().tolist())}, dpi=FIGURE_DPI)
    PHASE_TABLE = perf.phase_table(COMPUTE)
    RUN.write_text(RUN.dir("reports") / "phase_compute.csv", PHASE_TABLE.to_csv(index=False), role="table")
    display(PHASE_TABLE)
display(MANIFEST_ROWS.tail(10))
stage.done("MEASURED", artifacts=len(MANIFEST_ROWS), compute_samples=len(COMPUTE))

# %% [markdown]
# ### 11.5 Run Summary

# %%
# close the run with its identity, its verdict, its key numbers and the elapsed wall clock
ELAPSED_S = time.perf_counter() - NOTEBOOK_STARTED
SUMMARY = {
    **RUN.identity(),
    "run_mode": K.run_mode,
    "attempt": ATTEMPT["attempt_id"],
    "code_commit": GIT["commit"],
    "worktree": GIT["state"],
    "acceptance_green": ACCEPT.green,
    "acceptance_counts": ACCEPT.counts,
    "package": str(PACKAGE),
    "side_by_side": str(SIDE),
    "scale": {"rule": SCALE_RULE, "adopted_m_per_gltf_unit": M_PER_GLTF, "fit_within": SCALE["fit_within"], "fit_count": SCALE["fit_count"]},
    "extent_m": ROOT_EXTENT.tolist(),
    "panels": len(PANEL["panels"]),
    "svs_spin_mean_iou": float(SPIN["mean_iou"]),
    "svs_free_iou_median": float(FIT_TABLE["free_iou"].median()),
    "cards": [c["id"] + ":" + c["attribute"] for c in CARDS],
    "default_epoch_utc": SAMPLES["utc"][DEFAULT_INDEX],
    "loops": {k: v["video_sha256"] for k, v in LOOPS.items()},
    "mlflow": TRACKER.state(),
    "elapsed_s": round(ELAPSED_S, 1),
}
SUMMARY_PATH = RUN.write_json(RUN.dir("reports") / "run_summary.json", SUMMARY, role="report")
TRACKER.params({"run_id": RUN.run_id, "config_hash": CONFIG_HASH, "protocol_sha256": ATTEMPT["protocol_sha256"], "run_mode": K.run_mode, "scale_rule": SCALE_RULE})
TRACKER.metrics({"acceptance_pass": float(ACCEPT.counts["PASS"]), "acceptance_fail": float(ACCEPT.counts["FAIL"]), "svs_spin_mean_iou": float(SPIN["mean_iou"]), "m_per_gltf_unit": float(M_PER_GLTF), "elapsed_s": float(ELAPSED_S)})
TRACKER.artifact(SUMMARY_PATH)
TRACKER.close("FINISHED" if ACCEPT.green else "FAILED")
display(pd.DataFrame([{k: str(v)[:120] for k, v in SUMMARY.items()}]).T.rename(columns={0: "value"}))
CLOSE_STATUS = "MEASURED" if ACCEPT.green else "FAILED"
print(f"[{EXPERIMENT} done] status={CLOSE_STATUS} green={ACCEPT.green} artifacts={len(RUN.artifacts)} root={RUN.root} package={PACKAGE} elapsed_s={ELAPSED_S:,.1f}", flush=True)

# %% [markdown]
# ### 11.6 Feeds Into
#
# The sealed package publishes as `roman_reference_model` v1 and the side-by-side folder as `roman_side_by_side` v2. `roman_inspect_scene` v4 rebuilds from the same raw GLB through `target_build_v1` with this package as its reference stage, and the discrepancy cards feed the G1-25 source and model discrepancy record.
