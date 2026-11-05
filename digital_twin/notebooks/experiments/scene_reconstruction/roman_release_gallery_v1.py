# %% [markdown]
# # Roman Release Gallery V1
#
# Scene reconstruction study, experiment `roman_release_gallery_v1`, protocol `research/studies/scene_reconstruction/protocols/roman_release_gallery_v1.md`, task card G1-25.
#
# A new Roman release joins the side-by-side record every earlier version is in. This notebook renders a published Roman release through the shared comparison cameras beside NASA's 2015 model A, every earlier release and the commissioning reference model; re-renders it at the cameras the reference package fitted to NASA's final-configuration animation, after checking that the release still carries that geometry; and records clean-room and space orbit loops of it. Its side-by-side folder publishes as the next `roman_side_by_side` version.

# %% [markdown]
# ## Contents
#
# - [1. Setup & Provenance](#1-setup--provenance)
# - [2. Parameters](#2-parameters)
# - [3. Inputs](#3-inputs)
# - [4. Final Configuration Match](#4-final-configuration-match)
# - [5. Comparison Stills](#5-comparison-stills)
# - [6. Orbit Loops](#6-orbit-loops)
# - [7. Acceptance & Close-Out](#7-acceptance--close-out)

# %% [markdown]
# ## 1. Setup & Provenance
#
# ### 1.1 Imports & Environment

# %%
# imports, each with its role
import json  # reports and sidecars
import os  # knobs
import platform  # environment report
import re  # private-path audit
import shutil  # side-by-side assembly copies
import subprocess  # comparison and orbit tools inside the allocation
import sys  # interpreter path for the tools
import time  # wall-clock bookends
from pathlib import Path  # paths

import cupy as cp  # GPU silhouette rasteriser and image composites
import matplotlib.pyplot as plt  # figures
import numpy as np  # camera algebra
import pandas as pd  # tables
from IPython.display import Image as DisplayImage  # inline figures from disk
from IPython.display import display  # tables
from PIL import Image, ImageDraw, ImageFont  # frames, composites and their label bars
from pxr import Usd, UsdGeom  # OpenUSD inspection
from tqdm.auto import tqdm  # progress for multi-step loops

import dtlib
from dtlib import acceptance, allocation, cache, candidate, config, figures, gltf_inventory, lookdev, missionframes, mlflow_run, perf, publication, renderstage, report, run, silhouette, telemetry

NOTEBOOK_STARTED = time.perf_counter()
EXPERIMENT = "roman_release_gallery_v1"
STUDY = "scene_reconstruction"
TEAM_ROOT = Path(dtlib.__file__).resolve().parents[2]
TARGET = "roman"
report.defined("ENV", experiment=EXPERIMENT, study=STUDY, python=platform.python_version(), executable=sys.executable, platform=platform.platform(terse=True), numpy=np.__version__, pandas=pd.__version__, cupy=cp.__version__, usd=".".join(str(v) for v in Usd.GetVersion()), team_root=TEAM_ROOT)

# %% [markdown]
# ### 1.2 Allocation & Attempt Binding
#
# Renders, composites and the silhouette rasteriser run on the granted device, so the cell asserts a GPU grant, binds the run to the attempt allocated for this experiment, and seeds every seeded library from the project seed.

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
# Every tunable resolves from the layered configuration and the environment, then freezes: the release and reference package, the SVS camera source, the shared clean-room exposure, and the render and loop settings. Test mode keeps every code path with fewer frames and samples, and only test mode may point at a release still staged outside the shared custody tree.

# %%
# resolve every parameter from the layered config, then freeze the registry
LAYERS = [TEAM_ROOT / "config/common/pipeline.yaml", TEAM_ROOT / f"config/targets/{TARGET}/target.yaml", TEAM_ROOT / f"config/experiments/{EXPERIMENT}.yaml"]
K = config.Registry(EXPERIMENT, LAYERS)
RUNS_ROOT = K("RUNS_ROOT", WORKSPACE / "runs", config.as_path)
CUSTODY_ROOT = K("CUSTODY_ASSETS_ROOT", Path("/data/shared/assets"), config.as_path, note="published inputs live here; a full run refuses a release root outside it")
RELEASE_ROOT = K("ROMAN_RELEASE_ROOT", Path("/data/shared/assets/digital_twin/roman_inspect_scene/versions/v4/roman_inspect_scene_v4.usda"), config.as_path, note="root layer of the release the gallery adds")
RELEASE_NAME = K("ROMAN_RELEASE_NAME", "roman_inspect_scene_v4", note="scene key of the release in the comparison spec and the file names of its loops")
REFERENCE_DIR = K("ROMAN_REFERENCE_DIR", Path("/data/shared/assets/digital_twin/roman_reference_model/versions/v1"), config.as_path, note="the published commissioning reference package whose SVS cameras and geometry the release is checked against")
REFERENCE_NAME = K("ROMAN_REFERENCE_NAME", "roman_reference_model_v1", note="scene key of the reference package in the comparison spec")
SVS_VIDEO = K("ROMAN_SVS_VIDEO", Path("/data/shared/raw/telescope_photos/roman_svs_14971/Roman2025_360Spin_ProRes4444Alpha_3840x2160_30.mov"), config.as_path, note="NASA SVS 14971 final-configuration spin with alpha, the reference package's own input")
SVS_FRAMES_USED = K("ROMAN_SVS_FRAMES_USED", 24, int, test=K("ROMAN_SVS_FRAMES_USED_TEST", 3, int), note="leading rows of the reference package's svs_match.csv re-rendered on the release")
SVS_FIT_WIDTH = K("ROMAN_SVS_FIT_WIDTH", 960, int, note="the reference fit's silhouette resolution; the published cameras are only valid at its aspect")
SVS_FIT_HEIGHT = K("ROMAN_SVS_FIT_HEIGHT", 540, int)
SVS_FOCAL_MM = K("ROMAN_SVS_FOCAL_MM", 50.0, float, units="mm")
SVS_APERTURE_MM = K("ROMAN_SVS_APERTURE_MM", 36.0, float, units="mm")
SVS_ALPHA_THRESHOLD = K("ROMAN_SVS_ALPHA_THRESHOLD", 0.5, float)
SVS_RASTER_BLOCK = K("ROMAN_SVS_RASTER_BLOCK", 128, int)
SVS_RASTER_BATCH = K("ROMAN_SVS_RASTER_BATCH", 16, int, note="silhouette views per kernel launch, the reference fit's measured operating point")
SVS_IOU_TOLERANCE = K("ROMAN_SVS_IOU_TOLERANCE", 0.002, float, note="largest per-frame difference between the release's silhouette IoU and the reference package's at the same camera that still counts as the same geometry")
SVS_RENDER_WIDTH = K("ROMAN_SVS_RENDER_WIDTH", 1920, int, test=K("ROMAN_SVS_RENDER_WIDTH_TEST", 640, int))
SVS_RENDER_HEIGHT = K("ROMAN_SVS_RENDER_HEIGHT", 1080, int, test=K("ROMAN_SVS_RENDER_HEIGHT_TEST", 360, int))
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
CAPTURE_TIMEOUT_S = K("ROMAN_CAPTURE_TIMEOUT_S", 7200.0, float, units="s", note="client deadline of one capture container step, far above the measured SVS-camera capture of the reference run")
LOOKDEV_EXPOSURE_REPORT = K("ROMAN_LOOKDEV_EXPOSURE_REPORT", Path("/data/groups/digital_twin/records/runs/reuse_reproduction/target_build_v1__20260929T053342Z__apmc5__03ca0f/attempt/outputs/runs/20260929T054539Z_lookdev_review_v1_full/renders/lookdev/cleanroom/capture_report.json"), config.as_path, note="the sealed clean-room capture every earlier comparison used, so every version shares one exposure")
COMPARISON_SPEC_TEMPLATE = K("ROMAN_COMPARISON_SPEC", TEAM_ROOT / "config/targets/roman/version_comparison_spec_v004.json", config.as_path)
COMPARE_WIDTH = K("COMPARE_WIDTH", 1920, int, test=K("COMPARE_WIDTH_TEST", 640, int))
COMPARE_HEIGHT = K("COMPARE_HEIGHT", 1080, int, test=K("COMPARE_HEIGHT_TEST", 360, int))
COMPARE_SPP = K("COMPARE_TOTAL_SPP", 64, int, test=K("COMPARE_TOTAL_SPP_TEST", 8, int))
COMPARE_WORKERS = K("COMPARE_WORKERS", 3, int, test=K("COMPARE_WORKERS_TEST", 2, int))
ORBIT_FRAMES = K("ORBIT_FRAMES", 360, int, test=K("ORBIT_FRAMES_TEST", 6, int))
ORBIT_FPS = K("ORBIT_FPS", 30, int)
ORBIT_ELEVATION_DEG = K("ORBIT_ELEVATION_DEG", 20.0, float, units="deg")
ORBIT_START_AZIMUTH_DEG = K("ORBIT_START_AZIMUTH_DEG", 135.0, float, units="deg", note="first frame azimuth from +X toward +Y; the aperture three-quarter view from the sun side, as in the reference loops")
ORBIT_WIDTH = K("ORBIT_WIDTH", 1920, int, test=K("ORBIT_WIDTH_TEST", 640, int))
ORBIT_HEIGHT = K("ORBIT_HEIGHT", 1080, int, test=K("ORBIT_HEIGHT_TEST", 360, int))
ORBIT_SPP = K("ORBIT_TOTAL_SPP", 64, int, test=K("ORBIT_TOTAL_SPP_TEST", 8, int))
ORBIT_WORKERS = K("ORBIT_WORKERS", 3, int, test=K("ORBIT_WORKERS_TEST", 2, int))
SUN_PRIM = K("ROMAN_RELEASE_SUN_PRIM", "/World/Environment/Sun", note="the release's epoch Sun, which lights the space loop")
STAR_DOME_PRIM = K("ROMAN_RELEASE_STAR_DOME_PRIM", "/World/Environment/StarDome")
STAR_DISPLAY_GAIN = K("ROMAN_STAR_DISPLAY_GAIN", 1.0e5, float, note="display-only star gain for the space loop, so the background reads at a sunlit exposure; not a radiometric value")
PUBLICATION_REPOSITORY = K("PUBLICATION_REPOSITORY", "jwst-inspect/jwst_inspect", note="the forge repository the reproduction record names")
REPRODUCE_INPUT_ROOTS = K("REPRODUCE_INPUT_ROOTS", "/data/shared/assets,/data/shared/raw,/data/shared/datasets,/data/shared/checkpoints", config.as_str_list, note="trees a published reproduction record may cite inputs from; repository files travel with the commit")
TOOL_STALL_S = K("ROMAN_TOOL_STALL_S", 1800.0, float, units="s", note="a tool subprocess is ended only after its log and outputs stop growing for this window")
TOOL_POLL_S = K("ROMAN_TOOL_POLL_S", 30.0, float, units="s")
CACHE_ROOT = K("CACHE_ROOT", Path(f"/data/scratch/{os.environ.get('USER', 'unknown')}/digital_twin/cache"), config.as_path)
CACHE_ENABLED = K("CACHE_ENABLED", True, config.as_bool)
CACHE_REFRESH = K("CACHE_REFRESH", False, config.as_bool)
FIGURE_DPI = K("FIGURE_DPI", 140, int, units="dpi")
TELEMETRY_INTERVAL_S = K("TELEMETRY_INTERVAL_S", 5.0, float, units="s")
CONFIG_HASH = K.freeze()
PRIVATE_PATTERN = re.compile(rb"/data/scratch2?/|/home/")
display(pd.DataFrame(K.rows())[["knob", "value", "source", "units"]])
report.defined("CONFIG", stage=EXPERIMENT, run_mode=K.run_mode, knobs=len(K), config_hash=CONFIG_HASH[:16], release=RELEASE_ROOT, reference=REFERENCE_DIR)

# %% [markdown]
# ### 2.1 Run Directory & Telemetry

# %%
# open the run tree, apply the figure theme, start sampling compute and open the cache
RUN = run.Run.open(EXPERIMENT, RUNS_ROOT, CONFIG_HASH, run_mode=K.run_mode, subdirs=("side_by_side", "svs", "tools"), resolved_config_yaml=K.to_yaml())
RUN.plan_sha256 = ATTEMPT["protocol_sha256"]
THEME = figures.use_project_theme()
TEL = telemetry.Sampler(interval_s=TELEMETRY_INTERVAL_S, device_uuid=GRANTED.device_uuids[0]).start()
TEL.set_phase("setup")
ACCEPT = acceptance.Sheet(EXPERIMENT)
TRACKER = mlflow_run.Tracker.open(EXPERIMENT, tags={"stage": EXPERIMENT, "run_id": RUN.run_id, "run_mode": K.run_mode, "target": TARGET})
CACHE = cache.Cache(CACHE_ROOT, enabled=CACHE_ENABLED, refresh=CACHE_REFRESH)
SIDE = RUN.dir("side_by_side")
report.defined("RUN", run_id=RUN.run_id, root=RUN.root, side_by_side=SIDE, mlflow=TRACKER.reason, cache=CACHE_ROOT)

# %% [markdown]
# ## 3. Inputs
#
# ### 3.1 Resolve & Verify Every Input
#
# Every input is hashed before use. A full run accepts a release only from the shared custody tree, because a published gallery may cite nothing else; test mode may point at a release still staged in an attempt so the code path runs before the release lands.

# %%
# hash every input, refuse a private release in full mode, and read the reference package's SVS cameras
TEL.set_phase("inputs")
stage = report.start("INPUTS", release=RELEASE_ROOT, reference=REFERENCE_DIR, mode=K.run_mode)
REFERENCE_ROOT = REFERENCE_DIR / f"{REFERENCE_NAME}.usda"
SVS_MATCH_CSV = REFERENCE_DIR / "reports" / "svs_match.csv"
SVS_SPIN_JSON = REFERENCE_DIR / "reports" / "svs_spin_camera.json"
INPUT_PATHS = {"release_root": RELEASE_ROOT, "reference_root": REFERENCE_ROOT, "svs_match": SVS_MATCH_CSV, "svs_spin_camera": SVS_SPIN_JSON, "svs_video": SVS_VIDEO, "cleanroom_exposure": LOOKDEV_EXPOSURE_REPORT, "comparison_spec": COMPARISON_SPEC_TEMPLATE}
INPUT_ROWS = []
for role, path in tqdm(INPUT_PATHS.items(), desc="inputs"):
    if not path.is_file():
        raise FileNotFoundError(f"input {role} is missing: {path}")
    INPUT_ROWS.append({"role": role, "path": str(path), "bytes": path.stat().st_size, "sha256": gltf_inventory.sha256_file(path), "published": str(path).startswith(str(CUSTODY_ROOT))})
    stage.step(role=role, bytes=INPUT_ROWS[-1]["bytes"], sha256=INPUT_ROWS[-1]["sha256"][:16], published=INPUT_ROWS[-1]["published"])
INPUTS = pd.DataFrame(INPUT_ROWS)
display(INPUTS)
RELEASE_PUBLISHED = bool(INPUTS.loc[INPUTS["role"] == "release_root", "published"].iloc[0])
if K.run_mode == "full" and not RELEASE_PUBLISHED:
    raise RuntimeError(f"a full run renders only a published release; {RELEASE_ROOT} is outside {CUSTODY_ROOT}")
SVS_MATCH = pd.read_csv(SVS_MATCH_CSV).head(SVS_FRAMES_USED)
SVS_SPIN = json.loads(SVS_SPIN_JSON.read_text(encoding="utf-8"))
for column in ("position", "look_at", "up"):
    SVS_MATCH[column] = SVS_MATCH[column].map(json.loads)
display(SVS_MATCH[["frame", "spin_deg", "iou", "free_iou", "azimuth_deg", "elevation_deg", "distance_m"]])
RUN.write_text(RUN.dir("reports") / "inputs.csv", INPUTS.to_csv(index=False), role="table")
stage.done("MEASURED", inputs=len(INPUTS), release_published=RELEASE_PUBLISHED, svs_frames=len(SVS_MATCH), reference_spin_mean_iou=round(float(SVS_SPIN["spin_camera"]["mean_iou"]), 4))

# %% [markdown]
# ### 3.2 Composition & Geometry Source
#
# The release must compose with no unresolved asset and, once published, no private layer; the cameras the reference package fitted are valid on the release only if the release composes the same geometry layer, which this cell names.

# %%
# compose the release, list its used layers, and confirm it references the reference package's geometry layer
stage = report.start("COMPOSITION", release=RELEASE_ROOT.name)
UNRESOLVED = candidate.unresolved_assets(RELEASE_ROOT)
release_stage = Usd.Stage.Open(str(RELEASE_ROOT))
USED_LAYERS = [layer.realPath or layer.identifier for layer in release_stage.GetUsedLayers()]
PRIVATE_LAYERS = [p for p in USED_LAYERS if PRIVATE_PATTERN.search(p.encode()) and not p.startswith(str(RELEASE_ROOT.parent))]
GEOMETRY_LAYERS = sorted(p for p in USED_LAYERS if p.startswith(str(REFERENCE_DIR / "layers")))
SHARES_GEOMETRY = any(Path(p).name.startswith("geometry_") for p in GEOMETRY_LAYERS)
sun = release_stage.GetPrimAtPath(SUN_PRIM)
stars = release_stage.GetPrimAtPath(STAR_DOME_PRIM)
if not sun or not stars:
    raise RuntimeError(f"the release does not compose its epoch lights: sun={bool(sun)} at {SUN_PRIM}, stars={bool(stars)} at {STAR_DOME_PRIM}")
SUN_MATRIX = np.asarray(UsdGeom.Xformable(sun).ComputeLocalToWorldTransform(Usd.TimeCode.Default()), dtype=np.float64)
TO_SUN = SUN_MATRIX[2, :3] / np.linalg.norm(SUN_MATRIX[2, :3])
SUN_AZIMUTH_DEG = float(np.degrees(np.arctan2(TO_SUN[1], TO_SUN[0])) % 360.0)
STAR_INTENSITY = float(stars.GetAttribute("inputs:intensity").Get())
del release_stage
display(pd.DataFrame([{"used_layers": len(USED_LAYERS), "unresolved": len(UNRESOLVED), "private_layers": len(PRIVATE_LAYERS), "reference_layers": len(GEOMETRY_LAYERS), "shares_geometry": SHARES_GEOMETRY, "sun_azimuth_deg": round(SUN_AZIMUTH_DEG, 2), "to_sun": np.round(TO_SUN, 4).tolist(), "star_intensity": STAR_INTENSITY}]))
display(pd.DataFrame({"reference_layer": GEOMETRY_LAYERS}))
if UNRESOLVED or (RELEASE_PUBLISHED and PRIVATE_LAYERS) or not SHARES_GEOMETRY:
    raise RuntimeError(f"the release cannot join the gallery: unresolved={UNRESOLVED[:3]} private={PRIVATE_LAYERS[:3]} shares_reference_geometry={SHARES_GEOMETRY}")
stage.done("MEASURED", used_layers=len(USED_LAYERS), unresolved=0, private=len(PRIVATE_LAYERS), shares_geometry=SHARES_GEOMETRY, sun_azimuth_deg=round(SUN_AZIMUTH_DEG, 2))

# %% [markdown]
# ## 4. Final Configuration Match
#
# ### 4.1 Silhouettes At The Published Cameras
#
# The reference package fitted one spin camera to NASA's SVS 14971 final-configuration animation. The release's massed meshes, gathered from its composed stage in world space, are rasterised on the GPU at those cameras; if the release carries the same geometry, every frame's silhouette IoU against the SVS alpha equals the reference package's within the declared tolerance, and the overlays show it.

# %%
# extract the SVS frames, rasterise the release at every published camera, and compare IoU with the reference package
TEL.set_phase("final_configuration")
stage = report.start("SVS MATCH", frames=len(SVS_MATCH), fit_px=f"{SVS_FIT_WIDTH}x{SVS_FIT_HEIGHT}", tolerance=SVS_IOU_TOLERANCE)
VIDEO_INFO = silhouette.probe_video(SVS_VIDEO)
if [int(f) for f in SVS_SPIN["frames"][:len(SVS_MATCH)]] != SVS_MATCH["frame"].astype(int).tolist():
    raise ValueError("the reference package's svs_match.csv and svs_spin_camera.json disagree on their frame ids")
SVS_DIR = RUN.dir("svs")
SVS_FRAMES = silhouette.extract_frames(SVS_VIDEO, SVS_DIR / "frames", frame_indices=SVS_MATCH["frame"].astype(int).tolist(), fps=VIDEO_INFO["fps"], width=SVS_FIT_WIDTH, height=SVS_FIT_HEIGHT)
MESHES = missionframes.gather_component_meshes(RELEASE_ROOT)
offsets = np.cumsum([0] + [len(m.vertices) for m in MESHES[:-1]])
MESH_POINTS = np.concatenate([m.vertices for m in MESHES])
MESH_FACES = np.concatenate([m.triangles + o for m, o in zip(MESHES, offsets, strict=True)])
RASTER = silhouette.Rasteriser(MESH_POINTS, MESH_FACES, width=SVS_FIT_WIDTH, height=SVS_FIT_HEIGHT, focal_mm=SVS_FOCAL_MM, aperture_mm=SVS_APERTURE_MM, block=SVS_RASTER_BLOCK, batch=SVS_RASTER_BATCH)
print(f"[SVS raster] device={DEVICE['name'].decode()} meshes={len(MESHES)} vertices={RASTER.nv:,} faces={RASTER.nf:,} px={RASTER.w}x{RASTER.h}", flush=True)
by_frame = {row["frame"]: row for row in SVS_FRAMES}
MATCH_ROWS = []
for row in tqdm(SVS_MATCH.to_dict("records"), desc="svs frames"):
    ref = silhouette.load_mask(Path(by_frame[int(row["frame"])]["alpha"]), SVS_ALPHA_THRESHOLD)
    mask = RASTER.mask(np.asarray(row["position"]), np.asarray(row["look_at"]), np.asarray(row["up"]))
    measured = silhouette.iou(ref, mask)
    overlay = SVS_DIR / f"overlay_{int(row['frame']):05d}.png"
    Image.fromarray(silhouette.overlay(ref, mask)).save(overlay)
    MATCH_ROWS.append({"frame": int(row["frame"]), "spin_deg": float(row["spin_deg"]), "reference_iou": float(row["iou"]), "release_iou": measured, "difference": measured - float(row["iou"]), "position": row["position"], "look_at": row["look_at"], "up": row["up"], "rgb": by_frame[int(row["frame"])]["rgb"], "overlay": str(overlay)})
    stage.step(frame=MATCH_ROWS[-1]["frame"], reference_iou=round(MATCH_ROWS[-1]["reference_iou"], 5), release_iou=round(measured, 5), difference=f"{MATCH_ROWS[-1]['difference']:+.2e}")
MATCH = pd.DataFrame(MATCH_ROWS)
GEOMETRY_SAME = bool((MATCH["difference"].abs() <= SVS_IOU_TOLERANCE).all())
display(MATCH[["frame", "spin_deg", "reference_iou", "release_iou", "difference"]])
SVS_CSV = RUN.write_text(SIDE / "svs_match_release.csv", MATCH.drop(columns=["rgb", "overlay"]).to_csv(index=False), role="table")
fig, ax = plt.subplots(figsize=(11, 3.8))
ax.plot(MATCH["spin_deg"], MATCH["reference_iou"], "o-", color="#4da3ff", label=f"{REFERENCE_NAME} (published fit)")
ax.plot(MATCH["spin_deg"], MATCH["release_iou"], "x--", color=figures.ACCENT, label=f"{RELEASE_NAME} at the same cameras")
ax.set_xlabel("SVS spin position (deg)")
ax.set_ylabel("silhouette IoU")
ax.set_ylim(0, 1)
ax.legend(fontsize=8)
ax.set_title(f"Release silhouette at the published SVS cameras, largest difference {MATCH['difference'].abs().max():.2e}")
SVS_FIG = figures.publish(fig, RUN.dir("figures") / "svs_iou_release.png", subject="silhouette IoU of the release against the SVS 14971 alpha at the reference package's fitted cameras, beside the reference package's own IoU", sidecar={"run_id": RUN.run_id, "frames": MATCH["frame"].tolist(), "reference_iou": MATCH["reference_iou"].round(6).tolist(), "release_iou": MATCH["release_iou"].round(6).tolist(), "tolerance": SVS_IOU_TOLERANCE}, dpi=FIGURE_DPI)
stage.done("MEASURED" if GEOMETRY_SAME else "FAILED", frames=len(MATCH), max_abs_difference=f"{MATCH['difference'].abs().max():.2e}", release_mean_iou=round(float(MATCH["release_iou"].mean()), 4), geometry_same=GEOMETRY_SAME)

# %% [markdown]
# ### 4.2 Path-Traced Renders At The Fitted Cameras
#
# Each published camera renders the release in the look-dev clean room under RTX path tracing at the shared clean-room exposure, and a sheet places the SVS frame, the render and the silhouette overlay side by side.

# %%
# render the release at every fitted camera and compose the SVS match sheet
stage = report.start("SVS RENDERS", views=len(MATCH), px=f"{SVS_RENDER_WIDTH}x{SVS_RENDER_HEIGHT}")
if abs(SVS_RENDER_HEIGHT / SVS_RENDER_WIDTH - SVS_FIT_HEIGHT / SVS_FIT_WIDTH) > 1e-9:
    raise ValueError("the SVS render and fit resolutions must share one aspect so the fitted cameras frame identically")
cleanroom_layer = lookdev.author_cleanroom(SVS_DIR / "cleanroom_light.usda", radiance=CLEANROOM_RADIANCE)
svs_stage_path = SVS_DIR / "svs_release_cleanroom.usda"
_s = Usd.Stage.CreateNew(str(svs_stage_path))
UsdGeom.SetStageUpAxis(_s, UsdGeom.Tokens.z)
UsdGeom.SetStageMetersPerUnit(_s, 1.0)
_s.GetRootLayer().subLayerPaths = [str(cleanroom_layer), str(RELEASE_ROOT)]
for light in [p for p in _s.Traverse() if p.GetTypeName() in ("DistantLight", "DomeLight") and not str(p.GetPath()).startswith("/World/LookdevCleanroom")]:
    _s.OverridePrim(light.GetPath()).SetActive(False)
_s.SetDefaultPrim(_s.GetPrimAtPath("/World"))
_s.GetRootLayer().Save()
lookdev_report = json.loads(LOOKDEV_EXPOSURE_REPORT.read_text(encoding="utf-8"))
if lookdev_report.get("status") != "MEASURED":
    raise RuntimeError(f"{LOOKDEV_EXPOSURE_REPORT} is not a measured capture report")
CLEANROOM_EXPOSURE_S = float(lookdev_report["exposure"]["base"]["exposure_time_s"])
svs_views = [{"name": f"svs_{r['frame']:05d}", "position": r["position"], "look_at": r["look_at"], "up": r["up"], "focal_length_mm": SVS_FOCAL_MM, "horizontal_aperture_mm": SVS_APERTURE_MM, "vertical_aperture_mm": SVS_APERTURE_MM * SVS_RENDER_HEIGHT / SVS_RENDER_WIDTH} for r in MATCH_ROWS]
SVS_CAPTURE = renderstage.capture(name="svs_release", stage_path=svs_stage_path, views=svs_views, out_dir=SVS_DIR / "renders", log_path=RUN.dir("logs") / "svs_capture.log", width=SVS_RENDER_WIDTH, height=SVS_RENDER_HEIGHT, total_spp=COMPARE_SPP, knobs=RENDER_KNOBS, exposure_mode="fixed", exposure_time_s=CLEANROOM_EXPOSURE_S, annotators="rgb,distance_to_camera", require_semantic_classes=0, max_unlabelled_fraction=1.0, timeout_s=CAPTURE_TIMEOUT_S, cache=CACHE)
if not SVS_CAPTURE.ok:
    raise RuntimeError(f"SVS-camera renders failed: {SVS_CAPTURE.reason}")
tile_w, tile_h = SVS_RENDER_WIDTH // 2, SVS_RENDER_HEIGHT // 2
sheet = cp.zeros((tile_h * len(MATCH_ROWS), tile_w * 3, 3), dtype=cp.uint8)
for i, r in enumerate(tqdm(MATCH_ROWS, desc="svs sheet rows")):
    tiles = [Image.open(r["rgb"]).convert("RGB"), Image.open(SVS_DIR / "renders" / f"svs_{r['frame']:05d}__rgb.png").convert("RGB"), Image.open(r["overlay"]).convert("RGB")]
    for j, tile in enumerate(tiles):
        sheet[i * tile_h:(i + 1) * tile_h, j * tile_w:(j + 1) * tile_w] = cp.asarray(np.asarray(tile.resize((tile_w, tile_h), Image.LANCZOS)))
SVS_SHEET = SIDE / "svs_match_sheet.png"
Image.fromarray(cp.asnumpy(sheet)).save(SVS_SHEET)
(SIDE / "svs_match_sheet.sidecar.json").write_text(json.dumps({"schema": "dt-figure-sidecar-v1", "run_id": RUN.run_id, "columns": ["SVS 14971 frame (NASA GSFC Conceptual Image Lab)", f"{RELEASE_NAME}, RTX path traced, clean room, camera fitted by {REFERENCE_NAME}", "silhouette overlay of the release: white both, red SVS only, cyan model only"], "rows": [{k: r[k] for k in ("frame", "spin_deg", "reference_iou", "release_iou", "difference")} for r in MATCH_ROWS], "spin_camera": SVS_SPIN["spin_camera"]["params"], "cameras_from": str(SVS_MATCH_CSV), "exposure_time_s": CLEANROOM_EXPOSURE_S, "exposure_from": str(LOOKDEV_EXPOSURE_REPORT), "total_spp": COMPARE_SPP, "video": VIDEO_INFO, "video_sha256": INPUTS.loc[INPUTS["role"] == "svs_video", "sha256"].iloc[0]}, indent=1) + "\n", encoding="utf-8")
RUN.register(SVS_SHEET, role="figure")
display(DisplayImage(filename=str(SVS_SHEET), width=900))
stage.done("MEASURED", views=len(svs_views), capture_status=SVS_CAPTURE.status, sheet=SVS_SHEET.name, exposure_time_s=CLEANROOM_EXPOSURE_S)

# %% [markdown]
# ## 5. Comparison Stills
#
# ### 5.1 Every Roman Version Through Shared Cameras
#
# The comparison tool renders NASA's 2015 model A conversion, every published Roman release, the commissioning reference model and the new release through the same six whole-target cameras in the look-dev clean room at the shared exposure. A version whose stage does not compose from published roots is left out and named, never replaced silently.

# %%
# check each version composes, write the run's comparison spec, and run the tool under a stall window
TEL.set_phase("comparison")
stage = report.start("COMPARISON", spec=COMPARISON_SPEC_TEMPLATE.name, workers=COMPARE_WORKERS)
spec = json.loads(COMPARISON_SPEC_TEMPLATE.read_text(encoding="utf-8"))
spec["exposure_from"] = str(LOOKDEV_EXPOSURE_REPORT)
labelled = {"root": "/World", "require_semantic_classes": 0, "max_unlabelled_fraction": 1.0, "annotators": "rgb,distance_to_camera,normals,instance_segmentation"}
spec["scenes"][REFERENCE_NAME] = {"path": str(REFERENCE_ROOT), **labelled}
spec["scenes"][RELEASE_NAME] = {"path": str(RELEASE_ROOT), **labelled}
COMPOSE_ROWS = []
for name, entry in list(spec["scenes"].items()):
    path = Path(entry if isinstance(entry, str) else entry["path"])
    missing = candidate.unresolved_assets(path)
    version_stage = Usd.Stage.Open(str(path))
    used = [layer.realPath or layer.identifier for layer in version_stage.GetUsedLayers()]
    # a test run's staged release composes from its own attempt folder; section 3.2 already checked it
    private = [] if (name == RELEASE_NAME and not RELEASE_PUBLISHED) else [p for p in used if PRIVATE_PATTERN.search(p.encode())]
    del version_stage
    COMPOSE_ROWS.append({"version": name, "path": str(path), "unresolved": len(missing), "private_layers": len(private), "first_issue": (missing or private or [""])[0], "rendered": not missing and not private})
    stage.step(version=name, unresolved=len(missing), private_layers=len(private), rendered=COMPOSE_ROWS[-1]["rendered"])
    if missing or private:
        spec["scenes"].pop(name)
COMPOSE_TABLE = pd.DataFrame(COMPOSE_ROWS)
display(COMPOSE_TABLE)
if RELEASE_NAME not in spec["scenes"]:
    raise RuntimeError(f"the release {RELEASE_NAME} did not compose for the comparison")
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
# ### 5.2 Side-By-Side Composites
#
# For each view the versions are laid side by side in release order with a label bar, on the GPU, and a contact sheet stacks every view.

# %%
# compose one labelled side-by-side image per view and a contact sheet
stage = report.start("COMPOSITES", views=len(COMPARE_MANIFEST["views"]))
ORDER = list(spec["scenes"])
VIEW_NAMES = [v["name"] for v in COMPARE_MANIFEST["views"]]
LABEL_H = max(24, COMPARE_HEIGHT // 24)
LABELS = spec.get("labels", {})
LABEL_FONT = ImageFont.load_default(size=int(LABEL_H * 0.6))
COMPOSITES = []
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
display(DisplayImage(filename=str(CONTACT), width=1100))
stage.done("MEASURED", composites=len(COMPOSITES), contact=CONTACT.name, columns=len(ORDER))

# %% [markdown]
# ## 6. Orbit Loops
#
# ### 6.1 Clean-Room & Space Loops
#
# Two seamless loops orbit the release at evenly spaced azimuths and one distance. The clean-room loop holds the shared clean-room exposure; the space loop keeps the release's own epoch Sun and star dome, with a display-only star gain recorded, metered once on the frame facing the Sun's azimuth and held. Frames split across capture owners by disjoint frame ids and encode with NVENC.

# %%
# run the orbit tool for both lightings under a stall window and display each poster
TEL.set_phase("orbit_loops")
stage = report.start("ORBITS", frames=ORBIT_FRAMES, workers=ORBIT_WORKERS, px=f"{ORBIT_WIDTH}x{ORBIT_HEIGHT}", spp=ORBIT_SPP, sun_azimuth_deg=round(SUN_AZIMUTH_DEG, 2))
LOOPS = {}
for lighting in ("cleanroom", "space"):
    name = f"{RELEASE_NAME}_orbit_{lighting}"
    loop_spec = {"name": name, "target": TARGET, "scene": str(RELEASE_ROOT), "root": "/World", "up": [0.0, 0.0, 1.0], "elevation_deg": ORBIT_ELEVATION_DEG, "start_azimuth_deg": ORBIT_START_AZIMUTH_DEG, "annotators": "rgb,distance_to_camera", "require_semantic_classes": 0}
    if lighting == "cleanroom":
        loop_spec["lighting"] = {"kind": "cleanroom", "exposure": {"mode": "fixed", "from": str(LOOKDEV_EXPOSURE_REPORT)}}
    else:
        loop_spec["lighting"] = {"kind": "scene", "exposure": {"mode": "meter_once", "calibration_azimuth_deg": SUN_AZIMUTH_DEG}, "overrides": [{"prim": STAR_DOME_PRIM, "attribute": "inputs:intensity", "value": STAR_INTENSITY * STAR_DISPLAY_GAIN, "note": "display-only star gain"}]}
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
# ## 7. Acceptance & Close-Out
#
# ### 7.1 Reproduction Record & Relocation

# %%
# write the reproduction record, then point every receipt in the side-by-side folder at the sealed record
TEL.set_phase("close-out")
stage = report.start("RECORDS", side=SIDE.name)
# a test run's staged release is a byte-identical copy bound for its custody path, so its receipts name that path
RELEASE_DESTINATION = RELEASE_ROOT
if not RELEASE_PUBLISHED:
    staged_dir = RELEASE_ROOT.parent
    if staged_dir.parts[-2] != "versions":
        raise ValueError(f"a staged release must sit in a <deliverable>/versions/<version> folder; {staged_dir} does not")
    RELEASE_DESTINATION = CUSTODY_ROOT.joinpath(*staged_dir.parts[-4:], RELEASE_ROOT.name)
    if RELEASE_DESTINATION.exists() and gltf_inventory.sha256_file(RELEASE_DESTINATION) != gltf_inventory.sha256_file(RELEASE_ROOT):
        raise RuntimeError(f"{RELEASE_DESTINATION} already holds bytes other than the staged {RELEASE_ROOT}")
REPRODUCE_INPUTS = [Path(p) for p in INPUTS["path"] if any(p.startswith(root.rstrip("/") + "/") for root in REPRODUCE_INPUT_ROOTS) or p == str(RELEASE_ROOT)]
print(f"[RECORDS inputs] cited={len(REPRODUCE_INPUTS)} left_to_the_commit_or_sidecars={[r for r in INPUTS['role'] if not any(str(q) == INPUTS.set_index('role').loc[r, 'path'] for q in REPRODUCE_INPUTS)]} release_destination={RELEASE_DESTINATION}", flush=True)
publication.write_reproduce(
    SIDE, repository=PUBLICATION_REPOSITORY, commit=GIT["commit"],
    entry_point=(f"git-temu clone && cd jwst_inspect/digital_twin && git checkout {GIT['commit']} && ROOT=$(python tools/allocate_attempt.py --study {STUDY} --experiment {EXPERIMENT} | tail -1) && "
                 f"DT_ATTEMPT_ROOT=\"$ROOT\" sbatch --gres=shard:user:<N> --comment=\"$(jwst-gpu-plan comment <plan.json>)\" sbatch/run_roman_release_gallery.sbatch"),
    environment="kernel jwst-dt from the shared Miniforge with the pins in environment/jwst-dt.requirements.lock at the commit; Isaac Sim container /data/shared/containers/isaac-sim-6.1.0.sqsh",
    run_record=f"/data/groups/digital_twin/records/runs/{STUDY}/{ATTEMPT['attempt_id']}", inputs=REPRODUCE_INPUTS,
    note=f"built by attempt {ATTEMPT['attempt_id']} ({EXPERIMENT}), run {RUN.run_id}, slurm job {GRANTED.job_id}; worktree {GIT['state']}")
RECORD_ATTEMPT = Path(f"/data/groups/digital_twin/records/runs/{STUDY}/{ATTEMPT['attempt_id']}/attempt")
RELOCATE = [(str(root).encode(), str(RECORD_ATTEMPT).encode()) for root in dict.fromkeys([ATTEMPT_ROOT.resolve(), ATTEMPT_ROOT])]
if RELEASE_DESTINATION != RELEASE_ROOT:
    RELOCATE.append((str(RELEASE_ROOT.parent).encode(), str(RELEASE_DESTINATION.parent).encode()))
RELOCATED = []
for p in tqdm(sorted(SIDE.rglob("*")), desc="relocate receipts"):
    if p.is_file() and p.suffix in (".json", ".csv", ".md", ".txt"):
        data = p.read_bytes()
        new = data
        for old, record in RELOCATE:
            new = new.replace(old, record)
        if new != data:
            p.write_bytes(new)
            RELOCATED.append(p.name)
PRIVATE_HITS = [p.name for p in SIDE.rglob("*") if p.is_file() and PRIVATE_PATTERN.search(p.read_bytes())]
display(pd.DataFrame([{"relocated_to_record": len(RELOCATED), "private_path_files": len(PRIVATE_HITS), "inputs": len(INPUTS)}]))
stage.done("MEASURED" if not PRIVATE_HITS else "FAILED", relocated=len(RELOCATED), private=len(PRIVATE_HITS), record=RECORD_ATTEMPT)

# %% [markdown]
# ### 7.2 Acceptance

# %%
# score the protocol's acceptance criteria against this run's measurements, with evidence cited at the sealed record
stage = report.start("ACCEPTANCE")


def on_record(path) -> str:
    """A working-run path as it will read in the sealed record of this attempt."""
    return str(path).replace(str(ATTEMPT_ROOT), str(RECORD_ATTEMPT))


ACCEPT.record("RGL-01", "Inputs verified: every input is hashed, and a full run renders only a release published in the shared custody tree", passed=bool(INPUTS["sha256"].str.len().eq(64).all()) and (RELEASE_PUBLISHED or K.run_mode != "full"), measured=f"inputs={len(INPUTS)} release_published={RELEASE_PUBLISHED} mode={K.run_mode}", evidence=on_record(RUN.dir("reports") / "inputs.csv"))
ACCEPT.record("RGL-02", "Same geometry: the release composes the reference package's geometry layer and its silhouette IoU at every published SVS camera equals the reference package's within tolerance", passed=SHARES_GEOMETRY and GEOMETRY_SAME and len(MATCH) == SVS_FRAMES_USED, measured=f"frames={len(MATCH)} max_abs_difference={MATCH['difference'].abs().max():.2e} tolerance={SVS_IOU_TOLERANCE} release_mean_iou={MATCH['release_iou'].mean():.4f} reference_mean_iou={MATCH['reference_iou'].mean():.4f}", evidence=on_record(SVS_CSV))
ACCEPT.record("RGL-03", "Renders complete: every composing version renders every view, the release is among them, every loop stream holds its frame count, and every SVS camera renders", passed=all(c["status"] in ("MEASURED", "CACHED") for c in COMPARE_MANIFEST["captures"].values()) and RELEASE_NAME in COMPARE_MANIFEST["captures"] and all(int(v["encoded_stream"]["nb_read_frames"]) == v["frames"] for v in LOOPS.values()) and SVS_CAPTURE.ok, measured=f"versions={len(COMPARE_MANIFEST['captures'])} views={len(VIEW_NAMES)} left_out={','.join(COMPOSE_TABLE.loc[~COMPOSE_TABLE['rendered'], 'version']) or 'none'} loops={[v['frames'] for v in LOOPS.values()]} svs_views={len(svs_views)}", evidence=on_record(SIDE))
ACCEPT.record("RGL-04", "Publishable: no file of the side-by-side folder names a private folder after relocation to the sealed record", passed=not PRIVATE_HITS, measured=f"private_path_files={len(PRIVATE_HITS)} relocated={len(RELOCATED)}", evidence=on_record(SIDE / "REPRODUCE.json"))
display(ACCEPT.frame())
ACCEPTANCE_PATH = RUN.write_json(RUN.dir("reports") / "acceptance.json", ACCEPT.payload(), role="report")
stage.done("MEASURED" if ACCEPT.green else "FAILED", green=ACCEPT.green, **ACCEPT.counts)

# %% [markdown]
# ### 7.3 Side-By-Side Manifest
#
# The manifest is hashed last, so every file the publication carries is listed with the bytes it holds; a private path found now would mean a receipt escaped the relocation, and the cell stops.

# %%
# hash every published file into the side-by-side manifest and re-check for private paths
stage = report.start("MANIFEST", side=SIDE.name)
side_rows = [{"path": str(p.relative_to(SIDE)), "bytes": p.stat().st_size, "sha256": gltf_inventory.sha256_file(p)} for p in sorted(SIDE.rglob("*")) if p.is_file() and p.name != "MANIFEST.csv"]
pd.DataFrame(side_rows).to_csv(SIDE / "MANIFEST.csv", index=False)
LATE_PRIVATE = [p.name for p in SIDE.rglob("*") if p.is_file() and PRIVATE_PATTERN.search(p.read_bytes())]
display(pd.DataFrame([{"side_by_side_files": len(side_rows), "side_by_side_bytes": int(sum(r["bytes"] for r in side_rows)), "private_path_files": len(LATE_PRIVATE)}]))
if LATE_PRIVATE:
    raise RuntimeError(f"published files name a private folder after the acceptance record: {LATE_PRIVATE}")
stage.done("MEASURED", side_files=len(side_rows), private=0)

# %% [markdown]
# ### 7.4 Run Manifest & Compute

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
# ### 7.5 Run Summary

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
    "release": str(RELEASE_ROOT),
    "release_published": RELEASE_PUBLISHED,
    "side_by_side": str(SIDE),
    "svs_release_mean_iou": float(MATCH["release_iou"].mean()),
    "svs_max_abs_difference": float(MATCH["difference"].abs().max()),
    "versions": ORDER,
    "left_out": [r["version"] for r in LEFT_OUT],
    "sun_azimuth_deg": SUN_AZIMUTH_DEG,
    "loops": {k: v["video_sha256"] for k, v in LOOPS.items()},
    "mlflow": TRACKER.state(),
    "elapsed_s": round(ELAPSED_S, 1),
}
SUMMARY_PATH = RUN.write_json(RUN.dir("reports") / "run_summary.json", SUMMARY, role="report")
TRACKER.params({"run_id": RUN.run_id, "config_hash": CONFIG_HASH, "protocol_sha256": ATTEMPT["protocol_sha256"], "run_mode": K.run_mode, "release": RELEASE_NAME})
TRACKER.metrics({"acceptance_pass": float(ACCEPT.counts["PASS"]), "acceptance_fail": float(ACCEPT.counts["FAIL"]), "svs_release_mean_iou": float(MATCH["release_iou"].mean()), "elapsed_s": float(ELAPSED_S)})
TRACKER.artifact(SUMMARY_PATH)
TRACKER.close("FINISHED" if ACCEPT.green else "FAILED")
display(pd.DataFrame([{k: str(v)[:120] for k, v in SUMMARY.items()}]).T.rename(columns={0: "value"}))
CLOSE_STATUS = "MEASURED" if ACCEPT.green else "FAILED"
print(f"[{EXPERIMENT} done] status={CLOSE_STATUS} green={ACCEPT.green} artifacts={len(RUN.artifacts)} root={RUN.root} side_by_side={SIDE} elapsed_s={ELAPSED_S:,.1f}", flush=True)

# %% [markdown]
# ### 7.6 Feeds Into
#
# The sealed side-by-side folder publishes as the next `roman_side_by_side` version beside the release it shows; the reproduction record names the published release and reference package, so a member regenerates it from a clean clone once both are in custody.
