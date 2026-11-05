# %% [markdown]
# # Stardome Alignment V1
#
# Lighting epochs study, experiment `stardome_alignment_v1`, protocol `research/studies/lighting_epochs/protocols/stardome_alignment_v1.md`.
#
# The star dome is an equirectangular J2000 equatorial map whose orientation has been an uncalibrated knob since the flight stages were first authored. This experiment measures it without assuming the answer: render the dome alone at identity orientation, extract star-blob centroids from two fields, map them through the recorded pinhole camera, and solve the full texture-to-equatorial rotation by triangle voting against an all-sky Gaia DR3 bright catalog. The pure pole-spin hypothesis is then a measured verdict, the pole tilt, rather than an assumption, and the spin becomes the documented knob default only when the tilt collapses to zero.
#
# One section needs a GPU: the dome field captures. They run as container job steps inside the allocation this notebook holds, and a missing budget blocks them with the measured deficit.

# %% [markdown]
# ## Contents
#
# - [1. Setup & Provenance](#1-setup--provenance)
# - [2. Parameters](#2-parameters)
# - [3. Dome Field Captures](#3-dome-field-captures)
# - [4. Catalog & Star Extraction](#4-catalog--star-extraction)
# - [5. Orientation Solve](#5-orientation-solve)
# - [6. Acceptance & Close-Out](#6-acceptance--close-out)

# %% [markdown]
# ## 1. Setup & Provenance
#
# ### 1.1 Imports & Environment

# %%
# imports
import getpass
import json
import os
import platform
import sys
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import requests
from IPython.display import display
from pxr import Usd, UsdGeom

import dtlib
from dtlib import acceptance, allocation, cache, config, figures, flightstate, mlflow_run, perf, renderstage, report, run, spectral, stardome, telemetry

NOTEBOOK_STARTED = time.perf_counter()
EXPERIMENT = "stardome_alignment_v1"
STUDY = "lighting_epochs"
TEAM_ROOT = Path(dtlib.__file__).resolve().parents[2]
TARGET = os.environ.get("DT_TARGET", "jwst")

report.defined("ENV", experiment=EXPERIMENT, study=STUDY, python=platform.python_version(), executable=sys.executable, platform=platform.platform(terse=True), numpy=np.__version__, pandas=pd.__version__, team_root=TEAM_ROOT)

# %% [markdown]
# ### 1.2 Allocation, Attempt Binding & Seed

# %%
# read the granted allocation, bind the attempt, and seed
GRANTED = allocation.detect()
SHARD_ENV = allocation.read_shard_env()
ATTEMPT_ROOT = Path(os.environ["DT_ATTEMPT_ROOT"])
ATTEMPT = json.loads((ATTEMPT_ROOT / "attempt.json").read_text(encoding="utf-8"))
if ATTEMPT["experiment"] != EXPERIMENT:
    raise ValueError(f"attempt {ATTEMPT['attempt_id']} was allocated for {ATTEMPT['experiment']}, not {EXPERIMENT}")
WORKSPACE = ATTEMPT_ROOT / "outputs"
SEEDED = run.seed_everything()
GIT = run.git_identity(TEAM_ROOT)
display(pd.DataFrame([{"job_id": GRANTED.job_id or "absent", "shards": GRANTED.shards, "budget_mib": GRANTED.budget_mib, "attempt": ATTEMPT["attempt_id"], "protocol_sha256": ATTEMPT["protocol_sha256"][:16], "seed": run.PROJECT_SEED, "commit": GIT["commit"][:12]}]).T.rename(columns={0: "value"}))
report.defined("ATTEMPT", attempt=ATTEMPT["attempt_id"], protocol=ATTEMPT["protocol"], job=GRANTED.job_id or "absent", budget_mib=GRANTED.budget_mib, seeded=",".join(f"{k}:{v}" for k, v in SEEDED.items()))

# %% [markdown]
# ## 2. Parameters

# %%
# resolve every parameter from the layered config, then freeze the registry
LAYERS = [TEAM_ROOT / "config" / "common" / "pipeline.yaml", TEAM_ROOT / "config" / "targets" / TARGET / "target.yaml", TEAM_ROOT / "config" / "experiments" / f"{EXPERIMENT}.yaml"]
K = config.Registry(EXPERIMENT, LAYERS)
RUNS_ROOT = K("RUNS_ROOT", WORKSPACE / "runs", config.as_path)
INTERFACE_DIR = K("INTERFACE_DIR", WORKSPACE / "interface", config.as_path, test=K("INTERFACE_DIR_TEST", WORKSPACE / "interface_test", config.as_path))
CACHE_ROOT = K("CACHE_ROOT", Path(f"/data/scratch/{getpass.getuser()}/digital_twin/cache"), config.as_path)
CACHE_ENABLED = K("CACHE_ENABLED", True, config.as_bool)
CACHE_REFRESH = K("CACHE_REFRESH", False, config.as_bool)
ENVIRONMENT_LAYER = K("ENVIRONMENT_LAYER", "/data/shared/assets/jwst_inspect_scene_v1_1/layers/environment_epoch.usda", config.as_path)

GAIA_TAP_URL = K("GAIA_TAP_URL", "https://gea.esac.esa.int/tap-server/tap/sync")
GAIA_TIMEOUT_S = K("GAIA_TIMEOUT_S", 120.0, float, units="s")
FIELDS = {
    "field1": (K("SD_FIELD1_RA_DEG", 90.0, float, units="deg"), K("SD_FIELD1_DEC_DEG", 0.0, float, units="deg")),
    "field2": (K("SD_FIELD2_RA_DEG", 200.0, float, units="deg"), K("SD_FIELD2_DEC_DEG", -30.0, float, units="deg")),
}
SD_MAG_LIMIT = K("SD_MAG_LIMIT", 5.5, float)
SD_MAX_ROWS = K("SD_MAX_ROWS", 8000, int)
SD_MIN_BLOBS = K("SD_MIN_BLOBS", 8, int)
SD_TOP_BLOBS = K("SD_TOP_BLOBS", 15, int)
SD_THRESHOLD_PERCENTILE = K("SD_THRESHOLD_PERCENTILE", 99.9, float, units="percentile")
SD_MIN_BLOB_PIXELS = K("SD_MIN_BLOB_PIXELS", 2, int, units="px")
SD_TRIANGLE_BRIGHT_COUNT = K("SD_TRIANGLE_BRIGHT_COUNT", 350, int)
SD_SIDE_TOL_DEG = K("SD_SIDE_TOL_DEG", 0.05, float, units="deg")
SD_MIN_SIDE_DEG = K("SD_MIN_SIDE_DEG", 1.5, float, units="deg")
SD_VERIFY_RADIUS_DEG = K("SD_VERIFY_RADIUS_DEG", 0.12, float, units="deg")
SD_MAX_TRIANGLES = K("SD_MAX_TRIANGLES", 1200, int, test=K("SD_MAX_TRIANGLES_TEST", 300, int))
SD_REFINE_ROUNDS = K("SD_REFINE_ROUNDS", 3, int)
SD_MATCHED_FRACTION_MIN = K("SD_MATCHED_FRACTION_MIN", 0.8, float, units="fraction")
SD_RESIDUAL_TOLERANCE_DEG = K("SD_RESIDUAL_TOLERANCE_DEG", 0.05, float, units="deg")
SD_POLE_TILT_MAX_DEG = K("SD_POLE_TILT_MAX_DEG", 0.1, float, units="deg")

SD_RENDER_WIDTH = K("SD_RENDER_WIDTH", 1600, int, units="px")
SD_RENDER_HEIGHT = K("SD_RENDER_HEIGHT", 1200, int, units="px")
SD_RENDER_SPP = K("SD_RENDER_SPP", 64, int, test=K("SD_RENDER_SPP_TEST", 16, int), units="samples")
SD_REQUIRED_MIB = K("SD_REQUIRED_MIB", 11602, int, units="MiB")
SD_TIMEOUT_S = K("SD_TIMEOUT_S", 3600.0, float, units="s")
SD_EXPOSURE_TIME_S = K("SD_EXPOSURE_TIME_S", 100.0, float, units="s")

EXPOSURE_TONEMAP_OP = K("EXPOSURE_TONEMAP_OP", 0, int)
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
RENDER_DENOISER = K("RENDER_DENOISER", False, config.as_bool, note="the denoiser can erase faint point sources, so the star fields render without it")
KIT_EXPERIENCE = K("KIT_EXPERIENCE", "/isaac-sim/apps/isaacsim.exp.base.kit")
KIT_WARMUP_STEPS = K("KIT_WARMUP_STEPS", 2, int, units="steps")

CONTRACT_UP_AXIS = K("CONTRACT_UP_AXIS", "Z", valid="X|Y|Z")
CONTRACT_METERS_PER_UNIT = K("CONTRACT_METERS_PER_UNIT", 1.0, float, units="m/unit")
FIGURE_DPI = K("FIGURE_DPI", 140, int, units="dpi")
TELEMETRY_INTERVAL_S = K("TELEMETRY_INTERVAL_S", 5.0, float, units="s")
CONFIG_HASH = K.freeze()
FLOOR_CHECKS = pd.DataFrame(acceptance.enforce_floors(K.values(), acceptance.load_floors(target=TARGET), run_mode=K.run_mode))
display(FLOOR_CHECKS if len(FLOOR_CHECKS) else pd.DataFrame([{"floors": 0, "note": "no knob in this stage maps to a ratified floor"}]))
display(pd.DataFrame(K.rows())[["knob", "value", "source", "units"]])
report.defined("CONFIG", stage=EXPERIMENT, run_mode=K.run_mode, knobs=len(K), config_hash=CONFIG_HASH[:16])

# %% [markdown]
# ### 2.1 Run Directory, Cache & Telemetry

# %%
# open the run tree, the cache, apply the figure theme, and start sampling compute
RUN = run.Run.open(EXPERIMENT, RUNS_ROOT, CONFIG_HASH, run_mode=K.run_mode, subdirs=("usd", "interface", "renders", "raw"), resolved_config_yaml=K.to_yaml())
RUN.plan_sha256 = ATTEMPT["protocol_sha256"]
THEME = figures.use_project_theme()
TEL = telemetry.Sampler(interval_s=TELEMETRY_INTERVAL_S, device_uuid=GRANTED.device_uuids[0] if GRANTED.device_uuids else "").start()
TEL.set_phase("setup")
ACCEPT = acceptance.Sheet(EXPERIMENT)
CACHE = cache.Cache(CACHE_ROOT, enabled=CACHE_ENABLED, refresh=CACHE_REFRESH)
TRACKER = mlflow_run.Tracker.open(EXPERIMENT, tags={"stage": EXPERIMENT, "run_id": RUN.run_id, "run_mode": K.run_mode, "target": TARGET})
report.defined("RUN", run_id=RUN.run_id, root=RUN.root, renders=RUN.dir("renders"), cache_enabled=CACHE_ENABLED, mlflow=TRACKER.reason)

# %% [markdown]
# ## 3. Dome Field Captures
#
# ### 3.1 Author The Dome-Only Stage
#
# The stage sublayers the published environment layer, deactivates its sun, and leaves the dome at identity orientation, so the whole solve happens in the texture's own equatorial frame. The flight stages then compose the measured offset inside their obliquity rotation.

# %%
# author the dome-only stage with the sun deactivated and the dome at identity
TEL.set_phase("dome_stage")
stage = report.start("DOME STAGE", environment=ENVIRONMENT_LAYER.name)
DOME_STAGE_PATH = RUN.dir("usd") / "stardome_field.usda"
dome_stage = flightstate.open_clean_stage(DOME_STAGE_PATH, up_axis=CONTRACT_UP_AXIS, meters_per_unit=CONTRACT_METERS_PER_UNIT)
dome_stage.GetRootLayer().subLayerPaths = [str(ENVIRONMENT_LAYER)]
dome_world = UsdGeom.Xform.Define(dome_stage, "/World")
dome_stage.SetDefaultPrim(dome_world.GetPrim())
sun_prim = dome_stage.OverridePrim("/World/Environment/Sun")
sun_prim.SetActive(False)
dome_stage.GetRootLayer().Save()
RUN.register(DOME_STAGE_PATH, role="usd")
readback = Usd.Stage.Open(str(DOME_STAGE_PATH))
active_suns = [str(p.GetPath()) for p in readback.Traverse() if p.GetTypeName() == "DistantLight"]
print(f"dome stage {DOME_STAGE_PATH.name}: active distant lights {active_suns}, dome at identity orientation")
stage.done("AUTHORED", layer=DOME_STAGE_PATH.name, active_suns=len(active_suns))

# %% [markdown]
# ### 3.2 Capture The Fields
#
# One view per field centre, cameras at the origin looking along the equatorial field direction with celestial north up, fixed long exposure, no denoiser, and only the color buffers, because a dome-only frame has no finite depth.

# %%
# capture each field through the standard container path, budget gated
stage = report.start("FIELD CAPTURES", fields=len(FIELDS), px=f"{SD_RENDER_WIDTH}x{SD_RENDER_HEIGHT}", spp=SD_RENDER_SPP, exposure_s=SD_EXPOSURE_TIME_S)
RENDER_BLOCKER = ""
try:
    allocation.require(GRANTED, SD_REQUIRED_MIB, what="the star field captures")
except allocation.AllocationError as exc:
    RENDER_BLOCKER = str(exc)
CAPTURES = {}
if not RENDER_BLOCKER:
    north = np.array([0.0, 0.0, 1.0])
    views = []
    for name, (ra, dec) in FIELDS.items():
        direction = flightstate.radec_unit(ra, dec)
        up = flightstate.unit(north - np.dot(north, direction) * direction)
        views.append({"name": name, "position": [0.0, 0.0, 0.0], "look_at": [float(part) for part in direction * 1000.0], "up": [float(part) for part in up]})
    result = renderstage.capture(
        name="stardome_fields",
        render_category="mission_physics",
        stage_path=DOME_STAGE_PATH,
        views=views,
        out_dir=RUN.dir("renders") / "fields",
        log_path=RUN.dir("logs") / "stardome_capture.log",
        width=SD_RENDER_WIDTH,
        height=SD_RENDER_HEIGHT,
        total_spp=SD_RENDER_SPP,
        knobs=K.values(),
        exposure_mode="fixed",
        exposure_time_s=SD_EXPOSURE_TIME_S,
        annotators="rgb,HdrColor",
        require_semantic_classes=0,
        max_unlabelled_fraction=1.0,
        timeout_s=SD_TIMEOUT_S,
        cache=CACHE,
        extra_flags=["--no-exposure-probe"],
    )
    if not result.ok:
        raise RuntimeError(f"star field capture failed: {result.reason}")
    for name in FIELDS:
        sidecar = json.loads((RUN.dir("renders") / "fields" / f"{name}.sidecar.json").read_text(encoding="utf-8"))
        CAPTURES[name] = sidecar
        stage.step(field=name, status=result.status, focal_mm=sidecar["camera_params"]["cameraFocalLength"], aperture_mm=sidecar["camera_params"]["cameraAperture"])
    stage.done("MEASURED", fields=len(CAPTURES))
else:
    print(f"star field captures BLOCKED: {RENDER_BLOCKER}")
    stage.done("BLOCKED", blocker=RENDER_BLOCKER[:160])

# %% [markdown]
# ## 4. Catalog & Star Extraction
#
# ### 4.1 All-Sky Gaia Catalog
#
# The dome's orientation is the unknown, so the reference is the whole bright sky, not a cone around an assumed field: one all-sky Gaia DR3 magnitude cut through the TAP service, cached in the attempt raw tree with URL, retrieved-at, and sha256 in the manifest. Gaia astrometry is epoch J2016.0; bright-star proper motion to J2000 stays far below the residual tolerance and is carried as a documented approximation.

# %%
# fetch the all-sky bright catalog, connectivity gated
TEL.set_phase("catalog_and_extraction")
stage = report.start("GAIA ALL-SKY", mag_limit=SD_MAG_LIMIT, max_rows=SD_MAX_ROWS)
RAW_DIR = RUN.dir("raw")
RAW_MANIFEST = RAW_DIR / "manifest.csv"
CATALOG_DIRS, BRIGHT_DIRS, FETCH_BLOCKER = None, None, ""
try:
    table = np.atleast_1d(stardome.fetch_gaia_cone(tap_url=GAIA_TAP_URL, ra_deg=0.0, dec_deg=0.0, radius_deg=180.0, mag_limit=SD_MAG_LIMIT, max_rows=SD_MAX_ROWS, dataset="gaia_allsky", out_csv=RAW_DIR / "gaia_allsky.csv", raw_dir=RAW_DIR, manifest_csv=RAW_MANIFEST, timeout_s=GAIA_TIMEOUT_S))
    CATALOG_DIRS = np.array([flightstate.radec_unit(row["ra"], row["dec"]) for row in table])
    BRIGHT_DIRS = CATALOG_DIRS[np.argsort(table["phot_g_mean_mag"])[:SD_TRIANGLE_BRIGHT_COUNT]]
    stage.done("MEASURED", rows=len(CATALOG_DIRS), bright_subset=len(BRIGHT_DIRS))
except (requests.RequestException, RuntimeError) as exc:
    FETCH_BLOCKER = f"{type(exc).__name__}: {exc}"
    stage.done("BLOCKED", blocker=FETCH_BLOCKER[:160])

# %% [markdown]
# ### 4.2 Star Blobs & Directions
#
# Blob centroids from the linear HDR luminance above the percentile threshold, mapped to world directions through the recorded pinhole camera. The vertical film aperture follows from the horizontal aperture and the image aspect, matching the renderer's fit convention. Both image parities ride into the solve, because triangle side matching is chirality-blind and a mirrored map must surface as a named finding, not a silent accept.

# %%
# extract blobs per field and build the joint direction sets for both parities
stage = report.start("STAR BLOBS", fields=len(CAPTURES), threshold_percentile=SD_THRESHOLD_PERCENTILE, top=SD_TOP_BLOBS)
BLOBS, OBSERVED_PARITY = {}, {"normal": [], "mirrored": []}
if CAPTURES and not FETCH_BLOCKER:
    for name, sidecar in CAPTURES.items():
        hdr = np.load(RUN.dir("renders") / "fields" / f"{name}__HdrColor.npy").astype(np.float64)
        luma = hdr[..., :3] @ spectral.REC709_LUMA_WEIGHTS
        blobs = stardome.extract_star_blobs(luma, threshold_percentile=SD_THRESHOLD_PERCENTILE, min_pixels=SD_MIN_BLOB_PIXELS, top_n=SD_TOP_BLOBS)
        BLOBS[name] = blobs
        aperture_h = float(sidecar["camera_params"]["cameraAperture"][0])
        common = {
            "width": SD_RENDER_WIDTH,
            "height": SD_RENDER_HEIGHT,
            "focal_mm": float(sidecar["camera_params"]["cameraFocalLength"]),
            "aperture_mm": (aperture_h, aperture_h * SD_RENDER_HEIGHT / SD_RENDER_WIDTH),
            "position": np.array(sidecar["position"]),
            "look_at": np.array(sidecar["look_at"]),
            "up": np.array(sidecar["up"]),
        }
        OBSERVED_PARITY["normal"].append(stardome.pixel_directions(blobs, flip_u=False, flip_v=False, **common))
        OBSERVED_PARITY["mirrored"].append(stardome.pixel_directions(blobs, flip_u=True, flip_v=False, **common))
        stage.step(field=name, blobs=len(blobs), brightest_flux=float(blobs[0, 2]))
    OBSERVED_PARITY = {parity: np.vstack(parts) for parity, parts in OBSERVED_PARITY.items()}
    stage.done("MEASURED", fields=len(BLOBS), joint_blobs=len(OBSERVED_PARITY["normal"]))
else:
    OBSERVED_PARITY = {}
    stage.done("SKIPPED", reason=RENDER_BLOCKER or FETCH_BLOCKER or "no captures")
BLOB_YIELD_OK = bool(BLOBS) and all(len(blobs) >= SD_MIN_BLOBS for blobs in BLOBS.values())

# %% [markdown]
# ## 5. Orientation Solve
#
# ### 5.1 Triangle Voting Across Both Fields
#
# The full texture-to-equatorial rotation solves by triangle voting: seeded observed triangles, including cross-field baselines, match bright-catalog triangles by side lengths, each hypothesis is Wahba-fitted and verified by tight matches of every blob against the all-sky catalog, and the winner refines over its matched pairs. The pure pole-spin hypothesis is then judged by the measured pole tilt rather than assumed.

# %%
# solve the rotation for both parities and take the consensus
TEL.set_phase("orientation_solve")
stage = report.start("ORIENTATION SOLVE", parities=len(OBSERVED_PARITY), side_tol_deg=SD_SIDE_TOL_DEG, verify_radius_deg=SD_VERIFY_RADIUS_DEG, max_triangles=SD_MAX_TRIANGLES)
SOLVES = {}
for parity, observed in OBSERVED_PARITY.items():
    started = time.perf_counter()
    SOLVES[parity] = stardome.solve_rotation(
        observed=observed,
        catalog_dirs=CATALOG_DIRS,
        triangle_dirs=BRIGHT_DIRS,
        side_tol_deg=SD_SIDE_TOL_DEG,
        min_side_deg=SD_MIN_SIDE_DEG,
        verify_radius_deg=SD_VERIFY_RADIUS_DEG,
        max_triangles=SD_MAX_TRIANGLES,
        refine_rounds=SD_REFINE_ROUNDS,
        seed=run.PROJECT_SEED,
        progress=lambda parity=parity, **kw: stage.step(parity=parity, **kw),
    )
    stage.step(parity=parity, consensus=SOLVES[parity].get("consensus", False), matches=SOLVES[parity].get("matches"), elapsed_s=round(time.perf_counter() - started, 1))
if SOLVES:
    WINNER = max(SOLVES, key=lambda parity: SOLVES[parity].get("matches", -1))
    FIT = SOLVES[WINNER]
    MIRRORED = WINNER == "mirrored"
    CONSENSUS = bool(FIT.get("consensus"))
    MEASURED_OFFSET_DEG = float(FIT.get("equivalent_pole_spin_deg", float("nan")))
    POLE_TILT_DEG = float(FIT.get("pole_tilt_deg", float("nan")))
    MATCHED_FRACTION = float(FIT.get("matched_fraction", 0.0))
    MEDIAN_MATCHED_DEG = float(FIT.get("median_matched_deg", float("nan")))
    RESIDUAL_OK = CONSENSUS and MEDIAN_MATCHED_DEG <= SD_RESIDUAL_TOLERANCE_DEG and MATCHED_FRACTION >= SD_MATCHED_FRACTION_MIN
    SPIN_MODEL_OK = CONSENSUS and POLE_TILT_DEG <= SD_POLE_TILT_MAX_DEG
    SOLVE_TABLE = pd.DataFrame([{"parity": parity, **{k: v for k, v in fit.items() if k not in ("rotation_rows",)}} for parity, fit in SOLVES.items()])
    display(SOLVE_TABLE)
    print(f"winner={WINNER} consensus={CONSENSUS} matches={FIT.get('matches')}/{FIT.get('observed_count')} median={MEDIAN_MATCHED_DEG:.4f}deg spin={MEASURED_OFFSET_DEG:.3f}deg pole_tilt={POLE_TILT_DEG:.3f}deg")
    stage.done("MEASURED" if CONSENSUS else "FAILED", winner=WINNER, matches=FIT.get("matches"), spin_deg=MEASURED_OFFSET_DEG, pole_tilt_deg=POLE_TILT_DEG)
else:
    SOLVE_TABLE, FIT, WINNER = pd.DataFrame(), {}, ""
    CONSENSUS, MIRRORED, RESIDUAL_OK, SPIN_MODEL_OK = False, False, False, False
    MEASURED_OFFSET_DEG, POLE_TILT_DEG, MATCHED_FRACTION, MEDIAN_MATCHED_DEG = float("nan"), float("nan"), 0.0, float("nan")
    stage.done("SKIPPED", reason=RENDER_BLOCKER or FETCH_BLOCKER or "nothing to solve")

# %% [markdown]
# ### 5.2 Field Evidence Figure
#
# Each rendered field with its extracted blobs circled and the all-sky catalog projected through the measured rotation, so the match is visible, not just scored.

# %%
# overlay catalog projections through the measured rotation on each rendered field
stage = report.start("FIELD FIGURE", fields=len(BLOBS) if CONSENSUS else 0)
if CONSENSUS:
    rotation = np.array(FIT["rotation_rows"])
    fig, axes = plt.subplots(1, len(BLOBS), figsize=(9.5 * len(BLOBS), 7.5), squeeze=False)
    for column, (name, blobs) in enumerate(BLOBS.items()):
        ax = axes[0][column]
        ax.imshow(plt.imread(RUN.dir("renders") / "fields" / f"{name}__rgb.png"))
        ax.scatter(blobs[:, 0], blobs[:, 1], s=120, facecolors="none", edgecolors=figures.ACCENT, linewidths=1.2, label="rendered blobs")
        sidecar = CAPTURES[name]
        forward = flightstate.unit(np.array(sidecar["look_at"]) - np.array(sidecar["position"]))
        right = flightstate.unit(np.cross(forward, np.array(sidecar["up"])))
        cam_up = np.cross(right, forward)
        # The rotation maps texture-frame directions to equatorial; the catalog projects back through its transpose.
        catalog_in_texture = CATALOG_DIRS @ rotation
        focal = float(sidecar["camera_params"]["cameraFocalLength"])
        aperture_h = float(sidecar["camera_params"]["cameraAperture"][0])
        aperture_v = aperture_h * SD_RENDER_HEIGHT / SD_RENDER_WIDTH
        in_front = catalog_in_texture @ forward > 0.2
        x = (catalog_in_texture[in_front] @ right) / (catalog_in_texture[in_front] @ forward) * focal / aperture_h
        y = (catalog_in_texture[in_front] @ cam_up) / (catalog_in_texture[in_front] @ forward) * focal / aperture_v
        sign_u = -1.0 if MIRRORED else 1.0
        u = (sign_u * x + 0.5) * SD_RENDER_WIDTH - 0.5
        v = (-y + 0.5) * SD_RENDER_HEIGHT - 0.5
        keep = (u >= 0) & (u < SD_RENDER_WIDTH) & (v >= 0) & (v < SD_RENDER_HEIGHT)
        ax.scatter(u[keep], v[keep], s=30, marker="+", color="#61afef", label="Gaia through measured rotation")
        ax.set_title(f"{name}: {int(keep.sum())} catalog stars in frame")
        ax.axis("off")
        ax.legend(fontsize=8, loc="lower right")
    fig.suptitle(f"Star dome orientation: spin {MEASURED_OFFSET_DEG:.3f} deg, pole tilt {POLE_TILT_DEG:.3f} deg, {FIT['matches']}/{FIT['observed_count']} blobs at {MEDIAN_MATCHED_DEG:.4f} deg median")
    figures.publish(
        fig,
        RUN.dir("figures") / "stardome_alignment.png",
        subject="each rendered dome field with extracted star blobs circled and the all-sky Gaia catalog projected through the measured texture-to-equatorial rotation",
        sidecar={"run_id": RUN.run_id, "fit": {k: v for k, v in FIT.items()}, "winner_parity": WINNER, "fields": {name: list(center) for name, center in FIELDS.items()}},
        dpi=FIGURE_DPI,
    )
    stage.done("MEASURED", fields=len(BLOBS))
else:
    stage.done("SKIPPED", reason="no consensus to draw")

# %% [markdown]
# ## 6. Acceptance & Close-Out
#
# ### 6.1 Acceptance Criteria

# %%
# score every criterion of this stage against a measurement made above
TEL.set_phase("acceptance_and_close_out")
stage = report.start("ACCEPTANCE", experiment=EXPERIMENT, criteria=5)
blocked_reason = RENDER_BLOCKER or FETCH_BLOCKER
ACCEPT.record(
    "SD-01",
    "Each rendered field yields at least the required star-blob count",
    passed=(BLOB_YIELD_OK if not blocked_reason else None),
    measured=(" ".join(f"{name}:blobs={len(blobs)}" for name, blobs in BLOBS.items()) + f" required={SD_MIN_BLOBS}") if BLOBS else f"unmeasured: {blocked_reason}",
    evidence=str(RUN.dir("renders") / "fields"),
)
ACCEPT.record(
    "SD-02",
    "The triangle-vote consensus matches most blobs to the all-sky catalog inside the residual tolerance",
    passed=(RESIDUAL_OK if SOLVES else None),
    measured=(f"consensus={CONSENSUS} matches={FIT.get('matches')}/{FIT.get('observed_count')} fraction={MATCHED_FRACTION:.2f} median={MEDIAN_MATCHED_DEG:.4f}deg required_fraction={SD_MATCHED_FRACTION_MIN} tolerance={SD_RESIDUAL_TOLERANCE_DEG}deg") if SOLVES else f"unmeasured: {blocked_reason}",
    evidence=str(RUN.dir("figures") / "stardome_alignment.png"),
)
ACCEPT.record(
    "SD-03",
    "The measured rotation is a pure pole spin, confirming the one-knob azimuthal model",
    passed=(SPIN_MODEL_OK if SOLVES else None),
    measured=(f"pole_tilt={POLE_TILT_DEG:.4f}deg max={SD_POLE_TILT_MAX_DEG}deg spin={MEASURED_OFFSET_DEG:.3f}deg") if SOLVES else f"unmeasured: {blocked_reason}",
    evidence=str(RUN.dir("figures") / "stardome_alignment.png"),
)
ACCEPT.record(
    "SD-04",
    "The winning parity is unmirrored, so the offset knob alone aligns the dome",
    passed=((CONSENSUS and not MIRRORED) if SOLVES else None),
    measured=(f"winner={WINNER} normal_matches={SOLVES.get('normal', {}).get('matches')} mirrored_matches={SOLVES.get('mirrored', {}).get('matches')}") if SOLVES else f"unmeasured: {blocked_reason}",
    evidence=str(RUN.dir("figures") / "stardome_alignment.png"),
)
ALIGNMENT_PATH = None
if SOLVES and CONSENSUS:
    payload = {
        "schema": "digital-twin-stardome-alignment-v2",
        "starmap": "starmap_2020_16k",
        "environment_layer": str(ENVIRONMENT_LAYER),
        "measured_offset_deg": MEASURED_OFFSET_DEG,
        "pole_tilt_deg": POLE_TILT_DEG,
        "winner_parity": WINNER,
        "fit": {parity: {k: v for k, v in fit.items()} for parity, fit in SOLVES.items()},
        "fields": {name: {"ra_deg": center[0], "dec_deg": center[1]} for name, center in FIELDS.items()},
        "gaia_epoch_note": "Gaia DR3 astrometry at epoch J2016.0; bright-star proper motion to J2000 is far below the residual tolerance",
        "produced_by": {"experiment": EXPERIMENT, "attempt": ATTEMPT["attempt_id"], "run_id": RUN.run_id, "code_commit": GIT["commit"], "config_hash": CONFIG_HASH},
    }
    ALIGNMENT_PATH = RUN.write_json(RUN.dir("interface") / "stardome_alignment.json", payload, role="interface")
    INTERFACE_DIR.mkdir(parents=True, exist_ok=True)
    renderstage.publish_layer(ALIGNMENT_PATH, INTERFACE_DIR / ALIGNMENT_PATH.name)
ACCEPT.record(
    "SD-05",
    "The alignment artifact publishes with full provenance",
    passed=(ALIGNMENT_PATH is not None and ALIGNMENT_PATH.exists()) if SOLVES else None,
    measured=str(ALIGNMENT_PATH) if ALIGNMENT_PATH else (f"no consensus: {blocked_reason}" if blocked_reason else "no consensus to publish"),
    evidence=str(INTERFACE_DIR),
)
display(ACCEPT.frame())
ACCEPTANCE_PATH = RUN.write_json(RUN.dir("reports") / "acceptance.json", ACCEPT.payload(), role="report")
stage.done("MEASURED" if ACCEPT.green else "FAILED", green=ACCEPT.green, **ACCEPT.counts)

# %% [markdown]
# ### 6.2 Run Manifest, Compute & Summary

# %%
# write the manifest, stop sampling, and close the run
stage = report.start("CLOSE", artifacts=len(RUN.artifacts))
MANIFEST_ROWS = pd.DataFrame(RUN.manifest_rows())
display(MANIFEST_ROWS)
RUN.write_text(RUN.dir("reports") / "artifact_manifest.csv", MANIFEST_ROWS.to_csv(index=False), role="manifest", register=False)
TEL.set_phase("close-out")
COMPUTE = TEL.stop()
COMPUTE_PARQUET = TEL.write(RUN.dir("reports") / "compute_samples.parquet")
RUN.register(COMPUTE_PARQUET, role="telemetry")
if not COMPUTE.empty:
    fig = figures.compute_plot(COMPUTE, title=f"Compute usage across {EXPERIMENT}, {len(COMPUTE)} samples")
    figures.publish(fig, RUN.dir("figures") / "compute_usage.png", subject="CPU, GPU, RAM, disk and network across the whole notebook by phase", sidecar={"run_id": RUN.run_id, "samples": len(COMPUTE), "peak_gpu_mib": TEL.peak_gpu_mib(), "phases": sorted(COMPUTE["phase"].astype(str).unique().tolist())}, dpi=FIGURE_DPI)
    PHASE_TABLE = perf.phase_table(COMPUTE)
    RUN.write_text(RUN.dir("reports") / "phase_compute.csv", PHASE_TABLE.to_csv(index=False), role="table")
    display(PHASE_TABLE)
ELAPSED_S = time.perf_counter() - NOTEBOOK_STARTED
SUMMARY = {
    **RUN.identity(),
    "run_mode": K.run_mode,
    "attempt": ATTEMPT["attempt_id"],
    "acceptance_green": ACCEPT.green,
    "acceptance_counts": ACCEPT.counts,
    "measured_offset_deg": MEASURED_OFFSET_DEG,
    "pole_tilt_deg": POLE_TILT_DEG,
    "matched_fraction": MATCHED_FRACTION,
    "mirrored": MIRRORED,
    "blocker": blocked_reason or "none",
    "artifacts": len(RUN.artifacts),
    "mlflow": TRACKER.state(),
    "elapsed_s": round(ELAPSED_S, 1),
}
SUMMARY_PATH = RUN.write_json(RUN.dir("reports") / "run_summary.json", SUMMARY, role="report")
TRACKER.params({"run_id": RUN.run_id, "config_hash": CONFIG_HASH, "protocol_sha256": ATTEMPT["protocol_sha256"], "run_mode": K.run_mode})
TRACKER.metrics({"acceptance_pass": float(ACCEPT.counts["PASS"]), "acceptance_fail": float(ACCEPT.counts["FAIL"]), "acceptance_blocked": float(ACCEPT.counts["BLOCKED"]), "elapsed_s": float(ELAPSED_S)})
TRACKER.artifact(SUMMARY_PATH)
TRACKER.close("FINISHED" if ACCEPT.green else "FAILED")
display(pd.DataFrame([{k: str(v)[:70] for k, v in SUMMARY.items()}]).T.rename(columns={0: "value"}))
CLOSE_STATUS = "MEASURED" if ACCEPT.green else ("FAILED" if ACCEPT.counts["FAIL"] else "BLOCKED")
print(f"[{EXPERIMENT} done] status={CLOSE_STATUS} green={ACCEPT.green} artifacts={len(RUN.artifacts)} root={RUN.root} elapsed_s={ELAPSED_S:,.1f}", flush=True)

# %% [markdown]
# ### 6.3 Feeds Into
#
# A green run's measured spin becomes the documented default of `DT_STARDOME_RA_OFFSET_DEG` in the `flight_epoch_replay` configuration with a decisions entry, and the flight stages re-author with the aligned dome on their next run. A nonzero pole tilt would instead be a named finding requiring the flight stages to compose the full measured rotation.
