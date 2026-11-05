# %% [markdown]
# # Measured Materials V1: Grounded Textures & Optics
#
# Materials radiometry study, experiment `measured_materials_v1`, adapting the proven weeks 1 to 6 texture and material method from the frozen archive into one study-owned run.
#
# Every appearance layer this stage produces grounds in measured data. The measured-data audit confirms the optical constant tables, the TSIS-1 solar spectrum and the all-sky star maps can carry the material and lighting work. The shipped texture maps convert at native resolution, prove byte-identical regeneration across independent runs, and publish as the set the material library reads. The textured library binds the converted maps through `UsdShade` from the recovered shading network, and five measured materials, gold mirror, aluminised kapton, MLI foil, truss composite and bus surface, derive their optical response from published n and k tables rather than tuned constants. The close re-checks that the completed library binds the geometry stage's rebuilt hierarchy at the configured bound fraction and that the library meets its ratified size floor.
#
# The upstream is `geometry_rebuild_v1`: the aligned raw import, the rebuilt component subtrees and the canonical camera rig are resolved from its newest green run under this attempt's runs root, never from a shared interface path. The glare consistency measurement is not this stage's; it measures release masks and lives in `release_gate_v1`.
#
# Every input is read from the read-only raw corpus or from the upstream run. Every output lands under this attempt's run directory and is registered in a manifest with its sha256.

# %% [markdown]
# ## Contents
#
# - [1. Setup & Provenance](#1-setup--provenance)
# - [2. Parameters](#2-parameters)
# - [3. Measured Data Audit](#3-measured-data-audit)
# - [4. Texture Inventory & Conversion](#4-texture-inventory--conversion)
# - [5. Byte-Identity Drill](#5-byte-identity-drill)
# - [6. Textured Material Library](#6-textured-material-library)
# - [7. Measured Optics: Gold & Kapton](#7-measured-optics-gold--kapton)
# - [8. MLI & Truss](#8-mli--truss)
# - [9. Bus Surface & Library Floor](#9-bus-surface--library-floor)
# - [10. Acceptance & Close-Out](#10-acceptance--close-out)

# %% [markdown]
# ## 1. Setup & Provenance
#
# ### 1.1 Imports & Environment
#
# The kernel is the shared pinned environment so any member reproduces this run. The harness lives in `dtlib`, installed from this tree, and the graduated programs live in `src/programs` as real files rather than strings inside a cell.

# %%
# imports
import getpass
import json
import os
import platform
import shutil
import sys
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import OpenImageIO as oiio
import pandas as pd
import yaml
from IPython.display import display
from pxr import Gf, Sdf, Usd, UsdGeom, UsdShade

import dtlib
from dtlib import (
    acceptance,
    appearance_author,
    appearance_spec,
    cache,
    config,
    figures,
    materials,
    mlflow_run,
    perf,
    renderstage,
    report,
    run,
    scene,
    source_shading,
    spectral,
    telemetry,
    thinfilm,
)
from programs import contract_rules, convert_textures, scene_compose, subtree_assemble

NOTEBOOK_STARTED = time.perf_counter()
EXPERIMENT = "measured_materials_v1"
STUDY = "materials_radiometry"
TEAM_ROOT = Path(dtlib.__file__).resolve().parents[2]
PROGRAMS = TEAM_ROOT / "src" / "programs"
TARGET = os.environ.get("DT_TARGET", "jwst")

report.defined("ENV", experiment=EXPERIMENT, study=STUDY, target=TARGET, python=platform.python_version(), executable=sys.executable, platform=platform.platform(terse=True), numpy=np.__version__, pandas=pd.__version__, team_root=TEAM_ROOT)

# %% [markdown]
# ### 1.2 Attempt Binding & Seed
#
# The run binds to the attempt root `tools/allocate_attempt.py` granted it, verifies the protocol pin the attempt was allocated against, and seeds every library that takes a seed. A run that cannot prove which protocol revision it executes is a run whose scope is unverifiable.

# %%
# bind this run to its allocated attempt and verify the protocol pin
ATTEMPT_ROOT = Path(os.environ["DT_ATTEMPT_ROOT"])
ATTEMPT = json.loads((ATTEMPT_ROOT / "attempt.json").read_text(encoding="utf-8"))
if ATTEMPT["experiment"] not in (EXPERIMENT, "target_build_v1"):
    raise ValueError(f"attempt {ATTEMPT['attempt_id']} was allocated for {ATTEMPT['experiment']}, not {EXPERIMENT}")
WORKSPACE = ATTEMPT_ROOT / "outputs"
SEEDED = run.seed_everything()
GIT = run.git_identity(TEAM_ROOT)
report.defined("ATTEMPT", attempt=ATTEMPT["attempt_id"], experiment=ATTEMPT["experiment"], protocol=ATTEMPT["protocol"], protocol_sha256=ATTEMPT["protocol_sha256"][:16], seed=run.PROJECT_SEED, seeded=",".join(f"{k}:{v}" for k, v in SEEDED.items()), code_commit=GIT["commit"][:12], worktree=GIT["state"])

# %% [markdown]
# ## 2. Parameters
#
# Every tunable this stage uses is resolved here from the layered configuration, common pipeline then target then experiment, with a `DT_` environment override, and the registry then freezes so no later cell can introduce a parameter. The default mode is the full run over the whole texture corpus; test mode reduces the first conversion pass through a named parameter and runs the same code.

# %%
# resolve every parameter from the layered config, then freeze the registry
LAYERS = [TEAM_ROOT / "config" / "common" / "pipeline.yaml", TEAM_ROOT / "config" / "targets" / TARGET / "target.yaml", TEAM_ROOT / "config" / "experiments" / f"{EXPERIMENT}.yaml"]
K = config.Registry(EXPERIMENT, LAYERS)
PKG_PATH = config.path_resolver(TEAM_ROOT)
RUNS_ROOT = K("RUNS_ROOT", WORKSPACE / "runs", config.as_path)
INTERFACE_DIR = K("INTERFACE_DIR", WORKSPACE / "interface", config.as_path, test=K("INTERFACE_DIR_TEST", WORKSPACE / "interface_test", config.as_path), note="test mode publishes its own tree so a pre-check never poses as full evidence")
CACHE_ROOT = K("CACHE_ROOT", Path(f"/data/scratch/{getpass.getuser()}/digital_twin/cache"), config.as_path, note="identity-keyed cache shared across attempts; a hit is validated file by file")
CACHE_ENABLED = K("CACHE_ENABLED", True, config.as_bool)
CACHE_REFRESH = K("CACHE_REFRESH", False, config.as_bool)

DATA_ROOT = K("DATA_ROOT", "/data/shared/raw", config.as_path)
REFERENCE_STAGE = K("REFERENCE_STAGE", DATA_ROOT / "jwst_geometry/model_a/nasa-jwst-model-a.usdc", config.as_path)
SHADING_NETWORK_JSON = K("SHADING_NETWORK_JSON", DATA_ROOT / "jwst_geometry/model_a/shading_network_model_a.json", config.as_path)
SOURCE_IMAGES_DIR = K("SOURCE_IMAGES_DIR", DATA_ROOT / "jwst_geometry/model_a/src/sourceimages", config.as_path)
OPTICAL_CONSTANTS_DIR = K("OPTICAL_CONSTANTS_DIR", DATA_ROOT / "env_lighting/optical_constants", config.as_path)
SOLAR_SPECTRUM_CSV = K("SOLAR_SPECTRUM_CSV", DATA_ROOT / "env_lighting/solar/tsis1_hsrs.csv", config.as_path)
STARMAP_DIR = K("STARMAP_DIR", DATA_ROOT / "env_lighting/starmaps", config.as_path)
SUBTREE_SPEC = K("SUBTREE_SPEC", "config/targets/jwst/subtree_spec.yaml", PKG_PATH)
SUBTREE_OVERLAY_FILE = K("SUBTREE_OVERLAY_FILE", "component_subtrees.usdc", note="the geometry stage's component overlay, in crate format because the flight-geometry parts write per-vertex arrays for hundreds of thousands of points")

REQUIRED_COATING_ELEMENTS = K("REQUIRED_COATING_ELEMENTS", "Au,Al,Si", config.as_str_list)
STARMAP_SAMPLE_ROWS = K("STARMAP_SAMPLE_ROWS", 64, int, units="scanlines")
SPECTRUM_SAMPLE_ROWS = K("SPECTRUM_SAMPLE_ROWS", 0, int, units="rows")
FORMULA_TABULATION_SAMPLES = K("FORMULA_TABULATION_SAMPLES", 256, int, units="samples", note="points a formula-1 (Sellmeier) table is evaluated at across its valid range for the audit and figures")
SPECTRUM_BAND_NM = (K("SPECTRUM_BAND_NM_LOW", 400.0, float, units="nm"), K("SPECTRUM_BAND_NM_HIGH", 700.0, float, units="nm"))
SOLAR_CONSTANT_REFERENCE_W_M2 = K("SOLAR_CONSTANT_REFERENCE_W_M2", 1361.0, float, units="W/m^2")
SOLAR_CONSTANT_TOLERANCE = K("SOLAR_CONSTANT_TOLERANCE", 0.15, float, units="fraction")

TEXTURE_GLOB = K("TEXTURE_GLOB", "*.iff,*.hdr")
TEXTURE_LDR_FORMAT = K("TEXTURE_LDR_FORMAT", "png")
TEXTURE_HDR_FORMAT = K("TEXTURE_HDR_FORMAT", "exr")
TEXTURE_LIMIT = K("TEXTURE_LIMIT", 0, int, test=K("TEXTURE_LIMIT_TEST", 3, int), units="maps")
TEXTURE_PATHTRACED_ROLES = K("TEXTURE_PATHTRACED_ROLES", "bump,color", config.as_str_list)
TEXTURE_LEGACY_ROLES = K("TEXTURE_LEGACY_ROLES", "reflection_environment,reflection_normal,specular_rolloff", config.as_str_list)
CONVERSION_FIDELITY_FLOOR = K("CONVERSION_FIDELITY_FLOOR", 1.0, float, units="fraction")
REGENERATION_RUNS = K("REGENERATION_RUNS", 2, int, units="runs")
TEXTURES_INTERFACE_DIR = K("TEXTURES_INTERFACE_DIR", INTERFACE_DIR / "textures", config.as_path)

MATERIAL_ROLE_TO_USDSHADE = dict(pair.split(":") for pair in K("MATERIAL_ROLE_TO_USDSHADE", "color:diffuseColor,bump:normal", config.as_str_list))
MATERIAL_RAW_COLORSPACE_ROLES = K("MATERIAL_RAW_COLORSPACE_ROLES", "bump", config.as_str_list)
MATERIAL_NORMAL_ROLES = K("MATERIAL_NORMAL_ROLES", "bump", config.as_str_list)
MATERIAL_TANGENT_NORMAL_ROLES = K("MATERIAL_TANGENT_NORMAL_ROLES", "", config.as_str_list, note="roles whose maps are already tangent-space normal maps (a glTF normalTexture), bound with the normal scale and bias and never converted from height")
TEXTURE_ST_PRIMVAR = K("TEXTURE_ST_PRIMVAR", "st")
SOURCE_SHADING_DEFAULTS = K("SOURCE_SHADING_DEFAULTS", "config/common/source_shading_defaults.yaml", PKG_PATH, note="cited node and format defaults a source file omits; an absent key reads the authoring tool's documented default")
TEXTURE_REFLECTION_IMAGE_PATTERN = K("TEXTURE_REFLECTION_IMAGE_PATTERN", "_refl_", note="a reflection-environment capture is lighting, never a height field, whichever chain names it")
BUMP_NORMAL_P99_TILT_DEG = K("BUMP_NORMAL_P99_TILT_DEG", 20.0, float, units="deg", note="the source height maps carry relief shape but no depth; the converted normal map tilts to this angle at its 99th percentile")
BUMP_MAX_CHANNEL_SPREAD = K("BUMP_MAX_CHANNEL_SPREAD", 0.02, float, units="fraction", note="a height map is grayscale; a map whose channels differ more at the 99th percentile is refused")
LIBRARY_ROOT = K("LIBRARY_ROOT", "/World/Looks/MaterialLibrary")
MEASURED_ROOT = K("MEASURED_ROOT", "/World/Looks/MeasuredMaterials")

# the material families are target data: every family names its measured table, its knobs and its class in the spec
MATERIALS_SPEC_SCHEMA = K("MATERIALS_SPEC_SCHEMA", 1, int, valid="1|2", note="1 reads measured_materials.yaml, one family per class; 2 reads the appearance specification, one family per class and source material")
MEASURED_MATERIALS_SPEC = K("MEASURED_MATERIALS_SPEC", TEAM_ROOT / "config" / "targets" / TARGET / "measured_materials.yaml", config.as_path, note="per-target material family specification filling the three fixed layer slots the pipeline consumes")
APPEARANCE_SPEC = K("APPEARANCE_SPEC", f"config/targets/{TARGET}/appearance_spec.yaml", PKG_PATH)
DETAIL_TEXTURE_SIZE = K("DETAIL_TEXTURE_SIZE", 1024, int, units="px", note="edge of a generated detail normal map")
DETAIL_UV_TILE_M = K("DETAIL_UV_TILE_M", 1.0, float, units="m", note="metres one texture tile spans on the UVs the appearance fixes rebuild; the same knob sets both")
if MATERIALS_SPEC_SCHEMA not in (1, 2):
    raise ValueError(f"MATERIALS_SPEC_SCHEMA is {MATERIALS_SPEC_SCHEMA}; the stage reads schema 1 or 2")
FAMILY_SPECS = []
RESOLVED_FAMILIES: list = []
APPEARANCE: dict = {}
if MATERIALS_SPEC_SCHEMA == 2:
    APPEARANCE = appearance_spec.load(APPEARANCE_SPEC)
    RESOLVED_FAMILIES = appearance_spec.resolve(APPEARANCE, K)
    MATERIALS_SPEC = {"schema": 2, "layers": APPEARANCE["layers"]}
else:
    MATERIALS_SPEC = yaml.safe_load(MEASURED_MATERIALS_SPEC.read_text(encoding="utf-8"))
    if int(MATERIALS_SPEC.get("schema", 0)) != 1:
        raise ValueError(f"measured_materials.yaml declares schema {MATERIALS_SPEC.get('schema')}, schema 1 is the one-family-per-class form")
for spec_layer_name, spec_layer in (MATERIALS_SPEC["layers"].items() if MATERIALS_SPEC_SCHEMA == 1 else []):
    for family in spec_layer["families"]:
        resolved = {
            "layer": spec_layer_name,
            "slot": spec_layer["slot"],
            "name": family["name"],
            "table": K(family["table_knob"], family["table_default"]),
            "roughness": K(family["roughness_knob"], float(family["roughness_default"]), float, units="dimensionless"),
            "applies_to_class": family["applies_to_class"],
            "thin_walled": bool(family.get("thin_walled", False)),
            "normal_map": K(family["normal_map_knob"], family["normal_map_default"]) if "normal_map_knob" in family else "",
            "normal_strength": K(family["normal_strength_knob"], float(family.get("normal_strength_default", 1.0)), float, units="multiplier") if "normal_strength_knob" in family else 1.0,
        }
        FAMILY_SPECS.append(resolved)
BUS_SEMANTIC_CLASS = K("BUS_SEMANTIC_CLASS", "spacecraft_bus")
MATERIAL_REFERENCE_WAVELENGTH_NM = K("MATERIAL_REFERENCE_WAVELENGTH_NM", 550.0, float, units="nm")
LIBRARY_SIZE_FLOOR = K("LIBRARY_SIZE_FLOOR", 5, int, units="materials")
TEAM_DATA_DIR = K("TEAM_DATA_DIR", TEAM_ROOT / "data", config.as_path)
CIE_CMF_URL = K("CIE_CMF_URL", "https://files.cie.co.at/CIE_xyz_1931_2deg.csv")
CIE_ILLUMINANT_URL = K("CIE_ILLUMINANT_URL", "https://files.cie.co.at/CIE_std_illum_D65.csv")

CONTRACT_UP_AXIS = K("CONTRACT_UP_AXIS", "Z", valid="X|Y|Z")
CONTRACT_METERS_PER_UNIT = K("CONTRACT_METERS_PER_UNIT", 1.0, float, units="m/unit")
CONTRACT_LABEL_ATTRIBUTE = K("CONTRACT_LABEL_ATTRIBUTE", "semantic:class")
LABEL_INSTANCE = K("LABEL_INSTANCE", "class")
GROUP2_LABEL_ATTRIBUTE = K("GROUP2_LABEL_ATTRIBUTE", "semanticClass")
COMPOSE_MIN_BOUND_FRACTION = K("COMPOSE_MIN_BOUND_FRACTION", 1.0, float, units="fraction")

FIGURE_BAND_NM_LOW = K("FIGURE_BAND_NM_LOW", 380.0, float, units="nm")
FIGURE_BAND_NM_HIGH = K("FIGURE_BAND_NM_HIGH", 780.0, float, units="nm")
FIGURE_DPI = K("FIGURE_DPI", 140, int, units="dpi")
TELEMETRY_INTERVAL_S = K("TELEMETRY_INTERVAL_S", 5.0, float, units="s")

CONFIG_HASH = K.freeze()
FLOOR_CHECKS = pd.DataFrame(acceptance.enforce_floors(K.values(), acceptance.load_floors(target=TARGET), run_mode=K.run_mode))
display(FLOOR_CHECKS if len(FLOOR_CHECKS) else pd.DataFrame([{"floors": 0, "note": "no knob in this stage maps to a ratified floor"}]))
display(pd.DataFrame(K.rows())[["knob", "value", "source", "units"]])
report.defined("CONFIG", stage=EXPERIMENT, run_mode=K.run_mode, knobs=len(K), config_hash=CONFIG_HASH[:16], floors_checked=len(FLOOR_CHECKS), frozen=K.frozen)

# %% [markdown]
# ### 2.1 Run Directory & Telemetry
#
# The run directory is named for its start stamp and mode, and every artifact below is written into it and registered. Compute sampling starts here so the closing usage plot covers the whole notebook rather than a fragment.

# %%
# open the run tree, apply the figure theme, and start sampling compute
RUN = run.Run.open(EXPERIMENT, RUNS_ROOT, CONFIG_HASH, run_mode=K.run_mode, subdirs=("textures", "usd", "interface"), resolved_config_yaml=K.to_yaml())
RUN.plan_sha256 = ATTEMPT["protocol_sha256"]
THEME = figures.use_project_theme()
TEL = telemetry.Sampler(interval_s=TELEMETRY_INTERVAL_S, device_uuid="").start()
TEL.set_phase("setup")
ACCEPT = acceptance.Sheet(EXPERIMENT)
CACHE = cache.Cache(CACHE_ROOT, enabled=CACHE_ENABLED, refresh=CACHE_REFRESH)
TRACKER = mlflow_run.Tracker.open(EXPERIMENT, tags={"stage": EXPERIMENT, "run_id": RUN.run_id, "run_mode": K.run_mode, "target": TARGET})
EXCLUDE_SOURCE_PATHS = [entry["path"] if isinstance(entry, dict) else str(entry) for entry in yaml.safe_load(SUBTREE_SPEC.read_text(encoding="utf-8")).get("exclude_source_paths", [])]
UPSTREAM_MODES = ("test", "full") if K.run_mode == "test" else ("full",)
report.defined("RUN", run_id=RUN.run_id, root=RUN.root, textures=RUN.dir("textures"), usd=RUN.dir("usd"), cache=CACHE_ROOT, cache_enabled=CACHE_ENABLED, excluded_source_paths=len(EXCLUDE_SOURCE_PATHS), theme_accent=THEME["accent"], mlflow=TRACKER.reason)

# %% [markdown]
# ### 2.2 Upstream Geometry Artifacts
#
# This stage consumes the geometry stage's products from its newest green run under this attempt's runs root: the segment and subtree overlays the binding re-check composes over, the aligned raw import, and the canonical camera rig. The rig and the aligned import are resolved and recorded for provenance even though the sections below are host-side and render nothing; the overlays are load-bearing for section 9. A missing upstream blocks the criteria that need it rather than crashing the audit and conversion work that does not.

# %%
# resolve the geometry stage's products and record the identity of what this stage builds on
TEL.set_phase("upstream_interface")
stage = report.start("UPSTREAM", stage_id="geometry_rebuild_v1", runs_root=RUNS_ROOT, require_green=True, modes=",".join(UPSTREAM_MODES))
GEOMETRY_PRODUCTS = {
    "segment_overlay": "usd/primary_mirror_segments.usda",
    "subtree_overlay": f"usd/{SUBTREE_OVERLAY_FILE}",
    "raw_aligned": "geometry/raw_aligned.usda",
    "camera_rig": "interface/camera_rig_v1.json",
}
OPTIONAL_GEOMETRY_PRODUCTS = {"reference_demuxed": "interface/reference_demuxed.usdc"}
GEOMETRY_BLOCKER = ""
UPSTREAM: dict[str, Path] = {}
upstream_rows = []
for role, relative in GEOMETRY_PRODUCTS.items():
    try:
        artifact = run.Run.latest(RUNS_ROOT, "geometry_rebuild_v1", relative, modes=UPSTREAM_MODES, require_green=True)
    except FileNotFoundError as exc:
        GEOMETRY_BLOCKER = str(exc)
        report.blocked("UPSTREAM", "geometry_rebuild_v1_absent", role=role, relative=relative)
        continue
    UPSTREAM[role] = artifact
    upstream_rows.append({"role": role, "artifact": artifact.name, "bytes": artifact.stat().st_size, "sha256": run.sha256_file(artifact)[:16]})
    stage.step(role=role, artifact=artifact.name, kib=artifact.stat().st_size / 1024)
for role, relative in OPTIONAL_GEOMETRY_PRODUCTS.items():
    try:
        UPSTREAM[role] = run.Run.latest(RUNS_ROOT, "geometry_rebuild_v1", relative, modes=UPSTREAM_MODES, require_green=True)
        stage.step(role=role, artifact=UPSTREAM[role].name, optional=True)
    except FileNotFoundError:
        pass
SEGMENT_OVERLAY = UPSTREAM.get("segment_overlay")
SUBTREE_OVERLAY = UPSTREAM.get("subtree_overlay")
# a converter-merged model rebuilds from the demuxed working reference the geometry stage published
REFERENCE_FOR_COMPOSE = UPSTREAM.get("reference_demuxed", REFERENCE_STAGE)
display(pd.DataFrame(upstream_rows) if upstream_rows else pd.DataFrame([{"upstream": "geometry_rebuild_v1", "resolved": 0, "blocker": GEOMETRY_BLOCKER}]))
stage.done("MEASURED" if not GEOMETRY_BLOCKER else "BLOCKED", resolved=len(UPSTREAM), of=len(GEOMETRY_PRODUCTS), blocker=GEOMETRY_BLOCKER or "none")

# %% [markdown]
# ## 3. Measured Data Audit
#
# ### 3.1 Optical Constants
#
# The MDL material work below grounds gold, aluminium and doped silicon in measured refractive index and extinction coefficient rather than in an artist's guess. Confirm the tables cover the wavelengths a render integrates over, because a table that stops short of the visible band cannot ground a visible-light material.

# %%
# parse the refractiveindex.info tables and check coverage of the render band
TEL.set_phase("measured_data_audit")
stage = report.start("OPTICS", directory=OPTICAL_CONSTANTS_DIR, required=",".join(REQUIRED_COATING_ELEMENTS), band_nm=f"{SPECTRUM_BAND_NM[0]:.0f}-{SPECTRUM_BAND_NM[1]:.0f}")
optics_rows = []
NK = {}
for index, path in enumerate(sorted(OPTICAL_CONSTANTS_DIR.glob("*.yml")), start=1):
    table = spectral.read_nk(path, formula_samples=FORMULA_TABULATION_SAMPLES)
    element = path.stem.split("_")[0]
    NK[path.stem] = table
    low_um, high_um = SPECTRUM_BAND_NM[0] / 1000, SPECTRUM_BAND_NM[1] / 1000
    optics_rows.append({
        "source": path.stem,
        "element": element,
        "samples": len(table),
        "min_um": table["wavelength_um"].min(),
        "max_um": table["wavelength_um"].max(),
        "covers_render_band": bool(table["wavelength_um"].min() <= low_um and table["wavelength_um"].max() >= high_um),
        "n_at_reference": float(np.interp(MATERIAL_REFERENCE_WAVELENGTH_NM / 1000, table["wavelength_um"], table["n"])),
        "k_at_reference": float(np.interp(MATERIAL_REFERENCE_WAVELENGTH_NM / 1000, table["wavelength_um"], table["k"])),
    })
    stage.step(table=index, name=path.stem, samples=len(table), span_um=f"{table['wavelength_um'].min():.3f}-{table['wavelength_um'].max():.3f}")

OPTICS = pd.DataFrame(optics_rows)
display(OPTICS)

# An element is grounded when at least one of its tables spans the render band; a shorter second table for
# the same element is a recorded gap rather than a blocker, so the verdict is per element and the gap is named.
GROUNDED_ELEMENTS = set(OPTICS.loc[OPTICS["covers_render_band"], "element"])
UNGROUNDED_ELEMENTS = sorted(set(REQUIRED_COATING_ELEMENTS) - GROUNDED_ELEMENTS)
BAND_GAPS = OPTICS.loc[~OPTICS["covers_render_band"], "source"].tolist()
OPTICS_COMPLETE = not UNGROUNDED_ELEMENTS
for gap in BAND_GAPS:
    gap_row = OPTICS.loc[OPTICS["source"] == gap].iloc[0]
    stage.note("table does not span the render band", source=gap, element=gap_row["element"], span_um=f"{gap_row['min_um']:.4f}-{gap_row['max_um']:.4f}", grounded_by_another_table=gap_row["element"] in GROUNDED_ELEMENTS)
stage.done("MEASURED", tables=len(OPTICS), elements_required=",".join(REQUIRED_COATING_ELEMENTS), elements_grounded=",".join(sorted(GROUNDED_ELEMENTS)), ungrounded=",".join(UNGROUNDED_ELEMENTS) or "none", tables_short_of_band=len(BAND_GAPS), sufficient=OPTICS_COMPLETE)

# %% [markdown]
# ### 3.2 Optical Constants Plotted
#
# Gold's reflectance rising sharply through the yellow is the reason the primary mirror looks the way it does, and it is the physical fact the gold material below has to reproduce. Plot n and k for every table, and the normal-incidence reflectance derived from them.

# %%
# plot n, k and the derived normal-incidence reflectance across the render band
stage = report.start("OPTICS FIGURE", tables=len(NK))
fig, axes = plt.subplots(1, 3, figsize=(15, 4.4))
band_um = (SPECTRUM_BAND_NM[0] / 1000, SPECTRUM_BAND_NM[1] / 1000)
for index, (name, table) in enumerate(NK.items(), start=1):
    inside = table[(table["wavelength_um"] >= band_um[0] * 0.5) & (table["wavelength_um"] <= band_um[1] * 2.0)]
    axes[0].plot(inside["wavelength_um"] * 1000, inside["n"], label=name)
    axes[1].plot(inside["wavelength_um"] * 1000, inside["k"], label=name)
    axes[2].plot(inside["wavelength_um"] * 1000, spectral.reflectance_curve(table, inside["wavelength_um"].to_numpy() * 1000), label=name)
    stage.step(curve=index, of=len(NK), source=name, points_in_band=len(inside), reflectance_at_reference=spectral.reflectance_at(table, MATERIAL_REFERENCE_WAVELENGTH_NM))
for axis, title, ylabel in zip(axes, ("Refractive index n", "Extinction coefficient k", "Normal-incidence reflectance"), ("n", "k", "R"), strict=True):
    axis.set_xlabel("wavelength (nm)")
    axis.set_ylabel(ylabel)
    axis.set_title(title)
    axis.axvspan(SPECTRUM_BAND_NM[0], SPECTRUM_BAND_NM[1], alpha=0.12, color=figures.ACCENT)
axes[2].legend(fontsize=7)
fig.suptitle("Measured optical constants grounding the MDL materials, render band shaded")
figures.publish(
    fig,
    RUN.dir("figures") / "optical_constants.png",
    subject="measured n, k and derived normal-incidence reflectance for every coating the sunshield and mirror need",
    sidecar={"run_id": RUN.run_id, "tables": list(NK), "band_nm": list(SPECTRUM_BAND_NM), "reflectance_at_reference": {name: spectral.reflectance_at(t, MATERIAL_REFERENCE_WAVELENGTH_NM) for name, t in NK.items()}, "reference_nm": MATERIAL_REFERENCE_WAVELENGTH_NM},
    dpi=FIGURE_DPI,
)
stage.done("MEASURED", curves=len(NK) * 3, band_nm=f"{SPECTRUM_BAND_NM[0]:.0f}-{SPECTRUM_BAND_NM[1]:.0f}")

# %% [markdown]
# ### 3.3 Solar Spectrum
#
# The calibrated sun elsewhere in the pipeline takes its intensity from this spectrum rather than from a number that looked right, so this audit proves the spectrum is readable and physically plausible. Read it, integrate it, and check the integral against the published solar constant. The spectrum starts above zero wavelength, so the integral is expected to fall below the constant by a documented margin; that gap being the expected size is the check.

# %%
# read the spectrum and check its integral against the published solar constant
stage = report.start("SPECTRUM", path=SOLAR_SPECTRUM_CSV, size_mib=SOLAR_SPECTRUM_CSV.stat().st_size / 2**20, sample_rows=SPECTRUM_SAMPLE_ROWS or "all")
skip = None
if SPECTRUM_SAMPLE_ROWS > 0:
    total_rows = sum(1 for _ in SOLAR_SPECTRUM_CSV.open(encoding="utf-8")) - 1
    every = max(1, total_rows // SPECTRUM_SAMPLE_ROWS)
    skip = lambda i: i > 0 and i % every != 0  # noqa: E731 - a row selector for pandas, not a named behaviour
SPECTRUM = pd.read_csv(SOLAR_SPECTRUM_CSV, skiprows=skip)
SPECTRUM.columns = ["wavelength_nm", "irradiance_w_m2_nm", "uncertainty_w_m2_nm"]
stage.step(rows=len(SPECTRUM), min_nm=SPECTRUM["wavelength_nm"].min(), max_nm=SPECTRUM["wavelength_nm"].max())

TOTAL_IRRADIANCE = float(np.trapezoid(SPECTRUM["irradiance_w_m2_nm"], SPECTRUM["wavelength_nm"]))
in_band = SPECTRUM[(SPECTRUM["wavelength_nm"] >= SPECTRUM_BAND_NM[0]) & (SPECTRUM["wavelength_nm"] <= SPECTRUM_BAND_NM[1])]
BAND_IRRADIANCE = float(np.trapezoid(in_band["irradiance_w_m2_nm"], in_band["wavelength_nm"]))
SHORTFALL = (SOLAR_CONSTANT_REFERENCE_W_M2 - TOTAL_IRRADIANCE) / SOLAR_CONSTANT_REFERENCE_W_M2
SPECTRUM_USABLE = bool(abs(SHORTFALL) <= SOLAR_CONSTANT_TOLERANCE)
display(pd.DataFrame([{
    "rows": len(SPECTRUM),
    "span_nm": f"{SPECTRUM['wavelength_nm'].min():.0f}-{SPECTRUM['wavelength_nm'].max():.0f}",
    "integrated_w_m2": round(TOTAL_IRRADIANCE, 2),
    "published_constant_w_m2": SOLAR_CONSTANT_REFERENCE_W_M2,
    "shortfall_fraction": round(SHORTFALL, 4),
    "tolerance": SOLAR_CONSTANT_TOLERANCE,
    "within_tolerance": SPECTRUM_USABLE,
    "render_band_w_m2": round(BAND_IRRADIANCE, 2),
}]).T.rename(columns={0: "value"}))
stage.done("MEASURED", integrated_w_m2=TOTAL_IRRADIANCE, published=SOLAR_CONSTANT_REFERENCE_W_M2, shortfall=SHORTFALL, usable=SPECTRUM_USABLE, band_w_m2=BAND_IRRADIANCE)

# %% [markdown]
# ### 3.4 Spectrum Plotted
#
# The spectrum against the render band, and the cumulative integral, which is what tells the lighting work how much of the sun's power the visible band actually carries.

# %%
# plot the spectrum, the render band and the cumulative integral
stage = report.start("SPECTRUM FIGURE", rows=len(SPECTRUM))
fig, axes = plt.subplots(1, 2, figsize=(13, 4.6))

# The full spectrum is millions of rows; drawing every one costs time and shows nothing extra, so it is binned.
bins = np.linspace(SPECTRUM["wavelength_nm"].min(), SPECTRUM["wavelength_nm"].max(), 2000)
binned = SPECTRUM.groupby(np.digitize(SPECTRUM["wavelength_nm"], bins))["irradiance_w_m2_nm"].mean()
centres = bins[np.clip(binned.index.values - 1, 0, len(bins) - 1)]
axes[0].plot(centres, binned.values, linewidth=0.8)
axes[0].axvspan(SPECTRUM_BAND_NM[0], SPECTRUM_BAND_NM[1], alpha=0.15, color=figures.ACCENT, label="render band")
axes[0].set_xlabel("wavelength (nm)")
axes[0].set_ylabel("irradiance (W/m^2/nm)")
axes[0].set_title("TSIS-1 hybrid solar reference spectrum")
axes[0].set_xscale("log")
axes[0].legend()

cumulative = np.cumsum(SPECTRUM["irradiance_w_m2_nm"].values * np.gradient(SPECTRUM["wavelength_nm"].values))
axes[1].plot(SPECTRUM["wavelength_nm"], cumulative, linewidth=1.0)
axes[1].axhline(SOLAR_CONSTANT_REFERENCE_W_M2, linestyle="--", color="#e5c07b", label=f"published constant {SOLAR_CONSTANT_REFERENCE_W_M2:.0f} W/m^2 (reference)")
axes[1].axvspan(SPECTRUM_BAND_NM[0], SPECTRUM_BAND_NM[1], alpha=0.15, color=figures.ACCENT)
axes[1].set_xlabel("wavelength (nm)")
axes[1].set_ylabel("cumulative irradiance (W/m^2)")
axes[1].set_title(f"Cumulative to {TOTAL_IRRADIANCE:,.0f} W/m^2, {SHORTFALL:.1%} below the constant")
axes[1].legend(fontsize=8)
figures.publish(
    fig,
    RUN.dir("figures") / "solar_spectrum.png",
    subject="the measured solar spectrum and its cumulative integral against the published solar constant",
    sidecar={"run_id": RUN.run_id, "rows": len(SPECTRUM), "integrated_w_m2": TOTAL_IRRADIANCE, "band_w_m2": BAND_IRRADIANCE, "shortfall_fraction": SHORTFALL, "published_reference_w_m2": SOLAR_CONSTANT_REFERENCE_W_M2},
    dpi=FIGURE_DPI,
)
stage.done("MEASURED", binned_points=len(binned), integrated_w_m2=TOTAL_IRRADIANCE, band_fraction=BAND_IRRADIANCE / TOTAL_IRRADIANCE)

# %% [markdown]
# ### 3.5 Star Maps
#
# The environment stage's dome light comes from an all-sky map. Read each map's header for resolution and channel layout, and sample its luminance statistics, because a dome light's contribution depends on the values in the map rather than on its pixel count.

# %%
# read the star map headers and sample luminance without loading the whole map into memory
stage = report.start("STARMAPS", directory=STARMAP_DIR, maps=len(list(STARMAP_DIR.glob("*.exr"))), sample_rows=STARMAP_SAMPLE_ROWS)
starmap_rows = []
for index, path in enumerate(sorted(STARMAP_DIR.glob("*.exr")), start=1):
    handle = oiio.ImageInput.open(str(path))
    if handle is None:
        raise RuntimeError(f"star map did not open: {path}")
    info = handle.spec()
    # Read one horizontal band rather than the whole map: the statistic wanted is the value scale, not the sky.
    band_height = min(info.height, STARMAP_SAMPLE_ROWS)
    top = max(0, info.height // 2 - band_height // 2)
    strip = handle.read_scanlines(top, top + band_height, 0, 0, min(3, info.nchannels), oiio.FLOAT)
    handle.close()
    values = np.asarray(strip, dtype=np.float32).reshape(band_height, info.width, -1)
    luminance = values.mean(axis=2)
    starmap_rows.append({
        "map": path.stem,
        "width": info.width,
        "height": info.height,
        "channels": info.nchannels,
        "gib": path.stat().st_size / 2**30,
        "sampled_rows": band_height,
        "mean_luminance": float(luminance.mean()),
        "p99_luminance": float(np.percentile(luminance, 99)),
        "max_luminance": float(luminance.max()),
    })
    stage.step(map=index, name=path.stem, px=f"{info.width}x{info.height}", mean=float(luminance.mean()))

STARMAPS = pd.DataFrame(starmap_rows)
display(STARMAPS)
STARMAPS_USABLE = bool(len(STARMAPS) > 0 and (STARMAPS["max_luminance"] > 0).all())
stage.done("MEASURED", maps=len(STARMAPS), total_gib=STARMAPS["gib"].sum(), largest=STARMAPS.loc[STARMAPS["gib"].idxmax(), "map"], usable=STARMAPS_USABLE)

# %% [markdown]
# ## 4. Texture Inventory & Conversion
#
# ### 4.1 The Recovered Shading Network
#
# The composed reference stage carries constant-colour materials and no texture chains, so the assignment of map to material to mesh is not in the stage. It was recovered from the Maya authoring scene and is the sole authority for which map belongs to which component. Read that record and summarise it before classifying anything.

# %%
# read the recovered material-to-texture-to-mesh assignment
TEL.set_phase("texture_inventory_and_conversion")
stage = report.start("SHADING NETWORK", path=SHADING_NETWORK_JSON, size_kib=SHADING_NETWORK_JSON.stat().st_size / 1024)
NETWORK = json.loads(SHADING_NETWORK_JSON.read_text(encoding="utf-8"))
RECORDS = NETWORK["records"]
assignment_rows = []
for record in RECORDS:
    for texture in record["textures"]:
        assignment_rows.append({
            "material": record["usd_material_name"],
            "shader_type": record["shader_type"],
            "role": texture["role"],
            "image": texture["image"],
            "meshes": record.get("mesh_count", len(record.get("meshes", []))),
        })
ASSIGNMENTS = pd.DataFrame(assignment_rows, columns=["material", "shader_type", "role", "image", "meshes"])
# a model authored with constant-colour materials ships no maps; the empty census is a measurement, not a failure
if len(ASSIGNMENTS):
    ROLE_COUNTS = ASSIGNMENTS.groupby("role").agg(assignments=("image", "count"), distinct_maps=("image", "nunique"), meshes=("meshes", "sum")).sort_values("assignments", ascending=False)
    display(ROLE_COUNTS)
else:
    ROLE_COUNTS = pd.DataFrame(columns=["assignments", "distinct_maps", "meshes"])
    print(f"the shading network names no textures across {len(RECORDS)} materials; the model's appearance is constant-colour parameters")
stage.step(materials=len(RECORDS), assignments=len(ASSIGNMENTS), distinct_maps=int(ASSIGNMENTS["image"].nunique()), roles=len(ROLE_COUNTS))
stage.done("MEASURED", materials=len(RECORDS), meshes_covered=sum(r.get("mesh_count", len(r.get("meshes", []))) for r in RECORDS), distinct_maps=int(ASSIGNMENTS["image"].nunique()), roles=len(ROLE_COUNTS))

# %% [markdown]
# ### 4.2 Map Classification
#
# Classify every shipped map by what the evidence says about it, using the role sets as parameters rather than a handpicked list. A map bound in a role RTX path tracing consumes is carried into the material library; a map bound only as a reflection environment is a pre-path-tracing technique the renderer replaces, so it is recorded and deliberately left unbound; a map named but absent is unresolved and is a blocker. The asset resolver's dependency closure of the reference stage separates a map the stage still references from one only the network names.

# %%
# classify each shipped map from the recovered roles, the stage's resolved assets and its presence on disk
stage = report.start("CLASSIFY", shipped=len(list(SOURCE_IMAGES_DIR.glob("*"))), pathtraced_roles=len(TEXTURE_PATHTRACED_ROLES), legacy_roles=len(TEXTURE_LEGACY_ROLES), resolver="UsdUtils.ComputeAllDependencies")
DEPENDENCIES = contract_rules.resolve_dependencies(REFERENCE_STAGE)
stage.step(layers=len(DEPENDENCIES["layers"]), assets=len(DEPENDENCIES["assets"]), unresolved=len(DEPENDENCIES["unresolved"]))
# the shipped containers are the ones the texture glob names, so a target whose model embeds JPEG or PNG maps is read the same way as the Maya iff sources
SHIPPED_SUFFIXES = {Path(pattern.strip()).suffix.lower() for pattern in TEXTURE_GLOB.split(",") if pattern.strip()}
shipped = {path.name: path for path in sorted(SOURCE_IMAGES_DIR.glob("*")) if path.suffix.lower() in SHIPPED_SUFFIXES}
named = set(ASSIGNMENTS["image"])
stage_assets = {Path(asset).name for asset in DEPENDENCIES["assets"]}

def classify(image_name: str) -> str:
    """Return the class a map falls into, from its recovered roles and whether it exists on disk."""
    if image_name not in shipped:
        return "unresolved"
    roles = set(ASSIGNMENTS.loc[ASSIGNMENTS["image"] == image_name, "role"])
    if image_name in stage_assets:
        return "stage_referenced"
    if source_shading.is_reflection_image(image_name, TEXTURE_REFLECTION_IMAGE_PATTERN):
        return "legacy_unused"
    if roles & set(TEXTURE_PATHTRACED_ROLES):
        return "authored_bound"
    if roles and roles <= set(TEXTURE_LEGACY_ROLES):
        return "legacy_unused"
    return "shipped_unassigned"

inventory_rows = []
for index, name in enumerate(sorted(named | set(shipped)), start=1):
    path = shipped.get(name)
    roles = sorted(set(ASSIGNMENTS.loc[ASSIGNMENTS["image"] == name, "role"]))
    width = height = channels = 0
    if path is not None:
        image_handle = oiio.ImageInput.open(str(path))
        if image_handle is not None:
            info = image_handle.spec()
            width, height, channels = info.width, info.height, info.nchannels
            image_handle.close()
    inventory_rows.append({
        "image": name,
        "classification": classify(name),
        "roles": ",".join(roles),
        "materials": int((ASSIGNMENTS["image"] == name).sum()),
        "meshes": int(ASSIGNMENTS.loc[ASSIGNMENTS["image"] == name, "meshes"].sum()),
        "width": width,
        "height": height,
        "channels": channels,
        "container": path.suffix.lstrip(".") if path else "absent",
        "bytes": path.stat().st_size if path else 0,
        "sha256": run.sha256_file(path)[:16] if path else "",
    })
    stage.step(map=index, of=len(named | set(shipped)), name=name)

INVENTORY_COLUMNS = ["image", "classification", "roles", "materials", "meshes", "width", "height", "channels", "container"]
INVENTORY = pd.DataFrame(inventory_rows, columns=INVENTORY_COLUMNS).sort_values(["classification", "image"]) if inventory_rows else pd.DataFrame(columns=INVENTORY_COLUMNS)
CLASS_COUNTS = INVENTORY["classification"].value_counts()
display(INVENTORY[["image", "classification", "roles", "materials", "meshes", "width", "height", "channels", "container"]])
INVENTORY_CSV = RUN.write_text(RUN.dir("textures") / "texture_inventory.csv", INVENTORY.to_csv(index=False), role="inventory")
UNRESOLVED_MAPS = int((INVENTORY["classification"] == "unresolved").sum())
stage.done("MEASURED", maps=len(INVENTORY), unresolved=UNRESOLVED_MAPS, classes=len(CLASS_COUNTS), inventory=INVENTORY_CSV.name)

# %% [markdown]
# ### 4.3 Inventory Views
#
# Two views of the same inventory: what each class contains, and how the maps are distributed by resolution, since resolution is what the native-resolution conversion bar is about.

# %%
# chart the classification and the resolution distribution the conversion bar is judged on
stage = report.start("INVENTORY FIGURE", maps=len(INVENTORY), classes=len(CLASS_COUNTS))
fig, axes = plt.subplots(1, 3, figsize=(15, 4.4))
axes[0].bar(CLASS_COUNTS.index, CLASS_COUNTS.values)
axes[0].set_ylabel("maps")
axes[0].set_title("Maps by classification")
axes[0].tick_params(axis="x", rotation=30)

present = INVENTORY[INVENTORY["width"] > 0]
resolutions = (present["width"].astype(str) + "x" + present["height"].astype(str)).value_counts()
axes[1].bar(resolutions.index, resolutions.values)
axes[1].set_ylabel("maps")
axes[1].set_title("Maps by native resolution")
axes[1].tick_params(axis="x", rotation=20)

by_role = ROLE_COUNTS["meshes"].sort_values()
axes[2].barh(by_role.index, by_role.values)
axes[2].set_xlabel("meshes reached")
axes[2].set_title("Mesh reach by shading role")
fig.suptitle(f"Texture inventory, {len(INVENTORY)} maps, {UNRESOLVED_MAPS} unresolved")
figures.publish(
    fig,
    RUN.dir("figures") / "texture_inventory.png",
    subject="classification, native resolution and mesh reach of every shipped source texture map",
    sidecar={"run_id": RUN.run_id, "classes": CLASS_COUNTS.to_dict(), "resolutions": resolutions.to_dict(), "role_meshes": by_role.to_dict()},
    dpi=FIGURE_DPI,
)
stage.done("MEASURED", classes=len(CLASS_COUNTS), resolutions=len(resolutions), largest=resolutions.index[0] if len(resolutions) else "none")

# %% [markdown]
# ### 4.4 First Conversion Pass
#
# Convert the shipped maps into containers a USD material can bind, at native resolution. The conversion runs through the graduated script in `src/programs`, called in-process here so the notebook shows the parameters going in and the manifest coming out. Native resolution is the bar: the destination spec is read back off disk and compared to the source.

# %%
# convert every discovered map at native resolution through the graduated script
stage = report.start("CONVERT", src=SOURCE_IMAGES_DIR, dst=RUN.dir("textures"), glob=TEXTURE_GLOB, ldr=TEXTURE_LDR_FORMAT, hdr=TEXTURE_HDR_FORMAT, limit=TEXTURE_LIMIT or "all")
sources = convert_textures.discover(SOURCE_IMAGES_DIR, TEXTURE_GLOB.split(","), TEXTURE_LIMIT)
conversion_rows = []
for index, source in enumerate(sources, start=1):
    row = convert_textures.convert_one(source, RUN.dir("textures"), ldr_format=TEXTURE_LDR_FORMAT, hdr_format=TEXTURE_HDR_FORMAT)
    conversion_rows.append(row.__dict__)
    stage.step(map=index, of=len(sources), src=row.src, dst=row.dst, px=f"{row.width}x{row.height}", native=row.native_resolution_preserved)

CONVERSION_COLUMNS = ["src", "dst", "src_format", "width", "height", "channels", "native_resolution_preserved", "channels_preserved", "src_bytes", "dst_bytes"]
CONVERSION = pd.DataFrame(conversion_rows) if conversion_rows else pd.DataFrame(columns=CONVERSION_COLUMNS)
NATIVE_OK = int(CONVERSION["native_resolution_preserved"].sum())
CHANNELS_OK = int(CONVERSION["channels_preserved"].sum())
# an empty census converts vacuously clean; the floor binds wherever maps exist
CONVERSION_FIDELITY = NATIVE_OK / len(CONVERSION) if len(CONVERSION) else 1.0
display(CONVERSION[["src", "dst", "width", "height", "channels", "native_resolution_preserved", "src_bytes", "dst_bytes"]])
CONVERSION_CSV = RUN.write_text(RUN.dir("textures") / "conversion_manifest.csv", CONVERSION.to_csv(index=False), role="manifest")
stage.done("MEASURED", converted=len(CONVERSION), native_ok=f"{NATIVE_OK}/{len(CONVERSION)}", channels_ok=f"{CHANNELS_OK}/{len(CONVERSION)}", fidelity=CONVERSION_FIDELITY, written_mib=CONVERSION["dst_bytes"].sum() / 2**20, manifest=CONVERSION_CSV.name)

# %% [markdown]
# ### 4.5 Conversion Evidence
#
# The bar is that no pixel data was lost, so show the pixels. The gallery is the converted maps themselves, and the size comparison shows what the container change cost, which is the number that matters for the scene's on-disk budget.

# %%
# show the converted maps and what the container change cost
stage = report.start("CONVERSION FIGURE", maps=len(CONVERSION))
if not len(CONVERSION):
    fig, ax = plt.subplots(figsize=(9, 3))
    ax.text(0.5, 0.5, "no texture maps shipped; the model's appearance is constant-colour parameters", ha="center", va="center", transform=ax.transAxes, color="#e5c07b")
    ax.set_axis_off()
    figures.publish(fig, RUN.dir("figures") / "converted_map_gallery.png", subject="placeholder recording that the source model ships no texture maps", sidecar={"run_id": RUN.run_id, "shown": 0, "converted": 0}, dpi=FIGURE_DPI)
    stage.done("SKIPPED", reason="no maps to convert")
else:
    gallery = CONVERSION.head(min(len(CONVERSION), 8))
    columns = 4
    rows = -(-len(gallery) // columns)
    fig, axes = plt.subplots(rows, columns, figsize=(3.2 * columns, 3.2 * rows))
    flat = np.atleast_1d(axes).ravel()
    for panel, (axis, (_, gallery_row)) in enumerate(zip(flat, gallery.iterrows(), strict=False), start=1):
        buffer = oiio.ImageBuf(str(RUN.dir("textures") / gallery_row["dst"]))
        pixels = buffer.get_pixels(oiio.FLOAT)
        axis.imshow(np.clip(pixels[..., :3] if pixels.ndim == 3 and pixels.shape[2] >= 3 else pixels.squeeze(), 0, 1))
        axis.set_title(f"{gallery_row['src'][:22]}\n{gallery_row['width']}x{gallery_row['height']}", fontsize=8)
        axis.axis("off")
        stage.step(panel=panel, of=len(gallery), map=gallery_row["dst"], px=f"{gallery_row['width']}x{gallery_row['height']}")
    for axis in flat[len(gallery):]:
        axis.axis("off")
    fig.suptitle(f"Converted maps at native resolution, {NATIVE_OK}/{len(CONVERSION)} verified")
    figures.publish(
        fig,
        RUN.dir("figures") / "converted_map_gallery.png",
        subject="the converted texture maps as pixels, evidence the conversion preserved image content",
        sidecar={"run_id": RUN.run_id, "shown": len(gallery), "converted": len(CONVERSION), "native_ok": NATIVE_OK},
        dpi=FIGURE_DPI,
    )

    fig, ax = plt.subplots(figsize=(10, 4.4))
    order = CONVERSION.sort_values("src_bytes")
    positions = np.arange(len(order))
    ax.barh(positions - 0.2, order["src_bytes"] / 2**20, height=0.4, label=f"source ({order['src_format'].iloc[0]})")
    ax.barh(positions + 0.2, order["dst_bytes"] / 2**20, height=0.4, label="converted")
    ax.set_yticks(positions)
    ax.set_yticklabels([name[:30] for name in order["src"]], fontsize=8)
    ax.set_xlabel("size (MiB)")
    ax.set_title("Container change cost per map, source against converted")
    ax.legend()
    figures.publish(
        fig,
        RUN.dir("figures") / "conversion_size_delta.png",
        subject="on-disk size of each map before and after conversion, the scene's texture budget",
        sidecar={"run_id": RUN.run_id, "src_mib": CONVERSION["src_bytes"].sum() / 2**20, "dst_mib": CONVERSION["dst_bytes"].sum() / 2**20},
        dpi=FIGURE_DPI,
    )
    stage.done("MEASURED", shown=len(gallery), src_mib=CONVERSION["src_bytes"].sum() / 2**20, dst_mib=CONVERSION["dst_bytes"].sum() / 2**20)

# %% [markdown]
# ## 5. Byte-Identity Drill
#
# ### 5.1 Regeneration Drill
#
# The reproducibility bar is that the conversion reproduces from the script alone. Run it independently the configured number of times into separate directories and compare every output digest. Identical digests across independent runs is the only evidence that satisfies the bar; a matching file count would not.

# %%
# convert independently several times and compare every output digest
TEL.set_phase("byte_identity_drill")
stage = report.start("REGENERATION", runs=REGENERATION_RUNS, src=SOURCE_IMAGES_DIR, glob=TEXTURE_GLOB)
# The drill always covers the full set so the published maps never shrink with run mode; the library binds by name.
drill_sources = convert_textures.discover(SOURCE_IMAGES_DIR, TEXTURE_GLOB.split(","), 0)
digests: list[dict[str, str]] = []
for attempt_number in range(1, REGENERATION_RUNS + 1):
    destination = RUN.dir("textures") / f"run_{attempt_number:02d}"
    destination.mkdir(parents=True, exist_ok=True)
    produced = {}
    for source in drill_sources:
        row = convert_textures.convert_one(source, destination, ldr_format=TEXTURE_LDR_FORMAT, hdr_format=TEXTURE_HDR_FORMAT)
        produced[row.dst] = row.dst_sha256
    digests.append(produced)
    stage.step(attempt=attempt_number, of=REGENERATION_RUNS, maps=len(produced), destination=destination.name)

reference = digests[0]
comparison_rows = []
for name, digest in reference.items():
    matches = [d.get(name) == digest for d in digests[1:]]
    comparison_rows.append({"map": name, "sha256": digest[:16], "identical_across_runs": all(matches)})
REGENERATION = pd.DataFrame(comparison_rows, columns=["map", "sha256", "identical_across_runs"])
display(REGENERATION)
REGENERATION_IDENTICAL = int(REGENERATION["identical_across_runs"].sum())
# a model with no maps regenerates trivially: zero of zero identical is a clean drill over an empty census
REGENERATION_CLEAN = len(REGENERATION) == REGENERATION_IDENTICAL
stage.done("MEASURED", maps=len(REGENERATION), identical=f"{REGENERATION_IDENTICAL}/{len(REGENERATION)}", clean=REGENERATION_CLEAN, runs_compared=REGENERATION_RUNS)

# %% [markdown]
# ### 5.2 Regeneration Evidence
#
# Show the drill as a figure so the claim is legible: every map reproduced identically across independent runs, or it did not.

# %%
# chart the regeneration verdict per map
stage = report.start("REGENERATION FIGURE", maps=len(REGENERATION))
fig, ax = plt.subplots(figsize=(10, max(3.2, 0.34 * len(REGENERATION))))
if not len(REGENERATION):
    ax.text(0.5, 0.5, "no maps to drill; the source model ships no textures", ha="center", va="center", transform=ax.transAxes, color="#e5c07b")
    ax.set_axis_off()
ax.barh(REGENERATION["map"], [1] * len(REGENERATION), color=[figures.ACCENT if ok else "#ff6b6b" for ok in REGENERATION["identical_across_runs"]])
ax.set_xticks([])
ax.set_xlabel("green identical across every run, red divergent")
ax.set_title(f"Conversion regeneration drill, {REGENERATION_IDENTICAL}/{len(REGENERATION)} byte-identical across {REGENERATION_RUNS} independent runs")
figures.publish(
    fig,
    RUN.dir("figures") / "regeneration_drill.png",
    subject="per-map byte identity of the conversion across independent runs, the reproducibility bar",
    sidecar={"run_id": RUN.run_id, "runs": REGENERATION_RUNS, "maps": len(REGENERATION), "identical": REGENERATION_IDENTICAL, "digests": dict(reference)},
    dpi=FIGURE_DPI,
)
CONVERTED_DIR = RUN.dir("textures") / "run_01"
stage.done("MEASURED", identical=REGENERATION_IDENTICAL, of=len(REGENERATION), converted_dir=CONVERTED_DIR.name)

# %% [markdown]
# ### 5.3 Publishing The Converted Maps
#
# The material library references its maps by a path relative to the layer, so the maps have to live at a stable published location rather than inside this run. Publish the reference conversion to the interface texture directory, verify every deployed byte against the drill digests, and only then author the library against it.

# %%
# publish the reference conversion to both interface texture directories and verify every file against the drill digests;
# the run interface copy is what a downstream layer's relative ./textures reference resolves against under Run.latest
stage = report.start("PUBLISH TEXTURES", destination=TEXTURES_INTERFACE_DIR, run_interface=RUN.dir("interface") / "textures", maps=len(reference))
RUN_TEXTURES_DIR = RUN.dir("interface") / "textures"
published_maps = []
for root in (TEXTURES_INTERFACE_DIR, RUN_TEXTURES_DIR):
    root.mkdir(parents=True, exist_ok=True)
for index, name in enumerate(sorted(reference), start=1):
    source = CONVERTED_DIR / name
    for root in (TEXTURES_INTERFACE_DIR, RUN_TEXTURES_DIR):
        destination = root / name
        temporary = destination.with_suffix(destination.suffix + ".tmp")
        shutil.copy2(source, temporary)
        temporary.replace(destination)
        deployed_sha = run.sha256_file(destination)
        if deployed_sha != reference[name]:
            raise OSError(f"deployed map differs from the drill digest: {destination} expected={reference[name][:16]} measured={deployed_sha[:16]}")
    published_maps.append({"map": name, "bytes": destination.stat().st_size, "sha256": deployed_sha})
    stage.step(map=index, of=len(reference), name=name, kib=destination.stat().st_size / 1024)
PUBLISHED_TEXTURES = pd.DataFrame(published_maps, columns=["map", "bytes", "sha256"])
TEXTURES_MANIFEST = RUN.write_text(TEXTURES_INTERFACE_DIR / "textures_manifest.csv", PUBLISHED_TEXTURES.assign(published_by_run=RUN.run_id, source_dir=str(SOURCE_IMAGES_DIR)).to_csv(index=False), role="manifest")
RUN.write_text(RUN_TEXTURES_DIR / "textures_manifest.csv", PUBLISHED_TEXTURES.assign(published_by_run=RUN.run_id, source_dir=str(SOURCE_IMAGES_DIR)).to_csv(index=False), role="manifest", register=False)
display(PUBLISHED_TEXTURES.assign(sha256=PUBLISHED_TEXTURES["sha256"].str[:16]) if len(PUBLISHED_TEXTURES) else PUBLISHED_TEXTURES)
stage.done("MEASURED", published=len(PUBLISHED_TEXTURES), mib=float(PUBLISHED_TEXTURES["bytes"].sum() / 2**20), destinations=2, manifest=TEXTURES_MANIFEST.name)

# %% [markdown]
# ## 6. Textured Material Library
#
# ### 6.1 Binding The Converted Maps
#
# The delivered stage carries constant-colour materials and no texture chains. Author a material library that binds the published maps through `UsdShade`, using the recovered role assignment as the authority for which map reaches which input, with every map path relative to the layer so the library composes from the interface and from a release package alike. Every material keeps the source material's name, which is what lets the composition step rebind each rebuilt mesh to its textured material by name. Reflection-environment maps are deliberately not bound: under RTX path tracing the renderer computes what that map used to fake, so binding it would double-count the effect, and a reflection capture the source network also wires into a bump chain is refused for the same reason. The bump maps are grayscale height fields, so each is converted by its gradient into a tangent-space normal map before it reaches the normal input; decoding a height map as a normal map tilts every pixel toward one side and was the source of the smudged mirror faces. Each material's constants come from its recovered shader through the cited defaults file, so an attribute the source file omits reads the authoring tool's documented default and a shader type with no conversion is recorded unresolved rather than painted grey.

# %%
# author a UsdShade material per recovered shading group, binding only the roles path tracing consumes
TEL.set_phase("textured_material_library")
stage = report.start("TEXTURED LIBRARY", records=len(RECORDS), role_map=",".join(f"{k}->{v}" for k, v in MATERIAL_ROLE_TO_USDSHADE.items()), library_root=LIBRARY_ROOT, st_primvar=TEXTURE_ST_PRIMVAR)
TEXTURED_LIBRARY_LAYER = RUN.dir("usd") / "material_library_v1.usda"
PUBLISHED_LIBRARY = INTERFACE_DIR / TEXTURED_LIBRARY_LAYER.name
# The stage handle is held in a name: a temporary would be freed mid-traversal and expire the range.
source_stage = Usd.Stage.Open(str(REFERENCE_STAGE))
SOURCE_MATERIAL_NAMES = {prim.GetName() for prim in source_stage.Traverse() if UsdShade.Material(prim)}

textured_stage = Usd.Stage.CreateNew(str(TEXTURED_LIBRARY_LAYER))
UsdGeom.SetStageUpAxis(textured_stage, CONTRACT_UP_AXIS)
UsdGeom.SetStageMetersPerUnit(textured_stage, CONTRACT_METERS_PER_UNIT)
library_world = UsdGeom.Xform.Define(textured_stage, "/World")
textured_stage.SetDefaultPrim(library_world.GetPrim())
UsdGeom.Scope.Define(textured_stage, str(Path(LIBRARY_ROOT).parent))
UsdGeom.Scope.Define(textured_stage, LIBRARY_ROOT)

def texture_reader(material_path: str, role: str, image: str, colour_space: str) -> UsdShade.Shader:
    """Author a UsdUVTexture reading a published map by a layer-relative path, with its st reader wired."""
    reader = UsdShade.Shader.Define(textured_stage, f"{material_path}/{role}_{Path(image).stem}")
    reader.CreateIdAttr("UsdUVTexture")
    reader.CreateInput("file", Sdf.ValueTypeNames.Asset).Set(Sdf.AssetPath(f"./{TEXTURES_INTERFACE_DIR.name}/{Path(image).stem}.{TEXTURE_LDR_FORMAT if not image.endswith('.hdr') else TEXTURE_HDR_FORMAT}"))
    reader.CreateInput("sourceColorSpace", Sdf.ValueTypeNames.Token).Set(colour_space)
    reader.CreateInput("wrapS", Sdf.ValueTypeNames.Token).Set("repeat")
    reader.CreateInput("wrapT", Sdf.ValueTypeNames.Token).Set("repeat")
    reader.CreateInput("st", Sdf.ValueTypeNames.Float2).ConnectToSource(st_reader.ConnectableAPI(), "result")
    reader.CreateOutput("rgb", Sdf.ValueTypeNames.Float3)
    reader.CreateOutput("r", Sdf.ValueTypeNames.Float)
    return reader

SHADING_DEFAULTS = source_shading.load_defaults(SOURCE_SHADING_DEFAULTS)
CONVERTED_NORMALS: dict[str, dict] = {}

def converted_normal(image: str) -> str:
    """Convert a published height map to a tangent-space normal map once per image and return the published name."""
    if image not in CONVERTED_NORMALS:
        height = TEXTURES_INTERFACE_DIR / f"{Path(image).stem}.{TEXTURE_LDR_FORMAT}"
        normal = TEXTURES_INTERFACE_DIR / f"{Path(image).stem}_normal.{TEXTURE_LDR_FORMAT}"
        CONVERTED_NORMALS[image] = source_shading.height_map_to_normal(height, normal, p99_tilt_deg=BUMP_NORMAL_P99_TILT_DEG, max_channel_spread=BUMP_MAX_CHANNEL_SPREAD)
        shutil.copy2(normal, RUN_TEXTURES_DIR / normal.name)
        stage.step(phase="height_to_normal", image=image, normal=normal.name, strength=round(CONVERTED_NORMALS[image]["strength"], 3), tilt_p99_deg=round(CONVERTED_NORMALS[image]["tilt_p99_deg"], 2))
    return CONVERTED_NORMALS[image]["normal_map"]

textured_rows = []
rejected_maps = []
for index, record in enumerate(RECORDS, start=1):
    material_name = record["usd_material_name"].replace("-", "_")
    material_path = f"{LIBRARY_ROOT}/{material_name}"
    material = UsdShade.Material.Define(textured_stage, material_path)
    shader = UsdShade.Shader.Define(textured_stage, f"{material_path}/Surface")
    shader.CreateIdAttr("UsdPreviewSurface")
    material.CreateSurfaceOutput().ConnectToSource(shader.ConnectableAPI(), "surface")
    st_reader = UsdShade.Shader.Define(textured_stage, f"{material_path}/stReader")
    st_reader.CreateIdAttr("UsdPrimvarReader_float2")
    st_reader.CreateInput("varname", Sdf.ValueTypeNames.Token).Set(TEXTURE_ST_PRIMVAR)
    st_reader.CreateOutput("result", Sdf.ValueTypeNames.Float2)

    try:
        surface = source_shading.surface_inputs(record, SHADING_DEFAULTS)
    except source_shading.UnsupportedShader as exc:
        surface = None
        material.GetPrim().CreateAttribute("material:libraryResolved", Sdf.ValueTypeNames.Bool).Set(False)
        material.GetPrim().CreateAttribute("material:libraryUnresolvedReason", Sdf.ValueTypeNames.String).Set(str(exc))
    base_colour = surface.colour if surface else (float("nan"),) * 3
    if surface:
        shader.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*surface.colour))
        shader.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(surface.roughness)
        shader.CreateInput("metallic", Sdf.ValueTypeNames.Float).Set(surface.metallic)
        if surface.specular is not None:
            shader.CreateInput("useSpecularWorkflow", Sdf.ValueTypeNames.Int).Set(1)
            shader.CreateInput("specularColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*surface.specular))
        material.GetPrim().CreateAttribute("material:libraryResolved", Sdf.ValueTypeNames.Bool).Set(True)
        material.GetPrim().CreateAttribute("material:sourceShadingBases", Sdf.ValueTypeNames.String).Set(json.dumps({"shader_type": surface.shader_type, "source": surface.source, **surface.bases}, sort_keys=True))

    bound = 0
    skipped_roles = []
    missing_maps = []
    for texture in record["textures"]:
        target_input = MATERIAL_ROLE_TO_USDSHADE.get(texture["role"])
        if target_input is None:
            skipped_roles.append(texture["role"])
            continue
        if source_shading.is_reflection_image(texture["image"], TEXTURE_REFLECTION_IMAGE_PATTERN):
            rejected_maps.append({"material": material_name, "role": texture["role"], "image": texture["image"], "reason": "reflection-environment capture wired to a surface input"})
            continue
        published = TEXTURES_INTERFACE_DIR / f"{Path(texture['image']).stem}.{TEXTURE_LDR_FORMAT if not texture['image'].endswith('.hdr') else TEXTURE_HDR_FORMAT}"
        if not published.exists():
            missing_maps.append(published.name)
            continue
        image = converted_normal(texture["image"]) if texture["role"] in MATERIAL_NORMAL_ROLES else texture["image"]
        reader = texture_reader(material_path, texture["role"], image, "raw" if texture["role"] in MATERIAL_RAW_COLORSPACE_ROLES else "sRGB")
        if texture["role"] in MATERIAL_NORMAL_ROLES or texture["role"] in MATERIAL_TANGENT_NORMAL_ROLES:
            reader.CreateInput("scale", Sdf.ValueTypeNames.Float4).Set(Gf.Vec4f(2.0, 2.0, 2.0, 1.0))
            reader.CreateInput("bias", Sdf.ValueTypeNames.Float4).Set(Gf.Vec4f(-1.0, -1.0, -1.0, 0.0))
        if target_input == "roughness":
            shader.CreateInput("roughness", Sdf.ValueTypeNames.Float).ConnectToSource(reader.ConnectableAPI(), "r")
        elif target_input == "normal":
            shader.CreateInput("normal", Sdf.ValueTypeNames.Normal3f).ConnectToSource(reader.ConnectableAPI(), "rgb")
        else:
            shader.CreateInput(target_input, Sdf.ValueTypeNames.Color3f).ConnectToSource(reader.ConnectableAPI(), "rgb")
        bound += 1
    if missing_maps:
        raise FileNotFoundError(f"material {material_name} names maps that were not published: {','.join(missing_maps)}")

    textured_rows.append({
        "material": material_name,
        "matches_source_material": material_name in SOURCE_MATERIAL_NAMES,
        "meshes": record.get("mesh_count", len(record.get("meshes", []))),
        "textures_bound": bound,
        "roles_skipped": ",".join(sorted(set(skipped_roles))),
        "base_colour": [round(float(c), 4) for c in base_colour[:3]],
        "resolved": surface is not None,
        "shader_type": record.get("shader_type", ""),
        "colour_basis": surface.bases["colour"] if surface else "unresolved",
        "roughness_basis": surface.bases["roughness"] if surface else "unresolved",
    })
    if index % 10 == 0:
        stage.step(material=index, of=len(RECORDS), bound_so_far=sum(r["textures_bound"] for r in textured_rows))

textured_stage.GetRootLayer().Save()
TEXTURED_MATERIALS = pd.DataFrame(textured_rows)
REJECTED_MAPS = pd.DataFrame(rejected_maps, columns=["material", "role", "image", "reason"])
CONVERTED_NORMAL_TABLE = pd.DataFrame(list(CONVERTED_NORMALS.values()))
RUN.write_text(TEXTURES_INTERFACE_DIR / "converted_normals.csv", CONVERTED_NORMAL_TABLE.assign(converted_by_run=RUN.run_id).to_csv(index=False), role="manifest")
display(CONVERTED_NORMAL_TABLE if len(CONVERTED_NORMAL_TABLE) else pd.DataFrame([{"converted_normals": 0}]))
display(REJECTED_MAPS if len(REJECTED_MAPS) else pd.DataFrame([{"rejected_maps": 0}]))
RUN.register(TEXTURED_LIBRARY_LAYER, role="usd")
# The readers resolve relative to the layer, so the published copy is the one every scene composes from here on.
renderstage.publish_layer(TEXTURED_LIBRARY_LAYER, PUBLISHED_LIBRARY)
LIBRARY_DEPENDENCIES = contract_rules.resolve_dependencies(PUBLISHED_LIBRARY)
display(TEXTURED_MATERIALS.head(12))
TEXTURES_BOUND = int(TEXTURED_MATERIALS["textures_bound"].sum())
MESHES_REACHED = int(TEXTURED_MATERIALS["meshes"].sum())
LIBRARY_NAME_MATCHES = int(TEXTURED_MATERIALS["matches_source_material"].sum())
LIBRARY_UNRESOLVED = len(LIBRARY_DEPENDENCIES["unresolved"])
stage.done(
    "MEASURED" if LIBRARY_UNRESOLVED == 0 else "FAILED",
    materials=len(TEXTURED_MATERIALS),
    textures_bound=TEXTURES_BOUND,
    meshes_reached=MESHES_REACHED,
    names_matching_source=f"{LIBRARY_NAME_MATCHES}/{len(SOURCE_MATERIAL_NAMES)}",
    unresolved_shaders=int((~TEXTURED_MATERIALS["resolved"]).sum()),
    normals_converted=len(CONVERTED_NORMAL_TABLE),
    reflection_maps_rejected=len(REJECTED_MAPS),
    resolved_assets=len(LIBRARY_DEPENDENCIES["assets"]),
    unresolved=LIBRARY_UNRESOLVED,
    layer=PUBLISHED_LIBRARY,
    kib=TEXTURED_LIBRARY_LAYER.stat().st_size / 1024,
)

# %% [markdown]
# ### 6.2 Binding Coverage
#
# How many maps each material bound, and how many meshes the library reaches. A material with zero bound textures is not a defect here: most of the corpus is constant-colour by design, and its colour still comes from the recovered shader parameter.

# %%
# chart binding coverage and mesh reach
stage = report.start("TEXTURED LIBRARY FIGURE", materials=len(TEXTURED_MATERIALS))
fig, axes = plt.subplots(1, 2, figsize=(13, 4.6))
bound_counts = TEXTURED_MATERIALS["textures_bound"].value_counts().sort_index()
axes[0].bar(bound_counts.index.astype(str), bound_counts.values)
axes[0].set_xlabel("textures bound to the material")
axes[0].set_ylabel("materials")
axes[0].set_title(f"Binding coverage, {TEXTURES_BOUND} bindings over {len(TEXTURED_MATERIALS)} materials")

top = TEXTURED_MATERIALS.nlargest(12, "meshes").iloc[::-1]
axes[1].barh([name[-28:] for name in top["material"]], top["meshes"])
axes[1].set_xlabel("meshes the material covers")
axes[1].set_title(f"Largest materials by mesh reach, {MESHES_REACHED:,} meshes total")
fig.suptitle("Authored material library from the recovered shading network")
figures.publish(
    fig,
    RUN.dir("figures") / "material_binding.png",
    subject="how many converted maps each authored material binds and how many meshes the library reaches",
    sidecar={"run_id": RUN.run_id, "materials": len(TEXTURED_MATERIALS), "textures_bound": TEXTURES_BOUND, "meshes_reached": MESHES_REACHED, "binding_histogram": bound_counts.to_dict()},
    dpi=FIGURE_DPI,
)
stage.done("MEASURED", materials=len(TEXTURED_MATERIALS), with_textures=int((TEXTURED_MATERIALS["textures_bound"] > 0).sum()), constant_colour=int((TEXTURED_MATERIALS["textures_bound"] == 0).sum()))

# %% [markdown]
# ## 7. Measured Optics: The Target's Material Families
#
# ### 7.1 CIE Colour Data
#
# Turning a measured reflectance spectrum into a renderable colour needs the CIE 1931 2-degree colour matching functions and a reference illuminant, so fetch both published tables from the CIE file service into the team data cache with a manifest before any material is authored. The integration against these tables is what replaces a chosen colour with a derived one.

# %%
# fetch the CIE colour matching functions and the reference illuminant into the team cache and audit them
TEL.set_phase("measured_optics")
stage = report.start("CIE DATA", cmf=Path(CIE_CMF_URL).name, illuminant=Path(CIE_ILLUMINANT_URL).name, cache=TEAM_DATA_DIR / "cie")
CIE_DIR = TEAM_DATA_DIR / "cie"
CIE_MANIFEST = CIE_DIR / "manifest.json"
CMF_ENTRY = spectral.fetch(CIE_CMF_URL, CIE_DIR / Path(CIE_CMF_URL).name, CIE_MANIFEST)
ILLUMINANT_ENTRY = spectral.fetch(CIE_ILLUMINANT_URL, CIE_DIR / Path(CIE_ILLUMINANT_URL).name, CIE_MANIFEST)
CMF = spectral.load_cmf(CIE_DIR / Path(CIE_CMF_URL).name)
ILLUMINANT = spectral.load_illuminant(CIE_DIR / Path(CIE_ILLUMINANT_URL).name)
# Audit the raw tables: strictly increasing wavelengths and no duplicates, or the integration grid is invalid.
for label, frame in (("cmf", CMF), ("illuminant", ILLUMINANT)):
    duplicates = int(frame["wavelength_nm"].duplicated().sum())
    if duplicates or not frame["wavelength_nm"].is_monotonic_increasing:
        raise ValueError(f"{label} table has {duplicates} duplicate wavelengths or a non-monotonic grid")
    stage.step(table=label, rows=len(frame), low_nm=float(frame["wavelength_nm"].min()), high_nm=float(frame["wavelength_nm"].max()), duplicates=duplicates)

fig, axes = plt.subplots(1, 2, figsize=(13, 4.2))
for column, colour in (("xbar", "#e06c75"), ("ybar", figures.ACCENT), ("zbar", "#61afef")):
    axes[0].plot(CMF["wavelength_nm"], CMF[column], color=colour, label=column)
axes[0].set_xlabel("wavelength (nm)")
axes[0].set_ylabel("tristimulus weight")
axes[0].set_title("CIE 1931 2-degree colour matching functions")
axes[0].legend(fontsize=8)
axes[1].plot(ILLUMINANT["wavelength_nm"], ILLUMINANT["power"], color="#e5c07b")
axes[1].axvspan(SPECTRUM_BAND_NM[0], SPECTRUM_BAND_NM[1], alpha=0.15, color=figures.ACCENT)
axes[1].set_xlabel("wavelength (nm)")
axes[1].set_ylabel("relative spectral power")
axes[1].set_title(f"{Path(CIE_ILLUMINANT_URL).stem} illuminant with the render band marked")
fig.suptitle("Reference colour data fetched for spectral integration")
figures.publish(
    fig,
    RUN.dir("figures") / "cie_reference_data.png",
    subject="the CIE colour matching functions and the reference illuminant used to integrate measured spectra to colour values",
    sidecar={"run_id": RUN.run_id, "cmf": CMF_ENTRY, "illuminant": ILLUMINANT_ENTRY, "cmf_rows": len(CMF), "illuminant_rows": len(ILLUMINANT)},
    dpi=FIGURE_DPI,
)
stage.done("MEASURED", cmf_rows=len(CMF), illuminant_rows=len(ILLUMINANT), cmf_sha=CMF_ENTRY["sha256"][:16], illuminant_sha=ILLUMINANT_ENTRY["sha256"][:16])

# %% [markdown]
# ### 7.2 Families From n And k
#
# Author every material family the target's specification declares into the three fixed layer slots the pipeline consumes: primary optics, structure, and body. Under the schema-2 appearance specification a family is chosen per semantic class and source shading group, its colour is the CIE integration of its resolved optics (a measured metal, a metal under a thin film, a film on a substrate, or a declared grey), its detail is a normal map generated from a height field at physical scale, and the prim carries the class and source-material tokens composition binds by. Under schema 1 each family dresses one class from its named table. Every derivation, with the basis of each parameter, lands as attributes on the authored prim, so the layer itself is the provenance record.

# %%
# author every spec-declared family into its layer slot with the derivation recorded on each prim
stage = report.start("MEASURED FAMILIES", schema=MATERIALS_SPEC_SCHEMA, spec=(APPEARANCE_SPEC if MATERIALS_SPEC_SCHEMA == 2 else MEASURED_MATERIALS_SPEC).name, layers=len(MATERIALS_SPEC["layers"]), families=len(RESOLVED_FAMILIES) or len(FAMILY_SPECS), reference_nm=MATERIAL_REFERENCE_WAVELENGTH_NM, root=MEASURED_ROOT)
FAMILY_NK = {family["name"]: spectral.read_nk(OPTICAL_CONSTANTS_DIR / f"{family['table']}.yml") for family in FAMILY_SPECS}
COLOUR_GRID = thinfilm.integration_grid(CMF, ILLUMINANT)
LEAVES_OF = appearance_author.invert_groups(subtree_assemble.load_group_lookup(SHADING_NETWORK_JSON)) if MATERIALS_SPEC_SCHEMA == 2 else {}
FAMILY_CURVES: dict[str, np.ndarray] = {}
detail_rows = []
colour_map_rows = []
PUBLISHED_LAYERS: dict[str, Path] = {}
LAYER_PATHS: dict[str, Path] = {}
family_rows = []
# layers in the run tree resolve their texture paths through the same relative folder the interface copy uses
run_texture_link = RUN.dir("usd") / TEXTURES_INTERFACE_DIR.name
if MATERIALS_SPEC_SCHEMA == 2 and not run_texture_link.exists():
    run_texture_link.symlink_to(TEXTURES_INTERFACE_DIR)
for layer_name in MATERIALS_SPEC["layers"]:
    layer_path = RUN.dir("usd") / layer_name
    layer_stage = Usd.Stage.CreateNew(str(layer_path))
    UsdGeom.SetStageUpAxis(layer_stage, CONTRACT_UP_AXIS)
    UsdGeom.SetStageMetersPerUnit(layer_stage, CONTRACT_METERS_PER_UNIT)
    layer_world = UsdGeom.Xform.Define(layer_stage, "/World")
    layer_stage.SetDefaultPrim(layer_world.GetPrim())
    UsdGeom.Scope.Define(layer_stage, str(Path(MEASURED_ROOT).parent))
    UsdGeom.Scope.Define(layer_stage, MEASURED_ROOT)
    for family in [f for f in RESOLVED_FAMILIES if f.layer == layer_name]:
        colour = appearance_spec.family_colour(family, COLOUR_GRID, OPTICAL_CONSTANTS_DIR, CMF, ILLUMINANT)
        detail = appearance_author.detail_map(family, height_dir=TEXTURES_INTERFACE_DIR, out_dir=TEXTURES_INTERFACE_DIR, size=DETAIL_TEXTURE_SIZE, metres_per_texture_unit=DETAIL_UV_TILE_M, seed=run.PROJECT_SEED)
        normal_asset = f"./{TEXTURES_INTERFACE_DIR.name}/{detail.path.name}" if detail else ""
        colour_asset, preview = "", None
        if family.optics == "colour_map":
            colour_map = TEXTURES_INTERFACE_DIR / str(family.parameters["colour_map"])
            if not colour_map.is_file():
                raise FileNotFoundError(f"family {family.name} names colour map {colour_map}, which the texture publish did not produce")
            colour_asset = f"./{TEXTURES_INTERFACE_DIR.name}/{colour_map.name}"
            preview = appearance_author.colour_map_mean(colour_map)
        grid = appearance_author.grid_colour_map(family, out_dir=TEXTURES_INTERFACE_DIR, size=DETAIL_TEXTURE_SIZE, metres_per_texture_unit=DETAIL_UV_TILE_M)
        if grid:
            # the constant a preview renders with is the map's mean, so a viewer without the texture still sees the panel's overall colour
            colour_asset = f"./{TEXTURES_INTERFACE_DIR.name}/{grid.path.name}"
            colour = {**colour, "rgb_linear": grid.mean_linear}
            shutil.copy2(grid.path, RUN_TEXTURES_DIR / grid.path.name)
            colour_map_rows.append({"family": family.name, "kind": "cell_grid", "map": grid.path.name, "size_px": grid.size, "cells_per_tile": grid.parameters["cells_per_tile"], "effective_pitch_m": [round(v, 5) for v in grid.parameters["effective_pitch_m"]], "effective_cell_m": [round(v, 5) for v in grid.parameters["effective_cell_m"]], "cell_change_fraction": [round(v, 4) for v in grid.parameters["cell_change_fraction"]], "sha256": run.sha256_file(grid.path)[:16]})
        tokens = appearance_author.applies_to(APPEARANCE, family.name, LEAVES_OF)
        material = appearance_author.author_family(layer_stage, MEASURED_ROOT, family, APPEARANCE, colour, tokens=tokens, normal_asset=normal_asset, colour_asset=colour_asset, preview_colour=preview, illuminant=Path(CIE_ILLUMINANT_URL).stem)
        if detail:
            shutil.copy2(detail.path, RUN_TEXTURES_DIR / detail.path.name)
            detail_rows.append({"family": family.name, "kind": detail.kind, "map": detail.path.name, "size_px": detail.size, "tilt_p50_deg": round(detail.tilt_p50_deg, 2), "tilt_p99_deg": round(detail.tilt_p99_deg, 2), "sha256": run.sha256_file(detail.path)[:16]})
        curve = colour["curve"]
        FAMILY_CURVES[family.name] = curve
        rgb = colour["rgb_linear"] or preview
        family_rows.append({
            "layer": layer_name, "slot": MATERIALS_SPEC["layers"][layer_name]["slot"], "material": family.name, "optics": family.optics,
            "table": str(material.GetPrim().GetAttribute("material:opticalConstantsTable").Get() or ""),
            "applies_to": str(material.GetPrim().GetAttribute("material:appliesToClass").Get()), "tokens": len(tokens),
            "reflectance_at_reference": float(np.interp(MATERIAL_REFERENCE_WAVELENGTH_NM, COLOUR_GRID, curve)) if curve is not None else float("nan"),
            "rgb_linear": tuple(round(float(v), 4) for v in rgb), "mdl": str(material.GetPrim().GetAttribute("material:mdlModule").Get()), "roughness": family.roughness,
            "detail": detail.kind if detail else "", "band_nm": f"{COLOUR_GRID[0]:.0f}-{COLOUR_GRID[-1]:.0f}", "band_extrapolated": colour["outside_fraction"] > 0.0, "extrapolated_fraction": round(colour["outside_fraction"], 4),
        })
        stage.step(layer=layer_name, material=family.name, optics=family.optics, tokens=len(tokens), rgb=tuple(round(float(v), 4) for v in rgb), detail=detail.kind if detail else "none", roughness=family.roughness)
    for family in [f for f in FAMILY_SPECS if f["layer"] == layer_name]:
        table = FAMILY_NK[family["name"]]
        colour = spectral.reflectance_to_linear_rgb(table, CMF, ILLUMINANT)
        reflect = spectral.reflectance_at(table, MATERIAL_REFERENCE_WAVELENGTH_NM)
        extrapolated = colour["extrapolated_fraction"] > 0.0
        rgb = colour["rgb_linear"]
        rough = float(family["roughness"])
        if family["thin_walled"]:
            normal_path = INTERFACE_DIR / family["normal_map"]
            if not normal_path.exists():
                raise FileNotFoundError(f"normal map missing at {normal_path}; the byte-identity drill publishes the texture set earlier in this run")
            texture_link = RUN.dir("usd") / Path(family["normal_map"]).parent.name
            if not texture_link.is_symlink():
                texture_link.symlink_to(normal_path.parent)
                print(f"linked {texture_link} -> {normal_path.parent}", flush=True)
            mdl_module, mdl_identifier = "OmniSurface.mdl", "OmniSurface"
            mdl_inputs = [
                ("diffuse_reflection_color", Sdf.ValueTypeNames.Color3f, rgb),
                ("metalness", Sdf.ValueTypeNames.Float, 1.0),
                ("specular_reflection_roughness", Sdf.ValueTypeNames.Float, rough),
                ("thin_walled", Sdf.ValueTypeNames.Bool, True),
                ("geometry_normal_image", Sdf.ValueTypeNames.Asset, Sdf.AssetPath(f"./{family['normal_map']}")),
                ("geometry_normal_strength", Sdf.ValueTypeNames.Float, float(family["normal_strength"])),
            ]
        else:
            mdl_module, mdl_identifier = "OmniPBR.mdl", "OmniPBR"
            mdl_inputs = [
                ("diffuse_color_constant", Sdf.ValueTypeNames.Color3f, rgb),
                ("metallic_constant", Sdf.ValueTypeNames.Float, 1.0),
                ("reflection_roughness_constant", Sdf.ValueTypeNames.Float, rough),
            ]
        material = materials.author_material(
            layer_stage,
            f"{MEASURED_ROOT}/{family['name']}",
            mdl_module=mdl_module,
            mdl_identifier=mdl_identifier,
            mdl_inputs=mdl_inputs,
            preview_color=rgb,
            preview_roughness=rough,
            preview_metallic=1.0,
        )
        prim = material.GetPrim()
        prim.CreateAttribute("material:opticalConstantsTable", Sdf.ValueTypeNames.String).Set(family["table"])
        prim.CreateAttribute("material:derivedReflectance", Sdf.ValueTypeNames.Float).Set(float(reflect))
        prim.CreateAttribute("material:referenceWavelengthNanometres", Sdf.ValueTypeNames.Float).Set(float(MATERIAL_REFERENCE_WAVELENGTH_NM))
        prim.CreateAttribute("material:roughnessIsConfigured", Sdf.ValueTypeNames.Bool).Set(True)
        prim.CreateAttribute("material:tableSpansReferenceBand", Sdf.ValueTypeNames.Bool).Set(not extrapolated)
        prim.CreateAttribute("material:appliesToClass", Sdf.ValueTypeNames.String).Set(family["applies_to_class"])
        prim.CreateAttribute("material:cieLinearRgb", Sdf.ValueTypeNames.Color3f).Set(tuple(rgb))
        prim.CreateAttribute("material:cieIlluminant", Sdf.ValueTypeNames.String).Set(Path(CIE_ILLUMINANT_URL).stem)
        prim.CreateAttribute("material:mdlModule", Sdf.ValueTypeNames.String).Set(mdl_module)
        prim.CreateAttribute("material:configuredRoughness", Sdf.ValueTypeNames.Float).Set(rough)
        family_rows.append({
            "layer": layer_name,
            "slot": family["slot"],
            "material": family["name"],
            "table": family["table"],
            "samples": len(table),
            "applies_to": family["applies_to_class"],
            "reflectance_at_reference": reflect,
            "rgb_linear": tuple(round(v, 4) for v in rgb),
            "mdl": mdl_identifier,
            "roughness": rough,
            "band_nm": colour["band_nm"],
            "band_extrapolated": extrapolated,
            "extrapolated_fraction": round(colour["extrapolated_fraction"], 4),
        })
        stage.step(layer=layer_name, material=family["name"], mdl=mdl_identifier, table=family["table"], rgb=tuple(round(v, 4) for v in rgb), reflectance=round(reflect, 4), roughness=rough)
    layer_stage.GetRootLayer().Save()
    LAYER_PATHS[layer_name] = layer_path
    RUN.register(layer_path, role="usd")
    PUBLISHED_LAYERS[layer_name] = renderstage.publish_layer(layer_path, INTERFACE_DIR / layer_name)

MEASURED_FAMILIES = pd.DataFrame(family_rows)
DETAIL_MAPS = pd.DataFrame(detail_rows, columns=["family", "kind", "map", "size_px", "tilt_p50_deg", "tilt_p99_deg", "sha256"])
display(MEASURED_FAMILIES)
display(DETAIL_MAPS if len(DETAIL_MAPS) else pd.DataFrame([{"detail_maps": 0}]))
COLOUR_MAPS = pd.DataFrame(colour_map_rows, columns=["family", "kind", "map", "size_px", "cells_per_tile", "effective_pitch_m", "effective_cell_m", "cell_change_fraction", "sha256"])
display(COLOUR_MAPS if len(COLOUR_MAPS) else pd.DataFrame([{"generated_colour_maps": 0}]))
# the fixed slot aliases every consumer reads by name
MEASURED_LAYER = LAYER_PATHS["measured_materials_v1.usda"]
MLI_LAYER = LAYER_PATHS["mli_and_truss_v1.usda"]
BUS_LAYER = LAYER_PATHS["bus_surface_v1.usda"]
PUBLISHED_MEASURED = PUBLISHED_LAYERS["measured_materials_v1.usda"]
PUBLISHED_MLI = PUBLISHED_LAYERS["mli_and_truss_v1.usda"]
PUBLISHED_BUS = PUBLISHED_LAYERS["bus_surface_v1.usda"]
stage.done("AUTHORED", families=len(MEASURED_FAMILIES), layers=len(PUBLISHED_LAYERS), detail_maps=len(DETAIL_MAPS), colour_maps=len(COLOUR_MAPS), extrapolated=int(MEASURED_FAMILIES["band_extrapolated"].sum()))

# %% [markdown]
# ### 7.3 Reflectance & Integrated Colour
#
# Every family's measured reflectance across the band with the reference wavelength marked, the colour each spectrum integrates to, and the single-wavelength reflectance each material carries as provenance. Gold's reflectance climbing through the yellow is why a gold primary looks gold; silver holding flat is why a silver one reads white.

# %%
# plot derived reflectance, the CIE-integrated colours and the reference reflectance for every family
stage = report.start("FAMILIES FIGURE", families=len(MEASURED_FAMILIES))
fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.6))
family_grid_nm = np.linspace(FIGURE_BAND_NM_LOW, FIGURE_BAND_NM_HIGH, 200)
for family in FAMILY_SPECS:
    axes[0].plot(family_grid_nm, spectral.reflectance_curve(FAMILY_NK[family["name"]], family_grid_nm), label=f"{family['name']} ({family['table']})")
for name, curve in FAMILY_CURVES.items():
    if curve is not None:
        axes[0].plot(COLOUR_GRID, curve, label=name)
axes[0].axvline(MATERIAL_REFERENCE_WAVELENGTH_NM, linestyle="--", color="#e5c07b", label=f"reference {MATERIAL_REFERENCE_WAVELENGTH_NM:.0f} nm")
axes[0].set_xlabel("wavelength (nm)")
axes[0].set_ylabel("reflectance")
axes[0].set_title("Measured reflectance across the visible band")
axes[0].legend(fontsize=7)
swatches = np.array([list(row) + [1.0] for row in np.clip(MEASURED_FAMILIES["rgb_linear"].tolist(), 0, 1)])
axes[1].imshow(swatches[np.newaxis, :, :3] ** (1 / 2.2), aspect="auto", extent=(-0.5, len(swatches) - 0.5, 0, 1))
axes[1].set_xticks(range(len(MEASURED_FAMILIES)))
axes[1].set_xticklabels(MEASURED_FAMILIES["material"], rotation=30, ha="right", fontsize=7)
axes[1].set_yticks([])
axes[1].set_title("CIE-integrated colour per family")
axes[2].bar(MEASURED_FAMILIES["material"], MEASURED_FAMILIES["reflectance_at_reference"])
axes[2].set_ylabel(f"reflectance at {MATERIAL_REFERENCE_WAVELENGTH_NM:.0f} nm")
axes[2].set_title("Reference-wavelength reflectance")
axes[2].tick_params(axis="x", rotation=30)
fig.suptitle(f"Measured material families, {len(MEASURED_FAMILIES)} across {len(PUBLISHED_LAYERS)} layer slots")
figures.publish(fig, RUN.dir("figures") / "measured_families.png", subject="measured reflectance curves, integrated colours and reference reflectance for every spec-declared material family", sidecar={"run_id": RUN.run_id, "reference_nm": MATERIAL_REFERENCE_WAVELENGTH_NM, "families": MEASURED_FAMILIES.to_dict(orient="records")}, dpi=FIGURE_DPI)
stage.done("MEASURED", families=len(MEASURED_FAMILIES), brightest=MEASURED_FAMILIES.loc[MEASURED_FAMILIES["reflectance_at_reference"].idxmax(), "material"])

# %% [markdown]
# ## 8. The Library & Its Provenance
#
# %% [markdown]
# ### 8.1 Assembling The Library Record
#
# Read every material back off the layers rather than from the notebook that wrote them, so the library this stage publishes is the library that exists on disk. Each row carries the table its reflectance came from and the class it dresses, which is what makes the provenance note a record rather than a claim.

# %%
# collect every measured material from its published layer and record the library provenance
stage = report.start("LIBRARY", floor=LIBRARY_SIZE_FLOOR)
LIBRARY_LAYERS = [PUBLISHED_MEASURED, PUBLISHED_MLI, PUBLISHED_BUS]
library_rows = []
for layer_path in LIBRARY_LAYERS:
    library_stage = Usd.Stage.Open(str(layer_path))
    for prim in library_stage.Traverse():
        if not UsdShade.Material(prim):
            continue
        table_attr = prim.GetAttribute("material:opticalConstantsTable")
        reflectance_attr = prim.GetAttribute("material:derivedReflectance")
        applies_attr = prim.GetAttribute("material:appliesToClass")
        roughness_attr = prim.GetAttribute("material:configuredRoughness")
        mdl_attr = prim.GetAttribute("material:mdlModule")
        source_attr = prim.GetAttribute("material:appearanceSource")
        # measured materials expose their surface in the mdl render context; the universal context covers the preview fallback
        composed_material = UsdShade.Material(prim)
        library_rows.append({
            "material": prim.GetName(), "path": str(prim.GetPath()), "layer": layer_path.name,
            "table": str(table_attr.Get()) if table_attr and table_attr.Get() else "",
            "reflectance": float(reflectance_attr.Get()) if reflectance_attr and reflectance_attr.Get() is not None else float("nan"),
            "roughness": float(roughness_attr.Get()) if roughness_attr and roughness_attr.Get() is not None else float("nan"),
            "mdl_module": str(mdl_attr.Get()) if mdl_attr and mdl_attr.Get() else "",
            "applies_to_class": str(applies_attr.Get()) if applies_attr and applies_attr.Get() else "",
            "appearance_source": bool(source_attr and source_attr.Get()),
            "surface_source": bool(composed_material.ComputeSurfaceSource("mdl")[0] or composed_material.ComputeSurfaceSource()[0]),
            "under_default_prim": str(prim.GetPath()).startswith("/World/"),
        })
    stage.step(layer=layer_path.name, materials_so_far=len(library_rows))

LIBRARY = pd.DataFrame(library_rows)
display(LIBRARY)
LIBRARY_AT_BAR = len(LIBRARY) >= LIBRARY_SIZE_FLOOR and bool(LIBRARY["surface_source"].all()) and bool((LIBRARY["applies_to_class"] != "").all()) and bool(((LIBRARY["table"] != "") | LIBRARY["appearance_source"]).all()) and bool((LIBRARY["mdl_module"] != "").all()) and bool(LIBRARY["under_default_prim"].all())
LIBRARY_JSON = RUN.write_json(RUN.dir("interface") / "material_library_v1.json", {"schema": "material_library_v1", "floor": LIBRARY_SIZE_FLOOR, "reference_nm": MATERIAL_REFERENCE_WAVELENGTH_NM, "materials": LIBRARY.to_dict(orient="records"), "shading_model": "mdl_with_preview_fallback", "textured_library_root": LIBRARY_ROOT, "authored_by_run": RUN.run_id}, role="interface")
stage.done("MEASURED" if LIBRARY_AT_BAR else "FAILED", materials=len(LIBRARY), at_bar=LIBRARY_AT_BAR, classes=int((LIBRARY["applies_to_class"] != "").sum()), record=LIBRARY_JSON.name)

# %% [markdown]
# ### 8.2 The Library At A Glance
#
# The reflectance and finish of every material in the library, beside the measured tables those values were derived from.

# %%
# chart the library reflectance against the finish configured for each surface
stage = report.start("LIBRARY FIGURE", materials=len(LIBRARY))
fig, axes = plt.subplots(1, 2, figsize=(14, 4.6))
axes[0].barh(LIBRARY["material"], LIBRARY["reflectance"], color=figures.ACCENT, label="derived reflectance")
axes[0].plot(LIBRARY["roughness"], LIBRARY["material"], marker="o", linestyle="none", color="#e5c07b", label="configured roughness")
axes[0].set_xlim(0, 1)
axes[0].set_xlabel("fraction")
axes[0].set_title(f"Measured library, {len(LIBRARY)} materials against a floor of {LIBRARY_SIZE_FLOOR}")
axes[0].legend(fontsize=8)
grid_nm = np.linspace(FIGURE_BAND_NM_LOW, FIGURE_BAND_NM_HIGH, 200)
for table_name in sorted(LIBRARY["table"].unique()):
    if not table_name:
        continue
    table = spectral.read_nk(OPTICAL_CONSTANTS_DIR / f"{table_name}.yml", formula_samples=FORMULA_TABULATION_SAMPLES)
    axes[1].plot(grid_nm, spectral.reflectance_curve(table, grid_nm), label=table_name)
axes[1].axvline(MATERIAL_REFERENCE_WAVELENGTH_NM, linestyle="--", color="#e5c07b", label=f"reference {MATERIAL_REFERENCE_WAVELENGTH_NM:.0f} nm")
axes[1].set_xlabel("wavelength (nm)")
axes[1].set_ylabel("reflectance")
axes[1].set_title("Tables behind the library")
axes[1].legend(fontsize=7)
fig.suptitle("Material library v1, every material derived from a measured table and bound to a class")
figures.publish(
    fig,
    RUN.dir("figures") / "material_library.png",
    subject="the reflectance and roughness of every material in the library and the measured tables those values were derived from",
    sidecar={"run_id": RUN.run_id, "materials": LIBRARY.to_dict(orient="records"), "floor": LIBRARY_SIZE_FLOOR, "reference_nm": MATERIAL_REFERENCE_WAVELENGTH_NM},
    dpi=FIGURE_DPI,
)
stage.done("MEASURED", materials=len(LIBRARY), tables=int(LIBRARY["table"].nunique()))

# %% [markdown]
# ### 8.3 Binding Re-Check On The Rebuilt Hierarchy
#
# A material that exists but reaches no mesh is not in the library in any sense a renderer respects. Compose the geometry stage's rebuilt overlays over the reference geometry with the textured library and all three measured layers declared, author the composition layer against that scene, and verify on the composed result that every rebuilt mesh binds a material that resolves at the configured bound fraction, with every claimed source copy switched off. Where the geometry upstream is absent the re-check blocks with the missing stage named rather than inventing a hierarchy to bind.

# %%
# re-run the composition with every measured layer declared and verify the bound fraction on the result
stage = report.start("COMPOSE", overlays=2, measured_layers=3, min_bound=COMPOSE_MIN_BOUND_FRACTION, upstream="geometry_rebuild_v1", excluded=len(EXCLUDE_SOURCE_PATHS))
COMPOSE: dict = {}
COMPOSE_AT_BAR = False
ANCHOR_CLASS = FAMILY_SPECS[-1]["applies_to_class"] if FAMILY_SPECS else BUS_SEMANTIC_CLASS
LIBRARY_FALLBACK_MESHES = 0
ANCHOR_BOUND = 0
if GEOMETRY_BLOCKER:
    report.blocked("COMPOSE", "upstream_geometry_absent", stage_id="geometry_rebuild_v1", detail=GEOMETRY_BLOCKER)
    display(pd.DataFrame([{"binding_recheck": "BLOCKED", "reason": "the rebuilt overlays are absent", "blocker": GEOMETRY_BLOCKER}]))
    stage.done("BLOCKED", reason="the binding re-check needs the rebuilt overlays; run geometry_rebuild_v1 to green first")
else:
    SCENE_WORKING = RUN.dir("usd") / "scene_v1_working.usda"
    COMPOSE_LAYER = RUN.dir("usd") / "scene_compose_working.usda"
    COMPOSE_REPORT = RUN.dir("reports") / "scene_compose.json"
    WORKING_SUBLAYERS = [SEGMENT_OVERLAY, SUBTREE_OVERLAY, PUBLISHED_LIBRARY, PUBLISHED_MEASURED, PUBLISHED_MLI, PUBLISHED_BUS]
    scene.compose_root(SCENE_WORKING, source=REFERENCE_FOR_COMPOSE, sublayers=WORKING_SUBLAYERS, up_axis=CONTRACT_UP_AXIS, meters_per_unit=CONTRACT_METERS_PER_UNIT)
    compose_code = scene_compose.main([
        "--scene", str(SCENE_WORKING), "--source", str(REFERENCE_FOR_COMPOSE),
        "--source-root", str(Usd.Stage.Open(str(REFERENCE_FOR_COMPOSE)).GetDefaultPrim().GetPath()),
        "--overlay", str(SEGMENT_OVERLAY), "--overlay", str(SUBTREE_OVERLAY),
        "--label-attribute", CONTRACT_LABEL_ATTRIBUTE, "--label-instance", LABEL_INSTANCE, "--group2-attribute", GROUP2_LABEL_ATTRIBUTE,
        "--material-library-root", LIBRARY_ROOT,
        "--measured-material-layer", str(PUBLISHED_MEASURED), "--measured-material-layer", str(PUBLISHED_MLI), "--measured-material-layer", str(PUBLISHED_BUS),
        "--exclude-source-paths", ",".join(EXCLUDE_SOURCE_PATHS),
        "--out", str(COMPOSE_LAYER), "--report", str(COMPOSE_REPORT), "--min-bound-fraction", str(COMPOSE_MIN_BOUND_FRACTION),
    ])
    COMPOSE = json.loads(COMPOSE_REPORT.read_text(encoding="utf-8"))
    RUN.register(COMPOSE_LAYER, role="usd")
    RUN.register(COMPOSE_REPORT, role="report")
    scene.compose_root(SCENE_WORKING, source=REFERENCE_FOR_COMPOSE, sublayers=[COMPOSE_LAYER, *WORKING_SUBLAYERS], up_axis=CONTRACT_UP_AXIS, meters_per_unit=CONTRACT_METERS_PER_UNIT)
    RUN.register(SCENE_WORKING, role="usd")
    ANCHOR_BOUND = int(COMPOSE["verification"]["per_class"].get(ANCHOR_CLASS, 0))
    # under the appearance specification every class resolves to a measured family, so a mesh left on the textured library is a gap
    LIBRARY_FALLBACK_MESHES = int(COMPOSE["verification"]["bound_by_kind"].get("library", 0)) if MATERIALS_SPEC_SCHEMA == 2 else 0
    COMPOSE_AT_BAR = compose_code == 0 and COMPOSE["passed"] and COMPOSE["verification"]["source_copies_active"] == 0 and COMPOSE["verification"]["bound_fraction"] >= COMPOSE_MIN_BOUND_FRACTION and LIBRARY_FALLBACK_MESHES == 0
    display(pd.DataFrame([{"kind": kind, "meshes": count} for kind, count in COMPOSE["verification"]["bound_by_kind"].items()]))
    stage.done(
        "MEASURED" if COMPOSE_AT_BAR else "FAILED",
        claims=COMPOSE["claims"],
        active_meshes=COMPOSE["verification"]["meshes_active"],
        bound_fraction=COMPOSE["verification"]["bound_fraction"],
        measured_bound=COMPOSE["verification"]["bound_by_kind"].get("measured", 0),
        anchor_class=ANCHOR_CLASS,
        library_fallback_meshes=LIBRARY_FALLBACK_MESHES,
        anchor_class_meshes=ANCHOR_BOUND,
        labels_missing=COMPOSE["verification"]["labels_missing"],
        exit_code=compose_code,
    )

# %% [markdown]
# ## 9. Acceptance & Close-Out
#
# ### 9.1 Acceptance Criteria
#
# The protocol's metrics are scored here, each from a measurement made above, with the artifact that carries the evidence named. A criterion nobody could measure is recorded blocked rather than passed, and a blocked criterion keeps the stage from being green.

# %%
# score every criterion against a measurement made above
TEL.set_phase("acceptance_and_close_out")
stage = report.start("ACCEPTANCE", stage_id=EXPERIMENT, criteria=8)
ACCEPT.record(
    "MAT-01",
    "The measured-data audit confirms the optical constants, the solar spectrum and the star maps can ground the material and lighting work",
    passed=OPTICS_COMPLETE and SPECTRUM_USABLE and STARMAPS_USABLE,
    measured=f"elements_grounded={','.join(sorted(GROUNDED_ELEMENTS))} ungrounded={','.join(UNGROUNDED_ELEMENTS) or 'none'} spectrum_shortfall={SHORTFALL:.4f} tolerance={SOLAR_CONSTANT_TOLERANCE} starmaps={len(STARMAPS)} starmaps_usable={STARMAPS_USABLE}",
    evidence=str(RUN.dir("figures") / "optical_constants.png"),
)
ACCEPT.record(
    "MAT-02",
    "The texture inventory re-runs end to end from a clean kernel and writes its manifest with no unresolved map",
    passed=INVENTORY_CSV.exists() and CONVERSION_CSV.exists() and UNRESOLVED_MAPS == 0,
    measured=f"maps={len(INVENTORY)} unresolved={UNRESOLVED_MAPS} converted={len(CONVERSION)}",
    evidence=str(INVENTORY_CSV),
)
ACCEPT.record(
    "MAT-03",
    "The conversion pass converts every discovered map at native resolution with a per-file sha256 manifest",
    passed=CONVERSION_FIDELITY >= CONVERSION_FIDELITY_FLOOR,
    measured=f"fidelity={CONVERSION_FIDELITY:.3f} floor={CONVERSION_FIDELITY_FLOOR:.3f} native_ok={NATIVE_OK}/{len(CONVERSION)}",
    evidence=str(CONVERSION_CSV),
)
ACCEPT.record(
    "MAT-04",
    "Every referenced map re-converts byte-identically from the script alone and the published set verifies against the drill digests",
    passed=REGENERATION_CLEAN and len(REGENERATION) == REGENERATION_IDENTICAL and len(PUBLISHED_TEXTURES) == len(REGENERATION),
    measured=f"identical={REGENERATION_IDENTICAL}/{len(REGENERATION)} across runs={REGENERATION_RUNS} published={len(PUBLISHED_TEXTURES)}",
    evidence=str(RUN.dir("figures") / "regeneration_drill.png"),
)
ACCEPT.record(
    "MAT-05",
    "The authored material library binds the converted maps through UsdShade and reaches the recovered mesh set",
    passed=(TEXTURES_BOUND > 0 or len(ASSIGNMENTS) == 0) and MESHES_REACHED > 0 and PUBLISHED_LIBRARY.exists() and LIBRARY_UNRESOLVED == 0 and LIBRARY_NAME_MATCHES > 0,
    measured=f"materials={len(TEXTURED_MATERIALS)} bindings={TEXTURES_BOUND} meshes={MESHES_REACHED} names_matching_source={LIBRARY_NAME_MATCHES} unresolved_assets={LIBRARY_UNRESOLVED}",
    evidence=str(TEXTURED_LIBRARY_LAYER),
)
ACCEPT.record(
    "MAT-06",
    "Every material family the target's measured-materials specification declares is authored from its named measured table with the derivation recorded on each prim",
    passed=len(MEASURED_FAMILIES) == (len(RESOLVED_FAMILIES) or len(FAMILY_SPECS)) and all(path.exists() for path in LAYER_PATHS.values()) and all(path.exists() for path in PUBLISHED_LAYERS.values()),
    measured=f"schema={MATERIALS_SPEC_SCHEMA} families={len(MEASURED_FAMILIES)}/{len(RESOLVED_FAMILIES) or len(FAMILY_SPECS)} layers={len(PUBLISHED_LAYERS)} tables={','.join(sorted(MEASURED_FAMILIES['table'].unique()))} brightest={MEASURED_FAMILIES.loc[MEASURED_FAMILIES['reflectance_at_reference'].idxmax(), 'material']}",
    evidence=str(MEASURED_LAYER),
)
ACCEPT.record(
    "MAT-07",
    "Every family's band coverage against the reference wavelength is measured and recorded, and any extrapolated table is named rather than hidden",
    passed=bool(MEASURED_FAMILIES["band_nm"].notna().all()) and MLI_LAYER.exists() and PUBLISHED_MLI.exists(),
    measured=f"families={len(MEASURED_FAMILIES)} extrapolated={int(MEASURED_FAMILIES['band_extrapolated'].sum())} extrapolated_names={','.join(MEASURED_FAMILIES.loc[MEASURED_FAMILIES['band_extrapolated'], 'material']) or 'none'}",
    evidence=str(MLI_LAYER),
)
ACCEPT.record(
    "MAT-08",
    "The material library meets its ratified size under the default prim with a table and a class recorded for every material, and the last material binds on the rebuilt hierarchy",
    passed=None if GEOMETRY_BLOCKER else (LIBRARY_AT_BAR and COMPOSE_AT_BAR and ANCHOR_BOUND > 0),
    measured=(
        f"materials={len(LIBRARY)}/{LIBRARY_SIZE_FLOOR} tables={int(LIBRARY['table'].nunique())} classes={int((LIBRARY['applies_to_class'] != '').sum())} anchor_meshes={ANCHOR_BOUND} bound_fraction={COMPOSE['verification']['bound_fraction']:.4f} measured_bound={COMPOSE['verification']['bound_by_kind'].get('measured', 0)}"
        if COMPOSE
        else f"library={len(LIBRARY)}/{LIBRARY_SIZE_FLOOR} at_bar={LIBRARY_AT_BAR}; binding unmeasured: geometry_rebuild_v1 absent ({GEOMETRY_BLOCKER or 'compose did not run'})"
    ),
    evidence=str(LIBRARY_JSON),
)
if MATERIALS_SPEC_SCHEMA == 2:
    ACCEPT.record(
        "MAT-09",
        "Every converted or generated normal map faces out of the surface, no reflection capture reaches a surface input, and no mesh of a specified class falls back to the textured library",
        passed=None if GEOMETRY_BLOCKER else (len(REJECTED_MAPS) == 0 or set(REJECTED_MAPS["reason"]) == {"reflection-environment capture wired to a surface input"}) and LIBRARY_FALLBACK_MESHES == 0 and bool((CONVERTED_NORMAL_TABLE.get("tilt_p99_deg", pd.Series(dtype=float)) < 90).all()) and bool((DETAIL_MAPS["tilt_p99_deg"] < 90).all()),
        measured=f"converted_normals={len(CONVERTED_NORMAL_TABLE)} detail_maps={len(DETAIL_MAPS)} reflection_captures_refused={len(REJECTED_MAPS)} library_fallback_meshes={LIBRARY_FALLBACK_MESHES}",
        evidence=str(TEXTURES_INTERFACE_DIR / "converted_normals.csv"),
    )

ACCEPTANCE_TABLE = ACCEPT.frame()
display(ACCEPTANCE_TABLE)
ACCEPTANCE_PATH = RUN.write_json(RUN.dir("reports") / "acceptance.json", ACCEPT.payload(), role="report")
stage.done("MEASURED" if ACCEPT.green else "FAILED", green=ACCEPT.green, **ACCEPT.counts)

# %% [markdown]
# ### 9.2 Acceptance Figure
#
# One view of where the stage stands, so the verdict is legible without reading the table.

# %%
# chart the acceptance verdict per criterion
stage = report.start("ACCEPTANCE FIGURE", criteria=len(ACCEPTANCE_TABLE))
palette = {"PASS": figures.ACCENT, "FAIL": "#ff6b6b", "BLOCKED": "#e5c07b"}
fig, ax = plt.subplots(figsize=(11, max(2.8, 0.62 * len(ACCEPTANCE_TABLE))))
ax.barh(ACCEPTANCE_TABLE["id"], [1] * len(ACCEPTANCE_TABLE), color=[palette[v] for v in ACCEPTANCE_TABLE["verdict"]])
for position, (_, criterion_row) in enumerate(ACCEPTANCE_TABLE.iterrows()):
    ax.text(0.02, position, f"{criterion_row['verdict']}  {criterion_row['measured'][:76]}", va="center", fontsize=8, color="#121212" if criterion_row["verdict"] == "PASS" else "#e8e8e8")
ax.set_xticks([])
ax.invert_yaxis()
ax.set_title(f"{EXPERIMENT} acceptance, {ACCEPT.counts['PASS']} pass, {ACCEPT.counts['FAIL']} fail, {ACCEPT.counts['BLOCKED']} blocked")
figures.publish(
    fig,
    RUN.dir("figures") / "acceptance.png",
    subject="verdict and measurement for every acceptance criterion of this stage",
    sidecar={"run_id": RUN.run_id, "green": ACCEPT.green, "counts": ACCEPT.counts, "criteria": ACCEPT.payload()["criteria"]},
    dpi=FIGURE_DPI,
)
stage.done("MEASURED", green=ACCEPT.green, **ACCEPT.counts)

# %% [markdown]
# ### 9.3 Published Interface
#
# The library record joins the layers already installed at the attempt interface, and every deployed copy is verified byte for byte against the run copy, because an edit that stays in a run directory changes nothing for anyone else.

# %%
# install the library record and verify every deployed interface artifact against its run copy
stage = report.start("PUBLISH", run_interface=RUN.dir("interface"), destination=INTERFACE_DIR, artifacts=5)
INTERFACE_DIR.mkdir(parents=True, exist_ok=True)
shutil.copy2(LIBRARY_JSON, INTERFACE_DIR / LIBRARY_JSON.name)
published_rows = []
for source, destination in (
    (LIBRARY_JSON, INTERFACE_DIR / LIBRARY_JSON.name),
    (TEXTURED_LIBRARY_LAYER, PUBLISHED_LIBRARY),
    (MEASURED_LAYER, PUBLISHED_MEASURED),
    (MLI_LAYER, PUBLISHED_MLI),
    (BUS_LAYER, PUBLISHED_BUS),
):
    # dual publish: the run interface copy is what a downstream Run.latest lookup reads, the attempt copy is what a reader opens
    run_copy = renderstage.publish_layer(source, RUN.dir("interface") / source.name)
    identical = run.sha256_file(source) == run.sha256_file(destination)
    published_rows.append({"artifact": destination.name, "run_copy": str(run_copy.relative_to(RUN.root)), "deployed_to": str(destination), "bytes": destination.stat().st_size, "identical": identical})
    stage.step(artifact=destination.name, identical=identical)
    if not identical:
        raise OSError(f"deployed copy differs from the run copy: {destination}")
PUBLISHED = pd.DataFrame(published_rows)
display(PUBLISHED)
stage.done("AUTHORED", published=len(PUBLISHED), all_identical=bool(PUBLISHED["identical"].all()), destination=INTERFACE_DIR)

# %% [markdown]
# ### 10.4 Run Manifest
#
# Every artifact this run wrote, with its sha256, so any number quoted anywhere traces to a file whose identity is recorded.

# %%
# write the artifact manifest and show what this run produced
stage = report.start("MANIFEST OUT", artifacts=len(RUN.artifacts))
MANIFEST_ROWS = pd.DataFrame(RUN.manifest_rows())
display(MANIFEST_ROWS)
MANIFEST_OUT = RUN.write_text(RUN.dir("reports") / "artifact_manifest.csv", MANIFEST_ROWS.to_csv(index=False), role="manifest", register=False)
stage.done("MEASURED", artifacts=len(MANIFEST_ROWS), total_kib=MANIFEST_ROWS["bytes"].sum() / 1024, manifest=MANIFEST_OUT.name)

# %% [markdown]
# ### 10.5 Compute Usage
#
# What the stage cost on this host, sampled throughout rather than estimated afterwards. Every section here is host-side audit, conversion and authoring work, so the CPU and RAM series carry the story and the GPU series should stay flat.

# %%
# stop sampling and plot what the notebook consumed
stage = report.start("COMPUTE", interval_s=TELEMETRY_INTERVAL_S)
TEL.set_phase("close-out")
COMPUTE = TEL.stop()
COMPUTE_PARQUET = TEL.write(RUN.dir("reports") / "compute_samples.parquet")
RUN.register(COMPUTE_PARQUET, role="telemetry")
if COMPUTE.empty:
    stage.done("SKIPPED", reason="the notebook completed inside one sampling interval so no sample was taken", interval_s=TELEMETRY_INTERVAL_S)
else:
    fig = figures.compute_plot(COMPUTE, title=f"Compute usage across {EXPERIMENT}, {len(COMPUTE)} samples at {TELEMETRY_INTERVAL_S:.0f} s")
    figures.publish(
        fig,
        RUN.dir("figures") / "compute_usage.png",
        subject="CPU, GPU utilisation and memory, RAM, disk and network across the whole notebook by phase",
        sidecar={"run_id": RUN.run_id, "samples": len(COMPUTE), "interval_s": TELEMETRY_INTERVAL_S, "peak_cpu_pct": float(COMPUTE["cpu_pct"].max()), "peak_ram_gib": float(COMPUTE["ram_used_gib"].max()), "peak_gpu_mib": TEL.peak_gpu_mib(), "phases": sorted(COMPUTE["phase"].astype(str).unique().tolist())},
        dpi=FIGURE_DPI,
    )
    display(COMPUTE.describe().loc[["mean", "max"]][["cpu_pct", "ram_used_gib", "gpu_util_pct", "gpu_mem_mib"]])
    stage.done("MEASURED", samples=len(COMPUTE), peak_cpu_pct=float(COMPUTE["cpu_pct"].max()), peak_ram_gib=float(COMPUTE["ram_used_gib"].max()), peak_gpu_mib=TEL.peak_gpu_mib())

# %% [markdown]
# #### Per-Stage Timing & NVTX Ranges
#
# The plot shows the shape of the stage; the tables carry the numbers a claim can cite. The phase table aggregates the telemetry samples by section into duration, CPU, GPU utilisation and peak VRAM. The NVTX table combines the named range statistics of any container step under this run; this stage launches none, so an empty table is the expected honest result rather than a defect.

# %%
# aggregate telemetry by phase and collect any NVTX range statistics under this run
stage = report.start("PERF TABLES", run_root=RUN.root)
PHASE_ROWS, NVTX_ROWS = 0, 0
if not COMPUTE.empty:
    PHASE_TABLE = perf.phase_table(COMPUTE)
    PHASE_ROWS = len(PHASE_TABLE)
    RUN.write_text(RUN.dir("reports") / "phase_compute.csv", PHASE_TABLE.to_csv(index=False), role="table")
    display(PHASE_TABLE)
NVTX_REPORTS = perf.find_nvtx_reports(RUN.root)
if NVTX_REPORTS:
    NVTX_TABLE = perf.nvtx_table(NVTX_REPORTS, run_root=RUN.root)
    NVTX_ROWS = len(NVTX_TABLE)
    RUN.write_text(RUN.dir("reports") / "nvtx_ranges.csv", NVTX_TABLE.to_csv(index=False), role="table")
    display(perf.nvtx_rollup(NVTX_TABLE))
stage.done("MEASURED" if PHASE_ROWS or NVTX_ROWS else "SKIPPED", phases=PHASE_ROWS, nvtx_rows=NVTX_ROWS, nvtx_reports=len(NVTX_REPORTS), reason="none" if PHASE_ROWS or NVTX_ROWS else "no telemetry samples and no container report exist under this run")

# %% [markdown]
# ### 10.6 Run Summary
#
# What is true now that was not before, the artifacts a reader should open first, and the verdict the downstream stages read.

# %%
# close the run with its identity, its verdict and the elapsed wall clock
ELAPSED_S = time.perf_counter() - NOTEBOOK_STARTED
SUMMARY = {
    **RUN.identity(),
    "run_mode": K.run_mode,
    "protocol": ATTEMPT["protocol"],
    "acceptance_green": ACCEPT.green,
    "acceptance_counts": ACCEPT.counts,
    "optics_tables": len(OPTICS),
    "optics_elements_grounded": sorted(GROUNDED_ELEMENTS),
    "optics_tables_short_of_band": BAND_GAPS,
    "solar_integrated_w_m2": TOTAL_IRRADIANCE,
    "starmaps": len(STARMAPS),
    "maps_inventoried": len(INVENTORY),
    "maps_converted": len(CONVERSION),
    "conversion_fidelity": CONVERSION_FIDELITY,
    "regeneration_identical": f"{REGENERATION_IDENTICAL}/{len(REGENERATION)}",
    "textures_published": len(PUBLISHED_TEXTURES),
    "textured_materials": len(TEXTURED_MATERIALS),
    "textures_bound": TEXTURES_BOUND,
    "meshes_reached": MESHES_REACHED,
    "measured_materials": len(LIBRARY),
    "library_at_bar": LIBRARY_AT_BAR,
    "compose_bound_fraction": COMPOSE["verification"]["bound_fraction"] if COMPOSE else None,
    "compose_blocker": GEOMETRY_BLOCKER or "none",
    "mlflow": TRACKER.state(),
    "artifacts": len(RUN.artifacts),
    "elapsed_s": round(ELAPSED_S, 1),
}
SUMMARY_PATH = RUN.write_json(RUN.dir("reports") / "run_summary.json", SUMMARY, role="report")
TRACKER.params({"run_id": RUN.run_id, "config_hash": CONFIG_HASH, "protocol_sha256": ATTEMPT["protocol_sha256"], "run_mode": K.run_mode})
TRACKER.metrics({"acceptance_pass": float(ACCEPT.counts["PASS"]), "acceptance_fail": float(ACCEPT.counts["FAIL"]), "acceptance_blocked": float(ACCEPT.counts["BLOCKED"]), "elapsed_s": float(ELAPSED_S)})
TRACKER.artifact(SUMMARY_PATH)
TRACKER.close("FINISHED" if ACCEPT.green else "FAILED")
display(pd.DataFrame([SUMMARY]).T.rename(columns={0: "value"}))
CLOSE_STATUS = "MEASURED" if ACCEPT.green else ("FAILED" if ACCEPT.counts["FAIL"] else "BLOCKED")
print(f"[{EXPERIMENT} done] status={CLOSE_STATUS} green={ACCEPT.green} artifacts={len(RUN.artifacts)} root={RUN.root} elapsed_s={ELAPSED_S:,.1f}", flush=True)

# %% [markdown]
# ### 10.7 Feeds Into
#
# `labels_and_zones_v1` composes this stage's textured library and measured material layers with the geometry stage's rebuilt hierarchy to author the labelled scene. `validation_renders_v1` renders the library under the calibrated environment, and `release_gate_v1` packages the layers, the published texture set and the library record, and measures the glare consistency of the release masks against the reflectances recorded here.
