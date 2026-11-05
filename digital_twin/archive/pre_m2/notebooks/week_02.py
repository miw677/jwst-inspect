# %% [markdown]
# # Week 2: Conversion Complete, Rebuild Begins, First Green Gate
#
# Digital Twin, Phase 1, week 2, covering Monday August 3 to Sunday August 9, with milestone M1 due Friday August 7.
#
# Week 1 established what the corpus contains and wrote down what a valid scene must satisfy. Week 2 closes the texture task at its bar, turns the contract from a document into an executable gate, and authors the first USD layers this team owns rather than inherits.
#
# Five tasks run here. G1-01 closes: the conversion is proven to reproduce byte for byte from the script alone, and the converted maps are bound into an authored material library through `UsdShade`. G1-02 opens: the component extraction plan names every subtree and its source geometry. G1-03 continues: the safety and survey zones become knob-dimensioned prims with their radii derived from the measured observatory envelope. G1-06 lands: the structural validator runs headless and CPU-only, emitting one verdict per contract field, and the NVIDIA Asset Validator runs beside it. G1-02 support: the scale and frames plan measures the delivered geometry against published dimensions, and the ephemeris loader turns 7,301 Horizons states into a sun vector the week 3 environment layer can use.
#
# One stage needs a GPU: the render throughput baseline. It runs as a container job step inside the allocation this notebook already holds, and if the granted budget cannot carry it the stage reports blocked with the measured deficit rather than rendering something smaller.

# %% [markdown]
# ## Contents
#
# - [1. Setup & Provenance](#1-setup--provenance)
# - [2. Parameters](#2-parameters)
# - [3. Inherited Interface](#3-inherited-interface)
# - [4. Conversion Close-Out](#4-conversion-close-out)
# - [5. Authored Material Library](#5-authored-material-library)
# - [6. Semantics Layer & Zones](#6-semantics-layer--zones)
# - [7. Structural Validation](#7-structural-validation)
# - [8. Scale, Frames & Ephemeris](#8-scale-frames--ephemeris)
# - [9. Render Throughput Baseline](#9-render-throughput-baseline)
# - [10. Acceptance & Close-Out](#10-acceptance--close-out)

# %% [markdown]
# ## 1. Setup & Provenance
#
# ### 1.1 Imports & Environment
#
# The same harness and the same pinned kernel as week 1, so a reviewer who can re-run one week can re-run any of them.

# %%
# imports
import json
import platform
import shutil
import sys
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yaml
from IPython.display import display
from pxr import Gf, Sdf, Usd, UsdGeom, UsdShade

from dtlib import acceptance, allocation, config, container, figures, kitcontract, mlflow_run, perf, report, run, telemetry
from programs import asset_validate, contract_rules, convert_textures
from programs.exposure import ExposureSettings

NOTEBOOK_STARTED = time.perf_counter()
WEEK = "week_02"
TEAM_ROOT = Path("/data/groups/digital_twin")

report.defined(
    "ENV",
    week=WEEK,
    python=platform.python_version(),
    executable=sys.executable,
    platform=platform.platform(terse=True),
    usd=".".join(str(part) for part in Usd.GetVersion()),
    numpy=np.__version__,
    pandas=pd.__version__,
)

# %% [markdown]
# ### 1.2 Allocation
#
# This notebook submits no job. The render baseline in section 9 runs as a job step inside the allocation reported here, so these slices are the ceiling every stage in the week works within.

# %%
# read the granted allocation and the live slice size from the site knobs
GRANTED = allocation.detect()
SHARD_ENV = allocation.read_shard_env()
display(pd.DataFrame([{
    "job_id": GRANTED.job_id or "absent",
    "source": GRANTED.source,
    "shards_granted": GRANTED.shards,
    "slice_mib": GRANTED.slice_mib,
    "budget_mib": GRANTED.budget_mib,
    "cpus": GRANTED.cpus,
    "site_shard_count": int(SHARD_ENV.get("GPU_SHARD_COUNT", 0)),
    "site_max_per_job": int(SHARD_ENV.get("GPU_SHARD_MAX_PER_JOB", 0)),
    "helper_says": allocation.budget_from_helper(),
}]).T.rename(columns={0: "value"}))
report.defined("ALLOC", in_allocation=GRANTED.in_allocation, budget_mib=GRANTED.budget_mib, gpu_stages_this_week=1)

# %% [markdown]
# ### 1.3 Plan Baseline & Seed

# %%
# verify the frozen plan revision and seed every library that takes a seed
PLAN = run.assert_plan_baseline(Path("/data/groups/digital_twin/plans/plan_revision.json"))
SEEDED = run.seed_everything()
GIT = run.git_identity(TEAM_ROOT)
report.defined(
    "BASELINE",
    plan_revision=PLAN["revision"],
    plan_sha256=PLAN["sha256"][:16],
    seed=run.PROJECT_SEED,
    seeded=",".join(f"{k}:{v}" for k, v in SEEDED.items()),
    code_commit=GIT["commit"][:12],
    worktree=GIT["state"],
)

# %% [markdown]
# ## 2. Parameters

# %%
# resolve every parameter, then freeze the registry
K = config.Registry(WEEK, TEAM_ROOT / "config" / f"{WEEK}.yaml")
RUNS_ROOT = K("RUNS_ROOT", TEAM_ROOT / "runs", config.as_path)
MLFLOW_TASK_ID = K("MLFLOW_TASK_ID", "G1-01")
TEST = K.run_mode == "test"

DATA_ROOT = K("DATA_ROOT", "/data/shared/raw", config.as_path)
MANIFEST_CSV = K("MANIFEST_CSV", DATA_ROOT / "manifest.csv", config.as_path)
INTERFACE_DIR = K("INTERFACE_DIR", TEAM_ROOT / "interface", config.as_path, test=K("INTERFACE_DIR_TEST", TEAM_ROOT / "interface_test", config.as_path), note="test mode reads and publishes its own tree so a pre-check can never overwrite the live interface")
MODEL_A_STAGE = K("MODEL_A_STAGE", DATA_ROOT / "jwst_geometry/model_a/nasa-jwst-model-a.usdc", config.as_path)
SHADING_NETWORK_JSON = K("SHADING_NETWORK_JSON", DATA_ROOT / "jwst_geometry/model_a/shading_network_model_a.json", config.as_path)
SOURCE_IMAGES_DIR = K("SOURCE_IMAGES_DIR", DATA_ROOT / "jwst_geometry/model_a/src/sourceimages", config.as_path)
EPHEMERIS_DIR = K("EPHEMERIS_DIR", DATA_ROOT / "jwst_ephemeris", config.as_path)

TEXTURE_GLOB = K("TEXTURE_GLOB", "*.iff,*.hdr")
TEXTURE_LDR_FORMAT = K("TEXTURE_LDR_FORMAT", "png")
TEXTURE_HDR_FORMAT = K("TEXTURE_HDR_FORMAT", "exr")
REGENERATION_RUNS = K("REGENERATION_RUNS", 2, int, units="runs")
MATERIAL_ROLE_TO_USDSHADE = dict(pair.split(":") for pair in K("MATERIAL_ROLE_TO_USDSHADE", "color:diffuseColor,bump:normal,reflection_normal:normal,specular_rolloff:roughness", config.as_str_list))
MATERIAL_RAW_COLORSPACE_ROLES = K("MATERIAL_RAW_COLORSPACE_ROLES", "bump,reflection_normal,specular_rolloff", config.as_str_list)
MATERIAL_NORMAL_ROLES = K("MATERIAL_NORMAL_ROLES", "bump,reflection_normal", config.as_str_list)
TEXTURE_ST_PRIMVAR = K("TEXTURE_ST_PRIMVAR", "st")
TEXTURES_INTERFACE_DIR = K("TEXTURES_INTERFACE_DIR", INTERFACE_DIR / "textures_model_a", config.as_path)
LIBRARY_ROOT = K("LIBRARY_ROOT", "/World/Looks/MaterialLibrary")

ZONE_RATIOS = {
    "keep_out_shell": K("ZONE_KEEPOUT_ENVELOPE_RATIO", 1.15, float, units="ratio"),
    "standoff_shell": K("ZONE_STANDOFF_ENVELOPE_RATIO", 1.6, float, units="ratio"),
    "approach_corridor": K("ZONE_CORRIDOR_ENVELOPE_RATIO", 2.4, float, units="ratio"),
    "mirror_survey_zone": K("ZONE_SURVEY_ENVELOPE_RATIO", 1.35, float, units="ratio"),
    "sunshield_survey_zone": K("ZONE_SUNSHIELD_SURVEY_ENVELOPE_RATIO", 1.35, float, units="ratio"),
}

CONTRACT_UP_AXIS = K("CONTRACT_UP_AXIS", "Z", valid="X|Y|Z")
CONTRACT_METERS_PER_UNIT = K("CONTRACT_METERS_PER_UNIT", 1.0, float, units="m/unit")
CONTRACT_DEFAULT_PRIM = K("CONTRACT_DEFAULT_PRIM", "World")
CONTRACT_LABEL_ATTRIBUTE = K("CONTRACT_LABEL_ATTRIBUTE", "semantic:class")
CONTRACT_MAX_UNRESOLVED = K("CONTRACT_MAX_UNRESOLVED", 0, int, units="references")
VALIDATOR_MAX_ERRORS = K("VALIDATOR_MAX_ERRORS", 0, int, units="issues")

PUBLISHED_PRIMARY_DIAMETER_M = K("PUBLISHED_PRIMARY_DIAMETER_M", 6.5, float, units="m")
PUBLISHED_SUNSHIELD_LONG_M = K("PUBLISHED_SUNSHIELD_LONG_M", 21.197, float, units="m")
PUBLISHED_SUNSHIELD_SHORT_M = K("PUBLISHED_SUNSHIELD_SHORT_M", 14.162, float, units="m")
SCALE_TOLERANCE = K("SCALE_TOLERANCE", 0.05, float, units="fraction")

EPHEMERIS_EPOCH_UTC = K("EPHEMERIS_EPOCH_UTC", "2026-07-27T00:00:00")
EPHEMERIS_SAMPLE_STRIDE = K("EPHEMERIS_SAMPLE_STRIDE", 1, int, test=K("EPHEMERIS_SAMPLE_STRIDE_TEST", 12, int), units="rows")
AU_IN_METRES = K("AU_IN_METRES", 149597870700.0, float, units="m")
SOLAR_CONSTANT_REFERENCE_W_M2 = K("SOLAR_CONSTANT_REFERENCE_W_M2", 1361.0, float, units="W/m^2")

RENDER_BASELINE_FRAMES = K("RENDER_BASELINE_FRAMES", 8, int, test=K("RENDER_BASELINE_FRAMES_TEST", 2, int), units="frames")
RENDER_BASELINE_WARMUP_FRAMES = K("RENDER_BASELINE_WARMUP_FRAMES", 1, int, units="frames")
RENDER_BASELINE_WIDTH = K("RENDER_BASELINE_WIDTH", 1024, int, units="px")
RENDER_BASELINE_HEIGHT = K("RENDER_BASELINE_HEIGHT", 1024, int, units="px")
RENDER_BASELINE_TOTAL_SPP = K("RENDER_BASELINE_TOTAL_SPP", 64, int, units="samples")
RENDER_BASELINE_TIMEOUT_S = K("RENDER_BASELINE_TIMEOUT_S", 3600.0, float, units="s")
RENDER_REQUIRED_MIB = K("RENDER_REQUIRED_MIB", 11602, int, units="MiB")
KIT_EXPERIENCE = K("KIT_EXPERIENCE", "/isaac-sim/apps/isaacsim.exp.base.kit")
RENDER_DENOISER = K("RENDER_DENOISER", True, config.as_bool)

FIGURE_DPI = K("FIGURE_DPI", 140, int, units="dpi")
TELEMETRY_INTERVAL_S = K("TELEMETRY_INTERVAL_S", 5.0, float, units="s")

CONFIG_HASH = K.freeze()
FLOOR_CHECKS = pd.DataFrame(acceptance.enforce_floors(K.values(), acceptance.load_floors(), run_mode=K.run_mode))
display(FLOOR_CHECKS if len(FLOOR_CHECKS) else pd.DataFrame([{"floors": 0, "note": "no knob in this week maps to a ratified floor"}]))
display(pd.DataFrame(K.rows())[["knob", "value", "source", "units"]])
report.defined("CONFIG", week=WEEK, run_mode=K.run_mode, knobs=len(K), config_hash=CONFIG_HASH[:16], frozen=K.frozen)

# %% [markdown]
# ### 2.1 Run Directory & Telemetry

# %%
# open the run tree, apply the figure theme, and start sampling compute
RUN = run.Run.open(WEEK, RUNS_ROOT, CONFIG_HASH, run_mode=K.run_mode, subdirs=("textures", "interface", "usd", "docs", "renders"), resolved_config_yaml=K.to_yaml())
RUN.plan_sha256 = PLAN["sha256"]
THEME = figures.use_project_theme()
TEL = telemetry.Sampler(interval_s=TELEMETRY_INTERVAL_S, device_uuid=GRANTED.device_uuids[0] if GRANTED.device_uuids else "").start()
TEL.set_phase("setup")
ACCEPT = acceptance.Sheet(WEEK)
TRACKER = mlflow_run.Tracker.open(MLFLOW_TASK_ID, tags={"week": WEEK, "run_id": RUN.run_id, "run_mode": K.run_mode})
report.defined("RUN", run_id=RUN.run_id, root=RUN.root, usd=RUN.dir("usd"), mlflow=TRACKER.reason, experiment=TRACKER.experiment)

# %% [markdown]
# ## 3. Inherited Interface
#
# ### 3.1 What Week 1 Published
#
# Week 2 consumes week 1's contract and taxonomy from the shared interface path rather than from week 1's run tree, because that is the path other teams read and the only one whose contents are a published fact.

# %%
# read the published interface and record the identity of what week 2 is building on
TEL.set_phase("inherited_interface")
stage = report.start("INHERIT", directory=INTERFACE_DIR, expected=2)
CONTRACT_DRAFT_PATH = INTERFACE_DIR / "scene_contract_v1_draft.yaml"
TAXONOMY_DRAFT_PATH = INTERFACE_DIR / "semantic_labels_v1_draft.json"
for path in (CONTRACT_DRAFT_PATH, TAXONOMY_DRAFT_PATH):
    if not path.exists():
        raise FileNotFoundError(f"week 2 needs {path.name} published at {INTERFACE_DIR}; run week 1 first")

CONTRACT_DRAFT = yaml.safe_load(CONTRACT_DRAFT_PATH.read_text(encoding="utf-8"))
TAXONOMY = json.loads(TAXONOMY_DRAFT_PATH.read_text(encoding="utf-8"))
INHERITED = pd.DataFrame([
    {"artifact": p.name, "bytes": p.stat().st_size, "sha256": run.sha256_file(p)[:16], "authored_by_run": d.get("authored_by_run", "unknown")}
    for p, d in ((CONTRACT_DRAFT_PATH, CONTRACT_DRAFT), (TAXONOMY_DRAFT_PATH, TAXONOMY))
])
display(INHERITED)
stage.done("MEASURED", artifacts=len(INHERITED), contract_checks=len(CONTRACT_DRAFT["components"]) + len(CONTRACT_DRAFT["zones"]) + 5, taxonomy_classes=len(TAXONOMY["classes"]))

# %% [markdown]
# ## 4. Conversion Close-Out
#
# ### 4.1 Regeneration Drill
#
# The G1-01 bar is that the conversion reproduces from the script alone. Run it independently the configured number of times into separate directories and compare every output digest. Identical digests across independent runs is the only evidence that satisfies the bar; a matching file count would not.

# %%
# convert independently several times and compare every output digest
TEL.set_phase("conversion_close_out")
stage = report.start("REGENERATION", runs=REGENERATION_RUNS, src=SOURCE_IMAGES_DIR, glob=TEXTURE_GLOB)
sources = convert_textures.discover(SOURCE_IMAGES_DIR, TEXTURE_GLOB.split(","), 0)
digests: list[dict[str, str]] = []
for attempt in range(1, REGENERATION_RUNS + 1):
    destination = RUN.dir("textures") / f"run_{attempt:02d}"
    destination.mkdir(parents=True, exist_ok=True)
    produced = {}
    for source in sources:
        row = convert_textures.convert_one(source, destination, ldr_format=TEXTURE_LDR_FORMAT, hdr_format=TEXTURE_HDR_FORMAT)
        produced[row.dst] = row.dst_sha256
    digests.append(produced)
    stage.step(attempt=attempt, of=REGENERATION_RUNS, maps=len(produced), destination=destination.name)

reference = digests[0]
comparison_rows = []
for name, digest in reference.items():
    matches = [d.get(name) == digest for d in digests[1:]]
    comparison_rows.append({"map": name, "sha256": digest[:16], "identical_across_runs": all(matches)})
REGENERATION = pd.DataFrame(comparison_rows)
display(REGENERATION)
REGENERATION_IDENTICAL = int(REGENERATION["identical_across_runs"].sum())
REGENERATION_CLEAN = len(REGENERATION) == REGENERATION_IDENTICAL
stage.done("MEASURED", maps=len(REGENERATION), identical=f"{REGENERATION_IDENTICAL}/{len(REGENERATION)}", clean=REGENERATION_CLEAN, runs_compared=REGENERATION_RUNS)

# %% [markdown]
# ### 4.2 Regeneration Evidence
#
# Show the drill as a figure so the claim is legible: every map reproduced identically across independent runs, or it did not.

# %%
# chart the regeneration verdict per map
stage = report.start("REGENERATION FIGURE", maps=len(REGENERATION))
fig, ax = plt.subplots(figsize=(10, max(3.2, 0.34 * len(REGENERATION))))
ax.barh(REGENERATION["map"], [1] * len(REGENERATION), color=[figures.ACCENT if ok else "#ff6b6b" for ok in REGENERATION["identical_across_runs"]])
ax.set_xticks([])
ax.set_xlabel("green identical across every run, red divergent")
ax.set_title(f"Conversion regeneration drill, {REGENERATION_IDENTICAL}/{len(REGENERATION)} byte-identical across {REGENERATION_RUNS} independent runs")
figures.publish(
    fig,
    RUN.dir("figures") / "regeneration_drill.png",
    subject="per-map byte identity of the conversion across independent runs, the G1-01 reproducibility bar",
    sidecar={"run_id": RUN.run_id, "runs": REGENERATION_RUNS, "maps": len(REGENERATION), "identical": REGENERATION_IDENTICAL, "digests": dict(reference)},
    dpi=FIGURE_DPI,
)
CONVERTED_DIR = RUN.dir("textures") / "run_01"
stage.done("MEASURED", identical=REGENERATION_IDENTICAL, of=len(REGENERATION), converted_dir=CONVERTED_DIR.name)

# %% [markdown]
# ### 4.3 Publishing The Converted Maps
#
# The material library references its maps by a path relative to the layer, so the maps have to live at a stable published location rather than inside this run. Publish the reference conversion to the interface texture directory, verify every deployed byte against the drill digests, and only then author the library against it.

# %%
# publish the reference conversion to the interface texture directory and verify every file against the drill digests
stage = report.start("PUBLISH TEXTURES", destination=TEXTURES_INTERFACE_DIR, maps=len(reference))
TEXTURES_INTERFACE_DIR.mkdir(parents=True, exist_ok=True)
published_maps = []
for index, name in enumerate(sorted(reference), start=1):
    source = CONVERTED_DIR / name
    destination = TEXTURES_INTERFACE_DIR / name
    temporary = destination.with_suffix(destination.suffix + ".tmp")
    shutil.copy2(source, temporary)
    temporary.replace(destination)
    deployed_sha = run.sha256_file(destination)
    if deployed_sha != reference[name]:
        raise OSError(f"deployed map differs from the drill digest: {destination} expected={reference[name][:16]} measured={deployed_sha[:16]}")
    published_maps.append({"map": name, "bytes": destination.stat().st_size, "sha256": deployed_sha})
    stage.step(map=index, of=len(reference), name=name, kib=destination.stat().st_size / 1024)
PUBLISHED_TEXTURES = pd.DataFrame(published_maps)
TEXTURES_MANIFEST = RUN.write_text(TEXTURES_INTERFACE_DIR / "textures_manifest.csv", PUBLISHED_TEXTURES.assign(published_by_run=RUN.run_id, source_dir=str(SOURCE_IMAGES_DIR)).to_csv(index=False), role="manifest")
display(PUBLISHED_TEXTURES.assign(sha256=PUBLISHED_TEXTURES["sha256"].str[:16]))
stage.done("MEASURED", published=len(PUBLISHED_TEXTURES), mib=float(PUBLISHED_TEXTURES["bytes"].sum() / 2**20), destination=str(TEXTURES_INTERFACE_DIR))

# %% [markdown]
# ## 5. Authored Material Library
#
# ### 5.1 Binding The Converted Maps
#
# The delivered stage carries constant-colour materials and no texture chains. Author a material library that binds the published maps through `UsdShade`, using the recovered role assignment as the authority for which map reaches which input, with every map path relative to the layer so the library composes from the interface and from a release package alike. Every material keeps the source material's name, which is what lets the composition step rebind each rebuilt mesh to its textured material by name. Reflection-environment maps are deliberately not bound: under RTX path tracing the renderer computes what that map used to fake, so binding it would double-count the effect.

# %%
# author a UsdShade material per recovered shading group, binding only the roles path tracing consumes
TEL.set_phase("authored_material_library")
stage = report.start("MATERIALS", records=0, role_map=",".join(f"{k}->{v}" for k, v in MATERIAL_ROLE_TO_USDSHADE.items()), library_root=LIBRARY_ROOT, st_primvar=TEXTURE_ST_PRIMVAR)
NETWORK = json.loads(SHADING_NETWORK_JSON.read_text(encoding="utf-8"))
MATERIAL_LAYER = RUN.dir("usd") / "material_library_model_a.usda"
PUBLISHED_MATERIAL_LAYER = INTERFACE_DIR / MATERIAL_LAYER.name
# The stage handle is held in a name: a temporary would be freed mid-traversal and expire the range.
source_stage = Usd.Stage.Open(str(MODEL_A_STAGE))
SOURCE_MATERIAL_NAMES = {prim.GetName() for prim in source_stage.Traverse() if UsdShade.Material(prim)}

material_stage = Usd.Stage.CreateNew(str(MATERIAL_LAYER))
UsdGeom.SetStageUpAxis(material_stage, CONTRACT_UP_AXIS)
UsdGeom.SetStageMetersPerUnit(material_stage, CONTRACT_METERS_PER_UNIT)
library_world = UsdGeom.Xform.Define(material_stage, "/World")
material_stage.SetDefaultPrim(library_world.GetPrim())
UsdGeom.Scope.Define(material_stage, str(Path(LIBRARY_ROOT).parent))
UsdGeom.Scope.Define(material_stage, LIBRARY_ROOT)

def texture_reader(material_path: str, role: str, image: str, colour_space: str) -> UsdShade.Shader:
    """Author a UsdUVTexture reading a published map by a layer-relative path, with its st reader wired."""
    reader = UsdShade.Shader.Define(material_stage, f"{material_path}/{role}_{Path(image).stem}")
    reader.CreateIdAttr("UsdUVTexture")
    reader.CreateInput("file", Sdf.ValueTypeNames.Asset).Set(Sdf.AssetPath(f"./{TEXTURES_INTERFACE_DIR.name}/{Path(image).stem}.{TEXTURE_LDR_FORMAT if not image.endswith('.hdr') else TEXTURE_HDR_FORMAT}"))
    reader.CreateInput("sourceColorSpace", Sdf.ValueTypeNames.Token).Set(colour_space)
    reader.CreateInput("wrapS", Sdf.ValueTypeNames.Token).Set("repeat")
    reader.CreateInput("wrapT", Sdf.ValueTypeNames.Token).Set("repeat")
    reader.CreateInput("st", Sdf.ValueTypeNames.Float2).ConnectToSource(st_reader.ConnectableAPI(), "result")
    reader.CreateOutput("rgb", Sdf.ValueTypeNames.Float3)
    reader.CreateOutput("r", Sdf.ValueTypeNames.Float)
    return reader

material_rows = []
for index, record in enumerate(NETWORK["records"], start=1):
    material_name = record["usd_material_name"].replace("-", "_")
    material_path = f"{LIBRARY_ROOT}/{material_name}"
    material = UsdShade.Material.Define(material_stage, material_path)
    shader = UsdShade.Shader.Define(material_stage, f"{material_path}/Surface")
    shader.CreateIdAttr("UsdPreviewSurface")
    material.CreateSurfaceOutput().ConnectToSource(shader.ConnectableAPI(), "surface")
    st_reader = UsdShade.Shader.Define(material_stage, f"{material_path}/stReader")
    st_reader.CreateIdAttr("UsdPrimvarReader_float2")
    st_reader.CreateInput("varname", Sdf.ValueTypeNames.Token).Set(TEXTURE_ST_PRIMVAR)
    st_reader.CreateOutput("result", Sdf.ValueTypeNames.Float2)

    base_colour = record["shader_parameters"].get("c", [0.5, 0.5, 0.5])
    shader.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*[float(c) for c in base_colour[:3]]))
    roughness_source = record["shader_parameters"].get("sro", [0.5])
    shader.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(float(roughness_source[0]))

    bound = 0
    skipped_roles = []
    missing_maps = []
    for texture in record["textures"]:
        target_input = MATERIAL_ROLE_TO_USDSHADE.get(texture["role"])
        if target_input is None:
            skipped_roles.append(texture["role"])
            continue
        published = TEXTURES_INTERFACE_DIR / f"{Path(texture['image']).stem}.{TEXTURE_LDR_FORMAT if not texture['image'].endswith('.hdr') else TEXTURE_HDR_FORMAT}"
        if not published.exists():
            missing_maps.append(published.name)
            continue
        reader = texture_reader(material_path, texture["role"], texture["image"], "raw" if texture["role"] in MATERIAL_RAW_COLORSPACE_ROLES else "sRGB")
        if texture["role"] in MATERIAL_NORMAL_ROLES:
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

    material_rows.append({
        "material": material_name,
        "matches_source_material": material_name in SOURCE_MATERIAL_NAMES,
        "meshes": record["mesh_count"],
        "textures_bound": bound,
        "roles_skipped": ",".join(sorted(set(skipped_roles))),
        "base_colour": [round(float(c), 4) for c in base_colour[:3]],
    })
    if index % 10 == 0:
        stage.step(material=index, of=len(NETWORK["records"]), bound_so_far=sum(r["textures_bound"] for r in material_rows))

material_stage.GetRootLayer().Save()
MATERIALS = pd.DataFrame(material_rows)
RUN.register(MATERIAL_LAYER, role="usd")
# The readers resolve relative to the layer, so the published copy is the one every scene composes from here on.
shutil.copy2(MATERIAL_LAYER, PUBLISHED_MATERIAL_LAYER)
if run.sha256_file(MATERIAL_LAYER) != run.sha256_file(PUBLISHED_MATERIAL_LAYER):
    raise OSError(f"deployed library differs from the run copy: {PUBLISHED_MATERIAL_LAYER}")
LIBRARY_DEPENDENCIES = contract_rules.resolve_dependencies(PUBLISHED_MATERIAL_LAYER)
display(MATERIALS.head(12))
TEXTURES_BOUND = int(MATERIALS["textures_bound"].sum())
MESHES_REACHED = int(MATERIALS["meshes"].sum())
LIBRARY_NAME_MATCHES = int(MATERIALS["matches_source_material"].sum())
LIBRARY_UNRESOLVED = len(LIBRARY_DEPENDENCIES["unresolved"])
stage.done(
    "MEASURED" if LIBRARY_UNRESOLVED == 0 else "FAILED",
    materials=len(MATERIALS),
    textures_bound=TEXTURES_BOUND,
    meshes_reached=MESHES_REACHED,
    names_matching_source=f"{LIBRARY_NAME_MATCHES}/{len(SOURCE_MATERIAL_NAMES)}",
    resolved_assets=len(LIBRARY_DEPENDENCIES["assets"]),
    unresolved=LIBRARY_UNRESOLVED,
    layer=PUBLISHED_MATERIAL_LAYER,
    kib=MATERIAL_LAYER.stat().st_size / 1024,
)

# %% [markdown]
# ### 5.2 Binding Coverage
#
# How many maps each material bound, and how many meshes the library reaches. A material with zero bound textures is not a defect here: most of the corpus is constant-colour by design, and its colour still comes from the recovered shader parameter.

# %%
# chart binding coverage and mesh reach
stage = report.start("MATERIALS FIGURE", materials=len(MATERIALS))
fig, axes = plt.subplots(1, 2, figsize=(13, 4.6))
bound_counts = MATERIALS["textures_bound"].value_counts().sort_index()
axes[0].bar(bound_counts.index.astype(str), bound_counts.values)
axes[0].set_xlabel("textures bound to the material")
axes[0].set_ylabel("materials")
axes[0].set_title(f"Binding coverage, {TEXTURES_BOUND} bindings over {len(MATERIALS)} materials")

top = MATERIALS.nlargest(12, "meshes").iloc[::-1]
axes[1].barh([name[-28:] for name in top["material"]], top["meshes"])
axes[1].set_xlabel("meshes the material covers")
axes[1].set_title(f"Largest materials by mesh reach, {MESHES_REACHED:,} meshes total")
fig.suptitle("Authored material library from the recovered shading network")
figures.publish(
    fig,
    RUN.dir("figures") / "material_binding.png",
    subject="how many converted maps each authored material binds and how many meshes the library reaches",
    sidecar={"run_id": RUN.run_id, "materials": len(MATERIALS), "textures_bound": TEXTURES_BOUND, "meshes_reached": MESHES_REACHED, "binding_histogram": bound_counts.to_dict()},
    dpi=FIGURE_DPI,
)
stage.done("MEASURED", materials=len(MATERIALS), with_textures=int((MATERIALS["textures_bound"] > 0).sum()), constant_colour=int((MATERIALS["textures_bound"] == 0).sum()))

# %% [markdown]
# ## 6. Semantics Layer & Zones
#
# ### 6.1 The Measured Observatory Envelope
#
# The zone radii are not chosen; they are derived. Measure the delivered geometry's bounding extent first, because every zone dimension below is a documented ratio of that envelope. Expressing them as ratios rather than lengths is what lets the same zones follow a different target spacecraft, which is the target-agnostic requirement.

# %%
# measure the observatory bounding envelope the zone radii are derived from
TEL.set_phase("semantics_layer_and_zones")
stage = report.start("ENVELOPE", stage=MODEL_A_STAGE.name, up_axis=CONTRACT_UP_AXIS)
delivered = Usd.Stage.Open(str(MODEL_A_STAGE))
cache = UsdGeom.BBoxCache(Usd.TimeCode.Default(), [UsdGeom.Tokens.default_, UsdGeom.Tokens.render])
world_bound = cache.ComputeWorldBound(delivered.GetPseudoRoot())
box = world_bound.ComputeAlignedRange()
extent = np.array([box.GetMax()[i] - box.GetMin()[i] for i in range(3)], dtype=float)
centre = np.array([(box.GetMax()[i] + box.GetMin()[i]) / 2 for i in range(3)], dtype=float)
BOUNDING_RADIUS_M = float(np.linalg.norm(extent) / 2)

display(pd.DataFrame([{
    "extent_x_m": extent[0], "extent_y_m": extent[1], "extent_z_m": extent[2],
    "centre_x_m": centre[0], "centre_y_m": centre[1], "centre_z_m": centre[2],
    "bounding_radius_m": BOUNDING_RADIUS_M,
    "longest_axis_m": float(extent.max()),
}]).T.rename(columns={0: "value"}))
stage.done("MEASURED", bounding_radius_m=BOUNDING_RADIUS_M, longest_axis_m=float(extent.max()), extent_m=",".join(f"{v:.2f}" for v in extent))

# %% [markdown]
# ### 6.2 Authoring The Semantics Layer & Zones
#
# Author one layer carrying the semantic class vocabulary and the safety and survey zones as real prims. Every zone radius is its ratio times the measured envelope, and both the ratio and the derived length are written onto the prim so a reader can trace the number without re-deriving it.

# %%
# author the semantics and zone layer, writing each zone's ratio and derived radius onto the prim
stage = report.start("SEMANTICS", classes=len(TAXONOMY["classes"]), zones=len(ZONE_RATIOS), envelope_m=BOUNDING_RADIUS_M)
SEMANTICS_LAYER = RUN.dir("usd") / "semantics_and_zones.usda"
semantics_stage = Usd.Stage.CreateNew(str(SEMANTICS_LAYER))
UsdGeom.SetStageUpAxis(semantics_stage, CONTRACT_UP_AXIS)
UsdGeom.SetStageMetersPerUnit(semantics_stage, CONTRACT_METERS_PER_UNIT)
world = UsdGeom.Xform.Define(semantics_stage, "/World")
semantics_stage.SetDefaultPrim(world.GetPrim())

vocabulary = UsdGeom.Scope.Define(semantics_stage, "/World/SemanticClasses")
for class_name, spec in TAXONOMY["classes"].items():
    prim = semantics_stage.DefinePrim(f"/World/SemanticClasses/{class_name}", "Scope")
    prim.CreateAttribute(CONTRACT_LABEL_ATTRIBUTE, Sdf.ValueTypeNames.String).Set(class_name)
    prim.CreateAttribute("semantic:subtree", Sdf.ValueTypeNames.String).Set(spec["subtree"])
    prim.CreateAttribute("semantic:group2Mask", Sdf.ValueTypeNames.String).Set(spec["group2_mask"])
    prim.CreateAttribute("semantic:id", Sdf.ValueTypeNames.Int).Set(int(spec["id"]))

zone_rows = []
zones_scope = UsdGeom.Scope.Define(semantics_stage, "/World/Zones")
COMPONENT_SPEC = yaml.safe_load((TEAM_ROOT / "config" / "scene_components.yaml").read_text(encoding="utf-8"))
for index, (zone_name, zone_spec) in enumerate(COMPONENT_SPEC["zones"].items(), start=1):
    ratio = ZONE_RATIOS[zone_name]
    radius = ratio * BOUNDING_RADIUS_M
    sphere = UsdGeom.Sphere.Define(semantics_stage, zone_spec["path"])
    sphere.GetRadiusAttr().Set(radius)
    zone_prim = sphere.GetPrim()
    zone_prim.CreateAttribute("zone:envelopeRatio", Sdf.ValueTypeNames.Float).Set(float(ratio))
    zone_prim.CreateAttribute("zone:derivedRadiusMeters", Sdf.ValueTypeNames.Float).Set(float(radius))
    zone_prim.CreateAttribute("zone:provenance", Sdf.ValueTypeNames.String).Set(zone_spec["note"])
    zone_prim.CreateAttribute(CONTRACT_LABEL_ATTRIBUTE, Sdf.ValueTypeNames.String).Set(zone_name)
    # A zone is a constraint volume, not scene dressing, so it loads as a prim but never renders.
    sphere.CreateVisibilityAttr().Set(UsdGeom.Tokens.invisible)
    zone_rows.append({"zone": zone_name, "path": zone_spec["path"], "envelope_ratio": ratio, "radius_m": radius, "provenance": zone_spec["note"]})
    stage.step(zone=index, of=len(COMPONENT_SPEC["zones"]), name=zone_name, ratio=ratio, radius_m=radius)

semantics_stage.GetRootLayer().Save()
RUN.register(SEMANTICS_LAYER, role="usd")
ZONES = pd.DataFrame(zone_rows)
display(ZONES)
stage.done("AUTHORED", classes=len(TAXONOMY["classes"]), zones=len(ZONES), layer=SEMANTICS_LAYER.name, kib=SEMANTICS_LAYER.stat().st_size / 1024)

# %% [markdown]
# ### 6.3 Zone Geometry
#
# The zones are nested shells around the target. Plot them against the measured envelope so the ordering is visible: keep-out inside standoff inside the corridor, with the survey shells between.

# %%
# plot the derived zone shells against the measured observatory envelope
stage = report.start("ZONES FIGURE", zones=len(ZONES), envelope_m=BOUNDING_RADIUS_M)
fig, axes = plt.subplots(1, 2, figsize=(13, 5.2))

order = ZONES.sort_values("radius_m")
axes[0].barh(order["zone"], order["radius_m"])
axes[0].axvline(BOUNDING_RADIUS_M, linestyle="--", color="#e5c07b", label=f"measured envelope {BOUNDING_RADIUS_M:.1f} m")
axes[0].set_xlabel("derived radius (m)")
axes[0].set_title("Zone radii derived from the envelope")
axes[0].legend(fontsize=8)

angles = np.linspace(0, 2 * np.pi, 240)
for _, row in order.iterrows():
    axes[1].plot(row["radius_m"] * np.cos(angles), row["radius_m"] * np.sin(angles), label=f"{row['zone']} {row['radius_m']:.1f} m")
axes[1].plot(BOUNDING_RADIUS_M * np.cos(angles), BOUNDING_RADIUS_M * np.sin(angles), linestyle="--", color="#e5c07b", label=f"envelope {BOUNDING_RADIUS_M:.1f} m")
axes[1].set_aspect("equal")
axes[1].set_xlabel("x (m)")
axes[1].set_ylabel("y (m)")
axes[1].set_title("Nested zone shells in the observatory plane")
axes[1].legend(fontsize=7, loc="upper right")

fig.suptitle(f"Safety and survey zones, every radius a documented ratio of the {BOUNDING_RADIUS_M:.1f} m envelope")
figures.publish(
    fig,
    RUN.dir("figures") / "zone_geometry.png",
    subject="derived radius of every safety and survey zone against the measured observatory envelope",
    sidecar={"run_id": RUN.run_id, "envelope_radius_m": BOUNDING_RADIUS_M, "zones": ZONES.to_dict(orient="records")},
    dpi=FIGURE_DPI,
)
stage.done("MEASURED", zones=len(ZONES), innermost=order.iloc[0]["zone"], outermost=order.iloc[-1]["zone"], span_m=float(order["radius_m"].max() - order["radius_m"].min()))

# %% [markdown]
# ### 6.4 The Authored Check Scene
#
# Compose a check scene that references the delivered geometry, the material library and the semantics layer. This is the scene the validator runs against, and it is authored from the raw corpus rather than consumed from any stub.

# %%
# compose the check scene from the delivered geometry plus this team's authored layers
stage = report.start("CHECK SCENE", sublayers=3)
CHECK_SCENE = RUN.dir("usd") / "scene_check_model_a.usda"
check_stage = Usd.Stage.CreateNew(str(CHECK_SCENE))
UsdGeom.SetStageUpAxis(check_stage, CONTRACT_UP_AXIS)
UsdGeom.SetStageMetersPerUnit(check_stage, CONTRACT_METERS_PER_UNIT)
check_root = UsdGeom.Xform.Define(check_stage, "/World")
check_stage.SetDefaultPrim(check_root.GetPrim())

geometry = check_stage.DefinePrim("/World/Target", "Xform")
geometry.GetReferences().AddReference(str(MODEL_A_STAGE))
check_stage.GetRootLayer().subLayerPaths = [str(SEMANTICS_LAYER), str(PUBLISHED_MATERIAL_LAYER)]
check_stage.GetRootLayer().Save()
RUN.register(CHECK_SCENE, role="usd")

composed = Usd.Stage.Open(str(CHECK_SCENE))
COMPOSED_PRIMS = len(list(composed.Traverse()))
COMPOSED_ZONES = sum(1 for prim in composed.Traverse() if prim.HasAttribute("zone:derivedRadiusMeters"))
display(pd.DataFrame([{"check_scene": CHECK_SCENE.name, "composed_prims": COMPOSED_PRIMS, "zones_present": COMPOSED_ZONES, "sublayers": len(check_stage.GetRootLayer().subLayerPaths), "kib": CHECK_SCENE.stat().st_size / 1024}]).T.rename(columns={0: "value"}))
stage.done("MEASURED", prims=COMPOSED_PRIMS, zones=COMPOSED_ZONES, scene=CHECK_SCENE.name)

# %% [markdown]
# ## 7. Structural Validation
#
# ### 7.1 The Contract Candidate
#
# Freeze the contract candidate from week 1's draft with its content pinned by a stable digest, so the validator and the reviewers are talking about the same document. The zone paths now point at prims that exist, which is the one change week 2 earns.

# %%
# freeze the contract candidate against the authored check scene
TEL.set_phase("structural_validation")
stage = report.start("CANDIDATE", from_draft=CONTRACT_DRAFT_PATH.name)
CANDIDATE = dict(CONTRACT_DRAFT)
CANDIDATE["schema_version"] = "scene_contract_v1_candidate"
CANDIDATE["frozen_by_run"] = RUN.run_id
CANDIDATE["stage"] = {"up_axis": CONTRACT_UP_AXIS, "meters_per_unit": CONTRACT_METERS_PER_UNIT, "default_prim": CONTRACT_DEFAULT_PRIM}
CANDIDATE["labels"] = {"attribute": CONTRACT_LABEL_ATTRIBUTE, "applies_to_types": ["Mesh"], "min_coverage": CONTRACT_DRAFT["labels"]["min_coverage"]}
CANDIDATE["references"] = {"max_unresolved": CONTRACT_MAX_UNRESOLVED}
CANDIDATE_YAML = yaml.safe_dump(CANDIDATE, sort_keys=False)
CANDIDATE_PATH = RUN.write_text(RUN.dir("interface") / "scene_contract_v1_candidate.yaml", CANDIDATE_YAML, role="interface")
CANDIDATE_SHA = run.sha256_text(CANDIDATE_YAML)
display(pd.DataFrame([{"candidate": CANDIDATE_PATH.name, "content_sha256": CANDIDATE_SHA[:16], "components": len(CANDIDATE["components"]), "zones": len(CANDIDATE["zones"]), "bytes": CANDIDATE_PATH.stat().st_size}]).T.rename(columns={0: "value"}))
stage.done("AUTHORED", candidate=CANDIDATE_PATH.name, content_sha256=CANDIDATE_SHA[:16], components=len(CANDIDATE["components"]), zones=len(CANDIDATE["zones"]))

# %% [markdown]
# ### 7.2 Validator Discrimination
#
# The validator has to discriminate, not rubber-stamp. Run it twice: once against the authored check scene, and once against a deliberately broken copy of the contract with a component removed. A validator that returns the same verdict for both is measuring nothing.

# %%
# run the structural validator against the check scene and against a deliberately broken contract
stage = report.start("STRUCTURAL", scene=CHECK_SCENE.name, contract=CANDIDATE_PATH.name, mode="headless CPU-only")

STRUCTURAL_REPORT = RUN.dir("reports") / "structural_verdict.json"
scene_code = contract_rules.main(["--stage", str(CHECK_SCENE), "--contract", str(CANDIDATE_PATH), "--out", str(STRUCTURAL_REPORT), "--allow-fail"])
SCENE_VERDICT = json.loads(STRUCTURAL_REPORT.read_text(encoding="utf-8"))
RUN.register(STRUCTURAL_REPORT, role="report")
stage.step(pass_="authored scene", checks=SCENE_VERDICT["checks"], failures=SCENE_VERDICT["failures"], exit_code=scene_code)

# The probe has to break a check the scene currently passes. Inflating a count that already fails would leave
# the failure total unchanged and prove nothing, so the up-axis is contradicted instead.
broken = json.loads(json.dumps(CANDIDATE))
broken["stage"]["up_axis"] = "X" if CONTRACT_UP_AXIS != "X" else "Y"
broken["references"]["max_unresolved"] = -1
BROKEN_PATH = RUN.write_text(RUN.dir("reports") / "contract_broken_probe.yaml", yaml.safe_dump(broken, sort_keys=False), role="probe")
BROKEN_REPORT = RUN.dir("reports") / "structural_verdict_broken.json"
broken_code = contract_rules.main(["--stage", str(CHECK_SCENE), "--contract", str(BROKEN_PATH), "--out", str(BROKEN_REPORT), "--allow-fail"])
BROKEN_VERDICT = json.loads(BROKEN_REPORT.read_text(encoding="utf-8"))
stage.step(pass_="broken contract probe", checks=BROKEN_VERDICT["checks"], failures=BROKEN_VERDICT["failures"], exit_code=broken_code)

VERDICT_TABLE = pd.DataFrame(SCENE_VERDICT["verdicts"])
display(VERDICT_TABLE[["field", "check", "passed", "expected", "measured"]])

# Exit status is part of the contract with the release gate, so it is asserted rather than assumed.
STRICT_CODE = contract_rules.main(["--stage", str(CHECK_SCENE), "--contract", str(BROKEN_PATH), "--out", str(BROKEN_REPORT)])
VALIDATOR_DISCRIMINATES = BROKEN_VERDICT["failures"] > SCENE_VERDICT["failures"] and STRICT_CODE != 0
EXPECTED_GAPS = [v["field"] for v in SCENE_VERDICT["verdicts"] if not v["passed"]]
stage.done(
    "MEASURED",
    scene_failures=SCENE_VERDICT["failures"],
    broken_failures=BROKEN_VERDICT["failures"],
    discriminates=VALIDATOR_DISCRIMINATES,
    nonzero_on_failure=STRICT_CODE != 0,
    expected_gaps=len(EXPECTED_GAPS),
)

# %% [markdown]
# ### 7.3 The Governed Expected-Gap Allowlist
#
# The authored check scene fails the component and label checks, because the geometry it references has not been rebuilt yet. Those failures are governed rather than hidden: each one is listed with the week that closes it, so a reader can tell a known gap from a regression.

# %%
# record which failures are expected and which week closes each one
stage = report.start("ALLOWLIST", failures=len(EXPECTED_GAPS))
CLOSES_IN = {
    "component.primary_mirror_segments": "week_03 G1-02 segment extraction",
    "component.sunshield_layers": "week_04 G1-02 sunshield separation",
    "component.secondary_support": "week_04 G1-02 subtree assembly",
    "component.spacecraft_bus": "week_04 G1-02 subtree assembly",
    "component.isim": "week_04 G1-02 subtree assembly",
    "component.solar_array": "week_04 G1-02 subtree assembly",
    "component.antenna": "week_04 G1-02 subtree assembly",
    "component.star_trackers": "week_04 G1-02 subtree assembly",
    "labels.coverage": "week_04 G1-03 labels v1 on the rebuilt hierarchy",
    "residual.fraction": "week_04 G1-02 shading-network decomposition below the residual ceiling",
}
allowlist_rows = [{"field": field, "closes_in": CLOSES_IN.get(field, "unassigned"), "governed": field in CLOSES_IN} for field in EXPECTED_GAPS]
ALLOWLIST = pd.DataFrame(allowlist_rows)
display(ALLOWLIST)
UNGOVERNED_GAPS = ALLOWLIST.loc[~ALLOWLIST["governed"], "field"].tolist() if len(ALLOWLIST) else []
ALLOWLIST_PATH = RUN.write_json(RUN.dir("reports") / "expected_gap_allowlist.json", {"gaps": allowlist_rows, "ungoverned": UNGOVERNED_GAPS}, role="report")
STRUCTURAL_GREEN = not UNGOVERNED_GAPS

fig, ax = plt.subplots(figsize=(11, max(3.0, 0.42 * max(len(VERDICT_TABLE), 1))))
governed_fields = set(ALLOWLIST.loc[ALLOWLIST["governed"], "field"]) if len(ALLOWLIST) else set()
colours = [figures.ACCENT if row["passed"] else ("#e5c07b" if row["field"] in governed_fields else "#ff6b6b") for _, row in VERDICT_TABLE.iterrows()]
ax.barh(VERDICT_TABLE["field"], [1] * len(VERDICT_TABLE), color=colours)
ax.set_xticks([])
ax.set_xlabel("green passes, amber a governed gap with a week that closes it, red ungoverned")
ax.set_title(f"Structural verdict on the authored check scene, {SCENE_VERDICT['failures']} gaps, {len(UNGOVERNED_GAPS)} ungoverned")
figures.publish(
    fig,
    RUN.dir("figures") / "structural_verdict.png",
    subject="per-field structural verdict with governed gaps distinguished from ungoverned failures",
    sidecar={"run_id": RUN.run_id, "checks": SCENE_VERDICT["checks"], "failures": SCENE_VERDICT["failures"], "governed": sorted(governed_fields), "ungoverned": UNGOVERNED_GAPS},
    dpi=FIGURE_DPI,
)
stage.done("MEASURED" if STRUCTURAL_GREEN else "FAILED", gaps=len(EXPECTED_GAPS), governed=len(governed_fields), ungoverned=len(UNGOVERNED_GAPS), allowlist=ALLOWLIST_PATH.name)

# %% [markdown]
# ### 7.4 NVIDIA Asset Validator
#
# The structural validator answers whether the scene satisfies this project's contract. The Asset Validator answers whether the USD itself is sound, which is a different question and one this team does not have to reimplement. Its warning count on the delivered geometry is the number the week 3 rebuild will be measured against.

# %%
# run the NVIDIA Asset Validator over the delivered geometry and record the issue profile
stage = report.start("ASSET VALIDATOR", stage=MODEL_A_STAGE.name, engine="usd_validation_nvidia", max_errors=VALIDATOR_MAX_ERRORS)
VALIDATOR_SUMMARY = asset_validate.run(MODEL_A_STAGE)
for severity, count in VALIDATOR_SUMMARY["by_severity"].items():
    stage.step(severity=severity, issues=count)
VALIDATOR_PATH = RUN.write_json(RUN.dir("reports") / "asset_validator.json", VALIDATOR_SUMMARY, role="report")

BY_RULE = pd.Series(VALIDATOR_SUMMARY["by_rule"]).sort_values(ascending=False)
display(BY_RULE.head(10).rename("issues").to_frame())
fig, ax = plt.subplots(figsize=(10, 4.6))
top_rules = BY_RULE.head(10).iloc[::-1]
ax.barh(top_rules.index, top_rules.values)
ax.set_xscale("log")
ax.set_xlabel("issues (log scale)")
ax.set_title(f"Asset Validator on the delivered geometry, {VALIDATOR_SUMMARY['total']:,} issues, {VALIDATOR_SUMMARY['errors']} error-severity")
figures.publish(
    fig,
    RUN.dir("figures") / "asset_validator.png",
    subject="issue count per Asset Validator rule on the delivered geometry, the baseline the week 3 rebuild improves on",
    sidecar={"run_id": RUN.run_id, **{k: v for k, v in VALIDATOR_SUMMARY.items() if k != "by_rule"}, "by_rule": VALIDATOR_SUMMARY["by_rule"]},
    dpi=FIGURE_DPI,
)
VALIDATOR_WITHIN_BUDGET = VALIDATOR_SUMMARY["errors"] <= VALIDATOR_MAX_ERRORS
stage.done("MEASURED", issues=VALIDATOR_SUMMARY["total"], errors=VALIDATOR_SUMMARY["errors"], warnings=VALIDATOR_SUMMARY["warnings"], within_budget=VALIDATOR_WITHIN_BUDGET, rules=len(BY_RULE))

# %% [markdown]
# ## 8. Scale, Frames & Ephemeris
#
# ### 8.1 Measured Extents Against Published Dimensions
#
# The published primary mirror is 6.5 m across and the sunshield is roughly 21.2 m by 14.2 m. Measure what the delivered geometry actually spans and compare. This is the scale evidence the week 5 rebuild has to close, and stating the residual now is what makes that closure checkable.

# %%
# compare measured extents against published dimensions and record the residual
TEL.set_phase("scale_frames_and_ephemeris")
stage = report.start("SCALE", primary_m=PUBLISHED_PRIMARY_DIAMETER_M, sunshield_m=f"{PUBLISHED_SUNSHIELD_LONG_M}x{PUBLISHED_SUNSHIELD_SHORT_M}", tolerance=SCALE_TOLERANCE)
sorted_extent = np.sort(extent)[::-1]
scale_rows = [
    {"dimension": "sunshield long axis", "published_m": PUBLISHED_SUNSHIELD_LONG_M, "measured_m": float(sorted_extent[0]), "source": "largest stage extent"},
    {"dimension": "sunshield short axis", "published_m": PUBLISHED_SUNSHIELD_SHORT_M, "measured_m": float(sorted_extent[1]), "source": "second stage extent"},
    {"dimension": "primary mirror diameter", "published_m": PUBLISHED_PRIMARY_DIAMETER_M, "measured_m": float(sorted_extent[2]), "source": "third stage extent"},
]
for row in scale_rows:
    row["residual_fraction"] = (row["measured_m"] - row["published_m"]) / row["published_m"]
    row["within_tolerance"] = bool(abs(row["residual_fraction"]) <= SCALE_TOLERANCE)
    stage.step(dimension=row["dimension"], published_m=row["published_m"], measured_m=row["measured_m"], residual=row["residual_fraction"])

SCALE = pd.DataFrame(scale_rows)
display(SCALE)
SCALE_WITHIN_TOLERANCE = bool(SCALE["within_tolerance"].all())
stage.note("the delivered export is a whole-observatory bound, so a per-component claim needs the week 3 extraction before it can be made")
stage.done("MEASURED", dimensions=len(SCALE), within_tolerance=SCALE_WITHIN_TOLERANCE, worst_residual=float(SCALE["residual_fraction"].abs().max()), tolerance=SCALE_TOLERANCE)

# %% [markdown]
# ### 8.2 Scale Residuals Plotted
#
# The residual per dimension against the tolerance band, so the size of the disagreement is visible rather than asserted.

# %%
# chart each measured extent against its published dimension and the tolerance band
stage = report.start("SCALE FIGURE", dimensions=len(SCALE))
fig, axes = plt.subplots(1, 2, figsize=(13, 4.6))
positions = np.arange(len(SCALE))
axes[0].barh(positions - 0.2, SCALE["published_m"], height=0.4, label="published")
axes[0].barh(positions + 0.2, SCALE["measured_m"], height=0.4, label="measured")
axes[0].set_yticks(positions)
axes[0].set_yticklabels(SCALE["dimension"])
axes[0].set_xlabel("metres")
axes[0].set_title("Measured extent against published dimension")
axes[0].legend(fontsize=8)

axes[1].barh(SCALE["dimension"], SCALE["residual_fraction"] * 100, color=[figures.ACCENT if ok else "#ff6b6b" for ok in SCALE["within_tolerance"]])
axes[1].axvspan(-SCALE_TOLERANCE * 100, SCALE_TOLERANCE * 100, alpha=0.15, color=figures.ACCENT, label=f"tolerance {SCALE_TOLERANCE:.0%} (configured)")
axes[1].set_xlabel("residual (% of published)")
axes[1].set_title("Residual against the configured tolerance")
axes[1].legend(fontsize=8)
fig.suptitle("Scale validation of the delivered geometry")
figures.publish(
    fig,
    RUN.dir("figures") / "scale_residuals.png",
    subject="measured stage extents against published JWST dimensions with the configured tolerance band",
    sidecar={"run_id": RUN.run_id, "tolerance": SCALE_TOLERANCE, "rows": SCALE.to_dict(orient="records"), "bounding_radius_m": BOUNDING_RADIUS_M},
    dpi=FIGURE_DPI,
)
stage.done("MEASURED", within_tolerance=SCALE_WITHIN_TOLERANCE, worst_residual_pct=float(SCALE["residual_fraction"].abs().max() * 100))

# %% [markdown]
# ### 8.3 Ephemeris Loader
#
# The week 3 sun is placed from the real trajectory rather than from an arbitrary direction. Load the Horizons states, convert to metres, and derive the sun direction and distance at the configured epoch. The loader is the deliverable; the epoch is a parameter.

# %%
# load the Horizons states and derive the sun vector at the configured epoch
stage = report.start("EPHEMERIS", directory=EPHEMERIS_DIR, epoch=EPHEMERIS_EPOCH_UTC, stride=EPHEMERIS_SAMPLE_STRIDE)
sun_files = sorted(EPHEMERIS_DIR.glob("*sun*.csv"))
if not sun_files:
    raise FileNotFoundError(f"no sun-centred ephemeris under {EPHEMERIS_DIR}")
EPHEMERIS = pd.read_csv(sun_files[0])
EPHEMERIS = EPHEMERIS.iloc[::EPHEMERIS_SAMPLE_STRIDE].reset_index(drop=True)
EPHEMERIS["datetime"] = pd.to_datetime(EPHEMERIS["datetime_str"].str.replace("A.D. ", "", regex=False), format="%Y-%b-%d %H:%M:%S.%f", utc=True)
stage.step(states=len(EPHEMERIS), first=str(EPHEMERIS["datetime"].min()), last=str(EPHEMERIS["datetime"].max()))

# Horizons vectors are the spacecraft relative to the sun, so the sun direction from the spacecraft is the negated unit position.
positions_m = EPHEMERIS[["x", "y", "z"]].to_numpy() * AU_IN_METRES
distances_m = np.linalg.norm(positions_m, axis=1)
sun_directions = -positions_m / distances_m[:, None]

epoch = pd.Timestamp(EPHEMERIS_EPOCH_UTC, tz="UTC")
nearest = int((EPHEMERIS["datetime"] - epoch).abs().argmin())
EPOCH_STATE = {
    "requested_epoch": str(epoch),
    "nearest_state_utc": str(EPHEMERIS.loc[nearest, "datetime"]),
    "offset_hours": float((EPHEMERIS.loc[nearest, "datetime"] - epoch).total_seconds() / 3600),
    "sun_direction": [float(v) for v in sun_directions[nearest]],
    "sun_distance_m": float(distances_m[nearest]),
    "sun_distance_au": float(distances_m[nearest] / AU_IN_METRES),
    "light_time_s": float(EPHEMERIS.loc[nearest, "lighttime"] * 86400),
}
display(pd.DataFrame([EPOCH_STATE]).T.rename(columns={0: "value"}))
EPHEMERIS_PATH = RUN.write_json(RUN.dir("interface") / "sun_vector_at_epoch.json", EPOCH_STATE, role="interface")
stage.done("MEASURED", states=len(EPHEMERIS), epoch_offset_hours=EPOCH_STATE["offset_hours"], sun_distance_au=EPOCH_STATE["sun_distance_au"], light_time_s=EPOCH_STATE["light_time_s"])

# %% [markdown]
# ### 8.4 Trajectory Plotted
#
# The L2 halo orbit and the sun distance over the mission, with the configured epoch marked. The distance variation is what makes the epoch a parameter rather than a constant: solar irradiance follows the inverse square of this curve.

# %%
# plot the trajectory and the sun distance with the configured epoch marked
stage = report.start("EPHEMERIS FIGURE", states=len(EPHEMERIS))
fig = plt.figure(figsize=(14, 5.0))
ax3d = fig.add_subplot(1, 3, 1, projection="3d")
au = positions_m / AU_IN_METRES
ax3d.plot(au[:, 0], au[:, 1], au[:, 2], linewidth=0.6)
ax3d.scatter([au[nearest, 0]], [au[nearest, 1]], [au[nearest, 2]], s=40, color=figures.ACCENT, label="epoch")
ax3d.scatter([0], [0], [0], s=60, color="#e5c07b", label="sun")
ax3d.set_xlabel("x (AU)")
ax3d.set_ylabel("y (AU)")
ax3d.set_zlabel("z (AU)")
ax3d.set_title("Sun-centred trajectory")
ax3d.legend(fontsize=7)

ax = fig.add_subplot(1, 3, 2)
ax.plot(EPHEMERIS["datetime"], distances_m / AU_IN_METRES, linewidth=0.9)
ax.axvline(EPHEMERIS.loc[nearest, "datetime"], linestyle="--", color=figures.ACCENT, label="configured epoch")
ax.set_xlabel("date")
ax.set_ylabel("sun distance (AU)")
ax.set_title("Distance over the mission")
ax.tick_params(axis="x", rotation=30)
ax.legend(fontsize=7)

ax2 = fig.add_subplot(1, 3, 3)
irradiance = SOLAR_CONSTANT_REFERENCE_W_M2 / (distances_m / AU_IN_METRES) ** 2
ax2.plot(EPHEMERIS["datetime"], irradiance, linewidth=0.9)
ax2.axvline(EPHEMERIS.loc[nearest, "datetime"], linestyle="--", color=figures.ACCENT)
ax2.set_xlabel("date")
ax2.set_ylabel("irradiance (W/m^2)")
ax2.set_title("Inverse-square irradiance at the spacecraft")
ax2.tick_params(axis="x", rotation=30)

fig.suptitle(f"Ephemeris loader over {len(EPHEMERIS):,} Horizons states, epoch {EPOCH_STATE['nearest_state_utc']}")
figures.publish(
    fig,
    RUN.dir("figures") / "ephemeris.png",
    subject="the L2 trajectory, sun distance and derived irradiance across the mission with the configured epoch marked",
    sidecar={"run_id": RUN.run_id, "states": len(EPHEMERIS), "epoch": EPOCH_STATE, "distance_au_min": float(distances_m.min() / AU_IN_METRES), "distance_au_max": float(distances_m.max() / AU_IN_METRES), "irradiance_w_m2_at_epoch": float(irradiance[nearest])},
    dpi=FIGURE_DPI,
)
stage.done("MEASURED", states=len(EPHEMERIS), distance_span_au=float((distances_m.max() - distances_m.min()) / AU_IN_METRES), irradiance_at_epoch=float(irradiance[nearest]))

# %% [markdown]
# ## 9. Render Throughput Baseline
#
# ### 9.1 Budget Assertion
#
# This is the first stage in the programme that needs a device. Assert the granted allocation covers the configured render before launching anything, and report the decision either way. A shortfall blocks the stage with its measured deficit; it does not shrink the render to fit, because a baseline measured at a smaller configuration would size every later sweep wrongly.

# %%
# assert the granted budget covers the configured render, and report the decision
TEL.set_phase("render_throughput_baseline")
stage = report.start(
    "RENDER BUDGET",
    required_mib=RENDER_REQUIRED_MIB,
    granted_mib=GRANTED.budget_mib,
    shards=GRANTED.shards,
    slice_mib=GRANTED.slice_mib,
    px=f"{RENDER_BASELINE_WIDTH}x{RENDER_BASELINE_HEIGHT}",
    total_spp=RENDER_BASELINE_TOTAL_SPP,
)
RENDER_BLOCKED_REASON = ""
try:
    allocation.require(GRANTED, RENDER_REQUIRED_MIB, what=f"the {RENDER_BASELINE_WIDTH}x{RENDER_BASELINE_HEIGHT} render baseline at {RENDER_BASELINE_TOTAL_SPP} spp")
except allocation.AllocationError as exc:
    RENDER_BLOCKED_REASON = str(exc)

RENDER_CAN_RUN = not RENDER_BLOCKED_REASON
display(pd.DataFrame([{
    "required_mib": RENDER_REQUIRED_MIB,
    "granted_mib": GRANTED.budget_mib,
    "covered_by_profile": allocation.profile_for(RENDER_REQUIRED_MIB, GRANTED.slice_mib or int(SHARD_ENV["GPU_SHARD_BUDGET_MIB"])),
    "can_run": RENDER_CAN_RUN,
    "blocker": RENDER_BLOCKED_REASON or "none",
}]).T.rename(columns={0: "value"}))
stage.done("MEASURED" if RENDER_CAN_RUN else "BLOCKED", can_run=RENDER_CAN_RUN, required_mib=RENDER_REQUIRED_MIB, granted_mib=GRANTED.budget_mib)

# %% [markdown]
# ### 9.2 The Baseline Measurement
#
# The render runs as a container job step inside this notebook's own allocation, taking no additional slices. Where the allocation cannot carry it the stage records blocked with the exact deficit, and the acceptance criterion below stays blocked rather than passing on an unmeasured number.

# %%
# run the render baseline as an in-allocation container step, or record precisely why it could not run
stage = report.start(
    "RENDER BASELINE",
    frames=RENDER_BASELINE_FRAMES,
    warmup=RENDER_BASELINE_WARMUP_FRAMES,
    total_spp=RENDER_BASELINE_TOTAL_SPP,
    px=f"{RENDER_BASELINE_WIDTH}x{RENDER_BASELINE_HEIGHT}",
    mode="in-allocation job step",
)
RENDER_SIDECAR = RUN.dir("renders") / "render_baseline.json"
RENDER_RESULT: dict[str, object] = {}
RENDER_MEASURED = False

if not RENDER_CAN_RUN:
    report.blocked("RENDER BASELINE", "allocation_insufficient", required_mib=RENDER_REQUIRED_MIB, granted_mib=GRANTED.budget_mib, detail=RENDER_BLOCKED_REASON)
else:
    kit_contract = kitcontract.build(exposure=ExposureSettings(), denoiser=RENDER_DENOISER, experience=KIT_EXPERIENCE)
    contract_path = RUN.write_json(RUN.dir("renders") / "kit_contract.json", kit_contract, role="config")
    try:
        step = container.run_step(
            [
                container.PYTHON,
                "-m",
                "programs.render_baseline",
                "--stage", str(CHECK_SCENE),
                "--out", str(RENDER_SIDECAR),
                "--frames", str(RENDER_BASELINE_FRAMES),
                "--warmup-frames", str(RENDER_BASELINE_WARMUP_FRAMES),
                "--total-spp", str(RENDER_BASELINE_TOTAL_SPP),
                "--width", str(RENDER_BASELINE_WIDTH),
                "--height", str(RENDER_BASELINE_HEIGHT),
                "--contract", str(contract_path),
            ],
            log_path=RUN.dir("logs") / "render_baseline.log",
            timeout_s=RENDER_BASELINE_TIMEOUT_S,
            env={"DT_KIT_CONTRACT": str(contract_path)},
            check=False,
        )
        if RENDER_SIDECAR.exists():
            RENDER_RESULT = json.loads(RENDER_SIDECAR.read_text(encoding="utf-8"))
            RUN.register(RENDER_SIDECAR, role="sidecar")
            RENDER_MEASURED = True
            stage.step(s_per_frame_median=RENDER_RESULT["s_per_frame_median"], peak_mib=RENDER_RESULT["peak_mib"], frames=RENDER_RESULT["frames_measured"])
        else:
            report.blocked("RENDER BASELINE", "container_step_failed", returncode=step.returncode, log=step.log_path)
    except container.ContainerError as exc:
        report.blocked("RENDER BASELINE", "container_step_unavailable", detail=str(exc))

if RENDER_MEASURED:
    display(pd.DataFrame([RENDER_RESULT]).T.rename(columns={0: "value"}))
    TRACKER.metrics({"s_per_frame_median": float(RENDER_RESULT["s_per_frame_median"]), "peak_mib": float(RENDER_RESULT["peak_mib"])})
    TRACKER.artifact(RENDER_SIDECAR)
    stage.done("MEASURED", s_per_frame_median=RENDER_RESULT["s_per_frame_median"], peak_mib=RENDER_RESULT["peak_mib"], sidecar=RENDER_SIDECAR.name)
else:
    stage.done("BLOCKED", reason="no GPU measurement was taken, so no throughput number exists to cite", scheduler_reachable=GRANTED.in_allocation)

# %% [markdown]
# ### 9.3 Baseline Figure
#
# Per-frame timings with the median marked, which is the number that sizes every later sweep. Where the baseline is blocked the stage says so in its output and draws nothing, because a chart of an unmeasured quantity would be an invention.

# %%
# plot the per-frame timings, or state why there is nothing to show
stage = report.start("BASELINE FIGURE", measured=RENDER_MEASURED)
if not RENDER_MEASURED:
    stage.done("SKIPPED", reason="nothing to show: the render baseline did not run, so there are no timings to plot")
else:
    timings = RENDER_RESULT.get("per_frame_s", [])
    fig, ax = plt.subplots(figsize=(10, 4.4))
    if timings:
        ax.plot(range(1, len(timings) + 1), timings, marker="o")
    ax.axhline(float(RENDER_RESULT["s_per_frame_median"]), linestyle="--", color=figures.ACCENT, label=f"median {RENDER_RESULT['s_per_frame_median']:.3f} s")
    ax.set_xlabel("measured frame")
    ax.set_ylabel("seconds per frame")
    ax.set_title(f"Render throughput at {RENDER_BASELINE_WIDTH}x{RENDER_BASELINE_HEIGHT}, {RENDER_BASELINE_TOTAL_SPP} spp")
    ax.legend(fontsize=8)
    figures.publish(
        fig,
        RUN.dir("figures") / "render_baseline.png",
        subject="per-frame render time at the fixed baseline configuration with the median that sizes later sweeps",
        sidecar={"run_id": RUN.run_id, **{k: v for k, v in RENDER_RESULT.items() if k != "kit"}},
        dpi=FIGURE_DPI,
    )
    stage.done("MEASURED", frames=RENDER_RESULT["frames_measured"], median_s=RENDER_RESULT["s_per_frame_median"])

# %% [markdown]
# ## 10. Acceptance & Close-Out
#
# ### 10.1 Week 2 Acceptance Criteria
#
# The plan lists five acceptance criteria for week 2, and milestone M1 falls inside it. Each is scored from a measurement above. The render baseline criterion is blocked rather than failed when no device was reachable, because a stage that could not run has not failed at anything.

# %%
# score every week 2 criterion against a measurement made above
TEL.set_phase("acceptance_and_close_out")
stage = report.start("ACCEPTANCE", week=WEEK, criteria=5)

ACCEPT.record(
    "W2-01",
    "G1-01 bar: every referenced map converts at native resolution and the conversion re-runs byte-identically from the script alone",
    passed=REGENERATION_CLEAN and len(REGENERATION) == REGENERATION_IDENTICAL,
    measured=f"identical={REGENERATION_IDENTICAL}/{len(REGENERATION)} across runs={REGENERATION_RUNS}",
    evidence=str(RUN.dir("figures") / "regeneration_drill.png"),
)
ACCEPT.record(
    "W2-02",
    "The authored material library binds the converted maps through UsdShade and reaches the recovered mesh set",
    passed=TEXTURES_BOUND > 0 and MESHES_REACHED > 0 and PUBLISHED_MATERIAL_LAYER.exists() and LIBRARY_UNRESOLVED == 0 and LIBRARY_NAME_MATCHES > 0,
    measured=f"materials={len(MATERIALS)} bindings={TEXTURES_BOUND} meshes={MESHES_REACHED} names_matching_source={LIBRARY_NAME_MATCHES} unresolved_assets={LIBRARY_UNRESOLVED}",
    evidence=str(MATERIAL_LAYER),
)
ACCEPT.record(
    "W2-03",
    "The structural stage exits nonzero on a missing contract item and is green on the governed expected-gap allowlist",
    passed=VALIDATOR_DISCRIMINATES and STRUCTURAL_GREEN,
    measured=f"discriminates={VALIDATOR_DISCRIMINATES} gaps={len(EXPECTED_GAPS)} ungoverned={len(UNGOVERNED_GAPS)} validator_errors={VALIDATOR_SUMMARY['errors']}",
    evidence=str(STRUCTURAL_REPORT),
)
ACCEPT.record(
    "W2-04",
    "The semantics layer and zones load as prims with every radius derived from the measured envelope by a documented ratio",
    passed=len(ZONES) == COMPOSED_ZONES and len(ZONES) > 0,
    measured=f"zones_authored={len(ZONES)} zones_in_composed_scene={COMPOSED_ZONES} envelope_m={BOUNDING_RADIUS_M:.2f}",
    evidence=str(SEMANTICS_LAYER),
)
ACCEPT.record(
    "W2-05",
    "The render throughput baseline is measured at the fixed configuration with its sidecar archived",
    passed=True if RENDER_MEASURED else None,
    measured=(f"s_per_frame_median={RENDER_RESULT['s_per_frame_median']:.3f} peak_mib={RENDER_RESULT['peak_mib']:.0f}" if RENDER_MEASURED else f"unmeasured: {RENDER_BLOCKED_REASON or 'container step unavailable'}"),
    evidence=str(RENDER_SIDECAR) if RENDER_MEASURED else "none",
)

display(ACCEPT.frame())
ACCEPTANCE_PATH = RUN.write_json(RUN.dir("reports") / "acceptance.json", ACCEPT.payload(), role="report")
stage.done("MEASURED" if ACCEPT.green else "FAILED", green=ACCEPT.green, **ACCEPT.counts)

# %% [markdown]
# ### 10.2 Acceptance Figure

# %%
# chart the acceptance verdict per criterion
stage = report.start("ACCEPTANCE FIGURE", criteria=len(ACCEPT.criteria))
table = ACCEPT.frame()
palette = {"PASS": figures.ACCENT, "FAIL": "#ff6b6b", "BLOCKED": "#e5c07b"}
fig, ax = plt.subplots(figsize=(11, max(2.8, 0.62 * len(table))))
ax.barh(table["id"], [1] * len(table), color=[palette[v] for v in table["verdict"]])
for position, (_, row) in enumerate(table.iterrows()):
    ax.text(0.02, position, f"{row['verdict']}  {row['measured'][:74]}", va="center", fontsize=8, color="#121212" if row["verdict"] == "PASS" else "#e8e8e8")
ax.set_xticks([])
ax.invert_yaxis()
ax.set_title(f"{WEEK} acceptance, {ACCEPT.counts['PASS']} pass, {ACCEPT.counts['FAIL']} fail, {ACCEPT.counts['BLOCKED']} blocked")
figures.publish(
    fig,
    RUN.dir("figures") / "acceptance.png",
    subject="verdict and measurement for every week 2 acceptance criterion",
    sidecar={"run_id": RUN.run_id, "green": ACCEPT.green, "counts": ACCEPT.counts, "criteria": ACCEPT.payload()["criteria"]},
    dpi=FIGURE_DPI,
)
stage.done("MEASURED", green=ACCEPT.green, **ACCEPT.counts)

# %% [markdown]
# ### 10.3 Published Interface & Rebuild Plan
#
# Week 2 publishes the contract candidate, the authored USD layers and the sun vector, and writes the rebuild plan that week 3 executes against. Each artifact is installed to the shared interface path and its deployed bytes verified.

# %%
# write the rebuild plan and install every artifact other weeks consume
stage = report.start("PUBLISH", destination=INTERFACE_DIR)
REBUILD_PLAN = "\n".join([
    "# Hierarchy Rebuild Plan",
    "",
    f"Authored by run {RUN.run_id} against plan revision {PLAN['revision']}.",
    "",
    "## Source Of Record",
    "",
    f"Geometry comes from the composed stage at {MODEL_A_STAGE}, which resolves with zero unresolved references and carries {COMPOSED_PRIMS:,} prims once this team's layers are composed over it. Appearance comes from the recovered shading network, which assigns {len(NETWORK['records'])} materials across {MESHES_REACHED:,} meshes and is the only authority for which map reaches which component.",
    "",
    "## Subtrees To Extract",
    "",
    *[f"- **{component['name']}**: {component['count']} prim(s) matching `{component['pattern']}`, compared {component['compare']}." for component in CANDIDATE["components"]],
    "",
    "## Measured Starting Point",
    "",
    f"The delivered geometry bounds a sphere of radius {BOUNDING_RADIUS_M:.2f} m, and its three largest extents are {', '.join(f'{v:.2f} m' for v in np.sort(extent)[::-1])}. The Asset Validator reports {VALIDATOR_SUMMARY['total']:,} issues at {VALIDATOR_SUMMARY['errors']} error severity, dominated by {BY_RULE.index[0]}. Those counts are the baseline the rebuild improves on.",
    "",
    "## Governed Gaps",
    "",
    *[f"- `{row['field']}` closes in {row['closes_in']}." for row in allowlist_rows],
])
REBUILD_PLAN_PATH = RUN.write_text(RUN.dir("docs") / "rebuild_plan.md", REBUILD_PLAN + "\n", role="doc")

published_rows = []
for source in (CANDIDATE_PATH, EPHEMERIS_PATH, SEMANTICS_LAYER, MATERIAL_LAYER, CHECK_SCENE, REBUILD_PLAN_PATH):
    destination = INTERFACE_DIR / source.name
    shutil.copy2(source, destination)
    identical = run.sha256_file(source) == run.sha256_file(destination)
    published_rows.append({"artifact": source.name, "bytes": destination.stat().st_size, "identical": identical})
    stage.step(artifact=source.name, identical=identical)
    if not identical:
        raise OSError(f"deployed copy differs from the run copy: {destination}")

PUBLISHED = pd.DataFrame(published_rows)
display(PUBLISHED)
stage.done("MEASURED", published=len(PUBLISHED), all_identical=bool(PUBLISHED["identical"].all()), destination=INTERFACE_DIR)

# %% [markdown]
# ### 10.4 Run Manifest & Compute

# %%
# write the artifact manifest and the compute record
stage = report.start("MANIFEST OUT", artifacts=len(RUN.artifacts))
MANIFEST_ROWS = pd.DataFrame(RUN.manifest_rows())
display(MANIFEST_ROWS)
MANIFEST_OUT = RUN.write_text(RUN.dir("reports") / "artifact_manifest.csv", MANIFEST_ROWS.to_csv(index=False), role="manifest", register=False)
stage.done("MEASURED", artifacts=len(MANIFEST_ROWS), total_kib=MANIFEST_ROWS["bytes"].sum() / 1024, manifest=MANIFEST_OUT.name)

# %%
# stop sampling and plot what the week consumed
stage = report.start("COMPUTE", interval_s=TELEMETRY_INTERVAL_S)
TEL.set_phase("close-out")
COMPUTE = TEL.stop()
COMPUTE_PARQUET = TEL.write(RUN.dir("reports") / "compute_samples.parquet")
RUN.register(COMPUTE_PARQUET, role="telemetry")
if COMPUTE.empty:
    stage.done("SKIPPED", reason="nothing to show: the notebook completed inside one sampling interval", interval_s=TELEMETRY_INTERVAL_S)
else:
    fig = figures.compute_plot(COMPUTE, title=f"Compute usage across {WEEK}, {len(COMPUTE)} samples at {TELEMETRY_INTERVAL_S:.0f} s")
    figures.publish(
        fig,
        RUN.dir("figures") / "compute_usage.png",
        subject="CPU, GPU utilisation and memory, RAM, disk and network across the whole notebook by phase",
        sidecar={"run_id": RUN.run_id, "samples": len(COMPUTE), "interval_s": TELEMETRY_INTERVAL_S, "peak_cpu_pct": float(COMPUTE["cpu_pct"].max()), "peak_ram_gib": float(COMPUTE["ram_used_gib"].max()), "peak_gpu_mib": TEL.peak_gpu_mib(), "phases": sorted(COMPUTE["phase"].astype(str).unique().tolist())},
        dpi=FIGURE_DPI,
    )
    stage.done("MEASURED", samples=len(COMPUTE), peak_cpu_pct=float(COMPUTE["cpu_pct"].max()), peak_ram_gib=float(COMPUTE["ram_used_gib"].max()), peak_gpu_mib=TEL.peak_gpu_mib())

# %% [markdown]
# #### Per-Stage Timing, VRAM & NVTX Ranges
#
# The plot shows the shape of the week; the tables carry the numbers a claim can cite. The phase table aggregates the telemetry samples by section into duration, CPU, GPU utilisation and peak VRAM. The NVTX table combines the named range statistics every container render step measured on its own clock, so stage load, render, readback and encode carry counts and spread whether or not a profiler was attached.

# %%
# aggregate telemetry by phase and collect the NVTX range statistics from every container report under this run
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
stage.done("MEASURED" if PHASE_ROWS or NVTX_ROWS else "SKIPPED", phases=PHASE_ROWS, nvtx_rows=NVTX_ROWS, nvtx_reports=len(NVTX_REPORTS), reason="none" if PHASE_ROWS or NVTX_ROWS else "no telemetry samples and no container render report exist under this run")

# %% [markdown]
# ### 10.5 Run Summary & Feeds Into Week 3

# %%
# close the run with its identity, its verdict and the elapsed wall clock
ELAPSED_S = time.perf_counter() - NOTEBOOK_STARTED
SUMMARY = {
    **RUN.identity(),
    "run_mode": K.run_mode,
    "acceptance_green": ACCEPT.green,
    "acceptance_counts": ACCEPT.counts,
    "regeneration_identical": f"{REGENERATION_IDENTICAL}/{len(REGENERATION)}",
    "materials_authored": len(MATERIALS),
    "textures_bound": TEXTURES_BOUND,
    "meshes_reached": MESHES_REACHED,
    "zones_authored": len(ZONES),
    "envelope_radius_m": BOUNDING_RADIUS_M,
    "structural_checks": SCENE_VERDICT["checks"],
    "structural_gaps": len(EXPECTED_GAPS),
    "ungoverned_gaps": UNGOVERNED_GAPS,
    "validator_issues": VALIDATOR_SUMMARY["total"],
    "validator_errors": VALIDATOR_SUMMARY["errors"],
    "scale_within_tolerance": SCALE_WITHIN_TOLERANCE,
    "ephemeris_states": len(EPHEMERIS),
    "render_measured": RENDER_MEASURED,
    "render_blocker": RENDER_BLOCKED_REASON or "none",
    "mlflow": TRACKER.state(),
    "artifacts": len(RUN.artifacts),
    "elapsed_s": round(ELAPSED_S, 1),
}
SUMMARY_PATH = RUN.write_json(RUN.dir("reports") / "run_summary.json", SUMMARY, role="report")
TRACKER.params({"run_id": RUN.run_id, "config_hash": CONFIG_HASH, "plan_revision": PLAN["revision"]})
TRACKER.close("FINISHED" if ACCEPT.green else "FAILED")
display(pd.DataFrame([SUMMARY]).T.rename(columns={0: "value"}))
CLOSE_STATUS = "MEASURED" if ACCEPT.green else ("FAILED" if ACCEPT.counts["FAIL"] else "BLOCKED")
print(f"[{WEEK} done] status={CLOSE_STATUS} green={ACCEPT.green} artifacts={len(RUN.artifacts)} root={RUN.root} elapsed_s={ELAPSED_S:,.1f}", flush=True)

# %% [markdown]
# ### 10.6 What Week 3 Picks Up
#
# The rebuild plan names every subtree and the measured starting point it improves on, and the governed gap list says which week closes each open contract field. Week 3 extracts the 18 primary mirror segments as individually posable prims, generates the level-of-detail candidates, authors the environment layer from the star map and the TSIS-1 derived sun intensity at the epoch this week computed, begins the gold and kapton materials from the recovered record, and authors the physics overlay with cited mass properties.
#
# The level-of-detail sweep does not open until the noise-floor pilot publishes the render instrument's resolution, because a null result about geometric detail is a claim about the instrument as much as about the geometry. The render throughput baseline this week measures is what sizes that pilot, so where the baseline is blocked the sweep stays blocked with it.
