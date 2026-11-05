# %% [markdown]
# # Physics Overlay V1
#
# Inspector physics study, experiment physics_overlay_v1, adapting the proven physics lanes of the frozen weeks 3, 5 and 6 under the study identity scheme.
#
# Three lanes run here. The collider overlay gives every active mesh of the upstream labelled scene a collision approximation chosen per class from levels whose fidelity is measured against the mesh's own volume, and records the device the physics scene is configured for. The cited per-element mass budget distributes across each group's meshes by hull-volume share with hull-integrated group inertia, so nothing rides on an invented per-part number. A PhysX episode then drives a dynamic inspector against the authored colliders with an OmniPVD trace, and its flight gate holds zero keep-out entries, speed under the limit, a live raycast hit and a contact event.
#
# The upstream is the labels_and_zones_v1 run: its composed labelled scene receives the overlay and its zones layer carries the shells the episode flies against.

# %% [markdown]
# ## Contents
#
# - [1. Setup & Provenance](#1-setup--provenance)
# - [2. Parameters](#2-parameters)
# - [3. Mass Budget & Citations](#3-mass-budget--citations)
# - [4. Collider Overlay](#4-collider-overlay)
# - [5. Collider Fidelity](#5-collider-fidelity)
# - [6. PhysX Episode](#6-physx-episode)
# - [7. Acceptance & Close-Out](#7-acceptance--close-out)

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
import shutil
import sys
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yaml
from IPython.display import display
from pxr import Sdf, Usd, UsdGeom, UsdPhysics

import dtlib
from dtlib import (
    acceptance,
    allocation,
    cache,
    config,
    container,
    figures,
    kitcontract,
    mlflow_run,
    perf,
    renderstage,
    report,
    run,
    scene,
    telemetry,
)
from programs import articulation_overlay, physics_overlay

NOTEBOOK_STARTED = time.perf_counter()
EXPERIMENT = "physics_overlay_v1"
STUDY = "inspector_physics"
TEAM_ROOT = Path(dtlib.__file__).resolve().parents[2]
PROGRAMS = TEAM_ROOT / "src" / "programs"
TARGET = os.environ.get("DT_TARGET", "jwst")

report.defined("ENV", experiment=EXPERIMENT, study=STUDY, target=TARGET, python=platform.python_version(), executable=sys.executable, platform=platform.platform(terse=True), numpy=np.__version__, pandas=pd.__version__, team_root=TEAM_ROOT)

# %% [markdown]
# ### 1.2 Attempt Binding & Seed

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
# Every tunable this stage uses, resolved from the layered configuration and frozen. The collider approximation per class, the fidelity limit per class, the collider levels, the coverage floor, the mass budget path and the episode step count are all parameters, so a reviewer changes any of them by setting an environment variable, and every knob that maps to a ratified floor is checked against it here.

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
REFERENCE_STAGE = K("REFERENCE_STAGE", DATA_ROOT / "jwst_geometry/model_a/nasa-jwst-model-a.usdc", config.as_path, note="the delivered stage the composed scene references under /World/Target")
UPSTREAM_SCENE_RELATIVE = K("UPSTREAM_SCENE_RELATIVE", "interface/scene_v1_1_candidate.usda", note="the composed labelled scene inside the newest green labels_and_zones_v1 run")
UPSTREAM_ZONES_RELATIVE = K("UPSTREAM_ZONES_RELATIVE", "interface/semantics_and_zones.usda", note="the zones layer inside the newest green labels_and_zones_v1 run")

MASS_BUDGET = K("MASS_BUDGET", "config/targets/jwst/mass_budget.yaml", PKG_PATH, note="cited per-element observatory masses the overlay distributes; a relative value resolves against the package root")
PHYSICS_DEVICE = K("PHYSICS_DEVICE", "cpu", valid="cpu|gpu")
PHYSICS_DEFAULT_APPROXIMATION = K("PHYSICS_DEFAULT_APPROXIMATION", "convexHull")
PHYSICS_CLASS_APPROXIMATIONS = K("PHYSICS_CLASS_APPROXIMATIONS", "primary_mirror_segment=convexHull,sunshield_membrane=meshSimplification", config.as_str_list)
PHYSICS_CLASS_FIDELITY_LIMITS = K("PHYSICS_CLASS_FIDELITY_LIMITS", "primary_mirror_segment=0.05,sunshield_membrane=0.02", config.as_str_list)
PHYSICS_LEVELS = K("PHYSICS_LEVELS", "convexHull,boundingCube,boundingSphere")
PHYSICS_DEFAULT_FIDELITY_LIMIT = K("PHYSICS_DEFAULT_FIDELITY_LIMIT", 0.1, float, units="fraction")
PHYSICS_FIDELITY_FLOOR_M = K("PHYSICS_FIDELITY_FLOOR_M", 0.25, float, units="m")
PHYSICS_MIN_LEVELS = K("PHYSICS_MIN_LEVELS", 2, int, units="levels")
PHYSICS_COLLIDER_COVERAGE_FLOOR = K("PHYSICS_COLLIDER_COVERAGE_FLOOR", 1.0, float, units="fraction")

PHYSX_STEPS = K("PHYSX_STEPS", 600, int, test=K("PHYSX_STEPS_TEST", 120, int), units="steps")
PHYSX_DT_S = K("PHYSX_DT_S", 1.0 / 60.0, float, units="s")
PHYSX_TRACE_EVERY = K("PHYSX_TRACE_EVERY", 50, int, units="steps")
PHYSX_TIMEOUT_S = K("PHYSX_TIMEOUT_S", 3600.0, float, units="s")
PHYSX_REQUIRED_MIB = K("PHYSX_REQUIRED_MIB", 11602, int, units="MiB")
ARTICULATION_CONFIG = K("ARTICULATION_CONFIG", MASS_BUDGET.parent / "articulation.yaml", PKG_PATH, note="the target's declared mechanisms beside its mass budget; a target with none declares an empty joint list and its unmodelled mechanisms")
ARTICULATION_STEPS = K("ARTICULATION_STEPS", 600, int, test=K("ARTICULATION_STEPS_TEST", 240, int), units="steps")
ARTICULATION_DRIVE_VELOCITY_M_S = K("ARTICULATION_DRIVE_VELOCITY_M_S", 0.004, float, units="m/s")
ARTICULATION_DRIVE_DAMPING = K("ARTICULATION_DRIVE_DAMPING", 1.0e4, float, units="N s/m")
ARTICULATION_LIMIT_TOLERANCE_M = K("ARTICULATION_LIMIT_TOLERANCE_M", 0.0005, float, units="m")
ARTICULATION_MOMENTUM_TOL_FRACTION = K("ARTICULATION_MOMENTUM_TOL_FRACTION", 0.05, float, units="fraction")
EPISODE_SEED = K("EPISODE_SEED", 50, int)

EXPOSURE_TONEMAP_OP = K("EXPOSURE_TONEMAP_OP", 1, int)
EXPOSURE_FILM_ISO = K("EXPOSURE_FILM_ISO", 100.0, float, units="ISO")
EXPOSURE_F_NUMBER = K("EXPOSURE_F_NUMBER", 5.0, float)
EXPOSURE_RESPONSIVITY = K("EXPOSURE_RESPONSIVITY", 1.0, float)
EXPOSURE_SRGB_TO_GAMMA = K("EXPOSURE_SRGB_TO_GAMMA", True, config.as_bool)
EXPOSURE_LADDER = K("EXPOSURE_LADDER", "2.0,2e-9,1", test=K("EXPOSURE_LADDER_TEST", "2.0,2e-9,4"))
RENDER_DENOISER = K("RENDER_DENOISER", True, config.as_bool)
KIT_EXPERIENCE = K("KIT_EXPERIENCE", "/isaac-sim/apps/isaacsim.exp.base.kit")

CONTRACT_UP_AXIS = K("CONTRACT_UP_AXIS", "Z", valid="X|Y|Z")
CONTRACT_METERS_PER_UNIT = K("CONTRACT_METERS_PER_UNIT", 1.0, float, units="m/unit")
CONTRACT_LABEL_ATTRIBUTE = K("CONTRACT_LABEL_ATTRIBUTE", "semantic:class")
LABEL_INSTANCE = K("LABEL_INSTANCE", "class")
FIGURE_DPI = K("FIGURE_DPI", 140, int, units="dpi")
TELEMETRY_INTERVAL_S = K("TELEMETRY_INTERVAL_S", 5.0, float, units="s")

CONFIG_HASH = K.freeze()
FLOOR_CHECKS = pd.DataFrame(acceptance.enforce_floors(K.values(), acceptance.load_floors(target=TARGET), run_mode=K.run_mode))
display(FLOOR_CHECKS if len(FLOOR_CHECKS) else pd.DataFrame([{"floors": 0, "note": "no knob in this stage maps to a ratified floor"}]))
display(pd.DataFrame(K.rows())[["knob", "value", "source", "units"]])
report.defined("CONFIG", stage=EXPERIMENT, run_mode=K.run_mode, knobs=len(K), config_hash=CONFIG_HASH[:16], floors_checked=len(FLOOR_CHECKS))

# %% [markdown]
# ### 2.1 Run Directory, Cache & Upstream
#
# The run opens under the attempt's shared runs root, where the upstream stages of the same attempt are siblings. The composed labelled scene and the zones layer come from the newest green labels_and_zones_v1 run; an absent upstream blocks the dependent lanes and their criteria rather than crashing before the acceptance sheet exists.

# %%
# open the run tree, start compute sampling, and locate the labelled scene and zones layer this stage overlays
RUN = run.Run.open(EXPERIMENT, RUNS_ROOT, CONFIG_HASH, run_mode=K.run_mode, subdirs=("usd",), resolved_config_yaml=K.to_yaml())
RUN.plan_sha256 = ATTEMPT["protocol_sha256"]
THEME = figures.use_project_theme()
GRANTED = allocation.detect()
TEL = telemetry.Sampler(interval_s=TELEMETRY_INTERVAL_S, device_uuid=GRANTED.device_uuids[0] if GRANTED.device_uuids else "").start()
ACCEPT = acceptance.Sheet(EXPERIMENT)
CACHE = cache.Cache(CACHE_ROOT, enabled=CACHE_ENABLED, refresh=CACHE_REFRESH)
TRACKER = mlflow_run.Tracker.open(EXPERIMENT, tags={"stage": EXPERIMENT, "run_id": RUN.run_id, "run_mode": K.run_mode, "target": TARGET})
EXECUTED_BY = getpass.getuser()
UPSTREAM_MODES = ("test", "full") if K.run_mode == "test" else ("full",)
UPSTREAM_BLOCKER = ""
LABELLED_SCENE = None
ZONES_LAYER = None
try:
    LABELLED_SCENE = run.Run.latest(RUNS_ROOT, "labels_and_zones_v1", UPSTREAM_SCENE_RELATIVE, modes=UPSTREAM_MODES, require_green=True)
    ZONES_LAYER = run.Run.latest(RUNS_ROOT, "labels_and_zones_v1", UPSTREAM_ZONES_RELATIVE, modes=UPSTREAM_MODES, require_green=True)
except FileNotFoundError as exc:
    UPSTREAM_BLOCKER = str(exc)
    report.blocked("UPSTREAM", "labels_and_zones_v1_absent", detail=UPSTREAM_BLOCKER)
# a converter-merged model rebuilds from the demuxed working reference the geometry stage published
try:
    REFERENCE_FOR_COMPOSE = run.Run.latest(RUNS_ROOT, "geometry_rebuild_v1", "interface/reference_demuxed.usdc", modes=UPSTREAM_MODES, require_green=True)
except FileNotFoundError:
    REFERENCE_FOR_COMPOSE = REFERENCE_STAGE
if not UPSTREAM_BLOCKER:
    display(pd.DataFrame([{"input": p.name, "kib": p.stat().st_size / 1024, "sha256": run.sha256_file(p)[:16]} for p in (LABELLED_SCENE, ZONES_LAYER)]))
report.defined("RUN", run_id=RUN.run_id, root=RUN.root, usd=RUN.dir("usd"), cache=CACHE_ROOT, cache_enabled=CACHE_ENABLED, allocation=GRANTED.source, budget_mib=GRANTED.budget_mib, executed_by=EXECUTED_BY, upstream="blocked" if UPSTREAM_BLOCKER else "present", mlflow=TRACKER.reason)

# %% [markdown]
# ## 3. Mass Budget & Citations
#
# Mass comes from the cited budget file in the target configuration layer, the full per-element observatory budget the frozen week 5 re-measured the colliders against, which supersedes the early knowledge-state budget the overlay first ran with in week 3. Every group carries a published mass, its uncertainty and the citation it came from, groups map published element masses onto semantic classes, and the group masses must sum to the cited observatory total within the file's own tolerance. Audit the file here before anything distributes it, so a budget edit that breaks the sum fails in front of the reader rather than inside the overlay program.

# %%
# read the cited budget, audit the group sum against the cited total, and show every citation
TEL.set_phase("mass_budget")
stage = report.start("MASS BUDGET", budget=MASS_BUDGET.name, sha256=run.sha256_file(MASS_BUDGET)[:16], kib=MASS_BUDGET.stat().st_size / 1024)
BUDGET = yaml.safe_load(MASS_BUDGET.read_text(encoding="utf-8"))
for key in ("schema", "total_mass_kg", "total_citation", "tolerance_kg", "groups"):
    if key not in BUDGET:
        raise KeyError(f"mass budget {MASS_BUDGET} carries no {key!r}; the overlay cannot distribute an uncited mass")
BUDGET_GROUPS = pd.DataFrame([{"group": name, "mass_kg": float(entry["mass_kg"]), "uncertainty_kg": float(entry.get("uncertainty_kg", 0.0)), "classes": ",".join(entry["classes"]), "citation": entry["citation"]} for name, entry in BUDGET["groups"].items()])
display(BUDGET_GROUPS)
GROUP_SUM_KG = float(BUDGET_GROUPS["mass_kg"].sum())
BUDGET_DRIFT_KG = abs(GROUP_SUM_KG - float(BUDGET["total_mass_kg"]))
BUDGET_AT_BAR = float(BUDGET["tolerance_kg"]) >= BUDGET_DRIFT_KG
BUDGET_CLASSES = sorted({one_class for entry in BUDGET["groups"].values() for one_class in entry["classes"]})
stage.done("VALIDATED" if BUDGET_AT_BAR else "FAILED", groups=len(BUDGET_GROUPS), classes=len(BUDGET_CLASSES), group_sum_kg=round(GROUP_SUM_KG, 2), total_kg=float(BUDGET["total_mass_kg"]), drift_kg=round(BUDGET_DRIFT_KG, 3), tolerance_kg=float(BUDGET["tolerance_kg"]))

# %% [markdown]
# #### The Budget At A Glance

# %%
# chart the cited masses per group with their published uncertainties against the observatory total
stage = report.start("BUDGET FIGURE", groups=len(BUDGET_GROUPS))
fig, ax = plt.subplots(figsize=(11, 4.6))
budget_order = BUDGET_GROUPS.sort_values("mass_kg")
ax.barh(budget_order["group"], budget_order["mass_kg"], xerr=budget_order["uncertainty_kg"], color=figures.ACCENT)
ax.set_xlabel("cited mass (kg)")
ax.set_title(f"Cited budget, {len(budget_order)} groups summing {GROUP_SUM_KG:,.1f} kg against the cited {float(BUDGET['total_mass_kg']):,.1f} kg total, drift {BUDGET_DRIFT_KG:.2f} kg")
figures.publish(
    fig,
    RUN.dir("figures") / "mass_budget.png",
    subject="the cited per-element mass budget the overlay distributes, one bar per group with its published uncertainty",
    sidecar={"run_id": RUN.run_id, "groups": BUDGET_GROUPS.to_dict(orient="records"), "total_mass_kg": float(BUDGET["total_mass_kg"]), "total_citation": BUDGET["total_citation"], "group_sum_kg": GROUP_SUM_KG, "drift_kg": BUDGET_DRIFT_KG, "tolerance_kg": float(BUDGET["tolerance_kg"]), "budget_sha256": run.sha256_file(MASS_BUDGET)},
    dpi=FIGURE_DPI,
)
stage.done("MEASURED", groups=len(budget_order), heaviest=budget_order.iloc[-1]["group"], drift_kg=round(BUDGET_DRIFT_KG, 3))

# %% [markdown]
# ## 4. Collider Overlay
#
# The overlay gives every active mesh a collision approximation chosen per class from levels whose fidelity is measured against the mesh's own volume, distributes the cited budget across each group's meshes by hull-volume share with hull-integrated group inertia, and records which device the physics scene is configured for. It is authored against the composed labelled scene, so the colliders land on the meshes a consumer actually loads, the layer publishes byte-verified to the attempt interface, and the physics-composed scene the episode and the downstream stages read is registered in this run.

# %%
# author the physics overlay on the labelled scene, publish the layer, and compose the physics scene this stage hands downstream
TEL.set_phase("collider_overlay")
stage = report.start("PHYSICS", default=PHYSICS_DEFAULT_APPROXIMATION, levels=PHYSICS_LEVELS, per_class=len(PHYSICS_CLASS_APPROXIMATIONS), budget=MASS_BUDGET.name, device=PHYSICS_DEVICE, scene="blocked" if UPSTREAM_BLOCKER else LABELLED_SCENE.name)
PHYSICS_LAYER = RUN.dir("usd") / "physics_v1.usda"
PHYSICS_REPORT = RUN.dir("reports") / "physics_overlay.json"
PHYSICS_SCENE = RUN.dir("usd") / "scene_physics_v1.usda"
PHYSICS: dict = {}
physics_code = None
PUBLISHED_PHYSICS = None
ZONES_IN_SCENE = False
MASS_AT_BAR = False
PHYSICS_AT_BAR = False
PHYSICS_CLASSES_AT_BAR = 0
MASS_DISTRIBUTED_KG = 0.0
if UPSTREAM_BLOCKER:
    report.blocked("PHYSICS", "upstream_absent", detail=UPSTREAM_BLOCKER)
else:
    physics_argv = [
        "--scene", str(LABELLED_SCENE), "--out", str(PHYSICS_LAYER), "--report", str(PHYSICS_REPORT),
        "--default-approximation", PHYSICS_DEFAULT_APPROXIMATION, "--levels", PHYSICS_LEVELS,
        "--default-fidelity-limit", str(PHYSICS_DEFAULT_FIDELITY_LIMIT), "--fidelity-floor-m", str(PHYSICS_FIDELITY_FLOOR_M), "--min-levels", str(PHYSICS_MIN_LEVELS),
        "--mass-budget", str(MASS_BUDGET), "--physics-device", PHYSICS_DEVICE,
        "--label-attribute", CONTRACT_LABEL_ATTRIBUTE, "--label-instance", LABEL_INSTANCE, "--min-coverage", str(PHYSICS_COLLIDER_COVERAGE_FLOOR),
    ]
    physics_argv += [part for pair in PHYSICS_CLASS_APPROXIMATIONS for part in ("--class-approximation", pair)]
    physics_argv += [part for pair in PHYSICS_CLASS_FIDELITY_LIMITS for part in ("--class-fidelity-limit", pair)]
    physics_code = physics_overlay.main(physics_argv)
    PHYSICS = json.loads(PHYSICS_REPORT.read_text(encoding="utf-8"))
    RUN.register(PHYSICS_LAYER, role="usd")
    RUN.register(PHYSICS_REPORT, role="report")
    PUBLISHED_PHYSICS = renderstage.publish_layer(PHYSICS_LAYER, INTERFACE_DIR / PHYSICS_LAYER.name)
    stage.step(published=PUBLISHED_PHYSICS.name, destination=str(INTERFACE_DIR))
    # the upstream root lists its sublayers strongest first; the physics overlay joins weakest, as the weeks composed it
    upstream_root = Sdf.Layer.FindOrOpen(str(LABELLED_SCENE))
    UPSTREAM_SUBLAYERS = [Path(p) if Path(p).is_absolute() else (LABELLED_SCENE.parent / p).resolve() for p in upstream_root.subLayerPaths]
    ZONES_IN_SCENE = ZONES_LAYER.name in {p.name for p in UPSTREAM_SUBLAYERS}
    EPISODE_SUBLAYERS = [*UPSTREAM_SUBLAYERS] if ZONES_IN_SCENE else [*UPSTREAM_SUBLAYERS, ZONES_LAYER]
    stage.note("zones layer already composes in the labelled scene" if ZONES_IN_SCENE else "zones layer appended to the composition", zones_layer=ZONES_LAYER.name, upstream_sublayers=len(UPSTREAM_SUBLAYERS))
    scene.compose_root(PHYSICS_SCENE, source=REFERENCE_FOR_COMPOSE, sublayers=[*EPISODE_SUBLAYERS, PUBLISHED_PHYSICS], up_axis=CONTRACT_UP_AXIS, meters_per_unit=CONTRACT_METERS_PER_UNIT)
    RUN.register(PHYSICS_SCENE, role="usd")
    MASS_BY_GROUP = pd.DataFrame([{k: v for k, v in row.items() if k not in ("classes", "com_m", "principal_axes_quat_wxyz")} | {"com_m": tuple(round(v, 2) for v in row["com_m"]), "principal_inertia_kg_m2": tuple(round(v) for v in row["principal_inertia_kg_m2"])} for row in PHYSICS["mass_by_group"]])
    display(MASS_BY_GROUP)
    PHYSICS_CLASSES = pd.DataFrame([{k: v for k, v in verdict.items() if k != "levels"} for verdict in PHYSICS["class_verdicts"]])
    display(PHYSICS_CLASSES)
    MASS_DISTRIBUTED_KG = sum(row["distributed_mass_kg"] for row in PHYSICS["mass_by_group"])
    MASS_AT_BAR = abs(MASS_DISTRIBUTED_KG - PHYSICS["total_mass_kg"]) <= PHYSICS["mass_tolerance_kg"] and PHYSICS["massless_meshes"] == 0
    PHYSICS_CLASSES_AT_BAR = PHYSICS["classes"] - len(PHYSICS["classes_failed"])
    PHYSICS_AT_BAR = physics_code == 0 and PHYSICS["collider_coverage"] >= PHYSICS_COLLIDER_COVERAGE_FLOOR and PHYSICS["physics_device"] == PHYSICS_DEVICE and not PHYSICS["classes_failed_configured_limit"] and MASS_AT_BAR
stage.done(
    "AUTHORED" if PHYSICS_AT_BAR else ("BLOCKED" if UPSTREAM_BLOCKER else "FAILED"),
    colliders=PHYSICS.get("colliders"),
    active_meshes=PHYSICS.get("meshes_active"),
    coverage=PHYSICS.get("collider_coverage"),
    classes=PHYSICS.get("classes"),
    classes_at_bar=PHYSICS_CLASSES_AT_BAR,
    groups=len(PHYSICS.get("mass_by_group", [])),
    mass_distributed_kg=round(MASS_DISTRIBUTED_KG, 1),
    massless=PHYSICS.get("massless_meshes"),
    device=PHYSICS.get("physics_device"),
    exit_code=physics_code,
    blocker=UPSTREAM_BLOCKER or "none",
)

# %% [markdown]
# #### Composed Scene Verification
#
# The layer is verified on the composed result rather than trusted: the physics scene prim must compose, the three zone shells the episode reads must be live prims, and the active mesh count must match the denominator the overlay report measured coverage against.

# %%
# verify the composed physics scene carries what the episode needs: a physics scene prim, live zone shells, and the reported mesh census
stage = report.start("SCENE VERIFY", scene="blocked" if UPSTREAM_BLOCKER else PHYSICS_SCENE.name)
SCENE_VERIFIED = False
if UPSTREAM_BLOCKER:
    stage.done("BLOCKED", blocker=UPSTREAM_BLOCKER)
else:
    composed = Usd.Stage.Open(str(PHYSICS_SCENE))
    if composed is None:
        raise FileNotFoundError(f"composed physics scene did not open: {PHYSICS_SCENE}")
    composed_prims = list(composed.Traverse())
    stage.step(prims=len(composed_prims), sublayers=len(EPISODE_SUBLAYERS) + 1)
    PHYSICS_SCENE_PRIMS = sum(1 for p in composed_prims if p.IsA(UsdPhysics.Scene))
    ACTIVE_MESHES = sum(1 for p in composed_prims if UsdGeom.Mesh(p))
    ZONE_PRIMS = {name: composed.GetPrimAtPath(f"/World/Zones/{name}").IsValid() for name in ("KeepOutShell", "StandoffShell", "ApproachCorridor")}
    VERIFY_TABLE = pd.DataFrame([{"physics_scene_prims": PHYSICS_SCENE_PRIMS, "active_meshes": ACTIVE_MESHES, "meshes_reported": PHYSICS["meshes_active"], "colliders_reported": PHYSICS["colliders"], **{f"zone_{name}": present for name, present in ZONE_PRIMS.items()}, "sublayers": len(EPISODE_SUBLAYERS) + 1, "zones_layer_added": not ZONES_IN_SCENE}])
    display(VERIFY_TABLE.T.rename(columns={0: "value"}))
    SCENE_VERIFIED = PHYSICS_SCENE_PRIMS > 0 and all(ZONE_PRIMS.values()) and PHYSICS["meshes_active"] == ACTIVE_MESHES
    stage.done("VALIDATED" if SCENE_VERIFIED else "FAILED", physics_scene_prims=PHYSICS_SCENE_PRIMS, zones_present=sum(ZONE_PRIMS.values()), active_meshes=ACTIVE_MESHES, meshes_reported=PHYSICS["meshes_active"])

# %% [markdown]
# ## 5. Collider Fidelity
#
# How the cited total is spread across the classes present, and what each collider level costs in excess volume against the mesh's own. A level two classes cannot tell apart has been de-duplicated before it is counted, so the levels shown are the levels that measure something, and at least the configured level count must survive that de-duplication for a class to be measurable at all.

# %%
# chart the mass distribution and the measured collider fidelity per class and level
stage = report.start("PHYSICS FIGURE", measured=bool(PHYSICS))
if not PHYSICS:
    stage.done("SKIPPED", reason=f"nothing to show: {UPSTREAM_BLOCKER or 'the overlay did not run'}")
else:
    MASS_TABLE = pd.DataFrame(PHYSICS["mass_by_class"])
    LEVELS = pd.DataFrame([{"class": verdict["component_class"], **level} for verdict in PHYSICS["class_verdicts"] for level in verdict["levels"]])
    fig, axes = plt.subplots(1, 2, figsize=(14, 4.8))
    mass_order = MASS_TABLE.sort_values("mass_kg")
    axes[0].barh(mass_order["component_class"], mass_order["mass_kg"])
    axes[0].set_xlabel("mass (kg)")
    axes[0].set_title(f"Cited {PHYSICS['total_mass_kg']:,.0f} kg by hull-volume share")
    for class_name, level_group in LEVELS.groupby("class"):
        axes[1].plot(level_group["level"], level_group["excess_fraction"], marker="o", label=class_name)
    axes[1].axhline(PHYSICS_DEFAULT_FIDELITY_LIMIT, linestyle="--", color=figures.ACCENT, label=f"default limit {PHYSICS_DEFAULT_FIDELITY_LIMIT:.2f}")
    axes[1].set_yscale("symlog")
    axes[1].set_ylabel("excess volume over the reference (fraction)")
    axes[1].set_title(f"Collider fidelity per level, {PHYSICS_CLASSES_AT_BAR}/{PHYSICS['classes']} classes at bar")
    axes[1].legend(fontsize=7)
    fig.suptitle(f"Physics overlay on the labelled scene, {PHYSICS['colliders']:,} colliders, coverage {PHYSICS['collider_coverage']:.3f}, device '{PHYSICS['physics_device']}'")
    figures.publish(
        fig,
        RUN.dir("figures") / "physics_overlay.png",
        subject="mass distribution by component class and the measured excess volume of every collider level per class",
        sidecar={"run_id": RUN.run_id, "colliders": PHYSICS["colliders"], "mass_by_class": PHYSICS["mass_by_class"], "class_verdicts": PHYSICS["class_verdicts"], "device": PHYSICS["physics_device"], "citation": PHYSICS["mass_citation"]},
        dpi=FIGURE_DPI,
    )
    stage.done("MEASURED", classes=len(MASS_TABLE), heaviest=mass_order.iloc[-1]["component_class"], levels=len(LEVELS))

# %% [markdown]
# ## 6. PhysX Episode
#
# The overlay's colliders are proven live by flying against them: the inspector becomes a dynamic rigid body under omni.physx with the authored colliders live and gravity zero, an OmniPVD trace records the whole session, a closest-hit raycast from the final pose must strike a collider, and a contact probe released onto the hit point must raise a CONTACT_FOUND event through the contact report API. The flight gate holds zero keep-out entries, speed under the limit, a validated velocity readback and a written trace. The run is cached on the scene's composed layers, the program code and the container image identity. The scripted consumability episode with its injected abort trigger is owned by release_gate_v1 and runs there against the packaged release.

# %%
# drive the inspector as a PhysX rigid body against the authored colliders, recording the OmniPVD trace
TEL.set_phase("physx_episode")
stage = report.start("PHYSX EPISODE", scene="blocked" if UPSTREAM_BLOCKER else PHYSICS_SCENE.name, steps=PHYSX_STEPS, dt_s=round(PHYSX_DT_S, 5), trace_every=PHYSX_TRACE_EVERY, seed=EPISODE_SEED, required_mib=PHYSX_REQUIRED_MIB)
PHYSX_DIR = RUN.dir("usd") / "physx_episode"
PHYSX_DIR.mkdir(parents=True, exist_ok=True)
PHYSX_REPORT_PATH = PHYSX_DIR / "physx_episode.json"
PHYSX_OVD_DIR = PHYSX_DIR / "omnipvd"
PHYSX: dict = {}
PHYSX_BLOCKER = UPSTREAM_BLOCKER or ("" if SCENE_VERIFIED else "the composed physics scene failed verification, so the episode has no live colliders or zones to fly against")
if PHYSX_BLOCKER:
    report.blocked("PHYSX EPISODE", "upstream_absent" if UPSTREAM_BLOCKER else "scene_verification_failed", detail=PHYSX_BLOCKER)
else:
    physx_contract = kitcontract.build(exposure=renderstage.exposure_from_knobs(K.values(), exposure_time_s=float(EXPOSURE_LADDER.split(",")[0])), denoiser=RENDER_DENOISER, experience=KIT_EXPERIENCE)
    PHYSX_CONTRACT_PATH = RUN.write_json(PHYSX_DIR / "kit_contract.json", physx_contract, role="config")
    physx_argv = [
        container.PYTHON, "-m", "programs.physx_episode",
        "--scene", str(PHYSICS_SCENE), "--contract", str(PHYSX_CONTRACT_PATH), "--out-dir", str(PHYSX_DIR), "--report", str(PHYSX_REPORT_PATH),
        "--steps", str(PHYSX_STEPS), "--dt-s", str(PHYSX_DT_S), "--seed", str(EPISODE_SEED), "--trace-every", str(PHYSX_TRACE_EVERY), "--executed-by", EXECUTED_BY,
    ]
    PHYSX_KEY = cache.cache_key(
        inputs=renderstage.stage_inputs(PHYSICS_SCENE),
        knobs={"argv": cache.argv_identity(physx_argv[3:])},
        image=renderstage.image_identity(),
        code=[PROGRAMS / "physx_episode.py", PROGRAMS / "scripted_episode.py", PROGRAMS / "kit_app.py"],
    )
    physx_hit = CACHE.lookup(PHYSX_KEY)
    if physx_hit is not None:
        for materialised in cache.Cache.materialise(physx_hit, PHYSX_DIR):
            if materialised.suffix == ".ovd":
                PHYSX_OVD_DIR.mkdir(parents=True, exist_ok=True)
                materialised.replace(PHYSX_OVD_DIR / materialised.name)
            stage.step(materialised=materialised.name)
        PHYSX = json.loads(PHYSX_REPORT_PATH.read_text(encoding="utf-8"))
    else:
        try:
            allocation.require(GRANTED, PHYSX_REQUIRED_MIB, what=f"the {PHYSX_STEPS}-step PhysX episode")
        except allocation.AllocationError as exc:
            PHYSX_BLOCKER = str(exc)
        if PHYSX_BLOCKER:
            report.blocked("PHYSX EPISODE", "allocation_insufficient", required_mib=PHYSX_REQUIRED_MIB, granted_mib=GRANTED.budget_mib, detail=PHYSX_BLOCKER)
        else:
            physx_step = container.run_step(physx_argv, log_path=RUN.dir("logs") / "physx_episode.log", timeout_s=PHYSX_TIMEOUT_S, check=False)
            if PHYSX_REPORT_PATH.exists():
                PHYSX = json.loads(PHYSX_REPORT_PATH.read_text(encoding="utf-8"))
            if PHYSX.get("status") == "MEASURED":
                CACHE.store(PHYSX_KEY, [p for p in sorted(PHYSX_DIR.iterdir()) if p.is_file()] + sorted(PHYSX_OVD_DIR.glob("*.ovd")), meta={"scene": str(PHYSICS_SCENE), "producer": "physx_episode"}, elapsed_s=physx_step.elapsed_s)
            else:
                PHYSX_BLOCKER = f"physx_episode returncode={physx_step.returncode} status={PHYSX.get('status', 'absent')} failure={PHYSX.get('failure', 'none reported')} log={physx_step.log_path}"
                report.blocked("PHYSX EPISODE", "container_step_failed", returncode=physx_step.returncode, detail=PHYSX_BLOCKER)
PHYSX_MEASURED = PHYSX.get("status") == "MEASURED"
PHYSX_GATE = dict(PHYSX.get("gate", {}))
PHYSX_GATE_OK = PHYSX_MEASURED and bool(PHYSX_GATE.get("ok"))
PHYSX_OVD_BYTES = sum(int(f["bytes"]) for f in PHYSX.get("omnipvd", {}).get("files", []))
if PHYSX_MEASURED:
    display(pd.DataFrame([{
        "steps": PHYSX["flight"]["steps"], "keepout_entries": PHYSX["flight"]["keepout_entries"], "max_speed_mps": PHYSX["flight"]["max_speed_mps"], "vel_limit_mps": PHYSX["flight"]["vel_limit_mps"],
        "coverage": PHYSX["flight"]["coverage_fraction"], "velocity_readback_ok": PHYSX["flight"]["velocity_readback"]["ok"], "raycast_hit": PHYSX["raycast"]["hit"], "raycast_distance_m": PHYSX["raycast"].get("distance_m"),
        "contact_found_events": PHYSX["contact"]["contact_found_events"], "first_found_step": PHYSX["contact"]["first_found_step"], "ovd_mib": round(PHYSX_OVD_BYTES / 2**20, 2), "gate_ok": PHYSX_GATE_OK,
    }]).T.rename(columns={0: "value"}))
stage.done("MEASURED" if PHYSX_MEASURED else "BLOCKED", gate_ok=PHYSX_GATE_OK, keepout_entries=PHYSX.get("flight", {}).get("keepout_entries"), contact_events=PHYSX.get("contact", {}).get("contact_found_events"), ovd_mib=round(PHYSX_OVD_BYTES / 2**20, 2), blocker=PHYSX_BLOCKER or "none")

# %% [markdown]
# #### The Episode At A Glance

# %%
# chart the flight trace against the zone shells and the speed against its limit
stage = report.start("PHYSX FIGURE", measured=PHYSX_MEASURED)
fig, axes = plt.subplots(1, 2, figsize=(14, 4.6))
if PHYSX_MEASURED:
    physx_trace = pd.DataFrame(PHYSX["flight"]["trace"])
    physx_zones = PHYSX["zones"]
    axes[0].plot(physx_trace["step"], physx_trace["distance_m"], color=figures.ACCENT, label="distance to target centre")
    axes[0].axhline(physx_zones["keepout_m"], color="#ff6b6b", linestyle="--", label=f"keep-out {physx_zones['keepout_m']:.1f} m")
    axes[0].axhline(physx_zones["standoff_m"], color="#e5c07b", linestyle="--", label=f"standoff {physx_zones['standoff_m']:.1f} m")
    axes[0].set_xlabel("step")
    axes[0].set_ylabel("metres")
    axes[0].set_title(f"PhysX episode, gate_ok={PHYSX_GATE_OK}, keepout_entries={PHYSX['flight']['keepout_entries']}, OmniPVD {round(PHYSX_OVD_BYTES / 2**20, 2)} MiB")
    axes[0].legend(fontsize=7)
    axes[1].plot(physx_trace["step"], physx_trace["speed_mps"], color="#61afef", label="speed")
    axes[1].axhline(PHYSX["flight"]["vel_limit_mps"], color="#ff6b6b", linestyle="--", label=f"limit {PHYSX['flight']['vel_limit_mps']:.2f} m/s")
    axes[1].set_xlabel("step")
    axes[1].set_ylabel("m/s")
    axes[1].set_title(f"Speed against the limit, max {PHYSX['flight']['max_speed_mps']:.3f} m/s")
    axes[1].legend(fontsize=7)
else:
    axes[0].text(0.5, 0.5, f"nothing to show:\n{PHYSX_BLOCKER or 'the PhysX episode did not run'}", ha="center", va="center", transform=axes[0].transAxes, color="#e5c07b")
    axes[1].text(0.5, 0.5, "nothing to show:\nno trace was recorded", ha="center", va="center", transform=axes[1].transAxes, color="#e5c07b")
fig.suptitle("Physics episode evidence on the composed scene")
figures.publish(
    fig,
    RUN.dir("figures") / "physx_episode.png",
    subject="the PhysX rigid-body episode's distance trace against the zone shells and its speed against the configured limit",
    sidecar={"run_id": RUN.run_id, "physx_gate": PHYSX_GATE, "zones": {k: PHYSX.get("zones", {}).get(k) for k in ("keepout_m", "standoff_m", "corridor_m")}, "ovd_bytes": PHYSX_OVD_BYTES, "blocker": PHYSX_BLOCKER or "none"},
    dpi=FIGURE_DPI,
)
stage.done("MEASURED" if PHYSX_MEASURED else "SKIPPED", physx=PHYSX_MEASURED, trace_points=len(PHYSX.get("flight", {}).get("trace", [])))

# %% [markdown]
# #### Mechanism Joints
#
# The release models the deployed observatory as one rigid target, so the mechanisms a published source gives axes and travel for are declared in the target's articulation config and authored as disabled joints in a layer that composes beside the release. One joint per declaration is then proven under PhysX on the composed physics scene: its two bodies become free rigid bodies carrying the masses this overlay gave their meshes, the joint is enabled and driven past each limit in turn, and it must stop there while the pair's linear momentum stays within the solver budget. A target with nothing citable declares no joint and records its unmodelled mechanisms instead.

# %%
# author the declared mechanisms as disabled joints and prove one per declaration under PhysX on the composed scene
TEL.set_phase("mechanism_joints")
ARTICULATION = yaml.safe_load(ARTICULATION_CONFIG.read_text(encoding="utf-8")) if ARTICULATION_CONFIG.is_file() else None
stage = report.start("MECHANISM JOINTS", config=ARTICULATION_CONFIG.name, declarations=len((ARTICULATION or {}).get("joints", [])), unmodelled=len((ARTICULATION or {}).get("unmodelled", [])), steps=ARTICULATION_STEPS, drive_m_s=ARTICULATION_DRIVE_VELOCITY_M_S)
if ARTICULATION is None:
    raise FileNotFoundError(f"the target declares no articulation config at {ARTICULATION_CONFIG}; declare its mechanisms, or an empty joint list with the unmodelled ones")
ARTICULATION_LAYER = RUN.dir("usd") / "articulation_v1.usda"
ARTICULATION_REPORT_PATH = RUN.dir("reports") / "articulation_suite.json"
ARTICULATION_JOINTS: dict = {"joints": [], "unmodelled": ARTICULATION.get("unmodelled", [])}
ARTICULATION_RESULTS: list = []
ARTICULATION_BLOCKER = UPSTREAM_BLOCKER
if not ARTICULATION_BLOCKER and ARTICULATION.get("joints"):
    ARTICULATION_JOINTS = articulation_overlay.author(PHYSICS_SCENE, ARTICULATION, ARTICULATION_LAYER)
    RUN.register(ARTICULATION_LAYER, role="usd")
    display(pd.DataFrame(ARTICULATION_JOINTS["joints"]))
    # one joint per declaration: the declaration's bodies share its rule, so its first body stands for them
    tested = {}
    for row in ARTICULATION_JOINTS["joints"]:
        tested.setdefault(row["declaration"], row)
    art_contract = kitcontract.build(exposure=renderstage.exposure_from_knobs(K.values(), exposure_time_s=float(EXPOSURE_LADDER.split(",")[0])), denoiser=RENDER_DENOISER, experience=KIT_EXPERIENCE)
    ART_CONTRACT_PATH = RUN.write_json(RUN.dir("usd") / "articulation_kit_contract.json", art_contract, role="config")
    try:
        allocation.require(GRANTED, PHYSX_REQUIRED_MIB, what="the PhysX mechanism session")
    except allocation.AllocationError as exc:
        ARTICULATION_BLOCKER = str(exc)
    for name, row in tested.items():
        if ARTICULATION_BLOCKER:
            break
        joint_report = RUN.dir("reports") / f"articulation_suite_{Path(row['joint']).name}.json"
        art_argv = [
            container.PYTHON, "-m", "programs.articulation_suite",
            "--scene", str(PHYSICS_SCENE), "--articulation", str(ARTICULATION_LAYER), "--joint", row["joint"],
            "--contract", str(ART_CONTRACT_PATH), "--out-dir", str(RUN.dir("usd") / "articulation"), "--report", str(joint_report),
            "--steps", str(ARTICULATION_STEPS), "--dt-s", str(PHYSX_DT_S), "--drive-velocity-m-s", str(ARTICULATION_DRIVE_VELOCITY_M_S), "--drive-damping", str(ARTICULATION_DRIVE_DAMPING),
            "--limit-tolerance-m", str(ARTICULATION_LIMIT_TOLERANCE_M), "--momentum-tolerance-fraction", str(ARTICULATION_MOMENTUM_TOL_FRACTION), "--executed-by", EXECUTED_BY,
        ]
        art_step = container.run_step(art_argv, log_path=RUN.dir("logs") / f"articulation_suite_{Path(row['joint']).name}.log", timeout_s=PHYSX_TIMEOUT_S, check=False)
        result = json.loads(joint_report.read_text(encoding="utf-8")) if joint_report.exists() else {"status": "FAILED", "failure": f"no report; returncode={art_step.returncode} log={art_step.log_path}"}
        if joint_report.exists():
            RUN.register(joint_report, role="report")
        ARTICULATION_RESULTS.append(result)
        stage.step(joint=row["joint"], status=result["status"], gate_ok=result.get("gate", {}).get("ok"), failure=result.get("failure", "none"))
    RUN.write_json(ARTICULATION_REPORT_PATH, {"joints": ARTICULATION_JOINTS, "results": ARTICULATION_RESULTS, "blocker": ARTICULATION_BLOCKER or "none"}, role="report")
    rows = [{"joint": r["joint"], **{f"{d['direction']}_{k}": d[k] for d in r.get("directions", []) for k in ("limit_m", "final_travel_m", "extreme_travel_m", "drift_fraction")}, "gate_ok": r.get("gate", {}).get("ok", False), "failure": r.get("failure", "")} for r in ARTICULATION_RESULTS]
    display(pd.DataFrame(rows) if rows else pd.DataFrame([{"tested": 0, "blocker": ARTICULATION_BLOCKER}]))
else:
    RUN.write_json(ARTICULATION_REPORT_PATH, {"joints": ARTICULATION_JOINTS, "results": [], "blocker": ARTICULATION_BLOCKER or "none"}, role="report")
    display(pd.DataFrame(ARTICULATION_JOINTS["unmodelled"]) if ARTICULATION_JOINTS["unmodelled"] else pd.DataFrame([{"declared_joints": 0}]))
ARTICULATION_DECLARED = len(ARTICULATION.get("joints", []))
ARTICULATION_OK = (not ARTICULATION_BLOCKER) and (ARTICULATION_DECLARED == 0 and bool(ARTICULATION_JOINTS["unmodelled"]) or (bool(ARTICULATION_RESULTS) and all(r.get("status") == "MEASURED" and r.get("gate", {}).get("ok") for r in ARTICULATION_RESULTS)))
stage.done("MEASURED" if not ARTICULATION_BLOCKER else "BLOCKED", declared=ARTICULATION_DECLARED, authored=len(ARTICULATION_JOINTS["joints"]), tested=len(ARTICULATION_RESULTS), ok=ARTICULATION_OK, blocker=ARTICULATION_BLOCKER or "none")

# %% [markdown]
# #### The Joints At A Glance

# %%
# chart each tested joint's travel against its limits and the pair's momentum drift against the solver budget
stage = report.start("MECHANISM FIGURE", tested=len(ARTICULATION_RESULTS))
fig, axes = plt.subplots(1, 2, figsize=(14, 4.6))
for result in ARTICULATION_RESULTS:
    for direction in result.get("directions", []):
        trace = pd.DataFrame(direction["trace"])
        axes[0].plot(trace["t_s"], trace["travel_m"] * 1e3, label=f"{Path(result['joint']).name} toward {direction['direction']}")
        axes[0].axhline(direction["limit_m"] * 1e3, color="#ff6b6b", linestyle="--", linewidth=0.8)
        axes[1].plot(trace["t_s"], trace["drift_kg_m_s"] / direction["momentum_scale_kg_m_s"], label=f"{Path(result['joint']).name} toward {direction['direction']}")
if ARTICULATION_RESULTS:
    axes[1].axhline(ARTICULATION_MOMENTUM_TOL_FRACTION, color="#ff6b6b", linestyle="--", label=f"budget {ARTICULATION_MOMENTUM_TOL_FRACTION}")
    axes[0].set_xlabel("time (s)")
    axes[0].set_ylabel("joint travel (mm)")
    axes[0].set_title("Driven past each limit, the joint stops there")
    axes[1].set_xlabel("time (s)")
    axes[1].set_ylabel("linear momentum / commanded momentum")
    axes[1].set_title("The pair exchanges momentum rather than creating it")
    axes[0].legend(fontsize=7)
    axes[1].legend(fontsize=7)
else:
    axes[0].text(0.5, 0.5, f"no joint tested:\n{ARTICULATION_BLOCKER or 'the target declares no mechanism with published travel'}", ha="center", va="center", transform=axes[0].transAxes, color="#e5c07b")
    axes[1].text(0.5, 0.5, f"unmodelled: {len(ARTICULATION_JOINTS['unmodelled'])}", ha="center", va="center", transform=axes[1].transAxes, color="#e5c07b")
fig.suptitle("Mechanism joints under PhysX on the composed scene")
figures.publish(
    fig,
    RUN.dir("figures") / "mechanism_joints.png",
    subject="each tested mechanism joint's travel against its declared limits and the momentum drift of its two free bodies against the solver budget",
    sidecar={"run_id": RUN.run_id, "results": [{"joint": r["joint"], "gate": r.get("gate"), "directions": [{k: d[k] for k in ("direction", "limit_m", "final_travel_m", "extreme_travel_m", "drift_fraction")} for d in r.get("directions", [])]} for r in ARTICULATION_RESULTS], "unmodelled": ARTICULATION_JOINTS["unmodelled"], "blocker": ARTICULATION_BLOCKER or "none"},
    dpi=FIGURE_DPI,
)
stage.done("MEASURED" if ARTICULATION_RESULTS else "SKIPPED", tested=len(ARTICULATION_RESULTS))

# %% [markdown]
# ## 7. Acceptance & Close-Out
#
# ### 7.1 Acceptance Criteria
#
# Each criterion realizes one metric of the physics_overlay_v1 protocol against a measurement made above, on the stage-scoped id scheme that replaces the week ids.

# %%
# score every criterion against a measurement made above
TEL.set_phase("acceptance_and_close_out")
stage = report.start("ACCEPTANCE", experiment=EXPERIMENT, criteria=6)
ACCEPT.record("PHY-01", "The physics overlay gives every active mesh of the composed labelled scene a collision approximation at the coverage floor and records its device decision", passed=(physics_code == 0 and PHYSICS["collider_coverage"] >= PHYSICS_COLLIDER_COVERAGE_FLOOR and PHYSICS["physics_device"] == PHYSICS_DEVICE) if PHYSICS else None, measured=(f"colliders={PHYSICS['colliders']:,} active_meshes={PHYSICS['meshes_active']:,} coverage={PHYSICS['collider_coverage']:.3f} floor={PHYSICS_COLLIDER_COVERAGE_FLOOR} device={PHYSICS['physics_device']}" if PHYSICS else f"unmeasured: {UPSTREAM_BLOCKER}"), evidence=str(PHYSICS_REPORT))
ACCEPT.record("PHY-02", "Per-class collider approximations respect their fidelity limits with at least the configured levels surviving de-duplication", passed=(physics_code == 0 and not PHYSICS["classes_failed_configured_limit"]) if PHYSICS else None, measured=(f"classes_at_bar={PHYSICS_CLASSES_AT_BAR}/{PHYSICS['classes']} failed={','.join(PHYSICS['classes_failed']) or 'none'} min_levels={PHYSICS_MIN_LEVELS} default_limit={PHYSICS_DEFAULT_FIDELITY_LIMIT} floor_m={PHYSICS_FIDELITY_FLOOR_M}" if PHYSICS else f"unmeasured: {UPSTREAM_BLOCKER}"), evidence=str(PHYSICS_REPORT))
ACCEPT.record("PHY-03", "The cited mass budget distributes onto the meshes by hull-volume share within its tolerance, with group inertia integrated from the hulls and the citation riding on the physics scene", passed=(MASS_AT_BAR and bool(PHYSICS["mass_citation"])) if PHYSICS else None, measured=(f"mass_kg={MASS_DISTRIBUTED_KG:,.1f}/{PHYSICS['total_mass_kg']:,.1f} tolerance_kg={PHYSICS['mass_tolerance_kg']} massless={PHYSICS['massless_meshes']} groups={len(PHYSICS['mass_by_group'])} cited={bool(PHYSICS['mass_citation'])}" if PHYSICS else f"unmeasured: {UPSTREAM_BLOCKER}"), evidence=str(PHYSICS_REPORT))
ACCEPT.record("PHY-04", "A PhysX episode over the authored colliders passes its flight gate with zero keep-out entries, speed under the limit, a live raycast hit, a contact event and an OmniPVD trace", passed=PHYSX_GATE_OK if PHYSX_MEASURED else None, measured=(f"gate_ok={PHYSX_GATE_OK} keepout_entries={PHYSX['flight']['keepout_entries']} max_speed_mps={PHYSX['flight']['max_speed_mps']:.3f} raycast_hit={PHYSX['raycast']['hit']} contact_events={PHYSX['contact']['contact_found_events']} ovd_mib={round(PHYSX_OVD_BYTES / 2**20, 2)}" if PHYSX_MEASURED else f"unmeasured: {PHYSX_BLOCKER or 'the episode did not run'}"), evidence=str(PHYSX_REPORT_PATH))
ACCEPT.record("PHY-06", "Every declared mechanism is authored as a disabled joint beside the release, and one joint per declaration, enabled under PhysX with its bodies free and massed, stops at both travel limits while the pair's momentum stays within the solver budget; a target with none records its unmodelled mechanisms", passed=ARTICULATION_OK if not ARTICULATION_BLOCKER else None, measured=(f"declared={ARTICULATION_DECLARED} authored={len(ARTICULATION_JOINTS['joints'])} tested={len(ARTICULATION_RESULTS)} " + "; ".join(f"{Path(r['joint']).name}: " + ", ".join(f"{d['direction']} {d['final_travel_m'] * 1e3:.3f}/{d['limit_m'] * 1e3:.1f} mm drift {d['drift_fraction']:.4f}" for d in r.get("directions", [])) + f" gate={r.get('gate', {}).get('ok')}" for r in ARTICULATION_RESULTS) + f" unmodelled={len(ARTICULATION_JOINTS['unmodelled'])}" if not ARTICULATION_BLOCKER else f"unmeasured: {ARTICULATION_BLOCKER}"), evidence=str(ARTICULATION_REPORT_PATH))
ACCEPT.record("PHY-05", "The physics layer publishes byte-verified to the attempt interface", passed=(run.sha256_file(PHYSICS_LAYER) == run.sha256_file(PUBLISHED_PHYSICS)) if PUBLISHED_PHYSICS is not None else None, measured=(f"published={PUBLISHED_PHYSICS} bytes={PUBLISHED_PHYSICS.stat().st_size:,} identical={run.sha256_file(PHYSICS_LAYER) == run.sha256_file(PUBLISHED_PHYSICS)}" if PUBLISHED_PHYSICS is not None else f"unmeasured: {UPSTREAM_BLOCKER}"), evidence=str(INTERFACE_DIR / PHYSICS_LAYER.name))
display(ACCEPT.frame())
ACCEPTANCE_PATH = RUN.write_json(RUN.dir("reports") / "acceptance.json", ACCEPT.payload(), role="report")
stage.done("MEASURED" if ACCEPT.green else "FAILED", green=ACCEPT.green, **ACCEPT.counts)

# %% [markdown]
# ### 7.2 Acceptance Figure

# %%
# chart the acceptance verdict per criterion
stage = report.start("ACCEPTANCE FIGURE", criteria=len(ACCEPT.criteria))
table = ACCEPT.frame()
palette = {"PASS": figures.ACCENT, "FAIL": "#ff6b6b", "BLOCKED": "#e5c07b"}
fig, ax = plt.subplots(figsize=(11, max(2.8, 0.62 * len(table))))
ax.barh(table["id"], [1] * len(table), color=[palette[v] for v in table["verdict"]])
for position, (_, row) in enumerate(table.iterrows()):
    ax.text(0.02, position, f"{row['verdict']}  {row['measured'][:76]}", va="center", fontsize=8, color="#121212" if row["verdict"] == "PASS" else "#e8e8e8")
ax.set_xticks([])
ax.invert_yaxis()
ax.set_title(f"{EXPERIMENT} acceptance, {ACCEPT.counts['PASS']} pass, {ACCEPT.counts['FAIL']} fail, {ACCEPT.counts['BLOCKED']} blocked")
figures.publish(fig, RUN.dir("figures") / "acceptance.png", subject="verdict and measurement for every physics_overlay_v1 acceptance criterion", sidecar={"run_id": RUN.run_id, "green": ACCEPT.green, "counts": ACCEPT.counts, "criteria": ACCEPT.payload()["criteria"]}, dpi=FIGURE_DPI)
stage.done("MEASURED", green=ACCEPT.green, **ACCEPT.counts)

# %% [markdown]
# ### 7.3 Publish, Manifest & Compute

# %%
# install this stage's artifacts on the run and attempt interfaces, byte-verifying each copy, and write the manifest
stage = report.start("PUBLISH", run_interface=RUN.dir("interface"), attempt_interface=INTERFACE_DIR)
published_rows = []
for source in ((PHYSICS_LAYER, PHYSICS_SCENE, PHYSICS_REPORT, ARTICULATION_REPORT_PATH, *([ARTICULATION_LAYER] if ARTICULATION_LAYER.exists() else [])) if not UPSTREAM_BLOCKER else ()):
    for destination_dir in (RUN.dir("interface"), INTERFACE_DIR):
        destination = destination_dir / source.name
        shutil.copy2(source, destination)
        identical = run.sha256_file(source) == run.sha256_file(destination)
        published_rows.append({"artifact": source.name, "destination": str(destination_dir), "bytes": destination.stat().st_size, "identical": identical})
        stage.step(artifact=source.name, destination=str(destination_dir), identical=identical)
        if not identical:
            raise OSError(f"deployed copy differs from the run copy: {destination}")
PUBLISHED = pd.DataFrame(published_rows) if published_rows else pd.DataFrame([{"published": 0, "note": f"nothing published: {UPSTREAM_BLOCKER}"}])
display(PUBLISHED)
MANIFEST_ROWS = pd.DataFrame(RUN.manifest_rows())
MANIFEST_OUT = RUN.write_text(RUN.dir("reports") / "artifact_manifest.csv", MANIFEST_ROWS.to_csv(index=False), role="manifest", register=False)
stage.done("MEASURED", published=len(published_rows), artifacts=len(MANIFEST_ROWS), manifest=MANIFEST_OUT.name)

# %% [markdown]
# #### Compute Across The Run

# %%
# stop sampling and plot what the stage consumed
stage = report.start("COMPUTE", interval_s=TELEMETRY_INTERVAL_S)
COMPUTE = TEL.stop()
COMPUTE_PARQUET = TEL.write(RUN.dir("reports") / "compute_samples.parquet")
RUN.register(COMPUTE_PARQUET, role="telemetry")
if COMPUTE.empty:
    stage.done("SKIPPED", reason="nothing to show: the notebook completed inside one sampling interval", interval_s=TELEMETRY_INTERVAL_S)
else:
    fig = figures.compute_plot(COMPUTE, title=f"Compute usage across {EXPERIMENT}, {len(COMPUTE)} samples at {TELEMETRY_INTERVAL_S:.0f} s")
    figures.publish(fig, RUN.dir("figures") / "compute_usage.png", subject="CPU, GPU utilisation and memory, RAM, disk and network across the whole notebook by phase", sidecar={"run_id": RUN.run_id, "samples": len(COMPUTE), "peak_cpu_pct": float(COMPUTE["cpu_pct"].max()), "peak_ram_gib": float(COMPUTE["ram_used_gib"].max()), "peak_gpu_mem_mib": float(COMPUTE["gpu_mem_mib"].max()), "phases": sorted(COMPUTE["phase"].astype(str).unique().tolist())}, dpi=FIGURE_DPI)
    stage.done("MEASURED", samples=len(COMPUTE), peak_cpu_pct=float(COMPUTE["cpu_pct"].max()), peak_ram_gib=float(COMPUTE["ram_used_gib"].max()))

# %% [markdown]
# #### Per-Stage Timing, VRAM & NVTX Ranges
#
# The plot shows the shape of the run; the tables carry the numbers a claim can cite. The phase table aggregates the telemetry samples by section into duration, CPU, GPU utilisation and peak VRAM, and the NVTX table combines the named range statistics any container step measured on its own clock.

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
# ### 7.4 Run Summary

# %%
# close the run with its identity, its verdict and the elapsed wall clock
ELAPSED_S = time.perf_counter() - NOTEBOOK_STARTED
SUMMARY = {
    **RUN.identity(), "run_mode": K.run_mode, "acceptance_green": ACCEPT.green, "acceptance_counts": ACCEPT.counts,
    "upstream_blocker": UPSTREAM_BLOCKER or "none",
    "budget_groups": len(BUDGET_GROUPS), "budget_total_kg": float(BUDGET["total_mass_kg"]), "budget_drift_kg": BUDGET_DRIFT_KG,
    "colliders": PHYSICS.get("colliders"), "collider_coverage": PHYSICS.get("collider_coverage"), "classes_at_bar": PHYSICS_CLASSES_AT_BAR,
    "mass_distributed_kg": round(MASS_DISTRIBUTED_KG, 1) if PHYSICS else None, "physics_device": PHYSICS.get("physics_device"),
    "physx_measured": PHYSX_MEASURED, "physx_gate_ok": PHYSX_GATE_OK, "physx_keepout_entries": PHYSX.get("flight", {}).get("keepout_entries"), "physx_blocker": PHYSX_BLOCKER or "none",
    "published_layer": str(PUBLISHED_PHYSICS) if PUBLISHED_PHYSICS is not None else "unpublished",
    "mlflow": TRACKER.state(), "artifacts": len(RUN.artifacts), "elapsed_s": round(ELAPSED_S, 1),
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
# ### 7.5 Feeds Into
#
# `validation_renders_v1` consumes `interface/scene_physics_v1.usda` from this run for its render passes, and `release_gate_v1` packages `interface/physics_v1.usda` with the release and runs the consumability smokes against it, including the scripted episode with its injected abort trigger. Downstream stages read these products through the run lookup on this experiment id, never through a shared path.
