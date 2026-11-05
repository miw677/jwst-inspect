# %% [markdown]
# # Mission Frames V1
#
# Scene reconstruction study, experiment `mission_frames_v1`, protocol `research/studies/scene_reconstruction/protocols/mission_frames_v1.md`.
#
# This experiment calibrates each telescope's body frame from its own published scene: the boresight and sunward axes from plane and axis fits to the class-labeled meshes, the center of mass and inertia tensor from the cited per-mesh masses, and a shield-shading occlusion sweep proving the cold side stays shaded from the finite sun disk across the science elongation window. The calibration artifacts replace the provisional bounding-box alignment the flight stages of `flight_epoch_replay` were authored with, which is the named follow-up in `docs/methods/omniverse_physics.md` section 14.
#
# No section needs a GPU: the fits and the parallel-ray sweep run on the CPU against the composed triangle sets.

# %% [markdown]
# ## Contents
#
# - [1. Setup & Provenance](#1-setup--provenance)
# - [2. Parameters](#2-parameters)
# - [3. Components & Mass](#3-components--mass)
# - [4. Frames & Dimensions](#4-frames--dimensions)
# - [5. Shield Occlusion Sweep](#5-shield-occlusion-sweep)
# - [6. Calibration Artifacts](#6-calibration-artifacts)
# - [7. Acceptance & Close-Out](#7-acceptance--close-out)

# %% [markdown]
# ## 1. Setup & Provenance
#
# ### 1.1 Imports & Environment

# %%
# imports
import json
import os
import platform
import sys
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yaml
from IPython.display import display

import dtlib
from dtlib import acceptance, allocation, config, figures, flightstate, missionframes, mlflow_run, perf, renderstage, report, run, telemetry

NOTEBOOK_STARTED = time.perf_counter()
EXPERIMENT = "mission_frames_v1"
STUDY = "scene_reconstruction"
TEAM_ROOT = Path(dtlib.__file__).resolve().parents[2]
TARGET = os.environ.get("DT_TARGET", "jwst")

report.defined("ENV", experiment=EXPERIMENT, study=STUDY, python=platform.python_version(), executable=sys.executable, platform=platform.platform(terse=True), numpy=np.__version__, pandas=pd.__version__, team_root=TEAM_ROOT)

# %% [markdown]
# ### 1.2 Allocation & Attempt Binding
#
# This is a CPU stage; the allocation is reported for the record and nothing asserts a device budget. The run binds to the attempt root allocated for this experiment and seeds every seeded library from the project seed.

# %%
# report the allocation, bind the attempt, and seed
GRANTED = allocation.detect()
ATTEMPT_ROOT = Path(os.environ["DT_ATTEMPT_ROOT"])
ATTEMPT = json.loads((ATTEMPT_ROOT / "attempt.json").read_text(encoding="utf-8"))
if ATTEMPT["experiment"] != EXPERIMENT:
    raise ValueError(f"attempt {ATTEMPT['attempt_id']} was allocated for {ATTEMPT['experiment']}, not {EXPERIMENT}")
WORKSPACE = ATTEMPT_ROOT / "outputs"
SEEDED = run.seed_everything()
GIT = run.git_identity(TEAM_ROOT)
report.defined("ATTEMPT", attempt=ATTEMPT["attempt_id"], protocol=ATTEMPT["protocol"], protocol_sha256=ATTEMPT["protocol_sha256"][:16], job=GRANTED.job_id or "absent", seed=run.PROJECT_SEED, seeded=",".join(f"{k}:{v}" for k, v in SEEDED.items()), code_commit=GIT["commit"][:12], worktree=GIT["state"])

# %% [markdown]
# ## 2. Parameters
#
# Every tunable, resolved from the layered config and frozen: scene packages, per-target class selections, cited reference dimensions, mass tolerance, and the sweep geometry.

# %%
# resolve every parameter from the layered config, then freeze the registry
LAYERS = [TEAM_ROOT / "config" / "common" / "pipeline.yaml", TEAM_ROOT / "config" / "targets" / TARGET / "target.yaml", TEAM_ROOT / "config" / "experiments" / f"{EXPERIMENT}.yaml"]
K = config.Registry(EXPERIMENT, LAYERS)
RUNS_ROOT = K("RUNS_ROOT", WORKSPACE / "runs", config.as_path)
INTERFACE_DIR = K("INTERFACE_DIR", WORKSPACE / "interface", config.as_path, test=K("INTERFACE_DIR_TEST", WORKSPACE / "interface_test", config.as_path))
SCENE_PACKAGES = {"JWST": K("SCENE_PACKAGE_JWST", "/data/shared/assets/digital_twin/jwst_inspect_scene/versions/v3/jwst_inspect_scene_v3.usda", config.as_path), "Roman": K("SCENE_PACKAGE_ROMAN", "/data/shared/assets/digital_twin/roman_inspect_scene/versions/v5/roman_inspect_scene_v5.usda", config.as_path)}
RECORD_AS = {"JWST": K("SCENE_PACKAGE_RECORD_AS_JWST", "", str, note="custody path a staged JWST package lands at on approval; empty records the computed path"), "Roman": K("SCENE_PACKAGE_RECORD_AS_ROMAN", "", str, note="custody path a staged Roman package lands at on approval; empty records the computed path")}
RECORD_AS_TAIL_PARTS = K("RECORD_AS_TAIL_PARTS", 5, int, note="trailing group, deliverable, versions, version and root parts a staged package must share with its custody path")

MF_CLASSES = {
    "JWST": {
        "mirror": tuple(K("MF_JWST_MIRROR_CLASSES", "primary_mirror_segment", config.as_str_list)),
        "toward": tuple(K("MF_JWST_SECONDARY_CLASSES", "secondary_mirror", config.as_str_list)),
        "shield": tuple(K("MF_JWST_SHIELD_CLASSES", "sunshield_membrane", config.as_str_list)),
        "cold": tuple(K("MF_JWST_COLD_CLASSES", "primary_mirror_segment,secondary_mirror,isim_enclosure", config.as_str_list)),
        "boresight_kind": "plane",
    },
    "Roman": {
        "mirror": tuple(K("MF_ROMAN_BARREL_CLASSES", "optical_barrel", config.as_str_list)),
        "toward": tuple(K("MF_ROMAN_BUS_CLASSES", "spacecraft_bus", config.as_str_list)),
        "shield": tuple(K("MF_ROMAN_SHIELD_CLASSES", "solar_array_sunshield", config.as_str_list)),
        "cold": tuple(K("MF_ROMAN_COLD_CLASSES", "primary_mirror,wide_field_instrument,coronagraph", config.as_str_list)),
        "boresight_kind": "axis",
    },
}
MIRROR_REFERENCE_M = {"JWST": K("MF_JWST_MIRROR_REFERENCE_M", 6.6, float, units="m"), "Roman": K("MF_ROMAN_MIRROR_REFERENCE_M", 2.4, float, units="m")}
MIRROR_MEASURE_CLASSES = {"JWST": tuple(K("MF_JWST_MIRROR_MEASURE_CLASSES", "primary_mirror_segment", config.as_str_list)), "Roman": tuple(K("MF_ROMAN_MIRROR_MEASURE_CLASSES", "primary_mirror", config.as_str_list))}
MF_DIMENSION_TOLERANCE = K("MF_DIMENSION_TOLERANCE", 0.2, float, units="fraction")
MF_MASS_TOLERANCE_KG = K("MF_MASS_TOLERANCE_KG", 1.0, float, units="kg")
BUDGET_TOTALS_KG = {name: K(f"MF_{name.upper()}_BUDGET_TOTAL_KG", float(yaml.safe_load((TEAM_ROOT / "config" / "targets" / name.lower() / "mass_budget.yaml").read_text(encoding="utf-8"))["total_mass_kg"]), float, units="kg", note=f"total_mass_kg of config/targets/{name.lower()}/mass_budget.yaml") for name in ("JWST", "Roman")}

MF_ELONGATION_STEPS = K("MF_ELONGATION_STEPS", 11, int, test=K("MF_ELONGATION_STEPS_TEST", 3, int))
MF_COLD_SAMPLES = K("MF_COLD_SAMPLES", 400, int, test=K("MF_COLD_SAMPLES_TEST", 64, int))
MF_LIMB_SAMPLES = K("MF_LIMB_SAMPLES", 8, int)
MF_SUN_ANGULAR_RADIUS_DEG = K("MF_SUN_ANGULAR_RADIUS_DEG", 0.267, float, units="deg")
MF_OCCLUSION_GRID = K("MF_OCCLUSION_GRID", 48, int)
ELONGATION_WINDOWS = {"JWST": (K("JWST_ELONGATION_MIN_DEG", 85.0, float, units="deg"), K("JWST_ELONGATION_MAX_DEG", 135.0, float, units="deg")), "Roman": (K("ROMAN_ELONGATION_MIN_DEG", 54.0, float, units="deg"), K("ROMAN_ELONGATION_MAX_DEG", 126.0, float, units="deg"))}

FIGURE_DPI = K("FIGURE_DPI", 140, int, units="dpi")
TELEMETRY_INTERVAL_S = K("TELEMETRY_INTERVAL_S", 5.0, float, units="s")
CONFIG_HASH = K.freeze()
# a staged package is recorded under its custody path only when it is a byte-identical copy bound for that path
for name, custody in RECORD_AS.items():
    if custody:
        staged, destination = SCENE_PACKAGES[name], Path(custody)
        if staged.parts[-RECORD_AS_TAIL_PARTS:] != destination.parts[-RECORD_AS_TAIL_PARTS:]:
            raise ValueError(f"{name}: computed package {staged} is not a staged copy bound for {destination}; their last {RECORD_AS_TAIL_PARTS} path parts differ")
        if destination.exists() and run.sha256_file(destination) != run.sha256_file(staged):
            raise ValueError(f"{name}: {destination} already holds bytes other than {staged}")
        print(f"[RECORD AS] {name} computed on staged {staged} sha256 {run.sha256_file(staged)[:16]}, recorded as {destination} (destination exists: {destination.exists()})", flush=True)
FLOOR_CHECKS = pd.DataFrame(acceptance.enforce_floors(K.values(), acceptance.load_floors(target=TARGET), run_mode=K.run_mode))
display(FLOOR_CHECKS if len(FLOOR_CHECKS) else pd.DataFrame([{"floors": 0, "note": "no knob in this stage maps to a ratified floor"}]))
display(pd.DataFrame(K.rows())[["knob", "value", "source", "units"]])
report.defined("CONFIG", stage=EXPERIMENT, run_mode=K.run_mode, knobs=len(K), config_hash=CONFIG_HASH[:16])

# %% [markdown]
# ### 2.1 Run Directory & Telemetry

# %%
# open the run tree, apply the figure theme, and start sampling compute
RUN = run.Run.open(EXPERIMENT, RUNS_ROOT, CONFIG_HASH, run_mode=K.run_mode, subdirs=("interface",), resolved_config_yaml=K.to_yaml())
RUN.plan_sha256 = ATTEMPT["protocol_sha256"]
THEME = figures.use_project_theme()
TEL = telemetry.Sampler(interval_s=TELEMETRY_INTERVAL_S, device_uuid=GRANTED.device_uuids[0] if GRANTED.device_uuids else "").start()
TEL.set_phase("setup")
ACCEPT = acceptance.Sheet(EXPERIMENT)
TRACKER = mlflow_run.Tracker.open(EXPERIMENT, tags={"stage": EXPERIMENT, "run_id": RUN.run_id, "run_mode": K.run_mode, "target": TARGET})
report.defined("RUN", run_id=RUN.run_id, root=RUN.root, interface=RUN.dir("interface"), mlflow=TRACKER.reason)

# %% [markdown]
# ## 3. Components & Mass
#
# ### 3.1 Gather The Massed Meshes
#
# Every mesh carrying a physics mass loads with its class, group, and world-space triangles. The summed masses must reproduce each cited budget total: the physics layer distributed those totals, so a mismatch means the scene changed under the calibration.

# %%
# gather both scenes' massed meshes and check mass closure against the cited budgets
TEL.set_phase("components_and_mass")
stage = report.start("COMPONENTS", crafts=len(SCENE_PACKAGES))
MESHES, MASS_ROWS = {}, []
for name, package in SCENE_PACKAGES.items():
    started = time.perf_counter()
    meshes = missionframes.gather_component_meshes(package)
    MESHES[name] = meshes
    per_class = pd.Series({cls: sum(m.mass_kg for m in meshes if m.component_class == cls) for cls in {m.component_class for m in meshes}}).sort_values(ascending=False)
    total = float(sum(m.mass_kg for m in meshes))
    MASS_ROWS.append({"craft": name, "meshes": len(meshes), "triangles": int(sum(len(m.triangles) for m in meshes)), "mass_kg": total, "budget_kg": BUDGET_TOTALS_KG[name], "delta_kg": total - BUDGET_TOTALS_KG[name], "classes": len(per_class), "load_s": round(time.perf_counter() - started, 2)})
    stage.step(**MASS_ROWS[-1])
MASS_TABLE = pd.DataFrame(MASS_ROWS)
display(MASS_TABLE)
MASS_OK = bool((MASS_TABLE["delta_kg"].abs() <= MF_MASS_TOLERANCE_KG).all())
stage.done("MEASURED" if MASS_OK else "FAILED", mass_ok=MASS_OK)

# %% [markdown]
# ## 4. Frames & Dimensions
#
# ### 4.1 Derive Each Body Frame
#
# The boresight comes from the mirror-plane normal (JWST) or the barrel's distinct covariance eigenvector (Roman), signed toward the secondary or away from the bus. The sunward axis comes from the shield or array plane normal, signed from the cold side toward the shield. Orthonormalization keeps the boresight exact, projects the sunward axis, and records the raw angle between the two fits.

# %%
# derive both frames, the mass properties, and the dimension checks
TEL.set_phase("frames_and_dimensions")
stage = report.start("FRAMES", crafts=len(MESHES))
FRAMES, frame_rows = {}, []
for name, meshes in MESHES.items():
    spec = MF_CLASSES[name]
    mirror_centroid = missionframes.class_centroid(meshes, spec["mirror"])
    toward_centroid = missionframes.class_centroid(meshes, spec["toward"])
    shield_centroid = missionframes.class_centroid(meshes, spec["shield"])
    if spec["boresight_kind"] == "plane":
        boresight = missionframes.signed_toward(missionframes.plane_normal(meshes, spec["mirror"]), mirror_centroid, toward_centroid)
    else:
        boresight = missionframes.signed_toward(missionframes.axis_direction(meshes, spec["mirror"]), toward_centroid, mirror_centroid)
    sunward = missionframes.signed_toward(missionframes.plane_normal(meshes, spec["shield"]), mirror_centroid, shield_centroid)
    r_ba, raw_angle = missionframes.orthonormal_frame(sunward, boresight)
    props = missionframes.mass_properties(meshes)
    vertices, _ = missionframes._weighted_vertices(meshes, MIRROR_MEASURE_CLASSES[name])
    span = vertices.max(axis=0) - vertices.min(axis=0)
    measured = float(np.sort(span)[-1])
    reference = MIRROR_REFERENCE_M[name]
    FRAMES[name] = {"r_ba": r_ba, "boresight_asset": boresight, "sunward_asset": sunward, "raw_angle_deg": raw_angle, "props": props, "mirror_span_m": measured}
    orthonormal = bool(np.allclose(r_ba @ r_ba.T, np.eye(3), atol=1e-9) and np.isclose(np.linalg.det(r_ba), 1.0, atol=1e-9))
    frame_rows.append({
        "craft": name,
        "boresight_asset": np.round(boresight, 4).tolist(),
        "sunward_asset": np.round(sunward, 4).tolist(),
        "raw_angle_deg": round(raw_angle, 2),
        "orthonormal": orthonormal,
        "com_m": np.round(props["com_m"], 3).tolist(),
        "mass_kg": round(props["mass_kg"], 1),
        "mirror_span_m": round(measured, 3),
        "reference_m": reference,
        "span_delta_fraction": round(abs(measured - reference) / reference, 3),
    })
    stage.step(**{k: v for k, v in frame_rows[-1].items() if k != "com_m"})
FRAME_TABLE = pd.DataFrame(frame_rows)
display(FRAME_TABLE)
FRAME_OK = bool(FRAME_TABLE["orthonormal"].all())
DIMENSION_OK = bool((FRAME_TABLE["span_delta_fraction"] <= MF_DIMENSION_TOLERANCE).all())
stage.done("MEASURED" if FRAME_OK and DIMENSION_OK else "FAILED", frame_ok=FRAME_OK, dimension_ok=DIMENSION_OK)

# %% [markdown]
# ### 4.2 Frame Figure
#
# Component centroids with the derived body axes drawn through the center of mass, one panel per craft.

# %%
# draw the derived axes over the component centroids
stage = report.start("FRAME FIGURE", crafts=len(FRAMES))
fig = plt.figure(figsize=(13, 6))
for panel, (name, frame) in enumerate(FRAMES.items(), start=1):
    ax = fig.add_subplot(1, 2, panel, projection="3d")
    for cls in sorted({m.component_class for m in MESHES[name]}):
        centroids = np.array([missionframes.surface_samples(m)[0].mean(axis=0) for m in MESHES[name] if m.component_class == cls])
        ax.scatter(centroids[:, 0], centroids[:, 1], centroids[:, 2], s=6, alpha=0.5)
    com = frame["props"]["com_m"]
    scale = max(2.0, frame["mirror_span_m"])
    for axis, label in ((frame["r_ba"][2], "boresight +z"), (frame["r_ba"][0], "sunward +x")):
        tip = com + axis * scale
        ax.plot([com[0], tip[0]], [com[1], tip[1]], [com[2], tip[2]], linewidth=2.5)
        ax.text(*tip, label, fontsize=8)
    ax.scatter([com[0]], [com[1]], [com[2]], s=60, color=figures.ACCENT, label="center of mass")
    ax.set_title(f"{name}: raw angle {frame['raw_angle_deg']:.1f} deg")
    ax.set_xlabel("x (m)")
    ax.set_ylabel("y (m)")
    ax.set_zlabel("z (m)")
    ax.legend(fontsize=7)
fig.suptitle("Derived body axes through the measured centers of mass")
figures.publish(
    fig,
    RUN.dir("figures") / "mission_frames.png",
    subject="component centroids of both scenes with the derived boresight and sunward axes drawn through the measured centers of mass",
    sidecar={"run_id": RUN.run_id, "frames": {name: {"boresight_asset": frame["boresight_asset"].tolist(), "sunward_asset": frame["sunward_asset"].tolist(), "raw_angle_deg": frame["raw_angle_deg"], "com_m": frame["props"]["com_m"].tolist(), "mirror_span_m": frame["mirror_span_m"]} for name, frame in FRAMES.items()}},
    dpi=FIGURE_DPI,
)
stage.done("MEASURED", crafts=len(FRAMES))

# %% [markdown]
# ## 5. Shield Occlusion Sweep
#
# ### 5.1 Sweep Each Mission Window
#
# In the body frame the sun sits in the sunward-boresight plane at each elongation, so the sweep is purely geometric: seeded samples on the cold classes, parallel rays toward the finite sun disk, the whole massed triangle set as the occluder. Zero unshaded samples at every elongation is the shading certificate.

# %%
# sweep the elongation window for each craft and record the unshaded fractions
TEL.set_phase("occlusion_sweep")
stage = report.start("OCCLUSION SWEEP", crafts=len(FRAMES), samples=MF_COLD_SAMPLES, limb=MF_LIMB_SAMPLES, grid=MF_OCCLUSION_GRID)
SWEEPS = {}
for name, frame in FRAMES.items():
    low, high = ELONGATION_WINDOWS[name]
    elongations = np.linspace(low, high, MF_ELONGATION_STEPS)
    started = time.perf_counter()
    SWEEPS[name] = missionframes.occlusion_sweep(
        meshes=MESHES[name],
        r_ba=frame["r_ba"],
        cold_classes=MF_CLASSES[name]["cold"],
        elongations_deg=elongations,
        sun_angular_radius_deg=MF_SUN_ANGULAR_RADIUS_DEG,
        limb_samples=MF_LIMB_SAMPLES,
        cold_sample_count=MF_COLD_SAMPLES,
        seed=run.PROJECT_SEED,
        grid=MF_OCCLUSION_GRID,
        progress=lambda craft=name, **kw: stage.step(craft=craft, **kw),
    )
    stage.step(craft=name, window_deg=f"{low:.0f}..{high:.0f}", elapsed_s=round(time.perf_counter() - started, 1), worst_unshaded=max(row["unshaded_fraction"] for row in SWEEPS[name]))
SWEEP_TABLE = pd.DataFrame([{"craft": name, **row} for name, rows in SWEEPS.items() for row in rows])
display(SWEEP_TABLE)
SHADING_OK = bool((SWEEP_TABLE["unshaded_fraction"] == 0.0).all())
stage.done("MEASURED" if SHADING_OK else "FAILED", shading_ok=SHADING_OK, rows=len(SWEEP_TABLE))

# %% [markdown]
# ### 5.2 Sweep Figure

# %%
# plot the unshaded fraction across each window
stage = report.start("SWEEP FIGURE", rows=len(SWEEP_TABLE))
fig, ax = plt.subplots(figsize=(9, 4.4))
for name, rows in SWEEPS.items():
    ax.plot([row["elongation_deg"] for row in rows], [row["unshaded_fraction"] for row in rows], marker="o", label=name)
ax.set_xlabel("solar elongation (deg)")
ax.set_ylabel("unshaded cold-sample fraction")
ax.set_ylim(-0.02, 1.0)
ax.set_title(f"Finite-disk shading across the science windows, {MF_COLD_SAMPLES} samples, {MF_LIMB_SAMPLES + 1} disk directions")
ax.legend(fontsize=8)
figures.publish(
    fig,
    RUN.dir("figures") / "occlusion_sweep.png",
    subject="the fraction of cold-side surface samples the structure fails to shade from the finite sun disk at each elongation of each mission window",
    sidecar={"run_id": RUN.run_id, "sweeps": SWEEPS, "cold_samples": MF_COLD_SAMPLES, "limb_samples": MF_LIMB_SAMPLES, "sun_angular_radius_deg": MF_SUN_ANGULAR_RADIUS_DEG},
    dpi=FIGURE_DPI,
)
stage.done("MEASURED", shading_ok=SHADING_OK)

# %% [markdown]
# ## 6. Calibration Artifacts
#
# ### 6.1 Write & Publish
#
# One artifact per craft carrying the frame, the quaternion the flight stages author, the mass properties with the thin-shell note, the dimension checks, the sweep verdict, and full provenance. These publish into the run and attempt interface trees; the tracked copies under `data/calibration/` are promoted from a green run only.

# %%
# write the calibration artifacts and publish them to the interface trees
TEL.set_phase("calibration_artifacts")
stage = report.start("CALIBRATION OUT", crafts=len(FRAMES))
ARTIFACTS = {}
for name, frame in FRAMES.items():
    quat = flightstate.quat_wxyz_from_matrix(frame["r_ba"])
    payload = {
        "schema": "digital-twin-mission-frames-v1",
        "craft": name,
        "scene_package": RECORD_AS[name] or str(SCENE_PACKAGES[name]),
        "scene_package_computed_on": "staged copy bound for scene_package" if RECORD_AS[name] else "scene_package",
        "scene_package_sha256": run.sha256_file(SCENE_PACKAGES[name]),
        "r_ba_rows": frame["r_ba"].tolist(),
        "alignment_quat_wxyz": quat.tolist(),
        "com_m": frame["props"]["com_m"].tolist(),
        "mass_kg": frame["props"]["mass_kg"],
        "inertia_kg_m2": frame["props"]["inertia_kg_m2"].tolist(),
        "mass_model": "cited per-mesh masses spread over triangle areas as a thin shell; volume effects unmodelled",
        "boresight_asset": frame["boresight_asset"].tolist(),
        "sunward_asset": frame["sunward_asset"].tolist(),
        "raw_sunward_boresight_angle_deg": frame["raw_angle_deg"],
        "mirror_span_m": frame["mirror_span_m"],
        "mirror_reference_m": MIRROR_REFERENCE_M[name],
        "classes": {key: list(value) for key, value in MF_CLASSES[name].items() if key != "boresight_kind"},
        "occlusion_sweep": SWEEPS[name],
        "shading_verdict": "PASS" if all(row["unshaded_fraction"] == 0.0 for row in SWEEPS[name]) else "FAIL",
        "elongation_window_deg": list(ELONGATION_WINDOWS[name]),
        "produced_by": {"experiment": EXPERIMENT, "attempt": ATTEMPT["attempt_id"], "run_id": RUN.run_id, "code_commit": GIT["commit"], "config_hash": CONFIG_HASH},
    }
    ARTIFACTS[name] = RUN.write_json(RUN.dir("interface") / f"mission_frames_{name.lower()}.json", payload, role="interface")
    stage.step(craft=name, artifact=ARTIFACTS[name].name, shading=payload["shading_verdict"], quat=[round(part, 6) for part in quat])
INTERFACE_DIR.mkdir(parents=True, exist_ok=True)
for source in ARTIFACTS.values():
    renderstage.publish_layer(source, INTERFACE_DIR / source.name)
stage.done("MEASURED", artifacts=len(ARTIFACTS), attempt_interface=INTERFACE_DIR)

# %% [markdown]
# ## 7. Acceptance & Close-Out
#
# ### 7.1 Acceptance Criteria

# %%
# score every criterion of this stage against a measurement made above
TEL.set_phase("acceptance_and_close_out")
stage = report.start("ACCEPTANCE", experiment=EXPERIMENT, criteria=5)
ACCEPT.record(
    "MF-01",
    "The summed mesh masses reproduce each cited budget total within tolerance",
    passed=MASS_OK,
    measured=" ".join(f"{row['craft']}:mass={row['mass_kg']:.1f}kg delta={row['delta_kg']:.2f}kg" for row in MASS_ROWS) + f" tolerance={MF_MASS_TOLERANCE_KG}kg",
    evidence=" ".join(str(path) for path in ARTIFACTS.values()),
)
ACCEPT.record(
    "MF-02",
    "Each derived frame is orthonormal and right-handed with documented sign rules",
    passed=FRAME_OK,
    measured=" ".join(f"{row['craft']}:orthonormal={row['orthonormal']} raw_angle={row['raw_angle_deg']}deg" for row in FRAME_TABLE.to_dict(orient="records")),
    evidence=str(RUN.dir("figures") / "mission_frames.png"),
)
ACCEPT.record(
    "MF-03",
    "The measured mirror extent agrees with the cited hardware dimension within tolerance",
    passed=DIMENSION_OK,
    measured=" ".join(f"{row['craft']}:span={row['mirror_span_m']}m reference={row['reference_m']}m delta={row['span_delta_fraction']:.1%}" for row in FRAME_TABLE.to_dict(orient="records")) + f" tolerance={MF_DIMENSION_TOLERANCE:.0%}",
    evidence=" ".join(str(path) for path in ARTIFACTS.values()),
)
ACCEPT.record(
    "MF-04",
    "The structure fully shades the cold classes from the finite sun disk at every sweep elongation",
    passed=SHADING_OK,
    measured=f"rows={len(SWEEP_TABLE)} worst_unshaded_fraction={float(SWEEP_TABLE['unshaded_fraction'].max()):.4f}",
    evidence=str(RUN.dir("figures") / "occlusion_sweep.png"),
)
ACCEPT.record(
    "MF-05",
    "Calibration artifacts publish with full provenance for both crafts",
    passed=all(path.exists() for path in ARTIFACTS.values()) and len(ARTIFACTS) == len(SCENE_PACKAGES),
    measured=" ".join(f"{name}:{path.name}" for name, path in ARTIFACTS.items()),
    evidence=str(INTERFACE_DIR),
)
display(ACCEPT.frame())
ACCEPTANCE_PATH = RUN.write_json(RUN.dir("reports") / "acceptance.json", ACCEPT.payload(), role="report")
renderstage.publish_layer(ACCEPTANCE_PATH, INTERFACE_DIR / ACCEPTANCE_PATH.name)
stage.done("MEASURED" if ACCEPT.green else "FAILED", green=ACCEPT.green, **ACCEPT.counts)

# %% [markdown]
# ### 7.2 Run Manifest & Compute

# %%
# write the artifact manifest, stop sampling, and plot what the run consumed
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
    figures.publish(fig, RUN.dir("figures") / "compute_usage.png", subject="CPU, RAM, disk and network across the whole notebook by phase", sidecar={"run_id": RUN.run_id, "samples": len(COMPUTE), "phases": sorted(COMPUTE["phase"].astype(str).unique().tolist())}, dpi=FIGURE_DPI)
    PHASE_TABLE = perf.phase_table(COMPUTE)
    RUN.write_text(RUN.dir("reports") / "phase_compute.csv", PHASE_TABLE.to_csv(index=False), role="table")
    display(PHASE_TABLE)
stage.done("MEASURED", artifacts=len(MANIFEST_ROWS), compute_samples=len(COMPUTE))

# %% [markdown]
# ### 7.3 Run Summary

# %%
# close the run with its identity, its verdict and the elapsed wall clock
ELAPSED_S = time.perf_counter() - NOTEBOOK_STARTED
SUMMARY = {
    **RUN.identity(),
    "run_mode": K.run_mode,
    "attempt": ATTEMPT["attempt_id"],
    "acceptance_green": ACCEPT.green,
    "acceptance_counts": ACCEPT.counts,
    "frames": {name: {"boresight_asset": frame["boresight_asset"].tolist(), "sunward_asset": frame["sunward_asset"].tolist(), "raw_angle_deg": frame["raw_angle_deg"], "com_m": frame["props"]["com_m"].tolist(), "mass_kg": frame["props"]["mass_kg"]} for name, frame in FRAMES.items()},
    "worst_unshaded_fraction": float(SWEEP_TABLE["unshaded_fraction"].max()),
    "artifacts": len(RUN.artifacts),
    "mlflow": TRACKER.state(),
    "elapsed_s": round(ELAPSED_S, 1),
}
SUMMARY_PATH = RUN.write_json(RUN.dir("reports") / "run_summary.json", SUMMARY, role="report")
TRACKER.params({"run_id": RUN.run_id, "config_hash": CONFIG_HASH, "protocol_sha256": ATTEMPT["protocol_sha256"], "run_mode": K.run_mode})
TRACKER.metrics({"acceptance_pass": float(ACCEPT.counts["PASS"]), "acceptance_fail": float(ACCEPT.counts["FAIL"]), "worst_unshaded_fraction": float(SWEEP_TABLE["unshaded_fraction"].max()), "elapsed_s": float(ELAPSED_S)})
TRACKER.artifact(SUMMARY_PATH)
TRACKER.close("FINISHED" if ACCEPT.green else "FAILED")
display(pd.DataFrame([{k: str(v)[:80] for k, v in SUMMARY.items()}]).T.rename(columns={0: "value"}))
CLOSE_STATUS = "MEASURED" if ACCEPT.green else "FAILED"
print(f"[{EXPERIMENT} done] status={CLOSE_STATUS} green={ACCEPT.green} artifacts={len(RUN.artifacts)} root={RUN.root} elapsed_s={ELAPSED_S:,.1f}", flush=True)

# %% [markdown]
# ### 7.4 Feeds Into
#
# `flight_epoch_replay` consumes the promoted `data/calibration/mission_frames_<target>.json` to author calibrated geometry alignment and to score its shield-shading criterion; `force_attitude_dynamics_v1` consumes the inertia tensor; `release_gate_v1` regenerates the published `coordinate_frames.md` from these artifacts at the next release.
