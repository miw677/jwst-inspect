# %% [markdown]
# # Mission Scene Consumer V1
#
# Reuse and reproduction study, experiment `mission_scene_consumer_v1`, task cards G1-09 and G1-25. The run reads the published `mission_scene` package, selects target and scenario through configuration only, flies a survey arc on each target's standoff shell at the contract survey speed and capture rate, renders every frame under RTX path tracing with its telemetry row, and replays the frames against the telemetry. The Roman pilot renders the Roman camera rig through the same package. Protocol `research/studies/reuse_reproduction/protocols/mission_scene_consumer_v1.md`.

# %% [markdown]
# ## Contents
#
# - [1. Setup & Provenance](#1-setup--provenance)
# - [2. Parameters](#2-parameters)
# - [3. Package & Integration Checks](#3-package--integration-checks)
# - [4. Survey Arcs & Telemetry](#4-survey-arcs--telemetry)
# - [5. Rendering](#5-rendering)
# - [6. Sensor-Fed Replay](#6-sensor-fed-replay)
# - [7. Roman Pilot](#7-roman-pilot)
# - [8. Acceptance & Close-Out](#8-acceptance--close-out)

# %% [markdown]
# ## 1. Setup & Provenance
#
# ### 1.1 Imports & Environment
#
# The pinned kernel, the package harness and the container step runner the renders go through.

# %%
# imports
import csv  # package tables
import hashlib  # file digests
import json  # records
import math  # arc kinematics
import os  # environment knobs and attempt binding
import platform  # runtime identity
import re  # release root names
import subprocess  # camera rig derivation
import sys  # interpreter identity
import time  # wall-clock
from pathlib import Path  # every path in this run

import matplotlib.pyplot as plt  # figures
import numpy as np  # buffers
import pandas as pd  # tables
import yaml  # contract and envelope configuration
from IPython.display import display  # dataframe display
from pxr import Gf, Sdf, Usd, UsdGeom  # stage reads and session roots

import dtlib  # package root
from dtlib import acceptance, allocation, config, container, figures, kitcontract, perf, report, run, telemetry  # harness
from programs.exposure import ExposureSettings  # the exposure a Kit contract declares

NOTEBOOK_STARTED = time.perf_counter()
EXPERIMENT = "mission_scene_consumer_v1"
STUDY = "reuse_reproduction"
TEAM_ROOT = Path(dtlib.__file__).resolve().parents[2]
report.defined("ENV", experiment=EXPERIMENT, study=STUDY, python=platform.python_version(), executable=sys.executable, numpy=np.__version__, pandas=pd.__version__, team_root=TEAM_ROOT)

# %% [markdown]
# ### 1.2 Allocation
#
# The renders run as container steps on the granted device; the run refuses to start without one.

# %%
# read the granted allocation
GRANTED = allocation.detect()
display(pd.DataFrame([{"job_id": GRANTED.job_id or "absent", "source": GRANTED.source, "shards": GRANTED.shards, "budget_mib": GRANTED.budget_mib, "cpus": GRANTED.cpus, "device_uuid": (GRANTED.device_uuids[0] if GRANTED.device_uuids else "absent")}]).T.rename(columns={0: "value"}))
if not (GRANTED.in_allocation and GRANTED.device_uuids):
    raise RuntimeError(f"no granted device (in_allocation={GRANTED.in_allocation}); run inside a shard grant")
report.defined("ALLOC", in_allocation=GRANTED.in_allocation, budget_mib=GRANTED.budget_mib, device=GRANTED.device_uuids[0])

# %% [markdown]
# ### 1.3 Attempt Binding & Seed
#
# The run binds to the attempt allocated for this experiment and seeds every library from the project seed.

# %%
# bind the run to its allocated attempt
ATTEMPT_ROOT = Path(os.environ["DT_ATTEMPT_ROOT"])
ATTEMPT = json.loads((ATTEMPT_ROOT / "attempt.json").read_text(encoding="utf-8"))
if ATTEMPT["experiment"] != EXPERIMENT:
    raise ValueError(f"attempt {ATTEMPT['attempt_id']} was allocated for {ATTEMPT['experiment']}, not {EXPERIMENT}")
WORKSPACE = ATTEMPT_ROOT / "outputs"
WORKSPACE.mkdir(parents=True, exist_ok=True)
SEEDED = run.seed_everything()
GIT = run.git_identity(TEAM_ROOT)
report.defined("ATTEMPT", attempt=ATTEMPT["attempt_id"], protocol_sha256=ATTEMPT["protocol_sha256"][:16], seed=run.PROJECT_SEED, code_commit=GIT["commit"][:12], worktree=GIT["state"])

# %% [markdown]
# ### 1.4 Telemetry
#
# Compute sampling starts here and runs to the close-out cell.

# %%
# start the compute sampler bound to the granted device
SAMPLER = telemetry.Sampler(interval_s=float(os.environ.get("DT_TELEMETRY_INTERVAL_S", "5")), device_uuid=GRANTED.device_uuids[0]).start()
SAMPLER.set_phase("setup")
print(f"[TELEMETRY start] interval_s={SAMPLER.interval_s} device={SAMPLER.device_uuid} phase=setup")

# %% [markdown]
# ## 2. Parameters
#
# Every input and tunable from the common layer and this experiment's layer, plus the survey kinematics read from the mission envelope and the encounter configuration the contract cites.

# %%
# resolve and freeze the configuration
K = config.Registry(EXPERIMENT, [TEAM_ROOT / "config" / "common" / "pipeline.yaml", TEAM_ROOT / "config" / "experiments" / f"{EXPERIMENT}.yaml"])
RUN_MODE = K.run_mode
PACKAGE = Path(K("MISSION_PACKAGE", "/data/shared/assets/digital_twin/mission_scene/versions/v3"))
# the file-name pattern of a target release root, so the consumer finds whichever pinned release the mission root composes
RELEASE_ROOT_PATTERN = re.compile(K("MISSION_RELEASE_ROOT_PATTERN", r"_inspect_scene_v[0-9_]+\.usda$"))
TARGETS = config.as_str_list(K("MISSION_TARGETS", "jwst,roman"))
SCENARIO = K("MISSION_SCENARIO", "combined_full")
LIGHTING = K("MISSION_LIGHTING", "mirror_specular")
ARC_FRAMES = K("MISSION_ARC_FRAMES", 12, int, test=K("MISSION_ARC_FRAMES_TEST", 3, int))
WIDTH = K("MISSION_RENDER_WIDTH", 1920, int)
HEIGHT = K("MISSION_RENDER_HEIGHT", 1080, int)
SPP = K("MISSION_RENDER_SPP", 128, int, test=K("MISSION_RENDER_SPP_TEST", 8, int))
POSE_TOL_M = K("MISSION_POSE_TOLERANCE_M", 0.001, float)
TIME_TOL_S = K("MISSION_TIME_TOLERANCE_S", 1e-6, float)
MIN_TARGET_FRACTION = K("MISSION_MIN_TARGET_FRACTION", 0.01, float)
UNIT_RTOL = K("MISSION_UNIT_RTOL", 1e-6, float)
OPERATOR_BACKOFF = K("MISSION_OPERATOR_BACKOFF", 1.35, float)
MIRROR_CLASS = K("MISSION_MIRROR_CLASS", "primary_mirror")
FIGURE_DPI = K("MISSION_FIGURE_DPI", 150, int)
STALL_S = K("MISSION_STALL_S", 1800.0, float)
DENOISER = K("RENDER_DENOISER", True, config.as_bool)
KIT_EXPERIENCE = K("KIT_EXPERIENCE", "/isaac-sim/apps/isaacsim.exp.base.kit")
LADDER = {"ladder": K("EXPOSURE_LADDER", "2.0,2e-9,1"), "spp": K("EXPOSURE_LADDER_SPP", 32, int), "band": f"{K('EXPOSURE_BAND_LOW', 0.05, float)},{K('EXPOSURE_BAND_HIGH', 0.90, float)}",
          "target_median": K("EXPOSURE_TARGET_MEDIAN", 0.2121, float), "clipped_max": K("EXPOSURE_CLIPPED_MAX", 0.25, float), "subject_min_fraction": K("EXPOSURE_SUBJECT_MIN_FRACTION", 0.02, float)}


def target_layer_value(target: str, name: str):
    """A knob's value in the target's own layer, or None when that layer leaves it to the common one."""
    entry = (yaml.safe_load((TEAM_ROOT / "config" / "targets" / target / "target.yaml").read_text(encoding="utf-8")).get("knobs") or {}).get(name)
    return entry.get("value") if isinstance(entry, dict) else entry


# each target calibrates on its own geometry, so a bracket its target layer declares outranks the common one for that target's launches
TARGET_LADDERS = {t: K(f"MISSION_EXPOSURE_LADDER_{t.upper()}", target_layer_value(t, "EXPOSURE_LADDER") or LADDER["ladder"], test=target_layer_value(t, "EXPOSURE_LADDER_TEST")) for t in TARGETS}
CONFIG_HASH = K.freeze()
RUN = run.Run.open(EXPERIMENT, WORKSPACE / "runs", CONFIG_HASH, run_mode=RUN_MODE, subdirs=("figures", "tables", "stages", "renders"), resolved_config_yaml=K.to_yaml())
ACCEPT = acceptance.Sheet(EXPERIMENT)
ENVELOPE = yaml.safe_load((TEAM_ROOT / "config" / "common" / "mission_envelope.yaml").read_text(encoding="utf-8"))
CAPTURE_RATE_HZ = float(ENVELOPE["knobs"]["SURVEY_CAPTURE_RATE_HZ"]["value"]) if "knobs" in ENVELOPE else float(ENVELOPE["SURVEY_CAPTURE_RATE_HZ"])
ENCOUNTER = {t: json.loads((TEAM_ROOT / "config" / "observatory" / f"encounter_{t}.json").read_text(encoding="utf-8"))["parameters"] for t in TARGETS}
print(f"[PARAMS] mode={RUN_MODE} package={PACKAGE} targets={TARGETS} scenario={SCENARIO} lighting={LIGHTING} frames={ARC_FRAMES} {WIDTH}x{HEIGHT} spp={SPP} capture_rate_hz={CAPTURE_RATE_HZ} survey_speed_m_s={ {t: ENCOUNTER[t]['survey_speed_m_s'] for t in TARGETS} } config_hash={CONFIG_HASH[:12]} run={RUN.run_id}")
print(f"[PARAMS] exposure ladders (max s, min s, stop step) per target={TARGET_LADDERS} band={LADDER['band']} target_median={LADDER['target_median']}")

# %% [markdown]
# ## 3. Package & Integration Checks
#
# ### 3.1 Package Identity
#
# The consumer names the version folder it read and the digest of every file the run depends on.

# %%
# read the package records
SAMPLER.set_phase("package")
PUBLICATION = json.loads((PACKAGE / "PUBLICATION.json").read_text(encoding="utf-8"))
CHECKS = json.loads((PACKAGE / "CHECKS.json").read_text(encoding="utf-8"))
ROOT = PACKAGE / CHECKS["root"]
SCENARIOS = pd.read_csv(PACKAGE / "SCENARIOS.csv")
PACKAGE_CHECKS = pd.read_csv(PACKAGE / "CHECKS.csv")
IDENTITY = {"package": str(PACKAGE), "manifest_sha256": PUBLICATION.get("manifest_sha256"), "root": ROOT.name, "root_sha256": hashlib.sha256(ROOT.read_bytes()).hexdigest(), "root_sha256_recorded": CHECKS["root_sha256"]}
display(pd.DataFrame([IDENTITY]).T.rename(columns={0: "value"}))
display(SCENARIOS)
print(f"[PACKAGE] root={ROOT} sha_matches={IDENTITY['root_sha256'] == IDENTITY['root_sha256_recorded']} scenarios={len(SCENARIOS)} recorded_checks={len(PACKAGE_CHECKS)} recorded_passed={bool(PACKAGE_CHECKS['passed'].all())}")

# %% [markdown]
# ### 3.2 Integration Checks Rerun
#
# Every target and scenario combination is reopened from the published root, selected only through its variant sets, and must compose one telescope, the inspector on its standoff shell outside keep-out, and the lighting presets.

# %%
# reopen every combination through variant selection alone
def open_variant(target: str, scenario: str | None = None) -> Usd.Stage:
    """Open the published root with the target and scenario selected on the session layer."""
    stage = Usd.Stage.Open(str(ROOT), Usd.Stage.LoadAll)
    world = stage.GetPrimAtPath("/World")
    with Usd.EditContext(stage, stage.GetSessionLayer()):
        world.GetVariantSets().GetVariantSet("target").SetVariantSelection(target)
        if scenario:
            world.GetVariantSets().GetVariantSet("scenario").SetVariantSelection(scenario)
    return stage


RECHECK = []
RECHECK_STAGE = report.start("RECHECK", combinations=len(PACKAGE_CHECKS), root=ROOT.name)
for row in report.track(RECHECK_STAGE, list(PACKAGE_CHECKS.itertuples(index=False)), total=len(PACKAGE_CHECKS)):
    scenario = row.scenario if isinstance(row.scenario, str) and row.scenario else None
    stage = open_variant(row.target, scenario)
    inspector = stage.GetPrimAtPath("/World/Inspector")
    position = UsdGeom.Xformable(inspector).ComputeLocalToWorldTransform(Usd.TimeCode.Default()).ExtractTranslation()
    shell = stage.GetPrimAtPath("/World/Zones/StandoffShell")
    centre = UsdGeom.Xformable(shell).ComputeLocalToWorldTransform(Usd.TimeCode.Default()).ExtractTranslation()
    radius = float(shell.GetAttribute("radius").Get())
    keep_out = float(stage.GetPrimAtPath("/World/Zones/KeepOutShell").GetAttribute("radius").Get())
    mirrors = sum(1 for c in stage.GetPrimAtPath("/World").GetChildren() if c.GetName() == "PrimaryMirror")
    presets = stage.GetPrimAtPath("/World/Environment").GetVariantSets().GetVariantSet("lighting").GetVariantNames()
    distance = (Gf.Vec3d(position) - Gf.Vec3d(centre)).GetLength()
    RECHECK.append({"target": row.target, "scenario": scenario or "", "mirror_roots": mirrors, "inspector_m": round(distance, 6), "shell_m": round(radius, 6), "keep_out_m": round(keep_out, 6), "lighting": LIGHTING in presets, "passed": mirrors == 1 and math.isclose(distance, radius, rel_tol=1e-6) and distance > keep_out and LIGHTING in presets})
    print(f"[RECHECK] target={row.target} scenario={scenario or '-'} passed={RECHECK[-1]['passed']} inspector_m={distance:.3f} shell_m={radius:.3f} keep_out_m={keep_out:.3f}")
RECHECK = pd.DataFrame(RECHECK)
RECHECK.to_csv(RUN.dir("tables") / "integration_recheck.csv", index=False)
RECHECK_STAGE.done(passed=int(RECHECK["passed"].sum()), of=len(RECHECK))
display(RECHECK)

# %% [markdown]
# ## 4. Survey Arcs & Telemetry
#
# ### 4.1 Arc Kinematics
#
# Each arc starts at the published inspector placement and advances about the stage up axis by the angle the survey speed covers in one capture period, so every telemetry step is a contract-rate step at contract speed.

# %%
# derive the survey arc and its telemetry rows per target
SAMPLER.set_phase("telemetry")
PERIOD_S = 1.0 / CAPTURE_RATE_HZ


def lighting_record(target: str) -> dict:
    """The release's measured exposure and sun direction for the configured preset."""
    stage = open_variant(target)
    env = stage.GetPrimAtPath("/World/Environment")
    with Usd.EditContext(stage, stage.GetSessionLayer()):
        env.GetVariantSets().GetVariantSet("lighting").SetVariantSelection(LIGHTING)
    sun = env.GetAttribute("lighting:sunDirection").Get()
    roots = sorted({layer.realPath for layer in stage.GetUsedLayers() if layer.realPath and RELEASE_ROOT_PATTERN.search(Path(layer.realPath).name)})
    if len(roots) != 1:
        raise RuntimeError(f"target {target} composes {len(roots)} release roots matching {RELEASE_ROOT_PATTERN.pattern}: {roots}")
    release = Path(roots[0]).parent
    exposure = json.loads((release / "lighting_exposure_v1.json").read_text(encoding="utf-8"))["presets"][LIGHTING]
    return {"release": release, "root": Path(roots[0]), "exposure": exposure, "sun_direction": [float(v) for v in sun] if sun is not None else None}


ARCS, TELEMETRY, LIGHT = {}, [], {}
ARC_STAGE = report.start("ARCS", targets=len(TARGETS), frames=ARC_FRAMES, period_s=PERIOD_S)
for target in report.track(ARC_STAGE, TARGETS, total=len(TARGETS)):
    stage = open_variant(target)
    placed = Gf.Vec3d(UsdGeom.Xformable(stage.GetPrimAtPath("/World/Inspector")).ComputeLocalToWorldTransform(Usd.TimeCode.Default()).ExtractTranslation())
    centre = Gf.Vec3d(UsdGeom.Xformable(stage.GetPrimAtPath("/World/Zones/StandoffShell")).ComputeLocalToWorldTransform(Usd.TimeCode.Default()).ExtractTranslation())
    body = UsdGeom.BBoxCache(Usd.TimeCode.Default(), [UsdGeom.Tokens.default_, UsdGeom.Tokens.render]).ComputeWorldBound(stage.GetPrimAtPath("/World/Inspector")).ComputeAlignedRange()
    body_radius = 0.5 * (body.GetMax() - body.GetMin()).GetLength()
    # The sensor rides just outside the inspector's own bound on the line to the target, so the body never enters the frame.
    start = placed + (centre - placed).GetNormalized() * body_radius
    offset = start - centre
    radius = offset.GetLength()
    horizontal = math.hypot(offset[0], offset[1])
    if horizontal == 0.0:
        raise ValueError(f"{target} inspector lies on the up axis through the shell centre, so an arc about that axis is undefined")
    speed = float(ENCOUNTER[target]["survey_speed_m_s"])
    step = speed * PERIOD_S / horizontal
    LIGHT[target] = lighting_record(target)
    ARCS[target] = {"centre": list(centre), "placed": list(placed), "body_radius_m": body_radius, "radius_m": radius, "step_rad": step, "speed_m_s": speed}
    for k in range(ARC_FRAMES):
        a = step * k
        rot = Gf.Vec3d(offset[0] * math.cos(a) - offset[1] * math.sin(a), offset[0] * math.sin(a) + offset[1] * math.cos(a), offset[2])
        pos = centre + rot
        vel = Gf.Vec3d(-rot[1], rot[0], 0.0).GetNormalized() * speed
        TELEMETRY.append({"target": target, "scenario": SCENARIO if target == "jwst" else "", "frame": k, "view": f"{target}__arc_{k:03d}", "t_s": k * PERIOD_S, "x_m": pos[0], "y_m": pos[1], "z_m": pos[2],
                          "vx_m_s": vel[0], "vy_m_s": vel[1], "vz_m_s": vel[2], "range_to_centre_m": (pos - centre).GetLength(), "lighting": LIGHTING, "sun_direction": json.dumps(LIGHT[target]["sun_direction"]), "exposure_time_s": LIGHT[target]["exposure"]["exposure_time_s"]})
    print(f"[ARC] target={target} body_radius_m={body_radius:.3f} radius_m={radius:.3f} step_deg={math.degrees(step):.5f} period_s={PERIOD_S} speed_m_s={speed} frames={ARC_FRAMES} exposure_s={LIGHT[target]['exposure']['exposure_time_s']}")
TELEMETRY = pd.DataFrame(TELEMETRY)
TELEMETRY.to_csv(RUN.dir("tables") / "telemetry.csv", index=False)
ARC_STAGE.done(rows=len(TELEMETRY), targets=len(ARCS))
display(TELEMETRY.head(6))

# %% [markdown]
# ### 4.2 Session Roots
#
# One session root per target sublayers the published root and selects the target, the scenario and the lighting preset, so the consumer chooses everything through configuration.

# %%
# write one session root per target over the published root
def session_root(target: str) -> Path:
    """A layer that sublayers the published root, carries its stage metadata, and selects the target, scenario and lighting variants."""
    path = RUN.dir("stages") / f"{target}.usda"
    layer = Sdf.Layer.CreateNew(str(path))
    layer.subLayerPaths = [str(ROOT)]
    stage = Usd.Stage.Open(layer)
    # stage metadata comes from the root layer only, so a sublayering session root must restate the published units and axis
    UsdGeom.SetStageMetersPerUnit(stage, ROOT_METERS_PER_UNIT)
    UsdGeom.SetStageUpAxis(stage, ROOT_UP_AXIS)
    world = stage.GetPrimAtPath("/World")
    stage.SetDefaultPrim(world)
    world.GetVariantSets().GetVariantSet("target").SetVariantSelection(target)
    if target == "jwst":
        world.GetVariantSets().GetVariantSet("scenario").SetVariantSelection(SCENARIO)
    stage.GetPrimAtPath("/World/Environment").GetVariantSets().GetVariantSet("lighting").SetVariantSelection(LIGHTING)
    layer.Save()
    return path


ROOT_STAGE = Usd.Stage.Open(str(ROOT), load=Usd.Stage.LoadNone)
ROOT_METERS_PER_UNIT = UsdGeom.GetStageMetersPerUnit(ROOT_STAGE)
ROOT_UP_AXIS = UsdGeom.GetStageUpAxis(ROOT_STAGE)
SESSION_STAGE = report.start("SESSION ROOTS", targets=len(TARGETS), root=ROOT.name, lighting=LIGHTING)
STAGES = {t: session_root(t) for t in TARGETS}
for t, p in report.track(SESSION_STAGE, list(STAGES.items()), total=len(STAGES)):
    reopened = Usd.Stage.Open(str(p), load=Usd.Stage.LoadNone)
    if UsdGeom.GetStageMetersPerUnit(reopened) != ROOT_METERS_PER_UNIT or UsdGeom.GetStageUpAxis(reopened) != ROOT_UP_AXIS:
        raise RuntimeError(f"session root {p} reads metersPerUnit={UsdGeom.GetStageMetersPerUnit(reopened)} upAxis={UsdGeom.GetStageUpAxis(reopened)}, published root {ROOT_METERS_PER_UNIT} {ROOT_UP_AXIS}")
print(f"[STAGES] {[str(p.name) for p in STAGES.values()]} metersPerUnit={ROOT_METERS_PER_UNIT} upAxis={ROOT_UP_AXIS}")
SESSION_STAGE.done(roots=len(STAGES))

# %% [markdown]
# ## 5. Rendering
#
# ### 5.1 Views
#
# Sensor views sit on the telemetry positions and look at the shell centre; the operator view sits behind the inspector on its line to the centre; the Roman rig views come from `config/targets/roman/camera_rig.yaml` measured on the Roman release.

# %%
# write the views of every launch
SAMPLER.set_phase("views")
VIEWS = {}
VIEW_STAGE = report.start("VIEWS", targets=len(TARGETS), operator_backoff=OPERATOR_BACKOFF)
for target in report.track(VIEW_STAGE, TARGETS, total=len(TARGETS)):
    centre = ARCS[target]["centre"]
    arc = [{"name": r.view, "position": [r.x_m, r.y_m, r.z_m], "look_at": centre} for r in TELEMETRY[TELEMETRY["target"] == target].itertuples()]
    placed = np.array(ARCS[target]["placed"])
    behind = placed + (placed - np.array(centre)) * OPERATOR_BACKOFF
    VIEWS[target] = arc
    VIEWS[f"{target}_operator"] = [{"name": f"{target}__operator", "position": behind.tolist(), "look_at": centre}]
RIG = []
if "roman" in TARGETS:
    rig_dir = RUN.dir("stages") / "roman_rig"
    rig_dir.mkdir(exist_ok=True)
    subprocess.run([sys.executable, "-m", "programs.camera_rig", "--stage", str(LIGHT["roman"]["root"]), "--config", str(TEAM_ROOT / "config" / "targets" / "roman" / "camera_rig.yaml"),
                    "--out-usda", str(rig_dir / "cameras.usda"), "--out-json", str(rig_dir / "views.json"), "--report", str(rig_dir / "rig_report.json")], cwd=TEAM_ROOT, capture_output=True, text=True, check=True)
    RIG = json.loads((rig_dir / "views.json").read_text(encoding="utf-8"))
    for v in RIG:
        v["name"] = f"roman__rig__{v['name']}"
    print(f"[RIG] roman views={len(RIG)} names={[v['name'] for v in RIG]}")
# an arc launch and an operator launch each calibrate one exposure on their own first view; the rig keeps the release's exposure and its calibration view, measured on that same geometry
LAUNCH_SPECS = {}
for t in TARGETS:
    LAUNCH_SPECS[t] = {"target": t, "views": VIEWS[t], "exposure_mode": "ladder", "calibration_view": VIEWS[t][0]["name"]}
    LAUNCH_SPECS[f"{t}_operator"] = {"target": t, "views": VIEWS[f"{t}_operator"], "exposure_mode": "ladder", "calibration_view": VIEWS[f"{t}_operator"][0]["name"]}
if RIG:
    LAUNCH_SPECS["roman_rig"] = {"target": "roman", "views": RIG, "exposure_mode": "fixed", "calibration_view": f"roman__rig__{LIGHT['roman']['exposure']['calibration_view']}"}
for tag, spec in LAUNCH_SPECS.items():
    path = RUN.dir("renders") / f"views_{tag}.json"
    path.write_text(json.dumps(spec["views"], indent=1), encoding="utf-8")
    print(f"[VIEWS] launch={tag} target={spec['target']} views={len(spec['views'])} exposure_mode={spec['exposure_mode']} path={path}")
VIEW_STAGE.done(launches=len(LAUNCH_SPECS), views=sum(len(spec["views"]) for spec in LAUNCH_SPECS.values()))

# %% [markdown]
# ### 5.2 Path-Traced Captures
#
# Each target's arc and its operator view are separate Kit launches that each calibrate one exposure on their own first view, and the Roman rig is a launch at the release's own measured exposure with the release's calibration view; every launch runs in the pinned container at the published validation resolution and samples, with the default buffers.

# %%
# render every launch as a container step
SAMPLER.set_phase("render")
LAUNCHES = []
RENDER_STAGE = report.start("RENDER", launches=len(LAUNCH_SPECS), spp=SPP, resolution=f"{WIDTH}x{HEIGHT}")
for tag, spec in report.track(RENDER_STAGE, list(LAUNCH_SPECS.items()), total=len(LAUNCH_SPECS)):
    target, views = spec["target"], spec["views"]
    out = RUN.dir("renders") / tag
    out.mkdir(exist_ok=True)
    exposure = LIGHT[target]["exposure"]
    report_path = out / "capture_report.json"
    # the Kit contract declares the release's measured exposure for the preset and the common denoiser state
    settings = ExposureSettings(tonemap_op=int(exposure["tonemap_op"]), film_iso=float(exposure["film_iso"]), f_number=float(exposure["f_number"]), responsivity=float(exposure["responsivity"]), srgb_to_gamma=bool(exposure["srgb_to_gamma"]), exposure_time_s=float(exposure["exposure_time_s"]))
    contract_path = out / "kit_contract.json"
    contract_path.write_text(json.dumps(kitcontract.build(exposure=settings, denoiser=DENOISER, experience=KIT_EXPERIENCE), indent=2) + "\n", encoding="utf-8")
    command = [container.PYTHON, "-m", "programs.capture_suite", "--stage", str(STAGES[target]), "--out-dir", str(out), "--views", str(RUN.dir("renders") / f"views_{tag}.json"),
               "--width", str(WIDTH), "--height", str(HEIGHT), "--total-spp", str(SPP), "--report", str(report_path), "--contract", str(contract_path),
               "--exposure-mode", spec["exposure_mode"], "--exposure-scope", "set", "--exposure-calibration-view", spec["calibration_view"], "--exposure-ladder", str(TARGET_LADDERS[target]),
               "--exposure-ladder-spp", str(LADDER["spp"]), "--exposure-band", LADDER["band"], "--exposure-target-median", str(LADDER["target_median"]),
               "--exposure-clipped-max", str(LADDER["clipped_max"]), "--exposure-subject-min-fraction", str(LADDER["subject_min_fraction"]),
               "--exposure-time-s", str(exposure["exposure_time_s"]), "--tonemap-op", str(exposure["tonemap_op"]), "--film-iso", str(exposure["film_iso"]),
               "--f-number", str(exposure["f_number"]), "--responsivity", str(exposure["responsivity"]), "--srgb-to-gamma" if exposure["srgb_to_gamma"] else "--no-srgb-to-gamma", "--png", "container"]
    started = time.perf_counter()
    print(f"[RENDER launch] tag={tag} views={len(views)} stage={STAGES[target].name} spp={SPP} exposure_s={exposure['exposure_time_s']} log={out / 'capture.log'}", flush=True)
    container.run_step(command, log_path=out / "capture.log", workdir=TEAM_ROOT, mounts=(*container.default_mounts(EXPERIMENT), (TEAM_ROOT.parent, TEAM_ROOT.parent)),
                       env={"DT_KIT_CONTRACT": str(contract_path), "DT_CAPTURE_STAGE_RECORD": "relative"}, cache_name=EXPERIMENT, timeout_s=float("inf"), heartbeat_s=60.0, check=True)
    status = json.loads(report_path.read_text(encoding="utf-8")).get("status")
    capture = json.loads(report_path.read_text(encoding="utf-8"))
    LAUNCHES.append({"tag": tag, "target": target, "views": len(views), "exposure_mode": spec["exposure_mode"], "status": status, "failure": capture.get("failure"), "seconds": round(time.perf_counter() - started, 1)})
    print(f"[RENDER done] tag={tag} status={status} seconds={LAUNCHES[-1]['seconds']} failure={capture.get('failure')}", flush=True)
LAUNCHES = pd.DataFrame(LAUNCHES)
LAUNCHES.to_csv(RUN.dir("tables") / "launches.csv", index=False)
RENDER_STAGE.done(launches=len(LAUNCHES), measured=int((LAUNCHES["status"] == "MEASURED").sum()))
display(LAUNCHES)
if not (LAUNCHES["status"] == "MEASURED").all():
    raise RuntimeError(f"a capture launch failed: {LAUNCHES[LAUNCHES['status'] != 'MEASURED'][['tag', 'status', 'failure']].to_dict(orient='records')}")
# the telemetry carries the exposure each frame was actually rendered at
TELEMETRY["exposure_time_s"] = [json.loads((RUN.dir("renders") / r.target / f"{r.view}.sidecar.json").read_text(encoding="utf-8"))["exposure"]["exposure_time_s"] for r in TELEMETRY.itertuples()]
TELEMETRY.to_csv(RUN.dir("tables") / "telemetry.csv", index=False)
print(f"[TELEMETRY exposure] per target={TELEMETRY.groupby('target')['exposure_time_s'].unique().to_dict()}")

# %% [markdown]
# ## 6. Sensor-Fed Replay
#
# ### 6.1 Synchronization
#
# The replay reads the frames in telemetry order and matches each to its sidecar: the rendered camera position must equal the telemetry position, every timestamp step must equal the capture period, and every frame must exist.

# %%
# replay each arc against its telemetry
SAMPLER.set_phase("replay")


def semantic_ids(out: Path, sidecar: dict) -> dict[int, str]:
    """The semantic id to class map the capture wrote beside a view."""
    labels = json.loads((out / sidecar["labels_json"]).read_text(encoding="utf-8"))
    return {int(k): v.get("class", "") for k, v in labels["annotators"]["semantic_segmentation"]["idToLabels"].items()}


REPLAY = []
REPLAY_STAGE = report.start("REPLAY", frames=len(TELEMETRY), targets=len(TARGETS))
for row in report.track(REPLAY_STAGE, list(TELEMETRY.itertuples(index=False)), total=len(TELEMETRY)):
    out = RUN.dir("renders") / row.target
    sidecar = json.loads((out / f"{row.view}.sidecar.json").read_text(encoding="utf-8"))
    cam = np.array(sidecar["camera_to_world"])[3, :3]
    gap = float(np.linalg.norm(cam - np.array([row.x_m, row.y_m, row.z_m])))
    depth = np.load(out / sidecar["buffers"]["distance_to_camera"]["path"])
    semantic = np.load(out / sidecar["buffers"]["semantic_segmentation"]["path"])
    id_labels = semantic_ids(out, sidecar)
    background = [i for i, c in id_labels.items() if c in ("BACKGROUND", "UNLABELLED")]
    target_px = ~np.isin(semantic, background) & np.isfinite(depth) & (depth > 0)
    fraction = float(target_px.mean())
    median_depth = float(np.median(depth[target_px])) if target_px.any() else float("nan")
    keep_out = float(RECHECK.loc[RECHECK["target"] == row.target, "keep_out_m"].iloc[0])
    REPLAY.append({"target": row.target, "frame": row.frame, "t_s": row.t_s, "pose_gap_m": gap, "target_fraction": fraction, "median_target_depth_m": median_depth, "range_to_centre_m": row.range_to_centre_m,
                   "keep_out_m": keep_out, "meters_per_scene_unit": float(sidecar["camera_params"]["metersPerSceneUnit"])})
REPLAY = pd.DataFrame(REPLAY)
REPLAY["dt_s"] = REPLAY.groupby("target")["t_s"].diff()
REPLAY.to_csv(RUN.dir("tables") / "replay.csv", index=False)
REPLAY_STAGE.done(frames=len(REPLAY))
display(REPLAY)
print(f"[REPLAY] frames={len(REPLAY)} max_pose_gap_m={REPLAY['pose_gap_m'].max():.3e} min_target_fraction={REPLAY['target_fraction'].min():.4f} dt_range={REPLAY['dt_s'].min()}..{REPLAY['dt_s'].max()} period_s={PERIOD_S}")

# %% [markdown]
# ### 6.2 Replay Figure
#
# The target's share of each frame and its median depth against the telemetry range, per target, and the first and last frame of each arc.

# %%
# draw the replay summary and frame strip
FIGURE_STAGE = report.start("REPLAY FIGURE", targets=len(TARGETS), frames=len(REPLAY))
fig, axes = plt.subplots(1 + len(TARGETS), 2, figsize=(13, 4 + 3.2 * len(TARGETS)))
for target, group in REPLAY.groupby("target"):
    axes[0, 0].plot(group["t_s"], group["target_fraction"], marker="o", label=target)
    axes[0, 1].plot(group["t_s"], group["median_target_depth_m"], marker="o", label=f"{target} median depth")
    axes[0, 1].plot(group["t_s"], group["range_to_centre_m"], linestyle="--", label=f"{target} range to centre")
axes[0, 0].set(title="target share of each sensor frame", xlabel="telemetry time (s)", ylabel="fraction")
axes[0, 1].set(title="median target depth against telemetry range", xlabel="telemetry time (s)", ylabel="m")
axes[0, 0].legend()
axes[0, 1].legend(fontsize=7)
for i, target in report.track(FIGURE_STAGE, list(enumerate(TARGETS, start=1)), total=len(TARGETS)):
    frames = TELEMETRY[TELEMETRY["target"] == target]["view"].tolist()
    for j, view in enumerate([frames[0], frames[-1]]):
        axes[i, j].imshow(plt.imread(RUN.dir("renders") / target / f"{view}__rgb.png"))
        axes[i, j].set_title(view)
        axes[i, j].axis("off")
FIG_REPLAY = figures.publish(fig, RUN.dir("figures") / "replay.png", subject="sensor-fed replay of each survey arc: target share, depth against telemetry range, first and last frames", sidecar={"replay": REPLAY.to_dict(orient="records"), "arcs": ARCS}, dpi=FIGURE_DPI)
print(f"[FIGURE] {FIG_REPLAY}")
FIGURE_STAGE.done(figure=FIG_REPLAY)

# %% [markdown]
# ## 7. Roman Pilot
#
# The Roman rig views rendered through the mission package, with the primary-mirror share of each mirror view and the operator view of each target.

# %%
# score the Roman rig views and show the operator views
ROMAN = []
ROMAN_STAGE = report.start("ROMAN RIG", views=len(RIG), mirror_class=MIRROR_CLASS)
if "roman" in TARGETS:
    out = RUN.dir("renders") / "roman_rig"
    for v in report.track(ROMAN_STAGE, RIG, total=len(RIG)):
        sidecar = json.loads((out / f"{v['name']}.sidecar.json").read_text(encoding="utf-8"))
        semantic = np.load(out / sidecar["buffers"]["semantic_segmentation"]["path"])
        mirror_ids = [i for i, c in semantic_ids(out, sidecar).items() if c == MIRROR_CLASS]
        ROMAN.append({"view": v["name"], "classes": int(len(np.unique(semantic))), "primary_mirror_fraction": float(np.isin(semantic, mirror_ids).mean()) if mirror_ids else 0.0, "mirror_view": "mirror" in v["name"]})
ROMAN = pd.DataFrame(ROMAN)
ROMAN.to_csv(RUN.dir("tables") / "roman_rig.csv", index=False)
display(ROMAN)
fig, axes = plt.subplots(1, len(TARGETS), figsize=(6.5 * len(TARGETS), 4))
for ax, target in zip(np.atleast_1d(axes), TARGETS):
    ax.imshow(plt.imread(RUN.dir("renders") / f"{target}_operator" / f"{target}__operator__rgb.png"))
    ax.set_title(f"{target} operator view, inspector at standoff")
    ax.axis("off")
FIG_OPERATOR = figures.publish(fig, RUN.dir("figures") / "operator_views.png", subject="operator view of each target with the inspector on its standoff shell", sidecar={"arcs": ARCS, "roman_rig": ROMAN.to_dict(orient="records")}, dpi=FIGURE_DPI)
print(f"[ROMAN] views={len(ROMAN)} mirror_views={int(ROMAN['mirror_view'].sum()) if len(ROMAN) else 0} figure={FIG_OPERATOR}")
ROMAN_STAGE.done(views=len(ROMAN))

# %% [markdown]
# ## 8. Acceptance & Close-Out
#
# ### 8.1 Acceptance
#
# The G1-09 consumer criteria and the G1-25 pilot criteria, each against its knob.

# %%
# record the acceptance criteria
ACCEPT.record("MC-01", "The published root matches its recorded digest and every combination recomposes one telescope with the inspector on its standoff shell outside keep-out", passed=IDENTITY["root_sha256"] == IDENTITY["root_sha256_recorded"] and bool(RECHECK["passed"].all()), measured=f"combinations={len(RECHECK)} passed={int(RECHECK['passed'].sum())}", evidence="tables/integration_recheck.csv")
ACCEPT.record("MC-02", "Every launch completes under path tracing", passed=bool(len(LAUNCHES)) and bool((LAUNCHES["status"] == "MEASURED").all()), measured=f"launches={len(LAUNCHES)} statuses={LAUNCHES['status'].tolist()}", evidence="tables/launches.csv")
ACCEPT.record("MC-03", "Every sensor frame is synchronized with its telemetry row in pose and time", passed=bool(REPLAY["pose_gap_m"].max() <= POSE_TOL_M) and bool((REPLAY["dt_s"].dropna() - PERIOD_S).abs().max() <= TIME_TOL_S), measured=f"max_pose_gap_m={REPLAY['pose_gap_m'].max():.3e} tol={POSE_TOL_M} max_dt_error_s={(REPLAY['dt_s'].dropna() - PERIOD_S).abs().max():.3e} tol={TIME_TOL_S}", evidence="tables/replay.csv")
# every target surface lies inside its keep-out shell, so its depth from a camera at range r lies within r minus and plus the keep-out radius
DEPTH_LOW = REPLAY["range_to_centre_m"] - REPLAY["keep_out_m"]
DEPTH_HIGH = REPLAY["range_to_centre_m"] + REPLAY["keep_out_m"]
DEPTH_INSIDE = (REPLAY["median_target_depth_m"] >= DEPTH_LOW) & (REPLAY["median_target_depth_m"] <= DEPTH_HIGH)
ACCEPT.record("MC-04", "Every sensor frame shows the target and its median depth lies between the camera range less and plus the keep-out radius", passed=bool(REPLAY["target_fraction"].min() >= MIN_TARGET_FRACTION) and bool(DEPTH_INSIDE.all()), measured=f"min_target_fraction={REPLAY['target_fraction'].min():.4f} floor={MIN_TARGET_FRACTION} depth_inside={int(DEPTH_INSIDE.sum())}/{len(REPLAY)} median_depth_m={REPLAY['median_target_depth_m'].min():.3f}..{REPLAY['median_target_depth_m'].max():.3f} band_m={DEPTH_LOW.min():.3f}..{DEPTH_HIGH.max():.3f}", evidence="tables/replay.csv")
ACCEPT.record("MC-06", "Every sensor frame renders in the published root's metres per scene unit", passed=bool(np.isclose(REPLAY["meters_per_scene_unit"], ROOT_METERS_PER_UNIT, rtol=UNIT_RTOL).all()), measured=f"root={ROOT_METERS_PER_UNIT} captures={sorted(REPLAY['meters_per_scene_unit'].unique().tolist())}", evidence="tables/replay.csv")
if len(ROMAN):
    ACCEPT.record("MC-05", "The Roman rig renders through the mission package and every mirror view shows the primary mirror", passed=bool((ROMAN.loc[ROMAN["mirror_view"], "primary_mirror_fraction"] > 0).all()) and bool((ROMAN["classes"] >= 2).all()), measured=f"views={len(ROMAN)} mirror_views={int(ROMAN['mirror_view'].sum())} min_mirror_fraction={ROMAN.loc[ROMAN['mirror_view'], 'primary_mirror_fraction'].min():.4f}", evidence="tables/roman_rig.csv")
display(ACCEPT.frame())
ACCEPTANCE_PATH = RUN.write_json(RUN.dir("reports") / "acceptance.json", ACCEPT.payload(), role="report")
print(f"[ACCEPTANCE] green={ACCEPT.green} counts={ACCEPT.counts} path={ACCEPTANCE_PATH}")

# %% [markdown]
# ### 8.2 Compute
#
# Compute across the phases, from the sampler.

# %%
# stop the sampler and plot compute across the phases
SAMPLES = SAMPLER.stop()
TELEMETRY_PATH = SAMPLER.write(RUN.dir("reports") / "telemetry.parquet")
PHASES = perf.phase_table(SAMPLES)
display(PHASES)
FIGURE_COMPUTE = figures.publish(figures.compute_plot(SAMPLES, title=f"Compute across {EXPERIMENT} phases"), RUN.dir("figures") / "compute_usage.png", subject="processor, device, device memory, host memory, disk and network across every phase", sidecar={"phases": PHASES.to_dict(orient="records")}, dpi=FIGURE_DPI)
print(f"[TELEMETRY] samples={len(SAMPLES)} phases={len(PHASES)} peak_gpu_mib={SAMPLER.peak_gpu_mib():,.0f} figure={FIGURE_COMPUTE}")

# %% [markdown]
# ### 8.3 Close-Out
#
# The headline numbers and the artifact paths a reviewer needs.

# %%
# close the run with the headline numbers and artifact paths
ELAPSED_S = time.perf_counter() - NOTEBOOK_STARTED
SUMMARY = {**RUN.identity(), "attempt": ATTEMPT["attempt_id"], "protocol_sha256": ATTEMPT["protocol_sha256"], "package": str(PACKAGE), "manifest_sha256": IDENTITY["manifest_sha256"], "targets": TARGETS, "scenario": SCENARIO, "lighting": LIGHTING,
           "frames": len(REPLAY), "launches": len(LAUNCHES), "roman_rig_views": len(ROMAN), "max_pose_gap_m": float(REPLAY["pose_gap_m"].max()), "acceptance_green": ACCEPT.green, "acceptance_counts": ACCEPT.counts, "device_uuid": GRANTED.device_uuids[0], "elapsed_s": round(ELAPSED_S, 1)}
SUMMARY_PATH = RUN.write_json(RUN.dir("reports") / "run_summary.json", SUMMARY, role="report")
display(pd.DataFrame([SUMMARY]).T.rename(columns={0: "value"}))
print(f"[{EXPERIMENT} done] green={ACCEPT.green} frames={SUMMARY['frames']} launches={SUMMARY['launches']} elapsed_s={ELAPSED_S:.1f} summary={SUMMARY_PATH}")
