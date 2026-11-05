# %% [markdown]
# # Close-Out Evidence
#
# Reuse and reproduction study, experiment `closeout_evidence_v1`, task card G1-28. This run draws the evidence figures for the Group 1 September 25 close-out from published packages, sealed records and named run directories, and recomputes the check behind each figure rather than restating it: the G1-11S glare tolerance and its validity rule, the G1-18 suite verdicts against their frozen thresholds, the Roman package self-containment and frame equivalence, the JWST release frames rendered from the packaged root against the certified package, the frozen G1-21, G1-23 and G1-24 files, and the G1-03 swept clearance measured point by point against every target mesh box. It renders nothing. Protocol `research/studies/reuse_reproduction/protocols/closeout_evidence_v1.md`.

# %% [markdown]
# ## Contents
#
# - [1. Setup & Provenance](#1-setup--provenance)
# - [2. Parameters](#2-parameters)
# - [3. Glare Tolerance](#3-glare-tolerance)
# - [4. Regression Suite](#4-regression-suite)
# - [5. Telescope Packages](#5-telescope-packages)
# - [6. JWST Packaged-Root Gate](#6-jwst-packaged-root-gate)
# - [7. Frozen Contracts](#7-frozen-contracts)
# - [8. Swept Clearance](#8-swept-clearance)
# - [9. Acceptance & Close-Out](#9-acceptance--close-out)

# %% [markdown]
# ## 1. Setup & Provenance
#
# ### 1.1 Imports & Environment
#
# The pinned kernel and the package harness. CuPy carries the per-pixel frame differences and the point-to-box distances on the granted device.

# %%
# imports
import hashlib  # input digests
import importlib.util  # the tolerance derivation's own validity rule
import json  # records and sidecars
import os  # environment knobs and attempt binding
import platform  # runtime identity
import sys  # interpreter identity
import time  # wall-clock per phase
from pathlib import Path  # every path in this run

import matplotlib.pyplot as plt  # figures
import numpy as np  # host arrays
import pandas as pd  # tables
import yaml  # frozen contracts and registries
from IPython.display import display  # dataframe display
from pxr import Usd, UsdGeom  # release mesh boxes

import dtlib  # package root
from dtlib import acceptance, allocation, composition, config, fault_registry, figures, glare, mission_contract, perf, report, run, telemetry  # harness

try:
    import cudf  # device CSV reader for the recorded trajectory
    import cupy as cp  # device arrays for frame differences and distances
except ImportError:
    cp = cudf = None

NOTEBOOK_STARTED = time.perf_counter()
EXPERIMENT = "closeout_evidence_v1"
STUDY = "reuse_reproduction"
TEAM_ROOT = Path(dtlib.__file__).resolve().parents[2]
_derive_spec = importlib.util.spec_from_file_location("derive_glare_tolerance", TEAM_ROOT / "tools" / "derive_glare_tolerance.py")
DERIVE_TOOL = importlib.util.module_from_spec(_derive_spec)
_derive_spec.loader.exec_module(DERIVE_TOOL)
report.defined("ENV", experiment=EXPERIMENT, study=STUDY, python=platform.python_version(), executable=sys.executable, numpy=np.__version__, pandas=pd.__version__, cupy=(cp.__version__ if cp else "absent"), cudf=(cudf.__version__ if cudf else "absent"), team_root=TEAM_ROOT)

# %% [markdown]
# ### 1.2 Allocation
#
# The frame differences and the distance recomputation are array work, so the run holds a device grant and puts them on it; a missing device stops the run here rather than moving that work to the host.

# %%
# read the granted allocation and pin the array module to the granted device
GRANTED = allocation.detect()
display(pd.DataFrame([{"job_id": GRANTED.job_id or "absent", "source": GRANTED.source, "shards": GRANTED.shards, "budget_mib": GRANTED.budget_mib, "cpus": GRANTED.cpus, "device_uuid": (GRANTED.device_uuids[0] if GRANTED.device_uuids else "absent")}]).T.rename(columns={0: "value"}))
DEVICE = bool(GRANTED.in_allocation and GRANTED.device_uuids and cp is not None and cudf is not None)
if not DEVICE:
    raise RuntimeError(f"no granted device (in_allocation={GRANTED.in_allocation}, cupy={'present' if cp else 'absent'}, cudf={'present' if cudf else 'absent'}); run inside a shard grant")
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
# Every input and tunable, resolved from the common pipeline layer and this experiment's layer, then frozen. A reviewer changes any of them with a `DT_<NAME>` variable and re-runs.

# %%
# resolve and freeze the configuration
K = config.Registry(EXPERIMENT, [TEAM_ROOT / "config" / "common" / "pipeline.yaml", TEAM_ROOT / "config" / "experiments" / f"{EXPERIMENT}.yaml"])
RUN_MODE = K.run_mode
TOLERANCE_DERIVATION = K("CLOSEOUT_TOLERANCE_DERIVATION", "/data/groups/digital_twin/records/runs/materials_radiometry/derivations/glare_gate_tolerance_v3.json", config.as_path)
LADDER_ROOT = K("CLOSEOUT_LADDER_ROOT", "", config.as_path)
SUITE_VALIDATION = K("CLOSEOUT_SUITE_VALIDATION", "/data/shared/assets/digital_twin/render_regression_suite_validation_v2", config.as_path)
GOLDEN = K("CLOSEOUT_GOLDEN", "/data/shared/assets/digital_twin/render_regression_golden_v2", config.as_path)
ROMAN_PACKAGES = dict(item.split("=", 1) for item in K("CLOSEOUT_ROMAN_PACKAGES", "", config.as_str_list))
EXTERNAL_ROOTS = tuple(K("CLOSEOUT_EXTERNAL_ROOTS", "/data/shared/raw", config.as_str_list))
NATIVE_MODULES = frozenset(K("CLOSEOUT_NATIVE_MODULES", "OmniPBR.mdl,OmniPBR_ClearCoat.mdl,OmniSurface.mdl,pbr.mdl", config.as_str_list))
ROMAN_GATE_RUN = K("CLOSEOUT_ROMAN_GATE_RUN", "", config.as_path)
JWST_GATE_RUN = K("CLOSEOUT_JWST_GATE_RUN", "", config.as_path)
JWST_PRESET = K("CLOSEOUT_JWST_PRESET", "mirror_specular")
HANDOFF_BUNDLE = K("CLOSEOUT_HANDOFF_BUNDLE", "", config.as_path)
LABEL_ZONE = K("CLOSEOUT_LABEL_ZONE", "/data/shared/assets/digital_twin/label_zone_contract_v1_r3", config.as_path)
RELEASE_SCENE = K("CLOSEOUT_RELEASE_SCENE", "/data/shared/assets/jwst_inspect_scene_v1_1/jwst_inspect_scene_v1_1.usda", config.as_path)
AGREEMENT_TOL_M = K("CLOSEOUT_CLEARANCE_AGREEMENT_TOL_M", 1e-6, float, units="metres")
DISTANCE_CHUNK = K("CLOSEOUT_DISTANCE_CHUNK", 20000, int, units="trajectory points", test=K("CLOSEOUT_DISTANCE_CHUNK_TEST", 5000, int))
TRAJECTORY_ROWS_TEST = K("CLOSEOUT_TRAJECTORY_ROWS_TEST", 200000, int, units="trajectory rows")
PLOT_STRIDE = K("CLOSEOUT_PLOT_STRIDE", 200, int, units="trajectory points")
FIGURE_DPI = K("CLOSEOUT_FIGURE_DPI", 140, int, units="dots per inch")
CONFIG_HASH = K.freeze()
display(pd.DataFrame(K.rows()))
print(f"[PARAMS frozen] run_mode={RUN_MODE} config_sha256={CONFIG_HASH[:16]} knobs={len(K.rows())} jwst_gate={JWST_GATE_RUN.name} roman_gate={ROMAN_GATE_RUN.name} bundle={HANDOFF_BUNDLE.name} chunk={DISTANCE_CHUNK}")

# %% [markdown]
# ### 2.1 Run Identity & Input Digests
#
# The run opens its own directory under the attempt, and every input this run reads is digested so the figures can be tied to the bytes they came from: a file by its sha256, a frame set by the sorted listing of its files and their digests, and a package by its own manifest.

# %%
# open the run and digest every input file
print(f"[RUN opening] experiment={EXPERIMENT} runs_root={WORKSPACE / 'runs'} config_sha256={CONFIG_HASH[:16]} run_mode={RUN_MODE}")
RUN = run.Run.open(EXPERIMENT, WORKSPACE / "runs", CONFIG_HASH, run_mode=RUN_MODE, subdirs=("figures", "tables"), resolved_config_yaml=K.to_yaml())
ACCEPT = acceptance.Sheet(EXPERIMENT)
INPUTS: list[dict] = []


def digest(path: Path, role: str) -> str:
    """The sha256 of one input file, recorded with its role."""
    value = run.sha256_file(Path(path))
    INPUTS.append({"role": role, "path": str(path), "kind": "file", "files": 1, "bytes": Path(path).stat().st_size, "sha256": value})
    return value


def digest_tree(root: Path, role: str) -> str:
    """The sha256 of the sorted listing of relative path, size and file digest under one input directory, as the evidence index digests a directory, recorded with its role."""
    root = Path(root)
    files = sorted(p for p in root.rglob("*") if p.is_file())
    if not files:
        raise FileNotFoundError(f"{role}: no files under {root}")
    body = "".join(f"{p.relative_to(root).as_posix()}\t{p.stat().st_size}\t{run.sha256_file(p)}\n" for p in files)
    value = hashlib.sha256(body.encode()).hexdigest()
    INPUTS.append({"role": role, "path": str(root), "kind": "listing", "files": len(files), "bytes": sum(p.stat().st_size for p in files), "sha256": value})
    print(f"[INPUT listing] role={role} files={len(files)} sha256={value[:16]} root={root}")
    return value


def release_of(gate_run: Path) -> Path:
    """The one release package directory a release gate run wrote under its package directory."""
    found = [p for p in (gate_run / "package").iterdir() if p.is_dir()]
    if len(found) != 1:
        raise ValueError(f"{gate_run}/package holds {len(found)} release directories, expected one")
    return found[0]


print(f"[RUN open] run_id={RUN.run_id} root={RUN.root} job={os.environ.get('SLURM_JOB_ID', 'absent')}")

# %% [markdown]
# ## 3. Glare Tolerance
#
# ### 3.1 Tolerance Per Run & The Validity Rule
#
# The G1-11S gate tolerance is the largest noise-floor tolerance over the runs the validity rule admits. Read every run the sealed derivation scored, with its validity verdict and slowest shader warmup, beside the owner ladder that measured the warmup-free state.

# %%
# read the sealed tolerance derivation and the owner ladder
SAMPLER.set_phase("glare_tolerance")
GLARE_STAGE = report.start("GLARE derivation", derivation=TOLERANCE_DERIVATION, ladder_root=LADDER_ROOT)
digest(TOLERANCE_DERIVATION, "tolerance_derivation")
DERIVATION = json.loads(TOLERANCE_DERIVATION.read_text(encoding="utf-8"))
TOL_ROWS = []
for entry in report.track(GLARE_STAGE, DERIVATION["runs"]):
    parts = Path(entry["noise_floor"]).parts
    attempt_suffix = next(p for p in parts if p.startswith("measured_optics_v2__")).rsplit("__", 1)[-1]
    label = f"{attempt_suffix} {Path(entry['noise_floor']).parent.name}" if "ladder" in parts else attempt_suffix
    digest(Path(entry["noise_floor"]), "noise_record")
    # the derivation tool's own rule, re-applied to the sealed launch reports rather than read from its verdict
    recomputed = DERIVE_TOOL.validity(Path(entry["noise_floor"]), DERIVATION["max_shader_warmup_s"])
    TOL_ROWS.append({"run": label, "tolerance_stops": entry["tolerance_stops"], "valid": entry["validity"]["valid"], "max_shader_warmup_s": entry["validity"]["max_shader_warmup_s"], "launches": entry["validity"]["launches"], "valid_recomputed": recomputed["valid"], "warmup_recomputed_s": recomputed["max_shader_warmup_s"], "launches_recomputed": recomputed["launches"], "reason": entry["validity"]["reason"], "noise_floor": entry["noise_floor"]})
    print(f"[GLARE run] {label} tolerance_stops={entry['tolerance_stops']:.6e} recorded_valid={entry['validity']['valid']} recomputed_valid={recomputed['valid']} warmup_s={recomputed['max_shader_warmup_s']} launches={recomputed['launches']}/{recomputed['expected_launches']}")
TOLERANCE = pd.DataFrame(TOL_ROWS)
# rate per owner count: a captured point's own rate, or its part jobs pooled by the ladder tool's formula
RATE_ROWS = []
for path in sorted(LADDER_ROOT.glob("*/ladder_point.json")):
    point = json.loads(path.read_text(encoding="utf-8"))
    if point.get("units_per_hour"):
        digest(path, "ladder_point")
        RATE_ROWS.append({"owners": point["workers"], "units_per_hour": point["units_per_hour"], "launches": len(point["launches"]), "capture_s": point["capture_s"], "jobs": point["job"]})
PARTS: dict[int, list[dict]] = {}
for path in sorted(LADDER_ROOT.glob("*/ladder_part.json")):
    part = json.loads(path.read_text(encoding="utf-8"))
    digest(path, "ladder_part")
    PARTS.setdefault(part["workers"], []).append(part)
for owners, parts in PARTS.items():
    if owners not in {row["owners"] for row in RATE_ROWS}:
        launches, capture_s = sum(len(p["launches"]) for p in parts), sum(p["capture_s"] for p in parts)
        RATE_ROWS.append({"owners": owners, "units_per_hour": round(launches / (capture_s / 3600.0), 3), "launches": launches, "capture_s": capture_s, "jobs": ",".join(p["job"] for p in parts)})
# tolerance per owner count: the noise points the derivation scored
TOL_BY_OWNERS = []
for row in TOL_ROWS:
    point_path = Path(row["noise_floor"]).parent / "ladder_point.json"
    if "ladder" in Path(row["noise_floor"]).parts and point_path.is_file():
        digest(point_path, "noise_point")
        TOL_BY_OWNERS.append({"owners": json.loads(point_path.read_text(encoding="utf-8"))["workers"], "tolerance_stops": row["tolerance_stops"]})
LADDER = pd.DataFrame(RATE_ROWS).merge(pd.DataFrame(TOL_BY_OWNERS), on="owners", how="outer").sort_values("owners")
display(TOLERANCE.drop(columns="noise_floor"))
display(LADDER)
ADOPTED = float(DERIVATION["tolerance_stops"])
REFUSED = [r for r in TOL_ROWS if not r["valid"]]
GLARE_STAGE.done(runs=len(TOL_ROWS), admitted=sum(r["valid"] for r in TOL_ROWS), refused=len(REFUSED), adopted_stops=f"{ADOPTED:.6e}", warmup_limit_s=DERIVATION["max_shader_warmup_s"], ladder_owner_counts=len(LADDER))

# %% [markdown]
# ### 3.2 The Tolerance Figure

# %%
# plot tolerance per run against the adopted value, and the ladder's rate and tolerance by owner count
print(f"[GLARE figure start] runs={len(TOLERANCE)} owner_counts={LADDER['owners'].tolist()} adopted_stops={ADOPTED:.6e}")
fig, axes = plt.subplots(1, 2, figsize=(15, 4.8))
colours = [figures.ACCENT if v else "#ff6b6b" for v in TOLERANCE["valid"]]
axes[0].barh(TOLERANCE["run"], TOLERANCE["tolerance_stops"], color=colours)
axes[0].axvline(ADOPTED, color="#e5c07b", ls="--", label=f"adopted {ADOPTED:.3e} stops")
axes[0].set_xscale("log")
axes[0].set_xlabel("noise-floor tolerance, stops (log)")
axes[0].set_title("Tolerance per scored run; red is refused by the validity rule")
axes[0].legend(fontsize=8)
twin = axes[1].twinx()
axes[1].plot(LADDER["owners"], LADDER["units_per_hour"], "o-", color=figures.ACCENT, label="launches per hour")
twin.plot(LADDER["owners"], LADDER["tolerance_stops"], "s--", color="#e5c07b", label="tolerance, stops")
axes[1].set_xlabel("concurrent launch owners")
axes[1].set_ylabel("launches per hour")
twin.set_ylabel("tolerance, stops")
axes[1].set_title("Owner ladder: rate and noise-floor tolerance")
fig.tight_layout()
FIG_GLARE = figures.publish(fig, RUN.dir("figures") / "glare_tolerance.png", subject="G1-11S tolerance per scored run with its validity verdict, and the owner ladder's rate and tolerance", sidecar={"adopted_stops": ADOPTED, "runs": TOL_ROWS, "ladder": LADDER.to_dict(orient="records"), "derivation": str(TOLERANCE_DERIVATION)}, dpi=FIGURE_DPI)
print(f"[GLARE figure] {FIG_GLARE}")

# %% [markdown]
# ## 4. Regression Suite
#
# ### 4.1 Verdicts & Floors
#
# The published suite validation lists each case with its expected and actual outcome; the frozen thresholds carry the worst repeat view they came from and the floor of every view.

# %%
# read the suite validation and the frozen thresholds
SAMPLER.set_phase("regression_suite")
digest(SUITE_VALIDATION / "summary.json", "suite_validation")
SUITE = json.loads((SUITE_VALIDATION / "summary.json").read_text(encoding="utf-8"))
THRESHOLDS_PATH = next(GOLDEN.glob("golden_thresholds_v*.json"))
digest(THRESHOLDS_PATH, "golden_thresholds")
THRESHOLDS = json.loads(THRESHOLDS_PATH.read_text(encoding="utf-8"))
VERDICT_KINDS = ["pass", "accepted_change", "regression", "semantic_drift", "missing_buffer"]
CASES = pd.DataFrame([{"case": name, "expected_pass": SUITE["expected_passed"][name], "passed": case["passed"], **{k: case["verdicts"].get(k, 0) for k in VERDICT_KINDS}} for name, case in SUITE["cases"].items()])
FLOORS = pd.DataFrame([row for row in THRESHOLDS["per_view_floor"] if row["arm"] == THRESHOLDS["floor_arm"]])
display(CASES)
SUITE_AS_EXPECTED = bool(SUITE["all_as_expected"]) and all(CASES["expected_pass"] == CASES["passed"])
print(f"[SUITE] cases={len(CASES)} as_expected={SUITE_AS_EXPECTED} views={len(FLOORS)} floor_arm={THRESHOLDS['floor_arm']} thresholds={THRESHOLDS_PATH.name}")

# %% [markdown]
# ### 4.2 The Suite Figure

# %%
# plot the verdict matrix and each view's floor against the frozen ceilings
print(f"[SUITE figure start] cases={len(CASES)} views={len(FLOORS)} detect_ratio={THRESHOLDS['detect_ratio']}")
fig, axes = plt.subplots(1, 2, figsize=(15, 5))
matrix = CASES.set_index("case")[VERDICT_KINDS]
axes[0].imshow(matrix.to_numpy(), cmap="Greens", aspect="auto")
axes[0].set_xticks(range(len(VERDICT_KINDS)), VERDICT_KINDS, rotation=30, fontsize=8)
axes[0].set_yticks(range(len(matrix)), [f"{c} ({'pass' if e else 'fail'} expected)" for c, e in zip(matrix.index, CASES["expected_pass"], strict=True)], fontsize=8)
for (i, j), value in np.ndenumerate(matrix.to_numpy()):
    axes[0].text(j, i, str(value), ha="center", va="center", fontsize=8)
axes[0].set_title("Suite validation: views per verdict, each case")
metrics = [("mapd", "mapd_ceiling"), ("tile_mad", "tile_mad_ceiling"), ("embedding_rmse", "embedding_rmse_ceiling")]
positions = np.arange(len(FLOORS))
for offset, (metric, ceiling) in enumerate(metrics):
    if metric in FLOORS:
        axes[1].bar(positions + offset * 0.27, FLOORS[metric] / THRESHOLDS[ceiling], width=0.27, label=f"{metric} floor / ceiling")
axes[1].axhline(1 / THRESHOLDS["detect_ratio"], color="#e5c07b", ls="--", label=f"1 / detection ratio {THRESHOLDS['detect_ratio']:g}")
axes[1].set_xticks(positions + 0.27, FLOORS["view"], rotation=60, fontsize=7)
axes[1].set_ylabel("repeat floor over frozen ceiling")
axes[1].set_title("Each view's repeat floor against the frozen ceilings")
axes[1].legend(fontsize=7)
fig.tight_layout()
FIG_SUITE = figures.publish(fig, RUN.dir("figures") / "regression_suite.png", subject="G1-18 suite validation verdicts per case and each view's repeat floor over the frozen ceilings", sidecar={"cases": CASES.to_dict(orient="records"), "thresholds": {k: THRESHOLDS[k] for k in ("ssim_floor", "mapd_ceiling", "tile_mad_ceiling", "embedding_rmse_ceiling", "detect_ratio")}, "source": str(SUITE_VALIDATION)}, dpi=FIGURE_DPI)
print(f"[SUITE figure] {FIG_SUITE}")

# %% [markdown]
# ## 5. Telescope Packages
#
# ### 5.1 Self-Containment Of Each Roman Release
#
# Every layer and asset a packaged root depends on must resolve inside the package or a root every consumer can read. Recompute the escapes of both published Roman releases with the release gate's own check.

# %%
# recompute package escapes for each Roman release
SAMPLER.set_phase("telescope_packages")
ESCAPES = {}
for label, root in ROMAN_PACKAGES.items():
    root = Path(root)
    digest(root, f"roman_{label}_root")
    digest(root.parent / "PUBLICATION_MANIFEST.csv", f"roman_{label}_publication_manifest")
    ESCAPES[label] = composition.package_escapes(root, (str(root.parent), *EXTERNAL_ROOTS), NATIVE_MODULES)
    print(f"[PACKAGE escapes] release={label} root={root} escapes={len(ESCAPES[label])} first={ESCAPES[label][:2]}")
display(pd.DataFrame([{"release": k, "escapes": len(v), "examples": "; ".join(v[:3])} for k, v in ESCAPES.items()]))

# %% [markdown]
# ### 5.2 Frame Equivalence Of Roman v0.2

# %%
# recompute frame equivalence of the Roman v0.2 package against the certified baseline on the device
ROMAN_FRAME_SETS = [(release_of(ROMAN_GATE_RUN) / "validation_renders", "roman_gate_package_frames"), (ROMAN_GATE_RUN / "renders" / "baseline", "roman_certified_frames"), (ROMAN_GATE_RUN / "renders" / "baseline_repeat", "roman_certified_repeat_frames")]
ROMAN_DIGEST_STAGE = report.start("ROMAN frame digests", gate_run=ROMAN_GATE_RUN, sets=len(ROMAN_FRAME_SETS))
for frames, role in report.track(ROMAN_DIGEST_STAGE, ROMAN_FRAME_SETS):
    digest_tree(frames, role)
ROMAN_DIGEST_STAGE.done(sets=len(ROMAN_FRAME_SETS), inputs=len(INPUTS))
ROMAN_EQ = glare.frame_equivalence(release_of(ROMAN_GATE_RUN) / "validation_renders", ROMAN_GATE_RUN / "renders" / "baseline", ROMAN_GATE_RUN / "renders" / "baseline_repeat", xp=xp)
print(f"[ROMAN frames] frames={ROMAN_EQ['frames']} identical={ROMAN_EQ['identical']} missing={len(ROMAN_EQ['missing'])} candidate_max_abs={ROMAN_EQ['candidate_max_abs']} repeat_max_abs={ROMAN_EQ['repeat_max_abs']} within={ROMAN_EQ['within']}")
RECEIPTS = {}
for path in sorted((HANDOFF_BUNDLE / "telescope_packages" / "receipts").glob("*.json")):
    digest(path, "handoff_receipt")
    doc = json.loads(path.read_text(encoding="utf-8"))
    RECEIPTS[path.stem] = {"handoff": doc["handoff"], "result": doc["result"], "open_issues": len(doc["open_issues"]), "out_of_root_sites": len(doc["out_of_root_sites"]), "recipients": ", ".join(doc["recipients"]), "job": doc["consumer_environment"]["job_id"]}
display(pd.DataFrame(RECEIPTS).T)

# %% [markdown]
# ### 5.3 The Package Figure

# %%
# plot escapes per release and the per-frame difference of Roman v0.2 against its certified baseline
print(f"[PACKAGE figure start] releases={list(ESCAPES)} roman_frames={ROMAN_EQ['frames']} receipts={len(RECEIPTS)}")
fig, axes = plt.subplots(1, 2, figsize=(14, 4.4))
axes[0].bar(list(ESCAPES), [len(v) for v in ESCAPES.values()], color=[("#ff6b6b" if v else figures.ACCENT) for v in ESCAPES.values()])
axes[0].set_ylabel("dependencies outside the package and readable roots")
axes[0].set_title("Package self-containment of the published Roman releases")
per_render = pd.DataFrame(ROMAN_EQ["per_render"])
axes[1].bar(range(len(per_render)), per_render["candidate_max_abs"].fillna(-1), color=figures.ACCENT, label="package vs certified")
axes[1].plot(range(len(per_render)), per_render["repeat_max_abs"].fillna(-1), "k.", label="certified repeat vs certified")
axes[1].set_xlabel("shipped frame")
axes[1].set_ylabel("maximum absolute pixel difference")
axes[1].set_title(f"Roman v0.2 frames: {ROMAN_EQ['identical']} of {ROMAN_EQ['frames']} identical to certified")
axes[1].legend(fontsize=8)
fig.tight_layout()
FIG_PACKAGES = figures.publish(fig, RUN.dir("figures") / "telescope_packages.png", subject="package escapes of Roman v0.1 and v0.2 and the frame equivalence of v0.2 against its certified baseline", sidecar={"escapes": dict(ESCAPES), "frame_equivalence": {k: ROMAN_EQ[k] for k in ("frames", "identical", "candidate_max_abs", "repeat_max_abs", "within")}, "receipts": RECEIPTS}, dpi=FIGURE_DPI)
print(f"[PACKAGE figure] {FIG_PACKAGES}")

# %% [markdown]
# ## 6. JWST Packaged-Root Gate
#
# ### 6.1 Acceptance & Frames
#
# The JWST release gate at the package self-containment definition renders every shipped frame from the packaged root beside the certified v1.1 package, twice. Read its acceptance, then difference every release frame against the certified frame on the device. The gate's glare verdict rests on its estimator (GATE-06), not on frame equality, so record how many frames equal their certified frame within that render's own certified repeat, and show the ones that do not.

# %%
# read the JWST gate acceptance and difference every release frame against the certified package
SAMPLER.set_phase("jwst_gate")
digest(JWST_GATE_RUN / "reports" / "acceptance.json", "jwst_gate_acceptance")
JWST_ACCEPT = json.loads((JWST_GATE_RUN / "reports" / "acceptance.json").read_text(encoding="utf-8"))
digest(JWST_GATE_RUN / "reports" / "run_summary.json", "jwst_gate_summary")
JWST_SUMMARY = json.loads((JWST_GATE_RUN / "reports" / "run_summary.json").read_text(encoding="utf-8"))
display(pd.DataFrame(JWST_ACCEPT["criteria"])[["id", "verdict", "measured"]])
JWST_RELEASE = release_of(JWST_GATE_RUN)
digest(JWST_RELEASE / "asset_manifest.csv", "jwst_gate_package_manifest")
JWST_FRAME_SETS = [(JWST_RELEASE / "validation_renders", "jwst_gate_package_frames"), (JWST_GATE_RUN / "renders" / "baseline", "jwst_certified_frames"), (JWST_GATE_RUN / "renders" / "baseline_repeat", "jwst_certified_repeat_frames")]
JWST_DIGEST_STAGE = report.start("JWST frame digests", gate_run=JWST_GATE_RUN, sets=len(JWST_FRAME_SETS))
for frames, role in report.track(JWST_DIGEST_STAGE, JWST_FRAME_SETS):
    digest_tree(frames, role)
JWST_DIGEST_STAGE.done(sets=len(JWST_FRAME_SETS), inputs=len(INPUTS))
JWST_EQ = glare.frame_equivalence(JWST_RELEASE / "validation_renders", JWST_GATE_RUN / "renders" / "baseline", JWST_GATE_RUN / "renders" / "baseline_repeat", xp=xp)
JWST_FRAMES = pd.DataFrame(JWST_EQ["per_render"])
JWST_WITHIN = int(JWST_FRAMES["within"].sum())
JWST_EXCESS = float((JWST_FRAMES["candidate_max_abs"] - JWST_FRAMES["repeat_max_abs"]).max())
display(JWST_FRAMES[~JWST_FRAMES["within"]])
print(f"[JWST equivalence] within_own_repeat={JWST_WITHIN}/{len(JWST_FRAMES)} largest_excess_over_own_repeat={JWST_EXCESS} candidate_max_abs={JWST_EQ['candidate_max_abs']} repeat_max_abs={JWST_EQ['repeat_max_abs']} glare_basis=GATE-06 estimator")
print(f"[JWST gate] green={JWST_ACCEPT['green']} counts={JWST_ACCEPT['counts']} job={JWST_SUMMARY.get('slurm_job_id')} frames={JWST_EQ['frames']} missing={len(JWST_EQ['missing'])} identical={JWST_EQ['identical']} candidate_max_abs={JWST_EQ['candidate_max_abs']} repeat_max_abs={JWST_EQ['repeat_max_abs']}")

# %% [markdown]
# ### 6.2 The Montage

# %%
# montage the preset's release frames with their absolute luma difference against the certified frames
def rgb(sidecar: Path) -> np.ndarray:
    """The rgb buffer a render sidecar names, as floats in [0, 1]."""
    buffer = json.loads(sidecar.read_text(encoding="utf-8"))["buffers"]["rgb"]["path"]
    array = np.load(sidecar.parent / buffer, allow_pickle=False).astype(np.float32)
    return array[..., :3] / (255.0 if array.max() > 1.5 else 1.0)


views = sorted((JWST_RELEASE / "validation_renders" / JWST_PRESET).glob("*.sidecar.json"))
if not views:
    raise FileNotFoundError(f"no {JWST_PRESET} release frames under {JWST_RELEASE / 'validation_renders'}")
LUMA_WEIGHTS = xp.asarray([0.2126, 0.7152, 0.0722], dtype=xp.float32)
MONTAGE_ROWS, PAIRS = [], []
MONTAGE_STAGE = report.start("JWST montage", preset=JWST_PRESET, views=len(views), release=JWST_RELEASE.name)
for sidecar in report.track(MONTAGE_STAGE, views):
    release = rgb(sidecar)
    certified = rgb(JWST_GATE_RUN / "renders" / "baseline" / JWST_PRESET / sidecar.name)
    delta = xp.abs(xp.asarray(release) @ LUMA_WEIGHTS - xp.asarray(certified) @ LUMA_WEIGHTS)
    MONTAGE_ROWS.append({"view": sidecar.name.removesuffix(".sidecar.json"), "mean_abs_luma_diff": float(delta.mean()), "p99_abs_luma_diff": float(xp.percentile(delta, 99)), "max_abs_luma_diff": float(delta.max())})
    PAIRS.append((release, delta.get()))
# one colour scale for every difference panel, so panels compare with one another and the colorbar gives the magnitude
DIFF_VMAX = max(row["p99_abs_luma_diff"] for row in MONTAGE_ROWS) or max(row["max_abs_luma_diff"] for row in MONTAGE_ROWS) or 1.0
MONTAGE_STAGE.done(views=len(MONTAGE_ROWS), difference_colour_max=f"{DIFF_VMAX:.2e}", largest_mean=f"{max(row['mean_abs_luma_diff'] for row in MONTAGE_ROWS):.2e}")
columns = 4
rows_needed = -(-len(PAIRS) * 2 // columns)
fig, axes = plt.subplots(rows_needed, columns, figsize=(4 * columns, 2.4 * rows_needed + 0.8))
axes = np.atleast_2d(axes)
for index, ((release, delta), meta) in enumerate(zip(PAIRS, MONTAGE_ROWS, strict=True)):
    row, col = divmod(index * 2, columns)
    axes[row, col].imshow(np.clip(release, 0, 1))
    axes[row, col].set_title(f"{meta['view']}: packaged root", fontsize=8)
    image = axes[row, col + 1].imshow(delta, cmap="magma", vmin=0, vmax=DIFF_VMAX)
    axes[row, col + 1].set_title(f"|release - certified| luma, mean {meta['mean_abs_luma_diff']:.1e}, max {meta['max_abs_luma_diff']:.1e}", fontsize=8)
for ax in axes.flat:
    ax.axis("off")
fig.colorbar(image, ax=axes, fraction=0.015, pad=0.01, extend="max", label=f"absolute luma difference, clipped at the largest p99 {DIFF_VMAX:.1e}")
fig.suptitle(f"{JWST_RELEASE.name} frames rendered from the packaged root beside their difference from the certified v1.1 frame, {JWST_PRESET}", y=0.995)
FIG_JWST = figures.publish(fig, RUN.dir("figures") / "jwst_packaged_root_montage.png", subject="every release frame of one preset rendered from the packaged root with its absolute luma difference against the certified v1.1 frame", sidecar={"preset": JWST_PRESET, "views": MONTAGE_ROWS, "difference_colour_max": DIFF_VMAX, "gate_run": str(JWST_GATE_RUN), "acceptance": JWST_ACCEPT["counts"], "within_own_repeat": JWST_WITHIN, "frames": len(JWST_FRAMES), "largest_excess_over_own_repeat": JWST_EXCESS, "per_render": JWST_EQ["per_render"]}, dpi=FIGURE_DPI)
display(pd.DataFrame(MONTAGE_ROWS))
print(f"[JWST montage] views={len(MONTAGE_ROWS)} figure={FIG_JWST}")

# %% [markdown]
# ## 7. Frozen Contracts
#
# ### 7.1 Mission Scenarios, Footprint & Fault Families
#
# Validate the frozen mission contract as shipped in the handoff bundle, plot the frozen pixel footprint, and tabulate the fault registry's families by kind, injection status and band.

# %%
# validate the frozen contract and read the footprint table and fault registry from the bundle
SAMPLER.set_phase("frozen_contracts")
CONTRACT_STAGE = report.start("CONTRACTS", bundle=HANDOFF_BUNDLE, package_root=TEAM_ROOT)
contract_path = HANDOFF_BUNDLE / "interface_v2" / "mission_contract_v1.yaml"
digest(contract_path, "mission_contract_v1")
MISSION = mission_contract.validate(mission_contract.load(TEAM_ROOT / "interface" / "v2" / "mission_contract_v1.yaml"), TEAM_ROOT)
SCENARIOS = pd.DataFrame(MISSION["scenarios"])
display(SCENARIOS)
footprint_path = HANDOFF_BUNDLE / "interface_v2" / "pixel_footprint_v1.csv"
digest(footprint_path, "pixel_footprint_v1")
FOOTPRINT = pd.read_csv(footprint_path)
registry_path = HANDOFF_BUNDLE / "faults" / "fault_registry.yaml"
digest(registry_path, "fault_registry")
# every frozen file the figures read from the bundle must be the committed file, byte for byte
BUNDLE_COPIES = {
    "mission_contract_v1": (contract_path, TEAM_ROOT / "interface" / "v2" / "mission_contract_v1.yaml"),
    "pixel_footprint_v1": (footprint_path, TEAM_ROOT / "interface" / "v2" / "pixel_footprint_v1.csv"),
    "fault_registry": (registry_path, TEAM_ROOT / "config" / "targets" / "jwst" / "fault_registry.yaml"),
}
SAME_BYTES = {name: hashlib.sha256(bundle.read_bytes()).hexdigest() == hashlib.sha256(tree.read_bytes()).hexdigest() for name, (bundle, tree) in BUNDLE_COPIES.items()}
same_bytes = all(SAME_BYTES.values())
print(f"[CONTRACTS bundle copies] {SAME_BYTES}")
REGISTRY_CHECK = fault_registry.validate(fault_registry.load(TEAM_ROOT / "config" / "targets" / "jwst" / "fault_registry.yaml"), TEAM_ROOT)
FAMILIES = pd.DataFrame(REGISTRY_CHECK["families"])
display(FAMILIES)
# each family's status in each severity band, read from the bundle's registry
REGISTRY = yaml.safe_load(registry_path.read_text(encoding="utf-8"))
BANDS = list(REGISTRY["severity_bands"])
SEVERITY_ROWS = []
for group, entries in report.track(CONTRACT_STAGE, list(REGISTRY["families"].items())):
    for family_id, family in entries.items():
        status = (family.get("injection") or {}).get("status", "absent")
        covered = set(family.get("representable_bands") or []) if group == "visual" else set(family.get("bands") or {})
        SEVERITY_ROWS.append({"family": family_id, "group": group, "injection": status, **{band: (status if band in covered else "not representable") for band in BANDS}})
SEVERITY = pd.DataFrame(SEVERITY_ROWS)
display(SEVERITY)
display(pd.DataFrame([{"band": band, "min_size_m": spec["min_size_m"], "max_size_m": spec["max_size_m"]} for band, spec in REGISTRY["severity_bands"].items()]))
CONTRACT_STAGE.done("VALIDATED", mission_problems=len(MISSION["problems"]), scenarios=MISSION["verdict"]["scenarios"], instantiable=MISSION["verdict"]["instantiable"], bundle_matches_tree=same_bytes, footprint_rows=len(FOOTPRINT), registry_problems=len(REGISTRY_CHECK["problems"]), families=len(FAMILIES))

# %% [markdown]
# ### 7.2 The Contracts Figure

# %%
# plot scenario instantiation, the footprint against range and the fault families
print(f"[CONTRACTS figure start] scenarios={len(SCENARIOS)} footprint_rows={len(FOOTPRINT)} families={len(SEVERITY)} bands={BANDS}")
fig, axes = plt.subplots(1, 3, figsize=(17, 4.6))
states = SCENARIOS.get("state", pd.Series(["instantiable"] * len(SCENARIOS)))
axes[0].barh(SCENARIOS["id"], [1] * len(SCENARIOS), color=[figures.ACCENT if s == "instantiable" else "#ff6b6b" for s in states])
for i, s in enumerate(states):
    axes[0].text(0.5, i, s, ha="center", va="center", fontsize=9)
axes[0].set_xticks([])
axes[0].set_title(f"G1-21 scenarios: {MISSION['verdict']['instantiable']} of {MISSION['verdict']['scenarios']} instantiable")
axes[1].plot(FOOTPRINT["range_m"], FOOTPRINT["footprint_m"] * 1000, "o-", color=figures.ACCENT, label="pixel footprint")
axes[1].plot(FOOTPRINT["range_m"], FOOTPRINT["resolvable_m"] * 1000, "s--", color="#e5c07b", label="smallest resolvable feature")
axes[1].set_xlabel("range, m")
axes[1].set_ylabel("size, mm")
axes[1].set_title("G1-23 pixel footprint against the mission ranges")
axes[1].legend(fontsize=8)
STATUS_CODE = {"implemented": 3, "command": 2, "specified": 1, "not representable": 0}
grid = SEVERITY.set_index("family")[BANDS].apply(lambda column: column.map(STATUS_CODE)).astype(float).to_numpy()
axes[2].imshow(grid, cmap="Greens", vmin=0, vmax=3, aspect="auto")
axes[2].set_xticks(range(len(BANDS)), BANDS)
axes[2].set_yticks(range(len(SEVERITY)), [f"{f} ({g})" for f, g in zip(SEVERITY["family"], SEVERITY["group"], strict=True)], fontsize=8)
for (i, j), _ in np.ndenumerate(grid):
    axes[2].text(j, i, SEVERITY.iloc[i][BANDS[j]], ha="center", va="center", fontsize=7)
axes[2].set_title("G1-24 fault families by severity band")
fig.tight_layout()
FIG_CONTRACTS = figures.publish(fig, RUN.dir("figures") / "frozen_contracts.png", subject="G1-21 scenario instantiation, G1-23 pixel footprint and resolvable size against range, and G1-24 fault families by severity band", sidecar={"scenarios": SCENARIOS.to_dict(orient="records"), "footprint": FOOTPRINT.to_dict(orient="records"), "families": FAMILIES.to_dict(orient="records"), "severity": SEVERITY.to_dict(orient="records"), "severity_bands": REGISTRY["severity_bands"], "bundle": str(HANDOFF_BUNDLE)}, dpi=FIGURE_DPI)
print(f"[CONTRACTS figure] {FIG_CONTRACTS}")

# %% [markdown]
# ## 8. Swept Clearance
#
# ### 8.1 Target Mesh Boxes
#
# Measure every recorded trajectory point against every target mesh box, independently of the audit's segment test: the distance from the inspector's body origin to the nearest box, less the inspector's radius about that origin, is the clearance, and it must exceed the policy clearance at every point. Measure the gate's own term beside it: the gate expands every box by its margin along each axis, so its closest approach is the per-axis distance to the nearest box, and it can fail only within the reach of the expanded boxes from the zone centre.

# %%
# read the release mesh boxes in the target frame
SAMPLER.set_phase("swept_clearance")
BOX_STAGE = report.start("CLEARANCE boxes", scene=RELEASE_SCENE, label_attribute="semantic:class")
digest(RELEASE_SCENE, "release_scene")
digest(RELEASE_SCENE.parent / "asset_manifest.csv", "release_asset_manifest")
stage = Usd.Stage.Open(str(RELEASE_SCENE))
root = stage.GetDefaultPrim()
cache = UsdGeom.XformCache()
to_root = cache.GetLocalToWorldTransform(root).GetInverse()
LABEL_ATTRIBUTE = "semantic:class"


def semantic_class(prim: Usd.Prim) -> str:
    """The semantic class a mesh carries, or inherits from its nearest labelled ancestor."""
    while prim and prim.IsValid():
        attribute = prim.GetAttribute(LABEL_ATTRIBUTE)
        if attribute.IsValid() and attribute.Get():
            return str(attribute.Get())
        prim = prim.GetParent()
    return "unlabelled"


BOX_ROWS = []
PRIMS = list(Usd.PrimRange(root))
for prim in report.track(BOX_STAGE, PRIMS, every=max(1, len(PRIMS) // 10)):
    if not prim.IsA(UsdGeom.Mesh) or not prim.IsActive() or UsdGeom.Imageable(prim).ComputeVisibility() == UsdGeom.Tokens.invisible:
        continue
    if UsdGeom.Imageable(prim).ComputePurpose() not in (UsdGeom.Tokens.default_, UsdGeom.Tokens.render):
        continue
    points = np.asarray(UsdGeom.Mesh(prim).GetPointsAttr().Get(), dtype=np.float64)
    if not points.size:
        continue
    matrix = np.asarray(cache.GetLocalToWorldTransform(prim) * to_root)
    local = points @ matrix[:3, :3] + matrix[3, :3]
    BOX_ROWS.append({"path": str(prim.GetPath()), "component": semantic_class(prim), "low": local.min(axis=0), "high": local.max(axis=0)})
LOW = xp.asarray(np.stack([b["low"] for b in BOX_ROWS]))
HIGH = xp.asarray(np.stack([b["high"] for b in BOX_ROWS]))
BOX_STAGE.done(prims=len(PRIMS), meshes=len(BOX_ROWS), target_prim=root.GetPath(), extent_low=np.round(LOW.min(axis=0).get(), 3).tolist(), extent_high=np.round(HIGH.max(axis=0).get(), 3).tolist())

# %% [markdown]
# ### 8.2 Distance Of Every Recorded Step

# %%
# measure every trajectory point against every mesh box on the device, in chunks that bound device memory
contract = yaml.safe_load((LABEL_ZONE / "label_zone_contract_v1.yaml").read_text(encoding="utf-8"))
digest(LABEL_ZONE / "label_zone_contract_v1.yaml", "label_zone_contract_v1")
trajectory_path = LABEL_ZONE / "trajectory" / "encounter_trajectory.csv"
digest(trajectory_path, "encounter_trajectory")
TRAJ_DEVICE = cudf.read_csv(str(trajectory_path), nrows=(TRAJECTORY_ROWS_TEST if RUN_MODE == "test" else None), dtype={"time_s": "float64", "x_m": "float64", "y_m": "float64", "z_m": "float64"})
POINTS = TRAJ_DEVICE[["x_m", "y_m", "z_m"]].to_cupy()
TRAJ = TRAJ_DEVICE.to_pandas()
print(f"[CLEARANCE trajectory] rows={len(TRAJ)} source={trajectory_path} reader=cudf {cudf.__version__} device_bytes={POINTS.nbytes}")
RADIUS = float(contract["clearance"]["inspector"]["radius_about_body_origin_m"])
POLICY = float(contract["clearance"]["policy_clearance_m"])
nearest = xp.empty(len(POINTS), dtype=xp.float64)
nearest_box = xp.empty(len(POINTS), dtype=xp.int64)
nearest_axis = xp.empty(len(POINTS), dtype=xp.float64)
DIST_STAGE = report.start("CLEARANCE distance", points=len(POINTS), boxes=len(BOX_ROWS), chunk=DISTANCE_CHUNK, radius_m=f"{RADIUS:.4f}", policy_m=POLICY, device=GRANTED.device_uuids[0])
CHUNK_STARTS = range(0, len(POINTS), DISTANCE_CHUNK)
for start in report.track(DIST_STAGE, CHUNK_STARTS, total=len(CHUNK_STARTS), every=max(1, len(CHUNK_STARTS) // 10)):
    chunk = POINTS[start:start + DISTANCE_CHUNK, None, :]
    gap = xp.maximum(xp.maximum(LOW[None] - chunk, chunk - HIGH[None]), 0.0)
    distance = xp.sqrt((gap * gap).sum(axis=2))
    nearest[start:start + len(chunk)] = distance.min(axis=1)
    nearest_box[start:start + len(chunk)] = distance.argmin(axis=1)
    nearest_axis[start:start + len(chunk)] = gap.max(axis=2).min(axis=1)
CLEARANCE_M = (nearest - RADIUS).get()
AXIS_M = nearest_axis.get()
NEAREST = nearest_box.get()
worst = int(np.argmin(CLEARANCE_M))
MIN_CLEARANCE = float(CLEARANCE_M[worst])
CLOSEST = pd.Series([BOX_ROWS[i]["component"] for i in NEAREST]).value_counts().head(8)
DIST_STAGE.done(points=len(POINTS), min_clearance_m=f"{MIN_CLEARANCE:.4f}", at_time_s=f"{TRAJ['time_s'].iloc[worst]:.1f}", nearest_mesh=BOX_ROWS[NEAREST[worst]]["path"], policy_m=POLICY, radius_m=f"{RADIUS:.4f}")
# the run of record's own scope and controls, against which this independent recomputation is compared
digest(LABEL_ZONE / "run" / "path_scope.json", "path_scope")
digest(LABEL_ZONE / "run" / "clearance_controls.csv", "clearance_controls")
SCOPE_RECORD = json.loads((LABEL_ZONE / "run" / "path_scope.json").read_text(encoding="utf-8"))
CONTROL_RECORD = pd.read_csv(LABEL_ZONE / "run" / "clearance_controls.csv").set_index("control")
AGREEMENT_M = abs(float(CLEARANCE_M[worst] + RADIUS) - SCOPE_RECORD["closest_box_distance_m"])
print(f"[CLEARANCE record] closest_box_here_m={CLEARANCE_M[worst] + RADIUS:.9f} closest_box_record_m={SCOPE_RECORD['closest_box_distance_m']:.9f} difference_m={AGREEMENT_M:.3e} tolerance_m={AGREEMENT_TOL_M} compared={RUN_MODE == 'full'} negative_control_segments={int(CONTROL_RECORD.loc['negative_control', 'segments_meeting_boxes'])} standoff_control_segments={int(CONTROL_RECORD.loc['standoff_control', 'segments_meeting_boxes'])} standoff_bound_m={SCOPE_RECORD['standoff_bound_m']:.3f}")
# the gate's own terms: per-axis closest approach against its margin, and the farthest expanded-box corner from the zone centre
MARGIN = float(SCOPE_RECORD["gate_margin_m"])
axis_worst = int(np.argmin(AXIS_M))
GATE_CLOSEST = float(AXIS_M[axis_worst])
GATE_AGREEMENT_M = abs(GATE_CLOSEST - SCOPE_RECORD["gate_closest_approach_m"])
ZONE_CENTRE = np.asarray(contract["zones"]["centre_m"], dtype=np.float64)
STANDOFF_RADIUS = float(contract["zones"]["entries"]["standoff_shell"]["radius_m"])
REACH = float(np.linalg.norm(np.maximum(np.abs(LOW.get() - MARGIN - ZONE_CENTRE), np.abs(HIGH.get() + MARGIN - ZONE_CENTRE)), axis=1).max())
REACH_AGREEMENT_M = abs(REACH - SCOPE_RECORD["gate_reach_from_centre_m"])
print(f"[CLEARANCE gate] margin_m={MARGIN:.6f} closest_axis_here_m={GATE_CLOSEST:.9f} closest_axis_record_m={SCOPE_RECORD['gate_closest_approach_m']:.9f} difference_m={GATE_AGREEMENT_M:.3e} headroom_m={GATE_CLOSEST - MARGIN:.4f} at_time_s={TRAJ['time_s'].iloc[axis_worst]:.1f} reach_here_m={REACH:.9f} reach_record_m={SCOPE_RECORD['gate_reach_from_centre_m']:.9f} reach_difference_m={REACH_AGREEMENT_M:.3e} standoff_radius_m={STANDOFF_RADIUS:.4f} shell_fraction_record={SCOPE_RECORD['shell_fraction_inside_expanded_boxes']}")
display(CLOSEST.rename("points nearest to this component").to_frame())

# %% [markdown]
# ### 8.3 The Clearance Figure

# %%
# plot the path in 3D with the keep-out and standoff shells, and clearance against time with the policy margin
print(f"[CLEARANCE figure start] points={len(POINTS)} plot_stride={PLOT_STRIDE} min_clearance_m={MIN_CLEARANCE:.4f} policy_m={POLICY}")
centre = np.asarray(contract["zones"]["centre_m"])
fig = plt.figure(figsize=(16, 6))
ax3 = fig.add_subplot(1, 2, 1, projection="3d")
path = TRAJ[["x_m", "y_m", "z_m"]].to_numpy()[::PLOT_STRIDE]
ax3.plot(path[:, 0], path[:, 1], path[:, 2], color=figures.ACCENT, lw=0.8, label="inspector body origin")
u, v = np.mgrid[0:2 * np.pi:40j, 0:np.pi:20j]
for name, colour in (("keep_out_shell", "#ff6b6b"), ("standoff_shell", "#e5c07b")):
    r = contract["zones"]["entries"][name]["radius_m"]
    ax3.plot_wireframe(centre[0] + r * np.cos(u) * np.sin(v), centre[1] + r * np.sin(u) * np.sin(v), centre[2] + r * np.cos(v), color=colour, lw=0.3, alpha=0.5)
low_all, high_all = LOW.min(axis=0).get(), HIGH.max(axis=0).get()
ax3.scatter(*np.asarray([low_all, high_all]).T, color="w", s=4)
ax3.set_title("v6 JWST survey path in the release target frame, keep-out (red) and standoff (amber) shells")
ax3.set_xlabel("x, m")
ax3.set_ylabel("y, m")
ax3.set_zlabel("z, m")
ax = fig.add_subplot(1, 2, 2)
ax.plot(TRAJ["time_s"].to_numpy()[::PLOT_STRIDE] / 3600, CLEARANCE_M[::PLOT_STRIDE], color=figures.ACCENT, lw=0.8, label="nearest mesh box less swept radius")
ax.axhline(POLICY, color="#ff6b6b", ls="--", label=f"policy clearance {POLICY:g} m")
ax.axhline(SCOPE_RECORD["standoff_bound_m"], color="#e5c07b", ls=":", label=f"clearance any path outside the standoff shell keeps, {SCOPE_RECORD['standoff_bound_m']:.2f} m")
ax.plot(TRAJ["time_s"].to_numpy()[::PLOT_STRIDE] / 3600, AXIS_M[::PLOT_STRIDE] - MARGIN, color="#61afef", lw=0.8, label=f"gate headroom: per-axis distance less the {MARGIN:.2f} m margin")
ax.axhline(0.0, color="#61afef", ls="--", lw=0.8, label="the gate fails at zero headroom")
ax.set_xlabel("time, h")
ax.set_ylabel("clearance, m")
ax.set_title(f"Clearance over every recorded step, minimum {MIN_CLEARANCE:.2f} m, gate headroom {GATE_CLOSEST - MARGIN:.2f} m")
ax.legend(fontsize=8)
fig.tight_layout()
FIG_CLEARANCE = figures.publish(fig, RUN.dir("figures") / "swept_clearance.png", subject="the G1-03 survey path with the keep-out and standoff shells, and clearance to the nearest target mesh box against time", sidecar={"points": int(len(POINTS)), "min_clearance_m": MIN_CLEARANCE, "at_time_s": float(TRAJ["time_s"].iloc[worst]), "nearest_mesh": BOX_ROWS[NEAREST[worst]]["path"], "radius_m": RADIUS, "policy_m": POLICY, "closest_components": CLOSEST.to_dict(), "plot_stride": PLOT_STRIDE, "agreement_with_record_m": AGREEMENT_M, "gate_margin_m": MARGIN, "gate_closest_approach_m": GATE_CLOSEST, "gate_headroom_m": GATE_CLOSEST - MARGIN, "gate_agreement_with_record_m": GATE_AGREEMENT_M, "gate_reach_from_centre_m": REACH, "reach_agreement_with_record_m": REACH_AGREEMENT_M, "standoff_radius_m": STANDOFF_RADIUS, "path_scope_record": SCOPE_RECORD, "controls_record": CONTROL_RECORD.reset_index().to_dict(orient="records")}, dpi=FIGURE_DPI)
print(f"[CLEARANCE figure] {FIG_CLEARANCE}")

# %% [markdown]
# ## 9. Acceptance & Close-Out
#
# ### 9.1 Acceptance Sheet
#
# Each figure stands on a check this run recomputed from its inputs.

# %%
# record every acceptance criterion against its recomputation
FIGS = [FIG_GLARE, FIG_SUITE, FIG_PACKAGES, FIG_JWST, FIG_CONTRACTS, FIG_CLEARANCE]
ACCEPT.record("CE-01", "Every input this run reads is digested, files by their sha256, frame sets by the sorted listing of their files and digests, and packages by their own manifests, and every figure carries its sidecar", passed=bool(INPUTS) and all(f.with_suffix(f.suffix + ".sidecar.json").is_file() for f in FIGS), measured=f"inputs={len(INPUTS)} files={sum(r['kind'] == 'file' for r in INPUTS)} listings={sum(r['kind'] == 'listing' for r in INPUTS)} listed_files={sum(r['files'] for r in INPUTS if r['kind'] == 'listing')} figures={len(FIGS)}", evidence="tables/inputs.csv")
OVER_LIMIT = {r["noise_floor"] for r in TOL_ROWS if r["warmup_recomputed_s"] is None or r["warmup_recomputed_s"] > DERIVATION["max_shader_warmup_s"]}
REFUSED_RECORDED = {r["noise_floor"] for r in DERIVATION["refused"]}
RECOMPUTED_AGREES = all(r["valid_recomputed"] == r["valid"] and r["warmup_recomputed_s"] == r["max_shader_warmup_s"] and r["launches_recomputed"] == r["launches"] for r in TOL_ROWS)
ACCEPT.record("CE-02", "The glare tolerance is the largest over the runs the validity rule admits; the derivation tool's own rule, re-applied to every run's sealed launch reports, reproduces each recorded verdict, warmup and launch count; and the refused runs are exactly those over the warmup limit, in both directions", passed=max(r["tolerance_stops"] for r in TOL_ROWS if r["valid"]) == ADOPTED and RECOMPUTED_AGREES and OVER_LIMIT == REFUSED_RECORDED == {r["noise_floor"] for r in TOL_ROWS if not r["valid_recomputed"]}, measured=f"adopted={ADOPTED:.6e} admitted={sum(r['valid_recomputed'] for r in TOL_ROWS)} refused={len(REFUSED_RECORDED)} over_limit={len(OVER_LIMIT)} recomputed_agrees={RECOMPUTED_AGREES} limit_s={DERIVATION['max_shader_warmup_s']}", evidence=str(TOLERANCE_DERIVATION))
ACCEPT.record("CE-03", "Every G1-18 suite validation case comes out as designed", passed=SUITE_AS_EXPECTED, measured=f"cases={len(CASES)}", evidence=str(SUITE_VALIDATION / "summary.json"))
ACCEPT.record("CE-04", "The published Roman v0.2 root depends on nothing outside its package and the readable roots, and every v0.2 frame equals its certified frame within the baseline's repeat", passed="v0_2" in ESCAPES and not ESCAPES["v0_2"] and ROMAN_EQ["within"], measured=f"escapes={ {k: len(v) for k, v in ESCAPES.items()} } identical={ROMAN_EQ['identical']}/{ROMAN_EQ['frames']} missing={len(ROMAN_EQ['missing'])}", evidence=str(ROMAN_GATE_RUN))
ACCEPT.record("CE-05", "The JWST gate at the package self-containment definition is green and every shipped frame has its certified pair; how many frames equal their certified frame within their own certified repeat, and the largest excess, are recorded, since the gate's glare verdict rests on its estimator", passed=bool(JWST_ACCEPT["green"]) and not JWST_EQ["missing"] and JWST_EQ["frames"] > 0, measured=f"counts={JWST_ACCEPT['counts']} frames={JWST_EQ['frames']} missing={len(JWST_EQ['missing'])} identical={JWST_EQ['identical']} within_own_repeat={JWST_WITHIN}/{len(JWST_FRAMES)} largest_excess={JWST_EXCESS} candidate_max_abs={JWST_EQ['candidate_max_abs']} repeat_max_abs={JWST_EQ['repeat_max_abs']}", evidence=str(JWST_GATE_RUN / "reports" / "acceptance.json"))
ACCEPT.record("CE-06", "The frozen mission contract validates with every scenario instantiable, the bundle copies of the mission contract, pixel footprint and fault registry are the committed files, and the fault registry validates", passed=not MISSION["problems"] and MISSION["verdict"]["instantiable"] == MISSION["verdict"]["scenarios"] and same_bytes and not REGISTRY_CHECK["problems"], measured=f"scenarios={MISSION['verdict']['instantiable']}/{MISSION['verdict']['scenarios']} bundle_copies={SAME_BYTES} registry_problems={len(REGISTRY_CHECK['problems'])}", evidence=str(HANDOFF_BUNDLE))
CONTROLS_HOLD = int(CONTROL_RECORD.loc["negative_control", "segments_meeting_boxes"]) > 0 and int(CONTROL_RECORD.loc["standoff_control", "segments_meeting_boxes"]) == 0 and SCOPE_RECORD["standoff_bound_m"] > POLICY
GATE_HOLDS = GATE_CLOSEST > MARGIN and REACH_AGREEMENT_M <= AGREEMENT_TOL_M and REACH < STANDOFF_RADIUS and (GATE_AGREEMENT_M <= AGREEMENT_TOL_M or RUN_MODE != "full")
ACCEPT.record("CE-07", "Every recorded trajectory point stays farther than the policy clearance from every target mesh box beyond the inspector's radius and outside every expanded box of the gate, this recomputation of both closest approaches and of the gate's reach agrees with the run of record's path scope, the reach lies inside the standoff shell, and the run of record's negative control failed, its standoff control cleared and its standoff bound exceeds the policy clearance", passed=MIN_CLEARANCE > POLICY and contract["clearance"]["verdict"].startswith("PASS") and (AGREEMENT_M <= AGREEMENT_TOL_M or RUN_MODE != "full") and GATE_HOLDS and CONTROLS_HOLD, measured=f"min_clearance_m={MIN_CLEARANCE:.4f} policy_m={POLICY} points={len(POINTS)} agreement_m={AGREEMENT_M:.3e} gate_headroom_m={GATE_CLOSEST - MARGIN:.4f} gate_agreement_m={GATE_AGREEMENT_M:.3e} reach_m={REACH:.4f} standoff_radius_m={STANDOFF_RADIUS:.4f} reach_agreement_m={REACH_AGREEMENT_M:.3e} standoff_bound_m={SCOPE_RECORD['standoff_bound_m']:.3f} controls_hold={CONTROLS_HOLD}", evidence=str(LABEL_ZONE))
display(ACCEPT.frame())
INPUTS_PATH = RUN.write_text(RUN.dir("tables") / "inputs.csv", pd.DataFrame(INPUTS).to_csv(index=False), role="table")
ACCEPT_PATH = RUN.write_json(RUN.dir("reports") / "acceptance.json", ACCEPT.payload(), role="report")
print(f"[ACCEPTANCE] green={ACCEPT.green} counts={ACCEPT.counts} sheet={ACCEPT_PATH} inputs={INPUTS_PATH}")

# %% [markdown]
# ### 9.2 Compute Used
#
# Processor, device, device memory, host memory, disk and network across every phase.

# %%
# stop the sampler and plot compute across the phases
SAMPLES = SAMPLER.stop()
TELEMETRY_PATH = SAMPLER.write(RUN.dir("reports") / "telemetry.parquet")
PHASES = perf.phase_table(SAMPLES)
display(PHASES)
FIGURE_COMPUTE = figures.publish(figures.compute_plot(SAMPLES, title=f"Compute across {EXPERIMENT} phases"), RUN.dir("figures") / "compute_usage.png", subject="processor, device, device memory, host memory, disk and network across every phase", sidecar={"phases": PHASES.to_dict(orient="records")}, dpi=FIGURE_DPI)
print(f"[TELEMETRY] samples={len(SAMPLES)} phases={len(PHASES)} peak_gpu_mib={SAMPLER.peak_gpu_mib():,.0f} csv={TELEMETRY_PATH} figure={FIGURE_COMPUTE}")

# %% [markdown]
# ### 9.3 Close-Out
#
# The headline numbers and the artifact paths a reviewer needs.

# %%
# close the run with the headline numbers and artifact paths
ELAPSED_S = time.perf_counter() - NOTEBOOK_STARTED
SUMMARY = {
    **RUN.identity(),
    "attempt": ATTEMPT["attempt_id"],
    "protocol_sha256": ATTEMPT["protocol_sha256"],
    "glare_tolerance_stops": ADOPTED,
    "suite_as_expected": SUITE_AS_EXPECTED,
    "roman_escapes": {k: len(v) for k, v in ESCAPES.items()},
    "roman_frames_identical": f"{ROMAN_EQ['identical']}/{ROMAN_EQ['frames']}",
    "jwst_gate_green": bool(JWST_ACCEPT["green"]),
    "jwst_frames": JWST_EQ["frames"],
    "mission_instantiable": f"{MISSION['verdict']['instantiable']}/{MISSION['verdict']['scenarios']}",
    "clearance_points": int(len(POINTS)),
    "min_clearance_m": MIN_CLEARANCE,
    "figures": [str(f) for f in FIGS],
    "acceptance_green": ACCEPT.green,
    "acceptance_counts": ACCEPT.counts,
    "device_uuid": GRANTED.device_uuids[0],
    "peak_gpu_mib_sampled": round(SAMPLER.peak_gpu_mib(), 1),
    "elapsed_s": round(ELAPSED_S, 1),
}
SUMMARY_PATH = RUN.write_json(RUN.dir("reports") / "run_summary.json", SUMMARY, role="report")
display(pd.DataFrame([SUMMARY]).T.rename(columns={0: "value"}))
print(f"[{EXPERIMENT} done] green={ACCEPT.green} min_clearance_m={MIN_CLEARANCE:.4f} jwst_gate_green={JWST_ACCEPT['green']} elapsed_s={ELAPSED_S:.1f} summary={SUMMARY_PATH}")
