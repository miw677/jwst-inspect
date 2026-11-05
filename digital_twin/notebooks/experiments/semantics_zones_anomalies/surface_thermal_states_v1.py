# %% [markdown]
# # 1. Surface Thermal States
# Build the per-face surface thermal states an inspector LWIR camera images on the current JWST and Roman releases: JWST from the approved sunshield run of record rebuilt on the current release's geometry, Roman from a steady radiative equilibrium of its as-built meshes solved on the GPU with NVIDIA Warp, each value a sourced number or a sourced bound, judged against NASA's published sun shade temperatures, then image both through the device LWIR view the observatory window runs.
#
# ## Contents
# - [1. Surface Thermal States](#1-surface-thermal-states)
# - [2. Setup & Parameters](#2-setup--parameters)
# - [3. JWST State](#3-jwst-state)
# - [4. Roman Sources](#4-roman-sources)
# - [5. Roman Network](#5-roman-network)
# - [6. Roman Solve](#6-roman-solve)
# - [7. Gates](#7-gates)
# - [8. States & LWIR Preview](#8-states--lwir-preview)
# - [9. Staging & Summary](#9-staging--summary)
#
# **Goal:** one surface thermal state per current target that the observatory's LWIR window can image, with the uncertainty it carries stated.
# **Deliverables:** the JWST identity checks, the Roman coating rows and cases, the solver ladders and bracket, the gates, both states, LWIR previews with a frame-time probe, the staged `surface_thermal_states` v1, a compute plot and a summary.
# **Acceptance:** the protocol `research/studies/semantics_zones_anomalies/protocols/surface_thermal_states_v1.md`, registered before this run.

# %% [markdown]
# ## 2. Setup & Parameters
# Load the libraries, read the knobs, assert the scheduled GPU and start the compute sampler.

# %% [markdown]
# ### 2.1 Imports
# Load the file, table, plotting and GPU APIs this notebook uses.

# %%
# Load the libraries this experiment uses, each with its role.
import ast  # fact values stored as Python literals
import hashlib  # digests of inputs and staged files
import io  # the technical-information member read from its tarball
import json  # sidecars, records and the summary
import os  # documented knobs
import platform  # interpreter version for the reproduction record
import re  # statements read from source documents
import shutil  # staging copies
import subprocess  # device query and the custody scan
import sys  # interpreter version
import tarfile  # the Roman technical-information release
import time  # elapsed time
from pathlib import Path  # artifact paths

import matplotlib.pyplot as plt  # maps, ladders, bracket and previews
import numpy as np  # host arrays
import pandas as pd  # tables
import psutil  # host resources
import scipy.linalg as sla  # orthonormal view axes about a normal
import warp as wp  # GPU ray queries
import yaml  # model maps and the inspector sheet
from IPython.display import display  # tables
from pxr import Usd  # scene stages
from tqdm.auto import tqdm  # loop progress

from dtlib import (
    coatings,  # Henninger 1984 rows read from the report text
    publication,  # staging and the reproduction record
    telemetry,  # background compute sampler
)
from dtlib import damage_sources as ds  # fact numbers as the sources notebook writes them
from dtlib import lwir_view as lv  # the device LWIR view the observatory window runs
from dtlib import surface_thermal as st  # scene faces, the JWST state and the state files
from dtlib import thermal_surface as ts  # the surface radiative solver

wp.init()
print(f"[states imports] python={sys.version.split()[0]} numpy={np.__version__} pandas={pd.__version__} warp={wp.__version__} solver={ts.__file__} view={lv.__file__}", flush=True)
print(f"[states imports] warp CUDA devices visible: {wp.get_cuda_device_count()}", flush=True)

# %% [markdown]
# ### 2.2 Parameters
# Every input path, ladder, case and gate knob, with its documented default; the model maps point every number at its source.

# %%
# Resolve the parameters and the output tree.
RUN_MODE = os.environ.get("DT_RUN_MODE", "full")
SEED = int(os.environ.get("DT_SEED", "50"))
ATTEMPT_ROOT = Path(os.environ["DT_ATTEMPT_ROOT"])
TEAM_ROOT = Path.cwd()
ATTEMPT = json.loads((ATTEMPT_ROOT / "attempt.json").read_text(encoding="utf-8"))
JWST_SCENE = Path(os.environ.get("DT_STATES_JWST_SCENE", "/data/shared/assets/digital_twin/jwst_inspect_scene/versions/v4/jwst_inspect_scene_v4.usda"))
STATES_VERSION = os.environ.get("DT_STATES_VERSION", "v2")  # the surface_thermal_states version this run stages
JWST_PRIOR_SCENE = Path(os.environ.get("DT_STATES_JWST_PRIOR_SCENE", "/data/shared/assets/digital_twin/jwst_inspect_scene/versions/v2/jwst_inspect_scene_v2.usda"))  # the release CP3 was solved on
CP3_ROOT = Path(os.environ.get("DT_STATES_CP3_RECORD", "/data/groups/digital_twin/records/runs/semantics_zones_anomalies/sunshield_thermal_v1__20261004T151653Z__apmc5__1c0ee1")) / "attempt"
JWST_CONFIG = Path(os.environ.get("DT_STATES_JWST_CONFIG", "config/thermal/sunshield_thermal_v1.yaml"))
ROMAN_CONFIG = Path(os.environ.get("DT_STATES_ROMAN_CONFIG", "config/thermal/roman_thermal_v1.yaml"))
LWIR_SHEET = Path(os.environ.get("DT_STATES_LWIR_SHEET", "/data/shared/assets/digital_twin/inspector_microsat/versions/v3/inspector_spec_v1_2.yaml"))
FLIGHT_STATE_ROMAN = Path(os.environ.get("DT_STATES_FLIGHT_STATE_ROMAN", "/data/shared/assets/digital_twin/flight_stages/versions/v6/flight_state_roman.json"))
FLIGHT_RECORD = Path(os.environ.get("DT_STATES_FLIGHT_RECORD", "/data/groups/digital_twin/records/runs/lighting_epochs/flight_epoch_replay__20261026T201809Z__apmc5__8e3259"))
OBLIQUITY_DEG = float(os.environ.get("DT_STATES_OBLIQUITY_DEG", "23.4392794444"))  # J2000 obliquity, the flight replay's OBLIQUITY_J2000_DEG
CORE_BANDS = int(os.environ.get("DT_STATES_CORE_BANDS", "24"))  # the run of record's production band count
KNOBS = ts.surface_knobs(RUN_MODE)
PATCH_LADDER = [float(v) for v in os.environ.get("DT_SURFACE_PATCH_LADDER", "0.25:0.125" if RUN_MODE == "full" else "1.0").split(":")]
RAY_LADDER = [int(float(v)) for v in os.environ.get("DT_SURFACE_RAY_LADDER", "4096:16384" if RUN_MODE == "full" else "128:256").split(":")]
ENCLOSED_FRAC = float(os.environ.get("DT_SURFACE_ENCLOSED_FRAC", "0.5"))
GATE_CLOSURE = float(os.environ.get("DT_GATE_SURFACE_CLOSURE", "1e-9"))
GATE_PATCH_K = float(os.environ.get("DT_GATE_SURFACE_PATCH_K", "5.0"))
GATE_RAY_K = float(os.environ.get("DT_GATE_SURFACE_RAY_K", "2.0"))
GATE_RECIPROCITY_RATIO = float(os.environ.get("DT_GATE_SURFACE_RECIPROCITY_RATIO", "0.65"))
GATE_UNCONVERGED_AREA = float(os.environ.get("DT_GATE_SURFACE_UNCONVERGED_AREA", "0.05"))  # largest share of the solved area whose body side may stay unconverged, and so unknown
PREVIEW_FRAMES = int(os.environ.get("DT_PREVIEW_FRAMES", "60" if RUN_MODE == "full" else "5"))
PREVIEW_RANGE_M = {"JWST": float(os.environ.get("DT_PREVIEW_RANGE_JWST_M", "40")), "Roman": float(os.environ.get("DT_PREVIEW_RANGE_ROMAN_M", "20"))}
POLL_S = float(os.environ.get("DT_STATES_POLL_S", "5"))
SHARED_PREFIX = "/data/shared/"
OUTPUT_ROOT = ATTEMPT_ROOT / "outputs"
TABLES, FIGURES, STATES = OUTPUT_ROOT / "tables", OUTPUT_ROOT / "figures", OUTPUT_ROOT / "states"
for folder in tqdm((TABLES, FIGURES, STATES), desc="folders"):
    folder.mkdir(parents=True, exist_ok=True)
roman_cfg = yaml.safe_load(ROMAN_CONFIG.read_text(encoding="utf-8"))
SOURCES = Path(roman_cfg["sources"]["record"])
started = time.perf_counter()
np.random.seed(SEED)
print(f"[states params] run_mode={RUN_MODE} seed={SEED} attempt={ATTEMPT['attempt_id']} protocol={ATTEMPT['protocol']} sha={ATTEMPT['protocol_sha256'][:16]}", flush=True)
print(f"[states params] jwst={JWST_SCENE} prior={JWST_PRIOR_SCENE.name} cp3={CP3_ROOT.parent.name} roman={roman_cfg['scene']['path']} sources={SOURCES.parent.name} sheet={LWIR_SHEET}", flush=True)
print(f"[states params] knobs={KNOBS} patch ladder {PATCH_LADDER} m, ray ladder {RAY_LADDER}, enclosed share {ENCLOSED_FRAC}", flush=True)
print(f"[states params] gates: closure {GATE_CLOSURE}, patch {GATE_PATCH_K} K, rays {GATE_RAY_K} K, reciprocity ratio {GATE_RECIPROCITY_RATIO}; preview {PREVIEW_FRAMES} frames at {PREVIEW_RANGE_M} m", flush=True)

# %% [markdown]
# ### 2.3 Device & Compute Sampler
# Assert the scheduled GPU, record its memory integrity counters and start sampling CPU, memory, device, disk and network.

# %%
# Check the allocation, snapshot ECC and start the sampler.
device = wp.get_device("cuda:0")
ECC_QUERY = "uuid,name,memory.total,ecc.mode.current,ecc.errors.corrected.volatile.total,ecc.errors.uncorrected.volatile.total,remapped_rows.uncorrectable,remapped_rows.pending,remapped_rows.failure"
ecc_start = subprocess.run(["nvidia-smi", f"--query-gpu={ECC_QUERY}", "--format=csv,noheader"], capture_output=True, text=True, check=True).stdout.strip()
if not os.environ.get("SLURM_JOB_ID") or wp.get_cuda_device_count() < 1:
    raise SystemExit(f"a scheduled GPU allocation is required: job={os.environ.get('SLURM_JOB_ID')} devices={wp.get_cuda_device_count()}")
print(f"[states device] job={os.environ.get('SLURM_JOB_ID')} device={device.name} sm_{device.arch} vram_gib={device.total_memory / 2**30:.1f} ecc_start='{ecc_start}'", flush=True)
# USD's plugin registry must be initialised before the sampler thread starts, or the first stage open deadlocks against it
Usd.Stage.CreateInMemory()
sampler = telemetry.Sampler(interval_s=POLL_S).start()
sampler.set_phase("jwst")
print(f"[states compute] sampling every {POLL_S} s cpus={psutil.cpu_count()} ram_gib={psutil.virtual_memory().total / 2**30:.0f}", flush=True)

# %% [markdown]
# ## 3. JWST State
# Prove the current release carries the geometry the CP3 run of record solved, then rebuild its reference temperatures on it face by face.

# %% [markdown]
# ### 3.1 Geometry Identity
# Hash the world triangles of every root the CP3 model reads, on the release CP3 solved and on the current release.

# %%
# Compare the thermal-relevant roots of the release CP3 solved and the current release.
jwst_cfg = yaml.safe_load(JWST_CONFIG.read_text(encoding="utf-8"))
thermal_roots = sorted(set(jwst_cfg["membranes"]["prims"] + jwst_cfg["membranes"]["coated_copies"] + [p for b in jwst_cfg["boundaries"] for p in b["prims"]]
                           + [b["prim"] for b in jwst_cfg["core_profile"]["bodies"]] + jwst_cfg["occluders"]["prims"]))
print(f"[jwst identity] hashing {len(thermal_roots)} roots on {JWST_PRIOR_SCENE.name} and {JWST_SCENE.name}", flush=True)
t0 = time.perf_counter()
digest_prior, digest_now = st.geometry_digest(JWST_PRIOR_SCENE, thermal_roots), st.geometry_digest(JWST_SCENE, thermal_roots)
identity = pd.DataFrame([{"root": r, "v2_sha256": digest_prior[r][:16], "v3_sha256": digest_now[r][:16], "identical": digest_prior[r] == digest_now[r]} for r in thermal_roots])
identity.to_csv(TABLES / "jwst_identity.csv", index=False)
print(f"[jwst identity] {int(identity.identical.sum())} of {len(identity)} roots identical in {time.perf_counter() - t0:.1f} s", flush=True)
display(identity)

# %% [markdown]
# ### 3.2 Rebuild On The Release
# Read the reference case from the CP3 bracket, rebuild the CP3 patch numbering on the release and give every triangle its membrane cell, boundary or core-profile temperature.

# %%
# Build the JWST state.
print(f"[jwst state] building from {CP3_ROOT} with {JWST_CONFIG} and {CORE_BANDS} core bands", flush=True)
t0 = time.perf_counter()
jwst = st.jwst_state(JWST_SCENE, CP3_ROOT, JWST_CONFIG, CORE_BANDS, log=lambda m: print(m, flush=True))
jwst_summary = st.summary(jwst["state"])
print(f"[jwst state] {jwst_summary} in {time.perf_counter() - t0:.1f} s", flush=True)

# %% [markdown]
# ### 3.3 Bodies Against The Run Of Record
# The bus, telescope-side and core-profile triangle counts must equal what the CP3 run itself recorded in `bodies.csv`.

# %%
# Compare body triangle counts with the CP3 record.
bodies_rec = pd.read_csv(CP3_ROOT / "outputs/tables/bodies.csv")
rec_counts = {"spacecraft_bus_boundary": int(bodies_rec.loc[bodies_rec.role == "boundary at the bus temperature", "triangles"].sum()),
              "telescope_side_boundary": int(bodies_rec.loc[bodies_rec.role == "boundary at the telescope-side temperature", "triangles"].sum()),
              "core_profile": int(bodies_rec.loc[bodies_rec.role == "boundary on the core profile", "triangles"].sum())}
names = jwst["meta"]["bodies"]
jwst_bodies = pd.DataFrame([{"body": n, "triangles": int((jwst["state"]["body"] == i).sum()), "record_triangles": rec_counts.get(n),
                             "t_min_k": float(np.nanmin(jwst["state"]["temperature_front_k"][jwst["state"]["body"] == i])) if np.isfinite(jwst["state"]["temperature_front_k"][jwst["state"]["body"] == i]).any() else np.nan,
                             "t_max_k": float(np.nanmax(jwst["state"]["temperature_front_k"][jwst["state"]["body"] == i])) if np.isfinite(jwst["state"]["temperature_front_k"][jwst["state"]["body"] == i]).any() else np.nan}
                            for i, n in enumerate(names)])
jwst_bodies["matches_record"] = [n not in rec_counts or int((jwst["state"]["body"] == i).sum()) == rec_counts[n] for i, n in enumerate(names)]
jwst_bodies.to_csv(TABLES / "jwst_bodies.csv", index=False)
print(f"[jwst bodies] record counts {rec_counts}; all match {bool(jwst_bodies.matches_record.all())}", flush=True)
display(jwst_bodies)

# %% [markdown]
# ### 3.4 JWST Map
# Plot each known triangle's temperature from the sun side and from the telescope side, unknown bodies in grey.

# %%
# Draw the JWST state.
print("[jwst figure] drawing the state from the stack normal's two sides", flush=True)


def scatter_state(ax, state, axis_u, axis_v, view, title, label, stride):
    """Triangle centroids projected on two axes, coloured by the temperature of the side facing the view direction."""
    c = state["tris"].mean(axis=1)[::stride]
    n = st.normals(state["tris"][::stride])
    facing = n @ view < 0
    t = np.where(facing, state["temperature_front_k"][::stride], state["temperature_back_k"][::stride])
    order = np.argsort(c @ -view)
    known = np.isfinite(t[order])
    ax.scatter((c @ axis_u)[order][~known], (c @ axis_v)[order][~known], s=0.2, color="#3a3a3a")
    sc = ax.scatter((c @ axis_u)[order][known], (c @ axis_v)[order][known], c=t[order][known], s=0.2, cmap="inferno")
    ax.set_title(title)
    ax.set_aspect("equal")
    plt.colorbar(sc, ax=ax, label=label)


# the CP3 stack frame's normal points away from the Sun side, so the sunward axis is its negative
jwst_sunward = -np.asarray(st.stack_normal(JWST_SCENE, jwst_cfg["membranes"]["prims"][0]))
e1, e2 = sla.null_space(jwst_sunward[None])[:, 0], sla.null_space(jwst_sunward[None])[:, 1]
fig, axes = plt.subplots(1, 2, figsize=(14, 6))
stride = max(1, len(jwst["state"]["tris"]) // 400000)
scatter_state(axes[0], jwst["state"], e1, e2, -jwst_sunward, "JWST seen from the Sun side", "K", stride)
scatter_state(axes[1], jwst["state"], e1, e2, jwst_sunward, "JWST seen from the telescope side", "K", stride)
fig.tight_layout()
fig.savefig(FIGURES / "jwst_state.png", dpi=110)
(FIGURES / "jwst_state.sidecar.json").write_text(json.dumps({"summary": jwst_summary, "bodies": jwst_bodies.to_dict(orient="records"), "case": jwst["meta"]["case_values"]}, indent=2, default=float))
print(f"[jwst figure] wrote {FIGURES / 'jwst_state.png'}", flush=True)
plt.show()

# %% [markdown]
# ## 4. Roman Sources
# Read every Roman value from its document: the Henninger 1984 coating rows, the set points, the blanket leak, the irradiance and the attitude.

# %% [markdown]
# ### 4.1 Coating Rows
# Read the named Henninger tables from the report text and check the rows the earlier extraction already holds.

# %%
# Read the coating tables.
sampler.set_phase("roman_sources")
src = lambda key: SOURCES / roman_cfg["sources"][key]  # noqa: E731
henninger = src("henninger_1984")
print(f"[roman coatings] reading {list(roman_cfg['coating_tables'])} from {henninger} sha256 {hashlib.sha256(henninger.read_bytes()).hexdigest()[:16]}", flush=True)
coat_tables = coatings.tables(henninger, roman_cfg["coating_tables"])
rows = pd.concat([df.assign(table=name) for name, df in coat_tables.items()], ignore_index=True)
rows["thickness_mil"] = [float(m.group(1)) if (m := re.match(r"^([0-9.]+)\s*mil", re.sub(r"rail", "mil", re.sub(r"^\]", "1", re.sub(r"^!\s*0", "10", it))))) else np.nan for it in rows["item"]]
rows.to_csv(TABLES / "coating_rows.csv", index=False)
extracted = {"vapor_deposited": pd.read_csv(SOURCES / "outputs/tables/henninger_1984__vapor_deposited.csv"), "kapton_aluminum_backing": pd.read_csv(SOURCES / "outputs/tables/henninger_1984__kapton_aluminium_backing.csv")}
# every row this reading takes from a section the earlier extraction also read must be one of that extraction's rows
check_rows = []
for name, sections in tqdm((("vapor_deposited", ("vapor_deposited", "solar_cells")), ("kapton_aluminum_backing", ("kapton_aluminum_backing",))), desc="coating row checks"):
    ref = extracted[name]
    for sec in sections:
        for _, r in coat_tables[sec].iterrows():
            hit = ref[(np.isclose(ref.alpha_s, r.alpha_s)) & (np.isclose(ref.epsilon_n, r.epsilon_n))]
            check_rows.append({"table": sec, "item": r["item"], "line": int(r.line), "alpha_s": r.alpha_s, "epsilon_n": r.epsilon_n, "in_earlier_extraction": len(hit) > 0})
row_check = pd.DataFrame(check_rows)
print(f"[roman coatings] {len(rows)} rows over {rows.table.nunique()} tables; rows of the overlapping sections found in the earlier extraction: {int(row_check.in_earlier_extraction.sum())} of {len(row_check)}", flush=True)
display(rows.groupby("table").agg(rows=("item", "size"), alpha_min=("alpha_s", "min"), alpha_max=("alpha_s", "max"), eps_min=("epsilon_n", "min"), eps_max=("epsilon_n", "max")))
display(row_check[~row_check.in_earlier_extraction])

# %% [markdown]
# ### 4.2 Coating Cases
# Per solved class the coldest, reference and hottest rows by the protocol's rule on solar absorptance over emittance.

# %%
# Select the coating rows of each class and case.
case_rows = []
for cls, spec in tqdm(list(roman_cfg["classes"].items()), desc="coating classes"):
    if spec["role"] != "solved":
        continue
    pick = []
    for sel in spec["rows"]:
        t = coat_tables[sel["table"]].copy()
        t["thickness_mil"] = rows.loc[rows.table == sel["table"], "thickness_mil"].to_numpy()
        if "item" in sel:
            t = t[t["item"] == sel["item"]]
        if "min_mil" in sel:
            t = t[t.thickness_mil >= sel["min_mil"]]
        pick.append(t.assign(table=sel["table"]))
    cand = pd.concat(pick, ignore_index=True)
    cand["ratio"] = cand.alpha_s / cand.epsilon_n
    cand = cand.sort_values(["ratio", "line"]).reset_index(drop=True)
    chosen = {"cold": cand.iloc[0], "reference": cand.iloc[(len(cand) - 1) // 2], "hot": cand.iloc[-1]}
    for case, r in chosen.items():
        case_rows.append({"class": cls, "case": case, "table": r.table, "item": r["item"], "line": int(r.line), "alpha_s": float(r.alpha_s), "epsilon_n": float(r.epsilon_n), "ratio": float(r.ratio), "candidates": len(cand)})
coating_cases = pd.DataFrame(case_rows)
coating_cases.to_csv(TABLES / "coating_cases.csv", index=False)
print(f"[roman cases] {coating_cases['class'].nunique()} solved classes x 3 cases", flush=True)
display(coating_cases)

# %% [markdown]
# ### 4.3 Set Points, Leak, Irradiance & Attitude
# Read each set point from its statement, the leak's conservative end from ICES-2018-35, the bus interior from the Roman technical repository, the irradiance at Roman's epoch distance and the epoch elongation from the sealed Horizons states.

# %%
# Read the remaining Roman inputs.


def statement(source, pattern):
    """The first number a source document states in the given pattern."""
    path = src(source)
    text = subprocess.run(["pdftotext", str(path), "-"], capture_output=True, text=True, check=True).stdout
    found = re.findall(pattern, text)
    if not found:
        raise ValueError(f"{source} ({path.name}) states nothing matching {pattern!r}")
    return float(found[0])


def interior(spec):
    """An interior temperature from its source, a document pattern or the technical-information key."""
    if spec["source"] == "technical_information":
        with tarfile.open(roman_cfg["sources"]["technical_information"]) as tar:
            doc = yaml.safe_load(io.TextIOWrapper(tar.extractfile(roman_cfg["sources"]["technical_member"]), encoding="utf-8"))
        section, key = spec["key"].split(".")
        return float(str(doc[section][key]).split()[0])
    return statement(spec["source"], spec["pattern"])


def fact(table, source, name):
    """Numeric values of one matched fact of a sources record's facts table."""
    return [ds.number(v) for v in ast.literal_eval(table[(table.source_id == source) & (table.fact == name)]["values"].iloc[0])]


facts = pd.read_csv(src("facts"))
sun_cfg = roman_cfg["sun"]["irradiance"]
facts_sun = pd.read_csv(sun_cfg["record"])
vd = coat_tables["vapor_deposited"].set_index("item")
bounds = []
for b in tqdm(roman_cfg["boundaries"], desc="boundary set points"):
    t = b["temperature_k"]
    lo_k, hi_k = (statement(t["low"]["source"], t["low"]["pattern"]), statement(t["high"]["source"], t["high"]["pattern"])) if "low" in t else (statement(t["source"], t["pattern"]),) * 2
    e = b["emittance"]
    bounds.append({"name": b["name"], "prims": b["prims"], "t_low_k": lo_k, "t_high_k": hi_k, "eps_low": float(vd.loc[e["low"]["item"], e["low"]["field"]]), "eps_high": float(e["high"]["value"])})
leak_hi = statement(roman_cfg["blanket_leak"]["effective_emittance"]["high"]["source"], roman_cfg["blanket_leak"]["effective_emittance"]["high"]["pattern"])
leak = {"low": float(roman_cfg["blanket_leak"]["effective_emittance"]["low"]["value"]), "high": leak_hi}
interiors = [{"prims": i["prims"], "t_k": interior(i["temperature_k"])} for i in roman_cfg["blanket_leak"]["interiors"]]
s1au = fact(facts_sun, sun_cfg["source"], sun_cfg["fact"])[0]
a_earth_km = fact(facts_sun, sun_cfg["source"], sun_cfg["distance_fact"])[0] * 1e6
AU_KM = 149597870.7  # the IAU 2012 astronomical unit, a definition
flight_state = json.loads(FLIGHT_STATE_ROMAN.read_text(encoding="utf-8"))
vec = pd.read_csv(next(FLIGHT_RECORD.glob("attempt/outputs/runs/*/raw/roman_horizons_vectors_sun.csv")))
epoch = pd.Timestamp(flight_state["epoch_tdb"])
vec["t"] = pd.to_datetime(vec.datetime_str.str.replace("A.D. ", "", regex=False), format="%Y-%b-%d %H:%M:%S.%f")
row = vec.iloc[int(np.argmin(np.abs((vec.t - epoch).dt.total_seconds())))]
r_au = float(row["range"])
irradiance = s1au * (a_earth_km / (r_au * AU_KM)) ** 2
ra, dec, eps_ob = np.radians(flight_state["attitude"]["target_ra_deg"]), np.radians(flight_state["attitude"]["target_dec_deg"]), np.radians(OBLIQUITY_DEG)
target_eq = np.array([np.cos(dec) * np.cos(ra), np.cos(dec) * np.sin(ra), np.sin(dec)])
target_ecl = np.array([target_eq[0], np.cos(eps_ob) * target_eq[1] + np.sin(eps_ob) * target_eq[2], -np.sin(eps_ob) * target_eq[1] + np.cos(eps_ob) * target_eq[2]])
to_sun = -np.array([row.x, row.y, row.z], dtype=float)
elong_epoch = float(np.degrees(np.arccos(np.clip(target_ecl @ to_sun / np.linalg.norm(to_sun), -1, 1))))
window = flight_state["attitude"]["elongation_window_deg"]
ATTITUDES = {"epoch": elong_epoch, "window_low": float(window[0]), "window_high": float(window[1])}
cal = json.loads(Path(roman_cfg["scene"]["calibration"]).read_text(encoding="utf-8"))
b_ax = np.asarray(cal["boresight_asset"], dtype=float)
u_ax = np.asarray(cal["sunward_asset"], dtype=float)
u_ax = u_ax - (u_ax @ b_ax) * b_ax
u_ax /= np.linalg.norm(u_ax)
roman_inputs = pd.DataFrame([*[{"input": f"{b['name']} temperature (K)", "value": [b["t_low_k"], b["t_high_k"]]} for b in bounds],
                             *[{"input": f"{b['name']} emittance bound", "value": [b["eps_low"], b["eps_high"]]} for b in bounds],
                             {"input": "blanket effective emittance bound", "value": [leak["low"], leak["high"]]},
                             *[{"input": f"interior of {', '.join(i['prims'])} (K)", "value": i["t_k"]} for i in interiors],
                             {"input": "solar irradiance at 1 AU (W/m2)", "value": s1au}, {"input": f"Roman heliocentric range at {epoch} (AU)", "value": r_au},
                             {"input": "solar irradiance at Roman (W/m2)", "value": irradiance}, {"input": "elongations (deg)", "value": list(ATTITUDES.values())}])
roman_inputs.to_csv(TABLES / "roman_inputs.csv", index=False)
print(f"[roman inputs] set points {[(b['name'], b['t_low_k'], b['t_high_k']) for b in bounds]}; leak {leak}; interiors {[(i['prims'][0], i['t_k']) for i in interiors]}", flush=True)
print(f"[roman inputs] irradiance {s1au} W/m2 at 1 AU, {irradiance:.2f} W/m2 at {r_au:.6f} AU; elongations {ATTITUDES}", flush=True)
display(roman_inputs)

# %% [markdown]
# ## 5. Roman Network
# Give every Roman triangle its role, coating, body and interior from the scene's own material binding, find each closed solid's outward side and the surfaces sealed inside other solids.

# %% [markdown]
# ### 5.1 Faces, Classes & Roles
# Solved classes carry their case's coating on each real side, set-point bodies hold their temperature, and every class with no source is a solar occluder.

# %%
# Read the Roman faces and assign roles.
sampler.set_phase("roman_network")
ROMAN_SCENE = Path(roman_cfg["scene"]["path"])
print(f"[roman faces] reading {ROMAN_SCENE}", flush=True)
rf = st.scene_faces(ROMAN_SCENE)
r_tris, r_owner, r_mat = rf["tris"] * rf["meters_per_unit"], rf["owner"], rf["material"]
r_area = 0.5 * np.linalg.norm(np.cross(r_tris[:, 1] - r_tris[:, 0], r_tris[:, 2] - r_tris[:, 0]), axis=1)
top = np.array(["/".join(o.split("/")[:3]) for o in r_owner])
role = np.full(len(r_tris), ts.ROLE_OCCLUDER)
body = np.zeros(len(r_tris), dtype=np.int64)
for k, b in enumerate(tqdm(bounds, desc="boundary bodies")):
    m = st.under(r_owner, b["prims"])
    role[m], body[m] = ts.ROLE_BOUNDARY, k
for cls, spec in roman_cfg["classes"].items():
    if spec["role"] == "solved":
        role[(r_mat == cls) & (role != ts.ROLE_BOUNDARY)] = ts.ROLE_SOLVED
unclassed = sorted(set(r_mat) - set(roman_cfg["classes"]))
if unclassed:
    raise ValueError(f"materials bound in the scene with no class in {ROMAN_CONFIG}: {unclassed}")
blanket = np.isin(r_mat, [c for c, s in roman_cfg["classes"].items() if s.get("blanket")]) & (role == ts.ROLE_SOLVED)
interior_k = np.full(len(r_tris), np.nan)
for i in reversed(interiors):
    interior_k[st.under(r_owner, i["prims"])] = i["t_k"]
outward = ts.closed_owner(r_tris, r_owner, KNOBS["weld_m"])
side_sign = np.array([outward[o] for o in r_owner])
role_table = pd.DataFrame({"body": top, "material": r_mat, "role": pd.Series(role).map({0: "solved", 1: "boundary", 2: "occluder"}), "area_m2": r_area, "blanket": blanket, "closed": side_sign != 0})
roman_classes = role_table.groupby(["body", "material", "role"], as_index=False).agg(triangles=("area_m2", "size"), area_m2=("area_m2", "sum"), blanket=("blanket", "any"), closed_share=("closed", "mean"))
print(f"[roman faces] {len(r_tris)} triangles, {r_area.sum():.1f} m2; solved {r_area[role == 0].sum():.1f} m2, boundary {r_area[role == 1].sum():.1f} m2, occluder {r_area[role == 2].sum():.1f} m2; closed owners {sum(1 for v in outward.values() if v)} of {len(outward)}", flush=True)
display(roman_classes)

# %% [markdown]
# ### 5.2 Coatings Per Case
# Build the per-face solar absorptance and emittance of each case: a closed solid's inner side and a sealed cavity's side are no surface, and a set-point body's sides carry its bounded emittance.

# %%
# Define the per-face coatings of a case.


def base_coat(case, bound_end):
    """Per-face (alpha_front, alpha_back, eps_front, eps_back) of one coating case with the boundaries at one emittance end, before any sealed cavity."""
    a = np.zeros(len(r_tris))
    e = np.zeros(len(r_tris))
    for _, row in coating_cases[coating_cases.case == case].iterrows():
        m = (r_mat == row["class"]) & (role == ts.ROLE_SOLVED)
        a[m], e[m] = row.alpha_s, row.epsilon_n
    af, ab, ef, eb = a.copy(), a.copy(), e.copy(), e.copy()
    solved = role == ts.ROLE_SOLVED
    inner_back, inner_front = solved & (side_sign == 1), solved & (side_sign == -1)
    ab[inner_back] = eb[inner_back] = 0.0
    af[inner_front] = ef[inner_front] = 0.0
    for k, b in enumerate(bounds):
        m = (role == ts.ROLE_BOUNDARY) & (body == k)
        ef[m] = eb[m] = b["eps_low"] if bound_end == "low" else b["eps_high"]
    return af, ab, ef, eb


BASE_COATS = {}
for case_end in tqdm([(c, e) for c in sorted(coating_cases.case.unique()) for e in ("low", "high")], desc="coating cases"):
    BASE_COATS[case_end] = base_coat(*case_end)


def coat(case, bound_end):
    """Per-face coatings of one case and boundary end, a sealed cavity's sides carrying none."""
    af, ab, ef, eb = (a.copy() for a in BASE_COATS[(case, bound_end)])
    ab[CAVITY[:, 1]] = eb[CAVITY[:, 1]] = 0.0
    af[CAVITY[:, 0]] = ef[CAVITY[:, 0]] = 0.0
    return af, ab, ef, eb


ENCLOSED = np.zeros(len(r_tris), dtype=bool)
CAVITY = np.zeros((len(r_tris), 2), dtype=bool)


def network(case, bound_end, patch_m):
    """The surface network of one case at one patch edge, with the sealed surfaces as occluders."""
    r = np.where(ENCLOSED, ts.ROLE_OCCLUDER, role)
    af, ab, ef, eb = coat(case, bound_end)
    return ts.SurfaceNetwork(r_tris, r, body, af, ab, ef, eb, patch_m, len(bounds))


print(f"[roman coatings] built {len(BASE_COATS)} case and boundary-end coatings over {len(r_tris)} triangles", flush=True)
print(f"[roman coatings] cases {sorted(coating_cases.case.unique())}; blanket triangles {int(blanket.sum())}; triangles with an interior {int(np.isfinite(interior_k).sum())}", flush=True)

# %% [markdown]
# ### 5.3 Sealed Surfaces
# A patch side whose infrared rays end unresolved more often than the enclosed share is sealed inside another solid; it becomes an occluder. A group of patch sides whose traced infrared never leaves the group is a cavity sealed at the traced resolution, with no loss and so no steady state; its sides become no surface, as a closed solid's inner side is, while each patch's other side stays live. The network is rebuilt until neither remains.

# %%
# Find the surfaces sealed inside other solids at the reference case.
K = dict(KNOBS)
for rnd in tqdm(range(int(os.environ.get("DT_SURFACE_ENCLOSED_ROUNDS", "4"))), desc="sealed-surface rounds"):
    net = network("reference", "high", K["patch_m"])
    frac, xinfo = net.exchange(K)
    sealed = net.enclosed_patches(frac, ENCLOSED_FRAC)
    tri_sealed = np.isin(net.tri_patch, sealed) & (net.role == ts.ROLE_SOLVED)
    cavity = net.sealed_cavities(frac)
    side_cav = np.zeros((net.n_patch, 2), dtype=bool)
    side_cav[net.node_patch[cavity], net.node_side[cavity]] = True
    solved_tri = net.role == ts.ROLE_SOLVED
    tri_cav = np.zeros((len(r_tris), 2), dtype=bool)
    tri_cav[solved_tri] = side_cav[net.tri_patch[solved_tri]]
    print(f"[roman sealed] round {rnd}: {net.describe()}; unresolved max {xinfo['unresolved_frac_max']:.3f}; sealed patches {len(sealed)} covering {int(tri_sealed.sum())} triangles, owners {sorted(set(r_owner[tri_sealed]))[:6]}; "
          f"sealed cavity sides {len(cavity)} over {float(net.node_area[cavity].sum()):.3f} m2 covering {int(tri_cav.any(axis=1).sum())} triangles, owners {sorted(set(r_owner[tri_cav.any(axis=1)]))[:6]}", flush=True)
    if not len(sealed) and not len(cavity):
        break
    ENCLOSED |= tri_sealed
    CAVITY |= tri_cav
else:
    raise RuntimeError("sealed surfaces remain after the configured rounds")
roman_network = pd.DataFrame([{**net.describe(), "sealed_triangles": int(ENCLOSED.sum()), "sealed_area_m2": float(r_area[ENCLOSED].sum()), "cavity_triangles": int(CAVITY.any(axis=1).sum()), "cavity_side_area_m2": float((r_area[:, None] * CAVITY).sum()), "unresolved_frac_max": xinfo["unresolved_frac_max"], "escaped_frac": xinfo["escaped_frac"]}])
roman_network.to_csv(TABLES / "roman_network.csv", index=False)
display(roman_network)

# %% [markdown]
# ## 6. Roman Solve
# Solve the reference state over the patch and ray ladders, then every bracket case.

# %% [markdown]
# ### 6.1 Helpers
# The beam direction of an elongation, the blanket leak of each node and the body area-weighted means the ladders compare.

# %%
# Define the per-solve helpers; nothing to show until a solve calls them.


def beam(elongation_deg):
    """Direction the sunlight travels in the asset frame at one elongation from the calibrated boresight."""
    e = np.radians(elongation_deg)
    return -(np.cos(e) * b_ax + np.sin(e) * u_ax)


def node_leak(net, eps_star):
    """Each node's through-thickness effective emittance and its body's interior temperature; non-blanket nodes and bodies with no interior carry none."""
    solved = np.flatnonzero(net.role == ts.ROLE_SOLVED)
    first = np.full(net.n_patch, -1, dtype=np.int64)
    first[net.tri_patch[solved][::-1]] = solved[::-1]
    tri = first[net.node_patch]
    has = blanket[tri] & np.isfinite(interior_k[tri])
    return np.where(has, eps_star, 0.0), np.where(has, interior_k[tri], np.nan), tri


def bound_temps(end):
    """Set-point temperatures of the boundary bodies at one end of their bracket."""
    return [b["t_low_k"] if end == "low" else b["t_high_k"] for b in bounds]


def body_means(net, node_t, t_bound):
    """Area-weighted mean temperature of each top-level body's solved faces, per side."""
    front, back = net.face_temperatures(node_t, t_bound)
    solved = net.role == ts.ROLE_SOLVED
    n = int(solved.sum())
    faces = pd.DataFrame({"body": np.r_[top[solved], top[solved]], "side": np.repeat(["front", "back"], n), "t": np.r_[front[solved], back[solved]], "w": np.r_[r_area[solved], r_area[solved]]})
    faces = faces[np.isfinite(faces.t)].assign(tw=lambda d: d.t * d.w)
    sums = faces.groupby(["body", "side"])[["tw", "w"]].sum()
    return {f"{b}:{s}": float(v) for (b, s), v in (sums.tw / sums.w).items()}


def solve_case(net, frac, elongation, eps_star, bound_end, label):
    """One solve: the sunlight at an elongation, the leak end and the boundary end, with its balance and per-node results."""
    q, sinfo = net.solar(beam(elongation), irradiance, K)
    leps, lk, tri = node_leak(net, eps_star)
    t, bal = net.solve(q, frac, bound_temps(bound_end), K, leak_eps=leps, leak_k=lk)
    bus_blanket = (top[tri] == "/World/Bus") & blanket[tri]
    lit = q > 0
    row = {"case": label, "elongation_deg": elongation, "eps_star": eps_star, "boundaries": bound_end, **{f"solar_{k}": v for k, v in sinfo.items() if not isinstance(v, list)},
           **bal, "t_min_k": float(t.min()), "t_max_k": float(t.max()), "bus_blanket_lit_max_k": float(t[bus_blanket & lit].max()) if (bus_blanket & lit).any() else np.nan,
           "bus_blanket_unlit_min_k": float(t[bus_blanket & ~lit].min()) if (bus_blanket & ~lit).any() else np.nan, "bus_blanket_lit_nodes": int((bus_blanket & lit).sum())}
    print(f"[roman solve] {label}: e={elongation:.2f} eps*={eps_star} boundaries={bound_end} absorbed {bal['solar_absorbed_w'] / 1e3:.2f} kW, leak {bal['leak_in_w']:.1f} W, closure {bal['closure']:+.1e}, "
          f"T {row['t_min_k']:.1f}-{row['t_max_k']:.1f} K, bus blanket lit max {row['bus_blanket_lit_max_k']:.1f} K, unlit min {row['bus_blanket_unlit_min_k']:.1f} K", flush=True)
    return t, row


print("[roman helpers] beam, leak, set points, body means and the case solver defined", flush=True)

# %% [markdown]
# ### 6.2 Patch & Ray Ladders
# The reference state at every patch edge with the production rays, then at every ray count on the production patches, compared by body area-weighted mean.

# %%
# Run the convergence ladders at the reference case.
sampler.set_phase("roman_ladders")
REF = {"elongation": ATTITUDES["epoch"], "eps_star": leak["high"], "bound_end": "high"}
patch_rows, ray_rows, means = [], [], {}
for pm in tqdm(PATCH_LADDER, desc="patch ladder"):
    t0 = time.perf_counter()
    net = network("reference", "high", pm)
    frac, xinfo = net.exchange(K)
    t, row = solve_case(net, frac, REF["elongation"], REF["eps_star"], REF["bound_end"], f"patch {pm} m")
    means[("patch", pm)] = body_means(net, t, bound_temps(REF["bound_end"]))
    patch_rows.append({"patch_m": pm, "nodes": net.n_node, "seconds": time.perf_counter() - t0, "reciprocity": net.reciprocity(frac), **{k: row[k] for k in ("closure", "solve_residual", "negative_nodes", "t_min_k", "t_max_k")}})
for rays in tqdm(RAY_LADDER, desc="ray ladder"):
    t0 = time.perf_counter()
    K_r = {**K, "ir_rays": rays}
    net = network("reference", "high", K["patch_m"])
    frac, xinfo = net.exchange(K_r)
    q, _ = net.solar(beam(REF["elongation"]), irradiance, K_r)
    leps, lk, _ = node_leak(net, REF["eps_star"])
    t, bal = net.solve(q, frac, bound_temps(REF["bound_end"]), K_r, leak_eps=leps, leak_k=lk)
    means[("rays", rays)] = body_means(net, t, bound_temps(REF["bound_end"]))
    ray_rows.append({"ir_rays": rays, "nodes": net.n_node, "seconds": time.perf_counter() - t0, "reciprocity": net.reciprocity(frac), "closure": bal["closure"], "t_min_k": float(t.min()), "t_max_k": float(t.max())})
    print(f"[roman rays] {rays} rays per side: reciprocity {ray_rows[-1]['reciprocity']:.4f}, closure {bal['closure']:+.1e}, T {t.min():.1f}-{t.max():.1f} K", flush=True)


def ladder_changes(kind, values, tol):
    """Each body side's mean change between the last two ladder points against the tolerance; a single-point ladder converges nothing."""
    if len(values) < 2:
        return pd.DataFrame([{"side": k, f"{kind}_change_k": np.inf, f"{kind}_ok": False} for k in means[(kind, values[-1])]])
    a, b = means[(kind, values[-2])], means[(kind, values[-1])]
    return pd.DataFrame([{"side": k, f"{kind}_change_k": abs(a[k] - b[k]), f"{kind}_ok": abs(a[k] - b[k]) <= tol} for k in sorted(set(a) & set(b))])


patch_ladder, ray_ladder = pd.DataFrame(patch_rows), pd.DataFrame(ray_rows)
patch_ladder.to_csv(TABLES / "patch_ladder.csv", index=False)
ray_ladder.to_csv(TABLES / "ray_ladder.csv", index=False)
convergence = ladder_changes("patch", PATCH_LADDER, GATE_PATCH_K).merge(ladder_changes("rays", RAY_LADDER, GATE_RAY_K), on="side", how="outer")
convergence["converged"] = convergence.patch_ok.fillna(False).astype(bool) & convergence.rays_ok.fillna(False).astype(bool)
solved_side_area = {}
for name in np.unique(top[role == ts.ROLE_SOLVED]):
    for side in ("front", "back"):
        solved_side_area[f"{name}:{side}"] = float(r_area[(top == name) & (role == ts.ROLE_SOLVED) & ~ENCLOSED].sum())
convergence["area_m2"] = convergence.side.map(solved_side_area)
convergence.to_csv(TABLES / "convergence.csv", index=False)
UNCONVERGED = set(convergence.loc[~convergence.converged, "side"])
unconverged_frac = float(convergence.loc[~convergence.converged, "area_m2"].sum() / convergence.area_m2.sum())
conv_patch, conv_ray = float(convergence.patch_change_k.max()), float(convergence.rays_change_k.max())
print(f"[roman ladders] largest body-side change: patches {conv_patch:.3f} K, rays {conv_ray:.3f} K; unconverged sides {sorted(UNCONVERGED)} covering {unconverged_frac:.4%} of the solved side area", flush=True)
display(patch_ladder)
display(ray_ladder)
display(convergence.sort_values("rays_change_k", ascending=False))

# %% [markdown]
# ### 6.3 Bracket Cases
# Every combination of the cold and hot coating case, both leak ends, the three attitudes and both boundary ends, beside the reference state.

# %%
# Solve every bracket case and the reference.
sampler.set_phase("roman_cases")
case_out, ref_t, ref_net = [], None, None
combos = [("reference", REF["eps_star"], REF["elongation"], REF["bound_end"])] + [(c, e_s, el, be) for c in ("cold", "hot") for be in ("low", "high") for e_s in (leak["low"], leak["high"]) for el in ATTITUDES.values()]
exchanges = {}
for coat_case, eps_star, elong, bound_end in tqdm(combos, desc="cases"):
    key = (coat_case, bound_end)
    if key not in exchanges:
        net = network(coat_case, bound_end, K["patch_m"])
        exchanges[key] = (net, net.exchange(K)[0])
    net, frac = exchanges[key]
    t, row = solve_case(net, frac, elong, eps_star, bound_end, coat_case)
    case_out.append({"coating": coat_case, **row})
    if coat_case == "reference":
        ref_t, ref_net = t, net
cases = pd.DataFrame(case_out)
cases.to_csv(TABLES / "cases.csv", index=False)
bracket = {"lit_max": (float(cases.bus_blanket_lit_max_k.min()), float(cases.bus_blanket_lit_max_k.max())), "unlit_min": (float(cases.bus_blanket_unlit_min_k.min()), float(cases.bus_blanket_unlit_min_k.max()))}
print(f"[roman cases] {len(cases)} solves; bus blanket hottest lit node {bracket['lit_max'][0]:.1f}-{bracket['lit_max'][1]:.1f} K, coldest unlit node {bracket['unlit_min'][0]:.1f}-{bracket['unlit_min'][1]:.1f} K", flush=True)
display(cases[["coating", "elongation_deg", "eps_star", "boundaries", "solar_absorbed_w", "leak_in_w", "closure", "negative_nodes", "t_min_k", "t_max_k", "bus_blanket_lit_max_k", "bus_blanket_unlit_min_k"]].round(4))

# %% [markdown]
# #### 6.3.1 Bracket Figure
# The bus blanket's hottest sunlit and coldest unlit node over every case against NASA's published sun shade values.

# %%
# Draw the bracket against the published values.
liss = fact(facts, roman_cfg["validation"]["liss"]["statement"]["source"], roman_cfg["validation"]["liss"]["statement"]["fact"])
published = {"lit_max": liss[1] + 273.15, "unlit_min": -liss[3] + 273.15}
print(f"[roman bracket] published LISS sun side {liss[1]} C = {published['lit_max']:.2f} K, shade side -{liss[3]} C = {published['unlit_min']:.2f} K", flush=True)
fig, ax = plt.subplots(figsize=(9, 4.5))
rows_b = (("lit_max", "hottest sunlit bus blanket node"), ("unlit_min", "coldest unlit bus blanket node"))
for i, (k, _label) in enumerate(rows_b):
    col = "bus_blanket_lit_max_k" if k == "lit_max" else "bus_blanket_unlit_min_k"
    ax.scatter(cases[col], np.full(len(cases), i) + np.linspace(-0.2, 0.2, len(cases)), s=12, color="#76b900", label="cases" if i == 0 else None)
    ax.plot(bracket[k], [i, i], color="#3a3a3a", lw=6, alpha=0.4)
    ax.axvline(published[k], ymin=(i + 0.1) / 2, ymax=(i + 0.9) / 2, color="#d62728", lw=2, label="NASA LISS" if i == 0 else None)
ax.set_yticks([0, 1], [label for _k, label in rows_b])
ax.set_xlabel("K")
ax.legend()
fig.tight_layout()
fig.savefig(FIGURES / "roman_bracket.png", dpi=110)
(FIGURES / "roman_bracket.sidecar.json").write_text(json.dumps({"bracket_k": bracket, "published_k": published, "cases": len(cases)}, indent=2))
print(f"[roman bracket] wrote {FIGURES / 'roman_bracket.png'}", flush=True)
plt.show()

# %% [markdown]
# ## 7. Gates
# Every acceptance line of the protocol with its measured value and tolerance.

# %%
# Judge the run against the protocol.
sampler.set_phase("gates")
rr = ray_ladder.reciprocity.to_numpy()
gate_rows = [
    {"gate": f"JWST thermal-relevant roots identical on {JWST_PRIOR_SCENE.parent.name} and {JWST_SCENE.parent.name}", "value": int((~identity.identical).sum()), "tolerance": 0},
    {"gate": f"JWST CP3 patch count rebuilt on {JWST_SCENE.parent.name} minus the table", "value": abs(jwst["meta"]["cell_check"]["patches"] - jwst["meta"]["cell_check"]["table_patches"]), "tolerance": 0},
    {"gate": "JWST body triangle counts differing from the run of record", "value": int((~jwst_bodies.matches_record).sum()), "tolerance": 0},
    {"gate": "Roman solar ray closure, largest over cases", "value": float(cases.solar_ray_closure.abs().max()), "tolerance": GATE_CLOSURE},
    {"gate": "Roman energy closure, largest over cases", "value": float(cases.closure.abs().max()), "tolerance": GATE_CLOSURE},
    {"gate": "Roman negative node solutions", "value": int(cases.negative_nodes.max()), "tolerance": 0},
    {"gate": "Roman comparator body /World/Bus sides unconverged on either ladder", "value": int(sum(s.startswith("/World/Bus:") for s in UNCONVERGED)), "tolerance": 0},
    {"gate": "Roman solved side area whose body side is unconverged, unknown in the state (fraction)", "value": unconverged_frac, "tolerance": GATE_UNCONVERGED_AREA},
    {"gate": "Roman reciprocity asymmetry ratio per fourfold ray increase", "value": float(rr[-1] / rr[-2]) if len(rr) > 1 else float("inf"), "tolerance": GATE_RECIPROCITY_RATIO},
]
for k, label in tqdm((("lit_max", "published LISS sun side outside the hottest sunlit bus blanket bracket (K)"), ("unlit_min", "published LISS shade side outside the coldest unlit bus blanket bracket (K)")), desc="LISS gates"):
    lo, hi = bracket[k]
    gate_rows.append({"gate": label, "value": float(max(lo - published[k], published[k] - hi, 0.0)), "tolerance": 0.0})
gates = pd.DataFrame(gate_rows)
gates["pass"] = gates.value <= gates.tolerance
gates.to_csv(TABLES / "gates.csv", index=False)
JWST_OK = bool(gates.iloc[:3]["pass"].all())
ROMAN_OK = bool(gates.iloc[3:]["pass"].all())
print(f"[gates] passed {int(gates['pass'].sum())} of {len(gates)}; JWST {JWST_OK}, Roman {ROMAN_OK}; failed: {gates.loc[~gates['pass'], 'gate'].tolist()}", flush=True)
display(gates)

# %% [markdown]
# ## 8. States & LWIR Preview
# Write each target's state, then image both through the inspector v3 LWIR cameras with the device view the observatory window runs.

# %% [markdown]
# ### 8.1 State Files
# The JWST state always when its gates pass; the Roman reference state only when every Roman gate passes, with its bracket per body beside it.

# %%
# Write the state files.
sampler.set_phase("states")
written = {}
if JWST_OK:
    meta = {**jwst["meta"], "release": str(JWST_SCENE), "release_sha256": hashlib.sha256(JWST_SCENE.read_bytes()).hexdigest(), "thermal_record": str(CP3_ROOT.parent),
            "thermal_record_tables": {n: hashlib.sha256((CP3_ROOT / "outputs/tables" / n).read_bytes()).hexdigest() for n in ("reference_temperatures.parquet", "bracket.csv", "inputs.csv", "spot_inputs.csv", "bodies.csv")},
            "identity": {"prior_release": str(JWST_PRIOR_SCENE), "roots_identical": int(identity.identical.sum()), "roots": len(identity)}}
    written["jwst"] = st.write_state(STATES / "jwst", jwst["state"], meta)
    print(f"[states] JWST written {STATES / 'jwst'}: {written['jwst']['summary']}", flush=True)
if ROMAN_OK:
    # a node that receives power from no source has no defined temperature in this model, so its faces are unknown rather than 0 K
    undefined = ref_t <= 0.0
    front, back = ref_net.face_temperatures(np.where(undefined, np.nan, ref_t), bound_temps(REF["bound_end"]))
    # a body side the ladders did not converge is unknown rather than shown at an unconverged temperature
    solved_faces = ref_net.role == ts.ROLE_SOLVED
    for side_name, arr in tqdm((("front", front), ("back", back)), desc="unconverged sides"):
        for key in UNCONVERGED:
            name, s = key.rsplit(":", 1)
            if s == side_name:
                arr[solved_faces & (top == name)] = np.nan
    print(f"[states] Roman unconverged body sides unknown in the state: {sorted(UNCONVERGED)}", flush=True)
    print(f"[states] Roman reference nodes with no heat input, unknown in the state: {int(undefined.sum())} of {len(ref_t)}, {float(ref_net.node_area[undefined].sum()):.2f} m2", flush=True)
    af, ab, ef, eb = coat("reference", REF["bound_end"])
    occluded = ref_net.role == ts.ROLE_OCCLUDER
    names = sorted(set(top))
    roman_state = {"tris": r_tris, "temperature_front_k": front, "temperature_back_k": back, "emittance_front": np.where(occluded, 1.0, ef), "emittance_back": np.where(occluded, 1.0, eb),
                   "body": np.array([names.index(n) for n in top], dtype=np.int16)}
    case_cols = cases[["coating", "elongation_deg", "eps_star", "boundaries", "t_min_k", "t_max_k", "bus_blanket_lit_max_k", "bus_blanket_unlit_min_k"]].to_dict(orient="records")
    meta = {"target": "Roman", "release": str(ROMAN_SCENE), "release_sha256": hashlib.sha256(ROMAN_SCENE.read_bytes()).hexdigest(), "bodies": names,
            "case": {"coatings": "reference rows", "eps_star": REF["eps_star"], "elongation_deg": REF["elongation"], "boundaries": "high temperature and emittance end", "irradiance_w_m2": irradiance},
            "coating_rows": coating_cases.to_dict(orient="records"), "set_points": bounds, "interiors": interiors, "leak": leak, "bracket_cases": case_cols, "comparison": {"bracket_k": bracket, "published_k": published},
            "sealed_triangles": int(ENCLOSED.sum()), "cavity_triangle_sides": int(CAVITY.sum()), "meters_per_unit": rf["meters_per_unit"], "up_axis": rf["up_axis"], "front_side": "the side the triangle's winding normal points to",
            "model": "steady radiative equilibrium, ideal blanket outer layers with a sourced through-thickness leak, no in-plane conduction, solar cell power not removed"}
    written["roman"] = st.write_state(STATES / "roman", roman_state, meta)
    print(f"[states] Roman written {STATES / 'roman'}: {written['roman']['summary']}", flush=True)
else:
    print("[states] Roman not written: its gates did not all pass", flush=True)
display(pd.DataFrame([{"target": k, **v["summary"], "sha256": v["state_npz"]["sha256"][:16]} for k, v in written.items()]))

# %% [markdown]
# ### 8.2 LWIR Preview & Frame-Time Probe
# Load each written state back from its files, image it with the wide and zoom LWIR cameras from both sides at the preview standoff, and time a fixed run of frames with lag and noise carried between them.

# %%
# Image each state and time the device view.
sampler.set_phase("preview")
cams = lv.configs(LWIR_SHEET)
print(f"[preview] cameras wide {cams['wide'].lens} f={cams['wide'].focal_length_m} m, zoom {cams['zoom'].lens} f={cams['zoom'].focal_length_m} m, {cams['wide'].width}x{cams['wide'].height}", flush=True)
preview_rows, images = [], {}
for target in tqdm(written, desc="preview targets"):
    loaded = st.load_state(STATES / target)
    s = loaded["state"]
    centre = s["tris"].reshape(-1, 3).mean(axis=0)
    axis = jwst_sunward if target == "jwst" else u_ax
    for cam_name, cfg in cams.items():
        view = lv.LwirView(s, cfg)
        for side, sign in (("sun_side", 1.0), ("far_side", -1.0)):
            rng_m = cfg.focus_distance_m if cam_name == "zoom" else PREVIEW_RANGE_M["JWST" if target == "jwst" else "Roman"]
            pos = centre + sign * axis * rng_m
            up = np.cross(axis, [1.0, 0.0, 0.0]) if abs(axis[0]) < 0.9 else np.cross(axis, [0.0, 1.0, 0.0])
            view.sensor.reset()
            times = []
            for _ in range(PREVIEW_FRAMES):
                fr = view.frame(pos, centre - pos, up, rng_m)
                times.append(fr["elapsed_s"])
            h = view.host(fr)
            mem = subprocess.run(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"], capture_output=True, text=True).stdout.strip()
            row = {"target": target, "camera": cam_name, "view": side, "range_m": rng_m, "frames": PREVIEW_FRAMES, "frame_median_s": float(np.median(times[1:] or times)), "frame_p95_s": float(np.percentile(times[1:] or times, 95)),
                   "first_frame_s": times[0], "hit_pixels": h["hit_pixels"], "unknown_pixels": h["unknown_pixels"], "apparent_min_k": float(h["apparent_k"][h["first_face"] >= 0].min()) if h["hit_pixels"] else np.nan,
                   "apparent_max_k": float(h["apparent_k"].max()), "finite": bool(np.isfinite(h["apparent_k"]).all()), "clamped": h["clamped"], "device_memory_used_mib": mem, "triangles": view.triangles}
            preview_rows.append(row)
            images[(target, cam_name, side)] = h
            print(f"[preview] {target} {cam_name} {side} at {rng_m} m: median {row['frame_median_s'] * 1e3:.2f} ms p95 {row['frame_p95_s'] * 1e3:.2f} ms, hit {row['hit_pixels']}, unknown {row['unknown_pixels']}, apparent {row['apparent_min_k']:.1f}-{row['apparent_max_k']:.1f} K, device {mem} MiB", flush=True)
preview = pd.DataFrame(preview_rows)
preview.to_csv(TABLES / "preview.csv", index=False)
display(preview)

# %% [markdown]
# #### 8.2.1 Preview Figure
# Every camera's last frame at each target and side, in the window's own false colour.

# %%
# Draw the preview frames.
keys = list(images)
print(f"[preview figure] drawing {len(keys)} frames from {sorted({k[0] for k in keys})}", flush=True)
fig, axes = plt.subplots(len(keys) // 2 if len(keys) > 1 else 1, 2, figsize=(12, 3.2 * max(1, len(keys) // 2)), squeeze=False)
for ax, key in zip(axes.ravel(), keys, strict=False):
    ax.imshow(np.clip(images[key]["rgba"][..., :3], 0, 1))
    ax.set_title(" ".join(key), fontsize=9)
    ax.axis("off")
fig.tight_layout()
fig.savefig(FIGURES / "lwir_preview.png", dpi=100)
(FIGURES / "lwir_preview.sidecar.json").write_text(json.dumps(preview.to_dict(orient="records"), indent=2, default=str))
print(f"[preview figure] wrote {FIGURES / 'lwir_preview.png'} with {len(keys)} frames", flush=True)
plt.show()

# %% [markdown]
# ## 9. Staging & Summary
# Stage `surface_thermal_states` v1 from a green full run at a clean commit, then plot the compute and write the summary.

# %% [markdown]
# ### 9.1 Staging
# The package holds each written state, a README and the reproduction record; a private path or a custody scan defect refuses it.

# %%
# Stage the deliverable.
sampler.set_phase("staging")
PACKAGE = OUTPUT_ROOT / "package"
STAGE_ROOT = OUTPUT_ROOT / "publish"
SEALED_RECORD = Path(os.environ.get("DT_STATES_RECORDS_ROOT", "/data/groups/digital_twin/records/runs")) / ATTEMPT["study"] / ATTEMPT["attempt_id"]
staged = None
commit = ATTEMPT["source"]["commit"]
if RUN_MODE != "full" or not (JWST_OK and ROMAN_OK) or ATTEMPT["source"].get("dirty"):
    print(f"[staging] not staged: run_mode={RUN_MODE} jwst_ok={JWST_OK} roman_ok={ROMAN_OK} dirty={ATTEMPT['source'].get('dirty')}", flush=True)
else:
    if PACKAGE.exists():
        shutil.rmtree(PACKAGE)
    for target in tqdm(written, desc="staged targets"):
        shutil.copytree(STATES / target, PACKAGE / target)
    readme = [f"# Surface Thermal States {STATES_VERSION}", "", f"Per-face surface thermal states of {JWST_SCENE.parents[2].name} {JWST_SCENE.parent.name} and {ROMAN_SCENE.parents[2].name} {ROMAN_SCENE.parent.name} for the inspector LWIR cameras, built by attempt {ATTEMPT['attempt_id']} of surface_thermal_states_v1.", "",
              "- **Format:** each target folder holds `state.npz` (triangles in metres in the release's scene frame, front and back temperature in K with NaN where no source gives one, front and back band emittance, body index) and `state.json` (its record, sha256 and case).",
              f"- **JWST:** the CP3 sunshield run of record 1c0ee1 at its reference case, rebuilt on {JWST_SCENE.parent.name}, whose thermal geometry is identical to {JWST_PRIOR_SCENE.parent.name}.",
              "- **Roman:** the reference state of a steady radiative equilibrium whose coatings, set points and leak are sourced values or bounds; `state.json` carries every bracket case and the comparison with NASA's sun shade temperatures.",
              "- **Reading:** `dtlib.surface_thermal.load_state` refuses a state whose npz differs from its record; `dtlib.lwir_view.LwirView` images it."]
    (PACKAGE / "README.md").write_text("\n".join(readme) + "\n", encoding="utf-8")
    inputs = sorted({JWST_SCENE, ROMAN_SCENE, LWIR_SHEET, FLIGHT_STATE_ROMAN, Path(roman_cfg["sources"]["technical_information"])} | set(publication.shared_dependencies(JWST_SCENE, SHARED_PREFIX)) | set(publication.shared_dependencies(ROMAN_SCENE, SHARED_PREFIX)))
    publication.write_reproduce(PACKAGE, repository="jwst-inspect/jwst_inspect", commit=commit,
                                entry_point=(f"git-temu clone && cd jwst_inspect/digital_twin && git checkout {commit} && A=$(python tools/allocate_attempt.py --study {ATTEMPT['study']} --experiment {ATTEMPT['experiment']} | tail -1) && "
                                             "sbatch -p interactive --time=<hh:mm:ss> --gres=shard:<type>:<n> --cpus-per-task=8 --mem=96G --export=ALL,DT_ATTEMPT_ROOT=$A sbatch/run_surface_thermal_states_v1.sbatch"),
                                environment=f"kernel jwst-dt from the shared Miniforge with the pins in environment/jwst-dt.requirements.lock at the commit; Python {platform.python_version()}; NVIDIA Warp {wp.__version__}",
                                run_record=str(SEALED_RECORD), inputs=inputs,
                                note=f"built by attempt {ATTEMPT['attempt_id']} (surface_thermal_states_v1), slurm job {os.environ.get('SLURM_JOB_ID')}; the JWST thermal record {CP3_ROOT.parent} and the sources record {SOURCES.parent} are sealed records the run read, digested in each state.json")
    staged = publication.stage_version(PACKAGE, STAGE_ROOT, group="digital_twin", deliverable="surface_thermal_states", version=STATES_VERSION)
    remaining = publication.private_mentions(staged, max_bytes=50_000_000)
    if remaining:
        raise RuntimeError(f"the staged version names {len(remaining)} private paths, first {remaining[:3]}")
    scan = subprocess.run(["jwst-asset-publish", "scan", str(staged)], capture_output=True, text=True)
    (OUTPUT_ROOT / "publication_scan.log").write_text(scan.stdout + scan.stderr)
    defects = [line for line in (scan.stdout + scan.stderr).splitlines() if " DEFECT " in f" {line} " or " REFUSE " in f" {line} "]
    if scan.returncode != 0 or defects:
        raise RuntimeError(f"the custody scan found {len(defects)} defects in {staged}: {defects[:3]}")
    print(f"[staging] staged {staged} with {sum(1 for p in staged.rglob('*') if p.is_file())} files, {len(inputs)} shared inputs, scan clean", flush=True)
    display(pd.DataFrame([{"file": p.relative_to(staged).as_posix(), "bytes": p.stat().st_size} for p in sorted(staged.rglob("*")) if p.is_file()]))

# %% [markdown]
# ### 9.2 Compute Usage & Summary
# Plot CPU, memory, device utilization, device memory, disk and network over the run, shaded by phase, and write the run summary with the closing ECC snapshot.

# %%
# Stop the sampler, draw the compute figure and write the run summary.
print("[states compute] stopping the sampler and drawing the compute figure", flush=True)
compute = sampler.stop()
sampler.write(OUTPUT_ROOT / "compute.parquet")
compute["minutes"] = compute.elapsed_s / 60
figure, axes = plt.subplots(6, 1, figsize=(11, 12), sharex=True)
series = (("cpu_pct", "host CPU percent"), ("ram_used_gib", "host RAM GiB"), ("gpu_util_pct", "device util percent"), ("gpu_mem_mib", "device memory MiB"), ("disk_write_mib", "disk written MiB"), ("net_recv_mib", "network received MiB"))
for axis_c, (column, label) in zip(axes, series, strict=True):
    axis_c.plot(compute.minutes, compute[column], color="#76b900")
    axis_c.set_ylabel(label)
    for name, group in compute.groupby("phase", sort=False):
        axis_c.axvspan(group.minutes.min(), group.minutes.max(), alpha=0.08, color="#3a3a3a")
        if column == "cpu_pct":
            axis_c.text(group.minutes.min(), axis_c.get_ylim()[1] * 0.9, name, fontsize=7)
axes[-1].set_xlabel("minutes")
figure.tight_layout()
figure.savefig(FIGURES / "compute_usage.png", dpi=110)
phase_cost = compute.groupby("phase", sort=False).agg(minutes=("minutes", lambda v: float(v.max() - v.min())), gpu_util_median=("gpu_util_pct", "median"), gpu_mem_peak_mib=("gpu_mem_mib", "max")).reset_index()
(FIGURES / "compute_usage.sidecar.json").write_text(phase_cost.to_json(orient="records", indent=2))
display(phase_cost)
ecc_end = subprocess.run(["nvidia-smi", f"--query-gpu={ECC_QUERY}", "--format=csv,noheader"], capture_output=True, text=True, check=True).stdout.strip()
summary = {"gates_passed": int(gates["pass"].sum()), "gates": len(gates), "jwst_ok": JWST_OK, "roman_ok": ROMAN_OK, "states": {k: v["summary"] for k, v in written.items()},
           "roman_bracket_k": bracket, "published_k": published, "ladders": {"patch_k": conv_patch, "ray_k": conv_ray, "unconverged": sorted(UNCONVERGED), "unconverged_area_fraction": unconverged_frac}, "preview": preview.to_dict(orient="records"),
           "staged": str(staged) if staged else None, "ecc_start": ecc_start, "ecc_end": ecc_end, "elapsed_s": round(time.perf_counter() - started, 1), "attempt": str(ATTEMPT_ROOT)}
(OUTPUT_ROOT / "run_summary.json").write_text(json.dumps(summary, indent=2, default=float))
print(f"[surface_thermal_states_v1 done] gates={summary['gates_passed']}/{summary['gates']} jwst={JWST_OK} roman={ROMAN_OK} staged={summary['staged']} ecc_end='{ecc_end}' elapsed={summary['elapsed_s']}s", flush=True)
plt.show()
